use half::f16;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::cpu_ref::assert_close;
use crate::gguf::dequantize;
use crate::glm53::reference as r;

fn ctx() -> MetalContext {
    MetalContext::new().expect("metal context")
}

fn f32s(rng: &mut StdRng, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..n).map(|_| rng.gen_range(lo..hi)).collect()
}

fn put_f16(b: &mut [u8], at: usize, v: f32) {
    b[at..at + 2].copy_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
}

/// Random blocks of `ty` with sane scales: random code bytes, f16 scales
/// small enough that the dot products stay well inside f32.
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
            GgmlType::Bf16 => {
                let v = half::bf16::from_f32(rng.gen_range(-0.1..0.1));
                blk.copy_from_slice(&v.to_bits().to_le_bytes());
            }
            GgmlType::F32 => {
                blk.copy_from_slice(&rng.gen_range(-0.1f32..0.1).to_le_bytes())
            }
            GgmlType::F16 => {
                let v = half::f16::from_f32(rng.gen_range(-0.1..0.1));
                blk.copy_from_slice(&v.to_bits().to_le_bytes());
            }
            GgmlType::I32 | GgmlType::Q5_0 | GgmlType::Q5_1 => unreachable!(),
            GgmlType::Iq1M => {
                let d_bits = f16::from_f32(rng.gen_range(0.001..0.01)).to_bits();
                for s in 0..4 {
                    let nib = ((d_bits >> (4 * s)) & 0xf) as u8;
                    blk[48 + 2 * s + 1] = (blk[48 + 2 * s + 1] & 0x0f) | (nib << 4);
                }
            }
            GgmlType::Mxfp4 => blk[0] = rng.gen_range(118..124),
            GgmlType::Nvfp4 => {
                for b in &mut blk[..4] {
                    *b = rng.gen_range(16..64);
                }
            }
            GgmlType::Q1_0
            | GgmlType::Q2_0
            | GgmlType::Iq2Xs
            | GgmlType::Iq3Xxs
            | GgmlType::Iq3S
            | GgmlType::Iq1S
            | GgmlType::Iq4Xs
            | GgmlType::Q4_0
            | GgmlType::Iq4Nl
            | GgmlType::Iq2S => put_f16(blk, 0, rng.gen_range(0.001..0.01)),
            GgmlType::Q5K => {
                put_f16(blk, 0, rng.gen_range(0.001..0.01));
                put_f16(blk, 2, rng.gen_range(0.001..0.01));
            }
            GgmlType::Q6K => put_f16(blk, 208, rng.gen_range(0.0001..0.001)),
        }
    }
    b
}

/// The scalar SGEMM accumulates a block with fused half operations. Both
/// operands have already been rounded to half, so their product is exact in
/// f64. Some half::f16::from_f64 implementations convert through f32. Use
/// round-to-odd at that intermediate precision to keep a value on the right
/// side of a half midpoint, then round to nearest even only once.
fn half_fma(a: f32, b: f32, acc: f16) -> f16 {
    let exact = f64::from(a) * f64::from(b) + acc.to_f64();
    let x = exact as f32;
    let odd = if x.to_bits() & 1 != 0 {
        x
    } else if f64::from(x) < exact {
        x.next_up()
    } else if f64::from(x) > exact {
        x.next_down()
    } else {
        x
    };
    f16::from_f32(odd)
}

#[test]
fn half_fma_preserves_the_side_of_a_rounding_midpoint() {
    // IQ2_XS, output 1076, column 1832 of the 2304-wide fixture below.
    let a = f16::from_bits(0x33bb).to_f32();
    let b = f16::from_bits(0xb973).to_f32();
    let acc = f16::from_bits(0xbe58);
    assert_eq!(f16::from_f32(a.mul_add(b, acc.to_f32())).to_bits(), 0xbf00);
    assert_eq!(half_fma(a, b, acc).to_bits(), 0xbf01);
}

#[test]
fn gemv_and_gemm_match_cpu_for_inkling2_types() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(45);
    for ty in [
        GgmlType::Mxfp4,
        GgmlType::Nvfp4,
        GgmlType::Q2_0,
        GgmlType::Iq2Xs,
        GgmlType::Iq3Xxs,
        GgmlType::Iq1S,
        GgmlType::Iq1M,
        GgmlType::Iq4Xs,
        GgmlType::Bf16,
        GgmlType::Iq2Xxs,
        GgmlType::Iq2S,
        GgmlType::Iq3S,
    ] {
        for (cols, rows) in [(2304usize, 72usize), (1152, 64)] {
            if !cols.is_multiple_of(ty.block_values()) {
                continue;
            }
            let raw = random_blocks(&mut rng, ty, rows * cols);
            let w = QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap();
            let cpu = mat(ty, &raw, rows, cols);
            for m in 1..=GEMV_MAX_ROWS {
                let x = f32s(&mut rng, m * cols, -1.0, 1.0);
                let tx = tensor(&ctx, &x);
                let y = zeros(&ctx, m * rows);
                run(&ctx, |p| gemv(&ctx, p, &w, &tx, &y, m).unwrap());
                let expected: Vec<f32> =
                    (0..m).flat_map(|i| cpu.mv(&x[i * cols..(i + 1) * cols])).collect();
                assert_close(&y.to_f32().unwrap(), &expected, 1e-4, 1e-4);
            }
            if cols.is_multiple_of(64) {
                let m = 37;
                let x = f32s(&mut rng, m * cols, -1.0, 1.0);
                let tx = tensor(&ctx, &x);
                let y = zeros(&ctx, m * rows);
                run(&ctx, |p| gemm(&ctx, p, &w, &tx, &y, m).unwrap());
                let expected: Vec<f32> = if ctx.matrix_units() {
                    let bf = |v: f32| half::bf16::from_f32(v).to_f32();
                    let bfw = bf;
                    let xbf: Vec<f32> = x.iter().map(|&v| bf(v)).collect();
                    let wbf: Vec<f32> = cpu.w.iter().map(|&v| bfw(v)).collect();
                    let wbf_ref = wbf.as_slice();
                    (0..m)
                        .flat_map(|i| {
                            let xr = &xbf[i * cols..(i + 1) * cols];
                            (0..rows).map(move |r| {
                                let wr = &wbf_ref[r * cols..(r + 1) * cols];
                                wr.iter().zip(xr).map(|(&a, &b)| a * b).sum::<f32>()
                            })
                        })
                        .collect()
                } else if ctx.matrix8_f16()
                    && matches!(ty, GgmlType::Mxfp4 | GgmlType::Nvfp4 | GgmlType::Bf16)
                {
                    // 8x8x8 FP16 -> F32 cooperative-matrix GEMM stages operands
                    // as f16 and accumulates directly in f32 (higher precision
                    // than sgemm.comp's 32-element f16 K-step sums).
                    let hf = |v: f32| {
                        half::f16::from_f32(v.clamp(-65504.0, 65504.0)).to_f32()
                    };
                    let xh: Vec<f32> = x.iter().map(|&v| hf(v)).collect();
                    let wh: Vec<f32> = cpu.w.iter().map(|&v| hf(v)).collect();
                    let wh_ref = wh.as_slice();
                    (0..m)
                        .flat_map(|i| {
                            let xr = &xh[i * cols..(i + 1) * cols];
                            (0..rows).map(move |r| {
                                let wr = &wh_ref[r * cols..(r + 1) * cols];
                                wr.iter().zip(xr).map(|(&a, &b)| a * b).sum::<f32>()
                            })
                        })
                        .collect()
                } else {
                    // Without matrix units, sgemm.comp stages operands as f16
                    // and widens 32-element f16 K-step sums into f32.
                    let hf = |v: f32| {
                        half::f16::from_f32(v.clamp(-65504.0, 65504.0)).to_f32()
                    };
                    let xh: Vec<f32> = x.iter().map(|&v| hf(v)).collect();
                    let wh: Vec<f32> = cpu.w.iter().map(|&v| hf(v)).collect();
                    let wh_ref = wh.as_slice();
                    (0..m)
                        .flat_map(|i| {
                            let xr = &xh[i * cols..(i + 1) * cols];
                            (0..rows).map(move |r| {
                                let wr = &wh_ref[r * cols..(r + 1) * cols];
                                wr.chunks_exact(32)
                                    .zip(xr.chunks_exact(32))
                                    .map(|(wc, xc)| {
                                        let mut s = half::f16::from_f32(0.0);
                                        for (&a, &b) in wc.iter().zip(xc) {
                                            s = half_fma(a, b, s);
                                        }
                                        s.to_f32()
                                    })
                                    .sum::<f32>()
                            })
                        })
                        .collect()
                };
                assert_close(&y.to_f32().unwrap(), &expected, 1e-3, 1e-3);
            }
        }
    }
}

/// Gemma 4's block types through the GEMV (every row count) and the
/// matrix-unit GEMM, at Gemma's widths (hidden 2816, shared FF 2112, local
/// heads 4096).
#[test]
fn gemv_and_gemm_match_cpu_for_gemma4_types() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(44);
    for ty in
        [GgmlType::Q4_0, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Iq4Nl, GgmlType::Iq2S]
    {
        for (cols, rows) in [(2816usize, 72usize), (2112, 40), (4096, 24)] {
            if !cols.is_multiple_of(ty.block_values()) {
                continue;
            }
            let raw = random_blocks(&mut rng, ty, rows * cols);
            let w = QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap();
            let cpu = mat(ty, &raw, rows, cols);
            for m in 1..=GEMV_MAX_ROWS {
                let x = f32s(&mut rng, m * cols, -1.0, 1.0);
                let tx = tensor(&ctx, &x);
                let y = zeros(&ctx, m * rows);
                run(&ctx, |p| gemv(&ctx, p, &w, &tx, &y, m).unwrap());
                let expected: Vec<f32> =
                    (0..m).flat_map(|i| cpu.mv(&x[i * cols..(i + 1) * cols])).collect();
                assert_close(&y.to_f32().unwrap(), &expected, 1e-4, 1e-4);
            }
            // Without matrix units the GEMM is sgemm.comp's, f32 throughout
            // (kernels::gemma4 gemms_without_matrix_units_match_cpu).
            if cols.is_multiple_of(64) && ctx.matrix_units() {
                // The GEMM rounds both operands to bfloat: so does the
                // reference.
                let m = 37;
                let x = f32s(&mut rng, m * cols, -1.0, 1.0);
                let tx = tensor(&ctx, &x);
                let y = zeros(&ctx, m * rows);
                run(&ctx, |p| gemm(&ctx, p, &w, &tx, &y, m).unwrap());
                // Weights and activations rounded to nearest even (native f2bf).
                let bf = |v: f32| half::bf16::from_f32(v).to_f32();
                let bfw = bf;
                let wb =
                    r::Mat { rows, cols, w: cpu.w.iter().map(|&v| bfw(v)).collect() };
                let xb: Vec<f32> = x.iter().map(|&v| bf(v)).collect();
                let expected: Vec<f32> =
                    (0..m).flat_map(|i| wb.mv(&xb[i * cols..(i + 1) * cols])).collect();
                assert_close(&y.to_f32().unwrap(), &expected, 1e-3, 1e-3);
            }
        }
    }
}

fn decoded(ty: GgmlType, raw: &[u8], values: usize) -> r::Mat {
    let _ = values;
    let n = raw.len() / ty.block_bytes() * ty.block_values();
    let mut w = vec![0f32; n];
    dequantize(ty, raw, &mut w).unwrap();
    r::Mat { rows: 0, cols: 0, w }
}

fn mat(ty: GgmlType, raw: &[u8], rows: usize, cols: usize) -> r::Mat {
    let mut m = decoded(ty, raw, rows * cols);
    m.rows = rows;
    m.cols = cols;
    m
}

fn run(ctx: &MetalContext, f: impl FnOnce(&ComputePass<'_>)) {
    let pass = ctx.begin().expect("pass");
    f(&pass);
    pass.commit_wait().expect("commit");
}

fn tensor(ctx: &MetalContext, v: &[f32]) -> Tensor {
    Tensor::from_f32(ctx, v, &[v.len()]).expect("tensor")
}

fn zeros(ctx: &MetalContext, n: usize) -> Tensor {
    Tensor::zeros(ctx, &[n], DType::F32).expect("zeros")
}

#[test]
fn gemv_matches_cpu_for_every_type_and_row_count() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(53);
    for ty in [
        GgmlType::Q8_0,
        GgmlType::Q4K,
        GgmlType::Q2K,
        GgmlType::Iq2Xxs,
        GgmlType::Bf16,
        GgmlType::F32,
    ] {
        for (cols, rows) in [(4096usize, 72usize), (2048, 40), (1536, 24), (256, 100)] {
            if !cols.is_multiple_of(ty.block_values()) {
                continue;
            }
            let raw = random_blocks(&mut rng, ty, rows * cols);
            let w = QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap();
            let cpu = mat(ty, &raw, rows, cols);
            for m in 1..=GEMV_MAX_ROWS {
                let x = f32s(&mut rng, m * cols, -1.0, 1.0);
                let tx = tensor(&ctx, &x);
                let ty_out = zeros(&ctx, m * rows);
                run(&ctx, |p| gemv(&ctx, p, &w, &tx, &ty_out, m).unwrap());
                let expected: Vec<f32> =
                    (0..m).flat_map(|i| cpu.mv(&x[i * cols..(i + 1) * cols])).collect();
                assert_close(&ty_out.to_f32().unwrap(), &expected, 1e-4, 1e-4);
            }
        }
    }
}

/// Read each signed magnitude in isolation so cancellation cannot hide a
/// swapped half or an incorrect parity bit in the IQ2_XXS sign expansion.
#[test]
fn gemv_iq2_xxs_all_sign_codes_match_cpu() {
    let ctx = ctx();
    let ty = GgmlType::Iq2Xxs;
    let (rows, cols) = (128, ty.block_values());
    let mut raw = vec![0u8; rows * ty.block_bytes()];
    for (signs, block) in raw.chunks_exact_mut(ty.block_bytes()).enumerate() {
        block[..2].copy_from_slice(&f16::ONE.to_le_bytes());
        // The first group has four grid indices followed by four seven-bit
        // sign codes and a four-bit scale. Probe the first index and code.
        block[2] = (2 * signs + 1) as u8;
        block[6] = signs as u8;
    }
    let w = QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap();
    let cpu = mat(ty, &raw, rows, cols);
    let mut x = vec![0.0; 8 * cols];
    for i in 0..8 {
        x[i * cols + i] = 1.0;
    }
    let tx = tensor(&ctx, &x);
    let y = zeros(&ctx, 8 * rows);
    run(&ctx, |p| gemv(&ctx, p, &w, &tx, &y, 8).unwrap());
    let expected: Vec<_> = x.chunks_exact(cols).flat_map(|row| cpu.mv(row)).collect();
    assert_eq!(y.to_f32().unwrap(), expected);
}

#[test]
fn gemv_bf16_r2_and_q4_0_r4_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(5304);
    // BF16 r2 (m=1..8, rows>=1024), or cmat_bf16 on Linux matrix-unit GPUs,
    // including odd tail rows.
    let (cols, rows) = (1024usize, 1029usize);
    let raw = random_blocks(&mut rng, GgmlType::Bf16, rows * cols);
    let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Bf16, cols, rows).unwrap();
    let cpu = mat(GgmlType::Bf16, &raw, rows, cols);
    let x = f32s(&mut rng, 8 * cols, -1.0, 1.0);
    let x_ref: Vec<f32> = if cfg!(target_os = "linux")
        && ctx.matrix_units()
        && cmat_bf16_dispatch_enabled()
    {
        x.iter().map(|&v| half::bf16::from_f32(v).to_f32()).collect()
    } else {
        x.clone()
    };
    let mut first = None;
    for m in 1..=8 {
        let tx = tensor(&ctx, &x[..m * cols]);
        let out = zeros(&ctx, m * rows);
        run(&ctx, |p| gemv(&ctx, p, &w, &tx, &out, m).unwrap());
        let expected: Vec<f32> =
            (0..m).flat_map(|i| cpu.mv(&x_ref[i * cols..(i + 1) * cols])).collect();
        assert_close(&out.to_f32().unwrap(), &expected, 1e-4, 1e-4);
        let row = out.view(0, &[rows]).unwrap();
        assert!(
            first.get_or_insert_with(|| row.raw_bytes().to_vec()).as_slice()
                == row.raw_bytes(),
            "BF16 logits changed at width {m}"
        );
    }
    // Q4_0 m=1 r4 (rows >= 32768, odd tail).
    let (qcols, qrows) = (1024usize, 32771usize);
    let qraw = random_blocks(&mut rng, GgmlType::Q4_0, qrows * qcols);
    let qw = QWeight::from_bytes(&ctx, &qraw, GgmlType::Q4_0, qcols, qrows).unwrap();
    let qcpu = mat(GgmlType::Q4_0, &qraw, qrows, qcols);
    let qx = f32s(&mut rng, qcols, -1.0, 1.0);
    let tqx = tensor(&ctx, &qx);
    let qout = zeros(&ctx, qrows);
    run(&ctx, |p| gemv(&ctx, p, &qw, &tqx, &qout, 1).unwrap());
    let qexp = qcpu.mv(&qx);
    assert_close(&qout.to_f32().unwrap(), &qexp, 1e-4, 1e-4);
}

#[test]
fn gemv_grouped_matches_cpu() {
    // attn_k_b's shape: 64 heads x 512 rows of 256, input per head; Q5_K
    // at all 64 heads is past the two-rows-a-subgroup threshold (32768
    // rows), which grouped inputs must not take.
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(54);
    let (per, cols) = (512, 256);
    for (ty, heads) in [(GgmlType::Q8_0, 8), (GgmlType::Q5K, 64)] {
        let raw = random_blocks(&mut rng, ty, heads * per * cols);
        let w = QWeight::from_bytes(&ctx, &raw, ty, cols, heads * per).unwrap();
        let cpu = mat(ty, &raw, heads * per, cols);
        for m in [1, 3] {
            let x = f32s(&mut rng, m * heads * cols, -1.0, 1.0);
            let tx = tensor(&ctx, &x);
            let out = zeros(&ctx, m * heads * per);
            let layout = GemvLayout {
                x_group: per,
                x_row_stride: heads * cols,
                y_row_stride: heads * per,
            };
            run(&ctx, |p| gemv_with(&ctx, p, &w, &tx, &out, m, layout).unwrap());
            let expected: Vec<f32> = (0..m)
                .flat_map(|i| {
                    cpu.mv_grouped(&x[i * heads * cols..(i + 1) * heads * cols], per)
                })
                .collect();
            assert_close(&out.to_f32().unwrap(), &expected, 1e-4, 1e-4);
        }
    }
}

/// The routed gate/up over f16 activations (decode rows of DeepSeek V4)
/// against the f32-activation kernel: six rows of six slots, within f16's
/// rounding of the activations.
#[test]
fn moe_xh_matches_f32_kernel() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(81);
    let (experts, hidden, ff, used, m) = (12, 512, 256, 6, 6);
    let mk = |rng: &mut StdRng, ty, cols, rows| {
        let raw = random_blocks(rng, ty, rows * cols);
        QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap()
    };
    let gw = mk(&mut rng, GgmlType::Iq2Xxs, hidden, experts * ff);
    let uw = mk(&mut rng, GgmlType::Iq2Xxs, hidden, experts * ff);
    let x = tensor(&ctx, &f32s(&mut rng, m * hidden, -2.0, 2.0));
    let sel: Vec<u32> =
        (0..m * used).map(|s| ((s * 7 + s / used) % experts) as u32).collect();
    let tsel =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[sel.len()], DType::U32)
            .unwrap();
    let tw = tensor(&ctx, &f32s(&mut rng, m * used, 0.1, 0.6));
    let (mid, mid_h) = (zeros(&ctx, m * used * ff), zeros(&ctx, m * used * ff));
    let xh = Tensor::zeros(&ctx, &[m * hidden], DType::F16).unwrap();
    run(&ctx, |p| {
        moe_gate_up(&ctx, p, &gw, &uw, ff, &x, &tsel, &tw, &mid, m, used, 10.0)
            .unwrap();
        crate::kernels::deepseek4::x_f16_iq2(&ctx, p, &x, &xh, m, hidden).unwrap();
        p.memory_barrier().unwrap();
        moe_gate_up_xh(&ctx, p, &gw, &uw, ff, &xh, &tsel, &tw, &mid_h, m, used, 10.0)
            .unwrap();
    });
    let (a, b) = (mid_h.to_f32().unwrap(), mid.to_f32().unwrap());
    let scale = (b.iter().map(|v| v * v).sum::<f32>() / b.len() as f32).sqrt();
    for (k, (x, y)) in a.iter().zip(&b).enumerate() {
        // f16 activations: a half-ulp (2^-12) per product, with cancellation.
        assert!((x - y).abs() <= 5e-3 * scale + 1e-3 * y.abs(), "mid {k}: {x} vs {y}");
    }
}

/// GLM's decode and verify steps run the IQ2_XXS gate/up over f16
/// activations for one to four rows. At GLM's widths (4 096 in, 2 048 out,
/// eight slots), each row of an m-row call, the f16 conversion and the
/// gate/up, has the same bits as a one-row call on that row alone, for rows
/// sharing experts in other orders; and neither writes past its rows.
#[test]
fn moe_xh_rows_match_one_row_exactly() {
    use crate::kernels::deepseek4::x_f16_iq2;
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(82);
    let (experts, hidden, ff, used, limit) = (10, 4096, 2048, 8, 10.0);
    let mk = |rng: &mut StdRng| {
        let raw = random_blocks(rng, GgmlType::Iq2Xxs, experts * ff * hidden);
        QWeight::from_bytes(&ctx, &raw, GgmlType::Iq2Xxs, hidden, experts * ff).unwrap()
    };
    let (gw, uw) = (mk(&mut rng), mk(&mut rng));
    const GUARD: f32 = -7.25;
    let guarded_h = |n: usize| {
        let bits = vec![f16::from_f32(GUARD).to_bits(); n];
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&bits), &[n], DType::F16).unwrap()
    };
    let guarded = |n: usize| tensor(&ctx, &vec![GUARD; n]);
    let tail_is_guard = |t: &Tensor, from: usize, what: &str| {
        let v = t.to_f32().unwrap();
        assert!(v[from..].iter().all(|&x| x == GUARD), "{what}: written past its rows");
    };
    for m in 1..=4 {
        let x = f32s(&mut rng, m * hidden, -4.0, 4.0);
        let tx = tensor(&ctx, &x);
        // Each row's eight experts are distinct; rows share them in other
        // orders.
        let sel: Vec<u32> = (0..m * used)
            .map(|s| ((3 * (s % used) + 7 * (s / used)) % experts) as u32)
            .collect();
        let tsel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel),
            &[sel.len()],
            DType::U32,
        )
        .unwrap();
        let tw = tensor(&ctx, &f32s(&mut rng, m * used, 0.1, 0.6));
        let (xh, mid) = (guarded_h((m + 1) * hidden), guarded((m * used + 1) * ff));
        run(&ctx, |p| {
            x_f16_iq2(&ctx, p, &tx, &xh, m, hidden).unwrap();
            p.memory_barrier().unwrap();
            moe_gate_up_xh(
                &ctx, p, &gw, &uw, ff, &xh, &tsel, &tw, &mid, m, used, limit,
            )
            .unwrap();
        });
        tail_is_guard(&xh, m * hidden, "f16 activations");
        tail_is_guard(&mid, m * used * ff, "gate/up");
        assert!(mid.to_f32().unwrap()[..m * used * ff].iter().all(|v| v.is_finite()));
        for i in 0..m {
            let xi = tensor(&ctx, &x[i * hidden..(i + 1) * hidden]);
            let si = tsel.view(i * used, &[used]).unwrap();
            let wi = tw.view(i * used, &[used]).unwrap();
            let (xh1, mid1) = (guarded_h(2 * hidden), guarded((used + 1) * ff));
            run(&ctx, |p| {
                x_f16_iq2(&ctx, p, &xi, &xh1, 1, hidden).unwrap();
                p.memory_barrier().unwrap();
                moe_gate_up_xh(
                    &ctx, p, &gw, &uw, ff, &xh1, &si, &wi, &mid1, 1, used, limit,
                )
                .unwrap();
            });
            tail_is_guard(&xh1, hidden, "one-row f16 activations");
            tail_is_guard(&mid1, used * ff, "one-row gate/up");
            let (h, h1) = (2 * hidden, 4 * used * ff);
            assert!(
                xh.contents()[i * h..(i + 1) * h] == xh1.contents()[..h],
                "m={m} row {i}: f16 activations"
            );
            assert!(
                mid.contents()[i * h1..(i + 1) * h1] == mid1.contents()[..h1],
                "m={m} row {i}: gate/up"
            );
        }
    }
}

/// The Q8_0 GEMV with two weight rows a subgroup (DeepSeek V4's q_b) and
/// the one-row-a-subgroup kernel, both against an f64 reference: 1 to 8
/// activation rows; sets of different heights (96 and an odd 37; 1, 15, 16
/// and 17 in one dispatch: a single row and a partial, a whole and a
/// spilling 16-row threadgroup); blocks with negative scales; a padded
/// output stride; and grouped inputs whose 8-row groups end inside a
/// threadgroup. Each output within 2^-20 of the sum of its products'
/// magnitudes (the outputs cancel heavily: random signs over 1 024 terms),
/// and the new kernel's relative L2 error at most 1.5 times the old one's.
/// The same products in the same task order, associated differently by the
/// compiler (ds4_q_b_against_f64 does the same on real weights).
#[test]
fn gemv_r2_matches_gemv() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(87);
    let cols = 1024;
    let mk = |rng: &mut StdRng, rows: usize, negative: bool| {
        let mut raw = random_blocks(rng, GgmlType::Q8_0, rows * cols);
        if negative {
            // Every third block's f16 scale negated.
            for b in (0..raw.len() / 34).step_by(3) {
                raw[b * 34 + 1] ^= 0x80;
            }
        }
        let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, cols, rows).unwrap();
        (w, mat(GgmlType::Q8_0, &raw, rows, cols))
    };
    // Both kernels' outputs (`y_old`, `y_new`) of weight `w` against f64.
    let check = |w: &r::Mat,
                 x: &[f32],
                 m: usize,
                 l: GemvLayout,
                 y_old: &Tensor,
                 y_new: &Tensor| {
        let stride = if l.y_row_stride == 0 { w.rows } else { l.y_row_stride };
        let (yo, yn) = (y_old.to_f32().unwrap(), y_new.to_f32().unwrap());
        let (mut e_old, mut e_new, mut norm) = (0f64, 0f64, 0f64);
        for i in 0..m {
            for n in 0..w.rows {
                let xs = &x[i * l.x_row_stride + (n / l.x_group) * cols..][..cols];
                let (mut sum, mut mag) = (0f64, 0f64);
                for (a, b) in w.row(n).iter().zip(xs) {
                    let t = f64::from(*a) * f64::from(*b);
                    sum += t;
                    mag += t.abs();
                }
                let (o, nw) =
                    (f64::from(yo[i * stride + n]), f64::from(yn[i * stride + n]));
                let bound = mag * 2f64.powi(-20);
                assert!(
                    (o - sum).abs() <= bound,
                    "old ({i}, {n}): {o} vs {sum} (bound {bound})"
                );
                assert!(
                    (nw - sum).abs() <= bound,
                    "new ({i}, {n}): {nw} vs {sum} (bound {bound})"
                );
                e_old += (o - sum).powi(2);
                e_new += (nw - sum).powi(2);
                norm += sum * sum;
            }
        }
        let (e_old, e_new) = ((e_old / norm).sqrt(), (e_new / norm).sqrt());
        assert!(
            e_new <= 1.5 * e_old + 1e-12,
            "relative L2: new {e_new:e}, old {e_old:e}"
        );
    };
    let sets: Vec<Vec<(QWeight, r::Mat)>> = vec![
        vec![mk(&mut rng, 96, true), mk(&mut rng, 37, false)],
        [1, 15, 16, 17].iter().map(|&r| mk(&mut rng, r, false)).collect(),
    ];
    for ws in &sets {
        for m in 1..=8 {
            let x = f32s(&mut rng, m * cols, -2.0, 2.0);
            let tx = tensor(&ctx, &x);
            let ys: Vec<(Tensor, Tensor)> = ws
                .iter()
                .map(|(w, _)| (zeros(&ctx, m * w.rows), zeros(&ctx, m * w.rows)))
                .collect();
            let a: Vec<(&QWeight, &Tensor)> =
                ws.iter().zip(&ys).map(|((w, _), y)| (w, &y.0)).collect();
            let b: Vec<(&QWeight, &Tensor)> =
                ws.iter().zip(&ys).map(|((w, _), y)| (w, &y.1)).collect();
            run(&ctx, |p| {
                gemv_sets(&ctx, p, &a, &tx, m).unwrap();
                gemv_sets_r2(&ctx, p, &b, &tx, m).unwrap();
            });
            for ((w, cpu), (y, z)) in ws.iter().zip(&ys) {
                let l =
                    GemvLayout { x_group: w.rows, x_row_stride: cols, y_row_stride: 0 };
                check(cpu, &x, m, l, y, z);
            }
        }
    }
    // A padded output stride: 40 rows written 45 apart.
    let (w, cpu) = mk(&mut rng, 40, true);
    let m = 3;
    let x = f32s(&mut rng, m * cols, -2.0, 2.0);
    let tx = tensor(&ctx, &x);
    let l = GemvLayout { x_group: 40, x_row_stride: cols, y_row_stride: 45 };
    let (y, z) = (zeros(&ctx, m * 45), zeros(&ctx, m * 45));
    run(&ctx, |p| {
        gemv_with(&ctx, p, &w, &tx, &y, m, l).unwrap();
        gemv_with_r2(&ctx, p, &w, &tx, &z, m, l).unwrap();
    });
    check(&cpu, &x, m, l, &y, &z);
    // Grouped: 6 groups of 8 weight rows, each over its own 1024 inputs (a
    // 16-row threadgroup takes two groups).
    let (groups, per) = (6, 8);
    let (wg, cpu) = mk(&mut rng, groups * per, false);
    let m = 6;
    let x = f32s(&mut rng, m * groups * cols, -2.0, 2.0);
    let tx = tensor(&ctx, &x);
    let l = GemvLayout {
        x_group: per,
        x_row_stride: groups * cols,
        y_row_stride: groups * per,
    };
    let (y, z) = (zeros(&ctx, m * groups * per), zeros(&ctx, m * groups * per));
    run(&ctx, |p| {
        gemv_with(&ctx, p, &wg, &tx, &y, m, l).unwrap();
        gemv_with_r2(&ctx, p, &wg, &tx, &z, m, l).unwrap();
    });
    check(&cpu, &x, m, l, &y, &z);
}

#[test]
fn moe_gate_up_and_down_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(55);
    let (experts, hidden, ff, used) = (12, 512, 256, 8);
    let g_raw = random_blocks(&mut rng, GgmlType::Iq2Xxs, experts * ff * hidden);
    let u_raw = random_blocks(&mut rng, GgmlType::Iq2Xxs, experts * ff * hidden);
    let d_raw = random_blocks(&mut rng, GgmlType::Q2K, experts * hidden * ff);
    let gw = QWeight::from_bytes(&ctx, &g_raw, GgmlType::Iq2Xxs, hidden, experts * ff)
        .unwrap();
    let uw = QWeight::from_bytes(&ctx, &u_raw, GgmlType::Iq2Xxs, hidden, experts * ff)
        .unwrap();
    let dw =
        QWeight::from_bytes(&ctx, &d_raw, GgmlType::Q2K, ff, experts * hidden).unwrap();
    let gc = mat(GgmlType::Iq2Xxs, &g_raw, experts * ff, hidden);
    let uc = mat(GgmlType::Iq2Xxs, &u_raw, experts * ff, hidden);
    let dc = mat(GgmlType::Q2K, &d_raw, experts * hidden, ff);
    let m = 2;
    let x = f32s(&mut rng, m * hidden, -2.0, 2.0);
    let sel: Vec<u32> =
        (0..m * used).map(|s| ((s * 5 + s / used) % experts) as u32).collect();
    let wts = f32s(&mut rng, m * used, 0.1, 0.6);
    let tx = tensor(&ctx, &x);
    let tsel =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[sel.len()], DType::U32)
            .unwrap();
    let tw = tensor(&ctx, &wts);
    let mid = zeros(&ctx, m * used * ff);
    let out = zeros(&ctx, m * hidden);
    let limit = 0.05;
    run(&ctx, |p| {
        moe_gate_up(&ctx, p, &gw, &uw, ff, &tx, &tsel, &tw, &mid, m, used, limit)
            .unwrap();
        moe_down(&ctx, p, &dw, hidden, &mid, &tsel, None, &out, m, used).unwrap();
    });
    let mut emid = vec![0f32; m * used * ff];
    let mut eout = vec![0f32; m * hidden];
    for i in 0..m {
        let xi = &x[i * hidden..(i + 1) * hidden];
        for s in 0..used {
            let e = sel[i * used + s] as usize;
            for row in 0..ff {
                let g = r::dot(gc.row(e * ff + row), xi);
                let u = r::dot(uc.row(e * ff + row), xi);
                emid[(i * used + s) * ff + row] =
                    r::swiglu(g, u, limit) * wts[i * used + s];
            }
        }
        for row in 0..hidden {
            eout[i * hidden + row] = (0..used)
                .map(|s| {
                    let e = sel[i * used + s] as usize;
                    r::dot(
                        dc.row(e * hidden + row),
                        &emid[(i * used + s) * ff..(i * used + s + 1) * ff],
                    )
                })
                .sum();
        }
    }
    assert_close(&mid.to_f32().unwrap(), &emid, 1e-5, 1e-4);
    assert_close(&out.to_f32().unwrap(), &eout, 1e-5, 1e-3);
    // With the shared expert's output added in place: exactly routed + add.
    let shared = f32s(&mut rng, m * hidden, -1.0, 1.0);
    let both = tensor(&ctx, &shared);
    run(&ctx, |p| {
        moe_down(&ctx, p, &dw, hidden, &mid, &tsel, Some(&both), &both, m, used)
            .unwrap()
    });
    let routed = out.to_f32().unwrap();
    let expect: Vec<f32> = routed.iter().zip(&shared).map(|(a, b)| a + b).collect();
    assert_eq!(both.to_f32().unwrap(), expect);
}

/// The two-row expert kernels (gate/up: an expert both rows picked decoded once)
/// give each row exactly what the one-row kernels give it, for selections
/// sharing 0, 1, 3 and 8 experts in any order, with and without the added
/// shared-expert output.
#[test]
fn moe_two_rows_match_one_row_exactly() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(56);
    let (experts, hidden, ff, used) = (20, 512, 256, 8);
    let g_raw = random_blocks(&mut rng, GgmlType::Iq2Xxs, experts * ff * hidden);
    let u_raw = random_blocks(&mut rng, GgmlType::Iq2Xxs, experts * ff * hidden);
    let d_raw = random_blocks(&mut rng, GgmlType::Q2K, experts * hidden * ff);
    let gw = QWeight::from_bytes(&ctx, &g_raw, GgmlType::Iq2Xxs, hidden, experts * ff)
        .unwrap();
    let uw = QWeight::from_bytes(&ctx, &u_raw, GgmlType::Iq2Xxs, hidden, experts * ff)
        .unwrap();
    let dw =
        QWeight::from_bytes(&ctx, &d_raw, GgmlType::Q2K, ff, experts * hidden).unwrap();
    let x = f32s(&mut rng, 2 * hidden, -2.0, 2.0);
    let add = f32s(&mut rng, 2 * hidden, -1.0, 1.0);
    let wts = f32s(&mut rng, 2 * used, 0.1, 0.6);
    let row0: Vec<u32> = vec![3, 7, 0, 12, 19, 5, 9, 14];
    let cases: [Vec<u32>; 5] = [
        vec![1, 2, 4, 6, 8, 10, 11, 13],
        vec![1, 2, 4, 6, 8, 10, 11, 3],
        vec![14, 2, 12, 6, 8, 3, 11, 13],
        vec![14, 9, 5, 19, 12, 0, 7, 3],
        vec![3, 7, 0, 12, 19, 5, 9, 14],
    ];
    for (c, row1) in cases.iter().enumerate() {
        let sel: Vec<u32> = row0.iter().chain(row1).copied().collect();
        let u32t = |v: &[u32]| {
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(v), &[v.len()], DType::U32)
                .unwrap()
        };
        let tsel = u32t(&sel);
        let tx = tensor(&ctx, &x);
        let tw = tensor(&ctx, &wts);
        for with_add in [false, true] {
            // Both rows at once.
            let mid = zeros(&ctx, 2 * used * ff);
            let out = tensor(&ctx, &add);
            run(&ctx, |p| {
                moe_gate_up(
                    &ctx, p, &gw, &uw, ff, &tx, &tsel, &tw, &mid, 2, used, 0.05,
                )
                .unwrap();
                p.memory_barrier().unwrap();
                let a = with_add.then_some(&out);
                moe_down(&ctx, p, &dw, hidden, &mid, &tsel, a, &out, 2, used).unwrap();
            });
            // Each row alone.
            let mid_all = mid.to_f32().unwrap();
            let out_all = out.to_f32().unwrap();
            for i in 0..2 {
                let xi = tensor(&ctx, &x[i * hidden..(i + 1) * hidden]);
                let si = u32t(&sel[i * used..(i + 1) * used]);
                let wi = tensor(&ctx, &wts[i * used..(i + 1) * used]);
                let mi = zeros(&ctx, used * ff);
                let oi = tensor(&ctx, &add[i * hidden..(i + 1) * hidden]);
                run(&ctx, |p| {
                    moe_gate_up(
                        &ctx, p, &gw, &uw, ff, &xi, &si, &wi, &mi, 1, used, 0.05,
                    )
                    .unwrap();
                    p.memory_barrier().unwrap();
                    let a = with_add.then_some(&oi);
                    moe_down(&ctx, p, &dw, hidden, &mi, &si, a, &oi, 1, used).unwrap();
                });
                assert_eq!(
                    mi.to_f32().unwrap(),
                    &mid_all[i * used * ff..(i + 1) * used * ff],
                    "case {c} row {i}: mid"
                );
                assert_eq!(
                    oi.to_f32().unwrap(),
                    &out_all[i * hidden..(i + 1) * hidden],
                    "case {c} row {i} add {with_add}: out"
                );
            }
        }
    }
}

/// glm53_top_prob against the CPU softmax maximum.
#[test]
fn top_prob_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(58);
    for (n, spread) in [(154_880usize, 12.0f32), (1000, 1.0), (5, 40.0)] {
        let l = f32s(&mut rng, n, -spread, spread);
        let tl = tensor(&ctx, &l);
        let out = zeros(&ctx, 1);
        run(&ctx, |p| top_prob(&ctx, p, &tl, &out, n).unwrap());
        let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let z: f64 = l.iter().map(|&v| f64::from(v - mx).exp()).sum();
        let got = out.to_f32().unwrap()[0];
        assert!(
            (f64::from(got) - 1.0 / z).abs() <= 1e-5 / z,
            "n={n}: {got} vs {}",
            1.0 / z
        );
    }
}

#[test]
fn router_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(56);
    let (m, e, k) = (3, 288, 8);
    let logits = f32s(&mut rng, m * e, -4.0, 4.0);
    let bias = f32s(&mut rng, e, -0.05, 0.05);
    let (tl, tb) = (tensor(&ctx, &logits), tensor(&ctx, &bias));
    let sel = Tensor::zeros(&ctx, &[m * k], DType::U32).unwrap();
    let w = zeros(&ctx, m * k);
    run(&ctx, |p| router_topk(&ctx, p, &tl, &tb, &sel, &w, m, e, k, 2.5).unwrap());
    let gsel = sel.to_u32().unwrap();
    let gw = w.to_f32().unwrap();
    for i in 0..m {
        let (esel, ew) = r::route(&logits[i * e..(i + 1) * e], &bias, k, 2.5);
        assert_eq!(
            gsel[i * k..(i + 1) * k],
            esel.iter().map(|&v| v as u32).collect::<Vec<_>>()[..]
        );
        assert_close(&gw[i * k..(i + 1) * k], &ew, 1e-6, 1e-5);
    }
}

#[test]
fn rmsnorm_hc_pre_post_mean_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(57);
    let cfg = crate::glm53::Config::glm53_flash();
    let (m, hidden) = (2, cfg.hidden);
    let h = f32s(&mut rng, m * 4 * hidden, -3.0, 3.0);
    let fn_raw = random_blocks(&mut rng, GgmlType::Bf16, 24 * 4 * hidden);
    let fn_w =
        QWeight::from_bytes(&ctx, &fn_raw, GgmlType::Bf16, 4 * hidden, 24).unwrap();
    let fn_cpu = mat(GgmlType::Bf16, &fn_raw, 24, 4 * hidden);
    let scale = [0.8f32, 1.2, 1.7];
    let base = f32s(&mut rng, 24, -0.5, 0.5);
    let norm = f32s(&mut rng, hidden, 0.5, 1.5);
    let block = f32s(&mut rng, m * hidden, -1.0, 1.0);
    let th = tensor(&ctx, &h);
    let flat = zeros(&ctx, m * 4 * hidden);
    let mix = zeros(&ctx, m * 24);
    let (tsc, tba, tno) =
        (tensor(&ctx, &scale), tensor(&ctx, &base), tensor(&ctx, &norm));
    let split = zeros(&ctx, m * 24);
    let xn = zeros(&ctx, m * hidden);
    let tblock = tensor(&ctx, &block);
    let post_out = zeros(&ctx, m * 4 * hidden);
    let mean = zeros(&ctx, m * hidden);
    run(&ctx, |p| {
        rmsnorm(&ctx, p, &th, None, &flat, m, 4 * hidden, cfg.rms_eps).unwrap();
        gemv(&ctx, p, &fn_w, &flat, &mix, m).unwrap();
        hc_pre(
            &ctx,
            p,
            &mix,
            &tsc,
            &tba,
            &th,
            &tno,
            &split,
            &xn,
            m,
            hidden,
            20,
            1e-6,
            cfg.rms_eps,
        )
        .unwrap();
        hc_post(&ctx, p, &th, &tblock, &split, &post_out, m, hidden).unwrap();
        hc_mean(&ctx, p, &th, &mean, m, hidden).unwrap();
    });
    let gxn = xn.to_f32().unwrap();
    let gsplit = split.to_f32().unwrap();
    let gpost = post_out.to_f32().unwrap();
    let gmean = mean.to_f32().unwrap();
    for i in 0..m {
        let hi = &h[i * 4 * hidden..(i + 1) * 4 * hidden];
        let (exn, epost, ecomb) = r::hc_pre(&cfg, hi, &fn_cpu, &scale, &base, &norm);
        assert_close(&gxn[i * hidden..(i + 1) * hidden], &exn, 1e-4, 1e-3);
        assert_close(&gsplit[i * 24 + 4..i * 24 + 8], &epost, 1e-5, 1e-4);
        assert_close(&gsplit[i * 24 + 8..i * 24 + 24], &ecomb, 1e-5, 1e-4);
        // Post from the GPU's own split, so it is checked on its own.
        let gp = &gsplit[i * 24 + 4..i * 24 + 8];
        let gc = &gsplit[i * 24 + 8..i * 24 + 24];
        let ep = r::hc_post(hi, &block[i * hidden..(i + 1) * hidden], gp, gc, 4);
        assert_close(&gpost[i * 4 * hidden..(i + 1) * 4 * hidden], &ep, 1e-5, 1e-5);
        let em: Vec<f32> = (0..hidden)
            .map(|d| (0..4).map(|s| hi[s * hidden + d] * 0.25).sum())
            .collect();
        assert_close(&gmean[i * hidden..(i + 1) * hidden], &em, 1e-6, 1e-6);
    }
}

#[test]
fn embed_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(58);
    let (vocab, hidden) = (50, 4096);
    let raw = random_blocks(&mut rng, GgmlType::Q8_0, vocab * hidden);
    let table = QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, hidden, vocab).unwrap();
    let cpu = mat(GgmlType::Q8_0, &raw, vocab, hidden);
    let toks = [7u32, 0, 49];
    let tt = Tensor::from_bytes(&ctx, bytemuck::cast_slice(&toks), &[3], DType::U32)
        .unwrap();
    let out = zeros(&ctx, 3 * 4 * hidden);
    run(&ctx, |p| embed(&ctx, p, &table, &tt, &out, 3).unwrap());
    let expected: Vec<f32> =
        toks.iter().flat_map(|&t| cpu.row(t as usize).repeat(4)).collect();
    assert_eq!(out.to_f32().unwrap(), expected);
}

struct KdaCase {
    q_conv: Vec<f32>,
    k_conv: Vec<f32>,
    v_conv: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    o_norm: Vec<f32>,
}

fn kda_case(rng: &mut StdRng, heads: usize) -> KdaCase {
    let p = heads * 128;
    KdaCase {
        q_conv: f32s(rng, p * 4, -0.6, 0.6),
        k_conv: f32s(rng, p * 4, -0.6, 0.6),
        v_conv: f32s(rng, p * 4, -0.6, 0.6),
        a_log: f32s(rng, heads, -1.0, 1.0),
        dt_bias: f32s(rng, p, -1.0, 1.0),
        o_norm: f32s(rng, 128, 0.5, 1.5),
    }
}

/// Runs `tokens` KDA tokens on the GPU in chunks of `chunk` rows and on the
/// CPU one by one.
fn kda_compare(tokens: usize, chunk: usize, seed: u64) {
    kda_compare_gates(tokens, chunk, seed, -3.0, 3.0);
}

/// [`kda_compare`] with the raw gates drawn from `gate_lo..gate_hi`.
fn kda_compare_gates(
    tokens: usize,
    chunk: usize,
    seed: u64,
    gate_lo: f32,
    gate_hi: f32,
) {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut cfg = crate::glm53::Config::glm53_flash();
    let heads = 4;
    cfg.kda_heads = heads;
    let p = heads * 128;
    let c = kda_case(&mut rng, heads);
    let t = |v: &Vec<f32>| tensor(&ctx, v);
    let (qc, kc, vc, al, dt, on) = (
        t(&c.q_conv),
        t(&c.k_conv),
        t(&c.v_conv),
        t(&c.a_log),
        t(&c.dt_bias),
        t(&c.o_norm),
    );
    let params = KdaParams {
        q_conv: &qc,
        k_conv: &kc,
        v_conv: &vc,
        a_log: &al,
        dt_bias: &dt,
        o_norm: &on,
        heads,
        lower_bound: -5.0,
        eps: 1e-5,
    };
    let conv_state = zeros(&ctx, 9 * p);
    let state = zeros(&ctx, heads * 128 * 128);
    let mut st = r::KdaState::new(&cfg);
    let cp = r::KdaParams {
        q_conv: &c.q_conv,
        k_conv: &c.k_conv,
        v_conv: &c.v_conv,
        a_log: &c.a_log,
        dt_bias: &c.dt_bias,
        o_norm: &c.o_norm,
    };
    let mut done = 0;
    while done < tokens {
        let n = chunk.min(tokens - done);
        let q = f32s(&mut rng, n * p, -2.0, 2.0);
        let k = f32s(&mut rng, n * p, -2.0, 2.0);
        let v = f32s(&mut rng, n * p, -2.0, 2.0);
        let g = f32s(&mut rng, n * p, gate_lo, gate_hi);
        let b = f32s(&mut rng, n * heads, -2.0, 2.0);
        let og = f32s(&mut rng, n * p, -2.0, 2.0);
        let (tq, tk, tv, tg, tb, tog) = (t(&q), t(&k), t(&v), t(&g), t(&b), t(&og));
        let out = zeros(&ctx, n * p);
        let edges = zeros(&ctx, kda_edges_len(n, heads));
        let inputs = KdaInputs {
            q: &tq,
            k: &tk,
            v: &tv,
            gate: &tg,
            beta: &tb,
            out_gate: &tog,
            edges: Some(&edges),
        };
        run(&ctx, |pass| {
            kda(&ctx, pass, &params, &inputs, &conv_state, &state, &out, n, None)
                .unwrap()
        });
        let got = out.to_f32().unwrap();
        for j in 0..n {
            let s = j * p..(j + 1) * p;
            let e = r::kda_step(
                &cfg,
                &mut st,
                &cp,
                &q[s.clone()],
                &k[s.clone()],
                &v[s.clone()],
                &g[s.clone()],
                &b[j * heads..(j + 1) * heads],
                &og[s.clone()],
            );
            assert_close(&got[s], &e, 2e-4, 2e-3);
        }
        done += n;
    }
    assert_close(&state.to_f32().unwrap(), &st.s, 1e-4, 1e-3);
}

/// Prompt runs of more than KDA_CHUNK rows take the chunked form: whole
/// and partial chunks, a run continuing another's state, and gates at the
/// decay's extremes (the strongest decay is where the chunked form's
/// factors are largest).
#[test]
fn kda_chunked_form_matches_cpu() {
    kda_compare_gates(130, 65, 61, -3.0, 3.0);
    kda_compare_gates(100, 100, 62, -3.0, 3.0);
    kda_compare_gates(128, 64, 63, 20.0, 30.0);
    kda_compare_gates(66, 33, 64, -30.0, -20.0);
}

/// KDA from a nonzero state and conv window through runs of `runs` rows
/// (`Some(r)`: with a snapshot after row r, as a verify pass), each against
/// the CPU recurrence: every output row, the snapshot, and the state and
/// conv window after each run. Gates vary by channel (a third saturate to
/// the strongest decay, a third to none, a third random) and beta by row
/// and head (near 1, near 0, random).
fn kda_handoff_case(runs: &[(usize, Option<usize>)], lower_bound: f32, seed: u64) {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut cfg = crate::glm53::Config::glm53_flash();
    let heads = 4;
    cfg.kda_heads = heads;
    cfg.kda_gate_lower_bound = lower_bound;
    let p = heads * 128;
    let c = kda_case(&mut rng, heads);
    let t = |v: &Vec<f32>| tensor(&ctx, v);
    let (qc, kc, vc, al, dt, on) = (
        t(&c.q_conv),
        t(&c.k_conv),
        t(&c.v_conv),
        t(&c.a_log),
        t(&c.dt_bias),
        t(&c.o_norm),
    );
    let params = KdaParams {
        q_conv: &qc,
        k_conv: &kc,
        v_conv: &vc,
        a_log: &al,
        dt_bias: &dt,
        o_norm: &on,
        heads,
        lower_bound,
        eps: 1e-5,
    };
    let cp = r::KdaParams {
        q_conv: &c.q_conv,
        k_conv: &c.k_conv,
        v_conv: &c.v_conv,
        a_log: &c.a_log,
        dt_bias: &c.dt_bias,
        o_norm: &c.o_norm,
    };
    let mut st = r::KdaState::new(&cfg);
    st.conv = f32s(&mut rng, 9 * p, -1.0, 1.0);
    st.s = f32s(&mut rng, heads * 128 * 128, -0.2, 0.2);
    let conv_state = t(&st.conv);
    let state = t(&st.s);
    for (ri, &(n, snap_row)) in runs.iter().enumerate() {
        let q = f32s(&mut rng, n * p, -2.0, 2.0);
        let k = f32s(&mut rng, n * p, -2.0, 2.0);
        let v = f32s(&mut rng, n * p, -2.0, 2.0);
        let g: Vec<f32> = (0..n * p)
            .map(|i| match (i % p) % 3 {
                0 => 30.0,
                1 => -30.0,
                _ => rng.gen_range(-3.0..3.0),
            })
            .collect();
        let b: Vec<f32> = (0..n * heads)
            .map(|i| match i % 3 {
                0 => 12.0,
                1 => -12.0,
                _ => rng.gen_range(-2.0..2.0),
            })
            .collect();
        let og = f32s(&mut rng, n * p, -2.0, 2.0);
        let (tq, tk, tv, tg, tb, tog) = (t(&q), t(&k), t(&v), t(&g), t(&b), t(&og));
        let out = zeros(&ctx, n * p);
        let edges = zeros(&ctx, kda_edges_len(n, heads));
        let inputs = KdaInputs {
            q: &tq,
            k: &tk,
            v: &tv,
            gate: &tg,
            beta: &tb,
            out_gate: &tog,
            edges: Some(&edges),
        };
        let (snap_conv, snap_state) =
            (zeros(&ctx, 9 * p), zeros(&ctx, heads * 128 * 128));
        let snap = snap_row.map(|row| KdaSnapshot {
            row,
            conv: &snap_conv,
            state: &snap_state,
        });
        run(&ctx, |pass| {
            kda(&ctx, pass, &params, &inputs, &conv_state, &state, &out, n, snap)
                .unwrap()
        });
        let got = out.to_f32().unwrap();
        for j in 0..n {
            let s = j * p..(j + 1) * p;
            let e = r::kda_step(
                &cfg,
                &mut st,
                &cp,
                &q[s.clone()],
                &k[s.clone()],
                &v[s.clone()],
                &g[s.clone()],
                &b[j * heads..(j + 1) * heads],
                &og[s.clone()],
            );
            assert_close(&got[s], &e, 2e-4, 2e-3);
            if snap_row == Some(j) {
                assert_close(&snap_state.to_f32().unwrap(), &st.s, 1e-4, 1e-3);
                assert_close(&snap_conv.to_f32().unwrap(), &st.conv, 0.0, 0.0);
            }
        }
        let what = format!("run {ri} of {runs:?}, bound {lower_bound}");
        let gs = state.to_f32().unwrap();
        assert!(gs.iter().all(|v| v.is_finite()), "{what}: state not finite");
        assert_close(&gs, &st.s, 1e-4, 1e-3);
        assert_close(&conv_state.to_f32().unwrap(), &st.conv, 0.0, 0.0);
    }
}

/// A prompt run in the chunked form hands its state and conv window to a
/// decode step and a verify pass with a snapshot (the recurrence's kernels):
/// runs of 33, 63, 64, 65 and 1 024 rows.
#[test]
fn kda_chunked_form_hands_off_to_decode_and_verify() {
    for (i, n) in [33usize, 63, 64, 65, 1024].into_iter().enumerate() {
        assert!(kda_takes_wy(-5.0, n, false));
        kda_handoff_case(&[(n, None), (1, None), (2, Some(0))], -5.0, 90 + i as u64);
    }
}

/// The chunked form only for a finite gate bound in [-5, 0]: the bounds it
/// takes (-5, -2, 0) and one it leaves to the recurrence (-6) against the
/// CPU; positive and non-finite bounds are not taken.
#[test]
fn kda_chunked_form_gate_bounds() {
    for b in [-5.0f32, -2.0, -0.0, 0.0] {
        assert!(kda_takes_wy(b, 33, false), "{b}");
    }
    for b in [-5.0001f32, -6.0, 1e-6, 3.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        assert!(!kda_takes_wy(b, 1024, false), "{b}");
    }
    assert!(!kda_takes_wy(-5.0, 32, false));
    assert!(!kda_takes_wy(-5.0, 1024, true));
    for (i, b) in [-6.0f32, -5.0, -2.0, 0.0].into_iter().enumerate() {
        kda_handoff_case(&[(97, None), (40, None)], b, 100 + i as u64);
    }
}

#[test]
fn kda_decode_matches_cpu() {
    kda_compare(6, 1, 59);
}

#[test]
fn kda_prefill_matches_cpu() {
    kda_compare(37, 16, 60);
}

/// A prompt run's prepare stage in KDA_CHUNK-token chunks gives the
/// single-chunk run's results bit for bit: output, prepared q/k/v/decay,
/// recurrent state, conv window and both snapshots, from a nonzero starting
/// state, at row counts around the chunk boundaries and with snapshots on
/// both sides of one, for four heads and one.
#[test]
fn kda_prefill_chunks_are_bit_exact() {
    // The model's head count's kind (even) and an odd one (the edge copy's
    // grid ends mid-threadgroup).
    for heads in [4, 1] {
        kda_chunks_case(heads);
    }
}

fn kda_chunks_case(heads: usize) {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(76);
    let p = heads * 128;
    let c = kda_case(&mut rng, heads);
    let t = |v: &Vec<f32>| tensor(&ctx, v);
    let (qc, kc, vc, al, dt, on) = (
        t(&c.q_conv),
        t(&c.k_conv),
        t(&c.v_conv),
        t(&c.a_log),
        t(&c.dt_bias),
        t(&c.o_norm),
    );
    let params = KdaParams {
        q_conv: &qc,
        k_conv: &kc,
        v_conv: &vc,
        a_log: &al,
        dt_bias: &dt,
        o_norm: &on,
        heads,
        lower_bound: -5.0,
        eps: 1e-5,
    };
    let conv0 = f32s(&mut rng, 9 * p, -1.0, 1.0);
    let state0 = f32s(&mut rng, heads * 128 * 128, -0.2, 0.2);
    let bits = |x: &Tensor| -> Vec<u32> {
        x.to_f32().unwrap().iter().map(|v| v.to_bits()).collect()
    };
    let cases = [
        (31, Some(30)),
        (32, Some(31)),
        (33, Some(32)),
        (63, None),
        (64, Some(33)),
        (65, Some(64)),
        (65, Some(30)),
        (65, Some(31)),
    ];
    for (n, snap_row) in cases {
        let raw: Vec<Vec<f32>> = [p, p, p, p, heads, p]
            .iter()
            .map(|&w| f32s(&mut rng, n * w, -2.0, 2.0))
            .collect();
        let mut got = Vec::new();
        for chunk in [KDA_CHUNK, n] {
            let x: Vec<Tensor> = raw.iter().map(t).collect();
            let (conv, st) = (t(&conv0), t(&state0));
            let (out, edges) = (zeros(&ctx, n * p), zeros(&ctx, n.div_ceil(3) * 9 * p));
            let (sconv, sst) = (zeros(&ctx, 9 * p), zeros(&ctx, heads * 128 * 128));
            let inputs = KdaInputs {
                q: &x[0],
                k: &x[1],
                v: &x[2],
                gate: &x[3],
                beta: &x[4],
                out_gate: &x[5],
                edges: Some(&edges),
            };
            run(&ctx, |pass| {
                let snap =
                    snap_row.map(|row| KdaSnapshot { row, conv: &sconv, state: &sst });
                kda_chunked(
                    &ctx, pass, &params, &inputs, &conv, &st, &out, n, snap, chunk,
                )
                .unwrap()
            });
            let mut all: Vec<Vec<u32>> = x[..4].iter().map(bits).collect();
            all.extend([bits(&out), bits(&st), bits(&conv), bits(&sconv), bits(&sst)]);
            got.push(all);
        }
        for (k, name) in
            ["q", "k", "v", "decay", "out", "state", "conv", "snap conv", "snap state"]
                .iter()
                .enumerate()
        {
            assert!(
                got[0][k] == got[1][k],
                "{name} differs at {n} rows, {heads} heads"
            );
        }
    }
}

/// The indexer's top-k at the kept-count boundary (511, 512, 513 and 1 025
/// complete pools; the top 512 kept) with random, all-equal and few-valued
/// scores: the k highest, ties to the lower pool, in pool order, then the
/// incomplete pool's tokens, padding past the count.
#[test]
fn indexer_topk_boundaries_and_ties() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(77);
    let (k, s) = (512usize, 2056usize);
    for pools in [511usize, 512, 513, 1025] {
        for pattern in 0..3 {
            let cap = pools + 1;
            let sc: Vec<f32> = match pattern {
                0 => f32s(&mut rng, cap, -1.0, 1.0),
                1 => vec![0.25; cap],
                _ => (0..cap).map(|_| (rng.gen_range(0..4u32) as f32) * 0.5).collect(),
            };
            let pos0 = 4 * pools + 1; // visible 4 pools + 2: a tail of two
            let scores = tensor(&ctx, &sc);
            let sel = Tensor::zeros(&ctx, &[s], DType::U32).unwrap();
            let count = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();
            run(&ctx, |p| {
                indexer_topk(&ctx, p, &scores, &sel, &count, 1, cap, s, pos0, k)
                    .unwrap()
            });
            let mut order: Vec<usize> = (0..pools).collect();
            order.sort_by(|&a, &b| sc[b].total_cmp(&sc[a]).then(a.cmp(&b)));
            let mut kept: Vec<usize> = order[..k.min(pools)].to_vec();
            kept.sort();
            let mut expect: Vec<u32> =
                kept.iter().flat_map(|&p| (4 * p as u32)..(4 * p as u32 + 4)).collect();
            expect.extend([4 * pools as u32, 4 * pools as u32 + 1]);
            let got = sel.to_u32().unwrap();
            assert_eq!(
                count.to_u32().unwrap()[0] as usize,
                expect.len(),
                "{pools} {pattern}"
            );
            assert_eq!(
                &got[..expect.len()],
                &expect[..],
                "{pools} pools, pattern {pattern}"
            );
            assert!(got[expect.len()..].iter().all(|&v| v == u32::MAX));
        }
    }
}

/// Runs of more than one prepare chunk (KDA_CHUNK rows): 75-row runs of
/// three chunks each, the second run continuing the first's state.
#[test]
fn kda_prefill_long_runs_match_cpu() {
    kda_compare(150, 75, 75);
}

#[test]
fn dsa_store_and_attend_match_cpu() {
    // The prompt-run DSA kernels use matrix units.
    if !ctx().matrix_units() {
        return;
    }
    // 42 cached rows then 3 rows of queries (SIMT kernels); 25 then a run
    // of 20 (matrix units); runs from row 0 in partial tiles of the
    // padded widths 8 and 16.
    for (n, m, s) in [(45, 3, 64), (45, 20, 64), (5, 5, 8), (13, 13, 16)] {
        dsa_causal_case(n, m, s, false);
    }
}

/// Queries at and past f16's range on both routes (a tile with one goes
/// through f32 on the matrix route): finite, and as the CPU computes.
#[test]
fn dsa_attend_large_queries_stay_finite() {
    // The prompt-run DSA kernels use matrix units.
    if !ctx().matrix_units() {
        return;
    }
    for m in [3, 20] {
        dsa_causal_case(45, m, 64, true);
    }
}

/// The matrix route's widths are padded to 8.
#[test]
fn dsa_attend_refuses_unpadded_prompt_widths() {
    let ctx = ctx();
    let (m, s) = (5, 5);
    let cache = Tensor::zeros(&ctx, &[8 * 512], DType::F16).unwrap();
    let qk = zeros(&ctx, m * 64 * 512);
    let (scores, denom) = (zeros(&ctx, m * 64 * 8), zeros(&ctx, m * 64));
    let (lat, partial) = (zeros(&ctx, m * 64 * 512), zeros(&ctx, 4 * 8 * 64 * 512));
    let pass = ctx.begin().unwrap();
    let r = dsa_attend(
        &ctx,
        &pass,
        &qk,
        &cache,
        Rows::Causal { pos0: 0 },
        &scores,
        &denom,
        &lat,
        &partial,
        m,
        s,
        1.0,
    );
    assert!(r.is_err());
    // An empty selected width on the matrix route (its first weight loads
    // run before its slot loop): refused too.
    let one = zeros(&ctx, 1);
    let sel = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();
    let r = dsa_attend(
        &ctx,
        &pass,
        &qk,
        &cache,
        Rows::Selected { sel: &sel, count: 0 },
        &one,
        &denom,
        &lat,
        &partial,
        m,
        0,
        1.0,
    );
    assert!(r.is_err());
    pass.commit_wait().unwrap();
}

/// The matrix route's scores at its block edges, from an output buffer full
/// of NaN: causal rows whose counts are 63, 64, 65 and 66 with S = 192
/// (blocks wholly past a row's count only write -inf), and selected rows
/// with counts 63, 64 and 65 whose selections reach far past their slot
/// index (cache row 5 999). Valid slots against f64; every other slot -inf.
#[test]
fn dsa_scores_mu_block_boundaries() {
    let ctx = ctx();
    // The prompt-run DSA kernels use matrix units.
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(81);
    let n = 6000usize;
    let s = 192usize;
    let lat: Vec<f32> =
        f32s(&mut rng, n * 512, -1.5, 1.5).into_iter().map(r::round_f16).collect();
    let bytes: Vec<u8> =
        lat.iter().flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes()).collect();
    let cache = Tensor::from_bytes(&ctx, &bytes, &[n * 512], DType::F16).unwrap();
    let scale = 1.0 / 16.0;
    let check = |qk: &[f32],
                 g: &[f32],
                 m: usize,
                 count: &dyn Fn(usize) -> usize,
                 row: &dyn Fn(usize, usize) -> usize,
                 what: &str| {
        for i in 0..m {
            for h in 0..64 {
                let q = &qk[(i * 64 + h) * 512..(i * 64 + h + 1) * 512];
                for slot in 0..s {
                    let got = g[(i * 64 + h) * s + slot];
                    if slot >= count(i) {
                        assert_eq!(
                            got,
                            f32::NEG_INFINITY,
                            "{what} row {i} head {h} slot {slot}"
                        );
                        continue;
                    }
                    let k = &lat[row(i, slot) * 512..(row(i, slot) + 1) * 512];
                    let terms = q.iter().zip(k).map(|(&a, &b)| a as f64 * b as f64);
                    let want = terms.clone().sum::<f64>() * scale as f64;
                    let mag: f64 = terms.map(f64::abs).sum();
                    let tol = scale as f64 * (3e-6 * mag + 512.0 * 6e-8 * 2.0);
                    assert!(
                        got.is_finite() && (got as f64 - want).abs() <= tol,
                        "{what} row {i} head {h} slot {slot}: {got} against {want}"
                    );
                }
            }
        }
    };
    // Causal: counts pos0 + i + 1 = 63, 64, 65, 66.
    let (m, pos0) = (4usize, 62usize);
    let qk = f32s(&mut rng, m * 64 * 512, -0.2, 0.2);
    let tqk = tensor(&ctx, &qk);
    let scores = tensor(&ctx, &vec![f32::NAN; m * 64 * s]);
    run(&ctx, |p| {
        dsa_scores(
            &ctx,
            p,
            &tqk,
            &cache,
            Rows::Causal { pos0 },
            &scores,
            m,
            s,
            scale,
            true,
        )
        .unwrap()
    });
    check(
        &qk,
        &scores.to_f32().unwrap(),
        m,
        &|i| pos0 + i + 1,
        &|_, slot| slot,
        "causal",
    );
    // Selected: per dispatch one count; row slot -> a row far in the cache,
    // the last slots' rows the cache's last.
    let m = 2usize;
    let sel: Vec<u32> = (0..m * s)
        .map(|k| {
            let slot = k % s;
            if slot % 7 == 6 {
                (n - 1) as u32
            } else {
                (5000 + 3 * slot + k / s) as u32
            }
        })
        .collect();
    let tsel =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[sel.len()], DType::U32)
            .unwrap();
    for count in [63usize, 64, 65] {
        let qk = f32s(&mut rng, m * 64 * 512, -0.2, 0.2);
        let tqk = tensor(&ctx, &qk);
        let scores = tensor(&ctx, &vec![f32::NAN; m * 64 * s]);
        run(&ctx, |p| {
            dsa_scores(
                &ctx,
                p,
                &tqk,
                &cache,
                Rows::Selected { sel: &tsel, count },
                &scores,
                m,
                s,
                scale,
                true,
            )
            .unwrap()
        });
        check(
            &qk,
            &scores.to_f32().unwrap(),
            m,
            &|_| count,
            &|i, slot| sel[i * s + slot] as usize,
            &format!("selected count {count}"),
        );
    }
}

/// The scores stage on both routes against an f64 reference over 200 slots
/// (four matrix tiles): f16's largest value alone stays on the matrix
/// route, the next value past it (either sign) sends its query's tiles to
/// f32, a NaN or infinite query value makes only its own head's scores
/// non-finite, and slots past each row's count are -inf.
#[test]
fn dsa_scores_at_and_past_f16_range() {
    let ctx = ctx();
    // The prompt-run DSA kernels use matrix units.
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(78);
    let (n, m) = (200usize, 6usize);
    let s = n;
    let pos0 = n - m;
    let lat: Vec<f32> =
        f32s(&mut rng, n * 512, -1.5, 1.5).into_iter().map(r::round_f16).collect();
    let bytes: Vec<u8> =
        lat.iter().flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes()).collect();
    let cache = Tensor::from_bytes(&ctx, &bytes, &[n * 512], DType::F16).unwrap();
    let mut qk = f32s(&mut rng, m * 64 * 512, -0.2, 0.2);
    let at = |i: usize, h: usize, j: usize| (i * 64 + h) * 512 + j;
    let past = f32::from_bits(65504f32.to_bits() + 1);
    qk[at(0, 0, 0)] = 65504.0;
    qk[at(0, 1, 3)] = -65504.0;
    qk[at(1, 2, 1)] = past;
    qk[at(2, 0, 2)] = -past;
    qk[at(3, 3, 4)] = f32::NAN;
    qk[at(4, 5, 6)] = f32::INFINITY;
    let tqk = tensor(&ctx, &qk);
    let scale = 1.0 / 16.0;
    for mu in [true, false] {
        let scores = zeros(&ctx, m * 64 * s);
        run(&ctx, |p| {
            dsa_scores(
                &ctx,
                p,
                &tqk,
                &cache,
                Rows::Causal { pos0 },
                &scores,
                m,
                s,
                scale,
                mu,
            )
            .unwrap()
        });
        let g = scores.to_f32().unwrap();
        for i in 0..m {
            let count = pos0 + i + 1;
            for h in 0..64 {
                let q = &qk[at(i, h, 0)..at(i, h, 0) + 512];
                for slot in 0..s {
                    let got = g[(i * 64 + h) * s + slot];
                    if slot >= count {
                        assert_eq!(
                            got,
                            f32::NEG_INFINITY,
                            "mu {mu} row {i} head {h} slot {slot}"
                        );
                        continue;
                    }
                    if (i, h) == (3, 3) {
                        assert!(got.is_nan(), "mu {mu}: NaN query gave {got}");
                        continue;
                    }
                    if (i, h) == (4, 5) {
                        assert!(!got.is_finite(), "mu {mu}: infinite query gave {got}");
                        continue;
                    }
                    let k = &lat[slot * 512..(slot + 1) * 512];
                    let terms = q.iter().zip(k).map(|(&a, &b)| a as f64 * b as f64);
                    let want = terms.clone().sum::<f64>() * scale as f64;
                    let mag: f64 = terms.map(f64::abs).sum();
                    let tol = scale as f64 * (3e-6 * mag + 512.0 * 6e-8 * 2.0);
                    assert!(
                        got.is_finite() && (got as f64 - want).abs() <= tol,
                        "mu {mu} row {i} head {h} slot {slot}: {got} against {want} (tol {tol})"
                    );
                }
            }
        }
    }
}

fn dsa_causal_case(n: usize, m: usize, s: usize, big: bool) {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(61);
    let cfg = crate::glm53::Config::glm53_flash();
    let kv_raw = f32s(&mut rng, n * 512, -2.0, 2.0);
    let w = f32s(&mut rng, 512, 0.5, 1.5);
    let cache = Tensor::zeros(&ctx, &[64 * 512], DType::F16).unwrap();
    let (tkv, tw) = (tensor(&ctx, &kv_raw), tensor(&ctx, &w));
    run(&ctx, |p| kv_store(&ctx, p, &tkv, &tw, &cache, 0, n, cfg.rms_eps).unwrap());
    let latent: Vec<f32> = (0..n)
        .flat_map(|t| {
            r::rmsnorm(&kv_raw[t * 512..(t + 1) * 512], Some(&w), cfg.rms_eps)
        })
        .map(r::round_f16)
        .collect();
    let gl: Vec<f32> = cache.contents()[..n * 1024]
        .chunks_exact(2)
        .map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
        .collect();
    let diffs = gl.iter().zip(&latent).filter(|(a, b)| a != b).count();
    assert!(diffs * 1000 < latent.len(), "{diffs} f16 latent values differ");
    let mut qk = f32s(&mut rng, m * 64 * 512, -0.2, 0.2);
    if big {
        // f16's largest value, the first values past it, far past it, and
        // large values of both signs whose products cancel in part.
        let at = |i: usize, h: usize, j: usize| (i * 64 + h) * 512 + j;
        qk[at(0, 0, 0)] = 65536.0;
        qk[at(0, 1, 5)] = -65536.0;
        qk[at(1, 2, 7)] = 65520.0;
        qk[at(m - 1, 3, 0)] = 1.0e6;
        qk[at(m - 1, 3, 1)] = -1.0e6;
        for j in 0..512 {
            qk[at(1, 4, j)] = if j % 2 == 0 { 65504.0 } else { -65504.0 };
            qk[at(2, 5, j)] = 3.0e4;
        }
    }
    let tqk = tensor(&ctx, &qk);
    let scores = zeros(&ctx, m * 64 * s);
    let denom = zeros(&ctx, m * 64);
    let lat = zeros(&ctx, m * 64 * 512);
    let partial = zeros(&ctx, 4 * 8 * 64 * 512);
    let pos0 = n - m;
    run(&ctx, |p| {
        dsa_attend(
            &ctx,
            p,
            &tqk,
            &cache,
            Rows::Causal { pos0 },
            &scores,
            &denom,
            &lat,
            &partial,
            m,
            s,
            1.0 / 16.0,
        )
        .unwrap()
    });
    let glat = lat.to_f32().unwrap();
    assert!(
        glat[..m * 64 * 512].iter().all(|v| v.is_finite()),
        "non-finite latent mix"
    );
    for i in 0..m {
        let rows: Vec<usize> = (0..=pos0 + i).collect();
        for h in 0..64 {
            let ql = &qk[(i * 64 + h) * 512..(i * 64 + h + 1) * 512];
            let sc: Vec<f32> = rows
                .iter()
                .map(|&t| r::dot(ql, &gl[t * 512..(t + 1) * 512]) / 16.0)
                .collect();
            let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = sc.iter().map(|&x| (x - mx).exp()).collect();
            let d: f32 = e.iter().sum();
            let exp: Vec<f32> = (0..512)
                .map(|j| {
                    rows.iter()
                        .zip(&e)
                        .map(|(&t, &wt)| wt * gl[t * 512 + j])
                        .sum::<f32>()
                        / d
                })
                .collect();
            assert_close(
                &glat[(i * 64 + h) * 512..(i * 64 + h + 1) * 512],
                &exp,
                1e-5,
                1e-4,
            );
        }
    }
}

/// The attention over selected rows (the sparse and MTP paths): per-row
/// lists with unused slots, against the CPU.
#[test]
fn dsa_attend_selected_matches_cpu() {
    // The prompt-run DSA kernels use matrix units.
    if !ctx().matrix_units() {
        return;
    }
    // Decode rows (SIMT kernels, the slots in chunks) and a prompt run
    // (matrix units); a short selection and a full one (its last chunk full).
    for (m, count) in [(2, 344), (6, 344), (2, 2056), (6, 2056)] {
        dsa_selected_case(m, count);
    }
}

fn dsa_selected_case(m: usize, count: usize) {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(70);
    let (cached, s) = (700usize, 2056usize);
    let lat_rows: Vec<f32> =
        f32s(&mut rng, cached * 512, -1.5, 1.5).into_iter().map(r::round_f16).collect();
    let bytes: Vec<u8> = lat_rows
        .iter()
        .flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes())
        .collect();
    let cache = Tensor::from_bytes(&ctx, &bytes, &[cached * 512], DType::F16).unwrap();
    let mut sel = vec![u32::MAX; m * s];
    let mut lists = Vec::new();
    for i in 0..m {
        let mut l = Vec::new();
        for slot in 0..count {
            // Every seventh slot unused; rows spread over the cache.
            if slot % 7 != 3 {
                let row = (slot * 131 + i * 17) % cached;
                sel[i * s + slot] = row as u32;
                l.push(row);
            }
        }
        lists.push(l);
    }
    let tsel =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[m * s], DType::U32)
            .unwrap();
    let qk = f32s(&mut rng, m * 64 * 512, -0.2, 0.2);
    let tqk = tensor(&ctx, &qk);
    let scores = zeros(&ctx, m * 64 * s);
    let denom = zeros(&ctx, m * 64);
    let lat = zeros(&ctx, m * 64 * 512);
    // Bound here: the pass reads it until run's commit_wait returns.
    let partial = zeros(&ctx, 4 * 8 * 64 * 512);
    run(&ctx, |p| {
        dsa_attend(
            &ctx,
            p,
            &tqk,
            &cache,
            Rows::Selected { sel: &tsel, count },
            &scores,
            &denom,
            &lat,
            &partial,
            m,
            s,
            1.0 / 16.0,
        )
        .unwrap()
    });
    let glat = lat.to_f32().unwrap();
    for (i, rows) in lists.iter().enumerate() {
        for h in 0..64 {
            let ql = &qk[(i * 64 + h) * 512..(i * 64 + h + 1) * 512];
            let sc: Vec<f32> = rows
                .iter()
                .map(|&t| r::dot(ql, &lat_rows[t * 512..(t + 1) * 512]) / 16.0)
                .collect();
            let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = sc.iter().map(|&x| (x - mx).exp()).collect();
            let d: f32 = e.iter().sum();
            let exp: Vec<f32> = (0..512)
                .map(|j| {
                    rows.iter()
                        .zip(&e)
                        .map(|(&t, &wt)| wt * lat_rows[t * 512 + j])
                        .sum::<f32>()
                        / d
                })
                .collect();
            assert_close(
                &glat[(i * 64 + h) * 512..(i * 64 + h + 1) * 512],
                &exp,
                1e-5,
                1e-4,
            );
        }
    }
}

/// DSA decode attention (scores, softmax, weighted latent sum) at the
/// model's shapes: a dense run at 264 rows and the sparse 2 056-slot
/// selection, `LILY_GLM53_ROWS` query rows (default 1), best of five serial
/// passes of 11 layers' calls over 11 caches.
#[test]
#[ignore = "timing only"]
fn dsa_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(71);
    let m: usize =
        std::env::var("LILY_GLM53_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let cached = 4112 + m;
    let caches: Vec<Tensor> = (0..11)
        .map(|_| {
            let bytes: Vec<u8> = f32s(&mut rng, cached * 512, -1.5, 1.5)
                .iter()
                .flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes())
                .collect();
            Tensor::from_bytes(&ctx, &bytes, &[cached * 512], DType::F16).unwrap()
        })
        .collect();
    let s_max = 2056;
    let sel: Vec<u32> =
        (0..m * s_max).map(|k| ((k % s_max) * 2 + k / s_max) as u32).collect();
    let tsel =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[m * s_max], DType::U32)
            .unwrap();
    let qk = tensor(&ctx, &f32s(&mut rng, m * 64 * 512, -0.2, 0.2));
    let scores = zeros(&ctx, m * 64 * s_max);
    let denom = zeros(&ctx, m * 64);
    let lat = zeros(&ctx, m * 64 * 512);
    let partial = zeros(&ctx, 4 * 8 * 64 * 512);
    // Prompt runs: two layers (a 1 024-row call takes milliseconds), the
    // dense case causal over the run itself.
    let caches = if m > 4 { &caches[..2] } else { &caches[..] };
    for (label, sparse) in [("dense 264 rows", false), ("selected 2056", true)] {
        let s = if sparse { s_max } else { 264.max(m).next_multiple_of(8) };
        let rows = if sparse {
            Rows::Selected { sel: &tsel, count: s_max }
        } else {
            Rows::Causal { pos0: 264usize.saturating_sub(m) }
        };
        let mut best = f64::MAX;
        for _ in 0..5 {
            let pass = ctx.begin().unwrap();
            for c in caches {
                dsa_attend(
                    &ctx, &pass, &qk, c, rows, &scores, &denom, &lat, &partial, m, s,
                    0.0625,
                )
                .unwrap();
            }
            let t = std::time::Instant::now();
            pass.commit_wait().unwrap();
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!(
            "dsa {label:16} m={m} {:8.1} us a layer",
            best / caches.len() as f64 * 1e6
        );
        // With LILY_KERNEL_PROFILE: each kernel alone, per layer.
        let mut by: Vec<(&str, f64)> = Vec::new();
        for p in crate::metal::profile::take() {
            for k in &p.kernels {
                match by.iter_mut().find(|(n, _)| *n == k.name) {
                    Some(e) => e.1 += k.gpu_secs,
                    None => by.push((k.name, k.gpu_secs)),
                }
            }
        }
        for (name, secs) in by {
            println!(
                "dsa   {name:28} {:8.1} us a layer",
                secs / (5 * caches.len()) as f64 * 1e6
            );
        }
    }
}

/// The indexer's pool scores and top-k at decode (one row): 1 024 and
/// 8 192 complete pools, the top 512 kept; best of five passes of 11 calls.
#[test]
#[ignore = "timing only"]
fn indexer_topk_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(72);
    for pools in [1024usize, 8192] {
        let cap = pools + 1;
        let scores = tensor(&ctx, &f32s(&mut rng, cap, -1.0, 1.0));
        let s = 2056;
        let sel = Tensor::zeros(&ctx, &[s], DType::U32).unwrap();
        let count = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();
        let mut best = f64::MAX;
        for _ in 0..5 {
            let pass = ctx.begin().unwrap();
            for _ in 0..11 {
                indexer_topk(
                    &ctx,
                    &pass,
                    &scores,
                    &sel,
                    &count,
                    1,
                    cap,
                    s,
                    4 * pools,
                    512,
                )
                .unwrap();
            }
            let t = std::time::Instant::now();
            pass.commit_wait().unwrap();
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("indexer_topk {pools:5} pools {:8.1} us", best / 11.0 * 1e6);
        let iq = tensor(&ctx, &f32s(&mut rng, 32 * 128, -1.0, 1.0));
        let w = tensor(&ctx, &f32s(&mut rng, 32, -1.0, 1.0));
        let bytes: Vec<u8> = f32s(&mut rng, pools * 128, -1.0, 1.0)
            .iter()
            .flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        let pooled =
            Tensor::from_bytes(&ctx, &bytes, &[pools * 128], DType::F16).unwrap();
        let mut best = f64::MAX;
        for _ in 0..5 {
            let pass = ctx.begin().unwrap();
            for _ in 0..11 {
                indexer_scores(
                    &ctx,
                    &pass,
                    &iq,
                    &w,
                    &pooled,
                    &scores,
                    1,
                    cap,
                    4 * pools,
                    0.01,
                )
                .unwrap();
            }
            let t = std::time::Instant::now();
            pass.commit_wait().unwrap();
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("indexer_scores {pools:5} pools {:8.1} us", best / 11.0 * 1e6);
    }
}

#[test]
fn indexer_pool_update_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(62);
    let cfg = crate::glm53::Config::glm53_flash();
    let norm_w = f32s(&mut rng, 128, 0.5, 1.5);
    let norm_b = f32s(&mut rng, 128, -0.2, 0.2);
    let ape_f: Vec<f32> = f32s(&mut rng, 4 * 128, -1.0, 1.0)
        .iter()
        .map(|&v| half::bf16::from_f32(v).to_f32())
        .collect();
    let ape_b: Vec<u8> = ape_f
        .iter()
        .flat_map(|&v| half::bf16::from_f32(v).to_bits().to_le_bytes())
        .collect();
    let (tw, tb) = (tensor(&ctx, &norm_w), tensor(&ctx, &norm_b));
    let tape = Tensor::from_bytes(&ctx, &ape_b, &[ape_b.len()], DType::I8).unwrap();
    let pp = PoolParams { norm_w: &tw, norm_b: &tb, ape: &tape };
    let pooled = Tensor::zeros(&ctx, &[16 * 128], DType::F16).unwrap();
    let tail_k = zeros(&ctx, 4 * 128);
    let tail_g = zeros(&ctx, 4 * 128);
    let mut st = r::DsaState::default();
    let mut pos = 0;
    // Feeds that start and end mid-pool, one token, and several pools.
    for n in [3, 1, 6, 1, 1, 9, 2] {
        let k = f32s(&mut rng, n * 128, -2.0, 2.0);
        let g = f32s(&mut rng, n * 128, -2.0, 2.0);
        let (tk, tg) = (tensor(&ctx, &k), tensor(&ctx, &g));
        run(&ctx, |p| {
            indexer_pool_update(
                &ctx, p, &pp, &tk, &tg, &pooled, &tail_k, &tail_g, pos, n,
            )
            .unwrap()
        });
        for t in 0..n {
            r::indexer_pool_push(
                &cfg,
                &mut st,
                &k[t * 128..(t + 1) * 128],
                &g[t * 128..(t + 1) * 128],
                &norm_w,
                &norm_b,
                &ape_f,
            );
        }
        pos += n;
    }
    let pools = pos / 4;
    let got: Vec<f32> = pooled.contents()[..pools * 256]
        .chunks_exact(2)
        .map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
        .collect();
    assert_close(&got, &st.pooled, 2e-3, 2e-3);
}

#[test]
fn indexer_scores_and_topk_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(63);
    let cfg = crate::glm53::Config::glm53_flash();
    // Rows past the dense limit with 700 to 702 complete pools; scores
    // quantized so ties occur.
    let (m, pos0) = (3, 2803);
    let pools_cap = (pos0 + m) / 4;
    let pooled_f: Vec<f32> = f32s(&mut rng, pools_cap * 128, -1.0, 1.0)
        .iter()
        .map(|&v| r::round_f16((v * 8.0).round() / 8.0))
        .collect();
    let pooled_b: Vec<u8> = pooled_f
        .iter()
        .flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes())
        .collect();
    let pooled =
        Tensor::from_bytes(&ctx, &pooled_b, &[pooled_f.len()], DType::F16).unwrap();
    let iq: Vec<f32> = f32s(&mut rng, m * 32 * 128, -1.0, 1.0)
        .iter()
        .map(|&v| (v * 4.0).round() / 4.0)
        .collect();
    let w = f32s(&mut rng, m * 32, 0.0, 1.0)
        .iter()
        .map(|&v| (v * 4.0).round() / 4.0)
        .collect::<Vec<_>>();
    let (tiq, tw) = (tensor(&ctx, &iq), tensor(&ctx, &w));
    let scores = zeros(&ctx, m * pools_cap);
    let s = cfg.indexer_selected_limit();
    let sel = Tensor::zeros(&ctx, &[m * s], DType::U32).unwrap();
    let count = Tensor::zeros(&ctx, &[m], DType::U32).unwrap();
    let scale = 1.0 / ((128 * 32) as f32).sqrt();
    run(&ctx, |p| {
        indexer_scores(&ctx, p, &tiq, &tw, &pooled, &scores, m, pools_cap, pos0, scale)
            .unwrap();
        indexer_topk(&ctx, p, &scores, &sel, &count, m, pools_cap, s, pos0, 512)
            .unwrap();
    });
    let gsel = sel.to_u32().unwrap();
    let gcount = count.to_u32().unwrap();
    let gscores = scores.to_f32().unwrap();
    let st = r::DsaState { pooled: pooled_f.clone(), ..Default::default() };
    for i in 0..m {
        let pos = pos0 + i;
        let pools = (pos + 1) / 4;
        let iq_i = &iq[i * 4096..(i + 1) * 4096];
        let w_i = &w[i * 32..(i + 1) * 32];
        let escores: Vec<f32> = (0..pools)
            .map(|p| {
                (0..32)
                    .map(|h| {
                        (r::dot(
                            &iq_i[h * 128..(h + 1) * 128],
                            &pooled_f[p * 128..(p + 1) * 128],
                        ) * scale)
                            .max(0.0)
                            * w_i[h]
                    })
                    .sum()
            })
            .collect();
        assert_close(
            &gscores[i * pools_cap..i * pools_cap + pools],
            &escores,
            1e-5,
            1e-5,
        );
        // The selection from the GPU's own scores (the order of equal sums
        // can differ in the last bit), compared as sets.
        let mut order: Vec<usize> = (0..pools).collect();
        let gs = &gscores[i * pools_cap..];
        order.sort_by(|&a, &b| gs[b].total_cmp(&gs[a]).then(a.cmp(&b)));
        let mut expect: Vec<u32> = order[..512]
            .iter()
            .flat_map(|&p| (4 * p as u32)..(4 * p as u32 + 4))
            .collect();
        expect.sort();
        let tail = (pos + 1) % 4;
        expect.extend(((pos + 1 - tail) as u32)..((pos + 1) as u32));
        assert_eq!(gcount[i] as usize, expect.len());
        assert_eq!(&gsel[i * s..i * s + expect.len()], &expect[..], "row {i}");
        assert!(gsel[i * s + expect.len()..(i + 1) * s].iter().all(|&v| v == u32::MAX));
        // And the CPU reference picks the same set from its own scores.
        let mut cpu = r::indexer_select(&cfg, &st, pos, iq_i, w_i);
        let ctail = cpu.split_off(2048);
        cpu.sort();
        cpu.extend(ctail);
        let same = cpu.iter().zip(&expect).filter(|(a, b)| **a as u32 == **b).count();
        assert!(
            same + 8 >= expect.len(),
            "CPU selection differs in {} rows",
            expect.len() - same
        );
    }
}

#[test]
fn hc_post_mix_and_pre2_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(64);
    let cfg = crate::glm53::Config::glm53_flash();
    let (m, hidden) = (2, cfg.hidden);
    let h = f32s(&mut rng, m * 4 * hidden, -3.0, 3.0);
    let block = f32s(&mut rng, m * hidden, -1.0, 1.0);
    // A previous split: post weights and a comb near a doubly stochastic one.
    let mut prev = Vec::new();
    for _ in 0..m {
        prev.extend(f32s(&mut rng, 4, 0.0, 1.0));
        prev.extend(f32s(&mut rng, 4, 0.0, 2.0));
        prev.extend(f32s(&mut rng, 16, 0.0, 0.5));
    }
    let fn_raw = random_blocks(&mut rng, GgmlType::Bf16, 24 * 4 * hidden);
    let fn_w =
        QWeight::from_bytes(&ctx, &fn_raw, GgmlType::Bf16, 4 * hidden, 24).unwrap();
    let fn_cpu = mat(GgmlType::Bf16, &fn_raw, 24, 4 * hidden);
    let scale = [0.8f32, 1.2, 1.7];
    let base = f32s(&mut rng, 24, -0.5, 0.5);
    let norm = f32s(&mut rng, hidden, 0.5, 1.5);
    let th = tensor(&ctx, &h);
    let (tblock, tprev) = (tensor(&ctx, &block), tensor(&ctx, &prev));
    let partial = zeros(&ctx, m * hc_mix_groups(hidden) * 25);
    let (tsc, tba, tno) =
        (tensor(&ctx, &scale), tensor(&ctx, &base), tensor(&ctx, &norm));
    let split = zeros(&ctx, m * 24);
    let xn = zeros(&ctx, m * hidden);
    run(&ctx, |p| {
        hc_post_mix(&ctx, p, &th, Some((&tblock, &tprev)), &fn_w, &partial, m, hidden)
            .unwrap();
        hc_pre2(
            &ctx,
            p,
            &partial,
            &tsc,
            &tba,
            &th,
            &tno,
            &split,
            &xn,
            m,
            hidden,
            20,
            1e-6,
            cfg.rms_eps,
        )
        .unwrap();
    });
    let gh = th.to_f32().unwrap();
    let gxn = xn.to_f32().unwrap();
    let gsplit = split.to_f32().unwrap();
    for i in 0..m {
        let hi = &h[i * 4 * hidden..(i + 1) * 4 * hidden];
        let pi = &prev[i * 24..(i + 1) * 24];
        let eh = r::hc_post(
            hi,
            &block[i * hidden..(i + 1) * hidden],
            &pi[4..8],
            &pi[8..24],
            4,
        );
        assert_close(&gh[i * 4 * hidden..(i + 1) * 4 * hidden], &eh, 1e-5, 1e-5);
        let (exn, epost, ecomb) = r::hc_pre(&cfg, &eh, &fn_cpu, &scale, &base, &norm);
        assert_close(&gsplit[i * 24 + 4..i * 24 + 8], &epost, 1e-5, 1e-4);
        assert_close(&gsplit[i * 24 + 8..i * 24 + 24], &ecomb, 1e-5, 1e-4);
        assert_close(&gxn[i * hidden..(i + 1) * hidden], &exn, 1e-4, 1e-3);
    }
}

/// The HC pair of a sublayer boundary (`hc_post_mix` then `hc_pre2`, each
/// its own level as in the step) at the model's shapes: best of five
/// serial passes of `LILY_GLM53_REPEAT` (default 64) pairs over 128 copies
/// of the control weights (100 MB: not cache resident, as in a step).
/// `LILY_GLM53_ROWS` rows (default 1).
#[test]
#[ignore = "timing only"]
fn hc_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(69);
    let env = |k: &str, d: usize| -> usize {
        std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
    };
    let (repeat, m) = (env("LILY_GLM53_REPEAT", 64), env("LILY_GLM53_ROWS", 1));
    let cfg = crate::glm53::Config::glm53_flash();
    let hidden = cfg.hidden;
    let fn_raw = random_blocks(&mut rng, GgmlType::Bf16, 24 * 4 * hidden);
    let fns: Vec<QWeight> = (0..128)
        .map(|_| {
            QWeight::from_bytes(&ctx, &fn_raw, GgmlType::Bf16, 4 * hidden, 24).unwrap()
        })
        .collect();
    let h = tensor(&ctx, &f32s(&mut rng, m * 4 * hidden, -0.01, 0.01));
    let block = tensor(&ctx, &f32s(&mut rng, m * hidden, -1e-3, 1e-3));
    let partial = zeros(&ctx, m * hc_mix_groups(hidden) * 25);
    let scale = tensor(&ctx, &[0.8f32, 1.2, 1.7]);
    let base = tensor(&ctx, &f32s(&mut rng, 24, -0.5, 0.5));
    let norm = tensor(&ctx, &f32s(&mut rng, hidden, 0.5, 1.5));
    let split = zeros(&ctx, m * 24);
    let xn = zeros(&ctx, m * hidden);
    for (label, part) in [("post_mix + pre2", 0), ("post_mix", 1), ("pre2", 2)] {
        let mut best = f64::MAX;
        for _ in 0..5 {
            let pass = ctx.begin().unwrap();
            for r in 0..repeat {
                if part != 2 {
                    let post = (r > 0).then_some((&block, &split));
                    hc_post_mix(
                        &ctx,
                        &pass,
                        &h,
                        post,
                        &fns[r % 128],
                        &partial,
                        m,
                        hidden,
                    )
                    .unwrap();
                }
                if part != 1 {
                    hc_pre2(
                        &ctx,
                        &pass,
                        &partial,
                        &scale,
                        &base,
                        &h,
                        &norm,
                        &split,
                        &xn,
                        m,
                        hidden,
                        20,
                        1e-6,
                        cfg.rms_eps,
                    )
                    .unwrap();
                }
            }
            let t = std::time::Instant::now();
            pass.commit_wait().unwrap();
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("hc {label:20} m={m} {:8.1} us", best / repeat as f64 * 1e6);
    }
}

/// The reference binds each chunk explicitly, just as the graphs did before
/// sharing the dispatch loop. Unequal widths catch a shared output stride.
#[test]
fn chunked_gemv_sets_match_explicit_dispatches_bitwise() {
    use crate::kernels::projection::{gemv_chunks, gemv_sets_chunked};

    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x6354);
    let cols = 1024;
    for (ty, limit, r2) in [
        (GgmlType::Q4_0, 4, false),
        (GgmlType::Q8_0, 8, false),
        (GgmlType::Q8_0, 8, true),
    ] {
        assert_eq!(gemv_max_rows(ty), limit);
        let mut weight = |rows| {
            let raw = random_blocks(&mut rng, ty, rows * cols);
            QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap()
        };
        let (a, b) = (weight(16), weight(24));
        let kernel = if r2 { gemv_sets_r2 } else { gemv_sets };
        for m in [limit, limit + 1, 2 * limit - 1, 2 * limit] {
            let x = tensor(&ctx, &f32s(&mut rng, m * cols, -1.0, 1.0));
            let (ya, yb) = (zeros(&ctx, m * a.rows), zeros(&ctx, m * b.rows));
            let (za, zb) = (zeros(&ctx, m * a.rows), zeros(&ctx, m * b.rows));
            run(&ctx, |p| {
                let sets = [(&a, &ya), (&b, &yb)];
                if r2 {
                    gemv_chunks(&sets, &x, m, limit, |group, xv, _, rows| {
                        gemv_sets_r2(&ctx, p, group, xv, rows)
                    })
                    .unwrap();
                } else {
                    gemv_sets_chunked(&ctx, p, &sets, &x, m).unwrap();
                }
                for off in (0..m).step_by(limit) {
                    let n = (m - off).min(limit);
                    let xv = x.view(off * cols, &[n * cols]).unwrap();
                    let av = za.view(off * a.rows, &[n * a.rows]).unwrap();
                    let bv = zb.view(off * b.rows, &[n * b.rows]).unwrap();
                    kernel(&ctx, p, &[(&a, &av), (&b, &bv)], &xv, n).unwrap();
                }
            });
            assert_eq!(ya.raw_bytes(), za.raw_bytes(), "{ty:?} m={m} r2={r2}");
            assert_eq!(yb.raw_bytes(), zb.raw_bytes(), "{ty:?} m={m} r2={r2}");
        }
    }
}

/// The final row ends at the last useful element, with no trailing padding.
#[test]
fn chunked_gemv_preserves_grouped_inputs_and_padded_outputs() {
    use crate::kernels::projection::gemv_with_chunked;

    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x6355);
    let (cols, rows, m) = (1024, 16, 9);
    let raw = random_blocks(&mut rng, GgmlType::Q8_0, rows * cols);
    let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, cols, rows).unwrap();
    let l = GemvLayout { x_group: 8, x_row_stride: 2 * cols + 4, y_row_stride: 19 };
    let len = (m - 1) * l.x_row_stride + 2 * cols;
    let x = tensor(&ctx, &f32s(&mut rng, len, -1.0, 1.0));
    let y = zeros(&ctx, (m - 1) * l.y_row_stride + rows);
    let reference = zeros(&ctx, y.numel());
    run(&ctx, |p| {
        gemv_with_chunked(&ctx, p, &w, &x, &y, m, l).unwrap();
        for i in 0..m {
            let xv = x.view(i * l.x_row_stride, &[2 * cols]).unwrap();
            let yv = reference.view(i * l.y_row_stride, &[rows]).unwrap();
            gemv_with(&ctx, p, &w, &xv, &yv, 1, l).unwrap();
        }
    });
    assert_eq!(y.raw_bytes(), reference.raw_bytes());
}

/// Qwen's mixed recurrent projections need separate Q4_K and Q8_0 decoders.
/// Interleave five matching weights with three others to force a second
/// dispatch, and cross both the row and the GEMM boundaries.
#[cfg(target_os = "linux")]
#[test]
fn mixed_projection_groups_match_cpu_and_single_dispatches() -> Result<()> {
    use crate::kernels::projection::{ProjectionRows, compatible_groups};
    use GgmlType::{Q4K, Q8_0};

    let ctx = ctx();
    let cols = 2048;
    let mut rng = StdRng::seed_from_u64(10294);
    let mut weights = Vec::new();
    for (i, ty) in [Q4K, Q8_0, Q4K, Q4K, Q8_0, Q4K, Q4K, Q8_0].into_iter().enumerate() {
        let rows = 8 * (i + 1);
        let raw = random_blocks(&mut rng, ty, rows * cols);
        let w = QWeight::from_bytes(&ctx, &raw, ty, cols, rows)?;
        weights.push((w, mat(ty, &raw, rows, cols)));
    }
    for m in [1, 4, 5, 8, 9, 16, 17] {
        let x = f32s(&mut rng, m * cols, -1.0, 1.0);
        let tx = tensor(&ctx, &x);
        let xb = Tensor::zeros(&ctx, &[m * cols], DType::BF16)?;
        let outputs =
            || weights.iter().map(|(w, _)| zeros(&ctx, m * w.rows)).collect::<Vec<_>>();
        let (ys, singles) = (outputs(), outputs());
        let sets: Vec<_> = weights.iter().map(|(w, _)| w).zip(&ys).collect();
        let mut groups = Vec::new();
        compatible_groups(&sets, |group| {
            groups.push(group.iter().map(|(w, _)| w.rows).collect::<Vec<_>>());
            Ok(())
        })?;
        assert_eq!(groups, [vec![8, 24, 32, 48, 56], vec![16, 40, 64]]);
        let plan = ProjectionRows { len: m, gemv_limit: 16 };
        let pass = ctx.begin()?;
        let prepared = plan.prepare(&ctx, &pass, &tx, cols, &xb)?;
        assert_eq!(prepared.is_some(), m > 16 && ctx.matrix_units());
        plan.project(&ctx, &pass, &sets, &tx, prepared, GemvMode::Standard)?;
        for ((w, _), y) in weights.iter().zip(&singles) {
            if m <= 16 {
                GemvMode::Standard.sets_chunked(&ctx, &pass, &[(w, y)], &tx, m)?;
            } else {
                gemm(&ctx, &pass, w, &tx, y, m)?;
            }
        }
        pass.commit_wait()?;
        for (((w, cpu), y), single) in weights.iter().zip(&ys).zip(&singles) {
            assert_eq!(y.raw_bytes(), single.raw_bytes(), "{:?} m={m}", w.ty);
            if m <= 16 {
                let reference: Vec<_> =
                    x.chunks_exact(cols).flat_map(|row| cpu.mv(row)).collect();
                assert_close(&y.to_f32()?, &reference, 1e-4, 1e-4);
            }
        }
    }
    Ok(())
}

#[test]
fn gemv_sets_match_single_gemvs() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(65);
    let cols = 4096;
    for ty in [GgmlType::Q8_0, GgmlType::Q4K, GgmlType::Bf16] {
        let rows = [72usize, 8, 130, 64];
        let raws: Vec<Vec<u8>> =
            rows.iter().map(|&r| random_blocks(&mut rng, ty, r * cols)).collect();
        let ws: Vec<QWeight> = raws
            .iter()
            .zip(rows)
            .map(|(raw, r)| QWeight::from_bytes(&ctx, raw, ty, cols, r).unwrap())
            .collect();
        let cpus: Vec<r::Mat> =
            raws.iter().zip(rows).map(|(raw, r)| mat(ty, raw, r, cols)).collect();
        for m in [1, 3] {
            let x = f32s(&mut rng, m * cols, -1.0, 1.0);
            let tx = tensor(&ctx, &x);
            let ys: Vec<Tensor> = rows.iter().map(|&r| zeros(&ctx, m * r)).collect();
            let singles: Vec<Tensor> =
                rows.iter().map(|&r| zeros(&ctx, m * r)).collect();
            let sets: Vec<(&QWeight, &Tensor)> = ws.iter().zip(&ys).collect();
            run(&ctx, |p| {
                gemv_sets(&ctx, p, &sets, &tx, m).unwrap();
                for (w, y) in ws.iter().zip(&singles) {
                    gemv(&ctx, p, w, &tx, y, m).unwrap();
                }
            });
            for ((a, b), cpu) in ys.iter().zip(&singles).zip(&cpus) {
                let a = a.to_f32().unwrap();
                let b = b.to_f32().unwrap();
                let expected: Vec<f32> =
                    (0..m).flat_map(|i| cpu.mv(&x[i * cols..(i + 1) * cols])).collect();
                assert_close(&a, &expected, 1e-4, 1e-4);
                assert_close(&b, &expected, 1e-4, 1e-4);
                if ty == GgmlType::Bf16 {
                    // Single-set narrow BF16 (rows <= 256, m <= 8) takes
                    // glm53_gemv_bf16_narrow (3 subgroups/row summed in shared
                    // memory), whereas gemv_sets takes glm53_gemv_bf16_m* (1
                    // subgroup/row). Both reduce the same BF16*f32 products in
                    // different f32 orders, so they can differ by a few ULPs.
                    assert_close(&a, &b, 1e-5, 1e-5);
                } else {
                    assert_eq!(a, b, "{ty:?} m={m}");
                }
            }
        }
    }

    // Above the narrow BF16 threshold (rows > 256, total_rows < 1024), both
    // gemv_sets and single gemv dispatch the same kernel and reduction order.
    let wide_rows = [264usize, 300];
    let wide_raws: Vec<Vec<u8>> = wide_rows
        .iter()
        .map(|&r| random_blocks(&mut rng, GgmlType::Bf16, r * cols))
        .collect();
    let wide_ws: Vec<QWeight> = wide_raws
        .iter()
        .zip(wide_rows)
        .map(|(raw, r)| {
            QWeight::from_bytes(&ctx, raw, GgmlType::Bf16, cols, r).unwrap()
        })
        .collect();
    let wide_cpus: Vec<r::Mat> = wide_raws
        .iter()
        .zip(wide_rows)
        .map(|(raw, r)| mat(GgmlType::Bf16, raw, r, cols))
        .collect();
    for m in [1, 3] {
        let x = f32s(&mut rng, m * cols, -1.0, 1.0);
        let tx = tensor(&ctx, &x);
        let ys: Vec<Tensor> = wide_rows.iter().map(|&r| zeros(&ctx, m * r)).collect();
        let singles: Vec<Tensor> =
            wide_rows.iter().map(|&r| zeros(&ctx, m * r)).collect();
        let sets: Vec<(&QWeight, &Tensor)> = wide_ws.iter().zip(&ys).collect();
        run(&ctx, |p| {
            gemv_sets(&ctx, p, &sets, &tx, m).unwrap();
            for (w, y) in wide_ws.iter().zip(&singles) {
                gemv(&ctx, p, w, &tx, y, m).unwrap();
            }
        });
        for ((a, b), cpu) in ys.iter().zip(&singles).zip(&wide_cpus) {
            let a = a.to_f32().unwrap();
            let b = b.to_f32().unwrap();
            let expected: Vec<f32> =
                (0..m).flat_map(|i| cpu.mv(&x[i * cols..(i + 1) * cols])).collect();
            assert_close(&a, &expected, 1e-4, 1e-4);
            assert_eq!(a, b, "wide Bf16 m={m}");
        }
    }
}

/// Bandwidth of the GEMVs at the model's shapes: `LILY_GLM53_REPEAT`
/// (default 16) dispatches over four weight copies (so the cache does not
/// hold them) in one pass, best of five passes.
#[test]
#[ignore = "timing only"]
fn gemv_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(66);
    let repeat: usize = std::env::var("LILY_GLM53_REPEAT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let shapes = [
        ("kda_v Q8_0 8192x4096", GgmlType::Q8_0, 4096, 8192, 1),
        ("kda_out Q8_0 4096x8192", GgmlType::Q8_0, 8192, 4096, 1),
        ("kda_q Q4_K 8192x4096", GgmlType::Q4K, 4096, 8192, 1),
        ("shexp Q8_0 2048x4096", GgmlType::Q8_0, 4096, 2048, 1),
        ("head Q8_0 154880x4096", GgmlType::Q8_0, 4096, 154880, 1),
        ("kda_v Q8_0 m=4", GgmlType::Q8_0, 4096, 8192, 4),
        ("router F32 288x4096", GgmlType::F32, 4096, 288, 1),
        ("kv_a Q8_0 512x4096", GgmlType::Q8_0, 4096, 512, 1),
        ("q_a Q8_0 1536x4096", GgmlType::Q8_0, 4096, 1536, 1),
        ("f_b Q8_0 8192x128", GgmlType::Q8_0, 128, 8192, 1),
        ("attn_out Q8_0 4096x16384", GgmlType::Q8_0, 16384, 4096, 1),
        ("ds4 q_b Q8_0 32768x1024", GgmlType::Q8_0, 1024, 32768, 1),
        ("ds4 out_b Q8_0 4096x8192 m=6", GgmlType::Q8_0, 8192, 4096, 6),
        ("ds4 q_b Q8_0 m=6", GgmlType::Q8_0, 1024, 32768, 6),
        ("ds4 sh_down Q8_0 4096x2048", GgmlType::Q8_0, 2048, 4096, 1),
    ];
    let r2 = std::env::var_os("LILY_GEMV_R2").is_some();
    for (label, ty, cols, rows, m) in shapes {
        let copies = if rows > 100_000 { 1 } else { 4 };
        let ws: Vec<QWeight> = (0..copies)
            .map(|_| {
                let raw = random_blocks(&mut rng, ty, rows * cols);
                QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap()
            })
            .collect();
        let x = tensor(&ctx, &f32s(&mut rng, m * cols, -1.0, 1.0));
        let y = zeros(&ctx, m * rows);
        let mut best = f64::MAX;
        for _ in 0..5 {
            let pass = ctx.begin().unwrap();
            for r in 0..repeat {
                if r2 {
                    gemv_sets_r2(&ctx, &pass, &[(&ws[r % copies], &y)], &x, m).unwrap();
                } else {
                    gemv(&ctx, &pass, &ws[r % copies], &x, &y, m).unwrap();
                }
            }
            let t = std::time::Instant::now();
            pass.commit_wait().unwrap();
            best = best.min(t.elapsed().as_secs_f64());
        }
        let bytes = ws[0].row_bytes * rows;
        let per = best / repeat as f64;
        println!(
            "{label:28} {:8.1} us  {:6.1} GB/s",
            per * 1e6,
            bytes as f64 / per / 1e9
        );
    }
}

/// The routed experts' kernels at the model's shapes (8 of 288 experts,
/// gate/up IQ2_XXS 2048 x 4096, down Q2_K 4096 x 2048), one row, best of
/// five passes of `LILY_GLM53_REPEAT` layers each over four weight copies.
#[test]
#[ignore = "timing only"]
fn moe_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(67);
    let repeat: usize = std::env::var("LILY_GLM53_REPEAT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let used: usize =
        std::env::var("LILY_MOE_USED").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let (experts, hidden, ff) = (16, 4096, 2048);
    let mk = |rng: &mut StdRng, ty, cols, rows| {
        let raw = random_blocks(rng, ty, rows * cols);
        QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap()
    };
    let layers: Vec<(QWeight, QWeight, QWeight)> = (0..4)
        .map(|_| {
            (
                mk(&mut rng, GgmlType::Iq2Xxs, hidden, experts * ff),
                mk(&mut rng, GgmlType::Iq2Xxs, hidden, experts * ff),
                mk(&mut rng, GgmlType::Q2K, ff, experts * hidden),
            )
        })
        .collect();
    let x = tensor(&ctx, &f32s(&mut rng, hidden, -1.0, 1.0));
    let sel: Vec<u32> = (0..used as u32).map(|i| i * 2).collect();
    let tsel =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[used], DType::U32)
            .unwrap();
    let tw = tensor(&ctx, &vec![0.3f32; used]);
    let mid = zeros(&ctx, used * ff);
    let out = zeros(&ctx, hidden);
    let xh = Tensor::zeros(&ctx, &[hidden], DType::F16).unwrap();
    run(&ctx, |p| {
        crate::kernels::deepseek4::x_f16_iq2(&ctx, p, &x, &xh, 1, hidden).unwrap()
    });
    for (label, part) in [("gate_up", 0), ("down", 1), ("gate_up f16 x", 2)] {
        let mut best = f64::MAX;
        for _ in 0..5 {
            let pass = ctx.begin().unwrap();
            for r in 0..repeat {
                let (g, u, d) = &layers[r % 4];
                match part {
                    0 => moe_gate_up(
                        &ctx, &pass, g, u, ff, &x, &tsel, &tw, &mid, 1, used, 10.0,
                    )
                    .unwrap(),
                    1 => moe_down(
                        &ctx, &pass, d, hidden, &mid, &tsel, None, &out, 1, used,
                    )
                    .unwrap(),
                    _ => moe_gate_up_xh(
                        &ctx, &pass, g, u, ff, &xh, &tsel, &tw, &mid, 1, used, 10.0,
                    )
                    .unwrap(),
                }
            }
            let t = std::time::Instant::now();
            pass.commit_wait().unwrap();
            best = best.min(t.elapsed().as_secs_f64());
        }
        let bytes =
            if part % 2 == 0 { 2 * used * ff * 1056 } else { used * hidden * 672 };
        let per = best / repeat as f64;
        println!(
            "moe {label:24} {:8.1} us  {:6.1} GB/s",
            per * 1e6,
            bytes as f64 / per / 1e9
        );
    }
}

/// One-token KDA at the model's shape (64 heads), best of five serial
/// passes of 34 layers' calls over 34 states (146 MB: as in a step); then a
/// 1 024-row prompt run, best of three passes of three layers. (The prompt
/// run's q, k, v and gate are prepared in place: later passes see their
/// silu'd values, the same work.)
#[test]
#[ignore = "timing only"]
fn kda_decode_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(73);
    let heads = 64;
    let p = heads * 128;
    let mk = |rng: &mut StdRng, n: usize, lo: f32, hi: f32| {
        tensor(&ctx, &f32s(rng, n, lo, hi))
    };
    let (q, k, v) = (
        mk(&mut rng, p, -1.0, 1.0),
        mk(&mut rng, p, -1.0, 1.0),
        mk(&mut rng, p, -1.0, 1.0),
    );
    let (g, beta, og) = (
        mk(&mut rng, p, -1.0, 1.0),
        mk(&mut rng, heads, -1.0, 1.0),
        mk(&mut rng, p, -1.0, 1.0),
    );
    let convs: Vec<Tensor> = (0..3).map(|_| mk(&mut rng, 4 * p, -0.5, 0.5)).collect();
    let (a_log, dt, on) = (
        mk(&mut rng, heads, -1.0, 0.0),
        mk(&mut rng, p, -0.5, 0.5),
        mk(&mut rng, 128, 0.5, 1.5),
    );
    let layers: Vec<(Tensor, Tensor)> = (0..34)
        .map(|_| (zeros(&ctx, 9 * p), mk(&mut rng, heads * 128 * 128, -0.1, 0.1)))
        .collect();
    let out = zeros(&ctx, p);
    let edges = zeros(&ctx, kda_edges_len(1024, heads));
    let params = KdaParams {
        q_conv: &convs[0],
        k_conv: &convs[1],
        v_conv: &convs[2],
        a_log: &a_log,
        dt_bias: &dt,
        o_norm: &on,
        heads,
        lower_bound: -5.0,
        eps: 1e-5,
    };
    let x = KdaInputs {
        q: &q,
        k: &k,
        v: &v,
        gate: &g,
        beta: &beta,
        out_gate: &og,
        edges: Some(&edges),
    };
    let mut best = f64::MAX;
    for _ in 0..5 {
        let pass = ctx.begin().unwrap();
        for (conv, st) in &layers {
            kda(&ctx, &pass, &params, &x, conv, st, &out, 1, None).unwrap();
        }
        let t = std::time::Instant::now();
        pass.commit_wait().unwrap();
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!("kda_decode {:8.1} us a layer", best / 34.0 * 1e6);
    // A prompt run of 1 024 rows (prepare, recurrence, output), three layers.
    let n = 1024;
    let big = |rng: &mut StdRng, w: usize| mk(rng, n * w, -1.0, 1.0);
    let (q, k, v) = (big(&mut rng, p), big(&mut rng, p), big(&mut rng, p));
    let (g, beta, og) = (big(&mut rng, p), big(&mut rng, heads), big(&mut rng, p));
    let out = zeros(&ctx, n * p);
    let x = KdaInputs {
        q: &q,
        k: &k,
        v: &v,
        gate: &g,
        beta: &beta,
        out_gate: &og,
        edges: Some(&edges),
    };
    let mut best = f64::MAX;
    for _ in 0..3 {
        let pass = ctx.begin().unwrap();
        for (conv, st) in &layers[..3] {
            kda(&ctx, &pass, &params, &x, conv, st, &out, n, None).unwrap();
        }
        let t = std::time::Instant::now();
        pass.commit_wait().unwrap();
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!("kda_prefill 1024 rows {:8.1} us a layer", best / 3.0 * 1e6);
    // With LILY_KERNEL_PROFILE: each kernel alone, per layer of the run.
    let mut by: Vec<(&str, f64)> = Vec::new();
    for p in crate::metal::profile::take() {
        for k in &p.kernels {
            match by.iter_mut().find(|(n, _)| *n == k.name) {
                Some(e) => e.1 += k.gpu_secs,
                None => by.push((k.name, k.gpu_secs)),
            }
        }
    }
    for (name, secs) in by {
        if name != "glm53_kda_decode" {
            println!("kda_   {name:28} {:8.1} us a layer", secs / 9.0 * 1e6);
        }
    }
}

#[test]
fn kda_snapshot_is_the_state_after_its_row() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(68);
    let mut cfg = crate::glm53::Config::glm53_flash();
    let heads = 2;
    cfg.kda_heads = heads;
    let p = heads * 128;
    let c = kda_case(&mut rng, heads);
    let t = |v: &Vec<f32>| tensor(&ctx, v);
    let (qc, kc, vc, al, dt, on) = (
        t(&c.q_conv),
        t(&c.k_conv),
        t(&c.v_conv),
        t(&c.a_log),
        t(&c.dt_bias),
        t(&c.o_norm),
    );
    let params = KdaParams {
        q_conv: &qc,
        k_conv: &kc,
        v_conv: &vc,
        a_log: &al,
        dt_bias: &dt,
        o_norm: &on,
        heads,
        lower_bound: -5.0,
        eps: 1e-5,
    };
    let cp = r::KdaParams {
        q_conv: &c.q_conv,
        k_conv: &c.k_conv,
        v_conv: &c.v_conv,
        a_log: &c.a_log,
        dt_bias: &c.dt_bias,
        o_norm: &c.o_norm,
    };
    // Two tokens of history first, so the conv window is not all zero.
    let mut st = r::KdaState::new(&cfg);
    let conv_state = zeros(&ctx, 9 * p);
    let state = zeros(&ctx, heads * 128 * 128);
    for n in [2usize, 3] {
        let q = f32s(&mut rng, n * p, -2.0, 2.0);
        let k = f32s(&mut rng, n * p, -2.0, 2.0);
        let v = f32s(&mut rng, n * p, -2.0, 2.0);
        let g = f32s(&mut rng, n * p, -3.0, 3.0);
        let b = f32s(&mut rng, n * heads, -2.0, 2.0);
        let og = f32s(&mut rng, n * p, -2.0, 2.0);
        let (tq, tk, tv, tg, tb, tog) = (t(&q), t(&k), t(&v), t(&g), t(&b), t(&og));
        let out = zeros(&ctx, n * p);
        let edges = zeros(&ctx, kda_edges_len(n, heads));
        let inputs = KdaInputs {
            q: &tq,
            k: &tk,
            v: &tv,
            gate: &tg,
            beta: &tb,
            out_gate: &tog,
            edges: Some(&edges),
        };
        let snap_conv = zeros(&ctx, 9 * p);
        let snap_state = zeros(&ctx, heads * 128 * 128);
        let snap = (n == 3).then_some(KdaSnapshot {
            row: 0,
            conv: &snap_conv,
            state: &snap_state,
        });
        run(&ctx, |pass| {
            kda(&ctx, pass, &params, &inputs, &conv_state, &state, &out, n, snap)
                .unwrap()
        });
        for j in 0..n {
            let s = j * p..(j + 1) * p;
            r::kda_step(
                &cfg,
                &mut st,
                &cp,
                &q[s.clone()],
                &k[s.clone()],
                &v[s.clone()],
                &g[s.clone()],
                &b[j * heads..(j + 1) * heads],
                &og[s.clone()],
            );
            if n == 3 && j == 0 {
                assert_close(&snap_state.to_f32().unwrap(), &st.s, 1e-4, 1e-3);
                assert_close(&snap_conv.to_f32().unwrap(), &st.conv, 0.0, 0.0);
            }
        }
    }
    assert_close(&state.to_f32().unwrap(), &st.s, 1e-4, 1e-3);
}

#[test]
fn gemm_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(69);
    for (ty, cols, rows, m) in [
        (GgmlType::Q8_0, 4096usize, 200usize, 70usize),
        (GgmlType::Q4K, 4096, 130, 5),
        (GgmlType::Bf16, 1536, 64, 129),
        (GgmlType::F32, 4096, 288, 33),
        (GgmlType::Q8_0, 128, 8192, 64),
    ] {
        // The f32 GEMM without matrix units has no bf16 weights.
        if matches!(ty, GgmlType::Bf16) && !ctx.matrix_units() {
            continue;
        }
        let raw = random_blocks(&mut rng, ty, rows * cols);
        let w = QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap();
        let cpu = mat(ty, &raw, rows, cols);
        let x = f32s(&mut rng, m * cols, -1.0, 1.0);
        let tx = tensor(&ctx, &x);
        let y = zeros(&ctx, m * rows);
        run(&ctx, |p| gemm(&ctx, p, &w, &tx, &y, m).unwrap());
        let g = y.to_f32().unwrap();
        // bf16 operands: compare against the exact product with a tolerance
        // scaled by the row's magnitude.
        for i in 0..m {
            let e = cpu.mv(&x[i * cols..(i + 1) * cols]);
            let scale: f32 =
                (e.iter().map(|v| v * v).sum::<f32>() / rows as f32).sqrt();
            for (n, (a, b)) in g[i * rows..(i + 1) * rows].iter().zip(&e).enumerate() {
                assert!(
                    (a - b).abs() <= 2e-2 * scale + 1e-6,
                    "{ty:?} row {i} col {n}: {a} vs {b}"
                );
            }
        }
    }
}

/// The dense GEMM walks K in 64-deep steps: widths of 64 are computed,
/// widths that are not a multiple of 64 are refused before anything is
/// encoded.
#[test]
fn gemm_k_widths() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(75);
    let (rows, m) = (40, 5);
    for cols in [32usize, 64, 96] {
        let raw = random_blocks(&mut rng, GgmlType::Q8_0, rows * cols);
        let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, cols, rows).unwrap();
        let x = f32s(&mut rng, m * cols, -1.0, 1.0);
        let tx = tensor(&ctx, &x);
        let y = zeros(&ctx, m * rows);
        let pass = ctx.begin().unwrap();
        let r = gemm(&ctx, &pass, &w, &tx, &y, m);
        pass.commit_wait().unwrap();
        if cols % 64 != 0 {
            assert!(r.is_err(), "K = {cols} accepted");
            continue;
        }
        r.unwrap();
        let cpu = mat(GgmlType::Q8_0, &raw, rows, cols);
        let g = y.to_f32().unwrap();
        for i in 0..m {
            let e = cpu.mv(&x[i * cols..(i + 1) * cols]);
            let scale: f32 =
                (e.iter().map(|v| v * v).sum::<f32>() / rows as f32).sqrt();
            for (a, b) in g[i * rows..(i + 1) * rows].iter().zip(&e) {
                assert!((a - b).abs() <= 2e-2 * scale + 1e-6, "K = {cols}: {a} vs {b}");
            }
        }
    }
}

/// The GEMM over the input's bfloat copy gives the f32-input GEMM's
/// results bit for bit (both round the input to bfloat, to nearest even,
/// and the weights the same way): Q8_0 and Q4_K, row counts within, at
/// and across the 256-row tiles, widths with partial column tiles, and
/// input values at bfloat rounding ties (the ties are the input's).
#[test]
fn gemm_bx_matches_gemm() {
    let ctx = ctx();
    // The bfloat GEMMs run on matrix units only.
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(78);
    // Rows within one 256-row tile, around its edge (255, 256, 257) and
    // across several (513, 1 024); widths with partial 64-column tiles.
    for (ty, cols, rows, m) in [
        (GgmlType::Q8_0, 256usize, 96usize, 70usize),
        (GgmlType::Q8_0, 512, 40, 130),
        (GgmlType::Q4K, 512, 72, 65),
        (GgmlType::Q4K, 256, 64, 33),
        (GgmlType::Q8_0, 256, 72, 255),
        (GgmlType::Q8_0, 256, 100, 256),
        (GgmlType::Q8_0, 512, 40, 257),
        (GgmlType::Q8_0, 256, 72, 513),
        (GgmlType::Q8_0, 256, 136, 1024),
        (GgmlType::Q4K, 256, 72, 255),
        (GgmlType::Q4K, 512, 100, 256),
        (GgmlType::Q4K, 256, 40, 257),
        (GgmlType::Q4K, 256, 72, 513),
        (GgmlType::Q4K, 512, 136, 1024),
        (GgmlType::F16, 256, 72, 255),
        (GgmlType::F16, 512, 100, 513),
        (GgmlType::F32, 256, 72, 255),
        (GgmlType::F32, 512, 128, 513),
        (GgmlType::F32, 256, 128, 24),
        (GgmlType::Bf16, 256, 72, 255),
        (GgmlType::Bf16, 512, 128, 513),
        // Short runs over 8 192 weight rows (four-subgroup tiles), and
        // their edge at 128 and 129 rows.
        (GgmlType::Q8_0, 256, 8192, 24),
        (GgmlType::Q4K, 256, 8200, 128),
        (GgmlType::Q8_0, 256, 8192, 129),
    ] {
        let raw = random_blocks(&mut rng, ty, rows * cols);
        let w = QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap();
        let mut x = f32s(&mut rng, m * cols, -3.0, 3.0);
        // Every fifth value exactly halfway between two bfloats.
        for v in x.iter_mut().step_by(5) {
            *v = f32::from_bits((v.to_bits() & 0xffff_0000) | 0x8000);
        }
        let tx = tensor(&ctx, &x);
        let xb = Tensor::zeros(&ctx, &[m * cols], DType::BF16).unwrap();
        let (y, yb) = (zeros(&ctx, m * rows), zeros(&ctx, m * rows));
        run(&ctx, |p| {
            gemm(&ctx, p, &w, &tx, &y, m).unwrap();
            to_bf16(&ctx, p, &tx, &xb, m * cols).unwrap();
            p.memory_barrier().unwrap();
            gemm_bx(&ctx, p, &w, &xb, &yb, m).unwrap();
        });
        let (a, b) = (y.to_f32().unwrap(), yb.to_f32().unwrap());
        assert!(
            a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()),
            "{ty:?} {rows} x {cols}, {m} rows"
        );
    }
}

/// The batched layout over a bfloat copy (DeepSeek V4's grouped output
/// projection) gives the f32-input batched GEMM's results bit for bit.
#[test]
fn gemm_bx_batched_matches_gemm_with() {
    let ctx = ctx();
    // The bfloat-input GEMM uses matrix units.
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(79);
    let (heads, per, cols, m) = (4, 128, 256, 300);
    let raw = random_blocks(&mut rng, GgmlType::Q8_0, heads * per * cols);
    let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, cols, heads * per).unwrap();
    let x = f32s(&mut rng, m * heads * cols, -1.0, 1.0);
    let tx = tensor(&ctx, &x);
    let xb = Tensor::zeros(&ctx, &[m * heads * cols], DType::BF16).unwrap();
    let (y, yb) = (zeros(&ctx, m * heads * per), zeros(&ctx, m * heads * per));
    let l = GemmLayout {
        ldx: heads * cols,
        ldy: heads * per,
        batches: heads,
        x_batch: cols,
        w_batch: per,
        y_batch: per,
    };
    run(&ctx, |p| {
        gemm_with(&ctx, p, &w, &tx, &y, m, per, l).unwrap();
        to_bf16(&ctx, p, &tx, &xb, m * heads * cols).unwrap();
        p.memory_barrier().unwrap();
        gemm_bx_with(&ctx, p, &w, &xb, &yb, m, per, l).unwrap();
    });
    let (a, b) = (y.to_f32().unwrap(), yb.to_f32().unwrap());
    assert!(a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()));
}

/// DeepSeek V4's grouped output projection as it runs (a dispatch a group
/// over offset views of the weights, input and output) gives the batched
/// grid's results bit for bit: eight groups, 300 rows (a partial 256-row
/// tile), the last group's last row at the tensors' ends.
#[test]
fn gemm_bx_split_groups_match_batched() {
    let ctx = ctx();
    // The bfloat-input GEMM uses matrix units.
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(83);
    let (groups, per, cols, m) = (8, 128, 256, 300);
    let raw = random_blocks(&mut rng, GgmlType::Q8_0, groups * per * cols);
    let w =
        QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, cols, groups * per).unwrap();
    let x = tensor(&ctx, &f32s(&mut rng, m * groups * cols, -1.0, 1.0));
    let xb = Tensor::zeros(&ctx, &[m * groups * cols], DType::BF16).unwrap();
    let (y, ys) = (zeros(&ctx, m * groups * per), zeros(&ctx, m * groups * per));
    let l = GemmLayout {
        ldx: groups * cols,
        ldy: groups * per,
        batches: groups,
        x_batch: cols,
        w_batch: per,
        y_batch: per,
    };
    let one = GemmLayout { batches: 1, x_batch: 0, w_batch: 0, y_batch: 0, ..l };
    run(&ctx, |p| {
        to_bf16(&ctx, p, &x, &xb, m * groups * cols).unwrap();
        p.memory_barrier().unwrap();
        gemm_bx_with(&ctx, p, &w, &xb, &y, m, per, l).unwrap();
        for g in 0..groups {
            let t = w.t.view(g * per * w.row_bytes, &[per * w.row_bytes]).unwrap();
            let wg = QWeight::new(t, GgmlType::Q8_0, cols, per).unwrap();
            let xv = xb.view(g * cols, &[xb.numel() - g * cols]).unwrap();
            let yv = ys.view(g * per, &[ys.numel() - g * per]).unwrap();
            gemm_bx_with(&ctx, p, &wg, &xv, &yv, m, per, one).unwrap();
        }
    });
    let (a, b) = (y.to_f32().unwrap(), ys.to_f32().unwrap());
    assert!(a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()));
}

#[test]
fn gemm_batched_matches_grouped_gemv() {
    // attn_k_b's shape for 4 heads, 70 rows: per head a 512 x 256 block.
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(70);
    let (heads, per, cols, m) = (4, 512, 256, 70);
    let raw = random_blocks(&mut rng, GgmlType::Q8_0, heads * per * cols);
    let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, cols, heads * per).unwrap();
    let cpu = mat(GgmlType::Q8_0, &raw, heads * per, cols);
    let x = f32s(&mut rng, m * heads * cols, -1.0, 1.0);
    let tx = tensor(&ctx, &x);
    let y = zeros(&ctx, m * heads * per);
    let l = GemmLayout {
        ldx: heads * cols,
        ldy: heads * per,
        batches: heads,
        x_batch: cols,
        w_batch: per,
        y_batch: per,
    };
    run(&ctx, |p| gemm_with(&ctx, p, &w, &tx, &y, m, per, l).unwrap());
    let g = y.to_f32().unwrap();
    for i in 0..m {
        let e = cpu.mv_grouped(&x[i * heads * cols..(i + 1) * heads * cols], per);
        let scale: f32 = (e.iter().map(|v| v * v).sum::<f32>() / e.len() as f32).sqrt();
        for (a, b) in g[i * heads * per..(i + 1) * heads * per].iter().zip(&e) {
            assert!((a - b).abs() <= 2e-2 * scale, "{a} vs {b}");
        }
    }
}

#[test]
fn moe_grouped_matches_per_pair_kernels() {
    moe_grouped_case(8);
}

/// DeepSeek V4's six slots a row: the pair's row is a division, not a
/// shift.
#[test]
fn moe_grouped_six_slots_matches_per_pair_kernels() {
    moe_grouped_case(6);
}

fn moe_grouped_case(used: usize) {
    let ctx = ctx();
    // The bfloat GEMMs run on matrix units only.
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(71);
    let (experts, hidden, ff, m) = (12, 512, 256, 70);
    let g_raw = random_blocks(&mut rng, GgmlType::Iq2Xxs, experts * ff * hidden);
    let u_raw = random_blocks(&mut rng, GgmlType::Iq2Xxs, experts * ff * hidden);
    let d_raw = random_blocks(&mut rng, GgmlType::Q2K, experts * hidden * ff);
    let gw = QWeight::from_bytes(&ctx, &g_raw, GgmlType::Iq2Xxs, hidden, experts * ff)
        .unwrap();
    let uw = QWeight::from_bytes(&ctx, &u_raw, GgmlType::Iq2Xxs, hidden, experts * ff)
        .unwrap();
    let dw =
        QWeight::from_bytes(&ctx, &d_raw, GgmlType::Q2K, ff, experts * hidden).unwrap();
    let x = f32s(&mut rng, m * hidden, -2.0, 2.0);
    // Distinct experts per row, skewed so some experts get more than 64 pairs.
    let sel: Vec<u32> = (0..m)
        .flat_map(|i| (0..used).map(move |s| ((i * (s + 1) + s * s) % experts) as u32))
        .collect();
    let wts = f32s(&mut rng, m * used, 0.1, 0.6);
    let shared = f32s(&mut rng, m * hidden, -1.0, 1.0);
    let tx = tensor(&ctx, &x);
    let tsel =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[sel.len()], DType::U32)
            .unwrap();
    let tw = tensor(&ctx, &wts);
    let grouped = tensor(&ctx, &shared);
    let reference = tensor(&ctx, &shared);
    let mid = zeros(&ctx, m * used * ff);
    let gs = MoeGroupScratch::new(&ctx, m * used, experts, ff, hidden).unwrap();
    run(&ctx, |p| {
        moe_grouped(
            &ctx, p, &gw, &uw, &dw, ff, hidden, &tx, &tsel, &tw, &grouped, &gs, m,
            used, experts, 0.05,
        )
        .unwrap();
        moe_gate_up(&ctx, p, &gw, &uw, ff, &tx, &tsel, &tw, &mid, m, used, 0.05)
            .unwrap();
        moe_down(
            &ctx,
            p,
            &dw,
            hidden,
            &mid,
            &tsel,
            Some(&reference),
            &reference,
            m,
            used,
        )
        .unwrap();
    });
    let a = grouped.to_f32().unwrap();
    let b = reference.to_f32().unwrap();
    let scale = (b.iter().map(|v| v * v).sum::<f32>() / b.len() as f32).sqrt();
    for (k, (x, y)) in a.iter().zip(&b).enumerate() {
        assert!((x - y).abs() <= 3e-2 * scale, "element {k}: {x} vs {y}");
    }
}

/// The register path of short runs' experts ([`moe_grouped_dot`]) on a
/// sparse selection (40 experts; 6, 9 and 7 rows: experts of one to three
/// rows, all on the register path) against the per-pair f32 kernels, at
/// least as close as the bfloat tiles ([`moe_grouped`]), for 8 and 6 slots.
/// The route boundaries are `moe_grouped_dot_route_boundaries`'.
#[test]
fn moe_grouped_dot_matches_per_pair_kernels() {
    let ctx = ctx();
    // The bfloat tiles use matrix units.
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(80);
    let (experts, hidden, ff) = (40, 512, 256);
    let g_raw = random_blocks(&mut rng, GgmlType::Iq2Xxs, experts * ff * hidden);
    let u_raw = random_blocks(&mut rng, GgmlType::Iq2Xxs, experts * ff * hidden);
    let d_raw = random_blocks(&mut rng, GgmlType::Q2K, experts * hidden * ff);
    let gw = QWeight::from_bytes(&ctx, &g_raw, GgmlType::Iq2Xxs, hidden, experts * ff)
        .unwrap();
    let uw = QWeight::from_bytes(&ctx, &u_raw, GgmlType::Iq2Xxs, hidden, experts * ff)
        .unwrap();
    let dw =
        QWeight::from_bytes(&ctx, &d_raw, GgmlType::Q2K, ff, experts * hidden).unwrap();
    for (m, used) in [(6usize, 8usize), (9, 8), (7, 6)] {
        let x = f32s(&mut rng, m * hidden, -2.0, 2.0);
        // Distinct experts a row; rows 0 and 1 share three, so some experts
        // have two rows and a few three.
        let sel: Vec<u32> = (0..m)
            .flat_map(|i| (0..used).map(move |s| ((i * 5 + s * 7) % experts) as u32))
            .collect();
        for i in 0..m {
            let row = &sel[i * used..(i + 1) * used];
            for a in 0..used {
                assert!(!row[a + 1..].contains(&row[a]), "row {i} repeats an expert");
            }
        }
        let wts = f32s(&mut rng, m * used, 0.1, 0.6);
        let shared = f32s(&mut rng, m * hidden, -1.0, 1.0);
        let tx = tensor(&ctx, &x);
        let tsel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel),
            &[sel.len()],
            DType::U32,
        )
        .unwrap();
        let tw = tensor(&ctx, &wts);
        let (tiles, dot, reference) =
            (tensor(&ctx, &shared), tensor(&ctx, &shared), tensor(&ctx, &shared));
        let mid = zeros(&ctx, m * used * ff);
        let gs = MoeGroupScratch::new(&ctx, m * used, experts, ff, hidden).unwrap();
        run(&ctx, |p| {
            moe_grouped(
                &ctx, p, &gw, &uw, &dw, ff, hidden, &tx, &tsel, &tw, &tiles, &gs, m,
                used, experts, 0.05,
            )
            .unwrap();
        });
        run(&ctx, |p| {
            moe_grouped_dot(
                &ctx, p, &gw, &uw, &dw, ff, hidden, &tx, &tsel, &tw, &dot, &gs, m,
                used, experts, 0.05,
            )
            .unwrap();
            moe_gate_up(&ctx, p, &gw, &uw, ff, &tx, &tsel, &tw, &mid, m, used, 0.05)
                .unwrap();
            moe_down(
                &ctx,
                p,
                &dw,
                hidden,
                &mid,
                &tsel,
                Some(&reference),
                &reference,
                m,
                used,
            )
            .unwrap();
        });
        let b = reference.to_f32().unwrap();
        let scale = (b.iter().map(|v| v * v).sum::<f32>() / b.len() as f32).sqrt();
        let mut err = [0f64; 2];
        for (route, t) in [&tiles, &dot].into_iter().enumerate() {
            let a = t.to_f32().unwrap();
            for (k, (x, y)) in a.iter().zip(&b).enumerate() {
                assert!(
                    (x - y).abs() <= 3e-2 * scale,
                    "m {m} route {route} element {k}: {x} vs {y}"
                );
                err[route] += f64::from(x - y).powi(2);
            }
        }
        assert!(
            err[1] <= err[0],
            "m {m}: register path error {} above tiles' {}",
            err[1],
            err[0]
        );
    }
}

/// The register path's route boundaries ([`moe_grouped_dot`]) with
/// controlled expert occupancies: single-tile experts of 1, 2, 3 and 4 rows
/// take it, one of 5 rows does not, nor do experts split over tiles whose
/// last tile has 1 to 4 rows (64 + 1..4 with 64-row tiles, 128 + 1..4 with
/// 128-row tiles), nor full 64-row fillers. Per pair, the gate/up output
/// (`mid`) and the down output of an expert on the register path differ
/// from the tile route's and are at least as close to the per-pair f32
/// kernels; every other expert's are the tile route's bit for bit. Two runs
/// give the same bits. Unclamped and clamped (10) SwiGLU.
#[test]
fn moe_grouped_dot_route_boundaries() {
    let ctx = ctx();
    // The tile route uses matrix units.
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(81);
    let (hidden, ff, used, m) = (512usize, 256usize, 8usize, 140usize);
    // Experts 0-4: 1..5 rows; 5-8: 65..68; 9-12: 129..132; then fillers.
    let mut occ: Vec<usize> = vec![1, 2, 3, 4, 5, 65, 66, 67, 68, 129, 130, 131, 132];
    let mut left = m * used - occ.iter().sum::<usize>();
    while left > 0 {
        let c = left.min(64);
        occ.push(c);
        left -= c;
    }
    let experts = occ.len();
    // Pairs of an expert go to consecutive rows (mod m): no row repeats an
    // expert (every count <= m), and every row gets `used` pairs.
    let mut rows: Vec<Vec<u32>> = vec![Vec::new(); m];
    let mut cursor = 0;
    for (e, &c) in occ.iter().enumerate() {
        for _ in 0..c {
            rows[cursor % m].push(e as u32);
            cursor += 1;
        }
    }
    assert!(rows.iter().all(|r| r.len() == used), "rows of {used} slots");
    let sel: Vec<u32> = rows.concat();
    let mut count = vec![0usize; experts];
    for &e in &sel {
        count[e as usize] += 1;
    }
    assert_eq!(count, occ, "occupancies as built");
    let mk = |rng: &mut StdRng, ty, cols, rows| {
        let raw = random_blocks(rng, ty, rows * cols);
        QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap()
    };
    let gw = mk(&mut rng, GgmlType::Iq2Xxs, hidden, experts * ff);
    let uw = mk(&mut rng, GgmlType::Iq2Xxs, hidden, experts * ff);
    let dw = mk(&mut rng, GgmlType::Q2K, ff, experts * hidden);
    let x = tensor(&ctx, &f32s(&mut rng, m * hidden, -2.0, 2.0));
    let tsel =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[sel.len()], DType::U32)
            .unwrap();
    let tw = tensor(&ctx, &f32s(&mut rng, m * used, 0.1, 0.6));
    let shared = f32s(&mut rng, m * hidden, -1.0, 1.0);
    let gs = MoeGroupScratch::new(&ctx, m * used, experts, ff, hidden).unwrap();
    for limit in [0.0f32, 10.0] {
        // The per-pair f32 kernels: mid and the routed sum plus shared.
        let mid_ref = zeros(&ctx, m * used * ff);
        let out_ref = tensor(&ctx, &shared);
        run(&ctx, |p| {
            moe_gate_up(
                &ctx, p, &gw, &uw, ff, &x, &tsel, &tw, &mid_ref, m, used, limit,
            )
            .unwrap();
            moe_down(
                &ctx,
                p,
                &dw,
                hidden,
                &mid_ref,
                &tsel,
                Some(&out_ref),
                &out_ref,
                m,
                used,
            )
            .unwrap();
        });
        let mid_ref = mid_ref.to_f32().unwrap();
        let out_ref = out_ref.to_f32().unwrap();
        for (tile_rows, tiles) in [(64usize, MoeTiles::R64), (128, MoeTiles::R128)] {
            let route = |dot: usize| {
                let out = tensor(&ctx, &shared);
                run(&ctx, |p| {
                    moe_grouped_with(
                        &ctx, p, &gw, &uw, &dw, ff, hidden, &x, &tsel, &tw, &out, &gs,
                        m, used, experts, limit, true, false, tiles, dot,
                    )
                    .unwrap()
                });
                (
                    gs.mid.to_f32().unwrap(),
                    gs.down.to_f32().unwrap(),
                    out.to_f32().unwrap(),
                )
            };
            let tiles = route(0);
            let dot = route(MOE_DOT_ROWS);
            let again = route(MOE_DOT_ROWS);
            let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&dot.0), bits(&again.0), "mid repeat, tiles {tile_rows}");
            assert_eq!(bits(&dot.2), bits(&again.2), "out repeat, tiles {tile_rows}");
            // Routed sums against the f32 kernels, both routes.
            let scale = (out_ref.iter().map(|v| v * v).sum::<f32>()
                / out_ref.len() as f32)
                .sqrt();
            // Unclamped, the tiles' worst element is ~3.1% of the RMS, the
            // register path's ~2.3% (bfloat inputs and intermediate).
            for (k, ((a, b), r)) in tiles.2.iter().zip(&dot.2).zip(&out_ref).enumerate()
            {
                assert!(
                    (a - r).abs() <= 4e-2 * scale,
                    "limit {limit} tiles {tile_rows} out {k}"
                );
                assert!(
                    (b - r).abs() <= 4e-2 * scale,
                    "limit {limit} dot {tile_rows} out {k}"
                );
            }
            let mut err = [0f64; 2];
            for (pair, &e) in sel.iter().enumerate() {
                let c = occ[e as usize];
                let on_dot = c <= MOE_DOT_ROWS && c <= tile_rows;
                let (mr, mt, md) = (
                    &mid_ref[pair * ff..(pair + 1) * ff],
                    &tiles.0[pair * ff..(pair + 1) * ff],
                    &dot.0[pair * ff..(pair + 1) * ff],
                );
                let (dt, dd) = (
                    &tiles.1[pair * hidden..(pair + 1) * hidden],
                    &dot.1[pair * hidden..(pair + 1) * hidden],
                );
                if on_dot {
                    assert_ne!(
                        bits(mt),
                        bits(md),
                        "expert {e} ({c} rows) took the tiles"
                    );
                    assert_ne!(
                        bits(dt),
                        bits(dd),
                        "expert {e} ({c} rows) down took the tiles"
                    );
                    let ms = (mr.iter().map(|v| v * v).sum::<f32>() / ff as f32).sqrt();
                    // mid is bfloat: half a bfloat step of the value plus the
                    // inputs' bfloat rounding over the row. (The tiles round
                    // every weight too: their worst element is a few times
                    // that, compared in aggregate below.)
                    for (j, ((t, d), r)) in mt.iter().zip(md).zip(mr).enumerate() {
                        let tol = r.abs() / 128.0 + 2e-2 * ms + 1e-6;
                        assert!(
                            (d - r).abs() <= tol,
                            "limit {limit} expert {e} pair {pair} mid {j}: {d} vs {r}"
                        );
                        err[0] += f64::from(t - r).powi(2);
                        err[1] += f64::from(d - r).powi(2);
                    }
                } else {
                    assert_eq!(
                        bits(mt),
                        bits(md),
                        "expert {e} ({c} rows) mid, tiles {tile_rows}"
                    );
                    assert_eq!(
                        bits(dt),
                        bits(dd),
                        "expert {e} ({c} rows) down, tiles {tile_rows}"
                    );
                }
            }
            assert!(
                err[1] <= err[0],
                "limit {limit} tiles {tile_rows}: register path mid error {} above tiles' {}",
                err[1],
                err[0]
            );
        }
    }
}

/// The GPU zero fill (`zero`) clears exactly its tensor: a view 64 values
/// into a nonzero buffer, 3 140 values long (785 16-byte units: the last
/// 256-thread group partial), with the values around it untouched.
#[test]
fn gpu_zero_fills_its_view_only() {
    let ctx = ctx();
    let (lead, len, tail) = (64usize, 4 * (256 * 3 + 17), 64usize);
    let n = lead + len + tail;
    let pattern: Vec<f32> = (0..n).map(|i| 1.0 + i as f32).collect();
    let all = tensor(&ctx, &pattern);
    let view = all.view(lead, &[len]).unwrap();
    run(&ctx, |p| zero(&ctx, p, &view).unwrap());
    let got = all.to_f32().unwrap();
    for (i, (&g, &p)) in got.iter().zip(&pattern).enumerate() {
        let want = if (lead..lead + len).contains(&i) { 0.0 } else { p };
        assert_eq!(g.to_bits(), want.to_bits(), "value {i}");
    }
    // A length that is not whole 16-byte units is refused.
    let odd = all.view(lead, &[len - 1]).unwrap();
    let pass = ctx.begin().unwrap();
    assert!(zero(&ctx, &pass, &odd).is_err());
    pass.commit_wait().unwrap();
}

/// The prefill's grouped routed experts at the model's shapes (gate/up
/// IQ2_XXS 2048 x 4096, down Q2_K 4096 x 2048) over 64 experts, for runs
/// whose pairs per expert match a 256-token and a 4K-token prompt of the
/// model (288 experts, 8 used), and a 24- and 64-token prompt: best of five
/// passes of four calls.
#[test]
#[ignore = "timing only"]
fn moe_grouped_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(72);
    let (experts, hidden, ff, used) = (64, 4096, 2048, 8);
    let mk = |rng: &mut StdRng, ty, cols, rows| {
        let raw = random_blocks(rng, ty, rows * cols);
        QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap()
    };
    let gw = mk(&mut rng, GgmlType::Iq2Xxs, hidden, experts * ff);
    let uw = mk(&mut rng, GgmlType::Iq2Xxs, hidden, experts * ff);
    let dw = mk(&mut rng, GgmlType::Q2K, ff, experts * hidden);
    // Rows such that pairs per expert = n * 8 / 288 for prompts of 256, 1K
    // and 4K tokens; DeepSeek V4's 2K (6 of 256: 48 a expert). A 24-token
    // prompt picks ~140 of 288 experts, 1.4 pairs each; 64 tokens ~240, 2.1
    // each.
    for (label, m) in [
        ("24-token density", 11),
        ("64-token density", 17),
        ("256-token density", 57),
        ("1K-token density", 228),
        ("4K-token density", 910),
        ("DS4 2K density", 384),
    ] {
        let sel: Vec<u32> = (0..m)
            .flat_map(|i| {
                let start = (i * 37) % experts;
                (0..used).map(move |s| ((start + s * 7) % experts) as u32)
            })
            .collect();
        let x = tensor(&ctx, &f32s(&mut rng, m * hidden, -1.0, 1.0));
        let tsel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel),
            &[sel.len()],
            DType::U32,
        )
        .unwrap();
        let tw = tensor(&ctx, &f32s(&mut rng, m * used, 0.1, 0.6));
        let out = zeros(&ctx, m * hidden);
        let gs = MoeGroupScratch::new(&ctx, m * used, experts, ff, hidden).unwrap();
        for (tile_rows, dot) in
            [(MoeTiles::R64, 0), (MoeTiles::R64, MOE_DOT_ROWS), (MoeTiles::R128, 0)]
        {
            let mut best = f64::MAX;
            for _ in 0..5 {
                let pass = ctx.begin().unwrap();
                for _ in 0..4 {
                    moe_grouped_with(
                        &ctx, &pass, &gw, &uw, &dw, ff, hidden, &x, &tsel, &tw, &out,
                        &gs, m, used, experts, 10.0, true, false, tile_rows, dot,
                    )
                    .unwrap();
                    pass.memory_barrier().unwrap();
                }
                let t = std::time::Instant::now();
                pass.commit_wait().unwrap();
                best = best.min(t.elapsed().as_secs_f64() / 4.0);
            }
            println!(
                "moe grouped {label:20} m {m:4} tiles {tile_rows:?}{}: {:8.1} us",
                if dot > 0 { " dot" } else { "    " },
                best * 1e6
            );
        }
    }
}

/// DeepSeek V4's prompt-run Q8_0 GEMMs over bfloat input at a run of 2 048
/// rows; the grouped output projection's eight groups as one batched grid
/// and as a dispatch a group (the model's): best of three passes of four
/// calls.
#[test]
#[ignore = "timing only"]
fn gemm_bx_timing_ds4() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(80);
    let m = 2048;
    for (label, cols, rows, batches, split) in [
        ("q_a 1024x4096", 4096usize, 1024usize, 1usize, false),
        ("kv 512x4096", 4096, 512, 1, false),
        ("q_b 32768x1024", 1024, 32768, 1, false),
        ("out_a 8 x 1024x4096 batched", 4096, 8192, 8, false),
        ("out_a 8 dispatches", 4096, 8192, 8, true),
        ("out_b 4096x8192", 8192, 4096, 1, false),
        ("shexp gate 2048x4096", 4096, 2048, 1, false),
        ("shexp down 4096x2048", 2048, 4096, 1, false),
    ] {
        let raw = random_blocks(&mut rng, GgmlType::Q8_0, rows * cols);
        let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, cols, rows).unwrap();
        let xcols = cols * batches;
        let x = tensor(&ctx, &f32s(&mut rng, m * xcols, -1.0, 1.0));
        let n = rows / batches;
        let y = zeros(&ctx, m * rows);
        let xb = Tensor::zeros(&ctx, &[m * xcols], DType::BF16).unwrap();
        run(&ctx, |p| to_bf16(&ctx, p, &x, &xb, m * xcols).unwrap());
        let l = GemmLayout {
            ldx: xcols,
            ldy: rows,
            batches,
            x_batch: cols,
            w_batch: n,
            y_batch: n,
        };
        let mut best = f64::MAX;
        for _ in 0..3 {
            let pass = ctx.begin().unwrap();
            for _ in 0..4 {
                if !split {
                    gemm_bx_with(&ctx, &pass, &w, &xb, &y, m, n, l).unwrap();
                    continue;
                }
                for b in 0..batches {
                    let one = GemmLayout { batches: 1, ..l };
                    let xv = xb.view(b * cols, &[m * xcols - b * cols]).unwrap();
                    let yv = y.view(b * n, &[m * rows - b * n]).unwrap();
                    let t = w.t.view(b * n * w.row_bytes, &[n * w.row_bytes]).unwrap();
                    let wv = QWeight::new(t, GgmlType::Q8_0, cols, n).unwrap();
                    gemm_bx_with(&ctx, &pass, &wv, &xv, &yv, m, n, one).unwrap();
                }
            }
            let t = std::time::Instant::now();
            pass.commit_wait().unwrap();
            best = best.min(t.elapsed().as_secs_f64() / 4.0);
        }
        println!(
            "gemm_bx {label:28} m {m}: {:8.1} us  {:5.1} TFLOP/s",
            best * 1e6,
            2.0 * (m * rows * cols) as f64 / best / 1e12
        );
    }
}

/// The prefill's dense GEMMs at the model's shapes for a run of 1 024 rows:
/// best of three passes of four calls.
#[test]
#[ignore = "timing only"]
fn gemm_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(73);
    let m = 1024;
    for (label, ty, cols, rows) in [
        ("kda_v Q8_0 8192x4096", GgmlType::Q8_0, 4096usize, 8192usize),
        ("kda_out Q8_0 4096x8192", GgmlType::Q8_0, 8192, 4096),
        ("kda_q Q4_K 8192x4096", GgmlType::Q4K, 4096, 8192),
        ("f_b Q8_0 8192x128", GgmlType::Q8_0, 128, 8192),
        ("shexp Q8_0 2048x4096", GgmlType::Q8_0, 4096, 2048),
    ] {
        let raw = random_blocks(&mut rng, ty, rows * cols);
        let w = QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap();
        let x = tensor(&ctx, &f32s(&mut rng, m * cols, -1.0, 1.0));
        let y = zeros(&ctx, m * rows);
        let xb = Tensor::zeros(&ctx, &[m * cols], DType::BF16).unwrap();
        run(&ctx, |p| to_bf16(&ctx, p, &x, &xb, m * cols).unwrap());
        for bx in [false, true] {
            let mut best = f64::MAX;
            for _ in 0..3 {
                let pass = ctx.begin().unwrap();
                for _ in 0..4 {
                    if bx {
                        gemm_bx(&ctx, &pass, &w, &xb, &y, m).unwrap();
                    } else {
                        gemm(&ctx, &pass, &w, &x, &y, m).unwrap();
                    }
                }
                let t = std::time::Instant::now();
                pass.commit_wait().unwrap();
                best = best.min(t.elapsed().as_secs_f64() / 4.0);
            }
            println!(
                "gemm {label:24} m {m}{}: {:8.1} us  {:5.1} TFLOP/s",
                if bx { " bx" } else { "" },
                best * 1e6,
                2.0 * (m * rows * cols) as f64 / best / 1e12
            );
        }
    }
}

/// Single-process interleaved ABBA timing of the eight-subgroup
/// 256-row `_bx` tile against the four-subgroup 128-row `_bx4` tile
/// and the 128-row `_bx16` tile (all forced through the test
/// helpers), Q8_0 and Q4_K, over prefill shapes. 20 rounds, rotating
/// order; each sample is a pass of four dispatches (well under the
/// 500 ms watchdog per submission). Prints min and median TFLOP/s.
#[test]
#[ignore = "timing only"]
fn gemm_bx_abba_sg8_vs_sg4() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(99);
    let shapes: [(usize, usize, usize); 10] = [
        (64, 4096, 8192),
        (64, 2048, 4096),
        (256, 4096, 4096),
        (256, 5120, 6144),
        (512, 4096, 12288),
        (512, 2048, 2048),
        (2048, 4096, 4096),
        (2048, 5120, 12288),
        (2048, 2048, 2048),
        (64, 5120, 12288),
    ];
    for ty in [GgmlType::Q8_0, GgmlType::Q4K] {
        for &(m, k, n) in &shapes {
            let raw = random_blocks(&mut rng, ty, n * k);
            let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).unwrap();
            let x = tensor(&ctx, &f32s(&mut rng, m * k, -1.0, 1.0));
            let y = zeros(&ctx, m * n);
            let xb = Tensor::zeros(&ctx, &[m * k], DType::BF16).unwrap();
            run(&ctx, |p| {
                to_bf16(&ctx, p, &x, &xb, m * k).unwrap();
            });
            let l = GemmLayout {
                ldx: k,
                ldy: n,
                batches: 1,
                x_batch: 0,
                w_batch: 0,
                y_batch: 0,
            };
            let time_variant = |variant: u8| -> f64 {
                let pass = ctx.begin().unwrap();
                for _ in 0..4 {
                    match variant {
                        0 => gemm_bx_with_sg4(&ctx, &pass, &w, &xb, &y, m, n, l, false)
                            .unwrap(),
                        1 => gemm_bx_with_sg4(&ctx, &pass, &w, &xb, &y, m, n, l, true)
                            .unwrap(),
                        _ => gemm_bx_with_bx16(&ctx, &pass, &w, &xb, &y, m, n, l)
                            .unwrap(),
                    }
                }
                let t = std::time::Instant::now();
                pass.commit_wait().unwrap();
                t.elapsed().as_secs_f64() / 4.0
            };
            for _ in 0..2 {
                for v in 0..3u8 {
                    let _ = time_variant(v);
                }
            }
            let mut samples = [Vec::new(), Vec::new(), Vec::new()];
            for r in 0..20 {
                let order = [r % 3, (r + 1) % 3, (r + 2) % 3];
                for &v in &order {
                    samples[v as usize].push(time_variant(v));
                }
            }
            let stats = |v: &[f64]| -> (f64, f64) {
                let mut s = v.to_vec();
                s.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let tf = |t: f64| 2.0 * (m * n * k) as f64 / t / 1e12;
                (tf(*s.first().unwrap()), tf(s[s.len() / 2]))
            };
            let (sg8_min, sg8_med) = stats(&samples[0]);
            let (sg4_min, sg4_med) = stats(&samples[1]);
            let (bx16_min, bx16_med) = stats(&samples[2]);
            println!(
                "ABBA {ty:?} m={m} k={k} n={n}: sg8 min={sg8_min:5.1} med={sg8_med:5.1} | sg4 min={sg4_min:5.1} med={sg4_med:5.1} | bx16 min={bx16_min:5.1} med={bx16_med:5.1} TFLOP/s (med sg4/sg8={:.3} bx16/sg8={:.3})",
                sg4_med / sg8_med,
                bx16_med / sg8_med
            );
        }
    }
}

/// The 128-row `_bx16` tile gives the 256-row `_bx` tile's results bit
/// for bit on ragged shapes.
#[test]
fn gemm_bx_bx16_matches_sg8_ragged() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(102);
    for (ty, cols, rows, m) in [
        (GgmlType::Q8_0, 256usize, 100usize, 70usize),
        (GgmlType::Q4K, 512, 72, 128),
        (GgmlType::Q8_0, 192, 65, 129),
        (GgmlType::Q4K, 256, 40, 33),
        (GgmlType::Q8_0, 256, 136, 256),
    ] {
        let raw = random_blocks(&mut rng, ty, rows * cols);
        let w = QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap();
        let tx = tensor(&ctx, &f32s(&mut rng, m * cols, -1.0, 1.0));
        let xb = Tensor::zeros(&ctx, &[m * cols], DType::BF16).unwrap();
        let (y8, y16) = (zeros(&ctx, m * rows), zeros(&ctx, m * rows));
        let l = GemmLayout {
            ldx: cols,
            ldy: rows,
            batches: 1,
            x_batch: 0,
            w_batch: 0,
            y_batch: 0,
        };
        run(&ctx, |p| {
            to_bf16(&ctx, p, &tx, &xb, m * cols).unwrap();
            p.memory_barrier().unwrap();
            gemm_bx_with_sg4(&ctx, p, &w, &xb, &y8, m, rows, l, false).unwrap();
            gemm_bx_with_bx16(&ctx, p, &w, &xb, &y16, m, rows, l).unwrap();
        });
        let (a, b) = (y8.to_f32().unwrap(), y16.to_f32().unwrap());
        assert!(
            a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()),
            "{ty:?} {rows} x {cols}, {m} rows"
        );
    }
}

/// Focused ABBA of the 128-row `_bx16` tile against the 256-row `_bx`
/// tile at short runs (m = 32, 64, 128), Q8_0 and Q4_K, 20 interleaved
/// rounds each. Prints min and median TFLOP/s per variant.
#[test]
#[ignore = "timing only"]
fn gemm_bx_abba_small_m() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(101);
    for ty in [GgmlType::Q8_0, GgmlType::Q4K] {
        for &(m, k, n) in &[
            (32usize, 4096usize, 8192usize),
            (32, 2048, 4096),
            (64, 4096, 8192),
            (64, 2048, 4096),
            (64, 5120, 12288),
            (128, 4096, 8192),
            (128, 2048, 4096),
            (128, 5120, 12288),
        ] {
            let raw = random_blocks(&mut rng, ty, n * k);
            let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).unwrap();
            let x = tensor(&ctx, &f32s(&mut rng, m * k, -1.0, 1.0));
            let y = zeros(&ctx, m * n);
            let xb = Tensor::zeros(&ctx, &[m * k], DType::BF16).unwrap();
            run(&ctx, |p| {
                to_bf16(&ctx, p, &x, &xb, m * k).unwrap();
            });
            let l = GemmLayout {
                ldx: k,
                ldy: n,
                batches: 1,
                x_batch: 0,
                w_batch: 0,
                y_batch: 0,
            };
            let time_one = |bx16: bool| -> f64 {
                let pass = ctx.begin().unwrap();
                for _ in 0..4 {
                    if bx16 {
                        gemm_bx_with_bx16(&ctx, &pass, &w, &xb, &y, m, n, l).unwrap();
                    } else {
                        gemm_bx_with_sg4(&ctx, &pass, &w, &xb, &y, m, n, l, false)
                            .unwrap();
                    }
                }
                let t = std::time::Instant::now();
                pass.commit_wait().unwrap();
                t.elapsed().as_secs_f64() / 4.0
            };
            for _ in 0..2 {
                let _ = time_one(false);
                let _ = time_one(true);
            }
            let mut sg8 = Vec::new();
            let mut bx16 = Vec::new();
            for r in 0..20 {
                if r % 2 == 0 {
                    sg8.push(time_one(false));
                    bx16.push(time_one(true));
                } else {
                    bx16.push(time_one(true));
                    sg8.push(time_one(false));
                }
            }
            let stats = |v: &[f64]| -> (f64, f64) {
                let mut s = v.to_vec();
                s.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let tf = |t: f64| 2.0 * (m * n * k) as f64 / t / 1e12;
                (tf(*s.first().unwrap()), tf(s[s.len() / 2]))
            };
            let (a_min, a_med) = stats(&sg8);
            let (b_min, b_med) = stats(&bx16);
            println!(
                "SMALLM {ty:?} m={m} k={k} n={n}: sg8 min={a_min:5.1} med={a_med:5.1} | bx16 min={b_min:5.1} med={b_med:5.1} TFLOP/s (med bx16/sg8={:.3})",
                b_med / a_med
            );
        }
    }
}

/// Focused ABBA of the 128-row `_bx16` tile against the four-subgroup
/// `_bx4` tile on wide shapes (`n = 8192, k = 2048`) at small `m`
/// (9, 16, 24, 32), Q8_0 and Q4_K, 20 interleaved rounds each.
#[test]
#[ignore = "timing only"]
fn gemm_bx_abba_bx16_vs_bx4_wide() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(102);
    let (k, n) = (2048usize, 8192usize);
    for ty in [GgmlType::Q8_0, GgmlType::Q4K] {
        for &m in &[9usize, 16, 24, 32] {
            let raw = random_blocks(&mut rng, ty, n * k);
            let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).unwrap();
            let x = tensor(&ctx, &f32s(&mut rng, m * k, -1.0, 1.0));
            let y = zeros(&ctx, m * n);
            let xb = Tensor::zeros(&ctx, &[m * k], DType::BF16).unwrap();
            run(&ctx, |p| {
                to_bf16(&ctx, p, &x, &xb, m * k).unwrap();
            });
            let l = GemmLayout {
                ldx: k,
                ldy: n,
                batches: 1,
                x_batch: 0,
                w_batch: 0,
                y_batch: 0,
            };
            let time_one = |bx16: bool| -> f64 {
                let pass = ctx.begin().unwrap();
                for _ in 0..4 {
                    if bx16 {
                        gemm_bx_with_bx16(&ctx, &pass, &w, &xb, &y, m, n, l).unwrap();
                    } else {
                        gemm_bx_with_sg4(&ctx, &pass, &w, &xb, &y, m, n, l, true)
                            .unwrap();
                    }
                }
                let t = std::time::Instant::now();
                pass.commit_wait().unwrap();
                t.elapsed().as_secs_f64() / 4.0
            };
            for _ in 0..2 {
                let _ = time_one(false);
                let _ = time_one(true);
            }
            let mut bx4 = Vec::new();
            let mut bx16 = Vec::new();
            for r in 0..20 {
                if r % 2 == 0 {
                    bx4.push(time_one(false));
                    bx16.push(time_one(true));
                } else {
                    bx16.push(time_one(true));
                    bx4.push(time_one(false));
                }
            }
            let stats = |v: &[f64]| -> (f64, f64) {
                let mut s = v.to_vec();
                s.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let tf = |t: f64| 2.0 * (m * n * k) as f64 / t / 1e12;
                (tf(*s.first().unwrap()), tf(s[s.len() / 2]))
            };
            let (a_min, a_med) = stats(&bx4);
            let (b_min, b_med) = stats(&bx16);
            println!(
                "BX16_VS_BX4 {ty:?} m={m} k={k} n={n}: bx4 min={a_min:5.1} med={a_med:5.1} | bx16 min={b_min:5.1} med={b_med:5.1} TFLOP/s (med bx16/bx4={:.3})",
                b_med / a_med
            );
        }
    }
}

/// The forced four-subgroup and eight-subgroup `_bx` forms agree bit for
/// bit on ragged shapes, and a NaN in X propagates to every output of
/// its row in both forms.
#[test]
fn gemm_bx_sg4_matches_sg8_ragged_nan() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(100);
    for (ty, cols, rows, m) in [
        (GgmlType::Q8_0, 256usize, 100usize, 70usize),
        (GgmlType::Q4K, 512, 72, 129),
        (GgmlType::Q8_0, 192, 65, 257),
        (GgmlType::Q4K, 256, 40, 33),
    ] {
        let raw = random_blocks(&mut rng, ty, rows * cols);
        let w = QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap();
        let mut x = f32s(&mut rng, m * cols, -1.0, 1.0);
        x[3 * cols + 7] = f32::NAN;
        let tx = tensor(&ctx, &x);
        let xb = Tensor::zeros(&ctx, &[m * cols], DType::BF16).unwrap();
        let (y8, y4) = (zeros(&ctx, m * rows), zeros(&ctx, m * rows));
        let l = GemmLayout {
            ldx: cols,
            ldy: rows,
            batches: 1,
            x_batch: 0,
            w_batch: 0,
            y_batch: 0,
        };
        run(&ctx, |p| {
            to_bf16(&ctx, p, &tx, &xb, m * cols).unwrap();
            p.memory_barrier().unwrap();
            gemm_bx_with_sg4(&ctx, p, &w, &xb, &y8, m, rows, l, false).unwrap();
            gemm_bx_with_sg4(&ctx, p, &w, &xb, &y4, m, rows, l, true).unwrap();
        });
        let (a, b) = (y8.to_f32().unwrap(), y4.to_f32().unwrap());
        assert!(
            a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()),
            "{ty:?} {rows} x {cols}, {m} rows"
        );
        assert!(
            a[3 * rows..4 * rows].iter().all(|v| v.is_nan()),
            "NaN row in {ty:?} {rows} x {cols}, {m} rows"
        );
    }
}

/// The fused gate/up/SwiGLU expert GEMM gives the separate GEMMs' and
/// SwiGLU's values bit for bit, with tiles of 64 rows and of 128 (the
/// same again): experts with 16, 32, 48, 64, 65, 100 and 129 pairs (one
/// to four working subgroups, a second tile), small ones, unused ones;
/// the clamp off, tight and loose.
#[test]
fn moe_grouped_fused_matches_separate() {
    let ctx = ctx();
    // The bfloat GEMMs run on matrix units only.
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(74);
    let (experts, hidden, ff, used, m) = (12, 1024, 512, 8, 60);
    let mk = |rng: &mut StdRng, ty, cols, rows| {
        let raw = random_blocks(rng, ty, rows * cols);
        QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap()
    };
    let gw = mk(&mut rng, GgmlType::Iq2Xxs, hidden, experts * ff);
    let uw = mk(&mut rng, GgmlType::Iq2Xxs, hidden, experts * ff);
    let dw = mk(&mut rng, GgmlType::Q2K, ff, experts * hidden);
    // 480 pairs in a scrambled order.
    let counts = [16usize, 32, 48, 64, 65, 0, 129, 100, 16, 10, 0, 0];
    assert_eq!(counts.iter().sum::<usize>(), m * used);
    let mut sel: Vec<u32> = counts
        .iter()
        .enumerate()
        .flat_map(|(e, &c)| std::iter::repeat_n(e as u32, c))
        .collect();
    for i in (1..sel.len()).rev() {
        sel.swap(i, rng.gen_range(0..=i));
    }
    let x = tensor(&ctx, &f32s(&mut rng, m * hidden, -2.0, 2.0));
    let tsel =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[sel.len()], DType::U32)
            .unwrap();
    let tw = tensor(&ctx, &f32s(&mut rng, m * used, 0.1, 0.6));
    let gs = MoeGroupScratch::new(&ctx, m * used, experts, ff, hidden).unwrap();
    for limit in [0.0f32, 1e-3, 10.0] {
        let mut got = Vec::new();
        for (fused, tile_rows) in [
            (true, MoeTiles::R64),
            (false, MoeTiles::R64),
            (true, MoeTiles::R128),
            (false, MoeTiles::R128),
        ] {
            let out = zeros(&ctx, m * hidden);
            run(&ctx, |p| {
                moe_grouped_with(
                    &ctx, p, &gw, &uw, &dw, ff, hidden, &x, &tsel, &tw, &out, &gs, m,
                    used, experts, limit, fused, false, tile_rows, 0,
                )
                .unwrap()
            });
            got.push((gs.mid.to_f32().unwrap(), out.to_f32().unwrap()));
        }
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        for k in 1..got.len() {
            assert_eq!(bits(&got[0].0), bits(&got[k].0), "mid, limit {limit}, {k}");
            assert_eq!(bits(&got[0].1), bits(&got[k].1), "out, limit {limit}, {k}");
        }
    }
}

/// The grouped route of Q2_K gate/up experts (separate GEMMs and SwiGLU)
/// against the per-pair kernels.
#[test]
fn moe_grouped_q2_k_gate_up_matches_per_pair_kernels() {
    let ctx = ctx();
    // The bfloat GEMMs run on matrix units only.
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(76);
    let (experts, hidden, ff, used, m) = (12, 512, 256, 8, 70);
    let g_raw = random_blocks(&mut rng, GgmlType::Q2K, experts * ff * hidden);
    let u_raw = random_blocks(&mut rng, GgmlType::Q2K, experts * ff * hidden);
    let d_raw = random_blocks(&mut rng, GgmlType::Q2K, experts * hidden * ff);
    let gw =
        QWeight::from_bytes(&ctx, &g_raw, GgmlType::Q2K, hidden, experts * ff).unwrap();
    let uw =
        QWeight::from_bytes(&ctx, &u_raw, GgmlType::Q2K, hidden, experts * ff).unwrap();
    let dw =
        QWeight::from_bytes(&ctx, &d_raw, GgmlType::Q2K, ff, experts * hidden).unwrap();
    let x = f32s(&mut rng, m * hidden, -2.0, 2.0);
    let sel: Vec<u32> = (0..m)
        .flat_map(|i| (0..used).map(move |s| ((i * (s + 1) + s * s) % experts) as u32))
        .collect();
    let wts = f32s(&mut rng, m * used, 0.1, 0.6);
    let shared = f32s(&mut rng, m * hidden, -1.0, 1.0);
    let tx = tensor(&ctx, &x);
    let tsel =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[sel.len()], DType::U32)
            .unwrap();
    let tw = tensor(&ctx, &wts);
    let grouped = tensor(&ctx, &shared);
    let reference = tensor(&ctx, &shared);
    let mid = zeros(&ctx, m * used * ff);
    let gs = MoeGroupScratch::new(&ctx, m * used, experts, ff, hidden).unwrap();
    run(&ctx, |p| {
        moe_grouped(
            &ctx, p, &gw, &uw, &dw, ff, hidden, &tx, &tsel, &tw, &grouped, &gs, m,
            used, experts, 0.05,
        )
        .unwrap();
        moe_gate_up(&ctx, p, &gw, &uw, ff, &tx, &tsel, &tw, &mid, m, used, 0.05)
            .unwrap();
        moe_down(
            &ctx,
            p,
            &dw,
            hidden,
            &mid,
            &tsel,
            Some(&reference),
            &reference,
            m,
            used,
        )
        .unwrap();
    });
    let a = grouped.to_f32().unwrap();
    let b = reference.to_f32().unwrap();
    let scale = (b.iter().map(|v| v * v).sum::<f32>() / b.len() as f32).sqrt();
    for (k, (x, y)) in a.iter().zip(&b).enumerate() {
        assert!((x - y).abs() <= 3e-2 * scale, "element {k}: {x} vs {y}");
    }
}

/// Measure the actual sets of Q8_0 projections that share one input in
/// Glimmer. Repeat a bank of valid blocks to keep fixture generation short.
#[test]
#[ignore = "timing only"]
fn gemv_glimmer_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(215);
    let ty = GgmlType::Q8_0;
    let repeat = 8;
    for (label, cols, sizes) in [
        ("qkv", 6656, &[4096, 256, 256, 4096][..]),
        ("out", 4096, &[6656][..]),
        ("gate_up", 6656, &[19968, 19968][..]),
        ("down", 19968, &[6656][..]),
        ("head", 6656, &[202048][..]),
        ("ds4", 1024, &[32768][..]),
    ] {
        let weights: Vec<_> = sizes
            .iter()
            .map(|&rows| {
                let raw = random_blocks(&mut rng, ty, 64 * cols).repeat(rows / 64);
                QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap()
            })
            .collect();
        let x = tensor(&ctx, &f32s(&mut rng, 8 * cols, -1.0, 1.0));
        let ys: Vec<_> = sizes.iter().map(|&n| zeros(&ctx, n * 8)).collect();
        let sets: Vec<_> = weights.iter().zip(&ys).collect();
        for m in [1, 2, 4, 5, 6, 8] {
            let mut best = f64::MAX;
            for _ in 0..4 {
                let pass = ctx.begin().unwrap();
                for _ in 0..repeat {
                    if label == "ds4" {
                        gemv_sets_r2(&ctx, &pass, &sets, &x, m).unwrap();
                    } else {
                        GemvMode::WideVerify.sets(&ctx, &pass, &sets, &x, m).unwrap();
                    }
                }
                let t = std::time::Instant::now();
                pass.commit_wait().unwrap();
                best = best.min(t.elapsed().as_secs_f64());
            }
            println!("shape {label} {m} {:.2}", best / repeat as f64 * 1e6);
        }
    }
}

/// The decode GEMVs at one and more rows (the verify pass's m = 2): the
/// step's main shapes, best of five passes of `LILY_GLM53_REPEAT` calls over
/// four weight copies; rows from `LILY_GLM53_ROWS` (default "1,2").
#[test]
#[ignore = "timing only"]
fn gemv_rows_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(68);
    let repeat: usize = std::env::var("LILY_GLM53_REPEAT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let rows_list: Vec<usize> = std::env::var("LILY_GLM53_ROWS")
        .unwrap_or_else(|_| "1,2".into())
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    let shapes = [
        ("kda_v Q8_0 8192x4096", GgmlType::Q8_0, 4096, 8192),
        ("kda_out Q8_0 4096x8192", GgmlType::Q8_0, 8192, 4096),
        ("shexp Q8_0 2048x4096", GgmlType::Q8_0, 4096, 2048),
        ("q_a Q8_0 1536x4096", GgmlType::Q8_0, 4096, 1536),
        ("f_b Q8_0 8192x128", GgmlType::Q8_0, 128, 8192),
        ("kda_q Q4_K 8192x4096", GgmlType::Q4K, 4096, 8192),
        ("router F32 288x4096", GgmlType::F32, 4096, 288),
        ("attention Q4_0 2048x2304", GgmlType::Q4_0, 2304, 2048),
        ("attention IQ4_XS 2048x2304", GgmlType::Iq4Xs, 2304, 2048),
        ("attention IQ4_NL 2048x2304", GgmlType::Iq4Nl, 2304, 2048),
        ("attention IQ2_XXS 2048x2304", GgmlType::Iq2Xxs, 2304, 2048),
    ];
    for (label, ty, cols, rows) in shapes {
        let ws: Vec<QWeight> = (0..4)
            .map(|_| {
                let raw = random_blocks(&mut rng, ty, rows * cols);
                QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap()
            })
            .collect();
        let mut line = format!("{label:24}");
        for &m in &rows_list {
            let x = tensor(&ctx, &f32s(&mut rng, m * cols, -1.0, 1.0));
            let y = zeros(&ctx, m * rows);
            let mut best = f64::MAX;
            for _ in 0..5 {
                let pass = ctx.begin().unwrap();
                for r in 0..repeat {
                    gemv(&ctx, &pass, &ws[r % 4], &x, &y, m).unwrap();
                }
                let t = std::time::Instant::now();
                pass.commit_wait().unwrap();
                best = best.min(t.elapsed().as_secs_f64());
            }
            line += &format!("  m={m} {:6.1} us", best / repeat as f64 * 1e6);
        }
        println!("{line}");
    }
}

/// The routed experts' kernels for two rows (a verify pass) sharing
/// `shared` of their 8 experts, against one row: model shapes as
/// [`moe_timing`]. Prints us a layer for gate/up and down.
#[test]
#[ignore = "timing only"]
fn moe_rows_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(69);
    let repeat: usize = std::env::var("LILY_GLM53_REPEAT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let (experts, hidden, ff, used) = (32, 4096, 2048, 8);
    let mk = |rng: &mut StdRng, ty, cols, rows| {
        let raw = random_blocks(rng, ty, rows * cols);
        QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap()
    };
    let layers: Vec<(QWeight, QWeight, QWeight)> = (0..4)
        .map(|_| {
            (
                mk(&mut rng, GgmlType::Iq2Xxs, hidden, experts * ff),
                mk(&mut rng, GgmlType::Iq2Xxs, hidden, experts * ff),
                mk(&mut rng, GgmlType::Q2K, ff, experts * hidden),
            )
        })
        .collect();
    let x = tensor(&ctx, &f32s(&mut rng, 2 * hidden, -1.0, 1.0));
    let tw = tensor(&ctx, &vec![0.3f32; 2 * used]);
    let mid = zeros(&ctx, 2 * used * ff);
    let out = zeros(&ctx, 2 * hidden);
    for (m, shared) in [(1usize, 0usize), (2, 0), (2, 2), (2, 4), (2, 8)] {
        // Row 0 takes experts 0, 3, 6, ..; row 1 the first `shared` of
        // those (in another order) and then experts of its own.
        let mut sel: Vec<u32> = (0..used as u32).map(|i| i * 3).collect();
        let mut second: Vec<u32> = (0..shared as u32).rev().map(|i| i * 3).collect();
        second.extend((0..(used - shared) as u32).map(|i| i * 3 + 1));
        sel.extend(second);
        let tsel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel),
            &[sel.len()],
            DType::U32,
        )
        .unwrap();
        let mut line = format!("moe m={m} shared {shared}:");
        for part in 0..2 {
            let mut best = f64::MAX;
            for _ in 0..5 {
                let pass = ctx.begin().unwrap();
                for r in 0..repeat {
                    let (g, u, d) = &layers[r % 4];
                    if part == 0 {
                        moe_gate_up(
                            &ctx, &pass, g, u, ff, &x, &tsel, &tw, &mid, m, used, 10.0,
                        )
                        .unwrap();
                    } else {
                        moe_down(
                            &ctx, &pass, d, hidden, &mid, &tsel, None, &out, m, used,
                        )
                        .unwrap();
                    }
                }
                let t = std::time::Instant::now();
                pass.commit_wait().unwrap();
                best = best.min(t.elapsed().as_secs_f64());
            }
            let name = if part == 0 { "gate_up" } else { "down" };
            line += &format!("  {name} {:6.1} us", best / repeat as f64 * 1e6);
        }
        println!("{line}");
    }
}

/// A GEMV's rows of m = 2..4 are bit-identical to the same activations'
/// one-row GEMV (a verify pass's rows to plain decode's), at Gemma's widths.
#[test]
fn gemv_rows_match_one_row_exactly() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(45);
    for ty in
        [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q8_0, GgmlType::Iq4Nl]
    {
        for (cols, rows) in [(2816usize, 72usize), (4096, 40)] {
            let raw = random_blocks(&mut rng, ty, rows * cols);
            let w = QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap();
            let x = f32s(&mut rng, GEMV_MAX_ROWS * cols, -1.0, 1.0);
            let tx = tensor(&ctx, &x);
            let mut one = Vec::new();
            for i in 0..GEMV_MAX_ROWS {
                let xi = tensor(&ctx, &x[i * cols..(i + 1) * cols]);
                let y = zeros(&ctx, rows);
                run(&ctx, |p| gemv(&ctx, p, &w, &xi, &y, 1).unwrap());
                one.extend(y.to_f32().unwrap());
            }
            for m in 2..=GEMV_MAX_ROWS {
                let y = zeros(&ctx, m * rows);
                run(&ctx, |p| gemv(&ctx, p, &w, &tx, &y, m).unwrap());
                let got = y.to_f32().unwrap();
                for (n, (a, b)) in got.iter().zip(&one[..m * rows]).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{ty:?} {cols} m={m} at {n}");
                }
            }
        }
    }
}

/// Q5_K GEMVs at the edges of the G16 kernel's routing (gemv_g16.comp on a
/// G16 GPU, an M4: a subgroup 4 output rows at m = 1, else 2): sets of 37
/// and 41 rows and per-head inputs of 4 rows (a subgroup's last rows past
/// the output), and activation rows a stride apart that is not a multiple
/// of 4 (glm53_gemv then). Every row count against the CPU, the outputs'
/// gaps and tails unwritten.
#[test]
fn gemv_g16_edges_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(46);
    let (ty, cols) = (GgmlType::Q5K, 512usize);
    // Outputs start as (and must keep, past what is written) this value.
    const UNWRITTEN: f32 = 1234.5;
    const TAIL: usize = 64;
    let mut weight = |rows: usize| {
        let raw = random_blocks(&mut rng, ty, rows * cols);
        (
            QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap(),
            mat(ty, &raw, rows, cols),
        )
    };
    let sets = [weight(37), weight(41), weight(44)];
    let head = weight(37);
    let strided = weight(40);
    let out = |n: usize| tensor(&ctx, &vec![UNWRITTEN; n + TAIL]);
    let g16 = |m: usize, l: &GemvLayout| {
        g16_gemv_name(&ctx, ty, cols, m, 44, *l, GemvMode::Standard)
    };
    for m in 1..=GEMV_MAX_ROWS {
        // gemv_sets: one input row for all three sets (x_group 44).
        let x = f32s(&mut rng, m * cols, -1.0, 1.0);
        let tx = tensor(&ctx, &x);
        let ys: Vec<Tensor> = sets.iter().map(|(w, _)| out(m * w.rows)).collect();
        let pairs: Vec<(&QWeight, &Tensor)> =
            sets.iter().map(|(w, _)| w).zip(&ys).collect();
        run(&ctx, |p| gemv_sets(&ctx, p, &pairs, &tx, m).unwrap());
        for ((w, cpu), y) in sets.iter().zip(&ys) {
            let mut want: Vec<f32> =
                (0..m).flat_map(|i| cpu.mv(&x[i * cols..(i + 1) * cols])).collect();
            want.resize(m * w.rows + TAIL, UNWRITTEN);
            assert_close(&y.to_f32().unwrap(), &want, 1e-4, 1e-4);
        }

        // Per-head inputs: rows 4 n .. 4 n + 4 read input vector n of their
        // activation row, outputs 40 apart (rows 37 .. 40 of each unwritten).
        let (w, cpu) = &head;
        let l = GemvLayout { x_group: 4, x_row_stride: 10 * cols, y_row_stride: 40 };
        let x = f32s(&mut rng, m * 10 * cols, -1.0, 1.0);
        let y = out((m - 1) * 40 + w.rows);
        let tx = tensor(&ctx, &x);
        run(&ctx, |p| gemv_with(&ctx, p, w, &tx, &y, m, l).unwrap());
        let mut want = vec![UNWRITTEN; (m - 1) * 40 + w.rows + TAIL];
        for i in 0..m {
            let yi = cpu.mv_grouped(&x[i * 10 * cols..(i + 1) * 10 * cols], 4);
            want[i * 40..i * 40 + w.rows].copy_from_slice(&yi);
        }
        assert_close(&y.to_f32().unwrap(), &want, 1e-4, 1e-4);

        // Activation rows cols + 1 and cols + 6 apart take glm53_gemv,
        // cols + 4 apart the G16 kernel.
        let (w, cpu) = &strided;
        for stride in [cols + 1, cols + 4, cols + 6] {
            let l =
                GemvLayout { x_group: w.rows, x_row_stride: stride, y_row_stride: 0 };
            let x = f32s(&mut rng, (m - 1) * stride + cols, -1.0, 1.0);
            let y = out(m * w.rows);
            let tx = tensor(&ctx, &x);
            run(&ctx, |p| gemv_with(&ctx, p, w, &tx, &y, m, l).unwrap());
            let mut want: Vec<f32> = (0..m)
                .flat_map(|i| cpu.mv(&x[i * stride..i * stride + cols]))
                .collect();
            want.resize(m * w.rows + TAIL, UNWRITTEN);
            assert_close(&y.to_f32().unwrap(), &want, 1e-4, 1e-4);
        }
    }
    // The side of the G16 routing each case is on, asserted after the
    // outputs so that a wrong routing shows first as wrong outputs.
    for m in 1..=GEMV_MAX_ROWS {
        for (x_group, x_row_stride, takes) in [
            (44, cols, true),
            (45, cols, true),
            (4, 10 * cols, true),
            (3, 10 * cols, false),
            (40, cols + 1, false),
            (40, cols + 4, true),
            (40, cols + 6, false),
        ] {
            let l = GemvLayout { x_group, x_row_stride, y_row_stride: 0 };
            assert_eq!(
                g16(m, &l).is_some(),
                ctx.g16() && takes,
                "x_group {x_group} stride {x_row_stride} at m={m}"
            );
        }
    }
    // Zero x_group is rejected cleanly (never panics in div_ceil).
    let tx_zero = zeros(&ctx, cols);
    let ty_zero = zeros(&ctx, strided.0.rows);
    let zero_l = GemvLayout { x_group: 0, x_row_stride: cols, y_row_stride: 0 };
    run(&ctx, |p| {
        assert!(
            gemv_with(&ctx, p, &strided.0, &tx_zero, &ty_zero, 1, zero_l).is_err(),
            "x_group == 0 must return an error"
        );
    });
    // Tiny normal F32 activation (2^-126) with quant code 1 and effective scale 1
    // must preserve the normal result (no delayed-rescaling underflow to zero).
    let tiny = f32::from_bits(0x0080_0000);
    let mut x_tiny = vec![0.0f32; cols];
    x_tiny[0] = tiny;
    let tx_tiny = tensor(&ctx, &x_tiny);
    for ty in [GgmlType::Q4K, GgmlType::Q5K] {
        let mut raw = vec![0u8; ty.row_bytes(cols).unwrap()];
        // d = 1.0f16 (0x3c00), dmin = 0.0f16, scale[0] = 1, first quant code = 1.
        raw[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        raw[4] = 1;
        let qs_off = if ty == GgmlType::Q5K { 48 } else { 16 };
        raw[qs_off] = 1;
        let w_tiny = QWeight::from_bytes(&ctx, &raw, ty, cols, 1).unwrap();
        let y_tiny = zeros(&ctx, 1);
        run(&ctx, |p| gemv(&ctx, p, &w_tiny, &tx_tiny, &y_tiny, 1).unwrap());
        assert_eq!(
            y_tiny.to_f32().unwrap()[0].to_bits(),
            tiny.to_bits(),
            "{ty:?} tiny normal activation must not underflow"
        );
    }
    // G16-specific per-block cancellation checks (the generic 16-lane reduction
    // combines different lanes first, so gate these exact assertions on ctx.g16()).
    if ctx.g16() {
        // Later block with equal scale and minimum terms (both within one sub-block,
        // across the two sub-blocks of a lane, and with rounded products) must not
        // wipe out an earlier block's small contribution (0.03125).
        for ty in [GgmlType::Q4K, GgmlType::Q5K] {
            let k_cancel = 512usize;
            let bb = ty.block_bytes();
            let qs_off = if ty == GgmlType::Q5K { 48 } else { 16 };
            for mode in 0u8..3u8 {
                let mut raw = vec![0u8; 2 * bb];
                // Block 0: d = 0.03125, dmin = 0, scale[0] = 1, q[0] = 1 -> +0.03125.
                raw[0..2]
                    .copy_from_slice(&f16::from_f32(0.03125).to_bits().to_le_bytes());
                raw[4] = 1;
                raw[qs_off] = 1;
                // Block 1:
                // mode 0: same-subblock exact (+2^20 - 2^20 = 0)
                // mode 1: cross-subblock exact (+2^20) + (-2^20) = 0
                // mode 2: same-subblock rounded products (d=dmin=1536, x=1024 + 2^-13) -> 0
                let b1 = &mut raw[bb..2 * bb];
                let d1 = if mode == 2 { 1536.0 } else { 1024.0 };
                b1[0..2].copy_from_slice(&f16::from_f32(d1).to_bits().to_le_bytes());
                b1[2..4].copy_from_slice(&f16::from_f32(d1).to_bits().to_le_bytes());
                b1[4] = 1;
                b1[if mode == 1 { 9 } else { 8 }] = 1;
                b1[qs_off] = 1;
                let w_c = QWeight::from_bytes(&ctx, &raw, ty, k_cancel, 1).unwrap();
                let x_val = if mode == 2 { 1024.0 + 2.0f32.powi(-13) } else { 1024.0 };
                let mut xc = vec![0.0f32; 2 * k_cancel];
                for r in 0..2 {
                    xc[r * k_cancel] = 1.0;
                    xc[r * k_cancel + 256] = x_val;
                    if mode == 1 {
                        xc[r * k_cancel + 288] = x_val;
                    }
                }
                let tx1 = tensor(&ctx, &xc[..k_cancel]);
                let tx2 = tensor(&ctx, &xc);
                let y1 = zeros(&ctx, 1);
                let y2 = zeros(&ctx, 2);
                run(&ctx, |p| {
                    gemv(&ctx, p, &w_c, &tx1, &y1, 1).unwrap();
                    gemv(&ctx, p, &w_c, &tx2, &y2, 2).unwrap();
                });
                let got1 = y1.to_f32().unwrap();
                let got2 = y2.to_f32().unwrap();
                assert_eq!(
                    got1[0], 0.03125,
                    "{ty:?} mode={mode} m=1 lost earlier block to zero-net later block"
                );
                assert_eq!(
                    got2[0].to_bits(),
                    got1[0].to_bits(),
                    "{ty:?} m=2 row 0 mismatch"
                );
                assert_eq!(
                    got2[1].to_bits(),
                    got1[0].to_bits(),
                    "{ty:?} m=2 row 1 mismatch"
                );
            }
        }
        // Q6_K: block 0 contributes +0.03125, block 1's two halves contribute +2^20 and -2^20.
        let k_q6 = 512usize;
        let bb6 = GgmlType::Q6K.block_bytes();
        let mut raw6 = vec![0u8; 2 * bb6];
        // Initialize all Q6_K codes to 32 (decoded weight 0): low nibble 0, high 2 bits = 2 (0xaa).
        for blk in raw6.chunks_exact_mut(bb6) {
            blk[128..192].fill(0xaa);
        }
        // Block 0: d = 0.03125, scale[0] = 1, q[0] = 33 (decoded +1) -> +0.03125.
        raw6[208..210].copy_from_slice(&f16::from_f32(0.03125).to_bits().to_le_bytes());
        raw6[192] = 1;
        raw6[0] = 1;
        // Block 1: d = 1024.0, scale[0] = 1, scale[1] = -1, q[0] = 33 (+1), q[16] = 33 (+1)
        // with x[256] = 1024.0, x[272] = 1024.0 -> (+2^20) + (-2^20) = 0.
        let b1 = &mut raw6[bb6..2 * bb6];
        b1[208..210].copy_from_slice(&f16::from_f32(1024.0).to_bits().to_le_bytes());
        b1[192] = 1;
        b1[193] = 0xff; // int8(-1)
        b1[0] = 1;
        b1[16] = 1;
        let w6 = QWeight::from_bytes(&ctx, &raw6, GgmlType::Q6K, k_q6, 1).unwrap();
        let mut x6 = vec![0.0f32; 2 * k_q6];
        for r in 0..2 {
            x6[r * k_q6] = 1.0;
            x6[r * k_q6 + 256] = 1024.0;
            x6[r * k_q6 + 272] = 1024.0;
        }
        let tx1 = tensor(&ctx, &x6[..k_q6]);
        let tx2 = tensor(&ctx, &x6);
        let y1 = zeros(&ctx, 1);
        let y2 = zeros(&ctx, 2);
        run(&ctx, |p| {
            gemv(&ctx, p, &w6, &tx1, &y1, 1).unwrap();
            gemv(&ctx, p, &w6, &tx2, &y2, 2).unwrap();
        });
        let got1 = y1.to_f32().unwrap();
        let got2 = y2.to_f32().unwrap();
        assert_eq!(
            got1[0], 0.03125,
            "Q6_K m=1 lost earlier block to cancelling halves"
        );
        assert_eq!(got2[0].to_bits(), got1[0].to_bits(), "Q6_K m=2 row 0 mismatch");
        assert_eq!(got2[1].to_bits(), got1[0].to_bits(), "Q6_K m=2 row 1 mismatch");
    }
}

/// `g16_gemv_q4_0_m1..4` (r4, 4 weight rows/thread) matches the CPU reference
/// across multiple K lengths (including non-multiple-of-128 tails and odd N)
/// and stays bit-exact between single-row (`m=1`) and multi-row (`m=2..4`)
/// verify dispatches.
#[test]
fn g16_q4_0_verify_matches_cpu_and_single_row_exact() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x9401_4040);
    for (k, n) in [(1024usize, 133usize), (2560, 129), (1056, 71)] {
        let raw = random_blocks(&mut rng, GgmlType::Q4_0, n * k);
        let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Q4_0, k, n).unwrap();
        let mut wf = vec![0.0f32; n * k];
        dequantize(GgmlType::Q4_0, &raw, &mut wf).unwrap();
        let x4 = f32s(&mut rng, 4 * k, -1.0, 1.0);
        let mut y1_rows = Vec::with_capacity(4 * n);
        for r in 0..4 {
            let xr = &x4[r * k..(r + 1) * k];
            let tx = tensor(&ctx, xr);
            let ty = zeros(&ctx, n);
            run(&ctx, |p| gemv(&ctx, p, &w, &tx, &ty, 1).unwrap());
            let got = ty.to_f32().unwrap();
            let want: Vec<f32> = (0..n)
                .map(|row| {
                    wf[row * k..(row + 1) * k]
                        .iter()
                        .zip(xr)
                        .map(|(&a, &b)| a * b)
                        .sum()
                })
                .collect();
            let tol = 3e-4 * (k as f32).sqrt();
            assert_close(&got, &want, tol, 1e-4);
            y1_rows.extend_from_slice(&got);
        }
        for m in 2..=4 {
            let tx = tensor(&ctx, &x4[..m * k]);
            let ty = zeros(&ctx, m * n);
            run(&ctx, |p| gemv(&ctx, p, &w, &tx, &ty, m).unwrap());
            let got = ty.to_f32().unwrap();
            for i in 0..m * n {
                assert_eq!(
                    got[i].to_bits(),
                    y1_rows[i].to_bits(),
                    "Q4_0 m={m} k={k} n={n} elem {i}: multi-row ({}) != m=1 ({})",
                    got[i],
                    y1_rows[i],
                );
            }
        }
    }
}

/// The dense bfloat-input GEMM at a short prompt's rows (`LILY_GLM53_ROWS`,
/// default 8,24,64): us a call, eight calls a pass (independent: they
/// overlap as a level's do).
#[test]
#[ignore = "timing only"]
fn gemm_small_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(74);
    let rows_list: Vec<usize> = std::env::var("LILY_GLM53_ROWS")
        .unwrap_or_else(|_| "8,24,64".into())
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    for (label, ty, cols, rows) in [
        ("kda_v Q8_0 8192x4096", GgmlType::Q8_0, 4096usize, 8192usize),
        ("kda_out Q8_0 4096x8192", GgmlType::Q8_0, 8192, 4096),
        ("kda_q Q4_K 8192x4096", GgmlType::Q4K, 4096, 8192),
        ("shexp Q8_0 2048x4096", GgmlType::Q8_0, 4096, 2048),
    ] {
        let ws: Vec<QWeight> = (0..4)
            .map(|_| {
                let raw = random_blocks(&mut rng, ty, rows * cols);
                QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap()
            })
            .collect();
        let bytes = ws[0].t.byte_len() as f64;
        for &m in &rows_list {
            let x = tensor(&ctx, &f32s(&mut rng, m * cols, -1.0, 1.0));
            let xb = Tensor::zeros(&ctx, &[m * cols], DType::BF16).unwrap();
            run(&ctx, |p| to_bf16(&ctx, p, &x, &xb, m * cols).unwrap());
            let ys: Vec<Tensor> = (0..8).map(|_| zeros(&ctx, m * rows)).collect();
            let mut best = f64::MAX;
            for _ in 0..4 {
                let pass = ctx.begin().unwrap();
                for (r, y) in ys.iter().enumerate() {
                    gemm_bx(&ctx, &pass, &ws[r % 4], &xb, y, m).unwrap();
                }
                let t = std::time::Instant::now();
                pass.commit_wait().unwrap();
                best = best.min(t.elapsed().as_secs_f64() / 8.0);
            }
            println!(
                "gemm small {label:24} m {m:3}: {:7.1} us {:4.0} GB/s",
                best * 1e6,
                bytes / best / 1e9
            );
        }
    }
}

/// DeepSeek V4's real q_b weights (Q8_0, 32768 x 1024; layers 2, 21, 41)
/// through the GEMV and the two-weight-rows GEMV, one and six rows, each
/// against an f64 reference with the Q8_0 block scales applied per block:
/// normalized inputs, and cancellation-heavy ones (large values of
/// alternating sign with small ones). Prints each kernel's error; the new
/// kernel's must not exceed the old one's by more than rounding noise.
#[test]
#[ignore = "needs LILY_DS4_GGUF"]
fn ds4_q_b_against_f64() {
    let path = std::env::var("LILY_DS4_GGUF").expect("LILY_DS4_GGUF");
    let g = crate::gguf::Gguf::open(std::path::Path::new(&path)).unwrap();
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(88);
    let (cols, rows, m) = (1024usize, 32768usize, 6usize);
    for layer in [2, 21, 41] {
        let t = g.require(&format!("blk.{layer}.attn_q_b.weight")).unwrap();
        assert_eq!((t.ty, t.row_len(), t.rows()), (GgmlType::Q8_0, cols, rows));
        let raw = g.read_bytes(t.offset, t.bytes as usize).unwrap();
        let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, cols, rows).unwrap();
        for (label, x) in [
            ("normalized", f32s(&mut rng, m * cols, -1.7, 1.7)),
            (
                "cancelling",
                (0..m * cols)
                    .map(|i| {
                        let sign = if i % 4 == 0 { 1.0 } else { -1.0 };
                        if i % 2 == 0 {
                            sign * rng.gen_range(20.0..30.0)
                        } else {
                            rng.gen_range(-0.01..0.01)
                        }
                    })
                    .collect(),
            ),
        ] {
            // f64 reference: per row, per 32-value block d * sum(q x).
            let mut want = vec![0f64; m * rows];
            for n in 0..rows {
                let row = &raw[n * t.row_bytes()..(n + 1) * t.row_bytes()];
                for b in 0..cols / 32 {
                    let blk = &row[b * 34..(b + 1) * 34];
                    let d =
                        f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f64();
                    for i in 0..m {
                        let xs = &x[i * cols + b * 32..i * cols + b * 32 + 32];
                        let s: f64 = blk[2..]
                            .iter()
                            .zip(xs)
                            .map(|(&q, &v)| f64::from(q as i8) * f64::from(v))
                            .sum();
                        want[i * rows + n] += d * s;
                    }
                }
            }
            let tx = tensor(&ctx, &x);
            for rows_in in [1usize, m] {
                let (old, new) =
                    (zeros(&ctx, rows_in * rows), zeros(&ctx, rows_in * rows));
                run(&ctx, |p| {
                    gemv_sets(&ctx, p, &[(&w, &old)], &tx, rows_in).unwrap();
                    gemv_sets_r2(&ctx, p, &[(&w, &new)], &tx, rows_in).unwrap();
                });
                let err = |y: &Tensor| {
                    let y = y.to_f32().unwrap();
                    let (mut d2, mut n2, mut mx) = (0f64, 0f64, 0f64);
                    for (a, b) in y.iter().zip(&want[..rows_in * rows]) {
                        let e = f64::from(*a) - b;
                        d2 += e * e;
                        n2 += b * b;
                        mx = mx.max(e.abs());
                    }
                    ((d2 / n2).sqrt(), mx)
                };
                let (eo, mo) = err(&old);
                let (en, mn) = err(&new);
                println!(
                    "q_b layer {layer:2} {label:10} rows {rows_in}: rel L2 old {eo:.3e} new {en:.3e}, max abs old {mo:.3e} new {mn:.3e}"
                );
                assert!(
                    en <= 1.5 * eo + 1e-9,
                    "layer {layer} {label} rows {rows_in}: {en} vs {eo}"
                );
            }
        }
    }
}

#[test]
fn cmat_bf16_sets_matches_cpu_and_row_invariant() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(4242);
    let k = 256usize;
    let ns = [12usize, 128, 1024, 2304];
    let mut raw_ws = Vec::new();
    let mut qws = Vec::new();
    let mut fws = Vec::new();
    for &n in &ns {
        let mut raw = Vec::with_capacity(n * k * 2);
        let mut fw = Vec::with_capacity(n * k);
        for _ in 0..n * k {
            let v: f32 = rng.gen_range(-1.5..1.5);
            let b = half::bf16::from_f32(v);
            raw.extend_from_slice(&b.to_bits().to_le_bytes());
            fw.push(b.to_f32());
        }
        qws.push(QWeight::from_bytes(&ctx, &raw, GgmlType::Bf16, k, n).unwrap());
        raw_ws.push(raw);
        fws.push(fw);
    }
    let max_m = 8usize;
    let x = f32s(&mut rng, max_m * k, -1.5, 1.5);
    let tx = tensor(&ctx, &x);
    let mut ys_multi_m1 = Vec::new();
    {
        let y0 = zeros(&ctx, ns[0]);
        let y1 = zeros(&ctx, ns[1]);
        let y2 = zeros(&ctx, ns[2]);
        let y3 = zeros(&ctx, ns[3]);
        let x0 = tensor(&ctx, &x[..k]);
        run(&ctx, |p| {
            gemv_cmat_bf16_sets(
                &ctx,
                p,
                &[(&qws[0], &y0), (&qws[1], &y1), (&qws[2], &y2), (&qws[3], &y3)],
                &x0,
                1,
            )
            .unwrap();
        });
        ys_multi_m1.push(y0.to_f32().unwrap());
        ys_multi_m1.push(y1.to_f32().unwrap());
        ys_multi_m1.push(y2.to_f32().unwrap());
        ys_multi_m1.push(y3.to_f32().unwrap());
    }
    // Single-set narrow (N=128) m=1 vs m=6 must also be bit-exact on row 0.
    {
        let y_m1 = zeros(&ctx, ns[1]);
        let y_m6 = zeros(&ctx, 6 * ns[1]);
        let x0 = tensor(&ctx, &x[..k]);
        run(&ctx, |p| {
            gemv_cmat_bf16_sets(&ctx, p, &[(&qws[1], &y_m1)], &x0, 1).unwrap()
        });
        run(&ctx, |p| {
            gemv_cmat_bf16_sets(&ctx, p, &[(&qws[1], &y_m6)], &tx, 6).unwrap()
        });
        assert_eq!(&y_m6.to_f32().unwrap()[..ns[1]], &y_m1.to_f32().unwrap()[..]);
    }
    for m in [1usize, 4, 6, 8] {
        let y0 = zeros(&ctx, m * ns[0]);
        let y1 = zeros(&ctx, m * ns[1]);
        let y2 = zeros(&ctx, m * ns[2]);
        let y3 = zeros(&ctx, m * ns[3]);
        run(&ctx, |p| {
            gemv_cmat_bf16_sets(
                &ctx,
                p,
                &[(&qws[0], &y0), (&qws[1], &y1), (&qws[2], &y2), (&qws[3], &y3)],
                &tx,
                m,
            )
            .unwrap();
        });
        let outs = [
            y0.to_f32().unwrap(),
            y1.to_f32().unwrap(),
            y2.to_f32().unwrap(),
            y3.to_f32().unwrap(),
        ];
        for (idx, (&n, out)) in ns.iter().zip(&outs).enumerate() {
            // Row 0 must be bit-for-bit identical between m=1 and m=4,6,8!
            assert_eq!(
                &out[..n],
                &ys_multi_m1[idx][..],
                "bit-exact row 0 mismatch set {idx} m={m}"
            );
            // And match CPU BF16 reference within BF16 rounding tolerance.
            for r in 0..m {
                for j in 0..n {
                    let mut acc = 0.0f64;
                    for c in 0..k {
                        let xb = half::bf16::from_f32(x[r * k + c]).to_f32();
                        acc += f64::from(xb) * f64::from(fws[idx][j * k + c]);
                    }
                    let got = out[r * n + j];
                    assert!(
                        (f64::from(got) - acc).abs() < 1e-2,
                        "set {idx} m={m} r={r} j={j}: got {got} want {acc}"
                    );
                }
            }
        }
    }
    // 8-set multi-X dispatch hitting `_n64_sk2` (total_rows >= 4096) across 3 distinct X inputs.
    {
        let x0 = f32s(&mut rng, 6 * k, -1.0, 1.0);
        let x1 = f32s(&mut rng, 6 * k, -1.0, 1.0);
        let x2 = f32s(&mut rng, 6 * k, -1.0, 1.0);
        let tx0 = tensor(&ctx, &x0);
        let tx1 = tensor(&ctx, &x1);
        let tx2 = tensor(&ctx, &x2);
        let ns8 = [1024usize, 512, 512, 1024, 512, 512, 72, 24]; // sum = 4192 -> _n64_sk2
        let xids: [u8; 8] = [0, 1, 2, 0, 1, 2, 0, 1];
        let mut ws8 = Vec::new();
        let mut fws8 = Vec::new();
        let mut ys8 = Vec::new();
        for &n in &ns8 {
            let mut raw = Vec::with_capacity(n * k * 2);
            let mut fw = Vec::with_capacity(n * k);
            for _ in 0..n * k {
                let b = half::bf16::from_f32(rng.gen_range(-1.0..1.0));
                raw.extend_from_slice(&b.to_bits().to_le_bytes());
                fw.push(b.to_f32());
            }
            ws8.push(QWeight::from_bytes(&ctx, &raw, GgmlType::Bf16, k, n).unwrap());
            fws8.push(fw);
            ys8.push(zeros(&ctx, 6 * n));
        }
        let sets8: Vec<(&QWeight, &Tensor, u8)> =
            (0..8).map(|i| (&ws8[i], &ys8[i], xids[i])).collect();
        run(&ctx, |p| {
            gemv_cmat_bf16_sets_x3(&ctx, p, [&tx0, &tx1, &tx2], &sets8, 6).unwrap()
        });
        let xs_cpu = [&x0, &x1, &x2];
        for i in 0..8 {
            let got = ys8[i].to_f32().unwrap();
            let xv = xs_cpu[usize::from(xids[i])];
            for r in [0usize, 5] {
                for j in [0usize, ns8[i] - 1] {
                    let mut acc = 0.0f64;
                    for c in 0..k {
                        let xb = half::bf16::from_f32(xv[r * k + c]).to_f32();
                        acc += f64::from(xb) * f64::from(fws8[i][j * k + c]);
                    }
                    assert!(
                        (f64::from(got[r * ns8[i] + j]) - acc).abs() < 1e-2,
                        "x3 set {i} r={r} j={j}: got {} want {acc}",
                        got[r * ns8[i] + j]
                    );
                }
            }
        }
        // Verify BF16-input `_bx` path (`bx_n32_sg4` for >= 4096 rows, `bx_n32_sk2` for 1024..4096)
        // matches F32-input path (different split-K reduction order => within f32 accumulation ULP).
        let to_bf16_t = |v: &[f32]| {
            let mut raw = Vec::with_capacity(v.len() * 2);
            for &x in v {
                raw.extend_from_slice(&half::bf16::from_f32(x).to_bits().to_le_bytes());
            }
            Tensor::from_bytes(&ctx, &raw, &[v.len()], DType::BF16).unwrap()
        };
        let bx0 = to_bf16_t(&x0);
        let bx1 = to_bf16_t(&x1);
        let bx2 = to_bf16_t(&x2);
        let ys8_bx: Vec<Tensor> = ns8.iter().map(|&n| zeros(&ctx, 6 * n)).collect();
        let sets8_bx: Vec<(&QWeight, &Tensor, u8)> =
            (0..8).map(|i| (&ws8[i], &ys8_bx[i], xids[i])).collect();
        run(&ctx, |p| {
            gemv_cmat_bf16_sets_x3(&ctx, p, [&bx0, &bx1, &bx2], &sets8_bx, 6).unwrap()
        });
        for i in 0..8 {
            let got = ys8_bx[i].to_f32().unwrap();
            let want = ys8[i].to_f32().unwrap();
            let max_diff = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "cmat_bf16_bx set {i} max_diff={max_diff}");
        }
        // Also exercise `bx_n32_sk2` (total_rows = 1536 in 1024..4096).
        let ys2_bx = [zeros(&ctx, 6 * ns8[0]), zeros(&ctx, 6 * ns8[1])];
        let sets2_bx = [(&ws8[0], &ys2_bx[0], xids[0]), (&ws8[1], &ys2_bx[1], xids[1])];
        run(&ctx, |p| {
            gemv_cmat_bf16_sets_x3(&ctx, p, [&bx0, &bx1, &bx2], &sets2_bx, 6).unwrap()
        });
        for i in 0..2 {
            let got = ys2_bx[i].to_f32().unwrap();
            let want = ys8[i].to_f32().unwrap();
            let max_diff = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "cmat_bf16_bx_n32_sk2 set {i} max_diff={max_diff}"
            );
        }
    }
}

#[test]
fn gemv_cmat_q4_0_matches_cpu() {
    let ctx = MetalContext::new().unwrap();
    if !ctx.matrix_units() || 256 > ctx.max_workgroup_invocations() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x5140_C0DE);
    let k = 2304usize;
    let ns = [512usize, 73usize];
    let mut ws = Vec::new();
    let mut fws = Vec::new();
    for &n in &ns {
        let raw = random_blocks(&mut rng, GgmlType::Q4_0, n * k);
        let mut f = vec![0.0f32; n * k];
        dequantize(GgmlType::Q4_0, &raw, &mut f).unwrap();
        ws.push(QWeight::from_bytes(&ctx, &raw, GgmlType::Q4_0, k, n).unwrap());
        fws.push(f);
    }
    for m in [1usize, 4, 6] {
        let x: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let tx = tensor(&ctx, &x);
        let ys: Vec<Tensor> = ns.iter().map(|&n| zeros(&ctx, m * n)).collect();
        let sets: Vec<(&QWeight, &Tensor)> =
            (0..ns.len()).map(|i| (&ws[i], &ys[i])).collect();
        run(&ctx, |p| gemv_cmat_q4_0_sets(&ctx, p, &sets, &tx, m).unwrap());
        for i in 0..ns.len() {
            let got = ys[i].to_f32().unwrap();
            for r in 0..m {
                for j in 0..ns[i] {
                    let mut acc = 0.0f64;
                    for c in 0..k {
                        acc += f64::from(x[r * k + c]) * f64::from(fws[i][j * k + c]);
                    }
                    let diff = (f64::from(got[r * ns[i] + j]) - acc).abs();
                    assert!(
                        diff < 5e-3,
                        "cmat_q4_0 m={m} set={i} r={r} j={j}: got={} want={acc}",
                        got[r * ns[i] + j]
                    );
                }
            }
        }
    }
}

#[test]
fn g16_q8_0_wide_verify_matches_single_row_exact() {
    let ctx = ctx();
    if !ctx.g16() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x6160_0008);
    // Includes K = 1056 (tasks = 33, not divisible by 8), odd N = 133, and
    // padded x/y strides to cover partial tail blocks and 64-bit addressing.
    for (k, n, x_stride, y_stride) in [
        (1024usize, 132usize, 1024usize, 132usize),
        (2048, 132, 2048, 132),
        (1056, 133, 1060, 140),
    ] {
        let raw = random_blocks(&mut rng, GgmlType::Q8_0, n * k);
        let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, k, n).unwrap();
        let cpu = mat(GgmlType::Q8_0, &raw, n, k);
        let l =
            GemvLayout { x_group: n, x_row_stride: x_stride, y_row_stride: y_stride };
        for m in 2usize..=8usize {
            let x = f32s(&mut rng, (m - 1) * x_stride + k, -1.0, 1.0);
            let tx = tensor(&ctx, &x);
            let y_wide = zeros(&ctx, (m - 1) * y_stride + n);
            run(&ctx, |p| gemv_with(&ctx, p, &w, &tx, &y_wide, m, l).unwrap());
            let got = y_wide.to_f32().unwrap();
            for r in 0..m {
                let row_x = &x[r * x_stride..r * x_stride + k];
                let xr = tensor(&ctx, row_x);
                let y1 = zeros(&ctx, n);
                let l1 = GemvLayout { x_group: n, x_row_stride: k, y_row_stride: n };
                run(&ctx, |p| gemv_with(&ctx, p, &w, &xr, &y1, 1, l1).unwrap());
                let want = y1.to_f32().unwrap();
                let slice = &got[r * y_stride..r * y_stride + n];
                for (j, (a, b)) in slice.iter().zip(&want).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "G16 Q8_0 k={k} n={n} m={m} row {r} col {j} must be bit-identical to m=1"
                    );
                }
                if m == 2 && k == 1056 {
                    let expected = cpu.mv(row_x);
                    assert_close(slice, &expected, 1e-4, 1e-4);
                }
            }
        }
    }
}

#[test]
fn sgemm_fp16_partial_overflow_falls_back_to_f32() {
    let ctx = ctx();
    if ctx.matrix_units() {
        return;
    }
    let (m, n, k) = (16usize, 32usize, 64usize);
    let w_f32 = vec![64.0f32; n * k];
    let w =
        QWeight::from_bytes(&ctx, bytemuck::cast_slice(&w_f32), GgmlType::F32, k, n)
            .unwrap();
    let x = tensor(&ctx, &vec![64.0f32; m * k]);
    let y = zeros(&ctx, m * n);
    run(&ctx, |p| gemm(&ctx, p, &w, &x, &y, m).unwrap());
    let got = y.to_f32().unwrap();
    let want = (k as f32) * 64.0 * 64.0;
    for (idx, &v) in got.iter().enumerate() {
        assert_eq!(
            v, want,
            "overflow fallback mismatch at {idx}: got {v}, want {want}"
        );
    }
}

/// One-hot activations read every decoded weight back: the tile's sums add
/// only zeros to it, so a row of Y is the weights as f16, bit for bit.
#[test]
fn sgemm_low_bit_weights_are_exact() {
    let ctx = ctx();
    if ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x1b17_0003);
    // Two blocks a row; a full and a partial tile of weight rows.
    let (k, n) = (512usize, 130usize);
    let mut one_hot = vec![0.0f32; k * k];
    for i in 0..k {
        one_hot[i * k + i] = 1.0;
    }
    let x = tensor(&ctx, &one_hot);
    for ty in [GgmlType::Iq3Xxs, GgmlType::Iq3S, GgmlType::Iq4Xs] {
        let raw = random_blocks(&mut rng, ty, n * k);
        let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).unwrap();
        let cpu = mat(ty, &raw, n, k);
        let y = zeros(&ctx, k * n);
        run(&ctx, |p| gemm(&ctx, p, &w, &x, &y, k).unwrap());
        for (i, &got) in y.to_f32().unwrap().iter().enumerate() {
            let (col, row) = (i / n, i % n);
            let want = half::f16::from_f32(cpu.w[row * k + col]).to_f32();
            assert_eq!(got, want, "{ty:?} weight row {row} col {col}");
        }
    }
}

#[test]
fn sgemm_m8_preserves_fp16_precision_and_recovers_fp32_overflow() {
    let ctx = ctx();
    if ctx.matrix_units() {
        return;
    }
    let bf16 = |f: f32| -> u16 { (f.to_bits() >> 16) as u16 };
    // Cover both small (32x64) and wide (64x128, >= 32 WGs) tiles.
    for (m, n, k) in [(1usize, 1usize, 64usize), (128, 2048, 64)] {
        // 1. FP16 mantissa preservation: [1, 1] . [1, -1.001953125] = -0.001953125.
        let mut w_bits = vec![0u16; n * k];
        for r in 0..n {
            w_bits[r * k] = bf16(1.0);
            w_bits[r * k + 1] = bf16(1.0);
        }
        let w = QWeight::from_bytes(
            &ctx,
            bytemuck::cast_slice(&w_bits),
            GgmlType::Bf16,
            k,
            n,
        )
        .unwrap();
        let mut x_vals = vec![0.0f32; m * k];
        for r in 0..m {
            x_vals[r * k] = 1.0;
            x_vals[r * k + 1] = -1.001_953_1;
        }
        let x = tensor(&ctx, &x_vals);
        let y = zeros(&ctx, m * n);
        run(&ctx, |p| gemm(&ctx, p, &w, &x, &y, m).unwrap());
        let got = y.to_f32().unwrap();
        assert_eq!(got[0], -0.001953125, "({m}x{n}x{k}) FP16 residual lost");
        assert_eq!(
            got[m * n - 1],
            -0.001953125,
            "({m}x{n}x{k}) tail FP16 residual lost"
        );

        // 2. FP32 overflow recovery across both >65520 ([65536, -65537]) and
        //    the RTE (65504, 65520) gap ([65510, -65511]): both must return -2.0.
        let mut w2_bits = vec![0u16; n * k];
        for r in 0..n {
            w2_bits[r * k] = bf16(2.0);
            w2_bits[r * k + 1] = bf16(2.0);
        }
        let w2 = QWeight::from_bytes(
            &ctx,
            bytemuck::cast_slice(&w2_bits),
            GgmlType::Bf16,
            k,
            n,
        )
        .unwrap();
        for (a, b) in [(65536.0f32, -65537.0f32), (65510.0, -65511.0)] {
            let mut x2_vals = vec![0.0f32; m * k];
            for r in 0..m {
                x2_vals[r * k] = a;
                x2_vals[r * k + 1] = b;
            }
            let x2 = tensor(&ctx, &x2_vals);
            let y2 = zeros(&ctx, m * n);
            run(&ctx, |p| gemm(&ctx, p, &w2, &x2, &y2, m).unwrap());
            let got2 = y2.to_f32().unwrap();
            assert_eq!(
                got2[0], -2.0,
                "({m}x{n}x{k}) FP32 overflow recovery ({a},{b}) failed"
            );
            assert_eq!(
                got2[m * n - 1],
                -2.0,
                "({m}x{n}x{k}) tail FP32 overflow recovery ({a},{b}) failed"
            );
        }
    }

    // 3. Finite-operand Q8_0 K-step accumulator overflow recovery:
    //    d = [1024, 1025, 1], q = [63, -63, 63], x = 2 at k=0,32,64 ->
    //    2 * (64512 - 64575 + 63) = 0.0 (not -2.0 from FP16 rounding of -64575).
    let mut q8_raw = vec![0u8; 4 * 34];
    q8_raw[0..2].copy_from_slice(&half::f16::from_f32(1024.0).to_bits().to_le_bytes());
    q8_raw[2] = 63i8 as u8;
    q8_raw[34..36]
        .copy_from_slice(&half::f16::from_f32(1025.0).to_bits().to_le_bytes());
    q8_raw[36] = (-63i8) as u8;
    q8_raw[68..70].copy_from_slice(&half::f16::from_f32(1.0).to_bits().to_le_bytes());
    q8_raw[70] = 63i8 as u8;
    let w_q8 = QWeight::from_bytes(&ctx, &q8_raw, GgmlType::Q8_0, 128, 1).unwrap();
    let mut x_q8 = vec![0.0f32; 128];
    x_q8[0] = 2.0;
    x_q8[32] = 2.0;
    x_q8[64] = 2.0;
    let tx_q8 = tensor(&ctx, &x_q8);
    let y_q8 = zeros(&ctx, 1);
    run(&ctx, |p| gemm(&ctx, p, &w_q8, &tx_q8, &y_q8, 1).unwrap());
    assert_eq!(
        y_q8.to_f32().unwrap()[0],
        0.0,
        "Q8_0 finite-operand K-step overflow recovery failed"
    );
}

#[test]
fn sgemm_m8_matches_cpu_for_all_types_wide_and_small() {
    let ctx = ctx();
    if ctx.matrix_units() || !ctx.matrix8_f16() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x5808_2026);
    let hf = |v: f32| half::f16::from_f32(v.clamp(-65504.0, 65504.0)).to_f32();
    let types = [
        GgmlType::Q8_0,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Iq4Nl,
        GgmlType::Mxfp4,
        GgmlType::Nvfp4,
        GgmlType::Bf16,
        GgmlType::F16,
    ];
    // Small tile (32x64): 1*1*1 = 1 < 32 WGs, partial M and N.
    // Wide tile (64x128): 9*2*2 = 36 >= 32 WGs, partial M, partial N, and batches > 1.
    for (m, n, k, batches) in [(37usize, 72usize, 256usize, 1usize), (67, 1029, 256, 2)]
    {
        let x = f32s(&mut rng, batches * m * k, -1.0, 1.0);
        let xh: Vec<f32> = x.iter().map(|&v| hf(v)).collect();
        let tx = tensor(&ctx, &x);
        let layout = GemmLayout {
            ldx: k,
            ldy: n,
            batches,
            x_batch: m * k,
            w_batch: n,
            y_batch: m * n,
        };
        for ty in types {
            let raw = random_blocks(&mut rng, ty, batches * n * k);
            let w = QWeight::from_bytes(&ctx, &raw, ty, k, batches * n).unwrap();
            let cpu = mat(ty, &raw, batches * n, k);
            let wh: Vec<f32> = cpu.w.iter().map(|&v| hf(v)).collect();
            let y = zeros(&ctx, batches * m * n);
            run(&ctx, |p| gemm_with(&ctx, p, &w, &tx, &y, m, n, layout).unwrap());
            let mut expected = Vec::with_capacity(batches * m * n);
            for b in 0..batches {
                let xb = &xh[b * m * k..(b + 1) * m * k];
                let wb = &wh[b * n * k..(b + 1) * n * k];
                for i in 0..m {
                    let xr = &xb[i * k..(i + 1) * k];
                    for r in 0..n {
                        let wr = &wb[r * k..(r + 1) * k];
                        expected
                            .push(wr.iter().zip(xr).map(|(&a, &b)| a * b).sum::<f32>());
                    }
                }
            }
            assert_close(&y.to_f32().unwrap(), &expected, 1e-3, 1e-3);
        }
    }
}

#[test]
fn gemv_bf16_sets_x3_and_narrow_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0xbf16_0003);
    // K = 2304 (72 * 32: non-power-of-two tasks, exercises chunks8 coalesced loop).
    let k = 2304usize;
    let specs: &[(usize, u8)] =
        &[(3072, 0), (512, 1), (512, 2), (129, 0), (24, 0), (65, 0), (64, 1), (17, 2)];
    let mut weights = Vec::with_capacity(specs.len());
    let mut cpus = Vec::with_capacity(specs.len());
    for &(n, _) in specs {
        let raw = random_blocks(&mut rng, GgmlType::Bf16, n * k);
        weights.push(QWeight::from_bytes(&ctx, &raw, GgmlType::Bf16, k, n).unwrap());
        cpus.push(mat(GgmlType::Bf16, &raw, n, k));
    }
    let mut first = vec![None; specs.len()];
    let x0 = f32s(&mut rng, 8 * k, -1.0, 1.0);
    let x1 = f32s(&mut rng, 8 * k, -1.0, 1.0);
    let x2 = f32s(&mut rng, 8 * k, -1.0, 1.0);
    for m in [1usize, 2, 3, 4, 7, 8] {
        let tx0 = tensor(&ctx, &x0[..m * k]);
        let tx1 = tensor(&ctx, &x1[..m * k]);
        let tx2 = tensor(&ctx, &x2[..m * k]);
        let ys: Vec<Tensor> = specs.iter().map(|&(n, _)| zeros(&ctx, m * n)).collect();
        let sets: Vec<(&QWeight, &Tensor, u8)> = specs
            .iter()
            .enumerate()
            .map(|(i, &(_, xi))| (&weights[i], &ys[i], xi))
            .collect();
        run(&ctx, |p| {
            gemv_bf16_sets_x3(&ctx, p, [&tx0, &tx1, &tx2], &sets, m).unwrap()
        });
        let xs_cpu = [&x0, &x1, &x2];
        for (i, &(n, xi)) in specs.iter().enumerate() {
            let x_ref = xs_cpu[usize::from(xi)];
            let expected: Vec<f32> =
                (0..m).flat_map(|r| cpus[i].mv(&x_ref[r * k..(r + 1) * k])).collect();
            assert_close(&ys[i].to_f32().unwrap(), &expected, 1e-4, 1e-4);
            assert_eq!(ys[i].numel(), m * n);
            let row = ys[i].view(0, &[n]).unwrap();
            assert!(
                first[i].get_or_insert_with(|| row.raw_bytes().to_vec()).as_slice()
                    == row.raw_bytes(),
                "BF16 projection {i} changed at width {m}"
            );
        }
        // Single-set narrow path (N <= 256) through both gemv() and gemv_bf16_sets_x3().
        let y_narrow_x3 = zeros(&ctx, m * specs[3].0);
        let y_narrow_gemv = zeros(&ctx, m * specs[3].0);
        run(&ctx, |p| {
            gemv_bf16_sets_x3(
                &ctx,
                p,
                [&tx0, &tx1, &tx2],
                &[(&weights[3], &y_narrow_x3, 1)],
                m,
            )
            .unwrap();
            gemv(&ctx, p, &weights[3], &tx1, &y_narrow_gemv, m).unwrap();
        });
        let expected_narrow: Vec<f32> =
            (0..m).flat_map(|r| cpus[3].mv(&x1[r * k..(r + 1) * k])).collect();
        assert_close(&y_narrow_x3.to_f32().unwrap(), &expected_narrow, 1e-4, 1e-4);
        assert_close(&y_narrow_gemv.to_f32().unwrap(), &expected_narrow, 1e-4, 1e-4);
    }
}

/// Every wide GEMV weight type maps `m = 1..=8` to its compiled kernel name
/// and rejects `m = 0` or `m = 9`, while narrower types stop at `m = 4`.
#[test]
fn wide_gemv_names_cover_quantized_types() {
    let wide = [
        (GgmlType::Q8_0, "q8_0"),
        (GgmlType::F16, "f16"),
        (GgmlType::Bf16, "bf16"),
        (GgmlType::F32, "f32"),
        (GgmlType::Q4K, "q4_k"),
        (GgmlType::Q5K, "q5_k"),
        (GgmlType::Q6K, "q6_k"),
        (GgmlType::Q2K, "q2_k"),
        (GgmlType::Iq2Xxs, "iq2_xxs"),
    ];
    for (ty, tag) in wide {
        assert_eq!(gemv_max_rows(ty), GEMV_MAX_ROWS_WIDE, "{ty:?}");
        assert!(gemv_name(ty, 0).is_err(), "{ty:?} m=0");
        for m in 1..=GEMV_MAX_ROWS_WIDE {
            assert_eq!(
                gemv_name(ty, m).unwrap(),
                format!("glm53_gemv_{tag}_m{m}"),
                "{ty:?} m={m}"
            );
        }
        assert!(gemv_name(ty, GEMV_MAX_ROWS_WIDE + 1).is_err(), "{ty:?} m=9");
    }
    for (ty, tag) in [
        (GgmlType::Q4_0, "q4_0"),
        (GgmlType::Iq4Nl, "iq4_nl"),
        (GgmlType::Iq2S, "iq2_s"),
        (GgmlType::Mxfp4, "mxfp4"),
        (GgmlType::Nvfp4, "nvfp4"),
        (GgmlType::Q2_0, "q2_0"),
        (GgmlType::Iq2Xs, "iq2_xs"),
        (GgmlType::Iq3Xxs, "iq3_xxs"),
        (GgmlType::Iq3S, "iq3_s"),
        (GgmlType::Iq1S, "iq1_s"),
        (GgmlType::Iq4Xs, "iq4_xs"),
        (GgmlType::Iq1M, "iq1_m"),
    ] {
        let planned =
            if ty == GgmlType::Iq4Xs { GEMV_MAX_ROWS_WIDE } else { GEMV_MAX_ROWS };
        assert_eq!(gemv_max_rows(ty), planned, "{ty:?}");
        assert_eq!(generic_gemv_max_rows(ty), GEMV_MAX_ROWS);
        for m in 1..=GEMV_MAX_ROWS {
            assert_eq!(gemv_name(ty, m).unwrap(), format!("glm53_gemv_{tag}_m{m}"));
        }
        for m in [0, GEMV_MAX_ROWS + 1, usize::MAX] {
            assert!(gemv_name(ty, m).is_err(), "{ty:?} m={m}");
        }
    }
    for ty in [GgmlType::I32, GgmlType::Q5_0, GgmlType::Q5_1] {
        for m in [0, 1, GEMV_MAX_ROWS, GEMV_MAX_ROWS_WIDE, usize::MAX] {
            assert!(gemv_name(ty, m).is_err(), "{ty:?} m={m}");
        }
    }
}

/// Wide quantized GEMVs (`m = 5..=8`) match single-row `m = 1` bit-for-bit
/// across `Q4_K`, `Q5_K`, `Q6_K`, `Q2_K`, and `IQ2_XXS`.
#[test]
fn wide_gemv_quantized_rows_match_one_row() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(84);
    let (cols, rows) = (1024usize, 72usize);
    let x = f32s(&mut rng, GEMV_MAX_ROWS_WIDE * cols, -1.0, 1.0);
    let tx = tensor(&ctx, &x);
    for ty in [
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Q2K,
        GgmlType::Iq2Xxs,
        GgmlType::Q8_0,
    ] {
        let raw = random_blocks(&mut rng, ty, rows * cols);
        let w = QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap();
        let mut single = Vec::with_capacity(GEMV_MAX_ROWS_WIDE);
        for i in 0..GEMV_MAX_ROWS_WIDE {
            let xi = tx.view(i * cols, &[cols]).unwrap();
            let yi = zeros(&ctx, rows);
            run(&ctx, |p| gemv(&ctx, p, &w, &xi, &yi, 1).unwrap());
            single.push(yi.to_f32().unwrap());
        }
        for m in (GEMV_MAX_ROWS + 1)..=GEMV_MAX_ROWS_WIDE {
            let ym = zeros(&ctx, m * rows);
            run(&ctx, |p| gemv(&ctx, p, &w, &tx, &ym, m).unwrap());
            let got = ym.to_f32().unwrap();
            for i in 0..m {
                crate::cpu_ref::assert_same_bits::<4>(
                    bytemuck::cast_slice(&got[i * rows..(i + 1) * rows]),
                    bytemuck::cast_slice(&single[i]),
                    format_args!("{ty:?} m={m} row={i}"),
                );
            }
        }
    }
}

/// A Glimmer GGUF mixes low-bit types inside one projection group. Up to 16
/// rows each result must match its one-row GEMV bit for bit, or a verify pass
/// could pick other tokens than plain decode. Row 17 moves the run to the GEMMs.
#[cfg(target_os = "linux")]
#[test]
fn low_bit_projection_rows_match_one_row_and_cpu() -> Result<()> {
    use crate::kernels::projection::ProjectionRows;
    use GgmlType::{Iq1M, Iq2S, Iq2Xs, Iq2Xxs, Iq3S, Iq3Xxs, Iq4Xs, Q5K};

    let ctx = ctx();
    let cols = 2048;
    let mut rng = StdRng::seed_from_u64(0x1935);
    let mut weights = Vec::new();
    for (i, ty) in
        [Iq1M, Iq3S, Iq4Xs, Q5K, Iq2Xxs, Iq2Xs, Iq2S, Iq3Xxs].into_iter().enumerate()
    {
        let rows = 8 * (i + 1);
        let raw = random_blocks(&mut rng, ty, rows * cols);
        let w = QWeight::from_bytes(&ctx, &raw, ty, cols, rows)?;
        weights.push((w, mat(ty, &raw, rows, cols)));
    }
    let x = f32s(&mut rng, 17 * cols, -1.0, 1.0);
    let tx = tensor(&ctx, &x);
    let xb = Tensor::zeros(&ctx, &[17 * cols], DType::BF16)?;
    let project = |first: usize, m: usize| -> Result<Vec<Vec<f32>>> {
        let ys: Vec<_> = weights.iter().map(|(w, _)| zeros(&ctx, m * w.rows)).collect();
        let sets: Vec<_> = weights.iter().map(|(w, _)| w).zip(&ys).collect();
        let xv = tx.view(first * cols, &[m * cols])?;
        let pass = ctx.begin()?;
        ProjectionRows { len: m, gemv_limit: 16 }.project_with_scratch(
            &ctx,
            &pass,
            &xb,
            &xv,
            &sets,
            GemvMode::Standard,
        )?;
        pass.commit_wait()?;
        ys.iter().map(Tensor::to_f32).collect()
    };
    let single = (0..16).map(|i| project(i, 1)).collect::<Result<Vec<_>>>()?;
    // Collect the differences, so that one type does not hide the others.
    let mut differing = Vec::new();
    for m in [1, 2, 3, 4, 5, 8, 9, 16, 17] {
        let got = project(0, m)?;
        for (s, (w, cpu)) in weights.iter().enumerate() {
            if m > 16 {
                let y = zeros(&ctx, m * w.rows);
                run(&ctx, |p| gemm(&ctx, p, w, &tx, &y, m).unwrap());
                assert_eq!(bytemuck::cast_slice::<_, u8>(&got[s]), y.raw_bytes());
                continue;
            }
            let want: Vec<f32> =
                x[..m * cols].chunks_exact(cols).flat_map(|row| cpu.mv(row)).collect();
            assert_close(&got[s], &want, 1e-3, 1e-4);
            for (i, row) in got[s].chunks_exact(w.rows).enumerate() {
                let differ = row
                    .iter()
                    .zip(&single[i][s])
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                if differ > 0 {
                    differing.push(format!(
                        "{:?} m={m} row={i}: {differ} of {} differ",
                        w.ty, w.rows
                    ));
                }
            }
        }
    }
    assert!(differing.is_empty(), "{}", differing.join("\n"));
    Ok(())
}

/// Calibrate only existing, eligible kernels. Each pair uses the same input
/// and weights. Reject the shape if any output bit differs on any pair.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "offline tuning, requires LILY_TUNE_OUT"]
fn gemv_autotune() -> anyhow::Result<()> {
    use crate::kernels::tuning::{Profile, Sample};
    let path = std::env::var("LILY_TUNE_OUT")?;
    anyhow::ensure!(
        std::env::var_os("LILY_VK_SHADER_DIR").is_none(),
        "calibration requires the built-in Vulkan shaders"
    );
    let mut ctx = MetalContext::new_with_profile(false)?;
    anyhow::ensure!(!ctx.g16(), "G16 uses its own projection kernels");
    let mut rng = StdRng::seed_from_u64(197);
    let mut profile =
        Profile { fingerprint: ctx.gemv_fingerprint(), samples: Vec::new() };
    let ty = GgmlType::Q5K;
    for (rows, cols) in [(2816, 4096), (4096, 4096), (32768, 1024), (262144, 2816)] {
        let raw = random_blocks(&mut rng, ty, rows * cols);
        let w = QWeight::from_bytes(&ctx, &raw, ty, cols, rows)?;
        drop(raw);
        if let Some(sample) =
            Sample::measure(&mut ctx, &w, || f32s(&mut rng, cols, -1.0, 1.0))?
        {
            profile.samples.push(sample);
        }
    }
    anyhow::ensure!(!profile.samples.is_empty(), "no bitwise-compatible candidates");
    std::fs::write(path, serde_json::to_vec_pretty(&profile)?)?;
    Ok(())
}

/// Exact-F32 4-row-per-thread Q4_K GEMV (`g16_gemv_q4_k_r4_m1..m8`): matches
/// the CPU reference across `m = 1..=8` (using narrow `rows < 512` so it
/// exercises `g16_gemv_q4_k_r4` even when `LILY_CMAT_Q4K=1`, including
/// non-multiple-of-16 rows, multi-set dispatches, grouped `x_group = 4`, and
/// strided inputs) and produces bit-for-bit identical rows for every
/// `m = 1..=8`.
#[test]
fn gemv_q4_k_r4_matches_cpu_and_is_row_invariant_m1_to_m8() {
    check_wide_gemv(GgmlType::Q4K, 512, 20261219);
}

fn bf16_mat(ty: GgmlType, raw: &[u8], rows: usize, cols: usize) -> r::Mat {
    let mut m = mat(ty, raw, rows, cols);
    for v in &mut m.w {
        *v = half::bf16::from_f32(*v).to_f32();
    }
    m
}

fn check_cmat_quant_gemv(ty: GgmlType, min_rows: usize, seed: u64) {
    let ctx = ctx();
    let enabled = match ty {
        GgmlType::Q4K => cmat_q4_k_dispatch_enabled(),
        GgmlType::Q8_0 => cmat_q8_0_dispatch_enabled(),
        _ => unreachable!(),
    };
    if !(cfg!(target_os = "linux")
        && ctx.matrix_units()
        && ctx.max_workgroup_invocations() >= 128
        && enabled)
    {
        return;
    }
    const UNWRITTEN: f32 = 1234.5;
    const TAIL: usize = 32;
    let out = |n: usize| tensor(&ctx, &vec![UNWRITTEN; n + TAIL]);
    let mut rng = StdRng::seed_from_u64(seed);
    let rows_list = [min_rows, 1037usize, 16397usize];

    // Cover both Q4_K pair loop (K = 256) and superblock loop (K = 1024),
    // and both K = 256 and K = 1024 for Q8_0.
    for cols in [256usize, 1024usize] {
        let mut qws = Vec::with_capacity(rows_list.len());
        let mut cpus = Vec::with_capacity(rows_list.len());
        for &rows in &rows_list {
            let raw = random_blocks(&mut rng, ty, rows * cols);
            let w = QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap();
            assert_eq!(GemvMode::Standard.max_rows_for(&ctx, &w), GEMV_MAX_ROWS_VERIFY);
            cpus.push(bf16_mat(ty, &raw, rows, cols));
            qws.push(w);
        }
        let x_all = f32s(&mut rng, GEMV_MAX_ROWS_VERIFY * cols, -1.0, 1.0);
        let x_bf16: Vec<f32> =
            x_all.iter().map(|&v| half::bf16::from_f32(v).to_f32()).collect();

        let call_cmat = |p: &ComputePass<'_>,
                         sets: &[(&QWeight, &Tensor)],
                         tx: &Tensor,
                         m: usize| {
            match ty {
                GgmlType::Q4K => gemv_cmat_q4_k_sets(&ctx, p, sets, tx, m).unwrap(),
                GgmlType::Q8_0 => gemv_cmat_q8_0_sets(&ctx, p, sets, tx, m).unwrap(),
                _ => unreachable!(),
            }
        };

        // Direct `gemv_cmat_*_sets`: parity and strict bit-exact row invariance across m = 1..=16.
        for (w, cpu) in qws.iter().zip(&cpus) {
            let mut m1_rows: Vec<Vec<u32>> = Vec::with_capacity(GEMV_MAX_ROWS_VERIFY);
            for i in 0..GEMV_MAX_ROWS_VERIFY {
                let tx = tensor(&ctx, &x_all[i * cols..(i + 1) * cols]);
                let y = out(w.rows);
                run(&ctx, |p| call_cmat(p, &[(w, &y)], &tx, 1));
                let got = y.to_f32().unwrap();
                let mut want = cpu.mv(&x_bf16[i * cols..(i + 1) * cols]);
                want.resize(w.rows + TAIL, UNWRITTEN);
                assert_close(&got, &want, 1e-3, 1e-3);
                m1_rows.push(got[..w.rows].iter().map(|v| v.to_bits()).collect());
            }
            for m in 2..=GEMV_MAX_ROWS_VERIFY {
                let tx = tensor(&ctx, &x_all[..m * cols]);
                let y = out(m * w.rows);
                run(&ctx, |p| call_cmat(p, &[(w, &y)], &tx, m));
                let got = y.to_f32().unwrap();
                let mut want: Vec<f32> = (0..m)
                    .flat_map(|i| cpu.mv(&x_bf16[i * cols..(i + 1) * cols]))
                    .collect();
                want.resize(m * w.rows + TAIL, UNWRITTEN);
                assert_close(&got, &want, 1e-3, 1e-3);
                for i in 0..m {
                    let row_bits: Vec<u32> = got[i * w.rows..(i + 1) * w.rows]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect();
                    assert_eq!(
                        row_bits, m1_rows[i],
                        "{ty:?} cmat K={cols} N={} row {i} at m={m} differs from m=1",
                        w.rows
                    );
                }
            }
            // Verify `gemv()` routes m = 9..=16 through legacy BF16 cmat when
            // neither F32 Q8_0 nor raw-integer Q4_K cmat supersedes it.
            let superseded = (ty == GgmlType::Q8_0 && cmat_q8_0_f32_enabled())
                || cmat_kquant_raw_min_m(ty, GemvMode::Standard).is_some();
            if !superseded {
                for m in [9usize, 12, 16] {
                    let tx = tensor(&ctx, &x_all[..m * cols]);
                    let y = out(m * w.rows);
                    run(&ctx, |p| gemv(&ctx, p, w, &tx, &y, m).unwrap());
                    let got = y.to_f32().unwrap();
                    for i in 0..m {
                        let row_bits: Vec<u32> = got[i * w.rows..(i + 1) * w.rows]
                            .iter()
                            .map(|v| v.to_bits())
                            .collect();
                        assert_eq!(
                            row_bits, m1_rows[i],
                            "{ty:?} gemv() K={cols} N={} row {i} at m={m} differs from cmat",
                            w.rows
                        );
                    }
                }
            }
        }

        // Multi-width dispatch (1024 + 16384): grouped vs separate bit-exactness
        // via direct `gemv_cmat_*_sets` across `m = 1, 4, 12, 16` and `gemv_sets`
        // at `m = 9, 12, 16`.
        let tier_rows = [1024usize, 16384usize];
        let mut tier_ws = Vec::with_capacity(2);
        let mut tier_cpus = Vec::with_capacity(2);
        for &rows in &tier_rows {
            let raw = random_blocks(&mut rng, ty, rows * cols);
            tier_ws.push(QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap());
            tier_cpus.push(bf16_mat(ty, &raw, rows, cols));
        }
        for m in [1usize, 4, 9, 12, 16] {
            let tx = tensor(&ctx, &x_all[..m * cols]);
            let ys_grp: Vec<Tensor> = tier_ws.iter().map(|w| out(m * w.rows)).collect();
            let ys_sep: Vec<Tensor> = tier_ws.iter().map(|w| out(m * w.rows)).collect();
            let sets: Vec<(&QWeight, &Tensor)> = tier_ws.iter().zip(&ys_grp).collect();
            let use_auto_cmat = m > GEMV_MAX_ROWS_WIDE
                && !(ty == GgmlType::Q8_0 && cmat_q8_0_f32_enabled())
                && cmat_kquant_raw_min_m(ty, GemvMode::Standard).is_none();
            run(&ctx, |p| {
                if use_auto_cmat {
                    gemv_sets(&ctx, p, &sets, &tx, m).unwrap();
                    for (w, y) in tier_ws.iter().zip(&ys_sep) {
                        gemv(&ctx, p, w, &tx, y, m).unwrap();
                    }
                } else {
                    call_cmat(p, &sets, &tx, m);
                    for (w, y) in tier_ws.iter().zip(&ys_sep) {
                        call_cmat(p, &[(w, y)], &tx, m);
                    }
                }
            });
            for (s, ((w, cpu), (yg, ys))) in tier_ws
                .iter()
                .zip(&tier_cpus)
                .zip(ys_grp.iter().zip(&ys_sep))
                .enumerate()
            {
                let got_g = yg.to_f32().unwrap();
                let got_s = ys.to_f32().unwrap();
                let mut want: Vec<f32> = (0..m)
                    .flat_map(|i| cpu.mv(&x_bf16[i * cols..(i + 1) * cols]))
                    .collect();
                want.resize(m * w.rows + TAIL, UNWRITTEN);
                assert_close(&got_g, &want, 1e-3, 1e-3);
                let g_bits: Vec<u32> = got_g.iter().map(|v| v.to_bits()).collect();
                let s_bits: Vec<u32> = got_s.iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    g_bits, s_bits,
                    "{ty:?} cmat K={cols} mixed-width set {s} m={m} grouped != separate"
                );
            }
        }

        // Same-tier 4-set dispatch: exercises multi-set WG resolution across all 4 slots.
        let quad_rows = [min_rows, min_rows + 16, min_rows + 32, min_rows + 48];
        let quad_ws: Vec<QWeight> = quad_rows
            .iter()
            .map(|&rows| {
                let raw = random_blocks(&mut rng, ty, rows * cols);
                QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap()
            })
            .collect();
        for m in [1usize, 4, 16] {
            let tx = tensor(&ctx, &x_all[..m * cols]);
            let ys_grp: Vec<Tensor> = quad_ws.iter().map(|w| out(m * w.rows)).collect();
            let ys_sep: Vec<Tensor> = quad_ws.iter().map(|w| out(m * w.rows)).collect();
            let sets: Vec<(&QWeight, &Tensor)> = quad_ws.iter().zip(&ys_grp).collect();
            run(&ctx, |p| {
                gemv_sets(&ctx, p, &sets, &tx, m).unwrap();
                for (w, y) in quad_ws.iter().zip(&ys_sep) {
                    gemv(&ctx, p, w, &tx, y, m).unwrap();
                }
            });
            for (s, (yg, ys)) in ys_grp.iter().zip(&ys_sep).enumerate() {
                let g_bits: Vec<u32> =
                    yg.to_f32().unwrap().iter().map(|v| v.to_bits()).collect();
                let s_bits: Vec<u32> =
                    ys.to_f32().unwrap().iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    g_bits, s_bits,
                    "{ty:?} cmat K={cols} quad-set {s} m={m} grouped != separate"
                );
            }
        }

        // Crossing eligibility threshold (narrow F32 fallback + wide CMAT grouped):
        // partitioning at m = 9..=16 must match separate calls cleanly.
        let cross_rows = [min_rows / 2, min_rows];
        let cross_ws: Vec<QWeight> = cross_rows
            .iter()
            .map(|&rows| {
                let raw = random_blocks(&mut rng, ty, rows * cols);
                QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap()
            })
            .collect();
        for m in [1usize, 4, 9, 12] {
            let tx = tensor(&ctx, &x_all[..m * cols]);
            let ys_grp: Vec<Tensor> =
                cross_ws.iter().map(|w| out(m * w.rows)).collect();
            let ys_sep: Vec<Tensor> =
                cross_ws.iter().map(|w| out(m * w.rows)).collect();
            let sets: Vec<(&QWeight, &Tensor)> = cross_ws.iter().zip(&ys_grp).collect();
            run(&ctx, |p| {
                crate::kernels::projection::gemv_sets_chunked(&ctx, p, &sets, &tx, m)
                    .unwrap();
                for (w, y) in cross_ws.iter().zip(&ys_sep) {
                    crate::kernels::projection::gemv_sets_chunked(
                        &ctx,
                        p,
                        &[(w, y)],
                        &tx,
                        m,
                    )
                    .unwrap();
                }
            });
            for (s, (yg, ys)) in ys_grp.iter().zip(&ys_sep).enumerate() {
                let g_bits: Vec<u32> =
                    yg.to_f32().unwrap().iter().map(|v| v.to_bits()).collect();
                let s_bits: Vec<u32> =
                    ys.to_f32().unwrap().iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    g_bits, s_bits,
                    "{ty:?} cmat K={cols} cross-threshold set {s} m={m} grouped != separate"
                );
            }
        }

        // Strided X (cols + 4) and non-zero y_row_stride across `n16_sk4`
        // (both aligned F32x4 store and unaligned scalar store) at `m = 9, 12, 16`.
        if !(ty == GgmlType::Q8_0 && cmat_q8_0_f32_enabled())
            && cmat_kquant_raw_min_m(ty, GemvMode::Standard).is_none()
        {
            for ((w, cpu), pad) in
                [(&qws[0], &cpus[0]), (&qws[1], &cpus[1]), (&qws[2], &cpus[2])]
                    .into_iter()
                    .zip([4usize, 7, 7])
            {
                let x_stride = cols + 4;
                let y_stride = w.rows + pad;
                let l = GemvLayout {
                    x_group: w.rows,
                    x_row_stride: x_stride,
                    y_row_stride: y_stride,
                };
                let x_str = f32s(&mut rng, 15 * x_stride + cols, -1.0, 1.0);
                let x_str_bf16: Vec<f32> =
                    x_str.iter().map(|&v| half::bf16::from_f32(v).to_f32()).collect();
                for m in [9usize, 12, 16] {
                    let tx = tensor(&ctx, &x_str[..(m - 1) * x_stride + cols]);
                    let y = out((m - 1) * y_stride + w.rows);
                    run(&ctx, |p| gemv_with(&ctx, p, w, &tx, &y, m, l).unwrap());
                    let mut want = vec![UNWRITTEN; (m - 1) * y_stride + w.rows + TAIL];
                    for i in 0..m {
                        let yi = cpu.mv(&x_str_bf16[i * x_stride..i * x_stride + cols]);
                        want[i * y_stride..i * y_stride + w.rows].copy_from_slice(&yi);
                    }
                    assert_close(&y.to_f32().unwrap(), &want, 1e-3, 1e-3);
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn tiled_q4_k_kv_matches_cpu_and_grouped_bits() {
    use crate::kernels::projection::ProjectionRows;
    use crate::lora::{LoraAttachment, LoraPair, LoraScratch, apply_lora_qweight_sets};

    let ctx = ctx();
    if !ctx.matrix_units()
        || ctx.max_workgroup_invocations() < 256
        || !cmat_q4_k_dispatch_enabled()
        || !g16_wide_enabled()
    {
        return;
    }
    // Real Glimmer geometry, including all 26 superblocks per dot. Keep
    // the four random matrices distinct to detect swapped bindings.
    let cols = crate::glimmer::H;
    let m = 16;
    let mut rng = StdRng::seed_from_u64(2026122701);
    let mut weight = |ty: GgmlType, rows: usize| {
        let raw = random_blocks(&mut rng, ty, rows * cols);
        QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap()
    };
    let q = weight(GgmlType::Q4K, 4096);
    let k = weight(GgmlType::Q4K, 256);
    let v = weight(GgmlType::Q4K, 256);
    let gate = weight(GgmlType::Q4K, 4096);
    let narrow = weight(GgmlType::Q4K, 255);
    let wide = weight(GgmlType::Q4K, 257);
    let mixed = weight(GgmlType::Q6K, 256);
    let input = f32s(&mut rng, m * cols, -0.125, 0.125);
    let x = tensor(&ctx, &input);
    let weights = [&q, &k, &v, &gate];
    const TAIL: f32 = 1234.5;
    let out = || weights.map(|w| tensor(&ctx, &vec![TAIL; m * w.rows + 16]));
    let a = out();
    let b = out();
    let baseline = std::array::from_fn::<_, 4, _>(|i| (weights[i], &a[i]));
    let tiled = std::array::from_fn::<_, 4, _>(|i| (weights[i], &b[i]));
    let xb = Tensor::zeros(&ctx, &[16 * cols], DType::BF16).unwrap();
    run(&ctx, |p| {
        let declines = |sets: &[(&QWeight, &Tensor)], rows| {
            assert!(!try_tiled_q4_k_kv(&ctx, p, sets, &x, rows, Some(&xb)).unwrap());
        };
        for rows in [8, 10, 12, 14, 15, 17] {
            declines(&tiled, rows);
        }
        declines(&tiled[..3], m);
        let mut no_gate = tiled;
        no_gate[3].0 = &k;
        declines(&no_gate, m);
        for i in [1, 2] {
            for w in [&narrow, &wide, &mixed] {
                let mut wrong = tiled;
                wrong[i].0 = w;
                declines(&wrong, m);
            }
        }
        // Validate the entire group before recording even the wide dispatch.
        let short = b[2].view(0, &[m * v.rows - 1]).unwrap();
        let mut truncated = tiled;
        truncated[2].1 = &short;
        assert!(try_tiled_q4_k_kv(&ctx, p, &truncated, &x, m, Some(&xb)).is_err());
    });
    assert!(b.iter().all(|y| y.to_f32().unwrap().iter().all(|&v| v == TAIL)));
    let policy = ProjectionRows { len: m, gemv_limit: m };
    let p = ctx.begin_concurrent().unwrap();
    policy.project(&ctx, &p, &baseline, &x, None, GemvMode::WideVerify).unwrap();
    assert!(try_tiled_q4_k_kv(&ctx, &p, &tiled, &x, m, None).unwrap());
    p.commit_wait().unwrap();
    let check_bits = || {
        for (i, (before, after)) in a.iter().zip(&b).enumerate() {
            assert_eq!(
                before
                    .raw_bytes()
                    .iter()
                    .zip(after.raw_bytes())
                    .position(|(x, y)| x != y),
                None,
                "first differing byte in projection {i}"
            );
        }
    };
    check_bits();
    for (w, y) in [tiled[1], tiled[2]] {
        let cpu = mat(w.ty, w.t.raw_bytes(), w.rows, cols);
        let mut want: Vec<_> =
            input.chunks_exact(cols).flat_map(|row| cpu.mv(row)).collect();
        want.resize(m * w.rows + 16, TAIL);
        assert_close(&y.to_f32().unwrap(), &want, 2e-4, 5e-5);
    }

    // A short pack buffer must leave the two direct loads intact. Reuse
    // the same outputs with fresh sentinels so a skipped write cannot pass.
    let short = xb.view(0, &[16 * cols - 1]).unwrap();
    for pack in [&short, &xb] {
        for y in &b {
            y.write_bytes(bytemuck::cast_slice(&vec![TAIL; y.numel()])).unwrap();
        }
        let p = ctx.begin_concurrent().unwrap();
        assert!(try_tiled_q4_k_kv(&ctx, &p, &tiled, &x, m, Some(pack)).unwrap());
        p.commit_wait().unwrap();
        check_bits();
        assert_eq!(xb.raw_bytes().iter().any(|&v| v != 0), pack.numel() == 16 * cols);
    }

    // Add the first F32 input column once on both sides of the split.
    // The adapter uses the same shared scratch pool as a loaded model.
    let scratch = LoraScratch::new(&ctx, 1).unwrap();
    let mut first = vec![0.0; cols];
    first[0] = 1.0;
    let adapter = |w: &QWeight| {
        let a = Tensor::from_f32_as_bf16(&ctx, &first, &[1, cols]).unwrap();
        let b =
            Tensor::from_f32_as_bf16(&ctx, &vec![1.0; w.rows], &[w.rows, 1]).unwrap();
        let pair = LoraPair::new(a, b, 1.0, scratch.clone()).unwrap();
        let mut adapted = w.clone();
        adapted.lora = Some(LoraAttachment::single(pair));
        adapted
    };
    let qa = adapter(&q);
    let ka = adapter(&k);
    let expected = [b[0].to_f32().unwrap(), b[1].to_f32().unwrap()];
    let weights = [&qa, &ka, &v, &gate];
    let baseline = std::array::from_fn::<_, 4, _>(|i| (weights[i], &a[i]));
    let tiled = std::array::from_fn::<_, 4, _>(|i| (weights[i], &b[i]));
    let p = ctx.begin_concurrent().unwrap();
    policy.project(&ctx, &p, &baseline, &x, None, GemvMode::WideVerify).unwrap();
    assert!(try_tiled_q4_k_kv(&ctx, &p, &tiled, &x, m, Some(&xb)).unwrap());
    apply_lora_qweight_sets(&ctx, &p, &tiled, &x, m).unwrap();
    p.commit_wait().unwrap();
    check_bits();
    for ((w, y), base) in tiled[..2].iter().zip(expected) {
        for (idx, &actual) in y.to_f32().unwrap()[..m * w.rows].iter().enumerate() {
            let want = base[idx] + input[idx / w.rows * cols];
            assert_eq!(actual.to_bits(), want.to_bits());
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn glimmer_linear_verify_matches_cpu_and_direct_bits() {
    use crate::kernels::projection::ProjectionRows;

    let ctx = ctx();
    if !ctx.matrix_units()
        || ctx.max_workgroup_invocations() < 128
        || !cmat_q4_k_dispatch_enabled()
    {
        return;
    }
    let mut rng = StdRng::seed_from_u64(2026122703);
    let ty = GgmlType::Q4K;
    let cols = 512;
    let n = 512;
    let raw = random_blocks(&mut rng, ty, n * cols);
    let w = QWeight::from_bytes(&ctx, &raw, ty, cols, n).unwrap();
    let cpu = bf16_mat(ty, &raw, n, cols);
    let input = f32s(&mut rng, 17 * cols, -0.125, 0.125);
    let x = tensor(&ctx, &input);
    let xb = Tensor::zeros(&ctx, &[16 * cols], DType::BF16).unwrap();
    let sentinel = vec![1234.5; 17 * n];
    let y = tensor(&ctx, &sentinel);
    let sets = [(&w, &y)];
    let mode = GemvMode::WideVerify;
    run(&ctx, |p| {
        for (m, mode) in [(8, mode), (17, mode), (16, GemvMode::Standard)] {
            assert!(!try_glimmer_verify(&ctx, p, &sets, &x, &xb, m, mode).unwrap());
        }
    });
    assert_eq!(y.to_f32().unwrap(), sentinel);
    assert!(xb.raw_bytes().iter().all(|&b| b == 0));

    for m in [9, 15, 16] {
        let direct = tensor(&ctx, &sentinel);
        y.write_bytes(bytemuck::cast_slice(&sentinel)).unwrap();
        let policy = ProjectionRows { len: m, gemv_limit: 16 };
        let p = ctx.begin_concurrent().unwrap();
        policy.project(&ctx, &p, &[(&w, &direct)], &x, None, mode).unwrap();
        let packed = try_glimmer_verify(&ctx, &p, &sets, &x, &xb, m, mode).unwrap();
        assert_eq!(packed, crate::env_tuning::knobs().glimmer_pack_verify);
        if !packed {
            policy.project(&ctx, &p, &sets, &x, None, mode).unwrap();
        }
        p.commit_wait().unwrap();
        assert!(direct.raw_bytes() == y.raw_bytes(), "linear verify at m={m}");
        let mut want: Vec<_> = input[..m * cols]
            .chunks_exact(cols)
            .flat_map(|row| {
                let rounded: Vec<_> =
                    row.iter().map(|&v| half::bf16::from_f32(v).to_f32()).collect();
                cpu.mv(&rounded)
            })
            .collect();
        want.resize(sentinel.len(), 1234.5);
        assert_close(&y.to_f32().unwrap(), &want, 1e-3, 1e-3);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn glimmer_tree_head_matches_wide_verify_bits() {
    let ctx = ctx();
    if !ctx.matrix_units()
        || ctx.max_workgroup_invocations() < 128
        || !cmat_q4_k_dispatch_enabled()
    {
        return;
    }
    // Use the real vocabulary and a single superblock per logit. The
    // grouped projection test covers all 26 superblocks of the full width.
    let rows = crate::glimmer::VOCAB;
    let cols = 256;
    let ty = GgmlType::Q4K;
    let mut rng = StdRng::seed_from_u64(2026122702);
    let raw = random_blocks(&mut rng, ty, rows * cols);
    let w = QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap();
    let cpu = bf16_mat(ty, &raw[..16 * w.row_bytes], 16, cols);
    let input = f32s(&mut rng, 16 * cols, -0.125, 0.125);
    let x = tensor(&ctx, &input);
    for m in [8, 9, 12, 16] {
        let xb = Tensor::zeros(&ctx, &[16 * cols], DType::BF16).unwrap();
        let direct = zeros(&ctx, m * rows);
        let packed = tensor(&ctx, &vec![1234.5; m * rows]);
        let p = ctx.begin_concurrent().unwrap();
        GemvMode::WideVerify.sets_chunked(&ctx, &p, &[(&w, &direct)], &x, m).unwrap();
        glimmer_head(&ctx, &p, (&w, &packed), &x, &xb, m, GemvMode::WideVerify)
            .unwrap();
        p.commit_wait().unwrap();
        assert_eq!(
            xb.raw_bytes().iter().any(|&v| v != 0),
            m > 8 && crate::env_tuning::knobs().glimmer_pack_verify
        );
        assert!(direct.raw_bytes() == packed.raw_bytes(), "head logits at m={m}");
        if m > 8 {
            for (row, logits) in input
                .chunks_exact(cols)
                .zip(packed.to_f32().unwrap().chunks_exact(rows))
            {
                let rounded: Vec<_> =
                    row.iter().map(|&v| half::bf16::from_f32(v).to_f32()).collect();
                assert_close(&logits[..16], &cpu.mv(&rounded), 1e-3, 1e-3);
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn packed_q4_k_verify_matches_cpu_and_direct_load_bits() {
    let ctx = ctx();
    if !ctx.matrix_units()
        || ctx.max_workgroup_invocations() < 128
        || !cmat_q4_k_dispatch_enabled()
    {
        return;
    }
    let mut rng = StdRng::seed_from_u64(20261227);
    let k = 1024;
    let n = 1037;
    let raw = random_blocks(&mut rng, GgmlType::Q4K, n * k);
    let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Q4K, k, n).unwrap();
    let cpu = bf16_mat(GgmlType::Q4K, &raw, n, k);
    let input = f32s(&mut rng, 16 * k, -1.0, 1.0);
    let x = tensor(&ctx, &input);
    let xb = Tensor::zeros(&ctx, &[16 * k], DType::BF16).unwrap();
    let short = xb.view(0, &[16 * k - 1]).unwrap();
    let y = zeros(&ctx, 16 * n);
    let y2 = zeros(&ctx, 16 * n);
    let direct = zeros(&ctx, 16 * n);
    let y3 = zeros(&ctx, 16 * n);
    let y4 = zeros(&ctx, 16 * n);
    let sets = [(&w, &y), (&w, &y2), (&w, &y3), (&w, &y4)];
    // Glimmer's 256-row K and V projections do not use the same kernel as
    // Q and the gate. Decline the whole group before recording any writes.
    let kv_raw = random_blocks(&mut rng, GgmlType::Q4K, 256 * k);
    let kv = QWeight::from_bytes(&ctx, &kv_raw, GgmlType::Q4K, k, 256).unwrap();
    let qkv = [(&w, &y), (&kv, &y2), (&kv, &y3), (&w, &y4)];
    run(&ctx, |p| {
        for m in [8, 17] {
            assert!(!try_packed_q4_k_verify(&ctx, p, &sets, &x, &xb, m).unwrap());
        }
        assert!(!try_packed_q4_k_verify(&ctx, p, &sets, &x, &short, 9).unwrap());
        assert!(!try_packed_q4_k_verify(&ctx, p, &qkv, &x, &xb, 16).unwrap());
    });
    for (m, count) in [(9, 1), (12, 2), (16, 4)] {
        let sets = &sets[..count];
        run(&ctx, |p| {
            gemv_cmat_q4_k_sets(&ctx, p, &[(&w, &direct)], &x, m).unwrap();
            assert!(try_packed_q4_k_verify(&ctx, p, sets, &x, &xb, m).unwrap());
        });
        // The pack kernel clamps the final pair of rows to the last live row.
        for (i, bytes) in xb.raw_bytes().chunks_exact(2).enumerate() {
            let lane = i / 8 % 32;
            let row = (lane & 6) | ((lane >> 1) & 8) | ((i >> 2) & 1);
            let col =
                16 * (i / 256) + ((lane & 1) << 3) + ((lane >> 3) & 1) + 2 * (i & 3);
            let v = input[row.min(m - 1) * k + col];
            assert_eq!(
                u16::from_le_bytes([bytes[0], bytes[1]]),
                half::bf16::from_f32(v).to_bits()
            );
        }
        let bits = |t: &Tensor| t.raw_bytes()[..4 * m * n].to_vec();
        for (_, output) in sets {
            assert_eq!(bits(output), bits(&direct));
        }
        let want: Vec<f32> = input[..m * k]
            .chunks_exact(k)
            .flat_map(|row| {
                let rounded: Vec<_> =
                    row.iter().map(|&v| half::bf16::from_f32(v).to_f32()).collect();
                cpu.mv(&rounded)
            })
            .collect();
        assert_close(&y.to_f32().unwrap()[..m * n], &want, 1e-3, 1e-3);
    }
}

/// Direct-load NAX cooperative-matrix Q4_K GEMV (`glm53_cmat_q4_k_n16_sk4` and
/// `_n32_sg4`): covers `N = 512, 1037, 16397`, `K = 256, 1024`, mixed-tier
/// grouped-vs-separate bit-exactness, strided X/Y, BF16 CPU parity, and
/// bit-for-bit row invariance across `m = 1..=16`.
#[test]
fn gemv_cmat_q4_k_matches_cpu_and_is_row_invariant_m1_to_m16() {
    check_cmat_quant_gemv(GgmlType::Q4K, CMAT_Q4K_DISPATCH_MIN_ROWS, 20261222);
}

/// Direct-load NAX cooperative-matrix Q8_0 GEMV (`glm53_cmat_q8_0_n16_sk4` and
/// `_n32_sg4`): covers `N = 1024, 1037, 16397`, `K = 256, 1024`, mixed-tier
/// grouped-vs-separate bit-exactness, strided X/Y, BF16 CPU parity, and
/// bit-for-bit row invariance across `m = 1..=16`.
#[test]
fn gemv_cmat_q8_0_matches_cpu_and_is_row_invariant_m1_to_m16() {
    check_cmat_quant_gemv(GgmlType::Q8_0, CMAT_Q8_0_DISPATCH_MIN_ROWS, 20261223);
}

/// BF16 `glm53::gemv_sets` / `glm53::gemv` cooperative-matrix routing across
/// `m = 1..=16` on Linux matrix-unit GPUs (`N = 1024`, `N = 4096`, `K = 2048`):
/// verifies BF16 CPU parity and strict bit-for-bit row invariance vs `m = 1`.
#[test]
fn gemv_bf16_cmat_dispatch_matches_cpu_and_is_row_invariant_m1_to_m16() {
    let ctx = ctx();
    if !(cfg!(target_os = "linux")
        && ctx.matrix_units()
        && cmat_bf16_dispatch_enabled())
    {
        return;
    }
    let mut rng = StdRng::seed_from_u64(20261221);
    let cols = 2048usize;
    let rows_list = [1024usize, 4096];
    let mut qws = Vec::new();
    let mut cpus = Vec::new();
    for &rows in &rows_list {
        let raw = random_blocks(&mut rng, GgmlType::Bf16, rows * cols);
        let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Bf16, cols, rows).unwrap();
        assert_eq!(GemvMode::Standard.max_rows_for(&ctx, &w), GEMV_MAX_ROWS_VERIFY);
        cpus.push(mat(GgmlType::Bf16, &raw, rows, cols));
        qws.push(w);
    }
    let x_all = f32s(&mut rng, GEMV_MAX_ROWS_VERIFY * cols, -1.0, 1.0);
    let x_bf16: Vec<f32> =
        x_all.iter().map(|&v| half::bf16::from_f32(v).to_f32()).collect();

    // Multi-set dispatch (per-weight tier < 16384 -> glm53_cmat_bf16_n16_sk4).
    let mut m1_sets: Vec<Vec<Vec<u32>>> = vec![Vec::new(); qws.len()];
    for i in 0..GEMV_MAX_ROWS_VERIFY {
        let tx = tensor(&ctx, &x_all[i * cols..(i + 1) * cols]);
        let ys: Vec<Tensor> = qws.iter().map(|w| zeros(&ctx, w.rows)).collect();
        let pairs: Vec<(&QWeight, &Tensor)> = qws.iter().zip(&ys).collect();
        run(&ctx, |p| gemv_sets(&ctx, p, &pairs, &tx, 1).unwrap());
        for (s, ((w, cpu), y)) in qws.iter().zip(&cpus).zip(&ys).enumerate() {
            let got = y.to_f32().unwrap();
            let want = cpu.mv(&x_bf16[i * cols..(i + 1) * cols]);
            assert_close(&got, &want, 1e-4, 1e-4);
            m1_sets[s].push(got[..w.rows].iter().map(|v| v.to_bits()).collect());
        }
    }
    for m in 2..=GEMV_MAX_ROWS_VERIFY {
        let tx = tensor(&ctx, &x_all[..m * cols]);
        let ys: Vec<Tensor> = qws.iter().map(|w| zeros(&ctx, m * w.rows)).collect();
        let pairs: Vec<(&QWeight, &Tensor)> = qws.iter().zip(&ys).collect();
        run(&ctx, |p| gemv_sets(&ctx, p, &pairs, &tx, m).unwrap());
        for (s, ((w, cpu), y)) in qws.iter().zip(&cpus).zip(&ys).enumerate() {
            let got = y.to_f32().unwrap();
            let want: Vec<f32> = (0..m)
                .flat_map(|i| cpu.mv(&x_bf16[i * cols..(i + 1) * cols]))
                .collect();
            assert_close(&got, &want, 1e-4, 1e-4);
            for i in 0..m {
                let row_bits: Vec<u32> = got[i * w.rows..(i + 1) * w.rows]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                assert_eq!(
                    row_bits, m1_sets[s][i],
                    "BF16 cmat set {s} row {i} at m={m} differs from m=1"
                );
            }
        }
    }

    // Single-set glm53::gemv (y_row_stride = w.rows) for each N across m = 1, 8, 16.
    for (w, cpu) in qws.iter().zip(&cpus) {
        let y1 = zeros(&ctx, w.rows);
        let x0 = tensor(&ctx, &x_all[..cols]);
        run(&ctx, |p| gemv(&ctx, p, w, &x0, &y1, 1).unwrap());
        let r0_bits: Vec<u32> =
            y1.to_f32().unwrap().iter().map(|v| v.to_bits()).collect();
        for m in [8usize, 16] {
            let tx = tensor(&ctx, &x_all[..m * cols]);
            let ym = zeros(&ctx, m * w.rows);
            run(&ctx, |p| gemv(&ctx, p, w, &tx, &ym, m).unwrap());
            let got = ym.to_f32().unwrap();
            let want: Vec<f32> = (0..m)
                .flat_map(|i| cpu.mv(&x_bf16[i * cols..(i + 1) * cols]))
                .collect();
            assert_close(&got, &want, 1e-4, 1e-4);
            let got_r0: Vec<u32> = got[..w.rows].iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                got_r0, r0_bits,
                "single BF16 cmat N={} row 0 at m={m} differs from m=1",
                w.rows
            );
        }
    }

    // Crossing the BF16 CMAT eligibility threshold (512 F32 fallback + 1024 CMAT):
    // grouped dispatch must match separate single-weight calls bit-for-bit.
    let cross_ws: Vec<QWeight> = [512usize, 1024]
        .iter()
        .map(|&rows| {
            let raw = random_blocks(&mut rng, GgmlType::Bf16, rows * cols);
            QWeight::from_bytes(&ctx, &raw, GgmlType::Bf16, cols, rows).unwrap()
        })
        .collect();
    for m in [1usize, 4] {
        let tx = tensor(&ctx, &x_all[..m * cols]);
        let ys_grp: Vec<Tensor> =
            cross_ws.iter().map(|w| zeros(&ctx, m * w.rows)).collect();
        let ys_sep: Vec<Tensor> =
            cross_ws.iter().map(|w| zeros(&ctx, m * w.rows)).collect();
        let sets: Vec<(&QWeight, &Tensor)> = cross_ws.iter().zip(&ys_grp).collect();
        run(&ctx, |p| {
            gemv_sets(&ctx, p, &sets, &tx, m).unwrap();
            for (w, y) in cross_ws.iter().zip(&ys_sep) {
                gemv(&ctx, p, w, &tx, y, m).unwrap();
            }
        });
        for (s, (yg, ys)) in ys_grp.iter().zip(&ys_sep).enumerate() {
            let g_bits: Vec<u32> =
                yg.to_f32().unwrap().iter().map(|v| v.to_bits()).collect();
            let s_bits: Vec<u32> =
                ys.to_f32().unwrap().iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                g_bits, s_bits,
                "BF16 cross-threshold set {s} m={m} grouped != separate"
            );
        }
    }
}

/// Bandwidth probe for `glm53_cmat_q4_k_*` and `glm53_cmat_q8_0_*` (compare
/// against `LILY_CMAT_Q4K=0` / `LILY_CMAT_Q8_0=0` for scalar fallback).
#[test]
#[ignore = "timing only"]
fn gemv_cmat_quant_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(67);
    let repeat: usize = std::env::var("LILY_GLM53_REPEAT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    for (ty, label) in [(GgmlType::Q4K, "Q4_K"), (GgmlType::Q8_0, "Q8_0")] {
        for (cols, rows) in
            [(4096usize, 4096usize), (4096, 12288), (4096, 32768), (4096, 151936)]
        {
            let copies = if rows >= 100_000 { 2usize } else { 4usize };
            let ws: Vec<QWeight> = (0..copies)
                .map(|_| {
                    let raw = random_blocks(&mut rng, ty, rows * cols);
                    QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap()
                })
                .collect();
            let bytes = ws[0].row_bytes * rows;
            for m in [1usize, 4, 8, 12, 16] {
                let x = tensor(&ctx, &f32s(&mut rng, m * cols, -1.0, 1.0));
                let xb = Tensor::zeros(&ctx, &[m, cols], DType::BF16).unwrap();
                run(&ctx, |p| to_bf16(&ctx, p, &x, &xb, m * cols).unwrap());
                let y = zeros(&ctx, m * rows);
                let mut best_cmat = f64::MAX;
                let mut best_gemm = f64::MAX;
                for _ in 0..5 {
                    let pass = ctx.begin().unwrap();
                    for r in 0..repeat {
                        match ty {
                            GgmlType::Q4K => gemv_cmat_q4_k_sets(
                                &ctx,
                                &pass,
                                &[(&ws[r % copies], &y)],
                                &x,
                                m,
                            )
                            .unwrap(),
                            GgmlType::Q8_0 => gemv_cmat_q8_0_sets(
                                &ctx,
                                &pass,
                                &[(&ws[r % copies], &y)],
                                &x,
                                m,
                            )
                            .unwrap(),
                            _ => unreachable!(),
                        }
                    }
                    let t = std::time::Instant::now();
                    pass.commit_wait().unwrap();
                    best_cmat = best_cmat.min(t.elapsed().as_secs_f64());

                    let pass2 = ctx.begin().unwrap();
                    for r in 0..repeat {
                        gemm_bx(&ctx, &pass2, &ws[r % copies], &xb, &y, m).unwrap();
                    }
                    let t2 = std::time::Instant::now();
                    pass2.commit_wait().unwrap();
                    best_gemm = best_gemm.min(t2.elapsed().as_secs_f64());
                }
                let per_c = best_cmat / repeat as f64;
                let per_g = best_gemm / repeat as f64;
                println!(
                    "{label:4} {rows:6}x{cols} m={m:2}  cmat: {:7.1} us ({:5.1} GB/s)  gemm_bx: {:7.1} us ({:5.1} GB/s)  vs_gemm={:.2}x",
                    per_c * 1e6,
                    bytes as f64 / per_c / 1e9,
                    per_g * 1e6,
                    bytes as f64 / per_g / 1e9,
                    per_g / per_c,
                );
            }
        }
    }
}

/// Exercise a partial final group of Q8_0 blocks (33 blocks on 16 lanes)
/// across the full `m = 1..=16` single-pass verify width.
#[test]
fn gemv_q8_0_r1_matches_cpu_and_is_row_invariant_m1_to_m16() {
    check_wide_gemv(GgmlType::Q8_0, 1056, 20261220);
}

fn check_wide_gemv(ty: GgmlType, cols: usize, seed: u64) {
    let ctx = ctx();
    let mode =
        if ty == GgmlType::Q8_0 { GemvMode::WideVerify } else { GemvMode::Standard };
    let max_m = if ty == GgmlType::Q8_0
        && cfg!(target_os = "linux")
        && ctx.matrix_units()
        && g16_wide_enabled()
    {
        GEMV_MAX_ROWS_VERIFY
    } else {
        GEMV_MAX_ROWS_WIDE
    };
    if cfg!(target_os = "linux") && ctx.matrix_units() && g16_wide_enabled() {
        let l = GemvLayout { x_group: 44, x_row_stride: cols, y_row_stride: 0 };
        for m in 1..=max_m {
            let selected = g16_gemv_name(&ctx, ty, cols, m, 44, l, mode).unwrap();
            if ty == GgmlType::Q8_0 {
                assert_eq!(selected.0, format!("g16_gemv_q8_0_r1_m{m}"));
                for other in [GemvMode::Standard, GemvMode::R2] {
                    assert!(g16_gemv_name(&ctx, ty, 1024, m, 44, l, other).is_none());
                }
            } else {
                assert_eq!(selected.0, format!("g16_gemv_q4_k_r4_m{m}"));
            }
        }
    }
    let mut rng = StdRng::seed_from_u64(seed);
    const UNWRITTEN: f32 = 1234.5;
    const TAIL: usize = 32;
    let mut weight = |rows: usize| {
        let raw = random_blocks(&mut rng, ty, rows * cols);
        (
            QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap(),
            mat(ty, &raw, rows, cols),
        )
    };
    let sets = [weight(37), weight(41), weight(44), weight(11)];
    let x_all = f32s(&mut rng, max_m * cols, -1.0, 1.0);
    let out = |n: usize| tensor(&ctx, &vec![UNWRITTEN; n + TAIL]);

    // Reference single-row outputs (`m = 1`) for bitwise row-invariance check.
    let mut m1_rows: Vec<Vec<Vec<u32>>> = vec![Vec::new(); sets.len()];
    for i in 0..max_m {
        let tx = tensor(&ctx, &x_all[i * cols..(i + 1) * cols]);
        let ys: Vec<Tensor> = sets.iter().map(|(w, _)| out(w.rows)).collect();
        let pairs: Vec<(&QWeight, &Tensor)> =
            sets.iter().map(|(w, _)| w).zip(&ys).collect();
        run(&ctx, |p| mode.sets(&ctx, p, &pairs, &tx, 1).unwrap());
        for (s, ((w, cpu), y)) in sets.iter().zip(&ys).enumerate() {
            let got = y.to_f32().unwrap();
            let mut want = cpu.mv(&x_all[i * cols..(i + 1) * cols]);
            want.resize(w.rows + TAIL, UNWRITTEN);
            assert_close(&got, &want, 5e-5, 5e-5);
            m1_rows[s].push(got[..w.rows].iter().map(|v| v.to_bits()).collect());
        }
    }

    // Verify `m = 2..=max_m` against both CPU reference and `m = 1` bit-for-bit.
    for m in 2..=max_m {
        let tx = tensor(&ctx, &x_all[..m * cols]);
        let ys: Vec<Tensor> = sets.iter().map(|(w, _)| out(m * w.rows)).collect();
        let pairs: Vec<(&QWeight, &Tensor)> =
            sets.iter().map(|(w, _)| w).zip(&ys).collect();
        run(&ctx, |p| mode.sets(&ctx, p, &pairs, &tx, m).unwrap());
        for (s, ((w, cpu), y)) in sets.iter().zip(&ys).enumerate() {
            let got = y.to_f32().unwrap();
            let mut want: Vec<f32> =
                (0..m).flat_map(|i| cpu.mv(&x_all[i * cols..(i + 1) * cols])).collect();
            want.resize(m * w.rows + TAIL, UNWRITTEN);
            assert_close(&got, &want, 5e-5, 5e-5);
            for i in 0..m {
                let row_bits: Vec<u32> = got[i * w.rows..(i + 1) * w.rows]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                assert_eq!(
                    row_bits, m1_rows[s][i],
                    "set {s} row {i} at m={m} differs from m=1"
                );
            }
        }
    }

    // Grouped `x_group = 4` + non-zero `y_row_stride` across `m = 1..=max_m`.
    let (w, cpu) = &sets[0];
    let l = GemvLayout { x_group: 4, x_row_stride: 10 * cols, y_row_stride: 40 };
    let x_grp = f32s(&mut rng, max_m * 10 * cols, -1.0, 1.0);
    let grp_ms: &[usize] = if max_m == GEMV_MAX_ROWS_VERIFY {
        &[1, 5, 8, 9, 12, 16]
    } else {
        &[1, 5, 6, 8]
    };
    for &m in grp_ms {
        let tx = tensor(&ctx, &x_grp[..m * 10 * cols]);
        let y = out((m - 1) * 40 + w.rows);
        run(&ctx, |p| gemv_dispatch(&ctx, p, &[(w, &y)], &tx, m, l, mode).unwrap());
        let mut want = vec![UNWRITTEN; (m - 1) * 40 + w.rows + TAIL];
        for i in 0..m {
            let yi = cpu.mv_grouped(&x_grp[i * 10 * cols..(i + 1) * 10 * cols], 4);
            want[i * 40..i * 40 + w.rows].copy_from_slice(&yi);
        }
        assert_close(&y.to_f32().unwrap(), &want, 5e-5, 5e-5);
    }

    // Strided activation rows (`cols + 4`) at `m = 6`.
    let (w, cpu) = &sets[2];
    let stride = cols + 4;
    let l = GemvLayout { x_group: w.rows, x_row_stride: stride, y_row_stride: 0 };
    let x_str = f32s(&mut rng, 5 * stride + cols, -1.0, 1.0);
    let tx = tensor(&ctx, &x_str);
    let y = out(6 * w.rows);
    run(&ctx, |p| gemv_dispatch(&ctx, p, &[(w, &y)], &tx, 6, l, mode).unwrap());
    let mut want: Vec<f32> =
        (0..6).flat_map(|i| cpu.mv(&x_str[i * stride..i * stride + cols])).collect();
    want.resize(6 * w.rows + TAIL, UNWRITTEN);
    assert_close(&y.to_f32().unwrap(), &want, 5e-5, 5e-5);
}

#[test]
fn cmat_q8_0_ozaki_accuracy_and_row_invariance() {
    let ctx = ctx();
    if !cfg!(target_os = "linux") || !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x002a_1980);
    let cols = 2048;
    let row_counts = [17usize, 32, 63, 64];
    let sets: Vec<_> = row_counts
        .iter()
        .map(|&rows| {
            let raw = random_blocks(&mut rng, GgmlType::Q8_0, rows * cols);
            let cpu = mat(GgmlType::Q8_0, &raw, rows, cols);
            let w =
                QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, cols, rows).unwrap();
            (w, cpu)
        })
        .collect();
    // Mix normal [-1.5, 1.5] and large SwiGLU-like [-40, 40] activations.
    let mut x_all = f32s(&mut rng, 16 * cols, -1.5, 1.5);
    for v in &mut x_all[8 * cols..12 * cols] {
        *v *= 25.0;
    }

    let mut m1_rows: Vec<Vec<Vec<u32>>> = vec![Vec::new(); sets.len()];
    let mut max_rel = 0.0f64;
    let mut max_abs = 0.0f64;
    for i in 0..16 {
        let tx = tensor(&ctx, &x_all[i * cols..(i + 1) * cols]);
        let ys: Vec<Tensor> = sets.iter().map(|(w, _)| zeros(&ctx, w.rows)).collect();
        let pairs: Vec<(&QWeight, &Tensor)> =
            sets.iter().map(|(w, _)| w).zip(&ys).collect();
        run(&ctx, |p| gemv_cmat_q8_0_ozaki_sets(&ctx, p, &pairs, &tx, 1).unwrap());
        for (s, ((_, cpu), y)) in sets.iter().zip(&ys).enumerate() {
            let got = y.to_f32().unwrap();
            let want = cpu.mv(&x_all[i * cols..(i + 1) * cols]);
            for (&g, &w) in got.iter().zip(&want) {
                let abs = (g as f64 - w as f64).abs();
                let rel = abs / (w.abs() as f64).max(1e-6);
                max_abs = max_abs.max(abs);
                max_rel = max_rel.max(rel);
            }
            assert_close(&got, &want, 2e-4, 1e-5);
            m1_rows[s].push(got.iter().map(|v| v.to_bits()).collect());
        }
    }
    eprintln!("cmat_q8_0_ozaki: max_abs={max_abs:.3e} max_rel={max_rel:.3e}");
    for m in [2usize, 3, 4, 6, 8, 12, 16] {
        let tx = tensor(&ctx, &x_all[..m * cols]);
        let ys: Vec<Tensor> =
            sets.iter().map(|(w, _)| zeros(&ctx, m * w.rows)).collect();
        let pairs: Vec<(&QWeight, &Tensor)> =
            sets.iter().map(|(w, _)| w).zip(&ys).collect();
        run(&ctx, |p| gemv_cmat_q8_0_ozaki_sets(&ctx, p, &pairs, &tx, m).unwrap());
        for (s, ((w, _), y)) in sets.iter().zip(&ys).enumerate() {
            let got = y.to_f32().unwrap();
            for i in 0..m {
                let row_bits: Vec<u32> = got[i * w.rows..(i + 1) * w.rows]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                assert_eq!(
                    row_bits, m1_rows[s][i],
                    "set={s} row={i} m={m} differs from m=1"
                );
            }
        }
    }
}

#[test]
#[ignore = "timing only"]
fn gemv_glimmer_q8_verify_ab() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(215);
    let ty = GgmlType::Q8_0;
    let repeat = 6usize;
    let ms = [1usize, 2, 3, 4, 6, 8, 12, 16];
    let shapes: &[(&str, usize, &[usize], usize)] = &[
        ("qkv", 6656, &[4096, 256, 256, 4096], 52),
        ("out", 4096, &[6656], 52),
        ("gate_up", 6656, &[19968, 19968], 52),
        ("down", 19968, &[6656], 52),
        ("head", 6656, &[202048], 1),
    ];

    let mut totals = vec![[0.0f64; 2]; ms.len()]; // [r1, oz_sk8]
    for &(label, cols, sizes, mult) in shapes {
        let weights: Vec<_> = sizes
            .iter()
            .map(|&rows| {
                let raw = random_blocks(&mut rng, ty, 64 * cols).repeat(rows / 64);
                QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap()
            })
            .collect();
        let x = tensor(&ctx, &f32s(&mut rng, 16 * cols, -1.0, 1.0));
        let ys: Vec<_> = sizes.iter().map(|&n| zeros(&ctx, n * 16)).collect();
        let sets: Vec<_> = weights.iter().zip(&ys).collect();

        for (mi, &m) in ms.iter().enumerate() {
            let mut mode_us = [0.0f64; 2];
            for mode_idx in 0..2 {
                let mut best = f64::MAX;
                for _ in 0..4 {
                    let pass = ctx.begin().unwrap();
                    for _ in 0..repeat {
                        if mode_idx == 0 {
                            const R1: [&str; 16] = [
                                "g16_gemv_q8_0_r1_m1",
                                "g16_gemv_q8_0_r1_m2",
                                "g16_gemv_q8_0_r1_m3",
                                "g16_gemv_q8_0_r1_m4",
                                "g16_gemv_q8_0_r1_m5",
                                "g16_gemv_q8_0_r1_m6",
                                "g16_gemv_q8_0_r1_m7",
                                "g16_gemv_q8_0_r1_m8",
                                "g16_gemv_q8_0_r1_m9",
                                "g16_gemv_q8_0_r1_m10",
                                "g16_gemv_q8_0_r1_m11",
                                "g16_gemv_q8_0_r1_m12",
                                "g16_gemv_q8_0_r1_m13",
                                "g16_gemv_q8_0_r1_m14",
                                "g16_gemv_q8_0_r1_m15",
                                "g16_gemv_q8_0_r1_m16",
                            ];
                            let rows_per_tg = if m <= 4 { 8 } else { 16 };
                            let threads = if m <= 4 { 128 } else { 256 };
                            let p = ctx
                                .pipeline(R1[m - 1], SOURCE, MslVersion::V3_1)
                                .unwrap();
                            let mut groups = 0usize;
                            let mut max_rows = 0usize;
                            let mut bindings = [x.binding(); 9];
                            for (s, &(w, y)) in sets.iter().enumerate() {
                                bindings[1 + s] = w.t.binding();
                                bindings[5 + s] = y.binding();
                                max_rows = max_rows.max(w.rows);
                                groups += w.rows.div_ceil(rows_per_tg);
                            }
                            let r = |s: usize| {
                                u32_bytes(sets.get(s).map_or(0, |(w, _)| w.rows))
                            };
                            pass.dispatch_at(
                                &p,
                                &bindings,
                                &[
                                    &u32_bytes(cols),
                                    &u32_bytes(m),
                                    &u32_bytes(weights[0].row_bytes),
                                    &r(0),
                                    &r(1),
                                    &r(2),
                                    &r(3),
                                    &u32_bytes(max_rows),
                                    &u32_bytes(cols),
                                    &u32_bytes(0),
                                ],
                                Grid::Threadgroups {
                                    groups: (groups, 1, 1),
                                    threadgroup: (threads, 1, 1),
                                },
                            )
                            .unwrap();
                        } else {
                            gemv_cmat_q8_0_ozaki_sets(&ctx, &pass, &sets, &x, m)
                                .unwrap();
                        }
                    }
                    let t = std::time::Instant::now();
                    pass.commit_wait().unwrap();
                    best = best.min(t.elapsed().as_secs_f64());
                }
                mode_us[mode_idx] = best / repeat as f64 * 1e6;
                totals[mi][mode_idx] += mode_us[mode_idx] * mult as f64 / 1000.0;
            }
            eprintln!(
                "{label:<8} m={m:>2} : r1={:7.1} us | oz_sk8={:7.1} us",
                mode_us[0], mode_us[1]
            );
        }
    }
    eprintln!("=== IMPLIED 52L + lm_head Glimmer 1.5 30B Q8_0 TOTAL GEMV ms ===");
    for (mi, &m) in ms.iter().enumerate() {
        let [r1, sk8] = totals[mi];
        eprintln!(
            "m={m:>2} : r1={r1:6.2} ms | oz_sk8={sk8:6.2} ms ({:+.1}%)",
            (r1 / sk8 - 1.0) * 100.0
        );
    }
}

/// CMAT fast paths in `gemv_dispatch` and `gemv_cmat_bf16_sets_x3` must validate
/// all sets up front so a mismatched or invalid later set returns `Err` without
/// encoding a partial dispatch for earlier eligible sets.
#[test]
fn gemv_cmat_rejects_mismatched_sets_before_dispatch() {
    let ctx = ctx();
    if !cfg!(target_os = "linux") || !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(20261224);
    let cols = 256usize;
    let rows = 1024usize;
    let w_bf16 = QWeight::from_bytes(
        &ctx,
        &random_blocks(&mut rng, GgmlType::Bf16, rows * cols),
        GgmlType::Bf16,
        cols,
        rows,
    )
    .unwrap();
    let w_bf16_sk8 = QWeight::from_bytes(
        &ctx,
        &random_blocks(&mut rng, GgmlType::Bf16, 512 * cols),
        GgmlType::Bf16,
        cols,
        512,
    )
    .unwrap();
    let w_bf16_wide_k = QWeight::from_bytes(
        &ctx,
        &random_blocks(&mut rng, GgmlType::Bf16, rows * (cols * 2)),
        GgmlType::Bf16,
        cols * 2,
        rows,
    )
    .unwrap();
    let w_q8 = QWeight::from_bytes(
        &ctx,
        &random_blocks(&mut rng, GgmlType::Q8_0, rows * cols),
        GgmlType::Q8_0,
        cols,
        rows,
    )
    .unwrap();
    let w_q4 = QWeight::from_bytes(
        &ctx,
        &random_blocks(&mut rng, GgmlType::Q4K, rows * cols),
        GgmlType::Q4K,
        cols,
        rows,
    )
    .unwrap();

    const UNWRITTEN: f32 = 1234.5;
    let sentinel = vec![UNWRITTEN; 12 * rows];
    let x_f32 = tensor(&ctx, &f32s(&mut rng, 12 * cols, -1.0, 1.0));
    let y_bad_dtype = Tensor::zeros(&ctx, &[12 * rows], DType::BF16).unwrap();

    // 1. Mismatched types in `gemv_sets` BF16 cmat path (m = 4).
    let y0 = tensor(&ctx, &sentinel[..4 * rows]);
    let y1 = tensor(&ctx, &sentinel[..4 * rows]);
    let mut err_seen = false;
    run(&ctx, |p| {
        err_seen =
            gemv_sets(&ctx, p, &[(&w_bf16, &y0), (&w_q8, &y1)], &x_f32, 4).is_err();
    });
    assert!(err_seen, "expected type mismatch error in gemv_sets BF16 cmat");
    assert_eq!(y0.to_f32().unwrap(), sentinel[..4 * rows], "partial dispatch wrote y0");

    // 2. Mismatched cols in `gemv_sets` BF16 cmat path (m = 4).
    let y0 = tensor(&ctx, &sentinel[..4 * rows]);
    let y1 = tensor(&ctx, &sentinel[..4 * rows]);
    let mut err_seen = false;
    run(&ctx, |p| {
        err_seen =
            gemv_sets(&ctx, p, &[(&w_bf16, &y0), (&w_bf16_wide_k, &y1)], &x_f32, 4)
                .is_err();
    });
    assert!(err_seen, "expected width mismatch error in gemv_sets BF16 cmat");
    assert_eq!(y0.to_f32().unwrap(), sentinel[..4 * rows], "partial dispatch wrote y0");

    // 3. Mismatched types in `gemv_sets` Q8_0 cmat_quant path (m = 12).
    let y0 = tensor(&ctx, &sentinel);
    let y1 = tensor(&ctx, &sentinel);
    let mut err_seen = false;
    run(&ctx, |p| {
        err_seen =
            gemv_sets(&ctx, p, &[(&w_q8, &y0), (&w_q4, &y1)], &x_f32, 12).is_err();
    });
    assert!(err_seen, "expected type mismatch error in gemv_sets cmat_quant");
    assert_eq!(y0.to_f32().unwrap(), sentinel, "partial dispatch wrote y0");

    // 4. Non-F32 output in later set of `gemv_sets` BF16 cmat path (m = 4).
    let y0 = tensor(&ctx, &sentinel[..4 * rows]);
    let mut err_seen = false;
    run(&ctx, |p| {
        err_seen =
            gemv_sets(&ctx, p, &[(&w_bf16, &y0), (&w_bf16, &y_bad_dtype)], &x_f32, 4)
                .is_err();
    });
    assert!(err_seen, "expected dtype error in gemv_sets BF16 cmat");
    assert_eq!(y0.to_f32().unwrap(), sentinel[..4 * rows], "partial dispatch wrote y0");

    // 5. Invalid later tier in `gemv_cmat_bf16_sets_x3` must fail before encoding sk8.
    let y_sk8 = tensor(&ctx, &sentinel[..4 * 512]);
    let y_short = zeros(&ctx, 16);
    let mut err_seen = false;
    run(&ctx, |p| {
        err_seen = gemv_cmat_bf16_sets_x3(
            &ctx,
            p,
            [&x_f32, &x_f32, &x_f32],
            &[(&w_bf16_sk8, &y_sk8, 0), (&w_bf16, &y_short, 0)],
            4,
        )
        .is_err();
    });
    assert!(err_seen, "expected short-output error in gemv_cmat_bf16_sets_x3");
    assert_eq!(
        y_sk8.to_f32().unwrap(),
        sentinel[..4 * 512],
        "sk8 tier must not encode before validating sk4 tier"
    );
}

/// `GemvMode::WideVerify` for Q8_0 (`cols >= 1024`, `rows >= 1024`) must stay on
/// the exact-F32 `g16_gemv_q8_0_r1_m1..16` kernel across `m = 1..=16` instead of
/// switching into BF16 `cmat_q8_0` at `m = 9..=16`.
#[test]
fn gemv_wide_verify_q8_0_large_rows_stays_bit_exact_m1_to_m16() {
    let ctx = ctx();
    if !(cfg!(target_os = "linux") && ctx.matrix_units() && g16_wide_enabled()) {
        return;
    }
    let mut rng = StdRng::seed_from_u64(20261225);
    let (rows, cols) = (1024usize, 1024usize);
    let raw = random_blocks(&mut rng, GgmlType::Q8_0, rows * cols);
    let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, cols, rows).unwrap();
    let cpu = mat(GgmlType::Q8_0, &raw, rows, cols);
    let x_all = f32s(&mut rng, GEMV_MAX_ROWS_VERIFY * cols, -1.0, 1.0);
    let l = GemvLayout { x_group: rows, x_row_stride: cols, y_row_stride: 0 };

    let mut m1_bits: Vec<Vec<u32>> = Vec::with_capacity(GEMV_MAX_ROWS_VERIFY);
    for i in 0..GEMV_MAX_ROWS_VERIFY {
        let tx = tensor(&ctx, &x_all[i * cols..(i + 1) * cols]);
        let y = zeros(&ctx, rows);
        run(&ctx, |p| {
            gemv_dispatch(&ctx, p, &[(&w, &y)], &tx, 1, l, GemvMode::WideVerify)
                .unwrap()
        });
        let got = y.to_f32().unwrap();
        assert_close(&got, &cpu.mv(&x_all[i * cols..(i + 1) * cols]), 5e-5, 5e-5);
        m1_bits.push(got.iter().map(|v| v.to_bits()).collect());
    }
    for m in [9usize, 12, 16] {
        let tx = tensor(&ctx, &x_all[..m * cols]);
        let y = zeros(&ctx, m * rows);
        run(&ctx, |p| {
            gemv_dispatch(&ctx, p, &[(&w, &y)], &tx, m, l, GemvMode::WideVerify)
                .unwrap()
        });
        let got = y.to_f32().unwrap();
        for i in 0..m {
            let row_bits: Vec<u32> =
                got[i * rows..(i + 1) * rows].iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                row_bits, m1_bits[i],
                "WideVerify Q8_0 rows={rows} m={m} row={i} drifted from exact-F32 m=1"
            );
        }
    }
}

/// `GemvMode::R2` for Q8_0 (`cols = 1024`, `rows >= 1024`, DeepSeek V4 `q_b`)
/// must stay on the exact-F32 `r2` kernel via 8-row chunks rather than
/// switching into BF16 `cmat_q8_0` at `m = 9..=16`.
#[test]
fn gemv_r2_q8_0_large_rows_stays_bit_exact_m1_to_m16() {
    let ctx = ctx();
    if !cfg!(target_os = "linux") || !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(20261226);
    let (rows, cols) = (1024usize, 1024usize);
    let raw = random_blocks(&mut rng, GgmlType::Q8_0, rows * cols);
    let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, cols, rows).unwrap();
    let expected_max_rows = if cmat_q8_0_f32_min_m(GemvMode::R2).is_some() {
        GEMV_MAX_ROWS_VERIFY
    } else {
        GEMV_MAX_ROWS_WIDE
    };
    assert_eq!(GemvMode::R2.max_rows_for(&ctx, &w), expected_max_rows);
    let cpu = mat(GgmlType::Q8_0, &raw, rows, cols);
    let x_all = f32s(&mut rng, GEMV_MAX_ROWS_VERIFY * cols, -1.0, 1.0);

    let mut m1_bits: Vec<Vec<u32>> = Vec::with_capacity(GEMV_MAX_ROWS_VERIFY);
    for i in 0..GEMV_MAX_ROWS_VERIFY {
        let tx = tensor(&ctx, &x_all[i * cols..(i + 1) * cols]);
        let y = zeros(&ctx, rows);
        run(&ctx, |p| GemvMode::R2.sets_chunked(&ctx, p, &[(&w, &y)], &tx, 1).unwrap());
        let got = y.to_f32().unwrap();
        assert_close(&got, &cpu.mv(&x_all[i * cols..(i + 1) * cols]), 5e-5, 5e-5);
        m1_bits.push(got.iter().map(|v| v.to_bits()).collect());
    }
    // Decode widths `m = 1..=4` stay bit-exact with scalar `r2` `m = 1`.
    for m in [2usize, 4] {
        let tx = tensor(&ctx, &x_all[..m * cols]);
        let y = zeros(&ctx, m * rows);
        run(&ctx, |p| GemvMode::R2.sets_chunked(&ctx, p, &[(&w, &y)], &tx, m).unwrap());
        let got = y.to_f32().unwrap();
        for i in 0..m {
            let row_bits: Vec<u32> =
                got[i * rows..(i + 1) * rows].iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                row_bits, m1_bits[i],
                "R2 Q8_0 rows={rows} m={m} row={i} drifted from exact-F32 m=1"
            );
        }
    }
    // Verify widths `m = 5..=16` stay F32-accurate (<= 5e-5 vs CPU) and
    // bit-exact across all `m = 5..=16` (or bit-exact with `m = 1` when
    // `min_m == 1` or off).
    let r2_min_m = cmat_q8_0_f32_min_m(GemvMode::R2);
    let mut wide_ref_bits: Option<Vec<Vec<u32>>> = None;
    for m in [5usize, 8, 9, 12, 16] {
        let tx = tensor(&ctx, &x_all[..m * cols]);
        let y = zeros(&ctx, m * rows);
        run(&ctx, |p| GemvMode::R2.sets_chunked(&ctx, p, &[(&w, &y)], &tx, m).unwrap());
        let got = y.to_f32().unwrap();
        for i in 0..m {
            assert_close(
                &got[i * rows..(i + 1) * rows],
                &cpu.mv(&x_all[i * cols..(i + 1) * cols]),
                5e-5,
                5e-5,
            );
            let row_bits: Vec<u32> =
                got[i * rows..(i + 1) * rows].iter().map(|v| v.to_bits()).collect();
            if r2_min_m == Some(5) {
                if let Some(ref ref_bits) = wide_ref_bits
                    && i < ref_bits.len()
                {
                    assert_eq!(
                        row_bits, ref_bits[i],
                        "R2 Q8_0 rows={rows} m={m} row={i} drifted from m=5 cmat_f32"
                    );
                }
            } else {
                assert_eq!(
                    row_bits, m1_bits[i],
                    "R2 Q8_0 rows={rows} m={m} row={i} drifted from exact-F32 m=1"
                );
            }
        }
        if wide_ref_bits.is_none() {
            wide_ref_bits = Some(
                (0..m)
                    .map(|i| {
                        got[i * rows..(i + 1) * rows]
                            .iter()
                            .map(|v| v.to_bits())
                            .collect()
                    })
                    .collect(),
            );
        }
    }
}

/// F32-accurate cooperative-matrix Q8_0 (`glm53_cmat_q8_0_f32_n16_{sk4,sk8}`):
/// covers `sk8` (`rows < 1024`) and `sk4` (`rows >= 1024`), `K = 32` (zero-iter
/// subgroups), `K = 256`, `K = 1024`, tail rows (`rows % 16 != 0`), 1..=4 sets,
/// mixed `sk8 + sk4` grouped-vs-standalone bit-exactness, strided X/Y (both
/// aligned `vec4` and scalar stores), `Standard`/`R2`/`WideVerify` modes,
/// upfront mismatch rejection, tight CPU F32 parity (including `[-40, 40]`
/// activations), and strict `raw_bytes` row invariance across `m = 1..=16`.
#[test]
fn gemv_cmat_q8_0_f32_matches_cpu_and_is_row_invariant_m1_to_m16() {
    let ctx = ctx();
    if !cfg!(target_os = "linux")
        || !ctx.matrix_units()
        || ctx.max_workgroup_invocations() < 256
    {
        return;
    }
    const UNWRITTEN: f32 = 1234.5;
    const TAIL: usize = 32;
    let out = |n: usize| tensor(&ctx, &vec![UNWRITTEN; n + TAIL]);
    let mut rng = StdRng::seed_from_u64(0xF320_0800);

    // Threshold selection must depend strictly on each weight's own `(rows, cols)`.
    assert_eq!(cmat_q8_0_f32_variant(1023, 1024).name, "glm53_cmat_q8_0_f32_n16_sk8");
    assert_eq!(cmat_q8_0_f32_variant(1024, 1024).name, "glm53_cmat_q8_0_f32_n16_sk4");
    assert_eq!(cmat_q8_0_f32_variant(257, 2048).name, "glm53_cmat_q8_0_f32_n16_sk8");
    assert_eq!(cmat_q8_0_f32_variant(4096, 2048).name, "glm53_cmat_q8_0_f32_n16_sk4");
    assert_eq!(cmat_q8_0_f32_variant(16384, 4096).name, "glm53_cmat_q8_0_f32_n16_sk8");
    assert_eq!(cmat_q8_0_f32_variant(6656, 19968).name, "glm53_cmat_q8_0_f32_n16_sk8");

    let ms = [1usize, 2, 4, 8, 9, 12, 16];

    for cols in [32usize, 256, 1024] {
        // Test sk8 (257 tail, 512) and sk4 (1024, 1037 tail).
        let row_list = [257usize, 512, 1024, 1037];
        let mut ws = Vec::with_capacity(row_list.len());
        let mut cpus = Vec::with_capacity(row_list.len());
        for &rows in &row_list {
            let raw = random_blocks(&mut rng, GgmlType::Q8_0, rows * cols);
            cpus.push(mat(GgmlType::Q8_0, &raw, rows, cols));
            ws.push(
                QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, cols, rows).unwrap(),
            );
        }
        // Mix normal [-1.5, 1.5], large SwiGLU-like [-40, 40], and past-FP16-max
        // (|x| ~ 1.2e5, row 11) activations so 2^-8 prescaling prevents inf - inf = NaN.
        let mut x_all = f32s(&mut rng, GEMV_MAX_ROWS_VERIFY * cols, -1.5, 1.5);
        for v in &mut x_all[8 * cols..11 * cols] {
            *v *= 25.0;
        }
        for v in &mut x_all[11 * cols..12 * cols] {
            *v *= 80_000.0;
        }

        // 1. Standalone 1-set CPU parity + bit-exact raw_bytes invariance across m.
        let mut ref_bytes: Vec<Vec<Vec<u8>>> =
            vec![Vec::with_capacity(GEMV_MAX_ROWS_VERIFY); ws.len()];
        for (s, (w, cpu)) in ws.iter().zip(&cpus).enumerate() {
            for r in 0..GEMV_MAX_ROWS_VERIFY {
                let tx = tensor(&ctx, &x_all[r * cols..(r + 1) * cols]);
                let y = out(w.rows);
                run(&ctx, |p| {
                    gemv_cmat_q8_0_f32_sets(&ctx, p, &[(w, &y)], &tx, 1).unwrap()
                });
                let got = y.to_f32().unwrap();
                let mut want = cpu.mv(&x_all[r * cols..(r + 1) * cols]);
                want.resize(w.rows + TAIL, UNWRITTEN);
                assert!(
                    got.iter().all(|v| v.is_finite()),
                    "K={cols} N={} r={r} produced non-finite output",
                    w.rows
                );
                let (atol, rtol) = if r == 11 { (1.0, 1e-5) } else { (2e-4, 1e-5) };
                assert_close(&got, &want, atol, rtol);
                let raw = y.raw_bytes();
                ref_bytes[s].push(raw[..w.rows * 4].to_vec());
            }
            for &m in &ms[1..] {
                let tx = tensor(&ctx, &x_all[..m * cols]);
                let y = out(m * w.rows);
                run(&ctx, |p| {
                    gemv_cmat_q8_0_f32_sets(&ctx, p, &[(w, &y)], &tx, m).unwrap()
                });
                let raw = y.raw_bytes();
                for (r, expected) in ref_bytes[s][..m].iter().enumerate() {
                    let off = r * w.rows * 4;
                    assert_eq!(
                        &raw[off..off + w.rows * 4],
                        expected.as_slice(),
                        "K={cols} N={} m={m} r={r} raw_bytes != m=1",
                        w.rows
                    );
                }
            }
        }

        // 2. Mixed 4-set (sk8 + sk8 + sk4 + sk4) grouped == standalone bit-exact.
        let m = 12usize;
        let tx = tensor(&ctx, &x_all[..m * cols]);
        let ys_grp: Vec<Tensor> = ws.iter().map(|w| out(m * w.rows)).collect();
        let ys_sep: Vec<Tensor> = ws.iter().map(|w| out(m * w.rows)).collect();
        let pairs: Vec<(&QWeight, &Tensor)> = ws.iter().zip(&ys_grp).collect();
        run(&ctx, |p| {
            gemv_cmat_q8_0_f32_sets(&ctx, p, &pairs, &tx, m).unwrap();
            for (w, y) in ws.iter().zip(&ys_sep) {
                gemv_cmat_q8_0_f32_sets(&ctx, p, &[(w, y)], &tx, m).unwrap();
            }
        });
        for (s, (w, (yg, ys))) in ws.iter().zip(ys_grp.iter().zip(&ys_sep)).enumerate()
        {
            let gb = yg.raw_bytes();
            let sb = ys.raw_bytes();
            assert_eq!(gb, sb, "K={cols} mixed 4-set {s} grouped != standalone");
            for (r, expected) in ref_bytes[s][..m].iter().enumerate() {
                let off = r * w.rows * 4;
                assert_eq!(
                    &gb[off..off + w.rows * 4],
                    expected.as_slice(),
                    "K={cols} mixed 4-set {s} r={r} != m=1"
                );
            }
        }

        // 3. Strided X (cols + 4) and Y (aligned vec4 pad=4 and scalar pad=7).
        for ((w, cpu), pad) in
            [(&ws[1], &cpus[1]), (&ws[2], &cpus[2]), (&ws[3], &cpus[3])]
                .into_iter()
                .zip([4usize, 4, 7])
        {
            let x_stride = cols + 4;
            let y_stride = w.rows + pad;
            let l = GemvLayout {
                x_group: w.rows,
                x_row_stride: x_stride,
                y_row_stride: y_stride,
            };
            let x_str = f32s(&mut rng, 15 * x_stride + cols, -1.0, 1.0);
            let mut m1_str: Vec<Vec<u8>> = Vec::with_capacity(GEMV_MAX_ROWS_VERIFY);
            for r in 0..GEMV_MAX_ROWS_VERIFY {
                let tx = tensor(&ctx, &x_str[r * x_stride..r * x_stride + cols]);
                let y = out(w.rows);
                let l1 =
                    GemvLayout { x_group: w.rows, x_row_stride: cols, y_row_stride: 0 };
                run(&ctx, |p| {
                    gemv_cmat_q8_0_f32_sets_with_layout(&ctx, p, &[(w, &y)], &tx, 1, l1)
                        .unwrap()
                });
                let got = y.to_f32().unwrap();
                let mut want = cpu.mv(&x_str[r * x_stride..r * x_stride + cols]);
                want.resize(w.rows + TAIL, UNWRITTEN);
                assert_close(&got, &want, 5e-5, 5e-5);
                m1_str.push(y.raw_bytes()[..w.rows * 4].to_vec());
            }
            for m in [4usize, 9, 16] {
                let tx = tensor(&ctx, &x_str[..(m - 1) * x_stride + cols]);
                let y = out((m - 1) * y_stride + w.rows);
                run(&ctx, |p| {
                    gemv_cmat_q8_0_f32_sets_with_layout(&ctx, p, &[(w, &y)], &tx, m, l)
                        .unwrap()
                });
                let raw = y.raw_bytes();
                for (r, expected) in m1_str[..m].iter().enumerate() {
                    let off = r * y_stride * 4;
                    assert_eq!(
                        &raw[off..off + w.rows * 4],
                        expected.as_slice(),
                        "strided K={cols} N={} pad={pad} m={m} r={r} != m=1",
                        w.rows
                    );
                }
            }
        }

        // 4. Standard, R2, and WideVerify modes via gemv_dispatch.
        if cols == 1024 && cmat_q8_0_f32_enabled() {
            let w_wide = &ws[2]; // 1024 x 1024
            let w_512 = &ws[1]; // 512 x 1024
            let w_narrow = &ws[0]; // 257 x 1024
            let l = GemvLayout {
                x_group: w_wide.rows,
                x_row_stride: cols,
                y_row_stride: 0,
            };
            for (mode, mode_name) in [
                (GemvMode::Standard, "standard"),
                (GemvMode::R2, "r2"),
                (GemvMode::WideVerify, "wide_verify"),
            ] {
                let Some(min_m) = cmat_q8_0_f32_min_m(mode) else {
                    continue;
                };
                assert_eq!(mode.max_rows_for(&ctx, w_wide), GEMV_MAX_ROWS_VERIFY);
                let expect_512 = if mode == GemvMode::WideVerify
                    || cmat_q8_0_f32_min_rows() <= 512
                {
                    GEMV_MAX_ROWS_VERIFY
                } else {
                    GEMV_MAX_ROWS_WIDE
                };
                assert_eq!(
                    mode.max_rows_for(&ctx, w_512),
                    expect_512,
                    "mode={mode_name} max_rows_for(512)"
                );
                for &m in &ms {
                    if m < min_m {
                        continue;
                    }
                    let tx = tensor(&ctx, &x_all[..m * cols]);
                    let y = out(m * w_wide.rows);
                    run(&ctx, |p| {
                        gemv_dispatch(&ctx, p, &[(w_wide, &y)], &tx, m, l, mode)
                            .unwrap()
                    });
                    let raw = y.raw_bytes();
                    for (r, expected) in ref_bytes[2][..m].iter().enumerate() {
                        let off = r * w_wide.rows * 4;
                        assert_eq!(
                            &raw[off..off + w_wide.rows * 4],
                            expected.as_slice(),
                            "mode={mode_name} m={m} r={r} != cmat_q8_0_f32"
                        );
                    }
                }
            }
            // Cross-threshold Standard grouping (257 scalar + 1024 cmat_q8_0_f32).
            for m in [1usize, 4, 9, 12] {
                let tx = tensor(&ctx, &x_all[..m * cols]);
                let yn_g = out(m * w_narrow.rows);
                let yw_g = out(m * w_wide.rows);
                let yn_s = out(m * w_narrow.rows);
                let yw_s = out(m * w_wide.rows);
                run(&ctx, |p| {
                    GemvMode::Standard
                        .sets_chunked(
                            &ctx,
                            p,
                            &[(w_narrow, &yn_g), (w_wide, &yw_g)],
                            &tx,
                            m,
                        )
                        .unwrap();
                    GemvMode::Standard
                        .sets_chunked(&ctx, p, &[(w_narrow, &yn_s)], &tx, m)
                        .unwrap();
                    GemvMode::Standard
                        .sets_chunked(&ctx, p, &[(w_wide, &yw_s)], &tx, m)
                        .unwrap();
                });
                assert_eq!(
                    yn_g.raw_bytes(),
                    yn_s.raw_bytes(),
                    "narrow grouped != sep m={m}"
                );
                assert_eq!(
                    yw_g.raw_bytes(),
                    yw_s.raw_bytes(),
                    "wide grouped != sep m={m}"
                );
            }
        }
    }

    // 5. Upfront validation rejects mismatched/invalid later sets with no partial write.
    let cols = 256usize;
    let rows = 1024usize;
    let w_q8 = QWeight::from_bytes(
        &ctx,
        &random_blocks(&mut rng, GgmlType::Q8_0, rows * cols),
        GgmlType::Q8_0,
        cols,
        rows,
    )
    .unwrap();
    let w_q4 = QWeight::from_bytes(
        &ctx,
        &random_blocks(&mut rng, GgmlType::Q4K, rows * cols),
        GgmlType::Q4K,
        cols,
        rows,
    )
    .unwrap();
    let sentinel = vec![UNWRITTEN; 4 * rows];
    let x_f32 = tensor(&ctx, &f32s(&mut rng, 4 * cols, -1.0, 1.0));
    let y0 = tensor(&ctx, &sentinel);
    let y1 = tensor(&ctx, &sentinel);
    let mut err_seen = false;
    run(&ctx, |p| {
        err_seen =
            gemv_cmat_q8_0_f32_sets(&ctx, p, &[(&w_q8, &y0), (&w_q4, &y1)], &x_f32, 4)
                .is_err();
    });
    assert!(err_seen, "expected type mismatch error in gemv_cmat_q8_0_f32_sets");
    assert_eq!(y0.to_f32().unwrap(), sentinel, "partial dispatch wrote y0");
}

/// Interleaved timing probe comparing scalar (`r1`/`r4`/`r2`), BF16
/// `glm53_cmat_q8_0_n16_sk4`, PR #213 `glm53_cmat_q8_0_ozaki_n16_sk8_f16`, and
/// `glm53_cmat_q8_0_f32_n16_{sk4,sk8}` across representative `deepseek4`,
/// `qwen36`, and `glm53` shapes (`m = 1, 4, 8, 16`).
#[test]
#[ignore = "timing only"]
fn gemv_cmat_q8_0_f32_timing() {
    let ctx = ctx();
    if !cfg!(target_os = "linux")
        || !ctx.matrix_units()
        || ctx.max_workgroup_invocations() < 256
    {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0xF320_7141);
    let repeat = 6usize;
    let ms = [1usize, 4, 5, 8, 16];
    let shapes: &[(&str, usize, usize, bool)] = &[
        ("ds4_q_b_32768x1024", 32768, 1024, true),
        ("ds4_q_b_4096x1024", 4096, 1024, true),
        ("ds4_kv_a_576x4096", 576, 4096, false),
        ("narrow_512x4096", 512, 4096, false),
        ("narrow_512x2048", 512, 2048, false),
        ("attn_4096x2048", 4096, 2048, false),
        ("ffn_16384x4096", 16384, 4096, false),
        ("down_6656x19968", 6656, 19968, false),
    ];

    for &(label, rows, cols, is_r2) in shapes {
        let raw = random_blocks(&mut rng, GgmlType::Q8_0, 64 * cols).repeat(rows / 64);
        let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, cols, rows).unwrap();
        let x = tensor(&ctx, &f32s(&mut rng, 16 * cols, -1.0, 1.0));
        let y = zeros(&ctx, 16 * rows);
        let l = GemvLayout { x_group: rows, x_row_stride: cols, y_row_stride: 0 };
        let bytes = (rows * w.row_bytes) as f64;

        for &m in &ms {
            let mut best = [f64::MAX; 5]; // [replaced_scalar, bf16_sk4, oz_sk8, f32_sk4, f32_sk8]
            for _round in 0..4 {
                for (mode_idx, best_time) in best.iter_mut().enumerate() {
                    let pass = ctx.begin().unwrap();
                    for _ in 0..repeat {
                        match mode_idx {
                            0 => {
                                // Time the actual scalar path replaced on M5:
                                // `gemv_r2_name` for R2 (two 8-row chunks at m=16)
                                // and `gemv_name(Q8_0, m)` for Standard (two 8-row
                                // chunks at m=16).
                                let chunk_m = m.min(8);
                                let chunks = m.div_ceil(8);
                                let (name, rpt, tg) = if is_r2 {
                                    (gemv_r2_name(chunk_m).unwrap(), 16usize, 256usize)
                                } else {
                                    (
                                        gemv_name(GgmlType::Q8_0, chunk_m).unwrap(),
                                        8usize,
                                        256usize,
                                    )
                                };
                                let p = ctx
                                    .pipeline(name, SOURCE, MslVersion::V3_1)
                                    .unwrap();
                                for c in 0..chunks {
                                    let x_chunk = x
                                        .view(c * chunk_m * cols, &[chunk_m * cols])
                                        .unwrap();
                                    let y_chunk = y
                                        .view(c * chunk_m * rows, &[chunk_m * rows])
                                        .unwrap();
                                    let mut bindings = [x_chunk.binding(); 9];
                                    bindings[1] = w.t.binding();
                                    bindings[5] = y_chunk.binding();
                                    pass.dispatch_at(
                                        &p,
                                        &bindings,
                                        &[
                                            &u32_bytes(cols),
                                            &u32_bytes(chunk_m),
                                            &u32_bytes(w.row_bytes),
                                            &u32_bytes(rows),
                                            &u32_bytes(0),
                                            &u32_bytes(0),
                                            &u32_bytes(0),
                                            &u32_bytes(rows),
                                            &u32_bytes(cols),
                                            &u32_bytes(0),
                                        ],
                                        Grid::Threadgroups {
                                            groups: (rows.div_ceil(rpt), 1, 1),
                                            threadgroup: (tg, 1, 1),
                                        },
                                    )
                                    .unwrap();
                                }
                            }
                            1 => {
                                gemv_cmat_q8_0_sets(&ctx, &pass, &[(&w, &y)], &x, m)
                                    .unwrap();
                            }
                            2 => {
                                gemv_cmat_q8_0_ozaki_sets(
                                    &ctx,
                                    &pass,
                                    &[(&w, &y)],
                                    &x,
                                    m,
                                )
                                .unwrap();
                            }
                            3 => {
                                gemv_cmat_quant_group(
                                    &ctx,
                                    &pass,
                                    CmatKernel {
                                        name: "glm53_cmat_q8_0_f32_n16_sk4",
                                        rows_per_wg: 16,
                                        tg: 128,
                                    },
                                    &[(&w, &y)],
                                    &x,
                                    m,
                                    l,
                                )
                                .unwrap();
                            }
                            _ => {
                                gemv_cmat_quant_group(
                                    &ctx,
                                    &pass,
                                    CmatKernel {
                                        name: "glm53_cmat_q8_0_f32_n16_sk8",
                                        rows_per_wg: 16,
                                        tg: 256,
                                    },
                                    &[(&w, &y)],
                                    &x,
                                    m,
                                    l,
                                )
                                .unwrap();
                            }
                        }
                    }
                    let t = std::time::Instant::now();
                    pass.commit_wait().unwrap();
                    *best_time = best_time.min(t.elapsed().as_secs_f64());
                }
            }
            let mode_us: [f64; 5] = std::array::from_fn(|i| {
                if best[i] < f64::MAX { best[i] / repeat as f64 * 1e6 } else { 0.0 }
            });
            let bw = |us: f64| if us > 0.0 { bytes / (us * 1e3) } else { 0.0 };
            eprintln!(
                "{label:<18} m={m:>2} | scalar={:6.1}us ({:5.0}GB/s) | bf16_sk4={:6.1}us ({:5.0}) | oz_sk8={:6.1}us ({:5.0}) | f32_sk4={:6.1}us ({:5.0}) | f32_sk8={:6.1}us ({:5.0})",
                mode_us[0],
                bw(mode_us[0]),
                mode_us[1],
                bw(mode_us[1]),
                mode_us[2],
                bw(mode_us[2]),
                mode_us[3],
                bw(mode_us[3]),
                mode_us[4],
                bw(mode_us[4]),
            );
        }
    }
}

/// Verifies `cmat_q8_0_f32` (`sk8`) on DeepSeek-V4 `kv_a` (`576x4096`) and
/// `512x2048` shapes: CPU F32 parity, bit-exact `raw_bytes` invariance across
/// `m = 1, 5, 8, 16`, and `Standard` / `R2` `max_rows_for` matching
/// `LILY_GLM53_CMAT_Q8_MIN_ROWS` (default `512`).
#[test]
fn cmat_q8_0_f32_ds4_kv_a_576x4096_matches_cpu_and_is_row_invariant() {
    let ctx = ctx();
    if !cfg!(target_os = "linux")
        || !ctx.matrix_units()
        || ctx.max_workgroup_invocations() < 256
    {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x5760_4096);
    for (rows, cols) in [(512usize, 2048usize), (576usize, 4096usize)] {
        assert_eq!(
            cmat_q8_0_f32_variant(rows, cols).name,
            "glm53_cmat_q8_0_f32_n16_sk8"
        );
        let raw = random_blocks(&mut rng, GgmlType::Q8_0, rows * cols);
        let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, cols, rows).unwrap();
        let cpu = mat(GgmlType::Q8_0, &raw, rows, cols);
        if cmat_q8_0_f32_min_rows() <= rows {
            if cmat_q8_0_f32_min_m(GemvMode::Standard).is_some() {
                assert_eq!(
                    GemvMode::Standard.max_rows_for(&ctx, &w),
                    GEMV_MAX_ROWS_VERIFY
                );
            }
            if cmat_q8_0_f32_min_m(GemvMode::R2).is_some() {
                assert_eq!(GemvMode::R2.max_rows_for(&ctx, &w), GEMV_MAX_ROWS_VERIFY);
            }
        }
        let x_all = f32s(&mut rng, GEMV_MAX_ROWS_VERIFY * cols, -1.0, 1.0);
        let mut m1_bytes: Vec<Vec<u8>> = Vec::with_capacity(GEMV_MAX_ROWS_VERIFY);
        for r in 0..GEMV_MAX_ROWS_VERIFY {
            let tx = tensor(&ctx, &x_all[r * cols..(r + 1) * cols]);
            let y = zeros(&ctx, rows);
            run(&ctx, |p| {
                gemv_cmat_q8_0_f32_sets(&ctx, p, &[(&w, &y)], &tx, 1).unwrap()
            });
            let got = y.to_f32().unwrap();
            let want = cpu.mv(&x_all[r * cols..(r + 1) * cols]);
            assert_close(&got, &want, 2e-4, 1e-5);
            m1_bytes.push(y.raw_bytes().to_vec());
        }
        for m in [5usize, 8, 16] {
            let tx = tensor(&ctx, &x_all[..m * cols]);
            let y = zeros(&ctx, m * rows);
            run(&ctx, |p| {
                gemv_cmat_q8_0_f32_sets(&ctx, p, &[(&w, &y)], &tx, m).unwrap()
            });
            let raw_out = y.raw_bytes();
            for (r, want) in m1_bytes.iter().enumerate().take(m) {
                let off = r * rows * 4;
                assert_eq!(
                    &raw_out[off..off + rows * 4],
                    want.as_slice(),
                    "cmat_q8_0_f32 {rows}x{cols} m={m} r={r} raw_bytes != m=1"
                );
            }
            if cmat_q8_0_f32_min_m(GemvMode::Standard).is_some_and(|mm| m >= mm)
                && cmat_q8_0_f32_min_rows() <= rows
            {
                let y_disp = zeros(&ctx, m * rows);
                run(&ctx, |p| {
                    GemvMode::Standard
                        .sets_chunked(&ctx, p, &[(&w, &y_disp)], &tx, m)
                        .unwrap()
                });
                assert_eq!(
                    y_disp.raw_bytes(),
                    raw_out,
                    "Standard dispatch {rows}x{cols} m={m} != cmat_q8_0_f32"
                );
            }
        }
    }
}

/// Short prompt / continuation batches (`gemv_limit = 8`, `len = 12, 16`) in
/// `ProjectionRows::project` on Linux matrix-unit GPUs route `Q4_K`/`Q5_K`/
/// `Q6_K` to `raw` cmat, `Q8_0` (`512..1023` rows) to `cmat_q8_0_f32`, `Q8_0`
/// (`>= 1024` rows) to legacy BF16 `cmat_q8_0`, and keep narrow weights on
/// `gemm_bx` / `gemm` with bit-identical grouped vs standalone outputs.
#[test]
fn projection_short_prompt_routes_to_cmat_raw_and_q8_f32() {
    use crate::kernels::projection::ProjectionRows;
    use GgmlType::{Q4K, Q5K, Q6K, Q8_0};

    let ctx = ctx();
    if !cfg!(target_os = "linux")
        || !ctx.matrix_units()
        || ctx.max_workgroup_invocations() < 256
    {
        return;
    }
    let cols = 1024usize;
    let mut rng = StdRng::seed_from_u64(0x6A00_0016);
    let specs = [
        (Q4K, 512usize),
        (Q5K, 512usize),
        (Q6K, 512usize),
        (Q8_0, 576usize),
        (Q8_0, 1024usize),
        (Q4K, 256usize), // narrow fallback
    ];
    let mut weights = Vec::with_capacity(specs.len());
    for &(ty, rows) in &specs {
        let raw = random_blocks(&mut rng, ty, rows * cols);
        let w = QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap();
        let cpu = mat(ty, &raw, rows, cols);
        let cpu_bf16 = bf16_mat(ty, &raw, rows, cols);
        weights.push((w, cpu, cpu_bf16));
    }

    for m in [12usize, 16] {
        let x = f32s(&mut rng, m * cols, -1.0, 1.0);
        let x_bf16: Vec<f32> =
            x.iter().map(|&v| half::bf16::from_f32(v).to_f32()).collect();
        let tx = tensor(&ctx, &x);
        let xb = Tensor::zeros(&ctx, &[m * cols], DType::BF16).unwrap();

        let expect_path = |w: &QWeight| match (w.ty, w.rows) {
            (Q4K, 512) if cmat_q4_k_dispatch_enabled() => {
                Some(CmatQuantPath::Q4KLegacy)
            }
            (Q5K, 512) if cmat_q5_k_raw_mode() != CmatKquantRawMode::Off => {
                Some(CmatQuantPath::Q5KRaw)
            }
            (Q6K, 512) if cmat_q6_k_raw_mode() != CmatKquantRawMode::Off => {
                Some(CmatQuantPath::Q6KRaw)
            }
            (Q8_0, 576)
                if cmat_q8_0_dispatch_enabled()
                    && cmat_q8_0_f32_mode() != CmatQ8F32Mode::Off
                    && cmat_q8_0_f32_min_rows() <= 576 =>
            {
                Some(CmatQuantPath::Q8_0F32)
            }
            (Q8_0, 1024) if cmat_q8_0_dispatch_enabled() => {
                Some(CmatQuantPath::Q8_0Legacy)
            }
            _ => None,
        };
        for (w, _, _) in &weights {
            assert_eq!(
                cmat_quant_path(&ctx, w, &tx, m),
                expect_path(w),
                "unexpected path for {:?} {}x{} m={m}",
                w.ty,
                w.rows,
                w.cols
            );
        }

        let ys_proj: Vec<Tensor> =
            weights.iter().map(|(w, _, _)| zeros(&ctx, m * w.rows)).collect();
        let ys_ref: Vec<Tensor> =
            weights.iter().map(|(w, _, _)| zeros(&ctx, m * w.rows)).collect();
        let sets: Vec<(&QWeight, &Tensor)> =
            weights.iter().map(|(w, _, _)| w).zip(&ys_proj).collect();

        let plan = ProjectionRows { len: m, gemv_limit: 8 };
        run(&ctx, |p| {
            let prep = plan.prepare(&ctx, p, &tx, cols, &xb).unwrap();
            assert!(prep.is_some());
            plan.project(&ctx, p, &sets, &tx, prep, GemvMode::Standard).unwrap();
            for ((w, _, _), yr) in weights.iter().zip(&ys_ref) {
                if let Some(path) = expect_path(w) {
                    path.dispatch(&ctx, p, &[(w, yr)], &tx, m).unwrap();
                } else if let Some(b) = prep
                    && gemm_bx_takes(w)
                {
                    gemm_bx(&ctx, p, w, b, yr, m).unwrap();
                } else {
                    gemm(&ctx, p, w, &tx, yr, m).unwrap();
                }
            }
        });

        for (((w, cpu, cpu_bf16), yp), yr) in weights.iter().zip(&ys_proj).zip(&ys_ref)
        {
            assert_eq!(
                yp.raw_bytes(),
                yr.raw_bytes(),
                "ProjectionRows short-prompt {:?} {}x{} m={m} != standalone",
                w.ty,
                w.rows,
                w.cols
            );
            let got = yp.to_f32().unwrap();
            match expect_path(w) {
                Some(CmatQuantPath::Q8_0F32) => {
                    let want: Vec<f32> =
                        x.chunks_exact(cols).flat_map(|row| cpu.mv(row)).collect();
                    assert_close(&got, &want, 2e-4, 1e-5);
                }
                Some(CmatQuantPath::Q8_0Legacy) | Some(CmatQuantPath::Q4KLegacy) => {
                    let want: Vec<f32> = x_bf16
                        .chunks_exact(cols)
                        .flat_map(|row| cpu_bf16.mv(row))
                        .collect();
                    assert_close(&got, &want, 1e-3, 1e-3);
                }
                Some(_) => {
                    let want: Vec<f32> =
                        x_bf16.chunks_exact(cols).flat_map(|row| cpu.mv(row)).collect();
                    assert_close(&got, &want, 2e-2, 2e-2);
                }
                None => {
                    let want: Vec<f32> = x_bf16
                        .chunks_exact(cols)
                        .flat_map(|row| cpu_bf16.mv(row))
                        .collect();
                    assert_close(&got, &want, 5e-3, 5e-3);
                }
            }
        }
    }
}

/// Single-MMA raw-integer BF16 cooperative-matrix K-quant GEMV
/// (`glm53_cmat_{q4_k,q5_k,q6_k}_raw_n16_{sk4,sk8}`): covers CPU parity,
/// strict `raw_bytes` invariance across `m = 1..=16`, mixed `sk4 + sk8` 4-set
/// grouped-vs-standalone bit-exactness, strided X/Y (aligned `vec4` and scalar
/// stores), `Standard` dispatch routing (`m < min_m` scalar match), and upfront
/// validation rejection with no partial writes.
#[test]
fn gemv_cmat_kquant_raw_matches_cpu_and_is_row_invariant_m1_to_m16() {
    let ctx = ctx();
    if !cfg!(target_os = "linux")
        || !ctx.matrix_units()
        || ctx.max_workgroup_invocations() < 256
    {
        return;
    }
    const UNWRITTEN: f32 = 1234.5;
    const TAIL: usize = 32;
    let out = |n: usize| tensor(&ctx, &vec![UNWRITTEN; n + TAIL]);
    let mut rng = StdRng::seed_from_u64(0xB16F_0456);

    // Variant selection must depend strictly on each weight's own `(ty, cols)`.
    assert_eq!(
        cmat_kquant_raw_variant(GgmlType::Q4K, 1024, 256).name,
        "glm53_cmat_q4_k_raw_n16_sk4"
    );
    assert_eq!(
        cmat_kquant_raw_variant(GgmlType::Q4K, 1024, 2048).name,
        "glm53_cmat_q4_k_raw_n16_sk8"
    );
    assert_eq!(
        cmat_kquant_raw_variant(GgmlType::Q5K, 1024, 256).name,
        "glm53_cmat_q5_k_raw_n16_sk4"
    );
    assert_eq!(
        cmat_kquant_raw_variant(GgmlType::Q5K, 2816, 2816).name,
        "glm53_cmat_q5_k_raw_n16_sk8"
    );
    assert_eq!(
        cmat_kquant_raw_variant(GgmlType::Q6K, 512, 256).name,
        "glm53_cmat_q6_k_raw_n16_sk4"
    );
    assert_eq!(
        cmat_kquant_raw_variant(GgmlType::Q6K, 15360, 5120).name,
        "glm53_cmat_q6_k_raw_n16_sk8"
    );
    assert_eq!(
        cmat_kquant_raw_variant(GgmlType::Q6K, 32768, 2816).name,
        "glm53_cmat_q6_k_raw_n16_sk8"
    );

    let ms = [1usize, 2, 4, 5, 8, 9, 12, 16];
    let call_raw = |p: &ComputePass<'_>,
                    ty: GgmlType,
                    sets: &[(&QWeight, &Tensor)],
                    tx: &Tensor,
                    m: usize| match ty {
        GgmlType::Q4K => gemv_cmat_q4_k_raw_sets(&ctx, p, sets, tx, m).unwrap(),
        GgmlType::Q5K => gemv_cmat_q5_k_raw_sets(&ctx, p, sets, tx, m).unwrap(),
        GgmlType::Q6K => gemv_cmat_q6_k_raw_sets(&ctx, p, sets, tx, m).unwrap(),
        _ => unreachable!(),
    };
    let call_raw_layout = |p: &ComputePass<'_>,
                           ty: GgmlType,
                           sets: &[(&QWeight, &Tensor)],
                           tx: &Tensor,
                           m: usize,
                           l: GemvLayout| match ty {
        GgmlType::Q4K => {
            gemv_cmat_q4_k_raw_sets_with_layout(&ctx, p, sets, tx, m, l).unwrap()
        }
        GgmlType::Q5K => {
            gemv_cmat_q5_k_raw_sets_with_layout(&ctx, p, sets, tx, m, l).unwrap()
        }
        GgmlType::Q6K => {
            gemv_cmat_q6_k_raw_sets_with_layout(&ctx, p, sets, tx, m, l).unwrap()
        }
        _ => unreachable!(),
    };

    // Reference matching the kernel's exact arithmetic:
    // - Q6_K: `W * bf16(x)`
    // - Q4_K / Q5_K: `sum(a * q * bf16(x)) - sum(b * x)` = `W * bf16(x) + W_min * (x - bf16(x))`
    //   where `W_min` decodes each block with its code bytes zeroed (`-b` per element).
    let make_min_mat =
        |ty: GgmlType, raw: &[u8], rows: usize, cols: usize| -> Option<r::Mat> {
            let block_bytes = match ty {
                GgmlType::Q4K => 144usize,
                GgmlType::Q5K => 176usize,
                _ => return None,
            };
            let mut zeroed = raw.to_vec();
            for blk in zeroed.chunks_exact_mut(block_bytes) {
                blk[16..].fill(0);
            }
            Some(mat(ty, &zeroed, rows, cols))
        };
    let kernel_ref_mv =
        |cpu: &r::Mat, cpu_min: Option<&r::Mat>, x: &[f32]| -> Vec<f32> {
            let x_bf16: Vec<f32> =
                x.iter().map(|&v| half::bf16::from_f32(v).to_f32()).collect();
            let mut out = cpu.mv(&x_bf16);
            if let Some(cmin) = cpu_min {
                let x_delta: Vec<f32> =
                    x.iter().zip(&x_bf16).map(|(&a, &b)| a - b).collect();
                let corr = cmin.mv(&x_delta);
                for (o, c) in out.iter_mut().zip(&corr) {
                    *o += *c;
                }
            }
            out
        };

    for ty in [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K] {
        let ks: &[usize] = if ty == GgmlType::Q5K {
            &[256, 512, 2048, 2816]
        } else {
            &[256, 512, 2048]
        };
        let row_list = [512usize, 513, 1024, 1025];

        for &cols in ks {
            let mut ws = Vec::with_capacity(row_list.len());
            let mut cpus = Vec::with_capacity(row_list.len());
            let mut cpu_mins = Vec::with_capacity(row_list.len());
            for &rows in &row_list {
                let raw = random_blocks(&mut rng, ty, rows * cols);
                cpus.push(mat(ty, &raw, rows, cols));
                cpu_mins.push(make_min_mat(ty, &raw, rows, cols));
                ws.push(QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap());
            }
            let x_all = f32s(&mut rng, GEMV_MAX_ROWS_VERIFY * cols, -1.5, 1.5);

            // 1. Standalone 1-set exact kernel-arithmetic CPU parity + strict raw_bytes invariance.
            let mut ref_bytes: Vec<Vec<Vec<u8>>> =
                vec![Vec::with_capacity(GEMV_MAX_ROWS_VERIFY); ws.len()];
            for (s, (w, (cpu, cpu_min))) in
                ws.iter().zip(cpus.iter().zip(&cpu_mins)).enumerate()
            {
                for r in 0..GEMV_MAX_ROWS_VERIFY {
                    let tx = tensor(&ctx, &x_all[r * cols..(r + 1) * cols]);
                    let y = out(w.rows);
                    run(&ctx, |p| call_raw(p, ty, &[(w, &y)], &tx, 1));
                    let got = y.to_f32().unwrap();
                    let mut want = kernel_ref_mv(
                        cpu,
                        cpu_min.as_ref(),
                        &x_all[r * cols..(r + 1) * cols],
                    );
                    want.resize(w.rows + TAIL, UNWRITTEN);
                    assert!(
                        got.iter().all(|v| v.is_finite()),
                        "{ty:?} K={cols} N={} r={r} produced non-finite output",
                        w.rows
                    );
                    assert_close(&got, &want, 2e-3, 1e-3);
                    ref_bytes[s].push(y.raw_bytes()[..w.rows * 4].to_vec());
                }
                for &m in &ms[1..] {
                    let tx = tensor(&ctx, &x_all[..m * cols]);
                    let y = out(m * w.rows);
                    run(&ctx, |p| call_raw(p, ty, &[(w, &y)], &tx, m));
                    let raw = y.raw_bytes();
                    for (r, expected_row) in ref_bytes[s].iter().enumerate().take(m) {
                        let off = r * w.rows * 4;
                        assert_eq!(
                            &raw[off..off + w.rows * 4],
                            expected_row.as_slice(),
                            "{ty:?} K={cols} N={} m={m} r={r} raw_bytes != m=1",
                            w.rows
                        );
                    }
                }
            }

            // 2. 4-set (sk8 + sk8 + sk4 + sk4) grouped == standalone bit-exact.
            let m = 12usize;
            let tx = tensor(&ctx, &x_all[..m * cols]);
            let ys_grp: Vec<Tensor> = ws.iter().map(|w| out(m * w.rows)).collect();
            let ys_sep: Vec<Tensor> = ws.iter().map(|w| out(m * w.rows)).collect();
            let pairs: Vec<(&QWeight, &Tensor)> = ws.iter().zip(&ys_grp).collect();
            run(&ctx, |p| {
                call_raw(p, ty, &pairs, &tx, m);
                for (w, y) in ws.iter().zip(&ys_sep) {
                    call_raw(p, ty, &[(w, y)], &tx, m);
                }
            });
            for (s, (w, (yg, ys))) in
                ws.iter().zip(ys_grp.iter().zip(&ys_sep)).enumerate()
            {
                let gb = yg.raw_bytes();
                let sb = ys.raw_bytes();
                assert_eq!(
                    gb, sb,
                    "{ty:?} K={cols} mixed 4-set {s} grouped != standalone"
                );
                for (r, expected_row) in ref_bytes[s].iter().enumerate().take(m) {
                    let off = r * w.rows * 4;
                    assert_eq!(
                        &gb[off..off + w.rows * 4],
                        expected_row.as_slice(),
                        "{ty:?} K={cols} mixed 4-set {s} r={r} != m=1"
                    );
                }
            }

            // 3. Strided X (cols + 4) and Y (aligned vec4 pad=4 and scalar pad=7).
            for (idx, pad) in [(0usize, 4usize), (2, 4), (3, 7)] {
                let (w, cpu, cpu_min) = (&ws[idx], &cpus[idx], cpu_mins[idx].as_ref());
                let x_stride = cols + 4;
                let y_stride = w.rows + pad;
                let l = GemvLayout {
                    x_group: w.rows,
                    x_row_stride: x_stride,
                    y_row_stride: y_stride,
                };
                let x_str = f32s(&mut rng, 15 * x_stride + cols, -1.0, 1.0);
                let mut m1_str: Vec<Vec<u8>> = Vec::with_capacity(GEMV_MAX_ROWS_VERIFY);
                for r in 0..GEMV_MAX_ROWS_VERIFY {
                    let tx = tensor(&ctx, &x_str[r * x_stride..r * x_stride + cols]);
                    let y = out(w.rows);
                    let l1 = GemvLayout {
                        x_group: w.rows,
                        x_row_stride: cols,
                        y_row_stride: 0,
                    };
                    run(&ctx, |p| call_raw_layout(p, ty, &[(w, &y)], &tx, 1, l1));
                    let got = y.to_f32().unwrap();
                    let mut want = kernel_ref_mv(
                        cpu,
                        cpu_min,
                        &x_str[r * x_stride..r * x_stride + cols],
                    );
                    want.resize(w.rows + TAIL, UNWRITTEN);
                    assert_close(&got, &want, 2e-3, 1e-3);
                    m1_str.push(y.raw_bytes()[..w.rows * 4].to_vec());
                }
                for m in [5usize, 12, 16] {
                    let tx = tensor(&ctx, &x_str[..(m - 1) * x_stride + cols]);
                    let y = out((m - 1) * y_stride + w.rows);
                    run(&ctx, |p| call_raw_layout(p, ty, &[(w, &y)], &tx, m, l));
                    let raw = y.raw_bytes();
                    for (r, expected_row) in m1_str.iter().enumerate().take(m) {
                        let off = r * y_stride * 4;
                        assert_eq!(
                            &raw[off..off + w.rows * 4],
                            expected_row.as_slice(),
                            "{ty:?} K={cols} N={} pad={pad} m={m} r={r} strided != m=1",
                            w.rows
                        );
                    }
                }
            }

            // 4. Standard dispatch routing + m < min_m scalar match.
            if cols == 2048 {
                let w = &ws[2]; // N = 1024 (sk4)
                let Some(min_m) = cmat_kquant_raw_min_m(ty, GemvMode::Standard) else {
                    continue;
                };
                assert_eq!(
                    GemvMode::Standard.max_rows_for(&ctx, w),
                    GEMV_MAX_ROWS_VERIFY
                );
                for m in [min_m, 9, 12, 16] {
                    let tx = tensor(&ctx, &x_all[..m * cols]);
                    let y = out(m * w.rows);
                    run(&ctx, |p| gemv(&ctx, p, w, &tx, &y, m).unwrap());
                    let raw = y.raw_bytes();
                    for (r, expected_row) in ref_bytes[2].iter().enumerate().take(m) {
                        let off = r * w.rows * 4;
                        assert_eq!(
                            &raw[off..off + w.rows * 4],
                            expected_row.as_slice(),
                            "{ty:?} Standard gemv m={m} r={r} != cmat_raw"
                        );
                    }
                }
                if min_m > 1 {
                    let m_lo = min_m - 1;
                    let tx = tensor(&ctx, &x_all[..m_lo * cols]);
                    let y_gemv = out(m_lo * w.rows);
                    let y_scalar = out(m_lo * w.rows);
                    let (sname, rpt, tg) = match ty {
                        GgmlType::Q4K if g16_wide_enabled() => {
                            let names = [
                                "g16_gemv_q4_k_r4_m1",
                                "g16_gemv_q4_k_r4_m2",
                                "g16_gemv_q4_k_r4_m3",
                                "g16_gemv_q4_k_r4_m4",
                                "g16_gemv_q4_k_r4_m5",
                                "g16_gemv_q4_k_r4_m6",
                                "g16_gemv_q4_k_r4_m7",
                                "g16_gemv_q4_k_r4_m8",
                            ];
                            (names[m_lo.min(8) - 1], 16usize, 32usize)
                        }
                        _ => (gemv_name(ty, m_lo.min(8)).unwrap(), 8usize, 256usize),
                    };
                    let l_def = GemvLayout {
                        x_group: w.rows,
                        x_row_stride: cols,
                        y_row_stride: 0,
                    };
                    run(&ctx, |p| {
                        gemv(&ctx, p, w, &tx, &y_gemv, m_lo).unwrap();
                        if m_lo <= 8 {
                            let pipe =
                                ctx.pipeline(sname, SOURCE, MslVersion::V3_1).unwrap();
                            let mut bindings = [tx.binding(); 9];
                            bindings[1] = w.t.binding();
                            bindings[5] = y_scalar.binding();
                            p.dispatch_at(
                                &pipe,
                                &bindings,
                                &[
                                    &u32_bytes(cols),
                                    &u32_bytes(m_lo),
                                    &u32_bytes(w.row_bytes),
                                    &u32_bytes(w.rows),
                                    &u32_bytes(0),
                                    &u32_bytes(0),
                                    &u32_bytes(0),
                                    &u32_bytes(l_def.x_group),
                                    &u32_bytes(l_def.x_row_stride),
                                    &u32_bytes(0),
                                ],
                                Grid::Threadgroups {
                                    groups: (w.rows.div_ceil(rpt), 1, 1),
                                    threadgroup: (tg, 1, 1),
                                },
                            )
                            .unwrap();
                        }
                    });
                    if m_lo <= 8 {
                        assert_eq!(
                            y_gemv.raw_bytes(),
                            y_scalar.raw_bytes(),
                            "{ty:?} Standard gemv m={m_lo} (< min_m={min_m}) != scalar"
                        );
                    }
                }
                if ty == GgmlType::Q5K {
                    let tx = tensor(&ctx, &x_all[..min_m * cols]);
                    let y_dummy = out(w.rows);
                    let expected = matches!(
                        cmat_q5_k_raw_mode(),
                        CmatKquantRawMode::M8
                            | CmatKquantRawMode::M5
                            | CmatKquantRawMode::M3
                            | CmatKquantRawMode::All
                    );
                    assert_eq!(
                        cmat_q5_k_raw_takes(&ctx, &[(w, &y_dummy)], &tx, min_m),
                        expected
                    );
                    if min_m > 1 {
                        assert!(!cmat_q5_k_raw_takes(
                            &ctx,
                            &[(w, &y_dummy)],
                            &tx,
                            min_m - 1
                        ));
                    }
                }
                // Mixed group: eligible (N >= 512) + ineligible (N = 256 < 512)
                // through `gemv_sets` at m = 12 exercises `dispatch_remaining_sets`
                // chunk-to-8 fallback for Q4_K, Q5_K, and Q6_K.
                let raw_small = random_blocks(&mut rng, ty, 256 * cols);
                let cpu_small = mat(ty, &raw_small, 256, cols);
                let w_small =
                    QWeight::from_bytes(&ctx, &raw_small, ty, cols, 256).unwrap();
                let m_mix = 12usize;
                let tx_mix = tensor(&ctx, &x_all[..m_mix * cols]);
                let y_elig = out(m_mix * w.rows);
                let y_inelig = out(m_mix * w_small.rows);
                run(&ctx, |p| {
                    gemv_sets(
                        &ctx,
                        p,
                        &[(w, &y_elig), (&w_small, &y_inelig)],
                        &tx_mix,
                        m_mix,
                    )
                    .unwrap();
                });
                let raw_elig = y_elig.raw_bytes();
                for (r, expected_row) in ref_bytes[2].iter().enumerate().take(m_mix) {
                    let off = r * w.rows * 4;
                    assert_eq!(
                        &raw_elig[off..off + w.rows * 4],
                        expected_row.as_slice(),
                        "{ty:?} mixed-group eligible r={r} != cmat_raw"
                    );
                }
                let got_small = y_inelig.to_f32().unwrap();
                let mut want_small: Vec<f32> = (0..m_mix)
                    .flat_map(|r| cpu_small.mv(&x_all[r * cols..(r + 1) * cols]))
                    .collect();
                want_small.resize(m_mix * w_small.rows + TAIL, UNWRITTEN);
                assert_close(&got_small, &want_small, 1e-3, 1e-3);
            }
        }
    }

    // 5. Upfront validation rejection must leave output buffers untouched.
    let cols = 256usize;
    let raw_q4 = random_blocks(&mut rng, GgmlType::Q4K, 512 * cols);
    let raw_q5 = random_blocks(&mut rng, GgmlType::Q5K, 512 * cols);
    let raw_q6 = random_blocks(&mut rng, GgmlType::Q6K, 512 * cols);
    let w_q4 = QWeight::from_bytes(&ctx, &raw_q4, GgmlType::Q4K, cols, 512).unwrap();
    let w_q5 = QWeight::from_bytes(&ctx, &raw_q5, GgmlType::Q5K, cols, 512).unwrap();
    let w_q6 = QWeight::from_bytes(&ctx, &raw_q6, GgmlType::Q6K, cols, 512).unwrap();
    let x_f32 = tensor(&ctx, &f32s(&mut rng, 4 * cols, -1.0, 1.0));
    let y0 = out(4 * 512);
    let y1 = out(4 * 512);
    let before0 = y0.raw_bytes().to_vec();
    let before1 = y1.raw_bytes().to_vec();
    let mut err_seen = false;
    let pass = ctx.begin().unwrap();
    if gemv_cmat_q4_k_raw_sets(&ctx, &pass, &[(&w_q4, &y0), (&w_q5, &y1)], &x_f32, 4)
        .is_err()
    {
        err_seen = true;
    }
    pass.commit_wait().unwrap();
    assert!(err_seen, "expected type mismatch rejection in gemv_cmat_q4_k_raw_sets");
    assert_eq!(y0.raw_bytes(), before0.as_slice());
    assert_eq!(y1.raw_bytes(), before1.as_slice());

    // Bad y_row_stride (< rows) must fail without writing.
    let pass = ctx.begin().unwrap();
    let bad_l = GemvLayout { x_group: 512, x_row_stride: cols, y_row_stride: 256 };
    assert!(
        gemv_cmat_q6_k_raw_sets_with_layout(
            &ctx,
            &pass,
            &[(&w_q6, &y0)],
            &x_f32,
            4,
            bad_l
        )
        .is_err()
    );
    pass.commit_wait().unwrap();
    assert_eq!(y0.raw_bytes(), before0.as_slice());
}

/// Interleaved ABBA bandwidth probe for single-MMA raw-integer BF16 cmat
/// K-quant kernels (`Q4_K`, `Q5_K`, `Q6_K`) against their scalar, legacy BF16
/// cmat (`Q4_K`), and `q8x` (`Q5_K`) baselines.
#[test]
#[ignore = "timing only"]
fn gemv_cmat_kquant_raw_timing() {
    let ctx = ctx();
    if !cfg!(target_os = "linux")
        || !ctx.matrix_units()
        || ctx.max_workgroup_invocations() < 256
    {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0xB16F_7141);
    let repeat = 32usize;
    let rounds = 4usize;
    let ms = [1usize, 4, 5, 8, 16];

    let dispatch_scalar = |pass: &ComputePass<'_>,
                           ty: GgmlType,
                           w: &QWeight,
                           x: &Tensor,
                           y: &Tensor,
                           m: usize| {
        let cols = w.cols;
        let rows = w.rows;
        let chunk_m = m.min(8);
        let chunks = m.div_ceil(8);
        let (name, rpt, tg) = match ty {
            GgmlType::Q4K => {
                let names = [
                    "g16_gemv_q4_k_r4_m1",
                    "g16_gemv_q4_k_r4_m2",
                    "g16_gemv_q4_k_r4_m3",
                    "g16_gemv_q4_k_r4_m4",
                    "g16_gemv_q4_k_r4_m5",
                    "g16_gemv_q4_k_r4_m6",
                    "g16_gemv_q4_k_r4_m7",
                    "g16_gemv_q4_k_r4_m8",
                ];
                (names[chunk_m - 1], 16usize, 32usize)
            }
            _ => (gemv_name(ty, chunk_m).unwrap(), 8usize, 256usize),
        };
        let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1).unwrap();
        for c in 0..chunks {
            let xv = x.view(c * chunk_m * cols, &[chunk_m * cols]).unwrap();
            let yv = y.view(c * chunk_m * rows, &[chunk_m * rows]).unwrap();
            let mut bindings = [xv.binding(); 9];
            bindings[1] = w.t.binding();
            bindings[5] = yv.binding();
            pass.dispatch_at(
                &p,
                &bindings,
                &[
                    &u32_bytes(cols),
                    &u32_bytes(chunk_m),
                    &u32_bytes(w.row_bytes),
                    &u32_bytes(rows),
                    &u32_bytes(0),
                    &u32_bytes(0),
                    &u32_bytes(0),
                    &u32_bytes(rows),
                    &u32_bytes(cols),
                    &u32_bytes(0),
                ],
                Grid::Threadgroups {
                    groups: (rows.div_ceil(rpt), 1, 1),
                    threadgroup: (tg, 1, 1),
                },
            )
            .unwrap();
        }
    };

    // --- Q4_K: scalar vs bf16_sk4 vs raw_sk4 vs raw_sk8 ---
    let q4_shapes: &[(usize, usize)] = &[
        (5120, 5120),
        (15360, 5120),
        (5120, 17408),
        (1024, 5120),
        (512, 4096),
        (2048, 2048),
    ];
    for &(rows, cols) in q4_shapes {
        let base_rows = 64usize;
        let raw = random_blocks(&mut rng, GgmlType::Q4K, base_rows * cols)
            .repeat(rows / base_rows);
        let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Q4K, cols, rows).unwrap();
        let x = tensor(&ctx, &f32s(&mut rng, 16 * cols, -1.0, 1.0));
        let y = zeros(&ctx, 16 * rows);
        let l = GemvLayout { x_group: rows, x_row_stride: cols, y_row_stride: 0 };
        let bytes = (rows * w.row_bytes) as f64;
        for &m in &ms {
            let mut best = [f64::MAX; 4];
            for round in 0..rounds {
                let order: [usize; 4] =
                    if round & 1 == 0 { [0, 1, 2, 3] } else { [3, 2, 1, 0] };
                for mode_idx in order {
                    let pass = ctx.begin().unwrap();
                    for _ in 0..repeat {
                        match mode_idx {
                            0 => dispatch_scalar(&pass, GgmlType::Q4K, &w, &x, &y, m),
                            1 => gemv_cmat_quant_group(
                                &ctx,
                                &pass,
                                CmatKernel {
                                    name: "glm53_cmat_q4_k_n16_sk4",
                                    rows_per_wg: 16,
                                    tg: 128,
                                },
                                &[(&w, &y)],
                                &x,
                                m,
                                l,
                            )
                            .unwrap(),
                            2 => gemv_cmat_quant_group(
                                &ctx,
                                &pass,
                                CmatKernel {
                                    name: "glm53_cmat_q4_k_raw_n16_sk4",
                                    rows_per_wg: 16,
                                    tg: 128,
                                },
                                &[(&w, &y)],
                                &x,
                                m,
                                l,
                            )
                            .unwrap(),
                            _ => gemv_cmat_quant_group(
                                &ctx,
                                &pass,
                                CmatKernel {
                                    name: "glm53_cmat_q4_k_raw_n16_sk8",
                                    rows_per_wg: 16,
                                    tg: 256,
                                },
                                &[(&w, &y)],
                                &x,
                                m,
                                l,
                            )
                            .unwrap(),
                        }
                        pass.level_barrier(&[&y]).unwrap();
                    }
                    let t = std::time::Instant::now();
                    pass.commit_wait().unwrap();
                    best[mode_idx] = best[mode_idx].min(t.elapsed().as_secs_f64());
                }
            }
            let us: [f64; 4] = std::array::from_fn(|i| best[i] / repeat as f64 * 1e6);
            let bw = |u: f64| bytes / (u * 1e3);
            eprintln!(
                "Q4K {rows:>5}x{cols:<5} m={m:>2} | scalar={:6.1}us ({:5.0}GB/s) | bf16_sk4={:6.1}us ({:5.0}) | raw_sk4={:6.1}us ({:5.0}) | raw_sk8={:6.1}us ({:5.0})",
                us[0],
                bw(us[0]),
                us[1],
                bw(us[1]),
                us[2],
                bw(us[2]),
                us[3],
                bw(us[3]),
            );
        }
    }

    // --- Q5_K: scalar vs q8x_pre vs q8x+q vs raw_sk4 vs raw_sk8 ---
    let q5_shapes: &[(usize, usize)] = &[
        (2816, 2816),
        (4096, 2816),
        (8448, 2816),
        (11264, 2816),
        (2816, 4096),
        (1024, 2816),
    ];
    for &(rows, cols) in q5_shapes {
        let base_rows = 64usize;
        let raw = random_blocks(&mut rng, GgmlType::Q5K, base_rows * cols)
            .repeat(rows / base_rows);
        let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Q5K, cols, rows).unwrap();
        let x = tensor(&ctx, &f32s(&mut rng, 16 * cols, -1.0, 1.0));
        let y = zeros(&ctx, 16 * rows);
        let xq8 =
            Tensor::from_bytes(&ctx, &vec![0u8; 16 * cols], &[16 * cols], DType::I8)
                .unwrap();
        let xds = zeros(&ctx, 16 * cols / 16);
        let l = GemvLayout { x_group: rows, x_row_stride: cols, y_row_stride: 0 };
        let bytes = (rows * w.row_bytes) as f64;
        for &m in &ms {
            let chunk_m = m.min(8);
            let chunks = m.div_ceil(8);
            let ds_stride = cols / 16;
            let mut best = [f64::MAX; 5];
            for round in 0..rounds {
                let order: [usize; 5] =
                    if round & 1 == 0 { [0, 1, 2, 3, 4] } else { [4, 3, 2, 1, 0] };
                for mode_idx in order {
                    let pass = ctx.begin().unwrap();
                    for _ in 0..repeat {
                        match mode_idx {
                            0 => dispatch_scalar(&pass, GgmlType::Q5K, &w, &x, &y, m),
                            1 => {
                                for c in 0..chunks {
                                    let qv = xq8
                                        .view(c * chunk_m * cols, &[chunk_m * cols])
                                        .unwrap();
                                    let dv = xds
                                        .view(
                                            c * chunk_m * ds_stride,
                                            &[chunk_m * ds_stride],
                                        )
                                        .unwrap();
                                    let yv = y
                                        .view(c * chunk_m * rows, &[chunk_m * rows])
                                        .unwrap();
                                    crate::kernels::gemma4::gemv_q5_k_q8x(
                                        &ctx,
                                        &pass,
                                        &[(&w, &yv)],
                                        &qv,
                                        &dv,
                                        chunk_m,
                                    )
                                    .unwrap();
                                }
                            }
                            2 => {
                                crate::kernels::gemma4::quant_q8x(
                                    &ctx, &pass, &x, &xq8, &xds, m, cols,
                                )
                                .unwrap();
                                pass.memory_barrier().unwrap();
                                for c in 0..chunks {
                                    let qv = xq8
                                        .view(c * chunk_m * cols, &[chunk_m * cols])
                                        .unwrap();
                                    let dv = xds
                                        .view(
                                            c * chunk_m * ds_stride,
                                            &[chunk_m * ds_stride],
                                        )
                                        .unwrap();
                                    let yv = y
                                        .view(c * chunk_m * rows, &[chunk_m * rows])
                                        .unwrap();
                                    crate::kernels::gemma4::gemv_q5_k_q8x(
                                        &ctx,
                                        &pass,
                                        &[(&w, &yv)],
                                        &qv,
                                        &dv,
                                        chunk_m,
                                    )
                                    .unwrap();
                                }
                            }
                            3 => gemv_cmat_quant_group(
                                &ctx,
                                &pass,
                                CmatKernel {
                                    name: "glm53_cmat_q5_k_raw_n16_sk4",
                                    rows_per_wg: 16,
                                    tg: 128,
                                },
                                &[(&w, &y)],
                                &x,
                                m,
                                l,
                            )
                            .unwrap(),
                            _ => gemv_cmat_quant_group(
                                &ctx,
                                &pass,
                                CmatKernel {
                                    name: "glm53_cmat_q5_k_raw_n16_sk8",
                                    rows_per_wg: 16,
                                    tg: 256,
                                },
                                &[(&w, &y)],
                                &x,
                                m,
                                l,
                            )
                            .unwrap(),
                        }
                        pass.level_barrier(&[&y]).unwrap();
                    }
                    let t = std::time::Instant::now();
                    pass.commit_wait().unwrap();
                    best[mode_idx] = best[mode_idx].min(t.elapsed().as_secs_f64());
                }
            }
            let us: [f64; 5] = std::array::from_fn(|i| best[i] / repeat as f64 * 1e6);
            let bw = |u: f64| bytes / (u * 1e3);
            eprintln!(
                "Q5K {rows:>5}x{cols:<5} m={m:>2} | scalar={:6.1}us ({:5.0}GB/s) | q8x_pre={:6.1}us ({:5.0}) | q8x+q={:6.1}us ({:5.0}) | raw_sk4={:6.1}us ({:5.0}) | raw_sk8={:6.1}us ({:5.0})",
                us[0],
                bw(us[0]),
                us[1],
                bw(us[1]),
                us[2],
                bw(us[2]),
                us[3],
                bw(us[3]),
                us[4],
                bw(us[4]),
            );
        }
    }

    // --- Q6_K: scalar vs raw_sk4 vs raw_sk8 ---
    let q6_shapes: &[(usize, usize)] =
        &[(2816, 2816), (4096, 2816), (15360, 5120), (32768, 2816)];
    for &(rows, cols) in q6_shapes {
        let base_rows = 64usize;
        let raw = random_blocks(&mut rng, GgmlType::Q6K, base_rows * cols)
            .repeat(rows / base_rows);
        let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Q6K, cols, rows).unwrap();
        let x = tensor(&ctx, &f32s(&mut rng, 16 * cols, -1.0, 1.0));
        let y = zeros(&ctx, 16 * rows);
        let l = GemvLayout { x_group: rows, x_row_stride: cols, y_row_stride: 0 };
        let bytes = (rows * w.row_bytes) as f64;
        for &m in &ms {
            let mut best = [f64::MAX; 3];
            for round in 0..rounds {
                let order: [usize; 3] =
                    if round & 1 == 0 { [0, 1, 2] } else { [2, 1, 0] };
                for mode_idx in order {
                    let pass = ctx.begin().unwrap();
                    for _ in 0..repeat {
                        match mode_idx {
                            0 => dispatch_scalar(&pass, GgmlType::Q6K, &w, &x, &y, m),
                            1 => gemv_cmat_quant_group(
                                &ctx,
                                &pass,
                                CmatKernel {
                                    name: "glm53_cmat_q6_k_raw_n16_sk4",
                                    rows_per_wg: 16,
                                    tg: 128,
                                },
                                &[(&w, &y)],
                                &x,
                                m,
                                l,
                            )
                            .unwrap(),
                            _ => gemv_cmat_quant_group(
                                &ctx,
                                &pass,
                                CmatKernel {
                                    name: "glm53_cmat_q6_k_raw_n16_sk8",
                                    rows_per_wg: 16,
                                    tg: 256,
                                },
                                &[(&w, &y)],
                                &x,
                                m,
                                l,
                            )
                            .unwrap(),
                        }
                        pass.level_barrier(&[&y]).unwrap();
                    }
                    let t = std::time::Instant::now();
                    pass.commit_wait().unwrap();
                    best[mode_idx] = best[mode_idx].min(t.elapsed().as_secs_f64());
                }
            }
            let us: [f64; 3] = std::array::from_fn(|i| best[i] / repeat as f64 * 1e6);
            let bw = |u: f64| bytes / (u * 1e3);
            eprintln!(
                "Q6K {rows:>5}x{cols:<5} m={m:>2} | scalar={:6.1}us ({:5.0}GB/s) | raw_sk4={:6.1}us ({:5.0}) | raw_sk8={:6.1}us ({:5.0})",
                us[0],
                bw(us[0]),
                us[1],
                bw(us[1]),
                us[2],
                bw(us[2]),
            );
        }
    }
}

/// Multi-row-per-subgroup (`R = 2` and `R = 4`) Vulkan kernels for
/// `glm53_moe_down_q2_k` and `glm53_moe_gate_up_iq2_xxs_xh` must be
/// bit-identical (`raw_bytes ==`) to `R = 1` across `m = 1, 6, 8`, both
/// `has_add` modes (including `out == add` aliasing), and non-multiple tail
/// widths without touching tail sentinels.
#[cfg(target_os = "linux")]
#[test]
fn moe_multirow_q2_k_and_iq2_xxs_xh_match_r1_bitwise() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x53_0002_0004);
    const GUARD: f32 = -7.25;
    const TAIL: usize = 37;
    let used = 8usize;
    let experts = 12usize;

    let check_tail = |t: &Tensor, len: usize, label: &str| {
        let vals = t.to_f32().unwrap();
        assert!(
            vals[len..].iter().all(|&v| v.to_bits() == GUARD.to_bits()),
            "{label}: wrote past output len {len}"
        );
    };

    // 1. glm53_moe_down_q2_k: r2 and r4 vs r1
    for &(f_dim, h_dim) in &[(512usize, 4096usize), (2048, 4096), (512, 37), (512, 65)]
    {
        let raw = random_blocks(&mut rng, GgmlType::Q2K, experts * h_dim * f_dim);
        let dw = QWeight::from_bytes(&ctx, &raw, GgmlType::Q2K, f_dim, experts * h_dim)
            .unwrap();
        for &m in &[1usize, 6, 8] {
            let sel: Vec<u32> = (0..m * used)
                .map(|idx| ((idx * 7 + idx / used * 3) % experts) as u32)
                .collect();
            let tsel = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sel),
                &[sel.len()],
                DType::U32,
            )
            .unwrap();
            let mid = tensor(&ctx, &f32s(&mut rng, m * used * f_dim, -2.0, 2.0));
            let add_vals = f32s(&mut rng, m * h_dim, -1.5, 1.5);
            let tadd = tensor(&ctx, &add_vals);
            let out_len = m * h_dim;

            for &mode in &[0usize, 1, 2] {
                // mode 0: has_add = false
                // mode 1: has_add = true (separate add buffer)
                // mode 2: has_add = true (out == add aliased)
                let mk_out = || {
                    let mut v = vec![GUARD; out_len + TAIL];
                    if mode == 2 {
                        v[..out_len].copy_from_slice(&add_vals);
                    }
                    tensor(&ctx, &v)
                };
                let out_r1 = mk_out();
                let out_r2 = mk_out();
                let out_r4 = mk_out();
                run(&ctx, |p| {
                    let a1 = match mode {
                        0 => None,
                        1 => Some(&tadd),
                        _ => Some(&out_r1),
                    };
                    let a2 = match mode {
                        0 => None,
                        1 => Some(&tadd),
                        _ => Some(&out_r2),
                    };
                    let a4 = match mode {
                        0 => None,
                        1 => Some(&tadd),
                        _ => Some(&out_r4),
                    };
                    moe_down_q2_k_with_r(
                        &ctx, p, &dw, h_dim, &mid, &tsel, a1, &out_r1, m, used, 1,
                    )
                    .unwrap();
                    moe_down_q2_k_with_r(
                        &ctx, p, &dw, h_dim, &mid, &tsel, a2, &out_r2, m, used, 2,
                    )
                    .unwrap();
                    moe_down_q2_k_with_r(
                        &ctx, p, &dw, h_dim, &mid, &tsel, a4, &out_r4, m, used, 4,
                    )
                    .unwrap();
                });
                let label = format!("down_q2_k F={f_dim} H={h_dim} m={m} mode={mode}");
                assert_eq!(
                    out_r2.raw_bytes(),
                    out_r1.raw_bytes(),
                    "{label}: r2 != r1 bitwise"
                );
                assert_eq!(
                    out_r4.raw_bytes(),
                    out_r1.raw_bytes(),
                    "{label}: r4 != r1 bitwise"
                );
                check_tail(&out_r1, out_len, &format!("{label} r1"));
                check_tail(&out_r2, out_len, &format!("{label} r2"));
                check_tail(&out_r4, out_len, &format!("{label} r4"));
            }
        }
    }

    // 2. glm53_moe_gate_up_iq2_xxs_xh: r2 and r4 vs r1
    for &(k_dim, f_dim, limit) in &[
        (512usize, 2048usize, 10.0f32),
        (4096, 2048, 10.0),
        (512, 37, 10.0),
        (512, 65, 0.0),
    ] {
        let g_raw = random_blocks(&mut rng, GgmlType::Iq2Xxs, experts * f_dim * k_dim);
        let u_raw = random_blocks(&mut rng, GgmlType::Iq2Xxs, experts * f_dim * k_dim);
        let gw =
            QWeight::from_bytes(&ctx, &g_raw, GgmlType::Iq2Xxs, k_dim, experts * f_dim)
                .unwrap();
        let uw =
            QWeight::from_bytes(&ctx, &u_raw, GgmlType::Iq2Xxs, k_dim, experts * f_dim)
                .unwrap();
        for &m in &[1usize, 6, 8] {
            let sel: Vec<u32> = (0..m * used)
                .map(|idx| ((idx * 5 + idx / used * 2) % experts) as u32)
                .collect();
            let tsel = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sel),
                &[sel.len()],
                DType::U32,
            )
            .unwrap();
            let tw = tensor(&ctx, &f32s(&mut rng, m * used, 0.05, 0.8));
            let tx = tensor(&ctx, &f32s(&mut rng, m * k_dim, -3.0, 3.0));
            let xh = Tensor::zeros(&ctx, &[m * k_dim], DType::F16).unwrap();
            let mid_len = m * used * f_dim;
            let mid_r1 = tensor(&ctx, &vec![GUARD; mid_len + TAIL]);
            let mid_r2 = tensor(&ctx, &vec![GUARD; mid_len + TAIL]);
            let mid_r4 = tensor(&ctx, &vec![GUARD; mid_len + TAIL]);
            run(&ctx, |p| {
                crate::kernels::deepseek4::x_f16_iq2(&ctx, p, &tx, &xh, m, k_dim)
                    .unwrap();
                p.memory_barrier().unwrap();
                moe_gate_up_xh_with_r(
                    &ctx, p, &gw, &uw, f_dim, &xh, &tsel, &tw, &mid_r1, m, used, limit,
                    1,
                )
                .unwrap();
                moe_gate_up_xh_with_r(
                    &ctx, p, &gw, &uw, f_dim, &xh, &tsel, &tw, &mid_r2, m, used, limit,
                    2,
                )
                .unwrap();
                moe_gate_up_xh_with_r(
                    &ctx, p, &gw, &uw, f_dim, &xh, &tsel, &tw, &mid_r4, m, used, limit,
                    4,
                )
                .unwrap();
            });
            let label = format!("gu_iq2_xh K={k_dim} F={f_dim} m={m} limit={limit}");
            assert_eq!(
                mid_r2.raw_bytes(),
                mid_r1.raw_bytes(),
                "{label}: r2 != r1 bitwise"
            );
            assert_eq!(
                mid_r4.raw_bytes(),
                mid_r1.raw_bytes(),
                "{label}: r4 != r1 bitwise"
            );
            check_tail(&mid_r1, mid_len, &format!("{label} r1"));
            check_tail(&mid_r2, mid_len, &format!("{label} r2"));
            check_tail(&mid_r4, mid_len, &format!("{label} r4"));
        }
    }
}

/// Interleaved ABBA timing comparing `r1`, `r2`, and `r4` for
/// `glm53_moe_down_q2_k` and `glm53_moe_gate_up_iq2_xxs_xh` on GLM-5.3 /
/// DeepSeek-V4 shapes (`H=4096, F=2048, used=8, E=16`, 4 weight copies so
/// weights stream from DRAM, `m = 1, 6, 8`).
#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn moe_multirow_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x53_0007_0001);
    let repeat: usize = std::env::var("LILY_GLM53_REPEAT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let (experts, hidden, ff, used) = (16usize, 4096usize, 2048usize, 8usize);
    let mk = |rng: &mut StdRng, ty, cols, rows| {
        let raw = random_blocks(rng, ty, rows * cols);
        QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap()
    };
    let layers: Vec<(QWeight, QWeight, QWeight)> = (0..4)
        .map(|_| {
            (
                mk(&mut rng, GgmlType::Iq2Xxs, hidden, experts * ff),
                mk(&mut rng, GgmlType::Iq2Xxs, hidden, experts * ff),
                mk(&mut rng, GgmlType::Q2K, ff, experts * hidden),
            )
        })
        .collect();
    let rs = [1usize, 2, 4];
    let order = [0usize, 1, 2, 2, 1, 0];
    let rounds = 4usize;

    for &m in &[1usize, 6, 8] {
        let sel: Vec<u32> = (0..m * used)
            .map(|idx| ((idx / used * 5 + (idx % used) * 2) % experts) as u32)
            .collect();
        let tsel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel),
            &[sel.len()],
            DType::U32,
        )
        .unwrap();
        let tw = tensor(&ctx, &vec![0.3f32; m * used]);
        let tx = tensor(&ctx, &f32s(&mut rng, m * hidden, -1.0, 1.0));
        let xh = Tensor::zeros(&ctx, &[m * hidden], DType::F16).unwrap();
        let mid = tensor(&ctx, &f32s(&mut rng, m * used * ff, -1.0, 1.0));
        let out = zeros(&ctx, m * hidden);
        run(&ctx, |p| {
            crate::kernels::deepseek4::x_f16_iq2(&ctx, p, &tx, &xh, m, hidden).unwrap();
        });

        // Down Q2_K
        {
            let mut best = [f64::MAX; 3];
            // Warmup all three pipelines before timing.
            for &r in &rs {
                run(&ctx, |p| {
                    let (_, _, d) = &layers[0];
                    moe_down_q2_k_with_r(
                        &ctx, p, d, hidden, &mid, &tsel, None, &out, m, used, r,
                    )
                    .unwrap();
                });
            }
            for _ in 0..rounds {
                for &idx in &order {
                    let r = rs[idx];
                    let pass = ctx.begin().unwrap();
                    for rep in 0..repeat {
                        let (_, _, d) = &layers[rep % layers.len()];
                        moe_down_q2_k_with_r(
                            &ctx, &pass, d, hidden, &mid, &tsel, None, &out, m, used, r,
                        )
                        .unwrap();
                    }
                    let t = std::time::Instant::now();
                    pass.commit_wait().unwrap();
                    best[idx] = best[idx].min(t.elapsed().as_secs_f64());
                }
            }
            let bytes = (m * used * hidden * 672) as f64;
            let us: [f64; 3] = std::array::from_fn(|i| best[i] / repeat as f64 * 1e6);
            println!(
                "down_q2_k m={m} | r1={:7.1} us ({:5.1} GB/s) | r2={:7.1} us ({:5.1} GB/s, {:4.2}x) | r4={:7.1} us ({:5.1} GB/s, {:4.2}x)",
                us[0],
                bytes / (us[0] * 1e3),
                us[1],
                bytes / (us[1] * 1e3),
                us[0] / us[1],
                us[2],
                bytes / (us[2] * 1e3),
                us[0] / us[2],
            );
        }

        // Gate/Up IQ2_XXS xh
        {
            let mut best = [f64::MAX; 3];
            for &r in &rs {
                run(&ctx, |p| {
                    let (g, u, _) = &layers[0];
                    moe_gate_up_xh_with_r(
                        &ctx, p, g, u, ff, &xh, &tsel, &tw, &mid, m, used, 10.0, r,
                    )
                    .unwrap();
                });
            }
            for _ in 0..rounds {
                for &idx in &order {
                    let r = rs[idx];
                    let pass = ctx.begin().unwrap();
                    for rep in 0..repeat {
                        let (g, u, _) = &layers[rep % layers.len()];
                        moe_gate_up_xh_with_r(
                            &ctx, &pass, g, u, ff, &xh, &tsel, &tw, &mid, m, used,
                            10.0, r,
                        )
                        .unwrap();
                    }
                    let t = std::time::Instant::now();
                    pass.commit_wait().unwrap();
                    best[idx] = best[idx].min(t.elapsed().as_secs_f64());
                }
            }
            let bytes = (m * 2 * used * ff * 1056) as f64;
            let us: [f64; 3] = std::array::from_fn(|i| best[i] / repeat as f64 * 1e6);
            println!(
                "gu_iq2_xh m={m} | r1={:7.1} us ({:5.1} GB/s) | r2={:7.1} us ({:5.1} GB/s, {:4.2}x) | r4={:7.1} us ({:5.1} GB/s, {:4.2}x)",
                us[0],
                bytes / (us[0] * 1e3),
                us[1],
                bytes / (us[1] * 1e3),
                us[0] / us[1],
                us[2],
                bytes / (us[2] * 1e3),
                us[0] / us[2],
            );
        }
    }
}

#[test]
fn repack_q8_0_nax_tile_matches_cpu() {
    let ctx = ctx();
    if !cfg!(target_os = "linux") {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x5250_0801);
    for (rows, cols) in [(17usize, 32usize), (53, 128), (256, 512), (1037, 1024)] {
        let raw = random_blocks(&mut rng, GgmlType::Q8_0, rows * cols);
        let want = repack_q8_0_nax_tile_cpu(&raw, cols, rows).unwrap();
        let src = QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, cols, rows).unwrap();
        let mut dst_opt = None;
        run(&ctx, |p| {
            dst_opt = Some(repack_q8_0_nax_tile(&ctx, p, &src).unwrap());
        });
        let dst = dst_opt.unwrap();
        assert_eq!(dst.layout, QWeightLayout::Q8_0NaxTile16x32);
        let got = dst.t.raw_bytes();
        assert_eq!(got.len(), want.len());
        assert_eq!(got, want, "GPU repack diverged from CPU for {rows}x{cols}");
    }
}

#[test]
fn repack_q4_k_nax_tile_matches_cpu() {
    let ctx = ctx();
    if !cfg!(target_os = "linux") {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x5250_0401);
    for (rows, cols) in
        [(17usize, 256usize), (53, 512), (129, 768), (256, 1024), (1037, 1024)]
    {
        let raw = random_blocks(&mut rng, GgmlType::Q4K, rows * cols);
        let want = repack_q4_k_nax_tile_cpu(&raw, cols, rows).unwrap();
        let src = QWeight::from_bytes(&ctx, &raw, GgmlType::Q4K, cols, rows).unwrap();
        let mut dst_opt = None;
        run(&ctx, |p| {
            dst_opt = Some(repack_q4_k_nax_tile(&ctx, p, &src).unwrap());
        });
        let dst = dst_opt.unwrap();
        assert_eq!(dst.layout, QWeightLayout::Q4KNaxTile16x32);
        let got = dst.t.raw_bytes();
        assert_eq!(got.len(), want.len());
        // Nibble area is byte-exact; the f16 scale area may differ by 1 ulp
        // on exact rounding ties between glslang's packHalf2x16 and
        // `half::f16::from_f32` (numerically irrelevant, covered by the
        // GEMM/GEMV tests below).
        for tile in got.chunks_exact(320).zip(want.chunks_exact(320)) {
            assert_eq!(
                &tile.0[..256],
                &tile.1[..256],
                "nibble area diverged for {rows}x{cols}"
            );
            for (g, w) in
                tile.0[256..].chunks_exact(2).zip(tile.1[256..].chunks_exact(2))
            {
                let (gb, wb) = (
                    u16::from_le_bytes([g[0], g[1]]),
                    u16::from_le_bytes([w[0], w[1]]),
                );
                assert!(
                    gb.abs_diff(wb) <= 1,
                    "scale f16 diverged by >1 ulp for {rows}x{cols}: {gb:#06x} vs {wb:#06x}"
                );
            }
        }
    }
}

#[test]
fn gemv_q4_k_repacked_matches_cpu() {
    let ctx = ctx();
    if !cfg!(target_os = "linux") || !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x5250_0402);
    let dequant_repacked_f16 =
        |raw: &[u8], rep: &[u8], rows: usize, cols: usize| -> r::Mat {
            let row_bytes = GgmlType::Q4K.row_bytes(cols).unwrap();
            let n_blocks = cols / 32;
            let mut w = vec![0f32; rows * cols];
            for row in 0..rows {
                let nt = row / 16;
                let row_in_tile = row % 16;
                for blk in 0..n_blocks {
                    let tile_base = (nt * n_blocks + blk) * 320;
                    let s_off = tile_base + 256 + row_in_tile * 4;
                    let d_eff =
                        f16::from_le_bytes([rep[s_off], rep[s_off + 1]]).to_f32();
                    let m_eff =
                        f16::from_le_bytes([rep[s_off + 2], rep[s_off + 3]]).to_f32();
                    let j = blk & 7;
                    let sb = blk >> 3;
                    let shift = (j & 1) * 4;
                    let qoff = 16 + ((j >> 1) * 32);
                    let b = row * row_bytes + sb * 144;
                    let dst = row * cols + blk * 32;
                    for l in 0..32 {
                        let q = (raw[b + qoff + l] >> shift) & 15;
                        w[dst + l] = d_eff * f32::from(q) - m_eff;
                    }
                }
            }
            r::Mat { rows, cols, w }
        };
    for (cols, row_list) in [
        (256usize, vec![17usize, 65, 144]),
        (512, vec![17, 65, 144, 256]),
        (1024, vec![17, 65, 256]),
    ] {
        let mut rep_ws = Vec::new();
        let mut cpus = Vec::new();
        let mut rep_cpus = Vec::new();
        for &rows in &row_list {
            let raw = random_blocks(&mut rng, GgmlType::Q4K, rows * cols);
            cpus.push(mat(GgmlType::Q4K, &raw, rows, cols));
            let w_raw =
                QWeight::from_bytes(&ctx, &raw, GgmlType::Q4K, cols, rows).unwrap();
            let mut w_rep = None;
            run(&ctx, |p| {
                w_rep = Some(repack_q4_k_nax_tile(&ctx, p, &w_raw).unwrap());
            });
            let w_rep = w_rep.unwrap();
            rep_cpus.push(dequant_repacked_f16(&raw, w_rep.t.raw_bytes(), rows, cols));
            rep_ws.push(w_rep);
        }
        for &m in &[1usize, 2, 6, 16] {
            let x_cpu = f32s(&mut rng, m * cols, -1.5, 1.5);
            let tx = tensor(&ctx, &x_cpu);
            let ys: Vec<Tensor> =
                rep_ws.iter().map(|w| zeros(&ctx, m * w.rows)).collect();
            let sets: Vec<(&QWeight, &Tensor)> = rep_ws.iter().zip(&ys).collect();
            run(&ctx, |p| {
                GemvMode::Standard.sets_chunked(&ctx, p, &sets, &tx, m).unwrap();
            });
            for (idx, w) in rep_ws.iter().enumerate() {
                let got = ys[idx].to_f32().unwrap();
                let want_cpu = &cpus[idx];
                let rep_cpu = &rep_cpus[idx];

                // Check both against the raw f32-scale Q4_K CPU reference (f16
                // (d_eff, m_eff) rounding gives ~5e-4 relative error per term,
                // amplified by cancellation in long dots) and tightly against
                // the CPU reference using the exact repacked f16 scales (which
                // differs only in FP32 summation order).
                let mut err_sq = 0.0f64;
                let mut want_sq = 0.0f64;
                let mut rep_err_sq = 0.0f64;
                let mut rep_want_sq = 0.0f64;
                for r in 0..m {
                    let xr = &x_cpu[r * cols..(r + 1) * cols];
                    let want = want_cpu.mv(xr);
                    let rep_want = rep_cpu.mv(xr);
                    for c in 0..w.rows {
                        let g = got[r * w.rows + c];
                        err_sq += f64::from(g - want[c]).powi(2);
                        want_sq += f64::from(want[c]).powi(2);
                        rep_err_sq += f64::from(g - rep_want[c]).powi(2);
                        rep_want_sq += f64::from(rep_want[c]).powi(2);
                    }
                }
                let rms = (err_sq / (m * w.rows) as f64).sqrt();
                let want_rms = (want_sq / (m * w.rows) as f64).sqrt();
                assert!(want_rms > 0.0, "degenerate Q4_K repacked GEMV fixture");
                assert!(
                    rms <= 1e-2 * want_rms,
                    "Q4_K repacked GEMV K={cols} N={} m={m}: rms {rms} of {want_rms}",
                    w.rows
                );
                let rep_rms = (rep_err_sq / (m * w.rows) as f64).sqrt();
                let rep_want_rms = (rep_want_sq / (m * w.rows) as f64).sqrt();
                assert!(
                    rep_rms <= 1e-4 * rep_want_rms,
                    "Q4_K repacked GEMV (f16-scale ref) K={cols} N={} m={m}: rms {rep_rms} of {rep_want_rms}",
                    w.rows
                );
            }
        }
        // NaN in x propagates through the pure-F32 repacked GEMV.
        let mut x_nan = f32s(&mut rng, cols, -1.0, 1.0);
        x_nan[0] = f32::NAN;
        let tx = tensor(&ctx, &x_nan);
        let y = zeros(&ctx, rep_ws[0].rows);
        run(&ctx, |p| {
            GemvMode::Standard
                .sets_chunked(&ctx, p, &[(&rep_ws[0], &y)], &tx, 1)
                .unwrap();
        });
        assert!(
            y.to_f32().unwrap().iter().all(|v| v.is_nan()),
            "Q4_K repacked GEMV did not propagate NaN"
        );
    }
}

#[test]
fn gemv_q4_k_repacked_unit_k_matches_cpu() {
    let ctx = ctx();
    if !cfg!(target_os = "linux") || !ctx.matrix_units() {
        return;
    }
    // One row, K=256: x = unit vector at position p, output must equal
    // the dequantized weight at p.
    let mut rng = StdRng::seed_from_u64(0x5250_0409);
    let raw = random_blocks(&mut rng, GgmlType::Q4K, 256);
    let cpu = mat(GgmlType::Q4K, &raw, 1, 256);
    let w_raw = QWeight::from_bytes(&ctx, &raw, GgmlType::Q4K, 256, 1).unwrap();
    let mut w_rep = None;
    run(&ctx, |p| {
        w_rep = Some(repack_q4_k_nax_tile(&ctx, p, &w_raw).unwrap());
    });
    let w_rep = w_rep.unwrap();
    for p in [0usize, 1, 2, 15, 16, 17, 31, 32, 33, 255] {
        let mut x = vec![0.0f32; 256];
        x[p] = 1.0;
        let tx = tensor(&ctx, &x);
        let y = zeros(&ctx, 1);
        run(&ctx, |p| {
            GemvMode::Standard.sets_chunked(&ctx, p, &[(&w_rep, &y)], &tx, 1).unwrap();
        });
        let got = y.to_f32().unwrap()[0];
        assert!(
            (got - cpu.w[p]).abs() <= 1e-3 * (1.0 + cpu.w[p].abs()),
            "unit K p={p}: got {got} want {}",
            cpu.w[p]
        );
    }
}

#[test]
fn gemv_cmat_q8_0_repacked_f32_matches_row_major() {
    let ctx = ctx();
    if !cfg!(target_os = "linux")
        || !ctx.matrix_units()
        || ctx.max_workgroup_invocations() < 256
    {
        return;
    }
    const UNWRITTEN: f32 = 1234.5;
    const TAIL: usize = 32;
    let out = |n: usize| tensor(&ctx, &vec![UNWRITTEN; n + TAIL]);
    let mut rng = StdRng::seed_from_u64(0x5250_0802);

    let variants: [(CmatKernel, CmatKernel); 2] = [
        (
            CmatKernel {
                name: "glm53_cmat_q8_0_repacked_f32_n16_sk4",
                rows_per_wg: 16,
                tg: 128,
            },
            CmatKernel {
                name: "glm53_cmat_q8_0_f32_n16_sk4",
                rows_per_wg: 16,
                tg: 128,
            },
        ),
        (
            CmatKernel {
                name: "glm53_cmat_q8_0_repacked_f32_n16_sk8",
                rows_per_wg: 16,
                tg: 256,
            },
            CmatKernel {
                name: "glm53_cmat_q8_0_f32_n16_sk8",
                rows_per_wg: 16,
                tg: 256,
            },
        ),
    ];

    for cols in [32usize, 256, 1024] {
        let row_list = [17usize, 53, 256, 1037];
        let mut raw_ws = Vec::new();
        let mut rep_ws = Vec::new();
        for &rows in &row_list {
            let raw = random_blocks(&mut rng, GgmlType::Q8_0, rows * cols);
            let w_raw =
                QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, cols, rows).unwrap();
            let mut w_rep = None;
            run(&ctx, |p| {
                w_rep = Some(repack_q8_0_nax_tile(&ctx, p, &w_raw).unwrap());
            });
            raw_ws.push(w_raw);
            rep_ws.push(w_rep.unwrap());
        }
        let mut x_all = f32s(&mut rng, GEMV_MAX_ROWS_VERIFY * cols, -1.5, 1.5);
        for v in &mut x_all[8 * cols..11 * cols] {
            *v *= 25.0;
        }
        for v in &mut x_all[11 * cols..12 * cols] {
            *v *= 80_000.0;
        }
        let tx_all = tensor(&ctx, &x_all);

        for (rep_k, raw_k) in variants {
            for &m in &[1usize, 6, 16] {
                let tx = tx_all.view(0, &[m * cols]).unwrap();
                let mut ys_rep = Vec::new();
                let mut ys_raw = Vec::new();
                for w in &rep_ws {
                    ys_rep.push(out(m * w.rows));
                    ys_raw.push(out(m * w.rows));
                }
                let max_r = row_list.iter().copied().max().unwrap();
                let l =
                    GemvLayout { x_group: max_r, x_row_stride: cols, y_row_stride: 0 };
                let rep_sets: Vec<(&QWeight, &Tensor)> =
                    rep_ws.iter().zip(&ys_rep).collect();
                let raw_sets: Vec<(&QWeight, &Tensor)> =
                    raw_ws.iter().zip(&ys_raw).collect();
                run(&ctx, |p| {
                    gemv_cmat_quant_group(&ctx, p, rep_k, &rep_sets, &tx, m, l)
                        .unwrap();
                    gemv_cmat_quant_group(&ctx, p, raw_k, &raw_sets, &tx, m, l)
                        .unwrap();
                });
                for (idx, &rows) in row_list.iter().enumerate() {
                    let got = ys_rep[idx].raw_bytes();
                    let want = ys_raw[idx].raw_bytes();
                    assert_eq!(
                        got[..m * rows * 4],
                        want[..m * rows * 4],
                        "{} != {} at K={cols} N={rows} m={m}",
                        rep_k.name,
                        raw_k.name
                    );
                    let tail = ys_rep[idx].to_f32().unwrap();
                    assert!(
                        tail[m * rows..].iter().all(|&v| v == UNWRITTEN),
                        "{} overwrote tail at K={cols} N={rows} m={m}",
                        rep_k.name
                    );
                }
            }
        }
        // Also verify GemvMode::WideVerify::sets_chunked routes repacked weights seamlessly.
        let y_m1 = out(rep_ws[2].rows);
        let y_m6 = out(6 * rep_ws[2].rows);
        let tx1 = tx_all.view(0, &[cols]).unwrap();
        let tx6 = tx_all.view(0, &[6 * cols]).unwrap();
        run(&ctx, |p| {
            GemvMode::WideVerify
                .sets_chunked(&ctx, p, &[(&rep_ws[2], &y_m1)], &tx1, 1)
                .unwrap();
            GemvMode::WideVerify
                .sets_chunked(&ctx, p, &[(&rep_ws[2], &y_m6)], &tx6, 6)
                .unwrap();
        });
        assert_eq!(
            y_m1.raw_bytes()[..rep_ws[2].rows * 4],
            y_m6.raw_bytes()[..rep_ws[2].rows * 4],
            "repacked GEMV row 0 differed between m=1 and m=6"
        );

        // Verify GemvMode::Standard m=1 vectorized repacked GEMV matches raw Q8_0 across all 4 sets.
        let std_raw_ys: Vec<Tensor> = raw_ws.iter().map(|w| out(w.rows)).collect();
        let std_rep_ys: Vec<Tensor> = rep_ws.iter().map(|w| out(w.rows)).collect();
        let std_raw_sets: Vec<(&QWeight, &Tensor)> =
            raw_ws.iter().zip(&std_raw_ys).collect();
        let std_rep_sets: Vec<(&QWeight, &Tensor)> =
            rep_ws.iter().zip(&std_rep_ys).collect();
        run(&ctx, |p| {
            GemvMode::Standard.sets_chunked(&ctx, p, &std_raw_sets, &tx1, 1).unwrap();
            GemvMode::Standard.sets_chunked(&ctx, p, &std_rep_sets, &tx1, 1).unwrap();
        });
        for (si, (ra, rb)) in std_raw_ys.iter().zip(&std_rep_ys).enumerate() {
            let a = ra.to_f32().unwrap();
            let b = rb.to_f32().unwrap();
            let max_err =
                a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-4,
                "Standard m=1 repacked GEMV set {si} (cols={cols}) max_err={max_err}"
            );
        }
    }
}

#[test]
fn gemm_q8_0_repacked_bx_matches_reference() {
    let ctx = ctx();
    if !cfg!(target_os = "linux")
        || !ctx.matrix_units()
        || ctx.max_workgroup_invocations() < 128
    {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x5250_0803);
    for (m, n, k) in
        [(17usize, 53usize, 64usize), (131, 256, 96), (131, 256, 256), (512, 1024, 512)]
    {
        let raw = random_blocks(&mut rng, GgmlType::Q8_0, n * k);
        let cpu = mat(GgmlType::Q8_0, &raw, n, k);
        let w_raw = QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, k, n).unwrap();
        let mut w_rep = None;
        run(&ctx, |p| {
            w_rep = Some(repack_q8_0_nax_tile(&ctx, p, &w_raw).unwrap());
        });
        let w_rep = w_rep.unwrap();
        let x_f32 = f32s(&mut rng, m * k, -2.0, 2.0);
        let tx = tensor(&ctx, &x_f32);
        let txb = Tensor::zeros(&ctx, &[m * k], DType::BF16).unwrap();
        let y_rep = Tensor::zeros(&ctx, &[m * n], DType::F32).unwrap();
        let y_raw = Tensor::zeros(&ctx, &[m * n], DType::F32).unwrap();
        let check_raw = k.is_multiple_of(64);
        run(&ctx, |p| {
            to_bf16(&ctx, p, &tx, &txb, m * k).unwrap();
            p.memory_barrier().unwrap();
            gemm_bx(&ctx, p, &w_rep, &txb, &y_rep, m).unwrap();
            if check_raw {
                gemm_bx(&ctx, p, &w_raw, &txb, &y_raw, m).unwrap();
            }
        });
        let got_rep = y_rep.to_f32().unwrap();
        if check_raw {
            let got_raw = y_raw.to_f32().unwrap();
            let mut max_rep = 0.0f32;
            let mut max_raw = 0.0f32;
            for r in 0..m {
                let want = cpu.mv(&x_f32[r * k..(r + 1) * k]);
                for c in 0..n {
                    max_rep = max_rep.max((got_rep[r * n + c] - want[c]).abs());
                    max_raw = max_raw.max((got_raw[r * n + c] - want[c]).abs());
                }
            }
            assert!(
                max_rep <= max_raw * 1.15 + 0.05,
                "repacked bx max_err={max_rep} worse than raw bx max_err={max_raw} at M={m} N={n} K={k}"
            );
        } else {
            // Raw gemm_bx requires K % 64 == 0; check repacked _bx4 directly against
            // the CPU reference over the BF16-rounded input.
            let xb_f32 = txb.to_f32().unwrap();
            let mut max_rep = 0.0f32;
            for r in 0..m {
                let want = cpu.mv(&xb_f32[r * k..(r + 1) * k]);
                for c in 0..n {
                    max_rep = max_rep.max((got_rep[r * n + c] - want[c]).abs());
                }
            }
            assert!(
                max_rep < 1e-2,
                "repacked bx4 max_err={max_rep} against BF16 CPU ref at M={m} N={n} K={k}"
            );
        }
    }
}

/// Full Glimmer 1.5 30B Q8_0 (52L + lm_head, 28.17 GB) A/B benchmark:
/// compares raw `glm53_cmat_q8_0_f32_n16_sk8` + `g16_gemv_q8_0_r1` vs all 4
/// repacked Ozaki NAX variants (`n16_sk4`, `n16_sk8`, `n32_sk4`, `n32_sk8`)
/// at `m = 1, 2, 4, 6, 8, 12, 16`, plus 52-layer prefill GEMM (`M = 64..512`).
#[test]
#[ignore]
fn gemv_glimmer_q8_repacked_ab() {
    let ctx = ctx();
    assert!(cfg!(target_os = "linux") && ctx.matrix_units());
    let mut rng = StdRng::seed_from_u64(0x5250_0804);

    // Glimmer 1.5 30B weight groups (multiplicity across 52 layers + lm_head).
    let shapes: [(&str, usize, usize, usize); 6] = [
        ("q/gate 4096x6656", 4096, 6656, 104),
        ("k/v     256x6656", 256, 6656, 104),
        ("o      6656x4096", 6656, 4096, 52),
        ("up/fg 19968x6656", 19968, 6656, 104),
        ("down  6656x19968", 6656, 19968, 52),
        ("lm_hd 202048x6656", 202048, 6656, 1),
    ];
    let variants: [(&str, Option<CmatKernel>, bool); 4] = [
        ("oz_sk8", None, false),
        (
            "f32_sk8",
            Some(CmatKernel {
                name: "glm53_cmat_q8_0_f32_n16_sk8",
                rows_per_wg: 16,
                tg: 256,
            }),
            false,
        ),
        (
            "rep_sk4",
            Some(CmatKernel {
                name: "glm53_cmat_q8_0_repacked_f32_n16_sk4",
                rows_per_wg: 16,
                tg: 128,
            }),
            true,
        ),
        (
            "rep_sk8",
            Some(CmatKernel {
                name: "glm53_cmat_q8_0_repacked_f32_n16_sk8",
                rows_per_wg: 16,
                tg: 256,
            }),
            true,
        ),
    ];

    let ms = [1usize, 2, 4, 6, 8, 12, 16];
    let mut totals = vec![[0.0f64; 4]; ms.len()];
    let mut total_bytes = 0.0f64;

    for (label, rows, cols, mult) in shapes {
        let raw = random_blocks(&mut rng, GgmlType::Q8_0, rows * cols);
        let w_raw =
            QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, cols, rows).unwrap();
        let mut w_rep = None;
        run(&ctx, |p| {
            w_rep = Some(repack_q8_0_nax_tile(&ctx, p, &w_raw).unwrap());
        });
        let w_rep = w_rep.unwrap();
        let bytes = (rows * (cols / 32) * 34) as f64;
        total_bytes += bytes * mult as f64;
        let x = tensor(&ctx, &f32s(&mut rng, 16 * cols, -1.0, 1.0));
        let y = Tensor::zeros(&ctx, &[16 * rows], DType::F32).unwrap();
        let l = GemvLayout { x_group: rows, x_row_stride: cols, y_row_stride: 0 };
        let repeat = if rows >= 100_000 { 4usize } else { 12usize };

        for (mi, &m) in ms.iter().enumerate() {
            let xv = x.view(0, &[m * cols]).unwrap();
            let yv = y.view(0, &[m * rows]).unwrap();
            let mut best = [f64::MAX; 4];
            for (vi, &(_, kern_opt, is_rep)) in variants.iter().enumerate() {
                let w = if is_rep { &w_rep } else { &w_raw };
                let dispatch = |p: &ComputePass<'_>| match kern_opt {
                    None => {
                        gemv_cmat_q8_0_ozaki_sets(&ctx, p, &[(w, &yv)], &xv, m).unwrap()
                    }
                    Some(kern) => {
                        gemv_cmat_quant_group(&ctx, p, kern, &[(w, &yv)], &xv, m, l)
                            .unwrap()
                    }
                };
                for _ in 0..2 {
                    run(&ctx, dispatch);
                }
                for _ in 0..5 {
                    let pass = ctx.begin_concurrent().unwrap();
                    for _ in 0..repeat {
                        dispatch(&pass);
                    }
                    let t = std::time::Instant::now();
                    pass.commit_wait().unwrap();
                    best[vi] = best[vi].min(t.elapsed().as_secs_f64() / repeat as f64);
                }
                totals[mi][vi] += best[vi] * mult as f64 * 1e3;
            }
            if m == 1 || m == 6 || m == 16 {
                eprintln!(
                    "{label} m={m:>2} | oz_sk8={:6.1}us | f32_sk8={:6.1}us | rep_sk4={:6.1}us | rep_sk8={:6.1}us",
                    best[0] * 1e6,
                    best[1] * 1e6,
                    best[2] * 1e6,
                    best[3] * 1e6,
                );
            }
        }
    }
    eprintln!(
        "\n=== Full Glimmer 1.5 30B Q8_0 (52L + lm_head = {:.2} GB) ===",
        total_bytes / 1e9
    );
    for (mi, &m) in ms.iter().enumerate() {
        let t = totals[mi];
        let bw = |ms_val: f64| (total_bytes / 1e9) / (ms_val / 1e3);
        eprintln!(
            "m={m:>2} | oz_sk8={:5.2}ms ({:5.1}GB/s) | f32_sk8={:5.2}ms ({:5.1}) | rep_sk4={:5.2}ms ({:5.1}) | rep_sk8={:5.2}ms ({:5.1}) | vs oz={:.2}x",
            t[0],
            bw(t[0]),
            t[1],
            bw(t[1]),
            t[2],
            bw(t[2]),
            t[3],
            bw(t[3]),
            t[0] / t[3],
        );
    }

    // Also benchmark 52-layer prefill GEMM: raw gemm_bx vs repacked gemm_bx at M=64, 128, 256, 512.
    eprintln!(
        "\n=== Full Glimmer 1.5 30B 52L Prefill GEMM (raw bx vs repacked bx) ==="
    );
    let prefill_ms = [64usize, 128, 256, 512];
    let mut prefill_raw = [0.0f64; 4];
    let mut prefill_rep = [0.0f64; 4];
    for &(label, rows, cols, mult) in &shapes[..5] {
        let raw = random_blocks(&mut rng, GgmlType::Q8_0, rows * cols);
        let w_raw =
            QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, cols, rows).unwrap();
        let mut w_rep = None;
        run(&ctx, |p| {
            w_rep = Some(repack_q8_0_nax_tile(&ctx, p, &w_raw).unwrap());
        });
        let w_rep = w_rep.unwrap();
        let xb = Tensor::zeros(&ctx, &[512 * cols], DType::BF16).unwrap();
        let y = Tensor::zeros(&ctx, &[512 * rows], DType::F32).unwrap();
        for (mi, &m) in prefill_ms.iter().enumerate() {
            let xbv = xb.view(0, &[m * cols]).unwrap();
            let yv = y.view(0, &[m * rows]).unwrap();
            let mut b_raw = f64::MAX;
            let mut b_rep = f64::MAX;
            for _ in 0..2 {
                run(&ctx, |p| {
                    gemm_bx(&ctx, p, &w_raw, &xbv, &yv, m).unwrap();
                    gemm_bx(&ctx, p, &w_rep, &xbv, &yv, m).unwrap();
                });
            }
            for _ in 0..4 {
                let p = ctx.begin_concurrent().unwrap();
                for _ in 0..4 {
                    gemm_bx(&ctx, &p, &w_raw, &xbv, &yv, m).unwrap();
                }
                let t = std::time::Instant::now();
                p.commit_wait().unwrap();
                b_raw = b_raw.min(t.elapsed().as_secs_f64() / 4.0);
            }
            for _ in 0..4 {
                let p = ctx.begin_concurrent().unwrap();
                for _ in 0..4 {
                    gemm_bx(&ctx, &p, &w_rep, &xbv, &yv, m).unwrap();
                }
                let t = std::time::Instant::now();
                p.commit_wait().unwrap();
                b_rep = b_rep.min(t.elapsed().as_secs_f64() / 4.0);
            }
            prefill_raw[mi] += b_raw * mult as f64 * 1e3;
            prefill_rep[mi] += b_rep * mult as f64 * 1e3;
            if m == 512 {
                eprintln!(
                    "{label} M=512 | raw_bx={:6.2}ms | repacked_bx={:6.2}ms ({:.2}x)",
                    b_raw * 1e3,
                    b_rep * 1e3,
                    b_raw / b_rep,
                );
            }
        }
    }
    for (mi, &m) in prefill_ms.iter().enumerate() {
        eprintln!(
            "52L M={m:>3} | raw_bx={:6.2}ms ({:6.0} tok/s) | repacked_bx={:6.2}ms ({:6.0} tok/s) | {:.2}x",
            prefill_raw[mi],
            m as f64 / (prefill_raw[mi] / 1e3),
            prefill_rep[mi],
            m as f64 / (prefill_rep[mi] / 1e3),
            prefill_raw[mi] / prefill_rep[mi],
        );
    }
}

/// An Inkling 2 Mini sized IQ4_XS LM head (`2304 x 201088`, 246 MB) at
/// `m = 1..=8` rows: ms a call, effective GB/s over one weight read, and the
/// kernel the dispatch picks (`LILY_IQ4XS_ROWS` overrides the row list).
#[test]
#[ignore = "timing only"]
fn gemv_iq4_xs_lm_head_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x1a4_0005);
    let (k, n) = (2304usize, 201_088usize);
    let ty = GgmlType::Iq4Xs;
    // Random rows tiled across the head: bandwidth does not depend on values.
    let tile_rows = 1024usize;
    let tile = random_blocks(&mut rng, ty, tile_rows * k);
    let mut raw = Vec::with_capacity(n * ty.row_bytes(k).unwrap());
    while raw.len() < n * ty.row_bytes(k).unwrap() {
        let left = n * ty.row_bytes(k).unwrap() - raw.len();
        raw.extend_from_slice(&tile[..left.min(tile.len())]);
    }
    let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).unwrap();
    let bytes = w.t.byte_len() as f64;
    let rows_list: Vec<usize> = std::env::var("LILY_IQ4XS_ROWS")
        .unwrap_or_else(|_| "1,2,3,4,5,6,7,8".into())
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    let x = tensor(&ctx, &f32s(&mut rng, 8 * k, -1.0, 1.0));
    let y = zeros(&ctx, 8 * n);
    for &m in &rows_list {
        let layout = GemvLayout { x_group: n, x_row_stride: k, y_row_stride: n };
        let kernel = g16_gemv_name(&ctx, ty, k, m, n, layout, GemvMode::Standard)
            .map_or("glm53_gemv (generic)", |(name, _, _)| name);
        // Warm passes first: the GPU clock ramps up over the first few.
        let mut best = f64::MAX;
        for rep in 0..30 {
            let pass = ctx.begin().unwrap();
            for _ in 0..8 {
                gemv(&ctx, &pass, &w, &x, &y, m).unwrap();
            }
            let t = std::time::Instant::now();
            pass.commit_wait().unwrap();
            if rep >= 3 {
                best = best.min(t.elapsed().as_secs_f64() / 8.0);
            }
        }
        eprintln!(
            "iq4_xs lm_head m={m}: {:6.3} ms {:6.1} GB/s ({kernel})",
            best * 1e3,
            bytes / best / 1e9
        );
    }
}

/// The CPU `f32` dot (dequantized weights, `f64` sums) of `w` rows against
/// `m` activation rows of `stride` values apart, row-major `[m, n]`.
fn dense_cpu(
    wf: &[f32],
    k: usize,
    n: usize,
    x: &[f32],
    m: usize,
    stride: usize,
) -> Vec<f32> {
    let mut y = Vec::with_capacity(m * n);
    for i in 0..m {
        let xr = &x[i * stride..i * stride + k];
        for row in 0..n {
            let dot: f64 = wf[row * k..(row + 1) * k]
                .iter()
                .zip(xr)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            y.push(dot as f32);
        }
    }
    y
}

/// IQ4_XS takes eight rows in one weight read (`g16_gemv_iq4_xs_m1..8` on
/// G13..G16): every row count matches the CPU `f32` reference at LM-head
/// widths (2304, 2048) and small ones, and each row of `m = 2..=8` (a
/// speculative verify round) has the same bits as `m = 1` (plain decode) on
/// the same activations, so drafts are accepted exactly where decode agrees.
#[test]
fn g16_iq4_xs_gemv_matches_cpu_and_one_row_bitwise() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x1a4_0008);
    let ty = GgmlType::Iq4Xs;
    assert_eq!(gemv_max_rows(ty), GEMV_MAX_ROWS_WIDE);
    // The generic kernels stop at four rows: m = 5 is an error, not a panic.
    assert!(gemv_name(ty, GEMV_MAX_ROWS).is_ok());
    assert!(gemv_name(ty, GEMV_MAX_ROWS + 1).is_err());
    for (k, n) in [(2304usize, 133usize), (2048, 70), (256, 37)] {
        let raw = random_blocks(&mut rng, ty, n * k);
        let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).unwrap();
        let mut wf = vec![0.0f32; n * k];
        dequantize(ty, &raw, &mut wf).unwrap();
        let x = f32s(&mut rng, GEMV_MAX_ROWS_WIDE * k, -1.0, 1.0);
        let tx = tensor(&ctx, &x);
        let want = dense_cpu(&wf, k, n, &x, GEMV_MAX_ROWS_WIDE, k);
        let tol = 2e-6 * (k as f32) * 8.0;
        let mut one_row = Vec::with_capacity(GEMV_MAX_ROWS_WIDE * n);
        for i in 0..GEMV_MAX_ROWS_WIDE {
            let xi = tx.view(i * k, &[k]).unwrap();
            let yi = zeros(&ctx, n);
            run(&ctx, |p| gemv(&ctx, p, &w, &xi, &yi, 1).unwrap());
            one_row.extend(yi.to_f32().unwrap());
        }
        assert_close(&one_row, &want, tol, 1e-4);
        for m in 1..=GEMV_MAX_ROWS_WIDE {
            let y = zeros(&ctx, m * n);
            run(&ctx, |p| gemv(&ctx, p, &w, &tx, &y, m).unwrap());
            let got = y.to_f32().unwrap();
            assert_close(&got, &want[..m * n], tol, 1e-4);
            for (e, (a, b)) in got.iter().zip(&one_row).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "IQ4_XS k={k} n={n} m={m} row {} out {}: {a} != one-row {b}",
                    e / n,
                    e % n
                );
            }
            let layout = GemvLayout { x_group: n, x_row_stride: k, y_row_stride: n };
            let g16 = g16_gemv_name(&ctx, ty, k, m, n, layout, GemvMode::Standard);
            assert_eq!(
                g16.map(|(name, _, threads)| (name.to_string(), threads)),
                ctx.g16().then(|| (format!("g16_gemv_iq4_xs_m{m}"), 128)),
                "IQ4_XS routing at m={m}"
            );
        }
    }
}

/// IQ4_XS GEMVs off the G16 kernel's layout (activation rows `k + 1` apart)
/// run in four-row generic chunks inside one call at `m = 5..=8`; three sets
/// of unequal heights and per-head activation groups take the G16 kernel.
#[test]
fn iq4_xs_gemv_sets_groups_and_chunked_fallback_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x1a4_0009);
    let (ty, k) = (GgmlType::Iq4Xs, 512usize);
    let mut weight = |rows: usize| {
        let raw = random_blocks(&mut rng, ty, rows * k);
        let mut wf = vec![0.0f32; rows * k];
        dequantize(ty, &raw, &mut wf).unwrap();
        (QWeight::from_bytes(&ctx, &raw, ty, k, rows).unwrap(), wf)
    };
    let sets = [weight(37), weight(70), weight(44)];
    let (head, head_f) = weight(40);
    let tol = 2e-6 * (k as f32) * 8.0;
    for m in 1..=GEMV_MAX_ROWS_WIDE {
        // Three sets over one activation row a token.
        let x = f32s(&mut rng, m * k, -1.0, 1.0);
        let tx = tensor(&ctx, &x);
        let ys: Vec<Tensor> =
            sets.iter().map(|(w, _)| zeros(&ctx, m * w.rows)).collect();
        let pairs: Vec<(&QWeight, &Tensor)> =
            sets.iter().map(|(w, _)| w).zip(&ys).collect();
        run(&ctx, |p| gemv_sets(&ctx, p, &pairs, &tx, m).unwrap());
        for ((w, wf), y) in sets.iter().zip(&ys) {
            let want = dense_cpu(wf, k, w.rows, &x, m, k);
            assert_close(&y.to_f32().unwrap(), &want, tol, 1e-4);
        }

        // Per-head inputs: rows 4 j .. 4 j + 4 read input vector j.
        let l = GemvLayout { x_group: 4, x_row_stride: 10 * k, y_row_stride: 40 };
        assert_eq!(
            g16_gemv_name(&ctx, ty, k, m, head.rows, l, GemvMode::Standard).is_some(),
            ctx.g16(),
            "IQ4_XS x_group=4 routing at m={m}"
        );
        let l_bad_group =
            GemvLayout { x_group: 2, x_row_stride: 20 * k, y_row_stride: 40 };
        assert!(
            g16_gemv_name(&ctx, ty, k, m, head.rows, l_bad_group, GemvMode::Standard)
                .is_none(),
            "IQ4_XS x_group=2 must stay off G16"
        );
        let x = f32s(&mut rng, m * 10 * k, -1.0, 1.0);
        let tx = tensor(&ctx, &x);
        let y = zeros(&ctx, m * 40);
        run(&ctx, |p| gemv_with(&ctx, p, &head, &tx, &y, m, l).unwrap());
        let got = y.to_f32().unwrap();
        for i in 0..m {
            for row in 0..head.rows {
                let xr = &x[i * 10 * k + (row / 4) * k..][..k];
                let want: f64 = head_f[row * k..(row + 1) * k]
                    .iter()
                    .zip(xr)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                assert_close(&[got[i * 40 + row]], &[want as f32], tol, 1e-4);
            }
        }

        // Activation rows k + 1 apart: not the G16 kernel's layout.
        let stride = k + 1;
        let l =
            GemvLayout { x_group: head.rows, x_row_stride: stride, y_row_stride: 0 };
        assert!(
            g16_gemv_name(&ctx, ty, k, m, head.rows, l, GemvMode::Standard).is_none()
        );
        let x = f32s(&mut rng, (m - 1) * stride + k, -1.0, 1.0);
        let tx = tensor(&ctx, &x);
        let y = zeros(&ctx, m * head.rows);
        run(&ctx, |p| gemv_with(&ctx, p, &head, &tx, &y, m, l).unwrap());
        let want = dense_cpu(&head_f, k, head.rows, &x, m, stride);
        assert_close(&y.to_f32().unwrap(), &want, tol, 1e-4);
    }
}

/// Q8_0 and Q6_K take eight rows in one weight read on G13..G16
/// (`g16_gemv_q8_0_m1..8`, `g16_gemv_q6_k_m1..8`): at Inkling 2 attention
/// shapes (`K = 2304`, `N = 2048 / 2304 / 1024`), at the `r4` threshold
/// (`2047` vs `2048`), and with a non-multiple-of-64 `r4` tail (`2051`),
/// every row count matches the CPU `f32` reference, and each row of `m = 2..=8`
/// (a speculative verify round) has the same bits as `m = 1` (plain decode).
#[test]
fn g16_q8_0_q6_k_gemv_eight_rows_match_cpu_and_one_row_bitwise() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x0816_0008);
    for (ty, tag) in [(GgmlType::Q8_0, "q8_0"), (GgmlType::Q6K, "q6_k")] {
        assert_eq!(gemv_max_rows(ty), GEMV_MAX_ROWS_WIDE, "{ty:?}");
        for (k, n) in [
            (2304usize, 2047usize),
            (2304, 2048),
            (2304, 2051),
            (2304, 2304),
            (2304, 1024),
            (2304, 133),
        ] {
            let raw = random_blocks(&mut rng, ty, n * k);
            let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).unwrap();
            let mut wf = vec![0.0f32; n * k];
            dequantize(ty, &raw, &mut wf).unwrap();
            let x = f32s(&mut rng, GEMV_MAX_ROWS_WIDE * k, -1.0, 1.0);
            let tx = tensor(&ctx, &x);
            let want = dense_cpu(&wf, k, n, &x, GEMV_MAX_ROWS_WIDE, k);
            let tol = 2e-6 * (k as f32) * 8.0;
            let layout = GemvLayout { x_group: n, x_row_stride: k, y_row_stride: n };
            // Keep the F32 baseline independent of the raw Q6_K threshold.
            // The standard dispatch below can select BF16 even at m = 1.
            let mode = if ty == GgmlType::Q6K {
                GemvMode::WideVerify
            } else {
                GemvMode::Standard
            };
            let mut one_row = Vec::with_capacity(GEMV_MAX_ROWS_WIDE * n);
            for i in 0..GEMV_MAX_ROWS_WIDE {
                let xi = tx.view(i * k, &[k]).unwrap();
                let yi = zeros(&ctx, n);
                run(&ctx, |p| {
                    gemv_dispatch(&ctx, p, &[(&w, &yi)], &xi, 1, layout, mode).unwrap()
                });
                one_row.extend(yi.to_f32().unwrap());
            }
            assert_close(&one_row, &want, tol, 1e-4);
            let mut bf16_want = None;
            for m in [1usize, 4, 5, 6, 7, 8] {
                let y = zeros(&ctx, m * n);
                run(&ctx, |p| gemv(&ctx, p, &w, &tx, &y, m).unwrap());
                // Raw Q6_K uses exact integer weights and BF16 activations.
                // Check that contract independently, then exercise the F32
                // verification path on the very same inputs and tolerance.
                if ty == GgmlType::Q6K
                    && cmat_kquant_raw_partition(
                        &ctx,
                        &w,
                        &[(&w, &y)],
                        &tx,
                        m,
                        layout,
                        n,
                        GemvMode::Standard,
                    )
                    .is_some()
                {
                    let reference = bf16_want.get_or_insert_with(|| {
                        let rounded: Vec<_> = x
                            .iter()
                            .map(|&v| half::bf16::from_f32(v).to_f32())
                            .collect();
                        dense_cpu(&wf, k, n, &rounded, GEMV_MAX_ROWS_WIDE, k)
                    });
                    assert_close(&y.to_f32().unwrap(), &reference[..m * n], tol, 1e-4);
                    run(&ctx, |p| {
                        gemv_dispatch(
                            &ctx,
                            p,
                            &[(&w, &y)],
                            &tx,
                            m,
                            layout,
                            GemvMode::WideVerify,
                        )
                        .unwrap()
                    });
                }
                let got = y.to_f32().unwrap();
                assert_close(&got, &want[..m * n], tol, 1e-4);
                // Matrix-unit GPUs take wide Q8_0 rows through `cmat`.
                if ctx.matrix_units() && ty == GgmlType::Q8_0 {
                    continue;
                }
                for (e, (a, b)) in got.iter().zip(&one_row).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{ty:?} k={k} n={n} m={m} row {} out {}: {a} != one-row {b}",
                        e / n,
                        e % n
                    );
                }
                let g16 = g16_gemv_name(&ctx, ty, k, m, n, layout, GemvMode::Standard);
                if ctx.g16() {
                    // Q8_0 weights of 2048 rows take four rows a thread at m = 5..8.
                    let (r4, rows_per_tg) =
                        if ty == GgmlType::Q8_0 && m > 4 && n >= 2048 {
                            ("r4_", 64)
                        } else {
                            ("", 32)
                        };
                    assert_eq!(
                        g16.map(|(name, rows, threads)| (
                            name.to_string(),
                            rows,
                            threads
                        )),
                        Some((format!("g16_gemv_{tag}_{r4}m{m}"), rows_per_tg, 128)),
                        "{ty:?} routing at n={n} m={m}"
                    );
                }
            }
        }
    }
}

/// Q8_0 and Q6_K at `m = 5..=8` off the G16 kernel's layout (activation rows
/// `k + 4` and `k + 1` apart, output rows padded), across three sets of
/// unequal heights: each runs in one call and matches the CPU.
#[test]
fn g16_q8_0_q6_k_gemv_eight_rows_strided_sets_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x0816_0009);
    for ty in [GgmlType::Q8_0, GgmlType::Q6K] {
        let k = 1024usize;
        let mut weight = |rows: usize| {
            let raw = random_blocks(&mut rng, ty, rows * k);
            let mut wf = vec![0.0f32; rows * k];
            dequantize(ty, &raw, &mut wf).unwrap();
            (QWeight::from_bytes(&ctx, &raw, ty, k, rows).unwrap(), wf)
        };
        let sets = [weight(37), weight(70), weight(44)];
        let tol = 2e-6 * (k as f32) * 8.0;
        for m in 5..=GEMV_MAX_ROWS_WIDE {
            let x = f32s(&mut rng, m * k, -1.0, 1.0);
            let tx = tensor(&ctx, &x);
            let ys: Vec<Tensor> =
                sets.iter().map(|(w, _)| zeros(&ctx, m * w.rows)).collect();
            let pairs: Vec<(&QWeight, &Tensor)> =
                sets.iter().map(|(w, _)| w).zip(&ys).collect();
            run(&ctx, |p| gemv_sets(&ctx, p, &pairs, &tx, m).unwrap());
            for ((w, wf), y) in sets.iter().zip(&ys) {
                let want = dense_cpu(wf, k, w.rows, &x, m, k);
                assert_close(&y.to_f32().unwrap(), &want, tol, 1e-4);
            }
            for stride in [k + 4, k + 1] {
                let (w, wf) = &sets[0];
                let y_stride = w.rows + 3;
                let l = GemvLayout {
                    x_group: w.rows,
                    x_row_stride: stride,
                    y_row_stride: y_stride,
                };
                assert_eq!(
                    g16_gemv_name(&ctx, ty, k, m, w.rows, l, GemvMode::Standard)
                        .is_some(),
                    ctx.g16() && stride.is_multiple_of(4),
                    "{ty:?} stride={stride} m={m}"
                );
                let x = f32s(&mut rng, (m - 1) * stride + k, -1.0, 1.0);
                let tx = tensor(&ctx, &x);
                let y = zeros(&ctx, (m - 1) * y_stride + w.rows);
                run(&ctx, |p| gemv_with(&ctx, p, w, &tx, &y, m, l).unwrap());
                let got = y.to_f32().unwrap();
                let want = dense_cpu(wf, k, w.rows, &x, m, stride);
                for i in 0..m {
                    assert_close(
                        &got[i * y_stride..i * y_stride + w.rows],
                        &want[i * w.rows..(i + 1) * w.rows],
                        tol,
                        1e-4,
                    );
                }
            }
        }
    }
    // Pure predicate edges: Q8_0 minimum width (1024), per-head x_group % 4,
    // and signed i32 vec4 stride overflow (`x_index_fits`).
    let l_ok = GemvLayout { x_group: 4, x_row_stride: 1024, y_row_stride: 64 };
    let l_bad_group = GemvLayout { x_group: 2, x_row_stride: 1024, y_row_stride: 64 };
    let l_overflow = GemvLayout {
        x_group: 64,
        x_row_stride: (i32::MAX as usize / 2) & !3,
        y_row_stride: 64,
    };
    assert!(
        g16_gemv_name(&ctx, GgmlType::Q8_0, 512, 5, 64, l_ok, GemvMode::Standard)
            .is_none(),
        "Q8_0 wide G16 requires cols >= 1024"
    );
    for (ty, k, m) in [
        (GgmlType::Q8_0, 1024usize, 5usize),
        (GgmlType::Q6K, 1024, 5),
        (GgmlType::Iq4Xs, 1024, 5),
    ] {
        assert_eq!(
            g16_gemv_name(&ctx, ty, k, m, 64, l_ok, GemvMode::Standard).is_some(),
            ctx.g16(),
            "{ty:?} x_group=4 must match ctx.g16()"
        );
        assert!(
            g16_gemv_name(&ctx, ty, k, m, 64, l_bad_group, GemvMode::Standard)
                .is_none(),
            "{ty:?} x_group=2 must stay off G16"
        );
        assert!(
            g16_gemv_name(&ctx, ty, k, m, 64, l_overflow, GemvMode::Standard).is_none(),
            "{ty:?} overflowing x_row_stride must stay off G16"
        );
    }
}

/// Q8_0 and Q6_K GEMVs at Inkling 2 attention shapes (`K = 2304`) for
/// `m = 1..=8` (`LILY_GLM53_ROWS` overrides): us a call over four weight
/// copies (so the cache does not hold them), best of `LILY_GLM53_REPEAT`
/// (default 16) calls a pass over 30 passes, and the kernel picked.
#[test]
#[ignore = "timing only"]
fn g16_q8_0_q6_k_rows_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x0816_0010);
    let repeat: usize = std::env::var("LILY_GLM53_REPEAT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let rows_list: Vec<usize> = std::env::var("LILY_GLM53_ROWS")
        .unwrap_or_else(|_| "1,2,3,4,5,6,7,8".into())
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    let shapes = [
        ("Q8_0 2304x2048", GgmlType::Q8_0, 2304usize, 2048usize),
        ("Q8_0 2304x2304", GgmlType::Q8_0, 2304, 2304),
        ("Q8_0 2304x1024", GgmlType::Q8_0, 2304, 1024),
        ("Q6_K 2304x2048", GgmlType::Q6K, 2304, 2048),
        ("Q6_K 2304x1024", GgmlType::Q6K, 2304, 1024),
    ];
    for (label, ty, cols, rows) in shapes {
        let ws: Vec<QWeight> = (0..4)
            .map(|_| {
                let raw = random_blocks(&mut rng, ty, rows * cols);
                QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap()
            })
            .collect();
        for &m in &rows_list {
            let x = tensor(&ctx, &f32s(&mut rng, m * cols, -1.0, 1.0));
            let y = zeros(&ctx, m * rows);
            let layout =
                GemvLayout { x_group: rows, x_row_stride: cols, y_row_stride: rows };
            let kernel =
                g16_gemv_name(&ctx, ty, cols, m, rows, layout, GemvMode::Standard)
                    .map_or("glm53_gemv or 4-row chunks", |(name, _, _)| name);
            let mut best = f64::MAX;
            for rep in 0..30 {
                let pass = ctx.begin().unwrap();
                for r in 0..repeat {
                    gemv(&ctx, &pass, &ws[r % 4], &x, &y, m).unwrap();
                }
                let t = std::time::Instant::now();
                pass.commit_wait().unwrap();
                if rep >= 3 {
                    best = best.min(t.elapsed().as_secs_f64() / repeat as f64);
                }
            }
            let bytes = (ws[0].row_bytes * rows) as f64;
            eprintln!(
                "{label:16} m={m}: {:7.1} us {:6.1} GB/s ({kernel})",
                best * 1e6,
                bytes / best / 1e9
            );
        }
    }
}

/// Interleaved A/B timing for `glm53_kda_prefill_recurrence` (rows 8, 32, 512;
/// no matrix-unit dependency) and repacked Q8_0 `_bx4` (`m = 32`, `m = 64`, and
/// multi-tile `K % 64 != 0` at `m = 256, k = 4064`). Compare two full binaries
/// (base vs candidate) because `_bx4` changes the Rust dispatch grid. Prints
/// median/best ms and an FNV-1a output hash for bit-exact verification.
#[test]
#[ignore = "timing only"]
fn glm53_kda_and_bx_ab_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x6153_2026);
    // 1. KDA prefill recurrence (16 heads across short 8/32-row and 512-row runs).
    {
        let heads = 16usize;
        let p = heads * 128;
        let max_rows = 512usize;
        let q = tensor(&ctx, &f32s(&mut rng, max_rows * p, -0.25, 0.25));
        let k = tensor(&ctx, &f32s(&mut rng, max_rows * p, -0.25, 0.25));
        let v = tensor(&ctx, &f32s(&mut rng, max_rows * p, -0.25, 0.25));
        let decay = tensor(&ctx, &f32s(&mut rng, max_rows * p, 0.85, 0.99));
        let beta = tensor(&ctx, &f32s(&mut rng, max_rows * heads, 0.0, 0.25));
        let state = zeros(&ctx, heads * 128 * 128);
        let out = zeros(&ctx, max_rows * p);
        let snap = zeros(&ctx, heads * 128 * 128);
        let rec = ctx
            .pipeline("glm53_kda_prefill_recurrence", SOURCE, MslVersion::V3_1)
            .unwrap();
        for (rows, calls) in [(8usize, 16usize), (32, 8), (512, 1)] {
            let mut ms = Vec::new();
            for rep in 0..32 {
                let pass = ctx.begin().unwrap();
                for _ in 0..calls {
                    pass.dispatch_at(
                        &rec,
                        &[
                            q.binding(),
                            k.binding(),
                            v.binding(),
                            decay.binding(),
                            beta.binding(),
                            state.binding(),
                            out.binding(),
                            snap.binding(),
                        ],
                        &[&u32_bytes(heads), &u32_bytes(rows), &u32_bytes(rows)],
                        Grid::Threadgroups {
                            groups: (heads, 32, 1),
                            threadgroup: (128, 1, 1),
                        },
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
            let st0 = zeros(&ctx, heads * 128 * 128);
            let out0 = zeros(&ctx, rows * p);
            run(&ctx, |pass| {
                pass.dispatch_at(
                    &rec,
                    &[
                        q.binding(),
                        k.binding(),
                        v.binding(),
                        decay.binding(),
                        beta.binding(),
                        st0.binding(),
                        out0.binding(),
                        snap.binding(),
                    ],
                    &[&u32_bytes(heads), &u32_bytes(rows), &u32_bytes(rows)],
                    Grid::Threadgroups {
                        groups: (heads, 32, 1),
                        threadgroup: (128, 1, 1),
                    },
                )
                .unwrap();
            });
            let hash = out0
                .to_f32()
                .unwrap()
                .iter()
                .fold(0xcbf2_9ce4_8422_2325u64, |a, val| {
                    (a ^ u64::from(val.to_bits())).wrapping_mul(0x100_0000_01b3)
                });
            eprintln!(
                "AB glm53_kda_rec rows={rows} median {:.4} best {:.4} ms hash {hash:016x}",
                ms[ms.len() / 2],
                ms[0]
            );
        }
    }
    if !ctx.matrix_units() {
        return;
    }
    // 2. Repacked Q8_0 _bx4 across single-tile (m=32, m=64) and multi-tile K%64!=0 (m=256, k=4064).
    for (m, n, k, calls) in [
        (32usize, 4096usize, 4096usize, 16usize),
        (64, 4096, 4096, 16),
        (256, 4096, 4064, 4),
    ] {
        let raw_q8 = random_blocks(&mut rng, GgmlType::Q8_0, n * k);
        let w_q8_raw =
            QWeight::from_bytes(&ctx, &raw_q8, GgmlType::Q8_0, k, n).unwrap();
        let mut w_q8_rep = None;
        run(&ctx, |p| {
            w_q8_rep = Some(repack_q8_0_nax_tile(&ctx, p, &w_q8_raw).unwrap());
        });
        let w_q8_rep = w_q8_rep.unwrap();
        let x = tensor(&ctx, &f32s(&mut rng, m * k, -1.0, 1.0));
        let xb = Tensor::zeros(&ctx, &[m * k], DType::BF16).unwrap();
        let y = zeros(&ctx, m * n);
        run(&ctx, |p| to_bf16(&ctx, p, &x, &xb, m * k).unwrap());
        let mut ms = Vec::new();
        for rep in 0..32 {
            let pass = ctx.begin().unwrap();
            for _ in 0..calls {
                gemm_bx(&ctx, &pass, &w_q8_rep, &xb, &y, m).unwrap();
            }
            let t = std::time::Instant::now();
            pass.commit_wait().unwrap();
            if rep >= 6 {
                ms.push(t.elapsed().as_secs_f64() * 1e3 / calls as f64);
            }
        }
        ms.sort_by(f64::total_cmp);
        let hash =
            y.to_f32().unwrap().iter().fold(0xcbf2_9ce4_8422_2325u64, |a, val| {
                (a ^ u64::from(val.to_bits())).wrapping_mul(0x100_0000_01b3)
            });
        eprintln!(
            "AB glm53_rq8_bx4 m={m} k={k} median {:.4} best {:.4} ms hash {hash:016x}",
            ms[ms.len() / 2],
            ms[0]
        );
    }
}

/// Regression for `ProjectionRows::project_large_with_scratch` with a mixed
/// `[Q8_0, Q4_K, BF16]` batch sharing one scratch buffer across the `Q8_0`
/// `m = 31` -> `32` boundary: asserts the exact fallback set and BF16 flag per
/// host capability, bit-matches independent single-weight dispatches using
/// separate scratch buffers, and checks exact-representable integer inputs
/// against the CPU reference.
#[test]
fn projection_large_with_scratch_mixed_m31_m32() -> Result<()> {
    use crate::kernels::projection::{
        Bf16FallbackPolicy, ProjectionRows, projection_i8_available,
    };
    use GgmlType::{Bf16, Q4K, Q8_0};

    let ctx = ctx();
    let cols = 256usize;
    let rows = 64usize;

    // Exact small-integer Q8_0 blocks (d = 1.0, q in {-1, 0, 1}).
    let mut raw_q8 = vec![0u8; rows * (cols / 32) * 34];
    for r in 0..rows {
        for b in 0..(cols / 32) {
            let blk = &mut raw_q8[(r * (cols / 32) + b) * 34..][..34];
            blk[..2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
            for j in 0..32 {
                blk[2 + j] = (((r + b * 32 + j) % 3) as i8 - 1) as u8;
            }
        }
    }
    // Exact small-integer Q4_K block (d = 1.0, dmin = 0.0, scales = 1,
    // mins = 0, nibbles in {0, 1, 2}).
    let mut raw_q4k = vec![0u8; rows * (cols / 256) * 144];
    for r in 0..rows {
        let blk = &mut raw_q4k[r * 144..][..144];
        blk[..2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
        blk[2..4].copy_from_slice(&half::f16::from_f32(0.0).to_le_bytes());
        blk[4..8].copy_from_slice(&[1; 4]);
        blk[8..12].copy_from_slice(&[0; 4]);
        blk[12..16].copy_from_slice(&[1; 4]);
        for j in 0..8 {
            let off = 16 + (j >> 1) * 32;
            let shift = (j & 1) * 4;
            for l in 0..32 {
                let q = ((r + j * 32 + l) % 3) as u8;
                blk[off + l] |= q << shift;
            }
        }
    }
    // Exact small-integer BF16 matrix (values in {-1.0, 0.0, 1.0}).
    let mut raw_bf16 = vec![0u8; rows * cols * 2];
    for r in 0..rows {
        for c in 0..cols {
            let v = (((r + c) % 3) as i32 - 1) as f32;
            let at = (r * cols + c) * 2;
            raw_bf16[at..at + 2]
                .copy_from_slice(&half::bf16::from_f32(v).to_le_bytes());
        }
    }

    let w_q8 = QWeight::from_bytes(&ctx, &raw_q8, Q8_0, cols, rows)?;
    let w_q4k = QWeight::from_bytes(&ctx, &raw_q4k, Q4K, cols, rows)?;
    let w_bf16 = QWeight::from_bytes(&ctx, &raw_bf16, Bf16, cols, rows)?;
    let weights = [&w_q8, &w_q4k, &w_bf16];
    let cpus = [
        mat(Q8_0, &raw_q8, rows, cols),
        mat(Q4K, &raw_q4k, rows, cols),
        mat(Bf16, &raw_bf16, rows, cols),
    ];
    let i8_ok = cfg!(target_os = "linux") && projection_i8_available(&ctx);

    for m in [31usize, 32] {
        // Every 32-element block has amax = 1.0 with values in {-1, 0, 1},
        // exact in F32, BF16, and symmetric INT8 g32 quantization.
        let x: Vec<f32> = (0..m * cols)
            .map(|i| match ((i / cols) + (i % cols)) % 4 {
                0 => 1.0,
                2 => -1.0,
                _ => 0.0,
            })
            .collect();
        let tx = tensor(&ctx, &x);
        #[cfg(target_os = "linux")]
        let min_bytes = [
            crate::kernels::embeddinggemma2::i8_scratch_bytes(m, cols, false)
                .unwrap_or(0),
            i8_kquant_scratch_bytes(m, cols).unwrap_or(0),
            m * cols * 2,
        ]
        .into_iter()
        .max()
        .unwrap();
        #[cfg(not(target_os = "linux"))]
        let min_bytes = m * cols * 2;
        let scratch_elems = min_bytes.div_ceil(2);
        let scratch = Tensor::zeros(&ctx, &[scratch_elems], DType::BF16)?;
        let sc_single = [
            Tensor::zeros(&ctx, &[scratch_elems], DType::BF16)?,
            Tensor::zeros(&ctx, &[scratch_elems], DType::BF16)?,
            Tensor::zeros(&ctx, &[scratch_elems], DType::BF16)?,
        ];
        let ys = [zeros(&ctx, m * rows), zeros(&ctx, m * rows), zeros(&ctx, m * rows)];
        let refs =
            [zeros(&ctx, m * rows), zeros(&ctx, m * rows), zeros(&ctx, m * rows)];
        let sets: Vec<(&QWeight, &Tensor)> = weights.iter().copied().zip(&ys).collect();

        let plan = ProjectionRows { len: m, gemv_limit: 8 };
        let mut fallback_tys = Vec::new();
        let mut fallback_xb = None;
        let pass = ctx.begin_concurrent()?;
        plan.project_large_with_scratch(
            &ctx,
            &pass,
            &scratch,
            &tx,
            &sets,
            Bf16FallbackPolicy::MatrixUnitsGemmBx,
            |rest, xb| {
                fallback_tys.extend(rest.iter().map(|(w, _)| w.ty));
                fallback_xb = Some(xb.is_some());
                plan.project(&ctx, &pass, rest, &tx, xb, GemvMode::Standard)
            },
        )?;
        for ((&w, yr), sc) in weights.iter().zip(&refs).zip(&sc_single) {
            plan.project_with_scratch(
                &ctx,
                &pass,
                sc,
                &tx,
                &[(w, yr)],
                GemvMode::Standard,
            )?;
        }
        pass.commit_wait()?;

        let expected_fallback = if !i8_ok {
            vec![Q8_0, Q4K, Bf16]
        } else if m == 31 {
            vec![Bf16, Q8_0]
        } else {
            vec![Bf16]
        };
        assert_eq!(fallback_tys, expected_fallback, "m={m} i8_ok={i8_ok}");
        assert_eq!(fallback_xb, Some(ctx.matrix_units()), "m={m}");

        for (i, ((&w, cpu), (y, yr))) in
            weights.iter().zip(&cpus).zip(ys.iter().zip(&refs)).enumerate()
        {
            assert_eq!(
                y.raw_bytes(),
                yr.raw_bytes(),
                "shared vs single scratch mismatch {:?} m={m}",
                w.ty
            );
            let want: Vec<f32> =
                x.chunks_exact(cols).flat_map(|row| cpu.mv(row)).collect();
            let tol = if i == 2 { 1e-4 } else { 5e-3 };
            assert_close(&y.to_f32()?, &want, tol, tol);
        }
    }
    Ok(())
}

/// DeepSeek's F16 compressor can consume BF16 activations even though the
/// narrower GLM fallback excludes F16. A Q8 sibling may reuse their scratch.
#[test]
fn projection_f16_fallback_after_q8() -> Result<()> {
    use crate::kernels::projection::{
        Bf16FallbackPolicy, ProjectionRows, projection_i8_available,
    };

    let ctx = ctx();
    let (m, cols, rows) = (32, 256, 64);
    let mut rng = StdRng::seed_from_u64(192);
    let q8 = random_blocks(&mut rng, GgmlType::Q8_0, rows * cols);
    let half = random_blocks(&mut rng, GgmlType::F16, rows * cols);
    let wq = QWeight::from_bytes(&ctx, &q8, GgmlType::Q8_0, cols, rows)?;
    let wh = QWeight::from_bytes(&ctx, &half, GgmlType::F16, cols, rows)?;
    assert!(gemm_bx_with_takes(&wh) && !gemm_bx_takes(&wh));
    let x = f32s(&mut rng, m * cols, -1.0, 1.0);
    let tx = tensor(&ctx, &x);
    let scratch = Tensor::zeros(&ctx, &[m * cols], DType::BF16)?;
    let yq = zeros(&ctx, m * rows);
    let yh = zeros(&ctx, m * rows);
    let q8_ref = zeros(&ctx, m * rows);
    let private = Tensor::zeros(&ctx, &[m * cols], DType::BF16)?;
    let pass = ctx.begin_concurrent()?;
    let plan = ProjectionRows { len: m, gemv_limit: 8 };
    plan.project_large_with_scratch(
        &ctx,
        &pass,
        &scratch,
        &tx,
        &[(&wq, &yq), (&wh, &yh)],
        Bf16FallbackPolicy::AlwaysGemmBxWith,
        |rest, xb| {
            let xb = xb.expect("F16 must request the conversion");
            assert_eq!(rest.len(), if projection_i8_available(&ctx) { 1 } else { 2 });
            assert_eq!(rest.last().unwrap().0.ty, GgmlType::F16);
            if ctx.matrix_units() {
                for &(w, y) in rest {
                    gemm_bx(&ctx, &pass, w, xb, y, m)?;
                }
            }
            Ok(())
        },
    )?;
    // The earlier Q8 reads must finish before the BF16 conversion writes
    // the shared buffer. A private conversion has no such dependency.
    if ctx.matrix_units() {
        plan.project_with_scratch(
            &ctx,
            &pass,
            &private,
            &tx,
            &[(&wq, &q8_ref)],
            GemvMode::R2,
        )?;
    }
    pass.commit_wait()?;
    let bf = |v| half::bf16::from_f32(v).to_f32();
    let expected: Vec<_> = x.into_iter().map(bf).collect();
    assert_eq!(scratch.to_f32()?, expected);
    if ctx.matrix_units() {
        crate::cpu_ref::assert_same_bits::<4>(
            yq.raw_bytes(),
            q8_ref.raw_bytes(),
            format_args!("Q8 before F16 fallback"),
        );
        let mut cpu = mat(GgmlType::F16, &half, rows, cols);
        cpu.w.iter_mut().for_each(|v| *v = bf(*v));
        let want: Vec<_> =
            expected.chunks_exact(cols).flat_map(|x| cpu.mv(x)).collect();
        assert_close(&yh.to_f32()?, &want, 1e-3, 1e-3);
    }
    Ok(())
}

/// DeepSeek V4.1 routed expert quant types (`Q1_0`, `IQ1_S`, `IQ1_M`, `IQ2_XS`,
/// `IQ2_S`): per-pair `moe_gate_up` + `moe_down` against exact CPU dequant,
/// plus grouped fused `MoeTiles::R64` and `MoeTiles::R128` (with 6 slots/row)
/// and `Q1_0` dense `gemv` / `gemm`.
#[test]
fn moe_v41_quant_types_match_cpu_and_grouped() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(4101);
    let (experts, hidden, ff, used) = (8usize, 512usize, 256usize, 6usize);

    // 1. Dense Q1_0 GEMV (m=1..4) and GEMM (m=33) vs CPU reference.
    {
        let (rows, cols) = (128usize, 512usize);
        let raw = random_blocks(&mut rng, GgmlType::Q1_0, rows * cols);
        let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Q1_0, cols, rows).unwrap();
        let cpu = mat(GgmlType::Q1_0, &raw, rows, cols);
        for m in [1usize, 4, 33] {
            let x = f32s(&mut rng, m * cols, -1.5, 1.5);
            let tx = tensor(&ctx, &x);
            let ty = zeros(&ctx, m * rows);
            run(&ctx, |p| {
                if m <= 4 {
                    gemv(&ctx, p, &w, &tx, &ty, m).unwrap();
                } else {
                    gemm(&ctx, p, &w, &tx, &ty, m).unwrap();
                }
            });
            let want: Vec<f32> =
                x.chunks_exact(cols).flat_map(|xr| cpu.mv(xr)).collect();
            let got = ty.to_f32().unwrap();
            let tol = if m <= 4 { 1e-4 } else { 2e-2 };
            assert_close(&got, &want, tol, tol);
        }
    }

    // 2. Routed MoE per-pair (decode m=2) vs CPU, and grouped fused R64/R128 (prefill m=70).
    for ty in [
        GgmlType::Q1_0,
        GgmlType::Iq1S,
        GgmlType::Iq1M,
        GgmlType::Iq2Xs,
        GgmlType::Iq2S,
    ] {
        let g_raw = random_blocks(&mut rng, ty, experts * ff * hidden);
        let u_raw = random_blocks(&mut rng, ty, experts * ff * hidden);
        let d_raw = random_blocks(&mut rng, ty, experts * hidden * ff);
        let gw = QWeight::from_bytes(&ctx, &g_raw, ty, hidden, experts * ff).unwrap();
        let uw = QWeight::from_bytes(&ctx, &u_raw, ty, hidden, experts * ff).unwrap();
        let dw = QWeight::from_bytes(&ctx, &d_raw, ty, ff, experts * hidden).unwrap();

        let g_cpu = mat(ty, &g_raw, experts * ff, hidden);
        let u_cpu = mat(ty, &u_raw, experts * ff, hidden);
        let d_cpu = mat(ty, &d_raw, experts * hidden, ff);

        // Decode m=2 against exact CPU reference.
        let m_dec = 2usize;
        let x_dec = f32s(&mut rng, m_dec * hidden, -1.5, 1.5);
        let sel_dec: Vec<u32> = (0..m_dec)
            .flat_map(|i| (0..used).map(move |s| ((i * 3 + s) % experts) as u32))
            .collect();
        let w_dec = f32s(&mut rng, m_dec * used, 0.1, 0.5);
        let tx = tensor(&ctx, &x_dec);
        let tsel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel_dec),
            &[sel_dec.len()],
            DType::U32,
        )
        .unwrap();
        let tw = tensor(&ctx, &w_dec);
        let mid = zeros(&ctx, m_dec * used * ff);
        let out = zeros(&ctx, m_dec * hidden);
        run(&ctx, |p| {
            moe_gate_up(
                &ctx, p, &gw, &uw, ff, &tx, &tsel, &tw, &mid, m_dec, used, 10.0,
            )
            .unwrap();
            p.memory_barrier().unwrap();
            moe_down(&ctx, p, &dw, hidden, &mid, &tsel, None, &out, m_dec, used)
                .unwrap();
        });
        let mut cpu_out = vec![0f32; m_dec * hidden];
        for i in 0..m_dec {
            let xr = &x_dec[i * hidden..(i + 1) * hidden];
            for s in 0..used {
                let e = sel_dec[i * used + s] as usize;
                let we = w_dec[i * used + s];
                let mut mvec = vec![0f32; ff];
                for (r, value) in mvec.iter_mut().enumerate() {
                    let gv = crate::refops::dot(g_cpu.row(e * ff + r), xr);
                    let uv = crate::refops::dot(u_cpu.row(e * ff + r), xr);
                    *value = crate::refops::swiglu(gv, uv, 10.0) * we;
                }
                for r in 0..hidden {
                    cpu_out[i * hidden + r] +=
                        crate::refops::dot(d_cpu.row(e * hidden + r), &mvec);
                }
            }
        }
        assert_close(&out.to_f32().unwrap(), &cpu_out, 5e-4, 5e-4);

        if !ctx.matrix_units() {
            continue;
        }
        // Grouped fused R64 and R128 vs per-pair decode kernels on m=70, used=6.
        let m = 70usize;
        let x = f32s(&mut rng, m * hidden, -1.5, 1.5);
        let sel: Vec<u32> = (0..m)
            .flat_map(|i| {
                (0..used).map(move |s| ((i * (s + 1) + s * s) % experts) as u32)
            })
            .collect();
        let wts = f32s(&mut rng, m * used, 0.1, 0.5);
        let shared = f32s(&mut rng, m * hidden, -0.5, 0.5);
        let tx = tensor(&ctx, &x);
        let tsel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel),
            &[sel.len()],
            DType::U32,
        )
        .unwrap();
        let tw = tensor(&ctx, &wts);
        let reference = tensor(&ctx, &shared);
        let mid_ref = zeros(&ctx, m * used * ff);
        run(&ctx, |p| {
            moe_gate_up(
                &ctx, p, &gw, &uw, ff, &tx, &tsel, &tw, &mid_ref, m, used, 10.0,
            )
            .unwrap();
            p.memory_barrier().unwrap();
            moe_down(
                &ctx,
                p,
                &dw,
                hidden,
                &mid_ref,
                &tsel,
                Some(&reference),
                &reference,
                m,
                used,
            )
            .unwrap();
        });
        let ref_v = reference.to_f32().unwrap();
        let scale = (ref_v.iter().map(|v| v * v).sum::<f32>() / ref_v.len() as f32)
            .sqrt()
            .max(1e-3);
        let gs = MoeGroupScratch::fused(&ctx, m, used, experts, ff, hidden).unwrap();
        for tiles in [MoeTiles::R64, MoeTiles::R128] {
            let grouped = tensor(&ctx, &shared);
            run(&ctx, |p| {
                moe_grouped_tiles(
                    &ctx, p, &gw, &uw, &dw, ff, hidden, &tx, &tsel, &tw, &grouped, &gs,
                    m, used, experts, 10.0, tiles,
                )
                .unwrap();
            });
            let got = grouped.to_f32().unwrap();
            for (k, (a, b)) in got.iter().zip(&ref_v).enumerate() {
                assert!(
                    (a - b).abs() <= 4e-2 * scale,
                    "{ty:?} {tiles:?} elem {k}: {a} vs {b} (scale {scale})"
                );
            }
        }
    }
}
