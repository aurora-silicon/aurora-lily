//! Parity tests and a timing probe for the Track 3 quantized prefill GEMM
//! optimizations in `glm53_gemm.comp` and `qwen_gguf_gemm.comp`:
//!
//! - 8-wide N-strip L2 tile swizzle in `glm53::gemm` and `glm53::gemm_bx`
//!   (exercised whenever `ceil(N / 64) >= 8` and `ceil(M / tile_m) >= 8`).
//! - Direct 8-element `gd_decode8` paths for `Q4_0`, `IQ4_NL`, `MXFP4`, and
//!   `NVFP4` (including odd/even MXFP4 block parity and all four NVFP4
//!   sub-blocks).
//! - Vectorized `Q8_0` (single `u16vec4` load + exact biased-FP16 decode) and
//!   `Q4_K` (single `uvec4` header + branchless scale/min + dual-rate
//!   biased-FP16 nibble decode) in both `glm53_gemm.comp` and
//!   `qwen_gguf_gemm.comp`.
#![cfg(target_os = "linux")]

use std::time::Instant;

use half::{bf16, f16};
use lily::gguf::{GgmlType, dequantize};
use lily::kernels::glm53::{QWeight, gemm, gemm_bx, to_bf16};
use lily::kernels::qwen_gguf::{
    MoeGroupScratch, SharedAdd, moe_down, moe_gate_up, moe_grouped,
};
use lily::metal::{ComputePass, MetalContext};
use lily::tensor::{DType, Tensor};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn ctx() -> MetalContext {
    MetalContext::new().expect("vulkan context")
}

fn run(ctx: &MetalContext, f: impl FnOnce(&ComputePass<'_>)) {
    let pass = ctx.begin().expect("begin compute pass");
    f(&pass);
    pass.commit_wait().expect("commit_wait");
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
            GgmlType::Q8_0 => put_f16(blk, 0, rng.gen_range(0.001..0.02)),
            GgmlType::Q4K => {
                put_f16(blk, 0, rng.gen_range(0.001..0.01));
                put_f16(blk, 2, rng.gen_range(0.001..0.01));
            }
            GgmlType::Q4_0 | GgmlType::Iq4Nl => {
                put_f16(blk, 0, rng.gen_range(0.001..0.01));
            }
            GgmlType::Mxfp4 => blk[0] = rng.gen_range(118..124),
            GgmlType::Nvfp4 => {
                for s in &mut blk[..4] {
                    *s = rng.gen_range(16..64);
                }
            }
            other => panic!("unexpected type {other:?}"),
        }
    }
    b
}

fn round_bf16(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}

fn dot_bf16(w_bf: &[f32], x_bf: &[f32]) -> f32 {
    w_bf.iter().zip(x_bf).map(|(&a, &b)| a * b).sum()
}

fn assert_close(got: &[f32], want: &[f32], atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let tol = atol + rtol * w.abs();
        assert!(
            (g - w).abs() <= tol,
            "{label}[{i}]: got {g}, want {w} (diff {}, tol {tol})",
            (g - w).abs()
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn assert_rows_match_cpu(
    label: &str,
    ty: GgmlType,
    raw: &[u8],
    x: &[f32],
    got: &[f32],
    m: usize,
    n: usize,
    k: usize,
    check_rows: &[usize],
) {
    let mut w_f32 = vec![0.0f32; n * k];
    dequantize(ty, raw, &mut w_f32).expect("dequantize");
    let w_bf: Vec<f32> = w_f32.iter().map(|&v| round_bf16(v)).collect();
    let x_bf: Vec<f32> = x.iter().map(|&v| round_bf16(v)).collect();
    for &row in check_rows {
        assert!(row < m, "{label}: row {row} >= m {m}");
        let xr = &x_bf[row * k..(row + 1) * k];
        let want: Vec<f32> =
            (0..n).map(|col| dot_bf16(&w_bf[col * k..(col + 1) * k], xr)).collect();
        let got_row = &got[row * n..(row + 1) * n];
        assert_close(got_row, &want, 1e-3, 1e-3, &format!("{label} row={row}"));
    }
}

#[test]
fn glm53_gemm_swizzle_and_direct_decode8_match_cpu() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x51a1_0001);

    // M = 520 (9 tiles of 64), N = 520 (9 tiles of 64): triggers the 8-wide
    // N-strip swizzle (num_x = 9 >= 8, num_y = 9 >= 8) as well as partial tail
    // strips and partial row/col edge tiles.
    let (m, n, k) = (520usize, 520usize, 256usize);
    let x = f32s(&mut rng, m * k, -1.0, 1.0);
    let tx = Tensor::from_f32(&ctx, &x, &[m * k]).expect("upload x");
    let sample_rows: Vec<usize> =
        (0..9).map(|ty| (ty * 64).min(m - 1)).chain([63, 255, 256, 511, 519]).collect();

    for ty in [
        GgmlType::Q8_0,
        GgmlType::Q4K,
        GgmlType::Q4_0,
        GgmlType::Iq4Nl,
        GgmlType::Mxfp4,
        GgmlType::Nvfp4,
    ] {
        let raw = random_blocks(&mut rng, ty, n * k);
        let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).expect("upload w");
        let y = Tensor::zeros(&ctx, &[m * n], DType::F32).expect("alloc y");
        run(&ctx, |p| gemm(&ctx, p, &w, &tx, &y, m).expect("glm53::gemm"));
        let got = y.to_f32().expect("read y");
        assert_rows_match_cpu(
            &format!("glm53::gemm {ty:?} {m}x{n}x{k}"),
            ty,
            &raw,
            &x,
            &got,
            m,
            n,
            k,
            &sample_rows,
        );
    }
}

#[test]
fn glm53_gemm_bx_swizzle_matches_gemm_bit_for_bit_and_cpu() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x51a1_0002);

    // GEMM_BX uses 256-row tiles, so M = 2050 gives num_y = 9 >= 8 and
    // N = 520 gives num_x = 9 >= 8, exercising both full 8-wide strips and
    // partial tail strips + row/col edge tiles.
    let (m, n, k) = (2050usize, 520usize, 256usize);
    let x = f32s(&mut rng, m * k, -1.0, 1.0);
    let tx = Tensor::from_f32(&ctx, &x, &[m * k]).expect("upload x");
    let txb = Tensor::zeros(&ctx, &[m * k], DType::BF16).expect("alloc xb");
    run(&ctx, |p| to_bf16(&ctx, p, &tx, &txb, m * k).expect("to_bf16"));

    let sample_rows: Vec<usize> =
        (0..9).map(|ty| ty * 256).chain([255, 1023, 1024, 2047, 2049]).collect();

    for ty in [GgmlType::Q8_0, GgmlType::Q4K] {
        let raw = random_blocks(&mut rng, ty, n * k);
        let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).expect("upload w");
        let y_f32 = Tensor::zeros(&ctx, &[m * n], DType::F32).expect("alloc y_f32");
        let y_bx = Tensor::zeros(&ctx, &[m * n], DType::F32).expect("alloc y_bx");
        run(&ctx, |p| {
            gemm(&ctx, p, &w, &tx, &y_f32, m).expect("glm53::gemm");
            gemm_bx(&ctx, p, &w, &txb, &y_bx, m).expect("glm53::gemm_bx");
        });
        let got_f32 = y_f32.to_f32().expect("read y_f32");
        let got_bx = y_bx.to_f32().expect("read y_bx");
        assert_eq!(got_f32.len(), got_bx.len());
        for (i, (&a, &b)) in got_f32.iter().zip(&got_bx).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "glm53::gemm_bx vs gemm {ty:?}[{i}]: {a} vs {b}"
            );
        }
        assert_rows_match_cpu(
            &format!("glm53::gemm_bx {ty:?} {m}x{n}x{k}"),
            ty,
            &raw,
            &x,
            &got_bx,
            m,
            n,
            k,
            &sample_rows,
        );
    }
}

#[test]
fn glm53_gemm_direct_decode8_edge_values() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x51a1_0003);
    let (m, n, k) = (33usize, 72usize, 256usize);
    let x = f32s(&mut rng, m * k, -1.0, 1.0);
    let tx = Tensor::from_f32(&ctx, &x, &[m * k]).expect("upload x");
    let rows: Vec<usize> = (0..m).collect();

    for ty in [
        GgmlType::Q8_0,
        GgmlType::Q4K,
        GgmlType::Q4_0,
        GgmlType::Iq4Nl,
        GgmlType::Mxfp4,
        GgmlType::Nvfp4,
    ] {
        let mut raw = random_blocks(&mut rng, ty, n * k);
        let bb = ty.block_bytes();
        // Inject boundary codes/scales in block 0 and block 1 (testing odd and
        // even MXFP4 blocks, extreme Q8_0 signed bytes, all 16 nibble values,
        // and NVFP4 ue4m3 edge scales including 0 and 0x7f).
        for (bi, blk) in raw.chunks_exact_mut(bb).take(4).enumerate() {
            match ty {
                GgmlType::Q8_0 => {
                    put_f16(blk, 0, if bi == 0 { 0.01 } else { -0.01 });
                    for (i, byte) in blk[2..34].iter_mut().enumerate() {
                        *byte = match i % 5 {
                            0 => 0x80, // -128
                            1 => 0xff, // -1
                            2 => 0x00, // 0
                            3 => 0x01, // 1
                            _ => 0x7f, // 127
                        };
                    }
                }
                GgmlType::Q4_0 | GgmlType::Iq4Nl => {
                    put_f16(blk, 0, if bi == 0 { 0.01 } else { -0.01 });
                    for (i, byte) in blk[2..18].iter_mut().enumerate() {
                        let lo = (i as u8) & 0xf;
                        let hi = 15u8 - lo;
                        *byte = lo | (hi << 4);
                    }
                }
                GgmlType::Mxfp4 => {
                    blk[0] = match bi {
                        0 => 0,
                        1 => 1,
                        2 => 120,
                        _ => 123,
                    };
                    for (i, byte) in blk[1..17].iter_mut().enumerate() {
                        let lo = (i as u8) & 0xf;
                        let hi = (i as u8 + 7) & 0xf;
                        *byte = lo | (hi << 4);
                    }
                }
                GgmlType::Nvfp4 => {
                    blk[0] = 0; // ue4m3 zero
                    blk[1] = 1; // smallest subnormal
                    blk[2] = 0x7f; // NaN/reserved -> 0.0
                    blk[3] = 56; // normal
                    for (i, byte) in blk[4..36].iter_mut().enumerate() {
                        let lo = (i as u8) & 0xf;
                        let hi = (15u8 - (i as u8 & 0xf)) & 0xf;
                        *byte = lo | (hi << 4);
                    }
                }
                GgmlType::Q4K => {
                    put_f16(blk, 0, if bi == 0 { 0.005 } else { -0.005 });
                    put_f16(blk, 2, 0.002);
                    for (i, byte) in blk[4..16].iter_mut().enumerate() {
                        *byte = (i as u8).wrapping_mul(19).wrapping_add(5);
                    }
                    for (i, byte) in blk[16..144].iter_mut().enumerate() {
                        *byte = ((i as u8) & 0xf) | (((15 - (i & 0xf)) as u8) << 4);
                    }
                }
                _ => {}
            }
        }
        let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).expect("upload w");
        let y = Tensor::zeros(&ctx, &[m * n], DType::F32).expect("alloc y");
        run(&ctx, |p| gemm(&ctx, p, &w, &tx, &y, m).expect("glm53::gemm"));
        let got = y.to_f32().expect("read y");
        assert_rows_match_cpu(
            &format!("glm53::gemm edge {ty:?}"),
            ty,
            &raw,
            &x,
            &got,
            m,
            n,
            k,
            &rows,
        );
    }

    // One-hot activation check: row r has x[r, r] = 1.0 (0 elsewhere) so
    // Y[r, c] equals the exact BF16-rounded decoded weight W[c, r]. Use K=256
    // so Q4_K (256-element super-blocks) and all other types are whole blocks.
    let (m_id, n_id, k_id) = (256usize, 64usize, 256usize);
    let mut x_id = vec![0.0f32; m_id * k_id];
    for r in 0..m_id {
        x_id[r * k_id + r] = 1.0;
    }
    let tx_id = Tensor::from_f32(&ctx, &x_id, &[m_id * k_id]).expect("upload x_id");
    for ty in [
        GgmlType::Q8_0,
        GgmlType::Q4K,
        GgmlType::Q4_0,
        GgmlType::Iq4Nl,
        GgmlType::Mxfp4,
        GgmlType::Nvfp4,
    ] {
        let raw = random_blocks(&mut rng, ty, n_id * k_id);
        let mut w_cpu = vec![0.0f32; n_id * k_id];
        dequantize(ty, &raw, &mut w_cpu).expect("dequantize one-hot");
        let w = QWeight::from_bytes(&ctx, &raw, ty, k_id, n_id).expect("upload w_id");
        let y = Tensor::zeros(&ctx, &[m_id * n_id], DType::F32).expect("alloc y_id");
        run(&ctx, |p| {
            gemm(&ctx, p, &w, &tx_id, &y, m_id).expect("glm53::gemm one-hot")
        });
        let got = y.to_f32().expect("read y_id");
        for r in 0..m_id {
            for c in 0..n_id {
                let want = round_bf16(w_cpu[c * k_id + r]);
                let g = got[r * n_id + c];
                assert_eq!(
                    g.to_bits(),
                    want.to_bits(),
                    "one-hot {ty:?} r={r} c={c}: got {g} ({:#010x}) != want {want} ({:#010x})",
                    g.to_bits(),
                    want.to_bits()
                );
            }
        }
    }
}

#[test]
fn qwen_gguf_moe_grouped_q8_0_and_q4_k_match_gather() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x51a1_0004);
    let (experts, k, ff, h, used) = (4usize, 256usize, 256usize, 256usize, 2usize);

    for ty in [GgmlType::Q8_0, GgmlType::Q4K] {
        let g_raw = random_blocks(&mut rng, ty, experts * ff * k);
        let u_raw = random_blocks(&mut rng, ty, experts * ff * k);
        let d_raw = random_blocks(&mut rng, ty, experts * h * ff);
        let wg = QWeight::from_bytes(&ctx, &g_raw, ty, k, experts * ff).expect("wg");
        let wu = QWeight::from_bytes(&ctx, &u_raw, ty, k, experts * ff).expect("wu");
        let wd = QWeight::from_bytes(&ctx, &d_raw, ty, ff, experts * h).expect("wd");

        // m = 16 exercises r64 tiles; m = 160 with 4 experts and used = 2 puts
        // 80 pairs per expert, exercising r128 tiles.
        for m in [16usize, 160usize] {
            let pairs = m * used;
            let x = f32s(&mut rng, m * k, -1.0, 1.0);
            let sh = f32s(&mut rng, m * h, -1.0, 1.0);
            let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[m * k]).expect("tx");
            let tsh = Tensor::from_f32_as_bf16(&ctx, &sh, &[m * h]).expect("tsh");
            let sel: Vec<u32> = (0..pairs).map(|p| (p % experts) as u32).collect();
            let scores = f32s(&mut rng, pairs, 0.1, 0.5);
            let sg = f32s(&mut rng, m, -1.0, 1.0);
            let tsel = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sel),
                &[pairs],
                DType::U32,
            )
            .expect("tsel");
            let tsc = Tensor::from_f32(&ctx, &scores, &[pairs]).expect("tsc");
            let tsg = Tensor::from_f32(&ctx, &sg, &[m]).expect("tsg");
            let act_ref =
                Tensor::zeros(&ctx, &[pairs * ff], DType::BF16).expect("act_ref");
            let out_ref = Tensor::zeros(&ctx, &[m * h], DType::BF16).expect("out_ref");
            let out_grp = Tensor::zeros(&ctx, &[m * h], DType::BF16).expect("out_grp");
            let sc =
                MoeGroupScratch::new(&ctx, pairs, experts, ff, h).expect("scratch");
            run(&ctx, |p| {
                moe_gate_up(&ctx, p, &wg, &wu, ff, &tx, &tsel, &act_ref, m, used)
                    .expect("moe_gate_up");
                p.memory_barrier().expect("barrier");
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
                .expect("moe_down");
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
                .expect("moe_grouped");
            });
            let got = out_grp.to_f32().expect("read out_grp");
            let want = out_ref.to_f32().expect("read out_ref");
            let rms_want =
                (want.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>()
                    / want.len() as f64)
                    .sqrt();
            let rms_diff = (got
                .iter()
                .zip(&want)
                .map(|(&g, &w)| {
                    let d = f64::from(g) - f64::from(w);
                    d * d
                })
                .sum::<f64>()
                / want.len() as f64)
                .sqrt();
            assert!(
                rms_diff <= 1e-2 * rms_want.max(1e-3) + 1e-3,
                "qwen_gguf::moe_grouped {ty:?} m={m}: rms_diff={rms_diff:.6} rms_want={rms_want:.6}"
            );
            let max_diff = got
                .iter()
                .zip(&want)
                .map(|(&g, &w)| (g - w).abs())
                .fold(0.0f32, f32::max);
            assert!(
                f64::from(max_diff) <= 0.12 * rms_want.max(1e-2) + 2e-2,
                "qwen_gguf::moe_grouped {ty:?} m={m}: max_diff={max_diff:.6} rms_want={rms_want:.6}"
            );
        }
    }
}

#[test]
#[ignore = "timing only"]
fn prefill_quant_gemm_timing() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x51a1_7100);

    // Dense gemm_bx (Q8_0, Q4_K).
    for m in [1024usize, 4096usize] {
        for (ty, k, n) in [
            (GgmlType::Q8_0, 4096usize, 8192usize),
            (GgmlType::Q8_0, 2048, 4096),
            (GgmlType::Q4K, 4096, 8192),
            (GgmlType::Q4K, 2048, 4096),
        ] {
            let raw = random_blocks(&mut rng, ty, n * k);
            let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).expect("w");
            let xb = Tensor::from_f32_as_bf16(
                &ctx,
                &f32s(&mut rng, m * k, -1.0, 1.0),
                &[m * k],
            )
            .expect("xb");
            let y = Tensor::zeros(&ctx, &[m * n], DType::F32).expect("y");
            run(&ctx, |p| gemm_bx(&ctx, p, &w, &xb, &y, m).expect("warmup"));
            let mut best = f64::MAX;
            for _ in 0..3 {
                let pass = ctx.begin().expect("begin");
                for _ in 0..4 {
                    gemm_bx(&ctx, &pass, &w, &xb, &y, m).expect("gemm_bx");
                }
                let t = Instant::now();
                pass.commit_wait().expect("wait");
                best = best.min(t.elapsed().as_secs_f64() / 4.0);
            }
            println!(
                "glm53::gemm_bx {ty:5?} m={m:4} k={k:4} n={n:4}: {:8.1} us  {:5.1} TFLOP/s",
                best * 1e6,
                2.0 * (m as f64) * (n as f64) * (k as f64) / best / 1e12
            );
        }
    }

    // Dense gemm (Q4_0, IQ4_NL, MXFP4, NVFP4).
    for m in [1024usize, 4096usize] {
        for (ty, k, n) in [
            (GgmlType::Q4_0, 2048usize, 4096usize),
            (GgmlType::Iq4Nl, 2048, 4096),
            (GgmlType::Mxfp4, 2048, 4096),
            (GgmlType::Nvfp4, 2048, 4096),
        ] {
            let raw = random_blocks(&mut rng, ty, n * k);
            let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).expect("w");
            let x = Tensor::from_f32(&ctx, &f32s(&mut rng, m * k, -1.0, 1.0), &[m * k])
                .expect("x");
            let y = Tensor::zeros(&ctx, &[m * n], DType::F32).expect("y");
            run(&ctx, |p| gemm(&ctx, p, &w, &x, &y, m).expect("warmup"));
            let mut best = f64::MAX;
            for _ in 0..3 {
                let pass = ctx.begin().expect("begin");
                for _ in 0..4 {
                    gemm(&ctx, &pass, &w, &x, &y, m).expect("gemm");
                }
                let t = Instant::now();
                pass.commit_wait().expect("wait");
                best = best.min(t.elapsed().as_secs_f64() / 4.0);
            }
            println!(
                "glm53::gemm    {ty:5?} m={m:4} k={k:4} n={n:4}: {:8.1} us  {:5.1} TFLOP/s",
                best * 1e6,
                2.0 * (m as f64) * (n as f64) * (k as f64) / best / 1e12
            );
        }
    }

    // Qwen grouped MoE (Q8_0, Q4_K).
    let (experts, k, ff, h, used) = (32usize, 2048usize, 2048usize, 2048usize, 4usize);
    for ty in [GgmlType::Q8_0, GgmlType::Q4K] {
        let g_raw = random_blocks(&mut rng, ty, experts * ff * k);
        let u_raw = random_blocks(&mut rng, ty, experts * ff * k);
        let d_raw = random_blocks(&mut rng, ty, experts * h * ff);
        let wg = QWeight::from_bytes(&ctx, &g_raw, ty, k, experts * ff).expect("wg");
        let wu = QWeight::from_bytes(&ctx, &u_raw, ty, k, experts * ff).expect("wu");
        let wd = QWeight::from_bytes(&ctx, &d_raw, ty, ff, experts * h).expect("wd");
        for m in [1024usize, 4096usize] {
            let pairs = m * used;
            let tx = Tensor::from_f32_as_bf16(
                &ctx,
                &f32s(&mut rng, m * k, -1.0, 1.0),
                &[m * k],
            )
            .expect("tx");
            let tsh = Tensor::from_f32_as_bf16(
                &ctx,
                &f32s(&mut rng, m * h, -1.0, 1.0),
                &[m * h],
            )
            .expect("tsh");
            let sel: Vec<u32> = (0..pairs).map(|p| (p % experts) as u32).collect();
            let tsel = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sel),
                &[pairs],
                DType::U32,
            )
            .expect("tsel");
            let tsc =
                Tensor::from_f32(&ctx, &f32s(&mut rng, pairs, 0.1, 0.5), &[pairs])
                    .expect("tsc");
            let tsg = Tensor::from_f32(&ctx, &f32s(&mut rng, m, -1.0, 1.0), &[m])
                .expect("tsg");
            let out = Tensor::zeros(&ctx, &[m * h], DType::BF16).expect("out");
            let sc =
                MoeGroupScratch::new(&ctx, pairs, experts, ff, h).expect("scratch");
            run(&ctx, |p| {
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
                    &out,
                    &sc,
                    None,
                    m,
                    used,
                    experts,
                )
                .expect("warmup");
            });
            let mut best = f64::MAX;
            for _ in 0..3 {
                let pass = ctx.begin().expect("begin");
                for _ in 0..2 {
                    moe_grouped(
                        &ctx,
                        &pass,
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
                    .expect("moe_grouped");
                }
                let t = Instant::now();
                pass.commit_wait().expect("wait");
                best = best.min(t.elapsed().as_secs_f64() / 2.0);
            }
            println!(
                "qwen_gguf::moe_grouped {ty:5?} m={m:4} e={experts} k={k} ff={ff} h={h}: {:8.1} us",
                best * 1e6
            );
        }
    }
}
