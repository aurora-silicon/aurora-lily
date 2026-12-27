//! Parity tests and a timing probe for the Round 2 generic engine
//! optimizations:
//!
//! - Vectorized `glm53::to_bf16`, `glm53::swiglu`, `glm53::add`, and
//!   single-pass/two-pass `glm53::rmsnorm` (with scalar fallback checks).
//! - Vectorized `glm53::gemm` and `glm53::gemm_bx` for `Q5_K` and `Q6_K`.
//! - Vectorized `gm_decode8` decoders in `gemma4_gemm.comp` (`Q5_K`, `Q8_0`,
//!   `Q4_K`, `Q6_K`, `IQ4_NL`).
#![cfg(target_os = "linux")]

#[path = "support/splash.rs"]
mod splash;

use std::time::Instant;

use half::{bf16, f16};
use lily::gguf::{GgmlType, dequantize};
use lily::kernels::gemma4::{MoeGroupScratch as GemmaMoeScratch, moe_grouped};
use lily::kernels::glm53::{
    QWeight, add, gemm, gemm_bx, moe_down, moe_gate_up, rmsnorm, swiglu, to_bf16,
};
use lily::metal::{ComputePass, MetalContext};
use lily::refops::gelu_tanh;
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
            GgmlType::Q8_0 | GgmlType::Q4_0 => {
                put_f16(blk, 0, rng.gen_range(0.001..0.02))
            }
            GgmlType::Iq4Nl => put_f16(blk, 0, rng.gen_range(0.001..0.01)),
            GgmlType::Q4K | GgmlType::Q5K => {
                put_f16(blk, 0, rng.gen_range(0.001..0.01));
                put_f16(blk, 2, rng.gen_range(0.001..0.01));
            }
            GgmlType::Q6K => put_f16(blk, 208, rng.gen_range(0.001..0.01)),
            other => panic!("unexpected type {other:?}"),
        }
    }
    b
}

fn decode_all(ty: GgmlType, raw: &[u8]) -> Vec<f32> {
    let mut w = vec![0.0f32; raw.len() / ty.block_bytes() * ty.block_values()];
    dequantize(ty, raw, &mut w).expect("dequantize");
    w
}

fn round_bf16(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn cpu_swiglu(g: f32, u: f32, limit: f32) -> f32 {
    let (g, u) =
        if limit > 1e-6 { (g.min(limit), u.clamp(-limit, limit)) } else { (g, u) };
    g / (1.0 + (-g).exp()) * u
}

fn cpu_rmsnorm(x: &[f32], w: Option<&[f32]>, m: usize, n: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        let xr = &x[r * n..(r + 1) * n];
        let ss: f64 = xr.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let scale = (1.0 / (ss / n as f64 + f64::from(eps)).sqrt()) as f32;
        for c in 0..n {
            let v = xr[c] * scale;
            out[r * n + c] = w.map_or(v, |wv| v * wv[c]);
        }
    }
    out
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

struct GemmCheck<'a> {
    label: &'a str,
    ty: GgmlType,
    raw: &'a [u8],
    x: &'a [f32],
    got: &'a [f32],
    m: usize,
    n: usize,
    k: usize,
}

fn assert_rows_match_cpu(c: &GemmCheck<'_>, check_rows: &[usize]) {
    let w_bf: Vec<f32> = decode_all(c.ty, c.raw).into_iter().map(round_bf16).collect();
    let x_bf: Vec<f32> = c.x.iter().map(|&v| round_bf16(v)).collect();
    for &row in check_rows {
        assert!(row < c.m, "{}: row {row} >= m {}", c.label, c.m);
        let xr = &x_bf[row * c.k..(row + 1) * c.k];
        let want: Vec<f32> =
            (0..c.n).map(|col| dot(&w_bf[col * c.k..(col + 1) * c.k], xr)).collect();
        let got_row = &c.got[row * c.n..(row + 1) * c.n];
        assert_close(got_row, &want, 1e-3, 1e-3, &format!("{} row={row}", c.label));
    }
}

fn bf16_special_values(rng: &mut StdRng, n: usize) -> Vec<f32> {
    let mut v = f32s(rng, n, -10.0, 10.0);
    let specials = [
        0.0f32,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7f80_0001), // positive sNaN
        f32::from_bits(0xff80_0042), // negative NaN with payload
        f32::from_bits(0x0000_0001), // smallest positive subnormal
        f32::from_bits(0x8000_0001), // smallest negative subnormal
        f32::from_bits(0x007f_ffff), // largest positive subnormal
        f32::from_bits(0x807f_ffff), // largest negative subnormal
        f32::from_bits(0x0080_0000), // smallest positive normal
        f32::from_bits(0x3f80_8000), // exact tie -> even (rounds down)
        f32::from_bits(0x3f81_8000), // exact tie -> odd (rounds up)
        f32::from_bits(0x3f80_8001), // just above tie (rounds up)
        f32::from_bits(0xbf80_8000), // negative exact tie -> even
        f32::from_bits(0xbf81_8000), // negative exact tie -> odd
        f32::from_bits(0x7f7f_ffff), // max finite f32 (overflows bf16 to +inf)
        f32::from_bits(0xff7f_ffff), // min finite f32 (overflows bf16 to -inf)
    ];
    for (i, &val) in specials.iter().enumerate() {
        v[i] = val;
        // Also place specials at odd/tail indices near the end of the buffer.
        v[n - 1 - i] = val;
    }
    v
}

#[test]
fn glm53_vec4_elementwise_and_rmsnorm_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x2a01_0001);

    // to_bf16: exact bit-for-bit vs half::bf16::from_f32 (4096 aligned + 4098 odd pair).
    for n in [4096usize, 4098] {
        let x = bf16_special_values(&mut rng, n);
        let tx = Tensor::from_f32(&ctx, &x, &[n]).expect("upload to_bf16 x");
        let tout = Tensor::zeros(&ctx, &[n], DType::BF16).expect("alloc to_bf16 out");
        run(&ctx, |p| to_bf16(&ctx, p, &tx, &tout, n).expect("glm53::to_bf16"));
        let got: &[u16] = bytemuck::cast_slice(tout.contents());
        assert_eq!(got.len(), n);
        for (i, (&g, &xv)) in got.iter().zip(&x).enumerate() {
            let want = bf16::from_f32(xv).to_bits();
            assert_eq!(
                g,
                want,
                "to_bf16 n={n}[{i}] (x={xv} {:#010x}): got {g:#06x}, want {want:#06x}",
                xv.to_bits()
            );
        }
    }
    // Also check a 4-byte-aligned, 8-byte-misaligned BF16 destination view (start=2).
    {
        let n = 4096usize;
        let x = bf16_special_values(&mut rng, n);
        let tx = Tensor::from_f32(&ctx, &x, &[n]).expect("upload to_bf16 view x");
        let backing =
            Tensor::zeros(&ctx, &[n + 4], DType::BF16).expect("alloc to_bf16 backing");
        let tout = backing.view(2, &[n]).expect("4-byte aligned bf16 view");
        run(&ctx, |p| to_bf16(&ctx, p, &tx, &tout, n).expect("glm53::to_bf16 view"));
        let all: &[u16] = bytemuck::cast_slice(backing.contents());
        assert_eq!(&all[..2], &[0u16, 0u16], "to_bf16 view prefix clobbered");
        assert_eq!(&all[n + 2..], &[0u16, 0u16], "to_bf16 view suffix clobbered");
        for (i, (&g, &xv)) in all[2..2 + n].iter().zip(&x).enumerate() {
            let want = bf16::from_f32(xv).to_bits();
            assert_eq!(
                g,
                want,
                "to_bf16 view[{i}] (x={xv} {:#010x}): got {g:#06x}, want {want:#06x}",
                xv.to_bits()
            );
        }
    }

    // swiglu: limit 0.0 and 7.0, n = 4096 (vec4) and 4099 (tail fallback).
    for n in [4096usize, 4099] {
        let g = f32s(&mut rng, n, -12.0, 12.0);
        let u = f32s(&mut rng, n, -12.0, 12.0);
        let tg = Tensor::from_f32(&ctx, &g, &[n]).expect("upload g");
        let tu = Tensor::from_f32(&ctx, &u, &[n]).expect("upload u");
        for limit in [0.0f32, 7.0] {
            let tout = Tensor::zeros(&ctx, &[n], DType::F32).expect("alloc swiglu out");
            run(&ctx, |p| swiglu(&ctx, p, &tg, &tu, &tout, n, limit).expect("swiglu"));
            let got = tout.to_f32().expect("read swiglu");
            let want: Vec<f32> =
                g.iter().zip(&u).map(|(&gv, &uv)| cpu_swiglu(gv, uv, limit)).collect();
            assert_close(
                &got,
                &want,
                1e-5,
                1e-5,
                &format!("swiglu n={n} limit={limit}"),
            );
        }
    }

    // add: n = 4096 (vec4) and 4099 (tail fallback).
    for n in [4096usize, 4099] {
        let a = f32s(&mut rng, n, -5.0, 5.0);
        let b = f32s(&mut rng, n, -5.0, 5.0);
        let ta = Tensor::from_f32(&ctx, &a, &[n]).expect("upload a");
        let tb = Tensor::from_f32(&ctx, &b, &[n]).expect("upload b");
        let tout = Tensor::zeros(&ctx, &[n], DType::F32).expect("alloc add out");
        run(&ctx, |p| add(&ctx, p, &ta, &tb, &tout, n).expect("glm53::add"));
        let got = tout.to_f32().expect("read add");
        let want: Vec<f32> = a.iter().zip(&b).map(|(&av, &bv)| av + bv).collect();
        assert_close(&got, &want, 1e-6, 1e-6, &format!("add n={n}"));
    }

    // rmsnorm: single-pass register-cached (1028, 2048, 4096, 5120, 8192),
    // two-pass vec4 (8196, 12288), and scalar fallback (257), with and without w.
    let m = 3usize;
    let eps = 1e-5f32;
    for n in [1028usize, 2048, 4096, 5120, 8192, 8196, 12288, 257] {
        let x = f32s(&mut rng, m * n, -2.0, 2.0);
        let w = f32s(&mut rng, n, 0.2, 2.0);
        let tx = Tensor::from_f32(&ctx, &x, &[m * n]).expect("upload rmsnorm x");
        let tw = Tensor::from_f32(&ctx, &w, &[n]).expect("upload rmsnorm w");
        for use_w in [false, true] {
            let tout =
                Tensor::zeros(&ctx, &[m * n], DType::F32).expect("alloc rms out");
            run(&ctx, |p| {
                rmsnorm(&ctx, p, &tx, use_w.then_some(&tw), &tout, m, n, eps)
                    .expect("rmsnorm")
            });
            let got = tout.to_f32().expect("read rmsnorm");
            let want = cpu_rmsnorm(&x, use_w.then_some(w.as_slice()), m, n, eps);
            assert_close(&got, &want, 1e-5, 1e-5, &format!("rmsnorm n={n} w={use_w}"));
        }
    }
}

#[test]
fn glm53_gemm_q5_k_and_q6_k_match_cpu_and_bx() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x2a01_0002);
    let (m, n, k) = (256usize, 256usize, 512usize);
    let x = f32s(&mut rng, m * k, -1.0, 1.0);
    let tx = Tensor::from_f32(&ctx, &x, &[m * k]).expect("upload x");
    let txb = Tensor::zeros(&ctx, &[m * k], DType::BF16).expect("alloc xb");
    run(&ctx, |p| to_bf16(&ctx, p, &tx, &txb, m * k).expect("to_bf16"));
    let sample_rows: Vec<usize> = (0..m).step_by(31).chain([63, 127, 255]).collect();

    for ty in [GgmlType::Q5K, GgmlType::Q6K] {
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
            &GemmCheck {
                label: &format!("glm53::gemm_bx {ty:?} {m}x{n}x{k}"),
                ty,
                raw: &raw,
                x: &x,
                got: &got_bx,
                m,
                n,
                k,
            },
            &sample_rows,
        );
    }

    // Edge-value and one-hot identity decode checks for Q5_K and Q6_K.
    let (m_id, n_id, k_id) = (256usize, 64usize, 256usize);
    let mut x_id = vec![0.0f32; m_id * k_id];
    for r in 0..m_id {
        x_id[r * k_id + r] = 1.0;
    }
    let tx_id = Tensor::from_f32(&ctx, &x_id, &[m_id * k_id]).expect("upload x_id");
    let txb_id = Tensor::zeros(&ctx, &[m_id * k_id], DType::BF16).expect("alloc xb_id");
    run(&ctx, |p| to_bf16(&ctx, p, &tx_id, &txb_id, m_id * k_id).expect("to_bf16 id"));

    for ty in [GgmlType::Q5K, GgmlType::Q6K] {
        let mut raw = random_blocks(&mut rng, ty, n_id * k_id);
        let bb = ty.block_bytes();
        for (bi, blk) in raw.chunks_exact_mut(bb).take(4).enumerate() {
            match ty {
                GgmlType::Q5K => {
                    put_f16(blk, 0, if bi % 2 == 0 { 0.005 } else { -0.005 });
                    put_f16(blk, 2, if bi < 2 { 0.002 } else { 0.0 });
                    for (i, byte) in blk[4..16].iter_mut().enumerate() {
                        *byte = if bi == 0 { 0x3f } else { (i as u8).wrapping_mul(23) };
                    }
                    for (i, byte) in blk[16..48].iter_mut().enumerate() {
                        *byte = if bi == 0 { 0xff } else { (i as u8).wrapping_mul(55) };
                    }
                    for (i, byte) in blk[48..176].iter_mut().enumerate() {
                        *byte = ((i as u8) & 0xf) | (((15 - (i & 0xf)) as u8) << 4);
                    }
                }
                GgmlType::Q6K => {
                    put_f16(blk, 208, if bi % 2 == 0 { 0.005 } else { -0.005 });
                    for (i, byte) in blk[0..128].iter_mut().enumerate() {
                        *byte = ((i as u8) & 0xf) | (((15 - (i & 0xf)) as u8) << 4);
                    }
                    for (i, byte) in blk[128..192].iter_mut().enumerate() {
                        *byte = match (i + bi) % 4 {
                            0 => 0x00,
                            1 => 0x55,
                            2 => 0xaa,
                            _ => 0xff,
                        };
                    }
                    for (i, byte) in blk[192..208].iter_mut().enumerate() {
                        *byte = match i % 5 {
                            0 => 0x80, // -128
                            1 => 0xff, // -1
                            2 => 0x00, // 0
                            3 => 0x01, // 1
                            _ => 0x7f, // 127
                        };
                    }
                }
                _ => unreachable!(),
            }
        }
        let w_cpu = decode_all(ty, &raw);
        let w = QWeight::from_bytes(&ctx, &raw, ty, k_id, n_id).expect("upload w_id");
        let y_f32 =
            Tensor::zeros(&ctx, &[m_id * n_id], DType::F32).expect("alloc y_f32");
        let y_bx = Tensor::zeros(&ctx, &[m_id * n_id], DType::F32).expect("alloc y_bx");
        run(&ctx, |p| {
            gemm(&ctx, p, &w, &tx_id, &y_f32, m_id).expect("gemm one-hot");
            gemm_bx(&ctx, p, &w, &txb_id, &y_bx, m_id).expect("gemm_bx one-hot");
        });
        let got_f32 = y_f32.to_f32().expect("read y_f32 id");
        let got_bx = y_bx.to_f32().expect("read y_bx id");
        for r in 0..m_id {
            for c in 0..n_id {
                let want = round_bf16(w_cpu[c * k_id + r]);
                let gf = got_f32[r * n_id + c];
                let gb = got_bx[r * n_id + c];
                assert_eq!(
                    gf.to_bits(),
                    gb.to_bits(),
                    "one-hot bx mismatch {ty:?} r={r} c={c}: {gf} vs {gb}"
                );
                assert!(
                    (gf == 0.0 && want == 0.0) || gf.to_bits() == want.to_bits(),
                    "one-hot {ty:?} r={r} c={c}: got {gf} ({:#010x}) != want {want} ({:#010x})",
                    gf.to_bits(),
                    want.to_bits()
                );
            }
        }
    }
}

#[test]
fn gemma4_moe_grouped_vectorized_decoders_match_cpu() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x2a01_0003);
    // hid and ff are multiples of 256 so all K-quants form whole super-blocks.
    // m = 160, used = 4, ne = 8 gives 80 pairs per expert (> 64-row tile).
    let (hid, ff, ne, used, m) = (512usize, 256usize, 8usize, 4usize, 160usize);
    let pairs = [
        (GgmlType::Q5K, GgmlType::Q8_0),
        (GgmlType::Q4K, GgmlType::Q6K),
        (GgmlType::Q6K, GgmlType::Iq4Nl),
        (GgmlType::Q8_0, GgmlType::Q4K),
        (GgmlType::Iq4Nl, GgmlType::Q5K),
    ];

    // These aligned, row-major fixtures can select INT8 independently for
    // gate/up and down. IQ4_NL still uses BF16 on either side of a mixed pair.
    let int8 = ctx.matrix16_int8()
        && std::env::var_os("LILY_INT8_MOE").is_none_or(|v| v != "0");
    let weights = |ty, raw: &[u8], i8: bool| {
        let mut w = decode_all(ty, raw);
        if !i8 {
            w.iter_mut().for_each(|v| *v = round_bf16(*v));
        }
        w
    };
    let activation = |row: &[f32], i8: bool| {
        if i8 {
            splash::splash_dequant_row(row)
        } else {
            row.iter().copied().map(round_bf16).collect()
        }
    };
    for (gt, dt) in pairs {
        let gu_raw = random_blocks(&mut rng, gt, ne * 2 * ff * hid);
        let dn_raw = random_blocks(&mut rng, dt, ne * hid * ff);
        let gu = QWeight::from_bytes(&ctx, &gu_raw, gt, hid, ne * 2 * ff).expect("gu");
        let dn = QWeight::from_bytes(&ctx, &dn_raw, dt, ff, ne * hid).expect("dn");
        let gu_i8 = int8 && gt != GgmlType::Iq4Nl;
        let dn_i8 = int8 && dt != GgmlType::Iq4Nl;
        let guw = weights(gt, &gu_raw, gu_i8);
        let dnw = weights(dt, &dn_raw, dn_i8);

        let x = f32s(&mut rng, m * hid, -1.0, 1.0);
        let sel: Vec<u32> =
            (0..m * used).map(|i| ((i * 5 + i / used) % ne) as u32).collect();
        let wts = f32s(&mut rng, m * used, 0.05, 0.25);
        let tx = Tensor::from_f32(&ctx, &x, &[m * hid]).expect("tx");
        let ts = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel),
            &[m * used],
            DType::U32,
        )
        .expect("ts");
        let tw = Tensor::from_f32(&ctx, &wts, &[m * used]).expect("tw");
        let out = Tensor::zeros(&ctx, &[m * hid], DType::F32).expect("out");
        let sc = GemmaMoeScratch::new(&ctx, m, used, ne, ff, hid).expect("scratch");
        run(&ctx, |p| {
            moe_grouped(&ctx, p, &gu, &dn, ff, &tx, &ts, &tw, &out, &sc, m, used, ne)
                .expect("gemma4::moe_grouped")
        });
        let got = out.to_f32().expect("read out");
        let mut counts = vec![0usize; ne];
        for &e in &sel {
            counts[e as usize] += 1;
        }
        assert!(counts.iter().all(|&c| c > 64), "{counts:?}");

        for i in 0..m {
            let xb = activation(&x[i * hid..(i + 1) * hid], gu_i8);
            let (mut want, mut bound) = (vec![0.0f32; hid], vec![0.0f32; hid]);
            for s in 0..used {
                let e = sel[i * used + s] as usize;
                let w = &guw[e * 2 * ff * hid..(e + 1) * 2 * ff * hid];
                let v: Vec<f32> = (0..ff)
                    .map(|j| {
                        let g = dot(&w[j * hid..(j + 1) * hid], &xb);
                        let u = dot(&w[(ff + j) * hid..(ff + j + 1) * hid], &xb);
                        wts[i * used + s] * (gelu_tanh(g) * u)
                    })
                    .collect();
                let v = activation(&v, dn_i8);
                for r in 0..hid {
                    let d = &dnw[(e * hid + r) * ff..(e * hid + r + 1) * ff];
                    want[r] += dot(d, &v);
                    bound[r] +=
                        d.iter().zip(&v).map(|(a, b)| (a * b).abs()).sum::<f32>();
                }
            }
            for r in 0..hid {
                let err = (got[i * hid + r] - want[r]).abs();
                let tol = bound[r] * (2f32.powi(-7) + 1e-5) + 1e-7;
                assert!(
                    err <= tol,
                    "gemma4::moe_grouped {gt:?}/{dt:?} row {i} col {r}: {} vs {} (err {err}, tol {tol})",
                    got[i * hid + r],
                    want[r]
                );
            }
        }
    }
}

#[test]
fn glm53_moe_direct_dot_q4_k_and_q8_0_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x2a01_0004);
    let (m, used, ne, k, ff, h) =
        (3usize, 4usize, 8usize, 1280usize, 256usize, 261usize);
    let slots = m * used;
    let x = f32s(&mut rng, m * k, -1.0, 1.0);
    let sel: Vec<u32> = (0..slots).map(|s| ((s * 3 + s / used) % ne) as u32).collect();
    let wts = f32s(&mut rng, slots, 0.05, 0.3);
    let add_vec = f32s(&mut rng, m * h, -1.0, 1.0);
    let tx = Tensor::from_f32(&ctx, &x, &[m * k]).expect("tx");
    let ts = Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[slots], DType::U32)
        .expect("ts");
    let tw = Tensor::from_f32(&ctx, &wts, &[slots]).expect("tw");
    let tadd = Tensor::from_f32(&ctx, &add_vec, &[m * h]).expect("tadd");

    for ty in [GgmlType::Q4K, GgmlType::Q8_0] {
        let g_raw = random_blocks(&mut rng, ty, ne * ff * k);
        let u_raw = random_blocks(&mut rng, ty, ne * ff * k);
        let d_raw = random_blocks(&mut rng, ty, ne * h * ff);
        let g_cpu = decode_all(ty, &g_raw);
        let u_cpu = decode_all(ty, &u_raw);
        let d_cpu = decode_all(ty, &d_raw);
        let gate = QWeight::from_bytes(&ctx, &g_raw, ty, k, ne * ff).expect("gate");
        let up = QWeight::from_bytes(&ctx, &u_raw, ty, k, ne * ff).expect("up");
        let down = QWeight::from_bytes(&ctx, &d_raw, ty, ff, ne * h).expect("down");

        for limit in [0.0f32, 7.0] {
            let mid = Tensor::zeros(&ctx, &[slots * ff], DType::F32).expect("mid");
            run(&ctx, |p| {
                moe_gate_up(
                    &ctx, p, &gate, &up, ff, &tx, &ts, &tw, &mid, m, used, limit,
                )
                .expect("glm53::moe_gate_up")
            });
            let got_mid = mid.to_f32().expect("read mid");
            let mut want_mid = vec![0.0f32; slots * ff];
            for slot in 0..slots {
                let row = slot / used;
                let e = sel[slot] as usize;
                let xr = &x[row * k..(row + 1) * k];
                for r in 0..ff {
                    let gr = &g_cpu[(e * ff + r) * k..(e * ff + r + 1) * k];
                    let ur = &u_cpu[(e * ff + r) * k..(e * ff + r + 1) * k];
                    want_mid[slot * ff + r] =
                        wts[slot] * cpu_swiglu(dot(gr, xr), dot(ur, xr), limit);
                }
            }
            assert_close(
                &got_mid,
                &want_mid,
                5e-4,
                5e-4,
                &format!("glm53::moe_gate_up {ty:?} limit={limit}"),
            );

            for has_add in [false, true] {
                let out = Tensor::zeros(&ctx, &[m * h], DType::F32).expect("out");
                run(&ctx, |p| {
                    moe_down(
                        &ctx,
                        p,
                        &down,
                        h,
                        &mid,
                        &ts,
                        has_add.then_some(&tadd),
                        &out,
                        m,
                        used,
                    )
                    .expect("glm53::moe_down")
                });
                let got_out = out.to_f32().expect("read out");
                let mut want_out = vec![0.0f32; m * h];
                for row in 0..m {
                    for r in 0..h {
                        let mut acc = 0.0f32;
                        for s in 0..used {
                            let slot = row * used + s;
                            let e = sel[slot] as usize;
                            let dr = &d_cpu[(e * h + r) * ff..(e * h + r + 1) * ff];
                            acc += dot(dr, &got_mid[slot * ff..(slot + 1) * ff]);
                        }
                        if has_add {
                            acc += add_vec[row * h + r];
                        }
                        want_out[row * h + r] = acc;
                    }
                }
                assert_close(
                    &got_out,
                    &want_out,
                    1e-4,
                    1e-4,
                    &format!("glm53::moe_down {ty:?} limit={limit} has_add={has_add}"),
                );
            }
        }
    }
}

fn time_pass(ctx: &MetalContext, iters: usize, f: impl Fn(&ComputePass<'_>)) -> f64 {
    run(ctx, &f);
    let mut best = f64::MAX;
    for _ in 0..3 {
        let pass = ctx.begin().expect("begin");
        for _ in 0..iters {
            f(&pass);
        }
        let t = Instant::now();
        pass.commit_wait().expect("commit_wait");
        best = best.min(t.elapsed().as_secs_f64() / iters as f64);
    }
    best
}

#[test]
#[ignore = "timing only"]
fn r2_elementwise_and_gemma4_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x2a01_7100);

    // Elementwise and RMSNorm timing.
    {
        let n = 4096usize * 4096;
        let x = Tensor::from_f32(&ctx, &f32s(&mut rng, n, -2.0, 2.0), &[n]).expect("x");
        let b = Tensor::from_f32(&ctx, &f32s(&mut rng, n, -2.0, 2.0), &[n]).expect("b");
        let out_f32 = Tensor::zeros(&ctx, &[n], DType::F32).expect("out_f32");
        let out_bf16 = Tensor::zeros(&ctx, &[n], DType::BF16).expect("out_bf16");
        let w = Tensor::from_f32(&ctx, &f32s(&mut rng, 4096, 0.5, 1.5), &[4096])
            .expect("w");

        let us_bf16 = time_pass(&ctx, 16, |p| {
            to_bf16(&ctx, p, &x, &out_bf16, n).expect("to_bf16")
        }) * 1e6;
        println!("glm53::to_bf16  4096x4096 : {us_bf16:8.1} us");

        let us_add =
            time_pass(&ctx, 16, |p| add(&ctx, p, &x, &b, &out_f32, n).expect("add"))
                * 1e6;
        println!("glm53::add      4096x4096 : {us_add:8.1} us");

        let us_rms = time_pass(&ctx, 16, |p| {
            rmsnorm(&ctx, p, &x, Some(&w), &out_f32, 4096, 4096, 1e-5).expect("rmsnorm")
        }) * 1e6;
        println!("glm53::rmsnorm  4096x4096 : {us_rms:8.1} us");

        let n_sw = 4096usize * 12288;
        let g = Tensor::from_f32(&ctx, &f32s(&mut rng, n_sw, -4.0, 4.0), &[n_sw])
            .expect("g");
        let u = Tensor::from_f32(&ctx, &f32s(&mut rng, n_sw, -4.0, 4.0), &[n_sw])
            .expect("u");
        let o_sw = Tensor::zeros(&ctx, &[n_sw], DType::F32).expect("o_sw");
        let us_sw = time_pass(&ctx, 8, |p| {
            swiglu(&ctx, p, &g, &u, &o_sw, n_sw, 7.0).expect("swiglu")
        }) * 1e6;
        println!("glm53::swiglu   4096x12288: {us_sw:8.1} us");
    }

    // glm53::moe_gate_up and glm53::moe_down (Q4_K, Q8_0) at decode shape.
    {
        let (m, used, ne, k, ff, h) =
            (1usize, 8usize, 32usize, 2048usize, 2048usize, 2048usize);
        let slots = m * used;
        let x = Tensor::from_f32(&ctx, &f32s(&mut rng, m * k, -1.0, 1.0), &[m * k])
            .expect("moe x");
        let sel: Vec<u32> = (0..slots).map(|s| ((s * 3) % ne) as u32).collect();
        let ts =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[slots], DType::U32)
                .expect("moe sel");
        let tw = Tensor::from_f32(&ctx, &f32s(&mut rng, slots, 0.05, 0.25), &[slots])
            .expect("moe w");
        let mid = Tensor::zeros(&ctx, &[slots * ff], DType::F32).expect("moe mid");
        let out = Tensor::zeros(&ctx, &[m * h], DType::F32).expect("moe out");
        for ty in [GgmlType::Q4K, GgmlType::Q8_0] {
            let gate = QWeight::from_bytes(
                &ctx,
                &random_blocks(&mut rng, ty, ne * ff * k),
                ty,
                k,
                ne * ff,
            )
            .expect("moe gate");
            let up = QWeight::from_bytes(
                &ctx,
                &random_blocks(&mut rng, ty, ne * ff * k),
                ty,
                k,
                ne * ff,
            )
            .expect("moe up");
            let down = QWeight::from_bytes(
                &ctx,
                &random_blocks(&mut rng, ty, ne * h * ff),
                ty,
                ff,
                ne * h,
            )
            .expect("moe down");
            let us_gu = time_pass(&ctx, 8, |p| {
                moe_gate_up(&ctx, p, &gate, &up, ff, &x, &ts, &tw, &mid, m, used, 0.0)
                    .expect("moe_gate_up")
            }) * 1e6;
            let us_dn = time_pass(&ctx, 8, |p| {
                moe_down(&ctx, p, &down, h, &mid, &ts, None, &out, m, used)
                    .expect("moe_down")
            }) * 1e6;
            println!(
                "glm53::moe_gate_up {ty:5?} e={ne} u={used} k={k} ff={ff}: {us_gu:8.1} us"
            );
            println!(
                "glm53::moe_down    {ty:5?} e={ne} u={used} ff={ff} h={h}: {us_dn:8.1} us"
            );
        }
    }

    if !ctx.matrix_units() {
        return;
    }

    // glm53::gemm_bx (Q5_K, Q6_K) at M=4096, N=2048, K=4096.
    {
        let (m, n, k) = (4096usize, 2048usize, 4096usize);
        let xb =
            Tensor::from_f32_as_bf16(&ctx, &f32s(&mut rng, m * k, -1.0, 1.0), &[m * k])
                .expect("xb");
        let y = Tensor::zeros(&ctx, &[m * n], DType::F32).expect("y");
        for ty in [GgmlType::Q5K, GgmlType::Q6K] {
            let raw = random_blocks(&mut rng, ty, n * k);
            let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).expect("w");
            let best = time_pass(&ctx, 4, |p| {
                gemm_bx(&ctx, p, &w, &xb, &y, m).expect("gemm_bx")
            });
            println!(
                "glm53::gemm_bx  {ty:5?} m={m} n={n} k={k}: {:8.1} us  {:5.1} TFLOP/s",
                best * 1e6,
                2.0 * (m as f64) * (n as f64) * (k as f64) / best / 1e12
            );
        }
    }

    // gemma4::moe_grouped (Q5_K, Q8_0).
    {
        let (hid, ff, ne, used, m) = (2816usize, 768usize, 32usize, 8usize, 1024usize);
        let pairs = m * used;
        let x = Tensor::from_f32(&ctx, &f32s(&mut rng, m * hid, -1.0, 1.0), &[m * hid])
            .expect("x");
        let sel: Vec<u32> = (0..pairs).map(|p| (p % ne) as u32).collect();
        let ts =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[pairs], DType::U32)
                .expect("ts");
        let tw = Tensor::from_f32(&ctx, &f32s(&mut rng, pairs, 0.05, 0.2), &[pairs])
            .expect("tw");
        let out = Tensor::zeros(&ctx, &[m * hid], DType::F32).expect("out");
        let sc = GemmaMoeScratch::new(&ctx, m, used, ne, ff, hid).expect("scratch");
        for (gt, dt) in
            [(GgmlType::Q5K, GgmlType::Q8_0), (GgmlType::Q8_0, GgmlType::Q5K)]
        {
            let gu = QWeight::from_bytes(
                &ctx,
                &random_blocks(&mut rng, gt, ne * 2 * ff * hid),
                gt,
                hid,
                ne * 2 * ff,
            )
            .expect("gu");
            let dn = QWeight::from_bytes(
                &ctx,
                &random_blocks(&mut rng, dt, ne * hid * ff),
                dt,
                ff,
                ne * hid,
            )
            .expect("dn");
            let best = time_pass(&ctx, 2, |p| {
                moe_grouped(&ctx, p, &gu, &dn, ff, &x, &ts, &tw, &out, &sc, m, used, ne)
                    .expect("gemma4::moe_grouped")
            });
            println!(
                "gemma4::moe_grouped {gt:5?}/{dt:5?} m={m} e={ne} h={hid} ff={ff}: {:8.1} us",
                best * 1e6
            );
        }
    }
}
