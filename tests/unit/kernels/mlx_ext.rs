use super::*;
use half::bf16;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn pack_mlx_affine_row(q: &[u32], bits: usize) -> Vec<u32> {
    assert!(q.len().is_multiple_of(32));
    let mask = (1u32 << bits) - 1;
    let mut out = Vec::with_capacity((q.len() / 32) * bits);
    match bits {
        2 => {
            for chunk in q.chunks_exact(16) {
                let mut w = 0u32;
                for (j, &v) in chunk.iter().enumerate() {
                    w |= (v & mask) << (2 * j);
                }
                out.push(w);
            }
        }
        3 => {
            for chunk in q.chunks_exact(32) {
                let mut w = [0u32; 3];
                for (j, &v) in chunk.iter().enumerate() {
                    let b = 3 * j;
                    let wi = b >> 5;
                    let bo = b & 31;
                    let val = v & mask;
                    w[wi] |= val << bo;
                    if bo > 29 {
                        w[wi + 1] |= val >> (32 - bo);
                    }
                }
                out.extend_from_slice(&w);
            }
        }
        5 => {
            for chunk in q.chunks_exact(32) {
                let mut w = [0u32; 5];
                for (j, &v) in chunk.iter().enumerate() {
                    let b = 5 * j;
                    let wi = b >> 5;
                    let bo = b & 31;
                    let val = v & mask;
                    w[wi] |= val << bo;
                    if bo > 27 {
                        w[wi + 1] |= val >> (32 - bo);
                    }
                }
                out.extend_from_slice(&w);
            }
        }
        6 => {
            for chunk in q.chunks_exact(16) {
                let mut w = [0u32; 3];
                for (j, &v) in chunk.iter().enumerate() {
                    let b = 6 * j;
                    let wi = b >> 5;
                    let bo = b & 31;
                    let val = v & mask;
                    w[wi] |= val << bo;
                    if bo > 26 {
                        w[wi + 1] |= val >> (32 - bo);
                    }
                }
                out.extend_from_slice(&w);
            }
        }
        _ => panic!("unsupported bits {bits}"),
    }
    out
}

fn unpack_mlx_affine_row(words: &[u32], bits: usize) -> Vec<u32> {
    assert!(words.len().is_multiple_of(bits));
    let mask = (1u32 << bits) - 1;
    let mut out = Vec::with_capacity((words.len() / bits) * 32);
    match bits {
        2 => {
            for &w in words {
                for j in 0..16 {
                    out.push((w >> (2 * j)) & mask);
                }
            }
        }
        3 => {
            for w in words.chunks_exact(3) {
                for j in 0..32 {
                    let b = 3 * j;
                    let wi = b >> 5;
                    let bo = b & 31;
                    let v = if bo <= 29 {
                        (w[wi] >> bo) & mask
                    } else {
                        ((w[wi] >> bo) | (w[wi + 1] << (32 - bo))) & mask
                    };
                    out.push(v);
                }
            }
        }
        5 => {
            for w in words.chunks_exact(5) {
                for j in 0..32 {
                    let b = 5 * j;
                    let wi = b >> 5;
                    let bo = b & 31;
                    let v = if bo <= 27 {
                        (w[wi] >> bo) & mask
                    } else {
                        ((w[wi] >> bo) | (w[wi + 1] << (32 - bo))) & mask
                    };
                    out.push(v);
                }
            }
        }
        6 => {
            for w in words.chunks_exact(3) {
                for j in 0..16 {
                    let b = 6 * j;
                    let wi = b >> 5;
                    let bo = b & 31;
                    let v = if bo <= 26 {
                        (w[wi] >> bo) & mask
                    } else {
                        ((w[wi] >> bo) | (w[wi + 1] << (32 - bo))) & mask
                    };
                    out.push(v);
                }
            }
        }
        _ => panic!("unsupported bits {bits}"),
    }
    out
}

fn fp8_e4m3fn_to_f32_ref(b: u8) -> f32 {
    if (b & 0x7f) == 0x7f {
        return f32::from_bits(0x7fc0_0000 | (u32::from(b & 0x80) << 24));
    }
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = u32::from((b >> 3) & 0x0f);
    let man = f32::from(b & 0x07);
    if exp == 0 {
        sign * (man / 8.0) * 2.0f32.powi(-6)
    } else {
        sign * (1.0 + man / 8.0) * 2.0f32.powi(exp as i32 - 7)
    }
}

fn e8m0_to_f32_ref(e: u8) -> f32 {
    match e {
        0 => f32::from_bits(0x0040_0000),
        255 => f32::NAN,
        _ => f32::from_bits(u32::from(e) << 23),
    }
}

fn f32_to_fp8_e4m3fn_ref(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7f;
    }
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for b in 0u8..=254 {
        if (b & 0x7f) == 0x7f {
            continue;
        }
        let v = fp8_e4m3fn_to_f32_ref(b);
        let err = (x - v).abs();
        if err < best_err {
            best_err = err;
            best = b;
        }
    }
    best
}

struct AffineHost {
    codes: Vec<u32>,
    scales: Vec<bf16>,
    biases: Vec<bf16>,
    dequant: Vec<f32>,
    rows: usize,
    k: usize,
    bits: usize,
    gs: usize,
}

impl AffineHost {
    fn random(rng: &mut StdRng, rows: usize, k: usize, bits: usize, gs: usize) -> Self {
        let qmax = (1u32 << bits) - 1;
        let groups = k / gs;
        let words_per_row = (k / 32) * bits;
        let mut codes = Vec::with_capacity(rows * words_per_row);
        let mut scales = Vec::with_capacity(rows * groups);
        let mut biases = Vec::with_capacity(rows * groups);
        let mut dequant = Vec::with_capacity(rows * k);
        let mut q_row = vec![0u32; k];
        for _ in 0..rows {
            for q in &mut q_row {
                *q = rng.gen_range(0..=qmax);
            }
            codes.extend(pack_mlx_affine_row(&q_row, bits));
            for g in 0..groups {
                let s = bf16::from_f32(rng.gen_range(0.01f32..0.08f32));
                let b = bf16::from_f32(rng.gen_range(-0.25f32..0.25f32));
                scales.push(s);
                biases.push(b);
                let sf = s.to_f32();
                let bf = b.to_f32();
                for j in 0..gs {
                    dequant.push(sf * q_row[g * gs + j] as f32 + bf);
                }
            }
        }
        Self { codes, scales, biases, dequant, rows, k, bits, gs }
    }

    fn upload(&self, ctx: &MetalContext) -> (Tensor, Tensor, Tensor) {
        let words_per_row = (self.k / 32) * self.bits;
        let groups = self.k / self.gs;
        let codes = Tensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&self.codes),
            &[self.rows, words_per_row],
            DType::U32,
        )
        .expect("codes");
        let scales = Tensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&self.scales),
            &[self.rows, groups],
            DType::BF16,
        )
        .expect("scales");
        let biases = Tensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&self.biases),
            &[self.rows, groups],
            DType::BF16,
        )
        .expect("biases");
        (codes, scales, biases)
    }
}

struct Mxfp8Host {
    codes: Vec<u8>,
    scales: Vec<u8>,
    dequant: Vec<f32>,
    rows: usize,
    k: usize,
}

impl Mxfp8Host {
    fn random(rng: &mut StdRng, rows: usize, k: usize) -> Self {
        let groups = k / 32;
        let mut codes = Vec::with_capacity(rows * k);
        let mut scales = Vec::with_capacity(rows * groups);
        let mut dequant = Vec::with_capacity(rows * k);
        for _ in 0..rows {
            for g in 0..groups {
                // Include e8m0 == 0 occasionally to verify OCP 2^-127 mapping.
                let e = if g % 17 == 0 && rng.gen_bool(0.2) {
                    0u8
                } else {
                    rng.gen_range(118u8..=130u8)
                };
                scales.push(e);
                let sf = e8m0_to_f32_ref(e);
                for _ in 0..32 {
                    let mut b = rng.gen_range(0u8..=254u8);
                    if (b & 0x7f) == 0x7f {
                        b = 0x7e;
                    }
                    codes.push(b);
                    dequant.push(fp8_e4m3fn_to_f32_ref(b) * sf);
                }
            }
        }
        Self { codes, scales, dequant, rows, k }
    }

    fn upload(&self, ctx: &MetalContext, as_u32_codes: bool) -> (Tensor, Tensor) {
        let codes = if as_u32_codes {
            Tensor::from_bytes(ctx, &self.codes, &[self.rows, self.k / 4], DType::U32)
                .expect("codes u32")
        } else {
            Tensor::from_bytes(ctx, &self.codes, &[self.rows, self.k], DType::I8)
                .expect("codes i8")
        };
        let scales =
            Tensor::from_bytes(ctx, &self.scales, &[self.rows, self.k / 32], DType::I8)
                .expect("scales i8");
        (codes, scales)
    }
}

fn rand_bf16_vec(rng: &mut StdRng, len: usize) -> (Vec<f32>, Vec<f32>) {
    let raw: Vec<f32> = (0..len).map(|_| rng.gen_range(-1.5f32..1.5f32)).collect();
    let rounded: Vec<f32> = raw.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
    (raw, rounded)
}

fn assert_close(got: &[f32], want: &[f32], atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    let mut worst_i = 0usize;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            g.is_finite() && w.is_finite(),
            "{label}[{i}]: non-finite got={g} want={w}"
        );
        let diff = (g - w).abs();
        let tol = atol + rtol * w.abs();
        if diff > tol {
            panic!(
                "{label}[{i}]: got={g} want={w} diff={diff} tol={tol} (atol={atol} rtol={rtol})"
            );
        }
        if diff > worst_abs {
            worst_abs = diff;
            worst_rel = diff / w.abs().max(1e-6);
            worst_i = i;
        }
    }
    let _ = (worst_abs, worst_rel, worst_i);
}

#[test]
fn cpu_pack_unpack_roundtrip_all_formats() {
    let mut rng = StdRng::seed_from_u64(0x51a0_0001);
    for bits in [2usize, 3, 5, 6] {
        let qmax = (1u32 << bits) - 1;
        // Edge pattern hitting every straddling bit position with all-ones and alternating bits.
        let mut q = vec![0u32; 128];
        for (i, v) in q.iter_mut().enumerate() {
            *v = match i % 4 {
                0 => qmax,
                1 => 0,
                2 => (i as u32) & qmax,
                _ => rng.gen_range(0..=qmax),
            };
        }
        let packed = pack_mlx_affine_row(&q, bits);
        assert_eq!(packed.len(), (q.len() / 32) * bits);
        let unpacked = unpack_mlx_affine_row(&packed, bits);
        assert_eq!(unpacked, q, "bits={bits} pack/unpack mismatch");
    }
    // Check key FP8 E4M3FN points.
    assert_eq!(fp8_e4m3fn_to_f32_ref(0x00), 0.0);
    assert_eq!(fp8_e4m3fn_to_f32_ref(0x01), 2.0f32.powi(-9));
    assert_eq!(fp8_e4m3fn_to_f32_ref(0x07), 7.0 * 2.0f32.powi(-9));
    assert_eq!(fp8_e4m3fn_to_f32_ref(0x08), 2.0f32.powi(-6));
    assert_eq!(fp8_e4m3fn_to_f32_ref(0x38), 1.0);
    assert_eq!(fp8_e4m3fn_to_f32_ref(0x7e), 448.0);
    assert_eq!(fp8_e4m3fn_to_f32_ref(0xfe), -448.0);
    assert!(fp8_e4m3fn_to_f32_ref(0x7f).is_nan());
    assert!(fp8_e4m3fn_to_f32_ref(0xff).is_nan());
    assert_eq!(f32_to_fp8_e4m3fn_ref(448.0), 0x7e);
    assert_eq!(e8m0_to_f32_ref(0), f32::from_bits(0x0040_0000));
    assert_eq!(e8m0_to_f32_ref(127), 1.0);
    assert_eq!(e8m0_to_f32_ref(128), 2.0);
    assert!(e8m0_to_f32_ref(255).is_nan());
}

#[test]
fn mlx_dequant_ext_matches_cpu() {
    let ctx = MetalContext::new().expect("context");
    let mut rng = StdRng::seed_from_u64(0x51a0_0002);
    for bits in [2usize, 3, 5, 6] {
        for gs in [32usize, 64, 128] {
            for (n, k) in [(7usize, gs), (37, 256), (64, 512)] {
                let w = AffineHost::random(&mut rng, n, k, bits, gs);
                let (codes, scales, biases) = w.upload(&ctx);
                let out = Tensor::zeros(&ctx, &[n, k], DType::BF16).expect("out");
                let pass = ctx.begin_concurrent().expect("pass");
                mlx_dequant_ext(
                    &ctx, &pass, &codes, &scales, &biases, bits, gs, k, n, &out,
                )
                .expect("dequant");
                pass.commit().expect("commit").wait().expect("wait");
                let got: &[bf16] = bytemuck::cast_slice(out.contents());
                let want: Vec<bf16> =
                    w.dequant.iter().map(|&v| bf16::from_f32(v)).collect();
                for (i, (&g, &e)) in got.iter().zip(want.iter()).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        e.to_bits(),
                        "dequant bits={bits} gs={gs} ({n}x{k})[{i}]: got={} want={}",
                        g.to_f32(),
                        e.to_f32()
                    );
                }
            }
        }
    }
}

#[test]
fn mlx_dequant_mxfp8_matches_cpu() {
    let ctx = MetalContext::new().expect("context");
    let mut rng = StdRng::seed_from_u64(0x51a0_0003);
    // Test all 256 E4M3FN byte values with multiple E8M0 scales including 0 and 255.
    let mut codes = vec![0u8; 4 * 256];
    let mut scales = vec![0u8; 4 * 8];
    let test_e = [0u8, 1, 120, 127, 130, 140, 254, 255];
    for r in 0..4 {
        for c in 0..256 {
            codes[r * 256 + c] = c as u8;
        }
        for g in 0..8 {
            scales[r * 8 + g] = test_e[(r + g) % test_e.len()];
        }
    }
    let codes_t =
        Tensor::from_bytes(&ctx, &codes, &[4, 64], DType::U32).expect("codes");
    let scales_t =
        Tensor::from_bytes(&ctx, &scales, &[4, 8], DType::I8).expect("scales");
    let out = Tensor::zeros(&ctx, &[4, 256], DType::BF16).expect("out");
    let pass = ctx.begin_concurrent().expect("pass");
    mlx_dequant_mxfp8(&ctx, &pass, &codes_t, &scales_t, 256, 4, &out)
        .expect("dequant mxfp8");
    pass.commit().expect("commit").wait().expect("wait");
    let got: &[bf16] = bytemuck::cast_slice(out.contents());
    for r in 0..4 {
        for c in 0..256 {
            let b = codes[r * 256 + c];
            let e = scales[r * 8 + c / 32];
            let prod = fp8_e4m3fn_to_f32_ref(b) * e8m0_to_f32_ref(e);
            let g = got[r * 256 + c];
            if prod.is_nan() {
                assert!(
                    g.is_nan(),
                    "mxfp8 ({r},{c}) b={b:#x} e={e}: expected NaN, got {g}"
                );
            } else if prod.abs() < f32::MIN_POSITIVE {
                // Subnormal f32 products (< 2^-126) flush to zero on FTZ GPUs.
                assert!(
                    g.to_f32() == 0.0 || g.to_bits() == bf16::from_f32(prod).to_bits(),
                    "mxfp8 ({r},{c}) b={b:#x} e={e}: subnormal got={} want={prod}",
                    g.to_f32()
                );
            } else {
                let want = bf16::from_f32(prod);
                assert_eq!(
                    g.to_bits(),
                    want.to_bits(),
                    "mxfp8 ({r},{c}) b={b:#x} e={e}: got={} want={}",
                    g.to_f32(),
                    want.to_f32()
                );
            }
        }
    }
    // Random shape check with I8 codes layout.
    let w = Mxfp8Host::random(&mut rng, 19, 128);
    let (codes_i8, scales_i8) = w.upload(&ctx, false);
    let out2 = Tensor::zeros(&ctx, &[19, 128], DType::BF16).expect("out2");
    let pass = ctx.begin_concurrent().expect("pass");
    mlx_dequant_mxfp8(&ctx, &pass, &codes_i8, &scales_i8, 128, 19, &out2)
        .expect("dequant i8");
    pass.commit().expect("commit").wait().expect("wait");
    let got2: &[bf16] = bytemuck::cast_slice(out2.contents());
    for (i, (&g, &prod)) in got2.iter().zip(w.dequant.iter()).enumerate() {
        if prod.abs() < f32::MIN_POSITIVE {
            assert!(
                g.to_f32() == 0.0 || g.to_bits() == bf16::from_f32(prod).to_bits(),
                "mxfp8 i8[{i}]: subnormal got={} want={prod}",
                g.to_f32()
            );
        } else {
            assert_eq!(g.to_bits(), bf16::from_f32(prod).to_bits(), "mxfp8 i8[{i}]");
        }
    }
}

#[test]
fn mlx_gemv_ext_matches_cpu_and_row_invariant() {
    let ctx = MetalContext::new().expect("context");
    let mut rng = StdRng::seed_from_u64(0x51a0_0004);
    for bits in [2usize, 3, 5, 6] {
        for gs in [32usize, 64, 128] {
            let (n, k) = (37usize, if gs == 128 { 1280 } else { 256 });
            let w = AffineHost::random(&mut rng, n, k, bits, gs);
            let (codes, scales, biases) = w.upload(&ctx);
            let (x_raw, x_f32) = rand_bf16_vec(&mut rng, 16 * k);
            let x_full = Tensor::from_f32_as_bf16(&ctx, &x_raw, &[16, k]).expect("x");

            let mut cpu_f32 = vec![0.0f32; 16 * n];
            for r in 0..16 {
                for row in 0..n {
                    let mut sum = 0.0f64;
                    for col in 0..k {
                        sum += f64::from(w.dequant[row * k + col])
                            * f64::from(x_f32[r * k + col]);
                    }
                    cpu_f32[r * n + row] = sum as f32;
                }
            }

            let mut row0_bits_f32 = None;
            let mut row0_bits_bf16 = None;
            for m in [1usize, 4, 8, 16] {
                let x_m = x_full.view(0, &[m, k]).expect("x_m");
                let y_f32 = Tensor::zeros(&ctx, &[m, n], DType::F32).expect("y_f32");
                let y_bf16 = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("y_bf16");
                let pass = ctx.begin_concurrent().expect("pass");
                mlx_gemv_ext(
                    &ctx, &pass, &codes, &scales, &biases, bits, gs, k, n, &x_m, &y_f32,
                )
                .expect("gemv f32");
                mlx_gemv_ext(
                    &ctx, &pass, &codes, &scales, &biases, bits, gs, k, n, &x_m,
                    &y_bf16,
                )
                .expect("gemv bf16");
                pass.commit().expect("commit").wait().expect("wait");

                let got_f32 = y_f32.to_f32().expect("got f32");
                let got_bf16 = y_bf16.to_f32().expect("got bf16");
                let want_bf16: Vec<f32> = cpu_f32[..m * n]
                    .iter()
                    .map(|&v| bf16::from_f32(v).to_f32())
                    .collect();
                assert_close(
                    &got_f32,
                    &cpu_f32[..m * n],
                    2e-3,
                    2e-4,
                    &format!("gemv_f32 b={bits} gs={gs} m={m}"),
                );
                assert_close(
                    &got_bf16,
                    &want_bf16,
                    1e-2,
                    1.2e-2,
                    &format!("gemv_bf16 b={bits} gs={gs} m={m}"),
                );

                let r0_f32: Vec<u32> =
                    got_f32[..n].iter().map(|v| v.to_bits()).collect();
                let r0_bf16: Vec<u16> =
                    bytemuck::cast_slice::<u8, bf16>(y_bf16.contents())[..n]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect();
                if let Some(ref prev) = row0_bits_f32 {
                    assert_eq!(
                        &r0_f32, prev,
                        "row-invariance f32 b={bits} gs={gs} m={m}"
                    );
                } else {
                    row0_bits_f32 = Some(r0_f32);
                }
                if let Some(ref prev) = row0_bits_bf16 {
                    assert_eq!(
                        &r0_bf16, prev,
                        "row-invariance bf16 b={bits} gs={gs} m={m}"
                    );
                } else {
                    row0_bits_bf16 = Some(r0_bf16);
                }
            }
        }
    }
}

#[test]
fn mlx_gemv_mxfp8_matches_cpu_and_row_invariant() {
    let ctx = MetalContext::new().expect("context");
    let mut rng = StdRng::seed_from_u64(0x51a0_0005);
    let (n, k) = (29usize, 512usize);
    let w = Mxfp8Host::random(&mut rng, n, k);
    let (x_raw, x_f32) = rand_bf16_vec(&mut rng, 16 * k);
    let x_full = Tensor::from_f32_as_bf16(&ctx, &x_raw, &[16, k]).expect("x");

    let mut cpu_f32 = vec![0.0f32; 16 * n];
    for r in 0..16 {
        for row in 0..n {
            let mut sum = 0.0f64;
            for col in 0..k {
                sum +=
                    f64::from(w.dequant[row * k + col]) * f64::from(x_f32[r * k + col]);
            }
            cpu_f32[r * n + row] = sum as f32;
        }
    }

    for as_u32 in [true, false] {
        let (codes, scales) = w.upload(&ctx, as_u32);
        let mut row0_f32 = None;
        for m in [1usize, 4, 8, 16] {
            let x_m = x_full.view(0, &[m, k]).expect("x_m");
            let y_f32 = Tensor::zeros(&ctx, &[m, n], DType::F32).expect("y_f32");
            let y_bf16 = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("y_bf16");
            let pass = ctx.begin_concurrent().expect("pass");
            mlx_gemv_mxfp8(&ctx, &pass, &codes, &scales, k, n, &x_m, &y_f32)
                .expect("mxfp8 f32");
            mlx_gemv_mxfp8(&ctx, &pass, &codes, &scales, k, n, &x_m, &y_bf16)
                .expect("mxfp8 bf16");
            pass.commit().expect("commit").wait().expect("wait");

            let got_f32 = y_f32.to_f32().expect("got f32");
            let got_bf16 = y_bf16.to_f32().expect("got bf16");
            let want_bf16: Vec<f32> =
                cpu_f32[..m * n].iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
            assert_close(
                &got_f32,
                &cpu_f32[..m * n],
                1e-2,
                5e-4,
                &format!("mxfp8 f32 u32={as_u32} m={m}"),
            );
            assert_close(
                &got_bf16,
                &want_bf16,
                2e-2,
                1.5e-2,
                &format!("mxfp8 bf16 u32={as_u32} m={m}"),
            );
            let r0: Vec<u32> = got_f32[..n].iter().map(|v| v.to_bits()).collect();
            if let Some(ref prev) = row0_f32 {
                assert_eq!(&r0, prev, "mxfp8 row invariance m={m}");
            } else {
                row0_f32 = Some(r0);
            }
        }
    }
}

#[test]
fn moe_mlx_gate_up_and_down_combine_match_cpu() {
    let ctx = MetalContext::new().expect("context");
    let mut rng = StdRng::seed_from_u64(0x51a0_0006);
    // Cover Qwen4 (H=2048, I=512, top_k=8), GLM/Gemma-like (H=256, I=1024, rpr=1),
    // and gs=128 (H=128, I=128, rpr=2).
    let shapes = [
        (12usize, 2048usize, 512usize, 8usize, 64usize),
        (8usize, 256usize, 1024usize, 4usize, 32usize),
        (8usize, 128usize, 128usize, 4usize, 128usize),
    ];
    for bits in [2usize, 3, 5, 6] {
        for &(e, h, inter, top_k, gs) in &shapes {
            let gate = AffineHost::random(&mut rng, e * inter, h, bits, gs);
            let up = AffineHost::random(&mut rng, e * inter, h, bits, gs);
            let down = AffineHost::random(&mut rng, e * h, inter, bits, gs);
            let (gc, gs_t, gb) = gate.upload(&ctx);
            let (uc, us_t, ub) = up.upload(&ctx);
            let (dc, ds_t, db) = down.upload(&ctx);

            let max_m = 17usize;
            let (x_raw, x_f32) = rand_bf16_vec(&mut rng, max_m * h);
            let x_full =
                Tensor::from_f32_as_bf16(&ctx, &x_raw, &[max_m, h]).expect("x");
            let idx_all: Vec<u32> =
                (0..max_m * top_k).map(|_| rng.gen_range(0..e as u32)).collect();
            let scores_all: Vec<f32> =
                (0..max_m * top_k).map(|_| rng.gen_range(0.05f32..0.4f32)).collect();
            let (sh_raw, sh_f32) = rand_bf16_vec(&mut rng, max_m * h);
            let sh_gate_all: Vec<f32> =
                (0..max_m).map(|_| rng.gen_range(-1.5f32..1.5f32)).collect();
            let idx_full = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&idx_all),
                &[max_m, top_k],
                DType::U32,
            )
            .expect("idx");
            let scores_full =
                Tensor::from_f32(&ctx, &scores_all, &[max_m, top_k]).expect("scores");
            let sh_full = Tensor::from_f32_as_bf16(&ctx, &sh_raw, &[max_m, h])
                .expect("shared_out");
            let sg_full =
                Tensor::from_f32(&ctx, &sh_gate_all, &[max_m]).expect("shared_gate");

            // CPU reference for all m rows (row-independent).
            let mut act_cpu = vec![0.0f32; max_m * top_k * inter];
            for tok in 0..max_m {
                for slot in 0..top_k {
                    let pair = tok * top_k + slot;
                    let ex = idx_all[pair] as usize;
                    for row in 0..inter {
                        let mut gsum = 0.0f64;
                        let mut usum = 0.0f64;
                        let gbase = (ex * inter + row) * h;
                        let xbase = tok * h;
                        for col in 0..h {
                            let xv = f64::from(x_f32[xbase + col]);
                            gsum += f64::from(gate.dequant[gbase + col]) * xv;
                            usum += f64::from(up.dequant[gbase + col]) * xv;
                        }
                        let gv = bf16::from_f32(gsum as f32).to_f32();
                        let uv = bf16::from_f32(usum as f32).to_f32();
                        let silu = gv / (1.0 + (-gv).exp());
                        act_cpu[pair * inter + row] =
                            bf16::from_f32(silu * uv).to_f32();
                    }
                }
            }
            let mut out_noshared_cpu = vec![0.0f32; max_m * h];
            let mut out_shared_cpu = vec![0.0f32; max_m * h];
            for tok in 0..max_m {
                let gsig = 1.0f32 / (1.0 + (-sh_gate_all[tok]).exp());
                for row in 0..h {
                    let mut combined = 0.0f32;
                    for slot in 0..top_k {
                        let pair = tok * top_k + slot;
                        let ex = idx_all[pair] as usize;
                        let mut dsum = 0.0f64;
                        let dbase = (ex * h + row) * inter;
                        let abase = pair * inter;
                        for col in 0..inter {
                            dsum += f64::from(down.dequant[dbase + col])
                                * f64::from(act_cpu[abase + col]);
                        }
                        combined +=
                            scores_all[pair] * bf16::from_f32(dsum as f32).to_f32();
                    }
                    out_noshared_cpu[tok * h + row] = bf16::from_f32(combined).to_f32();
                    let cb = bf16::from_f32(combined).to_f32();
                    out_shared_cpu[tok * h + row] =
                        bf16::from_f32(cb + gsig * sh_f32[tok * h + row]).to_f32();
                }
            }

            let mut act0_bits = None;
            let mut out0_bits = None;
            for m in [1usize, 4, 8, 17] {
                let pairs = m * top_k;
                let x_m = x_full.view(0, &[m, h]).expect("x_m");
                let idx_m = idx_full.view(0, &[m, top_k]).expect("idx_m");
                let scores_m = scores_full.view(0, &[m, top_k]).expect("scores_m");
                let sh_m = sh_full.view(0, &[m, h]).expect("sh_m");
                let sg_m = sg_full.view(0, &[m]).expect("sg_m");
                let act =
                    Tensor::zeros(&ctx, &[pairs, inter], DType::BF16).expect("act");
                let out_ns = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out_ns");
                let out_sh = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out_sh");

                let pass = ctx.begin_concurrent().expect("pass");
                moe_mlx_gate_up_ext(
                    &ctx, &pass, &gc, &gs_t, &gb, &uc, &us_t, &ub, bits, gs, h, inter,
                    &x_m, &idx_m, &act,
                )
                .expect("gate_up");
                pass.level_barrier(&[&act]).expect("barrier");
                moe_mlx_down_combine_ext(
                    &ctx, &pass, &dc, &ds_t, &db, bits, gs, inter, h, &act, &idx_m,
                    &scores_m, None, &out_ns,
                )
                .expect("down_combine no shared");
                moe_mlx_down_combine_ext(
                    &ctx,
                    &pass,
                    &dc,
                    &ds_t,
                    &db,
                    bits,
                    gs,
                    inter,
                    h,
                    &act,
                    &idx_m,
                    &scores_m,
                    Some((&sh_m, &sg_m)),
                    &out_sh,
                )
                .expect("down_combine shared");
                pass.commit().expect("commit").wait().expect("wait");

                let got_act = act.to_f32().expect("got act");
                let got_ns = out_ns.to_f32().expect("got ns");
                let got_sh = out_sh.to_f32().expect("got sh");
                assert_close(
                    &got_act,
                    &act_cpu[..pairs * inter],
                    2e-2,
                    2e-2,
                    &format!("moe gate_up b={bits} h={h} i={inter} gs={gs} m={m}"),
                );
                // Verify `moe_mlx_down_combine_ext` directly against CPU reference
                // evaluated on the GPU's `got_act` (isolating down_combine from
                // 1-ULP BF16 rounding in `act` amplified across cancelling experts).
                let mut down_ns_from_act = vec![0.0f32; m * h];
                let mut down_sh_from_act = vec![0.0f32; m * h];
                for tok in 0..m {
                    let gsig = 1.0f32 / (1.0 + (-sh_gate_all[tok]).exp());
                    for row in 0..h {
                        let mut combined = 0.0f32;
                        for slot in 0..top_k {
                            let pair = tok * top_k + slot;
                            let ex = idx_all[pair] as usize;
                            let mut dsum = 0.0f64;
                            let dbase = (ex * h + row) * inter;
                            let abase = pair * inter;
                            for col in 0..inter {
                                dsum += f64::from(down.dequant[dbase + col])
                                    * f64::from(got_act[abase + col]);
                            }
                            combined +=
                                scores_all[pair] * bf16::from_f32(dsum as f32).to_f32();
                        }
                        let cb = bf16::from_f32(combined).to_f32();
                        down_ns_from_act[tok * h + row] = cb;
                        down_sh_from_act[tok * h + row] =
                            bf16::from_f32(cb + gsig * sh_f32[tok * h + row]).to_f32();
                    }
                }
                assert_close(
                    &got_ns,
                    &down_ns_from_act,
                    2e-2,
                    2e-2,
                    &format!(
                        "moe down no_shared b={bits} h={h} i={inter} gs={gs} m={m}"
                    ),
                );
                assert_close(
                    &got_sh,
                    &down_sh_from_act,
                    2e-2,
                    2e-2,
                    &format!("moe down shared b={bits} h={h} i={inter} gs={gs} m={m}"),
                );
                // Also verify end-to-end cosine similarity against f64 CPU chain.
                let mut dot = 0.0f64;
                let mut ng = 0.0f64;
                let mut nc = 0.0f64;
                for (&g, &c) in got_sh.iter().zip(&out_shared_cpu[..m * h]) {
                    dot += f64::from(g) * f64::from(c);
                    ng += f64::from(g) * f64::from(g);
                    nc += f64::from(c) * f64::from(c);
                }
                let cos = dot / (ng.sqrt() * nc.sqrt()).max(1e-12);
                assert!(
                    cos > 0.9999,
                    "moe e2e cosine b={bits} h={h} i={inter} gs={gs} m={m}: cos={cos:.6}"
                );

                // Bit-exact row invariance for token 0 across m=1,4,8,17.
                let a0: Vec<u16> = bytemuck::cast_slice::<u8, bf16>(act.contents())
                    [..top_k * inter]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                let o0: Vec<u16> = bytemuck::cast_slice::<u8, bf16>(out_sh.contents())
                    [..h]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                if let Some(ref prev) = act0_bits {
                    assert_eq!(
                        &a0, prev,
                        "moe act row invariance b={bits} h={h} m={m}"
                    );
                } else {
                    act0_bits = Some(a0);
                }
                if let Some(ref prev) = out0_bits {
                    assert_eq!(
                        &o0, prev,
                        "moe out row invariance b={bits} h={h} m={m}"
                    );
                } else {
                    out0_bits = Some(o0);
                }
            }
        }
    }
    // Standalone odd-H down_combine check exercising the rpr=2 partial tail.
    let (e, h, inter, top_k, gs, m) =
        (4usize, 33usize, 128usize, 2usize, 64usize, 3usize);
    let down = AffineHost::random(&mut rng, e * h, inter, 3, gs);
    let (dc, ds_t, db) = down.upload(&ctx);
    let (a_raw, a_f32) = rand_bf16_vec(&mut rng, m * top_k * inter);
    let act_t =
        Tensor::from_f32_as_bf16(&ctx, &a_raw, &[m * top_k, inter]).expect("act");
    let idx_v: Vec<u32> = (0..m * top_k).map(|i| (i % e) as u32).collect();
    let sc_v: Vec<f32> = vec![0.35; m * top_k];
    let idx_t =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&idx_v), &[m, top_k], DType::U32)
            .expect("idx");
    let sc_t = Tensor::from_f32(&ctx, &sc_v, &[m, top_k]).expect("sc");
    let out_odd = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out_odd");
    let pass = ctx.begin_concurrent().expect("pass");
    moe_mlx_down_combine_ext(
        &ctx, &pass, &dc, &ds_t, &db, 3, gs, inter, h, &act_t, &idx_t, &sc_t, None,
        &out_odd,
    )
    .expect("odd down");
    pass.commit().expect("commit").wait().expect("wait");
    let mut want_odd = vec![0.0f32; m * h];
    for tok in 0..m {
        for row in 0..h {
            let mut combined = 0.0f32;
            for slot in 0..top_k {
                let pair = tok * top_k + slot;
                let ex = idx_v[pair] as usize;
                let mut dsum = 0.0f64;
                for col in 0..inter {
                    dsum += f64::from(down.dequant[(ex * h + row) * inter + col])
                        * f64::from(a_f32[pair * inter + col]);
                }
                combined += sc_v[pair] * bf16::from_f32(dsum as f32).to_f32();
            }
            want_odd[tok * h + row] = bf16::from_f32(combined).to_f32();
        }
    }
    assert_close(
        &out_odd.to_f32().expect("odd f32"),
        &want_odd,
        2e-2,
        2e-2,
        "moe down odd h=33",
    );
}

#[test]
fn gemm_mlx_grouped_nt_ext_matches_cpu() {
    let ctx = MetalContext::new().expect("context");
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x51a0_0007);
    let cases = [
        (6usize, 128usize, 128usize, 32usize),
        (4usize, 512usize, 64usize, 64usize),
        (4usize, 2048usize, 512usize, 128usize),
    ];
    for bits in [2usize, 3, 5, 6] {
        for &(e, k, n_per, gs) in &cases {
            let w = AffineHost::random(&mut rng, e * n_per, k, bits, gs);
            let (codes, scales, biases) = w.upload(&ctx);
            let s = 96usize;
            let (a_raw, a_f32) = rand_bf16_vec(&mut rng, s * k);
            let a = Tensor::from_f32_as_bf16(&ctx, &a_raw, &[s, k]).expect("a");
            for tile in [MoeTile::T32Sg4, MoeTile::T64Sg4] {
                let t = tile.rows();
                // Build blocks with partial tail, empty sentinel, and full tiles.
                let mut blks: Vec<u32> = Vec::new();
                let mut cpu = vec![0.0f32; s * n_per];
                let segs = [
                    (0usize, 19usize, 0usize),
                    (19, 19 + t + 5, 1),
                    (19 + t + 5, s, e - 1),
                ];
                for &(m0, m_end, ex) in &segs {
                    let mut cur = m0;
                    while cur < m_end {
                        let end = (cur + t).min(m_end);
                        let mut n0 = 0usize;
                        while n0 < n_per {
                            blks.extend_from_slice(&[
                                cur as u32,
                                (ex * n_per + n0) as u32,
                                n0 as u32,
                                end as u32,
                            ]);
                            for r in cur..end {
                                for c in n0..(n0 + 64) {
                                    let mut sum = 0.0f64;
                                    for col in 0..k {
                                        let w_bf16 = bf16::from_f32(
                                            w.dequant[(ex * n_per + c) * k + col],
                                        )
                                        .to_f32();
                                        sum += f64::from(a_f32[r * k + col])
                                            * f64::from(w_bf16);
                                    }
                                    cpu[r * n_per + c] =
                                        bf16::from_f32(sum as f32).to_f32();
                                }
                            }
                            n0 += 64;
                        }
                        cur = end;
                    }
                }
                // Trailing sentinel (m0 == m_end).
                blks.extend_from_slice(&[0, 0, 0, 0]);
                let block_count = blks.len() / 4;
                let blocks_t = Tensor::from_bytes(
                    &ctx,
                    bytemuck::cast_slice(&blks),
                    &[block_count, 4],
                    DType::U32,
                )
                .expect("blocks");
                let c = Tensor::zeros(&ctx, &[s, n_per], DType::BF16).expect("c");
                let pass = ctx.begin_concurrent().expect("pass");
                gemm_mlx_grouped_nt_ext(
                    &ctx,
                    &pass,
                    tile,
                    &codes,
                    &scales,
                    &biases,
                    bits,
                    gs,
                    k,
                    n_per,
                    &a,
                    &c,
                    &blocks_t,
                    block_count,
                )
                .expect("grouped nax");
                pass.commit().expect("commit").wait().expect("wait");
                let got = c.to_f32().expect("got c");
                assert_close(
                    &got,
                    &cpu,
                    5e-2,
                    3e-2,
                    &format!(
                        "grouped b={bits} k={k} n={n_per} gs={gs} tile={}",
                        tile.label()
                    ),
                );
            }
        }
    }
}

#[test]
fn mlx_ext_validation_rejects_bad_args() {
    let ctx = MetalContext::new().expect("context");
    let codes = Tensor::zeros(&ctx, &[4, 4], DType::U32).expect("codes");
    let scales = Tensor::zeros(&ctx, &[4, 2], DType::BF16).expect("scales");
    let biases = Tensor::zeros(&ctx, &[4, 2], DType::BF16).expect("biases");
    let x = Tensor::zeros(&ctx, &[1, 64], DType::BF16).expect("x");
    let y = Tensor::zeros(&ctx, &[1, 4], DType::BF16).expect("y");
    let pass = ctx.begin_concurrent().expect("pass");
    // Unsupported bits=4 (handled by core quant module) and gs=16.
    assert!(
        mlx_gemv_ext(&ctx, &pass, &codes, &scales, &biases, 4, 32, 64, 4, &x, &y)
            .is_err()
    );
    assert!(
        mlx_gemv_ext(&ctx, &pass, &codes, &scales, &biases, 2, 16, 64, 4, &x, &y)
            .is_err()
    );
    // Overlapping output.
    let x_bad = y.view(0, &[1, 4]).expect("x_bad");
    assert!(
        mlx_dequant_ext(&ctx, &pass, &codes, &scales, &biases, 2, 32, 64, 4, &y)
            .is_err()
    );
    assert!(mlx_gemv_mxfp8(&ctx, &pass, &codes, &scales, 64, 4, &x_bad, &y).is_err());
    // m > 16 rejected for dense GEMV.
    let x17 = Tensor::zeros(&ctx, &[17, 64], DType::BF16).expect("x17");
    let y17 = Tensor::zeros(&ctx, &[17, 4], DType::BF16).expect("y17");
    assert!(
        mlx_gemv_ext(&ctx, &pass, &codes, &scales, &biases, 2, 32, 64, 4, &x17, &y17)
            .is_err()
    );
    pass.commit().expect("commit").wait().expect("wait");
}

/// Effective GB/s timing probe for `mlx_gemv_ext` (`bits = 2, 3, 5, 6`) and
/// `mlx_gemv_mxfp8` on a 4096x4096 matrix. Run with `--ignored --nocapture mlx_ext_timing`.
#[test]
#[ignore = "timing only"]
fn mlx_ext_timing() {
    let ctx = MetalContext::new().expect("context");
    let mut rng = StdRng::seed_from_u64(0x51a0_0008);
    let (n, k, gs, iters) = (4096usize, 4096usize, 64usize, 32usize);
    let x = Tensor::zeros(&ctx, &[1, k], DType::BF16).expect("x");
    let y = Tensor::zeros(&ctx, &[1, n], DType::BF16).expect("y");
    let time_gbps = |bytes: usize, f: &dyn Fn(&ComputePass<'_>)| -> (f64, f64) {
        let mut best = f64::INFINITY;
        for _ in 0..4 {
            let pass = ctx.begin_concurrent().expect("pass");
            for _ in 0..iters {
                f(&pass);
            }
            let done = pass.commit().expect("commit").wait_retain().expect("wait");
            if let Ok(t) = done.timing() {
                let secs = t.gpu_end_secs - t.gpu_start_secs;
                if secs > 0.0 {
                    best = best.min(secs / iters as f64);
                }
            }
        }
        (best * 1e6, bytes as f64 / best / 1e9)
    };
    for bits in [2usize, 3, 5, 6] {
        let w = AffineHost::random(&mut rng, n, k, bits, gs);
        let (codes, scales, biases) = w.upload(&ctx);
        let bytes = codes.byte_len() + scales.byte_len() + biases.byte_len();
        let (us, gbps) = time_gbps(bytes, &|pass| {
            mlx_gemv_ext(&ctx, pass, &codes, &scales, &biases, bits, gs, k, n, &x, &y)
                .expect("gemv");
        });
        println!("mlx_gemv_q{bits} ({n}x{k}, gs={gs}): {us:.2} us, {gbps:.1} GB/s");
    }
    let wm = Mxfp8Host::random(&mut rng, n, k);
    let (codes, scales) = wm.upload(&ctx, true);
    let bytes = codes.byte_len() + scales.byte_len();
    let (us, gbps) = time_gbps(bytes, &|pass| {
        mlx_gemv_mxfp8(&ctx, pass, &codes, &scales, k, n, &x, &y).expect("mxfp8");
    });
    println!("mlx_gemv_mxfp8 ({n}x{k}, gs=32): {us:.2} us, {gbps:.1} GB/s");
}
