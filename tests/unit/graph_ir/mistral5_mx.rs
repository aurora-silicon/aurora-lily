//! The packed MXFP4 lookup must preserve both BF16 halves, even for
//! negative zero and the largest finite scale on the fast path.

use super::*;

#[test]
fn nano_mx_packed_pairs_match_e2m1() {
    fn entry(code: u32) -> u32 {
        let mag = code & 7;
        let base = ((code & 8) << 12) | if mag >= 2 { mag << 6 } else { 0 };
        base | u32::from(mag != 0)
    }
    fn reference(code: u32, e: u32) -> u32 {
        let mag = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][(code & 7) as usize];
        let signed = if code & 8 == 0 { mag } else { -mag };
        (signed * f32::from_bits(e << 23)).to_bits() >> 16
    }
    for b in 0..=255 {
        let pair = entry(b) | (entry(b >> 4) << 16);
        for e in 2..=252 {
            let got = pair + (pair & 0x0001_0001) * ((e - 1) * 128 - 1);
            let want = reference(b, e) | (reference(b >> 4, e) << 16);
            assert_eq!(got, want, "byte={b:#x} exponent={e}");
        }
    }
}

#[test]
fn nano_mx_fast_matches_scalar_unpack_and_cpu() -> Result<()> {
    let ctx = MetalContext::new()?;
    if !ctx.matrix_units() || ctx.max_workgroup_shared_memory() < 24 * 1024 {
        return Ok(());
    }
    // Seventeen tokens give every expert a full tile and a padded tail.
    let rows = 17;
    let slots = rows * 10;
    let ids: Vec<u32> = (0..slots).map(|s| ((s + s / 10) % 10) as u32).collect();
    let idx =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[slots], DType::U32)?;
    let tiles = 21; // One extra workgroup past the active tiles.
    let groups = Tensor::zeros(&ctx, &[4 + 20 * tiles], DType::U32)?;
    for (k, n, inputs) in [(768, 4096, rows), (4096, 768, slots)] {
        let bytes: Vec<u8> =
            (0..10 * n * k / 2).map(|i| (i * 37 + i / 131) as u8).collect();
        // Include mixed columns that take the exceptional-exponent fallback.
        let exps: Vec<u8> = (0..10 * n * k / 32)
            .map(|i| match i % 113 {
                0..=2 => (i % 113) as u8,
                _ => 121 + ((i + i / 11) % 8) as u8,
            })
            .collect();
        let w = Tensor::from_bytes(&ctx, &bytes, &[bytes.len()], DType::I8)?;
        let scales = Tensor::from_bytes(&ctx, &exps, &[exps.len()], DType::I8)?;
        // Exactly representable BF16 values keep the scalar dot comparison tight.
        let x: Vec<f32> = (0..inputs * k)
            .map(|i| (((i * 13 + i / 71) % 63) as f32 - 31.) / 1024.)
            .collect();
        let input = Tensor::from_f32(&ctx, &x, &[x.len()])?;
        let split = f32s(&ctx, x.len())?;
        let sentinel = vec![f32::NAN; slots * n];
        let base = Tensor::from_f32(&ctx, &sentinel, &[slots * n])?;
        let fast = Tensor::from_f32(&ctx, &sentinel, &[slots * n])?;
        let g = Graph { split: None, rows, ctx: &ctx, pass: ctx.begin()? };
        g.dispatch("nano_group16", &[&idx, &groups], &[slots], (1, 1, 1), 256)?;
        g.split_input(&input, &split, x.len())?;
        for (name, out, threads) in
            [("nano_mx", &base, 32), ("nano_mx_fast", &fast, 128)]
        {
            g.dispatch(
                name,
                &[&w, &scales, &groups, &split, out],
                &[k, inputs],
                (n / (2 * threads), tiles, 1),
                threads,
            )?;
        }
        g.pass.commit_wait()?;
        let got = fast.to_f32()?;
        for (i, (a, b)) in base.to_f32()?.iter().zip(&got).enumerate() {
            assert!(b.is_finite(), "k={k} i={i}");
            assert_eq!(a.to_bits(), b.to_bits(), "k={k} i={i}");
        }
        for (slot, &id) in ids.iter().enumerate() {
            let xoff = if k == 768 { slot / 10 } else { slot } * k;
            for col in [0, 3, 16, n / 2, n - 1] {
                let off = (id as usize * n + col) * k;
                let dot = crate::cpu_ref::nano_mxfp4_dot(
                    &x[xoff..xoff + k],
                    &bytes[off / 2..],
                    &exps[off / 32..],
                );
                let want = if k == 768 {
                    (16. * (dot.max(0.) / 16.).tanh()).powi(2)
                } else {
                    dot
                };
                let y = got[slot * n + col];
                assert!(
                    (y - want).abs() < 1e-4 * (1. + want.abs()),
                    "k={k} slot={slot} col={col} got={y} want={want}"
                );
            }
        }
    }
    Ok(())
}
