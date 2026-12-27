//! CPU-reference unit tests and timing probe for single-pass FP4 routed-expert
//! MoE verification kernels (`fp4_expert_rows.comp`).

use anyhow::Result;

use super::{
    FP4_PLAN_HEADER_WORDS, FP4_PLAN_TILE_WORDS, Fp4GateUpAct, Fp4ProjAct,
    dispatch_fp4_expert_plan, dispatch_mxfp4_ggml_down, dispatch_mxfp4_ggml_gate_up,
    dispatch_mxfp4_split_gate_up, dispatch_mxfp4_split_proj, dispatch_nvfp4_ggml_down,
    dispatch_nvfp4_ggml_gate_up, fp4_plan_words, is_single_pass_verify,
};
use crate::kernels::attention::{nvfp4_decode_code, nvfp4_e4m3_to_f32};
use crate::metal::{Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};

// Simple deterministic xorshift PRNG for reproducible test tensors.
struct Rng(u64);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 16) as u32
    }
    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u32() as f64) / (u32::MAX as f64);
        ((u * 2.0 - 1.0) as f32) * scale
    }
    fn next_byte(&mut self) -> u8 {
        (self.next_u32() & 0xff) as u8
    }
}

fn relu2_clamped16(x: f32) -> f32 {
    let y = 16.0 * (x.max(0.0) / 16.0).tanh();
    y * y
}

fn apply_proj_act(v: f32, act: Fp4ProjAct) -> f32 {
    match act {
        Fp4ProjAct::None => v,
        Fp4ProjAct::Relu2Clamped16 => relu2_clamped16(v),
    }
}

fn apply_gate_up_act(g: f32, u: f32, act: Fp4GateUpAct, limit: f32) -> f32 {
    match act {
        Fp4GateUpAct::Swiglu => {
            let (gc, uc) = if limit > 1e-6 {
                (g.min(limit), u.clamp(-limit, limit))
            } else {
                (g, u)
            };
            (gc / (1.0 + (-gc).exp())) * uc
        }
        Fp4GateUpAct::Relu2Clamped16 => relu2_clamped16(g) * u,
        Fp4GateUpAct::GeluTanh => {
            let k = 0.797_884_6_f32;
            0.5 * g * (1.0 + (k * (g + 0.044_715 * g * g * g)).tanh()) * u
        }
    }
}

/// CPU reference matching `tests/support/cpu_ref.rs::nano_mxfp4_dot` (MLX split layout).
fn ref_mxfp4_split_dot(x: &[f32], packed: &[u8], scales: &[u8]) -> f32 {
    x.iter()
        .enumerate()
        .map(|(j, &v)| {
            let code = (packed[j / 2] >> (4 * (j % 2))) & 0xf;
            let mag = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(code & 7) as usize];
            let sign = if code & 8 == 0 { 1.0 } else { -1.0 };
            v * sign * mag * f32::from_bits((scales[j / 32] as u32) << 23)
        })
        .sum()
}

/// CPU reference for GGML `block_mxfp4` (17 bytes per 32 weights, split-half nibbles).
fn ref_mxfp4_ggml_dot(x: &[f32], row_bytes: &[u8]) -> f32 {
    let k = x.len();
    let n_blks = k / 32;
    let mut sum = 0.0f32;
    for b in 0..n_blks {
        let blk = &row_bytes[b * 17..(b + 1) * 17];
        let e = blk[0] as u32;
        let d = if e < 2 {
            f32::from_bits(0x0020_0000u32 << e)
        } else {
            f32::from_bits((e - 1) << 23)
        };
        let mut s = 0.0f32;
        for j in 0..16 {
            let byte = blk[1 + j];
            let clo = byte & 0xf;
            let chi = byte >> 4;
            let vlo = {
                let m = clo & 7;
                let v = match m {
                    0..=3 => m as f32,
                    4 => 4.0,
                    5 => 6.0,
                    6 => 8.0,
                    _ => 12.0,
                };
                if (clo & 8) != 0 { -v } else { v }
            };
            let vhi = {
                let m = chi & 7;
                let v = match m {
                    0..=3 => m as f32,
                    4 => 4.0,
                    5 => 6.0,
                    6 => 8.0,
                    _ => 12.0,
                };
                if (chi & 8) != 0 { -v } else { v }
            };
            s += vlo * x[b * 32 + j] + vhi * x[b * 32 + j + 16];
        }
        sum += d * s;
    }
    sum
}

/// CPU reference for GGML `block_nvfp4` (36 bytes per 64 weights, half-split nibbles).
fn ref_nvfp4_ggml_dot(x: &[f32], row_bytes: &[u8]) -> f32 {
    let k = x.len();
    let n_blks = k / 64;
    let mut sum = 0.0f32;
    for b in 0..n_blks {
        let blk = &row_bytes[b * 36..(b + 1) * 36];
        for sb in 0..4 {
            let sb_byte = blk[sb] & 0x7f;
            let scale = if sb_byte == 0 || sb_byte == 0x7f {
                0.0
            } else {
                nvfp4_e4m3_to_f32(sb_byte)
            };
            let qs = &blk[4 + 8 * sb..4 + 8 * (sb + 1)];
            let mut s = 0.0f32;
            for j in 0..8 {
                let byte = qs[j];
                let lo = nvfp4_decode_code(byte & 0xf, 1.0);
                let hi = nvfp4_decode_code(byte >> 4, 1.0);
                s += lo * x[b * 64 + sb * 16 + j] + hi * x[b * 64 + sb * 16 + j + 8];
            }
            sum += scale * s;
        }
    }
    sum
}

fn gen_split_mxfp4(rng: &mut Rng, e: usize, n: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    let mut codes = vec![0u8; e * n * (k / 2)];
    for b in &mut codes {
        *b = rng.next_byte();
    }
    let mut scales = vec![0u8; e * n * (k / 32)];
    for s in &mut scales {
        // Exponents around 2^-4..2^2 keep sums well-conditioned.
        *s = 123 + (rng.next_byte() % 7);
    }
    (codes, scales)
}

fn gen_ggml_mxfp4(rng: &mut Rng, e: usize, n: usize, k: usize) -> Vec<u8> {
    let row_bytes = (k / 32) * 17;
    let mut data = vec![0u8; e * n * row_bytes];
    for blk in data.chunks_exact_mut(17) {
        blk[0] = 123 + (rng.next_byte() % 7);
        for b in &mut blk[1..] {
            *b = rng.next_byte();
        }
    }
    data
}

fn gen_ggml_nvfp4(rng: &mut Rng, e: usize, n: usize, k: usize) -> Vec<u8> {
    let row_bytes = (k / 64) * 36;
    let mut data = vec![0u8; e * n * row_bytes];
    for blk in data.chunks_exact_mut(36) {
        for scale in &mut blk[..4] {
            // Finite positive E4M3FN scales in a moderate range (0x20..0x48).
            *scale = 0x20 + (rng.next_byte() % 0x28);
        }
        for b in &mut blk[4..] {
            *b = rng.next_byte();
        }
    }
    data
}

fn assert_close(got: &[f32], want: &[f32], label: &str, tol_abs: f32, tol_rel: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let mut worst_err = 0.0f32;
    let mut worst_idx = 0usize;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.is_finite(), "{label}[{i}] non-finite: got={g} want={w}");
        let err = (g - w).abs();
        let lim = tol_abs + tol_rel * w.abs();
        if err > worst_err {
            worst_err = err;
            worst_idx = i;
        }
        assert!(
            err <= lim,
            "{label}[{i}] mismatch: got={g} want={w} err={err} lim={lim}"
        );
    }
    let _ = (worst_err, worst_idx);
}

#[test]
fn single_pass_route_boundaries_and_plan_sizing() {
    assert!(!is_single_pass_verify(0));
    assert!(!is_single_pass_verify(1));
    assert!(is_single_pass_verify(2));
    assert!(is_single_pass_verify(4));
    assert!(is_single_pass_verify(8));
    assert!(is_single_pass_verify(16));
    assert!(!is_single_pass_verify(17));
    assert!(!is_single_pass_verify(32));
    assert_eq!(fp4_plan_words(10), FP4_PLAN_HEADER_WORDS + 10 * FP4_PLAN_TILE_WORDS);
}

#[test]
fn fp4_expert_plan_handles_disjoint_duplicates_and_overflow_tiles() -> Result<()> {
    let ctx = MetalContext::new()?;
    // Test >16 duplicates of expert 7 (20 occurrences -> 2 tiles: 16 + 4),
    // plus disjoint experts 5000 (above 512!) and 42.
    let mut ids_vec = vec![7u32; 20];
    ids_vec.extend_from_slice(&[5000, 42, 5000, 7]);
    let pairs = ids_vec.len();
    let ids =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids_vec), &[pairs], DType::U32)?;
    let plan = Tensor::zeros(&ctx, &[fp4_plan_words(pairs)], DType::U32)?;

    let pass = ctx.begin()?;
    dispatch_fp4_expert_plan(&ctx, &pass, &ids, &plan, pairs)?;
    pass.commit_wait()?;

    let p = plan.to_u32()?;
    let n_tiles = p[0] as usize;
    assert_eq!(n_tiles, 4, "expected 4 tiles (7x16, 7x5, 5000x2, 42x1)");

    let mut seen = vec![0usize; pairs];
    for t in 0..n_tiles {
        let base = FP4_PLAN_HEADER_WORDS + t * FP4_PLAN_TILE_WORDS;
        let expert = p[base];
        let count = p[base + 1] as usize;
        assert!((1..=16).contains(&count), "tile {t} bad count {count}");
        for j in 0..count {
            let member = p[base + 4 + j] as usize;
            assert_eq!(ids_vec[member], expert, "member {member} expert mismatch");
            seen[member] += 1;
        }
        for j in count..16 {
            assert_eq!(p[base + 4 + j], u32::MAX);
        }
    }
    assert!(seen.iter().all(|&c| c == 1), "every pair must appear once: {seen:?}");
    Ok(())
}

#[test]
fn fp4_mxfp4_split_proj_matches_cpu_ref_across_shapes_and_routing() -> Result<()> {
    let ctx = MetalContext::new()?;
    let mut rng = Rng(0x1234_5678_9abc_def0);
    let e = 12usize;

    for &(m, topk, k, n, per_row, act, dup_mode) in &[
        (1, 3, 96, 13, true, Fp4ProjAct::Relu2Clamped16, false),
        (2, 4, 96, 13, true, Fp4ProjAct::Relu2Clamped16, true),
        (4, 3, 160, 37, false, Fp4ProjAct::None, true),
        (8, 3, 128, 19, true, Fp4ProjAct::Relu2Clamped16, false),
        (16, 2, 128, 17, false, Fp4ProjAct::None, true),
        (16, 4, 96, 15, true, Fp4ProjAct::None, true),
    ] {
        let pairs = m * topk;
        let (codes_u8, scales_u8) = gen_split_mxfp4(&mut rng, e, n, k);
        let in_rows = if per_row { m } else { pairs };
        let x_vec: Vec<f32> = (0..in_rows * k).map(|_| rng.next_f32(1.0)).collect();
        let ids_vec: Vec<u32> = (0..pairs)
            .map(|p| {
                if dup_mode {
                    // Heavy cross-row expert reuse.
                    ((p / topk + p % topk) % 4) as u32
                } else {
                    (p % e) as u32
                }
            })
            .collect();

        let codes =
            Tensor::from_bytes(&ctx, &codes_u8, &[codes_u8.len() / 4], DType::U32)?;
        let scales =
            Tensor::from_bytes(&ctx, &scales_u8, &[scales_u8.len()], DType::I8)?;
        let ids = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&ids_vec),
            &[pairs],
            DType::U32,
        )?;
        let plan = Tensor::zeros(&ctx, &[fp4_plan_words(pairs)], DType::U32)?;
        let x = Tensor::from_f32(&ctx, &x_vec, &[in_rows * k])?;
        let y = Tensor::zeros(&ctx, &[pairs * n], DType::F32)?;

        let pass = ctx.begin()?;
        let max_tiles = dispatch_fp4_expert_plan(&ctx, &pass, &ids, &plan, pairs)?;
        pass.memory_barrier()?;
        dispatch_mxfp4_split_proj(
            &ctx, &pass, &codes, &scales, &plan, &x, &y, k, n, topk, max_tiles,
            per_row, act,
        )?;
        pass.commit_wait()?;

        let mut want = vec![0.0f32; pairs * n];
        for p in 0..pairs {
            let ex = ids_vec[p] as usize;
            let xr = if per_row { p / topk } else { p };
            let xs = &x_vec[xr * k..(xr + 1) * k];
            for row in 0..n {
                let c_off = (ex * n + row) * (k / 2);
                let s_off = (ex * n + row) * (k / 32);
                let dot = ref_mxfp4_split_dot(
                    xs,
                    &codes_u8[c_off..c_off + k / 2],
                    &scales_u8[s_off..s_off + k / 32],
                );
                want[p * n + row] = apply_proj_act(dot, act);
            }
        }
        let got = y.to_f32()?;
        assert_close(
            &got,
            &want,
            &format!(
                "split_proj m={m} topk={topk} k={k} n={n} per_row={per_row} act={act:?}"
            ),
            1e-3,
            1e-4,
        );
    }
    Ok(())
}

#[test]
fn fp4_mxfp4_split_gate_up_matches_cpu_ref() -> Result<()> {
    let ctx = MetalContext::new()?;
    let mut rng = Rng(0x55aa_1122_3344_7788);
    let e = 8usize;
    let k = 96usize;
    let n = 13usize;

    for &(m, topk, act, limit) in &[
        (1, 3, Fp4GateUpAct::Swiglu, 0.0),
        (2, 3, Fp4GateUpAct::Swiglu, 1.5),
        (4, 3, Fp4GateUpAct::Relu2Clamped16, 0.0),
        (8, 2, Fp4GateUpAct::GeluTanh, 0.0),
        (16, 2, Fp4GateUpAct::Swiglu, 2.0),
    ] {
        let pairs = m * topk;
        let (gc_u8, gs_u8) = gen_split_mxfp4(&mut rng, e, n, k);
        let (uc_u8, us_u8) = gen_split_mxfp4(&mut rng, e, n, k);
        let x_vec: Vec<f32> = (0..m * k).map(|_| rng.next_f32(1.0)).collect();
        let ids_vec: Vec<u32> =
            (0..pairs).map(|p| ((p / topk + p % 2) % 3) as u32).collect();

        let gc = Tensor::from_bytes(&ctx, &gc_u8, &[gc_u8.len() / 4], DType::U32)?;
        let gs = Tensor::from_bytes(&ctx, &gs_u8, &[gs_u8.len()], DType::I8)?;
        let uc = Tensor::from_bytes(&ctx, &uc_u8, &[uc_u8.len() / 4], DType::U32)?;
        let us = Tensor::from_bytes(&ctx, &us_u8, &[us_u8.len()], DType::I8)?;
        let ids = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&ids_vec),
            &[pairs],
            DType::U32,
        )?;
        let plan = Tensor::zeros(&ctx, &[fp4_plan_words(pairs)], DType::U32)?;
        let x = Tensor::from_f32(&ctx, &x_vec, &[m * k])?;
        let out = Tensor::zeros(&ctx, &[pairs * n], DType::F32)?;

        let pass = ctx.begin()?;
        let max_tiles = dispatch_fp4_expert_plan(&ctx, &pass, &ids, &plan, pairs)?;
        pass.memory_barrier()?;
        dispatch_mxfp4_split_gate_up(
            &ctx, &pass, &gc, &gs, &uc, &us, &plan, &x, &out, k, n, topk, max_tiles,
            act, limit,
        )?;
        pass.commit_wait()?;

        let mut want = vec![0.0f32; pairs * n];
        for p in 0..pairs {
            let ex = ids_vec[p] as usize;
            let xs = &x_vec[(p / topk) * k..(p / topk + 1) * k];
            for row in 0..n {
                let c_off = (ex * n + row) * (k / 2);
                let s_off = (ex * n + row) * (k / 32);
                let g = ref_mxfp4_split_dot(
                    xs,
                    &gc_u8[c_off..c_off + k / 2],
                    &gs_u8[s_off..s_off + k / 32],
                );
                let u = ref_mxfp4_split_dot(
                    xs,
                    &uc_u8[c_off..c_off + k / 2],
                    &us_u8[s_off..s_off + k / 32],
                );
                want[p * n + row] = apply_gate_up_act(g, u, act, limit);
            }
        }
        assert_close(
            &out.to_f32()?,
            &want,
            &format!("split_gate_up m={m} act={act:?}"),
            1e-3,
            1e-4,
        );
    }
    Ok(())
}

#[test]
fn fp4_mxfp4_ggml_gate_up_down_and_weighted_combine_match_cpu_ref() -> Result<()> {
    let ctx = MetalContext::new()?;
    let mut rng = Rng(0xfeed_face_cafe_babe);
    let e = 8usize;
    let k_h = 96usize;
    let ff = 64usize;
    let rb_gu = (k_h / 32) * 17;
    let rb_dn = (ff / 32) * 17;

    for &(m, topk, limit) in
        &[(1, 3, 0.0), (2, 3, 2.0), (4, 4, 0.0), (8, 3, 1.5), (16, 2, 0.0)]
    {
        let pairs = m * topk;
        let gw_u8 = gen_ggml_mxfp4(&mut rng, e, ff, k_h);
        let uw_u8 = gen_ggml_mxfp4(&mut rng, e, ff, k_h);
        let dw_u8 = gen_ggml_mxfp4(&mut rng, e, k_h, ff);
        let x_vec: Vec<f32> = (0..m * k_h).map(|_| rng.next_f32(0.5)).collect();
        let rw_vec: Vec<f32> =
            (0..pairs).map(|p| 0.1 + 0.3 * ((p % topk) as f32 + 1.0)).collect();
        let ids_vec: Vec<u32> =
            (0..pairs).map(|p| ((p / topk + p % topk) % 4) as u32).collect();

        let gw = Tensor::from_bytes(&ctx, &gw_u8, &[gw_u8.len()], DType::I8)?;
        let uw = Tensor::from_bytes(&ctx, &uw_u8, &[uw_u8.len()], DType::I8)?;
        let dw = Tensor::from_bytes(&ctx, &dw_u8, &[dw_u8.len()], DType::I8)?;
        let ids = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&ids_vec),
            &[pairs],
            DType::U32,
        )?;
        let plan = Tensor::zeros(&ctx, &[fp4_plan_words(pairs)], DType::U32)?;
        let x = Tensor::from_f32(&ctx, &x_vec, &[m * k_h])?;
        let mid = Tensor::zeros(&ctx, &[pairs * ff], DType::F32)?;
        let down = Tensor::zeros(&ctx, &[pairs * k_h], DType::F32)?;

        let pass = ctx.begin()?;
        let max_tiles = dispatch_fp4_expert_plan(&ctx, &pass, &ids, &plan, pairs)?;
        pass.memory_barrier()?;
        dispatch_mxfp4_ggml_gate_up(
            &ctx,
            &pass,
            &gw,
            &uw,
            &plan,
            &x,
            &mid,
            k_h,
            ff,
            topk,
            rb_gu,
            max_tiles,
            Fp4GateUpAct::Swiglu,
            limit,
        )?;
        pass.memory_barrier()?;
        dispatch_mxfp4_ggml_down(
            &ctx, &pass, &dw, &plan, &mid, &down, ff, k_h, rb_dn, max_tiles,
        )?;
        pass.commit_wait()?;

        let mut want_mid = vec![0.0f32; pairs * ff];
        for p in 0..pairs {
            let ex = ids_vec[p] as usize;
            let xs = &x_vec[(p / topk) * k_h..(p / topk + 1) * k_h];
            for row in 0..ff {
                let off = (ex * ff + row) * rb_gu;
                let g = ref_mxfp4_ggml_dot(xs, &gw_u8[off..off + rb_gu]);
                let u = ref_mxfp4_ggml_dot(xs, &uw_u8[off..off + rb_gu]);
                want_mid[p * ff + row] =
                    apply_gate_up_act(g, u, Fp4GateUpAct::Swiglu, limit);
            }
        }
        assert_close(
            &mid.to_f32()?,
            &want_mid,
            &format!("ggml_mxfp4_gu m={m}"),
            1e-3,
            1e-4,
        );

        let mut want_down = vec![0.0f32; pairs * k_h];
        for p in 0..pairs {
            let ex = ids_vec[p] as usize;
            let ms = &want_mid[p * ff..(p + 1) * ff];
            for row in 0..k_h {
                let off = (ex * k_h + row) * rb_dn;
                want_down[p * k_h + row] =
                    ref_mxfp4_ggml_dot(ms, &dw_u8[off..off + rb_dn]);
            }
        }
        let got_down = down.to_f32()?;
        assert_close(
            &got_down,
            &want_down,
            &format!("ggml_mxfp4_dn m={m}"),
            2e-3,
            2e-4,
        );

        // Check non-trivial top-K weighted combine.
        let mut got_comb = vec![0.0f32; m * k_h];
        let mut want_comb = vec![0.0f32; m * k_h];
        for r in 0..m {
            for slot in 0..topk {
                let p = r * topk + slot;
                let w = rw_vec[p];
                for c in 0..k_h {
                    got_comb[r * k_h + c] += w * got_down[p * k_h + c];
                    want_comb[r * k_h + c] += w * want_down[p * k_h + c];
                }
            }
        }
        assert_close(
            &got_comb,
            &want_comb,
            &format!("ggml_mxfp4_comb m={m}"),
            3e-3,
            2e-4,
        );
    }
    Ok(())
}

#[test]
fn fp4_nvfp4_ggml_gate_up_and_down_match_cpu_ref() -> Result<()> {
    let ctx = MetalContext::new()?;
    let mut rng = Rng(0x0bad_c0de_dead_beef);
    let e = 8usize;
    let k_h = 128usize;
    let ff = 64usize;
    let rb_gu = (k_h / 64) * 36;
    let rb_dn = (ff / 64) * 36;

    for &(m, topk, use_outer) in
        &[(1, 3, false), (2, 3, true), (4, 4, true), (8, 3, false), (16, 2, true)]
    {
        let pairs = m * topk;
        let gw_u8 = gen_ggml_nvfp4(&mut rng, e, ff, k_h);
        let uw_u8 = gen_ggml_nvfp4(&mut rng, e, ff, k_h);
        let dw_u8 = gen_ggml_nvfp4(&mut rng, e, k_h, ff);
        let x_vec: Vec<f32> = (0..m * k_h).map(|_| rng.next_f32(0.5)).collect();
        let outer_vec: Vec<f32> = (0..e).map(|i| 0.5 + 0.1 * i as f32).collect();
        let ids_vec: Vec<u32> =
            (0..pairs).map(|p| ((p / topk + p % 2) % 3) as u32).collect();

        let gw = Tensor::from_bytes(&ctx, &gw_u8, &[gw_u8.len()], DType::I8)?;
        let uw = Tensor::from_bytes(&ctx, &uw_u8, &[uw_u8.len()], DType::I8)?;
        let dw = Tensor::from_bytes(&ctx, &dw_u8, &[dw_u8.len()], DType::I8)?;
        let outer = Tensor::from_f32(&ctx, &outer_vec, &[e])?;
        let ids = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&ids_vec),
            &[pairs],
            DType::U32,
        )?;
        let plan = Tensor::zeros(&ctx, &[fp4_plan_words(pairs)], DType::U32)?;
        let x = Tensor::from_f32(&ctx, &x_vec, &[m * k_h])?;
        let mid = Tensor::zeros(&ctx, &[pairs * ff], DType::F32)?;
        let down = Tensor::zeros(&ctx, &[pairs * k_h], DType::F32)?;

        let pass = ctx.begin()?;
        let max_tiles = dispatch_fp4_expert_plan(&ctx, &pass, &ids, &plan, pairs)?;
        pass.memory_barrier()?;
        dispatch_nvfp4_ggml_gate_up(
            &ctx,
            &pass,
            &gw,
            &uw,
            &plan,
            &x,
            &mid,
            use_outer.then_some(&outer),
            k_h,
            ff,
            topk,
            rb_gu,
            max_tiles,
            Fp4GateUpAct::Swiglu,
            0.0,
        )?;
        pass.memory_barrier()?;
        dispatch_nvfp4_ggml_down(
            &ctx,
            &pass,
            &dw,
            &plan,
            &mid,
            &down,
            use_outer.then_some(&outer),
            ff,
            k_h,
            rb_dn,
            max_tiles,
        )?;
        pass.commit_wait()?;

        let mut want_mid = vec![0.0f32; pairs * ff];
        for p in 0..pairs {
            let ex = ids_vec[p] as usize;
            let osc = if use_outer { outer_vec[ex] } else { 1.0 };
            let xs = &x_vec[(p / topk) * k_h..(p / topk + 1) * k_h];
            for row in 0..ff {
                let off = (ex * ff + row) * rb_gu;
                let g = ref_nvfp4_ggml_dot(xs, &gw_u8[off..off + rb_gu]) * osc;
                let u = ref_nvfp4_ggml_dot(xs, &uw_u8[off..off + rb_gu]) * osc;
                want_mid[p * ff + row] =
                    apply_gate_up_act(g, u, Fp4GateUpAct::Swiglu, 0.0);
            }
        }
        assert_close(
            &mid.to_f32()?,
            &want_mid,
            &format!("ggml_nvfp4_gu m={m} outer={use_outer}"),
            1e-3,
            1e-4,
        );

        let mut want_down = vec![0.0f32; pairs * k_h];
        for p in 0..pairs {
            let ex = ids_vec[p] as usize;
            let osc = if use_outer { outer_vec[ex] } else { 1.0 };
            let ms = &want_mid[p * ff..(p + 1) * ff];
            for row in 0..k_h {
                let off = (ex * k_h + row) * rb_dn;
                want_down[p * k_h + row] =
                    ref_nvfp4_ggml_dot(ms, &dw_u8[off..off + rb_dn]) * osc;
            }
        }
        assert_close(
            &down.to_f32()?,
            &want_down,
            &format!("ggml_nvfp4_dn m={m} outer={use_outer}"),
            2e-3,
            2e-4,
        );
    }
    Ok(())
}

#[test]
fn fp4_mxfp4_split_e8m0_edge_scales_and_all_codes_match_cpu_ref() -> Result<()> {
    let ctx = MetalContext::new()?;
    let k = 32usize;
    let edge_scales: [u8; 7] = [0, 1, 127, 240, 241, 242, 254];
    let n = edge_scales.len();
    let mut codes = vec![0u8; n * (k / 2)];
    for row in 0..n {
        // Pack all 16 E2M1 codes twice across the 32 elements of each row,
        // picking a single non-zero input slot per row so extreme scales
        // (2^-126 and 2^127) stay finite and test exact sign + magnitude.
        for b in 0..(k / 2) {
            let lo = (2 * b) as u8 & 0xf;
            let hi = (2 * b + 1) as u8 & 0xf;
            codes[row * (k / 2) + b] = lo | (hi << 4);
        }
    }
    let mut x_vec = vec![0.0f32; k];
    // Code 2 -> +1.0, code 10 -> -1.0; use small x so even scale 2^127 stays finite.
    x_vec[2] = 0.25;
    x_vec[3] = 0.5;
    x_vec[11] = -0.125;

    let codes_t = Tensor::from_bytes(&ctx, &codes, &[codes.len() / 4], DType::U32)?;
    let scales_t = Tensor::from_bytes(&ctx, &edge_scales, &[n], DType::I8)?;
    let ids =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&[0u32]), &[1], DType::U32)?;
    let plan = Tensor::zeros(&ctx, &[fp4_plan_words(1)], DType::U32)?;
    let x = Tensor::from_f32(&ctx, &x_vec, &[k])?;
    let y = Tensor::zeros(&ctx, &[n], DType::F32)?;

    let pass = ctx.begin()?;
    let max_tiles = dispatch_fp4_expert_plan(&ctx, &pass, &ids, &plan, 1)?;
    pass.memory_barrier()?;
    dispatch_mxfp4_split_proj(
        &ctx,
        &pass,
        &codes_t,
        &scales_t,
        &plan,
        &x,
        &y,
        k,
        n,
        1,
        max_tiles,
        true,
        Fp4ProjAct::None,
    )?;
    pass.commit_wait()?;

    let got = y.to_f32()?;
    for (row, &sc) in edge_scales.iter().enumerate() {
        let want = ref_mxfp4_split_dot(
            &x_vec,
            &codes[row * (k / 2)..(row + 1) * (k / 2)],
            &[sc],
        );
        assert!(
            got[row].is_finite() && want.is_finite(),
            "edge scale {sc}: non-finite got={} want={}",
            got[row],
            want
        );
        let tol = want.abs() * 1e-5 + 1e-37;
        assert!(
            (got[row] - want).abs() <= tol,
            "edge scale {sc}: got={} want={}",
            got[row],
            want
        );
    }
    Ok(())
}

/// Microbenchmark comparing single-pass FP4 MoE verify (`fp4_expert_plan` +
/// `fp4_mxfp4_split_proj`) against the per-row fallback (`nano_expert_r4`) at
/// Mistral 5 Nano 95B dimensions (`E=512, topk=10, latent=768, inter=4096`).
#[test]
#[ignore = "timing only"]
fn bench_fp4_moe_verify_nano() -> Result<()> {
    use std::time::Instant;

    let ctx = MetalContext::new()?;
    let mut rng = Rng(0x2026_1224_cafe_0005);
    let e = 512usize;
    let topk = 10usize;
    let latent = 768usize;
    let inter = 4096usize;
    let max_m = 16usize;

    let (up_c_u8, up_s_u8) = gen_split_mxfp4(&mut rng, e, inter, latent);
    let (dn_c_u8, dn_s_u8) = gen_split_mxfp4(&mut rng, e, latent, inter);
    let up_c = Tensor::from_bytes(&ctx, &up_c_u8, &[up_c_u8.len() / 4], DType::U32)?;
    let up_s = Tensor::from_bytes(&ctx, &up_s_u8, &[up_s_u8.len()], DType::I8)?;
    let dn_c = Tensor::from_bytes(&ctx, &dn_c_u8, &[dn_c_u8.len() / 4], DType::U32)?;
    let dn_s = Tensor::from_bytes(&ctx, &dn_s_u8, &[dn_s_u8.len()], DType::I8)?;

    let expert_bytes =
        (up_c_u8.len() + up_s_u8.len() + dn_c_u8.len() + dn_s_u8.len()) / e;
    let x_vec: Vec<f32> = (0..max_m * latent).map(|_| rng.next_f32(1.0)).collect();
    let x_all = Tensor::from_f32(&ctx, &x_vec, &[max_m * latent])?;
    let mid_all = Tensor::zeros(&ctx, &[max_m * topk * inter], DType::F32)?;
    let out_sp = Tensor::zeros(&ctx, &[max_m * topk * latent], DType::F32)?;
    let out_pr = Tensor::zeros(&ctx, &[max_m * topk * latent], DType::F32)?;
    let plan = Tensor::zeros(&ctx, &[fp4_plan_words(max_m * topk)], DType::U32)?;

    let p_nano_r4 = ctx.pipeline("nano_expert_r4", "", MslVersion::V3_1)?;
    let iters = 10usize;
    let warm = 3usize;

    println!(
        "\nMistral 5 Nano FP4 MoE verify microbench (E={e}, topk={topk}, latent={latent}, inter={inter}, {:.2} MB/expert)",
        expert_bytes as f64 / 1e6
    );
    println!(
        "{:<4} {:<8} {:<10} {:<12} {:<12} {:<10} {:<12} {:<24}",
        "M",
        "pairs",
        "unique_e",
        "single_ms",
        "per_row_ms",
        "speedup",
        "eff_bw_GBs",
        "plan/up/dn_ms"
    );

    for &m in &[2usize, 4, 6, 8, 16] {
        let pairs = m * topk;
        // Realistic speculative-verify expert reuse: each verify row shares
        // ~6 of 10 routed experts with its predecessor window.
        let mut ids_vec = Vec::with_capacity(pairs);
        for r in 0..m {
            let base = (r / 2) * 4;
            for s in 0..topk {
                ids_vec.push(((base + s * 3 + (r % 2) * 2) % e) as u32);
            }
            // Ensure unique within a row.
            let row_slice = &mut ids_vec[r * topk..(r + 1) * topk];
            for i in 0..topk {
                while row_slice[..i].contains(&row_slice[i]) {
                    row_slice[i] = (row_slice[i] + 1) % e as u32;
                }
            }
        }
        let mut unique = ids_vec.clone();
        unique.sort_unstable();
        unique.dedup();
        let unique_e = unique.len();

        let ids = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&ids_vec),
            &[pairs],
            DType::U32,
        )?;
        let x = x_all.view(0, &[m * latent])?;
        let mid = mid_all.view(0, &[pairs * inter])?;
        let y_sp = out_sp.view(0, &[pairs * latent])?;
        let y_pr = out_pr.view(0, &[pairs * latent])?;

        let run_sp = || -> Result<f64> {
            let t0 = Instant::now();
            let pass = ctx.begin()?;
            let max_tiles = dispatch_fp4_expert_plan(&ctx, &pass, &ids, &plan, pairs)?;
            pass.memory_barrier()?;
            dispatch_mxfp4_split_proj(
                &ctx,
                &pass,
                &up_c,
                &up_s,
                &plan,
                &x,
                &mid,
                latent,
                inter,
                topk,
                max_tiles,
                true,
                Fp4ProjAct::Relu2Clamped16,
            )?;
            pass.memory_barrier()?;
            dispatch_mxfp4_split_proj(
                &ctx,
                &pass,
                &dn_c,
                &dn_s,
                &plan,
                &mid,
                &y_sp,
                inter,
                latent,
                topk,
                max_tiles,
                false,
                Fp4ProjAct::None,
            )?;
            pass.commit_wait()?;
            Ok(t0.elapsed().as_secs_f64() * 1e3)
        };

        let run_pr = || -> Result<f64> {
            let t0 = Instant::now();
            let pass = ctx.begin()?;
            let k_up = (latent as u32).to_ne_bytes();
            let k_dn = (inter as u32).to_ne_bytes();
            pass.dispatch_at(
                &p_nano_r4,
                &[
                    up_c.binding(),
                    up_s.binding(),
                    ids.binding(),
                    x.binding(),
                    mid.binding(),
                ],
                &[&k_up],
                Grid::Threadgroups {
                    groups: (1024 / 4, topk, m),
                    threadgroup: (128, 1, 1),
                },
            )?;
            pass.memory_barrier()?;
            pass.dispatch_at(
                &p_nano_r4,
                &[
                    dn_c.binding(),
                    dn_s.binding(),
                    ids.binding(),
                    mid.binding(),
                    y_pr.binding(),
                ],
                &[&k_dn],
                Grid::Threadgroups {
                    groups: (192 / 4, topk, m),
                    threadgroup: (128, 1, 1),
                },
            )?;
            pass.commit_wait()?;
            Ok(t0.elapsed().as_secs_f64() * 1e3)
        };

        for _ in 0..warm {
            run_sp()?;
            run_pr()?;
        }

        let mut sp_times = Vec::with_capacity(iters);
        let mut pr_times = Vec::with_capacity(iters);
        for _ in 0..iters {
            sp_times.push(run_sp()?);
            pr_times.push(run_pr()?);
        }
        sp_times.sort_by(|a, b| a.total_cmp(b));
        pr_times.sort_by(|a, b| a.total_cmp(b));
        let sp_ms = sp_times[iters / 2];
        let pr_ms = pr_times[iters / 2];
        let speedup = pr_ms / sp_ms;
        let eff_bw = (unique_e * expert_bytes) as f64 / (sp_ms * 1e-3) / 1e9;
        // Quick per-stage breakdown (plan, up, down) for diagnostics.
        let t_p = Instant::now();
        let p0 = ctx.begin()?;
        let mt = dispatch_fp4_expert_plan(&ctx, &p0, &ids, &plan, pairs)?;
        p0.commit_wait()?;
        let plan_ms = t_p.elapsed().as_secs_f64() * 1e3;
        let t_u = Instant::now();
        let p1 = ctx.begin()?;
        dispatch_mxfp4_split_proj(
            &ctx,
            &p1,
            &up_c,
            &up_s,
            &plan,
            &x,
            &mid,
            latent,
            inter,
            topk,
            mt,
            true,
            Fp4ProjAct::Relu2Clamped16,
        )?;
        p1.commit_wait()?;
        let up_ms = t_u.elapsed().as_secs_f64() * 1e3;
        let t_d = Instant::now();
        let p2 = ctx.begin()?;
        dispatch_mxfp4_split_proj(
            &ctx,
            &p2,
            &dn_c,
            &dn_s,
            &plan,
            &mid,
            &y_sp,
            inter,
            latent,
            topk,
            mt,
            false,
            Fp4ProjAct::None,
        )?;
        p2.commit_wait()?;
        let dn_ms = t_d.elapsed().as_secs_f64() * 1e3;
        println!(
            "{m:<4} {pairs:<8} {unique_e:<10} {sp_ms:<12.3} {pr_ms:<12.3} {speedup:<10.2}x {eff_bw:<12.1} {plan_ms:.3}/{up_ms:.3}/{dn_ms:.3}"
        );
    }
    Ok(())
}
