//! Unit tests for DFlash2 GPU kernels (`src/kernels/dflash2.rs` /
//! `vulkan/dflash2.comp`) checked against exact f32 CPU references.
//! Currently Linux Vulkan only (no Metal MSL shaders).

#![cfg(target_os = "linux")]

use half::bf16;

use super::*;
use crate::kernels::sample::DraftDists;
use crate::metal::MetalContext;
use crate::tensor::{DType, Tensor};

fn f32_to_bf16_round(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}

fn u32_tensor(ctx: &MetalContext, vals: &[u32], shape: &[usize]) -> Result<Tensor> {
    Tensor::from_bytes(ctx, bytemuck::cast_slice(vals), shape, DType::U32)
}

fn bf16_tensor(ctx: &MetalContext, vals: &[f32], shape: &[usize]) -> Tensor {
    let bits: Vec<u16> = vals.iter().map(|&x| bf16::from_f32(x).to_bits()).collect();
    Tensor::from_bytes(ctx, bytemuck::cast_slice(&bits), shape, DType::BF16).unwrap()
}

fn read_bf16(t: &Tensor) -> Vec<f32> {
    let bits: &[u16] = bytemuck::cast_slice(t.contents());
    bits.iter().map(|&b| bf16::from_bits(b).to_f32()).collect()
}

fn lcg(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (((*state >> 33) as u32) as f32) / (u32::MAX as f32) * 2.0 - 1.0
}

fn rmsnorm_head_cpu(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0 / (mean_sq + eps).sqrt();
    x.iter().zip(w).map(|(&v, &g)| f32_to_bf16_round(v * inv * g)).collect()
}

fn rope_neox_cpu(x: &[f32], pos: i32, theta: f32) -> Vec<f32> {
    let half = x.len() / 2;
    let mut out = vec![0.0f32; x.len()];
    for i in 0..half {
        let freq = theta.powf(-((2 * i) as f32) / (x.len() as f32));
        let angle = (pos as f32) * freq;
        let (s, c) = angle.sin_cos();
        out[i] = f32_to_bf16_round(x[i] * c - x[i + half] * s);
        out[i + half] = f32_to_bf16_round(x[i + half] * c + x[i] * s);
    }
    out
}

#[test]
fn dflash2_pack_aux_and_fill_block_ids() {
    let ctx = MetalContext::new().unwrap();
    let (src_rows, dst_rows, off, h, k) = (6, 4, 2, 16, 3);
    let mut rng = 1u64;
    let src_v: Vec<f32> = (0..src_rows * h).map(|_| lcg(&mut rng)).collect();
    let src = bf16_tensor(&ctx, &src_v, &[src_rows, h]);
    let dst = Tensor::zeros(&ctx, &[dst_rows, k * h], DType::BF16).unwrap();

    let draws = u32_tensor(&ctx, &[101, 202, 303, 404], &[4]).unwrap();
    let accepted = u32_tensor(&ctx, &[2], &[1]).unwrap();
    let out_ids_gpu = Tensor::zeros(&ctx, &[8], DType::U32).unwrap();
    let out_ids_host = Tensor::zeros(&ctx, &[8], DType::U32).unwrap();

    let pass = ctx.begin().unwrap();
    pack_aux_bf16(&ctx, &pass, &src, &dst, h, k, 1, off, dst_rows).unwrap();
    fill_block_ids_u32(
        &ctx,
        &pass,
        Some(&draws),
        &out_ids_gpu,
        Arg::Gpu(&accepted),
        248077,
        8,
    )
    .unwrap();
    fill_block_ids_u32(&ctx, &pass, None, &out_ids_host, Arg::Const(999), 248077, 8)
        .unwrap();
    pass.commit_wait().unwrap();

    let got_dst = read_bf16(&dst);
    for r in 0..dst_rows {
        for c in 0..h {
            let exp = f32_to_bf16_round(src_v[(off + r) * h + c]);
            assert_eq!(got_dst[(r * k + 1) * h + c], exp);
        }
    }
    assert_eq!(
        out_ids_gpu.to_u32().unwrap(),
        vec![303, 248077, 248077, 248077, 248077, 248077, 248077, 248077]
    );
    assert_eq!(
        out_ids_host.to_u32().unwrap(),
        vec![999, 248077, 248077, 248077, 248077, 248077, 248077, 248077]
    );
}

#[test]
fn dflash2_grouped_conv_matches_cpu_ref() {
    let ctx = MetalContext::new().unwrap();
    let (rows, h, group_size, taps, block_size) = (8, 64, 16, 2, 4);
    let num_groups = h / group_size;
    let mut rng = 7u64;
    let x_v: Vec<f32> =
        (0..rows * h).map(|_| f32_to_bf16_round(lcg(&mut rng))).collect();
    let d_v: Vec<f32> = (0..rows * 2 * taps * num_groups)
        .map(|_| f32_to_bf16_round(lcg(&mut rng) * 0.2))
        .collect();
    let b_v: Vec<f32> =
        (0..2 * taps * h).map(|_| f32_to_bf16_round(lcg(&mut rng))).collect();

    let x = bf16_tensor(&ctx, &x_v, &[rows, h]);
    let delta = bf16_tensor(&ctx, &d_v, &[rows, 2 * taps * num_groups]);
    let base = bf16_tensor(&ctx, &b_v, &[2, taps, h]);
    let out = Tensor::zeros(&ctx, &[rows, h], DType::BF16).unwrap();

    for side in 0..2 {
        let pass = ctx.begin().unwrap();
        grouped_conv_bf16(
            &ctx, &pass, &x, &delta, &base, &out, rows, h, group_size, taps, side,
            block_size,
        )
        .unwrap();
        pass.commit_wait().unwrap();
        let got = read_bf16(&out);
        for r in 0..rows {
            let pos_in_blk = r % block_size;
            for c in 0..h {
                let g = c / group_size;
                let db = (r * 2 + side) * taps * num_groups;
                let bs = side * taps * h;
                let mut acc = (b_v[bs + c] + d_v[db + g]) * x_v[r * h + c];
                if pos_in_blk >= 1 {
                    acc += (b_v[bs + h + c] + d_v[db + num_groups + g])
                        * x_v[(r - 1) * h + c];
                }
                let exp = f32_to_bf16_round(acc);
                assert!(
                    (got[r * h + c] - exp).abs() <= 1e-2,
                    "side={side} r={r} c={c}: got {} exp {exp}",
                    got[r * h + c]
                );
            }
        }
    }
}

#[test]
fn dflash2_ring_kv_and_attention_match_cpu_ref() {
    let ctx = MetalContext::new().unwrap();
    let (nq, nkv, hd) = (16, 2, 128);
    let (window, ring_slots) = (16, 32);
    let (pos0, ctx_rows, blk_rows) = (26, 10, 4); // wraps across ring_slots=32 and triggers sliding window!
    let eps = 1e-6f32;
    let theta = 10_000_000.0f32;
    let rope_delta = -3i64;
    let mut rng = 42u64;

    let k_ctx_raw: Vec<f32> =
        (0..ctx_rows * nkv * hd).map(|_| f32_to_bf16_round(lcg(&mut rng))).collect();
    let v_ctx_raw: Vec<f32> =
        (0..ctx_rows * nkv * hd).map(|_| f32_to_bf16_round(lcg(&mut rng))).collect();
    let q_blk_raw: Vec<f32> =
        (0..blk_rows * nq * hd).map(|_| f32_to_bf16_round(lcg(&mut rng))).collect();
    let k_blk_raw: Vec<f32> =
        (0..blk_rows * nkv * hd).map(|_| f32_to_bf16_round(lcg(&mut rng))).collect();
    let v_blk_raw: Vec<f32> =
        (0..blk_rows * nkv * hd).map(|_| f32_to_bf16_round(lcg(&mut rng))).collect();
    let q_norm_v: Vec<f32> =
        (0..hd).map(|_| f32_to_bf16_round(1.0 + 0.1 * lcg(&mut rng))).collect();
    let k_norm_v: Vec<f32> =
        (0..hd).map(|_| f32_to_bf16_round(1.0 + 0.1 * lcg(&mut rng))).collect();

    let k_ctx = bf16_tensor(&ctx, &k_ctx_raw, &[ctx_rows, nkv, hd]);
    let v_ctx = bf16_tensor(&ctx, &v_ctx_raw, &[ctx_rows, nkv, hd]);
    let k_ring = Tensor::zeros(&ctx, &[ring_slots, nkv, hd], DType::BF16).unwrap();
    let v_ring = Tensor::zeros(&ctx, &[ring_slots, nkv, hd], DType::BF16).unwrap();
    let q_blk = bf16_tensor(&ctx, &q_blk_raw, &[blk_rows, nq, hd]);
    let k_blk = bf16_tensor(&ctx, &k_blk_raw, &[blk_rows, nkv, hd]);
    let v_blk = bf16_tensor(&ctx, &v_blk_raw, &[blk_rows, nkv, hd]);
    let q_norm = bf16_tensor(&ctx, &q_norm_v, &[hd]);
    let k_norm = bf16_tensor(&ctx, &k_norm_v, &[hd]);

    let valid_ctx = 8usize; // leave last 2 rows uncommitted via Arg::Gpu!
    let valid_t = u32_tensor(&ctx, &[valid_ctx as u32], &[1]).unwrap();
    let base_pos = pos0 + valid_ctx;
    let base_pos_t = u32_tensor(&ctx, &[base_pos as u32], &[1]).unwrap();
    let partial =
        Tensor::zeros(&ctx, &[blk_rows, nq, 4, ATTN_PARTIAL_STRIDE], DType::F32)
            .unwrap();
    let out = Tensor::zeros(&ctx, &[blk_rows, nq, hd], DType::BF16).unwrap();

    // First populate positions 0..pos0 with deterministic entries so sliding window reads valid slots.
    let pre_k_raw: Vec<f32> =
        (0..pos0 * nkv * hd).map(|_| f32_to_bf16_round(lcg(&mut rng))).collect();
    let mut pre_v_raw: Vec<f32> =
        (0..pos0 * nkv * hd).map(|_| f32_to_bf16_round(lcg(&mut rng))).collect();
    // Place a large sentinel at `base_pos - window` (position 18), which is
    // strictly outside every query's per-query window `[base_pos + qr + 1 - window, ..)`
    // so any block-wide `base_pos - window` off-by-one immediately explodes error.
    let excluded_pos = base_pos - window;
    for v in &mut pre_v_raw[excluded_pos * nkv * hd..(excluded_pos + 1) * nkv * hd] {
        *v = 100.0;
    }
    let pre_k = bf16_tensor(&ctx, &pre_k_raw, &[pos0, nkv, hd]);
    let pre_v = bf16_tensor(&ctx, &pre_v_raw, &[pos0, nkv, hd]);

    let pass = ctx.begin().unwrap();
    kv_scatter_ring_bf16(
        &ctx,
        &pass,
        &pre_k,
        &pre_v,
        &k_norm,
        &k_ring,
        &v_ring,
        pos0,
        Arg::Const(pos0),
        0,
        rope_delta,
        nkv,
        ring_slots,
        eps,
        theta,
    )
    .unwrap();
    kv_scatter_ring_bf16(
        &ctx,
        &pass,
        &k_ctx,
        &v_ctx,
        &k_norm,
        &k_ring,
        &v_ring,
        ctx_rows,
        Arg::Gpu(&valid_t),
        pos0,
        rope_delta,
        nkv,
        ring_slots,
        eps,
        theta,
    )
    .unwrap();
    qk_norm_rope_bf16(
        &ctx,
        &pass,
        &q_blk,
        &k_blk,
        &q_norm,
        &k_norm,
        blk_rows,
        Pos::gpu(&base_pos_t, pos0, pos0 + ctx_rows),
        rope_delta,
        nq,
        nkv,
        eps,
        theta,
    )
    .unwrap();
    attn_bf16(
        &ctx,
        &pass,
        &q_blk,
        &k_ring,
        &v_ring,
        &k_blk,
        &v_blk,
        &partial,
        &out,
        blk_rows,
        Pos::gpu(&base_pos_t, pos0, pos0 + ctx_rows),
        nq,
        nkv,
        ring_slots,
        window,
        4,
        true,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    // Exact CPU reference
    let mut cpu_k = vec![vec![0.0f32; nkv * hd]; base_pos];
    let mut cpu_v = vec![vec![0.0f32; nkv * hd]; base_pos];
    for t in 0..pos0 {
        for kv in 0..nkv {
            let off = (t * nkv + kv) * hd;
            let kn = rmsnorm_head_cpu(&pre_k_raw[off..off + hd], &k_norm_v, eps);
            let kr = rope_neox_cpu(&kn, t as i32 + rope_delta as i32, theta);
            cpu_k[t][kv * hd..(kv + 1) * hd].copy_from_slice(&kr);
            cpu_v[t][kv * hd..(kv + 1) * hd].copy_from_slice(&pre_v_raw[off..off + hd]);
        }
    }
    for r in 0..valid_ctx {
        let t = pos0 + r;
        for kv in 0..nkv {
            let off = (r * nkv + kv) * hd;
            let kn = rmsnorm_head_cpu(&k_ctx_raw[off..off + hd], &k_norm_v, eps);
            let kr = rope_neox_cpu(&kn, t as i32 + rope_delta as i32, theta);
            cpu_k[t][kv * hd..(kv + 1) * hd].copy_from_slice(&kr);
            cpu_v[t][kv * hd..(kv + 1) * hd].copy_from_slice(&v_ctx_raw[off..off + hd]);
        }
    }
    let mut cpu_qb = vec![vec![0.0f32; nq * hd]; blk_rows];
    let mut cpu_kb = vec![vec![0.0f32; nkv * hd]; blk_rows];
    for r in 0..blk_rows {
        let p = (base_pos + r) as i32 + rope_delta as i32;
        for h in 0..nq {
            let off = (r * nq + h) * hd;
            let qn = rmsnorm_head_cpu(&q_blk_raw[off..off + hd], &q_norm_v, eps);
            let qr = rope_neox_cpu(&qn, p, theta);
            cpu_qb[r][h * hd..(h + 1) * hd].copy_from_slice(&qr);
        }
        for kv in 0..nkv {
            let off = (r * nkv + kv) * hd;
            let kn = rmsnorm_head_cpu(&k_blk_raw[off..off + hd], &k_norm_v, eps);
            let kr = rope_neox_cpu(&kn, p, theta);
            cpu_kb[r][kv * hd..(kv + 1) * hd].copy_from_slice(&kr);
        }
    }

    let got = read_bf16(&out);
    let scale = (hd as f32).powf(-0.5);
    let mut max_err = 0.0f32;
    for r in 0..blk_rows {
        let p = base_pos + r;
        let ctx_start = (p + 1).saturating_sub(window);
        for h in 0..nq {
            let kv = h / (nq / nkv);
            let qv = &cpu_qb[r][h * hd..(h + 1) * hd];
            let mut scores = Vec::new();
            let mut vs: Vec<&[f32]> = Vec::new();
            for t in ctx_start..base_pos {
                let kvec = &cpu_k[t][kv * hd..(kv + 1) * hd];
                let dot: f32 = qv.iter().zip(kvec).map(|(a, b)| a * b).sum();
                scores.push(dot * scale);
                vs.push(&cpu_v[t][kv * hd..(kv + 1) * hd]);
            }
            for (j, kb_row) in cpu_kb.iter().enumerate().take(r + 1) {
                let kvec = &kb_row[kv * hd..(kv + 1) * hd];
                let dot: f32 = qv.iter().zip(kvec).map(|(a, b)| a * b).sum();
                scores.push(dot * scale);
                let off = (j * nkv + kv) * hd;
                vs.push(&v_blk_raw[off..off + hd]);
            }
            let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|&s| (s - m).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for d in 0..hd {
                let exp_v: f32 =
                    exps.iter().zip(&vs).map(|(&w, v)| w * v[d]).sum::<f32>() / sum;
                let g = got[(r * nq + h) * hd + d];
                max_err = max_err.max((g - exp_v).abs());
            }
        }
    }
    assert!(max_err < 2e-2, "dflash2 attention max_err={max_err}");

    // Also verify single-pass direct BF16 output (`chunks == 1`) matches CPU ref.
    let out_single = Tensor::zeros(&ctx, &[blk_rows, nq, hd], DType::BF16).unwrap();
    let pass = ctx.begin().unwrap();
    attn_bf16(
        &ctx,
        &pass,
        &q_blk,
        &k_ring,
        &v_ring,
        &k_blk,
        &v_blk,
        &partial,
        &out_single,
        blk_rows,
        Pos::gpu(&base_pos_t, pos0, pos0 + ctx_rows),
        nq,
        nkv,
        ring_slots,
        window,
        1,
        true,
    )
    .unwrap();
    pass.commit_wait().unwrap();
    let got_single = read_bf16(&out_single);
    let mut single_err = 0.0f32;
    for (a, b) in got.iter().zip(&got_single) {
        single_err = single_err.max((a - b).abs());
    }
    assert!(
        single_err < 2e-2,
        "dflash2 single-pass vs split-K attention diff={single_err}"
    );

    // Also verify bidirectional block attention (`is_causal = false`) against
    // exact CPU reference (both split-K and single-pass).
    let out_bidir_split =
        Tensor::zeros(&ctx, &[blk_rows, nq, hd], DType::BF16).unwrap();
    let out_bidir_single =
        Tensor::zeros(&ctx, &[blk_rows, nq, hd], DType::BF16).unwrap();
    let pass = ctx.begin().unwrap();
    attn_bf16(
        &ctx,
        &pass,
        &q_blk,
        &k_ring,
        &v_ring,
        &k_blk,
        &v_blk,
        &partial,
        &out_bidir_split,
        blk_rows,
        Pos::gpu(&base_pos_t, pos0, pos0 + ctx_rows),
        nq,
        nkv,
        ring_slots,
        window,
        4,
        false,
    )
    .unwrap();
    attn_bf16(
        &ctx,
        &pass,
        &q_blk,
        &k_ring,
        &v_ring,
        &k_blk,
        &v_blk,
        &partial,
        &out_bidir_single,
        blk_rows,
        Pos::gpu(&base_pos_t, pos0, pos0 + ctx_rows),
        nq,
        nkv,
        ring_slots,
        window,
        1,
        false,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    let got_bs = read_bf16(&out_bidir_split);
    let got_b1 = read_bf16(&out_bidir_single);
    let gqa = nq / nkv;
    let scale = (hd as f32).powf(-0.5);
    let mut bidir_err = 0.0f32;
    let mut bidir_single_err = 0.0f32;
    for (qr, qb_row) in cpu_qb.iter().enumerate().take(blk_rows) {
        let p = base_pos + qr;
        let ctx_start = (p + 1).saturating_sub(window);
        let ctx_len = base_pos.saturating_sub(ctx_start);
        for qh in 0..nq {
            let kv = qh / gqa;
            let qv = &qb_row[qh * hd..(qh + 1) * hd];
            let mut scores = Vec::with_capacity(ctx_len + blk_rows);
            for k_row in &cpu_k[ctx_start..base_pos] {
                let kv_v = &k_row[kv * hd..(kv + 1) * hd];
                let s: f32 =
                    qv.iter().zip(kv_v).map(|(a, b)| a * b).sum::<f32>() * scale;
                scores.push(s);
            }
            for kb_row in cpu_kb.iter().take(blk_rows) {
                let kv_v = &kb_row[kv * hd..(kv + 1) * hd];
                let s: f32 =
                    qv.iter().zip(kv_v).map(|(a, b)| a * b).sum::<f32>() * scale;
                scores.push(s);
            }
            let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let sum_e: f32 = exps.iter().sum();
            for d in 0..hd {
                let mut acc = 0.0f32;
                for (i, t) in (ctx_start..base_pos).enumerate() {
                    acc += exps[i] * cpu_v[t][kv * hd + d];
                }
                for bj in 0..blk_rows {
                    acc += exps[ctx_len + bj] * v_blk_raw[(bj * nkv + kv) * hd + d];
                }
                let exp = f32_to_bf16_round(acc / sum_e);
                let idx = (qr * nq + qh) * hd + d;
                bidir_err = bidir_err.max((got_bs[idx] - exp).abs());
                bidir_single_err = bidir_single_err.max((got_b1[idx] - exp).abs());
            }
        }
    }
    assert!(bidir_err < 2e-2, "dflash2 bidir split-K max_err={bidir_err}");
    assert!(bidir_single_err < 2e-2, "dflash2 bidir single max_err={bidir_single_err}");

    // Verify per-query sliding window exclusion for later queries: overwrite
    // `base_pos + blk_rows - 1 - window` (position 21: inside qr=0..blk_rows-2,
    // strictly excluded from qr=blk_rows-1 whose window starts at 22) with a
    // huge sentinel and verify qr=blk_rows-1 is unchanged while qr=0 changes.
    let partial_excl = base_pos + blk_rows - 1 - window;
    let mut pre_v_mut = pre_v_raw.clone();
    for v in &mut pre_v_mut[partial_excl * nkv * hd..(partial_excl + 1) * nkv * hd] {
        *v = 100.0;
    }
    let pre_v_mut_t = bf16_tensor(&ctx, &pre_v_mut, &[pos0, nkv, hd]);
    let out_bidir_mut = Tensor::zeros(&ctx, &[blk_rows, nq, hd], DType::BF16).unwrap();
    let pass = ctx.begin().unwrap();
    kv_scatter_ring_bf16(
        &ctx,
        &pass,
        &pre_k,
        &pre_v_mut_t,
        &k_norm,
        &k_ring,
        &v_ring,
        pos0,
        Arg::Const(pos0),
        0,
        rope_delta,
        nkv,
        ring_slots,
        eps,
        theta,
    )
    .unwrap();
    kv_scatter_ring_bf16(
        &ctx,
        &pass,
        &k_ctx,
        &v_ctx,
        &k_norm,
        &k_ring,
        &v_ring,
        ctx_rows,
        Arg::Gpu(&valid_t),
        pos0,
        rope_delta,
        nkv,
        ring_slots,
        eps,
        theta,
    )
    .unwrap();
    attn_bf16(
        &ctx,
        &pass,
        &q_blk,
        &k_ring,
        &v_ring,
        &k_blk,
        &v_blk,
        &partial,
        &out_bidir_mut,
        blk_rows,
        Pos::gpu(&base_pos_t, pos0, pos0 + ctx_rows),
        nq,
        nkv,
        ring_slots,
        window,
        4,
        false,
    )
    .unwrap();
    pass.commit_wait().unwrap();
    let got_mut = read_bf16(&out_bidir_mut);
    let row_elems = nq * hd;
    let qr0_delta = got_bs[..row_elems]
        .iter()
        .zip(&got_mut[..row_elems])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let last_off = (blk_rows - 1) * row_elems;
    let qr_last_delta = got_bs[last_off..last_off + row_elems]
        .iter()
        .zip(&got_mut[last_off..last_off + row_elems])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        qr0_delta > 1.0,
        "expected qr=0 to attend position {partial_excl}, got max delta={qr0_delta}"
    );
    assert_eq!(
        qr_last_delta,
        0.0,
        "expected qr={} to exclude position {partial_excl}, got max delta={qr_last_delta}",
        blk_rows - 1
    );
}

#[test]
fn dflash2_pack_aux_hc_mean_and_f32_bridges_match_cpu_ref() {
    let ctx = MetalContext::new().unwrap();
    let (src_rows, dst_rows, off, g, h, k) = (5, 3, 2, 4, 64, 5);
    let mut rng = 999u64;
    let src_bf16_v: Vec<f32> =
        (0..src_rows * g * h).map(|_| f32_to_bf16_round(lcg(&mut rng))).collect();
    let src_f32_v: Vec<f32> = (0..src_rows * g * h).map(|_| lcg(&mut rng)).collect();
    let src_bf16 = bf16_tensor(&ctx, &src_bf16_v, &[src_rows, g * h]);
    let src_f32 = Tensor::from_f32(&ctx, &src_f32_v, &[src_rows, g * h]).unwrap();
    let dst_bf16 = Tensor::zeros(&ctx, &[dst_rows, k * h], DType::BF16).unwrap();
    let dst_from_f32 = Tensor::zeros(&ctx, &[dst_rows, k * h], DType::BF16).unwrap();
    let stream0 = Tensor::zeros(&ctx, &[src_rows, h], DType::BF16).unwrap();
    let widened = Tensor::zeros(&ctx, &[src_rows, h], DType::F32).unwrap();

    let pass = ctx.begin().unwrap();
    pack_aux_hc_mean_bf16(&ctx, &pass, &src_bf16, &dst_bf16, h, g, k, 3, off, dst_rows)
        .unwrap();
    pack_aux_hc_mean_f32_bf16(
        &ctx,
        &pass,
        &src_f32,
        &dst_from_f32,
        h,
        g,
        k,
        2,
        off,
        dst_rows,
    )
    .unwrap();
    extract_stream0_f32_bf16(&ctx, &pass, &src_f32, &stream0, src_rows, g, h).unwrap();
    pass.level_barrier(&[&stream0]).unwrap();
    cast_bf16_to_f32(&ctx, &pass, &stream0, &widened, src_rows * h).unwrap();
    pass.commit_wait().unwrap();

    let got_b = read_bf16(&dst_bf16);
    let got_f = read_bf16(&dst_from_f32);
    let got_s0 = read_bf16(&stream0);
    let got_w = widened.to_f32().unwrap();
    for r in 0..dst_rows {
        for c in 0..h {
            let mut sb = 0.0f32;
            let mut sf = 0.0f32;
            for gi in 0..g {
                sb += src_bf16_v[((off + r) * g + gi) * h + c];
                sf += src_f32_v[((off + r) * g + gi) * h + c];
            }
            assert_eq!(got_b[(r * k + 3) * h + c], f32_to_bf16_round(sb / g as f32));
            assert_eq!(got_f[(r * k + 2) * h + c], f32_to_bf16_round(sf / g as f32));
        }
    }
    for r in 0..src_rows {
        for c in 0..h {
            let exp = f32_to_bf16_round(src_f32_v[(r * g) * h + c]);
            assert_eq!(got_s0[r * h + c], exp);
            assert_eq!(got_w[r * h + c], exp);
        }
    }
}

#[test]
fn dflash2_conv_add_rmsnorm_matches_cpu_ref() {
    let ctx = MetalContext::new().unwrap();
    for h in [2048usize, 2560, 4096, 6656, 8192] {
        let (rows, group_size, taps, block_size) = (6, 16, 2, 6);
        let num_groups = h / group_size;
        let eps = 1e-6f32;
        let mut rng = 31337u64 ^ (h as u64);
        let y_v: Vec<f32> =
            (0..rows * h).map(|_| f32_to_bf16_round(lcg(&mut rng) * 0.5)).collect();
        let x_v: Vec<f32> =
            (0..rows * h).map(|_| f32_to_bf16_round(lcg(&mut rng) * 0.5)).collect();
        let d_v: Vec<f32> = (0..rows * 2 * taps * num_groups)
            .map(|_| f32_to_bf16_round(lcg(&mut rng) * 0.2))
            .collect();
        let b_v: Vec<f32> =
            (0..2 * taps * h).map(|_| f32_to_bf16_round(lcg(&mut rng))).collect();
        let w_v: Vec<f32> =
            (0..h).map(|_| f32_to_bf16_round(1.0 + 0.1 * lcg(&mut rng))).collect();

        let y = bf16_tensor(&ctx, &y_v, &[rows, h]);
        let x = bf16_tensor(&ctx, &x_v, &[rows, h]);
        let delta = bf16_tensor(&ctx, &d_v, &[rows, 2 * taps * num_groups]);
        let base = bf16_tensor(&ctx, &b_v, &[2, taps, h]);
        let norm_w = bf16_tensor(&ctx, &w_v, &[h]);
        let out_norm = Tensor::zeros(&ctx, &[rows, h], DType::BF16).unwrap();

        let pass = ctx.begin().unwrap();
        conv_add_rmsnorm_bf16(
            &ctx, &pass, &y, &delta, &base, &x, &norm_w, &out_norm, rows, h,
            group_size, taps, 1, block_size, eps,
        )
        .unwrap();
        pass.commit_wait().unwrap();

        let got_x = read_bf16(&x);
        let got_norm = read_bf16(&out_norm);
        for r in 0..rows {
            let pos_in_blk = r % block_size;
            let db = (r * 2 + 1) * taps * num_groups;
            let bs = taps * h;
            let mut row_x = vec![0.0f32; h];
            let mut sq_sum = 0.0f32;
            for c in 0..h {
                let g = c / group_size;
                let mut conv = (b_v[bs + c] + d_v[db + g]) * y_v[r * h + c];
                if pos_in_blk >= 1 {
                    conv += (b_v[bs + h + c] + d_v[db + num_groups + g])
                        * y_v[(r - 1) * h + c];
                }
                let sum = f32_to_bf16_round(x_v[r * h + c] + f32_to_bf16_round(conv));
                row_x[c] = sum;
                sq_sum += sum * sum;
                assert!(
                    (got_x[r * h + c] - sum).abs() <= 1e-2,
                    "h={h} residual r={r} c={c}: got {} exp {sum}",
                    got_x[r * h + c]
                );
            }
            let inv_rms = 1.0 / (sq_sum / (h as f32) + eps).sqrt();
            for c in 0..h {
                let exp_n = f32_to_bf16_round(row_x[c] * inv_rms * w_v[c]);
                assert!(
                    (got_norm[r * h + c] - exp_n).abs() <= 2e-2,
                    "h={h} norm r={r} c={c}: got {} exp {exp_n}",
                    got_norm[r * h + c]
                );
            }
        }
    }
}

/// Seeded inputs of one draft-layer epilogue, for running the fused kernel and
/// the three it replaces on the same values.
struct EpilogueInputs {
    y: Tensor,
    x_v: Vec<f32>,
    delta: Tensor,
    base: Tensor,
    norm_w: Tensor,
    rows: usize,
    h: usize,
    group_size: usize,
}

impl EpilogueInputs {
    const TAPS: usize = 2;
    const BLOCK: usize = 8;
    const EPS: f32 = 1e-5;

    fn new(ctx: &MetalContext, rows: usize, h: usize, group_size: usize) -> Self {
        let mut rng = 0x6656u64 ^ ((h * 32 + group_size) as u64);
        let mut vals = |n: usize, scale: f32, bias: f32| -> Vec<f32> {
            (0..n).map(|_| f32_to_bf16_round(bias + scale * lcg(&mut rng))).collect()
        };
        let delta_cols = 2 * Self::TAPS * (h / group_size);
        Self {
            y: bf16_tensor(ctx, &vals(rows * h, 0.5, 0.0), &[rows, h]),
            x_v: vals(rows * h, 0.5, 0.0),
            delta: bf16_tensor(
                ctx,
                &vals(rows * delta_cols, 0.2, 0.0),
                &[rows, delta_cols],
            ),
            base: bf16_tensor(
                ctx,
                &vals(2 * Self::TAPS * h, 1.0, 0.0),
                &[2, Self::TAPS, h],
            ),
            norm_w: bf16_tensor(ctx, &vals(h, 0.1, 1.0), &[h]),
            rows,
            h,
            group_size,
        }
    }

    fn residual(&self, ctx: &MetalContext) -> Tensor {
        bf16_tensor(ctx, &self.x_v, &[self.rows, self.h])
    }

    fn fused(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        x: &Tensor,
        out: &Tensor,
    ) -> Result<()> {
        conv_add_rmsnorm_bf16(
            ctx,
            pass,
            &self.y,
            &self.delta,
            &self.base,
            x,
            &self.norm_w,
            out,
            self.rows,
            self.h,
            self.group_size,
            Self::TAPS,
            1,
            Self::BLOCK,
            Self::EPS,
        )?;
        pass.level_barrier(&[x, out])
    }

    fn separate(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        conv: &Tensor,
        x: &Tensor,
        out: &Tensor,
    ) -> Result<()> {
        grouped_conv_bf16(
            ctx,
            pass,
            &self.y,
            &self.delta,
            &self.base,
            conv,
            self.rows,
            self.h,
            self.group_size,
            Self::TAPS,
            1,
            Self::BLOCK,
        )?;
        pass.level_barrier(&[conv])?;
        crate::kernels::elementwise::add_bf16(ctx, pass, x, conv, x)?;
        pass.level_barrier(&[x])?;
        crate::kernels::norm::rmsnorm_bf16(
            ctx,
            pass,
            x,
            &self.norm_w,
            out,
            Self::EPS,
            0.0,
        )?;
        pass.level_barrier(&[out])
    }
}

/// BF16 bits on a line where neighbouring values differ by one.
fn bf16_order(v: f32) -> i32 {
    let bits = i32::from(bf16::from_f32(v).to_bits());
    if bits & 0x8000 != 0 { 0x8000 - bits } else { bits }
}

#[test]
fn dflash2_conv_add_rmsnorm_matches_separate_kernels() {
    let ctx = MetalContext::new().unwrap();
    // Glimmer's 6656 and both sides of the 4096 and 8192 register-cache limits.
    // Groups of 2 cannot take the vec4 kernels, so they run the scalar ones.
    for (h, group_size) in
        [(4096usize, 16usize), (4112, 16), (6656, 16), (8192, 16), (6656, 2), (8192, 2)]
    {
        let rows = 16;
        let inp = EpilogueInputs::new(&ctx, rows, h, group_size);
        let (x_fused, x_sep) = (inp.residual(&ctx), inp.residual(&ctx));
        let zeros = || Tensor::zeros(&ctx, &[rows, h], DType::BF16).unwrap();
        let (out_fused, out_sep, conv) = (zeros(), zeros(), zeros());

        let pass = ctx.begin().unwrap();
        inp.fused(&ctx, &pass, &x_fused, &out_fused).unwrap();
        inp.separate(&ctx, &pass, &conv, &x_sep, &out_sep).unwrap();
        pass.commit_wait().unwrap();

        let (xf, xs) = (read_bf16(&x_fused), read_bf16(&x_sep));
        let (nf, ns) = (read_bf16(&out_fused), read_bf16(&out_sep));
        for i in 0..rows * h {
            let at = format!("h={h} group={group_size} r={} c={}", i / h, i % h);
            assert_eq!(xf[i].to_bits(), xs[i].to_bits(), "residual {at}");
            assert!(
                (bf16_order(nf[i]) - bf16_order(ns[i])).abs() <= 1,
                "norm {at}: fused {} separate {}",
                nf[i],
                ns[i]
            );
        }
    }
}

#[test]
fn dflash2_conv_add_rmsnorm_rejects_rows_wider_than_its_cache() {
    let ctx = MetalContext::new().unwrap();
    let h = 8208;
    let inp = EpilogueInputs::new(&ctx, 1, h, 16);
    let (x, out) =
        (inp.residual(&ctx), Tensor::zeros(&ctx, &[1, h], DType::BF16).unwrap());
    let pass = ctx.begin().unwrap();
    let err = inp.fused(&ctx, &pass, &x, &out).unwrap_err().to_string();
    assert!(err.contains("h=8208"), "{err}");
}

/// Interleaved A/B of the fused epilogue against the three kernels it replaces,
/// at the widths of Qwen4 and Glimmer.
#[test]
#[ignore = "timing only"]
fn dflash2_conv_add_rmsnorm_timing() {
    const ITERS: usize = 64;
    const ROUNDS: usize = 15;
    let ctx = MetalContext::new().unwrap();
    for (h, rows) in [(2560usize, 6usize), (6656, 1), (6656, 6), (6656, 16)] {
        let inp = EpilogueInputs::new(&ctx, rows, h, 16);
        let x = inp.residual(&ctx);
        let out = Tensor::zeros(&ctx, &[rows, h], DType::BF16).unwrap();
        let conv = Tensor::zeros(&ctx, &[rows, h], DType::BF16).unwrap();
        let time = |fused: bool| -> f64 {
            let pass = ctx.begin_concurrent().unwrap();
            for _ in 0..ITERS {
                if fused {
                    inp.fused(&ctx, &pass, &x, &out).unwrap();
                } else {
                    inp.separate(&ctx, &pass, &conv, &x, &out).unwrap();
                }
            }
            let done = pass.commit().unwrap().wait_retain().unwrap();
            let t = done.timing().unwrap();
            (t.gpu_end_secs - t.gpu_start_secs) * 1e6 / ITERS as f64
        };
        // The first round compiles the pipelines and warms the GPU up.
        let (mut fused, mut separate) = (Vec::new(), Vec::new());
        for round in 0..=ROUNDS {
            let (f, s) = if round % 2 == 0 {
                let f = time(true);
                (f, time(false))
            } else {
                let s = time(false);
                (time(true), s)
            };
            if round > 0 {
                fused.push(f);
                separate.push(s);
            }
        }
        let wins = fused.iter().zip(&separate).filter(|(f, s)| f < s).count();
        fused.sort_by(f64::total_cmp);
        separate.sort_by(f64::total_cmp);
        let (f, s) = (fused[ROUNDS / 2], separate[ROUNDS / 2]);
        eprintln!(
            "h={h} rows={rows}: fused {f:.2} us, separate {s:.2} us ({:+.1}%), \
             fused won {wins}/{ROUNDS}",
            (f / s - 1.0) * 100.0
        );
    }
}

#[test]
fn dflash2_topk16_and_selector_match_cpu_ref() {
    let ctx = MetalContext::new().unwrap();
    let (rows, vocab, top_k, rank) = (3, 5000, 16, 64);
    let mut rng = 123u64;
    let mut logits_v: Vec<f32> =
        (0..rows * vocab).map(|_| lcg(&mut rng) * 3.0).collect();
    // Inject deterministic ties to verify lowest-id tie-breaking.
    logits_v[17] = 10.0;
    logits_v[4096] = 10.0;

    let logits = Tensor::from_f32(&ctx, &logits_v, &[rows, vocab]).unwrap();
    let part_wgs = topk_part_wgs(vocab);
    let part_vals = Tensor::zeros(&ctx, &[rows, part_wgs * top_k], DType::F32).unwrap();
    let part_ids = Tensor::zeros(&ctx, &[rows, part_wgs * top_k], DType::U32).unwrap();
    let cand_vals = Tensor::zeros(&ctx, &[rows, top_k], DType::F32).unwrap();
    let cand_ids = Tensor::zeros(&ctx, &[rows, top_k], DType::U32).unwrap();

    let h_proj_v: Vec<f32> =
        (0..rows * rank).map(|_| f32_to_bf16_round(lcg(&mut rng))).collect();
    let pred_cb_v: Vec<f32> =
        (0..vocab * rank).map(|_| f32_to_bf16_round(lcg(&mut rng) * 0.5)).collect();
    let succ_cb_v: Vec<f32> =
        (0..vocab * rank).map(|_| f32_to_bf16_round(lcg(&mut rng) * 0.5)).collect();

    let h_proj = bf16_tensor(&ctx, &h_proj_v, &[rows, rank]);
    let pred_cb = bf16_tensor(&ctx, &pred_cb_v, &[vocab, rank]);
    let succ_cb = bf16_tensor(&ctx, &succ_cb_v, &[vocab, rank]);
    let anchor = 77u32;
    let block_ids = u32_tensor(&ctx, &[anchor, 0, 0, 0], &[4]).unwrap();
    let out_greedy = Tensor::zeros(&ctx, &[rows], DType::U32).unwrap();
    let out_probs = Tensor::zeros(&ctx, &[rows], DType::F32).unwrap();
    let dists_greedy = DraftDists::new(&ctx, rows).unwrap();

    let pass = ctx.begin().unwrap();
    topk16_f32(
        &ctx,
        &pass,
        &logits,
        &part_vals,
        &part_ids,
        &cand_vals,
        &cand_ids,
        rows,
        vocab,
        top_k,
        TopkLayout::Full,
    )
    .unwrap();
    selector_bf16(
        &ctx,
        &pass,
        &cand_ids,
        &cand_vals,
        Some((&h_proj, &pred_cb, &succ_cb)),
        &block_ids,
        &out_greedy,
        &out_probs,
        &dists_greedy,
        rows,
        vocab,
        rank,
        top_k,
        0.0,
        0,
        1.0,
        0.0,
        1.0,
        0.0,
        false,
        0,
        0,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    let got_ids = cand_ids.to_u32().unwrap();
    let got_vals = cand_vals.to_f32().unwrap();
    // Check top-16 exactness & tie-break
    for r in 0..rows {
        let mut pairs: Vec<(f32, u32)> =
            (0..vocab).map(|i| (logits_v[r * vocab + i], i as u32)).collect();
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for k in 0..top_k {
            assert_eq!(got_ids[r * top_k + k], pairs[k].1, "row {r} k={k}");
            assert_eq!(got_vals[r * top_k + k], pairs[k].0, "row {r} k={k}");
        }
    }

    // Check greedy Markov walk and top-1 selector confidence probs against CPU reference
    let got_probs = out_probs.to_f32().unwrap();
    let mut prev = anchor as usize;
    let mut exp_tokens = Vec::new();
    for e in 0..rows {
        let mut best_c = 0usize;
        let mut best_s = f32::NEG_INFINITY;
        let mut scores = vec![0.0f32; top_k];
        for c in 0..top_k {
            let cid = got_ids[e * top_k + c] as usize;
            let mut dot = 0.0f32;
            for i in 0..rank {
                dot += pred_cb_v[prev * rank + i]
                    * h_proj_v[e * rank + i]
                    * succ_cb_v[cid * rank + i];
            }
            let s = got_vals[e * top_k + c] + dot;
            scores[c] = s;
            if s > best_s {
                best_s = s;
                best_c = c;
            }
        }
        let sum_e: f32 = scores.iter().map(|&s| (s - best_s).exp()).sum();
        let exp_prob = 1.0 / sum_e;
        assert!(
            (got_probs[e] - exp_prob).abs() < 1e-4,
            "slot {e}: got prob {} exp {exp_prob}",
            got_probs[e]
        );
        let tok = got_ids[e * top_k + best_c];
        exp_tokens.push(tok);
        prev = tok as usize;
    }
    assert_eq!(out_greedy.to_u32().unwrap(), exp_tokens);

    // Also verify narrow active_range topk16 skips the -inf gap identically.
    let (low_end, high_start) = (2048usize, 4500usize);
    let mut narrow_v = logits_v.clone();
    for r in 0..rows {
        for i in low_end..high_start {
            narrow_v[r * vocab + i] = f32::NEG_INFINITY;
        }
    }
    let narrow_logits = Tensor::from_f32(&ctx, &narrow_v, &[rows, vocab]).unwrap();
    let narrow_cvals = Tensor::zeros(&ctx, &[rows, top_k], DType::F32).unwrap();
    let narrow_cids = Tensor::zeros(&ctx, &[rows, top_k], DType::U32).unwrap();
    let pass = ctx.begin().unwrap();
    topk16_f32(
        &ctx,
        &pass,
        &narrow_logits,
        &part_vals,
        &part_ids,
        &narrow_cvals,
        &narrow_cids,
        rows,
        vocab,
        top_k,
        TopkLayout::StridedNarrow { low_end, high_start },
    )
    .unwrap();
    pass.commit_wait().unwrap();
    let n_ids = narrow_cids.to_u32().unwrap();
    let n_vals = narrow_cvals.to_f32().unwrap();
    for r in 0..rows {
        let mut pairs: Vec<(f32, u32)> = (0..low_end)
            .chain(high_start..vocab)
            .map(|i| (narrow_v[r * vocab + i], i as u32))
            .collect();
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for k in 0..top_k {
            assert_eq!(n_ids[r * top_k + k], pairs[k].1, "narrow row {r} k={k}");
            assert_eq!(n_vals[r * top_k + k], pairs[k].0, "narrow row {r} k={k}");
        }
    }

    // Also test sampled mode (unfiltered + top_k/top_p/min_p filtered) writes
    // normalized probabilities summing to 1.0 over the surviving support.
    let out_samp = Tensor::zeros(&ctx, &[rows], DType::U32).unwrap();
    let dists_samp = DraftDists::new(&ctx, rows).unwrap();
    let pass = ctx.begin().unwrap();
    selector_bf16(
        &ctx,
        &pass,
        &cand_ids,
        &cand_vals,
        Some((&h_proj, &pred_cb, &succ_cb)),
        &block_ids,
        &out_samp,
        &out_probs,
        &dists_samp,
        rows,
        vocab,
        rank,
        top_k,
        1.0,
        0,
        1.0,
        0.0,
        1.0,
        0.0,
        false,
        42,
        7,
    )
    .unwrap();
    pass.commit_wait().unwrap();
    let (d_ids, d_probs, d_counts) = dists_samp.raw_buffers();
    let counts = d_counts.to_u32().unwrap();
    let probs = d_probs.to_f32().unwrap();
    let ids_all = d_ids.to_u32().unwrap();
    let samp_toks = out_samp.to_u32().unwrap();
    for e in 0..rows {
        assert_eq!(counts[e] as usize, top_k);
        let row_probs = &probs[e * SAMPLE_K_CAP..e * SAMPLE_K_CAP + top_k];
        let row_ids = &ids_all[e * SAMPLE_K_CAP..e * SAMPLE_K_CAP + top_k];
        let sum: f32 = row_probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "slot {e} prob sum={sum}");
        assert!(row_ids.contains(&samp_toks[e]), "drawn token not in candidate set");
    }

    // Filtered sampled mode: top_k=6, top_p=0.80, min_p=0.10 must prune tail
    // candidates and still produce a valid normalized distribution.
    let out_filt = Tensor::zeros(&ctx, &[rows], DType::U32).unwrap();
    let dists_filt = DraftDists::new(&ctx, rows).unwrap();
    let pass = ctx.begin().unwrap();
    selector_bf16(
        &ctx,
        &pass,
        &cand_ids,
        &cand_vals,
        Some((&h_proj, &pred_cb, &succ_cb)),
        &block_ids,
        &out_filt,
        &out_probs,
        &dists_filt,
        rows,
        vocab,
        rank,
        top_k,
        1.0,
        6,
        0.80,
        0.10,
        1.0,
        0.0,
        false,
        42,
        7,
    )
    .unwrap();
    pass.commit_wait().unwrap();
    let (f_ids, f_probs, f_counts) = dists_filt.raw_buffers();
    let f_cnt = f_counts.to_u32().unwrap();
    let f_p = f_probs.to_f32().unwrap();
    let f_i = f_ids.to_u32().unwrap();
    let f_toks = out_filt.to_u32().unwrap();
    for e in 0..rows {
        let n = f_cnt[e] as usize;
        assert!((1..=6).contains(&n), "slot {e} filtered count={n}");
        let row_probs = &f_p[e * SAMPLE_K_CAP..e * SAMPLE_K_CAP + n];
        let row_ids = &f_i[e * SAMPLE_K_CAP..e * SAMPLE_K_CAP + n];
        let sum: f32 = row_probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "slot {e} filtered prob sum={sum}");
        assert!(row_ids.contains(&f_toks[e]), "filtered draw not in surviving set");
    }

    // Verify TopkLayout::CompactNarrow emits exact full-vocab ids across low + special slices.
    let (low_end, high_start) = (2500usize, 4700usize);
    let spec_len = vocab - high_start;
    let mut compact_v = Vec::with_capacity(rows * (low_end + spec_len));
    for r in 0..rows {
        compact_v.extend_from_slice(&logits_v[r * vocab..r * vocab + low_end]);
    }
    for r in 0..rows {
        compact_v.extend_from_slice(&logits_v[r * vocab + high_start..(r + 1) * vocab]);
    }
    let compact_logits =
        Tensor::from_f32(&ctx, &compact_v, &[rows * (low_end + spec_len)]).unwrap();
    let pass = ctx.begin().unwrap();
    topk16_f32(
        &ctx,
        &pass,
        &compact_logits,
        &part_vals,
        &part_ids,
        &cand_vals,
        &cand_ids,
        rows,
        vocab,
        top_k,
        TopkLayout::CompactNarrow { low_end, high_start },
    )
    .unwrap();
    pass.commit_wait().unwrap();
    let got_c_ids = cand_ids.to_u32().unwrap();
    let got_c_vals = cand_vals.to_f32().unwrap();
    for r in 0..rows {
        let mut pairs: Vec<(f32, u32)> = (0..low_end)
            .chain(high_start..vocab)
            .map(|i| (logits_v[r * vocab + i], i as u32))
            .collect();
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for k in 0..top_k {
            assert_eq!(got_c_ids[r * top_k + k], pairs[k].1, "compact row {r} k={k}");
            assert_eq!(got_c_vals[r * top_k + k], pairs[k].0, "compact row {r} k={k}");
        }
    }

    // Verify DFlash v1 selector-less mode (`rank = 0`, greedy + sampled) and
    // DFlash2 `softcap_after = true` mode (Inkling 2 Mini `final_logit_softcapping = 30.0`).
    let out_v1 = Tensor::zeros(&ctx, &[rows], DType::U32).unwrap();
    let probs_v1 = Tensor::zeros(&ctx, &[rows], DType::F32).unwrap();
    let dists_v1 = DraftDists::new(&ctx, rows).unwrap();
    let pass = ctx.begin().unwrap();
    // Restore full top-16 candidates into cand_ids / cand_vals first.
    topk16_f32(
        &ctx,
        &pass,
        &logits,
        &part_vals,
        &part_ids,
        &cand_vals,
        &cand_ids,
        rows,
        vocab,
        top_k,
        TopkLayout::Full,
    )
    .unwrap();
    selector_bf16(
        &ctx, &pass, &cand_ids, &cand_vals, None, &block_ids, &out_v1, &probs_v1,
        &dists_v1, rows, vocab, 0, top_k, 0.0, 0, 1.0, 0.0, 1.0, 0.0, false, 0, 0,
    )
    .unwrap();
    pass.commit_wait().unwrap();
    let got_v1 = out_v1.to_u32().unwrap();
    for r in 0..rows {
        assert_eq!(got_v1[r], got_ids[r * top_k], "v1 greedy row {r}");
    }

    // Check `softcap_after = true` matches `cap * tanh((u + tr) / cap)` against CPU ref.
    let cap = 3.0f32; // small cap so before-vs-after softcap differs measurably
    let out_sc_after = Tensor::zeros(&ctx, &[rows], DType::U32).unwrap();
    let probs_sc_after = Tensor::zeros(&ctx, &[rows], DType::F32).unwrap();
    let dists_sc_after = DraftDists::new(&ctx, rows).unwrap();
    let pass = ctx.begin().unwrap();
    selector_bf16(
        &ctx,
        &pass,
        &cand_ids,
        &cand_vals,
        Some((&h_proj, &pred_cb, &succ_cb)),
        &block_ids,
        &out_sc_after,
        &probs_sc_after,
        &dists_sc_after,
        rows,
        vocab,
        rank,
        top_k,
        0.0,
        0,
        1.0,
        0.0,
        1.0,
        cap,
        true,
        0,
        0,
    )
    .unwrap();
    pass.commit_wait().unwrap();
    let got_sc_toks = out_sc_after.to_u32().unwrap();
    let got_sc_probs = probs_sc_after.to_f32().unwrap();
    let mut prev_sc = anchor as usize;
    for e in 0..rows {
        let mut scores = vec![0.0f32; top_k];
        let mut best_c = 0usize;
        let mut best_s = f32::NEG_INFINITY;
        for c in 0..top_k {
            let cid = got_ids[e * top_k + c] as usize;
            let mut dot = 0.0f32;
            for i in 0..rank {
                dot += pred_cb_v[prev_sc * rank + i]
                    * h_proj_v[e * rank + i]
                    * succ_cb_v[cid * rank + i];
            }
            let s = ((got_vals[e * top_k + c] + dot) / cap).tanh() * cap;
            scores[c] = s;
            if s > best_s {
                best_s = s;
                best_c = c;
            }
        }
        let exp_tok = got_ids[e * top_k + best_c];
        assert_eq!(got_sc_toks[e], exp_tok, "softcap_after row {e}");
        let sum_e: f32 = scores.iter().map(|&s| (s - best_s).exp()).sum();
        assert!(
            (got_sc_probs[e] - 1.0 / sum_e).abs() < 1e-4,
            "softcap_after prob row {e}: got {} exp {}",
            got_sc_probs[e],
            1.0 / sum_e
        );
        prev_sc = exp_tok as usize;
    }
}

/// `tree_selector_bf16` reads `h_proj`, `pred_cb`, and `succ_cb` as BF16
/// matrices; it must reject Q8_0 (`I8`) codebooks, non-BF16 `h_proj`, and
/// undersized codebook shapes before dispatching.
#[test]
fn tree_selector_bf16_rejects_non_bf16_or_bad_shape_codebooks() {
    let ctx = MetalContext::new().unwrap();
    let (vocab, rank) = (16usize, 256usize);
    let u32s = |n: usize| Tensor::zeros(&ctx, &[n], DType::U32).unwrap();
    let ids = u32s(16);
    let vals = Tensor::zeros(&ctx, &[16], DType::F32).unwrap();
    let h_bf16 = Tensor::zeros(&ctx, &[1, rank], DType::BF16).unwrap();
    let h_f32 = Tensor::zeros(&ctx, &[1, rank], DType::F32).unwrap();
    let cb_ok = Tensor::zeros(&ctx, &[vocab, rank], DType::BF16).unwrap();
    let cb_i8 = Tensor::zeros(&ctx, &[vocab, (rank / 32) * 34], DType::I8).unwrap();
    let cb_short = Tensor::zeros(&ctx, &[vocab - 1, rank], DType::BF16).unwrap();
    for (hp, pred, succ, want) in [
        (&h_bf16, &cb_i8, &cb_ok, "requires BF16 codebooks"),
        (&h_bf16, &cb_ok, &cb_i8, "requires BF16 codebooks"),
        (&h_bf16, &cb_short, &cb_short, "requires BF16 codebooks"),
        (&h_f32, &cb_ok, &cb_ok, "requires BF16 h_proj"),
    ] {
        let pass = ctx.begin().unwrap();
        let got = crate::kernels::dflash2::tree_selector_bf16(
            &ctx,
            &pass,
            &ids,
            &vals,
            Some((hp, pred, succ)),
            &ids,
            &ids,
            &ids,
            &ids,
            &ids,
            &ids,
            None,
            1,
            4,
            vocab,
            rank,
            16,
            1.0,
            0.0,
            false,
            -20.0,
        );
        pass.commit_wait().unwrap();
        let err = got.expect_err("invalid tree_selector_bf16 input accepted");
        assert!(err.to_string().contains(want), "expected '{want}', got '{err}'");
    }
}

/// Verifies `tree_selector_bf16` writes exact cumulative log-probabilities
/// into `out_logps` when `Some(...)` (matching CPU `build_tree_from_candidates`)
/// and leaves `out_logps` untouched when `None`.
#[test]
fn tree_selector_bf16_emits_exact_cumulative_logps() {
    use crate::spec::tree::{
        MarkovScorer, TreeBuildConfig, build_tree_from_candidates,
    };

    let ctx = MetalContext::new().unwrap();
    let (num_pred, tree_budget, vocab, rank, top_k) =
        (4usize, 8usize, 16usize, 32usize, 4usize);
    let mut rng = 0x5EED_1234u64;
    let mut cand_ids_v = Vec::with_capacity(num_pred * top_k);
    let mut cand_vals_v = Vec::with_capacity(num_pred * top_k);
    let mut cpu_cands = Vec::with_capacity(num_pred);
    for _ in 0..num_pred {
        let mut row = Vec::with_capacity(top_k);
        for c in 0..top_k {
            let tok = (c * 3 + 1) as u32;
            let val = 2.0 - 0.35 * c as f32 + lcg(&mut rng) * 0.1;
            cand_ids_v.push(tok);
            cand_vals_v.push(val);
            row.push((tok, val));
        }
        cpu_cands.push(row);
    }
    let h_proj_v: Vec<f32> =
        (0..num_pred * rank).map(|_| f32_to_bf16_round(lcg(&mut rng) * 0.4)).collect();
    let pred_cb_v: Vec<f32> =
        (0..vocab * rank).map(|_| f32_to_bf16_round(lcg(&mut rng) * 0.4)).collect();
    let succ_cb_v: Vec<f32> =
        (0..vocab * rank).map(|_| f32_to_bf16_round(lcg(&mut rng) * 0.4)).collect();

    let cand_ids = u32_tensor(&ctx, &cand_ids_v, &[num_pred, top_k]).unwrap();
    let cand_vals = Tensor::from_f32(&ctx, &cand_vals_v, &[num_pred, top_k]).unwrap();
    let h_proj = bf16_tensor(&ctx, &h_proj_v, &[num_pred, rank]);
    let pred_cb = bf16_tensor(&ctx, &pred_cb_v, &[vocab, rank]);
    let succ_cb = bf16_tensor(&ctx, &succ_cb_v, &[vocab, rank]);
    let anchor = 2u32;
    let anchor_buf = u32_tensor(&ctx, &[anchor], &[1]).unwrap();
    let out_tokens = Tensor::zeros(&ctx, &[16], DType::U32).unwrap();
    let out_parents = Tensor::zeros(&ctx, &[16], DType::U32).unwrap();
    let out_depths = Tensor::zeros(&ctx, &[16], DType::U32).unwrap();
    let out_masks = Tensor::zeros(&ctx, &[16], DType::U32).unwrap();
    let out_meta = Tensor::zeros(&ctx, &[2], DType::U32).unwrap();
    let out_logps = Tensor::from_f32(&ctx, &[-99.0; 16], &[16]).unwrap();

    // Passing `None` must not touch `out_logps`.
    let pass = ctx.begin().unwrap();
    crate::kernels::dflash2::tree_selector_bf16(
        &ctx,
        &pass,
        &cand_ids,
        &cand_vals,
        Some((&h_proj, &pred_cb, &succ_cb)),
        &anchor_buf,
        &out_tokens,
        &out_parents,
        &out_depths,
        &out_masks,
        &out_meta,
        None,
        num_pred,
        tree_budget,
        vocab,
        rank,
        top_k,
        1.0,
        0.0,
        false,
        -10.0,
    )
    .unwrap();
    pass.commit_wait().unwrap();
    assert_eq!(out_logps.to_f32().unwrap()[0], -99.0);

    // Passing `Some(&out_logps)` writes exact cumulative log_probs matching CPU.
    let pass = ctx.begin().unwrap();
    crate::kernels::dflash2::tree_selector_bf16(
        &ctx,
        &pass,
        &cand_ids,
        &cand_vals,
        Some((&h_proj, &pred_cb, &succ_cb)),
        &anchor_buf,
        &out_tokens,
        &out_parents,
        &out_depths,
        &out_masks,
        &out_meta,
        Some(&out_logps),
        num_pred,
        tree_budget,
        vocab,
        rank,
        top_k,
        1.0,
        0.0,
        false,
        -10.0,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    let meta = out_meta.to_u32().unwrap();
    let len = meta[0] as usize;
    assert_eq!(len, tree_budget);
    let gpu_toks = &out_tokens.to_u32().unwrap()[..len];
    let gpu_parents = &out_parents.to_u32().unwrap()[..len];
    let gpu_logps = &out_logps.to_f32().unwrap()[..len];

    let scorer = MarkovScorer {
        hidden_proj: &h_proj_v,
        pred_cb: &pred_cb_v,
        succ_cb: &succ_cb_v,
        vocab_size: vocab,
        rank,
        output_mult: 1.0,
        softcap: 0.0,
        softcap_after: false,
    };
    let cpu = build_tree_from_candidates(
        anchor,
        &cpu_cands,
        Some(&scorer),
        TreeBuildConfig { budget: tree_budget, max_depth: num_pred, min_logp: -10.0 },
    );
    assert_eq!(cpu.len(), len);
    assert_eq!(gpu_toks, cpu.tokens().as_slice());
    assert_eq!(gpu_parents, cpu.parents().as_slice());
    assert_eq!(gpu_logps[0], 0.0);
    for (i, row) in cpu.rows.iter().enumerate() {
        let diff = (gpu_logps[i] - row.log_prob).abs();
        assert!(
            diff < 1e-4,
            "node {i} logp mismatch: gpu={} cpu={} diff={diff}",
            gpu_logps[i],
            row.log_prob
        );
    }
}

/// Verifies `kv_scatter_ring_bf16` and `attn_bf16` with a non-power-of-two
/// `ring_slots` (`window = 16, ring_slots = 24`) across a wrap boundary.
#[test]
fn dflash2_non_pow2_ring_kv_and_attention_match_cpu_ref() {
    let ctx = MetalContext::new().unwrap();
    let (nq, nkv, hd) = (16, 2, 128);
    let (window, ring_slots) = (16, 24);
    let (pos0, ctx_rows, blk_rows) = (20, 8, 4); // writes slots 20..23, 0..3
    let eps = 1e-6f32;
    let theta = 10_000.0f32;
    let rope_delta = -1i64;
    let mut rng = 1337u64;

    let pre_k_raw: Vec<f32> =
        (0..pos0 * nkv * hd).map(|_| f32_to_bf16_round(lcg(&mut rng))).collect();
    let pre_v_raw: Vec<f32> =
        (0..pos0 * nkv * hd).map(|_| f32_to_bf16_round(lcg(&mut rng))).collect();
    let k_ctx_raw: Vec<f32> =
        (0..ctx_rows * nkv * hd).map(|_| f32_to_bf16_round(lcg(&mut rng))).collect();
    let v_ctx_raw: Vec<f32> =
        (0..ctx_rows * nkv * hd).map(|_| f32_to_bf16_round(lcg(&mut rng))).collect();
    let q_blk_raw: Vec<f32> =
        (0..blk_rows * nq * hd).map(|_| f32_to_bf16_round(lcg(&mut rng))).collect();
    let k_blk_raw: Vec<f32> =
        (0..blk_rows * nkv * hd).map(|_| f32_to_bf16_round(lcg(&mut rng))).collect();
    let v_blk_raw: Vec<f32> =
        (0..blk_rows * nkv * hd).map(|_| f32_to_bf16_round(lcg(&mut rng))).collect();
    let q_norm_v: Vec<f32> =
        (0..hd).map(|_| f32_to_bf16_round(1.0 + 0.1 * lcg(&mut rng))).collect();
    let k_norm_v: Vec<f32> =
        (0..hd).map(|_| f32_to_bf16_round(1.0 + 0.1 * lcg(&mut rng))).collect();

    let pre_k = bf16_tensor(&ctx, &pre_k_raw, &[pos0, nkv, hd]);
    let pre_v = bf16_tensor(&ctx, &pre_v_raw, &[pos0, nkv, hd]);
    let k_ctx = bf16_tensor(&ctx, &k_ctx_raw, &[ctx_rows, nkv, hd]);
    let v_ctx = bf16_tensor(&ctx, &v_ctx_raw, &[ctx_rows, nkv, hd]);
    let k_ring = Tensor::zeros(&ctx, &[ring_slots, nkv, hd], DType::BF16).unwrap();
    let v_ring = Tensor::zeros(&ctx, &[ring_slots, nkv, hd], DType::BF16).unwrap();
    let q_blk = bf16_tensor(&ctx, &q_blk_raw, &[blk_rows, nq, hd]);
    let k_blk = bf16_tensor(&ctx, &k_blk_raw, &[blk_rows, nkv, hd]);
    let v_blk = bf16_tensor(&ctx, &v_blk_raw, &[blk_rows, nkv, hd]);
    let q_norm = bf16_tensor(&ctx, &q_norm_v, &[hd]);
    let k_norm = bf16_tensor(&ctx, &k_norm_v, &[hd]);
    let base_pos = pos0 + ctx_rows;
    let partial =
        Tensor::zeros(&ctx, &[blk_rows, nq, 4, ATTN_PARTIAL_STRIDE], DType::F32)
            .unwrap();
    let out = Tensor::zeros(&ctx, &[blk_rows, nq, hd], DType::BF16).unwrap();

    let pass = ctx.begin().unwrap();
    kv_scatter_ring_bf16(
        &ctx,
        &pass,
        &pre_k,
        &pre_v,
        &k_norm,
        &k_ring,
        &v_ring,
        pos0,
        Arg::Const(pos0),
        0,
        rope_delta,
        nkv,
        ring_slots,
        eps,
        theta,
    )
    .unwrap();
    kv_scatter_ring_bf16(
        &ctx,
        &pass,
        &k_ctx,
        &v_ctx,
        &k_norm,
        &k_ring,
        &v_ring,
        ctx_rows,
        Arg::Const(ctx_rows),
        pos0,
        rope_delta,
        nkv,
        ring_slots,
        eps,
        theta,
    )
    .unwrap();
    qk_norm_rope_bf16(
        &ctx,
        &pass,
        &q_blk,
        &k_blk,
        &q_norm,
        &k_norm,
        blk_rows,
        Pos::host(base_pos),
        rope_delta,
        nq,
        nkv,
        eps,
        theta,
    )
    .unwrap();
    attn_bf16(
        &ctx,
        &pass,
        &q_blk,
        &k_ring,
        &v_ring,
        &k_blk,
        &v_blk,
        &partial,
        &out,
        blk_rows,
        Pos::host(base_pos),
        nq,
        nkv,
        ring_slots,
        window,
        4,
        false,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    let mut cpu_k = vec![vec![0.0f32; nkv * hd]; base_pos];
    let mut cpu_v = vec![vec![0.0f32; nkv * hd]; base_pos];
    for t in 0..pos0 {
        for kv in 0..nkv {
            let off = (t * nkv + kv) * hd;
            let kn = rmsnorm_head_cpu(&pre_k_raw[off..off + hd], &k_norm_v, eps);
            let kr = rope_neox_cpu(&kn, t as i32 + rope_delta as i32, theta);
            cpu_k[t][kv * hd..(kv + 1) * hd].copy_from_slice(&kr);
            cpu_v[t][kv * hd..(kv + 1) * hd].copy_from_slice(&pre_v_raw[off..off + hd]);
        }
    }
    for r in 0..ctx_rows {
        let t = pos0 + r;
        for kv in 0..nkv {
            let off = (r * nkv + kv) * hd;
            let kn = rmsnorm_head_cpu(&k_ctx_raw[off..off + hd], &k_norm_v, eps);
            let kr = rope_neox_cpu(&kn, t as i32 + rope_delta as i32, theta);
            cpu_k[t][kv * hd..(kv + 1) * hd].copy_from_slice(&kr);
            cpu_v[t][kv * hd..(kv + 1) * hd].copy_from_slice(&v_ctx_raw[off..off + hd]);
        }
    }
    let mut cpu_qb = vec![vec![0.0f32; nq * hd]; blk_rows];
    let mut cpu_kb = vec![vec![0.0f32; nkv * hd]; blk_rows];
    for r in 0..blk_rows {
        let p = (base_pos + r) as i32 + rope_delta as i32;
        for h in 0..nq {
            let off = (r * nq + h) * hd;
            let qn = rmsnorm_head_cpu(&q_blk_raw[off..off + hd], &q_norm_v, eps);
            let qr = rope_neox_cpu(&qn, p, theta);
            cpu_qb[r][h * hd..(h + 1) * hd].copy_from_slice(&qr);
        }
        for kv in 0..nkv {
            let off = (r * nkv + kv) * hd;
            let kn = rmsnorm_head_cpu(&k_blk_raw[off..off + hd], &k_norm_v, eps);
            let kr = rope_neox_cpu(&kn, p, theta);
            cpu_kb[r][kv * hd..(kv + 1) * hd].copy_from_slice(&kr);
        }
    }

    let got = read_bf16(&out);
    let scale = (hd as f32).powf(-0.5);
    let mut max_err = 0.0f32;
    for r in 0..blk_rows {
        let p = base_pos + r;
        let ctx_start = (p + 1).saturating_sub(window);
        for h in 0..nq {
            let kv = h / (nq / nkv);
            let qv = &cpu_qb[r][h * hd..(h + 1) * hd];
            let mut scores = Vec::new();
            let mut vs: Vec<&[f32]> = Vec::new();
            for t in ctx_start..base_pos {
                let kvec = &cpu_k[t][kv * hd..(kv + 1) * hd];
                scores
                    .push(qv.iter().zip(kvec).map(|(a, b)| a * b).sum::<f32>() * scale);
                vs.push(&cpu_v[t][kv * hd..(kv + 1) * hd]);
            }
            for (j, kb_row) in cpu_kb.iter().enumerate() {
                let kvec = &kb_row[kv * hd..(kv + 1) * hd];
                scores
                    .push(qv.iter().zip(kvec).map(|(a, b)| a * b).sum::<f32>() * scale);
                let off = (j * nkv + kv) * hd;
                vs.push(&v_blk_raw[off..off + hd]);
            }
            let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|&s| (s - m).exp()).collect();
            let sum_e: f32 = exps.iter().sum();
            for d in 0..hd {
                let exp_v: f32 =
                    exps.iter().zip(&vs).map(|(&e, v)| (e / sum_e) * v[d]).sum();
                let got_v = got[(r * nq + h) * hd + d];
                max_err = max_err.max((got_v - f32_to_bf16_round(exp_v)).abs());
            }
        }
    }
    assert!(max_err < 0.02, "non-pow2 ring_slots=24 attention max_err={max_err}");
}

/// Verifies `selector_bf16` with `Q8_0` (`DType::I8`) codebooks against an
/// independent CPU reference for both `softcap_after = false/true`, out-of-range
/// `prev_tok` with `NaN` in `h_proj`, and input validation rejections.
#[test]
fn dflash2_selector_bf16_q8_0_codebooks_matches_cpu_ref() {
    let ctx = MetalContext::new().unwrap();
    let (rows, vocab, rank, top_k) = (4usize, 64, 64, 16);
    let row_bytes = (rank / 32) * 34;
    let mut rng = 0x517c_c1b7_2722_0a95u64;

    let mut cand_ids_v = Vec::with_capacity(rows * top_k);
    let mut cand_vals_v = Vec::with_capacity(rows * top_k);
    for r in 0..rows {
        for c in 0..top_k {
            cand_ids_v.push(((r * 13 + c * 3) % vocab) as u32);
            cand_vals_v.push(2.0 - 0.15 * c as f32 + 0.1 * lcg(&mut rng));
        }
    }
    let h_proj_v: Vec<f32> =
        (0..rows * rank).map(|_| f32_to_bf16_round(lcg(&mut rng) * 0.5)).collect();
    let pred_bf16_v: Vec<u16> = (0..vocab * rank)
        .map(|_| bf16::from_f32(lcg(&mut rng) * 0.6).to_bits())
        .collect();
    let succ_bf16_v: Vec<u16> = (0..vocab * rank)
        .map(|_| bf16::from_f32(lcg(&mut rng) * 0.6).to_bits())
        .collect();
    let pred_q8 = crate::dflash2::quantize_bf16_to_q8_0(
        bytemuck::cast_slice(&pred_bf16_v),
        vocab,
        rank,
    );
    let succ_q8 = crate::dflash2::quantize_bf16_to_q8_0(
        bytemuck::cast_slice(&succ_bf16_v),
        vocab,
        rank,
    );
    let dequant_q8 = |raw: &[u8]| -> Vec<f32> {
        let mut out = vec![0.0f32; vocab * rank];
        for r in 0..vocab {
            for b in 0..(rank / 32) {
                let off = r * row_bytes + b * 34;
                let d = half::f16::from_le_bytes([raw[off], raw[off + 1]]).to_f32();
                for j in 0..32 {
                    out[r * rank + b * 32 + j] = d * (raw[off + 2 + j] as i8 as f32);
                }
            }
        }
        out
    };
    let pred_ref = dequant_q8(&pred_q8);
    let succ_ref = dequant_q8(&succ_q8);

    let cand_ids = u32_tensor(&ctx, &cand_ids_v, &[rows, top_k]).unwrap();
    let cand_vals = Tensor::from_f32(&ctx, &cand_vals_v, &[rows, top_k]).unwrap();
    let h_proj = bf16_tensor(&ctx, &h_proj_v, &[rows, rank]);
    let pred_cb =
        Tensor::from_bytes(&ctx, &pred_q8, &[vocab, row_bytes], DType::I8).unwrap();
    let succ_cb =
        Tensor::from_bytes(&ctx, &succ_q8, &[vocab, row_bytes], DType::I8).unwrap();
    let anchor = 7u32;
    let block_ids = u32_tensor(&ctx, &[anchor, 0, 0, 0, 0], &[rows + 1]).unwrap();

    for &(softcap, softcap_after) in &[(0.0f32, false), (3.0f32, true)] {
        let out_toks = Tensor::zeros(&ctx, &[rows], DType::U32).unwrap();
        let out_probs = Tensor::zeros(&ctx, &[rows], DType::F32).unwrap();
        let dists = DraftDists::new(&ctx, rows).unwrap();
        let pass = ctx.begin().unwrap();
        selector_bf16(
            &ctx,
            &pass,
            &cand_ids,
            &cand_vals,
            Some((&h_proj, &pred_cb, &succ_cb)),
            &block_ids,
            &out_toks,
            &out_probs,
            &dists,
            rows,
            vocab,
            rank,
            top_k,
            0.0,
            0,
            1.0,
            0.0,
            1.0,
            softcap,
            softcap_after,
            0,
            0,
        )
        .unwrap();
        pass.commit_wait().unwrap();
        let got_toks = out_toks.to_u32().unwrap();
        let got_probs = out_probs.to_f32().unwrap();
        let mut prev = anchor as usize;
        for e in 0..rows {
            let mut scores = vec![0.0f32; top_k];
            let mut best_c = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for c in 0..top_k {
                let cid = cand_ids_v[e * top_k + c] as usize;
                let mut dot = 0.0f32;
                for i in 0..rank {
                    dot += (pred_ref[prev * rank + i] * h_proj_v[e * rank + i])
                        * succ_ref[cid * rank + i];
                }
                let raw = cand_vals_v[e * top_k + c] + dot;
                let s = if softcap > 0.0 && softcap_after {
                    (raw / softcap).tanh() * softcap
                } else {
                    raw
                };
                scores[c] = s;
                if s > best_s {
                    best_s = s;
                    best_c = c;
                }
            }
            let exp_tok = cand_ids_v[e * top_k + best_c];
            assert_eq!(got_toks[e], exp_tok, "q8 selector token mismatch row {e}");
            let sum_e: f32 = scores.iter().map(|&s| (s - best_s).exp()).sum();
            assert!(
                (got_probs[e] - 1.0 / sum_e).abs() < 1e-4,
                "q8 selector prob mismatch row {e}: got {} exp {}",
                got_probs[e],
                1.0 / sum_e
            );
            prev = exp_tok as usize;
        }
    }

    // Out-of-range anchor (`prev_ok == false`) must ignore NaN in `h_proj` without tainting scores.
    let mut nan_hp = h_proj_v.clone();
    nan_hp[0] = f32::NAN;
    let h_proj_nan = bf16_tensor(&ctx, &nan_hp, &[rows, rank]);
    let oob_block =
        u32_tensor(&ctx, &[vocab as u32 + 5, 0, 0, 0, 0], &[rows + 1]).unwrap();
    let out_oob = Tensor::zeros(&ctx, &[rows], DType::U32).unwrap();
    let probs_oob = Tensor::zeros(&ctx, &[rows], DType::F32).unwrap();
    let dists_oob = DraftDists::new(&ctx, rows).unwrap();
    let pass = ctx.begin().unwrap();
    selector_bf16(
        &ctx,
        &pass,
        &cand_ids,
        &cand_vals,
        Some((&h_proj_nan, &pred_cb, &succ_cb)),
        &oob_block,
        &out_oob,
        &probs_oob,
        &dists_oob,
        rows,
        vocab,
        rank,
        top_k,
        0.0,
        0,
        1.0,
        0.0,
        1.0,
        0.0,
        false,
        0,
        0,
    )
    .unwrap();
    pass.commit_wait().unwrap();
    let oob_probs = probs_oob.to_f32().unwrap();
    assert!(oob_probs[0].is_finite(), "prev_ok=false produced non-finite prob");

    // Validation rejections: mixed dtypes, rank not multiple of 32, and wrong row_bytes.
    let cb_bf16 = Tensor::zeros(&ctx, &[vocab, rank], DType::BF16).unwrap();
    let cb_bad_rb = Tensor::zeros(&ctx, &[vocab, row_bytes - 2], DType::I8).unwrap();
    let h_bad_rank = Tensor::zeros(&ctx, &[rows, 48], DType::BF16).unwrap();
    let cb_bad_rank = Tensor::zeros(&ctx, &[vocab, 51], DType::I8).unwrap();
    for (hp, pc, sc, r_check) in [
        (&h_proj, &pred_cb, &cb_bf16, rank),
        (&h_proj, &cb_bad_rb, &cb_bad_rb, rank),
        (&h_bad_rank, &cb_bad_rank, &cb_bad_rank, 48),
    ] {
        let pass = ctx.begin().unwrap();
        let res = selector_bf16(
            &ctx,
            &pass,
            &cand_ids,
            &cand_vals,
            Some((hp, pc, sc)),
            &block_ids,
            &out_oob,
            &probs_oob,
            &dists_oob,
            rows,
            vocab,
            r_check,
            top_k,
            0.0,
            0,
            1.0,
            0.0,
            1.0,
            0.0,
            false,
            0,
            0,
        );
        pass.commit_wait().unwrap();
        assert!(
            res.is_err(),
            "expected selector_bf16 to reject invalid Q8_0 codebooks"
        );
    }
}

/// Q4_K weights over a whole draft block: every row count, four weights of
/// different heights in one dispatch, partial workgroups, both output types in
/// every place, block scales of either sign up to 100.
#[test]
fn dflash2_draft_gemm_matches_cpu() {
    let ctx = MetalContext::new().unwrap();
    if !ctx.matrix8_bf16() || ctx.matrix_units() {
        return;
    }
    // `lcg` only reaches -1 to 0.
    let signed = |state: &mut u64| lcg(state) * 2.0 + 1.0;
    let mut rng = 7u64;
    let mut weight = |rows: usize, cols: usize| {
        let ty = GgmlType::Q4K;
        let mut raw: Vec<u8> = (0..rows * ty.row_bytes(cols).unwrap())
            .map(|_| ((lcg(&mut rng) + 1.0) * 256.0) as u8)
            .collect();
        for blk in raw.chunks_exact_mut(ty.block_bytes()) {
            for at in [0, 2] {
                let size = if signed(&mut rng) > 0.9 { 100.0 } else { 0.01 };
                let d = half::f16::from_f32(size * signed(&mut rng));
                blk[at..at + 2].copy_from_slice(&d.to_bits().to_le_bytes());
            }
        }
        let mut vals = vec![0f32; rows * cols];
        crate::gguf::dequantize(ty, &raw, &mut vals).unwrap();
        (QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap(), vals)
    };
    for cols in [256usize, 2304] {
        let weights = [72usize, 9, 64, 33].map(|rows| weight(rows, cols));
        for m in 1..=9usize {
            let mut seed = 100 + m as u64;
            let xv: Vec<f32> =
                (0..m * cols).map(|_| f32_to_bf16_round(signed(&mut seed))).collect();
            let x = bf16_tensor(&ctx, &xv, &[m, cols]);
            let outs: Vec<Tensor> = (weights.iter().enumerate())
                .map(|(s, (w, _))| {
                    let ty = if (s + m) % 2 == 0 { DType::BF16 } else { DType::F32 };
                    Tensor::zeros(&ctx, &[m, w.rows], ty).unwrap()
                })
                .collect();
            let sets: Vec<_> = weights.iter().map(|(w, _)| w).zip(&outs).collect();
            let half =
                Tensor::zeros(&ctx, &[m, weights[0].0.rows], DType::F16).unwrap();
            let pass = ctx.begin().unwrap();
            let done = draft_gemm_sets(&ctx, &pass, &x, &sets, m).unwrap();
            let other = [(&weights[0].0, &half)];
            assert!(
                !draft_gemm_sets(&ctx, &pass, &x, &other, m).unwrap(),
                "F16 output"
            );
            pass.commit_wait().unwrap();
            assert_eq!(done, (5..=8).contains(&m), "m={m}");
            if !done {
                continue;
            }
            for ((w, vals), y) in weights.iter().zip(&outs) {
                let got = if y.dtype() == DType::BF16 {
                    read_bf16(y)
                } else {
                    y.to_f32().unwrap()
                };
                for (i, g) in got.iter().enumerate() {
                    let (r, n) = (i / w.rows, i % w.rows);
                    let terms = vals[n * cols..(n + 1) * cols]
                        .iter()
                        .zip(&xv[r * cols..(r + 1) * cols]);
                    let want: f64 =
                        terms.clone().map(|(w, x)| f64::from(*w) * f64::from(*x)).sum();
                    // Half a BF16 ulp on every weight, one on the output.
                    let size: f64 =
                        terms.map(|(w, x)| f64::from(*w * *x).powi(2)).sum();
                    let tol = size.sqrt() * 0.004 * 4.0 + want.abs() * 0.004;
                    assert!(
                        (f64::from(*g) - want).abs() <= tol,
                        "k={cols} m={m} height {} row {r} out {n}: {g} against {want}",
                        w.rows
                    );
                }
            }
        }
    }
}

/// Verifies `draft_cmat_q8_0_repacked_sets` across `m = 1..=16`, 1..=4 sets,
/// non-multiple-of-16 heights, BF16/F32 outputs, and all Split-K regimes
/// (`sk4`, `sk8`, `sk16`) against an exact f64 CPU reference.
#[test]
fn dflash2_draft_cmat_q8_0_repacked_matches_cpu() {
    let ctx = MetalContext::new().unwrap();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = 0xD1A5_F201_u64;
    let make_repacked = |rows: usize, cols: usize, rng: &mut u64| {
        let vals: Vec<f32> =
            (0..rows * cols).map(|_| f32_to_bf16_round(lcg(rng) * 0.75)).collect();
        let bf_bits: Vec<u16> =
            vals.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        let q8 = crate::dflash2::quantize_bf16_to_q8_0(
            bytemuck::cast_slice(&bf_bits),
            rows,
            cols,
        );
        let mut deq = vec![0.0f32; rows * cols];
        crate::gguf::dequantize(GgmlType::Q8_0, &q8, &mut deq).unwrap();
        let rep = crate::dflash2::repack_q8_0_nax_tile_par(&q8, cols, rows).unwrap();
        let rep_ref =
            crate::kernels::glm53::repack_q8_0_nax_tile_cpu(&q8, cols, rows).unwrap();
        assert_eq!(rep, rep_ref, "parallel repacker must match reference bit-for-bit");
        let t = Tensor::from_bytes(&ctx, &rep, &[rep.len()], DType::I8).unwrap();
        (QWeight::new_repacked_q8_0(t, cols, rows).unwrap(), deq)
    };

    // Cover sk16 (total_rows <= 1024, n_blocks >= 16), sk8 (total_rows <= 2048,
    // n_blocks >= 64), and sk4 (wide total_rows > 2048), plus odd non-16 heights.
    let cases: &[(&[usize], usize)] = &[
        (&[33, 19, 64, 17], 512),  // sk16, 4 sets, odd heights
        (&[256, 256], 2048),       // sk16, 2 sets (materialize k/v)
        (&[1024, 512], 2048),      // sk8, 2 sets
        (&[2048, 256, 256], 2048), // sk4, 3 sets (q/k/v)
    ];
    for &(heights, cols) in cases {
        let weights: Vec<_> =
            heights.iter().map(|&r| make_repacked(r, cols, &mut rng)).collect();
        for &m in &[1usize, 2, 5, 7, 8, 12, 16] {
            let xv: Vec<f32> =
                (0..m * cols).map(|_| f32_to_bf16_round(lcg(&mut rng) * 0.5)).collect();
            let x = bf16_tensor(&ctx, &xv, &[m, cols]);
            let outs: Vec<Tensor> = weights
                .iter()
                .enumerate()
                .map(|(s, (w, _))| {
                    let ty = if (s + m) % 2 == 0 { DType::BF16 } else { DType::F32 };
                    Tensor::zeros(&ctx, &[m, w.rows], ty).unwrap()
                })
                .collect();
            let sets: Vec<(&QWeight, &Tensor)> =
                weights.iter().map(|(w, _)| w).zip(&outs).collect();
            let pass = ctx.begin().unwrap();
            let ran = draft_cmat_q8_0_repacked_sets(&ctx, &pass, &x, &sets, m).unwrap();
            pass.commit_wait().unwrap();
            assert!(
                ran,
                "expected draft_cmat_q8_0_repacked_sets to run for m={m} cols={cols}"
            );

            for ((w, deq), y) in weights.iter().zip(&outs) {
                let got = if y.dtype() == DType::BF16 {
                    read_bf16(y)
                } else {
                    y.to_f32().unwrap()
                };
                for r in 0..m {
                    for n in 0..w.rows {
                        let mut want = 0.0f64;
                        let mut l2 = 0.0f64;
                        for k in 0..cols {
                            let p = f64::from(deq[n * cols + k])
                                * f64::from(xv[r * cols + k]);
                            want += p;
                            l2 += p * p;
                        }
                        let g = f64::from(got[r * w.rows + n]);
                        let tol = if y.dtype() == DType::BF16 {
                            want.abs() * 0.01 + l2.sqrt() * 0.004 + 1e-3
                        } else {
                            want.abs() * 1e-3 + l2.sqrt() * 1e-3 + 1e-3
                        };
                        assert!(
                            (g - want).abs() <= tol,
                            "heights={heights:?} cols={cols} m={m} r={r} n={n} dtype={:?}: got {g} want {want} tol {tol}",
                            y.dtype()
                        );
                    }
                }
            }
        }
    }
}

/// Verifies fused 5-layer `kv_scatter_ring_multi_bf16` (including dynamic
/// `Arg::Gpu` valid rows and wrap across non-power-of-two `ring_slots = 24`)
/// against the exact CPU RMSNorm + NeoX RoPE reference.
#[test]
fn dflash2_kv_scatter_ring_multi_matches_cpu_ref() {
    let ctx = MetalContext::new().unwrap();
    let (n_layers, nkv, hd, ring_slots) = (5usize, 2, 128, 24);
    let (pos0, max_rows, valid_rows) = (20usize, 8, 6);
    let eps = 1e-6f32;
    let theta = 10_000_000.0f32;
    let rope_delta = -2i64;
    let mut rng = 0x5CA7_7E12_u64;

    let layer_elems = max_rows * nkv * hd;
    let k_raw: Vec<f32> =
        (0..n_layers * layer_elems).map(|_| f32_to_bf16_round(lcg(&mut rng))).collect();
    let v_raw: Vec<f32> =
        (0..n_layers * layer_elems).map(|_| f32_to_bf16_round(lcg(&mut rng))).collect();
    let kn_raw: Vec<Vec<f32>> = (0..n_layers)
        .map(|_| {
            (0..hd).map(|_| f32_to_bf16_round(1.0 + 0.1 * lcg(&mut rng))).collect()
        })
        .collect();

    let k_in = bf16_tensor(&ctx, &k_raw, &[n_layers * layer_elems]);
    let v_in = bf16_tensor(&ctx, &v_raw, &[n_layers * layer_elems]);
    let k_norms: Vec<Tensor> =
        kn_raw.iter().map(|w| bf16_tensor(&ctx, w, &[hd])).collect();
    let k_rings: Vec<Tensor> = (0..n_layers)
        .map(|_| Tensor::zeros(&ctx, &[ring_slots, nkv, hd], DType::BF16).unwrap())
        .collect();
    let v_rings: Vec<Tensor> = (0..n_layers)
        .map(|_| Tensor::zeros(&ctx, &[ring_slots, nkv, hd], DType::BF16).unwrap())
        .collect();
    let valid_t = u32_tensor(&ctx, &[valid_rows as u32], &[1]).unwrap();
    let refs: Vec<(&Tensor, &Tensor, &Tensor)> =
        (0..n_layers).map(|l| (&k_norms[l], &k_rings[l], &v_rings[l])).collect();

    let pass = ctx.begin().unwrap();
    kv_scatter_ring_multi_bf16(
        &ctx,
        &pass,
        &k_in,
        &v_in,
        &refs,
        max_rows,
        Arg::Gpu(&valid_t),
        pos0,
        rope_delta,
        nkv,
        ring_slots,
        eps,
        theta,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    for l in 0..n_layers {
        let got_k = read_bf16(&k_rings[l]);
        let got_v = read_bf16(&v_rings[l]);
        for r in 0..max_rows {
            let slot = (pos0 + r) % ring_slots;
            for kv in 0..nkv {
                let dst = (slot * nkv + kv) * hd;
                if r < valid_rows {
                    let src = l * layer_elems + (r * nkv + kv) * hd;
                    let kn = rmsnorm_head_cpu(&k_raw[src..src + hd], &kn_raw[l], eps);
                    let kr = rope_neox_cpu(
                        &kn,
                        (pos0 + r) as i32 + rope_delta as i32,
                        theta,
                    );
                    for d in 0..hd {
                        assert!(
                            (got_k[dst + d] - kr[d]).abs() <= 2e-2,
                            "layer={l} r={r} kv={kv} d={d}: got {} exp {}",
                            got_k[dst + d],
                            kr[d]
                        );
                        assert_eq!(got_v[dst + d], v_raw[src + d]);
                    }
                } else {
                    for d in 0..hd {
                        assert_eq!(got_k[dst + d], 0.0, "uncommitted row wrote k_ring");
                        assert_eq!(got_v[dst + d], 0.0, "uncommitted row wrote v_ring");
                    }
                }
            }
        }
    }
}

/// Verifies `attn_bf16` with full 16-chunk split-K (exercising the parallel
/// subgroup `dflash2_attn_combine_bf16` and stride-132 `F32x4` partials) plus
/// vectorized `topk16_f32` over full 2048-element chunks and `selector_bf16`
/// at `rank = 256` against exact CPU references.
#[test]
fn dflash2_attn_16chunk_and_vec4_topk_selector_match_cpu_ref() {
    let ctx = MetalContext::new().unwrap();
    // 1. 16-chunk attention over 64 ring keys + 6 block keys
    let (nq, nkv, hd, window, ring_slots, base_pos, blk_rows) =
        (16usize, 2, 128, 64, 80, 64, 6);
    let mut rng = 0x16C4_0A11_u64;
    let k_ring_v: Vec<f32> = (0..ring_slots * nkv * hd)
        .map(|_| f32_to_bf16_round(lcg(&mut rng) * 0.5))
        .collect();
    let v_ring_v: Vec<f32> = (0..ring_slots * nkv * hd)
        .map(|_| f32_to_bf16_round(lcg(&mut rng) * 0.5))
        .collect();
    let q_v: Vec<f32> = (0..blk_rows * nq * hd)
        .map(|_| f32_to_bf16_round(lcg(&mut rng) * 0.5))
        .collect();
    let k_blk_v: Vec<f32> = (0..blk_rows * nkv * hd)
        .map(|_| f32_to_bf16_round(lcg(&mut rng) * 0.5))
        .collect();
    let v_blk_v: Vec<f32> = (0..blk_rows * nkv * hd)
        .map(|_| f32_to_bf16_round(lcg(&mut rng) * 0.5))
        .collect();

    let k_ring = bf16_tensor(&ctx, &k_ring_v, &[ring_slots, nkv, hd]);
    let v_ring = bf16_tensor(&ctx, &v_ring_v, &[ring_slots, nkv, hd]);
    let q = bf16_tensor(&ctx, &q_v, &[blk_rows, nq, hd]);
    let k_blk = bf16_tensor(&ctx, &k_blk_v, &[blk_rows, nkv, hd]);
    let v_blk = bf16_tensor(&ctx, &v_blk_v, &[blk_rows, nkv, hd]);
    let partial = Tensor::zeros(
        &ctx,
        &[blk_rows, nq, ATTN_SPLIT_CHUNKS, ATTN_PARTIAL_STRIDE],
        DType::F32,
    )
    .unwrap();
    let out16 = Tensor::zeros(&ctx, &[blk_rows, nq, hd], DType::BF16).unwrap();
    let out1 = Tensor::zeros(&ctx, &[blk_rows, nq, hd], DType::BF16).unwrap();

    let pass = ctx.begin().unwrap();
    attn_bf16(
        &ctx,
        &pass,
        &q,
        &k_ring,
        &v_ring,
        &k_blk,
        &v_blk,
        &partial,
        &out16,
        blk_rows,
        Pos::host(base_pos),
        nq,
        nkv,
        ring_slots,
        window,
        ATTN_SPLIT_CHUNKS,
        true,
    )
    .unwrap();
    attn_bf16(
        &ctx,
        &pass,
        &q,
        &k_ring,
        &v_ring,
        &k_blk,
        &v_blk,
        &partial,
        &out1,
        blk_rows,
        Pos::host(base_pos),
        nq,
        nkv,
        ring_slots,
        window,
        1,
        true,
    )
    .unwrap();
    pass.commit_wait().unwrap();
    let g16 = read_bf16(&out16);
    let g1 = read_bf16(&out1);
    let diff = g16.iter().zip(&g1).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(diff < 2e-2, "16-chunk vs 1-chunk attention max diff={diff}");

    // 2. Vectorized rank=256 selector + multi-chunk vec4 topk16 with ties
    let (rows, vocab, top_k, rank) = (7usize, 6200, 16, 256);
    let mut logits_v: Vec<f32> =
        (0..rows * vocab).map(|_| lcg(&mut rng) * 4.0).collect();
    logits_v[2047] = 12.0;
    logits_v[2048] = 12.0;
    logits_v[4095] = 12.0;
    let logits = Tensor::from_f32(&ctx, &logits_v, &[rows, vocab]).unwrap();
    let part_wgs = topk_part_wgs(vocab);
    let part_vals = Tensor::zeros(&ctx, &[rows, part_wgs * top_k], DType::F32).unwrap();
    let part_ids = Tensor::zeros(&ctx, &[rows, part_wgs * top_k], DType::U32).unwrap();
    let cand_vals = Tensor::zeros(&ctx, &[rows, top_k], DType::F32).unwrap();
    let cand_ids = Tensor::zeros(&ctx, &[rows, top_k], DType::U32).unwrap();
    let hp_v: Vec<f32> =
        (0..rows * rank).map(|_| f32_to_bf16_round(lcg(&mut rng) * 0.4)).collect();
    let pcb_v: Vec<f32> =
        (0..vocab * rank).map(|_| f32_to_bf16_round(lcg(&mut rng) * 0.4)).collect();
    let scb_v: Vec<f32> =
        (0..vocab * rank).map(|_| f32_to_bf16_round(lcg(&mut rng) * 0.4)).collect();
    let hp = bf16_tensor(&ctx, &hp_v, &[rows, rank]);
    let pcb = bf16_tensor(&ctx, &pcb_v, &[vocab, rank]);
    let scb = bf16_tensor(&ctx, &scb_v, &[vocab, rank]);
    let block_ids = u32_tensor(&ctx, &[42, 0, 0, 0, 0, 0, 0, 0], &[rows + 1]).unwrap();
    let out_toks = Tensor::zeros(&ctx, &[rows], DType::U32).unwrap();
    let out_probs = Tensor::zeros(&ctx, &[rows], DType::F32).unwrap();
    let dists = DraftDists::new(&ctx, rows).unwrap();

    let pass = ctx.begin().unwrap();
    topk16_f32(
        &ctx,
        &pass,
        &logits,
        &part_vals,
        &part_ids,
        &cand_vals,
        &cand_ids,
        rows,
        vocab,
        top_k,
        TopkLayout::Full,
    )
    .unwrap();
    selector_bf16(
        &ctx,
        &pass,
        &cand_ids,
        &cand_vals,
        Some((&hp, &pcb, &scb)),
        &block_ids,
        &out_toks,
        &out_probs,
        &dists,
        rows,
        vocab,
        rank,
        top_k,
        0.0,
        0,
        1.0,
        0.0,
        1.0,
        0.0,
        false,
        0,
        0,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    let got_ids = cand_ids.to_u32().unwrap();
    let got_vals = cand_vals.to_f32().unwrap();
    for r in 0..rows {
        let mut pairs: Vec<(f32, u32)> =
            (0..vocab).map(|i| (logits_v[r * vocab + i], i as u32)).collect();
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for k in 0..top_k {
            assert_eq!(got_ids[r * top_k + k], pairs[k].1, "vec4 topk row {r} k={k}");
            assert_eq!(
                got_vals[r * top_k + k],
                pairs[k].0,
                "vec4 topk val row {r} k={k}"
            );
        }
    }
    let got_toks = out_toks.to_u32().unwrap();
    let got_probs = out_probs.to_f32().unwrap();
    let mut prev = 42usize;
    for e in 0..rows {
        let mut best_c = 0usize;
        let mut best_s = f32::NEG_INFINITY;
        let mut scores = vec![0.0f32; top_k];
        for c in 0..top_k {
            let cid = got_ids[e * top_k + c] as usize;
            let dot: f32 = (0..rank)
                .map(|i| {
                    pcb_v[prev * rank + i] * hp_v[e * rank + i] * scb_v[cid * rank + i]
                })
                .sum();
            let s = got_vals[e * top_k + c] + dot;
            scores[c] = s;
            if s > best_s {
                best_s = s;
                best_c = c;
            }
        }
        let sum_e: f32 = scores.iter().map(|&s| (s - best_s).exp()).sum();
        assert_eq!(got_toks[e], got_ids[e * top_k + best_c], "rank256 tok slot {e}");
        assert!(
            (got_probs[e] - 1.0 / sum_e).abs() < 1e-4,
            "rank256 prob slot {e}: got {} exp {}",
            got_probs[e],
            1.0 / sum_e
        );
        prev = got_toks[e] as usize;
    }
}
