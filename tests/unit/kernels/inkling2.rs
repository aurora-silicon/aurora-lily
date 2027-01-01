use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::cpu_ref::assert_close;
use crate::gguf::{GgmlType, dequantize};
use crate::inkling2::reference as cref;
use crate::kernels::attention::KV_Q8_GROUP;
#[cfg(target_os = "linux")]
use crate::kernels::gated_attention::glimmer::attention as glimmer_attention;
use crate::kernels::gated_attention::{
    ATTN_M8_SHARED_BYTES, ATTN_M8_THREADS, PARTIAL_WIDTH, attention_m8_split_eligible,
    attention_split_inner, combine_sessions, split_grid,
};
use crate::metal::MetalContext;
use crate::tensor::{DType, Tensor};

fn ctx() -> MetalContext {
    MetalContext::new().expect("Vulkan/Metal GPU context")
}

fn f32s(rng: &mut StdRng, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..n).map(|_| rng.gen_range(lo..hi)).collect()
}

fn run(ctx: &MetalContext, f: impl FnOnce(&ComputePass<'_>)) {
    let pass = ctx.begin().unwrap();
    f(&pass);
    pass.commit_wait().unwrap();
}

#[test]
fn rms_norm_and_l2_clip_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(101);
    let (rows, h) = (5, 256);
    let x = f32s(&mut rng, rows * h, -2.0, 2.0);
    let w = f32s(&mut rng, h, 0.5, 1.5);
    let tx = Tensor::from_f32(&ctx, &x, &[rows, h]).unwrap();
    let tw = Tensor::from_f32(&ctx, &w, &[h]).unwrap();
    let ty = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();
    run(&ctx, |p| rms_norm(&ctx, p, &tx, Some(&tw), &ty, rows, h, 1e-6).unwrap());
    let expected: Vec<f32> = (0..rows)
        .flat_map(|r| cref::rms_norm(&x[r * h..(r + 1) * h], &w, 1e-6))
        .collect();
    assert_close(&ty.to_f32().unwrap(), &expected, 1e-5, 1e-5);

    // L2 clip with per-channel scale and log-scale tau.
    let (nh, dim) = (4, 128);
    let q = f32s(&mut rng, rows * nh * dim, -3.0, 3.0);
    let sc = f32s(&mut rng, nh * dim, 0.5, 1.5);
    let tq = Tensor::from_f32(&ctx, &q, &[rows, nh, dim]).unwrap();
    let tsc = Tensor::from_f32(&ctx, &sc, &[nh, dim]).unwrap();
    let tq_out = Tensor::zeros(&ctx, &[rows, nh, dim], DType::F32).unwrap();
    let (pos0, floor, alpha, thresh) = (10_000, 8192, 0.1, 22.627_417);
    run(&ctx, |p| {
        l2_clip(
            &ctx,
            p,
            &tq,
            Some(&tsc),
            &tq_out,
            rows,
            nh,
            dim,
            thresh,
            pos0,
            floor,
            alpha,
        )
        .unwrap()
    });
    let mut exp_q = Vec::with_capacity(q.len());
    for r in 0..rows {
        let tau = cref::log_scale_tau(pos0 + r, floor, alpha);
        for head in 0..nh {
            let s = (r * nh + head) * dim;
            let clipped = cref::l2_clip(
                &q[s..s + dim],
                Some(&sc[head * dim..(head + 1) * dim]),
                thresh,
            );
            exp_q.extend(clipped.into_iter().map(|v| v * tau));
        }
    }
    assert_close(&tq_out.to_f32().unwrap(), &exp_q, 1e-4, 1e-4);
}

#[test]
fn attn_res_mix_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(102);
    let (rows, h, n_states, n_q) = (4, 256, 3, 4);
    let states_cpu: Vec<Vec<f32>> =
        (0..n_states).map(|_| f32s(&mut rng, rows * h, -1.5, 1.5)).collect();
    let states_gpu: Vec<Tensor> = states_cpu
        .iter()
        .map(|v| Tensor::from_f32(&ctx, v, &[rows, h]).unwrap())
        .collect();
    let queries_cpu = f32s(&mut rng, n_q * h, -0.5, 0.5);
    let queries_gpu = Tensor::from_f32(&ctx, &queries_cpu, &[n_q, h]).unwrap();
    let out_gpu = Tensor::zeros(&ctx, &[n_q, rows, h], DType::F32).unwrap();
    let ptrs = Tensor::zeros(&ctx, &[32], DType::U32).unwrap();
    let mut raw = [0u64; 16];
    for (i, t) in states_gpu.iter().enumerate() {
        raw[i] = t.buffer().address() + t.binding().1 as u64;
    }
    ptrs.write_bytes(bytemuck::cast_slice(&raw)).unwrap();

    run(&ctx, |p| {
        attn_res_mix(
            &ctx,
            p,
            &ptrs,
            &queries_gpu,
            &out_gpu,
            rows,
            h,
            n_states,
            n_q,
            1e-6,
        )
        .unwrap()
    });

    let got = out_gpu.to_f32().unwrap();
    let q_slices: Vec<&[f32]> =
        (0..n_q).map(|q| &queries_cpu[q * h..(q + 1) * h]).collect();
    let mut exp = vec![0.0f32; n_q * rows * h];
    for r in 0..rows {
        let s_slices: Vec<&[f32]> =
            states_cpu.iter().map(|s| &s[r * h..(r + 1) * h]).collect();
        let mixed = cref::attn_res_mix(&s_slices, &q_slices, 1e-6);
        for q in 0..n_q {
            exp[(q * rows + r) * h..(q * rows + r + 1) * h].copy_from_slice(&mixed[q]);
        }
    }
    assert_close(&got, &exp, 1e-4, 1e-4);
}

#[test]
fn short_conv_static_and_dynamic_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(103);
    let (rows, n_heads, hd, n_conv) = (7, 4, 32, 4);
    let c = n_heads * hd;
    let x = f32s(&mut rng, rows * c, -1.0, 1.0);
    let w = f32s(&mut rng, c * n_conv, -0.5, 0.5);
    let dyn_w = f32s(&mut rng, rows * n_heads * n_conv, -0.5, 0.5);
    let mut hist_cpu = f32s(&mut rng, c * (n_conv - 1), -0.5, 0.5);

    let tx = Tensor::from_f32(&ctx, &x, &[rows, c]).unwrap();
    let tw = Tensor::from_f32(&ctx, &w, &[c, n_conv]).unwrap();
    let td = Tensor::from_f32(&ctx, &dyn_w, &[rows, n_heads, n_conv]).unwrap();
    let th = Tensor::from_f32(&ctx, &hist_cpu, &[n_conv - 1, c]).unwrap();
    let ty = Tensor::zeros(&ctx, &[rows, c], DType::F32).unwrap();

    run(&ctx, |p| {
        short_conv(&ctx, p, &tx, &tw, Some(&td), &th, &ty, rows, c, n_conv, n_heads)
            .unwrap()
    });
    let exp =
        cref::short_conv(&x, &w, Some(&dyn_w), &mut hist_cpu, rows, c, n_conv, n_heads);
    assert_close(&ty.to_f32().unwrap(), &exp, 1e-5, 1e-5);
    assert_close(&th.to_f32().unwrap(), &hist_cpu, 1e-6, 1e-6);
}

#[test]
fn rel_sink_attention_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(104);
    let (nh, nkv, hd, ext, window, slots) = (6, 2, 128, 32, 16, 32);
    let (n_prefill, n_step) = (12, 3);
    let total = n_prefill + n_step;
    let k_all = f32s(&mut rng, total * nkv * hd, -1.0, 1.0);
    let v_all = f32s(&mut rng, total * nkv * hd, -1.0, 1.0);
    let q_step = f32s(&mut rng, n_step * nh * hd, -1.0, 1.0);
    let rel_tab = f32s(&mut rng, n_step * nh * ext, -0.5, 0.5);
    let sinks = f32s(&mut rng, n_step * nh, -0.5, 0.5);

    let tk_cache = Tensor::zeros(&ctx, &[slots, nkv * hd], DType::F16).unwrap();
    let tv_cache = Tensor::zeros(&ctx, &[slots, nkv * hd], DType::F16).unwrap();
    let tk_in = Tensor::from_f32(&ctx, &k_all, &[total, nkv * hd]).unwrap();
    let tv_in = Tensor::from_f32(&ctx, &v_all, &[total, nkv * hd]).unwrap();
    let tq = Tensor::from_f32(&ctx, &q_step, &[n_step, nh * hd]).unwrap();
    let trel = Tensor::from_f32(&ctx, &rel_tab, &[n_step, nh * ext]).unwrap();
    let tsink = Tensor::from_f32(&ctx, &sinks, &[n_step, nh]).unwrap();
    let tout = Tensor::zeros(&ctx, &[n_step, nh * hd], DType::F32).unwrap();

    run(&ctx, |p| {
        kv_store(
            &ctx,
            p,
            &tk_in,
            &tv_in,
            &tk_cache,
            &tv_cache,
            total,
            nkv * hd,
            0,
            slots,
            true,
        )
        .unwrap();
        p.memory_barrier().unwrap();
        attention(
            &ctx, p, &tq, &tk_cache, &tv_cache, &trel, &tsink, &tout, n_step, nh, nkv,
            n_prefill, slots, true, window, ext,
        )
        .unwrap();
    });

    // Round K/V through f16 as the cache does.
    let k16: Vec<f32> =
        k_all.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
    let v16: Vec<f32> =
        v_all.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
    let mut exp = vec![0.0f32; n_step * nh * hd];
    let pos_k: Vec<usize> = (0..total).collect();
    for r in 0..n_step {
        let pos_q = n_prefill + r;
        for h in 0..nh {
            let kh = h / (nh / nkv);
            let k_head: Vec<f32> = (0..total)
                .flat_map(|t| {
                    k16[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd].iter().copied()
                })
                .collect();
            let v_head: Vec<f32> = (0..total)
                .flat_map(|t| {
                    v16[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd].iter().copied()
                })
                .collect();
            let qv = &q_step[(r * nh + h) * hd..(r * nh + h + 1) * hd];
            let rt = &rel_tab[(r * nh + h) * ext..(r * nh + h + 1) * ext];
            let o = cref::rel_sink_attention(
                qv,
                &k_head,
                &v_head,
                rt,
                sinks[r * nh + h],
                pos_q,
                &pos_k,
                Some(window),
            );
            exp[(r * nh + h) * hd..(r * nh + h + 1) * hd].copy_from_slice(&o);
        }
    }
    assert_close(&tout.to_f32().unwrap(), &exp, 1e-3, 1e-3);
}

#[test]
fn router_situ_and_moe_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(105);
    let (rows, n_exp, top_k, ff, h) = (3, 16, 4, 64, 64);
    let logits = f32s(&mut rng, rows * n_exp, -2.0, 2.0);
    let bias = f32s(&mut rng, n_exp, -0.3, 0.3);
    let tl = Tensor::from_f32(&ctx, &logits, &[rows, n_exp]).unwrap();
    let tb = Tensor::from_f32(&ctx, &bias, &[n_exp]).unwrap();
    let tids = Tensor::zeros(&ctx, &[rows * top_k], DType::U32).unwrap();
    let tw = Tensor::zeros(&ctx, &[rows * top_k], DType::F32).unwrap();
    run(&ctx, |p| {
        router(&ctx, p, &tl, Some(&tb), &tids, &tw, rows, n_exp, top_k, 8.0).unwrap()
    });

    let got_ids = tids.to_u32().unwrap();
    let got_w = tw.to_f32().unwrap();
    for r in 0..rows {
        let (e_ids, e_w) = cref::moe_route(
            &logits[r * n_exp..(r + 1) * n_exp],
            Some(&bias),
            top_k,
            8.0,
        );
        assert_eq!(&got_ids[r * top_k..(r + 1) * top_k], &e_ids[..]);
        assert_close(&got_w[r * top_k..(r + 1) * top_k], &e_w, 1e-5, 1e-5);
    }

    // SITU + per-expert scale.
    let gu = f32s(&mut rng, rows * top_k * 2 * ff, -2.0, 2.0);
    let esc = f32s(&mut rng, n_exp, 0.5, 1.5);
    let tgu = Tensor::from_f32(&ctx, &gu, &[rows * top_k, 2 * ff]).unwrap();
    let tesc = Tensor::from_f32(&ctx, &esc, &[n_exp]).unwrap();
    let tsitu = Tensor::zeros(&ctx, &[rows * top_k, ff], DType::F32).unwrap();
    run(&ctx, |p| {
        situ(&ctx, p, &tgu, &tids, Some(&tesc), &tsitu, rows * top_k, ff, 4.0, 25.0)
            .unwrap()
    });
    let mut exp_s = vec![0.0f32; rows * top_k * ff];
    for rk in 0..rows * top_k {
        let sc = esc[got_ids[rk] as usize];
        for i in 0..ff {
            exp_s[rk * ff + i] = cref::situ(
                gu[rk * 2 * ff + i] * sc,
                gu[rk * 2 * ff + ff + i] * sc,
                4.0,
                25.0,
            );
        }
    }
    assert_close(&tsitu.to_f32().unwrap(), &exp_s, 1e-4, 1e-4);

    // MoE projection over NVFP4 weights.
    let ty = GgmlType::Nvfp4;
    let total_vals = n_exp * h * ff;
    let mut raw: Vec<u8> = (0..total_vals / ty.block_values() * ty.block_bytes())
        .map(|_| rng.r#gen())
        .collect();
    for blk in raw.chunks_exact_mut(ty.block_bytes()) {
        for b in &mut blk[..4] {
            *b = rng.gen_range(16..64);
        }
    }
    let qw = QWeight::from_bytes(&ctx, &raw, ty, ff, n_exp * h).unwrap();
    let tdown = Tensor::zeros(&ctx, &[rows * top_k, h], DType::F32).unwrap();
    run(&ctx, |p| {
        moe_proj(&ctx, p, &tsitu, &qw, &tids, &tdown, rows * top_k, h, 0).unwrap()
    });

    let mut w_f32 = vec![0.0f32; total_vals];
    dequantize(ty, &raw, &mut w_f32).unwrap();
    let mut exp_down = vec![0.0f32; rows * top_k * h];
    for rk in 0..rows * top_k {
        let e = got_ids[rk] as usize;
        for o in 0..h {
            let wr = &w_f32[(e * h + o) * ff..(e * h + o + 1) * ff];
            let xr = &exp_s[rk * ff..(rk + 1) * ff];
            exp_down[rk * h + o] = wr.iter().zip(xr).map(|(&a, &b)| a * b).sum();
        }
    }
    assert_close(&tdown.to_f32().unwrap(), &exp_down, 1e-3, 1e-3);
}

#[test]
fn fused_moe_and_grouped_m4_match_unfused() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(106);
    let (rows, n_exp, top_k, ff, h) = (7, 8, 4, 64, 64);
    let rows_k = rows * top_k;
    let x = f32s(&mut rng, rows * h, -1.0, 1.0);
    let gu_w = f32s(&mut rng, n_exp * 2 * ff * h, -0.5, 0.5);
    let down_w = f32s(&mut rng, n_exp * h * ff, -0.5, 0.5);
    let gu_sc = f32s(&mut rng, n_exp, 0.6, 1.4);
    let down_sc = f32s(&mut rng, n_exp, 0.6, 1.4);
    let mut ids = Vec::with_capacity(rows_k);
    let mut weights = Vec::with_capacity(rows_k);
    for _ in 0..rows {
        let mut chosen = Vec::new();
        while chosen.len() < top_k {
            let e = rng.gen_range(0..n_exp) as u32;
            if !chosen.contains(&e) {
                chosen.push(e);
            }
        }
        ids.extend_from_slice(&chosen);
        for _ in 0..top_k {
            weights.push(rng.gen_range(0.1f32..2.0));
        }
    }

    let tx = Tensor::from_f32(&ctx, &x, &[rows, h]).unwrap();
    let q_gu = QWeight::from_bytes(
        &ctx,
        bytemuck::cast_slice(&gu_w),
        GgmlType::F32,
        h,
        n_exp * 2 * ff,
    )
    .unwrap();
    let q_down = QWeight::from_bytes(
        &ctx,
        bytemuck::cast_slice(&down_w),
        GgmlType::F32,
        ff,
        n_exp * h,
    )
    .unwrap();
    let tids =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[rows_k], DType::U32)
            .unwrap();
    let tw = Tensor::from_f32(&ctx, &weights, &[rows_k]).unwrap();
    let tgu_sc = Tensor::from_f32(&ctx, &gu_sc, &[n_exp]).unwrap();
    let tdown_sc = Tensor::from_f32(&ctx, &down_sc, &[n_exp]).unwrap();

    // Unfused reference on GPU.
    let ref_gu = Tensor::zeros(&ctx, &[rows_k, 2 * ff], DType::F32).unwrap();
    let ref_situ = Tensor::zeros(&ctx, &[rows_k, ff], DType::F32).unwrap();
    let ref_down = Tensor::zeros(&ctx, &[rows_k, h], DType::F32).unwrap();
    let ref_out = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();
    run(&ctx, |p| {
        moe_proj(&ctx, p, &tx, &q_gu, &tids, &ref_gu, rows_k, 2 * ff, top_k).unwrap();
        p.memory_barrier().unwrap();
        situ(&ctx, p, &ref_gu, &tids, Some(&tgu_sc), &ref_situ, rows_k, ff, 4.0, 25.0)
            .unwrap();
        p.memory_barrier().unwrap();
        moe_proj(&ctx, p, &ref_situ, &q_down, &tids, &ref_down, rows_k, h, 0).unwrap();
        p.memory_barrier().unwrap();
        moe_sum(
            &ctx,
            p,
            &ref_down,
            &tids,
            &tw,
            Some(&tdown_sc),
            &ref_out,
            rows,
            top_k,
            h,
        )
        .unwrap();
    });
    let expected = ref_out.to_f32().unwrap();

    // 1. Fused decode kernels (`moe_gate_up_situ` + `moe_down_sum`).
    let f_situ = Tensor::zeros(&ctx, &[rows_k, ff], DType::F32).unwrap();
    let f_out = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();
    run(&ctx, |p| {
        moe_gate_up_situ(
            &ctx,
            p,
            &tx,
            &q_gu,
            &tids,
            Some(&tgu_sc),
            &f_situ,
            rows_k,
            ff,
            top_k,
            4.0,
            25.0,
        )
        .unwrap();
        p.memory_barrier().unwrap();
        moe_down_sum(
            &ctx,
            p,
            &f_situ,
            &q_down,
            &tids,
            &tw,
            Some(&tdown_sc),
            &f_out,
            rows,
            top_k,
            h,
        )
        .unwrap();
    });
    assert_close(&f_out.to_f32().unwrap(), &expected, 1e-4, 1e-4);

    // 2. Grouped m4 kernels (`moe_bucket` + `moe_gu_m4` + `moe_down_m4` + `moe_sum`).
    let sorted_rk = Tensor::zeros(&ctx, &[rows_k], DType::U32).unwrap();
    let tiles = Tensor::zeros(&ctx, &[rows_k * 4], DType::U32).unwrap();
    let n_tiles = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();
    let g_situ = Tensor::zeros(&ctx, &[rows_k, ff], DType::F32).unwrap();
    let g_down = Tensor::zeros(&ctx, &[rows_k, h], DType::F32).unwrap();
    let g_out = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();
    let max_tiles = rows_k.min((rows_k + 3 * n_exp) / 4);
    run(&ctx, |p| {
        moe_bucket(&ctx, p, &tids, &sorted_rk, &tiles, &n_tiles, rows_k, n_exp)
            .unwrap();
        p.memory_barrier().unwrap();
        moe_gu_m4(
            &ctx,
            p,
            &tx,
            &q_gu,
            &sorted_rk,
            &tiles,
            &n_tiles,
            Some(&tgu_sc),
            &g_situ,
            max_tiles,
            ff,
            top_k,
            4.0,
            25.0,
        )
        .unwrap();
        p.memory_barrier().unwrap();
        moe_down_m4(
            &ctx, p, &g_situ, &q_down, &sorted_rk, &tiles, &n_tiles, &g_down,
            max_tiles, h,
        )
        .unwrap();
        p.memory_barrier().unwrap();
        moe_sum(&ctx, p, &g_down, &tids, &tw, Some(&tdown_sc), &g_out, rows, top_k, h)
            .unwrap();
    });
    assert_close(&g_out.to_f32().unwrap(), &expected, 1e-4, 1e-4);
}

/// Glimmer resumes after a 512-token chunk with local split attention. Compare
/// the live split records as well as the gated result. A denominator mismatch
/// can round away during the combine and reappear with different values.
#[cfg(target_os = "linux")]
#[test]
fn glimmer_split_tail_matches_cpu_and_single_rows() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(20261227);
    let (rows, pos, window) = (7usize, 512usize, 2048usize);
    let (heads, kv_heads, dim) = (32, 2, 128);
    let width = heads * dim;
    let slots = window + rows - 1;
    let mut cache = || {
        let bits: Vec<_> = f32s(&mut rng, slots * kv_heads * dim, -1.0, 1.0)
            .into_iter()
            .map(|v| half::f16::from_f32(v).to_bits())
            .collect();
        Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&bits),
            &[slots, kv_heads * dim],
            DType::F16,
        )
        .unwrap()
    };
    let k = cache();
    let v = cache();
    let q = f32s(&mut rng, rows * width, -2.0, 2.0);
    let gate = f32s(&mut rng, rows * width, -2.0, 2.0);
    let tq = Tensor::from_f32(&ctx, &q, &[rows, width]).unwrap();
    let tg = Tensor::from_f32(&ctx, &gate, &[rows, width]).unwrap();
    let partial = Tensor::zeros(
        &ctx,
        &[rows, heads, ATTN_SPLIT_MAX_CHUNKS, PARTIAL_WIDTH],
        DType::F32,
    )
    .unwrap();
    let out = Tensor::zeros(&ctx, &[rows, width], DType::F32).unwrap();
    let (chunks, keys) = split_grid(pos + rows, 8 * rows);
    let span = heads * chunks * PARTIAL_WIDTH;
    let dispatch = |start: usize, n: usize| {
        assert_eq!(split_grid(pos + start + n, 8 * n), (chunks, keys));
        let input = |t: &Tensor| t.view(start * width, &[n, width]).unwrap();
        run(&ctx, |p| {
            glimmer_attention(
                &ctx,
                p,
                &input(&tq),
                &k,
                &v,
                &input(&tg),
                &out,
                &partial,
                &tq,
                n,
                pos + start,
                window,
                false,
            )
            .unwrap();
        });
        let read = |t: &Tensor, size| t.view(0, &[n * size]).unwrap().to_f32().unwrap();
        (read(&partial, span), read(&out, width))
    };
    let (parts, actual) = dispatch(0, rows);

    // Each query sees its own causal prefix. The packed CPU reference
    // takes an unscaled dot product and has no attention sink.
    let scaled: Vec<_> = q.iter().map(|x| x / (dim as f32).sqrt()).collect();
    let bounds: Vec<_> = (0..rows).flat_map(|r| [0, (pos + r + 1) as u32]).collect();
    let mut expected = crate::cpu_ref::eg2_attention(
        &scaled,
        &k.to_f32().unwrap(),
        &v.to_f32().unwrap(),
        &bounds,
        heads,
        kv_heads,
        dim,
        0,
    );
    for (value, g) in expected.iter_mut().zip(gate) {
        *value /= 1.0 + (-g).exp();
    }
    // The 8x8 matrices take halves.
    let small = crate::kernels::gated_attention::glimmer::small_matrices(&ctx);
    let (absolute, relative) = if small { (2e-4, 1e-3) } else { (1e-5, 1e-5) };
    assert_close(&actual, &expected, absolute, relative);
    for r in 0..rows {
        let (single, result) = dispatch(r, 1);
        for (i, x) in single.iter().enumerate() {
            assert_eq!(
                x.to_bits(),
                parts[r * span + i].to_bits(),
                "row {r} partial word {i}"
            );
        }
        for (i, x) in result.iter().enumerate() {
            assert_eq!(
                x.to_bits(),
                actual[r * width + i].to_bits(),
                "row {r} output {i}"
            );
        }
    }
}

/// K or V rows of `count` positions, the last `slots` of them in a ring.
#[cfg(target_os = "linux")]
fn glimmer_cache(
    ctx: &MetalContext,
    rng: &mut StdRng,
    count: usize,
    slots: usize,
) -> (Vec<f32>, Tensor) {
    let width = 2 * 128;
    let rows: Vec<f32> = f32s(rng, count * width, -1.0, 1.0)
        .into_iter()
        .map(|v| half::f16::from_f32(v).to_f32())
        .collect();
    let mut ring = vec![half::f16::ZERO; slots * width];
    for (i, row) in rows.chunks_exact(width).enumerate() {
        for (to, v) in ring[i % slots * width..].iter_mut().zip(row) {
            *to = half::f16::from_f32(*v);
        }
    }
    let ring = Tensor::from_bytes(
        ctx,
        bytemuck::cast_slice(&ring),
        &[slots, width],
        DType::F16,
    );
    (rows, ring.unwrap())
}

#[cfg(target_os = "linux")]
#[test]
fn glimmer_prompt_attention_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(20261228);
    let width = 32 * 128;
    // Global, then windows: not full yet, full, and wrapped around the ring.
    for (rows, pos, window, slots) in [
        (64, 0, 0, 64),
        (37, 300, 0, 400),
        (64, 100, 256, 320),
        (64, 250, 256, 320),
        (30, 700, 256, 320),
        (8, 0, 0, 64),
        (5, 130, 0, 400),
        (8, 700, 256, 320),
    ] {
        let (k, tk) = glimmer_cache(&ctx, &mut rng, pos + rows, slots);
        let (v, tv) = glimmer_cache(&ctx, &mut rng, pos + rows, slots);
        // Scores of a few units, as real ones: the softmax has to matter.
        let q = f32s(&mut rng, rows * width, -4.0, 4.0);
        let gate = f32s(&mut rng, rows * width, -2.0, 2.0);
        let tq = Tensor::from_f32(&ctx, &q, &[rows, width]).unwrap();
        let tg = Tensor::from_f32(&ctx, &gate, &[rows, width]).unwrap();
        let shape = [rows, 32, ATTN_SPLIT_MAX_CHUNKS, 130];
        let partial = Tensor::zeros(&ctx, &shape, DType::F32).unwrap();
        let q_pack = Tensor::zeros(
            &ctx,
            &[rows * crate::kernels::gated_attention::glimmer::TREE_Q_PACK_U32_PER_ROW],
            DType::U32,
        )
        .unwrap();
        let out = Tensor::zeros(&ctx, &[rows, width], DType::F32).unwrap();
        run(&ctx, |p| {
            glimmer_attention(
                &ctx,
                p,
                &tq,
                &tk,
                &tv,
                &tg,
                &out,
                &partial,
                &q_pack,
                rows,
                pos,
                window,
                rows > 8,
            )
            .unwrap();
        });
        let scaled: Vec<_> = q.iter().map(|x| x / 128f32.sqrt()).collect();
        let bounds: Vec<_> = (pos + 1..=pos + rows)
            .flat_map(|end| {
                let first = if window > 0 { end.saturating_sub(window) } else { 0 };
                [first as u32, end as u32]
            })
            .collect();
        let mut expected =
            crate::cpu_ref::eg2_attention(&scaled, &k, &v, &bounds, 32, 2, 128, 0);
        for (value, g) in expected.iter_mut().zip(gate) {
            *value /= 1.0 + (-g).exp();
        }
        assert_close(&out.to_f32().unwrap(), &expected, 2e-3, 1e-3);
    }
}

/// With 8x8 matrices a full prompt chunk runs beside split scratch for 16 rows and
/// leaves it alone. A decode of 16 rows stays inside it, also in the most groups.
#[cfg(target_os = "linux")]
#[test]
fn glimmer_prompt_leaves_decode_scratch_alone() {
    use crate::kernels::gated_attention::glimmer::{part_scratch, small_matrices};
    let ctx = ctx();
    if !small_matrices(&ctx) {
        return;
    }
    let mut rng = StdRng::seed_from_u64(20261230);
    let (width, verify) = (32 * 128, 16);
    let len = verify * 32 * ATTN_SPLIT_MAX_CHUNKS * 130;
    let mark = 12345.0f32;
    let partial = Tensor::from_f32(&ctx, &vec![mark; len], &[len]).unwrap();
    for (rows, pos, window, slots) in
        [(512, 64, 0, 576), (512, 300, 256, 768), (verify, 8192, 0, 8208)]
    {
        let (k, tk) = glimmer_cache(&ctx, &mut rng, pos + rows, slots);
        let (v, tv) = glimmer_cache(&ctx, &mut rng, pos + rows, slots);
        let q = f32s(&mut rng, rows * width, -4.0, 4.0);
        let gate = f32s(&mut rng, rows * width, -2.0, 2.0);
        let tq = Tensor::from_f32(&ctx, &q, &[rows, width]).unwrap();
        let tg = Tensor::from_f32(&ctx, &gate, &[rows, width]).unwrap();
        let out = Tensor::zeros(&ctx, &[rows, width], DType::F32).unwrap();
        let prompt = rows > verify;
        run(&ctx, |p| {
            glimmer_attention(
                &ctx, p, &tq, &tk, &tv, &tg, &out, &partial, &tq, rows, pos, window,
                prompt,
            )
            .unwrap();
        });
        let scaled: Vec<_> = q.iter().map(|x| x / 128f32.sqrt()).collect();
        let bounds: Vec<_> = (pos + 1..=pos + rows)
            .flat_map(|end| {
                let first = if window > 0 { end.saturating_sub(window) } else { 0 };
                [first as u32, end as u32]
            })
            .collect();
        let mut expected =
            crate::cpu_ref::eg2_attention(&scaled, &k, &v, &bounds, 32, 2, 128, 0);
        for (value, g) in expected.iter_mut().zip(gate) {
            *value /= 1.0 + (-g).exp();
        }
        assert_close(&out.to_f32().unwrap(), &expected, 2e-3, 1e-3);

        let after = partial.to_f32().unwrap();
        let used = if prompt { 0 } else { part_scratch(verify, 32) };
        assert!(used < len);
        assert!(after[used..].iter().all(|x| *x == mark), "rows {rows} at {pos}");
        assert_eq!(prompt, after[..used].iter().all(|x| *x == mark));
    }
}

/// A node of a draft tree gets the bits that it gets as the last row of its path.
#[cfg(target_os = "linux")]
#[test]
fn glimmer_tree_attention_matches_plain_rows() {
    use crate::kernels::gated_attention::glimmer::{attention_tree, small_matrices};
    let ctx = ctx();
    if !small_matrices(&ctx) {
        return;
    }
    let mut rng = StdRng::seed_from_u64(20261229);
    let (width, kv) = (32 * 128, 2 * 128);
    let parents: [usize; 8] = [0, 0, 0, 1, 1, 2, 3, 6];
    let nodes = parents.len();
    let mut masks = vec![1u32; nodes];
    let mut depths = vec![0u32; nodes];
    for n in 1..nodes {
        masks[n] = masks[parents[n]] | 1 << n;
        depths[n] = depths[parents[n]] + 1;
    }
    let words = |w: &[u32]| {
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(w), &[nodes], DType::U32).unwrap()
    };
    let (tm, td) = (words(&masks), words(&depths));
    let short = [(0, 0, 64), (301, 0, 400), (700, 256, 320)];
    // Around where the keys go to more groups.
    let long = [(1021, 0, 1100), (1533, 0, 1600), (2600, 2048, 2200)];
    for (pos, window, slots) in short.into_iter().chain(long) {
        let (k, tk) = glimmer_cache(&ctx, &mut rng, pos + nodes, slots);
        let (v, tv) = glimmer_cache(&ctx, &mut rng, pos + nodes, slots);
        let q = f32s(&mut rng, nodes * width, -4.0, 4.0);
        let tq = Tensor::from_f32(&ctx, &q, &[nodes, width]).unwrap();
        let shape = [nodes, 32, ATTN_SPLIT_MAX_CHUNKS, 130];
        let partial = Tensor::zeros(&ctx, &shape, DType::F32).unwrap();
        let out = Tensor::zeros(&ctx, &[nodes, width], DType::F32).unwrap();
        run(&ctx, |p| {
            attention_tree(
                &ctx, p, &tq, &tk, &tv, &tq, &out, &partial, &tq, &td, &tm, nodes, pos,
                window,
            )
            .unwrap();
        });
        let tree = out.to_f32().unwrap();
        for n in 0..nodes {
            // The path as plain text: its rows one behind the other.
            let path: Vec<usize> =
                (0..nodes).filter(|i| masks[n] >> i & 1 == 1).collect();
            let count = pos + path.len();
            let ring = |rows: &[f32]| {
                let mut ring = vec![half::f16::ZERO; slots * kv];
                for i in 0..count {
                    let from = if i < pos { i } else { pos + path[i - pos] };
                    for (to, x) in
                        ring[i % slots * kv..].iter_mut().zip(&rows[from * kv..][..kv])
                    {
                        *to = half::f16::from_f32(*x);
                    }
                }
                let bytes = bytemuck::cast_slice(&ring);
                Tensor::from_bytes(&ctx, bytes, &[slots, kv], DType::F16).unwrap()
            };
            let (pk, pv) = (ring(&k), ring(&v));
            let row = tq.view(n * width, &[1, width]).unwrap();
            let one = Tensor::zeros(&ctx, &[1, width], DType::F32).unwrap();
            run(&ctx, |p| {
                glimmer_attention(
                    &ctx,
                    p,
                    &row,
                    &pk,
                    &pv,
                    &row,
                    &one,
                    &partial,
                    &tq,
                    1,
                    count - 1,
                    window,
                    false,
                )
                .unwrap();
            });
            let same = one
                .to_f32()
                .unwrap()
                .iter()
                .zip(&tree[n * width..][..width])
                .all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same, "node {n} at {pos}, window {window}");
        }
    }
}

#[test]
fn attention_split_matches_cpu_swa_and_global() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(201);
    let (nh, nkv, hd, ext, window, slots) = (6, 2, 128, 64, 160, 200);
    for (is_swa, n_prefill, n_step) in [
        (true, 175, 4),
        (true, 175, 3),
        (false, 310, 4),
        (false, 120, 5),
        (false, 0, 1),
    ] {
        let total = n_prefill + n_step;
        let cap = if is_swa { slots } else { total.max(64) };
        let k_all = f32s(&mut rng, total * nkv * hd, -1.0, 1.0);
        let v_all = f32s(&mut rng, total * nkv * hd, -1.0, 1.0);
        let q_step = f32s(&mut rng, n_step * nh * hd, -2.0, 2.0);
        let q_clip = f32s(&mut rng, nh * hd, 0.5, 1.5);
        let gate = f32s(&mut rng, n_step * nh * hd, -2.0, 2.0);
        let rel_tab = f32s(&mut rng, n_step * nh * ext, -0.5, 0.5);
        let sinks = f32s(&mut rng, n_step * nh, -0.5, 0.5);

        let tk_cache = Tensor::zeros(&ctx, &[cap, nkv * hd], DType::F16).unwrap();
        let tv_cache = Tensor::zeros(&ctx, &[cap, nkv * hd], DType::F16).unwrap();
        let tk_in = Tensor::from_f32(&ctx, &k_all, &[total, nkv * hd]).unwrap();
        let tv_in = Tensor::from_f32(&ctx, &v_all, &[total, nkv * hd]).unwrap();
        let tq = Tensor::from_f32(&ctx, &q_step, &[n_step, nh * hd]).unwrap();
        let tqc = Tensor::from_f32(&ctx, &q_clip, &[nh, hd]).unwrap();
        let tgate = Tensor::from_f32(&ctx, &gate, &[n_step, nh * hd]).unwrap();
        let trel = Tensor::from_f32(&ctx, &rel_tab, &[n_step, nh * ext]).unwrap();
        let tsink = Tensor::from_f32(&ctx, &sinks, &[n_step, nh]).unwrap();
        let tpart =
            Tensor::zeros(&ctx, &[n_step, nh, ATTN_SPLIT_MAX_CHUNKS, 130], DType::F32)
                .unwrap();
        let tout = Tensor::zeros(&ctx, &[n_step, nh * hd], DType::F32).unwrap();

        let (qk_clip, lf, la) = (
            22.627_417f32,
            if is_swa { 0 } else { 128 },
            if is_swa { 0.0 } else { 0.1 },
        );
        let pass = ctx.begin_concurrent().unwrap();
        kv_store(
            &ctx,
            &pass,
            &tk_in,
            &tv_in,
            &tk_cache,
            &tv_cache,
            total,
            nkv * hd,
            0,
            cap,
            is_swa,
        )
        .unwrap();
        pass.memory_barrier().unwrap();
        attention_split_fused(
            &ctx,
            &pass,
            &tq,
            &tk_cache,
            &tv_cache,
            &trel,
            &tsink,
            &tpart,
            &tout,
            Some(&tgate),
            Some(&tqc),
            n_step,
            nh,
            nkv,
            n_prefill,
            cap,
            is_swa,
            window,
            ext,
            qk_clip,
            lf,
            la,
        )
        .unwrap();
        pass.commit_wait().unwrap();

        let k16: Vec<f32> =
            k_all.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
        let v16: Vec<f32> =
            v_all.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
        let mut exp = vec![0.0f32; n_step * nh * hd];
        let pos_k: Vec<usize> = (0..total).collect();
        for r in 0..n_step {
            let pos_q = n_prefill + r;
            let tau = if lf > 0 { cref::log_scale_tau(pos_q, lf, la) } else { 1.0 };
            for h in 0..nh {
                let kh = h / (nh / nkv);
                let k_head: Vec<f32> = (0..total)
                    .flat_map(|t| {
                        k16[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd]
                            .iter()
                            .copied()
                    })
                    .collect();
                let v_head: Vec<f32> = (0..total)
                    .flat_map(|t| {
                        v16[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd]
                            .iter()
                            .copied()
                    })
                    .collect();
                let q_raw = &q_step[(r * nh + h) * hd..(r * nh + h + 1) * hd];
                let qv: Vec<f32> =
                    cref::l2_clip(q_raw, Some(&q_clip[h * hd..(h + 1) * hd]), qk_clip)
                        .into_iter()
                        .map(|v| v * tau)
                        .collect();
                let rt = &rel_tab[(r * nh + h) * ext..(r * nh + h + 1) * ext];
                let mut o = cref::rel_sink_attention(
                    &qv,
                    &k_head,
                    &v_head,
                    rt,
                    sinks[r * nh + h],
                    pos_q,
                    &pos_k,
                    if is_swa { Some(window) } else { None },
                );
                let g_slice = &gate[(r * nh + h) * hd..(r * nh + h + 1) * hd];
                for (oi, &gi) in o.iter_mut().zip(g_slice) {
                    *oi /= 1.0 + (-gi).exp();
                }
                exp[(r * nh + h) * hd..(r * nh + h + 1) * hd].copy_from_slice(&o);
            }
        }
        assert_close(&tout.to_f32().unwrap(), &exp, 1e-3, 1e-3);
    }
}

/// A direct result between split rows takes an output and gate slot
/// but no partial space. The last pair must combine at a nonzero offset
/// with the same arithmetic as the CPU-checked one-row path.
#[test]
fn attention_sessions_mix_direct_and_split_rows() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(225);
    let positions = [63, 0, 127, 125];
    let (rows, nh, nkv, cap, ext) = (positions.len(), 6, 2, 128, 64);
    let width = nh * 128;
    let mut random =
        |len| Tensor::from_f32(&ctx, &f32s(&mut rng, len, -0.5, 0.5), &[len]).unwrap();
    let q = random(rows * width);
    let gate = random(rows * width);
    let sinks = random(rows * nh);
    let table = random(rows * nh * ext);
    let k = random(cap * nkv * 128);
    let v = random(cap * nkv * 128);
    let kc = Tensor::zeros(&ctx, &[cap, nkv * 128], DType::F16).unwrap();
    let vc = Tensor::zeros(&ctx, &[cap, nkv * 128], DType::F16).unwrap();
    let stride = nh * ATTN_SPLIT_MAX_CHUNKS * PARTIAL_WIDTH;
    let scratch = Tensor::zeros(&ctx, &[rows * stride], DType::F32).unwrap();
    for dtype in [DType::F32, DType::BF16] {
        let execute = |grouped: bool| {
            let out = Tensor::zeros(&ctx, &[rows, width], dtype).unwrap();
            let pass = ctx.begin_concurrent().unwrap();
            kv_store(&ctx, &pass, &k, &v, &kc, &vc, cap, nkv * 128, 0, cap, false)
                .unwrap();
            pass.memory_barrier().unwrap();
            let mut counts = [0; 4];
            let mut used = 0;
            for (i, pos) in positions.into_iter().enumerate() {
                let row = |t: &Tensor, w: usize| t.view(i * w, &[w]).unwrap();
                attention_split_inner::<true>(
                    grouped.then_some(&mut counts[i]),
                    &ctx,
                    &pass,
                    &row(&q, width),
                    &kc,
                    &vc,
                    &row(&table, nh * ext),
                    &row(&sinks, nh),
                    &scratch.view(used, &[stride]).unwrap(),
                    &row(&out, width),
                    Some(&row(&gate, width)),
                    None,
                    None,
                    1,
                    nh,
                    nkv,
                    pos,
                    cap,
                    false,
                    0,
                    ext,
                    22.627_417,
                    0,
                    0.0,
                )
                .unwrap();
                if grouped {
                    used += counts[i] * nh * PARTIAL_WIDTH;
                } else {
                    pass.memory_barrier().unwrap();
                }
            }
            if grouped {
                assert_eq!(counts, [4, 0, 8, 8]);
                combine_sessions(&ctx, &pass, &scratch, &out, &gate, nh, &counts)
                    .unwrap();
            }
            pass.commit_wait().unwrap();
            out
        };
        let serial = execute(false);
        let batch = execute(true);
        assert!(serial.raw_bytes() == batch.raw_bytes(), "output {dtype:?}");
    }
}

#[test]
fn dspark_attn_split_matches_baseline() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(202);
    let (nh, nkv, hd, block) = (12, 4, 128, 4);
    for (ctx_start, ctx_pos) in [(0, 0), (0, 27), (45, 310)] {
        let cap = ctx_pos.max(64);
        let q = f32s(&mut rng, block * nh * hd, -1.0, 1.0);
        let k_ctx_f32 = f32s(&mut rng, cap * nkv * hd, -1.0, 1.0);
        let v_ctx_f32 = f32s(&mut rng, cap * nkv * hd, -1.0, 1.0);
        let k_blk = f32s(&mut rng, block * nkv * hd, -1.0, 1.0);
        let v_blk = f32s(&mut rng, block * nkv * hd, -1.0, 1.0);

        let k_ctx_bits: Vec<u16> =
            k_ctx_f32.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
        let v_ctx_bits: Vec<u16> =
            v_ctx_f32.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
        let tq = Tensor::from_f32(&ctx, &q, &[block, nh * hd]).unwrap();
        let tkc = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&k_ctx_bits),
            &[cap, nkv * hd],
            DType::F16,
        )
        .unwrap();
        let tvc = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&v_ctx_bits),
            &[cap, nkv * hd],
            DType::F16,
        )
        .unwrap();
        let tkb = Tensor::from_f32(&ctx, &k_blk, &[block, nkv * hd]).unwrap();
        let tvb = Tensor::from_f32(&ctx, &v_blk, &[block, nkv * hd]).unwrap();
        let tpart = Tensor::zeros(
            &ctx,
            &[block, nh, DSPARK_SPLIT_MAX_CHUNKS + 1, 130],
            DType::F32,
        )
        .unwrap();
        let tout_ref = Tensor::zeros(&ctx, &[block, nh * hd], DType::F32).unwrap();
        let tout_sp = Tensor::zeros(&ctx, &[block, nh * hd], DType::F32).unwrap();

        let pass = ctx.begin_concurrent().unwrap();
        dspark_attn(
            &ctx, &pass, &tq, &tkc, &tvc, &tkb, &tvb, &tout_ref, nh, nkv, hd,
            ctx_start, ctx_pos, block,
        )
        .unwrap();
        dspark_attn_split(
            &ctx, &pass, &tq, &tkc, &tvc, &tkb, &tvb, &tpart, &tout_sp, nh, nkv, hd,
            ctx_start, ctx_pos, block,
        )
        .unwrap();
        pass.commit_wait().unwrap();
        assert_close(
            &tout_sp.to_f32().unwrap(),
            &tout_ref.to_f32().unwrap(),
            1e-4,
            1e-4,
        );
    }
}

#[test]
fn rel_bias_clipped_tiled_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(203);
    let (rows, nh, d, ext) = (5, 24, 16, 1024);
    let r_proj = f32s(&mut rng, rows * nh * d, -2.0, 2.0);
    let r_clip = f32s(&mut rng, nh * d, 0.5, 1.5);
    let bias = f32s(&mut rng, ext * d, -0.5, 0.5);

    let tr = Tensor::from_f32(&ctx, &r_proj, &[rows * nh, d]).unwrap();
    let trc = Tensor::from_f32(&ctx, &r_clip, &[nh, d]).unwrap();
    let qb =
        QWeight::from_bytes(&ctx, bytemuck::cast_slice(&bias), GgmlType::F32, d, ext)
            .unwrap();
    let tout = Tensor::zeros(&ctx, &[rows * nh, ext], DType::F32).unwrap();
    let (thresh, pos0, lf, la) = (8.0f32, 9000, 8192, 0.1f32);
    run(&ctx, |p| {
        rel_bias_clipped(
            &ctx,
            p,
            &tr,
            &qb,
            &tout,
            Some(&trc),
            rows * nh,
            nh,
            thresh,
            pos0,
            lf,
            la,
        )
        .unwrap()
    });

    let mut exp = vec![0.0f32; rows * nh * ext];
    for r in 0..rows {
        let tau = cref::log_scale_tau(pos0 + r, lf, la);
        for h in 0..nh {
            let idx = r * nh + h;
            let clipped: Vec<f32> = cref::l2_clip(
                &r_proj[idx * d..(idx + 1) * d],
                Some(&r_clip[h * d..(h + 1) * d]),
                thresh,
            )
            .into_iter()
            .map(|v| v * tau)
            .collect();
            for e in 0..ext {
                exp[idx * ext + e] = clipped
                    .iter()
                    .zip(&bias[e * d..(e + 1) * d])
                    .map(|(&a, &b)| a * b)
                    .sum();
            }
        }
    }
    assert_close(&tout.to_f32().unwrap(), &exp, 1e-4, 1e-4);
}

#[test]
fn short_conv_prefill_and_kv_prep_prefill_match_sequential() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(204);
    let (rows, nkv, hd, n_conv) = (17, 4, 128, 4);
    let c = nkv * hd;
    let x = f32s(&mut rng, rows * c, -1.0, 1.0);
    let res = f32s(&mut rng, rows * c, -1.0, 1.0);
    let w = f32s(&mut rng, c * n_conv, -0.5, 0.5);
    let dyn_w = f32s(&mut rng, rows * nkv * n_conv, -0.5, 0.5);
    let hist0 = f32s(&mut rng, c * (n_conv - 1), -0.5, 0.5);

    let tx = Tensor::from_f32(&ctx, &x, &[rows, c]).unwrap();
    let tres = Tensor::from_f32(&ctx, &res, &[rows, c]).unwrap();
    let tw = Tensor::from_f32(&ctx, &w, &[c, n_conv]).unwrap();
    let td = Tensor::from_f32(&ctx, &dyn_w, &[rows, nkv, n_conv]).unwrap();
    let th = Tensor::from_f32(&ctx, &hist0, &[n_conv - 1, c]).unwrap();
    let ty = Tensor::zeros(&ctx, &[rows, c], DType::F32).unwrap();

    let pass = ctx.begin_concurrent().unwrap();
    short_conv_prefill(
        &ctx,
        &pass,
        &tx,
        &tw,
        Some(&td),
        &th,
        &ty,
        Some(&tres),
        rows,
        c,
        n_conv,
        nkv,
    )
    .unwrap();
    pass.memory_barrier().unwrap();
    short_conv_hist_update(&ctx, &pass, &tx, &th, rows, c, n_conv - 1).unwrap();
    pass.commit_wait().unwrap();

    let mut hist_cpu = hist0.clone();
    let mut exp =
        cref::short_conv(&x, &w, Some(&dyn_w), &mut hist_cpu, rows, c, n_conv, nkv);
    for (o, &r) in exp.iter_mut().zip(&res) {
        *o += r;
    }
    assert_close(&ty.to_f32().unwrap(), &exp, 1e-5, 1e-5);
    assert_close(&th.to_f32().unwrap(), &hist_cpu, 1e-6, 1e-6);

    // kv_prep_prefill vs kv_prep
    let v_raw = f32s(&mut rng, rows * c, -1.0, 1.0);
    let vw = f32s(&mut rng, c * n_conv, -0.5, 0.5);
    let vdyn = f32s(&mut rng, rows * nkv * n_conv, -0.5, 0.5);
    let vhist0 = f32s(&mut rng, c * (n_conv - 1), -0.5, 0.5);
    let tv = Tensor::from_f32(&ctx, &v_raw, &[rows, c]).unwrap();
    let tvw = Tensor::from_f32(&ctx, &vw, &[c, n_conv]).unwrap();
    let tvd = Tensor::from_f32(&ctx, &vdyn, &[rows, nkv, n_conv]).unwrap();

    let kh_seq = Tensor::from_f32(&ctx, &hist0, &[n_conv - 1, c]).unwrap();
    let vh_seq = Tensor::from_f32(&ctx, &vhist0, &[n_conv - 1, c]).unwrap();
    let kc_seq = Tensor::zeros(&ctx, &[32, c], DType::F16).unwrap();
    let vc_seq = Tensor::zeros(&ctx, &[32, c], DType::F16).unwrap();

    let kh_pre = Tensor::from_f32(&ctx, &hist0, &[n_conv - 1, c]).unwrap();
    let vh_pre = Tensor::from_f32(&ctx, &vhist0, &[n_conv - 1, c]).unwrap();
    let kc_pre = Tensor::zeros(&ctx, &[32, c], DType::F16).unwrap();
    let vc_pre = Tensor::zeros(&ctx, &[32, c], DType::F16).unwrap();

    let pass = ctx.begin_concurrent().unwrap();
    kv_prep(
        &ctx,
        &pass,
        &tx,
        &tv,
        &tw,
        &tvw,
        Some(&td),
        Some(&tvd),
        &kh_seq,
        &vh_seq,
        &kc_seq,
        &vc_seq,
        None,
        None,
        rows,
        nkv,
        n_conv,
        false,
        3,
        32,
        22.627_417,
        1e-6,
    )
    .unwrap();
    kv_prep_prefill(
        &ctx,
        &pass,
        &tx,
        &tv,
        &tw,
        &tvw,
        Some(&td),
        Some(&tvd),
        &kh_pre,
        &vh_pre,
        &kc_pre,
        &vc_pre,
        rows,
        nkv,
        n_conv,
        false,
        3,
        32,
        22.627_417,
        1e-6,
    )
    .unwrap();
    pass.memory_barrier().unwrap();
    short_conv_hist_update(&ctx, &pass, &tx, &kh_pre, rows, c, n_conv - 1).unwrap();
    short_conv_hist_update(&ctx, &pass, &tv, &vh_pre, rows, c, n_conv - 1).unwrap();
    pass.commit_wait().unwrap();

    assert_eq!(kc_pre.contents(), kc_seq.contents());
    assert_eq!(vc_pre.contents(), vc_seq.contents());
    assert_close(&kh_pre.to_f32().unwrap(), &kh_seq.to_f32().unwrap(), 1e-6, 1e-6);
    assert_close(&vh_pre.to_f32().unwrap(), &vh_seq.to_f32().unwrap(), 1e-6, 1e-6);
}

#[test]
fn mix_fused_2304_router_128_and_q8_moe_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(205);

    // 1. attn_res_mix_fused at exact Inkling 2 Mini H = 2304 with copy + fused norm.
    let (rows, h, n_states) = (2, 2304, 6);
    let states_cpu: Vec<Vec<f32>> =
        (0..n_states).map(|_| f32s(&mut rng, rows * h, -1.0, 1.0)).collect();
    let states_gpu: Vec<Tensor> = states_cpu
        .iter()
        .map(|v| Tensor::from_f32(&ctx, v, &[rows, h]).unwrap())
        .collect();
    let query = f32s(&mut rng, h, -0.5, 0.5);
    let norm_w = f32s(&mut rng, h, 0.5, 1.5);
    let tq = Tensor::from_f32(&ctx, &query, &[1, h]).unwrap();
    let tnw = Tensor::from_f32(&ctx, &norm_w, &[h]).unwrap();
    let tout = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();
    let tcopy = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();
    let ptrs = Tensor::zeros(&ctx, &[32], DType::U32).unwrap();
    let mut raw_p = [0u64; 16];
    for (i, t) in states_gpu.iter().enumerate() {
        raw_p[i] = t.buffer().address() + t.binding().1 as u64;
    }
    ptrs.write_bytes(bytemuck::cast_slice(&raw_p)).unwrap();
    run(&ctx, |p| {
        attn_res_mix_fused(
            &ctx,
            p,
            &ptrs,
            &tq,
            &tout,
            Some(&tcopy),
            Some(&tnw),
            rows,
            h,
            n_states,
            1,
            1e-6,
            1e-6,
        )
        .unwrap()
    });
    let mut exp_out = Vec::with_capacity(rows * h);
    for r in 0..rows {
        let s_slices: Vec<&[f32]> =
            states_cpu.iter().map(|s| &s[r * h..(r + 1) * h]).collect();
        let mixed = cref::attn_res_mix(&s_slices, &[&query], 1e-6);
        exp_out.extend(cref::rms_norm(&mixed[0], &norm_w, 1e-6));
    }
    assert_close(&tout.to_f32().unwrap(), &exp_out, 1e-4, 1e-4);
    assert_close(&tcopy.to_f32().unwrap(), &states_cpu[n_states - 1], 1e-6, 1e-6);

    // 2. Router at exact Inkling 2 Mini shape E = 128, K = 8 (including an exact tie).
    let (r_rows, n_exp, top_k) = (3, 128, 8);
    let mut logits = f32s(&mut rng, r_rows * n_exp, -3.0, 3.0);
    let bias = f32s(&mut rng, n_exp, -0.3, 0.3);
    // Force an exact tie on row 0 between experts 5 and 77.
    logits[77] = logits[5];
    let mut bias_tied = bias.clone();
    bias_tied[77] = bias_tied[5];
    let tl = Tensor::from_f32(&ctx, &logits, &[r_rows, n_exp]).unwrap();
    let tb = Tensor::from_f32(&ctx, &bias_tied, &[n_exp]).unwrap();
    let tids = Tensor::zeros(&ctx, &[r_rows * top_k], DType::U32).unwrap();
    let tw = Tensor::zeros(&ctx, &[r_rows * top_k], DType::F32).unwrap();
    run(&ctx, |p| {
        router(&ctx, p, &tl, Some(&tb), &tids, &tw, r_rows, n_exp, top_k, 8.0).unwrap()
    });
    let got_ids = tids.to_u32().unwrap();
    let got_w = tw.to_f32().unwrap();
    for r in 0..r_rows {
        let (e_ids, e_w) = cref::moe_route(
            &logits[r * n_exp..(r + 1) * n_exp],
            Some(&bias_tied),
            top_k,
            8.0,
        );
        assert_eq!(&got_ids[r * top_k..(r + 1) * top_k], &e_ids[..]);
        assert_close(&got_w[r * top_k..(r + 1) * top_k], &e_w, 1e-5, 1e-5);
    }

    // 3. Q8_0 MoE decode (`moe_gate_up_situ` + `moe_down_sum`) and grouped m4 (`cnt = 1, 2, 3, 4`).
    let (m_rows, m_exp, m_k, ff, mh) = (9, 6, 4, 64, 64);
    let rows_k = m_rows * m_k;
    let x = f32s(&mut rng, m_rows * mh, -1.0, 1.0);
    let quant_q8 = |rng: &mut StdRng, n_vals: usize| -> Vec<u8> {
        let blocks = n_vals / 32;
        let mut raw = vec![0u8; blocks * 34];
        for b in 0..blocks {
            let d = half::f16::from_f32(rng.gen_range(0.004f32..0.015)).to_bits();
            raw[b * 34] = (d & 0xff) as u8;
            raw[b * 34 + 1] = (d >> 8) as u8;
            for q in 0..32 {
                raw[b * 34 + 2 + q] = rng.gen_range(-100i8..100i8) as u8;
            }
        }
        raw
    };
    let raw_gu = quant_q8(&mut rng, m_exp * 2 * ff * mh);
    let raw_dn = quant_q8(&mut rng, m_exp * mh * ff);
    let q_gu =
        QWeight::from_bytes(&ctx, &raw_gu, GgmlType::Q8_0, mh, m_exp * 2 * ff).unwrap();
    let q_dn =
        QWeight::from_bytes(&ctx, &raw_dn, GgmlType::Q8_0, ff, m_exp * mh).unwrap();
    // Construct assignments that hit cnt=1, 2, 3, and 4 tiles!
    let mut ids = Vec::with_capacity(rows_k);
    let mut weights = Vec::with_capacity(rows_k);
    for r in 0..m_rows {
        let row_e = match r {
            0 => [0u32, 1, 2, 3],
            1 => [0, 1, 2, 4],
            2 => [0, 1, 5, 3],
            3 => [0, 2, 4, 5],
            _ => [
                (r % m_exp) as u32,
                ((r + 1) % m_exp) as u32,
                ((r + 2) % m_exp) as u32,
                ((r + 3) % m_exp) as u32,
            ],
        };
        ids.extend_from_slice(&row_e);
        for _ in 0..m_k {
            weights.push(rng.gen_range(0.1f32..1.5));
        }
    }
    let tx = Tensor::from_f32(&ctx, &x, &[m_rows, mh]).unwrap();
    let tids =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[rows_k], DType::U32)
            .unwrap();
    let tw = Tensor::from_f32(&ctx, &weights, &[rows_k]).unwrap();

    let ref_gu = Tensor::zeros(&ctx, &[rows_k, 2 * ff], DType::F32).unwrap();
    let ref_situ = Tensor::zeros(&ctx, &[rows_k, ff], DType::F32).unwrap();
    let ref_down = Tensor::zeros(&ctx, &[rows_k, mh], DType::F32).unwrap();
    let ref_out = Tensor::zeros(&ctx, &[m_rows, mh], DType::F32).unwrap();
    let f_situ = Tensor::zeros(&ctx, &[rows_k, ff], DType::F32).unwrap();
    let f_out = Tensor::zeros(&ctx, &[m_rows, mh], DType::F32).unwrap();
    let sorted_rk = Tensor::zeros(&ctx, &[rows_k], DType::U32).unwrap();
    let tiles = Tensor::zeros(&ctx, &[rows_k * 4], DType::U32).unwrap();
    let n_tiles = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();
    let g_situ = Tensor::zeros(&ctx, &[rows_k, ff], DType::F32).unwrap();
    let g_down = Tensor::zeros(&ctx, &[rows_k, mh], DType::F32).unwrap();
    let g_out = Tensor::zeros(&ctx, &[m_rows, mh], DType::F32).unwrap();
    let max_tiles = rows_k.min((rows_k + 3 * m_exp) / 4);

    let pass = ctx.begin_concurrent().unwrap();
    moe_proj(&ctx, &pass, &tx, &q_gu, &tids, &ref_gu, rows_k, 2 * ff, m_k).unwrap();
    pass.memory_barrier().unwrap();
    situ(&ctx, &pass, &ref_gu, &tids, None, &ref_situ, rows_k, ff, 4.0, 25.0).unwrap();
    pass.memory_barrier().unwrap();
    moe_proj(&ctx, &pass, &ref_situ, &q_dn, &tids, &ref_down, rows_k, mh, 0).unwrap();
    pass.memory_barrier().unwrap();
    moe_sum(&ctx, &pass, &ref_down, &tids, &tw, None, &ref_out, m_rows, m_k, mh)
        .unwrap();

    moe_gate_up_situ(
        &ctx, &pass, &tx, &q_gu, &tids, None, &f_situ, rows_k, ff, m_k, 4.0, 25.0,
    )
    .unwrap();
    pass.memory_barrier().unwrap();
    moe_down_sum(
        &ctx, &pass, &f_situ, &q_dn, &tids, &tw, None, &f_out, m_rows, m_k, mh,
    )
    .unwrap();

    moe_bucket(&ctx, &pass, &tids, &sorted_rk, &tiles, &n_tiles, rows_k, m_exp)
        .unwrap();
    pass.memory_barrier().unwrap();
    moe_gu_m4(
        &ctx, &pass, &tx, &q_gu, &sorted_rk, &tiles, &n_tiles, None, &g_situ,
        max_tiles, ff, m_k, 4.0, 25.0,
    )
    .unwrap();
    pass.memory_barrier().unwrap();
    moe_down_m4(
        &ctx, &pass, &g_situ, &q_dn, &sorted_rk, &tiles, &n_tiles, &g_down, max_tiles,
        mh,
    )
    .unwrap();
    pass.memory_barrier().unwrap();
    moe_sum(&ctx, &pass, &g_down, &tids, &tw, None, &g_out, m_rows, m_k, mh).unwrap();
    pass.commit_wait().unwrap();

    let expected = ref_out.to_f32().unwrap();
    assert_close(&f_out.to_f32().unwrap(), &expected, 1e-3, 1e-3);
    assert_close(&g_out.to_f32().unwrap(), &expected, 1e-3, 1e-3);
}

/// Adding rejected tokens to the same expert tile must not change an earlier
/// row. Compare each specialization with the full tile and each projection
/// with an independent CPU dot product. Separate inputs isolate down rounding.
#[test]
fn q8_expert_prefix_is_bit_exact_across_tile_counts() {
    check_expert_prefix(GgmlType::Q8_0, 576, 288);
}

/// Exercise the native block counts. In particular, the one-row down
/// projection must round identically to a shared expert after a rejection.
#[cfg(target_os = "linux")]
#[test]
fn nvfp4_expert_prefix_is_bit_exact_across_tile_counts() {
    check_expert_prefix(GgmlType::Nvfp4, 2304, 1152);
}

/// Inkling 2 Mini expert shapes with IQ2_XS gate/up and Q2_0 down.
#[test]
fn iq2_xs_q2_0_expert_prefix_is_bit_exact_across_tile_counts() {
    check_expert_prefix_types(GgmlType::Iq2Xs, GgmlType::Q2_0, 2304, 1152);
}

/// Inkling 2 Mini expert shapes with IQ2_S gate/up and Q2_0 down.
#[test]
fn iq2_s_q2_0_expert_prefix_is_bit_exact_across_tile_counts() {
    check_expert_prefix_types(GgmlType::Iq2S, GgmlType::Q2_0, 2304, 1152);
}

/// Inkling 2 Mini expert shapes with IQ2_XXS gate/up and Q2_0 down.
#[test]
fn iq2_xxs_q2_0_expert_prefix_is_bit_exact_across_tile_counts() {
    check_expert_prefix_types(GgmlType::Iq2Xxs, GgmlType::Q2_0, 2304, 1152);
}

/// Inkling 2 Mini expert shapes with IQ1_S gate/up and Q2_0 down.
#[test]
fn iq1_s_q2_0_expert_prefix_is_bit_exact_across_tile_counts() {
    check_expert_prefix_types(GgmlType::Iq1S, GgmlType::Q2_0, 2304, 1152);
}

/// Inkling 2 Mini expert shapes with IQ1_M gate/up and Q2_0 down.
#[test]
fn iq1_m_q2_0_expert_prefix_is_bit_exact_across_tile_counts() {
    check_expert_prefix_types(GgmlType::Iq1M, GgmlType::Q2_0, 2304, 1152);
}

/// A verify row must round as decode does. A token's gate/up in an expert
/// tile of 1 through 8 tokens (`moe_gu_m4`) has the same bits as that token
/// alone through the decode kernel (`moe_gate_up_situ`) for the IQ2, IQ1 and NVFP4
/// formats, whose tile kernels run decode's one-token order.
#[test]
fn iq_gate_up_tiles_match_decode_bitwise() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x2140);
    let h = 2304usize;
    let uints = |data: &[u32]| {
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(data), &[data.len()], DType::U32)
            .unwrap()
    };
    let mut report = String::new();
    let types = [
        GgmlType::Iq2Xxs,
        GgmlType::Iq1S,
        GgmlType::Iq1M,
        GgmlType::Iq2Xs,
        GgmlType::Iq2S,
        GgmlType::Nvfp4,
    ];
    // 72 leaves the last workgroup of either kernel partly filled.
    for (ty, ff) in types.into_iter().flat_map(|ty| [(ty, 1152usize), (ty, 72)]) {
        let raw = random_moe_m8_blocks(&mut rng, ty, 2 * ff * h);
        let gu = QWeight::from_bytes(&ctx, &raw, ty, h, 2 * ff).unwrap();
        let x = f32s(&mut rng, 8 * h, -0.125, 0.125);
        let tx = Tensor::from_f32(&ctx, &x, &[8, h]).unwrap();
        let ids = uints(&[0; 8]);
        let decode = Tensor::zeros(&ctx, &[8, ff], DType::F32).unwrap();
        run(&ctx, |p| {
            moe_gate_up_situ(
                &ctx, p, &tx, &gu, &ids, None, &decode, 8, ff, 1, 4.0, 25.0,
            )
            .unwrap()
        });
        let decode = decode.to_f32().unwrap();
        let sorted = uints(&[0, 1, 2, 3, 4, 5, 6, 7]);
        let num = uints(&[1]);
        for count in 1usize..=8 {
            let tile = uints(&[0, 0, count as u32, 0]);
            let out = Tensor::zeros(&ctx, &[count, ff], DType::F32).unwrap();
            run(&ctx, |p| {
                moe_gu_m4(
                    &ctx, p, &tx, &gu, &sorted, &tile, &num, None, &out, 1, ff, 1, 4.0,
                    25.0,
                )
                .unwrap()
            });
            let got = out.to_f32().unwrap();
            let differ = got
                .iter()
                .zip(&decode)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            if differ > 0 {
                report += &format!(
                    "{ty:?} ff {ff} tile of {count}: {differ} of {} differ\n",
                    got.len()
                );
            }
        }
    }
    assert!(report.is_empty(), "moe_gu_m4 rows differ from decode:\n{report}");
}

fn check_expert_prefix(ty: GgmlType, h: usize, ff: usize) {
    check_expert_prefix_types(ty, ty, h, ff);
}

fn check_expert_prefix_types(gu_ty: GgmlType, down_ty: GgmlType, h: usize, ff: usize) {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x2139);
    let mut weights = |ty, n, k| {
        let raw = random_moe_m8_blocks(&mut rng, ty, n * k);
        let mut cpu = vec![0.0; n * k];
        dequantize(ty, &raw, &mut cpu).unwrap();
        (QWeight::from_bytes(&ctx, &raw, ty, k, n).unwrap(), cpu)
    };
    let (gu, gu_cpu) = weights(gu_ty, 2 * ff, h);
    let (down, down_cpu) = weights(down_ty, h, ff);
    let x = f32s(&mut rng, 8 * h, -0.125, 0.125);
    let mid = f32s(&mut rng, 8 * ff, -0.125, 0.125);
    let tx = Tensor::from_f32(&ctx, &x, &[8, h]).unwrap();
    let tm = Tensor::from_f32(&ctx, &mid, &[8, ff]).unwrap();
    let uints = |data: &[u32]| {
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(data), &[data.len()], DType::U32)
            .unwrap()
    };
    let sorted = uints(&[0, 1, 2, 3, 4, 5, 6, 7]);
    let num = uints(&[1]);
    let project = |count: usize| {
        let tile = uints(&[0, 0, count as u32, 0]);
        let gate = Tensor::zeros(&ctx, &[count, ff], DType::F32).unwrap();
        let out = Tensor::zeros(&ctx, &[count, h], DType::F32).unwrap();
        run(&ctx, |p| {
            moe_gu_m4(
                &ctx, p, &tx, &gu, &sorted, &tile, &num, None, &gate, 1, ff, 1, 4.0,
                25.0,
            )
            .unwrap();
            moe_down_m4(&ctx, p, &tm, &down, &sorted, &tile, &num, &out, 1, h).unwrap();
        });
        (gate.to_f32().unwrap(), out.to_f32().unwrap())
    };
    let (gates, outs) = project(8);
    let dot = |w: &[f32], row: usize, x: &[f32]| -> f32 {
        w[row * x.len()..][..x.len()].iter().zip(x).map(|(a, b)| a * b).sum()
    };
    for r in 0..8 {
        let xr = &x[r * h..][..h];
        let mr = &mid[r * ff..][..ff];
        let gate: Vec<_> = (0..ff)
            .map(|j| {
                cref::situ(dot(&gu_cpu, j, xr), dot(&gu_cpu, ff + j, xr), 4.0, 25.0)
            })
            .collect();
        let out: Vec<_> = (0..h).map(|j| dot(&down_cpu, j, mr)).collect();
        assert_close(&gates[r * ff..][..ff], &gate, 2e-4, 2e-4);
        assert_close(&outs[r * h..][..h], &out, 2e-4, 2e-4);
    }
    for count in 1..8 {
        let (g, o) = project(count);
        for (name, got, full) in [("gate/up", g, &gates), ("down", o, &outs)] {
            for (i, (&a, &b)) in got.iter().zip(full).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{name}, {count} rows, element {i}: {a} vs {b}"
                );
            }
        }
    }
}

#[test]
fn attention_mu_matches_cpu_swa_and_global() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(301);
    let (nh, nkv, hd, ext, window, slots) = (6, 2, 128, 64, 160, 256);
    for (is_swa, n_prefill, n_step) in [(true, 170, 19), (false, 140, 21)] {
        let total = n_prefill + n_step;
        let cap = if is_swa { slots } else { total.max(256) };
        let k_all = f32s(&mut rng, total * nkv * hd, -1.0, 1.0);
        let v_all = f32s(&mut rng, total * nkv * hd, -1.0, 1.0);
        let q_step = f32s(&mut rng, n_step * nh * hd, -2.0, 2.0);
        let q_clip = f32s(&mut rng, nh * hd, 0.5, 1.5);
        let gate = f32s(&mut rng, n_step * nh * hd, -2.0, 2.0);
        let rel_tab = f32s(&mut rng, n_step * nh * ext, -0.5, 0.5);
        let sinks = f32s(&mut rng, n_step * nh, -0.5, 0.5);

        let tk_cache = Tensor::zeros(&ctx, &[cap, nkv * hd], DType::F16).unwrap();
        let tv_cache = Tensor::zeros(&ctx, &[cap, nkv * hd], DType::F16).unwrap();
        let tk_in = Tensor::from_f32(&ctx, &k_all, &[total, nkv * hd]).unwrap();
        let tv_in = Tensor::from_f32(&ctx, &v_all, &[total, nkv * hd]).unwrap();
        let tq = Tensor::from_f32(&ctx, &q_step, &[n_step, nh * hd]).unwrap();
        let tqc = Tensor::from_f32(&ctx, &q_clip, &[nh, hd]).unwrap();
        let tgate = Tensor::from_f32(&ctx, &gate, &[n_step, nh * hd]).unwrap();
        let trel = Tensor::from_f32(&ctx, &rel_tab, &[n_step, nh * ext]).unwrap();
        let tsink = Tensor::from_f32(&ctx, &sinks, &[n_step, nh]).unwrap();
        let tout = Tensor::zeros(&ctx, &[n_step, nh * hd], DType::F32).unwrap();

        let (qk_clip, lf, la) = (
            22.627_417f32,
            if is_swa { 0 } else { 128 },
            if is_swa { 0.0 } else { 0.1 },
        );
        let pass = ctx.begin_concurrent().unwrap();
        kv_store(
            &ctx,
            &pass,
            &tk_in,
            &tv_in,
            &tk_cache,
            &tv_cache,
            total,
            nkv * hd,
            0,
            cap,
            is_swa,
        )
        .unwrap();
        pass.memory_barrier().unwrap();
        attention_mu(
            &ctx,
            &pass,
            &tq,
            &tk_cache,
            &tv_cache,
            &trel,
            &tsink,
            &tout,
            Some(&tgate),
            Some(&tqc),
            n_step,
            nh,
            nkv,
            n_prefill,
            cap,
            is_swa,
            window,
            ext,
            qk_clip,
            lf,
            la,
        )
        .unwrap();
        pass.commit_wait().unwrap();

        let k16: Vec<f32> =
            k_all.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
        let v16: Vec<f32> =
            v_all.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
        let mut exp = vec![0.0f32; n_step * nh * hd];
        let pos_k: Vec<usize> = (0..total).collect();
        for r in 0..n_step {
            let pos_q = n_prefill + r;
            let tau = if lf > 0 { cref::log_scale_tau(pos_q, lf, la) } else { 1.0 };
            for h in 0..nh {
                let kh = h / (nh / nkv);
                let k_head: Vec<f32> = (0..total)
                    .flat_map(|t| {
                        k16[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd]
                            .iter()
                            .copied()
                    })
                    .collect();
                let v_head: Vec<f32> = (0..total)
                    .flat_map(|t| {
                        v16[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd]
                            .iter()
                            .copied()
                    })
                    .collect();
                let q_raw = &q_step[(r * nh + h) * hd..(r * nh + h + 1) * hd];
                let qv: Vec<f32> =
                    cref::l2_clip(q_raw, Some(&q_clip[h * hd..(h + 1) * hd]), qk_clip)
                        .into_iter()
                        .map(|v| v * tau)
                        .collect();
                let rt = &rel_tab[(r * nh + h) * ext..(r * nh + h + 1) * ext];
                let mut o = cref::rel_sink_attention(
                    &qv,
                    &k_head,
                    &v_head,
                    rt,
                    sinks[r * nh + h],
                    pos_q,
                    &pos_k,
                    if is_swa { Some(window) } else { None },
                );
                let g_slice = &gate[(r * nh + h) * hd..(r * nh + h + 1) * hd];
                for (oi, &gi) in o.iter_mut().zip(g_slice) {
                    *oi /= 1.0 + (-gi).exp();
                }
                exp[(r * nh + h) * hd..(r * nh + h + 1) * hd].copy_from_slice(&o);
            }
        }
        // f16 Q/P operands in matrix-unit FlashAttention match f32 CPU reference within ~3e-3.
        assert_close(&tout.to_f32().unwrap(), &exp, 5e-3, 5e-3);
    }
}

#[test]
fn attention_m8_matches_cpu_swa_and_global() {
    let ctx = ctx();
    if ctx.matrix_units() || !ctx.matrix8_f16() || ctx.max_workgroup_invocations() < 128
    {
        return;
    }
    let mut rng = StdRng::seed_from_u64(301);
    let (nh, nkv, hd, ext, window, slots) = (6, 2, 128, 64, 160, 256);
    for (is_swa, n_prefill, n_step, out_bf16) in
        [(true, 170, 19, false), (false, 140, 21, false), (true, 220, 13, true)]
    {
        let total = n_prefill + n_step;
        let cap = if is_swa { slots } else { total.max(256) };
        let k_all = f32s(&mut rng, total * nkv * hd, -1.0, 1.0);
        let v_all = f32s(&mut rng, total * nkv * hd, -1.0, 1.0);
        let q_step = f32s(&mut rng, n_step * nh * hd, -2.0, 2.0);
        let q_clip = f32s(&mut rng, nh * hd, 0.5, 1.5);
        let gate = f32s(&mut rng, n_step * nh * hd, -2.0, 2.0);
        let rel_tab = f32s(&mut rng, n_step * nh * ext, -0.5, 0.5);
        let sinks = f32s(&mut rng, n_step * nh, -0.5, 0.5);

        let tk_cache = Tensor::zeros(&ctx, &[cap, nkv * hd], DType::F16).unwrap();
        let tv_cache = Tensor::zeros(&ctx, &[cap, nkv * hd], DType::F16).unwrap();
        let tk_in = Tensor::from_f32(&ctx, &k_all, &[total, nkv * hd]).unwrap();
        let tv_in = Tensor::from_f32(&ctx, &v_all, &[total, nkv * hd]).unwrap();
        let tq = Tensor::from_f32(&ctx, &q_step, &[n_step, nh * hd]).unwrap();
        let tqc = Tensor::from_f32(&ctx, &q_clip, &[nh, hd]).unwrap();
        let tgate = Tensor::from_f32(&ctx, &gate, &[n_step, nh * hd]).unwrap();
        let trel = Tensor::from_f32(&ctx, &rel_tab, &[n_step, nh * ext]).unwrap();
        let tsink = Tensor::from_f32(&ctx, &sinks, &[n_step, nh]).unwrap();
        let out_dtype = if out_bf16 { DType::BF16 } else { DType::F32 };
        let tout = Tensor::zeros(&ctx, &[n_step, nh * hd], out_dtype).unwrap();

        let (qk_clip, lf, la) = (
            22.627_417f32,
            if is_swa { 0 } else { 128 },
            if is_swa { 0.0 } else { 0.1 },
        );
        let pass = ctx.begin_concurrent().unwrap();
        kv_store(
            &ctx,
            &pass,
            &tk_in,
            &tv_in,
            &tk_cache,
            &tv_cache,
            total,
            nkv * hd,
            0,
            cap,
            is_swa,
        )
        .unwrap();
        pass.memory_barrier().unwrap();
        attention_m8(
            &ctx,
            &pass,
            &tq,
            &tk_cache,
            &tv_cache,
            &trel,
            &tsink,
            &tout,
            Some(&tgate),
            Some(&tqc),
            n_step,
            nh,
            nkv,
            n_prefill,
            cap,
            is_swa,
            window,
            ext,
            qk_clip,
            lf,
            la,
        )
        .unwrap();
        pass.commit_wait().unwrap();

        let k16: Vec<f32> =
            k_all.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
        let v16: Vec<f32> =
            v_all.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
        let mut exp = vec![0.0f32; n_step * nh * hd];
        let pos_k: Vec<usize> = (0..total).collect();
        for r in 0..n_step {
            let pos_q = n_prefill + r;
            let tau = if lf > 0 { cref::log_scale_tau(pos_q, lf, la) } else { 1.0 };
            for h in 0..nh {
                let kh = h / (nh / nkv);
                let k_head: Vec<f32> = (0..total)
                    .flat_map(|t| {
                        k16[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd]
                            .iter()
                            .copied()
                    })
                    .collect();
                let v_head: Vec<f32> = (0..total)
                    .flat_map(|t| {
                        v16[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd]
                            .iter()
                            .copied()
                    })
                    .collect();
                let q_raw = &q_step[(r * nh + h) * hd..(r * nh + h + 1) * hd];
                let qv: Vec<f32> =
                    cref::l2_clip(q_raw, Some(&q_clip[h * hd..(h + 1) * hd]), qk_clip)
                        .into_iter()
                        .map(|v| v * tau)
                        .collect();
                let rt = &rel_tab[(r * nh + h) * ext..(r * nh + h + 1) * ext];
                let mut o = cref::rel_sink_attention(
                    &qv,
                    &k_head,
                    &v_head,
                    rt,
                    sinks[r * nh + h],
                    pos_q,
                    &pos_k,
                    if is_swa { Some(window) } else { None },
                );
                let g_slice = &gate[(r * nh + h) * hd..(r * nh + h + 1) * hd];
                for (oi, &gi) in o.iter_mut().zip(g_slice) {
                    *oi /= 1.0 + (-gi).exp();
                }
                exp[(r * nh + h) * hd..(r * nh + h + 1) * hd].copy_from_slice(&o);
            }
        }
        let tol = if out_bf16 { 1.5e-2 } else { 5e-3 };
        assert_close(&tout.to_f32().unwrap(), &exp, tol, tol);
    }
}

#[test]
fn attention_m8_rel_matches_cpu_swa_and_global() {
    let ctx = ctx();
    if ctx.matrix_units() || !ctx.matrix8_f16() || ctx.max_workgroup_invocations() < 128
    {
        return;
    }
    let mut rng = StdRng::seed_from_u64(317);
    let (nh, nkv, hd, rel_len, ext, window, slots) = (6, 2, 128, 16, 192, 160, 256);
    for (is_swa, n_prefill, n_step) in [(true, 220, 19), (false, 140, 21)] {
        let total = n_prefill + n_step;
        let cap = if is_swa { slots } else { total.max(256) };
        let k_all = f32s(&mut rng, total * nkv * hd, -1.0, 1.0);
        let v_all = f32s(&mut rng, total * nkv * hd, -1.0, 1.0);
        let q_step = f32s(&mut rng, n_step * nh * hd, -2.0, 2.0);
        let q_clip = f32s(&mut rng, nh * hd, 0.5, 1.5);
        let r_step = f32s(&mut rng, n_step * nh * rel_len, -1.5, 1.5);
        let rel_bias = f32s(&mut rng, ext * rel_len, -0.3, 0.3);
        let rel_clip = f32s(&mut rng, nh * rel_len, 0.5, 1.5);
        let gate = f32s(&mut rng, n_step * nh * hd, -2.0, 2.0);
        let sinks = f32s(&mut rng, n_step * nh, -0.5, 0.5);

        let tk_cache = Tensor::zeros(&ctx, &[cap, nkv * hd], DType::F16).unwrap();
        let tv_cache = Tensor::zeros(&ctx, &[cap, nkv * hd], DType::F16).unwrap();
        let tk_in = Tensor::from_f32(&ctx, &k_all, &[total, nkv * hd]).unwrap();
        let tv_in = Tensor::from_f32(&ctx, &v_all, &[total, nkv * hd]).unwrap();
        let tq = Tensor::from_f32(&ctx, &q_step, &[n_step, nh * hd]).unwrap();
        let tqc = Tensor::from_f32(&ctx, &q_clip, &[nh, hd]).unwrap();
        let tr = Tensor::from_f32(&ctx, &r_step, &[n_step, nh * rel_len]).unwrap();
        let tw_rb = QWeight::from_bytes(
            &ctx,
            bytemuck::cast_slice(&rel_bias),
            GgmlType::F32,
            rel_len,
            ext,
        )
        .unwrap();
        let trc = Tensor::from_f32(&ctx, &rel_clip, &[nh, rel_len]).unwrap();
        let tgate = Tensor::from_f32(&ctx, &gate, &[n_step, nh * hd]).unwrap();
        let tsink = Tensor::from_f32(&ctx, &sinks, &[n_step, nh]).unwrap();
        let tout = Tensor::zeros(&ctx, &[n_step, nh * hd], DType::F32).unwrap();

        let (qk_clip, rel_clip_thr, lf, la) = (
            22.627_417f32,
            4.0f32,
            if is_swa { 0 } else { 128 },
            if is_swa { 0.0 } else { 0.1 },
        );
        let pass = ctx.begin_concurrent().unwrap();
        kv_store(
            &ctx,
            &pass,
            &tk_in,
            &tv_in,
            &tk_cache,
            &tv_cache,
            total,
            nkv * hd,
            0,
            cap,
            is_swa,
        )
        .unwrap();
        pass.memory_barrier().unwrap();
        attention_m8_rel(
            &ctx,
            &pass,
            &tq,
            &tk_cache,
            &tv_cache,
            &tr,
            &tw_rb,
            Some(&trc),
            &tsink,
            &tout,
            Some(&tgate),
            Some(&tqc),
            n_step,
            nh,
            nkv,
            n_prefill,
            cap,
            is_swa,
            window,
            ext,
            qk_clip,
            rel_clip_thr,
            lf,
            la,
        )
        .unwrap();
        pass.commit_wait().unwrap();

        let k16: Vec<f32> =
            k_all.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
        let v16: Vec<f32> =
            v_all.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
        let mut exp = vec![0.0f32; n_step * nh * hd];
        let pos_k: Vec<usize> = (0..total).collect();
        for r in 0..n_step {
            let pos_q = n_prefill + r;
            let tau = if lf > 0 { cref::log_scale_tau(pos_q, lf, la) } else { 1.0 };
            for h in 0..nh {
                let kh = h / (nh / nkv);
                let k_head: Vec<f32> = (0..total)
                    .flat_map(|t| {
                        k16[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd]
                            .iter()
                            .copied()
                    })
                    .collect();
                let v_head: Vec<f32> = (0..total)
                    .flat_map(|t| {
                        v16[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd]
                            .iter()
                            .copied()
                    })
                    .collect();
                let q_raw = &q_step[(r * nh + h) * hd..(r * nh + h + 1) * hd];
                let qv: Vec<f32> =
                    cref::l2_clip(q_raw, Some(&q_clip[h * hd..(h + 1) * hd]), qk_clip)
                        .into_iter()
                        .map(|v| v * tau)
                        .collect();
                let r_raw = &r_step[(r * nh + h) * rel_len..(r * nh + h + 1) * rel_len];
                let rv: Vec<f32> = cref::l2_clip(
                    r_raw,
                    Some(&rel_clip[h * rel_len..(h + 1) * rel_len]),
                    rel_clip_thr,
                )
                .into_iter()
                .map(|v| v * tau)
                .collect();
                let rt: Vec<f32> = (0..ext)
                    .map(|d| {
                        let b = &rel_bias[d * rel_len..(d + 1) * rel_len];
                        rv.iter().zip(b).map(|(x, y)| x * y).sum::<f32>()
                    })
                    .collect();
                let mut o = cref::rel_sink_attention(
                    &qv,
                    &k_head,
                    &v_head,
                    &rt,
                    sinks[r * nh + h],
                    pos_q,
                    &pos_k,
                    if is_swa { Some(window) } else { None },
                );
                let g_slice = &gate[(r * nh + h) * hd..(r * nh + h + 1) * hd];
                for (oi, &gi) in o.iter_mut().zip(g_slice) {
                    *oi /= 1.0 + (-gi).exp();
                }
                exp[(r * nh + h) * hd..(r * nh + h + 1) * hd].copy_from_slice(&o);
            }
        }
        assert_close(&tout.to_f32().unwrap(), &exp, 5e-3, 5e-3);
    }
}

#[test]
fn attention_m8_split_gate_checks_capabilities_and_limits() {
    assert!(attention_m8_split_eligible(
        false,
        true,
        ATTN_M8_THREADS,
        ATTN_M8_SHARED_BYTES
    ));
    assert!(!attention_m8_split_eligible(
        true,
        true,
        ATTN_M8_THREADS,
        ATTN_M8_SHARED_BYTES
    ));
    assert!(!attention_m8_split_eligible(
        false,
        false,
        ATTN_M8_THREADS,
        ATTN_M8_SHARED_BYTES
    ));
    assert!(!attention_m8_split_eligible(
        false,
        true,
        ATTN_M8_THREADS - 1,
        ATTN_M8_SHARED_BYTES
    ));
    assert!(!attention_m8_split_eligible(
        false,
        true,
        ATTN_M8_THREADS,
        ATTN_M8_SHARED_BYTES - 1
    ));
}

#[test]
fn attention_m8_split_matches_cpu_swa_and_global() {
    let ctx = ctx();
    if !attention_m8_split_supported(&ctx) {
        return;
    }
    let mut rng = StdRng::seed_from_u64(319);
    let (nh, nkv, hd, rel_len, ext, window, slots) = (16, 2, 128, 16, 512, 256, 320);
    for (is_swa, n_prefill, n_step) in
        [(true, 310, 1), (true, 310, 4), (false, 420, 1), (false, 420, 4)]
    {
        let total = n_prefill + n_step;
        let cap = if is_swa { slots } else { total.max(512) };
        let k_all = f32s(&mut rng, total * nkv * hd, -1.0, 1.0);
        let v_all = f32s(&mut rng, total * nkv * hd, -1.0, 1.0);
        let q_step = f32s(&mut rng, n_step * nh * hd, -2.0, 2.0);
        let q_clip = f32s(&mut rng, nh * hd, 0.5, 1.5);
        let r_step = f32s(&mut rng, n_step * nh * rel_len, -1.5, 1.5);
        let rel_bias = f32s(&mut rng, ext * rel_len, -0.3, 0.3);
        let rel_clip = f32s(&mut rng, nh * rel_len, 0.5, 1.5);
        let gate = f32s(&mut rng, n_step * nh * hd, -2.0, 2.0);
        let sinks = f32s(&mut rng, n_step * nh, -0.5, 0.5);

        let tk_cache = Tensor::zeros(&ctx, &[cap, nkv * hd], DType::F16).unwrap();
        let tv_cache = Tensor::zeros(&ctx, &[cap, nkv * hd], DType::F16).unwrap();
        let tk_in = Tensor::from_f32(&ctx, &k_all, &[total, nkv * hd]).unwrap();
        let tv_in = Tensor::from_f32(&ctx, &v_all, &[total, nkv * hd]).unwrap();
        let tq = Tensor::from_f32(&ctx, &q_step, &[n_step, nh * hd]).unwrap();
        let tqc = Tensor::from_f32(&ctx, &q_clip, &[nh, hd]).unwrap();
        let tr = Tensor::from_f32(&ctx, &r_step, &[n_step, nh * rel_len]).unwrap();
        let tw_rb = QWeight::from_bytes(
            &ctx,
            bytemuck::cast_slice(&rel_bias),
            GgmlType::F32,
            rel_len,
            ext,
        )
        .unwrap();
        let trc = Tensor::from_f32(&ctx, &rel_clip, &[nh, rel_len]).unwrap();
        let tgate = Tensor::from_f32(&ctx, &gate, &[n_step, nh * hd]).unwrap();
        let tsink = Tensor::from_f32(&ctx, &sinks, &[n_step, nh]).unwrap();
        let tpart =
            Tensor::zeros(&ctx, &[n_step, nh, ATTN_SPLIT_MAX_CHUNKS, 130], DType::F32)
                .unwrap();
        let tout_rel = Tensor::zeros(&ctx, &[n_step, nh * hd], DType::F32).unwrap();
        let tout_tbl = Tensor::zeros(&ctx, &[n_step, nh * hd], DType::F32).unwrap();
        let trel_tbl = Tensor::zeros(&ctx, &[n_step, nh * ext], DType::F32).unwrap();

        let (qk_clip, rel_clip_thr, lf, la) = (
            22.627_417f32,
            4.0f32,
            if is_swa { 0 } else { 128 },
            if is_swa { 0.0 } else { 0.1 },
        );
        let pass = ctx.begin_concurrent().unwrap();
        kv_store(
            &ctx,
            &pass,
            &tk_in,
            &tv_in,
            &tk_cache,
            &tv_cache,
            total,
            nkv * hd,
            0,
            cap,
            is_swa,
        )
        .unwrap();
        pass.memory_barrier().unwrap();
        attention_m8_split_rel(
            &ctx,
            &pass,
            &tq,
            &tk_cache,
            &tv_cache,
            &tr,
            &tw_rb,
            Some(&trc),
            &tsink,
            &tpart,
            &tout_rel,
            Some(&tgate),
            Some(&tqc),
            n_step,
            nh,
            nkv,
            n_prefill,
            cap,
            is_swa,
            window,
            ext,
            qk_clip,
            rel_clip_thr,
            lf,
            la,
        )
        .unwrap();
        pass.memory_barrier().unwrap();
        rel_bias_clipped_ext(
            &ctx,
            &pass,
            &tr,
            &tw_rb,
            &trel_tbl,
            Some(&trc),
            n_step * nh,
            nh,
            ext,
            rel_clip_thr,
            n_prefill,
            lf,
            la,
        )
        .unwrap();
        pass.memory_barrier().unwrap();
        attention_m8_split(
            &ctx,
            &pass,
            &tq,
            &tk_cache,
            &tv_cache,
            &trel_tbl,
            &tsink,
            &tpart,
            &tout_tbl,
            Some(&tgate),
            Some(&tqc),
            n_step,
            nh,
            nkv,
            n_prefill,
            cap,
            is_swa,
            window,
            ext,
            qk_clip,
            lf,
            la,
        )
        .unwrap();
        pass.commit_wait().unwrap();

        let k16: Vec<f32> =
            k_all.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
        let v16: Vec<f32> =
            v_all.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
        let mut exp = vec![0.0f32; n_step * nh * hd];
        let pos_k: Vec<usize> = (0..total).collect();
        for r in 0..n_step {
            let pos_q = n_prefill + r;
            let tau = if lf > 0 { cref::log_scale_tau(pos_q, lf, la) } else { 1.0 };
            for h in 0..nh {
                let kh = h / (nh / nkv);
                let k_head: Vec<f32> = (0..total)
                    .flat_map(|t| {
                        k16[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd]
                            .iter()
                            .copied()
                    })
                    .collect();
                let v_head: Vec<f32> = (0..total)
                    .flat_map(|t| {
                        v16[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd]
                            .iter()
                            .copied()
                    })
                    .collect();
                let q_raw = &q_step[(r * nh + h) * hd..(r * nh + h + 1) * hd];
                let qv: Vec<f32> =
                    cref::l2_clip(q_raw, Some(&q_clip[h * hd..(h + 1) * hd]), qk_clip)
                        .into_iter()
                        .map(|v| v * tau)
                        .collect();
                let r_raw = &r_step[(r * nh + h) * rel_len..(r * nh + h + 1) * rel_len];
                let rv: Vec<f32> = cref::l2_clip(
                    r_raw,
                    Some(&rel_clip[h * rel_len..(h + 1) * rel_len]),
                    rel_clip_thr,
                )
                .into_iter()
                .map(|v| v * tau)
                .collect();
                let rt: Vec<f32> = (0..ext)
                    .map(|d| {
                        let b = &rel_bias[d * rel_len..(d + 1) * rel_len];
                        rv.iter().zip(b).map(|(x, y)| x * y).sum::<f32>()
                    })
                    .collect();
                let mut o = cref::rel_sink_attention(
                    &qv,
                    &k_head,
                    &v_head,
                    &rt,
                    sinks[r * nh + h],
                    pos_q,
                    &pos_k,
                    if is_swa { Some(window) } else { None },
                );
                let g_slice = &gate[(r * nh + h) * hd..(r * nh + h + 1) * hd];
                for (oi, &gi) in o.iter_mut().zip(g_slice) {
                    *oi /= 1.0 + (-gi).exp();
                }
                exp[(r * nh + h) * hd..(r * nh + h + 1) * hd].copy_from_slice(&o);
            }
        }
        assert_close(&tout_rel.to_f32().unwrap(), &exp, 5e-3, 5e-3);
        assert_close(&tout_tbl.to_f32().unwrap(), &exp, 5e-3, 5e-3);
    }
}

#[test]
fn attention_m8_split_rel_decode_matches_verify_across_split_boundaries() {
    let ctx = ctx();
    if !attention_m8_split_supported(&ctx) {
        return;
    }
    let mut rng = StdRng::seed_from_u64(323);
    let (nh, nkv, hd, rel_len, ext, window) = (16, 2, 128, 16, 64, 256);
    let (qk_clip, rel_clip_thr, lf, la) = (22.627_417f32, 4.0f32, 128, 0.1f32);
    let max_pos = 2052usize;
    let k_all = f32s(&mut rng, max_pos * nkv * hd, -1.0, 1.0);
    let v_all = f32s(&mut rng, max_pos * nkv * hd, -1.0, 1.0);
    let q_clip = f32s(&mut rng, nh * hd, 0.5, 1.5);
    let rel_bias = f32s(&mut rng, ext * rel_len, -0.3, 0.3);
    let rel_clip = f32s(&mut rng, nh * rel_len, 0.5, 1.5);

    let tk_cache = Tensor::zeros(&ctx, &[max_pos, nkv * hd], DType::F16).unwrap();
    let tv_cache = Tensor::zeros(&ctx, &[max_pos, nkv * hd], DType::F16).unwrap();
    let tk_in = Tensor::from_f32(&ctx, &k_all, &[max_pos, nkv * hd]).unwrap();
    let tv_in = Tensor::from_f32(&ctx, &v_all, &[max_pos, nkv * hd]).unwrap();
    let tqc = Tensor::from_f32(&ctx, &q_clip, &[nh, hd]).unwrap();
    let tw_rb = QWeight::from_bytes(
        &ctx,
        bytemuck::cast_slice(&rel_bias),
        GgmlType::F32,
        rel_len,
        ext,
    )
    .unwrap();
    let trc = Tensor::from_f32(&ctx, &rel_clip, &[nh, rel_len]).unwrap();
    let pass = ctx.begin_concurrent().unwrap();
    kv_store(
        &ctx,
        &pass,
        &tk_in,
        &tv_in,
        &tk_cache,
        &tv_cache,
        max_pos,
        nkv * hd,
        0,
        max_pos,
        false,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    // Verify batch of 4 straddling the 2048-key (BK64 -> BK128) boundary must match decode(1).
    let pos0 = 2046usize;
    let rows = 4usize;
    let q_v = f32s(&mut rng, rows * nh * hd, -2.0, 2.0);
    let r_v = f32s(&mut rng, rows * nh * rel_len, -1.5, 1.5);
    let s_v = f32s(&mut rng, rows * nh, -0.5, 0.5);
    let g_v = f32s(&mut rng, rows * nh * hd, -2.0, 2.0);

    let tq = Tensor::from_f32(&ctx, &q_v, &[rows, nh * hd]).unwrap();
    let tr = Tensor::from_f32(&ctx, &r_v, &[rows, nh * rel_len]).unwrap();
    let ts = Tensor::from_f32(&ctx, &s_v, &[rows, nh]).unwrap();
    let tg = Tensor::from_f32(&ctx, &g_v, &[rows, nh * hd]).unwrap();
    let tpart =
        Tensor::zeros(&ctx, &[rows, nh, ATTN_SPLIT_MAX_CHUNKS, 130], DType::F32)
            .unwrap();
    let tout_v = Tensor::zeros(&ctx, &[rows, nh * hd], DType::F32).unwrap();

    let pass = ctx.begin_concurrent().unwrap();
    attention_m8_split_rel(
        &ctx,
        &pass,
        &tq,
        &tk_cache,
        &tv_cache,
        &tr,
        &tw_rb,
        Some(&trc),
        &ts,
        &tpart,
        &tout_v,
        Some(&tg),
        Some(&tqc),
        rows,
        nh,
        nkv,
        pos0,
        max_pos,
        false,
        window,
        ext,
        qk_clip,
        rel_clip_thr,
        lf,
        la,
    )
    .unwrap();
    pass.commit_wait().unwrap();
    let got_v = tout_v.to_f32().unwrap();

    let tout_1 = Tensor::zeros(&ctx, &[1, nh * hd], DType::F32).unwrap();
    for r in 0..rows {
        let q1 = tq.view(r * nh * hd, &[1, nh * hd]).unwrap();
        let r1 = tr.view(r * nh * rel_len, &[1, nh * rel_len]).unwrap();
        let s1 = ts.view(r * nh, &[1, nh]).unwrap();
        let g1 = tg.view(r * nh * hd, &[1, nh * hd]).unwrap();
        let pass = ctx.begin_concurrent().unwrap();
        attention_m8_split_rel(
            &ctx,
            &pass,
            &q1,
            &tk_cache,
            &tv_cache,
            &r1,
            &tw_rb,
            Some(&trc),
            &s1,
            &tpart,
            &tout_1,
            Some(&g1),
            Some(&tqc),
            1,
            nh,
            nkv,
            pos0 + r,
            max_pos,
            false,
            window,
            ext,
            qk_clip,
            rel_clip_thr,
            lf,
            la,
        )
        .unwrap();
        pass.commit_wait().unwrap();
        let got_1 = tout_1.to_f32().unwrap();
        assert_close(&got_v[r * nh * hd..(r + 1) * nh * hd], &got_1, 1e-5, 1e-5);
    }
}

#[test]
fn attention_m8_bq8_split_rel_matches_cpu_single_and_multi_tile() {
    let ctx = ctx();
    if !attention_m8_split_supported(&ctx) {
        return;
    }
    let mut rng = StdRng::seed_from_u64(329);
    let (nh, nkv, hd, rel_len, ext, window) = (6, 2, 128, 16, 128, 256);
    let (qk_clip, rel_clip_thr, lf, la) = (22.627_417f32, 4.0f32, 128, 0.1f32);
    // Cover both single-tile (`chunk_keys == 64` at pos0=320) and multi-tile
    // (`chunk_keys > 64` at pos0=2100, exercising the 2-tile rescale path) for
    // `rows * (nh / nkv) <= 8` (`rows = 1 -> 3`, `rows = 2 -> 6`).
    for (n_prefill, n_step) in [(320usize, 1usize), (320, 2), (2100, 1), (2100, 2)] {
        let total = n_prefill + n_step;
        let cap = total;
        let k_all = f32s(&mut rng, total * nkv * hd, -1.0, 1.0);
        let v_all = f32s(&mut rng, total * nkv * hd, -1.0, 1.0);
        let q_step = f32s(&mut rng, n_step * nh * hd, -2.0, 2.0);
        let q_clip = f32s(&mut rng, nh * hd, 0.5, 1.5);
        let gate = f32s(&mut rng, n_step * nh * hd, -2.0, 2.0);
        let r_step = f32s(&mut rng, n_step * nh * rel_len, -1.0, 1.0);
        let rel_bias = f32s(&mut rng, ext * rel_len, -0.5, 0.5);
        let rel_clip = f32s(&mut rng, nh * rel_len, 0.5, 1.5);
        let sinks = f32s(&mut rng, n_step * nh, -0.5, 0.5);

        let tk_cache = Tensor::zeros(&ctx, &[cap, nkv * hd], DType::F16).unwrap();
        let tv_cache = Tensor::zeros(&ctx, &[cap, nkv * hd], DType::F16).unwrap();
        let tk_in = Tensor::from_f32(&ctx, &k_all, &[total, nkv * hd]).unwrap();
        let tv_in = Tensor::from_f32(&ctx, &v_all, &[total, nkv * hd]).unwrap();
        let tq = Tensor::from_f32(&ctx, &q_step, &[n_step, nh * hd]).unwrap();
        let tqc = Tensor::from_f32(&ctx, &q_clip, &[nh, hd]).unwrap();
        let tgate = Tensor::from_f32(&ctx, &gate, &[n_step, nh * hd]).unwrap();
        let tr = Tensor::from_f32(&ctx, &r_step, &[n_step, nh * rel_len]).unwrap();
        let trc = Tensor::from_f32(&ctx, &rel_clip, &[nh, rel_len]).unwrap();
        let tw_rb = QWeight {
            t: Tensor::from_f32(&ctx, &rel_bias, &[ext, rel_len]).unwrap(),
            ty: GgmlType::F32,
            rows: ext,
            cols: rel_len,
            row_bytes: rel_len * 4,
            layout: crate::kernels::glm53::QWeightLayout::RowMajor,
            mlx: None,
            lora: None,
            reduction: Default::default(),
        };
        let tsink = Tensor::from_f32(&ctx, &sinks, &[n_step, nh]).unwrap();
        let tpart =
            Tensor::zeros(&ctx, &[n_step, nh, ATTN_SPLIT_MAX_CHUNKS, 130], DType::F32)
                .unwrap();
        let tout = Tensor::zeros(&ctx, &[n_step, nh * hd], DType::F32).unwrap();

        let pass = ctx.begin_concurrent().unwrap();
        kv_store(
            &ctx,
            &pass,
            &tk_in,
            &tv_in,
            &tk_cache,
            &tv_cache,
            total,
            nkv * hd,
            0,
            cap,
            false,
        )
        .unwrap();
        pass.memory_barrier().unwrap();
        attention_m8_split_rel(
            &ctx,
            &pass,
            &tq,
            &tk_cache,
            &tv_cache,
            &tr,
            &tw_rb,
            Some(&trc),
            &tsink,
            &tpart,
            &tout,
            Some(&tgate),
            Some(&tqc),
            n_step,
            nh,
            nkv,
            n_prefill,
            cap,
            false,
            window,
            ext,
            qk_clip,
            rel_clip_thr,
            lf,
            la,
        )
        .unwrap();
        pass.commit_wait().unwrap();

        let k16: Vec<f32> =
            k_all.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
        let v16: Vec<f32> =
            v_all.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
        let mut exp = vec![0.0f32; n_step * nh * hd];
        let pos_k: Vec<usize> = (0..total).collect();
        for r in 0..n_step {
            let pos_q = n_prefill + r;
            let tau = cref::log_scale_tau(pos_q, lf, la);
            for h in 0..nh {
                let kh = h / (nh / nkv);
                let k_head: Vec<f32> = (0..total)
                    .flat_map(|t| {
                        k16[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd]
                            .iter()
                            .copied()
                    })
                    .collect();
                let v_head: Vec<f32> = (0..total)
                    .flat_map(|t| {
                        v16[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd]
                            .iter()
                            .copied()
                    })
                    .collect();
                let q_raw = &q_step[(r * nh + h) * hd..(r * nh + h + 1) * hd];
                let qv: Vec<f32> =
                    cref::l2_clip(q_raw, Some(&q_clip[h * hd..(h + 1) * hd]), qk_clip)
                        .into_iter()
                        .map(|v| v * tau)
                        .collect();
                let r_raw = &r_step[(r * nh + h) * rel_len..(r * nh + h + 1) * rel_len];
                let rv: Vec<f32> = cref::l2_clip(
                    r_raw,
                    Some(&rel_clip[h * rel_len..(h + 1) * rel_len]),
                    rel_clip_thr,
                )
                .into_iter()
                .map(|v| v * tau)
                .collect();
                let rt: Vec<f32> = (0..ext)
                    .map(|d| {
                        let b = &rel_bias[d * rel_len..(d + 1) * rel_len];
                        rv.iter().zip(b).map(|(x, y)| x * y).sum::<f32>()
                    })
                    .collect();
                let mut o = cref::rel_sink_attention(
                    &qv,
                    &k_head,
                    &v_head,
                    &rt,
                    sinks[r * nh + h],
                    pos_q,
                    &pos_k,
                    None,
                );
                let g_slice = &gate[(r * nh + h) * hd..(r * nh + h + 1) * hd];
                for (oi, &gi) in o.iter_mut().zip(g_slice) {
                    *oi /= 1.0 + (-gi).exp();
                }
                exp[(r * nh + h) * hd..(r * nh + h + 1) * hd].copy_from_slice(&o);
            }
        }
        assert_close(&tout.to_f32().unwrap(), &exp, 5e-3, 5e-3);
    }
}

#[test]
fn attention_mu_split_matches_cpu_swa_and_global() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(309);
    let (nh, nkv, hd, ext, window, slots) = (6, 2, 128, 64, 300, 384);
    for (is_swa, n_prefill, n_step) in [(true, 360, 6), (false, 310, 6)] {
        let total = n_prefill + n_step;
        let cap = if is_swa { slots } else { total.max(384) };
        let k_all = f32s(&mut rng, total * nkv * hd, -1.0, 1.0);
        let v_all = f32s(&mut rng, total * nkv * hd, -1.0, 1.0);
        let q_step = f32s(&mut rng, n_step * nh * hd, -2.0, 2.0);
        let q_clip = f32s(&mut rng, nh * hd, 0.5, 1.5);
        let gate = f32s(&mut rng, n_step * nh * hd, -2.0, 2.0);
        let rel_tab = f32s(&mut rng, n_step * nh * ext, -0.5, 0.5);
        let sinks = f32s(&mut rng, n_step * nh, -0.5, 0.5);

        let tk_cache = Tensor::zeros(&ctx, &[cap, nkv * hd], DType::F16).unwrap();
        let tv_cache = Tensor::zeros(&ctx, &[cap, nkv * hd], DType::F16).unwrap();
        let tk_in = Tensor::from_f32(&ctx, &k_all, &[total, nkv * hd]).unwrap();
        let tv_in = Tensor::from_f32(&ctx, &v_all, &[total, nkv * hd]).unwrap();
        let tq = Tensor::from_f32(&ctx, &q_step, &[n_step, nh * hd]).unwrap();
        let tqc = Tensor::from_f32(&ctx, &q_clip, &[nh, hd]).unwrap();
        let tgate = Tensor::from_f32(&ctx, &gate, &[n_step, nh * hd]).unwrap();
        let trel = Tensor::from_f32(&ctx, &rel_tab, &[n_step, nh * ext]).unwrap();
        let tsink = Tensor::from_f32(&ctx, &sinks, &[n_step, nh]).unwrap();
        let tpart =
            Tensor::zeros(&ctx, &[n_step, nh, ATTN_SPLIT_MAX_CHUNKS, 130], DType::F32)
                .unwrap();
        let tout_split = Tensor::zeros(&ctx, &[n_step, nh * hd], DType::F32).unwrap();
        let tout_mu = Tensor::zeros(&ctx, &[n_step, nh * hd], DType::F32).unwrap();

        let (qk_clip, lf, la) = (
            22.627_417f32,
            if is_swa { 0 } else { 128 },
            if is_swa { 0.0 } else { 0.1 },
        );
        let pass = ctx.begin_concurrent().unwrap();
        kv_store(
            &ctx,
            &pass,
            &tk_in,
            &tv_in,
            &tk_cache,
            &tv_cache,
            total,
            nkv * hd,
            0,
            cap,
            is_swa,
        )
        .unwrap();
        pass.memory_barrier().unwrap();
        attention_mu_split(
            &ctx,
            &pass,
            &tq,
            &tk_cache,
            &tv_cache,
            &trel,
            &tsink,
            &tpart,
            &tout_split,
            Some(&tgate),
            Some(&tqc),
            n_step,
            nh,
            nkv,
            n_prefill,
            cap,
            is_swa,
            window,
            ext,
            qk_clip,
            lf,
            la,
        )
        .unwrap();
        attention_mu(
            &ctx,
            &pass,
            &tq,
            &tk_cache,
            &tv_cache,
            &trel,
            &tsink,
            &tout_mu,
            Some(&tgate),
            Some(&tqc),
            n_step,
            nh,
            nkv,
            n_prefill,
            cap,
            is_swa,
            window,
            ext,
            qk_clip,
            lf,
            la,
        )
        .unwrap();
        pass.commit_wait().unwrap();

        assert_close(
            &tout_split.to_f32().unwrap(),
            &tout_mu.to_f32().unwrap(),
            2e-4,
            2e-4,
        );
    }
}

#[test]
fn moe_grouped_mu_matches_cpu_q8_nvfp4_and_f32() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(302);
    // Test multiple experts: some with <= 4 rows (register-dot path) and some with > 4 rows (matrix-unit path),
    // across both r64 and r128 tile modes and Q8_0 / NVFP4 / F32 weights.
    let (rows, n_exp, k_exp, ff, h) = (36, 8, 4, 128, 128);
    let rows_k = rows * k_exp;
    let x = f32s(&mut rng, rows * h, -0.5, 0.5);
    let gu_sc = f32s(&mut rng, n_exp, 0.7, 1.3);
    let dn_sc = f32s(&mut rng, n_exp, 0.7, 1.3);
    let mut ids = Vec::with_capacity(rows_k);
    let mut weights = Vec::with_capacity(rows_k);
    for r in 0..rows {
        // Skew routing so experts 0..2 get many rows (>20, matrix-unit path) and experts 5..7 get 1..3 rows (dot path)!
        let row_e = if r < 3 {
            [0u32, 1, 2, (5 + r) as u32]
        } else {
            [0u32, 1, 2, (3 + (r % 2)) as u32]
        };
        ids.extend_from_slice(&row_e);
        for _ in 0..k_exp {
            weights.push(rng.gen_range(0.1f32..0.6));
        }
    }

    let tx = Tensor::from_f32(&ctx, &x, &[rows, h]).unwrap();
    let tids =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[rows_k], DType::U32)
            .unwrap();
    let tw = Tensor::from_f32(&ctx, &weights, &[rows_k]).unwrap();
    let tgu_sc = Tensor::from_f32(&ctx, &gu_sc, &[n_exp]).unwrap();
    let tdn_sc = Tensor::from_f32(&ctx, &dn_sc, &[n_exp]).unwrap();

    for ty in [GgmlType::Q8_0, GgmlType::Nvfp4, GgmlType::F32] {
        let make_raw = |rng: &mut StdRng, n_vals: usize| -> Vec<u8> {
            match ty {
                GgmlType::F32 => {
                    let v = f32s(rng, n_vals, -0.25, 0.25);
                    bytemuck::cast_slice(&v).to_vec()
                }
                GgmlType::Q8_0 => {
                    let blocks = n_vals / 32;
                    let mut raw = vec![0u8; blocks * 34];
                    for b in 0..blocks {
                        let d = half::f16::from_f32(rng.gen_range(0.002f32..0.006))
                            .to_bits();
                        raw[b * 34] = (d & 0xff) as u8;
                        raw[b * 34 + 1] = (d >> 8) as u8;
                        for q in 0..32 {
                            raw[b * 34 + 2 + q] = rng.gen_range(-80i8..80i8) as u8;
                        }
                    }
                    raw
                }
                GgmlType::Nvfp4 => {
                    let blocks = n_vals / 64;
                    let mut raw: Vec<u8> =
                        (0..blocks * 36).map(|_| rng.r#gen()).collect();
                    for blk in raw.chunks_exact_mut(36) {
                        for b in &mut blk[..4] {
                            *b = rng.gen_range(8..24);
                        }
                    }
                    raw
                }
                _ => unreachable!(),
            }
        };
        let raw_gu = make_raw(&mut rng, n_exp * 2 * ff * h);
        let raw_dn = make_raw(&mut rng, n_exp * h * ff);
        let q_gu = QWeight::from_bytes(&ctx, &raw_gu, ty, h, n_exp * 2 * ff).unwrap();
        let q_dn = QWeight::from_bytes(&ctx, &raw_dn, ty, ff, n_exp * h).unwrap();

        // CPU f32 reference from dequantized weights.
        let mut gu_f32 = vec![0.0f32; n_exp * 2 * ff * h];
        let mut dn_f32 = vec![0.0f32; n_exp * h * ff];
        dequantize(ty, &raw_gu, &mut gu_f32).unwrap();
        dequantize(ty, &raw_dn, &mut dn_f32).unwrap();
        let mut expected = vec![0.0f32; rows * h];
        for r in 0..rows {
            let xr = &x[r * h..(r + 1) * h];
            for k in 0..k_exp {
                let rk = r * k_exp + k;
                let e = ids[rk] as usize;
                let w_eff = weights[rk] * dn_sc[e];
                let mut mid = vec![0.0f32; ff];
                for j in 0..ff {
                    let g_row = &gu_f32[(e * 2 * ff + j) * h..(e * 2 * ff + j + 1) * h];
                    let u_row = &gu_f32
                        [(e * 2 * ff + ff + j) * h..(e * 2 * ff + ff + j + 1) * h];
                    let g: f32 =
                        g_row.iter().zip(xr).map(|(&a, &b)| a * b).sum::<f32>()
                            * gu_sc[e];
                    let u: f32 =
                        u_row.iter().zip(xr).map(|(&a, &b)| a * b).sum::<f32>()
                            * gu_sc[e];
                    mid[j] = cref::situ(g, u, 4.0, 25.0);
                }
                for o in 0..h {
                    let d_row = &dn_f32[(e * h + o) * ff..(e * h + o + 1) * ff];
                    let v: f32 = d_row.iter().zip(&mid).map(|(&a, &b)| a * b).sum();
                    expected[r * h + o] += w_eff * v;
                }
            }
        }

        for r128 in [false, true] {
            let max_tiles = rows_k.div_ceil(64) + n_exp + 1;
            let xb = Tensor::zeros(&ctx, &[rows, h], DType::BF16).unwrap();
            let pairs = Tensor::zeros(&ctx, &[rows_k], DType::U32).unwrap();
            let tiles = Tensor::zeros(&ctx, &[3 * max_tiles], DType::U32).unwrap();
            let tile_count = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();
            let mid_bf16 = Tensor::zeros(&ctx, &[rows_k, ff], DType::BF16).unwrap();
            let down_out = Tensor::zeros(&ctx, &[rows_k, h], DType::F32).unwrap();
            let out = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();

            let pass = ctx.begin_concurrent().unwrap();
            moe_grouped_mu(
                &ctx,
                &pass,
                &tx,
                &xb,
                &q_gu,
                Some(&tgu_sc),
                &q_dn,
                Some(&tdn_sc),
                &tids,
                &tw,
                &pairs,
                &tiles,
                &tile_count,
                &mid_bf16,
                &down_out,
                &out,
                rows,
                h,
                ff,
                n_exp,
                k_exp,
                4.0,
                25.0,
                Some(r128),
            )
            .unwrap();
            pass.commit_wait().unwrap();

            // Matrix-unit path rounds operands to BF16 (7-bit mantissa -> ~1e-2 relative).
            assert_close(&out.to_f32().unwrap(), &expected, 2e-2, 2e-2);
        }
        if ty == GgmlType::Nvfp4 {
            // Also verify fused NVFP4 decode (`moe_gate_up_situ` + `moe_down_sum`)
            // and grouped m4 (`moe_gu_m4` + `moe_down_m4`) against the same CPU ref.
            let f_situ = Tensor::zeros(&ctx, &[rows_k, ff], DType::F32).unwrap();
            let f_out = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();
            let sorted_rk = Tensor::zeros(&ctx, &[rows_k], DType::U32).unwrap();
            let tiles = Tensor::zeros(&ctx, &[rows_k * 4], DType::U32).unwrap();
            let n_tiles = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();
            let g_situ = Tensor::zeros(&ctx, &[rows_k, ff], DType::F32).unwrap();
            let g_down = Tensor::zeros(&ctx, &[rows_k, h], DType::F32).unwrap();
            let g_out = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();
            let max_tiles = rows_k.min((rows_k + 3 * n_exp) / 4);
            let pass = ctx.begin_concurrent().unwrap();
            moe_gate_up_situ(
                &ctx,
                &pass,
                &tx,
                &q_gu,
                &tids,
                Some(&tgu_sc),
                &f_situ,
                rows_k,
                ff,
                k_exp,
                4.0,
                25.0,
            )
            .unwrap();
            pass.memory_barrier().unwrap();
            moe_down_sum(
                &ctx,
                &pass,
                &f_situ,
                &q_dn,
                &tids,
                &tw,
                Some(&tdn_sc),
                &f_out,
                rows,
                k_exp,
                h,
            )
            .unwrap();
            moe_bucket(&ctx, &pass, &tids, &sorted_rk, &tiles, &n_tiles, rows_k, n_exp)
                .unwrap();
            pass.memory_barrier().unwrap();
            moe_gu_m4(
                &ctx,
                &pass,
                &tx,
                &q_gu,
                &sorted_rk,
                &tiles,
                &n_tiles,
                Some(&tgu_sc),
                &g_situ,
                max_tiles,
                ff,
                k_exp,
                4.0,
                25.0,
            )
            .unwrap();
            pass.memory_barrier().unwrap();
            moe_down_m4(
                &ctx, &pass, &g_situ, &q_dn, &sorted_rk, &tiles, &n_tiles, &g_down,
                max_tiles, h,
            )
            .unwrap();
            pass.memory_barrier().unwrap();
            moe_sum(
                &ctx,
                &pass,
                &g_down,
                &tids,
                &tw,
                Some(&tdn_sc),
                &g_out,
                rows,
                k_exp,
                h,
            )
            .unwrap();
            pass.commit_wait().unwrap();
            assert_close(&f_out.to_f32().unwrap(), &expected, 1e-3, 1e-3);
            assert_close(&g_out.to_f32().unwrap(), &expected, 1e-3, 1e-3);
        }
    }
}

#[test]
fn ctrl_bf16_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(303);
    let (rows, h, rank) = (4, 128, 32);
    let cur = f32s(&mut rng, rows * h, -1.0, 1.0);
    let msg = f32s(&mut rng, rows * h, -1.0, 1.0);
    let to_bf = |v: &[f32]| -> (Vec<u8>, Vec<f32>) {
        let mut bytes = Vec::with_capacity(v.len() * 2);
        let mut rounded = Vec::with_capacity(v.len());
        for &x in v {
            let b = half::bf16::from_f32(x);
            bytes.extend_from_slice(&b.to_bits().to_le_bytes());
            rounded.push(b.to_f32());
        }
        (bytes, rounded)
    };
    let (dw_b, dw_f) = to_bf(&f32s(&mut rng, rank * 2 * h, -0.3, 0.3));
    let (gw_b, gw_f) = to_bf(&f32s(&mut rng, h * rank, -0.3, 0.3));
    let (fw_b, fw_f) = to_bf(&f32s(&mut rng, h * rank, -0.3, 0.3));

    let tcur = Tensor::from_f32(&ctx, &cur, &[rows, h]).unwrap();
    let tmsg = Tensor::from_f32(&ctx, &msg, &[rows, h]).unwrap();
    let qd = QWeight::from_bytes(&ctx, &dw_b, GgmlType::Bf16, 2 * h, rank).unwrap();
    let qg = QWeight::from_bytes(&ctx, &gw_b, GgmlType::Bf16, rank, h).unwrap();
    let qf = QWeight::from_bytes(&ctx, &fw_b, GgmlType::Bf16, rank, h).unwrap();
    let tmid = Tensor::zeros(&ctx, &[rows, rank], DType::F32).unwrap();
    let tout = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();

    let pass = ctx.begin_concurrent().unwrap();
    let order = CtrlOrder::Native;
    ctrl_down_f32(&ctx, &pass, &tcur, &tmsg, &qd, &tmid, rows, h, rank, 1e-6, order)
        .unwrap();
    pass.memory_barrier().unwrap();
    ctrl_blend_f32(
        &ctx, &pass, &tcur, &tmsg, &tmid, &qg, &qf, &tout, rows, h, rank, order,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    let mut expected = Vec::with_capacity(rows * h);
    for r in 0..rows {
        let cr = &cur[r * h..(r + 1) * h];
        let mr = &msg[r * h..(r + 1) * h];
        let mut cn = cref::rms_norm_no_weight(cr, 1e-6);
        cn.extend(cref::rms_norm_no_weight(mr, 1e-6));
        let mut mid = vec![0.0f32; rank];
        for o in 0..rank {
            mid[o] = dw_f[o * 2 * h..(o + 1) * 2 * h]
                .iter()
                .zip(&cn)
                .map(|(&a, &b)| a * b)
                .sum();
        }
        for i in 0..h {
            let g: f32 = gw_f[i * rank..(i + 1) * rank]
                .iter()
                .zip(&mid)
                .map(|(&a, &b)| a * b)
                .sum();
            let f: f32 = fw_f[i * rank..(i + 1) * rank]
                .iter()
                .zip(&mid)
                .map(|(&a, &b)| a * b)
                .sum();
            expected.push((1.0 - f.tanh()) * cr[i] + g.tanh() * mr[i]);
        }
    }
    assert_close(&tout.to_f32().unwrap(), &expected, 1e-4, 1e-4);
}

#[test]
fn mix_many_states_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(4212);
    let (rows, h, n_states, n_q) = (3usize, 2304usize, 12usize, 3usize);
    let states: Vec<Vec<f32>> =
        (0..n_states).map(|_| f32s(&mut rng, rows * h, -1.0, 1.0)).collect();
    let queries = f32s(&mut rng, n_q * h, -0.5, 0.5);
    let tstates: Vec<Tensor> =
        states.iter().map(|s| Tensor::from_f32(&ctx, s, &[rows, h]).unwrap()).collect();
    let mut ptrs = [0u64; 16];
    for (i, t) in tstates.iter().enumerate() {
        ptrs[i] = t.buffer().address() + t.binding().1 as u64;
    }
    let ptrs_u32: Vec<u32> =
        ptrs.iter().flat_map(|&p| [p as u32, (p >> 32) as u32]).collect();
    let tptrs =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ptrs_u32), &[32], DType::U32)
            .unwrap();
    let tq = Tensor::from_f32(&ctx, &queries, &[n_q, h]).unwrap();
    let tout = Tensor::zeros(&ctx, &[n_q, rows, h], DType::F32).unwrap();

    let pass = ctx.begin_concurrent().unwrap();
    attn_res_mix(&ctx, &pass, &tptrs, &tq, &tout, rows, h, n_states, n_q, 1e-6)
        .unwrap();
    pass.commit_wait().unwrap();

    let got = tout.to_f32().unwrap();
    let mut expected = vec![0.0f32; n_q * rows * h];
    let q_refs: Vec<&[f32]> = (0..n_q).map(|q| &queries[q * h..(q + 1) * h]).collect();
    for r in 0..rows {
        let s_refs: Vec<&[f32]> =
            states.iter().map(|s| &s[r * h..(r + 1) * h]).collect();
        let mixed = cref::attn_res_mix(&s_refs, &q_refs, 1e-6);
        for (q, row) in mixed.iter().enumerate() {
            expected[(q * rows + r) * h..(q * rows + r + 1) * h].copy_from_slice(row);
        }
    }
    assert_close(&got, &expected, 1e-4, 1e-4);
}

#[test]
fn router_bucket_and_argmax_spec_accept_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(409);

    // 1. router_bucket vs separate router + moe_bucket.
    let (rows, n_exp, top_k) = (6usize, 128usize, 8usize);
    let logits = f32s(&mut rng, rows * n_exp, -3.0, 3.0);
    let bias = f32s(&mut rng, n_exp, -0.3, 0.3);
    let tl = Tensor::from_f32(&ctx, &logits, &[rows, n_exp]).unwrap();
    let tb = Tensor::from_f32(&ctx, &bias, &[n_exp]).unwrap();
    let ids_ref = Tensor::zeros(&ctx, &[rows * top_k], DType::U32).unwrap();
    let w_ref = Tensor::zeros(&ctx, &[rows * top_k], DType::F32).unwrap();
    let rk_ref = Tensor::zeros(&ctx, &[rows * top_k], DType::U32).unwrap();
    let tiles_ref = Tensor::zeros(&ctx, &[rows * top_k * 4], DType::U32).unwrap();
    let nt_ref = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();

    let ids_f = Tensor::zeros(&ctx, &[rows * top_k], DType::U32).unwrap();
    let w_f = Tensor::zeros(&ctx, &[rows * top_k], DType::F32).unwrap();
    let rk_f = Tensor::zeros(&ctx, &[rows * top_k], DType::U32).unwrap();
    let tiles_f = Tensor::zeros(&ctx, &[rows * top_k * 4], DType::U32).unwrap();
    let nt_f = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();

    let pass = ctx.begin_concurrent().unwrap();
    router(&ctx, &pass, &tl, Some(&tb), &ids_ref, &w_ref, rows, n_exp, top_k, 8.0)
        .unwrap();
    pass.memory_barrier().unwrap();
    moe_bucket(
        &ctx,
        &pass,
        &ids_ref,
        &rk_ref,
        &tiles_ref,
        &nt_ref,
        rows * top_k,
        n_exp,
    )
    .unwrap();
    router_bucket(
        &ctx,
        &pass,
        &tl,
        Some(&tb),
        &ids_f,
        &w_f,
        &rk_f,
        &tiles_f,
        &nt_f,
        rows,
        n_exp,
        top_k,
        8.0,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    assert_eq!(ids_f.to_u32().unwrap(), ids_ref.to_u32().unwrap());
    assert_close(&w_f.to_f32().unwrap(), &w_ref.to_f32().unwrap(), 1e-6, 1e-6);
    assert_eq!(nt_f.to_u32().unwrap(), nt_ref.to_u32().unwrap());
    let n_tiles = nt_f.to_u32().unwrap()[0] as usize;
    assert_eq!(
        &tiles_f.to_u32().unwrap()[..n_tiles * 4],
        &tiles_ref.to_u32().unwrap()[..n_tiles * 4]
    );

    // 2. argmax_rows + spec_accept (including tie breaking and partial acceptance).
    let (arows, vocab) = (6usize, 4099usize);
    let mut alogits = f32s(&mut rng, arows * vocab, -5.0, 5.0);
    // Force exact tie on row 2 between indices 17 and 2049 -> must pick 17!
    alogits[2 * vocab + 17] = 9.5;
    alogits[2 * vocab + 2049] = 9.5;
    let tal = Tensor::from_f32(&ctx, &alogits, &[arows, vocab]).unwrap();
    let pv = Tensor::zeros(
        &ctx,
        &[arows, crate::kernels::elementwise::ARGMAX_GROUPS],
        DType::F32,
    )
    .unwrap();
    let pi = Tensor::zeros(
        &ctx,
        &[arows, crate::kernels::elementwise::ARGMAX_GROUPS],
        DType::U32,
    )
    .unwrap();
    let draws = Tensor::zeros(&ctx, &[arows], DType::U32).unwrap();
    run(&ctx, |p| argmax_rows(&ctx, p, &tal, &pv, &pi, &draws, arows, vocab).unwrap());
    let got_draws = draws.to_u32().unwrap();
    for r in 0..arows {
        let mut bi = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for i in 0..vocab {
            let v = alogits[r * vocab + i];
            if v > bv {
                bv = v;
                bi = i;
            }
        }
        assert_eq!(got_draws[r], bi as u32, "argmax_rows mismatch row {r}");
    }

    // spec_accept: match first 2 drafts, mismatch at 3rd.
    let staged = [
        99u32,
        got_draws[0],
        got_draws[1],
        got_draws[2] ^ 1,
        got_draws[3],
        got_draws[4],
    ];
    let tstaged =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&staged), &[arows], DType::U32)
            .unwrap();
    let meta = Tensor::zeros(&ctx, &[6], DType::U32).unwrap();
    let btoks = Tensor::zeros(&ctx, &[8], DType::U32).unwrap();
    let rnn = Tensor::from_f32(&ctx, &vec![1.0f32; 128], &[128]).unwrap();
    run(&ctx, |p| {
        spec_accept(
            &ctx, p, &tstaged, &draws, &meta, &btoks, &rnn, arows, 1020, 128, 512,
        )
        .unwrap();
    });
    let m = meta.to_u32().unwrap();
    assert_eq!(m, vec![2, 3, got_draws[2], 1023, 2, 511]);
    assert_eq!(btoks.to_u32().unwrap()[0], got_draws[2]);
    assert!(rnn.to_f32().unwrap().iter().all(|&v| v == 0.0));
}

/// `router_bucket` places each expert's entries in entry order, as the CPU
/// stable counting sort [`cref::moe_bucket`] does, on every run. It used to
/// place them with an atomic cursor, so the order inside a tile followed
/// subgroup timing, and `moe_gu_m4` rounds a row differently in different
/// slots of a tile, so the same verify rows changed from run to run. The bias
/// puts a few experts in every row, so their tiles hold one entry from each
/// row; the repeats let an order that depends on timing show up.
#[test]
fn router_bucket_places_entries_in_entry_order() {
    const REPEATS: usize = 64;
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(4243);
    let (mut report, mut total) = (String::new(), 0);
    // The kernel scores up to 128 experts in 4 values per lane and up to 256
    // in 8: one size for each.
    for (n_exp, top_k) in [(64usize, 8usize), (256, 16)] {
        let mut bias = f32s(&mut rng, n_exp, -0.05, 0.05);
        for b in &mut bias[..top_k / 2] {
            *b += 2.0;
        }
        let tb = Tensor::from_f32(&ctx, &bias, &[n_exp]).unwrap();
        for rows in [2usize, 5, 8] {
            let rows_k = rows * top_k;
            let logits = f32s(&mut rng, rows * n_exp, -3.0, 3.0);
            let tl = Tensor::from_f32(&ctx, &logits, &[rows, n_exp]).unwrap();
            let (mut out_of_order, mut other_entries) = (0, 0);
            for _ in 0..REPEATS {
                let ids = Tensor::zeros(&ctx, &[rows_k], DType::U32).unwrap();
                let w = Tensor::zeros(&ctx, &[rows_k], DType::F32).unwrap();
                let rk = Tensor::zeros(&ctx, &[rows_k], DType::U32).unwrap();
                let tiles = Tensor::zeros(&ctx, &[rows_k * 4], DType::U32).unwrap();
                let nt = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();
                run(&ctx, |p| {
                    router_bucket(
                        &ctx,
                        p,
                        &tl,
                        Some(&tb),
                        &ids,
                        &w,
                        &rk,
                        &tiles,
                        &nt,
                        rows,
                        n_exp,
                        top_k,
                        8.0,
                    )
                    .unwrap();
                });
                let (want_rk, want_tiles) =
                    cref::moe_bucket(&ids.to_u32().unwrap(), n_exp, 8);
                let n_tiles = nt.to_u32().unwrap()[0] as usize;
                assert_eq!(
                    n_tiles,
                    want_tiles.len(),
                    "E={n_exp} K={top_k} rows={rows}"
                );
                assert_eq!(
                    tiles.to_u32().unwrap()[..n_tiles * 4],
                    want_tiles.concat(),
                    "E={n_exp} K={top_k} rows={rows}"
                );
                let got_rk = rk.to_u32().unwrap();
                if got_rk != want_rk {
                    // Each tile with the reference's entries in another order,
                    // or a tile with an entry missing or doubled.
                    let same_entries = want_tiles.iter().all(|t| {
                        let span = t[1] as usize..(t[1] + t[2]) as usize;
                        let mut got = got_rk[span.clone()].to_vec();
                        got.sort_unstable();
                        got == want_rk[span]
                    });
                    if same_entries {
                        out_of_order += 1;
                    } else {
                        other_entries += 1;
                    }
                }
            }
            total += out_of_order + other_entries;
            report += &format!(
                " E={n_exp} K={top_k} rows={rows}: {out_of_order} reordered, {other_entries} other entries of {REPEATS};"
            );
        }
    }
    println!("router_bucket runs out of entry order:{report}");
    assert_eq!(total, 0, "runs out of entry order:{report}");
}

#[test]
fn router_bucket_indirect_matches_direct_dispatch() {
    use crate::inkling2::native::repack_nvfp4_experts;

    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(9001);
    let (n_exp, ff, h, top_k, rows) = (6usize, 128usize, 128usize, 4usize, 6usize);
    let rows_k = rows * top_k;

    let gu_w_u8: Vec<u8> =
        (0..n_exp * (2 * ff) * (h / 2)).map(|_| rng.r#gen()).collect();
    let gu_s_fp8: Vec<u8> =
        (0..n_exp * (2 * ff) * (h / 16)).map(|_| rng.gen_range(1u8..0x7eu8)).collect();
    let dn_w_u8: Vec<u8> = (0..n_exp * h * (ff / 2)).map(|_| rng.r#gen()).collect();
    let dn_s_fp8: Vec<u8> =
        (0..n_exp * h * (ff / 16)).map(|_| rng.gen_range(1u8..0x7eu8)).collect();

    let gu_aos =
        repack_nvfp4_experts(&gu_w_u8, &gu_s_fp8, n_exp, 2 * ff, h, true).unwrap();
    let dn_aos =
        repack_nvfp4_experts(&dn_w_u8, &dn_s_fp8, n_exp, h, ff, false).unwrap();

    let q_gu_aos =
        QWeight::from_bytes(&ctx, &gu_aos, GgmlType::Nvfp4, h, n_exp * 2 * ff).unwrap();
    let q_dn_aos =
        QWeight::from_bytes(&ctx, &dn_aos, GgmlType::Nvfp4, ff, n_exp * h).unwrap();

    let x = f32s(&mut rng, rows * h, -0.5, 0.5);
    let gu_sc = f32s(&mut rng, n_exp, 0.05, 0.2);

    let tx = Tensor::from_f32(&ctx, &x, &[rows, h]).unwrap();
    let tgu_sc = Tensor::from_f32(&ctx, &gu_sc, &[n_exp]).unwrap();

    // Verify dispatch_indirect via router_bucket_ex matches direct dispatch bit-for-bit.
    let sorted_rk = Tensor::zeros(&ctx, &[rows_k], DType::U32).unwrap();
    let tiles = Tensor::zeros(&ctx, &[rows_k * 4], DType::U32).unwrap();
    let n_tiles = Tensor::zeros(&ctx, &[12], DType::U32).unwrap();
    let max_tiles = rows_k;
    let logits_ind = Tensor::from_f32(
        &ctx,
        &f32s(&mut rng, rows * n_exp, -2.0, 2.0),
        &[rows, n_exp],
    )
    .unwrap();
    let r_ids = Tensor::zeros(&ctx, &[rows_k], DType::U32).unwrap();
    let r_w = Tensor::zeros(&ctx, &[rows_k], DType::F32).unwrap();
    let gm_s_dir = Tensor::zeros(&ctx, &[rows_k, ff], DType::F32).unwrap();
    let gm_d_dir = Tensor::zeros(&ctx, &[rows_k, h], DType::F32).unwrap();
    let gm_s_ind = Tensor::zeros(&ctx, &[rows_k, ff], DType::F32).unwrap();
    let gm_d_ind = Tensor::zeros(&ctx, &[rows_k, h], DType::F32).unwrap();
    run(&ctx, |p| {
        router_bucket_ex(
            &ctx,
            p,
            &logits_ind,
            None,
            &r_ids,
            &r_w,
            &sorted_rk,
            &tiles,
            &n_tiles,
            rows,
            n_exp,
            top_k,
            1.0,
            Some((
                GateGrid::new(q_gu_aos.ty, ff, false).groups,
                down_m4_groups(q_dn_aos.ty, h),
            )),
        )
        .unwrap();
        p.memory_barrier_indirect().unwrap();
        moe_gu_m4_ex(
            &ctx,
            p,
            &tx,
            &q_gu_aos,
            &sorted_rk,
            &tiles,
            &n_tiles,
            None,
            Some(&tgu_sc),
            &gm_s_dir,
            max_tiles,
            ff,
            top_k,
            4.0,
            25.0,
        )
        .unwrap();
        moe_gu_m4_ex(
            &ctx,
            p,
            &tx,
            &q_gu_aos,
            &sorted_rk,
            &tiles,
            &n_tiles,
            Some(16),
            Some(&tgu_sc),
            &gm_s_ind,
            max_tiles,
            ff,
            top_k,
            4.0,
            25.0,
        )
        .unwrap();
        p.memory_barrier().unwrap();
        moe_down_m4_ex(
            &ctx, p, &gm_s_dir, &q_dn_aos, &sorted_rk, &tiles, &n_tiles, None,
            &gm_d_dir, max_tiles, h,
        )
        .unwrap();
        moe_down_m4_ex(
            &ctx,
            p,
            &gm_s_ind,
            &q_dn_aos,
            &sorted_rk,
            &tiles,
            &n_tiles,
            Some(32),
            &gm_d_ind,
            max_tiles,
            h,
        )
        .unwrap();
    });
    assert_close(&gm_s_ind.to_f32().unwrap(), &gm_s_dir.to_f32().unwrap(), 1e-6, 1e-6);
    assert_close(&gm_d_ind.to_f32().unwrap(), &gm_d_dir.to_f32().unwrap(), 1e-6, 1e-6);
}

#[test]
fn attention_mu_split_rel_decode_matches_verify_across_split_boundaries() {
    use half::f16;

    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(5101);
    let (nh, nkv, hd, rel_len, win, ext, slots) =
        (6usize, 2usize, 128usize, 16usize, 256usize, 2400usize, 16400usize);
    let rows = 5usize;

    let k_f16: Vec<u16> = f32s(&mut rng, slots * nkv * hd, -0.5, 0.5)
        .into_iter()
        .map(|v| f16::from_f32(v).to_bits())
        .collect();
    let v_f16: Vec<u16> = f32s(&mut rng, slots * nkv * hd, -0.5, 0.5)
        .into_iter()
        .map(|v| f16::from_f32(v).to_bits())
        .collect();
    let rel_bias_f = f32s(&mut rng, ext * rel_len, -0.2, 0.2);
    let rel_clip = f32s(&mut rng, nh * rel_len, 0.5, 1.5);
    let q_clip = f32s(&mut rng, nh * hd, 0.5, 1.5);

    let tk = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&k_f16),
        &[slots, nkv, hd],
        DType::F16,
    )
    .unwrap();
    let tv = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&v_f16),
        &[slots, nkv, hd],
        DType::F16,
    )
    .unwrap();
    let tw_rb = QWeight::from_bytes(
        &ctx,
        bytemuck::cast_slice(&rel_bias_f),
        GgmlType::F32,
        rel_len,
        ext,
    )
    .unwrap();
    let trc = Tensor::from_f32(&ctx, &rel_clip, &[nh, rel_len]).unwrap();
    let tqc = Tensor::from_f32(&ctx, &q_clip, &[nh, hd]).unwrap();
    let part = Tensor::zeros(&ctx, &[rows, nh, ATTN_SPLIT_MAX_CHUNKS, 130], DType::F32)
        .unwrap();

    // Test both Global and SWA across 64-key split boundaries (62..66, 254..258, 318..322),
    // the 2,048-key BK64 -> BK128 cutoff (2046..2050), BK128 tile/chunk boundaries (2174, 2302),
    // and the 16,384-key 32 -> 33 chunk combine-kernel switch (16382..16386).
    for (is_swa, pos0) in [
        (false, 62usize),
        (false, 126usize),
        (false, 2046usize),
        (false, 2174usize),
        (false, 2302usize),
        (false, 16382usize),
        (true, 62usize),
        (true, 254usize),
        (true, 318usize),
    ] {
        let q = f32s(&mut rng, rows * nh * hd, -0.5, 0.5);
        let r = f32s(&mut rng, rows * nh * rel_len, -0.5, 0.5);
        let sinks = f32s(&mut rng, rows * nh, -0.5, 0.5);
        let gate = f32s(&mut rng, rows * nh * hd, -1.0, 1.0);

        let tq = Tensor::from_f32(&ctx, &q, &[rows, nh, hd]).unwrap();
        let tr = Tensor::from_f32(&ctx, &r, &[rows, nh, rel_len]).unwrap();
        let tsinks = Tensor::from_f32(&ctx, &sinks, &[rows, nh]).unwrap();
        let tgate = Tensor::from_f32(&ctx, &gate, &[rows, nh, hd]).unwrap();
        let out_verify = Tensor::zeros(&ctx, &[rows, nh, hd], DType::F32).unwrap();
        run(&ctx, |p| {
            attention_mu_split_rel(
                &ctx,
                p,
                &tq,
                &tk,
                &tv,
                &tr,
                &tw_rb,
                Some(&trc),
                &tsinks,
                &part,
                &out_verify,
                Some(&tgate),
                Some(&tqc),
                rows,
                nh,
                nkv,
                pos0,
                slots,
                is_swa,
                win,
                ext,
                100.0,
                100.0,
                128,
                0.1,
            )
            .unwrap();
        });
        let got_verify = out_verify.to_f32().unwrap();

        for row in 0..rows {
            let tq1 = tq.view(row * nh * hd, &[1, nh, hd]).unwrap();
            let tr1 = tr.view(row * nh * rel_len, &[1, nh, rel_len]).unwrap();
            let ts1 = tsinks.view(row * nh, &[1, nh]).unwrap();
            let tg1 = tgate.view(row * nh * hd, &[1, nh, hd]).unwrap();
            let out_dec = Tensor::zeros(&ctx, &[1, nh, hd], DType::F32).unwrap();
            run(&ctx, |p| {
                attention_mu_split_rel(
                    &ctx,
                    p,
                    &tq1,
                    &tk,
                    &tv,
                    &tr1,
                    &tw_rb,
                    Some(&trc),
                    &ts1,
                    &part,
                    &out_dec,
                    Some(&tg1),
                    Some(&tqc),
                    1,
                    nh,
                    nkv,
                    pos0 + row,
                    slots,
                    is_swa,
                    win,
                    ext,
                    100.0,
                    100.0,
                    128,
                    0.1,
                )
                .unwrap();
            });
            let got_dec = out_dec.to_f32().unwrap();
            let row_slice = &got_verify[row * nh * hd..(row + 1) * nh * hd];
            assert_eq!(
                got_dec.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                row_slice.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "decode(1) != verify({rows}) bit-for-bit at is_swa={is_swa} pos0={pos0} row={row}"
            );
        }
    }
}

#[test]
fn dspark_fused_markov_q4_head_and_attn_mu_split_q32_match_reference() {
    use crate::kernels::glm53 as gk;
    use half::{bf16, f16};

    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(10101);

    let to_bf16_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            b.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        b
    };

    // 1. dspark_markov_gru_bf16 + dspark_hidden_out_add_bf16 vs unfused path.
    let (rank, dh, vocab) = (256usize, 256usize, 32usize);
    let mk_w1_f = f32s(&mut rng, vocab * rank, -0.4, 0.4);
    let jp_f = f32s(&mut rng, (3 * rank) * (2 * rank + 2 * dh), -0.2, 0.2);
    let jp_b = f32s(&mut rng, 3 * rank, -0.1, 0.1);
    let ho_f = f32s(&mut rng, dh * rank, -0.3, 0.3);
    let ho_b = f32s(&mut rng, dh, -0.1, 0.1);
    let w_mk = QWeight::from_bytes(
        &ctx,
        &to_bf16_bytes(&mk_w1_f),
        GgmlType::Bf16,
        rank,
        vocab,
    )
    .unwrap();
    let w_jp = QWeight::from_bytes(
        &ctx,
        &to_bf16_bytes(&jp_f),
        GgmlType::Bf16,
        2 * rank + 2 * dh,
        3 * rank,
    )
    .unwrap();
    let w_ho =
        QWeight::from_bytes(&ctx, &to_bf16_bytes(&ho_f), GgmlType::Bf16, rank, dh)
            .unwrap();

    let prev_tok =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&[7u32]), &[1], DType::U32)
            .unwrap();
    let rnn_init = f32s(&mut rng, rank, -0.5, 0.5);
    let h_slot = f32s(&mut rng, dh, -0.5, 0.5);
    let f_rnn = f32s(&mut rng, dh, -0.5, 0.5);
    let t_rnn_ref = Tensor::from_f32(&ctx, &rnn_init, &[rank]).unwrap();
    let t_rnn_in = Tensor::from_f32(&ctx, &rnn_init, &[rank]).unwrap();
    let t_rnn_out = Tensor::zeros(&ctx, &[rank], DType::F32).unwrap();
    let t_h_slot = Tensor::from_f32(&ctx, &h_slot, &[dh]).unwrap();
    let t_f_rnn = Tensor::from_f32(&ctx, &f_rnn, &[dh]).unwrap();
    let t_jp_b = Tensor::from_f32(&ctx, &jp_b, &[3 * rank]).unwrap();
    let t_ho_b = Tensor::from_f32(&ctx, &ho_b, &[dh]).unwrap();

    let ji = Tensor::zeros(&ctx, &[1, 2 * rank + 2 * dh], DType::F32).unwrap();
    let jo = Tensor::zeros(&ctx, &[1, 3 * rank], DType::F32).unwrap();
    let lat_ref = Tensor::zeros(&ctx, &[1, rank], DType::F32).unwrap();
    let corr_ref = Tensor::zeros(&ctx, &[1, dh], DType::F32).unwrap();
    let comb_ref = Tensor::zeros(&ctx, &[1, dh], DType::F32).unwrap();
    let lat_got = Tensor::zeros(&ctx, &[1, rank], DType::F32).unwrap();
    let comb_got = Tensor::zeros(&ctx, &[1, dh], DType::F32).unwrap();

    run(&ctx, |p| {
        copy_f32(&ctx, p, &t_rnn_ref, &ji.view(0, &[rank]).unwrap(), rank).unwrap();
        embed(&ctx, p, &prev_tok, &w_mk, &ji.view(rank, &[rank]).unwrap(), 1).unwrap();
        copy_f32(&ctx, p, &t_h_slot, &ji.view(2 * rank, &[dh]).unwrap(), dh).unwrap();
        copy_f32(&ctx, p, &t_f_rnn, &ji.view(2 * rank + dh, &[dh]).unwrap(), dh)
            .unwrap();
        p.memory_barrier().unwrap();
        gk::gemv(&ctx, p, &w_jp, &ji, &jo, 1).unwrap();
        p.memory_barrier().unwrap();
        dspark_gru(&ctx, p, &jo, &t_jp_b, &t_rnn_ref, &lat_ref, rank).unwrap();
        p.memory_barrier().unwrap();
        gk::gemv(&ctx, p, &w_ho, &lat_ref, &corr_ref, 1).unwrap();
        p.memory_barrier().unwrap();
        add3(&ctx, p, &t_h_slot, &corr_ref, &t_ho_b, &comb_ref, dh).unwrap();

        dspark_markov_gru_bf16(
            &ctx, p, &prev_tok, &t_rnn_in, &w_mk, &t_h_slot, &t_f_rnn, &w_jp, &t_jp_b,
            &t_rnn_out, &lat_got, rank, dh,
        )
        .unwrap();
        p.memory_barrier().unwrap();
        dspark_hidden_out_add_bf16(
            &ctx, p, &lat_got, &w_ho, &t_h_slot, &t_ho_b, &comb_got, dh, rank,
        )
        .unwrap();
    });
    assert_close(
        &t_rnn_out.to_f32().unwrap(),
        &t_rnn_ref.to_f32().unwrap(),
        1e-4,
        1e-4,
    );
    assert_close(&lat_got.to_f32().unwrap(), &lat_ref.to_f32().unwrap(), 1e-4, 1e-4);
    assert_close(&comb_got.to_f32().unwrap(), &comb_ref.to_f32().unwrap(), 1e-4, 1e-4);

    // 2. draft_head_q4_0_argmax matches gk::gemv + CPU argmax.
    let (q4_v, q4_k) = (6500usize, 1024usize);
    let bpr = q4_k / 32;
    let mut q4_bytes = vec![0u8; q4_v * bpr * 18];
    for r in 0..q4_v {
        for b in 0..bpr {
            let off = (r * bpr + b) * 18;
            let d = f16::from_f32(rng.gen_range(0.01..0.05));
            q4_bytes[off..off + 2].copy_from_slice(&d.to_le_bytes());
            for j in 0..16 {
                q4_bytes[off + 2 + j] = rng.r#gen();
            }
        }
    }
    let w_q4 =
        QWeight::from_bytes(&ctx, &q4_bytes, GgmlType::Q4_0, q4_k, q4_v).unwrap();
    let x_lm = f32s(&mut rng, q4_k, -1.0, 1.0);
    let tx_lm = Tensor::from_f32(&ctx, &x_lm, &[1, q4_k]).unwrap();
    let ref_logits = Tensor::zeros(&ctx, &[1, q4_v], DType::F32).unwrap();
    let n_parts = q4_v.div_ceil(32).max(1);
    let pval = Tensor::zeros(&ctx, &[n_parts], DType::F32).unwrap();
    let pidx = Tensor::zeros(&ctx, &[n_parts], DType::U32).unwrap();
    let out_tok = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();
    run(&ctx, |p| {
        gk::gemv(&ctx, p, &w_q4, &tx_lm, &ref_logits, 1).unwrap();
        draft_head_q4_0_argmax(&ctx, p, &tx_lm, &w_q4, &pval, &pidx, &out_tok, q4_v)
            .unwrap();
    });
    let logits_cpu = ref_logits.to_f32().unwrap();
    let (best_i, _) = logits_cpu
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .unwrap();
    assert_eq!(
        out_tok.to_u32().unwrap()[0] as usize,
        best_i,
        "draft_head_q4_0_argmax mismatch"
    );

    // 2b. draft_head_q2_k_argmax matches gk::gemv + CPU argmax.
    let q2_bpr = q4_k / 256;
    let mut q2_bytes = vec![0u8; q4_v * q2_bpr * 84];
    for r in 0..q4_v {
        for b in 0..q2_bpr {
            let off = (r * q2_bpr + b) * 84;
            for j in 0..80 {
                q2_bytes[off + j] = rng.r#gen();
            }
            let d = f16::from_f32(rng.gen_range(0.01..0.05));
            let dm = f16::from_f32(rng.gen_range(0.01..0.05));
            q2_bytes[off + 80..off + 82].copy_from_slice(&d.to_le_bytes());
            q2_bytes[off + 82..off + 84].copy_from_slice(&dm.to_le_bytes());
        }
    }
    let w_q2 = QWeight::from_bytes(&ctx, &q2_bytes, GgmlType::Q2K, q4_k, q4_v).unwrap();
    let ref_logits_q2 = Tensor::zeros(&ctx, &[1, q4_v], DType::F32).unwrap();
    let out_tok_q2 = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();
    run(&ctx, |p| {
        gk::gemv(&ctx, p, &w_q2, &tx_lm, &ref_logits_q2, 1).unwrap();
        draft_head_q2_k_argmax(&ctx, p, &tx_lm, &w_q2, &pval, &pidx, &out_tok_q2, q4_v)
            .unwrap();
    });
    let logits_q2 = ref_logits_q2.to_f32().unwrap();
    let (best_q2, _) = logits_q2
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .unwrap();
    assert_eq!(
        out_tok_q2.to_u32().unwrap()[0] as usize,
        best_q2,
        "draft_head_q2_k_argmax mismatch"
    );

    // 3. attention_mu_split BQ=32 path (rows*G = 18 SWA and 24/32 Global) matches attention_split_fused!
    if ctx.matrix_units() {
        for (is_swa, nh, nkv, rows, pos0, slots, win, ext) in [
            (true, 6usize, 2usize, 6usize, 260usize, 320usize, 256usize, 256usize), // rows*G = 18
            (false, 8usize, 2usize, 6usize, 260usize, 320usize, 256usize, 256usize), // rows*G = 24
            (false, 8usize, 2usize, 8usize, 260usize, 320usize, 256usize, 256usize), // rows*G = 32
        ] {
            let hd = 128usize;
            let q = f32s(&mut rng, rows * nh * hd, -0.5, 0.5);
            let k_f16: Vec<u16> = f32s(&mut rng, slots * nkv * hd, -0.5, 0.5)
                .into_iter()
                .map(|v| f16::from_f32(v).to_bits())
                .collect();
            let v_f16: Vec<u16> = f32s(&mut rng, slots * nkv * hd, -0.5, 0.5)
                .into_iter()
                .map(|v| f16::from_f32(v).to_bits())
                .collect();
            let rel = f32s(&mut rng, rows * nh * ext, -0.2, 0.2);
            let sinks = f32s(&mut rng, rows * nh, -0.5, 0.5);
            let gate = f32s(&mut rng, rows * nh * hd, -1.0, 1.0);
            let q_clip = f32s(&mut rng, nh * hd, 0.5, 1.5);

            let tq = Tensor::from_f32(&ctx, &q, &[rows, nh, hd]).unwrap();
            let tk = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&k_f16),
                &[slots, nkv * hd],
                DType::F16,
            )
            .unwrap();
            let tv = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&v_f16),
                &[slots, nkv * hd],
                DType::F16,
            )
            .unwrap();
            let trel = Tensor::from_f32(&ctx, &rel, &[rows, nh, ext]).unwrap();
            let tsinks = Tensor::from_f32(&ctx, &sinks, &[rows, nh]).unwrap();
            let tgate = Tensor::from_f32(&ctx, &gate, &[rows, nh, hd]).unwrap();
            let tqclip = Tensor::from_f32(&ctx, &q_clip, &[nh, hd]).unwrap();
            let part = Tensor::zeros(
                &ctx,
                &[rows, nh, ATTN_SPLIT_MAX_CHUNKS, 130],
                DType::F32,
            )
            .unwrap();
            let out_ref = Tensor::zeros(&ctx, &[rows, nh, hd], DType::F32).unwrap();
            let out_q32 = Tensor::zeros(&ctx, &[rows, nh, hd], DType::F32).unwrap();
            run(&ctx, |p| {
                attention_split_fused(
                    &ctx,
                    p,
                    &tq,
                    &tk,
                    &tv,
                    &trel,
                    &tsinks,
                    &part,
                    &out_ref,
                    Some(&tgate),
                    Some(&tqclip),
                    rows,
                    nh,
                    nkv,
                    pos0,
                    slots,
                    is_swa,
                    win,
                    ext,
                    100.0,
                    128,
                    0.1,
                )
                .unwrap();
                p.memory_barrier().unwrap();
                attention_mu_split(
                    &ctx,
                    p,
                    &tq,
                    &tk,
                    &tv,
                    &trel,
                    &tsinks,
                    &part,
                    &out_q32,
                    Some(&tgate),
                    Some(&tqclip),
                    rows,
                    nh,
                    nkv,
                    pos0,
                    slots,
                    is_swa,
                    win,
                    ext,
                    100.0,
                    128,
                    0.1,
                )
                .unwrap();
            });
            assert_close(
                &out_q32.to_f32().unwrap(),
                &out_ref.to_f32().unwrap(),
                2e-3,
                2e-3,
            );
        }
    }
}

#[test]
fn moe_grouped_sgemm_matches_cpu_across_tile_sizes() {
    let ctx = ctx();
    if ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x1256_E331);
    let (h, ff, ne, k_exp) = (256usize, 128usize, 4usize, 2usize);
    let (beta, lb) = (2.0f32, 0.0f32);
    // Build valid Q8_0 gate_up [ne, 2*ff, h] and Q2_0 down [ne, h, ff] weights.
    let gu_nblocks = ne * 2 * ff * (h / 32);
    let mut gu_raw = vec![0u8; gu_nblocks * 34];
    for b in 0..gu_nblocks {
        let d = half::f16::from_f32(rng.gen_range(0.005..0.02));
        gu_raw[b * 34..b * 34 + 2].copy_from_slice(&d.to_le_bytes());
        for j in 0..32 {
            gu_raw[b * 34 + 2 + j] = rng.gen_range(-64i8..=64i8) as u8;
        }
    }
    let dn_nblocks = ne * h * (ff / 64);
    let mut dn_raw = vec![0u8; dn_nblocks * 18];
    for b in 0..dn_nblocks {
        let d = half::f16::from_f32(rng.gen_range(0.01..0.04));
        dn_raw[b * 18..b * 18 + 2].copy_from_slice(&d.to_le_bytes());
        for j in 0..16 {
            dn_raw[b * 18 + 2 + j] = rng.r#gen();
        }
    }
    let mut gu_f32 = vec![0.0f32; ne * 2 * ff * h];
    let mut dn_f32 = vec![0.0f32; ne * h * ff];
    crate::gguf::dequantize(GgmlType::Q8_0, &gu_raw, &mut gu_f32).unwrap();
    crate::gguf::dequantize(GgmlType::Q2_0, &dn_raw, &mut dn_f32).unwrap();
    let w_gu =
        QWeight::from_bytes(&ctx, &gu_raw, GgmlType::Q8_0, h, ne * 2 * ff).unwrap();
    let w_dn = QWeight::from_bytes(&ctx, &dn_raw, GgmlType::Q2_0, ff, ne * h).unwrap();

    // Test both 32 routed pairs (<= 32: sg_expert_32) and 66 routed pairs (> 64: sg_tile_64 + sg_expert_32 tail).
    for rows in [16usize, 33usize] {
        let pairs = rows * k_exp;
        let x = f32s(&mut rng, rows * h, -1.0, 1.0);
        // Route all pairs of row r to expert 0 (and 1) so expert 0 gets 32 (rows=16) or 33 (rows=33) pairs,
        // and also test a 65-pair expert by routing both slots to expert 0 for rows=33.
        let exp_ids: Vec<u32> = if rows == 33 {
            vec![0u32; pairs]
        } else {
            (0..pairs).map(|i| (i % 2) as u32).collect()
        };
        let exp_w: Vec<f32> = (0..pairs).map(|_| rng.gen_range(0.2..0.8)).collect();
        let gu_sc = f32s(&mut rng, ne, 0.5, 1.5);
        let dn_sc = f32s(&mut rng, ne, 0.5, 1.5);

        let tx = Tensor::from_f32(&ctx, &x, &[rows, h]).unwrap();
        let tids = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&exp_ids),
            &[pairs],
            DType::U32,
        )
        .unwrap();
        let tw = Tensor::from_f32(&ctx, &exp_w, &[pairs]).unwrap();
        let t_gsc = Tensor::from_f32(&ctx, &gu_sc, &[ne]).unwrap();
        let t_dsc = Tensor::from_f32(&ctx, &dn_sc, &[ne]).unwrap();
        let t_pairs = Tensor::zeros(&ctx, &[pairs], DType::U32).unwrap();
        let max_tiles = pairs.div_ceil(64) + ne + 1;
        let t_tiles = Tensor::zeros(&ctx, &[3 * max_tiles], DType::U32).unwrap();
        let t_ntiles = Tensor::zeros(&ctx, &[12], DType::U32).unwrap();
        let t_situ = Tensor::zeros(&ctx, &[pairs, ff], DType::F32).unwrap();
        let t_down = Tensor::zeros(&ctx, &[pairs, h], DType::F32).unwrap();
        let t_out = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();

        run(&ctx, |p| {
            moe_grouped_sgemm(
                &ctx,
                p,
                &tx,
                &w_gu,
                Some(&t_gsc),
                &w_dn,
                Some(&t_dsc),
                &tids,
                &tw,
                &t_pairs,
                &t_tiles,
                &t_ntiles,
                &t_situ,
                &t_down,
                &t_out,
                rows,
                h,
                ff,
                ne,
                k_exp,
                beta,
                lb,
            )
            .unwrap();
        });
        let got = t_out.to_f32().unwrap();
        // CPU reference.
        let mut want = vec![0.0f32; rows * h];
        for r in 0..rows {
            let xr = &x[r * h..(r + 1) * h];
            for s in 0..k_exp {
                let rk = r * k_exp + s;
                let e = exp_ids[rk] as usize;
                let mut mid = vec![0.0f32; ff];
                for j in 0..ff {
                    let g: f32 = gu_f32[((e * 2 * ff + j) * h)..][..h]
                        .iter()
                        .zip(xr)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        * gu_sc[e];
                    let u: f32 = gu_f32[((e * 2 * ff + ff + j) * h)..][..h]
                        .iter()
                        .zip(xr)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        * gu_sc[e];
                    let act = beta * (g / beta).tanh() / (1.0 + (-g).exp());
                    mid[j] = act * u;
                }
                for o in 0..h {
                    let v: f32 = dn_f32[((e * h + o) * ff)..][..ff]
                        .iter()
                        .zip(&mid)
                        .map(|(a, b)| a * b)
                        .sum();
                    want[r * h + o] += exp_w[rk] * dn_sc[e] * v;
                }
            }
        }
        assert_close(&got, &want, 2e-2, 2e-2);
    }

    // Exact bit-for-bit tile-size parity: identical input rows routed to a single
    // expert must produce identical outputs whether placed in a 32-pair tile
    // (sg_tile_32 for Q8_0 gate_up, sg_expert_32 for Q2_0 down) or a 66-pair split
    // (sg_tile_64 + 2-pair tail). The 16x 0.5 + 16x 0.001 pattern distinguishes
    // 16-element vs 32-element FP16 widening.
    let mut x_pat = vec![0.0f32; h];
    for (c, value) in x_pat.iter_mut().enumerate() {
        *value = if (c % 32) < 16 { 0.5 } else { 0.001 };
    }
    let gu_sc_p = vec![1.0f32; ne];
    let dn_sc_p = vec![1.0f32; ne];
    let mut ref_row: Option<Vec<f32>> = None;
    for rows in [16usize, 33usize] {
        let pairs = rows * k_exp;
        let x: Vec<f32> = (0..rows).flat_map(|_| x_pat.iter().copied()).collect();
        let exp_ids = vec![0u32; pairs];
        let exp_w = vec![0.5f32; pairs];
        let tx = Tensor::from_f32(&ctx, &x, &[rows, h]).unwrap();
        let tids = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&exp_ids),
            &[pairs],
            DType::U32,
        )
        .unwrap();
        let tw = Tensor::from_f32(&ctx, &exp_w, &[pairs]).unwrap();
        let t_gsc = Tensor::from_f32(&ctx, &gu_sc_p, &[ne]).unwrap();
        let t_dsc = Tensor::from_f32(&ctx, &dn_sc_p, &[ne]).unwrap();
        let t_pairs = Tensor::zeros(&ctx, &[pairs], DType::U32).unwrap();
        let max_tiles = pairs.div_ceil(64) + ne + 1;
        let t_tiles = Tensor::zeros(&ctx, &[3 * max_tiles], DType::U32).unwrap();
        let t_ntiles = Tensor::zeros(&ctx, &[12], DType::U32).unwrap();
        let t_situ = Tensor::zeros(&ctx, &[pairs, ff], DType::F32).unwrap();
        let t_down = Tensor::zeros(&ctx, &[pairs, h], DType::F32).unwrap();
        let t_out = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();
        run(&ctx, |p| {
            moe_grouped_sgemm(
                &ctx,
                p,
                &tx,
                &w_gu,
                Some(&t_gsc),
                &w_dn,
                Some(&t_dsc),
                &tids,
                &tw,
                &t_pairs,
                &t_tiles,
                &t_ntiles,
                &t_situ,
                &t_down,
                &t_out,
                rows,
                h,
                ff,
                ne,
                k_exp,
                beta,
                lb,
            )
            .unwrap();
        });
        let got = t_out.to_f32().unwrap();
        let base = ref_row.get_or_insert_with(|| got[..h].to_vec());
        for r in 0..rows {
            assert_eq!(
                &got[r * h..(r + 1) * h],
                base.as_slice(),
                "rows={rows} row {r} must be bit-identical across 32-pair and 64-pair tiles"
            );
        }
    }
}

#[test]
#[cfg(target_os = "linux")]
fn moe_sgemm_register_experts_match_cpu_and_tile64_bit_exact() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x1240_0055);
    let types = [
        GgmlType::Iq2Xxs,
        GgmlType::Iq2S,
        GgmlType::Iq2Xs,
        GgmlType::Iq1S,
        GgmlType::Iq1M,
        GgmlType::Iq4Nl,
        GgmlType::Q2_0,
        GgmlType::Nvfp4,
        GgmlType::Mxfp4,
    ];
    let (h, n, ne) = (256usize, 133usize, 2usize);
    let make_qweight = |rng: &mut StdRng, ty: GgmlType| -> (Vec<f32>, QWeight) {
        let bpr = h / ty.block_values();
        let bb = ty.block_bytes();
        let mut raw = vec![0u8; ne * n * bpr * bb];
        for blk in raw.chunks_exact_mut(bb) {
            for b in blk.iter_mut() {
                *b = rng.r#gen();
            }
            match ty {
                GgmlType::Nvfp4 => {
                    for s in &mut blk[0..4] {
                        *s = rng.gen_range(0x18u8..=0x38u8);
                    }
                }
                GgmlType::Mxfp4 => {
                    blk[0] = rng.gen_range(120u8..=125u8);
                }
                GgmlType::Iq1M => {
                    let d =
                        half::f16::from_f32(rng.gen_range(0.002f32..0.01)).to_bits();
                    for s in 0..4 {
                        let nib = ((d >> (4 * s)) & 0xf) as u8;
                        blk[48 + 2 * s + 1] = (blk[48 + 2 * s + 1] & 0x0f) | (nib << 4);
                    }
                }
                _ => {
                    let d =
                        half::f16::from_f32(rng.gen_range(0.002f32..0.01)).to_bits();
                    blk[0] = (d & 0xff) as u8;
                    blk[1] = (d >> 8) as u8;
                }
            }
        }
        let mut f32_w = vec![0.0f32; ne * n * h];
        crate::gguf::dequantize(ty, &raw, &mut f32_w).unwrap();
        let qw = QWeight::from_bytes(&ctx, &raw, ty, h, ne * n).unwrap();
        (f32_w, qw)
    };

    // Exercises sg_expert_16 (5 and 13 rows), sg_expert_32 (23 rows), and
    // sg_tile_64 + 2-row sg_expert_16 tail (66 rows), with partial N = 133.
    let tile_counts = [5usize, 13, 23, 66];
    let x_one = f32s(&mut rng, h, -1.0, 1.0);
    for ty in types {
        let (w_f32, qw) = make_qweight(&mut rng, ty);
        let mut cpu_row = vec![0.0f32; n];
        for o in 0..n {
            cpu_row[o] = w_f32[o * h..(o + 1) * h]
                .iter()
                .zip(&x_one)
                .map(|(&a, &b)| a * b)
                .sum();
        }
        let mut ref_row: Option<Vec<f32>> = None;
        for &rows in &tile_counts {
            let x: Vec<f32> = (0..rows).flat_map(|_| x_one.iter().copied()).collect();
            let ids = vec![0u32; rows];
            let tx = Tensor::from_f32(&ctx, &x, &[rows, h]).unwrap();
            let tids = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&ids),
                &[rows],
                DType::U32,
            )
            .unwrap();
            let max_tiles = rows.div_ceil(64) + ne + 1;
            let t_pairs = Tensor::zeros(&ctx, &[rows], DType::U32).unwrap();
            let t_tiles = Tensor::zeros(&ctx, &[3 * max_tiles], DType::U32).unwrap();
            let t_ntiles = Tensor::zeros(&ctx, &[12], DType::U32).unwrap();
            let t_out = Tensor::zeros(&ctx, &[rows, n], DType::F32).unwrap();
            run(&ctx, |p| {
                let g =
                    ctx.pipeline("glm53_moe_group", SOURCE, MslVersion::V3_1).unwrap();
                p.dispatch_at(
                    &g,
                    &[
                        tids.binding(),
                        t_pairs.binding(),
                        t_tiles.binding(),
                        t_ntiles.binding(),
                    ],
                    &[&u32_bytes(rows), &u32_bytes(ne), &u32_bytes(64)],
                    Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (1024, 1, 1) },
                )
                .unwrap();
                p.memory_barrier().unwrap();
                let s = ctx
                    .pipeline(sgemm_moe_name(ty).unwrap(), SOURCE, MslVersion::V3_1)
                    .unwrap();
                p.dispatch_at(
                    &s,
                    &[
                        tx.binding(),
                        qw.t.binding(),
                        t_out.binding(),
                        t_pairs.binding(),
                        t_tiles.binding(),
                        t_ntiles.binding(),
                    ],
                    &[
                        &u32_bytes(n),
                        &u32_bytes(h),
                        &u32_bytes(qw.row_bytes),
                        &u32_bytes(0),
                    ],
                    Grid::Threadgroups {
                        groups: (n.div_ceil(128), max_tiles, 1),
                        threadgroup: (256, 1, 1),
                    },
                )
                .unwrap();
            });
            let got = t_out.to_f32().unwrap();
            assert_close(&got[..n], &cpu_row, 2e-2, 2e-2);
            let base = ref_row.get_or_insert_with(|| got[..n].to_vec());
            for r in 0..rows {
                assert_eq!(
                    &got[r * n..(r + 1) * n],
                    base.as_slice(),
                    "{ty:?} rows={rows} row={r} must match bit-for-bit across tile sizes"
                );
            }
        }
    }

    // Mixed overflow & finite large-weight recovery:
    // - Column 0 has Q2_0 d=1.0 and all codes=3 (w=+2.0) with x=30000.0 so a single
    //   32-element step sums to 1_920_000 (guaranteed FP16 overflow > 65504).
    // - Column 4 (same 32-lane register subgroup, different 4-column quad) has
    //   d=0.333251953125 and one code=2 (w=0.333251953125), rest code=1 (w=0.0):
    //   stays on FP16 path (10000.0) and must match bit-for-bit across sg_expert_16
    //   (rows=9), sg_expert_32 (rows=20), and sg_tile_64 (rows=66).
    // - Column 8 has d=40000.0, one code=3 (w=80000.0 > FP16 max), rest code=1 (w=0),
    //   exercised separately with x=1.0 to verify F32 weight recovery in sg_expert_16/32.
    let bpr = h / GgmlType::Q2_0.block_values();
    let bb = GgmlType::Q2_0.block_bytes();
    let mut raw_ovf = vec![0u8; ne * n * bpr * bb];
    for blk in raw_ovf.chunks_exact_mut(bb) {
        let d0 = half::f16::from_f32(0.0).to_bits();
        blk[0] = (d0 & 0xff) as u8;
        blk[1] = (d0 >> 8) as u8;
        blk[2..18].fill(0x55); // all codes = 1 -> w = 0
    }
    // Column 0: d=1.0, all codes = 3 (0xff -> w = +2.0) in block 0.
    {
        let blk = &mut raw_ovf[0..bb];
        let d = half::f16::from_f32(1.0).to_bits();
        blk[0] = (d & 0xff) as u8;
        blk[1] = (d >> 8) as u8;
        blk[2..18].fill(0xff);
    }
    // Column 4: d=0.333251953125, element 0 has code = 2 (w = d), rest code = 1 (w = 0).
    {
        let off = 4 * bpr * bb;
        let blk = &mut raw_ovf[off..off + bb];
        let d = half::f16::from_f32(0.333_251_95).to_bits();
        blk[0] = (d & 0xff) as u8;
        blk[1] = (d >> 8) as u8;
        blk[2] = 0x56; // element 0 = code 2 (+1), elements 1..3 = code 1 (0)
    }
    let mut w_ovf_f32 = vec![0.0f32; ne * n * h];
    crate::gguf::dequantize(GgmlType::Q2_0, &raw_ovf, &mut w_ovf_f32).unwrap();
    let qw_ovf =
        QWeight::from_bytes(&ctx, &raw_ovf, GgmlType::Q2_0, h, ne * n).unwrap();
    let x_big = vec![30000.0f32; h];
    let mut want_big = vec![0.0f32; n];
    for o in 0..n {
        want_big[o] = w_ovf_f32[o * h..(o + 1) * h]
            .iter()
            .zip(&x_big)
            .map(|(&a, &b)| a * b)
            .sum();
    }
    let mut col4_ref: Option<u32> = None;
    for rows in [9usize, 20, 66] {
        let x: Vec<f32> = (0..rows).flat_map(|_| x_big.iter().copied()).collect();
        let ids = vec![0u32; rows];
        let tx = Tensor::from_f32(&ctx, &x, &[rows, h]).unwrap();
        let tids =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[rows], DType::U32)
                .unwrap();
        let max_tiles = rows.div_ceil(64) + ne + 1;
        let t_pairs = Tensor::zeros(&ctx, &[rows], DType::U32).unwrap();
        let t_tiles = Tensor::zeros(&ctx, &[3 * max_tiles], DType::U32).unwrap();
        let t_ntiles = Tensor::zeros(&ctx, &[12], DType::U32).unwrap();
        let t_out = Tensor::zeros(&ctx, &[rows, n], DType::F32).unwrap();
        run(&ctx, |p| {
            let g = ctx.pipeline("glm53_moe_group", SOURCE, MslVersion::V3_1).unwrap();
            p.dispatch_at(
                &g,
                &[
                    tids.binding(),
                    t_pairs.binding(),
                    t_tiles.binding(),
                    t_ntiles.binding(),
                ],
                &[&u32_bytes(rows), &u32_bytes(ne), &u32_bytes(64)],
                Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (1024, 1, 1) },
            )
            .unwrap();
            p.memory_barrier().unwrap();
            let s = ctx
                .pipeline(
                    sgemm_moe_name(GgmlType::Q2_0).unwrap(),
                    SOURCE,
                    MslVersion::V3_1,
                )
                .unwrap();
            p.dispatch_at(
                &s,
                &[
                    tx.binding(),
                    qw_ovf.t.binding(),
                    t_out.binding(),
                    t_pairs.binding(),
                    t_tiles.binding(),
                    t_ntiles.binding(),
                ],
                &[
                    &u32_bytes(n),
                    &u32_bytes(h),
                    &u32_bytes(qw_ovf.row_bytes),
                    &u32_bytes(0),
                ],
                Grid::Threadgroups {
                    groups: (n.div_ceil(128), max_tiles, 1),
                    threadgroup: (256, 1, 1),
                },
            )
            .unwrap();
        });
        let got = t_out.to_f32().unwrap();
        for &v in &got {
            assert!(v.is_finite(), "overflow fallback produced non-finite output {v}");
        }
        assert_close(&got[..n], &want_big, 4.0, 5e-3);
        let c4 = got[4].to_bits();
        let expected_c4 = *col4_ref.get_or_insert(c4);
        assert_eq!(
            c4, expected_c4,
            "rows={rows}: non-overflowing col 4 must match bit-for-bit across tile sizes"
        );
    }

    // Row-half overflow isolation: deterministic pair order [0..rows] where rows 0..8
    // have x[0] = 1.0001 (rest 0) and rows 8.. overflow FP16 (x[0..32] = 30000.0) on
    // col 0 (w = +2.0). Row 0 must stay on the FP16 path (2.0) identically across
    // sg_expert_16 (12), sg_expert_32 (20), and sg_tile_64 (66), while row 8 recovers
    // finite 1_920_000.0.
    let mut row0_ref: Option<u32> = None;
    for rows in [12usize, 20, 66] {
        let mut x = vec![0.0f32; rows * h];
        for r in 0..8 {
            x[r * h] = 1.0001;
        }
        for r in 8..rows {
            x[r * h..r * h + 32].fill(30000.0);
        }
        let pairs_vec: Vec<u32> = (0..rows as u32).collect();
        let mut tiles_vec: Vec<u32> = Vec::new();
        let mut s_off = 0usize;
        while s_off < rows {
            let take = (rows - s_off).min(64);
            tiles_vec.extend_from_slice(&[0u32, s_off as u32, take as u32]);
            s_off += take;
        }
        let n_tiles = tiles_vec.len() / 3;
        let tx = Tensor::from_f32(&ctx, &x, &[rows, h]).unwrap();
        let t_pairs = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&pairs_vec),
            &[rows],
            DType::U32,
        )
        .unwrap();
        let t_tiles = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&tiles_vec),
            &[tiles_vec.len()],
            DType::U32,
        )
        .unwrap();
        let t_ntiles = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&[n_tiles as u32]),
            &[1],
            DType::U32,
        )
        .unwrap();
        let t_out = Tensor::zeros(&ctx, &[rows, n], DType::F32).unwrap();
        run(&ctx, |p| {
            let s = ctx
                .pipeline(
                    sgemm_moe_name(GgmlType::Q2_0).unwrap(),
                    SOURCE,
                    MslVersion::V3_1,
                )
                .unwrap();
            p.dispatch_at(
                &s,
                &[
                    tx.binding(),
                    qw_ovf.t.binding(),
                    t_out.binding(),
                    t_pairs.binding(),
                    t_tiles.binding(),
                    t_ntiles.binding(),
                ],
                &[
                    &u32_bytes(n),
                    &u32_bytes(h),
                    &u32_bytes(qw_ovf.row_bytes),
                    &u32_bytes(0),
                ],
                Grid::Threadgroups {
                    groups: (n.div_ceil(128), n_tiles, 1),
                    threadgroup: (256, 1, 1),
                },
            )
            .unwrap();
        });
        let got = t_out.to_f32().unwrap();
        let r0 = got[0].to_bits();
        let expected_r0 = *row0_ref.get_or_insert(r0);
        assert_eq!(
            r0, expected_r0,
            "rows={rows}: row 0 col 0 must stay on FP16 path bit-identically across tile sizes"
        );
        assert_eq!(
            r0,
            2.0f32.to_bits(),
            "rows={rows}: row 0 col 0 must take FP16 path (2.0), got {}",
            got[0]
        );
        assert!(
            got[8 * n].is_finite() && (got[8 * n] - 1_920_000.0).abs() <= 4.0,
            "rows={rows}: expected finite 1920000.0 at row 8 col 0, got {}",
            got[8 * n]
        );
    }

    // Large finite weight (> FP16 max 65504): Q2_0 d=40000, code=3 -> w=80000.0, x=1.0,
    // verified across sg_expert_16 (5), sg_expert_32 (20), and sg_tile_64 (66).
    let mut raw_huge = vec![0u8; ne * n * bpr * bb];
    for blk in raw_huge.chunks_exact_mut(bb) {
        blk[2..18].fill(0x55);
    }
    {
        let blk = &mut raw_huge[0..bb];
        let d = half::f16::from_f32(40000.0).to_bits();
        blk[0] = (d & 0xff) as u8;
        blk[1] = (d >> 8) as u8;
        blk[2] = 0x57; // element 0 = code 3 (+2 -> 80000.0), elements 1..3 = code 1 (0)
    }
    let qw_huge =
        QWeight::from_bytes(&ctx, &raw_huge, GgmlType::Q2_0, h, ne * n).unwrap();
    let x_one_f = vec![1.0f32; h];
    for rows in [5usize, 20, 66] {
        let x: Vec<f32> = (0..rows).flat_map(|_| x_one_f.iter().copied()).collect();
        let ids = vec![0u32; rows];
        let tx = Tensor::from_f32(&ctx, &x, &[rows, h]).unwrap();
        let tids =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[rows], DType::U32)
                .unwrap();
        let max_tiles = rows.div_ceil(64) + ne + 1;
        let t_pairs = Tensor::zeros(&ctx, &[rows], DType::U32).unwrap();
        let t_tiles = Tensor::zeros(&ctx, &[3 * max_tiles], DType::U32).unwrap();
        let t_ntiles = Tensor::zeros(&ctx, &[12], DType::U32).unwrap();
        let t_out = Tensor::zeros(&ctx, &[rows, n], DType::F32).unwrap();
        run(&ctx, |p| {
            let g = ctx.pipeline("glm53_moe_group", SOURCE, MslVersion::V3_1).unwrap();
            p.dispatch_at(
                &g,
                &[
                    tids.binding(),
                    t_pairs.binding(),
                    t_tiles.binding(),
                    t_ntiles.binding(),
                ],
                &[&u32_bytes(rows), &u32_bytes(ne), &u32_bytes(64)],
                Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (1024, 1, 1) },
            )
            .unwrap();
            p.memory_barrier().unwrap();
            let s = ctx
                .pipeline(
                    sgemm_moe_name(GgmlType::Q2_0).unwrap(),
                    SOURCE,
                    MslVersion::V3_1,
                )
                .unwrap();
            p.dispatch_at(
                &s,
                &[
                    tx.binding(),
                    qw_huge.t.binding(),
                    t_out.binding(),
                    t_pairs.binding(),
                    t_tiles.binding(),
                    t_ntiles.binding(),
                ],
                &[
                    &u32_bytes(n),
                    &u32_bytes(h),
                    &u32_bytes(qw_huge.row_bytes),
                    &u32_bytes(0),
                ],
                Grid::Threadgroups {
                    groups: (n.div_ceil(128), max_tiles, 1),
                    threadgroup: (256, 1, 1),
                },
            )
            .unwrap();
        });
        let got = t_out.to_f32().unwrap();
        assert!(
            got[0].is_finite() && (got[0] - 80000.0).abs() <= 1.0,
            "rows={rows}: expected finite 80000.0, got {}",
            got[0]
        );
    }
}
#[test]
fn moe_iq2_iq1_q2_0_fused_and_m4_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x1240_0007);
    let make_qweight = |rng: &mut StdRng,
                        ty: GgmlType,
                        cols: usize,
                        rows: usize|
     -> (Vec<u8>, Vec<f32>, QWeight) {
        let bpr = cols / ty.block_values();
        let bb = ty.block_bytes();
        let mut raw = vec![0u8; rows * bpr * bb];
        for blk in raw.chunks_exact_mut(bb) {
            for b in blk.iter_mut() {
                *b = rng.r#gen();
            }
            let d = half::f16::from_f32(rng.gen_range(0.002f32..0.01)).to_bits();
            if ty == GgmlType::Iq1M {
                for s in 0..4 {
                    let nib = ((d >> (4 * s)) & 0xf) as u8;
                    blk[48 + 2 * s + 1] = (blk[48 + 2 * s + 1] & 0x0f) | (nib << 4);
                }
            } else {
                blk[0] = (d & 0xff) as u8;
                blk[1] = (d >> 8) as u8;
            }
        }
        let mut f32_w = vec![0.0f32; rows * cols];
        dequantize(ty, &raw, &mut f32_w).unwrap();
        let qw = QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap();
        (raw, f32_w, qw)
    };

    // 1. IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S gate_up_situ and gu_m4 across normal,
    //    large (> 128), and tiny (< 1e-3) activations, with partial ff = 37 and
    //    tiles hitting cnt = 1, 2, 3, 4, and 5.
    let (rows, n_exp, k_exp, h, ff) = (6usize, 8usize, 4usize, 256usize, 37usize);
    let rows_k = rows * k_exp;
    let mut ids = Vec::with_capacity(rows_k);
    for r in 0..rows {
        let e = match r {
            0 => [0u32, 1, 2, 3], // e0:5, e1:4, e2:3, e3:2, e4..6:3, e7:1
            1 => [0, 1, 2, 4],
            2 => [0, 1, 2, 5],
            3 => [0, 1, 3, 6],
            4 => [0, 4, 5, 6],
            _ => [7, 4, 5, 6],
        };
        ids.extend_from_slice(&e);
    }
    let gu_sc = f32s(&mut rng, n_exp, 0.5, 1.5);
    let tids =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[rows_k], DType::U32)
            .unwrap();
    let tgu_sc = Tensor::from_f32(&ctx, &gu_sc, &[n_exp]).unwrap();
    let sorted_rk = Tensor::zeros(&ctx, &[rows_k], DType::U32).unwrap();
    let tiles = Tensor::zeros(&ctx, &[rows_k * 4], DType::U32).unwrap();
    let n_tiles = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();
    let max_tiles = rows_k;

    for ty in [
        GgmlType::Iq2Xxs,
        GgmlType::Iq2Xs,
        GgmlType::Iq2S,
        GgmlType::Iq1S,
        GgmlType::Iq1M,
    ] {
        let (_raw, gu_f32, q_gu) = make_qweight(&mut rng, ty, h, n_exp * 2 * ff);
        for (scale, atol, rtol) in
            [(1.0f32, 1e-3f32, 1e-3f32), (200.0, 2e-2, 1e-3), (5e-5, 1e-9, 1e-3)]
        {
            let x = f32s(&mut rng, rows * h, -scale, scale);
            let tx = Tensor::from_f32(&ctx, &x, &[rows, h]).unwrap();
            let f_situ = Tensor::zeros(&ctx, &[rows_k, ff], DType::F32).unwrap();
            let g_situ = Tensor::zeros(&ctx, &[rows_k, ff], DType::F32).unwrap();
            run(&ctx, |p| {
                moe_gate_up_situ(
                    &ctx,
                    p,
                    &tx,
                    &q_gu,
                    &tids,
                    Some(&tgu_sc),
                    &f_situ,
                    rows_k,
                    ff,
                    k_exp,
                    4.0,
                    25.0,
                )
                .unwrap();
                moe_bucket(&ctx, p, &tids, &sorted_rk, &tiles, &n_tiles, rows_k, n_exp)
                    .unwrap();
                p.memory_barrier().unwrap();
                moe_gu_m4(
                    &ctx,
                    p,
                    &tx,
                    &q_gu,
                    &sorted_rk,
                    &tiles,
                    &n_tiles,
                    Some(&tgu_sc),
                    &g_situ,
                    max_tiles,
                    ff,
                    k_exp,
                    4.0,
                    25.0,
                )
                .unwrap();
            });
            let mut want = vec![0.0f32; rows_k * ff];
            for rk in 0..rows_k {
                let xr = &x[(rk / k_exp) * h..(rk / k_exp + 1) * h];
                let e = ids[rk] as usize;
                for j in 0..ff {
                    let g: f32 = gu_f32[((e * 2 * ff + j) * h)..][..h]
                        .iter()
                        .zip(xr)
                        .map(|(&a, &b)| a * b)
                        .sum::<f32>()
                        * gu_sc[e];
                    let u: f32 = gu_f32[((e * 2 * ff + ff + j) * h)..][..h]
                        .iter()
                        .zip(xr)
                        .map(|(&a, &b)| a * b)
                        .sum::<f32>()
                        * gu_sc[e];
                    want[rk * ff + j] = cref::situ(g, u, 4.0, 25.0);
                }
            }
            assert_close(&f_situ.to_f32().unwrap(), &want, atol, rtol);
            assert_close(&g_situ.to_f32().unwrap(), &want, atol, rtol);
        }
    }

    // 2. Q2_0 down_sum (K_exp = 8 and K_exp = 4) and down_m4 (partial H = 69,
    //    cnt = 1..5, normal / > 256 / < 1e-3 activations).
    let (dn_h, dn_k, dn_exp) = (69usize, 192usize, 10usize);
    let (_raw, dn_f32, q_dn) =
        make_qweight(&mut rng, GgmlType::Q2_0, dn_k, dn_exp * dn_h);
    let dn_sc = f32s(&mut rng, dn_exp, 0.5, 1.5);
    let tdn_sc = Tensor::from_f32(&ctx, &dn_sc, &[dn_exp]).unwrap();
    for dk in [8usize, 4usize] {
        let dr = 6usize;
        let drk = dr * dk;
        let mut dids = Vec::with_capacity(drk);
        let mut dw = Vec::with_capacity(drk);
        for r in 0..dr {
            for k in 0..dk {
                // Ensure expert 0 gets 6 rows (cnt > 4), expert 1 gets 4, etc.
                let e = if k == 0 {
                    0
                } else if k == 1 && r < 4 {
                    1
                } else {
                    ((r + k) % dn_exp) as u32
                };
                dids.push(e);
                dw.push(rng.gen_range(0.1f32..1.0));
            }
        }
        let tdids =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&dids), &[drk], DType::U32)
                .unwrap();
        let tdw = Tensor::from_f32(&ctx, &dw, &[drk]).unwrap();
        let d_sorted = Tensor::zeros(&ctx, &[drk], DType::U32).unwrap();
        let d_tiles = Tensor::zeros(&ctx, &[drk * 4], DType::U32).unwrap();
        let d_ntiles = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();

        for (scale, atol, rtol) in
            [(1.0f32, 1e-3f32, 1e-3f32), (300.0, 5e-1, 1e-3), (5e-5, 1e-8, 1e-3)]
        {
            let x = f32s(&mut rng, drk * dn_k, -scale, scale);
            let tx = Tensor::from_f32(&ctx, &x, &[drk, dn_k]).unwrap();
            let f_out = Tensor::zeros(&ctx, &[dr, dn_h], DType::F32).unwrap();
            let m4_down = Tensor::zeros(&ctx, &[drk, dn_h], DType::F32).unwrap();
            let m4_out = Tensor::zeros(&ctx, &[dr, dn_h], DType::F32).unwrap();
            run(&ctx, |p| {
                moe_down_sum(
                    &ctx,
                    p,
                    &tx,
                    &q_dn,
                    &tdids,
                    &tdw,
                    Some(&tdn_sc),
                    &f_out,
                    dr,
                    dk,
                    dn_h,
                )
                .unwrap();
                moe_bucket(
                    &ctx, p, &tdids, &d_sorted, &d_tiles, &d_ntiles, drk, dn_exp,
                )
                .unwrap();
                p.memory_barrier().unwrap();
                moe_down_m4(
                    &ctx, p, &tx, &q_dn, &d_sorted, &d_tiles, &d_ntiles, &m4_down, drk,
                    dn_h,
                )
                .unwrap();
                p.memory_barrier().unwrap();
                moe_sum(
                    &ctx,
                    p,
                    &m4_down,
                    &tdids,
                    &tdw,
                    Some(&tdn_sc),
                    &m4_out,
                    dr,
                    dk,
                    dn_h,
                )
                .unwrap();
            });
            let mut want = vec![0.0f32; dr * dn_h];
            for r in 0..dr {
                for k in 0..dk {
                    let rk = r * dk + k;
                    let e = dids[rk] as usize;
                    let w_eff = dw[rk] * dn_sc[e];
                    let xr = &x[rk * dn_k..(rk + 1) * dn_k];
                    for o in 0..dn_h {
                        let v: f32 = dn_f32[((e * dn_h + o) * dn_k)..][..dn_k]
                            .iter()
                            .zip(xr)
                            .map(|(&a, &b)| a * b)
                            .sum();
                        want[r * dn_h + o] += w_eff * v;
                    }
                }
            }
            assert_close(&f_out.to_f32().unwrap(), &want, atol, rtol);
            assert_close(&m4_out.to_f32().unwrap(), &want, atol, rtol);
        }
    }
}

/// Decode at Inkling 2 Mini expert depths (gate/up over `H = 2304`, down
/// over `ff = 1152`, eight experts a token): IQ2_XS and IQ2_S gate/up with
/// SiTU and the Q2_0 down projection with its weighted sum, against CPU f32
/// dot products of the dequantized weights. Channel counts that do not fill
/// a workgroup (72 gate/up channels, 333 down rows) cover the tails.
#[test]
fn moe_iq2_gate_up_and_q2_0_down_decode_match_cpu_at_mini_depths() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x2304_1152);
    let (h, ff, n_exp, k_exp) = (2304usize, 72usize, 8usize, 8usize);
    let ids: Vec<u32> = vec![3, 0, 7, 5, 1, 6, 2, 4];
    let tids =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[k_exp], DType::U32)
            .unwrap();
    let sc = f32s(&mut rng, n_exp, 0.5, 1.5);
    let tsc = Tensor::from_f32(&ctx, &sc, &[n_exp]).unwrap();
    let dot = |w: &[f32], row: usize, x: &[f32]| -> f32 {
        w[row * x.len()..][..x.len()].iter().zip(x).map(|(a, b)| a * b).sum()
    };
    let x = f32s(&mut rng, h, -1.0, 1.0);
    let tx = Tensor::from_f32(&ctx, &x, &[1, h]).unwrap();
    for ty in [GgmlType::Iq2Xs, GgmlType::Iq2S] {
        let raw = random_moe_m8_blocks(&mut rng, ty, n_exp * 2 * ff * h);
        let mut cpu = vec![0.0; n_exp * 2 * ff * h];
        dequantize(ty, &raw, &mut cpu).unwrap();
        let gu = QWeight::from_bytes(&ctx, &raw, ty, h, n_exp * 2 * ff).unwrap();
        let out = Tensor::zeros(&ctx, &[k_exp, ff], DType::F32).unwrap();
        run(&ctx, |p| {
            moe_gate_up_situ(
                &ctx,
                p,
                &tx,
                &gu,
                &tids,
                Some(&tsc),
                &out,
                k_exp,
                ff,
                k_exp,
                4.0,
                25.0,
            )
            .unwrap()
        });
        let mut want = vec![0.0f32; k_exp * ff];
        for (k, &e) in ids.iter().enumerate() {
            let e = e as usize;
            for j in 0..ff {
                let g = dot(&cpu, e * 2 * ff + j, &x) * sc[e];
                let u = dot(&cpu, e * 2 * ff + ff + j, &x) * sc[e];
                want[k * ff + j] = cref::situ(g, u, 4.0, 25.0);
            }
        }
        assert_close(&out.to_f32().unwrap(), &want, 1e-3, 1e-3);
    }

    let (h, kk) = (333usize, 1152usize);
    let raw = random_moe_m8_blocks(&mut rng, GgmlType::Q2_0, n_exp * h * kk);
    let mut cpu = vec![0.0; n_exp * h * kk];
    dequantize(GgmlType::Q2_0, &raw, &mut cpu).unwrap();
    let dn = QWeight::from_bytes(&ctx, &raw, GgmlType::Q2_0, kk, n_exp * h).unwrap();
    let mid = f32s(&mut rng, k_exp * kk, -1.0, 1.0);
    let tmid = Tensor::from_f32(&ctx, &mid, &[k_exp, kk]).unwrap();
    let w = f32s(&mut rng, k_exp, 0.1, 1.0);
    let tw = Tensor::from_f32(&ctx, &w, &[k_exp]).unwrap();
    let out = Tensor::zeros(&ctx, &[1, h], DType::F32).unwrap();
    run(&ctx, |p| {
        moe_down_sum(&ctx, p, &tmid, &dn, &tids, &tw, Some(&tsc), &out, 1, k_exp, h)
            .unwrap()
    });
    let want: Vec<f32> = (0..h)
        .map(|o| {
            ids.iter()
                .enumerate()
                .map(|(k, &e)| {
                    let e = e as usize;
                    w[k] * sc[e] * dot(&cpu, e * h + o, &mid[k * kk..][..kk])
                })
                .sum()
        })
        .collect();
    assert_close(&out.to_f32().unwrap(), &want, 1e-3, 1e-3);
}

fn random_moe_m8_blocks(rng: &mut StdRng, ty: GgmlType, values: usize) -> Vec<u8> {
    let nb = values / ty.block_values();
    let bb = ty.block_bytes();
    let mut b: Vec<u8> = (0..nb * bb).map(|_| rng.r#gen()).collect();
    let put_f16 = |blk: &mut [u8], off: usize, v: f32| {
        blk[off..off + 2]
            .copy_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
    };
    for blk in b.chunks_exact_mut(bb) {
        match ty {
            GgmlType::Q8_0 => put_f16(blk, 0, rng.gen_range(0.001..0.02)),
            GgmlType::Q4K | GgmlType::Q5K => {
                put_f16(blk, 0, rng.gen_range(0.001..0.01));
                put_f16(blk, 2, rng.gen_range(0.001..0.01));
            }
            GgmlType::Q6K => put_f16(blk, 208, rng.gen_range(0.0001..0.001)),
            GgmlType::Iq4Nl
            | GgmlType::Iq2Xxs
            | GgmlType::Iq2S
            | GgmlType::Iq2Xs
            | GgmlType::Iq1S
            | GgmlType::Q2_0 => put_f16(blk, 0, rng.gen_range(0.001..0.01)),
            // Group scales of up to 31 (IQ4_XS) and 7.75 (IQ3_XXS) come on top.
            GgmlType::Iq4Xs => put_f16(blk, 0, rng.gen_range(0.0002..0.002)),
            GgmlType::Iq3Xxs => put_f16(blk, 0, rng.gen_range(0.0001..0.001)),
            GgmlType::Iq1M => {
                let d_bits = half::f16::from_f32(rng.gen_range(0.001..0.01)).to_bits();
                for s in 0..4 {
                    let nib = ((d_bits >> (4 * s)) & 0xf) as u8;
                    blk[48 + 2 * s + 1] = (blk[48 + 2 * s + 1] & 0x0f) | (nib << 4);
                }
            }
            GgmlType::Mxfp4 => blk[0] = rng.gen_range(118..124),
            GgmlType::Nvfp4 => {
                for byte in &mut blk[..4] {
                    *byte = rng.gen_range(16..64);
                }
            }
            GgmlType::Bf16 => {
                let v = half::bf16::from_f32(rng.gen_range(-0.1..0.1));
                blk.copy_from_slice(&v.to_bits().to_le_bytes());
            }
            _ => unreachable!(),
        }
    }
    b
}

#[test]
fn moe_grouped_sgemm_m8_matches_cpu_for_32_and_64_row_tiles() {
    let ctx = ctx();
    if ctx.matrix_units() || !ctx.matrix8_f16() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x1288_4032);
    let (ne, k_exp) = (4usize, 2usize);
    let (beta, lb) = (2.0f32, 0.0f32);
    // Exercises partial N % 128 != 0 (down output H = 320 / 576), both 32-row
    // tiles and 64-row fallback chunking (66 routed pairs to expert 0), and all
    // 15 supported sgemm_moe_*_m8 quant types.
    for (gu_ty, dn_ty, h, ff) in [
        (GgmlType::Nvfp4, GgmlType::Nvfp4, 320usize, 128usize),
        (GgmlType::Mxfp4, GgmlType::Q8_0, 320, 128),
        (GgmlType::Q4K, GgmlType::Bf16, 512, 256),
        (GgmlType::Q5K, GgmlType::Q6K, 512, 256),
        (GgmlType::Iq4Nl, GgmlType::Bf16, 320, 128),
        (GgmlType::Iq2Xxs, GgmlType::Iq2S, 512, 256),
        (GgmlType::Iq2Xs, GgmlType::Iq1S, 512, 256),
        (GgmlType::Iq3Xxs, GgmlType::Iq3Xxs, 512, 256),
        (GgmlType::Iq1M, GgmlType::Q2_0, 512, 192),
        (GgmlType::Iq1M, GgmlType::Iq1M, 512, 256),
        (GgmlType::Q2_0, GgmlType::Q2_0, 320, 128),
    ] {
        let gu_raw = random_moe_m8_blocks(&mut rng, gu_ty, ne * 2 * ff * h);
        let dn_raw = random_moe_m8_blocks(&mut rng, dn_ty, ne * h * ff);
        let mut gu_f32 = vec![0.0f32; ne * 2 * ff * h];
        let mut dn_f32 = vec![0.0f32; ne * h * ff];
        dequantize(gu_ty, &gu_raw, &mut gu_f32).unwrap();
        dequantize(dn_ty, &dn_raw, &mut dn_f32).unwrap();
        let w_gu = QWeight::from_bytes(&ctx, &gu_raw, gu_ty, h, ne * 2 * ff).unwrap();
        let w_dn = QWeight::from_bytes(&ctx, &dn_raw, dn_ty, ff, ne * h).unwrap();

        for (rows, small_tiles_buf) in [(16usize, false), (33, false), (33, true)] {
            let pairs = rows * k_exp;
            let x = f32s(&mut rng, rows * h, -0.5, 0.5);
            let exp_ids: Vec<u32> = if rows == 33 {
                vec![0u32; pairs]
            } else {
                (0..pairs).map(|i| (i % 2) as u32).collect()
            };
            let exp_w: Vec<f32> = (0..pairs).map(|_| rng.gen_range(0.2..0.8)).collect();
            let gu_sc = f32s(&mut rng, ne, 0.5, 1.5);
            let dn_sc = f32s(&mut rng, ne, 0.5, 1.5);

            let tx = Tensor::from_f32(&ctx, &x, &[rows, h]).unwrap();
            let tids = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&exp_ids),
                &[pairs],
                DType::U32,
            )
            .unwrap();
            let tw = Tensor::from_f32(&ctx, &exp_w, &[pairs]).unwrap();
            let t_gsc = Tensor::from_f32(&ctx, &gu_sc, &[ne]).unwrap();
            let t_dsc = Tensor::from_f32(&ctx, &dn_sc, &[ne]).unwrap();
            let t_pairs = Tensor::zeros(&ctx, &[pairs], DType::U32).unwrap();
            let max_tiles = if small_tiles_buf {
                pairs.div_ceil(64) + ne
            } else {
                pairs.div_ceil(32) + ne + 1
            };
            let t_tiles = Tensor::zeros(&ctx, &[3 * max_tiles], DType::U32).unwrap();
            let t_ntiles = Tensor::zeros(&ctx, &[12], DType::U32).unwrap();
            let t_situ = Tensor::zeros(&ctx, &[pairs, ff], DType::F32).unwrap();
            let t_down = Tensor::zeros(&ctx, &[pairs, h], DType::F32).unwrap();
            let t_out = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();

            run(&ctx, |p| {
                moe_grouped_sgemm(
                    &ctx,
                    p,
                    &tx,
                    &w_gu,
                    Some(&t_gsc),
                    &w_dn,
                    Some(&t_dsc),
                    &tids,
                    &tw,
                    &t_pairs,
                    &t_tiles,
                    &t_ntiles,
                    &t_situ,
                    &t_down,
                    &t_out,
                    rows,
                    h,
                    ff,
                    ne,
                    k_exp,
                    beta,
                    lb,
                )
                .unwrap();
            });

            // Exact FP16-operand / FP32-accumulator CPU reference for sgemm_m8.
            let hf = |v: f32| half::f16::from_f32(v.clamp(-65504.0, 65504.0)).to_f32();
            let xh: Vec<f32> = x.iter().map(|&v| hf(v)).collect();
            let guh: Vec<f32> = gu_f32.iter().map(|&v| hf(v)).collect();
            let dnh: Vec<f32> = dn_f32.iter().map(|&v| hf(v)).collect();
            let mut want = vec![0.0f32; rows * h];
            for r in 0..rows {
                let xr = &xh[r * h..(r + 1) * h];
                for s in 0..k_exp {
                    let rk = r * k_exp + s;
                    let e = exp_ids[rk] as usize;
                    let mut mid = vec![0.0f32; ff];
                    for f in 0..ff {
                        let g: f32 = guh[((e * 2 * ff + f) * h)..][..h]
                            .iter()
                            .zip(xr)
                            .map(|(&a, &b)| a * b)
                            .sum::<f32>()
                            * gu_sc[e];
                        let u: f32 = guh[((e * 2 * ff + ff + f) * h)..][..h]
                            .iter()
                            .zip(xr)
                            .map(|(&a, &b)| a * b)
                            .sum::<f32>()
                            * gu_sc[e];
                        let act = beta * (g / beta).tanh() / (1.0 + (-g).exp());
                        mid[f] = hf(act * u);
                    }
                    let w_eff = exp_w[rk] * dn_sc[e];
                    for o in 0..h {
                        let d: f32 = dnh[((e * h + o) * ff)..][..ff]
                            .iter()
                            .zip(&mid)
                            .map(|(&a, &b)| a * b)
                            .sum();
                        want[r * h + o] += w_eff * d;
                    }
                }
            }
            assert_close(&t_out.to_f32().unwrap(), &want, 2e-2, 2e-2);
        }
    }
}

/// A value a cooperative-matrix GEMM computed again in FP32, against the exact
/// dot product. The bound is FP32 rounding over the sum of magnitudes.
fn assert_replayed(got: f32, w: &[f32], x: &[f32], what: &str) {
    let terms = || w.iter().zip(x).map(|(&a, &b)| f64::from(a) * f64::from(b));
    let want: f64 = terms().sum();
    let bound = 1e-5 * terms().map(f64::abs).sum::<f64>();
    assert!(
        (f64::from(got) - want).abs() <= bound,
        "{what}: got {got}, want {want} within {bound}"
    );
}

/// IQ4_XS projections through both tile sizes against CPU dot products over
/// FP16-rounded operands: partial tiles in rows and columns and an odd column
/// count. Then one activation and one weight scale outside FP16, whose tiles
/// the kernel has to compute again in FP32.
#[test]
fn gemm_iq4_xs_m8_matches_cpu_and_replays_fp16_overflow() {
    let ctx = ctx();
    if ctx.matrix_units() || !ctx.matrix8_f16() {
        return;
    }
    let ty = GgmlType::Iq4Xs;
    let mut rng = StdRng::seed_from_u64(0x1945_0408);
    let hf = |v: f32| half::f16::from_f32(v).to_f32();
    // 32 x 64 tiles, then 64 x 64 ones (17 * 2 >= 32 workgroups; 32 x 64 on M1).
    for (rows, n, k) in [(37usize, 101usize, 512usize), (67, 2049, 256)] {
        let raw = random_moe_m8_blocks(&mut rng, ty, n * k);
        let x = f32s(&mut rng, rows * k, -1.0, 1.0);
        let project = |raw: &[u8], x: &[f32]| -> (Vec<f32>, Vec<f32>) {
            let mut cpu = vec![0.0f32; n * k];
            dequantize(ty, raw, &mut cpu).unwrap();
            let w = QWeight::from_bytes(&ctx, raw, ty, k, n).unwrap();
            let tx = Tensor::from_f32(&ctx, x, &[rows, k]).unwrap();
            let y = Tensor::zeros(&ctx, &[rows, n], DType::F32).unwrap();
            assert!(!gemm_iq4_xs_m8_supported(&ctx, &w, &tx, &y, 16));
            assert!(gemm_iq4_xs_m8_supported(&ctx, &w, &tx, &y, 17));
            run(&ctx, |p| gemm_iq4_xs_m8(&ctx, p, &w, &tx, &y, rows).unwrap());
            (y.to_f32().unwrap(), cpu)
        };

        let (got, cpu) = project(&raw, &x);
        let wh: Vec<f32> = cpu.iter().map(|&v| hf(v)).collect();
        let xh: Vec<f32> = x.iter().map(|&v| hf(v)).collect();
        let mut want = Vec::with_capacity(rows * n);
        for xr in xh.chunks_exact(k) {
            for wr in wh.chunks_exact(k) {
                want.push(wr.iter().zip(xr).map(|(&a, &b)| a * b).sum::<f32>());
            }
        }
        assert_close(&got, &want, 1e-3, 1e-3);

        // The last row's activation leaves FP16: every tile of the last rows
        // (from row 32 or 64 on in either tile size).
        let mut x_big = x.clone();
        x_big[(rows - 1) * k + 5] = 70_000.0;
        let (got, _) = project(&raw, &x_big);
        for r in (rows - 1) / 32 * 32..rows {
            for c in 0..n {
                assert_replayed(
                    got[r * n + c],
                    &cpu[c * k..][..k],
                    &x_big[r * k..][..k],
                    &format!("activation overflow, row {r} column {c}"),
                );
            }
        }

        // The last weight row's first scale leaves FP16: 1000 * (63 - 32).
        let mut raw_big = raw.clone();
        let blk = &mut raw_big[(n - 1) * (k / 256) * 136..][..136];
        blk[..2].copy_from_slice(&half::f16::from_f32(1000.0).to_bits().to_le_bytes());
        blk[2] |= 0x03;
        blk[4] |= 0x0f;
        let (got, cpu) = project(&raw_big, &x);
        for r in 0..rows {
            for c in (n - 1) / 64 * 64..n {
                assert_replayed(
                    got[r * n + c],
                    &cpu[c * k..][..k],
                    &x[r * k..][..k],
                    &format!("scale overflow, row {r} column {c}"),
                );
            }
        }
    }
}

/// The tile of the IQ4_XS GEMM on both sides of each edge. No GPU.
#[test]
fn gemm_iq4_xs_m8_tile_edges() {
    let small = ("inkling2_sgemm_iq4_xs_m8_small", 32usize, 128usize);
    let wide = ("inkling2_sgemm_iq4_xs_m8_t64", 64usize, 256usize);
    for (n, rows, want) in [
        // 32 steps of 128 columns: only the row count decides.
        (3969usize, 32usize, small),
        (3969, 33, wide),
        // 31 steps x 1, against 32 x 1.
        (3968, 33, small),
        // 17 steps x 1 up to 64 rows, x 2 from 65.
        (2049, 32, small),
        (2049, 33, small),
        (2049, 64, small),
        (2049, 65, wide),
        // 15 steps x 2, against 16 x 2.
        (1920, 65, small),
        (1921, 65, wide),
    ] {
        assert_eq!(iq4_xs_m8_tile(false, n, rows), want, "{n} columns, {rows} rows");
        assert_eq!(
            iq4_xs_m8_tile(true, n, rows),
            small,
            "M1, {n} columns, {rows} rows"
        );
    }
}

/// The IQ4_XS GEMM and the SGEMM it replaces on both sides of the route's edge
/// (16 and 17 rows) and of the tile's edges. The new kernel is held to the CPU
/// sums over FP16-rounded operands. `sgemm.comp` adds 32 products at a time in
/// FP16, each addition off by at most 2^-11 of the magnitudes, so it is held to
/// a 64th of their sum.
#[test]
fn gemm_iq4_xs_m8_agrees_with_sgemm_at_its_edges() {
    let ctx = ctx();
    if ctx.matrix_units() || !ctx.matrix8_f16() {
        return;
    }
    let ty = GgmlType::Iq4Xs;
    let mut rng = StdRng::seed_from_u64(0x1617_3233);
    let hf = |v: f32| half::f16::from_f32(v).to_f32();
    let k = 256usize;
    for (n, edges) in [
        (130usize, &[16usize, 17][..]),
        (2049, &[32, 33, 64, 65][..]),
        (3969, &[32, 33][..]),
    ] {
        let raw = random_moe_m8_blocks(&mut rng, ty, n * k);
        let mut cpu = vec![0.0f32; n * k];
        dequantize(ty, &raw, &mut cpu).unwrap();
        let wh: Vec<f32> = cpu.iter().map(|&v| hf(v)).collect();
        let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).unwrap();
        // One input for all row counts, so the runs of an edge share their rows.
        let most = edges[edges.len() - 1];
        let x = f32s(&mut rng, most * k, -1.0, 1.0);
        let tx = Tensor::from_f32(&ctx, &x, &[most, k]).unwrap();
        let mut want = Vec::with_capacity(most * n);
        let mut loose = Vec::with_capacity(most * n);
        for xr in x.chunks_exact(k) {
            let xh: Vec<f32> = xr.iter().map(|&v| hf(v)).collect();
            for wr in wh.chunks_exact(k) {
                let terms = || wr.iter().zip(&xh).map(|(&a, &b)| a * b);
                want.push(terms().sum::<f32>());
                loose.push(1e-3 + terms().map(f32::abs).sum::<f32>() / 64.0);
            }
        }
        for &rows in edges {
            let old = Tensor::zeros(&ctx, &[rows, n], DType::F32).unwrap();
            run(&ctx, |p| {
                crate::kernels::glm53::gemm(&ctx, p, &w, &tx, &old, rows).unwrap()
            });
            for (i, got) in old.to_f32().unwrap().iter().enumerate() {
                assert!(
                    (got - want[i]).abs() <= loose[i],
                    "sgemm, {n} columns, {rows} rows, value {i}: got {got}, want {} \
                     within {}",
                    want[i],
                    loose[i]
                );
            }
            let new = Tensor::zeros(&ctx, &[rows, n], DType::F32).unwrap();
            assert_eq!(gemm_iq4_xs_m8_supported(&ctx, &w, &tx, &new, rows), rows > 16);
            if rows > 16 {
                run(&ctx, |p| gemm_iq4_xs_m8(&ctx, p, &w, &tx, &new, rows).unwrap());
                assert_close(&new.to_f32().unwrap(), &want[..rows * n], 1e-3, 1e-3);
            }
        }
    }
}

/// An IQ3_XXS expert whose block scale leaves FP16, over a tile of 40 rows (a
/// full chunk of 32 and a narrow one of 8) and 130 weight rows (a second tile
/// of two columns): the tile that holds the block is computed again in FP32,
/// the other one keeps the FP16 path.
#[test]
fn sgemm_moe_iq3_xxs_m8_replays_fp16_overflow() {
    let ctx = ctx();
    if ctx.matrix_units() || !ctx.matrix8_f16() {
        return;
    }
    let ty = GgmlType::Iq3Xxs;
    let mut rng = StdRng::seed_from_u64(0x0318_0062);
    let hf = |v: f32| half::f16::from_f32(v).to_f32();
    let (k, n, rows) = (256usize, 130usize, 40usize);
    let mut raw = random_moe_m8_blocks(&mut rng, ty, n * k);
    // 5000 * (0.5 + 15) * 0.5 = 38750, times grid magnitudes of up to 62.
    let blk = &mut raw[7 * 98..][..98];
    blk[..2].copy_from_slice(&half::f16::from_f32(5000.0).to_bits().to_le_bytes());
    blk[66 + 3] |= 0xf0;
    let mut cpu = vec![0.0f32; n * k];
    dequantize(ty, &raw, &mut cpu).unwrap();
    let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).unwrap();
    let x = f32s(&mut rng, rows * k, -1.0, 1.0);
    let tx = Tensor::from_f32(&ctx, &x, &[rows, k]).unwrap();
    let u32s = |v: &[u32]| {
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(v), &[v.len()], DType::U32)
            .unwrap()
    };
    let pairs = u32s(&(0..rows as u32).collect::<Vec<_>>());
    let tiles = u32s(&[0, 0, rows as u32]);
    let count = u32s(&[1]);
    let y = Tensor::zeros(&ctx, &[rows, n], DType::F32).unwrap();
    let pipe =
        ctx.pipeline(sgemm_moe_m8_name(ty).unwrap(), "", MslVersion::V3_1).unwrap();
    run(&ctx, |p| {
        p.dispatch_at(
            &pipe,
            &[
                tx.binding(),
                w.t.binding(),
                y.binding(),
                pairs.binding(),
                tiles.binding(),
                count.binding(),
            ],
            &[&u32_bytes(n), &u32_bytes(k), &u32_bytes(w.row_bytes), &u32_bytes(0)],
            Grid::Threadgroups {
                groups: (n.div_ceil(128), 1, 1),
                threadgroup: (256, 1, 1),
            },
        )
        .unwrap();
    });
    let got = y.to_f32().unwrap();
    for r in 0..rows {
        let xr = &x[r * k..][..k];
        for c in 0..n {
            let wr = &cpu[c * k..][..k];
            if c < 128 {
                let what = format!("row {r} column {c}");
                assert_replayed(got[r * n + c], wr, xr, &what);
            } else {
                let want: f32 = wr.iter().zip(xr).map(|(&a, &b)| hf(a) * hf(b)).sum();
                assert_close(&[got[r * n + c]], &[want], 1e-3, 1e-3);
            }
        }
    }
}

#[test]
fn sgemm_moe_m8_recovers_fp32_overflow() {
    let ctx = ctx();
    if ctx.matrix_units() || !ctx.matrix8_f16() {
        return;
    }
    let bf16 = |f: f32| -> u16 { (f.to_bits() >> 16) as u16 };
    let (h, ff, ne, rows) = (64usize, 32usize, 1usize, 40usize);
    // Gate = [2, 2, 0...], Up = [1, 1, 0...], X = [65536, -65537, 0...] ->
    // Gate . X = -2.0, Up . X = -1.0 across both 32-row chunks (rows=40 > 32).
    let mut gu_bits = vec![0u16; ne * 2 * ff * h];
    for f in 0..ff {
        gu_bits[f * h] = bf16(2.0);
        gu_bits[f * h + 1] = bf16(2.0);
        gu_bits[(ff + f) * h] = bf16(1.0);
        gu_bits[(ff + f) * h + 1] = bf16(1.0);
    }
    let w_gu = QWeight::from_bytes(
        &ctx,
        bytemuck::cast_slice(&gu_bits),
        GgmlType::Bf16,
        h,
        ne * 2 * ff,
    )
    .unwrap();
    let mut x_vals = vec![0.0f32; rows * h];
    for r in 0..rows {
        x_vals[r * h] = 65536.0;
        x_vals[r * h + 1] = -65537.0;
    }
    let tx = Tensor::from_f32(&ctx, &x_vals, &[rows, h]).unwrap();
    let pairs: Vec<u32> = (0..rows as u32).collect();
    let tiles: Vec<u32> = vec![0u32, 0u32, rows as u32];
    let ntiles: Vec<u32> = vec![1u32];
    let t_pairs =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&pairs), &[rows], DType::U32)
            .unwrap();
    let t_tiles =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&tiles), &[3], DType::U32)
            .unwrap();
    let t_ntiles =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ntiles), &[1], DType::U32)
            .unwrap();
    let y = Tensor::zeros(&ctx, &[rows, 2 * ff], DType::F32).unwrap();
    let pipe = ctx.pipeline("sgemm_moe_bf16_m8", "", MslVersion::V3_1).unwrap();
    run(&ctx, |p| {
        p.dispatch_at(
            &pipe,
            &[
                tx.binding(),
                w_gu.t.binding(),
                y.binding(),
                t_pairs.binding(),
                t_tiles.binding(),
                t_ntiles.binding(),
            ],
            &[
                &((2 * ff) as u32).to_le_bytes(),
                &(h as u32).to_le_bytes(),
                &(w_gu.row_bytes as u32).to_le_bytes(),
                &0u32.to_le_bytes(),
            ],
            Grid::Threadgroups {
                groups: ((2 * ff).div_ceil(128), 1, 1),
                threadgroup: (256, 1, 1),
            },
        )
        .unwrap();
    });
    let got = y.to_f32().unwrap();
    for r in 0..rows {
        assert_eq!(got[r * 2 * ff], -2.0, "row {r} gate overflow recovery failed");
        assert_eq!(got[r * 2 * ff + ff], -1.0, "row {r} up overflow recovery failed");
    }

    // Finite-operand Q8_0 K-step accumulator overflow recovery on 32-row tile:
    // K=128, d=[1024, 1025, 1], q=[63, -63, 63], x=2 at k=0,32,64 ->
    // 2 * (64512 - 64575 + 63) = 0.0 (not -2.0 from FP16 rounding of -64575).
    let (qk, qn, qrows) = (128usize, 64usize, 32usize);
    let mut q8_raw = vec![0u8; qn * (qk / 32) * 34];
    q8_raw[0..2].copy_from_slice(&half::f16::from_f32(1024.0).to_bits().to_le_bytes());
    q8_raw[2] = 63i8 as u8;
    q8_raw[34..36]
        .copy_from_slice(&half::f16::from_f32(1025.0).to_bits().to_le_bytes());
    q8_raw[36] = (-63i8) as u8;
    q8_raw[68..70].copy_from_slice(&half::f16::from_f32(1.0).to_bits().to_le_bytes());
    q8_raw[70] = 63i8 as u8;
    let w_q8 = QWeight::from_bytes(&ctx, &q8_raw, GgmlType::Q8_0, qk, qn).unwrap();
    let mut x_q8 = vec![0.0f32; qrows * qk];
    for r in 0..qrows {
        x_q8[r * qk] = 2.0;
        x_q8[r * qk + 32] = 2.0;
        x_q8[r * qk + 64] = 2.0;
    }
    let tx_q8 = Tensor::from_f32(&ctx, &x_q8, &[qrows, qk]).unwrap();
    let qpairs: Vec<u32> = (0..qrows as u32).collect();
    let qtiles: Vec<u32> = vec![0u32, 0u32, qrows as u32];
    let tp_q8 =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&qpairs), &[qrows], DType::U32)
            .unwrap();
    let tt_q8 =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&qtiles), &[3], DType::U32)
            .unwrap();
    let y_q8 = Tensor::zeros(&ctx, &[qrows, qn], DType::F32).unwrap();
    let pipe_q8 = ctx.pipeline("sgemm_moe_q8_0_m8", "", MslVersion::V3_1).unwrap();
    run(&ctx, |p| {
        p.dispatch_at(
            &pipe_q8,
            &[
                tx_q8.binding(),
                w_q8.t.binding(),
                y_q8.binding(),
                tp_q8.binding(),
                tt_q8.binding(),
                t_ntiles.binding(),
            ],
            &[
                &(qn as u32).to_le_bytes(),
                &(qk as u32).to_le_bytes(),
                &(w_q8.row_bytes as u32).to_le_bytes(),
                &0u32.to_le_bytes(),
            ],
            Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (256, 1, 1) },
        )
        .unwrap();
    });
    let got_q8 = y_q8.to_f32().unwrap();
    for r in 0..qrows {
        assert_eq!(
            got_q8[r * qn],
            0.0,
            "row {r} Q8_0 finite-operand overflow recovery failed"
        );
    }

    // NVFP4 FP16 operand overflow recovery on 32-row tile:
    // K=128, scale=0x38 (0.5) & nibble=7 (12) -> w=6.0; x = [65536.0, -65537.0, 0...] ->
    // 6.0 * (65536.0 - 65537.0) = -6.0 via FP32 replay (not NaN from FP16 overflow).
    let mut nv_raw = vec![0u8; qn * (qk / 64) * 36];
    nv_raw[0] = 0x38;
    nv_raw[1] = 0x38;
    for b in 0..16 {
        nv_raw[4 + b] = 0x77;
    }
    let w_nv = QWeight::from_bytes(&ctx, &nv_raw, GgmlType::Nvfp4, qk, qn).unwrap();
    let mut x_nv = vec![0.0f32; qrows * qk];
    for r in 0..qrows {
        x_nv[r * qk] = 65536.0;
        x_nv[r * qk + 1] = -65537.0;
    }
    let tx_nv = Tensor::from_f32(&ctx, &x_nv, &[qrows, qk]).unwrap();
    let y_nv = Tensor::zeros(&ctx, &[qrows, qn], DType::F32).unwrap();
    let pipe_nv = ctx.pipeline("sgemm_moe_nvfp4_m8", "", MslVersion::V3_1).unwrap();
    run(&ctx, |p| {
        p.dispatch_at(
            &pipe_nv,
            &[
                tx_nv.binding(),
                w_nv.t.binding(),
                y_nv.binding(),
                tp_q8.binding(),
                tt_q8.binding(),
                t_ntiles.binding(),
            ],
            &[
                &(qn as u32).to_le_bytes(),
                &(qk as u32).to_le_bytes(),
                &(w_nv.row_bytes as u32).to_le_bytes(),
                &0u32.to_le_bytes(),
            ],
            Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (256, 1, 1) },
        )
        .unwrap();
    });
    let got_nv = y_nv.to_f32().unwrap();
    for r in 0..qrows {
        assert_eq!(
            got_nv[r * qn],
            -6.0,
            "row {r} NVFP4 operand overflow recovery failed"
        );
    }
}

#[test]
fn moe_grouped_sgemm_situ_f16_vec4_and_bf16_bm8_match_cpu() {
    let ctx = ctx();
    if ctx.matrix_units() || !ctx.matrix8_f16() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x1288_F164);
    let (ne, k_exp, rows, h, ff) = (4usize, 2usize, 20usize, 320usize, 128usize);
    let (beta, lb) = (4.0f32, 25.0f32);
    let pairs = rows * k_exp;
    for (gu_ty, dn_ty) in
        [(GgmlType::Nvfp4, GgmlType::Nvfp4), (GgmlType::Q8_0, GgmlType::Q8_0)]
    {
        let gu_raw = random_moe_m8_blocks(&mut rng, gu_ty, ne * 2 * ff * h);
        let dn_raw = random_moe_m8_blocks(&mut rng, dn_ty, ne * h * ff);
        let mut gu_f32 = vec![0.0f32; ne * 2 * ff * h];
        let mut dn_f32 = vec![0.0f32; ne * h * ff];
        dequantize(gu_ty, &gu_raw, &mut gu_f32).unwrap();
        dequantize(dn_ty, &dn_raw, &mut dn_f32).unwrap();
        let w_gu = QWeight::from_bytes(&ctx, &gu_raw, gu_ty, h, ne * 2 * ff).unwrap();
        let w_dn = QWeight::from_bytes(&ctx, &dn_raw, dn_ty, ff, ne * h).unwrap();

        let x = f32s(&mut rng, rows * h, -0.5, 0.5);
        let exp_ids: Vec<u32> = (0..pairs).map(|i| (i % ne) as u32).collect();
        let exp_w: Vec<f32> = (0..pairs).map(|_| rng.gen_range(0.2..0.8)).collect();
        let gu_sc = f32s(&mut rng, ne, 0.5, 1.5);
        let dn_sc = f32s(&mut rng, ne, 0.5, 1.5);

        let tx = Tensor::from_f32(&ctx, &x, &[rows, h]).unwrap();
        let tids = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&exp_ids),
            &[pairs],
            DType::U32,
        )
        .unwrap();
        let tw = Tensor::from_f32(&ctx, &exp_w, &[pairs]).unwrap();
        let t_gsc = Tensor::from_f32(&ctx, &gu_sc, &[ne]).unwrap();
        let t_dsc = Tensor::from_f32(&ctx, &dn_sc, &[ne]).unwrap();
        let t_pairs = Tensor::zeros(&ctx, &[pairs], DType::U32).unwrap();
        let max_tiles = pairs.div_ceil(32) + ne + 1;
        let t_tiles = Tensor::zeros(&ctx, &[3 * max_tiles], DType::U32).unwrap();
        let t_ntiles = Tensor::zeros(&ctx, &[12], DType::U32).unwrap();
        let t_situ = Tensor::zeros(&ctx, &[pairs, ff], DType::F32).unwrap();
        let t_down = Tensor::zeros(&ctx, &[pairs, h], DType::F32).unwrap();
        let t_out = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();

        run(&ctx, |p| {
            moe_grouped_sgemm(
                &ctx,
                p,
                &tx,
                &w_gu,
                Some(&t_gsc),
                &w_dn,
                Some(&t_dsc),
                &tids,
                &tw,
                &t_pairs,
                &t_tiles,
                &t_ntiles,
                &t_situ,
                &t_down,
                &t_out,
                rows,
                h,
                ff,
                ne,
                k_exp,
                beta,
                lb,
            )
            .unwrap();
        });

        let hf = |v: f32| half::f16::from_f32(v.clamp(-65504.0, 65504.0)).to_f32();
        let xh: Vec<f32> = x.iter().map(|&v| hf(v)).collect();
        let guh: Vec<f32> = gu_f32.iter().map(|&v| hf(v)).collect();
        let dnh: Vec<f32> = dn_f32.iter().map(|&v| hf(v)).collect();
        let mut want = vec![0.0f32; rows * h];
        for r in 0..rows {
            let xr = &xh[r * h..(r + 1) * h];
            for s in 0..k_exp {
                let rk = r * k_exp + s;
                let e = exp_ids[rk] as usize;
                let mut mid = vec![0.0f32; ff];
                for f in 0..ff {
                    let g: f32 = guh[((e * 2 * ff + f) * h)..][..h]
                        .iter()
                        .zip(xr)
                        .map(|(&a, &b)| a * b)
                        .sum::<f32>()
                        * gu_sc[e];
                    let u: f32 = guh[((e * 2 * ff + ff + f) * h)..][..h]
                        .iter()
                        .zip(xr)
                        .map(|(&a, &b)| a * b)
                        .sum::<f32>()
                        * gu_sc[e];
                    let act = beta * (g / beta).tanh() / (1.0 + (-g).exp());
                    let lin = lb * (u / lb).tanh();
                    mid[f] = hf(act * lin);
                }
                let w_eff = exp_w[rk] * dn_sc[e];
                for o in 0..h {
                    let d: f32 = dnh[((e * h + o) * ff)..][..ff]
                        .iter()
                        .zip(&mid)
                        .map(|(&a, &b)| a * b)
                        .sum();
                    want[r * h + o] += w_eff * d;
                }
            }
        }
        assert_close(&t_out.to_f32().unwrap(), &want, 2e-2, 2e-2);
    }

    // Dense BF16 native 8x8x8 cooperative-matrix GEMM (both wide and small tiles).
    if ctx.matrix8_bf16() {
        for (m, n, k) in [(37usize, 72usize, 128usize), (130, 2052, 128)] {
            let x = f32s(&mut rng, m * k, -1.0, 1.0);
            let w_raw = random_moe_m8_blocks(&mut rng, GgmlType::Bf16, n * k);
            let mut w_f32 = vec![0.0f32; n * k];
            dequantize(GgmlType::Bf16, &w_raw, &mut w_f32).unwrap();
            let w = QWeight::from_bytes(&ctx, &w_raw, GgmlType::Bf16, k, n).unwrap();
            let tx = Tensor::from_f32(&ctx, &x, &[m, k]).unwrap();
            let ty = Tensor::zeros(&ctx, &[m, n], DType::F32).unwrap();
            run(&ctx, |p| {
                crate::kernels::glm53::gemm_bf16_m8(&ctx, p, &w, &tx, &ty, m).unwrap()
            });
            let xb: Vec<f32> =
                x.iter().map(|&v| half::bf16::from_f32(v).to_f32()).collect();
            let mut want = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    want[r * n + c] = w_f32[c * k..(c + 1) * k]
                        .iter()
                        .zip(&xb[r * k..(r + 1) * k])
                        .map(|(&a, &b)| a * b)
                        .sum();
                }
            }
            assert_close(&ty.to_f32().unwrap(), &want, 1e-2, 1e-2);
        }
    }
}

#[test]
fn draft_head_q4_0_argmax_zero_weights_stay_exact() {
    let ctx = MetalContext::new().unwrap();
    // Two Q4_0 rows of K=32 with all packed nibbles == 8 (dequantized zero)
    // and different scales (1.0 vs 2.0), plus cancelling activations with a
    // tiny perturbation at index 4. Both rows must score exact 0.0 so greedy
    // argmax selects row 0.
    let mut raw = vec![0x88u8; 2 * 18];
    raw[0..2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
    raw[18..20].copy_from_slice(&half::f16::from_f32(2.0).to_le_bytes());
    let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Q4_0, 32, 2).unwrap();
    let mut x = vec![0.0f32; 32];
    x[0] = 1.0;
    x[4] = f32::from_bits(0x3300_0000); // 2^-25
    x[16] = -1.0;
    let tx = Tensor::from_f32(&ctx, &x, &[32]).unwrap();
    let part_val = Tensor::zeros(&ctx, &[1], DType::F32).unwrap();
    let part_idx = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();
    let out_tok = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();
    run(&ctx, |p| {
        draft_head_q4_0_argmax(&ctx, p, &tx, &w, &part_val, &part_idx, &out_tok, 2)
            .unwrap();
    });
    assert_eq!(part_val.to_f32().unwrap()[0], 0.0);
    assert_eq!(out_tok.to_u32().unwrap()[0], 0);
}

#[cfg(target_os = "linux")]
#[test]
fn ctrl_blend_prefill_bf16_m8_matches_unfused() {
    let ctx = ctx();
    if ctx.matrix_units()
        || !ctx.matrix8_bf16()
        || ctx.max_workgroup_invocations() < 256
    {
        return;
    }
    let mut rng = StdRng::seed_from_u64(4242);
    for (rows, h, rank, in_place) in [
        (37usize, 131usize, 64usize, false),
        (37, 131, 64, true),
        (65, 256, 64, false),
        (65, 256, 64, true),
    ] {
        let cur = f32s(&mut rng, rows * h, -1.5, 1.5);
        let msg = f32s(&mut rng, rows * h, -1.5, 1.5);
        let mid = f32s(&mut rng, rows * rank, -1.0, 1.0);
        let wg_raw = random_moe_m8_blocks(&mut rng, GgmlType::Bf16, h * rank);
        let wf_raw = random_moe_m8_blocks(&mut rng, GgmlType::Bf16, h * rank);
        let wg = QWeight::from_bytes(&ctx, &wg_raw, GgmlType::Bf16, rank, h).unwrap();
        let wf = QWeight::from_bytes(&ctx, &wf_raw, GgmlType::Bf16, rank, h).unwrap();

        let t_cur_ref = Tensor::from_f32(&ctx, &cur, &[rows, h]).unwrap();
        let t_msg = Tensor::from_f32(&ctx, &msg, &[rows, h]).unwrap();
        let t_mid = Tensor::from_f32(&ctx, &mid, &[rows, rank]).unwrap();
        let t_gain = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();
        let t_forget = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();
        let t_out_ref = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();

        run(&ctx, |p| {
            crate::kernels::glm53::gemm_bf16_m8(&ctx, p, &wg, &t_mid, &t_gain, rows)
                .unwrap();
            crate::kernels::glm53::gemm_bf16_m8(&ctx, p, &wf, &t_mid, &t_forget, rows)
                .unwrap();
            p.memory_barrier().unwrap();
            ctrl_blend(
                &ctx,
                p,
                &t_cur_ref,
                &t_msg,
                &t_gain,
                &t_forget,
                &t_out_ref,
                rows * h,
            )
            .unwrap();
        });

        let t_cur = Tensor::from_f32(&ctx, &cur, &[rows, h]).unwrap();
        let t_out = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();
        assert!(ctrl_blend_prefill_bf16_m8_supported(
            &ctx,
            &wg,
            &wf,
            &t_cur,
            &t_msg,
            &t_mid,
            if in_place { &t_cur } else { &t_out },
            rows,
            h,
            rank,
        ));
        run(&ctx, |p| {
            let dst = if in_place { &t_cur } else { &t_out };
            ctrl_blend_prefill_bf16_m8(
                &ctx, p, &t_cur, &t_msg, &t_mid, &wg, &wf, dst, rows, h, rank,
            )
            .unwrap();
        });
        let got =
            if in_place { t_cur.to_f32().unwrap() } else { t_out.to_f32().unwrap() };
        let want = t_out_ref.to_f32().unwrap();
        assert_close(&got, &want, 1e-4, 1e-4);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn ctrl_down_prefill_bf16_m8_matches_unfused() {
    let ctx = ctx();
    if ctx.matrix_units()
        || !ctx.matrix8_bf16()
        || ctx.max_workgroup_invocations() < 256
    {
        return;
    }
    let mut rng = StdRng::seed_from_u64(4243);
    for (rows, h, rank) in [(19usize, 128usize, 64usize), (37, 256, 71), (64, 2304, 64)]
    {
        let cur = f32s(&mut rng, rows * h, -2.0, 2.0);
        let msg = f32s(&mut rng, rows * h, -2.0, 2.0);
        let wd_raw = random_moe_m8_blocks(&mut rng, GgmlType::Bf16, rank * 2 * h);
        let mut wd_f32 = vec![0.0f32; rank * 2 * h];
        dequantize(GgmlType::Bf16, &wd_raw, &mut wd_f32).unwrap();
        let wd =
            QWeight::from_bytes(&ctx, &wd_raw, GgmlType::Bf16, 2 * h, rank).unwrap();

        let t_cur = Tensor::from_f32(&ctx, &cur, &[rows, h]).unwrap();
        let t_msg = Tensor::from_f32(&ctx, &msg, &[rows, h]).unwrap();
        let t_cat = Tensor::zeros(&ctx, &[rows, 2 * h], DType::F32).unwrap();
        let t_mid_ref = Tensor::zeros(&ctx, &[rows, rank], DType::F32).unwrap();
        let t_mid_fused = Tensor::zeros(&ctx, &[rows, rank], DType::F32).unwrap();

        run(&ctx, |p| {
            ctrl_concat_norm(&ctx, p, &t_cur, &t_msg, &t_cat, rows, h, 1e-6).unwrap();
            p.memory_barrier().unwrap();
            crate::kernels::glm53::gemm_bf16_m8(&ctx, p, &wd, &t_cat, &t_mid_ref, rows)
                .unwrap();
        });

        assert!(ctrl_down_prefill_bf16_m8_supported(
            &ctx,
            &wd,
            &t_cur,
            &t_msg,
            &t_mid_fused,
            rows,
            h,
            rank,
        ));
        run(&ctx, |p| {
            ctrl_down_prefill_bf16_m8(
                &ctx,
                p,
                &t_cur,
                &t_msg,
                &wd,
                &t_mid_fused,
                rows,
                h,
                rank,
                1e-6,
            )
            .unwrap();
        });
        // Exact BF16-input CPU reference matching the fused rounding order:
        // inv_cur * (bf16(cur) . W_cur) + inv_msg * (bf16(msg) . W_msg).
        let mut want_cpu = vec![0.0f32; rows * rank];
        for r in 0..rows {
            let cs = &cur[r * h..(r + 1) * h];
            let ms = &msg[r * h..(r + 1) * h];
            let inv_c = (cs.iter().map(|&v| v * v).sum::<f32>() / h as f32 + 1e-6f32)
                .sqrt()
                .recip();
            let inv_m = (ms.iter().map(|&v| v * v).sum::<f32>() / h as f32 + 1e-6f32)
                .sqrt()
                .recip();
            for c in 0..rank {
                let wr = &wd_f32[c * 2 * h..(c + 1) * 2 * h];
                let dc: f32 = cs
                    .iter()
                    .zip(&wr[..h])
                    .map(|(&x, &w)| half::bf16::from_f32(x).to_f32() * w)
                    .sum();
                let dm: f32 = ms
                    .iter()
                    .zip(&wr[h..])
                    .map(|(&x, &w)| half::bf16::from_f32(x).to_f32() * w)
                    .sum();
                want_cpu[r * rank + c] = dc * inv_c + dm * inv_m;
            }
        }
        let got = t_mid_fused.to_f32().unwrap();
        let unfused = t_mid_ref.to_f32().unwrap();
        // Matches exact CPU reference tightly (BF16 dot accumulation only).
        assert_close(&got, &want_cpu, 1e-3, 1e-3);
        // Matches unfused ctrl_concat_norm + gemm_bf16_m8 within sqrt(2*H) * 0.5-ULP BF16 rounding.
        let tol = (2.0 * h as f32).sqrt() * 2e-3;
        assert_close(&got, &unfused, tol, tol);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn moe_grouped_sgemm_gu_situ_m8_covers_narrow_multi_chunk_and_overflow() {
    let ctx = ctx();
    if ctx.matrix_units() || !ctx.matrix8_f16() || ctx.max_workgroup_invocations() < 256
    {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x6051_7008);
    let (ne, k_exp, h, ff) = (4usize, 1usize, 256usize, 128usize);
    let (beta, lb) = (4.0f32, 25.0f32);
    // Assign uneven counts to the 4 experts so every chunk branch runs in one pass:
    // e=0: 5 rows (tiny_m <= 8), e=1: 13 rows (narrow_m 9..16),
    // e=2: 23 rows (17..32), e=3: 37 rows (> 32 multi-chunk when tile_rows=64).
    let counts = [5usize, 13, 23, 37];
    let rows: usize = counts.iter().sum();
    let mut exp_ids = Vec::with_capacity(rows);
    for (e, &c) in counts.iter().enumerate() {
        exp_ids.extend(std::iter::repeat_n(e as u32, c));
    }
    let exp_w = vec![1.0f32; rows];
    let tids =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&exp_ids), &[rows], DType::U32)
            .unwrap();
    let tw = Tensor::from_f32(&ctx, &exp_w, &[rows]).unwrap();

    for (ty, with_scale, force_overflow, small_tiles) in [
        (GgmlType::Nvfp4, true, false, false),
        (GgmlType::Nvfp4, false, true, true),
        (GgmlType::Q8_0, true, false, true),
        (GgmlType::Q8_0, false, true, false),
    ] {
        let gu_raw = random_moe_m8_blocks(&mut rng, ty, ne * 2 * ff * h);
        let dn_raw = random_moe_m8_blocks(&mut rng, ty, ne * h * ff);
        let mut gu_f32 = vec![0.0f32; ne * 2 * ff * h];
        let mut dn_f32 = vec![0.0f32; ne * h * ff];
        dequantize(ty, &gu_raw, &mut gu_f32).unwrap();
        dequantize(ty, &dn_raw, &mut dn_f32).unwrap();
        let w_gu = QWeight::from_bytes(&ctx, &gu_raw, ty, h, ne * 2 * ff).unwrap();
        let w_dn = QWeight::from_bytes(&ctx, &dn_raw, ty, ff, ne * h).unwrap();

        let mut x = f32s(&mut rng, rows * h, -0.4, 0.4);
        if force_overflow {
            // Trigger FP16 range overflow on every row of e=0 and e=3 so every chunk
            // of both experts deterministically exercises exact FP32 replay regardless
            // of parallel glm53_moe_group bucketing order.
            for r in 0..rows {
                if exp_ids[r] == 0 || exp_ids[r] == 3 {
                    x[r * h] = 80_000.0;
                    x[r * h + 1] = -80_000.0;
                }
            }
        }
        let gu_sc = f32s(&mut rng, ne, 0.5, 1.5);
        let tx = Tensor::from_f32(&ctx, &x, &[rows, h]).unwrap();
        let t_gsc = Tensor::from_f32(&ctx, &gu_sc, &[ne]).unwrap();
        let t_pairs = Tensor::zeros(&ctx, &[rows], DType::U32).unwrap();
        // When small_tiles=true, cap tiles buffer below 3*(ceil(rows/32)+ne) so
        // moe_grouped_sgemm selects tile_rows=64 and exercises >32 multi-chunking.
        let tile_cap =
            if small_tiles { rows.div_ceil(64) + ne } else { rows.div_ceil(32) + ne };
        let t_tiles = Tensor::zeros(&ctx, &[3 * tile_cap], DType::U32).unwrap();
        let t_ntiles = Tensor::zeros(&ctx, &[12], DType::U32).unwrap();
        let t_situ = Tensor::zeros(&ctx, &[rows, ff], DType::F32).unwrap();
        let t_down = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();
        let t_out = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();

        run(&ctx, |p| {
            moe_grouped_sgemm(
                &ctx,
                p,
                &tx,
                &w_gu,
                with_scale.then_some(&t_gsc),
                &w_dn,
                None,
                &tids,
                &tw,
                &t_pairs,
                &t_tiles,
                &t_ntiles,
                &t_situ,
                &t_down,
                &t_out,
                rows,
                h,
                ff,
                ne,
                k_exp,
                beta,
                lb,
            )
            .unwrap();
        });

        let hf = |v: f32| half::f16::from_f32(v.clamp(-65504.0, 65504.0)).to_f32();
        let xh: Vec<f32> = x.iter().map(|&v| hf(v)).collect();
        let guh: Vec<f32> = gu_f32.iter().map(|&v| hf(v)).collect();
        let dnh: Vec<f32> = dn_f32.iter().map(|&v| hf(v)).collect();
        // The fused kernel writes packed FP16 activations into the front
        // of the F32 scratch. Check both projections at their boundary.
        // A single half-precision rounding step can otherwise dominate a
        // nearly cancelling down dot product (M1, NVFP4, row 2).
        let activations: Vec<f32> = t_situ.raw_bytes()[..rows * ff * 2]
            .chunks_exact(2)
            .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect();
        let mut want = vec![0.0f32; rows * h];
        for r in 0..rows {
            let e = exp_ids[r] as usize;
            let sc = if with_scale { gu_sc[e] } else { 1.0 };
            let ovf_chunk = force_overflow && (e == 0 || e == 3);
            let xr = if ovf_chunk {
                &x[r * h..(r + 1) * h]
            } else {
                &xh[r * h..(r + 1) * h]
            };
            let gu_src = if ovf_chunk { &gu_f32 } else { &guh };
            let mut mid = vec![0.0f32; ff];
            for f in 0..ff {
                let g: f32 = gu_src[((e * 2 * ff + f) * h)..][..h]
                    .iter()
                    .zip(xr)
                    .map(|(&a, &b)| a * b)
                    .sum::<f32>()
                    * sc;
                let u: f32 = gu_src[((e * 2 * ff + ff + f) * h)..][..h]
                    .iter()
                    .zip(xr)
                    .map(|(&a, &b)| a * b)
                    .sum::<f32>()
                    * sc;
                let act = beta * (g / beta).tanh() / (1.0 + (-g).exp());
                let lin = lb * (u / lb).tanh();
                mid[f] = half::f16::from_f32(act * lin).to_f32();
            }
            let actual_mid = &activations[r * ff..(r + 1) * ff];
            assert_close(actual_mid, &mid, 1e-4, 1e-3);
            for o in 0..h {
                want[r * h + o] = dnh[((e * h + o) * ff)..][..ff]
                    .iter()
                    .zip(actual_mid)
                    .map(|(&a, &b)| a * b)
                    .sum();
            }
        }
        let got = t_out.to_f32().unwrap();
        assert!(got.iter().all(|v| v.is_finite()), "non-finite output for {ty:?}");
        assert_close(&got, &want, 2e-3, 2e-4);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn wo_sconv4_bf16_matches_separate_gemv_and_sconv4() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(31415);
    let h = 67; // intentionally non-multiple of 16 to cover tail rows (`!live1`)
    let k = 1024; // tasks = 32 so glm53::gemv_sets takes the exact r2 path

    let w_f32 = f32s(&mut rng, h * k, -0.4, 0.4);
    let w_bf16: Vec<u16> =
        w_f32.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect();
    let w_q =
        QWeight::from_bytes(&ctx, bytemuck::cast_slice(&w_bf16), GgmlType::Bf16, k, h)
            .unwrap();
    let conv_w = f32s(&mut rng, h * 4, -0.5, 0.5);
    let t_conv_w = Tensor::from_f32(&ctx, &conv_w, &[h, 4]).unwrap();

    for rows in [1usize, 2, 4, 8] {
        for (with_res, with_trace) in [(false, false), (true, false), (true, true)] {
            let x = f32s(&mut rng, rows * k, -1.0, 1.0);
            let hist0 = f32s(&mut rng, 3 * h, -0.7, 0.7);
            let res = f32s(&mut rng, rows * h, -0.8, 0.8);

            let t_x = Tensor::from_f32(&ctx, &x, &[rows, k]).unwrap();
            let t_res = Tensor::from_f32(&ctx, &res, &[rows, h]).unwrap();

            let t_wo = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();
            let t_hist_ref = Tensor::from_f32(&ctx, &hist0, &[3, h]).unwrap();
            let t_y_ref = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();
            let t_tr_ref = Tensor::zeros(&ctx, &[2 + rows, h], DType::F32).unwrap();

            let t_hist_fus = Tensor::from_f32(&ctx, &hist0, &[3, h]).unwrap();
            let t_y_fus = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();
            let t_tr_fus = Tensor::zeros(&ctx, &[2 + rows, h], DType::F32).unwrap();

            let pass = ctx.begin_concurrent().unwrap();
            crate::kernels::glm53::gemv_sets(&ctx, &pass, &[(&w_q, &t_wo)], &t_x, rows)
                .unwrap();
            pass.memory_barrier().unwrap();
            short_conv_fused(
                &ctx,
                &pass,
                &t_wo,
                &t_conv_w,
                None,
                &t_hist_ref,
                &t_y_ref,
                with_trace.then_some(&t_tr_ref),
                with_res.then_some(&t_res),
                rows,
                h,
                4,
                0,
            )
            .unwrap();
            wo_sconv4_bf16(
                &ctx,
                &pass,
                &t_x,
                &w_q,
                &t_conv_w,
                &t_hist_fus,
                &t_y_fus,
                with_trace.then_some(&t_tr_fus),
                with_res.then_some(&t_res),
                rows,
                h,
            )
            .unwrap();
            pass.commit_wait().unwrap();

            assert_close(
                &t_y_fus.to_f32().unwrap(),
                &t_y_ref.to_f32().unwrap(),
                1e-5,
                1e-5,
            );
            assert_close(
                &t_hist_fus.to_f32().unwrap(),
                &t_hist_ref.to_f32().unwrap(),
                1e-5,
                1e-5,
            );
            if with_trace {
                assert_close(
                    &t_tr_fus.to_f32().unwrap(),
                    &t_tr_ref.to_f32().unwrap(),
                    1e-5,
                    1e-5,
                );
            }
        }
    }
}

/// Compare every output and history bit with independent one-token dispatches.
/// Odd channel counts also exercise the final subgroup's partial pair.
#[cfg(target_os = "linux")]
#[test]
fn wo_sconv4_bf16_sessions_match_decode() -> Result<()> {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(239);
    let (h, k) = (67, 1024);
    let bf = GgmlType::Bf16;
    let raw = random_moe_m8_blocks(&mut rng, bf, h * k);
    let w = QWeight::from_bytes(&ctx, &raw, bf, k, h)?;
    let mut weights = vec![0.0; h * k];
    dequantize(bf, &raw, &mut weights)?;
    let conv = f32s(&mut rng, h * 4, -0.5, 0.5);
    let cw = Tensor::from_f32(&ctx, &conv, &[h, 4])?;
    for rows in 2..=4 {
        for add in [false, true] {
            let x = f32s(&mut rng, rows * k, -1.0, 1.0);
            let tx = Tensor::from_f32(&ctx, &x, &[rows, k])?;
            let res = f32s(&mut rng, rows * h, -0.5, 0.5);
            let tr = Tensor::from_f32(&ctx, &res, &[rows, h])?;
            let y = Tensor::zeros(&ctx, &[rows, h], DType::F32)?;
            let mut histories = Vec::new();
            let mut refs = Vec::new();
            let pass = ctx.begin_concurrent()?;
            for r in 0..rows {
                let mut hist = f32s(&mut rng, 3 * h, -0.7, 0.7);
                histories.push(Tensor::from_f32(&ctx, &hist, &[3, h])?);
                let serial = Tensor::from_f32(&ctx, &hist, &[3, h])?;
                let out = Tensor::zeros(&ctx, &[h], DType::F32)?;
                let residual = tr.view(r * h, &[h])?;
                wo_sconv4_bf16(
                    &ctx,
                    &pass,
                    &tx.view(r * k, &[k])?,
                    &w,
                    &cw,
                    &serial,
                    &out,
                    None,
                    add.then_some(&residual),
                    1,
                    h,
                )?;
                let projected: Vec<f32> = weights
                    .chunks_exact(k)
                    .map(|row| row.iter().zip(&x[r * k..]).map(|(a, b)| a * b).sum())
                    .collect();
                let mut cpu =
                    cref::short_conv(&projected, &conv, None, &mut hist, 1, h, 4, 0);
                if add {
                    for (v, skip) in cpu.iter_mut().zip(&res[r * h..]) {
                        *v += skip;
                    }
                }
                refs.push((serial, out, hist, cpu));
            }
            let inputs: Vec<_> = histories.iter().collect();
            wo_sconv4_bf16_rows(
                &ctx,
                &pass,
                &tx,
                &w,
                &cw,
                &inputs,
                &y,
                None,
                add.then_some(&tr),
                rows,
                h,
            )?;
            pass.commit_wait()?;
            for (r, (serial, out, hist, cpu)) in refs.iter().enumerate() {
                let row = y.view(r * h, &[h])?;
                assert!(histories[r].raw_bytes() == serial.raw_bytes());
                assert!(row.raw_bytes() == out.raw_bytes());
                assert_close(&histories[r].to_f32()?, hist, 1e-5, 1e-5);
                assert_close(&row.to_f32()?, cpu, 1e-5, 1e-5);
            }
        }
    }
    Ok(())
}

/// Stagger the selected experts so tiles of all four widths appear in one
/// dispatch. A different order of accumulation can alter later routing.
#[cfg(target_os = "linux")]
#[test]
fn session_tiles_match_decode() -> Result<()> {
    let ctx = ctx();
    for ty in [GgmlType::Nvfp4, GgmlType::Q8_0] {
        check_session_tiles(&ctx, ty)?;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn check_session_tiles(ctx: &MetalContext, ty: GgmlType) -> Result<()> {
    let mut rng = StdRng::seed_from_u64(240);
    // One live channel in the final group for both session grids.
    let (rows, k, experts, h, ff) = (4usize, 8usize, 128usize, 2304usize, 65usize);
    let n = rows * k;
    let grid = GateGrid::new(ty, ff, true);
    let raw = random_moe_m8_blocks(&mut rng, ty, experts * 2 * ff * h);
    let weights = QWeight::from_bytes(ctx, &raw, ty, h, experts * 2 * ff)?;
    let x = Tensor::from_f32(ctx, &f32s(&mut rng, rows * h, -0.5, 0.5), &[rows, h])?;
    let scale = Tensor::from_f32(ctx, &f32s(&mut rng, experts, 0.05, 0.2), &[experts])?;
    let mut logits = f32s(&mut rng, rows * experts, -4.0, -2.0);
    for (r, row) in logits.chunks_exact_mut(experts).enumerate() {
        row[r..r + k].copy_from_slice(&f32s(&mut rng, k, 0.0, 3.0));
    }
    let logits = Tensor::from_f32(ctx, &logits, &[rows, experts])?;
    let ids = Tensor::zeros(ctx, &[n], DType::U32)?;
    let probs = Tensor::zeros(ctx, &[n], DType::F32)?;
    let grouped_ids = Tensor::zeros(ctx, &[n], DType::U32)?;
    let grouped_probs = Tensor::zeros(ctx, &[n], DType::F32)?;
    let sorted = Tensor::zeros(ctx, &[n], DType::U32)?;
    let tiles = Tensor::zeros(ctx, &[n, 4], DType::U32)?;
    let count = Tensor::zeros(ctx, &[12], DType::U32)?;
    let serial = Tensor::zeros(ctx, &[n, ff], DType::F32)?;
    let packed = Tensor::zeros(ctx, &[n, ff], DType::F32)?;
    let pass = ctx.begin_concurrent()?;
    router(ctx, &pass, &logits, None, &ids, &probs, rows, experts, k, 8.0)?;
    router_bucket_ex(
        ctx,
        &pass,
        &logits,
        None,
        &grouped_ids,
        &grouped_probs,
        &sorted,
        &tiles,
        &count,
        rows,
        experts,
        k,
        8.0,
        Some((grid.groups, down_m4_groups(ty, h))),
    )?;
    pass.memory_barrier_indirect()?;
    moe_gate_up_situ_ex(
        ctx,
        &pass,
        &x,
        &weights,
        &ids,
        Some(&scale),
        false,
        &serial,
        n,
        ff,
        k,
        4.0,
        25.0,
    )?;
    grid.encode(
        ctx,
        &pass,
        &x,
        &weights,
        &sorted,
        &tiles,
        &count,
        Some(16),
        Some(&scale),
        &packed,
        n,
        k,
        4.0,
        25.0,
    )?;
    pass.commit_wait()?;
    let ids = ids.to_u32()?;
    assert_eq!(ids, grouped_ids.to_u32()?);
    assert_eq!(probs.to_f32()?, grouped_probs.to_f32()?);
    crate::cpu_ref::assert_same_bits::<4>(
        packed.raw_bytes(),
        serial.raw_bytes(),
        format_args!("{ty:?} packed vs serial"),
    );

    // Check the activation independently of the serial GPU path. Decode
    // only the selected experts so the test needs one matrix of scratch.
    let x = x.to_f32()?;
    let scale = scale.to_f32()?;
    let stride = raw.len() / experts;
    let mut w = vec![0.0; 2 * ff * h];
    let mut expected = Vec::with_capacity(n * ff);
    for (rk, &id) in ids.iter().enumerate() {
        let e = id as usize;
        dequantize(ty, &raw[e * stride..(e + 1) * stride], &mut w)?;
        let row = &x[rk / k * h..(rk / k + 1) * h];
        let dot = |j: usize| {
            row.iter().zip(&w[j * h..(j + 1) * h]).map(|(a, b)| a * b).sum::<f32>()
                * scale[e]
        };
        for j in 0..ff {
            expected.push(cref::situ(dot(j), dot(ff + j), 4.0, 25.0));
        }
    }
    assert_close(&packed.to_f32()?, &expected, 1e-4, 1e-4);
    Ok(())
}

/// Force completely shared, partially shared and disjoint selections. Each
/// history must match serial decode even when a shared expert has a
/// different rank (and a different scale) for each session.
#[cfg(target_os = "linux")]
#[test]
fn session_down_matches_decode_and_cpu() -> Result<()> {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(241);
    let (experts, h) = (32usize, 131usize);
    for (ty, k, ff) in [
        (GgmlType::Nvfp4, 8, 1152),
        (GgmlType::Nvfp4, 4, 256),
        (GgmlType::Q8_0, 8, 256),
        (GgmlType::Q2_0, 8, 256),
        (GgmlType::Bf16, 4, 256),
        (GgmlType::Q4K, 8, 256),
        (GgmlType::Iq2Xs, 8, 256),
        (GgmlType::Mxfp4, 8, 256),
    ] {
        let raw = random_moe_m8_blocks(&mut rng, ty, experts * h * ff);
        let weights = QWeight::from_bytes(&ctx, &raw, ty, ff, experts * h)?;
        let mut cpu_w = vec![0.0; experts * h * ff];
        dequantize(ty, &raw, &mut cpu_w)?;
        let scales = f32s(&mut rng, experts, 0.05, 0.2);
        let scale = Tensor::from_f32(&ctx, &scales, &[experts])?;
        let conv = f32s(&mut rng, h * 4, -0.5, 0.5);
        let cw = Tensor::from_f32(&ctx, &conv, &[h, 4])?;
        for (rows, stride, scaled, per_pair) in [
            (2, 0, false, false),
            (3, 8, true, false),
            (4, 1, true, false),
            (4, 0, true, true),
        ] {
            let n = rows * k;
            let acts = f32s(&mut rng, n * ff, -0.05, 0.05);
            let x = Tensor::from_f32(&ctx, &acts, &[n, ff])?;
            let residual = f32s(&mut rng, rows * h, -0.5, 0.5);
            let res = Tensor::from_f32(&ctx, &residual, &[rows, h])?;
            let mut ids = Vec::with_capacity(n);
            for row in 0..rows {
                ids.extend((0..k).map(|i| (row * stride + (i + row) % k) as u32));
            }
            let ids_gpu =
                Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[n], DType::U32)?;
            let probs = f32s(&mut rng, n, 0.1, 1.0);
            let probs_gpu = Tensor::from_f32(&ctx, &probs, &[n])?;
            let packed = Tensor::zeros(&ctx, &[rows, h], DType::F32)?;
            let pass = ctx.begin_concurrent()?;
            let mut histories = Vec::new();
            let mut refs = Vec::new();
            for r in 0..rows {
                let history = f32s(&mut rng, 3 * h, -0.5, 0.5);
                histories.push(Tensor::from_f32(&ctx, &history, &[3, h])?);
                let serial = Tensor::from_f32(&ctx, &history, &[3, h])?;
                let out = Tensor::zeros(&ctx, &[h], DType::F32)?;
                let row_scale =
                    if per_pair { Some(scale.view(r * k, &[k])?) } else { None };
                moe_down_sum_sconv4_ex(
                    &ctx,
                    &pass,
                    &x.view(r * k * ff, &[k, ff])?,
                    &weights,
                    &ids_gpu.view(r * k, &[k])?,
                    &probs_gpu.view(r * k, &[k])?,
                    row_scale.as_ref().or(scaled.then_some(&scale)),
                    per_pair,
                    &out,
                    Some((&cw, &serial, &res.view(r * h, &[h])?)),
                    1,
                    k,
                    h,
                )?;
                refs.push((history, serial, out));
            }
            let inputs: Vec<_> = histories.iter().collect();
            moe_down_rows(
                &ctx,
                &pass,
                &x,
                &weights,
                &ids_gpu,
                &probs_gpu,
                scaled.then_some(&scale),
                per_pair,
                &packed,
                Some((&cw, &inputs, &res)),
                rows,
                k,
                h,
            )?;
            pass.commit_wait()?;
            for (r, (mut history, serial, out)) in refs.into_iter().enumerate() {
                let mut projection = vec![0.0f32; h];
                for rk in r * k..(r + 1) * k {
                    let e = ids[rk] as usize;
                    let w = probs[rk]
                        * if per_pair {
                            scales[rk]
                        } else if scaled {
                            scales[e]
                        } else {
                            1.0
                        };
                    for (c, acc) in projection.iter_mut().enumerate() {
                        let start = (e * h + c) * ff;
                        *acc += w * cpu_w[start..start + ff]
                            .iter()
                            .zip(&acts[rk * ff..])
                            .map(|(a, b)| a * b)
                            .sum::<f32>();
                    }
                }
                let mut cpu = cref::short_conv(
                    &projection,
                    &conv,
                    None,
                    &mut history,
                    1,
                    h,
                    4,
                    0,
                );
                for (v, skip) in cpu.iter_mut().zip(&residual[r * h..]) {
                    *v += skip;
                }
                let actual = packed.view(r * h, &[h])?;
                assert_close(&actual.to_f32()?, &cpu, 1e-4, 1e-4);
                assert_close(&histories[r].to_f32()?, &history, 1e-4, 1e-4);
                assert!(
                    histories[r].raw_bytes() == serial.raw_bytes(),
                    "history {rows}/{stride}/{r}"
                );
                assert!(
                    actual.raw_bytes() == out.raw_bytes(),
                    "output {rows}/{stride}/{r}"
                );
            }
        }
    }
    Ok(())
}

/// Verifies `inkling2_embed_iq1_m`, `inkling2_moe_iq1_m`, `inkling2_moe_down_sum_iq1_m`,
/// `inkling2_moe_down_m4_iq1_m`, and tiny subnormal super-scales `d = 2^-24` (`0x0001`).
#[test]
fn iq1_m_embed_moe_down_and_subnormal_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x1910_2601);
    let make_iq1_m = |rng: &mut StdRng,
                      cols: usize,
                      rows: usize,
                      fixed_d_bits: Option<u16>|
     -> (Vec<f32>, QWeight) {
        let bpr = cols / GgmlType::Iq1M.block_values();
        let bb = GgmlType::Iq1M.block_bytes();
        let mut raw = vec![0u8; rows * bpr * bb];
        for blk in raw.chunks_exact_mut(bb) {
            for b in blk.iter_mut() {
                *b = rng.r#gen();
            }
            let d_bits = fixed_d_bits.unwrap_or_else(|| {
                half::f16::from_f32(rng.gen_range(0.002f32..0.01)).to_bits()
            });
            for s in 0..4 {
                let nib = ((d_bits >> (4 * s)) & 0xf) as u8;
                blk[48 + 2 * s + 1] = (blk[48 + 2 * s + 1] & 0x0f) | (nib << 4);
            }
        }
        let mut f32_w = vec![0.0f32; rows * cols];
        dequantize(GgmlType::Iq1M, &raw, &mut f32_w).unwrap();
        let qw = QWeight::from_bytes(&ctx, &raw, GgmlType::Iq1M, cols, rows).unwrap();
        (f32_w, qw)
    };

    // 1. Embedding gather (`inkling2_embed_iq1_m`) on normal and subnormal `d = 2^-24`.
    for (fixed_d, atol, rtol) in
        [(None, 1e-6f32, 1e-6f32), (Some(0x0001u16), 1e-11, 1e-6)]
    {
        let (vocab, h) = (8usize, 256usize);
        let (w_f32, qw) = make_iq1_m(&mut rng, h, vocab, fixed_d);
        let ids = [0u32, 3, 7, 2];
        let tids = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&ids),
            &[ids.len()],
            DType::U32,
        )
        .unwrap();
        let out = Tensor::zeros(&ctx, &[ids.len(), h], DType::F32).unwrap();
        run(&ctx, |p| embed(&ctx, p, &tids, &qw, &out, ids.len()).unwrap());
        let want: Vec<f32> = ids
            .iter()
            .flat_map(|&id| {
                w_f32[id as usize * h..(id as usize + 1) * h].iter().copied()
            })
            .collect();
        if fixed_d.is_some() {
            let max_abs = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            assert!(max_abs > 1e-7, "subnormal embed expected non-zero values");
        }
        assert_close(&out.to_f32().unwrap(), &want, atol, rtol);
    }

    // 2. Routed projection (`inkling2_moe_iq1_m`) for both `k_exp_for_x > 0` and `0`.
    for (fixed_d, atol, rtol) in
        [(None, 1e-4f32, 1e-4f32), (Some(0x0001u16), 1e-10, 1e-4)]
    {
        let (rows, n_exp, k_exp, k_in, n_out) =
            (3usize, 6usize, 4usize, 256usize, 37usize);
        let rows_k = rows * k_exp;
        let (w_f32, qw) = make_iq1_m(&mut rng, k_in, n_exp * n_out, fixed_d);
        let ids: Vec<u32> = (0..rows_k).map(|i| (i % n_exp) as u32).collect();
        let tids =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[rows_k], DType::U32)
                .unwrap();

        for x_is_rk in [false, true] {
            let x_rows = if x_is_rk { rows_k } else { rows };
            let x = f32s(&mut rng, x_rows * k_in, -1.0, 1.0);
            let tx = Tensor::from_f32(&ctx, &x, &[x_rows, k_in]).unwrap();
            let ty = Tensor::zeros(&ctx, &[rows_k, n_out], DType::F32).unwrap();
            let k_for_x = if x_is_rk { 0 } else { k_exp };
            run(&ctx, |p| {
                moe_proj(&ctx, p, &tx, &qw, &tids, &ty, rows_k, n_out, k_for_x)
                    .unwrap();
            });
            let mut want = vec![0.0f32; rows_k * n_out];
            for rk in 0..rows_k {
                let x_idx = if x_is_rk { rk } else { rk / k_exp };
                let xr = &x[x_idx * k_in..(x_idx + 1) * k_in];
                let e = ids[rk] as usize;
                for o in 0..n_out {
                    want[rk * n_out + o] = w_f32[((e * n_out + o) * k_in)..][..k_in]
                        .iter()
                        .zip(xr)
                        .map(|(&a, &b)| a * b)
                        .sum();
                }
            }
            if fixed_d.is_some() {
                let max_abs = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                assert!(max_abs > 1e-7, "subnormal moe_proj expected non-zero values");
            }
            assert_close(&ty.to_f32().unwrap(), &want, atol, rtol);
        }
    }

    // 3. Down projection (`inkling2_moe_down_sum_iq1_m` for K_exp = 8 and 4, and
    //    `inkling2_moe_down_m4_iq1_m` for cnt = 1..6 and partial H = 69) plus
    //    subnormal `d = 2^-24` coverage across gate_up_situ, gu_m4, down_sum, down_m4.
    let (dn_h, dn_k, dn_exp) = (69usize, 256usize, 10usize);
    let dn_sc = f32s(&mut rng, dn_exp, 0.5, 1.5);
    let tdn_sc = Tensor::from_f32(&ctx, &dn_sc, &[dn_exp]).unwrap();
    for (fixed_d, atol, rtol) in
        [(None, 1e-3f32, 1e-3f32), (Some(0x0001u16), 1e-10, 1e-3)]
    {
        let (dn_f32, q_dn) = make_iq1_m(&mut rng, dn_k, dn_exp * dn_h, fixed_d);
        for dk in [8usize, 4usize] {
            let dr = 6usize;
            let drk = dr * dk;
            let mut dids = Vec::with_capacity(drk);
            let mut dw = Vec::with_capacity(drk);
            for r in 0..dr {
                for k in 0..dk {
                    let e = if k == 0 {
                        0
                    } else if k == 1 && r < 4 {
                        1
                    } else {
                        ((r + k) % dn_exp) as u32
                    };
                    dids.push(e);
                    dw.push(rng.gen_range(0.1f32..1.0));
                }
            }
            let tdids = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&dids),
                &[drk],
                DType::U32,
            )
            .unwrap();
            let tdw = Tensor::from_f32(&ctx, &dw, &[drk]).unwrap();
            let d_sorted = Tensor::zeros(&ctx, &[drk], DType::U32).unwrap();
            let d_tiles = Tensor::zeros(&ctx, &[drk * 4], DType::U32).unwrap();
            let d_ntiles = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();
            let x = f32s(&mut rng, drk * dn_k, -1.0, 1.0);
            let tx = Tensor::from_f32(&ctx, &x, &[drk, dn_k]).unwrap();
            let f_out = Tensor::zeros(&ctx, &[dr, dn_h], DType::F32).unwrap();
            let m4_down = Tensor::zeros(&ctx, &[drk, dn_h], DType::F32).unwrap();
            let m4_out = Tensor::zeros(&ctx, &[dr, dn_h], DType::F32).unwrap();
            run(&ctx, |p| {
                moe_down_sum(
                    &ctx,
                    p,
                    &tx,
                    &q_dn,
                    &tdids,
                    &tdw,
                    Some(&tdn_sc),
                    &f_out,
                    dr,
                    dk,
                    dn_h,
                )
                .unwrap();
                moe_bucket(
                    &ctx, p, &tdids, &d_sorted, &d_tiles, &d_ntiles, drk, dn_exp,
                )
                .unwrap();
                p.memory_barrier().unwrap();
                moe_down_m4(
                    &ctx, p, &tx, &q_dn, &d_sorted, &d_tiles, &d_ntiles, &m4_down, drk,
                    dn_h,
                )
                .unwrap();
                p.memory_barrier().unwrap();
                moe_sum(
                    &ctx,
                    p,
                    &m4_down,
                    &tdids,
                    &tdw,
                    Some(&tdn_sc),
                    &m4_out,
                    dr,
                    dk,
                    dn_h,
                )
                .unwrap();
            });
            let mut want = vec![0.0f32; dr * dn_h];
            for r in 0..dr {
                for k in 0..dk {
                    let rk = r * dk + k;
                    let e = dids[rk] as usize;
                    let w_eff = dw[rk] * dn_sc[e];
                    let xr = &x[rk * dn_k..(rk + 1) * dn_k];
                    for o in 0..dn_h {
                        let v: f32 = dn_f32[((e * dn_h + o) * dn_k)..][..dn_k]
                            .iter()
                            .zip(xr)
                            .map(|(&a, &b)| a * b)
                            .sum();
                        want[r * dn_h + o] += w_eff * v;
                    }
                }
            }
            if fixed_d.is_some() {
                let max_abs = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                assert!(max_abs > 1e-7, "subnormal down expected non-zero values");
            }
            assert_close(&f_out.to_f32().unwrap(), &want, atol, rtol);
            assert_close(&m4_out.to_f32().unwrap(), &want, atol, rtol);
        }
    }

    // 4. Tiny subnormal `d = 2^-24` through `moe_gate_up_situ` and `moe_gu_m4`
    //    hitting cnt = 1, 2, 3, 4, and 5.
    let (rows, n_exp, k_exp, h, ff) = (6usize, 8usize, 4usize, 256usize, 37usize);
    let rows_k = rows * k_exp;
    let mut ids = Vec::with_capacity(rows_k);
    for r in 0..rows {
        let e = match r {
            0 => [0u32, 1, 2, 3],
            1 => [0, 1, 2, 4],
            2 => [0, 1, 2, 5],
            3 => [0, 1, 3, 6],
            4 => [0, 4, 5, 6],
            _ => [7, 4, 5, 6],
        };
        ids.extend_from_slice(&e);
    }
    let (gu_f32, q_gu) = make_iq1_m(&mut rng, h, n_exp * 2 * ff, Some(0x0001u16));
    let x = f32s(&mut rng, rows * h, -1000.0, 1000.0);
    let tx = Tensor::from_f32(&ctx, &x, &[rows, h]).unwrap();
    let tids =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[rows_k], DType::U32)
            .unwrap();
    let sorted_rk = Tensor::zeros(&ctx, &[rows_k], DType::U32).unwrap();
    let tiles = Tensor::zeros(&ctx, &[rows_k * 4], DType::U32).unwrap();
    let n_tiles = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();
    let f_situ = Tensor::zeros(&ctx, &[rows_k, ff], DType::F32).unwrap();
    let g_situ = Tensor::zeros(&ctx, &[rows_k, ff], DType::F32).unwrap();
    run(&ctx, |p| {
        moe_gate_up_situ(
            &ctx, p, &tx, &q_gu, &tids, None, &f_situ, rows_k, ff, k_exp, 4.0, 25.0,
        )
        .unwrap();
        moe_bucket(&ctx, p, &tids, &sorted_rk, &tiles, &n_tiles, rows_k, n_exp)
            .unwrap();
        p.memory_barrier().unwrap();
        moe_gu_m4(
            &ctx, p, &tx, &q_gu, &sorted_rk, &tiles, &n_tiles, None, &g_situ, rows_k,
            ff, k_exp, 4.0, 25.0,
        )
        .unwrap();
    });
    let mut want = vec![0.0f32; rows_k * ff];
    for rk in 0..rows_k {
        let xr = &x[(rk / k_exp) * h..(rk / k_exp + 1) * h];
        let e = ids[rk] as usize;
        for j in 0..ff {
            let g: f32 = gu_f32[((e * 2 * ff + j) * h)..][..h]
                .iter()
                .zip(xr)
                .map(|(&a, &b)| a * b)
                .sum();
            let u: f32 = gu_f32[((e * 2 * ff + ff + j) * h)..][..h]
                .iter()
                .zip(xr)
                .map(|(&a, &b)| a * b)
                .sum();
            want[rk * ff + j] = cref::situ(g, u, 4.0, 25.0);
        }
    }
    let max_abs = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(max_abs > 1e-6, "subnormal gate_up_situ expected non-zero values");
    assert_close(&f_situ.to_f32().unwrap(), &want, 1e-8, 1e-3);
    assert_close(&g_situ.to_f32().unwrap(), &want, 1e-8, 1e-3);

    // 5. Matrix-unit grouped MoE (`inkling2_gemm_moe_{gu_situ,down}_iq1_m[_r128]`)
    //    when the device supports 16x16 cooperative matrices.
    if ctx.matrix_units() {
        let (rows, ne, k_exp, h, ff) = (16usize, 4usize, 2usize, 256usize, 256usize);
        let pairs = rows * k_exp;
        let (gu_f32, w_gu) = make_iq1_m(&mut rng, h, ne * 2 * ff, None);
        let (dn_f32, w_dn) = make_iq1_m(&mut rng, ff, ne * h, None);
        let x = f32s(&mut rng, rows * h, -0.5, 0.5);
        let exp_ids: Vec<u32> = (0..pairs).map(|i| (i % ne) as u32).collect();
        let exp_w = f32s(&mut rng, pairs, 0.2, 0.8);
        let tx = Tensor::from_f32(&ctx, &x, &[rows, h]).unwrap();
        let txb = Tensor::zeros(&ctx, &[rows, h], DType::BF16).unwrap();
        let tids = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&exp_ids),
            &[pairs],
            DType::U32,
        )
        .unwrap();
        let tw = Tensor::from_f32(&ctx, &exp_w, &[pairs]).unwrap();
        let t_pairs = Tensor::zeros(&ctx, &[pairs], DType::U32).unwrap();
        let max_tiles = pairs.div_ceil(64) + ne + 1;
        let t_tiles = Tensor::zeros(&ctx, &[3 * max_tiles], DType::U32).unwrap();
        let t_ntiles = Tensor::zeros(&ctx, &[12], DType::U32).unwrap();
        let t_mid = Tensor::zeros(&ctx, &[pairs, ff], DType::BF16).unwrap();
        let t_down = Tensor::zeros(&ctx, &[pairs, h], DType::F32).unwrap();
        let t_out = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();

        let bf = |v: f32| half::bf16::from_f32(v).to_f32();
        let xbf: Vec<f32> = x.iter().map(|&v| bf(v)).collect();
        let gubf: Vec<f32> = gu_f32.iter().map(|&v| bf(v)).collect();
        let dnbf: Vec<f32> = dn_f32.iter().map(|&v| bf(v)).collect();
        let mut want = vec![0.0f32; rows * h];
        for r in 0..rows {
            let xr = &xbf[r * h..(r + 1) * h];
            for s in 0..k_exp {
                let rk = r * k_exp + s;
                let e = exp_ids[rk] as usize;
                let mut mid = vec![0.0f32; ff];
                for j in 0..ff {
                    let g: f32 = gubf[((e * 2 * ff + j) * h)..][..h]
                        .iter()
                        .zip(xr)
                        .map(|(&a, &b)| a * b)
                        .sum();
                    let u: f32 = gubf[((e * 2 * ff + ff + j) * h)..][..h]
                        .iter()
                        .zip(xr)
                        .map(|(&a, &b)| a * b)
                        .sum();
                    mid[j] = bf(cref::situ(g, u, 4.0, 25.0));
                }
                for o in 0..h {
                    let v: f32 = dnbf[((e * h + o) * ff)..][..ff]
                        .iter()
                        .zip(&mid)
                        .map(|(&a, &b)| a * b)
                        .sum();
                    want[r * h + o] += exp_w[rk] * v;
                }
            }
        }
        for r128 in [false, true] {
            run(&ctx, |p| {
                moe_grouped_mu(
                    &ctx,
                    p,
                    &tx,
                    &txb,
                    &w_gu,
                    None,
                    &w_dn,
                    None,
                    &tids,
                    &tw,
                    &t_pairs,
                    &t_tiles,
                    &t_ntiles,
                    &t_mid,
                    &t_down,
                    &t_out,
                    rows,
                    h,
                    ff,
                    ne,
                    k_exp,
                    4.0,
                    25.0,
                    Some(r128),
                )
                .unwrap();
            });
            assert_close(&t_out.to_f32().unwrap(), &want, 1e-2, 1e-2);
        }
    }

    // 6. FP32 overflow replay in `sgemm_moe_iq1_m_m8` when activations exceed
    //    FP16 max (`> 65504.0`).
    if !ctx.matrix_units() && ctx.matrix8_f16() {
        let (rows, n, k) = (8usize, 64usize, 256usize);
        let (w_f32, qw) = make_iq1_m(&mut rng, k, n, None);
        let mut x = f32s(&mut rng, rows * k, -1.0, 1.0);
        for r in 0..rows {
            x[r * k] = 100_000.0;
            x[r * k + 1] = -100_000.0;
        }
        let tx = Tensor::from_f32(&ctx, &x, &[rows, k]).unwrap();
        let pairs: Vec<u32> = (0..rows as u32).collect();
        let tiles = [0u32, 0u32, rows as u32];
        let ntiles = [1u32];
        let t_pairs =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&pairs), &[rows], DType::U32)
                .unwrap();
        let t_tiles =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&tiles), &[3], DType::U32)
                .unwrap();
        let t_ntiles =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ntiles), &[1], DType::U32)
                .unwrap();
        let ty = Tensor::zeros(&ctx, &[rows, n], DType::F32).unwrap();
        let pipe = ctx
            .pipeline(sgemm_moe_m8_name(GgmlType::Iq1M).unwrap(), "", MslVersion::V3_1)
            .unwrap();
        run(&ctx, |p| {
            p.dispatch_at(
                &pipe,
                &[
                    tx.binding(),
                    qw.t.binding(),
                    ty.binding(),
                    t_pairs.binding(),
                    t_tiles.binding(),
                    t_ntiles.binding(),
                ],
                &[
                    &u32_bytes(n),
                    &u32_bytes(k),
                    &u32_bytes(qw.row_bytes),
                    &u32_bytes(0),
                ],
                Grid::Threadgroups {
                    groups: (n.div_ceil(128), 1, 1),
                    threadgroup: (256, 1, 1),
                },
            )
            .unwrap();
        });
        let mut want = vec![0.0f32; rows * n];
        for r in 0..rows {
            let xr = &x[r * k..(r + 1) * k];
            for o in 0..n {
                want[r * n + o] = w_f32[o * k..(o + 1) * k]
                    .iter()
                    .zip(xr)
                    .map(|(&a, &b)| a * b)
                    .sum();
            }
        }
        assert_close(&ty.to_f32().unwrap(), &want, 1e-1, 1e-4);
    }
}

// ---------------------------------------------------------------------------
// q8 K/V caches (`--kv-cache q8`): rows of `C` int8 values then `C / 32` f16
// scales (`kv_row_bytes`).

/// Reads q8 cache rows back to f32 on the CPU: the layout's specification.
fn q8_rows_to_f32(cache: &Tensor, c: usize) -> Vec<f32> {
    let row = kv_row_bytes(KvFormat::Q8, c);
    assert_eq!(cache.shape()[1], row);
    let bytes = cache.contents();
    let mut out = Vec::with_capacity(cache.shape()[0] * c);
    for r in bytes.chunks(row) {
        let (vals, scales) = r.split_at(c);
        for (i, &q) in vals.iter().enumerate() {
            let at = 2 * (i / KV_Q8_GROUP);
            let d = half::f16::from_le_bytes([scales[at], scales[at + 1]]).to_f32();
            out.push(f32::from(q as i8) * d);
        }
    }
    out
}

fn f16_tensor(ctx: &MetalContext, x: &[f32], shape: &[usize]) -> Tensor {
    let h: Vec<half::f16> = x.iter().map(|&v| half::f16::from_f32(v)).collect();
    Tensor::from_bytes(ctx, bytemuck::cast_slice(&h), shape, DType::F16).unwrap()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum();
    let na: f64 = a.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
    dot / (na * nb)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn kv_cache(ctx: &MetalContext, format: KvFormat, slots: usize, c: usize) -> Tensor {
    let (dtype, row) = kv_cache_layout(format, c).unwrap();
    Tensor::zeros(ctx, &[slots, row], dtype).unwrap()
}

/// One `kv_prep` input set (Inkling 2 Mini's 8 KV heads of 128): raw K/V,
/// conv weights, dynamic taps and histories.
struct KvInputs {
    k_raw: Tensor,
    v_raw: Tensor,
    k_w: Tensor,
    v_w: Tensor,
    k_dyn: Tensor,
    v_dyn: Tensor,
    k_hist: Vec<f32>,
    v_hist: Vec<f32>,
}

impl KvInputs {
    fn new(ctx: &MetalContext, rng: &mut StdRng, rows: usize, nkv: usize) -> Self {
        let (c, n_conv) = (nkv * 128, 4);
        let t = |rng: &mut StdRng, n: usize, shape: &[usize], lim: f32| {
            Tensor::from_f32(ctx, &f32s(rng, n, -lim, lim), shape).unwrap()
        };
        Self {
            k_raw: t(rng, rows * c, &[rows, c], 1.0),
            v_raw: t(rng, rows * c, &[rows, c], 1.0),
            k_w: t(rng, c * n_conv, &[c, n_conv], 0.5),
            v_w: t(rng, c * n_conv, &[c, n_conv], 0.5),
            k_dyn: t(rng, rows * nkv * n_conv, &[rows, nkv, n_conv], 0.5),
            v_dyn: t(rng, rows * nkv * n_conv, &[rows, nkv, n_conv], 0.5),
            k_hist: f32s(rng, c * (n_conv - 1), -0.5, 0.5),
            v_hist: f32s(rng, c * (n_conv - 1), -0.5, 0.5),
        }
    }

    /// Writes all rows into `k`/`v` from fresh copies of the histories,
    /// one decode step at a time (`kv_prep`) or as one prompt run
    /// (`kv_prep_prefill`).
    #[allow(clippy::too_many_arguments)]
    fn write(
        &self,
        ctx: &MetalContext,
        k: &Tensor,
        v: &Tensor,
        rows: usize,
        nkv: usize,
        is_swa: bool,
        pos0: usize,
        slots: usize,
        prefill: bool,
    ) {
        let c = nkv * 128;
        let kh = Tensor::from_f32(ctx, &self.k_hist, &[3, c]).unwrap();
        let vh = Tensor::from_f32(ctx, &self.v_hist, &[3, c]).unwrap();
        let (kd, vd) =
            if is_swa { (None, None) } else { (Some(&self.k_dyn), Some(&self.v_dyn)) };
        let (qk_clip, eps) = (22.627_417, 1e-6);
        run(ctx, |pass| {
            if prefill {
                kv_prep_prefill(
                    ctx,
                    pass,
                    &self.k_raw,
                    &self.v_raw,
                    &self.k_w,
                    &self.v_w,
                    kd,
                    vd,
                    &kh,
                    &vh,
                    k,
                    v,
                    rows,
                    nkv,
                    4,
                    is_swa,
                    pos0,
                    slots,
                    qk_clip,
                    eps,
                )
                .unwrap();
            } else {
                kv_prep(
                    ctx,
                    pass,
                    &self.k_raw,
                    &self.v_raw,
                    &self.k_w,
                    &self.v_w,
                    kd,
                    vd,
                    &kh,
                    &vh,
                    k,
                    v,
                    None,
                    None,
                    rows,
                    nkv,
                    4,
                    is_swa,
                    pos0,
                    slots,
                    qk_clip,
                    eps,
                )
                .unwrap();
            }
        });
    }
}

/// `kv_prep` and `kv_prep_prefill` write q8 rows that hold the f16 path's
/// values to within half a quantization step, with each 32-value group's
/// largest value at +-127, through a wrapping local ring and a dynamic-tap
/// global cache; the prompt-run writer is bit-identical to the decode one.
#[test]
fn kv_prep_q8_rows_quantize_the_f16_rows() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(2101);
    let nkv = 8;
    let c = nkv * 128;
    for (is_swa, rows, pos0, slots) in [(true, 50, 40, 64), (false, 37, 5, 64)] {
        let inputs = KvInputs::new(&ctx, &mut rng, rows, nkv);
        let (k16, v16) = (
            kv_cache(&ctx, KvFormat::Bf16, slots, c),
            kv_cache(&ctx, KvFormat::Bf16, slots, c),
        );
        let (k8, v8) = (
            kv_cache(&ctx, KvFormat::Q8, slots, c),
            kv_cache(&ctx, KvFormat::Q8, slots, c),
        );
        let (k8p, v8p) = (
            kv_cache(&ctx, KvFormat::Q8, slots, c),
            kv_cache(&ctx, KvFormat::Q8, slots, c),
        );
        inputs.write(&ctx, &k16, &v16, rows, nkv, is_swa, pos0, slots, false);
        inputs.write(&ctx, &k8, &v8, rows, nkv, is_swa, pos0, slots, false);
        inputs.write(&ctx, &k8p, &v8p, rows, nkv, is_swa, pos0, slots, true);
        assert_eq!(
            k8p.contents(),
            k8.contents(),
            "kv_prep_prefill q8 K (swa={is_swa})"
        );
        assert_eq!(
            v8p.contents(),
            v8.contents(),
            "kv_prep_prefill q8 V (swa={is_swa})"
        );

        let row = kv_row_bytes(KvFormat::Q8, c);
        for (f16, q8) in [(&k16, &k8), (&v16, &v8)] {
            let want = f16.to_f32().unwrap();
            let got = q8_rows_to_f32(q8, c);
            let bytes = q8.contents();
            let written: Vec<usize> = (pos0..pos0 + rows)
                .map(|p| if is_swa { p % slots } else { p })
                .collect();
            for slot in 0..slots {
                let vals = &bytes[slot * row..slot * row + c];
                if !written.contains(&slot) {
                    assert!(
                        bytes[slot * row..(slot + 1) * row].iter().all(|&b| b == 0)
                    );
                    continue;
                }
                for g in 0..c / KV_Q8_GROUP {
                    let at = slot * row + c + 2 * g;
                    let d =
                        half::f16::from_le_bytes([bytes[at], bytes[at + 1]]).to_f32();
                    let group =
                        slot * c + g * KV_Q8_GROUP..slot * c + (g + 1) * KV_Q8_GROUP;
                    let peak = vals[g * KV_Q8_GROUP..(g + 1) * KV_Q8_GROUP]
                        .iter()
                        .map(|&q| (q as i8).unsigned_abs())
                        .max()
                        .unwrap();
                    assert_eq!(
                        peak, 127,
                        "group {g} of slot {slot} does not reach +-127"
                    );
                    for i in group {
                        let err = (got[i] - want[i]).abs();
                        assert!(
                            err <= 0.5 * d * 1.001 + want[i].abs() * 1e-3,
                            "slot {slot} value {i}: q8 {} vs f16 {} (step {d})",
                            got[i],
                            want[i]
                        );
                    }
                }
            }
        }
    }
}

/// Checks `kv_prep` and `kv_prep_prefill` (both `n_conv = 4` and generic
/// `n_conv = 3`) directly against `cpu_ref::quantize_q8` across an all-zero
/// row (`amax == 0`), tiny (`1e-6`), and large (`1e4`) non-uniform group
/// scales.
#[test]
fn kv_prep_q8_matches_cpu_ref_and_handles_edge_cases() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(2103);
    let (nkv, hd) = (2usize, 128usize);
    let c = nkv * hd;
    let rows = 4usize;
    let slots = 8usize;
    let (qk_clip, eps) = (22.627_417f32, 1e-6f32);

    // Row 0: all zeros (tests amax == 0 -> d == 0, q == 0, no NaN).
    // Row 1..3: distinct per-32-group scales across tiny (1e-6) and large (1e4).
    let group_scales = [1e-6f32, 0.5, 10.0, 1e4, 1e-5, 2.0, 50.0, 5e3];
    let mut k_raw_v = vec![0.0f32; rows * c];
    let mut v_raw_v = vec![0.0f32; rows * c];
    for r in 1..rows {
        for (g, &sk) in group_scales[..c / KV_Q8_GROUP].iter().enumerate() {
            let sv = if g % 2 == 0 { 1e-3 } else { 2.0 };
            for i in 0..KV_Q8_GROUP {
                let idx = r * c + g * KV_Q8_GROUP + i;
                k_raw_v[idx] = rng.gen_range(-1.0..1.0) * sk;
                v_raw_v[idx] = rng.gen_range(-1.0..1.0) * sv;
            }
        }
    }

    // Zero conv weights/histories -> sconv output is `x / sqrt(n_conv + 1)`,
    // followed by L2 qk_clip on K (using high clip=1e6 so 1e4 groups stay
    // unclipped) and per-head RMSNorm on V.
    let high_clip = 1e6f32;
    for n_conv in [4usize, 3usize] {
        let scale = 1.0f32 / ((n_conv + 1) as f32).sqrt();
        let k_raw = Tensor::from_f32(&ctx, &k_raw_v, &[rows, c]).unwrap();
        let v_raw = Tensor::from_f32(&ctx, &v_raw_v, &[rows, c]).unwrap();
        let k_w = Tensor::zeros(&ctx, &[c, n_conv], DType::F32).unwrap();
        let v_w = Tensor::zeros(&ctx, &[c, n_conv], DType::F32).unwrap();

        let k8 = kv_cache(&ctx, KvFormat::Q8, slots, c);
        let v8 = kv_cache(&ctx, KvFormat::Q8, slots, c);
        let k8p = kv_cache(&ctx, KvFormat::Q8, slots, c);
        let v8p = kv_cache(&ctx, KvFormat::Q8, slots, c);
        for (prefill, kc, vc) in [(false, &k8, &v8), (true, &k8p, &v8p)] {
            let kh = Tensor::zeros(&ctx, &[n_conv - 1, c], DType::F32).unwrap();
            let vh = Tensor::zeros(&ctx, &[n_conv - 1, c], DType::F32).unwrap();
            run(&ctx, |pass| {
                if prefill {
                    kv_prep_prefill(
                        &ctx, pass, &k_raw, &v_raw, &k_w, &v_w, None, None, &kh, &vh,
                        kc, vc, rows, nkv, n_conv, true, 0, slots, high_clip, eps,
                    )
                    .unwrap();
                } else {
                    kv_prep(
                        &ctx, pass, &k_raw, &v_raw, &k_w, &v_w, None, None, &kh, &vh,
                        kc, vc, None, None, rows, nkv, n_conv, true, 0, slots,
                        high_clip, eps,
                    )
                    .unwrap();
                }
            });
        }
        assert_eq!(
            k8p.contents(),
            k8.contents(),
            "n_conv={n_conv} K prefill vs decode"
        );
        assert_eq!(
            v8p.contents(),
            v8.contents(),
            "n_conv={n_conv} V prefill vs decode"
        );

        let row_b = kv_row_bytes(KvFormat::Q8, c);
        let k_bytes = k8.contents();
        let v_bytes = v8.contents();
        assert!(k_bytes[..row_b].iter().all(|&b| b == 0), "zero K row not all zero");
        assert!(v_bytes[..row_b].iter().all(|&b| b == 0), "zero V row not all zero");

        for r in 1..rows {
            let mut k_cpu = vec![0.0f32; c];
            let mut v_cpu = vec![0.0f32; c];
            for kh in 0..nkv {
                let off = r * c + kh * hd;
                let ks: Vec<f32> =
                    k_raw_v[off..off + hd].iter().map(|&x| x * scale).collect();
                let k_tot: f32 = ks.iter().map(|&x| x * x).sum();
                let kf = (high_clip / (k_tot.sqrt() + 1e-6)).clamp(0.0, 1.0);
                for i in 0..hd {
                    k_cpu[kh * hd + i] = ks[i] * kf;
                }
                let vs: Vec<f32> =
                    v_raw_v[off..off + hd].iter().map(|&x| x * scale).collect();
                let v_tot: f32 = vs.iter().map(|&x| x * x).sum();
                let vf = 1.0 / (v_tot / (hd as f32) + eps).sqrt();
                for i in 0..hd {
                    v_cpu[kh * hd + i] = vs[i] * vf;
                }
            }
            for (tag, cpu_row, gpu_bytes) in
                [("K", &k_cpu, k_bytes), ("V", &v_cpu, v_bytes)]
            {
                let (want_q, want_s) =
                    crate::cpu_ref::quantize_q8(cpu_row, KV_Q8_GROUP);
                let got_row = &gpu_bytes[r * row_b..(r + 1) * row_b];
                for (g, &ws) in want_s.iter().enumerate() {
                    let at = c + 2 * g;
                    let gs = half::f16::from_le_bytes([got_row[at], got_row[at + 1]]);
                    assert!(
                        gs.to_bits().abs_diff(ws.to_bits()) <= 1,
                        "n_conv={n_conv} {tag} r={r} g={g}: scale {gs:?} vs {ws:?}"
                    );
                }
                for i in 0..c {
                    let gq = got_row[i] as i8;
                    let wq = want_q[i];
                    assert!(
                        (i16::from(gq) - i16::from(wq)).abs() <= 1,
                        "n_conv={n_conv} {tag} r={r} i={i}: code {gq} vs {wq}"
                    );
                }
            }
        }
    }
    let _ = qk_clip;
}

/// Every Inkling 2 attention kernel reachable on M1-M4 reads a q8 cache as
/// the f16 cache of its dequantized values (to f16 rounding), and stays
/// within q8's error of the f16 cache the same inputs write: decode (m = 1)
/// and verify (m = 4) through split-K fused and table-bias kernels, prompt
/// runs through the m8 and scalar kernels, local and global layers, short
/// and long (BK = 64 and BK > 64 split) global contexts.
#[test]
fn attention_q8_cache_matches_f16_cache_decode_verify_and_prefill() {
    let ctx = ctx();
    let m8 = attention_m8_split_supported(&ctx);
    let m8_prefill = !ctx.matrix_units()
        && ctx.matrix8_f16()
        && ctx.max_workgroup_invocations() >= 256;
    let mut rng = StdRng::seed_from_u64(2102);
    let (nh, nkv, hd, rel_len, ext, window) = (24, 8, 128, 16, 256, 256);
    let c = nkv * hd;
    let (qk_clip, rel_clip_thr) = (22.627_417f32, 4.0f32);
    let (mut worst_cos, mut worst_read, mut worst_q8) = (1.0f64, 0.0f32, 0.0f32);
    for (is_swa, total, slots) in [
        (true, 600, window + 64),
        (false, 64, 64),
        (false, 300, 300),
        (false, 2051, 2051),
        (false, 2100, 2100),
    ] {
        let (lf, la) = if is_swa { (0, 0.0) } else { (128, 0.1f32) };
        let inputs = KvInputs::new(&ctx, &mut rng, total, nkv);
        let (k16, v16) = (
            kv_cache(&ctx, KvFormat::Bf16, slots, c),
            kv_cache(&ctx, KvFormat::Bf16, slots, c),
        );
        let (k8, v8) = (
            kv_cache(&ctx, KvFormat::Q8, slots, c),
            kv_cache(&ctx, KvFormat::Q8, slots, c),
        );
        inputs.write(&ctx, &k16, &v16, total, nkv, is_swa, 0, slots, false);
        inputs.write(&ctx, &k8, &v8, total, nkv, is_swa, 0, slots, false);
        assert_eq!(kv_cache_format(&k8, &v8, nkv).unwrap(), KvFormat::Q8);
        assert_eq!(kv_cache_format(&k16, &v16, nkv).unwrap(), KvFormat::Bf16);
        let kdq = f16_tensor(&ctx, &q8_rows_to_f32(&k8, c), &[slots, c]);
        let vdq = f16_tensor(&ctx, &q8_rows_to_f32(&v8, c), &[slots, c]);

        let q_clip =
            Tensor::from_f32(&ctx, &f32s(&mut rng, nh * hd, 0.5, 1.5), &[nh, hd])
                .unwrap();
        let rel_bias = f32s(&mut rng, ext * rel_len, -0.3, 0.3);
        let tw_rb = QWeight::from_bytes(
            &ctx,
            bytemuck::cast_slice(&rel_bias),
            GgmlType::F32,
            rel_len,
            ext,
        )
        .unwrap();
        let trc = Tensor::from_f32(
            &ctx,
            &f32s(&mut rng, nh * rel_len, 0.5, 1.5),
            &[nh, rel_len],
        )
        .unwrap();
        let tpart =
            Tensor::zeros(&ctx, &[8, nh, ATTN_SPLIT_MAX_CHUNKS, 130], DType::F32)
                .unwrap();

        // (name, rows): every kernel runs the last `rows` positions.
        // The scalar split kernel uses table bias here because `attention_split_rel`
        // stays f16-only (model routing takes `m8_split_rel` instead).
        let mut cases: Vec<(&str, usize)> =
            vec![("split_table", 1), ("split_table", 4), ("fused_table", 9)];
        if m8 {
            cases.extend([
                ("m8_split_rel", 1),
                ("m8_split_rel", 2),
                ("m8_split_rel", 3),
                ("m8_split_rel", 4),
                ("m8_split_rel", 8),
                ("m8_split_table", 4),
            ]);
        }
        if m8_prefill {
            cases.extend([("m8_rel", 40), ("m8_table", 40)]);
        }
        for (name, rows) in cases {
            let pos0 = total - rows;
            let q = Tensor::from_f32(
                &ctx,
                &f32s(&mut rng, rows * nh * hd, -2.0, 2.0),
                &[rows, nh * hd],
            )
            .unwrap();
            let r = Tensor::from_f32(
                &ctx,
                &f32s(&mut rng, rows * nh * rel_len, -1.5, 1.5),
                &[rows, nh * rel_len],
            )
            .unwrap();
            let sinks = Tensor::from_f32(
                &ctx,
                &f32s(&mut rng, rows * nh, -0.5, 0.5),
                &[rows, nh],
            )
            .unwrap();
            let gate = Tensor::from_f32(
                &ctx,
                &f32s(&mut rng, rows * nh * hd, -2.0, 2.0),
                &[rows, nh * hd],
            )
            .unwrap();
            let table = Tensor::zeros(&ctx, &[rows, nh * ext], DType::F32).unwrap();
            run(&ctx, |pass| {
                rel_bias_clipped_ext(
                    &ctx,
                    pass,
                    &r,
                    &tw_rb,
                    &table,
                    Some(&trc),
                    rows * nh,
                    nh,
                    ext,
                    rel_clip_thr,
                    pos0,
                    lf,
                    la,
                )
                .unwrap();
            });
            let attend = |k: &Tensor, v: &Tensor| -> Vec<f32> {
                let out = Tensor::zeros(&ctx, &[rows, nh * hd], DType::F32).unwrap();
                let (g, qc) = (Some(&gate), Some(&q_clip));
                run(&ctx, |pass| {
                    match name {
                        "split_table" => attention_split_fused(
                            &ctx, pass, &q, k, v, &table, &sinks, &tpart, &out, g, qc,
                            rows, nh, nkv, pos0, slots, is_swa, window, ext, qk_clip,
                            lf, la,
                        ),
                        "fused_table" => attention_fused(
                            &ctx, pass, &q, k, v, &table, &sinks, &out, g, qc, rows,
                            nh, nkv, pos0, slots, is_swa, window, ext, qk_clip, lf, la,
                        ),
                        "m8_split_rel" => attention_m8_split_rel(
                            &ctx,
                            pass,
                            &q,
                            k,
                            v,
                            &r,
                            &tw_rb,
                            Some(&trc),
                            &sinks,
                            &tpart,
                            &out,
                            g,
                            qc,
                            rows,
                            nh,
                            nkv,
                            pos0,
                            slots,
                            is_swa,
                            window,
                            ext,
                            qk_clip,
                            rel_clip_thr,
                            lf,
                            la,
                        ),
                        "m8_split_table" => attention_m8_split(
                            &ctx, pass, &q, k, v, &table, &sinks, &tpart, &out, g, qc,
                            rows, nh, nkv, pos0, slots, is_swa, window, ext, qk_clip,
                            lf, la,
                        ),
                        "m8_rel" => attention_m8_rel(
                            &ctx,
                            pass,
                            &q,
                            k,
                            v,
                            &r,
                            &tw_rb,
                            Some(&trc),
                            &sinks,
                            &out,
                            g,
                            qc,
                            rows,
                            nh,
                            nkv,
                            pos0,
                            slots,
                            is_swa,
                            window,
                            ext,
                            qk_clip,
                            rel_clip_thr,
                            lf,
                            la,
                        ),
                        "m8_table" => attention_m8(
                            &ctx, pass, &q, k, v, &table, &sinks, &out, g, qc, rows,
                            nh, nkv, pos0, slots, is_swa, window, ext, qk_clip, lf, la,
                        ),
                        other => unreachable!("{other}"),
                    }
                    .unwrap();
                });
                out.to_f32().unwrap()
            };
            let got = attend(&k8, &v8);
            let dequant = attend(&kdq, &vdq);
            let f16 = attend(&k16, &v16);
            let case = format!("{name} rows={rows} swa={is_swa} keys={total}");
            let scale = f16.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            assert!(scale > 0.05, "{case}: degenerate output");
            let read_err = max_abs_diff(&got, &dequant);
            assert!(
                read_err <= 2e-3 * scale.max(1.0),
                "{case}: q8 read error {read_err}"
            );
            let cos = cosine(&got, &f16);
            let q8_err = max_abs_diff(&got, &f16);
            assert!(cos > 0.999, "{case}: cosine {cos} against the f16 cache");
            assert!(
                q8_err <= 0.05 * scale,
                "{case}: q8 error {q8_err} (output scale {scale})"
            );
            worst_cos = worst_cos.min(cos);
            worst_read = worst_read.max(read_err / scale);
            worst_q8 = worst_q8.max(q8_err / scale);
        }
    }
    eprintln!(
        "q8 attention: worst cosine {worst_cos:.6} against f16 caches, \
         worst max |err| {worst_q8:.3e} (q8 vs f16) and {worst_read:.3e} \
         (q8 vs dequantized f16) of the largest output"
    );
}

/// Grouped continuous-batching (`combine_sessions`) over `KvFormat::Q8` caches
/// matches ungrouped per-session Q8 attention bit-for-bit across direct and
/// split-K rows.
#[test]
fn attention_sessions_q8_mix_direct_and_split_rows() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(2104);
    let positions = [63usize, 0, 127, 125];
    let (rows, nh, nkv, cap, ext) = (positions.len(), 6, 2, 128, 64);
    let width = nh * 128;
    let c = nkv * 128;
    let inputs = KvInputs::new(&ctx, &mut rng, cap, nkv);
    let (kc, vc) =
        (kv_cache(&ctx, KvFormat::Q8, cap, c), kv_cache(&ctx, KvFormat::Q8, cap, c));
    inputs.write(&ctx, &kc, &vc, cap, nkv, false, 0, cap, false);

    let mut random =
        |len| Tensor::from_f32(&ctx, &f32s(&mut rng, len, -0.5, 0.5), &[len]).unwrap();
    let q = random(rows * width);
    let gate = random(rows * width);
    let sinks = random(rows * nh);
    let table = random(rows * nh * ext);
    let stride = nh * ATTN_SPLIT_MAX_CHUNKS * PARTIAL_WIDTH;
    let scratch = Tensor::zeros(&ctx, &[rows * stride], DType::F32).unwrap();

    let execute = |grouped: bool| -> Vec<f32> {
        let out = Tensor::zeros(&ctx, &[rows, width], DType::F32).unwrap();
        let pass = ctx.begin_concurrent().unwrap();
        let mut counts = [0; 4];
        let mut used = 0;
        for (i, pos) in positions.into_iter().enumerate() {
            let row = |t: &Tensor, w: usize| t.view(i * w, &[w]).unwrap();
            attention_split_inner::<true>(
                grouped.then_some(&mut counts[i]),
                &ctx,
                &pass,
                &row(&q, width),
                &kc,
                &vc,
                &row(&table, nh * ext),
                &row(&sinks, nh),
                &scratch.view(used, &[stride]).unwrap(),
                &row(&out, width),
                Some(&row(&gate, width)),
                None,
                None,
                1,
                nh,
                nkv,
                pos,
                cap,
                false,
                0,
                ext,
                22.627_417,
                0,
                0.0,
            )
            .unwrap();
            if grouped {
                used += counts[i] * nh * PARTIAL_WIDTH;
            } else {
                pass.memory_barrier().unwrap();
            }
        }
        if grouped {
            pass.memory_barrier().unwrap();
            combine_sessions(&ctx, &pass, &scratch, &out, &gate, nh, &counts).unwrap();
        }
        pass.commit_wait().unwrap();
        out.to_f32().unwrap()
    };
    assert_eq!(execute(true), execute(false));
}

/// Format validation rejects mismatched K/V dtypes, non-group-aligned widths,
/// `Nvfp4`, and Q8 caches passed into F16-only kernels (`kv_store`,
/// `attention_split_rel`).
#[test]
fn kv_q8_format_validation_and_f16_only_guards() {
    let ctx = ctx();
    assert!(kv_cache_layout(KvFormat::Nvfp4, 128).is_err());
    assert!(kv_cache_layout(KvFormat::Q8, 48).is_err());
    let k_q8 = kv_cache(&ctx, KvFormat::Q8, 8, 128);
    let v_q8 = kv_cache(&ctx, KvFormat::Q8, 8, 128);
    let k_f16 = kv_cache(&ctx, KvFormat::Bf16, 8, 128);
    assert!(kv_cache_format(&k_q8, &k_f16, 1).is_err());
    assert!(kv_cache_format(&k_q8, &v_q8, 2).is_err());

    let zeros = Tensor::zeros(&ctx, &[1, 128], DType::F32).unwrap();
    let pass = ctx.begin().unwrap();
    assert!(
        kv_store(&ctx, &pass, &zeros, &zeros, &k_q8, &v_q8, 1, 128, 0, 8, false)
            .is_err()
    );
    pass.commit_wait().unwrap();
}

/// Inkling 2 Mini sized experts (`H = 2304`, `ff = 1152`, eight of 64
/// experts a token): ms a call and GB/s over the expert weights a call
/// reads, for decode (`moe_gate_up_situ`, `moe_down_sum`) and grouped
/// verification (`moe_gu_m4`, `moe_down_m4` at 4 and 8 tokens).
#[test]
#[ignore = "timing only"]
fn moe_iq2_gate_up_and_q2_0_down_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x7171_2026);
    let (h, ff, n_exp, k_exp) = (2304usize, 1152usize, 64usize, 8usize);
    // Random rows tiled across every expert: bandwidth does not depend on values.
    let tiled = |rng: &mut StdRng, ty: GgmlType, cols: usize, rows: usize| {
        let bpr = ty.row_bytes(cols).unwrap();
        let mut tile: Vec<u8> = (0..256 * bpr).map(|_| rng.r#gen()).collect();
        for blk in tile.chunks_exact_mut(ty.block_bytes()) {
            let d = half::f16::from_f32(rng.gen_range(0.002f32..0.01)).to_bits();
            blk[0..2].copy_from_slice(&d.to_le_bytes());
        }
        let total = rows * bpr;
        let mut raw = Vec::with_capacity(total);
        while raw.len() < total {
            let left = total - raw.len();
            raw.extend_from_slice(&tile[..left.min(tile.len())]);
        }
        QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap()
    };
    let best_of = |f: &dyn Fn(&ComputePass<'_>), calls: usize| {
        // Warm passes first: the GPU clock ramps up over the first few.
        let mut best = f64::MAX;
        for rep in 0..30 {
            let pass = ctx.begin().unwrap();
            f(&pass);
            let t = std::time::Instant::now();
            pass.commit_wait().unwrap();
            if rep >= 3 {
                best = best.min(t.elapsed().as_secs_f64() / calls as f64);
            }
        }
        best
    };
    let u32s = |v: &[u32]| {
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(v), &[v.len()], DType::U32)
            .unwrap()
    };
    // Eight disjoint expert sets so that consecutive calls never share weights.
    let decode_ids: Vec<Tensor> = (0..8u32)
        .map(|c| u32s(&(0..8u32).map(|k| 8 * c + k).collect::<Vec<_>>()))
        .collect();
    let exp_w = Tensor::from_f32(&ctx, &vec![0.125f32; k_exp], &[k_exp]).unwrap();
    let x1 = Tensor::from_f32(&ctx, &f32s(&mut rng, h, -1.0, 1.0), &[1, h]).unwrap();
    let situ1 = Tensor::zeros(&ctx, &[k_exp, ff], DType::F32).unwrap();
    let mid1 =
        Tensor::from_f32(&ctx, &f32s(&mut rng, k_exp * ff, -1.0, 1.0), &[k_exp, ff])
            .unwrap();
    let out1 = Tensor::zeros(&ctx, &[1, h], DType::F32).unwrap();

    let gu_types = [
        GgmlType::Iq2Xs,
        GgmlType::Iq2S,
        GgmlType::Iq2Xxs,
        GgmlType::Iq1S,
        GgmlType::Iq1M,
        GgmlType::Nvfp4,
    ];
    for ty in gu_types {
        let gu = tiled(&mut rng, ty, h, n_exp * 2 * ff);
        let call_bytes = (k_exp * 2 * ff * gu.row_bytes) as f64;
        let t = best_of(
            &|p| {
                for ids in &decode_ids {
                    moe_gate_up_situ(
                        &ctx, p, &x1, &gu, ids, None, &situ1, k_exp, ff, k_exp, 4.0,
                        25.0,
                    )
                    .unwrap();
                }
            },
            decode_ids.len(),
        );
        eprintln!(
            "gu {ty:?} decode m=1: {:7.1} us {:6.1} GB/s",
            t * 1e6,
            call_bytes / t / 1e9
        );
    }
    let dn = tiled(&mut rng, GgmlType::Q2_0, ff, n_exp * h);
    let call_bytes = (k_exp * h * dn.row_bytes) as f64;
    let t = best_of(
        &|p| {
            for ids in &decode_ids {
                moe_down_sum(
                    &ctx, p, &mid1, &dn, ids, &exp_w, None, &out1, 1, k_exp, h,
                )
                .unwrap();
            }
        },
        decode_ids.len(),
    );
    eprintln!(
        "down Q2_0 decode m=1: {:7.1} us {:6.1} GB/s",
        t * 1e6,
        call_bytes / t / 1e9
    );

    // Grouped verification: random experts a token out of `pool`, bucketed
    // once up front. A pool of all 64 experts gives mostly one-token tiles;
    // a pool of 10 gives tiles of about 3 (4 rows) and 6 (8 rows) tokens.
    for (rows, pool) in [(4usize, n_exp), (8, n_exp), (4, 10), (8, 10)] {
        let rows_k = rows * k_exp;
        let sets: Vec<(Tensor, Tensor, Tensor, usize)> = (0..4)
            .map(|_| {
                let mut ids = Vec::with_capacity(rows_k);
                for _ in 0..rows {
                    let mut pick: Vec<u32> = Vec::new();
                    while pick.len() < k_exp {
                        let e = rng.gen_range(0..pool as u32);
                        if !pick.contains(&e) {
                            pick.push(e);
                        }
                    }
                    ids.extend_from_slice(&pick);
                }
                let mut uniq = ids.clone();
                uniq.sort_unstable();
                uniq.dedup();
                let tids = u32s(&ids);
                let sorted = Tensor::zeros(&ctx, &[rows_k], DType::U32).unwrap();
                let tiles = Tensor::zeros(&ctx, &[rows_k * 4], DType::U32).unwrap();
                let n_tiles = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();
                run(&ctx, |p| {
                    moe_bucket(&ctx, p, &tids, &sorted, &tiles, &n_tiles, rows_k, n_exp)
                        .unwrap()
                });
                (sorted, tiles, n_tiles, uniq.len())
            })
            .collect();
        let uniq: usize = sets.iter().map(|s| s.3).sum();
        let xm =
            Tensor::from_f32(&ctx, &f32s(&mut rng, rows * h, -1.0, 1.0), &[rows, h])
                .unwrap();
        let situm = Tensor::zeros(&ctx, &[rows_k, ff], DType::F32).unwrap();
        let midm = Tensor::from_f32(
            &ctx,
            &f32s(&mut rng, rows_k * ff, -1.0, 1.0),
            &[rows_k, ff],
        )
        .unwrap();
        let downm = Tensor::zeros(&ctx, &[rows_k, h], DType::F32).unwrap();
        for ty in gu_types {
            let gu = tiled(&mut rng, ty, h, n_exp * 2 * ff);
            let bytes = (uniq * 2 * ff * gu.row_bytes) as f64 / sets.len() as f64;
            let t = best_of(
                &|p| {
                    for (sorted, tiles, n_tiles, _) in &sets {
                        moe_gu_m4(
                            &ctx, p, &xm, &gu, sorted, tiles, n_tiles, None, &situm,
                            rows_k, ff, k_exp, 4.0, 25.0,
                        )
                        .unwrap();
                    }
                },
                sets.len(),
            );
            eprintln!(
                "gu {ty:?} m4 rows={rows} pool={pool}: {:7.1} us {:6.1} GB/s",
                t * 1e6,
                bytes / t / 1e9
            );
        }
        let bytes = (uniq * h * dn.row_bytes) as f64 / sets.len() as f64;
        let t = best_of(
            &|p| {
                for (sorted, tiles, n_tiles, _) in &sets {
                    moe_down_m4(
                        &ctx, p, &midm, &dn, sorted, tiles, n_tiles, &downm, rows_k, h,
                    )
                    .unwrap();
                }
            },
            sets.len(),
        );
        eprintln!(
            "down Q2_0 m4 rows={rows} pool={pool}: {:7.1} us {:6.1} GB/s",
            t * 1e6,
            bytes / t / 1e9
        );
    }
}

/// CPU Splash INT8 per-32 activation quantizer matching `int8_act.glsl`.
fn cpu_quant_i8_g32(x: &[f32], rows: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    let min_amax = f32::from_bits(0x0d80_0000);
    let groups = k / 32;
    let mut qs = vec![0i8; rows * k];
    let mut sx = vec![0.0f32; rows * groups];
    for r in 0..rows {
        for g in 0..groups {
            let base = r * k + g * 32;
            let mut amax = 0.0f32;
            let mut fault = false;
            for j in 0..32 {
                let v = x[base + j];
                if !v.is_finite() {
                    fault = true;
                } else {
                    amax = amax.max(v.abs());
                }
            }
            if fault {
                sx[r * groups + g] = f32::from_bits(0x7fc0_0000);
                continue;
            }
            let coded = amax > min_amax && amax.is_finite();
            let scale = if coded { amax / 127.0 } else { 0.0 };
            let inv = if coded { 127.0 / amax } else { 0.0 };
            sx[r * groups + g] = scale;
            for j in 0..32 {
                let v = x[base + j];
                qs[base + j] = (v * inv).clamp(-127.0, 127.0).round_ties_even() as i8;
            }
        }
    }
    (qs, sx)
}

/// Builds random raw Q8_0 weights `[rows, cols]` along with their exact
/// `(qs_i8, d_f32)` blocks for Splash INT8 CPU reference checks.
fn make_q8_0_weight(
    ctx: &MetalContext,
    rng: &mut StdRng,
    cols: usize,
    rows: usize,
) -> (QWeight, Vec<i8>, Vec<f32>) {
    let blocks = cols / 32;
    let mut raw = vec![0u8; rows * blocks * 34];
    let mut qs = vec![0i8; rows * cols];
    let mut ds = vec![0.0f32; rows * blocks];
    for r in 0..rows {
        for b in 0..blocks {
            let d = half::f16::from_f32(rng.gen_range(0.002f32..0.02));
            let off = (r * blocks + b) * 34;
            raw[off..off + 2].copy_from_slice(&d.to_bits().to_le_bytes());
            ds[r * blocks + b] = d.to_f32();
            for j in 0..32 {
                let q = rng.gen_range(-127i8..=127i8);
                raw[off + 2 + j] = q as u8;
                qs[r * cols + b * 32 + j] = q;
            }
        }
    }
    let qw = QWeight::from_bytes(ctx, &raw, GgmlType::Q8_0, cols, rows).unwrap();
    (qw, qs, ds)
}

/// CPU Splash INT8 dot product matching `inkling2_gemm_i8.comp`: accumulates
/// `sx[g] * (d[g] * sum_j(q_x * q_w))` per 32-element group in F32.
fn cpu_i8_q8_0_dot(qx: &[i8], sx: &[f32], qw: &[i8], dw: &[f32], k: usize) -> f32 {
    let groups = k / 32;
    let mut acc = 0.0f32;
    for g in 0..groups {
        let mut s = 0i32;
        let base = g * 32;
        for j in 0..32 {
            s += i32::from(qx[base + j]) * i32::from(qw[base + j]);
        }
        acc += sx[g] * (dw[g] * s as f32);
    }
    acc
}

#[allow(clippy::too_many_arguments)]
fn cpu_moe_i8_mid_ref(
    x: &[f32],
    gu_q: &[i8],
    gu_d: &[f32],
    gu_scale: Option<&[f32]>,
    exp_ids: &[u32],
    slot_of: Option<&[u32]>,
    rows: usize,
    h: usize,
    ff: usize,
    k_exp: usize,
    beta: f32,
    lb: f32,
) -> (Vec<i8>, Vec<f32>) {
    let (xq, xs) = cpu_quant_i8_g32(x, rows, h);
    let total_pairs = rows * k_exp;
    let h_g = h / 32;
    let mut mid = vec![0.0f32; total_pairs * ff];
    for p in 0..total_pairs {
        let r = p / k_exp;
        let e = exp_ids[p] as usize;
        let mapped = slot_of.map_or(e as u32, |t| t[e]);
        if mapped == u32::MAX {
            continue;
        }
        let slot = mapped as usize;
        let sc = gu_scale.map_or(1.0, |s| s[e]);
        for c in 0..ff {
            let g_row = slot * 2 * ff + c;
            let u_row = slot * 2 * ff + ff + c;
            let g_raw = cpu_i8_q8_0_dot(
                &xq[r * h..(r + 1) * h],
                &xs[r * h_g..(r + 1) * h_g],
                &gu_q[g_row * h..(g_row + 1) * h],
                &gu_d[g_row * h_g..(g_row + 1) * h_g],
                h,
            );
            let u_raw = cpu_i8_q8_0_dot(
                &xq[r * h..(r + 1) * h],
                &xs[r * h_g..(r + 1) * h_g],
                &gu_q[u_row * h..(u_row + 1) * h],
                &gu_d[u_row * h_g..(u_row + 1) * h_g],
                h,
            );
            mid[p * ff + c] = cref::situ(g_raw * sc, u_raw * sc, beta, lb);
        }
    }
    cpu_quant_i8_g32(&mid, total_pairs, ff)
}

#[allow(clippy::too_many_arguments)]
fn cpu_moe_i8_down_ref(
    mq: &[i8],
    ms: &[f32],
    dn_q: &[i8],
    dn_d: &[f32],
    dn_scale: Option<&[f32]>,
    exp_ids: &[u32],
    exp_w: &[f32],
    slot_of: Option<&[u32]>,
    rows: usize,
    h: usize,
    ff: usize,
    k_exp: usize,
) -> (Vec<f32>, Vec<f32>) {
    let total_pairs = rows * k_exp;
    let ff_g = ff / 32;
    let mut down_out = vec![0.0f32; total_pairs * h];
    let mut moe_out = vec![0.0f32; rows * h];
    for p in 0..total_pairs {
        let r = p / k_exp;
        let e = exp_ids[p] as usize;
        let mapped = slot_of.map_or(e as u32, |t| t[e]);
        if mapped == u32::MAX {
            continue;
        }
        let slot = mapped as usize;
        let dsc = dn_scale.map_or(1.0, |s| s[e]);
        let w_e = exp_w[p];
        for c in 0..h {
            let d_row = slot * h + c;
            let v = cpu_i8_q8_0_dot(
                &mq[p * ff..(p + 1) * ff],
                &ms[p * ff_g..(p + 1) * ff_g],
                &dn_q[d_row * ff..(d_row + 1) * ff],
                &dn_d[d_row * ff_g..(d_row + 1) * ff_g],
                ff,
            );
            down_out[p * h + c] = v;
            moe_out[r * h + c] += v * dsc * w_e;
        }
    }
    (down_out, moe_out)
}

#[test]
fn moe_i8_act_bytes_checks_alignment_and_overflow() {
    assert_eq!(moe_i8_act_bytes(1, 32), Some(32 + 8));
    assert_eq!(moe_i8_act_bytes(17, 1152), Some(17 * 1152 + 17 * 36 * 8));
    assert_eq!(moe_i8_act_bytes(4, 33), None);
    assert_eq!(moe_i8_act_bytes(usize::MAX, 64), None);
}

#[test]
fn moe_grouped_mu_i8_matches_cpu_splash_ref() {
    let ctx = ctx();
    if !ctx.matrix16_int8() || !crate::kernels::qwen_gguf::i8_moe_enabled(&ctx) {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x0012_0018_2026);

    // Covers:
    //  - ff=1152 (Inkling 2 exact, 18*64 = 36*32)
    //  - m=17 (partial single 64-row tile) and m=65 (crosses 64-row boundary)
    //  - with and without gate_up_scale / down_scale
    //  - slot_of remapping with evicted sentinel (u32::MAX)
    //  - non-power-of-two k_exp=3 (x_shift division path) and linear_beta=0.0
    struct Case {
        name: &'static str,
        rows: usize,
        h: usize,
        ff: usize,
        n_exp: usize,
        n_slots: usize,
        k_exp: usize,
        with_scales: bool,
        slotted: bool,
        beta: f32,
        lb: f32,
    }
    let cases = [
        Case {
            name: "ff1152_m17_unscaled",
            rows: 17,
            h: 128,
            ff: 1152,
            n_exp: 8,
            n_slots: 8,
            k_exp: 4,
            with_scales: false,
            slotted: false,
            beta: 4.0,
            lb: 25.0,
        },
        Case {
            name: "ff1152_m65_scaled",
            rows: 65,
            h: 128,
            ff: 1152,
            n_exp: 8,
            n_slots: 8,
            k_exp: 4,
            with_scales: true,
            slotted: false,
            beta: 4.0,
            lb: 25.0,
        },
        Case {
            name: "ff1152_m17_slotted_evicted",
            rows: 17,
            h: 128,
            ff: 1152,
            n_exp: 8,
            n_slots: 5,
            k_exp: 4,
            with_scales: false,
            slotted: true,
            beta: 4.0,
            lb: 25.0,
        },
        Case {
            name: "ff1152_m17_k3_nolb",
            rows: 17,
            h: 128,
            ff: 1152,
            n_exp: 6,
            n_slots: 6,
            k_exp: 3,
            with_scales: true,
            slotted: false,
            beta: 4.0,
            lb: 0.0,
        },
    ];

    for c in cases {
        let total_pairs = c.rows * c.k_exp;
        let x = f32s(&mut rng, c.rows * c.h, -1.5, 1.5);
        let (gu_w, gu_q, gu_d) =
            make_q8_0_weight(&ctx, &mut rng, c.h, c.n_slots * 2 * c.ff);
        let (dn_w, dn_q, dn_d) =
            make_q8_0_weight(&ctx, &mut rng, c.ff, c.n_slots * c.h);
        let gu_sc = c.with_scales.then(|| f32s(&mut rng, c.n_exp, 0.5, 1.5));
        let dn_sc = c.with_scales.then(|| f32s(&mut rng, c.n_exp, 0.5, 1.5));
        let slot_map = c.slotted.then(|| {
            let mut m = vec![u32::MAX; c.n_exp];
            m[0] = 2;
            m[2] = 0;
            m[3] = 4;
            m[5] = 1;
            m[7] = 3;
            m
        });
        let mut ids = Vec::with_capacity(total_pairs);
        let mut ew = Vec::with_capacity(total_pairs);
        for _ in 0..c.rows {
            let mut pick = Vec::new();
            while pick.len() < c.k_exp {
                let e = rng.gen_range(0..c.n_exp) as u32;
                if !pick.contains(&e) {
                    pick.push(e);
                }
            }
            ids.extend_from_slice(&pick);
            for _ in 0..c.k_exp {
                ew.push(rng.gen_range(0.1f32..1.5));
            }
        }

        let (exp_mq, exp_ms) = cpu_moe_i8_mid_ref(
            &x,
            &gu_q,
            &gu_d,
            gu_sc.as_deref(),
            &ids,
            slot_map.as_deref(),
            c.rows,
            c.h,
            c.ff,
            c.k_exp,
            c.beta,
            c.lb,
        );

        let tx = Tensor::from_f32(&ctx, &x, &[c.rows, c.h]).unwrap();
        let tx_i8 =
            Tensor::zeros(&ctx, &[moe_i8_act_bytes(c.rows, c.h).unwrap()], DType::I8)
                .unwrap();
        let tmid_i8 = Tensor::zeros(
            &ctx,
            &[moe_i8_act_bytes(total_pairs, c.ff).unwrap()],
            DType::I8,
        )
        .unwrap();
        let tdown = Tensor::zeros(&ctx, &[total_pairs, c.h], DType::F32).unwrap();
        let tout = Tensor::zeros(&ctx, &[c.rows, c.h], DType::F32).unwrap();
        let tids = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&ids),
            &[total_pairs],
            DType::U32,
        )
        .unwrap();
        let tew = Tensor::from_f32(&ctx, &ew, &[total_pairs]).unwrap();
        let tgu_sc =
            gu_sc.as_ref().map(|v| Tensor::from_f32(&ctx, v, &[c.n_exp]).unwrap());
        let tdn_sc =
            dn_sc.as_ref().map(|v| Tensor::from_f32(&ctx, v, &[c.n_exp]).unwrap());
        let tslot = slot_map.as_ref().map(|v| {
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(v), &[c.n_exp], DType::U32)
                .unwrap()
        });
        let slot_arg = tslot.as_ref().map(|t| (t, c.n_slots));
        let max_tiles = total_pairs.div_ceil(32) + c.n_exp + 1;
        let tp = Tensor::zeros(&ctx, &[total_pairs], DType::U32).unwrap();
        let ttiles = Tensor::zeros(&ctx, &[3 * max_tiles], DType::U32).unwrap();
        let tcount = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();

        assert!(
            moe_grouped_mu_i8_supported(
                &ctx,
                &gu_w,
                &dn_w,
                tgu_sc.as_ref(),
                tdn_sc.as_ref(),
                slot_arg,
                c.rows,
                c.h,
                c.ff,
                c.k_exp,
            ),
            "case {} should be supported",
            c.name
        );

        run(&ctx, |p| {
            moe_grouped_mu_i8_slotted(
                &ctx,
                p,
                &tx,
                &tx_i8,
                &gu_w,
                tgu_sc.as_ref(),
                &dn_w,
                tdn_sc.as_ref(),
                &tids,
                &tew,
                &tp,
                &ttiles,
                &tcount,
                &tmid_i8,
                &tdown,
                &tout,
                slot_arg,
                c.rows,
                c.h,
                c.ff,
                c.n_exp,
                c.k_exp,
                c.beta,
                c.lb,
            )
            .unwrap()
        });

        // Verify fused gate_up + SITU + quant directly on `tmid_i8`: GPU `exp`
        // vs libm `tanh` can flip a single borderline `.5` roundEven tie by ±1
        // int8 step, which then amplifies by `w_d * ms` in the down GEMM. Check
        // that every mid scale matches tightly, every code is within ±1 (with
        // <1% boundary flips), and that `tdown`/`tout` match the CPU Q8_0×I8
        // reference on the exact GPU `tmid_i8` codes to 5e-3.
        let mid_bytes = tmid_i8.raw_bytes();
        let aq_len = total_pairs * c.ff;
        // Unshuffle MAT_I8_G32 per-32-element MatA_i8 lane order back to linear
        // [pair, col] order (matching int8_act.glsl `i8a_quant_group_g32_x4`).
        let mut got_mq = vec![0i8; aq_len];
        let n_g32 = c.ff / 32;
        for p in 0..total_pairs {
            for g in 0..n_g32 {
                let g_base = p * c.ff + g * 32;
                for j in 0..32 {
                    let odd = j & 1;
                    let half = (j >> 4) & 1;
                    let grp8 = (j >> 3) & 1;
                    let pair_idx = (odd << 1) | grp8;
                    let biw = (j >> 1) & 3;
                    got_mq[g_base + j] =
                        mid_bytes[g_base + pair_idx * 8 + half * 4 + biw] as i8;
                }
            }
        }
        let meta_f32: &[f32] = bytemuck::cast_slice(&mid_bytes[aq_len..]);
        let got_ms: Vec<f32> = meta_f32.chunks_exact(2).map(|p| p[0]).collect();
        assert_close(&got_ms, &exp_ms, 1e-4, 1e-4);
        let mut flipped = 0usize;
        for (idx, (&g, &e)) in got_mq.iter().zip(&exp_mq).enumerate() {
            let diff = (i32::from(g) - i32::from(e)).abs();
            assert!(
                diff <= 1,
                "case {} mid_i8 code mismatch at {idx}: got={g} exp={e}",
                c.name
            );
            if diff != 0 {
                flipped += 1;
            }
        }
        assert!(
            flipped * 100 <= got_mq.len(),
            "case {} too many ±1 mid_i8 boundary flips: {flipped}/{}",
            c.name,
            got_mq.len()
        );
        let (exp_down, exp_out) = cpu_moe_i8_down_ref(
            &got_mq,
            &got_ms,
            &dn_q,
            &dn_d,
            dn_sc.as_deref(),
            &ids,
            &ew,
            slot_map.as_deref(),
            c.rows,
            c.h,
            c.ff,
            c.k_exp,
        );

        assert_close(&tdown.to_f32().unwrap(), &exp_down, 5e-3, 5e-3);
        assert_close(&tout.to_f32().unwrap(), &exp_out, 5e-3, 5e-3);

        // PR #280 guard: slotted layers with per-expert scales must be rejected.
        if let Some(sa) = slot_arg {
            let dummy_sc =
                Tensor::from_f32(&ctx, &vec![1.0; c.n_exp], &[c.n_exp]).unwrap();
            assert!(!moe_grouped_mu_i8_supported(
                &ctx,
                &gu_w,
                &dn_w,
                Some(&dummy_sc),
                None,
                Some(sa),
                c.rows,
                c.h,
                c.ff,
                c.k_exp,
            ));
            let pass = ctx.begin().unwrap();
            assert!(
                moe_grouped_mu_i8_slotted(
                    &ctx,
                    &pass,
                    &tx,
                    &tx_i8,
                    &gu_w,
                    Some(&dummy_sc),
                    &dn_w,
                    None,
                    &tids,
                    &tew,
                    &tp,
                    &ttiles,
                    &tcount,
                    &tmid_i8,
                    &tdown,
                    &tout,
                    Some(sa),
                    c.rows,
                    c.h,
                    c.ff,
                    c.n_exp,
                    c.k_exp,
                    c.beta,
                    c.lb,
                )
                .is_err(),
                "PR #280 guard failed for {}",
                c.name
            );
            pass.commit_wait().unwrap();
        }
    }
}

#[test]
fn deferred_remap_keeps_raw_ids_for_validation() -> Result<()> {
    let ctx = ctx();
    let ids = [2u32, 0, 1, u32::MAX];
    let slots = [8u32, 3, 1];
    let gu = [0.25, 0.5, 2.0];
    let dn = [1.5, 3.5, 0.5];
    let n = ids.len();
    let storage = Tensor::zeros(&ctx, &[2 * n], DType::U32)?;
    let view = storage.view(n, &[n])?;
    view.write_bytes(bytemuck::cast_slice(&ids))?;
    let table =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&slots), &[3], DType::U32)?;
    let gu_scale = Tensor::from_f32(&ctx, &gu, &[3])?;
    let dn_scale = Tensor::from_f32(&ctx, &dn, &[3])?;
    let out = Tensor::zeros(&ctx, &[n], DType::U32)?;
    let out_gu = Tensor::zeros(&ctx, &[n], DType::F32)?;
    let out_dn = Tensor::zeros(&ctx, &[n], DType::F32)?;
    let pass = ctx.begin()?;
    moe_remap_slots_scales(
        &ctx,
        &pass,
        &view,
        &table,
        Some(&gu_scale),
        Some(&dn_scale),
        &out,
        &out_gu,
        &out_dn,
        n,
    )?;
    pass.commit_wait()?;
    let indices = ids.map(|e| if e == u32::MAX { 0 } else { e as usize });
    assert_eq!(out.to_u32()?, indices.map(|e| slots[e]));
    assert_eq!(out_gu.to_f32()?, indices.map(|e| gu[e]));
    assert_eq!(out_dn.to_f32()?, indices.map(|e| dn[e]));
    assert_eq!(view.to_u32()?, ids);
    assert_eq!(storage.view(0, &[n])?.to_u32()?, vec![0; n]);
    Ok(())
}
