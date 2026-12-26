use half::f16;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::cpu_ref::assert_close;
use crate::gguf::dequantize;
use crate::refops::{dot, gelu_tanh as gelu, rmsnorm as cpu_rmsnorm, round_f16 as h16};

fn ctx() -> MetalContext {
    MetalContext::new().expect("metal context")
}

fn f32s(rng: &mut StdRng, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..n).map(|_| rng.gen_range(lo..hi)).collect()
}

fn tensor(ctx: &MetalContext, v: &[f32]) -> Tensor {
    Tensor::from_f32(ctx, v, &[v.len()]).expect("tensor")
}

fn zeros(ctx: &MetalContext, n: usize) -> Tensor {
    Tensor::zeros(ctx, &[n], DType::F32).expect("zeros")
}

fn u32s(ctx: &MetalContext, v: &[u32]) -> Tensor {
    Tensor::from_bytes(ctx, bytemuck::cast_slice(v), &[v.len()], DType::U32)
        .expect("u32")
}

fn run(ctx: &MetalContext, f: impl FnOnce(&ComputePass<'_>)) {
    let pass = ctx.begin().expect("pass");
    f(&pass);
    pass.commit_wait().expect("commit");
}

/// Random blocks with small scales (Q8_0, IQ4_NL, Q4_K, Q5_K, Q6_K,
/// IQ2_XXS, IQ2_S; F32 values in -0.1..0.1).
fn random_blocks(rng: &mut StdRng, ty: GgmlType, values: usize) -> Vec<u8> {
    if ty == GgmlType::F32 {
        return (0..values)
            .flat_map(|_| rng.gen_range(-0.1f32..0.1).to_le_bytes())
            .collect();
    }
    let nb = values / ty.block_values();
    let bb = ty.block_bytes();
    let mut b: Vec<u8> = (0..nb * bb).map(|_| rng.r#gen()).collect();
    let put = |blk: &mut [u8], at: usize, v: f32| {
        blk[at..at + 2].copy_from_slice(&f16::from_f32(v).to_bits().to_le_bytes())
    };
    for blk in b.chunks_exact_mut(bb) {
        match ty {
            GgmlType::Q8_0 | GgmlType::Iq4Nl | GgmlType::Iq2Xxs | GgmlType::Iq2S => {
                put(blk, 0, rng.gen_range(0.001..0.01))
            }
            GgmlType::Q6K => put(blk, 208, rng.gen_range(0.001..0.01)),
            GgmlType::Q4K | GgmlType::Q5K => {
                put(blk, 0, rng.gen_range(0.001..0.01));
                put(blk, 2, rng.gen_range(0.001..0.01));
            }
            other => panic!("no random {other:?} blocks"),
        }
    }
    b
}

fn decode(ty: GgmlType, raw: &[u8]) -> Vec<f32> {
    let mut w = vec![0f32; raw.len() / ty.block_bytes() * ty.block_values()];
    dequantize(ty, raw, &mut w).unwrap();
    w
}

fn rope(v: &mut [f32], pos: usize, base: f32, ff: Option<&[f32]>) {
    let d = v.len();
    for i in 0..d / 2 {
        let f = ff.map_or(1.0, |f| f[i]);
        if f > 1e20 {
            continue;
        }
        let inv = base.powf(-2.0 * i as f32 / d as f32) / f;
        let (s, c) = (pos as f32 * inv).sin_cos();
        let (lo, hi) = (v[i], v[i + d / 2]);
        v[i] = lo * c - hi * s;
        v[i + d / 2] = hi * c + lo * s;
    }
}

/// [`attention_case_heads`] with the target's 16 query heads.
fn attention_case(
    d: usize,
    kvh: usize,
    window: usize,
    pos0: usize,
    m: usize,
    global: bool,
) {
    attention_case_heads(16, d, kvh, window, pos0, m, global);
}

/// qkv then attention (decode or prompt path) against the CPU, `heads`
/// query heads over `kvh` K/V heads, rows at positions pos0.. with the
/// earlier positions filled by a first call.
fn attention_case_heads(
    heads: usize,
    d: usize,
    kvh: usize,
    window: usize,
    pos0: usize,
    m: usize,
    global: bool,
) {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64((d * 7 + m * 13 + pos0 + heads) as u64);
    let eps = 1e-6;
    let base = if global { 1e6 } else { 1e4 };
    let total = pos0 + m;
    let ring = if window > 0 { window + m + 16 } else { total + 3 };
    let kw = kvh * d;
    // Norm weights that keep the scores in a few units, as a model's are.
    let qn = f32s(&mut rng, d, 0.05, 0.15);
    let kn = f32s(&mut rng, d, 0.5, 1.5);
    let ff: Vec<f32> = (0..d / 2).map(|i| if i < d / 8 { 1.0 } else { 1e30 }).collect();
    let q = f32s(&mut rng, total * heads * d, -1.0, 1.0);
    let k = f32s(&mut rng, total * kw, -1.0, 1.0);
    // A global layer's V is its K projection (attention_k_eq_v), and its K
    // cache keeps only the turning pairs (d / 8 of them here).
    let v = if global { k.clone() } else { f32s(&mut rng, total * kw, -1.0, 1.0) };
    let k_rot = if global { d / 8 } else { d / 2 };
    let kc = Tensor::zeros(&ctx, &[ring * kvh * 2 * k_rot], DType::F16).unwrap();
    let vc = Tensor::zeros(&ctx, &[ring * kw], DType::F16).unwrap();
    let (tqn, tkn, tff) = (tensor(&ctx, &qn), tensor(&ctx, &kn), tensor(&ctx, &ff));
    let a = AttnShape {
        head_dim: d,
        heads,
        kv_heads: kvh,
        ring,
        window,
        k_cache: &kc,
        v_cache: &vc,
        k_rot,
        k_norm: &tkn,
    };
    let chunks = attn_chunks(&a, pos0, m).max(1);
    let partial = zeros(&ctx, attn_partial_len(m, heads, d, chunks));
    let qo = zeros(&ctx, total * heads * d);
    let out = zeros(&ctx, m * heads * d);
    // Positions before pos0 in runs of at most 16 (the cache fill: a run
    // must not wrap onto the ring's slots it still needs), then the rows
    // under test.
    let mut p = 0;
    while p < total {
        let n = if p < pos0 { (pos0 - p).min(16) } else { m };
        let tq = tensor(&ctx, &q[p * heads * d..(p + n) * heads * d]);
        let tk = tensor(&ctx, &k[p * kw..(p + n) * kw]);
        let tv = tensor(&ctx, &v[p * kw..(p + n) * kw]);
        run(&ctx, |pass| {
            qkv(
                &ctx,
                pass,
                &a,
                &tq,
                &tk,
                &tv,
                kw,
                0,
                &tqn,
                &tkn,
                global.then_some(&tff),
                &qo,
                p,
                n,
                base,
                eps,
            )
            .unwrap();
            if p == pos0 {
                pass.memory_barrier().unwrap();
                attention(&ctx, pass, &a, &qo, &partial, &out, pos0, m, 4).unwrap();
            }
        });
        p += n;
    }
    // CPU: normed, rotated, f16-rounded keys and values.
    let norm = |x: &[f32], w: Option<&[f32]>| cpu_rmsnorm(x, w, eps);
    let ffo = global.then_some(ff.as_slice());
    let mut kk = vec![0f32; total * kw];
    let mut vv = vec![0f32; total * kw];
    for p in 0..total {
        for h in 0..kvh {
            let r = p * kw + h * d..p * kw + (h + 1) * d;
            let mut kr = norm(&k[r.clone()], Some(&kn));
            rope(&mut kr, p, base, ffo);
            let vr = norm(&v[r.clone()], None);
            for i in 0..d {
                kk[r.start + i] = h16(kr[i]);
                vv[r.start + i] = h16(vr[i]);
            }
        }
    }
    let mut expected = vec![0f32; m * heads * d];
    for i in 0..m {
        let pos = pos0 + i;
        let lo = if window > 0 { (pos + 1).saturating_sub(window) } else { 0 };
        for h in 0..heads {
            let kv = h / (heads / kvh);
            let qr = (pos * heads + h) * d;
            let mut qv = norm(&q[qr..qr + d], Some(&qn));
            rope(&mut qv, pos, base, ffo);
            let scores: Vec<f32> = (lo..=pos)
                .map(|s| dot(&qv, &kk[s * kw + kv * d..s * kw + (kv + 1) * d]))
                .collect();
            let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
            let sum: f32 = e.iter().sum();
            for c in 0..d {
                let mut acc = 0.0;
                for (j, s) in (lo..=pos).enumerate() {
                    acc += e[j] * vv[s * kw + kv * d + c];
                }
                expected[(i * heads + h) * d + c] = acc / sum;
            }
        }
    }
    let got = out.to_f32().unwrap();
    let bad: Vec<(usize, usize)> = (0..m * heads)
        .filter(|&r| {
            (0..d).any(|c| {
                let (a, e) = (got[r * d + c], expected[r * d + c]);
                (a - e).abs() > 2e-3 + 2e-3 * e.abs()
            })
        })
        .map(|r| (r / heads, r % heads))
        .collect();
    assert!(
        bad.is_empty(),
        "d {d} window {window} pos0 {pos0} m {m}: bad (row, head) {:?}",
        &bad[..bad.len().min(20)]
    );
    if (2..=4).contains(&m) {
        // Split the same CPU case at row one. Each run must mask keys
        // using its own start, even when the combine dispatch is shared.
        let packed = zeros(&ctx, m * heads * d);
        run(&ctx, |pass| {
            let runs = [(pos0, 1), (pos0 + 1, m - 1)]
                .into_iter()
                .map(|(pos, n)| (AttnShape { ..a }, pos, n));
            attention_sessions(&ctx, pass, runs, &qo, &partial, &packed, None).unwrap();
        });
        assert_eq!(packed.raw_bytes(), out.raw_bytes());
    }
}

#[test]
fn attention_decode_matches_cpu() {
    attention_case(256, 8, 0, 300, 1, false);
    attention_case(256, 8, 40, 300, 3, false);
    attention_case(512, 2, 0, 600, 4, true);
    attention_case(512, 2, 0, 0, 1, true);
}

/// The draft model's decode attention with fewer heads than the target:
/// E4B's draft model has 4 query heads over the target's 2 K/V heads, at
/// both head widths (its sliding-window layers read a 512-token window, the
/// mask one less), one row.
#[test]
fn attention_decode_with_the_e4b_draft_models_heads_matches_cpu() {
    attention_case_heads(4, 256, 2, 511, 600, 1, false);
    attention_case_heads(4, 512, 2, 0, 600, 1, true);
    attention_case_heads(4, 512, 2, 0, 0, 1, true);
}

#[test]
fn attention_prefill_matches_cpu() {
    attention_case(256, 8, 40, 100, 5, false);
    attention_case(256, 8, 0, 10, 9, false);
    attention_case(256, 8, 40, 100, 50, false);
    attention_case(512, 2, 0, 70, 37, true);
    attention_case(256, 8, 1024, 0, 20, false);
    // Whole prompt runs: a ring that wraps, a global layer deep in its cache.
    attention_case(256, 8, 1024, 1100, 256, false);
    attention_case(512, 2, 0, 500, 200, true);
}

/// Matrix-unit attention at realistic Gemma 4 shapes: global D = 512
/// (partial RoPE, k_rot = 64) and sliding-window D = 256 (window 1024,
/// full RoPE), min and median over 15 batched samples each. Timing only;
/// the interleaved A/B that selected the eight-subgroup layout is in the
/// commit message.
#[test]
#[ignore = "timing only"]
fn attention_mu_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(2026);
    let heads = 16;
    for (label, d, kvh, window, pos0, m, k_rot, repeat) in [
        ("global512 pos4096 m512", 512, 2, 0, 4096, 512, 64, 10),
        ("global512 pos4096 m1024", 512, 2, 0, 4096, 1024, 64, 5),
        ("local256 win1024 pos4096 m512", 256, 8, 1024, 4096, 512, 128, 40),
        ("local256 win1024 pos4096 m1024", 256, 8, 1024, 4096, 1024, 128, 20),
    ] {
        let ring = if window > 0 { window + m + 16 } else { pos0 + m + 3 };
        let mut make_f16 = |n: usize| {
            let vals: Vec<f32> = (0..n).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let o = Tensor::zeros(&ctx, &[n], DType::F16).unwrap();
            let b: Vec<u8> = vals
                .iter()
                .flat_map(|v| f16::from_f32(*v).to_bits().to_le_bytes())
                .collect();
            o.write_bytes(&b).unwrap();
            o
        };
        let kc = make_f16(ring * kvh * 2 * k_rot);
        let vc = make_f16(ring * kvh * d);
        let q = tensor(&ctx, &f32s(&mut rng, m * heads * d, -0.3, 0.3));
        let kn = tensor(&ctx, &f32s(&mut rng, d, 0.5, 1.5));
        let out = zeros(&ctx, m * heads * d);
        let partial = zeros(&ctx, 1);
        let a = AttnShape {
            head_dim: d,
            heads,
            kv_heads: kvh,
            ring,
            window,
            k_cache: &kc,
            v_cache: &vc,
            k_rot,
            k_norm: &kn,
        };
        let mut samples = Vec::new();
        for _ in 0..15 {
            let pass = ctx.begin().unwrap();
            for _ in 0..repeat {
                attention(&ctx, &pass, &a, &q, &partial, &out, pos0, m, 4).unwrap();
                pass.memory_barrier().unwrap();
            }
            let t = std::time::Instant::now();
            pass.commit_wait().unwrap();
            samples.push(t.elapsed().as_secs_f64() / repeat as f64 * 1e6);
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        eprintln!(
            "attn mu {label:32} min {:9.1} us  median {:9.1} us",
            samples[0],
            samples[samples.len() / 2]
        );
    }
}

/// The matrix-unit kernel directly over f16 caches, against a CPU
/// reference that models its K-cache turning (dims past the first
/// `k_rot` pairs read V times `k_norm`) and its f16 rounding of Q and P.
/// Ragged `m`, a ring that wraps under a window, partial RoPE
/// (`k_rot = 64` at D = 512) and non-causal `k_max` bounds.
#[test]
fn attention_mu_direct_matches_cpu() {
    for (d, kvh, window, pos0, m, k_rot, k_max) in [
        (256, 8, 1024, 1100, 37, 128, 0),
        (512, 2, 0, 500, 33, 64, 0),
        (256, 8, 1024, 2000, 17, 128, 2600),
        (512, 2, 0, 100, 19, 64, 180),
        (256, 8, 1024, 4096, 9, 128, 0),
    ] {
        let ctx = ctx();
        let mut rng = StdRng::seed_from_u64((d * 31 + pos0 + m * 7 + k_max) as u64);
        let heads = 16;
        let end_pos = k_max.max(pos0 + m);
        let ring =
            if window > 0 { window + (end_pos - pos0) + 16 } else { end_pos + 3 };
        let kc_vals: Vec<f32> =
            (0..ring * kvh * 2 * k_rot).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let vc_vals: Vec<f32> =
            (0..ring * kvh * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let kn: Vec<f32> = (0..d).map(|_| rng.gen_range(0.5f32..1.5)).collect();
        let q: Vec<f32> =
            (0..m * heads * d).map(|_| rng.gen_range(-0.3f32..0.3)).collect();
        let to_f16 = |v: &[f32]| {
            let o = Tensor::zeros(&ctx, &[v.len()], DType::F16).unwrap();
            let b: Vec<u8> = v
                .iter()
                .flat_map(|x| f16::from_f32(*x).to_bits().to_le_bytes())
                .collect();
            o.write_bytes(&b).unwrap();
            o
        };
        let kc = to_f16(&kc_vals);
        let vc = to_f16(&vc_vals);
        let q_t = tensor(&ctx, &q);
        let kn_t = tensor(&ctx, &kn);
        let out = zeros(&ctx, m * heads * d);
        let partial = zeros(&ctx, 1);
        let a = AttnShape {
            head_dim: d,
            heads,
            kv_heads: kvh,
            ring,
            window,
            k_cache: &kc,
            v_cache: &vc,
            k_rot,
            k_norm: &kn_t,
        };
        run(&ctx, |pass| {
            attention_q8x_kmax(
                &ctx, pass, &a, &q_t, &partial, &out, pos0, m, 4, None, k_max,
            )
            .unwrap();
        });
        let got = out.to_f32().unwrap();
        let group = heads / kvh;
        let mut bad = Vec::new();
        for i in 0..m {
            let pos = pos0 + i;
            let lo = if window > 0 { (pos + 1).saturating_sub(window) } else { 0 };
            let hi = if k_max != 0 {
                if window > 0 { (k_max - 1).min(pos + window - 1) } else { k_max - 1 }
            } else {
                pos
            };
            for h in 0..heads {
                let kv = h / group;
                // Q as the kernel stores it: f16, times k_norm past the
                // turning pairs.
                let mut qv = vec![0.0f32; d];
                for dim in 0..d {
                    let pair = dim % (d / 2);
                    let f = if pair < k_rot { 1.0 } else { kn[dim] };
                    qv[dim] = f16::from_f32(q[(i * heads + h) * d + dim] * f).to_f32();
                }
                let key = |s: usize, dim: usize| -> f32 {
                    let slot = s % ring;
                    let pair = dim % (d / 2);
                    if pair < k_rot {
                        let idx = slot * kvh * 2 * k_rot
                            + kv * 2 * k_rot
                            + pair
                            + if dim >= d / 2 { k_rot } else { 0 };
                        f16::from_f32(kc_vals[idx]).to_f32()
                    } else {
                        f16::from_f32(vc_vals[slot * kvh * d + kv * d + dim]).to_f32()
                    }
                };
                let scores: Vec<f32> = (lo..=hi)
                    .map(|s| {
                        qv.iter()
                            .enumerate()
                            .map(|(dim, &qv_d)| qv_d * key(s, dim))
                            .sum()
                    })
                    .collect();
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let p: Vec<f32> = scores
                    .iter()
                    .map(|s| f16::from_f32((s - mx).exp()).to_f32())
                    .collect();
                let sum: f32 = p.iter().sum();
                for dim in 0..d {
                    let mut acc = 0.0f32;
                    for (j, s) in (lo..=hi).enumerate() {
                        acc += p[j]
                            * f16::from_f32(
                                vc_vals[(s % ring) * kvh * d + kv * d + dim],
                            )
                            .to_f32();
                    }
                    let (g, e) = (got[(i * heads + h) * d + dim], acc / sum);
                    if (g - e).abs() > 2e-3 + 2e-3 * e.abs() {
                        bad.push((i, h, dim, g, e));
                    }
                }
            }
        }
        assert!(
            bad.is_empty(),
            "d {d} window {window} pos0 {pos0} m {m} k_max {k_max}: bad {bad:?}"
        );
    }
}

/// A NaN in Q poisons its head's output, and a finite re-run afterwards
/// reproduces a clean run bit for bit (no state carries between runs).
#[test]
fn attention_mu_nan_then_finite_rerun_matches_clean() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(99);
    let (d, kvh, window, pos0, m, k_rot) = (256, 8, 1024, 300, 17, 128);
    let heads = 16;
    let ring = window + m + 16;
    let mut mk = |n: usize| {
        let vals: Vec<f32> = (0..n).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let o = Tensor::zeros(&ctx, &[n], DType::F16).unwrap();
        let b: Vec<u8> = vals
            .iter()
            .flat_map(|v| f16::from_f32(*v).to_bits().to_le_bytes())
            .collect();
        o.write_bytes(&b).unwrap();
        o
    };
    let kc = mk(ring * kvh * 2 * k_rot);
    let vc = mk(ring * kvh * d);
    let kn = tensor(&ctx, &f32s(&mut rng, d, 0.5, 1.5));
    let q_clean: Vec<f32> =
        (0..m * heads * d).map(|_| rng.gen_range(-0.3f32..0.3)).collect();
    let a = AttnShape {
        head_dim: d,
        heads,
        kv_heads: kvh,
        ring,
        window,
        k_cache: &kc,
        v_cache: &vc,
        k_rot,
        k_norm: &kn,
    };
    let run_out = |q: &[f32]| {
        let out = zeros(&ctx, m * heads * d);
        let partial = zeros(&ctx, 1);
        run(&ctx, |pass| {
            attention(&ctx, pass, &a, &tensor(&ctx, q), &partial, &out, pos0, m, 4)
                .unwrap();
        });
        out
    };
    let clean = run_out(&q_clean);
    let mut poisoned = q_clean.clone();
    poisoned[3 * d + 7] = f32::NAN;
    let got = run_out(&poisoned).to_f32().unwrap();
    assert!(
        (0..d).any(|c| !got[3 * d + c].is_finite()),
        "NaN in Q did not reach head 3 row 0"
    );
    assert_eq!(run_out(&q_clean).raw_bytes(), clean.raw_bytes());
}

#[test]
fn router_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(7);
    let (m, e, kk) = (3, 128, 8);
    let logits = f32s(&mut rng, m * e, -4.0, 4.0);
    let scale = f32s(&mut rng, e, 0.9, 1.1);
    let (tl, ts) = (tensor(&ctx, &logits), tensor(&ctx, &scale));
    let sel = Tensor::zeros(&ctx, &[m * kk], DType::U32).unwrap();
    let w = zeros(&ctx, m * kk);
    run(&ctx, |p| router(&ctx, p, &tl, &ts, &sel, &w, m, e, kk).unwrap());
    let (gs, gw) = (sel.to_u32().unwrap(), w.to_f32().unwrap());
    for i in 0..m {
        let row = &logits[i * e..(i + 1) * e];
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let p: Vec<f32> = row.iter().map(|l| (l - mx).exp()).collect();
        let s: f32 = p.iter().sum();
        let mut idx: Vec<usize> = (0..e).collect();
        idx.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
        let top = &idx[..kk];
        let tsum: f32 = top.iter().map(|&j| p[j] / s).sum();
        for (r, &j) in top.iter().enumerate() {
            assert_eq!(gs[i * kk + r] as usize, j, "row {i} rank {r}");
            let want = p[j] / s / tsum * scale[j];
            assert!(
                (gw[i * kk + r] - want).abs() < 1e-5,
                "row {i}: {} vs {want}",
                gw[i * kk + r]
            );
        }
    }
}

/// Rows with NaN or infinite logits still pick `k` distinct experts below
/// E (the lowest-numbered remaining ones where the probabilities are NaN),
/// with finite weights; E is not a multiple of the subgroup.
#[test]
fn router_non_finite_rows_pick_experts_below_e() {
    let ctx = ctx();
    let (e, kk) = (100, 8);
    let mut rows = [vec![f32::NAN; e], vec![0.5; e], vec![0.0; e]];
    rows[1][7] = f32::INFINITY;
    rows[1][40] = f32::INFINITY;
    rows[2][3] = f32::NAN;
    let m = rows.len();
    let logits: Vec<f32> = rows.concat();
    let scale = vec![1.0; e];
    let (tl, ts) = (tensor(&ctx, &logits), tensor(&ctx, &scale));
    let sel = Tensor::zeros(&ctx, &[m * kk], DType::U32).unwrap();
    let w = zeros(&ctx, m * kk);
    run(&ctx, |p| router(&ctx, p, &tl, &ts, &sel, &w, m, e, kk).unwrap());
    let (gs, gw) = (sel.to_u32().unwrap(), w.to_f32().unwrap());
    for i in 0..m {
        let picks = &gs[i * kk..(i + 1) * kk];
        let mut sorted = picks.to_vec();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), kk, "row {i}: {picks:?}");
        assert!(picks.iter().all(|&x| (x as usize) < e), "row {i}: {picks:?}");
        assert!(gw[i * kk..(i + 1) * kk].iter().all(|w| w.is_finite()), "row {i}");
    }
    // An all-NaN row takes experts 0..k at weight 0.
    assert_eq!(&gs[..kk], &(0..kk as u32).collect::<Vec<_>>()[..]);
    assert!(gw[..kk].iter().all(|&w| w == 0.0));
}

#[test]
fn moe_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(9);
    let (hid, ff, ne, used, m) = (512, 64, 6, 3, 2);
    for (gt, dt) in [
        (GgmlType::Q8_0, GgmlType::Q8_0),
        (GgmlType::Q5K, GgmlType::Iq4Nl),
        (GgmlType::Iq2Xxs, GgmlType::Q8_0),
    ] {
        let gu_raw = random_blocks(&mut rng, gt, ne * 2 * ff * hid);
        let dn_raw = random_blocks(&mut rng, dt, ne * hid * ff);
        let gu = QWeight::from_bytes(&ctx, &gu_raw, gt, hid, ne * 2 * ff).unwrap();
        let dn = QWeight::from_bytes(&ctx, &dn_raw, dt, ff, ne * hid).unwrap();
        let (guw, dnw) = (decode(gt, &gu_raw), decode(dt, &dn_raw));
        let x = f32s(&mut rng, m * hid, -1.0, 1.0);
        let sel: Vec<u32> = vec![0, 4, 2, 5, 4, 1];
        let wts = f32s(&mut rng, m * used, 0.1, 0.5);
        let (tx, ts, tw) = (tensor(&ctx, &x), u32s(&ctx, &sel), tensor(&ctx, &wts));
        let mid = zeros(&ctx, m * used * ff);
        let out = zeros(&ctx, m * hid);
        run(&ctx, |p| {
            moe_gate_up(&ctx, p, &gu, ff, &tx, &ts, &mid, m, used).unwrap();
            p.memory_barrier().unwrap();
            moe_down(&ctx, p, &dn, hid, &mid, &ts, &tw, &out, m, used).unwrap();
        });
        let mut want_mid = vec![0f32; m * used * ff];
        for i in 0..m {
            let xi = &x[i * hid..(i + 1) * hid];
            for s in 0..used {
                let e = sel[i * used + s] as usize;
                for r in 0..ff {
                    let g = dot(&guw[(e * 2 * ff + r) * hid..][..hid], xi);
                    let u = dot(&guw[(e * 2 * ff + ff + r) * hid..][..hid], xi);
                    want_mid[(i * used + s) * ff + r] = gelu(g) * u;
                }
            }
        }
        // Q5_K's dot factors the sub-block scale and min out of its sums
        // (as ggml's does): with these random blocks' large scales and
        // mins the two sums cancel to about 1e-4 of their size.
        let tol = if gt == GgmlType::Q5K { 1e-3 } else { 1e-4 };
        let dtol = if gt == GgmlType::Q5K { 1e-3 } else { 1e-4 };
        assert_close(&mid.to_f32().unwrap(), &want_mid, tol, tol);
        // The down from the GPU's own mid (its products are large here).
        let gm = mid.to_f32().unwrap();
        let mut want = vec![0f32; m * hid];
        for i in 0..m {
            for s in 0..used {
                let e = sel[i * used + s] as usize;
                let mrow = &gm[(i * used + s) * ff..][..ff];
                for r in 0..hid {
                    want[i * hid + r] +=
                        wts[i * used + s] * dot(&dnw[(e * hid + r) * ff..][..ff], mrow);
                }
            }
        }
        assert_close(&out.to_f32().unwrap(), &want, dtol, dtol);
    }
}

#[test]
fn norms_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(11);
    let (m, n, eps) = (3, 2816, 1e-6);
    let rows: Vec<Vec<f32>> =
        (0..5).map(|_| f32s(&mut rng, m * n, -2.0, 2.0)).collect();
    let ws: Vec<Vec<f32>> = (0..5).map(|_| f32s(&mut rng, n, 0.1, 3.0)).collect();
    let t: Vec<Tensor> = rows.iter().map(|r| tensor(&ctx, r)).collect();
    let tw: Vec<Tensor> = ws.iter().map(|w| tensor(&ctx, w)).collect();
    let ls = tensor(&ctx, &[0.7]);
    let o: Vec<Tensor> = (0..7).map(|_| zeros(&ctx, m * n)).collect();
    run(&ctx, |p| {
        // r = rmsnorm(a) w0 + x; o_j = rmsnorm(r) w_{j+1}.
        post_attn(
            &ctx,
            p,
            &t[0],
            &tw[0],
            &t[1],
            &o[0],
            [&tw[1], &tw[2], &tw[3]],
            [&o[1], &o[2], &o[3]],
            m,
            n,
            eps,
        )
        .unwrap();
        ffn_out(
            &ctx,
            p,
            &t[2],
            &t[3],
            [&tw[0], &tw[1], &tw[2]],
            &t[4],
            &ls,
            &o[4],
            Some((&tw[3], &o[5])),
            m,
            n,
            eps,
        )
        .unwrap();
        rmsnorm(&ctx, p, &t[0], &tw[4], &o[6], m, n, eps).unwrap();
    });
    let nrm = |x: &[f32], w: &[f32]| cpu_rmsnorm(x, Some(w), eps);
    let mut want: Vec<Vec<f32>> = vec![Vec::new(); 7];
    for i in 0..m {
        let r = |k: usize| &rows[k][i * n..(i + 1) * n];
        let res: Vec<f32> =
            nrm(r(0), &ws[0]).iter().zip(r(1)).map(|(a, b)| a + b).collect();
        for j in 0..3 {
            want[j + 1].extend(nrm(&res, &ws[j + 1]));
        }
        want[0].extend(res);
        let s: Vec<f32> = nrm(r(2), &ws[0])
            .iter()
            .zip(nrm(r(3), &ws[1]))
            .map(|(a, b)| a + b)
            .collect();
        let x: Vec<f32> =
            nrm(&s, &ws[2]).iter().zip(r(4)).map(|(a, b)| (a + b) * 0.7).collect();
        want[5].extend(nrm(&x, &ws[3]));
        want[4].extend(x);
        want[6].extend(nrm(r(0), &ws[4]));
    }
    for j in 0..7 {
        assert_close(&o[j].to_f32().unwrap(), &want[j], 1e-5, 1e-5);
    }
}

#[test]
fn embed_geglu_softcap_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(13);
    let (vocab, n) = (40, 2816);
    for ty in [GgmlType::Q8_0, GgmlType::Q5K] {
        let raw = random_blocks(&mut rng, ty, vocab * n);
        let table = QWeight::from_bytes(&ctx, &raw, ty, n, vocab).unwrap();
        let w = decode(ty, &raw);
        let toks = [3u32, 39, 0];
        let out = zeros(&ctx, 3 * n);
        let tt = u32s(&ctx, &toks);
        run(&ctx, |p| embed(&ctx, p, &table, &tt, &out, 3, 53.0).unwrap());
        let want: Vec<f32> = toks
            .iter()
            .flat_map(|&t| w[t as usize * n..][..n].iter().map(|v| v * 53.0))
            .collect();
        assert_eq!(out.to_f32().unwrap(), want);
    }
    let g = f32s(&mut rng, 1000, -12.0, 12.0);
    let u = f32s(&mut rng, 1000, -2.0, 2.0);
    let (tg, tu, to) = (tensor(&ctx, &g), tensor(&ctx, &u), zeros(&ctx, 1000));
    let x: Vec<f32> = f32s(&mut rng, 1000, -200.0, 200.0);
    let tx = tensor(&ctx, &x);
    run(&ctx, |p| {
        geglu(&ctx, p, &tg, &tu, &to, 1000).unwrap();
        softcap(&ctx, p, &tx, 1000, 30.0).unwrap();
    });
    let want: Vec<f32> = g.iter().zip(&u).map(|(g, u)| gelu(*g) * u).collect();
    assert_close(&to.to_f32().unwrap(), &want, 1e-5, 1e-5);
    let want: Vec<f32> = x.iter().map(|v| 30.0 * (v / 30.0).tanh()).collect();
    assert_close(&tx.to_f32().unwrap(), &want, 1e-5, 1e-5);
}

/// Per-dispatch time of the routed-expert kernels at Gemma 4's shapes
/// (hidden 2816, expert FF 704, top 8): one layer's gate/up and down, the
/// dispatches of a serial pass over four layers' weights in turn, best of
/// eight passes after one that wakes the GPU's clocks.
#[test]
#[ignore = "timing only"]
fn moe_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(70);
    // Passes as long as a decode step's (32 dispatches measured 30% apart).
    let repeat = 256;
    let (experts, hidden, ff, used) = (24, 2816, 704, 8);
    for (gt, dt) in [
        (GgmlType::Iq2Xxs, GgmlType::Iq4Nl),
        (GgmlType::Iq2S, GgmlType::Iq4Nl),
        (GgmlType::Q5K, GgmlType::Q8_0),
    ] {
        let layers: Vec<(QWeight, QWeight)> = (0..4)
            .map(|_| {
                let gu = random_blocks(&mut rng, gt, experts * 2 * ff * hidden);
                let dn = random_blocks(&mut rng, dt, experts * hidden * ff);
                (
                    QWeight::from_bytes(&ctx, &gu, gt, hidden, experts * 2 * ff)
                        .unwrap(),
                    QWeight::from_bytes(&ctx, &dn, dt, ff, experts * hidden).unwrap(),
                )
            })
            .collect();
        let x = tensor(&ctx, &f32s(&mut rng, hidden, -1.0, 1.0));
        let sel: Vec<u32> = (0..used as u32).map(|i| i * 3).collect();
        let ts = u32s(&ctx, &sel);
        let tw = tensor(&ctx, &vec![0.2f32; used]);
        let mid = zeros(&ctx, used * ff);
        let out = zeros(&ctx, hidden);
        // Q5_K gate/up also over int8 x (part 2).
        let codes = Tensor::zeros(&ctx, &[hidden], DType::I8).unwrap();
        let ds = zeros(&ctx, hidden / 16);
        run(&ctx, |p| quant_q8x(&ctx, p, &x, &codes, &ds, 1, hidden).unwrap());
        // IQ2_XXS / IQ4_NL also over f16 activations (parts 3 and 4).
        let xh = Tensor::zeros(&ctx, &[hidden], DType::F16).unwrap();
        let mid_h = Tensor::zeros(&ctx, &[used * ff], DType::F16).unwrap();
        run(&ctx, |p| {
            crate::kernels::deepseek4::x_f16_iq2(&ctx, p, &x, &xh, 1, hidden).unwrap()
        });
        let parts: &[usize] = match gt {
            GgmlType::Q5K => &[0, 1, 2],
            GgmlType::Iq2Xxs => &[0, 1, 3, 4],
            _ => &[0, 1],
        };
        let mut line = format!("moe {gt:?}/{dt:?}:");
        for &part in parts {
            let mut best = f64::MAX;
            for pass_no in 0..9 {
                let pass = ctx.begin().unwrap();
                for r in 0..repeat {
                    let (gu, dn) = &layers[r % 4];
                    if part == 0 {
                        moe_gate_up(&ctx, &pass, gu, ff, &x, &ts, &mid, 1, used)
                            .unwrap();
                    } else if part == 2 {
                        let q8 = Some((&codes, &ds));
                        moe_gate_up_q8x(
                            &ctx, &pass, gu, ff, &x, &ts, &mid, 1, used, q8,
                        )
                        .unwrap();
                    } else if part == 3 {
                        moe_gate_up_xh(
                            &ctx, &pass, gu, ff, &xh, &ts, &mid, &mid_h, 1, used,
                        )
                        .unwrap();
                    } else if part == 4 {
                        moe_down_xh(
                            &ctx, &pass, dn, hidden, &mid_h, &ts, &tw, &out, 1, used,
                        )
                        .unwrap();
                    } else {
                        moe_down(
                            &ctx, &pass, dn, hidden, &mid, &ts, &tw, &out, 1, used,
                        )
                        .unwrap();
                    }
                }
                let t = std::time::Instant::now();
                pass.commit_wait().unwrap();
                if pass_no > 0 {
                    best = best.min(t.elapsed().as_secs_f64());
                }
            }
            line += &format!(
                " {} {:.1} us",
                ["gate/up", "down", "gate/up int8", "gate/up f16", "down f16"][part],
                best / repeat as f64 * 1e6
            );
        }
        eprintln!("{line}");
    }
}

/// Without matrix units (an M4) a prompt run's GEMMs are sgemm.comp's,
/// staging weights and activations as f16 with f16 32-step inner sums
/// accumulated in f32: the dense GEMM over the block types of Gemma's files
/// and the grouped experts against f32 CPU sums, at shapes with partial tiles
/// in both directions. Each output within 2^-8 of the magnitudes it sums
/// (f16 operand rounding + 32-step f16 sum). On a device with matrix units
/// these paths are not taken and the test returns.
#[test]
fn gemms_without_matrix_units_match_cpu() {
    let ctx = ctx();
    if ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(31);
    let tol = 2f32.powi(-8);
    for (ty, cols, rows, m) in [
        (GgmlType::Q8_0, 2112usize, 200usize, 70usize),
        (GgmlType::Q5K, 2816, 130, 129),
        (GgmlType::Q6K, 2816, 72, 64),
        (GgmlType::Q4K, 512, 64, 5),
        (GgmlType::F32, 2816, 128, 256),
        (GgmlType::Iq4Nl, 704, 96, 65),
        (GgmlType::Iq2Xxs, 512, 66, 33),
        (GgmlType::Iq2S, 512, 64, 100),
    ] {
        let raw = random_blocks(&mut rng, ty, rows * cols);
        let w = QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap();
        let wf = decode(ty, &raw);
        let x = f32s(&mut rng, m * cols, -1.0, 1.0);
        let tx = tensor(&ctx, &x);
        let y = zeros(&ctx, m * rows);
        run(&ctx, |p| crate::kernels::glm53::gemm(&ctx, p, &w, &tx, &y, m).unwrap());
        let got = y.to_f32().unwrap();
        for i in 0..m {
            let xi = &x[i * cols..(i + 1) * cols];
            for n in 0..rows {
                let wn = &wf[n * cols..(n + 1) * cols];
                let want = dot(wn, xi);
                let bound: f32 = wn.iter().zip(xi).map(|(a, b)| (a * b).abs()).sum();
                let err = (got[i * rows + n] - want).abs();
                assert!(
                    err <= bound * tol + 1e-6,
                    "{ty:?} row {i} col {n}: {} vs {want}",
                    got[i * rows + n]
                );
            }
        }
    }
    let (hid, ff, ne, used, m) = (512, 128, 12, 8, 140);
    let sel: Vec<u32> =
        (0..m * used).map(|i| ((i * 7 + i / used) % ne) as u32).collect();
    for (gt, dt) in [
        (GgmlType::Iq2Xxs, GgmlType::Iq4Nl),
        (GgmlType::Iq2S, GgmlType::Iq4Nl),
        (GgmlType::Q5K, GgmlType::Q8_0),
    ] {
        grouped_f32_matches_cpu(&ctx, &mut rng, gt, dt, (hid, ff, ne, used, m), &sel);
    }
}

/// [`moe_grouped`] without matrix units over random `gt` gate/up and `dt`
/// down weights of `ne` experts (hidden `hid`, FF `ff`), `m` rows routed
/// to `sel` (`used` a row), against f32 CPU sums: each output within 2^-14
/// of the magnitudes it sums.
fn grouped_f32_matches_cpu(
    ctx: &MetalContext,
    rng: &mut StdRng,
    gt: GgmlType,
    dt: GgmlType,
    (hid, ff, ne, used, m): (usize, usize, usize, usize, usize),
    sel: &[u32],
) {
    let tol = 2f32.powi(-8);
    let gu_raw = random_blocks(rng, gt, ne * 2 * ff * hid);
    let dn_raw = random_blocks(rng, dt, ne * hid * ff);
    let gu = QWeight::from_bytes(ctx, &gu_raw, gt, hid, ne * 2 * ff).unwrap();
    let dn = QWeight::from_bytes(ctx, &dn_raw, dt, ff, ne * hid).unwrap();
    let (guw, dnw) = (decode(gt, &gu_raw), decode(dt, &dn_raw));
    let x = f32s(rng, m * hid, -1.0, 1.0);
    let wts = f32s(rng, m * used, 0.05, 0.2);
    let (tx, ts, tw) = (tensor(ctx, &x), u32s(ctx, sel), tensor(ctx, &wts));
    let grouped = zeros(ctx, m * hid);
    let sc = MoeGroupScratch::new(ctx, m, used, ne, ff, hid).unwrap();
    run(ctx, |p| {
        moe_grouped(ctx, p, &gu, &dn, ff, &tx, &ts, &tw, &grouped, &sc, m, used, ne)
            .unwrap()
    });
    let got = grouped.to_f32().unwrap();
    for i in 0..m {
        let xi = &x[i * hid..(i + 1) * hid];
        let (mut want, mut bound) = (vec![0f32; hid], vec![0f32; hid]);
        for s in 0..used {
            let e = sel[i * used + s] as usize;
            let w = &guw[e * 2 * ff * hid..(e + 1) * 2 * ff * hid];
            // The GeGLU's inputs to within their own sums' order: the
            // bound carries the gate and up magnitudes.
            let v: Vec<(f32, f32)> = (0..ff)
                .map(|j| {
                    let (gw, uw) =
                        (&w[j * hid..(j + 1) * hid], &w[(ff + j) * hid..][..hid]);
                    let g = dot(gw, xi);
                    let u = dot(uw, xi);
                    let mag = |r: &[f32]| {
                        r.iter().zip(xi).map(|(a, b)| (a * b).abs()).sum::<f32>()
                    };
                    let wt = wts[i * used + s];
                    (wt * (gelu(g) * u), wt * (mag(gw) + g.abs()) * (mag(uw) + u.abs()))
                })
                .collect();
            for r in 0..hid {
                let d = &dnw[(e * hid + r) * ff..(e * hid + r + 1) * ff];
                want[r] += d.iter().zip(&v).map(|(a, b)| a * b.0).sum::<f32>();
                bound[r] += d
                    .iter()
                    .zip(&v)
                    .map(|(a, b)| (a * b.0).abs() + a.abs() * b.1)
                    .sum::<f32>();
            }
        }
        for r in 0..hid {
            let err = (got[i * hid + r] - want[r]).abs();
            assert!(
                err <= bound[r] * tol + 1e-6,
                "{gt:?}/{dt:?} row {i} col {r}: {} vs {}",
                got[i * hid + r],
                want[r]
            );
        }
    }
}

/// Small IQ expert tiles compute 16 activation rows per subgroup. Exercise
/// both sides of that boundary and the transitions to the 64-row tile and
/// a second tile, with output widths that end partway through a tile.
#[test]
fn moe_grouped_tile_shapes_without_matrix_units_match_cpu() {
    let ctx = ctx();
    if ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(32);
    let (ff, ne, used, m) = (192, 16, 8, 70);
    let firsts = [15, 16, 17, 31, 32, 33, 64, 65];
    let mut sel = Vec::with_capacity(m * used);
    for i in 0..m {
        let row: Vec<u32> =
            (0..firsts.len()).filter(|&e| i < firsts[e]).map(|e| e as u32).collect();
        let rest = (0..used - row.len())
            .map(|j| (firsts.len() + (i + j) % (ne - firsts.len())) as u32);
        sel.extend(row.iter().copied().chain(rest));
    }
    for (e, &n) in firsts.iter().enumerate() {
        assert_eq!(sel.iter().filter(|&&s| s as usize == e).count(), n);
    }
    for (gt, dt, hid) in [
        (GgmlType::Iq2Xxs, GgmlType::Iq4Nl, 512),
        (GgmlType::Iq2S, GgmlType::Iq4Nl, 512),
        (GgmlType::Q8_0, GgmlType::Q8_0, 320),
    ] {
        grouped_f32_matches_cpu(&ctx, &mut rng, gt, dt, (hid, ff, ne, used, m), &sel);
    }
}

/// The routed experts' decode kernels at output sizes that end inside a
/// subgroup's rows (on a G16 GPU, an M4, IQ2_XXS gate/up takes 4 rows a
/// subgroup, g16_moe_gate_up_iq2_xxs): expert FF 37, 41 and 42, every row
/// count, against the CPU and nothing written past the output.
#[test]
fn moe_gate_up_partial_rows_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(33);
    let (ty, hid, ne, used) = (GgmlType::Iq2Xxs, 256, 10, 8);
    const UNWRITTEN: f32 = 1234.5;
    for ff in [37usize, 41, 42] {
        let raw = random_blocks(&mut rng, ty, ne * 2 * ff * hid);
        let gu = QWeight::from_bytes(&ctx, &raw, ty, hid, ne * 2 * ff).unwrap();
        let guw = decode(ty, &raw);
        for m in 1..=4 {
            let x = f32s(&mut rng, m * hid, -1.0, 1.0);
            let sel: Vec<u32> = (0..m * used)
                .map(|k| ((3 * (k / used) + k % used) % ne) as u32)
                .collect();
            let mid = tensor(&ctx, &vec![UNWRITTEN; m * used * ff + 64]);
            let tx = tensor(&ctx, &x);
            let tsel = u32s(&ctx, &sel);
            run(&ctx, |p| {
                moe_gate_up(&ctx, p, &gu, ff, &tx, &tsel, &mid, m, used).unwrap()
            });
            let mut want = vec![UNWRITTEN; m * used * ff + 64];
            for (k, &e) in sel.iter().enumerate() {
                let (e, xi) = (e as usize, &x[k / used * hid..][..hid]);
                for r in 0..ff {
                    let g = dot(&guw[(e * 2 * ff + r) * hid..][..hid], xi);
                    let u = dot(&guw[(e * 2 * ff + ff + r) * hid..][..hid], xi);
                    want[k * ff + r] = gelu(g) * u;
                }
            }
            assert_close(&mid.to_f32().unwrap(), &want, 1e-4, 1e-4);
        }
    }
}

/// [`moe_gate_up_partial_rows_match_cpu`]'s down: IQ4_NL (on a G16 GPU 2
/// rows a subgroup, g16_moe_down_iq4_nl) at hidden sizes 37 and 41.
#[test]
fn moe_down_partial_rows_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(34);
    let (ty, ff, ne, used) = (GgmlType::Iq4Nl, 128, 10, 8);
    const UNWRITTEN: f32 = 1234.5;
    for hid in [37usize, 41] {
        let raw = random_blocks(&mut rng, ty, ne * hid * ff);
        let dn = QWeight::from_bytes(&ctx, &raw, ty, ff, ne * hid).unwrap();
        let dnw = decode(ty, &raw);
        for m in 1..=4 {
            let mid = f32s(&mut rng, m * used * ff, -1.0, 1.0);
            let sel: Vec<u32> = (0..m * used)
                .map(|k| ((3 * (k / used) + k % used) % ne) as u32)
                .collect();
            let wts = f32s(&mut rng, m * used, 0.1, 0.5);
            let out = tensor(&ctx, &vec![UNWRITTEN; m * hid + 64]);
            let tmid = tensor(&ctx, &mid);
            let tsel = u32s(&ctx, &sel);
            let twts = tensor(&ctx, &wts);
            run(&ctx, |p| {
                moe_down(&ctx, p, &dn, hid, &tmid, &tsel, &twts, &out, m, used).unwrap()
            });
            let mut want = vec![UNWRITTEN; m * hid + 64];
            for i in 0..m {
                for r in 0..hid {
                    want[i * hid + r] = (0..used)
                        .map(|s| {
                            let (k, e) = (i * used + s, sel[i * used + s] as usize);
                            wts[k]
                                * dot(
                                    &dnw[(e * hid + r) * ff..][..ff],
                                    &mid[k * ff..][..ff],
                                )
                        })
                        .sum();
                }
            }
            assert_close(&out.to_f32().unwrap(), &want, 1e-4, 1e-4);
        }
    }
}

/// Q8_0 `moe_down` tail iterations where `0 < (used * (F / 32)) % 32 < used`:
/// `subgroupShuffle(my_e, s)` must remain uniform across all 32 lanes so tail
/// lanes never read from inactive lanes.
#[test]
fn moe_down_q8_0_tail_shuffle_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(35);
    const UNWRITTEN: f32 = 1234.5;
    for &(ff, ne, used, hid) in
        &[(128usize, 12usize, 9usize, 37usize), (192, 10, 6, 41)]
    {
        let raw = random_blocks(&mut rng, GgmlType::Q8_0, ne * hid * ff);
        let dn = QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, ff, ne * hid).unwrap();
        let dnw = decode(GgmlType::Q8_0, &raw);
        let m = 2usize;
        let mid = f32s(&mut rng, m * used * ff, -1.0, 1.0);
        let sel: Vec<u32> =
            (0..m * used).map(|k| ((3 * (k / used) + k % used) % ne) as u32).collect();
        let wts = f32s(&mut rng, m * used, 0.1, 0.5);
        let out = tensor(&ctx, &vec![UNWRITTEN; m * hid + 64]);
        let tmid = tensor(&ctx, &mid);
        let tsel = u32s(&ctx, &sel);
        let twts = tensor(&ctx, &wts);
        run(&ctx, |p| {
            moe_down(&ctx, p, &dn, hid, &tmid, &tsel, &twts, &out, m, used).unwrap()
        });
        let mut want = vec![UNWRITTEN; m * hid + 64];
        for i in 0..m {
            for r in 0..hid {
                want[i * hid + r] = (0..used)
                    .map(|s| {
                        let (k, e) = (i * used + s, sel[i * used + s] as usize);
                        wts[k]
                            * dot(
                                &dnw[(e * hid + r) * ff..][..ff],
                                &mid[k * ff..][..ff],
                            )
                    })
                    .sum();
            }
        }
        assert_close(&out.to_f32().unwrap(), &want, 1e-4, 1e-4);
    }
}

/// The grouped experts of a prompt run against a CPU reference that rounds
/// as the kernels do: weights to bfloat to nearest with ties away from zero,
/// the input and the weighted GeGLU output to nearest even, f32 sums. Each
/// output is within one bfloat ulp of every down-projection input it sums
/// (a rounding the two summation orders can tip) plus the f32 sums' order.
/// 140 rows over 12 experts: each expert's pairs fill more than one 64-row
/// tile.
#[test]
fn moe_grouped_matches_a_bf16_reference() {
    let ctx = ctx();
    // Without matrix units the operands stay f32
    // (gemms_without_matrix_units_match_cpu).
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(21);
    let (hid, ff, ne, used, m) = (512, 128, 12, 8, 140);
    let bf = |v: f32| half::bf16::from_f32(v).to_f32();
    let bfw = bf;
    let i8_moe = cfg!(target_os = "linux")
        && crate::kernels::moe_dispatch::int8_moe_gguf_enabled(
            crate::kernels::linear::GpuCaps::from_ctx(&ctx),
        );
    for (gt, dt) in [
        (GgmlType::Iq2Xxs, GgmlType::Iq4Nl),
        (GgmlType::Iq2S, GgmlType::Iq4Nl),
        (GgmlType::Q5K, GgmlType::Q8_0),
    ] {
        // On matrix16_int8 Linux GPUs with INT8 MoE enabled, Q5_K/Q8_0 routes
        // through the INT8 NAX kernel (verified by `moe_grouped_i8_matches_cpu_splash`)
        // rather than the BF16 path.
        if i8_moe && (moe_i8_takes(gt, hid) || moe_i8_takes(dt, ff)) {
            continue;
        }
        let gu_raw = random_blocks(&mut rng, gt, ne * 2 * ff * hid);
        let dn_raw = random_blocks(&mut rng, dt, ne * hid * ff);
        let gu = QWeight::from_bytes(&ctx, &gu_raw, gt, hid, ne * 2 * ff).unwrap();
        let dn = QWeight::from_bytes(&ctx, &dn_raw, dt, ff, ne * hid).unwrap();
        let guw: Vec<f32> = decode(gt, &gu_raw).into_iter().map(bfw).collect();
        let dnw: Vec<f32> = decode(dt, &dn_raw).into_iter().map(bfw).collect();
        let x = f32s(&mut rng, m * hid, -1.0, 1.0);
        let sel: Vec<u32> =
            (0..m * used).map(|i| ((i * 7 + i / used) % ne) as u32).collect();
        let wts = f32s(&mut rng, m * used, 0.05, 0.2);
        let (tx, ts, tw) = (tensor(&ctx, &x), u32s(&ctx, &sel), tensor(&ctx, &wts));
        let grouped = zeros(&ctx, m * hid);
        let sc = MoeGroupScratch::new(&ctx, m, used, ne, ff, hid).unwrap();
        run(&ctx, |p| {
            moe_grouped(
                &ctx, p, &gu, &dn, ff, &tx, &ts, &tw, &grouped, &sc, m, used, ne,
            )
            .unwrap()
        });
        let got = grouped.to_f32().unwrap();
        let mut counts = vec![0usize; ne];
        sel.iter().for_each(|&e| counts[e as usize] += 1);
        assert!(counts.iter().all(|&c| c > 64), "{counts:?}");
        let (mut worst, mut mean) = (0f64, 0f64);
        for i in 0..m {
            let xb: Vec<f32> =
                x[i * hid..(i + 1) * hid].iter().map(|&v| bf(v)).collect();
            let (mut want, mut bound) = (vec![0f32; hid], vec![0f32; hid]);
            for s in 0..used {
                let e = sel[i * used + s] as usize;
                let w = &guw[e * 2 * ff * hid..(e + 1) * 2 * ff * hid];
                let v: Vec<f32> = (0..ff)
                    .map(|j| {
                        let g = dot(&w[j * hid..(j + 1) * hid], &xb);
                        let u = dot(&w[(ff + j) * hid..(ff + j + 1) * hid], &xb);
                        bf(wts[i * used + s] * (gelu(g) * u))
                    })
                    .collect();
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
                    "{gt:?}/{dt:?} row {i} col {r}: {} vs {} (bound {tol})",
                    got[i * hid + r],
                    want[r]
                );
                worst = worst.max((err / tol) as f64);
                mean += err as f64 / bound[r].max(1e-30) as f64;
            }
        }
        eprintln!(
            "{gt:?}/{dt:?}: worst error {worst:.3} of the bound, mean {:.2e} of the inputs' magnitude",
            mean / (m * hid) as f64
        );
    }
}

/// Each kernel's least GPU time in one pass among the profiled passes
/// since the last call.
fn best_kernel_secs() -> std::collections::BTreeMap<&'static str, f64> {
    let mut best = std::collections::BTreeMap::new();
    for p in crate::metal::profile::take() {
        let mut by: std::collections::BTreeMap<&'static str, f64> = Default::default();
        for k in &p.kernels {
            *by.entry(k.name).or_default() += k.gpu_secs;
        }
        for (k, s) in by {
            let e = best.entry(k).or_insert(f64::MAX);
            *e = s.min(*e);
        }
    }
    best
}

/// Prompt-run GEMM speed at Gemma 4 26B-A4B's shapes for a run of
/// `LILY_PROBE_M` rows (default 1024): the dense projections and the grouped
/// experts (routing skewed over 128 experts), best of 8 per kernel from the
/// per-kernel profile, ms and TFLOPS. Run with `--ignored --nocapture`.
#[test]
#[ignore = "timing probe; run with --ignored --nocapture"]
fn prefill_gemm_probe() {
    let ctx = MetalContext::new_with_profile(true).expect("metal context");
    // The GPU's clock varies (a fanless Mac's heat, and it rises only under
    // steady load): before each case one pass of 24 FMA peak kernels (~0.3
    // s) brings it up, and the kernel's rate after it is the yardstick.
    #[cfg(target_os = "linux")]
    let clock = |when: &str| {
        let fma = ctx.pipeline("pk_fma_f32", "", MslVersion::V3_1).expect("fma");
        let out = zeros(&ctx, 1024);
        let grid =
            Grid::Threadgroups { groups: (1024, 1, 1), threadgroup: (256, 1, 1) };
        let rounds = u32_bytes(2048);
        run(&ctx, |p| {
            for _ in 0..24 {
                p.dispatch_at(&fma, &[out.binding()], &[&rounds], grid).unwrap();
            }
        });
        crate::metal::profile::take();
        for _ in 0..4 {
            run(&ctx, |p| {
                p.dispatch_at(&fma, &[out.binding()], &[&rounds], grid).unwrap()
            });
        }
        let s = best_kernel_secs()["pk_fma_f32"];
        let flops = 2.0 * (1024.0 * 256.0 * 2048.0 * 32.0);
        eprintln!("clock {when}: f32 FMA {:.3} TFLOPS", flops / s / 1e12);
    };
    let mut rng = StdRng::seed_from_u64(5);
    let m =
        std::env::var("LILY_PROBE_M").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
    for (ty, n, k) in [
        (GgmlType::Q5K, 4096usize, 2816usize),
        (GgmlType::Q5K, 2816, 4096),
        (GgmlType::Q8_0, 2816, 2112),
    ] {
        let raw = random_blocks(&mut rng, ty, n * k);
        let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).unwrap();
        let x = tensor(&ctx, &f32s(&mut rng, m * k, -1.0, 1.0));
        let y = zeros(&ctx, m * n);
        #[cfg(target_os = "linux")]
        clock("before");
        for _ in 0..8 {
            run(&ctx, |p| crate::kernels::glm53::gemm(&ctx, p, &w, &x, &y, m).unwrap());
        }
        for (name, s) in best_kernel_secs() {
            let flops = 2.0 * (m * n * k) as f64;
            eprintln!(
                "{ty:?} {m}x{n}x{k}: {name} {:.3} ms {:.3} TFLOPS",
                s * 1e3,
                flops / s / 1e12
            );
        }
    }
    let (hid, ff, ne, used) = (2816usize, 704usize, 128usize, 8usize);
    // Expert e drawn with weight 1 / (e + 8): the busiest expert several
    // times the quietest, as a prompt's routing is uneven.
    let pw: Vec<f64> = (0..ne).map(|e| 1.0 / (e as f64 + 8.0)).collect();
    let total: f64 = pw.iter().sum();
    let mut sel = Vec::with_capacity(m * used);
    for _ in 0..m {
        let mut row: Vec<u32> = Vec::new();
        while row.len() < used {
            let mut t = rng.gen_range(0.0..total);
            let mut e = 0;
            while t >= pw[e] {
                t -= pw[e];
                e += 1;
            }
            if !row.contains(&(e as u32)) {
                row.push(e as u32);
            }
        }
        sel.extend(row);
    }
    let gu_raw = random_blocks(&mut rng, GgmlType::Iq2Xxs, ne * 2 * ff * hid);
    let gu =
        QWeight::from_bytes(&ctx, &gu_raw, GgmlType::Iq2Xxs, hid, ne * 2 * ff).unwrap();
    drop(gu_raw);
    let dn_raw = random_blocks(&mut rng, GgmlType::Iq4Nl, ne * hid * ff);
    let dn = QWeight::from_bytes(&ctx, &dn_raw, GgmlType::Iq4Nl, ff, ne * hid).unwrap();
    drop(dn_raw);
    let x = tensor(&ctx, &f32s(&mut rng, m * hid, -1.0, 1.0));
    let ts = u32s(&ctx, &sel);
    let tw = tensor(&ctx, &f32s(&mut rng, m * used, 0.05, 0.2));
    let out = zeros(&ctx, m * hid);
    let sc = MoeGroupScratch::new(&ctx, m, used, ne, ff, hid).unwrap();
    #[cfg(target_os = "linux")]
    clock("before");
    for _ in 0..8 {
        run(&ctx, |p| {
            moe_grouped(&ctx, p, &gu, &dn, ff, &x, &ts, &tw, &out, &sc, m, used, ne)
                .unwrap()
        });
    }
    let gemms = best_kernel_secs().into_iter().filter(|(n, _)| n.contains("gemm"));
    for (name, s) in gemms {
        // Gate/up: 2 ff x hid a pair; down: hid x ff.
        let macs = if name.contains("iq2") { 2 * ff * hid } else { hid * ff };
        let flops = 2.0 * (m * used * macs) as f64;
        eprintln!("grouped {name} {:.3} ms {:.3} TFLOPS", s * 1e3, flops / s / 1e12);
    }
    #[cfg(target_os = "linux")]
    clock("after");
}

/// Per-dispatch time of the decode GEMVs at Gemma 4's shapes (one row, or
/// `LILY_GEMV_M` rows):
/// attention and dense FFN projections as the model groups them, the tied
/// LM head and the dense down, best of eight passes of 128 dispatches (16
/// of the head) over weight copies in turn (so the cache does not hold
/// them), after a pass that wakes the GPU's clocks.
#[test]
#[ignore = "timing only"]
fn gemv_rows_timing() {
    use crate::kernels::glm53::gemv_sets;
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(71);
    let m: usize =
        std::env::var("LILY_GEMV_M").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let shapes: [(&str, GgmlType, usize, &[usize]); 7] = [
        ("local q/k/v Q5_K", GgmlType::Q5K, 2816, &[4096, 2048, 2048]),
        ("local o Q5_K", GgmlType::Q5K, 4096, &[2816]),
        ("gate/up Q5_K", GgmlType::Q5K, 2816, &[2112, 2112]),
        ("global q/k Q5_K", GgmlType::Q5K, 2816, &[8192, 1024]),
        ("global o Q5_K", GgmlType::Q5K, 8192, &[2816]),
        ("head Q5_K", GgmlType::Q5K, 2816, &[262144]),
        ("down Q8_0", GgmlType::Q8_0, 2112, &[2816]),
    ];
    for (label, ty, cols, rows) in shapes {
        let total: usize = rows.iter().sum();
        let copies = if total > 100_000 { 1 } else { 4 };
        let ws: Vec<Vec<QWeight>> = (0..copies)
            .map(|_| {
                rows.iter()
                    .map(|&r| {
                        let raw = random_blocks(&mut rng, ty, r * cols);
                        QWeight::from_bytes(&ctx, &raw, ty, cols, r).unwrap()
                    })
                    .collect()
            })
            .collect();
        let x = tensor(&ctx, &f32s(&mut rng, m * cols, -1.0, 1.0));
        let ys: Vec<Tensor> = rows.iter().map(|&r| zeros(&ctx, m * r)).collect();
        let repeat = if total > 100_000 { 16 } else { 128 };
        let mut best = f64::MAX;
        for pass_no in 0..9 {
            let pass = ctx.begin().unwrap();
            for r in 0..repeat {
                let sets: Vec<(&QWeight, &Tensor)> =
                    ws[r % copies].iter().zip(&ys).collect();
                gemv_sets(&ctx, &pass, &sets, &x, m).unwrap();
            }
            let t = std::time::Instant::now();
            pass.commit_wait().unwrap();
            if pass_no > 0 {
                best = best.min(t.elapsed().as_secs_f64());
            }
        }
        let bytes: usize = ws[0].iter().map(|w| w.row_bytes * w.rows).sum();
        let per = best / repeat as f64;
        eprintln!(
            "gemv {label:20} {total:6}x{cols:<5} {:8.1} us {:6.1} GB/s",
            per * 1e6,
            bytes as f64 / per / 1e9
        );
    }
}

/// The decode step's dense GEMVs at Gemma's shapes, one row, as the model
/// groups them (q/k/v one dispatch, gate/up one), Q5_K (UD-IQ2_M) and Q8_0
/// (UD-Q5_K_M); best of five passes of 256 dispatches over four weight
/// copies (the head: one copy, 16 dispatches): passes as long as a decode
/// step's, shorter ones measured 30% apart run to run.
#[test]
#[ignore = "timing only"]
fn gemv_timing() {
    use crate::kernels::glm53::gemv_sets;
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(71);
    let h = 2816;
    for ty in [GgmlType::Q5K, GgmlType::Q8_0] {
        let shapes: [(&str, usize, &[usize]); 5] = [
            ("q/k/v", h, &[4096, 2048, 2048]),
            ("o", 4096, &[h]),
            ("gate/up", h, &[2112, 2112]),
            ("down", 2112, &[h]),
            ("head", h, &[262144]),
        ];
        for (label, cols, rows) in shapes {
            let ty = if label == "down" { GgmlType::Q8_0 } else { ty };
            if label == "down" && ty == GgmlType::Q8_0 && cols != 2112 {
                continue;
            }
            let copies = if label == "head" { 1 } else { 4 };
            let repeat = if label == "head" { 16 } else { 256 };
            let ws: Vec<Vec<QWeight>> = (0..copies)
                .map(|_| {
                    rows.iter()
                        .map(|&r| {
                            let raw = random_blocks(&mut rng, ty, r * cols);
                            QWeight::from_bytes(&ctx, &raw, ty, cols, r).unwrap()
                        })
                        .collect()
                })
                .collect();
            let x = tensor(&ctx, &f32s(&mut rng, cols, -1.0, 1.0));
            let ys: Vec<Tensor> = rows.iter().map(|&r| zeros(&ctx, r)).collect();
            let mut best = f64::MAX;
            for _ in 0..5 {
                let pass = ctx.begin().unwrap();
                for r in 0..repeat {
                    let sets: Vec<(&QWeight, &Tensor)> =
                        ws[r % copies].iter().zip(ys.iter()).collect();
                    gemv_sets(&ctx, &pass, &sets, &x, 1).unwrap();
                }
                let t = std::time::Instant::now();
                pass.commit_wait().unwrap();
                best = best.min(t.elapsed().as_secs_f64());
            }
            let bytes: usize = ws[0].iter().map(|w| w.row_bytes * w.rows).sum();
            let per = best / repeat as f64;
            eprintln!(
                "gemv {ty:?} {label:8} {:8.1} us {:6.1} GB/s",
                per * 1e6,
                bytes as f64 / per / 1e9
            );
        }
    }
}

/// The two-rows-a-subgroup Q5_K GEMV (weights past GEMV_R2_MIN_ROWS rows,
/// the LM head) against the CPU, an odd row count, rows of fewer and of
/// more than 32 tasks.
#[test]
fn gemv_wide_q5_k_matches_cpu() {
    use crate::kernels::glm53::gemv;
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(72);
    for (cols, rows) in [(512, 32771), (2816, 32769)] {
        let raw = random_blocks(&mut rng, GgmlType::Q5K, rows * cols);
        let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Q5K, cols, rows).unwrap();
        let xv = f32s(&mut rng, cols, -1.0, 1.0);
        let x = tensor(&ctx, &xv);
        let y = zeros(&ctx, rows);
        run(&ctx, |pass| gemv(&ctx, pass, &w, &x, &y, 1).unwrap());
        let wf = decode(GgmlType::Q5K, &raw);
        let expected: Vec<f32> =
            (0..rows).map(|r| dot(&wf[r * cols..(r + 1) * cols], &xv)).collect();
        assert_close(&y.to_f32().unwrap(), &expected, 1e-4, 1e-4);
    }
}

/// The bfloat-input GEMM over Gemma's Q5_K and Q6_K weights against the
/// f32-input one, bit for bit: rows inside and across 256-row tiles,
/// partial column tiles, inputs at bfloat rounding ties.
#[test]
fn gemm_bx_q5_k_q6_k_match_gemm() {
    use crate::kernels::glm53::{gemm, gemm_bx, to_bf16};
    let ctx = ctx();
    // The bfloat-input GEMM uses matrix units.
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(73);
    for (ty, cols, rows, m) in [
        (GgmlType::Q5K, 512usize, 72usize, 65usize),
        (GgmlType::Q5K, 256, 100, 256),
        (GgmlType::Q5K, 512, 40, 513),
        (GgmlType::Q6K, 256, 72, 70),
        (GgmlType::Q6K, 512, 136, 257),
    ] {
        let raw = random_blocks(&mut rng, ty, rows * cols);
        let w = QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap();
        let mut x = f32s(&mut rng, m * cols, -3.0, 3.0);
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

/// The device's read bandwidth (tests/vulkan/g16_probe_test.comp) over a
/// 512 MB buffer at several grid sizes: the ceiling the GEMVs aim at.
#[test]
#[ignore = "timing only"]
fn read_bandwidth_probe() {
    let ctx = ctx();
    let bytes = 512usize << 20;
    let src = Tensor::zeros(&ctx, &[bytes / 4], DType::F32).unwrap();
    let out = zeros(&ctx, 1);
    let pipeline = ctx.pipeline("g16_read_bw", SOURCE, MslVersion::V3_1).unwrap();
    for groups in [64usize, 128, 256, 512, 1024, 2048, 4096] {
        let mut best = f64::MAX;
        for pass_no in 0..6 {
            let pass = ctx.begin().unwrap();
            for _ in 0..4 {
                pass.dispatch_at(
                    &pipeline,
                    &[src.binding(), out.binding()],
                    &[&u32_bytes(bytes / 16)],
                    Grid::Threadgroups {
                        groups: (groups, 1, 1),
                        threadgroup: (256, 1, 1),
                    },
                )
                .unwrap();
            }
            let t = std::time::Instant::now();
            pass.commit_wait().unwrap();
            if pass_no > 0 {
                best = best.min(t.elapsed().as_secs_f64() / 4.0);
            }
        }
        eprintln!("read {groups:5} groups: {:7.1} GB/s", bytes as f64 / best / 1e9);
    }
}

/// Decode attention (one row) at a sliding-window layer's shape (256-wide
/// heads, 8 KV heads, window 1024) and a global one's (512, 2 KV heads)
/// at 1K and 4K positions: best of five passes of 128 layers (two cache
/// copies alternating).
#[test]
#[ignore = "timing only"]
fn attention_decode_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(74);
    for (label, d, kvh, window, pos) in [
        ("local 1K", 256, 8, 1024, 1000),
        ("local 4K", 256, 8, 1024, 4000),
        ("global 1K", 512, 2, 0, 1000),
        ("global 4K", 512, 2, 0, 4000),
        ("global 16K", 512, 2, 0, 16000),
        ("global 16K full K", 512, 2, 0, 16001),
    ] {
        let heads = 16;
        let ring = if window > 0 { window + 256 } else { pos + 8 };
        let caches: Vec<(Tensor, Tensor)> = (0..2)
            .map(|_| {
                let k: Vec<f32> = f32s(&mut rng, ring * kvh * d, -0.1, 0.1);
                let v: Vec<f32> = f32s(&mut rng, ring * kvh * d, -1.0, 1.0);
                let h = |x: &[f32]| {
                    let o = Tensor::zeros(&ctx, &[x.len()], DType::F16).unwrap();
                    let b: Vec<u8> = x
                        .iter()
                        .flat_map(|v| f16::from_f32(*v).to_bits().to_le_bytes())
                        .collect();
                    o.write_bytes(&b).unwrap();
                    o
                };
                (h(&k), h(&v))
            })
            .collect();
        let q = tensor(&ctx, &f32s(&mut rng, heads * d, -1.0, 1.0));
        let kn = tensor(&ctx, &f32s(&mut rng, d, 0.5, 1.5));
        let out = zeros(&ctx, heads * d);
        let chunks = (pos + 1)
            .min(if window > 0 { window } else { usize::MAX })
            .div_ceil(ATTN_CHUNK);
        let partial = zeros(&ctx, attn_partial_len(1, heads, d, chunks));
        let repeat = 128;
        let mut best = f64::MAX;
        for _ in 0..5 {
            let pass = ctx.begin_concurrent().unwrap();
            for r in 0..repeat {
                let (kc, vc) = &caches[r % 2];
                let a = AttnShape {
                    head_dim: d,
                    heads,
                    kv_heads: kvh,
                    ring,
                    window,
                    k_cache: kc,
                    v_cache: vc,
                    k_rot: if window > 0 || pos == 16001 { d / 2 } else { d / 8 },
                    k_norm: &kn,
                };
                attention(&ctx, &pass, &a, &q, &partial, &out, pos, 1, 4).unwrap();
                pass.memory_barrier().unwrap();
            }
            let t = std::time::Instant::now();
            pass.commit_wait().unwrap();
            best = best.min(t.elapsed().as_secs_f64());
        }
        eprintln!("attn decode {label:10} {:7.1} us", best / repeat as f64 * 1e6);
    }
}

/// GeGLU written over its gate (the scratch's `mid` is `g`) equals it
/// written apart, bit for bit, at decode and prompt-run lengths.
#[test]
fn geglu_in_place_matches_geglu_apart() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(77);
    for n in [2112, 4 * 2112, 1000 * 2112 + 7] {
        let g = f32s(&mut rng, n, -6.0, 6.0);
        let u = f32s(&mut rng, n, -3.0, 3.0);
        let (tg, tu, apart) = (tensor(&ctx, &g), tensor(&ctx, &u), zeros(&ctx, n));
        let inplace = tensor(&ctx, &g);
        run(&ctx, |p| {
            geglu(&ctx, p, &tg, &tu, &apart, n).unwrap();
            geglu(&ctx, p, &inplace, &tu, &inplace, n).unwrap();
        });
        let (a, b) = (apart.to_f32().unwrap(), inplace.to_f32().unwrap());
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "n {n}");
    }
}

/// The grouped experts with their outputs in a pool supplied from outside
/// (a view inside a larger buffer, as the model's scratch shares it) equal
/// them in their own scratch, bit for bit, and write nothing outside it.
#[test]
fn moe_grouped_in_an_external_pool_stays_in_it() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(78);
    let (hid, ff, ne, used) = (512, 128, 12, 8);
    let (gt, dt) = (GgmlType::Iq2Xxs, GgmlType::Iq4Nl);
    let gu_raw = random_blocks(&mut rng, gt, ne * 2 * ff * hid);
    let dn_raw = random_blocks(&mut rng, dt, ne * hid * ff);
    let gu = QWeight::from_bytes(&ctx, &gu_raw, gt, hid, ne * 2 * ff).unwrap();
    let dn = QWeight::from_bytes(&ctx, &dn_raw, dt, ff, ne * hid).unwrap();
    // Scratch for 140 rows; runs of fewer use the pool's front.
    let rows = 140;
    let len = MoeGroupScratch::pool_len(rows, used, ff, hid);
    let pad = 4096;
    let sentinel = -12345.5f32;
    let big = tensor(&ctx, &vec![sentinel; pad + len + pad]);
    let pool = big.view(pad, &[len]).unwrap();
    let own = MoeGroupScratch::new(&ctx, rows, used, ne, ff, hid).unwrap();
    let shared =
        MoeGroupScratch::in_pool(&ctx, rows, used, ne, ff, hid, &pool).unwrap();
    for m in [140, 37, 5] {
        let x = tensor(&ctx, &f32s(&mut rng, m * hid, -1.0, 1.0));
        let sel: Vec<u32> =
            (0..m * used).map(|i| ((i * 7 + i / used) % ne) as u32).collect();
        let ts = u32s(&ctx, &sel);
        let tw = tensor(&ctx, &f32s(&mut rng, m * used, 0.05, 0.2));
        let (a, b) = (zeros(&ctx, m * hid), zeros(&ctx, m * hid));
        run(&ctx, |p| {
            moe_grouped(&ctx, p, &gu, &dn, ff, &x, &ts, &tw, &a, &own, m, used, ne)
                .unwrap();
            p.memory_barrier().unwrap();
            moe_grouped(&ctx, p, &gu, &dn, ff, &x, &ts, &tw, &b, &shared, m, used, ne)
                .unwrap();
        });
        let (a, b) = (a.to_f32().unwrap(), b.to_f32().unwrap());
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "m {m}");
        let all = big.to_f32().unwrap();
        let outside = all[..pad].iter().chain(&all[pad + len..]);
        assert!(
            outside.into_iter().all(|&v| v == sentinel),
            "m {m}: wrote outside the pool"
        );
    }
}

/// The Q5_K GEMV over int8 activations ([`gemv_q5_k_q8x`] after
/// [`quant_q8x`]) against glm53_gemv_q5_k_m1 at Gemma's shapes: time
/// (passes of 256 dispatches over four copies) and error against an f32 CPU
/// sum.
#[test]
#[ignore = "timing only"]
fn int8_gemv_probe() {
    use crate::kernels::glm53::gemv;
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(79);
    for (label, rows, cols) in
        [("q/k/v", 8192, 2816), ("o", 2816, 4096), ("gate/up", 4224, 2816)]
    {
        let raws: Vec<Vec<u8>> = (0..4)
            .map(|_| random_blocks(&mut rng, GgmlType::Q5K, rows * cols))
            .collect();
        let ws: Vec<QWeight> = raws
            .iter()
            .map(|r| QWeight::from_bytes(&ctx, r, GgmlType::Q5K, cols, rows).unwrap())
            .collect();
        let xv = f32s(&mut rng, cols, -1.0, 1.0);
        let x = tensor(&ctx, &xv);
        let codes = Tensor::zeros(&ctx, &[cols], DType::I8).unwrap();
        let ds = zeros(&ctx, cols / 16);
        let (y, y8) = (zeros(&ctx, rows), zeros(&ctx, rows));
        let q =
            |p: &ComputePass<'_>| quant_q8x(&ctx, p, &x, &codes, &ds, 1, cols).unwrap();
        let g8 = |p: &ComputePass<'_>, w: &QWeight| {
            gemv_q5_k_q8x(&ctx, p, &[(w, &y8)], &codes, &ds, 1).unwrap()
        };
        run(&ctx, |p| {
            q(p);
            p.memory_barrier().unwrap();
            g8(p, &ws[0]);
            gemv(&ctx, p, &ws[0], &x, &y, 1).unwrap();
        });
        let wf = decode(GgmlType::Q5K, &raws[0]);
        let cpu: Vec<f32> =
            (0..rows).map(|r| dot(&wf[r * cols..(r + 1) * cols], &xv)).collect();
        let rms = (cpu.iter().map(|v| v * v).sum::<f32>() / rows as f32).sqrt();
        let err = |g: &[f32]| {
            g.iter().zip(&cpu).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / rms
        };
        let (e32, e8) = (err(&y.to_f32().unwrap()), err(&y8.to_f32().unwrap()));
        let time = |f: &dyn Fn(&ComputePass<'_>, usize)| {
            let mut best = f64::MAX;
            for _ in 0..5 {
                let pass = ctx.begin().unwrap();
                for r in 0..256 {
                    f(&pass, r);
                }
                let t = std::time::Instant::now();
                pass.commit_wait().unwrap();
                best = best.min(t.elapsed().as_secs_f64() / 256.0);
            }
            best * 1e6
        };
        let t32 = time(&|p, r| gemv(&ctx, p, &ws[r % 4], &x, &y, 1).unwrap());
        let t8 = time(&|p, r| g8(p, &ws[r % 4]));
        let tq = time(&|p, _| q(p));
        eprintln!(
            "int8 {label:8} f32-x {t32:6.1} us (err {e32:.2e} of rms) | int8-x {t8:6.1} us + quant {tq:5.1} us (err {e8:.2e})"
        );
    }
}

/// The int8-activation Q5_K GEMV's rows of 2 to 4-row kernels
/// equal the one-row kernel's, bit for bit (a verify pass decodes as a
/// plain step), and it is within int8's rounding of the f32-input GEMV.
#[test]
fn int8_gemv_rows_match_one_row() {
    use crate::kernels::glm53::{GEMV_MAX_ROWS_WIDE, gemv};
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(80);
    let (rows, cols) = (520, 2816);
    let raw = random_blocks(&mut rng, GgmlType::Q5K, rows * cols);
    let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Q5K, cols, rows).unwrap();
    let xv = f32s(&mut rng, GEMV_MAX_ROWS_WIDE * cols, -1.0, 1.0);
    let x = tensor(&ctx, &xv);
    let codes = Tensor::zeros(&ctx, &[GEMV_MAX_ROWS_WIDE * cols], DType::I8).unwrap();
    let ds = zeros(&ctx, GEMV_MAX_ROWS_WIDE * cols / 16);
    let mut one = Vec::new();
    for i in 0..GEMV_MAX_ROWS_WIDE {
        let xi = x.view(i * cols, &[cols]).unwrap();
        let (c1, d1, y) = (
            Tensor::zeros(&ctx, &[cols], DType::I8).unwrap(),
            zeros(&ctx, cols / 16),
            zeros(&ctx, rows),
        );
        run(&ctx, |p| {
            quant_q8x(&ctx, p, &xi, &c1, &d1, 1, cols).unwrap();
            p.memory_barrier().unwrap();
            gemv_q5_k_q8x(&ctx, p, &[(&w, &y)], &c1, &d1, 1).unwrap();
        });
        one.push(y.to_f32().unwrap());
    }
    for m in 2..=GEMV_MAX_ROWS_WIDE {
        let y = zeros(&ctx, m * rows);
        run(&ctx, |p| {
            quant_q8x(&ctx, p, &x, &codes, &ds, m, cols).unwrap();
            p.memory_barrier().unwrap();
            gemv_q5_k_q8x(&ctx, p, &[(&w, &y)], &codes, &ds, m).unwrap();
        });
        let got = y.to_f32().unwrap();
        for i in 0..m {
            assert!(
                got[i * rows..(i + 1) * rows]
                    .iter()
                    .zip(&one[i])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "m {m} row {i}"
            );
        }
    }
    let yf = zeros(&ctx, rows);
    run(&ctx, |p| gemv(&ctx, p, &w, &x.view(0, &[cols]).unwrap(), &yf, 1).unwrap());
    let f = yf.to_f32().unwrap();
    let rms = (f.iter().map(|v| v * v).sum::<f32>() / rows as f32).sqrt();
    let err =
        one[0].iter().zip(&f).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / rms;
    assert!(err < 0.05, "int8 against f32 activations: {err} of rms");
}

/// rmsnorm's, ffn_out's and the attention merge's int8 outputs equal
/// quant_q8x of their f32 outputs, bit for bit, edge blocks included
/// (zero, subnormal, NaN, infinities), and the f32 outputs are the plain
/// kernels'.
#[test]
fn producers_write_the_int8_quant_q8x_writes() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(81);
    let (m, n, eps) = (3, 2816, 1e-6);
    let t: Vec<Tensor> =
        (0..5).map(|_| tensor(&ctx, &f32s(&mut rng, m * n, -2.0, 2.0))).collect();
    let tw: Vec<Tensor> =
        (0..5).map(|_| tensor(&ctx, &f32s(&mut rng, n, 0.1, 3.0))).collect();
    // The weight of each producer's int8 output, with edge blocks: zero,
    // subnormal products, a NaN, overflow to infinities, and tiny normal
    // values.
    let mut swv = f32s(&mut rng, n, 0.1, 3.0);
    for e in 0..32 {
        swv[e] = 0.0;
        swv[32 + e] = 1e-40;
        swv[96 + e] = f32::MAX;
        swv[128 + e] = f32::INFINITY;
        swv[160 + e] = 1e-36;
    }
    swv[64 + 7] = f32::NAN;
    let sw = tensor(&ctx, &swv);
    let ls = tensor(&ctx, &[0.7]);
    let q8 = || {
        (
            Tensor::zeros(&ctx, &[m * 8192], DType::I8).unwrap(),
            zeros(&ctx, m * 8192 / 16),
        )
    };
    let same = |a: &Tensor, b: &Tensor| {
        let (a, b) = (a.to_f32().unwrap(), b.to_f32().unwrap());
        a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits())
    };
    let same_codes = |a: &Tensor, b: &Tensor, len: usize| {
        a.to_f32().unwrap()[..len] == b.to_f32().unwrap()[..len]
    };
    // The f32 output of each producer, plain and with int8, then
    // quant_q8x of the plain one (post_attn: its own test below).
    for name in ["rmsnorm", "ffn_out"] {
        let k = n;
        let (plain, with) = (zeros(&ctx, m * n), zeros(&ctx, m * n));
        let ((c1, d1), (c2, d2)) = (q8(), q8());
        let o: Vec<Tensor> = (0..6).map(|_| zeros(&ctx, m * n)).collect();
        run(&ctx, |p| {
            match name {
                "rmsnorm" => {
                    rmsnorm(&ctx, p, &t[0], &sw, &plain, m, n, eps).unwrap();
                    rmsnorm_q8x(
                        &ctx,
                        p,
                        &t[0],
                        &sw,
                        &with,
                        m,
                        n,
                        eps,
                        Some((&c1, &d1)),
                    )
                    .unwrap();
                }
                _ => {
                    ffn_out(
                        &ctx,
                        p,
                        &t[2],
                        &t[3],
                        [&tw[0], &tw[1], &tw[2]],
                        &t[4],
                        &ls,
                        &o[0],
                        Some((&sw, &plain)),
                        m,
                        n,
                        eps,
                    )
                    .unwrap();
                    ffn_out_q8x(
                        &ctx,
                        p,
                        &t[2],
                        &t[3],
                        [&tw[0], &tw[1], &tw[2]],
                        &t[4],
                        &ls,
                        &o[1],
                        Some((&sw, &with)),
                        m,
                        n,
                        eps,
                        Some((&c1, &d1)),
                    )
                    .unwrap();
                }
            }
            p.memory_barrier().unwrap();
            quant_q8x(&ctx, p, &plain, &c2, &d2, m, k).unwrap();
        });
        assert!(same(&plain, &with), "{name}: f32 output");
        assert!(same_codes(&c1, &c2, m * k), "{name}: codes");
        assert!(
            same(
                &d1.view(0, &[m * k / 16]).unwrap(),
                &d2.view(0, &[m * k / 16]).unwrap()
            ),
            "{name}: scales"
        );
        let ds = d1.to_f32().unwrap();
        let scales: Vec<f32> = ds[..m * k / 16].iter().step_by(2).copied().collect();
        assert!(scales.iter().any(|d| d.is_nan()), "{name}: no nonfinite block");
        assert!(scales.iter().any(|&d| d == 0.0), "{name}: no zero block");
    }
    // The attention merge: heads of 16 x 256 a row.
    let (d, kvh, heads, pos) = (256, 8, 16, 700);
    let ring = 1024 + 256;
    // f16 caches, V with edge dimensions: zero, a NaN, infinities of
    // both signs.
    let f16s = |v: &[f32]| {
        let b: Vec<u8> =
            v.iter().flat_map(|x| f16::from_f32(*x).to_bits().to_le_bytes()).collect();
        Tensor::from_bytes(&ctx, &b, &[v.len()], DType::F16).unwrap()
    };
    let kc = f16s(&f32s(&mut rng, ring * kvh * d, -0.1, 0.1));
    let mut vcv = f32s(&mut rng, ring * kvh * d, -0.1, 0.1);
    for (i, v) in vcv.iter_mut().enumerate() {
        match i % d {
            0..32 => *v = 0.0,
            40 => *v = f32::NAN,
            64..96 => *v = f32::INFINITY,
            96..128 => *v = f32::NEG_INFINITY,
            _ => {}
        }
    }
    let vc = f16s(&vcv);
    let kn = tensor(&ctx, &f32s(&mut rng, d, 0.5, 1.5));
    let a = AttnShape {
        head_dim: d,
        heads,
        kv_heads: kvh,
        ring,
        window: 1024,
        k_cache: &kc,
        v_cache: &vc,
        k_rot: d / 2,
        k_norm: &kn,
    };
    let q = tensor(&ctx, &f32s(&mut rng, m * heads * d, -1.0, 1.0));
    let partial = zeros(&ctx, attn_partial_len(m, heads, d, attn_chunks(&a, pos, m)));
    let (plain, with) = (zeros(&ctx, m * heads * d), zeros(&ctx, m * heads * d));
    let ((c1, d1), (c2, d2)) = (q8(), q8());
    run(&ctx, |p| {
        attention(&ctx, p, &a, &q, &partial, &plain, pos, m, 4).unwrap();
        p.memory_barrier().unwrap();
        attention_q8x(&ctx, p, &a, &q, &partial, &with, pos, m, 4, Some((&c1, &d1)))
            .unwrap();
        p.memory_barrier().unwrap();
        quant_q8x(&ctx, p, &plain, &c2, &d2, m, heads * d).unwrap();
    });
    let k = heads * d;
    assert!(same(&plain, &with), "merge: f32 output");
    assert!(same_codes(&c1, &c2, m * k), "merge: codes");
    assert!(
        same(&d1.view(0, &[m * k / 16]).unwrap(), &d2.view(0, &[m * k / 16]).unwrap()),
        "merge: scales"
    );
    let ds = d1.to_f32().unwrap();
    let scales: Vec<f32> = ds[..m * k / 16].iter().step_by(2).copied().collect();
    assert!(scales.iter().any(|d| d.is_nan()), "merge: no nonfinite block");
    assert!(scales.iter().any(|&d| d == 0.0), "merge: no zero block");
}

/// quant_q8x on edge blocks: codes in [-127, 127] with the sign of their
/// value (a subnormal maximum would round to 128), the stored sum the
/// codes', a zero block zero, extrema at +-127, codes within half a step
/// of x / d, and a NaN or an infinity flagging its block with a NaN scale
/// and zero codes.
#[test]
fn quant_q8x_edge_blocks() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(82);
    let (m, k) = (2, 512);
    let mut x = f32s(&mut rng, m * k, -1.0, 1.0);
    let tiny = |n: u32| f32::from_bits(n); // n times the smallest subnormal
    let blk = |b: usize| b * 32..(b + 1) * 32;
    x[blk(0)].fill(0.0);
    // Subnormal maxima: 2^-142 (x / d = 128) and 190 x 2^-149.
    x[blk(1)].fill(0.0);
    x[32..36].copy_from_slice(&[tiny(1 << 7), -tiny(1 << 7), tiny(1 << 6), -tiny(3)]);
    x[blk(2)].fill(0.0);
    x[64..67].copy_from_slice(&[-tiny(190), tiny(190), tiny(64)]);
    // Signed extrema.
    x[96] = f32::MAX;
    x[97] = -f32::MAX;
    x[128] = -3.0;
    x[129] = 1.5;
    // Rounding boundaries around a scale of 1.
    let halves =
        [127.0, -127.0, 0.5, -0.5, 1.5, -1.5, 2.5, 126.5, -126.5, 63.49, 63.51];
    x[160..160 + halves.len()].copy_from_slice(&halves);
    x[192 + 7] = f32::NAN;
    x[224 + 31] = f32::INFINITY;
    x[256] = f32::NEG_INFINITY;
    x[k + 288] = f32::NAN; // the second row's block 9
    let xt = tensor(&ctx, &x);
    let codes = Tensor::zeros(&ctx, &[m * k], DType::I8).unwrap();
    let ds = zeros(&ctx, m * k / 16);
    run(&ctx, |p| quant_q8x(&ctx, p, &xt, &codes, &ds, m, k).unwrap());
    let (c, ds) = (codes.to_f32().unwrap(), ds.to_f32().unwrap());
    for b in 0..m * k / 32 {
        let (xs, cs) = (&x[b * 32..(b + 1) * 32], &c[b * 32..(b + 1) * 32]);
        let (d, sum) = (ds[2 * b], ds[2 * b + 1]);
        if xs.iter().any(|v| !v.is_finite()) {
            assert!(
                d.is_nan() && sum == 0.0 && cs.iter().all(|&q| q == 0.0),
                "block {b}"
            );
            continue;
        }
        assert!(cs.iter().all(|q| (-127.0..=127.0).contains(q)), "block {b}: range");
        assert!(
            xs.iter().zip(cs).all(|(v, q)| *q == 0.0 || q.signum() == v.signum()),
            "block {b}: sign"
        );
        assert_eq!(sum, cs.iter().sum::<f32>(), "block {b}: sum");
        let amax = xs.iter().fold(0f32, |a, v| a.max(v.abs()));
        if amax == 0.0 {
            assert!(d == 0.0 && cs.iter().all(|&q| q == 0.0), "block {b}: zero");
            continue;
        }
        if amax / 127.0 < f32::MIN_POSITIVE {
            // The GPU may flush subnormals: then the block is zero.
            assert!(
                d == 0.0 || cs.iter().any(|q| q.abs() == 127.0),
                "block {b}: subnormal"
            );
            continue;
        }
        assert!(
            (d - amax / 127.0).abs() <= 2.0 * f32::EPSILON * d,
            "block {b}: scale {d}"
        );
        for (v, q) in xs.iter().zip(cs) {
            let r = (v / d).clamp(-127.0, 127.0);
            assert!((q - r).abs() <= 0.5 + 1e-4, "block {b}: {v} / {d} -> {q}");
            if v.abs() == amax {
                assert_eq!(q.abs(), 127.0, "block {b}: extremum {v}");
            }
        }
    }
    // The four blocks with a NaN or an infinity, and no other.
    assert_eq!(ds.iter().step_by(2).filter(|d| d.is_nan()).count(), 4);
}

/// Q5_K weights decoded from the block layout (d, dmin, 12 bytes of 6-bit
/// scales and mins, 32 bytes of high bits, 128 of low nibbles), apart from
/// the crate's dequantizer.
fn q5_k_values(raw: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(raw.len() / 176 * 256);
    for b in raw.chunks_exact(176) {
        let h =
            |i: usize| f16::from_bits(u16::from_le_bytes([b[i], b[i + 1]])).to_f32();
        let (d, dmin) = (h(0), h(2));
        let sc = &b[4..16];
        let scale_min = |j: usize| {
            if j < 4 {
                (sc[j] & 63, sc[j + 4] & 63)
            } else {
                (
                    (sc[j + 4] & 0xf) | ((sc[j - 4] >> 6) << 4),
                    (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
                )
            }
        };
        let (qh, qs) = (&b[16..48], &b[48..176]);
        for j in 0..8 {
            let (s, mn) = scale_min(j);
            let (s, mn) = (d * s as f32, dmin * mn as f32);
            for l in 0..32 {
                let lo = if j % 2 == 0 {
                    qs[j / 2 * 32 + l] & 0xf
                } else {
                    qs[j / 2 * 32 + l] >> 4
                };
                let hi = (qh[l] >> j) & 1;
                out.push(s * (lo + 16 * hi) as f32 - mn);
            }
        }
    }
    out
}

/// gemma4_gemv_q5_k_q8x's packed products (two byte products a 32-bit
/// multiply, the activations offset to unsigned) give the integer a
/// multiply a byte gives, for every 5-bit code and int8 code (-128
/// included, though quant_q8x never writes it), so the kernel's results are
/// those of the bytewise loop bit for bit. The arithmetic is the shader's,
/// in wrapping u32.
#[test]
fn int8_gemv_packed_products_are_exact() {
    // A task's 32 codes as the shader holds them: eight words of four
    // bytes, codes (0..=31) and activations (int8).
    fn packed(c4: &[u32; 8], x: &[u32; 8]) -> i32 {
        let (mut ce, mut co, mut cs) = ([0u32; 8], [0u32; 8], 0u32);
        for c in 0..8 {
            cs = cs.wrapping_add(c4[c]);
            let r = c4[c].rotate_left(16);
            ce[c] = r & 0x00ff_00ff;
            co[c] = (r >> 8) & 0x00ff_00ff;
        }
        cs = (cs & 0x00ff_00ff) + ((cs >> 8) & 0x00ff_00ff);
        let mut isum = -128 * ((cs & 0xffff) + (cs >> 16)) as i32;
        for c in (0..8).step_by(2) {
            let mut part = 0u32;
            for h in 0..2 {
                let xw = x[c + h] ^ 0x8080_8080;
                part = part.wrapping_add(ce[c + h].wrapping_mul(xw & 0x00ff_00ff));
                part =
                    part.wrapping_add(co[c + h].wrapping_mul((xw >> 8) & 0x00ff_00ff));
            }
            isum += (part >> 16) as i32;
        }
        isum
    }
    fn bytewise(c4: &[u32; 8], x: &[u32; 8]) -> i32 {
        (0..32)
            .map(|e| {
                let (w, k) = (e / 4, 8 * (e % 4));
                ((c4[w] >> k) & 0xff) as i32 * ((x[w] >> k) as u8 as i8) as i32
            })
            .sum()
    }
    let word = |b: [u8; 4]| u32::from_le_bytes(b);
    // The extremes in every position: 31 against 127, -127 and -128, then
    // mixed signs.
    for (cb, xb) in [(31u8, 127u8), (31, 0x81), (31, 0x80), (31, 0), (0, 0x80)] {
        let (c4, x) = ([word([cb; 4]); 8], [word([xb; 4]); 8]);
        assert_eq!(packed(&c4, &x), bytewise(&c4, &x), "{cb} {xb:#x}");
    }
    let mut rng = StdRng::seed_from_u64(85);
    for _ in 0..200_000 {
        let c4: [u32; 8] = std::array::from_fn(|_| {
            word(std::array::from_fn(|_| {
                if rng.gen_bool(0.2) { 31 } else { rng.gen_range(0..32) }
            }))
        });
        let x: [u32; 8] = std::array::from_fn(|_| {
            word(std::array::from_fn(|_| match rng.gen_range(0..8) {
                0 => 0x7f,
                1 => 0x81,
                2 => 0x80,
                _ => rng.r#gen::<u8>(),
            }))
        });
        assert_eq!(packed(&c4, &x), bytewise(&c4, &x));
    }
}

/// The int8 GEMV on the GPU gives the exact integer dot product of the
/// codes, bit for bit, for one to eight rows: unit scales and no mins (d 1,
/// dmin 0, every sub-block scale 1) and activations that are integers with
/// 127 or -127 in every block of 32 (quant scale 1) leave nothing for the
/// float arithmetic to round (every partial sum is an integer below 2^24),
/// so any slip in the packed byte products shows. Codes and activations
/// lean on the extremes (31, 127, -127).
#[test]
fn int8_gemv_gives_exact_integer_products() {
    use crate::kernels::glm53::GEMV_MAX_ROWS_WIDE;
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(86);
    let (rows, cols) = (77, 2816);
    let codes: Vec<u8> = (0..rows * cols)
        .map(|_| if rng.gen_bool(0.3) { 31 } else { rng.gen_range(0..32) })
        .collect();
    let mut raw = Vec::with_capacity(rows * cols / 256 * 176);
    for block in codes.as_chunks::<256>().0 {
        raw.extend_from_slice(&f16::from_f32(1.0).to_bits().to_le_bytes());
        raw.extend_from_slice(&[0, 0]);
        raw.extend_from_slice(&[1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]);
        let (mut qh, mut qs) = ([0u8; 32], [0u8; 128]);
        for (e, &c) in block.iter().enumerate() {
            let (j, l) = (e / 32, e % 32);
            qs[j / 2 * 32 + l] |= (c & 0xf) << (4 * (j % 2));
            qh[l] |= (c >> 4) << j;
        }
        raw.extend_from_slice(&qh);
        raw.extend_from_slice(&qs);
    }
    let decoded = q5_k_values(&raw);
    assert!(decoded.iter().zip(&codes).all(|(&v, &c)| v == c as f32), "encoding");
    let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Q5K, cols, rows).unwrap();
    let m_max = GEMV_MAX_ROWS_WIDE;
    let xv: Vec<f32> = (0..m_max * cols)
        .map(|e| match (e % 32 == rng.gen_range(0..32), rng.gen_range(0..6)) {
            (true, _) | (_, 0) => 127.0,
            (_, 1) => -127.0,
            _ => rng.gen_range(-127..=127) as f32,
        })
        .collect();
    for (b, block) in xv.as_chunks::<32>().0.iter().enumerate() {
        if !block.iter().any(|v| v.abs() == 127.0) {
            panic!("block {b} has no extreme");
        }
    }
    let x = tensor(&ctx, &xv);
    for m in 1..=m_max {
        let q = Tensor::zeros(&ctx, &[m * cols], DType::I8).unwrap();
        let ds = zeros(&ctx, m * cols / 16);
        let y = zeros(&ctx, m * rows);
        run(&ctx, |p| {
            quant_q8x(&ctx, p, &x, &q, &ds, m, cols).unwrap();
            p.memory_barrier().unwrap();
            gemv_q5_k_q8x(&ctx, p, &[(&w, &y)], &q, &ds, m).unwrap();
        });
        let d = ds.to_f32().unwrap();
        assert!(d.iter().step_by(2).all(|&d| d == 1.0), "m {m}: quant scale 1");
        let got = y.to_f32().unwrap();
        for i in 0..m {
            for n in 0..rows {
                let want: i64 = (0..cols)
                    .map(|e| codes[n * cols + e] as i64 * xv[i * cols + e] as i64)
                    .sum();
                assert_eq!(
                    got[i * rows + n].to_bits(),
                    (want as f32).to_bits(),
                    "m {m} row {i} output {n}: {} against {want}",
                    got[i * rows + n]
                );
            }
        }
    }
}

/// The int8 GEMV with two to four sets of distinct row counts (each ending
/// in a partial group of eight rows) equals one dispatch per set, bit for
/// bit, and the products of the codes with independently decoded Q5_K
/// weights (nonzero scales and mins).
#[test]
fn int8_gemv_sets_match_one_set_and_the_block_layout() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(83);
    let cols = 1024;
    let rows = [523, 77, 300, 9];
    let raws: Vec<Vec<u8>> = rows
        .iter()
        .map(|&r| random_blocks(&mut rng, GgmlType::Q5K, r * cols))
        .collect();
    let ws: Vec<QWeight> = raws
        .iter()
        .zip(rows)
        .map(|(raw, r)| QWeight::from_bytes(&ctx, raw, GgmlType::Q5K, cols, r).unwrap())
        .collect();
    for m in [1, 3] {
        let x = tensor(&ctx, &f32s(&mut rng, m * cols, -1.0, 1.0));
        let codes = Tensor::zeros(&ctx, &[m * cols], DType::I8).unwrap();
        let ds = zeros(&ctx, m * cols / 16);
        run(&ctx, |p| quant_q8x(&ctx, p, &x, &codes, &ds, m, cols).unwrap());
        let one: Vec<Tensor> = rows.iter().map(|&r| zeros(&ctx, m * r)).collect();
        run(&ctx, |p| {
            for (w, y) in ws.iter().zip(&one) {
                gemv_q5_k_q8x(&ctx, p, &[(w, y)], &codes, &ds, m).unwrap();
            }
        });
        let one: Vec<Vec<f32>> = one.iter().map(|y| y.to_f32().unwrap()).collect();
        for sets in 2..=4 {
            let ys: Vec<Tensor> =
                rows[..sets].iter().map(|&r| zeros(&ctx, m * r)).collect();
            let pairs: Vec<(&QWeight, &Tensor)> = ws.iter().zip(&ys).collect();
            run(&ctx, |p| gemv_q5_k_q8x(&ctx, p, &pairs, &codes, &ds, m).unwrap());
            for (s, y) in ys.iter().enumerate() {
                let y = y.to_f32().unwrap();
                assert!(
                    y.iter().zip(&one[s]).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "m {m}, {sets} sets: set {s}"
                );
            }
        }
        let (c, ds) = (codes.to_f32().unwrap(), ds.to_f32().unwrap());
        for (s, raw) in raws.iter().enumerate() {
            let w = q5_k_values(raw);
            let r = rows[s];
            let want: Vec<f32> = (0..m * r)
                .map(|o| {
                    let (i, n) = (o / r, o % r);
                    (0..cols)
                        .map(|e| {
                            let b = (i * cols + e) / 32;
                            w[n * cols + e] as f64
                                * ds[2 * b] as f64
                                * c[i * cols + e] as f64
                        })
                        .sum::<f64>() as f32
                })
                .collect();
            assert_close(&one[s], &want, 1e-4, 1e-4);
        }
    }
}

/// The routed experts' Q5_K gate/up over int8 x, one to four rows at
/// Gemma's width: each row equals its one-row dispatch bit for bit (a
/// verify pass decodes as a plain step), and gelu(g) u follows the products
/// of the codes with independently decoded weights.
#[test]
fn moe_gate_up_q8x_matches_int8_products() {
    let ctx = ctx();
    // A G16 GPU keeps the f32 gate/up (moe_matches_cpu checks it).
    if ctx.g16() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(84);
    let (hid, ff, ne, used) = (2816, 72, 6, 3);
    let raw = random_blocks(&mut rng, GgmlType::Q5K, ne * 2 * ff * hid);
    let gu = QWeight::from_bytes(&ctx, &raw, GgmlType::Q5K, hid, ne * 2 * ff).unwrap();
    let w = q5_k_values(&raw);
    for m in 1..=4 {
        let x = tensor(&ctx, &f32s(&mut rng, m * hid, -1.0, 1.0));
        let sel: Vec<u32> =
            (0..m * used).map(|_| rng.gen_range(0..ne as u32)).collect();
        let ts = u32s(&ctx, &sel);
        let codes = Tensor::zeros(&ctx, &[m * hid], DType::I8).unwrap();
        let ds = zeros(&ctx, m * hid / 16);
        let mid = zeros(&ctx, m * used * ff);
        run(&ctx, |p| {
            quant_q8x(&ctx, p, &x, &codes, &ds, m, hid).unwrap();
            p.memory_barrier().unwrap();
            moe_gate_up_q8x(
                &ctx,
                p,
                &gu,
                ff,
                &x,
                &ts,
                &mid,
                m,
                used,
                Some((&codes, &ds)),
            )
            .unwrap();
        });
        let got = mid.to_f32().unwrap();
        for i in 0..m {
            let one = zeros(&ctx, used * ff);
            let (xi, ci) = (
                x.view(i * hid, &[hid]).unwrap(),
                codes.view(i * hid, &[hid]).unwrap(),
            );
            let (di, si) = (
                ds.view(i * hid / 16, &[hid / 16]).unwrap(),
                u32s(&ctx, &sel[i * used..][..used]),
            );
            run(&ctx, |p| {
                moe_gate_up_q8x(
                    &ctx,
                    p,
                    &gu,
                    ff,
                    &xi,
                    &si,
                    &one,
                    1,
                    used,
                    Some((&ci, &di)),
                )
                .unwrap()
            });
            let one = one.to_f32().unwrap();
            let row = &got[i * used * ff..][..used * ff];
            assert!(
                row.iter().zip(&one).all(|(a, b)| a.to_bits() == b.to_bits()),
                "row {i}"
            );
        }
        let (c, d) = (codes.to_f32().unwrap(), ds.to_f32().unwrap());
        let prod = |i: usize, wr: usize| -> f32 {
            (0..hid)
                .map(|k| {
                    let b = (i * hid + k) / 32;
                    w[wr * hid + k] as f64 * d[2 * b] as f64 * c[i * hid + k] as f64
                })
                .sum::<f64>() as f32
        };
        let mut want = vec![0f32; m * used * ff];
        for i in 0..m {
            for s in 0..used {
                let e = sel[i * used + s] as usize;
                for r in 0..ff {
                    let (g, u) =
                        (prod(i, e * 2 * ff + r), prod(i, e * 2 * ff + ff + r));
                    want[(i * used + s) * ff + r] = gelu(g) * u;
                }
            }
        }
        // Q5_K's sums of scale and min terms cancel to ~1e-4 of their size with
        // these random blocks (as in moe_matches_cpu).
        assert_close(&got, &want, 1e-3, 1e-3);
    }
}

/// post_attn with every combination of its extra outputs (n1 int8, n2
/// int8, n2 f16): the residual and all three f32 outputs equal the plain
/// kernel's bit for bit; each int8 pair equals quant_q8x of its own f32
/// output, and the f16 output is n2 clamped to +-65504 in the IQ2_XXS
/// pairing. n1 and n2 take different weights with edge blocks (zero,
/// subnormal, NaN, overflow, infinite).
#[test]
fn post_attn_writes_its_int8_and_f16_outputs() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(85);
    let (m, n, eps) = (3, 2816, 1e-6);
    let a = tensor(&ctx, &f32s(&mut rng, m * n, -2.0, 2.0));
    let x = tensor(&ctx, &f32s(&mut rng, m * n, -2.0, 2.0));
    let w_post = tensor(&ctx, &f32s(&mut rng, n, 0.1, 3.0));
    let edges = |rng: &mut StdRng, at: usize| {
        let mut w = f32s(rng, n, 0.1, 3.0);
        for e in 0..32 {
            w[at + e] = 0.0;
            w[at + 32 + e] = 1e-40;
            w[at + 96 + e] = f32::MAX;
            w[at + 128 + e] = f32::INFINITY;
        }
        w[at + 64 + 7] = f32::NAN;
        tensor(&ctx, &w)
    };
    let (w1, w2) = (edges(&mut rng, 0), edges(&mut rng, 640));
    let w3 = tensor(&ctx, &f32s(&mut rng, n, 0.1, 3.0));
    let bits = |t: &Tensor| {
        t.to_f32().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    };
    let q8 =
        || (Tensor::zeros(&ctx, &[m * n], DType::I8).unwrap(), zeros(&ctx, m * n / 16));
    let (rp, op) = (zeros(&ctx, m * n), [0; 3].map(|_| zeros(&ctx, m * n)));
    run(&ctx, |p| {
        post_attn(
            &ctx,
            p,
            &a,
            &w_post,
            &x,
            &rp,
            [&w1, &w2, &w3],
            [&op[0], &op[1], &op[2]],
            m,
            n,
            eps,
        )
        .unwrap()
    });
    // quant_q8x of the plain n1 and n2.
    let want: Vec<(Tensor, Tensor)> = (0..2).map(|_| q8()).collect();
    run(&ctx, |p| {
        for j in 0..2 {
            quant_q8x(&ctx, p, &op[j], &want[j].0, &want[j].1, m, n).unwrap();
        }
    });
    // The f16 pairing of the plain n2, clamped.
    let n2 = op[1].to_f32().unwrap();
    let mut want_h = vec![0u16; m * n];
    for g in 0..m * n / 8 {
        for p in 0..4 {
            for (half, v) in [n2[8 * g + p], n2[8 * g + p + 4]].into_iter().enumerate()
            {
                want_h[8 * g + 2 * p + half] =
                    f16::from_f32(v.clamp(-65504.0, 65504.0)).to_bits();
            }
        }
    }
    for mask in 1..8u32 {
        let pairs = [q8(), q8()];
        let xh = Tensor::zeros(&ctx, &[m * n], DType::F16).unwrap();
        let (rq, oq) = (zeros(&ctx, m * n), [0; 3].map(|_| zeros(&ctx, m * n)));
        let q8s = [0, 1]
            .map(|j| (mask & (1 << j) != 0).then_some((&pairs[j].0, &pairs[j].1)));
        run(&ctx, |p| {
            post_attn_q8x(
                &ctx,
                p,
                &a,
                &w_post,
                &x,
                &rq,
                [&w1, &w2, &w3],
                [&oq[0], &oq[1], &oq[2]],
                m,
                n,
                eps,
                q8s,
                (mask & 4 != 0).then_some(&xh),
            )
            .unwrap()
        });
        assert_eq!(bits(&rq), bits(&rp), "mask {mask}: residual");
        for j in 0..3 {
            assert_eq!(bits(&oq[j]), bits(&op[j]), "mask {mask}: output {j}");
        }
        for j in 0..2 {
            if mask & (1 << j) != 0 {
                assert_eq!(
                    pairs[j].0.to_f32().unwrap(),
                    want[j].0.to_f32().unwrap(),
                    "mask {mask}: codes {j}"
                );
                assert_eq!(
                    bits(&pairs[j].1),
                    bits(&want[j].1),
                    "mask {mask}: scales {j}"
                );
            }
        }
        if mask & 4 != 0 {
            let got: Vec<u16> = bytemuck::cast_slice::<u8, u16>(xh.contents()).to_vec();
            let bad = got.iter().zip(&want_h).position(|(g, w)| {
                g != w && !(f16::from_bits(*g).is_nan() && f16::from_bits(*w).is_nan())
            });
            if let Some(i) = bad {
                panic!(
                    "mask {mask}: f16 n2 [{i}] {:#06x}, want {:#06x}",
                    got[i], want_h[i]
                );
            }
        }
    }
}

/// The f16-activation experts: the IQ2_XXS gate/up over f16 x equals the
/// f32 kernel over x rounded to f16, bit for bit, and its f16 mid is its f32
/// mid converted by g4_half in the IQ4_NL pairing; the IQ4_NL down over that
/// equals the f32 down over the f16 mid widened, bit for bit. At Gemma's
/// width, one to four rows of one input, each row (gate/up f32, f16 mid,
/// down) also equal to that row dispatched alone.
#[test]
fn f16_experts_match_the_f32_kernels_on_f16_values() {
    let ctx = ctx();
    // A G16 GPU keeps the f32 experts, and its gate/up sums in another
    // order than the generic one this compares against.
    if ctx.g16() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(86);
    let (hid, ff, ne, used) = (2816, 704, 10, 8);
    let gu_raw = random_blocks(&mut rng, GgmlType::Iq2Xxs, ne * 2 * ff * hid);
    let dn_raw = random_blocks(&mut rng, GgmlType::Iq4Nl, ne * hid * ff);
    let gu =
        QWeight::from_bytes(&ctx, &gu_raw, GgmlType::Iq2Xxs, hid, ne * 2 * ff).unwrap();
    let dn = QWeight::from_bytes(&ctx, &dn_raw, GgmlType::Iq4Nl, ff, ne * hid).unwrap();
    let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let halves = |t: &Tensor| bytemuck::cast_slice::<u8, u16>(t.contents()).to_vec();
    // Four rows; a batch of m takes the first m.
    let xv: Vec<f32> = f32s(&mut rng, 4 * hid, -1.0, 1.0)
        .iter()
        .map(|v| f16::from_f32(*v).to_f32())
        .collect();
    let sel: Vec<u32> = (0..4 * used).map(|_| rng.gen_range(0..ne as u32)).collect();
    let wts = f32s(&mut rng, 4 * used, 0.1, 0.5);
    // gate/up f32 mid, f16 mid and down output of rows `rows` in one batch.
    let batch = |rows: std::ops::Range<usize>| {
        let m = rows.len();
        let x = tensor(&ctx, &xv[rows.start * hid..rows.end * hid]);
        let xh = Tensor::zeros(&ctx, &[m * hid], DType::F16).unwrap();
        let ts = u32s(&ctx, &sel[rows.start * used..rows.end * used]);
        let tw = tensor(&ctx, &wts[rows.start * used..rows.end * used]);
        let (mid, mid32) = (zeros(&ctx, m * used * ff), zeros(&ctx, m * used * ff));
        let mid_h = Tensor::zeros(&ctx, &[m * used * ff], DType::F16).unwrap();
        run(&ctx, |p| {
            crate::kernels::deepseek4::x_f16_iq2(&ctx, p, &x, &xh, m, hid).unwrap();
            moe_gate_up(&ctx, p, &gu, ff, &x, &ts, &mid32, m, used).unwrap();
            p.memory_barrier().unwrap();
            moe_gate_up_xh(&ctx, p, &gu, ff, &xh, &ts, &mid, &mid_h, m, used).unwrap();
        });
        let mv = mid.to_f32().unwrap();
        assert_eq!(bits(&mv), bits(&mid32.to_f32().unwrap()), "rows {rows:?}: gate/up");
        // mid_h: of each 32 values, word j holds values j and j + 16.
        let got = halves(&mid_h);
        let mut wide = vec![0f32; m * used * ff];
        for (b, blk) in mv.chunks(32).enumerate() {
            for j in 0..16 {
                for (half, v) in [blk[j], blk[j + 16]].into_iter().enumerate() {
                    let h = got[32 * b + 2 * j + half];
                    let want = f16::from_f32(v.clamp(-65504.0, 65504.0)).to_bits();
                    assert_eq!(h, want, "rows {rows:?}: mid_h");
                    wide[32 * b + j + 16 * half] = f16::from_bits(h).to_f32();
                }
            }
        }
        let (out, out32) = (zeros(&ctx, m * hid), zeros(&ctx, m * hid));
        let midw = tensor(&ctx, &wide);
        run(&ctx, |p| {
            moe_down(&ctx, p, &dn, hid, &midw, &ts, &tw, &out32, m, used).unwrap();
            moe_down_xh(&ctx, p, &dn, hid, &mid_h, &ts, &tw, &out, m, used).unwrap();
        });
        let ov = out.to_f32().unwrap();
        assert_eq!(bits(&ov), bits(&out32.to_f32().unwrap()), "rows {rows:?}: down");
        (mv, got, ov)
    };
    let alone: Vec<_> = (0..4).map(|i| batch(i..i + 1)).collect();
    for m in 1..=4 {
        let (mv, mh, ov) = batch(0..m);
        for (i, (mv1, mh1, ov1)) in alone.iter().take(m).enumerate() {
            let (k, h) = (used * ff, hid);
            assert_eq!(bits(&mv[i * k..][..k]), bits(mv1), "m {m} row {i}: gate/up");
            assert_eq!(&mh[i * k..][..k], &mh1[..], "m {m} row {i}: f16 mid");
            assert_eq!(bits(&ov[i * h..][..h]), bits(ov1), "m {m} row {i}: down");
        }
    }
}

/// g4_half (gemma4_half.glsl), the f16 conversion of the f16 activations,
/// on its boundaries: ties to even with even and odd retained mantissas and
/// their neighbours, signed zeros, the least half subnormal and the tie
/// below it, the subnormal/normal transition, the finite limit, finite
/// overflow and both infinities saturating to +-65504, and NaN.
#[test]
fn f16_conversion_boundaries() {
    use crate::metal::Grid;
    let ctx = ctx();
    let p2 = |e: i32| 2f32.powi(e);
    let next = |v: f32| f32::from_bits(v.to_bits() + 1);
    let prev = |v: f32| f32::from_bits(v.to_bits() - 1);
    let (t_even, t_odd) = (1.0 + p2(-11), 1.0 + 3.0 * p2(-11));
    let mut cases: Vec<(f32, u16)> = vec![
        (0.0, 0x0000),
        (-0.0, 0x8000),
        (1.0, 0x3c00),
        // Ties: 0x3c00 / 0x3c01 to the even 0x3c00, 0x3c01 / 0x3c02 to 0x3c02.
        (t_even, 0x3c00),
        (prev(t_even), 0x3c00),
        (next(t_even), 0x3c01),
        (t_odd, 0x3c02),
        (prev(t_odd), 0x3c01),
        (next(t_odd), 0x3c02),
        // The least subnormal, the tie below it (to 0) and the ties above.
        (p2(-24), 0x0001),
        (p2(-25), 0x0000),
        (next(p2(-25)), 0x0001),
        (prev(p2(-25)), 0x0000),
        (1.5 * p2(-24), 0x0002),
        (2.5 * p2(-24), 0x0002),
        // Subnormal to normal.
        (1023.0 * p2(-24), 0x03ff),
        (1023.5 * p2(-24), 0x0400),
        (prev(1023.5 * p2(-24)), 0x03ff),
        (p2(-14), 0x0400),
        // The top: a tie to the even 0x7bfe, the limit, overflow, infinity.
        (65488.0, 0x7bfe),
        (next(65488.0), 0x7bff),
        (65504.0, 0x7bff),
        (65519.0, 0x7bff),
        (65520.0, 0x7bff),
        (1e6, 0x7bff),
        (f32::MAX, 0x7bff),
        (f32::INFINITY, 0x7bff),
    ];
    let neg: Vec<(f32, u16)> = cases
        .iter()
        .filter(|(v, _)| *v != 0.0)
        .map(|&(v, h)| (-v, h | 0x8000))
        .collect();
    cases.extend(neg);
    // The table is round-to-nearest-even of the value clamped to +-65504.
    for &(v, h) in &cases {
        assert_eq!(
            f16::from_f32(v.clamp(-65504.0, 65504.0)).to_bits(),
            h,
            "table: {v:e}"
        );
    }
    let mut xs: Vec<f32> = cases.iter().map(|c| c.0).collect();
    xs.extend([f32::NAN, -f32::NAN]);
    let x = tensor(&ctx, &xs);
    let out = Tensor::zeros(&ctx, &[xs.len()], DType::F16).unwrap();
    let pipeline = ctx.pipeline("g4t_half", SOURCE, MslVersion::V3_1).unwrap();
    run(&ctx, |p| {
        p.dispatch_at(
            &pipeline,
            &[x.binding(), out.binding()],
            &[],
            Grid::Threads { grid: (xs.len(), 1, 1), threadgroup: (64, 1, 1) },
        )
        .unwrap()
    });
    let got = bytemuck::cast_slice::<u8, u16>(out.contents()).to_vec();
    for (i, &(v, h)) in cases.iter().enumerate() {
        assert_eq!(got[i], h, "{v:e}: {:#06x}, want {h:#06x}", got[i]);
    }
    for &g in &got[cases.len()..] {
        assert!(f16::from_bits(g).is_nan(), "NaN: {g:#06x}");
    }
}

/// The IQ2_XXS gate/up's f16 mid through overflow, infinities and NaN:
/// an expert with block scales of 60000 (finite mids far past the f16
/// range), a row of x holding a NaN and one holding an infinity. Its f32 mid equals the
/// f32 kernel's bit for bit, and its f16 mid is g4_half of it: finite
/// overflow and infinities at +-65504, NaN a NaN.
#[test]
fn f16_mid_saturates_and_keeps_the_f32_mid() {
    let ctx = ctx();
    // A G16 GPU keeps the f32 experts, and its gate/up sums in another
    // order than the generic one this compares against.
    if ctx.g16() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(88);
    let (hid, ff, ne, used, m) = (2816, 64, 4, 3, 3);
    let mut raw = random_blocks(&mut rng, GgmlType::Iq2Xxs, ne * 2 * ff * hid);
    // Expert 0: every block's scale 60000.
    for b in 0..2 * ff * hid / 256 {
        raw[66 * b..66 * b + 2].copy_from_slice(&f16::from_f32(60000.0).to_le_bytes());
    }
    let gu =
        QWeight::from_bytes(&ctx, &raw, GgmlType::Iq2Xxs, hid, ne * 2 * ff).unwrap();
    let mut xv: Vec<f32> = f32s(&mut rng, m * hid, -1.0, 1.0)
        .iter()
        .map(|v| f16::from_f32(*v).to_f32())
        .collect();
    xv[hid + 100] = f32::NAN;
    xv[2 * hid + 100] = f32::INFINITY;
    let x = tensor(&ctx, &xv);
    let xh = Tensor::zeros(&ctx, &[m * hid], DType::F16).unwrap();
    let ts = u32s(&ctx, &[0, 1, 2, 0, 1, 3, 1, 2, 3]);
    let (mid, mid32) = (zeros(&ctx, m * used * ff), zeros(&ctx, m * used * ff));
    let mid_h = Tensor::zeros(&ctx, &[m * used * ff], DType::F16).unwrap();
    run(&ctx, |p| {
        crate::kernels::deepseek4::x_f16_iq2(&ctx, p, &x, &xh, m, hid).unwrap();
        moe_gate_up(&ctx, p, &gu, ff, &x, &ts, &mid32, m, used).unwrap();
        p.memory_barrier().unwrap();
        moe_gate_up_xh(&ctx, p, &gu, ff, &xh, &ts, &mid, &mid_h, m, used).unwrap();
    });
    let (mv, m32) = (mid.to_f32().unwrap(), mid32.to_f32().unwrap());
    let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan();
    assert!(mv.iter().zip(&m32).all(|(a, b)| same(*a, *b)), "f32 mid");
    assert!(
        mv.iter().any(|v| v.is_finite() && v.abs() > 65504.0),
        "no finite overflow"
    );
    assert!(mv.iter().any(|v| v.is_infinite()), "no infinity");
    assert!(mv.iter().any(|v| v.is_nan()), "no NaN");
    let got = bytemuck::cast_slice::<u8, u16>(mid_h.contents()).to_vec();
    for (b, blk) in mv.chunks(32).enumerate() {
        for j in 0..16 {
            for (half, v) in [blk[j], blk[j + 16]].into_iter().enumerate() {
                let h = got[32 * b + 2 * j + half];
                if v.is_nan() {
                    assert!(f16::from_bits(h).is_nan(), "NaN mid: {h:#06x}");
                } else {
                    let want = f16::from_f32(v.clamp(-65504.0, 65504.0)).to_bits();
                    assert_eq!(h, want, "mid {v:e}");
                }
            }
        }
    }
}

/// Adjacent sessions share a combine only when their chunk counts agree.
/// Check group boundaries, the local ring wrap and packed int8 offsets.
#[cfg(target_os = "linux")]
#[test]
fn grouped_gemma_attention_matches_serial() -> Result<()> {
    grouped_gemma_attention(false, [1; 4])?;
    grouped_gemma_attention(false, [1, 3, 5, 7])
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn grouped_gemma_attention_timing() -> Result<()> {
    grouped_gemma_attention(true, [1; 4])
}

#[cfg(target_os = "linux")]
fn grouped_gemma_attention(timing: bool, lengths: [usize; 4]) -> Result<()> {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(5245);
    let (heads, kv_heads) = (16, 2);
    for (d, window, positions) in
        [(256, 512, [12, 255, 911, 2100]), (512, 0, [255, 256, 511, 512])]
    {
        let count: usize = lengths.iter().sum();
        let k_rot = if window == 0 { d / 8 } else { d / 2 };
        let width = heads * d;
        let q = tensor(&ctx, &f32s(&mut rng, count * width, -0.2, 0.2));
        let norm = tensor(&ctx, &f32s(&mut rng, d, 0.5, 1.5));
        let mut cache = |n| -> Result<Tensor> {
            let x: Vec<_> =
                f32s(&mut rng, n, -1.0, 1.0).into_iter().map(f16::from_f32).collect();
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&x), &[n], DType::F16)
        };
        let mut caches = Vec::new();
        for (pos, n) in positions.into_iter().zip(lengths) {
            let ring = if window == 0 { pos + n } else { window + 16 };
            caches.push((
                ring,
                cache(ring * kv_heads * k_rot * 2)?,
                cache(ring * kv_heads * d)?,
            ));
        }
        let runs = caches.iter().enumerate().map(|(i, (ring, k, v))| {
            (
                AttnShape {
                    head_dim: d,
                    heads,
                    kv_heads,
                    ring: *ring,
                    window,
                    k_cache: k,
                    v_cache: v,
                    k_rot,
                    k_norm: &norm,
                },
                positions[i],
                lengths[i],
            )
        });
        let len = runs
            .clone()
            .map(|(a, pos, n)| attn_partial_len(n, heads, d, attn_chunks(&a, pos, n)))
            .sum();
        let part = zeros(&ctx, len);
        let out = zeros(&ctx, count * width);
        let codes = Tensor::zeros(&ctx, &[count * width], DType::I8)?;
        let scales = zeros(&ctx, count * width / 16);
        let run = |grouped: bool, quant: bool, repeats: usize| -> Result<f64> {
            let pass = ctx.begin_concurrent()?;
            for _ in 0..repeats {
                if grouped {
                    attention_sessions(
                        &ctx,
                        &pass,
                        runs.clone(),
                        &q,
                        &part,
                        &out,
                        quant.then_some((&codes, &scales)),
                    )?;
                    pass.memory_barrier()?;
                } else {
                    let mut offset = 0;
                    for (a, pos, n) in runs.clone() {
                        let rows = |x: &Tensor, w| x.view(offset * w, &[n * w]);
                        attention_q8x(
                            &ctx,
                            &pass,
                            &a,
                            &rows(&q, width)?,
                            &part,
                            &rows(&out, width)?,
                            pos,
                            n,
                            n,
                            quant.then_some((
                                &rows(&codes, width)?,
                                &rows(&scales, width / 16)?,
                            )),
                        )?;
                        offset += n;
                        pass.memory_barrier()?;
                    }
                }
            }
            let t = std::time::Instant::now();
            pass.commit_wait()?;
            Ok(t.elapsed().as_secs_f64() * 1e6 / repeats as f64)
        };
        for quant in [false, true] {
            run(false, quant, 1)?;
            let outputs = [&out, &codes, &scales];
            let expected = outputs.map(|t| t.raw_bytes().to_vec());
            assert!(out.to_f32()?.iter().all(|x| x.is_finite()));
            for t in outputs.into_iter().chain([&part]) {
                t.zero_fill();
            }
            run(true, quant, 1)?;
            for (i, (t, bytes)) in outputs.iter().zip(expected).enumerate() {
                assert!(
                    t.raw_bytes() == bytes,
                    "different d={d} quant={quant} tensor {i}"
                );
            }
        }
        if timing {
            for i in 0..6 {
                for grouped in [i % 2 == 1, i % 2 == 0] {
                    println!(
                        "Gemma d={d} {positions:?}, grouped={grouped}: {:.1} us",
                        run(grouped, true, 24)?
                    );
                }
            }
        }
    }
    Ok(())
}

/// Multi-row `gemma4_moe_gate_up_iq2_xxs_xh_r{2,4}` (gemma4_moe_fast.comp)
/// must be bit-identical to baseline `r1` on both F32 `mid` and paired F16
/// `mid_h` (plus unwritten sentinel tails) across `m = 1, 4, 8`, `K = 512,
/// 2816`, and `F = 32, 96, 704` (`F % 32 == 0` is required by the paired F16
/// layout of `mid_h`).
#[cfg(target_os = "linux")]
#[test]
fn moe_gate_up_iq2_xxs_xh_multirow_matches_r1_bitwise() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x64_0002_0004);
    let experts = 10usize;
    let used = 8usize;
    let sentinel_f32 = 0x7fc1_2345u32;
    let sentinel_f16 = 0x7e21u16;
    for &k in &[512usize, 2816] {
        for &ff in &[32usize, 96, 704] {
            let gu_raw =
                random_blocks(&mut rng, GgmlType::Iq2Xxs, experts * 2 * ff * k);
            let gu = QWeight::from_bytes(
                &ctx,
                &gu_raw,
                GgmlType::Iq2Xxs,
                k,
                experts * 2 * ff,
            )
            .unwrap();
            for &m in &[1usize, 4, 8] {
                let xv: Vec<f32> = f32s(&mut rng, m * k, -1.5, 1.5);
                let tx = tensor(&ctx, &xv);
                let xh = Tensor::zeros(&ctx, &[m * k], DType::F16).unwrap();
                run(&ctx, |p| {
                    crate::kernels::deepseek4::x_f16_iq2(&ctx, p, &tx, &xh, m, k)
                        .unwrap();
                });
                let sel: Vec<u32> = (0..m * used)
                    .map(|idx| match idx {
                        0 => (experts - 1) as u32,
                        1 if m * used > 1 => (experts - 1) as u32,
                        _ => rng.gen_range(0..experts as u32),
                    })
                    .collect();
                let ts = u32s(&ctx, &sel);
                let out_elems = m * used * ff;
                let tail_elems = 64usize;
                let buf_elems = out_elems + tail_elems;
                let init_mid = vec![sentinel_f32; buf_elems];
                let init_mid_h = vec![sentinel_f16; buf_elems];
                let run_r = |r: usize| {
                    let mid = Tensor::from_bytes(
                        &ctx,
                        bytemuck::cast_slice(&init_mid),
                        &[buf_elems],
                        DType::F32,
                    )
                    .unwrap();
                    let mid_h = Tensor::from_bytes(
                        &ctx,
                        bytemuck::cast_slice(&init_mid_h),
                        &[buf_elems],
                        DType::F16,
                    )
                    .unwrap();
                    run(&ctx, |p| {
                        moe_gate_up_iq2_xxs_xh_with_r(
                            &ctx, p, &gu, ff, &xh, &ts, &mid, &mid_h, m, used, r,
                        )
                        .unwrap();
                    });
                    (mid.raw_bytes().to_vec(), mid_h.raw_bytes().to_vec())
                };
                let (ref_mid, ref_mid_h) = run_r(1);
                let exp_tail_mid: &[u8] = bytemuck::cast_slice(&init_mid[out_elems..]);
                let exp_tail_mid_h: &[u8] =
                    bytemuck::cast_slice(&init_mid_h[out_elems..]);
                assert_eq!(
                    &ref_mid[out_elems * 4..],
                    exp_tail_mid,
                    "r1 mid tail touched K={k} F={ff} m={m}"
                );
                assert_eq!(
                    &ref_mid_h[out_elems * 2..],
                    exp_tail_mid_h,
                    "r1 mid_h tail touched K={k} F={ff} m={m}"
                );
                for &r in &[2usize, 4] {
                    let (got_mid, got_mid_h) = run_r(r);
                    assert!(
                        got_mid == ref_mid,
                        "mid mismatch r={r} vs r=1 for K={k} F={ff} m={m}"
                    );
                    assert!(
                        got_mid_h == ref_mid_h,
                        "mid_h mismatch r={r} vs r=1 for K={k} F={ff} m={m}"
                    );
                }
            }
        }
    }
}

/// Interleaved ABBA timing probe for `gemma4_moe_gate_up_iq2_xxs_xh` at
/// `R = 1, 2, 4` on Gemma-4's routed-expert shape (`K=2816, F=704, used=8,
/// E=16`, 4 weight copies so weights stream from DRAM, `m = 1, 4, 8`).
/// Reports `us/layer` and speedup vs `r1`.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn moe_gate_up_iq2_xxs_xh_multirow_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x64_0007_0001);
    let repeat: usize = std::env::var("LILY_GEMMA4_REPEAT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);
    let (experts, k, ff, used) = (16usize, 2816usize, 704usize, 8usize);
    let layers: Vec<QWeight> = (0..4)
        .map(|_| {
            let raw = random_blocks(&mut rng, GgmlType::Iq2Xxs, experts * 2 * ff * k);
            QWeight::from_bytes(&ctx, &raw, GgmlType::Iq2Xxs, k, experts * 2 * ff)
                .unwrap()
        })
        .collect();
    let rs = [1usize, 2, 4];
    let order = [0usize, 1, 2, 2, 1, 0];
    let rounds = 4usize;

    for &m in &[1usize, 4, 8] {
        let sel: Vec<u32> = (0..m * used)
            .map(|idx| ((idx / used * 5 + (idx % used) * 2) % experts) as u32)
            .collect();
        let ts = u32s(&ctx, &sel);
        let tx = tensor(&ctx, &f32s(&mut rng, m * k, -1.0, 1.0));
        let xh = Tensor::zeros(&ctx, &[m * k], DType::F16).unwrap();
        let mid = zeros(&ctx, m * used * ff);
        let mid_h = Tensor::zeros(&ctx, &[m * used * ff], DType::F16).unwrap();
        run(&ctx, |p| {
            crate::kernels::deepseek4::x_f16_iq2(&ctx, p, &tx, &xh, m, k).unwrap();
        });
        // Warm up all three pipelines before timing.
        for &r in &rs {
            run(&ctx, |p| {
                moe_gate_up_iq2_xxs_xh_with_r(
                    &ctx, p, &layers[0], ff, &xh, &ts, &mid, &mid_h, m, used, r,
                )
                .unwrap();
            });
        }
        let mut best = [f64::MAX; 3];
        for _ in 0..rounds {
            for &idx in &order {
                let r = rs[idx];
                let pass = ctx.begin().unwrap();
                for rep in 0..repeat {
                    let gu = &layers[rep % layers.len()];
                    moe_gate_up_iq2_xxs_xh_with_r(
                        &ctx, &pass, gu, ff, &xh, &ts, &mid, &mid_h, m, used, r,
                    )
                    .unwrap();
                }
                let t = std::time::Instant::now();
                pass.commit_wait().unwrap();
                best[idx] = best[idx].min(t.elapsed().as_secs_f64());
            }
        }
        let us: [f64; 3] = std::array::from_fn(|i| best[i] / repeat as f64 * 1e6);
        println!(
            "g4_gu_iq2_xh m={m} | r1={:7.1} us/layer | r2={:7.1} us/layer ({:4.2}x) | r4={:7.1} us/layer ({:4.2}x)",
            us[0],
            us[1],
            us[0] / us[1],
            us[2],
            us[0] / us[2],
        );
    }
}

/// Bitwise parity test for `gemma4_moe_down_iq4_nl_xh_r{2,4}` vs baseline
/// `R = 1` across `m = 1, 4, 8`, `F = 128, 704`, `H = 24, 37, 38, 39, 96, 3840`
/// (including odd, non-multiple-of-16, and non-multiple-of-32 tails covering
/// both `R = 2` and `R = 4` clamping with sentinel values past `m * H`), and
/// `used = 4, 8`.
#[cfg(target_os = "linux")]
#[test]
fn moe_down_iq4_nl_xh_multirow_matches_r1_bitwise() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x64_0008_0001);
    let experts = 16usize;
    let sentinel_f32 = f32::from_bits(0x7fc0_1234);
    for &(ff, hidden) in &[
        (128usize, 24usize),
        (128, 37),
        (128, 38),
        (704, 24),
        (704, 38),
        (704, 39),
        (704, 96),
        (704, 3840),
    ] {
        let raw = random_blocks(&mut rng, GgmlType::Iq4Nl, experts * hidden * ff);
        let down =
            QWeight::from_bytes(&ctx, &raw, GgmlType::Iq4Nl, ff, experts * hidden)
                .unwrap();
        for &used in &[4usize, 8] {
            for &m in &[1usize, 4, 8] {
                let sel: Vec<u32> = (0..m * used)
                    .map(|idx| ((idx / used * 5 + (idx % used) * 3) % experts) as u32)
                    .collect();
                let ts = u32s(&ctx, &sel);
                let rw = f32s(&mut rng, m * used, 0.01, 0.5);
                let tw = tensor(&ctx, &rw);
                let mid_h_vals: Vec<f16> = f32s(&mut rng, m * used * ff, -1.0, 1.0)
                    .into_iter()
                    .map(f16::from_f32)
                    .collect();
                let mid_h = Tensor::from_bytes(
                    &ctx,
                    bytemuck::cast_slice(&mid_h_vals),
                    &[m * used * ff],
                    DType::F16,
                )
                .unwrap();
                let out_elems = m * hidden;
                let buf_elems = out_elems + 64;
                let init_out = vec![sentinel_f32; buf_elems];
                let run_r = |r: usize| {
                    let out = Tensor::from_bytes(
                        &ctx,
                        bytemuck::cast_slice(&init_out),
                        &[buf_elems],
                        DType::F32,
                    )
                    .unwrap();
                    run(&ctx, |p| {
                        moe_down_iq4_nl_xh_with_r(
                            &ctx, p, &down, hidden, &mid_h, &ts, &tw, &out, m, used, r,
                        )
                        .unwrap();
                    });
                    out.raw_bytes().to_vec()
                };
                let ref_out = run_r(1);
                let exp_tail: &[u8] = bytemuck::cast_slice(&init_out[out_elems..]);
                assert_eq!(
                    &ref_out[out_elems * 4..],
                    exp_tail,
                    "r1 out tail touched F={ff} H={hidden} used={used} m={m}"
                );
                let ref_f32: &[f32] = bytemuck::cast_slice(&ref_out);
                for &r in &[2usize, 4] {
                    let got_out = run_r(r);
                    let got_f32: &[f32] = bytemuck::cast_slice(&got_out);
                    assert_eq!(
                        &got_out[out_elems * 4..],
                        exp_tail,
                        "r={r} out tail touched F={ff} H={hidden} used={used} m={m}"
                    );
                    for i in 0..out_elems {
                        assert_eq!(
                            got_f32[i].to_bits(),
                            ref_f32[i].to_bits(),
                            "out[{i}] mismatch r={r} vs r=1 for F={ff} H={hidden} used={used} m={m}: got={} ({:#010x}) ref={} ({:#010x})",
                            got_f32[i],
                            got_f32[i].to_bits(),
                            ref_f32[i],
                            ref_f32[i].to_bits(),
                        );
                    }
                }
            }
        }
    }
}

/// Interleaved ABBA timing probe for `gemma4_moe_down_iq4_nl_xh` at
/// `R = 1, 2, 4` on Gemma-4's routed-expert shape (`F=704, H=3840, used=8,
/// E=128`, weight-copy count sized from a >= 256 MiB budget so even `m = 1`
/// streams from DRAM, `m = 1, 4, 8, 16`). Reports `us/layer`, speedup vs
/// `r1`, and effective `GB/s` (based on unique expert bytes read per dispatch).
#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn moe_down_iq4_nl_xh_multirow_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x64_0008_0002);
    let repeat: usize = std::env::var("LILY_GEMMA4_REPEAT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);
    let (experts, ff, hidden, used) = (128usize, 704usize, 3840usize, 8usize);
    let row_bytes =
        (ff / GgmlType::Iq4Nl.block_values()) * GgmlType::Iq4Nl.block_bytes();
    let layer_bytes = experts * hidden * row_bytes;
    let min_budget = 256usize * 1024 * 1024;
    let copies = min_budget.div_ceil(layer_bytes);
    let layers: Vec<QWeight> = (0..copies)
        .map(|_| {
            let raw = random_blocks(&mut rng, GgmlType::Iq4Nl, experts * hidden * ff);
            QWeight::from_bytes(&ctx, &raw, GgmlType::Iq4Nl, ff, experts * hidden)
                .unwrap()
        })
        .collect();
    let rs = [1usize, 2, 4];
    let order = [0usize, 1, 2, 2, 1, 0];
    let rounds = 4usize;

    for &m in &[1usize, 4, 8, 16] {
        // Rotate disjoint expert sets across repetitions so small `m` streams
        // across all `copies * layer_bytes` (>= 256 MiB) rather than SLC.
        let num_sels = experts.div_ceil(m * used);
        let sels: Vec<Tensor> = (0..num_sels)
            .map(|k| {
                let sel: Vec<u32> = (0..m * used)
                    .map(|idx| ((k * m * used + idx) % experts) as u32)
                    .collect();
                u32s(&ctx, &sel)
            })
            .collect();
        let unique_experts = (m * used).min(experts);
        let bytes_per_dispatch = (unique_experts * hidden * row_bytes) as f64;
        let tw = tensor(&ctx, &f32s(&mut rng, m * used, 0.01, 0.5));
        let mid_h_vals: Vec<f16> = f32s(&mut rng, m * used * ff, -1.0, 1.0)
            .into_iter()
            .map(f16::from_f32)
            .collect();
        let mid_h = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&mid_h_vals),
            &[m * used * ff],
            DType::F16,
        )
        .unwrap();
        let out = zeros(&ctx, m * hidden);
        // Warm up all three pipelines before timing.
        for &r in &rs {
            run(&ctx, |p| {
                moe_down_iq4_nl_xh_with_r(
                    &ctx, p, &layers[0], hidden, &mid_h, &sels[0], &tw, &out, m, used,
                    r,
                )
                .unwrap();
            });
        }
        let iter_repeat = repeat.max(copies * num_sels);
        let mut best = [f64::MAX; 3];
        for _ in 0..rounds {
            for &idx in &order {
                let r = rs[idx];
                let pass = ctx.begin().unwrap();
                for rep in 0..iter_repeat {
                    let down = &layers[rep % layers.len()];
                    let ts = &sels[(rep / layers.len()) % sels.len()];
                    moe_down_iq4_nl_xh_with_r(
                        &ctx, &pass, down, hidden, &mid_h, ts, &tw, &out, m, used, r,
                    )
                    .unwrap();
                }
                let t = std::time::Instant::now();
                pass.commit_wait().unwrap();
                best[idx] = best[idx].min(t.elapsed().as_secs_f64());
            }
        }
        let us: [f64; 3] = std::array::from_fn(|i| best[i] / iter_repeat as f64 * 1e6);
        let gbs: [f64; 3] = std::array::from_fn(|i| {
            bytes_per_dispatch / (best[i] / iter_repeat as f64) / 1e9
        });
        println!(
            "g4_down_iq4_xh m={m:2} (copies={copies}, uniq={unique_experts:3}) | r1={:7.1} us ({:5.1} GB/s) | r2={:7.1} us ({:4.2}x, {:5.1} GB/s) | r4={:7.1} us ({:4.2}x, {:5.1} GB/s)",
            us[0],
            gbs[0],
            us[1],
            us[0] / us[1],
            gbs[1],
            us[2],
            us[0] / us[2],
            gbs[2],
        );
    }
}

#[cfg(target_os = "linux")]
mod i8_nax_tests {
    use super::*;

    const I8A_MIN_AMAX: f32 = f32::from_bits(0x0d80_0000);

    fn splash_quant_group32(src: &[f32]) -> ([i8; 32], f32, f32) {
        assert_eq!(src.len(), 32);
        if src.iter().any(|v| !v.is_finite()) {
            return ([0i8; 32], f32::NAN, f32::NAN);
        }
        let amax = src.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        if amax <= I8A_MIN_AMAX || amax.is_nan() {
            return ([0i8; 32], 0.0, 0.0);
        }
        let sx = amax / 127.0;
        let inv = 127.0 / amax;
        let mut codes = [0i8; 32];
        let mut qsum = 0i32;
        for i in 0..32 {
            let q = (src[i] * inv).clamp(-127.0, 127.0).round_ties_even() as i32;
            codes[i] = q as i8;
            qsum += q;
        }
        (codes, sx, qsum as f32)
    }

    fn splash_dequant_row(row: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(row.len());
        for g in row.chunks_exact(32) {
            let (q, sx, _) = splash_quant_group32(g);
            for c in q {
                out.push(sx * c as f32);
            }
        }
        out
    }

    fn unpack_mat_i8_g32(raw: &[u8], m: usize, k: usize) -> (Vec<i8>, Vec<(f32, f32)>) {
        let k32 = k / 32;
        let mut codes = vec![0i8; m * k];
        let mut meta = vec![(0.0f32, 0.0f32); m * k32];
        let meta_base = m * k;
        for row in 0..m {
            for g in 0..k32 {
                let g_base = row * k + g * 32;
                // Reconstruct 32 contiguous codes from `i8a_quant_group_g32_x4`
                // layout: 4 uvec2 pairs at pair_idx = 0,1,2,3.
                for pair_idx in 0..4usize {
                    let odd = pair_idx >> 1;
                    let half = pair_idx & 1;
                    let off = g_base + pair_idx * 8;
                    for kh in 0..2usize {
                        let word = u32::from_le_bytes(
                            raw[off + kh * 4..off + kh * 4 + 4].try_into().unwrap(),
                        );
                        for j in 0..4usize {
                            let c = (word >> (8 * j)) as i8;
                            let idx = kh * 16 + half * 8 + odd + 2 * j;
                            codes[row * k + g * 32 + idx] = c;
                        }
                    }
                }
                let m_off = meta_base + (row * k32 + g) * 8;
                let sx = f32::from_le_bytes(raw[m_off..m_off + 4].try_into().unwrap());
                let qs =
                    f32::from_le_bytes(raw[m_off + 4..m_off + 8].try_into().unwrap());
                meta[row * k32 + g] = (sx, qs);
            }
        }
        (codes, meta)
    }

    #[test]
    fn moe_i8_takes_matches_block_constraints() {
        assert!(!moe_i8_takes(GgmlType::Q4K, 704));
        assert!(!moe_i8_takes(GgmlType::Q5K, 704));
        assert!(!moe_i8_takes(GgmlType::Q6K, 704));
        assert!(moe_i8_takes(GgmlType::Q8_0, 704));
        assert!(moe_i8_takes(GgmlType::Q4K, 2816));
        assert!(moe_i8_takes(GgmlType::Q5K, 2816));
        assert!(moe_i8_takes(GgmlType::Q6K, 2816));
        assert!(moe_i8_takes(GgmlType::Q8_0, 2816));
        assert!(!moe_i8_takes(GgmlType::Iq4Nl, 2816));
        assert!(!moe_i8_takes(GgmlType::Iq2Xxs, 2816));
    }

    #[test]
    fn i8_kquant_dense_matches_cpu_splash() {
        let ctx = ctx();
        if !ctx.matrix16_int8() {
            return;
        }
        let mut rng = StdRng::seed_from_u64(0x55AA_1234);
        for &(m, k, n) in
            &[(16, 256, 64), (17, 512, 73), (64, 256, 128), (73, 512, 100)]
        {
            let mut x = f32s(&mut rng, m * k, -1.5, 1.5);
            // Exercise near-zero zeroing (amax <= 2^-100) and NaN propagation.
            if m >= 16 && k >= 256 {
                for c in 0..32 {
                    x[k + 32 + c] = 1e-35;
                }
                x[2 * k + 5] = f32::NAN;
                x[3 * k + 7] = f32::INFINITY;
            }
            let tx = tensor(&ctx, &x);
            let scratch_len =
                crate::kernels::glm53::i8_kquant_scratch_bytes(m, k).unwrap();
            let scratch = Tensor::zeros(&ctx, &[scratch_len], DType::I8).unwrap();

            let tys = [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K];
            let mut raws = Vec::new();
            let mut weights = Vec::new();
            let mut outs = Vec::new();
            let mut wants = Vec::new();
            for (ti, &ty) in tys.iter().enumerate() {
                let raw = random_blocks(&mut rng, ty, n * k);
                // Shift weight buffer by 4 bytes on alternating cases to test
                // non-zero view offsets (`Tensor::view` enforces 4-byte offset
                // alignment; odd Q6_K/Q8_0 rows still hit 2-byte-aligned reads).
                let pad = if ti == 1 { 4usize } else { 0usize };
                let mut padded = vec![0xA5u8; pad];
                padded.extend_from_slice(&raw);
                let buf = Tensor::from_bytes(&ctx, &padded, &[padded.len()], DType::I8)
                    .unwrap();
                let view = buf.view(pad, &[raw.len()]).unwrap();
                let w = QWeight::new(view, ty, k, n).unwrap();
                let w_f32 = decode(ty, &raw);
                let mut want = vec![0.0f32; m * n];
                for r in 0..m {
                    let xq = splash_dequant_row(&x[r * k..(r + 1) * k]);
                    for c in 0..n {
                        want[r * n + c] = dot(&xq, &w_f32[c * k..(c + 1) * k]);
                    }
                }
                raws.push(buf);
                weights.push(w);
                outs.push(zeros(&ctx, m * n));
                wants.push(want);
            }
            let sets: Vec<(&QWeight, &Tensor)> = weights.iter().zip(&outs).collect();
            let policy =
                crate::kernels::projection::ProjectionRows { len: m, gemv_limit: 8 };
            assert!(policy.can_use_i8_kquant_raw(&ctx, &sets, &tx, &scratch));
            run(&ctx, |p| {
                policy
                    .project_with_scratch(
                        &ctx,
                        p,
                        &scratch,
                        &tx,
                        &sets,
                        crate::kernels::glm53::GemvMode::Standard,
                    )
                    .unwrap();
            });
            for (ti, &ty) in tys.iter().enumerate() {
                let got = outs[ti].to_f32().unwrap();
                let want = &wants[ti];
                for r in 0..m {
                    for c in 0..n {
                        let g = got[r * n + c];
                        let wv = want[r * n + c];
                        if r == 2 || r == 3 {
                            assert!(
                                g.is_nan(),
                                "{ty:?} m={m} k={k} n={n} row={r} col={c}: expected NaN, got {g}"
                            );
                        } else {
                            let tol = 2e-3 + 2e-3 * wv.abs();
                            assert!(
                                (g - wv).abs() <= tol,
                                "{ty:?} m={m} k={k} n={n} row={r} col={c}: got {g} want {wv}"
                            );
                        }
                    }
                }
            }
            let _ = raws;
        }
    }

    #[test]
    fn moe_i8_quant_and_geglu_match_cpu_splash() {
        let ctx = ctx();
        if !ctx.matrix16_int8() {
            return;
        }
        let mut rng = StdRng::seed_from_u64(0xCAFE_0102);
        let (m, k) = (9, 128);
        let mut x = f32s(&mut rng, m * k, -2.0, 2.0);
        for c in 0..32 {
            x[k + 32 + c] = 1e-35;
        }
        x[2 * k + 11] = f32::NAN;
        let tx = tensor(&ctx, &x);
        let out_bytes = m * k + m * (k / 32) * 8;
        let out_i8 = Tensor::zeros(&ctx, &[out_bytes], DType::I8).unwrap();
        run(&ctx, |p| {
            quant_f32_to_i8_g32_moe_qs(&ctx, p, &tx, &out_i8, m, k).unwrap();
        });
        let (codes, meta) = unpack_mat_i8_g32(out_i8.raw_bytes(), m, k);
        for row in 0..m {
            for g in 0..(k / 32) {
                let (wq, wsx, wqs) =
                    splash_quant_group32(&x[row * k + g * 32..row * k + (g + 1) * 32]);
                let (gsx, gqs) = meta[row * (k / 32) + g];
                if wsx.is_nan() {
                    assert!(gsx.is_nan() && gqs.is_nan(), "row {row} g {g}");
                } else {
                    assert_eq!(gsx.to_bits(), wsx.to_bits(), "sx row {row} g {g}");
                    assert_eq!(gqs.to_bits(), wqs.to_bits(), "qs row {row} g {g}");
                    assert_eq!(
                        &codes[row * k + g * 32..row * k + (g + 1) * 32],
                        &wq[..],
                        "codes row {row} g {g}"
                    );
                }
            }
        }

        // Fused GeGLU -> MAT_I8_G32
        let (pairs, ff) = (7, 128);
        let mut gu = f32s(&mut rng, pairs * 2 * ff, -3.0, 3.0);
        gu[3 * 2 * ff + 9] = f32::NAN;
        let wts = f32s(&mut rng, pairs, 0.05, 0.9);
        let tgu = tensor(&ctx, &gu);
        let tw = tensor(&ctx, &wts);
        let mid_i8 =
            Tensor::zeros(&ctx, &[pairs * ff + pairs * (ff / 32) * 8], DType::I8)
                .unwrap();
        run(&ctx, |p| {
            moe_geglu_to_i8_g32(&ctx, p, &tgu, &tw, &mid_i8, ff, pairs).unwrap();
        });
        let (mcodes, mmeta) = unpack_mat_i8_g32(mid_i8.raw_bytes(), pairs, ff);
        for p in 0..pairs {
            let mut ref_mid = vec![0.0f32; ff];
            for j in 0..ff {
                let g = gu[p * 2 * ff + j];
                let u = gu[p * 2 * ff + ff + j];
                ref_mid[j] = wts[p] * (gelu(g) * u);
            }
            for g in 0..(ff / 32) {
                let (wq, wsx, wqs) =
                    splash_quant_group32(&ref_mid[g * 32..(g + 1) * 32]);
                let (gsx, gqs) = mmeta[p * (ff / 32) + g];
                if wsx.is_nan() {
                    assert!(gsx.is_nan() && gqs.is_nan(), "pair {p} g {g}");
                } else {
                    assert!(
                        (gsx - wsx).abs() <= 1e-6 + 1e-5 * wsx.abs(),
                        "geglu sx p={p} g={g}: {gsx} vs {wsx}"
                    );
                    assert_eq!(gqs.to_bits(), wqs.to_bits(), "geglu qs p={p} g={g}");
                    assert_eq!(
                        &mcodes[p * ff + g * 32..p * ff + (g + 1) * 32],
                        &wq[..],
                        "geglu codes p={p} g={g}"
                    );
                }
            }
        }
    }

    #[test]
    fn moe_grouped_i8_matches_cpu_splash() {
        let ctx = ctx();
        if !ctx.matrix16_int8() {
            return;
        }
        let mut rng = StdRng::seed_from_u64(0xB00B_5678);
        for &(gt, dt, hid, ff, ne, used, m) in &[
            (GgmlType::Q5K, GgmlType::Q8_0, 256, 64, 6, 4, 17),
            (GgmlType::Q5K, GgmlType::Q8_0, 512, 128, 12, 8, 140),
            (GgmlType::Q5K, GgmlType::Q8_0, 512, 704, 4, 2, 18),
            (GgmlType::Q4K, GgmlType::Q6K, 256, 256, 6, 4, 19),
            (GgmlType::Q6K, GgmlType::Q5K, 256, 256, 6, 4, 16),
            (GgmlType::Q5K, GgmlType::Iq4Nl, 256, 64, 6, 4, 17),
        ] {
            let gu_raw = random_blocks(&mut rng, gt, ne * 2 * ff * hid);
            let dn_raw = random_blocks(&mut rng, dt, ne * hid * ff);
            let gu = QWeight::from_bytes(&ctx, &gu_raw, gt, hid, ne * 2 * ff).unwrap();
            let dn = QWeight::from_bytes(&ctx, &dn_raw, dt, ff, ne * hid).unwrap();
            let guw = decode(gt, &gu_raw);
            let dnw = decode(dt, &dn_raw);
            let x = f32s(&mut rng, m * hid, -1.0, 1.0);
            let sel: Vec<u32> = (0..m * used)
                .map(|i| ((i / used * 3 + (i % used) * 2) % ne) as u32)
                .collect();
            let wts = f32s(&mut rng, m * used, 0.1, 0.5);
            let tx = tensor(&ctx, &x);
            let ts = u32s(&ctx, &sel);
            let tw = tensor(&ctx, &wts);
            let out = zeros(&ctx, m * hid);
            let sc = MoeGroupScratch::new(&ctx, m, used, ne, ff, hid).unwrap();
            run(&ctx, |p| {
                moe_grouped(
                    &ctx, p, &gu, &dn, ff, &tx, &ts, &tw, &out, &sc, m, used, ne,
                )
                .unwrap();
            });
            let dn_uses_i8 = moe_i8_takes(dt, ff);
            let mut want = vec![0.0f32; m * hid];
            // Bound for borderline `±1` int8 code flips in `moe_geglu_to_i8_g32`
            // caused by F32 summation-order / tanh differences in `gate_up`
            // crossing a `.5` rounding tie.
            let mut step_bound = vec![0.0f32; m * hid];
            for i in 0..m {
                let xq = splash_dequant_row(&x[i * hid..(i + 1) * hid]);
                for s in 0..used {
                    let e = sel[i * used + s] as usize;
                    let w = wts[i * used + s];
                    let mut mid = vec![0.0f32; ff];
                    for r in 0..ff {
                        let g = dot(&guw[(e * 2 * ff + r) * hid..][..hid], &xq);
                        let u = dot(&guw[(e * 2 * ff + ff + r) * hid..][..hid], &xq);
                        mid[r] = w * (gelu(g) * u);
                    }
                    let (mid_q, mid_sx) = if dn_uses_i8 {
                        let mut q = Vec::with_capacity(ff);
                        let mut sxs = Vec::with_capacity(ff / 32);
                        for g in mid.chunks_exact(32) {
                            let (codes, sx, _) = splash_quant_group32(g);
                            sxs.push(sx);
                            for c in codes {
                                q.push(sx * c as f32);
                            }
                        }
                        (q, sxs)
                    } else {
                        (
                            mid.into_iter()
                                .map(|v| half::bf16::from_f32(v).to_f32())
                                .collect(),
                            Vec::new(),
                        )
                    };
                    for r in 0..hid {
                        let d_row = &dnw[(e * hid + r) * ff..][..ff];
                        if dn_uses_i8 {
                            want[i * hid + r] += dot(d_row, &mid_q);
                            let max_step = d_row
                                .iter()
                                .enumerate()
                                .map(|(j, &dv)| dv.abs() * mid_sx[j / 32])
                                .fold(0.0f32, f32::max);
                            step_bound[i * hid + r] += max_step;
                        } else {
                            // Non-INT8 down (`glm53_gemm_moe_*`) rounds weights
                            // to BF16 in `GM_STORE_TILE2` before MMA.
                            let d_bf16: Vec<f32> = d_row
                                .iter()
                                .map(|&v| half::bf16::from_f32(v).to_f32())
                                .collect();
                            want[i * hid + r] += dot(&d_bf16, &mid_q);
                        }
                    }
                }
            }
            let got = out.to_f32().unwrap();
            let base_tol = if dn_uses_i8 { 5e-3 } else { 2e-2 };
            for (idx, (&a, &e)) in got.iter().zip(&want).enumerate() {
                let tol = base_tol + base_tol * e.abs() + step_bound[idx];
                assert!(
                    (a - e).abs() <= tol,
                    "{gt:?}/{dt:?} m={m} ff={ff} mismatch at {idx}: actual={a} expected={e} (tol {tol})"
                );
            }
        }
    }

    #[test]
    fn moe_gu_i8_matches_unfused_bit_exact() {
        let ctx = ctx();
        if !ctx.matrix16_int8() {
            return;
        }
        let mut rng = StdRng::seed_from_u64(0x11A0_2026);
        let cases: &[(GgmlType, GgmlType, usize, usize, usize, usize, usize)] = &[
            // Q8_0 odd multiples of 32 (exercises h32=1 guard and F%64==32).
            (GgmlType::Q8_0, GgmlType::Q8_0, 96, 96, 5, 4, 19),
            // Q8_0 single-row and multi-tile shapes.
            (GgmlType::Q8_0, GgmlType::Q8_0, 256, 64, 6, 4, 1),
            (GgmlType::Q8_0, GgmlType::Q8_0, 256, 64, 6, 4, 73),
            // Gemma4-26B-A4B F=704 with Q5_K gate_up and Q8_0 down.
            (GgmlType::Q5K, GgmlType::Q8_0, 512, 704, 4, 2, 18),
            // Eligible K-quant gate_up + K-quant down.
            (GgmlType::Q4K, GgmlType::Q6K, 256, 256, 6, 4, 19),
            (GgmlType::Q6K, GgmlType::Q5K, 256, 256, 6, 4, 17),
            (GgmlType::Q5K, GgmlType::Q4K, 256, 256, 5, 4, 35),
        ];

        for &(gt, dt, hid, ff, ne, used, m) in cases {
            let pairs = m * used;
            let gu_raw = random_blocks(&mut rng, gt, ne * 2 * ff * hid);
            let dn_raw = random_blocks(&mut rng, dt, ne * hid * ff);
            let gu = QWeight::from_bytes(&ctx, &gu_raw, gt, hid, ne * 2 * ff).unwrap();
            let dn = QWeight::from_bytes(&ctx, &dn_raw, dt, ff, ne * hid).unwrap();
            let x = f32s(&mut rng, m * hid, -1.5, 1.5);
            let sel: Vec<u32> = (0..pairs)
                .map(|i| ((i / used * 3 + (i % used) * 2) % ne) as u32)
                .collect();
            let wts = f32s(&mut rng, pairs, 0.05, 0.8);
            let tx = tensor(&ctx, &x);
            let ts = u32s(&ctx, &sel);
            let tw = tensor(&ctx, &wts);

            let max_tiles = pairs.div_ceil(64) + ne;
            let t_pairs = Tensor::zeros(&ctx, &[pairs], DType::U32).unwrap();
            let t_tiles = Tensor::zeros(&ctx, &[3 * max_tiles], DType::U32).unwrap();
            let t_count = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();
            let x_i8 = Tensor::zeros(&ctx, &[m * hid + m * (hid / 32) * 8], DType::I8)
                .unwrap();
            let gu_f32 = zeros(&ctx, pairs * 2 * ff);
            let mid_bytes = pairs * ff + pairs * (ff / 32) * 8;
            let mid_unfused = Tensor::zeros(&ctx, &[mid_bytes], DType::I8).unwrap();
            let mid_fused = Tensor::zeros(&ctx, &[mid_bytes], DType::I8).unwrap();
            let dn_unfused = zeros(&ctx, pairs * hid);
            let dn_fused = zeros(&ctx, pairs * hid);

            let x_shift = used.trailing_zeros() as usize;
            let outputs =
                GroupTiles { pairs: &t_pairs, tiles: &t_tiles, tile_count: &t_count };
            run(&ctx, |p| {
                let mt = outputs
                    .dispatch(&ctx, p, &ts, None, pairs, ne, 64, Grouping::Fixed)
                    .unwrap();
                quant_f32_to_i8_g32_moe_qs(&ctx, p, &tx, &x_i8, m, hid).unwrap();
                p.memory_barrier().unwrap();
                // Unfused: gemm_moe_i8 -> barrier -> moe_geglu_to_i8_g32.
                gemm_moe_i8(
                    &ctx,
                    p,
                    &gu,
                    &x_i8,
                    &gu_f32,
                    &t_pairs,
                    &t_tiles,
                    &t_count,
                    mt,
                    2 * ff,
                    x_shift,
                    m,
                )
                .unwrap();
                p.memory_barrier().unwrap();
                moe_geglu_to_i8_g32(&ctx, p, &gu_f32, &tw, &mid_unfused, ff, pairs)
                    .unwrap();
                // Fused: single gemm_moe_gu_i8 dispatch.
                gemm_moe_gu_i8(
                    &ctx, p, &gu, &x_i8, &tw, &mid_fused, &t_pairs, &t_tiles, &t_count,
                    mt, ff, x_shift, m, pairs,
                )
                .unwrap();
                p.memory_barrier().unwrap();
                gemm_moe_i8(
                    &ctx,
                    p,
                    &dn,
                    &mid_unfused,
                    &dn_unfused,
                    &t_pairs,
                    &t_tiles,
                    &t_count,
                    mt,
                    hid,
                    0,
                    pairs,
                )
                .unwrap();
                gemm_moe_i8(
                    &ctx, p, &dn, &mid_fused, &dn_fused, &t_pairs, &t_tiles, &t_count,
                    mt, hid, 0, pairs,
                )
                .unwrap();
            });

            // 1. Exact packed codes, scale bits, and qsum bits (full raw bytes).
            let u_raw = mid_unfused.raw_bytes();
            let f_raw = mid_fused.raw_bytes();
            let (u_codes, u_meta) = unpack_mat_i8_g32(u_raw, pairs, ff);
            let (f_codes, f_meta) = unpack_mat_i8_g32(f_raw, pairs, ff);
            assert_eq!(
                f_codes, u_codes,
                "{gt:?}/{dt:?} hid={hid} ff={ff} m={m}: packed int8 codes differ"
            );
            for (idx, (&(fsx, fqs), &(usx, uqs))) in
                f_meta.iter().zip(&u_meta).enumerate()
            {
                assert_eq!(
                    fsx.to_bits(),
                    usx.to_bits(),
                    "{gt:?}/{dt:?} hid={hid} ff={ff} m={m} meta[{idx}] sx bits differ"
                );
                assert_eq!(
                    fqs.to_bits(),
                    uqs.to_bits(),
                    "{gt:?}/{dt:?} hid={hid} ff={ff} m={m} meta[{idx}] qsum bits differ"
                );
            }
            assert_eq!(
                f_raw, u_raw,
                "{gt:?}/{dt:?} hid={hid} ff={ff} m={m}: raw MAT_I8_G32 bytes differ"
            );

            // 2. Exact final Down GEMM output bits.
            let du = dn_unfused.to_f32().unwrap();
            let df = dn_fused.to_f32().unwrap();
            for (idx, (&a, &b)) in df.iter().zip(&du).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{gt:?}/{dt:?} hid={hid} ff={ff} m={m} down[{idx}] bits differ ({a} vs {b})"
                );
            }
        }
    }

    #[test]
    fn moe_gu_i8_edge_cases_bit_exact() {
        let ctx = ctx();
        if !ctx.matrix16_int8() {
            return;
        }
        let mut rng = StdRng::seed_from_u64(0xED6E_5511);

        // Part A: Slotted missing experts (`u32::MAX`), duplicated routes
        // (same token selecting the same expert across multiple slots with
        // distinct routing weights), nonfinite inputs (NaN / +Inf / -Inf in x
        // and weights), and tiny underflow values (`<= 2^-100`).
        for &gt in &[GgmlType::Q8_0, GgmlType::Q5K] {
            let (hid, ff, ne, n_slots, used, m) = (256, 64, 6, 4, 4, 21);
            let pairs = m * used;
            let gu_raw = random_blocks(&mut rng, gt, n_slots * 2 * ff * hid);
            let dn_raw = random_blocks(&mut rng, GgmlType::Q8_0, n_slots * hid * ff);
            let gu =
                QWeight::from_bytes(&ctx, &gu_raw, gt, hid, n_slots * 2 * ff).unwrap();
            let dn =
                QWeight::from_bytes(&ctx, &dn_raw, GgmlType::Q8_0, ff, n_slots * hid)
                    .unwrap();

            let mut x = f32s(&mut rng, m * hid, -1.2, 1.2);
            // Row 1: tiny subnormal/underflow values (below 2^-100).
            for c in 0..hid {
                x[hid + c] = 1e-35;
            }
            // Row 2: NaN in one group, finite elsewhere.
            x[2 * hid + 13] = f32::NAN;
            // Row 3: +Inf and -Inf.
            x[3 * hid + 7] = f32::INFINITY;
            x[3 * hid + 41] = f32::NEG_INFINITY;

            // Experts 2 and 5 are missing (`u32::MAX`); experts 0, 1, 3, 4 map
            // to slots 0, 1, 2, 3.
            let slot_map: Vec<u32> = vec![0, 1, u32::MAX, 2, 3, u32::MAX];
            // Include duplicated routes: token 0 picks expert 0 in all 4 slots,
            // token 4 picks missing expert 2 twice and expert 1 twice.
            let mut sel: Vec<u32> =
                (0..pairs).map(|i| ((i / used * 5 + (i % used)) % ne) as u32).collect();
            sel[0..4].copy_from_slice(&[0, 0, 0, 0]);
            sel[4 * used..4 * used + 4].copy_from_slice(&[2, 2, 1, 1]);

            let mut wts = f32s(&mut rng, pairs, 0.1, 0.9);
            // Distinct weights on duplicated routes of token 0.
            wts[0] = 0.125;
            wts[1] = -0.375;
            wts[2] = 0.75;
            wts[3] = 1e-38; // tiny weight forcing amax <= 2^-100 underflow
            // Non-finite weights on a live expert AND on a missing expert slot.
            wts[4 * used] = f32::NAN; // missing expert 2 with NaN weight
            wts[4 * used + 1] = 0.5; // missing expert 2 with finite weight
            wts[5 * used + 2] = f32::INFINITY; // live expert with +Inf weight

            let tx = tensor(&ctx, &x);
            let ts = u32s(&ctx, &sel);
            let t_slots = u32s(&ctx, &slot_map);
            let tw = tensor(&ctx, &wts);

            let max_tiles = pairs.div_ceil(64) + ne;
            let t_pairs = Tensor::zeros(&ctx, &[pairs], DType::U32).unwrap();
            let t_tiles = Tensor::zeros(&ctx, &[3 * max_tiles], DType::U32).unwrap();
            let t_count = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();
            let x_i8 = Tensor::zeros(&ctx, &[m * hid + m * (hid / 32) * 8], DType::I8)
                .unwrap();
            let gu_f32 = zeros(&ctx, pairs * 2 * ff);
            let mid_bytes = pairs * ff + pairs * (ff / 32) * 8;
            let mid_unfused = Tensor::zeros(&ctx, &[mid_bytes], DType::I8).unwrap();
            let mid_fused = Tensor::zeros(&ctx, &[mid_bytes], DType::I8).unwrap();
            let dn_unfused = zeros(&ctx, pairs * hid);
            let dn_fused = zeros(&ctx, pairs * hid);

            let x_shift = used.trailing_zeros() as usize;
            let outputs =
                GroupTiles { pairs: &t_pairs, tiles: &t_tiles, tile_count: &t_count };
            run(&ctx, |p| {
                let mt = outputs
                    .dispatch(
                        &ctx,
                        p,
                        &ts,
                        Some((&t_slots, n_slots)),
                        pairs,
                        ne,
                        64,
                        Grouping::Fixed,
                    )
                    .unwrap();
                quant_f32_to_i8_g32_moe_qs(&ctx, p, &tx, &x_i8, m, hid).unwrap();
                p.memory_barrier().unwrap();
                gemm_moe_i8(
                    &ctx,
                    p,
                    &gu,
                    &x_i8,
                    &gu_f32,
                    &t_pairs,
                    &t_tiles,
                    &t_count,
                    mt,
                    2 * ff,
                    x_shift,
                    m,
                )
                .unwrap();
                p.memory_barrier().unwrap();
                moe_geglu_to_i8_g32(&ctx, p, &gu_f32, &tw, &mid_unfused, ff, pairs)
                    .unwrap();
                gemm_moe_gu_i8(
                    &ctx, p, &gu, &x_i8, &tw, &mid_fused, &t_pairs, &t_tiles, &t_count,
                    mt, ff, x_shift, m, pairs,
                )
                .unwrap();
                p.memory_barrier().unwrap();
                gemm_moe_i8(
                    &ctx,
                    p,
                    &dn,
                    &mid_unfused,
                    &dn_unfused,
                    &t_pairs,
                    &t_tiles,
                    &t_count,
                    mt,
                    hid,
                    0,
                    pairs,
                )
                .unwrap();
                gemm_moe_i8(
                    &ctx, p, &dn, &mid_fused, &dn_fused, &t_pairs, &t_tiles, &t_count,
                    mt, hid, 0, pairs,
                )
                .unwrap();
            });

            let u_raw = mid_unfused.raw_bytes();
            let f_raw = mid_fused.raw_bytes();
            let (u_codes, u_meta) = unpack_mat_i8_g32(u_raw, pairs, ff);
            let (f_codes, f_meta) = unpack_mat_i8_g32(f_raw, pairs, ff);
            assert_eq!(f_codes, u_codes, "{gt:?} edge-case packed codes differ");
            for (idx, (&(fsx, fqs), &(usx, uqs))) in
                f_meta.iter().zip(&u_meta).enumerate()
            {
                assert_eq!(
                    fsx.to_bits(),
                    usx.to_bits(),
                    "{gt:?} edge-case meta[{idx}] sx bits differ"
                );
                assert_eq!(
                    fqs.to_bits(),
                    uqs.to_bits(),
                    "{gt:?} edge-case meta[{idx}] qsum bits differ"
                );
            }
            // Spot-check NaN hygiene on row 2, row 3, and NaN/Inf weights.
            for p_idx in [2 * used, 3 * used, 4 * used, 5 * used + 2] {
                for g in 0..(ff / 32) {
                    let (sx, qs) = f_meta[p_idx * (ff / 32) + g];
                    assert_eq!(
                        sx.to_bits(),
                        0x7fc0_0000,
                        "{gt:?} expected qNaN sx on pair {p_idx} g {g}"
                    );
                    assert_eq!(
                        qs.to_bits(),
                        0x7fc0_0000,
                        "{gt:?} expected qNaN qsum on pair {p_idx} g {g}"
                    );
                }
            }
            // Spot-check tiny-value underflow zeroing on row 1 and pair 3.
            for p_idx in [used, 3, 4 * used + 1] {
                for g in 0..(ff / 32) {
                    let (sx, qs) = f_meta[p_idx * (ff / 32) + g];
                    assert_eq!(
                        sx.to_bits(),
                        0,
                        "{gt:?} expected 0.0 sx on pair {p_idx} g {g}"
                    );
                    assert_eq!(
                        qs.to_bits(),
                        0,
                        "{gt:?} expected 0.0 qsum on pair {p_idx} g {g}"
                    );
                    assert!(
                        f_codes[p_idx * ff + g * 32..p_idx * ff + (g + 1) * 32]
                            .iter()
                            .all(|&c| c == 0),
                        "{gt:?} expected all-zero codes on pair {p_idx} g {g}"
                    );
                }
            }

            let du = dn_unfused.to_f32().unwrap();
            let df = dn_fused.to_f32().unwrap();
            for (idx, (&a, &b)) in df.iter().zip(&du).enumerate() {
                if a.is_nan() && b.is_nan() {
                    continue;
                }
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{gt:?} edge-case down[{idx}] bits differ ({a} vs {b})"
                );
            }
        }

        // Part B: Explicitly shuffled non-monotonic `pairs[]` across odd
        // partial tile heights (1, 2, 15, 16, 17, 33, 63, 64) plus a missing
        // slot tile (`u32::MAX`).
        let tile_sizes: &[usize] = &[1, 2, 15, 16, 17, 33, 63, 64, 5];
        let pairs: usize = tile_sizes.iter().sum(); // 216
        let used = 4usize;
        let m = pairs / used; // 54
        let (hid, ff, ne) = (256, 64, 4);
        let gu_raw = random_blocks(&mut rng, GgmlType::Q8_0, ne * 2 * ff * hid);
        let gu = QWeight::from_bytes(&ctx, &gu_raw, GgmlType::Q8_0, hid, ne * 2 * ff)
            .unwrap();
        let x = f32s(&mut rng, m * hid, -1.0, 1.0);
        let wts = f32s(&mut rng, pairs, -0.7, 0.7);

        // Deterministic Fisher-Yates shuffle of 0..pairs.
        let mut perm: Vec<u32> = (0..pairs as u32).collect();
        for i in (1..pairs).rev() {
            let j = rng.gen_range(0..=i);
            perm.swap(i, j);
        }
        let mut tiles_host: Vec<u32> = Vec::new();
        let mut off = 0usize;
        for (ti, &sz) in tile_sizes.iter().enumerate() {
            let exp =
                if ti == tile_sizes.len() - 1 { u32::MAX } else { (ti % ne) as u32 };
            tiles_host.extend_from_slice(&[exp, off as u32, sz as u32]);
            off += sz;
        }
        let n_tiles = tile_sizes.len();
        let tx = tensor(&ctx, &x);
        let tw = tensor(&ctx, &wts);
        let t_pairs = u32s(&ctx, &perm);
        let t_tiles = u32s(&ctx, &tiles_host);
        let t_count = u32s(&ctx, &[n_tiles as u32]);
        let x_i8 =
            Tensor::zeros(&ctx, &[m * hid + m * (hid / 32) * 8], DType::I8).unwrap();
        let gu_f32 = zeros(&ctx, pairs * 2 * ff);
        let mid_bytes = pairs * ff + pairs * (ff / 32) * 8;
        let mid_unfused = Tensor::zeros(&ctx, &[mid_bytes], DType::I8).unwrap();
        let mid_fused = Tensor::zeros(&ctx, &[mid_bytes], DType::I8).unwrap();
        let x_shift = used.trailing_zeros() as usize;
        run(&ctx, |p| {
            quant_f32_to_i8_g32_moe_qs(&ctx, p, &tx, &x_i8, m, hid).unwrap();
            p.memory_barrier().unwrap();
            gemm_moe_i8(
                &ctx,
                p,
                &gu,
                &x_i8,
                &gu_f32,
                &t_pairs,
                &t_tiles,
                &t_count,
                n_tiles,
                2 * ff,
                x_shift,
                m,
            )
            .unwrap();
            p.memory_barrier().unwrap();
            moe_geglu_to_i8_g32(&ctx, p, &gu_f32, &tw, &mid_unfused, ff, pairs)
                .unwrap();
            gemm_moe_gu_i8(
                &ctx, p, &gu, &x_i8, &tw, &mid_fused, &t_pairs, &t_tiles, &t_count,
                n_tiles, ff, x_shift, m, pairs,
            )
            .unwrap();
        });
        assert_eq!(
            mid_fused.raw_bytes(),
            mid_unfused.raw_bytes(),
            "shuffled-pairs partial tiles raw MAT_I8_G32 bytes differ"
        );
    }

    /// Isolated interleaved 5x ABAB GPU timing benchmark comparing unfused
    /// (`gemm_moe_i8` + barrier + `moe_geglu_to_i8_g32`) vs fused
    /// (`gemm_moe_gu_i8`), both for the Gate+Up+GeGLU stage and the full
    /// grouped MoE FFN on Gemma4-26B-A4B shapes (`H=2816, F=704, E=128, top8`).
    #[test]
    #[ignore = "timing only"]
    fn moe_grouped_gu_i8_timing() {
        let ctx = ctx();
        if !ctx.matrix16_int8() {
            return;
        }
        let mut rng = StdRng::seed_from_u64(0x64_7171);
        let (hid, ff, ne, used) = (2816usize, 704usize, 128usize, 8usize);
        let x_shift = used.trailing_zeros() as usize;

        for &(label, gt, dt, m) in &[
            ("q8_m1024", GgmlType::Q8_0, GgmlType::Q8_0, 1024usize),
            ("q8_m4096", GgmlType::Q8_0, GgmlType::Q8_0, 4096usize),
            ("q5k_q8_m1024", GgmlType::Q5K, GgmlType::Q8_0, 1024usize),
            ("q5k_q8_m4096", GgmlType::Q5K, GgmlType::Q8_0, 4096usize),
        ] {
            let pairs = m * used;
            let gu_raw = random_blocks(&mut rng, gt, ne * 2 * ff * hid);
            let dn_raw = random_blocks(&mut rng, dt, ne * hid * ff);
            let gu = QWeight::from_bytes(&ctx, &gu_raw, gt, hid, ne * 2 * ff).unwrap();
            let dn = QWeight::from_bytes(&ctx, &dn_raw, dt, ff, ne * hid).unwrap();
            let x = f32s(&mut rng, m * hid, -1.0, 1.0);
            let sel: Vec<u32> =
                (0..pairs).map(|i| ((i * 7 + (i / used) * 13) % ne) as u32).collect();
            let wts = f32s(&mut rng, pairs, 0.05, 0.4);
            let tx = tensor(&ctx, &x);
            let ts = u32s(&ctx, &sel);
            let tw = tensor(&ctx, &wts);
            let out = zeros(&ctx, m * hid);
            let sc = MoeGroupScratch::new(&ctx, m, used, ne, ff, hid).unwrap();
            // Prepare `sc.pairs`, `sc.tiles`, `sc.tile_count`, `sc.xb` once for
            // the Gate+Up-only measurement.
            let mut max_tiles = 0usize;
            run(&ctx, |p| {
                max_tiles = GroupTiles {
                    pairs: &sc.pairs,
                    tiles: &sc.tiles,
                    tile_count: &sc.tile_count,
                }
                .dispatch(&ctx, p, &ts, None, pairs, ne, 64, Grouping::Fixed)
                .unwrap();
                quant_f32_to_i8_g32_moe_qs(&ctx, p, &tx, &sc.xb, m, hid).unwrap();
            });

            let iters = if m >= 4096 { 3usize } else { 6usize };

            // 1. Gate+Up (+ GeGLU + quant) stage only.
            let run_gu_unfused = || -> f64 {
                let pass = ctx.begin_concurrent().unwrap();
                for _ in 0..iters {
                    gemm_moe_i8(
                        &ctx,
                        &pass,
                        &gu,
                        &sc.xb,
                        &sc.gate_up,
                        &sc.pairs,
                        &sc.tiles,
                        &sc.tile_count,
                        max_tiles,
                        2 * ff,
                        x_shift,
                        m,
                    )
                    .unwrap();
                    pass.memory_barrier().unwrap();
                    moe_geglu_to_i8_g32(
                        &ctx,
                        &pass,
                        &sc.gate_up,
                        &tw,
                        &sc.mid,
                        ff,
                        pairs,
                    )
                    .unwrap();
                    pass.memory_barrier().unwrap();
                }
                let done = pass.commit().unwrap().wait_retain().unwrap();
                let t = done.timing().unwrap();
                (t.gpu_end_secs - t.gpu_start_secs) * 1e3 / iters as f64
            };
            let run_gu_fused = || -> f64 {
                let pass = ctx.begin_concurrent().unwrap();
                for _ in 0..iters {
                    gemm_moe_gu_i8(
                        &ctx,
                        &pass,
                        &gu,
                        &sc.xb,
                        &tw,
                        &sc.mid,
                        &sc.pairs,
                        &sc.tiles,
                        &sc.tile_count,
                        max_tiles,
                        ff,
                        x_shift,
                        m,
                        pairs,
                    )
                    .unwrap();
                    pass.memory_barrier().unwrap();
                }
                let done = pass.commit().unwrap().wait_retain().unwrap();
                let t = done.timing().unwrap();
                (t.gpu_end_secs - t.gpu_start_secs) * 1e3 / iters as f64
            };

            // 2. Full grouped MoE FFN (GroupTiles + quant X + Gate+Up + Down + combine).
            let run_ffn = |fused: bool| -> f64 {
                let combine = ctx
                    .pipeline("gemma4_moe_combine", SOURCE, MslVersion::V3_1)
                    .unwrap();
                let pass = ctx.begin_concurrent().unwrap();
                for _ in 0..iters {
                    let mt = GroupTiles {
                        pairs: &sc.pairs,
                        tiles: &sc.tiles,
                        tile_count: &sc.tile_count,
                    }
                    .dispatch(&ctx, &pass, &ts, None, pairs, ne, 64, Grouping::Fixed)
                    .unwrap();
                    quant_f32_to_i8_g32_moe_qs(&ctx, &pass, &tx, &sc.xb, m, hid)
                        .unwrap();
                    pass.memory_barrier().unwrap();
                    if fused {
                        gemm_moe_gu_i8(
                            &ctx,
                            &pass,
                            &gu,
                            &sc.xb,
                            &tw,
                            &sc.mid,
                            &sc.pairs,
                            &sc.tiles,
                            &sc.tile_count,
                            mt,
                            ff,
                            x_shift,
                            m,
                            pairs,
                        )
                        .unwrap();
                    } else {
                        gemm_moe_i8(
                            &ctx,
                            &pass,
                            &gu,
                            &sc.xb,
                            &sc.gate_up,
                            &sc.pairs,
                            &sc.tiles,
                            &sc.tile_count,
                            mt,
                            2 * ff,
                            x_shift,
                            m,
                        )
                        .unwrap();
                        pass.memory_barrier().unwrap();
                        moe_geglu_to_i8_g32(
                            &ctx,
                            &pass,
                            &sc.gate_up,
                            &tw,
                            &sc.mid,
                            ff,
                            pairs,
                        )
                        .unwrap();
                    }
                    pass.memory_barrier().unwrap();
                    gemm_moe_i8(
                        &ctx,
                        &pass,
                        &dn,
                        &sc.mid,
                        &sc.down,
                        &sc.pairs,
                        &sc.tiles,
                        &sc.tile_count,
                        mt,
                        hid,
                        0,
                        pairs,
                    )
                    .unwrap();
                    pass.memory_barrier().unwrap();
                    pass.dispatch_at(
                        &combine,
                        &[sc.down.binding(), out.binding()],
                        &[&u32_bytes(hid), &u32_bytes(used)],
                        Grid::Threads { grid: (hid, m, 1), threadgroup: (256, 1, 1) },
                    )
                    .unwrap();
                    pass.memory_barrier().unwrap();
                }
                let done = pass.commit().unwrap().wait_retain().unwrap();
                let t = done.timing().unwrap();
                (t.gpu_end_secs - t.gpu_start_secs) * 1e3 / iters as f64
            };

            for _ in 0..3 {
                let _ = run_gu_unfused();
                let _ = run_gu_fused();
            }
            let (mut gu_u, mut gu_f) = (Vec::new(), Vec::new());
            for _ in 0..5 {
                gu_u.push(run_gu_unfused());
                gu_f.push(run_gu_fused());
            }
            let (gu_u_raw, gu_f_raw) = (gu_u.clone(), gu_f.clone());
            gu_u.sort_by(f64::total_cmp);
            gu_f.sort_by(f64::total_cmp);
            let gu_um = gu_u[2];
            let gu_fm = gu_f[2];
            eprintln!(
                "G4_GU_ONLY {label}: unfused={gu_um:.3}ms fused={gu_fm:.3}ms saved={:.3}ms ({:+.2}%) raw_u={gu_u_raw:.3?} raw_f={gu_f_raw:.3?}",
                gu_um - gu_fm,
                (gu_um - gu_fm) / gu_um * 100.0,
            );

            for _ in 0..2 {
                let _ = run_ffn(false);
                let _ = run_ffn(true);
            }
            let (mut ffn_u, mut ffn_f) = (Vec::new(), Vec::new());
            for _ in 0..5 {
                ffn_u.push(run_ffn(false));
                ffn_f.push(run_ffn(true));
            }
            let (ffn_u_raw, ffn_f_raw) = (ffn_u.clone(), ffn_f.clone());
            ffn_u.sort_by(f64::total_cmp);
            ffn_f.sort_by(f64::total_cmp);
            let ffn_um = ffn_u[2];
            let ffn_fm = ffn_f[2];
            eprintln!(
                "G4_FFN_FULL {label}: unfused={ffn_um:.3}ms fused={ffn_fm:.3}ms saved={:.3}ms ({:+.2}%) raw_u={ffn_u_raw:.3?} raw_f={ffn_f_raw:.3?}",
                ffn_um - ffn_fm,
                (ffn_um - ffn_fm) / ffn_um * 100.0,
            );
        }
    }
}
