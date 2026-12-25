use half::bf16;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::cpu_ref;
use crate::gguf::{self, GgmlType};
use crate::kernels::attention::{self, KvCache, KvFormat};
use crate::kernels::qwen_gguf::{self, QWeight};

/// Grid coordinates of block-major patch row `r` (VISION.md "Patchify").
fn grid_coords(r: usize, gw: usize) -> (usize, usize) {
    let blocks_w = gw / 2;
    let iw = r % 2;
    let ih = (r / 2) % 2;
    let bw = (r / 4) % blocks_w;
    let bh = r / (4 * blocks_w);
    (bh * 2 + ih, bw * 2 + iw)
}

/// One axis of the align_corners bilinear resample, as vision_utils computes
/// it in float32: taps and weights for target index `i` on an axis of `n`.
fn axis_taps(i: usize, n: usize, side: usize) -> [(usize, f32); 2] {
    let src = i as f32 * (side - 1) as f32 / (n.max(2) - 1) as f32;
    let f = src.floor();
    let t0 = f as i64;
    let clamp = |t: i64| t.clamp(0, side as i64 - 1) as usize;
    [
        (clamp(t0), (1.0 - (src - f).abs()).max(0.0)),
        (clamp(t0 + 1), (1.0 - (src - f - 1.0).abs()).max(0.0)),
    ]
}

#[test]
fn patch_pos_embed_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(31);
    let (gh, gw, side, h) = (8, 4, 6, 24);
    let n = gh * gw;
    let x: Vec<f32> = (0..n * h).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
    let table: Vec<f32> =
        (0..side * side * h).map(|_| rng.gen_range(-1.0f32..1.0)).collect();

    let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[n, h]).expect("x");
    let tt = Tensor::from_f32_as_bf16(&ctx, &table, &[side * side, h]).expect("table");
    let pass = ctx.begin().expect("pass");
    patch_pos_embed_bf16(&ctx, &pass, &tx, &tt, gh, gw).expect("pos embed");
    pass.commit_wait().expect("commit");

    let (rx, rt) = (cpu_ref::round_bf16(&x), cpu_ref::round_bf16(&table));
    let mut expected = vec![0.0f32; n * h];
    for r in 0..n {
        let (row, col) = grid_coords(r, gw);
        let ht = axis_taps(row, gh, side);
        let wt = axis_taps(col, gw, side);
        for c in 0..h {
            let mut blend = 0.0f32;
            for (hi, hw) in ht {
                for (wi, ww) in wt {
                    blend += hw * ww * rt[(hi * side + wi) * h + c];
                }
            }
            expected[r * h + c] = rx[r * h + c] + blend;
        }
    }
    cpu_ref::assert_close(&tx.to_f32().expect("read"), &expected, 2e-2, 2e-2);
}

/// The 2-D rotary of one head (`d` wide) at grid position `(row, col)`.
fn rope_2d(x: &mut [f32], row: usize, col: usize, theta: f32) {
    let d = x.len();
    let half = d / 2;
    let quarter = half / 2;
    for i in 0..half {
        let fi = i % quarter;
        let inv_freq = 1.0 / theta.powf(2.0 * fi as f32 / half as f32);
        let pos = if i < quarter { row } else { col } as f32;
        let (sin, cos) = (pos * inv_freq).sin_cos();
        let lo = x[i];
        let hi = x[i + half];
        x[i] = lo * cos - hi * sin;
        x[i + half] = hi * cos + lo * sin;
    }
}

#[test]
fn qkv_rope_2d_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(32);
    let (gh, gw, heads, d) = (6, 4, 3, 8);
    let n = gh * gw;
    let h = heads * d;
    let theta = 10000.0f32;
    let qkv: Vec<f32> = (0..n * 3 * h).map(|_| rng.gen_range(-1.0f32..1.0)).collect();

    let t = Tensor::from_f32_as_bf16(&ctx, &qkv, &[n, 3 * h]).expect("qkv");
    let pass = ctx.begin().expect("pass");
    qkv_rope_2d_bf16(&ctx, &pass, &t, heads, gh, gw, theta).expect("rope");
    pass.commit_wait().expect("commit");

    let mut expected = cpu_ref::round_bf16(&qkv);
    for r in 0..n {
        let (row, col) = grid_coords(r, gw);
        for which in 0..2 {
            for head in 0..heads {
                let start = r * 3 * h + which * h + head * d;
                rope_2d(&mut expected[start..start + d], row, col, theta);
            }
        }
    }
    cpu_ref::assert_close(&t.to_f32().expect("read"), &expected, 2e-2, 2e-2);
}

#[test]
fn vision_layernorm_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(33);
    for (n, h) in [(17usize, 72usize), (32, 1152)] {
        let x: Vec<f32> = (0..n * h).map(|_| rng.gen_range(-3.0f32..3.0)).collect();
        let w: Vec<f32> = (0..h).map(|_| rng.gen_range(0.5f32..1.5)).collect();
        let b: Vec<f32> = (0..h).map(|_| rng.gen_range(-0.5f32..0.5)).collect();
        let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[n, h]).unwrap();
        let tw = Tensor::from_f32_as_bf16(&ctx, &w, &[h]).unwrap();
        let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[h]).unwrap();
        let dst = Tensor::zeros(&ctx, &[n, h], DType::BF16).unwrap();
        let pass = ctx.begin().unwrap();
        layernorm_vision_bf16(&ctx, &pass, &tx, &tw, &tb, &dst, 1e-6).unwrap();
        pass.commit_wait().unwrap();

        let (rx, rw, rb) =
            (cpu_ref::round_bf16(&x), cpu_ref::round_bf16(&w), cpu_ref::round_bf16(&b));
        let mut expected = vec![0.0f32; n * h];
        for r in 0..n {
            let row = &rx[r * h..(r + 1) * h];
            let mean = row.iter().sum::<f32>() / h as f32;
            let var =
                row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / h as f32;
            let inv = 1.0 / (var + 1e-6).sqrt();
            for c in 0..h {
                expected[r * h + c] = (row[c] - mean) * inv * rw[c] + rb[c];
            }
        }
        cpu_ref::assert_close(&dst.to_f32().unwrap(), &expected, 2e-2, 2e-2);
    }
}

#[test]
fn vision_dequant_affine_matches_cpu_all_bit_widths() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(34);
    for (bits, gs, out_f, in_f) in [
        (2usize, 16usize, 17usize, 64usize),
        (3, 32, 13, 96),
        (4, 64, 32, 128),
        (5, 32, 19, 96),
        (6, 16, 21, 64),
        (8, 64, 24, 128),
    ] {
        let max_q = (1u32 << bits) - 1;
        let packed_cols = (in_f * bits) / 32;
        let groups = in_f / gs;
        let raw_codes: Vec<u32> =
            (0..out_f * in_f).map(|_| rng.gen_range(0..=max_q)).collect();
        let mut packed = vec![0u32; out_f * packed_cols];
        for r in 0..out_f {
            for c in 0..in_f {
                let q = raw_codes[r * in_f + c];
                let bit_pos = c * bits;
                let w_idx = bit_pos / 32;
                let bit_off = bit_pos % 32;
                packed[r * packed_cols + w_idx] |= q << bit_off;
                if bit_off + bits > 32 {
                    packed[r * packed_cols + w_idx + 1] |= q >> (32 - bit_off);
                }
            }
        }
        let scales: Vec<f32> =
            (0..out_f * groups).map(|_| rng.gen_range(0.01f32..0.5)).collect();
        let biases: Vec<f32> =
            (0..out_f * groups).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let qw = QuantWeights {
            codes: Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&packed),
                &[out_f, packed_cols],
                DType::U32,
            )
            .unwrap(),
            scales: Tensor::from_f32_as_bf16(&ctx, &scales, &[out_f, groups]).unwrap(),
            biases: Tensor::from_f32_as_bf16(&ctx, &biases, &[out_f, groups]).unwrap(),
            group_size: gs,
            bits,
            lora: None,
        };
        let dst = Tensor::zeros(&ctx, &[out_f, in_f], DType::BF16).unwrap();
        let pass = ctx.begin().unwrap();
        dequant_affine_vision_bf16(&ctx, &pass, &qw, &dst).unwrap();
        pass.commit_wait().unwrap();

        let rs = cpu_ref::round_bf16(&scales);
        let rb = cpu_ref::round_bf16(&biases);
        let mut expected = vec![0.0f32; out_f * in_f];
        for r in 0..out_f {
            for c in 0..in_f {
                let g = r * groups + c / gs;
                expected[r * in_f + c] =
                    bf16::from_f32((raw_codes[r * in_f + c] as f32) * rs[g] + rb[g])
                        .to_f32();
            }
        }
        assert_eq!(dst.to_f32().unwrap(), expected, "bits={bits} gs={gs}");
    }
}

fn check_attention_full(n: usize, heads: usize, seed: u64) {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(seed);
    let d = ATTN_D;
    let h = heads * d;
    let scale = 1.0 / (d as f32).sqrt();
    let qkv: Vec<f32> = (0..n * 3 * h).map(|_| rng.gen_range(-1.0f32..1.0)).collect();

    let t = Tensor::from_f32_as_bf16(&ctx, &qkv, &[n, 3 * h]).expect("qkv");
    let out = Tensor::zeros(&ctx, &[n, h], DType::BF16).expect("out");
    let pass = ctx.begin().expect("pass");
    attention_full_bf16(&ctx, &pass, &t, &out, heads, scale).expect("attention");
    pass.commit_wait().expect("commit");

    let r = cpu_ref::round_bf16(&qkv);
    let at = |row: usize, which: usize, head: usize, i: usize| {
        r[row * 3 * h + which * h + head * d + i]
    };
    let mut expected = vec![0.0f32; n * h];
    for head in 0..heads {
        for q in 0..n {
            let mut scores: Vec<f32> = (0..n)
                .map(|k| {
                    (0..d).map(|i| at(q, 0, head, i) * at(k, 1, head, i)).sum::<f32>()
                })
                .map(|s| s * scale)
                .collect();
            let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - max).exp();
                sum += *s;
            }
            for i in 0..d {
                let acc: f32 = (0..n).map(|k| scores[k] * at(k, 2, head, i)).sum();
                expected[q * h + head * d + i] = acc / sum;
            }
        }
    }
    cpu_ref::assert_close(&out.to_f32().expect("read"), &expected, 2e-2, 2e-2);
}

#[test]
fn attention_full_matches_cpu() {
    check_attention_full(20, 2, 40);
    check_attention_full(128, 1, 41);
    check_attention_full(300, 2, 42);
}

#[test]
fn attention_is_bidirectional() {
    let ctx = MetalContext::new().expect("metal context");
    let (n, heads) = (40, 1);
    let h = heads * ATTN_D;
    let mut qkv = vec![0.0f32; n * 3 * h];
    for r in 0..n {
        qkv[r * 3 * h] = 1.0;
        qkv[r * 3 * h + h] = if r == n - 1 { 4.0 } else { 0.0 };
        qkv[r * 3 * h + 2 * h] = if r == n - 1 { 1.0 } else { 0.0 };
    }
    let t = Tensor::from_f32_as_bf16(&ctx, &qkv, &[n, 3 * h]).expect("qkv");
    let out = Tensor::zeros(&ctx, &[n, h], DType::BF16).expect("out");
    let pass = ctx.begin().expect("pass");
    attention_full_bf16(&ctx, &pass, &t, &out, heads, 1.0).expect("attention");
    pass.commit_wait().expect("commit");
    let got = out.to_f32().expect("read");
    let p_last = 4.0f32.exp() / (4.0f32.exp() + (n - 1) as f32);
    assert!(
        (got[0] - p_last).abs() < 1e-2,
        "row 0 saw the last key: {} vs {p_last}",
        got[0]
    );
}

#[cfg(target_os = "linux")]
#[test]
fn attention_scalar_and_row4_match_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    for (n, heads, seed) in
        [(3usize, 1usize, 49u64), (20, 2, 50), (128, 1, 51), (200, 2, 52)]
    {
        let mut rng = StdRng::seed_from_u64(seed);
        let d = ATTN_D;
        let h = heads * d;
        let scale = 1.0 / (d as f32).sqrt();
        let qkv: Vec<f32> =
            (0..n * 3 * h).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let t = Tensor::from_f32_as_bf16(&ctx, &qkv, &[n, 3 * h]).expect("qkv");

        let r = cpu_ref::round_bf16(&qkv);
        let at = |row: usize, which: usize, head: usize, i: usize| {
            r[row * 3 * h + which * h + head * d + i]
        };
        let mut expected = vec![0.0f32; n * h];
        for head in 0..heads {
            for q in 0..n {
                let mut scores: Vec<f32> = (0..n)
                    .map(|k| {
                        (0..d)
                            .map(|i| at(q, 0, head, i) * at(k, 1, head, i))
                            .sum::<f32>()
                    })
                    .map(|s| s * scale)
                    .collect();
                let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for s in scores.iter_mut() {
                    *s = (*s - max).exp();
                    sum += *s;
                }
                for i in 0..d {
                    let acc: f32 = (0..n).map(|k| scores[k] * at(k, 2, head, i)).sum();
                    expected[q * h + head * d + i] = acc / sum;
                }
            }
        }

        for (name, groups) in [
            ("vision_attn_scalar_d72", (n, heads, 1)),
            ("vision_attn_row4_d72", (n.div_ceil(16), heads, 1)),
        ] {
            let out = Tensor::zeros(&ctx, &[n, h], DType::BF16).expect("out");
            let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1).expect(name);
            let pass = ctx.begin().expect("pass");
            pass.dispatch_with(
                &pipeline,
                &[t.binding(), out.binding()],
                &[Param::U32(n as u32), Param::U32(h as u32), Param::F32(scale)],
                Grid::Threadgroups { groups, threadgroup: (ATTN_THREADS, 1, 1) },
            )
            .expect("dispatch");
            pass.commit_wait().expect("commit");
            cpu_ref::assert_close(&out.to_f32().expect("read"), &expected, 2e-2, 2e-2);
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn vision_gemm_fused_epilogues_match_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(61);
    let gelu_tanh = |v: f32| {
        let u = 0.797_884_6_f32 * (v + 0.044715 * v * v * v);
        v / (1.0 + (-2.0 * u).exp())
    };
    let erf = |x: f32| {
        let sign = if x < 0.0 { -1.0 } else { 1.0 };
        let a = x.abs();
        let t = 1.0 / (1.0 + 0.3275911 * a);
        let poly = t
            * (0.254_829_6
                + t * (-0.284_496_72
                    + t * (1.421_413_8 + t * (-1.453_152_1 + t * 1.061_405_4))));
        sign * (1.0 - poly * (-a * a).exp())
    };
    let gelu_erf = |v: f32| 0.5 * v * (1.0 + erf(v * std::f32::consts::FRAC_1_SQRT_2));

    // Include K % 64 == 16 tail (80, 144) and N % 64 == 16 tail (80) plus
    // a 256-row shape so `p32`, `shb8`, `m8`, and `fp16` are all tested.
    for (m, n, k) in [(37usize, 80usize, 80usize), (64, 144, 128), (260, 144, 80)] {
        let sc = 1.0 / (k as f32).sqrt();
        let a: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let b: Vec<f32> = (0..n * k).map(|_| rng.gen_range(-sc..sc)).collect();
        let bias: Vec<f32> = (0..n).map(|_| rng.gen_range(-0.2f32..0.2)).collect();
        let res: Vec<f32> = (0..m * n).map(|_| rng.gen_range(-0.5f32..0.5)).collect();

        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, k]).unwrap();
        let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[n, k]).unwrap();
        let tbias = Tensor::from_f32_as_bf16(&ctx, &bias, &[n]).unwrap();

        let (ra, rb, rbias, rres) = (
            cpu_ref::round_bf16(&a),
            cpu_ref::round_bf16(&b),
            cpu_ref::round_bf16(&bias),
            cpu_ref::round_bf16(&res),
        );
        let mut base = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f32;
                for t in 0..k {
                    acc += ra[r * k + t] * rb[c * k + t];
                }
                base[r * n + c] = acc + rbias[c];
            }
        }

        for epilogue in [
            VisionGemmEpilogue::Bias,
            VisionGemmEpilogue::BiasGeluTanh,
            VisionGemmEpilogue::BiasGeluErf,
            VisionGemmEpilogue::BiasResidualAdd,
        ] {
            let tc = if epilogue == VisionGemmEpilogue::BiasResidualAdd {
                Tensor::from_f32_as_bf16(&ctx, &res, &[m, n]).unwrap()
            } else {
                Tensor::zeros(&ctx, &[m, n], DType::BF16).unwrap()
            };
            let pass = ctx.begin().unwrap();
            gemm_vision_bf16_fused(&ctx, &pass, &ta, &tb, &tbias, &tc, epilogue)
                .unwrap();
            pass.commit_wait().unwrap();

            let expected: Vec<f32> = base
                .iter()
                .enumerate()
                .map(|(idx, &v)| {
                    let vr = bf16::from_f32(v).to_f32();
                    match epilogue {
                        VisionGemmEpilogue::Bias => v,
                        VisionGemmEpilogue::BiasGeluTanh => gelu_tanh(vr),
                        VisionGemmEpilogue::BiasGeluErf => gelu_erf(vr),
                        VisionGemmEpilogue::BiasResidualAdd => rres[idx] + vr,
                    }
                })
                .collect();
            cpu_ref::assert_close(&tc.to_f32().unwrap(), &expected, 3e-2, 3e-2);
            if ctx.matrix_units() && m >= 256 {
                let tc2 = if epilogue == VisionGemmEpilogue::BiasResidualAdd {
                    Tensor::from_f32_as_bf16(&ctx, &res, &[m, n]).unwrap()
                } else {
                    Tensor::zeros(&ctx, &[m, n], DType::BF16).unwrap()
                };
                let pipe = ctx
                    .pipeline("vision_gemm_nax_shb8", SOURCE, MslVersion::V4_0)
                    .unwrap();
                let pass = ctx.begin().unwrap();
                pass.dispatch_with(
                    &pipe,
                    &[ta.binding(), tb.binding(), tc2.binding(), tbias.binding()],
                    &[
                        Param::U32(k as u32),
                        Param::U32(n as u32),
                        Param::U32(m as u32),
                        Param::U32(epilogue as u32),
                    ],
                    Grid::Threadgroups {
                        groups: (n.div_ceil(64), m.div_ceil(256), 1),
                        threadgroup: (256, 1, 1),
                    },
                )
                .unwrap();
                pass.commit_wait().unwrap();
                cpu_ref::assert_close(&tc2.to_f32().unwrap(), &expected, 3e-2, 3e-2);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_sdpa_masked(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    m: usize,
    nq: usize,
    kvh: usize,
    max_seq: usize,
    d: usize,
    base_pos: usize,
    scale: f32,
    window: Option<usize>,
    cap: Option<f32>,
) -> Vec<f32> {
    let group = nq / kvh;
    let mut out = vec![0.0f32; m * nq * d];
    for row in 0..m {
        let q_pos = base_pos + row;
        let start = match window {
            Some(w) if w > 0 && q_pos + 1 > w => q_pos + 1 - w,
            _ => 0,
        };
        for hq in 0..nq {
            let hk = hq / group;
            let q_off = (row * nq + hq) * d;
            let mut scores = Vec::with_capacity(q_pos + 1 - start);
            for pos in start..=q_pos {
                let kv_off = (hk * max_seq + pos) * d;
                let mut dp = 0.0f32;
                for j in 0..d {
                    dp += q[q_off + j] * k_cache[kv_off + j];
                }
                let mut s = dp * scale;
                if let Some(c) = cap
                    && c > 0.0
                {
                    s = c * (s / c).clamp(-20.0, 20.0).tanh();
                }
                scores.push(s);
            }
            let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in &mut scores {
                *s = (*s - mx).exp();
                sum += *s;
            }
            for j in 0..d {
                let mut acc = 0.0f32;
                for (idx, pos) in (start..=q_pos).enumerate() {
                    let kv_off = (hk * max_seq + pos) * d;
                    acc += scores[idx] * v_cache[kv_off + j];
                }
                out[q_off + j] = acc / sum;
            }
        }
    }
    out
}

#[cfg(target_os = "linux")]
#[test]
fn sdpa_swa_non_nax_bf16_and_q4_match_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(71);

    // Covers both decode split (`m <= 4`, `active_keys >= 64`), row-own prefill
    // (`m > 4`, odd `m` boundary), window < pos+m, window == pos+m, softcap,
    // and D in {64, 128, 256}.
    for &(m, nq, kvh, d, base_pos, window, cap) in &[
        (1usize, 4usize, 2usize, 128usize, 200usize, Some(128usize), None),
        (3, 4, 2, 256, 300, Some(128), Some(30.0f32)),
        (9, 4, 2, 128, 120, Some(64), None),
        (17, 4, 2, 256, 150, Some(96), Some(50.0)),
        (5, 2, 1, 64, 40, Some(32), None),
    ] {
        let max_seq = base_pos + m + 8;
        let total = base_pos + m;
        let scale = 1.0 / (d as f32).sqrt();
        let q: Vec<f32> =
            (0..m * nq * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let k_rows: Vec<f32> =
            (0..total * kvh * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let v_rows: Vec<f32> =
            (0..total * kvh * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();

        let tq = Tensor::from_f32_as_bf16(&ctx, &q, &[m, nq, d]).unwrap();
        let tk_rows =
            Tensor::from_f32_as_bf16(&ctx, &k_rows, &[total, kvh, d]).unwrap();
        let tv_rows =
            Tensor::from_f32_as_bf16(&ctx, &v_rows, &[total, kvh, d]).unwrap();

        // BF16 KV cache test.
        let kc_bf = KvCache::zeros(&ctx, KvFormat::Bf16, kvh, max_seq, d).unwrap();
        let vc_bf = KvCache::zeros(&ctx, KvFormat::Bf16, kvh, max_seq, d).unwrap();
        let out_bf = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
        let pass = ctx.begin().unwrap();
        attention::scatter_kv(&ctx, &pass, &kc_bf, &tk_rows, 0usize).unwrap();
        attention::scatter_kv(&ctx, &pass, &vc_bf, &tv_rows, 0usize).unwrap();
        sdpa_swa_non_nax_bf16(
            &ctx, &pass, &tq, &kc_bf, &vc_bf, &out_bf, base_pos, scale, window, cap,
        )
        .unwrap();
        pass.commit_wait().unwrap();

        let expected_bf = cpu_sdpa_masked(
            &tq.to_f32().unwrap(),
            &kc_bf.values.to_f32().unwrap(),
            &vc_bf.values.to_f32().unwrap(),
            m,
            nq,
            kvh,
            max_seq,
            d,
            base_pos,
            scale,
            window,
            cap,
        );
        cpu_ref::assert_close(&out_bf.to_f32().unwrap(), &expected_bf, 2e-2, 2e-2);

        // Q4 KV cache test (compare against exact GPU-dequantized Q4 K/V via
        // `attention::sdpa_masked_q4` as well as CPU reference).
        let kc_q4 = KvCache::zeros(&ctx, KvFormat::Q4, kvh, max_seq, d).unwrap();
        let vc_q4 = KvCache::zeros(&ctx, KvFormat::Q4, kvh, max_seq, d).unwrap();
        let out_q4 = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
        let ref_q4 = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
        let pass = ctx.begin().unwrap();
        attention::scatter_kv(&ctx, &pass, &kc_q4, &tk_rows, 0usize).unwrap();
        attention::scatter_kv(&ctx, &pass, &vc_q4, &tv_rows, 0usize).unwrap();
        sdpa_swa_non_nax_q4(
            &ctx, &pass, &tq, &kc_q4, &vc_q4, &out_q4, base_pos, scale, window, cap,
        )
        .unwrap();
        attention::sdpa_masked_q4(
            &ctx, &pass, &tq, &kc_q4, &vc_q4, &ref_q4, base_pos, scale, window, cap,
        )
        .unwrap();
        pass.commit_wait().unwrap();
        cpu_ref::assert_close(
            &out_q4.to_f32().unwrap(),
            &ref_q4.to_f32().unwrap(),
            2e-2,
            2e-2,
        );
    }
}

/// Builds a synthetic Q6_K matrix `[rows, cols]` (cols % 256 == 0) with valid
/// random nibbles/high-bits/scales/f16-d and returns `(QWeight, cpu_f32)`.
fn synth_q6_k(
    ctx: &MetalContext,
    rows: usize,
    cols: usize,
    seed: u64,
) -> (QWeight, Vec<f32>) {
    assert!(cols.is_multiple_of(256));
    let mut rng = StdRng::seed_from_u64(seed);
    let nb = cols / 256;
    let row_bytes = nb * 210;
    let mut raw = vec![0u8; rows * row_bytes];
    for r in 0..rows {
        for b in 0..nb {
            let blk = &mut raw[r * row_bytes + b * 210..r * row_bytes + (b + 1) * 210];
            for byte in &mut blk[..192] {
                *byte = rng.r#gen();
            }
            for sc in &mut blk[192..208] {
                *sc = rng.gen_range(-8i8..=8i8) as u8;
            }
            let d = half::f16::from_f32(rng.gen_range(0.005f32..0.05)).to_le_bytes();
            blk[208] = d[0];
            blk[209] = d[1];
        }
    }
    let mut cpu = vec![0.0f32; rows * cols];
    for r in 0..rows {
        gguf::dequantize(
            GgmlType::Q6K,
            &raw[r * row_bytes..(r + 1) * row_bytes],
            &mut cpu[r * cols..(r + 1) * cols],
        )
        .unwrap();
    }
    let t = Tensor::from_bytes(ctx, &raw, &[rows * row_bytes], DType::I8).unwrap();
    let qw = QWeight::new(t, GgmlType::Q6K, cols, rows).unwrap();
    (qw, cpu)
}

#[cfg(target_os = "linux")]
#[test]
fn q6_k_g16_gemv_and_sgemm_match_cpu_and_preserve_m1_invariance() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(81);
    // Test both even nb (512 = 2 blocks) and odd nb (768 = 3 blocks) with
    // non-multiple-of-32 rows (75) to cover all edge guards.
    for (n, k) in [(75usize, 768usize), (128, 512)] {
        let (qw, w_cpu) = synth_q6_k(&ctx, n, k, 82 + k as u64);
        let x: Vec<f32> = (0..8 * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[8, k]).unwrap();
        let rx = cpu_ref::round_bf16(&x);

        let mut expected = vec![0.0f32; 8 * n];
        for r in 0..8 {
            for c in 0..n {
                let mut acc = 0.0f32;
                for t in 0..k {
                    acc += rx[r * k + t] * w_cpu[c * k + t];
                }
                expected[r * n + c] = acc;
            }
        }

        // Check m = 1..=8 via `qwen_gguf::gemv`, asserting exact row-0 bitwise
        // invariance across m = 1..=8.
        let mut row0_bits_m1 = Vec::new();
        for m in 1..=8 {
            let x_m = tx.view(0, &[m, k]).unwrap();
            let y_m = Tensor::zeros(&ctx, &[m, n], DType::F32).unwrap();
            let pass = ctx.begin().unwrap();
            qwen_gguf::gemv(&ctx, &pass, &qw, &x_m, &y_m, m).unwrap();
            pass.commit_wait().unwrap();
            let got = y_m.to_f32().unwrap();
            cpu_ref::assert_close(&got, &expected[..m * n], 2e-2, 2e-2);
            let row0_bits: Vec<u32> = got[..n].iter().map(|v| v.to_bits()).collect();
            if m == 1 {
                row0_bits_m1 = row0_bits;
            } else {
                assert_eq!(row0_bits, row0_bits_m1, "Q6_K m={m} row0 drifted from m=1");
            }
        }

        // Check `qg_sgemm_q6_k` directly (FP16 FMA prompt path).
        let y_sg = Tensor::zeros(&ctx, &[8, n], DType::BF16).unwrap();
        let pass = ctx.begin().unwrap();
        let pipe = ctx.pipeline("qg_sgemm_q6_k", SOURCE, MslVersion::V3_1).unwrap();
        pass.dispatch_at(
            &pipe,
            &[tx.binding(), qw.t.binding(), y_sg.binding()],
            &[
                &u32_bytes(8),
                &u32_bytes(n),
                &u32_bytes(k),
                &u32_bytes(qw.row_bytes),
                &u32_bytes(k),
                &u32_bytes(n),
                &u32_bytes(0),
                &u32_bytes(1),
            ],
            Grid::Threadgroups {
                groups: (n.div_ceil(128), 1, 1),
                threadgroup: (256, 1, 1),
            },
        )
        .unwrap();
        pass.commit_wait().unwrap();
        // FP16 accumulation over K=768 random uniform Q6_K values has ~0.04
        // cancellation error plus BF16 output rounding.
        cpu_ref::assert_close(&y_sg.to_f32().unwrap(), &expected, 6e-2, 5e-2);
    }
}

/// Verifies `qg_sgemm_bf16` replays to exact FP32 on both:
/// 1. Cross-column masking (`oob_flags == 2u`, no large operand): col 0 has a
///    subnormal BF16 dot (`0x1.4p-23`) in the same 4-column thread vector as
///    cols 1..3 (`1.0`).
/// 2. Large-multiplier bypass (`oob_flags == 6u`, all active outputs `> 0.02`
///    so `any_tiny == false`): a BF16 subnormal (`0x1.7ep-24`, losing 6
///    mantissa bits in FP16) multiplied by `32768.0` in either `W` or `X`.
#[cfg(target_os = "linux")]
#[test]
fn qg_sgemm_subnormal_cross_column_and_large_multiplier_match_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let pipe = ctx.pipeline("qg_sgemm_bf16", SOURCE, MslVersion::V3_1).unwrap();
    let run_case = |label: &str, m: usize, n: usize, k: usize, x: &[f32], w: &[f32]| {
        let tx = Tensor::from_f32_as_bf16(&ctx, x, &[m, k]).unwrap();
        let tw = Tensor::from_f32_as_bf16(&ctx, w, &[n, k]).unwrap();
        let ty = Tensor::zeros(&ctx, &[m, n], DType::F32).unwrap();
        let pass = ctx.begin().unwrap();
        pass.dispatch_at(
            &pipe,
            &[tx.binding(), tw.binding(), ty.binding()],
            &[
                &u32_bytes(m),
                &u32_bytes(n),
                &u32_bytes(k),
                &u32_bytes(2 * k),
                &u32_bytes(k),
                &u32_bytes(n),
                &u32_bytes(0),
                &u32_bytes(0),
            ],
            Grid::Threadgroups {
                groups: (n.div_ceil(128), m.div_ceil(64), 1),
                threadgroup: (256, 1, 1),
            },
        )
        .unwrap();
        pass.commit_wait().unwrap();
        let got = ty.to_f32().unwrap();
        for r in 0..m {
            for c in 0..n {
                let mut want = 0.0f32;
                for t in 0..k {
                    want += x[r * k + t] * w[c * k + t];
                }
                let g = got[r * n + c];
                let tol = 1e-6 * want.abs();
                assert!(
                    (g - want).abs() <= tol,
                    "{label} (r={r}, c={c}): got={g:e} want={want:e} (diff={:e} > tol={tol:e})",
                    (g - want).abs()
                );
            }
        }
    };

    let (m, n, k) = (1usize, 4usize, 64usize);
    let sub_col0 = half::bf16::from_bits(0x3420).to_f32(); // 0x1.4p-23
    let sub_huge = half::bf16::from_bits(0x33bf).to_f32(); // 0x1.7ep-24

    // Case 1: cross-column masking (all operands <= 1.0, so bit 4u is 0;
    // cols 1..3 are 1.0, only col 0 is subnormal -> exercises `any_tiny`).
    let mut x1 = vec![0.0f32; m * k];
    let mut w1 = vec![0.0f32; n * k];
    x1[0] = sub_col0;
    x1[1] = 1.0;
    w1[0] = 1.0;
    for c in 1..4 {
        w1[c * k + 1] = 1.0;
    }
    run_case("cross_column_masking", m, n, k, &x1, &w1);

    // Case 2: large-multiplier bypass (every active output is >= 0.023 > 0.01,
    // so `any_tiny == false`; only bit 4u triggers FP32 replay!).
    let mut x2 = vec![0.0f32; m * k];
    let mut w2 = vec![0.0f32; n * k];
    for t in 0..8 {
        x2[t] = sub_huge;
        w2[t] = 32768.0; // col 0: X subnormal * W large
        x2[8 + t] = 32768.0;
        w2[k + 8 + t] = sub_huge; // col 1: X large * W subnormal
    }
    x2[16] = 1.0;
    w2[2 * k + 16] = 1.0;
    w2[3 * k + 16] = 1.0;
    run_case("large_multiplier_bypass", m, n, k, &x2, &w2);
}

/// Every Vulkan kernel dispatched by the non-matrix-unit vision tower and
/// non-NAX SWA/GEMV/SGEMM paths must avoid BFloat16/CooperativeMatrix SPIR-V
/// capabilities.
#[cfg(target_os = "linux")]
#[test]
fn non_matrix_unit_vision_spirv_has_no_matrix_capabilities() {
    for name in [
        "vision_patch_pos_bf16",
        "vision_qkv_rope_bf16",
        "vision_layernorm_bf16",
        "vision_dequant_affine_bf16",
        "vision_attn_scalar_d72",
        "vision_attn_row4_d72",
        "vision_gemm_fp16",
        "sdpa_swa_row_own_bf16",
        "sdpa_swa_decode_bf16",
        "sdpa_swa_row_own_q4",
        "sdpa_swa_decode_q4",
        "qg_g16_gemv_q6_k_m1",
        "qg_gemv_q6_k_m1",
        "qg_sgemm_bf16",
        "qg_sgemm_q6_k",
        "layernorm_bf16",
        "gelu_bf16",
        "add_bf16",
        "gemm_bf16_nt_bias_scalar",
    ] {
        let bytes = crate::metal::kernel_spirv(name).unwrap_or_else(|| {
            panic!("kernel {name} missing from Vulkan SPIR-V table")
        });
        assert!(
            !crate::metal::spirv_needs_matrix_units(bytes).unwrap(),
            "kernel {name} declares a matrix-unit/bfloat16 SPIR-V capability"
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn d5_timing_non_nax_swa_16k() {
    let ctx = MetalContext::new().expect("metal");
    let mut rng = StdRng::seed_from_u64(501);
    let max_seq = 16512usize;
    let base_pos = 16384usize;
    let (nq, kvh, d) = (16usize, 4usize, 128usize);
    let scale = 1.0 / (d as f32).sqrt();

    let k_rows: Vec<f32> =
        (0..max_seq * kvh * d).map(|i| ((i % 97) as f32 - 48.0) * 0.01).collect();
    let v_rows: Vec<f32> =
        (0..max_seq * kvh * d).map(|i| ((i % 89) as f32 - 44.0) * 0.01).collect();
    let tk_rows = Tensor::from_f32_as_bf16(&ctx, &k_rows, &[max_seq, kvh, d]).unwrap();
    let tv_rows = Tensor::from_f32_as_bf16(&ctx, &v_rows, &[max_seq, kvh, d]).unwrap();

    for kv_fmt in [KvFormat::Bf16, KvFormat::Q4] {
        let kc = KvCache::zeros(&ctx, kv_fmt, kvh, max_seq, d).unwrap();
        let vc = KvCache::zeros(&ctx, kv_fmt, kvh, max_seq, d).unwrap();
        let pass = ctx.begin().unwrap();
        attention::scatter_kv(&ctx, &pass, &kc, &tk_rows, 0usize).unwrap();
        attention::scatter_kv(&ctx, &pass, &vc, &tv_rows, 0usize).unwrap();
        pass.commit_wait().unwrap();

        for (label, m, window) in [
            ("decode m=1 w=1024", 1usize, 1024usize),
            ("decode m=1 w=4096", 1, 4096),
            ("prefill m=64 w=1024", 64, 1024),
        ] {
            let q: Vec<f32> =
                (0..m * nq * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let tq = Tensor::from_f32_as_bf16(&ctx, &q, &[m, nq, d]).unwrap();
            let out = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();

            let run_old = || -> f64 {
                let p = ctx.begin().unwrap();
                for _ in 0..5 {
                    if kv_fmt == KvFormat::Q4 {
                        attention::sdpa_masked_q4(
                            &ctx,
                            &p,
                            &tq,
                            &kc,
                            &vc,
                            &out,
                            base_pos,
                            scale,
                            Some(window),
                            None,
                        )
                        .unwrap();
                    } else {
                        attention::sdpa_masked_bf16(
                            &ctx,
                            &p,
                            &tq,
                            &kc,
                            &vc,
                            &out,
                            base_pos,
                            scale,
                            Some(window),
                            None,
                        )
                        .unwrap();
                    }
                }
                let t = p.commit().unwrap().wait_retain().unwrap().timing().unwrap();
                (t.gpu_end_secs - t.gpu_start_secs) * 1e3 / 5.0
            };
            let run_new = || -> f64 {
                let p = ctx.begin().unwrap();
                for _ in 0..5 {
                    if kv_fmt == KvFormat::Q4 {
                        sdpa_swa_non_nax_q4(
                            &ctx,
                            &p,
                            &tq,
                            &kc,
                            &vc,
                            &out,
                            base_pos,
                            scale,
                            Some(window),
                            None,
                        )
                        .unwrap();
                    } else {
                        sdpa_swa_non_nax_bf16(
                            &ctx,
                            &p,
                            &tq,
                            &kc,
                            &vc,
                            &out,
                            base_pos,
                            scale,
                            Some(window),
                            None,
                        )
                        .unwrap();
                    }
                }
                let t = p.commit().unwrap().wait_retain().unwrap().timing().unwrap();
                (t.gpu_end_secs - t.gpu_start_secs) * 1e3 / 5.0
            };

            let _ = run_old();
            let _ = run_new();
            let mut old_v = Vec::new();
            let mut new_v = Vec::new();
            for r in 0..4 {
                if r % 2 == 0 {
                    old_v.push(run_old());
                    new_v.push(run_new());
                } else {
                    new_v.push(run_new());
                    old_v.push(run_old());
                }
            }
            old_v.sort_by(f64::total_cmp);
            new_v.sort_by(f64::total_cmp);
            let om = 0.5 * (old_v[1] + old_v[2]);
            let nm = 0.5 * (new_v[1] + new_v[2]);
            let speedup = om / nm;
            println!(
                "D5 SWA 16K {:?} {label} [{}]: masked={om:.3} ms vs row_own={nm:.3} ms ({speedup:.2}x)",
                kv_fmt,
                ctx.device_name()
            );
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn d5_timing_q6k_and_fp16_prompt() {
    let ctx = MetalContext::new().expect("metal");
    let mut rng = StdRng::seed_from_u64(601);

    // 1. Q6_K decode GEMV (N=4096, K=2048, m=1 and m=4).
    let (n, k) = (4096usize, 2048usize);
    let (qw, _) = synth_q6_k(&ctx, n, k, 602);
    let x: Vec<f32> = (0..4 * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[4, k]).unwrap();
    let ty = Tensor::zeros(&ctx, &[4, n], DType::BF16).unwrap();

    for m in [1usize, 4usize] {
        let xm = tx.view(0, &[m, k]).unwrap();
        let ym = ty.view(0, &[m, n]).unwrap();
        let run_q6 = || -> f64 {
            let p = ctx.begin().unwrap();
            for _ in 0..20 {
                qwen_gguf::gemv(&ctx, &p, &qw, &xm, &ym, m).unwrap();
            }
            let t = p.commit().unwrap().wait_retain().unwrap().timing().unwrap();
            (t.gpu_end_secs - t.gpu_start_secs) * 1e3 / 20.0
        };
        let _ = run_q6();
        let mut vals: Vec<f64> = (0..5).map(|_| run_q6()).collect();
        vals.sort_by(f64::total_cmp);
        let med = vals[2];
        let gbps = (n * (k / 256) * 210) as f64 / (med * 1e6);
        println!(
            "D5 Q6_K GEMV {n}x{k} m={m} [{}]: {med:.3} ms ({gbps:.1} GB/s)",
            ctx.device_name()
        );
    }

    // 2. BF16 prefill M=256, N=2048, K=2048: FP32 scalar (`gemm_bf16_nt_scalar`)
    //    vs FP16-operand `qg_sgemm_bf16` (the M1/M2 prompt operand route).
    let (pm, pn, pk) = (256usize, 2048usize, 2048usize);
    let a: Vec<f32> = (0..pm * pk).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let b: Vec<f32> = (0..pn * pk).map(|_| rng.gen_range(-0.1f32..0.1)).collect();
    let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[pm, pk]).unwrap();
    let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[pn, pk]).unwrap();
    let tc = Tensor::zeros(&ctx, &[pm, pn], DType::BF16).unwrap();
    let scalar_pipe =
        ctx.pipeline("gemm_bf16_nt_scalar", SOURCE, MslVersion::V3_1).unwrap();
    let fp16_pipe = ctx.pipeline("qg_sgemm_bf16", SOURCE, MslVersion::V3_1).unwrap();

    let run_scalar = || -> f64 {
        let p = ctx.begin().unwrap();
        for _ in 0..5 {
            p.dispatch_at(
                &scalar_pipe,
                &[ta.binding(), tb.binding(), tc.binding()],
                &[&u32_bytes(pk), &u32_bytes(pn), &u32_bytes(pm)],
                Grid::Threadgroups {
                    groups: (pn.div_ceil(64), pm.div_ceil(64), 1),
                    threadgroup: (256, 1, 1),
                },
            )
            .unwrap();
        }
        let t = p.commit().unwrap().wait_retain().unwrap().timing().unwrap();
        (t.gpu_end_secs - t.gpu_start_secs) * 1e3 / 5.0
    };
    let run_fp16 = || -> f64 {
        let p = ctx.begin().unwrap();
        for _ in 0..5 {
            p.dispatch_at(
                &fp16_pipe,
                &[ta.binding(), tb.binding(), tc.binding()],
                &[
                    &u32_bytes(pm),
                    &u32_bytes(pn),
                    &u32_bytes(pk),
                    &u32_bytes(pk * 2),
                    &u32_bytes(pk),
                    &u32_bytes(pn),
                    &u32_bytes(0),
                    &u32_bytes(1),
                ],
                Grid::Threadgroups {
                    groups: (pn.div_ceil(128), pm.div_ceil(64), 1),
                    threadgroup: (256, 1, 1),
                },
            )
            .unwrap();
        }
        let t = p.commit().unwrap().wait_retain().unwrap().timing().unwrap();
        (t.gpu_end_secs - t.gpu_start_secs) * 1e3 / 5.0
    };
    let _ = run_scalar();
    let _ = run_fp16();
    let mut sv = Vec::new();
    let mut fv = Vec::new();
    for r in 0..4 {
        if r % 2 == 0 {
            sv.push(run_scalar());
            fv.push(run_fp16());
        } else {
            fv.push(run_fp16());
            sv.push(run_scalar());
        }
    }
    sv.sort_by(f64::total_cmp);
    fv.sort_by(f64::total_cmp);
    let sm = 0.5 * (sv[1] + sv[2]);
    let fm = 0.5 * (fv[1] + fv[2]);
    println!(
        "D5 FP16 PROMPT {pm}x{pn}x{pk} [{}]: scalar_f32={sm:.3} ms vs fp16_sgemm={fm:.3} ms ({:.2}x)",
        ctx.device_name(),
        sm / fm
    );
}
