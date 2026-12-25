//! Vision tower forward verification: synthetic BF16 and MLX affine-quantized
//! end-to-end CPU-reference tests (run on every GPU with no checkpoint),
//! interleaved ABAB full-tower timing probes, and the four-layer golden test.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::cpu_ref;
use crate::metal::MetalContext;
use crate::npy;
use crate::qwen4exp::vision_weights::{VisionBlockWeights, VisionLinearWeight};
use crate::weights::QuantWeights;

/// The metrics `compare_vision.py` judges, over one sample.
struct Metrics {
    max_abs: f64,
    max_rel: f64,
    cosine: f64,
    rel_l2: f64,
    fraction_within: f64,
}

fn metrics(candidate: &[f32], golden: &[f64], atol: f64, rtol: f64) -> Metrics {
    assert_eq!(candidate.len(), golden.len());
    let (mut max_abs, mut max_rel, mut within) = (0.0f64, 0.0f64, 0usize);
    let (mut dot, mut cn, mut gn, mut dn) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&c, &g) in candidate.iter().zip(golden) {
        let c = c as f64;
        let diff = (c - g).abs();
        max_abs = max_abs.max(diff);
        max_rel = max_rel.max(diff / g.abs().max(1e-12));
        within += usize::from(diff <= atol + rtol * g.abs());
        dot += c * g;
        cn += c * c;
        gn += g * g;
        dn += diff * diff;
    }
    Metrics {
        max_abs,
        max_rel,
        cosine: dot / (cn.sqrt() * gn.sqrt()),
        rel_l2: dn.sqrt() / gn.sqrt(),
        fraction_within: within as f64 / golden.len() as f64,
    }
}

fn sample(record: &serde_json::Value) -> (Vec<usize>, Vec<f64>) {
    let s = &record["sample"];
    let indices = s["indices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let values =
        s["values"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    (indices, values)
}

fn cpu_layernorm(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    n: usize,
    h: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; n * h];
    for r in 0..n {
        let row = &x[r * h..(r + 1) * h];
        let mean = row.iter().sum::<f32>() / h as f32;
        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / h as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for c in 0..h {
            out[r * h + c] = (row[c] - mean) * inv * w[c] + b[c];
        }
    }
    out
}

fn cpu_linear_bias(
    a: &[f32],
    w: &[f32],
    b: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f32;
            for t in 0..k {
                acc += a[r * k + t] * w[c * k + t];
            }
            out[r * n + c] = acc + b[c];
        }
    }
    out
}

fn cpu_grid_coords(r: usize, gw: usize) -> (usize, usize) {
    let blocks_w = gw / 2;
    let iw = r % 2;
    let ih = (r / 2) % 2;
    let bw = (r / 4) % blocks_w;
    let bh = r / (4 * blocks_w);
    (bh * 2 + ih, bw * 2 + iw)
}

fn cpu_axis_taps(i: usize, n: usize, side: usize) -> [(usize, f32); 2] {
    let src = i as f32 * (side - 1) as f32 / (n.max(2) - 1) as f32;
    let f = src.floor();
    let t0 = f as i64;
    let clamp = |t: i64| t.clamp(0, side as i64 - 1) as usize;
    [
        (clamp(t0), (1.0 - (src - f).abs()).max(0.0)),
        (clamp(t0 + 1), (1.0 - (src - f - 1.0).abs()).max(0.0)),
    ]
}

fn cpu_gelu_tanh(v: f32) -> f32 {
    let u = 0.797_884_6_f32 * (v + 0.044715 * v * v * v);
    v / (1.0 + (-2.0 * u).exp())
}

fn cpu_erf(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let a = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = t
        * (0.254_829_6
            + t * (-0.284_496_72
                + t * (1.421_413_8 + t * (-1.453_152_1 + t * 1.061_405_4))));
    sign * (1.0 - poly * (-a * a).exp())
}

fn cpu_gelu_erf(v: f32) -> f32 {
    0.5 * v * (1.0 + cpu_erf(v * std::f32::consts::FRAC_1_SQRT_2))
}

fn quantize_to_affine_weight(
    ctx: &MetalContext,
    w_f32: &[f32],
    out_f: usize,
    in_f: usize,
    bits: usize,
    group_size: usize,
) -> VisionLinearWeight {
    let groups = in_f / group_size;
    let packed_cols = (in_f * bits) / 32;
    let max_q = ((1u32 << bits) - 1) as f32;
    let mut codes = vec![0u32; out_f * packed_cols];
    let mut scales = vec![0.0f32; out_f * groups];
    let mut biases = vec![0.0f32; out_f * groups];
    for r in 0..out_f {
        for g in 0..groups {
            let slice =
                &w_f32[r * in_f + g * group_size..r * in_f + (g + 1) * group_size];
            let lo = slice.iter().cloned().fold(f32::INFINITY, f32::min);
            let hi = slice.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let bi = bf16::from_f32(lo).to_f32();
            let sc = bf16::from_f32(((hi - bi).max(0.0)) / max_q).to_f32();
            scales[r * groups + g] = sc;
            biases[r * groups + g] = bi;
            let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
            for (j, &val) in slice.iter().enumerate() {
                let col = g * group_size + j;
                let q = (((val - bi) * inv).round().clamp(0.0, max_q)) as u32;
                let bit_pos = col * bits;
                let w_idx = bit_pos / 32;
                let bit_off = bit_pos % 32;
                codes[r * packed_cols + w_idx] |= q << bit_off;
                if bit_off + bits > 32 {
                    codes[r * packed_cols + w_idx + 1] |= q >> (32 - bit_off);
                }
            }
        }
    }
    VisionLinearWeight::Affine(QuantWeights {
        codes: Tensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&codes),
            &[out_f, packed_cols],
            DType::U32,
        )
        .unwrap(),
        scales: Tensor::from_f32_as_bf16(ctx, &scales, &[out_f, groups]).unwrap(),
        biases: Tensor::from_f32_as_bf16(ctx, &biases, &[out_f, groups]).unwrap(),
        group_size,
        bits,
        lora: None,
    })
}

fn rand_vec(rng: &mut StdRng, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..n).map(|_| rng.gen_range(lo..hi)).collect()
}

fn build_synthetic_tower(
    ctx: &MetalContext,
    v: &VisionConfig,
    quant_bits: Option<(usize, usize)>,
    seed: u64,
) -> VisionTower {
    let mut rng = StdRng::seed_from_u64(seed);
    let h = v.hidden_size;
    let i_dim = v.intermediate_size;
    let m = v.merge_dim();
    let make_lin = |out_f: usize, in_f: usize, r: &mut StdRng| -> VisionLinearWeight {
        let scale = 1.0 / (in_f as f32).sqrt();
        let data: Vec<f32> =
            (0..out_f * in_f).map(|_| r.gen_range(-scale..scale)).collect();
        match quant_bits {
            None => VisionLinearWeight::Bf16(
                Tensor::from_f32_as_bf16(ctx, &data, &[out_f, in_f]).unwrap(),
            ),
            Some((bits, gs)) => {
                quantize_to_affine_weight(ctx, &data, out_f, in_f, bits, gs)
            }
        }
    };

    let patch_scale = 1.0 / (v.patch_dim() as f32).sqrt();
    let patch_proj_w = Tensor::from_f32_as_bf16(
        ctx,
        &rand_vec(&mut rng, h * v.patch_dim(), -patch_scale, patch_scale),
        &[h, v.patch_dim()],
    )
    .unwrap();
    let patch_proj_b =
        Tensor::from_f32_as_bf16(ctx, &rand_vec(&mut rng, h, -0.05, 0.05), &[h])
            .unwrap();
    let pos_embed = Tensor::from_f32_as_bf16(
        ctx,
        &rand_vec(&mut rng, v.num_position_embeddings * h, -0.05, 0.05),
        &[v.num_position_embeddings, h],
    )
    .unwrap();

    let mut blocks = Vec::with_capacity(v.depth);
    for _ in 0..v.depth {
        blocks.push(VisionBlockWeights {
            norm1_w: Tensor::from_f32_as_bf16(
                ctx,
                &rand_vec(&mut rng, h, 0.8, 1.2),
                &[h],
            )
            .unwrap(),
            norm1_b: Tensor::from_f32_as_bf16(
                ctx,
                &rand_vec(&mut rng, h, -0.05, 0.05),
                &[h],
            )
            .unwrap(),
            qkv_w: make_lin(3 * h, h, &mut rng),
            qkv_b: Tensor::from_f32_as_bf16(
                ctx,
                &rand_vec(&mut rng, 3 * h, -0.05, 0.05),
                &[3 * h],
            )
            .unwrap(),
            proj_w: make_lin(h, h, &mut rng),
            proj_b: Tensor::from_f32_as_bf16(
                ctx,
                &rand_vec(&mut rng, h, -0.05, 0.05),
                &[h],
            )
            .unwrap(),
            norm2_w: Tensor::from_f32_as_bf16(
                ctx,
                &rand_vec(&mut rng, h, 0.8, 1.2),
                &[h],
            )
            .unwrap(),
            norm2_b: Tensor::from_f32_as_bf16(
                ctx,
                &rand_vec(&mut rng, h, -0.05, 0.05),
                &[h],
            )
            .unwrap(),
            fc1_w: make_lin(i_dim, h, &mut rng),
            fc1_b: Tensor::from_f32_as_bf16(
                ctx,
                &rand_vec(&mut rng, i_dim, -0.05, 0.05),
                &[i_dim],
            )
            .unwrap(),
            fc2_w: make_lin(h, i_dim, &mut rng),
            fc2_b: Tensor::from_f32_as_bf16(
                ctx,
                &rand_vec(&mut rng, h, -0.05, 0.05),
                &[h],
            )
            .unwrap(),
        });
    }
    let merger_norm_w =
        Tensor::from_f32_as_bf16(ctx, &rand_vec(&mut rng, h, 0.8, 1.2), &[h]).unwrap();
    let merger_norm_b =
        Tensor::from_f32_as_bf16(ctx, &rand_vec(&mut rng, h, -0.05, 0.05), &[h])
            .unwrap();
    let merger_fc1_w = make_lin(m, m, &mut rng);
    let merger_fc1_b =
        Tensor::from_f32_as_bf16(ctx, &rand_vec(&mut rng, m, -0.05, 0.05), &[m])
            .unwrap();
    let merger_fc2_w = make_lin(v.out_hidden_size, m, &mut rng);
    let merger_fc2_b = Tensor::from_f32_as_bf16(
        ctx,
        &rand_vec(&mut rng, v.out_hidden_size, -0.05, 0.05),
        &[v.out_hidden_size],
    )
    .unwrap();

    let weights = VisionWeights {
        patch_proj_w,
        patch_proj_b,
        pos_embed,
        blocks,
        merger_norm_w,
        merger_norm_b,
        merger_fc1_w,
        merger_fc1_b,
        merger_fc2_w,
        merger_fc2_b,
        bytes: 0,
    };
    VisionTower::new(v.clone(), weights).expect("tower")
}

fn cpu_vision_forward(
    tower: &VisionTower,
    pixels: &[f32],
    gh: usize,
    gw: usize,
) -> Vec<f32> {
    let v = tower.config();
    let w = tower.weights();
    let (h, i_dim, heads, d) =
        (v.hidden_size, v.intermediate_size, v.num_heads, v.head_dim());
    let n = gh * gw;
    let m = v.merge_dim();
    let px = cpu_ref::round_bf16(pixels);
    let mut x = cpu_ref::round_bf16(&cpu_linear_bias(
        &px,
        &w.patch_proj_w.to_f32().unwrap(),
        &w.patch_proj_b.to_f32().unwrap(),
        n,
        h,
        v.patch_dim(),
    ));
    let pos_tab = w.pos_embed.to_f32().unwrap();
    let side = (v.num_position_embeddings as f64).sqrt() as usize;
    for r in 0..n {
        let (row, col) = cpu_grid_coords(r, gw);
        let ht = cpu_axis_taps(row, gh, side);
        let wt = cpu_axis_taps(col, gw, side);
        for c in 0..h {
            let mut blend = 0.0f32;
            for (hi, hw) in ht {
                for (wi, ww) in wt {
                    blend += hw * ww * pos_tab[(hi * side + wi) * h + c];
                }
            }
            x[r * h + c] =
                bf16::from_f32(x[r * h + c] + bf16::from_f32(blend).to_f32()).to_f32();
        }
    }
    let scale = (d as f32).powf(-0.5);
    for b in &w.blocks {
        let hn = cpu_ref::round_bf16(&cpu_layernorm(
            &x,
            &b.norm1_w.to_f32().unwrap(),
            &b.norm1_b.to_f32().unwrap(),
            n,
            h,
            LAYERNORM_EPS,
        ));
        let mut qkv = cpu_ref::round_bf16(&cpu_linear_bias(
            &hn,
            &b.qkv_w.to_f32().unwrap(),
            &b.qkv_b.to_f32().unwrap(),
            n,
            3 * h,
            h,
        ));
        // 2D RoPE on q and k.
        let half = d / 2;
        let quarter = half / 2;
        for r in 0..n {
            let (row, col) = cpu_grid_coords(r, gw);
            for which in 0..2 {
                for head in 0..heads {
                    let base = r * 3 * h + which * h + head * d;
                    for j in 0..half {
                        let fi = j % quarter;
                        let inv_freq =
                            1.0 / ROPE_THETA.powf(2.0 * fi as f32 / half as f32);
                        let pos = if j < quarter { row } else { col } as f32;
                        let (s, c) = (pos * inv_freq).sin_cos();
                        let lo = qkv[base + j];
                        let hi = qkv[base + j + half];
                        qkv[base + j] = bf16::from_f32(lo * c - hi * s).to_f32();
                        qkv[base + j + half] = bf16::from_f32(hi * c + lo * s).to_f32();
                    }
                }
            }
        }
        // Full bidirectional attention.
        let mut attn = vec![0.0f32; n * h];
        for head in 0..heads {
            for q in 0..n {
                let mut scores: Vec<f32> = (0..n)
                    .map(|k| {
                        (0..d)
                            .map(|j| {
                                qkv[q * 3 * h + head * d + j]
                                    * qkv[k * 3 * h + h + head * d + j]
                            })
                            .sum::<f32>()
                            * scale
                    })
                    .collect();
                let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                for j in 0..d {
                    let acc: f32 = (0..n)
                        .map(|k| scores[k] * qkv[k * 3 * h + 2 * h + head * d + j])
                        .sum();
                    attn[q * h + head * d + j] = bf16::from_f32(acc / sum).to_f32();
                }
            }
        }
        let proj = cpu_ref::round_bf16(&cpu_linear_bias(
            &attn,
            &b.proj_w.to_f32().unwrap(),
            &b.proj_b.to_f32().unwrap(),
            n,
            h,
            h,
        ));
        for idx in 0..n * h {
            x[idx] = bf16::from_f32(x[idx] + proj[idx]).to_f32();
        }
        let hn2 = cpu_ref::round_bf16(&cpu_layernorm(
            &x,
            &b.norm2_w.to_f32().unwrap(),
            &b.norm2_b.to_f32().unwrap(),
            n,
            h,
            LAYERNORM_EPS,
        ));
        let mut mlp = cpu_ref::round_bf16(&cpu_linear_bias(
            &hn2,
            &b.fc1_w.to_f32().unwrap(),
            &b.fc1_b.to_f32().unwrap(),
            n,
            i_dim,
            h,
        ));
        for val in &mut mlp {
            *val = bf16::from_f32(cpu_gelu_tanh(*val)).to_f32();
        }
        let fc2 = cpu_ref::round_bf16(&cpu_linear_bias(
            &mlp,
            &b.fc2_w.to_f32().unwrap(),
            &b.fc2_b.to_f32().unwrap(),
            n,
            h,
            i_dim,
        ));
        for idx in 0..n * h {
            x[idx] = bf16::from_f32(x[idx] + fc2[idx]).to_f32();
        }
    }
    let hm = cpu_ref::round_bf16(&cpu_layernorm(
        &x,
        &w.merger_norm_w.to_f32().unwrap(),
        &w.merger_norm_b.to_f32().unwrap(),
        n,
        h,
        LAYERNORM_EPS,
    ));
    let mut m1 = cpu_ref::round_bf16(&cpu_linear_bias(
        &hm,
        &w.merger_fc1_w.to_f32().unwrap(),
        &w.merger_fc1_b.to_f32().unwrap(),
        n / 4,
        m,
        m,
    ));
    for val in &mut m1 {
        *val = bf16::from_f32(cpu_gelu_erf(*val)).to_f32();
    }
    cpu_ref::round_bf16(&cpu_linear_bias(
        &m1,
        &w.merger_fc2_w.to_f32().unwrap(),
        &w.merger_fc2_b.to_f32().unwrap(),
        n / 4,
        v.out_hidden_size,
        m,
    ))
}

#[test]
fn synthetic_bf16_and_affine_vision_tower_forward_match_cpu() {
    let ctx = MetalContext::new().expect("metal");
    // Real head_dim = 72, 2 heads -> H = 144 (multiple of 16), I = 272 (tests
    // K % 64 == 16 tail just like Qwen4's I = 4304!).
    let cfg = VisionConfig {
        depth: 2,
        hidden_size: 144,
        num_heads: 2,
        intermediate_size: 272,
        patch_size: 4,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        in_channels: 3,
        num_position_embeddings: 16,
        out_hidden_size: 128,
        hidden_act: "gelu_pytorch_tanh".to_string(),
        deepstack_visual_indexes: vec![],
        image_token_id: 1,
        video_token_id: 2,
        vision_start_token_id: 3,
        vision_end_token_id: 4,
        tensors: 3 + 12 * 2 + 6,
    };
    let (gh, gw) = (6, 6);
    let mut rng = StdRng::seed_from_u64(901);
    let pixels: Vec<f32> =
        (0..gh * gw * cfg.patch_dim()).map(|_| rng.gen_range(-1.0f32..1.0)).collect();

    for (label, quant) in [
        ("bf16", None),
        ("affine-q4-g16", Some((4usize, 16usize))),
        ("affine-q8-g16", Some((8usize, 16usize))),
    ] {
        let mut tower = build_synthetic_tower(&ctx, &cfg, quant, 902);
        let out = tower.forward(&ctx, &pixels, gh, gw).expect(label);
        let got = out.merged.to_f32().expect("merged");
        let want = cpu_vision_forward(&tower, &pixels, gh, gw);
        cpu_ref::assert_close(&got, &want, 4e-2, 4e-2);
    }
}

/// Unfused baseline vision forward (for interleaved ABAB comparison against the
/// fused + accelerated `VisionTower::forward`).
#[allow(clippy::too_many_arguments)]
fn unfused_baseline_vision_forward(
    ctx: &MetalContext,
    config: &VisionConfig,
    weights: &VisionWeights,
    scratch: &mut Option<VisionScratch>,
    pixels: &[f32],
    gh: usize,
    gw: usize,
) -> Result<f64> {
    let v = config;
    let (hid, patch_dim, heads) = (v.hidden_size, v.patch_dim(), v.num_heads);
    let merge = v.spatial_merge_size * v.spatial_merge_size;
    let n = gh * gw;
    let scale = (v.head_dim() as f32).powf(-0.5);
    let merge_dim = v.merge_dim();
    let out_hidden = v.out_hidden_size;
    VisionTower::ensure_scratch(ctx, scratch, config, n, 0)?;
    let s = scratch.as_ref().expect("scratch");
    let px = s.pixels.view(0, &[n, patch_dim])?;
    let x = s.x.view(0, &[n, hid])?;
    let h = s.h.view(0, &[n, hid])?;
    let qkv = s.qkv.view(0, &[n, 3 * hid])?;
    let attn = s.attn.view(0, &[n, hid])?;
    let tmp = s.tmp.view(0, &[n, hid])?;
    let mlp = s.mlp.view(0, &[n, v.intermediate_size])?;
    let h4 = s.h.view(0, &[n / merge, merge_dim])?;
    let mlp4 = s.mlp.view(0, &[n / merge, merge_dim])?;
    let merged = s.merged.view(0, &[n / merge, out_hidden])?;
    let cast: Vec<bf16> = pixels.iter().map(|&p| bf16::from_f32(p)).collect();
    px.write_bytes(bytemuck::cast_slice(&cast))?;

    let pass = ctx.begin()?;
    gemm_bf16_nt_bias(
        ctx,
        &pass,
        &px,
        &weights.patch_proj_w,
        &weights.patch_proj_b,
        &x,
    )?;
    patch_pos_embed_bf16(ctx, &pass, &x, &weights.pos_embed, gh, gw)?;
    for b in &weights.blocks {
        crate::kernels::norm::layernorm_bf16(
            ctx,
            &pass,
            &x,
            &b.norm1_w,
            &b.norm1_b,
            &h,
            LAYERNORM_EPS,
        )?;
        gemm_bf16_nt_bias(ctx, &pass, &h, b.qkv_w.bf16().unwrap(), &b.qkv_b, &qkv)?;
        qkv_rope_2d_bf16(ctx, &pass, &qkv, heads, gh, gw, ROPE_THETA)?;
        attention_full_bf16(ctx, &pass, &qkv, &attn, heads, scale)?;
        gemm_bf16_nt_bias(
            ctx,
            &pass,
            &attn,
            b.proj_w.bf16().unwrap(),
            &b.proj_b,
            &tmp,
        )?;
        add_bf16(ctx, &pass, &x, &tmp, &x)?;
        crate::kernels::norm::layernorm_bf16(
            ctx,
            &pass,
            &x,
            &b.norm2_w,
            &b.norm2_b,
            &h,
            LAYERNORM_EPS,
        )?;
        gemm_bf16_nt_bias(ctx, &pass, &h, b.fc1_w.bf16().unwrap(), &b.fc1_b, &mlp)?;
        gelu_bf16(ctx, &pass, &mlp, Gelu::Tanh)?;
        gemm_bf16_nt_bias(ctx, &pass, &mlp, b.fc2_w.bf16().unwrap(), &b.fc2_b, &tmp)?;
        add_bf16(ctx, &pass, &x, &tmp, &x)?;
    }
    crate::kernels::norm::layernorm_bf16(
        ctx,
        &pass,
        &x,
        &weights.merger_norm_w,
        &weights.merger_norm_b,
        &h,
        LAYERNORM_EPS,
    )?;
    gemm_bf16_nt_bias(
        ctx,
        &pass,
        &h4,
        weights.merger_fc1_w.bf16().unwrap(),
        &weights.merger_fc1_b,
        &mlp4,
    )?;
    gelu_bf16(ctx, &pass, &mlp4, Gelu::Erf)?;
    gemm_bf16_nt_bias(
        ctx,
        &pass,
        &mlp4,
        weights.merger_fc2_w.bf16().unwrap(),
        &weights.merger_fc2_b,
        &merged,
    )?;
    let done = pass.commit()?.wait_retain()?;
    let timing = done.timing()?;
    Ok(timing.gpu_end_secs - timing.gpu_start_secs)
}

#[test]
#[ignore = "timing only"]
fn d5_timing_vision_tower_1024() {
    let ctx = MetalContext::new().expect("metal");
    // Exact Qwen4 vision geometry (H=1152, heads=16, D=72, I=4304, out=2560,
    // patch=16, depth=27) at 1024x1024 (gh=64, gw=64, N=4096) and 512x512 (N=1024).
    let cfg = VisionConfig {
        depth: 27,
        hidden_size: 1152,
        num_heads: 16,
        intermediate_size: 4304,
        patch_size: 16,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        in_channels: 3,
        num_position_embeddings: 2304,
        out_hidden_size: 2560,
        hidden_act: "gelu_pytorch_tanh".to_string(),
        deepstack_visual_indexes: vec![],
        image_token_id: 1,
        video_token_id: 2,
        vision_start_token_id: 3,
        vision_end_token_id: 4,
        tensors: 3 + 12 * 27 + 6,
    };
    let mut tower = build_synthetic_tower(&ctx, &cfg, None, 1024);
    let mut base_scratch = None;
    let mut rng = StdRng::seed_from_u64(2048);

    for (label, gh, gw) in
        [("512x512 (N=1024)", 32usize, 32usize), ("1024x1024 (N=4096)", 64, 64)]
    {
        let pixels: Vec<f32> = (0..gh * gw * cfg.patch_dim())
            .map(|_| rng.gen_range(-1.0f32..1.0))
            .collect();
        // Warmup both paths.
        let _ = unfused_baseline_vision_forward(
            &ctx,
            &cfg,
            tower.weights(),
            &mut base_scratch,
            &pixels,
            gh,
            gw,
        )
        .unwrap();
        let _ = tower.forward(&ctx, &pixels, gh, gw).unwrap();

        let mut base_ms = Vec::new();
        let mut opt_ms = Vec::new();
        for r in 0..4 {
            if r % 2 == 0 {
                let a = unfused_baseline_vision_forward(
                    &ctx,
                    &cfg,
                    tower.weights(),
                    &mut base_scratch,
                    &pixels,
                    gh,
                    gw,
                )
                .unwrap();
                let b = tower.forward(&ctx, &pixels, gh, gw).unwrap().gpu_secs;
                base_ms.push(a * 1e3);
                opt_ms.push(b * 1e3);
            } else {
                let b = tower.forward(&ctx, &pixels, gh, gw).unwrap().gpu_secs;
                let a = unfused_baseline_vision_forward(
                    &ctx,
                    &cfg,
                    tower.weights(),
                    &mut base_scratch,
                    &pixels,
                    gh,
                    gw,
                )
                .unwrap();
                base_ms.push(a * 1e3);
                opt_ms.push(b * 1e3);
            }
        }
        base_ms.sort_by(f64::total_cmp);
        opt_ms.sort_by(f64::total_cmp);
        let b_med = 0.5 * (base_ms[1] + base_ms[2]);
        let o_med = 0.5 * (opt_ms[1] + opt_ms[2]);
        let delta_pct = (o_med - b_med) / b_med * 100.0;
        println!(
            "D5 VISION {label} [{}]: unfused={b_med:.2} ms ({base_ms:.2?}) vs accel={o_med:.2} ms ({opt_ms:.2?}) => {delta_pct:+.1}%",
            ctx.device_name()
        );
    }
}

#[test]
fn graph_ir_qwen4_multimodal_tower_supports_affine_weights() {
    use crate::graph_ir::vision::{MultimodalScratch, MultimodalTower};

    let ctx = MetalContext::new().expect("metal");
    let cfg = VisionConfig {
        depth: 2,
        hidden_size: 144,
        num_heads: 2,
        intermediate_size: 272,
        patch_size: 4,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        in_channels: 3,
        num_position_embeddings: 16,
        out_hidden_size: 128,
        hidden_act: "gelu_pytorch_tanh".to_string(),
        deepstack_visual_indexes: vec![],
        image_token_id: 1,
        video_token_id: 2,
        vision_start_token_id: 3,
        vision_end_token_id: 4,
        tensors: 3 + 12 * 2 + 6,
    };
    let (gh, gw) = (4usize, 4usize);
    let mut rng = StdRng::seed_from_u64(914);
    let pixels = rand_vec(&mut rng, gh * gw * cfg.patch_dim(), -0.5, 0.5);
    let synth = build_synthetic_tower(&ctx, &cfg, Some((4usize, 16usize)), 913);
    let cpu = cpu_vision_forward(&synth, &pixels, gh, gw);

    let tower =
        MultimodalTower::Qwen4 { cfg: cfg.clone(), weights: Box::new(synth.weights) };
    let bufs = tower.weight_buffers();
    // Must collect all resident buffers including affine codes/scales/biases
    // (10 linear layers * 3 tensors + 23 non-linear tensors = 53 distinct buffers
    // for depth=2).
    assert_eq!(
        bufs.len(),
        53,
        "expected affine vision weight_buffers to include all 53 buffers (codes/scales/biases)"
    );

    let mut scratch = MultimodalScratch::new();
    let merged = tower
        .encode_image(&ctx, &mut scratch, &pixels, gh, gw)
        .expect("graph_ir MultimodalTower::encode_image with affine weights");
    assert_eq!(merged.shape(), &[gh * gw / 4, cfg.out_hidden_size]);
    let got = merged.to_f32().expect("read merged");
    cpu_ref::assert_close(&got, &cpu, 5e-2, 5e-2);
}

#[test]
#[ignore = "requires LILY_MODEL_DIR_FLASH with the vision tower and goldens/large/*.npy"]
fn the_tower_reproduces_the_333x777_golden_sample() {
    let Ok(dir) = std::env::var("LILY_MODEL_DIR_FLASH") else { return };
    let goldens = crate::fixtures::root().join("tools/reference/goldens");
    let pixels_path =
        goldens.join("large/preprocess_333x777_cap2097152.pixel_values.npy");
    if !pixels_path.exists() {
        eprintln!(
            "skipping: {} is absent (untracked); regenerate it with \
             .venv/bin/python tools/reference/hf_vision_reference.py preprocess \
             --src <Qwen3.8-Flash-Next> --image tools/reference/images/333x777.png",
            pixels_path.display()
        );
        return;
    }
    let golden: serde_json::Value = serde_json::from_slice(
        &std::fs::read(goldens.join("hf_vision_tower_333x777_cap2097152.json"))
            .expect("golden"),
    )
    .expect("golden json");
    let grid = &golden["input"]["image_grid_thw"][0];
    let (gh, gw) =
        (grid[1].as_u64().unwrap() as usize, grid[2].as_u64().unwrap() as usize);
    let pixels = npy::read_f32(&pixels_path).expect("pixel_values");
    assert_eq!(pixels.shape, vec![gh * gw, 1536]);

    let ctx = MetalContext::new().expect("metal");
    let mut tower = VisionTower::load_from_dir(&ctx, &dir).expect("tower loads");
    let out = tower.forward(&ctx, &pixels.data, gh, gw).expect("forward");
    assert_eq!(out.merged.shape(), &[gh * gw / 4, 2560]);
    assert_eq!(out.pre_merger.shape(), &[gh * gw, 1152]);
    let merged = out.merged.to_f32().expect("merged");
    let pre = out.pre_merger.to_f32().expect("pre-merger");

    let tol = &golden["tolerance"];
    let (atol, rtol) = (tol["atol"].as_f64().unwrap(), tol["rtol"].as_f64().unwrap());
    let (idx, want) = sample(&golden["merged"]);
    let got: Vec<f32> = idx.iter().map(|&i| merged[i]).collect();
    let m = metrics(&got, &want, atol, rtol);
    println!(
        "merged sample: max|err| {:.4}, max rel {:.3}, cosine {:.5}, rel L2 {:.4}, within {:.4}, \
         gpu {:.1} ms, host {:.1} ms",
        m.max_abs,
        m.max_rel,
        m.cosine,
        m.rel_l2,
        m.fraction_within,
        out.gpu_secs * 1e3,
        out.host_secs * 1e3
    );
    let (idx, want) = sample(&golden["pre_merger"]);
    let got: Vec<f32> = idx.iter().map(|&i| pre[i]).collect();
    let p = metrics(&got, &want, atol, rtol);
    println!(
        "pre-merger sample (reported): max|err| {:.3}, cosine {:.5}, rel L2 {:.4}, within {:.4}",
        p.max_abs, p.cosine, p.rel_l2, p.fraction_within
    );

    const FLOOR_WITHIN_333X777: f64 = 0.9995442708333333;
    const FRAC_MARGIN: f64 = 0.002;
    let min_frac = FLOOR_WITHIN_333X777 - FRAC_MARGIN;
    assert!(
        m.fraction_within >= min_frac,
        "within {} < threshold {min_frac} (floor {FLOOR_WITHIN_333X777} - {FRAC_MARGIN})",
        m.fraction_within
    );
    assert!(m.cosine >= tol["min_cosine"].as_f64().unwrap(), "cosine {}", m.cosine);
    assert!(m.rel_l2 <= tol["max_rel_l2"].as_f64().unwrap(), "rel L2 {}", m.rel_l2);
}
