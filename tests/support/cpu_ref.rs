//! Test-only plain-Rust f32 reference implementations used by kernel tests. Inputs are
//! pre-rounded to bf16 (see `round_bf16`) so comparisons isolate accumulation
//! error rather than input-rounding error.

use half::bf16;

#[path = "cpu_ref/pee.rs"]
pub mod pee;

/// The scalar argmax starts with (-infinity, 0) and keeps the first tie.
#[cfg(target_os = "linux")]
pub fn argmax_first(logits: &[f32]) -> u32 {
    let mut best = f32::NEG_INFINITY;
    let mut id = 0;
    for (i, &v) in logits.iter().enumerate() {
        if v > best {
            best = v;
            id = i as u32;
        }
    }
    id
}

pub fn round_bf16(data: &[f32]) -> Vec<f32> {
    data.iter().map(|&v| bf16::from_f32(v).to_f32()).collect()
}

/// llama.cpp's q8_0 of `x` in groups of `group`: per group the half scale
/// `absmax / 127` and the values `round_ties_even(x / scale)` clamped to
/// +-127 (all zero for an all-zero group; the scale capped at half's
/// largest finite value), as the q8 KV-cache writers compute them.
pub fn quantize_q8(x: &[f32], group: usize) -> (Vec<i8>, Vec<half::f16>) {
    let mut values = Vec::with_capacity(x.len());
    let mut scales = Vec::with_capacity(x.len() / group);
    for g in x.chunks(group) {
        let amax = g.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = half::f16::from_f32((amax / 127.0).min(65504.0));
        let id = if d.to_f32() != 0.0 { 1.0 / d.to_f32() } else { 0.0 };
        values.extend(
            g.iter().map(|v| (v * id).round_ties_even().clamp(-127.0, 127.0) as i8),
        );
        scales.push(d);
    }
    (values, scales)
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// C[M,N] = A[M,K] . B[K,N].
pub fn gemm_nn(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut sum = 0.0f32;
            for i in 0..k {
                sum += a[row * k + i] * b[i * n + col];
            }
            c[row * n + col] = sum;
        }
    }
    c
}

/// C[M,N] = A[M,K] . B[N,K]^T (weight-natural layout).
pub fn gemm_nt(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut sum = 0.0f32;
            for i in 0..k {
                sum += a[row * k + i] * b[col * k + i];
            }
            c[row * n + col] = sum;
        }
    }
    c
}

/// Row-wise weighted RMSNorm over the last dimension.
pub fn rmsnorm(x: &[f32], w: &[f32], h: usize, eps: f32) -> Vec<f32> {
    let m = x.len() / h;
    let mut out = vec![0.0f32; x.len()];
    for row in 0..m {
        let slice = &x[row * h..(row + 1) * h];
        let mean_sq = slice.iter().map(|v| v * v).sum::<f32>() / h as f32;
        let inv_rms = 1.0 / (mean_sq + eps).sqrt();
        for i in 0..h {
            out[row * h + i] = slice[i] * inv_rms * w[i];
        }
    }
    out
}

/// Decay/update gates for one GDN step: `decay = exp(-exp(A_log) *
/// softplus(a + dt_bias))`, `beta = sigmoid(b)` (softplus switches to identity
/// above 20 for stability, for numerical stability).
pub fn gdn_gates(
    a_log: &[f32],
    a: &[f32],
    dt_bias: &[f32],
    b: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let decay = a_log
        .iter()
        .zip(a)
        .zip(dt_bias)
        .map(|((log_a, av), bias)| {
            let x = av + bias;
            let softplus = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
            (-log_a.exp() * softplus).exp()
        })
        .collect();
    let beta = b.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
    (decay, beta)
}

/// `F.normalize(p=2)`: v / max(||v||, eps) with eps = 1e-12.
pub fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    for x in v.iter_mut() {
        *x /= norm;
    }
}

/// One GDN decode step (the Gated DeltaNet recurrence): per
/// head, L2-normalize q/k, decay the state, apply the delta rule, and read the
/// output. Mutates `state` (`[H, K, V]` fp32) and returns `o` (`[H, V]`).
#[allow(clippy::too_many_arguments)]
pub fn gdn_step(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    state: &mut [f32],
    decay: &[f32],
    beta: &[f32],
    scale: f32,
    num_heads: usize,
    num_k_heads: usize,
    dim_k: usize,
    dim_v: usize,
) -> Vec<f32> {
    assert_eq!(num_heads % num_k_heads, 0, "v-heads must be a multiple of k-heads");
    let vpk = num_heads / num_k_heads;
    let mut out = vec![0.0f32; num_heads * dim_v];
    for h in 0..num_heads {
        // GVA: v-head h reads q/k head h / vpk.
        let hk = h / vpk;
        let mut qn = q[hk * dim_k..(hk + 1) * dim_k].to_vec();
        let mut kn = k[hk * dim_k..(hk + 1) * dim_k].to_vec();
        l2_normalize(&mut qn);
        l2_normalize(&mut kn);
        for x in qn.iter_mut() {
            *x *= scale;
        }

        let st = &mut state[h * dim_k * dim_v..(h + 1) * dim_k * dim_v];
        for x in st.iter_mut() {
            *x *= decay[h];
        }
        for vi in 0..dim_v {
            let mut kv = 0.0f32;
            for ki in 0..dim_k {
                kv += kn[ki] * st[ki * dim_v + vi];
            }
            let v_new = (v[h * dim_v + vi] - kv) * beta[h];
            let mut o = 0.0f32;
            for ki in 0..dim_k {
                st[ki * dim_v + vi] += kn[ki] * v_new;
                o += qn[ki] * st[ki * dim_v + vi];
            }
            out[h * dim_v + vi] = o;
        }
    }
    out
}

/// One causal depthwise conv1d + SiLU decode step. `window` is `[C, KD-1]`
/// (channel-major recent inputs, oldest first), `w` is `[KD, C]` (tap-major);
/// shifts the window in place.
pub fn conv1d_step(
    window: &mut [f32],
    x: &[f32],
    w: &[f32],
    c: usize,
    kd: usize,
) -> Vec<f32> {
    let taps = kd - 1;
    let mut out = vec![0.0f32; c];
    for ch in 0..c {
        let mut acc = 0.0f32;
        for t in 0..taps {
            acc += window[ch * taps + t] * w[t * c + ch];
        }
        acc += x[ch] * w[taps * c + ch];
        out[ch] = silu(acc);
        for t in 0..taps.saturating_sub(1) {
            window[ch * taps + t] = window[ch * taps + t + 1];
        }
        window[ch * taps + taps - 1] = x[ch];
    }
    out
}

/// Gated RMS norm : per row of size `d`,
/// `out = w * x * rsqrt(mean(x^2) + eps) * silu(gate)`.
pub fn gated_rmsnorm(
    x: &[f32],
    gate: &[f32],
    w: &[f32],
    d: usize,
    eps: f32,
) -> Vec<f32> {
    gated_rmsnorm_with(x, gate, w, d, eps, silu)
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Apply each token's branch to every hyper-connection stream, rounding
/// after injection. The caller supplies BF16-rounded activations and logits.
#[cfg(target_os = "linux")]
pub fn hc_inject(
    hyper: &[f32],
    branch: &[f32],
    inj: &[f32],
    h: usize,
    g: usize,
) -> Vec<f32> {
    let mut out = hyper.to_vec();
    for (stream, dst) in out.chunks_exact_mut(h).enumerate() {
        let weight = 2.0 * sigmoid(inj[stream] / g as f32);
        let start = stream / g * h;
        for (v, &b) in dst.iter_mut().zip(&branch[start..start + h]) {
            *v = bf16::from_f32(b.mul_add(weight, *v)).to_f32();
        }
    }
    out
}

/// [`gated_rmsnorm`] with an arbitrary gate activation (Qwen3.8-Flash-Next
/// gates with a plain sigmoid).
pub fn gated_rmsnorm_with(
    x: &[f32],
    gate: &[f32],
    w: &[f32],
    d: usize,
    eps: f32,
    act: fn(f32) -> f32,
) -> Vec<f32> {
    let rows = x.len() / d;
    let mut out = vec![0.0f32; x.len()];
    for row in 0..rows {
        let xs = &x[row * d..(row + 1) * d];
        let mean_sq = xs.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let inv_rms = 1.0 / (mean_sq + eps).sqrt();
        for i in 0..d {
            out[row * d + i] = w[i] * xs[i] * inv_rms * act(gate[row * d + i]);
        }
    }
    out
}

/// Blockwise delta rule over a whole sequence for ONE head (
/// `blockwise_delta_rule` reference), mathematically equivalent to looping
/// [`gdn_step`] token by token: per block, cumulative log-space decays, the
/// unit-lower-triangular `I + tril(beta * exp(Gamma) * K K^T)` inverted by
/// forward substitution, then block-level matmuls for the corrected values,
/// intra/inter outputs, and the decayed state update. `q`/`k`/`v` are raw
/// `[tokens, dim]` rows (normalization and the q scale happen here, matching
/// `gdn_step`); mutates `state` (`[dim, dim]` fp32) and returns `[tokens,
/// dim]` outputs.
#[allow(clippy::too_many_arguments)]
pub fn gdn_blockwise(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    state: &mut [f32],
    decay: &[f32],
    beta: &[f32],
    scale: f32,
    dim: usize,
    block: usize,
) -> Vec<f32> {
    let tokens = q.len() / dim;
    let mut out = vec![0.0f32; tokens * dim];

    for b0 in (0..tokens).step_by(block) {
        let n = block.min(tokens - b0);

        // Normalized per-row q (scaled) and k for the block.
        let mut qh = q[b0 * dim..(b0 + n) * dim].to_vec();
        let mut kh = k[b0 * dim..(b0 + n) * dim].to_vec();
        for i in 0..n {
            l2_normalize(&mut qh[i * dim..(i + 1) * dim]);
            l2_normalize(&mut kh[i * dim..(i + 1) * dim]);
        }
        for x in qh.iter_mut() {
            *x *= scale;
        }

        // Cumulative log decays: exp(cu[i] - cu[j]) is the decay product over
        // tokens j+1..=i (the epsilon guards log of a zero decay).
        let mut cu = vec![0.0f32; n];
        let mut acc = 0.0f32;
        for i in 0..n {
            acc += (decay[b0 + i] + 1e-10).ln();
            cu[i] = acc;
        }

        // Unit-lower L = I + strict_tril(beta_i * exp(Gamma_ij) * k_i.k_j),
        // inverted in place by forward substitution, then column-scaled by
        // beta to form T.
        let dot =
            |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let mut l = vec![0.0f32; n * n];
        for i in 0..n {
            for j in 0..i {
                l[i * n + j] = beta[b0 + i]
                    * (cu[i] - cu[j]).exp()
                    * dot(&kh[i * dim..(i + 1) * dim], &kh[j * dim..(j + 1) * dim]);
            }
        }
        let mut t = vec![0.0f32; n * n];
        for i in 0..n {
            t[i * n + i] = 1.0;
            for j in 0..i {
                let mut s = 0.0f32;
                for p in j..i {
                    s += l[i * n + p] * t[p * n + j];
                }
                t[i * n + j] = -s;
            }
        }
        for i in 0..n {
            for j in 0..=i {
                t[i * n + j] *= beta[b0 + j];
            }
        }

        // new_v = T.v - (T.(exp(cu).k)).S_prev
        let mut new_v = vec![0.0f32; n * dim];
        let mut w = vec![0.0f32; n * dim];
        for i in 0..n {
            for j in 0..=i {
                let tv = t[i * n + j];
                let e = tv * cu[j].exp();
                for c in 0..dim {
                    new_v[i * dim + c] += tv * v[(b0 + j) * dim + c];
                    w[i * dim + c] += e * kh[j * dim + c];
                }
            }
        }
        for i in 0..n {
            for c in 0..dim {
                let mut s = 0.0f32;
                for ki in 0..dim {
                    s += w[i * dim + ki] * state[ki * dim + c];
                }
                new_v[i * dim + c] -= s;
            }
        }

        // o = exp(cu_i).q_i.S_prev + sum_{j<=i} (q_i.k_j) exp(cu_i-cu_j) new_v_j
        for i in 0..n {
            let ecu = cu[i].exp();
            for c in 0..dim {
                let mut s = 0.0f32;
                for ki in 0..dim {
                    s += qh[i * dim + ki] * state[ki * dim + c];
                }
                out[(b0 + i) * dim + c] = ecu * s;
            }
            for j in 0..=i {
                let m = dot(&qh[i * dim..(i + 1) * dim], &kh[j * dim..(j + 1) * dim])
                    * (cu[i] - cu[j]).exp();
                for c in 0..dim {
                    out[(b0 + i) * dim + c] += m * new_v[j * dim + c];
                }
            }
        }

        // S = exp(cu_last).S_prev + sum_i exp(cu_last - cu_i) k_i (x) new_v_i
        let cul = cu[n - 1];
        let ecul = cul.exp();
        for ki in 0..dim {
            for c in 0..dim {
                state[ki * dim + c] *= ecul;
            }
        }
        for i in 0..n {
            let e = (cul - cu[i]).exp();
            for ki in 0..dim {
                let kk = e * kh[i * dim + ki];
                for c in 0..dim {
                    state[ki * dim + c] += kk * new_v[i * dim + c];
                }
            }
        }
    }
    out
}

/// In-place partial NeoX RoPE on one token's `[heads, d]`: rotate the first
/// `rot` dims with half-split pairing at position `pos`.
pub fn rope_neox(x: &mut [f32], d: usize, rot: usize, pos: usize, theta: f32) {
    let heads = x.len() / d;
    let half = rot / 2;
    for h in 0..heads {
        for j in 0..half {
            let inv_freq = theta.powf(-2.0 * j as f32 / rot as f32);
            let ang = pos as f32 * inv_freq;
            let (sin, cos) = ang.sin_cos();
            let lo = x[h * d + j];
            let hi = x[h * d + half + j];
            x[h * d + j] = lo * cos - hi * sin;
            x[h * d + half + j] = hi * cos + lo * sin;
        }
    }
}

/// Dequantizes MLX affine 4-bit codes: element `c` of row `r` is nibble
/// `c % 8` (low nibble first) of `codes[r][c / 8]`, dequantized as
/// `scales[r][c/group_size] * q + biases[r][c/group_size]` in f32 — the exact
/// arithmetic `mx.dequantize` performs before its final rounding (pinned by
/// `tests/goldens/quant_fixture.json`).
pub fn dequant_q4(
    codes: &[u32],
    scales: &[f32],
    biases: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Vec<f32> {
    dequant_affine(codes, scales, biases, rows, cols, group_size, 4)
}

/// [`dequant_q4`] generalized over the bit width (4 or 8; MoE routers are
/// 8-bit): element `c` is bits `bits*(c % per_word)` of `codes[r][c /
/// per_word]`, low element first.
#[allow(clippy::too_many_arguments)]
pub fn dequant_affine(
    codes: &[u32],
    scales: &[f32],
    biases: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
    bits: usize,
) -> Vec<f32> {
    let per_word = 32 / bits;
    let mask = (1u32 << bits) - 1;
    assert_eq!(cols % per_word, 0, "cols must pack whole u32 words");
    assert_eq!(cols % group_size, 0, "cols must be a multiple of group_size");
    let words = cols / per_word;
    let groups = cols / group_size;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let word = codes[r * words + c / per_word];
            let q = (word >> (bits * (c % per_word))) & mask;
            let g = r * groups + c / group_size;
            out[r * cols + c] = scales[g] * q as f32 + biases[g];
        }
    }
    out
}

/// Packs row-major F32 `[m, channels]` into ANE's `[1, channels, 1, chunk_m]`
/// FP16 surface layout with `row_stride_u16` FP16 elements per channel row.
pub fn ane_pack_f32_to_f16(
    src: &[f32],
    m: usize,
    channels: usize,
    row_stride_u16: usize,
) -> Vec<u16> {
    assert!(src.len() >= m * channels);
    assert!(row_stride_u16 >= m);
    let mut dst = vec![0u16; channels * row_stride_u16];
    for c in 0..channels {
        for r in 0..m {
            dst[c * row_stride_u16 + r] =
                half::f16::from_f32(src[r * channels + c]).to_bits();
        }
    }
    dst
}

/// Zero-transpose SwiGLU directly between ANE FP16 surfaces:
/// `dst[c, r] = fp16(silu(gate[c, r]) * up[up_ch_offset + c, r])`.
#[allow(clippy::too_many_arguments)]
pub fn ane_swiglu_f16(
    gate: &[u16],
    gate_stride_u16: usize,
    up: &[u16],
    up_stride_u16: usize,
    up_ch_offset: usize,
    m: usize,
    ff: usize,
    dst_stride_u16: usize,
) -> Vec<u16> {
    assert!(gate.len() >= ff * gate_stride_u16);
    assert!(up.len() >= (up_ch_offset + ff) * up_stride_u16);
    assert!(gate_stride_u16 >= m && up_stride_u16 >= m && dst_stride_u16 >= m);
    let mut dst = vec![0u16; ff * dst_stride_u16];
    for c in 0..ff {
        for r in 0..m {
            let g = half::f16::from_bits(gate[c * gate_stride_u16 + r]).to_f32();
            let u = half::f16::from_bits(up[(up_ch_offset + c) * up_stride_u16 + r])
                .to_f32();
            dst[c * dst_stride_u16 + r] = half::f16::from_f32(silu(g) * u).to_bits();
        }
    }
    dst
}

/// Zero-transpose GELU-ERF directly between ANE FP16 surfaces:
/// `dst[c, r] = fp16(gelu_erf(src[c, r]))`.
pub fn ane_gelu_erf_f16(
    src: &[u16],
    src_stride_u16: usize,
    m: usize,
    channels: usize,
    dst_stride_u16: usize,
) -> Vec<u16> {
    assert!(src.len() >= channels * src_stride_u16);
    assert!(src_stride_u16 >= m && dst_stride_u16 >= m);
    let mut dst = vec![0u16; channels * dst_stride_u16];
    for c in 0..channels {
        for r in 0..m {
            let x = half::f16::from_bits(src[c * src_stride_u16 + r]).to_f32();
            let z = x * std::f32::consts::FRAC_1_SQRT_2;
            let sign = if z < 0.0 { -1.0 } else { 1.0 };
            let a = z.abs();
            let t = 1.0 / (1.0 + 0.3275911 * a);
            let poly = t
                * (0.254_829_6
                    + t * (-0.284_496_72
                        + t * (1.421_413_8 + t * (-1.453_152_1 + t * 1.061_405_4))));
            let erf = sign * (1.0 - poly * (-a * a).exp());
            let y = 0.5 * x * (1.0 + erf);
            dst[c * dst_stride_u16 + r] = half::f16::from_f32(y).to_bits();
        }
    }
    dst
}

/// Unpacks channels `ch_offset..ch_offset + out_channels` from an ANE FP16
/// surface (`[1, total_c, 1, chunk_m]`, stride `src_stride_u16`) into
/// row-major F32 `[m, out_channels]`.
pub fn ane_unpack_f16_to_f32(
    src: &[u16],
    src_stride_u16: usize,
    ch_offset: usize,
    m: usize,
    out_channels: usize,
) -> Vec<f32> {
    assert!(src.len() >= (ch_offset + out_channels) * src_stride_u16);
    assert!(src_stride_u16 >= m);
    let mut dst = vec![0.0f32; m * out_channels];
    for r in 0..m {
        for c in 0..out_channels {
            dst[r * out_channels + c] =
                half::f16::from_bits(src[(ch_offset + c) * src_stride_u16 + r])
                    .to_f32();
        }
    }
    dst
}

/// Unpacks channels `ch_offset..ch_offset + out_channels` from an ANE FP16
/// surface (`[1, total_c, 1, chunk_m]`, stride `src_stride_u16`) and
/// accumulates into row-major F32 `dst` (`[m, out_channels]`).
pub fn ane_unpack_add_f16_to_f32(
    src: &[u16],
    src_stride_u16: usize,
    ch_offset: usize,
    m: usize,
    out_channels: usize,
    dst: &mut [f32],
) {
    assert!(src.len() >= (ch_offset + out_channels) * src_stride_u16);
    assert!(src_stride_u16 >= m);
    assert!(dst.len() >= m * out_channels);
    for r in 0..m {
        for c in 0..out_channels {
            dst[r * out_channels + c] +=
                half::f16::from_bits(src[(ch_offset + c) * src_stride_u16 + r])
                    .to_f32();
        }
    }
}

/// Keep bitwise checks exact while reporting the first mismatched element
/// and the extent of drift instead of dumping two entire output buffers.
#[track_caller]
pub fn assert_same_bits<const WIDTH: usize>(
    actual: &[u8],
    expected: &[u8],
    case: std::fmt::Arguments<'_>,
) {
    assert_eq!(actual.len(), expected.len(), "{case}: byte length mismatch");
    assert!(actual.len().is_multiple_of(WIDTH));
    if actual == expected {
        return;
    }
    let mut differences = actual
        .chunks_exact(WIDTH)
        .zip(expected.chunks_exact(WIDTH))
        .enumerate()
        .filter(|(_, (a, b))| a != b);
    let (i, (a, b)) = differences.next().expect("unequal buffers");
    panic!(
        "{case}: {} of {} differ, first at {i}: {a:02x?} vs {b:02x?}",
        1 + differences.count(),
        actual.len() / WIDTH
    );
}

/// Asserts element-wise `|a - e| <= atol + rtol * |e|`, reporting the first
/// offending index.
pub fn assert_close(actual: &[f32], expected: &[f32], atol: f32, rtol: f32) {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        let tol = atol + rtol * e.abs();
        assert!(
            (a - e).abs() <= tol,
            "mismatch at {i}: actual={a} expected={e} (tol {tol})"
        );
    }
}

/// EmbeddingGemma 2 tanh-approximated GeLU.
pub fn eg2_gelu_tanh(x: f32) -> f32 {
    let inner = 0.797_884_6_f32 * (x + 0.044715_f32 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// Plain-f32 RMSNorm over one row (`w == None` gives unweighted RMSNorm, used on V).
pub fn eg2_rmsnorm_row(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, &v)| v * inv * w.map_or(1.0, |weights| weights[i]))
        .collect()
}

/// In-place NeoX RoPE on a single head slice (`head.len() == 2 * half`).
pub fn eg2_rope_neox(head: &mut [f32], pos: u32, rope_base: f32) {
    let d = head.len();
    let half = d / 2;
    for i in 0..half {
        let freq = 1.0 / rope_base.powf((2 * i) as f32 / d as f32);
        let theta = pos as f32 * freq;
        let (s, c) = theta.sin_cos();
        let x0 = head[i];
        let x1 = head[i + half];
        head[i] = x0 * c - x1 * s;
        head[i + half] = x0 * s + x1 * c;
    }
}

/// Packed variable-length bidirectional sliding-window attention in f32 (scale = 1.0).
#[allow(clippy::too_many_arguments)]
pub fn eg2_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_bounds: &[u32],
    n_head: usize,
    kvh: usize,
    head_dim: usize,
    half_window: usize,
) -> Vec<f32> {
    let m = seq_bounds.len() / 2;
    let g = n_head / kvh;
    let mut out = vec![0.0f32; m * n_head * head_dim];
    for row in 0..m {
        let seq_start = seq_bounds[2 * row] as usize;
        let seq_end = seq_bounds[2 * row + 1] as usize;
        let lo = if half_window > 0 {
            seq_start.max(row.saturating_sub(half_window))
        } else {
            seq_start
        };
        let hi =
            if half_window > 0 { seq_end.min(row + half_window + 1) } else { seq_end };
        for h in 0..n_head {
            let kv = h / g;
            let q_row =
                &q[(row * n_head + h) * head_dim..(row * n_head + h + 1) * head_dim];
            let mut scores = Vec::with_capacity(hi - lo);
            let mut max_s = f32::NEG_INFINITY;
            for key in lo..hi {
                let k_row =
                    &k[(key * kvh + kv) * head_dim..(key * kvh + kv + 1) * head_dim];
                let s = q_row.iter().zip(k_row).map(|(&a, &b)| a * b).sum::<f32>();
                max_s = max_s.max(s);
                scores.push(s);
            }
            let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let inv_sum = 1.0 / exps.iter().sum::<f32>();
            let dst = &mut out
                [(row * n_head + h) * head_dim..(row * n_head + h + 1) * head_dim];
            for (idx, key) in (lo..hi).enumerate() {
                let p = exps[idx] * inv_sum;
                let v_row =
                    &v[(key * kvh + kv) * head_dim..(key * kvh + kv + 1) * head_dim];
                for d in 0..head_dim {
                    dst[d] += p * v_row[d];
                }
            }
        }
    }
    out
}

/// Mean pool over packed sequence spans `[seq_starts[b], seq_starts[b + 1])`.
pub fn eg2_mean_pool(h: &[f32], seq_starts: &[u32], width: usize) -> Vec<f32> {
    let b = seq_starts.len() - 1;
    let mut out = vec![0.0f32; b * width];
    for i in 0..b {
        let s0 = seq_starts[i] as usize;
        let s1 = seq_starts[i + 1] as usize;
        let inv = 1.0 / (s1 - s0) as f32;
        for r in s0..s1 {
            for d in 0..width {
                out[i * width + d] += h[r * width + d];
            }
        }
        for d in 0..width {
            out[i * width + d] *= inv;
        }
    }
    out
}

/// In-place L2 normalization matching `llama.cpp` (`max(||v||_2, 1e-12)`).
pub fn eg2_l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-12);
    let inv = 1.0 / norm;
    for x in v {
        *x *= inv;
    }
}

/// LayerNorm (mean-subtracted, weight only, no bias) over one row.
pub fn eg2_layernorm_row(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    x.iter().zip(w).map(|(&v, &wi)| (v - mean) * inv * wi).collect()
}

/// 2D axial NeoX RoPE for `gemma4v` (`head_dim = 64`: `[0..32]` with `pos_x`,
/// `[32..64]` with `pos_y`, NeoX pairs `(i, i + 16)` and `(32 + i, 48 + i)`).
pub fn eg2_v_rope2d_64(head: &mut [f32], pos_x: u32, pos_y: u32, rope_theta: f32) {
    assert_eq!(head.len(), 64);
    for (axis, pos) in [(0usize, pos_x), (1usize, pos_y)] {
        let base = axis * 32;
        for i in 0..16 {
            let inv_freq = 1.0 / rope_theta.powf((2 * i) as f32 / 32.0);
            let theta = pos as f32 * inv_freq;
            let (s, c) = theta.sin_cos();
            let x0 = head[base + i];
            let x1 = head[base + i + 16];
            head[base + i] = x0 * c - x1 * s;
            head[base + i + 16] = x0 * s + x1 * c;
        }
    }
}

/// Vision (`gemma4v`) 3x3 average pool + `sqrt(H)` scale + unweighted RMSNorm
/// for one image (`[grid_h * grid_w, h]`) or packed meta entries `[patch_base, grid_w, ox, oy]`.
pub fn eg2_v_pool_norm(
    x: &[f32],
    pool_meta: &[u32],
    h: usize,
    merge: usize,
    eps: f32,
) -> Vec<f32> {
    let total_soft = pool_meta.len() / 4;
    let scale = (h as f32).sqrt() / ((merge * merge) as f32);
    let mut out = Vec::with_capacity(total_soft * h);
    for s in 0..total_soft {
        let patch_base = pool_meta[4 * s] as usize;
        let grid_w = pool_meta[4 * s + 1] as usize;
        let ox = pool_meta[4 * s + 2] as usize;
        let oy = pool_meta[4 * s + 3] as usize;
        let mut pooled = vec![0.0f32; h];
        for dy in 0..merge {
            for dx in 0..merge {
                let p = patch_base + (oy * merge + dy) * grid_w + (ox * merge + dx);
                let row = &x[p * h..(p + 1) * h];
                for c in 0..h {
                    pooled[c] += row[c];
                }
            }
        }
        for c in &mut pooled {
            *c *= scale;
        }
        out.extend(eg2_rmsnorm_row(&pooled, None, eps));
    }
    out
}

/// Audio (`gemma4a`) SSCP 3x3 stride-2 pad-1 Conv2D + per-channel LayerNorm + ReLU.
#[allow(clippy::too_many_arguments)]
pub fn eg2_a_sscp_conv2d(
    x: &[f32],
    conv_w: &[f32],
    norm_w: &[f32],
    t_in: usize,
    f_in: usize,
    c_in: usize,
    c_out: usize,
    eps: f32,
) -> Vec<f32> {
    let t_out = (t_in - 1) / 2 + 1;
    let f_out = (f_in - 1) / 2 + 1;
    let mut out = Vec::with_capacity(t_out * f_out * c_out);
    for ot in 0..t_out {
        for of in 0..f_out {
            let mut chans = vec![0.0f32; c_out];
            for (oc, chan) in chans.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for kt in 0..3usize {
                    let ti = (2 * ot + kt) as isize - 1;
                    if ti < 0 || ti >= t_in as isize {
                        continue;
                    }
                    for kf in 0..3usize {
                        let fi = (2 * of + kf) as isize - 1;
                        if fi < 0 || fi >= f_in as isize {
                            continue;
                        }
                        let xb = ((ti as usize) * f_in + (fi as usize)) * c_in;
                        for ic in 0..c_in {
                            let wb = ((oc * c_in + ic) * 3 + kt) * 3 + kf;
                            acc += x[xb + ic] * conv_w[wb];
                        }
                    }
                }
                *chan = acc;
            }
            let normed = eg2_layernorm_row(&chans, norm_w, eps);
            for v in normed {
                out.push(v.max(0.0));
            }
        }
    }
    out
}

/// Audio (`gemma4a`) causal depthwise Conv1D (`k = 5`, left-pad 4 zeros) +
/// RMSNorm(`norm_w`) + SiLU + clamp.
#[allow(clippy::too_many_arguments)]
pub fn eg2_a_conv_dw5_norm_silu(
    x: &[f32],
    conv_w: &[f32],
    norm_w: &[f32],
    h: usize,
    m: usize,
    eps: f32,
    inp_min: f32,
    inp_max: f32,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(m * h);
    for t in 0..m {
        let mut row = vec![0.0f32; h];
        for c in 0..h {
            let mut acc = 0.0f32;
            for j in 0..5usize {
                if t + j >= 4 {
                    let k = t + j - 4;
                    acc += x[k * h + c] * conv_w[c * 5 + j];
                }
            }
            row[c] = acc;
        }
        let normed = eg2_rmsnorm_row(&row, Some(norm_w), eps);
        for v in normed {
            let s = v / (1.0 + (-v.clamp(-80.0, 80.0)).exp());
            out.push(s.clamp(inp_min, inp_max));
        }
    }
    out
}

/// Audio (`gemma4a`) local causal RPE self-attention in F32 (`0 <= t - k < max_past`).
#[allow(clippy::too_many_arguments)]
pub fn eg2_a_attn_rpe_128(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    rpe_k: &[f32],
    per_dim_scale: &[f32],
    n_head: usize,
    m: usize,
    max_past: usize,
    q_scale: f32,
    k_scale: f32,
    softcap: f32,
    q_clamp: (f32, f32),
    k_clamp: (f32, f32),
    v_clamp: (f32, f32),
    o_clamp: (f32, f32),
) -> Vec<f32> {
    let d_head = 128usize;
    let h_tot = n_head * d_head;
    let mut out = vec![0.0f32; m * h_tot];
    for t in 0..m {
        let k_lo = (t + 1).saturating_sub(max_past);
        let k_hi = t;
        for h in 0..n_head {
            let hb = h * d_head;
            let qv: Vec<f32> = (0..d_head)
                .map(|d| {
                    q[t * h_tot + hb + d].clamp(q_clamp.0, q_clamp.1)
                        * q_scale
                        * per_dim_scale[d]
                })
                .collect();
            let mut scores = Vec::with_capacity(k_hi - k_lo + 1);
            let mut max_s = f32::NEG_INFINITY;
            for key in k_lo..=k_hi {
                let dist = t - key;
                let mut sc = 0.0f32;
                for d in 0..d_head {
                    let kv =
                        k[key * h_tot + hb + d].clamp(k_clamp.0, k_clamp.1) * k_scale;
                    let rv = rpe_k[(max_past - dist) * h_tot + hb + d];
                    sc += qv[d] * (kv + rv);
                }
                let cap = softcap * (sc / softcap).clamp(-10.0, 10.0).tanh();
                max_s = max_s.max(cap);
                scores.push(cap);
            }
            let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let inv_sum = 1.0 / exps.iter().sum::<f32>();
            for (idx, key) in (k_lo..=k_hi).enumerate() {
                let p = exps[idx] * inv_sum;
                for d in 0..d_head {
                    let vv = v[key * h_tot + hb + d].clamp(v_clamp.0, v_clamp.1);
                    out[t * h_tot + hb + d] += p * vv;
                }
            }
            for d in 0..d_head {
                out[t * h_tot + hb + d] =
                    out[t * h_tot + hb + d].clamp(o_clamp.0, o_clamp.1);
            }
        }
    }
    out
}

/// Nano stores eight E2M1 codes per word with independent 32-weight scales.
pub fn nano_mxfp4_dot(x: &[f32], packed: &[u8], scales: &[u8]) -> f32 {
    x.iter()
        .enumerate()
        .map(|(j, &v)| {
            let code = packed[j / 2] >> (4 * (j % 2));
            let mag = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][(code & 7) as usize];
            let sign = if code & 8 == 0 { 1. } else { -1. };
            v * sign * mag * f32::from_bits((scales[j / 32] as u32) << 23)
        })
        .sum()
}

/// Nano shares a 256-wide key and value across all 16 query heads. The
/// selected keys must stay in the order supplied by the sparse indexer.
pub fn nano_mqa(q: &[f32], k: &[f32], v: &[f32], ids: &[usize]) -> Vec<f32> {
    let scores: Vec<f32> = ids
        .iter()
        .map(|&i| {
            q.iter().zip(&k[i * 256..][..256]).map(|(a, b)| a * b).sum::<f32>() / 16.
        })
        .collect();
    let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut out = vec![0.; 256];
    let mut denom = 0.;
    for (&s, &i) in scores.iter().zip(ids) {
        let p = (s - peak).exp();
        denom += p;
        for (y, x) in out.iter_mut().zip(&v[i * 256..][..256]) {
            *y = p.mul_add(*x, *y);
        }
    }
    for y in &mut out {
        *y /= denom;
    }
    out
}

/// Splash `int8_activations.h` / `src/kernels/vulkan/int8_act.glsl` threshold:
/// exact `2^-100` (`0x0d800000u`). Groups with `amax <= 2^-100` code as zeros
/// with scale `0.0` so `127.0 / amax` stays strictly finite.
pub const INT8_ACT_MIN_AMAX: f32 = f32::from_bits(0x0d80_0000);

/// CPU reference for per-32 dynamic INT8 activation quantization matching
/// `src/kernels/vulkan/int8_act.glsl`: returns `(codes, scale, qsum)`.
/// Any group holding a non-finite BF16 input (exponent bits `0x7f80`) sets
/// `scale = NaN` and `qsum = NaN`.
pub fn quant_i8_g32_splash(group_bf16: &[half::bf16]) -> ([i8; 32], f32, f32) {
    assert_eq!(group_bf16.len(), 32);
    let mut fault = false;
    let mut vals = [0.0f32; 32];
    let mut amax = 0.0f32;
    for (i, &x) in group_bf16.iter().enumerate() {
        if (x.to_bits() & 0x7f80) == 0x7f80 {
            fault = true;
        } else {
            let v = x.to_f32();
            vals[i] = v;
            amax = amax.max(v.abs());
        }
    }
    let (scale, inv) = if amax > INT8_ACT_MIN_AMAX && amax.is_finite() {
        (amax / 127.0, 127.0 / amax)
    } else {
        (0.0, 0.0)
    };
    let mut codes = [0i8; 32];
    let mut qsum = 0i32;
    for (i, &v) in vals.iter().enumerate() {
        let q = (v * inv).clamp(-127.0, 127.0).round_ties_even() as i8;
        codes[i] = q;
        qsum += i32::from(q);
    }
    if fault {
        (codes, f32::from_bits(0x7fc0_0000), f32::from_bits(0x7fc0_0000))
    } else {
        (codes, scale, qsum as f32)
    }
}

/// Quantizes a `[m, k]` f32 slice (rounded to BF16 first) with
/// [`quant_i8_g32_splash`] and returns its dequantized f32 image for accuracy
/// checks against `SINT8 x {SINT8, UINT8}` GEMMs.
pub fn quant_dequant_i8_g32_splash(x: &[f32], k: usize) -> Vec<f32> {
    assert_eq!(x.len() % k, 0);
    assert_eq!(k % 32, 0);
    let mut out = vec![0.0f32; x.len()];
    let mut buf = [half::bf16::ZERO; 32];
    for (src, dst) in x.chunks_exact(32).zip(out.chunks_exact_mut(32)) {
        for (i, &v) in src.iter().enumerate() {
            buf[i] = half::bf16::from_f32(v);
        }
        let (codes, scale, _) = quant_i8_g32_splash(&buf);
        for (i, &q) in codes.iter().enumerate() {
            dst[i] = scale * f32::from(q);
        }
    }
    out
}

/// Plain-Rust f32 reference for runtime LoRA low-rank side-branch addition:
/// `y[m, y_col_off + n] = y_base[m, y_col_off + n] + scale * ((x @ A^T) @ B^T)[m, n]`.
#[allow(clippy::too_many_arguments)]
pub fn lora_add_ref(
    y_base: &[f32],
    x: &[f32],
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    r: usize,
    scale: f32,
    y_col_off: usize,
    y_row_stride: usize,
) -> Vec<f32> {
    assert_eq!(x.len(), m * k);
    assert_eq!(a.len(), r * k);
    assert_eq!(b.len(), n * r);
    assert_eq!(y_base.len(), m * y_row_stride);
    assert!(y_col_off + n <= y_row_stride);
    let mut out = y_base.to_vec();
    let mut h = vec![0.0f32; r];
    for row in 0..m {
        let xr = &x[row * k..(row + 1) * k];
        for (j, hj) in h.iter_mut().enumerate() {
            let ar = &a[j * k..(j + 1) * k];
            let mut acc = 0.0f32;
            for (&xv, &av) in xr.iter().zip(ar) {
                acc += xv * av;
            }
            *hj = acc;
        }
        let yb = row * y_row_stride + y_col_off;
        for col in 0..n {
            let br = &b[col * r..(col + 1) * r];
            let mut acc = 0.0f32;
            for (&hj, &bv) in h.iter().zip(br) {
                acc += hj * bv;
            }
            let delta = scale * acc;
            if delta != 0.0 {
                out[yb + col] += delta;
            }
        }
    }
    out
}

/// Causal grouped-query attention for a chunk after `base_len` cached rows.
/// Keys and values use head-major storage with `max_seq` rows per head.
pub fn causal_prefill(
    rq: &[f32],
    rk: &[f32],
    rv: &[f32],
    (m, nq, kvh, d, max_seq): (usize, usize, usize, usize, usize),
    base_len: usize,
    scale: f32,
) -> Vec<f32> {
    let group = nq / kvh;
    let mut expected = vec![0.0f32; m * nq * d];
    for t in 0..m {
        let len = base_len + t + 1;
        for hq in 0..nq {
            let h = hq / group;
            let qv = &rq[(t * nq + hq) * d..(t * nq + hq + 1) * d];
            let mut scores = vec![0.0f32; len];
            for (pos, score) in scores.iter_mut().enumerate() {
                let mut dot = 0.0f32;
                for i in 0..d {
                    dot += qv[i] * rk[(h * max_seq + pos) * d + i];
                }
                *score = dot * scale;
            }
            let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - max).exp();
                sum += *s;
            }
            for i in 0..d {
                let mut acc = 0.0f32;
                for (pos, s) in scores.iter().enumerate() {
                    acc += s * rv[(h * max_seq + pos) * d + i];
                }
                expected[(t * nq + hq) * d + i] = acc / sum;
            }
        }
    }
    expected
}

/// Ungated routed experts over decoded row-major weights, including the
/// down projection and weighted reduction. The caller supplies the weights
/// at the operand precision and a pre-gated shared contribution. INT8
/// matrices quantize the ReLU square directly from f32, not via bfloat.
#[allow(clippy::too_many_arguments)]
pub fn relu2_experts(
    x: &[f32],
    up: &[f32],
    down: &[f32],
    sel: &[u32],
    scores: &[f32],
    shared: &[f32],
    (h, ff, used): (usize, usize, usize),
    int8: bool,
) -> (Vec<f32>, Vec<f32>) {
    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }
    let quantized;
    let x = if int8 {
        quantized = quant_dequant_i8_g32_splash(x, h);
        &quantized[..]
    } else {
        x
    };
    let mut acts = vec![0.0; sel.len() * ff];
    let mut out = vec![0.0; shared.len()];
    for (p, &expert) in sel.iter().enumerate() {
        let i = p / used;
        let base = expert as usize * h * ff;
        let act = &mut acts[p * ff..(p + 1) * ff];
        for (v, row) in act.iter_mut().zip(up[base..].chunks_exact(h)) {
            let u = dot(row, &x[i * h..(i + 1) * h]).max(0.0);
            *v = if int8 {
                u * u
            } else {
                let rounded = bf16::from_f32(u).to_f32();
                bf16::from_f32(rounded * rounded).to_f32()
            };
        }
        if int8 {
            for group in act.chunks_exact_mut(32) {
                let peak = group.iter().copied().fold(0.0f32, f32::max);
                if peak <= INT8_ACT_MIN_AMAX {
                    group.fill(0.0);
                } else {
                    for v in group {
                        *v = (*v * (127.0 / peak)).round_ties_even() * (peak / 127.0);
                    }
                }
            }
        }
        for (v, row) in
            out[i * h..(i + 1) * h].iter_mut().zip(down[base..].chunks_exact(ff))
        {
            *v += scores[p] * bf16::from_f32(dot(row, act)).to_f32();
        }
    }
    for (v, s) in out.iter_mut().zip(shared) {
        *v = bf16::from_f32(*v + s).to_f32();
    }
    (acts, out)
}

/// Select by biased score, preserving expert order for ties. The bias
/// affects selection only, not the normalized weights.
pub fn sigmoid_router(
    logits: &[f32],
    bias: &[f32],
    k: usize,
    norm: bool,
    scale: f32,
) -> (Vec<u32>, Vec<f32>) {
    let scores: Vec<_> = logits.iter().copied().map(sigmoid).collect();
    let mut ids: Vec<_> = (0..scores.len()).collect();
    ids.sort_by(|&a, &b| (scores[b] + bias[b]).total_cmp(&(scores[a] + bias[a])));
    ids.truncate(k);
    let sum =
        if norm { ids.iter().map(|&i| scores[i]).sum::<f32>() + 1e-20 } else { 1.0 };
    let weights = ids.iter().map(|&i| scores[i] / sum * scale).collect();
    (ids.into_iter().map(|i| i as u32).collect(), weights)
}

/// Mamba-2 (Nemotron-H) mixer core for `m` tokens of one session, the order
/// `crate::kernels::mamba2` computes it in: conv over the xBC columns of
/// `proj` (`[m, stride]`, xBC at column `inner`, dt at `inner + conv_dim`)
/// advancing `win` (`[conv_dim, k - 1]`), the selective scan advancing
/// `state` (`[heads, head_dim, n]`) and the gated group RMSNorm. Returns
/// `(xbc [m, conv_dim], y [m, inner], out [m, inner])`, `out` unrounded.
#[allow(clippy::too_many_arguments)]
pub fn mamba2(
    proj: &[f32],
    stride: usize,
    conv_w: &[f32],
    conv_b: &[f32],
    win: &mut [f32],
    a: &[f32],
    d: &[f32],
    dt_bias: &[f32],
    norm_w: &[f32],
    state: &mut [f32],
    m: usize,
    (heads, head_dim, groups, n, k): (usize, usize, usize, usize, usize),
    eps: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let inner = heads * head_dim;
    let conv_dim = inner + 2 * groups * n;
    let taps = k - 1;
    let mut xbc = vec![0.0f32; m * conv_dim];
    for c in 0..conv_dim {
        for t in 0..m {
            let x = proj[t * stride + inner + c];
            let mut acc = conv_b[c];
            for j in 0..taps {
                acc += win[c * taps + j] * conv_w[c * k + j];
            }
            acc += x * conv_w[c * k + taps];
            win.copy_within(c * taps + 1..(c + 1) * taps, c * taps);
            win[(c + 1) * taps - 1] = x;
            xbc[t * conv_dim + c] = silu(acc);
        }
    }
    let mut y = vec![0.0f32; m * inner];
    let hpg = heads / groups;
    for t in 0..m {
        let row = &xbc[t * conv_dim..(t + 1) * conv_dim];
        for h in 0..heads {
            let g = h / hpg;
            let dr = proj[t * stride + inner + conv_dim + h] + dt_bias[h];
            let dt = if dr > 20.0 { dr } else { (1.0 + dr.exp()).ln() };
            let da = (dt * a[h]).exp();
            for p in 0..head_dim {
                let x = row[h * head_dim + p];
                let s = &mut state[(h * head_dim + p) * n..(h * head_dim + p + 1) * n];
                let mut acc = 0.0f32;
                for (i, sv) in s.iter_mut().enumerate() {
                    *sv = *sv * da + dt * x * row[inner + g * n + i];
                    acc += *sv * row[inner + groups * n + g * n + i];
                }
                y[t * inner + h * head_dim + p] = acc + d[h] * x;
            }
        }
    }
    let gs = inner / groups;
    let mut out = vec![0.0f32; m * inner];
    for t in 0..m {
        for g in 0..groups {
            let v: Vec<f32> = (0..gs)
                .map(|i| {
                    let c = g * gs + i;
                    y[t * inner + c] * silu(proj[t * stride + c])
                })
                .collect();
            let ms = v.iter().map(|x| x * x).sum::<f32>() / gs as f32;
            let r = 1.0 / (ms + eps).sqrt();
            for (i, &value) in v.iter().enumerate() {
                let c = g * gs + i;
                out[t * inner + c] = norm_w[c] * value * r;
            }
        }
    }
    (xbc, y, out)
}
