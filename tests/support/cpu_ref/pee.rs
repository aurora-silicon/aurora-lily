//! Scalar references for the Parallel Expert Encoder. The caller represents
//! half inputs as exactly rounded f32 values, and rounds outputs after the epilogue.

use crate::cpu_ref::{gemm_nn, sigmoid};
use crate::kernels::pee::{Act, GemmShape};

fn cpu_act(v: f32, act: Act) -> f32 {
    match act {
        Act::None => v,
        Act::Gelu => 0.5 * v * (1.0 + libm_erf(v / std::f32::consts::SQRT_2)),
        Act::Relu => v.max(0.0),
        Act::Sigmoid => sigmoid(v),
    }
}

/// A different erf approximation from the shader's, evaluated in f64.
fn libm_erf(x: f32) -> f32 {
    let x = f64::from(x);
    let t = 1.0 / (1.0 + 0.5 * x.abs());
    // Numerical Recipes erfc, |error| < 1.2e-7.
    let y = t
        * (-x * x - 1.265_512_23
            + t * (1.000_023_68
                + t * (0.374_091_96
                    + t * (0.096_784_18
                        + t * (-0.186_288_06
                            + t * (0.278_868_07
                                + t * (-1.135_203_98
                                    + t * (1.488_515_87
                                        + t * (-0.822_152_23
                                            + t * 0.170_872_77)))))))))
            .exp();
    (if x >= 0.0 { 1.0 - y } else { y - 1.0 }) as f32
}

#[allow(clippy::too_many_arguments)]
pub fn gemm(
    a: &[f32],
    b: &[f32],
    s: GemmShape,
    alpha: f32,
    bias: Option<&[f32]>,
    act: Act,
    accumulate: bool,
    c: &mut [f32],
) {
    for z in 0..s.batches {
        for m in 0..s.m {
            for n in 0..s.n {
                let row = &a[z * s.a_batch + m * s.lda..][..s.k];
                let key = &b[z * s.b_batch + n * s.ldb..][..s.k];
                let acc: f32 = row.iter().zip(key).map(|(x, y)| x * y).sum();
                let v = cpu_act(alpha * acc + bias.map_or(0.0, |v| v[n]), act);
                let out = &mut c[z * s.c_batch + m * s.ldc + n];
                *out = if accumulate { *out + v } else { v };
            }
        }
    }
}

pub fn layernorm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let r = 1.0 / (var + eps).sqrt();
    x.iter().zip(w).zip(b).map(|((v, w), b)| (v - mean) * r * w + b).collect()
}

pub fn stack_mel(
    mel: &[f32],
    bins: usize,
    sub: usize,
    stats: Option<(&[f32], &[f32])>,
) -> Vec<f32> {
    let mut out = mel.to_vec();
    if let Some((mean, inv)) = stats {
        for frame in out.chunks_exact_mut(bins) {
            for (i, v) in frame.iter_mut().enumerate() {
                *v = (*v - mean[i]) * inv[i];
            }
        }
    }
    out.resize(mel.len().next_multiple_of(bins * sub), 0.0);
    out
}

#[allow(clippy::too_many_arguments)]
pub fn qkv_rope(
    qkv: &[f32],
    norms: Option<&[Vec<f32>]>,
    cs: &[f32],
    t: usize,
    h: usize,
    dk: usize,
    rot: usize,
    ldv: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let d = h * dk;
    let (mut eq, mut ek, mut ev) =
        (vec![0f32; h * t * dk], vec![0f32; h * t * dk], vec![0f32; h * dk * ldv]);
    for ti in 0..t {
        for hi in 0..h {
            for which in 0..3 {
                let src = &qkv[ti * 3 * d + which * d + hi * dk..][..dk];
                if which == 2 {
                    for di in 0..dk {
                        ev[(hi * dk + di) * ldv + ti] = src[di];
                    }
                    continue;
                }
                let mut x = if let Some(nw) = norms {
                    layernorm(src, &nw[2 * which], &nw[2 * which + 1], eps)
                } else {
                    src.to_vec()
                };
                let half = rot / 2;
                let y = x.clone();
                for i in 0..half {
                    let (c, s) = (cs[ti * rot + 2 * i], cs[ti * rot + 2 * i + 1]);
                    x[i] = y[i] * c - y[i + half] * s;
                    x[i + half] = y[i] * s + y[i + half] * c;
                }
                let dst = if which == 0 { &mut eq } else { &mut ek };
                dst[(hi * t + ti) * dk..][..dk].copy_from_slice(&x);
            }
        }
    }
    (eq, ek, ev)
}

pub fn softmax_lse(s: &[f32], n: usize, ld: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let rows = s.len() / ld;
    let mut ep = vec![0f32; rows * ld];
    let (mut emax, mut else_) = (Vec::new(), Vec::new());
    for r in 0..rows {
        let row = &s[r * ld..r * ld + n];
        let m = row.iter().cloned().fold(f32::MIN, f32::max);
        let sum: f32 = row.iter().map(|&v| (v - m).exp()).sum();
        for (i, &v) in row.iter().enumerate() {
            ep[r * ld + i] = (v - m).exp() / sum;
        }
        emax.push(m);
        else_.push(sum.ln() + m);
    }
    (ep, emax, else_)
}

pub fn im2col3(x: &[f32], t: usize, c: usize) -> Vec<f32> {
    let mut ec = vec![0f32; t * 3 * c];
    for ti in 0..t {
        for ci in 0..c {
            for k in 0..3 {
                let src = ti as i64 + k as i64 - 1;
                if (0..t as i64).contains(&src) {
                    ec[ti * 3 * c + ci * 3 + k] = x[src as usize * c + ci];
                }
            }
        }
    }
    ec
}

pub fn fuse(
    ln: &[f32],
    kernel: &[f32],
    z: &[f32],
    t: usize,
    d: usize,
    s: usize,
) -> Vec<f32> {
    let projected = gemm_nn(z, kernel, t, s, d);
    ln.iter().zip(projected).map(|(x, y)| x + y).collect()
}

pub fn gather_rows(src: &[f32], ids: &[u32], width: usize) -> Vec<f32> {
    ids.iter().flat_map(|&id| &src[id as usize * width..][..width]).copied().collect()
}
