//! The SALM log-mel front end and its per-utterance statistics, as
//! NeMo-Speech.cpp's CPU `MelSpectrogramExtractor` computes them for the
//! Parallel Expert Encoder (`fe.cpp`, configured by `salm_engine.cpp`).
//!
//! This is the reference's "legacy ASR" framing, not NeMo's torch one:
//!
//! - pre-emphasis 0.97 on the raw signal (`y[0] = x[0]`), then 256 zeros on
//!   each side (a constant-mode centred STFT);
//! - frame `f` covers padded samples `160 f .. 160 f + 512`; the periodic Hann
//!   window of 400 samples sits at offset 0 of it (samples 400..512 are zero);
//! - a 512-point radix-2 FFT with the reference's twiddle recurrence, power
//!   `re^2 + im^2`, the checkpoint's own filterbank (`preprocessor.fb`,
//!   128 x 257), and `ln(mel + 2^-24)`;
//! - the clip is zero-padded to a multiple of 4000 samples before
//!   pre-emphasis (the engine's front-end bucket), which turns the first
//!   sample past the audio into `-0.97 x[n-1]`: it reaches the last frame or
//!   two. Only `floor(n / 160) + 1` frames are kept.
//!
//! The arithmetic follows the reference's f32 order; where its compiler fuses
//! a multiply and an add (GCC on aarch64 contracts by default) the code uses
//! `mul_add` in the same places: 99 % of the values match bit for bit and the
//! rest by 2e-6 at most (`mel_matches_nemo_speech`, jfk.wav and a 131 s
//! clip, 2026-12-31); the per-utterance statistics match exactly.
//!
//! One hour is 360 000 frames: the frames run on all cores (rayon); see
//! `mel_front_end_timing` for the speed on a given machine.

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

/// The model's front end: 16 kHz, 25 ms windows every 10 ms, 512-point FFT.
pub const SAMPLE_RATE: usize = 16_000;
pub const N_FFT: usize = 512;
pub const WIN_LENGTH: usize = 400;
pub const HOP: usize = 160;
pub const N_BINS: usize = N_FFT / 2 + 1;
const PREEMPH: f32 = 0.97;
const LOG_GUARD: f32 = 1.0 / 16_777_216.0;
/// The engine pads each clip to a multiple of this many samples before the
/// front end (`fe_bucket`).
const FE_BUCKET: usize = 4000;
const PI_F32: f32 = std::f32::consts::PI;

/// The raw log-mel of one clip: `frames` rows of `n_mels` values.
#[derive(Clone, Debug)]
pub struct Mel {
    pub data: Vec<f32>,
    pub frames: usize,
    pub n_mels: usize,
}

/// Per-feature normalization statistics over a whole utterance (NeMo's
/// `normalize_batch("per_feature")`): the ASR expert's input is
/// `(mel - mean) * inv_std`.
#[derive(Clone, Debug)]
pub struct NormStats {
    pub mean: Vec<f32>,
    pub inv_std: Vec<f32>,
}

/// The front end with its tables.
pub struct MelFrontend {
    n_mels: usize,
    /// `n_mels x N_BINS`, row-major, and each row's nonzero span.
    fb: Vec<f32>,
    span: Vec<(usize, usize)>,
    window: Vec<f32>,
    swaps: Vec<(usize, usize)>,
    tw_re: Vec<f32>,
    tw_im: Vec<f32>,
}

impl MelFrontend {
    /// A front end over the filterbank `fb` (`n_mels x 257`, row-major).
    pub fn new(fb: Vec<f32>, n_mels: usize) -> Result<Self> {
        ensure!(
            n_mels > 0 && fb.len() == n_mels * N_BINS,
            "mel filterbank of {} values is not {n_mels} x {N_BINS}",
            fb.len()
        );
        // Restricting each row's dot product to its first..last nonzero
        // entry keeps the accumulation order: the skipped terms add exact
        // zeros (`init_cpu_tables`).
        let span = fb
            .as_chunks::<N_BINS>()
            .0
            .iter()
            .map(|row| {
                let b = row.iter().position(|&v| v != 0.0).unwrap_or(N_BINS);
                let e = row.iter().rposition(|&v| v != 0.0).map_or(b, |e| e + 1);
                (b, e.max(b))
            })
            .collect();
        // Periodic Hann, in f32 as `init_window`.
        let window = (0..WIN_LENGTH)
            .map(|i| {
                0.5f32 * (1.0 - (2.0f32 * PI_F32 * i as f32 / WIN_LENGTH as f32).cos())
            })
            .collect();
        let (swaps, tw_re, tw_im) = fft_tables(N_FFT);
        Ok(Self { n_mels, fb, span, window, swaps, tw_re, tw_im })
    }

    /// Reads `preprocessor.fb` from the encoder GGUF.
    pub fn from_gguf(g: &crate::gguf::Gguf) -> Result<Self> {
        let t = g.require("preprocessor.fb")?;
        ensure!(
            t.row_len() == N_BINS,
            "preprocessor.fb rows of {} values",
            t.row_len()
        );
        let fb = g.read_rows_f32(t, 0..t.rows()).context("reading preprocessor.fb")?;
        Self::new(fb, t.rows())
    }

    pub fn n_mels(&self) -> usize {
        self.n_mels
    }

    /// Frames kept for `n` samples: `floor(n / 160) + 1`.
    pub fn frames_for(n: usize) -> usize {
        n / HOP + 1
    }

    /// The raw log-mel of 16 kHz samples, as the engine computes it (the clip
    /// bucketing included).
    pub fn compute(&self, samples: &[f32]) -> Mel {
        self.compute_cancellable(samples, &|| false).expect("never cancelled")
    }

    pub(super) fn compute_cancellable(
        &self,
        samples: &[f32],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Mel> {
        ensure!(!cancelled(), "SALM: request cancelled");
        let n = samples.len();
        let frames = Self::frames_for(n);
        let n_fe = n.div_ceil(FE_BUCKET) * FE_BUCKET;
        // Pre-emphasis over the zero-padded clip, then the STFT's 256 zeros
        // on each side: padded[256 + i] = pre[i].
        let half = N_FFT / 2;
        let mut padded = vec![0f32; n_fe + N_FFT];
        for i in 0..n_fe {
            if i % 65536 == 0 {
                ensure!(!cancelled(), "SALM: request cancelled");
            }
            let x = if i < n { samples[i] } else { 0.0 };
            let prev = if i > 0 && i - 1 < n { samples[i - 1] } else { 0.0 };
            // The reference skips the filter for fewer than two samples.
            padded[half + i] =
                if i == 0 || n_fe < 2 { x } else { (-PREEMPH).mul_add(prev, x) };
        }
        let n_mels = self.n_mels;
        let mut data = vec![0f32; frames * n_mels];
        const CHUNK: usize = 256;
        // Poll on the caller thread: the callback need not be Sync.
        const BATCH: usize = CHUNK * 16;
        for (batch, rows) in data.chunks_mut(BATCH * n_mels).enumerate() {
            ensure!(!cancelled(), "SALM: request cancelled");
            rows.par_chunks_mut(CHUNK * n_mels).enumerate().for_each(|(c, out)| {
                let mut re = [0f32; N_FFT];
                let mut im = [0f32; N_FFT];
                for (j, row) in out.chunks_exact_mut(n_mels).enumerate() {
                    let f = batch * BATCH + c * CHUNK + j;
                    self.frame(
                        &padded[f * HOP..f * HOP + N_FFT],
                        &mut re,
                        &mut im,
                        row,
                    );
                }
            });
        }
        ensure!(!cancelled(), "SALM: request cancelled");
        Ok(Mel { data, frames, n_mels })
    }

    /// One frame's log-mel row from its 512 padded samples.
    fn frame(
        &self,
        x: &[f32],
        re: &mut [f32; N_FFT],
        im: &mut [f32; N_FFT],
        row: &mut [f32],
    ) {
        re.fill(0.0);
        im.fill(0.0);
        for i in 0..WIN_LENGTH {
            re[i] = x[i] * self.window[i];
        }
        fft_radix2(&self.swaps, &self.tw_re, &self.tw_im, re, im);
        let mut power = [0f32; N_BINS];
        for k in 0..N_BINS {
            power[k] = re[k].mul_add(re[k], im[k] * im[k]);
        }
        for (m, out) in row.iter_mut().enumerate() {
            let fb = &self.fb[m * N_BINS..(m + 1) * N_BINS];
            let (b, e) = self.span[m];
            let mut acc = 0f32;
            for k in b..e {
                acc = fb[k].mul_add(power[k], acc);
            }
            *out = (acc + LOG_GUARD).ln();
        }
    }
}

/// The bit-reversal swaps and, per stage of length `len`, its `len / 2`
/// twiddles at offset `len / 2 - 1`, generated by the reference's
/// per-stage recurrence (`make_fft_tables`).
fn fft_tables(n: usize) -> (Vec<(usize, usize)>, Vec<f32>, Vec<f32>) {
    let mut swaps = Vec::new();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            swaps.push((i, j));
        }
    }
    let mut tw_re = vec![0f32; n - 1];
    let mut tw_im = vec![0f32; n - 1];
    let mut len = 2;
    while len <= n {
        let ang = -2.0f32 * PI_F32 / len as f32;
        let (wre, wim) = (ang.cos(), ang.sin());
        let (mut cr, mut ci) = (1f32, 0f32);
        let off = len / 2 - 1;
        for k in 0..len / 2 {
            tw_re[off + k] = cr;
            tw_im[off + k] = ci;
            let nre = cr.mul_add(wre, -(ci * wim));
            let nim = cr.mul_add(wim, ci * wre);
            cr = nre;
            ci = nim;
        }
        len <<= 1;
    }
    (swaps, tw_re, tw_im)
}

/// The iterative radix-2 FFT of `fft_radix2_inplace`.
fn fft_radix2(
    swaps: &[(usize, usize)],
    tw_re: &[f32],
    tw_im: &[f32],
    re: &mut [f32; N_FFT],
    im: &mut [f32; N_FFT],
) {
    for &(a, b) in swaps {
        re.swap(a, b);
        im.swap(a, b);
    }
    let mut len = 2;
    while len <= N_FFT {
        let half = len / 2;
        let wr = &tw_re[half - 1..half - 1 + half];
        let wi = &tw_im[half - 1..half - 1 + half];
        for i in (0..N_FFT).step_by(len) {
            for k in 0..half {
                let (cr, ci) = (wr[k], wi[k]);
                let (ur, ui) = (re[i + k], im[i + k]);
                let (xr, xi) = (re[i + k + half], im[i + k + half]);
                // The contractions GCC chose for the reference (found by
                // comparing the variants against its mel: this one leaves
                // 1 % of the values an ulp or two apart, the others 25 % to
                // 60 %).
                let vr = (-xi).mul_add(ci, xr * cr);
                let vi = xr.mul_add(ci, xi * cr);
                re[i + k] = ur + vr;
                im[i + k] = ui + vi;
                re[i + k + half] = ur - vr;
                im[i + k + half] = ui - vi;
            }
        }
        len <<= 1;
    }
}

/// Per-bin mean and `1 / (std + 1e-5)` over all `frames` rows, the std
/// unbiased, sums in f64 (`PeeModel::norm_stats`, the CPU front end's
/// statistics).
pub fn norm_stats(mel: &Mel) -> NormStats {
    let (n, t) = (mel.n_mels, mel.frames);
    let mut sum = vec![0f64; n];
    let mut sq = vec![0f64; n];
    for row in mel.data.chunks_exact(n).take(t) {
        for j in 0..n {
            let v = f64::from(row[j]);
            sum[j] += v;
            sq[j] += v * v;
        }
    }
    let mut mean = vec![0f32; n];
    let mut inv_std = vec![0f32; n];
    for j in 0..n {
        let m = sum[j] / t as f64;
        let mut var =
            if t > 1 { (sq[j] - t as f64 * m * m) / (t - 1) as f64 } else { 0.0 };
        if var < 0.0 {
            var = 0.0;
        }
        mean[j] = m as f32;
        inv_std[j] = 1.0 / ((var.sqrt() as f32) + 1e-5);
    }
    NormStats { mean, inv_std }
}

#[cfg(test)]
#[path = "../../tests/unit/nemotron_transcribe/mel.rs"]
mod tests;
