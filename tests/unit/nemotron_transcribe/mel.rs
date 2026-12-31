//! The log-mel front end: its FFT against a direct DFT, the framing, the
//! statistics; with the encoder GGUF and reference dumps, the mel and its
//! statistics against NeMo-Speech.cpp's; and its speed over an hour.

use super::*;

/// A filterbank with one band per 2 bins.
fn toy_fb(n_mels: usize) -> Vec<f32> {
    let mut fb = vec![0f32; n_mels * N_BINS];
    for m in 0..n_mels {
        for k in 2 * m..(2 * m + 3).min(N_BINS) {
            fb[m * N_BINS + k] = 0.5;
        }
    }
    fb
}

#[test]
fn mel_can_stop_between_fft_batches() {
    let front = MelFrontend::new(toy_fb(3), 3).unwrap();
    let samples = vec![0.1; HOP * 4200];
    let padding_polls = (samples.len().div_ceil(FE_BUCKET) * FE_BUCKET).div_ceil(65536);
    let polls = std::cell::Cell::new(0);
    let err = front
        .compute_cancellable(&samples, &|| {
            polls.set(polls.get() + 1);
            polls.get() == padding_polls + 3
        })
        .unwrap_err();
    assert_eq!(err.to_string(), "SALM: request cancelled");
}

#[test]
fn fft_matches_a_direct_dft() {
    let (swaps, tw_re, tw_im) = fft_tables(N_FFT);
    let x: Vec<f32> =
        (0..N_FFT).map(|i| ((i * 7919) % 97) as f32 / 97.0 - 0.5).collect();
    let mut re = [0f32; N_FFT];
    let mut im = [0f32; N_FFT];
    re.copy_from_slice(&x);
    fft_radix2(&swaps, &tw_re, &tw_im, &mut re, &mut im);
    for k in [0usize, 1, 5, 100, 256] {
        let (mut sr, mut si) = (0f64, 0f64);
        for (n, &v) in x.iter().enumerate() {
            let a = -2.0 * std::f64::consts::PI * (k * n) as f64 / N_FFT as f64;
            sr += f64::from(v) * a.cos();
            si += f64::from(v) * a.sin();
        }
        assert!((f64::from(re[k]) - sr).abs() < 1e-3, "bin {k}: {} vs {sr}", re[k]);
        assert!((f64::from(im[k]) - si).abs() < 1e-3, "bin {k}: {} vs {si}", im[k]);
    }
}

#[test]
fn frames_window_and_statistics() {
    let fe = MelFrontend::new(toy_fb(64), 64).expect("front end");
    assert_eq!(MelFrontend::frames_for(176_000), 1101);
    assert_eq!(fe.window[0], 0.0);
    assert!((fe.window[200] - 1.0).abs() < 1e-6, "periodic Hann peaks at N/2");
    let x: Vec<f32> = (0..4321).map(|i| ((i as f32) * 0.37).sin() * 0.3).collect();
    let mel = fe.compute(&x);
    assert_eq!(mel.frames, 4321 / HOP + 1);
    assert!(mel.data.iter().all(|v| v.is_finite()));
    // Frame 10 from first principles: pre-emphasis, offset 160 f - 256, Hann at 0.
    let f = 10;
    let pre = |i: i64| -> f32 {
        if i < 0 || i as usize >= x.len() {
            return 0.0;
        }
        let i = i as usize;
        if i == 0 { x[0] } else { x[i] - 0.97 * x[i - 1] }
    };
    let mut power = vec![0f64; N_BINS];
    for (k, p) in power.iter_mut().enumerate() {
        let (mut sr, mut si) = (0f64, 0f64);
        for n in 0..WIN_LENGTH {
            let v =
                f64::from(pre((f * HOP + n) as i64 - 256)) * f64::from(fe.window[n]);
            let a = -2.0 * std::f64::consts::PI * (k * n) as f64 / N_FFT as f64;
            sr += v * a.cos();
            si += v * a.sin();
        }
        *p = sr * sr + si * si;
    }
    for m in [0usize, 7, 63] {
        let acc: f64 =
            (0..N_BINS).map(|k| f64::from(fe.fb[m * N_BINS + k]) * power[k]).sum();
        let expect = (acc + f64::from(LOG_GUARD)).ln() as f32;
        let got = mel.data[f * 64 + m];
        assert!((got - expect).abs() < 1e-3, "mel {m}: {got} vs {expect}");
    }
    let st = norm_stats(&mel);
    for j in [0usize, 30] {
        let col: Vec<f64> =
            (0..mel.frames).map(|t| f64::from(mel.data[t * 64 + j])).collect();
        let mean = col.iter().sum::<f64>() / col.len() as f64;
        let var = col.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
            / (col.len() - 1) as f64;
        assert!((f64::from(st.mean[j]) - mean).abs() < 1e-5);
        assert!((f64::from(st.inv_std[j]) - 1.0 / (var.sqrt() + 1e-5)).abs() < 1e-4);
    }
}

/// Synthetic three-band filterbank: DC, a weighted pair of separated bins,
/// and Nyquist. Expected log powers below use a direct f64 DFT with the
/// periodic Hann at offset zero, not the front end's window or FFT tables.
fn fixture_frontend() -> MelFrontend {
    let mut fb = vec![0.0; 3 * N_BINS];
    fb[0] = 1.0;
    fb[N_BINS + 7] = 0.25;
    fb[N_BINS + 53] = 0.75;
    fb[2 * N_BINS + 256] = 1.0;
    MelFrontend::new(fb, 3).expect("fixture front end")
}

fn check_log_power(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&x, &y)) in actual.iter().zip(expected).enumerate() {
        assert!((x - y).abs() < 5e-5, "index {i}: {x} vs {y}");
    }
}

#[test]
fn sparse_signal_log_mel() {
    let mut x = [0.0; 321];
    x[0] = 0.5;
    x[1] = -0.25;
    x[132] = 0.375;
    x[183] = 0.125;
    x[320] = -0.75;
    let mel = fixture_frontend().compute(&x);
    check_log_power(
        &mel.data,
        &[
            -9.592465, -3.780173, 0.3783081, -8.161571, -2.979242, 0.4337472, -7.73275,
            -1.967219, 0.3165892,
        ],
    );
}

#[test]
fn last_impulse_at_and_over_the_frontend_bucket() {
    let fe = fixture_frontend();
    // At exactly 4000 samples pre-emphasis stops with the impulse. One
    // sample later the next bucket includes its -0.97 echo before the STFT.
    for (n, expected) in
        [(4000, [-0.38541284; 3]), (4001, [-6.982007, -1.6106821, 0.9486818])]
    {
        let mut x = vec![0.0; n];
        x[n - 1] = 1.0;
        let mel = fe.compute(&x);
        assert_eq!(mel.frames, 26);
        check_log_power(&mel.data[..25 * 3], &[-16.635532; 25 * 3]);
        check_log_power(&mel.data[25 * 3..], &expected);
    }
}

fn read_ref(dir: &std::path::Path, name: &str) -> Vec<f32> {
    let bytes = std::fs::read(dir.join(format!("{name}.f32"))).expect("reference dump");
    bytemuck::pod_collect_to_vec(&bytes)
}

#[test]
#[ignore = "requires LILY_TRANSCRIBE_ENCODER and LILY_TRANSCRIBE_REF_DIR"]
fn mel_matches_nemo_speech() {
    let enc =
        std::env::var("LILY_TRANSCRIBE_ENCODER").expect("LILY_TRANSCRIBE_ENCODER");
    let dir = std::path::PathBuf::from(
        std::env::var("LILY_TRANSCRIBE_REF_DIR").expect("LILY_TRANSCRIBE_REF_DIR"),
    );
    let g = crate::gguf::Gguf::open(std::path::Path::new(&enc)).expect("gguf");
    let fe = MelFrontend::from_gguf(&g).expect("front end");
    for case in ["ref_jfk", "ref_long"] {
        let d = dir.join(case);
        let samples = read_ref(&d, "samples16k");
        let mel = fe.compute(&samples);
        let r = read_ref(&d, "mel");
        assert_eq!(mel.data.len(), r.len(), "{case}");
        let mut max = 0f32;
        let mut differ = 0usize;
        for (a, b) in mel.data.iter().zip(&r) {
            max = max.max((a - b).abs());
            differ += usize::from(a != b);
        }
        let st = norm_stats(&mel);
        let (rm, ri) = (read_ref(&d, "mean"), read_ref(&d, "inv_std"));
        let dm =
            st.mean.iter().zip(&rm).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let di = st
            .inv_std
            .iter()
            .zip(&ri)
            .map(|(a, b)| ((a - b) / b).abs())
            .fold(0f32, f32::max);
        println!(
            "{case}: mel {} values, {differ} differ, max |diff| {max:e}; mean max |diff| {dm:e}, inv_std max rel {di:e}",
            r.len()
        );
        assert!(max < 1e-3, "{case}: mel max diff {max}");
        assert!(dm < 1e-4 && di < 1e-4, "{case}: statistics");
    }
}

#[test]
#[ignore = "timing only"]
fn mel_front_end_timing() {
    let fe = MelFrontend::new(toy_fb(128), 128).expect("front end");
    let x: Vec<f32> =
        (0..3600 * SAMPLE_RATE).map(|i| ((i as f32) * 0.013).sin() * 0.1).collect();
    let t = std::time::Instant::now();
    let mel = fe.compute(&x);
    let mel_s = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    let _ = norm_stats(&mel);
    println!(
        "one hour: {} frames, mel {mel_s:.3} s, stats {:.3} s",
        mel.frames,
        t.elapsed().as_secs_f64()
    );
}
