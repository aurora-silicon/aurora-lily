//! The encoder's host logic (window plans, the speaker cache compression,
//! the RoPE table) and, with the checkpoint, every stage against
//! NeMo-Speech.cpp's dumps (`LILY_TRANSCRIBE_ENCODER`,
//! `LILY_TRANSCRIBE_REF_DIR`; docs/nemotron-transcribe.md, "Verification").

use super::*;

#[test]
fn windows_cover_the_utterance() {
    let w = plan_windows(1101, 8, 500, 50, 50);
    assert_eq!(
        w,
        vec![Window { enc_stt: 0, enc_end: 1101, left_drop: 0, core: 138, right: 0 }]
    );
    let w = plan_windows(13101, 8, 500, 50, 50);
    assert_eq!(w.len(), 4);
    assert_eq!(
        w[0],
        Window { enc_stt: 0, enc_end: 4400, left_drop: 0, core: 500, right: 400 }
    );
    assert_eq!(
        w[1],
        Window { enc_stt: 3600, enc_end: 8400, left_drop: 50, core: 500, right: 400 }
    );
    assert_eq!(
        w[3],
        Window { enc_stt: 11600, enc_end: 13101, left_drop: 50, core: 138, right: 0 }
    );
    for t in [4000usize, 4001, 8007, 360_001] {
        let w = plan_windows(t, 8, 500, 50, 50);
        assert_eq!(w.iter().map(|w| w.core).sum::<usize>(), t.div_ceil(8), "{t}");
        for x in &w {
            assert!(x.left_drop + x.core <= x.len().div_ceil(8));
        }
    }
    assert_eq!(head_windows(276, 500, 50, 50), vec![[0, 276, 0, 276]]);
    assert_eq!(
        head_windows(1100, 500, 50, 50),
        vec![[0, 500, 0, 550], [500, 1000, 450, 1050], [1000, 1100, 950, 1100]]
    );
}

#[test]
fn cancellation_stops_at_complete_window_boundaries() {
    // Exercise the same scheduler used for speaker, ASR, fusion, CTC and
    // emissions passes, without a model or a device.
    let windows = head_windows(1100, 500, 50, 50);
    for stop_after in 0..=windows.len() {
        let completed = std::cell::Cell::new(0);
        let result = run_windows(&windows, &|| completed.get() >= stop_after, |w| {
            assert_eq!(w, &windows[completed.get()]);
            completed.set(completed.get() + 1);
            Ok(())
        });
        assert!(result.unwrap_err().to_string().contains("cancelled"));
        assert_eq!(completed.get(), stop_after);
    }
    let mut seen = Vec::new();
    run_windows(&windows, &|| false, |w| {
        seen.push(*w);
        Ok(())
    })
    .unwrap();
    assert_eq!(seen, windows);
}

#[test]
fn cancellation_interrupts_emission_conversion_inside_a_chunk() {
    let logits = [2.125; 512];
    let lse = [3.0; 256];
    let mut out = Vec::new();
    let started = std::cell::Cell::new(false);
    let cancel = || started.replace(true);
    let err = append_emissions(&mut out, &logits, &lse, 2, true, &cancel).unwrap_err();
    assert!(err.to_string().contains("cancelled"));
    assert!(!out.is_empty() && out.len() < logits.len());
    out.clear();
    append_emissions(&mut out, &logits, &lse, 2, true, &|| false).unwrap();
    assert_eq!(out, [-0.875; 512]);
}

#[test]
fn rope_table_and_bf16() {
    let t = rope_table(3, 4);
    assert_eq!(&t[..4], &[1.0, 0.0, 1.0, 0.0]);
    assert_eq!(t[4], 1f32.cos());
    assert_eq!(t[6], 0.01f32.cos());
    assert_eq!(bf16_round(1.0 + 1.0 / 256.0), 1.0);
    assert_eq!(bf16_round(1.0 + 3.0 / 256.0), 1.0 + 4.0 / 256.0);
    assert_eq!(bf16_round(f32::NEG_INFINITY), f32::NEG_INFINITY);
}

#[test]
fn cache_compression_keeps_speakers_in_time_order() {
    let (n, d, spk) = (300usize, 4usize, 8usize);
    let emb: Vec<f32> = (0..n * d).map(|i| (i / d) as f32).collect();
    // Speaker 0 talks in frames 0..150, speaker 1 in 150..300.
    let mut preds = vec![0.05f32; n * spk];
    for t in 0..n {
        preds[t * spk + usize::from(t >= 150)] = 0.9;
    }
    let sil = vec![-1.0f32; d];
    let (mut e, mut p) = (emb.clone(), preds.clone());
    compress_cache(&mut e, &mut p, n, d, spk, &sil);
    assert_eq!(e.len(), CACHE_LEN * d);
    let frames: Vec<f32> = e.chunks_exact(d).map(|r| r[0]).collect();
    // Speaker 0's frames, its silence row, speaker 1's, its silence row,
    // then the empty speakers' silence rows and placeholders.
    let first_sil = frames.iter().position(|&f| f < 0.0).expect("silence row");
    assert!(frames[..first_sil].windows(2).all(|w| w[0] < w[1]));
    assert!(frames[..first_sil].iter().all(|&f| f < 150.0));
    let second: Vec<f32> =
        frames[first_sil + 1..].iter().copied().take_while(|&f| f >= 0.0).collect();
    assert!(!second.is_empty() && second.iter().all(|&f| f >= 150.0));
    assert!(second.windows(2).all(|w| w[0] < w[1]));
    // Silence and placeholder rows carry no probabilities.
    for (r, f) in frames.iter().enumerate() {
        let row = &p[r * spk..(r + 1) * spk];
        if *f < 0.0 {
            assert!(row.iter().all(|&v| v == 0.0));
        } else {
            assert_eq!(row, &preds[*f as usize * spk..(*f as usize + 1) * spk]);
        }
    }
}

fn read_ref(dir: &std::path::Path, name: &str) -> Option<Vec<f32>> {
    let bytes = std::fs::read(dir.join(format!("{name}.f32"))).ok()?;
    Some(bytemuck::pod_collect_to_vec(&bytes))
}

/// (max |a - b|, max |a - b| / max(|b|, floor), ||a - b|| / ||b||).
fn errors(a: &[f32], b: &[f32], floor: f32) -> (f32, f32, f64) {
    assert_eq!(a.len(), b.len());
    let (mut max, mut rel, mut num, mut den) = (0f32, 0f32, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let e = (x - y).abs();
        max = max.max(e);
        rel = rel.max(e / y.abs().max(floor));
        num += f64::from(e).powi(2);
        den += f64::from(y).powi(2);
    }
    (max, rel, (num / den.max(1e-30)).sqrt())
}

fn report(case: &str, stage: &str, a: &[f32], b: &[f32], floor: f32) -> f64 {
    let (max, rel, rms) = errors(a, b, floor);
    println!(
        "{case:>9} {stage:<12} n={:<9} max|d|={max:<10.3e} max rel={rel:<10.3e} rms rel={rms:.3e}",
        a.len()
    );
    rms
}

#[test]
#[ignore = "requires LILY_TRANSCRIBE_ENCODER"]
fn encoder_checkpoint_matches_nemo_speech() {
    let enc =
        std::env::var("LILY_TRANSCRIBE_ENCODER").expect("LILY_TRANSCRIBE_ENCODER");
    let ctx = MetalContext::new().expect("vulkan context");
    crate::instance::acquire().expect("instance lock");
    let t = std::time::Instant::now();
    let pee = PeeEncoder::load(&ctx, std::path::Path::new(&enc)).expect("load");
    println!("load {:.2} s", t.elapsed().as_secs_f64());
    let Some(dir) =
        std::env::var_os("LILY_TRANSCRIBE_REF_DIR").map(std::path::PathBuf::from)
    else {
        // Without dumps: a smoke run over a tone.
        let x: Vec<f32> =
            (0..16_000 * 5).map(|i| ((i as f32) * 0.05).sin() * 0.1).collect();
        let out = pee.encode(&ctx, &x).expect("encode");
        assert_eq!(out.frames, (x.len() / 160 + 1).div_ceil(8));
        return;
    };
    let ctc = pee.ctc.as_ref().expect("the file carries the CTC head");
    for case in ["ref_jfk", "ref_long"] {
        let d = dir.join(case);
        let samples = read_ref(&d, "samples16k").expect("samples");
        // End to end from the samples, timed (a warm run after a first).
        let opts = EncodeOptions { fused: true };
        let _ = pee.encode_timed(&ctx, &samples, opts).expect("warm-up");
        let t = std::time::Instant::now();
        let (out, tm) = pee.encode_timed(&ctx, &samples, opts).expect("encode");
        let enc_s = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let ev = ctc.run(&ctx, &out.asr_states16, out.frames).expect("ctc");
        let ctc_s = t.elapsed().as_secs_f64();
        let audio_s = samples.len() as f64 / 16_000.0;
        println!(
            "{case}: {audio_s:.1} s audio, {} frames: encode {enc_s:.3} s (mel {:.3}, speaker {:.3}, asr {:.3}, fusion {:.3}), ctc head {ctc_s:.3} s, x{:.0} real time",
            out.frames,
            tm.mel_s,
            tm.speaker_s,
            tm.asr_s,
            tm.fusion_s,
            audio_s / (enc_s + ctc_s)
        );
        // The encoder over the reference's own mel and statistics, to
        // separate the front end's differences from the network's.
        let rmel = read_ref(&d, "mel").expect("mel");
        let nm = pee.cfg.n_mels;
        let mel = Mel { frames: rmel.len() / nm, n_mels: nm, data: rmel };
        let stats = NormStats {
            mean: read_ref(&d, "mean").expect("mean"),
            inv_std: read_ref(&d, "inv_std").expect("inv_std"),
        };
        let (o2, _) = pee.encode_mel(&ctx, &mel, &stats, opts).expect("encode mel");
        let ev2 = ctc.run(&ctx, &o2.asr_states16, o2.frames).expect("ctc");
        let r = |n: &str| read_ref(&d, n).unwrap_or_else(|| panic!("{case}: no {n}"));
        for (label, o, e) in [("from samples", &out, &ev), ("from ref mel", &o2, &ev2)]
        {
            println!("{case}: {label}");
            let asr_rms = report(
                case,
                "asr states",
                &o.asr_states.to_f32().expect("asr"),
                &r("asr"),
                1.0,
            );
            // The final projection alone can hide localized ASR errors.
            // Check the states directly, including the reference-mel pass.
            assert!(asr_rms < 5e-4, "{case} {label}: ASR states rms rel {asr_rms}");
            report(case, "p80", &o.p80, &r("p80"), 1e-2);
            // The dump is fuse_windows' 10 ms rows before the engine cuts
            // them to the valid mel frames, as `p10` is.
            let r10 = r("p10");
            report(case, "p10", &o.p10, &r10[..o.p10.len()], 1e-2);
            let fused = o.fused.as_ref().expect("fused").to_f32().expect("fused");
            report(case, "fused", &fused, &r("fused"), 1.0);
            let rms = report(
                case,
                "llm rows",
                &o.llm_rows_host().expect("rows"),
                &r("proj"),
                1.0,
            );
            let bits80 = |p: &[f32]| p.iter().map(|&v| v > 0.5).collect::<Vec<_>>();
            let flips = bits80(&o.p80)
                .iter()
                .zip(bits80(&r("p80")))
                .filter(|(a, b)| *a != b)
                .count();
            println!(
                "{case:>9} p80 > 0.5 decisions differing: {flips} of {}",
                o.p80.len()
            );
            report(case, "ctc lse", &e.lse, &r("ctc_lse"), 1.0);
            report(case, "ctc max", &e.max, &r("ctc_max"), 1.0);
            report(case, "ctc h", &e.h.to_f32().expect("h"), &r("ctc_h"), 1.0);
            let cols: Vec<u32> = r("ctc_cols").iter().map(|&c| c as u32).collect();
            let em = ctc.emissions(&ctx, e, &cols, true).expect("emissions");
            report(case, "emissions", &em, &r("ctc_emis"), 1.0);
            assert!(rms < 5e-2, "{case}: LLM rows rms rel {rms}");
            assert!(o.speech);
        }
    }
}

#[test]
#[ignore = "requires LILY_TRANSCRIBE_ENCODER"]
fn encoder_hour_timing() {
    let enc =
        std::env::var("LILY_TRANSCRIBE_ENCODER").expect("LILY_TRANSCRIBE_ENCODER");
    let ctx = MetalContext::new().expect("vulkan context");
    crate::instance::acquire().expect("instance lock");
    let pee = PeeEncoder::load(&ctx, std::path::Path::new(&enc)).expect("load");
    let secs: usize = std::env::var("LILY_TRANSCRIBE_SECONDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3600);
    // Speech-like noise: a few tones with an envelope.
    let x: Vec<f32> = (0..secs * 16_000)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            let phase = t * std::f32::consts::TAU;
            ((phase * 220.0).sin() * 0.05 + (phase * 1330.0).sin() * 0.02)
                * (t * 0.7).sin().abs()
        })
        .collect();
    let t = std::time::Instant::now();
    let (out, tm) =
        pee.encode_timed(&ctx, &x, EncodeOptions::default()).expect("encode");
    let enc_s = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    let _ = pee
        .ctc
        .as_ref()
        .map(|c| c.run(&ctx, &out.asr_states16, out.frames).expect("ctc"));
    println!(
        "{secs} s audio, {} frames: encode {enc_s:.2} s (mel {:.2}, speaker {:.2}, asr {:.2}, fusion {:.2}), ctc head {:.2} s",
        out.frames,
        tm.mel_s,
        tm.speaker_s,
        tm.asr_s,
        tm.fusion_s,
        t.elapsed().as_secs_f64()
    );
}
