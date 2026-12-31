//! Audio ingest: the WAV family's encodings and errors, the resampler, the
//! PCM16 grid and the silence gate; with `LILY_TRANSCRIBE_REF_DIR`, decoded
//! samples against NeMo-Speech.cpp's own (`tools`-free dumps, see
//! docs/nemotron-transcribe.md).

use super::*;

/// A WAV file: `magic` ("RIFF"/"RIFX"), fmt chunk body, data bytes.
fn wav(magic: &[u8; 4], fmt: &[u8], data: &[u8], be: bool) -> Vec<u8> {
    let u32b = |v: u32| if be { v.to_be_bytes() } else { v.to_le_bytes() };
    let mut out = Vec::new();
    out.extend_from_slice(magic);
    out.extend_from_slice(&u32b((4 + 8 + fmt.len() + 8 + data.len()) as u32));
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&u32b(fmt.len() as u32));
    out.extend_from_slice(fmt);
    out.extend_from_slice(b"data");
    out.extend_from_slice(&u32b(data.len() as u32));
    out.extend_from_slice(data);
    out
}

fn fmt(tag: u16, channels: u16, rate: u32, bits: u16, be: bool) -> Vec<u8> {
    let block = channels * bits.div_ceil(8);
    let mut f = Vec::new();
    let u16b = |v: u16| if be { v.to_be_bytes() } else { v.to_le_bytes() };
    let u32b = |v: u32| if be { v.to_be_bytes() } else { v.to_le_bytes() };
    f.extend_from_slice(&u16b(tag));
    f.extend_from_slice(&u16b(channels));
    f.extend_from_slice(&u32b(rate));
    f.extend_from_slice(&u32b(rate * u32::from(block)));
    f.extend_from_slice(&u16b(block));
    f.extend_from_slice(&u16b(bits));
    f
}

fn pcm16(samples: &[i16]) -> Vec<u8> {
    samples.iter().flat_map(|s| s.to_le_bytes()).collect()
}

/// A tone on the PCM16 grid, `n` samples.
fn tone(n: usize) -> Vec<i16> {
    (0..n).map(|i| ((i as f32 * 0.05).sin() * 12000.0) as i16).collect()
}

#[test]
fn pcm16_mono_passes_through_and_stereo_truncates_toward_zero() {
    let s = tone(400);
    let a = load_audio(&wav(b"RIFF", &fmt(1, 1, 16000, 16, false), &pcm16(&s), false))
        .expect("mono");
    assert_eq!(a.decoder, "wav-passthrough");
    assert_eq!(a.samples.len(), 400);
    for (x, &q) in a.samples.iter().zip(&s) {
        assert_eq!(*x, f32::from(q) / 32768.0);
    }
    // (3 + -4) / 2 truncates to 0, (-3 + -4) / 2 to -3.
    let mut st = Vec::new();
    for i in 0..400 {
        st.extend_from_slice(&[if i % 2 == 0 { 3 } else { -3 }, -4]);
    }
    let a = load_audio(&wav(b"RIFF", &fmt(1, 2, 16000, 16, false), &pcm16(&st), false))
        .expect("stereo");
    assert_eq!(a.decoder, "wav-decoded");
    assert_eq!(a.samples[0], 0.0);
    assert_eq!(a.samples[1], -3.0 / 32768.0);
}

#[test]
fn wav_float_path_encodings_decode() {
    let n = 400;
    let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.01).sin() * 0.5).collect();
    let on_grid = |x: f32| {
        let mut s = [x];
        pcm16_round_trip(&mut s);
        s[0]
    };
    // 24-bit little-endian (left-justified * 2^-31) and RIFX big-endian.
    let mut le = Vec::new();
    let mut be = Vec::new();
    for &x in &v {
        let q = (x * 8_388_607.0) as i32;
        le.extend_from_slice(&q.to_le_bytes()[..3]);
        be.extend_from_slice(&q.to_be_bytes()[1..]);
    }
    let a = load_audio(&wav(b"RIFF", &fmt(1, 1, 16000, 24, false), &le, false))
        .expect("24-bit");
    let b = load_audio(&wav(b"RIFX", &fmt(1, 1, 16000, 24, true), &be, true))
        .expect("RIFX 24-bit");
    assert_eq!(a.decoder, "wav");
    assert_eq!(a.samples, b.samples);
    for (i, &x) in v.iter().enumerate() {
        let q = (x * 8_388_607.0) as i32;
        assert_eq!(a.samples[i], on_grid((q << 8) as f32 / 2_147_483_648.0));
    }
    // IEEE float 32 and 64, 8-bit unsigned.
    let f32d: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let f64d: Vec<u8> = v.iter().flat_map(|&x| f64::from(x).to_le_bytes()).collect();
    let a = load_audio(&wav(b"RIFF", &fmt(3, 1, 16000, 32, false), &f32d, false))
        .expect("f32");
    let b = load_audio(&wav(b"RIFF", &fmt(3, 1, 16000, 64, false), &f64d, false))
        .expect("f64");
    assert_eq!(a.samples, b.samples);
    assert_eq!(a.samples[7], on_grid(v[7]));
    let u8d: Vec<u8> = v.iter().map(|&x| (x * 127.0 + 128.0) as u8).collect();
    let a = load_audio(&wav(b"RIFF", &fmt(1, 1, 16000, 8, false), &u8d, false))
        .expect("u8");
    assert_eq!(a.samples[5], (f32::from(u8d[5]) - 128.0) / 128.0);
}

#[test]
fn g711_and_extensible_and_rf64_decode() {
    assert_eq!(decode_mulaw(0xFF), 0);
    assert_eq!(decode_mulaw(0x00), -32124);
    assert_eq!(decode_alaw(0xD5), 8);
    assert_eq!(decode_alaw(0x55), -8);
    let codes: Vec<u8> = (0..400u32).map(|i| (i * 37 % 256) as u8).collect();
    let mu = load_audio(&wav(b"RIFF", &fmt(7, 1, 16000, 8, false), &codes, false))
        .expect("mu-law");
    assert_eq!(mu.decoder, "wav-decoded");
    assert_eq!(mu.samples[3], f32::from(decode_mulaw(codes[3])) / 32768.0);
    // WAVE_FORMAT_EXTENSIBLE carrying PCM16: the float path, same values.
    let s = tone(400);
    let mut ext = fmt(0xFFFE, 1, 16000, 16, false);
    ext.extend_from_slice(&22u16.to_le_bytes());
    ext.extend_from_slice(&16u16.to_le_bytes());
    ext.extend_from_slice(&4u32.to_le_bytes());
    ext.extend_from_slice(&[
        1, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71,
    ]);
    let a = load_audio(&wav(b"RIFF", &ext, &pcm16(&s), false)).expect("extensible");
    assert_eq!(a.decoder, "wav");
    assert_eq!(a.samples[11], f32::from(s[11]) / 32768.0);
    // RF64: the data size comes from the ds64 chunk.
    let data = pcm16(&s);
    let mut rf = Vec::new();
    rf.extend_from_slice(b"RF64");
    rf.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    rf.extend_from_slice(b"WAVEds64");
    rf.extend_from_slice(&28u32.to_le_bytes());
    rf.extend_from_slice(&0u64.to_le_bytes());
    rf.extend_from_slice(&(data.len() as u64).to_le_bytes());
    rf.extend_from_slice(&0u64.to_le_bytes());
    rf.extend_from_slice(&0u32.to_le_bytes());
    rf.extend_from_slice(b"fmt ");
    rf.extend_from_slice(&16u32.to_le_bytes());
    rf.extend_from_slice(&fmt(1, 1, 16000, 16, false));
    rf.extend_from_slice(b"data");
    rf.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    rf.extend_from_slice(&data);
    let a = load_audio(&rf).expect("rf64");
    assert_eq!(a.samples.len(), 400);
    assert_eq!(a.samples[9], f32::from(s[9]) / 32768.0);
}

#[test]
fn streamed_wav_reads_to_the_end() {
    let s = tone(401);
    let mut w = wav(b"RIFF", &fmt(1, 1, 16000, 16, false), &pcm16(&s), false);
    w[4..8].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    w[40..44].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    w.push(0x7F); // half a frame: cut
    let a = load_audio(&w).expect("streamed");
    assert_eq!(a.samples.len(), 401);
}

#[test]
fn errors_carry_the_reference_status() {
    let s = tone(400);
    let good = wav(b"RIFF", &fmt(1, 1, 16000, 16, false), &pcm16(&s), false);
    let err = load_audio(&good[..good.len() - 10]).expect_err("truncated");
    assert_eq!(
        (err.status, err.message.as_str()),
        (400, "malformed WAV: truncated RIFF payload")
    );
    let err = load_audio(&wav(b"RIFF", &fmt(2, 1, 16000, 4, false), &[0; 400], false))
        .expect_err("ADPCM");
    assert_eq!(err.status, 422);
    assert!(err.message.contains("0x0002"), "{}", err.message);
    let err = load_audio(b"OggS\0\0\0\0\0\0\0\0\0\0").expect_err("ogg");
    assert_eq!(err.status, 422);
    let err = load_audio(&wav(
        b"RIFF",
        &fmt(1, 1, 16000, 16, false),
        &pcm16(&tone(100)),
        false,
    ))
    .expect_err("short");
    assert_eq!(err.status, 400);
    let opts =
        IngestOptions { max_samples: 300, max_duration_seconds: 0.0, min_samples: 10 };
    let err = decode_any(&good, &opts).expect_err("limit");
    assert!(err.over_limit);
    assert_eq!(duration_limit_error(3600.0000001, 3600.0), None);
    assert_eq!(
        duration_limit_error(3601.0, 3600.0).as_deref(),
        Some("audio is 3601.0 s, the limit is 3600 s")
    );
}

#[test]
fn resampler_keeps_dc_and_rounds_the_length() {
    for &(rate, n) in
        &[(44_100u32, 44_100usize), (48_000, 4_801), (8_000, 999), (22_050, 1)]
    {
        let out = resample(&vec![0.25f32; n], rate, 16_000);
        let expect =
            ((n as u64 * 16_000 + u64::from(rate) / 2) / u64::from(rate)) as usize;
        assert_eq!(out.len(), expect, "{rate} Hz");
        for &v in &out {
            assert!((v - 0.25).abs() < 1e-6, "{rate} Hz: {v}");
        }
    }
    let x: Vec<f32> = (0..100).map(|i| i as f32).collect();
    assert_eq!(resample(&x, 16_000, 16_000), x);
    // Even the largest phase table keeps unit gain.
    let c = filter_coefficients(44_100, 16_000, 2048);
    for phase in c.as_chunks::<32>().0 {
        let sum: f32 = phase.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
    }
}

#[test]
fn pcm16_grid_and_silence_gate() {
    let mut v = vec![
        0.5,
        -1.0,
        1.0,
        2.0,
        -2.0,
        1.0 / 32768.0,
        0.7 / 32768.0,
        -0.3 / 32768.0,
        f32::NAN,
    ];
    pcm16_round_trip(&mut v);
    assert_eq!(
        v,
        [
            0.5,
            -1.0,
            32767.0 / 32768.0,
            32767.0 / 32768.0,
            -1.0,
            1.0 / 32768.0,
            0.0,
            -1.0 / 32768.0,
            -1.0
        ]
    );
    assert!(near_silent(&[]));
    assert!(near_silent(&[1e-5; 1000]));
    assert!(!near_silent(&[1e-3; 10]));
    assert!(!near_silent(&[5e-4; 1000]));
}

#[test]
fn sample_and_duration_limits_include_the_boundary() {
    let opts =
        IngestOptions { max_samples: 400, max_duration_seconds: 0.0, min_samples: 0 };
    for (tag, bits, rate) in
        [(1, 16, 16000), (3, 32, 16000), (1, 16, 96000), (3, 32, 8000)]
    {
        let header = fmt(tag, 1, rate, bits, false);
        let width = usize::from(bits / 8);
        let n = 400 * rate as usize / TARGET_RATE as usize;
        let file = |count: usize| wav(b"RIFF", &header, &vec![0; width * count], false);
        assert_eq!(decode_any(&file(n), &opts).unwrap().samples.len(), 400);
        assert!(decode_any(&file(n + 1), &opts).unwrap_err().over_limit);
        let time = IngestOptions {
            max_samples: usize::MAX,
            max_duration_seconds: 0.025,
            ..opts
        };
        assert!(decode_any(&file(n + 1), &time).unwrap_err().over_limit);
    }
    assert!(
        finish(vec![0.0; 401], TARGET_RATE, 1, "wav-passthrough", &opts)
            .unwrap_err()
            .over_limit
    );
}

#[test]
fn streaming_matches_direct_convolution_at_block_edges() {
    for rate in [8000, 11025, 44100, 44101, 96000] {
        let input: Vec<f32> =
            tone(3 * BLOCK + 77).into_iter().map(|q| f32::from(q) / 32768.).collect();
        let phases = (16000 / gcd(rate as u64, 16000)).min(MAX_PHASES) as usize;
        let coef = filter_coefficients(rate, TARGET_RATE, phases);
        for n in [1, 17, BLOCK + TAPS - 1, BLOCK + TAPS, BLOCK + TAPS + 1, input.len()]
        {
            let mut r = Resampler::new(rate, TARGET_RATE, 0);
            for chunk in input[..n].chunks(113) {
                r.extend(chunk.iter().copied());
                assert!(r.input.len() < BLOCK + TAPS);
            }
            let out = r.finish();
            assert_eq!(out.len(), (n * 16000 + rate as usize / 2) / rate as usize);
            for (i, &v) in out.iter().enumerate() {
                let pos = i * rate as usize;
                let phase = (pos % 16000) * phases / 16000;
                let mut acc = [0f64; 4];
                for t in 0..TAPS {
                    let j = (pos / 16000 + t).saturating_sub(15).min(n - 1);
                    acc[t % 4] +=
                        f64::from(input[j]) * f64::from(coef[phase * TAPS + t]);
                }
                let expected = ((acc[0] + acc[1]) + (acc[2] + acc[3])) as f32;
                assert_eq!(
                    v.to_bits(),
                    expected.to_bits(),
                    "{rate} Hz, length {n}, output {i}"
                );
            }
        }
    }
}

#[test]
fn declared_float_wav_data_cannot_be_truncated() {
    for (magic, be) in [(b"RIFF", false), (b"RIFX", true)] {
        let mut file = wav(magic, &fmt(3, 1, 16000, 32, be), &[0; 1600], be);
        file[4..8].fill(0xff);
        file.pop();
        assert_eq!(load_audio(&file).unwrap_err().status, 400);
        let partial = wav(magic, &fmt(3, 1, 16000, 32, be), &[0; 1601], be);
        assert_eq!(load_audio(&partial).unwrap_err().status, 400);
    }
}

/// Three FLAC constant subframes (192 mono samples each, values 0, 1, 2)
/// with their CRC-8 and CRC-16. No stream checksum is needed to decode.
fn tiny_flac(rate: u32, frames: u64) -> Vec<u8> {
    let mut file = b"fLaC\x80\0\0\x22".to_vec();
    file.extend_from_slice(&[0, 192, 0, 192, 0, 0, 0, 0, 0, 0]);
    file.extend_from_slice(
        &((u64::from(rate) << 44) | (15 << 36) | frames).to_be_bytes(),
    );
    file.extend_from_slice(&[0; 16]);
    file.extend_from_slice(&[255, 248, 21, 8, 0, 64, 0, 0, 0, 116, 90]);
    file.extend_from_slice(&[255, 248, 21, 8, 1, 71, 0, 0, 1, 152, 39]);
    file.extend_from_slice(&[255, 248, 21, 8, 2, 78, 0, 0, 2, 44, 165]);
    file
}

#[test]
fn flac_checks_rate_before_limits_and_requires_complete_frames() {
    for rate in [7999, 96001, 655350] {
        let mut file = tiny_flac(rate, (1 << 36) - 1);
        file.truncate(42);
        let err = load_audio(&file).unwrap_err();
        assert!(err.message.contains("sample rate") && !err.over_limit);
    }
    for frames in [0, 576] {
        let mut file = tiny_flac(16000, frames);
        assert_eq!(load_audio(&file).unwrap().samples.len(), 576);
        let opts = IngestOptions { max_samples: 575, ..Default::default() };
        assert!(decode_any(&file, &opts).unwrap_err().over_limit);
        assert!(load_audio(&file[..file.len() - 1]).is_err());
        file[53 + 8] ^= 1;
        assert!(load_audio(&file).is_err());
    }
    let file = tiny_flac(16000, 576);
    assert!(load_audio(&file[..file.len() - 11]).is_err());
}

#[test]
fn mp3_rejects_partial_frames_and_skipped_bytes_without_a_length_tag() {
    // MPEG-1 Layer III, 128 kb/s at 44.1 kHz, silent stereo.
    let mut frame = [0; 417];
    frame[..4].copy_from_slice(&[0xff, 0xfb, 0x90, 0]);
    let mut file = frame.repeat(5);
    assert_eq!(load_audio(&file).unwrap().samples.len(), 2090);
    assert_eq!(load_audio(&file[..file.len() - 1]).unwrap_err().status, 422);
    file[3 * frame.len()] = 0;
    assert_eq!(load_audio(&file).unwrap_err().status, 422);
}

#[test]
fn cancel_during_wav_blocks_and_compressed_packets() {
    // More than the pipe capacity: cancellation must unblock the MP3 producer.
    let mut frame = [0; 417];
    frame[..4].copy_from_slice(&[0xff, 0xfb, 0x90, 0]);
    for file in [
        wav(b"RIFF", &fmt(1, 1, 16000, 16, false), &pcm16(&tone(BLOCK * 16)), false),
        wav(b"RIFF", &fmt(3, 1, 44100, 32, false), &vec![0; BLOCK * 16 * 4], false),
        frame.repeat(512),
    ] {
        let polls = std::cell::Cell::new(0);
        let err = load_audio_cancellable(&file, &|| {
            polls.set(polls.get() + 1);
            polls.get() >= 10
        })
        .unwrap_err();
        assert_eq!(err.status, 499);
        assert!(!err.over_limit);
        assert!(load_audio(&file).is_ok());
    }
}

fn read_ref(dir: &std::path::Path, name: &str) -> Vec<f32> {
    let bytes = std::fs::read(dir.join(format!("{name}.f32"))).expect("reference dump");
    bytemuck::pod_collect_to_vec(&bytes)
}

#[test]
#[ignore = "requires LILY_TRANSCRIBE_REF_DIR"]
fn decoded_samples_match_nemo_speech() {
    let dir = std::path::PathBuf::from(
        std::env::var("LILY_TRANSCRIBE_REF_DIR").expect("LILY_TRANSCRIBE_REF_DIR"),
    );
    for (file, exact) in [
        ("jfk44s24.wav", true),
        ("jfk.flac", true),
        ("jfk44.flac", true),
        ("jfk.mp3", false),
    ] {
        let bytes = std::fs::read(dir.join(file)).expect("input");
        let a = load_audio(&bytes).expect("decode");
        let r = read_ref(
            &dir.join(format!("ref_{}", file.replace('.', "_"))),
            "samples16k",
        );
        let n = a.samples.len().min(r.len());
        let max = a.samples[..n]
            .iter()
            .zip(&r[..n])
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        let diff = a.samples[..n].iter().zip(&r[..n]).filter(|(x, y)| x != y).count();
        println!(
            "{file}: {} vs {} samples, {diff} differ, max |diff| {max:e}",
            a.samples.len(),
            r.len()
        );
        if exact {
            assert_eq!(a.samples.len(), r.len());
            assert_eq!(diff, 0, "{file}");
        } else {
            assert!(max < 1e-3, "{file}: {max}");
        }
    }
}
