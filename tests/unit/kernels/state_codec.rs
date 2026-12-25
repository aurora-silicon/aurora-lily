//! Unit tests and CPU reference checks for the GDN `StateCodec` (INT8 block-32
//! codes + BF16 scales).

use super::*;

#[test]
fn byte_layout_and_compression_ratio() {
    // Qwen4-35B-A3B / Qwen3.6 GDN layer shape: 32 value heads x 128 x 128.
    let rows = 32 * 128;
    let cols = 128;
    let scales_off = state_codec_scales_offset(rows, cols);
    let total = state_codec_layer_bytes(rows, cols);
    assert_eq!(scales_off, rows * cols);
    assert_eq!(total, rows * cols + rows * (cols / 32) * 2);
    // 512 B/row in FP32 vs 136 B/row in INT8 + BF16 scales.
    assert_eq!(total, 136 * rows);
    let fp32_bytes = rows * cols * 4;
    let ratio = fp32_bytes as f64 / total as f64;
    assert!(ratio > 3.76 && ratio < 3.77, "ratio={ratio}");
}

#[test]
fn cached_states_cli_parsing_and_default() {
    assert_eq!(CachedStates::default(), CachedStates::Int8);
    assert_eq!(CachedStates::Int8.name(), "int8");
    assert_eq!(CachedStates::Exact.name(), "exact");
    assert_eq!("int8".parse::<CachedStates>().unwrap(), CachedStates::Int8);
    assert_eq!("exact".parse::<CachedStates>().unwrap(), CachedStates::Exact);
    assert!("fp8".parse::<CachedStates>().is_err());
}

#[test]
fn state_codec_shape_validation() {
    assert!(StateCodecShape::packed(4, 16, 32).validate().is_ok());
    assert!(StateCodecShape::packed(0, 16, 32).validate().is_err());
    assert!(StateCodecShape::packed(4, 0, 32).validate().is_err());
    assert!(StateCodecShape::packed(4, 16, 16).validate().is_err());
    let mut bad_stride = StateCodecShape::packed(4, 16, 32);
    bad_stride.codes_layer_bytes -= 1;
    assert!(bad_stride.validate().is_err());
}

#[test]
fn all_zeros_and_signed_zeros_encode_cleanly() {
    let mut vals = vec![0.0f32; 64];
    vals[5] = -0.0;
    vals[40] = -0.0;
    let encoded = quantize_f32_to_codec_bytes(&vals, 2, 32).unwrap();
    assert!(encoded.iter().all(|&b| b == 0));
    let decoded = dequantize_codec_bytes_to_f32(&encoded, 2, 32).unwrap();
    assert!(decoded.iter().all(|&x| x == 0.0 && !x.is_nan()));
}

#[test]
fn ties_to_even_and_full_range_codes() {
    // Choose amax = 127.0 so scale = bf16(1.0) = 1.0 exactly.
    let mut vals = vec![0.0f32; 32];
    vals[0] = 127.0;
    vals[1] = -127.0;
    vals[2] = 0.5; // tie -> 0 (even)
    vals[3] = 1.5; // tie -> 2 (even)
    vals[4] = 2.5; // tie -> 2 (even)
    vals[5] = 3.5; // tie -> 4 (even)
    vals[6] = -0.5; // tie -> 0 (even)
    vals[7] = -1.5; // tie -> -2 (even)
    vals[8] = -2.5; // tie -> -2 (even)
    vals[9] = -3.5; // tie -> -4 (even)
    let encoded = quantize_f32_to_codec_bytes(&vals, 1, 32).unwrap();
    let codes = &encoded[..32];
    let scale = u16::from_le_bytes([encoded[32], encoded[33]]);
    assert_eq!(scale, 0x3F80); // bf16(1.0)
    assert_eq!(codes[0] as i8, 127);
    assert_eq!(codes[1] as i8, -127);
    assert_eq!(codes[2] as i8, 0);
    assert_eq!(codes[3] as i8, 2);
    assert_eq!(codes[4] as i8, 2);
    assert_eq!(codes[5] as i8, 4);
    assert_eq!(codes[6] as i8, 0);
    assert_eq!(codes[7] as i8, -2);
    assert_eq!(codes[8] as i8, -2);
    assert_eq!(codes[9] as i8, -4);
}

#[test]
fn nonfinite_marks_whole_block_nan_without_leaking() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        // Two blocks of 32: block 0 holds `bad`, block 1 is normal finite values.
        let mut vals = vec![1.0f32; 64];
        vals[17] = bad;
        vals[32] = 127.0;
        let encoded = quantize_f32_to_codec_bytes(&vals, 1, 64).unwrap();
        let s0 = u16::from_le_bytes([encoded[64], encoded[65]]);
        let s1 = u16::from_le_bytes([encoded[66], encoded[67]]);
        assert_eq!(s0, STATE_CODEC_NAN_SCALE, "bad={bad:?}");
        assert_eq!(s1, 0x3F80, "block 1 must remain untouched for bad={bad:?}");
        assert!(encoded[..32].iter().all(|&b| b == 0));
        let decoded = dequantize_codec_bytes_to_f32(&encoded, 1, 64).unwrap();
        assert!(decoded[..32].iter().all(|x| x.is_nan()), "bad={bad:?}");
        assert!(decoded[32..].iter().all(|x| x.is_finite()), "bad={bad:?}");
    }
}

#[test]
fn raw_bytes_encoder_matches_slice_encoder_bit_for_bit() {
    let rows = 4;
    let cols = 128;
    let mut vals = vec![0.0f32; rows * cols];
    for (i, v) in vals.iter_mut().enumerate() {
        let s = if i % 3 == 0 { -1.0 } else { 1.0 };
        *v = s * ((i as f32 * 0.37123).sin() * 12.5);
    }
    vals[10] = f32::NAN;
    vals[200] = f32::NEG_INFINITY;
    let from_slice = quantize_f32_to_codec_bytes(&vals, rows, cols).unwrap();
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let from_bytes = quantize_f32_bytes_to_codec_bytes(&raw, rows, cols).unwrap();
    assert_eq!(from_slice, from_bytes);
}

#[test]
fn round_trip_accuracy_bounded_by_int8_step() {
    let rows = 8;
    let cols = 128;
    let mut vals = vec![0.0f32; rows * cols];
    for (i, v) in vals.iter_mut().enumerate() {
        let x = (i as f32 * 0.137).cos() * 3.5 + (i as f32 * 0.043).sin() * 0.8;
        // Scale blocks differently so per-block scales are exercised.
        let block_scale =
            if (i / 32) % 4 == 0 { 0.01 } else { 1.0 + (i / 32) as f32 * 0.25 };
        *v = x * block_scale;
    }
    let encoded = quantize_f32_to_codec_bytes(&vals, rows, cols).unwrap();
    let decoded = dequantize_codec_bytes_to_f32(&encoded, rows, cols).unwrap();
    for b in 0..(rows * cols / STATE_CODEC_BLOCK) {
        let src = &vals[b * 32..(b + 1) * 32];
        let dst = &decoded[b * 32..(b + 1) * 32];
        let amax = src.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        // Half-step error is ~0.5 * (amax / 127), plus bf16 scale rounding (~0.4%).
        let tol = amax * 0.012 + 1e-6;
        for (&s, &d) in src.iter().zip(dst) {
            assert!(
                (s - d).abs() <= tol,
                "block {b}: src={s} dst={d} diff={} tol={tol}",
                (s - d).abs()
            );
        }
    }
}

#[test]
fn gpu_state_codec_matches_cpu_reference() -> Result<()> {
    let ctx = MetalContext::new()?;
    let layers = 3;
    let rows = 64;
    let cols = 128;
    let mut cpu_inputs = Vec::new();
    let mut state_tensors = Vec::new();
    let mut expected_codes = Vec::new();
    for l in 0..layers {
        let mut vals = vec![0.0f32; rows * cols];
        for (i, v) in vals.iter_mut().enumerate() {
            let phase = (l as f32 + 1.0) * 1.7 + i as f32 * 0.11;
            *v = phase.sin() * (0.05 + (i / 32) as f32 * 0.03);
        }
        if l == 1 {
            vals[33] = f32::NAN;
        }
        if l == 2 {
            vals[0..32].fill(0.0);
        }
        expected_codes
            .extend_from_slice(&quantize_f32_to_codec_bytes(&vals, rows, cols)?);
        let t = Tensor::from_f32(&ctx, &vals, &[rows, cols])?;
        cpu_inputs.push(vals);
        state_tensors.push(t);
    }

    let total_codes = layers * state_codec_layer_bytes(rows, cols);
    let codes_gpu = Tensor::zeros(&ctx, &[total_codes], DType::I8)?;
    let refs: Vec<&Tensor> = state_tensors.iter().collect();
    quantize_f32_ptrs(&ctx, &refs, &codes_gpu, rows, cols)?;
    assert_eq!(codes_gpu.raw_bytes(), expected_codes.as_slice());

    let restored: Vec<Tensor> = (0..layers)
        .map(|_| Tensor::zeros(&ctx, &[rows, cols], DType::F32))
        .collect::<Result<_>>()?;
    let restored_refs: Vec<&Tensor> = restored.iter().collect();
    dequantize_f32_ptrs(&ctx, &codes_gpu, &restored_refs, rows, cols)?;
    for l in 0..layers {
        let layer_bytes = state_codec_layer_bytes(rows, cols);
        let cpu_dec = dequantize_codec_bytes_to_f32(
            &expected_codes[l * layer_bytes..(l + 1) * layer_bytes],
            rows,
            cols,
        )?;
        let gpu_dec = restored[l].to_f32()?;
        for (i, (&c, &g)) in cpu_dec.iter().zip(&gpu_dec).enumerate() {
            if c.is_nan() {
                assert!(g.is_nan(), "layer {l} idx {i}: expected NaN, got {g}");
            } else {
                assert_eq!(
                    c.to_bits(),
                    g.to_bits(),
                    "layer {l} idx {i}: cpu={c} gpu={g}"
                );
            }
        }
    }
    Ok(())
}

/// Every tie between two codes, and the FP32 values right below and above it,
/// under all 128 BF16 mantissas. A division that is off by one ULP puts some
/// of them on the wrong side, so the GPU only agrees with the CPU on these when
/// it does not trust the quotient alone.
#[test]
fn codes_next_to_ties_match_on_gpu_and_cpu() -> Result<()> {
    let mut vals: Vec<f32> = Vec::new();
    for m in 0..128u32 {
        let scale = f32::from_bits((0x3F80 + m) << 16) * 2f32.powi(m as i32 % 21 - 10);
        let near = (0..127).flat_map(|c| {
            let tie = (c as f32 + 0.5) * scale;
            [tie.next_down(), tie, tie.next_up()]
        });
        let near: Vec<f32> = near.flat_map(|v| [v, -v]).collect();
        for part in near.chunks(STATE_CODEC_BLOCK - 1) {
            vals.push(127.0 * scale); // makes `scale` the block's scale
            vals.extend(part);
            vals.resize(vals.len().next_multiple_of(STATE_CODEC_BLOCK), 0.0);
        }
    }
    let cols = 128;
    vals.resize(vals.len().next_multiple_of(cols), 0.0);
    let rows = vals.len() / cols;

    let cpu = quantize_f32_to_codec_bytes(&vals, rows, cols)?;
    let (codes, scales) = cpu.split_at(vals.len());
    for (i, (&v, &code)) in vals.iter().zip(codes).enumerate() {
        let at = i / STATE_CODEC_BLOCK * 2;
        let scale = bf16_bits_to_f32(u16::from_le_bytes([scales[at], scales[at + 1]]));
        // FP64 holds both and separates the quotient from the tie.
        let want = if scale > 0.0 {
            (f64::from(v) / f64::from(scale)).round_ties_even()
        } else {
            0.0
        };
        assert_eq!(f64::from(code as i8), want, "{v:e} / {scale:e}");
    }

    let ctx = MetalContext::new()?;
    let state = Tensor::from_f32(&ctx, &vals, &[rows, cols])?;
    let gpu = Tensor::zeros(&ctx, &[cpu.len()], DType::I8)?;
    quantize_f32_ptrs(&ctx, &[&state], &gpu, rows, cols)?;
    let differ = gpu.raw_bytes().iter().zip(&cpu).filter(|(g, c)| g != c).count();
    assert_eq!(differ, 0, "of {} bytes", cpu.len());
    Ok(())
}
