use super::*;
use crate::ane_hwx::surface_row_stride;
use crate::cpu_ref;

#[test]
fn ane_interop_spirv_built_without_matrix_unit_caps() {
    for name in [
        "ane_pack_f32_to_f16",
        "ane_pack_bf16_to_f16",
        "ane_swiglu_f16",
        "ane_gelu_erf_f16",
        "ane_unpack_f16_to_f32",
        "ane_unpack_add_f16_to_f32",
        "ane_unpack_f16_to_bf16",
    ] {
        let bytes = crate::metal::kernel_spirv(name)
            .unwrap_or_else(|| panic!("missing compiled SPIR-V for {name}"));
        assert!(!bytes.is_empty(), "empty SPIR-V for {name}");
        let needs_mu = crate::metal::spirv_needs_matrix_units(bytes)
            .unwrap_or_else(|e| panic!("invalid SPIR-V for {name}: {e:#}"));
        assert!(
            !needs_mu,
            "kernel {name} declares matrix-unit SPIR-V capability (would fail on M4)"
        );
    }
}

#[test]
fn ane_interop_kernels_match_cpu_ref() {
    let Ok(ctx) = MetalContext::new() else {
        // Headless build host without a Vulkan device: SPIR-V compilation and
        // capability checks above still ran.
        return;
    };

    // Test both non-tile-aligned edge shapes and aligned shapes.
    for &(m, hidden, ff, chunk_m) in
        &[(19usize, 37usize, 29usize, 32usize), (64, 128, 96, 64)]
    {
        let stride_bytes = surface_row_stride(chunk_m);
        let stride_u16 = stride_bytes / 2;

        // 1. Pack F32 -> ANE FP16 surface and unpack back (full + split slices).
        let x: Vec<f32> =
            (0..m * hidden).map(|i| ((i as f32) * 0.17 - 1.3).sin() * 2.5).collect();
        let x_tensor = Tensor::from_f32(&ctx, &x, &[m * hidden]).unwrap();
        let surf_buf = ctx.new_buffer(hidden * stride_bytes).unwrap();
        let rt_tensor = Tensor::zeros(&ctx, &[m * hidden], DType::F32).unwrap();

        let split_a = hidden / 3;
        let split_b = hidden - split_a;
        let slice_a = Tensor::zeros(&ctx, &[m * split_a], DType::F32).unwrap();
        let slice_b = Tensor::zeros(&ctx, &[m * split_b], DType::F32).unwrap();

        let pass = ctx.begin().unwrap();
        pack_f32_to_f16(&ctx, &pass, &x_tensor, &surf_buf, m, hidden, stride_bytes)
            .unwrap();
        unpack_f16_to_f32(
            &ctx,
            &pass,
            &surf_buf,
            stride_bytes,
            0,
            &rt_tensor,
            m,
            hidden,
        )
        .unwrap();
        unpack_f16_to_f32(
            &ctx,
            &pass,
            &surf_buf,
            stride_bytes,
            0,
            &slice_a,
            m,
            split_a,
        )
        .unwrap();
        unpack_f16_to_f32(
            &ctx,
            &pass,
            &surf_buf,
            stride_bytes,
            split_a,
            &slice_b,
            m,
            split_b,
        )
        .unwrap();
        pass.commit_wait().unwrap();

        let ref_packed = cpu_ref::ane_pack_f32_to_f16(&x, m, hidden, stride_u16);
        let ref_rt =
            cpu_ref::ane_unpack_f16_to_f32(&ref_packed, stride_u16, 0, m, hidden);
        let ref_a =
            cpu_ref::ane_unpack_f16_to_f32(&ref_packed, stride_u16, 0, m, split_a);
        let ref_b = cpu_ref::ane_unpack_f16_to_f32(
            &ref_packed,
            stride_u16,
            split_a,
            m,
            split_b,
        );

        cpu_ref::assert_close(&rt_tensor.to_f32().unwrap(), &ref_rt, 1e-4, 1e-3);
        cpu_ref::assert_close(&slice_a.to_f32().unwrap(), &ref_a, 1e-4, 1e-3);
        cpu_ref::assert_close(&slice_b.to_f32().unwrap(), &ref_b, 1e-4, 1e-3);

        // 1b. Fused unpack-accumulate: dst += unpack(surf).
        let seed: Vec<f32> =
            (0..m * hidden).map(|i| ((i as f32) * 0.23 + 0.4).cos() * 1.25).collect();
        let acc_tensor = Tensor::from_f32(&ctx, &seed, &[m * hidden]).unwrap();
        let pass = ctx.begin().unwrap();
        unpack_add_f16_to_f32(
            &ctx,
            &pass,
            &surf_buf,
            stride_bytes,
            0,
            &acc_tensor,
            m,
            hidden,
        )
        .unwrap();
        pass.commit_wait().unwrap();
        let mut ref_acc = seed;
        cpu_ref::ane_unpack_add_f16_to_f32(
            &ref_packed,
            stride_u16,
            0,
            m,
            hidden,
            &mut ref_acc,
        );
        cpu_ref::assert_close(&acc_tensor.to_f32().unwrap(), &ref_acc, 1e-4, 1e-3);

        // 2. Fused [gate; up] SwiGLU directly in ANE FP16 surface layout.
        let gu: Vec<f32> =
            (0..m * 2 * ff).map(|i| ((i as f32) * 0.11 - 0.7).cos() * 1.8).collect();
        let gu_tensor = Tensor::from_f32(&ctx, &gu, &[m * 2 * ff]).unwrap();
        let gu_surf = ctx.new_buffer(2 * ff * stride_bytes).unwrap();
        let down_in_surf = ctx.new_buffer(ff * stride_bytes).unwrap();
        let swiglu_out = Tensor::zeros(&ctx, &[m * ff], DType::F32).unwrap();

        let pass = ctx.begin().unwrap();
        pack_f32_to_f16(&ctx, &pass, &gu_tensor, &gu_surf, m, 2 * ff, stride_bytes)
            .unwrap();
        swiglu_f16(
            &ctx,
            &pass,
            &gu_surf,
            stride_bytes,
            &gu_surf,
            stride_bytes,
            ff,
            &down_in_surf,
            stride_bytes,
            m,
            ff,
        )
        .unwrap();
        unpack_f16_to_f32(
            &ctx,
            &pass,
            &down_in_surf,
            stride_bytes,
            0,
            &swiglu_out,
            m,
            ff,
        )
        .unwrap();
        pass.commit_wait().unwrap();

        let ref_gu = cpu_ref::ane_pack_f32_to_f16(&gu, m, 2 * ff, stride_u16);
        let ref_mid = cpu_ref::ane_swiglu_f16(
            &ref_gu, stride_u16, &ref_gu, stride_u16, ff, m, ff, stride_u16,
        );
        let ref_swiglu = cpu_ref::ane_unpack_f16_to_f32(&ref_mid, stride_u16, 0, m, ff);

        cpu_ref::assert_close(&swiglu_out.to_f32().unwrap(), &ref_swiglu, 3e-3, 3e-3);

        // 3. GELU-ERF directly in ANE FP16 surface layout.
        let gelu_out_surf = ctx.new_buffer(ff * stride_bytes).unwrap();
        let gelu_out = Tensor::zeros(&ctx, &[m * ff], DType::F32).unwrap();
        let pass = ctx.begin().unwrap();
        gelu_erf_f16(
            &ctx,
            &pass,
            &down_in_surf,
            stride_bytes,
            &gelu_out_surf,
            stride_bytes,
            m,
            ff,
        )
        .unwrap();
        unpack_f16_to_f32(
            &ctx,
            &pass,
            &gelu_out_surf,
            stride_bytes,
            0,
            &gelu_out,
            m,
            ff,
        )
        .unwrap();
        pass.commit_wait().unwrap();

        let ref_gelu_surf =
            cpu_ref::ane_gelu_erf_f16(&ref_mid, stride_u16, m, ff, stride_u16);
        let ref_gelu =
            cpu_ref::ane_unpack_f16_to_f32(&ref_gelu_surf, stride_u16, 0, m, ff);
        cpu_ref::assert_close(&gelu_out.to_f32().unwrap(), &ref_gelu, 3e-3, 3e-3);

        // 4. Pack BF16 -> ANE FP16 surface and unpack back (full + split slices),
        //    verifying exact raw FP16 and BF16 bit patterns across finite
        //    outliers, ±Inf, NaN, signed zero, and rounding boundaries.
        let mut x_bf16_bits: Vec<u16> = (0..m * hidden)
            .map(|i| {
                half::bf16::from_f32(((i as f32) * 0.23 - 0.9).sin() * 3.5).to_bits()
            })
            .collect();
        if x_bf16_bits.len() >= 8 {
            // Finite BF16 outliers (clamp to ±65504.0 -> 0x7bff / 0xfbff).
            x_bf16_bits[0] = half::bf16::from_f32(131072.0).to_bits();
            x_bf16_bits[1] = half::bf16::from_f32(-131072.0).to_bits();
            // ±Inf (clamp to ±65504.0 -> 0x7bff / 0xfbff).
            x_bf16_bits[2] = half::bf16::INFINITY.to_bits();
            x_bf16_bits[3] = half::bf16::NEG_INFINITY.to_bits();
            // Quiet NaN (preserved as FP16 NaN, never clamped).
            x_bf16_bits[4] = half::bf16::NAN.to_bits();
            // Signed zero (-0.0 -> 0x8000).
            x_bf16_bits[5] = half::bf16::from_f32(-0.0).to_bits();
            // Exact FP16 max boundary (+65280.0 in BF16) and exact binary fraction.
            x_bf16_bits[6] = half::bf16::from_f32(65280.0).to_bits();
            x_bf16_bits[7] = half::bf16::from_f32(-0.125).to_bits();
        }
        let x_bf16 = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&x_bf16_bits),
            &[m * hidden],
            DType::BF16,
        )
        .unwrap();
        let surf_bf16 = ctx.new_buffer(hidden * stride_bytes).unwrap();
        let rt_bf16 = Tensor::zeros(&ctx, &[m * hidden], DType::BF16).unwrap();
        let slice_bf16_a = Tensor::zeros(&ctx, &[m * split_a], DType::BF16).unwrap();
        let slice_bf16_b = Tensor::zeros(&ctx, &[m * split_b], DType::BF16).unwrap();

        let pass = ctx.begin().unwrap();
        pack_bf16_to_f16(&ctx, &pass, &x_bf16, &surf_bf16, m, hidden, stride_bytes)
            .unwrap();
        unpack_f16_to_bf16(
            &ctx,
            &pass,
            &surf_bf16,
            stride_bytes,
            0,
            &rt_bf16,
            m,
            hidden,
        )
        .unwrap();
        unpack_f16_to_bf16(
            &ctx,
            &pass,
            &surf_bf16,
            stride_bytes,
            0,
            &slice_bf16_a,
            m,
            split_a,
        )
        .unwrap();
        unpack_f16_to_bf16(
            &ctx,
            &pass,
            &surf_bf16,
            stride_bytes,
            split_a,
            &slice_bf16_b,
            m,
            split_b,
        )
        .unwrap();
        pass.commit_wait().unwrap();

        // Verify raw packed FP16 bits directly in the surface buffer.
        let got_surf_u16: &[u16] = bytemuck::cast_slice(unsafe {
            std::slice::from_raw_parts(
                surf_bf16.contents().as_ptr().cast::<u8>(),
                hidden * stride_bytes,
            )
        });
        for r in 0..m {
            for c in 0..hidden {
                let in_f32 =
                    half::bf16::from_bits(x_bf16_bits[r * hidden + c]).to_f32();
                let got_bits = got_surf_u16[c * stride_u16 + r];
                if in_f32.is_nan() {
                    assert!(
                        half::f16::from_bits(got_bits).is_nan(),
                        "expected FP16 NaN at ({r},{c}), got {got_bits:#06x}"
                    );
                } else {
                    let expected_bits =
                        half::f16::from_f32(in_f32.clamp(-65504.0, 65504.0)).to_bits();
                    assert_eq!(
                        got_bits, expected_bits,
                        "FP16 pack bit mismatch at ({r},{c}) for input {in_f32}"
                    );
                }
            }
        }

        // Verify raw unpacked BF16 bits match exact FP16 -> BF16 round-to-nearest-even
        // for full tensor and both split channel slices.
        let check_bf16_bits = |got: &Tensor, ch_off: usize, width: usize| {
            let got_u16: &[u16] = bytemuck::cast_slice(got.raw_bytes());
            for r in 0..m {
                for c in 0..width {
                    let src_bits = got_surf_u16[(ch_off + c) * stride_u16 + r];
                    let src_f16 = half::f16::from_bits(src_bits);
                    let got_bits = got_u16[r * width + c];
                    if src_f16.is_nan() {
                        assert!(
                            half::bf16::from_bits(got_bits).is_nan(),
                            "expected BF16 NaN at ({r},{c}), got {got_bits:#06x}"
                        );
                    } else {
                        let exp_bits = half::bf16::from_f32(src_f16.to_f32()).to_bits();
                        assert_eq!(
                            got_bits, exp_bits,
                            "BF16 unpack bit mismatch at ({r},{c}) ch_off={ch_off}"
                        );
                    }
                }
            }
        };
        check_bf16_bits(&rt_bf16, 0, hidden);
        check_bf16_bits(&slice_bf16_a, 0, split_a);
        check_bf16_bits(&slice_bf16_b, split_a, split_b);
    }
}
