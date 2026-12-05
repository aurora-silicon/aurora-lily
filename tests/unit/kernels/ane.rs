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
        //    including BF16 values outside FP16 range that must clamp to +-65504.
        let mut x_bf16_f32: Vec<f32> = (0..m * hidden)
            .map(|i| {
                half::bf16::from_f32(((i as f32) * 0.23 - 0.9).sin() * 3.5).to_f32()
            })
            .collect();
        if x_bf16_f32.len() >= 4 {
            x_bf16_f32[0] = half::bf16::from_f32(131072.0).to_f32();
            x_bf16_f32[1] = half::bf16::from_f32(-131072.0).to_f32();
        }
        let x_bf16 =
            Tensor::from_f32_as_bf16(&ctx, &x_bf16_f32, &[m * hidden]).unwrap();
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

        let clamped: Vec<f32> =
            x_bf16_f32.iter().map(|&v| v.clamp(-65504.0, 65504.0)).collect();
        let ref_bf16_packed =
            cpu_ref::ane_pack_f32_to_f16(&clamped, m, hidden, stride_u16);
        let ref_bf16_rt: Vec<f32> =
            cpu_ref::ane_unpack_f16_to_f32(&ref_bf16_packed, stride_u16, 0, m, hidden)
                .into_iter()
                .map(|v| half::bf16::from_f32(v).to_f32())
                .collect();
        let ref_bf16_a: Vec<f32> =
            cpu_ref::ane_unpack_f16_to_f32(&ref_bf16_packed, stride_u16, 0, m, split_a)
                .into_iter()
                .map(|v| half::bf16::from_f32(v).to_f32())
                .collect();
        let ref_bf16_b: Vec<f32> = cpu_ref::ane_unpack_f16_to_f32(
            &ref_bf16_packed,
            stride_u16,
            split_a,
            m,
            split_b,
        )
        .into_iter()
        .map(|v| half::bf16::from_f32(v).to_f32())
        .collect();

        cpu_ref::assert_close(&rt_bf16.to_f32().unwrap(), &ref_bf16_rt, 1e-4, 1e-2);
        cpu_ref::assert_close(&slice_bf16_a.to_f32().unwrap(), &ref_bf16_a, 1e-4, 1e-2);
        cpu_ref::assert_close(&slice_bf16_b.to_f32().unwrap(), &ref_bf16_b, 1e-4, 1e-2);
    }
}
