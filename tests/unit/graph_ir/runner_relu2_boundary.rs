//! Dispatch boundaries for ungated experts, independent of matrix support.

use super::*;

fn weight(ctx: &MetalContext, cols: usize, rows: usize) -> QWeight {
    let ty = if cols.is_multiple_of(32) { GgmlType::Q8_0 } else { GgmlType::Bf16 };
    // Each row projects the first coordinate, so both signed inputs and
    // post-ReLU outputs have exactly representable INT8 codes.
    let stride = ty.row_bytes(cols).unwrap();
    let mut data = vec![0; rows * stride];
    for row in data.chunks_exact_mut(stride) {
        if ty == GgmlType::Q8_0 {
            row[..2].copy_from_slice(&f16::ONE.to_le_bytes());
            row[2] = 1;
        } else {
            row[..2].copy_from_slice(&bf16::ONE.to_le_bytes());
        }
    }
    QWeight::from_bytes(ctx, &data, ty, cols, rows).unwrap()
}

#[test]
fn relu2_boundary_expert_counts_and_grouped_shapes() {
    let ctx = MetalContext::new().unwrap();
    for experts in [512, 513] {
        let w = weight(&ctx, 64, experts * 64);
        assert_eq!(relu2_gpu_eligible(&w, &w, experts, 32, 64, 64), experts == 512);
        assert!(!relu2_gpu_eligible(&w, &w, experts, 33, 64, 64));
    }
    for (h, ff, cols, grouped) in [
        (32, 64, 64, false),
        (64, 32, 32, false),
        (64, 64, 64, true),
        (64, 64, 128, false),
        (64, 96, 96, false),
        (96, 64, 64, false),
    ] {
        let u = weight(&ctx, h, 2 * ff);
        let d = weight(&ctx, cols, 2 * h);
        assert!(relu2_gpu_eligible(&u, &d, 2, 1, h, ff));
        assert_eq!(relu2_grouped_eligible(&u, &d, 2, ff, false, true), grouped);
        assert!(!relu2_grouped_eligible(&u, &d, 1, ff, false, true));
        assert!(!relu2_grouped_eligible(&u, &d, 2, ff, true, true));
        assert!(!relu2_grouped_eligible(&u, &d, 2, ff, false, false));
    }
}

/// Exercise the runner, including the host fallback outside the router
/// limits. Fresh scratch distinguishes a real grouped dispatch from a
/// numerically equivalent per-slot fallback.
#[test]
fn relu2_boundary_runner_matches_exact_projection() -> Result<()> {
    let ctx = MetalContext::new()?;
    let linear = |w| LinearWeights::Gguf(GgufLinear { parts: vec![w] });
    for (e, k, m, verifying, h, ff, cols) in [
        (512, 32, 1, false, 64, 64, 64),
        (513, 32, 1, false, 64, 64, 64),
        (512, 33, 1, false, 64, 64, 64),
        (2, 1, 2, false, 31, 64, 64),
        (2, 1, 2, false, 32, 64, 64),
        (2, 1, 2, false, 33, 64, 64),
        (2, 1, 2, false, 64, 31, 31),
        (2, 1, 2, false, 64, 32, 32),
        (2, 1, 2, false, 64, 33, 33),
        (2, 1, 2, false, 64, 64, 128),
        (2, 1, 1, false, 64, 64, 64),
        (2, 1, 2, true, 64, 64, 64),
        (2, 1, 2, false, 64, 64, 64),
        (2, 1, 15, false, 64, 64, 64),
        (2, 1, 16, false, 64, 64, 64),
    ] {
        let w = weight(&ctx, h, ff * e);
        let mut bias = vec![0.0; e];
        bias[e - 1] = 1.0;
        let moe = LoadedMoe {
            router: linear(weight(&ctx, h, e)),
            expert_gate: linear(w.clone()),
            expert_up: linear(w),
            expert_down: linear(weight(&ctx, cols, h * e)),
            num_experts: e,
            top_k: k,
            intermediate_size: ff,
            norm_topk_prob: true,
            shared_gate: None,
            shared_up: None,
            shared_down: None,
            shared_expert_gate: None,
            relu2: true,
            router_bias: Some(Tensor::from_f32(&ctx, &bias, &[e])?),
            routed_scale: 1.0,
        };
        let mut cfg = MoeScratchCfg::default();
        cfg.record(&moe, h);
        let ms = MoeScratch::new(&ctx, &cfg, h, m)?;
        let scratch = Tensor::zeros(&ctx, &[m * h], DType::F32)?;
        let f32_scratch = Tensor::zeros(&ctx, &[m * h], DType::F32)?;
        let x: Vec<_> = (0..m * h)
            .map(|i| if (i / h).is_multiple_of(2) { 1.0 } else { -1.0 })
            .collect();
        let inp = Tensor::from_f32_as_bf16(&ctx, &x, &[m, h])?;
        let out = Tensor::zeros(&ctx, &[m, h], DType::BF16)?;
        let mut pass = None;
        run_relu2_moe_block(
            &ctx,
            &mut pass,
            &moe,
            &inp,
            &out,
            m,
            h,
            &scratch,
            &f32_scratch,
            &ms,
            verifying,
        )?;
        flush_pass(&mut pass)?;
        let expected: Vec<_> = x.iter().map(|v| v.max(0.0)).collect();
        assert_eq!(out.to_f32()?, expected, "e={e} k={k} m={m}");
        let gpu = e <= 512 && k <= 32 && h.is_multiple_of(32) && ff.is_multiple_of(32);
        assert_eq!(ms.topk_idx.to_u32()?[0], if gpu { (e - 1) as u32 } else { 0 });
        if let Some(sc) = ms.gguf_group(cols, h) {
            let grouped = gpu
                && h == 64
                && ff == 64
                && cols == ff
                && m > 1
                && !verifying
                && ctx.matrix_units()
                && crate::kernels::linear::env_flag_default_on("LILY_RELU2_GROUPED");
            assert_eq!(sc.tile_count.to_u32()?[0] > 0, grouped);
            #[cfg(target_os = "linux")]
            if grouped {
                // INT8 stores full-scale positive codes; bfloat 1.0 is 0x3f80.
                let int8 =
                    m >= 16 && ctx.matrix16_int8() && qwen_gguf::i8_moe_enabled(&ctx);
                assert_eq!(sc.act.raw_bytes()[0] == 127, int8);
            }
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn relu2_boundary_int8_rows_capacity_and_alignment() {
    let ctx = MetalContext::new().unwrap();
    let w = weight(&ctx, 64, 128);
    let mut sc = qwen_gguf::MoeGroupScratch::new(&ctx, 32, 2, 64, 64).unwrap();
    let bytes = |m| qwen_gguf::moe_grouped_i8_x_bytes_for(m, 64, w.ty).unwrap();
    let buf = Tensor::zeros(&ctx, &[bytes(16) + 8], DType::I8).unwrap();
    let x = buf.view(8, &[bytes(16)]).unwrap();
    assert!(!relu2_i8_eligible(&w, &w, 15, &sc, &x, || true));
    assert!(relu2_i8_eligible(&w, &w, 16, &sc, &x, || true));
    assert!(!relu2_i8_eligible(&w, &w, 16, &sc, &x, || false));
    for (off, size) in [(0, bytes(16) - 1), (4, bytes(16))] {
        let bad = buf.view(off, &[size]).unwrap();
        assert!(!relu2_i8_eligible(&w, &w, 16, &sc, &bad, || true));
    }
    // Metadata starts after the full pair capacity, not the live row count.
    sc.act = sc.act.view(0, &[bytes(32) / 2]).unwrap();
    assert!(relu2_i8_eligible(&w, &w, 16, &sc, &x, || true));
    sc.act = sc.act.view(0, &[bytes(32) / 2 - 1]).unwrap();
    assert!(!relu2_i8_eligible(&w, &w, 16, &sc, &x, || true));
}
