//! Unit tests for Mistral Multimodal Embed preprocessing, CPU references,
//! and Vulkan GPU kernels (checked against `crate::mistral_embed::reference`).

use half::bf16;

use super::config::{Config, TransformKind};
use super::preprocess::{
    IMAGE_MEAN, IMAGE_STD, ImagePreprocessOptions, keep_ratio_target_hw,
    patchify_normalized_bf16, preprocess_rgb, resize_area_f32, sample_frame_indices,
};
use super::reference as refops;
use crate::base64::{decode_base64, encode_base64};
use crate::qwen4exp::image::RgbImage;

fn default_cfg() -> Config {
    serde_json::from_str(r#"{"model_type": "mistral_contrastive"}"#).unwrap()
}

#[test]
fn config_defaults_and_padding() {
    let cfg = default_cfg();
    cfg.validate().unwrap();
    assert_eq!(cfg.grid_unit(), 28);
    assert_eq!(cfg.patch_in_dim(), 588);
    assert_eq!(cfg.patch_in_dim_padded(), 640);
    assert_eq!(cfg.temporal_mlp_dim(), 4096);
}

#[test]
fn keep_ratio_rounds_up_to_grid_unit() {
    // Docstring example from Mistral's `image_transforms.py`:
    // 200x900 at 672 px -> 168x672 (not 140x672).
    assert_eq!(keep_ratio_target_hw(200, 900, 672, 28).unwrap(), (168, 672));
    assert_eq!(keep_ratio_target_hw(900, 200, 672, 28).unwrap(), (672, 168));
    // Square 448 -> 448x448.
    assert_eq!(keep_ratio_target_hw(1000, 1000, 448, 28).unwrap(), (448, 448));
    // 16:9 portrait at 448 -> 448x252.
    assert_eq!(keep_ratio_target_hw(1600, 900, 448, 28).unwrap(), (448, 252));
}

#[test]
fn sample_frame_indices_matches_numpy_linspace() {
    // Matches `video_02.mp4` (103 frames -> 16 frames) in `pytorch_golden.json`.
    assert_eq!(
        sample_frame_indices(103, 16).unwrap(),
        vec![0, 7, 14, 20, 27, 34, 41, 48, 54, 61, 68, 75, 82, 88, 95, 102]
    );
    assert_eq!(sample_frame_indices(5, 1).unwrap(), vec![0]);
    assert_eq!(sample_frame_indices(1, 4).unwrap(), vec![0, 0, 0, 0]);
}

#[test]
fn resize_area_preserves_constant_and_downscales_exact_box() {
    // Constant image stays constant for both downscale and upscale.
    let constant: Vec<f32> = (0..16 * 16).flat_map(|_| [0.25f32, 0.5, 0.75]).collect();
    for (dh, dw) in [(8, 8), (5, 7), (24, 30)] {
        let out = resize_area_f32(&constant, 16, 16, dh, dw);
        assert_eq!(out.len(), dh * dw * 3);
        for px in out.chunks_exact(3) {
            assert!((px[0] - 0.25).abs() < 1e-5);
            assert!((px[1] - 0.50).abs() < 1e-5);
            assert!((px[2] - 0.75).abs() < 1e-5);
        }
    }

    // 2x2 exact box downscale: 4x4 -> 2x2 averages each 2x2 block exactly.
    let mut src = vec![0.0f32; 4 * 4 * 3];
    for y in 0..4 {
        for x in 0..4 {
            let v = (y * 4 + x) as f32;
            let o = (y * 4 + x) * 3;
            src[o] = v;
            src[o + 1] = v * 2.0;
            src[o + 2] = 1.0;
        }
    }
    let out = resize_area_f32(&src, 4, 4, 2, 2);
    // Top-left 2x2 block values: (0, 1, 4, 5) -> mean 2.5.
    assert!((out[0] - 2.5).abs() < 1e-5);
    assert!((out[1] - 5.0).abs() < 1e-5);
    // Bottom-right 2x2 block values: (10, 11, 14, 15) -> mean 12.5.
    assert!((out[3 * 3] - 12.5).abs() < 1e-5);
}

#[test]
fn patchify_layout_and_padding() {
    let cfg = default_cfg();
    let rgb = RgbImage::new(28, 28, vec![128u8; 28 * 28 * 3]).unwrap();
    let opts = ImagePreprocessOptions {
        size: 28,
        transform: TransformKind::Squash,
        use_cv2_resize: true,
        ..Default::default()
    };
    let pre = preprocess_rgb(&rgb, &cfg, &opts).unwrap();
    assert_eq!((pre.grid_h, pre.grid_w), (2, 2));
    assert_eq!(pre.row_width, 640);
    assert_eq!(pre.patches_bf16.len(), 4 * 640);
    let expected_r =
        bf16::from_f32((128.0 / 255.0 - IMAGE_MEAN[0]) / IMAGE_STD[0]).to_bits();
    let expected_g =
        bf16::from_f32((128.0 / 255.0 - IMAGE_MEAN[1]) / IMAGE_STD[1]).to_bits();
    let expected_b =
        bf16::from_f32((128.0 / 255.0 - IMAGE_MEAN[2]) / IMAGE_STD[2]).to_bits();
    assert_eq!(pre.patches_bf16[0], expected_r);
    assert_eq!(pre.patches_bf16[196], expected_g);
    assert_eq!(pre.patches_bf16[392], expected_b);
    // Padding region 588..640 must be exact zero.
    assert!(pre.patches_bf16[588..640].iter().all(|&v| v == 0));

    // Also verify `patchify_normalized_bf16` rejects non-multiples of 28.
    assert!(patchify_normalized_bf16(&vec![0.0; 14 * 14 * 3], 14, 14, &cfg).is_err());
}

#[test]
fn base64_roundtrip_f32() {
    let vals = [0.0f32, 1.0, -0.123456, std::f32::consts::PI, -42.5];
    let encoded = encode_base64(bytemuck::cast_slice(&vals));
    let decoded = decode_base64(&encoded).unwrap();
    assert_eq!(decoded, bytemuck::cast_slice::<f32, u8>(&vals));
}

#[test]
fn reference_patch_merge_unfold_order() {
    // 2x2 grid, d = 3 -> 1 merged token with 12 elements: (d, kh, kw).
    let src = vec![
        1.0, 2.0, 3.0, // (0,0)
        4.0, 5.0, 6.0, // (0,1)
        7.0, 8.0, 9.0, // (1,0)
        10.0, 11.0, 12.0, // (1,1)
    ];
    let unfolded = refops::patch_merge_unfold(&src, 2, 2, 3);
    assert_eq!(
        unfolded,
        vec![
            1.0, 4.0, 7.0, 10.0, // d = 0
            2.0, 5.0, 8.0, 11.0, // d = 1
            3.0, 6.0, 9.0, 12.0, // d = 2
        ]
    );
}

// ---------------------------------------------------------------------------
// GPU kernel tests (run on any machine with a Vulkan/Metal GPU: M5, M4, M1)
// ---------------------------------------------------------------------------

mod gpu_tests {
    use super::*;
    use crate::kernels::mistral_embed as k;
    use crate::metal::MetalContext;
    use crate::tensor::{DType, Tensor};

    fn try_ctx() -> Option<MetalContext> {
        MetalContext::new().ok()
    }

    fn det_vec(len: usize, scale: f32, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                bf16::from_f32(u * scale).to_f32()
            })
            .collect()
    }

    fn to_bf16_tensor(ctx: &MetalContext, data: &[f32], shape: &[usize]) -> Tensor {
        let bits: Vec<u16> =
            data.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        Tensor::from_bytes(ctx, bytemuck::cast_slice(&bits), shape, DType::BF16)
            .unwrap()
    }

    fn from_bf16_tensor(t: &Tensor) -> Vec<f32> {
        let bits: &[u16] = bytemuck::cast_slice(t.contents());
        bits.iter().map(|&b| bf16::from_bits(b).to_f32()).collect()
    }

    fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    }

    #[test]
    fn gpu_norms_and_elementwise_match_cpu_ref() {
        let Some(ctx) = try_ctx() else { return };
        let (rows, h, ff) = (7, 1024, 256);
        let x_f = det_vec(rows * h, 1.5, 1);
        let b_f = det_vec(rows * h, 0.8, 2);
        let w_f = det_vec(h, 1.0, 3);
        let bias_f = det_vec(h, 0.5, 4);
        let gu_f = det_vec(rows * 2 * ff, 1.5, 5);

        let x = to_bf16_tensor(&ctx, &x_f, &[rows, h]);
        let b = to_bf16_tensor(&ctx, &b_f, &[rows, h]);
        let w = to_bf16_tensor(&ctx, &w_f, &[h]);
        let bias = to_bf16_tensor(&ctx, &bias_f, &[h]);
        let dst_rn = Tensor::zeros(&ctx, &[rows, h], DType::BF16).unwrap();
        let dst_ln = Tensor::zeros(&ctx, &[rows, h], DType::BF16).unwrap();
        let gu = to_bf16_tensor(&ctx, &gu_f, &[rows, 2 * ff]);
        let dst_sw = Tensor::zeros(&ctx, &[rows, ff], DType::BF16).unwrap();
        let x_gelu = to_bf16_tensor(&ctx, &x_f, &[rows, h]);

        let pass = ctx.begin().unwrap();
        k::rmsnorm_bf16(&ctx, &pass, &x, &w, &dst_rn, rows, h, 1e-5).unwrap();
        k::layernorm_bf16(&ctx, &pass, &x, &w, &bias, &dst_ln, rows, h, 1e-5).unwrap();
        k::silu_mul_gu_bf16(&ctx, &pass, &gu, &dst_sw, rows, ff).unwrap();
        k::gelu_erf_bf16(&ctx, &pass, &x_gelu, rows * h).unwrap();
        pass.commit_wait().unwrap();

        let ref_rn = refops::rmsnorm(&x_f, &w_f, rows, h, 1e-5);
        let ref_ln = refops::layernorm(&x_f, &w_f, &bias_f, rows, h, 1e-5);
        let ref_sw = refops::silu_mul_gu(&gu_f, rows, ff);
        let ref_ge = refops::gelu_erf(&x_f);

        assert!(max_abs_err(&from_bf16_tensor(&dst_rn), &ref_rn) <= 0.03);
        assert!(max_abs_err(&from_bf16_tensor(&dst_ln), &ref_ln) <= 0.03);
        assert!(max_abs_err(&from_bf16_tensor(&dst_sw), &ref_sw) <= 0.03);
        assert!(max_abs_err(&from_bf16_tensor(&x_gelu), &ref_ge) <= 0.02);

        // Verify fused add_rmsnorm matches add + rmsnorm.
        let x_add = to_bf16_tensor(&ctx, &x_f, &[rows, h]);
        let dst_arn = Tensor::zeros(&ctx, &[rows, h], DType::BF16).unwrap();
        let pass = ctx.begin().unwrap();
        k::add_rmsnorm_bf16(&ctx, &pass, &x_add, &b, &w, &dst_arn, rows, h, 1e-5)
            .unwrap();
        pass.commit_wait().unwrap();
        let sum_f: Vec<f32> =
            x_f.iter().zip(&b_f).map(|(a, c)| refops::q_bf16(a + c)).collect();
        let ref_arn = refops::rmsnorm(&sum_f, &w_f, rows, h, 1e-5);
        assert!(max_abs_err(&from_bf16_tensor(&dst_arn), &ref_arn) <= 0.03);
    }

    #[test]
    fn gpu_ropes_match_cpu_ref() {
        let Some(ctx) = try_ctx() else { return };
        let (rows, h, d) = (12, 256, 128);

        // 1D RoPE
        let mut ref1 = det_vec(rows * 3 * h, 1.0, 10);
        let pos1: Vec<u32> = vec![0, 1, 2, 3, 0, 1, 2, 0, 1, 2, 3, 4];
        let qkv1 = to_bf16_tensor(&ctx, &ref1, &[rows, 3 * h]);
        let pos1_t =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&pos1), &[rows], DType::U32)
                .unwrap();
        let pass = ctx.begin().unwrap();
        k::rope_1d_qkv_bf16(&ctx, &pass, &qkv1, &pos1_t, rows, h, d, 1_000_000.0)
            .unwrap();
        pass.commit_wait().unwrap();
        refops::rope_1d_qkv(&mut ref1, &pos1, rows, h, d, 1_000_000.0);
        assert!(max_abs_err(&from_bf16_tensor(&qkv1), &ref1) <= 0.015);

        // 2D RoPE
        let mut ref2 = det_vec(rows * 3 * h, 1.0, 11);
        let pos2: Vec<u32> =
            (0..rows).flat_map(|r| [(r / 4) as u32, (r % 4) as u32]).collect();
        let qkv2 = to_bf16_tensor(&ctx, &ref2, &[rows, 3 * h]);
        let pos2_t = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&pos2),
            &[2 * rows],
            DType::U32,
        )
        .unwrap();
        let pass = ctx.begin().unwrap();
        k::rope_2d_qkv_bf16(&ctx, &pass, &qkv2, &pos2_t, rows, h, d, 10_000.0).unwrap();
        pass.commit_wait().unwrap();
        refops::rope_2d_qkv(&mut ref2, &pos2, rows, h, d, 10_000.0);
        assert!(max_abs_err(&from_bf16_tensor(&qkv2), &ref2) <= 0.015);

        // 3D temporal RoPE (3 frames x 2x2 grid = 12 tokens)
        let mut ref3 = det_vec(rows * 3 * h, 1.0, 12);
        let qkv3 = to_bf16_tensor(&ctx, &ref3, &[rows, 3 * h]);
        let pass = ctx.begin().unwrap();
        k::rope_3d_qkv_bf16(&ctx, &pass, &qkv3, rows, h, d, 2, 2, 10_000.0).unwrap();
        pass.commit_wait().unwrap();
        refops::rope_3d_qkv(&mut ref3, rows, h, d, 2, 2, 10_000.0);
        assert!(max_abs_err(&from_bf16_tensor(&qkv3), &ref3) <= 0.015);
    }

    #[test]
    fn gpu_linear_all_m_regimes_match_cpu_ref() {
        let Some(ctx) = try_ctx() else { return };
        let (k_dim, n_dim) = (256, 192);
        let w_f = det_vec(n_dim * k_dim, 0.25, 20);
        let bias_f = det_vec(n_dim, 0.5, 21);
        let w = to_bf16_tensor(&ctx, &w_f, &[n_dim, k_dim]);
        let bias = to_bf16_tensor(&ctx, &bias_f, &[n_dim]);

        // Exercise GEMV (1, 5, 8), small SGEMM / NAX (17, 32), large SGEMM / NAX (73).
        for m in [1usize, 5, 8, 17, 32, 73] {
            let a_f = det_vec(m * k_dim, 0.5, 30 + m as u64);
            let a = to_bf16_tensor(&ctx, &a_f, &[m, k_dim]);
            for with_bias in [false, true] {
                let c = Tensor::zeros(&ctx, &[m, n_dim], DType::BF16).unwrap();
                let pass = ctx.begin().unwrap();
                k::linear_bf16(
                    &ctx,
                    &pass,
                    &a,
                    &w,
                    with_bias.then_some(&bias),
                    &c,
                    m,
                    n_dim,
                    k_dim,
                )
                .unwrap();
                pass.commit_wait().unwrap();
                let ref_c = refops::linear(
                    &a_f,
                    &w_f,
                    with_bias.then_some(bias_f.as_slice()),
                    m,
                    n_dim,
                    k_dim,
                );
                let err = max_abs_err(&from_bf16_tensor(&c), &ref_c);
                assert!(err <= 0.06, "linear m={m} bias={with_bias} max_abs_err={err}");
            }
        }
    }

    #[test]
    fn gpu_packed_attention_causal_and_bidirectional_match_cpu_ref() {
        let Some(ctx) = try_ctx() else { return };
        let heads = 4;
        let d = 128;
        let h = heads * d;
        // Three packed variable-length segments (sizes 5, 37, 69 -> total 111).
        let segs = [(0usize, 5usize), (5, 42), (42, 111)];
        let rows = 111;
        let qkv_f = det_vec(rows * 3 * h, 0.4, 50);
        let qkv = to_bf16_tensor(&ctx, &qkv_f, &[rows, 3 * h]);
        let bq = if ctx.matrix_units() { k::ATTN_MU_BQ } else { k::ATTN_SCALAR_BQ };
        let tiles_u32 = k::build_attention_tiles(&segs, bq);
        let num_tiles = tiles_u32.len() / 4;
        let tiles_t = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&tiles_u32),
            &[tiles_u32.len()],
            DType::U32,
        )
        .unwrap();

        for is_causal in [false, true] {
            let out = Tensor::zeros(&ctx, &[rows, h], DType::BF16).unwrap();
            let pass = ctx.begin().unwrap();
            k::attention_d128(
                &ctx, &pass, &qkv, &out, &tiles_t, num_tiles, heads, is_causal,
            )
            .unwrap();
            pass.commit_wait().unwrap();
            let ref_o =
                refops::packed_attention(&qkv_f, &segs, rows, heads, d, is_causal);
            let err = max_abs_err(&from_bf16_tensor(&out), &ref_o);
            assert!(err <= 0.03, "attention is_causal={is_causal} max_abs_err={err}");
        }
    }

    #[test]
    fn gpu_packed_attention_m8_odd_mixed_lengths_and_scalar_parity() {
        let Some(ctx) = try_ctx() else { return };
        let heads = 6;
        let d = 128;
        let h = heads * d;
        // Five mixed-length packed segments with odd lengths straddling BQ=16 and
        // BK=32 boundaries: lengths 1, 7, 17, 72, 65 -> total 162 rows.
        let segs = [(0usize, 1usize), (1, 8), (8, 25), (25, 97), (97, 162)];
        let rows = 162;
        // Wider scale (0.8) to force multiple online softmax running-max updates
        // and O-accumulator rescales across K tiles.
        let qkv_f = det_vec(rows * 3 * h, 0.8, 0xF1_128);
        let qkv = to_bf16_tensor(&ctx, &qkv_f, &[rows, 3 * h]);
        let bq = if ctx.matrix_units() { k::ATTN_MU_BQ } else { k::ATTN_SCALAR_BQ };
        let tiles_u32 = k::build_attention_tiles(&segs, bq);
        let num_tiles = tiles_u32.len() / 4;
        let tiles_t = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&tiles_u32),
            &[tiles_u32.len()],
            DType::U32,
        )
        .unwrap();

        for is_causal in [false, true] {
            let out = Tensor::zeros(&ctx, &[rows, h], DType::BF16).unwrap();
            let pass = ctx.begin().unwrap();
            k::attention_d128(
                &ctx, &pass, &qkv, &out, &tiles_t, num_tiles, heads, is_causal,
            )
            .unwrap();
            pass.commit_wait().unwrap();

            let ref_o =
                refops::packed_attention(&qkv_f, &segs, rows, heads, d, is_causal);
            let got = from_bf16_tensor(&out);
            let err = max_abs_err(&got, &ref_o);
            assert!(
                err <= 0.03,
                "packed m8/mu attention is_causal={is_causal} max_abs_err={err}"
            );

            // Cross-check against the scalar fallback when running non-NAX.
            if !ctx.matrix_units() {
                let out_sc = Tensor::zeros(&ctx, &[rows, h], DType::BF16).unwrap();
                let pass = ctx.begin().unwrap();
                k::attention_d128_scalar(
                    &ctx, &pass, &qkv, &out_sc, &tiles_t, num_tiles, heads, is_causal,
                )
                .unwrap();
                pass.commit_wait().unwrap();
                let sc = from_bf16_tensor(&out_sc);
                let sc_err = max_abs_err(&sc, &ref_o);
                assert!(
                    sc_err <= 0.03,
                    "scalar fallback is_causal={is_causal} max_abs_err={sc_err}"
                );
                let cross = max_abs_err(&got, &sc);
                assert!(
                    cross <= 0.03,
                    "m8 vs scalar is_causal={is_causal} max_abs_err={cross}"
                );
            }
        }
    }

    #[test]
    fn gpu_patch_merge_pool_and_l2_match_cpu_ref() {
        let Some(ctx) = try_ctx() else { return };
        let d = 64;
        let src_f = det_vec(16 * d, 1.0, 60);
        let src = to_bf16_tensor(&ctx, &src_f, &[16, d]);
        let mut meta = Vec::new();
        for mr in 0..2u32 {
            for mc in 0..2u32 {
                meta.extend_from_slice(&[0u32, 4, mr, mc]);
            }
        }
        let meta_t = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&meta),
            &[meta.len()],
            DType::U32,
        )
        .unwrap();
        let unfold = Tensor::zeros(&ctx, &[4, 4 * d], DType::BF16).unwrap();
        let segs_t = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&[0u32, 4]),
            &[2],
            DType::U32,
        )
        .unwrap();
        let amax_t = Tensor::zeros(&ctx, &[1, 4 * d], DType::BF16).unwrap();
        let l2_t = Tensor::zeros(&ctx, &[1, 4 * d], DType::F32).unwrap();

        let pass = ctx.begin().unwrap();
        k::patch_merge_unfold_bf16(&ctx, &pass, &src, &unfold, &meta_t, 4, d).unwrap();
        k::pool_amax_bf16(&ctx, &pass, &unfold, &amax_t, &segs_t, 1, 4 * d).unwrap();
        k::l2_norm_bf16_to_f32(&ctx, &pass, &amax_t, &l2_t, 1, 4 * d, true).unwrap();
        pass.commit_wait().unwrap();

        let ref_u = refops::patch_merge_unfold(&src_f, 4, 4, d);
        let ref_a = refops::pool_amax(&ref_u, &[(0, 4)], 4 * d);
        let ref_l2 = refops::l2_normalize(&ref_a, 1, 4 * d);

        assert_eq!(from_bf16_tensor(&unfold), ref_u);
        assert_eq!(from_bf16_tensor(&amax_t), ref_a);
        assert!(max_abs_err(&l2_t.to_f32().unwrap(), &ref_l2) <= 1e-4);
    }

    #[test]
    fn gpu_linear_q8_all_m_regimes_match_cpu_ref() {
        let Some(ctx) = try_ctx() else { return };
        let k_dim = 160; // tests 64-group + 32-tail as well as multiple 32-groups
        let n_dim = 140;
        let b_f = det_vec(n_dim * k_dim, 0.5, 45);
        let bias_f = det_vec(n_dim, 0.25, 46);
        let bias_t = to_bf16_tensor(&ctx, &bias_f, &[n_dim]);

        // Quantize B into Split Q8_32 and compute dequantized reference weights.
        let k32 = k_dim / 32;
        let mut q_bytes = vec![0u8; n_dim * k_dim];
        let mut s_u16 = vec![0u16; n_dim * k32];
        let mut b_deq = vec![0.0f32; n_dim * k_dim];
        for r in 0..n_dim {
            for g in 0..k32 {
                let base = r * k_dim + g * 32;
                let max_abs =
                    b_f[base..base + 32].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let sc_f16 = half::f16::from_f32(max_abs);
                let sc = sc_f16.to_f32();
                s_u16[r * k32 + g] = sc_f16.to_bits();
                let inv = if sc > 0.0 { 127.0 / sc } else { 0.0 };
                for j in 0..32 {
                    let q = (b_f[base + j] * inv).round().clamp(-127.0, 127.0) as i8;
                    q_bytes[base + j] = q as u8;
                    b_deq[base + j] = (f32::from(q) / 127.0) * sc;
                }
            }
        }
        let q_t =
            Tensor::from_bytes(&ctx, &q_bytes, &[n_dim, k_dim], DType::I8).unwrap();
        let s_t = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&s_u16),
            &[n_dim, k32],
            DType::F16,
        )
        .unwrap();

        for m in [1usize, 5, 8, 17, 65] {
            let a_f = det_vec(m * k_dim, 0.5, 47 + m as u64);
            let a = to_bf16_tensor(&ctx, &a_f, &[m, k_dim]);
            for with_bias in [false, true] {
                let c = Tensor::zeros(&ctx, &[m, n_dim], DType::BF16).unwrap();
                let pass = ctx.begin().unwrap();
                k::linear_q8(
                    &ctx,
                    &pass,
                    &a,
                    &q_t,
                    &s_t,
                    with_bias.then_some(&bias_t),
                    &c,
                    m,
                    n_dim,
                    k_dim,
                )
                .unwrap();
                pass.commit_wait().unwrap();
                let ref_c = refops::linear(
                    &a_f,
                    &b_deq,
                    with_bias.then_some(bias_f.as_slice()),
                    m,
                    n_dim,
                    k_dim,
                );
                let err = max_abs_err(&from_bf16_tensor(&c), &ref_c);
                assert!(
                    err <= 0.06,
                    "linear_q8 m={m} bias={with_bias} max_abs_err={err}"
                );
            }
        }
    }

    /// Quantizes BF16 `b [n, k]` into Split Q8_32 (`q` bytes, `s` f16 bits)
    /// and returns the dequantized weights used as the CPU reference.
    fn quantize_q8_32(
        b_f: &[f32],
        n: usize,
        k: usize,
    ) -> (Vec<u8>, Vec<u16>, Vec<f32>) {
        let k32 = k / 32;
        let mut q_bytes = vec![0u8; n * k];
        let mut s_u16 = vec![0u16; n * k32];
        let mut b_deq = vec![0.0f32; n * k];
        for r in 0..n {
            for g in 0..k32 {
                let base = r * k + g * 32;
                let max_abs =
                    b_f[base..base + 32].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let sc_f16 = half::f16::from_f32(max_abs);
                let sc = sc_f16.to_f32();
                s_u16[r * k32 + g] = sc_f16.to_bits();
                let inv = if sc > 0.0 { 127.0 / sc } else { 0.0 };
                for j in 0..32 {
                    let q = (b_f[base + j] * inv).round().clamp(-127.0, 127.0) as i8;
                    q_bytes[base + j] = q as u8;
                    b_deq[base + j] = (f32::from(q) / 127.0) * sc;
                }
            }
        }
        (q_bytes, s_u16, b_deq)
    }

    fn q8_tensors(
        ctx: &MetalContext,
        b_f: &[f32],
        n: usize,
        k: usize,
    ) -> (Tensor, Tensor, Vec<f32>) {
        let (q_bytes, s_u16, b_deq) = quantize_q8_32(b_f, n, k);
        let q_t = Tensor::from_bytes(ctx, &q_bytes, &[n, k], DType::I8).unwrap();
        let s_t = Tensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&s_u16),
            &[n, k / 32],
            DType::F16,
        )
        .unwrap();
        (q_t, s_t, b_deq)
    }

    #[test]
    fn gpu_linear_q8_r32c_matches_cpu_ref() {
        let Some(ctx) = try_ctx() else { return };
        if !ctx.matrix_units() {
            return;
        }
        // Tile-exact and ragged M/N/K, including N < 32, K % 64 == 32 tails
        // (96, 160, 192) and K = 32 (main loop empty, tail only).
        for (m, n_dim, k_dim) in [
            (9usize, 31usize, 32usize),
            (17, 32, 32),
            (9, 63, 32),
            (17, 65, 96),
            (33, 127, 160),
            (65, 128, 192),
            (66, 140, 256),
            (127, 192, 256),
            (64, 64, 64),
        ] {
            let b_f = det_vec(n_dim * k_dim, 0.5, 1100 + m as u64);
            let bias_f = det_vec(n_dim, 0.25, 1200 + m as u64);
            let bias_t = to_bf16_tensor(&ctx, &bias_f, &[n_dim]);
            let (q_t, s_t, b_deq) = q8_tensors(&ctx, &b_f, n_dim, k_dim);
            let a_f = det_vec(m * k_dim, 0.5, 1300 + m as u64);
            let a = to_bf16_tensor(&ctx, &a_f, &[m, k_dim]);
            for with_bias in [false, true] {
                let c = Tensor::zeros(&ctx, &[m, n_dim], DType::BF16).unwrap();
                let pass = ctx.begin().unwrap();
                k::linear_q8_r32c(
                    &ctx,
                    &pass,
                    &a,
                    &q_t,
                    &s_t,
                    with_bias.then_some(&bias_t),
                    &c,
                    m,
                    n_dim,
                    k_dim,
                )
                .unwrap();
                pass.commit_wait().unwrap();
                let ref_c = refops::linear(
                    &a_f,
                    &b_deq,
                    with_bias.then_some(bias_f.as_slice()),
                    m,
                    n_dim,
                    k_dim,
                );
                let err = max_abs_err(&from_bf16_tensor(&c), &ref_c);
                assert!(
                    err <= 0.06,
                    "linear_q8_r32c m={m} n={n_dim} k={k_dim} bias={with_bias} max_abs_err={err}"
                );
            }
        }
    }

    #[test]
    fn gpu_linear_q8_r32c_nan_propagates() {
        let Some(ctx) = try_ctx() else { return };
        if !ctx.matrix_units() {
            return;
        }
        let (m, n_dim, k_dim) = (17usize, 64usize, 64usize);
        let b_f = det_vec(n_dim * k_dim, 0.5, 1400);
        let (q_t, s_t, b_deq) = q8_tensors(&ctx, &b_f, n_dim, k_dim);
        let mut a_f = det_vec(m * k_dim, 0.5, 1401);
        for v in &mut a_f[..k_dim] {
            *v = f32::NAN;
        }
        let a = to_bf16_tensor(&ctx, &a_f, &[m, k_dim]);
        let c = Tensor::zeros(&ctx, &[m, n_dim], DType::BF16).unwrap();
        let pass = ctx.begin().unwrap();
        k::linear_q8_r32c(&ctx, &pass, &a, &q_t, &s_t, None, &c, m, n_dim, k_dim)
            .unwrap();
        pass.commit_wait().unwrap();
        let out = from_bf16_tensor(&c);
        assert!(
            out[..n_dim].iter().all(|v| v.is_nan()),
            "NaN A row must produce NaN outputs, got {out:?}"
        );
        let ref_c = refops::linear(&a_f, &b_deq, None, m, n_dim, k_dim);
        assert!(
            max_abs_err(&out[n_dim..], &ref_c[n_dim..]) <= 0.06,
            "finite rows must match CPU ref"
        );
    }

    #[test]
    fn linear_q8_r32c_matches_baseline_bitwise() {
        let Some(ctx) = try_ctx() else { return };
        if !ctx.matrix_units() {
            return;
        }
        // Aligned and ragged M/N/K, including N < 32, K = 32 (tail-only),
        // and K % 64 == 32 tails (96, 160).
        for (m, n_dim, k_dim) in [
            (9usize, 31usize, 32usize),
            (17, 65, 96),
            (33, 127, 160),
            (64, 64, 64),
            (65, 128, 192),
            (127, 192, 256),
        ] {
            let b_f = det_vec(n_dim * k_dim, 0.5, 1500 + m as u64);
            let bias_f = det_vec(n_dim, 0.25, 1600 + m as u64);
            let bias_t = to_bf16_tensor(&ctx, &bias_f, &[n_dim]);
            let (q_t, s_t, _) = q8_tensors(&ctx, &b_f, n_dim, k_dim);
            let a_f = det_vec(m * k_dim, 0.5, 1700 + m as u64);
            let a = to_bf16_tensor(&ctx, &a_f, &[m, k_dim]);
            for with_bias in [false, true] {
                let c_r32c = Tensor::zeros(&ctx, &[m, n_dim], DType::BF16).unwrap();
                let c_base = Tensor::zeros(&ctx, &[m, n_dim], DType::BF16).unwrap();
                let bias_opt = with_bias.then_some(&bias_t);
                let pass = ctx.begin().unwrap();
                k::linear_q8(
                    &ctx, &pass, &a, &q_t, &s_t, bias_opt, &c_r32c, m, n_dim, k_dim,
                )
                .unwrap();
                k::linear_q8_baseline(
                    &ctx, &pass, &a, &q_t, &s_t, bias_opt, &c_base, m, n_dim, k_dim,
                )
                .unwrap();
                pass.commit_wait().unwrap();
                let r32c_bits: &[u16] = bytemuck::cast_slice(c_r32c.contents());
                let base_bits: &[u16] = bytemuck::cast_slice(c_base.contents());
                assert_eq!(
                    r32c_bits, base_bits,
                    "linear_q8 (r32c) must match linear_q8_baseline bit-for-bit (m={m} n={n_dim} k={k_dim} bias={with_bias})"
                );
            }
        }
    }

    /// Single-process interleaved ABBA microbenchmark of the 32-row Q8 GEMM
    /// baseline (`linear_q8_baseline`: 64x64 tile, 106:146 Borealis spills)
    /// vs the shipped 64x32-tile spill-free variant (`linear_q8_r32c`).
    /// Each sample batches `reps` dispatches into one pass and times only
    /// `commit_wait`, so every sample is a few ms (well under the watchdog
    /// limit). Reports min and median per variant over 24 rounds in
    /// alternating order.
    #[test]
    #[ignore = "timing only"]
    fn gpu_linear_q8_abba_bench() {
        let Some(ctx) = try_ctx() else { return };
        if !ctx.matrix_units() {
            return;
        }
        let shapes: [(usize, usize, usize, bool); 8] = [
            (256, 4864, 1792, true),  // text FF gate/up
            (256, 5376, 1792, true),  // text QKV
            (1024, 4864, 1792, true), // text FF, large M
            (256, 4096, 1024, true),  // vision FF
            (256, 3072, 1024, false), // vision QKV, non-bias
            (256, 1024, 640, true),   // patch conv
            (64, 4864, 1792, true),   // small M
            (1024, 1792, 4864, true), // text FF down
        ];
        for (m, n_dim, k_dim, with_bias) in shapes {
            let b_f = det_vec(n_dim * k_dim, 0.5, 500 + m as u64);
            let bias_f = det_vec(n_dim, 0.25, 600 + m as u64);
            let bias_t = to_bf16_tensor(&ctx, &bias_f, &[n_dim]);
            let (q_t, s_t, b_deq) = q8_tensors(&ctx, &b_f, n_dim, k_dim);
            let a_f = det_vec(m * k_dim, 0.5, 700 + m as u64);
            let a = to_bf16_tensor(&ctx, &a_f, &[m, k_dim]);
            let c_base = Tensor::zeros(&ctx, &[m, n_dim], DType::BF16).unwrap();
            let c_new = Tensor::zeros(&ctx, &[m, n_dim], DType::BF16).unwrap();
            let bias_opt: Option<&Tensor> =
                if with_bias { Some(&bias_t) } else { None };
            let dispatch = |pass: &crate::metal::ComputePass<'_>, variant: usize| {
                if variant == 0 {
                    k::linear_q8_baseline(
                        &ctx, pass, &a, &q_t, &s_t, bias_opt, &c_base, m, n_dim, k_dim,
                    )
                } else {
                    k::linear_q8_r32c(
                        &ctx, pass, &a, &q_t, &s_t, bias_opt, &c_new, m, n_dim, k_dim,
                    )
                }
                .unwrap()
            };
            // Correctness spot-check of both variants against the CPU ref.
            let ref_c = refops::linear(
                &a_f,
                &b_deq,
                with_bias.then_some(bias_f.as_slice()),
                m,
                n_dim,
                k_dim,
            );
            for variant in 0..2 {
                let pass = ctx.begin().unwrap();
                dispatch(&pass, variant);
                pass.commit_wait().unwrap();
                let out = if variant == 0 { &c_base } else { &c_new };
                let err = max_abs_err(&from_bf16_tensor(out), &ref_c);
                // Bench-only sanity gate: accumulation error grows with K
                // (dedicated correctness tests cover K <= 256 at 0.06).
                assert!(
                    err <= 0.2,
                    "bench setup m={m} n={n_dim} k={k_dim} variant={variant} err={err}"
                );
            }
            let flops = 2.0 * (m as f64) * (n_dim as f64) * (k_dim as f64);
            let reps = ((70_000_000_000.0 / flops).round() as usize).clamp(1, 32);
            let time_variant = |variant: usize| -> f64 {
                let pass = ctx.begin().unwrap();
                for _ in 0..reps {
                    dispatch(&pass, variant);
                }
                let t0 = std::time::Instant::now();
                pass.commit_wait().unwrap();
                t0.elapsed().as_secs_f64() / reps as f64 * 1e6
            };
            let _ = time_variant(0);
            let _ = time_variant(1);
            let mut base_samples: Vec<f64> = Vec::new();
            let mut new_samples: Vec<f64> = Vec::new();
            for round in 0..24 {
                if round % 2 == 0 {
                    base_samples.push(time_variant(0));
                    new_samples.push(time_variant(1));
                } else {
                    new_samples.push(time_variant(1));
                    base_samples.push(time_variant(0));
                }
            }
            let stats = |v: &mut Vec<f64>| -> (f64, f64) {
                let min = v.iter().cloned().fold(f64::INFINITY, f64::min);
                v.sort_by(|x, y| x.partial_cmp(y).unwrap());
                let med = if v.len() % 2 == 1 {
                    v[v.len() / 2]
                } else {
                    0.5 * (v[v.len() / 2 - 1] + v[v.len() / 2])
                };
                (min, med)
            };
            let (base_min, base_med) = stats(&mut base_samples);
            let (new_min, new_med) = stats(&mut new_samples);
            println!(
                "Q8 ABBA m={m} n={n_dim} k={k_dim} bias={with_bias} reps={reps}: baseline min={base_min:.1}us med={base_med:.1}us ({:.1} TFLOP/s med) | r32c min={new_min:.1}us med={new_med:.1}us ({:.1} TFLOP/s med) | min speedup={:.3}x med speedup={:.3}x",
                flops / base_med / 1e6,
                flops / new_med / 1e6,
                base_min / new_min,
                base_med / new_med
            );
        }
    }
}
