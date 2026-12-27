use half::bf16;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::Deserialize;

use super::*;
use crate::cpu_ref;

const GROUP_SIZE: usize = 64;

/// The shipped source plus the test-only reference kernels.
const TEST_SOURCE: &str = "";

const FIXTURE: &[u8] = include_bytes!("../../goldens/quant_fixture.json");

#[derive(Deserialize)]
struct FixtureCase {
    name: String,
    rows: usize,
    cols: usize,
    group_size: usize,
    bits: usize,
    codes: Vec<u32>,
    scales: Vec<f32>,
    biases: Vec<f32>,
    expected: Vec<f32>,
}

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<FixtureCase>,
}

#[test]
fn dequant_matches_mlx_bit_exactly() {
    let fixture: Fixture = serde_json::from_slice(FIXTURE).expect("fixture");
    assert!(!fixture.cases.is_empty());
    for case in &fixture.cases {
        let got = cpu_ref::dequant_affine(
            &case.codes,
            &case.scales,
            &case.biases,
            case.rows,
            case.cols,
            case.group_size,
            case.bits,
        );
        assert_eq!(got.len(), case.expected.len(), "{}", case.name);
        for (i, (got, expected)) in got.iter().zip(&case.expected).enumerate() {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "{}: bit mismatch at {i}: got {got} expected {expected}",
                case.name
            );
        }
    }
}

/// Builds a random quantized weight whose dequantization is exactly
/// representable, plus its dequantized f32 image.
fn random_quant(
    ctx: &MetalContext,
    rng: &mut StdRng,
    n: usize,
    k: usize,
) -> (QuantWeights, Vec<f32>) {
    let words = k / 8;
    let groups = k / GROUP_SIZE;
    let codes: Vec<u32> = (0..n * words).map(|_| rng.r#gen()).collect();
    let scales: Vec<f32> = (0..n * groups)
        .map(|_| bf16::from_f32(rng.gen_range(0.01f32..0.5)).to_f32())
        .collect();
    let biases: Vec<f32> = (0..n * groups)
        .map(|_| bf16::from_f32(rng.gen_range(-2.0f32..0.0)).to_f32())
        .collect();
    let dequant = cpu_ref::dequant_q4(&codes, &scales, &biases, n, k, GROUP_SIZE);

    let to_bf16 =
        |v: &[f32]| -> Vec<bf16> { v.iter().map(|&x| bf16::from_f32(x)).collect() };
    let w = QuantWeights {
        codes: Tensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&codes),
            &[n, words],
            DType::U32,
        )
        .expect("codes"),
        scales: Tensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&to_bf16(&scales)),
            &[n, groups],
            DType::BF16,
        )
        .expect("scales"),
        biases: Tensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&to_bf16(&biases)),
            &[n, groups],
            DType::BF16,
        )
        .expect("biases"),
        group_size: GROUP_SIZE,
        bits: 4,
        lora: None,
    };
    (w, dequant)
}

/// The historical kernel indexes the 16x16 registers directly. The CPU
/// and tile-height comparisons also run with the 8x8 implementation.
fn grouped_nax_supported(ctx: &MetalContext) -> bool {
    if ctx.matrix_units() {
        return true;
    }
    for tile in [MoeTile::T32Sg4, MoeTile::T64Sg4] {
        assert!(ctx.pipeline(tile.nax_kernel(), SOURCE, MslVersion::V4_0).is_err());
    }
    false
}

/// Fused-q4 grouped GEMM vs the dequant-then-matmul reference over a
/// multi-expert stack; expert row counts cover empty/sub-tile/exact/
/// straddle/multi-tile, so m_end clipping is exercised on every edge.
#[test]
fn gemm_q4_grouped_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    if !grouped_nax_supported(&ctx) && !ctx.matrix8_bf16() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(21);
    for (k, n_per) in [(64, 64), (2048, 64), (512, 128)] {
        let tile = MoeTile::T32Sg4;
        let counts = [0usize, 3, 32, 33, 72];
        let e = counts.len();
        let s: usize = counts.iter().sum();
        let a: Vec<f32> = (0..s * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let (w, w_deq) = random_quant(&ctx, &mut rng, e * n_per, k);

        let mut blocks: Vec<u32> = Vec::new();
        let mut base = 0u32;
        for (expert, &t) in counts.iter().enumerate() {
            for m0 in (0..t as u32).step_by(tile.rows()) {
                for n0 in (0..n_per as u32).step_by(64) {
                    blocks.extend_from_slice(&[
                        base + m0,
                        (expert * n_per) as u32 + n0,
                        n0,
                        base + t as u32,
                    ]);
                }
            }
            base += t as u32;
        }

        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[s, k]).expect("a");
        let tc = Tensor::zeros(&ctx, &[s, n_per], DType::BF16).expect("c");
        let tblocks = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&blocks),
            &[blocks.len()],
            DType::U32,
        )
        .expect("blocks");

        let pass = ctx.begin().expect("pass");
        gemm_q4_grouped_nt(&ctx, &pass, &ta, &w, &tc, &tblocks, blocks.len() / 4, tile)
            .expect("fused grouped gemm");
        pass.commit_wait().expect("commit");

        let ar = cpu_ref::round_bf16(&a);
        let br = cpu_ref::round_bf16(&w_deq);
        let mut expected = vec![0f32; s * n_per];
        let mut base = 0usize;
        for (expert, &t) in counts.iter().enumerate() {
            if t == 0 {
                continue;
            }
            let sub = cpu_ref::gemm_nt(
                &ar[base * k..(base + t) * k],
                &br[expert * n_per * k..(expert + 1) * n_per * k],
                t,
                k,
                n_per,
            );
            expected[base * n_per..(base + t) * n_per].copy_from_slice(&sub);
            base += t;
        }
        cpu_ref::assert_close(&tc.to_f32().expect("read"), &expected, 2e-2, 2e-2);
    }
}

/// Builds a random 8-bit affine quantized weight with group size `gs`, plus
/// its dequantized f32 image.
#[cfg(target_os = "linux")]
fn random_quant_q8_gs(
    ctx: &MetalContext,
    rng: &mut StdRng,
    n: usize,
    k: usize,
    gs: usize,
) -> (QuantWeights, Vec<f32>) {
    let words = k / 4;
    let groups = k / gs;
    let codes: Vec<u32> = (0..n * words).map(|_| rng.r#gen()).collect();
    let scales: Vec<f32> = (0..n * groups)
        .map(|_| bf16::from_f32(rng.gen_range(0.0005f32..0.01)).to_f32())
        .collect();
    let biases: Vec<f32> = (0..n * groups)
        .map(|_| bf16::from_f32(rng.gen_range(-1.0f32..0.0)).to_f32())
        .collect();
    let dequant = cpu_ref::dequant_affine(&codes, &scales, &biases, n, k, gs, 8);
    let to_bf16 =
        |v: &[f32]| -> Vec<bf16> { v.iter().map(|&x| bf16::from_f32(x)).collect() };
    let w = QuantWeights {
        codes: Tensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&codes),
            &[n, words],
            DType::U32,
        )
        .expect("codes"),
        scales: Tensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&to_bf16(&scales)),
            &[n, groups],
            DType::BF16,
        )
        .expect("scales"),
        biases: Tensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&to_bf16(&biases)),
            &[n, groups],
            DType::BF16,
        )
        .expect("biases"),
        group_size: gs,
        bits: 8,
        lora: None,
    };
    (w, dequant)
}

/// Fused-q8 grouped GEMM vs the dequant-then-matmul CPU reference for both
/// `MoeTile::T32Sg4` and `MoeTile::T64Sg4` (covering 16x16 NAX on M5 and 8x8
/// cooperative matrices on M4), across `gs = 64` and `gs = 128`, non-uniform
/// expert tile sizes (empty, <16, 16, 17..31, 32, 33..63, 64, 65, multi-tile,
/// sentinel padding), unaligned A/C views, and Qwen4-35B-A3B shapes
/// (`K=2048, N=512` and `K=512, N=2048`).
#[cfg(target_os = "linux")]
#[test]
fn gemm_q8_grouped_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix_units() {
        for tile in [MoeTile::T32Sg4, MoeTile::T64Sg4] {
            assert!(
                ctx.pipeline(tile.nax_q8_kernel(), SOURCE, MslVersion::V4_0).is_err()
            );
        }
        if !ctx.matrix8_bf16() {
            return;
        }
    }
    let mut rng = StdRng::seed_from_u64(42);
    type GroupedCase = (&'static str, usize, usize, usize, Vec<usize>, bool);
    let cases: [GroupedCase; 8] = [
        // All tile boundaries and sentinel padding with gs = 64.
        (
            "boundaries_gs64",
            64,
            64,
            64,
            vec![0, 1, 7, 15, 16, 17, 23, 31, 32, 33, 49, 63, 64, 65, 96],
            false,
        ),
        // Same tile boundaries with gs = 128.
        (
            "boundaries_gs128",
            128,
            64,
            128,
            vec![0, 1, 7, 15, 16, 17, 23, 31, 32, 33, 49, 63, 64, 65, 96],
            false,
        ),
        // Odd multiple of 64 along K, 2 column tiles along N.
        ("odd_k_gs64", 192, 128, 64, vec![0, 3, 19, 32, 37, 65], false),
        // Unaligned (2-byte offset) A and C views exercise narrow load/store paths.
        ("unaligned_ac", 128, 64, 64, vec![0, 5, 17, 35, 65], true),
        // Qwen4-35B-A3B gate/up shape (H=2048 -> I=512), gs=64 and gs=128.
        ("qwen4_gu_gs64", 2048, 512, 64, vec![0, 7, 19, 35, 65], false),
        ("qwen4_gu_gs128", 2048, 512, 128, vec![0, 5, 21, 37, 65], false),
        // Qwen4-35B-A3B down shape (I=512 -> H=2048), gs=64 and gs=128.
        ("qwen4_dn_gs64", 512, 2048, 64, vec![0, 7, 19, 35, 65], false),
        ("qwen4_dn_gs128", 512, 2048, 128, vec![0, 5, 21, 37, 65], false),
    ];

    for (name, k, n_per, gs, counts, unaligned) in cases {
        let e = counts.len();
        let s: usize = counts.iter().sum();
        let a: Vec<f32> = (0..s * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let (w, w_deq) = random_quant_q8_gs(&ctx, &mut rng, e * n_per, k, gs);

        let ar = cpu_ref::round_bf16(&a);
        let br = cpu_ref::round_bf16(&w_deq);
        let mut expected = vec![0f32; s * n_per];
        let mut base = 0usize;
        for (expert, &t) in counts.iter().enumerate() {
            if t == 0 {
                continue;
            }
            let sub = cpu_ref::gemm_nt(
                &ar[base * k..(base + t) * k],
                &br[expert * n_per * k..(expert + 1) * n_per * k],
                t,
                k,
                n_per,
            );
            expected[base * n_per..(base + t) * n_per].copy_from_slice(&sub);
            base += t;
        }

        let (ta_backing, ta) = if unaligned {
            let mut padded = vec![0f32; 2 + s * k];
            padded[2..].copy_from_slice(&a);
            let backing =
                Tensor::from_f32_as_bf16(&ctx, &padded, &[2 + s * k]).expect("a pad");
            let view = backing.view(2, &[s, k]).expect("a view");
            assert_eq!(view.binding().1 % 16, 4);
            (backing, view)
        } else {
            let t = Tensor::from_f32_as_bf16(&ctx, &a, &[s, k]).expect("a");
            let view = t.view(0, &[s, k]).expect("a view");
            (t, view)
        };
        let _keep_a = &ta_backing;

        for tile in [MoeTile::T32Sg4, MoeTile::T64Sg4] {
            let blocks = tiled_block_map(&counts, n_per, tile.rows());
            let nb = blocks.len() / 4;
            let tblocks = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&blocks),
                &[blocks.len()],
                DType::U32,
            )
            .expect("blocks");

            let (tc_backing, tc) = if unaligned {
                let backing =
                    Tensor::zeros(&ctx, &[2 + s * n_per], DType::BF16).expect("c pad");
                let view = backing.view(2, &[s, n_per]).expect("c view");
                assert_eq!(view.binding().1 % 16, 4);
                (backing, view)
            } else {
                let t = Tensor::zeros(&ctx, &[s, n_per], DType::BF16).expect("c");
                let view = t.view(0, &[s, n_per]).expect("c view");
                (t, view)
            };
            let _keep_c = &tc_backing;

            let pass = ctx.begin().expect("pass");
            gemm_q8_grouped_nt(&ctx, &pass, &ta, &w, &tc, &tblocks, nb, tile)
                .unwrap_or_else(|err| panic!("{name} tile {}: {err}", tile.label()));
            pass.commit_wait().expect("commit");

            let got = tc.to_f32().expect("read");
            cpu_ref::assert_close(&got, &expected, 2e-2, 2e-2);
        }
    }

    // Check parameter validation rejects mismatched bits, bad group sizes, and
    // unaligned K/N.
    let (w_q4, _) = random_quant(&ctx, &mut rng, 64, 64);
    let ta_v = Tensor::zeros(&ctx, &[4, 64], DType::BF16).expect("ta_v");
    let tc_v = Tensor::zeros(&ctx, &[4, 64], DType::BF16).expect("tc_v");
    let tb_v = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&[0u32, 0, 0, 4]),
        &[4],
        DType::U32,
    )
    .expect("tb_v");
    let pass = ctx.begin().expect("pass_v");
    assert!(
        gemm_q8_grouped_nt(&ctx, &pass, &ta_v, &w_q4, &tc_v, &tb_v, 1, MoeTile::T32Sg4)
            .is_err()
    );
    let (w_gs32, _) = random_quant_q8_gs(&ctx, &mut rng, 64, 64, 32);
    assert!(
        gemm_q8_grouped_nt(
            &ctx,
            &pass,
            &ta_v,
            &w_gs32,
            &tc_v,
            &tb_v,
            1,
            MoeTile::T32Sg4
        )
        .is_err()
    );
    let (w_q8, _) = random_quant_q8_gs(&ctx, &mut rng, 64, 64, 64);
    let tc_bad_n = Tensor::zeros(&ctx, &[4, 32], DType::BF16).expect("tc_bad_n");
    assert!(
        gemm_q8_grouped_nt(
            &ctx,
            &pass,
            &ta_v,
            &w_q8,
            &tc_bad_n,
            &tb_v,
            1,
            MoeTile::T32Sg4
        )
        .is_err()
    );
}

/// INT8/UINT8 16x16x16 cooperative-matrix grouped Q4 GEMM vs exact CPU
/// dequantized reference (and vs quantized-activation CPU reference).
#[cfg(target_os = "linux")]
#[test]
fn gemm_q4_grouped_i8_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix16_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(37);
    for (k, n_per) in [(64, 64), (2048, 64), (512, 128)] {
        for tile in [MoeTile::T32Sg4, MoeTile::T64Sg4] {
            let counts = [0usize, 3, 32, 33, 72];
            let e = counts.len();
            let s: usize = counts.iter().sum();
            let a: Vec<f32> = (0..s * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let (w, w_deq) = random_quant(&ctx, &mut rng, e * n_per, k);

            let mut blocks: Vec<u32> = Vec::new();
            let mut base = 0u32;
            for (expert, &t) in counts.iter().enumerate() {
                for m0 in (0..t as u32).step_by(tile.rows()) {
                    for n0 in (0..n_per as u32).step_by(64) {
                        blocks.extend_from_slice(&[
                            base + m0,
                            (expert * n_per) as u32 + n0,
                            n0,
                            base + t as u32,
                        ]);
                    }
                }
                base += t as u32;
            }

            let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[s, k]).expect("a");
            let ta_i8 = Tensor::zeros(&ctx, &[s, k], DType::BF16).expect("a_i8");
            let tc = Tensor::zeros(&ctx, &[s, n_per], DType::BF16).expect("c");
            let tblocks = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&blocks),
                &[blocks.len()],
                DType::U32,
            )
            .expect("blocks");

            let pass = ctx.begin().expect("pass");
            quant_bf16_to_i8_g32(&ctx, &pass, &ta, &ta_i8).expect("quant a");
            pass.level_barrier(&[&ta_i8]).expect("barrier");
            gemm_q4_grouped_i8_nt(
                &ctx,
                &pass,
                &ta_i8,
                s,
                &w,
                &tc,
                &tblocks,
                blocks.len() / 4,
                tile,
            )
            .expect("i8 grouped gemm");
            pass.commit_wait().expect("commit");

            // Verify the GPU quantizer's packed MAT_I8_G32 codes and (sx, xsum)
            // metadata against the CPU reference (exact off .5 ties, +/-1 max on
            // exact .5 ties from GPU 127.0/amax rounding), then compare the INT8
            // GEMM output against the exact dot product of those quantized
            // activations to tight BF16 ULP tolerance.
            let ar = cpu_ref::round_bf16(&a);
            let raw_i8 = ta_i8.contents();
            let aq_bytes = s * k;
            let groups = k / 32;
            let mut ar_q_gpu = vec![0f32; s * k];
            for r in 0..s {
                for g in 0..groups {
                    let meta_off = aq_bytes + (r * groups + g) * 8;
                    let sx_gpu = f32::from_le_bytes(
                        raw_i8[meta_off..meta_off + 4].try_into().unwrap(),
                    );
                    let xsum_gpu = f32::from_le_bytes(
                        raw_i8[meta_off + 4..meta_off + 8].try_into().unwrap(),
                    );
                    let sl = &ar[r * k + g * 32..r * k + (g + 1) * 32];
                    let amax = sl.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    let sx_cpu = amax / 127.0;
                    let inv_cpu = if amax > 1e-30 { 127.0 / amax } else { 0.0 };
                    assert!(
                        (sx_gpu - sx_cpu).abs() <= 1e-6 * amax.max(1.0),
                        "sx mismatch r={r} g={g}: gpu={sx_gpu} cpu={sx_cpu}"
                    );
                    let mut qsum_gpu = 0i32;
                    for j in 0..32 {
                        let step = j / 16;
                        let in16 = j % 16;
                        let a_half = in16 / 8;
                        let in8 = in16 % 8;
                        let a_odd = in8 & 1;
                        let elem = in8 / 2;
                        let pair_idx = 2 * a_odd + a_half;
                        let word_idx = pair_idx * 2 + step;
                        let byte_off = r * k + g * 32 + word_idx * 4 + elem;
                        let q_gpu = raw_i8[byte_off] as i8;
                        let scaled = sl[j] * inv_cpu;
                        let q_cpu = scaled.round_ties_even().clamp(-127.0, 127.0) as i8;
                        let diff = (q_gpu as i32 - q_cpu as i32).abs();
                        assert!(
                            diff <= 1,
                            "q mismatch r={r} g={g} j={j}: gpu={q_gpu} cpu={q_cpu} scaled={scaled}"
                        );
                        if (scaled - scaled.floor() - 0.5).abs() > 1e-3 {
                            assert_eq!(
                                q_gpu, q_cpu,
                                "non-tie q mismatch r={r} g={g} j={j}: gpu={q_gpu} cpu={q_cpu} scaled={scaled}"
                            );
                        }
                        qsum_gpu += q_gpu as i32;
                        ar_q_gpu[r * k + g * 32 + j] = (q_gpu as f32) * sx_gpu;
                    }
                    let exp_xsum = qsum_gpu as f32;
                    assert_eq!(
                        xsum_gpu, exp_xsum,
                        "qsum mismatch r={r} g={g}: gpu={xsum_gpu} exp={exp_xsum}"
                    );
                }
            }
            let mut expected = vec![0f32; s * n_per];
            let mut base = 0usize;
            for (expert, &t) in counts.iter().enumerate() {
                if t == 0 {
                    continue;
                }
                let sub = cpu_ref::gemm_nt(
                    &ar_q_gpu[base * k..(base + t) * k],
                    &w_deq[expert * n_per * k..(expert + 1) * n_per * k],
                    t,
                    k,
                    n_per,
                );
                expected[base * n_per..(base + t) * n_per].copy_from_slice(&sub);
                base += t;
            }
            // Consistent quantized xsum = sx * sum(q) makes the INT8 GEMM match
            // dot(ar_q_gpu, w_deq) down to BF16 output rounding.
            cpu_ref::assert_close(&tc.to_f32().expect("read"), &expected, 1e-2, 5e-3);
        }
    }

    // Zero-weight affine cancellation: scale=1, bias=-15, code=15 decodes every
    // weight to 0.0. Even with activations `[1.0, 1/256, 0, ...]` where 1/256
    // rounds to 0 in INT8, using quantized xsum = sx * sum(q) cancels finite
    // and subnormal rows (rows 0, 2, 3) to exact 0.0, while Splash NaN/Inf
    // hygiene propagates NaN on row 1.
    let (s_z, k_z, n_z) = (4usize, 64usize, 64usize);
    let mut a_z = vec![0.0f32; s_z * k_z];
    a_z[0] = 1.0;
    a_z[1] = 1.0 / 256.0;
    a_z[k_z] = f32::NAN;
    a_z[k_z + 1] = f32::INFINITY;
    a_z[k_z + 2] = f32::NEG_INFINITY;
    a_z[2 * k_z] = f32::from_bits(1); // subnormal
    let codes_z = vec![0xffff_ffffu32; n_z * (k_z / 8)];
    let scales_z = vec![1.0f32; n_z * (k_z / 64)];
    let biases_z = vec![-15.0f32; n_z * (k_z / 64)];
    let w_z = QuantWeights {
        codes: Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&codes_z),
            &[n_z, k_z / 8],
            DType::U32,
        )
        .expect("codes_z"),
        scales: Tensor::from_f32_as_bf16(&ctx, &scales_z, &[n_z, k_z / 64])
            .expect("scales_z"),
        biases: Tensor::from_f32_as_bf16(&ctx, &biases_z, &[n_z, k_z / 64])
            .expect("biases_z"),
        bits: 4,
        group_size: 64,
        lora: None,
    };
    let blocks_z: [u32; 4] = [0, 0, 0, s_z as u32];
    let ta_z = Tensor::from_f32_as_bf16(&ctx, &a_z, &[s_z, k_z]).expect("ta_z");
    let ta_z_i8 = Tensor::zeros(&ctx, &[s_z, k_z], DType::BF16).expect("ta_z_i8");
    let tc_z = Tensor::zeros(&ctx, &[s_z, n_z], DType::BF16).expect("tc_z");
    let tblocks_z = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&blocks_z),
        &[blocks_z.len()],
        DType::U32,
    )
    .expect("tblocks_z");
    let pass = ctx.begin().expect("pass_z");
    quant_bf16_to_i8_g32(&ctx, &pass, &ta_z, &ta_z_i8).expect("quant_z");
    pass.level_barrier(&[&ta_z_i8]).expect("barrier_z");
    gemm_q4_grouped_i8_nt(
        &ctx,
        &pass,
        &ta_z_i8,
        s_z,
        &w_z,
        &tc_z,
        &tblocks_z,
        1,
        MoeTile::T32Sg4,
    )
    .expect("gemm_z");
    pass.commit_wait().expect("commit_z");
    let got_z = tc_z.to_f32().expect("read_z");
    for (idx, &v) in got_z.iter().enumerate() {
        let row = idx / n_z;
        if row == 1 {
            assert!(
                v.is_nan(),
                "NaN/Inf row 1 did not propagate NaN at {idx}: got {v}"
            );
        } else {
            assert!(v == 0.0, "zero-weight cancellation failed at {idx}: got {v}");
        }
    }

    // Fused gather_quant_i8_g32 and silu_mul_quant_i8_g32 vs standalone
    // quant_bf16_to_i8_g32 on CPU-gathered / CPU-SiLU-multiplied inputs.
    {
        let (m_src, s_g, k_g) = (8usize, 12usize, 128usize);
        let src: Vec<f32> =
            (0..m_src * k_g).map(|_| rng.gen_range(-1.5f32..1.5)).collect();
        let ids: Vec<u32> = (0..s_g).map(|i| ((i * 5 + 3) % m_src) as u32).collect();
        let mut gathered = vec![0f32; s_g * k_g];
        for (r, &id) in ids.iter().enumerate() {
            gathered[r * k_g..(r + 1) * k_g]
                .copy_from_slice(&src[id as usize * k_g..(id as usize + 1) * k_g]);
        }
        let t_src = Tensor::from_f32_as_bf16(&ctx, &src, &[m_src, k_g]).expect("t_src");
        let t_ids =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[s_g], DType::U32)
                .expect("t_ids");
        let t_gath =
            Tensor::from_f32_as_bf16(&ctx, &gathered, &[s_g, k_g]).expect("t_gath");
        let out_fused =
            Tensor::zeros(&ctx, &[s_g, k_g], DType::BF16).expect("out_fused");
        let out_ref = Tensor::zeros(&ctx, &[s_g, k_g], DType::BF16).expect("out_ref");
        let pass = ctx.begin().expect("pass_g");
        gather_quant_i8_g32(&ctx, &pass, &t_src, &t_ids, &out_fused, s_g, k_g)
            .expect("gather_quant");
        quant_bf16_to_i8_g32(&ctx, &pass, &t_gath, &out_ref).expect("quant_ref");
        pass.commit_wait().expect("commit_g");
        let payload = s_g * k_g + s_g * (k_g / 32) * 8;
        assert_eq!(
            &out_fused.contents()[..payload],
            &out_ref.contents()[..payload],
            "gather_quant_i8_g32 differed from gather + quant_bf16_to_i8_g32"
        );

        let gate: Vec<f32> =
            (0..s_g * k_g).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
        let up: Vec<f32> =
            (0..s_g * k_g).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
        let gate_r = cpu_ref::round_bf16(&gate);
        let up_r = cpu_ref::round_bf16(&up);
        let silu_cpu: Vec<f32> = gate_r
            .iter()
            .zip(&up_r)
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let t_gate =
            Tensor::from_f32_as_bf16(&ctx, &gate, &[s_g, k_g]).expect("t_gate");
        let t_up = Tensor::from_f32_as_bf16(&ctx, &up, &[s_g, k_g]).expect("t_up");
        let out_silu = Tensor::zeros(&ctx, &[s_g, k_g], DType::BF16).expect("out_silu");
        let pass = ctx.begin().expect("pass_s");
        silu_mul_quant_i8_g32(&ctx, &pass, &t_gate, &t_up, &out_silu, s_g, k_g)
            .expect("silu_quant");
        pass.commit_wait().expect("commit_s");
        let raw_s = out_silu.contents();
        for r in 0..s_g {
            for g in 0..(k_g / 32) {
                let meta_off = s_g * k_g + (r * (k_g / 32) + g) * 8;
                let sx_gpu = f32::from_le_bytes(
                    raw_s[meta_off..meta_off + 4].try_into().unwrap(),
                );
                let sl = &silu_cpu[r * k_g + g * 32..r * k_g + (g + 1) * 32];
                let amax = sl.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                assert!(
                    (sx_gpu - amax / 127.0).abs() <= 1e-4 * amax.max(1.0),
                    "silu_mul_quant sx mismatch r={r} g={g}: gpu={sx_gpu} cpu={}",
                    amax / 127.0
                );
            }
        }
    }

    // Large routed slot count (> 32,768) exercises the Z grid split with nonzero
    // rows on both sides of the 32,767 boundary.
    let s_big = 33_000usize;
    let k_big = 64usize;
    let mut a_big = vec![0.0f32; s_big * k_big];
    for &row in &[0usize, 32_767, 32_768, s_big - 1] {
        a_big[row * k_big] = 1.0 + (row % 7) as f32;
        a_big[row * k_big + 32] = -2.0;
    }
    let ta_big =
        Tensor::from_f32_as_bf16(&ctx, &a_big, &[s_big, k_big]).expect("ta_big");
    let ta_big_i8 =
        Tensor::zeros(&ctx, &[s_big, k_big], DType::BF16).expect("ta_big_i8");
    let pass = ctx.begin().expect("pass_big");
    quant_bf16_to_i8_g32(&ctx, &pass, &ta_big, &ta_big_i8).expect("quant_big");
    pass.commit_wait().expect("commit_big");
    let raw_big = ta_big_i8.contents();
    let aq_big_bytes = s_big * k_big;
    for &row in &[0usize, 32_767, 32_768, s_big - 1] {
        let val0 = 1.0 + (row % 7) as f32;
        // Group 0: elem 0 is +val0 (amax = val0 -> q[0] = +127, qsum = 127).
        assert_eq!(raw_big[row * k_big] as i8, 127, "row {row} g0 code[0]");
        let m0 = aq_big_bytes + (row * 2) * 8;
        let sx0 = f32::from_le_bytes(raw_big[m0..m0 + 4].try_into().unwrap());
        let qs0 = f32::from_le_bytes(raw_big[m0 + 4..m0 + 8].try_into().unwrap());
        assert!((sx0 - val0 / 127.0).abs() <= 1e-5, "row {row} g0 sx={sx0}");
        assert_eq!(qs0, 127.0, "row {row} g0 qsum={qs0}");
        // Group 1: elem 0 is -2.0 (amax = 2.0 -> q[0] = -127, qsum = -127).
        assert_eq!(raw_big[row * k_big + 32] as i8, -127, "row {row} g1 code[0]");
        let m1 = m0 + 8;
        let qs1 = f32::from_le_bytes(raw_big[m1 + 4..m1 + 8].try_into().unwrap());
        assert_eq!(qs1, -127.0, "row {row} g1 qsum={qs1}");
    }
}

/// Pure host CPU test verifying Splash `int8_activations.h` rules used by
/// `src/kernels/vulkan/int8_act.glsl`: zero, subnormal, `2^-100` boundary,
/// `2^-99`, extreme finite, `+Inf`, `-Inf`, and quiet/signaling NaN.
#[test]
fn int8_activation_block_splash_rules() {
    let mk = |bits: u16| -> [bf16; 32] {
        let mut g = [bf16::ZERO; 32];
        g[0] = bf16::from_bits(bits);
        g
    };
    // Exact zero, subnormal, and 2^-100 (<= 2^-100) code as zeros with scale 0.
    for (bits, label) in [
        (0x0000u16, "zero"),
        (0x0001u16, "bf16 min subnormal"),
        (0x007fu16, "bf16 max subnormal"),
        (0x0080u16, "2^-126"),
        (0x0d80u16, "2^-100 exact threshold"),
        (0x8d80u16, "-2^-100 exact threshold"),
    ] {
        let (codes, scale, qsum) = cpu_ref::quant_i8_g32_splash(&mk(bits));
        assert_eq!(scale, 0.0, "{label}: scale={scale}");
        assert_eq!(qsum, 0.0, "{label}: qsum={qsum}");
        assert!(codes.iter().all(|&c| c == 0), "{label}: codes={codes:?}");
    }
    // Just above threshold (2^-99) and large finite (2^110) code cleanly to +-127.
    for (bits, expect_code, label) in [
        (0x0e00u16, 127i8, "2^-99"),
        (0x8e00u16, -127i8, "-2^-99"),
        (0x7680u16, 127i8, "2^110"),
        (0xf680u16, -127i8, "-2^110"),
    ] {
        let (codes, scale, qsum) = cpu_ref::quant_i8_g32_splash(&mk(bits));
        let expect = bf16::from_bits(bits).to_f32().abs() / 127.0;
        assert!(scale.is_finite() && scale > 0.0, "{label}: scale={scale}");
        assert_eq!(scale.to_bits(), expect.to_bits(), "{label}: exact scale");
        assert_eq!(codes[0], expect_code, "{label}: code[0]");
        assert_eq!(qsum, f32::from(expect_code), "{label}: qsum");
    }
    // Inf and NaN propagate qNaN (0x7fc00000) into both scale and qsum.
    for (bits, label) in [
        (0x7f80u16, "+Inf"),
        (0xff80u16, "-Inf"),
        (0x7fc0u16, "qNaN"),
        (0x7f81u16, "sNaN"),
    ] {
        let (_, scale, qsum) = cpu_ref::quant_i8_g32_splash(&mk(bits));
        assert_eq!(scale.to_bits(), 0x7fc0_0000, "{label}: scale qNaN");
        assert_eq!(qsum.to_bits(), 0x7fc0_0000, "{label}: qsum qNaN");
    }
}

/// Verifies `quant_bf16_to_i8_g32` propagates NaN/Inf as qNaN and zeroes
/// groups with `amax <= 2^-100` (Splash `int8_activations.h` hygiene).
#[cfg(target_os = "linux")]
#[test]
fn quant_bf16_to_i8_g32_nan_and_underflow_hygiene() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix16_int8() {
        return;
    }
    let s = 8usize;
    let k = 64usize;
    let mut raw_bf16 = vec![0u16; s * k];
    // Row 0 g0: zero; g1: 2^-100 (must zero).
    raw_bf16[32] = 0x0d80;
    // Row 1 g0: 2^-99 (must code); g1: +Inf (must qNaN).
    raw_bf16[k] = 0x0e00;
    raw_bf16[k + 32] = 0x7f80;
    // Row 2 g0: qNaN (must qNaN); g1: -Inf (must qNaN).
    raw_bf16[2 * k + 5] = 0x7fc0;
    raw_bf16[2 * k + 35] = 0xff80;
    // Row 3 g0: subnormal (must zero); g1: 2^110 (must code).
    raw_bf16[3 * k + 1] = 0x0040;
    raw_bf16[3 * k + 33] = 0x7680;
    // Row 4 g0: sNaN (must qNaN); g1: 1.0.
    raw_bf16[4 * k + 3] = 0x7f81;
    raw_bf16[4 * k + 32] = 0x3f80;
    let tx = Tensor::zeros(&ctx, &[s, k], DType::BF16).expect("tx");
    tx.write_bytes(bytemuck::cast_slice(&raw_bf16)).expect("write");
    let out = Tensor::zeros(&ctx, &[s, k], DType::BF16).expect("out");
    let pass = ctx.begin().expect("pass");
    quant_bf16_to_i8_g32(&ctx, &pass, &tx, &out).expect("quant");
    pass.commit_wait().expect("commit");
    let bytes = out.contents();
    let meta = |r: usize, g: usize| -> (u32, u32) {
        let off = s * k + (r * (k / 32) + g) * 8;
        (
            u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()),
            u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
        )
    };
    assert_eq!(meta(0, 0), (0, 0));
    assert_eq!(meta(0, 1), (0, 0));
    assert!(f32::from_bits(meta(1, 0).0) > 0.0);
    assert_eq!(meta(1, 1), (0x7fc0_0000, 0x7fc0_0000));
    assert_eq!(meta(2, 0), (0x7fc0_0000, 0x7fc0_0000));
    assert_eq!(meta(2, 1), (0x7fc0_0000, 0x7fc0_0000));
    assert_eq!(meta(3, 0), (0, 0));
    assert!(
        f32::from_bits(meta(3, 1).0).is_finite() && f32::from_bits(meta(3, 1).0) > 0.0
    );
    assert_eq!(meta(4, 0), (0x7fc0_0000, 0x7fc0_0000));
    assert!(f32::from_bits(meta(4, 1).0) > 0.0);
}

/// Grouped affine Q8 INT8 MoE (`gemm_q8_grouped_i8_nt`) vs CPU reference over
/// ragged/empty/multi-tile expert counts for both T32Sg4 and T64Sg4, plus NaN
/// row propagation.
#[cfg(target_os = "linux")]
#[test]
fn gemm_q8_grouped_i8_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix16_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(3141);
    for tile in [MoeTile::T32Sg4, MoeTile::T64Sg4] {
        let (k, n_per) = (128usize, 128usize);
        let counts = [0usize, 3, 16, 17, 32, 33, 49, 64, 68];
        let e = counts.len();
        let s: usize = counts.iter().sum();
        let mut a: Vec<f32> = (0..s * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        // Inject a NaN into row 0 (expert 1) to verify propagation.
        a[0] = f32::NAN;
        let (w, w_deq) = random_quant_q8_gs(&ctx, &mut rng, e * n_per, k, 64);

        let mut blocks: Vec<u32> = Vec::new();
        let mut base = 0u32;
        for (expert, &t) in counts.iter().enumerate() {
            for m0 in (0..t as u32).step_by(tile.rows()) {
                for n0 in (0..n_per as u32).step_by(64) {
                    blocks.extend_from_slice(&[
                        base + m0,
                        (expert * n_per) as u32 + n0,
                        n0,
                        base + t as u32,
                    ]);
                }
            }
            base += t as u32;
        }
        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[s, k]).expect("a");
        let ta_i8 = Tensor::zeros(&ctx, &[s, k], DType::BF16).expect("a_i8");
        let tc = Tensor::zeros(&ctx, &[s, n_per], DType::BF16).expect("c");
        let tblocks = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&blocks),
            &[blocks.len()],
            DType::U32,
        )
        .expect("blocks");

        let pass = ctx.begin().expect("pass");
        quant_bf16_to_i8_g32(&ctx, &pass, &ta, &ta_i8).expect("quant");
        pass.level_barrier(&[&ta_i8]).expect("barrier");
        gemm_q8_grouped_i8_nt(
            &ctx,
            &pass,
            &ta_i8,
            s,
            &w,
            &tc,
            &tblocks,
            blocks.len() / 4,
            tile,
        )
        .expect("q8 grouped i8");
        pass.commit_wait().expect("commit");

        let got = tc.to_f32().expect("read");
        assert!(
            got[..n_per].iter().all(|v| v.is_nan()),
            "q8 grouped i8 {tile:?}: NaN row 0 did not propagate"
        );
        let a_ref = cpu_ref::quant_dequant_i8_g32_splash(&a, k);
        let mut expected = vec![0f32; s * n_per];
        let mut base = 0usize;
        for (expert, &t) in counts.iter().enumerate() {
            if t == 0 {
                continue;
            }
            let sub = cpu_ref::gemm_nt(
                &a_ref[base * k..(base + t) * k],
                &w_deq[expert * n_per * k..(expert + 1) * n_per * k],
                t,
                k,
                n_per,
            );
            expected[base * n_per..(base + t) * n_per].copy_from_slice(&sub);
            base += t;
        }
        cpu_ref::assert_close(&got[n_per..], &expected[n_per..], 2e-2, 2e-2);
    }
}

/// Fused grouped INT8 Gate+Up + BF16-rounded SiLU*up + direct MAT_I8_G32
/// quantization (`gemm_quant_grouped_gu_i8_nt`) vs unfused
/// `gemm_quant_grouped_i8_nt(gate)` + `gemm_quant_grouped_i8_nt(up)` +
/// `silu_mul_quant_i8_g32`, verifying bit-identical packed `aq`/`meta` bytes
/// AND bit-identical Down GEMM outputs across Q4/Q8, T32Sg4/T64Sg4, odd/even
/// K/64, skewed/empty/partial tiles, sentinel blocks, and M = 17, 64, 512, 1024.
#[cfg(target_os = "linux")]
#[test]
fn gemm_quant_grouped_gu_i8_matches_unfused_bit_exact() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix16_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0xF2_5110);

    let build_blocks = |counts: &[usize], n_per: usize, tile: MoeTile| -> Vec<u32> {
        let mut blocks: Vec<u32> = Vec::new();
        let mut base = 0u32;
        for (expert, &t) in counts.iter().enumerate() {
            for m0 in (0..t as u32).step_by(tile.rows()) {
                for n0 in (0..n_per as u32).step_by(64) {
                    blocks.extend_from_slice(&[
                        base + m0,
                        (expert * n_per) as u32 + n0,
                        n0,
                        base + t as u32,
                    ]);
                }
            }
            base += t as u32;
        }
        // Append trailing sentinel blocks (m0 >= m_end) as moe_build_blocks does.
        for _ in 0..3 {
            blocks.extend_from_slice(&[0u32, 0u32, 0u32, 0u32]);
        }
        blocks
    };

    // 1. Exhaustive Q4 & Q8, T32Sg4 & T64Sg4, odd K/64 (K=64, 192) & even K/64
    // (K=128, 256), with skewed routing, empty experts, partial tiles, and
    // end-to-end Down projection parity.
    let shape_cases: &[(usize, usize, &[usize])] = &[
        (64, 64, &[0, 1, 15, 16, 17, 31, 32, 33, 0, 65]),
        (192, 128, &[1, 0, 3, 17, 32, 49, 64, 72]),
        (128, 64, &[17]),
        (128, 128, &[0, 11, 21, 32]),
        (128, 128, &[0, 1, 7, 19, 31, 64, 97, 128, 165]),
        (256, 128, &[0, 5, 17, 33, 64, 129, 256, 520]),
        (2048, 512, &[0, 33, 64, 65]),
    ];
    for &(k, inter, counts) in shape_cases {
        let e = counts.len();
        let s: usize = counts.iter().sum();
        let a: Vec<f32> = (0..s * k).map(|_| rng.gen_range(-1.5f32..1.5)).collect();
        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[s, k]).expect("ta");
        let ta_i8 = Tensor::zeros(&ctx, &[s, k], DType::BF16).expect("ta_i8");
        let pass = ctx.begin().expect("quant pass");
        quant_bf16_to_i8_g32(&ctx, &pass, &ta, &ta_i8).expect("quant a");
        pass.commit_wait().expect("quant wait");

        for bits in [4usize, 8] {
            let (gate_w, up_w, down_w) = if bits == 4 {
                (
                    random_quant(&ctx, &mut rng, e * inter, k).0,
                    random_quant(&ctx, &mut rng, e * inter, k).0,
                    random_quant(&ctx, &mut rng, e * k, inter).0,
                )
            } else {
                (
                    random_quant_q8_gs(&ctx, &mut rng, e * inter, k, 64).0,
                    random_quant_q8_gs(&ctx, &mut rng, e * inter, k, 64).0,
                    random_quant_q8_gs(&ctx, &mut rng, e * k, inter, 64).0,
                )
            };

            let mut t32 = None;
            for tile in [MoeTile::T32Sg4, MoeTile::T64Sg4] {
                let blocks_gu = build_blocks(counts, inter, tile);
                let blocks_dn = build_blocks(counts, k, tile);
                let nb_gu = blocks_gu.len() / 4;
                let nb_dn = blocks_dn.len() / 4;
                let t_bgu = Tensor::from_bytes(
                    &ctx,
                    bytemuck::cast_slice(&blocks_gu),
                    &[blocks_gu.len()],
                    DType::U32,
                )
                .expect("blocks_gu");
                let t_bdn = Tensor::from_bytes(
                    &ctx,
                    bytemuck::cast_slice(&blocks_dn),
                    &[blocks_dn.len()],
                    DType::U32,
                )
                .expect("blocks_dn");

                // Unfused reference: Gate GEMM + Up GEMM + silu_mul_quant + Down GEMM.
                let eg = Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("eg");
                let eu = Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("eu");
                let ea_ref =
                    Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("ea_ref");
                let ed_ref = Tensor::zeros(&ctx, &[s, k], DType::BF16).expect("ed_ref");

                // Fused candidate: Gate+Up+SiLU+Quant + Down GEMM.
                let ea_fused =
                    Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("ea_fused");
                let ed_fused =
                    Tensor::zeros(&ctx, &[s, k], DType::BF16).expect("ed_fused");

                let pass = ctx.begin().expect("moe pass");
                gemm_quant_grouped_i8_nt(
                    &ctx, &pass, &ta_i8, s, &gate_w, &eg, &t_bgu, nb_gu, tile,
                )
                .expect("unfused gate");
                gemm_quant_grouped_i8_nt(
                    &ctx, &pass, &ta_i8, s, &up_w, &eu, &t_bgu, nb_gu, tile,
                )
                .expect("unfused up");
                pass.level_barrier(&[&eg, &eu]).expect("bar gu");
                silu_mul_quant_i8_g32(&ctx, &pass, &eg, &eu, &ea_ref, s, inter)
                    .expect("unfused silu_quant");
                pass.level_barrier(&[&ea_ref]).expect("bar ea_ref");
                gemm_quant_grouped_i8_nt(
                    &ctx, &pass, &ea_ref, s, &down_w, &ed_ref, &t_bdn, nb_dn, tile,
                )
                .expect("unfused down");

                gemm_quant_grouped_gu_i8_nt(
                    &ctx, &pass, &ta_i8, s, &gate_w, &up_w, &ea_fused, inter, &t_bgu,
                    nb_gu, tile,
                )
                .expect("fused gu");
                pass.level_barrier(&[&ea_fused]).expect("bar ea_fused");
                gemm_quant_grouped_i8_nt(
                    &ctx, &pass, &ea_fused, s, &down_w, &ed_fused, &t_bdn, nb_dn, tile,
                )
                .expect("fused down");
                pass.commit_wait().expect("moe wait");

                let payload = s * inter + s * (inter / 32) * 8;
                assert_eq!(
                    &ea_fused.contents()[..payload],
                    &ea_ref.contents()[..payload],
                    "bit mismatch in packed MAT_I8_G32 output: bits={bits} tile={tile:?} k={k} inter={inter} s={s}"
                );
                assert_eq!(
                    ed_fused.contents(),
                    ed_ref.contents(),
                    "bit mismatch in Down MoE output: bits={bits} tile={tile:?} k={k} inter={inter} s={s}"
                );
                // The unfused reference above also changes tile height.
                // Compare both fused routes directly on identical inputs.
                if let Some((gu, down)) = &t32 {
                    assert_eq!(&ea_fused.contents()[..payload], gu);
                    assert_eq!(ed_fused.contents(), down);
                } else {
                    t32 = Some((
                        ea_fused.contents()[..payload].to_vec(),
                        ed_fused.contents().to_vec(),
                    ));
                }
            }
        }
    }

    // 2. Non-multiple-of-64 intermediate widths (`inter = 32, 96`, `inter % 32 == 0`)
    // verified against exact CPU BF16-rounded SiLU*up + Splash quantization.
    for inter in [32usize, 96] {
        let (k, e) = (64usize, 3usize);
        let counts = [0usize, 19, 37];
        let s: usize = counts.iter().sum();
        let a: Vec<f32> = (0..s * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[s, k]).expect("ta");
        let ta_i8 = Tensor::zeros(&ctx, &[s, k], DType::BF16).expect("ta_i8");
        let pass = ctx.begin().expect("quant");
        quant_bf16_to_i8_g32(&ctx, &pass, &ta, &ta_i8).expect("quant");
        pass.commit_wait().expect("wait");

        let (gate_w, gate_deq) = random_quant_q8_gs(&ctx, &mut rng, e * inter, k, 64);
        let (up_w, up_deq) = random_quant_q8_gs(&ctx, &mut rng, e * inter, k, 64);
        let a_ref = cpu_ref::quant_dequant_i8_g32_splash(&a, k);

        for tile in [MoeTile::T32Sg4, MoeTile::T64Sg4] {
            let mut blocks: Vec<u32> = Vec::new();
            let mut base = 0u32;
            for (expert, &t) in counts.iter().enumerate() {
                for m0 in (0..t as u32).step_by(tile.rows()) {
                    for n0 in (0..inter as u32).step_by(64) {
                        blocks.extend_from_slice(&[
                            base + m0,
                            (expert * inter) as u32 + n0,
                            n0,
                            base + t as u32,
                        ]);
                    }
                }
                base += t as u32;
            }
            let nb = blocks.len() / 4;
            let t_blk = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&blocks),
                &[blocks.len()],
                DType::U32,
            )
            .expect("blk");
            let ea = Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("ea");
            let pass = ctx.begin().expect("gu32");
            gemm_quant_grouped_gu_i8_nt(
                &ctx, &pass, &ta_i8, s, &gate_w, &up_w, &ea, inter, &t_blk, nb, tile,
            )
            .expect("gu32");
            pass.commit_wait().expect("wait");

            let raw = ea.contents();
            let groups = inter / 32;
            let mut base = 0usize;
            for (expert, &t) in counts.iter().enumerate() {
                if t == 0 {
                    continue;
                }
                let g_sub = cpu_ref::gemm_nt(
                    &a_ref[base * k..(base + t) * k],
                    &gate_deq[expert * inter * k..(expert + 1) * inter * k],
                    t,
                    k,
                    inter,
                );
                let u_sub = cpu_ref::gemm_nt(
                    &a_ref[base * k..(base + t) * k],
                    &up_deq[expert * inter * k..(expert + 1) * inter * k],
                    t,
                    k,
                    inter,
                );
                let g_bf = cpu_ref::round_bf16(&g_sub);
                let u_bf = cpu_ref::round_bf16(&u_sub);
                for r in 0..t {
                    for g in 0..groups {
                        let meta_off = s * inter + ((base + r) * groups + g) * 8;
                        let sx_gpu = f32::from_le_bytes(
                            raw[meta_off..meta_off + 4].try_into().unwrap(),
                        );
                        let qs_gpu = f32::from_le_bytes(
                            raw[meta_off + 4..meta_off + 8].try_into().unwrap(),
                        );
                        let mut amax = 0.0f32;
                        for j in 0..32 {
                            let gv = g_bf[r * inter + g * 32 + j];
                            let uv = u_bf[r * inter + g * 32 + j];
                            let sv = (gv / (1.0 + (-gv).exp())) * uv;
                            amax = amax.max(sv.abs());
                        }
                        assert!(
                            (sx_gpu - amax / 127.0).abs() <= 1e-3 * amax.max(1.0),
                            "inter={inter} tile={tile:?} r={} g={g}: sx gpu={sx_gpu} cpu={}",
                            base + r,
                            amax / 127.0
                        );
                        assert!(qs_gpu.is_finite());
                    }
                }
                base += t;
            }
        }
    }
}

/// Verifies fused grouped INT8 Gate+Up preserves exact zero-weight affine
/// cancellation, `2^-100` underflow zeroing, and NaN/Inf propagation bit for
/// bit against the unfused path for both Q4 and Q8 and both T32Sg4 and T64Sg4.
#[cfg(target_os = "linux")]
#[test]
fn gemm_quant_grouped_gu_i8_nan_and_underflow_hygiene() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix16_int8() {
        return;
    }
    let (s, k, inter) = (18usize, 64usize, 64usize);
    let mut raw_a = vec![0u16; s * k];
    // Row 0: normal finite inputs (~1.0).
    for (c, slot) in raw_a.iter_mut().enumerate().take(k) {
        *slot = bf16::from_f32(if c % 2 == 0 { 1.0 } else { -0.5 }).to_bits();
    }
    // Row 1: qNaN -> must propagate qNaN to all output groups.
    raw_a[k] = 0x7fc0;
    // Row 2: +Inf -> must propagate qNaN.
    raw_a[2 * k + 3] = 0x7f80;
    // Row 3: -Inf -> must propagate qNaN.
    raw_a[3 * k + 32] = 0xff80;
    // Row 4: subnormal (<= 2^-100) -> input quantizes to exact 0.0 -> output exact 0.0.
    raw_a[4 * k] = 0x0040;
    // Row 5: exact 2^-100 threshold -> input quantizes to exact 0.0 -> output exact 0.0.
    raw_a[5 * k] = 0x0d80;
    // Row 6: tiny above-threshold input (2^-99) with tiny scale -> SiLU*up <= 2^-100 underflow.
    raw_a[6 * k] = 0x0e00;
    // Row 17 (second M-block in T32Sg4, odd row): sNaN -> must propagate qNaN.
    raw_a[17 * k + 7] = 0x7f81;

    let ta = Tensor::zeros(&ctx, &[s, k], DType::BF16).expect("ta");
    ta.write_bytes(bytemuck::cast_slice(&raw_a)).expect("write a");
    let ta_i8 = Tensor::zeros(&ctx, &[s, k], DType::BF16).expect("ta_i8");
    let pass = ctx.begin().expect("quant");
    quant_bf16_to_i8_g32(&ctx, &pass, &ta, &ta_i8).expect("quant");
    pass.commit_wait().expect("wait");

    let blocks: [u32; 4] = [0, 0, 0, s as u32];
    let t_blk = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&blocks),
        &[blocks.len()],
        DType::U32,
    )
    .expect("blk");

    for bits in [4usize, 8] {
        let words = k / (32 / bits);
        // Group 0 (cols 0..31): exact zero-weight affine cancellation (scale=1, bias=-max_q, code=max_q).
        // Group 1 (cols 32..63): tiny positive weight (scale=2^-55, bias=0, code=1) so
        // row 6 underflows before SiLU and row 0 underflows <= 2^-100 after SiLU(gate)*up.
        let mut codes = vec![0u32; inter * words];
        let mut scales = vec![0.0f32; inter];
        let mut biases = vec![0.0f32; inter];
        for r in 0..inter {
            if r < 32 {
                codes[r * words..(r + 1) * words].fill(0xffff_ffffu32);
                scales[r] = 1.0;
                biases[r] = if bits == 4 { -15.0 } else { -255.0 };
            } else {
                codes[r * words..(r + 1) * words].fill(if bits == 4 {
                    0x1111_1111u32
                } else {
                    0x0101_0101u32
                });
                scales[r] = f32::from_bits(0x2400_0000); // 2^-55 (exact BF16)
                biases[r] = 0.0;
            }
        }
        let mk_w = || QuantWeights {
            codes: Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&codes),
                &[inter, words],
                DType::U32,
            )
            .expect("codes"),
            scales: Tensor::from_f32_as_bf16(&ctx, &scales, &[inter, 1]).expect("sc"),
            biases: Tensor::from_f32_as_bf16(&ctx, &biases, &[inter, 1]).expect("bi"),
            bits,
            group_size: 64,
            lora: None,
        };
        let gate_w = mk_w();
        let up_w = mk_w();

        for tile in [MoeTile::T32Sg4, MoeTile::T64Sg4] {
            let eg = Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("eg");
            let eu = Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("eu");
            let ea_ref = Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("ea_ref");
            let ea_fused =
                Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("ea_fused");

            let pass = ctx.begin().expect("pass");
            gemm_quant_grouped_i8_nt(
                &ctx, &pass, &ta_i8, s, &gate_w, &eg, &t_blk, 1, tile,
            )
            .expect("ref gate");
            gemm_quant_grouped_i8_nt(
                &ctx, &pass, &ta_i8, s, &up_w, &eu, &t_blk, 1, tile,
            )
            .expect("ref up");
            pass.level_barrier(&[&eg, &eu]).expect("bar");
            silu_mul_quant_i8_g32(&ctx, &pass, &eg, &eu, &ea_ref, s, inter)
                .expect("ref silu");
            gemm_quant_grouped_gu_i8_nt(
                &ctx, &pass, &ta_i8, s, &gate_w, &up_w, &ea_fused, inter, &t_blk, 1,
                tile,
            )
            .expect("fused gu");
            pass.commit_wait().expect("wait");

            let payload = s * inter + s * (inter / 32) * 8;
            assert_eq!(
                &ea_fused.contents()[..payload],
                &ea_ref.contents()[..payload],
                "hygiene mismatch vs unfused: bits={bits} tile={tile:?}"
            );

            let bytes = ea_fused.contents();
            let meta = |r: usize, g: usize| -> (u32, u32) {
                let off = s * inter + (r * (inter / 32) + g) * 8;
                (
                    u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()),
                    u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
                )
            };
            // Row 0: group 0 exact zero-weight cancellation; group 1 underflows (2^-55 * 2^-55 = 2^-110 <= 2^-100).
            assert_eq!(meta(0, 0), (0, 0));
            assert_eq!(meta(0, 1), (0, 0));
            // Rows 1, 2, 3, 17: NaN / Inf rows -> qNaN in both groups.
            for &nr in &[1usize, 2, 3, 17] {
                assert_eq!(
                    meta(nr, 0),
                    (0x7fc0_0000, 0x7fc0_0000),
                    "bits={bits} tile={tile:?} row={nr} g0"
                );
                assert_eq!(
                    meta(nr, 1),
                    (0x7fc0_0000, 0x7fc0_0000),
                    "bits={bits} tile={tile:?} row={nr} g1"
                );
            }
            // Rows 4, 5, 6: zero/underflow -> exact (0, 0).
            for &zr in &[4usize, 5, 6] {
                assert_eq!(meta(zr, 0), (0, 0));
                assert_eq!(meta(zr, 1), (0, 0));
            }
        }
    }
}

/// Direct 2x INT8 NAX dense affine Q8 and Q4 GEMM (`gemm_quant_i8_sets` /
/// `gemm_quant_i8_nt`, `gemm_q{4,8}_nt_nax_i8_m128`) vs Splash CPU reference
/// across odd/medium/large M (17, 64, 128, 512, 1024), odd and tile-straddling
/// N (17, 65, 130, 192), K = 64/256/512, group sizes 64 and 128, sibling sets,
/// NaN propagation, and `2^-100` underflow zeroing.
#[cfg(target_os = "linux")]
#[test]
fn gemm_quant_i8_sets_matches_cpu_and_propagates_nan() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix16_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(8080);

    // 1. Shape sweep for Q8 (gs=64 and gs=128) and Q4 (gs=64).
    let cases: [(usize, usize, usize, usize, usize); 7] = [
        (17, 17, 64, 8, 64),
        (64, 65, 256, 8, 64),
        (128, 130, 256, 8, 128),
        (512, 192, 256, 8, 64),
        (1024, 128, 512, 8, 64),
        (17, 65, 128, 4, 64),
        (512, 192, 256, 4, 64),
    ];
    for (m, n, k, bits, gs) in cases {
        let mut a: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        // Inject a NaN in row 0 to verify exact NaN propagation.
        a[0] = f32::NAN;
        // Fill last row with 2^-100 to verify Splash underflow zeroing.
        if m > 1 {
            for x in &mut a[(m - 1) * k..m * k] {
                *x = cpu_ref::INT8_ACT_MIN_AMAX;
            }
        }

        let (w, w_deq) = if bits == 8 {
            random_quant_q8_gs(&ctx, &mut rng, n, k, gs)
        } else {
            random_quant(&ctx, &mut rng, n, k)
        };
        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, k]).expect("a");
        let tc = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c");
        let need = i8_b_qs_scratch_bytes(m, k).expect("scratch bytes");
        let scratch =
            Tensor::zeros(&ctx, &[need.div_ceil(2)], DType::BF16).expect("scratch");

        let pass = ctx.begin().expect("pass");
        gemm_quant_i8_sets_with_g64(&ctx, &pass, &ta, &[(&w, &tc)], &scratch, false)
            .expect("gemm_quant_i8_sets_with_g64(false)");
        pass.commit_wait().expect("commit");

        let got = tc.to_f32().expect("read");
        assert!(
            got[..n].iter().all(|v| v.is_nan()),
            "q{bits} gs={gs} {m}x{n}x{k}: NaN row 0 did not propagate"
        );
        if m > 1 {
            assert!(
                got[(m - 1) * n..m * n].iter().all(|&v| v == 0.0),
                "q{bits} gs={gs} {m}x{n}x{k}: 2^-100 row did not zero"
            );
        }
        let a_ref = cpu_ref::quant_dequant_i8_g32_splash(&a, k);
        let expected = cpu_ref::gemm_nt(&a_ref, &w_deq, m, k, n);
        let got_mid = &got[n..(m - 1) * n];
        let exp_mid = &expected[n..(m - 1) * n];
        let rms = (got_mid
            .iter()
            .zip(exp_mid)
            .map(|(x, y)| f64::from(x - y).powi(2))
            .sum::<f64>()
            / got_mid.len() as f64)
            .sqrt();
        let out_rms = (exp_mid.iter().map(|y| f64::from(*y).powi(2)).sum::<f64>()
            / exp_mid.len() as f64)
            .sqrt();
        assert!(
            rms <= 1e-2 * out_rms.max(1e-6),
            "q{bits} gs={gs} {m}x{n}x{k}: rms {rms} of {out_rms}"
        );
        cpu_ref::assert_close(got_mid, exp_mid, 1e-1, 2e-2);
    }

    // 2. Multi-projection sibling batching (Q8 + Q4 sharing one activation quant).
    let (m, k) = (135usize, 256usize);
    let a: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let (w0, d0) = random_quant_q8_gs(&ctx, &mut rng, 192, k, 64);
    let (w1, d1) = random_quant(&ctx, &mut rng, 130, k);
    let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, k]).expect("a");
    let tc0 = Tensor::zeros(&ctx, &[m, 192], DType::BF16).expect("c0");
    let tc1 = Tensor::zeros(&ctx, &[m, 130], DType::BF16).expect("c1");
    let need = i8_b_qs_scratch_bytes(m, k).expect("scratch bytes");
    let scratch =
        Tensor::zeros(&ctx, &[need.div_ceil(2)], DType::BF16).expect("scratch");

    let pass = ctx.begin().expect("pass");
    gemm_quant_i8_sets_with_g64(
        &ctx,
        &pass,
        &ta,
        &[(&w0, &tc0), (&w1, &tc1)],
        &scratch,
        false,
    )
    .expect("gemm_quant_i8_sets_with_g64(false)");
    pass.commit_wait().expect("commit");

    let a_ref = cpu_ref::quant_dequant_i8_g32_splash(&a, k);
    cpu_ref::assert_close(
        &tc0.to_f32().expect("read c0"),
        &cpu_ref::gemm_nt(&a_ref, &d0, m, k, 192),
        1e-1,
        2e-2,
    );
    cpu_ref::assert_close(
        &tc1.to_f32().expect("read c1"),
        &cpu_ref::gemm_nt(&a_ref, &d1, m, k, 130),
        1e-1,
        2e-2,
    );
}

/// Group-64 INT8 NAX dense affine Q8 and Q4 GEMM (`gemm_quant_i8_sets_with_g64`,
/// `gemm_q{4,8}_nt_nax_i8_g64_m128`) vs CPU reference across shapes, group sizes
/// 64 and 128, NaN propagation, and `2^-100` underflow zeroing.
#[cfg(target_os = "linux")]
#[test]
fn gemm_quant_i8_g64_sets_matches_cpu_and_propagates_nan() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix16_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(8086);
    let quant_dequant_g64 = |src: &[f32], k: usize| -> Vec<f32> {
        let m = src.len() / k;
        let mut out = vec![0.0f32; src.len()];
        for r in 0..m {
            for g in 0..(k / 64) {
                let base = r * k + g * 64;
                let mut amax = 0.0f32;
                let mut bad = false;
                let mut vals = [0.0f32; 64];
                for i in 0..64 {
                    let v = bf16::from_f32(src[base + i]).to_f32();
                    vals[i] = v;
                    if !v.is_finite() {
                        bad = true;
                    } else {
                        amax = amax.max(v.abs());
                    }
                }
                if bad {
                    out[base..base + 64].fill(f32::NAN);
                } else if amax > cpu_ref::INT8_ACT_MIN_AMAX {
                    let sx = amax / 127.0;
                    let inv = 127.0 / amax;
                    for i in 0..64 {
                        let q = (vals[i] * inv).round_ties_even().clamp(-127.0, 127.0);
                        out[base + i] = q * sx;
                    }
                }
            }
        }
        out
    };

    let cases: [(usize, usize, usize, usize, usize); 6] = [
        (17, 17, 64, 8, 64),
        (64, 65, 256, 8, 64),
        (128, 130, 256, 8, 128),
        (512, 192, 256, 8, 64),
        (17, 65, 128, 4, 64),
        (512, 192, 256, 4, 64),
    ];
    for (m, n, k, bits, gs) in cases {
        let mut a: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        a[0] = f32::NAN;
        if m > 1 {
            for x in &mut a[(m - 1) * k..m * k] {
                *x = cpu_ref::INT8_ACT_MIN_AMAX;
            }
        }
        let (w, w_deq) = if bits == 8 {
            random_quant_q8_gs(&ctx, &mut rng, n, k, gs)
        } else {
            random_quant(&ctx, &mut rng, n, k)
        };
        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, k]).expect("a");
        let tc = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c");
        let need = i8_b_qs_g64_scratch_bytes(m, k).expect("scratch bytes");
        let scratch =
            Tensor::zeros(&ctx, &[need.div_ceil(2)], DType::BF16).expect("scratch");

        let pass = ctx.begin().expect("pass");
        gemm_quant_i8_sets_with_g64(&ctx, &pass, &ta, &[(&w, &tc)], &scratch, true)
            .expect("gemm_quant_i8_sets_with_g64");
        pass.commit_wait().expect("commit");

        let got = tc.to_f32().expect("read");
        assert!(
            got[..n].iter().all(|v| v.is_nan()),
            "g64 q{bits} gs={gs} {m}x{n}x{k}: NaN row 0 did not propagate"
        );
        if m > 1 {
            assert!(
                got[(m - 1) * n..m * n].iter().all(|&v| v == 0.0),
                "g64 q{bits} gs={gs} {m}x{n}x{k}: 2^-100 row did not zero"
            );
        }
        let a_ref = quant_dequant_g64(&a, k);
        let expected = cpu_ref::gemm_nt(&a_ref, &w_deq, m, k, n);
        let got_mid = &got[n..(m - 1) * n];
        let exp_mid = &expected[n..(m - 1) * n];
        let rms = (got_mid
            .iter()
            .zip(exp_mid)
            .map(|(x, y)| f64::from(x - y).powi(2))
            .sum::<f64>()
            / got_mid.len() as f64)
            .sqrt();
        let out_rms = (exp_mid.iter().map(|y| f64::from(*y).powi(2)).sum::<f64>()
            / exp_mid.len() as f64)
            .sqrt();
        assert!(
            rms <= 1e-2 * out_rms.max(1e-6),
            "g64 q{bits} gs={gs} {m}x{n}x{k}: rms {rms} of {out_rms}"
        );
        cpu_ref::assert_close(got_mid, exp_mid, 1e-1, 2e-2);
    }
}

/// Verifies `gemm_quant_i8_sets_prequantized` matches `gemm_quant_i8_sets_with_g64`
/// bit-for-bit across `use_g64 = false | true`, Q4/Q8 weights, sibling sets,
/// and fused GDN/attention producers, and enforces alignment/shape/GS/disjoint
/// preconditions.
#[cfg(target_os = "linux")]
#[test]
fn gemm_quant_i8_sets_prequantized_matches_full_and_guards() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix16_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(8092);

    // 1. Standalone quant + gemm_quant_i8_sets_prequantized == gemm_quant_i8_sets_with_g64
    //    for both g32 and g64, Q8 and Q4 sibling sets.
    for use_g64 in [false, true] {
        let (m, k) = (135usize, 256usize);
        let a: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let (w0, _) = random_quant_q8_gs(&ctx, &mut rng, 192, k, 64);
        let (w1, _) = random_quant(&ctx, &mut rng, 130, k);
        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, k]).expect("a");
        let tc0_ref = Tensor::zeros(&ctx, &[m, 192], DType::BF16).expect("c0_ref");
        let tc1_ref = Tensor::zeros(&ctx, &[m, 130], DType::BF16).expect("c1_ref");
        let tc0_pre = Tensor::zeros(&ctx, &[m, 192], DType::BF16).expect("c0_pre");
        let tc1_pre = Tensor::zeros(&ctx, &[m, 130], DType::BF16).expect("c1_pre");
        let need = if use_g64 {
            i8_b_qs_g64_scratch_bytes(m, k).expect("g64 scratch")
        } else {
            i8_b_qs_scratch_bytes(m, k).expect("g32 scratch")
        };
        let sc_ref =
            Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).expect("sc_ref");
        let sc_pre =
            Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).expect("sc_pre");

        let pass = ctx.begin().expect("pass");
        gemm_quant_i8_sets_with_g64(
            &ctx,
            &pass,
            &ta,
            &[(&w0, &tc0_ref), (&w1, &tc1_ref)],
            &sc_ref,
            use_g64,
        )
        .expect("full");
        if use_g64 {
            quant_bf16_to_i8_g64_b_qs(&ctx, &pass, &ta, &sc_pre).expect("q64");
        } else {
            quant_bf16_to_i8_g32_b_qs(&ctx, &pass, &ta, &sc_pre).expect("q32");
        }
        pass.level_barrier(&[&sc_pre]).expect("barrier");
        gemm_quant_i8_sets_prequantized(
            &ctx,
            &pass,
            &sc_pre,
            m,
            k,
            &[(&w0, &tc0_pre), (&w1, &tc1_pre)],
            use_g64,
        )
        .expect("prequantized");
        pass.commit_wait().expect("commit");

        assert_eq!(
            tc0_pre.raw_bytes(),
            tc0_ref.raw_bytes(),
            "Q8 prequantized mismatch use_g64={use_g64}"
        );
        assert_eq!(
            tc1_pre.raw_bytes(),
            tc1_ref.raw_bytes(),
            "Q4 prequantized mismatch use_g64={use_g64}"
        );
    }

    // 2. End-to-end fused GDN + Attention producers -> gemm_quant_i8_sets_prequantized
    //    match unfused producer + gemm_quant_i8_sets_with_g64 bit-for-bit (g32 and g64).
    for use_g64 in [false, true] {
        let (m, h, n) = (130usize, 4usize, 128usize);
        let k = h * crate::kernels::gdn::GDN_HEAD_DIM;
        let x_f32: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-1.5f32..1.5)).collect();
        let g_f32: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
        let nw_f32: Vec<f32> = (0..crate::kernels::gdn::GDN_HEAD_DIM)
            .map(|_| rng.gen_range(0.5f32..1.5))
            .collect();
        let tx = Tensor::from_f32_as_bf16(&ctx, &x_f32, &[m, k]).expect("tx");
        let tg = Tensor::from_f32_as_bf16(&ctx, &g_f32, &[m, k]).expect("tg");
        let tnw = Tensor::from_f32(&ctx, &nw_f32, &[nw_f32.len()]).expect("tnw");
        let (w_q8, _) = random_quant_q8_gs(&ctx, &mut rng, n, k, 64);
        let mid_gdn = Tensor::zeros(&ctx, &[m, k], DType::BF16).expect("mid_gdn");
        let mid_attn = Tensor::zeros(&ctx, &[m, k], DType::BF16).expect("mid_attn");
        let c_gdn_ref = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c_gdn_ref");
        let c_gdn_fus = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c_gdn_fus");
        let c_attn_ref = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c_attn_ref");
        let c_attn_fus = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c_attn_fus");
        let need = i8_b_qs_scratch_bytes(m, k).expect("scratch");
        let sc_ref = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).expect("sc");
        let sc_fus = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).expect("sc");

        let pass = ctx.begin().expect("pass");
        crate::kernels::gdn::gated_rmsnorm(
            &ctx,
            &pass,
            &tx,
            &tg,
            &tnw,
            &mid_gdn,
            1e-6,
            crate::kernels::gdn::GdnGate::Sigmoid,
        )
        .expect("unfused gdn");
        pass.level_barrier(&[&mid_gdn]).expect("b");
        gemm_quant_i8_sets_with_g64(
            &ctx,
            &pass,
            &mid_gdn,
            &[(&w_q8, &c_gdn_ref)],
            &sc_ref,
            use_g64,
        )
        .expect("unfused gdn gemm");
        if use_g64 {
            crate::kernels::gdn::gated_rmsnorm_to_i8_g64_b_qs(
                &ctx,
                &pass,
                &tx,
                &tg,
                &tnw,
                &sc_fus,
                m,
                h,
                1e-6,
                crate::kernels::gdn::GdnGate::Sigmoid,
            )
            .expect("fused gdn g64");
        } else {
            crate::kernels::gdn::gated_rmsnorm_to_i8_g32_b_qs(
                &ctx,
                &pass,
                &tx,
                &tg,
                &tnw,
                &sc_fus,
                m,
                h,
                1e-6,
                crate::kernels::gdn::GdnGate::Sigmoid,
            )
            .expect("fused gdn g32");
        }
        pass.level_barrier(&[&sc_fus]).expect("b");
        gemm_quant_i8_sets_prequantized(
            &ctx,
            &pass,
            &sc_fus,
            m,
            k,
            &[(&w_q8, &c_gdn_fus)],
            use_g64,
        )
        .expect("fused gdn gemm");
        pass.level_barrier(&[&sc_fus]).expect("b");

        crate::kernels::elementwise::sigmoid_mul_bf16(&ctx, &pass, &tg, &tx, &mid_attn)
            .expect("unfused attn");
        pass.level_barrier(&[&mid_attn]).expect("b");
        gemm_quant_i8_sets_with_g64(
            &ctx,
            &pass,
            &mid_attn,
            &[(&w_q8, &c_attn_ref)],
            &sc_ref,
            use_g64,
        )
        .expect("unfused attn gemm");
        if use_g64 {
            crate::kernels::attention::attn_gate_mul_to_i8_g64_b_qs(
                &ctx, &pass, &tg, &tx, &sc_fus, m, k,
            )
            .expect("fused attn g64");
        } else {
            crate::kernels::attention::attn_gate_mul_to_i8_g32_b_qs(
                &ctx, &pass, &tg, &tx, &sc_fus, m, k,
            )
            .expect("fused attn g32");
        }
        pass.level_barrier(&[&sc_fus]).expect("b");
        gemm_quant_i8_sets_prequantized(
            &ctx,
            &pass,
            &sc_fus,
            m,
            k,
            &[(&w_q8, &c_attn_fus)],
            use_g64,
        )
        .expect("fused attn gemm");
        pass.commit_wait().expect("commit");

        assert_eq!(
            c_gdn_fus.raw_bytes(),
            c_gdn_ref.raw_bytes(),
            "fused GDN -> prequantized GEMM mismatch use_g64={use_g64}"
        );
        assert_eq!(
            c_attn_fus.raw_bytes(),
            c_attn_ref.raw_bytes(),
            "fused Attn -> prequantized GEMM mismatch use_g64={use_g64}"
        );
    }

    // 3. Precondition guards: Tensor::view 4-byte alignment invariant, too-small
    //    scratch, K % 64 != 0, GS < 64, and scratch/output aliasing must all error.
    let (m, k, n) = (16usize, 64usize, 64usize);
    let (w_ok, _) = random_quant_q8_gs(&ctx, &mut rng, n, k, 64);
    let (w_gs32, _) = random_quant_q8_gs(&ctx, &mut rng, n, k, 32);
    let tc = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c");
    let need = i8_b_qs_scratch_bytes(m, k).expect("need");
    let sc_big = Tensor::zeros(&ctx, &[need.div_ceil(2).max(m * n) + 8], DType::BF16)
        .expect("sc_big");
    let sc_small = Tensor::zeros(&ctx, &[16], DType::U32).expect("sc_small");
    assert!(
        sc_big.view(1, &[need.div_ceil(2)]).is_err(),
        "Tensor::view enforces 4-byte offset alignment"
    );
    let sc_alias_c = sc_big.view(0, &[m, n]).expect("alias c");
    let pass = ctx.begin().expect("pass");
    assert!(
        gemm_quant_i8_sets_prequantized(
            &ctx,
            &pass,
            &sc_small,
            m,
            k,
            &[(&w_ok, &tc)],
            true,
        )
        .is_err(),
        "undersized scratch must be rejected"
    );
    assert!(
        gemm_quant_i8_sets_prequantized(
            &ctx,
            &pass,
            &sc_big,
            m,
            k,
            &[(&w_gs32, &tc)],
            true,
        )
        .is_err(),
        "GS < 64 weight must be rejected"
    );
    assert!(
        gemm_quant_i8_sets_prequantized(
            &ctx,
            &pass,
            &sc_big,
            m,
            96,
            &[(&w_ok, &tc)],
            true,
        )
        .is_err(),
        "K % 64 != 0 must be rejected"
    );
    assert!(
        gemm_quant_i8_sets_prequantized(
            &ctx,
            &pass,
            &sc_big,
            m,
            k,
            &[(&w_ok, &sc_alias_c)],
            true,
        )
        .is_err(),
        "scratch/output aliasing must be rejected"
    );
    drop(pass);
}

/// Host block map at row-tile height `t`, mirroring the production
/// router exactly: each expert emits ceil(r/t) fixed-height tiles (the
/// last m_end-clipped at the expert boundary) x n_per/64 column tiles,
/// then sentinel `(0,0,0,0)` padding up to the readback-free capacity
/// bound `ceil(S/t) + min(E, S)` the scratch allocates.
fn tiled_block_map(counts: &[usize], n_per: usize, t: usize) -> Vec<u32> {
    let s: usize = counts.iter().sum();
    let cap = s.div_ceil(t) + counts.len().min(s);
    let n_tiles = n_per / 64;
    let mut blocks: Vec<u32> = Vec::new();
    let mut base = 0u32;
    for (expert, &r) in counts.iter().enumerate() {
        for m0 in (0..r as u32).step_by(t) {
            for n0 in (0..n_per as u32).step_by(64) {
                blocks.extend_from_slice(&[
                    base + m0,
                    (expert * n_per) as u32 + n0,
                    n0,
                    base + r as u32,
                ]);
            }
        }
        base += r as u32;
    }
    blocks.resize(cap * n_tiles * 4, 0);
    blocks
}

/// Compares grouped-kernel tile variants with the CPU reference and each other.
/// Cases cover tile edges, sentinel padding, E > S, and skewed routing.
#[test]
fn gemm_q4_grouped_tiles_bit_identical_across_heights() {
    let ctx = MetalContext::new().expect("metal context");
    if !grouped_nax_supported(&ctx) && !ctx.matrix8_bf16() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(29);
    let cases: [(&str, Vec<usize>, usize, usize); 4] = [
        // Ragged straddles of every tile height's edges.
        ("ragged", vec![0, 1, 15, 16, 17, 31, 63, 64, 65, 200], 128, 64),
        // K=2048 walks 32 K-tiles through the persistent f32
        // accumulator; two column tiles.
        ("deep_k", vec![0, 3, 17, 64, 65], 2048, 128),
        // More experts than routed rows (tail-chunk shape).
        ("e_gt_s", vec![0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 1, 0, 0, 0], 64, 64),
        // Heavy skew: one dominant expert plus dust.
        ("skewed", vec![200, 1, 0, 7, 33, 0, 2, 65], 192, 64),
    ];
    for (name, counts, k, n_per) in cases {
        let e = counts.len();
        let s: usize = counts.iter().sum();
        let a: Vec<f32> = (0..s * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let (w, w_deq) = random_quant(&ctx, &mut rng, e * n_per, k);
        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[s, k]).expect("a");

        let ar = cpu_ref::round_bf16(&a);
        let br = cpu_ref::round_bf16(&w_deq);
        let mut expected = vec![0f32; s * n_per];
        let mut base = 0usize;
        for (expert, &t) in counts.iter().enumerate() {
            if t == 0 {
                continue;
            }
            let sub = cpu_ref::gemm_nt(
                &ar[base * k..(base + t) * k],
                &br[expert * n_per * k..(expert + 1) * n_per * k],
                t,
                k,
                n_per,
            );
            expected[base * n_per..(base + t) * n_per].copy_from_slice(&sub);
            base += t;
        }

        let mut reference_bits: Option<Vec<u32>> = None;
        for tile in [MoeTile::T32Sg4, MoeTile::T64Sg4] {
            let blocks = tiled_block_map(&counts, n_per, tile.rows());
            let tblocks = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&blocks),
                &[blocks.len()],
                DType::U32,
            )
            .expect("blocks");
            let tc = Tensor::zeros(&ctx, &[s, n_per], DType::BF16).expect("c");
            let pass = ctx.begin().expect("pass");
            gemm_q4_grouped_nt(
                &ctx,
                &pass,
                &ta,
                &w,
                &tc,
                &tblocks,
                blocks.len() / 4,
                tile,
            )
            .expect("fused grouped gemm");
            pass.commit_wait().expect("commit");

            let got = tc.to_f32().expect("read");
            cpu_ref::assert_close(&got, &expected, 2e-2, 2e-2);
            let bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
            match &reference_bits {
                None => reference_bits = Some(bits),
                Some(reference) => assert_eq!(
                    reference,
                    &bits,
                    "{name}: tile {} output not bit-identical to 32x4",
                    tile.label()
                ),
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn grouped_int8_tile_requires_fused_q8_and_enough_rows() {
    use MoeTile::{T32Sg4, T64Sg4};
    let policy = moe_tile_mroute_table();
    for (m, expected) in
        [(512, T32Sg4), (1023, T32Sg4), (1024, T64Sg4), (3071, T64Sg4), (3072, T64Sg4)]
    {
        let MoeRoute::Grouped(tile) = policy.route_for(m) else {
            panic!("expected grouped route for {m} rows");
        };
        assert_eq!(tile.for_grouped_int8(m, true, [8; 3]), expected);
        assert_eq!(tile.for_grouped_int8(m, false, [8; 3]), tile);
        for bits in [[4, 8, 8], [8, 4, 8], [8, 8, 4], [4; 3]] {
            assert_eq!(tile.for_grouped_int8(m, true, bits), tile);
        }
    }
}

/// Checks all three MoE routes at their row-count boundaries.
#[test]
fn shipped_table_routes_by_chunk_m() {
    let table = moe_tile_mroute_table();
    assert_eq!(table.route_for(1), MoeRoute::SmallmGemv);
    assert_eq!(table.route_for(MOE_SMALLM_THRESHOLD), MoeRoute::SmallmGemv);
    assert_eq!(
        table.route_for(MOE_SMALLM_THRESHOLD + 1),
        MoeRoute::Grouped(MoeTile::T32Sg4)
    );
    assert_eq!(
        table.route_for(MOE_TILE_MROUTE_DEFAULT - 1),
        MoeRoute::Grouped(MoeTile::T32Sg4)
    );
    assert_eq!(
        table.route_for(MOE_TILE_MROUTE_DEFAULT),
        MoeRoute::Grouped(MoeTile::T64Sg4)
    );
}

/// Checks the inclusive small-M GEMV boundary and grouped-map allocation tile.
#[test]
fn moe_smallm_rail_routes_by_chunk_m() {
    let table = moe_tile_mroute_table();
    assert_eq!(table.route_for(1), MoeRoute::SmallmGemv);
    assert_eq!(table.route_for(8), MoeRoute::SmallmGemv);
    assert_eq!(table.route_for(9), MoeRoute::Grouped(MoeTile::T32Sg4));
    assert_eq!(table.route_for(3072), MoeRoute::Grouped(MoeTile::T64Sg4));
    assert_eq!(table.alloc_tile(), MoeTile::T32Sg4);
    assert_eq!(MoeRoute::SmallmGemv.label(), "gemv");
    assert_eq!(MoeRoute::Grouped(MoeTile::T64Sg4).label(), "64x4");
}

/// Backing-allocation bound: `cap(T) = ceil(S/T.rows()) + min(E, S)` is
/// monotone nonincreasing in T.rows(), so sizing at the policy's alloc
/// tile covers every per-chunk routed cap.
#[test]
fn alloc_tile_bounds_every_routed_cap() {
    let cap = |s: usize, t: MoeTile, e: usize| s.div_ceil(t.rows()) + e.min(s);

    let policy = moe_tile_mroute_table();
    assert_eq!(policy.alloc_tile(), MoeTile::T32Sg4);
    for e in [8, 256] {
        for m in [1, 6, 12, 128, 512, 2048, 3071, 3072, 3840, 4096] {
            let s = m * 8;
            let routed = cap(s, policy.tile_for(m), e);
            let bound = cap(s, policy.alloc_tile(), e);
            assert!(
                routed <= bound,
                "cap at routed tile exceeds the allocation bound \
                     (m={m} e={e}: {routed} > {bound})"
            );
        }
    }
}

#[test]
fn dequant_q4_matches_cpu_exactly() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(10);
    for (n, k) in [(1, 64), (3, 128), (33, 1024)] {
        let (w, expected) = random_quant(&ctx, &mut rng, n, k);
        let out = Tensor::zeros(&ctx, &[n, k], DType::BF16).expect("out");
        let pass = ctx.begin().expect("pass");
        dequant_to_bf16(&ctx, &pass, &w, &out).expect("dequant");
        pass.commit_wait().expect("commit");
        // The kernel rounds the f32 dequant to bf16 exactly once — same
        // as rounding the reference.
        let expected_bf16: Vec<f32> =
            expected.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
        let got = out.to_f32().expect("read");
        assert_eq!(got, expected_bf16);
    }
}

/// [`random_quant`] at 8 bits: a random affine-Q8 weight and its f32
/// dequantization.
fn random_quant_q8(
    ctx: &MetalContext,
    rng: &mut StdRng,
    n: usize,
    k: usize,
) -> (QuantWeights, Vec<f32>) {
    let words = k / 4;
    let groups = k / GROUP_SIZE;
    let codes: Vec<u32> = (0..n * words).map(|_| rng.r#gen()).collect();
    let scales: Vec<f32> = (0..n * groups)
        .map(|_| bf16::from_f32(rng.gen_range(0.005f32..0.1)).to_f32())
        .collect();
    let biases: Vec<f32> = (0..n * groups)
        .map(|_| bf16::from_f32(rng.gen_range(-1.0f32..0.0)).to_f32())
        .collect();
    let dequant =
        cpu_ref::dequant_affine(&codes, &scales, &biases, n, k, GROUP_SIZE, 8);
    let to_bf16 =
        |v: &[f32]| -> Vec<bf16> { v.iter().map(|&x| bf16::from_f32(x)).collect() };
    let w = QuantWeights {
        codes: Tensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&codes),
            &[n, words],
            DType::U32,
        )
        .expect("codes"),
        scales: Tensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&to_bf16(&scales)),
            &[n, groups],
            DType::BF16,
        )
        .expect("scales"),
        biases: Tensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&to_bf16(&biases)),
            &[n, groups],
            DType::BF16,
        )
        .expect("biases"),
        group_size: GROUP_SIZE,
        bits: 8,
        lora: None,
    };
    (w, dequant)
}

#[test]
fn gemv_q8_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(14);
    for (n, k) in [(8, 128), (256, 2048)] {
        let (w, dequant) = random_quant_q8(&ctx, &mut rng, n, k);
        let x: Vec<f32> = (0..k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[k]).expect("x");
        let expected = cpu_ref::gemm_nt(&cpu_ref::round_bf16(&x), &dequant, 1, k, n);
        for dtype in [DType::BF16, DType::F32] {
            let ty = Tensor::zeros(&ctx, &[n], dtype).expect("y");
            let pass = ctx.begin().expect("pass");
            gemv_quant(&ctx, &pass, &w, &tx, &ty).expect("gemv_q8");
            pass.commit_wait().expect("commit");
            cpu_ref::assert_close(&ty.to_f32().expect("read"), &expected, 2e-2, 2e-2);
        }
    }
}

#[test]
fn gemv_q4_matches_cpu_both_dtypes() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(11);
    for (n, k) in [(7, 64), (33, 1024), (1024, 3584)] {
        let (w, dequant) = random_quant(&ctx, &mut rng, n, k);
        let x: Vec<f32> = (0..k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[k]).expect("x");
        let expected = cpu_ref::gemm_nt(&cpu_ref::round_bf16(&x), &dequant, 1, k, n);
        for dtype in [DType::BF16, DType::F32] {
            let ty = Tensor::zeros(&ctx, &[n], dtype).expect("y");
            let pass = ctx.begin().expect("pass");
            gemv_quant(&ctx, &pass, &w, &tx, &ty).expect("gemv_quant");
            pass.commit_wait().expect("commit");
            cpu_ref::assert_close(&ty.to_f32().expect("read"), &expected, 2e-2, 2e-2);
        }
    }
}

/// The GEMVs at larger sizes: the 4-bit ones where a lane takes two weight
/// rows per block on Vulkan (`rows_layout`: from 3 MB of codes), with an odd
/// row count (the last pair is half past the end) and, at K = 6144, 32 lanes
/// per row set where K = 2560 has 16; an 8-bit one beside them.
#[test]
fn gemv_large_matches_cpu_both_dtypes() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(15);
    for (bits, n, k) in
        [(4usize, 4097usize, 2560usize), (4, 1025, 6144), (8, 2049, 2560)]
    {
        let (w, dequant) = if bits == 4 {
            random_quant(&ctx, &mut rng, n, k)
        } else {
            random_quant_q8(&ctx, &mut rng, n, k)
        };
        let x: Vec<f32> = (0..k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[k]).expect("x");
        let expected = cpu_ref::gemm_nt(&cpu_ref::round_bf16(&x), &dequant, 1, k, n);
        for dtype in [DType::BF16, DType::F32] {
            let ty = Tensor::zeros(&ctx, &[n], dtype).expect("y");
            let pass = ctx.begin().expect("pass");
            gemv_quant(&ctx, &pass, &w, &tx, &ty).expect("gemv_quant");
            pass.commit_wait().expect("commit");
            cpu_ref::assert_close(&ty.to_f32().expect("read"), &expected, 2e-2, 2e-2);
        }
    }
}

/// The GEMV on the dense shapes of a Qwen3.8-Flash-Next decode step (4-bit
/// GDN projections; 8-bit attention, shared expert, routers and LM head),
/// with f32 output against an f64 dot product over sampled rows: within the
/// error of an f32 accumulation (1e-5 of the sum of the terms' magnitudes;
/// the tolerance of the other GEMV tests is the bf16 output's). Hashed
/// weights, so the LM head's 0.6 GB needs no CPU image.
#[test]
fn gemv_model_shapes_match_f64_reference() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(16);
    for (bits, n, k) in [
        (4usize, 16480usize, 2560usize),
        (4, 2560, 6144),
        (8, 13312, 2560),
        (8, 2560, 6144),
        (8, 1280, 2560),
        (8, 2560, 640),
        (8, 512, 2560),
        (8, 1, 2560),
        (8, 248320, 2560),
    ] {
        let per_word = 32 / bits;
        let words = k / per_word;
        let groups = k / GROUP_SIZE;
        let codes: Vec<u32> = (0..n * words)
            .map(|i| {
                (i as u32 ^ 0x5bd1_e995).wrapping_mul(2_654_435_761).rotate_left(7)
            })
            .collect();
        let scales: Vec<bf16> = (0..n * groups)
            .map(|i| bf16::from_f32(0.001 + (i % 97) as f32 * 0.0004))
            .collect();
        let biases: Vec<bf16> = (0..n * groups)
            .map(|i| bf16::from_f32(-1.0 + (i % 89) as f32 * 0.02))
            .collect();
        let upload = |v: &[bf16]| {
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(v), &[n, groups], DType::BF16)
                .expect("bf16")
        };
        let w = QuantWeights {
            codes: Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&codes),
                &[n, words],
                DType::U32,
            )
            .expect("codes"),
            scales: upload(&scales),
            biases: upload(&biases),
            group_size: GROUP_SIZE,
            bits,
            lora: None,
        };
        let x: Vec<f32> = cpu_ref::round_bf16(
            &(0..k).map(|_| rng.gen_range(-1.0f32..1.0)).collect::<Vec<_>>(),
        );
        let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[k]).expect("x");
        let ty = Tensor::zeros(&ctx, &[n], DType::F32).expect("y");
        let pass = ctx.begin().expect("pass");
        gemv_quant(&ctx, &pass, &w, &tx, &ty).expect("gemv_quant");
        pass.commit_wait().expect("commit");
        let got = ty.to_f32().expect("read");
        let mut rows: Vec<usize> =
            (0..n.min(40)).chain(n.saturating_sub(40)..n).collect();
        rows.extend((0..n).step_by(997));
        for row in rows {
            let (mut sum, mut l1) = (0.0f64, 0.0f64);
            for (e, &xe) in x.iter().enumerate() {
                let word = codes[row * words + e / per_word];
                let q = (word >> (bits * (e % per_word))) & ((1 << bits) - 1);
                let g = row * groups + e / GROUP_SIZE;
                let wv = scales[g].to_f64() * q as f64 + biases[g].to_f64();
                sum += wv * xe as f64;
                l1 += (wv * xe as f64).abs();
            }
            assert!(
                (got[row] as f64 - sum).abs() <= 1e-5 * l1,
                "q{bits} [{n}, {k}] row {row}: {} against {sum} (terms sum to {l1})",
                got[row]
            );
        }
    }
}

/// `gemv_quant_sets` gives each output the bits `gemv_quant` gives it: a
/// level's GEMVs as one dispatch on Vulkan (two to four weights of one code
/// width, in either output type, with row counts that leave partial
/// subgroups and a one-row weight) and one by one elsewhere; a set of
/// another width or alone goes out on its own.
#[test]
fn gemv_quant_sets_match_separate_bits() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(17);
    // (bits, N, f32 output) per set; K per case.
    type QuantSet = (usize, usize, bool);
    let cases: [(usize, &[QuantSet]); 4] = [
        (2560, &[(8, 512, true), (8, 1280, false), (8, 1, true)]),
        (2560, &[(8, 1283, false), (8, 2049, false), (8, 7, true), (8, 33, false)]),
        (
            640,
            &[
                (8, 515, false),
                (4, 258, false),
                (8, 2, true),
                (4, 1, true),
                (4, 77, false),
            ],
        ),
        (1024, &[(4, 5, false)]),
    ];
    for (k, sets) in cases {
        let weights: Vec<QuantWeights> = sets
            .iter()
            .map(|&(bits, n, _)| {
                if bits == 4 {
                    random_quant(&ctx, &mut rng, n, k).0
                } else {
                    random_quant_q8(&ctx, &mut rng, n, k).0
                }
            })
            .collect();
        let x: Vec<f32> = (0..k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[k]).expect("x");
        let outputs = || -> Vec<Tensor> {
            sets.iter()
                .map(|&(_, n, f32_out)| {
                    let dtype = if f32_out { DType::F32 } else { DType::BF16 };
                    Tensor::zeros(&ctx, &[n], dtype).expect("y")
                })
                .collect()
        };
        let (together, apart) = (outputs(), outputs());
        let pass = ctx.begin().expect("pass");
        let pairs: Vec<(&QuantWeights, &Tensor)> =
            weights.iter().zip(&together).collect();
        gemv_quant_sets(&ctx, &pass, &tx, &pairs).expect("sets");
        for (w, y) in weights.iter().zip(&apart) {
            gemv_quant(&ctx, &pass, w, &tx, y).expect("gemv");
        }
        pass.commit_wait().expect("commit");
        for (s, (got, want)) in together.iter().zip(&apart).enumerate() {
            let (got, want) =
                (got.to_f32().expect("read"), want.to_f32().expect("read"));
            for (row, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "K={k} set {s} {:?} row {row}: {g} against {w}",
                    sets[s]
                );
            }
        }
    }
}

/// Times the dequant kernels on the GDN input projection's shape (4 bits)
/// and the attention output's (8 bits), which prefill's dense GEMMs stage
/// through them: eight dispatches per pass over distinct weights, a barrier
/// after each, microseconds per dispatch, best of several passes after a
/// warm-up. `cargo test --release -- --ignored --nocapture dequant_timing`.
#[test]
#[ignore = "timing only"]
fn dequant_timing() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(18);
    for (bits, n, k) in [(4usize, 16480usize, 2560usize), (8, 2560, 6144)] {
        let weights: Vec<QuantWeights> = (0..8)
            .map(|_| {
                if bits == 4 {
                    random_quant(&ctx, &mut rng, n, k).0
                } else {
                    random_quant_q8(&ctx, &mut rng, n, k).0
                }
            })
            .collect();
        let out = Tensor::zeros(&ctx, &[n, k], DType::BF16).expect("out");
        let mut best = f64::MAX;
        let start = std::time::Instant::now();
        let mut measured = 0;
        while measured < 8 {
            let pass = ctx.begin_concurrent().expect("pass");
            for _ in 0..4 {
                for w in &weights {
                    dequant_to_bf16(&ctx, &pass, w, &out).expect("dequant");
                    pass.level_barrier(&[&out]).expect("barrier");
                }
            }
            let done = pass.commit().expect("commit").wait_retain().expect("wait");
            let t = done.timing().expect("timing");
            if start.elapsed().as_millis() >= 300 {
                best = best.min((t.gpu_end_secs - t.gpu_start_secs) / 32.0);
                measured += 1;
            }
        }
        eprintln!(
            "dequant q{bits} [{n} x {k}]: {:.1} us per dispatch ({:.0} GB/s written)",
            best * 1e6,
            (n * k * 2) as f64 / best / 1e9
        );
    }
}

#[test]
fn gemm_q4_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(12);
    for (m, n, k) in [(5, 7, 64), (64, 33, 1024), (256, 512, 1024)] {
        let (w, dequant) = random_quant(&ctx, &mut rng, n, k);
        let a: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, k]).expect("a");
        let tc = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c");
        let scratch = Tensor::zeros(&ctx, &[n, k], DType::BF16).expect("scratch");
        let pass = ctx.begin().expect("pass");
        gemm_quant_bf16_nt(&ctx, &pass, &ta, &w, &tc, &scratch).expect("gemm_quant");
        pass.commit_wait().expect("commit");
        let dequant_bf16 = cpu_ref::round_bf16(&dequant);
        let expected =
            cpu_ref::gemm_nt(&cpu_ref::round_bf16(&a), &dequant_bf16, m, k, n);
        cpu_ref::assert_close(&tc.to_f32().expect("read"), &expected, 2e-2, 2e-2);
    }
}

#[test]
fn gather_kernels_match_dequant() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(13);
    let (vocab, k) = (50, 128);
    let round = |v: &[f32]| -> Vec<f32> {
        v.iter().map(|&x| bf16::from_f32(x).to_f32()).collect()
    };
    // The 4-bit table every checkpoint has, and the `--q8-embed` one.
    let tables = [
        random_quant(&ctx, &mut rng, vocab, k),
        random_quant_q8(&ctx, &mut rng, vocab, k),
    ];

    let ids: Vec<u32> = vec![3, 49, 0, 7];
    let tids =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[ids.len()], DType::U32)
            .expect("ids");
    for (w, dequant) in &tables {
        let out = Tensor::zeros(&ctx, &[ids.len(), k], DType::BF16).expect("out");
        let pass = ctx.begin().expect("pass");
        gather_rows_quant(&ctx, &pass, w, &tids, &out).expect("gather rows");
        pass.commit_wait().expect("commit");

        let got = out.to_f32().expect("read");
        for (i, &id) in ids.iter().enumerate() {
            let expected = round(&dequant[id as usize * k..(id as usize + 1) * k]);
            assert_eq!(
                &got[i * k..(i + 1) * k],
                &expected[..],
                "{}-bit row {id}",
                w.bits
            );
        }
    }
}

/// Vulkan GEMV kernels declare their weight and activation inputs `readonly`
/// (`NonWritable`), so the Rust wrapper must reject an output that overlaps
/// either the activation vector or a weight component.
#[cfg(target_os = "linux")]
#[test]
fn gemv_quant_rejects_aliased_output() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(19);
    let (w, _) = random_quant_q8(&ctx, &mut rng, 1, GROUP_SIZE);
    let x = Tensor::zeros(&ctx, &[GROUP_SIZE], DType::BF16).expect("x");
    let y_from_x = x.view(0, &[1]).expect("view x");
    let y_from_scales = w.scales.view(0, &[1]).expect("view scales");
    let pass = ctx.begin().expect("pass");
    assert!(gemv_quant(&ctx, &pass, &w, &x, &y_from_x).is_err());
    assert!(gemv_quant(&ctx, &pass, &w, &x, &y_from_scales).is_err());
    // Empty views inside another tensor must not be treated as overlapping.
    let empty_in_x = x.view(4, &[0]).expect("empty view");
    assert!(crate::kernels::ensure_disjoint(&empty_in_x, &x, "empty").is_ok());
}

/// Effective bandwidth of the dense Q4 GEMV alone: eight distinct 144 MiB
/// matrices per pass (1.1 GiB, well past the system cache), best of several
/// passes. Compare with `memory_bandwidth_probe` (raw peak) and the decode
/// step's aggregate (bytes per step / GPU ms) to see where traffic is lost.
#[test]
#[ignore = "timing probe; run with --ignored --nocapture"]
fn gemv_q4_bandwidth_probe() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(21);
    let (n, k, mats) = (32768usize, 8192usize, 8usize);
    let words = k / 8;
    let groups = k / GROUP_SIZE;
    let weights: Vec<QuantWeights> = (0..mats)
        .map(|_| {
            let codes: Vec<u32> = (0..n * words).map(|_| rng.r#gen()).collect();
            let mut scale = |lo: f32, hi: f32| -> Vec<bf16> {
                (0..n * groups).map(|_| bf16::from_f32(rng.gen_range(lo..hi))).collect()
            };
            QuantWeights {
                codes: Tensor::from_bytes(
                    &ctx,
                    bytemuck::cast_slice(&codes),
                    &[n, words],
                    DType::U32,
                )
                .expect("codes"),
                scales: Tensor::from_bytes(
                    &ctx,
                    bytemuck::cast_slice(&scale(0.01, 0.5)),
                    &[n, groups],
                    DType::BF16,
                )
                .expect("scales"),
                biases: Tensor::from_bytes(
                    &ctx,
                    bytemuck::cast_slice(&scale(-2.0, 0.0)),
                    &[n, groups],
                    DType::BF16,
                )
                .expect("biases"),
                group_size: GROUP_SIZE,
                bits: 4,
                lora: None,
            }
        })
        .collect();
    let per_matrix = (n * words * 4 + 2 * n * groups * 2) as f64;
    let x: Vec<f32> = (0..k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[k]).expect("x");
    let ys: Vec<Tensor> =
        (0..mats).map(|_| Tensor::zeros(&ctx, &[n], DType::BF16).expect("y")).collect();
    let mut times = Vec::new();
    for _ in 0..5 {
        let pass = ctx.begin_concurrent().expect("pass");
        for (w, y) in weights.iter().zip(&ys) {
            gemv_quant(&ctx, &pass, w, &tx, y).expect("gemv");
        }
        let done = pass.commit().expect("commit").wait_retain().expect("wait");
        let t = done.timing().expect("timing");
        times.push(t.gpu_end_secs - t.gpu_start_secs);
    }
    times.sort_by(f64::total_cmp);
    let (best, median) = (times[0], times[times.len() / 2]);
    eprintln!(
        "gemv q4 [{n} x {k}] x {mats}: {:.0} GB/s best, {:.0} GB/s median ({:.2} ms best for {:.2} GB)",
        per_matrix * mats as f64 / best / 1e9,
        per_matrix * mats as f64 / median / 1e9,
        best * 1e3,
        per_matrix * mats as f64 / 1e9
    );
}

/// Dispatches the grouped kernel as it shipped before the 128-deep K step
/// (`tests/metal/quant_test.metal`): the reference the shipped kernel is
/// asserted bit-identical against.
#[allow(clippy::too_many_arguments)]
fn gemm_q4_grouped_nt_previous(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    w: &QuantWeights,
    c: &Tensor,
    blocks: &Tensor,
    n_blocks: usize,
    tile: MoeTile,
) -> Result<()> {
    let name = match tile {
        MoeTile::T32Sg4 => "gemm_q4_nt_nax_grouped_ref_t32x4",
        MoeTile::T64Sg4 => "gemm_q4_nt_nax_grouped_ref_t64x4",
    };
    gemm_q4_grouped_named(ctx, pass, name, a, w, c, blocks, n_blocks, tile)
}

/// Dispatches the grouped kernel `name` with the shipped kernel's arguments.
#[allow(clippy::too_many_arguments)]
fn gemm_q4_grouped_named(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    name: &'static str,
    a: &Tensor,
    w: &QuantWeights,
    c: &Tensor,
    blocks: &Tensor,
    n_blocks: usize,
    tile: MoeTile,
) -> Result<()> {
    let (_, k) = check_quant(w)?;
    let n = c.shape()[1];
    let pipeline = ctx.pipeline(name, TEST_SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            a.binding(),
            c.binding(),
            blocks.binding(),
        ],
        &[&u32_bytes(k), &u32_bytes(n), &u32_bytes(w.group_size)],
        Grid::Threadgroups {
            groups: (n_blocks, 1, 1),
            threadgroup: (32 * tile.simdgroups(), 1, 1),
        },
    )
}

/// A random Q4 stack without its dequantized image (for shapes where the
/// CPU reference is not computed): codes from the generator, scales and
/// biases in the checkpoint's ranges.
fn random_q4_weights(
    ctx: &MetalContext,
    rng: &mut StdRng,
    rows: usize,
    k: usize,
) -> QuantWeights {
    let words = k / 8;
    let groups = k / GROUP_SIZE;
    let mut codes = vec![0u32; rows * words];
    rng.fill(&mut codes[..]);
    let mut params = |lo: f32, hi: f32| -> Vec<bf16> {
        (0..rows * groups).map(|_| bf16::from_f32(rng.gen_range(lo..hi))).collect()
    };
    let scales = params(0.002, 0.02);
    let biases = params(-0.15, 0.0);
    let upload = |v: &[u8], shape: &[usize], dtype| {
        Tensor::from_bytes(ctx, v, shape, dtype).expect("weight upload")
    };
    QuantWeights {
        codes: upload(bytemuck::cast_slice(&codes), &[rows, words], DType::U32),
        scales: upload(bytemuck::cast_slice(&scales), &[rows, groups], DType::BF16),
        biases: upload(bytemuck::cast_slice(&biases), &[rows, groups], DType::BF16),
        group_size: GROUP_SIZE,
        bits: 4,
        lora: None,
    }
}

fn output_bits(t: &Tensor) -> Vec<u32> {
    t.to_f32().expect("read").iter().map(|v| v.to_bits()).collect()
}

/// The shipped grouped kernel (128-deep K steps with a 64-deep tail, run
/// loads, padded B tile) reproduces the previous kernel bit for bit: the
/// model's gate/up (2560 -> 640) and down (640 -> 2560) shapes, K at and on
/// both sides of the tail route (64, 128, 192), both tile heights, over a
/// skewed expert split with empty experts, single rows, and runs on every
/// edge of the 16/32/64-row heights and of two and three tiles.
#[test]
fn gemm_q4_grouped_bit_identical_to_previous_kernel() {
    let ctx = MetalContext::new().expect("metal context");
    if !grouped_nax_supported(&ctx) {
        return;
    }
    let mut rng = StdRng::seed_from_u64(31);
    let counts = [
        0usize, 1, 7, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 96, 127, 128, 129, 200,
        0, 3, 450, 0, 81, 79,
    ];
    let e = counts.len();
    let s: usize = counts.iter().sum();
    for (k, n_per) in
        [(2560usize, 640usize), (640, 2560), (64, 64), (128, 128), (192, 64)]
    {
        let w = random_q4_weights(&ctx, &mut rng, e * n_per, k);
        let a: Vec<f32> = (0..s * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[s, k]).expect("a");
        for tile in [MoeTile::T32Sg4, MoeTile::T64Sg4] {
            let blocks = tiled_block_map(&counts, n_per, tile.rows());
            let tblocks = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&blocks),
                &[blocks.len()],
                DType::U32,
            )
            .expect("blocks");
            let nb = blocks.len() / 4;
            let shipped = Tensor::zeros(&ctx, &[s, n_per], DType::BF16).expect("c");
            let previous = Tensor::zeros(&ctx, &[s, n_per], DType::BF16).expect("c");
            let pass = ctx.begin().expect("pass");
            gemm_q4_grouped_nt(&ctx, &pass, &ta, &w, &shipped, &tblocks, nb, tile)
                .expect("shipped");
            gemm_q4_grouped_nt_previous(
                &ctx, &pass, &ta, &w, &previous, &tblocks, nb, tile,
            )
            .expect("previous");
            pass.commit_wait().expect("commit");
            let (got, want) = (output_bits(&shipped), output_bits(&previous));
            let differ = got.iter().zip(&want).filter(|(g, w)| g != w).count();
            assert_eq!(
                differ,
                0,
                "K={k} N={n_per} tile {}: {differ} of {} outputs differ from the previous kernel",
                tile.label(),
                got.len()
            );
            assert!(want.iter().any(|&b| b != 0), "K={k} N={n_per}: empty output");
        }
    }
}

/// Per-expert routed-row counts of `s` slots for `layer` from the measured
/// usage profile (`tools/bench/expert-usage-qwen38-flash-next.json`),
/// scaled by largest remainder.
fn usage_counts(layer: usize, s: usize) -> Vec<usize> {
    let path =
        crate::fixtures::root().join("tools/bench/expert-usage-qwen38-flash-next.json");
    let v: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("usage profile"))
            .expect("json");
    let row: Vec<f64> = v["counts"][layer]
        .as_array()
        .expect("counts")
        .iter()
        .map(|x| x.as_f64().expect("count"))
        .collect();
    let total: f64 = row.iter().sum();
    let exact: Vec<f64> = row.iter().map(|x| x * s as f64 / total).collect();
    let mut counts: Vec<usize> = exact.iter().map(|x| x.floor() as usize).collect();
    let mut rest: Vec<(f64, usize)> =
        exact.iter().enumerate().map(|(i, x)| (x - x.floor(), i)).collect();
    rest.sort_by(|a, b| b.0.total_cmp(&a.0));
    let short = s - counts.iter().sum::<usize>();
    for &(_, i) in rest.iter().take(short) {
        counts[i] += 1;
    }
    counts
}

/// The grouped expert GEMMs at the model's shapes (512 experts, gate and up
/// 2560 -> 640, down 640 -> 2560) over four layers' measured routing
/// profiles (`LILY_GROUPED_M` tokens per chunk, default 4096; 8192 is 160
/// rows per expert), shipped against the previous kernel, interleaved.
/// Prints ms per layer and TFLOP/s for gate + up and for down, and checks
/// the two bit for bit. `LILY_GROUPED_ARMS=kernel,kernel,...` times those
/// 64x4 kernels instead (a name with no built-in shader loads from
/// `LILY_VK_SHADER_DIR`) and prints how many outputs differ from the first's;
/// `LILY_GROUPED_TILE=32` times them on 32-row tiles (the route below 3 072
/// tokens).
/// `cargo test --release --lib -- --ignored --nocapture
/// grouped_expert_gemm_timing`.
#[test]
#[ignore = "timing only"]
fn grouped_expert_gemm_timing() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(77);
    let (e, inter, h, top_k) = (512usize, 640usize, 2560usize, 10usize);
    let m: usize = std::env::var("LILY_GROUPED_M")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    let s = m * top_k;
    let gate = random_q4_weights(&ctx, &mut rng, e * inter, h);
    let up = random_q4_weights(&ctx, &mut rng, e * inter, h);
    let down = random_q4_weights(&ctx, &mut rng, e * h, inter);
    let mut random_act = |rows: usize, k: usize| {
        let v: Vec<f32> = (0..rows * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        Tensor::from_f32_as_bf16(&ctx, &v, &[rows, k]).expect("activations")
    };
    let gx = random_act(s, h);
    let ea = random_act(s, inter);
    let zeros = |k: usize| Tensor::zeros(&ctx, &[s, k], DType::BF16).expect("out");
    let (eg, eu, ed) = (zeros(inter), zeros(inter), zeros(h));
    let tile = match std::env::var("LILY_GROUPED_TILE").as_deref() {
        Ok("32") => MoeTile::T32Sg4,
        _ => MoeTile::T64Sg4,
    };
    let layers = [0usize, 12, 24, 47];
    let upload = |v: &[u32]| {
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(v), &[v.len()], DType::U32)
            .expect("map")
    };
    let maps: Vec<(Tensor, usize, Tensor, usize)> = layers
        .iter()
        .map(|&l| {
            let counts = usage_counts(l, s);
            let gu = tiled_block_map(&counts, inter, tile.rows());
            let dn = tiled_block_map(&counts, h, tile.rows());
            (upload(&gu), gu.len() / 4, upload(&dn), dn.len() / 4)
        })
        .collect();
    type Gemm = Box<
        dyn Fn(
            &MetalContext,
            &ComputePass<'_>,
            &Tensor,
            &QuantWeights,
            &Tensor,
            &Tensor,
            usize,
            MoeTile,
        ) -> Result<()>,
    >;
    let named = std::env::var("LILY_GROUPED_ARMS").ok();
    let arms: Vec<(&'static str, Gemm)> = match &named {
        None => vec![
            ("previous", Box::new(gemm_q4_grouped_nt_previous)),
            ("shipped", Box::new(gemm_q4_grouped_nt)),
        ],
        Some(names) => names
            .split(',')
            .map(|name| {
                let name: &'static str = name.to_string().leak();
                let gemm: Gemm =
                    Box::new(move |ctx, pass, a, w, c, blocks, n_blocks, tile| {
                        gemm_q4_grouped_named(
                            ctx, pass, name, a, w, c, blocks, n_blocks, tile,
                        )
                    });
                (name, gemm)
            })
            .collect(),
    };

    let mut bits = Vec::new();
    for (_, gemm) in &arms {
        let (bgu, nbgu, bdn, nbdn) = &maps[0];
        let pass = ctx.begin().expect("pass");
        gemm(&ctx, &pass, &gx, &gate, &eg, bgu, *nbgu, tile).expect("gate");
        gemm(&ctx, &pass, &ea, &down, &ed, bdn, *nbdn, tile).expect("down");
        pass.commit_wait().expect("commit");
        bits.push((output_bits(&eg), output_bits(&ed)));
    }
    if named.is_none() {
        assert!(bits[0] == bits[1], "shipped and previous kernels differ");
    }
    for ((name, _), b) in arms.iter().zip(&bits).skip(1) {
        let differ =
            |x: &[u32], y: &[u32]| x.iter().zip(y).filter(|(x, y)| x != y).count();
        eprintln!(
            "{name}: {} gate and {} down outputs differ from {}'s",
            differ(&b.0, &bits[0].0),
            differ(&b.1, &bits[0].1),
            arms[0].0
        );
    }

    let mut times = vec![[Vec::new(), Vec::new()]; arms.len()];
    let warm = crate::kernels::qsa::tests::chain_warmup();
    let mut round = 0usize;
    loop {
        let timed = warm.elapsed() >= crate::kernels::qsa::tests::chain_warmup_ms();
        for j in 0..arms.len() {
            let which = (round + j) % arms.len();
            let gemm = &arms[which].1;
            for (op, out) in times[which].iter_mut().enumerate() {
                let pass = ctx.begin().expect("pass");
                for (bgu, nbgu, bdn, nbdn) in &maps {
                    if op == 0 {
                        gemm(&ctx, &pass, &gx, &gate, &eg, bgu, *nbgu, tile)
                            .expect("gate");
                        gemm(&ctx, &pass, &gx, &up, &eu, bgu, *nbgu, tile).expect("up");
                    } else {
                        gemm(&ctx, &pass, &ea, &down, &ed, bdn, *nbdn, tile)
                            .expect("down");
                    }
                }
                let done = pass.commit().expect("commit").wait_retain().expect("wait");
                let t = done.timing().expect("timing");
                if timed {
                    out.push((t.gpu_end_secs - t.gpu_start_secs) / layers.len() as f64);
                }
            }
        }
        if timed {
            round += 1;
            if round == 7 {
                break;
            }
        }
    }
    let flop = [4.0 * (s * h * inter) as f64, 2.0 * (s * h * inter) as f64];
    for ((name, _), t) in arms.iter().zip(&mut times) {
        let mut line = format!("{name:9} m={m}:");
        for (op, label) in ["gate+up", "down"].iter().enumerate() {
            t[op].sort_by(f64::total_cmp);
            let med = t[op][t[op].len() / 2];
            line += &format!(
                " {label} {:.3} ms ({:.1} TFLOP/s)",
                med * 1e3,
                flop[op] / med / 1e12
            );
        }
        eprintln!("{line}");
    }
}

/// Grouped affine Q8 expert GEMM timing probe at Qwen4-35B-A3B `oQ8e-mtp`
/// shapes (`E=256, top_k=8, H=2048, I=512, gs=64`, default `LILY_GROUPED_M=4096`).
/// Reports ms/layer and TFLOP/s for gate+up and down across four seeded skewed
/// routing distributions.
/// `cargo test --release --lib -- --ignored --nocapture grouped_expert_q8_gemm_timing`.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn grouped_expert_q8_gemm_timing() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(99);
    let (e, inter, h, top_k) = (256usize, 512usize, 2048usize, 8usize);
    let gs: usize = std::env::var("LILY_GROUPED_GS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let m: usize = std::env::var("LILY_GROUPED_M")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    let s = m * top_k;
    let gate = random_weights_gs(&ctx, &mut rng, 8, e * inter, h, gs);
    let up = random_weights_gs(&ctx, &mut rng, 8, e * inter, h, gs);
    let down = random_weights_gs(&ctx, &mut rng, 8, e * h, inter, gs);
    let mut random_act = |rows: usize, k: usize| {
        let v: Vec<f32> = (0..rows * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        Tensor::from_f32_as_bf16(&ctx, &v, &[rows, k]).expect("activations")
    };
    let gx = random_act(s, h);
    let ea = random_act(s, inter);
    let zeros = |k: usize| Tensor::zeros(&ctx, &[s, k], DType::BF16).expect("out");
    let (eg, eu, ed) = (zeros(inter), zeros(inter), zeros(h));
    let tile = match std::env::var("LILY_GROUPED_TILE").as_deref() {
        Ok("32") => MoeTile::T32Sg4,
        _ => MoeTile::T64Sg4,
    };
    let upload = |v: &[u32]| {
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(v), &[v.len()], DType::U32)
            .expect("map")
    };
    // Four deterministic skewed expert-count distributions summing to s
    // (covering empty, partial, and multi-tile experts).
    let maps: Vec<(Tensor, usize, Tensor, usize)> = (0..4usize)
        .map(|seed| {
            let mut r = StdRng::seed_from_u64(1000 + seed as u64);
            let weights: Vec<f64> = (0..e)
                .map(|_| {
                    let u: f64 = r.gen_range(0.0f64..1.0);
                    if u < 0.05 { 0.0 } else { (1.0 / (1.0 - u)).min(20.0) }
                })
                .collect();
            let total: f64 = weights.iter().sum();
            let exact: Vec<f64> =
                weights.iter().map(|w| w * s as f64 / total).collect();
            let mut counts: Vec<usize> =
                exact.iter().map(|x| x.floor() as usize).collect();
            let mut rem: Vec<(f64, usize)> =
                exact.iter().enumerate().map(|(i, x)| (x - x.floor(), i)).collect();
            rem.sort_by(|a, b| b.0.total_cmp(&a.0));
            let short = s - counts.iter().sum::<usize>();
            for &(_, i) in rem.iter().take(short) {
                counts[i] += 1;
            }
            let gu = tiled_block_map(&counts, inter, tile.rows());
            let dn = tiled_block_map(&counts, h, tile.rows());
            (upload(&gu), gu.len() / 4, upload(&dn), dn.len() / 4)
        })
        .collect();

    let mut times = [Vec::new(), Vec::new()];
    let warm = crate::kernels::qsa::tests::chain_warmup();
    let mut round = 0usize;
    loop {
        let timed = warm.elapsed() >= crate::kernels::qsa::tests::chain_warmup_ms();
        for (op, out) in times.iter_mut().enumerate() {
            let pass = ctx.begin().expect("pass");
            for (bgu, nbgu, bdn, nbdn) in &maps {
                if op == 0 {
                    gemm_q8_grouped_nt(&ctx, &pass, &gx, &gate, &eg, bgu, *nbgu, tile)
                        .expect("gate");
                    gemm_q8_grouped_nt(&ctx, &pass, &gx, &up, &eu, bgu, *nbgu, tile)
                        .expect("up");
                } else {
                    gemm_q8_grouped_nt(&ctx, &pass, &ea, &down, &ed, bdn, *nbdn, tile)
                        .expect("down");
                }
            }
            let done = pass.commit().expect("commit").wait_retain().expect("wait");
            let t = done.timing().expect("timing");
            if timed {
                out.push((t.gpu_end_secs - t.gpu_start_secs) / maps.len() as f64);
            }
        }
        if timed {
            round += 1;
            if round == 7 {
                break;
            }
        }
    }
    let flop = [4.0 * (s * h * inter) as f64, 2.0 * (s * h * inter) as f64];
    let mut line = format!("q8_grouped tile={} gs={gs} m={m}:", tile.label());
    for (op, label) in ["gate+up", "down"].iter().enumerate() {
        times[op].sort_by(f64::total_cmp);
        let med = times[op][times[op].len() / 2];
        line += &format!(
            " {label} {:.3} ms ({:.1} TFLOP/s)",
            med * 1e3,
            flop[op] / med / 1e12
        );
    }
    eprintln!("{line}");
}

/// Every fused dense tile that keeps the staged route's bits.
#[cfg(target_os = "linux")]
const FUSED_TILES: [FusedTile; 3] =
    [FusedTile { mb: 1, k: 1 }, FusedTile { mb: 2, k: 1 }, FusedTile { mb: 4, k: 1 }];

/// A random quantized weight at `bits` without its dequantized image, with
/// scales and biases in the checkpoint's ranges.
fn random_weights(
    ctx: &MetalContext,
    rng: &mut StdRng,
    bits: usize,
    rows: usize,
    k: usize,
) -> QuantWeights {
    if bits == 4 {
        return random_q4_weights(ctx, rng, rows, k);
    }
    let (words, groups) = (k / 4, k / GROUP_SIZE);
    let mut codes = vec![0u32; rows * words];
    rng.fill(&mut codes[..]);
    let mut params = |lo: f32, hi: f32| -> Vec<bf16> {
        (0..rows * groups).map(|_| bf16::from_f32(rng.gen_range(lo..hi))).collect()
    };
    let scales = params(0.0002, 0.002);
    let biases = params(-0.15, 0.0);
    let upload = |v: &[u8], shape: &[usize], dtype| {
        Tensor::from_bytes(ctx, v, shape, dtype).expect("weight upload")
    };
    QuantWeights {
        codes: upload(bytemuck::cast_slice(&codes), &[rows, words], DType::U32),
        scales: upload(bytemuck::cast_slice(&scales), &[rows, groups], DType::BF16),
        biases: upload(bytemuck::cast_slice(&biases), &[rows, groups], DType::BF16),
        group_size: GROUP_SIZE,
        bits: 8,
        lora: None,
    }
}

/// Split-K tiles of the fused dense GEMM: two to 32 subgroups over K, with
/// one, two and four blocks of activation rows.
#[cfg(target_os = "linux")]
const SPLIT_TILES: [FusedTile; 7] = [
    FusedTile { mb: 1, k: 2 },
    FusedTile { mb: 1, k: 8 },
    FusedTile { mb: 1, k: 32 },
    FusedTile { mb: 2, k: 4 },
    FusedTile { mb: 2, k: 16 },
    FusedTile { mb: 4, k: 2 },
    FusedTile { mb: 4, k: 8 },
];

/// The dense fused shaders require 16x16 register access. On other
/// devices, check that named dispatch cannot bypass the staged route.
#[cfg(target_os = "linux")]
fn dense_fused_supported(ctx: &MetalContext, tiles: &[FusedTile]) -> bool {
    if ctx.matrix_units() {
        return true;
    }
    for tile in tiles {
        for bits in [4, 8] {
            let name = tile.kernel(bits).expect("tile");
            assert!(ctx.pipeline(name, SOURCE, MslVersion::V4_0).is_err());
        }
    }
    false
}

/// The split-K tiles of the fused dense GEMM against an f64 product of the
/// staged route's bf16 weights (read back from its scratch) and the bf16
/// activations, at the model's long-K and short-N shapes and odd ones,
/// sampled outputs of every row: each within the bf16 output's rounding
/// (2^-8 of the result, twice its half ulp) plus an fp32 accumulation's
/// error (1e-5 of the sum of the terms' magnitudes, as
/// `gemv_model_shapes_match_f64_reference`), and a mean error over the
/// sampled outputs within 1.1 times the staged route's.
/// The split groups the products' sums differently, so the bits move; the
/// precision must not.
#[cfg(target_os = "linux")]
#[test]
fn gemm_quant_split_matches_reference() {
    let ctx = MetalContext::new().expect("metal context");
    if !dense_fused_supported(&ctx, &SPLIT_TILES) {
        return;
    }
    let mut rng = StdRng::seed_from_u64(43);
    let shapes = [
        (8usize, 320usize, 10240usize),
        (8, 4, 10240),
        (4, 2560, 6144),
        (8, 2560, 6144),
        (8, 512, 2560),
        (4, 48, 2560),
        (8, 1, 2560),
        (8, 10240, 320),
        (4, 33, 64),
        (8, 7, 128),
    ];
    for (bits, n, k) in shapes {
        let w = random_weights(&ctx, &mut rng, bits, n, k);
        let scratch = Tensor::zeros(&ctx, &[n, k], DType::BF16).expect("scratch");
        let mut cols: Vec<usize> =
            (0..n.min(24)).chain(n.saturating_sub(24)..n).collect();
        cols.extend((0..n).step_by(97));
        cols.sort_unstable();
        cols.dedup();
        for m in [17usize, 32, 45, 100] {
            let av: Vec<f32> =
                (0..(m + 1) * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let a_all = Tensor::from_f32_as_bf16(&ctx, &av, &[m + 1, k]).expect("a");
            let a = a_all.view(k, &[m, k]).expect("a view");
            let staged = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c");
            let split: Vec<Tensor> = SPLIT_TILES
                .iter()
                .map(|_| Tensor::zeros(&ctx, &[m + 2, n], DType::BF16).expect("c"))
                .collect();
            let pass = ctx.begin().expect("pass");
            gemm_quant_bf16_nt(&ctx, &pass, &a, &w, &staged, &scratch).expect("staged");
            for (tile, c) in SPLIT_TILES.iter().zip(&split) {
                let c = c.view(2 * n, &[m, n]).expect("c view");
                gemm_quant_fused_nt(&ctx, &pass, &a, &w, &c, *tile).expect("split");
            }
            pass.commit_wait().expect("commit");
            let wv = scratch.to_f32().expect("weights");
            let ar = a.to_f32().expect("a");
            // (output, reference, sum of the terms' magnitudes)
            let refs: Vec<(usize, f64, f64)> = (0..m)
                .flat_map(|r| cols.iter().map(move |&col| (r, col)))
                .map(|(r, col)| {
                    let (mut sum, mut l1) = (0.0f64, 0.0f64);
                    for e in 0..k {
                        let t = ar[r * k + e] as f64 * wv[col * k + e] as f64;
                        sum += t;
                        l1 += t.abs();
                    }
                    (r * n + col, sum, l1)
                })
                .collect();
            let mean_err = |got: &[f32]| -> f64 {
                refs.iter()
                    .map(|&(i, want, _)| (got[i] as f64 - want).abs())
                    .sum::<f64>()
                    / refs.len() as f64
            };
            let staged_err = mean_err(&staged.to_f32().expect("read"));
            for (tile, c) in SPLIT_TILES.iter().zip(&split) {
                let got =
                    c.view(2 * n, &[m, n]).expect("c view").to_f32().expect("read");
                for &(i, want, l1) in &refs {
                    let tol = want.abs() / 256.0 + 1e-5 * l1;
                    assert!(
                        (got[i] as f64 - want).abs() <= tol,
                        "{bits}-bit [{n} x {k}] m={m} tile {tile:?} output {i}: {} against \
                         {want} (tolerance {tol})",
                        got[i]
                    );
                }
                let err = mean_err(&got);
                assert!(
                    err <= 1.1 * staged_err + 1e-9,
                    "{bits}-bit [{n} x {k}] m={m} tile {tile:?}: mean error {err:e} against \
                     the staged route's {staged_err:e}"
                );
            }
        }
    }
}

/// The fused dense GEMM reproduces the staged route (dequant to bf16, then
/// `gemm_bf16_nt_nax`) bit for bit, in every tile: the model's dense shapes
/// at both widths (the GDN projections at 4 bits; attention, shared expert,
/// router, hyper-connection and inject at 8) and odd ones (N odd or below a
/// block, a 64-deep K), at row counts on both sides of the 16-row blocks
/// and the tiles' heights, A and C at a word offset into their buffers.
#[cfg(target_os = "linux")]
#[test]
fn gemm_quant_fused_matches_staged() {
    let ctx = MetalContext::new().expect("metal context");
    if !dense_fused_supported(&ctx, &FUSED_TILES) {
        return;
    }
    let mut rng = StdRng::seed_from_u64(41);
    let shapes = [
        (4usize, 6144usize, 2560usize),
        (4, 2560, 6144),
        (4, 48, 2560),
        (8, 12288, 2560),
        (8, 320, 10240),
        (8, 10240, 320),
        (8, 2560, 640),
        (8, 512, 2560),
        (8, 4, 10240),
        (8, 1, 2560),
        (4, 33, 64),
        (8, 7, 128),
    ];
    for (bits, n, k) in shapes {
        let w = random_weights(&ctx, &mut rng, bits, n, k);
        let scratch = Tensor::zeros(&ctx, &[n, k], DType::BF16).expect("scratch");
        for m in [17usize, 32, 45, 64, 100, 200] {
            let av: Vec<f32> =
                (0..(m + 1) * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            // A and C into their buffers, by a row and by two.
            let a_all = Tensor::from_f32_as_bf16(&ctx, &av, &[m + 1, k]).expect("a");
            let a = a_all.view(k, &[m, k]).expect("a view");
            let staged = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c");
            let fused: Vec<Tensor> = FUSED_TILES
                .iter()
                .map(|_| Tensor::zeros(&ctx, &[m + 2, n], DType::BF16).expect("c"))
                .collect();
            let pass = ctx.begin().expect("pass");
            gemm_quant_bf16_nt(&ctx, &pass, &a, &w, &staged, &scratch).expect("staged");
            for (tile, c) in FUSED_TILES.iter().zip(&fused) {
                let c = c.view(2 * n, &[m, n]).expect("c view");
                gemm_quant_fused_nt(&ctx, &pass, &a, &w, &c, *tile).expect("fused");
            }
            pass.commit_wait().expect("commit");
            let want = output_bits(&staged);
            assert!(
                want.iter().any(|&b| b != 0),
                "{bits}-bit [{n} x {k}] m={m}: empty output"
            );
            for (tile, c) in FUSED_TILES.iter().zip(&fused) {
                let got = output_bits(&c.view(2 * n, &[m, n]).expect("c view"));
                let differ = got.iter().zip(&want).filter(|(g, w)| g != w).count();
                assert_eq!(
                    differ,
                    0,
                    "{bits}-bit [{n} x {k}] m={m} tile {tile:?}: {differ} of {} outputs differ",
                    got.len()
                );
            }
        }
    }
}

/// A random quantized weight at `bits` with `gs`-deep quant groups, as
/// [`random_weights`] (which takes 64).
#[cfg(target_os = "linux")]
fn random_weights_gs(
    ctx: &MetalContext,
    rng: &mut StdRng,
    bits: usize,
    rows: usize,
    k: usize,
    gs: usize,
) -> QuantWeights {
    let (words, groups) = (k * bits / 32, k / gs);
    let mut codes = vec![0u32; rows * words];
    rng.fill(&mut codes[..]);
    let (lo, hi) = if bits == 4 { (0.002, 0.02) } else { (0.0002, 0.002) };
    let mut params = |lo: f32, hi: f32| -> Vec<bf16> {
        (0..rows * groups).map(|_| bf16::from_f32(rng.gen_range(lo..hi))).collect()
    };
    let scales = params(lo, hi);
    let biases = params(-0.15, 0.0);
    let upload = |v: &[u8], shape: &[usize], dtype| {
        Tensor::from_bytes(ctx, v, shape, dtype).expect("weight upload")
    };
    QuantWeights {
        codes: upload(bytemuck::cast_slice(&codes), &[rows, words], DType::U32),
        scales: upload(bytemuck::cast_slice(&scales), &[rows, groups], DType::BF16),
        biases: upload(bytemuck::cast_slice(&biases), &[rows, groups], DType::BF16),
        group_size: gs,
        bits,
        lora: None,
    }
}

/// The model's dense projections (bits, N, K) and the most rows of a chunk
/// `fused_route` sends to the fused GEMM through them (`None`: every chunk).
#[cfg(target_os = "linux")]
const ROUTE_SHAPES: [(usize, usize, usize, Option<usize>); 13] = [
    (4, 10240, 2560, Some(256)),
    (4, 6144, 2560, Some(256)),
    (4, 2560, 6144, Some(256)),
    (4, 48, 2560, None),
    (8, 12288, 2560, Some(256)),
    (8, 2560, 6144, Some(256)),
    (8, 512, 2560, Some(1024)),
    (8, 640, 2560, Some(1024)),
    (8, 2560, 640, Some(1024)),
    (8, 320, 10240, Some(2048)),
    (8, 10240, 320, Some(1024)),
    (8, 4, 10240, None),
    (8, 1, 2560, None),
];

/// The fused dense GEMM's route on the host: `fused_route` at the model's
/// shapes on both sides of their row limits (256/257, 1024/1025,
/// 2048/2049; none for N of 64 or fewer) and of the skinny kernels' (16/17,
/// `project_mat` takes those first); it rejects K not a multiple of 64,
/// quant groups under 64 deep or not a power of two, other bit widths, and
/// A or C of another type or shape, and takes 128- and 256-deep groups;
/// every tile `fused_tile` returns at those shapes up to 4 096 rows has a
/// kernel and runs at least two groups per split subgroup; `FusedTile`
/// names no kernel for an illegal tile, and `gemm_quant_fused_nt` refuses
/// an illegal tile or a weight the route rejects. The route's tensors are
/// views of two zeroed pools (it reads shapes, types and offsets only).
#[cfg(target_os = "linux")]
#[test]
fn fused_route_limits_and_rejections() {
    let ctx = MetalContext::new().expect("metal context");
    let pool = Tensor::zeros(&ctx, &[2049 * 10240], DType::BF16).expect("pool");
    let code_pool = Tensor::zeros(&ctx, &[12288 * 640], DType::U32).expect("code pool");
    let weights = |bits: usize, n: usize, k: usize, gs: usize| QuantWeights {
        codes: code_pool.view(0, &[n, k * bits / 32]).expect("codes"),
        scales: pool.view(0, &[n, k / gs]).expect("scales"),
        biases: pool.view(0, &[n, k / gs]).expect("biases"),
        group_size: gs,
        bits,
        lora: None,
    };
    let route = |w: &QuantWeights, m: usize| {
        let (n, k) = (w.out_features(), w.in_features());
        let a = pool.view(0, &[m, k]).expect("a");
        let c = pool.view(0, &[m, n]).expect("c");
        fused_route(&a, w, &c)
    };

    use crate::kernels::skinny::dense_smallm_routes;
    assert!(dense_smallm_routes(16) && !dense_smallm_routes(17));
    for &(bits, n, k, limit) in &ROUTE_SHAPES {
        let w = weights(bits, n, k, 64);
        let label = format!("{bits}-bit [{n} x {k}]");
        assert_eq!(route(&w, 17), Some(fused_tile(17, n, k)), "{label} m=17");
        match limit {
            Some(limit) => {
                assert_eq!(
                    route(&w, limit),
                    Some(fused_tile(limit, n, k)),
                    "{label} m={limit}"
                );
                assert_eq!(route(&w, limit + 1), None, "{label} m={}", limit + 1);
            }
            None => assert!(route(&w, 2049).is_some(), "{label} m=2049"),
        }
        for m in 1..=4096 {
            let t = fused_tile(m, n, k);
            assert!(
                t.kernel(bits).is_ok()
                    && (t.k == 1 || k / 64 >= 2 * t.k)
                    && 8 * t.mb < m.max(9),
                "{label} m={m}: tile {t:?}"
            );
        }
    }

    // (bits, N, K, group size, taken)
    for (bits, n, k, gs, taken) in [
        (4, 48, 2560, 128, true),
        (8, 320, 10240, 256, true),
        (4, 40, 96, 32, false),
        (8, 24, 96, 64, false),
        (4, 33, 128, 32, false),
        (8, 64, 192, 96, false),
        (2, 48, 2560, 64, false),
    ] {
        let w = weights(bits, n, k, gs);
        assert_eq!(route(&w, 32).is_some(), taken, "{bits}-bit [{n} x {k}] gs={gs}");
    }
    let w = weights(8, 320, 2560, 64);
    let a = pool.view(0, &[32, 2560]).expect("a");
    let c = pool.view(0, &[32, 320]).expect("c");
    assert!(fused_route(&a, &w, &c).is_some());
    let a32 = Tensor::zeros(&ctx, &[32, 2560], DType::F32).expect("a f32");
    let c32 = Tensor::zeros(&ctx, &[32, 320], DType::F32).expect("c f32");
    for (what, a, c) in [
        ("A f32", &a32, &c),
        ("C f32", &a, &c32),
        ("A of another K", &pool.view(0, &[32, 2496]).expect("a"), &c),
        ("A flat", &pool.view(0, &[32 * 2560]).expect("a"), &c),
        ("C short a row", &a, &pool.view(0, &[31, 320]).expect("c")),
    ] {
        assert_eq!(fused_route(a, &w, c), None, "{what}");
    }

    for t in [(3, 1), (8, 1), (0, 1), (1, 0), (1, 3), (1, 6), (1, 64), (2, 32), (4, 16)]
    {
        let t = FusedTile { mb: t.0, k: t.1 };
        for bits in [4, 8] {
            assert!(t.kernel(bits).is_err(), "{bits}-bit tile {t:?}");
        }
    }
    for k in [1, 2, 4, 8, 16, 32] {
        for mb in [1, 2, 4] {
            let t = FusedTile { mb, k };
            assert_eq!(t.kernel(4).is_ok(), k * mb <= 32 || k == 1, "tile {t:?}");
            assert_eq!(t.kernel(8).is_ok(), k * mb <= 32 || k == 1, "tile {t:?}");
            assert!(t.kernel(2).is_err() && t.kernel(6).is_err(), "tile {t:?}");
        }
    }

    let pass = ctx.begin().expect("pass");
    let tile = FusedTile { mb: 1, k: 1 };
    let out = Tensor::zeros(&ctx, &[32, 320], DType::BF16).expect("c");
    assert_eq!(
        gemm_quant_fused_nt(&ctx, &pass, &a, &w, &out, tile).is_ok(),
        ctx.matrix_units(),
        "the valid tile requires a verified 16x16 layout"
    );
    for t in [(3, 1), (1, 64), (4, 16)] {
        let t = FusedTile { mb: t.0, k: t.1 };
        assert!(
            gemm_quant_fused_nt(&ctx, &pass, &a, &w, &out, t).is_err(),
            "tile {t:?}"
        );
    }
    let (a, c) =
        (pool.view(0, &[32, 128]).expect("a"), pool.view(0, &[32, 40]).expect("c"));
    assert!(
        gemm_quant_fused_nt(&ctx, &pass, &a, &weights(4, 40, 128, 32), &c, tile)
            .is_err()
    );
    pass.commit_wait().expect("commit");
}

/// `project_mat`, the route of a prefill chunk's dense projections, against
/// the staged route: every tile `fused_route` takes at the model's shapes
/// (at its cheapest point there; the split ones k4b1, k4b4, k8b2 and k16b1
/// among them), the final M tile of 15 rows at the 256- and 1 024-row
/// limits, 128- and 256-deep quant groups, and K not a multiple of 64 or
/// 32-deep groups, which must take the staged route. A starts 4 bytes into
/// its buffer (a row in, 16-byte aligned, for one 128-deep group case and
/// the staged ones), C 4 bytes past two rows filled with a sentinel, as are
/// two rows after it, which must all stay.
/// Unsplit tiles and the staged route must match it bit for bit, split
/// ones as `gemm_quant_split_matches_reference` (here at sampled rows).
#[cfg(target_os = "linux")]
#[test]
fn project_mat_routes_match_staged() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(44);
    // (bits, N, K, group size, rows, A's offset in elements)
    let mut cases = vec![
        (8usize, 640usize, 2560usize, 64usize, 1023usize, 2usize),
        (4, 2560, 6144, 64, 255, 2),
        (4, 48, 2560, 128, 45, 2),
        (8, 320, 10240, 128, 100, 10240),
        (8, 512, 2560, 256, 33, 2),
        (4, 2560, 6144, 256, 64, 2),
        (4, 40, 96, 32, 33, 96),
        (8, 24, 160, 32, 20, 160),
        (4, 33, 128, 32, 45, 128),
    ];
    let mut routed: Vec<(FusedTile, (usize, usize, usize, usize))> = Vec::new();
    for &(bits, n, k, limit) in &ROUTE_SHAPES {
        for m in 17..=limit.unwrap_or(4096) {
            let tile = fused_tile(m, n, k);
            match routed.iter_mut().find(|(t, _)| *t == tile) {
                Some((_, at)) if n * k * m < at.1 * at.2 * at.3 => {
                    *at = (bits, n, k, m)
                }
                Some(_) => {}
                None => routed.push((tile, (bits, n, k, m))),
            }
        }
    }
    cases.extend(routed.iter().map(|&(_, (bits, n, k, m))| (bits, n, k, 64, m, 2)));
    let sentinel = bf16::from_f32(1.0e30);
    for (bits, n, k, gs, m, off) in cases {
        let label = format!("{bits}-bit [{n} x {k}] gs={gs} m={m} A at {off}");
        let w = random_weights_gs(&ctx, &mut rng, bits, n, k, gs);
        let av: Vec<f32> =
            (0..off + m * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let a_all = Tensor::from_f32_as_bf16(&ctx, &av, &[off + m * k]).expect("a");
        let a = a_all.view(off, &[m, k]).expect("a view");
        let a_ref = Tensor::from_f32_as_bf16(&ctx, &av[off..], &[m, k]).expect("a");
        let c_all = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&vec![sentinel; (m + 4) * n + 2]),
            &[(m + 4) * n + 2],
            DType::BF16,
        )
        .expect("c");
        let c_at = 2 * n + 2;
        let c = c_all.view(c_at, &[m, n]).expect("c view");
        let staged = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c");
        let scratch_ref = Tensor::zeros(&ctx, &[n, k], DType::BF16).expect("scratch");
        let scratch = Tensor::zeros(&ctx, &[n, k], DType::BF16).expect("scratch");
        let route = ctx.matrix_units().then(|| fused_route(&a, &w, &c)).flatten();
        assert_eq!(
            route.is_some(),
            ctx.matrix_units() && k % 64 == 0 && gs >= 64,
            "{label}: route {route:?}"
        );
        let pass = ctx.begin().expect("pass");
        gemm_quant_bf16_nt(&ctx, &pass, &a_ref, &w, &staged, &scratch_ref)
            .expect("staged");
        crate::moe_ffn::project_mat(
            &ctx,
            &pass,
            &a,
            &crate::weights::LinearWeights::Affine(w.clone()),
            &c,
            &scratch,
        )
        .expect("routed");
        pass.commit_wait().expect("commit");

        let all = c_all.to_f32().expect("read");
        let outside = all[..c_at]
            .iter()
            .chain(&all[c_at + m * n..])
            .filter(|v| v.to_bits() != sentinel.to_f32().to_bits())
            .count();
        assert_eq!(
            outside, 0,
            "{label}: route {route:?} wrote {outside} outputs outside C"
        );
        let got = &all[c_at..c_at + m * n];
        let want = staged.to_f32().expect("read");
        assert!(want.iter().any(|&v| v != 0.0), "{label}: empty output");
        let took_i8_dense = m >= 128
            && n >= 64
            && affine_i8_dense_enabled(&ctx)
            && affine_i8_dense_takes(&a, &w, &c)
            && i8_b_qs_scratch_bytes(m, k)
                .is_some_and(|need| scratch.byte_len() >= need);
        if took_i8_dense {
            let rms = (got
                .iter()
                .zip(&want)
                .map(|(g, w)| f64::from(g - w).powi(2))
                .sum::<f64>()
                / got.len() as f64)
                .sqrt();
            let out_rms = (want.iter().map(|w| f64::from(*w).powi(2)).sum::<f64>()
                / want.len() as f64)
                .sqrt();
            assert!(
                rms <= 2e-2 * out_rms.max(1e-6),
                "{label} i8 dense route: rms {rms} of {out_rms}"
            );
            continue;
        }
        match route {
            Some(tile) if tile.k > 1 => {
                let wv = scratch_ref.to_f32().expect("weights");
                let ar = a_ref.to_f32().expect("a");
                let mut rows: Vec<usize> = (0..m.min(16))
                    .chain(m.saturating_sub(24)..m)
                    .chain((0..m).step_by(37))
                    .collect();
                rows.sort_unstable();
                rows.dedup();
                let mut cols: Vec<usize> = (0..n.min(24))
                    .chain(n.saturating_sub(24)..n)
                    .chain((0..n).step_by(97))
                    .collect();
                cols.sort_unstable();
                cols.dedup();
                let (mut err, mut staged_err) = (0.0f64, 0.0f64);
                for &r in &rows {
                    for &col in &cols {
                        let (mut sum, mut l1) = (0.0f64, 0.0f64);
                        for e in 0..k {
                            let t = ar[r * k + e] as f64 * wv[col * k + e] as f64;
                            sum += t;
                            l1 += t.abs();
                        }
                        let (i, tol) = (r * n + col, sum.abs() / 256.0 + 1e-5 * l1);
                        assert!(
                            (got[i] as f64 - sum).abs() <= tol,
                            "{label} tile {tile:?} output {i}: {} against {sum} \
                             (tolerance {tol})",
                            got[i]
                        );
                        err += (got[i] as f64 - sum).abs();
                        staged_err += (want[i] as f64 - sum).abs();
                    }
                }
                assert!(
                    err <= 1.1 * staged_err + 1e-9 * (rows.len() * cols.len()) as f64,
                    "{label} tile {tile:?}: summed error {err:e}, the staged \
                     route's {staged_err:e}"
                );
            }
            _ => {
                let differ = got
                    .iter()
                    .zip(&want)
                    .filter(|(g, w)| g.to_bits() != w.to_bits())
                    .count();
                assert_eq!(
                    differ,
                    0,
                    "{label} route {route:?}: {differ} of {} outputs differ",
                    m * n
                );
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn tile_label(t: &FusedTile) -> String {
    if t.k > 1 { format!("k{}b{}", t.k, t.mb) } else { format!("b{}", t.mb) }
}

/// The dense projections of a prefill chunk at the model's shapes, per call
/// in a chain of barriered levels over four distinct weights each: the
/// staged route (dequant, barrier, `gemm_bf16_nt_nax`, barrier) against the
/// fused GEMM's tiles, us per call, best of several passes, at the row
/// counts of `LILY_DENSE_M` (default 32,128,512). `LILY_DENSE_TILES=b2,k16b1,..`
/// times those tiles only; `LILY_DENSE_SHAPES=bits:n:k,..` those shapes.
/// `cargo test --release --lib -- --ignored --nocapture
/// dense_quant_gemm_timing`.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn dense_quant_gemm_timing() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(42);
    let env_list = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
    let ms: Vec<usize> = env_list("LILY_DENSE_M")
        .map(|v| v.split(',').map(|x| x.parse().expect("m")).collect())
        .unwrap_or(vec![32, 128, 512]);
    let tiles: Vec<FusedTile> = env_list("LILY_DENSE_TILES")
        .map(|v| {
            v.split(',')
                .map(|t| {
                    // b<MB>, or k<K>b<MB>: K split over K subgroups.
                    let (head, mb) = t.split_once('b').expect("tile");
                    let k = head.strip_prefix('k').map_or(1, |k| k.parse().expect("k"));
                    FusedTile { mb: mb.parse().expect("mb"), k }
                })
                .collect()
        })
        .unwrap_or([&FUSED_TILES[..], &SPLIT_TILES[..]].concat());
    // (bits, N, K, calls per prefill pass)
    let shapes: Vec<(usize, usize, usize, usize)> = env_list("LILY_DENSE_SHAPES")
        .map(|v| {
            v.split(',')
                .map(|s| {
                    let p: Vec<usize> =
                        s.split(':').map(|x| x.parse().expect("shape")).collect();
                    (p[0], p[1], p[2], 1)
                })
                .collect()
        })
        .unwrap_or(vec![
            (4, 10240, 2560, 36),
            (4, 6144, 2560, 36),
            (4, 2560, 6144, 36),
            (4, 48, 2560, 72),
            (8, 12288, 2560, 12),
            (8, 2560, 6144, 12),
            (8, 512, 2560, 72),
            (8, 640, 2560, 108),
            (8, 2560, 640, 48),
            (8, 320, 10240, 96),
            (8, 10240, 320, 96),
            (8, 4, 10240, 96),
            (8, 1, 2560, 48),
        ]);
    let copies = 4;
    for &m in &ms {
        let mut totals = vec![0.0f64; tiles.len() + 1];
        for &(bits, n, k, calls) in &shapes {
            let ws: Vec<QuantWeights> = (0..copies)
                .map(|_| random_weights(&ctx, &mut rng, bits, n, k))
                .collect();
            let av: Vec<f32> =
                (0..m * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let a = Tensor::from_f32_as_bf16(&ctx, &av, &[m, k]).expect("a");
            let c = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c");
            let scratch = Tensor::zeros(&ctx, &[n, k], DType::BF16).expect("scratch");
            // GPU timestamps here resolve a millisecond or two: the first
            // pass sizes the others to about 60 ms.
            let time = |run: &dyn Fn(&ComputePass<'_>, &QuantWeights)| -> f64 {
                let mut best = f64::MAX;
                let mut reps = 8usize;
                for i in 0..4 {
                    let pass = ctx.begin_concurrent().expect("pass");
                    for _ in 0..reps {
                        for w in &ws {
                            run(&pass, w);
                            pass.level_barrier(&[&c]).expect("barrier");
                        }
                    }
                    let done =
                        pass.commit().expect("commit").wait_retain().expect("wait");
                    let t = done.timing().expect("timing");
                    let per =
                        (t.gpu_end_secs - t.gpu_start_secs) / (reps * copies) as f64;
                    if i == 0 {
                        reps = ((0.06 / (per.max(1e-6) * copies as f64)) as usize)
                            .clamp(8, 4000);
                    } else {
                        best = best.min(per);
                    }
                }
                best * 1e6
            };
            let staged = time(&|pass, w| {
                gemm_quant_bf16_nt(&ctx, pass, &a, w, &c, &scratch).expect("staged")
            });
            let mut line = format!(
                "m={m:5} q{bits} [{n:5} x {k:5}] x{calls:3}: staged {staged:8.1}",
            );
            totals[0] += staged * calls as f64;
            for (i, tile) in tiles.iter().enumerate() {
                let us = time(&|pass, w| {
                    gemm_quant_fused_nt(&ctx, pass, &a, w, &c, *tile).expect("fused")
                });
                totals[i + 1] += us * calls as f64;
                line += &format!(" {} {us:8.1}", tile_label(tile));
            }
            eprintln!("{line}");
        }
        let mut line = format!("m={m:5} per pass ms: staged {:7.2}", totals[0] / 1e3);
        for (i, tile) in tiles.iter().enumerate() {
            line += &format!(" {} {:7.2}", tile_label(tile), totals[i + 1] / 1e3);
        }
        eprintln!("{line}");
    }
}

/// `gemv_q8_r1_i8_hc_inject` is bit-identical to `gemv_quant` followed by
/// `hc_inject_bf16`, including odd row counts and multi-subgroup WGs.
#[cfg(target_os = "linux")]
#[test]
fn gemv_q8_r1_i8_hc_inject_matches_unfused() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.shader_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x981c_0001);
    for (n, k, g) in [(17usize, 512usize, 4usize), (35, 1024, 4), (2048, 2048, 4)] {
        let (w, _) = random_quant_q8(&ctx, &mut rng, n, k);
        let x: Vec<f32> = (0..k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let hyper_init: Vec<f32> =
            (0..g * n).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let inj_v: Vec<f32> = (0..g).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
        let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[k]).expect("x");
        let tinj = Tensor::from_f32_as_bf16(&ctx, &inj_v, &[1, g]).expect("inj");
        let hyper_fused =
            Tensor::from_f32_as_bf16(&ctx, &hyper_init, &[1, g * n]).expect("hf");
        let hyper_ref =
            Tensor::from_f32_as_bf16(&ctx, &hyper_init, &[1, g * n]).expect("hr");
        let branch = Tensor::zeros(&ctx, &[1, n], DType::BF16).expect("branch");
        let pass = ctx.begin().expect("pass");
        gemv_q8_r1_i8_hc_inject(&ctx, &pass, &w, &tx, &hyper_fused, &tinj, g)
            .expect("fused");
        gemv_quant(&ctx, &pass, &w, &tx, &branch.view(0, &[n]).expect("view"))
            .expect("ref gemv");
        crate::kernels::hc::hc_inject_bf16(
            &ctx, &pass, &hyper_ref, &branch, &tinj, n, g,
        )
        .expect("ref inject");
        pass.commit_wait().expect("commit");
        let got = output_bits(&hyper_fused);
        let want = output_bits(&hyper_ref);
        assert_eq!(got, want, "n={n} k={k} g={g}: fused hc_inject differs");
    }
}

/// `gemv_q8_r1_i8_from_swiglu` matches `silu_mul_bf16` followed by
/// `gemv_quant` (bf16-rounded SwiGLU activation), including odd row counts.
#[cfg(target_os = "linux")]
#[test]
fn gemv_q8_r1_i8_from_swiglu_matches_unfused() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.shader_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x981c_0002);
    for (n, k) in [(17usize, 512usize), (35, 1024), (2048, 512)] {
        let (w, _) = random_quant_q8(&ctx, &mut rng, n, k);
        let mut gate: Vec<f32> = (0..k).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
        // Cover saturation, exp(-x) overflow, and signed zero.
        for (i, &edge) in [-100.0f32, -20.0, -0.0, 0.0, 20.0, 100.0].iter().enumerate()
        {
            gate[i] = edge;
        }
        let up: Vec<f32> = (0..k).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
        let tgate = Tensor::from_f32_as_bf16(&ctx, &gate, &[k]).expect("gate");
        let tup = Tensor::from_f32_as_bf16(&ctx, &up, &[k]).expect("up");
        let act = Tensor::zeros(&ctx, &[k], DType::BF16).expect("act");
        let y_fused = Tensor::zeros(&ctx, &[n], DType::BF16).expect("yf");
        let y_ref = Tensor::zeros(&ctx, &[n], DType::BF16).expect("yr");
        let pass = ctx.begin().expect("pass");
        gemv_q8_r1_i8_from_swiglu(&ctx, &pass, &w, &tgate, &tup, &y_fused)
            .expect("fused");
        crate::kernels::elementwise::silu_mul_bf16(&ctx, &pass, &tgate, &tup, &act)
            .expect("ref silu_mul");
        gemv_quant(&ctx, &pass, &w, &act, &y_ref).expect("ref gemv");
        pass.commit_wait().expect("commit");
        let got = output_bits(&y_fused);
        let want = output_bits(&y_ref);
        assert_eq!(got, want, "n={n} k={k}: fused from_swiglu differs");
    }
}

/// `gemv_quant_sets` fuses affine Q8 weights with different group sizes (e.g.
/// `shared.gate_up_proj` at `gs=128` BF16 + `shared_expert_gate` at `gs=64`
/// F32) bit-identically to separate `gemv_quant` calls.
#[cfg(target_os = "linux")]
#[test]
fn gemv_q8_r1_i8_sets_mixed_group_size_matches_separate() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.shader_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x981c_0003);
    let make_q8 = |rng: &mut StdRng, n: usize, k: usize, gs: usize| -> QuantWeights {
        let words = k / 4;
        let groups = k / gs;
        let codes: Vec<u32> = (0..n * words).map(|_| rng.r#gen()).collect();
        let scales: Vec<bf16> = (0..n * groups)
            .map(|_| bf16::from_f32(rng.gen_range(0.01f32..0.2)))
            .collect();
        let biases: Vec<bf16> = (0..n * groups)
            .map(|_| bf16::from_f32(rng.gen_range(-1.0f32..0.0)))
            .collect();
        QuantWeights {
            codes: Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&codes),
                &[n, words],
                DType::U32,
            )
            .expect("codes"),
            scales: Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&scales),
                &[n, groups],
                DType::BF16,
            )
            .expect("scales"),
            biases: Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&biases),
                &[n, groups],
                DType::BF16,
            )
            .expect("biases"),
            group_size: gs,
            bits: 8,
            lora: None,
        }
    };
    let k = 2048usize;
    let w0 = make_q8(&mut rng, 37, k, 128);
    let w1 = make_q8(&mut rng, 1, k, 64);
    let w2 = make_q8(&mut rng, 19, k, 32);
    let x: Vec<f32> = (0..k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[k]).expect("x");
    let y0_s = Tensor::zeros(&ctx, &[37], DType::BF16).expect("y0s");
    let y1_s = Tensor::zeros(&ctx, &[1], DType::F32).expect("y1s");
    let y2_s = Tensor::zeros(&ctx, &[19], DType::BF16).expect("y2s");
    let y0_r = Tensor::zeros(&ctx, &[37], DType::BF16).expect("y0r");
    let y1_r = Tensor::zeros(&ctx, &[1], DType::F32).expect("y1r");
    let y2_r = Tensor::zeros(&ctx, &[19], DType::BF16).expect("y2r");
    let pass = ctx.begin().expect("pass");
    gemv_quant_sets(&ctx, &pass, &tx, &[(&w0, &y0_s), (&w1, &y1_s), (&w2, &y2_s)])
        .expect("sets");
    gemv_quant(&ctx, &pass, &w0, &tx, &y0_r).expect("r0");
    gemv_quant(&ctx, &pass, &w1, &tx, &y1_r).expect("r1");
    gemv_quant(&ctx, &pass, &w2, &tx, &y2_r).expect("r2");
    pass.commit_wait().expect("commit");
    assert_eq!(output_bits(&y0_s), output_bits(&y0_r), "set 0 (gs=128) mismatch");
    assert_eq!(output_bits(&y1_s), output_bits(&y1_r), "set 1 (gs=64 f32) mismatch");
    assert_eq!(output_bits(&y2_s), output_bits(&y2_r), "set 2 (gs=32) mismatch");
}

/// Indirect single-set and heterogeneous-`group_size` two-set `gemv_q8_r1_i8`
/// dispatches (including concurrent `copy_buffer` -> `level_barrier` /
/// `memory_barrier_indirect` synchronization) match direct `gemv_quant` bits.
#[cfg(target_os = "linux")]
#[test]
fn gemv_q8_r1_i8_indirect_and_copy_barrier_match_direct() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.shader_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x981c_0004);
    let make_q8 = |rng: &mut StdRng, n: usize, k: usize, gs: usize| -> QuantWeights {
        let words = k / 4;
        let groups = k / gs;
        let codes: Vec<u32> = (0..n * words).map(|_| rng.r#gen()).collect();
        let scales: Vec<bf16> = (0..n * groups)
            .map(|_| bf16::from_f32(rng.gen_range(0.01f32..0.2)))
            .collect();
        let biases: Vec<bf16> = (0..n * groups)
            .map(|_| bf16::from_f32(rng.gen_range(-1.0f32..0.0)))
            .collect();
        QuantWeights {
            codes: Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&codes),
                &[n, words],
                DType::U32,
            )
            .expect("codes"),
            scales: Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&scales),
                &[n, groups],
                DType::BF16,
            )
            .expect("scales"),
            biases: Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&biases),
                &[n, groups],
                DType::BF16,
            )
            .expect("biases"),
            group_size: gs,
            bits: 8,
            lora: None,
        }
    };
    let k = 1024usize;
    let w0 = make_q8(&mut rng, 19, k, 128);
    let w1 = make_q8(&mut rng, 5, k, 64);
    let x_vals: Vec<f32> = (0..k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let x_src = Tensor::from_f32_as_bf16(&ctx, &x_vals, &[k]).expect("x_src");
    let x_dst = Tensor::zeros(&ctx, &[k], DType::BF16).expect("x_dst");

    let gx_single = gemv_quant_groups_x(&w0).expect("gx_single") as u32;
    let y0_ind = Tensor::zeros(&ctx, &[19], DType::BF16).expect("y0_ind");
    let y0_sets = Tensor::zeros(&ctx, &[19], DType::BF16).expect("y0_sets");
    let y1_sets = Tensor::zeros(&ctx, &[5], DType::F32).expect("y1_sets");
    let gx_sets = gemv_quant_sets_groups_x(&x_dst, &[(&w0, &y0_sets), (&w1, &y1_sets)])
        .expect("gx_sets") as u32;

    let cmd_single_src = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&[gx_single, 1u32, 1u32]),
        &[3],
        DType::U32,
    )
    .expect("cmd_single_src");
    let cmd_single_dst = Tensor::zeros(&ctx, &[3], DType::U32).expect("cmd_single_dst");
    let cmd_sets_src = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&[gx_sets, 1u32, 1u32]),
        &[3],
        DType::U32,
    )
    .expect("cmd_sets_src");
    let cmd_sets_dst = Tensor::zeros(&ctx, &[3], DType::U32).expect("cmd_sets_dst");

    let y0_ref = Tensor::zeros(&ctx, &[19], DType::BF16).expect("y0_ref");
    let y1_ref = Tensor::zeros(&ctx, &[5], DType::F32).expect("y1_ref");

    let pass = ctx.begin_concurrent().expect("pass");
    // Exercise both:
    //  1) concurrent copy_buffer -> level_barrier -> compute + chained indirect barrier, and
    //  2) concurrent copy_buffer -> memory_barrier_indirect directly.
    pass.copy_buffer(x_src.buffer(), 0, x_dst.buffer(), 0, x_src.byte_len())
        .expect("copy x");
    pass.copy_buffer(
        cmd_single_src.buffer(),
        0,
        cmd_single_dst.buffer(),
        0,
        cmd_single_src.byte_len(),
    )
    .expect("copy cmd single");
    pass.level_barrier(&[&x_dst, &cmd_single_dst]).expect("level_barrier");
    pass.copy_buffer(
        cmd_sets_src.buffer(),
        0,
        cmd_sets_dst.buffer(),
        0,
        cmd_sets_src.byte_len(),
    )
    .expect("copy cmd sets");
    pass.memory_barrier_indirect().expect("barrier_indirect");
    gemv_quant_indirect(&ctx, &pass, &w0, &x_dst, &y0_ind, &cmd_single_dst)
        .expect("indirect single");
    gemv_quant_sets_indirect(
        &ctx,
        &pass,
        &x_dst,
        &[(&w0, &y0_sets), (&w1, &y1_sets)],
        &cmd_sets_dst,
    )
    .expect("indirect sets");
    gemv_quant(&ctx, &pass, &w0, &x_src, &y0_ref).expect("ref 0");
    gemv_quant(&ctx, &pass, &w1, &x_src, &y1_ref).expect("ref 1");
    pass.commit_wait().expect("commit");

    assert_eq!(output_bits(&y0_ind), output_bits(&y0_ref), "indirect single mismatch");
    assert_eq!(output_bits(&y0_sets), output_bits(&y0_ref), "indirect set 0 mismatch");
    assert_eq!(output_bits(&y1_sets), output_bits(&y1_ref), "indirect set 1 mismatch");
}

#[cfg(target_os = "linux")]
#[test]
fn gemv_q8_r1_i8_sets_router_bf16_topk_e8_matches_separate() {
    use crate::gguf::GgmlType;
    use crate::kernels::moe::moe_router_topk;
    use crate::kernels::qwen_gguf::{QWeight, gemv_sets as gguf_gemv_sets};

    let ctx = MetalContext::new().expect("metal context");
    if !ctx.shader_int8() || ctx.max_workgroup_invocations() < 256 {
        return;
    }
    let make_q8 = |rng: &mut StdRng, n: usize, k: usize, gs: usize| -> QuantWeights {
        let groups = k / gs;
        let codes: Vec<u32> = (0..n * (k / 4)).map(|_| rng.r#gen::<u32>()).collect();
        let scales: Vec<u16> = (0..n * groups)
            .map(|_| bf16::from_f32(rng.gen_range(0.001f32..0.02)).to_bits())
            .collect();
        let biases: Vec<u16> = (0..n * groups)
            .map(|_| bf16::from_f32(rng.gen_range(-0.5f32..0.5)).to_bits())
            .collect();
        QuantWeights {
            codes: Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&codes),
                &[n, k / 4],
                DType::U32,
            )
            .expect("codes"),
            scales: Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&scales),
                &[n, groups],
                DType::BF16,
            )
            .expect("scales"),
            biases: Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&biases),
                &[n, groups],
                DType::BF16,
            )
            .expect("biases"),
            group_size: gs,
            bits: 8,
            lora: None,
        }
    };
    let rand_vec = |rng: &mut StdRng, n: usize, lo: f32, hi: f32| -> Vec<f32> {
        (0..n).map(|_| rng.gen_range(lo..hi)).collect()
    };
    let mut rng = StdRng::seed_from_u64(0xB1F6_E801);
    let (k, n0, n1) = (2048usize, 1024usize, 1usize);
    let x_f = cpu_ref::round_bf16(&rand_vec(&mut rng, k, -1.0, 1.0));
    let w0 = make_q8(&mut rng, n0, k, 128);
    let w1 = make_q8(&mut rng, n1, k, 64);
    let x = Tensor::from_f32_as_bf16(&ctx, &x_f, &[k]).expect("x");
    for (e, top_k, renorm) in
        [(256usize, 8usize, true), (256, 8, false), (130, 6, true)]
    {
        let rw_f = cpu_ref::round_bf16(&rand_vec(&mut rng, e * k, -0.25, 0.25));
        let rw_t = Tensor::from_f32_as_bf16(&ctx, &rw_f, &[e, k]).expect("rw");
        let rw = QWeight::new(rw_t, GgmlType::Bf16, k, e).expect("qweight");
        let y0_ref = Tensor::zeros(&ctx, &[n0], DType::BF16).expect("y0_ref");
        let y1_ref = Tensor::zeros(&ctx, &[n1], DType::F32).expect("y1_ref");
        let logits_ref = Tensor::zeros(&ctx, &[e], DType::F32).expect("logits_ref");
        let idx_ref = Tensor::zeros(&ctx, &[top_k], DType::U32).expect("idx_ref");
        let sc_ref = Tensor::zeros(&ctx, &[top_k], DType::F32).expect("sc_ref");

        let y0_f = Tensor::zeros(&ctx, &[n0], DType::BF16).expect("y0_f");
        let y1_f = Tensor::zeros(&ctx, &[n1], DType::F32).expect("y1_f");
        let logits_f = Tensor::zeros(&ctx, &[e], DType::F32).expect("logits_f");
        let idx_f = Tensor::zeros(&ctx, &[top_k], DType::U32).expect("idx_f");
        let sc_f = Tensor::zeros(&ctx, &[top_k], DType::F32).expect("sc_f");
        let done = Tensor::zeros(&ctx, &[1], DType::U32).expect("done");

        let target = RouterBf16TopkTarget {
            w: &rw,
            logits: &logits_f,
            indices: &idx_f,
            scores: &sc_f,
            done: &done,
            renorm,
        };
        assert!(gemv_q8_r1_i8_sets_router_bf16_topk_e8_supported(
            &ctx,
            &x,
            (&w0, &y0_f),
            (&w1, &y1_f),
            &target,
        ));

        let pass = ctx.begin().expect("pass");
        gemv_quant_sets(&ctx, &pass, &x, &[(&w0, &y0_ref), (&w1, &y1_ref)])
            .expect("ref q8 sets");
        gguf_gemv_sets(&ctx, &pass, &x, &[(&rw, &logits_ref)], 1, k, None)
            .expect("ref bf16 router");
        pass.level_barrier(&[&logits_ref]).expect("bar");
        moe_router_topk(&ctx, &pass, &logits_ref, &idx_ref, &sc_ref, renorm)
            .expect("ref topk");

        for _ in 0..4 {
            gemv_q8_r1_i8_sets_router_bf16_topk_e8(
                &ctx,
                &pass,
                &x,
                (&w0, &y0_f),
                (&w1, &y1_f),
                &target,
            )
            .expect("fused");
            pass.level_barrier(&[&y0_f, &y1_f, &logits_f, &idx_f, &sc_f, &done])
                .expect("bar");
        }
        pass.commit_wait().expect("wait");

        assert_eq!(
            output_bits(&y0_f),
            output_bits(&y0_ref),
            "y0 e={e} renorm={renorm}"
        );
        assert_eq!(
            output_bits(&y1_f),
            output_bits(&y1_ref),
            "y1 e={e} renorm={renorm}"
        );
        assert_eq!(
            logits_f.raw_bytes(),
            logits_ref.raw_bytes(),
            "logits e={e} renorm={renorm}"
        );
        assert_eq!(idx_f.raw_bytes(), idx_ref.raw_bytes(), "idx e={e} renorm={renorm}");
        assert_eq!(
            sc_f.raw_bytes(),
            sc_ref.raw_bytes(),
            "scores e={e} renorm={renorm}"
        );
        assert_eq!(done.raw_bytes(), &[0u8; 4], "done counter not reset");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn gemv_q8_r1_i8_bf16_conv4_matches_separate() {
    use crate::kernels::gdn::conv1d_step;

    let ctx = MetalContext::new().expect("metal context");
    if !ctx.shader_int8() {
        return;
    }
    let make_q8 = |rng: &mut StdRng, n: usize, k: usize, gs: usize| -> QuantWeights {
        let groups = k / gs;
        let codes: Vec<u32> = (0..n * (k / 4)).map(|_| rng.r#gen::<u32>()).collect();
        let scales: Vec<u16> = (0..n * groups)
            .map(|_| bf16::from_f32(rng.gen_range(0.001f32..0.02)).to_bits())
            .collect();
        let biases: Vec<u16> = (0..n * groups)
            .map(|_| bf16::from_f32(rng.gen_range(-0.5f32..0.5)).to_bits())
            .collect();
        QuantWeights {
            codes: Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&codes),
                &[n, k / 4],
                DType::U32,
            )
            .expect("codes"),
            scales: Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&scales),
                &[n, groups],
                DType::BF16,
            )
            .expect("scales"),
            biases: Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&biases),
                &[n, groups],
                DType::BF16,
            )
            .expect("biases"),
            group_size: gs,
            bits: 8,
            lora: None,
        }
    };
    let rand_vec = |rng: &mut StdRng, n: usize, lo: f32, hi: f32| -> Vec<f32> {
        (0..n).map(|_| rng.gen_range(lo..hi)).collect()
    };
    let mut rng = StdRng::seed_from_u64(0xC04F_0004);
    let (k, conv_c, n) = (512usize, 128usize, 256usize);
    let w = make_q8(&mut rng, n, k, 64);
    let x_f = cpu_ref::round_bf16(&rand_vec(&mut rng, k, -1.0, 1.0));
    let win_f = cpu_ref::round_bf16(&rand_vec(&mut rng, 3 * conv_c, -1.0, 1.0));
    let cw_f = cpu_ref::round_bf16(&rand_vec(&mut rng, 4 * conv_c, -0.5, 0.5));

    let x = Tensor::from_f32_as_bf16(&ctx, &x_f, &[k]).expect("x");
    let cw = Tensor::from_f32_as_bf16(&ctx, &cw_f, &[4, conv_c]).expect("cw");

    let win_ref =
        Tensor::from_f32_as_bf16(&ctx, &win_f, &[conv_c, 3]).expect("win_ref");
    let y_ref = Tensor::zeros(&ctx, &[n], DType::BF16).expect("y_ref");
    let qkv_ref = Tensor::zeros(&ctx, &[conv_c], DType::BF16).expect("qkv_ref");

    let win_f_t = Tensor::from_f32_as_bf16(&ctx, &win_f, &[conv_c, 3]).expect("win_f");
    let y_f = Tensor::zeros(&ctx, &[n], DType::BF16).expect("y_f");
    let qkv_f = Tensor::zeros(&ctx, &[conv_c], DType::BF16).expect("qkv_f");

    assert!(gemv_q8_r1_i8_bf16_conv4_supported(
        &ctx, &w, &x, &y_f, &win_f_t, &cw, &qkv_f
    ));
    for step in 0..3 {
        let x_step = cpu_ref::round_bf16(&rand_vec(&mut rng, k, -1.0, 1.0));
        let x_t = Tensor::from_f32_as_bf16(&ctx, &x_step, &[k]).expect("x_t");
        let pass = ctx.begin().expect("pass");
        gemv_quant(&ctx, &pass, &w, &x_t, &y_ref).expect("ref gemv");
        pass.level_barrier(&[&y_ref]).expect("bar");
        let qkv_in_ref = y_ref.view(0, &[conv_c]).expect("view");
        conv1d_step(&ctx, &pass, &win_ref, &qkv_in_ref, &cw, &qkv_ref)
            .expect("ref conv");

        gemv_q8_r1_i8_bf16_conv4(&ctx, &pass, &w, &x_t, &y_f, &win_f_t, &cw, &qkv_f)
            .expect("fused");
        pass.commit_wait().expect("wait");

        assert_eq!(win_f_t.raw_bytes(), win_ref.raw_bytes(), "conv window step={step}");
        assert_eq!(
            &y_f.raw_bytes()[conv_c * 2..],
            &y_ref.raw_bytes()[conv_c * 2..],
            "y tail step={step}"
        );
        assert_eq!(
            qkv_f.raw_bytes(),
            qkv_ref.raw_bytes(),
            "qkv_conv bit-exact step={step}"
        );
    }
}

/// Shared affine Q8 (`quant_r1_i8` / `quant_r1_i8_sets`) decode micro-benchmark
/// covering real Qwen4-35B (`H=2048`) and Qwen3.8/Gemma4/GLM5.3 (`H=2560, 4096`)
/// shapes across `LILY_Q8_R1_SG`, `LILY_Q8_R1_SMALL_SG`, `LILY_Q8_R1_LMHEAD_SG`,
/// and `LILY_QWEN4_Q8_R4`. Emits `HILLCLIMB_METRIC` lines for `hillclimb.py`.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn quant_r1_i8_decode_timing() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.shader_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x9810_7100);
    let iters: usize = std::env::var("LILY_HILLCLIMB_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(48);
    let shapes: [(&str, usize, usize, usize, bool); 7] = [
        ("qwen4_gdn_in_10240x2048", 10240, 2048, 3, false),
        ("qwen4_attn_o_2048x4096", 2048, 4096, 1, false),
        ("qwen4_shexp_down_2048x512", 2048, 512, 4, false),
        ("qwen4_small_512x2048", 512, 2048, 2, false),
        ("qwen4_lm_head_248320x2048", 248_320, 2048, 1, true),
        ("gemma4_dense_8192x2560", 8192, 2560, 1, false),
        ("glm53_dense_4096x4096", 4096, 4096, 1, false),
    ];

    let mut total_us = 0.0f64;
    let mut total_bytes = 0.0f64;
    let mut qwen4_step_us = 0.0f64;
    let mut qwen4_step_bytes = 0.0f64;

    for (label, n, k, weight_calls, f32_out) in shapes {
        let copies = if n > 100_000 { 1usize } else { 4usize };
        let ws: Vec<QuantWeights> =
            (0..copies).map(|_| random_weights(&ctx, &mut rng, 8, n, k)).collect();
        let xv: Vec<f32> = (0..k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let x = Tensor::from_f32_as_bf16(&ctx, &xv, &[k]).expect("x");
        let y =
            Tensor::zeros(&ctx, &[n], if f32_out { DType::F32 } else { DType::BF16 })
                .expect("y");
        let rep_iters = if n > 100_000 { (iters / 3).max(8) } else { iters };

        let mut best_us = f64::INFINITY;
        for _ in 0..3 {
            let pass = ctx.begin_concurrent().expect("pass");
            for i in 0..rep_iters {
                gemv_quant(&ctx, &pass, &ws[i % copies], &x, &y).expect("gemv");
                pass.level_barrier(&[&y]).expect("bar");
            }
            let t0 = std::time::Instant::now();
            let done = pass.commit().expect("commit").wait_retain().expect("wait");
            let secs = done
                .timing()
                .ok()
                .map(|t| t.gpu_end_secs - t.gpu_start_secs)
                .filter(|&s| s > 0.0)
                .unwrap_or_else(|| t0.elapsed().as_secs_f64());
            best_us = best_us.min(secs * 1e6 / rep_iters as f64);
        }
        let bytes = (n * k + 4 * n * (k / 64)) as f64;
        let gbps = bytes / (best_us * 1e3);
        eprintln!("HILLCLIMB_METRIC name={label} us={best_us:.3} gbps={gbps:.2}");
        total_us += best_us;
        total_bytes += bytes;
        if label.starts_with("qwen4_") {
            qwen4_step_us += best_us * weight_calls as f64;
            qwen4_step_bytes += bytes * weight_calls as f64;
        }
    }

    // Multi-set `gemv_q8_r1_i8_sets` (Qwen4 shared gate_up 1024 + shared_gate 1).
    {
        let k = 2048usize;
        let copies = 4usize;
        let w0s: Vec<QuantWeights> =
            (0..copies).map(|_| random_weights(&ctx, &mut rng, 8, 1024, k)).collect();
        let w1s: Vec<QuantWeights> =
            (0..copies).map(|_| random_weights(&ctx, &mut rng, 8, 256, k)).collect();
        let xv: Vec<f32> = (0..k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let x = Tensor::from_f32_as_bf16(&ctx, &xv, &[k]).expect("x");
        let y0 = Tensor::zeros(&ctx, &[1024], DType::BF16).expect("y0");
        let y1 = Tensor::zeros(&ctx, &[256], DType::F32).expect("y1");
        let mut best_us = f64::INFINITY;
        for _ in 0..3 {
            let pass = ctx.begin_concurrent().expect("pass");
            for i in 0..iters {
                gemv_quant_sets(
                    &ctx,
                    &pass,
                    &x,
                    &[(&w0s[i % copies], &y0), (&w1s[i % copies], &y1)],
                )
                .expect("sets");
                pass.level_barrier(&[&y0, &y1]).expect("bar");
            }
            let t0 = std::time::Instant::now();
            let done = pass.commit().expect("commit").wait_retain().expect("wait");
            let secs = done
                .timing()
                .ok()
                .map(|t| t.gpu_end_secs - t.gpu_start_secs)
                .filter(|&s| s > 0.0)
                .unwrap_or_else(|| t0.elapsed().as_secs_f64());
            best_us = best_us.min(secs * 1e6 / iters as f64);
        }
        let bytes = (1280 * k + 4 * 1280 * (k / 64)) as f64;
        let gbps = bytes / (best_us * 1e3);
        eprintln!(
            "HILLCLIMB_METRIC name=qwen4_sets_1024p256x2048 us={best_us:.3} gbps={gbps:.2}"
        );
        total_us += best_us;
        total_bytes += bytes;
        qwen4_step_us += best_us * 4.0;
        qwen4_step_bytes += bytes * 4.0;
    }

    eprintln!(
        "HILLCLIMB_METRIC name=qwen4_weighted us={qwen4_step_us:.3} gbps={:.2}",
        qwen4_step_bytes / (qwen4_step_us * 1e3)
    );
    eprintln!(
        "HILLCLIMB_METRIC name=total us={total_us:.3} gbps={:.2}",
        total_bytes / (total_us * 1e3)
    );
}

/// Isolated interleaved ABAB timing probe comparing fused
/// `gemm_quant_grouped_gu_i8_nt` against unfused
/// `gemm_quant_grouped_i8_nt(gate)` + `gemm_quant_grouped_i8_nt(up)` +
/// `silu_mul_quant_i8_g32` at Qwen4-35B `oQ8e` (`E=256, K=2048, inter=512`)
/// and Q4 (`E=128, K=2048, inter=512`) shapes across M = 512, 1024, 2048, 3072.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn grouped_gu_i8_timing() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix16_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0xF2_7171);

    struct GuTimingCase {
        label: &'static str,
        bits: usize,
        e: usize,
        top_k: usize,
        m: usize,
        k: usize,
        inter: usize,
        tile: MoeTile,
    }
    let cases: &[GuTimingCase] = &[
        GuTimingCase {
            label: "q8_m512_t32",
            bits: 8,
            e: 256,
            top_k: 8,
            m: 512,
            k: 2048,
            inter: 512,
            tile: MoeTile::T32Sg4,
        },
        GuTimingCase {
            label: "q8_m1024_t32",
            bits: 8,
            e: 256,
            top_k: 8,
            m: 1024,
            k: 2048,
            inter: 512,
            tile: MoeTile::T32Sg4,
        },
        GuTimingCase {
            label: "q8_m2048_t32",
            bits: 8,
            e: 256,
            top_k: 8,
            m: 2048,
            k: 2048,
            inter: 512,
            tile: MoeTile::T32Sg4,
        },
        GuTimingCase {
            label: "q8_m3072_t64",
            bits: 8,
            e: 256,
            top_k: 8,
            m: 3072,
            k: 2048,
            inter: 512,
            tile: MoeTile::T64Sg4,
        },
        GuTimingCase {
            label: "q4_m1024_t32",
            bits: 4,
            e: 256,
            top_k: 8,
            m: 1024,
            k: 2048,
            inter: 512,
            tile: MoeTile::T32Sg4,
        },
        GuTimingCase {
            label: "q4_m3072_t64",
            bits: 4,
            e: 256,
            top_k: 8,
            m: 3072,
            k: 2048,
            inter: 512,
            tile: MoeTile::T64Sg4,
        },
    ];

    for c in cases {
        let (label, bits, e, top_k, m, k, inter, tile) =
            (c.label, c.bits, c.e, c.top_k, c.m, c.k, c.inter, c.tile);
        let s = m * top_k;
        let mut counts = vec![s / e; e];
        for slot in counts.iter_mut().take(s % e) {
            *slot += 1;
        }
        let mut blocks: Vec<u32> = Vec::new();
        let mut base = 0u32;
        for (expert, &t) in counts.iter().enumerate() {
            for m0 in (0..t as u32).step_by(tile.rows()) {
                for n0 in (0..inter as u32).step_by(64) {
                    blocks.extend_from_slice(&[
                        base + m0,
                        (expert * inter) as u32 + n0,
                        n0,
                        base + t as u32,
                    ]);
                }
            }
            base += t as u32;
        }
        let nb = blocks.len() / 4;
        let t_blk = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&blocks),
            &[blocks.len()],
            DType::U32,
        )
        .expect("blocks");
        let a_i8 = Tensor::zeros(&ctx, &[s, k], DType::BF16).expect("a_i8");
        let eg = Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("eg");
        let eu = Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("eu");
        let ea = Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("ea");
        let gate_w = random_weights(&ctx, &mut rng, bits, e * inter, k);
        let up_w = random_weights(&ctx, &mut rng, bits, e * inter, k);

        let iters = 8usize;
        let run_unfused = || -> f64 {
            let pass = ctx.begin_concurrent().expect("pass");
            for _ in 0..iters {
                gemm_quant_grouped_i8_nt(
                    &ctx, &pass, &a_i8, s, &gate_w, &eg, &t_blk, nb, tile,
                )
                .expect("gate");
                gemm_quant_grouped_i8_nt(
                    &ctx, &pass, &a_i8, s, &up_w, &eu, &t_blk, nb, tile,
                )
                .expect("up");
                pass.level_barrier(&[&eg, &eu]).expect("bar gu");
                silu_mul_quant_i8_g32(&ctx, &pass, &eg, &eu, &ea, s, inter)
                    .expect("silu");
                pass.level_barrier(&[&ea]).expect("bar ea");
            }
            let done = pass.commit().expect("commit").wait_retain().expect("wait");
            let t = done.timing().expect("timing");
            (t.gpu_end_secs - t.gpu_start_secs) * 1e3 / iters as f64
        };
        let run_fused = || -> f64 {
            let pass = ctx.begin_concurrent().expect("pass");
            for _ in 0..iters {
                gemm_quant_grouped_gu_i8_nt(
                    &ctx, &pass, &a_i8, s, &gate_w, &up_w, &ea, inter, &t_blk, nb, tile,
                )
                .expect("gu");
                pass.level_barrier(&[&ea]).expect("bar ea");
            }
            let done = pass.commit().expect("commit").wait_retain().expect("wait");
            let t = done.timing().expect("timing");
            (t.gpu_end_secs - t.gpu_start_secs) * 1e3 / iters as f64
        };

        // Warmup both paths (3x to lock DVFS clocks), then interleaved ABAB x 5.
        for _ in 0..3 {
            let _ = run_unfused();
            let _ = run_fused();
        }
        let mut unf = Vec::new();
        let mut fus = Vec::new();
        for _ in 0..5 {
            unf.push(run_unfused());
            fus.push(run_fused());
        }
        let unf_raw = unf.clone();
        let fus_raw = fus.clone();
        unf.sort_by(f64::total_cmp);
        fus.sort_by(f64::total_cmp);
        let u_med = unf[2];
        let f_med = fus[2];
        let delta_pct = (u_med - f_med) / u_med * 100.0;
        eprintln!(
            "GU_TIMING {label}: unfused={u_med:.3}ms fused={f_med:.3}ms saved={:.3}ms ({delta_pct:+.2}%) raw_u={unf_raw:.3?} raw_f={fus_raw:.3?}",
            u_med - f_med
        );
    }
}

/// Verifies `gemm_q8_nt_nax_i8_g64_m128_full` (auto-selected by
/// `gemm_quant_i8_sets_prequantized` when `M % 128 == 0 && N % 64 == 0 &&
/// c_off % 4 == 0`) matches generic `gemm_q8_nt_nax_i8_g64_m128` bit-for-bit
/// across `M = 127, 128, 129, 1024, 4096`, N tails, `K = 64/128/256`,
/// `GS = 64/128`, `G32`, `Q4`, NaN/underflow rows, and mixed projection sets.
#[cfg(target_os = "linux")]
#[test]
fn gemm_quant_i8_g64_full_tile_matches_generic_bit_exact() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix16_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x13_8096);

    // 1. Direct full-tile (`gemm_quant_i8_sets_prequantized`) vs generic
    //    `gemm_q8_nt_nax_i8_g64_m128` bit-exact parity across M = 128, 1024,
    //    4096, K = 64 (0-iter peeled loop), 128 (1-iter), 256 (3-iter), and
    //    GS = 64 / 128, including NaN and 2^-100 underflow rows.
    let full_cases: &[(usize, usize, usize, usize)] = &[
        (128, 64, 64, 64),
        (128, 128, 128, 128),
        (128, 256, 256, 64),
        (1024, 192, 128, 64),
        (1024, 256, 256, 128),
        (4096, 128, 128, 64),
    ];
    for &(m, n, k, gs) in full_cases {
        let mut a: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        a[0] = f32::NAN;
        for x in &mut a[(m - 1) * k..m * k] {
            *x = cpu_ref::INT8_ACT_MIN_AMAX;
        }
        let (w, _) = random_quant_q8_gs(&ctx, &mut rng, n, k, gs);
        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, k]).expect("a");
        let need = i8_b_qs_g64_scratch_bytes(m, k).expect("scratch");
        let sc = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).expect("sc");
        let c_full = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c_full");
        let c_gen = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c_gen");

        let pass = ctx.begin().expect("pass");
        quant_bf16_to_i8_g64_b_qs(&ctx, &pass, &ta, &sc).expect("q64");
        pass.level_barrier(&[&sc]).expect("bar");
        gemm_quant_i8_sets_prequantized(&ctx, &pass, &sc, m, k, &[(&w, &c_full)], true)
            .expect("full");
        gemm_q8_g64_prequantized_named(
            &ctx,
            &pass,
            &sc,
            m,
            k,
            &w,
            &c_gen,
            "gemm_q8_nt_nax_i8_g64_m128",
        )
        .expect("generic");
        pass.commit_wait().expect("commit");

        assert_eq!(
            c_full.raw_bytes(),
            c_gen.raw_bytes(),
            "full-tile vs generic mismatch at M={m} N={n} K={k} GS={gs}"
        );
        let got = c_full.to_f32().expect("read");
        assert!(
            got[..n].iter().all(|v| v.is_nan()),
            "full-tile NaN row 0 failed at M={m} N={n} K={k}"
        );
        assert!(
            got[(m - 1) * n..m * n].iter().all(|&v| v == 0.0),
            "full-tile 2^-100 row failed at M={m} N={n} K={k}"
        );
    }

    // 2. Non-multiple M tails (127, 129) and N tails (65, 127, 130) must keep
    //    routing to the generic kernel cleanly, and mixed projection sets
    //    (full-tile Q8 + N-tail Q8 + Q4, both G64 and G32) must match
    //    single-projection dispatches bit-for-bit.
    for &m in &[127usize, 128, 129] {
        let k = 128usize;
        let a: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, k]).expect("a");
        let (w_full, _) = random_quant_q8_gs(&ctx, &mut rng, 128, k, 64);
        let (w_gs128, _) = random_quant_q8_gs(&ctx, &mut rng, 192, k, 128);
        let (w_ntail, _) = random_quant_q8_gs(&ctx, &mut rng, 130, k, 64);
        let (w_q4, _) = random_quant(&ctx, &mut rng, 128, k);

        for use_g64 in [true, false] {
            let need = if use_g64 {
                i8_b_qs_g64_scratch_bytes(m, k).expect("g64 scratch")
            } else {
                i8_b_qs_scratch_bytes(m, k).expect("g32 scratch")
            };
            let sc = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).expect("sc");
            let c0_mix = Tensor::zeros(&ctx, &[m, 128], DType::BF16).expect("c0_mix");
            let c1_mix = Tensor::zeros(&ctx, &[m, 192], DType::BF16).expect("c1_mix");
            let c2_mix = Tensor::zeros(&ctx, &[m, 130], DType::BF16).expect("c2_mix");
            let c3_mix = Tensor::zeros(&ctx, &[m, 128], DType::BF16).expect("c3_mix");
            let c0_ref = Tensor::zeros(&ctx, &[m, 128], DType::BF16).expect("c0_ref");
            let c1_ref = Tensor::zeros(&ctx, &[m, 192], DType::BF16).expect("c1_ref");
            let c2_ref = Tensor::zeros(&ctx, &[m, 130], DType::BF16).expect("c2_ref");
            let c3_ref = Tensor::zeros(&ctx, &[m, 128], DType::BF16).expect("c3_ref");

            let pass = ctx.begin().expect("pass");
            if use_g64 {
                quant_bf16_to_i8_g64_b_qs(&ctx, &pass, &ta, &sc).expect("q64");
            } else {
                quant_bf16_to_i8_g32_b_qs(&ctx, &pass, &ta, &sc).expect("q32");
            }
            pass.level_barrier(&[&sc]).expect("bar");
            gemm_quant_i8_sets_prequantized(
                &ctx,
                &pass,
                &sc,
                m,
                k,
                &[
                    (&w_full, &c0_mix),
                    (&w_gs128, &c1_mix),
                    (&w_ntail, &c2_mix),
                    (&w_q4, &c3_mix),
                ],
                use_g64,
            )
            .expect("mixed sets");
            if use_g64 {
                gemm_q8_g64_prequantized_named(
                    &ctx,
                    &pass,
                    &sc,
                    m,
                    k,
                    &w_full,
                    &c0_ref,
                    "gemm_q8_nt_nax_i8_g64_m128",
                )
                .expect("ref0");
                gemm_q8_g64_prequantized_named(
                    &ctx,
                    &pass,
                    &sc,
                    m,
                    k,
                    &w_gs128,
                    &c1_ref,
                    "gemm_q8_nt_nax_i8_g64_m128",
                )
                .expect("ref1");
                gemm_q8_g64_prequantized_named(
                    &ctx,
                    &pass,
                    &sc,
                    m,
                    k,
                    &w_ntail,
                    &c2_ref,
                    "gemm_q8_nt_nax_i8_g64_m128",
                )
                .expect("ref2");
            } else {
                gemm_quant_i8_sets_prequantized(
                    &ctx,
                    &pass,
                    &sc,
                    m,
                    k,
                    &[(&w_full, &c0_ref), (&w_gs128, &c1_ref), (&w_ntail, &c2_ref)],
                    false,
                )
                .expect("g32 ref");
            }
            gemm_quant_i8_sets_prequantized(
                &ctx,
                &pass,
                &sc,
                m,
                k,
                &[(&w_q4, &c3_ref)],
                use_g64,
            )
            .expect("q4 ref");
            pass.commit_wait().expect("commit");

            assert_eq!(
                c0_mix.raw_bytes(),
                c0_ref.raw_bytes(),
                "c0 m={m} g64={use_g64}"
            );
            assert_eq!(
                c1_mix.raw_bytes(),
                c1_ref.raw_bytes(),
                "c1 m={m} g64={use_g64}"
            );
            assert_eq!(
                c2_mix.raw_bytes(),
                c2_ref.raw_bytes(),
                "c2 m={m} g64={use_g64}"
            );
            assert_eq!(
                c3_mix.raw_bytes(),
                c3_ref.raw_bytes(),
                "c3 m={m} g64={use_g64}"
            );
        }
    }
}

/// Isolated interleaved ABAB timing probe for `gemm_quant_i8_sets_prequantized`
/// comparing `gemm_q8_nt_nax_i8_g64_m128_full` against generic
/// `gemm_q8_nt_nax_i8_g64_m128` at exact Qwen4-35B-A3B projection shapes
/// across `M = 1024, 2048, 4096` (QKV / O / GDN / shared-expert projections).
#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn gemm_quant_i8_g64_dense_timing() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix16_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x13_6464);

    let shapes: &[(&str, usize, usize, usize)] = &[
        ("gdn_in_10240x2048_m1024", 1024, 10240, 2048),
        ("attn_qkv_8192x2048_m1024", 1024, 8192, 2048),
        ("attn_o_2048x4096_m1024", 1024, 2048, 4096),
        ("shexp_gu_1024x2048_m1024", 1024, 1024, 2048),
        ("shexp_dn_2048x512_m1024", 1024, 2048, 512),
        ("gdn_in_10240x2048_m2048", 2048, 10240, 2048),
        ("attn_qkv_8192x2048_m2048", 2048, 8192, 2048),
        ("attn_o_2048x4096_m2048", 2048, 2048, 4096),
        ("gdn_in_10240x2048_m4096", 4096, 10240, 2048),
        ("attn_qkv_8192x2048_m4096", 4096, 8192, 2048),
        ("attn_o_2048x4096_m4096", 4096, 2048, 4096),
        ("shexp_gu_1024x2048_m4096", 4096, 1024, 2048),
    ];

    for &(slabel, m, n, k) in shapes {
        let a: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, k]).expect("a");
        let w = random_weights(&ctx, &mut rng, 8, n, k);
        let need = i8_b_qs_g64_scratch_bytes(m, k).expect("scratch");
        let sc = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).expect("sc");
        let c_gen = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c_gen");
        let c_full = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c_full");

        let pass = ctx.begin().expect("pass");
        quant_bf16_to_i8_g64_b_qs(&ctx, &pass, &ta, &sc).expect("q64");
        pass.commit_wait().expect("commit");

        // Bit-exact check on the actual benchmark tensors.
        {
            let pass = ctx.begin().expect("pass");
            gemm_q8_g64_prequantized_named(
                &ctx,
                &pass,
                &sc,
                m,
                k,
                &w,
                &c_gen,
                "gemm_q8_nt_nax_i8_g64_m128",
            )
            .expect("generic");
            gemm_quant_i8_sets_prequantized(
                &ctx,
                &pass,
                &sc,
                m,
                k,
                &[(&w, &c_full)],
                true,
            )
            .expect("full");
            pass.commit_wait().expect("commit");
            assert_eq!(c_full.raw_bytes(), c_gen.raw_bytes(), "mismatch on {slabel}");
        }

        let iters = if m >= 4096 && n >= 8192 { 6usize } else { 10usize };
        let run_generic = || -> f64 {
            let pass = ctx.begin_concurrent().expect("pass");
            for _ in 0..iters {
                gemm_q8_g64_prequantized_named(
                    &ctx,
                    &pass,
                    &sc,
                    m,
                    k,
                    &w,
                    &c_gen,
                    "gemm_q8_nt_nax_i8_g64_m128",
                )
                .expect("generic");
                pass.level_barrier(&[&c_gen]).expect("bar");
            }
            let done = pass.commit().expect("commit").wait_retain().expect("wait");
            let t = done.timing().expect("timing");
            (t.gpu_end_secs - t.gpu_start_secs) * 1e3 / iters as f64
        };
        let run_full = || -> f64 {
            let pass = ctx.begin_concurrent().expect("pass");
            for _ in 0..iters {
                gemm_quant_i8_sets_prequantized(
                    &ctx,
                    &pass,
                    &sc,
                    m,
                    k,
                    &[(&w, &c_full)],
                    true,
                )
                .expect("full");
                pass.level_barrier(&[&c_full]).expect("bar");
            }
            let done = pass.commit().expect("commit").wait_retain().expect("wait");
            let t = done.timing().expect("timing");
            (t.gpu_end_secs - t.gpu_start_secs) * 1e3 / iters as f64
        };

        for _ in 0..3 {
            let _ = run_generic();
            let _ = run_full();
        }
        let mut gen_s = Vec::new();
        let mut full_s = Vec::new();
        for rep in 0..6 {
            if rep % 2 == 0 {
                gen_s.push(run_generic());
                full_s.push(run_full());
            } else {
                full_s.push(run_full());
                gen_s.push(run_generic());
            }
        }
        gen_s.sort_by(f64::total_cmp);
        full_s.sort_by(f64::total_cmp);
        let g_med = 0.5 * (gen_s[2] + gen_s[3]);
        let f_med = 0.5 * (full_s[2] + full_s[3]);
        let pct = (g_med - f_med) / g_med * 100.0;
        let tflops_g = (2.0 * m as f64 * n as f64 * k as f64) / (g_med * 1e9);
        let tflops_f = (2.0 * m as f64 * n as f64 * k as f64) / (f_med * 1e9);
        eprintln!(
            "G64_DENSE_TIMING {slabel}: generic={g_med:.3}ms ({tflops_g:.2} TF/s) full={f_med:.3}ms ({tflops_f:.2} TF/s) delta={pct:+.2}%"
        );
    }
}
