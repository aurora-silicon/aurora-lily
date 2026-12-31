use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::cpu_ref;
use crate::kernels::mrope_axis;
use crate::tensor::DType;

#[test]
fn split_scratch_tracks_surviving_routes() {
    assert_eq!(sdpa_split_scratch_splits(0), 1);
    assert_eq!(sdpa_split_scratch_splits(1), 1);
    assert_eq!(sdpa_split_scratch_splits(257), 2);
    assert_eq!(sdpa_split_scratch_splits(8192), 32);
    assert_eq!(sdpa_split_scratch_splits(32767), 128);
    assert_eq!(sdpa_split_scratch_splits(32768), 128);
    assert_eq!(sdpa_split_scratch_splits(MAX_SEQ), 128);
}

/// With matrix units, the decode scratch holds what every length's route
/// takes up to the kernels' limit: the split kernel's 64-key splits while
/// they fit, then the fixed block (eight query heads a key head) or the
/// per-head 256-key splits (six: Agnes 3.0 Flash, whose 32 769th key needed
/// a 129th split of 128). Pure arithmetic: runs on any device.
#[test]
fn decode_scratch_covers_every_route_to_max_seq() {
    for (nq, kvh) in [(16, 2), (24, 4), (16, 4), (8, 8)] {
        let d = 256;
        let splits = decode_scratch_splits_with_matrix_units(nq, kvh, d);
        for len in [64, 65, 8192, 8193, 32768, 32769, 100_000, MAX_SEQ] {
            let need = if len.div_ceil(SDPA_SPLIT64) <= splits {
                len.div_ceil(SDPA_SPLIT64)
            } else {
                match sdpa_split_route(
                    len,
                    d,
                    nq / kvh,
                    nq,
                    kvh,
                    GQA_FOLD_MIN_CONTEXT,
                    SDPA_FIXED_BLOCK_CROSSOVER,
                ) {
                    SdpaSplitRoute::FixedBlock => SDPA_MLX_BLOCKS,
                    _ => len.div_ceil(SDPA_SPLIT),
                }
            };
            assert!(
                need <= splits,
                "{nq}/{kvh} heads at {len} keys: {need} of {splits}"
            );
        }
    }
    // Qwen3.6's sizing is what it was.
    assert_eq!(
        decode_scratch_splits_with_matrix_units(16, 2, 256),
        sdpa_split_scratch_splits(MAX_SEQ)
    );
}

/// Pure arithmetic: the verify chunk plan splits only at the
/// single/split-kernel boundary (`SDPA_SPLIT`), never at a 64-key split
/// boundary — the split kernel adjusts each row's causal length through
/// its Z dimension. Runs on any device.
#[cfg(target_os = "linux")]
#[test]
fn verify_chunk_plan_splits_only_at_single_kernel_boundary() {
    assert_eq!(verify_chunk_plan(0, 0), Vec::new());
    assert_eq!(verify_chunk_plan(0, 1), vec![(0, 1, 1)]);
    assert_eq!(verify_chunk_plan(0, 16), vec![(0, 16, 16)]);
    assert_eq!(verify_chunk_plan(255, 1), vec![(0, 1, 256)]);
    assert_eq!(verify_chunk_plan(255, 2), vec![(0, 1, 256), (1, 1, 257)]);
    assert_eq!(verify_chunk_plan(250, 16), vec![(0, 6, 256), (6, 10, 266)]);
    assert_eq!(verify_chunk_plan(256, 16), vec![(0, 16, 272)]);
    // Straddling a 64-key split boundary is one chunk: one stage-1
    // dispatch and one combine barrier instead of two of each.
    assert_eq!(verify_chunk_plan(316, 6), vec![(0, 6, 322)]);
    assert_eq!(verify_chunk_plan(510, 6), vec![(0, 6, 516)]);
    assert_eq!(verify_chunk_plan(8191, 1), vec![(0, 1, 8192)]);
    for pos in
        [0usize, 63, 64, 127, 128, 191, 192, 255, 256, 257, 319, 320, 1000, 2048, 8191]
    {
        for m in 1..=16usize {
            if pos + m >= GQA_FOLD_MIN_CONTEXT {
                continue;
            }
            let plan = verify_chunk_plan(pos, m);
            assert!(plan.len() <= 2, "pos={pos} m={m}: {plan:?}");
            let mut start = 0;
            for (s, rows, len) in &plan {
                assert_eq!(*s, start, "pos={pos} m={m}: {plan:?}");
                assert_eq!(*len, pos + s + rows, "pos={pos} m={m}: {plan:?}");
                assert!(*rows > 0, "pos={pos} m={m}: {plan:?}");
                start += rows;
            }
            assert_eq!(start, m, "pos={pos} m={m}: {plan:?}");
            if pos + 1 > SDPA_SPLIT {
                assert_eq!(plan.len(), 1, "pos={pos} m={m}: {plan:?}");
            }
            if pos + m <= SDPA_SPLIT {
                assert_eq!(plan.len(), 1, "pos={pos} m={m}: {plan:?}");
                assert!(plan[0].2 <= SDPA_SPLIT);
            }
        }
    }
}

#[test]
fn production_split_route_boundaries_are_pinned() {
    let route = |len| {
        sdpa_split_route(
            len,
            256,
            8,
            16,
            2,
            GQA_FOLD_MIN_CONTEXT,
            SDPA_FIXED_BLOCK_CROSSOVER,
        )
    };
    assert_eq!(route(8191), SdpaSplitRoute::PerHead);
    assert_eq!(route(8192), SdpaSplitRoute::Gqa);
    assert_eq!(route(32767), SdpaSplitRoute::Gqa);
    assert_eq!(route(32768), SdpaSplitRoute::FixedBlock);
}

#[test]
fn sdpa_decode_matches_cpu() {
    // Mono path (len below one split chunk) and the split-K path with a
    // ragged tail chunk.
    check_sdpa_decode(
        8,
        2,
        64,
        128,
        33,
        None,
        GQA_FOLD_MIN_CONTEXT,
        SDPA_FIXED_BLOCK_CROSSOVER,
    );
    check_sdpa_decode(
        8,
        2,
        64,
        1024,
        700,
        Some(3),
        GQA_FOLD_MIN_CONTEXT,
        SDPA_FIXED_BLOCK_CROSSOVER,
    );
    check_sdpa_decode(
        4,
        2,
        32,
        600,
        512,
        Some(2),
        GQA_FOLD_MIN_CONTEXT,
        SDPA_FIXED_BLOCK_CROSSOVER,
    );
    // Force the folded GQA route at a compact test shape: catches drift in
    // the grouped kernel's distinct buffer-11 chunk ABI without making the
    // GPU-heavy unit suite allocate and scan an 8192-row cache in parallel.
    check_sdpa_decode(8, 1, 256, 600, 512, Some(2), 0, SDPA_FIXED_BLOCK_CROSSOVER);
    // Force the fixed-block route at the same compact shape. Its 128
    // strided blocks cover ragged tails as well as the production 32K+
    // regime without making this CPU-oracle test scan a long cache.
    check_sdpa_decode(8, 1, 256, 600, 513, Some(SDPA_MLX_BLOCKS), usize::MAX, 0);
}

#[allow(clippy::too_many_arguments)]
fn check_sdpa_decode(
    nq: usize,
    kvh: usize,
    d: usize,
    max_seq: usize,
    len: usize,
    splits: Option<usize>,
    gqa_fold_min_context: usize,
    fixed_block_min_context: usize,
) {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(20 + len as u64);
    let scale = 1.0 / (d as f32).sqrt();

    let q: Vec<f32> = (0..nq * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let mut k = vec![0.0f32; kvh * max_seq * d];
    let mut v = vec![0.0f32; kvh * max_seq * d];
    for h in 0..kvh {
        for pos in 0..len {
            for i in 0..d {
                k[(h * max_seq + pos) * d + i] = rng.gen_range(-1.0f32..1.0);
                v[(h * max_seq + pos) * d + i] = rng.gen_range(-1.0f32..1.0);
            }
        }
    }

    let tq = Tensor::from_f32_as_bf16(&ctx, &q, &[nq, d]).expect("q");
    let tk = Tensor::from_f32_as_bf16(&ctx, &k, &[kvh, max_seq, d]).expect("k");
    let tv = Tensor::from_f32_as_bf16(&ctx, &v, &[kvh, max_seq, d]).expect("v");
    let out = Tensor::zeros(&ctx, &[nq, d], DType::BF16).expect("out");

    let scratch = splits.map(|s| {
        (
            Tensor::zeros(&ctx, &[nq, s, d], DType::F32).expect("partials"),
            Tensor::zeros(&ctx, &[nq, s, 2], DType::F32).expect("stats"),
        )
    });
    let pass = ctx.begin().expect("pass");
    sdpa_decode_inner(
        &ctx,
        &pass,
        &tq,
        &tk,
        &tv,
        &out,
        len,
        scale,
        scratch.as_ref().map(|(p, st)| (p, st)),
        gqa_fold_min_context,
        fixed_block_min_context,
    )
    .expect("sdpa");
    pass.commit_wait().expect("commit");

    // CPU reference.
    let (rq, rk, rv) =
        (cpu_ref::round_bf16(&q), cpu_ref::round_bf16(&k), cpu_ref::round_bf16(&v));
    let mut expected = vec![0.0f32; nq * d];
    let group = nq / kvh;
    for hq in 0..nq {
        let h = hq / group;
        let mut scores = vec![0.0f32; len];
        for (pos, score) in scores.iter_mut().enumerate() {
            let mut dot = 0.0f32;
            for i in 0..d {
                dot += rq[hq * d + i] * rk[(h * max_seq + pos) * d + i];
            }
            *score = dot * scale;
        }
        let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for s in scores.iter_mut() {
            *s = (*s - max).exp();
            sum += *s;
        }
        for i in 0..d {
            let mut acc = 0.0f32;
            for (pos, s) in scores.iter().enumerate() {
                acc += s * rv[(h * max_seq + pos) * d + i];
            }
            expected[hq * d + i] = acc / sum;
        }
    }
    cpu_ref::assert_close(&out.to_f32().expect("read"), &expected, 2e-2, 2e-2);
}

#[test]
fn rope_batched_matches_cpu_per_token() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(21);
    let (m, heads, d, rot, base_pos) = (5, 3, 64, 16, 7);
    let theta = 1e7f32;
    let x: Vec<f32> = (0..m * heads * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();

    let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[m, heads, d]).expect("x");
    let pass = ctx.begin().expect("pass");
    rope_neox(&ctx, &pass, &tx, heads, rot, base_pos, theta, Rope::Delta(0))
        .expect("rope");
    pass.commit_wait().expect("commit");

    let mut expected = cpu_ref::round_bf16(&x);
    for t in 0..m {
        cpu_ref::rope_neox(
            &mut expected[t * heads * d..(t + 1) * heads * d],
            d,
            rot,
            base_pos + t,
            theta,
        );
    }
    cpu_ref::assert_close(&tx.to_f32().expect("read"), &expected, 2e-2, 2e-2);
}

/// A U32 `[rows, 3]` position tensor.
fn position_rows(ctx: &MetalContext, rows: &[[u32; 3]]) -> Tensor {
    let flat: Vec<u32> = rows.iter().flatten().copied().collect();
    Tensor::from_bytes(ctx, bytemuck::cast_slice(&flat), &[rows.len(), 3], DType::U32)
        .expect("positions")
}

/// Runs `rope_neox` over a fresh bf16 copy of `x` and returns the result.
#[allow(clippy::too_many_arguments)]
fn rope_of(
    ctx: &MetalContext,
    x: &[f32],
    shape: &[usize],
    heads: usize,
    rot: usize,
    base_pos: usize,
    theta: f32,
    rope: Rope<'_>,
) -> Vec<f32> {
    let tx = Tensor::from_f32_as_bf16(ctx, x, shape).expect("x");
    let pass = ctx.begin().expect("pass");
    rope_neox(ctx, &pass, &tx, heads, rot, base_pos, theta, rope).expect("rope");
    pass.commit_wait().expect("commit");
    tx.to_f32().expect("read")
}

/// The interleaved M-RoPE variant against a CPU reference on rows whose
/// three axes differ (VISION.md "Interleaved M-RoPE"), its bit-exact
/// equality with the scalar kernel on rows whose axes agree, and the scalar
/// kernel's delta against a shifted base position, also bit-exact. The
/// position buffer starts before the chunk (`base < base_pos`), as the
/// prefill's does for the block keys.
#[test]
fn rope_mrope_matches_cpu_and_the_scalar_kernel_on_text_rows() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(23);
    let (m, heads, d, rot, base_pos, base) =
        (6usize, 3usize, 256usize, 64usize, 11usize, 8usize);
    let theta = 1e7f32;
    let shape = [m, heads, d];
    let x: Vec<f32> = (0..m * heads * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let rows = base_pos + m - base;
    let mixed: Vec<[u32; 3]> = (0..rows)
        .map(|_| {
            [
                rng.gen_range(0..400u32),
                rng.gen_range(0..400u32),
                rng.gen_range(0..400u32),
            ]
        })
        .collect();
    let t_mixed = position_rows(&ctx, &mixed);
    let got = rope_of(
        &ctx,
        &x,
        &shape,
        heads,
        rot,
        base_pos,
        theta,
        Rope::Rows { positions: &t_mixed, base },
    );
    let mut expected = cpu_ref::round_bf16(&x);
    let half = rot / 2;
    for t in 0..m {
        let pos = mixed[base_pos + t - base];
        for h in 0..heads {
            let row = (t * heads + h) * d;
            for j in 0..half {
                let inv_freq = theta.powf(-2.0 * j as f32 / rot as f32);
                let ang = pos[mrope_axis(j)] as f32 * inv_freq;
                let (sin, cos) = ang.sin_cos();
                let (lo, hi) = (expected[row + j], expected[row + half + j]);
                expected[row + j] = lo * cos - hi * sin;
                expected[row + half + j] = hi * cos + lo * sin;
            }
        }
    }
    cpu_ref::assert_close(&got, &expected, 2e-2, 2e-2);
    // Distinct axes really were exercised: the result differs from the
    // scalar kernel at the chunk's positions.
    let scalar = rope_of(&ctx, &x, &shape, heads, rot, base_pos, theta, Rope::Delta(0));
    assert_ne!(got, scalar);

    // Text rows: every axis is the sequence index; the variant is bit-exact.
    let text: Vec<[u32; 3]> = (0..rows).map(|i| [(base + i) as u32; 3]).collect();
    let t_text = position_rows(&ctx, &text);
    let via_rows = rope_of(
        &ctx,
        &x,
        &shape,
        heads,
        rot,
        base_pos,
        theta,
        Rope::Rows { positions: &t_text, base },
    );
    assert_eq!(via_rows, scalar);

    // The delta moves the angle, not the row: index 20 with delta -9 is
    // index 11 with delta 0, bit for bit.
    let shifted =
        rope_of(&ctx, &x, &shape, heads, rot, base_pos + 9, theta, Rope::Delta(-9));
    assert_eq!(shifted, scalar);

    // A buffer that does not cover the chunk is refused, not read past.
    let short = position_rows(&ctx, &text[..rows - 1]);
    let tx = Tensor::from_f32_as_bf16(&ctx, &x, &shape).expect("x");
    let pass = ctx.begin().expect("pass");
    let err = rope_neox(
        &ctx,
        &pass,
        &tx,
        heads,
        rot,
        base_pos,
        theta,
        Rope::Rows { positions: &short, base },
    )
    .unwrap_err();
    assert!(format!("{err:#}").contains("rope positions cover"), "{err:#}");
}

fn check_sdpa_prefill(
    m: usize,
    nq: usize,
    kvh: usize,
    d: usize,
    max_seq: usize,
    base_len: usize,
    seed: u64,
) {
    // Always check the selected route. Force the other matrix kernel
    // only on devices that can use its register layout.
    let ctx = MetalContext::new().expect("metal context");
    let chosen = sdpa_prefill_kernel(&ctx);
    let check_matrix = ctx.matrix_units() && chosen != SDPA_PREFILL_KERNEL;
    drop(ctx);
    check_sdpa_prefill_with(chosen, m, nq, kvh, d, max_seq, base_len, seed);
    if check_matrix {
        check_sdpa_prefill_with(
            SDPA_PREFILL_KERNEL,
            m,
            nq,
            kvh,
            d,
            max_seq,
            base_len,
            seed,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn check_sdpa_prefill_with(
    kernel: &'static str,
    m: usize,
    nq: usize,
    kvh: usize,
    d: usize,
    max_seq: usize,
    base_len: usize,
    seed: u64,
) {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(seed);
    let scale = 1.0 / (d as f32).sqrt();

    // Cache pre-filled for base_len + m positions (the chunk's keys are
    // already scattered, as in the real prefill flow).
    let filled = base_len + m;
    let mut k = vec![0.0f32; kvh * max_seq * d];
    let mut v = vec![0.0f32; kvh * max_seq * d];
    for h in 0..kvh {
        for pos in 0..filled {
            for i in 0..d {
                k[(h * max_seq + pos) * d + i] = rng.gen_range(-1.0f32..1.0);
                v[(h * max_seq + pos) * d + i] = rng.gen_range(-1.0f32..1.0);
            }
        }
    }
    let q: Vec<f32> = (0..m * nq * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();

    let tq = Tensor::from_f32_as_bf16(&ctx, &q, &[m, nq, d]).expect("q");
    let tk = Tensor::from_f32_as_bf16(&ctx, &k, &[kvh, max_seq, d]).expect("k");
    let tv = Tensor::from_f32_as_bf16(&ctx, &v, &[kvh, max_seq, d]).expect("v");
    let out = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).expect("out");

    let pass = ctx.begin().expect("pass");
    #[cfg(target_os = "linux")]
    let scratch;
    #[cfg(target_os = "linux")]
    if kernel == SDPA_ROWS_SPLIT {
        scratch = Tensor::zeros(
            &ctx,
            &[sdpa_rows_split_scratch_numel(m, nq, d, base_len + m)],
            DType::F32,
        )
        .expect("scratch");
        sdpa_rows_split(&ctx, &pass, &tq, &tk, &tv, &out, base_len, scale, &scratch)
            .expect("sdpa");
    } else if kernel == SDPA_PREFILL_D128_KERNEL {
        sdpa_prefill_d128(&ctx, &pass, &tq, &tk, &tv, &out, base_len, scale)
            .expect("d128");
    } else {
        sdpa_prefill_with(
            &ctx,
            &pass,
            kernel,
            &tq,
            &tk,
            &tv,
            &out,
            base_len.into(),
            scale,
        )
        .expect("sdpa");
    }
    #[cfg(not(target_os = "linux"))]
    sdpa_prefill_with(&ctx, &pass, kernel, &tq, &tk, &tv, &out, base_len.into(), scale)
        .expect("sdpa");
    pass.commit_wait().expect("commit");

    let (rq, rk, rv) =
        (cpu_ref::round_bf16(&q), cpu_ref::round_bf16(&k), cpu_ref::round_bf16(&v));
    let expected = cpu_ref::causal_prefill(
        &rq,
        &rk,
        &rv,
        (m, nq, kvh, d, max_seq),
        base_len,
        scale,
    );
    cpu_ref::assert_close(&out.to_f32().expect("read"), &expected, 2e-2, 2e-2);
}

#[test]
fn sdpa_prefill_matches_cpu_causal() {
    // With one key, every head must return all 256 values, including
    // the half that would be lost with the wrong matrix register layout.
    check_sdpa_prefill(1, 16, 2, FA_D, 64, 0, 21);
    // Tile-edge rows, key tiles crossing the causal diagonal and a base
    // that misaligns the key tiling.
    check_sdpa_prefill(6, 4, 2, FA_D, 64, 9, 22);
    check_sdpa_prefill(16, 8, 2, 256, 64, 0, 23);
    check_sdpa_prefill(40, 4, 2, 256, 128, 9, 24);
    check_sdpa_prefill(33, 8, 2, 256, 96, 47, 25);
}

/// The runner decodes one row at a time for non-D128 heads, single
/// tokens and devices without the matrix kernel.
#[test]
fn sdpa_prefill_d128_decode_fallback_matches_cpu() {
    for d in [127, 128, 129] {
        for len in [64, 65] {
            check_sdpa_decode(
                8,
                2,
                d,
                96,
                len,
                None,
                GQA_FOLD_MIN_CONTEXT,
                SDPA_FIXED_BLOCK_CROSSOVER,
            );
        }
    }
}

/// The head-dim-128 prefill kernel (Nemotron-H: 32 query heads on 2 key
/// heads) against the CPU: one key, tile-edge rows, a base misaligning its
/// 64-key tiles, a chunk crossing many tiles after a long base.
#[test]
fn sdpa_prefill_d128_matches_cpu_causal() {
    if !sdpa_prefill_d128_supported(&MetalContext::new().expect("metal context")) {
        eprintln!("skipping head-dim-128 prefill without matrix units");
        return;
    }
    let k = SDPA_PREFILL_D128_KERNEL;
    check_sdpa_prefill_with(k, 1, 32, 2, 128, 64, 0, 61);
    check_sdpa_prefill_with(k, 2, 8, 2, 128, 96, 63, 67);
    check_sdpa_prefill_with(k, 6, 4, 2, 128, 64, 9, 62);
    check_sdpa_prefill_with(k, 15, 8, 2, 128, 64, 0, 68);
    check_sdpa_prefill_with(k, 17, 8, 2, 128, 64, 0, 69);
    check_sdpa_prefill_with(k, 16, 8, 2, 128, 64, 0, 63);
    check_sdpa_prefill_with(k, 40, 32, 2, 128, 128, 9, 64);
    check_sdpa_prefill_with(k, 33, 8, 1, 128, 160, 47, 65);
    check_sdpa_prefill_with(k, 200, 32, 2, 128, 1024, 700, 66);
}

/// The name [`check_sdpa_prefill_with`] takes for [`sdpa_rows_split`].
#[cfg(target_os = "linux")]
const SDPA_ROWS_SPLIT: &str = "sdpa_rows_split";

/// The split few-row route against the CPU: one row and a full tile, a
/// length inside the first key tile, lengths on and off the 128-key splits
/// (the last split holding only the chunk's last keys, so the earlier rows
/// see none of it), one and several heads per key head.
#[cfg(target_os = "linux")]
#[test]
fn sdpa_rows_split_matches_cpu_causal() {
    if !MetalContext::new().expect("metal context").matrix_units() {
        eprintln!("skipping matrix-only split attention without its lane layout");
        return;
    }
    check_sdpa_prefill_with(SDPA_ROWS_SPLIT, 3, 4, 2, FA_D, 64, 9, 41);
    check_sdpa_prefill_with(SDPA_ROWS_SPLIT, 1, 8, 2, FA_D, 512, 300, 42);
    check_sdpa_prefill_with(SDPA_ROWS_SPLIT, 3, 24, 2, FA_D, 1280, 1097, 43);
    check_sdpa_prefill_with(SDPA_ROWS_SPLIT, 3, 4, 1, FA_D, 512, 254, 44);
    check_sdpa_prefill_with(SDPA_ROWS_SPLIT, 4, 4, 2, FA_D, 512, 128, 45);
    check_sdpa_prefill_with(SDPA_ROWS_SPLIT, 16, 8, 2, FA_D, 512, 200, 46);
}

/// The first port of the dense prefill kernel (`tests/vulkan/attention_test.comp`).
#[cfg(target_os = "linux")]
const SDPA_PREFILL_FIRST_PORT: &str = "sdpa_prefill_nax_qdev128_ref";

/// The shipped prefill kernel against its first port: the same arithmetic in
/// the same order, however the operands are loaded, so every output matches
/// bit for bit. Few rows (the verify pass of speculative decode), query
/// tiles on both sides of an edge, key tiles across the causal diagonal and
/// the cache's last row, one and several heads per key head.
#[cfg(target_os = "linux")]
#[test]
fn sdpa_prefill_bit_identical_to_first_port() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix_units() {
        eprintln!("skipping the two matrix-only kernels without their lane layout");
        return;
    }
    let mut rng = StdRng::seed_from_u64(31);
    let d = FA_D;
    for (m, nq, kvh, max_seq, base_len) in [
        (1usize, 2usize, 2usize, 64usize, 0usize),
        (3, 4, 2, 1200, 1100),
        (6, 4, 2, 64, 9),
        (16, 8, 2, 64, 0),
        (17, 4, 1, 300, 250),
        (40, 4, 2, 128, 9),
        (33, 8, 2, 96, 47),
        (130, 2, 1, 400, 270),
    ] {
        let rows = |rng: &mut StdRng, n: usize| -> Vec<f32> {
            (0..n).map(|_| rng.gen_range(-1.0f32..1.0)).collect()
        };
        let filled = base_len + m;
        let mut k = vec![0.0f32; kvh * max_seq * d];
        let mut v = vec![0.0f32; kvh * max_seq * d];
        for h in 0..kvh {
            let at = h * max_seq * d;
            k[at..at + filled * d].copy_from_slice(&rows(&mut rng, filled * d));
            v[at..at + filled * d].copy_from_slice(&rows(&mut rng, filled * d));
        }
        let tq =
            Tensor::from_f32_as_bf16(&ctx, &rows(&mut rng, m * nq * d), &[m, nq, d])
                .expect("q");
        let tk = Tensor::from_f32_as_bf16(&ctx, &k, &[kvh, max_seq, d]).expect("k");
        let tv = Tensor::from_f32_as_bf16(&ctx, &v, &[kvh, max_seq, d]).expect("v");
        let out = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).expect("out");
        let first = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).expect("out");
        let scale = 1.0 / (d as f32).sqrt();
        let pass = ctx.begin().expect("pass");
        sdpa_prefill_with(
            &ctx,
            &pass,
            SDPA_PREFILL_KERNEL,
            &tq,
            &tk,
            &tv,
            &out,
            base_len.into(),
            scale,
        )
        .expect("sdpa");
        sdpa_prefill_with(
            &ctx,
            &pass,
            SDPA_PREFILL_FIRST_PORT,
            &tq,
            &tk,
            &tv,
            &first,
            base_len.into(),
            scale,
        )
        .expect("first port");
        pass.commit_wait().expect("commit");
        let bits = |t: &Tensor| -> Vec<u32> {
            t.to_f32().expect("read").iter().map(|x| x.to_bits()).collect()
        };
        let (got, want) = (bits(&out), bits(&first));
        let differ = got.iter().zip(&want).filter(|(g, w)| g != w).count();
        assert_eq!(
            differ,
            0,
            "M={m} NQ={nq} KVH={kvh} base {base_len}: {differ} of {} outputs differ from the first port",
            got.len()
        );
        assert!(want.iter().any(|&b| b != 0), "M={m}: empty output");
    }
}

/// The prefill tile with the scores in registers (src/kernels/vulkan/
/// attention_cm2.comp, VK_NV_cooperative_matrix2), against the CPU.
#[cfg(target_os = "linux")]
const SDPA_PREFILL_CM2: [&str; 2] = ["sdpa_prefill_cm2", "sdpa_prefill_cm2_split"];

/// Whether the device has the cooperative-matrix operations the `_cm2`
/// kernels use (VK_NV_cooperative_matrix2's conversions, reductions and
/// per-element operations); their tests are skipped without them.
#[cfg(target_os = "linux")]
fn cm2_offered(ctx: &MetalContext, test: &str) -> bool {
    let offered = ctx.cooperative_matrix_register_ops();
    if !offered {
        eprintln!(
            "{test}: skipped, the device lacks VK_NV_cooperative_matrix2's register operations"
        );
    }
    offered
}

/// sdpa_prefill takes the kernel with the scores in registers exactly where
/// the device has what it needs and LILY_VK_PREFILL_CM2=1 asks for it.
#[cfg(target_os = "linux")]
#[test]
fn sdpa_prefill_kernel_follows_device() {
    let ctx = MetalContext::new().expect("metal context");
    let chosen = sdpa_prefill_kernel(&ctx);
    eprintln!(
        "register operations {}: sdpa_prefill dispatches {chosen}",
        ctx.cooperative_matrix_register_ops()
    );
    let asked_cm2 = std::env::var("LILY_VK_PREFILL_CM2").is_ok_and(|v| v == "1");
    let k64_off = matches!(
        std::env::var("LILY_FA_K64").ok().as_deref(),
        Some("0") | Some("false") | Some("no")
    );
    if !ctx.matrix_units() {
        assert_eq!(chosen, SDPA_PREFILL_ROWS_KERNEL);
    } else if ctx.cooperative_matrix_register_ops() && asked_cm2 {
        assert_eq!(chosen, SDPA_PREFILL_CM2[0]);
    } else if !k64_off && ctx.has_kernel(SDPA_PREFILL_K64_KERNEL) {
        assert_eq!(chosen, SDPA_PREFILL_K64_KERNEL);
    } else {
        assert_eq!(chosen, SDPA_PREFILL_KERNEL);
    }
}

/// `sdpa_prefill_nax_k64` (MAT_K64 16-byte K loads, 2-barrier loop, descending
/// head-fastest causal grid) against the f32 CPU reference across short,
/// odd-aligned, and medium/long prefill lengths.
#[cfg(target_os = "linux")]
#[test]
fn sdpa_prefill_k64_matches_cpu_causal() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix_units() {
        return;
    }
    drop(ctx);
    check_sdpa_prefill_with(SDPA_PREFILL_K64_KERNEL, 1, 16, 2, FA_D, 64, 0, 201);
    check_sdpa_prefill_with(SDPA_PREFILL_K64_KERNEL, 17, 8, 2, FA_D, 128, 9, 202);
    check_sdpa_prefill_with(SDPA_PREFILL_K64_KERNEL, 64, 16, 4, FA_D, 256, 47, 203);
    check_sdpa_prefill_with(SDPA_PREFILL_K64_KERNEL, 512, 4, 2, FA_D, 1024, 256, 204);
}

/// Prompt attention without matrix units against the CPU: the group sizes
/// of Qwen3.6 (8) and Agnes 3.0 Flash (6) and one, rows from a zero and a
/// misaligned base, one row deep into a cache. Runs on any device.
#[cfg(target_os = "linux")]
#[test]
fn sdpa_prefill_rows_matches_cpu_causal() {
    let k = SDPA_PREFILL_ROWS_KERNEL;
    check_sdpa_prefill_with(k, 6, 24, 4, 256, 64, 9, 51);
    check_sdpa_prefill_with(k, 16, 8, 1, 256, 64, 0, 52);
    check_sdpa_prefill_with(k, 33, 12, 2, 256, 96, 47, 53);
    check_sdpa_prefill_with(k, 1, 6, 6, 256, 512, 300, 54);
}

/// The split decode's `_bits` variants (forced on any device) against the
/// CPU: lengths of one key, inside one split, on and off the 64-key
/// splits, many splits, past the 8 192 keys of the bfloat route's scratch
/// (`sdpa_split64_bits_scratch_splits`); groups of 6 and 8.
#[cfg(target_os = "linux")]
#[test]
fn sdpa_decode_split64_bits_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    FORCE_BITS.with(|f| f.set(true));
    let splits = sdpa_split64_bits_scratch_splits(MAX_SEQ);
    for (nq, kvh) in [(24, 4), (16, 2)] {
        let d = 256;
        let max_seq = 9100;
        let partials = Tensor::zeros(&ctx, &[nq * splits * d], DType::F32).expect("p");
        let stats = Tensor::zeros(&ctx, &[nq * splits * 2], DType::F32).expect("s");
        for len in [1, 7, 64, 65, 300, 1100, 9000] {
            let mut rng = StdRng::seed_from_u64(60 + len as u64);
            let q: Vec<f32> =
                (0..nq * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let k: Vec<f32> =
                (0..kvh * max_seq * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let v: Vec<f32> =
                (0..kvh * max_seq * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let tq = Tensor::from_f32_as_bf16(&ctx, &q, &[nq, d]).expect("q");
            let tk = Tensor::from_f32_as_bf16(&ctx, &k, &[kvh, max_seq, d]).expect("k");
            let tv = Tensor::from_f32_as_bf16(&ctx, &v, &[kvh, max_seq, d]).expect("v");
            let out = Tensor::zeros(&ctx, &[nq, d], DType::BF16).expect("out");
            let scale = 1.0 / (d as f32).sqrt();
            let pass = ctx.begin().expect("pass");
            sdpa_decode_split64(
                &ctx,
                &pass,
                &tq,
                &tk,
                &tv,
                &out,
                len,
                scale,
                (&partials, &stats),
            )
            .expect("sdpa");
            pass.commit_wait().expect("commit");
            let (rq, rk, rv) = (
                cpu_ref::round_bf16(&q),
                cpu_ref::round_bf16(&k),
                cpu_ref::round_bf16(&v),
            );
            let mut expected = vec![0.0f32; nq * d];
            for hq in 0..nq {
                let h = hq / (nq / kvh);
                let mut w: Vec<f32> = (0..len)
                    .map(|pos| {
                        (0..d)
                            .map(|i| rq[hq * d + i] * rk[(h * max_seq + pos) * d + i])
                            .sum::<f32>()
                            * scale
                    })
                    .collect();
                let max = w.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                w.iter_mut().for_each(|x| *x = (*x - max).exp());
                let sum: f32 = w.iter().sum();
                for i in 0..d {
                    let acc: f32 = w
                        .iter()
                        .enumerate()
                        .map(|(pos, x)| x * rv[(h * max_seq + pos) * d + i])
                        .sum();
                    expected[hq * d + i] = acc / sum;
                }
            }
            cpu_ref::assert_close(&out.to_f32().expect("read"), &expected, 2e-2, 2e-2);
        }
    }
    FORCE_BITS.with(|f| f.set(false));
}

/// On a device with matrix units, the `_bits` kernels against their bfloat
/// kernels: the same buffers, bit for bit (the scatter, the split decode
/// past one split). Without matrix units there is nothing to compare.
#[cfg(target_os = "linux")]
#[test]
fn bits_kernels_are_bit_identical_to_their_bfloat_kernels() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix_units() {
        eprintln!("no matrix units: the bfloat kernels do not run here");
        return;
    }
    let (nq, kvh, d, cap) = (24, 4, 256, 1200);
    let splits = sdpa_split_scratch_splits(MAX_SEQ);
    let mut rng = StdRng::seed_from_u64(70);
    let rows: Vec<f32> =
        (0..cap * kvh * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let q: Vec<f32> = (0..nq * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let run = |forced: bool, len: usize| -> (Vec<u8>, Vec<u8>) {
        FORCE_BITS.with(|f| f.set(forced));
        let kc = KvCache::zeros(&ctx, KvFormat::Bf16, kvh, cap, d).expect("k");
        let vc = KvCache::zeros(&ctx, KvFormat::Bf16, kvh, cap, d).expect("v");
        let tr = Tensor::from_f32_as_bf16(&ctx, &rows, &[cap, kvh, d]).expect("rows");
        let tq = Tensor::from_f32_as_bf16(&ctx, &q, &[nq, d]).expect("q");
        let out = Tensor::zeros(&ctx, &[nq, d], DType::BF16).expect("out");
        let partials = Tensor::zeros(&ctx, &[nq * splits * d], DType::F32).expect("p");
        let stats = Tensor::zeros(&ctx, &[nq * splits * 2], DType::F32).expect("s");
        let pass = ctx.begin().expect("pass");
        scatter_kv(&ctx, &pass, &kc, &tr, 0).expect("scatter k");
        scatter_kv(&ctx, &pass, &vc, &tr, 0).expect("scatter v");
        pass.memory_barrier().expect("barrier");
        sdpa_decode_split64(
            &ctx,
            &pass,
            &tq,
            &kc,
            &vc,
            &out,
            len,
            0.0625,
            (&partials, &stats),
        )
        .expect("sdpa");
        pass.commit_wait().expect("commit");
        FORCE_BITS.with(|f| f.set(false));
        (kc.values.contents().to_vec(), out.contents().to_vec())
    };
    for len in [65, 300, 1100] {
        assert!(run(false, len) == run(true, len), "length {len}");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn sdpa_prefill_cm2_matches_cpu_causal() {
    if !cm2_offered(
        &MetalContext::new().expect("metal context"),
        "sdpa_prefill_cm2_matches_cpu_causal",
    ) {
        return;
    }
    for kernel in SDPA_PREFILL_CM2 {
        check_sdpa_prefill_with(kernel, 6, 4, 2, FA_D, 64, 9, 22);
        check_sdpa_prefill_with(kernel, 16, 8, 2, 256, 64, 0, 23);
        check_sdpa_prefill_with(kernel, 40, 4, 2, 256, 128, 9, 24);
        check_sdpa_prefill_with(kernel, 33, 8, 2, 256, 96, 47, 25);
        check_sdpa_prefill_with(kernel, 3, 24, 2, 256, 1200, 1097, 26);
        check_sdpa_prefill_with(kernel, 130, 2, 1, 256, 400, 270, 27);
    }
}

/// GPU time of one layer's prefill attention, the shipped kernel against
/// those with the scores in registers: a long chunk from an empty cache, and
/// the three rows of a speculative verify over a long one.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing; run with --nocapture"]
fn sdpa_prefill_cm2_timing() {
    let ctx = MetalContext::new().expect("metal context");
    if !cm2_offered(&ctx, "sdpa_prefill_cm2_timing") {
        return;
    }
    let (nq, kvh, d) = (24usize, 2usize, 256usize);
    let mut rng = StdRng::seed_from_u64(11);
    let cap = 4096;
    let fill = |n: usize, rng: &mut StdRng| -> Vec<f32> {
        (0..n).map(|_| rng.gen_range(-1.0f32..1.0)).collect()
    };
    let k =
        Tensor::from_f32_as_bf16(&ctx, &fill(kvh * cap * d, &mut rng), &[kvh, cap, d])
            .expect("k");
    let v =
        Tensor::from_f32_as_bf16(&ctx, &fill(kvh * cap * d, &mut rng), &[kvh, cap, d])
            .expect("v");
    let kernels = [SDPA_PREFILL_KERNEL, SDPA_PREFILL_CM2[0], SDPA_PREFILL_CM2[1]];
    for (m, len, layers) in [
        (2048usize, 2048usize, 4usize),
        (1024, 1024, 4),
        (512, 2048, 4),
        (3, 1100, 24),
        (3, 2048, 24),
        (3, 4096, 24),
    ] {
        let q =
            Tensor::from_f32_as_bf16(&ctx, &fill(m * nq * d, &mut rng), &[m, nq, d])
                .expect("q");
        let out: Vec<Tensor> = kernels
            .iter()
            .map(|_| Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).expect("out"))
            .collect();
        let mut best = vec![f64::MAX; kernels.len()];
        for round in 0..6 {
            for (i, kernel) in kernels.iter().enumerate() {
                let pass = ctx.begin().expect("pass");
                for _ in 0..layers {
                    sdpa_prefill_with(
                        &ctx,
                        &pass,
                        kernel,
                        &q,
                        &k,
                        &v,
                        &out[i],
                        (len - m).into(),
                        0.0625,
                    )
                    .expect(kernel);
                    pass.level_barrier(&[&out[i]]).expect("barrier");
                }
                let done = pass.commit().expect("commit").wait_retain().expect("wait");
                let t = done.timing().expect("timing");
                if round > 0 {
                    best[i] = best[i]
                        .min((t.gpu_end_secs - t.gpu_start_secs) / layers as f64);
                }
            }
        }
        let first = out[0].to_f32().expect("read");
        let mut line = format!("sdpa prefill m={m} len={len}:");
        for (i, kernel) in kernels.iter().enumerate() {
            let other = out[i].to_f32().expect("read");
            let diff = first
                .iter()
                .zip(&other)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            line += &format!(
                " {kernel} {:.1} us ({:.2}x, max |diff| {diff:.4});",
                best[i] * 1e6,
                best[0] / best[i]
            );
        }
        eprintln!("{line}");
    }
}

#[test]
fn scatter_kv_places_rows() {
    let ctx = MetalContext::new().expect("metal context");
    let (kvh, max_seq, d) = (2, 8, 16);
    let cache = Tensor::zeros(&ctx, &[kvh, max_seq, d], DType::BF16).expect("cache");
    let row: Vec<f32> = (0..kvh * d).map(|i| i as f32).collect();
    let trow = Tensor::from_f32_as_bf16(&ctx, &row, &[kvh, d]).expect("row");

    let pass = ctx.begin().expect("pass");
    scatter_kv(&ctx, &pass, &cache, &trow, 3).expect("scatter");
    pass.commit_wait().expect("commit");

    let data = cache.to_f32().expect("read");
    for h in 0..kvh {
        for i in 0..d {
            assert_eq!(data[(h * max_seq + 3) * d + i], (h * d + i) as f32);
            assert_eq!(data[(h * max_seq + 2) * d + i], 0.0);
        }
    }
}

/// GPU time of dense attention for a few queries over a long cache, 12 layers:
/// the batched prefill kernel against the split decode kernel per query.
#[test]
#[ignore = "timing; run with --nocapture"]
fn sdpa_small_m_timing() {
    let ctx = MetalContext::new().expect("metal context");
    let (nq, kvh, d, layers) = (24usize, 2usize, 256usize, 12usize);
    let mut rng = StdRng::seed_from_u64(9);
    for len in [1100usize, 2048] {
        let cap = 2048;
        let k = Tensor::from_f32_as_bf16(
            &ctx,
            &(0..kvh * cap * d)
                .map(|_| rng.gen_range(-1.0f32..1.0))
                .collect::<Vec<_>>(),
            &[kvh, cap, d],
        )
        .expect("k");
        let v = Tensor::from_f32_as_bf16(
            &ctx,
            &(0..kvh * cap * d)
                .map(|_| rng.gen_range(-1.0f32..1.0))
                .collect::<Vec<_>>(),
            &[kvh, cap, d],
        )
        .expect("v");
        let splits = sdpa_split_scratch_splits(cap);
        let partials =
            Tensor::zeros(&ctx, &[nq, splits, d], DType::F32).expect("partials");
        let stats = Tensor::zeros(&ctx, &[nq, splits, 2], DType::F32).expect("stats");
        for m in [1usize, 3, 4, 512] {
            let q = Tensor::from_f32_as_bf16(
                &ctx,
                &(0..m * nq * d)
                    .map(|_| rng.gen_range(-1.0f32..1.0))
                    .collect::<Vec<_>>(),
                &[m, nq, d],
            )
            .expect("q");
            let out = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).expect("out");
            #[cfg(target_os = "linux")]
            let variants = ["prefill", "split", "first-port", "decode-per-row"];
            #[cfg(not(target_os = "linux"))]
            let variants = ["prefill", "decode-per-row"];
            for variant in variants {
                // A dispatch pair per row and layer is not a route for a chunk.
                if (variant == "decode-per-row" && m > 4)
                    || (variant == "split" && m > SDPA_ROWS_SPLIT_MAX_ROWS)
                {
                    continue;
                }
                #[cfg(target_os = "linux")]
                let rows_scratch = Tensor::zeros(
                    &ctx,
                    &[sdpa_rows_split_scratch_numel(m.min(16), nq, d, len)],
                    DType::F32,
                )
                .expect("scratch");
                let mut best = f64::MAX;
                for _ in 0..5 {
                    let pass = ctx.begin_concurrent().expect("pass");
                    for _ in 0..layers {
                        if variant == "prefill" {
                            sdpa_prefill(
                                &ctx,
                                &pass,
                                &q,
                                &k,
                                &v,
                                &out,
                                len - m,
                                0.0625,
                            )
                            .expect("prefill");
                        } else if variant == "split" {
                            #[cfg(target_os = "linux")]
                            sdpa_rows_split(
                                &ctx,
                                &pass,
                                &q,
                                &k,
                                &v,
                                &out,
                                len - m,
                                0.0625,
                                &rows_scratch,
                            )
                            .expect("split");
                        } else if variant == "first-port" {
                            #[cfg(target_os = "linux")]
                            sdpa_prefill_with(
                                &ctx,
                                &pass,
                                SDPA_PREFILL_FIRST_PORT,
                                &q,
                                &k,
                                &v,
                                &out,
                                (len - m).into(),
                                0.0625,
                            )
                            .expect("first port");
                        } else {
                            for r in 0..m {
                                let qr = q.view(r * nq * d, &[nq, d]).expect("q row");
                                let outr =
                                    out.view(r * nq * d, &[nq, d]).expect("out row");
                                sdpa_decode(
                                    &ctx,
                                    &pass,
                                    &qr,
                                    &k,
                                    &v,
                                    &outr,
                                    len - m + r + 1,
                                    0.0625,
                                    Some((&partials, &stats)),
                                )
                                .expect("decode");
                                pass.level_barrier(&[&outr]).expect("barrier");
                            }
                        }
                        pass.level_barrier(&[&out]).expect("barrier");
                    }
                    let done =
                        pass.commit().expect("commit").wait_retain().expect("wait");
                    let t = done.timing().expect("timing");
                    best = best.min(t.gpu_end_secs - t.gpu_start_secs);
                }
                eprintln!(
                    "sdpa {layers} layers len={len} m={m} {variant}: {:.2} ms",
                    best * 1e3
                );
            }
        }
    }
}

// --- the q8 K/V cache -----------------------------------------------------------

/// Random K/V-like rows: uniform values with a few outlier channels (as
/// RoPE'd keys have), rounded to bf16, the values the writers receive.
pub(crate) fn kv_like_rows(rng: &mut StdRng, rows: usize, d: usize) -> Vec<f32> {
    let x: Vec<f32> = (0..rows * d)
        .map(|i| {
            let v = rng.gen_range(-1.0f32..1.0);
            if i % d % 37 == 5 { v * 24.0 } else { v }
        })
        .collect();
    cpu_ref::round_bf16(&x)
}

/// A q8 cache `[kvh, max_seq, d]` whose first `len` positions hold `x`'s
/// rows (`[kvh, max_seq, d]` f32, bf16-rounded) quantized by the GPU writer,
/// and its bf16 dequantization (the staging kernel, every position).
pub(crate) fn q8_cache_of(
    ctx: &MetalContext,
    x: &[f32],
    (kvh, max_seq, d): (usize, usize, usize),
    len: usize,
) -> (KvCache, Tensor) {
    let cache = KvCache::zeros(ctx, KvFormat::Q8, kvh, max_seq, d).expect("q8 cache");
    // scatter_kv takes [M, KVH, D] rows.
    let mut rows = vec![0.0f32; len * kvh * d];
    for h in 0..kvh {
        for t in 0..len {
            rows[(t * kvh + h) * d..(t * kvh + h + 1) * d]
                .copy_from_slice(&x[(h * max_seq + t) * d..(h * max_seq + t + 1) * d]);
        }
    }
    let rows = Tensor::from_f32_as_bf16(ctx, &rows, &[len, kvh, d]).expect("rows");
    let staged = Tensor::zeros(ctx, &[kvh, max_seq, d], DType::BF16).expect("staged");
    let pass = ctx.begin().expect("pass");
    scatter_kv(ctx, &pass, &cache, &rows, 0).expect("scatter");
    pass.level_barrier(&[&cache.values]).expect("barrier");
    kv_dequant_q8(ctx, &pass, &cache, &staged, max_seq).expect("dequant");
    pass.commit_wait().expect("commit");
    (cache, staged)
}

/// An NVFP4 cache `[kvh, max_seq, d]` whose first `len` positions hold
/// `x`'s rows (`[kvh, max_seq, d]` f32, bf16-rounded) quantized by the GPU
/// writer.
fn nvfp4_cache_of(
    ctx: &MetalContext,
    x: &[f32],
    (kvh, max_seq, d): (usize, usize, usize),
    len: usize,
) -> KvCache {
    let cache =
        KvCache::zeros(ctx, KvFormat::Nvfp4, kvh, max_seq, d).expect("nvfp4 cache");
    let mut rows = vec![0.0f32; len * kvh * d];
    for h in 0..kvh {
        for t in 0..len {
            rows[(t * kvh + h) * d..(t * kvh + h + 1) * d]
                .copy_from_slice(&x[(h * max_seq + t) * d..(h * max_seq + t + 1) * d]);
        }
    }
    let rows = Tensor::from_f32_as_bf16(ctx, &rows, &[len, kvh, d]).expect("rows");
    let pass = ctx.begin().expect("pass");
    scatter_kv(ctx, &pass, &cache, &rows, 0).expect("scatter");
    pass.commit_wait().expect("commit");
    cache
}

/// Asserts a GPU-written q8 row equals the CPU q8_0 of `x`: the scales
/// exactly, the values within one step (a quotient that lands on .5 may
/// round either way under fast math).
fn assert_q8_row(values: &[i8], scales: &[half::f16], x: &[f32], at: &str) {
    let (want_v, want_s) = cpu_ref::quantize_q8(x, KV_Q8_GROUP);
    assert_eq!(scales, &want_s[..], "{at}: scales");
    for (i, (g, w)) in values.iter().zip(&want_v).enumerate() {
        assert!(
            (i16::from(*g) - i16::from(*w)).abs() <= 1,
            "{at}: value {i}: {g} vs {w}"
        );
    }
    // Every value within half a step of the input (plus the one-step slack),
    // except in a saturated group (scale at half's maximum).
    for (i, ((&q, &v), s)) in values
        .iter()
        .zip(x)
        .zip(scales.iter().flat_map(|s| std::iter::repeat_n(s.to_f32(), KV_Q8_GROUP)))
        .enumerate()
    {
        if s < 65504.0 {
            assert!((f32::from(q) * s - v).abs() <= 1.5 * s + 1e-6, "{at}: value {i}");
        }
    }
}

fn q8_parts(cache: &KvCache) -> (Vec<i8>, Vec<half::f16>) {
    let values = cache.values.raw_bytes().iter().map(|&b| b as i8).collect();
    let scales =
        bytemuck::cast_slice(cache.scales.as_ref().expect("scales").raw_bytes())
            .to_vec();
    (values, scales)
}

/// The scatter writer quantizes each row as q8_0 does, at the right slots,
/// leaving the others zero; the staging kernel reads back value x scale.
#[test]
fn q8_scatter_matches_the_cpu_quantizer_and_dequantizes() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(81);
    let (kvh, max_seq, d, m, base) = (2usize, 16usize, 256usize, 5usize, 3usize);
    let rows = kv_like_rows(&mut rng, m * kvh, d);
    // A zero group: scale 0, values 0. A group of tiny values: a subnormal
    // half scale. A group past 127 x 65504: the scale saturates at half's
    // maximum instead of overflowing to infinity (whose zeros would
    // dequantize to NaN).
    let mut rows = rows;
    rows[..KV_Q8_GROUP].fill(0.0);
    let g = KV_Q8_GROUP;
    for (i, v) in rows[g..2 * g].iter_mut().enumerate() {
        *v = (i as f32 - 15.5) * 1e-6;
    }
    for (i, v) in rows[2 * g..3 * g].iter_mut().enumerate() {
        *v = if i % 2 == 0 { 1.6e7 } else { -3.0 };
    }
    let rows = cpu_ref::round_bf16(&rows);
    let cache = KvCache::zeros(&ctx, KvFormat::Q8, kvh, max_seq, d).expect("cache");
    let t_rows = Tensor::from_f32_as_bf16(&ctx, &rows, &[m, kvh, d]).expect("rows");
    let staged = Tensor::zeros(&ctx, &[kvh, max_seq, d], DType::BF16).expect("staged");
    let pass = ctx.begin().expect("pass");
    scatter_kv(&ctx, &pass, &cache, &t_rows, base).expect("scatter");
    pass.level_barrier(&[]).expect("barrier");
    kv_dequant_q8(&ctx, &pass, &cache, &staged, max_seq).expect("dequant");
    pass.commit_wait().expect("commit");

    let (values, scales) = q8_parts(&cache);
    let staged = staged.to_f32().expect("staged");
    let g = d / KV_Q8_GROUP;
    for h in 0..kvh {
        for t in 0..max_seq {
            let slot = h * max_seq + t;
            let (v, s) =
                (&values[slot * d..(slot + 1) * d], &scales[slot * g..(slot + 1) * g]);
            if (base..base + m).contains(&t) {
                let x =
                    &rows[((t - base) * kvh + h) * d..((t - base) * kvh + h + 1) * d];
                assert_q8_row(v, s, x, &format!("head {h} slot {t}"));
            } else {
                assert!(
                    v.iter().all(|&b| b == 0) && s.iter().all(|s| s.to_f32() == 0.0)
                );
            }
            for i in 0..d {
                let want =
                    half::bf16::from_f32(f32::from(v[i]) * s[i / KV_Q8_GROUP].to_f32());
                assert_eq!(staged[slot * d + i], want.to_f32(), "dequant {h} {t} {i}");
            }
        }
    }
    let (v0, s0) = (&values[base * d..base * d + KV_Q8_GROUP], scales[base * g]);
    assert!(v0.iter().all(|&b| b == 0) && s0.to_f32() == 0.0, "the zero group");
    let tiny = scales[base * g + 1];
    assert!(!tiny.is_normal() && tiny.to_f32() > 0.0, "subnormal scale {tiny}");
    let big = scales[base * g + 2];
    assert_eq!(big.to_f32(), 65504.0, "saturated scale");
    assert!(staged.iter().all(|x| x.is_finite()), "a dequantized value is not finite");
}

/// The fused decode K prep into a q8 cache stores the q8_0 of exactly the
/// row the bf16 kernel stores.
#[test]
fn q8_decode_k_prep_quantizes_the_bf16_kernels_row() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(82);
    let (kvh, max_seq, d, rot, pos) = (2usize, 64usize, 256usize, 64usize, 41usize);
    let k = kv_like_rows(&mut rng, kvh, d);
    let w: Vec<f32> = (0..d).map(|_| rng.gen_range(-0.5f32..0.5)).collect();
    let t_k = Tensor::from_f32_as_bf16(&ctx, &k, &[kvh, d]).expect("k");
    let t_w = Tensor::from_f32_as_bf16(&ctx, &w, &[d]).expect("w");
    let bf = Tensor::zeros(&ctx, &[kvh, max_seq, d], DType::BF16).expect("bf16 cache");
    let q8 = KvCache::zeros(&ctx, KvFormat::Q8, kvh, max_seq, d).expect("q8 cache");
    let pass = ctx.begin().expect("pass");
    k_norm_rope_scatter_decode(&ctx, &pass, &t_k, &t_w, &bf, rot, pos, 1e7, 1e-6, 3)
        .expect("bf16 prep");
    k_norm_rope_scatter_decode(&ctx, &pass, &t_k, &t_w, &q8, rot, pos, 1e7, 1e-6, 3)
        .expect("q8 prep");
    pass.commit_wait().expect("commit");
    let bf = bf.to_f32().expect("bf16");
    let (values, scales) = q8_parts(&q8);
    let g = d / KV_Q8_GROUP;
    for h in 0..kvh {
        let slot = h * max_seq + pos;
        assert_q8_row(
            &values[slot * d..(slot + 1) * d],
            &scales[slot * g..(slot + 1) * g],
            &bf[slot * d..(slot + 1) * d],
            &format!("head {h}"),
        );
    }
}

/// Dense decode over a q8 cache against the bf16 kernel over the same cache
/// dequantized: one split, a full one, ragged tails, up to the dense limit.
/// Only the bf16 rounding of the dequantized operands differs.
#[test]
fn q8_sdpa_decode_matches_bf16_over_the_dequantized_cache() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(83);
    // The model's GQA shape: 24 query heads over 2 KV heads.
    let (nq, kvh, d, max_seq) = (24usize, 2usize, 256usize, 2056usize);
    let scale = 1.0 / (d as f32).sqrt();
    let k = kv_like_rows(&mut rng, kvh * max_seq, d);
    let v = kv_like_rows(&mut rng, kvh * max_seq, d);
    let (kq, ks) = q8_cache_of(&ctx, &k, (kvh, max_seq, d), max_seq);
    let (vq, vs) = q8_cache_of(&ctx, &v, (kvh, max_seq, d), max_seq);
    let splits = max_seq.div_ceil(SDPA_SPLIT);
    let partials = Tensor::zeros(&ctx, &[nq, splits, d], DType::F32).expect("partials");
    let stats = Tensor::zeros(&ctx, &[nq, splits, 2], DType::F32).expect("stats");
    for len in [1usize, 33, 256, 257, 700, 2051] {
        let q = cpu_ref::round_bf16(
            &(0..nq * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect::<Vec<_>>(),
        );
        let t_q = Tensor::from_f32_as_bf16(&ctx, &q, &[nq, d]).expect("q");
        let out_q8 = Tensor::zeros(&ctx, &[nq, d], DType::BF16).expect("out");
        let out_bf = Tensor::zeros(&ctx, &[nq, d], DType::BF16).expect("out");
        let pass = ctx.begin().expect("pass");
        sdpa_decode(
            &ctx,
            &pass,
            &t_q,
            &kq,
            &vq,
            &out_q8,
            len,
            scale,
            Some((&partials, &stats)),
        )
        .expect("q8 decode");
        pass.level_barrier(&[]).expect("barrier");
        sdpa_decode(
            &ctx,
            &pass,
            &t_q,
            &ks,
            &vs,
            &out_bf,
            len,
            scale,
            Some((&partials, &stats)),
        )
        .expect("bf16 decode");
        pass.commit_wait().expect("commit");
        cpu_ref::assert_close(
            &out_q8.to_f32().expect("q8"),
            &out_bf.to_f32().expect("bf16"),
            2e-2,
            2e-2,
        );
    }
}

/// A q8 cache is never read as bf16 (or the other way round): the dense
/// prefill kernel, a decode without its split scratch, mismatched K and V
/// formats, and a split route past the dense lengths all refuse.
#[test]
fn q8_caches_are_refused_where_no_q8_kernel_reads_them() {
    let ctx = MetalContext::new().expect("metal context");
    let (nq, kvh, d, max_seq) = (16usize, 2usize, 256usize, 9000usize);
    let q8 = KvCache::zeros(&ctx, KvFormat::Q8, kvh, max_seq, d).expect("q8");
    let bf = KvCache::zeros(&ctx, KvFormat::Bf16, kvh, max_seq, d).expect("bf16");
    let q = Tensor::zeros(&ctx, &[1, nq, d], DType::BF16).expect("q");
    let out = Tensor::zeros(&ctx, &[1, nq, d], DType::BF16).expect("out");
    let partials = Tensor::zeros(&ctx, &[nq, 64, d], DType::F32).expect("partials");
    let stats = Tensor::zeros(&ctx, &[nq, 64, 2], DType::F32).expect("stats");
    let scratch = Some((&partials, &stats));
    let pass = ctx.begin().expect("pass");
    assert!(
        sdpa_prefill(&ctx, &pass, &q, &q8.values, &q8.values, &out, 0, 1.0).is_err()
    );
    assert!(sdpa_decode(&ctx, &pass, &q, &q8, &q8, &out, 10, 1.0, None).is_err());
    assert!(sdpa_decode(&ctx, &pass, &q, &q8, &bf, &out, 10, 1.0, scratch).is_err());
    assert!(sdpa_decode(&ctx, &pass, &q, &q8, &q8, &out, 8192, 1.0, scratch).is_err());
    // Values without their scales are not a cache.
    let bare = Kv { values: &q8.values, scales: None, side: None };
    assert!(sdpa_decode(&ctx, &pass, &q, bare, bare, &out, 10, 1.0, scratch).is_err());
    pass.commit_wait().expect("commit");
}

// --- cooperative matrix operations in registers (VK_NV_cooperative_matrix2) ---

/// tests/vulkan/cm2_test.comp, one subgroup on one 16x16 block of values a
/// bfloat and a half hold exactly (and every sum of them a float does).
#[cfg(target_os = "linux")]
#[test]
fn cm2_register_ops_are_exact() {
    let ctx = MetalContext::new().expect("metal context");
    if !cm2_offered(&ctx, "cm2_register_ops_are_exact") {
        return;
    }
    let x: Vec<f32> = (0..256).map(|i| ((i * 37) % 256) as f32 / 4.0 - 32.0).collect();
    let at = |r: usize, c: usize| x[r * 16 + c];
    let tx = Tensor::from_f32(&ctx, &x, &[256]).expect("x");
    let out = Tensor::zeros(&ctx, &[11 * 256], DType::F32).expect("out");
    let pipeline =
        ctx.pipeline("cm2_ops_test", SOURCE, MslVersion::V4_0).expect("pipeline");
    let pass = ctx.begin().expect("pass");
    pass.dispatch_with(
        &pipeline,
        &[tx.binding(), out.binding()],
        &[],
        Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (32, 1, 1) },
    )
    .expect("dispatch");
    pass.commit_wait().expect("commit");
    let got = out.to_f32().expect("read");

    let mut want = vec![0.0f32; 11 * 256];
    let total_max = x.iter().cloned().fold(f32::MIN, f32::max);
    for r in 0..16 {
        let row_sum: f32 = (0..16).map(|c| at(r, c)).sum();
        let row_max = (0..16).map(|c| at(r, c)).fold(f32::MIN, f32::max);
        for c in 0..16 {
            let col_sum: f32 = (0..16).map(|k| at(k, c)).sum();
            let tagged = at(r, c) + (r * 100 + c) as f32;
            want[r * 16 + c] = row_sum;
            want[256 + r * 16 + c] = row_max;
            want[2 * 256 + r * 16 + c] = col_sum;
            want[3 * 256 + r * 16 + c] = total_max;
            want[5 * 256 + r * 16 + c] = tagged;
            want[6 * 256 + r * 16 + c] = at(r, c) * 3.0 + tagged;
            want[7 * 256 + r * 16 + c] = at(r, c);
            want[8 * 256 + r * 16 + c] = at(r, c);
            want[9 * 256 + r * 16 + c] = at(c, r);
            want[10 * 256 + r * 16 + c] = at(r, c);
        }
    }
    for r in 0..8 {
        for c in 0..8 {
            want[4 * 256 + r * 8 + c] = at(2 * r, 2 * c)
                + at(2 * r, 2 * c + 1)
                + at(2 * r + 1, 2 * c)
                + at(2 * r + 1, 2 * c + 1);
        }
    }
    let names = [
        "row sum",
        "row max",
        "column sum",
        "max",
        "2x2 sum",
        "per-element (row, col)",
        "per-element with a matrix",
        "to A",
        "to B",
        "transposed to B",
        "to half A",
    ];
    let mut bad = Vec::new();
    for (i, name) in names.iter().enumerate() {
        let n = if i == 4 { 64 } else { 256 };
        let wrong = (0..n).filter(|&j| got[i * 256 + j] != want[i * 256 + j]).count();
        if wrong > 0 {
            let j = (0..n).find(|&j| got[i * 256 + j] != want[i * 256 + j]).unwrap();
            bad.push(format!(
                "{name}: {wrong} wrong, first [{j}] {} != {}",
                got[i * 256 + j],
                want[i * 256 + j]
            ));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("; "));
}

/// tests/vulkan/cm2_pairing_test.comp: a 16x64 accumulator converted to an A
/// operand times a 64x16 B operand read by a tensor load, exact. It also
/// needs the extension's flexible dimensions and tensor addressing, which
/// every driver with its register operations here has.
#[cfg(target_os = "linux")]
#[test]
fn cm2_converted_operand_times_tensor_load_is_exact() {
    let ctx = MetalContext::new().expect("metal context");
    if !cm2_offered(&ctx, "cm2_converted_operand_times_tensor_load_is_exact") {
        return;
    }
    let x: Vec<f32> = (0..16 * 64).map(|i| ((i * 7) % 9) as f32 - 4.0).collect();
    let y: Vec<f32> = (0..64 * 16).map(|i| ((i * 5) % 7) as f32 - 3.0).collect();
    let tx = Tensor::from_f32(&ctx, &x, &[16 * 64]).expect("x");
    let ty = Tensor::from_f32_as_bf16(&ctx, &y, &[64 * 16]).expect("y");
    let out = Tensor::zeros(&ctx, &[256], DType::F32).expect("out");
    let pipeline = ctx
        .pipeline("cm2_convert_pairing_test", SOURCE, MslVersion::V4_0)
        .expect("pipeline");
    let pass = ctx.begin().expect("pass");
    pass.dispatch_with(
        &pipeline,
        &[tx.binding(), ty.binding(), out.binding()],
        &[],
        Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (32, 1, 1) },
    )
    .expect("dispatch");
    pass.commit_wait().expect("commit");
    let got = out.to_f32().expect("read");
    let want: Vec<f32> = (0..256)
        .map(|i| (0..64).map(|k| x[(i / 16) * 64 + k] * y[k * 16 + i % 16]).sum())
        .collect();
    let wrong = (0..256).filter(|&i| got[i] != want[i]).count();
    let first = (0..256).find(|&i| got[i] != want[i]).map(|i| (i, got[i], want[i]));
    assert_eq!(wrong, 0, "{wrong} wrong, first (index, got, want) {first:?}");
}

/// The attention of `q` (`[nq, d]`) over the first `len` keys of q8
/// caches as stored (values times their group's scale), in f64.
fn q8_decode_ref(
    q: &[f32],
    k: &KvCache,
    v: &KvCache,
    nq: usize,
    len: usize,
    scale: f32,
) -> Vec<f32> {
    let sh = k.values.shape();
    let (kvh, cap, d) = (sh[0], sh[1], sh[2]);
    let dq = |c: &KvCache| -> Vec<f64> {
        let vals = c.values.raw_bytes();
        let sc = c.scales.as_ref().expect("q8 scales").raw_bytes();
        (0..kvh * cap * d)
            .map(|i| {
                let g = i / 32;
                let s = half::f16::from_le_bytes([sc[2 * g], sc[2 * g + 1]]).to_f64();
                f64::from(vals[i] as i8) * s
            })
            .collect()
    };
    let (kd, vd) = (dq(k), dq(v));
    let group = nq / kvh;
    let mut out = vec![0f32; nq * d];
    for h in 0..nq {
        let base = (h / group) * cap * d;
        let scores: Vec<f64> = (0..len)
            .map(|t| {
                let row = &kd[base + t * d..base + (t + 1) * d];
                row.iter()
                    .zip(&q[h * d..(h + 1) * d])
                    .map(|(a, b)| a * f64::from(*b))
                    .sum::<f64>()
                    * f64::from(scale)
            })
            .collect();
        let m = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
        let sum: f64 = e.iter().sum();
        for i in 0..d {
            let acc: f64 = (0..len).map(|t| e[t] * vd[base + t * d + i]).sum();
            out[h * d + i] = (acc / sum) as f32;
        }
    }
    out
}

/// The q8 cache's 64-key split (`sdpa_decode_split64_q8`, Qwen3.8's dense
/// decode) and the 256-key split against [`q8_decode_ref`] over the same
/// stored values: they differ from it only by f32 grouping and the
/// bfloat output's rounding, so each output is within one bfloat ulp of the
/// reference (2^-8 of its magnitude) plus a floor of 2^-12 of the largest
/// output, at the split boundaries, the dense endpoint, and with the mass on
/// the last valid key and sentinels past it (copies of that key with values
/// of 1.0, which would move the outputs if read). Measured on the M5 Max
/// (2026-11-15): worst 3.1e-3 of the largest output, RMS 8.6e-4.
#[test]
fn sdpa_decode_split64_q8_matches_a_reference_over_the_stored_cache() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(89);
    let (nq, kvh, d, cap) = (24usize, 2usize, 256usize, 2056usize);
    let splits = sdpa_split64_scratch_splits(2051);
    let partials = Tensor::zeros(&ctx, &[nq * splits * d], DType::F32).unwrap();
    let stats = Tensor::zeros(&ctx, &[nq * splits * 2], DType::F32).unwrap();
    let scale = 0.0625f32;
    let fill = |kv: &[f32], vv: &[f32]| {
        let kc = KvCache::zeros(&ctx, KvFormat::Q8, kvh, cap, d).unwrap();
        let vc = KvCache::zeros(&ctx, KvFormat::Q8, kvh, cap, d).unwrap();
        let kt = Tensor::from_f32_as_bf16(&ctx, kv, &[cap, kvh, d]).unwrap();
        let vt = Tensor::from_f32_as_bf16(&ctx, vv, &[cap, kvh, d]).unwrap();
        let pass = ctx.begin().unwrap();
        scatter_kv(&ctx, &pass, &kc, &kt, 0).unwrap();
        scatter_kv(&ctx, &pass, &vc, &vt, 0).unwrap();
        pass.commit_wait().unwrap();
        (kc, vc)
    };
    let n = cap * kvh * d;
    let rand = |rng: &mut StdRng| -> Vec<f32> {
        (0..n).map(|_| rng.gen_range(-1.0f32..1.0)).collect()
    };
    let (kr, vr) = (rand(&mut rng), rand(&mut rng));
    let random = fill(&kr, &vr);
    let mut worst = (0f32, 0f64);
    let mut check = |caches: &(KvCache, KvCache), q: &[f32], len: usize, what: &str| {
        let tq = Tensor::from_f32_as_bf16(&ctx, q, &[nq, d]).unwrap();
        let q: Vec<f32> = tq.to_f32().unwrap();
        let want = q8_decode_ref(&q, &caches.0, &caches.1, nq, len, scale);
        let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        for split64 in [true, false] {
            let out = Tensor::zeros(&ctx, &[nq * d], DType::BF16).unwrap();
            let pass = ctx.begin().unwrap();
            if split64 {
                sdpa_decode_split64(
                    &ctx,
                    &pass,
                    &tq,
                    &caches.0,
                    &caches.1,
                    &out,
                    len,
                    scale,
                    (&partials, &stats),
                )
                .unwrap();
            } else {
                sdpa_decode(
                    &ctx,
                    &pass,
                    &tq,
                    &caches.0,
                    &caches.1,
                    &out,
                    len,
                    scale,
                    Some((&partials, &stats)),
                )
                .unwrap();
            }
            pass.commit_wait().unwrap();
            let got = out.to_f32().unwrap();
            let (mut max_abs, mut sq) = (0f32, 0f64);
            for (g, w) in got.iter().zip(&want) {
                let e = (g - w).abs();
                max_abs = max_abs.max(e);
                sq += f64::from(e) * f64::from(e);
                assert!(
                    e <= w.abs() / 256.0 + top / 4096.0,
                    "{what} len {len} split64 {split64}: {g} vs {w}"
                );
            }
            let rms = (sq / got.len() as f64).sqrt() / f64::from(top.max(1e-30));
            worst = (worst.0.max(max_abs / top.max(1e-30)), worst.1.max(rms));
        }
    };
    for len in [1usize, 64, 65, 128, 129, 256, 257, 300, 1100, 2000, 2050, 2051] {
        let q: Vec<f32> = (0..nq * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        check(&random, &q, len, "random");
    }
    // The mass on the last valid key (q is that key, scaled up); past it,
    // copies of that key (they would tie for the maximum if read) with
    // values of 1.0 (which would then pull every output toward 1).
    for len in [65usize, 129, 257, 2000] {
        let (mut kv, mut vv) = (kr.clone(), vr.clone());
        for t in len..cap {
            for i in 0..kvh * d {
                kv[t * kvh * d + i] = kr[(len - 1) * kvh * d + i];
                vv[t * kvh * d + i] = 1.0;
            }
        }
        let caches = fill(&kv, &vv);
        let mut q = vec![0f32; nq * d];
        for h in 0..nq {
            let kh = h / (nq / kvh);
            for i in 0..d {
                q[h * d + i] = 4.0 * kv[(len - 1) * kvh * d + kh * d + i];
            }
        }
        check(&caches, &q, len, "last key");
    }
    eprintln!(
        "worst max |err| {:.3e}, rms {:.3e} of the largest output",
        worst.0, worst.1
    );
}

/// The 64-key entry point rejects what the kernels cannot read, before it
/// dispatches anything (the outputs keep their sentinel through the pass's
/// commit): a length past the cache, a short output, a query head count
/// that is not a multiple of the key heads.
#[test]
fn sdpa_decode_split64_rejects_bad_shapes_before_dispatch() {
    let ctx = MetalContext::new().expect("metal context");
    let (d, cap) = (256usize, 64usize);
    let partials = Tensor::zeros(&ctx, &[8 * 8 * d], DType::F32).unwrap();
    let stats = Tensor::zeros(&ctx, &[8 * 8 * 2], DType::F32).unwrap();
    let sentinel =
        |n: usize| Tensor::from_f32_as_bf16(&ctx, &vec![7.0f32; n], &[n]).unwrap();
    for format in [KvFormat::Q8, KvFormat::Bf16] {
        let cache = |heads| KvCache::zeros(&ctx, format, heads, cap, d).unwrap();
        let (k1, v1, k2, v2) = (cache(1), cache(1), cache(2), cache(2));
        let (q1, q3) = (sentinel(d), sentinel(3 * d));
        let (out1, short, out3) = (sentinel(d), sentinel(d / 2), sentinel(3 * d));
        let pass = ctx.begin().unwrap();
        let call = |q: &Tensor, out: &Tensor, len: usize, k: &KvCache, v: &KvCache| {
            sdpa_decode_split64(
                &ctx,
                &pass,
                q,
                k,
                v,
                out,
                len,
                0.0625,
                (&partials, &stats),
            )
        };
        assert!(
            call(&q1, &out1, cap + 1, &k1, &v1).is_err(),
            "{format:?}: len past the cache"
        );
        assert!(call(&q1, &short, 40, &k1, &v1).is_err(), "{format:?}: short output");
        assert!(
            call(&q3, &out3, 40, &k2, &v2).is_err(),
            "{format:?}: 3 query heads over 2"
        );
        pass.commit_wait().unwrap();
        for (t, what) in [(&out1, "out"), (&short, "short"), (&out3, "out3")] {
            assert!(
                t.to_f32().unwrap().iter().all(|&v| v == 7.0),
                "{format:?}: {what} written"
            );
        }
    }
}

/// Register-tiled causal prompt attention (`sdpa_prefill_tiled`) against the
/// CPU reference across odd and even query counts, group sizes 1..=8, nonzero
/// bases, and exact cache fills (`base + m == max_seq`).
#[cfg(target_os = "linux")]
#[test]
fn sdpa_prefill_tiled_matches_cpu_and_boundary() {
    let tiled = SDPA_PREFILL_TILED_KERNEL;
    let rows = SDPA_PREFILL_ROWS_KERNEL;
    // Direct rows check at m = 1 and m = 2 confirms `sdpa_prefill_with`
    // dispatches the named kernel without redirecting to tiled.
    check_sdpa_prefill_with(rows, 1, 4, 1, 256, 64, 7, 101);
    check_sdpa_prefill_with(rows, 2, 4, 1, 256, 64, 7, 102);
    // Direct tiled tests covering tiny, odd/even, multi-row, deep bases, and
    // exact cache fills (`base + m == max_seq`).
    check_sdpa_prefill_with(tiled, 1, 6, 6, 256, 512, 300, 103);
    check_sdpa_prefill_with(tiled, 2, 4, 1, 256, 9, 7, 109);
    check_sdpa_prefill_with(tiled, 6, 24, 4, 256, 64, 9, 104);
    check_sdpa_prefill_with(tiled, 16, 8, 1, 256, 16, 0, 105);
    check_sdpa_prefill_with(tiled, 33, 12, 2, 256, 80, 47, 106);
    check_sdpa_prefill_with(tiled, 65, 16, 4, 256, 256, 19, 107);
    check_sdpa_prefill_with(tiled, 129, 16, 2, 256, 256, 33, 108);
}

/// Split-K Q8 causal attention (`sdpa_rows_split_q8` +
/// `sdpa_rows_split_combine_bits`) matches `kv_dequant_q8 + sdpa_prefill`
/// across odd/even row counts, split boundaries (63/64/65), and multi-split
/// contexts, including GPU-supplied positions.
#[cfg(target_os = "linux")]
#[test]
fn sdpa_rows_split_q8_matches_prefill_across_rows_and_boundaries() {
    let ctx = MetalContext::new().expect("metal context");
    let (nq, kvh, d) = (16usize, 2usize, 256usize);
    let scale = (d as f32).recip().sqrt();
    let mut rng = StdRng::seed_from_u64(4242);
    for &(m, base, max_seq) in &[
        (1usize, 0usize, 64usize),
        (2, 63, 128),
        (3, 62, 128),
        (4, 64, 128),
        (5, 190, 256),
        (8, 512, 520),
    ] {
        let len = base + m;
        let q_f32 = cpu_ref::round_bf16(
            &(0..m * nq * d).map(|_| rng.gen_range(-0.5f32..0.5)).collect::<Vec<_>>(),
        );
        let k_f32 = cpu_ref::round_bf16(
            &(0..kvh * max_seq * d)
                .map(|_| rng.gen_range(-0.5f32..0.5))
                .collect::<Vec<_>>(),
        );
        let v_f32 = cpu_ref::round_bf16(
            &(0..kvh * max_seq * d)
                .map(|_| rng.gen_range(-0.5f32..0.5))
                .collect::<Vec<_>>(),
        );
        let (k_q8, k_bf16) = q8_cache_of(&ctx, &k_f32, (kvh, max_seq, d), len);
        let (v_q8, v_bf16) = q8_cache_of(&ctx, &v_f32, (kvh, max_seq, d), len);
        let q = Tensor::from_f32_as_bf16(&ctx, &q_f32, &[m, nq, d]).expect("q");
        let out_ref = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).expect("out_ref");
        let out_q8 = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).expect("out_q8");
        let scratch = Tensor::zeros(
            &ctx,
            &[sdpa_rows_split_q8_scratch_numel(m, nq, d, max_seq)],
            DType::F32,
        )
        .expect("scratch");
        let pos_buf =
            Tensor::from_bytes(&ctx, &(base as u32).to_ne_bytes(), &[1], DType::U32)
                .expect("pos");
        let pass = ctx.begin().expect("pass");
        sdpa_prefill(&ctx, &pass, &q, &k_bf16, &v_bf16, &out_ref, base, scale)
            .expect("prefill");
        sdpa_rows_split_q8(
            &ctx,
            &pass,
            &q,
            &k_q8,
            &v_q8,
            &out_q8,
            Pos::gpu(&pos_buf, 0, max_seq - m),
            scale,
            &scratch,
        )
        .expect("split_q8");
        pass.commit_wait().expect("commit");
        let got = out_q8.to_f32().expect("got");
        let exp = out_ref.to_f32().expect("exp");
        assert!(
            got.iter().all(|v| v.is_finite()),
            "m={m} base={base}: non-finite output"
        );
        let max_diff =
            got.iter().zip(&exp).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            max_diff <= 0.02,
            "m={m} base={base}: max diff {max_diff} exceeds tolerance"
        );
    }
}

/// Cooperative-matrix 8x8x8 BF16 -> F32 causal prompt attention
/// (`sdpa_prefill_m8`) against the CPU reference across partial/full tiles,
/// group sizes 1..=8, nonzero bases, and exact cache fills.
#[cfg(target_os = "linux")]
#[test]
fn sdpa_prefill_m8_matches_cpu_and_boundary() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix8_bf16()
        || !ctx.matrix8_f16()
        || ctx.max_workgroup_invocations() < SDPA_PREFILL_M8_THREADS
        || ctx.max_workgroup_shared_memory() < SDPA_PREFILL_M8_SHARED_BYTES
        || !ctx.subgroup_arithmetic_vote()
    {
        return;
    }
    let m8 = SDPA_PREFILL_M8_KERNEL;
    check_sdpa_prefill_with(m8, 1, 6, 6, 256, 512, 300, 111);
    check_sdpa_prefill_with(m8, 16, 8, 1, 256, 16, 0, 112);
    check_sdpa_prefill_with(m8, 31, 16, 2, 256, 64, 17, 113);
    check_sdpa_prefill_with(m8, 33, 12, 2, 256, 80, 47, 114);
    check_sdpa_prefill_with(m8, 65, 16, 4, 256, 256, 19, 115);
    check_sdpa_prefill_with(m8, 129, 16, 2, 256, 256, 33, 116);
}

/// Capability and limit gating for `sdpa_prefill_m8` refuses devices that do
/// not meet its workgroup invocation (256), shared-memory (22,272 B), or
/// subgroup arithmetic+vote requirements, falling back to `sdpa_prefill_tiled`.
#[test]
fn sdpa_prefill_m8_capability_gate_checks_all_limits() {
    assert!(sdpa_prefill_m8_eligible(false, true, 256, 22_272, true, 32, 224));
    assert!(sdpa_prefill_m8_eligible(false, true, 1024, 32_768, true, 256, 0));
    // 128-invocation limit must stay on sdpa_prefill_tiled.
    assert!(!sdpa_prefill_m8_eligible(false, true, 128, 32_768, true, 32, 224));
    // Below 22,272 B shared memory (including Vulkan 1.3 minimum 16 KiB) must stay on tiled.
    assert!(!sdpa_prefill_m8_eligible(false, true, 256, 22_271, true, 32, 224));
    assert!(!sdpa_prefill_m8_eligible(false, true, 256, 16_384, true, 32, 224));
    // Missing subgroup arithmetic/vote support must stay on sdpa_prefill_tiled.
    assert!(!sdpa_prefill_m8_eligible(false, true, 256, 32_768, false, 32, 224));
    // 16x16 matrix-unit GPUs or devices without 8x8x8 BF16 stay off m8.
    assert!(!sdpa_prefill_m8_eligible(true, true, 256, 32_768, true, 256, 0));
    assert!(!sdpa_prefill_m8_eligible(false, false, 256, 32_768, true, 256, 0));
    // Short prompts below the measured crossover stay on sdpa_prefill_tiled.
    assert!(!sdpa_prefill_m8_eligible(false, true, 256, 32_768, true, 16, 256));
    assert!(!sdpa_prefill_m8_eligible(false, true, 256, 32_768, true, 128, 0));
}

/// `sdpa_prefill_m8` preserves full BF16 dynamic range natively: large values
/// (`131072`), subnormal-in-FP16 values (`1e-20`), mixed-range columns
/// (`2^-32` alongside `1.0`), and causally masked future large values.
#[cfg(target_os = "linux")]
#[test]
fn sdpa_prefill_m8_overflow_fallback_preserves_bf16_range() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix8_bf16()
        || !ctx.matrix8_f16()
        || ctx.max_workgroup_invocations() < SDPA_PREFILL_M8_THREADS
        || ctx.max_workgroup_shared_memory() < SDPA_PREFILL_M8_SHARED_BYTES
        || !ctx.subgroup_arithmetic_vote()
    {
        return;
    }
    let (m, nq, kvh, d, max_seq, base_len) =
        (32usize, 4usize, 2usize, 256usize, 64usize, 16usize);
    let scale = 1.0 / (d as f32).sqrt();
    let filled = base_len + m;

    // Case 1: V = 131072.0 (> FP16 max 65504) with equal scores -> output must be exact 131072.0.
    let q = vec![0.0f32; m * nq * d];
    let k = vec![0.0f32; kvh * max_seq * d];
    let mut v = vec![0.0f32; kvh * max_seq * d];
    for h in 0..kvh {
        for pos in 0..filled {
            for i in 0..d {
                v[(h * max_seq + pos) * d + i] =
                    if (i & 1) == 0 { 131072.0 } else { -131072.0 };
            }
        }
    }
    let tq = Tensor::from_f32_as_bf16(&ctx, &q, &[m, nq, d]).expect("q");
    let tk = Tensor::from_f32_as_bf16(&ctx, &k, &[kvh, max_seq, d]).expect("k");
    let tv = Tensor::from_f32_as_bf16(&ctx, &v, &[kvh, max_seq, d]).expect("v");
    let out = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).expect("out");
    let pass = ctx.begin().expect("pass");
    sdpa_prefill_with(
        &ctx,
        &pass,
        SDPA_PREFILL_M8_KERNEL,
        &tq,
        &tk,
        &tv,
        &out,
        base_len.into(),
        scale,
    )
    .expect("sdpa_m8 overflow");
    pass.commit_wait().expect("commit");
    let got = out.to_f32().expect("read");
    for (idx, &val) in got.iter().enumerate() {
        let want = if (idx & 1) == 0 { 131072.0 } else { -131072.0 };
        assert_eq!(
            val, want,
            "overflow fallback mismatch at {idx}: got {val}, want {want}"
        );
    }

    // Case 2: Uniformly subnormal-in-FP16 V = 1e-20 -> must not flush to 0.
    let v_tiny_val = cpu_ref::round_bf16(&[1e-20f32])[0];
    let mut v_tiny = vec![0.0f32; kvh * max_seq * d];
    for h in 0..kvh {
        for pos in 0..filled {
            for i in 0..d {
                v_tiny[(h * max_seq + pos) * d + i] = v_tiny_val;
            }
        }
    }
    let tv_tiny =
        Tensor::from_f32_as_bf16(&ctx, &v_tiny, &[kvh, max_seq, d]).expect("v_tiny");
    let out_tiny = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).expect("out_tiny");
    let pass = ctx.begin().expect("pass");
    sdpa_prefill_with(
        &ctx,
        &pass,
        SDPA_PREFILL_M8_KERNEL,
        &tq,
        &tk,
        &tv_tiny,
        &out_tiny,
        base_len.into(),
        scale,
    )
    .expect("sdpa_m8 subnormal");
    pass.commit_wait().expect("commit");
    let got_tiny = out_tiny.to_f32().expect("read_tiny");
    for (idx, &val) in got_tiny.iter().enumerate() {
        assert!(
            (val - v_tiny_val).abs() <= v_tiny_val * 2e-2,
            "subnormal fallback mismatch at {idx}: got {val:e}, want {v_tiny_val:e}"
        );
    }

    // Case 3: Causally masked-out future V row > 65504 (only at the last position
    // base_len + m - 1) must not NaN-poison earlier query rows (0..m - 1), and
    // auto-dispatch via sdpa_prefill() at m = 32, base = 224 must match CPU.
    let (m3, base3, max_seq3) = (32usize, 224usize, 256usize);
    let q3 = vec![0.0f32; m3 * nq * d];
    let k3 = vec![0.0f32; kvh * max_seq3 * d];
    let mut v3 = vec![1.0f32; kvh * max_seq3 * d];
    for h in 0..kvh {
        for i in 0..d {
            v3[(h * max_seq3 + (base3 + m3 - 1)) * d + i] = 131072.0;
        }
    }
    let tq3 = Tensor::from_f32_as_bf16(&ctx, &q3, &[m3, nq, d]).expect("q3");
    let tk3 = Tensor::from_f32_as_bf16(&ctx, &k3, &[kvh, max_seq3, d]).expect("k3");
    let tv3 = Tensor::from_f32_as_bf16(&ctx, &v3, &[kvh, max_seq3, d]).expect("v3");
    let out3 = Tensor::zeros(&ctx, &[m3, nq, d], DType::BF16).expect("out3");
    let pass = ctx.begin().expect("pass");
    sdpa_prefill(&ctx, &pass, &tq3, &tk3, &tv3, &out3, base3, scale)
        .expect("sdpa_prefill auto");
    pass.commit_wait().expect("commit");
    let got3 = out3.to_f32().expect("read3");
    // Earlier rows (0..m3 - 1) never attend to position base3 + m3 - 1 -> exact 1.0.
    for row in 0..m3 - 1 {
        let off = row * nq * d;
        for &val in &got3[off..off + nq * d] {
            assert_eq!(
                val, 1.0,
                "future overflow row poisoned earlier row {row}: got {val}"
            );
        }
    }
    // Last row attends equally to 255 ones and one 131072 -> (255 + 131072) / 256.
    let want_last = (255.0 + 131072.0) / 256.0;
    let last_off = (m3 - 1) * nq * d;
    for &val in &got3[last_off..last_off + nq * d] {
        assert!(
            (val - want_last).abs() <= want_last * 2e-2,
            "last row mismatch: got {val}, want {want_last}"
        );
    }

    // Case 4: Mixed-range V columns (col 0 = 2^-32, col 1 = 1.0) with zero Q/K
    // must preserve col 0 = 2^-32 without flushing to zero.
    let v_col0 = 2.0f32.powi(-32);
    let mut v4 = vec![0.0f32; kvh * max_seq * d];
    for h in 0..kvh {
        for pos in 0..filled {
            v4[(h * max_seq + pos) * d] = v_col0;
            v4[(h * max_seq + pos) * d + 1] = 1.0;
        }
    }
    let tv4 = Tensor::from_f32_as_bf16(&ctx, &v4, &[kvh, max_seq, d]).expect("v4");
    let out4 = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).expect("out4");
    let pass = ctx.begin().expect("pass");
    sdpa_prefill_with(
        &ctx,
        &pass,
        SDPA_PREFILL_M8_KERNEL,
        &tq,
        &tk,
        &tv4,
        &out4,
        base_len.into(),
        scale,
    )
    .expect("sdpa_m8 mixed range");
    pass.commit_wait().expect("commit");
    let got4 = out4.to_f32().expect("read4");
    for row in 0..m {
        for h in 0..nq {
            let base_idx = (row * nq + h) * d;
            assert_eq!(
                got4[base_idx], v_col0,
                "mixed-range col 0 flushed at row={row} h={h}"
            );
            assert_eq!(
                got4[base_idx + 1],
                1.0,
                "mixed-range col 1 mismatch at row={row} h={h}"
            );
        }
    }

    // Case 5: Causally masked-out future V = 1.0 over past V = 2^-25 must not
    // alter earlier rows from 2^-25.
    let v_past = 2.0f32.powi(-25);
    let mut v5 = vec![v_past; kvh * max_seq * d];
    for h in 0..kvh {
        for i in 0..d {
            v5[(h * max_seq + (filled - 1)) * d + i] = 1.0;
        }
    }
    let tv5 = Tensor::from_f32_as_bf16(&ctx, &v5, &[kvh, max_seq, d]).expect("v5");
    let out5 = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).expect("out5");
    let pass = ctx.begin().expect("pass");
    sdpa_prefill_with(
        &ctx,
        &pass,
        SDPA_PREFILL_M8_KERNEL,
        &tq,
        &tk,
        &tv5,
        &out5,
        base_len.into(),
        scale,
    )
    .expect("sdpa_m8 masked future large V");
    pass.commit_wait().expect("commit");
    let got5 = out5.to_f32().expect("read5");
    for row in 0..m - 1 {
        let off = row * nq * d;
        for &val in &got5[off..off + nq * d] {
            assert_eq!(
                val, v_past,
                "masked future V=1.0 perturbed row {row}: got {val:e}"
            );
        }
    }

    // Case 6: Subnormal-in-FP16 Q (2^-25) paired with large K (+/-65280) and
    // V (+/-1.0) at scale = 1.0 must produce non-zero scores matching CPU
    // (dot = +/-256 * 2^-25 * 65280 ~= +/-0.498 -> tanh(0.498) ~= +0.461).
    let q_small = 2.0f32.powi(-25);
    let q6 = vec![q_small; m * nq * d];
    let mut k6 = vec![0.0f32; kvh * max_seq * d];
    let mut v6 = vec![0.0f32; kvh * max_seq * d];
    for h in 0..kvh {
        for pos in 0..filled {
            let sign = if (pos & 1) == 0 { 1.0 } else { -1.0 };
            for i in 0..d {
                k6[(h * max_seq + pos) * d + i] = sign * 65280.0;
                v6[(h * max_seq + pos) * d + i] = sign;
            }
        }
    }
    let tq6 = Tensor::from_f32_as_bf16(&ctx, &q6, &[m, nq, d]).expect("q6");
    let tk6 = Tensor::from_f32_as_bf16(&ctx, &k6, &[kvh, max_seq, d]).expect("k6");
    let tv6 = Tensor::from_f32_as_bf16(&ctx, &v6, &[kvh, max_seq, d]).expect("v6");
    let out6 = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).expect("out6");
    let pass = ctx.begin().expect("pass");
    sdpa_prefill_with(
        &ctx,
        &pass,
        SDPA_PREFILL_M8_KERNEL,
        &tq6,
        &tk6,
        &tv6,
        &out6,
        base_len.into(),
        1.0,
    )
    .expect("sdpa_m8 small Q large K");
    pass.commit_wait().expect("commit");
    let got6 = out6.to_f32().expect("read6");
    // Even-count prefixes (base_len + row + 1 even -> row odd) have equal + and - keys:
    // softmax output = (exp(s) - exp(-s)) / (exp(s) + exp(-s)) = tanh(s) where s = 256 * 2^-25 * 65280.
    let s_exact = (d as f32) * q_small * 65280.0;
    let want_even = s_exact.tanh();
    for row in (1..m).step_by(2) {
        let off = row * nq * d;
        for &val in &got6[off..off + nq * d] {
            assert!(
                (val - want_even).abs() <= 2e-2,
                "small Q x large K mismatch at row {row}: got {val}, want {want_even}"
            );
        }
    }
}

/// Fused `sdpa_decode_split64_gated` is bit-for-bit identical to
/// `sdpa_decode_split64` followed by `qwen36::attn_gate` across single-split
/// and multi-split contexts, for both typed and `_bits` pipelines, and rejects
/// empty caches and non-BF16 scratch tensors.
#[cfg(target_os = "linux")]
#[test]
fn sdpa_decode_split64_gated_matches_unfused_bitwise() {
    let ctx = MetalContext::new().expect("metal context");
    let splits = sdpa_split64_bits_scratch_splits(2048);
    for force_bits in [false, true] {
        FORCE_BITS.set(force_bits);
        for (nq, kvh) in [(16, 4), (24, 4), (16, 2)] {
            let d = 256usize;
            let max_seq = 1200usize;
            let partials =
                Tensor::zeros(&ctx, &[nq * splits * d], DType::F32).expect("p");
            let stats = Tensor::zeros(&ctx, &[nq * splits * 2], DType::F32).expect("s");
            for len in [1usize, 7, 64, 65, 300, 1100] {
                let mut rng = StdRng::seed_from_u64(200 + (nq * 31 + len) as u64);
                let q: Vec<f32> =
                    (0..nq * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
                let k: Vec<f32> = (0..kvh * max_seq * d)
                    .map(|_| rng.gen_range(-1.0f32..1.0))
                    .collect();
                let v: Vec<f32> = (0..kvh * max_seq * d)
                    .map(|_| rng.gen_range(-1.0f32..1.0))
                    .collect();
                let qg: Vec<f32> =
                    (0..nq * 2 * d).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
                let tq = Tensor::from_f32_as_bf16(&ctx, &q, &[nq, d]).expect("q");
                let tk =
                    Tensor::from_f32_as_bf16(&ctx, &k, &[kvh, max_seq, d]).expect("k");
                let tv =
                    Tensor::from_f32_as_bf16(&ctx, &v, &[kvh, max_seq, d]).expect("v");
                let tqg = Tensor::from_f32(&ctx, &qg, &[nq * 2 * d]).expect("qg");
                let out_unfused =
                    Tensor::zeros(&ctx, &[nq, d], DType::BF16).expect("out");
                let out_scratch =
                    Tensor::zeros(&ctx, &[nq, d], DType::BF16).expect("scr");
                let y_unfused = Tensor::zeros(&ctx, &[nq * d], DType::F32).expect("yu");
                let y_fused = Tensor::zeros(&ctx, &[nq * d], DType::F32).expect("yf");
                let scale = 1.0 / (d as f32).sqrt();
                let pass = ctx.begin().expect("pass");
                sdpa_decode_split64(
                    &ctx,
                    &pass,
                    &tq,
                    &tk,
                    &tv,
                    &out_unfused,
                    len,
                    scale,
                    (&partials, &stats),
                )
                .expect("unfused sdpa");
                pass.memory_barrier().expect("barrier");
                crate::kernels::qwen36::attn_gate(
                    &ctx,
                    &pass,
                    &out_unfused,
                    &tqg,
                    &y_unfused,
                    1,
                    nq,
                )
                .expect("attn_gate");
                pass.memory_barrier().expect("barrier");
                sdpa_decode_split64_gated(
                    &ctx,
                    &pass,
                    &tq,
                    &tk,
                    &tv,
                    &tqg,
                    &y_fused,
                    &out_scratch,
                    len,
                    scale,
                    (&partials, &stats),
                )
                .expect("fused sdpa");
                pass.commit_wait().expect("commit");
                let u: Vec<u32> =
                    y_unfused.to_f32().unwrap().iter().map(|f| f.to_bits()).collect();
                let f: Vec<u32> =
                    y_fused.to_f32().unwrap().iter().map(|f| f.to_bits()).collect();
                assert_eq!(
                    u, f,
                    "force_bits={force_bits} nq={nq} kvh={kvh} len={len}: fused combine+gate differed"
                );
            }
        }
    }
    FORCE_BITS.set(false);
    // Guard checks: len == 0 and non-BF16 out_scratch are rejected before dispatch.
    let (nq, kvh, d, max_seq) = (4usize, 1usize, 256usize, 64usize);
    let partials = Tensor::zeros(&ctx, &[nq * splits * d], DType::F32).expect("p");
    let stats = Tensor::zeros(&ctx, &[nq * splits * 2], DType::F32).expect("s");
    let tq = Tensor::zeros(&ctx, &[nq, d], DType::BF16).expect("q");
    let tk = Tensor::zeros(&ctx, &[kvh, max_seq, d], DType::BF16).expect("k");
    let tv = Tensor::zeros(&ctx, &[kvh, max_seq, d], DType::BF16).expect("v");
    let tqg = Tensor::zeros(&ctx, &[nq * 2 * d], DType::F32).expect("qg");
    let y = Tensor::zeros(&ctx, &[nq * d], DType::F32).expect("y");
    let scr_bf16 = Tensor::zeros(&ctx, &[nq, d], DType::BF16).expect("scr");
    let scr_f32 = Tensor::zeros(&ctx, &[nq, d], DType::F32).expect("scr_f32");
    let pass = ctx.begin().expect("pass");
    assert!(
        sdpa_decode_split64_gated(
            &ctx,
            &pass,
            &tq,
            &tk,
            &tv,
            &tqg,
            &y,
            &scr_bf16,
            0,
            1.0 / (d as f32).sqrt(),
            (&partials, &stats),
        )
        .is_err(),
        "len == 0 must fail"
    );
    assert!(
        sdpa_decode_split64_gated(
            &ctx,
            &pass,
            &tq,
            &tk,
            &tv,
            &tqg,
            &y,
            &scr_f32,
            8,
            1.0 / (d as f32).sqrt(),
            (&partials, &stats),
        )
        .is_err(),
        "non-BF16 out_scratch must fail"
    );
}

/// `sdpa_decode_split64_gated_batch` is bit-for-bit identical to the serial
/// per-row `sdpa_decode_split64_gated` loop for both the parallel single-barrier
/// path (`m * max_splits <= scratch_splits`) and the fallback path.
#[cfg(target_os = "linux")]
#[test]
fn sdpa_decode_split64_gated_batch_matches_per_row_bitwise() {
    let ctx = MetalContext::new().expect("metal context");
    let (nq, kvh, d, max_seq) = (16usize, 4usize, 256usize, 1200usize);
    let splits = sdpa_decode_scratch_splits(&ctx, nq, kvh, d);
    let partials_big =
        Tensor::zeros(&ctx, &[nq * splits * d], DType::F32).expect("p_big");
    let stats_big = Tensor::zeros(&ctx, &[nq * splits * 2], DType::F32).expect("s_big");
    // Small scratch forces the sequential fallback at longer contexts.
    let small_splits = 20usize;
    let partials_small =
        Tensor::zeros(&ctx, &[nq * small_splits * d], DType::F32).expect("p_sm");
    let stats_small =
        Tensor::zeros(&ctx, &[nq * small_splits * 2], DType::F32).expect("s_sm");
    let scale = 1.0 / (d as f32).sqrt();
    for m in [2usize, 3, 4] {
        for pos0 in [0usize, 62, 255, 1020] {
            let mut rng = StdRng::seed_from_u64(900 + (m * 97 + pos0) as u64);
            let q: Vec<f32> =
                (0..m * nq * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let k: Vec<f32> =
                (0..kvh * max_seq * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let v: Vec<f32> =
                (0..kvh * max_seq * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let qg: Vec<f32> =
                (0..m * nq * 2 * d).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
            let tq = Tensor::from_f32_as_bf16(&ctx, &q, &[m, nq, d]).expect("q");
            let kc = KvCache {
                values: Tensor::from_f32_as_bf16(&ctx, &k, &[kvh, max_seq, d])
                    .expect("k"),
                scales: None,
                side: None,
            };
            let vc = KvCache {
                values: Tensor::from_f32_as_bf16(&ctx, &v, &[kvh, max_seq, d])
                    .expect("v"),
                scales: None,
                side: None,
            };
            let tqg = Tensor::from_f32(&ctx, &qg, &[m * nq * 2 * d]).expect("qg");
            let out_scr = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).expect("scr");
            let y_serial = Tensor::zeros(&ctx, &[m * nq * d], DType::F32).expect("ys");
            let y_batch = Tensor::zeros(&ctx, &[m * nq * d], DType::F32).expect("yb");
            let y_fallback =
                Tensor::zeros(&ctx, &[m * nq * d], DType::F32).expect("yf");

            let pass = ctx.begin().expect("pass");
            for r in 0..m {
                let qr = tq.view(r * nq * d, &[nq, d]).expect("qr");
                let qgr = tqg.view(r * 2 * nq * d, &[2 * nq * d]).expect("qgr");
                let yr = y_serial.view(r * nq * d, &[nq * d]).expect("yr");
                let or = out_scr.view(r * nq * d, &[nq, d]).expect("or");
                sdpa_decode_split64_gated(
                    &ctx,
                    &pass,
                    &qr,
                    &kc.values,
                    &vc.values,
                    &qgr,
                    &yr,
                    &or,
                    pos0 + r + 1,
                    scale,
                    (&partials_big, &stats_big),
                )
                .expect("serial");
                if r + 1 < m {
                    pass.memory_barrier().expect("barrier");
                }
            }
            pass.memory_barrier().expect("barrier");
            sdpa_decode_split64_gated_batch(
                &ctx,
                &pass,
                &tq,
                &kc,
                &vc,
                &tqg,
                &y_batch,
                &out_scr,
                pos0,
                m,
                scale,
                (&partials_big, &stats_big),
            )
            .expect("batch");
            pass.memory_barrier().expect("barrier");
            sdpa_decode_split64_gated_batch(
                &ctx,
                &pass,
                &tq,
                &kc,
                &vc,
                &tqg,
                &y_fallback,
                &out_scr,
                pos0,
                m,
                scale,
                (&partials_small, &stats_small),
            )
            .expect("fallback");
            pass.commit_wait().expect("commit");

            let s_bits: Vec<u32> =
                y_serial.to_f32().unwrap().iter().map(|f| f.to_bits()).collect();
            let b_bits: Vec<u32> =
                y_batch.to_f32().unwrap().iter().map(|f| f.to_bits()).collect();
            let f_bits: Vec<u32> =
                y_fallback.to_f32().unwrap().iter().map(|f| f.to_bits()).collect();
            assert_eq!(s_bits, b_bits, "parallel batch differed at m={m} pos0={pos0}");
            assert_eq!(s_bits, f_bits, "fallback batch differed at m={m} pos0={pos0}");
        }
    }
}

/// `sdpa_decode_split64_bf16_gated_rows` must match row-by-row
/// `sdpa_decode_split64_bf16_gated` bit-for-bit on both the 2-wave batched fast
/// path (all rows `> 64`) and the per-row fallback path (mixed lengths
/// including `<= 64`).
#[cfg(target_os = "linux")]
#[test]
fn sdpa_decode_split64_bf16_gated_rows_matches_per_row_bitwise() {
    let ctx = MetalContext::new().expect("metal context");
    let (nq, kvh, d, max_seq) = (8usize, 2usize, 256usize, 256usize);
    let max_splits = max_seq.div_ceil(SDPA_SPLIT64);
    let partials_per_slot = nq * max_splits * d;
    let stats_per_slot = nq * max_splits * 2;
    let out_scratch_stride = nq * d;
    let scale = 1.0 / (d as f32).sqrt();

    let cases: [(&str, [usize; 4]); 2] =
        [("all_gt_64", [80, 129, 96, 193]), ("mixed_le_64", [32, 96, 64, 140])];

    for (case_name, lens) in cases {
        for m in 1..=4usize {
            let mut rng = StdRng::seed_from_u64(
                1400 + (m * 37 + lens[0] * 13 + case_name.len()) as u64,
            );
            let q: Vec<f32> =
                (0..m * nq * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let gate: Vec<f32> =
                (0..m * nq * d).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
            let tq = Tensor::from_f32_as_bf16(&ctx, &q, &[m, nq, d]).expect("q");
            let tgate =
                Tensor::from_f32_as_bf16(&ctx, &gate, &[m, nq, d]).expect("gate");
            let k_caches: Vec<KvCache> = (0..m)
                .map(|_| {
                    let k: Vec<f32> = (0..kvh * max_seq * d)
                        .map(|_| rng.gen_range(-1.0f32..1.0))
                        .collect();
                    KvCache {
                        values: Tensor::from_f32_as_bf16(&ctx, &k, &[kvh, max_seq, d])
                            .expect("k"),
                        scales: None,
                        side: None,
                    }
                })
                .collect();
            let v_caches: Vec<KvCache> = (0..m)
                .map(|_| {
                    let v: Vec<f32> = (0..kvh * max_seq * d)
                        .map(|_| rng.gen_range(-1.0f32..1.0))
                        .collect();
                    KvCache {
                        values: Tensor::from_f32_as_bf16(&ctx, &v, &[kvh, max_seq, d])
                            .expect("v"),
                        scales: None,
                        side: None,
                    }
                })
                .collect();
            let split_partials =
                Tensor::zeros(&ctx, &[m * partials_per_slot], DType::F32)
                    .expect("partials");
            let split_stats =
                Tensor::zeros(&ctx, &[m * stats_per_slot], DType::F32).expect("stats");
            let out_scratch =
                Tensor::zeros(&ctx, &[m * out_scratch_stride], DType::BF16)
                    .expect("out_scratch");
            let out_serial =
                Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).expect("out_serial");
            let out_rows =
                Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).expect("out_rows");

            let pass = ctx.begin().expect("pass");
            for r in 0..m {
                let qr = tq.view(r * nq * d, &[nq, d]).expect("qr");
                let gr = tgate.view(r * nq * d, &[nq, d]).expect("gr");
                let or = out_serial.view(r * nq * d, &[nq, d]).expect("or");
                let scr_r =
                    out_scratch.view(r * out_scratch_stride, &[nq, d]).expect("scr_r");
                let sp_r = split_partials
                    .view(r * partials_per_slot, &[partials_per_slot])
                    .expect("sp_r");
                let ss_r = split_stats
                    .view(r * stats_per_slot, &[stats_per_slot])
                    .expect("ss_r");
                sdpa_decode_split64_bf16_gated(
                    &ctx,
                    &pass,
                    &qr,
                    &k_caches[r],
                    &v_caches[r],
                    &gr,
                    &or,
                    &scr_r,
                    lens[r],
                    scale,
                    (&sp_r, &ss_r),
                )
                .expect("serial");
                if r + 1 < m {
                    pass.memory_barrier().expect("barrier");
                }
            }
            pass.memory_barrier().expect("barrier");
            sdpa_decode_split64_bf16_gated_rows(
                &ctx,
                &pass,
                &tq,
                |r| Ok(((&k_caches[r]).into(), (&v_caches[r]).into(), lens[r])),
                &tgate,
                &out_rows,
                &out_scratch,
                out_scratch_stride,
                scale,
                &split_partials,
                partials_per_slot,
                &split_stats,
                stats_per_slot,
            )
            .expect("rows");
            pass.commit_wait().expect("commit");

            assert_eq!(
                out_serial.contents(),
                out_rows.contents(),
                "case={case_name} m={m} lens={:?} differed bit-for-bit",
                &lens[..m]
            );
        }
    }
}

/// Interleaved A/B timing of `sdpa_prefill_rows` (baseline) vs
/// `sdpa_prefill_tiled` (new) across realistic Qwen3.5/3.6 prompt lengths.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn sdpa_prefill_tiled_vs_rows_timing() {
    use std::time::Instant;
    let ctx = MetalContext::new().expect("metal context");
    let d = 256usize;
    let scale = 1.0 / (d as f32).sqrt();
    for (label, nq, kvh, m, base) in [
        ("Qwen3.5-4B m=256", 16usize, 4usize, 256usize, 0usize),
        ("Qwen3.5-4B m=512", 16, 4, 512, 0),
        ("Qwen3.5-4B m=1024", 16, 4, 1024, 0),
        ("Qwen3.6-35B m=512", 16, 2, 512, 0),
        ("Qwen3.6-35B m=1024", 16, 2, 1024, 0),
        ("Qwen3.6-35B m=512 base=1024", 16, 2, 512, 1024),
    ] {
        let max_seq = base + m;
        let q = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
        let k = Tensor::zeros(&ctx, &[kvh, max_seq, d], DType::BF16).unwrap();
        let v = Tensor::zeros(&ctx, &[kvh, max_seq, d], DType::BF16).unwrap();
        let out = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
        let group = nq / kvh;
        let p_rows =
            ctx.pipeline(SDPA_PREFILL_ROWS_KERNEL, SOURCE, MslVersion::V3_1).unwrap();
        let p_tiled =
            ctx.pipeline(SDPA_PREFILL_TILED_KERNEL, SOURCE, MslVersion::V3_1).unwrap();
        let run_one = |tiled: bool| -> f64 {
            let t0 = Instant::now();
            let pass = ctx.begin().unwrap();
            let (pipe, grid) = if tiled {
                (
                    &p_tiled,
                    Grid::Threadgroups {
                        groups: (m.div_ceil(2), kvh, 1),
                        threadgroup: (32 * group, 1, 1),
                    },
                )
            } else {
                (
                    &p_rows,
                    Grid::Threadgroups {
                        groups: (m, kvh, 1),
                        threadgroup: (32 * group, 1, 1),
                    },
                )
            };
            pass.dispatch_with(
                pipe,
                &[q.binding(), k.binding(), v.binding(), out.binding()],
                &[
                    Param::U32(max_seq as u32),
                    Param::U32(base as u32),
                    Param::U32(m as u32),
                    Param::U32(nq as u32),
                    Param::U32(group as u32),
                    Param::F32(scale),
                ],
                grid,
            )
            .unwrap();
            pass.commit_wait().unwrap();
            t0.elapsed().as_secs_f64() * 1e3
        };
        // Warmup both arms.
        for _ in 0..2 {
            run_one(false);
            run_one(true);
        }
        // Interleaved ABBA x 5 pairs.
        let (mut rows_ms, mut tiled_ms) = (Vec::new(), Vec::new());
        for _ in 0..5 {
            rows_ms.push(run_one(false));
            tiled_ms.push(run_one(true));
            tiled_ms.push(run_one(true));
            rows_ms.push(run_one(false));
        }
        rows_ms.sort_by(f64::total_cmp);
        tiled_ms.sort_by(f64::total_cmp);
        let rm = rows_ms[rows_ms.len() / 2];
        let tm = tiled_ms[tiled_ms.len() / 2];
        eprintln!(
            "{label:28}: rows={rm:7.3} ms  tiled={tm:7.3} ms  speedup={:.2}x",
            rm / tm
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn attn_qkv_qsa_prep_q8_matches_unfused() {
    let ctx = MetalContext::new().expect("metal context");
    if ctx.max_workgroup_invocations() < 256 {
        return;
    }
    let (nq, nkv, n_idx, d, idx_d, rot, max_seq) = (16usize, 2, 4, 256, 128, 64, 64);
    let (theta, eps, rope_delta) = (10_000_000.0f32, 1e-6f32, 3i64);
    let mut rng = StdRng::seed_from_u64(9003);

    let q_norm = Tensor::from_f32_as_bf16(
        &ctx,
        &(0..d).map(|_| rng.gen_range(-0.5f32..0.5)).collect::<Vec<_>>(),
        &[d],
    )
    .unwrap();
    let k_norm = Tensor::from_f32_as_bf16(
        &ctx,
        &(0..d).map(|_| rng.gen_range(-0.5f32..0.5)).collect::<Vec<_>>(),
        &[d],
    )
    .unwrap();
    let idx_q_norm = Tensor::from_f32_as_bf16(
        &ctx,
        &(0..idx_d).map(|_| rng.gen_range(-0.5f32..0.5)).collect::<Vec<_>>(),
        &[idx_d],
    )
    .unwrap();

    // The fused arm's raw keys go to a ring of 16 rows, which the second chunk
    // wraps.
    let ring = 16usize;
    for (m, pos) in [(1usize, 5usize), (4, 14)] {
        let qg = Tensor::from_f32_as_bf16(
            &ctx,
            &(0..m * nq * 2 * d)
                .map(|_| rng.gen_range(-1.0f32..1.0))
                .collect::<Vec<_>>(),
            &[m, nq, 2 * d],
        )
        .unwrap();
        let k_new = Tensor::from_f32_as_bf16(
            &ctx,
            &(0..m * nkv * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect::<Vec<_>>(),
            &[m, nkv, d],
        )
        .unwrap();
        let v_new = Tensor::from_f32_as_bf16(
            &ctx,
            &(0..m * nkv * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect::<Vec<_>>(),
            &[m, nkv, d],
        )
        .unwrap();
        let idx_qk = Tensor::from_f32_as_bf16(
            &ctx,
            &(0..m * (n_idx + 1) * idx_d)
                .map(|_| rng.gen_range(-1.0f32..1.0))
                .collect::<Vec<_>>(),
            &[m, (n_idx + 1) * idx_d],
        )
        .unwrap();

        let q_ref = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
        let g_ref = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
        let kc_ref = KvCache::zeros(&ctx, KvFormat::Q8, nkv, max_seq, d).unwrap();
        let vc_ref = KvCache::zeros(&ctx, KvFormat::Q8, nkv, max_seq, d).unwrap();
        let iq_ref = Tensor::zeros(&ctx, &[m, n_idx, idx_d], DType::BF16).unwrap();
        let ik_ref = Tensor::zeros(&ctx, &[max_seq, idx_d], DType::BF16).unwrap();

        let q_fus = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
        let g_fus = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
        let kc_fus = KvCache::zeros(&ctx, KvFormat::Q8, nkv, max_seq, d).unwrap();
        let vc_fus = KvCache::zeros(&ctx, KvFormat::Q8, nkv, max_seq, d).unwrap();
        let iq_fus = Tensor::zeros(&ctx, &[m, n_idx, idx_d], DType::BF16).unwrap();
        let ik_fus = Tensor::zeros(&ctx, &[ring, idx_d], DType::BF16).unwrap();

        let pass = ctx.begin().unwrap();
        q_norm_rope_split_rows(
            &ctx, &pass, &qg, &q_norm, &q_ref, &g_ref, rot, pos, theta, eps, rope_delta,
        )
        .unwrap();
        k_norm_rope_scatter_rows(
            &ctx, &pass, &k_new, &k_norm, &kc_ref, rot, pos, theta, eps, rope_delta,
        )
        .unwrap();
        scatter_kv(&ctx, &pass, &vc_ref, &v_new, pos).unwrap();
        crate::kernels::qsa::qsa_prep_q(
            &ctx,
            &pass,
            &idx_qk,
            &idx_q_norm,
            &iq_ref,
            n_idx,
            rot,
            pos,
            theta,
            eps,
            Rope::Delta(rope_delta),
        )
        .unwrap();
        crate::kernels::qsa::qsa_scatter_keys(
            &ctx, &pass, &idx_qk, &ik_ref, n_idx, pos,
        )
        .unwrap();
        let did = attn_qkv_qsa_prep_q8(
            &ctx,
            &pass,
            &qg,
            &q_norm,
            &q_fus,
            &g_fus,
            &k_new,
            &k_norm,
            &kc_fus,
            &v_new,
            &vc_fus,
            &idx_qk,
            &idx_q_norm,
            &iq_fus,
            &ik_fus,
            nq,
            n_idx,
            rot,
            pos,
            m,
            theta,
            eps,
            rope_delta,
        )
        .unwrap();
        assert!(did);
        pass.commit_wait().unwrap();

        assert_eq!(q_ref.contents(), q_fus.contents(), "m={m} q");
        assert_eq!(g_ref.contents(), g_fus.contents(), "m={m} gate");
        assert_eq!(kc_ref.values.contents(), kc_fus.values.contents(), "m={m} k vals");
        assert_eq!(
            kc_ref.scales.as_ref().unwrap().contents(),
            kc_fus.scales.as_ref().unwrap().contents(),
            "m={m} k scales"
        );
        assert_eq!(vc_ref.values.contents(), vc_fus.values.contents(), "m={m} v vals");
        assert_eq!(
            vc_ref.scales.as_ref().unwrap().contents(),
            vc_fus.scales.as_ref().unwrap().contents(),
            "m={m} v scales"
        );
        assert_eq!(iq_ref.contents(), iq_fus.contents(), "m={m} idx_q");
        let row = |keys: &Tensor, r: usize| {
            keys.contents()[r * 2 * idx_d..(r + 1) * 2 * idx_d].to_vec()
        };
        for p in pos..pos + m {
            assert_eq!(row(&ik_ref, p), row(&ik_fus, p % ring), "m={m} idx_keys {p}");
        }
    }
}

#[test]
fn sdpa_decode_single_q8_gate_matches_split_and_sigmoid() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(4242);
    let (nq, kvh, d, cap) = (16usize, 2usize, 256usize, 260usize);
    let splits = sdpa_split64_scratch_splits(cap);
    let partials = Tensor::zeros(&ctx, &[nq * splits * d], DType::F32).unwrap();
    let stats = Tensor::zeros(&ctx, &[nq * splits * 2], DType::F32).unwrap();
    let scale = 1.0f32 / (d as f32).sqrt();

    let kv: Vec<f32> =
        (0..cap * kvh * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let vv: Vec<f32> =
        (0..cap * kvh * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let qv: Vec<f32> = (0..nq * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let gv: Vec<f32> = (0..nq * d).map(|_| rng.gen_range(-3.0f32..3.0)).collect();

    let kc = KvCache::zeros(&ctx, KvFormat::Q8, kvh, cap, d).unwrap();
    let vc = KvCache::zeros(&ctx, KvFormat::Q8, kvh, cap, d).unwrap();
    let kt = Tensor::from_f32_as_bf16(&ctx, &kv, &[cap, kvh, d]).unwrap();
    let vt = Tensor::from_f32_as_bf16(&ctx, &vv, &[cap, kvh, d]).unwrap();
    let tq = Tensor::from_f32_as_bf16(&ctx, &qv, &[nq, d]).unwrap();
    let tgate = Tensor::from_f32_as_bf16(&ctx, &gv, &[nq, d]).unwrap();
    let pass = ctx.begin().unwrap();
    scatter_kv(&ctx, &pass, &kc, &kt, 0).unwrap();
    scatter_kv(&ctx, &pass, &vc, &vt, 0).unwrap();
    pass.commit_wait().unwrap();

    for len in [1usize, 7, 32, 64, 65, 128, 140, 255, 256, 257, 260] {
        let out_unfused_attn = Tensor::zeros(&ctx, &[nq * d], DType::BF16).unwrap();
        let out_ref = Tensor::zeros(&ctx, &[nq * d], DType::BF16).unwrap();
        let out_fused = Tensor::zeros(&ctx, &[nq * d], DType::BF16).unwrap();
        let out_scratch = Tensor::zeros(&ctx, &[nq * d], DType::BF16).unwrap();
        let pass = ctx.begin().unwrap();
        // Mirror the gate's split boundary on both sides of 256 keys.
        #[cfg(target_os = "linux")]
        let single = len <= SDPA_SPLIT && ctx.max_workgroup_invocations() >= 256;
        #[cfg(not(target_os = "linux"))]
        let single = false;
        if single {
            sdpa_decode(
                &ctx,
                &pass,
                &tq,
                &kc,
                &vc,
                &out_unfused_attn,
                len,
                scale,
                Some((&partials, &stats)),
            )
            .unwrap();
        } else {
            sdpa_decode_split64(
                &ctx,
                &pass,
                &tq,
                &kc,
                &vc,
                &out_unfused_attn,
                len,
                scale,
                (&partials, &stats),
            )
            .unwrap();
        }
        pass.level_barrier(&[&out_unfused_attn]).unwrap();
        crate::kernels::elementwise::sigmoid_mul_bf16(
            &ctx,
            &pass,
            &tgate,
            &out_unfused_attn,
            &out_ref,
        )
        .unwrap();
        pass.level_barrier(&[&partials, &stats]).unwrap();
        sdpa_decode_split64_bf16_gated(
            &ctx,
            &pass,
            &tq,
            &kc,
            &vc,
            &tgate,
            &out_fused,
            &out_scratch,
            len,
            scale,
            (&partials, &stats),
        )
        .unwrap();
        pass.commit_wait().unwrap();

        assert_eq!(
            out_ref.contents(),
            out_fused.contents(),
            "len={len} single_q8_gate must match unfused sdpa_decode + sigmoid_mul_bf16 bit-for-bit"
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn sdpa_verify_q8_matches_individual_rows_bitwise() {
    let ctx = MetalContext::new().unwrap();
    if ctx.max_workgroup_invocations() < 256 {
        return;
    }
    let mut rng = StdRng::seed_from_u64(713);
    let (nq, kvh, d, cap, m) = (16usize, 2usize, 256usize, 524usize, 6usize);
    let mut data =
        |len| (0..len).map(|_| rng.gen_range(-1.0f32..1.0)).collect::<Vec<_>>();
    let (k, _) = q8_cache_of(&ctx, &data(kvh * cap * d), (kvh, cap, d), cap);
    let (v, _) = q8_cache_of(&ctx, &data(kvh * cap * d), (kvh, cap, d), cap);
    let q = Tensor::from_f32_as_bf16(&ctx, &data(m * nq * d), &[m, nq, d]).unwrap();
    let gate = Tensor::from_f32_as_bf16(&ctx, &data(m * nq * d), &[m, nq, d]).unwrap();
    let out = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
    let scratch = Tensor::zeros(
        &ctx,
        &[sdpa_rows_split_q8_scratch_numel(m, nq, d, cap)],
        DType::F32,
    )
    .unwrap();
    let n = nq * cap.div_ceil(SDPA_SPLIT64);
    let partials = Tensor::zeros(&ctx, &[n * d], DType::F32).unwrap();
    let stats = Tensor::zeros(&ctx, &[n * 2], DType::F32).unwrap();
    let tmp = Tensor::zeros(&ctx, &[nq, d], DType::BF16).unwrap();
    let step = Tensor::zeros(&ctx, &[nq, d], DType::BF16).unwrap();
    let scale = (d as f32).sqrt().recip();
    // Exercise the model's route. Matrix units replace BF16 staging with
    // gated decode. Other devices already read Q8 via the rows kernel.
    let run = |q: &Tensor, gate: &Tensor, out: &Tensor, pos: usize| {
        let pass = ctx.begin().unwrap();
        if !ctx.matrix_units() {
            sdpa_rows_split_q8(&ctx, &pass, q, &k, &v, out, pos, scale, &scratch)
                .unwrap();
        } else if q.shape()[0] == 1 {
            sdpa_decode_split64_bf16_gated(
                &ctx,
                &pass,
                q,
                &k,
                &v,
                gate,
                out,
                &tmp,
                pos + 1,
                scale,
                (&partials, &stats),
            )
            .unwrap();
        } else {
            sdpa_verify_q8_gated(
                &ctx, &pass, q, &k, &v, gate, out, pos, scale, &scratch,
            )
            .unwrap();
        }
        pass.commit_wait().unwrap();
    };
    for pos in [0, 128, 253, 256, 316, 510, 512] {
        run(&q, &gate, &out, pos);
        for r in 0..m {
            let row = |t: &Tensor| t.view(r * nq * d, &[1, nq, d]).unwrap();
            let qr = row(&q);
            let gr = row(&gate);
            run(&qr, &gr, &step, pos + r);
            assert!(row(&out).contents() == step.contents(), "pos={pos} row={r}");

            let want =
                q8_decode_ref(&qr.to_f32().unwrap(), &k, &v, nq, pos + r + 1, scale);
            let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            // Allow both BF16 roundings (attention and gate) plus the
            // same reduction error floor as the split decode reference.
            let gates = gr.to_f32().unwrap();
            for ((got, mut w), g) in
                step.to_f32().unwrap().into_iter().zip(want).zip(gates)
            {
                if ctx.matrix_units() {
                    w /= 1.0 + (-g).exp();
                }
                assert!(
                    (got - w).abs() <= w.abs() / 128.0 + top / 4096.0,
                    "pos={pos} row={r}: {got} vs {w}"
                );
            }
        }
    }
}

/// A reused verify scratch may hold NaN/Inf from a prior run. A batch
/// straddling a 64-key split boundary leaves the trailing splits of its
/// shorter rows unwritten (the split kernel writes `(-inf, 0)` stats and
/// returns), so the combine must skip empty splits instead of multiplying
/// stale partials by `0.0`. Stage 1 overwrites every split's stats, so a
/// NaN-poisoned scratch differs from a zeroed one only in those unwritten
/// partials: the outputs must still be bitwise identical.
#[cfg(target_os = "linux")]
#[test]
fn sdpa_verify_q8_nan_poisoned_scratch_matches_clean() {
    let ctx = MetalContext::new().unwrap();
    if ctx.max_workgroup_invocations() < 256 {
        return;
    }
    let mut rng = StdRng::seed_from_u64(713);
    let (nq, kvh, d, cap, m) = (16usize, 2usize, 256usize, 524usize, 6usize);
    let mut data =
        |len| (0..len).map(|_| rng.gen_range(-1.0f32..1.0)).collect::<Vec<_>>();
    let (k, _) = q8_cache_of(&ctx, &data(kvh * cap * d), (kvh, cap, d), cap);
    let (v, _) = q8_cache_of(&ctx, &data(kvh * cap * d), (kvh, cap, d), cap);
    let q = Tensor::from_f32_as_bf16(&ctx, &data(m * nq * d), &[m, nq, d]).unwrap();
    let gate = Tensor::from_f32_as_bf16(&ctx, &data(m * nq * d), &[m, nq, d]).unwrap();
    let numel = sdpa_rows_split_q8_scratch_numel(m, nq, d, cap);
    let clean = Tensor::zeros(&ctx, &[numel], DType::F32).unwrap();
    let poisoned = Tensor::from_f32(&ctx, &vec![f32::NAN; numel], &[numel]).unwrap();
    let out_clean = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
    let out_poisoned = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
    let scale = (d as f32).sqrt().recip();
    for pos in [63, 256, 316, 319, 320, 510, 512] {
        let pass = ctx.begin().unwrap();
        sdpa_verify_q8_gated(
            &ctx, &pass, &q, &k, &v, &gate, &out_clean, pos, scale, &clean,
        )
        .unwrap();
        pass.commit_wait().unwrap();
        let pass = ctx.begin().unwrap();
        sdpa_verify_q8_gated(
            &ctx,
            &pass,
            &q,
            &k,
            &v,
            &gate,
            &out_poisoned,
            pos,
            scale,
            &poisoned,
        )
        .unwrap();
        pass.commit_wait().unwrap();
        assert!(
            out_clean.contents() == out_poisoned.contents(),
            "pos={pos}: NaN-poisoned scratch changed the verify output"
        );
        assert!(
            out_poisoned.to_f32().unwrap().iter().all(|x| x.is_finite()),
            "pos={pos}: verify output contains NaN/Inf"
        );
    }
}

/// The NVFP4 twin of `sdpa_verify_q8_nan_poisoned_scratch_matches_clean`:
/// the NVFP4 split kernel leaves the same empty-split partials unwritten
/// and the combine is the same shader body.
#[cfg(target_os = "linux")]
#[test]
fn sdpa_verify_nvfp4_nan_poisoned_scratch_matches_clean() {
    let ctx = MetalContext::new().unwrap();
    if ctx.max_workgroup_invocations() < 256 {
        return;
    }
    let mut rng = StdRng::seed_from_u64(713);
    let (nq, kvh, d, cap, m) = (16usize, 2usize, 256usize, 524usize, 6usize);
    let mut data =
        |len| (0..len).map(|_| rng.gen_range(-1.0f32..1.0)).collect::<Vec<_>>();
    let k = nvfp4_cache_of(&ctx, &data(kvh * cap * d), (kvh, cap, d), cap);
    let v = nvfp4_cache_of(&ctx, &data(kvh * cap * d), (kvh, cap, d), cap);
    let q = Tensor::from_f32_as_bf16(&ctx, &data(m * nq * d), &[m, nq, d]).unwrap();
    let gate = Tensor::from_f32_as_bf16(&ctx, &data(m * nq * d), &[m, nq, d]).unwrap();
    let numel = sdpa_rows_split_q8_scratch_numel(m, nq, d, cap);
    let clean = Tensor::zeros(&ctx, &[numel], DType::F32).unwrap();
    let poisoned = Tensor::from_f32(&ctx, &vec![f32::NAN; numel], &[numel]).unwrap();
    let out_clean = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
    let out_poisoned = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
    let scale = (d as f32).sqrt().recip();
    for pos in [63, 256, 316, 319, 320, 510, 512] {
        let pass = ctx.begin().unwrap();
        sdpa_verify_q8_gated(
            &ctx, &pass, &q, &k, &v, &gate, &out_clean, pos, scale, &clean,
        )
        .unwrap();
        pass.commit_wait().unwrap();
        let pass = ctx.begin().unwrap();
        sdpa_verify_q8_gated(
            &ctx,
            &pass,
            &q,
            &k,
            &v,
            &gate,
            &out_poisoned,
            pos,
            scale,
            &poisoned,
        )
        .unwrap();
        pass.commit_wait().unwrap();
        assert!(
            out_clean.contents() == out_poisoned.contents(),
            "pos={pos}: NaN-poisoned scratch changed the NVFP4 verify output"
        );
        assert!(
            out_poisoned.to_f32().unwrap().iter().all(|x| x.is_finite()),
            "pos={pos}: NVFP4 verify output contains NaN/Inf"
        );
    }
}

/// With zero queries and gates each output is half of the live V mean.
/// Give each head a different last live value and poison the unused tail.
/// Neither the cache stride nor the number of splits is shared by rows.
#[test]
fn sdpa_decode_split64_gated_rows_matches_cpu_means() -> Result<()> {
    let ctx = MetalContext::new()?;
    let (nq, kvh, d) = (16, 2, 256);
    let lengths = [193usize, 65, 128, 129];
    let m = lengths.len();
    let q = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16)?;
    let gate = Tensor::zeros(&ctx, &[m, nq, 2 * d], DType::F32)?;
    let out = Tensor::zeros(&ctx, &[m, nq, d], DType::F32)?;
    let scratch = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16)?;
    let mut caches = Vec::new();
    for (r, len) in lengths.into_iter().enumerate() {
        let stride = len.next_multiple_of(4) + 4 * (r + 1);
        let shape = [kvh, stride, d];
        let k = Tensor::zeros(&ctx, &shape, DType::BF16)?;
        let mut v = vec![0.; kvh * stride * d];
        for (h, head) in v.chunks_mut(stride * d).enumerate() {
            head[(len - 1) * d..len * d].fill((1 << (r + h + 1)) as f32);
            head[len * d..].fill(-1024.);
        }
        caches.push((k, Tensor::from_f32_as_bf16(&ctx, &v, &shape)?));
    }
    // Space for all rows, then only one at a time.
    for splits in [16, 4] {
        let partials = Tensor::zeros(&ctx, &[nq, splits, d], DType::F32)?;
        let stats = Tensor::zeros(&ctx, &[nq, splits, 2], DType::F32)?;
        let pass = ctx.begin_concurrent()?;
        sdpa_decode_split64_gated_rows(
            &ctx,
            &pass,
            &q,
            |r| Ok(((&caches[r].0).into(), (&caches[r].1).into(), lengths[r])),
            &gate,
            &out,
            &scratch,
            m,
            1.0 / (d as f32).sqrt(),
            (&partials, &stats),
        )?;
        pass.commit_wait()?;
        for (i, head) in out.to_f32()?.chunks_exact(d).enumerate() {
            let (r, h) = (i / nq, i % nq / (nq / kvh));
            // The fused combine matches separate BF16 attention and F32 gating.
            let value = (1 << (r + h + 1)) as f32 / lengths[r] as f32;
            let mean = cpu_ref::round_bf16(&[value])[0] * 0.5;
            assert!(
                head.iter().all(|&x| x == mean),
                "row {r}, head {h}, splits {splits}: {} vs {mean}",
                head[0]
            );
        }
    }
    Ok(())
}

// --- NVFP4 block-16 KV cache CPU reference & exact bit tests ---

#[test]
fn nvfp4_format_metadata_and_row_sizing() {
    assert_eq!(KvFormat::Nvfp4.name(), "nvfp4");
    assert_eq!("nvfp4".parse::<KvFormat>().unwrap(), KvFormat::Nvfp4);
    assert_eq!(KvFormat::Nvfp4.row_bytes(16), 9);
    assert_eq!(KvFormat::Nvfp4.row_bytes(256), 144);
    assert_eq!(KvFormat::Nvfp4.row_bytes(256), 144);
    assert_eq!(KvFormat::Q8.row_bytes(256), 272);
    assert_eq!(KvFormat::Bf16.row_bytes(256), 512);
    assert!(KvFormat::Nvfp4.row_bytes(256) * 2 <= KvFormat::Q8.row_bytes(256) + 16);
}

#[test]
fn nvfp4_e4m3_scale_subnormals_normals_and_roundtrip() {
    // Zero clamps to 2^-9 (E4M3 byte 0x01).
    let (s0, b0) = nvfp4_f32_to_e4m3_rne(0.0);
    assert_eq!(b0, 0x01);
    assert_eq!(s0, 2f32.powi(-9));

    // Subnormal max (7 * 2^-9) and carry into smallest normal (2^-6 = 0x08).
    let (s_sub, b_sub) = nvfp4_f32_to_e4m3_rne(6.0 * 7.0 * 2f32.powi(-9));
    assert_eq!(b_sub, 0x07);
    assert_eq!(s_sub, 7.0 * 2f32.powi(-9));
    let (s_carry, b_carry) = nvfp4_f32_to_e4m3_rne(6.0 * 7.5 * 2f32.powi(-9));
    assert_eq!(b_carry, 0x08);
    assert_eq!(s_carry, 2f32.powi(-6));

    // Subnormal tie-to-even: 2.5 * 2^-9 rounds to 2 * 2^-9 (even).
    let (_, b_tie) = nvfp4_f32_to_e4m3_rne(6.0 * 2.5 * 2f32.powi(-9));
    assert_eq!(b_tie, 0x02);

    // Max finite E4M3 = 448.0 (0x7E); larger finite inputs clamp to 0x7E (never 0x7F NaN).
    let (s_max, b_max) = nvfp4_f32_to_e4m3_rne(6.0 * 448.0);
    assert_eq!(b_max, 0x7E);
    assert_eq!(s_max, 448.0);
    let (s_huge, b_huge) = nvfp4_f32_to_e4m3_rne(1.0e20);
    assert_eq!(b_huge, 0x7E);
    assert_eq!(s_huge, 448.0);

    // Every finite E4M3 byte 0x01..=0x7E round-trips identically.
    for byte in 0x01u8..=0x7Eu8 {
        let s = nvfp4_e4m3_to_f32(byte);
        assert!(s.is_finite() && s > 0.0, "byte={byte:#x} s={s}");
        let (s2, b2) = nvfp4_f32_to_e4m3_rne(6.0 * s);
        assert_eq!(b2, byte, "byte={byte:#x} -> s={s} -> b2={b2:#x}");
        assert_eq!(s2.to_bits(), s.to_bits());
    }
    assert!(nvfp4_e4m3_to_f32(NVFP4_NAN_SCALE).is_nan());
}

#[test]
fn nvfp4_e2m1_ties_to_even_and_sign_bits() {
    let scale = 1.0f32;
    let bf = |x: f32| half::bf16::from_f32(x).to_bits();
    // Zero and -0.0 both map to unsigned code 0 (never negative zero code 8).
    assert_eq!(nvfp4_encode_code(bf(0.0), scale), 0);
    assert_eq!(nvfp4_encode_code(bf(-0.0), scale), 0);
    // Midpoints {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0}: ties go to even codes {0,2,2,4,4,6,6}.
    let cases = [
        (0.25, 0u8),
        (0.75, 2),
        (1.25, 2),
        (1.75, 4),
        (2.50, 4),
        (3.50, 6),
        (5.00, 6),
        (-0.25, 0),
        (-0.75, 2 | 8),
        (-1.25, 2 | 8),
        (-1.75, 4 | 8),
        (-2.50, 4 | 8),
        (-3.50, 6 | 8),
        (-5.00, 6 | 8),
        (6.00, 7),
        (-6.00, 7 | 8),
        (100.0, 7),
        (-100.0, 7 | 8),
    ];
    for (x, want) in cases {
        assert_eq!(nvfp4_encode_code(bf(x), scale), want, "x={x}");
    }
}

#[test]
fn nvfp4_exhaustive_decode_exact_in_bf16_and_nan_marker() {
    // Check all 16 codes x 128 scale bytes against Splash's fast FP32->BF16 rule:
    // every finite product has zero low 16 FP32 bits (exact in BF16).
    for byte in 0u8..=0x7Fu8 {
        let mut codes = [0u8; 8];
        for (j, code) in codes.iter_mut().enumerate() {
            // Pack dim 2j = code 2j (low nibble), dim 2j+1 = code 2j+1 (high nibble).
            *code = (2 * j as u8) | (((2 * j + 1) as u8) << 4);
        }
        let f32s = nvfp4_dequantize_block_f32(&codes, byte);
        let bf16s = nvfp4_dequantize_block_bf16(&codes, byte);
        if byte == NVFP4_NAN_SCALE {
            assert!(f32s.iter().all(|x| x.is_nan()));
            assert!(bf16s.iter().all(|&b| b == 0x7FC0));
            continue;
        }
        let scale = nvfp4_e4m3_to_f32(byte);
        for d in 0..16 {
            let expected = nvfp4_decode_code(d as u8, scale);
            assert_eq!(f32s[d].to_bits(), expected.to_bits(), "byte={byte:#x} d={d}");
            // Exact in BF16: low 16 FP32 bits must be zero for every finite product!
            assert_eq!(
                expected.to_bits() & 0xFFFF,
                0,
                "byte={byte:#x} d={d} expected={expected} not exact in bf16"
            );
            assert_eq!(
                bf16s[d],
                (expected.to_bits() >> 16) as u16,
                "byte={byte:#x} d={d}"
            );
        }
    }
}

#[test]
fn nvfp4_block_packing_nibble_order_and_nonfinite_marker() {
    let bf = |x: f32| half::bf16::from_f32(x).to_bits();
    let vals: [u16; 16] = [
        bf(0.0),
        bf(6.0),
        bf(-6.0),
        bf(1.0),
        bf(-1.0),
        bf(2.0),
        bf(-2.0),
        bf(3.0),
        bf(-3.0),
        bf(4.0),
        bf(-4.0),
        bf(0.5),
        bf(-0.5),
        bf(1.5),
        bf(-1.5),
        bf(0.0),
    ];
    let (packed, sb) = nvfp4_quantize_block_bf16(&vals);
    assert_eq!(sb, 0x38); // scale = 1.0
    // dim 0 (0) low, dim 1 (6 -> 7) high -> 0x70
    assert_eq!(packed[0], 0x70);
    // dim 2 (-6 -> 0xF) low, dim 3 (1 -> 2) high -> 0x2F
    assert_eq!(packed[1], 0x2F);
    let deq = nvfp4_dequantize_block_bf16(&packed, sb);
    assert_eq!(deq, vals, "exact E2M1 grid values must round-trip bit-identically");

    for bad_bits in [0x7FC0u16, 0x7F80u16, 0xFF80u16, 0x7F81u16] {
        let mut block = vals;
        block[9] = bad_bits;
        let (_, sb_bad) = nvfp4_quantize_block_bf16(&block);
        assert_eq!(sb_bad, NVFP4_NAN_SCALE, "bad_bits={bad_bits:#x}");
        let deq_bad = nvfp4_dequantize_block_bf16(&[0x12; 8], sb_bad);
        assert!(deq_bad.iter().all(|&b| b == 0x7FC0));
    }
}

#[test]
fn rope_traditional_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(111);
    let theta = 1e5f32;
    for (m, heads, d, rot, base_pos) in
        [(1usize, 4usize, 64usize, 64usize, 0usize), (5, 3, 48, 16, 7)]
    {
        let x: Vec<f32> =
            (0..m * heads * d).map(|_| rng.gen_range(-1.5f32..1.5)).collect();
        let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[m, heads, d]).expect("x");
        let pass = ctx.begin().expect("pass");
        rope_traditional(&ctx, &pass, &tx, heads, rot, base_pos, theta)
            .expect("rope_traditional");
        pass.commit_wait().expect("commit");

        let mut expected = cpu_ref::round_bf16(&x);
        let half = rot / 2;
        for r in 0..m {
            let pos = (base_pos + r) as f32;
            for h in 0..heads {
                let row = (r * heads + h) * d;
                for j in 0..half {
                    let inv_freq = theta.powf(-2.0 * j as f32 / rot as f32);
                    let (sin, cos) = (pos * inv_freq).sin_cos();
                    let lo = expected[row + 2 * j];
                    let hi = expected[row + 2 * j + 1];
                    expected[row + 2 * j] = lo * cos - hi * sin;
                    expected[row + 2 * j + 1] = hi * cos + lo * sin;
                }
            }
        }
        cpu_ref::assert_close(&tx.to_f32().expect("read"), &expected, 2e-2, 2e-2);
    }
}

#[allow(clippy::too_many_arguments)]
fn check_sdpa_masked_bf16(
    m: usize,
    nq: usize,
    kvh: usize,
    d: usize,
    max_seq: usize,
    base_pos: usize,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
    seed: u64,
) {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(seed);
    let scale = 1.0 / (d as f32).sqrt();
    let filled = base_pos + m;
    let q: Vec<f32> = (0..m * nq * d).map(|_| rng.gen_range(-1.5f32..1.5)).collect();
    let mut k = vec![0.0f32; kvh * max_seq * d];
    let mut v = vec![0.0f32; kvh * max_seq * d];
    for h in 0..kvh {
        for pos in 0..filled {
            for i in 0..d {
                k[(h * max_seq + pos) * d + i] = rng.gen_range(-1.5f32..1.5);
                v[(h * max_seq + pos) * d + i] = rng.gen_range(-1.5f32..1.5);
            }
        }
    }

    let tq = Tensor::from_f32_as_bf16(&ctx, &q, &[m, nq, d]).expect("q");
    let tk = Tensor::from_f32_as_bf16(&ctx, &k, &[kvh, max_seq, d]).expect("k");
    let tv = Tensor::from_f32_as_bf16(&ctx, &v, &[kvh, max_seq, d]).expect("v");
    let k_cache = KvCache { values: tk, scales: None, side: None };
    let v_cache = KvCache { values: tv, scales: None, side: None };
    let out = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).expect("out");

    let pass = ctx.begin().expect("pass");
    sdpa_masked_bf16(
        &ctx,
        &pass,
        &tq,
        &k_cache,
        &v_cache,
        &out,
        base_pos,
        scale,
        sliding_window,
        logit_softcap,
    )
    .expect("sdpa_masked_bf16");
    pass.commit_wait().expect("commit");

    let (rq, rk, rv) =
        (cpu_ref::round_bf16(&q), cpu_ref::round_bf16(&k), cpu_ref::round_bf16(&v));
    let group = nq / kvh;
    let mut expected = vec![0.0f32; m * nq * d];
    for row in 0..m {
        let q_pos = base_pos + row;
        let end = q_pos + 1;
        let start =
            sliding_window.filter(|&w| w > 0).map_or(0, |w| end.saturating_sub(w));
        for hq in 0..nq {
            let hk = hq / group;
            let qv = &rq[(row * nq + hq) * d..(row * nq + hq + 1) * d];
            let mut scores = Vec::with_capacity(end - start);
            for pos in start..end {
                let kv_off = (hk * max_seq + pos) * d;
                let dot: f32 = (0..d).map(|i| qv[i] * rk[kv_off + i]).sum();
                let mut s = dot * scale;
                if let Some(cap) = logit_softcap
                    && cap > 0.0
                {
                    s = cap * (s / cap).clamp(-20.0, 20.0).tanh();
                }
                scores.push(s);
            }
            let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
            let sum: f32 = weights.iter().sum();
            for i in 0..d {
                let acc: f32 = weights
                    .iter()
                    .enumerate()
                    .map(|(j, &w)| w * rv[(hk * max_seq + start + j) * d + i])
                    .sum();
                expected[(row * nq + hq) * d + i] = acc / sum;
            }
        }
    }
    cpu_ref::assert_close(&out.to_f32().expect("read"), &expected, 2e-2, 2e-2);
}

#[test]
fn sdpa_masked_bf16_matches_cpu() {
    // m=1 decode, GQA nq > kvh, base_pos > 0, no window or softcap.
    check_sdpa_masked_bf16(1, 8, 2, 64, 32, 9, None, None, 121);
    // m=5 causal prefill, GQA nq > kvh, non-multiple-of-32 D, sliding window + softcap.
    check_sdpa_masked_bf16(5, 6, 2, 48, 32, 5, Some(4), Some(20.0), 122);
    // m=5 with D=128, base_pos=0, sliding_window=Some(4) (early rows truncated to 0).
    check_sdpa_masked_bf16(5, 4, 2, 128, 16, 0, Some(4), None, 123);
    // m=1 with D=256 and logit_softcap=Some(20.0).
    check_sdpa_masked_bf16(1, 4, 1, 256, 24, 12, None, Some(20.0), 124);
}

// --- Affine Q4 block-32 (`q4_gs32`) KV cache CPU reference & GPU tests ---

/// Builds an affine Q4 cache `[kvh, max_seq, d]` whose first `len` positions
/// hold `x` (`[kvh, max_seq, d]` f32, bf16-rounded) via the GPU `scatter_kv`
/// writer.
fn q4_cache_of(
    ctx: &MetalContext,
    x: &[f32],
    (kvh, max_seq, d): (usize, usize, usize),
    len: usize,
) -> KvCache {
    let cache = KvCache::zeros(ctx, KvFormat::Q4, kvh, max_seq, d).expect("q4 cache");
    let mut rows = vec![0.0f32; len * kvh * d];
    for t in 0..len {
        for h in 0..kvh {
            let src = (h * max_seq + t) * d;
            let dst = (t * kvh + h) * d;
            rows[dst..dst + d].copy_from_slice(&x[src..src + d]);
        }
    }
    let trows = Tensor::from_f32_as_bf16(ctx, &rows, &[len, kvh, d]).expect("rows");
    let pass = ctx.begin().expect("pass");
    scatter_kv(ctx, &pass, &cache, &trows, 0).expect("scatter q4");
    pass.commit_wait().expect("commit");
    cache
}

/// CPU f64 attention reference over the dequantized values of Q4 `k`/`v` caches
/// for `q` (`[nq, d]`) over keys `start..end` with optional `logit_softcap`.
#[allow(clippy::too_many_arguments)]
fn q4_decode_ref(
    q: &[f32],
    k: &KvCache,
    v: &KvCache,
    nq: usize,
    start: usize,
    end: usize,
    scale: f32,
    logit_softcap: Option<f32>,
) -> Vec<f32> {
    let (kvh, max_seq, d) = k.kv().shape();
    let group = nq / kvh;
    let groups = d / KV_Q4_GROUP;
    let k_vals = k.values.contents();
    let k_scales: &[u16] =
        bytemuck::cast_slice(k.scales.as_ref().expect("k scales").contents());
    let v_vals = v.values.contents();
    let v_scales: &[u16] =
        bytemuck::cast_slice(v.scales.as_ref().expect("v scales").contents());

    let deq_row = |vals: &[u8], scales: &[u16], h: usize, pos: usize| -> Vec<f64> {
        let row = h * max_seq + pos;
        let mut out = vec![0.0f64; d];
        for g in 0..groups {
            let v_off = row * (d / 2) + g * (KV_Q4_GROUP / 2);
            let s_off = (row * groups + g) * 2;
            let mut codes = [0u8; KV_Q4_GROUP / 2];
            codes.copy_from_slice(&vals[v_off..v_off + KV_Q4_GROUP / 2]);
            let block =
                q4_dequantize_block_f32(&codes, [scales[s_off], scales[s_off + 1]]);
            for i in 0..KV_Q4_GROUP {
                out[g * KV_Q4_GROUP + i] = f64::from(block[i]);
            }
        }
        out
    };

    let mut out = vec![0.0f32; nq * d];
    for hq in 0..nq {
        let h = hq / group;
        let qv = &q[hq * d..(hq + 1) * d];
        let mut scores = Vec::with_capacity(end - start);
        for pos in start..end {
            let kr = deq_row(k_vals, k_scales, h, pos);
            let dot: f64 = (0..d).map(|i| f64::from(qv[i]) * kr[i]).sum();
            let mut s = dot * f64::from(scale);
            if let Some(cap) = logit_softcap
                && cap > 0.0
            {
                let c = f64::from(cap);
                s = c * (s / c).clamp(-20.0, 20.0).tanh();
            }
            scores.push(s);
        }
        let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
        let sum: f64 = weights.iter().sum();
        let mut acc = vec![0.0f64; d];
        for (j, &w) in weights.iter().enumerate() {
            let vr = deq_row(v_vals, v_scales, h, start + j);
            for i in 0..d {
                acc[i] += w * vr[i];
            }
        }
        for i in 0..d {
            out[hq * d + i] = (acc[i] / sum) as f32;
        }
    }
    out
}

#[test]
fn q4_format_metadata_and_row_sizing() {
    assert_eq!(KvFormat::Q4.name(), "q4");
    assert_eq!("q4".parse::<KvFormat>().unwrap(), KvFormat::Q4);
    assert_eq!(KvFormat::Q4.row_bytes(32), 20);
    assert_eq!(KvFormat::Q4.row_bytes(64), 40);
    assert_eq!(KvFormat::Q4.row_bytes(128), 80);
    assert_eq!(KvFormat::Q4.row_bytes(256), 160);
    assert_eq!(KvFormat::Q8.row_bytes(256), 272);
    assert_eq!(KvFormat::Bf16.row_bytes(256), 512);
    // 1.7x smaller than Q8, 3.2x smaller than BF16.
    assert_eq!(KvFormat::Q4.row_bytes(256) * 17, KvFormat::Q8.row_bytes(256) * 10);
    assert_eq!(KvFormat::Q4.row_bytes(256) * 16, KvFormat::Bf16.row_bytes(256) * 5);

    let ctx = MetalContext::new().expect("metal context");
    for d in [32usize, 64, 128, 256] {
        let q4 = KvCache::zeros(&ctx, KvFormat::Q4, 2, 8, d).expect("q4");
        let q8 = KvCache::zeros(&ctx, KvFormat::Q8, 2, 8, d).expect("q8");
        assert_eq!(q4.kv().format().unwrap(), KvFormat::Q4);
        assert_eq!(q4.kv().shape(), (2, 8, d));
        assert_eq!(q8.kv().format().unwrap(), KvFormat::Q8);
        assert_eq!(q8.kv().shape(), (2, 8, d));
    }
}

#[test]
fn q4_quantize_dequantize_cpu_ref_and_gpu_parity() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(4041);
    let bf = |x: f32| half::bf16::from_f32(x).to_bits();

    for d in [64usize, 128, 256] {
        let (kvh, m, max_seq) = (2usize, 6usize, 12usize);
        let base_pos = 3usize;
        let mut raw_bits = vec![0u16; m * kvh * d];
        for t in 0..m {
            for h in 0..kvh {
                let row = (t * kvh + h) * d;
                match t {
                    0 => {
                        // All zeros and -0.0.
                        for i in 0..d {
                            raw_bits[row + i] =
                                if i % 2 == 0 { 0x0000 } else { 0x8000 };
                        }
                    }
                    1 => {
                        // Strictly negative range with large negative outlier.
                        for i in 0..d {
                            raw_bits[row + i] = bf(rng.gen_range(-8.0f32..-0.25));
                        }
                        raw_bits[row + 7] = bf(-42.5);
                    }
                    2 => {
                        // Constant non-zero shifted groups.
                        for g in 0..(d / KV_Q4_GROUP) {
                            let c = if g % 2 == 0 { 3.75 } else { -12.5 };
                            for i in 0..KV_Q4_GROUP {
                                raw_bits[row + g * KV_Q4_GROUP + i] = bf(c);
                            }
                        }
                    }
                    3 => {
                        // Asymmetric outliers + mixed positive/negative.
                        for i in 0..d {
                            raw_bits[row + i] = bf(rng.gen_range(-1.5f32..1.5));
                        }
                        raw_bits[row + 3] = bf(27.25);
                        raw_bits[row + d - 1] = bf(-19.5);
                    }
                    4 => {
                        // Non-finite values in selected groups (Inf, -Inf, NaN).
                        for i in 0..d {
                            raw_bits[row + i] = bf(rng.gen_range(-2.0f32..2.0));
                        }
                        raw_bits[row + 5] = 0x7F80; // +Inf
                        raw_bits[row + 35] = 0xFF80; // -Inf
                        if d >= 128 {
                            raw_bits[row + 99] = 0x7FC0; // NaN
                        }
                    }
                    _ => {
                        // General realistic distribution.
                        for i in 0..d {
                            raw_bits[row + i] = bf(rng.gen_range(-4.0f32..6.0));
                        }
                    }
                }
            }
        }

        let trows = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&raw_bits),
            &[m, kvh, d],
            DType::BF16,
        )
        .expect("bf16 rows");
        let cache = KvCache::zeros(&ctx, KvFormat::Q4, kvh, max_seq, d).expect("q4");
        let deq = Tensor::zeros(&ctx, &[kvh, max_seq, d], DType::BF16).expect("deq");

        let pass = ctx.begin().expect("pass");
        scatter_kv(&ctx, &pass, &cache, &trows, base_pos).expect("scatter_kv q4");
        pass.level_barrier(&[&cache.values, cache.scales.as_ref().unwrap()])
            .expect("barrier");
        kv_dequant_q4(&ctx, &pass, &cache, &deq, base_pos + m).expect("kv_dequant_q4");
        pass.commit_wait().expect("commit");

        let gpu_vals = cache.values.contents();
        let gpu_scales: &[u16] =
            bytemuck::cast_slice(cache.scales.as_ref().unwrap().contents());
        let gpu_deq: &[u16] = bytemuck::cast_slice(deq.contents());
        let groups = d / KV_Q4_GROUP;

        for t in 0..m {
            for h in 0..kvh {
                let src_row = (t * kvh + h) * d;
                let dst_row = h * max_seq + base_pos + t;
                for g in 0..groups {
                    let mut blk = [0u16; KV_Q4_GROUP];
                    blk.copy_from_slice(
                        &raw_bits[src_row + g * KV_Q4_GROUP
                            ..src_row + (g + 1) * KV_Q4_GROUP],
                    );
                    let (want_codes, want_params) = q4_quantize_block_bf16(&blk);
                    let v_off = dst_row * (d / 2) + g * (KV_Q4_GROUP / 2);
                    let s_off = (dst_row * groups + g) * 2;
                    assert_eq!(
                        &gpu_vals[v_off..v_off + KV_Q4_GROUP / 2],
                        &want_codes[..],
                        "D={d} t={t} h={h} g={g}: Q4 packed codes mismatch"
                    );
                    assert_eq!(
                        [gpu_scales[s_off], gpu_scales[s_off + 1]],
                        want_params,
                        "D={d} t={t} h={h} g={g}: Q4 scale/min mismatch"
                    );
                    let want_deq = q4_dequantize_block_bf16(&want_codes, want_params);
                    let d_off = dst_row * d + g * KV_Q4_GROUP;
                    assert_eq!(
                        &gpu_deq[d_off..d_off + KV_Q4_GROUP],
                        &want_deq[..],
                        "D={d} t={t} h={h} g={g}: Q4 dequantized BF16 mismatch"
                    );
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn k_norm_rope_scatter_q4_matches_unfused() {
    let ctx = MetalContext::new().expect("metal context");
    if ctx.max_workgroup_invocations() < 256 {
        return;
    }
    let mut rng = StdRng::seed_from_u64(4042);
    let (kvh, d, rot, max_seq, theta, eps, rope_delta) =
        (2usize, 256usize, 64usize, 32usize, 10_000_000.0f32, 1e-6f32, 2i64);
    let w = Tensor::from_f32_as_bf16(
        &ctx,
        &(0..d).map(|_| rng.gen_range(-0.5f32..0.5)).collect::<Vec<_>>(),
        &[d],
    )
    .unwrap();

    for (m, pos) in [(1usize, 5usize), (4, 11)] {
        let k_data: Vec<f32> =
            (0..m * kvh * d).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
        let k_fus = Tensor::from_f32_as_bf16(&ctx, &k_data, &[m, kvh, d]).unwrap();
        let k_ref = Tensor::from_f32_as_bf16(&ctx, &k_data, &[m, kvh, d]).unwrap();
        let kc_fus = KvCache::zeros(&ctx, KvFormat::Q4, kvh, max_seq, d).unwrap();
        let kc_ref = KvCache::zeros(&ctx, KvFormat::Q4, kvh, max_seq, d).unwrap();

        let pass = ctx.begin().unwrap();
        if m == 1 {
            k_norm_rope_scatter_decode(
                &ctx, &pass, &k_fus, &w, &kc_fus, rot, pos, theta, eps, rope_delta,
            )
            .unwrap();
        } else {
            k_norm_rope_scatter_rows(
                &ctx, &pass, &k_fus, &w, &kc_fus, rot, pos, theta, eps, rope_delta,
            )
            .unwrap();
        }
        crate::kernels::norm::rmsnorm_bf16(&ctx, &pass, &k_ref, &w, &k_ref, eps, 1.0)
            .unwrap();
        pass.level_barrier(&[&k_ref]).unwrap();
        rope_neox(&ctx, &pass, &k_ref, kvh, rot, pos, theta, Rope::Delta(rope_delta))
            .unwrap();
        pass.level_barrier(&[&k_ref]).unwrap();
        scatter_kv(&ctx, &pass, &kc_ref, &k_ref, pos).unwrap();
        pass.commit_wait().unwrap();

        assert_eq!(kc_ref.values.contents(), kc_fus.values.contents(), "m={m} vals");
        assert_eq!(
            kc_ref.scales.as_ref().unwrap().contents(),
            kc_fus.scales.as_ref().unwrap().contents(),
            "m={m} scales"
        );
    }
}

#[test]
fn sdpa_decode_q4_matches_cpu_ref() {
    let ctx = MetalContext::new().expect("metal context");
    for (nq, kvh, d) in [(8usize, 2usize, 64usize), (8, 2, 128), (16, 2, 256)] {
        let cap = 4096usize;
        let mut rng = StdRng::seed_from_u64(5000 + d as u64);
        let scale = 1.0f32 / (d as f32).sqrt();
        let kv: Vec<f32> =
            (0..kvh * cap * d).map(|_| rng.gen_range(-1.5f32..1.5)).collect();
        let vv: Vec<f32> =
            (0..kvh * cap * d).map(|_| rng.gen_range(-1.5f32..1.5)).collect();
        let qv: Vec<f32> = (0..nq * d).map(|_| rng.gen_range(-1.5f32..1.5)).collect();

        let kc = q4_cache_of(&ctx, &kv, (kvh, cap, d), cap);
        let vc = q4_cache_of(&ctx, &vv, (kvh, cap, d), cap);
        let tq = Tensor::from_f32_as_bf16(&ctx, &qv, &[nq, d]).unwrap();
        let rq = tq.to_f32().unwrap();

        let max_splits = cap.div_ceil(SDPA_SPLIT64).max(SDPA_MLX_BLOCKS);
        let partials = Tensor::zeros(&ctx, &[nq * max_splits * d], DType::F32).unwrap();
        let stats = Tensor::zeros(&ctx, &[nq * max_splits * 2], DType::F32).unwrap();

        for len in [1usize, 63, 64, 256, 513, 4096] {
            let out = Tensor::zeros(&ctx, &[nq, d], DType::BF16).unwrap();
            let pass = ctx.begin().unwrap();
            sdpa_decode_split64(
                &ctx,
                &pass,
                &tq,
                &kc,
                &vc,
                &out,
                len,
                scale,
                (&partials, &stats),
            )
            .unwrap();
            pass.commit_wait().unwrap();

            let want = q4_decode_ref(&rq, &kc, &vc, nq, 0, len, scale, None);
            cpu_ref::assert_close(&out.to_f32().unwrap(), &want, 2e-2, 2e-2);
        }

        // Also exercise the split-256 route (by capping scratch to 16 splits at len=4096)
        // and the fixed-128 strided route (by passing 128 splits directly).
        let p_256 = Tensor::zeros(&ctx, &[nq * 16 * d], DType::F32).unwrap();
        let s_256 = Tensor::zeros(&ctx, &[nq * 16 * 2], DType::F32).unwrap();
        let out_256 = Tensor::zeros(&ctx, &[nq, d], DType::BF16).unwrap();
        let out_f128 = Tensor::zeros(&ctx, &[nq, d], DType::BF16).unwrap();
        let pass = ctx.begin().unwrap();
        sdpa_decode(
            &ctx,
            &pass,
            &tq,
            &kc,
            &vc,
            &out_256,
            4096,
            scale,
            Some((&p_256, &s_256)),
        )
        .unwrap();
        sdpa_decode_q4_two_pass(
            &ctx,
            &pass,
            &tq,
            kc.kv(),
            vc.kv(),
            &out_f128,
            DecodeCombine::Plain,
            4096,
            scale,
            (&partials, &stats),
            "sdpa_decode_fixed128_q4",
            SDPA_MLX_BLOCKS,
            true,
        )
        .unwrap();
        pass.commit_wait().unwrap();
        let want_4096 = q4_decode_ref(&rq, &kc, &vc, nq, 0, 4096, scale, None);
        cpu_ref::assert_close(&out_256.to_f32().unwrap(), &want_4096, 2e-2, 2e-2);
        cpu_ref::assert_close(&out_f128.to_f32().unwrap(), &want_4096, 2e-2, 2e-2);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn sdpa_q4_gated_verify_and_batched_rows_match_cpu_and_single_row() {
    let ctx = MetalContext::new().expect("metal context");
    if ctx.max_workgroup_invocations() < 256 {
        return;
    }
    let mut rng = StdRng::seed_from_u64(6060);
    let (nq, kvh, d, cap) = (16usize, 2usize, 256usize, 600usize);
    let scale = 1.0f32 / (d as f32).sqrt();
    let mut data =
        |len| (0..len).map(|_| rng.gen_range(-1.5f32..1.5)).collect::<Vec<_>>();
    let kc = q4_cache_of(&ctx, &data(kvh * cap * d), (kvh, cap, d), cap);
    let vc = q4_cache_of(&ctx, &data(kvh * cap * d), (kvh, cap, d), cap);

    let splits = cap.div_ceil(SDPA_SPLIT64);
    let partials = Tensor::zeros(&ctx, &[8 * nq * splits * d], DType::F32).unwrap();
    let stats = Tensor::zeros(&ctx, &[8 * nq * splits * 2], DType::F32).unwrap();
    let tmp = Tensor::zeros(&ctx, &[8 * nq * d], DType::BF16).unwrap();

    for m in [1usize, 4, 8] {
        let q = Tensor::from_f32_as_bf16(&ctx, &data(m * nq * d), &[m, nq, d]).unwrap();
        let gate =
            Tensor::from_f32_as_bf16(&ctx, &data(m * nq * d), &[m, nq, d]).unwrap();
        let out_verify = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
        let out_batched = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
        let out_rows_split = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
        let step = Tensor::zeros(&ctx, &[nq, d], DType::BF16).unwrap();
        let v_scratch_n = sdpa_rows_split_q8_scratch_numel(m, nq, d, cap);
        let poisoned =
            Tensor::from_f32(&ctx, &vec![f32::NAN; v_scratch_n], &[v_scratch_n])
                .unwrap();

        for pos in [0usize, 63, 253, 256, 513] {
            let pass = ctx.begin().unwrap();
            sdpa_verify_q8_gated(
                &ctx,
                &pass,
                &q,
                &kc,
                &vc,
                &gate,
                &out_verify,
                pos,
                scale,
                &poisoned,
            )
            .unwrap();
            sdpa_decode_split64_bf16_gated_rows(
                &ctx,
                &pass,
                &q,
                |r| Ok((kc.kv(), vc.kv(), pos + r + 1)),
                &gate,
                &out_batched,
                &tmp,
                nq * d,
                scale,
                &partials,
                nq * splits * d,
                &stats,
                nq * splits * 2,
            )
            .unwrap();
            pass.commit_wait().unwrap();

            // Also test non-MU register-tiled `sdpa_rows_split_q4`.
            let pass = ctx.begin().unwrap();
            sdpa_rows_split_q4(
                &ctx,
                &pass,
                &q,
                &kc,
                &vc,
                &out_rows_split,
                pos,
                scale,
                &poisoned,
            )
            .unwrap();
            pass.commit_wait().unwrap();

            assert_eq!(
                out_verify.contents(),
                out_batched.contents(),
                "m={m} pos={pos}: verify vs batched rows must match bit-for-bit"
            );

            for r in 0..m {
                let qr = q.view(r * nq * d, &[nq, d]).unwrap();
                let gr = gate.view(r * nq * d, &[nq, d]).unwrap();
                let pass = ctx.begin().unwrap();
                sdpa_decode_split64_bf16_gated(
                    &ctx,
                    &pass,
                    &qr,
                    &kc,
                    &vc,
                    &gr,
                    &step,
                    &tmp.view(0, &[nq, d]).unwrap(),
                    pos + r + 1,
                    scale,
                    (
                        &partials.view(0, &[nq * splits * d]).unwrap(),
                        &stats.view(0, &[nq * splits * 2]).unwrap(),
                    ),
                )
                .unwrap();
                pass.commit_wait().unwrap();

                let vr = out_verify.view(r * nq * d, &[nq, d]).unwrap();
                assert_eq!(
                    vr.contents(),
                    step.contents(),
                    "m={m} pos={pos} row={r}: verify must match single-row gated decode bit-for-bit"
                );

                let rq = qr.to_f32().unwrap();
                let rg = gr.to_f32().unwrap();
                let want_ungated =
                    q4_decode_ref(&rq, &kc, &vc, nq, 0, pos + r + 1, scale, None);
                let want_gated: Vec<f32> = want_ungated
                    .iter()
                    .zip(&rg)
                    .map(|(&w, &g)| w / (1.0 + (-g).exp()))
                    .collect();
                cpu_ref::assert_close(&step.to_f32().unwrap(), &want_gated, 2e-2, 2e-2);
                let rs_row = out_rows_split.view(r * nq * d, &[nq, d]).unwrap();
                cpu_ref::assert_close(
                    &rs_row.to_f32().unwrap(),
                    &want_ungated,
                    2e-2,
                    2e-2,
                );
            }
        }
    }

    // Masked Q4 (sliding window + logit softcap) at D=128.
    let (mnq, mkvh, md, mcap, mm, mbase) =
        (4usize, 2usize, 128usize, 32usize, 5usize, 7usize);
    let mscale = 1.0f32 / (md as f32).sqrt();
    let mk = q4_cache_of(&ctx, &data(mkvh * mcap * md), (mkvh, mcap, md), mcap);
    let mv = q4_cache_of(&ctx, &data(mkvh * mcap * md), (mkvh, mcap, md), mcap);
    let mq =
        Tensor::from_f32_as_bf16(&ctx, &data(mm * mnq * md), &[mm, mnq, md]).unwrap();
    let mout = Tensor::zeros(&ctx, &[mm, mnq, md], DType::BF16).unwrap();
    let pass = ctx.begin().unwrap();
    sdpa_masked_q4(
        &ctx,
        &pass,
        &mq,
        &mk,
        &mv,
        &mout,
        mbase,
        mscale,
        Some(4),
        Some(20.0),
    )
    .unwrap();
    pass.commit_wait().unwrap();
    let mq_f = mq.to_f32().unwrap();
    let mout_f = mout.to_f32().unwrap();
    for r in 0..mm {
        let end = mbase + r + 1;
        let start = end.saturating_sub(4);
        let want = q4_decode_ref(
            &mq_f[r * mnq * md..(r + 1) * mnq * md],
            &mk,
            &mv,
            mnq,
            start,
            end,
            mscale,
            Some(20.0),
        );
        cpu_ref::assert_close(
            &mout_f[r * mnq * md..(r + 1) * mnq * md],
            &want,
            2e-2,
            2e-2,
        );
    }
}

/// Interleaved A/B timing probe comparing `KvFormat::Q8` vs `KvFormat::Q4`
/// decode attention latency and effective KV bandwidth at 4K, 16K, and 32K
/// context (`nq = 16, kvh = 2, d = 256`, 12 layers per pass).
#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn sdpa_decode_q4_vs_q8_timing() {
    use std::time::Instant;

    let ctx = MetalContext::new().expect("metal context");
    let (nq, kvh, d, layers) = (16usize, 2usize, 256usize, 12usize);
    let max_len = 32768usize;
    let scale = 1.0f32 / (d as f32).sqrt();
    let mut rng = StdRng::seed_from_u64(7777);

    let q_data: Vec<f32> = (0..nq * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let g_data: Vec<f32> = (0..nq * d).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
    let kv_data: Vec<f32> =
        (0..kvh * max_len * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let vv_data: Vec<f32> =
        (0..kvh * max_len * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();

    let tq = Tensor::from_f32_as_bf16(&ctx, &q_data, &[nq, d]).unwrap();
    let tg = Tensor::from_f32_as_bf16(&ctx, &g_data, &[nq, d]).unwrap();
    let out = Tensor::zeros(&ctx, &[nq, d], DType::BF16).unwrap();

    let (k_q8, _) = q8_cache_of(&ctx, &kv_data, (kvh, max_len, d), max_len);
    let (v_q8, _) = q8_cache_of(&ctx, &vv_data, (kvh, max_len, d), max_len);
    let k_q4 = q4_cache_of(&ctx, &kv_data, (kvh, max_len, d), max_len);
    let v_q4 = q4_cache_of(&ctx, &vv_data, (kvh, max_len, d), max_len);

    // 128 splits covers split64 at 4K (64 splits) and split256 at 16K/32K (64/128 splits).
    let max_splits = 128usize;
    let partials = Tensor::zeros(&ctx, &[nq * max_splits * d], DType::F32).unwrap();
    let stats = Tensor::zeros(&ctx, &[nq * max_splits * 2], DType::F32).unwrap();

    let run_one = |use_q4: bool, len: usize| -> f64 {
        let split = if len <= 8192 { SDPA_SPLIT64 } else { SDPA_SPLIT };
        let kernel = match (use_q4, split == SDPA_SPLIT64) {
            (false, true) => "sdpa_decode_split64_q8",
            (false, false) => "sdpa_decode_split_q8",
            (true, true) => "sdpa_decode_split64_q4",
            (true, false) => "sdpa_decode_split_q4",
        };
        let (kc, vc) =
            if use_q4 { (k_q4.kv(), v_q4.kv()) } else { (k_q8.kv(), v_q8.kv()) };
        let t0 = Instant::now();
        let pass = ctx.begin().unwrap();
        for _ in 0..layers {
            sdpa_decode_q8_split_inner(
                &ctx,
                &pass,
                &tq,
                kc,
                vc,
                &out,
                Some(&tg),
                len,
                1,
                scale,
                (&partials, &stats),
                split,
                kernel,
            )
            .unwrap();
            pass.level_barrier(&[&partials, &stats, &out]).unwrap();
        }
        pass.commit_wait().unwrap();
        t0.elapsed().as_secs_f64() * 1e3
    };

    for len in [4096usize, 16384, 32768] {
        // Warmup.
        for _ in 0..4 {
            let _ = run_one(false, len);
            let _ = run_one(true, len);
        }
        // Interleaved ABBA repeats.
        let mut q8_ms = Vec::new();
        let mut q4_ms = Vec::new();
        for _ in 0..7 {
            q8_ms.push(run_one(false, len));
            q4_ms.push(run_one(true, len));
            q4_ms.push(run_one(true, len));
            q8_ms.push(run_one(false, len));
        }
        q8_ms.sort_by(f64::total_cmp);
        q4_ms.sort_by(f64::total_cmp);
        let m8 = q8_ms[q8_ms.len() / 2];
        let m4 = q4_ms[q4_ms.len() / 2];
        let bytes_q8 = (layers * 2 * kvh * len * KvFormat::Q8.row_bytes(d)) as f64;
        let bytes_q4 = (layers * 2 * kvh * len * KvFormat::Q4.row_bytes(d)) as f64;
        let bw8 = bytes_q8 / (m8 * 1e6);
        let bw4 = bytes_q4 / (m4 * 1e6);
        eprintln!(
            "S={len:5} (12L, nq={nq}, kvh={kvh}, D={d}): Q8={m8:6.3} ms ({bw8:5.1} GB/s)  Q4={m4:6.3} ms ({bw4:5.1} GB/s)  speedup={:.2}x  KV_mem={:.2}->{:.2} MiB ({:.1}% saved)",
            m8 / m4,
            bytes_q8 / (1024.0 * 1024.0),
            bytes_q4 / (1024.0 * 1024.0),
            100.0 * (1.0 - bytes_q4 / bytes_q8),
        );
    }
}

/// Verifies ordered shared-max `sdpa_decode_combine*` (`TG = 256`) and
/// vectorized `sdpa_decode_combine_256*` (`TG = 64`, `F32x4`) match both the
/// legacy serial-scan combine bit-for-bit and a plain-Rust f32 CPU reference
/// across `D = 128, 256`, `m = 1, 4, 8, 16`, multiple split counts
/// (`1, 2, 7, 32, 64, 128, 256, 300, 512`), and empty causal splits (including
/// stale non-zero partials on empty splits).
#[cfg(target_os = "linux")]
#[test]
fn ordered_shared_max_decode_combine_matches_legacy_and_cpu_ref() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(9001);

    let cpu_combine = |partials: &[f32],
                       stats: &[f32],
                       nq: usize,
                       splits: usize,
                       d: usize|
     -> Vec<f32> {
        let mut out = vec![0.0f32; nq * d];
        for hq in 0..nq {
            let mut m = f32::NEG_INFINITY;
            for s in 0..splits {
                m = m.max(stats[(hq * splits + s) * 2]);
            }
            let mut l = 0.0f32;
            for s in 0..splits {
                let sm = stats[(hq * splits + s) * 2];
                let sl = stats[(hq * splits + s) * 2 + 1];
                if sl > 0.0 {
                    l += sl * (sm - m).exp();
                }
            }
            let inv_l = 1.0 / l;
            for dim in 0..d {
                let mut acc = 0.0f32;
                for s in 0..splits {
                    let sm = stats[(hq * splits + s) * 2];
                    let sl = stats[(hq * splits + s) * 2 + 1];
                    if sl > 0.0 {
                        acc += (sm - m).exp() * partials[(hq * splits + s) * d + dim];
                    }
                }
                out[hq * d + dim] = acc * inv_l;
            }
        }
        out
    };

    for (d, m_rows, splits, tight_sm) in [
        (128usize, 1usize, 1usize, false),
        (128, 4, 32, false),
        (128, 8, 300, true),
        (256, 1, 1, false),
        (256, 1, 2, false),
        (256, 1, 7, false),
        (256, 1, 16, true),
        (256, 6, 17, true),
        (256, 64, 17, true),
        (256, 4, 64, true),
        (256, 8, 128, false),
        (256, 16, 256, true),
        (256, 4, 300, false),
        (256, 1, 512, true),
    ] {
        let nq = 4 * m_rows;
        let mut p_data = vec![0.0f32; nq * splits * d];
        let mut s_data = vec![0.0f32; nq * splits * 2];
        for hq in 0..nq {
            // Leave trailing splits empty on odd heads when splits > 1 to test
            // causal verify empty-split skipping.
            let active =
                if splits > 1 && (hq & 1) == 1 { (splits / 2).max(1) } else { splits };
            for s in 0..splits {
                if s < active {
                    s_data[(hq * splits + s) * 2] = if tight_sm {
                        rng.gen_range(-0.5f32..0.5)
                    } else {
                        rng.gen_range(-8.0f32..4.0)
                    };
                    s_data[(hq * splits + s) * 2 + 1] = rng.gen_range(0.1f32..10.0);
                    for dim in 0..d {
                        p_data[(hq * splits + s) * d + dim] =
                            rng.gen_range(-2.0f32..2.0);
                    }
                } else {
                    s_data[(hq * splits + s) * 2] = f32::NEG_INFINITY;
                    s_data[(hq * splits + s) * 2 + 1] = 0.0;
                }
            }
        }
        let g_bf_data: Vec<f32> =
            (0..nq * d).map(|_| rng.gen_range(-3.0f32..3.0)).collect();
        let qg_f32_data: Vec<f32> =
            (0..nq * 2 * d).map(|_| rng.gen_range(-3.0f32..3.0)).collect();

        let tp = Tensor::from_f32(&ctx, &p_data, &[nq * splits * d]).unwrap();
        let ts = Tensor::from_f32(&ctx, &s_data, &[nq * splits * 2]).unwrap();
        let tg_bf = Tensor::from_f32_as_bf16(&ctx, &g_bf_data, &[nq, d]).unwrap();
        let tqg_f32 = Tensor::from_f32(&ctx, &qg_f32_data, &[nq, 2 * d]).unwrap();

        let out_leg = Tensor::zeros(&ctx, &[nq, d], DType::BF16).unwrap();
        let out_opt = Tensor::zeros(&ctx, &[nq, d], DType::BF16).unwrap();
        let out_opt_bits = Tensor::zeros(&ctx, &[nq, d], DType::BF16).unwrap();
        let out_leg_g = Tensor::zeros(&ctx, &[nq, d], DType::BF16).unwrap();
        let out_opt_g = Tensor::zeros(&ctx, &[nq, d], DType::BF16).unwrap();
        let out_opt_g_bits = Tensor::zeros(&ctx, &[nq, d], DType::BF16).unwrap();
        let out_leg_f32g = Tensor::zeros(&ctx, &[nq, d], DType::F32).unwrap();
        let out_f32g = Tensor::zeros(&ctx, &[nq, d], DType::F32).unwrap();
        let out_f32g_bits = Tensor::zeros(&ctx, &[nq, d], DType::F32).unwrap();

        let out_256 = Tensor::zeros(&ctx, &[nq, d], DType::BF16).unwrap();
        let out_256_bits = Tensor::zeros(&ctx, &[nq, d], DType::BF16).unwrap();
        let out_256_g = Tensor::zeros(&ctx, &[nq, d], DType::BF16).unwrap();
        let out_256_g_bits = Tensor::zeros(&ctx, &[nq, d], DType::BF16).unwrap();
        let out_256_f32g = Tensor::zeros(&ctx, &[nq, d], DType::F32).unwrap();
        let out_256_f32g_bits = Tensor::zeros(&ctx, &[nq, d], DType::F32).unwrap();

        let pass = ctx.begin().unwrap();
        let p_leg = ctx
            .pipeline("sdpa_decode_combine_legacy", SOURCE, MslVersion::V3_1)
            .unwrap();
        let p_opt =
            ctx.pipeline("sdpa_decode_combine", SOURCE, MslVersion::V3_1).unwrap();
        let p_opt_bits =
            ctx.pipeline("sdpa_decode_combine_bits", SOURCE, MslVersion::V3_1).unwrap();
        let p_leg_g = ctx
            .pipeline("sdpa_decode_combine_bf16_gate_legacy", SOURCE, MslVersion::V3_1)
            .unwrap();
        let p_opt_g = ctx
            .pipeline("sdpa_decode_combine_bf16_gate", SOURCE, MslVersion::V3_1)
            .unwrap();
        let p_opt_g_bits = ctx
            .pipeline("sdpa_decode_combine_bf16_gate_bits", SOURCE, MslVersion::V3_1)
            .unwrap();
        let p_leg_f32g = ctx
            .pipeline("sdpa_decode_combine_gate_legacy", SOURCE, MslVersion::V3_1)
            .unwrap();
        let p_f32g =
            ctx.pipeline("sdpa_decode_combine_gate", SOURCE, MslVersion::V3_1).unwrap();
        let p_f32g_bits = ctx
            .pipeline("sdpa_decode_combine_gate_bits", SOURCE, MslVersion::V3_1)
            .unwrap();

        let grid256 =
            Grid::Threadgroups { groups: (nq, 1, 1), threadgroup: (256, 1, 1) };
        let params = [&u32_bytes(d)[..], &u32_bytes(splits)[..]];
        pass.dispatch_at(
            &p_leg,
            &[tp.binding(), ts.binding(), out_leg.binding()],
            &params,
            grid256,
        )
        .unwrap();
        pass.dispatch_at(
            &p_opt,
            &[tp.binding(), ts.binding(), out_opt.binding()],
            &params,
            grid256,
        )
        .unwrap();
        pass.dispatch_at(
            &p_opt_bits,
            &[tp.binding(), ts.binding(), out_opt_bits.binding()],
            &params,
            grid256,
        )
        .unwrap();
        pass.dispatch_at(
            &p_leg_g,
            &[tp.binding(), ts.binding(), tg_bf.binding(), out_leg_g.binding()],
            &params,
            grid256,
        )
        .unwrap();
        pass.dispatch_at(
            &p_opt_g,
            &[tp.binding(), ts.binding(), tg_bf.binding(), out_opt_g.binding()],
            &params,
            grid256,
        )
        .unwrap();
        pass.dispatch_at(
            &p_opt_g_bits,
            &[tp.binding(), ts.binding(), tg_bf.binding(), out_opt_g_bits.binding()],
            &params,
            grid256,
        )
        .unwrap();
        pass.dispatch_at(
            &p_leg_f32g,
            &[tp.binding(), ts.binding(), tqg_f32.binding(), out_leg_f32g.binding()],
            &params,
            grid256,
        )
        .unwrap();
        pass.dispatch_at(
            &p_f32g,
            &[tp.binding(), ts.binding(), tqg_f32.binding(), out_f32g.binding()],
            &params,
            grid256,
        )
        .unwrap();
        pass.dispatch_at(
            &p_f32g_bits,
            &[tp.binding(), ts.binding(), tqg_f32.binding(), out_f32g_bits.binding()],
            &params,
            grid256,
        )
        .unwrap();

        if d == 256 {
            let grid64 =
                Grid::Threadgroups { groups: (nq, 1, 1), threadgroup: (64, 1, 1) };
            for (name, gated, dst) in [
                ("sdpa_decode_combine_256", None, &out_256),
                ("sdpa_decode_combine_256_bits", None, &out_256_bits),
                ("sdpa_decode_combine_256_bf16_gate", Some(&tg_bf), &out_256_g),
                (
                    "sdpa_decode_combine_256_bf16_gate_bits",
                    Some(&tg_bf),
                    &out_256_g_bits,
                ),
                ("sdpa_decode_combine_256_gate", Some(&tqg_f32), &out_256_f32g),
                (
                    "sdpa_decode_combine_256_gate_bits",
                    Some(&tqg_f32),
                    &out_256_f32g_bits,
                ),
            ] {
                let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1).unwrap();
                match gated {
                    None => pass
                        .dispatch_at(
                            &p,
                            &[tp.binding(), ts.binding(), dst.binding()],
                            &params,
                            grid64,
                        )
                        .unwrap(),
                    Some(g) => pass
                        .dispatch_at(
                            &p,
                            &[tp.binding(), ts.binding(), g.binding(), dst.binding()],
                            &params,
                            grid64,
                        )
                        .unwrap(),
                }
            }
        }
        pass.commit_wait().unwrap();

        // Bit-exact vs legacy combine!
        assert_eq!(
            out_opt.raw_bytes(),
            out_leg.raw_bytes(),
            "combine mismatch D={d} m={m_rows} splits={splits}"
        );
        assert_eq!(
            out_f32g.raw_bytes(),
            out_leg_f32g.raw_bytes(),
            "combine_gate mismatch D={d} m={m_rows} splits={splits}"
        );
        assert_eq!(
            out_opt_bits.raw_bytes(),
            out_leg.raw_bytes(),
            "combine_bits mismatch D={d} m={m_rows} splits={splits}"
        );
        assert_eq!(
            out_opt_g.raw_bytes(),
            out_leg_g.raw_bytes(),
            "combine_bf16_gate mismatch D={d} m={m_rows} splits={splits}"
        );
        assert_eq!(
            out_opt_g_bits.raw_bytes(),
            out_leg_g.raw_bytes(),
            "combine_bf16_gate_bits mismatch D={d} m={m_rows} splits={splits}"
        );
        assert_eq!(
            out_f32g.raw_bytes(),
            out_f32g_bits.raw_bytes(),
            "combine_gate_bits mismatch D={d} m={m_rows} splits={splits}"
        );
        if d == 256 {
            assert_eq!(
                out_256.raw_bytes(),
                out_leg.raw_bytes(),
                "combine_256 mismatch m={m_rows} splits={splits}"
            );
            assert_eq!(
                out_256_bits.raw_bytes(),
                out_leg.raw_bytes(),
                "combine_256_bits mismatch m={m_rows} splits={splits}"
            );
            assert_eq!(
                out_256_g.raw_bytes(),
                out_leg_g.raw_bytes(),
                "combine_256_bf16_gate mismatch m={m_rows} splits={splits}"
            );
            assert_eq!(
                out_256_g_bits.raw_bytes(),
                out_leg_g.raw_bytes(),
                "combine_256_bf16_gate_bits mismatch m={m_rows} splits={splits}"
            );
            assert_eq!(
                out_256_f32g.raw_bytes(),
                out_f32g.raw_bytes(),
                "combine_256_gate mismatch m={m_rows} splits={splits}"
            );
            assert_eq!(
                out_256_f32g_bits.raw_bytes(),
                out_f32g.raw_bytes(),
                "combine_256_gate_bits mismatch m={m_rows} splits={splits}"
            );
        }

        // Cross-check against CPU f32 reference.
        let cpu = cpu_combine(&p_data, &s_data, nq, splits, d);
        let gpu_plain = out_opt.to_f32().unwrap();
        let max_err = cpu
            .iter()
            .zip(&gpu_plain)
            .map(|(a, b)| (half::bf16::from_f32(*a).to_f32() - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 2e-2,
            "CPU ref mismatch D={d} m={m_rows} splits={splits}: max_err={max_err}"
        );
    }

    // Verify stale NaN partials on empty splits (`sl == 0.0`) do not poison output.
    let (nq, splits, d) = (4usize, 8usize, 256usize);
    let mut p_stale = vec![f32::NAN; nq * splits * d];
    let mut s_stale = vec![0.0f32; nq * splits * 2];
    for hq in 0..nq {
        for s in 0..splits {
            if s < 3 {
                s_stale[(hq * splits + s) * 2] = 0.5 * s as f32;
                s_stale[(hq * splits + s) * 2 + 1] = 1.0;
                let base = (hq * splits + s) * d;
                p_stale[base..base + d].fill(1.0);
            } else {
                s_stale[(hq * splits + s) * 2] = f32::NEG_INFINITY;
                s_stale[(hq * splits + s) * 2 + 1] = 0.0;
            }
        }
    }
    let tp = Tensor::from_f32(&ctx, &p_stale, &[nq * splits * d]).unwrap();
    let ts = Tensor::from_f32(&ctx, &s_stale, &[nq * splits * 2]).unwrap();
    let out1 = Tensor::zeros(&ctx, &[nq, d], DType::BF16).unwrap();
    let out2 = Tensor::zeros(&ctx, &[nq, d], DType::BF16).unwrap();
    let pass = ctx.begin().unwrap();
    let p1 = ctx.pipeline("sdpa_decode_combine", SOURCE, MslVersion::V3_1).unwrap();
    let p2 = ctx.pipeline("sdpa_decode_combine_256", SOURCE, MslVersion::V3_1).unwrap();
    let params = [&u32_bytes(d)[..], &u32_bytes(splits)[..]];
    pass.dispatch_at(
        &p1,
        &[tp.binding(), ts.binding(), out1.binding()],
        &params,
        Grid::Threadgroups { groups: (nq, 1, 1), threadgroup: (256, 1, 1) },
    )
    .unwrap();
    pass.dispatch_at(
        &p2,
        &[tp.binding(), ts.binding(), out2.binding()],
        &params,
        Grid::Threadgroups { groups: (nq, 1, 1), threadgroup: (64, 1, 1) },
    )
    .unwrap();
    pass.commit_wait().unwrap();
    assert!(out1.to_f32().unwrap().iter().all(|v| v.is_finite()));
    assert_eq!(out1.raw_bytes(), out2.raw_bytes());
}

/// Verifies `sdpa_rows_split_bf16_gated` and `sdpa_rows_split_{q8,q4,nvfp4}_bf16_gated`
/// match unfused `sdpa_rows_split*` + `sigmoid_mul_bf16` bit-for-bit across
/// `m = 1, 4, 8, 16` and multiple split counts.
#[cfg(target_os = "linux")]
#[test]
fn sdpa_rows_split_combine_gated_matches_unfused() {
    let ctx = MetalContext::new().expect("metal context");
    let (nq, kvh, d) = (8usize, 2usize, 256usize);
    let max_seq = 1024usize;
    let scale = 1.0f32 / (d as f32).sqrt();
    let mut rng = StdRng::seed_from_u64(31415);

    let k_f32: Vec<f32> =
        (0..kvh * max_seq * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let v_f32: Vec<f32> =
        (0..kvh * max_seq * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let tk_bf = Tensor::from_f32_as_bf16(&ctx, &k_f32, &[kvh, max_seq, d]).unwrap();
    let tv_bf = Tensor::from_f32_as_bf16(&ctx, &v_f32, &[kvh, max_seq, d]).unwrap();
    let (tk_q8, _) = q8_cache_of(&ctx, &k_f32, (kvh, max_seq, d), max_seq);
    let (tv_q8, _) = q8_cache_of(&ctx, &v_f32, (kvh, max_seq, d), max_seq);
    let tk_q4 = q4_cache_of(&ctx, &k_f32, (kvh, max_seq, d), max_seq);
    let tv_q4 = q4_cache_of(&ctx, &v_f32, (kvh, max_seq, d), max_seq);

    for (base_len, m) in [(64usize, 1usize), (130, 4), (300, 8), (600, 16)] {
        let q_f32: Vec<f32> =
            (0..m * nq * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let g_f32: Vec<f32> =
            (0..m * nq * d).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
        let tq = Tensor::from_f32_as_bf16(&ctx, &q_f32, &[m, nq, d]).unwrap();
        let tg = Tensor::from_f32_as_bf16(&ctx, &g_f32, &[m, nq, d]).unwrap();

        if ctx.matrix_units() {
            let need = sdpa_rows_split_scratch_numel(m, nq, d, base_len + m);
            let sc = Tensor::zeros(&ctx, &[need], DType::F32).unwrap();
            let raw_o = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
            let ref_g = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
            let fus_g = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
            let pass = ctx.begin().unwrap();
            sdpa_rows_split(
                &ctx, &pass, &tq, &tk_bf, &tv_bf, &raw_o, base_len, scale, &sc,
            )
            .unwrap();
            pass.level_barrier(&[&raw_o]).unwrap();
            crate::kernels::elementwise::sigmoid_mul_bf16(
                &ctx, &pass, &tg, &raw_o, &ref_g,
            )
            .unwrap();
            pass.level_barrier(&[&sc]).unwrap();
            sdpa_rows_split_bf16_gated(
                &ctx, &pass, &tq, &tk_bf, &tv_bf, &tg, &fus_g, base_len, scale, &sc,
            )
            .unwrap();
            pass.commit_wait().unwrap();
            assert_eq!(
                fus_g.raw_bytes(),
                ref_g.raw_bytes(),
                "sdpa_rows_split_bf16_gated mismatch base={base_len} m={m}"
            );
        }

        // Quantized rows-split combine (_bits): Q8 and Q4.
        let need_q = sdpa_rows_split_q8_scratch_numel(m, nq, d, base_len + m);
        let sc_q = Tensor::zeros(&ctx, &[need_q], DType::F32).unwrap();
        let raw_q8 = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
        let ref_q8 = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
        let fus_q8 = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
        let raw_q4 = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
        let ref_q4 = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
        let fus_q4 = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
        let pass = ctx.begin().unwrap();
        sdpa_rows_split_q8(
            &ctx, &pass, &tq, &tk_q8, &tv_q8, &raw_q8, base_len, scale, &sc_q,
        )
        .unwrap();
        pass.level_barrier(&[&raw_q8, &sc_q]).unwrap();
        crate::kernels::elementwise::sigmoid_mul_bf16(
            &ctx, &pass, &tg, &raw_q8, &ref_q8,
        )
        .unwrap();
        sdpa_rows_split_q8_bf16_gated(
            &ctx, &pass, &tq, &tk_q8, &tv_q8, &tg, &fus_q8, base_len, scale, &sc_q,
        )
        .unwrap();
        pass.level_barrier(&[&sc_q]).unwrap();
        sdpa_rows_split_q4(
            &ctx, &pass, &tq, &tk_q4, &tv_q4, &raw_q4, base_len, scale, &sc_q,
        )
        .unwrap();
        pass.level_barrier(&[&raw_q4, &sc_q]).unwrap();
        crate::kernels::elementwise::sigmoid_mul_bf16(
            &ctx, &pass, &tg, &raw_q4, &ref_q4,
        )
        .unwrap();
        sdpa_rows_split_q4_bf16_gated(
            &ctx, &pass, &tq, &tk_q4, &tv_q4, &tg, &fus_q4, base_len, scale, &sc_q,
        )
        .unwrap();
        pass.commit_wait().unwrap();
        assert_eq!(
            fus_q8.raw_bytes(),
            ref_q8.raw_bytes(),
            "sdpa_rows_split_q8_bf16_gated mismatch base={base_len} m={m}"
        );
        assert_eq!(
            fus_q4.raw_bytes(),
            ref_q4.raw_bytes(),
            "sdpa_rows_split_q4_bf16_gated mismatch base={base_len} m={m}"
        );
    }
}

/// Verifies `attn_gate_mul_to_i8_g32_b_qs` matches both the unfused
/// `sigmoid_mul_bf16` + `quant_bf16_to_i8_g32_b_qs` pair bit-for-bit and the
/// plain-Rust f32 CPU reference across `m = 1, 4, 8, 16, 17, 128, 130`, plus
/// zero and Inf/NaN edge cases.
#[cfg(target_os = "linux")]
#[test]
fn attn_gate_mul_to_i8_g32_b_qs_matches_unfused_and_cpu_ref() {
    use crate::kernels::quant::{i8_b_qs_scratch_bytes, quant_bf16_to_i8_g32_b_qs};

    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix16_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(8088);

    for (m, k) in [
        (1usize, 256usize),
        (4, 256),
        (8, 512),
        (16, 512),
        (17, 256),
        (128, 4096),
        (130, 512),
        (1024, 4096),
    ] {
        let g_f32: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-3.0f32..3.0)).collect();
        let o_f32: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
        let tg = Tensor::from_f32_as_bf16(&ctx, &g_f32, &[m, k]).unwrap();
        let to = Tensor::from_f32_as_bf16(&ctx, &o_f32, &[m, k]).unwrap();
        let mid = Tensor::zeros(&ctx, &[m, k], DType::BF16).unwrap();

        let need = i8_b_qs_scratch_bytes(m, k).unwrap();
        let sc_ref = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).unwrap();
        let sc_fus = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).unwrap();

        let pass = ctx.begin().unwrap();
        crate::kernels::elementwise::sigmoid_mul_bf16(&ctx, &pass, &tg, &to, &mid)
            .unwrap();
        pass.level_barrier(&[&mid]).unwrap();
        quant_bf16_to_i8_g32_b_qs(&ctx, &pass, &mid, &sc_ref).unwrap();
        attn_gate_mul_to_i8_g32_b_qs(&ctx, &pass, &tg, &to, &sc_fus, m, k).unwrap();
        pass.commit_wait().unwrap();

        assert_eq!(
            sc_fus.raw_bytes(),
            sc_ref.raw_bytes(),
            "attn_gate_mul_to_i8_g32_b_qs mismatch for m={m} k={k}"
        );

        // CPU f32 reference check.
        let g_bf = tg.to_f32().unwrap();
        let o_bf = to.to_f32().unwrap();
        let m_pad = m.div_ceil(16) * 16;
        let sx_off = (m_pad * k + 255) & !255;
        let meta_bytes = m_pad * (k / 32) * 4;
        let qs_off = (sx_off + meta_bytes + 255) & !255;
        let raw = sc_fus.raw_bytes();
        let sx_vals: &[f32] = bytemuck::cast_slice(&raw[sx_off..sx_off + meta_bytes]);
        let qs_vals: &[f32] = bytemuck::cast_slice(&raw[qs_off..qs_off + meta_bytes]);
        let k32 = k / 32;
        for row in 0..m.min(18) {
            let m_blk = row / 16;
            let row_local = row % 16;
            for g32 in 0..k32.min(16) {
                let mut amax = 0.0f32;
                let mut vals = [0.0f32; 32];
                for (j, slot) in vals.iter_mut().enumerate() {
                    let i = row * k + g32 * 32 + j;
                    let y = o_bf[i] / (1.0 + (-g_bf[i]).exp());
                    let b = half::bf16::from_f32(y).to_f32();
                    *slot = b;
                    amax = amax.max(b.abs());
                }
                let (exp_sx, exp_inv) =
                    if amax > f32::from_bits(0x0d80_0000) && amax.is_finite() {
                        (amax / 127.0, 127.0 / amax)
                    } else {
                        (0.0, 0.0)
                    };
                let exp_qsum: i32 = vals
                    .iter()
                    .map(|&v| {
                        (v * exp_inv).clamp(-127.0, 127.0).round_ties_even() as i32
                    })
                    .sum();
                let idx = (m_blk * k32 + g32) * 16 + row_local;
                assert!(
                    (sx_vals[idx] - exp_sx).abs() <= 1e-6 + 1e-5 * exp_sx.abs(),
                    "sx mismatch m={m} row={row} g32={g32}: gpu={} cpu={exp_sx}",
                    sx_vals[idx]
                );
                assert!(
                    (qs_vals[idx] - exp_qsum as f32).abs() <= 4.0,
                    "qs mismatch m={m} row={row} g32={g32}: gpu={} cpu={exp_qsum}",
                    qs_vals[idx]
                );
            }
        }
    }

    // Edge cases: zero row and Inf/NaN row.
    let (m, k) = (4usize, 64usize);
    let g_edge = vec![1.0f32; m * k];
    let mut o_edge = vec![0.0f32; m * k];
    o_edge[k..2 * k].fill(0.5);
    o_edge[2 * k] = f32::INFINITY;
    o_edge[3 * k + 35] = f32::NAN;
    let tg = Tensor::from_f32_as_bf16(&ctx, &g_edge, &[m, k]).unwrap();
    let to = Tensor::from_f32_as_bf16(&ctx, &o_edge, &[m, k]).unwrap();
    let need = i8_b_qs_scratch_bytes(m, k).unwrap();
    let sc = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).unwrap();
    let pass = ctx.begin().unwrap();
    attn_gate_mul_to_i8_g32_b_qs(&ctx, &pass, &tg, &to, &sc, m, k).unwrap();
    pass.commit_wait().unwrap();
    let m_pad = 16usize;
    let sx_off = (m_pad * k + 255) & !255;
    let meta_bytes = m_pad * (k / 32) * 4;
    let qs_off = (sx_off + meta_bytes + 255) & !255;
    let raw = sc.raw_bytes();
    let sx_u32: &[u32] = bytemuck::cast_slice(&raw[sx_off..sx_off + meta_bytes]);
    let qs_u32: &[u32] = bytemuck::cast_slice(&raw[qs_off..qs_off + meta_bytes]);
    assert_eq!(sx_u32[0], 0u32);
    assert_eq!(qs_u32[0], 0u32);
    assert_eq!(sx_u32[2], 0x7fc0_0000u32);
    assert_eq!(qs_u32[2], 0x7fc0_0000u32);
    assert_eq!(sx_u32[16 + 3], 0x7fc0_0000u32);
    assert_eq!(qs_u32[16 + 3], 0x7fc0_0000u32);
}

/// Verifies `attn_gate_mul_to_i8_g64_b_qs` matches both the unfused
/// `sigmoid_mul_bf16` + `quant_bf16_to_i8_g64_b_qs` pair bit-for-bit and the
/// plain-Rust f32 CPU reference across `m = 1, 4, 8, 16, 17, 128, 130, 1024`,
/// zero and Inf/NaN edge cases, plus `k % 64 != 0` and alignment guards.
#[cfg(target_os = "linux")]
#[test]
fn attn_gate_mul_to_i8_g64_b_qs_matches_unfused_and_cpu_ref() {
    use crate::kernels::quant::{i8_b_qs_g64_scratch_bytes, quant_bf16_to_i8_g64_b_qs};

    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix16_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(8064);

    for (m, k) in [
        (1usize, 256usize),
        (4, 256),
        (8, 512),
        (16, 512),
        (17, 256),
        (128, 4096),
        (130, 512),
        (1024, 4096),
    ] {
        let g_f32: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-3.0f32..3.0)).collect();
        let o_f32: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
        let tg = Tensor::from_f32_as_bf16(&ctx, &g_f32, &[m, k]).unwrap();
        let to = Tensor::from_f32_as_bf16(&ctx, &o_f32, &[m, k]).unwrap();
        let mid = Tensor::zeros(&ctx, &[m, k], DType::BF16).unwrap();

        let need = i8_b_qs_g64_scratch_bytes(m, k).unwrap();
        let sc_ref = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).unwrap();
        let sc_fus = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).unwrap();

        let pass = ctx.begin().unwrap();
        crate::kernels::elementwise::sigmoid_mul_bf16(&ctx, &pass, &tg, &to, &mid)
            .unwrap();
        pass.level_barrier(&[&mid]).unwrap();
        quant_bf16_to_i8_g64_b_qs(&ctx, &pass, &mid, &sc_ref).unwrap();
        attn_gate_mul_to_i8_g64_b_qs(&ctx, &pass, &tg, &to, &sc_fus, m, k).unwrap();
        pass.commit_wait().unwrap();

        assert_eq!(
            sc_fus.raw_bytes(),
            sc_ref.raw_bytes(),
            "attn_gate_mul_to_i8_g64_b_qs mismatch for m={m} k={k}"
        );

        let g_bf = tg.to_f32().unwrap();
        let o_bf = to.to_f32().unwrap();
        let m_pad = m.div_ceil(16) * 16;
        let sx_off = (m_pad * k + 255) & !255;
        let meta_bytes = m_pad * (k / 64) * 4;
        let qs_off = (sx_off + meta_bytes + 255) & !255;
        let raw = sc_fus.raw_bytes();
        let sx_vals: &[f32] = bytemuck::cast_slice(&raw[sx_off..sx_off + meta_bytes]);
        let qs_vals: &[f32] = bytemuck::cast_slice(&raw[qs_off..qs_off + meta_bytes]);
        let k64 = k / 64;
        for row in 0..m.min(18) {
            let m_blk = row / 16;
            let row_local = row % 16;
            for g64 in 0..k64.min(16) {
                let mut amax = 0.0f32;
                let mut vals = [0.0f32; 64];
                for (j, slot) in vals.iter_mut().enumerate() {
                    let i = row * k + g64 * 64 + j;
                    let y = o_bf[i] / (1.0 + (-g_bf[i]).exp());
                    let b = half::bf16::from_f32(y).to_f32();
                    *slot = b;
                    amax = amax.max(b.abs());
                }
                let (exp_sx, exp_inv) =
                    if amax > f32::from_bits(0x0d80_0000) && amax.is_finite() {
                        (amax / 127.0, 127.0 / amax)
                    } else {
                        (0.0, 0.0)
                    };
                let exp_qsum: i32 = vals
                    .iter()
                    .map(|&v| {
                        (v * exp_inv).clamp(-127.0, 127.0).round_ties_even() as i32
                    })
                    .sum();
                let idx = (m_blk * k64 + g64) * 16 + row_local;
                assert!(
                    (sx_vals[idx] - exp_sx).abs() <= 1e-6 + 1e-5 * exp_sx.abs(),
                    "g64 sx mismatch m={m} row={row} g64={g64}: gpu={} cpu={exp_sx}",
                    sx_vals[idx]
                );
                assert!(
                    (qs_vals[idx] - exp_qsum as f32).abs() <= 6.0,
                    "g64 qs mismatch m={m} row={row} g64={g64}: gpu={} cpu={exp_qsum}",
                    qs_vals[idx]
                );
            }
        }
    }

    // Edge cases: zero row and Inf/NaN rows.
    let (m, k) = (4usize, 128usize);
    let g_edge = vec![1.0f32; m * k];
    let mut o_edge = vec![0.0f32; m * k];
    o_edge[k..2 * k].fill(0.5);
    o_edge[2 * k] = f32::INFINITY;
    o_edge[3 * k + 70] = f32::NAN;
    let tg = Tensor::from_f32_as_bf16(&ctx, &g_edge, &[m, k]).unwrap();
    let to = Tensor::from_f32_as_bf16(&ctx, &o_edge, &[m, k]).unwrap();
    let need = i8_b_qs_g64_scratch_bytes(m, k).unwrap();
    let sc = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).unwrap();
    let pass = ctx.begin().unwrap();
    attn_gate_mul_to_i8_g64_b_qs(&ctx, &pass, &tg, &to, &sc, m, k).unwrap();
    pass.commit_wait().unwrap();
    let m_pad = 16usize;
    let sx_off = (m_pad * k + 255) & !255;
    let meta_bytes = m_pad * (k / 64) * 4;
    let qs_off = (sx_off + meta_bytes + 255) & !255;
    let raw = sc.raw_bytes();
    let sx_u32: &[u32] = bytemuck::cast_slice(&raw[sx_off..sx_off + meta_bytes]);
    let qs_u32: &[u32] = bytemuck::cast_slice(&raw[qs_off..qs_off + meta_bytes]);
    assert_eq!(sx_u32[0], 0u32);
    assert_eq!(qs_u32[0], 0u32);
    assert_eq!(sx_u32[2], 0x7fc0_0000u32);
    assert_eq!(qs_u32[2], 0x7fc0_0000u32);
    assert_eq!(sx_u32[16 + 3], 0x7fc0_0000u32);
    assert_eq!(qs_u32[16 + 3], 0x7fc0_0000u32);

    // K % 64 != 0, 4-byte alignment invariant, and undersized scratch guards.
    let tg96 = Tensor::zeros(&ctx, &[m, 96], DType::BF16).unwrap();
    let to96 = Tensor::zeros(&ctx, &[m, 96], DType::BF16).unwrap();
    let sc_big = Tensor::zeros(&ctx, &[need.div_ceil(2) + 8], DType::BF16).unwrap();
    assert!(sc_big.view(1, &[need.div_ceil(2)]).is_err());
    let sc_small = Tensor::zeros(&ctx, &[16], DType::U32).unwrap();
    let pass = ctx.begin().unwrap();
    assert!(
        attn_gate_mul_to_i8_g64_b_qs(&ctx, &pass, &tg96, &to96, &sc, m, 96).is_err()
    );
    assert!(
        attn_gate_mul_to_i8_g64_b_qs(&ctx, &pass, &tg, &to, &sc_small, m, k).is_err()
    );
    drop(pass);
}

/// Interleaved timing probe for split-K attention merge kernels (legacy vs
/// ordered shared-max `TG=256` vs vectorized `F32x4 TG=64`) at 4K/16K/32K
/// across `m = 1, 4, 8, 16`, plus `attn_gate_mul_to_i8_g32_b_qs` vs unfused.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn sdpa_combine_merge_timing() {
    use crate::kernels::quant::{i8_b_qs_scratch_bytes, quant_bf16_to_i8_g32_b_qs};
    use std::time::Instant;

    let ctx = MetalContext::new().expect("metal context");
    let (nq_per_row, d, layers) = (16usize, 256usize, 12usize);
    let mut rng = StdRng::seed_from_u64(6502);

    let p_leg = ctx
        .pipeline("sdpa_decode_combine_bf16_gate_legacy", SOURCE, MslVersion::V3_1)
        .unwrap();
    let p_256t = ctx
        .pipeline("sdpa_decode_combine_bf16_gate", SOURCE, MslVersion::V3_1)
        .unwrap();
    let p_64v4 = ctx
        .pipeline("sdpa_decode_combine_256_bf16_gate", SOURCE, MslVersion::V3_1)
        .unwrap();

    for &(label, splits) in &[("4K", 64usize), ("16K", 256usize), ("32K", 512usize)] {
        for m in [1usize, 4, 8, 16] {
            let nq = nq_per_row * m;
            let p_data: Vec<f32> =
                (0..nq * splits * d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let mut s_data = vec![0.0f32; nq * splits * 2];
            for i in 0..nq * splits {
                s_data[2 * i] = rng.gen_range(-5.0f32..3.0);
                s_data[2 * i + 1] = rng.gen_range(0.5f32..5.0);
            }
            let g_data: Vec<f32> =
                (0..nq * d).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
            let tp = Tensor::from_f32(&ctx, &p_data, &[nq * splits * d]).unwrap();
            let ts = Tensor::from_f32(&ctx, &s_data, &[nq * splits * 2]).unwrap();
            let tg = Tensor::from_f32_as_bf16(&ctx, &g_data, &[nq, d]).unwrap();
            let out = Tensor::zeros(&ctx, &[nq, d], DType::BF16).unwrap();

            let run_one = |mode: usize| -> f64 {
                let (pipe, tg_x) = match mode {
                    0 => (&p_leg, 256usize),
                    1 => (&p_256t, 256usize),
                    _ => (&p_64v4, 64usize),
                };
                let grid = Grid::Threadgroups {
                    groups: (nq, 1, 1),
                    threadgroup: (tg_x, 1, 1),
                };
                let params = [&u32_bytes(d)[..], &u32_bytes(splits)[..]];
                let t0 = Instant::now();
                let pass = ctx.begin().unwrap();
                for _ in 0..layers {
                    pass.dispatch_at(
                        pipe,
                        &[tp.binding(), ts.binding(), tg.binding(), out.binding()],
                        &params,
                        grid,
                    )
                    .unwrap();
                    pass.level_barrier(&[&out]).unwrap();
                }
                pass.commit_wait().unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            };

            for _ in 0..3 {
                let _ = run_one(0);
                let _ = run_one(1);
                let _ = run_one(2);
            }
            let mut t_leg = Vec::new();
            let mut t_256 = Vec::new();
            let mut t_v4 = Vec::new();
            for _ in 0..7 {
                t_leg.push(run_one(0));
                t_256.push(run_one(1));
                t_v4.push(run_one(2));
                t_v4.push(run_one(2));
                t_256.push(run_one(1));
                t_leg.push(run_one(0));
            }
            t_leg.sort_by(f64::total_cmp);
            t_256.sort_by(f64::total_cmp);
            t_v4.sort_by(f64::total_cmp);
            let ml = t_leg[t_leg.len() / 2];
            let m2 = t_256[t_256.len() / 2];
            let mv = t_v4[t_v4.len() / 2];
            eprintln!(
                "merge {label:3} (splits={splits:3}) m={m:2} (12L, D=256): legacy={ml:6.3} ms  opt256={m2:6.3} ms ({:.2}x)  vec4_64={mv:6.3} ms ({:.2}x)",
                ml / m2,
                ml / mv
            );
        }
    }

    if ctx.matrix16_int8() {
        let k = 4096usize;
        for m in [128usize, 512, 1024] {
            let g_f32: Vec<f32> =
                (0..m * k).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
            let o_f32: Vec<f32> =
                (0..m * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let tg = Tensor::from_f32_as_bf16(&ctx, &g_f32, &[m, k]).unwrap();
            let to = Tensor::from_f32_as_bf16(&ctx, &o_f32, &[m, k]).unwrap();
            let mid = Tensor::zeros(&ctx, &[m, k], DType::BF16).unwrap();
            let need = i8_b_qs_scratch_bytes(m, k).unwrap();
            let sc = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).unwrap();

            let run_one = |fused: bool| -> f64 {
                let t0 = Instant::now();
                let pass = ctx.begin().unwrap();
                for _ in 0..layers {
                    if fused {
                        attn_gate_mul_to_i8_g32_b_qs(&ctx, &pass, &tg, &to, &sc, m, k)
                            .unwrap();
                        pass.level_barrier(&[&sc]).unwrap();
                    } else {
                        crate::kernels::elementwise::sigmoid_mul_bf16(
                            &ctx, &pass, &tg, &to, &mid,
                        )
                        .unwrap();
                        pass.level_barrier(&[&mid]).unwrap();
                        quant_bf16_to_i8_g32_b_qs(&ctx, &pass, &mid, &sc).unwrap();
                        pass.level_barrier(&[&sc]).unwrap();
                    }
                }
                pass.commit_wait().unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            };
            for _ in 0..3 {
                let _ = run_one(false);
                let _ = run_one(true);
            }
            let mut unf = Vec::new();
            let mut fus = Vec::new();
            for _ in 0..7 {
                unf.push(run_one(false));
                fus.push(run_one(true));
                fus.push(run_one(true));
                unf.push(run_one(false));
            }
            unf.sort_by(f64::total_cmp);
            fus.sort_by(f64::total_cmp);
            let mu = unf[unf.len() / 2];
            let mf = fus[fus.len() / 2];
            eprintln!(
                "Attn gate i8 prep M={m:4} (12L, K={k}): unfused={mu:6.3} ms  fused={mf:6.3} ms  speedup={:.2}x",
                mu / mf
            );
        }
    }
}
