use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::cpu_ref;
use crate::kernels::mrope_axis;

fn random(rng: &mut StdRng, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..n).map(|_| rng.gen_range(lo..hi)).collect()
}

/// rmsnorm(+1) then partial NeoX RoPE on one head row, rounding like the kernel.
fn prep_head(
    x: &[f32],
    w: &[f32],
    rot: usize,
    pos: usize,
    theta: f32,
    eps: f32,
) -> Vec<f32> {
    prep_head_mrope(x, w, rot, [pos as u32; 3], theta, eps)
}

/// `prep_head` with a 3-axis position: pair `j` rotates by the axis
/// `mrope_axis` gives it (equal axes make this the scalar rule).
fn prep_head_mrope(
    x: &[f32],
    w: &[f32],
    rot: usize,
    pos: [u32; 3],
    theta: f32,
    eps: f32,
) -> Vec<f32> {
    let gain: Vec<f32> = w.iter().map(|v| 1.0 + v).collect();
    let mut normed = cpu_ref::round_bf16(&cpu_ref::rmsnorm(x, &gain, x.len(), eps));
    // The kernel rounds cos/sin, both products and the sum to bf16, like the
    // torch reference does on bf16 tensors.
    let bf = |v: f32| cpu_ref::round_bf16(&[v])[0];
    let half = rot / 2;
    for j in 0..half {
        let angle =
            pos[mrope_axis(j)] as f32 * theta.powf(-2.0 * j as f32 / rot as f32);
        let (c, s) = (bf(angle.cos()), bf(angle.sin()));
        let (lo, hi) = (normed[j], normed[half + j]);
        normed[j] = bf(bf(lo * c) - bf(hi * s));
        normed[half + j] = bf(bf(hi * c) + bf(lo * s));
    }
    normed
}

fn position_rows(ctx: &MetalContext, rows: &[[u32; 3]]) -> Tensor {
    let flat: Vec<u32> = rows.iter().flatten().copied().collect();
    Tensor::from_bytes(ctx, bytemuck::cast_slice(&flat), &[rows.len(), 3], DType::U32)
        .expect("positions")
}

/// Runs the indexer's query prep and block keys for the chunk at `base_pos`
/// with `rope` and returns `(q, blocks)`.
#[allow(clippy::too_many_arguments)]
fn prep_and_blocks(
    ctx: &MetalContext,
    qk: &[f32],
    wq: &[f32],
    wk: &[f32],
    cache_init: &[f32],
    m: usize,
    nh: usize,
    rot: usize,
    ratio: usize,
    base_pos: usize,
    rope: Rope<'_>,
) -> (Vec<f32>, Vec<f32>) {
    let d = INDEXER_D;
    let (theta, eps) = (1.0e7f32, 1e-6f32);
    let max_seq = cache_init.len() / d;
    let t_qk = Tensor::from_f32_as_bf16(ctx, qk, &[m, (nh + 1) * d]).expect("qk");
    let t_wq = Tensor::from_f32_as_bf16(ctx, wq, &[d]).expect("wq");
    let t_wk = Tensor::from_f32_as_bf16(ctx, wk, &[d]).expect("wk");
    let q = Tensor::zeros(ctx, &[m, nh, d], DType::BF16).expect("q");
    let cache =
        Tensor::from_f32_as_bf16(ctx, cache_init, &[max_seq, d]).expect("cache");
    let blocks =
        Tensor::zeros(ctx, &[max_seq / ratio, d], DType::BF16).expect("blocks");
    let first_block = base_pos / ratio;
    let count = (base_pos + m) / ratio - first_block;
    let pass = ctx.begin().expect("pass");
    qsa_prep_q(ctx, &pass, &t_qk, &t_wq, &q, nh, rot, base_pos, theta, eps, rope)
        .expect("prep q");
    qsa_scatter_keys(ctx, &pass, &t_qk, &cache, nh, base_pos).expect("scatter");
    qsa_block_keys(
        ctx,
        &pass,
        &cache,
        &t_wk,
        &blocks,
        ratio,
        first_block,
        count,
        rot,
        theta,
        eps,
        rope,
    )
    .expect("blocks");
    pass.commit_wait().expect("commit");
    (q.to_f32().expect("q"), blocks.to_f32().expect("blocks"))
}

/// The indexer's M-RoPE variants (queries at their own 3-axis positions,
/// block keys at their first token's) against the CPU rule, bit-exact
/// against the scalar kernels when the axes agree, and the scalar kernels'
/// delta against a shifted chunk, bit-exact. The position buffer starts at
/// the first block's first token, before the chunk, as the prefill's does.
#[test]
fn prep_q_and_block_keys_mrope_match_cpu_and_the_scalar_kernels() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(47);
    let (m, nh, d, rot, ratio, base_pos) =
        (7usize, 4usize, INDEXER_D, 64usize, 4usize, 9usize);
    let (theta, eps) = (1.0e7f32, 1e-6f32);
    let qk = cpu_ref::round_bf16(&random(&mut rng, m * (nh + 1) * d, -2.0, 2.0));
    let wq = cpu_ref::round_bf16(&random(&mut rng, d, -0.5, 0.5));
    let wk = cpu_ref::round_bf16(&random(&mut rng, d, -0.5, 0.5));
    let max_seq = 32usize;
    let cache_init = cpu_ref::round_bf16(&random(&mut rng, max_seq * d, -2.0, 2.0));
    let base = base_pos / ratio * ratio;
    let rows = base_pos + m - base;
    let mixed: Vec<[u32; 3]> = (0..rows)
        .map(|_| {
            [
                rng.gen_range(0..300u32),
                rng.gen_range(0..300u32),
                rng.gen_range(0..300u32),
            ]
        })
        .collect();
    let t_mixed = position_rows(&ctx, &mixed);
    let (q, blocks) = prep_and_blocks(
        &ctx,
        &qk,
        &wq,
        &wk,
        &cache_init,
        m,
        nh,
        rot,
        ratio,
        base_pos,
        Rope::Rows { positions: &t_mixed, base },
    );

    let mut expected_q = Vec::with_capacity(m * nh * d);
    let mut cache_ref = cache_init.clone();
    for r in 0..m {
        let row = &qk[r * (nh + 1) * d..(r + 1) * (nh + 1) * d];
        for h in 0..nh {
            expected_q.extend(prep_head_mrope(
                &row[h * d..(h + 1) * d],
                &wq,
                rot,
                mixed[base_pos + r - base],
                theta,
                eps,
            ));
        }
        cache_ref[(base_pos + r) * d..(base_pos + r + 1) * d]
            .copy_from_slice(&row[nh * d..]);
    }
    cpu_ref::assert_close(&q, &expected_q, 2e-2, 2e-2);
    let first_block = base_pos / ratio;
    let complete = (base_pos + m) / ratio;
    assert!(complete > first_block + 1, "the chunk completes several blocks");
    for b in first_block..complete {
        let mut pooled = vec![0.0f32; d];
        for i in 0..ratio {
            for (p, v) in pooled
                .iter_mut()
                .zip(&cache_ref[(b * ratio + i) * d..(b * ratio + i + 1) * d])
            {
                *p += v;
            }
        }
        let pooled: Vec<f32> = cpu_ref::round_bf16(
            &pooled.iter().map(|v| v / ratio as f32).collect::<Vec<_>>(),
        );
        // The block key takes the 3-axis position of its first token, which
        // for the first block lies before the chunk.
        let expected =
            prep_head_mrope(&pooled, &wk, rot, mixed[b * ratio - base], theta, eps);
        cpu_ref::assert_close(&blocks[b * d..(b + 1) * d], &expected, 2e-2, 2e-2);
    }
    assert!(blocks[complete * d..].iter().all(|&v| v == 0.0));

    // Text rows: bit-exact against the scalar kernels.
    let (q_scalar, blocks_scalar) = prep_and_blocks(
        &ctx,
        &qk,
        &wq,
        &wk,
        &cache_init,
        m,
        nh,
        rot,
        ratio,
        base_pos,
        Rope::Delta(0),
    );
    assert_ne!((&q, &blocks), (&q_scalar, &blocks_scalar));
    let text: Vec<[u32; 3]> = (0..rows).map(|i| [(base + i) as u32; 3]).collect();
    let t_text = position_rows(&ctx, &text);
    let (q_text, blocks_text) = prep_and_blocks(
        &ctx,
        &qk,
        &wq,
        &wk,
        &cache_init,
        m,
        nh,
        rot,
        ratio,
        base_pos,
        Rope::Rows { positions: &t_text, base },
    );
    assert_eq!(q_text, q_scalar);
    assert_eq!(blocks_text, blocks_scalar);

    // The delta on the scalar kernels: a chunk `ratio` positions later with
    // delta `-ratio` ropes identically; the blocks made of chunk rows alone
    // come out equal one slot later (the first block also pools cache rows
    // before the chunk, which differ between the two runs).
    let (q_shift, blocks_shift) = prep_and_blocks(
        &ctx,
        &qk,
        &wq,
        &wk,
        &cache_init,
        m,
        nh,
        rot,
        ratio,
        base_pos + ratio,
        Rope::Delta(-(ratio as i64)),
    );
    assert_eq!(q_shift, q_scalar);
    let inner = base_pos.div_ceil(ratio);
    assert!(inner < complete, "a block lies entirely inside the chunk");
    assert_eq!(
        blocks_shift[(inner + 1) * d..(complete + 1) * d],
        blocks_scalar[inner * d..complete * d]
    );
}

#[test]
fn prep_q_and_block_keys_match_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(41);
    let (m, nh, d, rot, ratio, base_pos) =
        (6usize, 4usize, INDEXER_D, 64usize, 4usize, 9usize);
    let (theta, eps) = (1.0e7f32, 1e-6f32);
    let qk = cpu_ref::round_bf16(&random(&mut rng, m * (nh + 1) * d, -2.0, 2.0));
    let wq = cpu_ref::round_bf16(&random(&mut rng, d, -0.5, 0.5));
    let wk = cpu_ref::round_bf16(&random(&mut rng, d, -0.5, 0.5));
    let max_seq = 32usize;
    let cache_init = cpu_ref::round_bf16(&random(&mut rng, max_seq * d, -2.0, 2.0));

    let t_qk = Tensor::from_f32_as_bf16(&ctx, &qk, &[m, (nh + 1) * d]).expect("qk");
    let t_wq = Tensor::from_f32_as_bf16(&ctx, &wq, &[d]).expect("wq");
    let t_wk = Tensor::from_f32_as_bf16(&ctx, &wk, &[d]).expect("wk");
    let q = Tensor::zeros(&ctx, &[m, nh, d], DType::BF16).expect("q");
    let cache =
        Tensor::from_f32_as_bf16(&ctx, &cache_init, &[max_seq, d]).expect("cache");
    let blocks =
        Tensor::zeros(&ctx, &[max_seq / ratio, d], DType::BF16).expect("blocks");

    // Blocks completed by this chunk: those whose four tokens all lie below
    // base_pos + m, starting at the first block touching the chunk.
    let first_block = base_pos / ratio;
    let complete = (base_pos + m) / ratio;
    let count = complete - first_block;
    let pass = ctx.begin().expect("pass");
    qsa_prep_q(
        &ctx,
        &pass,
        &t_qk,
        &t_wq,
        &q,
        nh,
        rot,
        base_pos,
        theta,
        eps,
        Rope::Delta(0),
    )
    .expect("prep q");
    qsa_scatter_keys(&ctx, &pass, &t_qk, &cache, nh, base_pos).expect("scatter");
    qsa_block_keys(
        &ctx,
        &pass,
        &cache,
        &t_wk,
        &blocks,
        ratio,
        first_block,
        count,
        rot,
        theta,
        eps,
        Rope::Delta(0),
    )
    .expect("blocks");
    pass.commit_wait().expect("commit");

    let mut expected_q = Vec::with_capacity(m * nh * d);
    let mut cache_ref = cache_init.clone();
    for r in 0..m {
        let row = &qk[r * (nh + 1) * d..(r + 1) * (nh + 1) * d];
        for h in 0..nh {
            expected_q.extend(prep_head(
                &row[h * d..(h + 1) * d],
                &wq,
                rot,
                base_pos + r,
                theta,
                eps,
            ));
        }
        cache_ref[(base_pos + r) * d..(base_pos + r + 1) * d]
            .copy_from_slice(&row[nh * d..]);
    }
    cpu_ref::assert_close(&q.to_f32().expect("q"), &expected_q, 2e-2, 2e-2);
    assert_eq!(cache.to_f32().expect("cache"), cache_ref);

    let got_blocks = blocks.to_f32().expect("blocks");
    for b in first_block..complete {
        let mut pooled = vec![0.0f32; d];
        for i in 0..ratio {
            for (p, v) in pooled
                .iter_mut()
                .zip(&cache_ref[(b * ratio + i) * d..(b * ratio + i + 1) * d])
            {
                *p += v;
            }
        }
        let pooled: Vec<f32> = cpu_ref::round_bf16(
            &pooled.iter().map(|v| v / ratio as f32).collect::<Vec<_>>(),
        );
        let expected = prep_head(&pooled, &wk, rot, b * ratio, theta, eps);
        cpu_ref::assert_close(&got_blocks[b * d..(b + 1) * d], &expected, 2e-2, 2e-2);
    }
    // Blocks outside the range stay untouched (zero).
    assert!(got_blocks[complete * d..].iter().all(|&v| v == 0.0));
}

#[test]
fn raw_key_ring_holds_two_chunks_in_a_power_of_two() {
    let rows = [1usize, 256, 512, 1024, 4096, 8192].map(raw_key_ring_rows);
    assert_eq!(rows, [1024, 1024, 1024, 2048, 8192, 16384]);
}

#[test]
fn raw_key_spans_split_where_the_ring_ends() {
    let spans = |first, n| raw_key_spans(first, n, 1024).collect::<Vec<_>>();
    assert_eq!(spans(5, 0), []);
    assert_eq!(spans(5, 7), [(5, 0, 7)]);
    assert_eq!(spans(1020, 4), [(1020, 0, 4)]);
    assert_eq!(spans(2046, 5), [(1022, 0, 2), (0, 2, 3)]);
    assert_eq!(spans(4096, 1024), [(0, 0, 1024)]);
}

/// Chunks that wrap a 32-row ring several times give the block keys of a store
/// that keeps all rows, byte for byte, with scalar and with 3-axis positions.
#[test]
fn ring_block_keys_match_a_full_store_byte_for_byte() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(53);
    let (nh, d, rot, ratio, tokens) = (4usize, INDEXER_D, 64usize, 4usize, 256usize);
    let (theta, eps) = (1.0e7f32, 1e-6f32);
    let wk = random(&mut rng, d, -0.5, 0.5);
    let t_wk = Tensor::from_f32_as_bf16(&ctx, &wk, &[d]).expect("wk");
    let rows: Vec<[u32; 3]> =
        (0..tokens).map(|_| [0; 3].map(|_: u32| rng.gen_range(0..300))).collect();
    let positions = position_rows(&ctx, &rows);
    for mrope in [false, true] {
        let rope = || match mrope {
            false => Rope::Delta(-3),
            true => Rope::Rows { positions: &positions, base: 0 },
        };
        let stores = [32usize, tokens].map(|rows| {
            let keys = Tensor::zeros(&ctx, &[rows, d], DType::BF16).expect("keys");
            let blocks = Tensor::zeros(&ctx, &[tokens / ratio, d], DType::BF16);
            (keys, blocks.expect("blocks"))
        });
        let mut pos = 4usize;
        for m in [1usize, 16, 15, 2, 16, 7, 16, 16, 1, 1, 1, 13, 16, 16, 16, 16] {
            let qk = random(&mut rng, m * (nh + 1) * d, -2.0, 2.0);
            let t_qk = Tensor::from_f32_as_bf16(&ctx, &qk, &[m, (nh + 1) * d]);
            let t_qk = t_qk.expect("qk");
            let (first, end) = (pos / ratio, (pos + m) / ratio);
            let pass = ctx.begin().expect("pass");
            for (keys, _) in &stores {
                qsa_scatter_keys(&ctx, &pass, &t_qk, keys, nh, pos).expect("scatter");
            }
            pass.level_barrier(&[]).expect("barrier");
            for (keys, blocks) in &stores {
                qsa_block_keys(
                    &ctx,
                    &pass,
                    keys,
                    &t_wk,
                    blocks,
                    ratio,
                    first,
                    end - first,
                    rot,
                    theta,
                    eps,
                    rope(),
                )
                .expect("blocks");
            }
            pass.commit_wait().expect("commit");
            pos += m;
        }
        assert!(pos > 5 * 32, "the ring wraps");
        let [ring, full] = stores.map(|(_, blocks)| blocks.raw_bytes().to_vec());
        assert!(ring.iter().any(|&b| b != 0));
        assert!(ring == full, "mrope {mrope}");
    }
}

/// A pass that could overwrite the open block it completes is refused.
#[test]
fn raw_key_ring_refuses_a_chunk_past_half_its_rows() {
    let ctx = MetalContext::new().expect("metal context");
    let keys = |rows| Tensor::zeros(&ctx, &[rows, INDEXER_D], DType::BF16).unwrap();
    assert_eq!(raw_key_mask(&keys(32), 16).unwrap(), 31);
    assert!(raw_key_mask(&keys(32), 17).is_err());
    assert!(raw_key_mask(&keys(48), 4).is_err());
}

fn cpu_scores(q: &[f32], blocks: &[f32], nh: usize, d: usize, nb: usize) -> Vec<f32> {
    (0..nb)
        .map(|b| {
            let mut s = 0.0f32;
            for h in 0..nh {
                let dot: f32 = (0..d).map(|i| q[h * d + i] * blocks[b * d + i]).sum();
                s += dot.max(0.0);
            }
            s / (d as f32).sqrt()
        })
        .collect()
}

#[test]
fn scores_and_selection_match_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(42);
    let (nh, d, ratio, k_max) = (4usize, INDEXER_D, 4usize, 5usize);
    // Positions 40..43 see 10 or 11 complete blocks: more than k_max.
    let (qb, base_pos) = (4usize, 40usize);
    let nb_max = visible_blocks(base_pos + qb - 1, ratio);
    let q = cpu_ref::round_bf16(&random(&mut rng, qb * nh * d, -1.0, 1.0));
    // Quantized block keys make exact score ties likely, which exercises the
    // deterministic tie break.
    let blocks: Vec<f32> =
        (0..nb_max * d).map(|_| (rng.gen_range(-2i32..3)) as f32 * 0.25).collect();
    let t_q = Tensor::from_f32_as_bf16(&ctx, &q, &[qb, nh, d]).expect("q");
    let t_blocks =
        Tensor::from_f32_as_bf16(&ctx, &blocks, &[nb_max, d]).expect("blocks");
    let scores = Tensor::zeros(&ctx, &[qb, nb_max], DType::F32).expect("scores");
    let sel = Tensor::zeros(&ctx, &[qb, k_max], DType::U32).expect("sel");
    let n_sel = Tensor::zeros(&ctx, &[qb], DType::U32).expect("n_sel");
    let pass = ctx.begin().expect("pass");
    qsa_scores(&ctx, &pass, &t_q, &t_blocks, &scores, nh, nb_max, base_pos, ratio)
        .expect("scores");
    qsa_select_blocks(
        &ctx, &pass, &scores, &sel, &n_sel, qb, nb_max, base_pos, ratio, k_max,
    )
    .expect("select");
    pass.commit_wait().expect("commit");

    let got_scores = scores.to_f32().expect("scores");
    let got_sel = sel.to_u32().expect("sel");
    let got_n = n_sel.to_u32().expect("n_sel");
    for qi in 0..qb {
        let nb = visible_blocks(base_pos + qi, ratio);
        let expected =
            cpu_scores(&q[qi * nh * d..(qi + 1) * nh * d], &blocks, nh, d, nb);
        let row = &got_scores[qi * nb_max..qi * nb_max + nb];
        cpu_ref::assert_close(row, &expected, 1e-3, 1e-3);
        assert!(
            got_scores[qi * nb_max + nb..(qi + 1) * nb_max]
                .iter()
                .all(|v| *v == f32::NEG_INFINITY)
        );

        // Reference selection on the kernel's own scores: sort by (score desc,
        // index asc), keep k_max, report ascending.
        let mut order: Vec<usize> = (0..nb).collect();
        order.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap().then(a.cmp(&b)));
        let mut expected_sel: Vec<u32> =
            order[..k_max.min(nb)].iter().map(|&b| b as u32).collect();
        expected_sel.sort_unstable();
        assert_eq!(got_n[qi] as usize, k_max.min(nb));
        assert_eq!(
            &got_sel[qi * k_max..qi * k_max + got_n[qi] as usize],
            &expected_sel[..]
        );
    }
}

#[test]
fn selection_keeps_everything_below_budget() {
    let ctx = MetalContext::new().expect("metal context");
    let (ratio, k_max, qb, base_pos) = (4usize, 8usize, 3usize, 5usize);
    let nb_max = visible_blocks(base_pos + qb - 1, ratio);
    let scores = Tensor::from_f32(&ctx, &vec![0.5f32; qb * nb_max], &[qb, nb_max])
        .expect("scores");
    let sel = Tensor::zeros(&ctx, &[qb, k_max], DType::U32).expect("sel");
    let n_sel = Tensor::zeros(&ctx, &[qb], DType::U32).expect("n_sel");
    let pass = ctx.begin().expect("pass");
    qsa_select_blocks(
        &ctx, &pass, &scores, &sel, &n_sel, qb, nb_max, base_pos, ratio, k_max,
    )
    .expect("select");
    pass.commit_wait().expect("commit");
    let got_sel = sel.to_u32().expect("sel");
    for (qi, n) in n_sel.to_u32().expect("n").into_iter().enumerate() {
        let nb = visible_blocks(base_pos + qi, ratio);
        assert_eq!(n as usize, nb);
        assert_eq!(
            &got_sel[qi * k_max..qi * k_max + nb],
            &(0..nb as u32).collect::<Vec<_>>()[..]
        );
    }
}

#[test]
fn sparse_attention_matches_dense_over_selected_tokens() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(43);
    let (kvh, group, d, ratio, k_max) = (2usize, 12usize, 256usize, 4usize, 3usize);
    let nq = kvh * group;
    let (qb, base_pos, max_seq) = (3usize, 20usize, 64usize);
    let scale = 1.0 / (d as f32).sqrt();
    let q = cpu_ref::round_bf16(&random(&mut rng, qb * nq * d, -1.0, 1.0));
    let k = cpu_ref::round_bf16(&random(&mut rng, kvh * max_seq * d, -1.0, 1.0));
    let v = cpu_ref::round_bf16(&random(&mut rng, kvh * max_seq * d, -1.0, 1.0));
    // Hand-picked ascending selections (k_max blocks each).
    let sel: Vec<u32> = vec![0, 2, 4, 1, 2, 3, 0, 3, 5];
    let n_sel: Vec<u32> = vec![3, 3, 3];

    let t_q = Tensor::from_f32_as_bf16(&ctx, &q, &[qb, nq, d]).expect("q");
    let t_k = Tensor::from_f32_as_bf16(&ctx, &k, &[kvh, max_seq, d]).expect("k");
    let t_v = Tensor::from_f32_as_bf16(&ctx, &v, &[kvh, max_seq, d]).expect("v");
    let t_sel =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[qb, k_max], DType::U32)
            .expect("sel");
    let t_n = Tensor::from_bytes(&ctx, bytemuck::cast_slice(&n_sel), &[qb], DType::U32)
        .expect("n");
    let out = Tensor::zeros(&ctx, &[qb, nq, d], DType::BF16).expect("out");
    let slots = split_scratch_slots(qb, k_max, ratio);
    let partials = Tensor::zeros(&ctx, &[slots * nq, d], DType::F32).expect("partials");
    let stats = Tensor::zeros(&ctx, &[slots * nq, 2], DType::F32).expect("stats");
    let pass = ctx.begin().expect("pass");
    qsa_attention(
        &ctx,
        &pass,
        &t_q,
        &t_k,
        &t_v,
        &t_sel,
        &t_n,
        &out,
        &SparseSplitScratch { partials: &partials, stats: &stats },
        qb,
        k_max,
        ratio,
        base_pos,
        scale,
    )
    .expect("sparse attention");
    pass.commit_wait().expect("commit");

    let mut expected = vec![0.0f32; qb * nq * d];
    for qi in 0..qb {
        let pos = base_pos + qi;
        let tail_start = visible_blocks(pos, ratio) * ratio;
        let mut tokens: Vec<usize> = Vec::new();
        for &b in &sel[qi * k_max..qi * k_max + n_sel[qi] as usize] {
            tokens.extend((0..ratio).map(|i| b as usize * ratio + i));
        }
        tokens.extend(tail_start..=pos);
        assert_eq!(tokens.len(), attended_tokens(pos, ratio, n_sel[qi] as usize));
        for hq in 0..nq {
            let kh = hq / group;
            let qrow = &q[(qi * nq + hq) * d..(qi * nq + hq + 1) * d];
            let logits: Vec<f32> = tokens
                .iter()
                .map(|&t| {
                    let krow = &k[(kh * max_seq + t) * d..(kh * max_seq + t + 1) * d];
                    qrow.iter().zip(krow).map(|(a, b)| a * b).sum::<f32>() * scale
                })
                .collect();
            let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = logits.iter().map(|l| (l - m).exp()).collect();
            let sum: f32 = weights.iter().sum();
            let o = &mut expected[(qi * nq + hq) * d..(qi * nq + hq + 1) * d];
            for (w, &t) in weights.iter().zip(&tokens) {
                let vrow = &v[(kh * max_seq + t) * d..(kh * max_seq + t + 1) * d];
                for i in 0..d {
                    o[i] += w / sum * vrow[i];
                }
            }
        }
    }
    cpu_ref::assert_close(&out.to_f32().expect("out"), &expected, 2e-2, 2e-2);
}

/// The production shape puts the incomplete tail block alone in the last
/// split (2048 selected tokens fill exactly eight splits); reproduce that with
/// a 64-block budget over 256 tokens and tails of 0..3 tokens.
#[test]
fn sparse_attention_tail_in_its_own_split_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(44);
    let (kvh, group, d, ratio, k_max) = (2usize, 12usize, 256usize, 4usize, 64usize);
    let nq = kvh * group;
    let (qb, base_pos, max_seq) = (4usize, 299usize, 320usize);
    let scale = 1.0 / (d as f32).sqrt();
    let q = cpu_ref::round_bf16(&random(&mut rng, qb * nq * d, -1.0, 1.0));
    let k = cpu_ref::round_bf16(&random(&mut rng, kvh * max_seq * d, -1.0, 1.0));
    let v = cpu_ref::round_bf16(&random(&mut rng, kvh * max_seq * d, -1.0, 1.0));
    // Every query selects 64 distinct blocks out of its visible 75 or 76.
    let mut sel: Vec<u32> = Vec::new();
    for qi in 0..qb {
        let nb = visible_blocks(base_pos + qi, ratio);
        let mut blocks: Vec<u32> = (0..nb as u32).collect();
        for i in (1..blocks.len()).rev() {
            let j = rng.gen_range(0..=i);
            blocks.swap(i, j);
        }
        let mut chosen = blocks[..k_max].to_vec();
        chosen.sort_unstable();
        sel.extend(chosen);
    }
    let n_sel = vec![k_max as u32; qb];

    let t_q = Tensor::from_f32_as_bf16(&ctx, &q, &[qb, nq, d]).expect("q");
    let t_k = Tensor::from_f32_as_bf16(&ctx, &k, &[kvh, max_seq, d]).expect("k");
    let t_v = Tensor::from_f32_as_bf16(&ctx, &v, &[kvh, max_seq, d]).expect("v");
    let t_sel =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[qb, k_max], DType::U32)
            .expect("sel");
    let t_n = Tensor::from_bytes(&ctx, bytemuck::cast_slice(&n_sel), &[qb], DType::U32)
        .expect("n");
    let out = Tensor::zeros(&ctx, &[qb, nq, d], DType::BF16).expect("out");
    let plan = SparseSplitPlan { split: QSA_SPLIT_BATCHED, head_groups: 1 };
    assert_eq!(plan.splits(k_max, ratio), 2, "the tail must fall into a second split");
    let slots = split_scratch_slots(qb, k_max, ratio);
    let partials = Tensor::zeros(&ctx, &[slots * nq, d], DType::F32).expect("partials");
    let stats = Tensor::zeros(&ctx, &[slots * nq, 2], DType::F32).expect("stats");
    let run = |plan: SparseSplitPlan| {
        let pass = ctx.begin().expect("pass");
        qsa_attention_with(
            &ctx,
            &pass,
            &t_q,
            &t_k,
            &t_v,
            &t_sel,
            &t_n,
            &out,
            &SparseSplitScratch { partials: &partials, stats: &stats },
            qb,
            k_max,
            ratio,
            base_pos,
            scale,
            plan,
        )
        .expect("sparse attention");
        pass.commit_wait().expect("commit");
    };
    run(plan);

    let mut expected = vec![0.0f32; qb * nq * d];
    for qi in 0..qb {
        let pos = base_pos + qi;
        let tail_start = visible_blocks(pos, ratio) * ratio;
        let mut tokens: Vec<usize> = Vec::new();
        for &b in &sel[qi * k_max..(qi + 1) * k_max] {
            tokens.extend((0..ratio).map(|i| b as usize * ratio + i));
        }
        tokens.extend(tail_start..=pos);
        assert_eq!(tokens.len(), k_max * ratio + (pos + 1 - tail_start));
        for hq in 0..nq {
            let kh = hq / group;
            let qrow = &q[(qi * nq + hq) * d..(qi * nq + hq + 1) * d];
            let logits: Vec<f32> = tokens
                .iter()
                .map(|&t| {
                    let krow = &k[(kh * max_seq + t) * d..(kh * max_seq + t + 1) * d];
                    qrow.iter().zip(krow).map(|(a, b)| a * b).sum::<f32>() * scale
                })
                .collect();
            let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = logits.iter().map(|l| (l - m).exp()).collect();
            let sum: f32 = weights.iter().sum();
            let o = &mut expected[(qi * nq + hq) * d..(qi * nq + hq + 1) * d];
            for (w, &t) in weights.iter().zip(&tokens) {
                let vrow = &v[(kh * max_seq + t) * d..(kh * max_seq + t + 1) * d];
                for i in 0..d {
                    o[i] += w / sum * vrow[i];
                }
            }
        }
    }
    cpu_ref::assert_close(&out.to_f32().expect("out"), &expected, 2e-2, 2e-2);

    // The small-batch plans (finer splits, the head split) and the
    // finest split allowed give the same result, and the scratch a scratch
    // for `qb` queries allocates holds every one of them.
    for plan in [
        SparseSplitPlan { split: QSA_SPLIT_SMALL, head_groups: 1 },
        SparseSplitPlan {
            split: QSA_SPLIT_SMALL,
            head_groups: group.div_ceil(QSA_HEADS_PER_PASS),
        },
        SparseSplitPlan {
            split: QSA_SPLIT_MIN,
            head_groups: group.div_ceil(QSA_HEADS_PER_PASS),
        },
        SparseSplitPlan::for_rows(qb, group),
    ] {
        out.zero_fill();
        run(plan);
        let got = out.to_f32().expect("out");
        assert!(got.iter().all(|x| x.is_finite()), "{plan:?}: non-finite output");
        cpu_ref::assert_close(&got, &expected, 2e-2, 2e-2);
    }
}

// --- Per-query sparse attention -------------------------------------------------

/// The definition: a complete block's rows if selected, the tail causally.
fn attends_direct(sel_row: &[u32], pos: usize, ratio: usize, token: usize) -> bool {
    let b = token / ratio;
    if b < visible_blocks(pos, ratio) {
        sel_row.contains(&(b as u32))
    } else {
        token <= pos
    }
}

/// Random ascending selections with the overlap of neighbouring queries
/// controlled: `hot` blocks every query prefers, the rest drawn at random.
fn random_selections(
    rng: &mut StdRng,
    qb: usize,
    k_max: usize,
    base_pos: usize,
    ratio: usize,
    hot: &[u32],
) -> (Vec<u32>, Vec<u32>) {
    let mut sel = vec![0u32; qb * k_max];
    let mut n_sel = vec![0u32; qb];
    for qi in 0..qb {
        let nb = visible_blocks(base_pos + qi, ratio);
        let n = k_max.min(nb);
        let mut chosen: Vec<u32> = Vec::new();
        for &h in hot {
            if (h as usize) < nb && chosen.len() < n && rng.gen_bool(0.8) {
                chosen.push(h);
            }
        }
        while chosen.len() < n {
            let b = rng.gen_range(0..nb) as u32;
            if !chosen.contains(&b) {
                chosen.push(b);
            }
        }
        chosen.sort_unstable();
        sel[qi * k_max..qi * k_max + n].copy_from_slice(&chosen);
        n_sel[qi] = n as u32;
    }
    (sel, n_sel)
}

/// The selection against a CPU sort on decode-sized rows: every
/// blocks-per-thread variant of the kernel (8K, 16K and 32K contexts), a
/// two-chunk row past 32K tokens, three queries with different visible
/// counts, and coarse scores so the k-th key ties across many blocks.
#[test]
fn selection_matches_cpu_on_long_contexts() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(11);
    let (ratio, k_max, qb) = (4usize, 512usize, 3usize);
    for base_pos in [2100usize, 8192, 16384, 32768, 40000] {
        let nb_max = visible_blocks(base_pos + qb - 1, ratio);
        let scores: Vec<f32> =
            (0..qb * nb_max).map(|_| rng.gen_range(0i32..64) as f32 * 0.125).collect();
        let t_scores = Tensor::from_f32(&ctx, &scores, &[qb, nb_max]).expect("scores");
        let sel = Tensor::zeros(&ctx, &[qb, k_max], DType::U32).expect("sel");
        let n_sel = Tensor::zeros(&ctx, &[qb], DType::U32).expect("n_sel");
        let pass = ctx.begin().expect("pass");
        qsa_select_blocks(
            &ctx, &pass, &t_scores, &sel, &n_sel, qb, nb_max, base_pos, ratio, k_max,
        )
        .expect("select");
        pass.commit_wait().expect("commit");
        let got_sel = sel.to_u32().expect("sel");
        let got_n = n_sel.to_u32().expect("n_sel");
        for qi in 0..qb {
            let nb = visible_blocks(base_pos + qi, ratio);
            let row = &scores[qi * nb_max..qi * nb_max + nb];
            let mut order: Vec<usize> = (0..nb).collect();
            order
                .sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap().then(a.cmp(&b)));
            let mut expected: Vec<u32> =
                order[..k_max].iter().map(|&b| b as u32).collect();
            expected.sort_unstable();
            assert_eq!(got_n[qi] as usize, k_max, "base_pos {base_pos} query {qi}");
            assert_eq!(
                &got_sel[qi * k_max..(qi + 1) * k_max],
                &expected[..],
                "base_pos {base_pos} query {qi}"
            );
        }
    }
}

/// Latency of the per-query block selection on the decode path (one
/// serial dispatch after another, as between the layers of a step) at the
/// decode and verify row counts on 8K and 32K contexts, and on a prefill
/// chunk. Scores are non-negative like the indexer's ReLU'd dot products,
/// so the keys crowd the top radix digits.
/// `cargo test --release -- --ignored --nocapture select_blocks_timing`.
#[test]
#[ignore = "timing only"]
fn select_blocks_timing() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(7);
    let (ratio, k_max) = (4usize, 512usize);
    for (qb, base_pos, what) in [
        (1usize, 8192usize, "warm-up"),
        (1, 64, "dispatch floor (16 blocks, no select)"),
        (1, 8192, "decode 8K"),
        (3, 8192, "verify 8K"),
        (1, 32768, "decode 32K"),
        (3, 32768, "verify 32K"),
        (64, 8192, "chunk 8K"),
    ] {
        let nb_max = visible_blocks(base_pos + qb - 1, ratio);
        let scores: Vec<f32> =
            (0..qb * nb_max).map(|_| rng.gen_range(0.0f32..8.0)).collect();
        let t_scores = Tensor::from_f32(&ctx, &scores, &[qb, nb_max]).expect("scores");
        let sel = Tensor::zeros(&ctx, &[qb, k_max], DType::U32).expect("sel");
        let n_sel = Tensor::zeros(&ctx, &[qb], DType::U32).expect("n_sel");
        let iters = 64;
        let mut best = f64::MAX;
        for _ in 0..3 {
            let pass = ctx.begin().expect("pass");
            for _ in 0..iters {
                qsa_select_blocks(
                    &ctx, &pass, &t_scores, &sel, &n_sel, qb, nb_max, base_pos, ratio,
                    k_max,
                )
                .expect("select");
            }
            let start = std::time::Instant::now();
            pass.commit_wait().expect("commit");
            best = best.min(start.elapsed().as_secs_f64() * 1e6 / iters as f64);
        }
        eprintln!("{what} [qb {qb}, {nb_max} blocks]: {best:.1} us per dispatch");
    }
}

/// Decode-shape inputs for the sparse split kernels: `layers` K/V caches of
/// `max_seq` positions, one query at `pos` with 512 random ascending blocks
/// selected (the production budget).
struct SparseDecodeSetup {
    q: Tensor,
    caches: Vec<(Tensor, Tensor)>,
    sel: Tensor,
    n_sel: Tensor,
    out: Tensor,
    partials: Tensor,
    stats: Tensor,
}

fn sparse_decode_setup(
    ctx: &MetalContext,
    rng: &mut StdRng,
    layers: usize,
    pos: usize,
) -> SparseDecodeSetup {
    let (kvh, group, d, ratio, k_max) = (2usize, 12usize, 256usize, 4usize, 512usize);
    let nq = kvh * group;
    let max_seq = pos + 1;
    let q = Tensor::from_f32_as_bf16(ctx, &random(rng, nq * d, -1.0, 1.0), &[1, nq, d])
        .expect("q");
    let caches = (0..layers)
        .map(|_| {
            let k = Tensor::from_f32_as_bf16(
                ctx,
                &random(rng, kvh * max_seq * d, -1.0, 1.0),
                &[kvh, max_seq, d],
            )
            .expect("k");
            let v = Tensor::from_f32_as_bf16(
                ctx,
                &random(rng, kvh * max_seq * d, -1.0, 1.0),
                &[kvh, max_seq, d],
            )
            .expect("v");
            (k, v)
        })
        .collect();
    let nb = visible_blocks(pos, ratio);
    let mut pool: Vec<u32> = (0..nb as u32).collect();
    for i in 0..k_max {
        let pick = rng.gen_range(i..nb);
        pool.swap(i, pick);
    }
    let mut sel_v = pool[..k_max].to_vec();
    sel_v.sort_unstable();
    let sel =
        Tensor::from_bytes(ctx, bytemuck::cast_slice(&sel_v), &[1, k_max], DType::U32)
            .expect("sel");
    let n_sel = Tensor::from_bytes(
        ctx,
        bytemuck::cast_slice(&[k_max as u32]),
        &[1],
        DType::U32,
    )
    .expect("n_sel");
    let out = Tensor::zeros(ctx, &[1, nq, d], DType::BF16).expect("out");
    let slots = split_scratch_slots(1, k_max, ratio);
    let partials = Tensor::zeros(ctx, &[slots * nq, d], DType::F32).expect("partials");
    let stats = Tensor::zeros(ctx, &[slots * nq, 2], DType::F32).expect("stats");
    SparseDecodeSetup { q, caches, sel, n_sel, out, partials, stats }
}

fn sparse_decode_dispatch(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    s: &SparseDecodeSetup,
    layer: usize,
    pos: usize,
    names: (&'static str, &'static str),
) {
    let (k, v) = &s.caches[layer];
    let plan = SparseSplitPlan::for_rows(1, 12);
    qsa_attention_named(
        ctx,
        pass,
        &s.q,
        k,
        v,
        &s.sel,
        &s.n_sel,
        &s.out,
        &SparseSplitScratch { partials: &s.partials, stats: &s.stats },
        1,
        512,
        4,
        pos,
        1.0 / 16.0,
        plan,
        Some(names),
    )
    .expect("sparse attention");
}

/// The sparse decode attention as decode runs it: per layer the split
/// kernel, a barrier, the combine, a barrier, over 12 layers with their own
/// 8K K/V caches, one query with 512 blocks selected. Prints microseconds
/// per level for every `split:combine` pair in `LILY_QSA_DECODE_KERNELS`
/// (default the shipped pair). Run with `--ignored --nocapture`.
#[test]
#[ignore = "timing only"]
fn sparse_decode_chain_timing() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(62);
    let layers = 12;
    let pos: usize = std::env::var("LILY_QSA_DECODE_POS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8191);
    let s = sparse_decode_setup(&ctx, &mut rng, layers, pos);
    let pairs: Vec<(&'static str, &'static str)> =
        std::env::var("LILY_QSA_DECODE_KERNELS")
            .map(|v| {
                v.split(',')
                    .map(|pair| {
                        let (a, b) = pair.split_once(':').expect("split:combine");
                        (
                            &*Box::leak(a.to_string().into_boxed_str()),
                            &*Box::leak(b.to_string().into_boxed_str()),
                        )
                    })
                    .collect()
            })
            .unwrap_or_else(|_| vec![("qsa_attn_split_bf16", "sdpa_decode_combine")]);
    let mut best = vec![f64::INFINITY; pairs.len()];
    // The GPU clock ramps over the first few hundred milliseconds of work:
    // untimed rounds until `LILY_CHAIN_WARMUP_MS` (300) have passed, then
    // six timed rounds, the first discarded.
    let warm = chain_warmup();
    let mut round = 0usize;
    loop {
        let timed = warm.elapsed() >= chain_warmup_ms();
        for k in 0..pairs.len() {
            let which = (round + k) % pairs.len();
            let pass = ctx.begin_concurrent().expect("pass");
            for layer in 0..layers {
                sparse_decode_dispatch(&ctx, &pass, &s, layer, pos, pairs[which]);
                pass.level_barrier(&[&s.out]).expect("barrier");
            }
            let done = pass.commit().expect("commit").wait_retain().expect("wait");
            let t = done.timing().expect("timing");
            if timed && round > 0 {
                best[which] = best[which]
                    .min((t.gpu_end_secs - t.gpu_start_secs) / layers as f64);
            }
        }
        if timed {
            round += 1;
            if round == 6 {
                break;
            }
        }
    }
    for ((a, b), secs) in pairs.iter().zip(&best) {
        eprintln!(
            "{a} + {b}: {:.2} us per layer (split + combine, two levels)",
            secs * 1e6
        );
    }
}

/// Start of a chain harness's warm-up window (see [`chain_warmup_ms`]).
pub(crate) fn chain_warmup() -> std::time::Instant {
    std::time::Instant::now()
}

/// How long a chain harness runs untimed before measuring: the GPU clock
/// ramps over the first few hundred milliseconds of work, and a harness
/// that measures cold reads up to twice the warm figure.
pub(crate) fn chain_warmup_ms() -> std::time::Duration {
    let ms = std::env::var("LILY_CHAIN_WARMUP_MS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(300u64);
    std::time::Duration::from_millis(ms)
}

/// The attention of each query over its own selection plus tail, on the CPU
/// (the definition every sparse route must reproduce).
#[allow(clippy::too_many_arguments)]
fn cpu_sparse_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    sel: &[u32],
    n_sel: &[u32],
    (qb, nq, kvh, d): (usize, usize, usize, usize),
    (max_seq, k_max, ratio, base_pos): (usize, usize, usize, usize),
    scale: f32,
) -> Vec<f32> {
    let group = nq / kvh;
    let mut expected = vec![0.0f32; qb * nq * d];
    for qi in 0..qb {
        let pos = base_pos + qi;
        let row = &sel[qi * k_max..qi * k_max + n_sel[qi] as usize];
        let tokens: Vec<usize> =
            (0..=pos).filter(|&t| attends_direct(row, pos, ratio, t)).collect();
        for hq in 0..nq {
            let kh = hq / group;
            let qrow = &q[(qi * nq + hq) * d..(qi * nq + hq + 1) * d];
            let logits: Vec<f32> = tokens
                .iter()
                .map(|&t| {
                    let krow = &k[(kh * max_seq + t) * d..(kh * max_seq + t + 1) * d];
                    qrow.iter().zip(krow).map(|(a, b)| a * b).sum::<f32>() * scale
                })
                .collect();
            let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = logits.iter().map(|l| (l - m).exp()).collect();
            let sum: f32 = weights.iter().sum();
            let o = &mut expected[(qi * nq + hq) * d..(qi * nq + hq + 1) * d];
            for (w, &t) in weights.iter().zip(&tokens) {
                let vrow = &v[(kh * max_seq + t) * d..(kh * max_seq + t + 1) * d];
                for i in 0..d {
                    o[i] += w / sum * vrow[i];
                }
            }
        }
    }
    expected
}

/// The per-query tensor-op route against the definition, for both step
/// widths: a small budget where most queries attend a handful of blocks
/// (totals far from a step multiple, a tail of one to four rows), and the
/// production budget of 512 blocks at a 4K context with the attended count
/// just past a step boundary for some queries.
#[test]
fn query_attention_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(53);
    let (kvh, d, ratio) = (2usize, 256usize, 4usize);
    let scale = 1.0 / (d as f32).sqrt();
    // Cover both group = 12 (q_tile = 1) and group = 8 (q_tile = 2 union merge)
    // across small and 512-block (multi-refill) selections.
    for (group, qb, base_pos, k_max) in
        [(12usize, 37usize, 61usize, 6usize), (12, 9, 4093, 512), (8, 17, 4093, 512)]
    {
        let nq = kvh * group;
        let max_seq = base_pos + qb + 3;
        let q = cpu_ref::round_bf16(&random(&mut rng, qb * nq * d, -1.0, 1.0));
        let k = cpu_ref::round_bf16(&random(&mut rng, kvh * max_seq * d, -1.0, 1.0));
        let v = cpu_ref::round_bf16(&random(&mut rng, kvh * max_seq * d, -1.0, 1.0));
        let hot: Vec<u32> = vec![2, 5, 11];
        let (sel, n_sel) =
            random_selections(&mut rng, qb, k_max, base_pos, ratio, &hot);
        let expected = cpu_sparse_attention(
            &q,
            &k,
            &v,
            &sel,
            &n_sel,
            (qb, nq, kvh, d),
            (max_seq, k_max, ratio, base_pos),
            scale,
        );
        let t_q = Tensor::from_f32_as_bf16(&ctx, &q, &[qb, nq, d]).expect("q");
        let t_k = Tensor::from_f32_as_bf16(&ctx, &k, &[kvh, max_seq, d]).expect("k");
        let t_v = Tensor::from_f32_as_bf16(&ctx, &v, &[kvh, max_seq, d]).expect("v");
        let t_sel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel),
            &[qb, k_max],
            DType::U32,
        )
        .expect("sel");
        let t_n =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&n_sel), &[qb], DType::U32)
                .expect("n");
        let out = Tensor::zeros(&ctx, &[qb, nq, d], DType::BF16).expect("out");
        let pass = ctx.begin().expect("pass");
        qsa_attention_query(
            &ctx, &pass, &t_q, &t_k, &t_v, &t_sel, &t_n, &out, qb, k_max, ratio,
            base_pos, scale,
        )
        .expect("query attention");
        pass.commit_wait().expect("commit");
        let got = out.to_f32().expect("out");
        assert!(got.iter().all(|x| x.is_finite()), "non-finite output");
        cpu_ref::assert_close(&got, &expected, 2e-2, 2e-2);
    }

    // Empty selection at an exact block boundary (n_sel == 0, no tail block)
    // must yield finite zeros rather than 0 * (1/0) = NaN.
    {
        let (group, qb, base_pos, k_max) = (8usize, 2usize, 3usize, 4usize);
        let nq = kvh * group;
        let max_seq = base_pos + qb + 4;
        let q = cpu_ref::round_bf16(&random(&mut rng, qb * nq * d, -1.0, 1.0));
        let k = cpu_ref::round_bf16(&random(&mut rng, kvh * max_seq * d, -1.0, 1.0));
        let v = cpu_ref::round_bf16(&random(&mut rng, kvh * max_seq * d, -1.0, 1.0));
        let sel = vec![0u32; qb * k_max];
        let n_sel = vec![0u32; qb];
        let t_q = Tensor::from_f32_as_bf16(&ctx, &q, &[qb, nq, d]).expect("q");
        let t_k = Tensor::from_f32_as_bf16(&ctx, &k, &[kvh, max_seq, d]).expect("k");
        let t_v = Tensor::from_f32_as_bf16(&ctx, &v, &[kvh, max_seq, d]).expect("v");
        let t_sel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel),
            &[qb, k_max],
            DType::U32,
        )
        .expect("sel");
        let t_n =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&n_sel), &[qb], DType::U32)
                .expect("n");
        let out = Tensor::zeros(&ctx, &[qb, nq, d], DType::BF16).expect("out");
        let pass = ctx.begin().expect("pass");
        qsa_attention_query(
            &ctx, &pass, &t_q, &t_k, &t_v, &t_sel, &t_n, &out, qb, k_max, ratio,
            base_pos, scale,
        )
        .expect("empty query attention");
        pass.commit_wait().expect("commit");
        let got = out.to_f32().expect("out");
        assert!(
            got.iter().all(|x| x.is_finite()),
            "empty selection produced non-finite"
        );
        assert!(
            got[..nq * d].iter().all(|&x| x == 0.0),
            "query 0 at exact block boundary with n_sel == 0 must be zero"
        );
    }
}

/// Per-dispatch GPU time of the per-query sparse attention against the
/// split kernel (split pass plus combine) on a prefill
/// sub-batch (256 queries, 24 heads over 2 KV heads, 512-block budget) at
/// 8K, 32K and 64K, on the profile transport: minimum and median over the
/// dispatches of each kernel. The tiled route it replaced measured, gather
/// and attention, 0.55 and 1.95 ms at 8K, 1.19 and 3.30 at 32K, 1.51 and
/// 3.67 at 64K here, against 0.67, 0.69 and 0.71 for this kernel.
/// `LILY_QSA_QUERY_QB` sets the sub-batch, `LILY_QSA_QUERY_CONTEXTS` the
/// contexts (comma separated).
/// `cargo test --release -- --ignored --nocapture query_attention_timing`.
#[test]
#[ignore = "timing only"]
fn query_attention_timing() {
    let ctx = MetalContext::new_with_profile(true).expect("metal context");
    let mut rng = StdRng::seed_from_u64(59);
    let (kvh, group, d, ratio, k_max) = (2usize, 12usize, 256usize, 4usize, 512usize);
    let nq = kvh * group;
    let qb: usize = std::env::var("LILY_QSA_QUERY_QB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);
    let scale = 1.0 / (d as f32).sqrt();
    let contexts: Vec<usize> = std::env::var("LILY_QSA_QUERY_CONTEXTS")
        .map(|v| v.split(',').map(|x| x.parse().expect("context")).collect())
        .unwrap_or_else(|_| vec![8192, 32768, 65536]);
    for base_pos in contexts {
        let max_seq = base_pos + qb;
        let q = random(&mut rng, qb * nq * d, -1.0, 1.0);
        let k = random(&mut rng, kvh * max_seq * d, -1.0, 1.0);
        let v = random(&mut rng, kvh * max_seq * d, -1.0, 1.0);
        let nb = visible_blocks(base_pos, ratio);
        // Neighbouring queries share about half their blocks (a hot set
        // drawn with probability 0.8, the rest at random).
        let hot: Vec<u32> = (0..320).map(|_| rng.gen_range(0..nb as u32)).collect();
        let (sel, n_sel) =
            random_selections(&mut rng, qb, k_max, base_pos, ratio, &hot);
        let t_q = Tensor::from_f32_as_bf16(&ctx, &q, &[qb, nq, d]).expect("q");
        let t_k = Tensor::from_f32_as_bf16(&ctx, &k, &[kvh, max_seq, d]).expect("k");
        let t_v = Tensor::from_f32_as_bf16(&ctx, &v, &[kvh, max_seq, d]).expect("v");
        let t_sel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel),
            &[qb, k_max],
            DType::U32,
        )
        .expect("sel");
        let t_n =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&n_sel), &[qb], DType::U32)
                .expect("n");
        let slots = split_scratch_slots(qb, k_max, ratio);
        let partials =
            Tensor::zeros(&ctx, &[slots * nq, d], DType::F32).expect("partials");
        let stats = Tensor::zeros(&ctx, &[slots * nq, 2], DType::F32).expect("stats");
        let out = Tensor::zeros(&ctx, &[qb, nq, d], DType::BF16).expect("out");
        crate::metal::profile::take();
        for _ in 0..8 {
            let pass = ctx.begin().expect("pass");
            qsa_attention(
                &ctx,
                &pass,
                &t_q,
                &t_k,
                &t_v,
                &t_sel,
                &t_n,
                &out,
                &SparseSplitScratch { partials: &partials, stats: &stats },
                qb,
                k_max,
                ratio,
                base_pos,
                scale,
            )
            .expect("split");
            pass.commit_wait().expect("commit");
            let pass = ctx.begin().expect("pass");
            qsa_attention_query(
                &ctx, &pass, &t_q, &t_k, &t_v, &t_sel, &t_n, &out, qb, k_max, ratio,
                base_pos, scale,
            )
            .expect("query");
            pass.commit_wait().expect("commit");
        }
        let passes = crate::metal::profile::take();
        for name in ["qsa_attn_split_bf16", "sdpa_decode_combine", "qsa_attn_gqa_nax"] {
            let mut ms: Vec<f64> = passes
                .iter()
                .map(|p| {
                    p.kernels
                        .iter()
                        .filter(|s| s.name == name)
                        .map(|s| s.gpu_secs * 1e3)
                        .sum::<f64>()
                })
                .filter(|&t| t > 0.0)
                .collect();
            ms.sort_by(|a, b| a.total_cmp(b));
            let n = ms.len();
            eprintln!(
                "base {base_pos} {name}: min {:.3} ms, median {:.3} ms over {n} passes",
                ms[0],
                ms[n / 2]
            );
        }
    }
}

/// The scores route boundary: 15 rows take the scalar kernel, 16 and more
/// the tensor-op one; both agree with the CPU on every visible block and
/// write -inf past it, on ragged query and block counts (a last group of
/// fewer than four queries, a last block group of fewer than 32).
#[test]
fn scores_on_both_routes_match_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(61);
    let (nh, d, ratio) = (4usize, INDEXER_D, 4usize);
    for (qb, base_pos) in [(15usize, 700usize), (16, 700), (37, 1229), (256, 4093)] {
        let nb_max = visible_blocks(base_pos + qb - 1, ratio);
        let q = cpu_ref::round_bf16(&random(&mut rng, qb * nh * d, -1.0, 1.0));
        let blocks = cpu_ref::round_bf16(&random(&mut rng, nb_max * d, -1.0, 1.0));
        let t_q = Tensor::from_f32_as_bf16(&ctx, &q, &[qb, nh, d]).expect("q");
        let t_blocks =
            Tensor::from_f32_as_bf16(&ctx, &blocks, &[nb_max, d]).expect("blocks");
        let scores = Tensor::zeros(&ctx, &[qb, nb_max], DType::F32).expect("scores");
        let pass = ctx.begin().expect("pass");
        qsa_scores(&ctx, &pass, &t_q, &t_blocks, &scores, nh, nb_max, base_pos, ratio)
            .expect("scores");
        pass.commit_wait().expect("commit");
        let got = scores.to_f32().expect("scores");
        for qi in 0..qb {
            let nb = visible_blocks(base_pos + qi, ratio);
            let expected =
                cpu_scores(&q[qi * nh * d..(qi + 1) * nh * d], &blocks, nh, d, nb);
            cpu_ref::assert_close(
                &got[qi * nb_max..qi * nb_max + nb],
                &expected,
                1e-4,
                1e-4,
            );
            assert!(
                got[qi * nb_max + nb..(qi + 1) * nb_max]
                    .iter()
                    .all(|v| *v == f32::NEG_INFINITY),
                "qb {qb} query {qi}: blocks past the visible ones must be -inf"
            );
        }
    }
}

// --- the q8 K/V cache -----------------------------------------------------------

/// Both sparse kernels over a q8 cache against their bf16 twins over the
/// same cache dequantized (`kv_dequant_q8`, the values rounded to bf16):
/// the per-query tensor-op kernel rounds its dequantized operands to bf16
/// exactly as the staging does, so it must match bit for bit; the split
/// kernel dots the unrounded products, so it matches within that rounding.
#[test]
fn q8_sparse_attention_matches_bf16_over_the_dequantized_cache() {
    use crate::kernels::attention::tests::{kv_like_rows, q8_cache_of};
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(84);
    // Cover both GQA group = 12 (q_tile = 1) and group = 8 (q_tile = 2 union merge).
    let (kvh, d, ratio) = (2usize, 256usize, 4usize);
    let scale = 1.0 / (d as f32).sqrt();
    for (group, qb, base_pos, k_max) in [
        (12usize, 37usize, 61usize, 6usize),
        (12, 20, 4093, 512),
        (12, 1, 5000, 512),
        (8, 17, 4093, 512),
    ] {
        let nq = kvh * group;
        let max_seq = base_pos + qb + 3;
        let q = cpu_ref::round_bf16(&random(&mut rng, qb * nq * d, -1.0, 1.0));
        let k = kv_like_rows(&mut rng, kvh * max_seq, d);
        let v = kv_like_rows(&mut rng, kvh * max_seq, d);
        let (kq, ks) = q8_cache_of(&ctx, &k, (kvh, max_seq, d), max_seq);
        let (vq, vs) = q8_cache_of(&ctx, &v, (kvh, max_seq, d), max_seq);
        let hot: Vec<u32> = vec![2, 5, 11];
        let (sel, n_sel) =
            random_selections(&mut rng, qb, k_max, base_pos, ratio, &hot);
        let t_q = Tensor::from_f32_as_bf16(&ctx, &q, &[qb, nq, d]).expect("q");
        let t_sel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel),
            &[qb, k_max],
            DType::U32,
        )
        .expect("sel");
        let t_n =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&n_sel), &[qb], DType::U32)
                .expect("n");
        let out = |_: ()| Tensor::zeros(&ctx, &[qb, nq, d], DType::BF16).expect("out");
        let (query_q8, query_bf, split_q8, split_bf) =
            (out(()), out(()), out(()), out(()));
        let slots = split_scratch_slots(qb, k_max, ratio);
        let partials =
            Tensor::zeros(&ctx, &[slots * nq, d], DType::F32).expect("partials");
        let stats = Tensor::zeros(&ctx, &[slots * nq, 2], DType::F32).expect("stats");
        let scratch = SparseSplitScratch { partials: &partials, stats: &stats };
        let pass = ctx.begin().expect("pass");
        qsa_attention_query(
            &ctx, &pass, &t_q, &kq, &vq, &t_sel, &t_n, &query_q8, qb, k_max, ratio,
            base_pos, scale,
        )
        .expect("q8 query attention");
        qsa_attention_query(
            &ctx, &pass, &t_q, &ks, &vs, &t_sel, &t_n, &query_bf, qb, k_max, ratio,
            base_pos, scale,
        )
        .expect("bf16 query attention");
        qsa_attention(
            &ctx, &pass, &t_q, &kq, &vq, &t_sel, &t_n, &split_q8, &scratch, qb, k_max,
            ratio, base_pos, scale,
        )
        .expect("q8 split attention");
        pass.level_barrier(&[]).expect("barrier");
        qsa_attention(
            &ctx, &pass, &t_q, &ks, &vs, &t_sel, &t_n, &split_bf, &scratch, qb, k_max,
            ratio, base_pos, scale,
        )
        .expect("bf16 split attention");
        pass.commit_wait().expect("commit");
        let at = format!("{qb} queries at {base_pos}, {k_max} blocks");
        let query_q8 = query_q8.to_f32().expect("q8");
        assert!(query_q8.iter().all(|x| x.is_finite()), "{at}: non-finite output");
        assert_eq!(query_q8, query_bf.to_f32().expect("bf16"), "{at}: query route");
        cpu_ref::assert_close(
            &split_q8.to_f32().expect("q8"),
            &split_bf.to_f32().expect("bf16"),
            2e-2,
            2e-2,
        );
        // And the q8 output is close to the unquantized attention overall
        // (relative RMS error): per element the outlier channels (x24) are
        // off by more than a step, since their group's coarse K steps also
        // move the softmax weights their large values are averaged with.
        // The data is harsh on purpose: 7 of a row's 8 groups hold an
        // outlier, so their step is 24 times coarser (about 2 % here); the
        // model's own error is measured on its activations, not here.
        let expected = cpu_sparse_attention(
            &q,
            &k,
            &v,
            &sel,
            &n_sel,
            (qb, nq, kvh, d),
            (max_seq, k_max, ratio, base_pos),
            scale,
        );
        let rms = |x: &mut dyn Iterator<Item = f32>| {
            let (sum, n) =
                x.fold((0.0f64, 0usize), |(s, n), v| (s + f64::from(v * v), n + 1));
            (sum / n as f64).sqrt()
        };
        let err = rms(&mut query_q8.iter().zip(&expected).map(|(a, b)| a - b));
        let rel = err / rms(&mut expected.iter().copied());
        println!("{at}: q8 vs unquantized relative RMS error {rel:.4}");
        assert!(rel < 0.04, "{at}: relative RMS error {rel}");
    }
}

#[test]
fn qsa_and_sdpa_bf16_gated_combine_are_bit_identical() {
    use crate::kernels::attention::tests::q8_cache_of;
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(9001);
    let (kvh, group, d, ratio, k_max) = (2usize, 8usize, 256usize, 4usize, 16usize);
    let nq = kvh * group;
    let max_seq = 200usize;
    let len = 140usize;
    let scale = 1.0 / (d as f32).sqrt();

    let k_f = cpu_ref::round_bf16(&random(&mut rng, kvh * max_seq * d, -1.0, 1.0));
    let v_f = cpu_ref::round_bf16(&random(&mut rng, kvh * max_seq * d, -1.0, 1.0));
    let k_bf = Tensor::from_f32_as_bf16(&ctx, &k_f, &[kvh, max_seq, d]).unwrap();
    let v_bf = Tensor::from_f32_as_bf16(&ctx, &v_f, &[kvh, max_seq, d]).unwrap();

    // Also build Q8 KV caches so both formats are verified.
    let (k_q8_cache, _) = q8_cache_of(&ctx, &k_f, (kvh, max_seq, d), len);
    let (v_q8_cache, _) = q8_cache_of(&ctx, &v_f, (kvh, max_seq, d), len);
    let k_q8 = &k_q8_cache;
    let v_q8 = &v_q8_cache;

    // 1. Dense SDPA split64 BF16-gated vs unfused (BF16 and Q8 KV caches).
    let q1 =
        Tensor::from_f32_as_bf16(&ctx, &random(&mut rng, nq * d, -1.0, 1.0), &[nq, d])
            .unwrap();
    let g1 =
        Tensor::from_f32_as_bf16(&ctx, &random(&mut rng, nq * d, -2.0, 2.0), &[nq, d])
            .unwrap();
    let splits = len.div_ceil(crate::kernels::attention::SDPA_SPLIT64);
    let partials = Tensor::zeros(&ctx, &[nq * splits, d], DType::F32).unwrap();
    let stats = Tensor::zeros(&ctx, &[nq * splits, 2], DType::F32).unwrap();
    for use_q8 in [false, true] {
        let out_ref_o = Tensor::zeros(&ctx, &[nq, d], DType::BF16).unwrap();
        let out_ref = Tensor::zeros(&ctx, &[nq, d], DType::BF16).unwrap();
        let out_fused = Tensor::zeros(&ctx, &[nq, d], DType::BF16).unwrap();
        let out_scratch = Tensor::zeros(&ctx, &[nq, d], DType::BF16).unwrap();
        let pass = ctx.begin().unwrap();
        // Linux's Q8 gate uses one 256-key reduction at this length.
        // Compare the same attention reduction without the gate. Three
        // independent 64-key softmaxes can round differently before gating.
        #[cfg(target_os = "linux")]
        let single = ctx.max_workgroup_invocations() >= 256;
        #[cfg(not(target_os = "linux"))]
        let single = false;
        if use_q8 && single {
            crate::kernels::attention::sdpa_decode(
                &ctx,
                &pass,
                &q1,
                k_q8,
                v_q8,
                &out_ref_o,
                len,
                scale,
                Some((&partials, &stats)),
            )
            .unwrap();
        } else if use_q8 {
            crate::kernels::attention::sdpa_decode_split64(
                &ctx,
                &pass,
                &q1,
                k_q8,
                v_q8,
                &out_ref_o,
                len,
                scale,
                (&partials, &stats),
            )
            .unwrap();
        } else {
            crate::kernels::attention::sdpa_decode_split64(
                &ctx,
                &pass,
                &q1,
                &k_bf,
                &v_bf,
                &out_ref_o,
                len,
                scale,
                (&partials, &stats),
            )
            .unwrap();
        }
        pass.level_barrier(&[&out_ref_o]).unwrap();
        crate::kernels::elementwise::sigmoid_mul_bf16(
            &ctx, &pass, &g1, &out_ref_o, &out_ref,
        )
        .unwrap();
        pass.level_barrier(&[&out_ref]).unwrap();
        if use_q8 {
            crate::kernels::attention::sdpa_decode_split64_bf16_gated(
                &ctx,
                &pass,
                &q1,
                k_q8,
                v_q8,
                &g1,
                &out_fused,
                &out_scratch,
                len,
                scale,
                (&partials, &stats),
            )
            .unwrap();
        } else {
            crate::kernels::attention::sdpa_decode_split64_bf16_gated(
                &ctx,
                &pass,
                &q1,
                &k_bf,
                &v_bf,
                &g1,
                &out_fused,
                &out_scratch,
                len,
                scale,
                (&partials, &stats),
            )
            .unwrap();
        }
        pass.commit_wait().unwrap();
        assert_eq!(
            out_fused.raw_bytes(),
            out_ref.raw_bytes(),
            "sdpa_decode_split64_bf16_gated (use_q8={use_q8}) differs from unfused"
        );
    }

    // 2. Sparse QSA split BF16-gated vs unfused for qb = 1 and qb = 4 (BF16 and Q8).
    for qb in [1usize, 4usize] {
        let base_pos = len - qb;
        let q = Tensor::from_f32_as_bf16(
            &ctx,
            &random(&mut rng, qb * nq * d, -1.0, 1.0),
            &[qb, nq, d],
        )
        .unwrap();
        let g = Tensor::from_f32_as_bf16(
            &ctx,
            &random(&mut rng, qb * nq * d, -2.0, 2.0),
            &[qb, nq, d],
        )
        .unwrap();
        let mut sel_v = Vec::with_capacity(qb * k_max);
        let mut nsel_v = Vec::with_capacity(qb);
        for qi in 0..qb {
            let nb = visible_blocks(base_pos + qi, ratio);
            let n = k_max.min(nb);
            nsel_v.push(n as u32);
            for j in 0..k_max {
                sel_v.push(if j < n { (j * 2).min(nb - 1) as u32 } else { 0 });
            }
        }
        let sel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel_v),
            &[qb, k_max],
            DType::U32,
        )
        .unwrap();
        let n_sel =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&nsel_v), &[qb], DType::U32)
                .unwrap();
        let slots = split_scratch_slots(qb, k_max, ratio);
        let q_partials = Tensor::zeros(&ctx, &[slots * nq, d], DType::F32).unwrap();
        let q_stats = Tensor::zeros(&ctx, &[slots * nq, 2], DType::F32).unwrap();
        let scratch = SparseSplitScratch { partials: &q_partials, stats: &q_stats };

        for use_q8 in [false, true] {
            let out_ref_o = Tensor::zeros(&ctx, &[qb, nq, d], DType::BF16).unwrap();
            let out_ref = Tensor::zeros(&ctx, &[qb, nq, d], DType::BF16).unwrap();
            let out_fused = Tensor::zeros(&ctx, &[qb, nq, d], DType::BF16).unwrap();
            let out_scratch = Tensor::zeros(&ctx, &[qb, nq, d], DType::BF16).unwrap();
            let pass = ctx.begin().unwrap();
            if use_q8 {
                qsa_attention(
                    &ctx, &pass, &q, k_q8, v_q8, &sel, &n_sel, &out_ref_o, &scratch,
                    qb, k_max, ratio, base_pos, scale,
                )
                .unwrap();
            } else {
                qsa_attention(
                    &ctx, &pass, &q, &k_bf, &v_bf, &sel, &n_sel, &out_ref_o, &scratch,
                    qb, k_max, ratio, base_pos, scale,
                )
                .unwrap();
            }
            pass.level_barrier(&[&out_ref_o]).unwrap();
            crate::kernels::elementwise::sigmoid_mul_bf16(
                &ctx, &pass, &g, &out_ref_o, &out_ref,
            )
            .unwrap();
            pass.level_barrier(&[&out_ref]).unwrap();
            if use_q8 {
                qsa_attention_bf16_gated(
                    &ctx,
                    &pass,
                    &q,
                    k_q8,
                    v_q8,
                    &sel,
                    &n_sel,
                    &g,
                    &out_fused,
                    &out_scratch,
                    &scratch,
                    qb,
                    k_max,
                    ratio,
                    base_pos,
                    scale,
                )
                .unwrap();
            } else {
                qsa_attention_bf16_gated(
                    &ctx,
                    &pass,
                    &q,
                    &k_bf,
                    &v_bf,
                    &sel,
                    &n_sel,
                    &g,
                    &out_fused,
                    &out_scratch,
                    &scratch,
                    qb,
                    k_max,
                    ratio,
                    base_pos,
                    scale,
                )
                .unwrap();
            }
            pass.commit_wait().unwrap();
            assert_eq!(
                out_fused.raw_bytes(),
                out_ref.raw_bytes(),
                "qsa_attention_bf16_gated (qb={qb}, use_q8={use_q8}) differs from unfused"
            );
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn fused_qk_rows_matches_unfused_bit_for_bit() {
    use crate::kernels::attention::{
        KvCache, KvFormat, k_norm_rope_scatter_rows, q_norm_rope_split_rows, rope_neox,
        scatter_kv, split_q_gate,
    };
    use crate::kernels::norm::rmsnorm_bf16;
    use crate::kernels::{Pos, Rope};

    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(9002);
    let (nq, kvh, d, rot, max_seq) = (8usize, 2usize, 256usize, 64usize, 64usize);
    let (theta, eps, delta) = (10000.0f32, 1e-6f32, 3i64);
    let q_norm_w =
        Tensor::from_f32_as_bf16(&ctx, &random(&mut rng, d, -0.5, 0.5), &[d]).unwrap();
    let k_norm_w =
        Tensor::from_f32_as_bf16(&ctx, &random(&mut rng, d, -0.5, 0.5), &[d]).unwrap();

    for m in [1usize, 4, 8] {
        let pos0 = 11usize;
        let qg = Tensor::from_f32_as_bf16(
            &ctx,
            &random(&mut rng, m * nq * 2 * d, -1.0, 1.0),
            &[m, nq, 2 * d],
        )
        .unwrap();
        let k_in = Tensor::from_f32_as_bf16(
            &ctx,
            &random(&mut rng, m * kvh * d, -1.0, 1.0),
            &[m, kvh, d],
        )
        .unwrap();
        let q_ref = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
        let g_ref = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
        let q_fused = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();
        let g_fused = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).unwrap();

        for fmt in [KvFormat::Bf16, KvFormat::Q8] {
            let k_tmp = Tensor::zeros(&ctx, &[m, kvh, d], DType::BF16).unwrap();
            let kc_ref = KvCache::zeros(&ctx, fmt, kvh, max_seq, d).unwrap();
            let kc_fused = KvCache::zeros(&ctx, fmt, kvh, max_seq, d).unwrap();
            let pass = ctx.begin().unwrap();
            split_q_gate(&ctx, &pass, &qg, &q_ref, &g_ref).unwrap();
            rmsnorm_bf16(&ctx, &pass, &k_in, &k_norm_w, &k_tmp, eps, 1.0).unwrap();
            pass.level_barrier(&[&q_ref, &k_tmp]).unwrap();
            rmsnorm_bf16(&ctx, &pass, &q_ref, &q_norm_w, &q_ref, eps, 1.0).unwrap();
            rope_neox(&ctx, &pass, &k_tmp, kvh, rot, pos0, theta, Rope::Delta(delta))
                .unwrap();
            pass.level_barrier(&[&q_ref, &k_tmp]).unwrap();
            rope_neox(&ctx, &pass, &q_ref, nq, rot, pos0, theta, Rope::Delta(delta))
                .unwrap();
            scatter_kv(&ctx, &pass, &kc_ref, &k_tmp, pos0).unwrap();
            pass.commit_wait().unwrap();

            let pos_gpu_buf = Tensor::from_bytes(
                &ctx,
                &(pos0 as u32).to_ne_bytes(),
                &[1],
                DType::U32,
            )
            .unwrap();
            let pos = if m == 1 {
                Pos::gpu(&pos_gpu_buf, pos0, pos0)
            } else {
                Pos::host(pos0)
            };
            let pass = ctx.begin().unwrap();
            q_norm_rope_split_rows(
                &ctx, &pass, &qg, &q_norm_w, &q_fused, &g_fused, rot, pos, theta, eps,
                delta,
            )
            .unwrap();
            k_norm_rope_scatter_rows(
                &ctx, &pass, &k_in, &k_norm_w, &kc_fused, rot, pos, theta, eps, delta,
            )
            .unwrap();
            pass.commit_wait().unwrap();

            assert_eq!(
                q_fused.raw_bytes(),
                q_ref.raw_bytes(),
                "q mismatch m={m} fmt={fmt:?}"
            );
            assert_eq!(
                g_fused.raw_bytes(),
                g_ref.raw_bytes(),
                "gate mismatch m={m} fmt={fmt:?}"
            );
            assert_eq!(
                kc_fused.values.raw_bytes(),
                kc_ref.values.raw_bytes(),
                "k cache mismatch m={m} fmt={fmt:?}"
            );
            if let (Some(sf), Some(sr)) = (&kc_fused.scales, &kc_ref.scales) {
                assert_eq!(sf.raw_bytes(), sr.raw_bytes(), "k scales mismatch m={m}");
            }
        }
    }
}

#[test]
fn qsa_attention_m8_gate_checks_capabilities_and_limits() {
    let ok = (false, true, QSA_M8_THREADS, QSA_M8_SHARED_BYTES, true);
    assert!(qsa_attention_m8_eligible(ok.0, ok.1, ok.2, ok.3, ok.4));
    assert!(!qsa_attention_m8_eligible(true, ok.1, ok.2, ok.3, ok.4));
    assert!(!qsa_attention_m8_eligible(ok.0, false, ok.2, ok.3, ok.4));
    assert!(!qsa_attention_m8_eligible(ok.0, ok.1, QSA_M8_THREADS - 1, ok.3, ok.4));
    assert!(!qsa_attention_m8_eligible(
        ok.0,
        ok.1,
        ok.2,
        QSA_M8_SHARED_BYTES - 1,
        ok.4
    ));
    assert!(!qsa_attention_m8_eligible(ok.0, ok.1, ok.2, ok.3, false));
}

fn cpu_select_expected(scores: &[f32], nb: usize, k_max: usize) -> Vec<u32> {
    let key = |s: f32| if s > 0.0 { s.to_bits() } else { 0u32 };
    let k = k_max.min(nb);
    let mut order: Vec<usize> = (0..nb).collect();
    order.sort_by(|&a, &b| key(scores[b]).cmp(&key(scores[a])).then(a.cmp(&b)));
    let mut sel: Vec<u32> = order[..k].iter().map(|&b| b as u32).collect();
    sel.sort_unstable();
    sel
}

#[expect(
    clippy::too_many_arguments,
    reason = "Keep the selection buffers and dimensions in dispatch order."
)]
fn run_select_named(
    ctx: &MetalContext,
    name: &'static str,
    scores: &Tensor,
    sel: &Tensor,
    n_sel: &Tensor,
    qb: usize,
    nb_max: usize,
    base_pos: usize,
    ratio: usize,
    k_max: usize,
) {
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1).expect(name);
    let pass = ctx.begin().expect("pass");
    pass.dispatch_with(
        &pipeline,
        &[scores.binding(), sel.binding(), n_sel.binding()],
        &[
            Param::U32(nb_max as u32),
            Param::U32(base_pos as u32),
            Param::U32(ratio as u32),
            Param::U32(k_max as u32),
        ],
        Grid::Threadgroups { groups: (qb, 1, 1), threadgroup: (SELECT_TG, 1, 1) },
    )
    .expect("dispatch select");
    pass.commit_wait().expect("commit");
}

#[test]
fn ballot_selection_edge_cases_and_tie_breaking_match_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(0xB411_0712);
    let ratio = 4usize;

    let check_case = |label: &str, scores: Vec<f32>, nb: usize, k_max: usize| {
        let base_pos = nb * ratio;
        let t_scores = Tensor::from_f32(&ctx, &scores, &[1, nb]).expect("scores");
        let sel_b = Tensor::zeros(&ctx, &[1, k_max.max(1)], DType::U32).expect("sel_b");
        let n_b = Tensor::zeros(&ctx, &[1], DType::U32).expect("n_b");
        run_select_named(
            &ctx,
            "qsa_select_blocks",
            &t_scores,
            &sel_b,
            &n_b,
            1,
            nb,
            base_pos,
            ratio,
            k_max,
        );
        let expected = cpu_select_expected(&scores, nb, k_max);
        let got_n = n_b.to_u32().expect("n_b")[0] as usize;
        assert_eq!(got_n, expected.len(), "{label}: n_sel");
        assert_eq!(
            &sel_b.to_u32().expect("sel_b")[..got_n],
            &expected[..],
            "{label}: ballot != cpu"
        );
        if cfg!(target_os = "linux") {
            let sel_l =
                Tensor::zeros(&ctx, &[1, k_max.max(1)], DType::U32).expect("sel_l");
            let n_l = Tensor::zeros(&ctx, &[1], DType::U32).expect("n_l");
            run_select_named(
                &ctx,
                "qsa_select_blocks_legacy",
                &t_scores,
                &sel_l,
                &n_l,
                1,
                nb,
                base_pos,
                ratio,
                k_max,
            );
            assert_eq!(
                n_l.to_u32().expect("n_l")[0] as usize,
                got_n,
                "{label}: legacy n"
            );
            assert_eq!(
                &sel_b.to_u32().expect("sel_b")[..got_n],
                &sel_l.to_u32().expect("sel_l")[..got_n],
                "{label}: ballot != legacy"
            );
        }
    };

    // n_blocks < topk, n_blocks == topk, and odd/long sizes.
    check_case("nb<k", random(&mut rng, 17, 0.0, 4.0), 17, 32);
    check_case("nb==k", random(&mut rng, 64, 0.0, 4.0), 64, 64);
    check_case("k==0", random(&mut rng, 32, 0.0, 4.0), 32, 0);
    for nb in [129usize, 512, 2048, 4096, 16385] {
        check_case(
            &format!("random_{nb}"),
            random(&mut rng, nb, 0.0, 8.0),
            nb,
            512.min(nb - 1),
        );
    }

    // Exact Case A boundary: top 512 blocks strictly higher bin than the rest.
    let mut exact = vec![1.0f32; 2048];
    for i in 0..512 {
        exact[(i * 3) % 2048] = 16.0;
    }
    check_case("case_a_exact_boundary", exact, 2048, 512);

    // Case B heavy ties inside the threshold 12-bit bin (<= 1664 candidates).
    let mut ties_b = vec![0.1f32; 2048];
    for i in 0..1000 {
        ties_b[(i * 2) % 2048] = 2.0 + (i % 3) as f32 * 0.0001;
    }
    check_case("case_b_ties", ties_b, 2048, 512);

    // Exact duplicate scores exercising ascending block-id tie breaking.
    check_case("all_equal_pos", vec![0.5f32; 2048], 2048, 512);
    check_case("all_zero", vec![0.0f32; 2048], 2048, 512);

    // Case C overflow (> 1664 candidates in bin 0) with mixed zeros, -0.0, -inf, NaN, +inf.
    let mut special = vec![0.0f32; 4096];
    for (i, s) in special.iter_mut().enumerate() {
        *s = match i % 11 {
            0 => -0.0,
            1 => f32::NEG_INFINITY,
            2 => f32::NAN,
            3 => -5.0,
            4 => 0.0,
            5 => 1.0,
            6 => 1.0,
            7 => 2.5,
            8 => f32::INFINITY,
            _ => rng.gen_range(0.0..3.0),
        };
    }
    check_case("special_vals_4096", special, 4096, 512);

    // Many rows with ragged nb_max (non-multiple of 4) to verify unaligned float4 loads.
    let (qb, nb_max, k_max, base_pos) = (5usize, 129usize, 37usize, 512usize);
    let multi: Vec<f32> = random(&mut rng, qb * nb_max, -0.5, 4.0);
    let t_multi = Tensor::from_f32(&ctx, &multi, &[qb, nb_max]).expect("multi");
    let sel_m = Tensor::zeros(&ctx, &[qb, k_max], DType::U32).expect("sel_m");
    let n_m = Tensor::zeros(&ctx, &[qb], DType::U32).expect("n_m");
    run_select_named(
        &ctx,
        "qsa_select_blocks",
        &t_multi,
        &sel_m,
        &n_m,
        qb,
        nb_max,
        base_pos,
        ratio,
        k_max,
    );
    let got_sel = sel_m.to_u32().expect("sel_m");
    let got_n = n_m.to_u32().expect("n_m");
    for qi in 0..qb {
        let nb = visible_blocks(base_pos + qi, ratio).min(nb_max);
        let row = &multi[qi * nb_max..qi * nb_max + nb];
        let expected = cpu_select_expected(row, nb, k_max);
        assert_eq!(got_n[qi] as usize, expected.len());
        assert_eq!(&got_sel[qi * k_max..qi * k_max + expected.len()], &expected[..]);
    }
}

#[test]
fn scores_nax64_matches_cpu_and_nax16() {
    let ctx = MetalContext::new().expect("metal context");
    if !cfg!(target_os = "linux") || !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(64_001);
    let (nh, d, ratio) = (4usize, INDEXER_D, 4usize);
    let inv_sqrt_d = 1.0 / (d as f32).sqrt();
    for (qb, base_pos, extra_blocks) in
        [(64usize, 4096usize, 0usize), (65, 4096, 17), (130, 8192, 0)]
    {
        let nb_max = visible_blocks(base_pos + qb - 1, ratio) + extra_blocks;
        let q = cpu_ref::round_bf16(&random(&mut rng, qb * nh * d, -1.0, 1.0));
        let blocks = cpu_ref::round_bf16(&random(&mut rng, nb_max * d, -1.0, 1.0));
        let t_q = Tensor::from_f32_as_bf16(&ctx, &q, &[qb, nh, d]).expect("q");
        let t_blk = Tensor::from_f32_as_bf16(&ctx, &blocks, &[nb_max, d]).expect("blk");
        let s64 = Tensor::zeros(&ctx, &[qb, nb_max], DType::F32).expect("s64");
        let s16 = Tensor::zeros(&ctx, &[qb, nb_max], DType::F32).expect("s16");

        let steps = 1usize;
        let p64 =
            ctx.pipeline("qsa_scores_nax_64", SOURCE, MslVersion::V4_0).expect("p64");
        let p16 =
            ctx.pipeline("qsa_scores_nax", SOURCE, MslVersion::V4_0).expect("p16");
        let pass = ctx.begin().expect("pass");
        pass.dispatch_with(
            &p64,
            &[t_q.binding(), t_blk.binding(), s64.binding()],
            &[
                Param::U32(nb_max as u32),
                Param::U32(base_pos as u32),
                Param::U32(ratio as u32),
                Param::F32(inv_sqrt_d),
                Param::U32(qb as u32),
                Param::U32(steps as u32),
            ],
            Grid::Threadgroups {
                groups: (nb_max.div_ceil(steps * 32), qb.div_ceil(64), 1),
                threadgroup: (256, 1, 1),
            },
        )
        .expect("dispatch p64");
        pass.dispatch_with(
            &p16,
            &[t_q.binding(), t_blk.binding(), s16.binding()],
            &[
                Param::U32(nb_max as u32),
                Param::U32(base_pos as u32),
                Param::U32(ratio as u32),
                Param::F32(inv_sqrt_d),
                Param::U32(qb as u32),
            ],
            Grid::Threadgroups {
                groups: (nb_max.div_ceil(SCORE_NAX_BN), qb.div_ceil(16), 1),
                threadgroup: (128, 1, 1),
            },
        )
        .expect("dispatch p16");
        pass.commit_wait().expect("commit");

        let g64 = s64.to_f32().expect("s64");
        let g16 = s16.to_f32().expect("s16");
        for (i, (&a, &b)) in g64.iter().zip(&g16).enumerate() {
            if a == f32::NEG_INFINITY && b == f32::NEG_INFINITY {
                continue;
            }
            let diff = (a - b).abs();
            assert!(
                diff <= 1e-5 + 1e-5 * b.abs(),
                "qb={qb} idx={i}: s64={a} s16={b} diff={diff}"
            );
        }
        for qi in [0usize, qb / 2, qb - 1] {
            let nb = visible_blocks(base_pos + qi, ratio).min(nb_max);
            let exp =
                cpu_scores(&q[qi * nh * d..(qi + 1) * nh * d], &blocks, nh, d, nb);
            cpu_ref::assert_close(
                &g64[qi * nb_max..qi * nb_max + nb],
                &exp,
                2e-3,
                2e-3,
            );
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "The reference takes the same inputs and dimensions as the Q8 kernels."
)]
fn cpu_qsa_attention_q8(
    q: &[f32],
    k_deq: &[f32],
    v_deq: &[f32],
    sel: &[u32],
    n_sel: &[u32],
    qb: usize,
    kvh: usize,
    group: usize,
    max_seq: usize,
    d: usize,
    k_max: usize,
    ratio: usize,
    base_pos: usize,
    scale: f32,
) -> Vec<f32> {
    let nq = kvh * group;
    let mut expected = vec![0.0f32; qb * nq * d];
    for qi in 0..qb {
        let pos = base_pos + qi;
        let tail_start = visible_blocks(pos, ratio) * ratio;
        let mut tokens: Vec<usize> = Vec::new();
        for &b in &sel[qi * k_max..qi * k_max + n_sel[qi] as usize] {
            tokens.extend((0..ratio).map(|i| b as usize * ratio + i));
        }
        tokens.extend(tail_start..=pos);
        for hq in 0..nq {
            let kh = hq / group;
            let qrow = &q[(qi * nq + hq) * d..(qi * nq + hq + 1) * d];
            let logits: Vec<f32> = tokens
                .iter()
                .map(|&t| {
                    let krow =
                        &k_deq[(kh * max_seq + t) * d..(kh * max_seq + t + 1) * d];
                    qrow.iter().zip(krow).map(|(a, b)| a * b).sum::<f32>() * scale
                })
                .collect();
            let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = logits.iter().map(|l| (l - m).exp()).collect();
            let sum: f32 = weights.iter().sum();
            let o = &mut expected[(qi * nq + hq) * d..(qi * nq + hq + 1) * d];
            for (w, &t) in weights.iter().zip(&tokens) {
                let vrow = &v_deq[(kh * max_seq + t) * d..(kh * max_seq + t + 1) * d];
                for i in 0..d {
                    o[i] += w / sum * vrow[i];
                }
            }
        }
    }
    expected
}

fn fill_q8_kv(
    ctx: &MetalContext,
    rng: &mut StdRng,
    kvh: usize,
    max_seq: usize,
    d: usize,
) -> (
    crate::kernels::attention::KvCache,
    crate::kernels::attention::KvCache,
    Vec<f32>,
    Vec<f32>,
) {
    use crate::kernels::attention::{KvCache, kv_dequant_q8};
    let k_raw = cpu_ref::round_bf16(&random(rng, kvh * max_seq * d, -1.0, 1.0));
    let v_raw = cpu_ref::round_bf16(&random(rng, kvh * max_seq * d, -1.0, 1.0));
    let kc = KvCache::zeros(ctx, KvFormat::Q8, kvh, max_seq, d).expect("kc");
    let vc = KvCache::zeros(ctx, KvFormat::Q8, kvh, max_seq, d).expect("vc");
    let k_bf = Tensor::zeros(ctx, &[kvh, max_seq, d], DType::BF16).expect("k_bf");
    let v_bf = Tensor::zeros(ctx, &[kvh, max_seq, d], DType::BF16).expect("v_bf");
    let chunk = max_seq.min(256);
    for t0 in (0..max_seq).step_by(chunk) {
        let len = chunk.min(max_seq - t0);
        let mut kt = vec![0.0f32; len * kvh * d];
        let mut vt = vec![0.0f32; len * kvh * d];
        for t in 0..len {
            for h in 0..kvh {
                let src = (h * max_seq + t0 + t) * d;
                let dst = (t * kvh + h) * d;
                kt[dst..dst + d].copy_from_slice(&k_raw[src..src + d]);
                vt[dst..dst + d].copy_from_slice(&v_raw[src..src + d]);
            }
        }
        let t_k = Tensor::from_f32_as_bf16(ctx, &kt, &[len, kvh, d]).expect("t_k");
        let t_v = Tensor::from_f32_as_bf16(ctx, &vt, &[len, kvh, d]).expect("t_v");
        let pass = ctx.begin().expect("pass");
        crate::kernels::attention::scatter_kv(ctx, &pass, &kc, &t_k, t0)
            .expect("scatter k");
        crate::kernels::attention::scatter_kv(ctx, &pass, &vc, &t_v, t0)
            .expect("scatter v");
        pass.commit_wait().expect("commit");
    }
    let pass = ctx.begin().expect("pass");
    kv_dequant_q8(ctx, &pass, &kc, &k_bf, max_seq).expect("deq k");
    kv_dequant_q8(ctx, &pass, &vc, &v_bf, max_seq).expect("deq v");
    pass.commit_wait().expect("commit");
    (kc, vc, k_bf.to_f32().expect("k_bf"), v_bf.to_f32().expect("v_bf"))
}

#[test]
fn qsa_q8q_decode_verify_and_prefill_match_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    if !cfg!(target_os = "linux") {
        return;
    }
    let mut rng = StdRng::seed_from_u64(808_001);
    let (kvh, group, d, ratio, k_max, max_seq) =
        (2usize, 8usize, 256usize, 4usize, 64usize, 512usize);
    let nq = kvh * group;
    let scale = 1.0 / (d as f32).sqrt();
    let (kc, vc, k_deq, v_deq) = fill_q8_kv(&ctx, &mut rng, kvh, max_seq, d);

    // 1. Decode & verify split kernels (`qsa_attn_split_q8` + `qsa_attn_split_q8q`).
    for (qb, base_pos) in [(1usize, 303usize), (4, 301), (8, 299)] {
        let q = cpu_ref::round_bf16(&random(&mut rng, qb * nq * d, -1.0, 1.0));
        let (sel, n_sel) =
            random_selections(&mut rng, qb, k_max, base_pos, ratio, &[0, 5, 11]);
        let t_q = Tensor::from_f32_as_bf16(&ctx, &q, &[qb, nq, d]).expect("q");
        let t_sel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel),
            &[qb, k_max],
            DType::U32,
        )
        .expect("sel");
        let t_n =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&n_sel), &[qb], DType::U32)
                .expect("n");
        let expected = cpu_qsa_attention_q8(
            &q, &k_deq, &v_deq, &sel, &n_sel, qb, kvh, group, max_seq, d, k_max, ratio,
            base_pos, scale,
        );
        let plan = SparseSplitPlan::for_rows(qb, group);
        let splits = plan.splits(k_max, ratio);
        let slots = split_scratch_slots(qb, k_max, ratio);
        let partials =
            Tensor::zeros(&ctx, &[slots * nq, d], DType::F32).expect("partials");
        let stats = Tensor::zeros(&ctx, &[slots * nq, 2], DType::F32).expect("stats");
        let out = Tensor::zeros(&ctx, &[qb, nq, d], DType::BF16).expect("out");

        let mut names = vec!["qsa_attn_split_q8"];
        if ctx.integer_dot_product() {
            names.push("qsa_attn_split_q8q");
        }
        for split_name in names {
            let p_split =
                ctx.pipeline(split_name, SOURCE, MslVersion::V3_1).expect(split_name);
            let p_comb = ctx
                .pipeline("sdpa_decode_combine", attention::SOURCE, MslVersion::V3_1)
                .expect("combine");
            let pass = ctx.begin().expect("pass");
            pass.dispatch_with(
                &p_split,
                &[
                    t_q.binding(),
                    kc.values.binding(),
                    vc.values.binding(),
                    kc.scales.as_ref().unwrap().binding(),
                    vc.scales.as_ref().unwrap().binding(),
                    t_sel.binding(),
                    t_n.binding(),
                    partials.binding(),
                    stats.binding(),
                ],
                &[
                    Param::U32(d as u32),
                    Param::U32(max_seq as u32),
                    Param::U32(group as u32),
                    Param::U32(splits as u32),
                    Param::U32(k_max as u32),
                    Param::U32(ratio as u32),
                    Param::U32(base_pos as u32),
                    Param::F32(scale),
                    Param::U32(nq as u32),
                    Param::U32(plan.split as u32),
                    Param::U32(plan.head_groups as u32),
                ],
                Grid::Threadgroups {
                    groups: (kvh * plan.head_groups, splits, qb),
                    threadgroup: (TG, 1, 1),
                },
            )
            .expect("split");
            pass.level_barrier(&[&partials, &stats]).expect("barrier");
            pass.dispatch_at(
                &p_comb,
                &[partials.binding(), stats.binding(), out.binding()],
                &[&u32_bytes(d), &u32_bytes(splits)],
                Grid::Threadgroups { groups: (qb * nq, 1, 1), threadgroup: (TG, 1, 1) },
            )
            .expect("combine");
            pass.commit_wait().expect("commit");
            let got = out.to_f32().expect("out");
            let tol = if split_name == "qsa_attn_split_q8q" { 4e-2 } else { 2e-2 };
            cpu_ref::assert_close(&got, &expected, tol, tol);
        }
    }

    // 2. Prefill/query tensor-op `q8q` kernels (`qsa_attn_union_nax_q8q`, `qsa_attn_gqa_nax_q8q`).
    if ctx.matrix16_int8() {
        for (qb, base_pos) in
            [(1usize, 303usize), (17usize, 301usize), (32usize, 300usize)]
        {
            let q = cpu_ref::round_bf16(&random(&mut rng, qb * nq * d, -1.0, 1.0));
            let (sel, n_sel) =
                random_selections(&mut rng, qb, k_max, base_pos, ratio, &[0, 4, 9]);
            let t_q = Tensor::from_f32_as_bf16(&ctx, &q, &[qb, nq, d]).expect("q");
            let t_sel = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sel),
                &[qb, k_max],
                DType::U32,
            )
            .expect("sel");
            let t_n = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&n_sel),
                &[qb],
                DType::U32,
            )
            .expect("n");
            let expected = cpu_qsa_attention_q8(
                &q, &k_deq, &v_deq, &sel, &n_sel, qb, kvh, group, max_seq, d, k_max,
                ratio, base_pos, scale,
            );
            let out = Tensor::zeros(&ctx, &[qb, nq, d], DType::BF16).expect("out");

            // Test gqa_nax_q8q
            let p_gqa = ctx
                .pipeline("qsa_attn_gqa_nax_q8q", SOURCE, MslVersion::V4_0)
                .expect("gqa_nax_q8q");
            let pass = ctx.begin().expect("pass");
            pass.dispatch_with(
                &p_gqa,
                &[
                    t_q.binding(),
                    kc.values.binding(),
                    vc.values.binding(),
                    kc.scales.as_ref().unwrap().binding(),
                    vc.scales.as_ref().unwrap().binding(),
                    t_sel.binding(),
                    t_n.binding(),
                    out.binding(),
                ],
                &[
                    Param::U32(max_seq as u32),
                    Param::U32(group as u32),
                    Param::U32(k_max as u32),
                    Param::U32(ratio as u32),
                    Param::U32(base_pos as u32),
                    Param::F32(scale),
                    Param::U32(nq as u32),
                ],
                Grid::Threadgroups {
                    groups: (kvh, qb, 1),
                    threadgroup: (QSA_GQA_THREADS, 1, 1),
                },
            )
            .expect("dispatch gqa_nax_q8q");
            pass.commit_wait().expect("commit");
            cpu_ref::assert_close(&out.to_f32().expect("out"), &expected, 4e-2, 4e-2);

            // Test union_nax_q8q (qb >= 2)
            if qb >= 2 {
                out.zero_fill();
                let q_tile = (16 / group).clamp(1, 2);
                let p_union = ctx
                    .pipeline("qsa_attn_union_nax_q8q", SOURCE, MslVersion::V4_0)
                    .expect("union_nax_q8q");
                let pass = ctx.begin().expect("pass");
                pass.dispatch_with(
                    &p_union,
                    &[
                        t_q.binding(),
                        kc.values.binding(),
                        vc.values.binding(),
                        kc.scales.as_ref().unwrap().binding(),
                        vc.scales.as_ref().unwrap().binding(),
                        t_sel.binding(),
                        t_n.binding(),
                        out.binding(),
                    ],
                    &[
                        Param::U32(max_seq as u32),
                        Param::U32(group as u32),
                        Param::U32(k_max as u32),
                        Param::U32(ratio as u32),
                        Param::U32(base_pos as u32),
                        Param::F32(scale),
                        Param::U32(nq as u32),
                        Param::U32(qb as u32),
                        Param::U32(q_tile as u32),
                    ],
                    Grid::Threadgroups {
                        groups: (kvh, qb.div_ceil(q_tile), 1),
                        threadgroup: (256, 1, 1),
                    },
                )
                .expect("dispatch union_nax_q8q");
                pass.commit_wait().expect("commit");
                cpu_ref::assert_close(
                    &out.to_f32().expect("out"),
                    &expected,
                    4e-2,
                    4e-2,
                );
            }
        }
    }
}

/// Long-context microbenchmark for QSA ballot select, 64-row tiled indexer,
/// precomputed-pointer split attention, and `q8q` sparse attention across
/// 4K, 8K, 16K, and 32K contexts.
#[test]
#[ignore = "timing only"]
fn qsa_long_context_timing() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(0x71_4096);
    let (kvh, group, d, nh, ratio, k_max) =
        (2usize, 8usize, 256usize, 4usize, 4usize, 512usize);
    let nq = kvh * group;
    let scale = 1.0 / (d as f32).sqrt();
    let inv_sqrt_d = 1.0 / (INDEXER_D as f32).sqrt();
    eprintln!(
        "QSA timing: matrix_units={} matrix16_int8={} integer_dot_product={}",
        ctx.matrix_units(),
        ctx.matrix16_int8(),
        ctx.integer_dot_product()
    );

    for ctx_len in [4096usize, 8192, 16384, 32768, 65536] {
        let nb_max = visible_blocks(ctx_len - 1, ratio);
        let max_seq = ctx_len + 64;
        // 1. Select: ballot vs legacy (qb = 1 decode, qb = 64 chunk)
        for qb in [1usize, 64] {
            let scores: Vec<f32> =
                (0..qb * nb_max).map(|_| rng.gen_range(0.0f32..8.0)).collect();
            let t_scores =
                Tensor::from_f32(&ctx, &scores, &[qb, nb_max]).expect("scores");
            let sel = Tensor::zeros(&ctx, &[qb, k_max], DType::U32).expect("sel");
            let n_sel = Tensor::zeros(&ctx, &[qb], DType::U32).expect("n_sel");
            for name in ["qsa_select_blocks_legacy", "qsa_select_blocks"] {
                let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1).expect(name);
                run_select_named(
                    &ctx,
                    name,
                    &t_scores,
                    &sel,
                    &n_sel,
                    qb,
                    nb_max,
                    ctx_len - qb,
                    ratio,
                    k_max,
                );
                let iters = 32;
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let pass = ctx.begin().expect("pass");
                    for _ in 0..iters {
                        pass.dispatch_with(
                            &p,
                            &[t_scores.binding(), sel.binding(), n_sel.binding()],
                            &[
                                Param::U32(nb_max as u32),
                                Param::U32((ctx_len - qb) as u32),
                                Param::U32(ratio as u32),
                                Param::U32(k_max as u32),
                            ],
                            Grid::Threadgroups {
                                groups: (qb, 1, 1),
                                threadgroup: (SELECT_TG, 1, 1),
                            },
                        )
                        .expect("dispatch");
                    }
                    let t0 = std::time::Instant::now();
                    pass.commit_wait().expect("wait");
                    best = best.min(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
                }
                eprintln!("ctx={ctx_len:5} select qb={qb:3} {name:24}: {best:7.1} us");
            }
        }

        if ctx_len >= 65536 {
            continue;
        }
        // 2. Scores: nax16 vs nax64 (qb = 256)
        if ctx.matrix_units() {
            let qb = 256usize;
            let q =
                cpu_ref::round_bf16(&random(&mut rng, qb * nh * INDEXER_D, -1.0, 1.0));
            let blk =
                cpu_ref::round_bf16(&random(&mut rng, nb_max * INDEXER_D, -1.0, 1.0));
            let t_q =
                Tensor::from_f32_as_bf16(&ctx, &q, &[qb, nh, INDEXER_D]).expect("q");
            let t_blk = Tensor::from_f32_as_bf16(&ctx, &blk, &[nb_max, INDEXER_D])
                .expect("blk");
            let t_s = Tensor::zeros(&ctx, &[qb, nb_max], DType::F32).expect("scores");
            let steps = 1usize;
            for (name, tg, gx, gy, extra) in [
                (
                    "qsa_scores_nax",
                    128usize,
                    nb_max.div_ceil(SCORE_NAX_BN),
                    qb.div_ceil(16),
                    None,
                ),
                (
                    "qsa_scores_nax_64",
                    256usize,
                    nb_max.div_ceil(steps * 32),
                    qb.div_ceil(64),
                    Some(steps),
                ),
            ] {
                let p = ctx.pipeline(name, SOURCE, MslVersion::V4_0).expect(name);
                let mut best = f64::MAX;
                let iters = 16;
                for _ in 0..3 {
                    let pass = ctx.begin().expect("pass");
                    for _ in 0..iters {
                        let mut params = vec![
                            Param::U32(nb_max as u32),
                            Param::U32((ctx_len - qb) as u32),
                            Param::U32(ratio as u32),
                            Param::F32(inv_sqrt_d),
                            Param::U32(qb as u32),
                        ];
                        if let Some(st) = extra {
                            params.push(Param::U32(st as u32));
                        }
                        pass.dispatch_with(
                            &p,
                            &[t_q.binding(), t_blk.binding(), t_s.binding()],
                            &params,
                            Grid::Threadgroups {
                                groups: (gx, gy, 1),
                                threadgroup: (tg, 1, 1),
                            },
                        )
                        .expect("dispatch");
                    }
                    let t0 = std::time::Instant::now();
                    pass.commit_wait().expect("wait");
                    best = best.min(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
                }
                eprintln!("ctx={ctx_len:5} scores qb={qb:3} {name:24}: {best:7.1} us");
            }
        }

        // 3. Sparse Q8 attention: split q8 vs q8q (qb=1,4) and union q8 vs q8q (qb=64).
        let (kc, vc, _, _) = fill_q8_kv(&ctx, &mut rng, kvh, max_seq, d);
        for qb in [1usize, 4] {
            let base_pos = ctx_len - qb;
            let q = cpu_ref::round_bf16(&random(&mut rng, qb * nq * d, -1.0, 1.0));
            let (sel, n_sel) =
                random_selections(&mut rng, qb, k_max, base_pos, ratio, &[0, 5, 11]);
            let t_q = Tensor::from_f32_as_bf16(&ctx, &q, &[qb, nq, d]).expect("q");
            let t_sel = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sel),
                &[qb, k_max],
                DType::U32,
            )
            .expect("sel");
            let t_n = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&n_sel),
                &[qb],
                DType::U32,
            )
            .expect("n");
            let plan = SparseSplitPlan::for_rows(qb, group);
            let splits = plan.splits(k_max, ratio);
            let slots = split_scratch_slots(qb, k_max, ratio);
            let partials =
                Tensor::zeros(&ctx, &[slots * nq, d], DType::F32).expect("partials");
            let stats =
                Tensor::zeros(&ctx, &[slots * nq, 2], DType::F32).expect("stats");
            let mut names = vec!["qsa_attn_split_q8"];
            if ctx.integer_dot_product() {
                names.push("qsa_attn_split_q8q");
            }
            for name in names {
                let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1).expect(name);
                let mut best = f64::MAX;
                let iters = 32;
                for _ in 0..3 {
                    let pass = ctx.begin().expect("pass");
                    for _ in 0..iters {
                        pass.dispatch_with(
                            &p,
                            &[
                                t_q.binding(),
                                kc.values.binding(),
                                vc.values.binding(),
                                kc.scales.as_ref().unwrap().binding(),
                                vc.scales.as_ref().unwrap().binding(),
                                t_sel.binding(),
                                t_n.binding(),
                                partials.binding(),
                                stats.binding(),
                            ],
                            &[
                                Param::U32(d as u32),
                                Param::U32(max_seq as u32),
                                Param::U32(group as u32),
                                Param::U32(splits as u32),
                                Param::U32(k_max as u32),
                                Param::U32(ratio as u32),
                                Param::U32(base_pos as u32),
                                Param::F32(scale),
                                Param::U32(nq as u32),
                                Param::U32(plan.split as u32),
                                Param::U32(plan.head_groups as u32),
                            ],
                            Grid::Threadgroups {
                                groups: (kvh * plan.head_groups, splits, qb),
                                threadgroup: (TG, 1, 1),
                            },
                        )
                        .expect("dispatch");
                    }
                    let t0 = std::time::Instant::now();
                    pass.commit_wait().expect("wait");
                    best = best.min(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
                }
                eprintln!("ctx={ctx_len:5} split  qb={qb:3} {name:24}: {best:7.1} us");
            }
        }
        if ctx.matrix16_int8() {
            let qb = 64usize;
            let base_pos = ctx_len - qb;
            let q = cpu_ref::round_bf16(&random(&mut rng, qb * nq * d, -1.0, 1.0));
            let (sel, n_sel) =
                random_selections(&mut rng, qb, k_max, base_pos, ratio, &[0, 5, 11]);
            let t_q = Tensor::from_f32_as_bf16(&ctx, &q, &[qb, nq, d]).expect("q");
            let t_sel = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sel),
                &[qb, k_max],
                DType::U32,
            )
            .expect("sel");
            let t_n = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&n_sel),
                &[qb],
                DType::U32,
            )
            .expect("n");
            let out = Tensor::zeros(&ctx, &[qb, nq, d], DType::BF16).expect("out");
            let q_tile = (16 / group).clamp(1, 2);
            for name in ["qsa_attn_union_nax_q8", "qsa_attn_union_nax_q8q"] {
                let p = ctx.pipeline(name, SOURCE, MslVersion::V4_0).expect(name);
                let mut best = f64::MAX;
                let iters = 16;
                for _ in 0..3 {
                    let pass = ctx.begin().expect("pass");
                    for _ in 0..iters {
                        pass.dispatch_with(
                            &p,
                            &[
                                t_q.binding(),
                                kc.values.binding(),
                                vc.values.binding(),
                                kc.scales.as_ref().unwrap().binding(),
                                vc.scales.as_ref().unwrap().binding(),
                                t_sel.binding(),
                                t_n.binding(),
                                out.binding(),
                            ],
                            &[
                                Param::U32(max_seq as u32),
                                Param::U32(group as u32),
                                Param::U32(k_max as u32),
                                Param::U32(ratio as u32),
                                Param::U32(base_pos as u32),
                                Param::F32(scale),
                                Param::U32(nq as u32),
                                Param::U32(qb as u32),
                                Param::U32(q_tile as u32),
                            ],
                            Grid::Threadgroups {
                                groups: (kvh, qb.div_ceil(q_tile), 1),
                                threadgroup: (256, 1, 1),
                            },
                        )
                        .expect("dispatch");
                    }
                    let t0 = std::time::Instant::now();
                    pass.commit_wait().expect("wait");
                    best = best.min(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
                }
                eprintln!("ctx={ctx_len:5} union  qb={qb:3} {name:24}: {best:7.1} us");
            }
        }
    }
}

/// Pure policy test for `qsa_stage_bf16_for`: M5 Ultra skips BF16 staging on
/// `KvFormat::Q8` (reading Q8 directly in `qsa_attn_union_nax_q8`), preserves
/// staging for `KvFormat::Q4` / `KvFormat::Nvfp4` (which lack native tensor-op
/// union kernels), keeps non-M5U GPUs unchanged, and honors explicit
/// `LILY_QSA_STAGE_BF16=0|1` overrides.
#[test]
fn qsa_stage_bf16_policy_gates_m5u_q8_and_preserves_q4_nvfp4() {
    // Unset env: default policy.
    assert!(!qsa_stage_bf16_for(true, KvFormat::Bf16, None));
    assert!(!qsa_stage_bf16_for(false, KvFormat::Bf16, None));
    assert!(!qsa_stage_bf16_for(true, KvFormat::Q8, None));
    assert!(qsa_stage_bf16_for(false, KvFormat::Q8, None));
    assert!(qsa_stage_bf16_for(true, KvFormat::Q4, None));
    assert!(qsa_stage_bf16_for(false, KvFormat::Q4, None));
    assert!(qsa_stage_bf16_for(true, KvFormat::Nvfp4, None));
    assert!(qsa_stage_bf16_for(false, KvFormat::Nvfp4, None));
    assert!(qsa_stage_bf16_for(true, KvFormat::Nvfp4H, None));
    assert!(qsa_stage_bf16_for(false, KvFormat::Nvfp4H, None));

    // Explicit `LILY_QSA_STAGE_BF16=1` and `=0` override every format/GPU.
    for is_m5u in [false, true] {
        for fmt in [
            KvFormat::Bf16,
            KvFormat::Q8,
            KvFormat::Q4,
            KvFormat::Nvfp4,
            KvFormat::Nvfp4H,
        ] {
            assert!(qsa_stage_bf16_for(is_m5u, fmt, Some(true)));
            assert!(!qsa_stage_bf16_for(is_m5u, fmt, Some(false)));
        }
    }
}
