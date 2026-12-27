const TEST_SOURCE: &str = "";

/// Includes extended-row variants from test-only MSL.
const MOE_SMALLM_TEST_MAX_M: usize = 16;

/// Routed-row capacity per union expert (test-only union map).
const MOE_SMALLM_MAX_ROWS: usize = 16;

/// Words in the expert-major map: count, expert/row metadata, then pair ids.
const MOE_UNION_MAP_WORDS: usize = 1 + MOE_SMALLM_MAX_S * (2 + MOE_SMALLM_MAX_ROWS);

/// Builds an expert-major map from U32 `[m, top_k]` indices (the reference
/// small-m chain's first dispatch; test-only since the fused kernels build
/// the union on the fly).
fn moe_union_experts(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    indices: &Tensor,
    umap: &Tensor,
) -> Result<()> {
    let s = indices.numel();
    ensure!(
        indices.dtype() == DType::U32 && s > 0 && s <= MOE_SMALLM_MAX_S,
        "indices must be U32 [1..={MOE_SMALLM_MAX_S}]"
    );
    ensure!(
        umap.dtype() == DType::U32 && umap.numel() >= MOE_UNION_MAP_WORDS,
        "umap must be U32 [>= {MOE_UNION_MAP_WORDS}]"
    );
    let pipeline = ctx.pipeline("moe_union_experts", TEST_SOURCE, MslVersion::V3_1)?;
    // One thread per routed pair.
    pass.dispatch_at(
        &pipeline,
        &[indices.binding(), umap.binding()],
        &[&u32_bytes(s)],
        Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (MOE_SMALLM_MAX_S, 1, 1) },
    )
}

enum TestSmallmIndex<'a> {
    Pairs(&'a Tensor),
    Union(&'a Tensor, usize),
}

/// Test-only pair-major small-M grouped GEMV.
#[allow(clippy::too_many_arguments)]
fn moe_gemv_smallm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    n_per_expert: usize,
    x: &Tensor,
    indices: &Tensor,
    y: &Tensor,
    top_k: usize,
    x_per_pair: bool,
) -> Result<()> {
    moe_gemv_smallm_test_inner(
        ctx,
        pass,
        w,
        n_per_expert,
        x,
        TestSmallmIndex::Pairs(indices),
        y,
        top_k,
        x_per_pair,
    )
}

#[allow(clippy::too_many_arguments)]
fn moe_gemv_smallm_em_test(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    n_per_expert: usize,
    x: &Tensor,
    umap: &Tensor,
    y: &Tensor,
    s: usize,
    top_k: usize,
    x_per_pair: bool,
) -> Result<()> {
    moe_gemv_smallm_test_inner(
        ctx,
        pass,
        w,
        n_per_expert,
        x,
        TestSmallmIndex::Union(umap, s),
        y,
        top_k,
        x_per_pair,
    )
}

#[allow(clippy::too_many_arguments)]
fn moe_gemv_smallm_test_inner(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    n_per_expert: usize,
    x: &Tensor,
    index: TestSmallmIndex<'_>,
    y: &Tensor,
    top_k: usize,
    x_per_pair: bool,
) -> Result<()> {
    let (rows, k_in) = (w.out_features(), w.in_features());
    ensure!(w.bits == 4, "small-m gather GEMV is 4-bit only");
    ensure!(
        rows.is_multiple_of(n_per_expert),
        "stacked rows {rows} not a multiple of per-expert rows {n_per_expert}"
    );
    ensure!(
        k_in.is_multiple_of(w.group_size) && w.group_size.is_multiple_of(32),
        "in {k_in} / group size {} not block-packable",
        w.group_size
    );
    ensure!(top_k > 0 && top_k <= MAX_K, "top_k {top_k} out of 1..={MAX_K}");
    let (expert_major, routing, s) = match index {
        TestSmallmIndex::Pairs(indices) => {
            ensure!(indices.dtype() == DType::U32, "indices must be U32 [m, top_k]");
            (false, indices, indices.numel())
        }
        TestSmallmIndex::Union(umap, s) => {
            ensure!(
                umap.dtype() == DType::U32 && umap.numel() >= MOE_UNION_MAP_WORDS,
                "umap must be U32 [>= {MOE_UNION_MAP_WORDS}]"
            );
            (true, umap, s)
        }
    };
    ensure!(s.is_multiple_of(top_k) && s > 0, "pair count {s} not m * {top_k}");
    ensure!(
        s <= MOE_SMALLM_MAX_S,
        "pair count {s} exceeds the staged pair-list capacity"
    );
    let m = s / top_k;
    ensure!(
        m <= MOE_SMALLM_TEST_MAX_M,
        "test small-m GEMV holds at most {MOE_SMALLM_TEST_MAX_M} rows per expert"
    );
    let x_expect = if x_per_pair { s * k_in } else { m * k_in };
    ensure!(
        x.numel() == x_expect && x.dtype() == DType::BF16,
        "x numel {} != {x_expect}",
        x.numel()
    );
    ensure!(
        y.numel() == s * n_per_expert && y.dtype() == DType::BF16,
        "y must be BF16 [{s}, {n_per_expert}]"
    );

    let r8 = m <= MOE_SMALLM_MAX_M;
    let rows_per_sg = if r8 { 4 } else { 2 } * if k_in <= 512 { 2 } else { 1 };
    let (name, rows_per_tg) = if n_per_expert.is_multiple_of(2 * rows_per_sg) {
        let name = match (expert_major, r8, k_in <= 512) {
            (false, true, false) => "moe_gemv_smallm_q4_r8",
            (false, false, false) => "moe_gemv_smallm_q4_r16",
            (false, true, true) => "moe_gemv_smallm_q4_r8_w",
            (false, false, true) => "moe_gemv_smallm_q4_r16_w",
            (true, true, false) => "moe_gemv_smallm_q4_em_r8",
            (true, false, false) => "moe_gemv_smallm_q4_em_r16",
            (true, true, true) => "moe_gemv_smallm_q4_em_r8_w",
            (true, false, true) => "moe_gemv_smallm_q4_em_r16_w",
        };
        (name, 2 * rows_per_sg)
    } else {
        ensure!(n_per_expert.is_multiple_of(2), "N per expert must be even");
        let name = match (expert_major, r8) {
            (false, true) => "moe_gemv_smallm_q4_r8_n2",
            (false, false) => "moe_gemv_smallm_q4_r16_n2",
            (true, true) => "moe_gemv_smallm_q4_em_r8_n2",
            (true, false) => "moe_gemv_smallm_q4_em_r16_n2",
        };
        (name, 2)
    };
    let (kb, gsb, nb, sb, tkb, xpb) = (
        u32_bytes(k_in),
        u32_bytes(w.group_size),
        u32_bytes(n_per_expert),
        u32_bytes(s),
        u32_bytes(top_k),
        u32_bytes(x_per_pair as usize),
    );
    let params: [&[u8]; 6] = [&kb, &gsb, &nb, &sb, &tkb, &xpb];
    let pipeline = ctx.pipeline(name, TEST_SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            x.binding(),
            routing.binding(),
            y.binding(),
        ],
        &params,
        Grid::Threadgroups {
            groups: (n_per_expert / rows_per_tg, s, 1),
            threadgroup: (64, 1, 1),
        },
    )
}

use half::bf16;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::cpu_ref;
use crate::kernels::elementwise::silu_mul_bf16;

fn random_vec(rng: &mut StdRng, len: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..len).map(|_| rng.gen_range(lo..hi)).collect()
}

/// CPU reference: softmax over all logits, top-k by probability (ties to
/// the lowest id), optional renorm.
fn ref_router(logits: &[f32], k: usize, renorm: bool) -> (Vec<u32>, Vec<f32>) {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|v| (v - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let mut probs: Vec<(u32, f32)> =
        exps.iter().enumerate().map(|(i, &e)| (i as u32, e / sum)).collect();
    probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    probs.truncate(k);
    let denom: f32 = if renorm { probs.iter().map(|&(_, p)| p).sum() } else { 1.0 };
    (
        probs.iter().map(|&(i, _)| i).collect(),
        probs.iter().map(|&(_, p)| p / denom).collect(),
    )
}

#[test]
fn router_topk_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(30);
    for (e, k, renorm) in [
        (8, 2, true),
        (256, 8, true),
        (256, 8, false),
        (33, 4, true),
        // More -inf logits than remaining k slots: the mask sentinel must
        // not collide (a selected winner reappearing as a duplicate).
        (6, 4, true),
    ] {
        let mut logits = random_vec(&mut rng, e, -4.0, 4.0);
        if e == 6 {
            for x in logits[2..].iter_mut() {
                *x = f32::NEG_INFINITY;
            }
        }
        let t_logits = Tensor::from_f32(&ctx, &logits, &[e]).expect("logits");
        let t_idx = Tensor::zeros(&ctx, &[k], DType::U32).expect("idx");
        let t_scores = Tensor::zeros(&ctx, &[k], DType::F32).expect("scores");

        let pass = ctx.begin().expect("pass");
        moe_router_topk(&ctx, &pass, &t_logits, &t_idx, &t_scores, renorm)
            .expect("router");
        pass.commit_wait().expect("commit");

        let (exp_idx, exp_scores) = ref_router(&logits, k, renorm);
        assert_eq!(t_idx.to_u32().expect("idx"), exp_idx, "E={e} k={k}");
        cpu_ref::assert_close(
            &t_scores.to_f32().expect("scores"),
            &exp_scores,
            1e-5,
            1e-5,
        );
    }
}

/// Per-row combine of the grouped prefill path: rows draw from arbitrary
/// slots (shared and repeated across rows) with distinct scores.
#[test]
fn combine_rows_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(41);
    let (s, m, h, k) = (11, 4, 64, 3);
    let ed = random_vec(&mut rng, s * h, -1.0, 1.0);
    let slots: Vec<u32> = (0..m * k).map(|_| rng.gen_range(0..s as u32)).collect();
    let scores = random_vec(&mut rng, m * k, 0.0, 1.0);

    let t_ed = Tensor::from_f32_as_bf16(&ctx, &ed, &[s, h]).expect("ed");
    let t_slots =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&slots), &[m, k], DType::U32)
            .expect("slots");
    let t_scores = Tensor::from_f32(&ctx, &scores, &[m, k]).expect("scores");
    let t_out = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out");

    let pass = ctx.begin().expect("pass");
    moe_combine_rows(&ctx, &pass, &t_ed, &t_slots, &t_scores, &t_out, k)
        .expect("combine rows");
    pass.commit_wait().expect("commit");

    let red = cpu_ref::round_bf16(&ed);
    let mut expected = vec![0.0f32; m * h];
    for row in 0..m {
        for kk in 0..k {
            let slot = slots[row * k + kk] as usize;
            let sc = scores[row * k + kk];
            for c in 0..h {
                expected[row * h + c] += sc * red[slot * h + c];
            }
        }
    }
    cpu_ref::assert_close(&t_out.to_f32().expect("read"), &expected, 1e-2, 1e-2);
}

/// The prefill combine fused with the gated shared-expert add reproduces
/// `moe_combine_rows` followed by `moe_row_gate_add` bit for bit at the
/// model's width and top-k (slots shared and repeated across rows, gate
/// logits on both sides of zero and in sigmoid's flat tails), and the CPU
/// definition within bf16 rounding.
#[test]
fn combine_rows_gate_add_matches_the_two_passes() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(43);
    let (m, h, k) = (37usize, 2560usize, 10usize);
    let s = m * k;
    let ed = random_vec(&mut rng, s * h, -1.0, 1.0);
    let slots: Vec<u32> = (0..m * k).map(|_| rng.gen_range(0..s as u32)).collect();
    let scores = random_vec(&mut rng, m * k, 0.0, 0.3);
    let shared = random_vec(&mut rng, m * h, -2.0, 2.0);
    let gate = random_vec(&mut rng, m, -12.0, 12.0);

    let t_ed = Tensor::from_f32_as_bf16(&ctx, &ed, &[s, h]).expect("ed");
    let t_slots =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&slots), &[m, k], DType::U32)
            .expect("slots");
    let t_scores = Tensor::from_f32(&ctx, &scores, &[m, k]).expect("scores");
    let t_shared = Tensor::from_f32_as_bf16(&ctx, &shared, &[m, h]).expect("shared");
    let t_gate = Tensor::from_f32_as_bf16(&ctx, &gate, &[m]).expect("gate");
    let two = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out");
    let fused = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out");

    let pass = ctx.begin().expect("pass");
    moe_combine_rows(&ctx, &pass, &t_ed, &t_slots, &t_scores, &two, k)
        .expect("combine");
    moe_row_gate_add(&ctx, &pass, &t_shared, &t_gate, &two).expect("gate add");
    moe_combine_rows_gate_add(
        &ctx, &pass, &t_ed, &t_slots, &t_scores, &t_shared, &t_gate, &fused, k,
    )
    .expect("fused");
    pass.commit_wait().expect("commit");

    let bits = |t: &Tensor| -> Vec<u32> {
        t.to_f32().expect("read").iter().map(|v| v.to_bits()).collect()
    };
    assert_eq!(bits(&fused), bits(&two), "fused combine differs from the two passes");

    let red = cpu_ref::round_bf16(&ed);
    let rsh = cpu_ref::round_bf16(&shared);
    let rg = cpu_ref::round_bf16(&gate);
    let mut expected = vec![0.0f32; m * h];
    for row in 0..m {
        let g = 1.0 / (1.0 + (-rg[row]).exp());
        for c in 0..h {
            let mut acc = 0.0f32;
            for kk in 0..k {
                let slot = slots[row * k + kk] as usize;
                acc += scores[row * k + kk] * red[slot * h + c];
            }
            expected[row * h + c] =
                cpu_ref::round_bf16(&[acc])[0] + g * rsh[row * h + c];
        }
    }
    cpu_ref::assert_close(&fused.to_f32().expect("read"), &expected, 2e-2, 2e-2);
}

/// Builds a random 4-bit stacked expert weight (`[e * n, k]`, gs 64 when
/// `gs` is 0) plus its exact dequantized f32 image.
fn random_quant_stack(
    ctx: &MetalContext,
    rng: &mut StdRng,
    rows: usize,
    k_in: usize,
    gs: usize,
) -> (QuantWeights, Vec<f32>) {
    let words = k_in / 8;
    let groups = k_in / gs;
    let codes: Vec<u32> = (0..rows * words).map(|_| rng.r#gen()).collect();
    let scales: Vec<f32> = (0..rows * groups)
        .map(|_| bf16::from_f32(rng.gen_range(0.01f32..0.4)).to_f32())
        .collect();
    let biases: Vec<f32> = (0..rows * groups)
        .map(|_| bf16::from_f32(rng.gen_range(-1.0f32..0.0)).to_f32())
        .collect();
    let dequant = cpu_ref::dequant_q4(&codes, &scales, &biases, rows, k_in, gs);
    let to_bf16 =
        |v: &[f32]| -> Vec<bf16> { v.iter().map(|&x| bf16::from_f32(x)).collect() };
    let w = QuantWeights {
        codes: Tensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&codes),
            &[rows, words],
            DType::U32,
        )
        .expect("codes"),
        scales: Tensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&to_bf16(&scales)),
            &[rows, groups],
            DType::BF16,
        )
        .expect("scales"),
        biases: Tensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&to_bf16(&biases)),
            &[rows, groups],
            DType::BF16,
        )
        .expect("biases"),
        group_size: gs,
        bits: 4,
        lora: None,
    };
    (w, dequant)
}

/// Per-row routings for the small-m GEMV edges. Every routing keeps a
/// row's top-k experts distinct (the router contract the kernel's
/// register bound relies on).
fn smallm_routing(
    rng: &mut StdRng,
    m: usize,
    top_k: usize,
    e: usize,
    mode: &str,
) -> Vec<u32> {
    assert!(top_k <= e);
    let mut indices = Vec::with_capacity(m * top_k);
    for _row in 0..m {
        match mode {
            // Union = top_k: every row routes to the same expert set, so
            // each union expert carries the full m rows (the register
            // accumulator edge) and all later pairs are duplicates.
            "all_dup" => indices.extend((0..top_k as u32).rev()),
            // Distinct random experts per row (partial shuffle).
            "random" => {
                let mut pool: Vec<u32> = (0..e as u32).collect();
                for k in 0..top_k {
                    let pick = rng.gen_range(k..e);
                    pool.swap(k, pick);
                }
                indices.extend(&pool[..top_k]);
            }
            // What a verify pass routes (docs/performance.md: a draft row
            // routes to 6 to 7 experts the rows before it did not): the
            // first row as "random", a later row 3 or 4 experts of the
            // earlier rows' and the rest new, in random slots.
            "draft" => {
                let seen: Vec<u32> = indices.clone();
                let shared =
                    if seen.is_empty() { 0 } else { 3 + indices.len() / top_k % 2 };
                let mut row: Vec<u32> = Vec::with_capacity(top_k);
                while row.len() < shared.min(top_k) {
                    let pick = seen[rng.gen_range(0..seen.len())];
                    if !row.contains(&pick) {
                        row.push(pick);
                    }
                }
                while row.len() < top_k {
                    let pick = rng.gen_range(0..e as u32);
                    if !row.contains(&pick) && !seen.contains(&pick) {
                        row.push(pick);
                    }
                }
                for k in 0..top_k {
                    let pick = rng.gen_range(k..top_k);
                    row.swap(k, pick);
                }
                indices.extend(&row);
            }
            other => panic!("unknown routing mode {other}"),
        }
    }
    indices
}

/// Checks small-M grouped GEMV across expert, row, K, group-size, and routing
/// boundaries using both per-token and per-pair activations.
#[test]
fn gemv_smallm_q4_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(61);
    // (E, n_per, K, m, top_k, x_per_pair, gs, routing)
    type Case = (usize, usize, usize, usize, usize, bool, usize, &'static str);
    let cases: &[Case] = &[
        // One-row walk (K > 512), r8 bucket, random skew.
        (8, 8, 576, 5, 2, false, 64, "random"),
        // All rows on one expert set: union = top_k, m rows per expert.
        (4, 8, 576, 8, 2, false, 64, "all_dup"),
        // Two-row walk (K <= 512), single expert, top_k = 1.
        (2, 64, 64, 5, 1, false, 64, "all_dup"),
        // r16 bucket at the register edge: m = 16 rows on every expert.
        (4, 16, 128, 16, 4, false, 64, "all_dup"),
        // r16 bucket, random routing, E > union.
        (16, 16, 128, 9, 8, false, 64, "random"),
        // r16 bucket on the K > 512 one-x-chunk-per-row-pair walk.
        (8, 8, 576, 12, 4, false, 64, "random"),
        // Down-projection shape: per-pair activations.
        (8, 16, 64, 4, 3, true, 64, "random"),
        // E == S with a wide union; N below the tile widths.
        (40, 4, 64, 5, 8, false, 64, "random"),
        // Odd N-per (one-row walk despite K <= 512: N % 4 != 0), gs 32.
        (3, 6, 96, 9, 2, false, 32, "random"),
        // Compact gate/up and down boundary shapes.
        (8, 64, 256, 6, 2, false, 64, "random"),
        (8, 256, 64, 6, 2, true, 64, "random"),
        // Smallest K the block walk supports.
        (4, 8, 32, 2, 2, false, 32, "random"),
    ];
    for &(e, n, k_in, m, top_k, x_per_pair, gs, mode) in cases {
        let s = m * top_k;
        let (w, dequant) = random_quant_stack(&ctx, &mut rng, e * n, k_in, gs);
        let indices = smallm_routing(&mut rng, m, top_k, e, mode);
        let x_rows = if x_per_pair { s } else { m };
        let x = random_vec(&mut rng, x_rows * k_in, -1.0, 1.0);

        let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[x_rows, k_in]).expect("x");
        let tidx = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&indices),
            &[m, top_k],
            DType::U32,
        )
        .expect("idx");
        let ty = Tensor::zeros(&ctx, &[s, n], DType::BF16).expect("y");
        let ty_em = Tensor::zeros(&ctx, &[s, n], DType::BF16).expect("y em");
        let umap =
            Tensor::zeros(&ctx, &[MOE_UNION_MAP_WORDS], DType::U32).expect("umap");

        let pass = ctx.begin().expect("pass");
        moe_gemv_smallm(&ctx, &pass, &w, n, &tx, &tidx, &ty, top_k, x_per_pair)
            .expect("smallm gemv");
        // The expert-major twin over the same routing must be
        // bit-identical: same per-row walk, grouping read from the map.
        moe_union_experts(&ctx, &pass, &tidx, &umap).expect("union map");
        moe_gemv_smallm_em_test(
            &ctx, &pass, &w, n, &tx, &umap, &ty_em, s, top_k, x_per_pair,
        )
        .expect("smallm gemv em");
        pass.commit_wait().expect("commit");

        let rx = cpu_ref::round_bf16(&x);
        let got = ty.to_f32().expect("read");
        let got_em = ty_em.to_f32().expect("read em");
        for (i, (a, b)) in got.iter().zip(&got_em).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "expert-major diverged from pair-major at {i} ({mode}, \
                     K={k_in}, n={n})"
            );
        }
        for (pair, &ei) in indices.iter().enumerate() {
            let x_row = if x_per_pair { pair } else { pair / top_k };
            let w_rows =
                &dequant[(ei as usize) * n * k_in..(ei as usize + 1) * n * k_in];
            let expected = cpu_ref::gemm_nt(
                &rx[x_row * k_in..(x_row + 1) * k_in],
                w_rows,
                1,
                k_in,
                n,
            );
            cpu_ref::assert_close(
                &got[pair * n..(pair + 1) * n],
                &expected,
                2e-2,
                2e-2,
            );
        }
    }
}

/// The register bound is a hard host-side error, not a truncation: m
/// above [`MOE_SMALLM_MAX_M`] must be rejected before any dispatch.
#[test]
fn smallm_fused_rejects_m_above_register_bound() {
    let ctx = MetalContext::new().expect("metal context");
    let (e, n, k_in, top_k) = (4usize, 16usize, 64usize, 2usize);
    let m = MOE_SMALLM_MAX_M + 1;
    let zeros_w = || QuantWeights {
        codes: Tensor::zeros(&ctx, &[e * n, k_in / 8], DType::U32).expect("codes"),
        scales: Tensor::zeros(&ctx, &[e * n, k_in / 64], DType::BF16).expect("scales"),
        biases: Tensor::zeros(&ctx, &[e * n, k_in / 64], DType::BF16).expect("biases"),
        group_size: 64,
        bits: 4,
        lora: None,
    };
    let (gate, up) = (zeros_w(), zeros_w());
    let tx = Tensor::zeros(&ctx, &[m, k_in], DType::BF16).expect("x");
    let tidx = Tensor::zeros(&ctx, &[m, top_k], DType::U32).expect("idx");
    let ty = Tensor::zeros(&ctx, &[m * top_k, n], DType::BF16).expect("y");
    let pass = ctx.begin().expect("pass");
    let err = moe_smallm_gate_up(&ctx, &pass, &gate, &up, n, &tx, &tidx, &ty, top_k)
        .expect_err("m above the register bound must be rejected");
    assert!(err.to_string().contains("registers"), "unexpected error: {err:#}");
}

/// Checks the GPU routing pipeline against a host reference across skew, ties,
/// empty experts, E > S, and every grouped-GEMM tile height.
#[test]
fn router_pipeline_matches_host() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(52);
    for (tile_m, (m, e, k, mode)) in [16usize, 32, 64]
        .into_iter()
        .flat_map(|t| {
            [
                (12usize, 8usize, 2usize, "random"),
                (7, 256, 8, "random"),
                (33, 8, 2, "all_to_one"),
                // A T64 scan in the T32 scratch view exercises the wider
                // Q8 prefill route, including skew and partial final tiles.
                (513, 16, 2, "all_to_one"),
                (5, 64, 4, "ties"),
                (3, 16, 8, "e_gt_s"),
                // The model's expert count: two experts per scan thread.
                (40, 512, 10, "random"),
            ]
            .into_iter()
            .map(move |case| (t, case))
        })
        .collect::<Vec<_>>()
    {
        let s_total = m * k;
        let mut logits = random_vec(&mut rng, m * e, -4.0, 4.0);
        match mode {
            "all_to_one" => {
                for row in 0..m {
                    logits[row * e + 3] = 20.0;
                }
            }
            "ties" => {
                // Whole rows of one constant: every expert ties, so
                // selection must be ids 0..k in order on both sides.
                for row in 0..m {
                    for x in &mut logits[row * e..(row + 1) * e] {
                        *x = 0.25;
                    }
                }
            }
            _ => {}
        }
        let t_logits =
            Tensor::from_f32_as_bf16(&ctx, &logits, &[m, e]).expect("logits");
        let t_idx = Tensor::zeros(&ctx, &[m, k], DType::U32).expect("idx");
        let t_scores = Tensor::zeros(&ctx, &[m, k], DType::F32).expect("scores");
        let t_counts = Tensor::zeros(&ctx, &[e], DType::U32).expect("counts");
        let t_cursors = Tensor::zeros(&ctx, &[e], DType::U32).expect("cursors");
        let t_offsets = Tensor::zeros(&ctx, &[e + 1], DType::U32).expect("offsets");
        let t_toffsets =
            Tensor::zeros(&ctx, &[e + 1], DType::U32).expect("tile offsets");
        let t_sorted = Tensor::zeros(&ctx, &[s_total], DType::U32).expect("sorted");
        let t_slot_of = Tensor::zeros(&ctx, &[m, k], DType::U32).expect("slot_of");
        let view_tile = if m == 513 { tile_m.min(32) } else { tile_m };
        let cap = s_total.div_ceil(view_tile) + e.min(s_total);
        let n_per = 128usize;
        let t_blocks =
            Tensor::zeros(&ctx, &[cap * (n_per / 64) * 4], DType::U32).expect("bl");

        let pass = ctx.begin().expect("pass");
        moe_router_topk_rows(&ctx, &pass, &t_logits, &t_idx, &t_scores, true)
            .expect("topk rows");
        fill_zero_u32(&ctx, &pass, &t_counts).expect("zero counts");
        fill_zero_u32(&ctx, &pass, &t_cursors).expect("zero cursors");
        moe_sort_slots(
            &ctx,
            &pass,
            &MoeSortBuffers {
                indices: &t_idx,
                counts: &t_counts,
                cursors: &t_cursors,
                offsets: &t_offsets,
                tile_offsets: &t_toffsets,
                ids_sorted: &t_sorted,
                slot_of: &t_slot_of,
            },
            e,
            k,
            tile_m,
        )
        .expect("sort");
        moe_build_blocks(
            &ctx,
            &pass,
            &t_offsets,
            &t_toffsets,
            &t_blocks,
            None,
            e,
            n_per,
            tile_m,
        )
        .expect("blocks");
        pass.commit_wait().expect("commit");

        let indices = t_idx.to_u32().expect("idx read");
        let scores = t_scores.to_f32().expect("scores read");
        let rounded = cpu_ref::round_bf16(&logits);
        for row in 0..m {
            let (ref_idx, ref_scores) =
                ref_router(&rounded[row * e..(row + 1) * e], k, true);
            assert_eq!(
                indices[row * k..(row + 1) * k],
                ref_idx[..],
                "row {row} indices diverge ({mode})"
            );
            for j in 0..k {
                assert!(
                    (scores[row * k + j] - ref_scores[j]).abs() < 1e-5,
                    "row {row} score {j} ({mode})"
                );
            }
        }

        // Counting sort invariants: offsets are the exclusive prefix of
        // the per-expert selection counts; slot_of is a bijection into
        // [0, S) landing inside the owning expert's range.
        let offsets = t_offsets.to_u32().expect("offsets read");
        let toffsets = t_toffsets.to_u32().expect("toffsets read");
        let sorted = t_sorted.to_u32().expect("sorted read");
        let slot_of = t_slot_of.to_u32().expect("slot_of read");
        let mut ref_counts = vec![0u32; e];
        for &ei in &indices {
            ref_counts[ei as usize] += 1;
        }
        let mut acc = 0u32;
        let mut tacc = 0u32;
        for ei in 0..e {
            assert_eq!(offsets[ei], acc, "offset {ei} ({mode}, T={tile_m})");
            assert_eq!(toffsets[ei], tacc, "tile offset {ei} ({mode}, T={tile_m})");
            acc += ref_counts[ei];
            tacc += ref_counts[ei].div_ceil(tile_m as u32);
        }
        assert_eq!(offsets[e], acc);
        assert_eq!(toffsets[e], tacc);
        let mut seen = vec![false; s_total];
        for row in 0..m {
            for j in 0..k {
                let slot = slot_of[row * k + j] as usize;
                assert!(!seen[slot], "slot {slot} reused ({mode})");
                seen[slot] = true;
                let ei = indices[row * k + j] as usize;
                assert!(
                    (offsets[ei]..offsets[ei + 1]).contains(&(slot as u32)),
                    "slot {slot} outside expert {ei} range ({mode})"
                );
                assert_eq!(sorted[slot], row as u32, "ids_sorted[{slot}] ({mode})");
            }
        }

        // Block map: each expert's tiles cover its rows exactly at height
        // `tile_m`, with m_end at the expert boundary; slots past the
        // real tile count hold the sentinel.
        let blocks = t_blocks.to_u32().expect("blocks read");
        let n_tiles = n_per / 64;
        let total_tiles = toffsets[e] as usize;
        assert!(total_tiles <= s_total.div_ceil(tile_m) + e.min(s_total));
        for t_i in 0..cap {
            for n_i in 0..n_tiles {
                let b = &blocks[(t_i * n_tiles + n_i) * 4..][..4];
                if t_i >= total_tiles {
                    assert_eq!(
                        b,
                        [0, 0, 0, 0],
                        "sentinel expected ({mode}, T={tile_m})"
                    );
                    continue;
                }
                let ei = (0..e)
                    .find(|&x| {
                        toffsets[x] <= t_i as u32 && (t_i as u32) < toffsets[x + 1]
                    })
                    .expect("tile owner");
                let tile_in_e = t_i as u32 - toffsets[ei];
                assert_eq!(
                    b,
                    [
                        offsets[ei] + tile_in_e * tile_m as u32,
                        (ei * n_per) as u32 + (n_i as u32) * 64,
                        (n_i as u32) * 64,
                        offsets[ei + 1],
                    ],
                    "block ({t_i},{n_i}) ({mode}, T={tile_m})"
                );
            }
        }
    }
}

/// Dispatches the reference router kernels (the repeated-argmax versions in
/// tests/metal/moe_test.metal): F32 `[E]` or BF16 `[m, E]` logits.
fn router_ref(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    indices: &Tensor,
    scores: &Tensor,
    renorm: bool,
) -> Result<()> {
    let rows = logits.shape().len() == 2;
    let (m, e) =
        if rows { (logits.shape()[0], logits.shape()[1]) } else { (1, logits.numel()) };
    let k = indices.numel() / m;
    let tg = e.clamp(32, 256).next_multiple_of(32);
    let name = if rows { "moe_router_topk_rows_ref" } else { "moe_router_topk_ref" };
    let pipeline = ctx.pipeline(name, TEST_SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[logits.binding(), indices.binding(), scores.binding()],
        &[&u32_bytes(e), &u32_bytes(k), &u32_bytes(renorm as usize)],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (tg, 1, 1) },
    )
}

/// Router logits of one style: dense random values, values on a coarse grid
/// (many exact ties, including ties for the last selected slot), or random
/// values with a third of the entries at -inf (more -inf than open slots for
/// the small shapes, so -inf entries get selected in id order). Entry 0 is
/// always finite so the renormalized softmax has a finite maximum.
fn router_logits(rng: &mut StdRng, n: usize, style: &str) -> Vec<f32> {
    let mut v: Vec<f32> = match style {
        "random" => random_vec(rng, n, -4.0, 4.0),
        "ties" => (0..n).map(|_| rng.gen_range(-6i32..=6) as f32 * 0.5).collect(),
        "neg_inf" => (0..n)
            .map(|_| {
                if rng.gen_range(0..3) == 0 {
                    f32::NEG_INFINITY
                } else {
                    rng.gen_range(-4.0..4.0)
                }
            })
            .collect(),
        other => panic!("unknown logits style {other}"),
    };
    if !v[0].is_finite() {
        v[0] = 0.5;
    }
    v
}

/// The register-selection router kernels against the repeated-argmax
/// reference they replaced: bit-identical indices and scores (both the
/// renormalized and the full-softmax path) over random inputs, exact ties
/// (lowest expert id wins, on every rank) and -inf logits, for every
/// instantiation (E <= 256, 512, 1024) and both the F32 vector and the
/// BF16 row kernels.
#[test]
fn router_topk_is_bit_identical_to_reference() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(77);
    let trials = 12;
    for (e, k) in
        [(512usize, 10usize), (256, 8), (1024, 16), (33, 4), (8, 2), (64, 16), (300, 7)]
    {
        for renorm in [true, false] {
            for style in ["random", "ties", "neg_inf"] {
                // F32 vector kernel, one dispatch pair per trial.
                let mut cases = Vec::new();
                let pass = ctx.begin().expect("pass");
                for _ in 0..trials {
                    let logits = router_logits(&mut rng, e, style);
                    let t = Tensor::from_f32(&ctx, &logits, &[e]).expect("logits");
                    let mk = || {
                        (
                            Tensor::zeros(&ctx, &[k], DType::U32).expect("idx"),
                            Tensor::zeros(&ctx, &[k], DType::F32).expect("scores"),
                        )
                    };
                    let (ri, rs) = mk();
                    let (ni, ns) = mk();
                    router_ref(&ctx, &pass, &t, &ri, &rs, renorm).expect("ref");
                    moe_router_topk(&ctx, &pass, &t, &ni, &ns, renorm).expect("new");
                    // `t` must outlive the commit: a dropped buffer can be
                    // reused (and written) while the pass still reads it.
                    cases.push((t, ri, rs, ni, ns));
                }
                pass.commit_wait().expect("commit");
                for (trial, (_t, ri, rs, ni, ns)) in cases.iter().enumerate() {
                    let tag =
                        format!("E={e} k={k} renorm={renorm} {style} trial {trial}");
                    assert_eq!(
                        ni.to_u32().expect("idx"),
                        ri.to_u32().expect("idx"),
                        "indices {tag}"
                    );
                    let bits = |t: &Tensor| -> Vec<u32> {
                        t.to_f32()
                            .expect("scores")
                            .iter()
                            .map(|x| x.to_bits())
                            .collect()
                    };
                    assert_eq!(bits(ns), bits(rs), "scores {tag}");
                }

                // BF16 row kernel, m rows per dispatch.
                let m = 3;
                let mut cases = Vec::new();
                let pass = ctx.begin().expect("pass");
                for _ in 0..trials {
                    let logits = router_logits(&mut rng, m * e, style);
                    let t = Tensor::from_f32_as_bf16(&ctx, &logits, &[m, e])
                        .expect("logits");
                    let mk = || {
                        (
                            Tensor::zeros(&ctx, &[m, k], DType::U32).expect("idx"),
                            Tensor::zeros(&ctx, &[m, k], DType::F32).expect("scores"),
                        )
                    };
                    let (ri, rs) = mk();
                    let (ni, ns) = mk();
                    router_ref(&ctx, &pass, &t, &ri, &rs, renorm).expect("ref rows");
                    moe_router_topk_rows(&ctx, &pass, &t, &ni, &ns, renorm)
                        .expect("new rows");
                    cases.push((t, ri, rs, ni, ns));
                }
                pass.commit_wait().expect("commit");
                for (trial, (_t, ri, rs, ni, ns)) in cases.iter().enumerate() {
                    let tag = format!(
                        "rows E={e} k={k} renorm={renorm} {style} trial {trial}"
                    );
                    assert_eq!(
                        ni.to_u32().expect("idx"),
                        ri.to_u32().expect("idx"),
                        "indices {tag}"
                    );
                    let bits = |t: &Tensor| -> Vec<u32> {
                        t.to_f32()
                            .expect("scores")
                            .iter()
                            .map(|x| x.to_bits())
                            .collect()
                    };
                    assert_eq!(bits(ns), bits(rs), "scores {tag}");
                }
            }
        }
    }
}

/// Kernel-level timing of the router top-k at the model's shape (E = 512,
/// K = 10, renormalized) against the reference kernel, on a concurrent pass
/// with a level barrier after every dispatch (the graph's shape: the
/// selection gates the expert gathers). Prints µs per dispatch; run with
/// `cargo test --release -- --ignored --nocapture router_topk_timing`.
#[test]
#[ignore = "timing only"]
fn router_topk_timing() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(78);
    let (e, k) = (512usize, 10usize);
    let iters = 512;
    let time = |name: &str, f: &dyn Fn(&ComputePass<'_>)| {
        let mut best = f64::MAX;
        for _ in 0..3 {
            let pass = ctx.begin_concurrent().expect("pass");
            for _ in 0..iters {
                f(&pass);
            }
            let start = std::time::Instant::now();
            pass.commit_wait().expect("commit");
            best = best.min(start.elapsed().as_secs_f64() * 1e6 / iters as f64);
        }
        eprintln!("{name}: {best:.2} us per dispatch (best of 3)");
    };
    let logits = random_vec(&mut rng, e, -4.0, 4.0);
    let t = Tensor::from_f32(&ctx, &logits, &[e]).expect("logits");
    let idx = Tensor::zeros(&ctx, &[k], DType::U32).expect("idx");
    let sc = Tensor::zeros(&ctx, &[k], DType::F32).expect("scores");
    for renorm in [true, false] {
        time(&format!("reference f32 [E] renorm={renorm}"), &|pass| {
            router_ref(&ctx, pass, &t, &idx, &sc, renorm).unwrap();
            pass.level_barrier(&[&idx, &sc]).unwrap();
        });
        time(&format!("register  f32 [E] renorm={renorm}"), &|pass| {
            moe_router_topk(&ctx, pass, &t, &idx, &sc, renorm).unwrap();
            pass.level_barrier(&[&idx, &sc]).unwrap();
        });
    }
    for m in [1usize, 3] {
        let logits = random_vec(&mut rng, m * e, -4.0, 4.0);
        let t = Tensor::from_f32_as_bf16(&ctx, &logits, &[m, e]).expect("logits");
        let idx = Tensor::zeros(&ctx, &[m, k], DType::U32).expect("idx");
        let sc = Tensor::zeros(&ctx, &[m, k], DType::F32).expect("scores");
        time(&format!("reference bf16 rows m={m}"), &|pass| {
            router_ref(&ctx, pass, &t, &idx, &sc, true).unwrap();
            pass.level_barrier(&[&idx, &sc]).unwrap();
        });
        time(&format!("register  bf16 rows m={m}"), &|pass| {
            moe_router_topk_rows(&ctx, pass, &t, &idx, &sc, true).unwrap();
            pass.level_barrier(&[&idx, &sc]).unwrap();
        });
    }
    // The floor: a trivial one-threadgroup dispatch plus the level barrier.
    time("floor (fill_zero_u32 [K] + barrier)", &|pass| {
        fill_zero_u32(&ctx, pass, &idx).unwrap();
        pass.level_barrier(&[&idx]).unwrap();
    });
}

/// A random 4-bit stacked expert weight (`[rows, k_in]`, group size `gs`)
/// without the dequantized image (`random_quant_stack` keeps one; at the
/// model's expert shapes that would be gigabytes).
fn random_q4_stack(
    ctx: &MetalContext,
    rng: &mut StdRng,
    rows: usize,
    k_in: usize,
    gs: usize,
) -> QuantWeights {
    let words = k_in / 8;
    let groups = k_in / gs;
    let mut codes = vec![0u32; rows * words];
    rng.fill(&mut codes[..]);
    let scales: Vec<bf16> = (0..rows * groups)
        .map(|_| bf16::from_f32(rng.gen_range(0.01f32..0.4)))
        .collect();
    let biases: Vec<bf16> = (0..rows * groups)
        .map(|_| bf16::from_f32(rng.gen_range(-1.0f32..0.0)))
        .collect();
    let upload = |v: &[u8], shape: &[usize], dtype| {
        Tensor::from_bytes(ctx, v, shape, dtype).expect("weight upload")
    };
    QuantWeights {
        codes: upload(bytemuck::cast_slice(&codes), &[rows, words], DType::U32),
        scales: upload(bytemuck::cast_slice(&scales), &[rows, groups], DType::BF16),
        biases: upload(bytemuck::cast_slice(&biases), &[rows, groups], DType::BF16),
        group_size: gs,
        bits: 4,
        lora: None,
    }
}

/// The inputs one small-m layer step reads: routed pairs, activations, scores
/// and the shared expert's output and gate logits.
struct SmallmInputs {
    x: Tensor,
    indices: Tensor,
    scores: Tensor,
    shared_out: Tensor,
    shared_gate: Tensor,
}

#[allow(clippy::too_many_arguments)]
fn smallm_inputs(
    ctx: &MetalContext,
    rng: &mut StdRng,
    e: usize,
    k_in: usize,
    h: usize,
    m: usize,
    top_k: usize,
    mode: &str,
) -> SmallmInputs {
    let routing = smallm_routing(rng, m, top_k, e, mode);
    SmallmInputs {
        x: Tensor::from_f32_as_bf16(
            ctx,
            &random_vec(rng, m * k_in, -1.0, 1.0),
            &[m, k_in],
        )
        .expect("x"),
        indices: Tensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&routing),
            &[m, top_k],
            DType::U32,
        )
        .expect("indices"),
        scores: Tensor::from_f32(
            ctx,
            &random_vec(rng, m * top_k, 0.0, 1.0),
            &[m, top_k],
        )
        .expect("scores"),
        shared_out: Tensor::from_f32_as_bf16(
            ctx,
            &random_vec(rng, m * h, -2.0, 2.0),
            &[m, h],
        )
        .expect("shared_out"),
        shared_gate: Tensor::from_f32_as_bf16(
            ctx,
            &random_vec(rng, m, -3.0, 3.0),
            &[m],
        )
        .expect("shared_gate"),
    }
}

/// Scratch of the reference small-m chain.
struct SmallmChainScratch {
    umap: Tensor,
    eg: Tensor,
    eu: Tensor,
    ea: Tensor,
    ed: Tensor,
    slots_iota: Tensor,
}

impl SmallmChainScratch {
    fn new(
        ctx: &MetalContext,
        s: usize,
        inter: usize,
        h: usize,
        m: usize,
        top_k: usize,
    ) -> Self {
        let iota: Vec<u32> = (0..s as u32).collect();
        Self {
            umap: Tensor::zeros(ctx, &[MOE_UNION_MAP_WORDS], DType::U32).expect("umap"),
            eg: Tensor::zeros(ctx, &[s, inter], DType::BF16).expect("eg"),
            eu: Tensor::zeros(ctx, &[s, inter], DType::BF16).expect("eu"),
            ea: Tensor::zeros(ctx, &[s, inter], DType::BF16).expect("ea"),
            ed: Tensor::zeros(ctx, &[s, h], DType::BF16).expect("ed"),
            slots_iota: Tensor::from_bytes(
                ctx,
                bytemuck::cast_slice(&iota),
                &[m, top_k],
                DType::U32,
            )
            .expect("iota"),
        }
    }
}

/// The reference small-m expert chain (what `prefill_moe` ran before the
/// fusion): union map, expert-major gate and up GEMVs, `silu_mul`, expert-
/// major down GEMV over the per-pair activations, `moe_combine_rows` in pair
/// order, `moe_row_gate_add` of the shared expert. Level barriers between
/// dependent stages as the production graph had them.
#[allow(clippy::too_many_arguments)]
fn smallm_reference_chain(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    (gate, up, down): (&QuantWeights, &QuantWeights, &QuantWeights),
    inter: usize,
    h: usize,
    inp: &SmallmInputs,
    sc: &SmallmChainScratch,
    out: &Tensor,
    top_k: usize,
) -> Result<()> {
    let s = inp.indices.numel();
    moe_union_experts(ctx, pass, &inp.indices, &sc.umap)?;
    pass.level_barrier(&[&sc.umap])?;
    moe_gemv_smallm_em_test(
        ctx, pass, gate, inter, &inp.x, &sc.umap, &sc.eg, s, top_k, false,
    )?;
    moe_gemv_smallm_em_test(
        ctx, pass, up, inter, &inp.x, &sc.umap, &sc.eu, s, top_k, false,
    )?;
    pass.level_barrier(&[&sc.eg, &sc.eu])?;
    silu_mul_bf16(ctx, pass, &sc.eg, &sc.eu, &sc.ea)?;
    pass.level_barrier(&[&sc.ea])?;
    moe_gemv_smallm_em_test(
        ctx, pass, down, h, &sc.ea, &sc.umap, &sc.ed, s, top_k, true,
    )?;
    pass.level_barrier(&[&sc.ed])?;
    moe_combine_rows(ctx, pass, &sc.ed, &sc.slots_iota, &inp.scores, out, top_k)?;
    pass.level_barrier(&[out])?;
    moe_row_gate_add(ctx, pass, &inp.shared_out, &inp.shared_gate, out)?;
    pass.level_barrier(&[out])
}

/// The fused small-m pair as `prefill_moe` dispatches it.
#[allow(clippy::too_many_arguments)]
fn smallm_fused_chain(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    (gate, up, down): (&QuantWeights, &QuantWeights, &QuantWeights),
    inter: usize,
    h: usize,
    inp: &SmallmInputs,
    ea: &Tensor,
    out: &Tensor,
    top_k: usize,
) -> Result<()> {
    moe_smallm_gate_up(ctx, pass, gate, up, inter, &inp.x, &inp.indices, ea, top_k)?;
    pass.level_barrier(&[ea])?;
    moe_smallm_down_combine(
        ctx,
        pass,
        down,
        h,
        ea,
        &inp.indices,
        &inp.scores,
        &inp.shared_out,
        &inp.shared_gate,
        out,
        top_k,
    )?;
    pass.level_barrier(&[out])
}

fn bits_of(t: &Tensor) -> Vec<u32> {
    t.to_f32().expect("read").iter().map(|x| x.to_bits()).collect()
}

/// The fused small-m kernels against the reference chain: `ea` (gate + up +
/// SwiGLU) and `out` (down + combine + gated shared add) bit-identical, at
/// the model's expert shapes (E reduced to 16) for every row tier (m <= 4 and
/// 5..=8, including full rows per expert), and at K <= 512 shapes for the
/// wide-walk instantiations, with per-row distinct random routings and
/// all-rows-same-experts routings.
#[test]
fn smallm_fused_kernels_match_reference_chain_bitwise() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(91);
    // (E, inter, K, H, gs, m, top_k, routing)
    type Case = (usize, usize, usize, usize, usize, usize, usize, &'static str);
    let cases: &[Case] = &[
        (16, 640, 2560, 2560, 64, 1, 10, "random"),
        (16, 640, 2560, 2560, 64, 3, 10, "random"),
        (16, 640, 2560, 2560, 64, 4, 10, "all_dup"),
        (16, 640, 2560, 2560, 64, 5, 10, "random"),
        (16, 640, 2560, 2560, 64, 8, 10, "all_dup"),
        (8, 64, 256, 128, 64, 3, 4, "random"),
        (8, 64, 256, 128, 64, 8, 1, "all_dup"),
        (8, 32, 64, 32, 32, 6, 8, "random"),
        // Non-power-of-two quant groups exercise the Vulkan division fallback
        // across wide-walk (K <= 512), mid-K (513..=1024), and large-K tiers.
        (8, 192, 192, 64, 96, 3, 4, "random"),
        (8, 576, 576, 64, 96, 3, 4, "random"),
        (8, 1152, 576, 64, 96, 3, 4, "random"),
    ];
    for &(e, inter, k_in, h, gs, m, top_k, mode) in cases {
        let s = m * top_k;
        let gate = random_q4_stack(&ctx, &mut rng, e * inter, k_in, gs);
        let up = random_q4_stack(&ctx, &mut rng, e * inter, k_in, gs);
        let down = random_q4_stack(&ctx, &mut rng, e * h, inter, gs);
        let inp = smallm_inputs(&ctx, &mut rng, e, k_in, h, m, top_k, mode);
        let sc = SmallmChainScratch::new(&ctx, s, inter, h, m, top_k);
        let out_ref = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out ref");
        let ea_new = Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("ea new");
        let out_new = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out new");

        let pass = ctx.begin().expect("pass");
        smallm_reference_chain(
            &ctx,
            &pass,
            (&gate, &up, &down),
            inter,
            h,
            &inp,
            &sc,
            &out_ref,
            top_k,
        )
        .expect("reference chain");
        smallm_fused_chain(
            &ctx,
            &pass,
            (&gate, &up, &down),
            inter,
            h,
            &inp,
            &ea_new,
            &out_new,
            top_k,
        )
        .expect("fused chain");
        pass.commit_wait().expect("commit");

        let tag = format!(
            "E={e} inter={inter} K={k_in} H={h} gs={gs} m={m} top_k={top_k} {mode}"
        );
        let (ea_r, ea_n) = (bits_of(&sc.ea), bits_of(&ea_new));
        let ea_diff = ea_r.iter().zip(&ea_n).filter(|(a, b)| a != b).count();
        assert_eq!(
            ea_diff,
            0,
            "gate+up+SwiGLU: {ea_diff} of {} elements differ ({tag})",
            ea_r.len()
        );
        let (o_r, o_n) = (bits_of(&out_ref), bits_of(&out_new));
        let o_diff = o_r.iter().zip(&o_n).filter(|(a, b)| a != b).count();
        assert_eq!(
            o_diff,
            0,
            "down+combine+shared: {o_diff} of {} elements differ ({tag})",
            o_r.len()
        );
    }
}

/// Dispatches a named fused down-combine instantiation (the `_p<PSG>` test
/// variants) with `psg` pair-parallel simdgroups per column group.
#[allow(clippy::too_many_arguments)]
fn down_combine_named(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    name: &'static str,
    psg: usize,
    w: &QuantWeights,
    h: usize,
    inp: &SmallmInputs,
    ea: &Tensor,
    out: &Tensor,
    top_k: usize,
) -> Result<()> {
    let (k_in, m) = (w.in_features(), inp.shared_gate.numel());
    let pipeline = ctx.pipeline(name, TEST_SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            ea.binding(),
            inp.indices.binding(),
            inp.scores.binding(),
            inp.shared_out.binding(),
            inp.shared_gate.binding(),
            out.binding(),
        ],
        &[&u32_bytes(k_in), &u32_bytes(w.group_size), &u32_bytes(h), &u32_bytes(top_k)],
        Grid::Threadgroups { groups: (h / 8, m, 1), threadgroup: (64 * psg, 1, 1) },
    )
}

/// Dispatches a named fused gate-up instantiation walking `2 * r4` rows per
/// threadgroup.
#[cfg(not(target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
fn gate_up_named(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    name: &'static str,
    r4: usize,
    gate: &QuantWeights,
    up: &QuantWeights,
    inter: usize,
    inp: &SmallmInputs,
    ea: &Tensor,
    top_k: usize,
) -> Result<()> {
    let (k_in, s) = (gate.in_features(), inp.indices.numel());
    let pipeline = ctx.pipeline(name, TEST_SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            gate.codes.binding(),
            gate.scales.binding(),
            gate.biases.binding(),
            up.codes.binding(),
            up.scales.binding(),
            up.biases.binding(),
            inp.x.binding(),
            inp.indices.binding(),
            ea.binding(),
        ],
        &[
            &u32_bytes(k_in),
            &u32_bytes(gate.group_size),
            &u32_bytes(inter),
            &u32_bytes(s),
            &u32_bytes(top_k),
        ],
        Grid::Threadgroups {
            groups: (inter / (2 * r4), s, 1),
            threadgroup: (64, 1, 1),
        },
    )
}

/// Kernel-level timing of the small-m expert path at the model's shape
/// (E = 512, top_k = 10, inter = 640, H = 2560, gs 64) for m = 1 and 3 rows:
/// the reference chain (union map, two expert-major GEMVs, silu_mul, expert-
/// major down GEMV, combine, gated add: 7 dispatches, 6 levels) against the
/// fused pair (2 dispatches, 2 levels) and their halves, on a concurrent pass
/// with level barriers as the graph has them, cycling through 64 random
/// routings so the expert weights stream from DRAM. Prints µs per layer; run
/// with `cargo test --release -- --ignored --nocapture smallm_moe_timing`.
#[test]
#[ignore = "timing only"]
fn smallm_moe_timing() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(93);
    let (e, inter, k_in, h, gs, top_k) =
        (512usize, 640usize, 2560usize, 2560usize, 64usize, 10usize);
    let gate = random_q4_stack(&ctx, &mut rng, e * inter, k_in, gs);
    let up = random_q4_stack(&ctx, &mut rng, e * inter, k_in, gs);
    let down = random_q4_stack(&ctx, &mut rng, e * h, inter, gs);
    let routings = 64;
    let iters = 256;
    for m in [1usize, 3] {
        let s = m * top_k;
        let inputs: Vec<SmallmInputs> = (0..routings)
            .map(|_| smallm_inputs(&ctx, &mut rng, e, k_in, h, m, top_k, "random"))
            .collect();
        let sc = SmallmChainScratch::new(&ctx, s, inter, h, m, top_k);
        let ea = Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("ea");
        let out = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out");
        let time = |name: &str, f: &dyn Fn(&ComputePass<'_>, &SmallmInputs)| {
            let mut best = f64::MAX;
            for _ in 0..3 {
                let pass = ctx.begin_concurrent().expect("pass");
                for i in 0..iters {
                    f(&pass, &inputs[i % routings]);
                }
                let start = std::time::Instant::now();
                pass.commit_wait().expect("commit");
                best = best.min(start.elapsed().as_secs_f64() * 1e6 / iters as f64);
            }
            eprintln!("m={m} {name}: {best:.1} us per layer (best of 3)");
        };
        let w3 = (&gate, &up, &down);
        time("reference chain (7 dispatches)", &|pass, inp| {
            smallm_reference_chain(&ctx, pass, w3, inter, h, inp, &sc, &out, top_k)
                .unwrap();
        });
        time("fused pair (2 dispatches)", &|pass, inp| {
            smallm_fused_chain(&ctx, pass, w3, inter, h, inp, &ea, &out, top_k)
                .unwrap();
        });
        time("reference union + gate/up em + silu", &|pass, inp| {
            moe_union_experts(&ctx, pass, &inp.indices, &sc.umap).unwrap();
            pass.level_barrier(&[&sc.umap]).unwrap();
            moe_gemv_smallm_em_test(
                &ctx, pass, &gate, inter, &inp.x, &sc.umap, &sc.eg, s, top_k, false,
            )
            .unwrap();
            moe_gemv_smallm_em_test(
                &ctx, pass, &up, inter, &inp.x, &sc.umap, &sc.eu, s, top_k, false,
            )
            .unwrap();
            pass.level_barrier(&[&sc.eg, &sc.eu]).unwrap();
            silu_mul_bf16(&ctx, pass, &sc.eg, &sc.eu, &sc.ea).unwrap();
            pass.level_barrier(&[&sc.ea]).unwrap();
        });
        time("fused gate_up (production tier)", &|pass, inp| {
            moe_smallm_gate_up(
                &ctx,
                pass,
                &gate,
                &up,
                inter,
                &inp.x,
                &inp.indices,
                &ea,
                top_k,
            )
            .unwrap();
            pass.level_barrier(&[&ea]).unwrap();
        });
        // On Vulkan the two K > 512 tiers are one kernel (moe.comp).
        #[cfg(not(target_os = "linux"))]
        time("fused gate_up r8 (R4=2)", &|pass, inp| {
            gate_up_named(
                &ctx,
                pass,
                "moe_smallm_q4_gate_up_r8",
                2,
                &gate,
                &up,
                inter,
                inp,
                &ea,
                top_k,
            )
            .unwrap();
            pass.level_barrier(&[&ea]).unwrap();
        });
        time("reference down em + combine + gate_add", &|pass, inp| {
            moe_gemv_smallm_em_test(
                &ctx, pass, &down, h, &sc.ea, &sc.umap, &sc.ed, s, top_k, true,
            )
            .unwrap();
            pass.level_barrier(&[&sc.ed]).unwrap();
            moe_combine_rows(
                &ctx,
                pass,
                &sc.ed,
                &sc.slots_iota,
                &inp.scores,
                &out,
                top_k,
            )
            .unwrap();
            pass.level_barrier(&[&out]).unwrap();
            moe_row_gate_add(&ctx, pass, &inp.shared_out, &inp.shared_gate, &out)
                .unwrap();
            pass.level_barrier(&[&out]).unwrap();
        });
        time("fused down_combine (production PSG)", &|pass, inp| {
            moe_smallm_down_combine(
                &ctx,
                pass,
                &down,
                h,
                &ea,
                &inp.indices,
                &inp.scores,
                &inp.shared_out,
                &inp.shared_gate,
                &out,
                top_k,
            )
            .unwrap();
            pass.level_barrier(&[&out]).unwrap();
        });
        for (name, psg) in [
            ("moe_smallm_q4_down_combine_p1", 1usize),
            ("moe_smallm_q4_down_combine_p4", 4),
        ] {
            time(&format!("fused down_combine PSG={psg}"), &|pass, inp| {
                down_combine_named(
                    &ctx, pass, name, psg, &down, h, inp, &ea, &out, top_k,
                )
                .unwrap();
                pass.level_barrier(&[&out]).unwrap();
            });
        }
    }
}

/// The fused small-m pair and its halves as the verify pass of speculative
/// decode runs them (m = 3, and m = 1 for the one-row use), at the model's
/// shape, with the routings of `smallm_moe_timing` ("random": every row its
/// own experts, 30 streamed at m = 3) and of a verify pass ("draft": about 23
/// streamed, 7 pairs walk an expert a second row). Prints us per layer, best
/// of `LILY_SMALLM_PASSES` (5) passes of 256 layers over 64 routings. Run
/// with `--ignored --nocapture`.
#[test]
#[ignore = "timing only"]
fn smallm_verify_timing() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(93);
    let (e, inter, k_in, h, gs, top_k) =
        (512usize, 640usize, 2560usize, 2560usize, 64usize, 10usize);
    let gate = random_q4_stack(&ctx, &mut rng, e * inter, k_in, gs);
    let up = random_q4_stack(&ctx, &mut rng, e * inter, k_in, gs);
    let down = random_q4_stack(&ctx, &mut rng, e * h, inter, gs);
    let passes: usize = std::env::var("LILY_SMALLM_PASSES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let routings = 64;
    let iters = 256;
    for (m, mode) in [(1usize, "random"), (3, "random"), (3, "draft")] {
        let s = m * top_k;
        let inputs: Vec<SmallmInputs> = (0..routings)
            .map(|_| smallm_inputs(&ctx, &mut rng, e, k_in, h, m, top_k, mode))
            .collect();
        let ea = Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("ea");
        let out = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out");
        let time = |f: &dyn Fn(&ComputePass<'_>, &SmallmInputs)| {
            let mut best = f64::MAX;
            for _ in 0..passes {
                let pass = ctx.begin_concurrent().expect("pass");
                for i in 0..iters {
                    f(&pass, &inputs[i % routings]);
                }
                let start = std::time::Instant::now();
                pass.commit_wait().expect("commit");
                best = best.min(start.elapsed().as_secs_f64() * 1e6 / iters as f64);
            }
            best
        };
        let w3 = (&gate, &up, &down);
        let pair = time(&|pass, inp| {
            smallm_fused_chain(&ctx, pass, w3, inter, h, inp, &ea, &out, top_k)
                .unwrap();
        });
        let gate_up = time(&|pass, inp| {
            moe_smallm_gate_up(
                &ctx,
                pass,
                &gate,
                &up,
                inter,
                &inp.x,
                &inp.indices,
                &ea,
                top_k,
            )
            .unwrap();
            pass.level_barrier(&[&ea]).unwrap();
        });
        let down_combine = time(&|pass, inp| {
            moe_smallm_down_combine(
                &ctx,
                pass,
                &down,
                h,
                &ea,
                &inp.indices,
                &inp.scores,
                &inp.shared_out,
                &inp.shared_gate,
                &out,
                top_k,
            )
            .unwrap();
            pass.level_barrier(&[&out]).unwrap();
        });
        eprintln!(
            "smallm m={m} {mode}: pair {pair:.1} gate_up {gate_up:.1} down_combine \
             {down_combine:.1} us per layer (best of {passes})"
        );
    }
}

/// The decode expert gathers as decode runs them: per layer the gate/up
/// gather over 10 routed experts, a barrier, the down/combine gather, a
/// barrier, over 12 layers with their own 128-expert stacks (3.8 GB, so the
/// chain streams from memory). Prints microseconds per level and the weight
/// bandwidth for the pair chain and for each kernel alone, for every
/// `gate_up:down` kernel pair in `LILY_MOE_GATHER_KERNELS` (default the
/// shipped pair). Run with `--ignored --nocapture`.
#[test]
#[ignore = "timing only"]
fn moe_gather_chain_timing() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(91);
    let (e, inter, h, top_k, gs, layers) =
        (128usize, 640usize, 2560usize, 10usize, 64usize, 12usize);
    let stacks: Vec<(QuantWeights, QuantWeights, QuantWeights)> = (0..layers)
        .map(|_| {
            (
                random_q4_stack(&ctx, &mut rng, e * inter, h, gs),
                random_q4_stack(&ctx, &mut rng, e * inter, h, gs),
                random_q4_stack(&ctx, &mut rng, e * h, inter, gs),
            )
        })
        .collect();
    let inputs: Vec<SmallmInputs> = (0..layers)
        .map(|_| smallm_inputs(&ctx, &mut rng, e, h, h, 1, top_k, "random"))
        .collect();
    let x_in =
        Tensor::from_f32_as_bf16(&ctx, &random_vec(&mut rng, h, -1.0, 1.0), &[h])
            .expect("x");
    let act = Tensor::zeros(&ctx, &[top_k, inter], DType::BF16).expect("act");
    let out = Tensor::zeros(&ctx, &[h], DType::BF16).expect("out");
    let shared_gate = Tensor::zeros(&ctx, &[1], DType::F32).expect("gate");
    let pairs: Vec<(&'static str, &'static str)> =
        std::env::var("LILY_MOE_GATHER_KERNELS")
            .map(|v| {
                v.split(',')
                    .map(|pair| {
                        let (a, b) = pair.split_once(':').expect("gate_up:down");
                        (
                            &*Box::leak(a.to_string().into_boxed_str()),
                            &*Box::leak(b.to_string().into_boxed_str()),
                        )
                    })
                    .collect()
            })
            .unwrap_or_else(|_| {
                vec![("moe_gather_gemv_q4_gate_up", "moe_gather_gemv_q4_down_combine")]
            });
    // Walks of the 12 layers per timed pass (`LILY_MOE_GATHER_REPEAT`). On
    // Vulkan a pass's span is the host's and carries the submission's fixed
    // cost, some 130 us: 11 us per layer of one walk (an empty kernel on the
    // down gather's grid measured 11.3 us "per layer" so, 2026-11-10), which
    // four walks spread to under 3.
    let repeat = std::env::var("LILY_MOE_GATHER_REPEAT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(if cfg!(target_os = "linux") { 4usize } else { 1 });
    let modes = [("pair", true, true), ("gate_up", true, false), ("down", false, true)];
    let mut best = vec![[f64::INFINITY; 3]; pairs.len()];
    let warm = crate::kernels::qsa::tests::chain_warmup();
    let mut round = 0usize;
    loop {
        let timed = warm.elapsed() >= crate::kernels::qsa::tests::chain_warmup_ms();
        for k_pair in 0..pairs.len() {
            let which = (round + k_pair) % pairs.len();
            let (gname, dname) = pairs[which];
            for (m, &(_, run_gu, run_down)) in modes.iter().enumerate() {
                let pass = ctx.begin_concurrent().expect("pass");
                for ((gate, up, down), inp) in
                    stacks.iter().zip(&inputs).cycle().take(layers * repeat)
                {
                    if run_gu {
                        moe_gather_gemv_gate_up_named(
                            &ctx,
                            &pass,
                            gname,
                            gate,
                            up,
                            inter,
                            &x_in,
                            &inp.indices,
                            &act,
                        )
                        .unwrap();
                        pass.level_barrier(&[&act]).unwrap();
                    }
                    if run_down {
                        moe_gather_gemv_down_combine_named(
                            &ctx,
                            &pass,
                            dname,
                            down,
                            h,
                            &act,
                            &inp.indices,
                            &inp.scores,
                            Some((&inp.shared_out, &shared_gate)),
                            &out,
                        )
                        .unwrap();
                        pass.level_barrier(&[&out]).unwrap();
                    }
                }
                let done = pass.commit().expect("commit").wait_retain().expect("wait");
                let t = done.timing().expect("timing");
                if timed && round > 0 {
                    best[which][m] = best[which][m].min(
                        (t.gpu_end_secs - t.gpu_start_secs) / (layers * repeat) as f64,
                    );
                }
            }
        }
        if timed {
            round += 1;
            if round == 6 {
                break;
            }
        }
    }
    let q4_bytes =
        |rows: usize, k: usize| (rows * k / 2 + 2 * rows * k / gs * 2) as f64;
    let gu_bytes = 2.0 * top_k as f64 * q4_bytes(inter, h);
    let down_bytes = top_k as f64 * q4_bytes(h, inter);
    for ((gname, dname), b) in pairs.iter().zip(&best) {
        eprintln!(
            "{gname} + {dname}: pair {:.2} us per layer | gate_up alone {:.2} us ({:.0} GB/s) | down alone {:.2} us ({:.0} GB/s)",
            b[0] * 1e6,
            b[1] * 1e6,
            gu_bytes / b[1] / 1e9,
            b[2] * 1e6,
            down_bytes / b[2] / 1e9,
        );
    }
}

/// The shipped down gather (four simdgroups per row pair, alternate routed
/// slots each) reproduces the one-simdgroup form (`_sg1`, the ten slots in
/// one chain) bit for bit at the model's shape over several random
/// routings, with and without the shared expert.
#[test]
fn down_combine_variants_bit_identical() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(93);
    // On Vulkan the shipped kernel is a form of its own and Metal's is
    // `_sg4` (moe.comp). Include a non-power-of-two quant group (gs=96) to
    // cover the division fallback in both variants.
    let variants: &[&'static str] = if cfg!(target_os = "linux") {
        &["moe_gather_gemv_q4_down_combine", "moe_gather_gemv_q4_down_combine_sg4"]
    } else {
        &["moe_gather_gemv_q4_down_combine"]
    };
    let shared_gate = Tensor::from_f32(&ctx, &[0.3], &[1]).expect("gate");
    for &(e, inter, h, top_k, gs, trials) in &[
        (128usize, 640usize, 2560usize, 10usize, 64usize, 3usize),
        (8usize, 576usize, 128usize, 4usize, 96usize, 2usize),
    ] {
        let down = random_q4_stack(&ctx, &mut rng, e * h, inter, gs);
        for trial in 0..trials {
            let inp = smallm_inputs(&ctx, &mut rng, e, h, h, 1, top_k, "random");
            let act = Tensor::from_f32_as_bf16(
                &ctx,
                &random_vec(&mut rng, top_k * inter, -2.0, 2.0),
                &[top_k, inter],
            )
            .expect("act");
            let run = |name: &'static str, shared: bool| -> Vec<u8> {
                let out = Tensor::zeros(&ctx, &[h], DType::BF16).expect("out");
                let pass = ctx.begin_concurrent().expect("pass");
                moe_gather_gemv_down_combine_named(
                    &ctx,
                    &pass,
                    name,
                    &down,
                    h,
                    &act,
                    &inp.indices,
                    &inp.scores,
                    if shared { Some((&inp.shared_out, &shared_gate)) } else { None },
                    &out,
                )
                .expect("dispatch");
                pass.commit_wait().expect("commit");
                out.contents().to_vec()
            };
            for shared in [true, false] {
                let want = run("moe_gather_gemv_q4_down_combine_sg1", shared);
                for &name in variants {
                    let got = run(name, shared);
                    assert!(
                        got == want,
                        "gs={gs} trial {trial}, shared {shared}: {name} differs from the one-simdgroup form"
                    );
                }
            }
        }
    }
}

/// The prediction log's wider selection (`2 * top_k`, past the expert
/// kernels' `MAX_K`): its first `k` entries are the `k`-wide selection's
/// indices, in its order (the rounds do not depend on how many follow), and
/// the scores are descending. Without renormalisation the shared entries'
/// scores are the same probabilities bit for bit.
#[test]
fn router_topk_wider_selection_extends_the_narrow_one() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(78);
    let (e, k, wide) = (512usize, 10usize, 20usize);
    for renorm in [true, false] {
        for style in ["random", "ties", "neg_inf"] {
            let pass = ctx.begin().expect("pass");
            let logits = router_logits(&mut rng, e, style);
            let t = Tensor::from_f32(&ctx, &logits, &[e]).expect("logits");
            let rows = Tensor::from_f32_as_bf16(&ctx, &logits, &[1, e]).expect("rows");
            let mk = |n: usize| {
                (
                    Tensor::zeros(&ctx, &[n], DType::U32).expect("idx"),
                    Tensor::zeros(&ctx, &[n], DType::F32).expect("scores"),
                )
            };
            let (ni, ns) = mk(k);
            let (wi, ws) = mk(wide);
            let (rni, rns) = mk(k);
            let (rwi, rws) = mk(wide);
            moe_router_topk(&ctx, &pass, &t, &ni, &ns, renorm).expect("narrow");
            moe_router_topk(&ctx, &pass, &t, &wi, &ws, renorm).expect("wide");
            let r = |x: &Tensor| x.view(0, &[1, x.numel()]).expect("view");
            moe_router_topk_rows(&ctx, &pass, &rows, &r(&rni), &r(&rns), renorm)
                .expect("narrow rows");
            moe_router_topk_rows(&ctx, &pass, &rows, &r(&rwi), &r(&rws), renorm)
                .expect("wide rows");
            pass.commit_wait().expect("commit");
            for (tag, (n_idx, n_sc), (w_idx, w_sc)) in [
                ("vector", (&ni, &ns), (&wi, &ws)),
                ("rows", (&rni, &rns), (&rwi, &rws)),
            ] {
                let tag = format!("{tag} renorm={renorm} {style}");
                let (n_idx, w_idx) =
                    (n_idx.to_u32().expect("idx"), w_idx.to_u32().expect("idx"));
                assert_eq!(&w_idx[..k], &n_idx[..], "indices {tag}");
                let mut distinct = w_idx.clone();
                distinct.sort_unstable();
                distinct.dedup();
                assert_eq!(distinct.len(), wide, "distinct {tag}");
                let w_sc = w_sc.to_f32().expect("scores");
                assert!(w_sc.windows(2).all(|p| p[0] >= p[1]), "descending {tag}");
                if !renorm {
                    let n_sc = n_sc.to_f32().expect("scores");
                    let bits =
                        |s: &[f32]| s.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&w_sc[..k]), bits(&n_sc), "scores {tag}");
                }
            }
        }
    }
}

/// The Vulkan kernels lean on the order of the hardware's subgroup sum: a
/// pairwise tree over adjacent lanes, `((v0 + v1) + (v2 + v3)) + ..`. With
/// the lanes laid out for it one `subgroupAdd` reproduces the reference
/// kernels' strided-lane sums and shuffle trees (moe.comp); this pins the
/// order itself, on values whose sum depends on it.
#[cfg(target_os = "linux")]
#[test]
fn subgroup_add_is_a_pairwise_tree() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(5);
    let trials = 64usize;
    let v: Vec<f32> = (0..trials * 32)
        .map(|_| rng.gen_range(-1.0f32..1.0) * (1u32 << rng.gen_range(0..14)) as f32)
        .collect();
    let t = Tensor::from_f32(&ctx, &v, &[trials * 32]).expect("v");
    let out = Tensor::zeros(&ctx, &[trials], DType::F32).expect("out");
    let pass = ctx.begin().expect("pass");
    let pipeline = ctx
        .pipeline("moe_subgroup_add_probe", TEST_SOURCE, MslVersion::V3_1)
        .expect("pipeline");
    pass.dispatch_at(
        &pipeline,
        &[t.binding(), out.binding()],
        &[],
        Grid::Threadgroups { groups: (trials, 1, 1), threadgroup: (32, 1, 1) },
    )
    .expect("dispatch");
    pass.commit_wait().expect("commit");
    let got = out.to_f32().expect("read");
    let mut sequential_differs = 0;
    for (trial, lanes) in v.chunks(32).enumerate() {
        let mut level = lanes.to_vec();
        while level.len() > 1 {
            level = level.chunks(2).map(|p| p[0] + p[1]).collect();
        }
        assert_eq!(got[trial].to_bits(), level[0].to_bits(), "trial {trial}");
        let sequential = lanes.iter().fold(0.0f32, |a, x| a + x);
        sequential_differs += usize::from(sequential.to_bits() != level[0].to_bits());
    }
    assert!(sequential_differs > trials / 4, "the values do not tell the orders apart");
}

/// The shipped gate/up gather against the Metal kernel's form
/// (`moe_gather_gemv_q4_gate_up_ref`, which reads a group's scales and
/// biases where it uses them): bit-identical at the model's shape.
#[cfg(target_os = "linux")]
#[test]
fn gather_gate_up_matches_reference_form() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(97);
    for &(e, inter, h, top_k, gs, trials) in &[
        (32usize, 640usize, 2560usize, 10usize, 64usize, 3usize),
        // Non-power-of-two quant group covers the division fallback.
        (8usize, 192usize, 192usize, 4usize, 96usize, 2usize),
    ] {
        let gate = random_q4_stack(&ctx, &mut rng, e * inter, h, gs);
        let up = random_q4_stack(&ctx, &mut rng, e * inter, h, gs);
        for trial in 0..trials {
            let inp = smallm_inputs(&ctx, &mut rng, e, h, h, 1, top_k, "random");
            let x = Tensor::from_f32_as_bf16(
                &ctx,
                &random_vec(&mut rng, h, -2.0, 2.0),
                &[h],
            )
            .expect("x");
            let run = |name: &'static str| -> Vec<u8> {
                let act =
                    Tensor::zeros(&ctx, &[top_k, inter], DType::BF16).expect("act");
                let pass = ctx.begin_concurrent().expect("pass");
                moe_gather_gemv_gate_up_named(
                    &ctx,
                    &pass,
                    name,
                    &gate,
                    &up,
                    inter,
                    &x,
                    &inp.indices,
                    &act,
                )
                .expect("dispatch");
                pass.commit_wait().expect("commit");
                act.contents().to_vec()
            };
            let want = run("moe_gather_gemv_q4_gate_up_ref");
            let got = run("moe_gather_gemv_q4_gate_up");
            assert!(
                got == want,
                "gs={gs} trial {trial}: the gate/up gather differs from its reference form"
            );
        }
    }
}

/// Default Q4 dispatch (`moe_gather_gemv_gate_up` / `moe_gather_gemv_down_combine`,
/// which select the `_i8` kernels on `shaderInt8` Vulkan GPUs) against the
/// reference forms, including odd `inter`, non-multiple-of-16 `H`, and
/// non-power-of-two `gs`.
#[cfg(target_os = "linux")]
#[test]
fn gather_gemv_q4_default_dispatch_matches_reference() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(99);
    let shared_gate = Tensor::from_f32(&ctx, &[0.3], &[1]).expect("gate");
    for &(e, inter, gate_k, down_h, top_k, gs) in &[
        (16usize, 193usize, 256usize, 130usize, 4usize, 64usize),
        (8usize, 192usize, 192usize, 130usize, 4usize, 96usize),
        (32usize, 640usize, 2560usize, 2560usize, 8usize, 64usize),
    ] {
        let gate = random_q4_stack(&ctx, &mut rng, e * inter, gate_k, gs);
        let up = random_q4_stack(&ctx, &mut rng, e * inter, gate_k, gs);
        let inp = smallm_inputs(&ctx, &mut rng, e, down_h, down_h, 1, top_k, "random");
        let x = Tensor::from_f32_as_bf16(
            &ctx,
            &random_vec(&mut rng, gate_k, -2.0, 2.0),
            &[gate_k],
        )
        .expect("x");

        let act_ref =
            Tensor::zeros(&ctx, &[top_k, inter], DType::BF16).expect("act_ref");
        let act_got =
            Tensor::zeros(&ctx, &[top_k, inter], DType::BF16).expect("act_got");
        let pass = ctx.begin_concurrent().expect("pass");
        moe_gather_gemv_gate_up_named(
            &ctx,
            &pass,
            "moe_gather_gemv_q4_gate_up_ref",
            &gate,
            &up,
            inter,
            &x,
            &inp.indices,
            &act_ref,
        )
        .expect("ref gate_up");
        moe_gather_gemv_gate_up(
            &ctx,
            &pass,
            &gate,
            &up,
            inter,
            &x,
            &inp.indices,
            &act_got,
        )
        .expect("default gate_up");
        pass.commit_wait().expect("commit");
        cpu_ref::assert_close(
            &act_got.to_f32().expect("got"),
            &act_ref.to_f32().expect("ref"),
            2e-2,
            2e-2,
        );

        let down_k = inter - (inter % gs);
        let down = random_q4_stack(&ctx, &mut rng, e * down_h, down_k, gs);
        let d_act = Tensor::from_f32_as_bf16(
            &ctx,
            &random_vec(&mut rng, top_k * down_k, -2.0, 2.0),
            &[top_k, down_k],
        )
        .expect("d_act");
        for shared in [false, true] {
            let out_ref = Tensor::zeros(&ctx, &[down_h], DType::BF16).expect("out_ref");
            let out_got = Tensor::zeros(&ctx, &[down_h], DType::BF16).expect("out_got");
            let sh = if shared { Some((&inp.shared_out, &shared_gate)) } else { None };
            let pass = ctx.begin_concurrent().expect("pass");
            moe_gather_gemv_down_combine_named(
                &ctx,
                &pass,
                "moe_gather_gemv_q4_down_combine_sg1",
                &down,
                down_h,
                &d_act,
                &inp.indices,
                &inp.scores,
                sh,
                &out_ref,
            )
            .expect("ref down");
            moe_gather_gemv_down_combine(
                &ctx,
                &pass,
                &down,
                down_h,
                &d_act,
                &inp.indices,
                &inp.scores,
                sh,
                &out_got,
            )
            .expect("default down");
            pass.commit_wait().expect("commit");
            cpu_ref::assert_close(
                &out_got.to_f32().expect("got"),
                &out_ref.to_f32().expect("ref"),
                2e-2,
                2e-2,
            );
        }
    }
}

/// What a dispatch's grid costs by itself on this driver: a kernel whose
/// threads load one param and return (`moe_grid_probe`), over threadgroup
/// counts and sizes (`LILY_GRID_PROBE=AxBxT,..`), 256 dispatches with a
/// level barrier after each. Prints microseconds per dispatch (2026-11-10:
/// 2.1 for one threadgroup, 2.7 for the down gather's former 1280 x 128, 5.0
/// for 6400 x 32). Run with `--ignored --nocapture`.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn grid_spawn_timing() {
    let ctx = MetalContext::new().expect("metal context");
    let t = Tensor::zeros(&ctx, &[16], DType::U32).expect("t");
    let iters = 256;
    let grids: Vec<((usize, usize, usize), usize)> = std::env::var("LILY_GRID_PROBE")
        .map(|v| {
            v.split(',')
                .map(|g| {
                    let p: Vec<usize> =
                        g.split('x').map(|n| n.parse().expect("AxBxT")).collect();
                    ((p[0], p[1], 1), p[2])
                })
                .collect()
        })
        .unwrap_or_else(|_| {
            vec![
                ((1, 1, 1), 32),
                ((1280, 1, 1), 128),
                ((6400, 1, 1), 32),
                ((640, 10, 1), 32),
                ((160, 1, 1), 320),
                ((320, 3, 1), 320),
                ((320, 30, 1), 32),
            ]
        });
    let pipeline = ctx
        .pipeline("moe_grid_probe", TEST_SOURCE, MslVersion::V3_1)
        .expect("pipeline");
    for &(groups, tg) in &grids {
        let mut best = f64::MAX;
        for _ in 0..4 {
            let pass = ctx.begin_concurrent().expect("pass");
            for _ in 0..iters {
                pass.dispatch_at(
                    &pipeline,
                    &[t.binding()],
                    &[&u32_bytes(7)],
                    Grid::Threadgroups { groups, threadgroup: (tg, 1, 1) },
                )
                .unwrap();
                pass.level_barrier(&[&t]).unwrap();
            }
            let start = std::time::Instant::now();
            pass.commit_wait().expect("commit");
            best = best.min(start.elapsed().as_secs_f64() * 1e6 / iters as f64);
        }
        eprintln!(
            "{}x{} threadgroups of {tg}: {best:.2} us per dispatch",
            groups.0, groups.1
        );
    }
}

/// What a load costs a thread on this GPU: `moe_load_probe` runs, per
/// subgroup, a chain of 2048 trips that each load 16 bytes per lane in one
/// of several patterns (0 one streaming load; 1 four independent streaming
/// loads; 2 four loads each addressed by the one before; 3 one load of the
/// same cached bytes by every lane; 4 one load per lane from addresses 320
/// bytes apart; 5 no load; 6 four cached loads; 7 eight streaming loads),
/// over 1 to 4000 subgroups. Prints nanoseconds per trip of a chain.
/// 2026-11-10: a chain alone takes 190 ns a trip without a load, 400 with a
/// streaming one, and some 50 more for each further load, cached or not;
/// 400 subgroups run as fast as one; at 4000 the trips take six times as
/// long without loads (the cores run some 700 subgroups at once) and the
/// streaming patterns reach 560 GB/s, but a load whose lanes are 320 bytes
/// apart 2.5 us a trip against 0.8 for the cached one. Run with `--ignored
/// --nocapture`.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn load_latency_probe() {
    let ctx = MetalContext::new().expect("metal context");
    let span = 1usize << 16; // 16-byte elements per subgroup: 1 MB
    let max_sg = 4000usize;
    let buf = Tensor::zeros(&ctx, &[max_sg * span * 4], DType::U32).expect("buf");
    let out = Tensor::zeros(&ctx, &[max_sg * 4], DType::U32).expect("out");
    let pipeline = ctx
        .pipeline("moe_load_probe", TEST_SOURCE, MslVersion::V3_1)
        .expect("pipeline");
    for (groups, tg) in [(1usize, 32usize), (40, 32), (400, 32), (4000, 32)] {
        for mode in 0..8usize {
            let iters = 2048usize;
            let reps = 4;
            let mut best = f64::MAX;
            for _ in 0..4 {
                let pass = ctx.begin_concurrent().expect("pass");
                for _ in 0..reps {
                    pass.dispatch_at(
                        &pipeline,
                        &[buf.binding(), out.binding()],
                        &[&u32_bytes(mode), &u32_bytes(iters), &u32_bytes(span)],
                        Grid::Threadgroups {
                            groups: (groups, 1, 1),
                            threadgroup: (tg, 1, 1),
                        },
                    )
                    .unwrap();
                    pass.level_barrier(&[&out]).unwrap();
                }
                let start = std::time::Instant::now();
                pass.commit_wait().expect("commit");
                best = best.min(start.elapsed().as_secs_f64() / reps as f64);
            }
            eprintln!(
                "subgroups {:5} pattern {mode}: {:8.1} us, {:7.1} ns per trip",
                groups * tg / 32,
                best * 1e6,
                best * 1e9 / iters as f64,
            );
        }
    }
}

/// Fused small-M MoE down-combine + `hc_inject_bf16` epilogue (`m = 2..=4`)
/// matches standalone `moe_smallm_down_combine` followed by `hc_inject_bf16`
/// bit for bit across aligned and partial output tiles (`H = 256, 260`),
/// power-of-two and non-power-of-two group sizes (`GS = 64, 96`), and
/// near-cancellation residual values.
#[cfg(target_os = "linux")]
#[test]
fn moe_down_combine_hc_inject_matches_unfused_bits() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(0x6d6f_6568);
    let (e, g) = (16usize, 4usize);

    for &(inter, h, top_k, gs) in
        &[(640usize, 256usize, 10usize, 64usize), (576usize, 260usize, 4usize, 96usize)]
    {
        let down = random_q4_stack(&ctx, &mut rng, e * h, inter, gs);
        for m in [2usize, 3, 4] {
            let inp = smallm_inputs(&ctx, &mut rng, e, h, h, m, top_k, "random");
            let s = m * top_k;
            let ea = Tensor::from_f32_as_bf16(
                &ctx,
                &random_vec(&mut rng, s * inter, -1.5, 1.5),
                &[s, inter],
            )
            .expect("ea");
            let shared_out = Tensor::from_f32_as_bf16(
                &ctx,
                &random_vec(&mut rng, m * h, -1.5, 1.5),
                &[m, h],
            )
            .expect("shared_out");
            let shared_gate = Tensor::from_f32_as_bf16(
                &ctx,
                &random_vec(&mut rng, m, -1.0, 1.0),
                &[m],
            )
            .expect("shared_gate");
            let branch = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("branch");

            // First compute the standalone branch output so we can plant exact
            // near-cancellation values into `hyper` (sensitive to FMA vs split
            // multiply-add rounding) alongside random entries.
            let pass = ctx.begin().expect("pass");
            moe_smallm_down_combine(
                &ctx,
                &pass,
                &down,
                h,
                &ea,
                &inp.indices,
                &inp.scores,
                &shared_out,
                &shared_gate,
                &branch,
                top_k,
            )
            .expect("ref down");
            pass.commit_wait().expect("commit ref");

            let branch_f32 = branch.to_f32().expect("branch f32");
            let mut hv = random_vec(&mut rng, m * g * h, -2.0, 2.0);
            let iv = random_vec(&mut rng, m * g, -3.0, 3.0);
            for row in 0..m {
                for gg in 0..g {
                    let logit =
                        half::bf16::from_f32(iv[row * g + gg]).to_f32() / g as f32;
                    let w = 2.0f32 / (1.0 + (-logit).exp());
                    for col in 0..16.min(h) {
                        hv[(row * g + gg) * h + col] = -branch_f32[row * h + col] * w;
                    }
                }
            }
            let inj = Tensor::from_f32_as_bf16(&ctx, &iv, &[m, g]).expect("inj");
            let hyper_ref =
                Tensor::from_f32_as_bf16(&ctx, &hv, &[m, g * h]).expect("href");
            let hyper_got =
                Tensor::from_f32_as_bf16(&ctx, &hv, &[m, g * h]).expect("hgot");

            let pass = ctx.begin().expect("pass");
            crate::kernels::hc::hc_inject_bf16(
                &ctx, &pass, &hyper_ref, &branch, &inj, h, g,
            )
            .expect("ref inject");
            moe_smallm_down_combine_hc_inject(
                &ctx,
                &pass,
                &down,
                h,
                &ea,
                &inp.indices,
                &inp.scores,
                &shared_out,
                &shared_gate,
                &hyper_got,
                &inj,
                g,
                top_k,
            )
            .expect("fused down inject");
            pass.commit_wait().expect("commit");

            assert_eq!(
                hyper_got.contents(),
                hyper_ref.contents(),
                "moe_smallm_down_combine_hc_inject inter={inter} h={h} gs={gs} m={m} differed from unfused"
            );
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn router_verify_f32_matches_decode_bitwise() {
    let ctx = MetalContext::new().unwrap();
    for e in [256, 512, 1024] {
        check_router_verify_f32(&ctx, e);
    }
}

#[cfg(target_os = "linux")]
fn check_router_verify_f32(ctx: &MetalContext, e: usize) {
    let (m, k) = (6, 8);
    // Adjacent logits would tie if rounded to BF16 before top-k.
    let data: Vec<_> =
        (0..m * e).map(|i| 1.0 + ((i * 17) % 257) as f32 * 1e-5).collect();
    let logits = Tensor::from_f32(ctx, &data, &[m, e]).unwrap();
    let ids = Tensor::zeros(ctx, &[m, k], DType::U32).unwrap();
    let scores = Tensor::zeros(ctx, &[m, k], DType::F32).unwrap();
    let ref_ids = Tensor::zeros(ctx, &[m, k], DType::U32).unwrap();
    let ref_scores = Tensor::zeros(ctx, &[m, k], DType::F32).unwrap();
    let values: Vec<_> = (0..m * e).map(|i| i as f32 / (m * e) as f32).collect();
    let x = Tensor::from_f32_as_bf16(ctx, &values, &[m, e]).unwrap();
    let act = Tensor::zeros(ctx, &[m, e], DType::BF16).unwrap();
    let ref_act = Tensor::zeros(ctx, &[m, e], DType::BF16).unwrap();
    for fused in [false, true] {
        if fused && (e > 256 || ctx.max_workgroup_invocations() < 256) {
            continue;
        }
        for renorm in [true, false] {
            let pass = ctx.begin().unwrap();
            if fused {
                assert!(
                    moe_router_topk_rows_silu_fused(
                        ctx, &pass, &logits, &ids, &scores, &x, &x, &act, renorm,
                    )
                    .unwrap()
                );
            } else {
                moe_router_topk_rows(ctx, &pass, &logits, &ids, &scores, renorm)
                    .unwrap();
            }
            for r in 0..m {
                let row = |t: &Tensor, n| t.view(r * n, &[n]).unwrap();
                let (l, i, s) =
                    (row(&logits, e), row(&ref_ids, k), row(&ref_scores, k));
                if fused {
                    let xr = row(&x, e);
                    assert!(
                        moe_router_topk_silu_fused(
                            ctx,
                            &pass,
                            &l,
                            &i,
                            &s,
                            &xr,
                            &xr,
                            &row(&ref_act, e),
                            renorm,
                        )
                        .unwrap()
                    );
                } else {
                    moe_router_topk(ctx, &pass, &l, &i, &s, renorm).unwrap();
                }
            }
            pass.commit_wait().unwrap();
            assert_eq!(ids.contents(), ref_ids.contents());
            assert_eq!(scores.contents(), ref_scores.contents());
            if fused {
                assert!(act.contents() == ref_act.contents());
            }
        }
    }
}

/// Exercise the large-stack addresses on a small fixture without requiring
/// 12 GiB of GPU memory. The full Flash Next checkpoint also hits slots
/// above 4 GiB when the expert cache is sized from the M5 heap.
#[cfg(target_os = "linux")]
#[test]
fn large_stack_rows_match_the_reference_chain() {
    let ctx = MetalContext::new().expect("context");
    let mut rng = StdRng::seed_from_u64(0x514c);
    let (e, inter, h, gs, m, top_k) = (8, 576, 768, 96, 5, 4);
    let s = m * top_k;
    let gate = random_q4_stack(&ctx, &mut rng, e * inter, h, gs);
    let up = random_q4_stack(&ctx, &mut rng, e * inter, h, gs);
    let down = random_q4_stack(&ctx, &mut rng, e * h, inter, gs);
    let inp = smallm_inputs(&ctx, &mut rng, e, h, h, m, top_k, "random");
    let sc = SmallmChainScratch::new(&ctx, s, inter, h, m, top_k);
    let want = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();
    let ea = Tensor::zeros(&ctx, &[s, inter], DType::BF16).unwrap();
    let out = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();
    let pass = ctx.begin().unwrap();
    smallm_reference_chain(
        &ctx,
        &pass,
        (&gate, &up, &down),
        inter,
        h,
        &inp,
        &sc,
        &want,
        top_k,
    )
    .unwrap();
    let pipeline =
        ctx.pipeline("moe_smallm_q4_gate_up_large", SOURCE, MslVersion::V3_1).unwrap();
    pass.dispatch_at(
        &pipeline,
        &[
            gate.codes.binding(),
            gate.scales.binding(),
            gate.biases.binding(),
            up.codes.binding(),
            up.scales.binding(),
            up.biases.binding(),
            inp.x.binding(),
            inp.indices.binding(),
            ea.binding(),
        ],
        &[
            &u32_bytes(h),
            &u32_bytes(gs),
            &u32_bytes(inter),
            &u32_bytes(s),
            &u32_bytes(top_k),
        ],
        Grid::Threadgroups { groups: (inter / 2, s, 1), threadgroup: (32, 1, 1) },
    )
    .unwrap();
    pass.level_barrier(&[&ea]).unwrap();
    let pipeline = ctx
        .pipeline("moe_smallm_q4_down_combine_large", SOURCE, MslVersion::V3_1)
        .unwrap();
    pass.dispatch_at(
        &pipeline,
        &[
            down.codes.binding(),
            down.scales.binding(),
            down.biases.binding(),
            ea.binding(),
            inp.indices.binding(),
            inp.scores.binding(),
            inp.shared_out.binding(),
            inp.shared_gate.binding(),
            out.binding(),
        ],
        &[&u32_bytes(inter), &u32_bytes(gs), &u32_bytes(h), &u32_bytes(top_k)],
        Grid::Threadgroups {
            groups: (h.div_ceil(VULKAN_SMALLM_DOWN_ROWS), m, 1),
            threadgroup: (32 * top_k, 1, 1),
        },
    )
    .unwrap();
    pass.commit_wait().unwrap();
    assert_eq!(bits_of(&ea), bits_of(&sc.ea));
    assert_eq!(bits_of(&out), bits_of(&want));
}
#[cfg(target_os = "linux")]
struct GroupedBenchScratch {
    counts: Tensor,
    cursors: Tensor,
    offsets: Tensor,
    tile_offsets: Tensor,
    ids_sorted: Tensor,
    slot_of: Tensor,
    blocks_gu: Tensor,
    blocks_dn: Tensor,
    gx: Tensor,
    eg: Tensor,
    eu: Tensor,
    ea: Tensor,
    ed: Tensor,
    tile_capacity: usize,
    tile: crate::kernels::quant::MoeTile,
}

#[cfg(target_os = "linux")]
impl GroupedBenchScratch {
    fn new(
        ctx: &MetalContext,
        e: usize,
        m: usize,
        top_k: usize,
        inter: usize,
        h: usize,
    ) -> Self {
        let tile = crate::kernels::quant::MoeTile::T32Sg4;
        let s_total = m * top_k;
        let cap = s_total.div_ceil(tile.rows()) + e.min(s_total);
        Self {
            counts: Tensor::zeros(ctx, &[e], DType::U32).expect("counts"),
            cursors: Tensor::zeros(ctx, &[e], DType::U32).expect("cursors"),
            offsets: Tensor::zeros(ctx, &[e + 1], DType::U32).expect("offsets"),
            tile_offsets: Tensor::zeros(ctx, &[e + 1], DType::U32)
                .expect("tile_offsets"),
            ids_sorted: Tensor::zeros(ctx, &[s_total], DType::U32).expect("ids_sorted"),
            slot_of: Tensor::zeros(ctx, &[m, top_k], DType::U32).expect("slot_of"),
            blocks_gu: Tensor::zeros(ctx, &[cap * (inter / 64) * 4], DType::U32)
                .expect("blocks_gu"),
            blocks_dn: Tensor::zeros(ctx, &[cap * (h / 64) * 4], DType::U32)
                .expect("blocks_dn"),
            gx: Tensor::zeros(ctx, &[s_total, h], DType::BF16).expect("gx"),
            eg: Tensor::zeros(ctx, &[s_total, inter], DType::BF16).expect("eg"),
            eu: Tensor::zeros(ctx, &[s_total, inter], DType::BF16).expect("eu"),
            ea: Tensor::zeros(ctx, &[s_total, inter], DType::BF16).expect("ea"),
            ed: Tensor::zeros(ctx, &[s_total, h], DType::BF16).expect("ed"),
            tile_capacity: cap,
            tile,
        }
    }
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn encode_grouped_t32sg4(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    (gate, up, down): (&QuantWeights, &QuantWeights, &QuantWeights),
    e: usize,
    inter: usize,
    h: usize,
    top_k: usize,
    inp: &SmallmInputs,
    sc: &GroupedBenchScratch,
    out: &Tensor,
) -> Result<()> {
    fill_zero_u32(ctx, pass, &sc.counts)?;
    fill_zero_u32(ctx, pass, &sc.cursors)?;
    pass.level_barrier(&[&sc.counts, &sc.cursors])?;
    moe_sort_slots(
        ctx,
        pass,
        &MoeSortBuffers {
            indices: &inp.indices,
            counts: &sc.counts,
            cursors: &sc.cursors,
            offsets: &sc.offsets,
            tile_offsets: &sc.tile_offsets,
            ids_sorted: &sc.ids_sorted,
            slot_of: &sc.slot_of,
        },
        e,
        top_k,
        sc.tile.rows(),
    )?;
    pass.level_barrier(&[&sc.ids_sorted, &sc.offsets, &sc.tile_offsets, &sc.slot_of])?;
    crate::kernels::elementwise::gather_rows_bf16(
        ctx,
        pass,
        &inp.x,
        &sc.ids_sorted,
        &sc.gx,
    )?;
    moe_build_blocks(
        ctx,
        pass,
        &sc.offsets,
        &sc.tile_offsets,
        &sc.blocks_gu,
        None,
        e,
        inter,
        sc.tile.rows(),
    )?;
    moe_build_blocks(
        ctx,
        pass,
        &sc.offsets,
        &sc.tile_offsets,
        &sc.blocks_dn,
        None,
        e,
        h,
        sc.tile.rows(),
    )?;
    pass.level_barrier(&[&sc.gx, &sc.blocks_gu, &sc.blocks_dn])?;
    let nb_gu = sc.tile_capacity * (inter / 64);
    let nb_dn = sc.tile_capacity * (h / 64);
    crate::kernels::quant::gemm_q4_grouped_nt(
        ctx,
        pass,
        &sc.gx,
        gate,
        &sc.eg,
        &sc.blocks_gu,
        nb_gu,
        sc.tile,
    )?;
    crate::kernels::quant::gemm_q4_grouped_nt(
        ctx,
        pass,
        &sc.gx,
        up,
        &sc.eu,
        &sc.blocks_gu,
        nb_gu,
        sc.tile,
    )?;
    pass.level_barrier(&[&sc.eg, &sc.eu])?;
    silu_mul_bf16(ctx, pass, &sc.eg, &sc.eu, &sc.ea)?;
    pass.level_barrier(&[&sc.ea])?;
    crate::kernels::quant::gemm_q4_grouped_nt(
        ctx,
        pass,
        &sc.ea,
        down,
        &sc.ed,
        &sc.blocks_dn,
        nb_dn,
        sc.tile,
    )?;
    pass.level_barrier(&[&sc.ed])?;
    moe_combine_rows_gate_add(
        ctx,
        pass,
        &sc.ed,
        &sc.slot_of,
        &inp.scores,
        &inp.shared_out,
        &inp.shared_gate,
        out,
        top_k,
    )?;
    pass.level_barrier(&[out])
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn encode_chunked_smallm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    (gate, up, down): (&QuantWeights, &QuantWeights, &QuantWeights),
    inter: usize,
    h: usize,
    m: usize,
    top_k: usize,
    inp: &SmallmInputs,
    ea: &Tensor,
    out: &Tensor,
) -> Result<()> {
    moe_smallm_chunked(
        ctx,
        pass,
        gate,
        up,
        down,
        h,
        inter,
        &inp.x,
        &inp.indices,
        &inp.scores,
        ea,
        &inp.shared_out,
        &inp.shared_gate,
        out,
        m,
        top_k,
    )?;
    pass.level_barrier(&[out])
}

#[cfg(target_os = "linux")]
fn overlap2x_routing(rng: &mut StdRng, m: usize, top_k: usize, e: usize) -> Vec<u32> {
    let target_unique = (m * top_k).div_ceil(2).clamp(top_k, e);
    let mut experts: Vec<u32> = (0..e as u32).collect();
    for i in 0..target_unique {
        let j = rng.gen_range(i..e);
        experts.swap(i, j);
    }
    let experts = &experts[..target_unique];
    let mut out = Vec::with_capacity(m * top_k);
    for _ in 0..m {
        let mut row: Vec<u32> = experts.to_vec();
        for k in 0..top_k {
            let j = rng.gen_range(k..target_unique);
            row.swap(k, j);
        }
        out.extend(&row[..top_k]);
    }
    out
}

/// Chunked `moe_smallm_q4` execution (concurrent `gate_up` slices + one
/// barrier + concurrent `down_combine` slices) for `m = 9..=16` matches
/// single-row `m = 1` execution bit-for-bit and agrees with `Grouped(T32Sg4)`.
#[cfg(target_os = "linux")]
#[test]
fn moe_smallm_chunked_m9_to_m16_matches_single_row_bitwise() {
    let ctx = MetalContext::new().expect("context");
    let mut rng = StdRng::seed_from_u64(0x51a1_0016);
    let shapes =
        [(16usize, 2560usize, 768usize, 64usize, 10usize), (16, 128, 128, 32, 4)];
    for (e, h, inter, gs, top_k) in shapes {
        let gate = random_q4_stack(&ctx, &mut rng, e * inter, h, gs);
        let up = random_q4_stack(&ctx, &mut rng, e * inter, h, gs);
        let down = random_q4_stack(&ctx, &mut rng, e * h, inter, gs);
        let w3 = (&gate, &up, &down);

        // Predicate boundary checks.
        for m in 9..=16 {
            assert!(moe_smallm_chunked_supported(
                &gate, &up, &down, h, inter, m, top_k
            ));
        }
        assert!(!moe_smallm_chunked_supported(&gate, &up, &down, h, inter, 8, top_k));
        assert!(!moe_smallm_chunked_supported(&gate, &up, &down, h, inter, 17, top_k));
        assert!(!moe_smallm_chunked_supported(&gate, &up, &down, h, inter, 12, 0));
        assert!(!moe_smallm_chunked_supported(
            &gate,
            &up,
            &down,
            h,
            inter,
            12,
            MAX_K + 1
        ));
        assert!(!moe_smallm_chunked_supported(
            &gate,
            &up,
            &down,
            h,
            inter - 1,
            12,
            top_k
        ));
        assert!(!moe_smallm_chunked_supported(
            &gate,
            &up,
            &down,
            h - 1,
            inter,
            12,
            top_k
        ));
        let mut bad_bits = gate.clone();
        bad_bits.bits = 8;
        assert!(!moe_smallm_chunked_supported(
            &bad_bits, &up, &down, h, inter, 12, top_k
        ));

        // Bit-exact row invariance vs m=1 for m = 9, 12, 15, 16.
        for m in [9usize, 12, 15, 16] {
            let inp = smallm_inputs(&ctx, &mut rng, e, h, h, m, top_k, "random");
            let s = m * top_k;
            let ea_chunked =
                Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("ea chunked");
            let out_chunked =
                Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out chunked");
            let ea_single =
                Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("ea single");
            let out_single =
                Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out single");

            let pass = ctx.begin_concurrent().expect("pass");
            encode_chunked_smallm(
                &ctx,
                &pass,
                w3,
                inter,
                h,
                m,
                top_k,
                &inp,
                &ea_chunked,
                &out_chunked,
            )
            .expect("chunked smallm");
            let mut sh_g_keep = Vec::with_capacity(m);
            for r in 0..m {
                let x_r = inp.x.view(r * h, &[1, h]).expect("x_r");
                let idx_r = inp.indices.view(r * top_k, &[1, top_k]).expect("idx_r");
                let sc_r = inp.scores.view(r * top_k, &[1, top_k]).expect("sc_r");
                let sh_o_r = inp.shared_out.view(r * h, &[1, h]).expect("sh_o_r");
                let sh_g_bytes = inp.shared_gate.contents();
                let sh_g_r = Tensor::from_bytes(
                    &ctx,
                    &sh_g_bytes[2 * r..2 * (r + 1)],
                    &[1],
                    DType::BF16,
                )
                .expect("sh_g_r");
                let ea_r =
                    ea_single.view(r * top_k * inter, &[top_k, inter]).expect("ea_r");
                let out_r = out_single.view(r * h, &[1, h]).expect("out_r");
                moe_smallm_gate_up(
                    &ctx, &pass, &gate, &up, inter, &x_r, &idx_r, &ea_r, top_k,
                )
                .expect("single gate_up");
                pass.level_barrier(&[&ea_r]).expect("barrier");
                moe_smallm_down_combine(
                    &ctx, &pass, &down, h, &ea_r, &idx_r, &sc_r, &sh_o_r, &sh_g_r,
                    &out_r, top_k,
                )
                .expect("single down");
                pass.level_barrier(&[&out_r]).expect("barrier");
                sh_g_keep.push(sh_g_r);
            }
            pass.commit_wait().expect("commit");
            drop(sh_g_keep);
            assert_eq!(
                ea_chunked.contents(),
                ea_single.contents(),
                "ea mismatch at h={h} inter={inter} gs={gs} top_k={top_k} m={m}"
            );
            assert_eq!(
                out_chunked.contents(),
                out_single.contents(),
                "out mismatch at h={h} inter={inter} gs={gs} top_k={top_k} m={m}"
            );
        }

        // Cross-check every m in 9..=16 against Grouped(T32Sg4) (group_size 64 only).
        if gs == 64 {
            for m in 9..=16 {
                let inp = smallm_inputs(&ctx, &mut rng, e, h, h, m, top_k, "random");
                let s = m * top_k;
                let ea_chunked =
                    Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("ea chunked");
                let out_chunked =
                    Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out chunked");
                let out_grouped =
                    Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out grouped");
                let gsc = GroupedBenchScratch::new(&ctx, e, m, top_k, inter, h);

                let pass = ctx.begin_concurrent().expect("pass");
                encode_chunked_smallm(
                    &ctx,
                    &pass,
                    w3,
                    inter,
                    h,
                    m,
                    top_k,
                    &inp,
                    &ea_chunked,
                    &out_chunked,
                )
                .expect("chunked smallm");
                encode_grouped_t32sg4(
                    &ctx,
                    &pass,
                    w3,
                    e,
                    inter,
                    h,
                    top_k,
                    &inp,
                    &gsc,
                    &out_grouped,
                )
                .expect("grouped");
                pass.commit_wait().expect("commit");
                let got = out_chunked.to_f32().expect("chunked f32");
                let want = out_grouped.to_f32().expect("grouped f32");
                for r in 0..m {
                    let g_row = &got[r * h..(r + 1) * h];
                    let w_row = &want[r * h..(r + 1) * h];
                    let row_scale = w_row.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                    // `Grouped(T32Sg4)` rounds `eg`/`eu` to BF16 (2^-7 = 0.78% ULP)
                    // before SwiGLU whereas `moe_smallm` keeps F32 through SwiGLU,
                    // so outputs can differ by ~1.5% of row magnitude at cancellations.
                    cpu_ref::assert_close(
                        g_row,
                        w_row,
                        (5e-2f32).max(2e-2 * row_scale),
                        5e-2,
                    );
                }
            }
        }
    }
}

/// Interleaved ABBA microbenchmark comparing `Grouped(T32Sg4)` against chunked
/// `moe_smallm_q4` (concurrent gate_up + 1 barrier + concurrent down_combine)
/// on `E = 512, H = 2560, inter = 768, GS = 64, top_k = 10` (~2x overlap
/// routing) at `m = 9, 10, 12, 14, 16`. Run with `--ignored --nocapture`.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn moe_smallm_chunked_m9_to_m16_timing() {
    let ctx = MetalContext::new().expect("context");
    let mut rng = StdRng::seed_from_u64(0x51a1_2026);
    let (e, h, inter, gs, top_k) = (512usize, 2560usize, 768usize, 64usize, 10usize);
    let gate = random_q4_stack(&ctx, &mut rng, e * inter, h, gs);
    let up = random_q4_stack(&ctx, &mut rng, e * inter, h, gs);
    let down = random_q4_stack(&ctx, &mut rng, e * h, inter, gs);
    let w3 = (&gate, &up, &down);
    let rounds = std::env::var("LILY_MOE_BENCH_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5usize);
    let iters = std::env::var("LILY_MOE_BENCH_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32usize);
    let routings = 16usize;

    for m in [9usize, 10, 12, 14, 16] {
        let s = m * top_k;
        let inputs: Vec<SmallmInputs> = (0..routings)
            .map(|_| {
                let routing = overlap2x_routing(&mut rng, m, top_k, e);
                SmallmInputs {
                    x: Tensor::from_f32_as_bf16(
                        &ctx,
                        &random_vec(&mut rng, m * h, -1.0, 1.0),
                        &[m, h],
                    )
                    .expect("x"),
                    indices: Tensor::from_bytes(
                        &ctx,
                        bytemuck::cast_slice(&routing),
                        &[m, top_k],
                        DType::U32,
                    )
                    .expect("indices"),
                    scores: Tensor::from_f32(
                        &ctx,
                        &random_vec(&mut rng, s, 0.0, 1.0),
                        &[m, top_k],
                    )
                    .expect("scores"),
                    shared_out: Tensor::from_f32_as_bf16(
                        &ctx,
                        &random_vec(&mut rng, m * h, -2.0, 2.0),
                        &[m, h],
                    )
                    .expect("shared_out"),
                    shared_gate: Tensor::from_f32_as_bf16(
                        &ctx,
                        &random_vec(&mut rng, m, -3.0, 3.0),
                        &[m],
                    )
                    .expect("shared_gate"),
                }
            })
            .collect();
        let ea = Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("ea");
        let out = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out");
        let gsc = GroupedBenchScratch::new(&ctx, e, m, top_k, inter, h);

        let run_grouped = |n: usize| {
            let pass = ctx.begin_concurrent().expect("pass");
            for i in 0..n {
                encode_grouped_t32sg4(
                    &ctx,
                    &pass,
                    w3,
                    e,
                    inter,
                    h,
                    top_k,
                    &inputs[i % routings],
                    &gsc,
                    &out,
                )
                .unwrap();
            }
            let t0 = std::time::Instant::now();
            pass.commit_wait().expect("commit");
            t0.elapsed().as_secs_f64() * 1e6 / n as f64
        };
        let run_smallm = |n: usize| {
            let pass = ctx.begin_concurrent().expect("pass");
            for i in 0..n {
                encode_chunked_smallm(
                    &ctx,
                    &pass,
                    w3,
                    inter,
                    h,
                    m,
                    top_k,
                    &inputs[i % routings],
                    &ea,
                    &out,
                )
                .unwrap();
            }
            let t0 = std::time::Instant::now();
            pass.commit_wait().expect("commit");
            t0.elapsed().as_secs_f64() * 1e6 / n as f64
        };

        // Warmup both paths once.
        let _ = run_grouped(4);
        let _ = run_smallm(4);

        let mut grouped_samples = Vec::with_capacity(rounds * 2);
        let mut smallm_samples = Vec::with_capacity(rounds * 2);
        for _ in 0..rounds {
            // ABBA order.
            grouped_samples.push(run_grouped(iters));
            smallm_samples.push(run_smallm(iters));
            smallm_samples.push(run_smallm(iters));
            grouped_samples.push(run_grouped(iters));
        }
        grouped_samples.sort_by(f64::total_cmp);
        smallm_samples.sort_by(f64::total_cmp);
        let g_med = grouped_samples[grouped_samples.len() / 2];
        let s_med = smallm_samples[smallm_samples.len() / 2];
        let g_min = grouped_samples[0];
        let s_min = smallm_samples[0];
        let speedup = (g_med / s_med - 1.0) * 100.0;
        eprintln!(
            "m={m:2}: grouped med {g_med:6.1} (min {g_min:6.1}) us | chunked smallm med {s_med:6.1} (min {s_min:6.1}) us | {speedup:+.1}%"
        );
    }
}

/// Random 8-bit MLX affine stacked expert weight (`[rows, k_in]`, group size
/// `gs`) along with the host copies for selective per-expert dequantization.
#[cfg(target_os = "linux")]
struct HostQ8Stack {
    w: QuantWeights,
    codes: Vec<u32>,
    scales: Vec<f32>,
    biases: Vec<f32>,
    k_in: usize,
    gs: usize,
}

#[cfg(target_os = "linux")]
impl HostQ8Stack {
    fn dequant_expert(&self, e: usize, n_per: usize) -> Vec<f32> {
        let words = self.k_in / 4;
        let groups = self.k_in / self.gs;
        let r0 = e * n_per;
        let r1 = r0 + n_per;
        cpu_ref::dequant_affine(
            &self.codes[r0 * words..r1 * words],
            &self.scales[r0 * groups..r1 * groups],
            &self.biases[r0 * groups..r1 * groups],
            n_per,
            self.k_in,
            self.gs,
            8,
        )
    }
}

#[cfg(target_os = "linux")]
fn random_q8_stack(
    ctx: &MetalContext,
    rng: &mut StdRng,
    rows: usize,
    k_in: usize,
    gs: usize,
) -> HostQ8Stack {
    let words = k_in / 4;
    let groups = k_in / gs;
    let mut codes = vec![0u32; rows * words];
    rng.fill(&mut codes[..]);
    let scales_bf16: Vec<bf16> = (0..rows * groups)
        .map(|_| bf16::from_f32(rng.gen_range(0.001f32..0.02)))
        .collect();
    let biases_bf16: Vec<bf16> = (0..rows * groups)
        .map(|_| bf16::from_f32(rng.gen_range(-2.0f32..0.0)))
        .collect();
    let upload = |v: &[u8], shape: &[usize], dtype| {
        Tensor::from_bytes(ctx, v, shape, dtype).expect("q8 weight upload")
    };
    let w = QuantWeights {
        codes: upload(bytemuck::cast_slice(&codes), &[rows, words], DType::U32),
        scales: upload(
            bytemuck::cast_slice(&scales_bf16),
            &[rows, groups],
            DType::BF16,
        ),
        biases: upload(
            bytemuck::cast_slice(&biases_bf16),
            &[rows, groups],
            DType::BF16,
        ),
        group_size: gs,
        bits: 8,
        lora: None,
    };
    let scales = scales_bf16.iter().map(|v| v.to_f32()).collect();
    let biases = biases_bf16.iter().map(|v| v.to_f32()).collect();
    HostQ8Stack { w, codes, scales, biases, k_in, gs }
}

/// CPU-only Q8 weight upload for large timing tests (avoids keeping a second
/// host copy of gigabyte stacks in memory).
#[cfg(target_os = "linux")]
fn random_q8_stack_gpu(
    ctx: &MetalContext,
    rng: &mut StdRng,
    rows: usize,
    k_in: usize,
    gs: usize,
) -> QuantWeights {
    let words = k_in / 4;
    let groups = k_in / gs;
    let mut codes = vec![0u32; rows * words];
    rng.fill(&mut codes[..]);
    let scales: Vec<bf16> = (0..rows * groups)
        .map(|_| bf16::from_f32(rng.gen_range(0.001f32..0.02)))
        .collect();
    let biases: Vec<bf16> = (0..rows * groups)
        .map(|_| bf16::from_f32(rng.gen_range(-2.0f32..0.0)))
        .collect();
    let upload = |v: &[u8], shape: &[usize], dtype| {
        Tensor::from_bytes(ctx, v, shape, dtype).expect("q8 weight upload")
    };
    QuantWeights {
        codes: upload(bytemuck::cast_slice(&codes), &[rows, words], DType::U32),
        scales: upload(bytemuck::cast_slice(&scales), &[rows, groups], DType::BF16),
        biases: upload(bytemuck::cast_slice(&biases), &[rows, groups], DType::BF16),
        group_size: gs,
        bits: 8,
        lora: None,
    }
}

/// CPU reference for fused gate + up + SwiGLU over selected experts.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn ref_q8_gate_up(
    gate: &HostQ8Stack,
    up: &HostQ8Stack,
    n_per: usize,
    x_bf16: &[f32],
    indices: &[u32],
    top_k: usize,
) -> Vec<f32> {
    let k_in = gate.k_in;
    let mut out = vec![0.0f32; indices.len() * n_per];
    for (p, &ei) in indices.iter().enumerate() {
        let xr = p / top_k;
        let x_row = &x_bf16[xr * k_in..(xr + 1) * k_in];
        let gw = gate.dequant_expert(ei as usize, n_per);
        let uw = up.dequant_expert(ei as usize, n_per);
        let g = cpu_ref::round_bf16(&cpu_ref::gemm_nt(x_row, &gw, 1, k_in, n_per));
        let u = cpu_ref::round_bf16(&cpu_ref::gemm_nt(x_row, &uw, 1, k_in, n_per));
        for r in 0..n_per {
            out[p * n_per + r] = bf16::from_f32(cpu_ref::silu(g[r]) * u[r]).to_f32();
        }
    }
    out
}

/// CPU reference for fused down + combine + optional gated shared add.
/// Decode accumulates in F32 through the shared add. Verification has a
/// BF16 boundary after the weighted sum, even with just one input row.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn ref_q8_down_combine(
    down: &HostQ8Stack,
    h: usize,
    ea_bf16: &[f32],
    indices: &[u32],
    scores: &[f32],
    shared_out_bf16: Option<&[f32]>,
    shared_gate: Option<&[f32]>,
    top_k: usize,
    round_before_shared: bool,
) -> Vec<f32> {
    let k_in = down.k_in;
    let m = indices.len() / top_k;
    let mut out = vec![0.0f32; m * h];
    for row in 0..m {
        let mut combined = vec![0.0f32; h];
        for k in 0..top_k {
            let p = row * top_k + k;
            let ei = indices[p] as usize;
            let sc = scores[p];
            let dw = down.dequant_expert(ei, h);
            let x_row = &ea_bf16[p * k_in..(p + 1) * k_in];
            let d = cpu_ref::round_bf16(&cpu_ref::gemm_nt(x_row, &dw, 1, k_in, h));
            for col in 0..h {
                combined[col] += sc * d[col];
            }
        }
        let g = shared_gate.map(|sg| cpu_ref::sigmoid(sg[row])).unwrap_or(0.0);
        for col in 0..h {
            let mut v = combined[col];
            if round_before_shared {
                v = bf16::from_f32(v).to_f32();
            }
            if let Some(sh) = shared_out_bf16 {
                v += g * sh[row * h + col];
            }
            out[row * h + col] = bf16::from_f32(v).to_f32();
        }
    }
    out
}

/// Checks `moe_gather_gemv_q8_gate_up` and `moe_gather_gemv_q8_down_combine`
/// (both fast `DOWN_ROWS` and `_sg4`/`_sg1` paths) against the f32 CPU
/// reference across `gs = 32, 64, 128`, non-power-of-two `gs = 96`, and Qwen4
/// shapes (`H = 2048, I = 512, E = 256, top_k = 8`). Also checks bit-identity
/// between `down_combine`, `_sg4`, and `_sg1`.
#[cfg(target_os = "linux")]
#[test]
fn gather_gemv_q8_matches_cpu_and_variants_bit_identical() {
    let ctx = MetalContext::new().expect("context");
    let mut rng = StdRng::seed_from_u64(0x08a0_0001);
    let cases: &[(usize, usize, usize, usize, usize)] = &[
        (8, 256, 64, 32, 4),
        (8, 256, 64, 64, 4),
        (8, 256, 128, 128, 4),
        (8, 192, 192, 96, 4),
        // Partial H tail on the DOWN_ROWS=16 path.
        (8, 260, 128, 64, 6),
        // K > 512 routes through `_sg4`.
        (8, 128, 640, 64, 4),
        // Qwen4-35B-A3B oQ8e-mtp target shape.
        (256, 2048, 512, 64, 8),
    ];
    for &(e, h, inter, gs, top_k) in cases {
        let down = random_q8_stack(&ctx, &mut rng, e * h, inter, gs);
        let routing = smallm_routing(&mut rng, 1, top_k, e, "random");
        let scores = random_vec(&mut rng, top_k, 0.0, 1.0);
        let sh_out_vec = random_vec(&mut rng, h, -1.0, 1.0);
        let sh_out_bf16 = cpu_ref::round_bf16(&sh_out_vec);
        let sh_gate_val = 0.35f32;

        let t_idx = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&routing),
            &[top_k],
            DType::U32,
        )
        .expect("idx");
        let t_scores = Tensor::from_f32(&ctx, &scores, &[top_k]).expect("scores");
        let t_sh_out =
            Tensor::from_f32_as_bf16(&ctx, &sh_out_vec, &[h]).expect("shared_out");
        let t_sh_gate = Tensor::from_f32(&ctx, &[sh_gate_val], &[1]).expect("gate");
        let t_act = if h.is_multiple_of(gs) {
            let gate = random_q8_stack(&ctx, &mut rng, e * inter, h, gs);
            let up = random_q8_stack(&ctx, &mut rng, e * inter, h, gs);
            let x_vec = random_vec(&mut rng, h, -1.0, 1.0);
            let x_bf16 = cpu_ref::round_bf16(&x_vec);
            let t_x = Tensor::from_f32_as_bf16(&ctx, &x_vec, &[h]).expect("x");
            let t_act = Tensor::zeros(&ctx, &[top_k, inter], DType::BF16).expect("act");

            let pass = ctx.begin_concurrent().expect("pass");
            moe_gather_gemv_gate_up(
                &ctx, &pass, &gate.w, &up.w, inter, &t_x, &t_idx, &t_act,
            )
            .expect("q8 gate_up");
            pass.commit_wait().expect("commit");

            let want_act = ref_q8_gate_up(&gate, &up, inter, &x_bf16, &routing, top_k);
            let got_act = t_act.to_f32().expect("act read");
            let act_scale = want_act.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            cpu_ref::assert_close(
                &got_act,
                &want_act,
                (3e-2f32).max(2e-2 * act_scale),
                2e-2,
            );
            t_act
        } else {
            let act_vec = random_vec(&mut rng, top_k * inter, -1.0, 1.0);
            Tensor::from_f32_as_bf16(&ctx, &act_vec, &[top_k, inter]).expect("act")
        };

        let got_act = t_act.to_f32().expect("act read");
        let ea_bf16 = cpu_ref::round_bf16(&got_act);
        for with_shared in [true, false] {
            let shared = if with_shared { Some((&t_sh_out, &t_sh_gate)) } else { None };
            let out_ship = Tensor::zeros(&ctx, &[h], DType::BF16).expect("out ship");
            let out_sg4 = Tensor::zeros(&ctx, &[h], DType::BF16).expect("out sg4");
            let out_sg1 = Tensor::zeros(&ctx, &[h], DType::BF16).expect("out sg1");
            let pass = ctx.begin_concurrent().expect("pass");
            moe_gather_gemv_down_combine(
                &ctx, &pass, &down.w, h, &t_act, &t_idx, &t_scores, shared, &out_ship,
            )
            .expect("q8 down shipped");
            moe_gather_gemv_down_combine_named(
                &ctx,
                &pass,
                "moe_gather_gemv_q8_down_combine_sg4",
                &down.w,
                h,
                &t_act,
                &t_idx,
                &t_scores,
                shared,
                &out_sg4,
            )
            .expect("q8 down sg4");
            moe_gather_gemv_down_combine_named(
                &ctx,
                &pass,
                "moe_gather_gemv_q8_down_combine_sg1",
                &down.w,
                h,
                &t_act,
                &t_idx,
                &t_scores,
                shared,
                &out_sg1,
            )
            .expect("q8 down sg1");
            pass.commit_wait().expect("commit");

            let tag = format!(
                "E={e} H={h} I={inter} gs={gs} top_k={top_k} shared={with_shared}"
            );
            assert_eq!(out_ship.contents(), out_sg1.contents(), "ship vs sg1 {tag}");
            assert_eq!(out_sg4.contents(), out_sg1.contents(), "sg4 vs sg1 {tag}");

            let sh_gate_slice = [sh_gate_val];
            let want_out = ref_q8_down_combine(
                &down,
                h,
                &ea_bf16,
                &routing,
                &scores,
                if with_shared { Some(&sh_out_bf16) } else { None },
                if with_shared { Some(&sh_gate_slice) } else { None },
                top_k,
                false,
            );
            let got_out = out_ship.to_f32().expect("out read");
            let out_scale = want_out.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            cpu_ref::assert_close(
                &got_out,
                &want_out,
                (3e-2f32).max(2e-2 * out_scale),
                2e-2,
            );
        }
    }
}

/// Checks `moe_smallm_q8_gate_up` (`r4_w`, `r8_w`, `r4`, `r8`, `large`),
/// `moe_smallm_q8_down_combine` (default, `large`, `_w`, `_l`), and
/// `moe_smallm_chunked` across `m = 1, 2, 4, 8, 12, 16` against the f32 CPU
/// reference, and verifies bit-exact row invariance (`m = 1` vs `4, 8, 12, 16`).
#[cfg(target_os = "linux")]
#[test]
fn smallm_q8_and_chunked_match_cpu_and_row_invariant() {
    let ctx = MetalContext::new().expect("context");
    let mut rng = StdRng::seed_from_u64(0x08a0_0016);
    // (E, H, I, gs, top_k) covering K <= 512 (r4_w/r8_w), 513..=1024, and K > 1024 (_l).
    let shapes: &[(usize, usize, usize, usize, usize)] = &[
        (8, 128, 128, 32, 4),
        (8, 256, 256, 64, 4),
        (8, 640, 512, 64, 4),
        (8, 128, 1088, 64, 4),
        (8, 192, 192, 96, 4),
    ];
    for &(e, h, inter, gs, top_k) in shapes {
        let gate = random_q8_stack(&ctx, &mut rng, e * inter, h, gs);
        let up = random_q8_stack(&ctx, &mut rng, e * inter, h, gs);
        let down = random_q8_stack(&ctx, &mut rng, e * h, inter, gs);
        let w3 = (&gate.w, &up.w, &down.w);

        for m in 9..=16 {
            assert!(
                moe_smallm_chunked_supported(
                    &gate.w, &up.w, &down.w, h, inter, m, top_k
                ),
                "expected Q8 chunked support for H={h} I={inter} gs={gs} m={m}"
            );
        }
        assert!(!moe_smallm_chunked_supported(
            &gate.w, &up.w, &down.w, h, inter, 8, top_k
        ));
        assert!(!moe_smallm_chunked_supported(
            &gate.w, &up.w, &down.w, h, inter, 17, top_k
        ));

        for m in [1usize, 2, 4, 8, 12, 16] {
            let mode = if (4..=8).contains(&m) { "draft" } else { "random" };
            let inp = smallm_inputs(&ctx, &mut rng, e, h, h, m, top_k, mode);
            let s = m * top_k;
            let ea = Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("ea");
            let out = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out");
            let ea_single =
                Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("ea single");
            let out_single =
                Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out single");

            let pass = ctx.begin_concurrent().expect("pass");
            if m <= MOE_SMALLM_MAX_M {
                moe_smallm_gate_up(
                    &ctx,
                    &pass,
                    &gate.w,
                    &up.w,
                    inter,
                    &inp.x,
                    &inp.indices,
                    &ea,
                    top_k,
                )
                .expect("smallm q8 gate_up");
                pass.level_barrier(&[&ea]).expect("barrier");
                moe_smallm_down_combine(
                    &ctx,
                    &pass,
                    &down.w,
                    h,
                    &ea,
                    &inp.indices,
                    &inp.scores,
                    &inp.shared_out,
                    &inp.shared_gate,
                    &out,
                    top_k,
                )
                .expect("smallm q8 down");
            } else {
                encode_chunked_smallm(
                    &ctx, &pass, w3, inter, h, m, top_k, &inp, &ea, &out,
                )
                .expect("smallm q8 chunked");
            }
            let sh_g_bytes = inp.shared_gate.contents();
            let mut sh_g_keep = Vec::with_capacity(m);
            for r in 0..m {
                let x_r = inp.x.view(r * h, &[1, h]).expect("x_r");
                let idx_r = inp.indices.view(r * top_k, &[1, top_k]).expect("idx_r");
                let sc_r = inp.scores.view(r * top_k, &[1, top_k]).expect("sc_r");
                let sh_o_r = inp.shared_out.view(r * h, &[1, h]).expect("sh_o_r");
                let sh_g_r = Tensor::from_bytes(
                    &ctx,
                    &sh_g_bytes[2 * r..2 * (r + 1)],
                    &[1],
                    DType::BF16,
                )
                .expect("sh_g_r");
                let ea_r =
                    ea_single.view(r * top_k * inter, &[top_k, inter]).expect("ea_r");
                let out_r = out_single.view(r * h, &[1, h]).expect("out_r");
                moe_smallm_gate_up(
                    &ctx, &pass, &gate.w, &up.w, inter, &x_r, &idx_r, &ea_r, top_k,
                )
                .expect("single gate_up");
                pass.level_barrier(&[&ea_r]).expect("barrier");
                moe_smallm_down_combine(
                    &ctx, &pass, &down.w, h, &ea_r, &idx_r, &sc_r, &sh_o_r, &sh_g_r,
                    &out_r, top_k,
                )
                .expect("single down");
                pass.level_barrier(&[&out_r]).expect("barrier");
                sh_g_keep.push(sh_g_r);
            }
            pass.commit_wait().expect("commit");
            drop(sh_g_keep);

            let tag = format!("H={h} I={inter} gs={gs} top_k={top_k} m={m}");
            assert_eq!(ea.contents(), ea_single.contents(), "ea row-inv {tag}");
            assert_eq!(out.contents(), out_single.contents(), "out row-inv {tag}");

            // CPU reference check.
            let x_bf16 = inp.x.to_f32().expect("x f32");
            let indices = inp.indices.to_u32().expect("idx u32");
            let scores = inp.scores.to_f32().expect("scores f32");
            let sh_out_bf16 = inp.shared_out.to_f32().expect("sh out f32");
            let sh_gate_bf16 = inp.shared_gate.to_f32().expect("sh gate f32");
            let want_ea = ref_q8_gate_up(&gate, &up, inter, &x_bf16, &indices, top_k);
            let got_ea = ea.to_f32().expect("ea f32");
            let ea_scale = want_ea.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            cpu_ref::assert_close(
                &got_ea,
                &want_ea,
                (3e-2f32).max(2e-2 * ea_scale),
                2e-2,
            );
            let want_out = ref_q8_down_combine(
                &down,
                h,
                &got_ea,
                &indices,
                &scores,
                Some(&sh_out_bf16),
                Some(&sh_gate_bf16),
                top_k,
                true,
            );
            let got_out = out.to_f32().expect("out f32");
            let out_scale = want_out.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            cpu_ref::assert_close(
                &got_out,
                &want_out,
                (3e-2f32).max(2e-2 * out_scale),
                2e-2,
            );
        }
    }

    // Direct dispatch checks for Q8 `gate_up_large` and `down_combine_w` / `down_combine_large`.
    let (e, h, inter, gs, m, top_k) =
        (8usize, 640usize, 512usize, 64usize, 4usize, 4usize);
    let s = m * top_k;
    let gate = random_q8_stack(&ctx, &mut rng, e * inter, h, gs);
    let up = random_q8_stack(&ctx, &mut rng, e * inter, h, gs);
    let down = random_q8_stack(&ctx, &mut rng, e * h, inter, gs);
    let inp = smallm_inputs(&ctx, &mut rng, e, h, h, m, top_k, "random");
    let ea_ref = Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("ea ref");
    let ea_lg = Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("ea lg");
    let out_ref = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out ref");
    let out_lg = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out lg");
    let out_w = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out w");
    let pass = ctx.begin_concurrent().expect("pass");
    moe_smallm_gate_up(
        &ctx,
        &pass,
        &gate.w,
        &up.w,
        inter,
        &inp.x,
        &inp.indices,
        &ea_ref,
        top_k,
    )
    .expect("ref gu");
    let p_gu_lg =
        ctx.pipeline("moe_smallm_q8_gate_up_large", SOURCE, MslVersion::V3_1).unwrap();
    pass.dispatch_at(
        &p_gu_lg,
        &[
            gate.w.codes.binding(),
            gate.w.scales.binding(),
            gate.w.biases.binding(),
            up.w.codes.binding(),
            up.w.scales.binding(),
            up.w.biases.binding(),
            inp.x.binding(),
            inp.indices.binding(),
            ea_lg.binding(),
        ],
        &[
            &u32_bytes(h),
            &u32_bytes(gs),
            &u32_bytes(inter),
            &u32_bytes(s),
            &u32_bytes(top_k),
        ],
        Grid::Threadgroups { groups: (inter / 2, s, 1), threadgroup: (32, 1, 1) },
    )
    .expect("gu large");
    pass.level_barrier(&[&ea_ref, &ea_lg]).expect("barrier");
    moe_smallm_down_combine(
        &ctx,
        &pass,
        &down.w,
        h,
        &ea_ref,
        &inp.indices,
        &inp.scores,
        &inp.shared_out,
        &inp.shared_gate,
        &out_ref,
        top_k,
    )
    .expect("ref down");
    let p_dn_lg = ctx
        .pipeline("moe_smallm_q8_down_combine_large", SOURCE, MslVersion::V3_1)
        .unwrap();
    pass.dispatch_at(
        &p_dn_lg,
        &[
            down.w.codes.binding(),
            down.w.scales.binding(),
            down.w.biases.binding(),
            ea_lg.binding(),
            inp.indices.binding(),
            inp.scores.binding(),
            inp.shared_out.binding(),
            inp.shared_gate.binding(),
            out_lg.binding(),
        ],
        &[&u32_bytes(inter), &u32_bytes(gs), &u32_bytes(h), &u32_bytes(top_k)],
        Grid::Threadgroups {
            groups: (h.div_ceil(VULKAN_SMALLM_DOWN_ROWS), m, 1),
            threadgroup: (32 * top_k, 1, 1),
        },
    )
    .expect("dn large");
    let p_dn_w =
        ctx.pipeline("moe_smallm_q8_down_combine_w", SOURCE, MslVersion::V3_1).unwrap();
    pass.dispatch_at(
        &p_dn_w,
        &[
            down.w.codes.binding(),
            down.w.scales.binding(),
            down.w.biases.binding(),
            ea_ref.binding(),
            inp.indices.binding(),
            inp.scores.binding(),
            inp.shared_out.binding(),
            inp.shared_gate.binding(),
            out_w.binding(),
        ],
        &[&u32_bytes(inter), &u32_bytes(gs), &u32_bytes(h), &u32_bytes(top_k)],
        Grid::Threadgroups {
            groups: (h / 16, m, 1),
            threadgroup: (64 * MOE_SMALLM_DOWN_PSG, 1, 1),
        },
    )
    .expect("dn w");
    pass.commit_wait().expect("commit");
    assert_eq!(ea_lg.contents(), ea_ref.contents(), "q8 gate_up_large mismatch");
    assert_eq!(out_lg.contents(), out_ref.contents(), "q8 down_combine_large mismatch");
    let ea_bf16 = ea_ref.to_f32().expect("ea f32");
    let want_w = ref_q8_down_combine(
        &down,
        h,
        &ea_bf16,
        &inp.indices.to_u32().expect("idx"),
        &inp.scores.to_f32().expect("scores"),
        Some(&inp.shared_out.to_f32().expect("sh out")),
        Some(&inp.shared_gate.to_f32().expect("sh gate")),
        top_k,
        true,
    );
    let got_w = out_w.to_f32().expect("out w f32");
    let w_scale = want_w.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
    cpu_ref::assert_close(&got_w, &want_w, (3e-2f32).max(2e-2 * w_scale), 2e-2);
}

#[cfg(target_os = "linux")]
#[test]
fn moe_q8_down_512_shape_boundaries() {
    assert!(q8_down_512_shape(512, 64, 2048, 8, 4));
    assert!(q8_down_512_shape(512, 64, 8, 8, 4));
    for k in [448, 576] {
        assert!(!q8_down_512_shape(k, 64, 2048, 8, 4));
    }
    for gs in [32, 128] {
        assert!(!q8_down_512_shape(512, gs, 2048, 8, 4));
    }
    for h in [2046, 2050] {
        assert!(!q8_down_512_shape(512, 64, h, 8, 4));
    }
    for slots in [7, 9] {
        assert!(!q8_down_512_shape(512, 64, 2048, slots, 4));
    }
    for streams in [3, 5] {
        assert!(!q8_down_512_shape(512, 64, 2048, 8, streams));
    }
}

/// Compare the decode tile directly with the original fused kernel and
/// the f32 reference. The gate must be F32 even though verification takes
/// BF16. A partial tile and an absent shared expert exercise the fallback.
#[cfg(target_os = "linux")]
#[test]
fn moe_q8_decode_down_512_matches_i8_and_cpu() {
    let ctx = MetalContext::new().expect("context");
    if !ctx.shader_int8() || !moe_m1_i8_enabled() {
        eprintln!("skipping Q8 decode test because shaderInt8 decode is disabled");
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x08de_c512);
    let (e, k, gs, slots, g) = (16, 512, 64, 8, 4);
    for (h, shared, fast) in
        [(2048, true, true), (264, true, true), (258, true, false), (256, false, false)]
    {
        let down = random_q8_stack(&ctx, &mut rng, e * h, k, gs);
        let eligible = |rows| q8_decode_down_512(&down.w, h, slots, g, shared, rows);
        assert_eq!(eligible(None), fast);
        assert_eq!(eligible(Some(8)), fast);
        assert!(!eligible(Some(4)));
        assert!(!eligible(Some(16)));
        let inp = smallm_inputs(&ctx, &mut rng, e, slots * k, h, 1, slots, "random");
        let gate = Tensor::from_f32(&ctx, &[0.37123], &[1]).unwrap();
        let hv = random_vec(&mut rng, g * h, -2.0, 2.0);
        let hyper = || Tensor::from_f32_as_bf16(&ctx, &hv, &[g, h]).unwrap();
        let inj =
            Tensor::from_f32_as_bf16(&ctx, &random_vec(&mut rng, g, -3.0, 3.0), &[g])
                .unwrap();
        let got = hyper();
        let pass = ctx.begin().unwrap();
        moe_gather_gemv_q8_down_combine_hc_inject(
            &ctx,
            &pass,
            &down.w,
            h,
            &inp.x,
            &inp.indices,
            &inp.scores,
            shared.then_some((&inp.shared_out, &gate)),
            &got,
            &inj,
            g,
        )
        .unwrap();
        let dispatch = |name: &'static str, rows: usize| {
            let t = hyper();
            let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1).unwrap();
            pass.dispatch_at(
                &pipeline,
                &[
                    down.w.codes.binding(),
                    down.w.scales.binding(),
                    down.w.biases.binding(),
                    inp.x.binding(),
                    inp.indices.binding(),
                    inp.scores.binding(),
                    inp.shared_out.binding(),
                    gate.binding(),
                    t.binding(),
                    inj.binding(),
                ],
                &[
                    &u32_bytes(k),
                    &u32_bytes(gs),
                    &u32_bytes(h),
                    &u32_bytes(slots),
                    &u32_bytes(usize::from(shared)),
                    &u32_bytes(g),
                    &(1.0f32 / g as f32).to_ne_bytes(),
                    &u32_bytes(rows),
                ],
                Grid::Threadgroups {
                    groups: (h.div_ceil(rows), 1, 1),
                    threadgroup: (32 * slots, 1, 1),
                },
            )
            .unwrap();
            t
        };
        let old = dispatch("moe_gather_gemv_q8_down_combine_hc_inject_i8", 16);
        let tile = eligible(None).then(|| {
            dispatch("moe_gather_gemv_q8_down_combine_hc_inject_k512_g64_i8", 8)
        });
        pass.commit_wait().unwrap();
        assert_eq!(got.contents(), old.contents(), "h={h} shared={shared}");
        if let Some(t) = tile {
            assert_eq!(t.contents(), old.contents(), "decode tile mismatch");
        }
        let sh = inp.shared_out.to_f32().unwrap();
        let gate_val = gate.to_f32().unwrap();
        let branch = ref_q8_down_combine(
            &down,
            h,
            &inp.x.to_f32().unwrap(),
            &inp.indices.to_u32().unwrap(),
            &inp.scores.to_f32().unwrap(),
            shared.then_some(&sh),
            shared.then_some(&gate_val),
            slots,
            false,
        );
        let expected = cpu_ref::hc_inject(
            &cpu_ref::round_bf16(&hv),
            &branch,
            &inj.to_f32().unwrap(),
            h,
            g,
        );
        let scale = branch.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        cpu_ref::assert_close(
            &got.to_f32().unwrap(),
            &expected,
            (3e-2f32).max(2e-2 * scale),
            2e-2,
        );
    }
}

/// Checks `moe_smallm_q8_down_combine_hc_inject` (default and `_large`)
/// against standalone `moe_smallm_down_combine` + `hc_inject_bf16` bit-for-bit
/// at Qwen4 `I = 512` and `I = 640`, partial `H = 260`, `gs = 64, 96`, and
/// `m = 2, 4, 8`.
#[cfg(target_os = "linux")]
#[test]
fn moe_q8_down_combine_hc_inject_matches_unfused_bits() {
    let ctx = MetalContext::new().expect("context");
    let mut rng = StdRng::seed_from_u64(0x0868_6369);
    let e = 16usize;
    for &(inter, h, top_k, gs, g) in &[
        (512usize, 256usize, 8usize, 64usize, 4usize),
        (576, 260, 4, 96, 4),
        (640, 256, 8, 64, 4),
        (512, 258, 8, 64, 4),
        (512, 256, 7, 64, 4),
        (512, 256, 8, 64, 3),
        (448, 256, 8, 64, 4),
        (512, 256, 8, 128, 4),
    ] {
        let down = random_q8_stack(&ctx, &mut rng, e * h, inter, gs);
        for m in 2..=8 {
            assert!(moe_smallm_down_combine_hc_inject_supported(&down.w, h, m, g));
        }
        assert!(!moe_smallm_down_combine_hc_inject_supported(&down.w, h, 1, g));
        assert!(!moe_smallm_down_combine_hc_inject_supported(&down.w, h, 9, g));
        let mut bad_gs = down.w.clone();
        bad_gs.group_size = 0;
        assert!(!moe_smallm_down_combine_hc_inject_supported(&bad_gs, h, 2, g));

        for m in [2usize, 4, 8] {
            let inp = smallm_inputs(&ctx, &mut rng, e, h, h, m, top_k, "random");
            let s = m * top_k;
            let ea = Tensor::from_f32_as_bf16(
                &ctx,
                &random_vec(&mut rng, s * inter, -1.5, 1.5),
                &[s, inter],
            )
            .expect("ea");
            let branch = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("branch");
            let pass = ctx.begin().expect("pass");
            moe_smallm_down_combine(
                &ctx,
                &pass,
                &down.w,
                h,
                &ea,
                &inp.indices,
                &inp.scores,
                &inp.shared_out,
                &inp.shared_gate,
                &branch,
                top_k,
            )
            .expect("ref down");
            pass.commit_wait().expect("commit ref");

            let branch_f32 = branch.to_f32().expect("branch f32");
            let mut hv = random_vec(&mut rng, m * g * h, -2.0, 2.0);
            let iv = random_vec(&mut rng, m * g, -3.0, 3.0);
            for row in 0..m {
                for gg in 0..g {
                    let logit = bf16::from_f32(iv[row * g + gg]).to_f32() / g as f32;
                    let w = 2.0f32 / (1.0 + (-logit).exp());
                    for col in 0..16.min(h) {
                        hv[(row * g + gg) * h + col] = -branch_f32[row * h + col] * w;
                    }
                }
            }
            let inj = Tensor::from_f32_as_bf16(&ctx, &iv, &[m, g]).expect("inj");
            let hyper_ref =
                Tensor::from_f32_as_bf16(&ctx, &hv, &[m, g * h]).expect("href");
            let hyper_got =
                Tensor::from_f32_as_bf16(&ctx, &hv, &[m, g * h]).expect("hgot");
            let hyper_lg =
                Tensor::from_f32_as_bf16(&ctx, &hv, &[m, g * h]).expect("hlg");

            let pass = ctx.begin().expect("pass");
            crate::kernels::hc::hc_inject_bf16(
                &ctx, &pass, &hyper_ref, &branch, &inj, h, g,
            )
            .expect("ref inject");
            moe_smallm_down_combine_hc_inject(
                &ctx,
                &pass,
                &down.w,
                h,
                &ea,
                &inp.indices,
                &inp.scores,
                &inp.shared_out,
                &inp.shared_gate,
                &hyper_got,
                &inj,
                g,
                top_k,
            )
            .expect("q8 fused inject");
            let dispatch = |name: &'static str, hyper: &Tensor| {
                let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1).unwrap();
                let inv_g = 1.0f32 / g as f32;
                pass.dispatch_at(
                    &pipeline,
                    &[
                        down.w.codes.binding(),
                        down.w.scales.binding(),
                        down.w.biases.binding(),
                        ea.binding(),
                        inp.indices.binding(),
                        inp.scores.binding(),
                        inp.shared_out.binding(),
                        inp.shared_gate.binding(),
                        hyper.binding(),
                        inj.binding(),
                    ],
                    &[
                        &u32_bytes(inter),
                        &u32_bytes(gs),
                        &u32_bytes(h),
                        &u32_bytes(top_k),
                        &u32_bytes(g),
                        &inv_g.to_ne_bytes(),
                    ],
                    Grid::Threadgroups {
                        groups: (h.div_ceil(VULKAN_SMALLM_DOWN_ROWS), m, 1),
                        threadgroup: (32 * top_k, 1, 1),
                    },
                )
                .expect("q8 fused inject variant");
            };
            dispatch("moe_smallm_q8_down_combine_hc_inject_large", &hyper_lg);
            // Compare the specialized dispatch directly with the general kernel.
            let trial = (ctx.shader_int8()
                && inter == 512
                && h == 256
                && gs == 64
                && top_k == 8
                && g == 4)
                .then(|| {
                    let t = Tensor::from_f32_as_bf16(&ctx, &hv, &[m, g * h])
                        .expect("trial");
                    dispatch("moe_smallm_q8_down_combine_hc_inject_k512_g64_i8", &t);
                    t
                });
            pass.commit_wait().expect("commit");
            assert_eq!(
                hyper_got.contents(),
                hyper_ref.contents(),
                "q8 hc_inject mismatch I={inter} H={h} gs={gs} m={m}"
            );
            assert_eq!(
                hyper_lg.contents(),
                hyper_ref.contents(),
                "q8 hc_inject_large mismatch I={inter} H={h} gs={gs} m={m}"
            );
            if let Some(t) = trial {
                assert_eq!(t.contents(), hyper_ref.contents(), "Q8 down 512 m={m}");
                let want = ref_q8_down_combine(
                    &down,
                    h,
                    &ea.to_f32().unwrap(),
                    &inp.indices.to_u32().unwrap(),
                    &inp.scores.to_f32().unwrap(),
                    Some(&inp.shared_out.to_f32().unwrap()),
                    Some(&inp.shared_gate.to_f32().unwrap()),
                    top_k,
                    true,
                );
                let expected = cpu_ref::hc_inject(
                    &cpu_ref::round_bf16(&hv),
                    &want,
                    &inj.to_f32().unwrap(),
                    h,
                    g,
                );
                let scale = want.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                cpu_ref::assert_close(
                    &t.to_f32().unwrap(),
                    &expected,
                    (3e-2f32).max(2e-2 * scale),
                    2e-2,
                );
            }
        }
    }
}

/// Verifies that the K <= 512 specialized `moe_smallm_q8_down_combine_k512_i8`
/// and `moe_smallm_q8_down_combine_hc_inject_k512_i8` kernels are bit-identical
/// to their general `_i8` counterparts and standalone `down_combine +
/// hc_inject_bf16`, and match the f32 CPU reference across non-tile-multiple `H`
/// (`H = 578`, testing the `nrows % 8 != 0` tail), group sizes 32/64/96/128,
/// `M = 2, 3, 4, 6, 8`, and duplicate vs disjoint expert routing.
#[cfg(target_os = "linux")]
#[test]
fn moe_q8_smallm_k512_matches_i8_and_cpu_bits() {
    let ctx = MetalContext::new().expect("context");
    if !ctx.shader_int8() {
        eprintln!("skipping moe_q8_smallm_k512_matches_i8_and_cpu_bits: no shaderInt8");
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x0898_7007);
    let g = 4usize;

    for &(e, h, inter, gs) in &[
        (16usize, 578usize, 128usize, 32usize),
        (32usize, 640usize, 256usize, 64usize),
        (32usize, 768usize, 384usize, 96usize),
        (16usize, 1024usize, 512usize, 128usize),
    ] {
        let top_k = 8usize;
        let down = random_q8_stack(&ctx, &mut rng, e * h, inter, gs);
        let pipe_i8 = ctx
            .pipeline("moe_smallm_q8_down_combine_i8", SOURCE, MslVersion::V3_1)
            .expect("pipe_i8");
        for &m in &[2usize, 3, 4, 6, 8] {
            let s = m * top_k;
            for mode in ["all_dup", "random"] {
                let inp = smallm_inputs(&ctx, &mut rng, e, h, h, m, top_k, mode);
                let ea_vals = random_vec(&mut rng, s * inter, -1.5, 1.5);
                let ea =
                    Tensor::from_f32_as_bf16(&ctx, &ea_vals, &[s, inter]).expect("ea");
                let out_k512 = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out");
                let out_i8 = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out_i8");
                let hv = random_vec(&mut rng, m * g * h, -2.0, 2.0);
                let iv = random_vec(&mut rng, m * g, -3.0, 3.0);
                let t_inj = Tensor::from_f32_as_bf16(&ctx, &iv, &[m, g]).expect("inj");
                let h_fused =
                    Tensor::from_f32_as_bf16(&ctx, &hv, &[m, g * h]).expect("hf");
                let h_ref =
                    Tensor::from_f32_as_bf16(&ctx, &hv, &[m, g * h]).expect("hr");
                let pass = ctx.begin().expect("pass");
                moe_smallm_down_combine(
                    &ctx,
                    &pass,
                    &down.w,
                    h,
                    &ea,
                    &inp.indices,
                    &inp.scores,
                    &inp.shared_out,
                    &inp.shared_gate,
                    &out_k512,
                    top_k,
                )
                .expect("down k512");
                pass.dispatch_at(
                    &pipe_i8,
                    &[
                        down.w.codes.binding(),
                        down.w.scales.binding(),
                        down.w.biases.binding(),
                        ea.binding(),
                        inp.indices.binding(),
                        inp.scores.binding(),
                        inp.shared_out.binding(),
                        inp.shared_gate.binding(),
                        out_i8.binding(),
                    ],
                    &[
                        &u32_bytes(inter),
                        &u32_bytes(gs),
                        &u32_bytes(h),
                        &u32_bytes(top_k),
                    ],
                    Grid::Threadgroups {
                        groups: (h.div_ceil(8), m, 1),
                        threadgroup: (32 * top_k.min(8), 1, 1),
                    },
                )
                .expect("down i8");
                pass.level_barrier(&[&out_k512]).expect("bar");
                crate::kernels::hc::hc_inject_bf16(
                    &ctx, &pass, &h_ref, &out_k512, &t_inj, h, g,
                )
                .expect("hc ref");
                moe_smallm_down_combine_hc_inject(
                    &ctx,
                    &pass,
                    &down.w,
                    h,
                    &ea,
                    &inp.indices,
                    &inp.scores,
                    &inp.shared_out,
                    &inp.shared_gate,
                    &h_fused,
                    &t_inj,
                    g,
                    top_k,
                )
                .expect("down hc k512");
                pass.commit_wait().expect("commit dn");
                let tag = format!("E={e} H={h} I={inter} gs={gs} m={m} mode={mode}");
                assert_eq!(out_k512.contents(), out_i8.contents(), "k512 != i8 {tag}");
                assert_eq!(
                    h_fused.contents(),
                    h_ref.contents(),
                    "k512 hc mismatch {tag}"
                );
                if m == 6 && mode == "all_dup" {
                    let want_out = ref_q8_down_combine(
                        &down,
                        h,
                        &ea.to_f32().expect("ea"),
                        &inp.indices.to_u32().expect("idx"),
                        &inp.scores.to_f32().expect("sc"),
                        Some(&inp.shared_out.to_f32().expect("sho")),
                        Some(&inp.shared_gate.to_f32().expect("shg")),
                        top_k,
                        true,
                    );
                    let got_out = out_k512.to_f32().expect("out");
                    let out_scale =
                        want_out.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                    cpu_ref::assert_close(
                        &got_out,
                        &want_out,
                        (3e-2f32).max(2e-2 * out_scale),
                        2e-2,
                    );
                }
            }
        }
    }
}

/// Kernel-level timing probe for 8-bit MLX affine MoE at Qwen4-35B-A3B
/// `oQ8e-mtp` shapes (`E = 256, H = 2048, I = 512, top_k = 8, gs = 64`) for
/// `m = 1, 4, 8`. Prints microseconds per layer and effective GB/s (raw pair
/// weight bytes streamed). Run with `--ignored --nocapture moe_q8_timing`.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn moe_q8_timing() {
    let ctx = MetalContext::new().expect("context");
    let mut rng = StdRng::seed_from_u64(0x08be_0001);
    let (e, h, inter, gs, top_k, layers) =
        (256usize, 2048usize, 512usize, 64usize, 8usize, 4usize);
    let stacks: Vec<(QuantWeights, QuantWeights, QuantWeights)> = (0..layers)
        .map(|_| {
            (
                random_q8_stack_gpu(&ctx, &mut rng, e * inter, h, gs),
                random_q8_stack_gpu(&ctx, &mut rng, e * inter, h, gs),
                random_q8_stack_gpu(&ctx, &mut rng, e * h, inter, gs),
            )
        })
        .collect();
    let q8_bytes = |rows: usize, k: usize| (rows * k + 4 * rows * k / gs) as f64;
    let gu_per_pair = 2.0 * q8_bytes(inter, h);
    let dn_per_pair = q8_bytes(h, inter);
    let iters = 64usize;
    let g = 4usize;

    for m in [1usize, 4, 8] {
        let s = m * top_k;
        let routings = 16usize;
        let inputs: Vec<SmallmInputs> = (0..routings)
            .map(|_| smallm_inputs(&ctx, &mut rng, e, h, h, m, top_k, "random"))
            .collect();
        let ea = Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("ea");
        let out = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out");
        let sh_gate_f32 = Tensor::zeros(&ctx, &[1], DType::F32).expect("sg");
        let hyper = Tensor::zeros(&ctx, &[m, g * h], DType::BF16).expect("hyper");
        let inj = Tensor::zeros(&ctx, &[m, g], DType::BF16).expect("inj");
        let gu_bytes = s as f64 * gu_per_pair;
        let dn_bytes = s as f64 * dn_per_pair;

        let time_us = |f: &dyn Fn(&ComputePass<'_>, usize)| -> f64 {
            let mut best = f64::INFINITY;
            for _ in 0..4 {
                let pass = ctx.begin_concurrent().expect("pass");
                for i in 0..iters {
                    f(&pass, i);
                }
                let done = pass.commit().expect("commit").wait_retain().expect("wait");
                let secs = done
                    .timing()
                    .map(|t| t.gpu_end_secs - t.gpu_start_secs)
                    .unwrap_or(0.0);
                if secs > 0.0 {
                    best = best.min(secs * 1e6 / iters as f64);
                }
            }
            best
        };

        if m == 1 {
            let gu_us = time_us(&|pass, i| {
                let (gate, up, _) = &stacks[i % layers];
                let inp = &inputs[i % routings];
                moe_gather_gemv_gate_up(
                    &ctx,
                    pass,
                    gate,
                    up,
                    inter,
                    &inp.x,
                    &inp.indices,
                    &ea,
                )
                .unwrap();
                pass.level_barrier(&[&ea]).unwrap();
            });
            let dn_us = time_us(&|pass, i| {
                let (_, _, down) = &stacks[i % layers];
                let inp = &inputs[i % routings];
                moe_gather_gemv_down_combine(
                    &ctx,
                    pass,
                    down,
                    h,
                    &ea,
                    &inp.indices,
                    &inp.scores,
                    Some((&inp.shared_out, &sh_gate_f32)),
                    &out,
                )
                .unwrap();
                pass.level_barrier(&[&out]).unwrap();
            });
            let pair_us = time_us(&|pass, i| {
                let (gate, up, down) = &stacks[i % layers];
                let inp = &inputs[i % routings];
                moe_gather_gemv_gate_up(
                    &ctx,
                    pass,
                    gate,
                    up,
                    inter,
                    &inp.x,
                    &inp.indices,
                    &ea,
                )
                .unwrap();
                pass.level_barrier(&[&ea]).unwrap();
                moe_gather_gemv_down_combine(
                    &ctx,
                    pass,
                    down,
                    h,
                    &ea,
                    &inp.indices,
                    &inp.scores,
                    Some((&inp.shared_out, &sh_gate_f32)),
                    &out,
                )
                .unwrap();
                pass.level_barrier(&[&out]).unwrap();
            });
            eprintln!(
                "q8 decode m=1: pair {pair_us:.2} us ({:.0} GB/s) | gate_up {gu_us:.2} us ({:.0} GB/s) | down {dn_us:.2} us ({:.0} GB/s)",
                (gu_bytes + dn_bytes) / (pair_us * 1e3),
                gu_bytes / (gu_us * 1e3),
                dn_bytes / (dn_us * 1e3),
            );
        } else {
            let gu_us = time_us(&|pass, i| {
                let (gate, up, _) = &stacks[i % layers];
                let inp = &inputs[i % routings];
                moe_smallm_gate_up(
                    &ctx,
                    pass,
                    gate,
                    up,
                    inter,
                    &inp.x,
                    &inp.indices,
                    &ea,
                    top_k,
                )
                .unwrap();
                pass.level_barrier(&[&ea]).unwrap();
            });
            let dn_us = time_us(&|pass, i| {
                let (_, _, down) = &stacks[i % layers];
                let inp = &inputs[i % routings];
                moe_smallm_down_combine(
                    &ctx,
                    pass,
                    down,
                    h,
                    &ea,
                    &inp.indices,
                    &inp.scores,
                    &inp.shared_out,
                    &inp.shared_gate,
                    &out,
                    top_k,
                )
                .unwrap();
                pass.level_barrier(&[&out]).unwrap();
            });
            let hc_us = time_us(&|pass, i| {
                let (_, _, down) = &stacks[i % layers];
                let inp = &inputs[i % routings];
                moe_smallm_down_combine_hc_inject(
                    &ctx,
                    pass,
                    down,
                    h,
                    &ea,
                    &inp.indices,
                    &inp.scores,
                    &inp.shared_out,
                    &inp.shared_gate,
                    &hyper,
                    &inj,
                    g,
                    top_k,
                )
                .unwrap();
                pass.level_barrier(&[&hyper]).unwrap();
            });
            eprintln!(
                "q8 smallm m={m}: gate_up {gu_us:.2} us ({:.0} GB/s) | down {dn_us:.2} us ({:.0} GB/s) | down+hc_inject {hc_us:.2} us ({:.0} GB/s)",
                gu_bytes / (gu_us * 1e3),
                dn_bytes / (dn_us * 1e3),
                dn_bytes / (hc_us * 1e3),
            );
        }
    }
}

/// Shared MoE decode micro-benchmark (`moe_gather_gemv_q8_i8` &
/// `moe_gather_gemv_q4_i8` gate_up + down_combine) for `hillclimb.py` across
/// `LILY_MOE_GU_SG`, `LILY_MOE_DOWN_ROWS`, and `LILY_QWEN4_MOE_M1_I8`.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn moe_decode_hillclimb_timing() {
    let ctx = MetalContext::new().expect("context");
    let mut rng = StdRng::seed_from_u64(0x08be_7100);
    let iters: usize = std::env::var("LILY_HILLCLIMB_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(48);
    let layers = 4usize;

    // Q8 Qwen4-35B decode shape: E=256, H=2048, inter=512, top_k=8, gs=64.
    let (e, h, inter, gs, top_k) = (256usize, 2048usize, 512usize, 64usize, 8usize);
    let q8_stacks: Vec<(QuantWeights, QuantWeights, QuantWeights)> = (0..layers)
        .map(|_| {
            (
                random_q8_stack_gpu(&ctx, &mut rng, e * inter, h, gs),
                random_q8_stack_gpu(&ctx, &mut rng, e * inter, h, gs),
                random_q8_stack_gpu(&ctx, &mut rng, e * h, inter, gs),
            )
        })
        .collect();
    let routings = 16usize;
    let q8_inputs: Vec<SmallmInputs> = (0..routings)
        .map(|_| smallm_inputs(&ctx, &mut rng, e, h, h, 1, top_k, "random"))
        .collect();
    let ea = Tensor::zeros(&ctx, &[top_k, inter], DType::BF16).expect("ea");
    let out = Tensor::zeros(&ctx, &[h], DType::BF16).expect("out");
    let sh_gate = Tensor::zeros(&ctx, &[1], DType::F32).expect("sg");

    let time_us = |f: &dyn Fn(&ComputePass<'_>, usize)| -> f64 {
        let mut best = f64::INFINITY;
        for _ in 0..3 {
            let pass = ctx.begin_concurrent().expect("pass");
            for i in 0..iters {
                f(&pass, i);
            }
            let t0 = std::time::Instant::now();
            let done = pass.commit().expect("commit").wait_retain().expect("wait");
            let secs = done
                .timing()
                .ok()
                .map(|t| t.gpu_end_secs - t.gpu_start_secs)
                .filter(|&s| s > 0.0)
                .unwrap_or_else(|| t0.elapsed().as_secs_f64());
            best = best.min(secs * 1e6 / iters as f64);
        }
        best
    };

    let q8_gu_us = time_us(&|pass, i| {
        let (gate, up, _) = &q8_stacks[i % layers];
        let inp = &q8_inputs[i % routings];
        moe_gather_gemv_gate_up(&ctx, pass, gate, up, inter, &inp.x, &inp.indices, &ea)
            .unwrap();
        pass.level_barrier(&[&ea]).unwrap();
    });
    let q8_dn_us = time_us(&|pass, i| {
        let (_, _, down) = &q8_stacks[i % layers];
        let inp = &q8_inputs[i % routings];
        moe_gather_gemv_down_combine(
            &ctx,
            pass,
            down,
            h,
            &ea,
            &inp.indices,
            &inp.scores,
            Some((&inp.shared_out, &sh_gate)),
            &out,
        )
        .unwrap();
        pass.level_barrier(&[&out]).unwrap();
    });
    let q8_bytes = |rows: usize, k: usize| (rows * k + 4 * rows * k / gs) as f64;
    let q8_gu_b = top_k as f64 * 2.0 * q8_bytes(inter, h);
    let q8_dn_b = top_k as f64 * q8_bytes(h, inter);
    eprintln!(
        "HILLCLIMB_METRIC name=q8_gate_up us={q8_gu_us:.3} gbps={:.2}",
        q8_gu_b / (q8_gu_us * 1e3)
    );
    eprintln!(
        "HILLCLIMB_METRIC name=q8_down_combine us={q8_dn_us:.3} gbps={:.2}",
        q8_dn_b / (q8_dn_us * 1e3)
    );
    let q8_pair = q8_gu_us + q8_dn_us;
    eprintln!(
        "HILLCLIMB_METRIC name=q8_pair us={q8_pair:.3} gbps={:.2}",
        (q8_gu_b + q8_dn_b) / (q8_pair * 1e3)
    );

    // Q4 MoE decode shape: E=128, H=2560, inter=768, top_k=10, gs=64.
    let (e4, h4, inter4, top_k4) = (128usize, 2560usize, 768usize, 10usize);
    let mk_q4 = |rng: &mut StdRng, rows: usize, k_in: usize| -> QuantWeights {
        let words = k_in / 8;
        let groups = k_in / gs;
        let mut codes = vec![0u32; rows * words];
        rng.fill(&mut codes[..]);
        let scales: Vec<bf16> = (0..rows * groups)
            .map(|_| bf16::from_f32(rng.gen_range(0.01f32..0.1)))
            .collect();
        let biases: Vec<bf16> = (0..rows * groups)
            .map(|_| bf16::from_f32(rng.gen_range(-1.0f32..0.0)))
            .collect();
        QuantWeights {
            codes: Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&codes),
                &[rows, words],
                DType::U32,
            )
            .expect("q4 codes"),
            scales: Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&scales),
                &[rows, groups],
                DType::BF16,
            )
            .expect("q4 scales"),
            biases: Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&biases),
                &[rows, groups],
                DType::BF16,
            )
            .expect("q4 biases"),
            group_size: gs,
            bits: 4,
            lora: None,
        }
    };
    let q4_stacks: Vec<(QuantWeights, QuantWeights, QuantWeights)> = (0..layers)
        .map(|_| {
            (
                mk_q4(&mut rng, e4 * inter4, h4),
                mk_q4(&mut rng, e4 * inter4, h4),
                mk_q4(&mut rng, e4 * h4, inter4),
            )
        })
        .collect();
    let q4_inputs: Vec<SmallmInputs> = (0..routings)
        .map(|_| smallm_inputs(&ctx, &mut rng, e4, h4, h4, 1, top_k4, "random"))
        .collect();
    let ea4 = Tensor::zeros(&ctx, &[top_k4, inter4], DType::BF16).expect("ea4");
    let out4 = Tensor::zeros(&ctx, &[h4], DType::BF16).expect("out4");
    let q4_gu_us = time_us(&|pass, i| {
        let (gate, up, _) = &q4_stacks[i % layers];
        let inp = &q4_inputs[i % routings];
        moe_gather_gemv_gate_up(
            &ctx,
            pass,
            gate,
            up,
            inter4,
            &inp.x,
            &inp.indices,
            &ea4,
        )
        .unwrap();
        pass.level_barrier(&[&ea4]).unwrap();
    });
    let q4_dn_us = time_us(&|pass, i| {
        let (_, _, down) = &q4_stacks[i % layers];
        let inp = &q4_inputs[i % routings];
        moe_gather_gemv_down_combine(
            &ctx,
            pass,
            down,
            h4,
            &ea4,
            &inp.indices,
            &inp.scores,
            Some((&inp.shared_out, &sh_gate)),
            &out4,
        )
        .unwrap();
        pass.level_barrier(&[&out4]).unwrap();
    });
    let q4_bytes = |rows: usize, k: usize| (rows * k / 2 + 4 * rows * k / gs) as f64;
    let q4_gu_b = top_k4 as f64 * 2.0 * q4_bytes(inter4, h4);
    let q4_dn_b = top_k4 as f64 * q4_bytes(h4, inter4);
    eprintln!(
        "HILLCLIMB_METRIC name=q4_gate_up us={q4_gu_us:.3} gbps={:.2}",
        q4_gu_b / (q4_gu_us * 1e3)
    );
    eprintln!(
        "HILLCLIMB_METRIC name=q4_down_combine us={q4_dn_us:.3} gbps={:.2}",
        q4_dn_b / (q4_dn_us * 1e3)
    );
    let total_us = q8_pair + q4_gu_us + q4_dn_us;
    eprintln!(
        "HILLCLIMB_METRIC name=total us={total_us:.3} gbps={:.2}",
        (q8_gu_b + q8_dn_b + q4_gu_b + q4_dn_b) / (total_us * 1e3)
    );
}

/// CPU-reference verification of the sorted packed NAX Q8 MoE pipeline
/// (`moe_sort_tiles_t16` -> `moe_sorted_nax_gate_up` -> `moe_sorted_nax_down`
/// -> `moe_combine_rows_gate_add`) across `m = 16, 20, 24, 32, 48, 64`,
/// including disjoint `1 pair/expert`, duplicate experts (`> 16` rows splitting
/// across multiple tiles), and `slot_table` remapping.
#[cfg(target_os = "linux")]
#[test]
fn sorted_nax_q8_matches_cpu_ref_wide_m_and_routing_patterns() {
    let ctx = MetalContext::new().expect("context");
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x50a7_0008);
    let (e, h, inter, gs, top_k) = (128usize, 128usize, 64usize, 64usize, 4usize);
    let gate = random_q8_stack(&ctx, &mut rng, e * inter, h, gs);
    let up = random_q8_stack(&ctx, &mut rng, e * inter, h, gs);
    let down = random_q8_stack(&ctx, &mut rng, e * h, inter, gs);
    let gate_f32: Vec<Vec<f32>> =
        (0..e).map(|ei| gate.dequant_expert(ei, inter)).collect();
    let up_f32: Vec<Vec<f32>> = (0..e).map(|ei| up.dequant_expert(ei, inter)).collect();
    let down_f32: Vec<Vec<f32>> = (0..e).map(|ei| down.dequant_expert(ei, h)).collect();

    // Reverse slot table to exercise expert-cache remapping.
    let remap_vec: Vec<u32> = (0..e as u32).rev().collect();
    let remap_t =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&remap_vec), &[e], DType::U32)
            .expect("remap");

    let cases: &[(usize, &str, bool)] = &[
        (16, "disjoint_1pair", false),
        (20, "random", false),
        (24, "duplicate_hot", false),
        (32, "random", true),
        (48, "duplicate_hot", false),
        (64, "random", false),
    ];

    for &(m, mode, use_remap) in cases {
        let s = m * top_k;
        let x_f32 = random_vec(&mut rng, m * h, -1.0, 1.0);
        let shared_f32 = random_vec(&mut rng, m * h, -1.0, 1.0);
        let sgate_f32 = random_vec(&mut rng, m, -3.0, 3.0);
        let scores_f32 = random_vec(&mut rng, s, 0.05, 0.5);
        let mut indices = Vec::with_capacity(s);
        match mode {
            "disjoint_1pair" => {
                // Every routed pair hits a unique expert -> exactly 1 pair/expert.
                assert!(s <= e);
                for i in 0..s {
                    indices.push(((i * 7 + 3) % e) as u32);
                }
            }
            "duplicate_hot" => {
                // Concentrate heavy traffic on expert 0 (>16 rows -> multi-tile
                // split + tail tile) while leaving other experts at 1..3 pairs.
                for r in 0..m {
                    indices.push(0); // m pairs on expert 0!
                    indices.push(((r % 3) + 1) as u32);
                    indices.push(((r + 10) % e) as u32);
                    indices.push(((r * 5 + 31) % e) as u32);
                }
            }
            _ => {
                for _ in 0..m {
                    let mut chosen = Vec::with_capacity(top_k);
                    while chosen.len() < top_k {
                        let cand = rng.gen_range(0..e as u32);
                        if !chosen.contains(&cand) {
                            chosen.push(cand);
                        }
                    }
                    indices.extend(chosen);
                }
            }
        }

        let t_x = Tensor::from_f32_as_bf16(&ctx, &x_f32, &[m, h]).expect("x");
        let t_idx = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&indices),
            &[m, top_k],
            DType::U32,
        )
        .expect("idx");
        let t_scores =
            Tensor::from_f32(&ctx, &scores_f32, &[m, top_k]).expect("scores");
        let t_sh =
            Tensor::from_f32_as_bf16(&ctx, &shared_f32, &[m, h]).expect("shared");
        let t_sg = Tensor::from_f32_as_bf16(&ctx, &sgate_f32, &[m]).expect("sgate");
        let max_tiles = moe_sorted_nax_max_tiles(s, e);
        let t_ids_sorted = Tensor::zeros(&ctx, &[s], DType::U32).expect("ids_sorted");
        let t_slot_of = Tensor::zeros(&ctx, &[m, top_k], DType::U32).expect("slot_of");
        let t_small_tiles =
            Tensor::zeros(&ctx, &[max_tiles * 4], DType::U32).expect("small_tiles");
        let t_nax_tiles =
            Tensor::zeros(&ctx, &[max_tiles * 4], DType::U32).expect("nax_tiles");
        let t_indirect =
            Tensor::zeros(&ctx, &[MOE_SORTED_INDIRECT_WORDS], DType::U32).expect("ind");
        let t_ea = Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("ea");
        let t_ed = Tensor::zeros(&ctx, &[s, h], DType::BF16).expect("ed");
        let t_out = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out");

        // Verify both hybrid (small_max_rows=4 -> exercises uvec4 1..=4 + NAX >4)
        // and pure-NAX (small_max_rows=0 -> exercises NAX from 1 pair/expert).
        for small_max in [moe_sorted_small_max_rows(&ctx, 8, 8), 0usize] {
            let pass = ctx.begin_concurrent().expect("pass");
            let plan = moe_sort_tiles_t16(
                &ctx,
                &pass,
                &t_idx,
                use_remap.then_some(&remap_t),
                &t_ids_sorted,
                &t_slot_of,
                &t_small_tiles,
                &t_nax_tiles,
                &t_indirect,
                e,
                top_k,
                inter,
                h,
                small_max,
            )
            .expect("sort_tiles_t16");
            assert_eq!(plan.max_tiles, max_tiles);
            pass.memory_barrier_indirect().expect("b1");
            moe_sorted_nax_gate_up(
                &ctx,
                &pass,
                &gate.w,
                &up.w,
                inter,
                &t_x,
                &t_ids_sorted,
                &t_ea,
                &t_small_tiles,
                &t_nax_tiles,
                &t_indirect,
                plan,
            )
            .expect("sorted_nax_gate_up");
            pass.level_barrier(&[&t_ea]).expect("b2");
            moe_sorted_nax_down(
                &ctx,
                &pass,
                &down.w,
                h,
                &t_ea,
                &t_ed,
                &t_small_tiles,
                &t_nax_tiles,
                &t_indirect,
                s,
                plan,
            )
            .expect("sorted_nax_down");
            pass.level_barrier(&[&t_ed]).expect("b3");
            moe_combine_rows_gate_add(
                &ctx, &pass, &t_ed, &t_slot_of, &t_scores, &t_sh, &t_sg, &t_out, top_k,
            )
            .expect("combine");
            pass.commit_wait().expect("commit");

            let got_ea = t_ea.to_f32().expect("read ea");
            let slot_of_host = t_slot_of.to_u32().expect("read slot_of");
            let rx = cpu_ref::round_bf16(&x_f32);
            let rsh = cpu_ref::round_bf16(&shared_f32);
            let rsg = cpu_ref::round_bf16(&sgate_f32);
            let mut expected_ea = vec![0.0f32; s * inter];
            let mut expected = vec![0.0f32; m * h];
            for row in 0..m {
                let mut acc = vec![0.0f32; h];
                for kk in 0..top_k {
                    let raw_e = indices[row * top_k + kk] as usize;
                    let ex = if use_remap { remap_vec[raw_e] as usize } else { raw_e };
                    let sc = scores_f32[row * top_k + kk];
                    let sl = slot_of_host[row * top_k + kk] as usize;
                    let mut ea_row = vec![0.0f32; inter];
                    for j in 0..inter {
                        let mut g = 0.0f32;
                        let mut u = 0.0f32;
                        for k0 in 0..h {
                            let xv = rx[row * h + k0];
                            g += xv * gate_f32[ex][j * h + k0];
                            u += xv * up_f32[ex][j * h + k0];
                        }
                        let gb = bf16::from_f32(g).to_f32();
                        let ub = bf16::from_f32(u).to_f32();
                        ea_row[j] =
                            bf16::from_f32((gb / (1.0 + (-gb).exp())) * ub).to_f32();
                        expected_ea[sl * inter + j] = ea_row[j];
                    }
                    for c in 0..h {
                        let mut d = 0.0f32;
                        for j in 0..inter {
                            d += ea_row[j] * down_f32[ex][c * inter + j];
                        }
                        acc[c] += sc * bf16::from_f32(d).to_f32();
                    }
                }
                let sg_w = 1.0 / (1.0 + (-rsg[row]).exp());
                for c in 0..h {
                    expected[row * h + c] =
                        bf16::from_f32(acc[c]).to_f32() + sg_w * rsh[row * h + c];
                }
            }
            let ea_scale = expected_ea.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            cpu_ref::assert_close(
                &got_ea,
                &expected_ea,
                (3e-2f32).max(2e-2 * ea_scale),
                2e-2,
            );
            let got = t_out.to_f32().expect("read out");
            let out_scale = expected.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            cpu_ref::assert_close(
                &got,
                &expected,
                (3e-2f32).max(2e-2 * out_scale),
                2e-2,
            );

            // For m=16 disjoint 1-pair/expert on the uvec4 Q8 fast path, verify
            // bit-exact parity against moe_smallm_chunked.
            if m == 16 && mode == "disjoint_1pair" && small_max > 0 {
                let sm_ea =
                    Tensor::zeros(&ctx, &[s, inter], DType::BF16).expect("smea");
                let sm_out = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("smout");
                let pass = ctx.begin_concurrent().expect("sm pass");
                moe_smallm_chunked(
                    &ctx, &pass, &gate.w, &up.w, &down.w, h, inter, &t_x, &t_idx,
                    &t_scores, &sm_ea, &t_sh, &t_sg, &sm_out, m, top_k,
                )
                .expect("smallm chunked");
                pass.commit_wait().expect("sm commit");
                assert_eq!(
                    t_out.contents(),
                    sm_out.contents(),
                    "uvec4 Q8 1-pair/expert must be bit-identical to moe_smallm_chunked"
                );
            }
        }
    }
}

/// CPU-reference verification of `moe_sorted_nax_{q8,q4}_{gate_up,down}` on
/// odd `N` (`N = 1, 17, 33, 65`) and tail tiles (`rows = 1, 5, 17, 19`).
#[cfg(target_os = "linux")]
#[test]
fn sorted_nax_odd_n_and_tail_tiles_match_cpu_ref() {
    let ctx = MetalContext::new().expect("context");
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x50a7_0dd1);
    let (e, k_in, gs, top_k) = (16usize, 128usize, 64usize, 2usize);

    for bits in [8usize, 4usize] {
        for &n_odd in &[1usize, 17usize, 33usize, 65usize] {
            let (gate_w, gate_f32, up_w, up_f32, down_w, down_f32) = if bits == 8 {
                let g = random_q8_stack(&ctx, &mut rng, e * n_odd, k_in, gs);
                let u = random_q8_stack(&ctx, &mut rng, e * n_odd, k_in, gs);
                let d = random_q8_stack(&ctx, &mut rng, e * n_odd, k_in, gs);
                let gf: Vec<Vec<f32>> =
                    (0..e).map(|ei| g.dequant_expert(ei, n_odd)).collect();
                let uf: Vec<Vec<f32>> =
                    (0..e).map(|ei| u.dequant_expert(ei, n_odd)).collect();
                let df: Vec<Vec<f32>> =
                    (0..e).map(|ei| d.dequant_expert(ei, n_odd)).collect();
                (g.w, gf, u.w, uf, d.w, df)
            } else {
                let (gw, gf_all) =
                    random_quant_stack(&ctx, &mut rng, e * n_odd, k_in, gs);
                let (uw, uf_all) =
                    random_quant_stack(&ctx, &mut rng, e * n_odd, k_in, gs);
                let (dw, df_all) =
                    random_quant_stack(&ctx, &mut rng, e * n_odd, k_in, gs);
                let split = |all: Vec<f32>| -> Vec<Vec<f32>> {
                    (0..e)
                        .map(|ei| {
                            all[ei * n_odd * k_in..(ei + 1) * n_odd * k_in].to_vec()
                        })
                        .collect()
                };
                (gw, split(gf_all), uw, split(uf_all), dw, split(df_all))
            };

            // m = 19 -> expert 0 gets 19 pairs (16 + 3 tail tile), expert 1.. gets 1 pair each.
            let m = 19usize;
            let s = m * top_k;
            let mut indices = Vec::with_capacity(s);
            for r in 0..m {
                indices.push(0u32);
                indices.push((1 + (r % (e - 1))) as u32);
            }
            let x_f32 = random_vec(&mut rng, m * k_in, -1.0, 1.0);
            let ea_in_f32 = random_vec(&mut rng, s * k_in, -1.0, 1.0);

            let t_x = Tensor::from_f32_as_bf16(&ctx, &x_f32, &[m, k_in]).expect("x");
            let t_ea_in =
                Tensor::from_f32_as_bf16(&ctx, &ea_in_f32, &[s, k_in]).expect("ea_in");
            let t_idx = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&indices),
                &[m, top_k],
                DType::U32,
            )
            .expect("idx");
            let max_tiles = moe_sorted_nax_max_tiles(s, e);
            let t_ids = Tensor::zeros(&ctx, &[s], DType::U32).expect("ids");
            let t_slot_of =
                Tensor::zeros(&ctx, &[m, top_k], DType::U32).expect("slot_of");
            let t_small_tiles =
                Tensor::zeros(&ctx, &[max_tiles * 4], DType::U32).expect("small_tiles");
            let t_nax_tiles =
                Tensor::zeros(&ctx, &[max_tiles * 4], DType::U32).expect("nax_tiles");
            let t_indirect =
                Tensor::zeros(&ctx, &[MOE_SORTED_INDIRECT_WORDS], DType::U32)
                    .expect("ind");
            let t_gu_out =
                Tensor::zeros(&ctx, &[s, n_odd], DType::BF16).expect("gu_out");
            let t_dn_out =
                Tensor::zeros(&ctx, &[s, n_odd], DType::BF16).expect("dn_out");

            let modes: &[usize] =
                if bits == 8 && ctx.shader_int8() { &[4, 0] } else { &[0] };
            for &small_max in modes {
                let pass = ctx.begin_concurrent().expect("pass");
                let plan = moe_sort_tiles_t16(
                    &ctx,
                    &pass,
                    &t_idx,
                    None,
                    &t_ids,
                    &t_slot_of,
                    &t_small_tiles,
                    &t_nax_tiles,
                    &t_indirect,
                    e,
                    top_k,
                    n_odd,
                    n_odd,
                    small_max,
                )
                .expect("sort");
                pass.memory_barrier_indirect().expect("b1");
                moe_sorted_nax_gate_up(
                    &ctx,
                    &pass,
                    &gate_w,
                    &up_w,
                    n_odd,
                    &t_x,
                    &t_ids,
                    &t_gu_out,
                    &t_small_tiles,
                    &t_nax_tiles,
                    &t_indirect,
                    plan,
                )
                .expect("gu");
                moe_sorted_nax_down(
                    &ctx,
                    &pass,
                    &down_w,
                    n_odd,
                    &t_ea_in,
                    &t_dn_out,
                    &t_small_tiles,
                    &t_nax_tiles,
                    &t_indirect,
                    s,
                    plan,
                )
                .expect("dn");
                pass.commit_wait().expect("commit");

                let slot_of_host = t_slot_of.to_u32().expect("slot_of");
                let rx = cpu_ref::round_bf16(&x_f32);
                let rea = cpu_ref::round_bf16(&ea_in_f32);
                let mut exp_gu = vec![0.0f32; s * n_odd];
                let mut exp_dn = vec![0.0f32; s * n_odd];
                for p in 0..s {
                    let row = p / top_k;
                    let ex = indices[p] as usize;
                    let sl = slot_of_host[p] as usize;
                    for j in 0..n_odd {
                        let mut g = 0.0f32;
                        let mut u = 0.0f32;
                        let mut d = 0.0f32;
                        for k0 in 0..k_in {
                            let xv = rx[row * k_in + k0];
                            g += xv * gate_f32[ex][j * k_in + k0];
                            u += xv * up_f32[ex][j * k_in + k0];
                            d += rea[sl * k_in + k0] * down_f32[ex][j * k_in + k0];
                        }
                        let gb = bf16::from_f32(g).to_f32();
                        let ub = bf16::from_f32(u).to_f32();
                        exp_gu[sl * n_odd + j] = (gb / (1.0 + (-gb).exp())) * ub;
                        exp_dn[sl * n_odd + j] = d;
                    }
                }
                cpu_ref::assert_close(
                    &t_gu_out.to_f32().expect("gu"),
                    &exp_gu,
                    3e-2,
                    3e-2,
                );
                cpu_ref::assert_close(
                    &t_dn_out.to_f32().expect("dn"),
                    &exp_dn,
                    3e-2,
                    3e-2,
                );
            }
        }
    }
}

/// Verifies `moe_combine_rows_gate_add_hc_inject` is bit-identical to
/// `moe_combine_rows_gate_add` followed by `hc_inject_bf16`.
#[cfg(target_os = "linux")]
#[test]
fn combine_rows_gate_add_hc_inject_matches_unfused_bits() {
    use crate::kernels::hc::hc_inject_bf16;

    let ctx = MetalContext::new().expect("context");
    let mut rng = StdRng::seed_from_u64(0xc0ab_1e4c);
    let (m, h, top_k, g) = (24usize, 128usize, 8usize, 4usize);
    let s = m * top_k;
    let ed = Tensor::from_f32_as_bf16(
        &ctx,
        &random_vec(&mut rng, s * h, -1.0, 1.0),
        &[s, h],
    )
    .expect("ed");
    let slots_host: Vec<u32> = (0..s as u32).rev().collect();
    let slots = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&slots_host),
        &[m, top_k],
        DType::U32,
    )
    .expect("slots");
    let scores =
        Tensor::from_f32(&ctx, &random_vec(&mut rng, s, 0.05, 0.5), &[m, top_k])
            .expect("scores");
    let shared = Tensor::from_f32_as_bf16(
        &ctx,
        &random_vec(&mut rng, m * h, -1.0, 1.0),
        &[m, h],
    )
    .expect("shared");
    let gate =
        Tensor::from_f32_as_bf16(&ctx, &random_vec(&mut rng, m, -1.0, 1.0), &[m])
            .expect("gate");
    let inj = Tensor::from_f32_as_bf16(
        &ctx,
        &random_vec(&mut rng, m * g, -1.0, 1.0),
        &[m, g],
    )
    .expect("inj");
    let hyper_init = random_vec(&mut rng, m * g * h, -1.0, 1.0);
    let hyper_ref =
        Tensor::from_f32_as_bf16(&ctx, &hyper_init, &[m, g * h]).expect("href");
    let hyper_fused =
        Tensor::from_f32_as_bf16(&ctx, &hyper_init, &[m, g * h]).expect("hfused");
    let out_tmp = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out_tmp");

    let pass = ctx.begin_concurrent().expect("pass");
    moe_combine_rows_gate_add(
        &ctx, &pass, &ed, &slots, &scores, &shared, &gate, &out_tmp, top_k,
    )
    .expect("unfused combine");
    pass.level_barrier(&[&out_tmp]).expect("b");
    hc_inject_bf16(&ctx, &pass, &hyper_ref, &out_tmp, &inj, h, g).expect("hc");
    moe_combine_rows_gate_add_hc_inject(
        &ctx,
        &pass,
        &ed,
        &slots,
        &scores,
        &shared,
        &gate,
        &hyper_fused,
        &inj,
        g,
        top_k,
    )
    .expect("fused combine");
    pass.commit_wait().expect("commit");

    assert_eq!(hyper_fused.contents(), hyper_ref.contents());
}

/// Micro-kernel timing probe comparing Q8 `moe_smallm_chunked`, `Grouped(T32Sg4)`
/// BF16 NAX, `Grouped(T32Sg4)` INT8 NAX, and our new Sorted Packed NAX (`T = 16`)
/// at Qwen4-35B-A3B `oQ8e` dims (`E=256, H=2048, inter=512, top_k=8, GS=64`)
/// across `m = 8, 12, 16, 20, 24, 32, 48, 64, 128`.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn sorted_nax_q8_verify_timing() {
    use crate::kernels::elementwise::gather_rows_bf16;
    use crate::kernels::quant::{
        MoeTile, gather_quant_i8_g32, gemm_q8_grouped_nt, gemm_quant_grouped_i8_nt,
        silu_mul_quant_i8_g32,
    };

    let ctx = MetalContext::new().expect("context");
    if !ctx.matrix_units() {
        eprintln!("skipping sorted_nax_q8_verify_timing: no matrix units");
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x50a7_cafe);
    let (e, h, inter, gs, top_k) = (256usize, 2048usize, 512usize, 64usize, 8usize);
    let layers = 4usize;
    let stacks: Vec<(QuantWeights, QuantWeights, QuantWeights)> = (0..layers)
        .map(|_| {
            (
                random_q8_stack_gpu(&ctx, &mut rng, e * inter, h, gs),
                random_q8_stack_gpu(&ctx, &mut rng, e * inter, h, gs),
                random_q8_stack_gpu(&ctx, &mut rng, e * h, inter, gs),
            )
        })
        .collect();

    let max_m = 128usize;
    let max_s = max_m * top_k;
    let tile = MoeTile::T32Sg4;
    let max_cap = max_s.div_ceil(tile.rows()) + e.min(max_s);
    let counts = Tensor::zeros(&ctx, &[e], DType::U32).expect("counts");
    let cursors = Tensor::zeros(&ctx, &[e], DType::U32).expect("cursors");
    let offsets = Tensor::zeros(&ctx, &[e + 1], DType::U32).expect("offsets");
    let tile_offsets = Tensor::zeros(&ctx, &[e + 1], DType::U32).expect("tile_offsets");
    let ids_sorted = Tensor::zeros(&ctx, &[max_s], DType::U32).expect("ids_sorted");
    let slot_of = Tensor::zeros(&ctx, &[max_m, top_k], DType::U32).expect("slot_of");
    let blocks_gu =
        Tensor::zeros(&ctx, &[max_cap * (inter / 64) * 4], DType::U32).expect("bgu");
    let blocks_dn =
        Tensor::zeros(&ctx, &[max_cap * (h / 64) * 4], DType::U32).expect("bdn");
    let gx = Tensor::zeros(&ctx, &[max_s, h], DType::BF16).expect("gx");
    let eg = Tensor::zeros(&ctx, &[max_s, inter], DType::BF16).expect("eg");
    let eu = Tensor::zeros(&ctx, &[max_s, inter], DType::BF16).expect("eu");
    let ea = Tensor::zeros(&ctx, &[max_s, inter], DType::BF16).expect("ea");
    let ed = Tensor::zeros(&ctx, &[max_s, h], DType::BF16).expect("ed");
    let out = Tensor::zeros(&ctx, &[max_m, h], DType::BF16).expect("out");

    let time_us = |iters: usize, f: &dyn Fn(&ComputePass<'_>, usize)| -> f64 {
        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let pass = ctx.begin_concurrent().expect("pass");
            for i in 0..iters {
                f(&pass, i);
            }
            let t0 = std::time::Instant::now();
            let done = pass.commit().expect("commit").wait_retain().expect("wait");
            let secs = done
                .timing()
                .ok()
                .map(|t| t.gpu_end_secs - t.gpu_start_secs)
                .filter(|&s| s > 0.0)
                .unwrap_or_else(|| t0.elapsed().as_secs_f64());
            samples.push(secs * 1e6 / iters as f64);
        }
        samples.sort_by(f64::total_cmp);
        samples[samples.len() / 2]
    };

    eprintln!(
        "Qwen4-35B oQ8e MoE verify timing (E={e}, H={h}, I={inter}, K={top_k}, SG={}, small_max={}):",
        moe_sorted_nax_sg(&ctx),
        moe_sorted_small_max_rows(&ctx, 8, 8),
    );
    for &m in &[8usize, 12, 16, 20, 24, 32, 48, 64, 128] {
        let s = m * top_k;
        let inp = smallm_inputs(&ctx, &mut rng, e, h, h, m, top_k, "random");
        let idx_host = inp.indices.to_u32().expect("idx");
        let mut uniq = idx_host.clone();
        uniq.sort_unstable();
        uniq.dedup();
        let active_e = uniq.len();

        let cap = s.div_ceil(tile.rows()) + e.min(s);
        let ids_v = ids_sorted.view(0, &[s]).expect("ids_v");
        let slot_v = slot_of.view(0, &[m, top_k]).expect("slot_v");
        let bgu_v = blocks_gu.view(0, &[cap * (inter / 64) * 4]).expect("bgu_v");
        let bdn_v = blocks_dn.view(0, &[cap * (h / 64) * 4]).expect("bdn_v");
        let gx_v = gx.view(0, &[s, h]).expect("gx_v");
        let eg_v = eg.view(0, &[s, inter]).expect("eg_v");
        let eu_v = eu.view(0, &[s, inter]).expect("eu_v");
        let ea_v = ea.view(0, &[s, inter]).expect("ea_v");
        let ed_v = ed.view(0, &[s, h]).expect("ed_v");
        let out_v = out.view(0, &[m, h]).expect("out_v");
        let ind_v = tile_offsets.view(0, &[MOE_SORTED_INDIRECT_WORDS]).expect("ind_v");
        let small_max = moe_sorted_small_max_rows(&ctx, 8, 8);
        let iters = if m <= 24 { 16 } else { 8 };

        let smallm_us = if m <= MOE_SMALLM_MAX_M {
            Some(time_us(iters, &|pass, i| {
                let (gate, up, down) = &stacks[i % layers];
                moe_smallm_gate_up(
                    &ctx,
                    pass,
                    gate,
                    up,
                    inter,
                    &inp.x,
                    &inp.indices,
                    &ea_v,
                    top_k,
                )
                .unwrap();
                pass.level_barrier(&[&ea_v]).unwrap();
                moe_smallm_down_combine(
                    &ctx,
                    pass,
                    down,
                    h,
                    &ea_v,
                    &inp.indices,
                    &inp.scores,
                    &inp.shared_out,
                    &inp.shared_gate,
                    &out_v,
                    top_k,
                )
                .unwrap();
                pass.level_barrier(&[&out_v]).unwrap();
            }))
        } else if m <= MOE_SMALLM_M16_MAX_M {
            Some(time_us(iters, &|pass, i| {
                let (gate, up, down) = &stacks[i % layers];
                moe_smallm_chunked(
                    &ctx,
                    pass,
                    gate,
                    up,
                    down,
                    h,
                    inter,
                    &inp.x,
                    &inp.indices,
                    &inp.scores,
                    &ea_v,
                    &inp.shared_out,
                    &inp.shared_gate,
                    &out_v,
                    m,
                    top_k,
                )
                .unwrap();
                pass.level_barrier(&[&out_v]).unwrap();
            }))
        } else {
            None
        };

        let grouped_bf16_us = time_us(iters, &|pass, i| {
            let (gate, up, down) = &stacks[i % layers];
            fill_zero_u32(&ctx, pass, &counts).unwrap();
            fill_zero_u32(&ctx, pass, &cursors).unwrap();
            pass.level_barrier(&[&counts, &cursors]).unwrap();
            moe_sort_slots(
                &ctx,
                pass,
                &MoeSortBuffers {
                    indices: &inp.indices,
                    counts: &counts,
                    cursors: &cursors,
                    offsets: &offsets,
                    tile_offsets: &tile_offsets,
                    ids_sorted: &ids_v,
                    slot_of: &slot_v,
                },
                e,
                top_k,
                tile.rows(),
            )
            .unwrap();
            pass.level_barrier(&[&ids_v, &offsets, &tile_offsets, &slot_v]).unwrap();
            gather_rows_bf16(&ctx, pass, &inp.x, &ids_v, &gx_v).unwrap();
            moe_build_blocks(
                &ctx,
                pass,
                &offsets,
                &tile_offsets,
                &bgu_v,
                None,
                e,
                inter,
                tile.rows(),
            )
            .unwrap();
            moe_build_blocks(
                &ctx,
                pass,
                &offsets,
                &tile_offsets,
                &bdn_v,
                None,
                e,
                h,
                tile.rows(),
            )
            .unwrap();
            pass.level_barrier(&[&gx_v, &bgu_v, &bdn_v]).unwrap();
            let nb_gu = cap * (inter / 64);
            let nb_dn = cap * (h / 64);
            gemm_q8_grouped_nt(&ctx, pass, &gx_v, gate, &eg_v, &bgu_v, nb_gu, tile)
                .unwrap();
            gemm_q8_grouped_nt(&ctx, pass, &gx_v, up, &eu_v, &bgu_v, nb_gu, tile)
                .unwrap();
            pass.level_barrier(&[&eg_v, &eu_v]).unwrap();
            silu_mul_bf16(&ctx, pass, &eg_v, &eu_v, &ea_v).unwrap();
            pass.level_barrier(&[&ea_v]).unwrap();
            gemm_q8_grouped_nt(&ctx, pass, &ea_v, down, &ed_v, &bdn_v, nb_dn, tile)
                .unwrap();
            pass.level_barrier(&[&ed_v]).unwrap();
            moe_combine_rows_gate_add(
                &ctx,
                pass,
                &ed_v,
                &slot_v,
                &inp.scores,
                &inp.shared_out,
                &inp.shared_gate,
                &out_v,
                top_k,
            )
            .unwrap();
            pass.level_barrier(&[&out_v]).unwrap();
        });

        let grouped_i8_us = if ctx.matrix16_int8() {
            Some(time_us(iters, &|pass, i| {
                let (gate, up, down) = &stacks[i % layers];
                fill_zero_u32(&ctx, pass, &counts).unwrap();
                fill_zero_u32(&ctx, pass, &cursors).unwrap();
                pass.level_barrier(&[&counts, &cursors]).unwrap();
                moe_sort_slots(
                    &ctx,
                    pass,
                    &MoeSortBuffers {
                        indices: &inp.indices,
                        counts: &counts,
                        cursors: &cursors,
                        offsets: &offsets,
                        tile_offsets: &tile_offsets,
                        ids_sorted: &ids_v,
                        slot_of: &slot_v,
                    },
                    e,
                    top_k,
                    tile.rows(),
                )
                .unwrap();
                pass.level_barrier(&[&ids_v, &offsets, &tile_offsets, &slot_v])
                    .unwrap();
                gather_quant_i8_g32(&ctx, pass, &inp.x, &ids_v, &gx_v, s, h).unwrap();
                moe_build_blocks(
                    &ctx,
                    pass,
                    &offsets,
                    &tile_offsets,
                    &bgu_v,
                    None,
                    e,
                    inter,
                    tile.rows(),
                )
                .unwrap();
                moe_build_blocks(
                    &ctx,
                    pass,
                    &offsets,
                    &tile_offsets,
                    &bdn_v,
                    None,
                    e,
                    h,
                    tile.rows(),
                )
                .unwrap();
                pass.level_barrier(&[&gx_v, &bgu_v, &bdn_v]).unwrap();
                let nb_gu = cap * (inter / 64);
                let nb_dn = cap * (h / 64);
                gemm_quant_grouped_i8_nt(
                    &ctx, pass, &gx_v, s, gate, &eg_v, &bgu_v, nb_gu, tile,
                )
                .unwrap();
                gemm_quant_grouped_i8_nt(
                    &ctx, pass, &gx_v, s, up, &eu_v, &bgu_v, nb_gu, tile,
                )
                .unwrap();
                pass.level_barrier(&[&eg_v, &eu_v]).unwrap();
                silu_mul_quant_i8_g32(&ctx, pass, &eg_v, &eu_v, &ea_v, s, inter)
                    .unwrap();
                pass.level_barrier(&[&ea_v]).unwrap();
                gemm_quant_grouped_i8_nt(
                    &ctx, pass, &ea_v, s, down, &ed_v, &bdn_v, nb_dn, tile,
                )
                .unwrap();
                pass.level_barrier(&[&ed_v]).unwrap();
                moe_combine_rows_gate_add(
                    &ctx,
                    pass,
                    &ed_v,
                    &slot_v,
                    &inp.scores,
                    &inp.shared_out,
                    &inp.shared_gate,
                    &out_v,
                    top_k,
                )
                .unwrap();
                pass.level_barrier(&[&out_v]).unwrap();
            }))
        } else {
            None
        };

        let sorted_nax_us = time_us(iters, &|pass, i| {
            let (gate, up, down) = &stacks[i % layers];
            let plan = moe_sort_tiles_t16(
                &ctx,
                pass,
                &inp.indices,
                None,
                &ids_v,
                &slot_v,
                &bgu_v,
                &bdn_v,
                &ind_v,
                e,
                top_k,
                inter,
                h,
                small_max,
            )
            .unwrap();
            pass.memory_barrier_indirect().unwrap();
            moe_sorted_nax_gate_up(
                &ctx, pass, gate, up, inter, &inp.x, &ids_v, &ea_v, &bgu_v, &bdn_v,
                &ind_v, plan,
            )
            .unwrap();
            pass.level_barrier(&[&ea_v]).unwrap();
            moe_sorted_nax_down(
                &ctx, pass, down, h, &ea_v, &ed_v, &bgu_v, &bdn_v, &ind_v, s, plan,
            )
            .unwrap();
            pass.level_barrier(&[&ed_v]).unwrap();
            moe_combine_rows_gate_add(
                &ctx,
                pass,
                &ed_v,
                &slot_v,
                &inp.scores,
                &inp.shared_out,
                &inp.shared_gate,
                &out_v,
                top_k,
            )
            .unwrap();
            pass.level_barrier(&[&out_v]).unwrap();
        });

        let sm_str =
            smallm_us.map_or_else(|| "    n/a".to_string(), |v| format!("{v:7.1}"));
        let i8_str =
            grouped_i8_us.map_or_else(|| "    n/a".to_string(), |v| format!("{v:7.1}"));
        let ref_us = grouped_i8_us.unwrap_or(grouped_bf16_us);
        let gain_vs_grouped = (1.0 - sorted_nax_us / ref_us) * 100.0;
        eprintln!(
            "m={m:3} (S={s:4}, active_E={active_e:3}, avg={:.2}/E): smallm={sm_str} us | grp_bf16={grouped_bf16_us:7.1} us | grp_i8={i8_str} us | sorted_nax={sorted_nax_us:7.1} us ({gain_vs_grouped:+.1}% vs grp_i8)",
            s as f64 / active_e as f64,
        );
    }
}
