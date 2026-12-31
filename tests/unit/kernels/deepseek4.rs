//! The DeepSeek V4 kernels against the CPU reference (`deepseek4::reference`).

use half::f16;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::cpu_ref::assert_close;
use crate::deepseek4::config::Config;
use crate::deepseek4::reference as r;
use crate::gguf::GgmlType;
use crate::kernels::glm53::{self as g, GemvLayout};
use crate::refops::{Mat, round_f16};

fn ctx() -> MetalContext {
    MetalContext::new().expect("metal context")
}

fn f32s(rng: &mut StdRng, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..n).map(|_| rng.gen_range(lo..hi)).collect()
}

fn run(ctx: &MetalContext, f: impl FnOnce(&ComputePass<'_>)) {
    let pass = ctx.begin().expect("pass");
    f(&pass);
    pass.commit_wait().expect("commit");
}

fn tensor(ctx: &MetalContext, v: &[f32]) -> Tensor {
    Tensor::from_f32(ctx, v, &[v.len()]).expect("tensor")
}

fn zeros(ctx: &MetalContext, n: usize, dt: DType) -> Tensor {
    Tensor::zeros(ctx, &[n], dt).expect("zeros")
}

fn u32s(ctx: &MetalContext, v: &[u32]) -> Tensor {
    Tensor::from_bytes(ctx, bytemuck::cast_slice(v), &[v.len()], DType::U32).unwrap()
}

fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| f16::from_f32(x).to_bits().to_le_bytes()).collect()
}

fn f16_tensor(ctx: &MetalContext, v: &[f32]) -> Tensor {
    Tensor::from_bytes(ctx, &f16_bytes(v), &[v.len()], DType::F16).unwrap()
}

fn f16_weight(ctx: &MetalContext, v: &[f32], cols: usize) -> (QWeight, Mat) {
    let rounded: Vec<f32> = v.iter().map(|&x| round_f16(x)).collect();
    let w =
        QWeight::from_bytes(ctx, &f16_bytes(v), GgmlType::F16, cols, v.len() / cols)
            .unwrap();
    (w, Mat { rows: v.len() / cols, cols, w: rounded })
}

fn bits_eq(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!(a.to_bits() == b.to_bits(), "{what}[{i}]: GPU {a:e}, CPU {b:e}");
    }
}

/// The F16 GEMV (DeepSeek's HC controls, compressors, indexer, router) for
/// every row count, plain and as sets.
#[test]
fn gemv_f16_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(401);
    for (cols, rows) in [(4096usize, 256usize), (16384, 24), (1024, 520), (4096, 64)] {
        let (w, cpu) = f16_weight(&ctx, &f32s(&mut rng, rows * cols, -0.1, 0.1), cols);
        for m in 1..=g::GEMV_MAX_ROWS_WIDE {
            let x = f32s(&mut rng, m * cols, -1.0, 1.0);
            let tx = tensor(&ctx, &x);
            let out = zeros(&ctx, m * rows, DType::F32);
            run(&ctx, |p| g::gemv(&ctx, p, &w, &tx, &out, m).unwrap());
            let want: Vec<f32> =
                (0..m).flat_map(|i| cpu.mv(&x[i * cols..(i + 1) * cols])).collect();
            assert_close(&out.to_f32().unwrap(), &want, 1e-4, 1e-4);
        }
    }
}

/// The prefill GEMM over F16 weights (operands rounded to bfloat).
#[test]
fn gemm_f16_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(402);
    let (cols, rows, m) = (1024usize, 256usize, 70usize);
    let (w, cpu) = f16_weight(&ctx, &f32s(&mut rng, rows * cols, -0.1, 0.1), cols);
    let x = f32s(&mut rng, m * cols, -1.0, 1.0);
    let tx = tensor(&ctx, &x);
    let out = zeros(&ctx, m * rows, DType::F32);
    run(&ctx, |p| g::gemm(&ctx, p, &w, &tx, &out, m).unwrap());
    let want: Vec<f32> =
        (0..m).flat_map(|i| cpu.mv(&x[i * cols..(i + 1) * cols])).collect();
    // bfloat operands: ~2^-8 relative per product.
    assert_close(&out.to_f32().unwrap(), &want, 2e-2, 2e-2);
}

/// The grouped output projection is the GEMV with one input vector per
/// group of 1 024 rows.
#[test]
fn grouped_output_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(403);
    let (groups, rank, cols) = (8usize, 1024usize, 4096usize);
    let raw: Vec<u8> = {
        let mut b: Vec<u8> =
            (0..groups * rank * cols / 32 * 34).map(|_| rng.r#gen()).collect();
        for blk in b.chunks_exact_mut(34) {
            blk[..2].copy_from_slice(
                &f16::from_f32(rng.gen_range(0.001..0.01)).to_bits().to_le_bytes(),
            );
        }
        b
    };
    let w =
        QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, cols, groups * rank).unwrap();
    let mut wf = vec![0f32; groups * rank * cols];
    crate::gguf::dequantize(GgmlType::Q8_0, &raw, &mut wf).unwrap();
    let cpu = Mat { rows: groups * rank, cols, w: wf };
    for m in [1usize, 4, 6, 8] {
        let x = f32s(&mut rng, m * groups * cols, -1.0, 1.0);
        let tx = tensor(&ctx, &x);
        let out = zeros(&ctx, m * groups * rank, DType::F32);
        let l = GemvLayout {
            x_group: rank,
            x_row_stride: groups * cols,
            y_row_stride: groups * rank,
        };
        run(&ctx, |p| g::gemv_with(&ctx, p, &w, &tx, &out, m, l).unwrap());
        let want: Vec<f32> = (0..m)
            .flat_map(|i| {
                cpu.mv_grouped(&x[i * groups * cols..(i + 1) * groups * cols], rank)
            })
            .collect();
        assert_close(&out.to_f32().unwrap(), &want, 1e-3, 1e-4);
    }
}

#[test]
fn embed_f16_reads_the_table() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(404);
    let (vocab, hidden) = (50usize, 4096usize);
    let table = f32s(&mut rng, vocab * hidden, -1.0, 1.0);
    let (w, cpu) = f16_weight(&ctx, &table, hidden);
    let toks = [7u32, 0, 49];
    let out = zeros(&ctx, toks.len() * 4 * hidden, DType::F32);
    run(&ctx, |p| embed(&ctx, p, &w, &u32s(&ctx, &toks), &out, toks.len()).unwrap());
    let want: Vec<f32> =
        toks.iter().flat_map(|&t| cpu.row(t as usize).repeat(4)).collect();
    bits_eq(&out.to_f32().unwrap(), &want, "embedding");
}

fn tables(c: &Config, lo: usize, n: usize) -> (Vec<f32>, Vec<f32>) {
    (rope_table(&c.rope(0), lo, n), rope_table(&c.rope(2), lo, n))
}

/// Query norm + RoPE, the inverse rotation, and the KV store, at positions
/// past the YaRN context too.
#[test]
fn head_ops_and_kv_store_match_cpu() {
    let ctx = ctx();
    let c = Config::deepseek4_flash();
    let mut rng = StdRng::seed_from_u64(405);
    for pos0 in [0usize, 5, 70_000] {
        let m = 3;
        let (plain, yarn) = tables(&c, pos0, m);
        for (il, table) in [(0usize, &plain), (2, &yarn)] {
            let rope = c.rope(il);
            let tt = tensor(&ctx, table);
            let heads = 8;
            let x = f32s(&mut rng, m * heads * 512, -2.0, 2.0);
            let tx = tensor(&ctx, &x);
            run(&ctx, |p| {
                head_norm_rope(
                    &ctx,
                    p,
                    &tx,
                    &tt,
                    0,
                    m,
                    heads,
                    512,
                    64,
                    1e-6,
                    HeadOp::NormRope,
                )
                .unwrap()
            });
            let mut want = x.clone();
            for i in 0..m {
                let row = &mut want[i * heads * 512..(i + 1) * heads * 512];
                r::head_rmsnorm(row, 512, 1e-6);
                r::rope_tail(row, 512, &rope, pos0 + i, false);
            }
            assert_close(&tx.to_f32().unwrap(), &want, 1e-5, 1e-5);
            run(&ctx, |p| {
                head_norm_rope(
                    &ctx,
                    p,
                    &tx,
                    &tt,
                    0,
                    m,
                    heads,
                    512,
                    64,
                    0.0,
                    HeadOp::InverseRope,
                )
                .unwrap()
            });
            for i in 0..m {
                let row = &mut want[i * heads * 512..(i + 1) * heads * 512];
                r::rope_tail(row, 512, &rope, pos0 + i, true);
            }
            assert_close(&tx.to_f32().unwrap(), &want, 1e-5, 1e-5);

            // KV: magnitudes over a few decades, as rmsnorm'd rows times
            // their norm weight are.
            let kv: Vec<f32> = (0..m * 512)
                .map(|_| {
                    rng.gen_range(-1.0f32..1.0) * 10f32.powf(rng.gen_range(-2.0..1.5))
                })
                .collect();
            let tkv = tensor(&ctx, &kv);
            let run_t = zeros(&ctx, m * 512, DType::F16);
            run(&ctx, |p| kv_store(&ctx, p, &tkv, &run_t, &tt, 0, m).unwrap());
            let mut want = kv.clone();
            for i in 0..m {
                let row = &mut want[i * 512..(i + 1) * 512];
                r::rope_tail(row, 512, &rope, pos0 + i, false);
                r::fp8_kv_qat(row, 64);
            }
            bits_eq(&tkv.to_f32().unwrap(), &want, "kv after FP8");
            let w16: Vec<f32> = want.iter().map(|&v| round_f16(v)).collect();
            bits_eq(&run_t.to_f32().unwrap(), &w16, "kv f16 copy");
        }
    }
}

/// A compressor fed in steps of mixed sizes (decode rows, verify rows, a
/// prompt run longer than the ring) emits the reference's rows, for both
/// ratios and both caches.
#[test]
fn compressor_matches_cpu_across_steps() {
    let ctx = ctx();
    let c = Config::deepseek4_flash();
    let mut rng = StdRng::seed_from_u64(406);
    for (ratio, dim, indexer) in
        [(4usize, 512usize, false), (4, 128, true), (128, 512, false)]
    {
        let lanes = if ratio == 4 { 2 } else { 1 };
        let w = lanes * dim;
        let total = 3 * ratio + 300;
        let kv = f32s(&mut rng, total * w, -1.0, 1.0);
        let sc = f32s(&mut rng, total * w, -3.0, 3.0);
        let ape = f32s(&mut rng, ratio * w, -1.0, 1.0);
        let ape16: Vec<f32> = ape.iter().map(|&v| round_f16(v)).collect();
        let norm = f32s(&mut rng, dim, 0.5, 1.5);
        let rope = c.rope(2);
        // CPU.
        let mut cpu = r::Compressor::new(dim, ratio);
        let mut rows = Vec::new();
        for p in 0..total {
            let mut s: Vec<f32> = sc[p * w..(p + 1) * w].to_vec();
            for (j, v) in s.iter_mut().enumerate() {
                *v += ape16[(p % ratio) * w + j];
            }
            if let Some(pooled) = cpu.push(&kv[p * w..(p + 1) * w], &s, p) {
                rows.push(r::finish_compressed(
                    &pooled,
                    &norm,
                    1e-6,
                    &rope,
                    p + 1 - ratio,
                    indexer,
                ));
            }
        }
        // GPU, in steps.
        let tape = f16_tensor(&ctx, &ape);
        let tnorm = tensor(&ctx, &norm);
        let ring_kv = zeros(&ctx, lanes * ratio * w, DType::F32);
        let ring_sc = zeros(&ctx, lanes * ratio * w, DType::F32);
        let cache = zeros(&ctx, (total / ratio + 1) * dim, DType::F16);
        let cg = CompressorGpu {
            ape: &tape,
            norm: &tnorm,
            ring_kv: &ring_kv,
            ring_sc: &ring_sc,
            dim,
            ratio,
            indexer,
        };
        let mut pos = 0;
        for step in [1usize, 2, 1, 3, 4, 1, 200, 1, 1, 4].iter().cycle() {
            if pos >= total {
                break;
            }
            let m = (*step).min(total - pos);
            let lo = (pos + 1).saturating_sub(ratio);
            let table = tensor(&ctx, &rope_table(&rope, lo, pos + m - lo));
            let tkv = tensor(&ctx, &kv[pos * w..(pos + m) * w]);
            let tsc = tensor(&ctx, &sc[pos * w..(pos + m) * w]);
            run(&ctx, |p| {
                compress(&ctx, p, &cg, &tkv, &tsc, &cache, &table, lo, pos, m, 1e-6)
                    .unwrap()
            });
            pos += m;
        }
        let got = cache.to_f32().unwrap();
        for (k, want) in rows.iter().enumerate() {
            let g = &got[k * dim..(k + 1) * dim];
            // The pool's exp and the norm differ by ulps; the FP8/FP4 grid
            // can then put a value one step away, rarely.
            let off = g
                .iter()
                .zip(want)
                .filter(|(a, b)| (*a - *b).abs() > 1e-3 * (1.0 + b.abs()))
                .count();
            assert!(
                off <= dim / 64,
                "ratio {ratio} dim {dim} row {k}: {off} values differ"
            );
        }
    }
}

/// Indexer queries, scores and the top-k against the reference's
/// selection.
#[test]
fn indexer_matches_cpu() {
    // A decode-sized run, and a prompt run (the matrix-unit scores).
    indexer_case(407, 2400, 3);
    // A prompt run's scores use matrix units.
    if ctx().matrix_units() {
        indexer_case(411, 2100, 40);
    }
}

fn indexer_case(seed: u64, pos0: usize, m: usize) {
    let ctx = ctx();
    let c = Config::deepseek4_flash();
    let mut rng = StdRng::seed_from_u64(seed);
    let heads = 64;
    let rope = c.rope(2);
    let table = tensor(&ctx, &rope_table(&rope, pos0, m));
    let q = f32s(&mut rng, m * heads * 128, -1.0, 1.0);
    let tq = tensor(&ctx, &q);
    run(&ctx, |p| indexer_q(&ctx, p, &tq, &table, 0, m, heads).unwrap());
    let mut qw = q.clone();
    for i in 0..m {
        let row = &mut qw[i * heads * 128..(i + 1) * heads * 128];
        r::rope_tail(row, 128, &rope, pos0 + i, false);
        for h in row.chunks_exact_mut(128) {
            r::indexer_qat(h);
        }
    }
    let gq = tq.to_f32().unwrap();
    let close = gq
        .iter()
        .zip(&qw)
        .filter(|(a, b)| (*a - *b).abs() <= 1e-5 * (1.0 + b.abs()))
        .count();
    assert!(
        close >= gq.len() * 999 / 1000,
        "indexer queries: {close} of {} close",
        gq.len()
    );
    // Score with the GPU's queries so the selection compares like with like.
    let n_max = (pos0 + m) / 4;
    let cap = n_max + 16;
    let keys: Vec<f32> =
        f32s(&mut rng, cap * 128, -1.0, 1.0).iter().map(|&v| round_f16(v)).collect();
    let tkeys = f16_tensor(&ctx, &keys);
    let w = f32s(&mut rng, m * heads, -1.0, 1.0);
    let tw = tensor(&ctx, &w);
    let scores = zeros(&ctx, m * cap, DType::F32);
    let sel = zeros(&ctx, m * 512, DType::U32);
    let count = zeros(&ctx, m, DType::U32);
    let scale = 1.0 / ((128 * heads) as f32).sqrt();
    run(&ctx, |p| {
        indexer_scores(&ctx, p, &tq, &tw, &tkeys, &scores, m, heads, cap, pos0, scale)
            .unwrap();
        p.memory_barrier().unwrap();
        topk(&ctx, p, &scores, &sel, &count, m, cap, pos0, 512).unwrap();
    });
    let gs = scores.to_f32().unwrap();
    let gsel = sel.to_u32().unwrap();
    let gcount = count.to_u32().unwrap();
    for i in 0..m {
        let n = (pos0 + i + 1) / 4;
        let ws: Vec<f32> =
            w[i * heads..(i + 1) * heads].iter().map(|&v| v * scale).collect();
        let want = r::indexer_scores(
            &gq[i * heads * 128..(i + 1) * heads * 128],
            &ws,
            &keys[..n * 128],
            128,
        );
        assert_close(&gs[i * cap..i * cap + n], &want, 1e-4, 1e-4);
        // The selection of the GPU's own scores: the 512 best, ascending.
        let row = &gs[i * cap..i * cap + n];
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
        let mut best: Vec<u32> = order[..512].iter().map(|&x| x as u32).collect();
        best.sort();
        assert_eq!(gcount[i], 512);
        assert_eq!(&gsel[i * 512..(i + 1) * 512], &best[..], "row {i}");
    }
}

/// Sink attention over the raw window (ring + the step's rows) and
/// compressed rows, all or selected, against the reference.
#[test]
fn attention_matches_cpu() {
    attention_case(
        408,
        false,
        &[
            (0, 1, 0, false),
            (5, 3, 4, false),
            (300, 4, 128, false),
            (130, 70, 4, false),
            (2100, 2, 4, true),
        ],
        (2e-5, 1e-4),
    );
}

/// The matrix-unit attention of prompt runs (f16 operands): runs within
/// the first window, across it, ratio 128, selected rows, and partial key
/// steps.
#[test]
fn attention_mu_matches_cpu() {
    // The prompt-run attention uses matrix units.
    if !ctx().matrix_units() {
        return;
    }
    attention_case(
        409,
        true,
        &[
            (0, 40, 0, false),
            (130, 70, 4, false),
            (300, 33, 128, false),
            (2100, 20, 4, true),
            (7, 200, 4, false),
        ],
        (3e-4, 1e-3),
    );
}

/// The attention with the query norm + RoPE folded into its loads and the
/// inverse RoPE into its output, against the three separate steps: a
/// prompt run (matrix units, bfloat output: against a bfloat copy) and a
/// decode-sized one (f32).
#[test]
fn attend_fused_matches_separate_steps() {
    // The prompt run's attention uses matrix units.
    let mu = ctx().matrix_units();
    for (m, prompt) in [(60usize, true), (3, false)] {
        if prompt && !mu {
            continue;
        }
        attend_fused_case(m, prompt);
    }
}

fn attend_fused_case(m: usize, prompt: bool) {
    let ctx = ctx();
    let c = Config::deepseek4_flash();
    let mut rng = StdRng::seed_from_u64(410 + m as u64);
    let heads = 64;
    let pos0 = 100usize;
    let sinks = tensor(&ctx, &f32s(&mut rng, heads, -1.0, 2.0));
    let (_, yarn) = tables(&c, 0, pos0 + m);
    let tt = tensor(&ctx, &yarn);
    let f16_rows = |rng: &mut StdRng, n: usize| -> Vec<f32> {
        f32s(rng, n * 512, -1.0, 1.0).iter().map(|&v| round_f16(v)).collect()
    };
    let ring = f16_tensor(&ctx, &f16_rows(&mut rng, 128));
    let run_rows = f16_tensor(&ctx, &f16_rows(&mut rng, m));
    let comp = f16_tensor(&ctx, &f16_rows(&mut rng, (pos0 + m) / 4));
    let rows = CompRows::All { cache: &comp, ratio: 4 };
    let q = f32s(&mut rng, m * heads * 512, -2.0, 2.0);
    let (qa, qb) = (tensor(&ctx, &q), tensor(&ctx, &q));
    let n = m * heads * 512;
    let out = zeros(&ctx, n, DType::F32);
    let out_dt = if prompt { DType::BF16 } else { DType::F32 };
    let want = zeros(&ctx, n, DType::BF16);
    let got = zeros(&ctx, n, out_dt);
    run(&ctx, |p| {
        head_norm_rope(
            &ctx,
            p,
            &qa,
            &tt,
            pos0,
            m,
            heads,
            512,
            64,
            1e-6,
            HeadOp::NormRope,
        )
        .unwrap();
        p.memory_barrier().unwrap();
        let raw = RawWindow::MODEL;
        attend_with(
            &ctx, p, &qa, &run_rows, &ring, rows, &sinks, &out, m, heads, pos0, raw,
            prompt,
        )
        .unwrap();
        p.memory_barrier().unwrap();
        head_norm_rope(
            &ctx,
            p,
            &out,
            &tt,
            pos0,
            m,
            heads,
            512,
            64,
            0.0,
            HeadOp::InverseRope,
        )
        .unwrap();
        p.memory_barrier().unwrap();
        crate::kernels::glm53::to_bf16(&ctx, p, &out, &want, n).unwrap();
        let fuse = PromptFuse { table: &tt, t0: pos0, eps: 1e-6 };
        attend_fused(
            &ctx, p, &qb, &run_rows, &ring, rows, &sinks, &got, m, heads, pos0, fuse,
        )
        .unwrap();
    });
    if prompt {
        // A bfloat step, or an f16 step of a query moving a score (the
        // norm's sum is in another order).
        assert_close(&got.to_f32().unwrap(), &want.to_f32().unwrap(), 1e-4, 8e-3);
    } else {
        assert_close(&got.to_f32().unwrap(), &out.to_f32().unwrap(), 2e-6, 1e-4);
    }
}

/// The matrix-unit attention with sharp scores: each head's query lies
/// along a +-1 direction and a few keys are copies of some heads'
/// directions (scores about 11 against noise of about 0.3), in the first
/// 128-key block and in the second, so the online maximum jumps between
/// blocks and the other weights fall to ~1e-5 (f16's subnormal range).
/// Against an oracle of the kernel's arithmetic (f16 queries, blocks of 128
/// keys, each weight rounded to f16 for P V only, f32 elsewhere) and against
/// the f32 reference.
#[test]
fn attention_mu_sharp_scores() {
    let ctx = ctx();
    // The prompt-run attention uses matrix units.
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(412);
    let (heads, pos0, m, ratio) = (64usize, 200usize, 10usize, 4usize);
    let total = pos0 + m;
    let sign = |rng: &mut StdRng| -> Vec<f32> {
        (0..512).map(|_| if rng.gen_bool(0.5) { 1.0 } else { -1.0 }).collect()
    };
    let dirs: Vec<Vec<f32>> = (0..heads).map(|_| sign(&mut rng)).collect();
    let noise = |rng: &mut StdRng| -> Vec<f32> {
        f32s(rng, 512, -1.0, 1.0).iter().map(|&v| round_f16(v)).collect()
    };
    let mut rows: Vec<Vec<f32>> = (0..total).map(|_| noise(&mut rng)).collect();
    let n_comp = total / ratio;
    let mut comp: Vec<Vec<f32>> = (0..n_comp).map(|_| noise(&mut rng)).collect();
    // Second block (compressed rows come after the 128 raw ones): head 0 at
    // full strength, head 1 weaker; first block (raw rows): head 2.
    comp[5] = dirs[0].clone();
    comp[7] = dirs[1].iter().map(|&v| round_f16(0.6 * v)).collect();
    rows[pos0 - 20] = dirs[2].iter().map(|&v| round_f16(0.8 * v)).collect();
    let ring: Vec<f32> = (0..128)
        .flat_map(|slot| {
            (0..pos0)
                .rev()
                .find(|p| p % 128 == slot)
                .map_or(vec![0.0; 512], |p| rows[p].clone())
        })
        .collect();
    let mut q = vec![0f32; m * heads * 512];
    for i in 0..m {
        for h in 0..heads {
            for (d, v) in dirs[h].iter().enumerate() {
                q[(i * heads + h) * 512 + d] = 0.5 * v + rng.gen_range(-0.05..0.05);
            }
        }
    }
    let sinks = f32s(&mut rng, heads, -1.0, 2.0);
    let (tq, ts) = (tensor(&ctx, &q), tensor(&ctx, &sinks));
    let (tring, trun) =
        (f16_tensor(&ctx, &ring), f16_tensor(&ctx, &rows[pos0..].concat()));
    let tcomp = f16_tensor(&ctx, &comp.concat());
    let out = zeros(&ctx, m * heads * 512, DType::F32);
    let rows_arg = CompRows::All { cache: &tcomp, ratio };
    run(&ctx, |p| {
        let raw = RawWindow::MODEL;
        attend_with(
            &ctx, p, &tq, &trun, &tring, rows_arg, &ts, &out, m, heads, pos0, raw, true,
        )
        .unwrap()
    });
    let got = out.to_f32().unwrap();
    let scale = 1.0 / (512f64).sqrt();
    let (mut err_half, mut err_f32) = (0f32, 0f32);
    for i in 0..m {
        let p = pos0 + i;
        // The kernel's key order: the raw window by position, then the
        // compressed rows.
        let mut keys: Vec<&[f32]> =
            (p + 1 - 128..=p).map(|x| rows[x].as_slice()).collect();
        keys.extend(comp.iter().take((p + 1) / ratio).map(|c| c.as_slice()));
        for h in 0..heads {
            let qh = &q[(i * heads + h) * 512..(i * heads + h + 1) * 512];
            let q16: Vec<f32> = qh.iter().map(|&v| round_f16(v)).collect();
            let sc: Vec<f32> = keys
                .iter()
                .map(|k| {
                    (q16.iter()
                        .zip(*k)
                        .map(|(a, b)| f64::from(*a) * f64::from(*b))
                        .sum::<f64>()
                        * scale) as f32
                })
                .collect();
            let (mut mx, mut l) = (-1e30f32, 0f32);
            let mut o = vec![0f64; 512];
            for b0 in (0..keys.len()).step_by(128) {
                let blk = b0..(b0 + 128).min(keys.len());
                let n = sc[blk.clone()].iter().copied().fold(mx, f32::max);
                let f = (mx - n).exp();
                l *= f;
                for v in &mut o {
                    *v *= f64::from(f);
                }
                for r in blk {
                    let w = (sc[r] - n).exp();
                    l += w;
                    let wh = f64::from(round_f16(w));
                    for (d, v) in o.iter_mut().enumerate() {
                        *v += wh * f64::from(keys[r][d]);
                    }
                }
                mx = n;
            }
            let sink = sinks[h];
            let big = mx.max(sink);
            let g = (mx - big).exp() / (l * (mx - big).exp() + (sink - big).exp());
            let want_half: Vec<f32> =
                o.iter().map(|&v| (v * f64::from(g)) as f32).collect();
            let want_f32 = r::sink_attention(qh, &keys, &sinks[h..=h], 512);
            let row = &got[(i * heads + h) * 512..(i * heads + h + 1) * 512];
            for d in 0..512 {
                err_half = err_half.max((row[d] - want_half[d]).abs());
                err_f32 = err_f32.max((row[d] - want_f32[d]).abs());
            }
        }
    }
    // The scores are sharp: the spiked heads' outputs are their spike keys.
    for (h, key) in [(0usize, &comp[5]), (2, &rows[pos0 - 20])] {
        let row = &got[h * 512..(h + 1) * 512];
        let off =
            row.iter().zip(key.iter()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(off < 0.05, "head {h} is not dominated by its spike ({off})");
    }
    // Measured 2026-11-15: 6.3e-6 and 4.6e-5.
    eprintln!(
        "sharp attention: max |error| against the half-P oracle {err_half:e}, against f32 {err_f32:e}"
    );
    assert!(err_half <= 2e-5, "against the half-P oracle: {err_half}");
    assert!(err_f32 <= 2e-4, "against the f32 reference: {err_f32}");
}

fn attention_case(
    seed: u64,
    matrix: bool,
    cases: &[(usize, usize, usize, bool)],
    tol: (f32, f32),
) {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(seed);
    let heads = 64;
    let sinks = f32s(&mut rng, heads, -1.0, 2.0);
    let tsinks = tensor(&ctx, &sinks);
    for &(pos0, m, ratio, select) in cases {
        let total = pos0 + m;
        // Every position's KV row (f16 values).
        let rows: Vec<Vec<f32>> = (0..total)
            .map(|_| {
                f32s(&mut rng, 512, -1.0, 1.0).iter().map(|&v| round_f16(v)).collect()
            })
            .collect();
        let ring: Vec<f32> = (0..128)
            .flat_map(|slot| {
                // The newest position before pos0 with this slot.
                (0..pos0)
                    .rev()
                    .find(|p| p % 128 == slot)
                    .map_or(vec![0.0; 512], |p| rows[p].clone())
            })
            .collect();
        let run_rows: Vec<f32> = rows[pos0..].concat();
        let n_comp = total.checked_div(ratio).unwrap_or(0);
        let comp: Vec<Vec<f32>> = (0..n_comp.max(1))
            .map(|_| {
                f32s(&mut rng, 512, -1.0, 1.0).iter().map(|&v| round_f16(v)).collect()
            })
            .collect();
        let q = f32s(&mut rng, m * heads * 512, -0.2, 0.2);
        let tq = tensor(&ctx, &q);
        let tring = f16_tensor(&ctx, &ring);
        let trun = f16_tensor(&ctx, &run_rows);
        let tcomp = f16_tensor(&ctx, &comp.concat());
        let out = zeros(&ctx, m * heads * 512, DType::F32);
        // Selected: every third row in the first 512 slots.
        let k = 512;
        let mut sel = vec![0u32; m * k];
        let mut counts = vec![0u32; m];
        for i in 0..m {
            let n = (pos0 + i + 1) / 4;
            let picks: Vec<u32> =
                (0..n as u32).filter(|c| c % 3 != 1).take(k).collect();
            counts[i] = picks.len() as u32;
            sel[i * k..i * k + picks.len()].copy_from_slice(&picks);
        }
        let tsel = u32s(&ctx, &sel);
        let tcount = u32s(&ctx, &counts);
        let rows_arg = match (ratio, select) {
            (0, _) => CompRows::None,
            (_, false) => CompRows::All { cache: &tcomp, ratio },
            (_, true) => {
                CompRows::Selected { cache: &tcomp, sel: &tsel, count: &tcount, k }
            }
        };
        run(&ctx, |p| {
            attend_with(
                &ctx,
                p,
                &tq,
                &trun,
                &tring,
                rows_arg,
                &tsinks,
                &out,
                m,
                heads,
                pos0,
                RawWindow::MODEL,
                matrix,
            )
            .unwrap()
        });
        let got = out.to_f32().unwrap();
        for i in 0..m {
            let p = pos0 + i;
            let mut vis: Vec<&[f32]> =
                (p + 1 - (p + 1).min(128)..=p).map(|x| rows[x].as_slice()).collect();
            if let Some(visible) = (p + 1).checked_div(ratio) {
                if select {
                    for &cidx in &sel[i * k..i * k + counts[i] as usize] {
                        vis.push(&comp[cidx as usize]);
                    }
                } else {
                    for cc in comp.iter().take(visible) {
                        vis.push(cc);
                    }
                }
            }
            let want = r::sink_attention(
                &q[i * heads * 512..(i + 1) * heads * 512],
                &vis,
                &sinks,
                512,
            );
            let got = &got[i * heads * 512..(i + 1) * heads * 512];
            assert_close(got, &want, tol.0, tol.1);
        }
        // The ring after the step holds the newest position of each slot.
        let tring2 = f16_tensor(&ctx, &ring);
        run(&ctx, |p| ring_store(&ctx, p, &trun, &tring2, pos0, m).unwrap());
        let g = tring2.to_f32().unwrap();
        for slot in 0..128 {
            if let Some(pp) = (0..total).rev().find(|x| x % 128 == slot) {
                assert_eq!(
                    &g[slot * 512..(slot + 1) * 512],
                    &rows[pp][..],
                    "slot {slot}"
                );
            }
        }
    }
}

#[test]
fn router_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(409);
    let (e, k, m) = (256usize, 6usize, 4usize);
    let logits = f32s(&mut rng, m * e, -4.0, 4.0);
    let bias = f32s(&mut rng, e, -0.2, 0.2);
    let tl = tensor(&ctx, &logits);
    let tb = tensor(&ctx, &bias);
    let vocab = 20;
    let table: Vec<i32> = (0..vocab * k).map(|_| rng.gen_range(0..e as i32)).collect();
    let hash = QWeight::from_bytes(
        &ctx,
        bytemuck::cast_slice(&table),
        GgmlType::I32,
        k,
        vocab,
    )
    .unwrap();
    let toks = [3u32, 19, 0, 7];
    let tt = u32s(&ctx, &toks);
    for use_hash in [false, true] {
        let sel = zeros(&ctx, m * k, DType::U32);
        let wts = zeros(&ctx, m * k, DType::F32);
        run(&ctx, |p| {
            router(
                &ctx,
                p,
                &tl,
                (!use_hash).then_some(&tb),
                use_hash.then_some(&hash),
                &tt,
                &sel,
                &wts,
                m,
                e,
                k,
                1.5,
            )
            .unwrap()
        });
        let gs = sel.to_u32().unwrap();
        let gw = wts.to_f32().unwrap();
        for i in 0..m {
            let hrow: Vec<usize> = table
                [toks[i] as usize * k..(toks[i] as usize + 1) * k]
                .iter()
                .map(|&x| x as usize)
                .collect();
            let (want_s, want_w) = r::route(
                &logits[i * e..(i + 1) * e],
                (!use_hash).then_some(&bias[..]),
                use_hash.then_some(&hrow[..]),
                k,
                1.5,
            );
            let got_s: Vec<usize> =
                gs[i * k..(i + 1) * k].iter().map(|&x| x as usize).collect();
            assert_eq!(got_s, want_s, "row {i} hash {use_hash}");
            assert_close(&gw[i * k..(i + 1) * k], &want_w, 1e-6, 1e-5);
        }
    }
}

#[test]
fn out_collapse_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(410);
    let (hidden, m) = (4096usize, 2usize);
    let h = f32s(&mut rng, m * 4 * hidden, -1.0, 1.0);
    let (fw, cpu_fn) =
        f16_weight(&ctx, &f32s(&mut rng, 4 * 4 * hidden, -0.05, 0.05), 4 * hidden);
    let base = f32s(&mut rng, 4, -0.5, 0.5);
    let scale = [0.7f32];
    let th = tensor(&ctx, &h);
    let flat = zeros(&ctx, m * 4 * hidden, DType::F32);
    let pre = zeros(&ctx, m * 4, DType::F32);
    let out = zeros(&ctx, m * hidden, DType::F32);
    let (ts, tb) = (tensor(&ctx, &scale), tensor(&ctx, &base));
    run(&ctx, |p| {
        g::rmsnorm(&ctx, p, &th, None, &flat, m, 4 * hidden, 1e-6).unwrap();
        p.memory_barrier().unwrap();
        g::gemv(&ctx, p, &fw, &flat, &pre, m).unwrap();
        p.memory_barrier().unwrap();
        out_collapse(&ctx, p, &pre, &ts, &tb, &th, &out, m, hidden, 1e-6).unwrap();
    });
    let want: Vec<f32> = (0..m)
        .flat_map(|i| {
            r::output_collapse(
                &h[i * 4 * hidden..(i + 1) * 4 * hidden],
                &cpu_fn,
                0.7,
                &base,
                1e-6,
                1e-6,
            )
        })
        .collect();
    assert_close(&out.to_f32().unwrap(), &want, 1e-5, 1e-4);
}

/// The fused HC post + control projection with F16 controls (GLM's
/// kernels, f16 weights) against the CPU HC collapse, with and without the
/// previous sublayer's post.
#[test]
fn hc_post_mix_f16_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(411);
    let (hidden, m, n) = (4096usize, 3usize, 4usize);
    let h0 = f32s(&mut rng, m * n * hidden, -1.0, 1.0);
    let block = f32s(&mut rng, m * hidden, -1.0, 1.0);
    let (fw, cpu_fn) =
        f16_weight(&ctx, &f32s(&mut rng, 24 * n * hidden, -0.02, 0.02), n * hidden);
    let scale = [0.3f32, 0.4, 0.5];
    let base = f32s(&mut rng, 24, -0.5, 0.5);
    let norm = f32s(&mut rng, hidden, 0.5, 1.5);
    let prev_split: Vec<f32> =
        (0..m).flat_map(|_| f32s(&mut rng, 24, 0.0, 1.0)).collect();
    for with_post in [false, true] {
        let th = tensor(&ctx, &h0);
        let tb = tensor(&ctx, &block);
        let split = tensor(&ctx, &prev_split);
        let part = zeros(&ctx, m * g::hc_mix_groups(hidden) * 25, DType::F32);
        let xn = zeros(&ctx, m * hidden, DType::F32);
        let (ts, tbase, tn) =
            (tensor(&ctx, &scale), tensor(&ctx, &base), tensor(&ctx, &norm));
        run(&ctx, |p| {
            g::hc_post_mix(
                &ctx,
                p,
                &th,
                with_post.then_some((&tb, &split)),
                &fw,
                &part,
                m,
                hidden,
            )
            .unwrap();
            p.memory_barrier().unwrap();
            g::hc_pre2(
                &ctx, p, &part, &ts, &tbase, &th, &tn, &split, &xn, m, hidden, 20,
                1e-6, 1e-6,
            )
            .unwrap();
        });
        let gx = xn.to_f32().unwrap();
        let gs = split.to_f32().unwrap();
        for i in 0..m {
            let mut h = h0[i * n * hidden..(i + 1) * n * hidden].to_vec();
            if with_post {
                let sp = &prev_split[i * 24..(i + 1) * 24];
                h = r::hc_post(
                    &h,
                    &block[i * hidden..(i + 1) * hidden],
                    &sp[4..8],
                    &sp[8..24],
                    n,
                );
            }
            let (x, post, comb) = crate::refops::hc_collapse(
                &h, &cpu_fn, &scale, &base, n, 20, 1e-6, 1e-6,
            );
            let want = crate::refops::rmsnorm(&x, Some(&norm), 1e-6);
            assert_close(&gx[i * hidden..(i + 1) * hidden], &want, 1e-4, 1e-3);
            assert_close(&gs[i * 24 + 4..i * 24 + 8], &post, 1e-5, 1e-4);
            assert_close(&gs[i * 24 + 8..i * 24 + 24], &comb, 1e-5, 1e-4);
        }
    }
}

/// DSpark's block attention: every draft row sees the support rows (ring,
/// valid from `lo`) and the whole block, against the reference.
#[test]
fn noncausal_block_attention_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(412);
    let heads = 64;
    let sinks = f32s(&mut rng, heads, -1.0, 2.0);
    let tsinks = tensor(&ctx, &sinks);
    for (fp, lo) in [(3usize, 0usize), (200, 0), (200, 150), (1000, 990)] {
        let pos0 = fp + 1;
        let m = 5;
        let rows: Vec<Vec<f32>> = (0..pos0 + m)
            .map(|_| {
                f32s(&mut rng, 512, -1.0, 1.0).iter().map(|&v| round_f16(v)).collect()
            })
            .collect();
        let ring: Vec<f32> = (0..128)
            .flat_map(|slot| {
                (0..pos0)
                    .rev()
                    .find(|p| p % 128 == slot)
                    .map_or(vec![0.0; 512], |p| rows[p].clone())
            })
            .collect();
        let q = f32s(&mut rng, m * heads * 512, -0.2, 0.2);
        let (tq, tring, trun) = (
            tensor(&ctx, &q),
            f16_tensor(&ctx, &ring),
            f16_tensor(&ctx, &rows[pos0..].concat()),
        );
        let out = zeros(&ctx, m * heads * 512, DType::F32);
        let at = fp + m;
        let raw = RawWindow { at: Some(at), window: 128 + m, lo };
        run(&ctx, |p| {
            attend(
                &ctx,
                p,
                &tq,
                &trun,
                &tring,
                CompRows::None,
                &tsinks,
                &out,
                m,
                heads,
                pos0,
                raw,
            )
            .unwrap()
        });
        let first = lo.max((at + 1).saturating_sub(128 + m));
        let vis: Vec<&[f32]> = (first..=at).map(|x| rows[x].as_slice()).collect();
        let got = out.to_f32().unwrap();
        for i in 0..m {
            let want = r::sink_attention(
                &q[i * heads * 512..(i + 1) * heads * 512],
                &vis,
                &sinks,
                512,
            );
            assert_close(
                &got[i * heads * 512..(i + 1) * heads * 512],
                &want,
                2e-5,
                1e-4,
            );
        }
        // DSpark's call: the query norm and RoPE at each row's own position
        // and the inverse RoPE folded in (attend_fused_raw), against the
        // three steps; the block's common endpoint and the truncated ring
        // (lo) as above.
        let c = Config::deepseek4_flash();
        let (plain, _) = tables(&c, 0, pos0 + m);
        let tt = tensor(&ctx, &plain);
        let (qa, qb) = (tensor(&ctx, &q), tensor(&ctx, &q));
        let (sep, fused) = (
            zeros(&ctx, m * heads * 512, DType::F32),
            zeros(&ctx, m * heads * 512, DType::F32),
        );
        run(&ctx, |p| {
            head_norm_rope(
                &ctx,
                p,
                &qa,
                &tt,
                pos0,
                m,
                heads,
                512,
                64,
                1e-6,
                HeadOp::NormRope,
            )
            .unwrap();
            p.memory_barrier().unwrap();
            attend(
                &ctx,
                p,
                &qa,
                &trun,
                &tring,
                CompRows::None,
                &tsinks,
                &sep,
                m,
                heads,
                pos0,
                raw,
            )
            .unwrap();
            p.memory_barrier().unwrap();
            head_norm_rope(
                &ctx,
                p,
                &sep,
                &tt,
                pos0,
                m,
                heads,
                512,
                64,
                0.0,
                HeadOp::InverseRope,
            )
            .unwrap();
            let fuse = PromptFuse { table: &tt, t0: pos0, eps: 1e-6 };
            attend_fused_raw(
                &ctx,
                p,
                &qb,
                &trun,
                &tring,
                CompRows::None,
                &tsinks,
                &fused,
                m,
                heads,
                pos0,
                raw,
                fuse,
            )
            .unwrap();
        });
        assert_close(&fused.to_f32().unwrap(), &sep.to_f32().unwrap(), 2e-6, 1e-4);
    }
}

#[test]
fn feature_capture_and_markov_prep() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(413);
    let (hidden, m) = (4096usize, 3usize);
    let h = f32s(&mut rng, (m + 2) * 4 * hidden, -1.0, 1.0);
    let th = tensor(&ctx, &h);
    let out = zeros(&ctx, m * 3 * hidden, DType::F32);
    run(&ctx, |p| {
        for slot in 0..3 {
            hc_capture(&ctx, p, &th, &out, 2, m, slot, 3, hidden).unwrap();
        }
    });
    let got = out.to_f32().unwrap();
    for i in 0..m {
        for slot in 0..3 {
            for d in (0..hidden).step_by(97) {
                let s = &h[(2 + i) * 4 * hidden..];
                let want: f32 = (0..4).map(|k| s[k * hidden + d] * 0.25).sum();
                assert_eq!(got[(i * 3 + slot) * hidden + d], want);
            }
        }
    }
    // Markov: w1 rows of 256 (Q8_0), the previous token from a buffer.
    let (vocab, rank) = (50usize, 256usize);
    let mut raw: Vec<u8> = (0..vocab * rank / 32 * 34).map(|_| rng.r#gen()).collect();
    for blk in raw.chunks_exact_mut(34) {
        blk[..2].copy_from_slice(
            &f16::from_f32(rng.gen_range(0.001..0.02)).to_bits().to_le_bytes(),
        );
    }
    let w1 = QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, rank, vocab).unwrap();
    let mut wf = vec![0f32; vocab * rank];
    crate::gguf::dequantize(GgmlType::Q8_0, &raw, &mut wf).unwrap();
    let hid = f32s(&mut rng, hidden, -1.0, 1.0);
    let toks = u32s(&ctx, &[7, 41, 3]);
    let feat = zeros(&ctx, hidden + rank, DType::F32);
    run(&ctx, |p| {
        markov_prep(&ctx, p, &w1, &toks, 1, &tensor(&ctx, &hid), &feat, hidden).unwrap()
    });
    let f = feat.to_f32().unwrap();
    bits_eq(&f[..hidden], &hid, "features: hidden");
    bits_eq(&f[hidden..], &wf[41 * rank..42 * rank], "features: w1 row");
}

#[test]
fn v41_kernels_match_cpu_reference() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(4102);

    // 1. hc_broadcast + hc41_split_collapse_norm (hidden = 5120, m = 3).
    {
        let (hidden, m, iters) = (5120usize, 3usize, 20usize);
        let src = f32s(&mut rng, m * hidden, -1.0, 1.0);
        let t_src = tensor(&ctx, &src);
        let t_h = zeros(&ctx, m * 4 * hidden, DType::F32);
        run(&ctx, |p| hc_broadcast(&ctx, p, &t_src, &t_h, m, hidden).unwrap());
        let h_init = t_h.to_f32().unwrap();
        for i in 0..m {
            for s in 0..4 {
                bits_eq(
                    &h_init[(i * 4 + s) * hidden..(i * 4 + s + 1) * hidden],
                    &src[i * hidden..(i + 1) * hidden],
                    "hc_broadcast",
                );
            }
        }

        // Now give distinct values per stream and test two consecutive sublayers:
        // sublayer 0 (use_pre=false -> copy 0, writes pre0 to pre_prev),
        // sublayer 1 (use_pre=true -> collapses with pre0, overwrites pre_prev with pre1),
        // final head (use_pre=true, do_split=false -> collapses with pre1).
        let h = f32s(&mut rng, m * 4 * hidden, -1.0, 1.0);
        let mix0 = f32s(&mut rng, m * 24, -1.5, 1.5);
        let mix1 = f32s(&mut rng, m * 24, -1.5, 1.5);
        let scale = [0.2f32, 0.3, 0.15];
        let base = f32s(&mut rng, 24, -0.5, 0.5);
        let norm = f32s(&mut rng, hidden, 0.5, 1.5);

        let th = tensor(&ctx, &h);
        let tmix0 = tensor(&ctx, &mix0);
        let tmix1 = tensor(&ctx, &mix1);
        let tscale = tensor(&ctx, &scale);
        let tbase = tensor(&ctx, &base);
        let tnorm = tensor(&ctx, &norm);
        let tpre = zeros(&ctx, m * 4, DType::F32);
        let tsplit = zeros(&ctx, m * 24, DType::F32);
        let txn0 = zeros(&ctx, m * hidden, DType::F32);
        let txn1 = zeros(&ctx, m * hidden, DType::F32);
        let txn_head = zeros(&ctx, m * hidden, DType::F32);

        run(&ctx, |p| {
            hc41_split_collapse_norm(
                &ctx, p, &tmix0, &tscale, &tbase, &th, &tpre, &tnorm, &tsplit, &txn0,
                m, hidden, iters, 1e-6, 1e-20, false, true,
            )
            .unwrap();
            p.memory_barrier().unwrap();
            hc41_split_collapse_norm(
                &ctx, p, &tmix1, &tscale, &tbase, &th, &tpre, &tnorm, &tsplit, &txn1,
                m, hidden, iters, 1e-6, 1e-20, true, true,
            )
            .unwrap();
            p.memory_barrier().unwrap();
            hc41_split_collapse_norm(
                &ctx, p, &tmix1, &tscale, &tbase, &th, &tpre, &tnorm, &tsplit,
                &txn_head, m, hidden, iters, 1e-6, 1e-20, true, false,
            )
            .unwrap();
        });
        let got_xn0 = txn0.to_f32().unwrap();
        let got_xn1 = txn1.to_f32().unwrap();
        let got_head = txn_head.to_f32().unwrap();
        let got_split = tsplit.to_f32().unwrap();
        for i in 0..m {
            let hi = &h[i * 4 * hidden..(i + 1) * 4 * hidden];
            let (pre0, _, _) = crate::refops::hc_split_sinkhorn(
                &mix0[i * 24..(i + 1) * 24],
                &scale,
                &base,
                4,
                iters,
                1e-6,
            );
            let (pre1, post1, comb1) = crate::refops::hc_split_sinkhorn(
                &mix1[i * 24..(i + 1) * 24],
                &scale,
                &base,
                4,
                iters,
                1e-6,
            );
            let want0 = crate::refops::rmsnorm(
                &r::hc_pre_apply_cpu(hi, None, 4),
                Some(&norm),
                1e-20,
            );
            let want1 = crate::refops::rmsnorm(
                &r::hc_pre_apply_cpu(hi, Some(&pre0), 4),
                Some(&norm),
                1e-20,
            );
            let want_head = crate::refops::rmsnorm(
                &r::hc_pre_apply_cpu(hi, Some(&pre1), 4),
                Some(&norm),
                1e-20,
            );
            assert_close(&got_xn0[i * hidden..(i + 1) * hidden], &want0, 1e-5, 1e-5);
            assert_close(&got_xn1[i * hidden..(i + 1) * hidden], &want1, 1e-5, 1e-5);
            assert_close(
                &got_head[i * hidden..(i + 1) * hidden],
                &want_head,
                1e-5,
                1e-5,
            );
            let mut want_sp = Vec::with_capacity(24);
            want_sp.extend_from_slice(&pre1);
            want_sp.extend_from_slice(&post1);
            want_sp.extend_from_slice(&comb1);
            assert_close(&got_split[i * 24..(i + 1) * 24], &want_sp, 1e-5, 1e-5);
        }
    }

    // 2. engram_dequant (IQ4_NL, Q8_0) + engram_apply (hidden=5120).
    {
        let (m, n_cols, hd) = (3usize, 24usize, 256usize);
        for ty in [GgmlType::Iq4Nl, GgmlType::Q8_0] {
            let row_bytes = ty.row_bytes(hd).unwrap();
            let mut raw: Vec<u8> =
                (0..m * n_cols * row_bytes).map(|_| rng.r#gen()).collect();
            for blk in raw.chunks_exact_mut(ty.block_bytes()) {
                blk[..2].copy_from_slice(
                    &f16::from_f32(rng.gen_range(0.005..0.05)).to_bits().to_le_bytes(),
                );
            }
            let t_raw =
                Tensor::from_bytes(&ctx, &raw, &[raw.len()], DType::I8).unwrap();
            let t_out = zeros(&ctx, m * n_cols * hd, DType::F32);
            run(&ctx, |p| {
                engram_dequant(&ctx, p, &t_raw, &t_out, m, n_cols, hd, row_bytes, ty)
                    .unwrap();
            });
            let mut want = vec![0f32; m * n_cols * hd];
            crate::gguf::dequantize(ty, &raw, &mut want).unwrap();
            assert_close(&t_out.to_f32().unwrap(), &want, 1e-6, 1e-6);
        }

        let hidden = 5120usize;
        let mut h = f32s(&mut rng, m * 4 * hidden, -1.0, 1.0);
        let kv = f32s(&mut rng, m * 5 * hidden, -1.0, 1.0);
        let gw = f32s(&mut rng, 4 * hidden, 0.2, 1.5);
        let th = tensor(&ctx, &h);
        let tkv = tensor(&ctx, &kv);
        let tgw = tensor(&ctx, &gw);
        run(&ctx, |p| {
            engram_apply(&ctx, p, &th, &tkv, &tgw, m, hidden, 1e-20).unwrap()
        });
        for i in 0..m {
            r::engram_apply_cpu(
                &mut h[i * 4 * hidden..(i + 1) * 4 * hidden],
                &kv[i * 5 * hidden..(i + 1) * 5 * hidden],
                &gw,
                4,
                1e-20,
            );
        }
        assert_close(&th.to_f32().unwrap(), &h, 1e-5, 1e-5);
    }

    // 3. router with E=384, k=6.
    {
        let (m, e, k, scale) = (4usize, 384usize, 6usize, 2.5f32);
        let logits = f32s(&mut rng, m * e, -4.0, 4.0);
        let bias = f32s(&mut rng, e, -0.5, 0.5);
        let t_l = tensor(&ctx, &logits);
        let t_b = tensor(&ctx, &bias);
        let t_tok = u32s(&ctx, &[0, 1, 2, 3]);
        let t_sel = zeros(&ctx, m * k, DType::U32);
        let t_w = zeros(&ctx, m * k, DType::F32);
        run(&ctx, |p| {
            router(
                &ctx,
                p,
                &t_l,
                Some(&t_b),
                None,
                &t_tok,
                &t_sel,
                &t_w,
                m,
                e,
                k,
                scale,
            )
            .unwrap();
        });
        let got_sel = t_sel.to_u32().unwrap();
        let got_w = t_w.to_f32().unwrap();
        for i in 0..m {
            let (wsel, ww) =
                r::route(&logits[i * e..(i + 1) * e], Some(&bias), None, k, scale);
            let wsel_u32: Vec<u32> = wsel.into_iter().map(|v| v as u32).collect();
            assert_eq!(&got_sel[i * k..(i + 1) * k], wsel_u32.as_slice());
            assert_close(&got_w[i * k..(i + 1) * k], &ww, 1e-5, 1e-5);
        }
    }

    // 4. V4.1 indexer (heads=32, ratio=1) + candidate block selection + masking.
    {
        let (m, heads, dim, ratio, bs, k_blk, top_k) =
            (16usize, 32usize, 128usize, 1usize, 8usize, 4usize, 12usize);
        let pos0 = 40usize; // n_vis ranges 41..56, n_blk ranges 6..7 (> k_blk=4)
        let cap = pos0 + m;
        let blk_cap = cap.div_ceil(bs);
        let q = f32s(&mut rng, m * heads * dim, -1.0, 1.0);
        let w = f32s(&mut rng, m * heads, -0.5, 1.5);
        let keys_f: Vec<f32> =
            f32s(&mut rng, cap * dim, -1.0, 1.0).into_iter().map(round_f16).collect();
        let scale = 1.0 / ((dim * heads) as f32).sqrt();

        let tq = tensor(&ctx, &q);
        let tw = tensor(&ctx, &w);
        let tk = f16_tensor(&ctx, &keys_f);
        let tsc = zeros(&ctx, m * cap, DType::F32);
        let tbsc = zeros(&ctx, m * blk_cap, DType::F32);
        let tcsel = zeros(&ctx, m * k_blk, DType::U32);
        let tccnt = zeros(&ctx, m, DType::U32);
        let tsel = zeros(&ctx, m * top_k, DType::U32);
        let tcnt = zeros(&ctx, m, DType::U32);

        run(&ctx, |p| {
            indexer_scores_ratio(
                &ctx, p, &tq, &tw, &tk, &tsc, m, heads, cap, pos0, scale, ratio,
            )
            .unwrap();
            p.memory_barrier().unwrap();
            cand_block_max(&ctx, p, &tsc, &tbsc, m, cap, blk_cap, pos0, ratio, bs)
                .unwrap();
            p.memory_barrier().unwrap();
            topk_ratio(
                &ctx, p, &tbsc, &tcsel, &tccnt, m, blk_cap, pos0, k_blk, ratio, bs,
            )
            .unwrap();
            p.memory_barrier().unwrap();
            cand_mask(&ctx, p, &tsc, &tcsel, &tccnt, m, cap, k_blk, pos0, ratio, bs)
                .unwrap();
            p.memory_barrier().unwrap();
            topk_ratio(&ctx, p, &tsc, &tsel, &tcnt, m, cap, pos0, top_k, ratio, 1)
                .unwrap();
        });
        let got_sel = tsel.to_u32().unwrap();
        let got_cnt = tcnt.to_u32().unwrap();
        for i in 0..m {
            let nv = (pos0 + i + 1) / ratio;
            assert_eq!(got_cnt[i] as usize, top_k.min(nv));
            let w_scaled: Vec<f32> =
                w[i * heads..(i + 1) * heads].iter().map(|&v| v * scale).collect();
            let mut sc_cpu = r::indexer_scores(
                &q[i * heads * dim..(i + 1) * heads * dim],
                &w_scaled,
                &keys_f[..nv * dim],
                dim,
            );
            let keep = r::cand_blocks_cpu(&sc_cpu, bs, k_blk);
            for (c, &kp) in keep.iter().enumerate() {
                if !kp {
                    sc_cpu[c] = f32::NEG_INFINITY;
                }
            }
            // Every selected index must be inside a kept block.
            for &idx in &got_sel[i * top_k..i * top_k + got_cnt[i] as usize] {
                assert!(keep[idx as usize], "row {i} picked masked idx {idx}");
            }
        }
    }

    // 5. kv_store_v41 (no FP8 QAT) + comp_pool_r2 + rope_store_f16 + attend_fused_with_qnorm(false).
    {
        let rope = Config::deepseek41_flash().rope(2);
        let tt = tensor(&ctx, &rope_table(&rope, 0, 16));
        let kv0 = f32s(&mut rng, 2 * 512, -2.0, 2.0);
        let tkv = tensor(&ctx, &kv0);
        let trun = zeros(&ctx, 2 * 512, DType::F16);
        run(&ctx, |p| kv_store_v41(&ctx, p, &tkv, &trun, &tt, 4, 2).unwrap());
        let mut want = kv0.clone();
        for i in 0..2 {
            r::rope_tail(&mut want[i * 512..(i + 1) * 512], 512, &rope, 4 + i, false);
        }
        assert_close(&tkv.to_f32().unwrap(), &want, 1e-6, 1e-6);

        // attend_fused_with_qnorm(..., q_norm = false) vs CPU without head_rmsnorm.
        let (heads, m, pos0) = (16usize, 2usize, 4usize);
        let q = f32s(&mut rng, m * heads * 512, -0.5, 0.5);
        let sinks = f32s(&mut rng, heads, -1.0, 1.0);
        let ring_f: Vec<f32> = f32s(&mut rng, WINDOW * 512, -0.5, 0.5)
            .into_iter()
            .map(round_f16)
            .collect();
        let run_f: Vec<f32> = want.iter().map(|&v| round_f16(v)).collect();
        let tq = tensor(&ctx, &q);
        let tring = f16_tensor(&ctx, &ring_f);
        let tsinks = tensor(&ctx, &sinks);
        let tout = zeros(&ctx, m * heads * 512, DType::F32);
        let fuse = PromptFuse { table: &tt, t0: pos0, eps: 1e-20 };
        run(&ctx, |p| {
            attend_fused_with_qnorm(
                &ctx,
                p,
                &tq,
                &trun,
                &tring,
                CompRows::None,
                &tsinks,
                &tout,
                m,
                heads,
                pos0,
                fuse,
                false,
                false,
            )
            .unwrap();
        });
        let got = tout.to_f32().unwrap();
        for i in 0..m {
            let mut qi = q[i * heads * 512..(i + 1) * heads * 512].to_vec();
            r::rope_tail(&mut qi, 512, &rope, pos0 + i, false);
            let mut rows: Vec<&[f32]> = Vec::new();
            for p in 0..pos0 {
                rows.push(&ring_f[(p % WINDOW) * 512..(p % WINDOW + 1) * 512]);
            }
            for j in 0..=i {
                rows.push(&run_f[j * 512..(j + 1) * 512]);
            }
            let mut oi = r::sink_attention(&qi, &rows, &sinks, 512);
            r::rope_tail(&mut oi, 512, &rope, pos0 + i, true);
            assert_close(&got[i * heads * 512..(i + 1) * heads * 512], &oi, 1e-4, 1e-4);
        }

        // Fused V4.1 hc41_pre_mix_f32 (decode split-K) + hc41_split_collapse_norm_with_splits
        // and hc41_pre_mix_f32_mu (prefill NAX coopmat, ragged m=19).
        {
            let hidden = 128usize;
            let hc_dim = 4 * hidden;
            let m = 19usize;
            let rms_eps = 1e-6f32;
            let hc_eps = 1e-6f32;
            let h_data = f32s(&mut rng, m * hc_dim, -1.5, 1.5);
            let w_data = f32s(&mut rng, 24 * hc_dim, -0.5, 0.5);
            let scale_data = vec![0.12f32, 0.15, 0.08];
            let base_data = f32s(&mut rng, 24, -0.4, 0.4);
            let norm_data = f32s(&mut rng, hidden, 0.5, 1.5);
            let pre_init = f32s(&mut rng, m * 4, 0.1, 0.9);
            let th = tensor(&ctx, &h_data);
            let tw_bytes: Vec<u8> = bytemuck::cast_slice(&w_data).to_vec();
            let tw_t =
                Tensor::from_bytes(&ctx, &tw_bytes, &[tw_bytes.len()], DType::I8)
                    .unwrap();
            let qw =
                QWeight::new(tw_t, crate::gguf::GgmlType::F32, hc_dim, 24).unwrap();
            let tscale = tensor(&ctx, &scale_data);
            let tbase = tensor(&ctx, &base_data);
            let tnorm = tensor(&ctx, &norm_data);

            // CPU reference for all m rows.
            let mut want_mix = vec![0f32; m * 24];
            let mut want_split = vec![0f32; m * 24];
            let mut want_pre = vec![0f32; m * 4];
            let mut want_xn = vec![0f32; m * hidden];
            let w_mat =
                crate::refops::Mat { rows: 24, cols: hc_dim, w: w_data.clone() };
            for i in 0..m {
                let hi = &h_data[i * hc_dim..(i + 1) * hc_dim];
                let hn = crate::refops::rmsnorm(hi, None, rms_eps);
                let mx = w_mat.mv(&hn);
                want_mix[i * 24..(i + 1) * 24].copy_from_slice(&mx);
                let (apre, apost, acomb) = r::hc_mixes_cpu(
                    hi,
                    &w_mat,
                    &scale_data,
                    &base_data,
                    4,
                    20,
                    hc_eps,
                    rms_eps,
                );
                want_pre[i * 4..(i + 1) * 4].copy_from_slice(&apre);
                want_split[i * 24..i * 24 + 4].copy_from_slice(&apre);
                want_split[i * 24 + 4..i * 24 + 8].copy_from_slice(&apost);
                want_split[i * 24 + 8..i * 24 + 24].copy_from_slice(&acomb);
                let x_in =
                    r::hc_pre_apply_cpu(hi, Some(&pre_init[i * 4..(i + 1) * 4]), 4);
                let xn = crate::refops::rmsnorm(&x_in, Some(&norm_data), rms_eps);
                want_xn[i * hidden..(i + 1) * hidden].copy_from_slice(&xn);
            }

            // 1) Decode fused split-K (m=3) + hc41_split_collapse_norm_with_splits.
            let m_dec = 3usize;
            let tpart = zeros(&ctx, m_dec * HC41_PRE_MIX_SPLITS * 25, DType::F32);
            let tpre = tensor(&ctx, &pre_init[..m_dec * 4]);
            let tsplit = zeros(&ctx, m_dec * 24, DType::F32);
            let txn = zeros(&ctx, m_dec * hidden, DType::F32);
            run(&ctx, |p| {
                hc41_pre_mix_f32(
                    &ctx,
                    p,
                    &th,
                    &qw,
                    &tpart,
                    m_dec,
                    hc_dim,
                    HC41_PRE_MIX_SPLITS,
                )
                .unwrap();
                p.memory_barrier().unwrap();
                hc41_split_collapse_norm_with_splits(
                    &ctx,
                    p,
                    &tpart,
                    &tscale,
                    &tbase,
                    &th,
                    &tpre,
                    &tnorm,
                    &tsplit,
                    &txn,
                    m_dec,
                    hidden,
                    20,
                    hc_eps,
                    rms_eps,
                    true,
                    true,
                    HC41_PRE_MIX_SPLITS,
                )
                .unwrap();
            });
            assert_close(
                &tsplit.to_f32().unwrap(),
                &want_split[..m_dec * 24],
                1e-4,
                1e-4,
            );
            assert_close(&tpre.to_f32().unwrap(), &want_pre[..m_dec * 4], 1e-4, 1e-4);
            assert_close(
                &txn.to_f32().unwrap(),
                &want_xn[..m_dec * hidden],
                1e-4,
                1e-4,
            );

            // 2) Prefill fused NAX coopmat (ragged m=19).
            if ctx.matrix_units() {
                let rbf16 = |v: f32| -> f32 {
                    let b = v.to_bits();
                    let r = b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000;
                    f32::from_bits(r)
                };
                let w_bf16 = crate::refops::Mat {
                    rows: 24,
                    cols: hc_dim,
                    w: w_data.iter().map(|&v| rbf16(v)).collect(),
                };
                let mut want_mix_bf16 = vec![0f32; m * 24];
                for i in 0..m {
                    let hi = &h_data[i * hc_dim..(i + 1) * hc_dim];
                    let ss: f64 = hi.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                    let inv =
                        (ss / hc_dim as f64 + f64::from(rms_eps)).sqrt().recip() as f32;
                    let hb: Vec<f32> = hi.iter().map(|&v| rbf16(v)).collect();
                    let mx = w_bf16.mv(&hb);
                    for o in 0..24 {
                        want_mix_bf16[i * 24 + o] = mx[o] * inv;
                    }
                }
                let tmix = zeros(&ctx, m * 24, DType::F32);
                run(&ctx, |p| {
                    hc41_pre_mix_f32_mu(&ctx, p, &th, &qw, &tmix, m, hc_dim, rms_eps)
                        .unwrap();
                });
                let got_mix = tmix.to_f32().unwrap();
                assert_close(&got_mix, &want_mix_bf16, 1e-4, 5e-4);
                assert_close(&got_mix, &want_mix, 0.15, 0.15);
            }
        }
    }
}
