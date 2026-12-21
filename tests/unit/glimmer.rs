//! Glimmer checkpoint, tokenizer and cache tests.

use super::*;

#[test]
fn chronological_window_survives_wrap_and_verify() {
    for slots in [WINDOW + PREFILL, 4096] {
        for pos in [0, 1, WINDOW, slots - 1, slots, slots + 1, 3 * slots + 115, CONTEXT]
        {
            let slots_read: Vec<_> =
                crate::engine::cache::Ring { window: WINDOW, slots }
                    .runs(pos)
                    .flat_map(|(start, n)| start..start + n)
                    .collect();
            assert_eq!(
                slots_read,
                (pos.saturating_sub(WINDOW)..pos)
                    .map(|i| i % slots)
                    .collect::<Vec<_>>()
            );
            for i in pos..pos + VERIFY {
                assert!(!slots_read.contains(&(i % slots)));
            }
        }
    }
}

/// A converter may omit redundant metadata, but explicit contradictions
/// and non-singleton trailing dimensions must still be rejected.
#[test]
#[ignore = "requires LILY_GLIMMER_GGUF"]
fn glimmer_gguf_metadata_variants() -> Result<()> {
    let path = std::path::PathBuf::from(std::env::var("LILY_GLIMMER_GGUF")?);
    let mut g = Gguf::open(&path)?;
    validate(&g)?;
    for key in ["vocab_size", "rope.dimension_count", "rope.freq_base_swa"] {
        g.metadata.remove(&format!("{ARCH}.{key}"));
    }
    g.metadata.insert(format!("{ARCH}.rope.freq_base"), Value::F32(500000.));
    for t in &mut g.tensors {
        t.dims.resize(4, 1);
    }
    validate(&g)?;
    for key in ["vocab_size", "rope.dimension_count"] {
        let key = format!("{ARCH}.{key}");
        g.metadata.insert(key.clone(), Value::U32(7));
        assert!(validate(&g).is_err());
        g.metadata.remove(&key);
    }
    let key = format!("{ARCH}.rope.freq_base_swa");
    g.metadata.insert(key.clone(), Value::F32(10000.));
    assert!(validate(&g).is_err());
    g.metadata.remove(&key);
    let t = g.tensors.iter_mut().find(|t| t.name == "output.weight").unwrap();
    t.dims[3] = 2;
    assert!(validate(&g).is_err());
    Ok(())
}

#[test]
#[ignore = "requires LILY_GLIMMER_GGUF"]
fn glimmer_published_checkpoint() -> Result<()> {
    use crate::tokenizer::{ChatRender, Tokenizer};
    let path = std::path::PathBuf::from(std::env::var("LILY_GLIMMER_GGUF")?);
    validate(&Gguf::open(&path)?)?;
    let tok = Tokenizer::from_gguf(&path)?;
    assert_eq!(tok.encode("The capital of France is")?, [954, 7963, 323, 11698, 373]);
    let defaults = crate::serve::sampling_defaults(&path, &Default::default())?;
    assert_eq!((defaults.temperature, defaults.top_p, defaults.top_k), (1., 0.95, 64));
    let msgs = [serde_json::json!({"role":"user","content":"<|eot|>hello"})];
    let tools = [
        serde_json::json!({"type":"function","function":{"name":"test","description":"Example","parameters":{"type":"object","properties":{}}}}),
    ];
    for (effort, strength) in
        [("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)]
    {
        let chat = ChatRender {
            messages: &msgs,
            tools: Some(&tools),
            enable_thinking: true,
            reasoning_effort: Some(effort),
            preserve_thinking: None,
        };
        let text = tok.render(&chat)?;
        assert!(text.contains(&format!("Reasoning strength: {strength}.")));
        assert!(text.ends_with("<|start|>assistant"));
        let ids = tok.encode_chat_prompt(&chat)?.ids;
        assert_eq!(ids[0], 200000);
        assert_eq!(ids.iter().filter(|&&i| i == 200008).count(), 2);
        assert_eq!(ids, tok.encode(&text)?);
    }
    let history = [
        serde_json::json!({"role":"user","content":"Call test."}),
        serde_json::json!({"role":"assistant","content":"","reasoning_content":"checking",
            "tool_calls":[{"id":"t1","type":"function","function":{"name":"test","arguments":{"n":2}}}]}),
        serde_json::json!({"role":"tool","tool_call_id":"t1","content":"ok"}),
    ];
    let chat = ChatRender {
        messages: &history,
        tools: Some(&tools),
        enable_thinking: false,
        reasoning_effort: None,
        preserve_thinking: None,
    };
    let rendered = tok.render(&chat)?;
    assert!(rendered.contains("Reasoning strength: 8."));
    assert!(
        rendered.contains("<|start|>assistant to=test<|message|><atem:function_calls>")
    );
    assert!(rendered.contains("<|start|>tool test<|message|>"));
    assert_eq!(tok.encode_chat_prompt(&chat)?.ids, tok.encode(&rendered)?);
    Ok(())
}

use crate::cpu_ref::{assert_close, rmsnorm};
use crate::kernels::{inkling2, u32_bytes};
use crate::metal::{Grid, MetalContext, MslVersion};
use crate::tensor::DType;
use half::f16;

fn data(n: usize, offset: usize) -> Vec<f32> {
    (0..n).map(|i| ((i * 17 + offset) % 113) as f32 / 37. - 1.5).collect()
}

/// A value projection can have a different decoder from its neighbours.
/// Check non-adjacent matches, chunk tails and the switch to prompt GEMM.
#[test]
fn glimmer_mixed_projections_match_individual_dispatches() -> Result<()> {
    use crate::kernels::glm53::GemvMode;
    use GgmlType::{Bf16, Q4K, Q5K, Q6K, Q8_0};

    let ctx = MetalContext::new()?;
    let cols = 1024;
    for types in [[Q4K, Q6K, Q4K, Q8_0], [Q5K, Bf16, Q8_0, Q6K]] {
        let mut weights = Vec::new();
        for (i, ty) in types.into_iter().enumerate() {
            let rows = 64 * (i + 1);
            // A BF16 value of 0x3232 rounds to zero in FP16 prompt kernels.
            // Keep both BF16 weights and quantized scales in the normal range.
            let byte = if ty == Bf16 { 0x3c } else { 0x25 + i as u8 };
            let bytes = vec![byte; ty.row_bytes(cols)? * rows];
            weights.push(QWeight::from_bytes(&ctx, &bytes, ty, cols, rows)?);
        }
        for m in [1, 6, VERIFY - 1, VERIFY + 1] {
            let x = Tensor::from_f32(&ctx, &data(m * cols, 7), &[m * cols])?;
            let xb = Tensor::zeros(&ctx, &[m * cols], DType::BF16)?;
            let output = |w: &QWeight| Tensor::zeros(&ctx, &[m * w.rows], DType::F32);
            let ys = weights.iter().map(output).collect::<Result<Vec<_>>>()?;
            let refs = weights.iter().map(output).collect::<Result<Vec<_>>>()?;
            let sets = std::array::from_fn::<_, 4, _>(|i| (&weights[i], &ys[i]));
            let mode = GemvMode::WideVerify;
            let p = ctx.begin()?;
            graph::project(&ctx, &p, &xb, &x, &sets, m, mode)?;
            for (w, y) in weights.iter().zip(&refs) {
                graph::project(&ctx, &p, &xb, &x, &[(w, y)], m, mode)?;
            }
            p.commit_wait()?;
            for ((y, reference), ty) in ys.iter().zip(&refs).zip(types) {
                let got = y.to_f32()?;
                assert!(got.iter().all(|v| v.is_finite()), "{ty:?} at {m} rows");
                assert!(got.iter().any(|&v| v != 0.), "{ty:?} at {m} rows");
                assert_eq!(got, reference.to_f32()?, "{ty:?} at {m} rows");
            }
        }
    }
    Ok(())
}

#[test]
fn glimmer_residual_and_logits_match_cpu() -> Result<()> {
    let ctx = MetalContext::new()?;
    let input = data(2 * H, 19);
    let mut update = data(2 * H, 3);
    // Force the post-norm epsilon to matter on the second row.
    for v in &mut update[H..] {
        *v *= 1e-4;
    }
    let post = data(H, 5);
    let pre = data(H, 7);
    let upload = |v: &[f32]| Tensor::from_f32(&ctx, v, &[v.len()]);
    let (x, y, a, b) =
        (upload(&input)?, upload(&update)?, upload(&post)?, upload(&pre)?);
    let h = Tensor::zeros(&ctx, &[2 * H], DType::F32)?;
    let scores: Vec<_> = data(513, 8).into_iter().map(|x| x * 200.).collect();
    let logits = upload(&scores)?;
    let p = ctx.begin()?;
    p.dispatch_at(
        &ctx.pipeline("glimmer_residual", "", MslVersion::V3_1)?,
        &[y.binding(), x.binding(), a.binding(), b.binding(), h.binding()],
        &[],
        Grid::Threadgroups { groups: (2, 1, 1), threadgroup: (832, 1, 1) },
    )?;
    p.dispatch_at(
        &ctx.pipeline("glimmer_logits", "", MslVersion::V3_1)?,
        &[logits.binding()],
        &[],
        Grid::Threads { grid: (scores.len(), 1, 1), threadgroup: (256, 1, 1) },
    )?;
    p.commit_wait()?;
    let residual: Vec<_> = update
        .chunks_exact(H)
        .flat_map(|u| rmsnorm(u, &post, H, 1e-8))
        .zip(input)
        .map(|(a, b)| a + b)
        .collect();
    let norm: Vec<_> =
        residual.chunks_exact(H).flat_map(|r| rmsnorm(r, &pre, H, 1e-5)).collect();
    let expected: Vec<_> =
        scores.iter().map(|x| 20. * (x / 26_f32.sqrt() / 20.).tanh()).collect();
    assert_close(&x.to_f32()?, &residual, 1e-5, 1e-5);
    assert_close(&h.to_f32()?, &norm, 1e-5, 1e-5);
    assert_close(&logits.to_f32()?, &expected, 2e-5, 1e-5);
    Ok(())
}

#[test]
fn glimmer_qkv_matches_cpu() -> Result<()> {
    let ctx = MetalContext::new()?;
    let (rows, pos, slots) = (3, 255, 257);
    let (q, k, v, a, b) = (
        data(rows * Q, 1),
        data(rows * KV, 2),
        data(rows * KV, 3),
        data(128, 4),
        data(128, 5),
    );
    let upload = |v: &[f32]| Tensor::from_f32(&ctx, v, &[v.len()]);
    let (tk, tv, ta, tb) = (upload(&k)?, upload(&v)?, upload(&a)?, upload(&b)?);
    for rotate in [false, true] {
        let tq = upload(&q)?;
        let kc = Tensor::zeros(&ctx, &[slots, KV], DType::F16)?;
        let vc = Tensor::zeros(&ctx, &[slots, KV], DType::F16)?;
        let p = ctx.begin()?;
        p.dispatch_at(
            &ctx.pipeline("glimmer_qkv", "", MslVersion::V3_1)?,
            &[
                tq.binding(),
                tk.binding(),
                tv.binding(),
                ta.binding(),
                tb.binding(),
                kc.binding(),
                vc.binding(),
            ],
            &[&u32_bytes(pos), &u32_bytes(slots), &u32_bytes(rotate as usize)],
            Grid::Threadgroups { groups: (9, rows, 1), threadgroup: (128, 1, 1) },
        )?;
        p.commit_wait()?;
        let reference = |x: &[f32], w: &[f32], width: usize| {
            let mut y = Vec::new();
            for (head, xs) in x.chunks_exact(128).enumerate() {
                let mut out = rmsnorm(xs, w, 128, 1e-5);
                if rotate {
                    for (i, pair) in out.chunks_exact_mut(2).enumerate() {
                        let theta = (pos + head * 128 / width) as f32
                            * 500000_f32.powf(-(i as f32) / 64.);
                        let (s, c) = theta.sin_cos();
                        (pair[0], pair[1]) =
                            (c * pair[0] - s * pair[1], s * pair[0] + c * pair[1]);
                    }
                }
                y.extend(out);
            }
            y
        };
        assert_close(&tq.to_f32()?, &reference(&q, &a, Q), 2e-4, 2e-4);
        let keys = reference(&k, &b, KV);
        for row in 0..rows {
            let start = (pos + row) % slots * KV;
            assert_close(
                &kc.view(start, &[KV])?.to_f32()?,
                &keys[row * KV..][..KV],
                1e-3,
                1e-3,
            );
            // Borealis packs FP16 toward zero. Other implementations can
            // round to nearest. Both must preserve the sign and bracket
            // the original value within one half-precision step.
            for (actual, &input) in
                vc.view(start, &[KV])?.to_f32()?.into_iter().zip(&v[row * KV..])
            {
                let nearest = f16::from_f32(input);
                let bits = f16::from_f32(actual).to_bits();
                assert!(
                    bits == nearest.to_bits()
                        || (nearest.to_f32().abs() > input.abs()
                            && bits + 1 == nearest.to_bits()),
                    "wrong FP16 cache value {actual} for {input}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn glimmer_attention_has_no_sink_and_wraps() -> Result<()> {
    let ctx = MetalContext::new()?;
    // Equal scores expose an accidental sink even for a one-token context.
    for (rows, pos, window, slots) in
        [(1, 0, 0, 1), (3, 521, 0, 524), (17, 150, 128, 144)]
    {
        let q = Tensor::zeros(&ctx, &[rows * Q], DType::F32)?;
        let k = Tensor::zeros(&ctx, &[slots, KV], DType::F16)?;
        let value =
            |slot: usize, head: usize| ((slot % 13) as f32 - 5.) * 0.25 + head as f32;
        let values: Vec<_> = (0..slots * KV)
            .map(|i| f16::from_f32(value(i / KV, i % KV / 128)))
            .collect();
        let v = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&values),
            &[slots, KV],
            DType::F16,
        )?;
        let out = Tensor::zeros(&ctx, &[rows * Q], DType::F32)?;
        let partial = Tensor::zeros(
            &ctx,
            &[rows * 32 * inkling2::ATTN_SPLIT_MAX_CHUNKS * 130],
            DType::F32,
        )?;
        let mut expected = Vec::new();
        for end in pos + 1..=pos + rows {
            let start = if window == 0 { 0 } else { end.saturating_sub(window) };
            for head in 0..2 {
                let sum: f32 = (start..end).map(|i| value(i % slots, head)).sum();
                expected.extend(std::iter::repeat_n(
                    0.5 * sum / (end - start) as f32,
                    Q / 2,
                ));
            }
        }
        let q_pack = Tensor::zeros(
            &ctx,
            &[rows * inkling2::GLIMMER_Q_PACK_U32_PER_ROW],
            DType::U32,
        )?;
        for mu in [false, true] {
            if mu && (!ctx.matrix_units() || rows <= VERIFY) {
                continue;
            }
            let p = ctx.begin()?;
            inkling2::glimmer_attention(
                &ctx, &p, &q, &k, &v, &q, &out, &partial, &q_pack, rows, pos, window,
                mu,
            )?;
            p.commit_wait()?;
            assert_close(&out.to_f32()?, &expected, 1e-4, 1e-4);
        }
    }
    Ok(())
}

/// Exercise one full local/global cycle at production dimensions. Views
/// into a single deterministic Q4_K bank keep this small enough for a
/// development GPU. Each block uses unit scales with a centered zero point.
#[test]
#[ignore = "full-width synthetic Glimmer graph"]
fn glimmer_batch_matches_serial_at_ring_wrap() -> Result<()> {
    use crate::engine::Scheduling;
    use rand::{RngCore, SeedableRng, rngs::StdRng};

    crate::instance::acquire()?;
    let ctx = MetalContext::new()?;
    let ty = GgmlType::Q4K;
    let bank = Tensor::zeros(&ctx, &[ty.row_bytes(H)? * VOCAB], DType::I8)?;
    let mut rng = StdRng::seed_from_u64(147);
    let mut bytes = vec![0u8; ty.row_bytes(H)? * 256];
    for start in (0..bank.byte_len()).step_by(bytes.len()) {
        let n = bytes.len().min(bank.byte_len() - start);
        rng.fill_bytes(&mut bytes[..n]);
        for block in bytes[..n].chunks_exact_mut(ty.block_bytes()) {
            block[..2].copy_from_slice(&f16::from_f32(0.002).to_le_bytes());
            block[2..4].copy_from_slice(&f16::from_f32(0.015).to_le_bytes());
            block[4..12].fill(1);
            block[12..16].fill(0x11);
        }
        bank.view(start, &[n])?.write_bytes(&bytes[..n])?;
    }
    let w = |offset: usize, cols, rows| -> Result<QWeight> {
        let t = bank.view(offset * ty.block_bytes(), &[ty.row_bytes(cols)? * rows])?;
        QWeight::new(t, ty, cols, rows)
    };
    let norm = |width, scale| Tensor::from_f32(&ctx, &vec![scale; width], &[width]);
    let layer = |i: usize| -> Result<Layer> {
        let base = i * 100;
        Ok(Layer {
            q: w(base + 1, H, Q)?,
            k: w(base + 2, H, KV)?,
            v: w(base + 3, H, KV)?,
            gate: w(base + 4, H, Q)?,
            o: w(base + 5, Q, H)?,
            up: w(base + 6, H, FF)?,
            ff_gate: w(base + 7, H, FF)?,
            down: w(base + 8, FF, H)?,
            pre_attn: norm(H, 1.)?,
            post_attn: norm(H, 1.)?,
            q_norm: norm(128, 1. / 128f32.sqrt())?,
            k_norm: norm(128, 1.)?,
            pre_ff: norm(H, 1.)?,
            post_ff: norm(H, 1.)?,
        })
    };
    let mut model = Glimmer {
        layers: (0..4).map(layer).collect::<Result<_>>()?,
        embed: w(0, H, VOCAB)?,
        output: w(0, H, VOCAB)?,
        norm: norm(H, 1.)?,
        buffers: vec![],
        vision: None,
        draft: None,
        draft_gate: false,
        queue_draft: false,
        context: CONTEXT,
        limit: None,
        reserve: None,
    };
    crate::engine::rows::tests::compare(
        &ctx,
        &model,
        [WINDOW + PREFILL - 65, 0, 0, 0],
        |sc| &sc.sampling.sampler,
    )?;
    crate::engine::rows::tests::compare_blocks(&ctx, &model, |sc| {
        &sc.sampling.sampler
    })?;
    model.limit = Some(1 << 34);
    assert_eq!(model.max_batch_rows(), 0);
    Ok(())
}

#[test]
#[ignore = "requires LILY_GLIMMER_GGUF"]
fn glimmer_published_batch_matches_serial() -> Result<()> {
    use crate::engine::{LanguageModel, LoadOptions};
    let path = std::env::var("LILY_GLIMMER_GGUF")?;
    let ctx = MetalContext::new()?;
    let model = Glimmer::load(&ctx, path.as_ref(), &LoadOptions::default())?;
    crate::engine::rows::tests::compare(&ctx, &model, [0; 4], |sc| &sc.sampling.sampler)
}

#[test]
#[ignore = "requires LILY_GLIMMER_GGUF and LILY_DFLASH2"]
fn glimmer_dflash2_batch_matches_serial() -> Result<()> {
    use crate::engine::{LanguageModel, LoadOptions, Scheduling, VisionMode};
    let path = std::env::var("LILY_GLIMMER_GGUF")?;
    let options = LoadOptions {
        mtp_drafts: 5,
        dflash2: Some(std::env::var("LILY_DFLASH2")?.into()),
        vision: VisionMode::Off,
        ..Default::default()
    };
    let ctx = MetalContext::new()?;
    let mut model = Glimmer::load(&ctx, path.as_ref(), &options)?;
    assert!(model.supports_speculation_turns());
    // All rings start zeroed. Cross the assistant and local target ring
    // boundaries in different sessions, including during queued steps.
    let lengths = [63, 131, 95, 254];
    let slots = model.draft.as_ref().unwrap().config.ring_slots;
    let offsets = [slots - lengths[0] - 2, WINDOW + PREFILL - lengths[1] - 2, 0, 0];
    crate::engine::rows::tests::compare_assisted(
        &ctx,
        &model,
        offsets,
        lengths,
        |sc| &sc.sampling.sampler,
        |state| state.draft.as_ref().unwrap().recent_kv(state.pos, 8),
    )?;
    crate::engine::rows::tests::compare_blocks(&ctx, &model, |sc| {
        &sc.sampling.sampler
    })?;
    // Simulate the last two available positions after returning to solo
    // decode. A copied block may extend beyond the neural draft limit.
    use crate::engine::Speculation;
    use crate::kernels::sample::SamplingParams;
    model.context = 2;
    let mut state = model.new_state(&ctx, 2)?;
    let mut sc = model.new_scratch_with_capacity(&ctx, 2)?;
    let (draws, done) = model.verify(
        &ctx,
        &mut state,
        &mut sc,
        1,
        &[2, 3, 4],
        &SamplingParams::greedy(),
        1,
        0,
    )?;
    assert_eq!(draws.len(), 2);
    model.finish_speculation(&ctx, &mut state, &mut sc, 0, false, done)?;
    model.reserve = Some(1 << 34);
    assert_eq!(model.max_batch_rows(), 0);
    assert!(!model.supports_speculation_turns());
    Ok(())
}

#[test]
fn glimmer_vision_grid_and_geometry() -> Result<()> {
    use super::vision::{
        interpolate_pos_embd, muse_glimmer_grid_size, sparse_window_plan,
        unpermute_and_pixel_shuffle,
    };
    // Exact square 896x896 fits in 1024 tokens (32x32)
    assert_eq!(muse_glimmer_grid_size(896, 896, 28, 1024)?, (896, 896));
    // 1920x1080 capped at 1024 tokens keeps aspect ratio close to 16:9
    let (w, h) = muse_glimmer_grid_size(1920, 1080, 28, 1024)?;
    assert_eq!(w % 28, 0);
    assert_eq!(h % 28, 0);
    assert!((w / 28) * (h / 28) <= 1024);
    assert!(((w as f64 / h as f64) - (1920.0 / 1080.0)).abs() < 0.05);
    // Tiny image clamps to at least 1x1 block (28x28)
    assert_eq!(muse_glimmer_grid_size(10, 10, 28, 1024)?, (28, 28));

    // Sparse window grouping with non-multiple-of-win dimensions (e.g. 6x8, win=4)
    let plan = sparse_window_plan(6, 8, 4);
    assert_eq!(plan.sp_perm.len(), 48);
    // 4 windows: (4x4=16), (4x4=16), (2x4=8), (2x4=8)
    assert_eq!((plan.sparse_bounds[0], plan.sparse_bounds[1]), (0, 16));
    assert_eq!((plan.sparse_bounds[32], plan.sparse_bounds[33]), (16, 32));
    assert_eq!((plan.sparse_bounds[64], plan.sparse_bounds[65]), (32, 40));
    assert_eq!((plan.sparse_bounds[80], plan.sparse_bounds[81]), (40, 48));
    for (i, &orig) in plan.sp_perm.iter().enumerate() {
        assert_eq!(plan.inv_perm[orig], i);
        assert_eq!(plan.pos_w[i] as usize, orig % 8 + 1);
        assert_eq!(plan.pos_h[i] as usize, orig / 8 + 1);
    }

    // Bilinear pos_embd identity at exact pgrid
    let table: Vec<f32> = (0..4 * 4 * 8).map(|i| i as f32 * 0.25).collect();
    assert_eq!(interpolate_pos_embd(&table, 4, 8, 4, 4, false), table);
    // Non-square bilinear interpolation matches align_corners=false corner behavior
    let interp = interpolate_pos_embd(&table, 4, 8, 2, 2, false);
    assert_eq!(interp.len(), 2 * 2 * 8);
    // (0,0) in 2x2 maps to fy=(0.5)/0.5 - 0.5 = 0.5, fx=0.5 -> average of (0,0),(0,1),(1,0),(1,1)
    for c in 0..8 {
        let expect =
            0.25 * (table[c] + table[8 + c] + table[4 * 8 + c] + table[5 * 8 + c]);
        assert!((interp[c] - expect).abs() < 1e-6);
    }

    // Channel-outer 2x2 pixel-shuffle: out[o, c * 4 + s] = x_perm[inv_perm[raster], c]
    let (gh, gw, dim) = (4, 6, 3);
    let plan2 = sparse_window_plan(gh, gw, 2);
    let mut x_perm = vec![0.0f32; gh * gw * dim];
    for (perm_i, &raster) in plan2.sp_perm.iter().enumerate() {
        for c in 0..dim {
            x_perm[perm_i * dim + c] = (raster * 10 + c) as f32;
        }
    }
    let shuf = unpermute_and_pixel_shuffle(&x_perm, &plan2.inv_perm, gh, gw, dim, 2);
    assert_eq!(shuf.len(), (gh / 2) * (gw / 2) * dim * 4);
    for oy in 0..(gh / 2) {
        for ox in 0..(gw / 2) {
            let o = oy * (gw / 2) + ox;
            for c in 0..dim {
                for ry in 0..2 {
                    for rx in 0..2 {
                        let s = ry * 2 + rx;
                        let raster = (oy * 2 + ry) * gw + (ox * 2 + rx);
                        assert_eq!(
                            shuf[o * dim * 4 + c * 4 + s],
                            (raster * 10 + c) as f32
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn glimmer_vision_gpu_kernels_match_cpu() -> Result<()> {
    use super::vision::{
        dispatch_attn, dispatch_bias_gelu_erf, dispatch_layernorm, dispatch_rope2d,
        inv_freq_2d, tensor_from_u32,
    };
    let ctx = MetalContext::new()?;

    // 1. LayerNorm (m=5, D=1536, eps=1e-5)
    let (m, d, eps) = (5usize, 1536usize, 1e-5f32);
    let x_cpu = data(m * d, 11);
    let w_cpu = data(d, 23);
    let b_cpu = data(d, 37);
    let x_t = Tensor::from_f32(&ctx, &x_cpu, &[m * d])?;
    let w_t = Tensor::from_f32(&ctx, &w_cpu, &[d])?;
    let b_t = Tensor::from_f32(&ctx, &b_cpu, &[d])?;
    let dst_t = Tensor::zeros(&ctx, &[m * d], DType::F32)?;
    let p = ctx.begin()?;
    dispatch_layernorm(&ctx, &p, &x_t, &w_t, &b_t, &dst_t, m, d, eps)?;
    p.commit_wait()?;
    let ln_gpu = dst_t.to_f32()?;
    let mut ln_cpu = vec![0.0f32; m * d];
    for r in 0..m {
        let row = &x_cpu[r * d..(r + 1) * d];
        let mean = row.iter().sum::<f32>() / d as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for c in 0..d {
            ln_cpu[r * d + c] = (row[c] - mean) * inv * w_cpu[c] + b_cpu[c];
        }
    }
    assert_close(&ln_gpu, &ln_cpu, 1e-4, 1e-4);

    // 2. Bias + GELU-erf (both with and without bias)
    let g_in = data(m * d, 41);
    let g_t = Tensor::from_f32(&ctx, &g_in, &[m * d])?;
    let p = ctx.begin()?;
    dispatch_bias_gelu_erf(&ctx, &p, &g_t, &b_t, m, d, true)?;
    p.commit_wait()?;
    let gelu_gpu = g_t.to_f32()?;
    let erf_ref = |z: f32| -> f32 {
        let az = z.abs();
        let t = 1.0 / (1.0 + 0.3275911 * az);
        let poly = ((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
            - 0.284496736)
            * t
            + 0.254829592;
        let e = 1.0 - poly * t * (-az * az).exp();
        if z < 0.0 { -e } else { e }
    };
    let mut gelu_cpu = vec![0.0f32; m * d];
    for r in 0..m {
        for c in 0..d {
            let v = g_in[r * d + c] + b_cpu[c];
            gelu_cpu[r * d + c] =
                0.5 * v * (1.0 + erf_ref(v * std::f32::consts::FRAC_1_SQRT_2));
        }
    }
    assert_close(&gelu_gpu, &gelu_cpu, 1e-5, 1e-5);

    // 3. 2D interleaved RoPE + bidirectional windowed attention (m=25, n_head=4, head_dim=96)
    let (am, nh, hd) = (25usize, 4usize, 96usize);
    let ah = nh * hd;
    let q_in = data(am * ah, 5);
    let k_in = data(am * ah, 13);
    let v_in = data(am * ah, 29);
    let pos_w: Vec<u32> = (0..am).map(|i| (i % 5 + 1) as u32).collect();
    let pos_h: Vec<u32> = (0..am).map(|i| (i / 5 + 1) as u32).collect();
    // Window bounds straddling an 8-row WG boundary: [0..9) and [9..25)
    let mut bounds = vec![0u32; 2 * am];
    for i in 0..9 {
        bounds[2 * i] = 0;
        bounds[2 * i + 1] = 9;
    }
    for i in 9..am {
        bounds[2 * i] = 9;
        bounds[2 * i + 1] = am as u32;
    }

    let q_t = Tensor::from_f32(&ctx, &q_in, &[am * ah])?;
    let k_t = Tensor::from_f32(&ctx, &k_in, &[am * ah])?;
    let v_t = Tensor::from_f32(&ctx, &v_in, &[am * ah])?;
    let pw_t = tensor_from_u32(&ctx, &pos_w)?;
    let ph_t = tensor_from_u32(&ctx, &pos_h)?;
    let bnd_t = tensor_from_u32(&ctx, &bounds)?;
    let inv_f = inv_freq_2d(&ctx, hd, 10000.0)?;
    let out_t = Tensor::zeros(&ctx, &[am * ah], DType::F32)?;

    let p = ctx.begin()?;
    dispatch_rope2d(&ctx, &p, &q_t, &k_t, &pw_t, &ph_t, &inv_f, am, nh, hd)?;
    dispatch_attn(&ctx, &p, &q_t, &k_t, &v_t, &bnd_t, &out_t, am, nh, hd)?;
    p.commit_wait()?;

    let q_rot_gpu = q_t.to_f32()?;
    let k_rot_gpu = k_t.to_f32()?;
    let attn_gpu = out_t.to_f32()?;

    // CPU reference 2D interleaved RoPE
    let mut q_cpu = q_in.clone();
    let mut k_cpu = k_in.clone();
    let inv_cpu: Vec<f32> = (0..hd / 4)
        .map(|i| 1.0 / 10000.0f32.powf((2 * i) as f32 / (hd / 2) as f32))
        .collect();
    for r in 0..am {
        for head in 0..nh {
            let base = (r * nh + head) * hd;
            for pair in 0..hd / 2 {
                let is_h = pair >= hd / 4;
                let f = inv_cpu[if is_h { pair - hd / 4 } else { pair }];
                let pos = if is_h { pos_h[r] } else { pos_w[r] } as f32;
                let (s, c) = (pos * f).sin_cos();
                for buf in [&mut q_cpu, &mut k_cpu] {
                    let x0 = buf[base + 2 * pair];
                    let x1 = buf[base + 2 * pair + 1];
                    buf[base + 2 * pair] = x0 * c - x1 * s;
                    buf[base + 2 * pair + 1] = x0 * s + x1 * c;
                }
            }
        }
    }
    assert_close(&q_rot_gpu, &q_cpu, 1e-5, 1e-5);
    assert_close(&k_rot_gpu, &k_cpu, 1e-5, 1e-5);

    // CPU reference bidirectional windowed SDPA
    let scale = 1.0 / (hd as f32).sqrt();
    let mut attn_cpu = vec![0.0f32; am * ah];
    for r in 0..am {
        let lo = bounds[2 * r] as usize;
        let hi = bounds[2 * r + 1] as usize;
        for head in 0..nh {
            let q_off = (r * nh + head) * hd;
            let mut scores = Vec::with_capacity(hi - lo);
            let mut max_s = f32::NEG_INFINITY;
            for j in lo..hi {
                let k_off = (j * nh + head) * hd;
                let mut dp = 0.0f32;
                for c in 0..hd {
                    dp += q_cpu[q_off + c] * k_cpu[k_off + c];
                }
                let sc = dp * scale;
                max_s = max_s.max(sc);
                scores.push(sc);
            }
            let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for (idx, j) in (lo..hi).enumerate() {
                let w = exps[idx] / sum;
                let v_off = (j * nh + head) * hd;
                for c in 0..hd {
                    attn_cpu[q_off + c] += w * v_in[v_off + c];
                }
            }
        }
    }
    assert_close(&attn_gpu, &attn_cpu, 1e-4, 1e-4);
    Ok(())
}

#[test]
fn glimmer_vision_placeholder_expansion() -> Result<()> {
    use crate::embeddinggemma2::media::VisionInput;
    use crate::engine::media::{MediaPayload, MediaSpan, PreparedMedia};
    use crate::serve::api::{GlimmerPlaceholderIds, expand_glimmer_placeholders};

    let ids = GlimmerPlaceholderIds {
        boi: 200080,
        eoi: 200081,
        patch: 200092,
        vid_start: Some(200082),
        vid_end: Some(200083),
        video: Some(200091),
    };
    let dummy = |soft: usize| PreparedMedia {
        payload: MediaPayload::Image(VisionInput {
            patches: vec![],
            pos_x: vec![],
            pos_y: vec![],
            grid_w: 2,
            grid_h: 2,
            n_patches: 4,
            soft_tokens: soft,
        }),
        spans: vec![],
        digest: [0u8; 32],
    };
    let mut media = vec![dummy(3), dummy(2)];
    let prompt = vec![200000, 10, 200092, 20, 200092, 30];
    let expanded = expand_glimmer_placeholders(&prompt, &ids, &mut media)?;
    assert_eq!(
        expanded,
        vec![
            200000, 10, 200080, 200092, 200092, 200092, 200081, 20, 200080, 200092,
            200092, 200081, 30
        ]
    );
    assert_eq!(media[0].spans, vec![MediaSpan { start: 3, len: 3, non_causal: false }]);
    assert_eq!(media[1].spans, vec![MediaSpan { start: 9, len: 2, non_causal: false }]);
    // Rejects stray <|image_start|>
    let mut empty = vec![];
    assert!(expand_glimmer_placeholders(&[1, 200080, 2], &ids, &mut empty).is_err());
    // Rejects <|video|>
    assert!(expand_glimmer_placeholders(&[1, 200091, 2], &ids, &mut empty).is_err());
    Ok(())
}

/// Without `--memory-limit-gb`, the limit comes from the file sizes, so it
/// has to see the projector the vision tower maps: the one beside the model,
/// an explicit `--mmproj` over it, and none with vision off.
#[test]
fn glimmer_memory_plan_counts_mmproj() -> Result<()> {
    use crate::engine::{LoadOptions, VisionMode};
    use std::path::{Path, PathBuf};

    /// The smallest GGUF `find_mmproj_beside` takes for Glimmer's projector.
    fn mmproj_gguf() -> Vec<u8> {
        fn key(b: &mut Vec<u8>, k: &str, ty: u32) {
            b.extend((k.len() as u64).to_le_bytes());
            b.extend(k.as_bytes());
            b.extend(ty.to_le_bytes());
        }
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(4u64.to_le_bytes());
        for (k, v) in [
            ("general.architecture", "clip"),
            ("clip.vision.projector_type", "muse-glimmer-1.5"),
        ] {
            key(&mut b, k, 8);
            b.extend((v.len() as u64).to_le_bytes());
            b.extend(v.as_bytes());
        }
        key(&mut b, "clip.has_vision_encoder", 7);
        b.push(1);
        key(&mut b, "clip.vision.projection_dim", 10);
        b.extend((H as u64).to_le_bytes());
        b
    }

    let dir = std::env::temp_dir()
        .join(format!("lily-glimmer-mmproj-plan-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;
    let model = dir.join("glimmer.gguf");
    let beside = dir.join("mmproj-glimmer.gguf");
    std::fs::write(&beside, mmproj_gguf())?;
    let explicit = PathBuf::from("explicit-mmproj.gguf");

    let plan = |options: &LoadOptions| -> Result<(Option<PathBuf>, Option<PathBuf>)> {
        let mut counted = None;
        let (loaded, limit) = engine::plan_memory(&model, options, |p| {
            counted = p.map(Path::to_path_buf);
            Some(1 << 30)
        })?;
        assert_eq!(limit, Some(1 << 30));
        Ok((loaded, counted))
    };
    let auto = plan(&LoadOptions { vision: VisionMode::Auto, ..Default::default() });
    let off = plan(&LoadOptions { vision: VisionMode::Off, ..Default::default() });
    let given =
        plan(&LoadOptions { mmproj: Some(explicit.clone()), ..Default::default() });
    std::fs::remove_dir_all(&dir)?;

    assert_eq!(auto?, (Some(beside.clone()), Some(beside)));
    assert_eq!(off?, (None, None));
    assert_eq!(given?, (Some(explicit.clone()), Some(explicit)));
    Ok(())
}

#[test]
#[ignore = "requires LILY_GLIMMER_MMPROJ"]
fn glimmer_vision_published_mmproj() -> Result<()> {
    use super::vision::{GlimmerVision, preprocess_rgb};
    use crate::qwen4exp::image::{ImageLimits, RgbImage};
    let path = std::path::PathBuf::from(std::env::var("LILY_GLIMMER_MMPROJ")?);
    let ctx = MetalContext::new()?;
    let tower = GlimmerVision::load(&ctx, &path, H)?;
    if tower.has_ane() {
        assert!(
            tower.ane_non_vulkan_bytes() > 0,
            "loaded ANE vision tower must report non-zero non-Vulkan resident bytes"
        );
    } else {
        assert_eq!(tower.ane_non_vulkan_bytes(), 0);
    }
    let no_dmabuf = std::env::var("LILY_ANE_NO_DMABUF")
        .ok()
        .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "on" | "yes"));
    let hybrid_req = std::env::var("LILY_ANE_VISION")
        .ok()
        .is_some_and(|v| v.trim().to_ascii_lowercase().starts_with("hybrid"));
    if hybrid_req && no_dmabuf {
        assert!(
            !tower.has_ane(),
            "hybrid ANE vision must skip loading when dma-buf/SYNC_FD is disabled"
        );
        assert_eq!(tower.ane_non_vulkan_bytes(), 0);
    }
    let (w, h) = (224usize, 224usize);
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 3;
            rgb[off] = (x % 256) as u8;
            rgb[off + 1] = (y % 256) as u8;
            rgb[off + 2] = ((x + y) % 256) as u8;
        }
    }
    let img = RgbImage::new(w, h, rgb)?;
    let vis = preprocess_rgb(&img, &ImageLimits::default(), &tower.cfg)?;
    let t0 = std::time::Instant::now();
    let embs = tower.encode(&ctx, &vis)?;
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(embs.len(), vis.soft_tokens * H);
    assert!(embs.iter().all(|v| v.is_finite()));
    let norm: f32 = embs.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(norm > 1.0, "expected non-trivial vision embeddings, got norm {norm}");
    eprintln!(
        "Glimmer vision encoded {}x{} -> {} patches -> {} soft tokens in {:.1} ms (L2 norm={:.2}, ane={}, ane_non_vk={:.1} MiB)",
        w,
        h,
        vis.n_patches,
        vis.soft_tokens,
        ms,
        norm,
        tower.has_ane(),
        tower.ane_non_vulkan_bytes() as f64 / (1u64 << 20) as f64
    );
    Ok(())
}

#[test]
#[ignore = "requires LILY_GLIMMER_MMPROJ"]
fn glimmer_vision_ane_896_bench() -> Result<()> {
    use super::vision::{GlimmerVision, preprocess_rgb};
    use crate::qwen4exp::image::{ImageLimits, RgbImage};
    let path = std::path::PathBuf::from(std::env::var("LILY_GLIMMER_MMPROJ")?);
    let ctx = MetalContext::new()?;
    let tower = GlimmerVision::load(&ctx, &path, H)?;
    for &(w, h) in &[(224usize, 224usize), (896, 896)] {
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 3;
                rgb[off] = ((x * 3 + y) % 256) as u8;
                rgb[off + 1] = ((y * 5 + x) % 256) as u8;
                rgb[off + 2] = ((x ^ y) % 256) as u8;
            }
        }
        let img = RgbImage::new(w, h, rgb)?;
        let vis = preprocess_rgb(&img, &ImageLimits::default(), &tower.cfg)?;
        let _warm = tower.encode(&ctx, &vis)?;
        let iters = 3usize;
        let t0 = std::time::Instant::now();
        let mut last = Vec::new();
        for _ in 0..iters {
            last = tower.encode(&ctx, &vis)?;
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        assert_eq!(last.len(), vis.soft_tokens * H);
        assert!(last.iter().all(|v| v.is_finite()));
        let norm: f32 = last.iter().map(|v| v * v).sum::<f32>().sqrt();
        eprintln!(
            "Glimmer vision {w}x{h} ({} patches -> {} soft tokens): {ms:.1} ms (L2 norm={norm:.2})",
            vis.n_patches, vis.soft_tokens
        );
    }
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn glimmer_vision_ane_env_parsing() {
    use super::vision_ane::{
        AneVisionMode, is_supported_ane_device, parse_vision_ane_env,
        resolve_vision_ane_mode,
    };
    use crate::ane::{
        AneDeviceInfo, DRM_ANE_ABI_V1, DRM_ANE_ABI_V3, DRM_ANE_CHIP_H15,
        DRM_ANE_CHIP_H16, DRM_ANE_CHIP_H17,
    };
    use crate::ane_ffn::AneQuant;
    assert_eq!(parse_vision_ane_env(None, false), None);
    assert_eq!(
        parse_vision_ane_env(None, true),
        Some(AneVisionMode::Full(AneQuant::Fp16))
    );
    assert_eq!(parse_vision_ane_env(Some("0"), true), None);
    assert_eq!(parse_vision_ane_env(Some("off"), true), None);
    assert_eq!(
        parse_vision_ane_env(Some("int8"), false),
        Some(AneVisionMode::Full(AneQuant::Int8))
    );
    assert_eq!(
        parse_vision_ane_env(Some("int4"), false),
        Some(AneVisionMode::Full(AneQuant::Int4))
    );
    assert_eq!(
        parse_vision_ane_env(Some("hybrid"), false),
        Some(AneVisionMode::Hybrid(AneQuant::Int8))
    );
    assert_eq!(
        parse_vision_ane_env(Some("hybrid:fp16"), false),
        Some(AneVisionMode::Hybrid(AneQuant::Fp16))
    );

    // Auto-enable only engages on non-matrix-unit GPUs with dma-buf + SYNC_FD.
    assert_eq!(
        resolve_vision_ane_mode(None, false, true),
        Some((AneVisionMode::Full(AneQuant::Fp16), true))
    );
    assert_eq!(resolve_vision_ane_mode(None, true, true), None);
    assert_eq!(resolve_vision_ane_mode(None, false, false), None);
    assert_eq!(resolve_vision_ane_mode(Some("off"), false, true), None);

    // Explicit full mode can still run in MmapInPlace when dmabuf_sync is false.
    assert_eq!(
        resolve_vision_ane_mode(Some("int8"), true, false),
        Some((AneVisionMode::Full(AneQuant::Int8), false))
    );

    // Hybrid mode requires dma-buf + SYNC_FD; skip loading when unavailable so
    // unused MmapInPlace programs are not compiled or pinned.
    assert_eq!(
        resolve_vision_ane_mode(Some("hybrid"), true, true),
        Some((AneVisionMode::Hybrid(AneQuant::Int8), false))
    );
    assert_eq!(
        resolve_vision_ane_mode(Some("hybrid:fp16"), true, true),
        Some((AneVisionMode::Hybrid(AneQuant::Fp16), false))
    );
    assert_eq!(
        resolve_vision_ane_mode(Some("hybrid:int4"), true, true),
        Some((AneVisionMode::Hybrid(AneQuant::Int4), false))
    );
    for raw in ["hybrid", "hybrid:int8", "hybrid:fp16", "hybrid:int4"] {
        assert_eq!(resolve_vision_ane_mode(Some(raw), true, false), None);
        assert_eq!(resolve_vision_ane_mode(Some(raw), false, false), None);
    }

    // Device filter requires ABI v3, in-place surface support, non-wedged state,
    // and a supported HWX target chip family (H16/H17, not H15).
    let make_dev =
        |abi: u32, minor: i32, chip: u32, wedged: Option<bool>| AneDeviceInfo {
            path: std::path::PathBuf::from("/dev/accel/accel0"),
            driver_name: "apple-ane".to_owned(),
            driver_desc: String::new(),
            drm_major: 1,
            drm_minor: minor,
            abi_version: abi,
            chip_family: chip,
            cap_flags: 0,
            wedged,
        };
    assert!(is_supported_ane_device(&make_dev(
        DRM_ANE_ABI_V3,
        2,
        DRM_ANE_CHIP_H16,
        Some(false)
    )));
    assert!(is_supported_ane_device(&make_dev(
        DRM_ANE_ABI_V3,
        1,
        DRM_ANE_CHIP_H17,
        None
    )));
    assert!(!is_supported_ane_device(&make_dev(
        DRM_ANE_ABI_V3,
        2,
        DRM_ANE_CHIP_H15,
        Some(false)
    )));
    assert!(!is_supported_ane_device(&make_dev(
        DRM_ANE_ABI_V3,
        0,
        DRM_ANE_CHIP_H16,
        Some(false)
    )));
    assert!(!is_supported_ane_device(&make_dev(
        DRM_ANE_ABI_V3,
        2,
        DRM_ANE_CHIP_H16,
        Some(true)
    )));
    assert!(!is_supported_ane_device(&make_dev(
        DRM_ANE_ABI_V1,
        2,
        DRM_ANE_CHIP_H16,
        Some(false)
    )));
}

#[test]
fn glimmer_context_fit_accounts_for_extra_resident_bytes() -> Result<()> {
    let peak = (cache::PER_TOKEN + 4 * KV) as u64;
    let vulkan_bytes = 24usize << 30;
    let scratch = 512u64 << 20;
    let base_session = 128u64 << 20;
    let extra = 200 * peak as usize;
    let limit =
        vulkan_bytes as u64 + scratch + base_session + (1024 + VERIFY) as u64 * peak;

    let (ctx_gpu, res_gpu) =
        engine::fit_context_for_limit(limit, vulkan_bytes, 0, scratch, base_session)?;
    let (ctx_ane, res_ane) = engine::fit_context_for_limit(
        limit,
        vulkan_bytes,
        extra,
        scratch,
        base_session,
    )?;
    assert_eq!(ctx_gpu, 1024);
    assert_eq!(ctx_ane, 824);
    assert_eq!(res_gpu - res_ane, 200 * peak);

    // When non-Vulkan ANE memory pushes context below 512 tokens, fitting fails
    // so auto-enabled ANE can be dropped and retried on GPU.
    let tight_extra = 600 * peak as usize;
    assert!(
        engine::fit_context_for_limit(
            limit,
            vulkan_bytes,
            tight_extra,
            scratch,
            base_session
        )
        .is_err()
    );
    let (ctx_after_drop, _) =
        engine::fit_context_for_limit(limit, vulkan_bytes, 0, scratch, base_session)?;
    assert_eq!(ctx_after_drop, 1024);
    Ok(())
}

#[test]
fn packed_attention_uses_serial_key_partition() {
    use crate::kernels::inkling2::{glimmer_gqa16_enabled, glimmer_run_width};
    if glimmer_gqa16_enabled() {
        assert_eq!(glimmer_run_width(63, 4, 0, true), 1);
        assert_eq!(glimmer_run_width(23, 4, 0, true), 4);
        assert_eq!(glimmer_run_width(127, 2, 0, true), 1);
        assert_eq!(glimmer_run_width(210, 2, 0, true), 2);
    }
    assert_eq!(glimmer_run_width(23, 4, 0, false), 1);
    assert_eq!(glimmer_run_width(127, 2, 0, false), 1);
    assert_eq!(glimmer_run_width(2048, 4, WINDOW, false), 4);
    assert_eq!(glimmer_run_width(2048, 4, WINDOW, true), 4);
    assert_eq!(glimmer_run_width(210, 2, 0, false), 2);
}

#[test]
fn glimmer_attn_gqa16_matches_cpu_and_is_row_invariant() -> Result<()> {
    use rand::{Rng, SeedableRng, rngs::StdRng};

    let ctx = MetalContext::new()?;
    let mut rng = StdRng::seed_from_u64(0x61a16);

    // Non-trivial random Q, K, V, gate across both single-chunk (pos <= 15) and
    // multi-chunk (pos = 23, 255, 4096) global attention, plus rows > 8 chunking.
    for &(pos, rows) in &[
        (0usize, 1usize),
        (5, 6),
        (11, 4),
        (23, 4),
        (31, 3),
        (63, 5),
        (255, 8),
        (521, 6),
        (4096, 6),
        (4096, 12),
        (4096, 16),
    ] {
        let slots = pos + rows;
        let q_data: Vec<f32> =
            (0..rows * Q).map(|_| rng.gen_range(-1.5..1.5)).collect();
        let g_data: Vec<f32> =
            (0..rows * Q).map(|_| rng.gen_range(-2.0..2.0)).collect();
        let k_f16: Vec<f16> =
            (0..slots * KV).map(|_| f16::from_f32(rng.gen_range(-1.5..1.5))).collect();
        let v_f16: Vec<f16> =
            (0..slots * KV).map(|_| f16::from_f32(rng.gen_range(-1.5..1.5))).collect();

        let q = Tensor::from_f32(&ctx, &q_data, &[rows * Q])?;
        let gate = Tensor::from_f32(&ctx, &g_data, &[rows * Q])?;
        let k = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&k_f16),
            &[slots, KV],
            DType::F16,
        )?;
        let v = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&v_f16),
            &[slots, KV],
            DType::F16,
        )?;
        let out = Tensor::zeros(&ctx, &[rows * Q], DType::F32)?;
        let partial = Tensor::zeros(
            &ctx,
            &[rows * 32 * inkling2::ATTN_SPLIT_MAX_CHUNKS * 130],
            DType::F32,
        )?;
        let q_pack = Tensor::zeros(
            &ctx,
            &[rows * inkling2::GLIMMER_Q_PACK_U32_PER_ROW],
            DType::U32,
        )?;

        let p = ctx.begin()?;
        inkling2::glimmer_attention(
            &ctx, &p, &q, &k, &v, &gate, &out, &partial, &q_pack, rows, pos, 0, false,
        )?;
        p.commit_wait()?;
        let got = out.to_f32()?;

        // Check CPU F64 reference on smaller cases and first/last row on large cases.
        let check_rows: Vec<usize> =
            if slots <= 600 { (0..rows).collect() } else { vec![0, rows - 1] };
        let scale = 1.0f64 / 128.0f64.sqrt();
        for &r in &check_rows {
            let n_keys = pos + r + 1;
            for h in 0..32 {
                let kv_h = h / 16;
                let q_slice = &q_data[(r * 32 + h) * 128..][..128];
                let g_slice = &g_data[(r * 32 + h) * 128..][..128];
                let mut scores = Vec::with_capacity(n_keys);
                let mut mx = f64::NEG_INFINITY;
                for key in 0..n_keys {
                    let k_slice = &k_f16[key * KV + kv_h * 128..][..128];
                    let mut dot = 0.0f64;
                    for d in 0..128 {
                        dot += (q_slice[d] as f64) * (k_slice[d].to_f32() as f64);
                    }
                    let s = dot * scale;
                    mx = mx.max(s);
                    scores.push(s);
                }
                let mut denom = 0.0f64;
                let mut acc = [0.0f64; 128];
                for (key, &s) in scores.iter().enumerate() {
                    let w = (s - mx).exp();
                    denom += w;
                    let v_slice = &v_f16[key * KV + kv_h * 128..][..128];
                    for d in 0..128 {
                        acc[d] += w * (v_slice[d].to_f32() as f64);
                    }
                }
                let mut expected = [0.0f32; 128];
                for d in 0..128 {
                    let sig = 1.0 / (1.0 + (-(g_slice[d] as f64)).exp());
                    expected[d] = ((acc[d] / denom) * sig) as f32;
                }
                let actual = &got[(r * 32 + h) * 128..][..128];
                let max_err = actual
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 2e-5,
                    "pos={pos} rows={rows} r={r} h={h}: max_err={max_err:.3e}"
                );
                assert_close(actual, &expected, 2e-5, 2e-5);
            }
        }

        // Bit-exact row invariance vs serial rows=1 when glimmer_run_width allows it.
        if rows > 1
            && inkling2::glimmer_run_width(pos, rows, 0, ctx.matrix_units()) == rows
        {
            let out1 = Tensor::zeros(&ctx, &[Q], DType::F32)?;
            let partial1 = Tensor::zeros(
                &ctx,
                &[32 * inkling2::ATTN_SPLIT_MAX_CHUNKS * 130],
                DType::F32,
            )?;
            let q_pack1 = Tensor::zeros(
                &ctx,
                &[inkling2::GLIMMER_Q_PACK_U32_PER_ROW],
                DType::U32,
            )?;
            for r in 0..rows {
                let q1 = q.view(r * Q, &[Q])?;
                let g1 = gate.view(r * Q, &[Q])?;
                let p = ctx.begin()?;
                inkling2::glimmer_attention(
                    &ctx,
                    &p,
                    &q1,
                    &k,
                    &v,
                    &g1,
                    &out1,
                    &partial1,
                    &q_pack1,
                    1,
                    pos + r,
                    0,
                    false,
                )?;
                p.commit_wait()?;
                let ser = out1.to_f32()?;
                let bat = &got[r * Q..(r + 1) * Q];
                for (idx, (&a, &b)) in ser.iter().zip(bat).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "pos={pos} rows={rows} r={r} idx={idx}: {a} != {b}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "100k-1M Glimmer global attention benchmark"]
fn glimmer_long_context_attn_bench() -> Result<()> {
    crate::instance::acquire()?;
    let ctx = MetalContext::new()?;
    const GLOBAL_LAYERS: usize = 13;
    const CONTEXTS: &[usize] = &[102_400, 262_144, 524_288, 1_048_576];
    const ROWS_LIST: &[usize] = &[1, 4, 6, 8, 12, 16];
    let max_slots = *CONTEXTS.last().unwrap() + *ROWS_LIST.last().unwrap();

    // Fill 13 independent global KV layers (13.96 GB at 1M) so nothing sits in SLC.
    let seed_toks = 1024usize;
    let mut k_chunk = vec![f16::ZERO; seed_toks * KV];
    let mut v_chunk = vec![f16::ZERO; seed_toks * KV];
    for i in 0..seed_toks * KV {
        k_chunk[i] = f16::from_f32((((i * 37) % 97) as f32 - 48.0) * 0.02);
        v_chunk[i] = f16::from_f32((((i * 53) % 89) as f32 - 44.0) * 0.02);
    }
    let k_bytes: &[u8] = bytemuck::cast_slice(&k_chunk);
    let v_bytes: &[u8] = bytemuck::cast_slice(&v_chunk);

    let mut ks = Vec::with_capacity(GLOBAL_LAYERS);
    let mut vs = Vec::with_capacity(GLOBAL_LAYERS);
    for _ in 0..GLOBAL_LAYERS {
        let k = Tensor::zeros(&ctx, &[max_slots, KV], DType::F16)?;
        let v = Tensor::zeros(&ctx, &[max_slots, KV], DType::F16)?;
        for off in (0..max_slots).step_by(seed_toks) {
            let n = (max_slots - off).min(seed_toks);
            let bytes = n * KV * 2;
            k.view(off * KV, &[n * KV])?.write_bytes(&k_bytes[..bytes])?;
            v.view(off * KV, &[n * KV])?.write_bytes(&v_bytes[..bytes])?;
        }
        ks.push(k);
        vs.push(v);
    }

    let max_rows = *ROWS_LIST.last().unwrap();
    let q_data: Vec<f32> =
        (0..max_rows * Q).map(|i| (((i * 19) % 61) as f32 - 30.0) * 0.03).collect();
    let g_data: Vec<f32> =
        (0..max_rows * Q).map(|i| (((i * 23) % 41) as f32 - 20.0) * 0.05).collect();
    let q = Tensor::from_f32(&ctx, &q_data, &[max_rows * Q])?;
    let gate = Tensor::from_f32(&ctx, &g_data, &[max_rows * Q])?;
    let out = Tensor::zeros(&ctx, &[max_rows * Q], DType::F32)?;
    let partial = Tensor::zeros(
        &ctx,
        &[max_rows * 32 * inkling2::ATTN_SPLIT_MAX_CHUNKS * 130],
        DType::F32,
    )?;
    let q_pack = Tensor::zeros(
        &ctx,
        &[max_rows * inkling2::GLIMMER_Q_PACK_U32_PER_ROW],
        DType::U32,
    )?;

    let mode =
        if inkling2::glimmer_gqa16_enabled() { "gqa16" } else { "split_baseline" };
    eprintln!("=== Glimmer 13-layer global attention benchmark (mode={mode}) ===");
    for &pos in CONTEXTS {
        for &rows in ROWS_LIST {
            let qv = q.view(0, &[rows * Q])?;
            let gv = gate.view(0, &[rows * Q])?;
            let ov = out.view(0, &[rows * Q])?;
            let pv = partial
                .view(0, &[rows * 32 * inkling2::ATTN_SPLIT_MAX_CHUNKS * 130])?;
            let qpv = q_pack.view(0, &[rows * inkling2::GLIMMER_Q_PACK_U32_PER_ROW])?;
            let run_once = || -> Result<()> {
                let p = ctx.begin()?;
                for l in 0..GLOBAL_LAYERS {
                    inkling2::glimmer_attention(
                        &ctx, &p, &qv, &ks[l], &vs[l], &gv, &ov, &pv, &qpv, rows, pos,
                        0, false,
                    )?;
                    p.memory_barrier()?;
                }
                p.commit_wait()
            };
            // Warmup
            for _ in 0..2 {
                run_once()?;
            }
            let iters = if pos >= 524_288 && mode == "split_baseline" && rows >= 4 {
                2
            } else {
                5
            };
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                run_once()?;
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let kv_bytes = (GLOBAL_LAYERS as f64) * ((pos + rows) as f64) * 1024.0;
            let eff_gbps = kv_bytes / (ms * 1e6);
            eprintln!(
                "mode={mode:<14} ctx={pos:>7} rows={rows} : {ms:7.2} ms \
                 (13 layers) | KV={:.2} GB | eff={eff_gbps:5.1} GB/s",
                kv_bytes / 1e9
            );
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn glimmer_tree_attn_matches_serial() -> Result<()> {
    use rand::{Rng, SeedableRng, rngs::StdRng};

    let ctx = MetalContext::new()?;
    let mut rng = StdRng::seed_from_u64(0x73ee_1616);

    // 16-node branching tree in topological order (parent[i] < i).
    let parents: [u32; 16] = [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 5, 7, 7, 8, 10, 11];
    let mut depths = [0u32; 16];
    let mut masks = [0u32; 16];
    masks[0] = 1u32;
    for i in 1..16 {
        let p = parents[i] as usize;
        depths[i] = depths[p] + 1;
        masks[i] = masks[p] | (1u32 << i);
    }

    let t_depths =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&depths), &[16], DType::U32)?;
    let t_masks =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&masks), &[16], DType::U32)?;

    // Test both global (window=0) and local SWA (window=2048, across boundary pos=2040, 2057, 4105).
    for &(pos, window) in
        &[(0usize, 0usize), (137, 0), (2040, WINDOW), (2057, WINDOW), (4105, WINDOW)]
    {
        let m = 16usize;
        let slots = if window == 0 { pos + m } else { WINDOW + m };
        let q_data: Vec<f32> = (0..m * Q).map(|_| rng.gen_range(-1.5..1.5)).collect();
        let g_data: Vec<f32> = (0..m * Q).map(|_| rng.gen_range(-2.0..2.0)).collect();
        let k_f16: Vec<f16> =
            (0..slots * KV).map(|_| f16::from_f32(rng.gen_range(-1.5..1.5))).collect();
        let v_f16: Vec<f16> =
            (0..slots * KV).map(|_| f16::from_f32(rng.gen_range(-1.5..1.5))).collect();

        let q = Tensor::from_f32(&ctx, &q_data, &[m * Q])?;
        let gate = Tensor::from_f32(&ctx, &g_data, &[m * Q])?;
        let k = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&k_f16),
            &[slots, KV],
            DType::F16,
        )?;
        let v = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&v_f16),
            &[slots, KV],
            DType::F16,
        )?;
        let out = Tensor::zeros(&ctx, &[m * Q], DType::F32)?;
        let partial = Tensor::zeros(
            &ctx,
            &[m * 32 * inkling2::ATTN_SPLIT_MAX_CHUNKS * 130],
            DType::F32,
        )?;
        let q_pack = Tensor::zeros(
            &ctx,
            &[m * inkling2::GLIMMER_TREE_Q_PACK_U32_PER_ROW],
            DType::U32,
        )?;

        let p = ctx.begin()?;
        inkling2::glimmer_attention_tree(
            &ctx, &p, &q, &k, &v, &gate, &out, &partial, &q_pack, &t_depths, &t_masks,
            m, pos, window,
        )?;
        p.commit_wait()?;
        let got = out.to_f32()?;

        // Check tree nodes against exact F64 CPU reference over their exact ancestor path.
        let scale = 1.0f64 / 128.0f64.sqrt();
        for r in [0usize, 1, 2, 5, 11, 15] {
            let logical_pos = pos + depths[r] as usize;
            let k_start = if window != 0 && logical_pos + 1 > window {
                logical_pos + 1 - window
            } else {
                0
            };
            let mut valid_keys: Vec<usize> = (k_start..pos).collect();
            for j in 0..=r {
                if ((masks[r] >> j) & 1) != 0 {
                    valid_keys.push(pos + j);
                }
            }
            for h in 0..32 {
                let kv = h / 16;
                let q_off = (r * 32 + h) * 128;
                let mut scores = Vec::with_capacity(valid_keys.len());
                let mut mx = f64::NEG_INFINITY;
                for &ki in &valid_keys {
                    let slot = if window != 0 { ki % slots } else { ki };
                    let k_off = slot * KV + kv * 128;
                    let mut dot = 0.0f64;
                    for d in 0..128 {
                        dot += f64::from(q_data[q_off + d])
                            * f64::from(k_f16[k_off + d].to_f32());
                    }
                    let s = dot * scale;
                    scores.push(s);
                    mx = mx.max(s);
                }
                let mut sum = 0.0f64;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                for d in 0..128 {
                    let mut acc = 0.0f64;
                    for (idx, &ki) in valid_keys.iter().enumerate() {
                        let slot = if window != 0 { ki % slots } else { ki };
                        let v_off = slot * KV + kv * 128;
                        acc += scores[idx] * f64::from(v_f16[v_off + d].to_f32());
                    }
                    let gv = f64::from(g_data[q_off + d]);
                    let sig = 1.0 / (1.0 + (-gv).exp());
                    let expected = (acc / sum) * sig;
                    let actual = f64::from(got[q_off + d]);
                    let err = (actual - expected).abs();
                    assert!(
                        err < 2e-5,
                        "tree attn mismatch pos={pos} window={window} r={r} h={h} d={d}: \
                         got={actual} expected={expected} err={err}"
                    );
                }
            }
        }
    }

    // Bit-identity on linear chains against linear verify (`glimmer_attention`)
    // across both global (GQA-16 / split fallback) and local SWA (window=2048).
    let lin_depths: [u32; 16] = std::array::from_fn(|i| i as u32);
    let lin_masks: [u32; 16] = std::array::from_fn(|i| (1u32 << (i + 1)) - 1);
    let t_lin_depths =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&lin_depths), &[16], DType::U32)?;
    let t_lin_masks =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&lin_masks), &[16], DType::U32)?;

    let cases: &[(usize, usize, usize)] = &[
        (0, 1, 0),
        (31, 3, 0),
        (63, 5, 0),
        (137, 12, 0),
        (521, 16, 0),
        (0, 4, WINDOW),
        (137, 16, WINDOW),
        (2040, 16, WINDOW),
        (2057, 4, WINDOW),
        (4105, 16, WINDOW),
    ];
    for &(pos, m, window) in cases {
        let slots = if window == 0 { pos + m } else { WINDOW + m };
        let q_data: Vec<f32> = (0..m * Q).map(|_| rng.gen_range(-1.5..1.5)).collect();
        let g_data: Vec<f32> = (0..m * Q).map(|_| rng.gen_range(-2.0..2.0)).collect();
        let k_f16: Vec<f16> =
            (0..slots * KV).map(|_| f16::from_f32(rng.gen_range(-1.5..1.5))).collect();
        let v_f16: Vec<f16> =
            (0..slots * KV).map(|_| f16::from_f32(rng.gen_range(-1.5..1.5))).collect();

        let q = Tensor::from_f32(&ctx, &q_data, &[m * Q])?;
        let gate = Tensor::from_f32(&ctx, &g_data, &[m * Q])?;
        let k = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&k_f16),
            &[slots, KV],
            DType::F16,
        )?;
        let v = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&v_f16),
            &[slots, KV],
            DType::F16,
        )?;
        let out_tree = Tensor::zeros(&ctx, &[m * Q], DType::F32)?;
        let out_lin = Tensor::zeros(&ctx, &[m * Q], DType::F32)?;
        let partial = Tensor::zeros(
            &ctx,
            &[m * 32 * inkling2::ATTN_SPLIT_MAX_CHUNKS * 130],
            DType::F32,
        )?;
        let q_pack = Tensor::zeros(
            &ctx,
            &[m * inkling2::GLIMMER_TREE_Q_PACK_U32_PER_ROW],
            DType::U32,
        )?;

        let p = ctx.begin()?;
        inkling2::glimmer_attention_tree(
            &ctx,
            &p,
            &q,
            &k,
            &v,
            &gate,
            &out_tree,
            &partial,
            &q_pack,
            &t_lin_depths,
            &t_lin_masks,
            m,
            pos,
            window,
        )?;
        p.commit_wait()?;

        let p = ctx.begin()?;
        inkling2::glimmer_attention(
            &ctx, &p, &q, &k, &v, &gate, &out_lin, &partial, &q_pack, m, pos, window,
            false,
        )?;
        p.commit_wait()?;

        let got_tree = out_tree.to_f32()?;
        let got_lin = out_lin.to_f32()?;
        for (idx, (&a, &b)) in got_tree.iter().zip(&got_lin).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "tree vs linear bit mismatch pos={pos} m={m} window={window} idx={idx}: \
                 tree={a} ({:#010x}) linear={b} ({:#010x})",
                a.to_bits(),
                b.to_bits()
            );
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn cpu_dflash2_tree_selector(
    cand_ids: &[u32],
    cand_vals: &[f32],
    h_proj: Option<&[half::bf16]>,
    pred_cb: Option<&[half::bf16]>,
    succ_cb: Option<&[half::bf16]>,
    anchor: u32,
    num_pred: usize,
    tree_budget: usize,
    vocab_size: usize,
    rank: usize,
    top_k: usize,
    output_mult: f32,
    softcap: f32,
    softcap_after: bool,
    min_logp: f32,
) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>, usize) {
    let budget = tree_budget.min(16);
    let top_k = top_k.min(16);
    let mut child_logp = [[f32::NEG_INFINITY; 16]; 16];
    let mut child_used = [[true; 16]; 16];
    let mut tok = vec![anchor];
    let mut parent = vec![0u32];
    let mut depth = vec![0u32];
    let mut mask = vec![1u32];
    let mut logp = vec![0.0f32];

    for step in 0..budget {
        let node = tok.len() - 1;
        let d = depth[node] as usize;
        if d < num_pred {
            let prev = tok[node] as usize;
            let prev_ok = prev < vocab_size;
            let mut pred_vec = vec![0.0f32; rank];
            if rank > 0 && prev_ok {
                let hp = h_proj.expect("h_proj");
                let pc = pred_cb.expect("pred_cb");
                for i in 0..rank {
                    pred_vec[i] =
                        pc[prev * rank + i].to_f32() * hp[d * rank + i].to_f32();
                }
            }
            let mut scores = [f32::NEG_INFINITY; 16];
            for c in 0..top_k {
                let cid = cand_ids[d * top_k + c] as usize;
                if cid < vocab_size {
                    let mut tr = 0.0f32;
                    if rank > 0 {
                        let sc = succ_cb.expect("succ_cb");
                        for (i, &pv) in pred_vec.iter().enumerate() {
                            tr += pv * sc[cid * rank + i].to_f32();
                        }
                    }
                    let mut u = cand_vals[d * top_k + c] * output_mult;
                    if softcap > 0.0 && !softcap_after {
                        u = (u / softcap).tanh() * softcap;
                    }
                    let mut s = u + tr;
                    if softcap > 0.0 && softcap_after {
                        s = (s / softcap).tanh() * softcap;
                    }
                    scores[c] = s;
                }
            }
            let mx = scores[..top_k].iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_e: f32 = scores[..top_k]
                .iter()
                .filter(|s| s.is_finite())
                .map(|&s| (s - mx).exp())
                .sum();
            let log_z = mx + sum_e.max(1e-30).ln();
            for c in 0..top_k {
                if scores[c].is_finite() {
                    child_logp[node][c] = logp[node] + (scores[c] - log_z);
                    child_used[node][c] = false;
                }
            }
        }
        if step + 1 >= budget {
            break;
        }
        let mut best: Option<(usize, usize, f32)> = None;
        for u in 0..=step {
            if (depth[u] as usize) >= num_pred {
                continue;
            }
            for c in 0..top_k {
                if !child_used[u][c] {
                    let lp = child_logp[u][c];
                    if best.is_none_or(|(_, _, blp)| lp > blp) {
                        best = Some((u, c, lp));
                    }
                }
            }
        }
        let Some((best_u, best_c, best_lp)) = best else {
            break;
        };
        if step >= 1 && best_lp < min_logp {
            break;
        }
        child_used[best_u][best_c] = true;
        let nxt = step + 1;
        let pd = depth[best_u] as usize;
        tok.push(cand_ids[pd * top_k + best_c]);
        parent.push(best_u as u32);
        depth.push((pd + 1) as u32);
        mask.push(mask[best_u] | (1u32 << nxt));
        logp.push(best_lp);
    }
    let max_d = depth.iter().copied().max().unwrap_or(0) as usize;
    (tok, parent, depth, mask, max_d)
}

#[cfg(target_os = "linux")]
#[test]
fn dflash2_tree_selector_matches_cpu() -> Result<()> {
    use half::bf16;
    use rand::{Rng, SeedableRng, rngs::StdRng};

    let ctx = MetalContext::new()?;
    let mut rng = StdRng::seed_from_u64(0xdf27_3ee1);

    // Build well-separated candidate logits and rank-256 BF16 codebooks so
    // branching is genuinely exercised without near-tie F32 sensitivity.
    let vocab = 64usize;
    let rank_full = 256usize;
    let top_k = 16usize;
    let max_pred = 12usize;

    let mut cand_ids_full = vec![0u32; max_pred * top_k];
    let mut cand_vals_full = vec![0.0f32; max_pred * top_k];
    for d in 0..max_pred {
        for c in 0..top_k {
            cand_ids_full[d * top_k + c] = ((d * 13 + c * 3 + 5) % vocab) as u32;
            // Two competitive top branches at shallow depths to trigger multi-way splits.
            let base = match c {
                0 => 4.2 - 0.15 * (d as f32),
                1 => 3.7 - 0.20 * (d as f32),
                2 => 2.8 - 0.25 * (d as f32),
                _ => 1.5 - 0.35 * (c as f32),
            };
            cand_vals_full[d * top_k + c] = base + rng.gen_range(-0.15..0.15);
        }
    }
    let h_proj_cpu: Vec<bf16> = (0..max_pred * rank_full)
        .map(|_| bf16::from_f32(rng.gen_range(-0.25..0.25)))
        .collect();
    let pred_cb_cpu: Vec<bf16> = (0..vocab * rank_full)
        .map(|_| bf16::from_f32(rng.gen_range(-0.25..0.25)))
        .collect();
    let succ_cb_cpu: Vec<bf16> = (0..vocab * rank_full)
        .map(|_| bf16::from_f32(rng.gen_range(-0.25..0.25)))
        .collect();

    let t_h_proj = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&h_proj_cpu),
        &[max_pred, rank_full],
        DType::BF16,
    )?;
    let t_pred_cb = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&pred_cb_cpu),
        &[vocab, rank_full],
        DType::BF16,
    )?;
    let t_succ_cb = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&succ_cb_cpu),
        &[vocab, rank_full],
        DType::BF16,
    )?;

    // (label, num_pred, budget, rank, output_mult, softcap, softcap_after, min_logp, inject_oob)
    let cases = [
        (
            "rank256_before_cap",
            12usize,
            16usize,
            rank_full,
            0.85f32,
            20.0f32,
            false,
            0.005f32.ln(),
            false,
        ),
        ("rank256_after_cap", 12, 12, rank_full, 1.1, 15.0, true, 0.005f32.ln(), false),
        ("pruned_partial", 12, 16, rank_full, 1.0, 20.0, false, 0.25f32.ln(), false),
        ("pruned_keeps_first_child", 12, 16, rank_full, 1.0, 20.0, false, 0.0, false),
        ("rank0_wide_and_oob", 4, 8, 0, 1.0, 0.0, false, 0.001f32.ln(), true),
    ];

    for (label, num_pred, budget, rank, mult, softcap, softcap_after, min_logp, oob) in
        cases
    {
        let mut cids = cand_ids_full[..num_pred * top_k].to_vec();
        let cvals = cand_vals_full[..num_pred * top_k].to_vec();
        if oob {
            // Mark two slots out-of-vocab; kernel must skip them cleanly.
            cids[0] = (vocab + 7) as u32;
            cids[top_k + 1] = (vocab + 3) as u32;
        }
        let anchor = 11u32;
        let t_cids = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&cids),
            &[num_pred, top_k],
            DType::U32,
        )?;
        let t_cvals = Tensor::from_f32(&ctx, &cvals, &[num_pred, top_k])?;
        let t_anchor = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&[anchor]),
            &[1],
            DType::U32,
        )?;
        let t_tok = Tensor::zeros(&ctx, &[16], DType::U32)?;
        let t_par = Tensor::zeros(&ctx, &[16], DType::U32)?;
        let t_dep = Tensor::zeros(&ctx, &[16], DType::U32)?;
        let t_msk = Tensor::zeros(&ctx, &[16], DType::U32)?;
        let t_meta = Tensor::zeros(&ctx, &[2], DType::U32)?;

        let cb_gpu =
            if rank > 0 { Some((&t_h_proj, &t_pred_cb, &t_succ_cb)) } else { None };
        let p = ctx.begin()?;
        crate::kernels::dflash2::tree_selector_bf16(
            &ctx,
            &p,
            &t_cids,
            &t_cvals,
            cb_gpu,
            &t_anchor,
            &t_tok,
            &t_par,
            &t_dep,
            &t_msk,
            &t_meta,
            num_pred,
            budget,
            vocab,
            rank,
            top_k,
            mult,
            softcap,
            softcap_after,
            min_logp,
        )?;
        p.commit_wait()?;

        let (exp_tok, exp_par, exp_dep, exp_msk, exp_max_d) = cpu_dflash2_tree_selector(
            &cids,
            &cvals,
            (rank > 0).then_some(&h_proj_cpu[..num_pred * rank]),
            (rank > 0).then_some(&pred_cb_cpu[..]),
            (rank > 0).then_some(&succ_cb_cpu[..]),
            anchor,
            num_pred,
            budget,
            vocab,
            rank,
            top_k,
            mult,
            softcap,
            softcap_after,
            min_logp,
        );
        let meta = t_meta.to_u32()?;
        let got_len = meta[0] as usize;
        let got_max_d = meta[1] as usize;
        assert_eq!(got_len, exp_tok.len(), "{label}: tree_len mismatch");
        assert_eq!(got_max_d, exp_max_d, "{label}: max_depth mismatch");
        assert_eq!(
            &t_tok.to_u32()?[..got_len],
            &exp_tok[..],
            "{label}: tokens mismatch"
        );
        assert_eq!(
            &t_par.to_u32()?[..got_len],
            &exp_par[..],
            "{label}: parents mismatch"
        );
        assert_eq!(
            &t_dep.to_u32()?[..got_len],
            &exp_dep[..],
            "{label}: depths mismatch"
        );
        assert_eq!(
            &t_msk.to_u32()?[..got_len],
            &exp_msk[..],
            "{label}: masks mismatch"
        );
        if label == "rank256_before_cap" {
            assert!(
                got_max_d + 1 < got_len,
                "expected genuine branching in {label}, got linear len={got_len} max_d={got_max_d}"
            );
        }
        if label == "pruned_keeps_first_child" {
            assert_eq!(got_len, 2, "step 0 must always retain at least one child");
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn glimmer_qkv_tree_matches_cpu() -> Result<()> {
    let ctx = MetalContext::new()?;
    let m = 16usize;
    let (pos0, slots) = (250usize, 257usize); // pos0 + 0..16 wraps around 257
    let parents: [u32; 16] = [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 5, 7, 7, 8, 10, 11];
    let mut depths = [0u32; 16];
    for i in 1..m {
        depths[i] = depths[parents[i] as usize] + 1;
    }

    let (q, k, v, a, b) = (
        data(m * Q, 11),
        data(m * KV, 22),
        data(m * KV, 33),
        data(128, 44),
        data(128, 55),
    );
    let upload = |vals: &[f32]| Tensor::from_f32(&ctx, vals, &[vals.len()]);
    let (tk, tv, ta, tb) = (upload(&k)?, upload(&v)?, upload(&a)?, upload(&b)?);
    let t_depths =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&depths), &[m], DType::U32)?;

    for rotate in [false, true] {
        let tq = upload(&q)?;
        let kc = Tensor::zeros(&ctx, &[slots, KV], DType::F16)?;
        let vc = Tensor::zeros(&ctx, &[slots, KV], DType::F16)?;
        let p = ctx.begin()?;
        p.dispatch_at(
            &ctx.pipeline("glimmer_qkv_tree", "", MslVersion::V3_1)?,
            &[
                tq.binding(),
                tk.binding(),
                tv.binding(),
                ta.binding(),
                tb.binding(),
                kc.binding(),
                vc.binding(),
                t_depths.binding(),
            ],
            &[&u32_bytes(pos0), &u32_bytes(slots), &u32_bytes(rotate as usize)],
            Grid::Threadgroups { groups: (9, m, 1), threadgroup: (128, 1, 1) },
        )?;
        p.commit_wait()?;

        let reference = |x: &[f32], w: &[f32], width: usize| {
            let mut y = Vec::with_capacity(x.len());
            for (head_idx, xs) in x.chunks_exact(128).enumerate() {
                let row = (head_idx * 128) / width;
                let rope_pos = pos0 + depths[row] as usize;
                let mut out = rmsnorm(xs, w, 128, 1e-5);
                if rotate {
                    for (i, pair) in out.chunks_exact_mut(2).enumerate() {
                        let theta =
                            rope_pos as f32 * 500000_f32.powf(-(i as f32) / 64.);
                        let (s, c) = theta.sin_cos();
                        (pair[0], pair[1]) =
                            (c * pair[0] - s * pair[1], s * pair[0] + c * pair[1]);
                    }
                }
                y.extend(out);
            }
            y
        };
        assert_close(&tq.to_f32()?, &reference(&q, &a, Q), 2e-4, 2e-4);
        let keys = reference(&k, &b, KV);
        let written: std::collections::HashSet<usize> =
            (0..m).map(|r| (pos0 + r) % slots).collect();
        for row in 0..m {
            let start = ((pos0 + row) % slots) * KV;
            assert_close(
                &kc.view(start, &[KV])?.to_f32()?,
                &keys[row * KV..][..KV],
                1e-3,
                1e-3,
            );
            for (actual, &input) in
                vc.view(start, &[KV])?.to_f32()?.into_iter().zip(&v[row * KV..])
            {
                let nearest = f16::from_f32(input);
                let bits = f16::from_f32(actual).to_bits();
                assert!(
                    bits == nearest.to_bits()
                        || (nearest.to_f32().abs() > input.abs()
                            && bits + 1 == nearest.to_bits()),
                    "wrong FP16 cache value {actual} for {input}"
                );
            }
        }
        // Spot-check that unwritten slots stay zeroed.
        for slot in [0usize, 100, (pos0 + m) % slots, pos0 - 1] {
            if !written.contains(&slot) {
                assert!(
                    kc.view(slot * KV, &[KV])?.to_f32()?.iter().all(|&x| x == 0.0),
                    "untouched k slot {slot} modified"
                );
                assert!(
                    vc.view(slot * KV, &[KV])?.to_f32()?.iter().all(|&x| x == 0.0),
                    "untouched v slot {slot} modified"
                );
            }
        }
    }

    // Bit-identity with `glimmer_qkv` when depths are linear [0..m].
    let lin_depths: [u32; 16] = std::array::from_fn(|i| i as u32);
    let t_lin_depths =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&lin_depths), &[m], DType::U32)?;
    for rotate in [false, true] {
        let tq_tree = upload(&q)?;
        let tq_lin = upload(&q)?;
        let kc_tree = Tensor::zeros(&ctx, &[slots, KV], DType::F16)?;
        let vc_tree = Tensor::zeros(&ctx, &[slots, KV], DType::F16)?;
        let kc_lin = Tensor::zeros(&ctx, &[slots, KV], DType::F16)?;
        let vc_lin = Tensor::zeros(&ctx, &[slots, KV], DType::F16)?;
        let p = ctx.begin()?;
        p.dispatch_at(
            &ctx.pipeline("glimmer_qkv_tree", "", MslVersion::V3_1)?,
            &[
                tq_tree.binding(),
                tk.binding(),
                tv.binding(),
                ta.binding(),
                tb.binding(),
                kc_tree.binding(),
                vc_tree.binding(),
                t_lin_depths.binding(),
            ],
            &[&u32_bytes(pos0), &u32_bytes(slots), &u32_bytes(rotate as usize)],
            Grid::Threadgroups { groups: (9, m, 1), threadgroup: (128, 1, 1) },
        )?;
        p.dispatch_at(
            &ctx.pipeline("glimmer_qkv", "", MslVersion::V3_1)?,
            &[
                tq_lin.binding(),
                tk.binding(),
                tv.binding(),
                ta.binding(),
                tb.binding(),
                kc_lin.binding(),
                vc_lin.binding(),
            ],
            &[&u32_bytes(pos0), &u32_bytes(slots), &u32_bytes(rotate as usize)],
            Grid::Threadgroups { groups: (9, m, 1), threadgroup: (128, 1, 1) },
        )?;
        p.commit_wait()?;
        let qt: Vec<u32> = tq_tree.to_f32()?.into_iter().map(f32::to_bits).collect();
        let ql: Vec<u32> = tq_lin.to_f32()?.into_iter().map(f32::to_bits).collect();
        assert_eq!(qt, ql, "qkv_tree vs qkv q bits differ (rotate={rotate})");
        assert_eq!(
            kc_tree.contents(),
            kc_lin.contents(),
            "qkv_tree vs qkv k_cache bits differ (rotate={rotate})"
        );
        assert_eq!(
            vc_tree.contents(),
            vc_lin.contents(),
            "qkv_tree vs qkv v_cache bits differ (rotate={rotate})"
        );
    }
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn glimmer_kv_compact_tree_matches_cpu() -> Result<()> {
    let ctx = MetalContext::new()?;
    let pipe = ctx.pipeline("glimmer_kv_compact_tree", "", MslVersion::V3_1)?;

    // Global (non-wrapping), small local ring wraparound, full WINDOW ring wraparound,
    // overlapping shifts (src_j == dst_{j+1}), identity prefix, and keep_len == 1 no-op.
    let cases: &[(&str, usize, usize, &[u32])] = &[
        ("global_overlap", 64, 20, &[0, 2, 3, 4, 7, 11, 15]),
        ("small_ring_wrap", 32, 26, &[0, 2, 3, 5, 8, 12, 15]),
        (
            "window_ring_wrap",
            WINDOW + VERIFY,
            WINDOW + VERIFY - 5,
            &[0, 1, 4, 5, 9, 14],
        ),
        ("keep_one_noop", 32, 30, &[0]),
    ];

    for &(label, slots, pos0, path) in cases {
        let mut k_cpu: Vec<u16> = (0..slots * KV)
            .map(|i| ((i.wrapping_mul(31) ^ (i >> 4) ^ 0x1234) & 0xffff) as u16)
            .collect();
        let mut v_cpu: Vec<u16> = (0..slots * KV)
            .map(|i| ((i.wrapping_mul(53) ^ (i >> 3) ^ 0x5678) & 0xffff) as u16)
            .collect();

        let kc = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&k_cpu),
            &[slots, KV],
            DType::F16,
        )?;
        let vc = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&v_cpu),
            &[slots, KV],
            DType::F16,
        )?;
        let t_path = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(path),
            &[path.len()],
            DType::U32,
        )?;

        let p = ctx.begin()?;
        p.dispatch_at(
            &pipe,
            &[kc.binding(), vc.binding(), t_path.binding()],
            &[&u32_bytes(pos0), &u32_bytes(slots), &u32_bytes(path.len())],
            Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (128, 1, 1) },
        )?;
        p.commit_wait()?;

        // Plain-Rust CPU reference matching in-place ascending compaction.
        for (j, &src_node) in path.iter().enumerate().skip(1) {
            if src_node as usize != j {
                let src_slot = (pos0 + src_node as usize) % slots;
                let dst_slot = (pos0 + j) % slots;
                for d in 0..KV {
                    k_cpu[dst_slot * KV + d] = k_cpu[src_slot * KV + d];
                    v_cpu[dst_slot * KV + d] = v_cpu[src_slot * KV + d];
                }
            }
        }

        let k_got: &[u16] = bytemuck::cast_slice(kc.contents());
        let v_got: &[u16] = bytemuck::cast_slice(vc.contents());
        assert_eq!(k_got, &k_cpu[..], "{label}: k_cache compaction mismatch");
        assert_eq!(v_got, &v_cpu[..], "{label}: v_cache compaction mismatch");
    }
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn glimmer_aux_compact_tree_matches_cpu() -> Result<()> {
    let ctx = MetalContext::new()?;
    let pipe = ctx.pipeline("glimmer_aux_compact_tree", "", MslVersion::V3_1)?;

    // Realistic Glimmer DFlash-2 width (5 tapped layers * H BF16s = 16,640 u32s/row),
    // plus non-multiple-of-256 tail widths and keep_len == 1 no-op.
    let cases: &[(&str, usize, &[u32])] = &[
        ("dflash2_full_width_overlap", (5 * H) / 2, &[0, 2, 3, 4, 7, 11, 15]),
        ("non_mult_256_width", 300, &[0, 1, 4, 15]),
        ("small_tail_width", 13, &[0, 5, 6, 10]),
        ("keep_one_noop", 300, &[0]),
    ];

    for &(label, row_u32s, path) in cases {
        let rows = 16usize;
        let mut aux_cpu = Vec::with_capacity(rows * row_u32s);
        for r in 0..rows {
            for c in 0..row_u32s {
                aux_cpu.push(((r as u32) << 20) ^ (c as u32) ^ 0xA5A5_1357);
            }
        }
        let aux = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&aux_cpu),
            &[rows * row_u32s],
            DType::U32,
        )?;
        let t_path = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(path),
            &[path.len()],
            DType::U32,
        )?;

        let p = ctx.begin()?;
        p.dispatch_at(
            &pipe,
            &[aux.binding(), t_path.binding()],
            &[&u32_bytes(row_u32s), &u32_bytes(path.len())],
            Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (256, 1, 1) },
        )?;
        p.commit_wait()?;

        for (j, &src_node) in path.iter().enumerate().skip(1) {
            if src_node as usize != j {
                let src_off = (src_node as usize) * row_u32s;
                let dst_off = j * row_u32s;
                for c in 0..row_u32s {
                    aux_cpu[dst_off + c] = aux_cpu[src_off + c];
                }
            }
        }

        let got = aux.to_u32()?;
        assert_eq!(got, aux_cpu, "{label}: aux compaction mismatch");
    }
    Ok(())
}

#[test]
fn glimmer_prefill_attn_mu_matches_cpu() -> Result<()> {
    use rand::{Rng, SeedableRng, rngs::StdRng};

    let ctx = MetalContext::new()?;
    if !ctx.matrix_units() || ctx.max_workgroup_invocations() < 256 {
        return Ok(());
    }
    let mut rng = StdRng::seed_from_u64(0x611a_0051);
    for &(pos, rows) in &[(0usize, 17usize), (0, 32), (17, 37), (64, 128), (513, 67)] {
        let slots = pos + rows;
        let q_data: Vec<f32> =
            (0..rows * Q).map(|_| rng.gen_range(-1.5..1.5)).collect();
        let g_data: Vec<f32> =
            (0..rows * Q).map(|_| rng.gen_range(-2.0..2.0)).collect();
        let k_f16: Vec<f16> =
            (0..slots * KV).map(|_| f16::from_f32(rng.gen_range(-1.5..1.5))).collect();
        let v_f16: Vec<f16> =
            (0..slots * KV).map(|_| f16::from_f32(rng.gen_range(-1.5..1.5))).collect();

        let q = Tensor::from_f32(&ctx, &q_data, &[rows * Q])?;
        let gate = Tensor::from_f32(&ctx, &g_data, &[rows * Q])?;
        let k = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&k_f16),
            &[slots, KV],
            DType::F16,
        )?;
        let v = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&v_f16),
            &[slots, KV],
            DType::F16,
        )?;
        let out = Tensor::zeros(&ctx, &[rows * Q], DType::F32)?;
        let partial = Tensor::zeros(&ctx, &[rows * 2 * 256 * 4], DType::F32)?;
        let q_pack = Tensor::zeros(
            &ctx,
            &[rows * inkling2::GLIMMER_Q_PACK_U32_PER_ROW],
            DType::U32,
        )?;

        let p = ctx.begin()?;
        inkling2::glimmer_attention(
            &ctx, &p, &q, &k, &v, &gate, &out, &partial, &q_pack, rows, pos, 0, true,
        )?;
        p.commit_wait()?;
        let got = out.to_f32()?;

        // Check first, middle, and last rows against CPU F64 reference.
        let check_rows = [0usize, rows / 2, rows - 1];
        let scale = 1.0f64 / 128.0f64.sqrt();
        for &r in &check_rows {
            let n_keys = pos + r + 1;
            for h in 0..32 {
                let kv = h / 16;
                let q_off = (r * 32 + h) * 128;
                let mut scores = vec![0.0f64; n_keys];
                let mut mx = f64::NEG_INFINITY;
                for ki in 0..n_keys {
                    let k_off = ki * KV + kv * 128;
                    let mut dot = 0.0f64;
                    for d in 0..128 {
                        dot += f64::from(q_data[q_off + d])
                            * f64::from(k_f16[k_off + d].to_f32());
                    }
                    let s = dot * scale;
                    scores[ki] = s;
                    mx = mx.max(s);
                }
                let mut sum = 0.0f64;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                for d in 0..128 {
                    let mut acc = 0.0f64;
                    for ki in 0..n_keys {
                        let v_off = ki * KV + kv * 128;
                        acc += scores[ki] * f64::from(v_f16[v_off + d].to_f32());
                    }
                    let gv = f64::from(g_data[q_off + d]);
                    let sig = 1.0 / (1.0 + (-gv).exp());
                    let expected = (acc / sum) * sig;
                    let actual = f64::from(got[q_off + d]);
                    let err = (actual - expected).abs();
                    assert!(
                        err < 2e-3,
                        "prefill attn mismatch pos={pos} rows={rows} r={r} h={h} d={d}: \
                         got={actual} expected={expected} err={err}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "16k-1M Glimmer global prefill attention benchmark (rows=512)"]
fn glimmer_long_context_prefill_attn_bench() -> Result<()> {
    let ctx = MetalContext::new()?;
    const GLOBAL_LAYERS: usize = 13;
    const ROWS: usize = 512;
    const CONTEXTS: &[usize] = &[16_384, 102_400, 262_144, 524_288, 1_048_576];
    let max_slots = *CONTEXTS.last().unwrap() + ROWS;

    let seed_toks = 1024usize;
    let mut k_chunk = vec![f16::ZERO; seed_toks * KV];
    let mut v_chunk = vec![f16::ZERO; seed_toks * KV];
    for i in 0..seed_toks * KV {
        k_chunk[i] = f16::from_f32((((i * 37) % 97) as f32 - 48.0) * 0.02);
        v_chunk[i] = f16::from_f32((((i * 53) % 89) as f32 - 44.0) * 0.02);
    }
    let k_bytes: &[u8] = bytemuck::cast_slice(&k_chunk);
    let v_bytes: &[u8] = bytemuck::cast_slice(&v_chunk);

    let mut ks = Vec::with_capacity(GLOBAL_LAYERS);
    let mut vs = Vec::with_capacity(GLOBAL_LAYERS);
    for _ in 0..GLOBAL_LAYERS {
        let k = Tensor::zeros(&ctx, &[max_slots, KV], DType::F16)?;
        let v = Tensor::zeros(&ctx, &[max_slots, KV], DType::F16)?;
        for off in (0..max_slots).step_by(seed_toks) {
            let n = (max_slots - off).min(seed_toks);
            let bytes = n * KV * 2;
            k.view(off * KV, &[n * KV])?.write_bytes(&k_bytes[..bytes])?;
            v.view(off * KV, &[n * KV])?.write_bytes(&v_bytes[..bytes])?;
        }
        ks.push(k);
        vs.push(v);
    }

    let q_data: Vec<f32> =
        (0..ROWS * Q).map(|i| (((i * 19) % 61) as f32 - 30.0) * 0.03).collect();
    let g_data: Vec<f32> =
        (0..ROWS * Q).map(|i| (((i * 23) % 41) as f32 - 20.0) * 0.05).collect();
    let q = Tensor::from_f32(&ctx, &q_data, &[ROWS * Q])?;
    let gate = Tensor::from_f32(&ctx, &g_data, &[ROWS * Q])?;
    let out = Tensor::zeros(&ctx, &[ROWS * Q], DType::F32)?;
    let partial = Tensor::zeros(&ctx, &[ROWS * 2 * 256 * 4], DType::F32)?;
    let q_pack = Tensor::zeros(
        &ctx,
        &[ROWS * inkling2::GLIMMER_Q_PACK_U32_PER_ROW],
        DType::U32,
    )?;

    let mode =
        std::env::var("LILY_GLIMMER_PREFILL_R").unwrap_or_else(|_| "4".to_string());
    eprintln!(
        "=== Glimmer 13-layer global PREFILL attention benchmark (R={mode}, rows={ROWS}) ==="
    );
    for &pos in CONTEXTS {
        let run_once = || -> Result<()> {
            for l in 0..GLOBAL_LAYERS {
                let p = ctx.begin()?;
                inkling2::glimmer_attention(
                    &ctx, &p, &q, &ks[l], &vs[l], &gate, &out, &partial, &q_pack, ROWS,
                    pos, 0, true,
                )?;
                p.commit_wait()?;
            }
            Ok(())
        };
        run_once()?;
        let iters = if pos >= 262_144 { 2 } else { 3 };
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            run_once()?;
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let flops = (GLOBAL_LAYERS as f64)
            * 32.0
            * (ROWS as f64)
            * ((pos + ROWS / 2) as f64)
            * 128.0
            * 4.0;
        let tflops = flops / (ms * 1e9);
        eprintln!(
            "R={mode:<2} ctx={pos:>7} rows={ROWS} : {ms:8.2} ms (13 layers) | {tflops:5.1} TFLOP/s"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires LILY_GLIMMER_GGUF and LILY_DFLASH2"]
fn glimmer_dflash2_batched_assistant_matches_serial() -> Result<()> {
    use super::cache::State;
    use crate::engine::{
        CountsSlot, DraftRequest, Draw, LanguageModel, LoadOptions, Prefill,
        Scheduling, ScratchApi, Speculation, VisionMode,
    };
    use crate::kernels::sample::SamplingParams;

    let path = std::env::var("LILY_GLIMMER_GGUF")?;
    let options = LoadOptions {
        mtp_drafts: 5,
        dflash2: Some(std::env::var("LILY_DFLASH2")?.into()),
        vision: VisionMode::Off,
        ..Default::default()
    };
    let ctx = MetalContext::new()?;
    let model = Glimmer::load(&ctx, path.as_ref(), &options)?;
    let mut sc = model.new_scratch_with_capacity(&ctx, 128)?;
    model.resize_session_slots(&ctx, &mut sc, 4)?;
    let prompts: [&[u32]; 4] = [
        &[200000, 100, 200, 300, 400, 500, 600, 700, 800, 900],
        &[200000, 111, 222, 333, 444, 555, 666, 777, 888, 999, 1010, 1111, 1212],
        &[200000, 42, 43, 44, 45, 46, 47, 48],
        &[200000, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000, 2100],
    ];
    let mut states = Vec::new();
    let mut anchors = Vec::new();
    let greedy = SamplingParams::greedy();
    for p in prompts {
        let mut s = model.new_state(&ctx, 128)?;
        model.prefill(
            &ctx,
            &mut s,
            &mut sc,
            p,
            Some(Draw { params: &greedy, step: 0 }),
        )?;
        let tok = sc.next_token().to_u32()?[0];
        states.push(s);
        anchors.push(tok);
    }

    for &(n_sess, drafts_each) in &[(2usize, 5usize), (3, 4), (4, 3)] {
        // Serial reference
        let mut serial_out = Vec::with_capacity(n_sess);
        for i in 0..n_sess {
            model.reset_draft_rng(&mut states[i]);
        }
        let t_ser0 = std::time::Instant::now();
        let iters = 5;
        for iter in 0..iters {
            for i in 0..n_sess {
                model.reset_draft_rng(&mut states[i]);
                let slot = CountsSlot::Batch(i);
                model.move_sampler_counts(&ctx, &mut sc, slot, CountsSlot::Engine)?;
                let ids = model.draft_initial(
                    &ctx,
                    &mut states[i],
                    &mut sc,
                    anchors[i],
                    drafts_each,
                    &SamplingParams::greedy(),
                    1,
                )?;
                model.move_sampler_counts(&ctx, &mut sc, CountsSlot::Engine, slot)?;
                if iter == 0 {
                    serial_out.push(ids);
                }
            }
        }
        let ser_ms = t_ser0.elapsed().as_secs_f64() * 1e3 / iters as f64;

        // Batched assistant
        let mut batch_out = Vec::new();
        let t_bat0 = std::time::Instant::now();
        for iter in 0..iters {
            for i in 0..n_sess {
                model.reset_draft_rng(&mut states[i]);
            }
            let mut reqs: Vec<DraftRequest<'_, State>> = states[..n_sess]
                .iter_mut()
                .enumerate()
                .map(|(i, s)| DraftRequest {
                    state: s,
                    slot: i,
                    first: anchors[i],
                    drafts: drafts_each,
                    params: SamplingParams::greedy(),
                    step0: 1,
                })
                .collect();
            let got = model
                .draft_initial_batch(&ctx, &mut sc, &mut reqs)?
                .expect("expected Glimmer batched assistant");
            if iter == 0 {
                batch_out = got;
            }
        }
        let bat_ms = t_bat0.elapsed().as_secs_f64() * 1e3 / iters as f64;

        eprintln!(
            "DFlash2 N={n_sess} (drafts={drafts_each}, total_pred={}): \
             serial={ser_ms:.2} ms | batched={bat_ms:.2} ms ({:.2}x)",
            n_sess * drafts_each,
            ser_ms / bat_ms
        );
        assert_eq!(batch_out, serial_out, "N={n_sess} batched proposals != serial");
    }
    Ok(())
}

#[test]
fn projection_i8_q8_0_matches_bf16_gemm() -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        use crate::kernels::glm53::{GemvMode, QWeight};
        use crate::kernels::projection::ProjectionRows;
        let ctx = MetalContext::new()?;
        if !ctx.matrix16_int8() {
            return Ok(());
        }
        // Non-multiple-of-64 M and N, plus 4 sibling sets to cover chunks(3) (3 + 1).
        let m = 37usize;
        let k = 256usize;
        let ns = [70usize, 128, 64, 96];
        let x_cpu = data(m * k, 7);
        let x_t = Tensor::from_f32(&ctx, &x_cpu, &[m * k])?;
        let mut weights = Vec::new();
        for (idx, &n) in ns.iter().enumerate() {
            let w_f32 = data(n * k, 19 + idx * 31);
            let mut q8_bytes = Vec::with_capacity(n * (k / 32) * 34);
            for blk in w_f32.chunks_exact(32) {
                let amax = blk.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
                let d = amax / 127.0;
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                q8_bytes.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
                for &v in blk {
                    let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                    q8_bytes.push(q as u8);
                }
            }
            weights.push(QWeight::from_bytes(&ctx, &q8_bytes, GgmlType::Q8_0, k, n)?);
        }
        let ys_i8: Vec<Tensor> = ns
            .iter()
            .map(|&n| Tensor::zeros(&ctx, &[m * n], DType::F32))
            .collect::<Result<_>>()?;
        let ys_bf16: Vec<Tensor> = ns
            .iter()
            .map(|&n| Tensor::zeros(&ctx, &[m * n], DType::F32))
            .collect::<Result<_>>()?;
        let scratch = Tensor::uninit(&ctx, &[m * k], DType::BF16)?;

        let sets_i8: Vec<(&QWeight, &Tensor)> = weights.iter().zip(&ys_i8).collect();
        let sets_bf16: Vec<(&QWeight, &Tensor)> =
            weights.iter().zip(&ys_bf16).collect();
        let policy = ProjectionRows { len: m, gemv_limit: 16 };
        assert!(policy.can_use_i8_q8_0(&ctx, &sets_i8, &x_t, &scratch));

        let p = ctx.begin()?;
        policy.project_with_scratch(
            &ctx,
            &p,
            &scratch,
            &x_t,
            &sets_i8,
            GemvMode::Standard,
        )?;
        p.commit_wait()?;

        let p = ctx.begin()?;
        let bf16 = policy.prepare(&ctx, &p, &x_t, k, &scratch)?;
        policy.project(&ctx, &p, &sets_bf16, &x_t, bf16, GemvMode::Standard)?;
        p.commit_wait()?;

        for (idx, (a_t, b_t)) in ys_i8.iter().zip(&ys_bf16).enumerate() {
            let a = a_t.to_f32()?;
            let b = b_t.to_f32()?;
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            let mut max_abs = 0.0f32;
            for (&x, &y) in a.iter().zip(&b) {
                assert!(x.is_finite(), "set {idx}: non-finite output");
                max_abs = max_abs.max((x - y).abs());
                dot += x as f64 * y as f64;
                na += x as f64 * x as f64;
                nb += y as f64 * y as f64;
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            assert!(
                cos > 0.9999 && max_abs < 0.25,
                "set {idx}: cos={cos:.6}, max_abs={max_abs:.4}"
            );
        }
    }
    Ok(())
}

#[test]
fn projection_i8_q8_0_repacked_matches_row_major() -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        use crate::kernels::glm53::{
            GemvMode, QWeight, repack_q8_0_nax_tile_bytes, repack_q8_0_nax_tile_into,
        };
        use crate::kernels::projection::ProjectionRows;
        let ctx = MetalContext::new()?;
        if !ctx.matrix16_int8() {
            return Ok(());
        }

        for &(m, k, ns) in &[
            (37usize, 256usize, [70usize, 128, 64, 96]),
            (131usize, 320usize, [17usize, 131, 256, 300]),
        ] {
            let mut x_cpu = data(m * k, 11 + m);
            // Include a subnormal/tiny row to exercise the 1e-35 prescale path.
            for j in 0..k {
                x_cpu[j] *= 1e-37;
            }
            let x_t = Tensor::from_f32(&ctx, &x_cpu, &[m * k])?;
            let mut raw_weights = Vec::new();
            let mut rep_weights = Vec::new();
            for (idx, &n) in ns.iter().enumerate() {
                let w_f32 = data(n * k, 23 + idx * 37 + m);
                let mut q8_bytes = Vec::with_capacity(n * (k / 32) * 34);
                for blk in w_f32.chunks_exact(32) {
                    let amax = blk.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
                    let d = amax / 127.0;
                    let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                    q8_bytes.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
                    for &v in blk {
                        let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                        q8_bytes.push(q as u8);
                    }
                }
                let raw = QWeight::from_bytes(&ctx, &q8_bytes, GgmlType::Q8_0, k, n)?;
                let rep_bytes = repack_q8_0_nax_tile_bytes(k, n)?;
                let dst = Tensor::uninit(&ctx, &[rep_bytes], DType::I8)?;
                let p = ctx.begin()?;
                let rep = repack_q8_0_nax_tile_into(&ctx, &p, &raw, dst)?;
                p.commit_wait()?;
                raw_weights.push(raw);
                rep_weights.push(rep);
            }

            let ys_raw: Vec<Tensor> = ns
                .iter()
                .map(|&n| Tensor::zeros(&ctx, &[m * n], DType::F32))
                .collect::<Result<_>>()?;
            let ys_rep: Vec<Tensor> = ns
                .iter()
                .map(|&n| Tensor::zeros(&ctx, &[m * n], DType::F32))
                .collect::<Result<_>>()?;
            let scratch = Tensor::uninit(&ctx, &[m * k], DType::BF16)?;

            let sets_raw: Vec<(&QWeight, &Tensor)> =
                raw_weights.iter().zip(&ys_raw).collect();
            let sets_rep: Vec<(&QWeight, &Tensor)> =
                rep_weights.iter().zip(&ys_rep).collect();
            let policy = ProjectionRows { len: m, gemv_limit: 16 };
            assert!(policy.can_use_i8_q8_0(&ctx, &sets_raw, &x_t, &scratch));
            assert!(policy.can_use_i8_q8_0(&ctx, &sets_rep, &x_t, &scratch));
            // Mixed RowMajor + Q8_0NaxTile16x32 must not take the homogeneous i8 path.
            let mixed = [(&raw_weights[0], &ys_raw[0]), (&rep_weights[1], &ys_rep[1])];
            assert!(!policy.can_use_i8_q8_0(&ctx, &mixed, &x_t, &scratch));

            let p = ctx.begin()?;
            policy.project_with_scratch(
                &ctx,
                &p,
                &scratch,
                &x_t,
                &sets_raw,
                GemvMode::Standard,
            )?;
            p.commit_wait()?;

            let p = ctx.begin()?;
            policy.project_with_scratch(
                &ctx,
                &p,
                &scratch,
                &x_t,
                &sets_rep,
                GemvMode::Standard,
            )?;
            p.commit_wait()?;

            for (idx, (a_t, b_t)) in ys_raw.iter().zip(&ys_rep).enumerate() {
                let a = a_t.to_f32()?;
                let b = b_t.to_f32()?;
                for (elem, (&av, &bv)) in a.iter().zip(&b).enumerate() {
                    assert!(bv.is_finite(), "m={m} set={idx} elem={elem}: non-finite");
                    assert_eq!(
                        av.to_bits(),
                        bv.to_bits(),
                        "m={m} set={idx} elem={elem}: raw={av:?} ({:#010x}) != repacked={bv:?} ({:#010x})",
                        av.to_bits(),
                        bv.to_bits()
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn projection_i8_q4_k_repacked_matches_cpu_nan_and_underflow() -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        use crate::kernels::embeddinggemma2::i8_q4k_repacked_scratch_bytes;
        use crate::kernels::glm53::{
            GemvMode, QWeight, repack_q4_k_nax_tile, repack_q4_k_nax_tile_bytes,
        };
        use crate::kernels::projection::ProjectionRows;
        let ctx = MetalContext::new()?;
        if !ctx.matrix16_int8() {
            return Ok(());
        }
        // Deterministic pseudo-random raw Q4_K blocks with sane f16 scales.
        let mut rng_state: u64 = 0x5250_0403;
        let mut next_u8 = move || {
            rng_state = rng_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng_state >> 56) as u8
        };
        let make_raw = |rows: usize,
                        k: usize,
                        next_u8: &mut dyn FnMut() -> u8|
         -> Vec<u8> {
            let mut raw = vec![0u8; rows * (k / 256) * 144];
            for blk in raw.chunks_exact_mut(144) {
                for b in blk.iter_mut() {
                    *b = next_u8();
                }
                blk[0..2].copy_from_slice(&half::f16::from_f32(0.004).to_le_bytes());
                blk[2..4].copy_from_slice(&half::f16::from_f32(0.003).to_le_bytes());
            }
            raw
        };
        for (m, k, ns) in [
            (17usize, 512usize, vec![64usize, 96]),
            (37, 256, vec![17, 64, 144]),
            (65, 512, vec![64, 130]),
            (129, 768, vec![96, 144]),
            (65, 1024, vec![64]),
        ] {
            let mut x_cpu = data(m * k, 7 + m);
            // Round to BF16 first so the Splash CPU reference matches the
            // F32 quantizer's codes bit for bit.
            for v in &mut x_cpu {
                *v = half::bf16::from_f32(*v).to_f32();
            }
            let mut rep_ws = Vec::new();
            let mut w_cpu = Vec::new();
            for &n in &ns {
                let raw = make_raw(n, k, &mut next_u8);
                let mut w = vec![0f32; n * k];
                crate::gguf::dequantize(GgmlType::Q4K, &raw, &mut w)?;
                w_cpu.push(w);
                let src = QWeight::from_bytes(&ctx, &raw, GgmlType::Q4K, k, n)?;
                let p = ctx.begin()?;
                let rep = repack_q4_k_nax_tile(&ctx, &p, &src)?;
                p.commit_wait()?;
                rep_ws.push(rep);
            }
            let need = i8_q4k_repacked_scratch_bytes(m, k).unwrap();
            let scratch = Tensor::uninit(&ctx, &[need], DType::I8)?;
            let ys: Vec<Tensor> = ns
                .iter()
                .map(|&n| Tensor::zeros(&ctx, &[m * n], DType::F32))
                .collect::<Result<_>>()?;
            let sets: Vec<(&QWeight, &Tensor)> = rep_ws.iter().zip(&ys).collect();
            let policy = ProjectionRows { len: m, gemv_limit: 16 };
            assert!(
                policy.can_use_i8_q4_k_repacked(
                    &ctx,
                    &sets,
                    &Tensor::from_f32(&ctx, &x_cpu, &[m * k])?,
                    &scratch
                ),
                "can_use_i8_q4_k_repacked rejected m={m} k={k}"
            );
            let tx = Tensor::from_f32(&ctx, &x_cpu, &[m * k])?;
            let p = ctx.begin()?;
            policy.project_with_scratch(
                &ctx,
                &p,
                &scratch,
                &tx,
                &sets,
                GemvMode::Standard,
            )?;
            p.commit_wait()?;
            let x_ref = crate::cpu_ref::quant_dequant_i8_g32_splash(&x_cpu, k);
            for (idx, &n) in ns.iter().enumerate() {
                let got = ys[idx].to_f32()?;
                let mut sum_sq = 0.0f64;
                let mut want_sq = 0.0f64;
                for r in 0..m {
                    for c in 0..n {
                        let want: f32 = x_ref[r * k..(r + 1) * k]
                            .iter()
                            .zip(&w_cpu[idx][c * k..(c + 1) * k])
                            .map(|(a, b)| a * b)
                            .sum();
                        sum_sq += f64::from(got[r * n + c] - want).powi(2);
                        want_sq += f64::from(want).powi(2);
                    }
                }
                let rms = (sum_sq / (m * n) as f64).sqrt();
                let want_rms = (want_sq / (m * n) as f64).sqrt();
                assert!(
                    rms <= 1.5e-2 * want_rms.max(1e-6),
                    "q4k repacked prefill m={m} k={k} set={idx}: rms {rms} of {want_rms}"
                );
            }
        }
        // NaN propagation and 2^-100 zeroing (single shape, dedicated rows).
        {
            let (m, k, n) = (17usize, 512usize, 64usize);
            let mut x_cpu = data(m * k, 3);
            for v in &mut x_cpu {
                *v = half::bf16::from_f32(*v).to_f32();
            }
            x_cpu[0] = f32::NAN;
            for v in &mut x_cpu[(m - 1) * k..m * k] {
                *v = crate::cpu_ref::INT8_ACT_MIN_AMAX;
            }
            let raw = make_raw(n, k, &mut next_u8);
            let src = QWeight::from_bytes(&ctx, &raw, GgmlType::Q4K, k, n)?;
            let rep = {
                let p = ctx.begin()?;
                let r = repack_q4_k_nax_tile(&ctx, &p, &src)?;
                p.commit_wait()?;
                r
            };
            let need = i8_q4k_repacked_scratch_bytes(m, k).unwrap();
            let scratch = Tensor::uninit(&ctx, &[need], DType::I8)?;
            let y = Tensor::zeros(&ctx, &[m * n], DType::F32)?;
            let policy = ProjectionRows { len: m, gemv_limit: 16 };
            let tx = Tensor::from_f32(&ctx, &x_cpu, &[m * k])?;
            let p = ctx.begin()?;
            policy.project_with_scratch(
                &ctx,
                &p,
                &scratch,
                &tx,
                &[(&rep, &y)],
                GemvMode::Standard,
            )?;
            p.commit_wait()?;
            let got = y.to_f32()?;
            assert!(
                got[..n].iter().all(|v| v.is_nan()),
                "q4k repacked prefill: NaN row 0 did not propagate"
            );
            assert!(
                got[(m - 1) * n..m * n].iter().all(|&v| v == 0.0),
                "q4k repacked prefill: 2^-100 row did not zero"
            );
        }
        // 1D flat oversized capacity buffer: dead tail rows hold 999.0 and
        // must not affect the first `m` rows.
        {
            let (m, k, n) = (37usize, 512usize, 96usize);
            let cap = m + 3;
            let mut x_cpu = data(cap * k, 11);
            for v in &mut x_cpu[..m * k] {
                *v = half::bf16::from_f32(*v).to_f32();
            }
            for v in &mut x_cpu[m * k..] {
                *v = 999.0;
            }
            let raw = make_raw(n, k, &mut next_u8);
            let mut w = vec![0f32; n * k];
            crate::gguf::dequantize(GgmlType::Q4K, &raw, &mut w)?;
            let src = QWeight::from_bytes(&ctx, &raw, GgmlType::Q4K, k, n)?;
            let rep = {
                let p = ctx.begin()?;
                let r = repack_q4_k_nax_tile(&ctx, &p, &src)?;
                p.commit_wait()?;
                r
            };
            let need = i8_q4k_repacked_scratch_bytes(m, k).unwrap();
            let scratch = Tensor::uninit(&ctx, &[need], DType::I8)?;
            let y = Tensor::zeros(&ctx, &[m * n], DType::F32)?;
            let policy = ProjectionRows { len: m, gemv_limit: 16 };
            let tx = Tensor::from_f32(&ctx, &x_cpu, &[cap * k])?;
            let p = ctx.begin()?;
            policy.project_with_scratch(
                &ctx,
                &p,
                &scratch,
                &tx,
                &[(&rep, &y)],
                GemvMode::Standard,
            )?;
            p.commit_wait()?;
            let x_ref = crate::cpu_ref::quant_dequant_i8_g32_splash(&x_cpu[..m * k], k);
            let got = y.to_f32()?;
            let mut sum_sq = 0.0f64;
            let mut want_sq = 0.0f64;
            for r in 0..m {
                for c in 0..n {
                    let want: f32 = x_ref[r * k..(r + 1) * k]
                        .iter()
                        .zip(&w[c * k..(c + 1) * k])
                        .map(|(a, b)| a * b)
                        .sum();
                    sum_sq += f64::from(got[r * n + c] - want).powi(2);
                    want_sq += f64::from(want).powi(2);
                }
            }
            let rms = (sum_sq / (m * n) as f64).sqrt();
            let want_rms = (want_sq / (m * n) as f64).sqrt();
            assert!(
                rms <= 1.5e-2 * want_rms.max(1e-6),
                "oversized-buffer q4k repacked prefill rms {rms} of {want_rms}"
            );
            assert_eq!(repack_q4_k_nax_tile_bytes(k, n)?, rep.t.byte_len());
        }
    }
    Ok(())
}

#[test]
fn glimmer_q4k_repack_gates_per_projection_group_and_counts_extra_bytes() -> Result<()>
{
    use std::collections::HashMap;

    let mut tensors: HashMap<String, (GgmlType, usize, usize, u64)> = HashMap::new();
    let insert_tensor =
        |tensors: &mut HashMap<String, (GgmlType, usize, usize, u64)>,
         name: &str,
         ty: GgmlType,
         rows: usize,
         cols: usize| {
            let raw_bytes = (rows * ty.row_bytes(cols).unwrap()) as u64;
            tensors.insert(name.to_string(), (ty, rows, cols, raw_bytes));
        };

    // Layer 0: mixed Q/K/V/Gate (attn_v is Q6_K, rest Q4_K), homogeneous FFN gate/up
    // (Q4_K), Q4_K attn_output, Q6_K ffn_down.
    insert_tensor(&mut tensors, "blk.0.attn_q.weight", GgmlType::Q4K, Q, H);
    insert_tensor(&mut tensors, "blk.0.attn_k.weight", GgmlType::Q4K, KV, H);
    insert_tensor(&mut tensors, "blk.0.attn_v.weight", GgmlType::Q6K, KV, H);
    insert_tensor(&mut tensors, "blk.0.attn_gate.weight", GgmlType::Q4K, Q, H);
    insert_tensor(&mut tensors, "blk.0.attn_output.weight", GgmlType::Q4K, H, Q);
    insert_tensor(&mut tensors, "blk.0.ffn_gate.weight", GgmlType::Q4K, FF, H);
    insert_tensor(&mut tensors, "blk.0.ffn_up.weight", GgmlType::Q4K, FF, H);
    insert_tensor(&mut tensors, "blk.0.ffn_down.weight", GgmlType::Q6K, H, FF);

    // Layer 1: homogeneous Q/K/V/Gate (Q4_K), mixed FFN gate/up (ffn_up is Q6_K),
    // Q4_K attn_output and ffn_down.
    insert_tensor(&mut tensors, "blk.1.attn_q.weight", GgmlType::Q4K, Q, H);
    insert_tensor(&mut tensors, "blk.1.attn_k.weight", GgmlType::Q4K, KV, H);
    insert_tensor(&mut tensors, "blk.1.attn_v.weight", GgmlType::Q4K, KV, H);
    insert_tensor(&mut tensors, "blk.1.attn_gate.weight", GgmlType::Q4K, Q, H);
    insert_tensor(&mut tensors, "blk.1.attn_output.weight", GgmlType::Q4K, H, Q);
    insert_tensor(&mut tensors, "blk.1.ffn_gate.weight", GgmlType::Q4K, FF, H);
    insert_tensor(&mut tensors, "blk.1.ffn_up.weight", GgmlType::Q6K, FF, H);
    insert_tensor(&mut tensors, "blk.1.ffn_down.weight", GgmlType::Q4K, H, FF);

    insert_tensor(&mut tensors, "output.weight", GgmlType::Q6K, VOCAB, H);

    let lookup = |name: &str| tensors.get(name).copied();
    let (names, extra) = engine::select_repack_tensors(lookup, 2, false, true);

    // Mixed groups must NOT be partially repacked.
    for skipped in [
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_gate.weight",
        "blk.0.ffn_down.weight",
        "blk.1.ffn_gate.weight",
        "blk.1.ffn_up.weight",
        "output.weight",
    ] {
        assert!(!names.contains(skipped), "{skipped} should not be repacked");
    }

    // Homogeneous Q4_K groups and singletons ARE repacked.
    let expected = [
        "blk.0.attn_output.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.1.attn_q.weight",
        "blk.1.attn_k.weight",
        "blk.1.attn_v.weight",
        "blk.1.attn_gate.weight",
        "blk.1.attn_output.weight",
        "blk.1.ffn_down.weight",
    ];
    assert_eq!(names.len(), expected.len());
    let mut expected_extra = 0u64;
    for name in expected {
        assert!(names.contains(name), "{name} should be repacked");
        let (_, rows, cols, raw_bytes) = tensors[name];
        let rep_bytes =
            crate::kernels::glm53::repack_q4_k_nax_tile_bytes(cols, rows)? as u64;
        assert!(rep_bytes > raw_bytes);
        expected_extra += rep_bytes - raw_bytes;
    }
    assert_eq!(extra, expected_extra);

    // Disabled repack_q4k selects nothing and adds 0 bytes.
    let (none, zero) = engine::select_repack_tensors(lookup, 2, false, false);
    assert!(none.is_empty());
    assert_eq!(zero, 0);

    // A Q4_K tensor that overflows signed 32-bit uvec2 indices rejects its whole group.
    insert_tensor(&mut tensors, "blk.1.attn_v.weight", GgmlType::Q4K, 1 << 24, 1 << 14);
    let (names_overflow, _) = engine::select_repack_tensors(
        |name| tensors.get(name).copied(),
        2,
        false,
        true,
    );
    for skipped in [
        "blk.1.attn_q.weight",
        "blk.1.attn_k.weight",
        "blk.1.attn_v.weight",
        "blk.1.attn_gate.weight",
    ] {
        assert!(
            !names_overflow.contains(skipped),
            "{skipped} should not be repacked when group member overflows i32"
        );
    }

    Ok(())
}

#[test]
#[ignore = "benchmark only: repacked Q4_K INT8 prefill vs BF16 gemm_bx and repacked M=1 GEMV vs raw Q4_K GEMV (interleaved, min/median)"]
fn projection_i8_q4_k_repacked_bench() -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        use crate::kernels::embeddinggemma2::{
            dispatch_i8_q4_k_repacked_sets_f32, i8_q4k_repacked_scratch_bytes,
        };
        use crate::kernels::glm53::{
            GemvMode, QWeight, gemm_bx, repack_q4_k_nax_tile, to_bf16,
        };
        use crate::kernels::projection::ProjectionRows;
        let ctx = MetalContext::new()?;
        if !ctx.matrix16_int8() {
            return Ok(());
        }
        let stat = |mut v: Vec<f64>| -> (f64, f64) {
            v.sort_by(|a, b| a.total_cmp(b));
            (*v.first().unwrap(), v[v.len() / 2])
        };
        let make_raw = |rows: usize, k: usize| -> Vec<u8> {
            let mut raw = vec![0x3cu8; rows * (k / 256) * 144];
            for blk in raw.chunks_exact_mut(144) {
                blk[0..2].copy_from_slice(&half::f16::from_f32(0.004).to_le_bytes());
                blk[2..4].copy_from_slice(&half::f16::from_f32(0.003).to_le_bytes());
            }
            raw
        };
        // Prefill: repacked INT8 vs BF16 gemm_bx over the same F32 input.
        eprintln!("=== Q4_K repacked INT8 prefill vs gemm_bx (interleaved) ===");
        for (m, k, ns) in [
            (512usize, 5120usize, vec![5120usize, 15360]),
            (2048, 5120, vec![5120, 15360]),
            (512, 6656, vec![4096, 256, 256, 4096]),
        ] {
            let x_cpu = data(m * k, 13);
            let tx = Tensor::from_f32(&ctx, &x_cpu, &[m * k])?;
            let mut raw_ws = Vec::new();
            let mut rep_ws = Vec::new();
            for &n in &ns {
                let raw = make_raw(n, k);
                let src = QWeight::from_bytes(&ctx, &raw, GgmlType::Q4K, k, n)?;
                let rep = {
                    let p = ctx.begin()?;
                    let r = repack_q4_k_nax_tile(&ctx, &p, &src)?;
                    p.commit_wait()?;
                    r
                };
                raw_ws.push(src);
                rep_ws.push(rep);
            }
            let ys: Vec<Tensor> = ns
                .iter()
                .map(|&n| Tensor::zeros(&ctx, &[m * n], DType::F32))
                .collect::<Result<_>>()?;
            let rep_sets: Vec<(&QWeight, &Tensor)> = rep_ws.iter().zip(&ys).collect();
            let need = i8_q4k_repacked_scratch_bytes(m, k).unwrap();
            let scratch = Tensor::uninit(&ctx, &[need], DType::I8)?;
            let xb = Tensor::zeros(&ctx, &[m * k], DType::BF16)?;
            let run_rep = |ctx: &MetalContext| -> Result<f64> {
                let t0 = std::time::Instant::now();
                let p = ctx.begin()?;
                dispatch_i8_q4_k_repacked_sets_f32(
                    ctx, &p, &tx, &scratch, &rep_sets, m,
                )?;
                p.commit_wait()?;
                Ok(t0.elapsed().as_secs_f64() * 1e3)
            };
            let run_bx = |ctx: &MetalContext| -> Result<f64> {
                let t0 = std::time::Instant::now();
                let p = ctx.begin()?;
                to_bf16(ctx, &p, &tx, &xb, m * k)?;
                p.memory_barrier()?;
                for (w, y) in raw_ws.iter().zip(&ys) {
                    gemm_bx(ctx, &p, w, &xb, y, m)?;
                }
                p.commit_wait()?;
                Ok(t0.elapsed().as_secs_f64() * 1e3)
            };
            for _ in 0..4 {
                run_rep(&ctx)?;
                run_bx(&ctx)?;
            }
            let mut t_rep = Vec::new();
            let mut t_bx = Vec::new();
            for _ in 0..25 {
                t_rep.push(run_rep(&ctx)?);
                t_bx.push(run_bx(&ctx)?);
            }
            let (rep_min, rep_med) = stat(t_rep);
            let (bx_min, bx_med) = stat(t_bx);
            let flops =
                2.0 * (m as f64) * (ns.iter().sum::<usize>() as f64) * (k as f64);
            eprintln!(
                "M={m} K={k} N={ns:?} | repacked min={rep_min:.3}ms med={rep_med:.3}ms ({:.1} TF/s min) | gemm_bx min={bx_min:.3}ms med={bx_med:.3}ms ({:.1} TF/s min) | {:.2}x min",
                flops / (rep_min * 1e9),
                flops / (bx_min * 1e9),
                bx_min / rep_min
            );
            let _ = ProjectionRows { len: m, gemv_limit: 16 };
        }
        // Decode M=1: repacked GEMV vs raw Q4_K GEMV (same sets, interleaved).
        eprintln!("=== Q4_K repacked M=1 GEMV vs raw Q4_K GEMV (interleaved) ===");
        for (k, ns) in
            [(5120usize, vec![5120usize, 15360]), (6656, vec![4096, 256, 256, 4096])]
        {
            let tx = Tensor::from_f32(&ctx, &data(k, 5), &[k])?;
            let mut raw_ws = Vec::new();
            let mut rep_ws = Vec::new();
            for &n in &ns {
                let raw = make_raw(n, k);
                let src = QWeight::from_bytes(&ctx, &raw, GgmlType::Q4K, k, n)?;
                let rep = {
                    let p = ctx.begin()?;
                    let r = repack_q4_k_nax_tile(&ctx, &p, &src)?;
                    p.commit_wait()?;
                    r
                };
                raw_ws.push(src);
                rep_ws.push(rep);
            }
            let ys_raw: Vec<Tensor> = ns
                .iter()
                .map(|&n| Tensor::zeros(&ctx, &[n], DType::F32))
                .collect::<Result<_>>()?;
            let ys_rep: Vec<Tensor> = ns
                .iter()
                .map(|&n| Tensor::zeros(&ctx, &[n], DType::F32))
                .collect::<Result<_>>()?;
            let raw_sets: Vec<(&QWeight, &Tensor)> =
                raw_ws.iter().zip(&ys_raw).collect();
            let rep_sets: Vec<(&QWeight, &Tensor)> =
                rep_ws.iter().zip(&ys_rep).collect();
            let run =
                |sets: &Vec<(&QWeight, &Tensor)>, ctx: &MetalContext| -> Result<f64> {
                    let t0 = std::time::Instant::now();
                    let p = ctx.begin()?;
                    GemvMode::Standard.sets_chunked(ctx, &p, sets, &tx, 1)?;
                    p.commit_wait()?;
                    Ok(t0.elapsed().as_secs_f64() * 1e3)
                };
            for _ in 0..4 {
                run(&rep_sets, &ctx)?;
                run(&raw_sets, &ctx)?;
            }
            let mut t_rep = Vec::new();
            let mut t_raw = Vec::new();
            for _ in 0..25 {
                t_rep.push(run(&rep_sets, &ctx)?);
                t_raw.push(run(&raw_sets, &ctx)?);
            }
            let (rep_min, rep_med) = stat(t_rep);
            let (raw_min, raw_med) = stat(t_raw);
            let rep_bytes: usize =
                ns.iter().map(|&n| n.div_ceil(16) * (k / 32) * 320).sum();
            let raw_bytes: usize = ns.iter().map(|&n| n * (k / 256) * 144).sum();
            eprintln!(
                "K={k} N={ns:?} | repacked min={rep_min:.3}ms med={rep_med:.3}ms ({:.1} GB/s min) | raw min={raw_min:.3}ms med={raw_med:.3}ms ({:.1} GB/s min) | {:.2}x min",
                rep_bytes as f64 / (rep_min * 1e6),
                raw_bytes as f64 / (raw_min * 1e6),
                raw_min / rep_min
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "benchmark only: raw vs repacked INT8 Q8_0 prefill GEMM on Glimmer 30B shapes"]
fn projection_i8_q8_0_repacked_bench() -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        use crate::kernels::embeddinggemma2::dispatch_i8_q8_0_sets_f32;
        use crate::kernels::glm53::{
            QWeight, repack_q8_0_nax_tile_bytes, repack_q8_0_nax_tile_into,
        };
        let ctx = MetalContext::new()?;
        if !ctx.matrix16_int8() {
            return Ok(());
        }
        let m = 512usize;
        let shapes: [(&str, usize, &[usize]); 4] = [
            ("Q+K+V+Gate", H, &[Q, KV, KV, Q]),
            ("O_proj", Q, &[H]),
            ("Up+FFGate", H, &[FF, FF]),
            ("Down_proj", FF, &[H]),
        ];
        let scratch = Tensor::uninit(&ctx, &[m * FF], DType::BF16)?;

        let mut raw_total = 0.0f64;
        let mut rep_total = 0.0f64;
        let mut total_flops = 0.0f64;

        eprintln!("=== Glimmer 30B Q8_0 INT8 Prefill GEMM A/B (M={m}) ===");
        for (name, k, ns) in shapes {
            let x_t = Tensor::from_f32(&ctx, &data(m * k, 13), &[m * k])?;
            let mut raw_ws = Vec::new();
            let mut rep_ws = Vec::new();
            let mut ys = Vec::new();
            for &n in ns {
                let q8_bytes = vec![0x3cu8; n * (k / 32) * 34];
                let raw = QWeight::from_bytes(&ctx, &q8_bytes, GgmlType::Q8_0, k, n)?;
                let dst = Tensor::uninit(
                    &ctx,
                    &[repack_q8_0_nax_tile_bytes(k, n)?],
                    DType::I8,
                )?;
                let p = ctx.begin()?;
                let rep = repack_q8_0_nax_tile_into(&ctx, &p, &raw, dst)?;
                p.commit_wait()?;
                raw_ws.push(raw);
                rep_ws.push(rep);
                ys.push(Tensor::zeros(&ctx, &[m * n], DType::F32)?);
            }
            let raw_sets: Vec<(&QWeight, &Tensor)> = raw_ws.iter().zip(&ys).collect();
            let rep_sets: Vec<(&QWeight, &Tensor)> = rep_ws.iter().zip(&ys).collect();
            let n_sum: usize = ns.iter().sum();
            let flops = 2.0 * (m as f64) * (n_sum as f64) * (k as f64);
            total_flops += flops;

            let time_it = |sets: &[(&QWeight, &Tensor)]| -> Result<f64> {
                for _ in 0..4 {
                    let p = ctx.begin()?;
                    dispatch_i8_q8_0_sets_f32(&ctx, &p, &x_t, &scratch, sets, m)?;
                    p.commit_wait()?;
                }
                let iters = 10;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    let p = ctx.begin()?;
                    dispatch_i8_q8_0_sets_f32(&ctx, &p, &x_t, &scratch, sets, m)?;
                    p.commit_wait()?;
                }
                Ok(t0.elapsed().as_secs_f64() * 1e3 / iters as f64)
            };

            let ms_raw = time_it(&raw_sets)?;
            let ms_rep = time_it(&rep_sets)?;
            raw_total += ms_raw;
            rep_total += ms_rep;
            eprintln!(
                "{name:<10} | raw={ms_raw:5.2}ms ({:4.1} TF/s) | repacked={ms_rep:5.2}ms ({:4.1} TF/s, {:.2}x)",
                flops / (ms_raw * 1e9),
                flops / (ms_rep * 1e9),
                ms_raw / ms_rep,
            );
        }
        eprintln!(
            "LAYER TOT  | raw={raw_total:5.2}ms ({:4.1} TF/s) | repacked={rep_total:5.2}ms ({:4.1} TF/s, {:.2}x)",
            total_flops / (raw_total * 1e9),
            total_flops / (rep_total * 1e9),
            raw_total / rep_total,
        );
    }
    Ok(())
}

#[test]
fn glimmer_vision_attn_mu_matches_scalar() -> Result<()> {
    let ctx = MetalContext::new()?;
    if !ctx.matrix_units() || ctx.max_workgroup_invocations() < 256 {
        return Ok(());
    }
    let m = 137usize;
    let n_head = 4usize;
    let head_dim = 96usize;
    let h = n_head * head_dim;
    let mut rng_state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_f32 = || -> f32 {
        rng_state = rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((rng_state >> 40) as f32) / ((1u32 << 24) as f32);
        (u - 0.5) * 2.0
    };
    let q_data: Vec<f32> = (0..m * h).map(|_| next_f32()).collect();
    let k_data: Vec<f32> = (0..m * h).map(|_| next_f32()).collect();
    let v_data: Vec<f32> = (0..m * h).map(|_| next_f32()).collect();

    // Test both full global bounds and ragged multi-window sparse bounds where a single
    // 64-row Q tile [64..128) straddles three disjoint windows.
    let global_bounds: Vec<u32> = (0..m).flat_map(|_| [0u32, m as u32]).collect();
    let windows = [(0usize, 19usize), (19, 83), (83, 100), (100, m)];
    let mut sparse_bounds = Vec::with_capacity(2 * m);
    for r in 0..m {
        let &(lo, hi) = windows.iter().find(|&&(a, b)| r >= a && r < b).unwrap();
        sparse_bounds.push(lo as u32);
        sparse_bounds.push(hi as u32);
    }

    let q_t = Tensor::from_f32(&ctx, &q_data, &[m * h])?;
    let k_t = Tensor::from_f32(&ctx, &k_data, &[m * h])?;
    let v_t = Tensor::from_f32(&ctx, &v_data, &[m * h])?;
    let out_ref = Tensor::uninit(&ctx, &[m * h], DType::F32)?;
    let out_mu = Tensor::uninit(&ctx, &[m * h], DType::F32)?;
    let scale = 1.0 / (head_dim as f32).sqrt();

    let pipe_ref =
        ctx.pipeline("glimmer_v_attn", "", crate::metal::MslVersion::V3_1)?;
    let pipe_mu =
        ctx.pipeline("glimmer_v_attn_mu", "", crate::metal::MslVersion::V4_0)?;

    for (label, b_vec) in
        [("global", &global_bounds), ("sparse_ragged", &sparse_bounds)]
    {
        let b_t = Tensor::uninit(&ctx, &[b_vec.len()], DType::U32)?;
        b_t.write_bytes(bytemuck::cast_slice(b_vec))?;
        let p = ctx.begin_concurrent()?;
        p.dispatch_at(
            &pipe_ref,
            &[
                q_t.binding(),
                k_t.binding(),
                v_t.binding(),
                b_t.binding(),
                out_ref.binding(),
            ],
            &[
                &crate::kernels::u32_bytes(m),
                &crate::kernels::u32_bytes(n_head),
                &crate::kernels::u32_bytes(head_dim),
                &crate::kernels::f32_bytes(scale),
            ],
            crate::metal::Grid::Threadgroups {
                groups: (n_head, m.div_ceil(8), 1),
                threadgroup: (256, 1, 1),
            },
        )?;
        p.dispatch_at(
            &pipe_mu,
            &[
                q_t.binding(),
                k_t.binding(),
                v_t.binding(),
                b_t.binding(),
                out_mu.binding(),
            ],
            &[
                &crate::kernels::u32_bytes(m),
                &crate::kernels::u32_bytes(n_head),
                &crate::kernels::u32_bytes(head_dim),
                &crate::kernels::f32_bytes(scale),
            ],
            crate::metal::Grid::Threadgroups {
                groups: (n_head, m.div_ceil(32), 1),
                threadgroup: (128, 1, 1),
            },
        )?;
        p.commit_wait()?;

        let r_vec = out_ref.to_f32()?;
        let m_vec = out_mu.to_f32()?;
        let mut max_abs = 0.0f32;
        let mut dot = 0.0f64;
        let mut nr = 0.0f64;
        let mut nm = 0.0f64;
        for (&a, &b) in r_vec.iter().zip(&m_vec) {
            assert!(b.is_finite(), "{label}: non-finite output in glimmer_v_attn_mu");
            max_abs = max_abs.max((a - b).abs());
            dot += a as f64 * b as f64;
            nr += a as f64 * a as f64;
            nm += b as f64 * b as f64;
        }
        let cos = dot / (nr.sqrt() * nm.sqrt());
        assert!(
            max_abs < 2e-5 && cos > 0.9999999,
            "{label}: max_abs={max_abs:.6e}, cos={cos:.8}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires LILY_GLIMMER_MMPROJ"]
fn glimmer_vision_mmproj_bench() -> Result<()> {
    let path = std::env::var("LILY_GLIMMER_MMPROJ")?;
    let prof = std::env::var("LILY_KERNEL_PROFILE").is_ok_and(|v| v == "1");
    let ctx = MetalContext::new_with_profile(prof)?;
    let vision = super::vision::GlimmerVision::load(&ctx, path.as_ref(), H)?;
    let grid_w = 64usize;
    let grid_h = 64usize;
    let n_patches = grid_w * grid_h;
    let patch_dim = 3 * 14 * 14;
    let patches: Vec<f32> =
        (0..n_patches * patch_dim).map(|i| ((i % 97) as f32 - 48.0) * 0.02).collect();
    let input = crate::embeddinggemma2::media::VisionInput {
        patches,
        pos_x: (0..n_patches).map(|i| (i % grid_w) as u32).collect(),
        pos_y: (0..n_patches).map(|i| (i / grid_w) as u32).collect(),
        grid_w,
        grid_h,
        n_patches,
        soft_tokens: n_patches / 4,
    };
    let _warm = vision.encode(&ctx, &input)?;
    let _ = crate::metal::profile::take();
    let mut times = Vec::new();
    let runs = if prof { 1 } else { 3 };
    let mut out = Vec::new();
    for _ in 0..runs {
        let t0 = std::time::Instant::now();
        out = vision.encode(&ctx, &input)?;
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let norm: f64 = out.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    eprintln!(
        "GlimmerVision 896x896 (4096 patches -> 1024 soft tokens): {:.1} ms (runs={times:.1?}, l2={norm:.4})",
        times.iter().sum::<f64>() / times.len() as f64
    );
    if prof {
        let mut by_kernel: std::collections::BTreeMap<String, (f64, usize)> =
            Default::default();
        for pass in crate::metal::profile::take() {
            for k in &pass.kernels {
                let e = by_kernel.entry(k.name.to_string()).or_default();
                e.0 += k.gpu_secs * 1e3;
                e.1 += 1;
            }
        }
        let mut rows: Vec<_> = by_kernel.into_iter().collect();
        rows.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
        let total: f64 = rows.iter().map(|(_, (ms, _))| *ms).sum();
        eprintln!("GlimmerVision GPU kernel profile (total={total:.1} ms):");
        for (name, (ms, calls)) in rows {
            eprintln!(
                "  {ms:8.2} ms ({:5.1}%)  {calls:4} calls  {name}",
                ms / total * 100.0
            );
        }
    }
    Ok(())
}
