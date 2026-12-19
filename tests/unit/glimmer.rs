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
        Grid::Threadgroups { groups: (2, 1, 1), threadgroup: (128, 1, 1) },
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
        for mu in [false, true] {
            if mu && (!ctx.matrix_units() || rows <= VERIFY) {
                continue;
            }
            let p = ctx.begin()?;
            inkling2::glimmer_attention(
                &ctx, &p, &q, &k, &v, &q, &out, &partial, rows, pos, window, mu,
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
        |sc| &sc.sampler,
    )?;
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
    crate::engine::rows::tests::compare(&ctx, &model, [0; 4], |sc| &sc.sampler)
}
