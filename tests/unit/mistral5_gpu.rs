//! Numerical boundaries for the sparse and quantized Nano paths.
use super::*;
use crate::engine::{MemoryPolicy, Persistence, Prefill, Speculation};

#[test]
fn nano_sparse_selection_and_attention() -> Result<()> {
    let ctx = MetalContext::new()?;
    for n in [2048usize, 2049, 4099] {
        let scores: Vec<_> = (0..n).map(|i| ((i * 311) % 727) as f32 - 360.).collect();
        let mut ids: Vec<_> = (0..n).collect();
        if n > 2048 {
            ids.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]));
            ids.truncate(2048);
        }
        ids.sort_unstable();
        let selected = Tensor::zeros(&ctx, &[2048], DType::U32)?;
        let scores = Tensor::from_f32(&ctx, &scores, &[n])?;
        let g = Graph { split: None, rows: 1, ctx: &ctx, pass: ctx.begin()? };
        if n > 2048 {
            g.run("nano_select", &[&scores, &selected], &[n], (1, 1), 256)?;
        }
        let q = Tensor::zeros(&ctx, &[4096], DType::F32)?;
        let k = Tensor::zeros(&ctx, &[n * 256], DType::F32)?;
        let v: Vec<_> = (0..n * 256).map(|i| (i / 256) as f32).collect();
        let v = Tensor::from_f32(&ctx, &v, &[n * 256])?;
        let y = f32s(&ctx, 4096)?;
        g.run("nano_mqa", &[&q, &k, &v, &selected, &y], &[n], (16, 1), 256)?;
        g.pass.commit_wait()?;
        if n > 2048 {
            let mut gpu = selected.to_u32()?;
            gpu.sort_unstable();
            assert!(gpu.iter().zip(&ids).all(|(&i, &j)| i as usize == j));
        }
        let mean = ids.iter().sum::<usize>() as f32 / 2048.;
        assert!(y.to_f32()?.iter().all(|x| (x - mean).abs() < 0.001));
    }
    Ok(())
}

#[test]
fn nano_mxfp4_and_bias_routing() -> Result<()> {
    let ctx = MetalContext::new()?;
    let g = Graph { split: None, rows: 1, ctx: &ctx, pass: ctx.begin()? };
    let logits = Tensor::zeros(&ctx, &[512], DType::F32)?;
    let mut bias = vec![0.; 512];
    bias[511] = 0.25;
    let bias = Tensor::from_f32(&ctx, &bias, &[512])?;
    let ids = Tensor::zeros(&ctx, &[10], DType::U32)?;
    let weights = f32s(&ctx, 10)?;
    g.run("nano_route", &[&logits, &bias, &ids, &weights], &[], (1, 1), 32)?;
    let w = Tensor::from_bytes(&ctx, &[0x93; 4 * 384], &[4 * 384], DType::I8)?;
    let scale = Tensor::from_bytes(&ctx, &[126; 4 * 24], &[4 * 24], DType::I8)?;
    let x: Vec<_> = (0..768).map(|i| if i % 2 == 0 { 0.01 } else { 0.02 }).collect();
    let x = Tensor::from_f32(&ctx, &x, &[768])?;
    let slot = Tensor::zeros(&ctx, &[1], DType::U32)?;
    let out = f32s(&ctx, 4)?;
    g.run("nano_expert", &[&w, &scale, &slot, &x, &out], &[768], (1, 1), 128)?;
    g.pass.commit_wait()?;
    assert_eq!(ids.to_u32()?, [511, 0, 1, 2, 3, 4, 5, 6, 7, 8]);
    assert!(weights.to_f32()?.iter().all(|x| (x - 0.316).abs() < 1e-6));
    let dot = 384f32 * 0.5 * (1.5 * 0.01 - 0.5 * 0.02);
    let expected = (16. * (dot / 16.).tanh()).powi(2);
    assert!(out.to_f32()?.iter().all(|x| (x - expected).abs() < 1e-5));
    Ok(())
}

#[test]
fn nano_three_updates_after_one_decay() -> Result<()> {
    let ctx = MetalContext::new()?;
    let g = Graph { split: None, rows: 1, ctx: &ctx, pass: ctx.begin()? };
    let f = |x: &[f32]| Tensor::from_f32(&ctx, x, &[x.len()]);
    let bf = |x: &[f32]| Tensor::from_f32_as_bf16(&ctx, x, &[x.len()]);
    let q = f(&[1.; 128])?;
    let k = f(&[1.; 384])?;
    let v = f(&[1., 2., 4.].into_iter().flat_map(|x| [x; 64]).collect::<Vec<_>>())?;
    let logits = f(&[0.; 3])?;
    let zero = bf(&[0.])?;
    let gate = f(&[1.; 64])?;
    let initial = 1. / 128f32.sqrt();
    let state = f(&[initial; 64 * 128])?;
    let out = f32s(&ctx, 64)?;
    g.run(
        "nano_gdp",
        &[&q, &k, &v, &logits, &logits, &zero, &zero, &gate, &state, &out],
        &[1],
        (16, 1),
        128,
    )?;
    g.pass.commit_wait()?;
    // Projection of the decayed state onto a unit key is 0.5, then
    // beta=0.5 moves it halfway to each of the three values.
    let mut dot = 0.5;
    for value in [1., 2., 4.] {
        dot += (value - dot) * 0.5;
    }
    let y = dot * initial / (1. + (-1f32).exp());
    assert!(state.to_f32()?.iter().all(|x| (x - dot * initial).abs() < 1e-6));
    assert!(out.to_f32()?.iter().all(|x| (x - y).abs() < 1e-6));
    Ok(())
}

#[test]
#[ignore = "requires the full LILY_MISTRAL5_DIR checkpoint"]
fn nano_logits_and_rewind() -> Result<()> {
    use crate::kernels::sample::SamplingParams;
    let ctx = MetalContext::new()?;
    let dir = std::env::var("LILY_MISTRAL5_DIR")?;
    let model = Nano::load(
        &ctx,
        Path::new(&dir),
        &LoadOptions { memory_limit: Some(16_000_000_000), ..Default::default() },
    )?;
    let mut state = model.new_state(&ctx, 1)?;
    let mut scratch = model.new_scratch_with_capacity(&ctx, 2)?;
    let params = SamplingParams::greedy();
    let draw = Some(Draw { params: &params, step: 0 });
    model.prefill(&ctx, &mut state, &mut scratch, &[1], draw)?;
    // NumPy oracle, pinned to the original December 17 Nano release.
    let logits = scratch.logits.to_f32()?;
    assert!((logits[1035] - 11.6648).abs() < 0.05);
    let saved = state.snapshot(&ctx)?;
    model.prefill(&ctx, &mut state, &mut scratch, &[36], draw)?;
    let logits = scratch.logits.to_f32()?;
    assert!((logits[1032] - 8.8362).abs() < 0.05);
    state.restore(&ctx, &saved)?;
    model.prefill(&ctx, &mut state, &mut scratch, &[36], draw)?;
    assert_eq!(logits, scratch.logits.to_f32()?);
    // Reload only the first token of a longer prefix and the matching
    // recurrent checkpoint, exactly as a disk-cache branch does.
    let mut prefix = Vec::new();
    state.write_prefix(2, &mut prefix)?;
    let mut bytes = Vec::new();
    saved.write_to(&mut bytes)?;
    let restored = model.read_snapshot(&ctx, &mut bytes.as_slice())?;
    state.reset()?;
    assert!(state.read_prefix(&ctx, 2, 1, &mut &prefix[..prefix.len() - 1]).is_err());
    state.read_prefix(&ctx, 2, 1, &mut prefix.as_slice())?;
    state.restore(&ctx, &restored)?;
    model.prefill(&ctx, &mut state, &mut scratch, &[36], draw)?;
    assert_eq!(logits, scratch.logits.to_f32()?);
    state.reset()?;
    model.prefill(&ctx, &mut state, &mut scratch, &[1, 36], draw)?;
    assert_eq!(logits, scratch.logits.to_f32()?);
    Ok(())
}

#[test]
fn nano_prefill_matches_individual_projections() -> Result<()> {
    let ctx = MetalContext::new()?;
    let (n, k) = (24, 768);
    let weights: Vec<f32> = (0..n * k).map(|i| (i % 17) as f32 / 16. - 0.5).collect();
    let width = ane::MAX_ROWS;
    let inputs: Vec<f32> =
        (0..width * k).map(|i| (i % 13) as f32 / 32. - 0.25).collect();
    let w = Tensor::from_f32_as_bf16(&ctx, &weights, &[n, k])?;
    let x = Tensor::from_f32(&ctx, &inputs, &[width, k])?;
    for rows in (1..=17).chain([31, 32, 63, 127, 128, width - 1, width]) {
        let g = Graph { split: None, rows, ctx: &ctx, pass: ctx.begin()? };
        let y = f32s(&ctx, rows * n)?;
        g.linear(&w, &x, &y, false)?;
        g.pass.commit_wait()?;
        let expected: Vec<f32> = inputs
            .chunks_exact(k)
            .take(rows)
            .flat_map(|row| {
                weights.chunks_exact(k).map(move |col| {
                    col.iter().zip(row).map(|(a, b)| a * b).sum::<f32>()
                })
            })
            .collect();
        assert_eq!(y.to_f32()?, expected);
    }
    Ok(())
}

#[test]
fn nano_causal_indexer_crosses_sparse_boundary() -> Result<()> {
    let ctx = MetalContext::new()?;
    let n = 2050;
    let g = Graph { split: None, rows: 3, ctx: &ctx, pass: ctx.begin()? };
    // The first row still sees a dense prefix. The second row must
    // exclude the future key even though it has the largest score.
    let keys: Vec<_> = (0..n).flat_map(|i| [i as f32; 128]).collect();
    let keys = Tensor::from_f32(&ctx, &keys, &[n * 128])?;
    let q = Tensor::from_f32(&ctx, &[1.; 3 * 512], &[3 * 512])?;
    let w = Tensor::from_f32(&ctx, &[1.; 12], &[12])?;
    let scores = f32s(&ctx, 3 * CONTEXT)?;
    let selected = Tensor::zeros(&ctx, &[3 * 2048], DType::U32)?;
    g.run("nano_scores", &[&keys, &q, &w, &scores], &[2048], (n.div_ceil(8), 1), 256)?;
    g.run("nano_select", &[&scores, &selected], &[2048], (1, 1), 256)?;
    g.pass.commit_wait()?;
    let ids = selected.to_u32()?;
    assert!(ids[..2048].iter().all(|&i| i == 0));
    for row in 1..3 {
        let mut slice = ids[row * 2048..(row + 1) * 2048].to_vec();
        slice.sort_unstable();
        assert!(slice.iter().enumerate().all(|(i, &id)| id as usize == row + i));
    }
    Ok(())
}

#[test]
fn nano_mtp_shift_norm_and_residual() -> Result<()> {
    let ctx = MetalContext::new()?;
    let bf = |x: &[f32]| Tensor::from_f32_as_bf16(&ctx, x, &[x.len()]);
    let f = |x: &[f32]| Tensor::from_f32(&ctx, x, &[x.len()]);
    let embedding = bf(&[[-1.; 3072], [2.; 3072]].concat())?;
    let ids =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&[1u32, 0]), &[2], DType::U32)?;
    let prev = f(&[-0.5; 3072])?;
    let hidden = f(&[[3.; 3072], [-4.; 3072]].concat())?;
    let e = bf(&[1.5; 3072])?;
    let h = bf(&[2.5; 3072])?;
    let out = f32s(&ctx, 2 * 6144)?;
    for skip in 0..=1 {
        let g = Graph { split: None, rows: 2, ctx: &ctx, pass: ctx.begin()? };
        g.run(
            "nano_mtp_input",
            &[&embedding, &ids, &prev, &hidden, &e, &h, &out],
            &[skip],
            (2, 1),
            256,
        )?;
        g.pass.commit_wait()?;
        let history = [-0.5, 3., -4.];
        let values = [2., history[skip], -1., history[skip + 1]];
        for (i, row) in out.to_f32()?.chunks_exact(3072).enumerate() {
            let v: f32 = values[i];
            let expected = v / (v * v + 1e-5).sqrt() * [1.5, 2.5][i % 2];
            assert!(row.iter().all(|y| (*y - expected).abs() < 1e-6));
        }
    }
    let g = Graph { split: None, rows: 1, ctx: &ctx, pass: ctx.begin()? };
    for routed in 0..=1 {
        g.run(
            "nano_mtp_add",
            &[&prev, &hidden, &hidden.view(3072, &[3072])?],
            &[routed],
            (12, 1),
            256,
        )?;
    }
    g.pass.commit_wait()?;
    assert_eq!(prev.to_f32()?, vec![1.5; 3072]);
    Ok(())
}

#[test]
#[ignore = "requires the full resident LILY_MISTRAL5_DIR checkpoint"]
fn nano_mtp_verify_every_prefix() -> Result<()> {
    let ctx = MetalContext::new()?;
    let dir = std::env::var("LILY_MISTRAL5_DIR")?;
    let mut model = Nano::load(
        &ctx,
        Path::new(&dir),
        &LoadOptions { mtp_drafts: 3, ..Default::default() },
    )?;
    assert_eq!(model.max_drafts(), 3);
    assert!(model.supports_sampled_copy());
    let limit = model.max_copy_drafts();
    assert!(matches!(limit, 3 | 7 | 15));
    let ceiling = model.default_mtp_drafts(&ctx);
    assert_eq!(ceiling, if crate::spec_control::adaptive_depth_env() { 3 } else { 2 });
    let mut adaptive = crate::spec_control::AdaptiveDepth::new(ceiling, true)
        .with_serial_ramp(model.serial_draft_ramp())
        .with_plain_steps(model.verifies_plain_steps());
    assert_eq!(adaptive.depth(), 2);
    for _ in 0..3 {
        adaptive.observe(2, 2, 25.);
    }
    assert_eq!(adaptive.depth(), ceiling);
    if ceiling == 3 {
        assert_eq!(adaptive.observe(3, 1, 30.), 2);
    }
    eprintln!("Testing all {} Nano verification boundaries", limit + 1);
    let mut state = model.new_state(&ctx, 1)?;
    let mut s = model.new_scratch_with_capacity(&ctx, 32)?;
    let params = SamplingParams::greedy();
    let draw = Some(Draw { params: &params, step: 0 });
    // Independent NumPy oracle on [BOS, MODEL_SETTINGS]. Check the
    // original projection even when the optional Q4 copy fits.
    let packed = model.draft_head.take();
    let gate = std::mem::replace(&mut model.draft_gate, false);
    model.prefill(&ctx, &mut state, &mut s, &[1, 36], draw)?;
    assert_eq!(s.next.to_u32()?[0], 1032);
    for (j, (id, logit)) in
        [(1048, 16.84557), (1063, 13.75967), (1664, 13.67083)].into_iter().enumerate()
    {
        let proposed = model.propose(&ctx, &mut state, &s, 1032, j + 1, &params, 1)?;
        assert_eq!(proposed[j], id);
        assert!((s.logits.to_f32()?[id as usize] - logit).abs() < 0.05);
    }
    model.draft_head = packed;
    model.draft_gate = gate;
    state.reset()?;
    let prompt = [
        1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3,
        14603, 1460, 1032, 1050, 1043, 1050, 1063, 4,
    ];
    model.prefill(&ctx, &mut state, &mut s, &prompt, draw)?;
    let first = s.next.to_u32()?[0];
    let saved = state.snapshot(&ctx)?;
    let mut prefix = Vec::new();
    state.write_prefix(prompt.len(), &mut prefix)?;
    // Compare each rollback boundary with serial target execution. This
    // exercises convolution, GDP, the shifted MTP cache and the last hidden.
    let mut serial = vec![first];
    let mut reference = Vec::new();
    for i in 0..=limit {
        model.prefill(&ctx, &mut state, &mut s, &[serial[i]], draw)?;
        serial.push(s.next.to_u32()?[0]);
        let drafts =
            model.propose(&ctx, &mut state, &s, serial[i + 1], 3, &params, i + 2)?;
        reference.push((state.snapshot(&ctx)?, drafts));
    }
    assert_eq!(&serial[..4], &[34, 1073, 2731, 14852]);
    for (accepted, (expected, drafts)) in reference.iter().enumerate() {
        state.reset()?;
        state.read_prefix(&ctx, prompt.len(), prompt.len(), &mut prefix.as_slice())?;
        state.restore(&ctx, &saved)?;
        let (draws, pass) = model.verify(
            &ctx,
            &mut state,
            &mut s,
            first,
            &serial[1..=limit],
            &params,
            1,
            3,
        )?;
        assert_eq!(draws, &serial[1..]);
        let next =
            model.finish_speculation(&ctx, &mut state, &mut s, accepted, true, pass)?;
        assert_eq!(state.pos, expected.pos);
        assert_eq!(&next, drafts);
        assert!(
            state.recurrent.contents() == expected.recurrent.contents(),
            "recurrent mismatch after {accepted} accepted drafts"
        );
    }
    state.restore(&ctx, &saved)?;
    // Restrict a copy burst at the context boundary. The pending input
    // and one verified proposal occupy the two remaining positions.
    let max = state.max_cap;
    state.max_cap = state.pos + 2;
    let (draws, pass) = model.verify(
        &ctx,
        &mut state,
        &mut s,
        first,
        &serial[1..=limit],
        &params,
        1,
        3,
    )?;
    assert_eq!(draws, &serial[1..=2]);
    assert!(
        model.finish_speculation(&ctx, &mut state, &mut s, 1, true, pass)?.is_empty()
    );
    state.max_cap = max;
    state.restore(&ctx, &saved)?;
    let sampled =
        SamplingParams { temperature: 0.8, top_k: 32, presence_penalty: 0.2, ..params };
    let proposals = model.propose(&ctx, &mut state, &s, first, 3, &sampled, 1)?;
    let (draws, pass) =
        model.verify(&ctx, &mut state, &mut s, first, &proposals, &sampled, 1, 0)?;
    model.finish_speculation(&ctx, &mut state, &mut s, 0, false, pass)?;
    let counts = s.sampler.counts()?;
    assert_eq!(counts.iter().sum::<u32>(), 1);
    assert_eq!(counts[draws[0] as usize], 1);
    // A deterministic copy has probability one. The wrong first token
    // must be rejected even when a neural distribution occupied this slot.
    s.begin_request();
    state.restore(&ctx, &saved)?;
    let copy = vec![0; limit];
    model.set_copy_draft_dists(&mut s, &copy)?;
    let (draws, pass) =
        model.verify(&ctx, &mut state, &mut s, first, &copy, &sampled, 1, 3)?;
    assert_ne!(draws[0], copy[0]);
    model.finish_speculation(&ctx, &mut state, &mut s, 0, false, pass)?;
    let counts = s.sampler.counts()?;
    assert_eq!(counts.iter().sum::<u32>(), 1);
    assert_eq!(counts[draws[0] as usize], 1);
    assert!(state.recurrent.contents() == reference[0].0.recurrent.contents());
    Ok(())
}

#[test]
fn nano_draft_projection_matches_striped_q4() -> Result<()> {
    let ctx = MetalContext::new()?;
    let weights: Vec<_> = (0..4 * 3072)
        .map(|i| if i < 3072 { 0. } else { ((i * 29) % 59) as f32 - 29. })
        .collect();
    let x: Vec<_> = (0..3072).map(|i| ((i * 17) % 21) as f32 / 16. - 0.5).collect();
    let head =
        DraftHead::pack(&ctx, &Tensor::from_f32_as_bf16(&ctx, &weights, &[4, 3072])?)?;
    let out = f32s(&ctx, 4)?;
    let input = Tensor::from_f32(&ctx, &x, &[3072])?;
    let g = Graph { split: None, rows: 1, ctx: &ctx, pass: ctx.begin()? };
    head.project(&g, &input, &out)?;
    g.pass.commit_wait()?;
    for (row, got) in weights.chunks_exact(3072).zip(out.to_f32()?) {
        let mut expected = 0.;
        for tile in [0, 1024, 2048] {
            for lane in 0..32 {
                let indices = (0..32).map(|i| tile + 4 * lane + 128 * (i / 4) + i % 4);
                let peak = indices.clone().map(|i| row[i].abs()).fold(0., f32::max);
                if peak > 0. {
                    let dot = indices
                        .map(|i| (row[i] * (7. / peak)).round_ties_even() * x[i])
                        .sum::<f32>();
                    expected += dot * (peak / 7.);
                }
            }
        }
        assert!((got - expected).abs() < 0.001, "{got} vs {expected}");
    }
    Ok(())
}

#[test]
fn nano_mxfp4_all_codes_and_scales() -> Result<()> {
    let ctx = MetalContext::new()?;
    let g = Graph { split: None, rows: 1, ctx: &ctx, pass: ctx.begin()? };
    // Probe every pair of nibbles, including signed zeros. Distinct
    // coefficients on the two halves expose any reversal of the pair.
    let mut packed = vec![0u8; 256 * 2048];
    let mut exponents = vec![127u8; 256 * 128];
    let x: Vec<f32> = [1., 16.].into_iter().cycle().take(4096).collect();
    let mut expected = Vec::new();
    for i in 0..256 {
        let j = i * 97 % 2048;
        packed[i * 2048 + j] = i as u8;
        exponents[i * 128 + j / 16] = 126 + (i % 3) as u8;
        expected.push(crate::cpu_ref::nano_mxfp4_dot(
            &x,
            &packed[i * 2048..],
            &exponents[i * 128..],
        ));
    }
    let w = Tensor::from_bytes(&ctx, &packed, &[packed.len()], DType::I8)?;
    let scale = Tensor::from_bytes(&ctx, &exponents, &[exponents.len()], DType::I8)?;
    let slot = Tensor::zeros(&ctx, &[1], DType::U32)?;
    let x = Tensor::from_f32(&ctx, &x, &[4096])?;
    let out = f32s(&ctx, 256)?;
    g.run("nano_expert", &[&w, &scale, &slot, &x, &out], &[4096], (64, 1), 128)?;
    g.pass.commit_wait()?;
    assert_eq!(out.to_f32()?, expected);
    Ok(())
}

#[test]
fn nano_verify_window_respects_scratch_budget() {
    use crate::spec_control::{MAX_COPY, NARROW_COPY};
    assert_eq!(spec::extra_scratch(0), 0);
    assert_eq!(spec::extra_scratch(MAX_DRAFTS), 0);
    let narrow = spec::extra_scratch(NARROW_COPY);
    let wide = spec::extra_scratch(MAX_COPY);
    assert_eq!(spec::copy_window(narrow - 1), MAX_DRAFTS);
    assert_eq!(spec::copy_window(narrow), NARROW_COPY);
    assert_eq!(spec::copy_window(wide - 1), NARROW_COPY);
    assert_eq!(spec::copy_window(wide), MAX_COPY);
}

#[test]
fn nano_packed_replay_fits_unused_prefill_rows() {
    assert_eq!(replay_slots(ROWS * CONTEXT, CONTEXT), 0);
    assert_eq!(replay_slots(ane::SCORE_ROWS * CONTEXT, CONTEXT), 3);
    assert_eq!(replay_slots(ane::MAX_ROWS * EXPERT_WIDTH, EXPERT_WIDTH), 4);
    for width in [CONTEXT, EXPERT_WIDTH] {
        for n in 1..=scheduling::DEFAULT_MAX_BATCH {
            let words = n * RECURRENT + 2 * n * width;
            assert_eq!(replay_slots(words - 1, width), n - 1);
            assert_eq!(replay_slots(words, width), n);
        }
    }
    // A pending-only request can push the next block to an odd offset.
    // Its neighbour must still have a distinct, in-bounds snapshot.
    for mask in 0..16 {
        let mut offset = 0;
        let mut end = 0;
        for i in 0..4 {
            if mask & (1 << i) != 0 {
                assert!(replay_offset(offset) >= end);
                end = replay_offset(offset) + RECURRENT;
                offset += 2;
            } else {
                offset += 1;
            }
        }
        assert!(end <= offset / 2 * RECURRENT);
    }
}

#[test]
fn nano_confidence_gate_keeps_a_contiguous_prefix() {
    assert_eq!(spec::gated_len(&[]), 1);
    assert_eq!(spec::gated_len(&[0.4]), 2);
    assert_eq!(spec::gated_len(&[0.399, 1.0]), 1);
    assert_eq!(spec::gated_len(&[1.0, 0.299]), 2);
    assert_eq!(spec::gated_len(&[0.4, 0.3]), 3);
    assert_eq!(spec::gated_len(&[f32::NAN, 1.0]), 1);
}

#[test]
#[ignore = "requires resident LILY_MISTRAL5_DIR, matrix units and a supported ANE"]
fn nano_ane_matches_gpu_prefill() -> Result<()> {
    let ctx = MetalContext::new()?;
    let dir = std::env::var("LILY_MISTRAL5_DIR")?;
    let path = Path::new(&dir);
    let mut model =
        Nano::load(&ctx, path, &LoadOptions { mtp_drafts: 3, ..Default::default() })?;
    let rows = model.prefill_rows;
    assert!(model.matrix, "expected matrix prefill");
    assert!(model.ane.is_some(), "expected ANE programs");
    assert!(model.extra_resident_bytes() > 0);
    assert_eq!(model.max_drafts(), 3);
    let tok = crate::tokenizer::Tokenizer::from_model_dir(path)?;
    let prompt = tok.encode(&format!(
        "<s>[INST]{}\nReturn the last three numbers.[/INST]",
        (0..800)
            .map(|i| format!("Item {i} costs {} credits.\n", i * 9))
            .collect::<String>()
    ))?;
    let params = SamplingParams::greedy();
    let draw = Some(Draw { params: &params, step: 0 });
    let mut state = model.new_state(&ctx, 2200)?;
    let before = ctx.current_allocated();
    let mut s = model.new_scratch_with_capacity(&ctx, 2200)?;
    if rows == ane::MAX_ROWS {
        let reserved = (192 << 20)
            + spec::extra_scratch(model.copy_limit)
            + ane::extra_scratch(rows);
        assert!((ctx.current_allocated() - before) as u64 <= reserved);
        assert_eq!(s.scores.identity(), s.split.as_ref().unwrap().identity());
    }
    let min = model.ane.as_ref().unwrap().min_rows;
    for n in [min - 1, min, rows + 1, 2051, 2115] {
        let mut run = |model: &Nano, s: &mut Scratch| -> Result<_> {
            state.reset()?;
            model.prefill(&ctx, &mut state, s, &prompt[..n], draw)?;
            let logits = s.logits.to_f32()?;
            let first = s.next.to_u32()?[0];
            let drafts = model.propose(&ctx, &mut state, s, first, 3, &params, 1)?;
            Ok((logits, first, drafts))
        };
        let accelerated = run(&model, &mut s)?;
        if rows == ane::MAX_ROWS && n == 2115 {
            // Include an indexed chunk with a partial final score window.
            let separate = f32s(&ctx, s.scores.numel())?;
            let shared = std::mem::replace(&mut s.scores, separate);
            assert!(accelerated == run(&model, &mut s)?, "score reuse changed output");
            s.scores = shared;
        }
        let ane = model.ane.take();
        let matrix = run(&model, &mut s)?;
        if n <= min {
            assert_eq!(accelerated == matrix, n < min, "ANE cutover at {n} rows");
            model.ane = ane;
            continue;
        }
        let split = s.split.take();
        let wide = run(&model, &mut s)?;
        model.prefill_rows = ROWS;
        let reference = run(&model, &mut s)?;
        assert!(reference == wide, "GPU results changed with chunk width at {n}");
        s.split = split;
        model.ane = ane;
        model.prefill_rows = rows;
        if n == 2115 {
            // Simulate a lost completion after the last accelerated run.
            // A fresh request must never reuse quarantined surfaces.
            model.ane.as_ref().unwrap().quarantine();
            let fallback = run(&model, &mut s)?;
            assert!(fallback == matrix, "quarantined layers did not fall back to GPU");
        }
        for (label, candidate) in [("matrix", &matrix), ("ANE", &accelerated)] {
            let (a, b) = (&reference.0, &candidate.0);
            assert!(b.iter().all(|x| x.is_finite()));
            if label == "ANE" {
                assert_ne!(a, b, "ANE projection did not affect the logits");
            }
            let lse = |v: &[f32]| {
                let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                max + v.iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln()
            };
            let (za, zb) = (lse(a), lse(b));
            let kl = a
                .iter()
                .zip(b)
                .map(|(&x, &y)| {
                    let logp = x as f64 - za;
                    logp.exp() * (logp - (y as f64 - zb))
                })
                .sum::<f64>();
            eprintln!(
                "{n} tokens: GPU {}, {label} {}, KL {kl:.8}",
                reference.1, candidate.1
            );
            assert!(kl < 0.1, "{label} prefill distribution diverged");
            assert_eq!(reference.1, candidate.1, "{label} first token at {n}");
        }
    }
    Ok(())
}

#[test]
fn nano_grouped_experts_keep_slot_order() -> Result<()> {
    let ctx = MetalContext::new()?;
    for rows in [32, 129, ane::MAX_ROWS] {
        let g = Graph { split: None, rows, ctx: &ctx, pass: ctx.begin()? };
        let slots = rows * 10;
        // Force one partial tile and long runs of the same expert. Slots
        // in a group are unordered, but the original output order is fixed.
        let ids: Vec<u32> =
            (0..slots).map(|i| u32::from(i % 7 == 0 || i == 13)).collect();
        let idx =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[slots], DType::U32)?;
        let groups = Tensor::zeros(&ctx, &[4 + 8 * slots], DType::U32)?;
        g.dispatch("nano_group", &[&idx, &groups], &[slots], (1, 1, 1), 256)?;
        g.pass.commit_wait()?;
        for (k, n) in [(768, 4096), (4096, 768)] {
            let g = Graph { split: None, rows, ctx: &ctx, pass: ctx.begin()? };
            let bytes: Vec<u8> =
                (0..2 * n * k / 2).map(|i| (i * 17 + i / 307) as u8).collect();
            let exps: Vec<u8> =
                (0..2 * n * k / 32).map(|i| 124 + (i % 4) as u8).collect();
            let values: Vec<_> = (0..if k == 768 { rows * k } else { slots * k })
                .map(|i| ((i * 11 + i / 71) % 29) as f32 / 512. - 0.025390625)
                .collect();
            let w = Tensor::from_bytes(&ctx, &bytes, &[bytes.len()], DType::I8)?;
            let scales = Tensor::from_bytes(&ctx, &exps, &[exps.len()], DType::I8)?;
            let x = Tensor::from_f32(&ctx, &values, &[values.len()])?;
            let y = Tensor::zeros(&ctx, &[n * slots], DType::F32)?;
            let reference = Tensor::zeros(&ctx, &[n * slots], DType::F32)?;
            g.dispatch(
                "nano_grouped",
                &[&w, &scales, &groups, &x, &y],
                &[k],
                (1, 256, 1),
                128,
            )?;
            g.run(
                "nano_expert",
                &[&w, &scales, &idx, &x, &reference],
                &[k],
                (1, 10),
                128,
            )?;
            g.pass.commit_wait()?;
            let actual = y.to_f32()?;
            assert!(
                actual == reference.to_f32()?,
                "grouped result mismatch, {k} x {n}"
            );
            for (slot, &id) in ids.iter().enumerate().step_by(13) {
                let offset = (if k == 768 { slot / 10 } else { slot }) * k;
                for row in 0..4 {
                    let j = (id as usize * n + row) * k;
                    let dot = crate::cpu_ref::nano_mxfp4_dot(
                        &values[offset..offset + k],
                        &bytes[j / 2..],
                        &exps[j / 32..],
                    );
                    let expected = if k == 768 {
                        (16. * (dot.max(0.) / 16.).tanh()).powi(2)
                    } else {
                        dot
                    };
                    assert!((actual[slot * n + row] - expected).abs() < 0.0001);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn nano_split_matrix_matches_f32() -> Result<()> {
    let ctx = MetalContext::new()?;
    if !ctx.matrix_units() {
        return Ok(());
    }
    let (n, k) = (128, 768);
    let weight: Vec<f32> =
        (0..n * k).map(|i| ((i * 7 + i / 11) % 51) as f32 / 256. - 0.1).collect();
    let weight = crate::cpu_ref::round_bf16(&weight);
    let w = Tensor::from_f32_as_bf16(&ctx, &weight, &[n, k])?;
    for rows in [31, 32, 33, 127, 128, 256] {
        let activate = rows % 2 != 0;
        let split = f32s(&ctx, rows * k)?;
        let g =
            Graph { split: Some(split.clone()), rows, ctx: &ctx, pass: ctx.begin()? };
        let input: Vec<_> = (0..rows * k)
            .map(|i| ((i * 31 + i / 13) % 73) as f32 / 73. - 0.5)
            .collect();
        let x = Tensor::from_f32(&ctx, &input, &[rows, k])?;
        let y = f32s(&ctx, rows * n)?;
        g.linear(&w, &x, &y, activate)?;
        g.pass.commit_wait()?;
        let expected = crate::cpu_ref::gemm_nt(&input, &weight, rows, k, n);
        for (&a, b) in y.to_f32()?.iter().zip(expected) {
            let v = if activate { (16. * (b.max(0.) / 16.).tanh()).powi(2) } else { b };
            assert!((a - v).abs() < 0.0001, "{rows} rows: {a} vs {v}");
        }
    }
    Ok(())
}

#[test]
fn nano_matrix_experts_match_cpu() -> Result<()> {
    let ctx = MetalContext::new()?;
    if !ctx.matrix_units() || ctx.max_workgroup_shared_memory() < 24 * 1024 {
        return Ok(());
    }
    let rows = 128;
    let slots = rows * 10;
    let ids: Vec<u32> = (0..slots)
        .map(|i| match i {
            0 => 0,
            1..=15 => 1,
            16..=31 => 2,
            32..=48 => 3,
            _ => 4,
        })
        .collect();
    let idx =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[slots], DType::U32)?;
    let groups = Tensor::zeros(&ctx, &[4 + slots * 20], DType::U32)?;
    let bytes: Vec<u8> =
        (0..5 * 768 * 4096 / 2).map(|i| (i * 37 + i / 131) as u8).collect();
    let scales: Vec<u8> = (0..bytes.len() / 16).map(|i| 119 + (i % 6) as u8).collect();
    let weights = Tensor::from_bytes(&ctx, &bytes, &[bytes.len()], DType::I8)?;
    let exps = Tensor::from_bytes(&ctx, &scales, &[scales.len()], DType::I8)?;
    let bank = [weights.clone(), exps.clone(), weights, exps];
    let input: Vec<_> =
        (0..rows * 768).map(|i| ((i * 17 + i / 7) % 59) as f32 / 351. - 0.08).collect();
    let latent = Tensor::from_f32(&ctx, &input, &[input.len()])?;
    let mid = f32s(&ctx, slots * 4096)?;
    let out = f32s(&ctx, slots * 768)?;
    let split = f32s(&ctx, slots * 4096)?;
    let g = Graph { split: None, rows, ctx: &ctx, pass: ctx.begin()? };
    g.mx_experts(&bank, &idx, &groups, &split, [&latent, &mid, &out])?;
    g.pass.commit_wait()?;
    let (hidden, output) = (mid.to_f32()?, out.to_f32()?);
    for slot in [0, 1, 15, 16, 31, 32, 48, 49, slots - 1] {
        for (k, n, x, y) in
            [(768, 4096, &input, &hidden), (4096, 768, &hidden, &output)]
        {
            let at = if k == 768 { slot / 10 * k } else { slot * k };
            for j in [0, 1, 15, 16, 31, 32, 63, 64, n - 1] {
                let w = (ids[slot] as usize * n + j) * k;
                let dot = crate::cpu_ref::nano_mxfp4_dot(
                    &x[at..at + k],
                    &bytes[w / 2..],
                    &scales[w / 32..],
                );
                let want = if k == 768 {
                    (16. * (dot.max(0.) / 16.).tanh()).powi(2)
                } else {
                    dot
                };
                let got = y[slot * n + j];
                assert!(
                    (got - want).abs() < 0.0001 * (1. + want.abs()),
                    "{slot} {k} {j} got {got} expected {want}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn nano_prefill_defaults_respect_capabilities_and_scratch() {
    use ane::{extra_scratch, gpu_width, matrix_enabled};
    assert_eq!(ane::defaults(true, 1024), (512, 12));
    assert_eq!(ane::defaults(false, 1024), (32, 8));
    assert_eq!(ane::defaults(true, 512), (32, 8));
    assert!(matrix_enabled(true, None));
    assert!(matrix_enabled(true, Some("1")));
    assert!(matrix_enabled(true, Some("on")));
    assert!(matrix_enabled(true, Some("true")));
    assert!(!matrix_enabled(true, Some("off")));
    assert!(!matrix_enabled(true, Some("0")));
    assert!(!matrix_enabled(false, None));
    assert!(!matrix_enabled(false, Some("1")));
    assert_eq!(gpu_width(false, u64::MAX, None), ROWS);
    assert_eq!(gpu_width(true, 0, None), ROWS);
    assert_eq!(gpu_width(true, u64::MAX, Some(8)), 8);
    assert_eq!(gpu_width(true, u64::MAX, Some(257)), ane::MAX_ROWS);
    for n in [32, 64, 128, 256, 512, 1024] {
        let budget = extra_scratch(n);
        assert_eq!(gpu_width(true, budget, None), n);
        assert_eq!(gpu_width(false, budget, Some(n)), n);
        assert!(gpu_width(true, budget - 1, Some(n)) < n);
    }
}

#[test]
fn nano_mqa_matches_cpu_across_tiles_and_sparse_cutover() -> Result<()> {
    let ctx = MetalContext::new()?;
    let data = |n: usize, seed: usize| -> Vec<f32> {
        (0..n).map(|i| ((i * seed + i / 127) % 113) as f32 / 64. - 0.875).collect()
    };
    // Each dispatch spans a boundary. The first two rows are dense even
    // when the last row starts using the indexer's noncontiguous positions.
    let q = data(3 * 4096, 31);
    let k = data(2049 * 256, 19);
    let v = data(2049 * 256, 13);
    let f = |x: &[f32]| Tensor::from_f32(&ctx, x, &[x.len()]);
    let (query, keys, values) = (f(&q)?, f(&k)?, f(&v)?);
    let ids: Vec<u32> = (0..3 * 2048).map(|i| (i * 137) % 2049).collect();
    let selected =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[ids.len()], DType::U32)?;
    for n in [15, 31, 2047] {
        let g = Graph { split: None, rows: 3, ctx: &ctx, pass: ctx.begin()? };
        let out = f32s(&ctx, 3 * 4096)?;
        g.run(
            "nano_mqa",
            &[&query, &keys, &values, &selected, &out],
            &[n],
            (16, 1),
            256,
        )?;
        g.pass.commit_wait()?;
        let actual = out.to_f32()?;
        for row in 0..3 {
            let positions: Vec<_> = if n + row > 2048 {
                ids[row * 2048..][..2048].iter().map(|&x| x as usize).collect()
            } else {
                (0..n + row).collect()
            };
            for h in 0..16 {
                let start = row * 4096 + h * 256;
                let want =
                    crate::cpu_ref::nano_mqa(&q[start..][..256], &k, &v, &positions);
                for (a, b) in actual[start..][..256].iter().zip(want) {
                    assert!(
                        (a - b).abs() < 2e-5,
                        "len {} head {h}: {a} vs {b}",
                        n + row
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn nano_mqa_split_matches_cpu() -> Result<()> {
    let ctx = MetalContext::new()?;
    let data = |n: usize, seed: usize| -> Vec<f32> {
        (0..n).map(|i| ((i * seed + i / 127) % 113) as f32 / 64. - 0.875).collect()
    };
    let q = data(3 * 4096, 31);
    let k = data(2049 * 256, 19);
    let v = data(2049 * 256, 13);
    let f = |x: &[f32]| Tensor::from_f32(&ctx, x, &[x.len()]);
    let (query, keys, values) = (f(&q)?, f(&k)?, f(&v)?);
    let ids: Vec<u32> = (0..3 * 2048).map(|i| (i * 137) % 2049).collect();
    let selected =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[ids.len()], DType::U32)?;
    let run_split = |n: usize| -> Result<Vec<f32>> {
        let g = Graph { split: None, rows: 3, ctx: &ctx, pass: ctx.begin()? };
        let out = f32s(&ctx, 3 * 4096)?;
        let partial = f32s(&ctx, 3 * 16 * MQA_SPLITS * 258)?;
        g.dispatch(
            "nano_mqa_split",
            &[&query, &keys, &values, &selected, &partial],
            &[n, 0, MQA_SPLITS],
            (16, MQA_SPLITS, 3),
            256,
        )?;
        g.pass.memory_barrier()?;
        g.dispatch(
            "nano_mqa_combine",
            &[&partial, &out],
            &[MQA_SPLITS, 0],
            (16, 1, 3),
            256,
        )?;
        g.pass.commit_wait()?;
        out.to_f32()
    };
    // Dense lengths cross the 256-position split threshold and the
    // 2,048 cap; the sparse case uses the selected positions in order.
    for n in [255, 256, 511, 2047, 2049] {
        let actual = run_split(n)?;
        for row in 0..3 {
            let positions: Vec<_> = if n + row > 2048 {
                ids[row * 2048..][..2048].iter().map(|&x| x as usize).collect()
            } else {
                (0..n + row).collect()
            };
            for h in 0..16 {
                let start = row * 4096 + h * 256;
                let want =
                    crate::cpu_ref::nano_mqa(&q[start..][..256], &k, &v, &positions);
                for (a, b) in actual[start..][..256].iter().zip(want) {
                    assert!(
                        (a - b).abs() < 2e-5,
                        "split len {} head {h}: {a} vs {b}",
                        n + row
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "timing only"]
fn nano_mqa_split_timing() -> Result<()> {
    let ctx = MetalContext::new()?;
    let median = |mut xs: Vec<f64>| -> f64 {
        xs.sort_by(|a, b| a.total_cmp(b));
        xs[xs.len() / 2]
    };
    let f = |x: &[f32]| Tensor::from_f32(&ctx, x, &[x.len()]);
    let query = f(&vec![0.01f32; 4096])?;
    let keys = f(&vec![0.01f32; 2048 * 256])?;
    let values = f(&vec![0.01f32; 2048 * 256])?;
    let selected = Tensor::zeros(&ctx, &[2048], DType::U32)?;
    let out = f32s(&ctx, 4096)?;
    let partial = f32s(&ctx, 16 * MQA_SPLITS * 258)?;
    for n in [256usize, 1024, 2048] {
        let build = |split: bool| -> Result<ComputePass<'_>> {
            let g = Graph { split: None, rows: 1, ctx: &ctx, pass: ctx.begin()? };
            if split {
                g.dispatch(
                    "nano_mqa_split",
                    &[&query, &keys, &values, &selected, &partial],
                    &[n, 0, MQA_SPLITS],
                    (16, MQA_SPLITS, 1),
                    256,
                )?;
                g.pass.memory_barrier()?;
                g.dispatch(
                    "nano_mqa_combine",
                    &[&partial, &out],
                    &[MQA_SPLITS, 0],
                    (16, 1, 1),
                    256,
                )?;
            } else {
                g.dispatch(
                    "nano_mqa",
                    &[&query, &keys, &values, &selected, &out],
                    &[n],
                    (16, 1, 1),
                    256,
                )?;
            }
            Ok(g.pass)
        };
        build(false)?.commit_wait()?;
        build(true)?.commit_wait()?;
        let mut samples = [Vec::new(), Vec::new()];
        for _ in 0..5 {
            for &s in &[false, true, true, false] {
                let t0 = std::time::Instant::now();
                build(s)?.commit_wait()?;
                samples[s as usize].push(t0.elapsed().as_secs_f64() * 1e6);
            }
        }
        let (single, split) = (median(samples[0].clone()), median(samples[1].clone()));
        eprintln!(
            "nano_mqa len {n} | single {single:7.1} us | split-K {split:7.1} us ({:.3}x)",
            single / split
        );
    }
    Ok(())
}

#[test]
fn nano_gdp_projection_boundaries() -> Result<()> {
    let ctx = MetalContext::new()?;
    let widths = [3072usize, 9216, 4608, 1536, 72, 24];
    // Integer multiples of powers of two keep the reference dot exact.
    // Distinct weights exercise both sides of each projection boundary.
    let inputs: Vec<_> =
        (0..5 * 3072).map(|i| ((i * 37 % 541) as f32 - 270.) / 256.).collect();
    let x = Tensor::from_f32(&ctx, &inputs, &[5, 3072])?;
    let mut weights = Vec::new();
    let mut outputs = Vec::new();
    let mut reference = Vec::new();
    for (i, &n) in widths.iter().enumerate() {
        let w: Vec<_> = (0..n * 3072)
            .map(|j| (((i * 43 + j * 17) % 31) as f32 - 15.) / 16.)
            .collect();
        reference.push(crate::cpu_ref::gemm_nt(&inputs, &w, 5, 3072, n));
        weights.push(Tensor::from_f32_as_bf16(&ctx, &w, &[n, 3072])?);
        outputs.push(f32s(&ctx, 5 * n)?);
    }
    let mut args = vec![&x];
    args.extend(&weights);
    args.extend(&outputs);
    let names =
        ["nano_gdp_proj1", "nano_gdp_proj2", "nano_gdp_proj3", "nano_gdp_proj4"];
    let groups = (widths.iter().sum::<usize>() / 4, 1, 1);
    for rows in 1..=5 {
        let g = Graph { split: None, rows, ctx: &ctx, pass: ctx.begin()? };
        if let Some(name) = names.get(rows - 1) {
            g.dispatch(name, &args, &[], groups, 128)?;
        } else {
            for (w, dst) in weights.iter().zip(&outputs) {
                g.linear(w, &x, dst, false)?;
            }
        }
        g.pass.commit_wait()?;
        for (i, &n) in widths.iter().enumerate() {
            assert_eq!(outputs[i].to_f32()?[..rows * n], reference[i][..rows * n]);
        }
    }

    // Non-dyadic inputs expose a changed reduction order even when the
    // generated tokens agree. Compare every bit with the separate shaders.
    let values: Vec<_> = inputs.iter().map(|v| v / 173.).collect();
    x.write_bytes(bytemuck::cast_slice(&values))?;
    let separate: Vec<_> =
        widths.iter().map(|&n| f32s(&ctx, 4 * n)).collect::<Result<_>>()?;
    for (r, name) in names.into_iter().enumerate() {
        let rows = r + 1;
        let g = Graph { split: None, rows, ctx: &ctx, pass: ctx.begin()? };
        g.dispatch(name, &args, &[], groups, 128)?;
        for (w, dst) in weights.iter().zip(&separate) {
            g.linear(w, &x, dst, false)?;
        }
        g.pass.commit_wait()?;
        for (i, &n) in widths.iter().enumerate() {
            let bytes = rows * n * 4;
            assert!(
                outputs[i].contents()[..bytes] == separate[i].contents()[..bytes],
                "GDP projection {i} changed at {rows} rows"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires resident LILY_MISTRAL5_DIR"]
fn nano_overlap_matches_serial_target() -> Result<()> {
    let ctx = MetalContext::new()?;
    let dir = std::env::var("LILY_MISTRAL5_DIR")?;
    let mut model = Nano::load(&ctx, Path::new(&dir), &LoadOptions::default())?;
    assert_eq!(model.placement, Placement::Resident);
    // A ring keeps the serial target schedule. Remove all ANE programs so
    // both arms use exactly the same GPU projections.
    model.ane = None;
    let mut prefix = model.new_state(&ctx, 2060)?;
    let mut a = model.new_scratch_with_capacity(&ctx, 2060)?;
    let b = model.new_scratch_with_capacity(&ctx, 2060)?;
    let prompt: Vec<u32> = (0..2060).map(|i| (i * 137 + 1) % 32000).collect();
    for pos in [0, 2047, 2051] {
        let start = prefix.pos;
        if start < pos {
            model.prefill(&ctx, &mut prefix, &mut a, &prompt[start..pos], None)?;
        }
        let saved = prefix.snapshot(&ctx)?;
        for rows in 1..=4 {
            let run = |s: &Scratch, serial: bool| -> Result<_> {
                let mut state = model.new_state(&ctx, pos + rows)?;
                state.copy_prefix_from(&ctx, &prefix, pos)?;
                state.restore(&ctx, &saved)?;
                let token = s.inputs.view(0, &[rows])?;
                token.write_bytes(bytemuck::cast_slice(&prompt[pos..pos + rows]))?;
                let mut ring = PendingRing::new(DEFAULT_PENDING_RING);
                let replay = f32s(&ctx, (rows - 1).max(1) * RECURRENT)?;
                let g = model.target(
                    &ctx,
                    &state,
                    s,
                    &token,
                    (rows > 1).then_some(&replay),
                    serial.then_some(&mut ring),
                )?;
                // The readout consumes the final residual immediately, then
                // the output projection consumes the readout in serial order.
                let logits = f32s(&ctx, rows * VOCAB)?;
                g.read(s, &model.w.readout, &s.x)?;
                g.linear(&model.w.output, &s.x, &logits, false)?;
                g.pass.commit_wait()?;
                Ok((state, replay, logits))
            };
            let (reference, checkpoints, logits) = run(&a, true)?;
            let (actual, replay, output) = run(&b, false)?;
            let equal = |label: &str, x: &Tensor, y: &Tensor| {
                assert!(x.contents() == y.contents(), "{label} at {pos} + {rows}");
            };
            equal("logits", &logits, &output);
            equal("recurrent state", &reference.recurrent, &actual.recurrent);
            if rows > 1 {
                equal("rollback", &checkpoints, &replay);
            }
            for (x, y) in reference.kv.iter().zip(&actual.kv) {
                equal("KV cache", x, y);
            }
        }
    }
    Ok(())
}

#[test]
fn nano_disk_prefix_keeps_only_complete_mtp_pairs() -> Result<()> {
    let ctx = MetalContext::new()?;
    let state = |cap| -> Result<State> {
        let kv = (0..27)
            .map(|i| Tensor::zeros(&ctx, &[cap * KV_WIDTHS[i % 3]], DType::F32))
            .collect::<Result<_>>()?;
        Ok(State {
            pos: 0,
            cap,
            max_cap: cap,
            recurrent: f32s(&ctx, 1)?,
            kv,
            verified: None,
        })
    };
    let mut src = state(11)?;
    src.pos = 9;
    let mut expected = Vec::new();
    for (i, t) in src.kv.iter().enumerate() {
        let data = vec![i as u8 + 1; t.byte_len()];
        t.write_bytes(&data)?;
        let rows = if i >= 24 { 8 } else { 9 };
        expected.extend_from_slice(&data[..rows * KV_WIDTHS[i % 3] * 4]);
    }
    let mut bytes = Vec::new();
    src.write_prefix(9, &mut bytes)?;
    assert_eq!(bytes, expected);
    for n in [0, 1, 3] {
        let mut dst = state(4)?;
        dst.read_prefix(&ctx, 9, n, &mut bytes.as_slice())?;
        for (i, t) in dst.kv.iter().enumerate() {
            let rows = if i >= 24 { n.saturating_sub(1) } else { n };
            let (prefix, rest) = t.contents().split_at(rows * KV_WIDTHS[i % 3] * 4);
            assert!(prefix.iter().all(|&x| x == i as u8 + 1));
            assert!(rest.iter().all(|&x| x == 0));
        }
    }
    let mut dst = state(4)?;
    assert!(dst.read_prefix(&ctx, 9, 1, &mut &bytes[..bytes.len() - 1]).is_err());
    bytes.push(1);
    assert!(dst.read_prefix(&ctx, 9, 1, &mut bytes.as_slice()).is_err());
    Ok(())
}

#[test]
#[ignore = "requires resident LILY_MISTRAL5_DIR"]
fn nano_batch_matches_serial() -> Result<()> {
    use crate::engine::Scheduling;

    let ctx = MetalContext::new()?;
    let dir = std::env::var("LILY_MISTRAL5_DIR")?;
    let model = Nano::load(&ctx, Path::new(&dir), &LoadOptions::default())?;
    // A row crosses 2048 at width four beside an already sparse row.
    // Feed the actual prompts since Nano does not clear unused KV rows.
    rows::tests::compare_prompts(&ctx, &model, [0; 4], [2046, 2083, 95, 254], |s| {
        &s.sampler
    })?;
    if model.prefill_rows >= ane::SCORE_ROWS {
        rows::tests::compare_blocks(&ctx, &model, |s| &s.sampler)?;

        // Fill every checkpoint, including the last one in the tail of
        // the expert or score buffer. Zero synthetic prefixes explicitly
        // so the sparse indexer reads defined keys across its cutover.
        let mut sc = model.new_scratch_with_capacity(&ctx, 2052)?;
        let width = model.max_verify_batch_rows(&sc);
        assert_eq!(width, if model.prefill_rows == ane::MAX_ROWS { 8 } else { 6 });
        let mut states = Vec::new();
        for i in 0..width / 2 {
            let mut state = model.new_state(&ctx, 2052)?;
            for t in &state.kv {
                t.zero_fill();
            }
            state.advance(2047 + i);
            states.push(state);
        }
        let params = SamplingParams::greedy();
        let mut blocks: Vec<_> = states
            .iter_mut()
            .enumerate()
            .map(|(slot, state)| VerifyBlock {
                row: BatchRow {
                    state,
                    slot,
                    token: 1000 + slot as u32,
                    draw: Draw { params: &params, step: 1 },
                },
                drafts: &[42],
            })
            .collect();
        let draws = model.verify_batch(&ctx, &mut sc, &mut blocks)?;
        for (i, b) in blocks.iter_mut().enumerate() {
            let start = 2 * i;
            model.finish_verify_block(
                &ctx,
                &mut sc,
                b,
                start,
                &draws[start..start + 2],
                if i == 0 { 2 } else { 1 },
            )?;
        }
        for b in blocks {
            let mut row = b.row;
            let i = row.slot;
            let saved = row.state.snapshot(&ctx)?;
            row.state.reset()?;
            row.state.advance(2047 + i);
            let next =
                model.decode_rows(&ctx, &mut sc, std::slice::from_mut(&mut row))?;
            assert_eq!(draws[2 * i], next[0]);
            if i == 0 {
                row.token = 42;
                row.draw.step += 1;
                let next =
                    model.decode_rows(&ctx, &mut sc, std::slice::from_mut(&mut row))?;
                assert_eq!(draws[1], next[0]);
            }
            assert_eq!(saved.pos, row.state.pos);
            assert!(saved.recurrent.contents() == row.state.recurrent.contents());
        }
    }
    Ok(())
}

#[test]
fn nano_linear_multirow_matches_r1_bitwise() -> Result<()> {
    let ctx = MetalContext::new()?;
    let sentinel = f32::from_bits(0x7fc0_1234);
    for k in [768usize, 3072, 4096] {
        let inputs: Vec<f32> =
            (0..k).map(|i| (((i * 37 + i / 13) % 541) as f32 - 270.) / 173.).collect();
        let x = Tensor::from_f32(&ctx, &inputs, &[k])?;
        for n in [20usize, 72, 3072, 4096] {
            let weights: Vec<f32> = (0..n * k)
                .map(|i| (((i * 19 + i / 97) % 127) as f32 - 63.) / 19.)
                .collect();
            let w = Tensor::from_f32_as_bf16(&ctx, &weights, &[n, k])?;
            let padded = n + 16;
            for activate in [false, true] {
                let y1 = Tensor::from_f32(&ctx, &vec![sentinel; padded], &[padded])?;
                let y2 = Tensor::from_f32(&ctx, &vec![sentinel; padded], &[padded])?;
                let y4 = Tensor::from_f32(&ctx, &vec![sentinel; padded], &[padded])?;
                let g = Graph { split: None, rows: 1, ctx: &ctx, pass: ctx.begin()? };
                g.dispatch(
                    "nano_linear",
                    &[&w, &x, &y1],
                    &[k, activate as usize, 1],
                    (n.min(131072) / 4, n.div_ceil(131072), 1),
                    128,
                )?;
                g.dispatch(
                    "nano_linear_r2",
                    &[&w, &x, &y2],
                    &[k, activate as usize, n],
                    (n.min(131072).div_ceil(8), n.div_ceil(131072), 1),
                    128,
                )?;
                g.dispatch(
                    "nano_linear_r4",
                    &[&w, &x, &y4],
                    &[k, activate as usize, n],
                    (n.min(131072).div_ceil(16), n.div_ceil(131072), 1),
                    128,
                )?;
                g.pass.commit_wait()?;
                let r1 = y1.to_f32()?;
                for (label, got) in [("r2", y2.to_f32()?), ("r4", y4.to_f32()?)] {
                    for i in 0..n {
                        assert_eq!(
                            got[i].to_bits(),
                            r1[i].to_bits(),
                            "nano_linear_{label} mismatch k={k} n={n} act={activate} row={i}"
                        );
                    }
                    for (i, &val) in got.iter().enumerate().take(padded).skip(n) {
                        assert_eq!(
                            val.to_bits(),
                            sentinel.to_bits(),
                            "nano_linear_{label} overwrote sentinel k={k} n={n} act={activate} idx={i}"
                        );
                    }
                }
            }
        }
    }
    // Exercise the multi-row grid-Y path (`n = 262_144`, the real vocab width).
    {
        let (k, n) = (32usize, 262_144usize);
        let inputs: Vec<f32> =
            (0..k).map(|i| (((i * 37 + i / 13) % 541) as f32 - 270.) / 173.).collect();
        let x = Tensor::from_f32(&ctx, &inputs, &[k])?;
        let weights: Vec<f32> = (0..n * k)
            .map(|i| (((i * 19 + i / 97) % 127) as f32 - 63.) / 19.)
            .collect();
        let w = Tensor::from_f32_as_bf16(&ctx, &weights, &[n, k])?;
        let padded = n + 16;
        let y1 = Tensor::from_f32(&ctx, &vec![sentinel; padded], &[padded])?;
        let y2 = Tensor::from_f32(&ctx, &vec![sentinel; padded], &[padded])?;
        let y4 = Tensor::from_f32(&ctx, &vec![sentinel; padded], &[padded])?;
        let g = Graph { split: None, rows: 1, ctx: &ctx, pass: ctx.begin()? };
        g.dispatch(
            "nano_linear",
            &[&w, &x, &y1],
            &[k, 0, 1],
            (n.min(131072) / 4, n.div_ceil(131072), 1),
            128,
        )?;
        g.dispatch(
            "nano_linear_r2",
            &[&w, &x, &y2],
            &[k, 0, n],
            (n.min(131072).div_ceil(8), n.div_ceil(131072), 1),
            128,
        )?;
        g.dispatch(
            "nano_linear_r4",
            &[&w, &x, &y4],
            &[k, 0, n],
            (n.min(131072).div_ceil(16), n.div_ceil(131072), 1),
            128,
        )?;
        g.pass.commit_wait()?;
        let r1 = y1.to_f32()?;
        for (label, got) in [("r2", y2.to_f32()?), ("r4", y4.to_f32()?)] {
            for i in 0..n {
                assert_eq!(
                    got[i].to_bits(),
                    r1[i].to_bits(),
                    "nano_linear_{label} grid-Y mismatch row={i}"
                );
            }
            for (i, &val) in got.iter().enumerate().take(padded).skip(n) {
                assert_eq!(
                    val.to_bits(),
                    sentinel.to_bits(),
                    "nano_linear_{label} grid-Y overwrote sentinel idx={i}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn nano_gdp_proj1_multirow_matches_r1_bitwise() -> Result<()> {
    let ctx = MetalContext::new()?;
    let widths = [3072usize, 9216, 4608, 1536, 72, 24];
    let inputs: Vec<f32> =
        (0..3072).map(|i| (((i * 37 + i / 11) % 541) as f32 - 270.) / 173.).collect();
    let x = Tensor::from_f32(&ctx, &inputs, &[3072])?;
    let mut weights = Vec::new();
    let mut ref_out = Vec::new();
    let mut out_r2 = Vec::new();
    let mut out_r4 = Vec::new();
    for (i, &n) in widths.iter().enumerate() {
        let w: Vec<f32> = (0..n * 3072)
            .map(|j| (((i * 43 + j * 17) % 127) as f32 - 63.) / 19.)
            .collect();
        weights.push(Tensor::from_f32_as_bf16(&ctx, &w, &[n, 3072])?);
        ref_out.push(f32s(&ctx, n)?);
        out_r2.push(f32s(&ctx, n)?);
        out_r4.push(f32s(&ctx, n)?);
    }
    let total: usize = widths.iter().sum();
    let mut args1 = vec![&x];
    args1.extend(&weights);
    args1.extend(&ref_out);
    let mut args2 = vec![&x];
    args2.extend(&weights);
    args2.extend(&out_r2);
    let mut args4 = vec![&x];
    args4.extend(&weights);
    args4.extend(&out_r4);
    let g = Graph { split: None, rows: 1, ctx: &ctx, pass: ctx.begin()? };
    g.dispatch("nano_gdp_proj1", &args1, &[], (total / 4, 1, 1), 128)?;
    g.dispatch("nano_gdp_proj1_r2", &args2, &[], (total / 8, 1, 1), 128)?;
    g.dispatch("nano_gdp_proj1_r4", &args4, &[], (total / 16, 1, 1), 128)?;
    g.pass.commit_wait()?;
    for (part, &n) in widths.iter().enumerate() {
        let r1 = ref_out[part].to_f32()?;
        for (label, got) in
            [("r2", out_r2[part].to_f32()?), ("r4", out_r4[part].to_f32()?)]
        {
            for i in 0..n {
                assert_eq!(
                    got[i].to_bits(),
                    r1[i].to_bits(),
                    "nano_gdp_proj1_{label} mismatch part={part} row={i}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn nano_expert_multirow_matches_r1_bitwise() -> Result<()> {
    let ctx = MetalContext::new()?;
    let experts = 2usize;
    let slots = 10usize;
    let ids: Vec<u32> = vec![0, 1, 1, 0, 1, 0, 0, 1, 1, 0];
    let idx =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[slots], DType::U32)?;
    for (k, n) in [(768usize, 4096usize), (4096, 768)] {
        let bytes: Vec<u8> =
            (0..experts * n * k / 2).map(|i| (i * 29 + i / 137) as u8).collect();
        let exps: Vec<u8> =
            (0..experts * n * k / 32).map(|i| 123 + (i % 6) as u8).collect();
        let x_len = if k == 768 { k } else { slots * k };
        let values: Vec<f32> = (0..x_len)
            .map(|i| (((i * 13 + i / 71) % 251) as f32 - 125.) / 417.)
            .collect();
        let w = Tensor::from_bytes(&ctx, &bytes, &[bytes.len()], DType::I8)?;
        let scales = Tensor::from_bytes(&ctx, &exps, &[exps.len()], DType::I8)?;
        let x = Tensor::from_f32(&ctx, &values, &[x_len])?;
        let y1 = f32s(&ctx, slots * n)?;
        let y2 = f32s(&ctx, slots * n)?;
        let y4 = f32s(&ctx, slots * n)?;
        let g = Graph { split: None, rows: 1, ctx: &ctx, pass: ctx.begin()? };
        g.run("nano_expert", &[&w, &scales, &idx, &x, &y1], &[k], (n / 4, slots), 128)?;
        g.run(
            "nano_expert_r2",
            &[&w, &scales, &idx, &x, &y2],
            &[k],
            (n / 8, slots),
            128,
        )?;
        g.run(
            "nano_expert_r4",
            &[&w, &scales, &idx, &x, &y4],
            &[k],
            (n / 16, slots),
            128,
        )?;
        g.pass.commit_wait()?;
        let r1 = y1.to_f32()?;
        for (label, got) in [("r2", y2.to_f32()?), ("r4", y4.to_f32()?)] {
            for i in 0..slots * n {
                assert_eq!(
                    got[i].to_bits(),
                    r1[i].to_bits(),
                    "nano_expert_{label} mismatch k={k} n={n} idx={i}"
                );
            }
        }
        // Check r1 (hence r2 and r4) against the CPU MXFP4 reference.
        let mut rows: Vec<usize> = (0..n).step_by(61).collect();
        rows.extend([1, 2, 3, 4, 7, 15, 16, n - 4, n - 3, n - 2, n - 1]);
        rows.sort_unstable();
        rows.dedup();
        for (slot, &expert) in ids.iter().enumerate() {
            let x_off = if k == 768 { 0 } else { slot * k };
            for &row in &rows {
                let w_off = (expert as usize * n + row) * k;
                let dot = crate::cpu_ref::nano_mxfp4_dot(
                    &values[x_off..x_off + k],
                    &bytes[w_off / 2..],
                    &exps[w_off / 32..],
                );
                let expected = if k == 768 {
                    (16. * (dot.max(0.) / 16.).tanh()).powi(2)
                } else {
                    dot
                };
                let got = r1[slot * n + row];
                assert!(
                    (got - expected).abs() < 1e-4 * (1. + expected.abs()),
                    "nano_expert CPU ref mismatch k={k} slot={slot} row={row}: {got} vs {expected}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "timing only"]
fn nano_decode_multirow_timing() -> Result<()> {
    let ctx = MetalContext::new()?;
    let median = |mut xs: Vec<f64>| -> f64 {
        xs.sort_by(|a, b| a.total_cmp(b));
        xs[xs.len() / 2]
    };
    let min_bytes = 256usize << 20;
    let rounds = 4usize;
    let report = |label: &str, bytes_per_call: f64, samples: [Vec<f64>; 3]| {
        let m = [
            median(samples[0].clone()),
            median(samples[1].clone()),
            median(samples[2].clone()),
        ];
        eprintln!(
            "{label:24} | r1 {:7.1} us ({:6.1} GB/s) | r2 {:7.1} us ({:.3}x, {:6.1} GB/s) | r4 {:7.1} us ({:.3}x, {:6.1} GB/s)",
            m[0],
            bytes_per_call / (m[0] * 1e-6) / 1e9,
            m[1],
            m[0] / m[1],
            bytes_per_call / (m[1] * 1e-6) / 1e9,
            m[2],
            m[0] / m[2],
            bytes_per_call / (m[2] * 1e-6) / 1e9,
        );
    };
    // Interleaved ABBA schedule across r1, r2, r4.
    fn run_bench<'c>(
        rounds: usize,
        build_pass: impl Fn(usize) -> Result<ComputePass<'c>>,
    ) -> Result<[Vec<f64>; 3]> {
        for r in 0..3 {
            build_pass(r)?.commit_wait()?;
        }
        let mut out: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let order = [0usize, 1, 2, 2, 1, 0];
        for _ in 0..rounds {
            for &r in &order {
                let pass = build_pass(r)?;
                let t0 = std::time::Instant::now();
                pass.commit_wait()?;
                out[r].push(t0.elapsed().as_secs_f64() * 1e6);
            }
        }
        Ok(out)
    }

    // 1. nano_linear
    for (n, k) in [(3072usize, 3072usize), (12288, 3072), (131072, 3072)] {
        let w_bytes = n * k * 2;
        let copies = min_bytes.div_ceil(w_bytes).max(1);
        let ws: Vec<Tensor> = (0..copies)
            .map(|c| {
                Tensor::from_bytes(
                    &ctx,
                    &vec![((c * 17 + 5) & 0x3f) as u8; w_bytes],
                    &[n, k],
                    DType::BF16,
                )
            })
            .collect::<Result<_>>()?;
        let x = Tensor::from_f32(&ctx, &vec![0.01f32; k], &[k])?;
        let y = f32s(&ctx, n)?;
        let kernels = ["nano_linear", "nano_linear_r2", "nano_linear_r4"];
        let r_vals = [1usize, 2, 4];
        let samples = run_bench(rounds, |ri| {
            let g = Graph { split: None, rows: 1, ctx: &ctx, pass: ctx.begin()? };
            let r = r_vals[ri];
            let param5 = if r == 1 { 1 } else { n };
            let gx = n.min(131072).div_ceil(4 * r);
            let gy = n.div_ceil(131072);
            for w in &ws {
                g.dispatch(
                    kernels[ri],
                    &[w, &x, &y],
                    &[k, 0, param5],
                    (gx, gy, 1),
                    128,
                )?;
            }
            Ok(g.pass)
        })?;
        let per_call: [Vec<f64>; 3] = [
            samples[0].iter().map(|t| t / copies as f64).collect(),
            samples[1].iter().map(|t| t / copies as f64).collect(),
            samples[2].iter().map(|t| t / copies as f64).collect(),
        ];
        report(&format!("linear {n}x{k} x{copies}"), w_bytes as f64, per_call);
    }

    // 2. nano_gdp_proj1
    {
        let widths = [3072usize, 9216, 4608, 1536, 72, 24];
        let total: usize = widths.iter().sum();
        let copy_bytes: usize = widths.iter().map(|&n| n * 3072 * 2).sum();
        let copies = min_bytes.div_ceil(copy_bytes).max(1);
        let sets: Vec<Vec<Tensor>> = (0..copies)
            .map(|c| {
                widths
                    .iter()
                    .enumerate()
                    .map(|(p, &n)| {
                        Tensor::from_bytes(
                            &ctx,
                            &vec![((c * 23 + p * 7 + 3) & 0x3f) as u8; n * 3072 * 2],
                            &[n, 3072],
                            DType::BF16,
                        )
                    })
                    .collect::<Result<_>>()
            })
            .collect::<Result<_>>()?;
        let x = Tensor::from_f32(&ctx, &vec![0.01f32; 3072], &[3072])?;
        let outs: Vec<Tensor> =
            widths.iter().map(|&n| f32s(&ctx, n)).collect::<Result<_>>()?;
        let kernels = ["nano_gdp_proj1", "nano_gdp_proj1_r2", "nano_gdp_proj1_r4"];
        let r_vals = [1usize, 2, 4];
        let samples = run_bench(rounds, |ri| {
            let g = Graph { split: None, rows: 1, ctx: &ctx, pass: ctx.begin()? };
            let gx = total / (4 * r_vals[ri]);
            for ws in &sets {
                let mut args = vec![&x];
                args.extend(ws);
                args.extend(&outs);
                g.dispatch(kernels[ri], &args, &[], (gx, 1, 1), 128)?;
            }
            Ok(g.pass)
        })?;
        let per_call: [Vec<f64>; 3] = [
            samples[0].iter().map(|t| t / copies as f64).collect(),
            samples[1].iter().map(|t| t / copies as f64).collect(),
            samples[2].iter().map(|t| t / copies as f64).collect(),
        ];
        report(&format!("gdp_proj1 18528x3072 x{copies}"), copy_bytes as f64, per_call);
    }

    // 3. nano_expert (10 experts/call over >= 256 MiB weight bank)
    for (label, k, n) in [
        ("expert_up 768->4096", 768usize, 4096usize),
        ("expert_dn 4096->768", 4096, 768),
    ] {
        let slots = 10usize;
        let w_per_exp = n * k / 2;
        let s_per_exp = n * k / 32;
        let experts = min_bytes.div_ceil(w_per_exp).next_multiple_of(slots);
        let calls = experts / slots;
        // Tile a prime-length varied byte pattern so every subgroup lane sees
        // realistic shared-memory LUT bank traffic instead of a broadcast hit.
        let pat: Vec<u8> = (0..4099usize).map(|i| (i * 29 + i / 137) as u8).collect();
        let mut w_raw = vec![0u8; experts * w_per_exp];
        for chunk in w_raw.chunks_mut(pat.len()) {
            chunk.copy_from_slice(&pat[..chunk.len()]);
        }
        let w = Tensor::from_bytes(&ctx, &w_raw, &[w_raw.len()], DType::I8)?;
        let sc = Tensor::from_bytes(
            &ctx,
            &vec![126u8; experts * s_per_exp],
            &[experts * s_per_exp],
            DType::I8,
        )?;
        let id_bufs: Vec<Tensor> = (0..calls)
            .map(|c| {
                let ids: Vec<u32> =
                    (0..slots).map(|s| (c * slots + s) as u32).collect();
                Tensor::from_bytes(
                    &ctx,
                    bytemuck::cast_slice(&ids),
                    &[slots],
                    DType::U32,
                )
            })
            .collect::<Result<_>>()?;
        let x_len = if k == 768 { k } else { slots * k };
        let x = Tensor::from_f32(&ctx, &vec![0.01f32; x_len], &[x_len])?;
        let y = f32s(&ctx, slots * n)?;
        let kernels = ["nano_expert", "nano_expert_r2", "nano_expert_r4"];
        let r_vals = [1usize, 2, 4];
        let samples = run_bench(rounds, |ri| {
            let g = Graph { split: None, rows: 1, ctx: &ctx, pass: ctx.begin()? };
            let gx = n / (4 * r_vals[ri]);
            for ids in &id_bufs {
                g.run(kernels[ri], &[&w, &sc, ids, &x, &y], &[k], (gx, slots), 128)?;
            }
            Ok(g.pass)
        })?;
        let bytes_per_call = (slots * (w_per_exp + s_per_exp)) as f64;
        let per_call: [Vec<f64>; 3] = [
            samples[0].iter().map(|t| t / calls as f64).collect(),
            samples[1].iter().map(|t| t / calls as f64).collect(),
            samples[2].iter().map(|t| t / calls as f64).collect(),
        ];
        report(&format!("{label} x{calls}"), bytes_per_call, per_call);
    }
    Ok(())
}

#[test]
fn nano_mx_fast_matches_baseline_bitwise() -> Result<()> {
    // Exhaustive CPU proof that the shared-memory E2M1 -> BF16 pair LUT formula
    // matches baseline unpack8() bit-for-bit across all 256 bytes and all 251
    // fast-path exponents (2..=252).
    let unpack_byte_ref = |b: u32, e: u32| -> u32 {
        let v = (b & 15) | ((b & 240) << 12);
        let mut mag = v & 0x7_0007;
        let nonzero = ((mag + 0x7_0007) & 0x8_0008) >> 3;
        let normal = ((mag & 0x6_0006) + 0x6_0006) & 0x8_0008;
        mag &= (normal >> 3) * 7;
        let bits = if e == 1 {
            (mag << 6).wrapping_add((nonzero - (normal >> 3)) << 6)
        } else {
            e.wrapping_sub(1)
                .wrapping_mul(128)
                .wrapping_mul(nonzero)
                .wrapping_add(mag << 6)
        };
        (if e == 0 { 0 } else { bits }) | ((v & 0x8_0008) << 12)
    };
    let lut_base = |b: u32| -> u32 {
        let (lo, hi) = (b & 15, b >> 4);
        let (mlo, mhi) = (lo & 7, hi & 7);
        let (slo, shi) = ((lo & 8) << 12, (hi & 8) << 12);
        let blo = slo | if mlo >= 2 { mlo << 6 } else { 0 };
        let bhi = shi | if mhi >= 2 { mhi << 6 } else { 0 };
        blo | (bhi << 16)
    };
    let lut_nz = |b: u32| -> u32 {
        let nlo = if (b & 7) != 0 { 0x0080 } else { 0 };
        let nhi = if ((b >> 4) & 7) != 0 { 0x0080_0000 } else { 0 };
        nlo | nhi
    };
    for b in 0u32..256 {
        let (base, nz) = (lut_base(b), lut_nz(b));
        for e in 2u32..=252 {
            let got = base.wrapping_add((e - 1).wrapping_mul(nz));
            let want = unpack_byte_ref(b, e);
            assert_eq!(got, want, "LUT mismatch for byte {b:#04x}, e={e}");
        }
    }

    let ctx = MetalContext::new()?;
    if !ctx.matrix_units() || ctx.max_workgroup_shared_memory() < 24 * 1024 {
        return Ok(());
    }
    let rows = 16usize;
    let slots = rows * 10;
    // Deliberately create partial tiles (experts with 1, 7, 15, 16, 17, 33
    // slots) so slots contains 0xffffffffu padding and tiles exceeds active_tiles.
    let ids: Vec<u32> = (0..slots)
        .map(|i| match i {
            0 => 0,
            1..=7 => 1,
            8..=22 => 2,
            23..=38 => 3,
            39..=55 => 4,
            56..=88 => 5,
            _ => 6,
        })
        .collect();
    let experts = 7usize;
    let idx =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[slots], DType::U32)?;
    let w_per_exp = 768 * 4096 / 2;
    let s_per_exp = w_per_exp / 16;
    let bytes: Vec<u8> = (0..experts * w_per_exp)
        .map(|i| ((i * 37 + i / 131 + (i >> 9)) & 255) as u8)
        .collect();
    let weights = Tensor::from_bytes(&ctx, &bytes, &[bytes.len()], DType::I8)?;
    let input_up: Vec<f32> =
        (0..rows * 768).map(|i| ((i * 17 + i / 7) % 59) as f32 / 351. - 0.08).collect();
    let input_dn: Vec<f32> = (0..slots * 4096)
        .map(|i| ((i * 23 + i / 11) % 61) as f32 / 401. - 0.075)
        .collect();
    let latent = Tensor::from_f32(&ctx, &input_up, &[input_up.len()])?;
    let mid_in = Tensor::from_f32(&ctx, &input_dn, &[input_dn.len()])?;
    let split = f32s(&ctx, slots * 4096)?;
    // Launch extra tiles past active_tiles to test the WG-uniform early return.
    let tiles = slots.min(512 + slots.saturating_sub(512) / 16);
    let groups = Tensor::zeros(&ctx, &[4 + 20 * tiles], DType::U32)?;
    const FINITE_FALLBACK_EXPS: [u8; 5] = [0, 1, 2, 126, 127];
    const EDGE_EXPS: [u8; 10] = [0, 1, 2, 126, 127, 251, 252, 253, 254, 255];

    for (label, k, n, in_buf, in_rows, gx_base, gx_fast) in [
        ("up", 768usize, 4096usize, &latent, rows, 64usize, 16usize),
        ("down", 4096, 768, &mid_in, slots, 12, 3),
    ] {
        let blocks_per_col = k / 32;
        for mode in ["normal", "fallback_finite", "edge_per_col"] {
            let scales: Vec<u8> = (0..experts * s_per_exp)
                .map(|i| match mode {
                    "normal" => 119 + (i % 14) as u8,
                    "fallback_finite" => {
                        FINITE_FALLBACK_EXPS[i % FINITE_FALLBACK_EXPS.len()]
                    }
                    _ => EDGE_EXPS[(i / blocks_per_col) % EDGE_EXPS.len()],
                })
                .collect();
            let exps = Tensor::from_bytes(&ctx, &scales, &[scales.len()], DType::I8)?;
            let sentinel = vec![0x7fc0_1234u32; slots * n];
            let out_base = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sentinel),
                &[slots * n],
                DType::F32,
            )?;
            let out_fast = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sentinel),
                &[slots * n],
                DType::F32,
            )?;
            let g = Graph { split: None, rows, ctx: &ctx, pass: ctx.begin()? };
            g.dispatch("nano_group16", &[&idx, &groups], &[slots], (1, 1, 1), 256)?;
            g.split_input(in_buf, &split, in_rows * k)?;
            g.dispatch(
                "nano_mx",
                &[&weights, &exps, &groups, &split, &out_base],
                &[k, in_rows],
                (gx_base, tiles, 1),
                32,
            )?;
            g.dispatch(
                "nano_mx_fast",
                &[&weights, &exps, &groups, &split, &out_fast],
                &[k, in_rows],
                (gx_fast, tiles, 1),
                128,
            )?;
            g.pass.commit_wait()?;
            let a = out_base.to_f32()?;
            let b = out_fast.to_f32()?;
            let mut changed = 0usize;
            let mut finite = 0usize;
            let mut nonzero = 0usize;
            for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "{mode}/{label} mismatch at {i}: base={:#010x} fast={:#010x}",
                    x.to_bits(),
                    y.to_bits()
                );
                if x.to_bits() != 0x7fc0_1234 {
                    changed += 1;
                }
                if x.is_finite() {
                    finite += 1;
                    if *x != 0.0 {
                        nonzero += 1;
                    }
                }
            }
            assert_eq!(changed, slots * n, "{mode}/{label} left sentinel unwritten");
            if mode == "edge_per_col" {
                assert!(
                    finite >= slots * n / 2 && nonzero > 0,
                    "{mode}/{label} expected finite non-zero columns (finite={finite}, nonzero={nonzero})"
                );
            } else {
                assert_eq!(finite, slots * n, "{mode}/{label} had non-finite outputs");
                assert!(nonzero > 0, "{mode}/{label} produced all zeros");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "timing only"]
fn nano_mx_prefill_timing() -> Result<()> {
    let ctx = MetalContext::new()?;
    if !ctx.matrix_units() || ctx.max_workgroup_shared_memory() < 24 * 1024 {
        return Ok(());
    }
    let rows = 1024usize;
    let slots = rows * 10;
    let experts = 512usize;
    // Construct 10240 slots across 512 experts with 640 active tiles:
    // 128 experts x 32 slots (256 tiles) + 384 experts x 16 slots (384 tiles).
    let mut ids = Vec::with_capacity(slots);
    for e in 0..128u32 {
        ids.extend(std::iter::repeat_n(e, 32));
    }
    for e in 128..512u32 {
        ids.extend(std::iter::repeat_n(e, 16));
    }
    assert_eq!(ids.len(), slots);
    let idx =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[slots], DType::U32)?;
    let w_per_exp = 768 * 4096 / 2;
    let s_per_exp = w_per_exp / 16;
    // 768 MiB MXFP4 bank (>= 256 MiB) with varied byte values across 0..255.
    let pat: Vec<u8> = (0..4099usize).map(|i| (i * 29 + i / 137) as u8).collect();
    let mut w_raw = vec![0u8; experts * w_per_exp];
    for chunk in w_raw.chunks_mut(pat.len()) {
        chunk.copy_from_slice(&pat[..chunk.len()]);
    }
    let scales: Vec<u8> =
        (0..experts * s_per_exp).map(|i| 119 + (i % 12) as u8).collect();
    let weights = Tensor::from_bytes(&ctx, &w_raw, &[w_raw.len()], DType::I8)?;
    let exps = Tensor::from_bytes(&ctx, &scales, &[scales.len()], DType::I8)?;
    let tiles = slots.min(512 + slots.saturating_sub(512) / 16);
    let groups = Tensor::zeros(&ctx, &[4 + 20 * tiles], DType::U32)?;
    let split = f32s(&ctx, slots * 4096)?;
    let latent = Tensor::from_f32(&ctx, &vec![0.01f32; rows * 768], &[rows * 768])?;
    let mid = f32s(&ctx, slots * 4096)?;
    let expert = f32s(&ctx, slots * 768)?;

    // Build the group16 table and split inputs once before timing kernels.
    {
        let g = Graph { split: None, rows, ctx: &ctx, pass: ctx.begin()? };
        g.dispatch("nano_group16", &[&idx, &groups], &[slots], (1, 1, 1), 256)?;
        g.split_input(&latent, &split, rows * 768)?;
        g.pass.commit_wait()?;
    }
    let median = |mut xs: Vec<f64>| -> f64 {
        xs.sort_by(|a, b| a.total_cmp(b));
        xs[xs.len() / 2]
    };
    let rounds = 5usize;
    let order = [0usize, 1, 1, 0];
    let bytes_bank = (experts * (w_per_exp + s_per_exp)) as f64;
    let mut totals = [vec![0.0f64; rounds * 2], vec![0.0f64; rounds * 2]];

    for (label, k, in_rows, dst, gx_base, gx_fast) in [
        ("nano_mx up   768->4096", 768usize, rows, &mid, 64usize, 16usize),
        ("nano_mx down 4096->768", 4096, slots, &expert, 12, 3),
    ] {
        if k == 4096 {
            let g = Graph { split: None, rows, ctx: &ctx, pass: ctx.begin()? };
            g.split_input(&mid, &split, slots * 4096)?;
            g.pass.commit_wait()?;
        }
        let dispatch = |ri: usize| -> Result<ComputePass<'_>> {
            let g = Graph { split: None, rows, ctx: &ctx, pass: ctx.begin()? };
            let (name, gx, tg) = if ri == 0 {
                ("nano_mx", gx_base, 32)
            } else {
                ("nano_mx_fast", gx_fast, 128)
            };
            g.dispatch(
                name,
                &[&weights, &exps, &groups, &split, dst],
                &[k, in_rows],
                (gx, tiles, 1),
                tg,
            )?;
            Ok(g.pass)
        };
        for ri in 0..2 {
            dispatch(ri)?.commit_wait()?;
        }
        let mut samples = [Vec::new(), Vec::new()];
        for _ in 0..rounds {
            for &ri in &order {
                let pass = dispatch(ri)?;
                let t0 = std::time::Instant::now();
                pass.commit_wait()?;
                samples[ri].push(t0.elapsed().as_secs_f64() * 1e6);
            }
        }
        for ri in 0..2 {
            for (i, &t) in samples[ri].iter().enumerate() {
                totals[ri][i] += t;
            }
        }
        let [s0, s1] = samples;
        let m0 = median(s0);
        let m1 = median(s1);
        eprintln!(
            "{label} (640 tiles) | base {m0:7.1} us ({:6.1} GB/s) | fast {m1:7.1} us ({:.3}x, {:6.1} GB/s)",
            bytes_bank / (m0 * 1e-6) / 1e9,
            m0 / m1,
            bytes_bank / (m1 * 1e-6) / 1e9,
        );
    }
    let t0 = median(totals[0].clone());
    let t1 = median(totals[1].clone());
    eprintln!(
        "nano_mx total (up+down)    | base {t0:7.1} us | fast {t1:7.1} us ({:.3}x)",
        t0 / t1
    );
    Ok(())
}

#[test]
fn nano_matrix_r16_matches_matrix_bitwise() -> Result<()> {
    let ctx = MetalContext::new()?;
    if !ctx.matrix_units() {
        return Ok(());
    }
    for (rows, k, n) in [
        (32usize, 768usize, 128usize),
        (33, 768, 128),
        (127, 768, 128),
        (128, 768, 128),
        (256, 3072, 3072),
        (128, 3072, 12288),
        (64, 12288, 3072),
    ] {
        let weight: Vec<f32> =
            (0..n * k).map(|i| ((i * 7 + i / 11) % 51) as f32 / 256. - 0.1).collect();
        let weight = crate::cpu_ref::round_bf16(&weight);
        let w = Tensor::from_f32_as_bf16(&ctx, &weight, &[n, k])?;
        let input: Vec<_> = (0..rows * k)
            .map(|i| ((i * 31 + i / 13) % 73) as f32 / 73. - 0.5)
            .collect();
        let x = Tensor::from_f32(&ctx, &input, &[rows, k])?;
        for activate in [false, true] {
            let y1 = f32s(&ctx, rows * n)?;
            let y2 = f32s(&ctx, rows * n)?;
            let split = f32s(&ctx, rows * k * 2)?;
            let g = Graph {
                split: Some(split.clone()),
                rows,
                ctx: &ctx,
                pass: ctx.begin()?,
            };
            g.split_input(&x, &split, rows * k)?;
            g.dispatch(
                "nano_matrix",
                &[&w, &split, &y1],
                &[k, activate as usize, rows],
                (rows.div_ceil(32), n / 64, 1),
                32,
            )?;
            g.dispatch(
                "nano_matrix_r16",
                &[&w, &split, &y2],
                &[k, activate as usize, rows],
                (rows.div_ceil(16), n / 64, 1),
                32,
            )?;
            g.pass.commit_wait()?;
            let a = y1.to_f32()?;
            let b = y2.to_f32()?;
            for (i, (&u, &v)) in a.iter().zip(&b).enumerate() {
                assert_eq!(
                    u.to_bits(),
                    v.to_bits(),
                    "nano_matrix_r16 mismatch rows={rows} k={k} n={n} act={activate} idx={i}"
                );
            }
            // Spot-check against the CPU reference for the first kernel.
            let expected = crate::cpu_ref::gemm_nt(&input, &weight, rows, k, n);
            for (&got, &want) in a.iter().zip(&expected) {
                let v = if activate {
                    (16. * (want.max(0.) / 16.).tanh()).powi(2)
                } else {
                    want
                };
                assert!(
                    (got - v).abs() < 0.0001,
                    "rows={rows} k={k} n={n}: {got} vs {v}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "timing only"]
fn nano_matrix_r16_timing() -> Result<()> {
    let ctx = MetalContext::new()?;
    if !ctx.matrix_units() {
        return Ok(());
    }
    let stats = |mut xs: Vec<f64>| -> (f64, f64) {
        xs.sort_by(|a, b| a.total_cmp(b));
        (xs[0], xs[xs.len() / 2])
    };
    for (rows, k, n) in [
        (1024usize, 3072usize, 3072usize),
        (1024, 3072, 12288),
        (1024, 12288, 3072),
        (128, 3072, 3072),
        (64, 3072, 3072),
        (256, 3072, 3072),
        (512, 3072, 3072),
    ] {
        // Varied byte pattern so the second dispatch cannot hit a
        // broadcast-cache shortcut; both variants read the same tensors.
        let pat: Vec<u8> = (0..4099usize).map(|i| (i * 29 + i / 137) as u8).collect();
        let mut w_raw = vec![0u8; n * k * 2];
        for chunk in w_raw.chunks_mut(pat.len()) {
            chunk.copy_from_slice(&pat[..chunk.len()]);
        }
        let w = Tensor::from_bytes(&ctx, &w_raw, &[n, k], DType::BF16)?;
        let x = Tensor::from_f32(&ctx, &vec![0.01f32; rows * k], &[rows * k])?;
        let split = f32s(&ctx, rows * k * 2)?;
        let y = f32s(&ctx, rows * n)?;
        {
            let g = Graph {
                split: Some(split.clone()),
                rows,
                ctx: &ctx,
                pass: ctx.begin()?,
            };
            g.split_input(&x, &split, rows * k)?;
            g.pass.commit_wait()?;
        }
        let build = |name: &'static str| -> Result<ComputePass<'_>> {
            let g = Graph {
                split: Some(split.clone()),
                rows,
                ctx: &ctx,
                pass: ctx.begin()?,
            };
            let (gx, gy) = if name == "nano_matrix_r16" {
                (rows.div_ceil(16), n / 64)
            } else {
                (rows.div_ceil(32), n / 64)
            };
            g.dispatch(name, &[&w, &split, &y], &[k, 0, rows], (gx, gy, 1), 32)?;
            Ok(g.pass)
        };
        for name in ["nano_matrix", "nano_matrix_r16"] {
            build(name)?.commit_wait()?;
        }
        // Interleaved, 32 samples per variant, in one process.
        let names = ["nano_matrix", "nano_matrix_r16"];
        let mut samples = [Vec::new(), Vec::new()];
        let order = [0usize, 1, 1, 0];
        for _ in 0..8 {
            for &ri in &order {
                let pass = build(names[ri])?;
                let t0 = std::time::Instant::now();
                pass.commit_wait()?;
                samples[ri].push(t0.elapsed().as_secs_f64() * 1e6);
            }
        }
        let flops = 2.0 * rows as f64 * n as f64 * k as f64;
        let mut line = format!("matrix rows={rows} n={n} k={k}");
        for (i, name) in names.iter().enumerate() {
            let (mn, md) = stats(samples[i].clone());
            line.push_str(&format!(
                " | {name} min {mn:8.1} us med {md:8.1} us ({:6.2} TFLOP/s)",
                flops / (mn * 1e-6) / 1e12
            ));
        }
        eprintln!("{line}");
    }
    Ok(())
}
