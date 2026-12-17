//! Numerical boundaries for the sparse and quantized Nano paths.
use super::*;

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
        let g = Graph { rows: 1, ctx: &ctx, pass: ctx.begin()? };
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
    let g = Graph { rows: 1, ctx: &ctx, pass: ctx.begin()? };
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
    let g = Graph { rows: 1, ctx: &ctx, pass: ctx.begin()? };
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
    let inputs: Vec<f32> =
        (0..ROWS * k).map(|i| (i % 13) as f32 / 32. - 0.25).collect();
    let w = Tensor::from_f32_as_bf16(&ctx, &weights, &[n, k])?;
    let x = Tensor::from_f32(&ctx, &inputs, &[ROWS, k])?;
    for rows in [1, 2, 7, 8] {
        let g = Graph { rows, ctx: &ctx, pass: ctx.begin()? };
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
    let g = Graph { rows: 3, ctx: &ctx, pass: ctx.begin()? };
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
