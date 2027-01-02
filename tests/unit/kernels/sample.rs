use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;

/// Reference sampler: same semantics as the kernel, in plain f32 on the host.
/// Returns the chosen id and the kept candidate ids (sorted by probability).
fn cpu_sample(
    logits: &[f32],
    counts: &[u32],
    p: &SamplingParams,
    step: u32,
) -> (u32, Vec<u32>) {
    let (temperature, k) = p.effective();
    let adjusted: Vec<f32> = logits
        .iter()
        .zip(counts)
        .map(|(&l, &c)| {
            let mut l = l;
            if p.uses_penalties() && c > 0 {
                l = if l > 0.0 {
                    l / p.repetition_penalty
                } else {
                    l * p.repetition_penalty
                };
                l -= p.presence_penalty + p.frequency_penalty * c as f32;
            }
            l / temperature
        })
        .collect();
    let mut order: Vec<usize> = (0..adjusted.len()).collect();
    // Descending by value, ascending by id on ties (the kernel takes the
    // lowest ids among tied threshold keys).
    order.sort_by(|&a, &b| adjusted[b].total_cmp(&adjusted[a]).then(a.cmp(&b)));
    let cands = &order[..k.min(order.len())];
    let top = adjusted[cands[0]];
    let probs: Vec<f32> = cands.iter().map(|&i| (adjusted[i] - top).exp()).collect();
    let total: f32 = probs.iter().sum();
    let mut kept = Vec::new();
    let mut cum = 0.0f32;
    for (rank, (&id, &prob)) in cands.iter().zip(&probs).enumerate() {
        if rank > 0 && !(cum < p.top_p * total && prob >= p.min_p) {
            break;
        }
        cum += prob;
        kept.push((id as u32, cum));
    }
    let target = uniform_for(p.seed, step) * kept.last().unwrap().1;
    let chosen = kept
        .iter()
        .find(|(_, c)| target < *c)
        .map_or(kept.last().unwrap().0, |(id, _)| *id);
    (chosen, kept.into_iter().map(|(id, _)| id).collect())
}

fn run_kernel(
    ctx: &MetalContext,
    logits: &[f32],
    counts: &[u32],
    p: &SamplingParams,
    step: usize,
) -> u32 {
    let v = logits.len();
    let t_logits = Tensor::from_f32(ctx, logits, &[v]).expect("logits");
    let scratch = SamplerScratch::new(ctx, v).expect("scratch");
    scratch.counts.write_bytes(bytemuck::cast_slice(counts)).expect("counts");
    let out = Tensor::zeros(ctx, &[1], DType::U32).expect("out");
    let pass = ctx.begin().expect("pass");
    sample_f32(ctx, &pass, &t_logits, &scratch, p, step, &out).expect("sample");
    pass.commit_wait().expect("run");
    out.to_u32().expect("read")[0]
}

#[test]
fn greedy_matches_argmax_with_lowest_id_on_ties() {
    let ctx = MetalContext::new().expect("metal context");
    let mut logits = vec![0.0f32; 5000];
    logits[1234] = 7.5;
    logits[4321] = 7.5;
    let counts = vec![0u32; logits.len()];
    let got = run_kernel(&ctx, &logits, &counts, &SamplingParams::greedy(), 0);
    assert_eq!(got, 1234);
}

#[test]
fn draws_match_the_cpu_reference() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(7);
    let v = 6007;
    let logits: Vec<f32> = (0..v).map(|_| rng.gen_range(-8.0..8.0)).collect();
    let counts = vec![0u32; v];
    let params = SamplingParams {
        temperature: 0.8,
        top_k: 40,
        top_p: 0.9,
        min_p: 0.02,
        seed: 0xDEAD_BEEF,
        ..SamplingParams::greedy()
    };
    let mut agree = 0;
    let steps = 64;
    for step in 0..steps {
        let got = run_kernel(&ctx, &logits, &counts, &params, step);
        let (want, kept) = cpu_sample(&logits, &counts, &params, step as u32);
        assert!(
            kept.contains(&got),
            "step {step}: {got} outside the kept set {kept:?}"
        );
        if got == want {
            agree += 1;
        }
    }
    // Prefix sums accumulate in a different order on the GPU, so a draw that
    // lands within float noise of a boundary may pick the neighbour.
    assert!(agree >= steps - 2, "only {agree}/{steps} draws matched the reference");
}

#[test]
fn full_vocabulary_top_p_and_seed_replay() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(11);
    // Smaller than the candidate cap: every id is a candidate.
    let v = 700;
    let logits: Vec<f32> = (0..v).map(|_| rng.gen_range(-3.0..3.0)).collect();
    let counts = vec![0u32; v];
    let params = SamplingParams {
        temperature: 1.0,
        top_k: 0,
        top_p: 0.5,
        seed: 99,
        ..SamplingParams::greedy()
    };
    let a = run_kernel(&ctx, &logits, &counts, &params, 3);
    let b = run_kernel(&ctx, &logits, &counts, &params, 3);
    assert_eq!(a, b, "same seed and step must replay");
    let (want, kept) = cpu_sample(&logits, &counts, &params, 3);
    assert!(kept.contains(&a));
    assert!(kept.len() < v, "top_p must truncate");
    let _ = want;
}

#[test]
fn penalties_suppress_repeated_ids_and_update_counts() {
    let ctx = MetalContext::new().expect("metal context");
    let v = 3000;
    let mut logits = vec![0.0f32; v];
    logits[10] = 5.0;
    logits[20] = 4.0;
    let mut counts = vec![0u32; v];
    counts[10] = 3;
    let params = SamplingParams {
        presence_penalty: 0.5,
        frequency_penalty: 0.5,
        repetition_penalty: 1.5,
        ..SamplingParams::greedy()
    };
    // 5.0 / 1.5 - 0.5 - 1.5 = 1.33 < 4.0: the repeated id loses.
    let t_logits = Tensor::from_f32(&ctx, &logits, &[v]).expect("logits");
    let scratch = SamplerScratch::new(&ctx, v).expect("scratch");
    scratch.counts.write_bytes(bytemuck::cast_slice(&counts)).expect("counts");
    let out = Tensor::zeros(&ctx, &[1], DType::U32).expect("out");
    let pass = ctx.begin().expect("pass");
    sample_f32(&ctx, &pass, &t_logits, &scratch, &params, 0, &out).expect("sample");
    pass.commit_wait().expect("run");
    assert_eq!(out.to_u32().expect("read")[0], 20);
    let after = scratch.counts.to_u32().expect("counts");
    assert_eq!(after[20], 1, "the chosen id is counted");
    assert_eq!(after[10], 3);
    let adjusted = scratch.adjusted.to_f32().expect("adjusted");
    assert!((adjusted[10] - (5.0 / 1.5 - 0.5 - 1.5)).abs() < 1e-5);
    assert_eq!(adjusted[20], 4.0);
}

/// A request's penalty counts move between the engine's sampler and a batch
/// slot's whole, and the copy is a copy: the source keeps its counts and
/// later changes to one side do not reach the other.
#[test]
fn penalty_counts_move_between_samplers_whole() {
    let ctx = MetalContext::new().expect("metal context");
    let v = 3000;
    let engine = SamplerScratch::new(&ctx, v).expect("scratch");
    let slot = SamplerScratch::new(&ctx, v).expect("scratch");
    let mut counts = vec![0u32; v];
    counts[7] = 2;
    counts[v - 1] = 5;
    engine.counts.write_bytes(bytemuck::cast_slice(&counts)).expect("counts");
    slot.counts.write_bytes(bytemuck::cast_slice(&vec![9u32; v])).expect("stale");
    slot.copy_counts_from(&engine).expect("copy");
    assert_eq!(slot.counts.to_u32().expect("read"), counts, "stale counts replaced");
    engine.reset_counts();
    assert_eq!(slot.counts.to_u32().expect("read")[v - 1], 5, "an independent copy");
    slot.uncount(7);
    engine.copy_counts_from(&slot).expect("copy back");
    assert_eq!(engine.counts.to_u32().expect("read")[7], 1);
    let other = SamplerScratch::new(&ctx, v + 1).expect("scratch");
    assert!(other.copy_counts_from(&engine).is_err(), "vocabularies must match");
}

/// Kernel time per draw at the real vocabulary size; run with
/// `cargo test --release --lib sampler_timing -- --ignored --nocapture`.
#[test]
#[ignore = "timing only"]
fn sampler_timing() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(3);
    let v = 248_320;
    let logits: Vec<f32> = (0..v).map(|_| rng.gen_range(-10.0..10.0)).collect();
    let t_logits = Tensor::from_f32(&ctx, &logits, &[v]).expect("logits");
    let scratch = SamplerScratch::new(&ctx, v).expect("scratch");
    let out = Tensor::zeros(&ctx, &[1], DType::U32).expect("out");
    for (label, params) in [
        ("greedy", SamplingParams::greedy()),
        (
            "top_k 20",
            SamplingParams {
                temperature: 1.0,
                top_k: 20,
                top_p: 0.95,
                ..SamplingParams::greedy()
            },
        ),
        (
            "top_k 0 (cap)",
            SamplingParams {
                temperature: 1.0,
                top_k: 0,
                top_p: 0.95,
                ..SamplingParams::greedy()
            },
        ),
    ] {
        // Warm the pipeline, then time 50 back-to-back dispatches.
        let pass = ctx.begin().expect("pass");
        sample_f32(&ctx, &pass, &t_logits, &scratch, &params, 0, &out).expect("sample");
        pass.commit_wait().expect("run");
        let n = 50;
        let pass = ctx.begin().expect("pass");
        for step in 0..n {
            sample_f32(&ctx, &pass, &t_logits, &scratch, &params, step, &out)
                .expect("sample");
        }
        let started = std::time::Instant::now();
        pass.commit_wait().expect("run");
        let per = started.elapsed().as_secs_f64() / n as f64;
        eprintln!("{label}: {:.1} us per draw", per * 1e6);
    }
}

/// The kept candidates of the CPU reference with their probabilities
/// normalised over the kept mass, in the kernel's (probability, id) order.
fn cpu_kept(logits: &[f32], p: &SamplingParams) -> Vec<(u32, f32)> {
    let counts = vec![0u32; logits.len()];
    let (_, kept) = cpu_sample(logits, &counts, p, 0);
    let (temperature, _) = p.effective();
    let top = logits[kept[0] as usize] / temperature;
    let w: Vec<f32> =
        kept.iter().map(|&i| (logits[i as usize] / temperature - top).exp()).collect();
    let mass: f32 = w.iter().sum();
    kept.iter().zip(&w).map(|(&id, &x)| (id, x / mass)).collect()
}

/// Speculative sampling on the host: accept `d` on the first uniform with
/// probability p(d) / q(d), otherwise draw from the residual on the second.
fn cpu_spec(p: &[(u32, f32)], q: &[(u32, f32)], d: u32, seed: u64, step: u32) -> u32 {
    let at = |dist: &[(u32, f32)], id: u32| {
        dist.iter().find(|(i, _)| *i == id).map_or(0.0, |(_, x)| *x)
    };
    let (p_d, q_d) = (at(p, d), at(q, d));
    if uniform_for(seed, step) * q_d < p_d {
        return d;
    }
    let r: Vec<f32> = p.iter().map(|(id, x)| (x - at(q, *id)).max(0.0)).collect();
    let total: f32 = r.iter().sum();
    let target = uniform_for(seed, step | 0x8000_0000) * total;
    let mut cum = 0.0;
    for ((id, _), x) in p.iter().zip(&r) {
        cum += x;
        if target < cum {
            return *id;
        }
    }
    p.last().unwrap().0
}

fn draft_and_spec(
    ctx: &MetalContext,
    trunk: &[f32],
    head: &[f32],
    params: &SamplingParams,
    step: usize,
) -> (u32, u32, Vec<(u32, f32)>) {
    let v = trunk.len();
    let t_trunk = Tensor::from_f32(ctx, trunk, &[v]).expect("trunk");
    let t_head = Tensor::from_f32(ctx, head, &[v]).expect("head");
    let scratch = SamplerScratch::new(ctx, v).expect("scratch");
    let dists = DraftDists::new(ctx, 2).expect("dists");
    let dist = dists.slot(1).expect("slot");
    let drafted = Tensor::zeros(ctx, &[1], DType::U32).expect("drafted");
    let out = Tensor::zeros(ctx, &[1], DType::U32).expect("out");
    let pass = ctx.begin().expect("pass");
    let dp = draft_params(params);
    sample_draft_f32(
        ctx,
        &pass,
        &t_head,
        &scratch,
        &dp,
        draft_step(step),
        &drafted,
        &dist,
    )
    .expect("draft");
    sample_spec_f32(
        ctx, &pass, &t_trunk, &scratch, params, step, &dist, &drafted, &out,
    )
    .expect("spec");
    pass.commit_wait().expect("run");
    let n = dist.count.to_u32().expect("n")[0] as usize;
    let ids = dist.ids.to_u32().expect("ids");
    let probs = dist.probs.to_f32().expect("probs");
    let exported = ids[..n].iter().copied().zip(probs[..n].iter().copied()).collect();
    (drafted.to_u32().expect("d")[0], out.to_u32().expect("out")[0], exported)
}

#[test]
fn draft_draw_exports_the_kept_distribution() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(21);
    let v = 5003;
    let head: Vec<f32> = (0..v).map(|_| rng.gen_range(-8.0..8.0)).collect();
    let trunk: Vec<f32> = head.iter().map(|x| x + rng.gen_range(-1.0..1.0)).collect();
    let params = SamplingParams {
        temperature: 1.0,
        top_k: 20,
        top_p: 0.95,
        seed: 5,
        ..SamplingParams::greedy()
    };
    let (d, _, exported) = draft_and_spec(&ctx, &trunk, &head, &params, 4);
    let want = cpu_kept(&head, &draft_params(&params));
    assert_eq!(exported.len(), want.len());
    for ((id, q), (wid, wq)) in exported.iter().zip(&want) {
        assert_eq!(id, wid);
        assert!((q - wq).abs() < 1e-5, "q({id}) = {q}, reference {wq}");
    }
    assert!(
        exported.iter().any(|(id, _)| *id == d),
        "the proposal is drawn from the export"
    );
}

#[test]
fn verify_rows_use_the_next_input_and_keep_the_fresh_draw_counted() -> Result<()> {
    let ctx = MetalContext::new()?;
    let params = SamplingParams {
        seed: 77,
        temperature: 1.0,
        top_k: 2,
        frequency_penalty: 0.5,
        ..SamplingParams::greedy()
    };
    let ids = [3u32, 2, 2];
    let tokens =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[3], DType::U32)?;
    let dists = DraftDists::new(&ctx, 2)?;
    dists.write_point_mass(&ids[1..])?;
    let row = [-10.0, 0.2, 0.0, -10.0];
    let logits = Tensor::from_f32(&ctx, &row.repeat(3), &[3, 4])?;
    let draws = Tensor::zeros(&ctx, &[4], DType::U32)?;
    let sampler = SamplerScratch::new(&ctx, 4)?;
    let pass = ctx.begin_concurrent()?;
    VerifySampling {
        logits: &logits,
        tokens: &tokens,
        draws: &draws,
        sampler: &sampler,
        params: &params,
        step0: 11,
        rows: 3,
        use_spec: true,
        barriers: VerifyBarriers::AfterEachRow,
    }
    .encode(&ctx, &pass, |r| dists.slot(r))?;
    pass.commit_wait()?;
    #[cfg(target_os = "linux")]
    let begun = ctx.passes_begun();
    let (actual, done) = crate::generate::completed_verification(&ctx, &draws, 3)?;
    done.wait()?;
    #[cfg(target_os = "linux")]
    assert_eq!(ctx.passes_begun(), begun, "completion submitted an empty pass");

    // Draw 11 accepts 2. Its penalty makes draw 12 reject the second 2.
    // The final row has no draft distribution and samples 2 again.
    let q = [(2, 1.0)];
    let mut penalized = row;
    penalized[2] -= params.frequency_penalty;
    let expected = [
        cpu_spec(&cpu_kept(&row, &params), &q, 2, params.seed, 11),
        cpu_spec(&cpu_kept(&penalized, &params), &q, 2, params.seed, 12),
        cpu_sample(&row, &[0, 1, 1, 0], &params, 13).0,
    ];
    assert_eq!(expected, [2, 1, 2]);
    assert_eq!(actual, expected);
    assert_eq!(sampler.counts()?, [0, 1, 2, 0]);
    let kept = crate::spec_control::kept_rows(1, actual.len())?;
    sampler.uncount_rejected(&actual, kept);
    assert_eq!(sampler.counts()?, [0, 1, 1, 0]);
    Ok(())
}

#[test]
fn speculative_draw_matches_the_cpu_reference() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(23);
    let v = 4099;
    let head: Vec<f32> = (0..v).map(|_| rng.gen_range(-6.0..6.0)).collect();
    // A trunk that disagrees with the head often enough to exercise both
    // acceptance and the residual draw.
    let trunk: Vec<f32> = head.iter().map(|x| x + rng.gen_range(-2.5..2.5)).collect();
    for (name, params) in [
        (
            "server defaults",
            SamplingParams {
                temperature: 1.0,
                top_k: 20,
                top_p: 0.95,
                seed: 77,
                ..SamplingParams::greedy()
            },
        ),
        (
            "wide",
            SamplingParams {
                temperature: 1.3,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.001,
                seed: 78,
                ..SamplingParams::greedy()
            },
        ),
    ] {
        let p = cpu_kept(&trunk, &params);
        let q = cpu_kept(&head, &draft_params(&params));
        let (mut agree, mut accepted) = (0, 0);
        let steps = 96;
        for step in 0..steps {
            let (d, got, _) = draft_and_spec(&ctx, &trunk, &head, &params, step);
            let want = cpu_spec(&p, &q, d, params.seed, step as u32);
            assert!(
                p.iter().any(|(id, _)| *id == got),
                "{name}: {got} outside p's support"
            );
            if got == want {
                agree += 1;
            }
            if got == d {
                accepted += 1;
            }
        }
        // Float noise at interval boundaries may pick a neighbour.
        assert!(agree >= steps - 3, "{name}: {agree}/{steps} matched the reference");
        assert!(
            accepted > 0 && accepted < steps,
            "{name}: {accepted}/{steps} accepted, both outcomes must occur"
        );
    }
}

/// The marginal of the speculative draw is the trunk's distribution, and
/// the acceptance rate is the overlap sum(min(p, q)): 8 192 draws over a
/// 48-token vocabulary against the exact p.
#[test]
fn speculative_draw_is_distributed_as_the_trunk() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(25);
    let v = 48;
    let head: Vec<f32> = (0..v).map(|_| rng.gen_range(-2.0..2.0)).collect();
    let trunk: Vec<f32> = head.iter().map(|x| x + rng.gen_range(-1.5..1.5)).collect();
    let params = SamplingParams {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        seed: 31,
        ..SamplingParams::greedy()
    };
    let p = cpu_kept(&trunk, &params);
    let q = cpu_kept(&head, &params);
    let overlap: f32 = p
        .iter()
        .map(|(id, x)| x.min(q.iter().find(|(i, _)| i == id).map_or(0.0, |(_, y)| *y)))
        .sum();
    let n = 8192usize;
    let t_trunk = Tensor::from_f32(&ctx, &trunk, &[v]).expect("trunk");
    let t_head = Tensor::from_f32(&ctx, &head, &[v]).expect("head");
    let scratch = SamplerScratch::new(&ctx, v).expect("scratch");
    let dists = DraftDists::new(&ctx, 1).expect("dists");
    let dist = dists.slot(0).expect("slot");
    let drafted = Tensor::zeros(&ctx, &[n], DType::U32).expect("drafted");
    let outs = Tensor::zeros(&ctx, &[n], DType::U32).expect("outs");
    let pass = ctx.begin().expect("pass");
    for step in 0..n {
        let d = drafted.view(step, &[1]).expect("d");
        let out = outs.view(step, &[1]).expect("out");
        sample_draft_f32(
            &ctx,
            &pass,
            &t_head,
            &scratch,
            &params,
            draft_step(step),
            &d,
            &dist,
        )
        .expect("draft");
        sample_spec_f32(
            &ctx, &pass, &t_trunk, &scratch, &params, step, &dist, &d, &out,
        )
        .expect("spec");
    }
    pass.commit_wait().expect("run");
    let d = drafted.to_u32().expect("d");
    let got = outs.to_u32().expect("outs");
    let mut hist = vec![0usize; v];
    for &t in &got {
        hist[t as usize] += 1;
    }
    let accepted = d.iter().zip(&got).filter(|(a, b)| a == b).count();
    let mut chi2 = 0.0f64;
    for (id, x) in &p {
        let expected = *x as f64 * n as f64;
        let observed = hist[*id as usize] as f64;
        chi2 += (observed - expected).powi(2) / expected;
        assert!(
            (observed / n as f64 - *x as f64).abs() < 0.02,
            "token {id}: {observed} of {n} against p = {x}"
        );
    }
    // 47 degrees of freedom: the 99.9th percentile is about 82.
    assert!(chi2 < 82.0, "chi-square {chi2:.1} over {} tokens", p.len());
    let rate = accepted as f64 / n as f64;
    assert!(
        (rate - overlap as f64).abs() < 0.03,
        "accepted {rate:.3} of proposals, overlap sum(min(p, q)) = {overlap:.3}"
    );
}

/// Per-dispatch GPU time of the sampler's two kernels at the model's
/// vocabulary on the profile transport (minimum and median over 16 draws),
/// for the server's defaults and the candidate cap.
#[test]
#[ignore = "timing only"]
fn sampler_dispatch_timing() {
    let ctx = MetalContext::new_with_profile(true).expect("metal context");
    let mut rng = StdRng::seed_from_u64(29);
    let v = 248_320usize;
    let logits: Vec<f32> = (0..v).map(|_| rng.gen_range(-12.0..6.0)).collect();
    let t_logits = Tensor::from_f32(&ctx, &logits, &[v]).expect("logits");
    let scratch = SamplerScratch::new(&ctx, v).expect("scratch");
    let out = Tensor::zeros(&ctx, &[1], DType::U32).expect("out");
    for (label, params) in [
        (
            "top_k 2",
            SamplingParams {
                temperature: 1.0,
                top_k: 2,
                top_p: 1.0,
                seed: 3,
                ..SamplingParams::greedy()
            },
        ),
        (
            "top_k 64",
            SamplingParams {
                temperature: 1.0,
                top_k: 64,
                top_p: 1.0,
                seed: 3,
                ..SamplingParams::greedy()
            },
        ),
        (
            "top_k 20 / top_p 0.95",
            SamplingParams {
                temperature: 1.0,
                top_k: 20,
                top_p: 0.95,
                seed: 3,
                ..SamplingParams::greedy()
            },
        ),
        (
            "top_k 0 (cap 1024)",
            SamplingParams {
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                seed: 3,
                ..SamplingParams::greedy()
            },
        ),
    ] {
        crate::metal::profile::take();
        for step in 0..16 {
            let pass = ctx.begin().expect("pass");
            sample_f32(&ctx, &pass, &t_logits, &scratch, &params, step, &out)
                .expect("sample");
            pass.commit_wait().expect("commit");
        }
        let passes = crate::metal::profile::take();
        for name in ["sample_prepare_f32", "sample_local_topk_f32", "sample_f32"] {
            let mut us: Vec<f64> = passes
                .iter()
                .flat_map(|p| p.kernels.iter())
                .filter(|s| s.name == name)
                .map(|s| s.gpu_secs * 1e6)
                .collect();
            us.sort_by(|a, b| a.total_cmp(b));
            let n = us.len();
            if n == 0 {
                continue;
            }
            eprintln!(
                "{label} {name}: min {:.1} us, median {:.1} us over {n}",
                us[0],
                us[n / 2]
            );
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn greedy_verification_matches_scalar_for_ragged_rows() -> Result<()> {
    let ctx = MetalContext::new()?;
    let vocab = 32771;
    let mut logits = vec![-100.0; 16 * vocab];
    for (r, row) in logits.chunks_exact_mut(vocab).enumerate() {
        match r {
            0 => row[vocab - 1] = 1.0,
            1 => {
                row[16387] = 7.0;
                row[511] = 7.0;
            }
            2 => row.fill(f32::NAN),
            3 => row.fill(f32::NEG_INFINITY),
            4 => {
                row.fill(f32::NEG_INFINITY);
                row[0] = f32::NAN;
            }
            5 => {
                row[257] = f32::INFINITY;
                row[33] = f32::INFINITY;
            }
            _ => row[r * 1357] = 3.0,
        }
    }
    let expected: Vec<_> =
        logits.chunks_exact(vocab).map(crate::cpu_ref::argmax_first).collect();
    let input = Tensor::from_f32(&ctx, &logits, &[16, vocab])?;
    let sampler = SamplerScratch::new(&ctx, vocab)?;
    let tokens = Tensor::zeros(&ctx, &[16], DType::U32)?;
    let out = Tensor::zeros(&ctx, &[18], DType::U32)?;
    let scalar = Tensor::zeros(&ctx, &[16], DType::U32)?;
    let pass = ctx.begin()?;
    for i in 0..16 {
        argmax_f32(
            &ctx,
            &pass,
            &input.view(i * vocab, &[vocab])?,
            &sampler.argmax_partials,
            &scalar.view(i, &[1])?,
        )?;
        pass.memory_barrier()?;
    }
    pass.commit_wait()?;
    assert_eq!(scalar.to_u32()?, expected);
    for rows in 1..=16 {
        out.write_bytes(bytemuck::cast_slice(&[u32::MAX; 18]))?;
        let pass = ctx.begin()?;
        VerifySampling {
            logits: &input,
            tokens: &tokens,
            draws: &out.view(1, &[rows])?,
            sampler: &sampler,
            params: &SamplingParams::greedy(),
            step0: 7,
            rows,
            use_spec: true,
            barriers: VerifyBarriers::AfterEachLevel,
        }
        .encode(&ctx, &pass, |_| {
            panic!("greedy verification read a draft distribution")
        })?;
        pass.commit_wait()?;
        let mut guarded = [u32::MAX; 18];
        guarded[1..1 + rows].copy_from_slice(&expected[..rows]);
        assert_eq!(out.to_u32()?, guarded, "width {rows}");
    }
    assert!(sampler.counts.to_u32()?.iter().all(|&n| n == 0));
    Ok(())
}

/// Large-vocabulary (`V = 248_320`) argmax + sampling micro-benchmark for
/// `hillclimb.py` across `LILY_ARGMAX_GROUPS`, `LILY_ARGMAX_VEC4`,
/// `LILY_SAMPLE_PREP_GROUPS`, `LILY_SAMPLE_LOCAL_GROUPS`, and
/// `LILY_SAMPLE_TWO_PHASE`.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn argmax_sample_hillclimb_timing() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(0x5a00_7100);
    let iters: usize = std::env::var("LILY_HILLCLIMB_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let v = 248_320usize;
    let logits_v: Vec<f32> = (0..6 * v).map(|_| rng.gen_range(-12.0..6.0)).collect();
    let t_logits = Tensor::from_f32(&ctx, &logits_v, &[6, v]).expect("logits");
    let t_row0 = t_logits.view(0, &[v]).expect("row0");
    let scratch = SamplerScratch::new(&ctx, v).expect("scratch");
    let out1 = Tensor::zeros(&ctx, &[1], DType::U32).expect("out1");
    let out6 = Tensor::zeros(&ctx, &[6], DType::U32).expect("out6");
    let tokens6 = Tensor::zeros(&ctx, &[6], DType::U32).expect("tokens6");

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

    let argmax_m1 = time_us(&|pass, _| {
        argmax_f32(&ctx, pass, &t_row0, &scratch.argmax_partials, &out1).unwrap();
        pass.level_barrier(&[&out1]).unwrap();
    });
    let argmax_m4 = time_us(&|pass, _| {
        VerifySampling {
            logits: &t_logits.view(0, &[4, v]).unwrap(),
            tokens: &tokens6.view(0, &[4]).unwrap(),
            draws: &out6.view(0, &[4]).unwrap(),
            sampler: &scratch,
            params: &SamplingParams::greedy(),
            step0: 0,
            rows: 4,
            use_spec: false,
            barriers: VerifyBarriers::AfterEachLevel,
        }
        .encode(&ctx, pass, |_| unreachable!())
        .unwrap();
    });
    let argmax_m6 = time_us(&|pass, _| {
        VerifySampling {
            logits: &t_logits,
            tokens: &tokens6,
            draws: &out6,
            sampler: &scratch,
            params: &SamplingParams::greedy(),
            step0: 0,
            rows: 6,
            use_spec: false,
            barriers: VerifyBarriers::AfterEachLevel,
        }
        .encode(&ctx, pass, |_| unreachable!())
        .unwrap();
    });
    let topk20_params = SamplingParams {
        temperature: 1.0,
        top_k: 20,
        top_p: 0.95,
        seed: 7,
        ..SamplingParams::greedy()
    };
    let sample_topk20 = time_us(&|pass, i| {
        sample_f32(&ctx, pass, &t_row0, &scratch, &topk20_params, i, &out1).unwrap();
        pass.level_barrier(&[&out1]).unwrap();
    });

    let b1 = (v * 4) as f64;
    eprintln!(
        "HILLCLIMB_METRIC name=argmax_m1 us={argmax_m1:.3} gbps={:.2}",
        b1 / (argmax_m1 * 1e3)
    );
    eprintln!(
        "HILLCLIMB_METRIC name=argmax_m4 us={argmax_m4:.3} gbps={:.2}",
        (4.0 * b1) / (argmax_m4 * 1e3)
    );
    eprintln!(
        "HILLCLIMB_METRIC name=argmax_m6 us={argmax_m6:.3} gbps={:.2}",
        (6.0 * b1) / (argmax_m6 * 1e3)
    );
    eprintln!(
        "HILLCLIMB_METRIC name=sample_topk20 us={sample_topk20:.3} gbps={:.2}",
        (2.0 * b1) / (sample_topk20 * 1e3)
    );
    let total_us = argmax_m1 + argmax_m4 + argmax_m6 + sample_topk20;
    eprintln!(
        "HILLCLIMB_METRIC name=total us={total_us:.3} gbps={:.2}",
        (13.0 * b1) / (total_us * 1e3)
    );
}

/// The mask that allows exactly `ids`.
fn mask_of(ids: &[u32], v: usize) -> Vec<u32> {
    let mut words = vec![0u32; v.div_ceil(32)];
    for &id in ids {
        words[id as usize / 32] |= 1 << (id % 32);
    }
    words
}

#[test]
fn a_mask_is_clipped_to_the_vocabulary() {
    // Bits past the vocabulary go, missing words block, extra words go.
    assert_eq!(clip_mask(&[u32::MAX, u32::MAX], 40), (vec![u32::MAX, 0xFF], 40));
    assert_eq!(clip_mask(&[0b101], 70), (vec![0b101, 0, 0], 2));
    assert_eq!(clip_mask(&[1, 2, 4], 64), (vec![1, 2], 2));
    assert_eq!(clip_mask(&[0, 1 << 8], 40), (vec![0, 0], 0));
    assert_eq!(clip_mask(&[], 32), (vec![0], 0));
}

#[test]
fn a_mask_that_allows_nothing_never_reaches_the_gpu() {
    let ctx = MetalContext::new().expect("metal context");
    let v = 5000;
    let scratch = SamplerScratch::new(&ctx, v).expect("scratch");
    let logits = Tensor::from_f32(&ctx, &vec![0.0; v], &[v]).expect("logits");
    let out = Tensor::zeros(&ctx, &[1], DType::U32).expect("out");
    let masked = SamplingParams { masked: true, ..SamplingParams::greedy() };
    let refused = || {
        let pass = ctx.begin().expect("pass");
        sample_f32(&ctx, &pass, &logits, &scratch, &masked, 0, &out).is_err()
    };
    assert!(refused(), "no mask was ever set");
    scratch.set_mask(&mask_of(&[17], v)).expect("mask");
    assert!(!refused());
    assert!(scratch.set_mask(&mask_of(&[], v)).is_err());
    assert!(refused(), "the mask before the empty one is not drawn from");
}

#[test]
fn masked_draws_return_only_allowed_ids() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(23);
    let v = 6007;
    let mut logits: Vec<f32> = (0..v).map(|_| rng.gen_range(-8.0..8.0)).collect();
    // Out of reach without a mask: far below every blocked logit.
    logits[6006] = -500.0;
    let mut counts = vec![0u32; v];
    counts[40] = 3;
    let sampled = SamplingParams {
        temperature: 0.8,
        top_k: 40,
        top_p: 0.95,
        seed: 5,
        ..SamplingParams::greedy()
    };
    let penalized = SamplingParams { repetition_penalty: 1.3, ..sampled };
    let every_seventh: Vec<u32> = (0..v as u32).step_by(7).collect();
    for ids in [vec![6006], vec![0], vec![40, 41, 6006], every_seventh] {
        for params in [SamplingParams::greedy(), sampled, penalized] {
            let scratch = SamplerScratch::new(&ctx, v).expect("scratch");
            scratch.counts.write_bytes(bytemuck::cast_slice(&counts)).expect("counts");
            scratch.set_mask(&mask_of(&ids, v)).expect("mask");
            let t_logits = Tensor::from_f32(&ctx, &logits, &[v]).expect("logits");
            let out = Tensor::zeros(&ctx, &[1], DType::U32).expect("out");
            let masked = SamplingParams { masked: true, ..params };
            // The reference: every blocked logit out of the running, and no
            // more candidates than there are allowed ids.
            let mut left = vec![-1e9f32; v];
            for &id in &ids {
                left[id as usize] = logits[id as usize];
            }
            for step in 0..4 {
                let pass = ctx.begin().expect("pass");
                sample_f32(&ctx, &pass, &t_logits, &scratch, &masked, step, &out)
                    .expect("sample");
                pass.commit_wait().expect("run");
                let got = out.to_u32().expect("read")[0];
                assert!(ids.contains(&got), "{got} is blocked ({params:?})");
                if params.temperature == 0.0 {
                    let (want, _) = cpu_sample(&left, &counts, &params, 0);
                    assert_eq!(got, want);
                }
            }
        }
    }
}
