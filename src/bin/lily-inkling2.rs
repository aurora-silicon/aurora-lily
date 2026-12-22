//! Inkling 2 Mini bring-up, memory-fit, and benchmark CLI (`lily-inkling2`),
//! running through the unified [`GraphModel`] engine traits.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Result, ensure};
use clap::{Parser, Subcommand};
use lily::engine::{
    DecodeStateApi, Draw, LanguageModel, LoadOptions, MemoryPolicy, Prefill,
    ScratchApi, Speculation,
};
use lily::graph_ir::GraphModel;
use lily::kernels::sample::SamplingParams;
use lily::metal::MetalContext;
use lily::tokenizer::{ChatRender, Tokenizer};

#[derive(Parser)]
#[command(name = "lily-inkling2", about = "Inkling 2 Mini bring-up and benchmark tool")]
struct Cli {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    memory_limit_gb: Option<f64>,
    #[arg(long, default_value_t = 3)]
    mtp_drafts: usize,
    #[arg(long, default_value = "q8")]
    kv_cache: lily::kernels::attention::KvFormat,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Print model shape, weight size, and fitted context under `--memory-limit-gb`.
    Fit {
        #[arg(long, default_value_t = 1)]
        checkpoints: usize,
    },
    /// Generate a short greedy reply from a prompt.
    Chat {
        prompt: String,
        #[arg(long, default_value_t = 64)]
        max_tokens: usize,
    },
    /// Measure prefill and decode throughput on a synthetic prompt.
    Bench {
        #[arg(long, default_value_t = 256)]
        prompt_tokens: usize,
        #[arg(long, default_value_t = 64)]
        decode_tokens: usize,
    },
    /// Break down per-component GPU latency of one decode step.
    Profile {
        #[arg(long, default_value_t = 10)]
        iters: usize,
        /// Record per-kernel GPU timestamps for prefill, decode, and verify.
        #[arg(long)]
        kernel_profile: bool,
        /// Context length before profiling decode/verify.
        #[arg(long, default_value_t = 32)]
        ctx_len: usize,
    },
}

fn main() -> std::process::ExitCode {
    lily::instance::exit_code(run())
}

fn print_kernel_profile(label: &str) {
    let passes = lily::metal::profile::take();
    if passes.is_empty() {
        return;
    }
    let count = passes.len() as f64;
    let mut by_kernel: std::collections::HashMap<&'static str, (usize, f64)> =
        std::collections::HashMap::new();
    let (mut dispatches, mut kernel_secs, mut span_secs) = (0usize, 0.0f64, 0.0f64);
    for pass in &passes {
        span_secs += pass.span_secs;
        for sample in &pass.kernels {
            dispatches += 1;
            kernel_secs += sample.gpu_secs;
            let entry = by_kernel.entry(sample.name).or_insert((0, 0.0));
            entry.0 += 1;
            entry.1 += sample.gpu_secs;
        }
    }
    let mut rows: Vec<(&str, usize, f64)> =
        by_kernel.into_iter().map(|(k, (c, s))| (k, c, s)).collect();
    rows.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(b.0)));
    println!(
        "\n=== kernel profile [{label}]: {} passes, {:.1} dispatches/pass ===",
        passes.len(),
        dispatches as f64 / count
    );
    println!("  {:>9}  {:>6}  {:>10}  kernel", "ms/pass", "share", "calls/pass");
    for (name, calls, secs) in &rows {
        let share = if kernel_secs > 0.0 { 100.0 * secs / kernel_secs } else { 0.0 };
        println!(
            "  {:>9.3}  {:>5.1}%  {:>10.1}  {name}",
            secs / count * 1e3,
            share,
            *calls as f64 / count
        );
    }
    println!(
        "  kernels sum {:.3} ms | mean span {:.3} ms | overhead {:.3} ms",
        kernel_secs / count * 1e3,
        span_secs / count * 1e3,
        (span_secs - kernel_secs) / count * 1e3
    );
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    lily::instance::acquire()?;
    let enable_profile = matches!(cli.cmd, Cmd::Profile { kernel_profile: true, .. });
    let ctx = MetalContext::new_with_profile(enable_profile)?;
    let opts = LoadOptions {
        memory_limit: cli.memory_limit_gb.map(|g| (g * (1u64 << 30) as f64) as u64),
        mtp_drafts: cli.mtp_drafts,
        kv_format: cli.kv_cache,
        vision: lily::engine::VisionMode::Off,
        ..LoadOptions::default()
    };
    let model = <GraphModel as LanguageModel>::load(&ctx, &cli.model, &opts)?;
    let prefill_rows = model.prefill_chunk_size();

    match cli.cmd {
        Cmd::Fit { checkpoints } => {
            let spec = model.spec();
            println!(
                "graph_ir: name={} arch={} layers={} hidden={} vocab={} max_ctx={}",
                spec.name,
                spec.arch_family,
                spec.dims.num_layers,
                spec.dims.hidden_size,
                spec.dims.vocab_size,
                model.max_position_embeddings(),
            );
            let w_bytes: usize =
                model.weight_buffers().iter().map(|b| b.length()).sum();
            println!(
                "weights: {:.2} GB, KV: {} B/tok, prefill_rows: {}",
                w_bytes as f64 / 1e9,
                model.bytes_per_token(),
                prefill_rows,
            );
            let scratch = model.new_scratch_with_capacity(&ctx, prefill_rows)?;
            let alloc = ctx.current_allocated() as u64;
            drop(scratch);
            let max_ctx = model.max_position_embeddings();
            if let Some(session) = model.session_bytes(max_ctx, checkpoints) {
                println!(
                    "session({max_ctx}, {checkpoints} snapshots): {:.2} GB, alloc_with_scratch: {:.2} GB",
                    session as f64 / 1e9,
                    alloc as f64 / 1e9,
                );
            }
            if let Some(limit) = opts.memory_limit {
                println!(
                    "fit: limit={:.2} GB -> max_context={max_ctx} ({checkpoints} snapshots)",
                    limit as f64 / 1e9
                );
            }
        }
        Cmd::Chat { prompt, max_tokens } => {
            let tok = if cli.model.is_dir() {
                Tokenizer::from_model_dir(&cli.model)?
            } else {
                Tokenizer::from_gguf(&cli.model)?
            };
            let msgs = [serde_json::json!({"role": "user", "content": prompt})];
            let ids = tok.encode_chat(&ChatRender {
                messages: &msgs,
                tools: None,
                enable_thinking: true,
                reasoning_effort: None,
                preserve_thinking: None,
            })?;
            let mut state = model.new_state(&ctx, ids.len() + max_tokens + 16)?;
            let mut scratch = model.new_scratch_with_capacity(&ctx, prefill_rows)?;
            scratch.begin_request();
            let params = SamplingParams::greedy();
            let draw = Draw { params: &params, step: 0 };
            model.prefill(&ctx, &mut state, &mut scratch, &ids, Some(draw))?;
            let mut out = Vec::with_capacity(max_tokens);
            let mut next = scratch.next_token().view(0, &[1])?.to_u32()?[0];
            let eos = model.eos_token_ids();
            let max_drafts = model.max_drafts();
            if max_drafts > 0 {
                let mut drafts = if eos.contains(&next) {
                    Vec::new()
                } else {
                    model.draft_initial(
                        &ctx,
                        &mut state,
                        &mut scratch,
                        next,
                        max_drafts.min(max_tokens.saturating_sub(1)),
                        &params,
                        1,
                    )?
                };
                while out.len() < max_tokens {
                    if eos.contains(&next) {
                        break;
                    }
                    let rem = max_tokens - out.len();
                    if drafts.is_empty() || rem <= 1 {
                        out.push(next);
                        if out.len() >= max_tokens {
                            break;
                        }
                        scratch
                            .next_token()
                            .view(0, &[1])?
                            .write_bytes(bytemuck::bytes_of(&next))?;
                        lily::engine::submit_decode(
                            &model,
                            &ctx,
                            &mut state,
                            &scratch,
                            0,
                            next,
                            Draw { params: &params, step: out.len() },
                        )?
                        .wait()?;
                        next = scratch.next_token().view(1, &[1])?.to_u32()?[0];
                        continue;
                    }
                    let use_drafts = &drafts[..drafts.len().min(rem - 1)];
                    let (draws, pending) = model.verify(
                        &ctx,
                        &mut state,
                        &mut scratch,
                        next,
                        use_drafts,
                        &params,
                        out.len() + 1,
                        max_drafts,
                    )?;
                    let mut acc = 0usize;
                    let mut hit_eos = false;
                    out.push(next);
                    while acc < use_drafts.len() && draws[acc] == use_drafts[acc] {
                        if eos.contains(&draws[acc]) {
                            hit_eos = true;
                            break;
                        }
                        out.push(draws[acc]);
                        acc += 1;
                    }
                    next = draws[acc];
                    if hit_eos || eos.contains(&next) {
                        let _ = model.finish_speculation(
                            &ctx,
                            &mut state,
                            &mut scratch,
                            acc,
                            false,
                            pending,
                        )?;
                        break;
                    }
                    let more = out.len() < max_tokens;
                    drafts = model.finish_speculation(
                        &ctx,
                        &mut state,
                        &mut scratch,
                        acc,
                        more,
                        pending,
                    )?;
                }
            } else {
                let mut slot = 0usize;
                for step in 0..max_tokens {
                    if eos.contains(&next) {
                        break;
                    }
                    out.push(next);
                    lily::engine::submit_decode(
                        &model,
                        &ctx,
                        &mut state,
                        &scratch,
                        slot,
                        next,
                        Draw { params: &params, step: step + 1 },
                    )?
                    .wait()?;
                    slot = 1 - slot;
                    next = scratch.next_token().view(slot, &[1])?.to_u32()?[0];
                }
            }
            println!("{}", tok.decode(&out, true)?);
        }
        Cmd::Bench { prompt_tokens, decode_tokens } => {
            let ids: Vec<u32> =
                (0..prompt_tokens).map(|i| (100 + (i % 1000)) as u32).collect();
            let mut state =
                model.new_state(&ctx, prompt_tokens + decode_tokens + 16)?;
            let mut scratch = model.new_scratch_with_capacity(&ctx, prefill_rows)?;
            scratch.begin_request();
            let params = SamplingParams::greedy();
            let t0 = Instant::now();
            model.prefill(
                &ctx,
                &mut state,
                &mut scratch,
                &ids,
                Some(Draw { params: &params, step: 0 }),
            )?;
            let prefill_s = t0.elapsed().as_secs_f64();
            let mut next = scratch.next_token().view(0, &[1])?.to_u32()?[0];
            let max_drafts = model.max_drafts();
            let mut generated = 0usize;
            let mut accepted_total = 0usize;
            let mut proposed_total = 0usize;
            let t1 = Instant::now();
            if max_drafts > 0 {
                let mut drafts = model.draft_initial(
                    &ctx,
                    &mut state,
                    &mut scratch,
                    next,
                    max_drafts.min(decode_tokens.saturating_sub(1)),
                    &params,
                    1,
                )?;
                while generated < decode_tokens {
                    let rem = decode_tokens - generated;
                    if drafts.is_empty() || rem <= 1 {
                        scratch
                            .next_token()
                            .view(0, &[1])?
                            .write_bytes(bytemuck::bytes_of(&next))?;
                        lily::engine::submit_decode(
                            &model,
                            &ctx,
                            &mut state,
                            &scratch,
                            0,
                            next,
                            Draw { params: &params, step: generated + 1 },
                        )?
                        .wait()?;
                        next = scratch.next_token().view(1, &[1])?.to_u32()?[0];
                        generated += 1;
                        continue;
                    }
                    let use_drafts = &drafts[..drafts.len().min(rem - 1)];
                    proposed_total += use_drafts.len();
                    let (draws, pending) = model.verify(
                        &ctx,
                        &mut state,
                        &mut scratch,
                        next,
                        use_drafts,
                        &params,
                        generated + 1,
                        max_drafts,
                    )?;
                    let mut acc = 0usize;
                    while acc < use_drafts.len() && draws[acc] == use_drafts[acc] {
                        acc += 1;
                    }
                    accepted_total += acc;
                    generated += 1 + acc;
                    next = draws[acc];
                    let more = generated < decode_tokens;
                    drafts = model.finish_speculation(
                        &ctx,
                        &mut state,
                        &mut scratch,
                        acc,
                        more,
                        pending,
                    )?;
                }
            } else {
                let mut slot = 0usize;
                for step in 0..decode_tokens {
                    lily::engine::submit_decode(
                        &model,
                        &ctx,
                        &mut state,
                        &scratch,
                        slot,
                        next,
                        Draw { params: &params, step: step + 1 },
                    )?
                    .wait()?;
                    slot = 1 - slot;
                    next = scratch.next_token().view(slot, &[1])?.to_u32()?[0];
                    generated += 1;
                }
            }
            let decode_s = t1.elapsed().as_secs_f64();
            if proposed_total > 0 {
                println!(
                    "prefill: {} tok in {:.3}s ({:.1} tok/s) | decode: {} tok in {:.3}s ({:.1} tok/s, drafts {}/{} accepted)",
                    prompt_tokens,
                    prefill_s,
                    prompt_tokens as f64 / prefill_s,
                    generated,
                    decode_s,
                    generated as f64 / decode_s,
                    accepted_total,
                    proposed_total,
                );
            } else {
                println!(
                    "prefill: {} tok in {:.3}s ({:.1} tok/s) | decode: {} tok in {:.3}s ({:.1} tok/s)",
                    prompt_tokens,
                    prefill_s,
                    prompt_tokens as f64 / prefill_s,
                    generated,
                    decode_s,
                    generated as f64 / decode_s,
                );
            }
        }
        Cmd::Profile { iters, kernel_profile, ctx_len } => {
            ensure!(ctx_len >= 1, "ctx_len must be >= 1");
            let ids: Vec<u32> = (0..ctx_len).map(|i| (100 + (i % 1000)) as u32).collect();
            let extra = if kernel_profile { 128 } else { iters + 128 };
            let mut state = model.new_state(&ctx, ctx_len + extra)?;
            let mut scratch = model.new_scratch_with_capacity(&ctx, prefill_rows)?;
            let min_extra = if kernel_profile {
                4 + model.max_drafts()
            } else {
                iters + 1
            };
            ensure!(
                ctx_len + min_extra <= state.capacity(),
                "ctx_len={ctx_len} leaves fewer than {min_extra} KV slots below capacity {}",
                state.capacity()
            );
            scratch.begin_request();
            let params = SamplingParams::greedy();
            if kernel_profile {
                // Warmup one short forward first so pipelines are compiled.
                let warm_ids: Vec<u32> = (0..prefill_rows.min(ctx_len))
                    .map(|i| (100 + i) as u32)
                    .collect();
                model.prefill(
                    &ctx,
                    &mut state,
                    &mut scratch,
                    &warm_ids,
                    Some(Draw { params: &params, step: 0 }),
                )?;
                state.reset()?;
                let _ = lily::metal::profile::take();

                // 1. Prefill profile.
                model.prefill(
                    &ctx,
                    &mut state,
                    &mut scratch,
                    &ids,
                    Some(Draw { params: &params, step: 0 }),
                )?;
                print_kernel_profile(&format!("prefill ctx={ctx_len}"));

                // 2. Plain decode (1 tok) profile.
                let mut slot = 0usize;
                let mut next = scratch.next_token().view(slot, &[1])?.to_u32()?[0];
                lily::engine::submit_decode(
                    &model,
                    &ctx,
                    &mut state,
                    &scratch,
                    slot,
                    next,
                    Draw { params: &params, step: 1 },
                )?
                .wait()?;
                slot = 1 - slot;
                next = scratch.next_token().view(slot, &[1])?.to_u32()?[0];
                let _ = lily::metal::profile::take();
                let decode_iters = iters.min(3);
                for i in 0..decode_iters {
                    lily::engine::submit_decode(
                        &model,
                        &ctx,
                        &mut state,
                        &scratch,
                        slot,
                        next,
                        Draw { params: &params, step: 2 + i },
                    )?
                    .wait()?;
                    slot = 1 - slot;
                    next = scratch.next_token().view(slot, &[1])?.to_u32()?[0];
                }
                if decode_iters > 0 {
                    print_kernel_profile(&format!("decode(1) ctx={ctx_len}"));
                }

                // 3. Speculative verify profile (when a draft head is loaded).
                let max_drafts = model.max_drafts();
                if max_drafts > 0 && state.pos() + max_drafts + 1 <= state.capacity() {
                    let drafts = model.draft_initial(
                        &ctx,
                        &mut state,
                        &mut scratch,
                        next,
                        max_drafts,
                        &params,
                        2 + decode_iters,
                    )?;
                    if !drafts.is_empty()
                        && state.pos() + drafts.len() + 1 <= state.capacity()
                    {
                        let _ = lily::metal::profile::take();
                        let (draws, pending) = model.verify(
                            &ctx,
                            &mut state,
                            &mut scratch,
                            next,
                            &drafts,
                            &params,
                            3 + decode_iters,
                            max_drafts,
                        )?;
                        let mut acc = 0usize;
                        while acc < drafts.len() && draws[acc] == drafts[acc] {
                            acc += 1;
                        }
                        let _ = model.finish_speculation(
                            &ctx,
                            &mut state,
                            &mut scratch,
                            acc,
                            false,
                            pending,
                        )?;
                        print_kernel_profile(&format!(
                            "verify({}) ctx={ctx_len}",
                            drafts.len() + 1
                        ));
                    }
                }
            } else {
                model.prefill(
                    &ctx,
                    &mut state,
                    &mut scratch,
                    &ids,
                    Some(Draw { params: &params, step: 0 }),
                )?;
                let mut slot = 0usize;
                let mut next = scratch.next_token().view(slot, &[1])?.to_u32()?[0];
                if iters > 0 {
                    lily::engine::submit_decode(
                        &model,
                        &ctx,
                        &mut state,
                        &scratch,
                        slot,
                        next,
                        Draw { params: &params, step: 1 },
                    )?
                    .wait()?;
                    slot = 1 - slot;
                    next = scratch.next_token().view(slot, &[1])?.to_u32()?[0];
                }
                let mut times_ms = Vec::with_capacity(iters);
                for step in 0..iters {
                    let t0 = Instant::now();
                    lily::engine::submit_decode(
                        &model,
                        &ctx,
                        &mut state,
                        &scratch,
                        slot,
                        next,
                        Draw { params: &params, step: step + 2 },
                    )?
                    .wait()?;
                    times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
                    slot = 1 - slot;
                    next = scratch.next_token().view(slot, &[1])?.to_u32()?[0];
                }
                if !times_ms.is_empty() {
                    let mean_ms = times_ms.iter().sum::<f64>() / times_ms.len() as f64;
                    times_ms.sort_by(f64::total_cmp);
                    let median_ms = times_ms[times_ms.len() / 2];
                    println!(
                        "decode(1) ctx={ctx_len}: {} iters, mean {:.2} ms ({:.1} tok/s), median {:.2} ms ({:.1} tok/s)",
                        times_ms.len(),
                        mean_ms,
                        1e3 / mean_ms,
                        median_ms,
                        1e3 / median_ms,
                    );
                }
            }
        }
    }
    Ok(())
}
