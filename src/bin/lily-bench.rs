use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use anyhow::{Context as _, Result, ensure};
use clap::Parser;
use lily::engine::{
    BatchRow, CountsSlot, DecodeStateApi, Draw, LanguageModel, LoadOptions,
    RowsStepPhases, RowsStepTiming, ScratchApi,
};
use lily::kernels::sample::SamplingParams;
use lily::metal::MetalContext;
use lily::metal::profile::{self, PassProfile};
use lily::metal::{EncodedPass, PendingPass, host_secs};
use lily::registry::checkpoint_model_type;

#[derive(Parser)]
#[command(name = "lily-bench", about = "In-process production generation benchmark")]
struct Cli {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    prompt_len: usize,
    /// A text file: its first `--prompt-len` tokens under the checkpoint's
    /// tokenizer are the prompt, instead of the synthetic token sequence.
    /// Real text is what draft acceptance and expert routing depend on.
    #[arg(long)]
    prompt_text: Option<PathBuf>,
    /// The warm-up's prompt: the first `--prompt-len` tokens of this text
    /// instead of the measured prompt (the one-token and speculative
    /// loops). The warm-up compiles the same shapes either way; with a
    /// different text the expert cache enters the measured prompt the way a
    /// server enters a new request, placed for another one, rather than
    /// already adapted to it.
    #[arg(long)]
    warmup_text: Option<PathBuf>,
    #[arg(long, default_value_t = 64)]
    decode_steps: usize,
    #[arg(long, default_value_t = false)]
    gpu_timing: bool,
    /// Stream the paged n-gram table through the page cache before measuring.
    #[arg(long, default_value_t = false)]
    ngram_preload: bool,
    /// Optional external n-gram / PLE engram table GGUF or checkpoint directory.
    #[arg(long, alias = "ple")]
    ngram_checkpoint: Option<PathBuf>,
    /// Draft tokens per step: measures speculative decoding through the
    /// checkpoint's draft head (or `--dflash2`) instead of the pipelined
    /// one-token loop. Defaults to 0, or 5 when `--dflash2` / `LILY_DFLASH2`
    /// is set.
    #[arg(long = "drafts")]
    drafts_arg: Option<usize>,
    #[arg(skip)]
    drafts: usize,
    /// Element format of the attention K/V caches (`bf16`, `q8`, `q4`, `nvfp4`, or
    /// `nvfp4h`).
    #[arg(long, default_value = "q8")]
    kv_cache: lily::kernels::attention::KvFormat,
    /// Storage format for cached GDN recurrent-state checkpoints (`exact` or `int8`).
    #[arg(long, default_value = "int8")]
    cached_states: lily::kernels::state_codec::CachedStates,
    /// Per-kernel GPU profile: runs the transport in its profile mode (one
    /// command buffer per dispatch) and prints, per pass label, GPU ms per
    /// pass by kernel. Wall-clock results under this flag are not comparable
    /// to a normal run; the per-kernel times are the point.
    #[arg(long, default_value_t = false)]
    kernel_profile: bool,
    /// Sample every draw with the server's defaults for this checkpoint
    /// (including generation_config.json) instead of drawing greedily;
    /// with `--drafts`, this measures draft acceptance under sampling.
    #[arg(long, default_value_t = false)]
    sample: bool,
    /// Sampler seed under `--sample`.
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// The most memory the load should take, in GB (default: the machine's
    /// less the plan's reserve): below what the checkpoint needs, however
    /// little, the load switches to small-machine mode, caching part of the
    /// experts and reading the rest from the checkpoint
    /// (docs/low-ram-experts.md). LILY_MEMORY_GB plans as if the machine
    /// had that much memory instead.
    #[arg(long)]
    memory_limit_gb: Option<f64>,
    /// Retired: refuses to start and says what replaced it.
    #[arg(long, hide = true)]
    memory_gb: Option<f64>,
    /// Where the expert cache writes the usage it measured (the next load
    /// prefers that file over the shipped ranking); nothing by default.
    #[arg(long)]
    expert_usage_out: Option<PathBuf>,
    /// Measures the server's batched decode step instead
    /// (`lily::engine::Scheduling::decode_rows`): this many sessions, each with its own
    /// prompt of `--prompt-len` tokens (the synthetic sequence at a different
    /// offset per row, or consecutive slices of `--prompt-text`), decode
    /// `--decode-steps` steps together, each parked behind the one before
    /// it when supported (see `--no-park`). With `--gpu-timing`,
    /// every step reports where its wall time went. Use `--drafts 0`
    /// for base models. With a drafter on Qwen4, Qwen3.5/3.6 or Glimmer,
    /// this measures shared steps including assistant cache updates.
    /// The server also tries speculative turns between shared steps.
    #[arg(long)]
    batch_rows: Option<usize>,
    /// With `--batch-rows`: wait for every batched step before committing
    /// the next one, instead of committing it parked behind the current one
    /// as the server's scheduler does (`lily::engine::Scheduling::park_rows`). The A/B
    /// of parking on one binary.
    #[arg(long, default_value_t = false)]
    no_park: bool,
    /// Whether to load a multimodal checkpoint's vision tower (`auto` or `off`).
    #[arg(long)]
    vision: Option<lily::engine::VisionMode>,
    /// Skip loading vision weights on all multimodal models (shorthand for `--vision off`).
    #[arg(long, default_value_t = false, action = clap::ArgAction::SetTrue)]
    no_vision: bool,
    /// Writes the measured run's tokens as a trace for `lily-trace-routing`
    /// and `lily-cache-replay`: `STEM.u32` (the prompt, then every drawn
    /// token) and `STEM.json` (one request, decoded from the prompt's end).
    #[arg(long, value_name = "STEM")]
    tokens_out: Option<PathBuf>,
    /// Measures the prefill of a short chunk after a long context instead
    /// (the server's turn: a few hundred new tokens on a cached prompt):
    /// prefills `--prompt-len` tokens, then `--tails` + 1 chunks of this many
    /// tokens (the text's next ones), each with its draw, and prints each
    /// chunk's wall time and their median, the first left out (it compiles
    /// the chunk's shapes). No decode.
    #[arg(long)]
    tail_len: Option<usize>,
    /// With `--tail-len`: the chunks measured.
    #[arg(long, default_value_t = 5)]
    tails: usize,
    /// Optional DFlash / DFlash2 parallel block-diffusion draft checkpoint
    /// directory (e.g. `incoai/Qwen4-35B-A3B-DFlash2`,
    /// `RadixArk/Qwen4-35B-A3B-Dflash2`,
    /// `incoai/Qwen3.8-Flash-Next-DFlash2`, `incoai/GLM-5.3-Flash-DFlash2`,
    /// `incoai/Inkling-2-Mini-DFlash2`, or `z-lab/Qwen3.5-{4B,9B}-DFlash`)
    /// (default: `LILY_DFLASH2`; keeps the checkpoint's built-in MTP / DSpark
    /// head resident for hybrid fallback on unconstrained loads unless
    /// `LILY_DFLASH2_HYBRID=0`).
    #[arg(long)]
    dflash2: Option<PathBuf>,
    /// Optional Adaptive-Looped-Qwen4 sidecar (`loop_sidecar.safetensors` or dir).
    #[arg(long)]
    loop_sidecar: Option<PathBuf>,
    /// Override loop passes `T` (`1..=4`) when `--loop-sidecar` is set.
    #[arg(long)]
    loop_passes: Option<usize>,
    /// Override adaptive early-exit (`true`/`false`) when `--loop-sidecar` is set.
    #[arg(long)]
    loop_adaptive: Option<bool>,
    /// Repack `Q8_0` projection weights into 16x32 NAX tiles at load time
    /// (also enabled via `LILY_REPACK_Q8=1`).
    #[arg(long, default_value_t = false)]
    repack_q8: bool,
    /// Repack `Q4_K` projection weights into 16x32 NAX tiles at load time
    /// (also enabled via `LILY_REPACK_Q4K=1`).
    #[arg(long, default_value_t = false)]
    repack_q4k: bool,
    /// Optional runtime LoRA adapter directory (`adapter_config.json` plus
    /// `adapter_model.safetensors` for PEFT or `adapters.safetensors` for MLX-LM).
    #[arg(long, value_name = "DIR")]
    lora: Option<PathBuf>,
    /// OpenAI-compatible chat completions endpoint used to auto-synthesize
    /// `<model>/lily-graph.json` when `--model` is an unknown safetensors
    /// directory without one. Reads `LILY_WIRE_API_KEY` from the environment
    /// if set.
    #[arg(long, value_name = "URL")]
    auto_wire: Option<String>,
    /// Optional model name sent in `--auto-wire` chat completions requests.
    #[arg(long, value_name = "NAME")]
    auto_wire_model: Option<String>,
    /// Maximum synthesis + validation repair rounds for `--auto-wire`.
    #[arg(long, default_value_t = 5, value_parser = parse_positive_usize)]
    auto_wire_max_rounds: usize,
    #[arg(long)]
    json_out: PathBuf,
}

fn parse_positive_usize(text: &str) -> Result<usize, String> {
    let n: usize = text.parse().map_err(|e| format!("{e}"))?;
    if n == 0 {
        return Err("must be at least 1".to_owned());
    }
    Ok(n)
}

/// [`Cli::tokens_out`]: `prompt` then `drawn` (the prefill's draw first).
fn write_tokens(stem: &Path, prompt: &[u32], drawn: &[u32]) -> Result<()> {
    let tokens: Vec<u8> =
        prompt.iter().chain(drawn).flat_map(|id| id.to_le_bytes()).collect();
    let n = prompt.len() + drawn.len();
    let with = |ext: &str| {
        let mut path = stem.as_os_str().to_owned();
        path.push(ext);
        PathBuf::from(path)
    };
    let (ids, json) = (with(".u32"), with(".json"));
    std::fs::write(&ids, tokens)
        .with_context(|| format!("writing {}", ids.display()))?;
    let meta = serde_json::json!({"tokens": n, "requests": [[0, prompt.len(), n]]});
    std::fs::write(&json, serde_json::to_vec(&meta)?)
        .with_context(|| format!("writing {}", json.display()))?;
    Ok(())
}

/// Keep measured prompt and build identity consistent across plain, speculative,
/// batched and tail-prefill reports. Warm-up text never labels measured tokens.
fn add_metadata(report: &mut serde_json::Value, cli: &Cli, model_id: &str) {
    let (label, kind) = match &cli.prompt_text {
        Some(path) => (path.display().to_string(), "text_file"),
        None => ("synthetic".to_owned(), "u32_golden_ratio_hash_mod_vocab"),
    };
    report["meta"] = serde_json::json!({
        "engine": "lily",
        "model_id": model_id,
        "source_id": option_env!("LILY_BENCH_SOURCE_ID").unwrap_or("unknown"),
        "crate_version": env!("CARGO_PKG_VERSION"),
        "harness": "src/bin/lily-bench.rs",
    });
    let workload = &mut report["workload"];
    workload["prompt_len"] = cli.prompt_len.into();
    workload["prompt"] = label.into();
    workload["prompt_kind"] = kind.into();
}

fn write_report<M: LanguageModel>(
    cli: &Cli,
    mut report: serde_json::Value,
) -> Result<()> {
    add_metadata(&mut report, cli, M::served_id(&cli.model));
    std::fs::write(&cli.json_out, serde_json::to_vec_pretty(&report)?)?;
    Ok(())
}

/// The prompt: the synthetic sequence (token `i` is `i * 2654435761 mod
/// vocab`) or the first `prompt_len` tokens of `--prompt-text`.
fn prompt_tokens(cli: &Cli, vocab: u32) -> Result<Vec<u32>> {
    prompt_tokens_of(cli, vocab, cli.prompt_len)
}

/// The warm-up's prompt: `--warmup-text`'s first `--prompt-len` tokens, or
/// the measured prompt.
fn warmup_tokens(cli: &Cli, vocab: u32, prompt: &[u32]) -> Result<Vec<u32>> {
    match &cli.warmup_text {
        Some(path) => text_tokens(cli, Some(path), vocab, cli.prompt_len),
        None => Ok(prompt.to_vec()),
    }
}

/// [`prompt_tokens`] for `len` tokens.
fn prompt_tokens_of(cli: &Cli, vocab: u32, len: usize) -> Result<Vec<u32>> {
    text_tokens(cli, cli.prompt_text.as_ref(), vocab, len)
}

/// The first `len` tokens of `text` under the checkpoint's tokenizer, or
/// the synthetic sequence without one.
fn text_tokens(
    cli: &Cli,
    text: Option<&PathBuf>,
    vocab: u32,
    len: usize,
) -> Result<Vec<u32>> {
    let Some(path) = text else {
        let token = |index: usize| (index as u32).wrapping_mul(2_654_435_761) % vocab;
        return Ok((0..len).map(token).collect());
    };
    let text = std::fs::read_to_string(path)
        .map_err(|e| anyhow::anyhow!("reading {}: {e}", path.display()))?;
    let tokenizer = lily::tokenizer::Tokenizer::from_model_dir(&cli.model)?;
    // Tokenize a prefix long enough for the prompt (about four bytes per
    // token in code and prose), growing it if the estimate falls short.
    let mut bytes = (len * 6).min(text.len());
    loop {
        while bytes < text.len() && !text.is_char_boundary(bytes) {
            bytes += 1;
        }
        let mut ids = tokenizer.encode(&text[..bytes])?;
        if ids.len() >= len {
            ids.truncate(len);
            return Ok(ids);
        }
        ensure!(
            bytes < text.len(),
            "{} holds {} tokens, fewer than the {len} needed",
            path.display(),
            ids.len(),
        );
        bytes = (bytes * 2).min(text.len());
    }
}

fn fnv1a(tokens: &[u32]) -> u64 {
    tokens.iter().fold(0xcbf29ce484222325u64, |hash, token| {
        (hash ^ u64::from(*token)).wrapping_mul(0x100000001b3)
    })
}

/// Exits 75 when another lily instance holds the lock (`lily::instance`).
fn main() -> std::process::ExitCode {
    lily::init_vulkan_env();
    lily::instance::exit_code(run())
}

/// Sets [`Cli::drafts`] from `--drafts`, or its default when the flag is absent.
fn resolve_drafts(cli: &mut Cli) -> Result<()> {
    let dflash2_active = cli.dflash2.is_some()
        || std::env::var_os("LILY_DFLASH2").is_some_and(|v| !v.is_empty());
    cli.drafts = match cli.drafts_arg {
        Some(0) if cli.dflash2.is_some() => {
            anyhow::bail!("--dflash2 requires a nonzero --drafts count")
        }
        Some(n) => n,
        None if dflash2_active => 5,
        None => 0,
    };
    Ok(())
}

fn run() -> Result<()> {
    let mut cli = Cli::parse();
    lily::env_tuning::log_active_overrides();
    resolve_drafts(&mut cli)?;
    let _activity = lily::activity::Activity::begin("lily-bench");
    if let Some(ref url) = cli.auto_wire {
        if lily::registry::needs_auto_wire(&cli.model) {
            let api_key = std::env::var("LILY_WIRE_API_KEY").ok();
            let mut synth = lily::graph_ir::OpenAiHttpSynthesizer::new(url.clone())
                .with_model(cli.auto_wire_model.clone())
                .with_api_key(api_key);
            let opts = lily::graph_ir::WireOptions {
                max_rounds: cli.auto_wire_max_rounds,
                out_path: None,
            };
            let outcome =
                lily::graph_ir::auto_wire_with_options(&cli.model, &mut synth, opts)
                    .with_context(|| {
                        format!("--auto-wire failed for {}", cli.model.display())
                    })?;
            eprintln!(
                "auto-wired {} in {} round(s): {} tensors consumed, {} skipped, {} fused group(s) ({} dispatches saved/layer) -> {}",
                outcome.optimized_spec.name,
                outcome.rounds_used,
                outcome.validated.consumed_tensors,
                outcome.validated.skipped_tensors,
                outcome.optimization.fused_groups,
                outcome.optimization.dispatches_saved_per_layer,
                outcome.output_path.display()
            );
        } else {
            eprintln!(
                "--auto-wire skipped for {} (already has lily-graph.json or uses a native backend)",
                cli.model.display()
            );
        }
    }
    let params = if cli.sample {
        SamplingParams {
            seed: cli.seed,
            ..lily::registry::sampling_defaults(&cli.model, &Default::default())?
        }
    } else {
        SamplingParams::greedy()
    };
    SAMPLER.set(params).expect("sampler set once");
    lily::dispatch_generation_model!(
        checkpoint_model_type(&cli.model)?.as_str(),
        |M| bench::<M>(&cli),
        |other| anyhow::bail!("unsupported model_type {other:?}"),
    )
}

/// The sampler every draw in this process uses, set once from the CLI.
static SAMPLER: OnceLock<SamplingParams> = OnceLock::new();

fn sampler() -> &'static SamplingParams {
    SAMPLER.get().expect("sampler set before the model loads")
}

fn draw(step: usize) -> Draw<'static> {
    Draw { params: sampler(), step }
}

/// Aggregates the recorded pass profiles by label and kernel: calls and GPU
/// ms per pass, share of the summed kernel time (sorted by time), then the
/// summed kernel time and the mean pass span per pass. Every label has one
/// pass per step of its kind (decode, verify, draft), so "per pass" reads as
/// "per step". Prints the tables and returns them for the JSON report.
fn kernel_profile_report(passes: &[PassProfile]) -> serde_json::Value {
    let mut labels: Vec<&'static str> = Vec::new();
    for pass in passes {
        if !labels.contains(&pass.label) {
            labels.push(pass.label);
        }
    }
    let mut tables = Vec::with_capacity(labels.len());
    for label in labels {
        let group: Vec<&PassProfile> =
            passes.iter().filter(|pass| pass.label == label).collect();
        let count = group.len() as f64;
        let mut by_kernel: HashMap<&'static str, (usize, f64)> = HashMap::new();
        let (mut dispatches, mut kernel_secs, mut span_secs) = (0usize, 0.0f64, 0.0f64);
        for pass in &group {
            span_secs += pass.span_secs;
            for sample in &pass.kernels {
                dispatches += 1;
                kernel_secs += sample.gpu_secs;
                let entry = by_kernel.entry(sample.name).or_insert((0, 0.0));
                entry.0 += 1;
                entry.1 += sample.gpu_secs;
            }
        }
        let mut rows: Vec<(&str, usize, f64)> = by_kernel
            .into_iter()
            .map(|(name, (calls, secs))| (name, calls, secs))
            .collect();
        rows.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(b.0)));
        let share = |secs: f64| {
            if kernel_secs > 0.0 { 100.0 * secs / kernel_secs } else { 0.0 }
        };
        eprintln!(
            "kernel profile [{label}]: {} passes, {:.1} dispatches/pass",
            group.len(),
            dispatches as f64 / count
        );
        eprintln!("  {:>9}  {:>6}  {:>10}  kernel", "ms/pass", "share", "calls/pass");
        for (name, calls, secs) in &rows {
            eprintln!(
                "  {:>9.3}  {:>5.1}%  {:>10.1}  {name}",
                secs / count * 1e3,
                share(*secs),
                *calls as f64 / count
            );
        }
        eprintln!(
            "  kernels sum {:.3} ms/pass | mean pass span {:.3} ms/pass | between command buffers {:.3} ms/pass",
            kernel_secs / count * 1e3,
            span_secs / count * 1e3,
            (span_secs - kernel_secs) / count * 1e3
        );
        // Per pass (a prefill label has one pass per chunk, in completion
        // order): the kernels' GPU ms, so growth with context depth shows.
        let per_pass: Vec<serde_json::Value> = group
            .iter()
            .map(|pass| {
                let mut ms: HashMap<&'static str, f64> = HashMap::new();
                for sample in &pass.kernels {
                    *ms.entry(sample.name).or_insert(0.0) += sample.gpu_secs * 1e3;
                }
                serde_json::json!(ms)
            })
            .collect();
        if group.len() > 1 {
            let (first, last) = (&per_pass[0], &per_pass[group.len() - 1]);
            let ms = |pass: &serde_json::Value, name: &str| {
                pass.get(name).and_then(serde_json::Value::as_f64).unwrap_or(0.0)
            };
            eprintln!("  first vs last pass, ms (kernels over 1 ms in either):");
            for (name, _, _) in &rows {
                let (a, b) = (ms(first, name), ms(last, name));
                if a.max(b) >= 1.0 {
                    eprintln!("  {a:>9.3}  {b:>9.3}  {:>+8.3}  {name}", b - a);
                }
            }
        }
        tables.push(serde_json::json!({
            "label": label,
            "passes": group.len(),
            "per_pass_ms": per_pass,
            "dispatches_per_pass": dispatches as f64 / count,
            "kernel_sum_ms_per_pass": kernel_secs / count * 1e3,
            "pass_span_ms_per_pass": span_secs / count * 1e3,
            "kernels": rows.iter().map(|(name, calls, secs)| serde_json::json!({
                "kernel": name,
                "calls_per_pass": *calls as f64 / count,
                "ms_per_pass": secs / count * 1e3,
                "share_pct": share(*secs),
            })).collect::<Vec<_>>(),
        }));
    }
    serde_json::Value::Array(tables)
}

/// A point of the loop's host work in the backend's trace (`LILY_VK_TRACE`).
fn mark(name: &'static str) {
    lily::metal::trace::mark(name);
}

/// Encodes, prepares and commits one step (no lookahead): the warm-up cadence.
fn submit_step<'a, M: LanguageModel>(
    model: &M,
    ctx: &'a MetalContext,
    state: &mut M::State,
    scratch: &M::Scratch,
    slot_in: usize,
    step: usize,
) -> Result<PendingPass<'a>> {
    let token = scratch.next_token().view(slot_in, &[1])?.to_u32()?[0];
    lily::engine::submit_decode(model, ctx, state, scratch, slot_in, token, draw(step))
}

/// Models that submit intermediate work while encoding must wait for the
/// previous draw before they can start the next step.
enum NextStep<'a> {
    Parked(PendingPass<'a>),
    Encoded(EncodedPass<'a>),
    Deferred(&'a MetalContext),
}

fn stage_next<'a, M: LanguageModel>(
    model: &M,
    ctx: &'a MetalContext,
    state: &mut M::State,
    scratch: &M::Scratch,
    index: usize,
    parking: bool,
) -> Result<NextStep<'a>> {
    let draw = draw(index + 1);
    if model.uses_adaptive_decode() {
        Ok(NextStep::Deferred(ctx))
    } else if parking {
        let pass = model
            .encode_parked_step(ctx, state, scratch, index % 2, (index + 1) % 2, draw)?
            .commit()?;
        state.advance(1);
        Ok(NextStep::Parked(pass))
    } else {
        Ok(NextStep::Encoded(model.encode_decode_step(
            ctx,
            state,
            scratch,
            index % 2,
            (index + 1) % 2,
            draw,
        )?))
    }
}

/// Reads the token of the completed step `index`, stages its inputs and lets
/// the next step go: releases the parked pass or commits the encoded one.
fn deliver<'a, M: LanguageModel>(
    model: &M,
    state: &mut M::State,
    scratch: &M::Scratch,
    index: usize,
    staged: NextStep<'a>,
    prepare_secs: &mut Vec<f64>,
) -> Result<(u32, PendingPass<'a>)> {
    mark("deliver");
    let token = scratch.next_token().view(index % 2, &[1])?.to_u32()?[0];
    let mut prepare = |state: &mut M::State| {
        let started = Instant::now();
        let ready = model.prepare_step_inputs(state, scratch, token);
        prepare_secs.push(started.elapsed().as_secs_f64());
        mark("prepared");
        ready
    };
    let next = match staged {
        NextStep::Deferred(ctx) => lily::engine::submit_decode(
            model,
            ctx,
            state,
            scratch,
            index % 2,
            token,
            draw(index + 1),
        )?,
        NextStep::Parked(pass) => {
            let ready = prepare(state);
            // Release even on a staging error. Dropping the pass waits.
            model.release_parked(scratch)?;
            ready?;
            pass
        }
        NextStep::Encoded(encoded) => {
            prepare(state)?;
            let pass = encoded.commit()?;
            state.advance(1);
            pass
        }
    };
    mark("released");
    Ok((token, next))
}

/// The load every mode shares.
fn load_options(cli: &Cli) -> Result<LoadOptions> {
    Ok(LoadOptions {
        mtp_drafts: cli.drafts,
        vision: lily::engine::resolve_vision_mode(cli.vision, cli.no_vision)?,
        dflash2: cli.dflash2.clone(),
        loop_sidecar: lily::engine::sidecar::LoopSidecarOptions::from_cli_and_env(
            cli.loop_sidecar.clone(),
            cli.loop_passes,
            cli.loop_adaptive,
            None,
            None,
        )?,
        memory_limit: lily::engine::memory_limit_bytes(
            cli.memory_limit_gb,
            cli.memory_gb,
        )?,
        expert_usage_out: cli.expert_usage_out.clone(),
        kv_format: cli.kv_cache,
        ngram_checkpoint: cli.ngram_checkpoint.clone(),
        repack_q8: cli.repack_q8,
        repack_q4k: cli.repack_q4k,
        lora: cli.lora.clone(),
        cached_states: cli.cached_states,
        // No mode takes a session snapshot, and speculative rollback runs on
        // the live state and scratch. The server's default count would only
        // take room from the fit under a memory limit.
        session_checkpoints: Some(0),
        ..LoadOptions::default()
    })
}

fn bench<M: LanguageModel>(cli: &Cli) -> Result<()> {
    ensure!(cli.prompt_len > 0, "--prompt-len must be positive");
    ensure!(cli.decode_steps > 0, "--decode-steps must be positive");
    ensure!(
        cli.tokens_out.is_none() || cli.batch_rows.is_none(),
        "--tokens-out writes one session's tokens: not with --batch-rows"
    );
    if let Some(stem) = &cli.tokens_out {
        // Checked before the load, so a typo does not cost a run.
        let dir = stem.parent().filter(|d| !d.as_os_str().is_empty());
        ensure!(
            dir.is_none_or(Path::is_dir),
            "--tokens-out {}: no such directory",
            stem.display()
        );
    }
    let max_seq = cli
        .prompt_len
        .checked_add(cli.decode_steps)
        .and_then(|tokens| tokens.checked_add(1))
        .ok_or_else(|| anyhow::anyhow!("benchmark token budget overflow"))?;
    let limit = M::KERNEL_CONTEXT;
    ensure!(max_seq <= limit, "benchmark exceeds model window {limit}");
    if let Some(tail) = cli.tail_len {
        tail_total::<M>(cli, tail)?;
    }

    let mut ctx = if cli.kernel_profile {
        MetalContext::new_with_profile(true)?
    } else {
        MetalContext::new()?
    };
    let model = lily::engine::load_for_inference::<M>(
        &mut ctx,
        &cli.model,
        &load_options(cli)?,
    )?;
    let window = model.max_position_embeddings();
    let needed = match cli.tail_len {
        Some(tail) if cli.batch_rows.is_none() => tail_total::<M>(cli, tail)?
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("benchmark token budget overflow"))?,
        _ => max_seq,
    };
    ensure!(
        needed <= window,
        "benchmark needs {needed} tokens, model supports {window}"
    );
    if cli.ngram_preload {
        let started = Instant::now();
        let bytes = model.warm_storage(false)?;
        eprintln!(
            "paged weights: {:.1} GB resident after preload in {:.1}s",
            bytes as f64 / 1e9,
            started.elapsed().as_secs_f64()
        );
    }
    if let Some(rows) = cli.batch_rows {
        return bench_batched(cli, &ctx, &model, rows);
    }
    if let Some(tail) = cli.tail_len {
        return bench_tail(cli, &ctx, &model, tail);
    }
    if cli.drafts > 0 {
        return bench_speculative(cli, &ctx, &model);
    }
    let vocab = u32::try_from(model.vocab_size())?;
    let prompt = prompt_tokens(cli, vocab)?;
    let warm_prompt = warmup_tokens(cli, vocab, &prompt)?;
    let mut scratch = model.new_scratch_with_capacity(&ctx, max_seq)?;

    // Warm both draw slots. Each host read of a slot follows the GPU write.
    {
        scratch.begin_request();
        let mut warm_state = model.new_state(&ctx, cli.prompt_len + 2)?;
        model.prefill(
            &ctx,
            &mut warm_state,
            &mut scratch,
            &warm_prompt,
            Some(draw(0)),
        )?;
        let first = submit_step(&model, &ctx, &mut warm_state, &scratch, 0, 1)?;
        first.wait()?;
        let lookahead = submit_step(&model, &ctx, &mut warm_state, &scratch, 1, 2)?;
        lookahead.wait()?;
    }
    if ctx.profiling() {
        // The tables cover the measured passes only.
        profile::take();
    }

    let mut state = model.new_state(&ctx, max_seq)?;
    scratch.begin_request();
    let cache_before = model.expert_cache_stats();
    let prefill_start = Instant::now();
    model.prefill(&ctx, &mut state, &mut scratch, &prompt, Some(draw(0)))?;
    let cache_after_prefill = model.expert_cache_stats();

    // Production cadence: the next step is encoded while the previous one
    // runs. With parking (the server's protocol) it is also committed right
    // away and released once its input token has been read back and staged;
    // otherwise it is committed at that point.
    // Submit the first decode before token delivery and cadence timing.
    let parking = model.supports_parking();
    let mut pending = submit_step(&model, &ctx, &mut state, &scratch, 0, 1)?;
    let first_token_id = scratch.next_token().view(0, &[1])?.to_u32()?[0];
    let prefill_secs = prefill_start.elapsed().as_secs_f64();
    let decode_start = Instant::now();
    let mut previous_delivery = decode_start;
    let mut decode_intervals = Vec::with_capacity(cli.decode_steps);
    let mut completed_passes =
        if cli.gpu_timing { Vec::with_capacity(cli.decode_steps) } else { Vec::new() };
    let mut token_ids = Vec::with_capacity(cli.decode_steps);
    let mut prepare_secs = Vec::with_capacity(cli.decode_steps);
    // (woke after the previous pass, released/committed the next one), Metal clock.
    let mut host_marks: Vec<(f64, f64)> = Vec::with_capacity(cli.decode_steps);
    // LILY_PROBE_ARRIVAL: a poller records when each parked pass reaches its
    // wait and when it resumed (the model raises two events around the wait).
    let arrivals: Arc<Mutex<Vec<(u64, f64)>>> = Arc::new(Mutex::new(Vec::new()));
    let stop_poller = Arc::new(AtomicBool::new(false));
    let resumes: Arc<Mutex<Vec<(u64, f64)>>> = Arc::new(Mutex::new(Vec::new()));
    let poller = scratch
        .arrival_probe()
        .cloned()
        .zip(scratch.resumed_probe().cloned())
        .map(|(arrival, resumed)| {
            let (arrivals, resumes, stop) =
                (Arc::clone(&arrivals), Arc::clone(&resumes), Arc::clone(&stop_poller));
            std::thread::spawn(move || {
                let (mut last_a, mut last_r) =
                    (arrival.signaled_value(), resumed.signaled_value());
                while !stop.load(Ordering::Relaxed) {
                    let a = arrival.signaled_value();
                    if a != last_a {
                        arrivals.lock().expect("arrivals").push((a, host_secs()));
                        last_a = a;
                    }
                    let r = resumed.signaled_value();
                    if r != last_r {
                        resumes.lock().expect("resumes").push((r, host_secs()));
                        last_r = r;
                    }
                    std::hint::spin_loop();
                }
            })
        });
    for index in 1..cli.decode_steps {
        let levels_before = profile::levels();
        mark("stage");
        let staged = stage_next(&model, &ctx, &mut state, &scratch, index, parking)?;
        mark("staged");
        if cli.gpu_timing && index == 1 {
            eprintln!("levels per step: {}", profile::levels() - levels_before);
        }
        let completed = if cli.gpu_timing {
            Some(pending.wait_retain_polled()?)
        } else {
            pending.wait_polled()?;
            None
        };
        let woke = if cli.gpu_timing { host_secs() } else { 0.0 };
        let (token, next) =
            deliver(&model, &mut state, &scratch, index, staged, &mut prepare_secs)?;
        if cli.gpu_timing {
            host_marks.push((woke, host_secs()));
        }
        token_ids.push(token);
        let delivered = Instant::now();
        decode_intervals
            .push(delivered.duration_since(previous_delivery).as_secs_f64());
        if let Some(completed) = completed {
            completed_passes.push(completed);
        }
        previous_delivery = delivered;
        pending = next;
    }
    // Stage the final lookahead inside the cadence timer, then drain it outside.
    let staged =
        stage_next(&model, &ctx, &mut state, &scratch, cli.decode_steps, parking)?;
    let completed = if cli.gpu_timing {
        Some(pending.wait_retain()?)
    } else {
        pending.wait()?;
        None
    };
    let (token, lookahead) = deliver(
        &model,
        &mut state,
        &scratch,
        cli.decode_steps,
        staged,
        &mut prepare_secs,
    )?;
    token_ids.push(token);
    let delivered = Instant::now();
    decode_intervals.push(delivered.duration_since(previous_delivery).as_secs_f64());
    if let Some(completed) = completed {
        completed_passes.push(completed);
    }
    let decode_secs = delivered.duration_since(decode_start).as_secs_f64();
    let lookahead_completed = if cli.gpu_timing {
        Some(lookahead.wait_retain()?)
    } else {
        lookahead.wait()?;
        None
    };
    stop_poller.store(true, Ordering::Relaxed);
    if let Some(poller) = poller {
        let _ = poller.join();
    }
    let arrival_marks: Vec<(u64, f64)> = arrivals.lock().expect("arrivals").clone();
    let resume_marks: Vec<(u64, f64)> = resumes.lock().expect("resumes").clone();

    // Diagnostic timestamp queries are intentionally outside the production
    // cadence timer. The default path retains no completed command buffers.
    let mut gpu_passes = Vec::with_capacity(completed_passes.len());
    for completed in completed_passes {
        let gpu = completed.timing()?;
        gpu_passes.push(serde_json::json!({
            "start_secs": gpu.gpu_start_secs,
            "end_secs": gpu.gpu_end_secs,
            "wall_secs": gpu.gpu_end_secs - gpu.gpu_start_secs,
        }));
    }
    let lookahead_gpu =
        lookahead_completed.map(|completed| completed.timing()).transpose()?;
    let kernel_profile =
        ctx.profiling().then(|| kernel_profile_report(&profile::take()));
    let token_digest = fnv1a(&token_ids);

    let report = serde_json::json!({
        "schema_version": 1,
        "capabilities": lily::engine::Capabilities::of(&model, max_seq, 0),
        "workload": {
            "decode_steps": cli.decode_steps,
            "decode_mode": if model.uses_adaptive_decode() { "production_serial" } else if parking { "production_depth2_parked" } else { "production_depth2_concurrent" }, "sampling": if cli.sample { "server_defaults" } else { "greedy" }, "seed": cli.seed,
            "gpu_timing_diagnostic": cli.gpu_timing,
            "kernel_profile_diagnostic": ctx.profiling(),
        },
        "results": {
            "prefill": {
                "wall_secs": prefill_secs,
                "tok_s": cli.prompt_len as f64 / prefill_secs,
                "first_token_id": first_token_id,
            },
            "decode": {
                "wall_secs": decode_secs,
                "tok_s": cli.decode_steps as f64 / decode_secs,
                "step_wall_secs": decode_intervals,
                "gpu_passes": gpu_passes,
                "host_marks": host_marks.iter().map(|(woke, committed)| serde_json::json!({
                    "woke_secs": woke,
                    "committed_secs": committed,
                })).collect::<Vec<_>>(),
                "arrival_marks": arrival_marks.iter().map(|(value, secs)| serde_json::json!({
                    "value": value,
                    "secs": secs,
                })).collect::<Vec<_>>(),
                "resume_marks": resume_marks.iter().map(|(value, secs)| serde_json::json!({
                    "value": value,
                    "secs": secs,
                })).collect::<Vec<_>>(),
                "lookahead_gpu_pass": lookahead_gpu.map(|gpu| serde_json::json!({
                    "start_secs": gpu.gpu_start_secs,
                    "end_secs": gpu.gpu_end_secs,
                    "wall_secs": gpu.gpu_end_secs - gpu.gpu_start_secs,
                })),
                "token_digest": format!("{token_digest:016x}"),
                "token_ids": &token_ids,
                "kernel_profile": kernel_profile,
            },
        },
    });
    write_report::<M>(cli, report)?;
    // After the report, so a bad `--tokens-out` cannot lose a finished run.
    if let Some(stem) = &cli.tokens_out {
        let drawn: Vec<u32> =
            std::iter::once(first_token_id).chain(token_ids.iter().copied()).collect();
        write_tokens(stem, &prompt, &drawn)?;
    }
    if let (Some(s0), Some(s1), Some(s2)) =
        (cache_before, cache_after_prefill, model.expert_cache_stats())
    {
        eprintln!(
            "expert cache: prefill: {}; decode: {}",
            s1.since(s0).describe(),
            s2.since(s1).describe()
        );
    }
    prepare_secs.sort_by(f64::total_cmp);
    if let Some(median) = prepare_secs.get(prepare_secs.len() / 2) {
        eprintln!(
            "host prepare per step: median {:.3} ms, max {:.3} ms",
            median * 1e3,
            prepare_secs.last().copied().unwrap_or(0.0) * 1e3
        );
    }
    eprintln!(
        "prefill: {} tok in {:.6}s ({:.1} tok/s) | decode: {} steps in {:.6}s ({:.1} tok/s) | digest={token_digest:016x}",
        cli.prompt_len,
        prefill_secs,
        cli.prompt_len as f64 / prefill_secs,
        cli.decode_steps,
        decode_secs,
        cli.decode_steps as f64 / decode_secs,
    );
    Ok(())
}

/// The tokens a `--tail-len` run prefills: the context and `--tails` + 1
/// chunks (the first is not measured), within the model window.
fn tail_total<M: LanguageModel>(cli: &Cli, tail: usize) -> Result<usize> {
    ensure!(tail > 0, "--tail-len must be positive");
    ensure!(cli.tails > 0, "--tails must be positive");
    let limit = M::KERNEL_CONTEXT;
    let total = cli
        .tails
        .checked_add(1)
        .and_then(|chunks| chunks.checked_mul(tail))
        .and_then(|chunks| chunks.checked_add(cli.prompt_len))
        .filter(|&total| total < limit);
    total.ok_or_else(|| {
        anyhow::anyhow!("context and tails exceed the model window {limit}")
    })
}

/// [`Cli::tail_len`]: the prefill of `tail`-token chunks after a
/// `--prompt-len` context.
fn bench_tail<M: LanguageModel>(
    cli: &Cli,
    ctx: &MetalContext,
    model: &M,
    tail: usize,
) -> Result<()> {
    let total = tail_total::<M>(cli, tail)?;
    let chunks = cli.tails + 1;
    let vocab = u32::try_from(model.vocab_size())?;
    let tokens = prompt_tokens_of(cli, vocab, total)?;
    let mut scratch = model.new_scratch_with_capacity(ctx, total + 1)?;
    let mut state = model.new_state(ctx, total + 1)?;
    scratch.begin_request();
    let started = Instant::now();
    model.prefill(
        ctx,
        &mut state,
        &mut scratch,
        &tokens[..cli.prompt_len],
        Some(draw(0)),
    )?;
    let context_secs = started.elapsed().as_secs_f64();
    if ctx.profiling() {
        profile::take();
    }
    let mut secs = Vec::with_capacity(chunks);
    for (i, chunk) in tokens[cli.prompt_len..].chunks(tail).enumerate() {
        if i == 1 && ctx.profiling() {
            // The tables cover the measured chunks only.
            profile::take();
        }
        let started = Instant::now();
        model.prefill(ctx, &mut state, &mut scratch, chunk, Some(draw(i + 1)))?;
        secs.push(started.elapsed().as_secs_f64());
    }
    if ctx.profiling() {
        kernel_profile_report(&profile::take());
    }
    let mut measured = secs[1..].to_vec();
    measured.sort_by(f64::total_cmp);
    let median = measured[measured.len() / 2];
    let list: Vec<String> = secs.iter().map(|s| format!("{:.1}", s * 1e3)).collect();
    println!(
        "tail prefill: context {} tok in {:.3}s; {} x {tail} tok after it: {} ms (first left out) | median {:.1} ms ({:.1} tok/s)",
        cli.prompt_len,
        context_secs,
        chunks,
        list.join(" "),
        median * 1e3,
        tail as f64 / median
    );
    let report = serde_json::json!({
        "context_tokens": cli.prompt_len,
        "tail_tokens": tail,
        "tail_ms": secs.iter().map(|s| s * 1e3).collect::<Vec<_>>(),
        "median_ms": median * 1e3,
    });
    write_report::<M>(cli, report)?;
    Ok(())
}

/// Greedy speculative decoding: prefill, then `decode_steps` tokens through
/// the draft head, reporting tokens per second and the acceptance rate.
fn bench_speculative<M: LanguageModel>(
    cli: &Cli,
    ctx: &MetalContext,
    model: &M,
) -> Result<()> {
    ensure!(model.max_drafts() > 0, "this checkpoint has no draft head");
    let max_seq = cli.prompt_len
        + cli.decode_steps
        + 2 * cli.drafts.max(model.max_copy_drafts())
        + 2;
    let vocab = u32::try_from(model.vocab_size())?;
    let prompt = prompt_tokens(cli, vocab)?;
    let warm_prompt = warmup_tokens(cli, vocab, &prompt)?;
    let mut scratch = model.new_scratch_with_capacity(ctx, max_seq)?;
    let never_stop = |_: u32| false;
    let mut run =
        |steps: usize, prompt: &[u32]| -> Result<(f64, f64, usize, usize, Vec<u32>)> {
            let mut state = model.new_state(ctx, max_seq)?;
            scratch.begin_request();
            let cache_before = model.expert_cache_stats();
            let prefill_start = Instant::now();
            model.prefill(ctx, &mut state, &mut scratch, prompt, Some(draw(0)))?;
            let first = scratch.next_token().view(0, &[1])?.to_u32()?[0];
            let prefill_secs = prefill_start.elapsed().as_secs_f64();
            let cache_after_prefill = model.expert_cache_stats();
            let mut tokens = vec![first];
            let decode_start = Instant::now();
            let outcome = lily::generate::speculate_with_prompt(
                ctx,
                model,
                &mut state,
                &mut scratch,
                sampler(),
                cli.drafts,
                steps + 1,
                &mut tokens,
                prompt,
                &never_stop,
                &mut |_| Ok(true),
            )?;
            let decode_secs = decode_start.elapsed().as_secs_f64();
            if let (Some(s0), Some(s1), Some(s2)) =
                (cache_before, cache_after_prefill, model.expert_cache_stats())
            {
                eprintln!(
                    "expert cache: prefill: {}; decode: {}",
                    s1.since(s0).describe(),
                    s2.since(s1).describe()
                );
            }
            Ok((prefill_secs, decode_secs, outcome.drafted, outcome.accepted, tokens))
        };
    // Warm-up compiles the pipelines for every shape the loop uses.
    run(4, &warm_prompt)?;
    if ctx.profiling() {
        // The tables cover the measured run only.
        profile::take();
    }
    let (prefill_secs, decode_secs, drafted, accepted, tokens) =
        run(cli.decode_steps, &prompt)?;
    let kernel_profile =
        ctx.profiling().then(|| kernel_profile_report(&profile::take()));
    let generated = tokens.len() - 1;
    let digest = fnv1a(&tokens[1..]);
    let report = serde_json::json!({
        "schema_version": 1,
        "capabilities": lily::engine::Capabilities::of(model, max_seq, 0),
        "workload": {
            "decode_steps": cli.decode_steps,
            "decode_mode": format!("speculative_{}_drafts", cli.drafts),
            "sampling": if cli.sample { "server_defaults" } else { "greedy" },
            "seed": cli.seed,
            "kernel_profile_diagnostic": ctx.profiling(),
        },
        "results": {
            "prefill": {"wall_secs": prefill_secs, "tok_s": cli.prompt_len as f64 / prefill_secs},
            "decode": {
                "wall_secs": decode_secs,
                "tokens": generated,
                "tok_s": generated as f64 / decode_secs,
                "drafted": drafted,
                "accepted": accepted,
                "token_digest": format!("{digest:016x}"),
                "token_ids": &tokens[1..],
                "kernel_profile": kernel_profile,
            },
        },
    });
    write_report::<M>(cli, report)?;
    if let Some(stem) = &cli.tokens_out {
        write_tokens(stem, &prompt, &tokens)?;
    }
    eprintln!(
        "prefill: {} tok in {:.3}s ({:.1} tok/s) | speculative decode ({} drafts): {} tokens in {:.3}s ({:.1} tok/s), {}/{} drafts accepted ({:.1}%) | digest={digest:016x}",
        cli.prompt_len,
        prefill_secs,
        cli.prompt_len as f64 / prefill_secs,
        cli.drafts,
        generated,
        decode_secs,
        generated as f64 / decode_secs,
        accepted,
        drafted,
        100.0 * accepted as f64 / drafted.max(1) as f64,
    );
    Ok(())
}

/// The median of `values` (0 for none).
fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(0.0)
}

/// The rows of a batched bench step, row `r` in slot `r`, each feeding its
/// last draw; with `ahead` 1, of the step parked behind the one whose draws
/// are not taken yet (the token is then not read).
fn bench_rows<'r, S>(
    states: &'r mut [S],
    tokens: &[Vec<u32>],
    ahead: usize,
) -> Vec<BatchRow<'r, S>> {
    states
        .iter_mut()
        .zip(tokens)
        .enumerate()
        .map(|(slot, (state, drawn))| BatchRow {
            state,
            token: *drawn.last().expect("a row has drawn"),
            draw: draw(drawn.len() + ahead),
            slot,
        })
        .collect()
}

/// The server's batched decode step over `rows` sessions
/// (`--batch-rows`): prefill each, then `--decode-steps` steps of all rows
/// together, greedy or `--sample`d, each step after the first committed
/// parked behind the one before it as the server's scheduler does within a
/// stretch, or with `--no-park` each step waited for before the next one is
/// staged. Reports aggregate and per-row tokens per second, the time from
/// one step's draws to the next one's and, with `--gpu-timing`, the median
/// of every phase of a step (`RowsStepPhases`) and of the GPU's idle gap
/// between two passes; with `--kernel-profile`, the per-kernel table of the
/// `decode rows` pass.
fn bench_batched<M: LanguageModel>(
    cli: &Cli,
    ctx: &MetalContext,
    model: &M,
    rows: usize,
) -> Result<()> {
    ensure!(model.max_batch_rows() > 0, "this load cannot batch GPU rows");
    ensure!(
        (1..=model.max_batch_rows()).contains(&rows),
        "--batch-rows takes 1 to {} for this model",
        model.max_batch_rows()
    );
    let max_seq = cli.prompt_len + cli.decode_steps + 2;
    let vocab = u32::try_from(model.vocab_size())?;
    // Row `r`'s prompt: tokens `r * prompt_len ..` of one long sequence.
    let all = prompt_tokens_of(cli, vocab, cli.prompt_len * rows)?;
    let prompts: Vec<&[u32]> = all.chunks(cli.prompt_len).collect();
    let mut scratch = model.new_scratch_with_capacity(ctx, max_seq)?;
    // Each prefill draws into next_token[0]: read it before the next one.
    let prefill_all =
        |scratch: &mut M::Scratch| -> Result<(Vec<M::State>, Vec<u32>, f64)> {
            let started = Instant::now();
            let mut states = Vec::with_capacity(rows);
            let mut firsts = Vec::with_capacity(rows);
            for (slot, prompt) in prompts.iter().enumerate() {
                scratch.begin_request();
                let mut state = model.new_state(ctx, max_seq)?;
                model.prefill(ctx, &mut state, scratch, prompt, Some(draw(0)))?;
                if sampler().uses_penalties() {
                    model.move_sampler_counts(
                        ctx,
                        scratch,
                        CountsSlot::Engine,
                        CountsSlot::Batch(slot),
                    )?;
                }
                firsts.push(scratch.next_token().view(0, &[1])?.to_u32()?[0]);
                states.push(state);
            }
            Ok((states, firsts, started.elapsed().as_secs_f64()))
        };
    let park = model.supports_rows_parking() && !cli.no_park;
    // `steps` batched steps over `states`, each draw appended to its row:
    // parked behind each other (the first committed unparked, the last not
    // followed by a parked one, as a stretch of the server's scheduler), or
    // one at a time. Returns, per step, the time from the previous step's
    // draws (or the call) to its own, and the steps' timings under
    // `--gpu-timing`.
    let run_steps = |scratch: &mut M::Scratch,
                     states: &mut [M::State],
                     tokens: &mut [Vec<u32>],
                     steps: usize|
     -> Result<(Vec<f64>, Vec<RowsStepTiming>)> {
        let timed = cli.gpu_timing;
        let batch = bench_rows::<M::State>;
        let take = |tokens: &mut [Vec<u32>], draws: Vec<u32>| {
            for (drawn, token) in tokens.iter_mut().zip(draws) {
                drawn.push(token);
            }
        };
        let mut walls = Vec::with_capacity(steps);
        let mut timings = Vec::new();
        let mut last = Instant::now();
        let mut lap = |walls: &mut Vec<f64>| {
            let now = Instant::now();
            walls.push((now - last).as_secs_f64());
            last = now;
        };
        if !park {
            for _ in 0..steps {
                let (draws, timing) = if timed {
                    model.decode_rows_timed(
                        ctx,
                        scratch,
                        &mut batch(states, tokens, 0),
                    )?
                } else {
                    (
                        model.decode_rows(
                            ctx,
                            scratch,
                            &mut batch(states, tokens, 0),
                        )?,
                        None,
                    )
                };
                take(tokens, draws);
                timings.extend(timing);
                lap(&mut walls);
            }
            return Ok((walls, timings));
        }
        let mut current =
            model.commit_rows(ctx, scratch, &mut batch(states, tokens, 0), timed)?;
        for i in 0..steps {
            let next = if i + 1 < steps {
                let rows = &mut batch(states, tokens, 1);
                Some(model.park_rows(ctx, scratch, rows, &current, timed)?)
            } else {
                None
            };
            let (draws, timing) = model.finish_rows(scratch, current)?;
            take(tokens, draws);
            timings.extend(timing);
            lap(&mut walls);
            let Some(mut next) = next else { break };
            model.release_rows(scratch, &mut next, &mut batch(states, tokens, 0))?;
            current = next;
        }
        Ok((walls, timings))
    };

    // Warm-up: the same row count compiles every shape the steps use.
    {
        let (mut states, firsts, _) = prefill_all(&mut scratch)?;
        let mut tokens: Vec<Vec<u32>> = firsts.into_iter().map(|t| vec![t]).collect();
        run_steps(&mut scratch, &mut states, &mut tokens, 2)?;
    }
    if ctx.profiling() {
        profile::take();
    }

    let (mut states, firsts, prefill_secs) = prefill_all(&mut scratch)?;
    let mut tokens: Vec<Vec<u32>> = firsts.into_iter().map(|t| vec![t]).collect();
    let decode_start = Instant::now();
    let (step_wall, timings) =
        run_steps(&mut scratch, &mut states, &mut tokens, cli.decode_steps)?;
    let decode_secs = decode_start.elapsed().as_secs_f64();
    let kernel_profile =
        ctx.profiling().then(|| kernel_profile_report(&profile::take()));

    let generated = rows * cli.decode_steps;
    let phases: Vec<RowsStepPhases> = timings.iter().map(|t| t.phases()).collect();
    let med = |f: fn(&RowsStepPhases) -> f64| median(phases.iter().map(f).collect());
    // Unparked: host time between one step's end and the next one's start
    // (the scheduler's own bookkeeping, here the loop's). Parked steps
    // begin before the one ahead of them ends.
    let between_ms = (!park).then(|| {
        median(timings.windows(2).map(|w| (w[1].began - w[0].ended) * 1e3).collect())
    });
    // The GPU's idle time between two consecutive passes: the host round
    // trip unparked, what is left of it parked.
    let gpu_gap_ms = median(
        timings
            .windows(2)
            .map(|w| (w[1].gpu.gpu_start_secs - w[0].gpu.gpu_end_secs) * 1e3)
            .collect(),
    );
    let phase_medians = (!phases.is_empty()).then(|| {
        serde_json::json!({
            "stage_ms": med(|p| p.stage_ms),
            "encode_ms": med(|p| p.encode_ms),
            "commit_ms": med(|p| p.commit_ms),
            "submit_ms": med(|p| p.submit_ms),
            "gpu_ms": med(|p| p.gpu_ms),
            "wake_ms": med(|p| p.wake_ms),
            "finish_ms": med(|p| p.finish_ms),
            "between_steps_ms": between_ms,
            "gpu_gap_ms": gpu_gap_ms,
            // `began` to `ended`; parked steps overlap the step before.
            "step_wall_ms": median(timings.iter().map(|t| t.wall_ms()).collect()),
            // One step's end to the next one's: the cadence the rows see,
            // comparable parked and unparked.
            "step_cadence_ms": median(
                timings.windows(2).map(|w| (w[1].ended - w[0].ended) * 1e3).collect()
            ),
        })
    });
    let digests: Vec<String> =
        tokens.iter().map(|t| format!("{:016x}", fnv1a(&t[1..]))).collect();
    let report = serde_json::json!({
        "schema_version": 1,
        "workload": {
            "decode_steps": cli.decode_steps,
            "decode_mode": "batched_rows",
            "batch_rows": rows,
            "parked": park,
            "draft_head_loaded": cli.drafts > 0,
            "sampling": if cli.sample { "server_defaults" } else { "greedy" },
            "seed": cli.seed,
            "gpu_timing_diagnostic": cli.gpu_timing,
            "kernel_profile_diagnostic": ctx.profiling(),
        },
        "results": {
            "prefill": {"wall_secs": prefill_secs, "tok_s": (cli.prompt_len * rows) as f64 / prefill_secs},
            "decode": {
                "wall_secs": decode_secs,
                "tokens": generated,
                "tok_s": generated as f64 / decode_secs,
                "tok_s_per_row": cli.decode_steps as f64 / decode_secs,
                "step_wall_secs": step_wall,
                "step_phases_median": phase_medians,
                "step_phases": phases.iter().map(|p| serde_json::json!({
                    "stage_ms": p.stage_ms, "encode_ms": p.encode_ms, "commit_ms": p.commit_ms,
                    "submit_ms": p.submit_ms, "gpu_ms": p.gpu_ms, "wake_ms": p.wake_ms,
                    "finish_ms": p.finish_ms,
                })).collect::<Vec<_>>(),
                "token_digests": digests,
                "kernel_profile": kernel_profile,
            },
        },
    });
    write_report::<M>(cli, report)?;
    eprintln!(
        "batched decode ({}): {rows} rows x {} steps in {decode_secs:.3}s = {:.1} tok/s ({:.1} per row), step median {:.3} ms | digests {}",
        if park { "parked" } else { "unparked" },
        cli.decode_steps,
        generated as f64 / decode_secs,
        cli.decode_steps as f64 / decode_secs,
        median(step_wall.clone()) * 1e3,
        digests.join(","),
    );
    if let Some(m) = &phase_medians {
        eprintln!("step phases (median ms): {m}");
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../tests/unit/lily_bench.rs"]
mod tests;
