//! Lily's OpenAI-compatible API server.

use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result};
use clap::parser::ValueSource;
use clap::{ArgMatches, CommandFactory as _, FromArgMatches as _, Parser};
use lily::engine::VisionMode;
use lily::engine::ngram::NgramStorage;
use lily_serve::api::{ThinkingBudgets, ThinkingDefaults};
use lily_serve::dashboard::settings::FlagValue;
use lily_serve::{ApiKey, SamplingOverrides, ServeOptions, parse_duration_secs};

/// The thinking budget by reasoning effort unless `--thinking-budget` says
/// otherwise: on the 2026-10-07 agent replay (a 56K-token opencode turn at
/// `low`), 8000 tokens with nudges ended every runaway block; xhigh gets
/// twice that, unmeasured.
const DEFAULT_THINKING_BUDGET: &str = "low=8000,medium=8000,xhigh=16000";

/// The `--help` epilogue, naming the instance lock
/// (`lily::instance::default_path`).
const AFTER_HELP: &str = "Only one lily instance per account runs at a time: a server, lily-bench, \
                  lily-probe, or `lily wire --verify-gpu` started while another one of the same \
                  account holds its instance lock (~/.cache/lily/instance.<host>.lock, the home \
                  being the user database's; /dev/shm/lily-<uid>/instance.lock for an account \
                  without a home of its own) refuses to start and exits with status 75 \
                  (EX_TEMPFAIL). Stop the other instance first. Run `lily wire --help` to inspect \
                  and self-wire an arbitrary safetensors checkpoint into lily-graph.json.";

#[derive(Parser)]
#[command(
    name = "lily",
    version,
    about = "Qwen3.8-Flash-Next inference server",
    after_help = AFTER_HELP
)]
struct Cli {
    /// Checkpoint directory or GGUF file. For Mistral 5 Nano on Linux,
    /// pass the original directory containing params.json and tekken.json.
    /// Resident Nano automatically uses matrix and ANE prefill when supported.
    /// LILY_ANE_PREFILL=0 keeps the GPU path. LILY_NANO_MATRIX=0 restores
    /// float projections and disables automatic ANE offload.
    #[arg(long)]
    model: PathBuf,

    /// Serve Nemotron Transcribe instead of text generation. Pass the PEE
    /// encoder GGUF here and the SALM decoder GGUF as --model. In speech
    /// mode --max-seq defaults to 73728 to fit an hour of audio.
    #[arg(long, value_name = "PATH", conflicts_with = "auto_wire")]
    speech_encoder: Option<PathBuf>,

    /// HTTP listen address. An address that is not loopback needs
    /// `--api-key-file`.
    #[arg(long, default_value = "127.0.0.1:8000")]
    bind: String,

    /// A file that holds the bearer token the OpenAI routes require
    /// (`Authorization: Bearer <key>`; `/health` stays open): its text
    /// without the final line ending, printable ASCII without spaces. Keep
    /// it readable by this account only. A key is required when `--bind`
    /// is not a loopback address; optional on loopback, where the API
    /// needs none.
    #[arg(long, value_name = "PATH", conflicts_with = "api_key")]
    api_key_file: Option<PathBuf>,

    /// The bearer token itself. Other accounts of the machine can read a
    /// process's command line: prefer `--api-key-file`.
    #[arg(long, value_name = "KEY")]
    api_key: Option<String>,

    /// Maximum prompt plus completion length per request. With the expert
    /// cache (a machine that cannot hold the checkpoint, or `--memory-limit-gb`)
    /// it also sizes the session reserve the plan keeps free: one full
    /// session with q8 K/V caches, 2.7 GB at 131072 and 4.9 GB at 262144,
    /// taken from the expert slots. 131072 is the sensible choice on 64 GB.
    #[arg(
        long,
        default_value_t = 131072,
        default_value_if(
            "speech_encoder",
            clap::builder::ArgPredicate::IsPresent,
            "73728"
        )
    )]
    max_seq: usize,

    /// GPU memory for cached sessions (KV caches and recurrent checkpoints),
    /// e.g. `24G`. Defaults to what the working set (capped on Linux by
    /// the live Vulkan budget when available) leaves
    /// after the weights, the paged n-gram table (32 GB of page cache with
    /// `--ngram-table paged`) and 8 GiB of headroom for other applications,
    /// subject to the model floor and memory limit. The automatic native
    /// expert plan instead reserves one full session at `--max-seq`.
    /// Explicit budgets must meet the model minimum. Without a model
    /// floor, bf16 requires at least 8 GiB. The log states the derivation.
    #[arg(long)]
    cache_bytes: Option<String>,

    /// Element format of the attention K/V caches: `q8` (the default on Qwen
    /// and non-matrix-unit Inkling 2: int8 with one f16 scale per 32 values,
    /// llama.cpp's q8_0), `q4` (affine 4-bit unsigned codes with f16 scale +
    /// min per 32 values, `q4_gs32`: 0.625 B/val, 1.7x smaller than q8, 3.2x
    /// smaller than bf16; supported on Qwen4 and generic GraphIR full-attention
    /// models, rejected on Inkling 2, ignored by specialized non-KvCache
    /// backends such as Gemma 4, Glimmer, Mistral 5, GLM 5.3, and DeepSeek V4),
    /// `nvfp4` (block-16 packed
    /// E2M1 codes with one E4M3 scale byte per 16 values, ~1.9x smaller than
    /// q8, matching Qwen4's native QAT KV format; unsupported on Inkling 2),
    /// `nvfp4h` (Qwen4 only: `nvfp4` with the key mean taken out, rows
    /// Hadamard-rotated, and the first 16 and newest 256 tokens in bf16; 6 MB
    /// more a session, drafts are verified as a line instead of a tree, not
    /// with `--loop-sidecar`),
    /// or `bf16` (F16 on Inkling 2; not with the Qwen expert cache). Each
    /// format keeps its own disk tier directory, each with the full
    /// `--disk-cache-bytes`. The `LILY_KV_CACHE` environment variable
    /// overrides this flag.
    #[arg(long)]
    kv_cache: Option<lily::kernels::attention::KvFormat>,

    /// Storage format for cached GDN recurrent-state checkpoints: `int8`
    /// (the default: block-32 INT8 codes + BF16 scales, ~3.76x smaller than
    /// FP32) or `exact` (uncompressed FP32). The `LILY_CACHED_STATES`
    /// environment variable overrides this flag.
    #[arg(long)]
    cached_states: Option<lily::kernels::state_codec::CachedStates>,

    /// Most sessions kept in the cache.
    #[arg(long, default_value_t = 16)]
    max_sessions: usize,

    /// Directory for the disk tier of the session cache (sessions evicted
    /// from GPU memory are written here and read back when a prompt shares
    /// their prefix).
    /// Default: $XDG_CACHE_HOME/lily/sessions (~/.cache/lily/sessions).
    #[arg(long)]
    disk_cache_dir: Option<PathBuf>,

    /// Most bytes the disk tier may hold, e.g. `100G`; `0` disables it.
    /// Least recently used sessions go first.
    #[arg(long, default_value = "100G")]
    disk_cache_bytes: String,

    /// Most gigabytes the disk tier may write in any 24 hours, e.g. `50`
    /// (or with a unit, `500M`), to limit the wear of the SSD; `0` sets no
    /// limit. Once they are used up, sessions stay in memory only, and one
    /// evicted from there is dropped and prefilled again when it returns.
    /// The count covers the whole --disk-cache-dir and survives a restart.
    #[arg(long, value_name = "GB", default_value = "0")]
    disk_cache_daily_writes: String,

    /// How long an evicted session may sit unused on disk before it is
    /// deleted, e.g. `3d`, `12h`, `90m`; `0` keeps entries until the budget
    /// evicts them.
    #[arg(long, default_value = "3d")]
    disk_cache_ttl: String,

    /// A prefix that two prompts shared for at least this many tokens beyond
    /// where the request could resume (two agent runs with the same preamble
    /// diverge before any checkpoint) is written to the disk
    /// tier as a durable prefix entry, so later runs resume from it instead
    /// of prefilling it again. Needs the disk tier; `0` turns it off.
    #[arg(long, default_value_t = 1024)]
    durable_min_tokens: usize,

    /// Take a recurrent-state checkpoint every this many generated tokens
    /// (at most four per session, thinned evenly for longer answers), so a
    /// next prompt that diverges inside the answer (a client re-sending it
    /// as text, re-tokenized) resumes near the divergence instead of at the
    /// end of the previous prompt. Each costs one snapshot (113 MB on the
    /// full model) in the session budget. The automatic native expert plan
    /// disables these checkpoints. Use `0` to disable them elsewhere.
    #[arg(long, default_value_t = 2048)]
    decode_checkpoint_tokens: usize,

    /// Prompt-end checkpoints a session keeps (the newest ones), 1 to 3:
    /// each is one snapshot of the recurrent state in the session budget.
    /// Fewer let `--memory-limit-gb` fit a longer context where snapshots
    /// are large (Gemma 4's sliding-window caches: 210 MB each).
    #[arg(long, default_value_t = 3)]
    checkpoints_per_session: usize,

    /// Unload the model (weights, caches, the n-gram table) after this long
    /// without a request, e.g. `30m`, `2h`; resident sessions go to the disk
    /// tier first, a preload still running stops, and the next request
    /// reloads the model while it waits (weights and warm-up; the table's
    /// preload runs in the background again). `0` keeps the model loaded.
    #[arg(long, default_value = "0")]
    idle_unload: String,

    /// Lock the model's weights in memory (`mlock`) while requests come, so
    /// macOS does not compress them while an agent runs a tool and the next
    /// request does not wait seconds for them to come back. The first
    /// request after a quiet spell pins them before its prefill (about 3 s
    /// for the full model); `--pin-hold` after the last request, under
    /// memory pressure (warning or worse) and before an idle unload the pin
    /// is released. `auto` pins only when the whole model is resident (no
    /// expert cache) and leaves the plan's reserve and a margin below the
    /// wire limit free; `always` pins whenever it fits below the wire limit,
    /// on a small machine too (the expert cache's slab is never pinned);
    /// `off` never pins. A failed pin is logged and the server serves
    /// unpinned.
    #[arg(long, default_value = "auto")]
    pin_weights: lily_serve::pin::PinMode,

    /// How long the pin is held after the last request finished, e.g. `1m`,
    /// `30s`; `0` holds it until memory pressure or the unload.
    #[arg(long, default_value = "1m")]
    pin_hold: String,

    /// The dashboard's 7-day history: a SQLite database of request numbers
    /// (counts, durations, rates; never text or tokens), machine load and
    /// cache tiers per minute. `off` records nothing and the dashboard shows
    /// no history.
    /// Default: $XDG_STATE_HOME/lily/lily.sqlite (~/.local/state/lily/lily.sqlite).
    #[arg(long, value_name = "PATH|off")]
    stats_db: Option<String>,

    /// The dashboard's machine figures: system, CPU, GPU and ANE power, the
    /// GPU's activity and frequency and the temperatures. `off` starts no
    /// sampler and the dashboard shows none of them. Currently there is no
    /// Linux source for these figures: the sampler logs that once and stops,
    /// and the dashboard shows them as unknown.
    #[arg(long, default_value = "on", value_name = "on|off")]
    machine_stats: lily_serve::machine::MachineStats,

    /// Where the Qwen3.8-Flash-Next n-gram table lives: `paged` reads rows
    /// from the checkpoint files through the page cache (32 GB less GPU
    /// memory), `resident` uploads it whole.
    #[arg(long, default_value = "paged")]
    ngram_table: NgramStorage,

    /// With a Qwen3.8-Flash-Next, Qwen4-35B-A3B, or DeepSeek-V4.1 GGUF: an
    /// engram / PLE GGUF file (such as a standalone BF16/Q8_0/IQ4_NL engram) or
    /// a lily checkpoint directory whose paged n-gram table is used in place of
    /// the model file's own (default: `LILY_NGRAM_TABLE`; split 2-file GGUFs
    /// auto-discover their sibling `*-00002-of-00002.gguf` and DeepSeek-V4.1
    /// auto-discovers a sibling `*Engram*.gguf` when unset).
    #[arg(long, alias = "ple")]
    ngram_checkpoint: Option<PathBuf>,

    /// Read the whole paged n-gram table into the page cache after every load
    /// (32 GB, evictable), in a background thread at low CPU and I/O priority
    /// while the server already answers requests; rows a request needs
    /// before the preload reaches them are read on demand. Parts already
    /// resident are skipped.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    ngram_preload: bool,

    /// Pin the preloaded table in memory with mlock so it never goes cold
    /// (32 GB that other applications can no longer reclaim). Each part is
    /// locked right after the background preload has read it; implies the
    /// preload.
    #[arg(long)]
    ngram_lock: bool,

    /// Maximum speculative drafts per step (native MTP or --dflash2).
    /// Zero disables drafting unless LILY_BATCH_VERIFY=copy enables suffix
    /// copies for concurrent requests. Linux automatically adapts up to 7 on
    /// compatible fully resident Qwen4-35B-A3B Q8 GGUF and Qwen3.8-Flash-Next
    /// affine Q4 models with Q8 KV, wide verification and matrix kernels.
    /// Resident Mistral 5 Nano uses GPU confidence to draft up to three.
    /// Exact context matches can supply up to 15 candidates
    /// in place of the neural drafts (LILY_CONTEXT_COPY=0 disables this).
    #[arg(long)]
    mtp_drafts: Option<usize>,

    /// Optional DFlash / DFlash2 parallel block-diffusion draft checkpoint
    /// directory (e.g. `incoai/Qwen4-35B-A3B-DFlash2`,
    /// `RadixArk/Qwen4-35B-A3B-Dflash2`,
    /// `incoai/Qwen3.8-Flash-Next-DFlash2`, `incoai/GLM-5.3-Flash-DFlash2`,
    /// `meta-models/Muse-Glimmer-1.5-30B-assistant`,
    /// `incoai/Inkling-2-Mini-DFlash2`, or `z-lab/Qwen3.5-{4B,9B}-DFlash`)
    /// (Linux Vulkan only; default: `LILY_DFLASH2`). On unconstrained loads,
    /// keeps the checkpoint's built-in MTP / DSpark head resident for reactive
    /// fallback past DFlash's sliding window (`LILY_DFLASH2_HYBRID=0` skips it
    /// to save memory). Disables disk-tier persistence. Resident Glimmer
    /// and Qwen3.5/3.6 loads can still batch requests with DFlash2.
    #[arg(long)]
    dflash2: Option<PathBuf>,

    /// Optional Adaptive-Looped-Qwen4 sidecar (`loop_sidecar.safetensors` or
    /// directory containing it; default: `LILY_LOOP_SIDECAR`). Enables looped
    /// core execution with `commit_p1` KV/GDN cache semantics and defaults to
    /// adaptive early-exit (`T=3`) with `--mtp-drafts 0`.
    #[arg(long)]
    loop_sidecar: Option<PathBuf>,

    /// Override total loop passes `T` (`1..=4`) when `--loop-sidecar` is set.
    #[arg(long)]
    loop_passes: Option<usize>,

    /// Enable 4-stream HC syndrome adaptive early-exit when `--loop-sidecar`
    /// runs with `T=3` (default: `true`).
    #[arg(long)]
    loop_adaptive: Option<bool>,

    /// Override pass-1 adaptive early-exit syndrome threshold `tau_p1`.
    #[arg(long)]
    loop_tau_p1: Option<f32>,

    /// Override pass-2 adaptive early-exit syndrome threshold `tau_p2`.
    #[arg(long)]
    loop_tau_p2: Option<f32>,

    /// Repack `Q8_0` projection weights into 16x32 NAX tile layout at load
    /// time (Linux matrix-unit GPUs; also enabled via `LILY_REPACK_Q8=1`).
    /// Trades ~1-2s extra load time for coalesced `U32x4` weight loads;
    /// Glimmer replaces buffers in-place (zero extra steady-state memory),
    /// whereas Qwen4 GGUF keeps the mmapped file alongside repacked copies
    /// of eligible dense projections.
    #[arg(long, default_value_t = false)]
    repack_q8: bool,

    /// Repack `Q4_K` projection weights into 16x32 NAX tile layout at load
    /// time (Linux INT8 matrix-unit GPUs; also enabled via `LILY_REPACK_Q4K=1`).
    /// Uses ~11% extra weight memory; `m > 1` GEMV currently loops the M=1 kernel.
    #[arg(long, default_value_t = false)]
    repack_q4k: bool,

    /// Optional runtime LoRA adapter directory (`adapter_config.json` plus
    /// `adapter_model.safetensors` for HuggingFace PEFT or `adapters.safetensors`
    /// for MLX-LM). Applied as a low-rank BF16 side-branch (`y += scale * (x @ A^T) @ B^T`)
    /// without dequantizing or re-quantizing base weights, adding zero overhead
    /// when omitted.
    #[arg(long, value_name = "DIR")]
    lora: Option<PathBuf>,

    /// The most memory lily should take, in GB (default: what the machine
    /// leaves after a reserve of 12 GB, or a sixth of memory, for the OS,
    /// other apps and the page cache). It can only lower that, never give
    /// lily the reserve. The target covers the process footprint (weights,
    /// scratch, the session cache), not the page cache that serves the
    /// paged n-gram table and streamed experts.
    ///
    /// A limit too small for the whole checkpoint (its weights, about 5 GB
    /// of scratch and room for one full session: about 80 GB for q4-xl at
    /// the default --max-seq) switches lily into small-machine mode
    /// automatically, however little is missing. In that mode only part of
    /// the routed experts stays in memory and the rest is read from the
    /// checkpoint files as requests route to them, which costs prefill and
    /// decode speed the more experts are left out; requests are served one
    /// at a time (--max-batch above 1 refuses to start), speculative
    /// decoding stays on and K/V caches support q8, q4, nvfp4 and nvfp4h. The
    /// automatic native plan budgets one full session in memory. See
    /// docs/low-ram-experts.md. To try that mode on a bigger machine,
    /// LILY_MEMORY_GB=64 plans as if the machine had 64 GB.
    #[arg(long)]
    memory_limit_gb: Option<f64>,

    /// Retired: refuses to start and says what replaced it.
    #[arg(long, hide = true)]
    memory_gb: Option<f64>,

    /// Whether to load a multimodal checkpoint's vision tower (`Qwen4`,
    /// `Qwen3.8`, `Gemma 4`, `Inkling 2`, `Glimmer`, `EmbeddingGemma 2`):
    /// `auto` (default) loads it when present, `off` leaves it on disk and
    /// rejects image inputs.
    #[arg(long)]
    vision: Option<VisionMode>,

    /// Skip loading vision weights on all multimodal models and reject image
    /// inputs with a clear error (shorthand for `--vision off`).
    #[arg(long, default_value_t = false, action = clap::ArgAction::SetTrue)]
    no_vision: bool,

    /// Multimodal projector GGUF (`mmproj`) for GGUF checkpoints whose vision
    /// or audio tower lives in a companion file (Qwen4-35B-A3B, EmbeddingGemma 2).
    /// Auto-discovered beside the model when omitted unless `--vision off`.
    #[arg(long)]
    mmproj: Option<PathBuf>,

    /// An image larger than this many pixels is scaled down to fit before
    /// it reaches the tower (32 x 32 pixels per prompt token: the default is
    /// 2 048 tokens; a 1920 x 1080 screenshot passes untouched).
    #[arg(long, default_value_t = lily::qwen4exp::image::DEFAULT_MAX_PIXELS)]
    image_max_pixels: usize,

    /// An image smaller than this many pixels is scaled up to reach it.
    #[arg(long, default_value_t = lily::qwen4exp::image::DEFAULT_MIN_PIXELS)]
    image_min_pixels: usize,

    /// Chat prompts open a reasoning block unless the request says otherwise
    /// (off by default without `</think>` or native reasoning levels).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    thinking: bool,

    /// Template reasoning effort when thinking is on: low, medium or xhigh
    /// (`high` and `max` are xhigh; the template's default is xhigh). Any
    /// other value refuses to start, as a request's or the dashboard's would
    /// be refused.
    #[arg(long, value_parser = parse_reasoning_effort)]
    reasoning_effort: Option<String>,

    /// Thinking budget of chat requests, by the template's reasoning
    /// effort: `low=8000,medium=8000,xhigh=16000` (`high` is `xhigh`), one
    /// number for all (positive counts), or `off`. Once the reasoning block
    /// holds that many tokens it is closed at the next line end, with a
    /// short transition text, and an end of turn drawn inside the block is
    /// replaced by the close. A request's `thinking_budget` overrides it.
    #[arg(long, default_value = DEFAULT_THINKING_BUDGET)]
    thinking_budget: String,

    /// Scales the default budget of a turn whose last message is a tool
    /// result.
    #[arg(long, default_value_t = 1.0)]
    thinking_budget_tool_turn_factor: f64,

    /// Tokens the budget's close (and a nudge) waits for a line end, then
    /// as long again for a sentence end, before it is forced.
    #[arg(long, default_value_t = lily::thinking::DEFAULT_GRACE)]
    thinking_budget_grace: usize,

    /// Insert graded nudges into the reasoning at 50, 75 and 90 % of the
    /// budget by default (request field `thinking_nudges`).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    thinking_nudges: bool,

    /// A `<tool_call>` at a line start inside the reasoning block ends the
    /// block (`</think>` is inserted before it) by default, for chat
    /// requests with tools (request field `tool_call_ends_thinking`).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    tool_call_ends_thinking: bool,

    /// While a request's thinking block is open, do not end the turn on a
    /// stop token even when `--thinking-budget off`: close the block with
    /// `\n</think>\n\n` once so the model continues to its answer or tool
    /// call (request field `strict_thinking`). Ignored with `ignore_eos` or
    /// when thinking is off.
    #[arg(long, default_value_t = false, num_args = 0..=1, default_missing_value = "true", action = clap::ArgAction::Set)]
    strict_thinking: bool,

    /// End a chat turn (`finish_reason: "stop"`) when the model makes the
    /// same tool call this many times in a row since the last user message,
    /// with the same arguments and, where the client answered, the same
    /// result. The last call is withheld. 0 (the default) never does; 1 is
    /// refused, as it would withhold every call.
    #[arg(long, default_value_t = 0, value_parser = parse_tool_loop_max_repeats)]
    tool_loop_max_repeats: usize,

    /// JSON file replacing the texts the thinking controls insert:
    /// `{"close": ["..."], "nudges": [{"at": 0.5, "texts": ["..."]}]}`.
    #[arg(long)]
    thinking_texts: Option<PathBuf>,

    /// Requests waiting for the engine before new ones get 503.
    #[arg(long, default_value_t = 32)]
    queue: usize,

    /// Maximum active requests (default 4, up to 4). Use 1 for serial
    /// service. Resident Glimmer, Gemma 4 and Qwen3.5/3.6 loads can share
    /// GPU steps with or without a drafter. Inkling 2, GLM 5.3,
    /// DeepSeek V4 and Mistral 5 Nano batch on resident base loads.
    /// Memory-limited loads stay serial. Qwen4 can also batch with a
    /// drafter. Its expert-cache plan refuses values above 1.
    /// LILY_BATCH_VERIFY=0 disables shared verification only.
    /// LILY_BATCH_SPEC=0 keeps concurrent requests on plain GPU steps.
    #[arg(long)]
    max_batch: Option<usize>,

    /// Default sampling overrides (the checkpoint's generation_config.json
    /// supplies the rest).
    #[arg(long)]
    temperature: Option<f32>,
    #[arg(long)]
    top_k: Option<usize>,
    #[arg(long)]
    top_p: Option<f32>,
    #[arg(long)]
    min_p: Option<f32>,
    #[arg(long)]
    presence_penalty: Option<f32>,
    #[arg(long)]
    frequency_penalty: Option<f32>,
    #[arg(long)]
    repetition_penalty: Option<f32>,

    /// OpenAI-compatible chat completions endpoint (e.g.
    /// `http://127.0.0.1:8000/v1/chat/completions`) used to auto-synthesize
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

    /// Testing only: record a Metal fault on the N-th request the engine
    /// serves (counted from 1 across reloads) so the fault recovery path can
    /// be exercised end to end.
    #[arg(long, hide = true)]
    debug_inject_metal_fault: Option<u64>,
}

fn parse_tool_loop_max_repeats(text: &str) -> Result<usize, String> {
    match text.parse::<usize>().map_err(|e| format!("{e}"))? {
        1 => Err("use 0 (off) or at least 2".to_owned()),
        n => Ok(n),
    }
}

fn parse_positive_usize(text: &str) -> Result<usize, String> {
    let n: usize = text.parse().map_err(|e| format!("{e}"))?;
    if n == 0 {
        return Err("must be at least 1".to_owned());
    }
    Ok(n)
}

/// `--reasoning-effort` as the template names it, through the mapping
/// requests and the runtime setting use.
fn parse_reasoning_effort(text: &str) -> Result<String, String> {
    lily_serve::api::template_effort(text)
        .map(str::to_owned)
        .ok_or_else(|| "use low, medium or xhigh (high and max are xhigh)".to_owned())
}

fn parse_bytes(text: &str) -> Result<usize> {
    let text = text.trim();
    let (digits, unit) = text
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .map_or((text, ""), |i| text.split_at(i));
    let value: f64 =
        digits.parse().with_context(|| format!("invalid byte size {text:?}"))?;
    let scale = match unit.trim().to_ascii_uppercase().as_str() {
        "" | "B" => 1.0,
        "K" | "KB" | "KIB" => 1024.0,
        "M" | "MB" | "MIB" => 1024.0 * 1024.0,
        "G" | "GB" | "GIB" => 1024.0 * 1024.0 * 1024.0,
        "T" | "TB" | "TIB" => 1024.0f64.powi(4),
        other => anyhow::bail!("unknown byte unit {other:?}"),
    };
    Ok((value * scale) as usize)
}

/// [`parse_bytes`] with a bare number in gigabytes.
fn parse_gigabytes(text: &str) -> Result<u64> {
    let text = text.trim();
    let bytes = if text.ends_with(|c: char| c.is_ascii_digit()) {
        parse_bytes(&format!("{text}G"))
    } else {
        parse_bytes(text)
    };
    Ok(bytes? as u64)
}

/// The disk tier's default directory: `$XDG_CACHE_HOME/lily/sessions`, or
/// `.cache/lily/sessions` under the account's home (`lily::instance::home_dir`,
/// so without `HOME` it never falls back to the working directory) when
/// `XDG_CACHE_HOME` is unset or relative (the XDG base directory specification
/// says to ignore a relative one).
fn default_disk_cache_dir() -> Result<PathBuf> {
    let cache = match std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from) {
        Some(dir) if dir.is_absolute() => dir,
        _ => lily::instance::home_dir()?.join(".cache"),
    };
    Ok(cache.join("lily").join("sessions"))
}

/// The API key from `--api-key-file` or, without one, `--api-key` (clap
/// refuses both together).
fn api_key(file: Option<&Path>, given: Option<String>) -> Result<Option<ApiKey>> {
    match file {
        Some(path) => ApiKey::from_file(path).map(Some),
        None => Ok(given.map(ApiKey::new)),
    }
}

/// Every argument of the command line as the dashboard's settings view
/// shows it: the text given (a switch given without a value reads `true`)
/// and clap's default, `--disk-cache-dir`'s computed one included.
fn flag_values(matches: &ArgMatches) -> Vec<FlagValue> {
    Cli::command()
        .get_arguments()
        .map(|arg| {
            let name = arg.get_id().as_str();
            let given = (matches.value_source(name) == Some(ValueSource::CommandLine))
                .then(|| {
                    if name == "api_key" {
                        // Never listed: the settings view shows it is set.
                        return "(set)".to_owned();
                    }
                    matches
                        .get_raw(name)
                        .and_then(|mut values| values.next())
                        .map_or_else(
                            || "true".to_owned(),
                            |v| v.to_string_lossy().into_owned(),
                        )
                });
            let default = match name {
                "disk_cache_dir" => {
                    default_disk_cache_dir().ok().map(|path| path.display().to_string())
                }
                "stats_db" => Some(lily_serve::recorder::default_path().map_or_else(
                    || "off".to_owned(),
                    |path| path.display().to_string(),
                )),
                _ => arg
                    .get_default_values()
                    .first()
                    .map(|v| v.to_string_lossy().into_owned()),
            };
            FlagValue { name: name.to_owned(), given, default }
        })
        .collect()
}

#[derive(Parser)]
#[command(
    name = "lily wire",
    version,
    about = "Inspect and self-wire a safetensors checkpoint into a declarative lily-graph.json"
)]
struct WireCli {
    /// Model checkpoint directory containing config.json and safetensors shards.
    #[arg(long)]
    model_dir: PathBuf,

    /// OpenAI-compatible chat completions endpoint to synthesize the graph spec.
    #[arg(long, default_value = "http://127.0.0.1:8000/v1/chat/completions")]
    wire_url: String,

    /// Optional model name sent in the chat completions request body.
    #[arg(long)]
    wire_model: Option<String>,

    /// Optional bearer token for the synthesizer endpoint (prefer
    /// LILY_WIRE_API_KEY in the environment to avoid exposing secrets in argv).
    #[arg(long)]
    wire_api_key: Option<String>,

    /// Output path for the optimized graph JSON (default: <model-dir>/lily-graph.json).
    #[arg(long)]
    out: Option<PathBuf>,

    /// Maximum synthesis + validation repair rounds.
    #[arg(long, default_value_t = 5)]
    max_rounds: usize,

    /// Load the wired graph onto the GPU and run a finite-logit smoke test.
    #[arg(long)]
    verify_gpu: bool,

    /// KV-cache sequence length cap used by `--verify-gpu` (avoids allocating
    /// full context caches for a 3-token smoke test).
    #[arg(long, default_value_t = 4096)]
    verify_max_seq: usize,
}

/// Exits 75 when another lily instance holds the lock (`lily::instance`), 1
/// on any other error.
fn main() -> std::process::ExitCode {
    lily::init_vulkan_env();
    lily::instance::exit_code(run())
}

fn run_wire(args: Vec<std::ffi::OsString>) -> Result<()> {
    let cli = WireCli::parse_from(args);
    let api_key = cli.wire_api_key.or_else(|| std::env::var("LILY_WIRE_API_KEY").ok());
    let mut synth = lily::graph_ir::OpenAiHttpSynthesizer::new(cli.wire_url)
        .with_model(cli.wire_model)
        .with_api_key(api_key);
    let opts =
        lily::graph_ir::WireOptions { max_rounds: cli.max_rounds, out_path: cli.out };
    let outcome =
        lily::graph_ir::auto_wire_with_options(&cli.model_dir, &mut synth, opts)?;
    println!(
        "wired {} in {} round(s): {} tensors consumed, {} skipped, {} fused group(s) ({} dispatches saved/layer) -> {}",
        outcome.optimized_spec.name,
        outcome.rounds_used,
        outcome.validated.consumed_tensors,
        outcome.validated.skipped_tensors,
        outcome.optimization.fused_groups,
        outcome.optimization.dispatches_saved_per_layer,
        outcome.output_path.display()
    );
    if cli.verify_gpu {
        lily::env_tuning::log_active_overrides();
        lily::instance::acquire()?;
        #[allow(clippy::arc_with_non_send_sync)]
        let ctx = std::sync::Arc::new(lily::metal::MetalContext::new()?);
        let ckpt = lily::safetensors::Checkpoint::open(&cli.model_dir)?;
        let mut runner = lily::graph_ir::GraphRunner::load_from_checkpoint(
            ctx,
            ckpt,
            &outcome.optimized_spec,
            cli.verify_max_seq,
        )?;
        let report = runner.smoke_test(&[1, 2, 3])?;
        println!(
            "gpu smoke test ok: prompt_len={}, vocab={}, all_finite={}, top5={:?}",
            report.prompt_len, report.vocab_size, report.all_finite, report.top5
        );
    }
    Ok(())
}

fn run() -> Result<()> {
    let mut raw_args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    if raw_args.get(1).is_some_and(|a| a == "wire") {
        raw_args.remove(1);
        return run_wire(raw_args);
    }
    let matches = Cli::command().get_matches();
    let cli = Cli::from_arg_matches(&matches).unwrap_or_else(|error| error.exit());
    lily::env_tuning::log_active_overrides();
    if let Some(encoder) = cli.speech_encoder {
        return lily_serve::speech::run(
            &cli.model,
            &encoder,
            &cli.bind,
            cli.max_seq,
            cli.queue,
            api_key(cli.api_key_file.as_deref(), cli.api_key)?,
        );
    }
    let options = ServeOptions {
        bind: cli.bind,
        max_seq: cli.max_seq,
        cache_bytes: cli.cache_bytes.as_deref().map(parse_bytes).transpose()?,
        max_sessions: cli.max_sessions,
        disk_cache_dir: Some(match cli.disk_cache_dir {
            Some(dir) => dir,
            None => default_disk_cache_dir()?,
        }),
        disk_cache_bytes: parse_bytes(&cli.disk_cache_bytes)? as u64,
        disk_cache_daily_writes: parse_gigabytes(&cli.disk_cache_daily_writes)?,
        disk_cache_ttl_secs: parse_duration_secs(&cli.disk_cache_ttl)?,
        durable_min_tokens: cli.durable_min_tokens,
        decode_checkpoint_tokens: cli.decode_checkpoint_tokens,
        checkpoints_per_session: cli.checkpoints_per_session,
        ngram_storage: cli.ngram_table,
        ngram_checkpoint: cli.ngram_checkpoint.clone(),
        ngram_preload: cli.ngram_preload,
        ngram_lock: cli.ngram_lock,
        mtp_drafts: cli.mtp_drafts,
        dflash2: cli.dflash2,
        loop_sidecar: lily::engine::sidecar::LoopSidecarOptions::from_cli_and_env(
            cli.loop_sidecar,
            cli.loop_passes,
            cli.loop_adaptive,
            cli.loop_tau_p1,
            cli.loop_tau_p2,
        )?,
        repack_q8: cli.repack_q8,
        repack_q4k: cli.repack_q4k,
        lora: cli.lora,
        memory_limit: lily::engine::memory_limit_bytes(
            cli.memory_limit_gb,
            cli.memory_gb,
        )?,
        vision: lily::engine::resolve_vision_mode(cli.vision, cli.no_vision)?,
        mmproj: cli.mmproj,
        image_max_pixels: cli.image_max_pixels,
        image_min_pixels: cli.image_min_pixels,
        thinking: cli.thinking,
        reasoning_effort: cli.reasoning_effort,
        thinking_controls: ThinkingDefaults {
            budgets: ThinkingBudgets::parse(&cli.thinking_budget)?,
            tool_turn_factor: {
                let f = cli.thinking_budget_tool_turn_factor;
                // The dashboard's runtime setting checks with the same function.
                lily_serve::api::check_tool_turn_factor(f)?;
                f
            },
            nudges: cli.thinking_nudges,
            tool_call_ends_thinking: cli.tool_call_ends_thinking,
            strict_thinking: cli.strict_thinking,
            grace: cli.thinking_budget_grace,
        },
        tool_loop_max_repeats: cli.tool_loop_max_repeats,
        thinking_texts: cli.thinking_texts,
        queue: cli.queue,
        max_batch: cli.max_batch,
        kv_format: cli.kv_cache,
        cached_states: cli.cached_states,
        sampling: SamplingOverrides {
            temperature: cli.temperature,
            top_k: cli.top_k,
            top_p: cli.top_p,
            min_p: cli.min_p,
            presence_penalty: cli.presence_penalty,
            frequency_penalty: cli.frequency_penalty,
            repetition_penalty: cli.repetition_penalty,
        },
        idle_unload_secs: parse_duration_secs(&cli.idle_unload)?,
        pin_weights: cli.pin_weights,
        pin_hold_secs: parse_duration_secs(&cli.pin_hold)?,
        inject_metal_fault: cli.debug_inject_metal_fault,
        flags: flag_values(&matches),
        stats_db: lily_serve::recorder::stats_db(cli.stats_db.as_deref())
            .map_err(anyhow::Error::msg)?,
        machine_stats: cli.machine_stats,
        api_key: api_key(cli.api_key_file.as_deref(), cli.api_key)?,
    };
    if let Some(url) = cli.auto_wire {
        if lily_serve::needs_auto_wire(&cli.model) {
            let api_key = std::env::var("LILY_WIRE_API_KEY").ok();
            let mut synth = lily::graph_ir::OpenAiHttpSynthesizer::new(url)
                .with_model(cli.auto_wire_model)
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
    lily_serve::run(&cli.model, options)
}

#[cfg(test)]
mod tests {
    use super::*;
    use lily::kernels::attention::KvFormat;

    #[test]
    fn speech_encoder_selects_the_speech_context_default() {
        let parse = |extra: &[&str]| {
            Cli::try_parse_from([&["lily", "--model", "decoder"][..], extra].concat())
                .expect("parse")
        };
        assert_eq!(parse(&[]).max_seq, 131072);
        let speech = parse(&["--speech-encoder", "encoder"]);
        assert_eq!(speech.speech_encoder.as_deref(), Some(Path::new("encoder")));
        assert_eq!(speech.max_seq, 73728);
        use lily::nemotron_transcribe::policy::{BudgetLimits, output_budget};
        let hour = |context| output_budget(3600.0, BudgetLimits::new(context));
        assert_eq!(hour(speech.max_seq as i64).expect("one hour"), 21624);
        assert!(hour(65536).is_err());
        assert_eq!(
            parse(&["--speech-encoder", "encoder", "--max-seq", "8192"]).max_seq,
            8192
        );
    }

    #[test]
    fn mtp_drafts_distinguishes_auto_from_an_explicit_cap() {
        let cli = Cli::try_parse_from(["lily", "--model", "m"]).expect("parse");
        assert_eq!(cli.mtp_drafts, None);
        for cap in ["0", "1", "2", "3", "5", "7"] {
            let cli =
                Cli::try_parse_from(["lily", "--model", "m", "--mtp-drafts", cap])
                    .expect("parse");
            assert_eq!(cli.mtp_drafts, Some(cap.parse().expect("cap")));
        }
    }

    #[test]
    fn the_tool_loop_guard_is_off_unless_given_and_refuses_one() {
        let parse = |args: &[&str]| {
            Cli::try_parse_from([&["lily", "--model", "m"][..], args].concat())
                .map(|cli| cli.tool_loop_max_repeats)
        };
        assert_eq!(parse(&[]).expect("parse"), 0);
        assert_eq!(parse(&["--tool-loop-max-repeats", "3"]).expect("parse"), 3);
        assert!(parse(&["--tool-loop-max-repeats", "1"]).is_err());
    }

    /// `--kv-cache` and `--max-batch` stay unset unless given, so the server
    /// tells an explicit value (which may refuse to start) from the default.
    #[test]
    fn kv_cache_and_max_batch_are_unset_unless_given() {
        let cli = Cli::try_parse_from(["lily", "--model", "m"]).expect("parse");
        assert_eq!((cli.kv_cache, cli.max_batch), (None, None));
        let cli = Cli::try_parse_from([
            "lily",
            "--model",
            "m",
            "--kv-cache",
            "bf16",
            "--max-batch",
            "1",
        ])
        .expect("parse");
        assert_eq!((cli.kv_cache, cli.max_batch), (Some(KvFormat::Bf16), Some(1)));
        let q4 =
            Cli::try_parse_from(["lily", "--model", "m", "--kv-cache", "q4"]).unwrap();
        assert_eq!(q4.kv_cache, Some(KvFormat::Q4));
        assert!(
            Cli::try_parse_from(["lily", "--model", "m", "--kv-cache", "q2"]).is_err()
        );
        let nvfp4 = Cli::try_parse_from([
            "lily",
            "--model",
            "m",
            "--kv-cache",
            "nvfp4",
            "--cached-states",
            "exact",
        ])
        .unwrap();
        assert_eq!(nvfp4.kv_cache, Some(KvFormat::Nvfp4));
        let nvfp4h =
            Cli::try_parse_from(["lily", "--model", "m", "--kv-cache", "nvfp4h"])
                .unwrap();
        assert_eq!(nvfp4h.kv_cache, Some(KvFormat::Nvfp4H));
        assert_eq!(
            nvfp4.cached_states,
            Some(lily::kernels::state_codec::CachedStates::Exact)
        );
    }

    #[test]
    fn daily_writes_are_gigabytes_and_off_by_default() {
        let daily = |args: &[&str]| {
            let cli = Cli::try_parse_from(["lily", "--model", "m"].iter().chain(args))
                .expect("parse");
            parse_gigabytes(&cli.disk_cache_daily_writes)
        };
        assert_eq!(daily(&[]).expect("default"), 0);
        for (text, bytes) in [
            ("0", 0),
            ("50", 53_687_091_200),
            ("0.5", 536_870_912),
            ("50G", 53_687_091_200),
            ("500M", 524_288_000),
        ] {
            let given = daily(&["--disk-cache-daily-writes", text]);
            assert_eq!(given.expect(text), bytes, "{text}");
        }
        assert!(daily(&["--disk-cache-daily-writes", "lots"]).is_err());
    }

    /// `--reasoning-effort` takes the template's names and the request
    /// aliases, stored as the template's name, and refuses anything else.
    #[test]
    fn reasoning_effort_maps_the_aliases_and_refuses_unknown_values() {
        let effort = |value: &str| {
            Cli::try_parse_from(["lily", "--model", "m", "--reasoning-effort", value])
                .map(|cli| cli.reasoning_effort)
        };
        assert_eq!(effort("low").expect("low"), Some("low".into()));
        assert_eq!(effort("medium").expect("medium"), Some("medium".into()));
        for alias in ["high", "xhigh", "max"] {
            assert_eq!(effort(alias).expect(alias), Some("xhigh".into()));
        }
        for unknown in ["none", "HIGH", "extreme", ""] {
            assert!(effort(unknown).is_err(), "{unknown:?} was accepted");
        }
    }

    /// The dashboard's settings view names flags by the `Cli` field: a
    /// renamed flag must not leave a setting that is never found.
    #[test]
    fn every_dashboard_setting_is_a_flag() {
        let command = Cli::command();
        for name in lily_serve::dashboard::settings::names() {
            assert!(
                command.get_arguments().any(|a| a.get_id() == name),
                "the dashboard lists {name}, which is not a flag"
            );
        }
    }

    #[test]
    fn flag_values_say_what_was_given_and_what_the_default_is() {
        let matches = Cli::command()
            .try_get_matches_from([
                "lily",
                "--model",
                "m",
                "--idle-unload",
                "30m",
                "--ngram-lock",
                "--thinking-nudges",
                "false",
            ])
            .expect("parse");
        let flags = flag_values(&matches);
        let flag =
            |name: &str| flags.iter().find(|f| f.name == name).expect(name).clone();
        let given = |name: &str| flag(name).given;
        let default = |name: &str| flag(name).default;
        assert_eq!(
            (given("idle_unload"), default("idle_unload")),
            (Some("30m".into()), Some("0".into()))
        );
        assert_eq!(given("ngram_lock").as_deref(), Some("true"));
        assert_eq!(given("thinking_nudges").as_deref(), Some("false"));
        assert_eq!((given("pin_hold"), default("pin_hold")), (None, Some("1m".into())));
        assert_eq!((given("temperature"), default("temperature")), (None, None));
        assert!(
            default("disk_cache_dir").is_some_and(|d| d.ends_with("lily/sessions"))
        );
    }

    /// The API key never reaches the settings listing, only that it is set.
    #[test]
    fn flag_values_never_carry_the_api_key() {
        let matches = Cli::command()
            .try_get_matches_from(["lily", "--model", "m", "--api-key", "s3cret-key"])
            .expect("parse");
        let flags = flag_values(&matches);
        let key = flags.iter().find(|f| f.name == "api_key").expect("api_key");
        assert_eq!(key.given.as_deref(), Some("(set)"));
        assert!(!format!("{flags:?}").contains("s3cret-key"));
    }

    /// `--api-key-file` gives the key its file holds, and the settings
    /// listing names the file, never what is in it; with `--api-key` as
    /// well the command line is refused.
    #[test]
    fn the_api_key_comes_from_its_file() {
        let file = std::env::temp_dir()
            .join(format!("lily-main-api-key-{}", std::process::id()));
        std::fs::write(&file, "s3cret-key\n").expect("write");
        let path = file.to_str().expect("utf-8");
        let matches = Cli::command()
            .try_get_matches_from(["lily", "--model", "m", "--api-key-file", path])
            .expect("parse");
        let cli = Cli::from_arg_matches(&matches).expect("cli");
        let key = api_key(cli.api_key_file.as_deref(), cli.api_key)
            .expect("read")
            .expect("a key");
        assert_eq!(key, ApiKey::new("s3cret-key".to_owned()));
        let flags = flag_values(&matches);
        let flag = |name: &str| flags.iter().find(|f| f.name == name).expect(name);
        assert_eq!(flag("api_key_file").given.as_deref(), Some(path));
        assert_eq!(flag("api_key").given, None);
        assert!(!format!("{flags:?}").contains("s3cret-key"));
        // Neither flag: no key. The flag alone: the key as given.
        assert_eq!(api_key(None, None).expect("none"), None);
        assert_eq!(
            api_key(None, Some("k3y".to_owned())).expect("given"),
            Some(ApiKey::new("k3y".to_owned()))
        );
        let both = Cli::command().try_get_matches_from([
            "lily",
            "--model",
            "m",
            "--api-key-file",
            path,
            "--api-key",
            "k3y",
        ]);
        assert!(both.is_err(), "both flags together are refused");
        std::fs::remove_file(&file).expect("remove");
        assert!(api_key(Some(&file), None).is_err(), "a missing file is an error");
    }
}
