//! Lily's OpenAI-compatible API server.
//!
//! One engine thread owns the GPU and runs requests strictly one at a time
//! from a bounded queue. The HTTP thread parses and validates requests (400s
//! never touch the engine), and a small responder thread per request relays
//! the engine's output to the socket, so a slow or vanished client never
//! stalls the decode loop. The connection is watched from the moment the
//! request is queued; a client that left cancels it before it starts, at the
//! next prefill chunk or at the next token, and a prefill stopped that way
//! keeps its prefix as a session for the retry.
//!
//! The engine thread also owns the model's lifetime: with `--idle-unload`
//! it spills the resident sessions to the disk tier and drops the whole
//! engine (weights, scratch, caches, Metal context, the n-gram mapping) once
//! no request has run for that long, and loads it again for the next request,
//! which waits instead of failing. SIGTERM/SIGINT stop the listener, give the
//! running request a bounded grace, spill the sessions and exit 0.
//!
//! A GPU fault (a Metal 4 command-queue error such as a timeout, reported
//! through the commit feedback) makes the context permanently unusable, so
//! the engine thread answers the running request with 503, drops the whole
//! engine without spilling (the caches on a faulted queue are not
//! trustworthy) and loads it again; `/health` says `recovering` meanwhile.
//! More than [`MAX_RECOVERIES`] faults within [`RECOVERY_WINDOW`] exit the
//! process with status 1 for the supervisor to restart it.
//!
//! The same listener serves the dashboard ([`dashboard`]): the app at `/`
//! and the `/v1/lily/*` routes, to loopback peers only, answered on the
//! connection's thread from what the engine publishes, so a page that polls
//! never wakes the engine. The settings it can change without a restart
//! live in one shared [`runtime::RuntimeSettings`], which each consumer
//! reads when it needs a value (docs/server.md, "Runtime settings").
//!
//! The OpenAI routes pass [`api_guard`] before anything reaches the engine:
//! on a loopback listener the `Host` must be lily's own address (or the
//! request carry the API key), a POST must say `Content-Type:
//! application/json`, an `Origin` must be lily's own (or, again, the request
//! carry the key), and with an API key
//! (required for a bind that is not loopback) every route but `/health`
//! needs `Authorization: Bearer <key>`.

pub mod api;
pub mod batch;
pub mod dashboard;
pub mod data_uri;
pub mod disk;
pub(crate) mod embedding;
pub mod http;
pub mod machine;
pub mod pin;
pub mod recorder;
pub mod request;
pub mod runtime;
pub mod session;
pub mod stream;
pub mod timings;
pub mod tools;
pub mod transcript;

use std::net::{
    IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs,
};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{
    self, Receiver, RecvTimeoutError, Sender, SyncSender, TrySendError,
};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context as _, Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};

use crate::engine::ngram::{BackgroundPreload, NgramStorage};
use crate::engine::{
    DecodeStateApi, Draw, LanguageModel, LoadOptions, ScratchApi, SnapshotApi,
    VisionMode, VisionTower,
};
use crate::generate::{DecodeCheckpointer, GenerateOptions, Generator};
use crate::kernels::attention::KvFormat;
use crate::kernels::sample::SamplingParams;
use crate::metal::MetalContext;
use crate::qwen4exp::image::ImageLimits;
use crate::qwen4exp::weights::SessionContext;
use crate::registry::EmbeddingBackend;
use crate::thinking::{ThinkingTexts, ThinkingTokens};
use api::{Defaults, ImagePolicy, Kind, Prepared};
use request::{Admitted, Alone, Decoded, Ending, Opened};
use session::SessionStore;
use timings::TimingsLog;
use tools::ParsedToolCall;

/// A request body's allowance per image the context can hold
/// ([`max_request_bytes`]). Agent clients resend every image of the history
/// as base64 on every turn, about 2.5 MB per 2000 x 1182 screenshot (an
/// image the default pixel cap passes nearly untouched, about 2 000 tokens),
/// so 32 MiB refused a session after a dozen of them.
const BODY_BYTES_PER_IMAGE: usize = 4 << 20;
/// A request body's allowance besides its images: the prompt text, tool
/// schemas and JSON around them, which the context bounds far below this.
const BODY_BYTES_TEXT: usize = 32 << 20;
/// No request body is larger than this, whatever the context.
const BODY_BYTES_CEILING: usize = 1 << 30;
/// Request bodies held in memory at once, across connections, in units of
/// the largest one: a body that would take more gets 503.
const BODIES_IN_FLIGHT: usize = 4;
/// Open connections beyond `--queue` (the dashboard's polls, `/health`,
/// requests decoding); past the limit a connection gets 503 at once.
const EXTRA_CONNECTIONS: usize = 64;
/// Recurrent-state checkpoints kept per session (the newest ones).
pub(crate) const CHECKPOINTS_PER_SESSION: usize = 3;
/// Decode checkpoints a generation holds and a session keeps of its latest
/// request (113 MB each on the full model): a 2 048-token interval stays at
/// that spacing up to an 8 192-token answer and thins to 4 096 up to 16 384.
pub(crate) const DECODE_CHECKPOINTS_PER_SESSION: usize = 4;
/// Completed requests `GET /v1/timings` remembers (a ring buffer; a client
/// polls it right after its request, so a handful of entries is plenty).
const TIMINGS_LOG_CAPACITY: usize = 32;
use crate::engine::memory::BUDGET_FLOOR_BF16_BYTES;
#[cfg(test)]
use crate::engine::memory::BUDGET_HEADROOM_BYTES;
use crate::engine::scheduling::DEFAULT_MAX_BATCH;

#[cfg(test)]
use crate::engine::memory::budget_floor;

/// What the memory options may not combine to, checked once the load has
/// settled the K/V format and whether the expert cache engaged (the
/// small-machine mode): an explicit value the configuration cannot honour
/// fails the start instead of being replaced without a word.
fn check_memory_options(
    kv_format: KvFormat,
    small_machine: bool,
    cache_bytes: Option<usize>,
    max_batch: Option<usize>,
    model_floor: Option<usize>,
) -> Result<()> {
    if let (Some(floor), Some(bytes)) = (model_floor, cache_bytes) {
        ensure!(
            bytes >= floor,
            "--cache-bytes {:.2} GB: this model's sessions need at least {:.2} GB",
            bytes as f64 / 1e9,
            floor as f64 / 1e9
        );
        return Ok(());
    }
    if small_machine {
        ensure!(
            matches!(kv_format, KvFormat::Q8 | KvFormat::Nvfp4),
            "--kv-cache bf16: the expert cache (small-machine mode) runs q8 or nvfp4 K/V caches only"
        );
        if let Some(n) = max_batch {
            ensure!(
                n <= 1,
                "--max-batch {n}: the expert cache (small-machine mode) serves one request at a time"
            );
        }
    }
    if let (KvFormat::Bf16, Some(bytes)) = (kv_format, cache_bytes) {
        ensure!(
            bytes >= BUDGET_FLOOR_BF16_BYTES,
            "--cache-bytes {:.1} GB with bf16 K/V caches: at least {:.1} GB (the bf16 default's floor); \
             q8 caches (the default) take smaller budgets",
            bytes as f64 / 1e9,
            BUDGET_FLOOR_BF16_BYTES as f64 / 1e9
        );
    }
    Ok(())
}
/// The write ahead keeps the evictions for a new session of at least this
/// context free of writes (the size of the last few new sessions raises
/// it): an agent client's new conversation or subagent starts from a
/// preamble of 10 000 to 30 000 tokens.
const WRITE_AHEAD_FLOOR_TOKENS: usize = 32_768;
/// How often the engine looks whether a write ahead finished.
const WRITE_AHEAD_POLL: Duration = Duration::from_millis(50);
/// How long the GPU may go without a submission while the pin is held
/// before the engine sends it a bare fence signal ([`KeepAlive`]): well
/// under the ~1.5 s after which the queue's residency set is dropped.
const KEEP_ALIVE_INTERVAL: Duration = Duration::from_secs(1);

#[cfg(test)]
use crate::engine::memory::{cap_cache_budget, derive_cache_budget};
/// How long a running request may keep going after a stop signal before it
/// is cancelled at its next token or prefill chunk.
const SHUTDOWN_GRACE: Duration = Duration::from_secs(10);
/// How long the listener waits for connection threads to finish writing
/// their responses after the engine stopped.
const SHUTDOWN_DRAIN: Duration = Duration::from_secs(3);

/// The longest duration a flag or a runtime setting takes: a year. Longer
/// ones are refused rather than turned into deadlines that overflow.
pub const MAX_DURATION_SECS: u64 = 365 * 86_400;

/// Parses `3d`, `12h`, `90m`, `45s` or a bare number of seconds, at most
/// [`MAX_DURATION_SECS`].
pub fn parse_duration_secs(text: &str) -> Result<u64> {
    let text = text.trim();
    let (digits, unit) = text
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .map_or((text, ""), |i| text.split_at(i));
    let value: f64 =
        digits.parse().with_context(|| format!("invalid duration {text:?}"))?;
    let scale = match unit.trim().to_ascii_lowercase().as_str() {
        "" | "s" => 1.0,
        "m" => 60.0,
        "h" => 3600.0,
        "d" => 86_400.0,
        other => anyhow::bail!("unknown duration unit {other:?} (use s, m, h or d)"),
    };
    let secs = value * scale;
    ensure!(
        secs <= MAX_DURATION_SECS as f64,
        "duration {text:?} is longer than the 365-day cap"
    );
    Ok(secs as u64)
}

/// The earliest of `waits` from `now`, as a deadline; a wait too long for
/// the clock (never one a setting can give, see [`MAX_DURATION_SECS`]) is
/// no deadline at all rather than a panic.
fn earliest_deadline(
    now: Instant,
    waits: impl IntoIterator<Item = Option<Duration>>,
) -> Option<Instant> {
    waits.into_iter().flatten().min().and_then(|wait| now.checked_add(wait))
}

/// Sampling defaults from the command line; unset fields fall back to the
/// checkpoint's `generation_config.json`, then to OpenAI's defaults.
#[derive(Debug, Clone, Default)]
pub struct SamplingOverrides {
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct ServeOptions {
    pub bind: String,
    pub max_seq: usize,
    pub cache_bytes: Option<usize>,
    /// The attention K/V caches' element format (`None`: the default, q8).
    pub kv_format: Option<KvFormat>,
    /// Storage format for cached GDN recurrent-state checkpoints (`None`: the default, int8).
    pub cached_states: Option<crate::kernels::state_codec::CachedStates>,
    pub max_sessions: usize,
    pub ngram_storage: NgramStorage,
    /// A Qwen GGUF's n-gram table checkpoint (`--ngram-checkpoint`).
    pub ngram_checkpoint: Option<std::path::PathBuf>,
    pub ngram_preload: bool,
    /// Pin the preloaded table in memory (`mlock`).
    pub ngram_lock: bool,
    /// Draft cap, chosen by the loaded model if omitted. Zero disables MTP.
    pub mtp_drafts: Option<usize>,
    /// Optional DFlash2 parallel block-diffusion draft checkpoint directory
    /// (`--dflash2`; `LILY_DFLASH2` when `None`).
    pub dflash2: Option<std::path::PathBuf>,
    /// Optional Adaptive-Looped-Qwen4 core sidecar (`--loop-sidecar`;
    /// `LILY_LOOP_SIDECAR` when `None`).
    pub loop_sidecar: Option<crate::engine::sidecar::LoopSidecarOptions>,
    /// Repack `Q8_0` projection weights into 16x32 NAX tiles at load time
    /// (`--repack-q8`; `LILY_REPACK_Q8=1`).
    pub repack_q8: bool,
    /// Repack `Q4_K` projection weights into 16x32 NAX tiles at load time
    /// (`--repack-q4k`; `LILY_REPACK_Q4K=1`).
    pub repack_q4k: bool,
    /// The most the process should take, in bytes (`--memory-limit-gb`;
    /// `None`: planned from the machine's memory alone).
    pub memory_limit: Option<u64>,
    /// Whether to load the vision tower when the checkpoint has one.
    pub vision: VisionMode,
    /// Optional multimodal projector GGUF (`--mmproj`) for EmbeddingGemma 2.
    pub mmproj: Option<std::path::PathBuf>,
    /// An image with more pixels is scaled down to fit before the tower.
    pub image_max_pixels: usize,
    /// An image with fewer pixels is scaled up to reach it.
    pub image_min_pixels: usize,
    /// Where evicted sessions are kept on disk (`None` disables the tier).
    pub disk_cache_dir: Option<std::path::PathBuf>,
    /// Most bytes the disk tier may hold.
    pub disk_cache_bytes: u64,
    /// Seconds an entry may go unused on disk before it is deleted (0: never).
    pub disk_cache_ttl_secs: u64,
    /// A prefix at least this long that two prompts shared without either
    /// being able to resume there is written to the disk tier as a durable
    /// prefix entry, so later prompts resume from it (0 disables).
    pub durable_min_tokens: usize,
    /// A generation takes a recurrent-state checkpoint every this many
    /// tokens, so a next prompt that diverges inside the answer resumes
    /// near the divergence (0 disables).
    pub decode_checkpoint_tokens: usize,
    /// Prompt-end checkpoints a session keeps, at most
    /// [`CHECKPOINTS_PER_SESSION`].
    pub checkpoints_per_session: usize,
    pub thinking: bool,
    pub reasoning_effort: Option<String>,
    /// The thinking controls' defaults for chat requests
    /// ([`crate::thinking`]; all off by default).
    pub thinking_controls: api::ThinkingDefaults,
    /// A JSON file replacing the texts the thinking controls insert.
    pub thinking_texts: Option<std::path::PathBuf>,
    pub queue: usize,
    /// Requests that decode together in one batched step (`--max-batch`);
    /// 1 serves one request at a time, exactly as before batching existed.
    /// Capped by what the model supports. `None`: [`DEFAULT_MAX_BATCH`];
    /// an explicit value above 1 refuses to start in small-machine mode.
    pub max_batch: Option<usize>,
    pub sampling: SamplingOverrides,
    /// Seconds without a request after which the engine is unloaded (0: never).
    pub idle_unload_secs: u64,
    /// Whether to pin the weights in memory while requests come (`mlock`).
    pub pin_weights: pin::PinMode,
    /// Seconds the pin is held after the last request (0: until memory
    /// pressure or the unload).
    pub pin_hold_secs: u64,
    /// Testing only: record a Metal fault on the N-th request the engine
    /// serves (1-based, counted across reloads) to exercise the recovery
    /// path; `None` in normal operation.
    pub inject_metal_fault: Option<u64>,
    /// The command line as given, for the dashboard's settings view (empty:
    /// every setting shows as its default or unset).
    pub flags: Vec<dashboard::settings::FlagValue>,
    /// The dashboard's history database (`--stats-db`; `None`: off).
    pub stats_db: Option<std::path::PathBuf>,
    /// Whether to sample the machine's power, GPU and temperatures
    /// (`--machine-stats`).
    pub machine_stats: machine::MachineStats,
    /// The bearer token the OpenAI routes require (`--api-key-file` or
    /// `--api-key`; `None`: none, allowed on a loopback bind only,
    /// [`check_bind_auth`]).
    pub api_key: Option<ApiKey>,
}

/// The API key. Its `Debug` says only that there is one, so the options
/// that hold it can be printed.
#[derive(Clone, PartialEq, Eq)]
pub struct ApiKey(String);

impl ApiKey {
    /// `key` as given on the command line (`--api-key`).
    pub fn new(key: String) -> Self {
        Self(key)
    }

    /// The key in the file at `path` (`--api-key-file`): the file's text
    /// without the line ending it may close with. An empty file (or one
    /// that holds only a line ending) is an error, as is one that cannot
    /// be read; what the key may hold is [`check_bind_auth`]'s to say.
    pub fn from_file(path: &std::path::Path) -> Result<Self> {
        use std::os::unix::fs::PermissionsExt as _;
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading --api-key-file {}", path.display()))?;
        if let Ok(meta) = std::fs::metadata(path)
            && meta.permissions().mode() & 0o077 != 0
        {
            eprintln!(
                "warning: --api-key-file {} is accessible to its group or to others \
                 (mode {:o}); chmod 600 keeps the key to this account",
                path.display(),
                meta.permissions().mode() & 0o777
            );
        }
        let key = text.strip_suffix('\n').unwrap_or(&text);
        let key = key.strip_suffix('\r').unwrap_or(key);
        ensure!(!key.is_empty(), "--api-key-file {} is empty", path.display());
        Ok(Self(key.to_owned()))
    }

    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ApiKey(set)")
    }
}

// --- lifecycle ---------------------------------------------------------------

/// Where the engine is in its life, as `/health` reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum State {
    /// The first load; requests are refused with 503.
    Loading = 0,
    /// Loaded and serving.
    Ready = 1,
    /// Unloaded after the idle timeout; the next request reloads it.
    Idle = 2,
    /// Loading again for a request that is waiting.
    Reloading = 3,
    /// A stop signal arrived; new requests are refused with 503.
    Stopping = 4,
    /// A GPU fault took the engine down; it is being dropped and loaded
    /// again. Requests wait for it (their cached prefixes are gone).
    Recovering = 5,
}

impl State {
    pub fn as_str(self) -> &'static str {
        match self {
            State::Loading => "loading",
            State::Ready => "ready",
            State::Idle => "idle",
            State::Reloading => "reloading",
            State::Stopping => "stopping",
            State::Recovering => "recovering",
        }
    }

    /// Whether the server takes requests in this state (they may have to
    /// wait for a reload).
    pub fn accepting(self) -> bool {
        matches!(
            self,
            State::Ready | State::Idle | State::Reloading | State::Recovering
        )
    }

    /// The `/health` status code and `status` field. `ok`/`loading` keep the
    /// meaning they had before idle unloading existed: a client that only
    /// looks at the code sees 200 whenever a request would be served, with
    /// one exception: `recovering` is 503 although requests are queued,
    /// because something went wrong that an operator should notice.
    pub fn health(self) -> (u16, &'static str) {
        match self {
            State::Loading => (503, "loading"),
            State::Ready | State::Idle | State::Reloading => (200, "ok"),
            State::Stopping => (503, "stopping"),
            State::Recovering => (503, "recovering"),
        }
    }
}

/// The engine's state, shared between the engine thread and the HTTP threads.
pub struct Lifecycle {
    state: AtomicU8,
}

impl Lifecycle {
    pub fn new(state: State) -> Self {
        Self { state: AtomicU8::new(state as u8) }
    }

    pub fn set(&self, state: State) {
        self.state.store(state as u8, Ordering::Release);
    }

    pub fn get(&self) -> State {
        match self.state.load(Ordering::Acquire) {
            0 => State::Loading,
            1 => State::Ready,
            2 => State::Idle,
            3 => State::Reloading,
            4 => State::Stopping,
            _ => State::Recovering,
        }
    }
}

/// Most automatic recoveries from GPU faults within [`RECOVERY_WINDOW`]; one
/// more exits the process so the supervisor restarts it with its throttle.
pub const MAX_RECOVERIES: usize = 3;
pub const RECOVERY_WINDOW: Duration = Duration::from_secs(10 * 60);

/// Counts GPU-fault recoveries in a sliding window, so a GPU that keeps
/// faulting does not keep the server in a reload loop that never serves.
pub struct RecoveryBudget {
    max: usize,
    window: Duration,
    faults: Vec<Instant>,
}

impl RecoveryBudget {
    pub fn new(max: usize, window: Duration) -> Self {
        Self { max, window, faults: Vec::new() }
    }

    /// Records a fault at `now`. `Some(n)`: recovering is allowed and this
    /// is the n-th recovery within the window; `None`: the budget is used up.
    pub fn record(&mut self, now: Instant) -> Option<usize> {
        self.faults.retain(|&at| now.saturating_duration_since(at) < self.window);
        self.faults.push(now);
        (self.faults.len() <= self.max).then_some(self.faults.len())
    }

    /// Faults recorded within the window as of the last `record`.
    pub fn faults_in_window(&self) -> usize {
        self.faults.len()
    }
}

/// The idle-unload clock: how long the engine may wait for the next request
/// before it is worth unloading. The timeout is read at each use, so a
/// runtime change re-arms it: the new delay counts from the last activity.
pub struct IdleTimer {
    /// Seconds, 0 for never.
    timeout_secs: Arc<AtomicU64>,
    last_active: Instant,
}

impl IdleTimer {
    /// `timeout_secs == 0` never unloads.
    pub fn new(timeout_secs: u64, now: Instant) -> Self {
        Self::shared(Arc::new(AtomicU64::new(timeout_secs)), now)
    }

    /// A timer whose timeout is `timeout_secs` as it reads at each use (the
    /// runtime settings' handle).
    pub fn shared(timeout_secs: Arc<AtomicU64>, now: Instant) -> Self {
        Self { timeout_secs, last_active: now }
    }

    /// The timeout now, seconds (0: never).
    pub fn timeout_secs(&self) -> u64 {
        self.timeout_secs.load(Ordering::Acquire)
    }

    /// Records activity (a request just finished, or the engine just loaded).
    pub fn touch(&mut self, now: Instant) {
        self.last_active = now;
    }

    /// How long to wait for the next request before the engine counts as
    /// idle: `None` when it never does, zero when it already is.
    pub fn remaining(&self, now: Instant) -> Option<Duration> {
        let secs = self.timeout_secs();
        let timeout = (secs > 0).then(|| Duration::from_secs(secs))?;
        Some(timeout.saturating_sub(now.saturating_duration_since(self.last_active)))
    }

    pub fn expired(&self, now: Instant) -> bool {
        self.remaining(now) == Some(Duration::ZERO)
    }
}

/// The GPU keep-alive: when the engine's last submission was, and when the
/// next bare fence signal is due so the queue's residency set is never
/// dropped (docs/architecture.md, "The Metal 4 transport"). It ticks only
/// inside a window the caller passes, the pin's hold
/// ([`pin::WeightPin::keep_warm_remaining`]), so an idle server without a
/// held pin submits nothing.
pub struct KeepAlive {
    interval: Duration,
    /// The engine's last GPU submission; `None` after a failed tick, which
    /// stops the ticks until the engine submits again.
    last_gpu: Option<Instant>,
}

impl KeepAlive {
    pub fn new(interval: Duration, now: Instant) -> Self {
        Self { interval, last_gpu: Some(now) }
    }

    /// Records a GPU submission (a request served, a wake, a tick, a load).
    pub fn touch(&mut self, now: Instant) {
        self.last_gpu = Some(now);
    }

    /// Stops the ticks until the next [`Self::touch`].
    pub fn stop(&mut self) {
        self.last_gpu = None;
    }

    /// Whether ticks can be due (not stopped).
    pub fn armed(&self) -> bool {
        self.last_gpu.is_some()
    }

    /// When the next tick is due, given what is left of the window at
    /// `now`: `None` when the window is closed (`None` or zero), when the
    /// tick would fall at or after its end, or after a failed tick.
    pub fn next_tick(&self, now: Instant, window: Option<Duration>) -> Option<Instant> {
        let ends = now.checked_add(window.filter(|left| !left.is_zero())?)?;
        let at = self.last_gpu?.checked_add(self.interval)?;
        (at < ends).then_some(at)
    }
}

/// Waits for the engine's next command until `deadline` (`None`: for as
/// long as it takes), and meanwhile calls `tick` whenever `keep_alive` says
/// one is due inside `window` (read again before every tick, so a pin
/// released by another thread stops the ticks at once). Returns what
/// `recv_timeout` would have for `deadline`: a command the moment it
/// arrives, even between ticks, a timeout once the deadline passed. A tick
/// due together with the deadline yields to it. A failed tick is logged
/// once and stops the ticks until the engine touches `keep_alive` again.
/// So does the window's end: once it closed, only a request (or its
/// arrival's wake) arms the ticks again, so a window that later grows
/// (a longer `pin_hold` set long after the last request) schedules no wake.
/// The ticks run on the engine thread itself, so they never overlap the
/// engine's own GPU work.
fn recv_keeping_warm<T>(
    rx: &Receiver<T>,
    deadline: Option<Instant>,
    keep_alive: &mut KeepAlive,
    window: impl Fn(Instant) -> Option<Duration>,
    mut tick: impl FnMut() -> Result<()>,
) -> std::result::Result<T, RecvTimeoutError> {
    loop {
        let now = Instant::now();
        let left = window(now);
        if left.is_none_or(|left| left.is_zero()) {
            keep_alive.stop();
        }
        // While armed, wake at the window's end too, to stop there.
        let window_end = left
            .filter(|left| keep_alive.armed() && !left.is_zero())
            .and_then(|left| now.checked_add(left))
            .filter(|&at| deadline.is_none_or(|end| at < end));
        let next_tick = keep_alive
            .next_tick(now, left)
            .filter(|&at| deadline.is_none_or(|end| at < end));
        let wake = [next_tick, window_end, deadline].into_iter().flatten().min();
        let received = match wake {
            None => rx.recv().map_err(|_| RecvTimeoutError::Disconnected),
            Some(at) => rx.recv_timeout(at.saturating_duration_since(now)),
        };
        match received {
            Err(RecvTimeoutError::Timeout)
                if next_tick.is_some() || window_end.is_some() =>
            {
                let now = Instant::now();
                if deadline.is_some_and(|end| now >= end) {
                    // Woken late, past the deadline: it goes first.
                    return Err(RecvTimeoutError::Timeout);
                }
                if keep_alive.next_tick(now, window(now)).is_none_or(|at| at > now) {
                    // The window closed (or moved) while waiting.
                    continue;
                }
                match tick() {
                    Ok(()) => keep_alive.touch(Instant::now()),
                    Err(error) => {
                        // A faulted queue; the next request reports it.
                        eprintln!("GPU keep-alive failed: {error:#}");
                        keep_alive.stop();
                    }
                }
            }
            other => return other,
        }
    }
}

/// Stop coordination: `requested` closes the door (no new requests, the
/// engine winds down after the running one); `cancel` is raised once the
/// grace period is over and stops the running request at its next token or
/// prefill chunk.
#[derive(Default)]
struct Shutdown {
    requested: AtomicBool,
    cancel: AtomicBool,
}

impl Shutdown {
    fn requested(&self) -> bool {
        self.requested.load(Ordering::Acquire)
    }

    fn cancel(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
}

// --- HTTP plumbing -----------------------------------------------------------

#[derive(Serialize)]
struct ErrorEnvelope {
    error: ErrorBody,
}

#[derive(Serialize)]
struct ErrorBody {
    message: String,
    #[serde(rename = "type")]
    kind: &'static str,
}

fn error_json(kind: &'static str, message: impl Into<String>) -> Vec<u8> {
    serde_json::to_vec(&ErrorEnvelope {
        error: ErrorBody { message: message.into(), kind },
    })
    .unwrap_or_else(|_| b"{\"error\":{\"message\":\"error\"}}".to_vec())
}

fn send_json<T: Serialize>(stream: TcpStream, status: u16, value: &T) {
    let body = serde_json::to_vec(value).unwrap_or_default();
    if let Err(error) = http::respond(stream, status, "application/json", &body) {
        eprintln!("response error: {error:#}");
    }
}

fn send_error(
    stream: TcpStream,
    status: u16,
    kind: &'static str,
    message: impl Into<String>,
) {
    if let Err(error) =
        http::respond(stream, status, "application/json", &error_json(kind, message))
    {
        eprintln!("response error: {error:#}");
    }
}

/// Answers a request the engine never sees and logs why, so a client that
/// gives up on a 4xx/5xx can be traced in the server log.
fn refuse(
    stream: TcpStream,
    request: &str,
    status: u16,
    kind: &'static str,
    message: impl Into<String>,
) {
    let message = message.into();
    eprintln!("rejected {request} with {status}: {message}");
    send_error(stream, status, kind, message);
}

/// [`refuse`] for a request whose body was not read, or not read whole
/// ([`http::respond_unread`]). A 401 names the scheme it wants.
fn refuse_unread(
    stream: TcpStream,
    request: &str,
    status: u16,
    kind: &'static str,
    message: impl Into<String>,
) {
    let message = message.into();
    eprintln!("rejected {request} with {status}: {message}");
    let body = error_json(kind, message);
    let length = body.len().to_string();
    let mut headers = vec![("Content-Length", length.as_str())];
    if status == 401 {
        headers.push(("WWW-Authenticate", "Bearer"));
    }
    if let Err(error) =
        http::respond_unread(stream, status, "application/json", &headers, &body)
    {
        eprintln!("response error: {error:#}");
    }
}

/// What the engine sends the responder thread for one request.
enum Out {
    Start { status: u16, content_type: &'static str },
    Body(Vec<u8>),
    End,
}

/// The engine's handle on a request's response.
struct Sink {
    tx: Sender<Out>,
    cancelled: Arc<AtomicBool>,
    started: bool,
    /// The lineage id of the request's session once admission acquired it,
    /// for the dashboard ([`Engine::close`] ends its activity there).
    lineage: Option<u64>,
}

impl Sink {
    fn start(&mut self, status: u16, content_type: &'static str) {
        if !self.started {
            self.started = true;
            let _ = self.tx.send(Out::Start { status, content_type });
        }
    }

    fn send(&self, body: Vec<u8>) {
        let _ = self.tx.send(Out::Body(body));
    }

    fn sse(&self, value: &Value) {
        let mut line = b"data: ".to_vec();
        line.extend_from_slice(
            serde_json::to_string(value).unwrap_or_default().as_bytes(),
        );
        line.extend_from_slice(b"\n\n");
        self.send(line);
    }

    fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    fn end(&self) {
        let _ = self.tx.send(Out::End);
    }
}

struct Job {
    prepared: Prepared,
    sink: Sink,
    queued_at: Instant,
}

impl Job {
    /// Answers the request without running it.
    fn reject(self, status: u16, message: &str) {
        let mut sink = self.sink;
        sink.start(status, "application/json");
        sink.send(error_json("server_error", message));
        sink.end();
    }
}

/// What the HTTP threads (and the stop handler) send the engine thread.
enum Cmd {
    Job(Box<Job>),
    /// Wakes the engine so it notices a stop request; carries nothing.
    Wake,
    /// A generation request has arrived and is being parsed and tokenized:
    /// the engine wakes the GPU now (`MetalContext::wake`) so the residency
    /// the first submission after an idle second waits for overlaps that
    /// host work instead of following it. At most one is in the channel.
    Arrival,
    /// The idle unload or the pin hold changed (runtime settings): the
    /// engine computes its wait's deadline again. Carries nothing and
    /// touches neither the GPU nor the timers. At most one is in the channel.
    Settings,
}

/// The bookkeeping next to the engine's channel. `--queue` limits the jobs
/// waiting in it, which the channel's capacity no longer does because it
/// also carries control messages: its capacity is the limit plus one
/// arrival, one stop wake and one settings nudge, and this counts the jobs.
struct EngineQueue {
    limit: usize,
    waiting: AtomicUsize,
    arrival_pending: AtomicBool,
    settings_pending: AtomicBool,
}

impl EngineQueue {
    fn new(limit: usize) -> Self {
        Self {
            limit: limit.max(1),
            waiting: AtomicUsize::new(0),
            arrival_pending: AtomicBool::new(false),
            settings_pending: AtomicBool::new(false),
        }
    }

    /// The channel's capacity: every job the limit admits plus the three
    /// control messages (an arrival, a stop wake, a settings nudge), so
    /// none can be refused for lack of room.
    fn capacity(&self) -> usize {
        self.limit + 3
    }

    /// Whether the caller should send a [`Cmd::Settings`]: true unless one
    /// is already in the channel.
    fn claim_settings(&self) -> bool {
        !self.settings_pending.swap(true, Ordering::AcqRel)
    }

    /// The engine took the settings nudge (or sending it failed).
    fn settings_taken(&self) {
        self.settings_pending.store(false, Ordering::Release);
    }

    /// Whether the queue is full now: a request that finds it so is refused
    /// before its body is read and parsed. [`Self::admit`] decides.
    fn full(&self) -> bool {
        self.waiting.load(Ordering::Acquire) >= self.limit
    }

    /// Reserves a place for one job; false when the queue is full. A
    /// reservation is given back by [`Self::left`] once the job is received,
    /// or when sending it failed.
    fn admit(&self) -> bool {
        if self.waiting.fetch_add(1, Ordering::AcqRel) < self.limit {
            true
        } else {
            self.left();
            false
        }
    }

    fn left(&self) {
        self.waiting.fetch_sub(1, Ordering::AcqRel);
    }

    /// Whether the caller should send a [`Cmd::Arrival`]: true unless one
    /// is already in the channel.
    fn claim_arrival(&self) -> bool {
        !self.arrival_pending.swap(true, Ordering::AcqRel)
    }

    /// The engine took the arrival (or sending it failed).
    fn arrival_taken(&self) {
        self.arrival_pending.store(false, Ordering::Release);
    }

    /// Whether a job is waiting in the channel (the batch scheduler's cue to
    /// stop a request decoding alone at its next token and admit the job).
    fn has_waiting(&self) -> bool {
        self.waiting.load(Ordering::Acquire) > 0
    }
}

/// Relays one request's output from the engine to the client on the
/// connection's own thread. The connection is watched from here on, while
/// the request waits in the queue and the engine prefills it, not only once
/// the response has started: a failed write, a reset or a confirmed EOF
/// flags cancellation for the engine, which stops at the next prefill chunk
/// or decoded token.
fn relay(
    stream: TcpStream,
    http11: bool,
    rx: Receiver<Out>,
    cancelled: Arc<AtomicBool>,
) {
    let watched = http::Watched::new(stream, http11, cancelled.clone());
    let (status, content_type) = match rx.recv() {
        Ok(Out::Start { status, content_type }) => (status, content_type),
        // The engine ended the request without a response: the client is
        // gone (nothing to say) or something failed before it started.
        _ => {
            if !cancelled.load(Ordering::Relaxed) {
                let body = error_json("server_error", "internal server error");
                if let Err(error) = watched.respond(500, "application/json", &body) {
                    eprintln!("response error: {error:#}");
                }
            }
            return;
        }
    };
    let mut response = match http::ChunkedResponse::start(watched, status, content_type)
    {
        Ok(response) => response,
        Err(_) => {
            cancelled.store(true, Ordering::Relaxed);
            return;
        }
    };
    while let Ok(message) = rx.recv() {
        match message {
            Out::Body(bytes) => {
                if response.write_chunk(&bytes).is_err() {
                    // Keep draining so the engine's sends never block.
                    for _ in rx.iter() {}
                    return;
                }
            }
            Out::End => break,
            Out::Start { .. } => {}
        }
    }
    if cancelled.load(Ordering::Relaxed) {
        return;
    }
    if let Err(error) = response.finish() {
        eprintln!("response error: {error:#}");
    }
}

// --- engine ------------------------------------------------------------------

struct Engine<M: LanguageModel> {
    ctx: MetalContext,
    model: M,
    generator: Arc<Generator>,
    sessions: SessionStore<M>,
    scratch: M::Scratch,
    max_seq: usize,
    drafts: usize,
    /// How many sessions can run and whether they share a GPU pass.
    schedule: batch::Schedule,
    batch_verify: batch::verify::Policy,
    /// Eviction floors and manual cache sizes cannot raise this limit.
    admission_bytes: usize,
    next_id: u64,
    shutdown: Arc<Shutdown>,
    /// Where each finished request's numbers go for `GET /v1/timings`.
    timings: Arc<TimingsLog>,
    /// The paged n-gram table's preload while it runs in the background.
    preload: Option<BackgroundPreload>,
    /// The weights' pin (`--pin-weights`); dropped before the model.
    pin: pin::WeightPin,
    /// The thinking controls' markers and texts; `None` when the vocabulary
    /// lacks them (the controls are then ignored).
    thinking_tokens: Option<Arc<ThinkingTokens>>,
    /// Where the engine publishes what the dashboard shows.
    board: Arc<dashboard::Board>,
}

/// Where a request's text ends up when not streaming.
#[derive(Default)]
struct Collected {
    reasoning: String,
    content: String,
    tool_calls: Vec<ParsedToolCall>,
}

impl<M: LanguageModel> Engine<M> {
    fn load(
        model_dir: &Path,
        options: &ServeOptions,
        shared: &Shared,
        next_id: u64,
    ) -> Result<Self> {
        let Shared {
            generator,
            shutdown,
            timings,
            queue: _,
            thinking_tokens,
            board,
            settings,
        } = shared.clone();
        // `LILY_KERNEL_PROFILE=1`: per-kernel GPU times per pass, printed
        // after every answered request (diagnostic; the profile transport
        // serializes dispatches, so throughput under it is not comparable;
        // with batching, a request's print covers every pass since the
        // previous print, other requests' included).
        let mut ctx = if std::env::var_os("LILY_KERNEL_PROFILE").is_some() {
            MetalContext::new_with_profile(true)?
        } else {
            MetalContext::new()?
        };
        let started = Instant::now();
        let loop_sidecar = match &options.loop_sidecar {
            Some(o) => Some(o.clone()),
            None => crate::engine::sidecar::LoopSidecarOptions::from_env()?,
        };
        let default_load_mtp = if loop_sidecar.is_some() { 0 } else { 2 };
        let session_checkpoints = options.checkpoints_per_session
            + if options.decode_checkpoint_tokens > 0 {
                DECODE_CHECKPOINTS_PER_SESSION
            } else {
                0
            };
        let model = crate::engine::load_for_inference::<M>(
            &mut ctx,
            model_dir,
            &LoadOptions {
                ngram_storage: options.ngram_storage,
                ngram_checkpoint: options.ngram_checkpoint.clone(),
                mmproj: options.mmproj.clone(),
                dflash2: options.dflash2.clone(),
                loop_sidecar,
                mtp_drafts: options.mtp_drafts.unwrap_or(default_load_mtp),
                vision: options.vision,
                expert_slots: None,
                expert_usage: None,
                memory_limit: options.memory_limit,
                // The usage the cache measures goes next to the disk tier.
                expert_usage_out: options
                    .disk_cache_dir
                    .as_ref()
                    .map(|d| d.join("expert-usage.json")),
                // Under an expert cache the plan keeps one full session at
                // this context free, and the budget below is exactly that.
                session_context: Some(SessionContext {
                    max_seq: effective_max_seq::<M>(options.max_seq, 0),
                    checkpoints: CHECKPOINTS_PER_SESSION,
                    kv_format: options.kv_format.unwrap_or_default(),
                }),
                kv_format: options.kv_format.unwrap_or_default(),
                cached_states: options.cached_states.unwrap_or_default(),
                session_checkpoints: Some(session_checkpoints),
                repack_q8: options.repack_q8,
                repack_q4k: options.repack_q4k,
            },
        )?;
        check_memory_options(
            model.kv_format(),
            model.uses_single_session_expert_plan(),
            options.cache_bytes,
            options.max_batch,
            model.cache_budget_floor(),
        )?;
        let default_mtp_drafts = model.default_mtp_drafts(&ctx);
        let drafts =
            options.mtp_drafts.unwrap_or(default_mtp_drafts).min(model.max_drafts());
        let tower = model.vision_tower();
        let extra = model.extra_resident_bytes();
        let loaded_resident = ctx.current_allocated() + extra;
        eprintln!(
            "loaded {} in {:.1}s ({:.1} GB resident{}{}){}",
            model_id::<M>(),
            started.elapsed().as_secs_f64(),
            loaded_resident as f64 / 1e9,
            match tower {
                Some(VisionTower::Loaded { bytes, .. }) => {
                    format!(", {:.2} GB of it the vision tower", bytes as f64 / 1e9)
                }
                _ => String::new(),
            },
            if extra > 0 {
                format!(", {:.2} GB ANE outside Vulkan", extra as f64 / 1e9)
            } else {
                String::new()
            },
            if drafts > 0 {
                format!(", speculative decoding with up to {drafts} drafts per step")
            } else {
                String::new()
            }
        );
        if let Some(tower) = tower {
            eprintln!(
                "vision tower: {}",
                match tower {
                    VisionTower::Loaded { bytes, blocks } => {
                        format!(
                            "loaded ({:.2} GB, {blocks} blocks)",
                            bytes as f64 / 1e9
                        )
                    }
                    VisionTower::Absent => "absent from the checkpoint".to_string(),
                    VisionTower::Off => "off".to_string(),
                }
            );
        }
        if let Some(audio) = model.audio_tower() {
            eprintln!(
                "audio tower: {}",
                match audio {
                    VisionTower::Loaded { bytes, blocks } if bytes > 0 => {
                        format!(
                            "loaded ({:.2} GB, {blocks} blocks)",
                            bytes as f64 / 1e9
                        )
                    }
                    VisionTower::Loaded { blocks, .. } => {
                        format!("loaded ({blocks} blocks)")
                    }
                    VisionTower::Absent => "absent from the checkpoint".to_string(),
                    VisionTower::Off => "off".to_string(),
                }
            );
        }
        // The weights' pin acts only on the buffers the load allocated, so
        // it changes nothing in the plan; it pins at the first request.
        let weight_buffers = model.weight_buffers();
        let (_, pin_bytes) = pin::page_ranges(&weight_buffers);
        let decision = pin::decide(&pin::PinInputs {
            mode: options.pin_weights,
            planned_memory: model.planned_memory(),
            physical_memory: crate::engine::memory::physical_memory(),
            wire_limit: crate::stats::user_wire_limit(),
            pin_bytes,
            locked_elsewhere: match model.paged_table() {
                Some(table) if options.ngram_lock => table.bytes(),
                _ => 0,
            },
            expert_cache: model.uses_single_session_expert_plan(),
        });
        match &decision {
            pin::PinDecision::Pin => eprintln!(
                "weights: pinning {:.1} GB in memory from the first request on, released {}{} or under \
                 memory pressure",
                pin_bytes as f64 / 1e9,
                if settings.pin_hold_secs() > 0 {
                    format!(
                        "after {} without a request",
                        describe_secs(settings.pin_hold_secs())
                    )
                } else {
                    "at the unload".to_owned()
                },
                settings.provisional(),
            ),
            pin::PinDecision::Skip(why) => eprintln!("pin skipped: {why}"),
        }
        let pin = pin::WeightPin::new(
            weight_buffers,
            decision,
            settings.pin_hold_secs(),
            crate::stats::pressure_level,
        )?
        .with_hold(settings.pin_hold_handle())
        .with_mirror(board.pin_mirror());
        let max_seq =
            effective_max_seq::<M>(options.max_seq, model.max_position_embeddings());
        ensure!(max_seq > 1, "max_seq must be at least 2");
        let before_scratch = ctx.current_allocated();
        let mut scratch = model.new_scratch_with_capacity(&ctx, max_seq)?;
        warm_up(&ctx, &model, &mut scratch)?;

        let requested_batch = options.max_batch.unwrap_or(DEFAULT_MAX_BATCH);
        let plan = crate::engine::memory::ExecutionPlan::build(
            &ctx,
            &model,
            &mut scratch,
            crate::engine::memory::ExecutionRequest {
                max_seq,
                checkpoints: session_checkpoints,
                requested_batch,
                before_scratch,
                cache_bytes: options.cache_bytes,
                rotate: std::env::var("LILY_SESSION_RR").as_deref() == Ok("1"),
            },
        )?;
        let budget = plan.cache_bytes;
        let per_request = plan.session_bytes;
        let schedule = plan.schedule;
        let gb = |bytes: usize| bytes as f64 / 1e9;
        eprintln!(
            "memory: {:.2} GB resident (including {:.2} GB scratch), {:.2} GB paged, \
             {:.2} GB working set, {:.2} GB session cache ({:?}{}{}), \
             {:.2} GB per {max_seq}-token session with {} checkpoints ({})",
            gb(plan.resident),
            gb(plan.scratch),
            gb(plan.paged),
            gb(plan.working_set),
            gb(budget),
            plan.source,
            if plan.floored { ", floor applied" } else { "" },
            if plan.limited { ", footprint cap applied" } else { "" },
            gb(per_request),
            session_checkpoints,
            model.kv_format_name(),
        );
        if per_request > budget {
            eprintln!(
                "warning: a request using the whole {max_seq}-token context exceeds the cache budget; \
                 lower --max-seq or raise --cache-bytes"
            );
        }
        let mut sessions = SessionStore::new(
            budget,
            options.max_sessions,
            options.checkpoints_per_session,
        )
        .with_lineages(board.lineages());
        let max_batch = schedule.max_active;
        if let Some(bytes) = schedule.rr_reserve {
            sessions = sessions.with_acquire_reserve(bytes);
            eprintln!(
                "session round-robin: up to {max_batch} active sessions, one per GPU pass, \
                 reserving {:.2} GB per session",
                gb(bytes)
            );
        } else if let Some(bytes) = plan.rotation_bytes {
            eprintln!(
                "session round-robin: off, two sessions of {:.2} GB each exceed the cache budget",
                gb(bytes)
            );
        } else if requested_batch > 1 && max_batch == 1 {
            eprintln!(
                "batching: off, {} cannot batch decode steps in this configuration (the expert cache, \
                 or a --memory-limit-gb fit of one session)",
                model_id::<M>()
            );
        } else if requested_batch > 1 {
            eprintln!(
                "batching: up to {max_batch} requests decode together{}",
                if max_batch < requested_batch {
                    format!(
                        " (--max-batch {} capped by what {} batches)",
                        requested_batch,
                        model_id::<M>()
                    )
                } else {
                    String::new()
                }
            );
        }
        // A fitted --memory-limit-gb: the request's session at its largest
        // is kept free of resident ones.
        if let Some(reserve) = model.acquire_reserve() {
            eprintln!(
                "session cache: {:.2} GB of the budget kept free for the request's session (the whole \
                 fitted context with its checkpoints); one request at a time",
                gb(reserve as usize)
            );
            if reserve as usize > budget {
                eprintln!(
                    "warning: the session cache budget is below one fitted session; requests evict \
                     every resident session"
                );
            }
            sessions = sessions.with_acquire_reserve(reserve as usize);
        }
        // The expert cache's plan reserved one session with exactly
        // `CHECKPOINTS_PER_SESSION` snapshots; more would outgrow it.
        if model.session_reserve().is_some() {
            if options.decode_checkpoint_tokens > 0 {
                eprintln!(
                    "session cache: no decode checkpoints (the expert cache budgets one session with {CHECKPOINTS_PER_SESSION} checkpoints)"
                );
            }
        } else if options.decode_checkpoint_tokens > 0 {
            sessions = sessions.with_decode_checkpoints(
                options.decode_checkpoint_tokens,
                DECODE_CHECKPOINTS_PER_SESSION,
            );
            eprintln!(
                "session cache: decode checkpoints every {} generated tokens, at most {DECODE_CHECKPOINTS_PER_SESSION} per session{}",
                options.decode_checkpoint_tokens,
                model
                    .session_bytes(max_seq, 1)
                    .zip(model.session_bytes(max_seq, 0))
                    .map(|(with, without)| format!(
                        " ({:.0} MB each)",
                        with.saturating_sub(without) as f64 / 1e6
                    ))
                    .unwrap_or_default()
            );
        }
        if let (Some(dir), true) =
            (&options.disk_cache_dir, options.disk_cache_bytes > 0)
        {
            match model.persistence_format() {
                Some(format) => {
                    // No expiry pass before the database's TTL is known:
                    // the flag's could delete what the stored one keeps.
                    let disk = disk::DiskStore::open_gated(
                        dir,
                        &format,
                        options.disk_cache_bytes,
                        settings.disk_cache_ttl_handle(),
                        settings.expiry_gate(),
                    )?;
                    eprintln!(
                        "session cache: disk tier at {} ({} entries, {} durable, {:.1}/{:.1} GB, entries expire after {}{}; \
                         durable prefix entries {})",
                        disk.dir().display(),
                        disk.len(),
                        disk.durable_len(),
                        disk.used_bytes() as f64 / 1e9,
                        disk.budget_bytes() as f64 / 1e9,
                        if disk.max_age_secs() == 0 {
                            "never".to_owned()
                        } else {
                            format!(
                                "{:.1} days unused",
                                disk.max_age_secs() as f64 / 86_400.0
                            )
                        },
                        settings.provisional(),
                        match settings.durable_min_tokens() {
                            0 => "off".to_owned(),
                            n => format!("from {n} shared tokens"),
                        },
                    );
                    sessions = sessions
                        .with_disk(disk)
                        .with_durable_min_tokens(settings.durable_min_tokens_handle());
                    // Under the expert cache the budget is exactly the one
                    // session the plan reserved: every new session evicts the
                    // last one, and the small machine keeps its behaviour.
                    if !model.uses_single_session_expert_plan()
                        && model.session_reserve().is_none()
                    {
                        let floor = model
                            .session_bytes(WRITE_AHEAD_FLOOR_TOKENS, 0)
                            .map_or(1 << 30, |b| b as usize);
                        sessions = sessions.with_write_ahead(floor);
                        eprintln!(
                            "session cache: evictions are written ahead in the background between requests, \
                             keeping room for a new session of at least {:.1} GB ({WRITE_AHEAD_FLOOR_TOKENS} tokens) \
                             free of writes",
                            gb(floor)
                        );
                    } else {
                        eprintln!(
                            "session cache: no write ahead (the expert cache budgets one session)"
                        );
                    }
                }
                None => eprintln!(
                    "session cache: {} cannot persist sessions; disk tier off",
                    model_id::<M>()
                ),
            }
        }
        // The table's preload starts last, once the weights are resident and
        // warm-up is done, and runs while the engine serves: the first
        // requests do not wait for 32 GB of reads, and a row they need before
        // the preload reaches it is read on demand.
        // The default preload only where the page cache can hold the table
        // beside what the GPU allocated and a 12 GB reserve for the system:
        // on a 64 GB machine serving the 45 GB Q2 GGUF it cannot, and reading
        // 27 GB through a full page cache would only evict what it read.
        // `--ngram-lock` asks for it regardless.
        let preload_fits = |table_bytes: u64| {
            const RESERVE: u64 = 12 << 30;
            crate::engine::memory::physical_memory().is_none_or(|ram| {
                ram.saturating_sub(
                    (ctx.current_allocated() + model.extra_resident_bytes()) as u64,
                ) >= table_bytes + RESERVE
            })
        };
        let preload = match model.paged_table() {
            Some(table)
                if options.ngram_preload
                    && !options.ngram_lock
                    && !preload_fits(table.bytes()) =>
            {
                eprintln!(
                    "paged weights: {:.1} GB do not fit the page cache beside {:.1} GB allocated; not \
                     preloading them (rows are read on demand; --ngram-lock preloads anyway)",
                    table.bytes() as f64 / 1e9,
                    ctx.current_allocated() as f64 / 1e9
                );
                None
            }
            Some(table) if options.ngram_preload || options.ngram_lock => {
                let lock = options.ngram_lock;
                eprintln!(
                    "paged weights: preloading {:.1} GB in the background{}",
                    table.bytes() as f64 / 1e9,
                    if lock { ", locking it" } else { "" }
                );
                Some(table.preload_in_background(lock, move |outcome, secs| {
                    match outcome {
                        Ok(done) => eprintln!(
                            "paged weights: {:.1} GB resident after the background preload {} in {secs:.1}s \
                             ({:.1} GB read){}",
                            done.resident as f64 / 1e9,
                            if done.stopped { "stopped" } else { "finished" },
                            done.read as f64 / 1e9,
                            if lock && !done.stopped { ", locked" } else { "" }
                        ),
                        Err(error) => eprintln!(
                            "paged weights: the background preload failed after {secs:.1}s: {error:#}"
                        ),
                    }
                })?)
            }
            _ => None,
        };
        board.loaded(dashboard::Loaded {
            default_mtp_drafts,
            max_batch,
            weights_bytes: pin_bytes,
            ngram: model.ngram_table_bytes().map(|bytes| dashboard::NgramFacts {
                bytes,
                paged: model.paged_table().map(|table| Arc::downgrade(&table)),
            }),
        });
        let engine = Self {
            ctx,
            model,
            generator,
            sessions,
            scratch,
            max_seq,
            drafts,
            schedule,
            admission_bytes: plan.admission_bytes,
            batch_verify: batch::verify::Policy::new(options.mtp_drafts),
            next_id,
            shutdown,
            timings,
            preload,
            pin,
            thinking_tokens,
            board,
        };
        engine.publish();
        Ok(engine)
    }

    /// Publishes the session cache as it is now to the dashboard.
    fn publish(&self) {
        self.board.publish(dashboard::StoreView::of(&self.sessions, Some(&self.model)));
    }

    /// Takes the engine down: every resident session goes to the disk tier
    /// (or is lost when there is none), then the scratch, the sessions, the
    /// model and finally the Metal context are dropped, which releases the
    /// GPU buffers and the n-gram mapping. Returns the request counter so
    /// ids stay unique across a reload.
    fn unload(self, reason: &str) -> u64 {
        let started = Instant::now();
        let Engine {
            ctx,
            model,
            generator: _,
            mut sessions,
            scratch,
            next_id,
            preload,
            pin,
            board,
            ..
        } = self;
        // Unlocked before any buffer is released: the pin holds handles on
        // the weights, so they cannot be freed while locked.
        drop(pin);
        // A preload still running holds the table's mappings; it stops at its
        // next 8 MB piece and logs how far it got.
        if let Some(mut preload) = preload {
            preload.stop();
        }
        let resident = ctx.current_allocated() + model.extra_resident_bytes();
        // A faulted queue cannot run the snapshot blits, and what its last
        // command buffers left in the caches is not trustworthy either: the
        // sessions are dropped and clients re-prefill (the disk tier's
        // earlier copies were written by a healthy queue and stay valid).
        let faulted = ctx.fault().is_some();
        let (spilled, dropped) =
            if faulted { (0, sessions.drop_all()) } else { sessions.spill_all(&ctx) };
        let spill_secs = started.elapsed().as_secs_f64();
        board.unloaded(dashboard::StoreView::of::<M>(&sessions, None));
        drop(scratch);
        drop(sessions);
        drop(model);
        // Only the context's own arenas may remain here; anything else
        // would be a buffer something outside the engine still holds.
        let left = ctx.current_allocated();
        let allocations = ctx.resident_allocations();
        drop(ctx);
        eprintln!(
            "{reason}: unloaded {} in {:.1}s ({:.1} GB was resident; {spilled} sessions spilled to disk, \
             {dropped} dropped{}, in {spill_secs:.1}s; {:.2} GB in {allocations} pool allocations \
             released with the context)",
            model_id::<M>(),
            started.elapsed().as_secs_f64(),
            resident as f64 / 1e9,
            if faulted {
                " without spilling (GPU faulted; their state is not trustworthy)"
            } else {
                ""
            },
            left as f64 / 1e9,
        );
        next_id
    }

    /// Between requests: lets the session cache write the next evictions
    /// ahead (see [`SessionStore::write_ahead`]), and publishes the cache
    /// when a write started or finished. Returns whether a write is in
    /// flight, which the engine loop then polls for (every 50 ms: unchanged
    /// polls publish nothing).
    fn write_ahead(&mut self) -> bool {
        let shape = |s: &SessionStore<M>| {
            (s.writing(), s.len(), s.disk().map(|d| (d.len(), d.used_bytes())))
        };
        let before = shape(&self.sessions);
        let writing = self.sessions.write_ahead(&self.ctx);
        if shape(&self.sessions) != before {
            self.publish();
        }
        writing
    }

    /// Testing only: makes the context fail its next submission the way a
    /// reported GPU error would.
    fn inject_fault(&self) {
        self.ctx.inject_fault("injected by --debug-inject-metal-fault");
    }

    /// Runs one request and answers it. Returns the GPU fault the context
    /// recorded, if any: the engine is then unusable and must be replaced,
    /// even when this request happened to finish before the feedback arrived.
    fn serve(&mut self, job: Job) -> Option<String> {
        let Opened { p, mut sink, in_flight, queued } = self.open(job);
        let stream = p.stream;
        let result = self.run(p, &mut sink, queued, in_flight.pinned());
        let ending = match &result {
            Ok(()) => Ending::Answered,
            Err(error) => Ending::Failed(error),
        };
        self.close(sink, in_flight, stream, ending)
    }

    /// One request alone: its admission with the prefill straight through
    /// ([`Engine::admit`]), the production decode loop
    /// ([`Generator::generate_checkpointed`], speculation and parking
    /// included), then its answer ([`Engine::answer`]). `queued` and `pinned`
    /// go to its timings.
    fn run(
        &mut self,
        p: Prepared,
        sink: &mut Sink,
        queued: Duration,
        pinned: bool,
    ) -> Result<()> {
        // Work on the user's behalf for as long as the request runs.
        let _activity = crate::activity::Activity::begin("lily: serving a request");
        if sink.cancelled() {
            return Ok(());
        }
        // The parser borrows the tokenizer for the request's life: not
        // through `self`, which admission and the answer take.
        let generator = self.generator.clone();
        let Some(mut admitted) =
            self.admit(p, sink, queued, pinned, &generator, &mut Alone)?
        else {
            return Ok(());
        };

        let Engine { ctx, model, scratch, drafts, shutdown, .. } = self;
        let n = admitted.facts.n;
        let Admitted { p, session, decode_checkpoints, parser, out, thinking, .. } =
            &mut admitted;
        let options = GenerateOptions {
            max_tokens: p.max_tokens,
            sampling: &p.sampling,
            stop_tokens: &[],
            ignore_eos: p.ignore_eos,
            drafts: *drafts,
            thinking: thinking.as_ref(),
        };
        let checkpointer: &mut dyn DecodeCheckpointer<M::State> = decode_checkpoints;
        let decode_started = Instant::now();
        let generation = generator.generate_checkpointed(
            ctx,
            model,
            &mut session.state,
            scratch,
            &p.prompt[n - 1..],
            &options,
            Some(checkpointer),
            &mut |token| {
                out.drew();
                let events = parser.push(token)?;
                out.deliver(events, sink);
                Ok(!sink.cancelled() && !parser.stopped && !shutdown.cancel())
            },
        )?;
        self.answer(
            admitted,
            sink,
            Decoded {
                tokens: &generation.tokens,
                finish: generation.finish,
                drafted: generation.drafted,
                accepted: generation.accepted,
                started: decode_started,
                batch: None,
            },
            0,
        )
    }
}

/// The tokens that open a user turn in the chat template,
/// `<|im_start|>user\n`, encoded as the chat prompt encodes the template's
/// own opener (the marker as the special token, then the text; for
/// Qwen3.8-Flash-Next that is `[248045, 846, 198]`, the golden prompts'
/// ids). Message text cannot produce it: its special spellings are encoded
/// as text ([`crate::tokenizer::Tokenizer::encode_chat`]). Empty, which
/// turns the durable boundary's snap off, when the vocabulary has no
/// `<|im_start|>`.
fn user_turn_opener(tokenizer: &crate::tokenizer::Tokenizer) -> Vec<u32> {
    let Some(start) = tokenizer.token_id("<|im_start|>") else {
        return Vec::new();
    };
    match tokenizer.encode("<|im_start|>user\n") {
        Ok(ids) if ids.len() > 1 && ids[0] == start => ids,
        _ => Vec::new(),
    }
}

/// How the session cache reused a lineage behind its live end, for the
/// request's log line: cut back in place (by how many tokens) or forked.
fn describe_reuse(cut_back: Option<usize>, forked: bool) -> String {
    match (cut_back, forked) {
        (Some(dropped), _) => format!(", cut back by {dropped}"),
        (None, true) => ", forked".to_owned(),
        (None, false) => String::new(),
    }
}

/// A response id, `chatcmpl-<created>-<n>` or `cmpl-…`, unique within the
/// process; advances the counter.
fn response_id(kind: Kind, created: u64, next_id: &mut u64) -> String {
    let id = format!(
        "{}-{created}-{}",
        if kind == Kind::Chat { "chatcmpl" } else { "cmpl" },
        *next_id
    );
    *next_id += 1;
    id
}

fn call_id(request_id: &str, index: usize) -> String {
    let digest = request_id.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ b as u64).wrapping_mul(0x100_0000_01b3)
    });
    format!("call_{:016x}{index:02}", digest)
}

fn chunk(
    id: &str,
    created: u64,
    model: &str,
    delta: Value,
    finish_reason: Option<&str>,
) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    })
}

fn text_chunk(
    id: &str,
    created: u64,
    model: &str,
    text: &str,
    finish_reason: Option<&str>,
) -> Value {
    json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "text": text, "finish_reason": finish_reason, "logprobs": null}],
    })
}

/// Runs a throwaway two-token prompt and two decode steps, so the first real
/// request does not pay the first-use costs: building the pipelines a short
/// request needs (kernels only long contexts reach, sparse attention, still
/// build on first use) and the first submissions after the weights were
/// allocated, which wait while their residency is established. Building is
/// cheap once Metal's shader cache holds the libraries (56 pipelines in
/// 20 ms on the four-layer checkpoint; about 1.5 s for every source cold);
/// the first submission is the larger part (about 10 ms per GB allocated
/// on an idle machine). The log line splits the time up to tell which
/// dominates on this machine, with the system's paging over it.
fn warm_up<M: LanguageModel>(
    ctx: &MetalContext,
    model: &M,
    scratch: &mut M::Scratch,
) -> Result<()> {
    let started = Instant::now();
    let (built_before, build_secs_before) = ctx.build_stats();
    let counters_before = crate::stats::counters();
    let vm_before = crate::stats::vm_counters();
    let greedy = SamplingParams::greedy();
    let mut state = model.new_state(ctx, 4)?;
    scratch.begin_request();
    // Two arbitrary in-vocabulary ids: the values do not matter, only that the
    // prefill and decode graphs get encoded once.
    model.prefill(
        ctx,
        &mut state,
        scratch,
        &[1, 2],
        Some(Draw { params: &greedy, step: 0 }),
    )?;
    let decode_started = Instant::now();
    for (step, (slot_in, _slot_out)) in [(0, 1), (1, 0)].into_iter().enumerate() {
        let token = scratch.next_token().view(slot_in, &[1])?.to_u32()?[0];
        crate::engine::submit_decode(
            model,
            ctx,
            &mut state,
            scratch,
            slot_in,
            token,
            Draw { params: &greedy, step: step + 1 },
        )?
        .wait()?;
    }
    let decode_secs = decode_started.elapsed().as_secs_f64();
    // Snapshot/restore compile no shaders but exercise the blit path once.
    let snapshot = state.snapshot(ctx)?;
    // The session cache persists a state at rest from its own buffers
    // (`live_layout`, what the write ahead and a spill write as the live
    // end) instead of a snapshot of it; the two must be the same bytes, or a
    // session read back from disk would resume from another recurrent state.
    // Checked before the restore, which resets the conv window slot.
    if model.persistence_format().is_some() {
        let (live, taken) = (state.live_layout()?, snapshot.layout()?);
        // SAFETY: the state and the snapshot are borrowed here and the GPU
        // is idle on both (the snapshot's blit was waited for).
        ensure!(
            unsafe { crate::engine::layouts_equal(&live, &taken) },
            "the live recurrent state does not lay out like its snapshot"
        );
    }
    state.restore(ctx, &snapshot)?;
    // The expert cache's plan reserves a session from the shapes alone
    // (`crate::engine::MemoryPolicy::session_bytes`); a drift from what a real state and
    // snapshot hold would silently under- or over-reserve.
    if let (Some(live), Some(with_one)) =
        (model.session_bytes(4, 0), model.session_bytes(4, 1))
    {
        let (state_bytes, snapshot_bytes) =
            (state.bytes() as u64, snapshot.bytes() as u64);
        if live != state_bytes || with_one - live != snapshot_bytes {
            eprintln!(
                "warning: the session size formula gives {live} B per state and {} B per snapshot, \
                 the loaded model holds {state_bytes} and {snapshot_bytes}; the expert cache's session \
                 reserve is off by that much",
                with_one - live
            );
        }
    }
    // Compile speculative drafting and verification pipelines at startup so
    // the first live request does not absorb cold shader compilation.
    if model.max_drafts() > 0 {
        let warm_k = model.max_drafts().min(3);
        let init_drafts =
            model.draft_initial(ctx, &mut state, scratch, 1, warm_k, &greedy, 1)?;
        if !init_drafts.is_empty() {
            let (_sampled, pending) = model.verify(
                ctx,
                &mut state,
                scratch,
                1,
                &init_drafts,
                &greedy,
                1,
                warm_k,
            )?;
            model.finish_speculation(ctx, &mut state, scratch, 0, false, pending)?;
        }
    }
    let (built, build_secs) = ctx.build_stats();
    let prefill = crate::stats::counters().since(counters_before).prefill;
    let vm = crate::stats::vm_counters()
        .zip(vm_before)
        .map(|(after, before)| after.since(before));
    eprintln!(
        "warm-up done in {:.1}s: {} pipelines built in {:.2}s; prefill encode {:.2}s, GPU {:.2}s, \
         waiting {:.2}s; two decode steps {:.2}s{}",
        started.elapsed().as_secs_f64(),
        built - built_before,
        build_secs - build_secs_before,
        prefill.encode_secs,
        prefill.gpu_secs,
        prefill.wait_secs,
        decode_secs,
        vm.map(|v| format!(
            "; system paging meanwhile: pageins {} swapins {} swapouts {} compressions {} decompressions {}",
            v.pageins, v.swapins, v.swapouts, v.compressions, v.decompressions
        ))
        .unwrap_or_default(),
    );
    Ok(())
}

// --- startup -----------------------------------------------------------------

/// Whether `model_type` at `model_dir` is already served by a native
/// hand-tuned or embedding backend rather than the declarative
/// [`crate::graph_ir::GraphModel`] fallback.
///
/// For safetensors directories, only backends that actually implement directory
/// loading return `true`; GGUF-only backends (such as `muse-glimmer` or
/// `gemma-embedding2`) return `false` so directory checkpoints with those
/// `model_type` values can still be wired and served via `lily-graph.json`.
fn has_native_backend(model_dir: &Path, model_type: &str) -> bool {
    if model_type == crate::graph_ir::ARCH {
        return false;
    }
    if model_dir.is_dir() {
        if EmbeddingBackend::identify(model_type) == Some(EmbeddingBackend::Mistral) {
            return true;
        }
        #[cfg(target_os = "linux")]
        if model_type == crate::mistral5::ARCH {
            return crate::mistral5::candidate(model_dir);
        }
        if matches!(
            model_type,
            crate::qwen36::config::ARCH
                | crate::qwen36::config::ARCH_DENSE
                | "qwen3_5"
                | "qwen3_5_text"
                | "qwen3_5_moe"
        ) {
            return crate::qwen36::mlx::is_mlx_dir(model_dir);
        }
        if matches!(model_type, crate::gemma4::config::ARCH | "gemma4_text") {
            return crate::gemma4::mlx::is_mlx_dir(model_dir);
        }
        if matches!(model_type, crate::glm53::config::ARCH | "glm5_next") {
            return crate::glm53::mlx::is_mlx_dir(model_dir);
        }
        if matches!(model_type, crate::deepseek4::config::ARCH | "deepseek_v4") {
            return crate::deepseek4::mlx::is_mlx_dir(model_dir);
        }
        return matches!(
            model_type,
            "qwen4_exp"
                | "qwen4_moe"
                | crate::inkling2::config::ARCH_LOOP
                | crate::inkling2::config::ARCH_PLAIN
        );
    }
    if EmbeddingBackend::identify(model_type).is_some() {
        return true;
    }
    crate::dispatch_generation_model!(model_type, |_M| true, |_other| false)
}

fn use_graph_ir_env() -> bool {
    if std::env::var("LILY_LEGACY_BACKEND").as_deref() == Ok("1") {
        return false;
    }
    std::env::var("LILY_USE_GRAPH_IR").as_deref() != Ok("0")
}

/// Whether `model_dir` is a known generation directory checkpoint that
/// [`crate::graph_ir::GraphModel`] loads directly without a `lily-graph.json`.
fn has_builtin_graph_dir(model_dir: &Path, model_type: &str) -> bool {
    if !model_dir.is_dir() {
        return false;
    }
    #[cfg(target_os = "linux")]
    if crate::mistral5::candidate(model_dir) || model_type == crate::mistral5::ARCH {
        return true;
    }
    if matches!(
        model_type,
        "glm5_next"
            | "deepseek_v4"
            | "qwen4_exp"
            | "qwen4_moe"
            | crate::inkling2::config::ARCH_LOOP
            | crate::inkling2::config::ARCH_PLAIN
    ) {
        return true;
    }
    if matches!(
        model_type,
        crate::qwen36::config::ARCH
            | crate::qwen36::config::ARCH_DENSE
            | "qwen3_5"
            | "qwen3_5_text"
            | "qwen3_5_moe"
    ) {
        return crate::qwen36::mlx::is_mlx_dir(model_dir);
    }
    if matches!(model_type, crate::gemma4::config::ARCH | "gemma4_text") {
        return crate::gemma4::mlx::is_mlx_dir(model_dir);
    }
    false
}

/// Pure helper backing [`needs_auto_wire`] so tests can exercise both
/// `force_graph = false` and `force_graph = true` without mutating process env.
pub(crate) fn needs_auto_wire_with(model_dir: &Path, force_graph: bool) -> bool {
    if !model_dir.is_dir()
        || model_dir.join("lily-graph.json").symlink_metadata().is_ok()
    {
        return false;
    }
    if let Ok(arch) = checkpoint_model_type_with(model_dir, false) {
        if EmbeddingBackend::identify(&arch).is_some() {
            return false;
        }
        if force_graph {
            return !has_builtin_graph_dir(model_dir, &arch);
        }
        if has_native_backend(model_dir, &arch) {
            return false;
        }
    }
    true
}

/// Whether `model_dir` is a directory without `lily-graph.json` that is not
/// already handled by a native hand-tuned or embedding backend.
pub fn needs_auto_wire(model_dir: &Path) -> bool {
    needs_auto_wire_with(model_dir, use_graph_ir_env())
}

fn read_graph_dims(model_dir: &Path) -> Option<crate::graph_ir::ModelDims> {
    let bytes = std::fs::read(model_dir.join("lily-graph.json")).ok()?;
    let spec: crate::graph_ir::ModelGraphSpec = serde_json::from_slice(&bytes).ok()?;
    Some(spec.dims)
}

/// Pure helper backing [`checkpoint_model_type`] so unit tests can exercise
/// `LILY_USE_GRAPH_IR=1` without mutating process environment variables.
pub(crate) fn checkpoint_model_type_with(
    model_dir: &Path,
    force_graph: bool,
) -> Result<String> {
    let has_graph = model_dir.is_dir() && model_dir.join("lily-graph.json").is_file();
    if has_graph && force_graph {
        return Ok(crate::graph_ir::ARCH.to_string());
    }
    if has_graph {
        match read_config(model_dir).ok().and_then(|c| {
            c.get("model_type").and_then(Value::as_str).map(str::to_string)
        }) {
            Some(native) if has_native_backend(model_dir, &native) => {
                return Ok(native);
            }
            _ => return Ok(crate::graph_ir::ARCH.to_string()),
        }
    }
    let config = read_config(model_dir)?;
    let model_type = config
        .get("model_type")
        .or_else(|| config.get("text_config").and_then(|t| t.get("model_type")))
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .with_context(|| {
            format!("{} has no model_type", model_dir.join("config.json").display())
        })?;
    if force_graph {
        if crate::gguf::is_gguf(model_dir) {
            if matches!(
                model_type.as_str(),
                "qwen35"
                    | "qwen35moe"
                    | "gemma4"
                    | "muse-glimmer"
                    | "glm5-next"
                    | "deepseek4"
                    | "qwen4_exp"
                    | "qwen4exp"
                    | "inkling2_loop"
                    | "inkling2"
            ) {
                return Ok(crate::graph_ir::ARCH.to_string());
            }
        } else if has_builtin_graph_dir(model_dir, model_type.as_str()) {
            return Ok(crate::graph_ir::ARCH.to_string());
        }
    }
    Ok(model_type)
}

/// The `model_type` a checkpoint's `config.json` declares, or `"graph_ir"` when
/// `lily-graph.json` is present and either no native backend matches or
/// `LILY_USE_GRAPH_IR=1` is set.
pub fn checkpoint_model_type(model_dir: &Path) -> Result<String> {
    checkpoint_model_type_with(model_dir, use_graph_ir_env())
}

fn read_config(model_dir: &Path) -> Result<Value> {
    if crate::gguf::is_gguf(model_dir) {
        return gguf_config(model_dir);
    }
    if crate::mistral5::candidate(model_dir) {
        return crate::mistral5::config(model_dir);
    }
    let path = model_dir.join("config.json");
    if !path.exists()
        && let Some(dims) = read_graph_dims(model_dir)
    {
        return Ok(serde_json::json!({
            "model_type": crate::graph_ir::ARCH,
            "eos_token_id": dims.eos_token_ids,
            "max_position_embeddings": dims.max_position_embeddings,
        }));
    }
    let bytes =
        std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_slice(&bytes).context("parsing config.json")
}

/// What `config.json` would say of a GGUF checkpoint (GLM 5.3 Flash,
/// Gemma 4), from
/// its metadata: the model type is the architecture, the stop ids its eos,
/// eot and eom tokens.
fn gguf_config(path: &Path) -> Result<Value> {
    let g = crate::gguf::Gguf::open(path)?;
    let arch = g.architecture()?.to_string();
    if arch == crate::qwen4exp::gguf::ARCH {
        // Qwen3.8-Flash-Next in llama.cpp's schema: lily's model type.
        let cfg = crate::qwen4exp::gguf::config_from_gguf(&g)?;
        return Ok(serde_json::json!({
            "model_type": "qwen4_exp",
            "eos_token_id": cfg.eos_token_id.as_vec(),
            "max_position_embeddings": cfg.max_position_embeddings,
        }));
    }
    let mut config = serde_json::json!({ "model_type": arch });
    let stops = crate::dispatch_generation_model!(
        arch.as_str(),
        |M| M::gguf_stop_ids(&g)?,
        |other| match EmbeddingBackend::identify(other) {
            Some(EmbeddingBackend::Gemma2) => Some(Vec::new()),
            _ => None,
        },
    );
    if let Some(stops) = stops {
        config["eos_token_id"] = serde_json::json!(stops);
        config["max_position_embeddings"] =
            serde_json::json!(g.u64(&format!("{arch}.context_length"))?);
    }
    Ok(config)
}

/// `eos_token_id` from `config.json` (top level or `text_config`), int or list,
/// falling back to `lily-graph.json`'s `dims.eos_token_ids` only when the
/// `graph_ir` backend is selected.
fn checkpoint_eos_ids(model_dir: &Path) -> Result<Vec<u32>> {
    let config = read_config(model_dir)?;
    let value = config
        .get("eos_token_id")
        .or_else(|| config.get("text_config").and_then(|t| t.get("eos_token_id")));
    let ids: Vec<u32> = match value {
        Some(Value::Number(n)) => n.as_u64().map(|v| v as u32).into_iter().collect(),
        Some(Value::Array(items)) => {
            items.iter().filter_map(|v| v.as_u64()).map(|v| v as u32).collect()
        }
        _ => Vec::new(),
    };
    if !ids.is_empty() {
        return Ok(ids);
    }
    if checkpoint_model_type(model_dir).ok().as_deref() == Some(crate::graph_ir::ARCH)
        && let Some(dims) = read_graph_dims(model_dir)
    {
        return Ok(dims.eos_token_ids);
    }
    Ok(Vec::new())
}

/// `max_position_embeddings` from `config.json` (top level or `text_config`).
/// When `graph_ir` is selected, falls back to (and is capped by)
/// `lily-graph.json`'s `dims.max_position_embeddings` so the server limit agrees
/// with `GraphModel::max_position_embeddings()`.
fn checkpoint_max_position_embeddings(model_dir: &Path) -> Result<usize> {
    let config = read_config(model_dir)?;
    let declared = config
        .get("max_position_embeddings")
        .or_else(|| {
            config.get("text_config").and_then(|t| {
                t.get("max_position_embeddings").or_else(|| t.get("model_max_length"))
            })
        })
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    if checkpoint_model_type(model_dir).ok().as_deref() == Some(crate::graph_ir::ARCH)
        && let Some(dims) = read_graph_dims(model_dir)
        && dims.max_position_embeddings > 0
    {
        return Ok(if declared > 0 {
            declared.min(dims.max_position_embeddings)
        } else {
            dims.max_position_embeddings
        });
    }
    Ok(declared)
}

/// The per-request context the server enforces: the flag, capped by the
/// kernels' limit and by the window the checkpoint declares (the engine
/// applies the same caps from the loaded model, so both sides agree).
fn effective_max_seq<M: LanguageModel>(requested: usize, declared: usize) -> usize {
    let max_seq = requested.min(M::KERNEL_CONTEXT);
    if declared > 0 { max_seq.min(declared) } else { max_seq }
}

/// Whether the checkpoint carries a vision tower lily can load: the
/// converter's `lily.vision` block in `config.json`, or a compatible
/// `qwen3vl_merger` `mmproj` GGUF for a `qwen4exp` GGUF checkpoint.
fn checkpoint_has_vision_tower(
    model_dir: &Path,
    mmproj: Option<&Path>,
) -> Result<bool> {
    if crate::qwen4exp::gguf::is_qwen_gguf(model_dir) {
        let g = crate::gguf::Gguf::open(model_dir)?;
        let hidden = g
            .u64(&format!("{}.embedding_length", crate::qwen4exp::gguf::ARCH))?
            as usize;
        return Ok(
            crate::qwen4exp::gguf::resolve_mmproj(model_dir, hidden, mmproj)?.is_some()
        );
    }
    let config = read_config(model_dir)?;
    Ok(config.get("lily").and_then(|l| l.get("vision")).is_some_and(Value::is_object))
}

/// What the HTTP threads may accept as image content, decided before the
/// engine loads from the same facts the engine's load applies: the flag and
/// the checkpoint. A request with an image is refused with the reason
/// otherwise, and never reaches the engine.
fn image_policy(model_dir: &Path, options: &ServeOptions) -> Result<ImagePolicy> {
    ensure!(
        options.image_min_pixels > 0
            && options.image_min_pixels <= options.image_max_pixels,
        "--image-min-pixels ({}) must be positive and at most --image-max-pixels ({})",
        options.image_min_pixels,
        options.image_max_pixels
    );
    let limits = ImageLimits {
        max_pixels: options.image_max_pixels,
        min_pixels: options.image_min_pixels,
        ..ImageLimits::default()
    };
    if options.vision == VisionMode::Off {
        ensure!(
            options.mmproj.is_none(),
            "--mmproj cannot be combined with --vision off"
        );
    }

    if crate::gguf::is_gguf(model_dir) {
        let g = crate::gguf::Gguf::open(model_dir)?;
        if g.architecture().ok() == Some(crate::gemma4::config::ARCH) {
            let hidden = g
                .u64(&format!("{}.embedding_length", crate::gemma4::config::ARCH))?
                as usize;
            if options.vision == VisionMode::Off {
                return Ok(ImagePolicy {
                    limits,
                    available: Err(
                        "the vision tower is not loaded (--vision off)".to_owned()
                    ),
                    audio_available: Err(
                        "multimodal towers are not loaded (--vision off)".to_owned(),
                    ),
                    mode: api::MediaMode::Gemma4 { vision: None, audio: None },
                    memo: Default::default(),
                });
            }
            let mmproj_path = match options.mmproj.as_ref() {
                Some(p) => Some(p.clone()),
                None => crate::embeddinggemma2::mmproj::find_mmproj_beside(
                    model_dir, hidden,
                )?,
            };
            if let Some(p) = mmproj_path {
                let mg = crate::gguf::Gguf::open(&p)
                    .with_context(|| format!("opening mmproj {}", p.display()))?;
                let mm_cfg = crate::embeddinggemma2::mmproj::MmProjConfig::from_gguf(
                    &mg, hidden,
                )?;
                mm_cfg.validate_gguf(&mg)?;
                let available = if mm_cfg.vision.is_some() {
                    Ok(())
                } else {
                    Err("loaded mmproj carries no vision encoder".to_owned())
                };
                let audio_available = if mm_cfg.audio.is_some() {
                    Ok(())
                } else {
                    Err("loaded mmproj carries no audio encoder".to_owned())
                };
                return Ok(ImagePolicy {
                    limits,
                    available,
                    audio_available,
                    mode: api::MediaMode::Gemma4 {
                        vision: mm_cfg.vision.map(Box::new),
                        audio: mm_cfg.audio.map(Box::new),
                    },
                    memo: Default::default(),
                });
            }
            return Ok(ImagePolicy {
                limits,
                available: Err(
                    "no companion mmproj GGUF found; images are not supported"
                        .to_owned(),
                ),
                audio_available: Err(
                    "no companion mmproj GGUF found; audio is not supported".to_owned(),
                ),
                mode: api::MediaMode::Gemma4 { vision: None, audio: None },
                memo: Default::default(),
            });
        }
        if g.architecture().ok() == Some(crate::glimmer::ARCH) {
            let hidden =
                g.u64(&format!("{}.embedding_length", crate::glimmer::ARCH))? as usize;
            let no_audio =
                Err("this checkpoint carries no audio tower; audio is not supported"
                    .to_owned());
            if options.vision == VisionMode::Off {
                return Ok(ImagePolicy {
                    limits,
                    available: Err(
                        "the vision tower is not loaded (--vision off)".to_owned()
                    ),
                    audio_available: no_audio,
                    mode: api::MediaMode::Glimmer { vision: None },
                    memo: Default::default(),
                });
            }
            let mmproj_path = match options.mmproj.as_ref() {
                Some(p) => Some(p.clone()),
                None => crate::glimmer::vision::find_mmproj_beside(model_dir, hidden)?,
            };
            if let Some(p) = mmproj_path {
                let mg = crate::gguf::Gguf::open(&p)
                    .with_context(|| format!("opening mmproj {}", p.display()))?;
                let vcfg = crate::glimmer::vision::GlimmerVisionConfig::from_gguf(
                    &mg, hidden,
                )?;
                vcfg.validate_gguf(&mg)?;
                return Ok(ImagePolicy {
                    limits,
                    available: Ok(()),
                    audio_available: no_audio,
                    mode: api::MediaMode::Glimmer { vision: Some(Box::new(vcfg)) },
                    memo: Default::default(),
                });
            }
            return Ok(ImagePolicy {
                limits,
                available: Err(
                    "no companion mmproj GGUF found; images are not supported"
                        .to_owned(),
                ),
                audio_available: no_audio,
                mode: api::MediaMode::Glimmer { vision: None },
                memo: Default::default(),
            });
        }
    }

    let available = if options.vision == VisionMode::Off {
        Err("the vision tower is not loaded (--vision off)".to_owned())
    } else if !checkpoint_has_vision_tower(model_dir, options.mmproj.as_deref())? {
        Err("this checkpoint carries no vision tower; images are not supported"
            .to_owned())
    } else {
        Ok(())
    };
    Ok(ImagePolicy {
        limits,
        available,
        audio_available: Err(
            "this checkpoint carries no audio tower; audio is not supported".to_owned(),
        ),
        mode: api::MediaMode::Qwen4,
        memo: Default::default(),
    })
}

/// Sampling defaults: `generation_config.json` over OpenAI's defaults, then
/// the command-line overrides, validated.
pub fn sampling_defaults(
    model_dir: &Path,
    overrides: &SamplingOverrides,
) -> Result<SamplingParams> {
    let params = sampling_unvalidated(model_dir, overrides)?;
    params.validate()?;
    Ok(params)
}

/// [`sampling_defaults`] as read, without the validation.
fn sampling_unvalidated(
    model_dir: &Path,
    overrides: &SamplingOverrides,
) -> Result<SamplingParams> {
    let mut params = SamplingParams {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: if crate::mistral5::candidate(model_dir) { 0.005 } else { 0.0 },
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        repetition_penalty: 1.0,
        seed: 0,
    };
    #[cfg(target_os = "linux")]
    if crate::gguf::is_gguf(model_dir) {
        let g = crate::gguf::Gguf::open(model_dir)?;
        if g.architecture()? == crate::glimmer::ARCH {
            params.temperature = g.f32("general.sampling.temp")?;
            params.top_p = g.f32("general.sampling.top_p")?;
            params.top_k = usize::try_from(g.u64("general.sampling.top_k")?)?;
        }
    }
    let path = model_dir.join("generation_config.json");
    if let Ok(bytes) = std::fs::read(&path) {
        let cfg: Value =
            serde_json::from_slice(&bytes).context("parsing generation_config.json")?;
        let f = |key: &str| cfg.get(key).and_then(Value::as_f64).map(|v| v as f32);
        if cfg.get("do_sample").and_then(Value::as_bool) == Some(false) {
            params.temperature = 0.0;
        }
        if let Some(t) = f("temperature") {
            params.temperature = t;
        }
        if let Some(p) = f("top_p") {
            params.top_p = p;
        }
        if let Some(k) = cfg.get("top_k").and_then(Value::as_u64) {
            params.top_k = k as usize;
        }
        if let Some(m) = f("min_p") {
            params.min_p = m;
        }
        if let Some(r) = f("repetition_penalty") {
            params.repetition_penalty = r;
        }
        if let Some(p) = f("presence_penalty") {
            params.presence_penalty = p;
        }
    }
    if let Some(v) = overrides.temperature {
        params.temperature = v;
    }
    if let Some(v) = overrides.top_k {
        params.top_k = v;
    }
    if let Some(v) = overrides.top_p {
        params.top_p = v;
    }
    if let Some(v) = overrides.min_p {
        params.min_p = v;
    }
    if let Some(v) = overrides.presence_penalty {
        params.presence_penalty = v;
    }
    if let Some(v) = overrides.frequency_penalty {
        params.frequency_penalty = v;
    }
    if let Some(v) = overrides.repetition_penalty {
        params.repetition_penalty = v;
    }
    Ok(params)
}

/// The dashboard's defaults for the settings whose default is not a flag's
/// text: the K/V format and the batch size the server falls back to, and the
/// checkpoint's sampling defaults (`generation_config.json` over OpenAI's,
/// as read: a value the validation refuses is the defaults' problem, not
/// the settings view's). It never fails the start: a checkpoint whose
/// sampling defaults cannot be read is logged and leaves them out.
fn computed_defaults(
    model_dir: &Path,
) -> Vec<(&'static str, dashboard::contract::SettingValue)> {
    use dashboard::contract::SettingValue;
    // The shortest text of an f32 read back as f64: 0.6, not 0.60000002.
    let number = |v: f32| {
        v.to_string()
            .parse()
            .map_or(SettingValue::Number(f64::from(v)), SettingValue::Number)
    };
    let mut computed = vec![
        ("kv_cache", SettingValue::Text(KvFormat::default().name().to_owned())),
        ("max_batch", SettingValue::Int(DEFAULT_MAX_BATCH as u64)),
    ];
    match sampling_unvalidated(model_dir, &SamplingOverrides::default()) {
        Ok(p) => computed.extend([
            ("temperature", number(p.temperature)),
            ("top_k", SettingValue::Int(p.top_k as u64)),
            ("top_p", number(p.top_p)),
            ("min_p", number(p.min_p)),
            ("presence_penalty", number(p.presence_penalty)),
            ("frequency_penalty", number(p.frequency_penalty)),
            ("repetition_penalty", number(p.repetition_penalty)),
        ]),
        Err(error) => eprintln!(
            "dashboard: the settings view shows no checkpoint sampling defaults: {error:#}"
        ),
    }
    computed
}

/// Serves the checkpoint at `model_dir` with the engine its `model_type` names.
pub fn run(model_dir: &Path, options: ServeOptions) -> Result<()> {
    // One lily per machine, taken before the port is bound so a second
    // server is refused with the holder's pid rather than "address in use",
    // and held for the process's life: the idle unload and the reloads keep
    // it (`crate::instance`).
    crate::instance::acquire()?;
    let model_type = checkpoint_model_type(model_dir)?;
    let embedding = EmbeddingBackend::identify(&model_type);
    if embedding == Some(EmbeddingBackend::Mistral) {
        return crate::mistral_embed::serve::run(model_dir, options);
    }
    // Before any other thread exists, so they all inherit the mask and the
    // stop signals only ever reach the thread that waits for them.
    let signals = signal::Signals::block()?;
    if embedding == Some(EmbeddingBackend::Gemma2) {
        return run_embeddings(model_dir, options, signals);
    }
    crate::dispatch_generation_model!(
        model_type.as_str(),
        |M| run_with::<M>(model_dir, options, signals),
        |other| anyhow::bail!("unsupported model_type {other:?}"),
    )
}

enum EmbedCmd {
    Job(EmbedJob),
    Wake,
}

type EmbedError = (u16, &'static str, String);
type EmbedResult = std::result::Result<Vec<Vec<f32>>, EmbedError>;

/// In-flight host memory cap across all queued and running decoded embedding
/// media requests (~1 GiB, matching the single-request media token ceiling).
const MAX_INFLIGHT_MEDIA_BYTES: usize = 1 << 30;

/// Byte cap on decoded embedding media held between `prepare_embedding` and the
/// engine finishing the batch. Keeps host memory bounded while letting CPU
/// decode(N+1) overlap with GPU(N) and concurrent media requests batch cleanly.
struct DecodedMediaBudget {
    used: Mutex<usize>,
    freed: Condvar,
    limit: usize,
}

struct MediaMemHeld {
    budget: Arc<DecodedMediaBudget>,
    bytes: usize,
}

impl DecodedMediaBudget {
    fn new(limit: usize) -> Self {
        Self { used: Mutex::new(0), freed: Condvar::new(), limit }
    }

    fn acquire(
        self: &Arc<Self>,
        bytes: usize,
        shutdown: &Shutdown,
    ) -> Option<MediaMemHeld> {
        if bytes == 0 {
            return Some(MediaMemHeld { budget: Arc::clone(self), bytes: 0 });
        }
        let mut used = self.used.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if shutdown.requested() {
                return None;
            }
            if *used == 0 || used.saturating_add(bytes) <= self.limit {
                *used += bytes;
                return Some(MediaMemHeld { budget: Arc::clone(self), bytes });
            }
            let (guard, _) = self
                .freed
                .wait_timeout(used, Duration::from_millis(50))
                .unwrap_or_else(|p| p.into_inner());
            used = guard;
        }
    }

    fn wake(&self) {
        self.freed.notify_all();
    }
}

impl Drop for MediaMemHeld {
    fn drop(&mut self) {
        if self.bytes == 0 {
            return;
        }
        let mut used = self.budget.used.lock().unwrap_or_else(|p| p.into_inner());
        *used = used.saturating_sub(self.bytes);
        self.budget.freed.notify_all();
    }
}

struct EmbedJob {
    prepared: api::PreparedEmbedding,
    reply: Sender<EmbedResult>,
    _media_mem: Option<MediaMemHeld>,
}

struct EmbedFront {
    tokenizer: crate::embeddinggemma2::tokenizer::EmbeddingTokenizer,
    cfg: crate::embeddinggemma2::config::Config,
    mm: api::EmbeddingMmPolicy,
    modalities: Vec<&'static str>,
    jobs: SyncSender<EmbedCmd>,
    queue: Arc<EngineQueue>,
    lifecycle: Arc<Lifecycle>,
    shutdown: Arc<Shutdown>,
    model_id: &'static str,
    loopback_listener: bool,
    api_key: Option<ApiKey>,
    max_body: usize,
    bodies: BodyBudget,
    /// Serializes active CPU media decoding (which fans out across rayon and may
    /// spawn ffmpeg), released immediately after `prepare_embedding` so CPU
    /// decode(N+1) overlaps with GPU(N) while `decoded_media` bounds total
    /// queued + active host memory.
    media: Mutex<()>,
    decoded_media: Arc<DecodedMediaBudget>,
    /// The longest sequence the loaded model takes; the engine lowers it
    /// before it is ready.
    max_seq: Arc<AtomicUsize>,
}

fn refuse_embed_queued(
    rx: &Receiver<EmbedCmd>,
    pending: Option<EmbedJob>,
    queue: &EngineQueue,
    status: u16,
    message: &'static str,
) {
    if let Some(job) = pending {
        let _ = job.reply.send(Err((status, "server_error", message.to_owned())));
    }
    while let Ok(cmd) = rx.try_recv() {
        if let EmbedCmd::Job(job) = cmd {
            queue.left();
            let _ = job.reply.send(Err((status, "server_error", message.to_owned())));
        }
    }
}

fn run_embeddings(
    model_path: &Path,
    options: ServeOptions,
    signals: signal::Signals,
) -> Result<()> {
    let address = options
        .bind
        .to_socket_addrs()
        .with_context(|| format!("resolving bind address {}", options.bind))?
        .next()
        .with_context(|| {
            format!("bind address {} resolved to nothing", options.bind)
        })?;
    check_bind_auth(address, options.api_key.as_ref().map(ApiKey::as_str))?;

    let gguf = crate::gguf::Gguf::open(model_path)?;
    let mut cfg = crate::embeddinggemma2::config::Config::from_gguf(&gguf)?;
    crate::embeddinggemma2::schema::validate_gguf(&cfg, &gguf)?;
    let tokenizer =
        crate::embeddinggemma2::tokenizer::EmbeddingTokenizer::from_gguf(&gguf, &cfg)?;
    drop(gguf);

    ensure!(
        options.image_min_pixels > 0
            && options.image_min_pixels <= options.image_max_pixels,
        "--image-min-pixels ({}) must be positive and at most --image-max-pixels ({})",
        options.image_min_pixels,
        options.image_max_pixels
    );
    let mmproj_path = if let Some(p) = options.mmproj.as_ref() {
        ensure!(
            options.vision != VisionMode::Off,
            "--mmproj cannot be combined with --vision off"
        );
        Some(p.clone())
    } else if options.vision != VisionMode::Off {
        crate::embeddinggemma2::mmproj::find_mmproj_beside(model_path, cfg.hidden)?
    } else {
        None
    };
    let (mm_policy, modalities) = if let Some(ref p) = mmproj_path {
        let g = crate::gguf::Gguf::open(p)
            .with_context(|| format!("opening mmproj {}", p.display()))?;
        let mm_cfg =
            crate::embeddinggemma2::mmproj::MmProjConfig::from_gguf(&g, cfg.hidden)?;
        mm_cfg.validate_gguf(&g)?;
        let mut mods = vec!["text"];
        let vision = match mm_cfg.vision {
            Some(v) => {
                mods.push("image");
                Ok(v)
            }
            None => Err("loaded mmproj carries no vision encoder".to_owned()),
        };
        let audio = match mm_cfg.audio {
            Some(a) => {
                mods.push("audio");
                Ok(a)
            }
            None => Err("loaded mmproj carries no audio encoder".to_owned()),
        };
        if vision.is_ok() {
            mods.push("video");
        }
        let policy = api::EmbeddingMmPolicy {
            vision,
            audio,
            image_limits: ImageLimits {
                max_pixels: options.image_max_pixels,
                min_pixels: options.image_min_pixels,
                ..ImageLimits::default()
            },
            default_image_max_soft_tokens:
                crate::embeddinggemma2::media::DEFAULT_IMAGE_MAX_SOFT_TOKENS,
            default_video: crate::embeddinggemma2::media::VideoOptions::default(),
            max_soft_tokens: Arc::new(AtomicUsize::new(
                crate::embeddinggemma2::media::MAX_SOFT_TOKENS,
            )),
        };
        (policy, mods)
    } else {
        let why = if options.vision == VisionMode::Off {
            "multimodal projector disabled (--vision off)"
        } else {
            "no mmproj GGUF found beside the model (pass --mmproj <PATH>)"
        };
        (api::EmbeddingMmPolicy::text_only(why), vec!["text"])
    };

    let listener = TcpListener::bind(address)
        .with_context(|| format!("binding http://{}", options.bind))?;
    let queue = Arc::new(EngineQueue::new(options.queue));
    let lifecycle = Arc::new(Lifecycle::new(State::Loading));
    let shutdown = Arc::new(Shutdown::default());

    // shortcut: scratch grows by about 150 KB per token and the checkpoint
    // declares 262144, so the server stops at 32768 (about 5 GB); raise it
    // once the scratch is planned against the machine's memory.
    cfg.context_length = cfg.context_length.min(options.max_seq).min(32_768);
    ensure!(cfg.context_length > 1, "max_seq must be at least 2");

    let max_seq = Arc::new(AtomicUsize::new(cfg.context_length));
    let (jobs, engine_thread) = {
        let max_seq = max_seq.clone();
        let max_soft_tokens = mm_policy.max_soft_tokens.clone();
        let model_path = model_path.to_path_buf();
        let mmproj_engine = mmproj_path.clone();
        let cfg_engine = cfg.clone();
        let queue = queue.clone();
        let lifecycle = lifecycle.clone();
        let shutdown = shutdown.clone();
        embedding::worker(
            // Keep HTTP admission and the worker inbox at the same capacity.
            queue.capacity(),
            move |job_rx: mpsc::Receiver<EmbedCmd>| {
                let ctx = match if std::env::var_os("LILY_KERNEL_PROFILE").is_some() {
                    MetalContext::new_with_profile(true)
                } else {
                    MetalContext::new()
                } {
                    Ok(ctx) => ctx,
                    Err(error) => {
                        eprintln!(
                            "embedding engine failed to initialize GPU: {error:#}"
                        );
                        lifecycle.set(State::Stopping);
                        refuse_embed_queued(
                            &job_rx,
                            None,
                            &queue,
                            500,
                            "GPU initialization failed",
                        );
                        std::process::exit(crate::instance::exit_status(&error).into());
                    }
                };
                let model =
                    match crate::embeddinggemma2::model::EmbeddingGemma2Model::load_with_mmproj(
                        &ctx,
                        &model_path,
                        mmproj_engine.as_deref(),
                    ) {
                        Ok(m) => m,
                        Err(error) => {
                            eprintln!("embedding engine failed to start: {error:#}");
                            lifecycle.set(State::Stopping);
                            refuse_embed_queued(
                                &job_rx,
                                None,
                                &queue,
                                500,
                                "the model failed to load",
                            );
                            std::process::exit(
                                crate::instance::exit_status(&error).into(),
                            );
                        }
                    };
                let mut sc =
                    match crate::embeddinggemma2::multimodal::MultimodalScratch::new(
                        &ctx,
                        &cfg_engine,
                        model.mmproj.as_ref(),
                        crate::embeddinggemma2::model::MAX_PACK_TOKENS,
                        64,
                    ) {
                        Ok(s) => s,
                        Err(error) => {
                            eprintln!("embedding scratch allocation failed: {error:#}");
                            lifecycle.set(State::Stopping);
                            refuse_embed_queued(
                                &job_rx,
                                None,
                                &queue,
                                500,
                                "the model failed to load",
                            );
                            std::process::exit(1);
                        }
                    };
                if let Err(error) = model.embed_token_batches(
                    &ctx,
                    &mut sc.text,
                    &[&[cfg_engine.bos, cfg_engine.eos]],
                    None,
                    false,
                ) {
                    eprintln!("embedding warm-up failed: {error:#}");
                    lifecycle.set(State::Stopping);
                    refuse_embed_queued(
                        &job_rx,
                        None,
                        &queue,
                        500,
                        "the model failed warm-up",
                    );
                    std::process::exit(1);
                }
                let _ = crate::metal::profile::take();
                max_seq.fetch_min(model.cfg.context_length, Ordering::AcqRel);
                if !ctx.matrix_units() {
                    max_soft_tokens.fetch_min(
                        crate::embeddinggemma2::vision::MAX_SOFT_TOKENS_WITHOUT_MATRIX_UNITS,
                        Ordering::AcqRel,
                    );
                }
                lifecycle.set(State::Ready);
                if let Some(ref p) = mmproj_engine {
                    eprintln!(
                        "ready: serving embeddinggemma-2 (mmproj {}) on http://{address}",
                        p.display()
                    );
                } else {
                    eprintln!("ready: serving embeddinggemma-2 on http://{address}");
                }

                let mut pending_next: Option<EmbedJob> = None;
                while !shutdown.requested() {
                    let first = if let Some(job) = pending_next.take() {
                        job
                    } else {
                        match job_rx.recv() {
                            Ok(EmbedCmd::Wake) => continue,
                            Ok(EmbedCmd::Job(job)) => {
                                queue.left();
                                job
                            }
                            Err(_) => break,
                        }
                    };
                    if shutdown.requested() {
                        let _ = first.reply.send(Err((
                            503,
                            "server_error",
                            "the server is shutting down".to_owned(),
                        )));
                        break;
                    }

                    let is_mm = matches!(
                        first.prepared.kind,
                        api::PreparedEmbeddingKind::Multimodal(_)
                    );
                    let mut batch_jobs = vec![first];
                    let mut batch_tokens = batch_jobs[0].prepared.prompt_tokens;
                    while let Ok(cmd) = job_rx.try_recv() {
                        match cmd {
                            EmbedCmd::Wake => {}
                            EmbedCmd::Job(next) => {
                                queue.left();
                                let next_mm = matches!(
                                    next.prepared.kind,
                                    api::PreparedEmbeddingKind::Multimodal(_)
                                );
                                if next_mm == is_mm
                                    && batch_tokens + next.prepared.prompt_tokens
                                        <= crate::embeddinggemma2::model::MAX_PACK_TOKENS
                                {
                                    batch_tokens += next.prepared.prompt_tokens;
                                    batch_jobs.push(next);
                                } else {
                                    pending_next = Some(next);
                                    break;
                                }
                            }
                        }
                    }

                    let (result, job_meta): (Result<Vec<Vec<f32>>>, Vec<_>) = if !is_mm
                    {
                        let total_seqs: usize =
                            batch_jobs.iter().map(|j| j.prepared.len()).sum();
                        let mut seq_refs = Vec::with_capacity(total_seqs);
                        for job in &batch_jobs {
                            if let api::PreparedEmbeddingKind::Tokens(ref seqs) =
                                job.prepared.kind
                            {
                                for seq in seqs {
                                    seq_refs.push(seq.as_slice());
                                }
                            }
                        }
                        let res = model.embed_token_batches(
                            &ctx,
                            &mut sc.text,
                            &seq_refs,
                            None,
                            false,
                        );
                        drop(seq_refs);
                        let meta = batch_jobs
                            .into_iter()
                            .map(|j| {
                                (
                                    j.prepared.len(),
                                    j.prepared.dimensions,
                                    j.prepared.normalize,
                                    j.reply,
                                )
                            })
                            .collect();
                        (res, meta)
                    } else {
                        let total_seqs: usize =
                            batch_jobs.iter().map(|j| j.prepared.len()).sum();
                        let mut mm_inputs = Vec::with_capacity(total_seqs);
                        let mut meta = Vec::with_capacity(batch_jobs.len());
                        let mut media_guards = Vec::with_capacity(batch_jobs.len());
                        for job in batch_jobs {
                            let count = job.prepared.len();
                            let dim = job.prepared.dimensions;
                            let norm = job.prepared.normalize;
                            if let api::PreparedEmbeddingKind::Multimodal(inputs) =
                                job.prepared.kind
                            {
                                mm_inputs.extend(inputs);
                            }
                            meta.push((count, dim, norm, job.reply));
                            if let Some(guard) = job._media_mem {
                                media_guards.push(guard);
                            }
                        }
                        let res = model
                            .embed_multimodal(&ctx, &mut sc, &mm_inputs, None, false)
                            .map(|(vecs, _)| vecs);
                        drop(mm_inputs);
                        drop(media_guards);
                        (res, meta)
                    };
                    let profiles = crate::metal::profile::take();
                    if !profiles.is_empty() {
                        print_kernel_profile(&profiles);
                    }
                    // A long input's scratch is not kept for the next request.
                    let pack = crate::embeddinggemma2::model::MAX_PACK_TOKENS;
                    if sc.text.max_tokens > pack {
                        match model.new_scratch(&ctx, pack, 64) {
                            Ok(fresh) => sc.text = fresh,
                            Err(error) => {
                                eprintln!("embedding scratch not shrunk: {error:#}")
                            }
                        }
                    }
                    match result {
                        Ok(raw_vecs) => {
                            let mut offset = 0usize;
                            for (count, dim_opt, normalize, reply) in job_meta {
                                let dim = dim_opt.unwrap_or(cfg_engine.embd_out);
                                let mut out_vecs = Vec::with_capacity(count);
                                for raw in &raw_vecs[offset..offset + count] {
                                    let mut v = raw[..dim].to_vec();
                                    if normalize {
                                        let norm = v
                                            .iter()
                                            .map(|&x| x * x)
                                            .sum::<f32>()
                                            .sqrt()
                                            .max(1e-12);
                                        let inv = 1.0 / norm;
                                        for x in &mut v {
                                            *x *= inv;
                                        }
                                    }
                                    out_vecs.push(v);
                                }
                                offset += count;
                                let _ = reply.send(Ok(out_vecs));
                            }
                        }
                        Err(error) => {
                            let msg = format!("{error:#}");
                            for (_, _, _, reply) in job_meta {
                                let _ =
                                    reply.send(Err((500, "server_error", msg.clone())));
                            }
                            // A faulted device fails every later job, so the
                            // server ends rather than reporting itself ready.
                            if let Some(fault) = ctx.fault() {
                                eprintln!(
                                    "GPU fault: {fault}; exiting so the server can be restarted"
                                );
                                crate::embeddinggemma2::media::remove_temp_media();
                                std::process::exit(1);
                            }
                        }
                    }
                }
                lifecycle.set(State::Stopping);
                refuse_embed_queued(
                    &job_rx,
                    pending_next,
                    &queue,
                    503,
                    "the server is shutting down",
                );
            },
        )?
    };

    let decoded_media = Arc::new(DecodedMediaBudget::new(MAX_INFLIGHT_MEDIA_BYTES));
    {
        let shutdown = shutdown.clone();
        let lifecycle = lifecycle.clone();
        let jobs = jobs.clone();
        let decoded_media = decoded_media.clone();
        signals.spawn_handler(move |signal| {
            if shutdown.requested() {
                eprintln!("second {signal}: exiting now");
                crate::embeddinggemma2::media::remove_temp_media();
                std::process::exit(130);
            }
            eprintln!("{signal}: stopping embedding server");
            shutdown.requested.store(true, Ordering::Release);
            lifecycle.set(State::Stopping);
            decoded_media.wake();
            let _ = jobs.try_send(EmbedCmd::Wake);
            let _ = TcpStream::connect_timeout(
                &loopback_of(address),
                Duration::from_secs(1),
            );
        })?;
    }
    eprintln!("listening on http://{address} (loading embeddinggemma-2)");

    let mut busy_log = RefusalLog::default();
    let max_body = if mmproj_path.is_some() { 128 << 20 } else { BODY_BYTES_TEXT };
    let front = Arc::new(EmbedFront {
        tokenizer,
        cfg,
        mm: mm_policy,
        modalities,
        jobs,
        queue,
        lifecycle,
        shutdown: shutdown.clone(),
        model_id: "embeddinggemma-2",
        loopback_listener: address.ip().to_canonical().is_loopback(),
        api_key: options.api_key.clone(),
        max_body,
        bodies: BodyBudget::new(max_body.saturating_mul(BODIES_IN_FLIGHT)),
        media: Mutex::new(()),
        decoded_media,
        max_seq: max_seq.clone(),
    });
    let connections = embedding::listen(
        listener,
        options.queue,
        front,
        || shutdown.requested(),
        |stream| busy(stream, &mut busy_log),
        handle_embed,
    );
    let _ = engine_thread.join();
    let deadline = Instant::now() + SHUTDOWN_DRAIN;
    while connections.load(Ordering::Acquire) > 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    // A decode that outlasted the drain would leave its client's bytes behind.
    crate::embeddinggemma2::media::remove_temp_media();
    eprintln!("stopped");
    Ok(())
}

/// Prepares the request and has the engine embed it. `front.media` is held only
/// while decoding (`prepare_embedding`) and reserving space in `decoded_media`,
/// then dropped before queueing and `rx.recv()` so CPU decode(N+1) overlaps
/// with GPU(N) and concurrent media requests can batch cleanly.
fn answer_embedding(
    front: &EmbedFront,
    request: &mut http::Request,
    held: BodyHeld<'_>,
) -> std::result::Result<Value, EmbedError> {
    let refused = |status, kind, why: &str| (status, kind, why.to_owned());
    let parsed = serde_json::from_slice::<api::EmbeddingRequest>(&request.body)
        .context("parsing the embedding request")
        .and_then(|r| {
            let _media = r.may_decode_media().then(|| {
                front.media.lock().unwrap_or_else(|poison| poison.into_inner())
            });
            // A request that waited through a shutdown decodes nothing.
            ensure!(!front.shutdown.requested(), "the server is shutting down");
            let mut cfg = front.cfg.clone();
            cfg.context_length = front.max_seq.load(Ordering::Acquire);
            let prepared =
                api::prepare_embedding(r, &front.tokenizer, &cfg, &front.mm)?;
            let media_bytes = prepared.decoded_media_bytes();
            let media_mem = if media_bytes > 0 {
                Some(
                    front
                        .decoded_media
                        .acquire(media_bytes, &front.shutdown)
                        .context("the server is shutting down")?,
                )
            } else {
                None
            };
            Ok((prepared, media_mem))
        });
    release_body(request, held);
    if front.shutdown.requested() {
        return Err(refused(503, "server_error", "the server is shutting down"));
    }
    let (prepared, media_mem) =
        parsed.map_err(|error| (400, "invalid_request_error", format!("{error:#}")))?;
    let format = prepared.format;
    let prompt_tokens = prepared.prompt_tokens;
    let full =
        || refused(503, "server_error", "the request queue is full; retry later");
    let stopped = || refused(500, "server_error", "engine stopped");
    let (tx, rx) = mpsc::channel();
    if !front.queue.admit() {
        return Err(full());
    }
    if let Err(error) = front.jobs.try_send(EmbedCmd::Job(EmbedJob {
        prepared,
        reply: tx,
        _media_mem: media_mem,
    })) {
        front.queue.left();
        return Err(match error {
            TrySendError::Full(_) => full(),
            TrySendError::Disconnected(_) => stopped(),
        });
    }
    let vectors = rx.recv().map_err(|_| stopped())??;
    Ok(api::embedding_response(front.model_id, vectors, format, prompt_tokens))
}

fn handle_embed(front: &EmbedFront, stream: TcpStream) {
    let (mut request, body) = match http::read_head_within(
        &stream,
        front.max_body,
        http::Deadlines::default(),
    ) {
        Ok(head) => head,
        Err(error) => {
            refuse_unread(
                stream,
                "request",
                unread_status(&error),
                "invalid_request_error",
                format!("{error:#}"),
            );
            return;
        }
    };
    let (path, _) = request.path.split_once('?').unwrap_or((&request.path, ""));
    let path = path.to_owned();
    let what = format!("{} {path}", request.method);
    let state = if front.shutdown.requested() {
        State::Stopping
    } else {
        front.lifecycle.get()
    };

    if is_api_route(&path) {
        let local = stream.local_addr().ok();
        let gate = ApiGate {
            loopback_listener: front.loopback_listener,
            local,
            port: local.map_or(0, |a| a.port()),
            api_key: front.api_key.as_ref().map(ApiKey::as_str),
            peer: stream.peer_addr().ok(),
        };
        if let Err((status, why)) = api_guard(&request, &path, &gate) {
            refuse_unread(stream, &what, status, "invalid_request_error", why);
            return;
        }
    }

    match (request.method.as_str(), path.as_str()) {
        ("GET", "/health") => {
            let (code, status) = state.health();
            send_json(
                stream,
                code,
                &json!({
                    "status": status,
                    "state": state.as_str(),
                    "model": front.model_id,
                    "modalities": front.modalities,
                }),
            );
        }
        ("GET", "/v1/models") => send_json(
            stream,
            200,
            &json!({
                "object": "list",
                "data": [{"id": front.model_id, "object": "model", "created": 0, "owned_by": "lily"}]
            }),
        ),
        ("POST", "/v1/embeddings") => {
            match state {
                State::Stopping => {
                    refuse_unread(
                        stream,
                        &what,
                        503,
                        "server_error",
                        "the server is shutting down",
                    );
                    return;
                }
                State::Loading => {
                    refuse_unread(
                        stream,
                        &what,
                        503,
                        "server_error",
                        "model is still loading",
                    );
                    return;
                }
                State::Ready | State::Idle | State::Reloading | State::Recovering => {}
            }
            if front.queue.full() {
                refuse_unread(
                    stream,
                    &what,
                    503,
                    "server_error",
                    "the request queue is full; retry later",
                );
                return;
            }
            let held = match read_body(&front.bodies, &mut request, body) {
                Ok(held) => held,
                Err((status, kind, why)) => {
                    refuse_unread(stream, &what, status, kind, why);
                    return;
                }
            };
            match answer_embedding(front, &mut request, held) {
                Ok(response) => send_json(stream, 200, &response),
                Err((status, kind, why)) => {
                    refuse(stream, &what, status, kind, why);
                }
            }
        }
        ("POST", "/v1/chat/completions" | "/v1/completions") => refuse_unread(
            stream,
            &what,
            400,
            "invalid_request_error",
            "this embedding model supports /v1/embeddings only",
        ),
        (
            _,
            "/health"
            | "/v1/models"
            | "/v1/timings"
            | "/v1/embeddings"
            | "/v1/chat/completions"
            | "/v1/completions",
        ) => {
            refuse_unread(
                stream,
                &what,
                405,
                "invalid_request_error",
                "method not allowed",
            );
        }
        _ => refuse_unread(stream, &what, 404, "invalid_request_error", "not found"),
    }
}

/// The handles the HTTP threads and the engine thread share.
#[derive(Clone)]
struct Shared {
    generator: Arc<Generator>,
    shutdown: Arc<Shutdown>,
    /// Where each finished request's numbers go for `GET /v1/timings`.
    timings: Arc<TimingsLog>,
    queue: Arc<EngineQueue>,
    /// See [`Engine::thinking_tokens`].
    thinking_tokens: Option<Arc<ThinkingTokens>>,
    /// See [`Engine::board`].
    board: Arc<dashboard::Board>,
    /// The settings that change without a restart.
    settings: Arc<runtime::RuntimeSettings>,
}

/// Everything the HTTP thread needs without the engine.
struct Front {
    shared: Shared,
    /// What chat requests may carry as images.
    images: ImagePolicy,
    max_seq: usize,
    jobs: SyncSender<Cmd>,
    lifecycle: Arc<Lifecycle>,
    model_id: &'static str,
    /// The dashboard's routes, answered from what the engine publishes.
    dashboard: dashboard::Dashboard,
    /// The listener is bound to a loopback address ([`api_guard`]).
    loopback_listener: bool,
    /// `--api-key-file` or `--api-key` ([`api_guard`]).
    api_key: Option<ApiKey>,
    /// The largest request body ([`max_request_bytes`]).
    max_body: usize,
    /// Request bodies in memory across connections.
    bodies: BodyBudget,
}

/// Answers a connection past [`max_connections`] with 503 from the accept
/// loop, without reading its request: a short write timeout, so a client
/// that does not read cannot stall the loop. `log` keeps the log to a line
/// a second.
fn busy(stream: TcpStream, log: &mut RefusalLog) {
    stream.set_write_timeout(Some(Duration::from_millis(200))).ok();
    if let Some(unlogged) = log.due(Instant::now()) {
        let more = match unlogged {
            0 => String::new(),
            n => format!(" ({n} more since the last line)"),
        };
        eprintln!("rejected a connection with 503: too many open connections{more}");
    }
    send_error(stream, 503, "server_error", "too many open connections; retry later");
}

/// The engine thread's body: the first load, then requests until a stop is
/// requested, with the idle unload and reload in between. Exits the process
/// with status 1 when a load fails (75 when another instance refused it), so
/// a supervisor restarts it (with its backoff) instead of leaving a server up
/// that can never answer.
fn engine_loop<M: LanguageModel>(
    model_dir: &Path,
    options: &ServeOptions,
    shared: Shared,
    rx: Receiver<Cmd>,
    lifecycle: &Lifecycle,
    address: SocketAddr,
) {
    let Shared { shutdown, queue, settings, .. } = &shared;
    // Exits with `code` after logging `what` and refusing the queued
    // requests with `status`/`client_message`.
    let exit_failed = |what: String,
                       status: u16,
                       client_message: &str,
                       rx: &Receiver<Cmd>,
                       code: u8|
     -> ! {
        eprintln!("{what}");
        lifecycle.set(State::Stopping);
        let refused = refuse_queued(rx, queue, status, client_message);
        if refused > 0 {
            eprintln!("exiting: refused {refused} queued requests with {status}");
        }
        std::process::exit(code.into())
    };
    // A load that another instance refused exits 75 like a refused start
    // (`crate::instance`); every other failure 1.
    let fatal = |what: &str, error: anyhow::Error, rx: &Receiver<Cmd>| -> ! {
        let code = crate::instance::exit_status(&error);
        exit_failed(
            format!("{what}: {error:#}"),
            500,
            "the model failed to load",
            rx,
            code,
        )
    };
    let mut engine = match Engine::<M>::load(model_dir, options, &shared, 1) {
        Ok(engine) => Some(engine),
        Err(error) => fatal("engine failed to start", error, &rx),
    };
    let mut next_id = 1;
    let mut recoveries = RecoveryBudget::new(MAX_RECOVERIES, RECOVERY_WINDOW);
    let mut inject_fault_at = options.inject_metal_fault;
    let mut served = 0u64;
    lifecycle.set(State::Ready);
    eprintln!(
        "ready: serving {} on http://{address}{}",
        model_id::<M>(),
        match (settings.idle_unload_secs(), settings.provisional()) {
            (0, "") => String::new(),
            (0, provisional) => format!(" (no idle unload{provisional})"),
            (secs, provisional) => {
                format!(" (unloading after {} idle{provisional})", describe_secs(secs))
            }
        }
    );
    let mut idle = IdleTimer::shared(settings.idle_unload_handle(), Instant::now());
    let mut keep_alive = KeepAlive::new(KEEP_ALIVE_INTERVAL, Instant::now());
    while !shutdown.requested() {
        // An unloaded engine has nothing to time out; wait for a request.
        // A loaded one wakes for the idle unload or the end of the pin's hold.
        // A write ahead in flight is polled for, so its entry is indexed and
        // the next one started while the engine is still idle. While the
        // pin is held, the wait also keeps the GPU's residency warm.
        let now = Instant::now();
        let cmd = match engine.as_ref() {
            None => recv_keeping_warm(&rx, None, &mut keep_alive, |_| None, || Ok(())),
            Some(loaded) => {
                let writing = loaded.sessions.writing().then_some(WRITE_AHEAD_POLL);
                let deadline = earliest_deadline(
                    now,
                    [idle.remaining(now), loaded.pin.hold_remaining(now), writing],
                );
                recv_keeping_warm(
                    &rx,
                    deadline,
                    &mut keep_alive,
                    |now| loaded.pin.keep_warm_remaining(now),
                    || loaded.ctx.wake(),
                )
            }
        };
        match cmd {
            Ok(Cmd::Job(job)) => {
                queue.left();
                if shutdown.requested() {
                    job.reject(503, "the server is shutting down");
                    break;
                }
                if engine.is_none() {
                    lifecycle.set(State::Reloading);
                    // A load is work: the sampler's busy cadence starts now.
                    shared.board.working();
                    let started = Instant::now();
                    match Engine::<M>::load(model_dir, options, &shared, next_id) {
                        Ok(loaded) => {
                            eprintln!(
                                "reloaded {} in {:.1}s for a waiting request",
                                model_id::<M>(),
                                started.elapsed().as_secs_f64()
                            );
                            engine = Some(loaded);
                            lifecycle.set(State::Ready);
                        }
                        Err(error) => {
                            job.reject(500, "the model failed to reload");
                            fatal("engine failed to reload", error, &rx);
                        }
                    }
                }
                served += 1;
                if inject_fault_at.take_if(|at| *at == served).is_some() {
                    eprintln!(
                        "debug: injecting a Metal fault on request {served} (--debug-inject-metal-fault)"
                    );
                    engine.as_ref().expect("engine loaded").inject_fault();
                }
                let loaded = engine.as_mut().expect("engine loaded");
                // Batching off: one request at a time, exactly as before.
                // On: this job and every job that arrives while anything is
                // active, sharing GPU passes or taking turns (`batch`).
                let fault = if loaded.schedule.max_active > 1 {
                    loaded.serve_batched(*job, &rx, queue)
                } else {
                    loaded.serve(*job)
                };
                idle.touch(Instant::now());
                keep_alive.touch(Instant::now());
                if fault.is_none() {
                    engine.as_mut().expect("engine loaded").write_ahead();
                }
                if let Some(fault) = fault {
                    let faulted = engine.take().expect("engine loaded");
                    lifecycle.set(State::Recovering);
                    shared.board.working();
                    let window = describe_secs(RECOVERY_WINDOW.as_secs());
                    let Some(attempt) = recoveries.record(Instant::now()) else {
                        exit_failed(
                            format!(
                                "GPU fault: {fault}; fault {} within {window} exceeds the {MAX_RECOVERIES} automatic \
                                 recoveries, exiting for the supervisor to restart the process",
                                recoveries.faults_in_window()
                            ),
                            503,
                            "the server is restarting after repeated GPU faults",
                            &rx,
                            1,
                        );
                    };
                    eprintln!(
                        "GPU fault: {fault}; dropping the engine and loading it again \
                         (recovery {attempt} of {MAX_RECOVERIES} within {window})"
                    );
                    next_id = faulted.unload("GPU fault");
                    let started = Instant::now();
                    match Engine::<M>::load(model_dir, options, &shared, next_id) {
                        Ok(loaded) => {
                            eprintln!(
                                "recovered: reloaded {} in {:.1}s after the GPU fault; resident sessions were \
                                 dropped, clients re-prefill (disk tier entries still apply)",
                                model_id::<M>(),
                                started.elapsed().as_secs_f64()
                            );
                            engine = Some(loaded);
                            lifecycle.set(State::Ready);
                            idle.touch(Instant::now());
                            keep_alive.touch(Instant::now());
                        }
                        Err(error) => fatal(
                            "engine failed to reload after a GPU fault",
                            error,
                            &rx,
                        ),
                    }
                }
            }
            Ok(Cmd::Wake) => {}
            // The loop computes the deadline again from the new values.
            Ok(Cmd::Settings) => queue.settings_taken(),
            Ok(Cmd::Arrival) => {
                queue.arrival_taken();
                if let Some(loaded) = engine.as_ref() {
                    match loaded.ctx.wake() {
                        Ok(()) => keep_alive.touch(Instant::now()),
                        // A faulted queue; the request that follows reports it.
                        Err(error) => {
                            eprintln!("GPU wake at request arrival failed: {error:#}")
                        }
                    }
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                if let Some(loaded) = engine.as_mut() {
                    loaded.pin.release_if_held_out(Instant::now());
                    loaded.write_ahead();
                }
                if let Some(loaded) = engine.take_if(|_| idle.expired(Instant::now())) {
                    next_id = loaded.unload(&format!(
                        "idle for {}",
                        describe_secs(idle.timeout_secs())
                    ));
                    lifecycle.set(State::Idle);
                }
            }
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
    lifecycle.set(State::Stopping);
    let refused = refuse_queued(&rx, queue, 503, "the server is shutting down");
    if refused > 0 {
        eprintln!("stopping: refused {refused} queued requests");
    }
    if let Some(loaded) = engine {
        loaded.unload("stopping");
    }
}

/// Has the engine compute its wait's deadline again ([`Cmd::Settings`]),
/// unless a nudge is already in the channel. Never blocks.
fn nudge_engine(queue: &EngineQueue, jobs: &SyncSender<Cmd>) {
    if queue.claim_settings() && jobs.try_send(Cmd::Settings).is_err() {
        queue.settings_taken();
    }
}

/// Answers every job still in the channel with `status` and skips the
/// control messages between them; returns how many were refused.
fn refuse_queued(
    rx: &Receiver<Cmd>,
    queue: &EngineQueue,
    status: u16,
    message: &str,
) -> usize {
    let mut refused = 0usize;
    while let Ok(cmd) = rx.try_recv() {
        match cmd {
            Cmd::Job(job) => {
                queue.left();
                job.reject(status, message);
                refused += 1;
            }
            Cmd::Arrival => queue.arrival_taken(),
            Cmd::Settings => queue.settings_taken(),
            Cmd::Wake => {}
        }
    }
    refused
}

fn describe_secs(secs: u64) -> String {
    match secs {
        s if s % 3600 == 0 => format!("{}h", s / 3600),
        s if s % 60 == 0 => format!("{}m", s / 60),
        s => format!("{s}s"),
    }
}

/// The address a client on this machine reaches the listener at (a bind to
/// the unspecified address is reachable on loopback).
fn loopback_of(address: SocketAddr) -> SocketAddr {
    let ip = match address.ip() {
        IpAddr::V4(ip) if ip.is_unspecified() => IpAddr::V4(Ipv4Addr::LOCALHOST),
        IpAddr::V6(ip) if ip.is_unspecified() => IpAddr::V6(Ipv6Addr::LOCALHOST),
        ip => ip,
    };
    SocketAddr::new(ip, address.port())
}

/// The thinking controls' token sequences for `texts`, or `None` when the
/// vocabulary has no `</think>`. `<tool_call>` and `</tool_call>` are used
/// when it has them (a tool call that ends thinking needs them).
fn thinking_tokens(
    tokenizer: &crate::tokenizer::Tokenizer,
    texts: &ThinkingTexts,
) -> Result<Option<ThinkingTokens>> {
    let Some(think_end) = tokenizer.token_id("</think>") else {
        return Ok(None);
    };
    let (tool_call, tool_call_end) =
        match (tokenizer.token_id("<tool_call>"), tokenizer.token_id("</tool_call>")) {
            (Some(a), Some(b)) => (Some(a), Some(b)),
            _ => (None, None),
        };
    ThinkingTokens::new(
        think_end,
        tool_call,
        tool_call_end,
        texts,
        |text| tokenizer.encode(text),
        |id| tokenizer.is_added(id),
    )
    .map(Some)
    .context("the thinking controls' texts")
}

/// Whether chat prompts open a reasoning block by default. Without the
/// thinking controls (the vocabulary lacks `</think>`) no budget can end the
/// block, so a request bounded by `max_tokens` can spend all of it there and
/// return empty `content`. The default is then off, unless `--thinking` was
/// given; a request's `enable_thinking` or `reasoning_effort` still turns it
/// on.
fn default_thinking(flag: bool, given: bool, controls: bool) -> bool {
    flag && (controls || given)
}

/// Applies the checkpoint-dependent `--thinking` default to the dashboard's
/// settings listing. `dashboard::settings::build` takes clap's default
/// (`true`) ahead of computed defaults, so when the vocabulary lacks
/// `</think>` (`controls == false`) this updates the `thinking` row's default
/// to `false` and its effective value too unless `--thinking` was given on the
/// command line.
fn apply_thinking_default(
    listing: &mut [dashboard::contract::Setting],
    controls: bool,
) {
    if controls {
        return;
    }
    if let Some(setting) = listing.iter_mut().find(|s| s.name == "thinking") {
        setting.default = Some(dashboard::contract::SettingValue::Bool(false));
        if setting.flag_value.is_none() {
            setting.value = Some(dashboard::contract::SettingValue::Bool(false));
        }
    }
}

/// The startup line's account of the thinking controls' defaults.
fn describe_thinking_defaults(
    d: &api::ThinkingDefaults,
    tokens: Option<&ThinkingTokens>,
) -> String {
    let Some(tokens) = tokens else {
        return "unavailable (the vocabulary lacks </think>), so chat thinking is off \
                unless --thinking or the request turns it on"
            .to_owned();
    };
    let b = d.budgets;
    let budget = if b == api::ThinkingBudgets::default() {
        "no default budget".to_owned()
    } else {
        let at = |v: Option<usize>| v.map_or("none".to_owned(), |v| v.to_string());
        format!(
            "default budget low {} medium {} xhigh {}{}, grace {}{}",
            at(b.low),
            at(b.medium),
            at(b.xhigh),
            if d.tool_turn_factor == 1.0 {
                String::new()
            } else {
                format!(" (x{} after a tool result)", d.tool_turn_factor)
            },
            d.grace,
            if d.nudges { ", nudges on" } else { "" },
        )
    };
    format!(
        "{budget}; a tool call ends thinking: {}; per request: thinking_budget, thinking_nudges, tool_call_ends_thinking",
        if !tokens.tool_calls() {
            "unavailable (no <tool_call> tag in the vocabulary)"
        } else if d.tool_call_ends_thinking {
            "on"
        } else {
            "off"
        }
    )
}

/// The most shutdown waits for the recorder to write and checkpoint.
const RECORDER_FINISH: Duration = Duration::from_secs(2);

/// The id this process serves: the checkpoint's ([`LanguageModel::served_id`]),
/// set once by [`run_with`] before anything reports it.
static SERVED_ID: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();

/// The served model's id ([`SERVED_ID`]; the type's own before it is set).
fn model_id<M: LanguageModel>() -> &'static str {
    SERVED_ID.get().copied().unwrap_or(M::MODEL_ID)
}

fn run_with<M: LanguageModel + 'static>(
    model_dir: &Path,
    options: ServeOptions,
    signals: signal::Signals,
) -> Result<()> {
    let _ = SERVED_ID.set(M::served_id(model_dir));
    ensure!(
        (1..=CHECKPOINTS_PER_SESSION).contains(&options.checkpoints_per_session),
        "--checkpoints-per-session {}: 1 to {CHECKPOINTS_PER_SESSION}",
        options.checkpoints_per_session
    );
    let address = options
        .bind
        .to_socket_addrs()
        .with_context(|| format!("resolving bind address {}", options.bind))?
        .next()
        .with_context(|| {
            format!("bind address {} resolved to nothing", options.bind)
        })?;
    check_bind_auth(address, options.api_key.as_ref().map(ApiKey::as_str))?;
    let mut generator = Generator::from_model_dir(model_dir)?;
    generator.add_stop_tokens(&checkpoint_eos_ids(model_dir)?);
    let generator = Arc::new(generator);
    // The limits the runtime settings hold the same values to.
    options.thinking_controls.validate()?;
    // A bad texts file fails the start; a vocabulary without the markers
    // only turns the controls off.
    let texts = match &options.thinking_texts {
        Some(path) => ThinkingTexts::from_file(path)?,
        None => ThinkingTexts::default(),
    };
    let thinking_tokens = thinking_tokens(generator.tokenizer(), &texts)?.map(Arc::new);
    // These templates select reasoning effort in the prompt and frame
    // their own reasoning messages without Qwen's injected controls.
    let native_effort = match generator.tokenizer().tool_grammar() {
        tools::ToolGrammar::Mistral5 => {
            Some("Mistral model settings (low, high or max)")
        }
        tools::ToolGrammar::Glimmer => {
            Some("Glimmer reasoning strength (low, medium, high or xhigh)")
        }
        _ => None,
    };
    let has_reasoning = thinking_tokens.is_some() || native_effort.is_some();
    let thinking_given =
        options.flags.iter().any(|f| f.name == "thinking" && f.given.is_some());
    let defaults = Defaults {
        sampling: sampling_defaults(model_dir, &options.sampling)?,
        thinking: default_thinking(options.thinking, thinking_given, has_reasoning),
        reasoning_effort: options.reasoning_effort.clone(),
        thinking_controls: options.thinking_controls,
    };
    // The settings view's listing and the runtime settings from the same
    // command line; the database's overrides come over them once the
    // recorder opened it.
    let mut listing =
        dashboard::settings::build(&options.flags, &computed_defaults(model_dir));
    apply_thinking_default(&mut listing, has_reasoning);
    let settings = Arc::new(runtime::RuntimeSettings::new(
        runtime::Snapshot {
            defaults: defaults.clone(),
            idle_unload_secs: options.idle_unload_secs,
            pin_hold_secs: options.pin_hold_secs,
            disk_cache_ttl_secs: options.disk_cache_ttl_secs,
            durable_min_tokens: options.durable_min_tokens,
        },
        &listing,
    ));
    eprintln!(
        "thinking controls: {}",
        if let Some(levels) = native_effort {
            format!("{levels}, no budget injection")
        } else {
            describe_thinking_defaults(
                &options.thinking_controls,
                thinking_tokens.as_deref(),
            )
        }
    );
    eprintln!(
        "defaults: temperature {} top_k {} top_p {} min_p {} repetition_penalty {} presence {} frequency {}; thinking {}{}",
        defaults.sampling.temperature,
        defaults.sampling.top_k,
        defaults.sampling.top_p,
        defaults.sampling.min_p,
        defaults.sampling.repetition_penalty,
        defaults.sampling.presence_penalty,
        defaults.sampling.frequency_penalty,
        if defaults.thinking { "on" } else { "off" },
        defaults
            .reasoning_effort
            .as_deref()
            .map(|e| format!(" (effort {e})"))
            .unwrap_or_default(),
    );
    // Decided here, before any thread exists, so a bad flag fails the start
    // instead of a server that is already loading.
    let images = image_policy(model_dir, &options)?;
    eprintln!(
        "images: {}",
        match &images.available {
            Ok(()) => format!(
                "PNG and JPEG data URIs, {} to {} pixels after resizing",
                images.limits.min_pixels, images.limits.max_pixels
            ),
            Err(why) => format!("refused ({why})"),
        }
    );
    let max_seq = effective_max_seq::<M>(
        options.max_seq,
        checkpoint_max_position_embeddings(model_dir)?,
    );
    if max_seq < options.max_seq {
        eprintln!(
            "context: --max-seq {} capped to {max_seq} (the checkpoint's window or the kernel limit)",
            options.max_seq
        );
    }

    let listener = TcpListener::bind(address)
        .with_context(|| format!("binding http://{}", options.bind))?;
    let queue = Arc::new(EngineQueue::new(options.queue));
    let (jobs, job_rx) = mpsc::sync_channel::<Cmd>(queue.capacity());
    let lifecycle = Arc::new(Lifecycle::new(State::Loading));
    let shutdown = Arc::new(Shutdown::default());
    let board = Arc::new(dashboard::Board::default());
    // Returns at once: the recorder's thread opens the database.
    // A change of the idle unload or the pin hold has the engine compute its
    // wait again.
    {
        let (queue, jobs) = (queue.clone(), jobs.clone());
        settings.on_timers_changed(move || nudge_engine(&queue, &jobs));
    }
    // Before the recorder, which takes the sampler's readings from the board.
    // Returns at once: the sampler's thread creates the sampler.
    let machine = match options.machine_stats {
        machine::MachineStats::On => {
            let (board, lifecycle) = (Arc::downgrade(&board), lifecycle.clone());
            machine::Machine::start(move || {
                // A load is work too, with no request counted yet.
                !matches!(lifecycle.get(), State::Ready | State::Idle | State::Stopping)
                    || board.upgrade().is_some_and(|board| board.busy())
            })
        }
        machine::MachineStats::Off => {
            eprintln!(
                "machine: off (--machine-stats off); the dashboard shows no power, GPU or temperatures"
            );
            machine::Machine::off()
        }
    };
    board.attach_machine(machine.clone());
    let recorder = recorder::Recorder::start(
        options.stats_db.as_deref(),
        &board,
        Some(settings.clone()),
    );
    let recorder_stop = recorder.clone();
    let dashboard = dashboard::Dashboard::new(
        board.clone(),
        dashboard::Config {
            model: model_id::<M>(),
            runtime: settings.clone(),
            max_batch: options.max_batch.unwrap_or(DEFAULT_MAX_BATCH),
            queue: options.queue,
            max_sessions: options.max_sessions,
            cache_bytes: options.cache_bytes.map(|b| b as u64),
            settings: listing,
        },
    )
    .with_recorder(recorder);
    let shared = Shared {
        generator,
        shutdown: shutdown.clone(),
        timings: Arc::new(TimingsLog::new(TIMINGS_LOG_CAPACITY)),
        queue,
        thinking_tokens,
        board,
        settings,
    };
    let engine_thread = {
        let model_dir = model_dir.to_path_buf();
        let options = options.clone();
        let lifecycle = lifecycle.clone();
        let shared = shared.clone();
        std::thread::Builder::new()
            .name("lily-engine".into())
            .spawn(move || {
                engine_loop::<M>(
                    &model_dir, &options, shared, job_rx, &lifecycle, address,
                )
            })
            .context("spawning the engine thread")?
    };
    {
        // SIGTERM or SIGINT: close the door, give the
        // running request its grace, then cancel it. The engine thread and
        // the listener notice the flag; a loopback connection wakes the
        // listener out of `accept`.
        let shutdown = shutdown.clone();
        let lifecycle = lifecycle.clone();
        let jobs = jobs.clone();
        signals.spawn_handler(move |signal| {
            if shutdown.requested() {
                eprintln!("second {signal}: exiting now");
                std::process::exit(130);
            }
            eprintln!("{signal}: stopping (no new requests; a running request has {}s to finish)", SHUTDOWN_GRACE.as_secs());
            shutdown.requested.store(true, Ordering::Release);
            lifecycle.set(State::Stopping);
            let _ = jobs.try_send(Cmd::Wake);
            let _ = TcpStream::connect_timeout(&loopback_of(address), Duration::from_secs(1));
            std::thread::sleep(SHUTDOWN_GRACE);
            shutdown.cancel.store(true, Ordering::Relaxed);
        })?;
    }
    eprintln!("listening on http://{address} (loading model)");

    // Connection threads still running (the listener waits for them a
    // little at shutdown so responses in flight get written).
    let connections = Arc::new(AtomicUsize::new(0));
    let connection_limit = max_connections(options.queue);
    let mut busy_log = RefusalLog::default();
    let max_body = max_request_bytes(max_seq, &images);
    let front = Arc::new(Front {
        max_body,
        bodies: BodyBudget::new(max_body.saturating_mul(BODIES_IN_FLIGHT)),
        shared,
        images,
        max_seq,
        jobs,
        lifecycle,
        model_id: model_id::<M>(),
        dashboard,
        loopback_listener: address.ip().to_canonical().is_loopback(),
        api_key: options.api_key.clone(),
    });
    for stream in listener.incoming() {
        if shutdown.requested() {
            break;
        }
        let stream = match stream {
            Ok(stream) => stream,
            Err(error) => {
                eprintln!("accept error: {error}");
                continue;
            }
        };
        let Some(slot) = take_connection_slot(&connections, connection_limit) else {
            busy(stream, &mut busy_log);
            continue;
        };
        let front = front.clone();
        // The slot goes back when the thread ends, however it ends (and
        // with the closure when the spawn fails).
        if let Err(error) =
            std::thread::Builder::new().name("lily-http".into()).spawn(move || {
                let _slot = slot;
                handle(&front, stream);
            })
        {
            eprintln!("failed to spawn connection thread: {error}");
        }
    }
    drop(listener);
    eprintln!("stopping: listener closed, waiting for the engine");
    let _ = engine_thread.join();
    // The engine's last rows are in the channel: written, then the WAL
    // checkpointed, within a bounded wait.
    machine.finish(Duration::from_secs(1));
    recorder_stop.finish(RECORDER_FINISH);
    let deadline = Instant::now() + SHUTDOWN_DRAIN;
    while connections.load(Ordering::Acquire) > 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    eprintln!("stopped");
    Ok(())
}

fn handle(front: &Front, stream: TcpStream) {
    let (mut request, body) = match http::read_head_within(
        &stream,
        front.max_body,
        http::Deadlines::default(),
    ) {
        Ok(head) => head,
        Err(error) => {
            refuse_unread(
                stream,
                "request",
                unread_status(&error),
                "invalid_request_error",
                format!("{error:#}"),
            );
            return;
        }
    };
    let (path, query) = request.path.split_once('?').unwrap_or((&request.path, ""));
    let (path, query) = (path.to_owned(), query.to_owned());
    let what = format!("{} {path}", request.method);
    let state = if front.shared.shutdown.requested() {
        State::Stopping
    } else {
        front.lifecycle.get()
    };
    // Before anything that could reach the engine: the dashboard's routes
    // only read what it published.
    if let Some(route) =
        dashboard::route(&request.method, &path, request.header("Accept"))
    {
        let connection = dashboard::Connection {
            peer: stream.peer_addr().ok(),
            port: stream.local_addr().map_or(0, |a| a.port()),
        };
        // What the head alone decides comes before the body is read.
        if let Err(response) =
            front.dashboard.head_guard(route, &request, &path, connection, body.len())
        {
            send_dashboard(stream, &request.method, &response, true);
            return;
        }
        let _held = match read_body(&front.bodies, &mut request, body) {
            Ok(held) => held,
            Err((status, kind, why)) => {
                refuse_unread(stream, &what, status, kind, why);
                return;
            }
        };
        let engine = dashboard::EngineNow {
            state,
            waiting: front.shared.queue.waiting.load(Ordering::Acquire),
        };
        let response = front.dashboard.respond(
            route,
            &request,
            (&path, &query),
            connection,
            engine,
        );
        send_dashboard(stream, &request.method, &response, false);
        return;
    }
    if is_api_route(&path) {
        let local = stream.local_addr().ok();
        let gate = ApiGate {
            loopback_listener: front.loopback_listener,
            local,
            port: local.map_or(0, |a| a.port()),
            api_key: front.api_key.as_ref().map(ApiKey::as_str),
            peer: stream.peer_addr().ok(),
        };
        if let Err((status, why)) = api_guard(&request, &path, &gate) {
            refuse_unread(stream, &what, status, "invalid_request_error", why);
            return;
        }
    }
    match (request.method.as_str(), path.as_str()) {
        ("GET", "/health") => {
            let (code, status) = state.health();
            send_json(
                stream,
                code,
                &json!({
                    "status": status,
                    "state": state.as_str(),
                    "model": front.model_id,
                    "idle_unload_secs": front.shared.settings.idle_unload_secs(),
                }),
            );
        }
        // Lily's own extension: the `timings` object of the most recent
        // completed requests, newest first, for clients whose SDK drops
        // unknown response fields.
        ("GET", "/v1/timings") => {
            send_json(
                stream,
                200,
                &json!({"object": "list", "data": front.shared.timings.recent()}),
            );
        }
        ("GET", "/v1/models") => send_json(
            stream,
            200,
            &json!({
                "object": "list",
                "data": [{"id": front.model_id, "object": "model", "created": 0, "owned_by": "lily"}]
            }),
        ),
        ("POST", "/v1/chat/completions" | "/v1/completions") => {
            // What can refuse the request without its body comes before the
            // body is read, parsed, rendered and tokenized.
            match state {
                State::Stopping => {
                    refuse_unread(
                        stream,
                        &what,
                        503,
                        "server_error",
                        "the server is shutting down",
                    );
                    return;
                }
                State::Loading => {
                    refuse_unread(
                        stream,
                        &what,
                        503,
                        "server_error",
                        "model is still loading",
                    );
                    return;
                }
                State::Ready | State::Idle | State::Reloading | State::Recovering => {}
            }
            let queue = &front.shared.queue;
            if queue.full() {
                refuse_unread(
                    stream,
                    &what,
                    503,
                    "server_error",
                    "the request queue is full; retry later",
                );
                return;
            }
            let held = match read_body(&front.bodies, &mut request, body) {
                Ok(held) => held,
                Err((status, kind, why)) => {
                    refuse_unread(stream, &what, status, kind, why);
                    return;
                }
            };
            // Before parsing and tokenizing, so the GPU's return from idle
            // runs meanwhile. Only a loaded engine has a GPU to wake; a busy
            // one takes the message after its request, a no-op then.
            if state == State::Ready
                && queue.claim_arrival()
                && front.jobs.try_send(Cmd::Arrival).is_err()
            {
                queue.arrival_taken();
            }
            let prepare_started = Instant::now();
            // One look at the runtime settings for the whole request: a
            // change made while it runs never reaches it.
            let snapshot = front.shared.settings.snapshot();
            let prepared = if path == "/v1/chat/completions" {
                serde_json::from_slice::<api::ChatRequest>(&request.body)
                    .context("parsing the chat request")
                    .and_then(|r| {
                        api::prepare_chat(
                            r,
                            front.shared.generator.tokenizer(),
                            &snapshot.defaults,
                            front.max_seq,
                            &front.images,
                        )
                    })
            } else {
                serde_json::from_slice::<api::CompletionRequest>(&request.body)
                    .context("parsing the completion request")
                    .and_then(|r| {
                        api::prepare_completion(
                            r,
                            front.shared.generator.tokenizer(),
                            &snapshot.defaults,
                            front.max_seq,
                        )
                    })
            };
            release_body(&mut request, held);
            let mut prepared = match prepared {
                Ok(p) => p,
                Err(error) => {
                    refuse(
                        stream,
                        &what,
                        400,
                        "invalid_request_error",
                        format!("{error:#}"),
                    );
                    return;
                }
            };
            prepared.prepare_secs = prepare_started.elapsed().as_secs_f64();
            if let Some(asked) = prepared.clamped_from {
                eprintln!(
                    "warning: {what}: max_tokens {asked} clamped to {} (the prompt has {} tokens, the server context \
                     is {}); the response ends with finish_reason \"length\" if it uses them all",
                    prepared.max_tokens,
                    prepared.prompt.len(),
                    front.max_seq
                );
            }
            let (tx, rx) = mpsc::channel();
            let cancelled = Arc::new(AtomicBool::new(false));
            let job = Job {
                prepared,
                sink: Sink {
                    tx,
                    cancelled: cancelled.clone(),
                    started: false,
                    lineage: None,
                },
                queued_at: Instant::now(),
            };
            if !queue.admit() {
                refuse(
                    stream,
                    &what,
                    503,
                    "server_error",
                    "the request queue is full; retry later",
                );
                return;
            }
            match front.jobs.try_send(Cmd::Job(Box::new(job))) {
                Ok(()) => relay(stream, request.http11, rx, cancelled),
                Err(TrySendError::Full(_)) => {
                    queue.left();
                    refuse(
                        stream,
                        &what,
                        503,
                        "server_error",
                        "the request queue is full; retry later",
                    );
                }
                Err(TrySendError::Disconnected(_)) => {
                    queue.left();
                    refuse(stream, &what, 500, "server_error", "engine stopped");
                }
            }
        }
        ("POST", "/v1/embeddings") => {
            refuse_unread(
                stream,
                &what,
                400,
                "invalid_request_error",
                "this model does not support /v1/embeddings; load an embedding checkpoint",
            );
        }
        (
            _,
            "/health"
            | "/v1/models"
            | "/v1/timings"
            | "/v1/chat/completions"
            | "/v1/completions"
            | "/v1/embeddings",
        ) => {
            // The body such a request may carry was not read.
            refuse_unread(
                stream,
                &what,
                405,
                "invalid_request_error",
                "method not allowed",
            );
        }
        _ => refuse_unread(stream, &what, 404, "invalid_request_error", "not found"),
    }
}

/// The status for a request that could not be read: 408 past its deadline
/// ([`http::timed_out`]), 413 for a body longer than the limit, 400 for
/// anything malformed.
fn unread_status(error: &anyhow::Error) -> u16 {
    if http::timed_out(error) {
        408
    } else if error.is::<http::BodyTooLarge>() {
        413
    } else {
        400
    }
}

/// Writes a dashboard `response` to a `method` request; `unread` when the
/// request's body was not read ([`http::respond_unread`]).
fn send_dashboard(
    stream: TcpStream,
    method: &str,
    response: &dashboard::Response,
    unread: bool,
) {
    // A HEAD gets its GET's head, the body's length included.
    let body: &[u8] = if method == "HEAD" { &[] } else { &response.body };
    let length = response.body.len().to_string();
    let mut headers = response.headers();
    headers.push(("Content-Length", &length));
    let (status, content_type) = (response.status, response.content_type);
    let written = if unread {
        http::respond_unread(stream, status, content_type, &headers, body)
    } else {
        http::respond_raw(stream, status, content_type, &headers, body)
    };
    if let Err(error) = written {
        eprintln!("response error: {error:#}");
    }
}

// --- request limits ----------------------------------------------------------

/// The largest request body: [`BODY_BYTES_TEXT`] plus, when images are
/// accepted, [`BODY_BYTES_PER_IMAGE`] for every image of the largest size
/// (`max_pixels`) the context of `max_seq` tokens holds, at most
/// [`BODY_BYTES_CEILING`]. The default 131 072-token context with the
/// default 2 048-token image cap takes 288 MiB.
fn max_request_bytes(max_seq: usize, images: &ImagePolicy) -> usize {
    use crate::qwen4exp::image::FACTOR;
    if images.available.is_err() && images.audio_available.is_err() {
        return BODY_BYTES_TEXT;
    }
    let tokens_per_image = (images.limits.max_pixels / (FACTOR * FACTOR)).max(1);
    let images_in_context = max_seq.div_ceil(tokens_per_image);
    images_in_context
        .saturating_mul(BODY_BYTES_PER_IMAGE)
        .saturating_add(BODY_BYTES_TEXT)
        .min(BODY_BYTES_CEILING)
}

/// The most connections served at once for a `--queue` of `queue`.
fn max_connections(queue: usize) -> usize {
    queue.saturating_mul(2).saturating_add(EXTRA_CONNECTIONS)
}

/// One of the connection slots counted in its counter, given back on drop:
/// when the connection's thread ends, a panic included.
struct ConnectionSlot(Arc<AtomicUsize>);

impl Drop for ConnectionSlot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Takes one of `limit` connection slots counted in `open`; `None` when all
/// are taken (the caller answers 503).
fn take_connection_slot(
    open: &Arc<AtomicUsize>,
    limit: usize,
) -> Option<ConnectionSlot> {
    open.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
        (n < limit).then_some(n + 1)
    })
    .ok()
    .map(|_| ConnectionSlot(open.clone()))
}

/// Keeps a refusal that can repeat with every connection to one log line a
/// second.
#[derive(Debug, Default)]
struct RefusalLog {
    last: Option<Instant>,
    unlogged: usize,
}

impl RefusalLog {
    /// Counts a refusal at `now`. `Some` when a line is due, with the
    /// refusals that went unlogged since the last one.
    fn due(&mut self, now: Instant) -> Option<usize> {
        if self
            .last
            .is_some_and(|last| now.duration_since(last) < Duration::from_secs(1))
        {
            self.unlogged += 1;
            return None;
        }
        self.last = Some(now);
        Some(std::mem::take(&mut self.unlogged))
    }
}

/// Request bodies in memory across connections: the bytes that have
/// arrived, counted as they arrive ([`read_body`]) and held until the
/// request is parsed and tokenized ([`release_body`]) or refused. A length
/// that is only declared takes nothing.
struct BodyBudget {
    used: AtomicUsize,
    limit: usize,
}

/// One request's bytes in a [`BodyBudget`], given back on drop.
struct BodyHeld<'a> {
    budget: &'a BodyBudget,
    bytes: usize,
}

impl BodyBudget {
    fn new(limit: usize) -> Self {
        Self { used: AtomicUsize::new(0), limit }
    }

    /// A request's hold on the budget, empty until it [`BodyHeld::grow`]s.
    fn hold(&self) -> BodyHeld<'_> {
        BodyHeld { budget: self, bytes: 0 }
    }
}

impl BodyHeld<'_> {
    /// Takes `bytes` more; false (and nothing taken) when that would take
    /// the budget past its limit.
    fn grow(&mut self, bytes: usize) -> bool {
        let limit = self.budget.limit;
        let fits = self
            .budget
            .used
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(bytes).filter(|&total| total <= limit)
            })
            .is_ok();
        if fits {
            self.bytes += bytes;
        }
        fits
    }
}

impl Drop for BodyHeld<'_> {
    fn drop(&mut self) {
        self.budget.used.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

/// Reads the body of `request`, taking its bytes from `budget` as they
/// arrive; the status and message to refuse it with otherwise (503 when the
/// budget has no room for the next bytes, 408 past the request's deadline).
fn read_body<'a>(
    budget: &'a BodyBudget,
    request: &mut http::Request,
    body: http::Body,
) -> Result<BodyHeld<'a>, (u16, &'static str, String)> {
    let mut held = budget.hold();
    let read = body.read_with(request, &mut |bytes| held.grow(bytes));
    match read {
        Ok(()) => Ok(held),
        Err(error) if error.is::<http::OverBudget>() => Err((
            503,
            "server_error",
            "the server holds too many request bodies; retry later".to_owned(),
        )),
        Err(error) => {
            Err((unread_status(&error), "invalid_request_error", format!("{error:#}")))
        }
    }
}

/// Frees the body of `request` and gives its bytes back to the budget: once
/// the request is parsed and tokenized nothing reads the body again, and
/// its wait in the queue and its generation must not count against the
/// bodies other requests may send.
fn release_body(request: &mut http::Request, held: BodyHeld<'_>) {
    request.body = Vec::new();
    drop(held);
}

// --- the OpenAI routes' guard -------------------------------------------------

/// The routes [`api_guard`] covers: everything [`handle`] answers itself.
fn is_api_route(path: &str) -> bool {
    matches!(
        path,
        "/health"
            | "/v1/models"
            | "/v1/timings"
            | "/v1/chat/completions"
            | "/v1/completions"
            | "/v1/embeddings"
    )
}

/// What [`api_guard`] judges a request by besides the request itself. Not
/// `Debug`: it holds the key.
#[derive(Clone, Copy)]
struct ApiGate<'a> {
    /// The listener is bound to a loopback address: clients reach it under
    /// lily's own address, so a `Host` that names anything else is not a
    /// request addressed to lily.
    loopback_listener: bool,
    /// The address the connection was accepted on (the listener's own;
    /// `None` when the socket could not say).
    local: Option<SocketAddr>,
    /// The port lily listens on (its own `Host` and `Origin` carry it).
    port: u16,
    /// `--api-key-file` or `--api-key`.
    api_key: Option<&'a str>,
    /// The remote address (`None` when the socket could not say).
    peer: Option<SocketAddr>,
}

/// Whether `host` (the `Host` header) names a loopback listener's own
/// address: what the dashboard takes ([`dashboard::host_allowed`]:
/// `127.0.0.1`, `localhost` and `[::1]` with the port) or the address the
/// listener is bound to (`--bind 127.0.0.2:8000`), under the dashboard's
/// rule for the port ([`dashboard::names_host`]).
fn api_host_allowed(host: Option<&str>, gate: &ApiGate<'_>) -> bool {
    if dashboard::host_allowed(host, gate.port) {
        return true;
    }
    let Some(host) = host.map(str::trim) else { return false };
    let bound = gate.local.map(|local| match local.ip().to_canonical() {
        IpAddr::V4(ip) => ip.to_string(),
        IpAddr::V6(ip) => format!("[{ip}]"),
    });
    bound.is_some_and(|bound| dashboard::names_host(host, &bound, gate.port))
}

/// The OpenAI routes' guard, the dashboard's checks
/// ([`dashboard::host_allowed`], [`dashboard::write_guard`],
/// [`dashboard::origin_allowed`]) plus the API key: on a loopback listener
/// the `Host` must be lily's own address ([`api_host_allowed`], 403) unless
/// the request carries the API key (the `Host` test is for clients without
/// a credential; one that holds the key may come through a forwarded port
/// or a proxy under another name), an `Origin` must be lily's own (403)
/// unless the request carries the API key (a browser attaches no bearer
/// token by itself, so a page that sends the key was given it), a POST must
/// be `Content-Type: application/json` (415; a browser sends that
/// to another origin only after a CORS preflight, which lily never
/// answers), and with an API key every route but `/health` needs
/// `Authorization: Bearer <key>` (401). `/v1/timings`, which lists the
/// recent requests of every client, answers loopback peers only, as the
/// dashboard does (403). Returns the status and why.
fn api_guard(
    request: &http::Request,
    path: &str,
    gate: &ApiGate<'_>,
) -> Result<(), (u16, &'static str)> {
    let keyed = gate
        .api_key
        .is_some_and(|key| bearer_matches(request.header("Authorization"), key));
    if gate.loopback_listener
        && !keyed
        && !api_host_allowed(request.header("Host"), gate)
    {
        return Err((403, "the API answers under its own loopback address only"));
    }
    if !keyed && !dashboard::origin_allowed(request.header("Origin"), gate.port) {
        return Err((403, "requests from other origins are refused"));
    }
    if request.method == "POST"
        && let Err(why) =
            dashboard::write_guard(request.header("Content-Type"), None, gate.port)
    {
        return Err((415, why));
    }
    if gate.api_key.is_some() && path != "/health" && !keyed {
        return Err((401, "missing or wrong API key (Authorization: Bearer <key>)"));
    }
    if path == "/v1/timings" && !dashboard::is_loopback(gate.peer) {
        return Err((403, "/v1/timings answers this machine only"));
    }
    Ok(())
}

/// Whether `authorization` is `Bearer <key>`, compared in time that does
/// not depend on where the two differ.
fn bearer_matches(authorization: Option<&str>, key: &str) -> bool {
    let Some(given) = authorization.and_then(|value| {
        let (scheme, token) = value.trim().split_once(' ')?;
        scheme.eq_ignore_ascii_case("bearer").then(|| token.trim())
    }) else {
        return false;
    };
    let (given, key) = (given.as_bytes(), key.as_bytes());
    given.len() == key.len()
        && given.iter().zip(key).fold(0u8, |acc, (a, b)| acc | (a ^ b)) == 0
}

/// Refuses to serve a bind that is not loopback without an API key: the
/// API would otherwise answer anyone who can reach the address.
fn check_bind_auth(address: SocketAddr, api_key: Option<&str>) -> Result<()> {
    if let Some(key) = api_key {
        ensure!(!key.trim().is_empty(), "the API key is empty");
        ensure!(
            key.bytes().all(|b| b.is_ascii_graphic()),
            "the API key may only hold printable ASCII without spaces"
        );
        return Ok(());
    }
    ensure!(
        address.ip().to_canonical().is_loopback(),
        "--bind {address} is not a loopback address: the API would answer anyone who can \
         reach it. Pass --api-key-file <path> (clients then send Authorization: Bearer \
         <key>) or bind 127.0.0.1"
    );
    Ok(())
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs()
}

/// Unix time in milliseconds, the dashboard's clock.
pub(crate) fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis() as u64
}

/// Stop signals, taken synchronously on one thread. SIGTERM and SIGINT are
/// blocked process-wide (every thread inherits the mask of the one that
/// spawned it, so this must happen before the first spawn) and a dedicated
/// thread `sigwait`s for them, which keeps the handler an ordinary function
/// instead of an async-signal context.
mod signal {
    use std::mem::MaybeUninit;

    use anyhow::{Result, ensure};

    pub struct Signals {
        set: libc::sigset_t,
    }

    impl Signals {
        pub fn block() -> Result<Self> {
            let mut set = MaybeUninit::<libc::sigset_t>::uninit();
            // SAFETY: plain libc calls on a set we own; `set` is initialised
            // by `sigemptyset` before anything reads it.
            let set = unsafe {
                // A non-interactive shell starts background jobs with SIGINT
                // ignored, and an ignored signal is discarded before
                // `sigwait` could take it: restore the default disposition
                // so the stop path works however the process was started.
                libc::signal(libc::SIGTERM, libc::SIG_DFL);
                libc::signal(libc::SIGINT, libc::SIG_DFL);
                libc::sigemptyset(set.as_mut_ptr());
                libc::sigaddset(set.as_mut_ptr(), libc::SIGTERM);
                libc::sigaddset(set.as_mut_ptr(), libc::SIGINT);
                let rc = libc::pthread_sigmask(
                    libc::SIG_BLOCK,
                    set.as_ptr(),
                    std::ptr::null_mut(),
                );
                ensure!(
                    rc == 0,
                    "blocking SIGTERM/SIGINT failed: {}",
                    std::io::Error::from_raw_os_error(rc)
                );
                set.assume_init()
            };
            Ok(Self { set })
        }

        /// Runs `on_signal` with the signal's name on a new thread each
        /// time one of the blocked signals arrives.
        pub fn spawn_handler(
            self,
            mut on_signal: impl FnMut(&'static str) + Send + 'static,
        ) -> Result<()> {
            std::thread::Builder::new()
                .name("lily-signals".into())
                .spawn(move || {
                    loop {
                        let mut signal = 0;
                        // SAFETY: `set` is a valid, initialised signal set
                        // and `signal` a valid out-pointer.
                        let rc = unsafe { libc::sigwait(&self.set, &mut signal) };
                        if rc != 0 {
                            eprintln!(
                                "sigwait failed: {}",
                                std::io::Error::from_raw_os_error(rc)
                            );
                            return;
                        }
                        on_signal(match signal {
                            libc::SIGTERM => "SIGTERM",
                            libc::SIGINT => "SIGINT",
                            _ => "signal",
                        });
                    }
                })
                .map(drop)
                .map_err(Into::into)
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/serve.rs"]
mod tests;

/// The per-kernel GPU profile of the passes recorded since the last call,
/// aggregated per pass label (decode, verify, draft, prefill): the twelve
/// largest kernels by ms per pass. `LILY_KERNEL_PROFILE=1`.
fn print_kernel_profile(passes: &[crate::metal::profile::PassProfile]) {
    let mut labels: Vec<&'static str> = Vec::new();
    for pass in passes {
        if !labels.contains(&pass.label) {
            labels.push(pass.label);
        }
    }
    for label in labels {
        let group: Vec<_> = passes.iter().filter(|p| p.label == label).collect();
        let n = group.len() as f64;
        let mut by_kernel: std::collections::HashMap<&'static str, (usize, f64)> =
            std::collections::HashMap::new();
        let (mut kernel_secs, mut span_secs) = (0.0f64, 0.0f64);
        for pass in &group {
            span_secs += pass.span_secs;
            for k in &pass.kernels {
                kernel_secs += k.gpu_secs;
                let e = by_kernel.entry(k.name).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += k.gpu_secs;
            }
        }
        let mut rows: Vec<_> = by_kernel.into_iter().collect();
        rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
        eprintln!(
            "kernel profile [{label}]: {} passes, kernel sum {:.2} ms/pass, span {:.2} ms/pass",
            group.len(),
            1e3 * kernel_secs / n,
            1e3 * span_secs / n
        );
        for (name, (calls, secs)) in rows.iter().take(12) {
            eprintln!(
                "  {:>9.3} ms  {:>7.1} calls  {name}",
                1e3 * secs / n,
                *calls as f64 / n
            );
        }
    }
}
