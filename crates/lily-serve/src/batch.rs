//! Continuous batching across sessions (`--max-batch` above 1).
//!
//! With batching on, `engine_loop` hands each job to
//! [`Engine::serve_batched`], which serves it and every job that arrives
//! while anything is active, and returns once the last of them has its
//! answer. Each active request is a [`Row`]. With GPU row batching a step
//! over all rows is one pass ([`lily::engine::Scheduling::decode_rows`]) that shares
//! the weights' reads. With `LILY_SESSION_RR=1` a model without that kernel
//! can instead opt into rotating bounded turns of the single-session loop,
//! including between prefill chunks. It never probes a shared GPU step.
//!
//! The scheduler, per iteration: when a row is free, admit the oldest
//! waiting job that fits the cache budget ([`Held`] says when a later one
//! may pass one that does not; its prefill is exclusive on the GPU, one
//! chunk at a time, with a few decode steps of the running rows between
//! chunks); with one row and no
//! job waiting, run that row in the production single-session loop
//! ([`Generator::resume`], speculation and parking included), stopped at its
//! next token when a job arrives; with two or more rows, take one turn or
//! a stretch of batched steps until a row finishes or a job could start.
//! A lone request is therefore served by exactly the passes `Engine::run`
//! would run for it. With a drafter, [`BatchSpecScheduler`] compares shared
//! steps and speculative turns. Shared steps keep each drafter's context
//! current, but invalidate proposals made before the step.
//!
//! Within a stretch the next step is committed parked behind the current
//! one ([`lily::engine::Scheduling::park_rows`]) and released once the current one's
//! draws are taken, so the host's round trip between two steps overlaps
//! the GPU's work instead of following it ([`park_next`] says when). A
//! stretch returns with nothing in flight, so everything else that needs
//! the GPU, the batched scratch or a row's state runs between stretches.
//!
//! A job whose session is only on disk does not start at once while rows are
//! running: its session is read back on a background thread first
//! ([`SessionStore::start_restore`]), with a row place and its bytes kept for
//! it. The job then starts like any other and finds the session resident.
//! Other jobs may start meanwhile, except one that needs the disk as well:
//! there is one restore at a time. With no row running there is nobody to
//! stall, and the admission reads the session itself.
//!
//! [`SessionStore::start_restore`]: super::session::SessionStore::start_restore
//!
//! Admission and the answer are the ones `Engine::run` uses
//! (`serve/request.rs`): [`Engine::admit`] with [`Interleaved`] running the
//! prefill, which puts decode steps of the running rows between its chunks
//! where `Engine::run` prefills straight through, and [`Engine::answer`]
//! and [`Engine::close`] for a row that finished. What is the scheduler's
//! own is the first draw into a batch slot, the rows' decode, and how a
//! request shared the GPU (the `batch` object of its timings and the
//! "batched" group of its log line).
//! `docs/architecture.md`, "Continuous batching", has the design and what
//! it was measured to give.

pub(crate) mod verify;

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};

use super::pin::InFlight;
use super::request::{
    self, Admitted, Decoded, Ending, Opened, PrefillChunks, PrefillMedia,
};
use super::session::Session;
use super::timings::BatchTimings;
use super::{Cmd, Engine, EngineQueue, Job, Sink, refuse_queued};
use lily::constraint::{self, SharedConstraint};
use lily::engine::prefill::PrefillBudgetScheduler;
use lily::engine::{
    BatchRow, CountsSlot, DecodeStateApi, Draw, LanguageModel, RowsInFlight, ScratchApi,
};
use lily::generate::{
    DecodeCheckpointer, FinishReason, GenerateOptions, Generator, SpeculationTurn,
    ThinkingHook, emit_acted,
};
use lily::kernels::sample::{SamplerScratch, SamplingParams};
use lily::thinking::Action;

/// Upper bound on batched decode steps of the running rows between two prefill
/// slices of a request being admitted. Under time-budgeted prefill scheduling
/// ([`PrefillBudgetScheduler`]), each contended prefill slice targets a bounded
/// decode-gap wall time and repays decode-time debt with `1..=8` decode steps
/// between slices so active streams stay smooth without starving newcomers.
pub(super) const DECODE_STEPS_PER_PREFILL_CHUNK: usize =
    lily::engine::prefill::MAX_INTERLEAVED_DECODE_STEPS;

/// Decode tokens the admission budgets a new session for beyond its prompt
/// (one capacity step of the caches; they grow on demand past it).
const ADMIT_GROWTH_TOKENS: usize = 8192;

/// Jobs that may start ahead of the longest held one ([`Held`]) before the
/// scheduler starts nothing else until that one fits: one full batch.
const MAX_PASSED: usize = lily::engine::scheduling::DEFAULT_MAX_BATCH;

/// Batched steps in a stretch while a session is being written ahead, so the
/// next write starts soon after this one ends and not only once a row
/// finishes.
const WRITE_AHEAD_STEPS: usize = 64;

/// With nothing to decode while a session is read back, how often the
/// scheduler looks for new jobs. The end of the read wakes it at once.
const RESTORE_POLL: Duration = Duration::from_millis(5);

// --- bookkeeping (host only, unit-tested) -----------------------------------

/// The batch slots: each has its own sampler scratch in the model, which
/// holds the penalty counts of the row that owns the slot.
#[derive(Debug)]
pub(super) struct Slots {
    free: Vec<bool>,
}

impl Slots {
    pub(super) fn new(n: usize) -> Self {
        Self { free: vec![true; n] }
    }

    /// The lowest free slot, now taken.
    pub(super) fn take(&mut self) -> Option<usize> {
        let slot = self.free.iter().position(|&f| f)?;
        self.free[slot] = false;
        Some(slot)
    }

    pub(super) fn give(&mut self, slot: usize) {
        if let Some(f) = self.free.get_mut(slot) {
            debug_assert!(!*f, "slot {slot} given back twice");
            *f = true;
        }
    }

    pub(super) fn in_use(&self) -> usize {
        self.free.iter().filter(|&&f| !f).count()
    }
}

/// Whether a request whose session is estimated at `estimate` bytes may
/// start next to `rows` running rows holding `in_flight` bytes: there must
/// be a free row, and its session must fit the cache budget beside the
/// sessions in flight (which the store cannot evict). With nothing running
/// a request always starts, as it does without batching.
pub(super) fn admits(
    rows: usize,
    max_rows: usize,
    in_flight: usize,
    estimate: usize,
    budget: usize,
) -> bool {
    rows == 0 || (rows < max_rows && in_flight.saturating_add(estimate) <= budget)
}

/// Jobs that came out of the channel and did not fit beside the running
/// rows, oldest first. A later job that fits may start ahead of them, but
/// only [`MAX_PASSED`] times past the same oldest one: then nothing starts
/// until it does, so small requests cannot keep a large one waiting forever.
#[derive(Default)]
pub(super) struct Held {
    jobs: VecDeque<Job>,
    /// Jobs that started ahead of the oldest one.
    passed: usize,
}

impl Held {
    pub(super) fn len(&self) -> usize {
        self.jobs.len()
    }

    /// Takes the oldest job, whether it fits or not.
    pub(super) fn pop(&mut self) -> Option<Job> {
        self.passed = 0;
        self.jobs.pop_front()
    }

    /// Whether only the oldest job may start.
    fn barred(&self) -> bool {
        !self.jobs.is_empty() && self.passed >= MAX_PASSED
    }

    /// Takes the oldest job that `fits` and may start now.
    fn take(&mut self, fits: &dyn Fn(&Job) -> bool) -> Option<Job> {
        let eligible = if self.barred() { 1 } else { self.jobs.len() };
        match self.jobs.iter().take(eligible).position(fits)? {
            0 => self.pop(),
            later => {
                self.passed += 1;
                self.jobs.remove(later)
            }
        }
    }

    /// Drops the jobs whose client left (`cancelled`); returns how many.
    /// Each job is asked only once: a client can leave at any moment, and
    /// the count of the oldest job has to go exactly when that job does.
    fn drop_cancelled(&mut self, mut cancelled: impl FnMut(&Job) -> bool) -> usize {
        let before = self.jobs.len();
        let mut oldest = true;
        let mut oldest_left = false;
        self.jobs.retain(|job| {
            let left = cancelled(job);
            oldest_left |= left && oldest;
            oldest = false;
            !left
        });
        if oldest_left {
            self.passed = 0;
        }
        before - self.jobs.len()
    }
}

impl EngineQueue {
    /// The next job to start beside the running rows: the oldest that `fits`
    /// among those held and those in the channel, as [`Held`] allows. Jobs
    /// that do not fit are held, jobs whose client left are dropped, and
    /// after a stop request (`stopping`) every job is refused. Without a
    /// `free_row` the channel is left alone. Control messages before a job
    /// are consumed as `engine_loop` would.
    fn next_job(
        &self,
        rx: &Receiver<Cmd>,
        stopping: bool,
        free_row: bool,
        fits: &dyn Fn(&Job) -> bool,
    ) -> Option<Job> {
        if stopping {
            refuse_queued(rx, self, 503, "the server is shutting down");
            return None;
        }
        let mut held = self.held();
        for _ in 0..held.drop_cancelled(|job| job.sink.cancelled()) {
            self.left();
        }
        if !free_row {
            return None;
        }
        if let Some(job) = held.take(fits) {
            self.left();
            return Some(job);
        }
        while !held.barred() {
            match rx.try_recv() {
                Ok(Cmd::Job(job)) if job.sink.cancelled() => self.left(),
                Ok(Cmd::Job(job)) if fits(&job) => {
                    self.left();
                    if held.len() > 0 {
                        held.passed += 1;
                    }
                    return Some(*job);
                }
                Ok(Cmd::Job(job)) => held.jobs.push_back(*job),
                // The GPU is busy: nothing to wake.
                Ok(Cmd::Arrival) => self.arrival_taken(),
                Ok(Cmd::Wake) => {}
                // The engine loop computes its wait from the new values
                // once the batch is done.
                Ok(Cmd::Settings) => self.settings_taken(),
                Err(_) => break,
            }
        }
        None
    }

    /// Puts back a job that was taken and could not start, as the oldest.
    fn put_back(&self, job: Job) {
        self.waiting.fetch_add(1, Ordering::AcqRel);
        let mut held = self.held();
        held.jobs.push_front(job);
        held.passed = 0;
    }
}

/// What ends a stretch of decoding early: a waiting job that could start
/// (`jobs`, `None` while none could: stopping for it would only spin), or
/// the session of the job being restored is there (`restored`).
#[derive(Clone, Copy, Default)]
struct Cue<'a> {
    jobs: Option<&'a EngineQueue>,
    restored: Option<&'a AtomicBool>,
}

impl Cue<'_> {
    fn now(self) -> bool {
        self.restored.is_some_and(|ready| ready.load(Ordering::Acquire))
            || self.jobs.is_some_and(EngineQueue::has_waiting)
    }

    /// Whether it can come at all.
    fn possible(self) -> bool {
        self.jobs.is_some() || self.restored.is_some()
    }
}

pub(super) use lily::engine::scheduling::Schedule;

trait ScheduleExt {
    /// Even a single running row gets a bounded turn while a new session
    /// prefills. No admission or unbounded solo decode can interrupt that job.
    fn next(self, rows: usize, barred: bool, prefilling: bool) -> Next;
}

impl ScheduleExt for Schedule {
    fn next(self, rows: usize, barred: bool, prefilling: bool) -> Next {
        match rows {
            0 => Next::Done,
            1 if !prefilling => Next::Solo { preempt: !barred },
            _ if self.rr_reserve.is_some() => Next::Turn,
            _ => Next::Step,
        }
    }
}

/// What the scheduler does once admission had its turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Next {
    /// Nothing is running: the batch period is over.
    Done,
    /// One row: the single-session loop, stopped at the next token when a
    /// job arrives if `preempt` (not while a held job bars newer ones from
    /// starting).
    Solo { preempt: bool },
    /// A bounded turn of the single-session loop, then rotate the row.
    Turn,
    /// A GPU batch, possibly with adaptive speculative bursts.
    Step,
}

/// What the scheduler knows of a row, right after committing a batched
/// step, when it decides whether to park the next one ([`park_next`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RowAhead {
    /// The position the committed step leaves the row at (its state's
    /// position, which counts the step's token as fed).
    pub(super) pos: usize,
    /// Tokens the row's caches hold before they have to grow.
    pub(super) capacity: usize,
    /// A decode checkpoint is due at `pos`.
    pub(super) checkpoint_due: bool,
    /// The committed step's draw will end the row whatever it is: it is the
    /// row's `max_tokens`-th, or the client has left.
    pub(super) ending: bool,
    /// The row's thinking control may act on the committed step's draw
    /// (insert tokens in front of it or after it, or replace it if it is a
    /// stop token), which a parked step feeding that draw would get ahead
    /// of. With a budget that is every step of the row's reasoning block.
    pub(super) may_insert: bool,
    /// The next step's token mask depends on the committed step's draw
    /// ([`Row::constrained`]).
    pub(super) constrained: bool,
}

/// Whether to commit the next batched step parked behind the one just
/// committed, before that one's draws are read. Only between two steps of
/// the same rows in the same stretch: not when the stretch ends after this
/// step (`another_step` false: its step budget is spent), when a waiting
/// job could be admitted next (`admission`; its prefill needs the GPU and
/// the batched scratch), when the server's shutdown grace is over
/// (`cancel`: every row ends on this step's draw), or when any row ends on
/// this step's draw, may have its thinking control insert tokens at it (to
/// be fed at rest before the row's next step), has a decode checkpoint due
/// where this step leaves it, is constrained (its next mask needs this draw)
/// (taken at rest, with nothing in flight), or would need its caches grown
/// for the step after the parked one (which cannot happen with a pass in
/// flight; `pos + 1 < capacity`, as the decode loop checks). A row that
/// finishes on a draw nobody saw coming (a stop token, a stop string) while
/// the next step is parked is the drain's business, not this one's.
pub(super) fn park_next(
    rows: &[RowAhead],
    another_step: bool,
    admission: bool,
    cancel: bool,
) -> bool {
    another_step
        && !admission
        && !cancel
        && rows.iter().all(|r| {
            !r.checkpoint_due
                && !r.ending
                && !r.may_insert
                && !r.constrained
                && r.pos + 1 < r.capacity
        })
}

/// Why the single-session loop's token callback stopped a row: to yield to
/// an arriving job (the row goes on, batched or alone, later) or for good
/// (the client left, a stop string, the end of the shutdown grace). A
/// group of tokens a thinking control inserted is emitted whole, calling
/// back after the first stop ([`lily::generate::push_group`]), so a
/// terminal reason that shows up later in the group must win over a yield
/// recorded earlier.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct SoloStop {
    yielded: bool,
    terminal: bool,
}

impl SoloStop {
    /// Records one callback (`terminal`: a reason to end the row now;
    /// `waiting`: a job waits and the row may be preempted) and returns
    /// whether the loop goes on.
    pub(super) fn observe(&mut self, terminal: bool, waiting: bool) -> bool {
        if terminal {
            self.terminal = true;
            false
        } else if waiting {
            self.yielded = true;
            false
        } else {
            true
        }
    }

    /// The loop stopped only to yield: the row is not finished.
    pub(super) fn yielded_only(&self) -> bool {
        self.yielded && !self.terminal
    }
}

/// How one request shared the GPU with others, for its timings and log line.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct BatchStats {
    /// Tokens drawn in batched steps (the rest came from the single-session
    /// loop).
    pub(super) batched_tokens: usize,
    /// Over those steps, the sum of their row counts (this row included).
    pub(super) rows_sum: usize,
    /// The most rows a step of this request had.
    pub(super) max_rows: usize,
    /// The other requests (scheduler sequence numbers) it shared a step with.
    pub(super) peers: Vec<u64>,
    /// Tokens drawn by the single-session loop.
    pub(super) solo_tokens: usize,
    /// Times its single-session loop was stopped for an arriving request.
    pub(super) preemptions: usize,
    /// Decode steps of other requests run between its prefill chunks, and
    /// their wall time (part of its prefill time).
    pub(super) interleaved_steps: usize,
    pub(super) interleaved_secs: f64,
}

impl BatchStats {
    /// One batched step of the rows `members` (sequence numbers), `own` among
    /// them.
    pub(super) fn record_step(&mut self, own: u64, members: &[u64]) {
        self.batched_tokens += 1;
        self.rows_sum += members.len();
        self.max_rows = self.max_rows.max(members.len());
        for &m in members {
            if m != own && !self.peers.contains(&m) {
                self.peers.push(m);
            }
        }
    }

    /// The `batch` object of the request's timings.
    pub(super) fn timings(&self) -> BatchTimings {
        BatchTimings {
            batched_tokens: self.batched_tokens,
            solo_tokens: self.solo_tokens,
            mean_rows: self.mean_rows(),
            max_rows: self.max_rows,
            shared_with: self.peers.len(),
            preemptions: self.preemptions,
            prefill_interleaved_steps: self.interleaved_steps,
            prefill_interleaved_ms: self.interleaved_secs * 1e3,
        }
    }

    /// Mean rows per batched step; `None` without one.
    pub(super) fn mean_rows(&self) -> Option<f64> {
        (self.batched_tokens > 0)
            .then(|| self.rows_sum as f64 / self.batched_tokens as f64)
    }

    /// The log line's group for a request of `generated` tokens: how many of
    /// them came from shared steps and with whom, how often its lone decode
    /// was stopped for a newcomer, and what other requests' steps added to
    /// its prefill. Empty when it never met another request.
    pub(super) fn describe(&self, generated: usize) -> String {
        let mut parts = Vec::new();
        if let Some(mean) = self.mean_rows() {
            parts.push(format!(
                "{}/{generated} tokens in steps of up to {} rows (mean {mean:.2}) shared with {} other request{}",
                self.batched_tokens,
                self.max_rows,
                self.peers.len(),
                if self.peers.len() == 1 { "" } else { "s" },
            ));
        }
        if self.preemptions > 0 {
            parts.push(format!(
                "lone decode stopped {} time{} for a new request",
                self.preemptions,
                if self.preemptions == 1 { "" } else { "s" },
            ));
        }
        if self.interleaved_steps > 0 {
            parts.push(format!(
                "prefill shared with {} decode steps ({:.2}s)",
                self.interleaved_steps, self.interleaved_secs
            ));
        }
        if parts.is_empty() {
            String::new()
        } else {
            format!(", batched: {}", parts.join(", "))
        }
    }
}

// --- rows --------------------------------------------------------------------

/// One request in its decode phase.
struct Row<'g, M: LanguageModel> {
    /// The scheduler's sequence number (for the sharing statistics).
    seq: u64,
    /// The request as its admission left it. Its decode checkpoints are
    /// taken in the single-session loop and between batched steps alike.
    req: Admitted<'g, M>,
    sink: Sink,
    /// The request is in flight for the weight pin until this drops, after
    /// its response's end ([`Engine::close`]).
    in_flight: InFlight,
    /// Every token drawn so far; the last one is not fed into the state yet
    /// (`state.pos() == prompt + generated.len() - 1`) whenever the row is at
    /// rest between steps. A row that finished while the next step was
    /// parked has fed them all (that step fed its final draw).
    generated: Vec<u32>,
    /// Its batch slot; the slot's sampler holds its penalty counts except
    /// while it runs the single-session loop.
    slot: usize,
    /// A verifier may leave proposals for this request's next turn only
    /// when the sampler slot owns their distributions as well.
    turn: Option<Box<SpeculationTurn>>,
    /// In-flight draft proposals preserved across continuous-batching joins,
    /// prefill interleaving, solo-to-batch transitions, and peer departures.
    pending_draft: Option<verify::PendingDraft>,
    history: Option<Box<verify::History>>,
    /// The store charges at least this much while the session is active.
    reserve: usize,
    decode_started: Instant,
    drafted: usize,
    accepted: usize,
    stats: BatchStats,
    finish: Option<FinishReason>,
    /// The row's thinking control inserted tokens with its last draw that
    /// the state has not fed yet ([`feed_inserted_rows`]).
    inserted: bool,
    /// Why the row's constraint cannot go on ([`Row::hold`], [`Row::arm`]):
    /// the finished row is answered with this error.
    broken: Option<anyhow::Error>,
}

impl<M: LanguageModel> Row<'_, M> {
    /// A draw of this row: what the production loops do with one (a stop
    /// token ends the row undelivered; otherwise the parser gets it, and a
    /// stop string, a departed client, the end of the shutdown grace or
    /// `max_tokens` end it).
    ///
    /// When the row's thinking control acts on the draw, the tokens it
    /// inserts are emitted with it, whole ([`push_group`]), or instead of it
    /// for a stop token it replaces, and the state is left behind them: the
    /// caller feeds them at rest
    /// ([`Admitted::feed_inserted`]). A stretch never has a step committed
    /// ahead of a draw the control may act on (see [`RowAhead::may_insert`]).
    fn take_draw(
        &mut self,
        token: u32,
        generator: &Generator,
        shutdown_cancel: bool,
    ) -> Result<()> {
        let stop = !self.req.p.ignore_eos && generator.stop_tokens().contains(&token);
        let action = match &self.req.thinking {
            Some(control) => ThinkingHook { control, tokenizer: generator.tokenizer() }
                .decide(token, stop)?,
            None => Action::Keep,
        };
        if action != Action::Keep {
            self.pending_draft = None;
            self.turn = None;
            let before = self.generated.len();
            let Row { req: Admitted { parser, out, p, .. }, sink, generated, .. } =
                self;
            let mut deliver = |t: u32| -> Result<bool> {
                out.drew();
                let events = parser.push(t)?;
                out.deliver(events, sink);
                Ok(!(sink.cancelled() || parser.stopped || shutdown_cancel))
            };
            self.finish =
                emit_acted(action, token, generated, p.max_tokens, &mut deliver)?;
            self.inserted = true;
            self.hold(before);
            return Ok(());
        }
        self.pending_draft = None;
        self.generated.push(token);
        self.req.out.drew();
        if stop {
            self.finish = Some(FinishReason::StopToken);
            return Ok(());
        }
        if !self.hold(self.generated.len() - 1) {
            return Ok(());
        }
        let events = self.req.parser.push(token)?;
        self.req.out.deliver(events, &self.sink);
        if self.sink.cancelled() || self.req.parser.stopped || shutdown_cancel {
            self.finish = Some(FinishReason::Callback);
        } else if self.generated.len() >= self.req.p.max_tokens {
            self.finish = Some(FinishReason::Length);
        }
        Ok(())
    }

    /// Whether this row holds preserved in-flight draft proposals valid for
    /// its current `(pos, last_token)` anchor.
    fn has_preserved_draft(&self) -> bool {
        if self.turn.is_some() {
            return true;
        }
        let Some(&last) = self.generated.last() else {
            return false;
        };
        self.pending_draft
            .as_ref()
            .is_some_and(|d| d.matches(self.req.session.state.pos(), last))
    }

    /// Feeds what the row's thinking control inserted, if anything is
    /// pending ([`Admitted::feed_inserted`]); the state must be at rest.
    fn feed_inserted(
        &mut self,
        ctx: &lily::metal::MetalContext,
        model: &M,
        scratch: &mut M::Scratch,
    ) -> Result<()> {
        if std::mem::take(&mut self.inserted) {
            self.pending_draft = None;
            self.turn = None;
            self.req.feed_inserted(ctx, model, scratch, &self.generated)?;
        }
        Ok(())
    }

    /// Moves the row's constraint past the tokens from `from` on, and says
    /// whether the row can go on. A grammar that gives up (its limits) ends
    /// this row alone, with its error: the batch and the row's state are
    /// sound.
    fn hold(&mut self, from: usize) -> bool {
        let held =
            constraint::accept(self.req.constraint.as_ref(), &self.generated[from..]);
        if let Err(error) = held {
            self.finish = Some(FinishReason::Callback);
            self.broken = Some(error);
        }
        self.broken.is_none()
    }

    /// Whether the row's answer is held to a `response_format`: its next step
    /// needs the mask its last draw gives, so it neither speculates nor has
    /// a step parked behind it.
    fn constrained(&self) -> bool {
        self.req.constraint.is_some()
    }

    /// Readies the row's next draw ([`constraint::arm`]); a no-op for a row
    /// without a constraint. A mask that cannot be loaded ends this row alone,
    /// with its error: the batch and the other rows' states are sound.
    fn arm(&mut self, scratch: &M::Scratch) -> bool {
        arm_row(
            self.req.constraint.as_ref(),
            scratch.sampler(CountsSlot::Batch(self.slot)),
            &mut self.req.p.sampling,
            &mut self.finish,
            &mut self.broken,
        )
    }

    /// Whether the row's thinking control may act on its next draw.
    fn may_insert(&self) -> bool {
        self.req.thinking.as_ref().is_some_and(|c| c.borrow().may_act_next())
    }
}

/// Applies `constraint` to `sampling` (and loads its mask into `sampler`).
/// A failure finishes this row alone and records the error in `broken`, so
/// unrelated co-batched rows stay intact (matching [`Row::hold`]).
fn arm_row(
    constraint: Option<&SharedConstraint>,
    sampler: Option<&SamplerScratch>,
    sampling: &mut SamplingParams,
    finish: &mut Option<FinishReason>,
    broken: &mut Option<anyhow::Error>,
) -> bool {
    if constraint.is_some() {
        match constraint::arm(constraint, sampler, sampling) {
            Ok(armed) => *sampling = armed,
            Err(error) => {
                *finish = Some(FinishReason::Callback);
                *broken = Some(error);
            }
        }
    }
    broken.is_none()
}

/// The rows of the batched step that feeds each row's last draw, or with
/// `ahead` 1 of the step parked behind it (whose token is not read: it is
/// that step's draw, still on the GPU).
fn batch_of<'r, M: LanguageModel>(
    rows: &'r mut [Row<'_, M>],
    ahead: usize,
) -> Vec<BatchRow<'r, M::State>> {
    rows.iter_mut()
        .map(|r| BatchRow {
            token: *r.generated.last().expect("a row has drawn"),
            draw: Draw { params: &r.req.p.sampling, step: r.generated.len() + ahead },
            slot: r.slot,
            state: &mut r.req.session.state,
        })
        .collect()
}

/// A batched step's draws, one per row in order, taken as the production
/// loops take a draw.
fn take_draws<M: LanguageModel>(
    rows: &mut [Row<'_, M>],
    draws: &[u32],
    members: &[u64],
    generator: &Generator,
    cancel: bool,
) -> Result<()> {
    ensure!(
        draws.len() == rows.len(),
        "a batched step of {} rows drew {} tokens",
        rows.len(),
        draws.len()
    );
    for (row, &token) in rows.iter_mut().zip(draws) {
        row.stats.record_step(row.seq, members);
        row.take_draw(token, generator, cancel)?;
    }
    Ok(())
}

/// At rest between steps (nothing in flight), each row holding every draw
/// but the last: a decode checkpoint due here is taken as the
/// single-session loop takes one, only for a row that goes on.
fn take_due_checkpoints<M: LanguageModel>(
    ctx: &lily::metal::MetalContext,
    rows: &mut [Row<'_, M>],
) -> Result<()> {
    for row in rows.iter_mut() {
        let pos = row.req.session.state.pos();
        if row.finish.is_none() && row.req.decode_checkpoints.due(pos) {
            row.req.decode_checkpoints.take(ctx, &row.req.session.state)?;
        }
    }
    Ok(())
}

/// At rest between steps (nothing in flight): feeds the tokens a thinking
/// control inserted for a row (`Row::inserted`), so the row again holds
/// every token but its last, as its next step expects. A prefill on the
/// engine's scratch, like an admission's chunk between stretches; the row's
/// penalty counts stay in its batch slot (a prefill without a draw does not
/// touch them).
fn feed_inserted_rows<M: LanguageModel>(
    ctx: &lily::metal::MetalContext,
    model: &M,
    scratch: &mut M::Scratch,
    rows: &mut [Row<'_, M>],
) -> Result<()> {
    for row in rows.iter_mut() {
        row.feed_inserted(ctx, model, scratch)?;
    }
    Ok(())
}

/// The scheduler's prefill: while rows decode, slices prefill to a target
/// decode-gap wall-time budget ([`PrefillBudgetScheduler`]) with debt-paced
/// decode steps of the running rows between slices (a row that finishes
/// meanwhile is answered there); runs straight through at the model's full
/// chunk size once no decode row contends.
struct Interleaved<'a, 'g, M: LanguageModel> {
    generator: &'g Generator,
    rows: &'a mut Vec<Row<'g, M>>,
    slots: &'a mut Slots,
    scheduler: &'a mut PrefillBudgetScheduler,
    /// The admitted request's sharing statistics so far (the steps between
    /// its chunks); its row takes them over.
    stats: BatchStats,
}

impl<M: LanguageModel> Interleaved<'_, '_, M> {
    fn repay_burst(
        &mut self,
        engine: &mut Engine<M>,
        own_bytes: usize,
        target_steps: usize,
    ) {
        let rows_before = self.rows.len();
        let between = Instant::now();
        let steps = engine.run_interleaved_decode(
            self.generator,
            self.rows,
            self.slots,
            own_bytes,
            target_steps,
        );
        let elapsed_secs = between.elapsed().as_secs_f64();
        let clean_sample = self.rows.len() == rows_before;
        self.scheduler.repay_decode_with_sample(
            steps,
            elapsed_secs * 1e3,
            clean_sample,
        );
        self.stats.interleaved_steps += steps;
        self.stats.interleaved_secs += elapsed_secs;
        // A long prefill outlasts many answers, whose releases evict.
        engine.write_ahead_beside(self.rows, own_bytes);
    }
}

impl<M: LanguageModel> PrefillChunks<M> for Interleaved<'_, '_, M> {
    /// Uncontended prefills take the model's full chunk grid untouched. Under
    /// decode contention, each slice is aligned to the backend's declared
    /// [`lily::engine::prefill::PrefillChunkConstraints`] so prefix checkpoints,
    /// recurrent scans, and multimodal spans stay valid.
    fn prefill(
        &mut self,
        engine: &mut Engine<M>,
        session: &mut Session<M>,
        tokens: &[u32],
        media: PrefillMedia<'_>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        let mut fed = 0;
        let constraints = engine.model.prefill_chunk_constraints();
        let run = |engine: &mut Engine<M>,
                   session: &mut Session<M>,
                   slice: &[u32],
                   stop: &dyn Fn() -> bool|
         -> Result<usize> {
            match media {
                PrefillMedia::None => engine.model.prefill_until(
                    &engine.ctx,
                    &mut session.state,
                    &mut engine.scratch,
                    slice,
                    None,
                    stop,
                ),
                PrefillMedia::Qwen4(vision) => engine.model.prefill_until(
                    &engine.ctx,
                    &mut session.state,
                    &mut engine.scratch,
                    slice,
                    Some(vision),
                    stop,
                ),
                PrefillMedia::Gemma4(g4_media) => engine.model.prefill_until_media(
                    &engine.ctx,
                    &mut session.state,
                    &mut engine.scratch,
                    slice,
                    g4_media,
                    stop,
                ),
            }
        };
        // If an earlier prefill segment (e.g. a durable-prefix boundary) left
        // unpaid decode debt while rows are active, repay one bounded burst
        // once on segment entry before starting slices. Keeping this outside
        // the slice loop guarantees a capped or slightly undershot repayment
        // can never trigger two consecutive bursts before the next slice.
        if !tokens.is_empty()
            && !self.rows.is_empty()
            && !stop()
            && self.scheduler.owes_decode()
        {
            let own = session.bytes().max(engine.schedule.rr_reserve.unwrap_or(0));
            let target_steps = self.scheduler.decode_steps_for_debt();
            self.repay_burst(engine, own, target_steps);
            self.scheduler.clear_debt();
        }
        while fed < tokens.len() {
            if self.rows.is_empty() {
                self.scheduler.clear_debt();
                let ctx_before = session.state.pos();
                let (board, chunk) = (
                    engine.board.clone(),
                    match media {
                        PrefillMedia::Qwen4(_) | PrefillMedia::Gemma4(_) => constraints
                            .map(|c| c.max_chunk)
                            .or_else(|| engine.model.prefill_chunk_tokens()),
                        _ => engine.model.prefill_chunk_tokens(),
                    },
                );
                let started = Instant::now();
                let ran = request::counted_prefill(
                    &board,
                    chunk,
                    tokens.len() - fed,
                    stop,
                    |stop| run(engine, session, &tokens[fed..], stop),
                )?;
                let min_obs = constraints
                    .map_or(lily::engine::prefill::MIN_COST_SAMPLE_ROWS, |c| {
                        c.min_chunk
                    });
                if ran >= min_obs && constraints.is_none_or(|c| ran <= c.max_chunk) {
                    self.scheduler.observe_prefill(
                        ctx_before,
                        ran,
                        started.elapsed().as_secs_f64() * 1e3,
                    );
                }
                fed += ran;
                break;
            }
            if stop() {
                break;
            }
            let ctx_before = session.state.pos();
            let remaining = tokens.len() - fed;
            let slice_started = Instant::now();
            let chunk = match constraints {
                Some(c) => {
                    let target = self.scheduler.plan_slice(
                        c,
                        self.rows.len(),
                        ctx_before,
                        remaining,
                    );
                    match media {
                        PrefillMedia::None => engine.model.prefill_step_bounded(
                            &engine.ctx,
                            &mut session.state,
                            &mut engine.scratch,
                            &tokens[fed..],
                            None,
                            target,
                            stop,
                        )?,
                        PrefillMedia::Qwen4(vision) => {
                            engine.model.prefill_step_bounded(
                                &engine.ctx,
                                &mut session.state,
                                &mut engine.scratch,
                                &tokens[fed..],
                                Some(vision),
                                target,
                                stop,
                            )?
                        }
                        PrefillMedia::Gemma4(g4_media) => {
                            engine.model.prefill_step_media_bounded(
                                &engine.ctx,
                                &mut session.state,
                                &mut engine.scratch,
                                &tokens[fed..],
                                g4_media,
                                target,
                                stop,
                            )?
                        }
                    }
                }
                None => {
                    // Let exactly one chunk through: the stop is asked before
                    // every chunk, the first included.
                    let first = Cell::new(true);
                    let one_chunk = || stop() || !first.replace(false);
                    run(engine, session, &tokens[fed..], &one_chunk)?
                }
            };
            let slice_ms = slice_started.elapsed().as_secs_f64() * 1e3;
            engine.board.prefilled(chunk);
            fed += chunk;
            if chunk > 0 {
                if let Some(c) = constraints {
                    if chunk >= c.min_chunk {
                        self.scheduler.observe_prefill(ctx_before, chunk, slice_ms);
                    }
                    self.scheduler.accrue_prefill_debt(slice_ms);
                } else {
                    self.scheduler.clear_debt();
                }
            }
            if chunk == 0 || stop() {
                break;
            }
            if fed < tokens.len() && !self.rows.is_empty() {
                let own = session.bytes().max(engine.schedule.rr_reserve.unwrap_or(0));
                let target_steps = match constraints {
                    Some(_) => self.scheduler.decode_steps_for_debt(),
                    None => DECODE_STEPS_PER_PREFILL_CHUNK,
                };
                self.repay_burst(engine, own, target_steps);
            }
        }
        Ok(fed)
    }

    /// The running rows' sessions.
    fn in_flight_bytes(&self) -> usize {
        Engine::in_flight(self.rows)
    }

    fn batch(&self) -> Option<&BatchStats> {
        Some(&self.stats)
    }
}

/// Target tokens per turn. A resumable verifier finishes its current
/// block before yielding so the next turn can reuse the proposals.
const BATCH_SPEC_QUANTUM: usize = 12;

/// Batched steps used to measure plain continuous-batching throughput before
/// choosing between plain `decode_rows` and speculative round-robin.
const BATCH_PROBE_PLAIN_STEPS: usize = 8;

/// Aggregate tokens between re-probes so the scheduler adapts if prompt
/// entropy or acceptance shifts mid-conversation.
const BATCH_REPROBE_TOKENS: usize = 256;

/// Whether adaptive speculative round-robin batching is enabled
/// (`LILY_BATCH_SPEC=0` disables it and always uses plain `decode_rows`).
fn batch_spec_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("LILY_BATCH_SPEC").as_deref() != Ok("0"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BatchMode {
    ProbePlain,
    ProbeSpec,
    Plain,
    Spec,
}

/// Compare aggregate decode throughput for the same requests, allowing a
/// small margin for noise before choosing speculative turns. A new request
/// can have very different acceptance even if the row count stays the same.
#[derive(Clone, Debug)]
pub(crate) struct BatchSpecScheduler {
    enabled: bool,
    batch_size: usize,
    admission: u64,
    mode: BatchMode,
    plain_tps: f64,
    spec_tps: f64,
    tokens_in_mode: usize,
}

impl BatchSpecScheduler {
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            enabled,
            batch_size: 0,
            admission: 0,
            mode: BatchMode::ProbePlain,
            plain_tps: 0.0,
            spec_tps: 0.0,
            tokens_in_mode: 0,
        }
    }

    fn next_mode(&mut self, batch_size: usize, admission: u64) -> BatchMode {
        if !self.enabled || batch_size < 2 {
            return BatchMode::Plain;
        }
        if batch_size != self.batch_size || admission != self.admission {
            self.batch_size = batch_size;
            self.admission = admission;
            self.mode = BatchMode::ProbePlain;
            self.plain_tps = 0.0;
            self.spec_tps = 0.0;
            self.tokens_in_mode = 0;
        }
        self.mode
    }

    /// A speculative probe spends one turn per request and becomes
    /// invalid as soon as any of them leaves. Only start a comparison
    /// when the group has a full measurement interval left to benefit.
    fn mode_for_budget(
        &mut self,
        width: usize,
        admission: u64,
        shortest: usize,
    ) -> BatchMode {
        let mode = self.next_mode(width, admission);
        if !self.enabled || shortest.saturating_mul(width) >= BATCH_REPROBE_TOKENS {
            return mode;
        }
        self.mode = match mode {
            // Only a winning round of turns can return to ProbePlain
            // without a change of membership resetting both estimates.
            BatchMode::ProbePlain if self.spec_tps > 0. => BatchMode::Spec,
            BatchMode::ProbePlain | BatchMode::ProbeSpec => BatchMode::Plain,
            winner => winner,
        };
        self.mode
    }

    pub(crate) fn observe_plain(&mut self, tokens: usize, secs: f64) {
        if !self.enabled || tokens == 0 || secs <= 0.0 {
            return;
        }
        let tps = tokens as f64 / secs;
        self.plain_tps = if self.plain_tps == 0.0 {
            tps
        } else {
            0.35 * tps + 0.65 * self.plain_tps
        };
        match self.mode {
            BatchMode::ProbePlain => {
                self.mode = BatchMode::ProbeSpec;
                self.tokens_in_mode = 0;
            }
            BatchMode::Plain => {
                self.tokens_in_mode += tokens;
                if self.tokens_in_mode >= BATCH_REPROBE_TOKENS {
                    self.mode = BatchMode::ProbeSpec;
                    self.tokens_in_mode = 0;
                }
            }
            _ => {}
        }
    }

    pub(crate) fn observe_spec(&mut self, tokens: usize, secs: f64) {
        if !self.enabled || tokens == 0 || secs <= 0.0 {
            return;
        }
        let tps = tokens as f64 / secs;
        self.spec_tps =
            if self.spec_tps == 0.0 { tps } else { 0.35 * tps + 0.65 * self.spec_tps };
        match self.mode {
            BatchMode::ProbeSpec => {
                self.mode = if self.spec_tps > self.plain_tps * 1.03 {
                    BatchMode::Spec
                } else {
                    BatchMode::Plain
                };
                self.tokens_in_mode = 0;
            }
            BatchMode::Spec => {
                self.tokens_in_mode += tokens;
                if self.tokens_in_mode >= BATCH_REPROBE_TOKENS {
                    self.mode = BatchMode::ProbePlain;
                    self.tokens_in_mode = 0;
                }
            }
            _ => {}
        }
    }

    /// Round up so a three-row batch reaches the probe threshold in one
    /// stretch. An insertion can end a stretch early.
    fn plain_steps(&self) -> usize {
        if !self.enabled {
            usize::MAX
        } else if self.mode == BatchMode::ProbePlain {
            BATCH_PROBE_PLAIN_STEPS
        } else {
            (BATCH_REPROBE_TOKENS - self.tokens_in_mode).div_ceil(self.batch_size)
        }
    }
}

// --- the scheduler -----------------------------------------------------------

impl<M: LanguageModel> Engine<M> {
    /// Serves `first` and every job that arrives while anything is active,
    /// up to `max_batch` decoding together (see the module docs). Returns the
    /// GPU fault the context recorded, if any; every request still active
    /// then got a 503, as did `first` if the fault came before it started
    /// and a job whose session was being read back, and the engine must be
    /// replaced. Held jobs stay in `queue` for the
    /// next engine.
    pub(super) fn serve_batched(
        &mut self,
        first: Job,
        rx: &Receiver<Cmd>,
        queue: &EngineQueue,
    ) -> Option<String> {
        let _activity = lily::activity::Activity::begin("lily: serving requests");
        let generator = self.generator.clone();
        let mut rows: Vec<Row<'_, M>> = Vec::with_capacity(self.schedule.max_active);
        let mut slots = Slots::new(self.schedule.max_active);
        if self.shutdown.requested() {
            // The stop came while the engine was reloaded for this job.
            first.reject(503, "the server is shutting down");
            return None;
        }
        let mut next = Some(first);
        // The job whose session is being read back, and the flag that rises
        // when it is there.
        let mut restoring: Option<(Job, Arc<AtomicBool>)> = None;
        // The job that was about to start when its restore met a GPU fault.
        let mut unserved = None;
        let mut seq = 0u64;
        let neural_active = self.neural_batch_verify_active();
        let mut batch_spec = BatchSpecScheduler::new(
            batch_spec_enabled()
                && self.drafts > 0
                && !(neural_active
                    && self.model.max_verify_batch_rows(&self.scratch) > 0),
        );
        let mut prefill_scheduler = std::mem::take(&mut self.prefill_scheduler);
        prefill_scheduler.clear_debt();
        while self.ctx.fault().is_none() {
            let restored =
                restoring.take_if(|(_, ready)| ready.load(Ordering::Acquire));
            let is_restored = restored.is_some();
            let job = match restored {
                // Its place and its bytes were kept: it fits.
                Some((job, _)) => Some(job),
                None => next.take().or_else(|| {
                    queue.next_job(
                        rx,
                        self.shutdown.requested(),
                        self.free_row(&rows),
                        &|job| self.fits(job, &rows),
                    )
                }),
            };
            if let Some(job) = job {
                if !is_restored {
                    if let Some(ready) = self.start_restore(&job, &rows) {
                        restoring = Some((job, ready));
                        continue;
                    }
                    // Allocating the state can run on the GPU.
                    if self.ctx.fault().is_some() {
                        unserved = Some(job);
                        break;
                    }
                }
                if !rows.is_empty() && prefill_scheduler.owes_decode() {
                    // Repay decode debt left by the previous admission's
                    // tail before starting another prefill, preventing
                    // back-to-back arrivals from chaining stalls while
                    // bounding newcomer wait to one decode burst.
                    let target_steps = prefill_scheduler.decode_steps_for_debt();
                    let rows_before = rows.len();
                    let between = Instant::now();
                    let steps = self.run_interleaved_decode(
                        &generator,
                        &mut rows,
                        &mut slots,
                        0,
                        target_steps,
                    );
                    let clean_sample = rows.len() == rows_before;
                    prefill_scheduler.repay_decode_with_sample(
                        steps,
                        between.elapsed().as_secs_f64() * 1e3,
                        clean_sample,
                    );
                    prefill_scheduler.clear_debt();
                    if self.ctx.fault().is_some() {
                        if is_restored {
                            unserved = Some(job);
                        } else {
                            queue.put_back(job);
                        }
                        break;
                    }
                }
                if is_restored {
                    // Right before the job takes it: a row that finished in
                    // between could evict it.
                    self.sessions.finish_restore(&self.ctx, &self.model);
                    if self.ctx.fault().is_some() {
                        unserved = Some(job);
                        break;
                    }
                    if self.shutdown.requested() {
                        // It has not begun, like a job in the queue.
                        job.reject(503, "the server is shutting down");
                        continue;
                    }
                }
                seq += 1;
                self.start_row(
                    job,
                    seq,
                    &generator,
                    &mut rows,
                    &mut slots,
                    &mut prefill_scheduler,
                );
                continue;
            }
            prefill_scheduler.clear_debt();
            if rows.is_empty() && restoring.is_some() {
                std::thread::park_timeout(RESTORE_POLL);
                continue;
            }
            // Nothing starts now, so what the next evictions need on disk
            // can be written while the rows decode.
            self.write_ahead_beside(&rows, 0);
            // A held job cannot start before a row or the restore finishes
            // (the sessions in flight only grow), and with every row taken
            // none can.
            let barred = queue.held().barred();
            let can_admit = !barred && self.free_row(&rows);
            let cue = Cue {
                jobs: can_admit.then_some(queue),
                restored: restoring.as_ref().map(|(_, ready)| ready.as_ref()),
            };
            match self.schedule.next(rows.len(), barred, false) {
                Next::Done => break,
                Next::Solo { preempt } => {
                    self.run_solo(
                        &generator,
                        &mut rows,
                        &mut slots,
                        Cue { jobs: cue.jobs.filter(|_| preempt), ..cue },
                        None,
                        0,
                    );
                }
                Next::Turn => {
                    self.run_solo(
                        &generator,
                        &mut rows,
                        &mut slots,
                        Cue::default(),
                        Some(BATCH_SPEC_QUANTUM),
                        0,
                    );
                }
                Next::Step => {
                    // A stretch of steps until a row finishes or a job could
                    // be admitted.
                    let admission = || cue.now();
                    let width = rows.len();
                    let shortest = rows
                        .iter()
                        .map(|row| {
                            row.req
                                .p
                                .max_tokens
                                .saturating_sub(row.generated.len())
                                .min(
                                    self.max_seq
                                        .saturating_sub(row.req.session.state.pos()),
                                )
                        })
                        .min()
                        .unwrap_or(0);
                    match batch_spec.mode_for_budget(width, seq, shortest) {
                        BatchMode::ProbePlain | BatchMode::Plain => {
                            let before: usize =
                                rows.iter().map(|r| r.generated.len()).sum();
                            let steps = if self.sessions.writing() {
                                batch_spec.plain_steps().min(WRITE_AHEAD_STEPS)
                            } else {
                                batch_spec.plain_steps()
                            };
                            let t0 = Instant::now();
                            self.step_rows(
                                &generator, &mut rows, &mut slots, 0, steps, &admission,
                            );
                            // A departing row takes its token count with it
                            // and adds answer time to the measurement.
                            if rows.len() == width {
                                let after: usize =
                                    rows.iter().map(|r| r.generated.len()).sum();
                                batch_spec.observe_plain(
                                    after - before,
                                    t0.elapsed().as_secs_f64(),
                                );
                            }
                        }
                        BatchMode::ProbeSpec | BatchMode::Spec => {
                            let t0 = Instant::now();
                            if let Some(tokens) = self
                                .step_spec_rr(&generator, &mut rows, &mut slots, cue)
                            {
                                batch_spec
                                    .observe_spec(tokens, t0.elapsed().as_secs_f64());
                            }
                        }
                    }
                }
            }
        }
        let fault = self.ctx.fault();
        if fault.is_none() {
            prefill_scheduler.clear_debt();
            self.prefill_scheduler = prefill_scheduler;
        }
        if let Some(fault) = &fault {
            let error = anyhow::anyhow!("GPU fault while batching: {fault}");
            for row in rows.drain(..) {
                self.fail_row(row, &mut slots, Some(fault), &error);
            }
            // Taken from the queue and not started: `next` when the fault was
            // there before the first iteration.
            let restoring = restoring.take().map(|(job, _)| job);
            for job in next.take().into_iter().chain(restoring).chain(unserved) {
                job.fail_unstarted(&self.board, fault, &error);
            }
        }
        debug_assert!(rows.is_empty() && next.is_none() && slots.in_use() == 0);
        debug_assert!(restoring.is_none());
        self.sessions.set_in_flight_bytes(0);
        fault
    }

    /// Whether a row place is free, the restore's taken into account.
    fn free_row(&self, rows: &[Row<'_, M>]) -> bool {
        let restoring = usize::from(self.sessions.restoring_bytes().is_some());
        rows.len() + restoring < self.schedule.max_active
    }

    /// Starts reading back the session `job` resumes when it is only on disk
    /// and `rows` would have to wait for the read; returns the flag that rises
    /// when it is there. `None`: the job starts now.
    fn start_restore(
        &mut self,
        job: &Job,
        rows: &[Row<'_, M>],
    ) -> Option<Arc<AtomicBool>> {
        let p = &job.prepared;
        // The admission refuses a prompt past the window.
        if rows.is_empty() || p.prompt.len() >= self.max_seq || job.sink.cancelled() {
            return None;
        }
        let (client, shutdown) = (job.sink.cancelled.clone(), self.shutdown.clone());
        self.sessions.set_in_flight_bytes(Self::in_flight(rows));
        self.sessions.start_restore(
            &self.ctx,
            &self.model,
            &p.prompt,
            &request::cached_images(p),
            p.cache_key.as_deref(),
            Arc::new(move || client.load(Ordering::Relaxed) || shutdown.requested()),
        )
    }

    /// Whether `job` may be admitted beside `rows` (see [`admits`]). A
    /// session being read back counts as one more row with its bytes, and a
    /// job that needs the disk too waits for it. Rotating
    /// sessions use the full reserve. With GPU batching the session is
    /// estimated at the prompt plus [`ADMIT_GROWTH_TOKENS`] of
    /// decode (clients that leave `max_tokens` unset get the whole remaining
    /// context, which would keep every second request out), with the
    /// checkpoint that ends its prefill and the decode checkpoints it holds
    /// at most over that growth (one per decode interval, up to the store's
    /// maximum; none with them off), since the running rows are counted
    /// with theirs ([`Engine::in_flight`]).
    fn fits(&self, job: &Job, rows: &[Row<'_, M>]) -> bool {
        let estimate = self.schedule.rr_reserve.unwrap_or_else(|| {
            let growth = job.prepared.max_tokens.min(ADMIT_GROWTH_TOKENS);
            let tokens = (job.prepared.prompt.len() + growth).min(self.max_seq);
            let checkpoints = 1 + self.sessions.decode_checkpoints_within(growth);
            self.model.session_bytes(tokens, checkpoints).unwrap_or(0) as usize
        });
        let restoring = self.sessions.restoring_bytes();
        admits(
            rows.len() + usize::from(restoring.is_some()),
            self.schedule.max_active,
            Self::in_flight(rows) + restoring.unwrap_or(0),
            estimate,
            self.sessions.budget_bytes().min(self.admission_bytes),
        ) && (restoring.is_none() || {
            let p = &job.prepared;
            let images = request::cached_images(p);
            self.sessions.disk_hit(&p.prompt, &images, p.cache_key.as_deref()).is_none()
        })
    }

    /// Bytes the requests in `rows` hold checked out, which the store
    /// counts as in flight: their sessions and the decode checkpoints they
    /// took so far ([`Admitted::bytes`]), or their reserve if larger.
    fn in_flight(rows: &[Row<'_, M>]) -> usize {
        rows.iter().map(|r| r.req.bytes().max(r.reserve)).sum()
    }

    /// [`Engine::write_ahead`] while `rows` hold their sessions, and
    /// `extra_in_flight` bytes are a session being admitted. The writer
    /// thread reads one resident session, which no row has checked out.
    fn write_ahead_beside(&mut self, rows: &[Row<'_, M>], extra_in_flight: usize) {
        self.sessions.set_in_flight_bytes(Self::in_flight(rows) + extra_in_flight);
        self.write_ahead();
    }

    /// Measure one turn of every request. Use the same queue rotation as
    /// non-batching models so a departing row cannot skip its successor.
    /// Return to admission on any change and discard the partial sample.
    fn step_spec_rr<'g>(
        &mut self,
        generator: &'g Generator,
        rows: &mut Vec<Row<'g, M>>,
        slots: &mut Slots,
        preempt: Cue<'_>,
    ) -> Option<usize> {
        let mut produced = 0;
        let width = rows.len();
        for _ in 0..width {
            if preempt.now() || self.ctx.fault().is_some() {
                return None;
            }
            if self.model.supports_speculation_turns() && !rows[0].constrained() {
                rows[0].turn.get_or_insert_with(Box::default);
            }
            produced += self.run_solo(
                generator,
                rows,
                slots,
                preempt,
                Some(BATCH_SPEC_QUANTUM),
                0,
            );
            if rows.len() != width {
                return None;
            }
        }
        Some(produced)
    }

    /// A lone request runs until completion or admission. When time-slicing,
    /// put the row at the back after its burst, keeping its slot throughout.
    /// A finishing turn during prefill also charges the session being admitted.
    fn run_solo<'g>(
        &mut self,
        generator: &'g Generator,
        rows: &mut Vec<Row<'g, M>>,
        slots: &mut Slots,
        preempt: Cue<'_>,
        burst: Option<usize>,
        extra_in_flight: usize,
    ) -> usize {
        let mut row = rows.remove(0);
        let before = row.generated.len();
        let outcome = self.try_solo(generator, &mut row, preempt, burst);
        let produced = row.generated.len().saturating_sub(before);
        match outcome {
            Ok(()) if row.finish.is_some() => {
                self.finish_row(row, slots, Self::in_flight(rows) + extra_in_flight);
            }
            Ok(()) => rows.push(row),
            Err(error) => {
                let fault = self.ctx.fault();
                self.fail_row(row, slots, fault.as_deref(), &error);
            }
        }
        produced
    }

    fn try_solo(
        &mut self,
        generator: &Generator,
        row: &mut Row<'_, M>,
        preempt: Cue<'_>,
        burst: Option<usize>,
    ) -> Result<()> {
        let Engine { ctx, model, scratch, shutdown, drafts, batch_verify, .. } = self;
        // When a lone GPU-batched row can be preempted by an arriving request,
        // give it a `SpeculationTurn` so yielding finishes its verified block
        // cleanly and preserves its in-flight draft proposals for the joined
        // batch instead of discarding them.
        if preempt.possible()
            && *drafts > 0
            && batch_verify.enabled
            && model.supports_speculation_turns()
            && !row.constrained()
        {
            row.turn.get_or_insert_with(Box::default);
        }
        model.move_sampler_counts(
            ctx,
            scratch,
            CountsSlot::Batch(row.slot),
            CountsSlot::Engine,
        )?;
        let before = row.generated.len();
        let mut emitted = 0usize;
        let mut stop = SoloStop::default();
        let resumed = {
            let Row {
                req:
                    Admitted {
                        p,
                        parser,
                        out,
                        session,
                        decode_checkpoints,
                        thinking,
                        constraint,
                        ..
                    },
                sink,
                generated,
                ..
            } = row;
            let options = GenerateOptions {
                max_tokens: p.max_tokens,
                sampling: &p.sampling,
                stop_tokens: &[],
                ignore_eos: p.ignore_eos,
                drafts: *drafts,
                thinking: thinking.as_ref(),
                constraint: constraint.as_ref(),
            };
            let turn = row.turn.as_deref();
            let mut on_token = |token: u32| -> Result<bool> {
                out.drew();
                emitted += 1;
                let events = parser.push(token)?;
                out.deliver(events, sink);
                let terminal = sink.cancelled() || parser.stopped || shutdown.cancel();
                let burst_done = burst.is_some_and(|limit| emitted >= limit);
                let waiting = burst_done || preempt.now();
                let keep_going = stop.observe(terminal, waiting);
                if let Some(turn) = turn
                    && stop.yielded_only()
                {
                    turn.yield_after_step();
                    return Ok(true);
                }
                Ok(keep_going)
            };
            generator.resume_turn(
                ctx,
                model,
                &mut session.state,
                scratch,
                generated,
                Some(&p.prompt),
                &options,
                Some(decode_checkpoints as &mut dyn DecodeCheckpointer<M::State>),
                turn,
                &mut on_token,
            )?
        };
        row.drafted += resumed.drafted;
        row.accepted += resumed.accepted;
        row.stats.solo_tokens += row.generated.len() - before;
        if stop.yielded_only() && resumed.finish == FinishReason::Callback {
            if burst.is_none() {
                row.stats.preemptions += 1;
            }
            match resumed.parked_draw {
                // The parked step fed the last draw and drew the next one:
                // that is the row's next draw, as the loop would have used it.
                // A thinking control may act on it: what it inserts is fed
                // here, where the state is at rest.
                Some(token) => {
                    row.take_draw(token, generator, shutdown.cancel())?;
                    row.feed_inserted(ctx, model, scratch)?;
                }
                None if row.generated.len() >= row.req.p.max_tokens => {
                    row.finish = Some(FinishReason::Length)
                }
                None => {}
            }
            if row.finish.is_none() {
                // Anchor any preserved solo-turn draft to the exact post-yield
                // `(pos, last_token)` so a joining request can consume it in
                // packed verify without re-drafting, while stale state clears
                // it automatically.
                if burst.is_none()
                    && let Some(turn) = row.turn.take()
                    && let Some(&last) = row.generated.last()
                {
                    let (proposals, from_copy) = turn.into_proposals_with_copy();
                    row.pending_draft = verify::PendingDraft::new(
                        row.req.session.state.pos(),
                        last,
                        proposals,
                        from_copy,
                    );
                }
                model.move_sampler_counts(
                    ctx,
                    scratch,
                    CountsSlot::Engine,
                    CountsSlot::Batch(row.slot),
                )?;
            }
        } else {
            row.finish = Some(resumed.finish);
        }
        Ok(())
    }

    /// A stretch of batched steps over `rows` (see [`Self::try_stretch`]),
    /// then the rows that finished are answered. Returns the steps it ran.
    /// `extra_in_flight` is the session of a request being admitted, which
    /// the store must count when a finished row is released. A failed step
    /// fails every row in it.
    fn step_rows<'g>(
        &mut self,
        generator: &'g Generator,
        rows: &mut Vec<Row<'g, M>>,
        slots: &mut Slots,
        extra_in_flight: usize,
        max_steps: usize,
        admission: &dyn Fn() -> bool,
    ) -> usize {
        if rows.is_empty() {
            return 0;
        }
        let steps = match self.try_stretch(generator, rows, max_steps, admission) {
            Ok(steps) => steps,
            Err(error) => {
                // A parked step dropped on the error path released itself;
                // this clears the model's record of it.
                let _ = self.model.release_parked(&self.scratch);
                let fault = self.ctx.fault();
                for row in rows.drain(..) {
                    self.fail_row(row, slots, fault.as_deref(), &error);
                }
                return 0;
            }
        };
        let mut i = 0;
        while i < rows.len() {
            if rows[i].finish.is_some() {
                let row = rows.swap_remove(i);
                let others = Self::in_flight(rows) + extra_in_flight;
                self.finish_row(row, slots, others);
            } else {
                i += 1;
            }
        }
        steps
    }

    /// Batched steps over `rows` until `max_steps` ran (at least one), a
    /// row finished, or `admission` says a waiting job could be admitted;
    /// returns the steps run. Between two steps of the stretch the next one
    /// is committed parked behind the current one when [`park_next`] allows
    /// it, and released once the current one's draws are taken. Whatever
    /// else needs the GPU, the batched scratch or the rows' states (an
    /// admission's prefill, a cache growth, a decode checkpoint, a finished
    /// row's answer, the single-session loop) runs only once the stretch
    /// returned, and it returns with nothing in flight: a step parked when a
    /// row finished is drained first, as an ordinary step for the rows that
    /// go on (the finished row's draw from it is dropped; it fed the row's
    /// final token, as the single-session loop's parked step does).
    fn try_stretch(
        &mut self,
        generator: &Generator,
        rows: &mut [Row<'_, M>],
        max_steps: usize,
        admission: &dyn Fn() -> bool,
    ) -> Result<usize> {
        let neural_active = self.neural_batch_verify_active();
        // A verify pass checks every row's proposals under one mask per row
        // at most: with a constrained row in the batch, all step plainly.
        let total = if self.batch_verify.enabled
            && rows.len() >= 2
            && !rows.iter().any(Row::constrained)
        {
            self.model.max_verify_batch_rows(&self.scratch)
        } else {
            0
        };
        let members: Vec<_> = rows.iter().map(|r| r.seq).collect();
        let mut steps = 0;
        let mut pace = verify::Pace::default();
        loop {
            // A growing KV prefix can reduce attention parallelism even
            // without changing the number of activation rows.
            let limit = if total > rows.len() {
                let pos =
                    rows.iter().map(|r| r.req.session.state.pos()).max().unwrap_or(0);
                total.min(
                    self.model.verify_rows_at(&self.scratch, pos.saturating_add(total)),
                )
            } else {
                0
            };
            let packed = limit > rows.len();
            let left = max_steps - steps;
            // Preserve a pending turn's or joined row's draft proposals on the
            // first pass. The neural mode requests drafting even without suffix
            // matches.
            let reference = pace.needs_reference()
                && left >= 4
                && !neural_active
                && rows.iter().all(|row| !row.has_preserved_draft());
            let verified = if packed && !reference && pace.cooldown == 0 {
                self.packed_step(generator, rows, &members, limit, left, &mut pace)?
            } else {
                0
            };
            if verified == 0 {
                let resting = pace.cooldown > 0;
                let start = Instant::now();
                let ran = self.plain_chain(
                    generator,
                    rows,
                    &members,
                    if resting { left.min(pace.cooldown) } else { left },
                    admission,
                    packed && !resting,
                )?;
                if packed {
                    pace.plain(ran, rows.len(), start.elapsed().as_secs_f64());
                }
                steps += ran;
            } else {
                steps += verified;
            }
            if steps >= max_steps
                || admission()
                || rows.iter().any(|r| r.finish.is_some())
            {
                return Ok(steps);
            }
        }
    }

    /// Return to the verifier only after draining all queued work. Pending
    /// passes borrow the GPU context and may still read the shared scratch.
    fn plain_chain(
        &mut self,
        generator: &Generator,
        rows: &mut [Row<'_, M>],
        members: &[u64],
        max_steps: usize,
        admission: &dyn Fn() -> bool,
        packed: bool,
    ) -> Result<usize> {
        let Engine { ctx, model, scratch, shutdown, batch_verify, .. } = self;
        let parking = model.supports_rows_parking();
        let mut steps = 0;
        let mut parked: Option<RowsInFlight<'_>> = None;
        loop {
            let current = match parked.take() {
                Some(mut step) => {
                    model.release_rows(scratch, &mut step, &mut batch_of(rows, 0))?;
                    step
                }
                None => {
                    // Arm constrained rows first; a row whose mask cannot be
                    // loaded is isolated into `row.broken` and finished alone
                    // by `step_rows` without failing co-batched rows.
                    let mut all_armed = true;
                    for row in rows.iter_mut() {
                        if !row.arm(scratch) {
                            all_armed = false;
                        }
                    }
                    if !all_armed {
                        return Ok(steps);
                    }
                    // The GPU is idle between steps: a row at its capacity
                    // grows here.
                    for row in rows.iter_mut() {
                        let state = &mut row.req.session.state;
                        if state.pos() >= state.capacity() {
                            state.ensure_capacity(ctx, state.pos() + 1)?;
                        }
                    }
                    model.commit_rows(ctx, scratch, &mut batch_of(rows, 0), false)?
                }
            };
            steps += 1;
            if parking {
                let ahead: Vec<RowAhead> = rows
                    .iter_mut()
                    .map(|row| {
                        let state = &row.req.session.state;
                        let pos = state.pos();
                        RowAhead {
                            pos,
                            capacity: state.capacity(),
                            checkpoint_due: row.req.decode_checkpoints.due(pos),
                            ending: row.generated.len() + 1 >= row.req.p.max_tokens
                                || row.sink.cancelled(),
                            may_insert: row.may_insert(),
                            constrained: row.constrained(),
                        }
                    })
                    .collect();
                if park_next(&ahead, steps < max_steps, admission(), shutdown.cancel())
                    && !(packed
                        && steps.is_multiple_of(4)
                        && Self::predicts_run(*batch_verify, rows))
                {
                    parked = Some(model.park_rows(
                        ctx,
                        scratch,
                        &mut batch_of(rows, 1),
                        &current,
                        false,
                    )?);
                }
            }
            let (draws, _) = model.finish_rows(scratch, current)?;
            for row in rows.iter_mut() {
                row.turn = None;
            }
            take_draws(rows, &draws, members, generator, shutdown.cancel())?;
            if packed {
                for row in rows.iter_mut() {
                    if let Some(h) = &mut row.history {
                        h.plain_step();
                    }
                }
            }
            let finished = rows.iter().any(|r| r.finish.is_some());
            // A row whose thinking control inserted tokens holds them unfed:
            // the stretch ends here and they are fed at rest, before the
            // row's next step. Nothing is parked then (`park_next`).
            let inserted = rows.iter().any(|r| r.inserted);
            ensure!(
                !(inserted && parked.is_some()),
                "a thinking control inserted tokens with a batched step parked"
            );
            match parked.take() {
                // Parked: nothing was due where this step left the rows, and
                // the parked step is the next one.
                Some(step) if !finished => parked = Some(step),
                Some(mut step) => {
                    // A row finished on this step's draw: drain. The parked
                    // step feeds every row's last draw, the finished rows'
                    // final ones included.
                    model.release_rows(scratch, &mut step, &mut batch_of(rows, 0))?;
                    let (draws, _) = model.finish_rows(scratch, step)?;
                    steps += 1;
                    ensure!(
                        draws.len() == rows.len(),
                        "a batched step of {} rows drew {} tokens",
                        rows.len(),
                        draws.len()
                    );
                    let cancel = shutdown.cancel();
                    for (row, token) in rows.iter_mut().zip(draws) {
                        if row.finish.is_none() {
                            row.stats.record_step(row.seq, members);
                            row.take_draw(token, generator, cancel)?;
                        }
                    }
                    // The drained step's draws were not foreseen: a control
                    // may have acted on one. Nothing is in flight now.
                    feed_inserted_rows(ctx, model, scratch, rows)?;
                    take_due_checkpoints(ctx, rows)?;
                    return Ok(steps);
                }
                None => {
                    feed_inserted_rows(ctx, model, scratch, rows)?;
                    take_due_checkpoints(ctx, rows)?;
                    if packed
                        || finished
                        || inserted
                        || steps >= max_steps
                        || admission()
                    {
                        return Ok(steps);
                    }
                }
            }
        }
    }

    /// Drops a failed row's session (its state is not trustworthy) and
    /// answers it with the error.
    fn fail_row(
        &mut self,
        row: Row<'_, M>,
        slots: &mut Slots,
        fault: Option<&str>,
        error: &anyhow::Error,
    ) {
        let Row { sink, req, slot, in_flight, .. } = row;
        slots.give(slot);
        self.close(sink, in_flight, req.p.stream, Ending::FailedUnder(error, fault));
    }

    /// Runs up to `max_steps` drained decode steps across `rows` during a
    /// prefill interleave or pre-admission debt repayment, answering any row
    /// that finishes meanwhile. Returns the number of steps run.
    fn run_interleaved_decode<'g>(
        &mut self,
        generator: &'g Generator,
        rows: &mut Vec<Row<'g, M>>,
        slots: &mut Slots,
        extra_in_flight: usize,
        max_steps: usize,
    ) -> usize {
        let mut steps = 0;
        while steps < max_steps && self.ctx.fault().is_none() {
            let left = max_steps - steps;
            let ran = match self.schedule.next(rows.len(), false, true) {
                Next::Done => break,
                Next::Turn => self.run_solo(
                    generator,
                    rows,
                    slots,
                    Cue::default(),
                    Some(left),
                    extra_in_flight,
                ),
                Next::Step => self.step_rows(
                    generator,
                    rows,
                    slots,
                    extra_in_flight,
                    left,
                    &|| false,
                ),
                Next::Solo { .. } => break,
            };
            if ran == 0 {
                break;
            }
            steps += ran;
        }
        steps
    }

    // --- admission ----------------------------------------------------------

    /// Starts `job`: its admission (everything before the decode, with the
    /// prefill interleaved with decode steps of `rows`), then its first
    /// draw. The request becomes a row, or is answered here when it ends
    /// before its decode (cancelled, failed, or finished by its first draw).
    fn start_row<'g>(
        &mut self,
        job: Job,
        seq: u64,
        generator: &'g Generator,
        rows: &mut Vec<Row<'g, M>>,
        slots: &mut Slots,
        prefill_scheduler: &mut PrefillBudgetScheduler,
    ) {
        let Opened { p, mut sink, in_flight, queued } = self.open(job);
        let stream = p.stream;
        if sink.cancelled() {
            self.close(sink, in_flight, stream, Ending::Answered);
            return;
        }
        let mut interleaved = Interleaved {
            generator,
            rows,
            slots,
            scheduler: prefill_scheduler,
            stats: BatchStats::default(),
        };
        let admitted = self.admit(
            p,
            &mut sink,
            queued,
            in_flight.pinned(),
            generator,
            &mut interleaved,
        );
        let Interleaved { stats, .. } = interleaved;
        let mut req = match admitted {
            Ok(Some(req)) => req,
            // Answered: its prefill was stopped (see `Engine::admit`).
            Ok(None) => {
                self.close(sink, in_flight, stream, Ending::Answered);
                return;
            }
            Err(error) => {
                self.close(sink, in_flight, stream, Ending::Failed(&error));
                return;
            }
        };
        // The first draw (`Generator::generate`'s start), into the engine's
        // sampler, whose counts it resets; the row then takes a slot and the
        // counts go with it. A failed request's session is dropped before
        // its answer, as everywhere.
        let n = req.facts.n;
        let decode_started = Instant::now();
        let drawn = generator
            .begin(
                &self.ctx,
                &self.model,
                &mut req.session.state,
                &mut self.scratch,
                &req.p.prompt[n - 1..],
                &req.p.sampling,
                req.constraint.as_ref(),
            )
            .and_then(|first| {
                let slot = slots.take().ok_or_else(|| {
                    anyhow::anyhow!("no free batch slot for an admitted request")
                })?;
                Ok((first, slot))
            });
        let (first, slot) = match drawn {
            Ok(drawn) => drawn,
            Err(error) => {
                drop(req);
                self.close(sink, in_flight, stream, Ending::Failed(&error));
                return;
            }
        };
        let speculates = self.schedule.rr_reserve.is_some()
            && self.drafts > 0
            && self.model.max_drafts() > 0
            && req.constraint.is_none();
        let mut row = Row {
            seq,
            req,
            sink,
            in_flight,
            generated: Vec::with_capacity(256),
            slot,
            history: None,
            pending_draft: None,
            turn: speculates.then(Box::default),
            reserve: self.schedule.rr_reserve.unwrap_or(0),
            decode_started,
            drafted: 0,
            accepted: 0,
            stats,
            finish: None,
            inserted: false,
            broken: None,
        };
        // The first draw may be where thinking ends (see
        // `Generator::generate_checkpointed`): what is inserted is fed here.
        let mut taken =
            row.take_draw(first, generator, self.shutdown.cancel()).and_then(|()| {
                row.feed_inserted(&self.ctx, &self.model, &mut self.scratch)
            });
        if taken.is_ok() && row.finish.is_none() {
            taken = self.model.move_sampler_counts(
                &self.ctx,
                &mut self.scratch,
                CountsSlot::Engine,
                CountsSlot::Batch(slot),
            );
        }
        if let Err(error) = taken {
            slots.give(slot);
            let Row { req, sink, in_flight, .. } = row;
            drop(req);
            self.close(sink, in_flight, stream, Ending::Failed(&error));
            return;
        }
        match row.finish {
            Some(_) => {
                let others = Self::in_flight(rows);
                self.finish_row(row, slots, others);
            }
            None => rows.push(row),
        }
    }

    // --- the answer -----------------------------------------------------------

    /// Answers a row that finished ([`Engine::answer`]) and closes it.
    /// `in_flight_others` are the bytes of the sessions other requests
    /// still hold.
    fn finish_row(
        &mut self,
        mut row: Row<'_, M>,
        slots: &mut Slots,
        in_flight_others: usize,
    ) {
        if let Some(error) = row.broken.take() {
            self.fail_row(row, slots, None, &error);
            return;
        }
        let Row {
            req,
            mut sink,
            in_flight,
            generated,
            slot,
            decode_started,
            drafted,
            accepted,
            stats,
            finish,
            ..
        } = row;
        slots.give(slot);
        let stream = req.p.stream;
        let decoded = Decoded {
            tokens: &generated,
            finish: finish.unwrap_or(FinishReason::Callback),
            drafted,
            accepted,
            started: decode_started,
            batch: Some(&stats),
        };
        let result = self.answer(req, &mut sink, decoded, in_flight_others);
        let ending = match &result {
            Ok(()) => Ending::Answered,
            Err(error) => Ending::Failed(error),
        };
        self.close(sink, in_flight, stream, ending);
    }
}

#[cfg(test)]
#[path = "../tests/unit/serve/batch.rs"]
mod tests;
