//! The session cache: token lineages with resumable positions under a byte
//! budget.
//!
//! A session owns one decode state (per-token caches valid up to `pos`) and a
//! few checkpoints of the recurrent part at earlier positions. A new prompt
//! resumes from the largest position that is both a checkpoint (or the live
//! end) and a common prefix of the session's tokens and the prompt, capped at
//! `prompt_len - 1` so at least one token is fed to produce logits.
//!
//! Checkpoints come from two places. Every request takes one at the end of
//! its prefill (`prompt_len - 1`, or the generation header a few tokens
//! before it where a follow-up renders the reply's opener anew,
//! `Session::set_answer_start`); a session keeps the newest few of those.
//! And a long generation takes **decode checkpoints** every so many tokens
//! ([`DecodeCheckpoints`]), because the next prompt can diverge inside it: a
//! client that sends the answer back as text gets it re-tokenized, and where
//! the model had sampled a non-canonical split the tokens differ from there
//! on. Without them such a prompt resumes at the end of the previous prompt
//! and prefills the whole answer again. Only the next request can diverge
//! there (the one after it re-sends the turn as rendered the first time), so
//! a session keeps the decode checkpoints of the request it ran last, a
//! bounded number thinned evenly, and drops older ones at its release.
//!
//! Extending the live end reuses the session in place. So does a resume
//! behind the live end that discards only what the session's latest request
//! generated (the resume lies at or past that request's prompt-end
//! checkpoint): the client re-sent the same conversation with the answer
//! tokenized differently (or its opener rendered anew), and the old tail is
//! never resumed again, so the session is
//! **cut back** to the
//! checkpoint (`Session::cut_back`) instead of copied. Anything else forks:
//! the per-token caches up to the resume position are copied into a fresh
//! state and the checkpoint restored, so the original lineage survives (a
//! parallel conversation sharing only the system prompt must not destroy a
//! long context). A disk hit never cuts back. Sessions are evicted
//! least-recently-used under the budget.
//!
//! Below the GPU tier sits an optional disk tier ([`DiskStore`]): sessions
//! evicted from GPU memory are written out (per-token caches plus their
//! checkpoints and a snapshot of the live end) and a later prompt that shares
//! a prefix reads them back instead of recomputing it. A disk hit at the live
//! end moves the session back to the GPU (the file copy is dropped); a hit at
//! an earlier checkpoint forks from the file and leaves it in place.
//!
//! The disk tier also holds **durable prefix entries**: a prefix that two
//! prompts shared (the `agreement`) but that no lineage could resume from,
//! because checkpoints sit at the end of served prompts and two agent runs
//! diverge before that. The engine materialises such a boundary once, as a
//! disk entry whose live end is the boundary, and every later prompt with the
//! same preamble resumes there. The boundary is the agreement snapped back to
//! where the last user message opened before it begins
//! ([`boundary_position`], [`last_user_turn`]): two tasks that start with the
//! same words agree a few tokens into the message, and an entry ending there
//! serves no prompt with another message. These entries live only on disk, never as
//! resident sessions or extra checkpoints: they are hit far more rarely than
//! the live conversation's cache and must not compete with it for the GPU
//! budget. A hit never consumes them.
//!
//! **Writing ahead.** An eviction that has to write its session first puts
//! that write on the request that needed the room, 0.5 to 1 s of time to
//! first token. So between requests, when the next evictions would need
//! writes, the store copies the least recently used sessions to the disk tier
//! on a background thread while they stay resident ([`SessionStore::write_ahead`]).
//! A session being written is parked: out of reach of every lookup, counted
//! in the budget, its buffers untouched, and its memory released only by a
//! later eviction, never by the write. Evicting a session whose copy is on
//! disk is then only a drop. A prompt that resumes a parked session cancels
//! the write and takes the session back (a partly written entry is never
//! indexed); an eviction that reaches it waits for the write to finish; one
//! that reaches a session without a copy writes it synchronously, as before.
//!
//! **Restoring beside running requests.** A restore from the disk tier can
//! read gigabytes, which nobody notices while nothing else runs
//! ([`SessionStore::acquire`] does it in place), but would stop every other
//! stream. The batch scheduler therefore reads such a session on a background
//! thread first: [`SessionStore::start_restore`] makes room, opens the files
//! and allocates the state, the thread fills it, and
//! [`SessionStore::finish_restore`] makes it an ordinary resident session,
//! which the request then acquires at its live end. Until then no lookup sees
//! it, and its bytes count as in flight. The entry stays on disk for the
//! whole read, so a client that leaves loses nothing.
//!
//! **Images** (`docs/architecture.md`, "The session cache"). An image is a run of
//! identical `<|image_pad|>` tokens, so two prompts with different
//! screenshots have identical tokens there. Tokens stay the identity, and
//! every lineage (a session, a disk entry, a durable entry) also carries its
//! image spans, each with the position, the length, the patch grid and a
//! digest of the preprocessed pixel rows. Wherever two lineages are matched
//! ([`shared_prefix`]), the token prefix they share is cut back to the start
//! of the first span one has that the other does not match exactly. A
//! text-only lineage has no spans and matches exactly as before.
//!
//! **Lineage ids** (docs/dashboard.md § 4.2). Every session carries a
//! [`Lineage`]: an id from the process's [`Lineages`] counter, given when the
//! session is created and kept while it is extended or cut back in place,
//! written to the disk tier with it and taken back when a prompt resumes the
//! entry at its live end, unless a session that still lives holds the same
//! id (resident, parked, or checked out by a request: the entry is then a
//! copy written ahead of it, and the restored session is a lineage of its
//! own). A fork (resident, from a disk entry's earlier checkpoint, or from a
//! durable entry) is a new lineage, and so is every durable prefix entry. The
//! id is for the dashboard only; nothing in the cache's decisions reads it.

use std::collections::VecDeque;
use std::fs::File;
use std::io::Read;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, ensure};
use serde::{Deserialize, Serialize};

use super::disk::{self, DiskStore, NewEntry, PREFIX_BLOCK_TOKENS, Reserved};
use super::transcript::{
    DivergenceKind, PrefixDivergence, RETOKENIZATION_BOUNDARY_SLACK, TokenDecoder,
    TurnMarkers, classify_prefix_divergence,
};
use lily::engine::{
    DecodeStateApi, LanguageModel, Segment, SnapshotApi, layout_len, new_state_to_fill,
    write_layout,
};
use lily::generate::DecodeCheckpointer;
use lily::metal::MetalContext;
use lily::qwen4exp::ImageSpan;

type SnapshotOf<M> =
    <<M as lily::engine::ModelState>::State as DecodeStateApi>::Snapshot;

/// Sessions shorter than this are not worth a round trip to disk.
const MIN_DISK_TOKENS: usize = 256;

/// Tokens of the best-agreeing lineage returned past the agreement, enough
/// for the divergence diagnostic to show a line of text.
const DIVERGENT_TAIL_TOKENS: usize = 16;

/// New sessions whose size sets the write-ahead headroom (the largest of
/// them): enough to follow what the client does now, few enough that one
/// odd request stops mattering soon.
const RECENT_NEW_SESSIONS: usize = 8;

/// A session's identity for the dashboard (see the module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lineage {
    pub id: u64,
    /// When the lineage was created, unix milliseconds.
    pub created_ms: u64,
}

/// Hands out lineage ids: one counter for the process, shared by every
/// session store the engine builds across reloads and raised above every id
/// in the disk tier when one is attached ([`SessionStore::with_disk`]).
///
/// It starts at the start time in unix milliseconds times 1000, so ids grow
/// across restarts even when the disk tier forgot the old ones (it was off,
/// emptied, or the process crashed before spilling), as long as a process
/// hands out fewer than 1000 ids per millisecond it ran, and the clock does
/// not go back. The ids stay below 2^53, exact as JSON numbers, until about
/// the year 2255.
#[derive(Debug)]
pub struct Lineages {
    next: AtomicU64,
}

impl Default for Lineages {
    fn default() -> Self {
        Self::starting_at(super::now_ms())
    }
}

impl Lineages {
    /// A counter seeded for a process started at `now_ms`.
    pub fn starting_at(now_ms: u64) -> Self {
        Self { next: AtomicU64::new(now_ms.saturating_mul(1000).max(1)) }
    }

    /// A new lineage, created now.
    pub fn next(&self) -> Lineage {
        Lineage {
            id: self.next.fetch_add(1, Ordering::Relaxed),
            created_ms: super::now_ms(),
        }
    }

    /// Makes every later id larger than `id`.
    pub fn raise_above(&self, id: u64) {
        self.next.fetch_max(id.saturating_add(1), Ordering::Relaxed);
    }
}

/// The lineage ids of the sessions requests hold checked out.
type CheckedOut = Arc<Mutex<Vec<u64>>>;

/// A checked-out session's place in [`CheckedOut`]: from its acquire until
/// its release, or until it is dropped (a request that failed), which is
/// what removes the id.
#[derive(Debug)]
struct Checkout {
    ids: CheckedOut,
    id: u64,
}

impl Checkout {
    fn new(ids: &CheckedOut, id: u64) -> Self {
        ids.lock().unwrap_or_else(|p| p.into_inner()).push(id);
        Self { ids: ids.clone(), id }
    }
}

impl Drop for Checkout {
    fn drop(&mut self) {
        let mut ids = self.ids.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(i) = ids.iter().position(|&id| id == self.id) {
            ids.swap_remove(i);
        }
    }
}

/// One cache entry as the dashboard lists it ([`SessionStore::entries_view`]):
/// numbers only, never the tokens.
#[derive(Clone, Debug, PartialEq)]
pub struct EntryView {
    /// `None` for a disk entry written before lineage ids existed.
    pub lineage: Option<Lineage>,
    /// In the disk tier rather than resident.
    pub on_disk: bool,
    pub durable: bool,
    pub tokens: usize,
    pub bytes: u64,
    /// Unix milliseconds of the last use: the release of the request that
    /// last held a resident session, the last store or hit of a disk entry.
    pub last_used_ms: u64,
}

/// One image of a lineage, as the caches identify it: where its
/// placeholders sit, what the tower was given (the grid) and what the pixel
/// rows were (a SHA-256 over the preprocessed rows and the grid). Two
/// lineages share an image only when all of it is equal.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CachedImage {
    /// Sequence index of the first `<|image_pad|>`.
    pub start: usize,
    /// Placeholders, `grid_h * grid_w / 4`.
    pub len: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    /// SHA-256 of the preprocessed f32 pixel rows followed by the grid.
    pub digest: [u8; 32],
}

impl CachedImage {
    pub fn new(span: ImageSpan, digest: [u8; 32]) -> Self {
        Self {
            start: span.start,
            len: span.len,
            grid_h: span.grid_h,
            grid_w: span.grid_w,
            digest,
        }
    }

    /// Sequence index one past the last placeholder.
    pub fn end(&self) -> usize {
        self.start + self.len
    }

    pub fn span(&self) -> ImageSpan {
        ImageSpan {
            start: self.start,
            len: self.len,
            grid_h: self.grid_h,
            grid_w: self.grid_w,
        }
    }
}

/// The spans of `images` that lie entirely within the first `n` tokens.
pub fn images_within(images: &[CachedImage], n: usize) -> Vec<CachedImage> {
    images.iter().filter(|i| i.end() <= n).cloned().collect()
}

/// How many leading tokens two lineages share, images included: the token
/// prefix they have in common, cut back to the start of the first span in
/// either that the other does not match exactly (same start, length, grid
/// and digest), so a placeholder run is only ever shared between requests
/// carrying the same preprocessed image. Text-only lineages share their
/// token prefix, as before images existed.
pub fn shared_prefix(
    tokens_a: &[u32],
    images_a: &[CachedImage],
    tokens_b: &[u32],
    images_b: &[CachedImage],
) -> usize {
    let mut shared = common_prefix_len(tokens_a, tokens_b);
    for (mine, theirs) in [(images_a, images_b), (images_b, images_a)] {
        for image in mine {
            if image.start < shared && !theirs.contains(image) {
                shared = image.start;
            }
        }
    }
    shared
}

/// How far `prompt` (with `images`) agrees with the closest of `lineages`:
/// the longest [`shared_prefix`] with any of them, capped at
/// `prompt.len() - 1` like every resume position (the last prompt token is
/// always fed). Also returns up to [`DIVERGENT_TAIL_TOKENS`] of that
/// lineage's tokens from the agreement on, which is what the prompt would
/// have had to continue with to keep matching; empty when nothing agrees.
pub fn agreement<'a>(
    prompt: &[u32],
    images: &[CachedImage],
    lineages: impl IntoIterator<Item = (&'a [u32], &'a [CachedImage])>,
) -> (usize, Vec<u32>) {
    let cap = prompt.len().saturating_sub(1);
    let mut best: Option<(usize, &[u32])> = None;
    for (tokens, lineage_images) in lineages {
        let lcp = shared_prefix(tokens, lineage_images, prompt, images).min(cap);
        if lcp > 0 && best.is_none_or(|(b, _)| lcp > b) {
            best = Some((lcp, tokens));
        }
    }
    match best {
        Some((lcp, tokens)) => {
            (lcp, tokens[lcp..tokens.len().min(lcp + DIVERGENT_TAIL_TOKENS)].to_vec())
        }
        None => (0, Vec::new()),
    }
}

/// Where a durable prefix entry should be materialised for a prompt that
/// agreed with a cached lineage for `agreement` tokens but resumed at
/// `reused`: the agreement itself when it reaches at least `min_tokens`
/// beyond where the run resumed (0 turns the feature off) and leaves at least
/// one token to feed. Two real prompts shared that prefix, so a third is
/// likely. Measuring from the resume position keeps ordinary forks inside one
/// conversation out of the disk tier: a turn that resumes at the previous
/// request's end and diverges a few hundred tokens later (a regenerated
/// answer, a re-tokenized message) has nothing a later run would reuse.
/// Nor does a resume that cut its session back in place (`cut_back`): the
/// agreement then lies inside the turn the prompt re-sent, however far past
/// the resume position, and that text is in the session's lineage again.
///
/// `user_turn` is where the content of the last user turn that opens at or
/// before the agreement begins ([`last_user_turn`]). The boundary snaps back
/// to it when it still lies at least `min_tokens` beyond the resume
/// position; otherwise it stays at the agreement. Two runs whose tasks
/// happen to start with the same words agree a few tokens into the user
/// message, and an entry ending there resumes nothing for a third prompt
/// with a different message; one ending where the message begins serves
/// every prompt behind the same preamble. A snapped boundary is earlier than
/// the agreement, so it is still a prefix both prompts share images
/// included, and it is never inside an image span: the token before it is
/// the opener's newline, not a placeholder.
pub fn boundary_position(
    agreement: usize,
    reused: usize,
    prompt_len: usize,
    min_tokens: usize,
    cut_back: bool,
    user_turn: Option<usize>,
) -> Option<usize> {
    let worth_it =
        min_tokens > 0 && !cut_back && agreement.saturating_sub(reused) >= min_tokens;
    if !(worth_it && agreement <= prompt_len.checked_sub(1)?) {
        return None;
    }
    Some(
        user_turn
            .filter(|&p| p <= agreement && p.saturating_sub(reused) >= min_tokens)
            .unwrap_or(agreement),
    )
}

/// Where the content of the last user turn opened within `tokens` begins:
/// the position right after the last complete occurrence of `opener` (the
/// template's `<|im_start|>user\n` as the prompt tokenizes it). `None` when
/// there is none, or `opener` is empty.
pub fn last_user_turn(tokens: &[u32], opener: &[u32]) -> Option<usize> {
    if opener.is_empty() || tokens.len() < opener.len() {
        return None;
    }
    (opener.len()..=tokens.len())
        .rev()
        .find(|&end| tokens[end - opener.len()..end] == *opener)
}

/// The best position to resume `prompt` from given a lineage's tokens,
/// images and resumable positions: the live end when the lineage is a
/// strict prefix of the prompt (and `live_end` is resumable), else the
/// latest resumable position within the [`shared_prefix`]. Never
/// `>= prompt.len()`.
fn resume_position(
    tokens: &[u32],
    images: &[CachedImage],
    checkpoints: &[usize],
    live_end: bool,
    prompt: &[u32],
    prompt_images: &[CachedImage],
) -> Option<usize> {
    let lcp = shared_prefix(tokens, images, prompt, prompt_images);
    let limit = lcp.min(prompt.len().checked_sub(1)?);
    if tokens.len() <= limit {
        if live_end {
            return (!tokens.is_empty()).then_some(tokens.len());
        }
        return checkpoints.iter().rev().copied().find(|&p| p > 0 && p <= limit);
    }
    checkpoints.iter().rev().copied().find(|&p| p > 0 && p <= limit)
}

/// One recurrent-state checkpoint of a session.
struct Checkpoint<S> {
    snapshot: Arc<S>,
    /// Taken during a generation ([`DecodeCheckpoints`]) rather than at the
    /// end of a prefill; the two kinds are capped separately.
    decode: bool,
}

impl<S> Clone for Checkpoint<S> {
    fn clone(&self) -> Self {
        Self { snapshot: self.snapshot.clone(), decode: self.decode }
    }
}

impl<S: SnapshotApi> Checkpoint<S> {
    fn pos(&self) -> usize {
        self.snapshot.pos()
    }

    fn bytes(&self) -> usize {
        self.snapshot.bytes()
    }
}

/// Drops the oldest checkpoints of one kind (`decode` or not) until at most
/// `max` of that kind remain; the other kind is left alone.
fn keep_newest<S>(checkpoints: &mut Vec<Checkpoint<S>>, decode: bool, max: usize) {
    let mut excess =
        checkpoints.iter().filter(|c| c.decode == decode).count().saturating_sub(max);
    checkpoints.retain(|c| {
        let drop = excess > 0 && c.decode == decode;
        if drop {
            excess -= 1;
        }
        !drop
    });
}

/// Snaps a token position down to the nearest [`PREFIX_BLOCK_TOKENS`] (64-token)
/// prefix block boundary.
pub fn snap_to_prefix_block(pos: usize) -> usize {
    pos - (pos % PREFIX_BLOCK_TOKENS)
}

/// The most decode checkpoints a generation holds at once over its first
/// `tokens` draws, with a checkpoint every `interval` tokens (0: none) and
/// at most `max` held ([`DecodeCheckpoints`]). After draw `j` the state is
/// at `start + j`, so they fall at `start + interval`, `start + 2 * interval`
/// and so on: `tokens / interval` of them, the one exactly at the window's
/// end included (taken there when the generation goes on). Thinning never
/// lets more than `max` be held, and halves what is held when it runs, so
/// the peak is the smaller of the two.
pub fn decode_checkpoints_within(interval: usize, max: usize, tokens: usize) -> usize {
    match interval {
        0 => 0,
        i => (tokens / i).min(max),
    }
}

/// The decode checkpoints of one generation: a snapshot of the recurrent
/// state every `interval` tokens, counted from the checkpoint that ended the
/// prefill, each taken where the decode loop is at rest
/// ([`DecodeCheckpointer`]). At most `max` are held. When one more is due
/// with all of them held, every other one goes (the oldest first) and the
/// interval doubles, so a long generation keeps evenly spaced resume points
/// and never more snapshots: with an interval of 2 048 and four held, an
/// 8 000-token answer has one every 2 048 tokens, a 16 000-token one every
/// 4 096.
pub struct DecodeCheckpoints<S: DecodeStateApi> {
    /// Tokens between two checkpoints (0: none are taken).
    stride: usize,
    max: usize,
    /// The position the first interval counts from.
    start: usize,
    /// Ascending by position.
    snapshots: Vec<S::Snapshot>,
    /// Snapshots taken, the ones thinned out since included.
    taken: usize,
    secs: f64,
}

impl<S: DecodeStateApi> DecodeCheckpoints<S> {
    /// Checkpoints every `interval` tokens past `start` (0: none), at most
    /// `max` of them held.
    pub fn new(interval: usize, max: usize, start: usize) -> Self {
        Self {
            stride: interval,
            max,
            start,
            snapshots: Vec::new(),
            taken: 0,
            secs: 0.0,
        }
    }

    /// Fine-grained prefix-block decode checkpoints starting at
    /// [`PREFIX_BLOCK_TOKENS`] (64 tokens) past `start` and thinning by
    /// powers of two up to at most `max` snapshots. Gives 64-token resume
    /// granularity for normal-length assistant replies with zero extra RAM.
    pub fn with_prefix_blocks(max: usize, start: usize) -> Self {
        Self::new(PREFIX_BLOCK_TOKENS, max, start)
    }

    /// Where the next checkpoint is due.
    fn next_at(&self) -> usize {
        self.snapshots
            .last()
            .map_or(self.start, |s| s.pos())
            .saturating_add(self.stride)
    }

    /// Look ahead without thinning a live checkpoint set on the strength
    /// of predictions which may all be rejected.
    pub(super) fn until_checkpoint(&self, pos: usize) -> usize {
        if self.stride == 0 || self.max == 0 {
            usize::MAX
        } else {
            self.next_at().saturating_sub(pos)
        }
    }

    /// Drops every other snapshot, the oldest first, and doubles the interval.
    fn thin(&mut self) {
        let mut index = 0usize;
        self.snapshots.retain(|_| {
            index += 1;
            index.is_multiple_of(2)
        });
        self.stride = self.stride.saturating_mul(2);
    }

    /// The positions held, ascending.
    pub fn positions(&self) -> Vec<usize> {
        self.snapshots.iter().map(|s| s.pos()).collect()
    }

    /// Snapshots taken over the generation, thinned ones included.
    pub fn taken(&self) -> usize {
        self.taken
    }

    /// Wall time spent taking them.
    pub fn secs(&self) -> f64 {
        self.secs
    }

    /// GPU bytes of the snapshots held: they join the session (and
    /// [`Session::bytes`]) only when the request is answered, so whoever
    /// counts a running request's memory adds them.
    pub fn bytes(&self) -> usize {
        self.snapshots.iter().map(SnapshotApi::bytes).sum()
    }

    /// The snapshots held, for [`Session::add_decode_checkpoints`].
    pub fn into_snapshots(self) -> Vec<S::Snapshot> {
        self.snapshots
    }
}

impl<S: DecodeStateApi> DecodeCheckpointer<S> for DecodeCheckpoints<S> {
    fn due(&mut self, pos: usize) -> bool {
        if self.stride == 0 || self.max == 0 || pos < self.next_at() {
            return false;
        }
        // Thinning moves the next position out, possibly past `pos`; asked
        // again for the same `pos`, nothing is held in excess any more and
        // the answer is the same.
        if self.snapshots.len() >= self.max {
            self.thin();
        }
        pos >= self.next_at()
    }

    fn take(&mut self, ctx: &MetalContext, state: &S) -> Result<()> {
        let started = Instant::now();
        let snapshot = state.snapshot(ctx)?;
        self.secs += started.elapsed().as_secs_f64();
        self.taken += 1;
        let pos = snapshot.pos();
        ensure!(
            pos == state.pos() && self.snapshots.last().is_none_or(|s| s.pos() < pos),
            "decode checkpoint at {pos} with the state at {} after {:?}",
            state.pos(),
            self.positions()
        );
        self.snapshots.push(snapshot);
        Ok(())
    }
}

pub struct Session<M: LanguageModel> {
    /// Tokens fed into `state`; `state.pos() == tokens.len()` when at rest.
    pub tokens: Vec<u32>,
    /// The images among `tokens`, in order; every span ends within them.
    pub images: Vec<CachedImage>,
    pub state: M::State,
    /// Recurrent-state checkpoints, ascending by position, all `<= tokens.len()`.
    checkpoints: Vec<Checkpoint<SnapshotOf<M>>>,
    /// Where the request that last held the session began appending: the
    /// position it resumed at. Everything past it is that request's prompt
    /// extension and the tokens it generated.
    request_start: usize,
    /// Where the latest request's answer began: its prompt-end checkpoint
    /// (the prompt minus the token the generator feeds, or the generation
    /// header before it, [`Self::set_answer_start`]). Everything past it is
    /// what the model generated, and the header a follow-up renders anew:
    /// the only part a client re-sends differently; a prompt that resumes at
    /// or after it cuts back.
    answer_start: usize,
    /// The latest request's prompt length.
    prompt_end: usize,
    cache_key: Option<String>,
    last_used: u64,
    /// What the disk tier holds of this session as it is now.
    disk: DiskCopy,
    /// Created by the request that holds it (not an extension of a resident
    /// session), so its size at release counts toward the headroom.
    born: bool,
    pub lineage: Lineage,
    /// Unix milliseconds of the last release (the creation until then).
    last_used_ms: u64,
    /// Set while a request holds the session (see [`Checkout`]).
    checkout: Option<Checkout>,
    /// Set from [`SessionStore::finish_restore`] until a request takes it.
    restored: Option<Restored>,
}

/// What reading a session back ahead of its request cost, for that request
/// to report.
struct Restored {
    took: Duration,
    /// Read from an earlier checkpoint or a durable entry.
    forked: bool,
    evictions: Evictions,
}

/// Whether a resident session's current contents are on disk already.
#[derive(Clone, Debug, PartialEq, Eq)]
enum DiskCopy {
    /// No: evicting it means writing it.
    None,
    /// Written ahead as this disk entry, which the tier may have deleted
    /// since (budget, age): checked before it is relied on.
    Written(String),
    /// A speculative write ahead found the volume short of space and left
    /// older disk entries alone, or found the daily write budget used up: do
    /// not write it ahead again while idle, but still try to spill it if it
    /// is evicted for real.
    Deferred,
    /// The tier refused it (too big for the budget, write failed, or a real
    /// spill could not fit the volume): evicting it drops it rather than
    /// writing it again.
    Refused,
}

impl<M: LanguageModel> Session<M> {
    fn new(state: M::State, lineage: Lineage) -> Self {
        Self {
            tokens: Vec::new(),
            images: Vec::new(),
            state,
            checkpoints: Vec::new(),
            request_start: 0,
            answer_start: 0,
            prompt_end: 0,
            cache_key: None,
            last_used: 0,
            disk: DiskCopy::None,
            born: true,
            lineage,
            last_used_ms: lineage.created_ms,
            checkout: None,
            restored: None,
        }
    }

    /// Records a checkpoint of the state's current position. Duplicates by
    /// position are dropped.
    pub fn add_checkpoint(&mut self, snapshot: SnapshotOf<M>) {
        self.insert_checkpoint(Checkpoint {
            snapshot: Arc::new(snapshot),
            decode: false,
        });
    }

    /// Records the decode checkpoints a generation took
    /// ([`DecodeCheckpoints::into_snapshots`]), once `tokens` holds what the
    /// state was fed. Each must lie within the tokens and after every span
    /// of `images` (the prompt's: generated tokens are text), so it is
    /// resumable like a prefill's checkpoint.
    pub fn add_decode_checkpoints(
        &mut self,
        snapshots: Vec<SnapshotOf<M>>,
        images: &[CachedImage],
    ) -> Result<()> {
        for snapshot in snapshots {
            let pos = snapshot.pos();
            ensure!(
                pos <= self.tokens.len() && pos <= self.state.pos(),
                "a decode checkpoint at {pos} lies past the {} tokens fed",
                self.tokens.len()
            );
            ensure!(
                images.iter().all(|i| i.end() <= pos),
                "a decode checkpoint at {pos} lies inside an image"
            );
            self.insert_checkpoint(Checkpoint {
                snapshot: Arc::new(snapshot),
                decode: true,
            });
        }
        Ok(())
    }

    /// Before a request takes its prompt-end checkpoint at `pos` (the
    /// state's position, or the generation header behind it, see
    /// [`Self::set_answer_start`]): drops now what the request's release
    /// would drop, so that the new snapshot never sits beside one more than
    /// the store keeps. That is every decode checkpoint at or before where
    /// the request began (all the earlier turns' ones; the release keeps
    /// only the request's own), and the oldest prompt-end checkpoints beyond
    /// `max - 1` (`max` when one is held at the position already). Returns
    /// whether the checkpoint is still to be taken.
    pub fn prepare_prompt_checkpoint(&mut self, max: usize, pos: usize) -> bool {
        let start = self.request_start;
        self.checkpoints.retain(|c| !c.decode || c.pos() > start);
        let held = self.checkpoints.iter().any(|c| c.pos() == pos);
        keep_newest(
            &mut self.checkpoints,
            false,
            max.saturating_sub(usize::from(!held)),
        );
        !held
    }

    /// Where the request's answer begins, when its prompt-end checkpoint is
    /// not at the last prompt token but at the generation header before it:
    /// a template that opens the reply with text its history never repeats
    /// (Gemma 4 without thinking writes an empty thought channel after
    /// `<|turn>model`, which earlier turns leave out) re-renders everything
    /// from there differently in the follow-up, like a re-tokenized answer.
    /// The follow-up resumes at that checkpoint and, being at or past the
    /// answer's start, cuts the session back in place instead of forking it.
    pub fn set_answer_start(&mut self, pos: usize) {
        self.answer_start = pos;
    }

    fn insert_checkpoint(&mut self, checkpoint: Checkpoint<SnapshotOf<M>>) {
        let pos = checkpoint.pos();
        if self.checkpoints.iter().any(|c| c.pos() == pos) {
            return;
        }
        let at = self.checkpoints.partition_point(|c| c.pos() < pos);
        self.checkpoints.insert(at, checkpoint);
    }

    /// The lineage after a prefill that stopped early: the request resumed
    /// at `reused` and fed `prompt[reused..at]`, which the state holds, so
    /// the session is the prompt's first `at` tokens and its live end is
    /// resumable there like any other. Nothing else changes: its
    /// checkpoints are the ones it was acquired with, all at or below
    /// `reused`, since a request adds its own only after the prefill.
    pub fn stop_at(&mut self, prompt: &[u32], reused: usize, at: usize) -> Result<()> {
        ensure!(
            reused <= at && at <= prompt.len() && self.state.pos() == at,
            "a prefill stopped at {at} (resumed at {reused}, {} prompt tokens) left the state at {}",
            prompt.len(),
            self.state.pos()
        );
        self.tokens.truncate(reused);
        self.tokens.extend_from_slice(&prompt[reused..at]);
        Ok(())
    }

    /// GPU bytes the session holds.
    pub fn bytes(&self) -> usize {
        self.state.bytes() + self.checkpoints.iter().map(|c| c.bytes()).sum::<usize>()
    }

    /// The best position to resume `prompt` from: the live end when the
    /// session is a strict prefix of the prompt, else the latest checkpoint
    /// within the shared prefix. Never `>= prompt.len()`.
    fn resume_position(&self, prompt: &[u32], images: &[CachedImage]) -> Option<usize> {
        let positions: Vec<usize> = self.checkpoints.iter().map(|c| c.pos()).collect();
        resume_position(&self.tokens, &self.images, &positions, true, prompt, images)
    }

    fn checkpoint_at(&self, pos: usize) -> Option<&Checkpoint<SnapshotOf<M>>> {
        self.checkpoints.iter().find(|c| c.pos() == pos)
    }

    /// Rewinds the session in place to its checkpoint at `pos`, below the
    /// live end: the recurrent state from the checkpoint, the per-token
    /// caches kept (valid up to `pos`, overwritten past it), the tokens, the
    /// image spans and the checkpoints past `pos` dropped. The state keeps
    /// its capacity, so the budget sees no new bytes, and nothing is copied.
    /// A copy written ahead now describes the longer lineage; the release
    /// deletes it as it deletes the copy of any session a request resumed.
    fn cut_back(&mut self, ctx: &MetalContext, pos: usize) -> Result<()> {
        ensure!(
            pos < self.tokens.len() && self.state.pos() == self.tokens.len(),
            "cut back to {pos} of a session at {} with {} tokens",
            self.state.pos(),
            self.tokens.len()
        );
        let snapshot = self
            .checkpoint_at(pos)
            .ok_or_else(|| anyhow::anyhow!("cut back to {pos} without a checkpoint"))?
            .snapshot
            .clone();
        self.state.restore(ctx, &snapshot)?;
        self.tokens.truncate(pos);
        // A checkpoint is never inside an image span.
        self.images.retain(|i| i.end() <= pos);
        self.checkpoints.retain(|c| c.pos() <= pos);
        Ok(())
    }
}

/// What [`SessionStore::acquire`] hands out.
pub struct Acquired<M: LanguageModel> {
    pub session: Session<M>,
    /// Tokens of the prompt already fed into `session.state`.
    pub reused: usize,
    /// Whether the session was forked from a cached lineage (diagnostics).
    pub forked: bool,
    /// The resident session was cut back in place instead of forked (its
    /// latest request's tail was discarded), by this many tokens.
    pub cut_back: Option<usize>,
    /// Whether the reused prefix was read from the disk tier, and how long
    /// that took.
    pub from_disk: Option<Duration>,
    /// The longest common prefix between the prompt and any lineage the store
    /// knows (resident or on disk), capped at `prompt.len() - 1`. Always
    /// `>= reused`; the gap is a prefix that was shared but not resumable,
    /// which is what a durable prefix entry fixes (see [`boundary_position`]).
    pub agreement: usize,
    /// The best-agreeing lineage's tokens from `agreement` on (at most
    /// [`DIVERGENT_TAIL_TOKENS`]), for the divergence diagnostic. Empty when
    /// nothing agreed.
    pub divergent_tail: Vec<u32>,
    /// The prompt parted from the session it cut back inside that lineage's
    /// generation header (resumed at its header checkpoint, agreed short of
    /// its prompt end): a template that renders the reply's opener anew in
    /// every follow-up, not a divergence worth a line of prompt text.
    pub in_reply_header: bool,
    /// What making room for the session cost (part of the session phase).
    pub evictions: Evictions,
    /// Optional exact-invariant divergence analysis against the matched
    /// lineage when [`TurnMarkers`] were supplied or configured on the store.
    pub divergence: Option<PrefixDivergence>,
}

/// What evicting sessions cost one acquire or release: how many went, how
/// many of those were on disk already (a drop), how many had to be written
/// on the spot and how long that took, how long an eviction waited for a
/// write ahead to finish, and how many writes ahead were cancelled because
/// the prompt resumed the session being written.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Evictions {
    pub evicted: usize,
    /// Of `evicted`, the ones written ahead: dropped without I/O.
    pub written_ahead: usize,
    /// Of `evicted`, the ones written synchronously (the fallback).
    pub spilled: usize,
    pub spill_secs: f64,
    /// Waiting for a write ahead that an eviction reached before it finished.
    pub waited_secs: f64,
    pub cancelled: usize,
}

impl std::ops::AddAssign for Evictions {
    fn add_assign(&mut self, other: Self) {
        self.evicted += other.evicted;
        self.written_ahead += other.written_ahead;
        self.spilled += other.spilled;
        self.spill_secs += other.spill_secs;
        self.waited_secs += other.waited_secs;
        self.cancelled += other.cancelled;
    }
}

/// A session copied to the disk tier on a background thread. The session is
/// parked here for the write: no lookup sees it and nothing encodes work on
/// its buffers, so the ranges the writer reads stay valid and unchanged.
/// Dropping the handle cancels the write and joins the thread before the
/// session (and its buffers) goes.
struct Writing<M: LanguageModel> {
    /// Taken out only after the thread was joined.
    session: Option<Session<M>>,
    reserved: Option<Reserved>,
    positions: Vec<usize>,
    cancel: Arc<AtomicBool>,
    thread: Option<JoinHandle<Result<u64>>>,
    started: Instant,
}

impl<M: LanguageModel> Writing<M> {
    fn finished(&self) -> bool {
        self.thread.as_ref().is_none_or(JoinHandle::is_finished)
    }

    /// Waits for the thread and returns what it wrote.
    fn join(&mut self) -> Result<u64> {
        match self.thread.take() {
            Some(thread) => thread
                .join()
                .unwrap_or_else(|_| Err(anyhow::anyhow!("writer panicked"))),
            None => Err(anyhow::anyhow!("already joined")),
        }
    }
}

impl<M: LanguageModel> Drop for Writing<M> {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        if let Some(reserved) = self.reserved.take() {
            let _ = std::fs::remove_dir_all(reserved.path());
        }
    }
}

/// A session being read back from the disk tier on a background thread. The
/// state is parked here for the read: no lookup sees it and nothing uses its
/// buffers, so the thread is the only one that touches them. Dropping the
/// handle stops the read and joins the thread before the state goes.
struct Restoring<M: LanguageModel> {
    /// Taken out only after the thread was joined.
    state: Option<M::State>,
    /// Returns the bytes of the checkpoint file, `None` when it was stopped.
    thread: Option<JoinHandle<Result<Option<Vec<u8>>>>>,
    cancel: Arc<AtomicBool>,
    /// Nobody waits for the session any more.
    stop: Arc<dyn Fn() -> bool + Send + Sync>,
    /// What the session will be, copied from the disk entry `id`, which the
    /// tier may delete meanwhile.
    id: String,
    tokens: Vec<u32>,
    images: Vec<CachedImage>,
    cache_key: Option<String>,
    lineage: Option<Lineage>,
    forked: bool,
    /// What the read counts for in the budget.
    bytes: usize,
    evictions: Evictions,
    started: Instant,
    /// How long starting it held the engine thread.
    start_secs: f64,
}

impl<M: LanguageModel> Restoring<M> {
    /// Waits for the thread and returns what it read.
    fn join(&mut self) -> Result<Option<Vec<u8>>> {
        match self.thread.take() {
            Some(thread) => thread
                .join()
                .unwrap_or_else(|_| Err(anyhow::anyhow!("reader panicked"))),
            None => Err(anyhow::anyhow!("already joined")),
        }
    }
}

impl<M: LanguageModel> Drop for Restoring<M> {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Tells the engine thread that a restore's thread is done, however it ends
/// (a panic included): raises the flag and wakes the thread.
struct ReadyOnDrop {
    ready: Arc<AtomicBool>,
    engine: Thread,
}

impl Drop for ReadyOnDrop {
    fn drop(&mut self) {
        self.ready.store(true, Ordering::Release);
        self.engine.unpark();
    }
}

/// The whole of `file`, `None` when `stop` said so between two pieces.
fn read_unless(mut file: File, stop: &dyn Fn() -> bool) -> Result<Option<Vec<u8>>> {
    const PIECE: u64 = 8 << 20;
    let mut bytes = Vec::with_capacity(usize::try_from(file.metadata()?.len())?);
    loop {
        if stop() {
            return Ok(None);
        }
        if file.by_ref().take(PIECE).read_to_end(&mut bytes)? == 0 {
            return Ok(Some(bytes));
        }
    }
}

/// Resumes `state`, whose per-token caches hold `pos` tokens, from the
/// checkpoint file `r` of a disk entry.
fn restore_checkpoint<M: LanguageModel>(
    ctx: &MetalContext,
    model: &M,
    state: &mut M::State,
    pos: usize,
    r: &mut dyn Read,
) -> Result<SnapshotOf<M>> {
    let snapshot = model.read_snapshot(ctx, r)?;
    ensure!(
        snapshot.pos() == pos,
        "checkpoint file at {pos} holds position {}",
        snapshot.pos()
    );
    state.restore(ctx, &snapshot)?;
    Ok(snapshot)
}

/// A session's disk entry as a layout: the per-token caches, then one file
/// per checkpoint position, the live end's from the state's own recurrent
/// buffers. Every host range points into the session's buffers.
struct Plan {
    positions: Vec<usize>,
    prefix: Vec<Segment>,
    checkpoints: Vec<(usize, Vec<Segment>)>,
}

impl Plan {
    fn of<M: LanguageModel>(session: &Session<M>) -> Result<Self> {
        let n = session.tokens.len();
        let mut checkpoints = Vec::new();
        for c in &session.checkpoints {
            let pos = c.pos();
            if pos > 0 && pos < n {
                checkpoints.push((pos, c.snapshot.layout()?));
            }
        }
        checkpoints.push((n, session.state.live_layout()?));
        Ok(Self {
            positions: checkpoints.iter().map(|(p, _)| *p).collect(),
            prefix: session.state.prefix_layout(n)?,
            checkpoints,
        })
    }

    /// Bytes [`Self::write`] writes.
    fn bytes(&self) -> u64 {
        let checkpoints = self.checkpoints.iter().map(|(_, layout)| layout);
        std::iter::once(&self.prefix)
            .chain(checkpoints)
            .map(|layout| layout_len(layout) as u64)
            .sum()
    }

    /// Writes the files into `path`.
    ///
    /// # Safety
    ///
    /// [`write_layout`]'s: the session the plan was made of must stay alive
    /// and untouched until this returns.
    unsafe fn write(
        &self,
        path: &std::path::Path,
        cancel: Option<&AtomicBool>,
    ) -> Result<u64> {
        disk::write_files(
            path,
            &self.positions,
            // SAFETY: the caller's contract.
            &mut |w| unsafe { write_layout(&self.prefix, w, cancel) },
            &mut |pos, w| {
                let (_, layout) = self
                    .checkpoints
                    .iter()
                    .find(|(p, _)| *p == pos)
                    .context("checkpoint vanished")?;
                // SAFETY: the caller's contract.
                unsafe { write_layout(layout, w, cancel) }
            },
        )
    }
}

/// Nice 10 and the lowest best-effort I/O priority (`lily::priority`).
/// Best effort.
fn lower_writer_priority() {
    lily::priority::lower_current_thread(lily::priority::Class::Utility);
}

impl<M: LanguageModel> Acquired<M> {
    /// A session nothing was reused for; the other fields are filled in by
    /// the path that built it.
    fn fresh(session: Session<M>) -> Self {
        Self {
            session,
            reused: 0,
            forked: false,
            cut_back: None,
            from_disk: None,
            agreement: 0,
            divergent_tail: Vec::new(),
            in_reply_header: false,
            evictions: Evictions::default(),
            divergence: None,
        }
    }
}

pub struct SessionStore<M: LanguageModel> {
    entries: Vec<Session<M>>,
    /// The session being written ahead, parked (see [`Writing`]).
    writing: Option<Writing<M>>,
    /// The session being read back from disk, parked (see [`Restoring`]).
    restoring: Option<Restoring<M>>,
    budget_bytes: usize,
    max_sessions: usize,
    max_checkpoints: usize,
    /// Tokens between two decode checkpoints (0: none are taken).
    decode_interval: usize,
    /// Decode checkpoints a session keeps (of the request it ran last).
    max_decode_checkpoints: usize,
    clock: u64,
    disk: Option<DiskStore>,
    /// Shortest shared prefix worth a durable disk entry (0: never); read
    /// at each admission, so a runtime change applies to the next request.
    durable_min_tokens: Arc<AtomicUsize>,
    /// The least room the write ahead keeps free of writes (`None`: off).
    write_ahead_floor: Option<usize>,
    /// A write displaced an earlier copy in eviction order. Retrying while
    /// idle would cycle through the same sessions until the next request.
    write_ahead_stalled: bool,
    /// Bytes of the most recent new sessions at their release.
    recent_new: VecDeque<usize>,
    /// Evictions of the acquire or release in progress.
    evictions: Evictions,
    /// GPU bytes of the sessions checked out by requests other than the one
    /// being acquired or released (the batch scheduler's rows, see
    /// [`Self::set_in_flight_bytes`]); 0 when one request runs at a time.
    in_flight_bytes: usize,
    /// Bytes kept free for the session a request holds, so that it can grow
    /// to its full context with its checkpoints (0: none,
    /// [`Self::with_acquire_reserve`]).
    acquire_reserve: usize,
    /// Optional chat-template turn markers for assistant-boundary
    /// re-tokenization diagnostics during [`Self::acquire`].
    turn_markers: Option<TurnMarkers>,
    /// Where new sessions' lineage ids come from.
    lineages: Arc<Lineages>,
    /// The lineages of the sessions requests hold checked out.
    checked_out: CheckedOut,
    /// Tests: while set, a writer thread waits before writing (cancellable).
    #[cfg(test)]
    write_gate: Option<Arc<AtomicBool>>,
    /// Tests: runs on the next restore's thread before it reads, and is
    /// given the thread's stop condition.
    #[cfg(test)]
    restore_gate: Option<RestoreGate>,
}

#[cfg(test)]
type RestoreGate = Box<dyn FnOnce(&dyn Fn() -> bool) + Send>;

impl<M: LanguageModel> SessionStore<M> {
    pub fn new(
        budget_bytes: usize,
        max_sessions: usize,
        max_checkpoints: usize,
    ) -> Self {
        Self {
            entries: Vec::new(),
            writing: None,
            restoring: None,
            budget_bytes,
            max_sessions,
            max_checkpoints: max_checkpoints.max(1),
            decode_interval: 0,
            max_decode_checkpoints: 0,
            clock: 0,
            disk: None,
            durable_min_tokens: Arc::new(AtomicUsize::new(0)),
            write_ahead_floor: None,
            write_ahead_stalled: false,
            recent_new: VecDeque::with_capacity(RECENT_NEW_SESSIONS),
            evictions: Evictions::default(),
            in_flight_bytes: 0,
            acquire_reserve: 0,
            turn_markers: None,
            lineages: Arc::new(Lineages::default()),
            checked_out: CheckedOut::default(),
            #[cfg(test)]
            write_gate: None,
            #[cfg(test)]
            restore_gate: None,
        }
    }

    /// Attaches the disk tier; later lineage ids are larger than any in it.
    pub fn with_disk(mut self, disk: DiskStore) -> Self {
        if let Some(max) = disk.max_lineage() {
            self.lineages.raise_above(max);
        }
        self.disk = Some(disk);
        self
    }

    /// Takes new sessions' lineage ids from `lineages` (the process's
    /// counter, which outlives this store), raised above the disk tier's.
    pub fn with_lineages(mut self, lineages: Arc<Lineages>) -> Self {
        if let Some(max) = self.disk.as_ref().and_then(DiskStore::max_lineage) {
            lineages.raise_above(max);
        }
        self.lineages = lineages;
        self
    }

    /// Reads the shortest shared prefix worth a durable disk entry (0 turns
    /// durable entries off) from `min_tokens`, the runtime settings' handle.
    /// Only meaningful with a disk tier attached.
    pub fn with_durable_min_tokens(mut self, min_tokens: Arc<AtomicUsize>) -> Self {
        self.durable_min_tokens = min_tokens;
        self
    }

    /// Prompt-end checkpoints a session keeps.
    pub fn max_checkpoints(&self) -> usize {
        self.max_checkpoints
    }

    /// Keeps `bytes` of the budget free for the session each request holds
    /// ([`lily::engine::MemoryPolicy::acquire_reserve`]): an acquire evicts before it
    /// allocates, until the resident sessions (a fork's source among them)
    /// leave that much, so the request's session at its largest never takes
    /// the store over budget. A fork whose source alone leaves less rewinds
    /// the source in place instead. One request at a time.
    pub fn with_acquire_reserve(mut self, bytes: usize) -> Self {
        self.acquire_reserve = bytes;
        self
    }

    /// Turns the write ahead on ([`Self::write_ahead`]): between requests
    /// the store keeps the evictions that the next new session would cause
    /// free of writes, for a new session as large as the largest of the last
    /// few, and at least `floor_bytes`. Only meaningful with a disk tier.
    pub fn with_write_ahead(mut self, floor_bytes: usize) -> Self {
        self.write_ahead_floor = Some(floor_bytes);
        self
    }

    /// Turns decode checkpoints on: a generation takes one every `interval`
    /// tokens (0 keeps them off) and holds at most `max`, which is also
    /// what a released session keeps of them ([`DecodeCheckpoints`]).
    pub fn with_decode_checkpoints(mut self, interval: usize, max: usize) -> Self {
        self.decode_interval = interval;
        self.max_decode_checkpoints = max;
        self
    }

    /// Configures fine-grained [`PREFIX_BLOCK_TOKENS`] (64-token) decode
    /// checkpoints capped at `max` snapshots per session.
    pub fn with_prefix_block_checkpoints(mut self, max: usize) -> Self {
        self.decode_interval = PREFIX_BLOCK_TOKENS;
        self.max_decode_checkpoints = max;
        self
    }

    /// Initial token spacing between decode checkpoints (`0` when disabled).
    pub fn decode_interval(&self) -> usize {
        self.decode_interval
    }

    /// Attaches chat-template [`TurnMarkers`] so [`Self::acquire`] classifies
    /// assistant-boundary re-tokenization drift against the matched lineage.
    pub fn with_turn_markers(mut self, markers: TurnMarkers) -> Self {
        self.turn_markers = Some(markers);
        self
    }

    /// Configured chat-template [`TurnMarkers`], if any.
    pub fn turn_markers(&self) -> Option<&TurnMarkers> {
        self.turn_markers.as_ref()
    }

    /// The decode checkpoints of a generation whose prefill ended with a
    /// checkpoint at `start`.
    pub fn decode_checkpoints(&self, start: usize) -> DecodeCheckpoints<M::State> {
        DecodeCheckpoints::new(self.decode_interval, self.max_decode_checkpoints, start)
    }

    /// The most decode checkpoints a generation holds at once over its
    /// first `tokens` draws, as the store configures them
    /// ([`decode_checkpoints_within`]): what admission budgets a newcomer
    /// for beside its session.
    pub fn decode_checkpoints_within(&self, tokens: usize) -> usize {
        decode_checkpoints_within(
            self.decode_interval,
            self.max_decode_checkpoints,
            tokens,
        )
    }

    /// Counts `bytes` of sessions that other requests hold checked out
    /// against the budget from now on: the store cannot evict them, so it
    /// makes room among the resident sessions instead. The batch scheduler
    /// sets it before every acquire and release to the sessions of the other
    /// requests in flight, and before a write ahead to all of them; one request at a time leaves it at 0.
    pub fn set_in_flight_bytes(&mut self, bytes: usize) {
        self.in_flight_bytes = bytes;
    }

    /// Bytes the session being read back from disk counts for in the budget,
    /// `None` when none is. The store cannot evict them, so a scheduler
    /// treats them like another request in flight.
    pub fn restoring_bytes(&self) -> Option<usize> {
        self.restoring.as_ref().map(|r| r.bytes)
    }

    /// Bytes of the budget that are out of the store's reach: the sessions
    /// checked out by other requests and the one being read back.
    fn unevictable_bytes(&self) -> usize {
        self.in_flight_bytes + self.restoring_bytes().unwrap_or(0)
    }

    /// Whether the store writes sessions ahead.
    pub fn writes_ahead(&self) -> bool {
        self.write_ahead_floor.is_some() && self.disk.is_some()
    }

    /// Whether a write ahead is in flight.
    pub fn writing(&self) -> bool {
        self.writing.is_some()
    }

    pub fn durable_min_tokens(&self) -> usize {
        self.durable_min_tokens.load(Ordering::Acquire)
    }

    pub fn disk(&self) -> Option<&DiskStore> {
        self.disk.as_ref()
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    pub fn max_sessions(&self) -> usize {
        self.max_sessions
    }

    /// Every entry, resident (the one being written ahead included) and on
    /// disk, for the dashboard. A disk entry that is the written-ahead copy
    /// of a resident session is the same lineage at the same state and is
    /// left out (its bytes are still the disk tier's).
    pub fn entries_view(&self) -> Vec<EntryView> {
        let resident = self.entries.iter().chain(self.parked());
        let copies: Vec<&str> = resident
            .clone()
            .filter_map(|s| match &s.disk {
                DiskCopy::Written(id) => Some(id.as_str()),
                _ => None,
            })
            .collect();
        let mut views: Vec<EntryView> = resident
            .map(|s| EntryView {
                lineage: Some(s.lineage),
                on_disk: false,
                durable: false,
                tokens: s.tokens.len(),
                bytes: s.bytes() as u64,
                last_used_ms: s.last_used_ms,
            })
            .collect();
        if let Some(disk) = &self.disk {
            views.extend(
                disk.entries().iter().filter(|e| !copies.contains(&e.id.as_str())).map(
                    |e| EntryView {
                        lineage: e.lineage,
                        on_disk: true,
                        durable: e.durable,
                        tokens: e.tokens.len(),
                        bytes: e.bytes,
                        last_used_ms: e.last_used.saturating_mul(1000),
                    },
                ),
            );
        }
        views
    }

    /// GPU bytes of every session held, the one being written ahead included.
    pub fn used_bytes(&self) -> usize {
        self.entries.iter().chain(self.parked()).map(Session::bytes).sum()
    }

    /// Sessions held, the one being written ahead included.
    pub fn len(&self) -> usize {
        self.entries.len() + usize::from(self.writing.is_some())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn parked(&self) -> Option<&Session<M>> {
        self.writing.as_ref().and_then(|w| w.session.as_ref())
    }

    /// Checks out the session that can resume `prompt` (with `images` at
    /// their spans) from the furthest position, cutting it back in place or
    /// forking when that position is not the live end (see the module docs;
    /// a parked session is taken back first by the rules of
    /// `reclaim_for`). `cache_key` only breaks ties between equally
    /// good candidates. Also reports how far the prompt agreed with any
    /// lineage at all (`agreement`), which the engine compares with `reused`
    /// to decide on a durable prefix entry, and what making room cost.
    pub fn acquire(
        &mut self,
        ctx: &MetalContext,
        model: &M,
        prompt: &[u32],
        images: &[CachedImage],
        cache_key: Option<&str>,
    ) -> Result<Acquired<M>> {
        let markers = self.turn_markers.clone();
        self.acquire_with_retokenization(
            ctx,
            model,
            prompt,
            images,
            cache_key,
            markers.as_ref(),
            None,
        )
    }

    /// Like [`Self::acquire`], supplying a token decoder closure invoked only
    /// when `turn_markers` are configured and the prompt diverges inside a
    /// cached assistant turn (never called on exact prefix hits).
    pub fn acquire_with_decoder(
        &mut self,
        ctx: &MetalContext,
        model: &M,
        prompt: &[u32],
        images: &[CachedImage],
        cache_key: Option<&str>,
        decode: TokenDecoder<'_>,
    ) -> Result<Acquired<M>> {
        let markers = self.turn_markers.clone();
        self.acquire_with_retokenization(
            ctx,
            model,
            prompt,
            images,
            cache_key,
            markers.as_ref(),
            Some(decode),
        )
    }

    /// Like [`Self::acquire`], additionally running exact-invariant
    /// assistant-boundary and canonicalized re-tokenization analysis when
    /// `markers` (and optionally `decode`) are supplied.
    ///
    /// Safety invariant: `acquired.reused` NEVER exceeds `exact_lcp` (nor
    /// `agreement`); any mismatched suffix after the resumed checkpoint is
    /// cleanly re-prefilled by the caller.
    #[allow(clippy::too_many_arguments)]
    pub fn acquire_with_retokenization(
        &mut self,
        ctx: &MetalContext,
        model: &M,
        prompt: &[u32],
        images: &[CachedImage],
        cache_key: Option<&str>,
        markers: Option<&TurnMarkers>,
        decode: Option<TokenDecoder<'_>>,
    ) -> Result<Acquired<M>> {
        ensure!(!prompt.is_empty(), "empty prompt");
        self.evictions = Evictions::default();
        self.collect_finished();
        self.reclaim_for(prompt, images);
        if let Some(disk) = self.disk.as_mut() {
            disk.expire();
        }
        let (agreement, divergent_tail, divergence) = {
            let cap = prompt.len().saturating_sub(1);
            let mut best: Option<(usize, &[u32])> = None;
            for (toks, imgs) in self
                .entries
                .iter()
                .chain(self.parked())
                .map(|s| (s.tokens.as_slice(), s.images.as_slice()))
                .chain(self.disk.iter().flat_map(|d| {
                    d.entries()
                        .iter()
                        .map(|e| (e.tokens.as_slice(), e.images.as_slice()))
                }))
            {
                let lcp = shared_prefix(toks, imgs, prompt, images).min(cap);
                // Break equal-LCP ties in favor of the shorter lineage so an
                // exact-prefix session (`toks.len() == lcp`) always wins over
                // a longer divergent session and avoids invoking `decode`.
                let better = match best {
                    None => true,
                    Some((b_lcp, b_toks)) => {
                        lcp > b_lcp || (lcp == b_lcp && toks.len() < b_toks.len())
                    }
                };
                if better {
                    best = Some((lcp, toks));
                }
            }
            let (agreement, divergent_tail, best_tokens) = match best {
                Some((lcp, toks)) if lcp > 0 => (
                    lcp,
                    toks[lcp..toks.len().min(lcp + DIVERGENT_TAIL_TOKENS)].to_vec(),
                    Some(toks),
                ),
                _ => (0, Vec::new(), None),
            };
            let divergence = markers.zip(best_tokens).map(|(m, best_toks)| {
                let mut div = classify_prefix_divergence(best_toks, prompt, m, decode);
                // Images can cap the shared prefix earlier than raw tokens; when
                // that happens before `cap`, the divergence is an image mismatch
                // rather than a text/assistant-turn drift.
                if div.exact_lcp > agreement {
                    div.exact_lcp = agreement;
                    div.safe_resume_limit = agreement.min(cap);
                    if agreement < cap {
                        div.kind = DivergenceKind::SemanticMismatch;
                        div.enclosing_turn = None;
                    }
                }
                div
            });
            (agreement, divergent_tail, divergence)
        };
        let mut acquired =
            self.acquire_resumable(ctx, model, prompt, images, cache_key)?;
        // A session taken as is or cut back grows from here: what stays
        // resident leaves it the reserve.
        self.keep_reserve(ctx);
        debug_assert!(acquired.reused <= agreement, "resumed past the agreement");
        if let Some(div) = divergence {
            debug_assert!(
                acquired.reused <= div.safe_resume_limit,
                "resumed past exact-invariant safe_resume_limit"
            );
        }
        // Whatever the request appends lies past where it resumed.
        // Cut back to the generation header the lineage's latest request
        // checkpointed, the prompt parts from it before that request's
        // prompt end: the template's own re-render of the reply's opener.
        acquired.in_reply_header = acquired.cut_back.is_some()
            && acquired.reused == acquired.session.answer_start
            && agreement < acquired.session.prompt_end;
        acquired.session.request_start = acquired.reused;
        acquired.session.answer_start = prompt.len().saturating_sub(1);
        acquired.session.prompt_end = prompt.len();
        acquired.agreement = agreement;
        acquired.divergent_tail = divergent_tail;
        acquired.divergence = divergence;
        acquired.evictions = std::mem::take(&mut self.evictions);
        acquired.session.checkout =
            Some(Checkout::new(&self.checked_out, acquired.session.lineage.id));
        Ok(acquired)
    }

    /// Whether a session that lives holds lineage `id`: resident, parked
    /// for a write ahead, or checked out by a request.
    fn lineage_held(&self, id: u64) -> bool {
        self.entries.iter().chain(self.parked()).any(|s| s.lineage.id == id)
            || self.checked_out.lock().unwrap_or_else(|p| p.into_inner()).contains(&id)
    }

    /// [`Self::acquire`] without the agreement: picks the lineage and builds
    /// the session. `agreement` and `divergent_tail` are left at their
    /// defaults for the caller to fill in.
    fn acquire_resumable(
        &mut self,
        ctx: &MetalContext,
        model: &M,
        prompt: &[u32],
        images: &[CachedImage],
        cache_key: Option<&str>,
    ) -> Result<Acquired<M>> {
        let best = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.resume_position(prompt, images).map(|p| (i, p)))
            .max_by_key(|&(i, p)| {
                let entry = &self.entries[i];
                let key_match =
                    cache_key.is_some_and(|k| entry.cache_key.as_deref() == Some(k));
                let lcp = shared_prefix(&entry.tokens, &entry.images, prompt, images);
                (p, key_match, lcp, entry.last_used)
            });

        if let Some((id, pos, len)) = self.disk_hit(prompt, images, cache_key) {
            return self.acquire_from_disk(ctx, model, prompt, &id, pos, len);
        }

        let Some((index, resume_at)) = best else {
            self.evict_for_fresh(ctx);
            let state = model.new_state(ctx, prompt.len())?;
            let session = Session::new(state, self.lineages.next());
            self.trim(ctx, session.bytes());
            return Ok(Acquired::fresh(session));
        };

        if resume_at == self.entries[index].tokens.len() {
            // Pure extension of the live end: take the session as is.
            let mut session = self.entries.swap_remove(index);
            ensure!(
                session.state.pos() == resume_at,
                "cached decode state out of step with its tokens"
            );
            let restored = session.restored.take();
            let mut acquired =
                Acquired { reused: resume_at, ..Acquired::fresh(session) };
            if let Some(restored) = restored {
                acquired.forked = restored.forked;
                acquired.from_disk = Some(restored.took);
                self.evictions += restored.evictions;
            }
            return Ok(acquired);
        }

        let answer_start = self.entries[index].answer_start;
        let request_start = self.entries[index].request_start;
        let in_retok_boundary_slack = resume_at > request_start
            && answer_start.saturating_sub(resume_at) <= RETOKENIZATION_BOUNDARY_SLACK;
        if resume_at >= answer_start || in_retok_boundary_slack {
            // Everything the prompt discards is what the session's latest
            // request generated (and its generation header, or a small BPE
            // re-tokenization merge within `RETOKENIZATION_BOUNDARY_SLACK`
            // strictly after `request_start`): the client re-sent that
            // conversation with its answer tokenized differently, or its
            // opener rendered anew, and the lineage it replaces is never
            // resumed again. Rewind in place rather than copy. Measured from
            // the answer (and strictly past `request_start`), not from where
            // the request resumed: a second conversation that shares only the
            // first one's resumed prefix (a durable preamble) must fork, or it
            // would discard the first one's whole prompt.
            let mut session = self.entries.swap_remove(index);
            let dropped = session.tokens.len() - resume_at;
            session.cut_back(ctx, resume_at)?;
            return Ok(Acquired {
                reused: resume_at,
                cut_back: Some(dropped),
                ..Acquired::fresh(session)
            });
        }

        if self.acquire_reserve > 0 || self.max_sessions > 0 {
            // Make room for the fork with its source kept resident; where the
            // session cap is 1 or the source alone leaves too little budget,
            // rewind it in place (a fork's release would have evicted it).
            let source = self.entries.swap_remove(index);
            let source_bytes = source.bytes();
            let rewind_for_cap = self.max_sessions == 1;
            if !rewind_for_cap {
                if self.max_sessions > 1 {
                    while self.len() >= self.max_sessions - 1 {
                        if !self.evict_lru(ctx) {
                            break;
                        }
                    }
                }
                if self.acquire_reserve > 0 {
                    self.trim(ctx, self.acquire_reserve + source_bytes);
                }
            }
            if rewind_for_cap
                || (self.acquire_reserve > 0
                    && self.used_bytes()
                        + self.unevictable_bytes()
                        + source_bytes
                        + self.acquire_reserve
                        > self.budget_bytes)
            {
                let mut session = source;
                let dropped = session.tokens.len() - resume_at;
                session.cut_back(ctx, resume_at)?;
                eprintln!(
                    "session cache: rewound a {}-token session to {resume_at} in place: a fork \
                     next to it would not fit the budget",
                    resume_at + dropped
                );
                return Ok(Acquired {
                    reused: resume_at,
                    cut_back: Some(dropped),
                    ..Acquired::fresh(session)
                });
            }
            self.entries.push(source);
            return self.fork(ctx, model, prompt, self.entries.len() - 1, resume_at);
        }
        self.fork(ctx, model, prompt, index, resume_at)
    }

    /// The disk entry [`Self::acquire`] would restore for `prompt`, if it
    /// would: its id, the position to resume at and its length. The disk tier
    /// competes on resume position; ties go to the GPU, where the session
    /// being written ahead counts, since the acquire would take it back.
    pub fn disk_hit(
        &self,
        prompt: &[u32],
        images: &[CachedImage],
        cache_key: Option<&str>,
    ) -> Option<(String, usize, usize)> {
        let disk = self.disk.as_ref()?;
        let (entry, pos) = disk
            .entries()
            .iter()
            .filter_map(|e| {
                resume_position(
                    &e.tokens,
                    &e.images,
                    &e.checkpoints,
                    true,
                    prompt,
                    images,
                )
                .map(|p| (e, p))
            })
            .max_by_key(|(e, p)| {
                let key_match =
                    cache_key.is_some_and(|k| e.cache_key.as_deref() == Some(k));
                (*p, key_match, shared_prefix(&e.tokens, &e.images, prompt, images))
            })?;
        let resident = self
            .entries
            .iter()
            .chain(self.parked())
            .filter_map(|s| s.resume_position(prompt, images))
            .max();
        resident
            .is_none_or(|p| pos > p)
            .then(|| (entry.id.clone(), pos, entry.tokens.len()))
    }

    /// Forks resident session `index` at `resume_at`: copies the per-token
    /// prefix and restores the recurrent checkpoint there.
    fn fork(
        &mut self,
        ctx: &MetalContext,
        model: &M,
        prompt: &[u32],
        index: usize,
        resume_at: usize,
    ) -> Result<Acquired<M>> {
        // Without a reserve the new state briefly exceeds the budget until
        // `trim` runs after the copy (the source must survive until then).
        let mut state = model.new_state(ctx, prompt.len())?;
        let source = &self.entries[index];
        let checkpoint = source
            .checkpoint_at(resume_at)
            .ok_or_else(|| anyhow::anyhow!("resume position without checkpoint"))?
            .clone();
        state.copy_prefix_from(ctx, &source.state, resume_at)?;
        state.restore(ctx, &checkpoint.snapshot)?;
        let mut session = Session::new(state, self.lineages.next());
        session.tokens = source.tokens[..resume_at].to_vec();
        session.images = images_within(&source.images, resume_at);
        session.checkpoints.push(checkpoint);
        self.trim(ctx, session.bytes());
        Ok(Acquired { reused: resume_at, forked: true, ..Acquired::fresh(session) })
    }

    /// Builds a session from disk entry `id` resumed at `pos`: the per-token
    /// caches up to `pos` and the checkpoint there. A live-end hit consumes
    /// the entry and takes its lineage back (a new one for an entry written
    /// before lineage ids: it is live again from here); a checkpoint hit
    /// forks from it and leaves it on disk. A durable prefix entry is forked
    /// from even at its live end: it exists to be hit again, and every hit
    /// is a lineage of its own. After a GPU fault it fails without a read and
    /// without touching the entry, which is not to blame.
    fn acquire_from_disk(
        &mut self,
        ctx: &MetalContext,
        model: &M,
        prompt: &[u32],
        id: &str,
        pos: usize,
        len: usize,
    ) -> Result<Acquired<M>> {
        if let Some(fault) = ctx.fault() {
            anyhow::bail!("disk entry {id} not read after a GPU fault: {fault}");
        }
        let started = Instant::now();
        self.evict_for_fresh(ctx);
        if self.disk.as_ref().is_none_or(|d| !d.contains(id)) {
            // Spilling for the reserve pushed the entry out of the disk tier.
            let state = model.new_state(ctx, prompt.len())?;
            return Ok(Acquired::fresh(Session::new(state, self.lineages.next())));
        }
        // An entry whose lineage a living session holds is a copy written
        // ahead of that session (a request has it checked out, or it is
        // resident): restored, it is a lineage of its own.
        let lineage = self
            .disk
            .as_ref()
            .and_then(|d| d.entries().iter().find(|e| e.id == id))
            .and_then(|e| e.lineage)
            .filter(|l| !self.lineage_held(l.id));
        let disk = self.disk.as_mut().expect("disk tier");
        let entry = disk
            .entries()
            .iter()
            .find(|e| e.id == id)
            .context("disk entry vanished")?;
        let (tokens, durable) = (entry.tokens[..pos].to_vec(), entry.durable);
        let images = images_within(&entry.images, pos);
        let mut state = model.new_state(ctx, prompt.len().max(pos))?;
        let result = (|| -> Result<SnapshotOf<M>> {
            let mut prefix = disk.open_prefix(id)?;
            state.read_prefix(ctx, len, pos, &mut prefix)?;
            let mut ckpt = disk.open_checkpoint(id, pos)?;
            restore_checkpoint(ctx, model, &mut state, pos, &mut ckpt)
        })();
        let snapshot = match result {
            Ok(snapshot) => snapshot,
            // The fault failed it, not the entry.
            Err(error) if ctx.fault().is_some() => return Err(error),
            Err(error) => {
                // A damaged entry must not poison every later request.
                eprintln!(
                    "session cache: dropping unreadable disk entry {id}: {error:#}"
                );
                disk.remove(id);
                // Release the partially restored state before allocating its
                // replacement so low-RAM runs do not transiently hold two states.
                drop(state);
                let state = model.new_state(ctx, prompt.len())?;
                let session = Session::new(state, self.lineages.next());
                self.trim(ctx, session.bytes());
                return Ok(Acquired::fresh(session));
            }
        };
        let forked = pos != len || durable;
        if forked {
            disk.touch(id);
        } else {
            disk.remove(id);
        }
        let lineage = match lineage {
            Some(lineage) if !forked => lineage,
            _ => self.lineages.next(),
        };
        let mut session = Session::new(state, lineage);
        session.tokens = tokens;
        session.images = images;
        session
            .checkpoints
            .push(Checkpoint { snapshot: Arc::new(snapshot), decode: false });
        self.trim(ctx, session.bytes());
        Ok(Acquired {
            reused: pos,
            forked,
            from_disk: Some(started.elapsed()),
            ..Acquired::fresh(session)
        })
    }

    /// Starts reading back the session [`Self::acquire`] would restore from
    /// disk for `prompt`, on a background thread, while other requests keep
    /// the GPU. `None` when it would not restore one, or when starting
    /// failed: the acquire is then the way, and reports what is wrong.
    /// Otherwise the returned flag rises, and the calling thread is unparked,
    /// once the thread is done; the caller then calls
    /// [`Self::finish_restore`] and acquires. The read ends early when `stop`
    /// says that nobody waits for it any more. One restore at a time.
    ///
    /// On this thread stay the evictions that make room, which are done
    /// before the state is allocated, and the allocation without its zero
    /// fill.
    pub fn start_restore(
        &mut self,
        ctx: &MetalContext,
        model: &M,
        prompt: &[u32],
        images: &[CachedImage],
        cache_key: Option<&str>,
        stop: Arc<dyn Fn() -> bool + Send + Sync>,
    ) -> Option<Arc<AtomicBool>> {
        if self.restoring.is_some() {
            return None;
        }
        let started = Instant::now();
        self.evictions = Evictions::default();
        self.collect_finished();
        self.disk.as_mut()?.expire();
        let (id, pos, len) = self.disk_hit(prompt, images, cache_key)?;
        let disk = self.disk.as_mut()?;
        // Before making room, which can push the entry out of the tier.
        let (prefix, checkpoint) = disk.open_restore(&id, pos).ok()?;
        let checkpoint_bytes =
            usize::try_from(checkpoint.metadata().ok()?.len()).ok()?;
        let entry = disk.entries().iter().find(|e| e.id == id)?;
        let (tokens, images) =
            (entry.tokens[..pos].to_vec(), images_within(&entry.images, pos));
        let cache_key = entry.cache_key.clone();
        let (lineage, forked) = (entry.lineage, pos != len || entry.durable);

        let capacity = prompt.len().max(pos);
        let estimate = model.session_bytes(capacity, 1).unwrap_or(0);
        self.evict_for_fresh(ctx);
        self.trim(
            ctx,
            usize::try_from(estimate)
                .map_or(self.budget_bytes, |b| b.min(self.budget_bytes)),
        );
        let (state, fill) = new_state_to_fill(ctx, model, capacity, len, pos).ok()?;
        let bytes = (state.bytes() + checkpoint_bytes).max(self.acquire_reserve);

        let ready = Arc::new(AtomicBool::new(false));
        let cancel = Arc::new(AtomicBool::new(false));
        let signal =
            ReadyOnDrop { ready: ready.clone(), engine: std::thread::current() };
        let (cancelled, unwanted) = (cancel.clone(), stop.clone());
        #[cfg(test)]
        let gate = self.restore_gate.take();
        let thread = std::thread::Builder::new()
            .name("lily-restore".into())
            .spawn(move || {
                let _signal = signal;
                let stop = || cancelled.load(Ordering::Relaxed) || unwanted();
                #[cfg(test)]
                if let Some(gate) = gate {
                    gate(&stop);
                }
                // SAFETY: the state is parked in `Restoring` until this
                // thread is joined (its `Drop` joins before the state goes),
                // and nothing encodes work on, or touches, a parked state.
                if !unsafe { fill.read(prefix, &stop) }? {
                    return Ok(None);
                }
                read_unless(checkpoint, &stop)
            })
            .ok()?;
        self.restoring = Some(Restoring {
            state: Some(state),
            thread: Some(thread),
            cancel,
            stop,
            id,
            tokens,
            images,
            cache_key,
            lineage,
            forked,
            bytes,
            evictions: Evictions::default(),
            started,
            start_secs: 0.0,
        });
        // The estimate may have been short.
        self.trim(ctx, 0);
        let evictions = std::mem::take(&mut self.evictions);
        if let Some(restoring) = &mut self.restoring {
            restoring.evictions = evictions;
            restoring.start_secs = started.elapsed().as_secs_f64();
        }
        Some(ready)
    }

    /// Ends the restore [`Self::start_restore`] began: joins its thread and
    /// puts the session into the resident set, at rest at the position the
    /// prompt resumes. When nobody waits for it any more only the memory
    /// goes; when the entry cannot be read it is deleted, as a damaged entry
    /// must not poison every later request. In both cases the store is left
    /// as if there had been no restore.
    pub fn finish_restore(&mut self, ctx: &MetalContext, model: &M) {
        let Some(mut restoring) = self.restoring.take() else { return };
        let finishing = Instant::now();
        let read = restoring.join();
        if (restoring.stop)() {
            return;
        }
        let pos = restoring.tokens.len();
        let result = read.and_then(|checkpoint| {
            let Some(checkpoint) = checkpoint else { return Ok(None) };
            let mut state = restoring.state.take().context("the state is gone")?;
            let r = &mut checkpoint.as_slice();
            let snapshot = restore_checkpoint(ctx, model, &mut state, pos, r)?;
            Ok(Some((state, snapshot)))
        });
        let id = restoring.id.as_str();
        let (state, snapshot) = match result {
            Ok(Some(restored)) => restored,
            Ok(None) => return,
            Err(error) => {
                // After a GPU fault the entry is not to blame.
                if ctx.fault().is_none()
                    && let Some(disk) = self.disk.as_mut()
                {
                    eprintln!(
                        "session cache: dropping unreadable disk entry {id}: {error:#}"
                    );
                    disk.remove(id);
                }
                return;
            }
        };
        // As in `acquire_from_disk`: an entry whose lineage a living session
        // holds is a copy of that one, and this session a lineage of its own.
        // Asked only now, as a request may have checked that session out
        // during the read. Only a session that takes the entry's lineage
        // back owns the entry, whose copy its release then deletes. Any
        // other leaves the entry alone, and is dropped without a write if it
        // is evicted before use.
        let owns = !restoring.forked
            && !restoring.lineage.is_some_and(|l| self.lineage_held(l.id));
        let lineage = restoring.lineage.filter(|_| owns);
        let mut session =
            Session::new(state, lineage.unwrap_or_else(|| self.lineages.next()));
        session.disk =
            if owns { DiskCopy::Written(id.to_owned()) } else { DiskCopy::Refused };
        session.tokens = std::mem::take(&mut restoring.tokens);
        session.images = std::mem::take(&mut restoring.images);
        session.cache_key = restoring.cache_key.take();
        session
            .checkpoints
            .push(Checkpoint { snapshot: Arc::new(snapshot), decode: false });
        self.clock = self.clock.wrapping_add(1);
        session.last_used = self.clock;
        session.last_used_ms = super::now_ms();
        if restoring.forked
            && let Some(disk) = self.disk.as_mut()
        {
            disk.touch(id);
        }
        let took = restoring.started.elapsed();
        eprintln!(
            "session cache: read {pos} tokens back from {id} in {:.2}s beside the running requests, which waited {:.1} ms at its start and {:.1} ms at its end",
            took.as_secs_f64(),
            restoring.start_secs * 1e3,
            finishing.elapsed().as_secs_f64() * 1e3,
        );
        session.restored = Some(Restored {
            took,
            forked: restoring.forked,
            evictions: restoring.evictions,
        });
        self.entries.push(session);
    }

    /// Writes a durable prefix entry for `tokens`, whose per-token caches
    /// `state` holds and whose recurrent state at `tokens.len()` is
    /// `snapshot`: the boundary [`boundary_position`] found, materialised so
    /// later prompts with the same prefix resume there. Of `images` (the
    /// prompt's) the entry keeps the spans that lie within the boundary.
    /// Only the disk tier keeps it (see the module docs for why). Returns the
    /// entry id, `None` when the tier did not take it, or the write error;
    /// failures only cost the entry, so the caller logs and carries on.
    pub fn store_durable(
        &mut self,
        tokens: &[u32],
        images: &[CachedImage],
        cache_key: Option<&str>,
        state: &M::State,
        snapshot: &SnapshotOf<M>,
    ) -> Result<Option<String>> {
        let disk = self.disk.as_mut().context("no disk tier")?;
        let n = tokens.len();
        ensure!(
            n > 0 && snapshot.pos() == n,
            "durable snapshot at {} for {n} tokens",
            snapshot.pos()
        );
        ensure!(
            state.pos() >= n,
            "decode state at {} holds no caches for {n} tokens",
            state.pos()
        );
        disk.store_durable(
            tokens,
            &images_within(images, n),
            cache_key,
            Some(self.lineages.next()),
            &[n],
            &mut |w| state.write_prefix(n, w),
            &mut |_, w| snapshot.write_to(w),
        )
    }

    /// Makes room before allocating a fresh session: respects `max_sessions`
    /// (leaving room for the new session so `--max-sessions 1` does not
    /// transiently hold two full sessions in GPU memory) and then enforces the
    /// acquire reserve.
    fn evict_for_fresh(&mut self, ctx: &MetalContext) {
        if self.max_sessions > 0 {
            while self.len() >= self.max_sessions {
                if !self.evict_lru(ctx) {
                    break;
                }
            }
        }
        self.keep_reserve(ctx);
    }

    /// With a reserve ([`Self::with_acquire_reserve`]), evicts until it fits
    /// next to the resident sessions.
    fn keep_reserve(&mut self, ctx: &MetalContext) {
        if self.acquire_reserve > 0 {
            self.trim(ctx, self.acquire_reserve);
        }
    }

    /// Evicts least-recently-used sessions until `extra` more bytes fit the
    /// budget (or the store is empty): dropped when written ahead, else
    /// spilled to the disk tier on the spot.
    fn trim(&mut self, ctx: &MetalContext, extra: usize) {
        while !self.is_empty()
            && self.used_bytes() + self.unevictable_bytes() + extra > self.budget_bytes
        {
            if !self.evict_lru(ctx) {
                break;
            }
        }
    }

    /// Evicts the least recently used session, the one being written ahead
    /// included (the eviction then waits for its write). Returns whether
    /// there was one.
    fn evict_lru(&mut self, ctx: &MetalContext) -> bool {
        self.evict_lru_when(ctx.fault().is_none())
    }

    fn evict_lru_when(&mut self, healthy: bool) -> bool {
        let lru = self.lru_index();
        let parked_first = match (self.parked(), lru) {
            (Some(parked), Some(i)) => parked.last_used < self.entries[i].last_used,
            (Some(_), None) => true,
            (None, _) => false,
        };
        let session = if parked_first {
            // A write that already finished costs only its commit.
            let running = self.writing.as_ref().is_some_and(|w| !w.finished());
            let started = Instant::now();
            let Some(session) = self.finish_write(false, true) else { return false };
            if running {
                let waited = started.elapsed().as_secs_f64();
                self.evictions.waited_secs += waited;
                eprintln!(
                    "session cache: waited {waited:.2}s for the write ahead of {} tokens to finish",
                    session.tokens.len()
                );
            }
            session
        } else {
            match lru {
                Some(i) => self.entries.swap_remove(i),
                None => return false,
            }
        };
        self.evict_when(healthy, session);
        true
    }

    /// Takes `session` out of GPU memory: a drop when its copy is on disk
    /// already (the entry is marked used, as a spill would have stamped it),
    /// else a synchronous spill. Returns whether the session is on disk.
    fn evict_when(&mut self, healthy: bool, session: Session<M>) -> bool {
        self.evictions.evicted += 1;
        match (&session.disk, self.disk.as_mut()) {
            (DiskCopy::Written(id), Some(disk)) if disk.contains(id) => {
                disk.touch(id);
                self.evictions.written_ahead += 1;
                eprintln!(
                    "session cache: evicted {} tokens, written ahead as {id}",
                    session.tokens.len()
                );
                true
            }
            (DiskCopy::Refused, _) => false,
            _ => {
                let started = Instant::now();
                let attempted = self.spillable_when(healthy, &session);
                let on_disk = self.spill_when(healthy, session);
                // A spill the daily write budget refused wrote nothing.
                let refused =
                    self.disk.as_ref().is_some_and(DiskStore::over_daily_writes);
                if attempted && !refused {
                    self.evictions.spilled += 1;
                    self.evictions.spill_secs += started.elapsed().as_secs_f64();
                }
                on_disk
            }
        }
    }

    /// Between requests, and between the batch scheduler's stretches:
    /// collects a write ahead that finished and, unless one is still
    /// running, starts the next one when the evictions a new session would
    /// cause are not all drops. The room that counts is the budget that
    /// neither resident sessions nor those in flight
    /// ([`Self::set_in_flight_bytes`]) nor the one being read back take, plus the sessions, in eviction order, whose eviction
    /// writes nothing (written ahead, or too short to keep); it should hold
    /// a new session as large as the largest of the last few that were
    /// released (at least the floor). Short of that, the first session in
    /// eviction order that would need a write is written. The most recently
    /// used session is never written ahead: it is the conversation that just
    /// ran, whose next request would make the copy stale at once. Nothing
    /// is allocated for the write, so the resident bytes do not change.
    /// Returns whether a write is in flight.
    pub fn write_ahead(&mut self, ctx: &MetalContext) -> bool {
        self.write_ahead_when(ctx.fault().is_none())
    }

    fn write_ahead_when(&mut self, healthy: bool) -> bool {
        self.collect_finished();
        if self.writing.is_some() {
            return true;
        }
        let Some(floor) = self.write_ahead_floor else { return false };
        if self.write_ahead_stalled {
            return false;
        }
        let Some(disk) = self.disk.as_ref() else { return false };
        if !healthy {
            return false;
        }
        // Copies the tier has deleted since (budget, age) no longer count.
        for session in &mut self.entries {
            if let DiskCopy::Written(id) = &session.disk
                && !disk.contains(id)
            {
                session.disk = DiskCopy::None;
            }
        }
        let target = self.headroom_target(floor);
        let mut order: Vec<usize> = (0..self.entries.len()).collect();
        order.sort_by_key(|&i| self.entries[i].last_used);
        order.pop();
        let next = next_write(
            self.budget_bytes,
            self.used_bytes().saturating_add(self.unevictable_bytes()),
            target,
            order.iter().map(|&i| {
                (self.entries[i].bytes(), Self::needs_write(&self.entries[i]))
            }),
        );
        if let Some(next) = next {
            self.start_write(order[next]);
        }
        self.writing.is_some()
    }

    /// The room [`Self::write_ahead`] keeps free of writes.
    fn headroom_target(&self, floor: usize) -> usize {
        let recent = self.recent_new.iter().copied().max().unwrap_or(0);
        recent.max(floor).min(self.budget_bytes)
    }

    /// Whether an idle write ahead should write `session`.
    fn needs_write(session: &Session<M>) -> bool {
        session.disk == DiskCopy::None
            && session.tokens.len() >= MIN_DISK_TOKENS
            && session.state.pos() == session.tokens.len()
    }

    /// Parks resident session `index` and writes it to the disk tier on a
    /// background thread.
    fn start_write(&mut self, index: usize) {
        let mut session = self.entries.swap_remove(index);
        let plan = match Plan::of(&session) {
            Ok(plan) => plan,
            Err(error) => {
                eprintln!("session cache: cannot write a session ahead: {error:#}");
                session.disk = DiskCopy::Refused;
                self.entries.push(session);
                return;
            }
        };
        let Some(disk) = self.disk.as_mut() else {
            self.entries.push(session);
            return;
        };
        let Some(reserved) = disk.reserve(plan.bytes()) else {
            session.disk = DiskCopy::Deferred;
            self.entries.push(session);
            return;
        };
        let path = reserved.path().to_path_buf();
        let positions = plan.positions.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = cancel.clone();
        #[cfg(test)]
        let gate = self.write_gate.clone();
        let spawned = std::thread::Builder::new()
            .name("lily-write-ahead".into())
            .spawn(move || {
                lower_writer_priority();
                #[cfg(test)]
                while gate.as_ref().is_some_and(|g| g.load(Ordering::Acquire))
                    && !stop.load(Ordering::Relaxed)
                {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                // SAFETY: the session the plan points into is parked in
                // `Writing` until this thread is joined (its `Drop` joins
                // before the session goes), and nothing encodes work on, or
                // writes, a parked session.
                unsafe { plan.write(&path, Some(&stop)) }
            });
        match spawned {
            Ok(thread) => {
                self.writing = Some(Writing {
                    session: Some(session),
                    reserved: Some(reserved),
                    positions,
                    cancel,
                    thread: Some(thread),
                    started: Instant::now(),
                });
            }
            Err(error) => {
                eprintln!("session cache: cannot start a write ahead: {error}");
                disk.abandon(reserved);
                self.entries.push(session);
            }
        }
    }

    /// Joins the write ahead, cancelling it first when `cancel`, indexes
    /// what it wrote (or deletes it) and returns the session with its copy
    /// recorded. When `evict_for_space` is true (the session is being evicted
    /// or unloaded now), the disk tier may evict older entries to keep the
    /// volume margin; otherwise (a speculative write ahead) it refuses on a
    /// short volume without displacing existing copies. `None` when nothing
    /// was being written.
    fn finish_write(
        &mut self,
        cancel: bool,
        evict_for_space: bool,
    ) -> Option<Session<M>> {
        let mut writing = self.writing.take()?;
        if cancel {
            writing.cancel.store(true, Ordering::Relaxed);
        }
        let result = writing.join();
        let reserved = writing.reserved.take()?;
        let mut session = writing.session.take()?;
        let secs = writing.started.elapsed().as_secs_f64();
        let n = session.tokens.len();
        let Some(disk) = self.disk.as_mut() else {
            let _ = std::fs::remove_dir_all(reserved.path());
            return Some(session);
        };
        session.disk = match (cancel, result) {
            (true, _) => {
                disk.abandon(reserved);
                self.evictions.cancelled += 1;
                eprintln!(
                    "session cache: cancelled the write ahead of {n} tokens after {secs:.2}s: the request resumes that session"
                );
                DiskCopy::None
            }
            (false, Ok(bytes)) => {
                let new = NewEntry {
                    tokens: &session.tokens,
                    images: &session.images,
                    cache_key: session.cache_key.as_deref(),
                    checkpoints: &writing.positions,
                    durable: false,
                    lineage: Some(session.lineage),
                };
                let before = disk.len();
                let committed = if evict_for_space {
                    disk.commit(reserved, &new, bytes)
                } else {
                    disk.commit_if_space(reserved, &new, bytes)
                };
                match committed {
                    Ok(Some(id)) => {
                        // Only a trim that breaks the resident LRU prefix
                        // blocks progress. A normal spill can still replace
                        // any copy and always rechecks its presence.
                        if disk.len() <= before {
                            self.write_ahead_stalled = self.entries.iter().any(|older| {
                                older.last_used < session.last_used
                                    && matches!(&older.disk, DiskCopy::Written(id) if !disk.contains(id))
                            });
                        }
                        eprintln!(
                            "session cache: wrote {n} tokens ahead to disk as {id} in {secs:.2}s ({} entries, {:.1}/{:.1} GB on disk)",
                            disk.len(),
                            disk.used_bytes() as f64 / 1e9,
                            disk.budget_bytes() as f64 / 1e9
                        );
                        DiskCopy::Written(id)
                    }
                    Ok(None) if !evict_for_space && bytes <= disk.budget_bytes() => {
                        DiskCopy::Deferred
                    }
                    Ok(None) => DiskCopy::Refused,
                    Err(error) => {
                        eprintln!("session cache: writing ahead failed: {error:#}");
                        DiskCopy::Refused
                    }
                }
            }
            (false, Err(error)) => {
                disk.abandon(reserved);
                eprintln!("session cache: writing ahead failed: {error:#}");
                DiskCopy::Refused
            }
        };
        Some(session)
    }

    /// Returns a finished write ahead's session to the resident set.
    fn collect_finished(&mut self) {
        if self.writing.as_ref().is_some_and(Writing::finished)
            && let Some(session) = self.finish_write(false, false)
        {
            self.entries.push(session);
        }
    }

    /// Joins an in-flight write ahead and returns its session to the resident
    /// set (deterministic tests without sleeping on the writer thread).
    #[cfg(test)]
    fn join_write_ahead(&mut self) {
        if let Some(session) = self.finish_write(false, false) {
            self.entries.push(session);
        }
    }

    /// Takes the parked session back when `prompt` resumes it at least as
    /// far as any resident session or disk entry would: the write is
    /// cancelled (its files deleted, nothing was indexed) and the lookup
    /// that follows finds the session resident. A parked session is at rest,
    /// so this is exact: nothing of it was changed or lost.
    fn reclaim_for(&mut self, prompt: &[u32], images: &[CachedImage]) {
        let Some(pos) = self.parked().and_then(|s| s.resume_position(prompt, images))
        else {
            return;
        };
        let resident =
            self.entries.iter().filter_map(|s| s.resume_position(prompt, images)).max();
        let on_disk = self.disk.iter().flat_map(|d| d.entries()).filter_map(|e| {
            resume_position(&e.tokens, &e.images, &e.checkpoints, true, prompt, images)
        });
        if resident.into_iter().chain(on_disk).any(|p| p > pos) {
            return;
        }
        if let Some(session) = self.finish_write(true, false) {
            self.entries.push(session);
        }
    }

    /// Moves every resident session to the disk tier and empties the store
    /// (a write ahead in flight is finished first); sessions the tier does
    /// not take (too short, or no tier at all) are lost. Returns how many
    /// are on disk and how many were dropped.
    pub fn spill_all(&mut self, ctx: &MetalContext) -> (usize, usize) {
        self.spill_all_when(ctx.fault().is_none())
    }

    fn spill_all_when(&mut self, healthy: bool) -> (usize, usize) {
        let (mut spilled, mut dropped) = (0, 0);
        if let Some(session) = self.finish_write(false, true) {
            self.entries.push(session);
        }
        let entries = std::mem::take(&mut self.entries);
        if self.disk.is_none() && !entries.is_empty() {
            eprintln!(
                "session cache: no disk tier; {} resident sessions are lost",
                entries.len()
            );
        }
        for session in entries {
            if self.evict_when(healthy, session) {
                spilled += 1;
            } else {
                dropped += 1;
            }
        }
        (spilled, dropped)
    }

    /// Empties the store without writing anything to disk, for a context
    /// whose GPU state can no longer be trusted or read (a fault); a write
    /// ahead in flight is cancelled and its files deleted, a restore stopped.
    /// Returns how many sessions were dropped; the disk tier's earlier copies
    /// stay.
    pub fn drop_all(&mut self) -> usize {
        let dropped = self.len();
        // `Restoring`'s drop stops and joins.
        self.restoring = None;
        // `Writing`'s drop cancels, joins and deletes.
        self.writing = None;
        self.entries.clear();
        dropped
    }

    /// Whether [`Self::spill_when`] would write `session`.
    fn spillable_when(&self, healthy: bool, session: &Session<M>) -> bool {
        self.disk.is_some()
            && session.tokens.len() >= MIN_DISK_TOKENS
            && session.state.pos() == session.tokens.len()
            && healthy
    }

    /// Writes an evicted session to the disk tier (when there is one and the
    /// session is long enough to be worth it). Failures only cost the copy.
    /// Returns whether the session is now on disk.
    fn spill_when(&mut self, healthy: bool, session: Session<M>) -> bool {
        // A faulted context's caches are not trustworthy; the engine is about
        // to drop every session and reports that once, so do not log a
        // failure per session here.
        if !self.spillable_when(healthy, &session) {
            return false;
        }
        let Some(disk) = self.disk.as_mut() else { return false };
        let started = Instant::now();
        let n = session.tokens.len();
        let result = Plan::of(&session).and_then(|plan| {
            let Some(reserved) = disk.reserve(plan.bytes()) else {
                return Ok(None);
            };
            // SAFETY: `session` is owned here and at rest (the GPU is idle
            // on it), so the ranges stay valid and unchanged for the write.
            match unsafe { plan.write(reserved.path(), None) } {
                Ok(bytes) => disk.commit(
                    reserved,
                    &NewEntry {
                        tokens: &session.tokens,
                        images: &session.images,
                        cache_key: session.cache_key.as_deref(),
                        checkpoints: &plan.positions,
                        durable: false,
                        lineage: Some(session.lineage),
                    },
                    bytes,
                ),
                Err(error) => {
                    disk.abandon(reserved);
                    Err(error)
                }
            }
        });
        match result {
            Ok(Some(id)) => {
                eprintln!(
                    "session cache: spilled {n} tokens to disk as {id} in {:.2}s ({} entries, {:.1}/{:.1} GB on disk)",
                    started.elapsed().as_secs_f64(),
                    disk.len(),
                    disk.used_bytes() as f64 / 1e9,
                    disk.budget_bytes() as f64 / 1e9
                );
                true
            }
            Ok(None) => false,
            Err(error) => {
                eprintln!("session cache: spilling to disk failed: {error:#}");
                false
            }
        }
    }

    fn lru_index(&self) -> Option<usize> {
        self.entries.iter().enumerate().min_by_key(|(_, s)| s.last_used).map(|(i, _)| i)
    }

    /// Returns a session to the cache after a request. Its state must sit at
    /// `tokens.len()`, and `images` are the spans of the prompt it just
    /// served (which are now the lineage's: every earlier span the prompt
    /// kept is among them). Old checkpoints beyond the per-session cap are
    /// dropped (the newest are the ones the next request most likely resumes
    /// from); decode checkpoints are capped on their own, and only those the
    /// request took are kept (see the module docs). Then the store is
    /// trimmed to budget and count. A copy written
    /// ahead of what the session was before the request is stale and is
    /// deleted, as a live-end disk hit consumes its entry. Returns what the
    /// trim evicted.
    pub fn release(
        &mut self,
        ctx: &MetalContext,
        mut session: Session<M>,
        images: &[CachedImage],
        cache_key: Option<&str>,
    ) -> Evictions {
        self.evictions = Evictions::default();
        // No longer checked out, whatever happens to it below.
        session.checkout = None;
        self.collect_finished();
        if session.state.pos() != session.tokens.len() || session.tokens.is_empty() {
            return std::mem::take(&mut self.evictions);
        }
        if let DiskCopy::Written(id) =
            std::mem::replace(&mut session.disk, DiskCopy::None)
            && let Some(disk) = self.disk.as_mut()
        {
            disk.remove(&id);
        }
        session.images = images_within(images, session.tokens.len());
        session.checkpoints.retain(|c| c.pos() <= session.tokens.len());
        // A decode checkpoint at or before where this request began lies in
        // a turn the conversation has re-sent since: no prompt diverges
        // there any more. One at the live end (the generation stopped right
        // after it) duplicates the live end.
        let (start, end) = (session.request_start, session.tokens.len());
        session.checkpoints.retain(|c| !c.decode || (c.pos() > start && c.pos() < end));
        keep_newest(&mut session.checkpoints, false, self.max_checkpoints);
        keep_newest(&mut session.checkpoints, true, self.max_decode_checkpoints);
        if std::mem::take(&mut session.born) {
            if self.recent_new.len() == RECENT_NEW_SESSIONS {
                self.recent_new.pop_front();
            }
            self.recent_new.push_back(session.bytes());
        }
        self.write_ahead_stalled = false;
        self.clock = self.clock.wrapping_add(1);
        session.last_used = self.clock;
        session.last_used_ms = super::now_ms();
        session.cache_key = cache_key.map(str::to_owned);
        self.entries.push(session);
        while self.len() > self.max_sessions
            || (self.used_bytes() + self.unevictable_bytes() > self.budget_bytes
                && self.len() > 1)
        {
            if !self.evict_lru(ctx) {
                break;
            }
        }
        std::mem::take(&mut self.evictions)
    }
}

/// Which of `sessions`, in eviction order as their bytes and whether
/// evicting them writes, a write ahead writes next: the first that writes
/// before `target` bytes are free of writes. `taken` is what resident
/// sessions and those in flight hold of `budget`.
fn next_write(
    budget: usize,
    mut taken: usize,
    target: usize,
    sessions: impl IntoIterator<Item = (usize, bool)>,
) -> Option<usize> {
    for (i, (bytes, writes)) in sessions.into_iter().enumerate() {
        // None while over budget: what is over has to go first.
        if budget.checked_sub(taken).is_some_and(|room| room >= target) {
            return None;
        }
        if writes {
            return Some(i);
        }
        taken = taken.saturating_sub(bytes);
    }
    None
}

pub fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

#[cfg(test)]
#[path = "../tests/unit/serve/session.rs"]
mod tests;
