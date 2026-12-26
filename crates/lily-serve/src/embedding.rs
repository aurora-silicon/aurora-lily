//! Common embedding runtime. A single worker owns the device. The bounded
//! inbox and connection slots are independent so slow clients cannot reserve
//! the entire inference queue. Each frontend retains its own request policy.
//!
//! Cross-request batching shares [`Coalescer`], multi-dimensional [`BatchCaps`]
//! / [`BatchCost`], cancellation-aware one-shot [`ReplyTx`]/[`ReplyRx`] channels,
//! and [`finalize_embedding`] so every embedding backend preserves strict FIFO
//! order, zero-wait lone-request latency, and per-job error isolation.

use anyhow::{Context, Result};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

/// One-shot reply sender whose closed state can be checked before running GPU
/// work, so queued jobs from disconnected or cancelled callers are skipped.
pub struct ReplyTx<T> {
    tx: mpsc::SyncSender<T>,
    alive: Arc<AtomicBool>,
}

/// Receiving half of a one-shot reply channel. Dropping it marks the paired
/// [`ReplyTx`] as closed so the engine can skip the job before execution.
pub struct ReplyRx<T> {
    rx: mpsc::Receiver<T>,
    alive: Arc<AtomicBool>,
}

/// Creates a cancellation-aware one-shot reply channel for an embedding job.
pub fn reply_channel<T>() -> (ReplyTx<T>, ReplyRx<T>) {
    let (tx, rx) = mpsc::sync_channel(1);
    let alive = Arc::new(AtomicBool::new(true));
    (ReplyTx { tx, alive: Arc::clone(&alive) }, ReplyRx { rx, alive })
}

impl<T> ReplyTx<T> {
    /// Returns `true` if the paired [`ReplyRx`] has already been dropped.
    pub fn is_closed(&self) -> bool {
        !self.alive.load(Ordering::Acquire)
    }

    /// Sends the single reply value to the waiting caller.
    pub fn send(self, value: T) -> std::result::Result<(), mpsc::SendError<T>> {
        self.tx.send(value)
    }
}

impl<T> ReplyRx<T> {
    /// Blocks until the worker delivers the reply or drops the sender.
    pub fn recv(self) -> std::result::Result<T, mpsc::RecvError> {
        self.rx.recv()
    }
}

impl<T> Drop for ReplyRx<T> {
    fn drop(&mut self) {
        self.alive.store(false, Ordering::Release);
    }
}

/// Independent resource footprint of one embedding job or coalesced super-batch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BatchCost {
    pub items: usize,
    pub tokens: usize,
    pub image_patches: usize,
    pub video_frames: usize,
}

impl BatchCost {
    /// Sums two resource costs, returning `None` on arithmetic overflow.
    pub fn checked_add(self, rhs: Self) -> Option<Self> {
        Some(Self {
            items: self.items.checked_add(rhs.items)?,
            tokens: self.tokens.checked_add(rhs.tokens)?,
            image_patches: self.image_patches.checked_add(rhs.image_patches)?,
            video_frames: self.video_frames.checked_add(rhs.video_frames)?,
        })
    }
}

/// Independent per-super-batch admission ceilings guarding GPU scratch memory
/// and kernel watchdog budgets across text, image, and video workloads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchCaps {
    pub max_items: usize,
    pub max_tokens: usize,
    pub max_image_patches: usize,
    pub max_video_frames: usize,
}

impl BatchCaps {
    /// Returns `true` when every dimension of `usage` is within its ceiling.
    pub fn fits(&self, usage: BatchCost) -> bool {
        usage.items <= self.max_items
            && usage.tokens <= self.max_tokens
            && usage.image_patches <= self.max_image_patches
            && usage.video_frames <= self.max_video_frames
    }

    /// Returns `Some(combined)` when adding `next` to `current` keeps every
    /// independent dimension within its ceiling, or `None` otherwise.
    pub fn try_add(&self, current: BatchCost, next: BatchCost) -> Option<BatchCost> {
        let combined = current.checked_add(next)?;
        self.fits(combined).then_some(combined)
    }
}

/// Strict-FIFO, zero-wait cross-request batch coalescer over an `mpsc::Receiver`.
///
/// The first job is taken from `pending` (if a previous drain stopped at an
/// incompatible or over-cap job) or waited on with blocking `recv()`. Any
/// additional queued jobs are then drained immediately with non-blocking
/// `try_recv()` — never sleeping or delaying a lone request.
pub struct Coalescer<P> {
    pending: Option<P>,
}

impl<P> Default for Coalescer<P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<P> Coalescer<P> {
    pub fn new() -> Self {
        Self { pending: None }
    }

    /// Collects the next non-empty super-batch from `rx`.
    ///
    /// - Cancelled jobs (`is_cancelled_raw` / `is_cancelled_prepared`) are
    ///   dropped before preparation or execution.
    /// - Jobs that fail `prepare` are reported via `on_prepare_err` without
    ///   poisoning or stopping the rest of the batch.
    /// - The first queued job rejected by `try_admit` is stashed in
    ///   `self.pending` so strict FIFO admission order is preserved on the next
    ///   call.
    /// - Returns `None` only once `self.pending` is empty and `rx` is closed.
    #[allow(clippy::too_many_arguments)]
    pub fn next_batch<Raw, Acc, E>(
        &mut self,
        rx: &mpsc::Receiver<Raw>,
        mut is_cancelled_raw: impl FnMut(&Raw) -> bool,
        mut is_cancelled_prepared: impl FnMut(&P) -> bool,
        mut prepare: impl FnMut(Raw) -> std::result::Result<P, E>,
        mut on_prepare_err: impl FnMut(E),
        mut init_acc: impl FnMut(&P) -> Acc,
        mut try_admit: impl FnMut(&mut Acc, &P) -> bool,
    ) -> Option<Vec<P>> {
        let head = loop {
            if let Some(stashed) = self.pending.take() {
                if is_cancelled_prepared(&stashed) {
                    continue;
                }
                break stashed;
            }
            let raw = rx.recv().ok()?;
            if is_cancelled_raw(&raw) {
                continue;
            }
            match prepare(raw) {
                Ok(prepared) => break prepared,
                Err(err) => on_prepare_err(err),
            }
        };

        let mut acc = init_acc(&head);
        let mut batch = vec![head];

        while let Ok(raw) = rx.try_recv() {
            if is_cancelled_raw(&raw) {
                continue;
            }
            let prepared = match prepare(raw) {
                Ok(p) => p,
                Err(err) => {
                    on_prepare_err(err);
                    continue;
                }
            };
            if try_admit(&mut acc, &prepared) {
                batch.push(prepared);
            } else {
                self.pending = Some(prepared);
                break;
            }
        }

        Some(batch)
    }
}

/// Applies optional Matryoshka dimension truncation and f32 L2 normalization
/// to a single embedding vector.
pub fn finalize_embedding(mut v: Vec<f32>, dim: usize, renorm: bool) -> Vec<f32> {
    if v.len() > dim {
        v.truncate(dim);
    }
    if renorm {
        let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-12);
        let inv = 1.0 / norm;
        for x in &mut v {
            *x *= inv;
        }
    }
    v
}

pub(crate) fn worker<J: Send + 'static, T: Send + 'static>(
    capacity: usize,
    run: impl FnOnce(mpsc::Receiver<J>) -> T + Send + 'static,
) -> Result<(mpsc::SyncSender<J>, JoinHandle<T>)> {
    let (tx, rx) = mpsc::sync_channel(capacity);
    let thread = std::thread::Builder::new()
        .name("lily-embed-engine".into())
        .spawn(move || run(rx))
        .context("spawning the embedding engine thread")?;
    Ok((tx, thread))
}

/// Stop accepting on the shutdown wake-up connection. A guard moves into
/// each thread, returning its slot on completion, panic or spawn failure.
pub(crate) fn listen<F: Send + Sync + 'static>(
    listener: TcpListener,
    queue: usize,
    front: Arc<F>,
    stop: impl Fn() -> bool,
    mut busy: impl FnMut(TcpStream),
    handle: fn(&F, TcpStream),
) -> Arc<AtomicUsize> {
    let connections = Arc::new(AtomicUsize::new(0));
    let limit = super::max_connections(queue);
    for stream in listener.incoming() {
        if stop() {
            break;
        }
        let stream = match stream {
            Ok(s) => s,
            Err(error) => {
                eprintln!("accept error: {error}");
                std::thread::sleep(Duration::from_millis(20));
                continue;
            }
        };
        let Some(slot) = super::take_connection_slot(&connections, limit) else {
            busy(stream);
            continue;
        };
        let front = front.clone();
        if let Err(error) = std::thread::Builder::new()
            .name("lily-embed-http".into())
            .spawn(move || {
                let _slot = slot;
                handle(&front, stream);
            })
        {
            eprintln!("failed to spawn connection thread: {error}");
        }
    }
    connections
}
