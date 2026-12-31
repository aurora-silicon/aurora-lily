//! Bound open connections and in-flight body bytes before work enters the engine.
//! Both reservations follow their owners and are returned on drop.

use super::{ImagePolicy, http, unread_status};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::time::{Duration, Instant};

/// A request body's allowance per image the context can hold
/// ([`max_request_bytes`]). Agent clients resend every image of the history
/// as base64 on every turn, about 2.5 MB per 2000 x 1182 screenshot (an
/// image the default pixel cap passes nearly untouched, about 2 000 tokens),
/// so 32 MiB refused a session after a dozen of them.
const BODY_BYTES_PER_IMAGE: usize = 4 << 20;
/// A request body's allowance besides its images: the prompt text, tool
/// schemas and JSON around them, which the context bounds far below this.
pub(super) const BODY_BYTES_TEXT: usize = 32 << 20;
/// No request body is larger than this, whatever the context.
pub(super) const BODY_BYTES_CEILING: usize = 1 << 30;
/// Request bodies held in memory at once, across connections, in units of
/// the largest one: a body that would take more gets 503.
pub(super) const BODIES_IN_FLIGHT: usize = 4;
/// Open connections beyond `--queue` (the dashboard's polls, `/health`,
/// requests decoding); past the limit a connection gets 503 at once.
const EXTRA_CONNECTIONS: usize = 64;
/// The largest request body: [`BODY_BYTES_TEXT`] plus, when images are
/// accepted, [`BODY_BYTES_PER_IMAGE`] for every image of the largest size
/// (`max_pixels`) the context of `max_seq` tokens holds, at most
/// [`BODY_BYTES_CEILING`]. The default 131 072-token context with the
/// default 2 048-token image cap takes 288 MiB.
pub(super) fn max_request_bytes(max_seq: usize, images: &ImagePolicy) -> usize {
    use lily::qwen4exp::image::FACTOR;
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
pub(super) fn max_connections(queue: usize) -> usize {
    queue.saturating_mul(2).saturating_add(EXTRA_CONNECTIONS)
}

/// One of the connection slots counted in its counter, given back on drop:
/// when the connection's thread ends, a panic included.
pub(super) struct ConnectionSlot(Arc<AtomicUsize>);

impl Drop for ConnectionSlot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Takes one of `limit` connection slots counted in `open`; `None` when all
/// are taken (the caller answers 503).
pub(super) fn take_connection_slot(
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
pub(super) struct RefusalLog {
    last: Option<Instant>,
    unlogged: usize,
}

impl RefusalLog {
    /// Counts a refusal at `now`. `Some` when a line is due, with the
    /// refusals that went unlogged since the last one.
    pub(super) fn due(&mut self, now: Instant) -> Option<usize> {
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
#[derive(Clone)]
pub(super) struct BodyBudget {
    used: Arc<AtomicUsize>,
    limit: usize,
}

/// One request's bytes in a [`BodyBudget`], given back on drop. Own a
/// handle to the counter so speech jobs can take the hold across threads.
pub(super) struct BodyHeld {
    budget: BodyBudget,
    bytes: usize,
}

impl BodyBudget {
    #[cfg(test)]
    pub(super) fn used(&self) -> usize {
        self.used.load(Ordering::Acquire)
    }
    pub(super) fn new(limit: usize) -> Self {
        Self { used: Arc::new(AtomicUsize::new(0)), limit }
    }

    /// A request's hold on the budget, empty until it [`BodyHeld::grow`]s.
    pub(super) fn hold(&self) -> BodyHeld {
        BodyHeld { budget: self.clone(), bytes: 0 }
    }
}

impl BodyHeld {
    /// Takes `bytes` more; false (and nothing taken) when that would take
    /// the budget past its limit.
    pub(super) fn grow(&mut self, bytes: usize) -> bool {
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

impl Drop for BodyHeld {
    fn drop(&mut self) {
        self.budget.used.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

/// Reads the body of `request`, taking its bytes from `budget` as they
/// arrive; the status and message to refuse it with otherwise (503 when the
/// budget has no room for the next bytes, 408 past the request's deadline).
pub(super) fn read_body(
    budget: &BodyBudget,
    request: &mut http::Request,
    body: http::Body,
) -> Result<BodyHeld, (u16, &'static str, String)> {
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
pub(super) fn release_body(request: &mut http::Request, held: BodyHeld) {
    request.body = Vec::new();
    drop(held);
}
