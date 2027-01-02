//! The model-agnostic surface the generator, session cache, and API server
//! drive. Each supported architecture implements it over its own state and
//! scratch types; `serve::run` picks the implementation from the checkpoint's
//! `model_type`.

pub(crate) mod batch;
pub(crate) mod cache;
pub(crate) mod calibration;
pub(crate) mod checkpoint;
pub(crate) mod draft_vocab;
pub mod media;
pub mod memory;
pub mod ngram;
pub mod prefill;
pub(crate) mod proposals;
pub(crate) mod rows;
pub mod scheduling;
pub mod sidecar;
#[cfg(target_os = "linux")]
mod tune;

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use anyhow::Result;

use crate::kernels::sample::{SamplerScratch, SamplingParams};
use crate::metal::{EncodedPass, MetalContext, PassTiming, PendingPass, SharedEvent};
use crate::tensor::Tensor;

/// Only the server and benchmark opt into startup probes. Tools checking
/// reference logits and tests can still call the unmodified loader directly.
pub fn load_for_inference<M: LanguageModel>(
    ctx: &mut MetalContext,
    dir: &Path,
    options: &LoadOptions,
) -> Result<M> {
    #[cfg(target_os = "linux")]
    if let Some(cache) = tune::Cache::open(ctx, dir, options) {
        // The kernel probe also reads weights, before M::load takes the lock.
        crate::instance::acquire()?;
        cache.kernels(ctx, dir)?;
        let mut model = M::load(ctx, dir, options)?;
        cache.model(ctx, &mut model)?;
        return Ok(model);
    }
    M::load(ctx, dir, options)
}

/// One piece of a persisted layout (a disk-tier file): bytes the layout
/// computes, such as a position header, or a range of a shared-storage
/// buffer that holds cache rows or recurrent state.
///
/// A layout lets the session cache write a parked session from another
/// thread: the writer gets addresses and lengths, never the buffers'
/// handles (which are `Rc`s owned by the engine thread), and writes them
/// with [`write_layout`] under that function's contract.
pub enum Segment {
    Bytes(Vec<u8>),
    Host(HostRange),
}

/// An address and a length inside a shared-storage buffer.
#[derive(Clone, Copy)]
pub struct HostRange {
    ptr: *const u8,
    len: usize,
}

// SAFETY: a plain address and length; reading through it is `write_layout`'s
// contract, which the caller upholds on whichever thread it runs.
unsafe impl Send for HostRange {}

impl Segment {
    /// The bytes of `t` (honouring a view's offset), by address.
    pub fn tensor(t: &Tensor) -> Self {
        Self::host(t.contents())
    }

    /// `bytes` by address: the segment reads them again when written.
    pub fn host(bytes: &[u8]) -> Self {
        Self::Host(HostRange { ptr: bytes.as_ptr(), len: bytes.len() })
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Bytes(bytes) => bytes.len(),
            Self::Host(range) => range.len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The most a layout is written or read in one go. Cancellation is checked
/// between pieces.
const PIECE: usize = 8 << 20;

/// [`HostRange`] for a thread that writes the bytes ([`StateFill::read`]).
#[derive(Clone, Copy)]
struct HostRangeMut {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: a plain address and length; writing through it is
// `StateFill::read`'s contract, which the caller upholds on whichever thread
// it runs.
unsafe impl Send for HostRangeMut {}

impl HostRangeMut {
    /// The range in pieces of at most [`PIECE`] bytes.
    fn pieces(self) -> impl Iterator<Item = Self> {
        (0..self.len).step_by(PIECE).map(move |at| Self {
            // SAFETY: `at` is below the range's length.
            ptr: unsafe { self.ptr.add(at) },
            len: PIECE.min(self.len - at),
        })
    }
}

/// Where one region of a per-token cache file goes: contiguous bytes of a
/// state's buffer, then `skip` bytes of the file that the state does not
/// want (the region's rows past the restored prefix).
pub struct FileRegion {
    dst: HostRangeMut,
    skip: u64,
}

impl FileRegion {
    /// A region for `dst`, by address: [`StateFill::read`] writes it later.
    pub fn new(dst: &mut [u8], skip: u64) -> Self {
        Self { dst: HostRangeMut { ptr: dst.as_mut_ptr(), len: dst.len() }, skip }
    }
}

/// The host work left on a state from [`new_state_to_fill`], by address, so
/// that a thread without the buffers' handles can do it: the zero fill of
/// the large new buffers, then the per-token rows from a prefix file.
pub struct StateFill {
    zero: Vec<HostRangeMut>,
    regions: Vec<FileRegion>,
}

impl StateFill {
    /// A fill of `regions` alone, over memory that is initialized already.
    pub fn of(regions: Vec<FileRegion>) -> Self {
        Self { zero: Vec::new(), regions }
    }

    /// Zeroes the new buffers and reads the prefix file into them. Returns
    /// `false` as soon as `stop` does not want the state any more (asked
    /// between pieces of at most 8 MB), which leaves it partly filled. A
    /// file of another length than the layout fails before anything of it
    /// is read, as it would shift every region after the first wrong one.
    ///
    /// # Safety
    ///
    /// The state the fill was made for must stay allocated, and neither the
    /// GPU nor any other thread may touch its buffers, until this returns.
    pub unsafe fn read(&self, file: File, stop: &dyn Fn() -> bool) -> Result<bool> {
        let want: u64 = self.regions.iter().map(|r| r.dst.len as u64 + r.skip).sum();
        let len = file.metadata()?.len();
        anyhow::ensure!(len == want, "prefix file holds {len} bytes, not {want}");
        for piece in self.zero.iter().flat_map(|range| range.pieces()) {
            if stop() {
                return Ok(false);
            }
            // SAFETY: inside a live buffer nobody else touches (the contract).
            unsafe { piece.ptr.write_bytes(0, piece.len) };
        }
        let mut r = BufReader::with_capacity(PIECE, file);
        for region in &self.regions {
            for piece in region.dst.pieces() {
                if stop() {
                    return Ok(false);
                }
                // SAFETY: as above, and initialized: zeroed just now, or
                // when it was allocated. The slice ends with the read.
                r.read_exact(unsafe {
                    std::slice::from_raw_parts_mut(piece.ptr, piece.len)
                })?;
            }
            r.seek_relative(i64::try_from(region.skip)?)?;
        }
        Ok(true)
    }
}

/// A new state with room for `capacity` tokens whose first `tokens` come
/// from a prefix file written for `written` tokens, without the slow host
/// work: [`StateFill::read`] does that, on any thread, and nothing may use
/// the state before it returned `true`. [`DecodeStateApi::restore`] follows.
pub fn new_state_to_fill<M: LanguageModel>(
    ctx: &MetalContext,
    model: &M,
    capacity: usize,
    written: usize,
    tokens: usize,
) -> Result<(M::State, StateFill)> {
    // Declared first, so that on an error the state goes before it.
    let zeroing = ctx.defer_zeroing()?;
    let mut state = model.new_state(ctx, capacity)?;
    let regions = state.prefix_fill(ctx, written, tokens)?;
    let zero = zeroing
        .finish()
        .into_iter()
        .map(|(ptr, len)| HostRangeMut { ptr: ptr.as_ptr().cast(), len })
        .collect();
    Ok((state, StateFill { zero, regions }))
}

/// One walk over the model's per-token stores serves both directions of
/// the disk tier. A reader may have much less capacity than the writer.
/// Only the retained rows need to fit in memory, while the tail must come
/// from the original file geometry even for the very last region.
pub struct PrefixVisitor<'a> {
    target: PrefixTarget<'a>,
}

enum PrefixTarget<'a> {
    Layout(&'a mut Vec<Segment>),
    Read(&'a mut dyn Read),
    Fill(&'a mut Vec<FileRegion>),
}

impl PrefixVisitor<'_> {
    /// Visit `rows` contiguous rows of `width` elements starting at row
    /// `first` in the local tensor. The file has another `skip` rows of
    /// this region before the next head or store.
    pub fn rows(
        &mut self,
        store: &Tensor,
        first: usize,
        rows: usize,
        skip: usize,
        width: usize,
    ) -> Result<()> {
        anyhow::ensure!(
            width > 0
                && first
                    .checked_add(rows)
                    .is_some_and(|end| end <= store.numel() / width),
            "prefix region exceeds its tensor"
        );
        let view = store.view(first * width, &[rows, width])?;
        let tail = skip
            .checked_mul(width)
            .and_then(|n| n.checked_mul(store.dtype().size()))
            .ok_or_else(|| anyhow::anyhow!("prefix tail size overflow"))?
            as u64;
        match &mut self.target {
            PrefixTarget::Layout(out) => {
                anyhow::ensure!(skip == 0, "a prefix writer cannot skip rows");
                out.push(Segment::tensor(&view));
            }
            PrefixTarget::Read(r) => {
                view.fill_from(*r)?;
                if skip != 0 {
                    let skipped =
                        std::io::copy(&mut r.take(tail), &mut std::io::sink())?;
                    anyhow::ensure!(
                        skipped == tail,
                        "prefix file ends {} bytes early",
                        tail - skipped
                    );
                }
            }
            PrefixTarget::Fill(out) => out.push(FileRegion {
                dst: HostRangeMut { ptr: view.unzeroed_ptr(), len: view.byte_len() },
                skip: tail,
            }),
        }
        Ok(())
    }
}

/// A length mismatch can shift every region after the first wrong one.
/// Check the end of a complete file, including a partial prefix's last skip.
pub(crate) fn expect_layout_end(r: &mut dyn Read, kind: &str) -> Result<()> {
    anyhow::ensure!(r.read(&mut [0])? == 0, "{kind} layout holds bytes past its end");
    Ok(())
}

/// Bytes a layout writes, total.
pub fn layout_len(segments: &[Segment]) -> usize {
    segments.iter().map(Segment::len).sum()
}

/// Writes `segments` to `w` in order, in pieces of at most 8 MB, stopping
/// with an error between pieces once `cancel` is set.
///
/// # Safety
///
/// Every [`Segment::Host`] range must stay allocated, and neither the GPU
/// nor the host may write it, until this returns: the owner of the buffers
/// (a session parked for the write, or the state or snapshot a caller holds
/// borrowed for the call) keeps them alive and idle meanwhile.
pub unsafe fn write_layout(
    segments: &[Segment],
    w: &mut dyn std::io::Write,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<()> {
    for segment in segments {
        let bytes: &[u8] = match segment {
            Segment::Bytes(bytes) => bytes,
            // SAFETY: the caller's contract above.
            Segment::Host(r) => unsafe { std::slice::from_raw_parts(r.ptr, r.len) },
        };
        for piece in bytes.chunks(PIECE) {
            if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
                anyhow::bail!("cancelled");
            }
            w.write_all(piece)?;
        }
    }
    Ok(())
}

/// Whether two layouts write the same bytes (however they are split into
/// segments).
///
/// # Safety
///
/// [`write_layout`]'s, for both.
pub unsafe fn layouts_equal(a: &[Segment], b: &[Segment]) -> bool {
    fn bytes(s: &Segment) -> &[u8] {
        match s {
            Segment::Bytes(bytes) => bytes,
            // SAFETY: the caller's contract.
            Segment::Host(r) => unsafe { std::slice::from_raw_parts(r.ptr, r.len) },
        }
    }
    let (mut ia, mut ib) = (a.iter().map(bytes), b.iter().map(bytes));
    let (mut ca, mut cb): (&[u8], &[u8]) = (&[], &[]);
    loop {
        while ca.is_empty() {
            match ia.next() {
                Some(s) => ca = s,
                None => break,
            }
        }
        while cb.is_empty() {
            match ib.next() {
                Some(s) => cb = s,
                None => break,
            }
        }
        if ca.is_empty() || cb.is_empty() {
            return ca.is_empty() && cb.is_empty();
        }
        let n = ca.len().min(cb.len());
        if ca[..n] != cb[..n] {
            return false;
        }
        (ca, cb) = (&ca[n..], &cb[n..]);
    }
}

/// A copy of the recurrent part of a decode state (everything that is not a
/// per-token cache) at one position. Together with the per-token caches that
/// are still in place up to that position it lets a state resume from there.
pub trait SnapshotApi {
    /// Tokens fed when the snapshot was taken.
    fn pos(&self) -> usize;
    /// GPU bytes the snapshot holds.
    fn bytes(&self) -> usize;
    /// The serialized snapshot as a layout (for the on-disk session tier;
    /// models that support it also implement
    /// [`crate::engine::Persistence::read_snapshot`]). The host ranges point into the
    /// snapshot's own buffers.
    fn layout(&self) -> Result<Vec<Segment>> {
        anyhow::bail!("this model does not persist sessions")
    }
    /// Serializes the snapshot: [`Self::layout`], written. GPU idle.
    fn write_to(&self, w: &mut dyn std::io::Write) -> Result<()> {
        let layout = self.layout()?;
        // SAFETY: the ranges point into `self`'s buffers, borrowed for the
        // call; nothing writes a snapshot after it was taken.
        unsafe { write_layout(&layout, w, None) }
    }
}

/// Per-session recurrent/cache state.
pub trait DecodeStateApi: Sized {
    type Snapshot: SnapshotApi;

    /// Tokens fed so far.
    fn pos(&self) -> usize;

    /// Records that `n` more tokens were fed (the caller committed the
    /// passes that write them).
    fn advance(&mut self, n: usize);

    /// Record a committed batch step. Some graphs also advance auxiliary
    /// caches that ordinary single-token decode does not maintain.
    fn advance_batch(&mut self) {
        self.advance(1);
    }

    /// Sets what every token fed from now on adds to its sequence index to
    /// get its rotary position: the prompt's `rope_delta`
    /// ([`crate::engine::media::Positions`]), 0 for text. A pure function of the
    /// prompt, so the engine sets it whenever it acquires a session, and a
    /// resumed session decodes at the right positions whatever state it was
    /// restored from. Models without image positions accept only 0.
    fn set_rope_delta(&mut self, delta: i64) -> Result<()> {
        anyhow::ensure!(
            delta == 0,
            "this model has no image positions (rope delta {delta})"
        );
        Ok(())
    }

    /// Returns to position zero so the buffers can be recycled. The GPU must
    /// be idle on this state's buffers.
    fn reset(&mut self) -> Result<()>;

    /// Tokens the per-token caches can hold before [`Self::ensure_capacity`]
    /// has to grow them.
    fn capacity(&self) -> usize;

    /// Grows the per-token caches to hold at least `tokens`, copying the
    /// live prefix. The GPU must be idle on this state's buffers.
    fn ensure_capacity(&mut self, ctx: &MetalContext, tokens: usize) -> Result<()>;

    /// GPU bytes this state holds (caches at capacity plus recurrent state).
    fn bytes(&self) -> usize;

    /// Copies the recurrent state at the current position. GPU idle.
    fn snapshot(&self, ctx: &MetalContext) -> Result<Self::Snapshot>;

    /// The snapshot [`Self::snapshot`] would have taken at `pos`, a few
    /// tokens behind the current position, made from what the state still
    /// holds; `None` when it holds too little. `fed_from` is where the
    /// caller began feeding this state: the position it was restored,
    /// forked or created at, everything from there to the current position
    /// fed since. The session cache takes a chat prompt's checkpoint where a
    /// follow-up's re-rendered history leaves the prompt (the generation
    /// header), without stopping the prefill there. The default, for state
    /// that keeps no history (a recurrent state), is `None`. GPU idle.
    fn snapshot_at(
        &self,
        ctx: &MetalContext,
        pos: usize,
        fed_from: usize,
    ) -> Result<Option<Self::Snapshot>> {
        let _ = (ctx, pos, fed_from);
        Ok(None)
    }

    /// Whether [`Self::snapshot_at`] can return a snapshot at all. The
    /// session cache decides where a prompt's checkpoint goes, and prunes
    /// for it, before it takes the snapshot; a state that never takes one
    /// back keeps its checkpoint at the prompt end.
    fn can_snapshot_at(&self) -> bool {
        false
    }

    /// Rewinds to `snapshot`'s position: recurrent state from the snapshot,
    /// per-token caches kept (they are valid up to that position). GPU idle.
    fn restore(&mut self, ctx: &MetalContext, snapshot: &Self::Snapshot) -> Result<()>;

    /// Copies the first `tokens` entries of every per-token cache from
    /// `from` (which must have fed at least that many). GPU idle; the caller
    /// follows up with [`Self::restore`] to set the recurrent part and position.
    fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()>;

    /// Visit each per-token store in persistence order, using `tokens` for
    /// local rows and `written` for the file's rows. Writers pass equal
    /// counts. The GPU must be idle on the state's buffers.
    fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        let _ = (tokens, written, visitor);
        anyhow::bail!("this model does not persist sessions")
    }

    /// The first `tokens` entries of every per-token cache as a layout, in
    /// the order [`Self::read_prefix`] expects. The host ranges point into
    /// this state's buffers.
    fn prefix_layout(&self, tokens: usize) -> Result<Vec<Segment>> {
        anyhow::ensure!(tokens <= self.pos(), "prefix exceeds live state");
        let mut out = Vec::new();
        let mut visitor = PrefixVisitor { target: PrefixTarget::Layout(&mut out) };
        self.visit_prefix(tokens, tokens, &mut visitor)?;
        Ok(out)
    }

    /// The recurrent state at the current position as a layout, exactly the
    /// bytes a [`Self::snapshot`] taken now would write, read from this
    /// state's own buffers instead of a copy: a state at rest that nothing
    /// feeds can be persisted without allocating a snapshot.
    fn live_layout(&self) -> Result<Vec<Segment>> {
        anyhow::bail!("this model does not persist sessions")
    }

    /// Streams the first `tokens` entries of every per-token cache to `w`:
    /// [`Self::prefix_layout`], written. GPU idle.
    fn write_prefix(&self, tokens: usize, w: &mut dyn std::io::Write) -> Result<()> {
        let layout = self.prefix_layout(tokens)?;
        // SAFETY: the ranges point into `self`'s buffers, borrowed for the
        // call, and the GPU is idle on them (the contract above).
        unsafe { write_layout(&layout, w, None) }
    }

    /// Fills the first `tokens` entries of every per-token cache from `r`,
    /// which holds what [`Self::write_prefix`] wrote for `written` tokens
    /// (`tokens <= written`): the layout is region by region, so a reader
    /// that wants a shorter prefix has to skip each region's tail rather
    /// than stop early. Grows the capacity as needed. GPU idle; follow up
    /// with [`Self::restore`].
    fn read_prefix(
        &mut self,
        ctx: &MetalContext,
        written: usize,
        tokens: usize,
        r: &mut dyn std::io::Read,
    ) -> Result<()> {
        anyhow::ensure!(
            tokens <= written,
            "prefix of {tokens} tokens from a layout of {written}"
        );
        self.ensure_capacity(ctx, tokens)?;
        let mut visitor = PrefixVisitor { target: PrefixTarget::Read(r) };
        self.visit_prefix(tokens, written, &mut visitor)?;
        expect_layout_end(r, "prefix")
    }

    /// [`Self::read_prefix`] as a list of where each region of the file
    /// goes, for [`new_state_to_fill`]. Grows the capacity as needed; the
    /// addresses hold until the state grows again or is dropped.
    fn prefix_fill(
        &mut self,
        ctx: &MetalContext,
        written: usize,
        tokens: usize,
    ) -> Result<Vec<FileRegion>> {
        anyhow::ensure!(
            tokens <= written,
            "prefix of {tokens} tokens from a layout of {written}"
        );
        self.ensure_capacity(ctx, tokens)?;
        let mut out = Vec::new();
        let mut visitor = PrefixVisitor { target: PrefixTarget::Fill(&mut out) };
        self.visit_prefix(tokens, written, &mut visitor)?;
        Ok(out)
    }
}

/// Per-engine intermediates.
pub trait ScratchApi {
    /// Diagnostics: an event the GPU raises when a parked step reaches its
    /// wait (`LILY_PROBE_ARRIVAL`), if the model provides one.
    fn arrival_probe(&self) -> Option<&SharedEvent> {
        None
    }

    /// Diagnostics: an event the GPU raises right after that wait.
    fn resumed_probe(&self) -> Option<&SharedEvent> {
        None
    }

    /// `U32[2]`: the ping-pong slots the in-graph sampler writes tokens to.
    fn next_token(&self) -> &Tensor;
    /// `F32[vocab]`: the logits of the most recent step (prefill leaves the
    /// last prompt token's). Host reads need an idle GPU.
    fn logits(&self) -> &Tensor;
    /// Clears per-request sampler state (the repetition histogram). GPU idle.
    fn begin_request(&self);
    /// The sampler a draw of `slot` uses, for [`crate::constraint::arm`] to
    /// mask; `None` where the model's draws cannot be masked.
    fn sampler(&self, _slot: CountsSlot) -> Option<&SamplerScratch> {
        None
    }
    /// Model-specific diagnostics of the most recent step for probes
    /// (e.g. the sparse-attention block selection). Host reads need an idle GPU.
    fn debug_json(&self) -> Result<serde_json::Value> {
        Ok(serde_json::Value::Null)
    }
}

/// Whether to load a checkpoint's vision tower.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum VisionMode {
    /// Load the tower when the checkpoint carries one (default).
    #[default]
    Auto,
    /// Leave it on disk and save its memory; image requests are refused.
    Off,
}

impl std::str::FromStr for VisionMode {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "auto" => Ok(Self::Auto),
            "off" => Ok(Self::Off),
            other => anyhow::bail!("unknown vision mode {other:?}; use auto or off"),
        }
    }
}

/// Resolves `--vision <auto|off>` and `--no-vision` into a single [`VisionMode`].
///
/// Passing `--no-vision` together with an explicit `--vision auto` is rejected;
/// `--no-vision` alone or paired with `--vision off` returns [`VisionMode::Off`].
pub fn resolve_vision_mode(
    vision: Option<VisionMode>,
    no_vision: bool,
) -> Result<VisionMode> {
    if no_vision {
        anyhow::ensure!(
            vision != Some(VisionMode::Auto),
            "--no-vision cannot be combined with --vision auto"
        );
        return Ok(VisionMode::Off);
    }
    Ok(vision.unwrap_or(VisionMode::Auto))
}

/// What became of the vision tower at load, for the startup log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionTower {
    /// The checkpoint does not carry one.
    Absent,
    /// The checkpoint carries one and [`VisionMode::Off`] skipped it.
    Off,
    /// Resident on the GPU.
    Loaded { bytes: usize, blocks: usize },
}

/// `--memory-limit-gb` in bytes for `LoadOptions::memory_limit`, refusing
/// the old `--memory-gb` (`retired`), which meant the machine's memory and
/// is now `LILY_MEMORY_GB`, instead of reading it as a limit.
pub fn memory_limit_bytes(
    limit_gb: Option<f64>,
    retired: Option<f64>,
) -> anyhow::Result<Option<u64>> {
    if let Some(gb) = retired {
        anyhow::bail!(
            "--memory-gb {gb} is gone: --memory-limit-gb {gb} caps what lily uses (the plan still keeps \
             its 12 GB reserve free), LILY_MEMORY_GB={gb} plans as if the machine had {gb} GB \
             (trying the small-machine mode on a bigger machine)"
        );
    }
    limit_gb
        .map(|gb| {
            anyhow::ensure!(
                gb.is_finite() && gb > 0.0,
                "--memory-limit-gb {gb}: a positive size in GB"
            );
            Ok((gb * (1u64 << 30) as f64) as u64)
        })
        .transpose()
}

/// Engine-wide load options; architectures ignore what does not apply.
#[derive(Clone, Debug, Default)]
pub struct LoadOptions {
    /// Where the Qwen3.8-Flash-Next n-gram table lives.
    pub ngram_storage: crate::engine::ngram::NgramStorage,
    /// Draft tokens per speculative step; `0` leaves the draft head unloaded.
    pub mtp_drafts: usize,
    /// Whether to load the vision tower when the checkpoint has one.
    pub vision: VisionMode,
    /// Routed experts kept on the GPU at once, for machines that cannot hold
    /// them all (`docs/low-ram-experts.md`); `None` loads every expert as
    /// its layer's own stack. `LILY_EXPERT_SLOTS` overrides it.
    pub expert_slots: Option<usize>,
    /// The usage counts (`lily-experts` output) that place experts in the
    /// cache; `None` looks for `expert-usage.json` next to the checkpoint
    /// and falls back to uniform. `LILY_EXPERT_USAGE` overrides it.
    pub expert_usage: Option<std::path::PathBuf>,
    /// The most the process should take, in bytes (`--memory-limit-gb`);
    /// `None` plans from the machine's memory alone. It only lowers what
    /// the plan would use: below what the checkpoint needs, the routed
    /// experts are cached and served from disk (`docs/low-ram-experts.md`).
    /// `LILY_MEMORY_GB` stands in for the machine's memory, not for this.
    pub memory_limit: Option<u64>,
    /// Where the expert cache persists the usage it measures while serving
    /// (the loader prefers this file, when present, over the shipped
    /// ranking); `None` persists nothing. `LILY_EXPERT_USAGE_OUT` overrides
    /// it.
    pub expert_usage_out: Option<std::path::PathBuf>,
    /// The server's requested session for expert planning. The automatic
    /// native plan reserves it in full. GGUF sizes the expert slab using
    /// this context and the configured snapshot count, then fits the final
    /// context. Benchmarks and probes leave this unset.
    pub session_context: Option<memory::SessionContext>,
    /// The attention K/V caches' element format (`--kv-cache`).
    pub kv_format: crate::kernels::attention::KvFormat,
    /// Storage format for cached GDN recurrent-state checkpoints (`--cached-states`).
    pub cached_states: crate::kernels::state_codec::CachedStates,
    /// For a Qwen3.8-Flash-Next GGUF: a lily checkpoint of the model whose
    /// 4-bit n-gram table is paged in place of the file's BF16 one
    /// (`--ngram-checkpoint`; `LILY_NGRAM_TABLE` when `None`).
    pub ngram_checkpoint: Option<std::path::PathBuf>,
    /// Optional multimodal projector GGUF (`--mmproj`) for GGUF checkpoints
    /// whose vision tower lives in a companion file (Qwen4/Qwen3.8 GGUFs and
    /// EmbeddingGemma 2). `None` auto-discovers beside the model when
    /// `vision == VisionMode::Auto`.
    pub mmproj: Option<std::path::PathBuf>,
    /// Optional DFlash2 parallel block-diffusion draft checkpoint directory
    /// (`--dflash2`; `LILY_DFLASH2` when `None`), replacing the checkpoint's
    /// built-in MTP head on Qwen4-35B-A3B.
    pub dflash2: Option<std::path::PathBuf>,
    /// Optional Adaptive-Looped-Qwen4 core sidecar (`--loop-sidecar`;
    /// `LILY_LOOP_SIDECAR` when `None`).
    pub loop_sidecar: Option<crate::engine::sidecar::LoopSidecarOptions>,
    /// Snapshots one server session may hold: its prompt checkpoints, plus
    /// its decode checkpoints when those are on. Qwen4 GGUF and Gemma 4
    /// fit the context around them. When omitted, the final GGUF context
    /// fit uses the server defaults. A supplied session reservation still
    /// sets the snapshot count for the preliminary GGUF expert estimate.
    pub session_checkpoints: Option<usize>,
    /// Repack `Q8_0` projection weights into 16x32 NAX tile layout at load
    /// time (`--repack-q8`; `LILY_REPACK_Q8=1`). Adds ~1-2s to load time for
    /// coalesced `U32x4` vector loads during Ozaki NAX decode/verify and
    /// zero-SMEM prefill GEMM with zero extra steady-state memory.
    pub repack_q8: bool,
    /// Repack `Q4_K` projection weights into 16x32 NAX tile layout at load
    /// time (`--repack-q4k`; `LILY_REPACK_Q4K=1`). Enables the INT8 NAX
    /// prefill GEMM and pure-FP32 M=1 repacked GEMV (`m > 1` GEMV currently
    /// loops the M=1 kernel) at ~11% extra steady-state weight memory
    /// (320-byte tiles vs 288-byte raw `Q4_K` blocks per 16x32 tile).
    pub repack_q4k: bool,
    /// Optional runtime LoRA adapter directory (`--lora <DIR>`): PEFT
    /// (`adapter_config.json` + `adapter_model.safetensors`) or MLX-LM
    /// (`adapter_config.json` + `adapters.safetensors`).
    pub lora: Option<std::path::PathBuf>,
}

/// Which draw a decode pass ends with.
#[derive(Clone, Copy, Debug)]
pub struct Draw<'p> {
    pub params: &'p SamplingParams,
    /// Index of this draw within the request (the RNG counter).
    pub step: usize,
}

/// Submit a step with a known input in one of the two draw slots. The
/// caller has waited for the previous draw. Tools that do not encode ahead
/// must still run adaptive multi-pass models with the server's protocol.
pub fn submit_decode<'a, M: LanguageModel>(
    model: &M,
    ctx: &'a MetalContext,
    state: &mut M::State,
    scratch: &M::Scratch,
    slot: usize,
    token: u32,
    draw: Draw<'_>,
) -> Result<PendingPass<'a>> {
    anyhow::ensure!(slot < 2, "invalid draw slot {slot}");
    if model.uses_adaptive_decode()
        && let Some(pass) = model.run_adaptive_decode_step(
            ctx,
            state,
            scratch,
            slot,
            1 - slot,
            token,
            draw,
        )?
    {
        return Ok(pass);
    }
    let encoded =
        model.encode_decode_step(ctx, state, scratch, slot, 1 - slot, draw)?;
    model.prepare_step_inputs(state, scratch, token)?;
    let pending = encoded.commit()?;
    state.advance(1);
    Ok(pending)
}

/// Where the wall time of one batched decode step went
/// ([`crate::engine::Scheduling::decode_rows_timed`], or a step committed with `timed`
/// set): host marks and the pass's GPU span, all in seconds on the clock of
/// [`crate::metal::host_secs`], so marks and GPU times subtract. A
/// diagnostic for `lily-bench --batch-rows`; the server never asks for it.
///
/// A step committed unparked passes the marks in field order. A parked step
/// ([`crate::engine::Scheduling::park_rows`]) is encoded and committed (`began` to
/// `committed`) while the step before it runs, and its n-gram rows are
/// staged only once that step's draws were read (`parked_staging` to
/// `staged`, the release).
#[derive(Clone, Copy, Debug)]
pub struct RowsStepTiming {
    /// The step began (before any host input was written; for a parked
    /// step, before it was encoded).
    pub began: f64,
    /// The rows' token ids and n-gram inputs were staged; for a parked step,
    /// its n-gram rows were staged and it was released.
    pub staged: f64,
    /// The pass was encoded.
    pub encoded: f64,
    /// The pass was committed.
    pub committed: f64,
    pub gpu: PassTiming,
    /// The host woke from the wait for the pass.
    pub woke: f64,
    /// The draws were read back: the step is over.
    pub ended: f64,
    /// A parked step only: the host began the release (after
    /// reading the previous step's draws). `None` for an unparked step.
    pub parked_staging: Option<f64>,
}

/// [`RowsStepTiming`] as durations in milliseconds. For an unparked step
/// each phase is one interval of the step, so they add up to its wall time,
/// except that the submission gap and the wake-up are measured against the
/// GPU's clock marks and come out slightly negative when the GPU started
/// before `commit` returned. For a parked step the encoding and the commit
/// overlap the step before it, so the phases do not add up to anything.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowsStepPhases {
    /// Writing the ids and staging the n-gram rows (paged: copied by the
    /// host out of the page cache); for a parked step, staging its n-gram
    /// rows and releasing it.
    pub stage_ms: f64,
    /// Encoding the pass on the host (serial: nothing runs on the GPU
    /// unless a step is in flight ahead of it).
    pub encode_ms: f64,
    pub commit_ms: f64,
    /// From `commit` returning to the GPU starting the pass. For a parked
    /// step, from its release to the GPU starting it: negative, since the
    /// pass starts once the step ahead of it ends and runs up to its wait
    /// while the host reads that step's draws and stages.
    pub submit_ms: f64,
    /// The pass's GPU span; for a parked step it includes any time it
    /// waited for its release.
    pub gpu_ms: f64,
    /// From the GPU's end to the host waking.
    pub wake_ms: f64,
    /// Reading the draws back.
    pub finish_ms: f64,
}

impl RowsStepTiming {
    pub fn phases(&self) -> RowsStepPhases {
        let ms = |from: f64, to: f64| (to - from) * 1e3;
        let (stage_ms, encode_ms, submit_ms) = match self.parked_staging {
            None => (
                ms(self.began, self.staged),
                ms(self.staged, self.encoded),
                ms(self.committed, self.gpu.gpu_start_secs),
            ),
            Some(staging) => (
                ms(staging, self.staged),
                ms(self.began, self.encoded),
                ms(self.staged, self.gpu.gpu_start_secs),
            ),
        };
        RowsStepPhases {
            stage_ms,
            encode_ms,
            commit_ms: ms(self.encoded, self.committed),
            submit_ms,
            gpu_ms: ms(self.gpu.gpu_start_secs, self.gpu.gpu_end_secs),
            wake_ms: ms(self.gpu.gpu_end_secs, self.woke),
            finish_ms: ms(self.woke, self.ended),
        }
    }

    /// The step's wall time in milliseconds, `began` to `ended` (for a
    /// parked step this overlaps the step before it).
    pub fn wall_ms(&self) -> f64 {
        (self.ended - self.began) * 1e3
    }
}

/// A batched decode step committed and not yet waited for
/// ([`crate::engine::Scheduling::commit_rows`], [`crate::engine::Scheduling::park_rows`]); hand it
/// to [`crate::engine::Scheduling::finish_rows`]. A parked step must be released
/// ([`crate::engine::Scheduling::release_rows`]) first.
///
/// Dropping one waits for its pass. A parked step that is dropped
/// unreleased (an error path) is released first, without its inputs, so the
/// queue never waits for it forever; the model's own bookkeeping of the
/// parked step is then cleared by [`crate::engine::Scheduling::release_parked`].
pub struct RowsInFlight<'a> {
    /// The pass, committed; taken by [`crate::engine::Scheduling::finish_rows`]. Fields
    /// drop after `Drop::drop` ran, so a parked pass is released before its
    /// own drop waits for it.
    pub(crate) pass: Option<PendingPass<'a>>,
    /// The draw buffer the step writes (models ping-pong between two so the
    /// next step can be committed before this one's draws are read).
    pub(crate) out: usize,
    /// The rows, in order: what the next step over them is checked against.
    pub(crate) rows: Vec<RowKey>,
    /// A queued successor still needs its host bookkeeping before finish.
    pub(crate) park: Option<batch::Park>,
    /// The host marks so far when the step is timed.
    pub(crate) marks: Option<RowsStepTiming>,
}

/// Which row a [`RowsInFlight`] step ran: the state (by address), its
/// position once the step's token is fed, and its batch slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowKey {
    pub(crate) state: usize,
    pub(crate) pos: usize,
    pub(crate) slot: usize,
}

impl RowKey {
    /// `row`'s key once its state has advanced past the step's token.
    pub(crate) fn of<S: DecodeStateApi>(row: &BatchRow<'_, S>) -> Self {
        Self {
            state: std::ptr::from_ref::<S>(&*row.state) as usize,
            pos: row.state.pos(),
            slot: row.slot,
        }
    }
}

impl RowsInFlight<'_> {
    /// Rows the step runs.
    pub fn rows(&self) -> usize {
        self.rows.len()
    }

    /// Whether the caller still owes a release, even if the GPU can run.
    pub fn is_parked(&self) -> bool {
        self.park.is_some()
    }

    /// Checks that `rows` are the step's rows, in order, with their states
    /// where the step left them.
    pub(crate) fn check_rows<S: DecodeStateApi>(
        &self,
        rows: &[BatchRow<'_, S>],
    ) -> Result<()> {
        anyhow::ensure!(
            rows.len() == self.rows.len(),
            "{} rows for a step of {}",
            rows.len(),
            self.rows.len()
        );
        for (r, (row, key)) in rows.iter().zip(&self.rows).enumerate() {
            anyhow::ensure!(
                RowKey::of(row) == *key,
                "row {r} is not the step's row {key:?}: {:?}",
                RowKey::of(row)
            );
        }
        Ok(())
    }
}

impl Drop for RowsInFlight<'_> {
    fn drop(&mut self) {
        if let Some(batch::Park::Host(event, value)) = self.park.take() {
            event.signal(value);
        }
    }
}

/// One session's row of a batched decode step
/// ([`crate::engine::Scheduling::decode_rows`]): its state, the token the step feeds
/// at the state's position (drawn by the row's previous step, not yet fed)
/// and the draw the step ends with.
pub struct BatchRow<'r, S> {
    pub state: &'r mut S,
    pub token: u32,
    pub draw: Draw<'r>,
    /// The batch slot whose sampler scratch holds this row's penalty counts
    /// (`0..max_batch_rows`), see [`CountsSlot`].
    pub slot: usize,
}

/// One contiguous causal run. Only its first input is committed to the
/// stream. The following inputs predict draws from the preceding rows.
pub struct VerifyBlock<'a, S> {
    pub row: BatchRow<'a, S>,
    pub drafts: &'a [u32],
}

/// One session's neural draft request inside a packed verification step.
pub struct DraftRequest<'a, S> {
    pub state: &'a mut S,
    pub slot: usize,
    pub first: u32,
    pub drafts: usize,
    pub params: SamplingParams,
    pub step0: usize,
}

/// Where a request's penalty counts live: the engine's own sampler (the
/// single-session paths: prefill draws, the decode loop, speculation) or
/// the sampler of a batch slot while the request decodes in a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CountsSlot {
    Engine,
    Batch(usize),
}

/// Report capabilities of the loaded checkpoint. Optional draft heads,
/// fitted contexts and streaming experts can change them within a backend.
#[derive(Debug, serde::Serialize)]
pub struct Capabilities {
    pub model: &'static str,
    pub disk: bool,
    pub prefill_chunk: Option<usize>,
    pub draft_tokens: usize,
    pub copy_tokens: usize,
    pub sampled_copy: bool,
    pub gpu_rows: usize,
    pub rotation_bytes: Option<usize>,
    pub expert_slots: Option<usize>,
    pub session_bytes: Option<u64>,
    pub memory_limit: Option<u64>,
    pub vision: bool,
    pub audio: bool,
}

impl Capabilities {
    /// Rotation cost describes eligibility before the live cache budget
    /// limits the number of active sessions.
    pub fn of<M: LanguageModel>(model: &M, max_seq: usize, checkpoints: usize) -> Self {
        Self {
            model: M::MODEL_ID,
            disk: model.persistence_format().is_some(),
            prefill_chunk: model.prefill_chunk_tokens(),
            draft_tokens: model.max_drafts(),
            copy_tokens: model.max_copy_drafts(),
            sampled_copy: model.supports_sampled_copy(),
            gpu_rows: model.max_batch_rows(),
            rotation_bytes: model.rotation_reserve(max_seq, checkpoints),
            expert_slots: model.expert_cache_slots(),
            session_bytes: model.session_bytes(max_seq, checkpoints),
            memory_limit: model.memory_limit(),
            vision: model.vision_tower().is_some(),
            audio: model.audio_tower().is_some(),
        }
    }
}

/// The state and workspace types shared by the execution interfaces.
pub trait ModelState: Sized {
    type State: DecodeStateApi;
    type Scratch: ScratchApi;
}

/// Resident storage, session costs and the limits used for admission.
pub trait MemoryPolicy: ModelState {
    /// Whether the load reserved one session alongside a streaming expert
    /// slab and requires q8 KV, serial requests, no automatic weight pinning
    /// and no disk write-ahead. Other models can stream experts and report
    /// cache statistics while fitting their sessions independently.
    fn uses_single_session_expert_plan(&self) -> bool {
        false
    }

    /// The expert cache's counters, when the model serves its experts from
    /// one (`LoadOptions::expert_slots`).
    fn expert_cache_stats(&self) -> Option<crate::experts::ExpertCacheStats> {
        None
    }

    /// The expert cache's slots, when the model serves its experts from one.
    fn expert_cache_slots(&self) -> Option<usize> {
        None
    }

    /// Prompt tokens a `prefill_until` call commits between two looks at its
    /// `stop` (all but the last time), when the model chunks its prefill. A
    /// layer-major prefill commits a whole group of chunks; with images it
    /// goes chunk by chunk and looks more often.
    fn prefill_chunk_tokens(&self) -> Option<usize> {
        None
    }

    /// Bytes of the n-gram table, paged or resident; `None` without one.
    fn ngram_table_bytes(&self) -> Option<u64> {
        None
    }

    /// Bytes the per-token caches take per token of capacity, for budgeting.
    fn bytes_per_token(&self) -> usize;

    /// The attention K/V caches' element format the model runs with.
    fn kv_format(&self) -> crate::kernels::attention::KvFormat {
        crate::kernels::attention::KvFormat::Bf16
    }

    /// The cache element type shown in diagnostics. A model with its
    /// own attention kernels can also use a fixed format such as f32.
    fn kv_format_name(&self) -> &'static str {
        self.kv_format().name()
    }

    /// The least session-cache budget the server derives or accepts in
    /// `--cache-bytes`; `None` for the server's floor of the K/V format
    /// (sized for Qwen3.8's caches).
    fn cache_budget_floor(&self) -> Option<usize> {
        None
    }

    /// Warms weights served from disk (the paged n-gram table) before
    /// returning, pinning them in memory when `lock` is set, and returns the
    /// bytes found resident; models without such weights return 0. The
    /// server preloads in the background instead ([`Self::paged_table`]);
    /// the bench wants the table warm before it measures.
    fn warm_storage(&self, lock: bool) -> Result<u64> {
        let _ = lock;
        Ok(0)
    }

    /// The table served from disk, for a preload that runs while the engine
    /// serves ([`crate::engine::ngram::PagedTable::preload_in_background`]);
    /// `None` for models without one.
    fn paged_table(&self) -> Option<std::sync::Arc<crate::engine::ngram::PagedTable>> {
        None
    }

    /// Bytes of weights served from the page cache instead of GPU memory
    /// (the paged n-gram table). They are not in the device's allocated
    /// size, yet they want to stay resident and so compete with the session
    /// cache for physical memory; 0 for models without such weights.
    fn paged_storage_bytes(&self) -> usize {
        0
    }

    /// Bytes of pinned non-Vulkan accelerator memory held outside
    /// `ctx.current_allocated()` (for example, Linux H16 ANE compiled programs
    /// and replay snapshots); 0 when none are loaded.
    fn extra_resident_bytes(&self) -> usize {
        0
    }

    /// Bytes of `ctx.current_allocated()` that sessions get back as they grow
    /// (an expert cache's loan of idle KV memory).
    fn lent_bytes(&self) -> usize {
        0
    }

    /// The GPU buffers that hold the model's weights (the vision tower's and
    /// the draft head's included), without an expert cache's slab and slot
    /// tables, weights served from the page cache, or anything allocated
    /// after the load: what the server's `--pin-weights` locks in memory.
    /// Empty for models that do not track them, which are then never pinned.
    fn weight_buffers(&self) -> Vec<crate::metal::Buffer> {
        Vec::new()
    }

    /// The machine memory the load planned for (`LILY_MEMORY_GB`, else the
    /// physical memory); `None` when unknown.
    fn planned_memory(&self) -> Option<u64> {
        None
    }

    /// The footprint the load kept to under `LoadOptions::memory_limit`,
    /// never more than the machine's memory less the plan's reserve; `None`
    /// without a limit.
    fn memory_limit(&self) -> Option<u64> {
        None
    }

    /// What the expert cache's plan kept free for the session cache (one
    /// full session, `LoadOptions::session_context`); `None` when no plan
    /// reserved anything.
    fn session_reserve(&self) -> Option<u64> {
        None
    }

    /// What the session store keeps free for the session a request holds
    /// (`lily_serve::session::SessionStore::with_acquire_reserve`): the
    /// most that session takes on its way to the fitted context under
    /// `--memory-limit-gb`, for a load that fits one session and serves one
    /// request at a time (`max_batch_rows` 0); `None` otherwise.
    fn acquire_reserve(&self) -> Option<u64> {
        None
    }

    /// GPU bytes one session holds with caches for `capacity` tokens and
    /// `checkpoints` recurrent snapshots, from the model's shapes; `None`
    /// for architectures that do not compute it. Report overflow as
    /// `u64::MAX` so admission fails instead of falling back to a KV estimate.
    fn session_bytes(&self, capacity: usize, checkpoints: usize) -> Option<u64> {
        let _ = (capacity, checkpoints);
        None
    }
}

/// Disk layout identity and snapshot decoding. An empty implementation disables disk reuse.
pub trait Persistence: ModelState {
    /// A tag identifying the on-disk layout of this model's sessions (model,
    /// cache shapes, optional heads); `None` when sessions cannot be
    /// persisted. Files written under a different tag are never read.
    fn persistence_format(&self) -> Option<String> {
        None
    }

    /// Reads a snapshot [`SnapshotApi::write_to`] wrote.
    fn read_snapshot(
        &self,
        ctx: &MetalContext,
        r: &mut dyn std::io::Read,
    ) -> Result<<Self::State as DecodeStateApi>::Snapshot> {
        let _ = (ctx, r);
        anyhow::bail!("this model does not persist sessions")
    }
}

/// Prompt ingestion, interruption and optional media encoders.
pub trait Prefill: ModelState {
    /// Report the crossover and compiled width only when both paths can
    /// run the same prefill. Setting the crossover above the width forces GPU.
    #[cfg(target_os = "linux")]
    fn ane_window(&self) -> Option<(usize, usize, &str)> {
        None
    }
    #[cfg(target_os = "linux")]
    fn set_ane_min_rows(&mut self, _rows: usize) {}

    /// Probes temporarily switch offload off. Only the final decision
    /// permits releasing the programs and their shared GPU allocations.
    #[cfg(target_os = "linux")]
    fn finish_ane_calibration(&mut self, rows: usize) {
        self.set_ane_min_rows(rows);
    }

    /// The vision tower's fate at load; `None` for architectures whose
    /// checkpoints lily reads text-only.
    fn vision_tower(&self) -> Option<VisionTower> {
        None
    }

    /// The audio tower's fate at load; `None` for architectures without an
    /// audio encoder.
    fn audio_tower(&self) -> Option<VisionTower> {
        None
    }

    /// Feeds `tokens` and waits. With `draw`, the last token's logits are
    /// sampled into `next_token[0]`; without, no logits are produced (used to
    /// fill a cache prefix). Grows the state's capacity as needed.
    fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut Self::State,
        scratch: &mut Self::Scratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
    ) -> Result<()>;
    /// [`Self::prefill`] for a prompt that may carry images: `vision` holds
    /// the whole prompt's per-token rotary positions and the images' merged
    /// rows (from [`Self::encode_image`]) that replace the placeholder rows
    /// the fed range covers. `None` is exactly [`Self::prefill`], so a text
    /// request takes the text path untouched. Models without a vision path
    /// refuse a `Some`.
    fn prefill_with_vision(
        &self,
        ctx: &MetalContext,
        state: &mut Self::State,
        scratch: &mut Self::Scratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
        vision: Option<&media::VisionInput<'_>>,
    ) -> Result<()> {
        match vision {
            None => self.prefill(ctx, state, scratch, tokens, draw),
            Some(_) => anyhow::bail!("this model has no vision path"),
        }
    }

    /// [`Self::prefill_with_vision`] without a draw (it fills a cache
    /// prefix), stopping at the first chunk boundary (of
    /// [`MemoryPolicy::prefill_chunk_tokens`]) at which `stop` returns
    /// true, before that chunk is committed. Returns how many of `tokens`
    /// were fed. A stopped state sits at a chunk boundary exactly as if the
    /// prefix fed so far had been the whole call, so it can be kept and
    /// extended later. Architectures that do not implement it never stop
    /// early.
    fn prefill_until(
        &self,
        ctx: &MetalContext,
        state: &mut Self::State,
        scratch: &mut Self::Scratch,
        tokens: &[u32],
        vision: Option<&media::VisionInput<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        let _ = stop;
        self.prefill_with_vision(ctx, state, scratch, tokens, None, vision)?;
        Ok(tokens.len())
    }

    /// Runs the vision tower over one preprocessed image
    /// (`[grid_h * grid_w, patch_dim]` f32 rows in block-major patch order,
    /// [`crate::qwen4exp::image::preprocess`]) and returns its merged rows
    /// as an owned bf16 `[grid_h * grid_w / 4, hidden]` tensor, one row per
    /// `<|image_pad|>` of the image's span, valid for as long as the caller
    /// keeps it. Waits for the GPU. Models without a loaded tower refuse.
    fn encode_image(
        &self,
        ctx: &MetalContext,
        scratch: &mut Self::Scratch,
        pixels: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Tensor> {
        let _ = (ctx, scratch, pixels, grid_h, grid_w);
        anyhow::bail!("this model has no vision tower loaded")
    }

    /// Encodes uncached multimodal items (images and/or audio clips)
    /// whose prompt spans extend past `reused`, returning `(span, f32_embeds)`
    /// pairs ready for [`Self::prefill_until_media`].
    fn encode_media(
        &self,
        ctx: &MetalContext,
        scratch: &mut Self::Scratch,
        media: &[media::PreparedMedia],
        reused: usize,
    ) -> Result<Vec<(media::MediaSpan, Vec<f32>)>> {
        let _ = (ctx, scratch, media, reused);
        anyhow::bail!("this model has no multimodal towers loaded")
    }

    /// Safe sub-chunk slicing bounds for decode-contended prefill scheduling.
    ///
    /// Returns `None` for backends that do not opt into bounded prefill
    /// slicing; callers then fall back to full [`Self::prefill_until`] chunks.
    fn prefill_chunk_constraints(&self) -> Option<prefill::PrefillChunkConstraints> {
        None
    }

    /// Runs a single bounded prefill slice of at most `max_tokens` from
    /// `tokens` without a draw, stopping before executing if `stop()` returns
    /// true. The state is left at a valid resumable boundary with all
    /// assistant/speculative context updated for the fed slice.
    ///
    /// The default implementation ignores `max_tokens` and runs one full chunk
    /// via [`Self::prefill_until`].
    #[allow(clippy::too_many_arguments)]
    fn prefill_step_bounded(
        &self,
        ctx: &MetalContext,
        state: &mut Self::State,
        scratch: &mut Self::Scratch,
        tokens: &[u32],
        vision: Option<&media::VisionInput<'_>>,
        max_tokens: usize,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        let _ = max_tokens;
        let first = std::cell::Cell::new(true);
        let one_chunk = || stop() || !first.replace(false);
        self.prefill_until(ctx, state, scratch, tokens, vision, &one_chunk)
    }

    /// Bounded single-slice counterpart of [`Self::prefill_until_media`] for
    /// multimodal prompts carrying soft-token embedding spans. Backends with
    /// indivisible non-causal media spans keep each such span intact rather
    /// than splitting across it.
    #[allow(clippy::too_many_arguments)]
    fn prefill_step_media_bounded(
        &self,
        ctx: &MetalContext,
        state: &mut Self::State,
        scratch: &mut Self::Scratch,
        tokens: &[u32],
        media: &[(media::MediaSpan, &[f32])],
        max_tokens: usize,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        let _ = max_tokens;
        let first = std::cell::Cell::new(true);
        let one_chunk = || stop() || !first.replace(false);
        self.prefill_until_media(ctx, state, scratch, tokens, media, &one_chunk)
    }

    /// [`Self::prefill_until`] for a multimodal prompt carrying
    /// soft-token embedding spans (`media`, in full-prompt coordinates).
    fn prefill_until_media(
        &self,
        ctx: &MetalContext,
        state: &mut Self::State,
        scratch: &mut Self::Scratch,
        tokens: &[u32],
        media: &[(media::MediaSpan, &[f32])],
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        let _ = (ctx, state, scratch, tokens, media, stop);
        anyhow::bail!("this model has no multimodal prefill")
    }
}

/// Single-step, multi-row and time-sliced execution capabilities.
pub trait Scheduling: ModelState {
    /// Total activation rows that can verify independent requests in one
    /// pass. Opt in only if each run can roll back to any accepted prefix.
    fn max_verify_batch_rows(&self, _sc: &Self::Scratch) -> usize {
        0
    }

    /// Long histories can leave less room for parallel attention in
    /// preallocated scratch. Bound a whole pass by its furthest key end.
    fn verify_rows_at(&self, sc: &Self::Scratch, _end: usize) -> usize {
        self.max_verify_batch_rows(sc)
    }

    /// Recurrent models may have less replay space per run than the total
    /// number of activations available to the graph.
    fn max_verify_block_drafts(&self) -> usize {
        usize::MAX
    }

    /// Draw from the target at every packed position. The caller finishes
    /// every block before reusing scratch, even on an early stop.
    fn verify_batch(
        &self,
        _ctx: &MetalContext,
        _sc: &mut Self::Scratch,
        _blocks: &mut [VerifyBlock<'_, Self::State>],
    ) -> Result<Vec<u32>> {
        anyhow::bail!("this model cannot verify multiple requests")
    }

    /// Keep exactly the consumed inputs, including the pending token.
    /// Draws and kept are local to the block. Offset indexes packed scratch.
    fn finish_verify_block(
        &self,
        _ctx: &MetalContext,
        _sc: &mut Self::Scratch,
        _block: &mut VerifyBlock<'_, Self::State>,
        _offset: usize,
        _draws: &[u32],
        _kept: usize,
    ) -> Result<()> {
        anyhow::bail!("this model cannot finish a packed verification")
    }

    /// Can a row keep a speculative continuation across GPU batch scheduler
    /// turns? Every proposal and sampling distribution must move with its
    /// session when the engine lends its scratch to another request.
    fn supports_speculation_turns(&self) -> bool {
        false
    }

    /// Whether [`Self::encode_parked_step`] is available: the model can take a
    /// decode step that is committed before its per-token host inputs exist
    /// and blocks on the GPU until [`Self::release_parked`].
    fn supports_parking(&self) -> bool {
        false
    }

    /// Whether [`Self::run_adaptive_decode_step`] drives single-token decode
    /// with dynamic multi-pass early exit (disabling decode-ahead encoding).
    fn uses_adaptive_decode(&self) -> bool {
        false
    }

    /// Runs one adaptive multi-pass decode step (`prepare_step_inputs`, early
    /// core pass(es) with host-checked exit condition, then coda + sampling
    /// committed as the returned `PendingPass`, advancing `state` by 1).
    /// Returns `Ok(None)` for models without adaptive decode.
    #[allow(clippy::too_many_arguments)]
    fn run_adaptive_decode_step<'a>(
        &self,
        _ctx: &'a MetalContext,
        _state: &mut Self::State,
        _scratch: &Self::Scratch,
        _slot_in: usize,
        _slot_out: usize,
        _token: u32,
        _draw: Draw<'_>,
    ) -> Result<Option<PendingPass<'a>>> {
        Ok(None)
    }

    /// Like [`Self::encode_decode_step`], but meant to be committed right
    /// away: the pass parks on the GPU where it first reads what
    /// [`Self::prepare_step_inputs`] stages, until [`Self::release_parked`].
    /// This takes the command-buffer submission latency off the per-token
    /// critical path. One parked step at a time; the caller commits it and
    /// calls [`DecodeStateApi::advance`], later stages the inputs and
    /// releases it. A committed parked pass holds the queue until released.
    fn encode_parked_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Self::State,
        scratch: &Self::Scratch,
        slot_in: usize,
        slot_out: usize,
        draw: Draw<'_>,
    ) -> Result<EncodedPass<'a>> {
        let _ = (ctx, state, scratch, slot_in, slot_out, draw);
        anyhow::bail!("this model cannot park decode steps")
    }

    /// Lets the parked pass continue; its staged inputs must be in place.
    /// No-op when nothing is parked.
    fn release_parked(&self, scratch: &Self::Scratch) -> Result<()> {
        let _ = scratch;
        Ok(())
    }
    // --- batched decode across sessions (`--max-batch`) -------------------

    /// Peak bytes per active session with isolated sampling. Only opt in
    /// when shared scratch can resume a token or a complete verifier step.
    fn rotation_reserve(&self, _max_seq: usize, _checkpoints: usize) -> Option<usize> {
        None
    }

    /// Allocate separate sampler slots before measuring the cache budget.
    /// A GPU graph with its own batch scratch can keep the default. Rotation
    /// can shrink to zero when scratch displaces the second session.
    fn resize_session_slots(
        &self,
        _ctx: &MetalContext,
        _scratch: &mut Self::Scratch,
        _slots: usize,
    ) -> Result<()> {
        if self.max_batch_rows() > 0 {
            return Ok(());
        }
        anyhow::bail!("this model cannot rotate sessions")
    }

    /// Rows [`Self::decode_rows`] takes in one GPU pass. Time-sliced
    /// sessions alone do not confer this capability.
    fn max_batch_rows(&self) -> usize {
        0
    }

    /// One decode step over independent sessions: row `r` feeds `token` at
    /// its own state's position and draws with its own sampler settings
    /// into slot `slot`'s sampler. Stages every row's per-token host inputs,
    /// commits, waits, and advances every state by one. Returns the draws in
    /// row order. Every state must be at rest (no pending speculative step,
    /// nothing parked) with room for one more token. With a draft head
    /// loaded the head is caught up on every row, so a row can return to
    /// speculative decoding afterwards. [`Self::commit_rows`] followed by
    /// [`Self::finish_rows`].
    fn decode_rows(
        &self,
        ctx: &MetalContext,
        scratch: &mut Self::Scratch,
        rows: &mut [BatchRow<'_, Self::State>],
    ) -> Result<Vec<u32>> {
        let step = self.commit_rows(ctx, scratch, rows, false)?;
        Ok(self.finish_rows(scratch, step)?.0)
    }

    /// [`Self::decode_rows`], also reporting where the step's wall time went
    /// when the model can measure it (`None` otherwise). It keeps the
    /// completed pass to read its GPU span, which the server's path does not
    /// pay for; a benchmark diagnostic only.
    fn decode_rows_timed(
        &self,
        ctx: &MetalContext,
        scratch: &mut Self::Scratch,
        rows: &mut [BatchRow<'_, Self::State>],
    ) -> Result<(Vec<u32>, Option<RowsStepTiming>)> {
        let step = self.commit_rows(ctx, scratch, rows, true)?;
        self.finish_rows(scratch, step)
    }

    /// The first half of [`Self::decode_rows`]: stages the rows' host
    /// inputs, encodes and commits the step, and advances every state by one
    /// (the step's token counts as fed once committed), without waiting.
    /// Nothing may be in flight; every state must be at rest with room for
    /// one more token. With `timed`, [`Self::finish_rows`] reports the
    /// step's [`RowsStepTiming`].
    fn commit_rows<'a>(
        &self,
        ctx: &'a MetalContext,
        scratch: &mut Self::Scratch,
        rows: &mut [BatchRow<'_, Self::State>],
        timed: bool,
    ) -> Result<RowsInFlight<'a>> {
        let _ = (ctx, scratch, rows, timed);
        anyhow::bail!("this model cannot batch decode steps across sessions")
    }

    /// Waits for a step [`Self::commit_rows`] or [`Self::park_rows`]
    /// committed (a parked one must have been released) and returns its
    /// draws in row order, with its timing when it was committed `timed`.
    fn finish_rows(
        &self,
        scratch: &Self::Scratch,
        step: RowsInFlight<'_>,
    ) -> Result<(Vec<u32>, Option<RowsStepTiming>)> {
        let _ = (scratch, step);
        anyhow::bail!("this model cannot batch decode steps across sessions")
    }

    /// Whether [`Self::park_rows`] is available.
    fn supports_rows_parking(&self) -> bool {
        false
    }

    /// Encodes and commits the batched step that follows `after` over the
    /// same rows, before `after`'s draws are known: the batched counterpart
    /// of [`Self::encode_parked_step`]. `rows` are `after`'s rows in the
    /// same order and slots, their states where `after` left them (advanced
    /// past its token); each row's `draw` is this step's, and its `token`
    /// is not read: the step feeds `after`'s draws, read on the GPU. The
    /// GPU waits only if the graph needs host-staged inputs. In either
    /// case call [`Self::release_rows`] with `after`'s draws. Every state
    /// advances by one; each must have room for this step's token, and the
    /// caller must not grow a cache, take a checkpoint or run anything else
    /// on the GPU, the scratch or the states until the step finished. One
    /// parked step at a time (batched or not).
    fn park_rows<'a>(
        &self,
        ctx: &'a MetalContext,
        scratch: &Self::Scratch,
        rows: &mut [BatchRow<'_, Self::State>],
        after: &RowsInFlight<'a>,
        timed: bool,
    ) -> Result<RowsInFlight<'a>> {
        let _ = (ctx, scratch, rows, after, timed);
        anyhow::bail!("this model cannot park batched decode steps")
    }

    /// Records the fed tokens and releases any host-input wait. `rows`
    /// are its rows, each with `token` set to what the step feeds: the draw
    /// of the step before it, which must have finished.
    fn release_rows(
        &self,
        scratch: &Self::Scratch,
        step: &mut RowsInFlight<'_>,
        rows: &mut [BatchRow<'_, Self::State>],
    ) -> Result<()> {
        let _ = (scratch, step, rows);
        anyhow::bail!("this model cannot park batched decode steps")
    }

    /// Transfers a request's penalty counts between its slot and the engine.
    /// Rotating models also transfer the distributions of pending proposals
    /// so the next verify step uses the original draft probabilities.
    /// The source is free for reuse. The GPU must be idle on both.
    fn move_sampler_counts(
        &self,
        ctx: &MetalContext,
        scratch: &mut Self::Scratch,
        from: CountsSlot,
        to: CountsSlot,
    ) -> Result<()> {
        let _ = (ctx, scratch, from, to);
        anyhow::bail!("this model cannot batch decode steps across sessions")
    }

    /// Whether this model has a shared neural batch drafter (e.g. Qwen4 DFlash2)
    /// that can be auto-enabled for batched verification regardless of whether
    /// confidence-gate calibration is active.
    fn has_neural_batch_drafter(&self) -> bool {
        false
    }

    /// Propose initial neural drafts for several sessions in one shared GPU pass,
    /// writing each session's draft distributions directly into its batch slot.
    /// Returning `Ok(None)` falls back to per-session [`Speculation::draft_initial`].
    fn draft_initial_batch(
        &self,
        _ctx: &MetalContext,
        _scratch: &mut Self::Scratch,
        _requests: &mut [DraftRequest<'_, Self::State>],
    ) -> Result<Option<Vec<Vec<u32>>>> {
        Ok(None)
    }

    /// Like [`Self::draft_initial_batch`], while passing the remaining packed
    /// verify row budget (`spare`) and the total concurrent batch width
    /// (`batch_width`, including non-neural rows) so confidence-budgeted
    /// drafters allocate inside the true remaining budget and scale step cost
    /// by the full batch width.
    fn draft_initial_batch_budgeted(
        &self,
        ctx: &MetalContext,
        scratch: &mut Self::Scratch,
        requests: &mut [DraftRequest<'_, Self::State>],
        _spare: usize,
        _batch_width: usize,
    ) -> Result<Option<Vec<Vec<u32>>>> {
        self.draft_initial_batch(ctx, scratch, requests)
    }
}

/// Result of verifying a speculative draft tree in [`Speculation::verify_tree`].
pub struct TreeOutcome {
    /// Accepted draft tokens followed by the bonus token (`len = accepted + 1`).
    pub tokens: Vec<u32>,
    /// Number of drafted tree nodes verified (`tree_len - 1`).
    pub verified: usize,
}

/// Proposal, verification and rollback for the loaded draft mechanism.
pub trait Speculation: ModelState {
    /// Only confidence-gated DFlash2 heads consume a measured verify curve.
    #[cfg(target_os = "linux")]
    fn calibration_head(&mut self) -> Option<&mut crate::dflash2::DFlash2Weights> {
        None
    }

    // --- speculative decoding (models with a draft head) ------------------

    /// Server cap when no `--mtp-drafts` was given. The model can choose
    /// once it knows the resident weights and verification scratch budget.
    fn default_mtp_drafts(&self, _ctx: &MetalContext) -> usize {
        2
    }

    /// Require consecutive successful proposals before growing an expensive
    /// serial draft chain beyond two tokens.
    fn serial_draft_ramp(&self) -> bool {
        false
    }

    /// Draft tokens per step the model can propose; `0` when it has no draft
    /// head loaded, in which case the remaining methods are never called.
    fn max_drafts(&self) -> usize {
        0
    }

    /// Maximum draft tokens a single [`Self::verify`] call accepts when a
    /// zero-compute proposer (`ContextCopy`) supplies a verbatim suffix burst.
    /// Defaults to [`Self::max_drafts`]; models with wide verify windows (e.g.
    /// 16-row Qwen4-Exp) may exceed the neural MTP chain depth.
    fn max_copy_drafts(&self) -> usize {
        self.max_drafts()
    }

    /// Whether a greedy neural chain of at most `drafts` can be shortened
    /// to any depth, including zero, without changing the target reduction
    /// or losing drafter catch-up. Wider context copies keep their own limit.
    fn can_trim_drafts(&self, _drafts: usize) -> bool {
        false
    }

    /// Whether [`Self::set_copy_draft_dists`] can populate point-mass draft
    /// distributions (`q(d) = 1.0`) for exact sampled `ContextCopy`.
    fn supports_sampled_copy(&self) -> bool {
        false
    }

    /// Whether [`Self::verify`] with no drafts and `next_drafts == 0` runs a
    /// plain one-row step that keeps the drafter's context as a drafting step
    /// does, so that `AdaptiveDepth` may choose depth 0 where drafting costs
    /// more than it gains ([`crate::spec_control::AdaptiveDepth::with_plain_steps`]).
    fn verifies_plain_steps(&self) -> bool {
        false
    }

    /// Writes point-mass (`q(d) = 1.0`) distributions for `drafts` into
    /// `scratch` before [`Self::verify`] checks external (`ContextCopy`)
    /// proposals under a non-greedy sampler.
    fn set_copy_draft_dists(
        &self,
        _scratch: &mut Self::Scratch,
        _drafts: &[u32],
    ) -> Result<()> {
        anyhow::bail!("this model does not support sampled ContextCopy drafts")
    }

    /// Whether this model currently adapts verify depth per step from draft
    /// confidence (e.g. DFlash2 cumulative-probability gating), so speculative
    /// generation should draft at `max_k` instead of double-throttling the
    /// draft block with `AdaptiveDepth`.
    fn self_gating_drafts(&self, _state: &Self::State, _drafts: usize) -> bool {
        false
    }

    /// Optional per-step telemetry hook called after each completed speculative
    /// step (`proposed` drafts verified, `accepted` confirmed, taking `step_ms`
    /// milliseconds; `from_copy` distinguishes context-copy steps). Used by
    /// hybrid DFlash2/MTP sessions to switch drafters reactively.
    fn observe_spec_step(
        &self,
        _state: &mut Self::State,
        _max_drafts: usize,
        _proposed: usize,
        _accepted: usize,
        _step_ms: f64,
        _from_copy: bool,
    ) {
    }

    /// Resets per-generation speculative draft RNG state at the start of a new
    /// request ([`crate::generate::Generator::begin`] or standalone
    /// [`crate::generate::speculate`] / [`crate::generate::speculate_with_prompt`]),
    /// before any initial or chained draft draw. Cached or checkpoint-restored
    /// sessions therefore replay deterministically from counter 0 regardless of
    /// how many tokens an initial thinking-control action emits, while
    /// mid-generation resumes ([`crate::generate::Generator::resume`]) and
    /// restarts stay monotonic. Models without stateful draft RNG keep this
    /// default no-op.
    fn reset_draft_rng(&self, _state: &mut Self::State) {}

    /// The first proposals of a request: up to `drafts` tokens following
    /// `first`, the token the prefill drew, proposed under the request's
    /// sampler (`step0` is the draw index of the verify pass that will check
    /// them). Waits for the GPU.
    #[allow(clippy::too_many_arguments)]
    fn draft_initial(
        &self,
        ctx: &MetalContext,
        state: &mut Self::State,
        scratch: &mut Self::Scratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        let _ = (ctx, state, scratch, first, drafts, params, step0);
        anyhow::bail!("this model has no draft head")
    }

    /// Initial proposals for solo speculation loops that also call
    /// [`Self::verify_tree`]. Models with tree speculation may stage a draft
    /// tree here and return its primary chain (or `Ok(vec![])` when
    /// `drafts == 0`); models without tree speculation inherit
    /// [`Self::draft_initial`].
    #[allow(clippy::too_many_arguments)]
    fn draft_initial_tree(
        &self,
        ctx: &MetalContext,
        state: &mut Self::State,
        scratch: &mut Self::Scratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        self.draft_initial(ctx, state, scratch, first, drafts, params, step0)
    }

    /// Feeds `pending` and `drafts` in one batched pass and draws one token
    /// per row (draw `step0 + row` of the request), waiting for the GPU. The
    /// state is then mid-step: it has fed every row, and must be completed
    /// with [`Self::finish_speculation`] before anything else. The pass is
    /// encoded and committed here, whole, once its inputs are staged: a
    /// verify pass committed ahead and parked on the GPU until its inputs
    /// existed resumed about 2 ms late while the window server composited,
    /// and every dozen or so steps about 360 ms late (`docs/performance.md`,
    /// "Waiting for the GPU"). Returns the draws and
    /// the draft pass the model committed behind the verify pass: it decides
    /// the accepted count on the GPU, rolls the state back to it and proposes
    /// up to `next_drafts` tokens following the accepted draw. Hand it to
    /// [`Self::finish_speculation`].
    #[allow(clippy::too_many_arguments)]
    fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut Self::State,
        scratch: &mut Self::Scratch,
        pending: u32,
        drafts: &[u32],
        params: &SamplingParams,
        step0: usize,
        next_drafts: usize,
    ) -> Result<(Vec<u32>, PendingPass<'a>)> {
        let _ = (ctx, state, scratch, pending, drafts, params, step0, next_drafts);
        anyhow::bail!("this model has no draft head")
    }

    /// Optional speculative tree verification. When `Some`, `tokens` holds the
    /// accepted path plus the bonus token (`len = confirmed + 1`) and
    /// [`Self::finish_speculation`] completes the step with `kept` in
    /// `0..tokens.len()` as usual.
    #[allow(clippy::too_many_arguments)]
    fn verify_tree<'a>(
        &self,
        _ctx: &'a MetalContext,
        _state: &mut Self::State,
        _scratch: &mut Self::Scratch,
        _pending: u32,
        _drafts: &[u32],
        _params: &SamplingParams,
        _step0: usize,
        _next_drafts: usize,
    ) -> Result<Option<(TreeOutcome, PendingPass<'a>)>> {
        Ok(None)
    }

    /// Completes a verify pass: keeps `pending` plus the first `accepted`
    /// drafts as fed. `accepted` may not exceed the number of drafts the
    /// draws confirmed (which is what `draft` rolled back to); it is smaller
    /// when the generation ends at a confirmed draft, and the model then
    /// rolls back further. With `propose` (the generation goes on from the
    /// accepted draw) returns the draft pass's proposals for the next
    /// [`Self::verify`]; without it, none. Waits for the GPU.
    fn finish_speculation(
        &self,
        ctx: &MetalContext,
        state: &mut Self::State,
        scratch: &mut Self::Scratch,
        accepted: usize,
        propose: bool,
        draft: PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        let _ = (ctx, state, scratch, accepted, propose, draft);
        anyhow::bail!("this model has no draft head")
    }

    /// Commits any scratch-backed deferred recurrent state before yielding
    /// control to another session sharing `scratch`. No-op for backends
    /// without deferred scratch state or when nothing is pending.
    fn flush_deferred_gdn(
        &self,
        ctx: &MetalContext,
        state: &mut Self::State,
        scratch: &mut Self::Scratch,
    ) -> Result<()> {
        let _ = (ctx, state, scratch);
        Ok(())
    }
}

/// Core model construction and single-token execution. Each backend must explicitly implement every capability group.
pub trait LanguageModel:
    ModelState + MemoryPolicy + Persistence + Prefill + Scheduling + Speculation
{
    /// The id the OpenAI-compatible API exposes.
    const MODEL_ID: &'static str;

    /// Architectures with independent attention kernels may support a
    /// longer context than the common split-attention scratch permits.
    const KERNEL_CONTEXT: usize = crate::kernels::attention::MAX_SEQ;

    /// Generation metadata required before weights are loaded. A graph
    /// without the standard GGUF context key can supply its own config.
    fn gguf_stop_ids(_g: &crate::gguf::Gguf) -> Result<Option<Vec<u32>>> {
        Ok(None)
    }

    /// The id for the checkpoint at `path`: [`Self::MODEL_ID`], unless the
    /// type serves several models (`qwen36`'s dense `qwen35` files carry
    /// their own name). Read before the model loads.
    fn served_id(_path: &Path) -> &'static str {
        Self::MODEL_ID
    }

    fn load(ctx: &MetalContext, dir: &Path, options: &LoadOptions) -> Result<Self>;

    /// Checkpoint-declared context window; zero means unspecified.
    fn max_position_embeddings(&self) -> usize;

    /// Stop ids the checkpoint config names (the tokenizer adds its own).
    fn eos_token_ids(&self) -> Vec<u32>;

    fn vocab_size(&self) -> usize;

    /// A state with capacity for `capacity` tokens (grown later on demand).
    fn new_state(&self, ctx: &MetalContext, capacity: usize) -> Result<Self::State>;

    fn new_scratch_with_capacity(
        &self,
        ctx: &MetalContext,
        capacity_tokens: usize,
    ) -> Result<Self::Scratch>;
    /// Host work for the step that consumes `token` at the current position
    /// (e.g. staging its n-gram rows). Must run after the pass that produced
    /// `token` completed and before the consuming step is committed.
    fn prepare_step_inputs(
        &self,
        state: &mut Self::State,
        scratch: &Self::Scratch,
        token: u32,
    ) -> Result<()>;
    /// Encodes one decode step at the state's position reading
    /// `next_token[slot_in]`, drawing into `next_token[slot_out]`, without
    /// committing. The caller commits it after [`Self::prepare_step_inputs`]
    /// and then calls [`DecodeStateApi::advance`]. The state must have
    /// capacity for one more token.
    fn encode_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Self::State,
        scratch: &Self::Scratch,
        slot_in: usize,
        slot_out: usize,
        draw: Draw<'_>,
    ) -> Result<EncodedPass<'a>>;
}

#[cfg(test)]
#[path = "../tests/unit/engine.rs"]
pub(crate) mod tests;
