//! Session state, snapshots, persistence layouts, and scratch allocations for
//! [`Qwen4ExpGraphExec`].

use anyhow::Context as _;

use super::*;

// --- session state & snapshots ---------------------------------------------

/// Growth steps of the KV caches kept free when the rest is lent
/// ([`ExpertLender`]), so that a loan lasts longer than a step or two.
const LEND_STEPS_FREE: usize = 2;

/// `idx_keys` is a ring of the latest raw indexer keys
/// ([`qsa::raw_key_ring_rows`]); the other attention stores hold every token.
pub(crate) enum LayerState {
    Gdn { state: Tensor, conv_windows: [Tensor; 2] },
    Attn { k_cache: KvCache, v_cache: KvCache, idx_keys: Tensor, blk_keys: Tensor },
}

pub(super) struct PleState {
    pub(super) hist: [u32; 2],
    pub(super) conv_windows: [Tensor; 2],
    pub(super) eos: u32,
}

impl PleState {
    pub(super) fn reset(&mut self) {
        self.hist = [self.eos, self.eos];
        for w in &self.conv_windows {
            w.zero_fill();
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn alloc_attn_caches(
    ctx: &MetalContext,
    kv_format: KvFormat,
    kv_heads: usize,
    head_dim: usize,
    (rot, theta): (usize, f32),
    ratio: usize,
    capacity: usize,
    idx_rows: usize,
) -> Result<LayerState> {
    Ok(LayerState::Attn {
        k_cache: KvCache::zeros(ctx, kv_format, kv_heads, capacity, head_dim)?
            .for_keys(rot, theta)?,
        v_cache: KvCache::zeros(ctx, kv_format, kv_heads, capacity, head_dim)?,
        idx_keys: Tensor::zeros(ctx, &[idx_rows, INDEXER_D], DType::BF16)?,
        blk_keys: alloc_block_keys(ctx, capacity, ratio)?,
    })
}

fn alloc_block_keys(
    ctx: &MetalContext,
    capacity: usize,
    ratio: usize,
) -> Result<Tensor> {
    Tensor::zeros(ctx, &[block_key_rows(capacity, ratio), INDEXER_D], DType::BF16)
}

/// The raw-key rings in the order a snapshot's `idx_tail` holds them.
fn raw_key_rings<'t>(
    layers: &'t [LayerState],
    mtp: Option<&'t MtpState>,
) -> impl Iterator<Item = &'t Tensor> {
    layers.iter().chain(mtp.map(|m| &m.layer)).filter_map(|l| match l {
        LayerState::Attn { idx_keys, .. } => Some(idx_keys),
        LayerState::Gdn { .. } => None,
    })
}

/// Where a snapshot at `pos` keeps the raw keys that a session resumed there
/// still reads: `(ring row, tail row, rows)` in a tail of `ratio` rows, one
/// for each of the last `ratio` tokens, the latest last. Before token `ratio`
/// the first rows have no token and stay zero.
///
/// The trunk reads up to `ratio - 1` of them, the open block's. The draft head
/// runs one token behind, so where `pos` completes a block it reads all.
pub(super) fn raw_tail_spans(
    pos: usize,
    ratio: usize,
    ring: usize,
) -> impl Iterator<Item = (usize, usize, usize)> {
    let n = pos.min(ratio);
    qsa::raw_key_spans(pos - n, n, ring)
        .map(move |(row, offset, rows)| (row, ratio - n + offset, rows))
}

fn head_block_copies<'t>(
    src: &'t Tensor,
    dst: &'t Tensor,
    rows: usize,
    out: &mut Vec<BlitCopy<'t>>,
) -> Result<()> {
    let (heads, src_cap, d) = (src.shape()[0], src.shape()[1], src.shape()[2]);
    let dst_cap = dst.shape()[1];
    ensure!(
        rows <= src_cap
            && rows <= dst_cap
            && dst.shape()[0] == heads
            && dst.shape()[2] == d,
        "cache copy shape mismatch"
    );
    ensure!(src.dtype() == dst.dtype(), "cache copy between dtypes");
    let row_bytes = d * src.dtype().size();
    for h in 0..heads {
        out.push(BlitCopy {
            src,
            src_offset: h * src_cap * row_bytes,
            dst,
            dst_offset: h * dst_cap * row_bytes,
            len: rows * row_bytes,
        });
    }
    Ok(())
}

fn kv_copies<'t>(
    src: &'t KvCache,
    dst: &'t KvCache,
    rows: usize,
    out: &mut Vec<BlitCopy<'t>>,
) -> Result<()> {
    ensure!(src.kv().format()? == dst.kv().format()?, "cache copy between K/V formats");
    head_block_copies(&src.values, &dst.values, rows, out)?;
    if let (Some(s), Some(d)) = (&src.scales, &dst.scales) {
        head_block_copies(s, d, rows, out)?;
    }
    // The whole side store at any `rows`: its header says which bf16 rows it
    // holds, and a reader takes no row past its own length.
    if let (Some(s), Some(d)) = (&src.side, &dst.side) {
        row_copy(s, d, 1, out)?;
    }
    Ok(())
}

fn row_copy<'t>(
    src: &'t Tensor,
    dst: &'t Tensor,
    rows: usize,
    out: &mut Vec<BlitCopy<'t>>,
) -> Result<()> {
    ensure!(
        rows <= src.shape()[0]
            && rows <= dst.shape()[0]
            && dst.shape()[1] == src.shape()[1],
        "row copy of {rows} rows between stores of {} and {}",
        src.shape()[0],
        dst.shape()[0]
    );
    let row_bytes = src.shape()[1] * src.dtype().size();
    out.push(BlitCopy {
        src,
        src_offset: 0,
        dst,
        dst_offset: 0,
        len: rows * row_bytes,
    });
    Ok(())
}

/// Copies the raw keys behind `pos` from the rings into `tail`, or back.
fn raw_tail_copies<'t>(
    rings: impl Iterator<Item = &'t Tensor>,
    tail: &'t Tensor,
    pos: usize,
    to_ring: bool,
    out: &mut Vec<BlitCopy<'t>>,
) {
    let ratio = tail.shape()[1];
    let row_bytes = INDEXER_D * DType::BF16.size();
    for (l, ring) in rings.enumerate() {
        for (row, tail_row, rows) in raw_tail_spans(pos, ratio, ring.shape()[0]) {
            let ring_at = (ring, row * row_bytes);
            let tail_at = (tail, (l * ratio + tail_row) * row_bytes);
            let (src, dst) =
                if to_ring { (tail_at, ring_at) } else { (ring_at, tail_at) };
            out.push(BlitCopy {
                src: src.0,
                src_offset: src.1,
                dst: dst.0,
                dst_offset: dst.1,
                len: rows * row_bytes,
            });
        }
    }
}

fn clone_tensors(ctx: &MetalContext, sources: &[&Tensor]) -> Result<Vec<Tensor>> {
    let copies = sources
        .iter()
        .map(|t| Tensor::zeros(ctx, t.shape(), t.dtype()))
        .collect::<Result<Vec<_>>>()?;
    blit_tensors(ctx, sources.iter().copied().zip(&copies))?;
    Ok(copies)
}

pub(super) struct MtpState {
    pub(super) layer: LayerState,
    pub(super) hidden: Tensor,
}

pub(super) struct SpecPending {
    pub(super) pos_before: usize,
    pub(super) hist_before: Option<[u32; 2]>,
    pub(super) tokens: Vec<u32>,
    pub(super) sampled: Vec<u32>,
    pub(super) uses_penalties: bool,
    pub(super) chain: usize,
    pub(super) verified_dflash2: bool,
    pub(super) drafted_dflash2: bool,
    #[cfg(target_os = "linux")]
    pub(super) drafted_tree_selector: bool,
    pub(super) verify_gpu_end: Option<f64>,
}

fn recurrent_layout<'t>(
    pos: usize,
    gdn: impl Iterator<Item = (&'t Tensor, &'t Tensor)>,
    ple: Option<([u32; 2], &'t Tensor)>,
    mtp_hidden: Option<&'t Tensor>,
    idx_tail: Segment,
) -> Vec<Segment> {
    let mut out = vec![Segment::Bytes((pos as u64).to_le_bytes().to_vec())];
    for (state, window) in gdn {
        out.push(Segment::tensor(state));
        out.push(Segment::tensor(window));
    }
    if let Some((hist, window)) = ple {
        let mut bytes = hist[0].to_le_bytes().to_vec();
        bytes.extend_from_slice(&hist[1].to_le_bytes());
        out.push(Segment::Bytes(bytes));
        out.push(Segment::tensor(window));
    }
    if let Some(hidden) = mtp_hidden {
        out.push(Segment::tensor(hidden));
    }
    out.push(idx_tail);
    out
}

fn recurrent_layout_int8<'t>(
    pos: usize,
    codes: Segment,
    windows: impl Iterator<Item = &'t Tensor>,
    ple: Option<([u32; 2], &'t Tensor)>,
    mtp_hidden: Option<&'t Tensor>,
    idx_tail: Segment,
) -> Vec<Segment> {
    let mut out = vec![Segment::Bytes((pos as u64).to_le_bytes().to_vec()), codes];
    for window in windows {
        out.push(Segment::tensor(window));
    }
    if let Some((hist, window)) = ple {
        let mut bytes = hist[0].to_le_bytes().to_vec();
        bytes.extend_from_slice(&hist[1].to_le_bytes());
        out.push(Segment::Bytes(bytes));
        out.push(Segment::tensor(window));
    }
    if let Some(hidden) = mtp_hidden {
        out.push(Segment::tensor(hidden));
    }
    out.push(idx_tail);
    out
}

/// Cached GDN recurrent states inside a [`Qwen4ExpGraphSnapshot`].
#[derive(Clone)]
pub(super) enum CachedGdnStates {
    /// Uncompressed FP32 tensors, one per GDN layer.
    Exact(Vec<Tensor>),
    /// Packed INT8 block-32 codes + BF16 scales across all GDN layers.
    Int8 { codes: Tensor, layers: usize, rows: usize, cols: usize },
}

impl CachedGdnStates {
    pub(super) fn byte_len(&self) -> usize {
        match self {
            Self::Exact(ts) => ts.iter().map(Tensor::byte_len).sum(),
            Self::Int8 { codes, .. } => codes.byte_len(),
        }
    }
}

/// Recurrent snapshot of a [`Qwen4ExpGraphState`]: GDN states, GDN conv
/// windows, optional PLE hash history + conv window, optional MTP hidden, the
/// raw indexer keys behind the position, and optional DFlash2 sliding KV rings.
#[derive(Clone)]
pub(crate) struct Qwen4ExpGraphSnapshot {
    pub(super) pos: usize,
    pub(super) gdn_states: CachedGdnStates,
    pub(super) gdn_windows: Vec<Tensor>,
    pub(super) ple: Option<([u32; 2], Tensor)>,
    pub(super) mtp_hidden: Option<Tensor>,
    /// `[attention layers + MTP, ratio, INDEXER_D]`, see [`raw_tail_spans`].
    /// The live ring may have moved on by the time the snapshot is restored.
    pub(super) idx_tail: Tensor,
    pub(super) dflash2: Option<DFlash2Snapshot>,
    pub(super) hybrid_mtp_valid: bool,
    pub(super) draft_vocab: DraftVocab,
}

impl Qwen4ExpGraphSnapshot {
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    pub(crate) fn bytes(&self) -> usize {
        self.gdn_states.byte_len()
            + self.gdn_windows.iter().map(Tensor::byte_len).sum::<usize>()
            + self.ple.as_ref().map_or(0, |(_, w)| w.byte_len())
            + self.mtp_hidden.as_ref().map_or(0, Tensor::byte_len)
            + self.idx_tail.byte_len()
            + self.dflash2.as_ref().map_or(0, DFlash2Snapshot::bytes)
    }

    pub(crate) fn layout(&self) -> Result<Vec<Segment>> {
        let mut out = match &self.gdn_states {
            CachedGdnStates::Exact(states) => recurrent_layout(
                self.pos,
                states.iter().zip(&self.gdn_windows),
                self.ple.as_ref().map(|(h, w)| (*h, w)),
                self.mtp_hidden.as_ref(),
                Segment::tensor(&self.idx_tail),
            ),
            CachedGdnStates::Int8 { codes, .. } => recurrent_layout_int8(
                self.pos,
                Segment::tensor(codes),
                self.gdn_windows.iter(),
                self.ple.as_ref().map(|(h, w)| (*h, w)),
                self.mtp_hidden.as_ref(),
                Segment::tensor(&self.idx_tail),
            ),
        };
        if let Some(d) = &self.dflash2 {
            out.extend(d.section(self.pos, self.hybrid_mtp_valid));
        }
        Ok(out)
    }
}

/// Reads the end of a snapshot file at `pos`: the DFlash2 rings, for a load with
/// the drafter `draft` whose rings have the given slots, and whether the MTP
/// caches beside them are current. Nobody vouches for those when the section is
/// unusable.
pub(super) fn read_drafter(
    ctx: &MetalContext,
    draft: Option<(&DFlash2Config, usize)>,
    pos: usize,
    r: &mut dyn Read,
) -> Result<(Option<DFlash2Snapshot>, bool)> {
    let Some((cfg, slots)) = draft else {
        crate::dflash2::skip_section(r, "Qwen4Exp graph snapshot")?;
        return Ok((None, true));
    };
    Ok(match DFlash2Snapshot::read_section(ctx, cfg, slots, pos, r)? {
        Some((rings, mtp_valid)) => (Some(rings), mtp_valid),
        None => (None, false),
    })
}

/// Per-session KV caches, indexer keys, GDN recurrent states, PLE state, MTP
/// draft state, and DFlash2 sliding KV rings for [`Qwen4ExpGraphExec`].
pub(crate) struct Qwen4ExpGraphState {
    pub(super) id: u64,
    pub(crate) pos: usize,
    pub(crate) capacity: usize,
    pub(super) max_capacity: usize,
    pub(super) rope_delta: i64,
    pub(super) layers: Vec<LayerState>,
    pub(super) conv_slot: usize,
    pub(super) ple: Option<PleState>,
    pub(super) mtp: Option<MtpState>,
    pub(super) dflash2: Option<DFlash2State>,
    /// Indices of `full_attention` DFlash2 layers whose KV rings cannot wrap
    /// and therefore bound `capacity()` until grown via `ensure_capacity`.
    pub(super) dflash2_full_layers: Vec<usize>,
    pub(super) hybrid: Option<HybridDrafter>,
    pub(super) last_draft_dflash2: bool,
    pub(super) last_verified_dflash2: bool,
    pub(super) spec: Option<SpecPending>,
    #[cfg(target_os = "linux")]
    pub(super) deferred_gdn: Option<DeferredGdnPending>,
    #[cfg(target_os = "linux")]
    pub(super) tree: Option<super::tree::TreeSession>,
    #[cfg(target_os = "linux")]
    pub(super) ahead: SpecAhead,
    pub(super) draft_vocab: DraftVocab,
    pub(super) kv_format: KvFormat,
    /// Rotary dims and theta of the attention keys.
    pub(super) key_rope: (usize, f32),
    pub(super) cached_states: CachedStates,
    pub(super) kv_heads: usize,
    pub(super) head_dim: usize,
    pub(super) ratio: usize,
    /// Rows of each raw-key ring.
    pub(super) idx_rows: usize,
    /// Holds memory the caches have not grown into.
    pub(super) lender: Option<Rc<ExpertLender>>,
    /// What [`Self::snapshot`] allocates.
    pub(super) snapshot_bytes: u64,
}

impl Qwen4ExpGraphState {
    pub(super) fn use_dflash2(&self) -> bool {
        if self.dflash2.is_none() {
            return false;
        }
        self.hybrid.as_ref().is_none_or(|h| h.active() == DrafterKind::DFlash2)
    }

    pub(crate) fn position(&self) -> usize {
        self.pos
    }

    pub(crate) fn capacity(&self) -> usize {
        let mut cap = self.capacity;
        if let Some(dst) = &self.dflash2 {
            for &l in &self.dflash2_full_layers {
                if let Some(&slots) = dst.layer_ring_slots.get(l) {
                    cap = cap.min(slots);
                }
            }
        }
        cap
    }

    pub(crate) fn advance(&mut self, n: usize) {
        self.pos += n;
    }

    pub(crate) fn set_rope_delta(&mut self, delta: i64) -> Result<()> {
        self.rope_delta = delta;
        Ok(())
    }

    pub(crate) fn reset(&mut self) -> Result<()> {
        for lstate in &self.layers {
            if let LayerState::Gdn { state, conv_windows } = lstate {
                state.zero_fill();
                conv_windows[0].zero_fill();
                conv_windows[1].zero_fill();
            }
        }
        if let Some(ple) = &mut self.ple {
            ple.reset();
        }
        if let Some(mtp) = &self.mtp {
            mtp.hidden.zero_fill();
        }
        if let Some(df) = &self.dflash2 {
            df.reset();
        }
        if let Some(h) = &mut self.hybrid {
            h.reset();
        }
        self.last_draft_dflash2 = self.dflash2.is_some();
        self.last_verified_dflash2 = self.dflash2.is_some();
        self.spec = None;
        #[cfg(target_os = "linux")]
        {
            self.deferred_gdn = None;
            self.tree = None;
            self.ahead.drawn = None;
            self.ahead.verify.clear();
        }
        self.draft_vocab = Default::default();
        self.pos = 0;
        self.rope_delta = 0;
        self.conv_slot = 0;
        Ok(())
    }

    pub(crate) fn truncate(&mut self, pos: usize) {
        self.pos = self.pos.min(pos);
    }

    pub(crate) fn rollback(&mut self, pos: usize) -> Result<()> {
        ensure!(pos <= self.pos, "cannot rollback from {} to {pos}", self.pos);
        self.pos = pos;
        Ok(())
    }

    pub(crate) fn can_snapshot_at(&self) -> bool {
        false
    }

    pub(crate) fn snapshot_at(
        &self,
        _ctx: &MetalContext,
        _pos: usize,
        _fed_from: usize,
    ) -> Result<Option<Qwen4ExpGraphSnapshot>> {
        Ok(None)
    }

    fn attn_layers(&self) -> usize {
        raw_key_rings(&self.layers, self.mtp.as_ref()).count()
    }

    fn layer_bytes(&self, capacity: usize) -> usize {
        let (heads, dim) = (self.kv_heads, self.head_dim);
        kv_layer_bytes(self.kv_format, heads, dim, self.ratio, capacity)
    }

    /// What growing the caches to `capacity` allocates before it frees
    /// ([`kv_growth_bytes`]).
    fn growth_bytes(&self, capacity: usize) -> u64 {
        let (now, then) = (self.layer_bytes(self.capacity), self.layer_bytes(capacity));
        kv_growth_bytes(self.attn_layers(), now, then) as u64
    }

    /// Lends the experts the memory the caches will not grow into soon.
    pub(super) fn lend_idle(&self, ctx: &MetalContext) -> Result<()> {
        let Some(lender) = &self.lender else { return Ok(()) };
        let soon = self.capacity + LEND_STEPS_FREE * CAPACITY_STEP;
        lender
            .lend(ctx, self.growth_bytes(soon.min(round_capacity(self.max_capacity)?)))
    }

    fn cache_bytes(&self, capacity: usize) -> usize {
        self.attn_layers() * (self.layer_bytes(capacity) + raw_key_bytes(self.idx_rows))
    }

    pub(crate) fn bytes(&self) -> usize {
        let recurrent: usize = self
            .layers
            .iter()
            .map(|l| match l {
                LayerState::Gdn { state, conv_windows } => {
                    state.byte_len()
                        + conv_windows[0].byte_len()
                        + conv_windows[1].byte_len()
                }
                LayerState::Attn { .. } => 0,
            })
            .sum();
        let ple = self.ple.as_ref().map_or(0, |p| 2 * p.conv_windows[0].byte_len());
        let mtp = self.mtp.as_ref().map_or(0, |m| m.hidden.byte_len());
        let dflash2 = self.dflash2.as_ref().map_or(0, DFlash2State::bytes);
        recurrent + ple + mtp + dflash2 + self.cache_bytes(self.capacity)
    }

    fn grow_attn(
        &self,
        ctx: &MetalContext,
        lstate: &mut LayerState,
        capacity: usize,
    ) -> Result<()> {
        // The raw-key ring does not depend on the capacity and stays.
        let LayerState::Attn { k_cache, v_cache, blk_keys, .. } = lstate else {
            return Ok(());
        };
        let kv = || {
            KvCache::zeros(ctx, self.kv_format, self.kv_heads, capacity, self.head_dim)
        };
        let (rot, theta) = self.key_rope;
        let (k2, v2) = (kv()?.for_keys(rot, theta)?, kv()?);
        let b2 = alloc_block_keys(ctx, capacity, self.ratio)?;
        let mut copies = Vec::new();
        kv_copies(k_cache, &k2, self.pos, &mut copies)?;
        kv_copies(v_cache, &v2, self.pos, &mut copies)?;
        row_copy(blk_keys, &b2, self.pos.div_ceil(self.ratio), &mut copies)?;
        ctx.blit_copy(&copies)?;
        drop(copies);
        *k_cache = k2;
        *v_cache = v2;
        *blk_keys = b2;
        Ok(())
    }

    pub(crate) fn ensure_dflash2_full_capacity(
        &mut self,
        ctx: &MetalContext,
        tokens: usize,
    ) -> Result<()> {
        if let Some(dst) = &mut self.dflash2 {
            dst.ensure_full_capacity_for_pos(ctx, tokens, self.pos)?;
        }
        Ok(())
    }

    pub(crate) fn ensure_capacity(
        &mut self,
        ctx: &MetalContext,
        tokens: usize,
    ) -> Result<()> {
        ensure!(
            tokens <= self.max_capacity,
            "a session of {tokens} tokens exceeds max_capacity {}",
            self.max_capacity
        );
        self.ensure_dflash2_full_capacity(ctx, tokens)?;
        if tokens <= self.capacity {
            if crate::experts::expert_cache::has_active_borrow() {
                let _ =
                    crate::experts::expert_cache::ensure_active_state_kv_registered(
                        self.id,
                        self.cache_bytes(self.capacity) as u64,
                    )?;
            }
            return Ok(());
        }
        let capacity = round_capacity(tokens)?.min(self.max_capacity);
        // On low-RAM streaming loads with an active ExpertBorrowManager,
        // deterministically reclaim any conflicting borrowed expert slots
        // BEFORE allocating the grown KV buffers, tracking this state's bytes
        // by `self.id` so overlapping states do not clobber one another.
        // Resident loads pay zero cost (`has_active_borrow()` is always false).
        let borrow_active = crate::experts::expert_cache::has_active_borrow();
        let prev_kv_bytes = self.cache_bytes(self.capacity) as u64;
        if borrow_active {
            let _ = crate::experts::expert_cache::set_active_state_kv_bytes(
                self.id,
                self.cache_bytes(capacity) as u64,
            )?;
        }
        if let Some(lender) = &self.lender {
            lender.make_room(ctx, self.growth_bytes(capacity))?;
        }
        let mut layers = std::mem::take(&mut self.layers);
        for lstate in &mut layers {
            if let Err(err) = self.grow_attn(ctx, lstate, capacity) {
                self.layers = layers;
                if borrow_active {
                    let _ = crate::experts::expert_cache::set_active_state_kv_bytes(
                        self.id,
                        prev_kv_bytes,
                    );
                }
                return Err(err);
            }
        }
        self.layers = layers;
        if let Some(mut mtp) = self.mtp.take() {
            if let Err(err) = self.grow_attn(ctx, &mut mtp.layer, capacity) {
                self.mtp = Some(mtp);
                if borrow_active {
                    let _ = crate::experts::expert_cache::set_active_state_kv_bytes(
                        self.id,
                        prev_kv_bytes,
                    );
                }
                return Err(err);
            }
            self.mtp = Some(mtp);
        }
        self.capacity = capacity;
        Ok(())
    }

    pub(crate) fn snapshot(&self, ctx: &MetalContext) -> Result<Qwen4ExpGraphSnapshot> {
        ensure!(self.spec.is_none(), "snapshot while a speculative step is pending");
        #[cfg(target_os = "linux")]
        ensure!(
            self.deferred_gdn.is_none(),
            "snapshot while deferred GDN verify rows are unflushed"
        );
        #[cfg(target_os = "linux")]
        ensure!(
            self.tree.as_ref().is_none_or(|t| !t.has_pending() && !t.has_deferred()),
            "snapshot while tree verification or deferred tree GDN rows are pending"
        );
        if let Some(lender) = &self.lender {
            lender.make_room_beside(ctx, self.snapshot_bytes)?;
        }
        let slot = self.conv_slot;
        let gdn_state_refs: Vec<&Tensor> = self
            .layers
            .iter()
            .filter_map(|l| match l {
                LayerState::Gdn { state, .. } => Some(state),
                LayerState::Attn { .. } => None,
            })
            .collect();
        let mut aux_sources = Vec::new();
        for l in &self.layers {
            if let LayerState::Gdn { conv_windows, .. } = l {
                aux_sources.push(&conv_windows[slot]);
            }
        }
        aux_sources.extend(self.ple.as_ref().map(|p| &p.conv_windows[slot]));
        aux_sources.extend(self.mtp.as_ref().map(|m| &m.hidden));

        let gdn_states = match self.cached_states {
            CachedStates::Exact => {
                CachedGdnStates::Exact(clone_tensors(ctx, &gdn_state_refs)?)
            }
            CachedStates::Int8 => {
                if let Some(first) = gdn_state_refs.first() {
                    let s = first.shape();
                    ensure!(s.len() == 3, "unexpected GDN state shape {s:?}");
                    let (rows, cols) = (s[0] * s[1], s[2]);
                    let layers = gdn_state_refs.len();
                    let total = layers * state_codec_layer_bytes(rows, cols);
                    let codes = Tensor::uninit(ctx, &[total], DType::I8)?;
                    state_codec::quantize_f32_ptrs(
                        ctx,
                        &gdn_state_refs,
                        &codes,
                        rows,
                        cols,
                    )?;
                    CachedGdnStates::Int8 { codes, layers, rows, cols }
                } else {
                    CachedGdnStates::Exact(Vec::new())
                }
            }
        };
        let rings = || raw_key_rings(&self.layers, self.mtp.as_ref());
        let idx_tail =
            Tensor::zeros(ctx, &[rings().count(), self.ratio, INDEXER_D], DType::BF16)?;
        let aux = aux_sources
            .iter()
            .map(|t| Tensor::zeros(ctx, t.shape(), t.dtype()))
            .collect::<Result<Vec<_>>>()?;
        let mut blits: Vec<_> = aux_sources
            .iter()
            .zip(&aux)
            .map(|(&src, dst)| BlitCopy {
                src,
                src_offset: 0,
                dst,
                dst_offset: 0,
                len: src.byte_len(),
            })
            .collect();
        raw_tail_copies(rings(), &idx_tail, self.pos, false, &mut blits);
        ctx.blit_copy(&blits)?;
        drop(blits);
        let mut copies = aux.into_iter();
        let mut next = || copies.next().expect("one copy per source");
        let gdn_windows = self
            .layers
            .iter()
            .filter_map(|l| matches!(l, LayerState::Gdn { .. }).then(&mut next))
            .collect();
        let ple = self.ple.as_ref().map(|p| (p.hist, next()));
        let mtp_hidden = self.mtp.as_ref().map(|_| next());
        let dflash2 = self.dflash2.as_ref().map(|d| d.snapshot(ctx)).transpose()?;
        let hybrid_mtp_valid = self.hybrid.as_ref().is_none_or(|h| h.mtp_valid());
        Ok(Qwen4ExpGraphSnapshot {
            pos: self.pos,
            gdn_states,
            gdn_windows,
            ple,
            mtp_hidden,
            idx_tail,
            dflash2,
            hybrid_mtp_valid,
            draft_vocab: self.draft_vocab.at(self.pos),
        })
    }

    pub(crate) fn restore(
        &mut self,
        ctx: &MetalContext,
        snapshot: &Qwen4ExpGraphSnapshot,
    ) -> Result<()> {
        ensure!(
            snapshot.pos <= self.capacity,
            "snapshot position {} exceeds capacity {}",
            snapshot.pos,
            self.capacity
        );
        let live_gdn: Vec<(&Tensor, &Tensor)> = self
            .layers
            .iter()
            .filter_map(|l| match l {
                LayerState::Gdn { state, conv_windows } => {
                    Some((state, &conv_windows[0]))
                }
                LayerState::Attn { .. } => None,
            })
            .collect();
        ensure!(
            live_gdn.len() == snapshot.gdn_windows.len(),
            "snapshot GDN window count mismatch"
        );
        let mut copies = Vec::new();
        match &snapshot.gdn_states {
            CachedGdnStates::Exact(states) => {
                ensure!(
                    live_gdn.len() == states.len(),
                    "snapshot GDN layer count mismatch"
                );
                for ((state, _), src) in live_gdn.iter().zip(states) {
                    copies.push(BlitCopy {
                        src,
                        src_offset: 0,
                        dst: state,
                        dst_offset: 0,
                        len: state.byte_len(),
                    });
                }
            }
            CachedGdnStates::Int8 { codes, layers, rows, cols } => {
                let state_refs: Vec<&Tensor> =
                    live_gdn.iter().map(|(s, _)| *s).collect();
                ensure!(
                    state_refs.len() == *layers,
                    "snapshot INT8 GDN layer count mismatch"
                );
                if *layers > 0 {
                    state_codec::dequantize_f32_ptrs(
                        ctx,
                        codes,
                        &state_refs,
                        *rows,
                        *cols,
                    )?;
                }
            }
        }
        for ((_, window), src_w) in live_gdn.iter().zip(&snapshot.gdn_windows) {
            copies.push(BlitCopy {
                src: src_w,
                src_offset: 0,
                dst: window,
                dst_offset: 0,
                len: src_w.byte_len(),
            });
        }
        match (&mut self.ple, &snapshot.ple) {
            (Some(p), Some((hist, w))) => {
                p.hist = *hist;
                copies.push(BlitCopy {
                    src: w,
                    src_offset: 0,
                    dst: &p.conv_windows[0],
                    dst_offset: 0,
                    len: w.byte_len(),
                });
            }
            (None, None) => {}
            _ => bail!("snapshot PLE state mismatch"),
        }
        match (&self.mtp, &snapshot.mtp_hidden) {
            (Some(m), Some(h)) => {
                copies.push(BlitCopy {
                    src: h,
                    src_offset: 0,
                    dst: &m.hidden,
                    dst_offset: 0,
                    len: h.byte_len(),
                });
            }
            (None, None) => {}
            _ => bail!("snapshot draft-head state mismatch"),
        }
        let rings = || raw_key_rings(&self.layers, self.mtp.as_ref());
        ensure!(
            snapshot.idx_tail.shape() == [rings().count(), self.ratio, INDEXER_D],
            "snapshot raw-key tail mismatch"
        );
        raw_tail_copies(rings(), &snapshot.idx_tail, snapshot.pos, true, &mut copies);
        ctx.blit_copy(&copies)?;
        match (&mut self.dflash2, &snapshot.dflash2) {
            (Some(dst), Some(snap)) => dst.restore(ctx, snap)?,
            // Read from disk without a usable drafter section.
            (Some(dst), None) => dst.reset(),
            (None, None) => {}
            _ => bail!("snapshot DFlash2 state mismatch"),
        }
        if let Some(h) = &mut self.hybrid {
            h.reset();
            h.set_mtp_valid(snapshot.hybrid_mtp_valid);
        }
        self.last_draft_dflash2 = self.dflash2.is_some();
        self.last_verified_dflash2 = self.dflash2.is_some();
        self.pos = snapshot.pos;
        self.conv_slot = 0;
        self.spec = None;
        #[cfg(target_os = "linux")]
        {
            self.deferred_gdn = None;
            self.tree = None;
            self.ahead.drawn = None;
            self.ahead.verify.clear();
        }
        self.draft_vocab = snapshot.draft_vocab;
        Ok(())
    }

    /// The bytes of the `idx_tail` a snapshot taken now would hold.
    fn live_raw_tail(&self) -> Vec<u8> {
        let row_bytes = INDEXER_D * DType::BF16.size();
        let mut out = Vec::new();
        for ring in raw_key_rings(&self.layers, self.mtp.as_ref()) {
            let base = out.len();
            out.resize(base + self.ratio * row_bytes, 0);
            for (row, tail_row, rows) in
                raw_tail_spans(self.pos, self.ratio, ring.shape()[0])
            {
                let len = rows * row_bytes;
                out[base + tail_row * row_bytes..][..len]
                    .copy_from_slice(&ring.raw_bytes()[row * row_bytes..][..len]);
            }
        }
        out
    }

    pub(crate) fn live_layout(&self) -> Result<Vec<Segment>> {
        ensure!(self.spec.is_none(), "a speculative step is still pending");
        #[cfg(target_os = "linux")]
        ensure!(self.deferred_gdn.is_none(), "deferred GDN state is still pending");
        #[cfg(target_os = "linux")]
        ensure!(
            self.tree.as_ref().is_none_or(|t| !t.has_pending() && !t.has_deferred()),
            "tree verification or deferred tree GDN state is still pending"
        );
        let slot = self.conv_slot;
        let mut out = match self.cached_states {
            CachedStates::Exact => recurrent_layout(
                self.pos,
                self.layers.iter().filter_map(|l| match l {
                    LayerState::Gdn { state, conv_windows } => {
                        Some((state, &conv_windows[slot]))
                    }
                    LayerState::Attn { .. } => None,
                }),
                self.ple.as_ref().map(|p| (p.hist, &p.conv_windows[slot])),
                self.mtp.as_ref().map(|m| &m.hidden),
                Segment::Bytes(self.live_raw_tail()),
            ),
            CachedStates::Int8 => {
                let mut codes = Vec::new();
                let mut windows = Vec::new();
                for l in &self.layers {
                    if let LayerState::Gdn { state, conv_windows } = l {
                        let s = state.shape();
                        ensure!(s.len() == 3, "unexpected GDN state shape {s:?}");
                        let (rows, cols) = (s[0] * s[1], s[2]);
                        codes.extend_from_slice(
                            &state_codec::quantize_f32_bytes_to_codec_bytes(
                                state.raw_bytes(),
                                rows,
                                cols,
                            )?,
                        );
                        windows.push(&conv_windows[slot]);
                    }
                }
                recurrent_layout_int8(
                    self.pos,
                    Segment::Bytes(codes),
                    windows.into_iter(),
                    self.ple.as_ref().map(|p| (p.hist, &p.conv_windows[slot])),
                    self.mtp.as_ref().map(|m| &m.hidden),
                    Segment::Bytes(self.live_raw_tail()),
                )
            }
        };
        if let Some(d) = &self.dflash2 {
            let mtp_valid = self.hybrid.as_ref().is_none_or(|h| h.mtp_valid());
            out.extend(d.section(self.pos, mtp_valid));
        }
        Ok(out)
    }

    /// The per-token stores of the first `tokens` tokens. The raw indexer keys
    /// are not among them: a snapshot carries the few a resume reads.
    pub(crate) fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        ensure!(tokens <= written, "prefix tokens {tokens} exceeds written {written}");
        ensure!(written <= MAX_SEQ, "invalid Qwen4 prefix length {written}");
        for lstate in self.layers.iter().chain(self.mtp.as_ref().map(|m| &m.layer)) {
            let LayerState::Attn { k_cache, v_cache, blk_keys, .. } = lstate else {
                continue;
            };
            let format = Kv::pair_format(&k_cache.kv(), &v_cache.kv())?;
            let (heads, capacity, _) = k_cache.kv().shape();
            ensure!(tokens <= capacity, "prefix {tokens} exceeds capacity {capacity}");
            let (blocks, written_blocks) =
                (tokens.div_ceil(self.ratio), written.div_ceil(self.ratio));
            ensure!(
                blocks <= blk_keys.shape()[0],
                "prefix needs {blocks} block keys, state holds {}",
                blk_keys.shape()[0]
            );
            let skip = written - tokens;
            let k_w = k_cache.values.shape()[2];
            let v_w = v_cache.values.shape()[2];
            for h in 0..heads {
                visitor.rows(&k_cache.values, h * capacity, tokens, skip, k_w)?;
            }
            for h in 0..heads {
                visitor.rows(&v_cache.values, h * capacity, tokens, skip, v_w)?;
            }
            if format != KvFormat::Bf16 {
                let ks = k_cache.scales.as_ref().context("missing K scales")?;
                let vs = v_cache.scales.as_ref().context("missing V scales")?;
                for h in 0..heads {
                    visitor.rows(ks, h * capacity, tokens, skip, ks.shape()[2])?;
                }
                for h in 0..heads {
                    visitor.rows(vs, h * capacity, tokens, skip, vs.shape()[2])?;
                }
            }
            for side in k_cache.side.iter().chain(v_cache.side.iter()) {
                visitor.rows(side, 0, 1, 0, side.numel())?;
            }
            visitor.rows(
                blk_keys,
                0,
                blocks,
                written_blocks - blocks,
                blk_keys.shape()[1],
            )?;
        }
        Ok(())
    }

    /// Copies the per-token stores of `from`'s first `tokens` tokens. The
    /// caller restores a snapshot at `tokens` next, which brings the recurrent
    /// states and the raw indexer keys behind it.
    pub(crate) fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        ensure!(tokens <= from.pos, "prefix of {tokens} from a state at {}", from.pos);
        ensure!(
            self.dflash2.is_some() == from.dflash2.is_some(),
            "DFlash2 state mismatch between sessions"
        );
        self.ensure_capacity(ctx, tokens)?;
        let mut copies = Vec::new();
        for (dst, src) in self.layers.iter().zip(&from.layers) {
            if let (
                LayerState::Attn { k_cache, v_cache, blk_keys, .. },
                LayerState::Attn { k_cache: k0, v_cache: v0, blk_keys: b0, .. },
            ) = (dst, src)
            {
                kv_copies(k0, k_cache, tokens, &mut copies)?;
                kv_copies(v0, v_cache, tokens, &mut copies)?;
                row_copy(b0, blk_keys, tokens.div_ceil(self.ratio), &mut copies)?;
            }
        }
        match (&self.mtp, &from.mtp) {
            (Some(dst), Some(src)) => {
                if let (
                    LayerState::Attn { k_cache, v_cache, blk_keys, .. },
                    LayerState::Attn { k_cache: k0, v_cache: v0, blk_keys: b0, .. },
                ) = (&dst.layer, &src.layer)
                {
                    kv_copies(k0, k_cache, tokens, &mut copies)?;
                    kv_copies(v0, v_cache, tokens, &mut copies)?;
                    row_copy(b0, blk_keys, tokens.div_ceil(self.ratio), &mut copies)?;
                }
            }
            (None, None) => {}
            _ => bail!("draft-head state mismatch between sessions"),
        }
        ctx.blit_copy(&copies)
    }
}

// --- scratch structs -------------------------------------------------------

impl Drop for Qwen4ExpGraphState {
    fn drop(&mut self) {
        if crate::experts::expert_cache::has_active_borrow() {
            let _ = crate::experts::expert_cache::set_active_state_kv_bytes(self.id, 0);
        }
    }
}

pub(super) struct QsaScratch {
    pub(super) scores: Tensor,
    pub(super) sel: Tensor,
    pub(super) n_sel: Tensor,
    pub(super) partials: Tensor,
    pub(super) stats: Tensor,
    pub(super) route: SparseAttnRoute,
}

impl QsaScratch {
    pub(super) fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        max_seq: usize,
        qb: usize,
    ) -> Result<Self> {
        let idx = &cfg.indexer;
        let max_blocks = (max_seq / idx.compress_ratio).max(1);
        let k_max = idx.block_topk();
        let slots = qsa::split_scratch_slots(qb, k_max, idx.compress_ratio);
        let nq = cfg.num_attention_heads;
        Ok(Self {
            scores: Tensor::zeros(ctx, &[qb, max_blocks], DType::F32)?,
            sel: Tensor::zeros(ctx, &[qb, k_max], DType::U32)?,
            n_sel: Tensor::zeros(ctx, &[qb], DType::U32)?,
            partials: Tensor::zeros(ctx, &[slots * nq, cfg.head_dim], DType::F32)?,
            stats: Tensor::zeros(ctx, &[slots * nq, 2], DType::F32)?,
            route: if ctx.matrix_units() || qsa::qsa_attention_m8_supported(ctx) {
                SparseAttnRoute::from_env()
            } else {
                SparseAttnRoute::Split
            },
        })
    }

    pub(super) fn split_scratch(&self) -> SparseSplitScratch<'_> {
        SparseSplitScratch { partials: &self.partials, stats: &self.stats }
    }
}

pub(super) struct PleScratch {
    pub(super) ids: Tensor,
    pub(super) stage: Option<Rc<StagedRows>>,
    pub(super) stage_alt: Option<Rc<StagedRows>>,
    pub(super) emb: Tensor,
    pub(super) key: Tensor,
    pub(super) key_n: Tensor,
    pub(super) query_n: Tensor,
    pub(super) value: Tensor,
    pub(super) gated: Tensor,
    pub(super) gated_n: Tensor,
}

impl PleScratch {
    pub(super) fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        rows: usize,
        table: &NgramTable,
        double_staging: bool,
    ) -> Result<Self> {
        let ple = cfg.ple.as_ref().expect("PLE scratch without PLE config");
        let (h, wide) = (cfg.hidden_size, cfg.hc_width());
        let bf = DType::BF16;
        let heads = ple.ngram_heads();
        let (ids, stage, stage_alt) = match table {
            NgramTable::Resident(_) => {
                (Tensor::zeros(ctx, &[rows, heads], DType::U32)?, None, None)
            }
            NgramTable::Paged(paged) => {
                let seq: Vec<u32> = (0..(rows * heads) as u32).collect();
                let ids = Tensor::from_bytes(
                    ctx,
                    bytemuck::cast_slice(&seq),
                    &[rows, heads],
                    DType::U32,
                )?;
                let make = || -> Result<Rc<StagedRows>> {
                    Ok(Rc::new(StagedRows::new(ctx, paged, rows * heads)?))
                };
                let alt = if double_staging { Some(make()?) } else { None };
                (ids, Some(make()?), alt)
            }
        };
        Ok(Self {
            ids,
            stage,
            stage_alt,
            emb: Tensor::zeros(ctx, &[rows, ple.embed_dim], bf)?,
            key: Tensor::zeros(ctx, &[rows, wide], bf)?,
            key_n: Tensor::zeros(ctx, &[rows, wide], bf)?,
            query_n: Tensor::zeros(ctx, &[rows, wide], bf)?,
            value: Tensor::zeros(ctx, &[rows, h], bf)?,
            gated: Tensor::zeros(ctx, &[rows, wide], bf)?,
            gated_n: Tensor::zeros(ctx, &[rows, wide], bf)?,
        })
    }

    pub(super) fn rows(&self, m: usize) -> Result<Self> {
        self.rows_on(m, 0)
    }

    pub(super) fn rows_on(&self, m: usize, buffer: usize) -> Result<Self> {
        let stage = match buffer {
            0 => self.stage.clone(),
            1 => {
                ensure!(
                    self.stage_alt.is_some() || self.stage.is_none(),
                    "no second n-gram staging buffer"
                );
                self.stage_alt.clone()
            }
            _ => bail!("n-gram staging buffer {buffer} of 2"),
        };
        Ok(Self {
            ids: prefix_rows(&self.ids, m)?,
            stage,
            stage_alt: None,
            emb: prefix_rows(&self.emb, m)?,
            key: prefix_rows(&self.key, m)?,
            key_n: prefix_rows(&self.key_n, m)?,
            query_n: prefix_rows(&self.query_n, m)?,
            value: prefix_rows(&self.value, m)?,
            gated: prefix_rows(&self.gated, m)?,
            gated_n: prefix_rows(&self.gated_n, m)?,
        })
    }
}

pub(super) struct HcScratch {
    pub(super) hn: Tensor,
    pub(super) down: Tensor,
    pub(super) act: Tensor,
    pub(super) up: Tensor,
    pub(super) mixed: Tensor,
    pub(super) inj: Tensor,
    pub(super) inv_rms: Tensor,
}

impl HcScratch {
    pub(super) fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        rows: usize,
    ) -> Result<Self> {
        let (h, wide, g) = (cfg.hidden_size, cfg.hc_width(), cfg.hc_count);
        let bf = DType::BF16;
        Ok(Self {
            hn: Tensor::zeros(ctx, &[rows, wide], bf)?,
            down: Tensor::zeros(ctx, &[rows, cfg.hc_lowrank], bf)?,
            act: Tensor::zeros(ctx, &[rows, cfg.hc_lowrank], bf)?,
            up: Tensor::zeros(ctx, &[rows, wide], bf)?,
            mixed: Tensor::zeros(ctx, &[rows, h], bf)?,
            inj: Tensor::zeros(ctx, &[rows, g], bf)?,
            inv_rms: Tensor::zeros(ctx, &[rows, g], DType::F32)?,
        })
    }

    pub(super) fn rows(&self, m: usize) -> Result<Self> {
        Ok(Self {
            hn: prefix_rows(&self.hn, m)?,
            down: prefix_rows(&self.down, m)?,
            act: prefix_rows(&self.act, m)?,
            up: prefix_rows(&self.up, m)?,
            mixed: prefix_rows(&self.mixed, m)?,
            inj: prefix_rows(&self.inj, m)?,
            inv_rms: prefix_rows(&self.inv_rms, m)?,
        })
    }
}

pub(super) struct GdnStageScratch {
    pub(super) qk_norm: Tensor,
    pub(super) decay: Tensor,
    pub(super) beta: Tensor,
    pub(super) chunk: Option<[Tensor; 4]>,
}

impl GdnStageScratch {
    pub(super) fn new(
        ctx: &MetalContext,
        m: usize,
        hk: usize,
        heads: usize,
    ) -> Result<Self> {
        let chunk = if ctx.matrix_units() {
            let [w, u, p, g] = gdn_chunk_staging_shapes(m, heads);
            Some([
                Tensor::zeros(ctx, &w.0, w.1)?,
                Tensor::zeros(ctx, &u.0, u.1)?,
                Tensor::zeros(ctx, &p.0, p.1)?,
                Tensor::zeros(ctx, &g.0, g.1)?,
            ])
        } else {
            None
        };
        Ok(Self {
            qk_norm: Tensor::zeros(ctx, &[m, 2 * hk * GDN_HEAD_DIM], DType::BF16)?,
            decay: Tensor::zeros(ctx, &[m, heads], DType::F32)?,
            beta: Tensor::zeros(ctx, &[m, heads], DType::F32)?,
            chunk,
        })
    }

    fn prefix(&self, m: usize) -> Result<Self> {
        let chunk = match &self.chunk {
            Some([w, u, p, g]) => Some([
                prefix_rows(w, m)?,
                prefix_rows(u, m)?,
                prefix_rows(p, m)?,
                prefix_rows(g, m)?,
            ]),
            None => None,
        };
        Ok(Self {
            qk_norm: prefix_rows(&self.qk_norm, m)?,
            decay: prefix_rows(&self.decay, m)?,
            beta: prefix_rows(&self.beta, m)?,
            chunk,
        })
    }

    pub(super) fn staging(&self) -> GdnRegscanStaging<'_> {
        GdnRegscanStaging {
            qk_norm: &self.qk_norm,
            decay: &self.decay,
            beta: &self.beta,
            chunk: self.chunk.as_ref().map(|[w, u, p, g]| GdnChunkStaging {
                w,
                u,
                p,
                g,
            }),
        }
    }
}

pub(super) struct SpecScratch {
    /// Current row capacity of per-verify-row buffers (`verify_tokens`,
    /// `mtp_ids`, `conv_in`, `ple_conv_in`, `deferred_kv`, `deferred_gates`,
    /// `verify_gates`). Starts at `neural_max + 1` (`<= 16`) and grows lazily up
    /// to `copy_verify_max + 1` (`<= 256`) on the first wide `ContextCopy` burst.
    /// `logits` stays bounded to `neural_max + 1` (`<= 16`) because wide verify
    /// chunks the F32 LM-head projection into skinny/GEMV tiles.
    pub(super) verify_rows: usize,
    pub(super) verify_gates: Option<(Tensor, Tensor)>,
    pub(super) mid: Vec<Tensor>,
    #[cfg(target_os = "linux")]
    pub(super) state_before: Vec<Tensor>,
    #[cfg(target_os = "linux")]
    pub(super) gdn_gates: Vec<Tensor>,
    #[cfg(target_os = "linux")]
    pub(super) deferred_kv: Vec<Tensor>,
    #[cfg(target_os = "linux")]
    pub(super) deferred_gates: Vec<Tensor>,
    #[cfg(target_os = "linux")]
    pub(super) deferred_commit_ptrs: Tensor,
    #[cfg(target_os = "linux")]
    pub(super) deferred_ptrs_tag: AtomicU64,
    pub(super) conv_in: Vec<Tensor>,
    pub(super) ple_conv_in: Option<Tensor>,
    pub(super) logits: Tensor,
    pub(super) draft_logits: Option<Tensor>,
    pub(super) draft_probs: Tensor,
    pub(super) prob_sums: Tensor,
    pub(super) verify_tokens: Tensor,
    pub(super) draft_tokens: Tensor,
    pub(super) dists: DraftDists,
    pub(super) mtp_ids: Tensor,
    pub(super) ctrl: Tensor,
    pub(super) draft_indirect: Tensor,
    #[cfg(target_os = "linux")]
    pub(super) draft_gate_specs: Tensor,
    #[cfg(target_os = "linux")]
    pub(super) draft_gate_ind: Tensor,
    #[cfg(target_os = "linux")]
    pub(super) rollback_copy_ptrs: Tensor,
    #[cfg(target_os = "linux")]
    pub(super) rollback_replay_ptrs: [Tensor; 2],
    #[cfg(target_os = "linux")]
    pub(super) rollback_conv_ptrs: [Tensor; 2],
    #[cfg(target_os = "linux")]
    pub(super) rollback_ptrs_tag: AtomicU64,
    pub(super) chain_in: Tensor,
}

impl SpecScratch {
    pub(super) fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        max_drafts: usize,
    ) -> Result<Self> {
        let max_drafts = max_drafts.clamp(1, MAX_DRAFTS);
        let heads = cfg.linear_num_value_heads;
        let c = cfg.gdn_conv_channels();
        let gdn_layers = cfg
            .layer_types
            .iter()
            .filter(|t| matches!(t, LayerType::LinearAttention))
            .count();
        let rows = max_drafts + 1;
        #[cfg(target_os = "linux")]
        let replay_capable = gdn_layers > 0
            && crate::kernels::gdn::gdn_replay_enabled(ctx)
            && cfg.linear_conv_kernel_dim == 4
            && heads > 0
            && cfg.linear_num_key_heads > 0
            && heads.is_multiple_of(cfg.linear_num_key_heads);
        #[cfg(target_os = "linux")]
        let use_deferred =
            replay_capable && crate::kernels::gdn::gdn_deferred_enabled(ctx);
        #[cfg(target_os = "linux")]
        let use_replay = replay_capable && !use_deferred;
        #[cfg(not(target_os = "linux"))]
        let (use_replay, use_deferred) = (false, false);
        Ok(Self {
            verify_rows: rows,
            verify_gates: if cfg!(target_os = "linux") && cfg.gguf_down_cols.is_some() {
                Some((
                    Tensor::zeros(ctx, &[rows, cfg.num_experts], DType::F32)?,
                    Tensor::zeros(ctx, &[rows], DType::F32)?,
                ))
            } else {
                None
            },
            mid: if use_replay || use_deferred {
                Vec::new()
            } else {
                (0..gdn_layers)
                    .map(|_| {
                        Tensor::zeros(
                            ctx,
                            &[max_drafts, heads, GDN_HEAD_DIM, GDN_HEAD_DIM],
                            GDN_STATE_DTYPE,
                        )
                    })
                    .collect::<Result<_>>()?
            },
            #[cfg(target_os = "linux")]
            state_before: if use_replay {
                (0..gdn_layers)
                    .map(|_| {
                        Tensor::zeros(
                            ctx,
                            &[heads, GDN_HEAD_DIM, GDN_HEAD_DIM],
                            GDN_STATE_DTYPE,
                        )
                    })
                    .collect::<Result<_>>()?
            } else {
                Vec::new()
            },
            #[cfg(target_os = "linux")]
            gdn_gates: if use_replay {
                (0..gdn_layers)
                    .map(|_| Tensor::zeros(ctx, &[rows, 2, heads], DType::F32))
                    .collect::<Result<_>>()?
            } else {
                Vec::new()
            },
            #[cfg(target_os = "linux")]
            deferred_kv: if use_deferred {
                (0..gdn_layers)
                    .map(|_| {
                        Tensor::zeros(
                            ctx,
                            &[rows, 2 * heads, GDN_HEAD_DIM],
                            DType::BF16,
                        )
                    })
                    .collect::<Result<_>>()?
            } else {
                Vec::new()
            },
            #[cfg(target_os = "linux")]
            deferred_gates: if use_deferred {
                (0..gdn_layers)
                    .map(|_| Tensor::zeros(ctx, &[rows, 3, heads], DType::F32))
                    .collect::<Result<_>>()?
            } else {
                Vec::new()
            },
            #[cfg(target_os = "linux")]
            deferred_commit_ptrs: Tensor::zeros(
                ctx,
                &[(gdn_layers * 6).max(6)],
                DType::U32,
            )?,
            #[cfg(target_os = "linux")]
            deferred_ptrs_tag: AtomicU64::new(0),
            conv_in: (0..gdn_layers)
                .map(|_| Tensor::zeros(ctx, &[rows, c], DType::BF16))
                .collect::<Result<_>>()?,
            ple_conv_in: cfg
                .ple
                .as_ref()
                .map(|_| Tensor::zeros(ctx, &[rows, cfg.hc_width()], DType::BF16))
                .transpose()?,
            logits: Tensor::zeros(ctx, &[rows, cfg.vocab_size], DType::F32)?,
            draft_logits: has_narrow_head(cfg)
                .then(|| {
                    Tensor::from_f32(
                        ctx,
                        &vec![f32::NEG_INFINITY; cfg.vocab_size],
                        &[cfg.vocab_size],
                    )
                })
                .transpose()?,
            draft_probs: Tensor::zeros(ctx, &[max_drafts], DType::F32)?,
            prob_sums: Tensor::zeros(ctx, &[ARGMAX_GROUPS], DType::F32)?,
            verify_tokens: Tensor::zeros(ctx, &[rows], DType::U32)?,
            draft_tokens: Tensor::zeros(ctx, &[max_drafts], DType::U32)?,
            dists: DraftDists::new(ctx, max_drafts)?,
            mtp_ids: Tensor::zeros(ctx, &[rows], DType::U32)?,
            ctrl: Tensor::zeros(ctx, &[ctrl_words(max_drafts)], DType::U32)?,
            draft_indirect: Tensor::zeros(ctx, &[max_drafts * 3], DType::U32)?,
            #[cfg(target_os = "linux")]
            draft_gate_specs: Tensor::zeros(ctx, &[max_drafts * 96 * 3], DType::U32)?,
            #[cfg(target_os = "linux")]
            draft_gate_ind: Tensor::zeros(ctx, &[max_drafts * 96 * 3], DType::U32)?,
            #[cfg(target_os = "linux")]
            rollback_copy_ptrs: Tensor::zeros(
                ctx,
                &[(gdn_layers * 4).max(4)],
                DType::U32,
            )?,
            #[cfg(target_os = "linux")]
            rollback_replay_ptrs: [
                Tensor::zeros(ctx, &[(gdn_layers * 12).max(12)], DType::U32)?,
                Tensor::zeros(ctx, &[(gdn_layers * 12).max(12)], DType::U32)?,
            ],
            #[cfg(target_os = "linux")]
            rollback_conv_ptrs: [
                Tensor::zeros(ctx, &[(gdn_layers * 6).max(6)], DType::U32)?,
                Tensor::zeros(ctx, &[(gdn_layers * 6).max(6)], DType::U32)?,
            ],
            #[cfg(target_os = "linux")]
            rollback_ptrs_tag: AtomicU64::new(0),
            chain_in: Tensor::zeros(ctx, &[1, cfg.hc_width()], DType::BF16)?,
        })
    }

    /// Bytes per verify row of what [`Self::ensure_rows`] grows.
    pub(super) fn row_bytes(&self) -> u64 {
        let gates = self.verify_gates.iter().flat_map(|(gate, up)| [gate, up]);
        let grown = gates
            .chain(&self.conv_in)
            .chain(&self.ple_conv_in)
            .chain([&self.verify_tokens, &self.mtp_ids]);
        #[cfg(target_os = "linux")]
        let grown = grown.chain(&self.deferred_kv).chain(&self.deferred_gates);
        let bytes: usize = grown.map(Tensor::byte_len).sum();
        (bytes / self.verify_rows.max(1)) as u64
    }

    /// Lazily grows per-verify-row buffers to `target_rows` for wide
    /// `ContextCopy` bursts (`16 < m <= copy_verify_max + 1`) while leaving
    /// neural draft buffers (`dists`, `draft_tokens`, `draft_probs`, `ctrl`,
    /// `draft_gate_*`) sized to `MAX_DRAFTS`.
    ///
    /// Callers MUST flush any pending `state.deferred_gdn` before calling this
    /// method when `target_rows > self.verify_rows`, because `deferred_kv` and
    /// `deferred_gates` are reallocated.
    pub(super) fn ensure_rows(
        &mut self,
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        target_rows: usize,
    ) -> Result<bool> {
        if target_rows <= self.verify_rows {
            return Ok(false);
        }
        let gdn_layers = cfg
            .layer_types
            .iter()
            .filter(|t| matches!(t, LayerType::LinearAttention))
            .count();
        #[cfg(target_os = "linux")]
        ensure!(
            self.mid.is_empty() && self.state_before.is_empty(),
            "wide copy verification ({target_rows} rows) requires deferred GDN commit"
        );
        #[cfg(not(target_os = "linux"))]
        ensure!(
            self.mid.is_empty(),
            "wide copy verification ({target_rows} rows) is unsupported without deferred GDN"
        );
        let heads = cfg.linear_num_value_heads;
        let c = cfg.gdn_conv_channels();

        // Free old per-row allocations before creating the larger ones so peak
        // GPU scratch stays bounded during the one-time expansion.
        if self.verify_gates.is_some() {
            self.verify_gates = None;
            self.verify_gates = Some((
                Tensor::zeros(ctx, &[target_rows, cfg.num_experts], DType::F32)?,
                Tensor::zeros(ctx, &[target_rows], DType::F32)?,
            ));
        }
        #[cfg(target_os = "linux")]
        if !self.deferred_kv.is_empty() {
            self.deferred_kv.clear();
            self.deferred_kv = (0..gdn_layers)
                .map(|_| {
                    Tensor::zeros(
                        ctx,
                        &[target_rows, 2 * heads, GDN_HEAD_DIM],
                        DType::BF16,
                    )
                })
                .collect::<Result<_>>()?;
            self.deferred_gates.clear();
            self.deferred_gates = (0..gdn_layers)
                .map(|_| Tensor::zeros(ctx, &[target_rows, 3, heads], DType::F32))
                .collect::<Result<_>>()?;
            self.deferred_ptrs_tag.store(0, Ordering::Relaxed);
        }
        if !self.conv_in.is_empty() {
            self.conv_in.clear();
            self.conv_in = (0..gdn_layers)
                .map(|_| Tensor::zeros(ctx, &[target_rows, c], DType::BF16))
                .collect::<Result<_>>()?;
        }
        if self.ple_conv_in.is_some() {
            self.ple_conv_in = None;
            self.ple_conv_in =
                Some(Tensor::zeros(ctx, &[target_rows, cfg.hc_width()], DType::BF16)?);
        }
        #[cfg(target_os = "linux")]
        self.rollback_ptrs_tag.store(0, Ordering::Relaxed);
        self.verify_tokens = Tensor::zeros(ctx, &[target_rows], DType::U32)?;
        self.mtp_ids = Tensor::zeros(ctx, &[target_rows], DType::U32)?;
        self.verify_rows = target_rows;
        Ok(true)
    }
}

#[cfg(target_os = "linux")]
pub(super) struct PrefillPipelineScratch {
    pub(super) m: usize,
    pub(super) ids: Tensor,
    pub(super) x: Option<Tensor>,
    pub(super) hyper: Tensor,
    pub(super) hc_mixed: Tensor,
    pub(super) hc_inj: Tensor,
    pub(super) branch_out: Tensor,
    pub(super) mixer_gated: Tensor,
    pub(super) mid_conv_window: Tensor,
    pub(super) ple_ids: Option<Tensor>,
    pub(super) mid_ple_conv_window: Option<Tensor>,
}

#[cfg(target_os = "linux")]
impl PrefillPipelineScratch {
    pub(super) fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        capacity: usize,
        embed_paged: bool,
        ple_table: Option<&NgramTable>,
    ) -> Result<Self> {
        ensure!(capacity > 0, "prefill pipeline scratch capacity must be nonzero");
        let m = capacity;
        let h = cfg.hidden_size;
        let g = cfg.hc_count;
        let dim_v = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let attn_hq = cfg.num_attention_heads * cfg.head_dim;
        let gated_w = dim_v.max(attn_hq);
        let conv_c = cfg.gdn_conv_channels();
        let kd = cfg.linear_conv_kernel_dim;
        let bf = DType::BF16;
        let ple_ids = match (&cfg.ple, ple_table) {
            (Some(ple), Some(NgramTable::Resident(_))) => {
                Some(Tensor::zeros(ctx, &[m, ple.ngram_heads()], DType::U32)?)
            }
            _ => None,
        };
        let mid_ple_conv_window = cfg
            .ple
            .as_ref()
            .map(|ple| Tensor::zeros(ctx, &[cfg.hc_width(), ple.conv_state_len()], bf))
            .transpose()?;
        Ok(Self {
            m,
            ids: Tensor::zeros(ctx, &[m], DType::U32)?,
            x: embed_paged.then(|| Tensor::zeros(ctx, &[m, h], bf)).transpose()?,
            hyper: Tensor::zeros(ctx, &[m, cfg.hc_width()], bf)?,
            hc_mixed: Tensor::zeros(ctx, &[m, h], bf)?,
            hc_inj: Tensor::zeros(ctx, &[m, g], bf)?,
            branch_out: Tensor::zeros(ctx, &[m, h], bf)?,
            mixer_gated: Tensor::zeros(ctx, &[m, gated_w], bf)?,
            mid_conv_window: Tensor::zeros(ctx, &[conv_c, kd - 1], bf)?,
            ple_ids,
            mid_ple_conv_window,
        })
    }

    pub(super) fn microbatch_b_view(
        &self,
        cfg: &Qwen4ExpConfig,
        capacity: &PrefillScratch,
        tokens_b: &[u32],
    ) -> Result<PrefillScratch> {
        let m = tokens_b.len();
        ensure!(
            m <= self.m,
            "microbatch B rows {m} exceed pipeline scratch {}",
            self.m
        );
        let dim_v = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let attn_hq = cfg.num_attention_heads * cfg.head_dim;
        let mut ps_b = capacity.rows(m)?;
        ps_b.ids = prefix_rows(&self.ids, m)?;
        ps_b.ids.write_bytes(bytemuck::cast_slice(tokens_b))?;
        if let Some(x_b) = &self.x {
            ps_b.x = prefix_rows(x_b, m)?;
            if let Some(e) = &capacity.embed {
                e.fill(tokens_b, &ps_b.x)?;
            }
        }
        ps_b.hyper = prefix_rows(&self.hyper, m)?;
        ps_b.hc.mixed = prefix_rows(&self.hc_mixed, m)?;
        ps_b.hc.inj = prefix_rows(&self.hc_inj, m)?;
        ps_b.branch_out = prefix_rows(&self.branch_out, m)?;
        ps_b.gdn_gated = self.mixer_gated.view(0, &[m, dim_v])?;
        ps_b.attn_gated = self.mixer_gated.view(0, &[m, attn_hq])?;
        if let Some(cap_ple) = &capacity.ple {
            ps_b.ple = Some(if cap_ple.stage_alt.is_some() {
                cap_ple.rows_on(m, 1)?
            } else {
                let mut ple_b = cap_ple.rows_on(m, 0)?;
                let ids_b = self
                    .ple_ids
                    .as_ref()
                    .context("resident PLE pipeline ids missing")?;
                ple_b.ids = prefix_rows(ids_b, m)?;
                ple_b
            });
        }
        Ok(ps_b)
    }
}

pub(super) struct PrefillScratch {
    pub(super) verify: bool,
    pub(super) m: usize,
    pub(super) ids: Tensor,
    pub(super) x: Tensor,
    pub(super) hyper: Tensor,
    pub(super) hc: HcScratch,
    pub(super) branch_out: Tensor,
    pub(super) mlp_gate: Tensor,
    pub(super) mlp_up: Tensor,
    pub(super) mlp_act: Tensor,
    pub(super) qkv: Tensor,
    pub(super) qkv_conv: Tensor,
    pub(super) z: Tensor,
    pub(super) a: Tensor,
    pub(super) b: Tensor,
    pub(super) gdn_out: Tensor,
    pub(super) gdn_gated: Tensor,
    pub(super) gdn_stage: GdnStageScratch,
    pub(super) qg: Tensor,
    pub(super) q: Tensor,
    pub(super) gate: Tensor,
    pub(super) k_new: Tensor,
    pub(super) v_new: Tensor,
    pub(super) attn_o: Tensor,
    pub(super) attn_gated: Tensor,
    pub(super) idx_qk: Tensor,
    pub(super) idx_q: Tensor,
    pub(super) stack: Tensor,
    pub(super) moe: PrefillMoeScratch,
    pub(super) qsa: QsaScratch,
    pub(super) ple: Option<PleScratch>,
    pub(super) mtp_hyper: Option<Tensor>,
    pub(super) mtp_hidden_in: Option<Tensor>,
    pub(super) kv_staging: Option<[Tensor; 2]>,
    #[cfg(target_os = "linux")]
    pub(super) attn_rows_split: Tensor,
    pub(super) embed: Option<Arc<PagedEmbed>>,
    pub(super) loop_prefill: Option<LoopPrefillScratch>,
}

impl PrefillScratch {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        capacity: usize,
        max_seq: usize,
        table: Option<&NgramTable>,
        with_mtp: bool,
        kv_format: KvFormat,
        double_staging: bool,
        embed: Option<Arc<PagedEmbed>>,
        loop_sidecar: Option<&LoopSidecarWeights>,
    ) -> Result<Self> {
        ensure!(capacity > 0, "prefill scratch capacity must be nonzero");
        let m = capacity;
        let h = cfg.hidden_size;
        let inter = cfg.shared_expert_intermediate_size;
        let dim_v = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let conv_c = cfg.gdn_conv_channels();
        let heads = cfg.linear_num_value_heads;
        let hk = cfg.linear_num_key_heads;
        let (nq, nkv, hd) =
            (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let nh = cfg.indexer.n_heads;
        let bf = DType::BF16;
        Ok(Self {
            verify: false,
            m,
            ids: Tensor::zeros(ctx, &[m], DType::U32)?,
            x: Tensor::zeros(ctx, &[m, h], bf)?,
            hyper: Tensor::zeros(ctx, &[m, cfg.hc_width()], bf)?,
            hc: HcScratch::new(ctx, cfg, m)?,
            branch_out: Tensor::zeros(ctx, &[m, h], bf)?,
            mlp_gate: Tensor::zeros(ctx, &[m, inter], bf)?,
            mlp_up: Tensor::zeros(ctx, &[m, inter], bf)?,
            mlp_act: Tensor::zeros(ctx, &[m, inter], bf)?,
            qkv: Tensor::zeros(ctx, &[m, conv_c], bf)?,
            qkv_conv: Tensor::zeros(ctx, &[m, conv_c], bf)?,
            z: Tensor::zeros(ctx, &[m, dim_v], bf)?,
            a: Tensor::zeros(ctx, &[m, heads], bf)?,
            b: Tensor::zeros(ctx, &[m, heads], bf)?,
            gdn_out: Tensor::zeros(ctx, &[m, heads, GDN_HEAD_DIM], bf)?,
            gdn_gated: Tensor::zeros(ctx, &[m, dim_v], bf)?,
            gdn_stage: GdnStageScratch::new(ctx, m, hk, heads)?,
            qg: Tensor::zeros(ctx, &[m, nq * 2 * hd], bf)?,
            q: Tensor::zeros(ctx, &[m, nq, hd], bf)?,
            gate: Tensor::zeros(ctx, &[m, nq, hd], bf)?,
            k_new: Tensor::zeros(ctx, &[m, nkv, hd], bf)?,
            v_new: Tensor::zeros(ctx, &[m, nkv, hd], bf)?,
            attn_o: Tensor::zeros(ctx, &[m, nq, hd], bf)?,
            attn_gated: Tensor::zeros(ctx, &[m, nq * hd], bf)?,
            idx_qk: Tensor::zeros(ctx, &[m, (nh + 1) * INDEXER_D], bf)?,
            idx_q: Tensor::zeros(ctx, &[m, nh, INDEXER_D], bf)?,
            stack: {
                let rows = m.min(skinny::DENSE_SMALLM_THRESHOLD);
                let width = (conv_c + dim_v + 2 * heads)
                    .max((nq * 2 + 2 * nkv) * hd)
                    .max(2 * inter);
                Tensor::zeros(ctx, &[rows, width], bf)?
            },
            moe: PrefillMoeScratch::new(ctx, &moe_dims(cfg), m)?,
            qsa: QsaScratch::new(ctx, cfg, max_seq, QSA_QUERY_BATCH.min(m))?,
            ple: table
                .map(|t| PleScratch::new(ctx, cfg, m, t, double_staging))
                .transpose()?,
            mtp_hyper: with_mtp
                .then(|| Tensor::zeros(ctx, &[m, cfg.hc_width()], bf))
                .transpose()?,
            mtp_hidden_in: with_mtp
                .then(|| Tensor::zeros(ctx, &[m, cfg.hc_width()], bf))
                .transpose()?,
            kv_staging: match kv_format {
                KvFormat::Bf16 => None,
                KvFormat::Q8 | KvFormat::Q4 | KvFormat::Nvfp4 | KvFormat::Nvfp4H => {
                    let cap = if cfg!(target_os = "linux")
                        && (ctx.matrix_units() || qsa::qsa_attention_m8_supported(ctx))
                    {
                        max_seq.min(16384).max(cfg.indexer.dense_limit())
                    } else {
                        cfg.indexer.dense_limit()
                    };
                    let shape = [nkv, cap, hd];
                    Some([
                        Tensor::zeros(ctx, &shape, bf)?,
                        Tensor::zeros(ctx, &shape, bf)?,
                    ])
                }
            },
            #[cfg(target_os = "linux")]
            attn_rows_split: Tensor::zeros(
                ctx,
                &[
                    if matches!(
                        kv_format,
                        KvFormat::Q8
                            | KvFormat::Q4
                            | KvFormat::Nvfp4
                            | KvFormat::Nvfp4H
                    ) {
                        sdpa_rows_split_q8_scratch_numel(
                            m.min(SDPA_ROWS_SPLIT_MAX_ROWS),
                            nq,
                            hd,
                            cfg.indexer.dense_limit() + SDPA_ROWS_SPLIT_MAX_ROWS,
                        )
                    } else if ctx.matrix_units() {
                        sdpa_rows_split_scratch_numel(
                            m.min(SDPA_ROWS_SPLIT_MAX_ROWS),
                            nq,
                            hd,
                            cfg.indexer.dense_limit() + SDPA_ROWS_SPLIT_MAX_ROWS,
                        )
                    } else {
                        1
                    },
                ],
                DType::F32,
            )?,
            embed,
            loop_prefill: loop_sidecar
                .filter(|sc| sc.num_passes > 1)
                .map(|sc| LoopPrefillScratch::new(ctx, cfg, sc, kv_format, m))
                .transpose()?,
        })
    }

    pub(super) fn for_verify(mut self, s: &Qwen4ExpGraphScratch) -> Result<Self> {
        self.verify = true;
        if let Some((router, gate)) =
            s.spec.as_ref().and_then(|sp| sp.verify_gates.as_ref())
        {
            self.moe.router_logits = prefix_rows(router, self.m)?;
            self.moe.shared_gate = prefix_rows(gate, self.m)?;
        }
        Ok(self)
    }

    pub(super) fn rows(&self, m: usize) -> Result<Self> {
        ensure!(m <= self.m, "chunk of {m} tokens exceeds scratch capacity {}", self.m);
        Ok(Self {
            verify: false,
            m,
            ids: prefix_rows(&self.ids, m)?,
            x: prefix_rows(&self.x, m)?,
            hyper: prefix_rows(&self.hyper, m)?,
            hc: self.hc.rows(m)?,
            branch_out: prefix_rows(&self.branch_out, m)?,
            mlp_gate: prefix_rows(&self.mlp_gate, m)?,
            mlp_up: prefix_rows(&self.mlp_up, m)?,
            mlp_act: prefix_rows(&self.mlp_act, m)?,
            qkv: prefix_rows(&self.qkv, m)?,
            qkv_conv: prefix_rows(&self.qkv_conv, m)?,
            z: prefix_rows(&self.z, m)?,
            a: prefix_rows(&self.a, m)?,
            b: prefix_rows(&self.b, m)?,
            gdn_out: prefix_rows(&self.gdn_out, m)?,
            gdn_gated: prefix_rows(&self.gdn_gated, m)?,
            gdn_stage: self.gdn_stage.prefix(m)?,
            qg: prefix_rows(&self.qg, m)?,
            q: prefix_rows(&self.q, m)?,
            gate: prefix_rows(&self.gate, m)?,
            k_new: prefix_rows(&self.k_new, m)?,
            v_new: prefix_rows(&self.v_new, m)?,
            attn_o: prefix_rows(&self.attn_o, m)?,
            attn_gated: prefix_rows(&self.attn_gated, m)?,
            idx_qk: prefix_rows(&self.idx_qk, m)?,
            idx_q: prefix_rows(&self.idx_q, m)?,
            stack: self.stack.view(0, self.stack.shape())?,
            moe: self.moe.chunk(m)?,
            qsa: QsaScratch {
                scores: self.qsa.scores.view(0, self.qsa.scores.shape())?,
                sel: self.qsa.sel.view(0, self.qsa.sel.shape())?,
                n_sel: self.qsa.n_sel.view(0, self.qsa.n_sel.shape())?,
                partials: self.qsa.partials.view(0, self.qsa.partials.shape())?,
                stats: self.qsa.stats.view(0, self.qsa.stats.shape())?,
                route: self.qsa.route,
            },
            ple: self.ple.as_ref().map(|p| p.rows(m)).transpose()?,
            mtp_hyper: self
                .mtp_hyper
                .as_ref()
                .map(|t| prefix_rows(t, m))
                .transpose()?,
            mtp_hidden_in: self
                .mtp_hidden_in
                .as_ref()
                .map(|t| prefix_rows(t, m))
                .transpose()?,
            kv_staging: self
                .kv_staging
                .as_ref()
                .map(|[k, v]| {
                    Ok::<_, anyhow::Error>([
                        k.view(0, k.shape())?,
                        v.view(0, v.shape())?,
                    ])
                })
                .transpose()?,
            #[cfg(target_os = "linux")]
            attn_rows_split: self
                .attn_rows_split
                .view(0, self.attn_rows_split.shape())?,
            embed: self.embed.clone(),
            loop_prefill: self
                .loop_prefill
                .as_ref()
                .map(|lp| lp.rows(m))
                .transpose()?,
        })
    }

    pub(super) fn chunk(&self, tokens: &[u32]) -> Result<Self> {
        let view = self.rows(tokens.len())?;
        view.ids.write_bytes(bytemuck::cast_slice(tokens))?;
        if let Some(e) = &self.embed {
            e.fill(tokens, &view.x)?;
        }
        Ok(view)
    }
}

/// What the chunks of a layer-major prefill keep between layers
/// ([`Qwen4ExpGraphExec::prefill_layer_major`]).
pub(super) struct LayerGroupScratch {
    /// Prompt tokens per group.
    pub(super) rows: usize,
    /// The residual streams, `[rows, streams * hidden]`.
    pub(super) hyper: Tensor,
    /// The DFlash2 taps of the group's last window.
    pub(super) aux: Option<Tensor>,
}

/// Reusable per-step decode and prefill intermediates for [`Qwen4ExpGraphExec`].
pub(crate) struct Qwen4ExpGraphScratch {
    pub(super) layer_group: Option<LayerGroupScratch>,
    pub(crate) sync: StepSync,
    pub(super) embed_row: Option<Tensor>,
    pub(super) x: Tensor,
    pub(super) hyper: Tensor,
    pub(super) hc: HcScratch,
    pub(super) branch_out: Tensor,
    #[allow(dead_code)]
    pub(super) gdn_in: Tensor,
    pub(super) attn_qkv: Tensor,
    pub(super) mlp_gu: Tensor,
    pub(super) mlp_gate: Tensor,
    pub(super) mlp_up: Tensor,
    pub(super) mlp_act: Tensor,
    pub(super) qkv: Tensor,
    pub(super) qkv_conv: Tensor,
    pub(super) z: Tensor,
    pub(super) a: Tensor,
    pub(super) b: Tensor,
    pub(super) gdn_gated: Tensor,
    pub(super) qg: Tensor,
    pub(super) q: Tensor,
    pub(super) gate: Tensor,
    pub(super) k_new: Tensor,
    pub(super) v_new: Tensor,
    pub(super) attn_o: Tensor,
    pub(super) attn_gated: Tensor,
    pub(super) idx_qk: Tensor,
    pub(super) idx_q: Tensor,
    pub(super) qsa: QsaScratch,
    pub(super) ple: Option<PleScratch>,
    pub(super) sdpa_partials: Tensor,
    pub(super) sdpa_stats: Tensor,
    pub(super) dequant: Tensor,
    pub(super) moe: MoeScratch,
    pub(super) prefill: Option<PrefillScratch>,
    #[cfg(target_os = "linux")]
    pub(super) prefill_pipe: Option<PrefillPipelineScratch>,
    pub(super) spec: Option<SpecScratch>,
    pub(super) dflash2: Option<DFlash2Scratch>,
    #[cfg(target_os = "linux")]
    pub(super) tree_draft_scratch: Option<super::tree::TreeDraftScratch>,
    #[cfg(target_os = "linux")]
    pub(super) tree_scratch: Option<Box<super::tree::TreeGpuScratch>>,
    pub(super) loop_decode: Option<LoopDecodeScratch>,
    pub(super) vision_positions: Option<Tensor>,
}

impl Qwen4ExpGraphScratch {
    pub(crate) fn new(
        ctx: &MetalContext,
        exec: &Qwen4ExpGraphExec,
        capacity: usize,
    ) -> Result<Self> {
        let cfg = &exec.cfg;
        let capacity = capacity.clamp(1, MAX_SEQ);
        let splits =
            sdpa_split64_scratch_splits(capacity.min(cfg.indexer.dense_limit()));
        let h = cfg.hidden_size;
        let wide = cfg.hc_width();
        let inter = cfg.shared_expert_intermediate_size;
        let dim_v = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let conv_c = cfg.gdn_conv_channels();
        let heads = cfg.linear_num_value_heads;
        let (nq, nkv, hd) =
            (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let nh = cfg.indexer.n_heads;
        let bf = DType::BF16;
        let gdn_in = Tensor::zeros(ctx, &[conv_c + dim_v + 2 * heads], bf)?;
        let attn_qkv = Tensor::zeros(ctx, &[(nq * 2 + 2 * nkv) * hd], bf)?;
        let mlp_gu = Tensor::zeros(ctx, &[2 * inter], bf)?;
        let ple_embed = cfg.ple.as_ref().map_or(0, |p| p.embed_dim);
        let dflash2_fc = exec.dflash2.as_ref().map_or(0, |df| {
            df.config.hidden_size
                * df.config.target_layer_ids.len()
                * df.config.hidden_size
        });
        let dequant_numel = if exec.lm_head.gguf().is_some() && use_g16_kernels(ctx) {
            1
        } else {
            [
                conv_c * h,
                dim_v * h,
                heads * h,
                h * dim_v,
                nq * 2 * hd * h,
                nkv * hd * h,
                h * nq * hd,
                cfg.num_experts * h,
                cfg.moe_intermediate_size * h,
                h * cfg.moe_intermediate_size,
                inter * h,
                h * inter,
                cfg.hc_lowrank * wide,
                cfg.hc_count * wide,
                (nh + 1) * INDEXER_D * h,
                wide * ple_embed,
                h * ple_embed,
                dflash2_fc,
            ]
            .into_iter()
            .max()
            .unwrap_or(0)
        };
        let mut scratch = Self {
            sync: StepSync::new(ctx)?,
            embed_row: exec
                .embed_paged
                .as_ref()
                .map(|_| Tensor::zeros(ctx, &[h], bf))
                .transpose()?,
            x: Tensor::zeros(ctx, &[h], bf)?,
            hyper: Tensor::zeros(ctx, &[wide], bf)?,
            hc: HcScratch::new(ctx, cfg, 1)?,
            branch_out: Tensor::zeros(ctx, &[h], bf)?,
            mlp_gate: mlp_gu.view(0, &[inter])?,
            mlp_up: mlp_gu.view(inter, &[inter])?,
            mlp_act: Tensor::zeros(ctx, &[inter], bf)?,
            qkv: gdn_in.view(0, &[conv_c])?,
            qkv_conv: Tensor::zeros(ctx, &[conv_c], bf)?,
            z: gdn_in.view(conv_c, &[dim_v])?,
            a: gdn_in.view(conv_c + dim_v, &[heads])?,
            b: gdn_in.view(conv_c + dim_v + heads, &[heads])?,
            gdn_gated: Tensor::zeros(ctx, &[dim_v], bf)?,
            qg: attn_qkv.view(0, &[nq, 2 * hd])?,
            q: Tensor::zeros(ctx, &[nq, hd], bf)?,
            gate: Tensor::zeros(ctx, &[nq, hd], bf)?,
            k_new: attn_qkv.view(nq * 2 * hd, &[nkv, hd])?,
            v_new: attn_qkv.view((nq * 2 + nkv) * hd, &[nkv, hd])?,
            attn_o: Tensor::zeros(ctx, &[nq, hd], bf)?,
            attn_gated: Tensor::zeros(ctx, &[nq * hd], bf)?,
            idx_qk: Tensor::zeros(ctx, &[(nh + 1) * INDEXER_D], bf)?,
            idx_q: Tensor::zeros(ctx, &[nh, INDEXER_D], bf)?,
            qsa: QsaScratch::new(ctx, cfg, capacity, 1)?,
            ple: exec
                .ple_table()
                .map(|t| PleScratch::new(ctx, cfg, 1, t, false))
                .transpose()?,
            gdn_in,
            attn_qkv,
            mlp_gu,
            sdpa_partials: Tensor::zeros(ctx, &[nq, splits, hd], DType::F32)?,
            sdpa_stats: Tensor::zeros(ctx, &[nq, splits, 2], DType::F32)?,
            dequant: Tensor::zeros(ctx, &[dequant_numel], bf)?,
            moe: MoeScratch::new(ctx, &moe_dims(cfg))?,
            prefill: None,
            #[cfg(target_os = "linux")]
            prefill_pipe: None,
            spec: (exec.mtp.is_some() || exec.dflash2.is_some())
                .then(|| SpecScratch::new(ctx, cfg, exec.verify_max_drafts))
                .transpose()?,
            dflash2: exec
                .dflash2
                .as_ref()
                .map(|df| {
                    let narrow = (df.config.vocab_size == QWEN38_VOCAB)
                        .then_some((DRAFT_LOW_ROWS, DRAFT_SPECIAL_FROM));
                    let rows = (exec.verify_max_drafts + 1).max(exec.max_batch_rows());
                    let tap_rows =
                        dflash2_tap_rows(df.config.sliding_window, exec.prefill_chunk);
                    DFlash2Scratch::new_with_prefill_cap(
                        ctx, &df.config, tap_rows, rows, narrow,
                    )
                })
                .transpose()?,
            #[cfg(target_os = "linux")]
            tree_draft_scratch: None,
            #[cfg(target_os = "linux")]
            tree_scratch: None,
            loop_decode: exec
                .loop_sidecar
                .as_deref()
                .filter(|sc| sc.num_passes > 1)
                .map(|sc| LoopDecodeScratch::new(ctx, cfg, sc, exec.kv_format))
                .transpose()?,
            vision_positions: None,
            layer_group: None,
        };
        if let Some(rows) = exec.layer_group_rows() {
            let aux = exec.dflash2.as_ref().map(|df| {
                let c = &df.config;
                let taps = c.target_layer_ids.len() * cfg.hidden_size;
                Tensor::zeros(ctx, &[c.sliding_window.min(rows), taps], DType::BF16)
            });
            scratch.layer_group = Some(LayerGroupScratch {
                rows,
                hyper: Tensor::zeros(ctx, &[rows, cfg.hc_width()], DType::BF16)?,
                aux: aux.transpose()?,
            });
        }
        if exec.prefill_upfront {
            scratch.ensure_prefill(ctx, exec, exec.prefill_chunk)?;
        }
        Ok(scratch)
    }

    pub(super) fn ensure_prefill(
        &mut self,
        ctx: &MetalContext,
        exec: &Qwen4ExpGraphExec,
        needed: usize,
    ) -> Result<()> {
        let needed = needed.min(exec.prefill_chunk);
        let have = self.prefill.as_ref().map_or(0, |p| p.m);
        if have < needed {
            let target = needed.next_power_of_two().min(exec.prefill_chunk);
            // Never with blocks lent today: a load that lends allocates the whole
            // chunk with its scratch.
            exec.make_room(ctx, u64::MAX)?;
            self.prefill = None;
            self.prefill = Some(PrefillScratch::new(
                ctx,
                &exec.cfg,
                target,
                MAX_SEQ,
                exec.ple_table(),
                exec.mtp.is_some(),
                exec.kv_format,
                true,
                exec.embed_paged.clone(),
                exec.loop_sidecar.as_deref(),
            )?);
            #[cfg(target_os = "linux")]
            if exec.ane_prefill.as_ref().is_some_and(|a| {
                a.pipeline_enabled
                    && a.dmabuf_sync
                    && exec.prefill_chunk >= a.pipeline_min_mb
            }) {
                self.prefill_pipe = None;
                self.prefill_pipe = Some(PrefillPipelineScratch::new(
                    ctx,
                    &exec.cfg,
                    target,
                    exec.embed_paged.is_some(),
                    exec.ple_table(),
                )?);
            }
        }
        #[cfg(target_os = "linux")]
        if exec.ane_prefill.as_ref().is_some_and(|a| {
            a.pipeline_enabled
                && a.dmabuf_sync
                && exec.prefill_chunk >= a.pipeline_min_mb
        }) {
            let cap_m = self.prefill.as_ref().map_or(0, |p| p.m);
            let have_pipe = self.prefill_pipe.as_ref().map_or(0, |p| p.m);
            if have_pipe < cap_m {
                exec.make_room(ctx, u64::MAX)?;
                self.prefill_pipe = None;
                self.prefill_pipe = Some(PrefillPipelineScratch::new(
                    ctx,
                    &exec.cfg,
                    cap_m,
                    exec.embed_paged.is_some(),
                    exec.ple_table(),
                )?);
            }
        }
        Ok(())
    }

    pub(super) fn ensure_spec_rows(
        &mut self,
        ctx: &MetalContext,
        exec: &Qwen4ExpGraphExec,
        state: &mut Qwen4ExpGraphState,
        needed: usize,
    ) -> Result<()> {
        let Some(sp) = self.spec.as_mut() else {
            return Ok(());
        };
        if needed <= sp.verify_rows {
            return Ok(());
        }
        let max_rows = exec.max_verify_drafts() + 1;
        ensure!(needed <= max_rows, "verify batch of {needed} rows exceeds {max_rows}");
        // Commit any pending deferred GDN rows from the existing `deferred_kv`
        // before reallocating it for the wider burst window.
        #[cfg(target_os = "linux")]
        if let Some(def) = state.deferred_gdn {
            state.ahead.verify.clear();
            let pass = ctx.begin()?;
            exec.encode_deferred_gdn_commit(ctx, &pass, state, sp, def.m, def.keep)?;
            pass.commit()?.wait()?;
            state.deferred_gdn = None;
        }
        // Grow straight to `max_rows` (`copy_verify_max + 1`) on the first wide
        // burst so a 64 -> 256 ladder escalation never reallocates or flushes twice.
        // The rows freed on the way are not subtracted: they pay for rounding.
        exec.make_room(ctx, max_rows as u64 * sp.row_bytes())?;
        if sp.ensure_rows(ctx, &exec.cfg, max_rows)? {
            #[cfg(target_os = "linux")]
            state.ahead.verify.clear();
        }
        Ok(())
    }

    pub(super) fn ensure_vision_positions(
        &mut self,
        ctx: &MetalContext,
        needed: usize,
        max_rows: usize,
    ) -> Result<()> {
        let have = self.vision_positions.as_ref().map_or(0, |t| t.shape()[0]);
        if have < needed {
            let target = needed.max(256).next_power_of_two().min(max_rows.max(needed));
            self.vision_positions = None;
            self.vision_positions = Some(Tensor::zeros(ctx, &[target, 3], DType::U32)?);
        }
        Ok(())
    }
}

pub(super) struct RowAttnScratch {
    pub(super) qsa: QsaScratch,
    pub(super) sdpa_partials: Tensor,
    pub(super) sdpa_stats: Tensor,
}

/// Continuous-batching scratch implementing [`rows::BatchScratch`] for
/// [`Qwen4ExpGraphExec`]. Owns the shared [`UnifiedScratch`] substrate
/// (single- and batched-decode token/logit/draw buffers, sampler state, session
/// sampler slots, and lazy multimodal encoder workspace) alongside
/// Qwen4-specific prefill and per-row attention scratch. Pre-allocates the
/// small-batch `PrefillScratch` so [`Qwen4ExpGraphExec::encode_batch_layout`]
/// never allocates. A load that cannot batch rows
/// ([`Qwen4ExpGraphExec::max_batch_rows`] is 0) holds none of the batch-only
/// buffers: its sessions run on `scratch` and the engine's own sampler.
pub(crate) struct Qwen4ExpGraphBatchScratch {
    /// Only a batched DFlash2 target owns a drafter and pending verify blocks.
    pub(super) draft: Option<Box<Qwen4BatchDraftScratch>>,
    pub(crate) core: UnifiedScratch,
    pub(crate) scratch: Qwen4ExpGraphScratch,
    pub(crate) sync: StepSync,
    prefill: Option<PrefillScratch>,
    pub(super) row_attn: Vec<RowAttnScratch>,
}

impl Qwen4ExpGraphBatchScratch {
    pub(crate) fn new(
        ctx: &MetalContext,
        exec: &Qwen4ExpGraphExec,
        capacity: usize,
    ) -> Result<Self> {
        let cfg = &exec.cfg;
        let max_batch = exec.max_batch_rows();
        let slots = max_batch.max(1);
        let vocab = cfg.vocab_size;
        let (nq, hd) = (cfg.num_attention_heads, cfg.head_dim);
        let splits = sdpa_split64_scratch_splits(cfg.indexer.dense_limit());
        // `encode_batch_runs_dflash2` attends with `prefill` and its KV staging,
        // the pass of a load without DFlash2 with `row_attn`. Neither touches
        // the other's.
        let has_dflash2 = exec.dflash2.is_some();
        let row_attn = (0..if has_dflash2 { 0 } else { max_batch })
            .map(|_| {
                Ok(RowAttnScratch {
                    qsa: QsaScratch::new(ctx, cfg, MAX_SEQ, 1)?,
                    sdpa_partials: Tensor::zeros(ctx, &[nq, splits, hd], DType::F32)?,
                    sdpa_stats: Tensor::zeros(ctx, &[nq, splits, 2], DType::F32)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut prefill = (max_batch > 0)
            .then(|| {
                PrefillScratch::new(
                    ctx,
                    cfg,
                    max_batch,
                    MAX_SEQ,
                    exec.ple_table(),
                    exec.mtp.is_some(),
                    exec.kv_format,
                    false,
                    None,
                    exec.loop_sidecar.as_deref(),
                )
            })
            .transpose()?;
        if let Some(p) = &mut prefill
            && !has_dflash2
        {
            p.kv_staging = None;
        }
        // Qwen4Exp ping-pongs between `next_token[0]` and `next_token[1]` during
        // pipelined GPU decode, so allocate two U32 slots instead of one.
        let next_token = Tensor::zeros(ctx, &[2], DType::U32)?;
        let batch_tokens = Tensor::zeros(ctx, &[slots], DType::U32)?;
        let batch_logits = Tensor::zeros(ctx, &[slots, vocab], DType::F32)?;
        let batch_draws = Tensor::zeros(ctx, &[slots], DType::U32)?;
        let logits = batch_logits.view(0, &[vocab])?;
        let sampler = SamplerScratch::new(ctx, vocab)?;
        let mut core = UnifiedScratch::from_parts(
            vocab,
            max_batch,
            next_token,
            logits,
            batch_tokens,
            batch_logits,
            batch_draws,
            sampler,
        );
        core.resize_session_slots(ctx, max_batch)?;
        Ok(Self {
            core,
            scratch: exec.new_scratch(ctx, capacity)?,
            sync: StepSync::new(ctx)?,
            prefill,
            row_attn,
            draft: exec.new_batch_draft_scratch(ctx)?,
        })
    }

    /// The scratch of a batched decode step.
    pub(super) fn batch_prefill(&self) -> Result<&PrefillScratch> {
        self.prefill.as_ref().context("this Qwen4Exp load cannot batch decode rows")
    }

    pub(crate) fn buffers(&self) -> rows::Buffers<'_> {
        rows::BatchScratch::buffers(&self.core)
    }

    pub(crate) fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        rows::BatchScratch::sampler_at(&self.core, slot)
    }
}

impl rows::BatchScratch for Qwen4ExpGraphBatchScratch {
    fn buffers(&self) -> rows::Buffers<'_> {
        rows::BatchScratch::buffers(&self.core)
    }

    fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        rows::BatchScratch::sampler_at(&self.core, slot)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/graph_ir/qwen4exp_disk.rs"]
mod disk_tests;

#[cfg(test)]
#[path = "../../../tests/unit/graph_ir/qwen4exp_state.rs"]
mod tests;
