//! Session state, snapshots, KV/recurrent layout helpers, and capacity sizing
//! for [`Qwen4ExpModel`]. Extracted from `model.rs`.

use super::*;

/// Cache rows a session needs past its request's tokens: a verify pass of
/// `MAX_DRAFTS + 1` rows and the `MAX_DRAFTS` the speculative step reserves
/// beyond them (`spec.rs`).
pub const LOOKAHEAD: usize = 2 * MAX_DRAFTS + 2;

pub(in crate::qwen4exp) enum LayerState {
    Gdn {
        /// Recurrent state, fp32 `[H, 128, 128]`.
        state: Tensor,
        /// Double-buffered conv window, bf16 `[C, KD-1]` each (see the
        /// Qwen3.5 graph for the buffering contract).
        conv_windows: [Tensor; 2],
    },
    Attn {
        /// `[KVH, max_seq, D]`, bf16 or q8 (`--kv-cache`).
        k_cache: KvCache,
        v_cache: KvCache,
        /// Raw indexer keys, bf16 `[max_seq, INDEXER_D]`.
        idx_keys: Tensor,
        /// Normed, roped block keys, bf16 `[max_seq / ratio, INDEXER_D]`.
        blk_keys: Tensor,
    },
}

/// Per-Layer Embedding recurrent state: the two-token hash history (host
/// side, since the host hashes) and the dilated conv window, double-buffered
/// like the GDN conv windows.
pub(in crate::qwen4exp) struct PleState {
    pub(in crate::qwen4exp) hist: [u32; 2],
    pub(in crate::qwen4exp) conv_windows: [Tensor; 2],
    pub(in crate::qwen4exp) eos: u32,
}

/// The draft head's per-session state: its attention caches (positions
/// aligned with the trunk's) and the trunk's wide residual for the last fed
/// token, which pairs with the next token to form the head's next input.
pub(in crate::qwen4exp) struct MtpState {
    pub(in crate::qwen4exp) layer: LayerState,
    /// bf16 `[hc_count * h]`.
    pub(in crate::qwen4exp) hidden: Tensor,
}

/// A verify pass whose acceptance is still pending: enough to roll the state
/// back to any accepted prefix of the verified tokens.
pub(in crate::qwen4exp) struct SpecPending {
    pub(in crate::qwen4exp) pos_before: usize,
    pub(in crate::qwen4exp) hist_before: Option<[u32; 2]>,
    /// The verified tokens (pending token first, then the drafts).
    pub(in crate::qwen4exp) tokens: Vec<u32>,
    /// The trunk's draw per row.
    pub(in crate::qwen4exp) sampled: Vec<u32>,
    pub(in crate::qwen4exp) uses_penalties: bool,
    /// Proposals the draft pass behind the verify pass chains.
    pub(in crate::qwen4exp) chain: usize,
    /// Whether the proposals verified by this pass came from DFlash2 (as
    /// opposed to `blk.40` MTP).
    pub(in crate::qwen4exp) verified_dflash2: bool,
    /// Whether the follow-up draft pass queued behind this verify pass ran
    /// DFlash2 (as opposed to `blk.40` MTP).
    pub(in crate::qwen4exp) drafted_dflash2: bool,
    /// GPU end time of the verify pass (`LILY_PROFILE` only), for the gap to
    /// the draft pass.
    pub(in crate::qwen4exp) verify_gpu_end: Option<f64>,
}

impl PleState {
    pub(in crate::qwen4exp) fn reset(&mut self) {
        self.hist = [self.eos, self.eos];
        for w in &self.conv_windows {
            w.zero_fill();
        }
    }
}

pub struct DecodeState {
    /// Unique monotonic allocation id for this `DecodeState` (never reused
    /// across freed GPU buffers, preventing ABA aliasing in batched rollback
    /// pointer caches).
    pub(in crate::qwen4exp) id: u64,
    pub pos: usize,
    /// What every token fed from now on adds to its sequence index to get
    /// its rotary position on all three axes (VISION.md `rope_deltas`): 0
    /// for a text prompt, negative after an image. Set from the prompt's
    /// [`crate::qwen4exp::positions::Positions`] by [`Qwen4ExpModel::prefill_with_vision`] (the engine
    /// sets it when it acquires a session); a pure function of the prompt,
    /// so it is not part of a snapshot or the disk tier and a restore leaves
    /// it alone.
    pub rope_delta: i64,
    /// Tokens the per-token caches hold; grows in `CAPACITY_STEP`s.
    pub(in crate::qwen4exp) capacity: usize,
    pub(in crate::qwen4exp) layers: Vec<LayerState>,
    /// Which double-buffered window slot is current (all recurrent layers
    /// advance in lockstep): prefill chunks read it, write the other, then
    /// flip; decode steps update it in place.
    pub(in crate::qwen4exp) conv_slot: usize,
    pub(in crate::qwen4exp) ple: Option<PleState>,
    pub(in crate::qwen4exp) mtp: Option<MtpState>,
    pub(in crate::qwen4exp) dflash2: Option<crate::qwen4exp::dflash2::DFlash2State>,
    /// Reactive drafter selector when both DFlash2 and full-context MTP
    /// (`blk.40`) are loaded in the same session.
    pub(in crate::qwen4exp) hybrid: Option<crate::qwen4exp::dflash2::HybridDrafter>,
    /// Which drafter produced the currently pending proposals (`true` = DFlash2).
    pub(in crate::qwen4exp) last_draft_dflash2: bool,
    /// Which drafter produced the proposals verified by the last completed step.
    pub(in crate::qwen4exp) last_verified_dflash2: bool,
    pub(in crate::qwen4exp) spec: Option<SpecPending>,
    /// The next verify pass encoded ahead and what it needs (`spec.rs`).
    #[cfg(target_os = "linux")]
    pub(in crate::qwen4exp) ahead: crate::qwen4exp::spec::SpecAhead,
    /// Where the last token outside the draft head's narrow LM head was fed
    /// (`spec.rs`, [`crate::qwen4exp::spec::DraftVocab`]).
    pub(in crate::qwen4exp) draft_vocab: crate::qwen4exp::spec::DraftVocab,
    pub(in crate::qwen4exp) kv_format: KvFormat,
    pub(in crate::qwen4exp) cached_states: CachedStates,
    pub(in crate::qwen4exp) kv_heads: usize,
    pub(in crate::qwen4exp) head_dim: usize,
    pub(in crate::qwen4exp) ratio: usize,
}

/// Cached GDN recurrent states inside a [`Snapshot`].
pub(in crate::qwen4exp) enum CachedGdnStates {
    /// Uncompressed FP32 tensors, one per GDN layer.
    Exact(Vec<Tensor>),
    /// Packed INT8 block-32 codes + BF16 scales across all GDN layers.
    Int8 { codes: Tensor, layers: usize, rows: usize, cols: usize },
}

impl CachedGdnStates {
    pub(in crate::qwen4exp) fn byte_len(&self) -> usize {
        match self {
            Self::Exact(ts) => ts.iter().map(Tensor::byte_len).sum(),
            Self::Int8 { codes, .. } => codes.byte_len(),
        }
    }
}

/// The recurrent part of a [`DecodeState`] at one position: GDN states and
/// conv windows, the PLE conv window and hash history, the draft head's
/// last hidden.
pub struct Snapshot {
    pub(in crate::qwen4exp) pos: usize,
    pub(in crate::qwen4exp) gdn_states: CachedGdnStates,
    /// Per GDN layer, in layer order: conv window BF16 `[C, KD-1]`.
    pub(in crate::qwen4exp) gdn_windows: Vec<Tensor>,
    pub(in crate::qwen4exp) ple: Option<([u32; 2], Tensor)>,
    pub(in crate::qwen4exp) mtp_hidden: Option<Tensor>,
    pub(in crate::qwen4exp) dflash2: Option<crate::qwen4exp::dflash2::DFlash2Snapshot>,
    /// Whether `blk.40` MTP caches were kept valid up to `pos` (false if a
    /// hybrid session ran plain decode `drafts = 0` before snapshotting).
    pub(in crate::qwen4exp) hybrid_mtp_valid: bool,
    /// Which LM head the draft head takes from here (not in the persisted
    /// layout: a disk read takes [`crate::qwen4exp::spec::DraftVocab::after_disk_restore`]).
    pub(in crate::qwen4exp) draft_vocab: crate::qwen4exp::spec::DraftVocab,
}

impl SnapshotApi for Snapshot {
    fn pos(&self) -> usize {
        self.pos
    }

    fn bytes(&self) -> usize {
        self.gdn_states.byte_len()
            + self.gdn_windows.iter().map(Tensor::byte_len).sum::<usize>()
            + self.ple.as_ref().map_or(0, |(_, w)| w.byte_len())
            + self.mtp_hidden.as_ref().map_or(0, Tensor::byte_len)
            + self.dflash2.as_ref().map_or(0, |d| d.bytes())
    }

    fn layout(&self) -> Result<Vec<Segment>> {
        ensure!(
            self.dflash2.is_none(),
            "sessions with DFlash2 do not persist to the disk tier"
        );
        match &self.gdn_states {
            CachedGdnStates::Exact(states) => Ok(recurrent_layout(
                self.pos,
                states.iter().zip(&self.gdn_windows),
                self.ple.as_ref().map(|(hist, window)| (*hist, window)),
                self.mtp_hidden.as_ref(),
            )),
            CachedGdnStates::Int8 { codes, .. } => Ok(recurrent_layout_int8(
                self.pos,
                Segment::tensor(codes),
                self.gdn_windows.iter(),
                self.ple.as_ref().map(|(hist, window)| (*hist, window)),
                self.mtp_hidden.as_ref(),
            )),
        }
    }
}

/// Persisted recurrent state for `CachedStates::Int8`: position (u64 LE);
/// one contiguous block of encoded GDN states; per GDN layer the conv window;
/// PLE hash history and window; draft head's hidden.
pub(in crate::qwen4exp) fn recurrent_layout_int8<'t>(
    pos: usize,
    codes: Segment,
    windows: impl Iterator<Item = &'t Tensor>,
    ple: Option<([u32; 2], &'t Tensor)>,
    mtp_hidden: Option<&'t Tensor>,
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
    out
}

/// The persisted recurrent state: position (u64 LE); per GDN layer the state
/// then the conv window; the PLE hash history (2 x u32 LE) and window; the
/// draft head's hidden. Shapes come from the model, so nothing else is
/// written. A [`Snapshot`] and a live [`DecodeState`] (its current conv
/// slot) lay out the same way, which is what lets a state at rest be written
/// without taking a snapshot first.
pub(in crate::qwen4exp) fn recurrent_layout<'t>(
    pos: usize,
    gdn: impl Iterator<Item = (&'t Tensor, &'t Tensor)>,
    ple: Option<([u32; 2], &'t Tensor)>,
    mtp_hidden: Option<&'t Tensor>,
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
    out
}

/// Rows of an attention layer's block-key store for `capacity` tokens: one
/// per complete indexer block, at least one. Capacities are multiples of the
/// ratio (the config admits only 4), so this also covers the partial block a
/// prefix of up to `capacity` tokens starts ([`attn_prefix_plan`] checks).
pub(in crate::qwen4exp) fn block_key_rows(capacity: usize, ratio: usize) -> usize {
    (capacity / ratio).max(1)
}

/// Which of an attention layer's caches a [`PrefixRegion`] lies in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::qwen4exp) enum AttnStore {
    K,
    V,
    /// A q8 cache's group scales, `[heads, capacity, D / 32]`.
    KScales,
    VScales,
    IdxKeys,
    BlkKeys,
}

/// One region of an attention layer's persisted cache prefix: `rows` rows
/// of `store` from row `first` (K and V are `[heads, capacity, d]`, so head
/// `h` starts at row `h * capacity`), followed in the layout by `skip` rows
/// of the same width that a reader of a shorter prefix passes over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::qwen4exp) struct PrefixRegion {
    pub(in crate::qwen4exp) store: AttnStore,
    pub(in crate::qwen4exp) first: usize,
    pub(in crate::qwen4exp) rows: usize,
    pub(in crate::qwen4exp) skip: usize,
}

/// The regions of a `tokens`-token prefix of one attention layer, in the
/// fixed persistence order: K per head, V per head, (a q8 cache's K scales
/// per head, V scales per head,) indexer keys, block keys of the blocks
/// those tokens start. `written` is how many tokens the
/// persisted layout was produced for (`>= tokens`; writers pass `tokens` and
/// skip nothing); `heads`, `capacity` and `block_rows` describe the state on
/// this side of the layout.
///
/// Every length that describes the layout (rows and skips) depends on
/// `tokens`, `written` and `ratio` alone; the state's geometry only places
/// the rows within its own buffers, and a prefix it cannot hold is an error
/// rather than a shorter read. A restore builds its state for the prompt,
/// not for the disk entry, so it can hold far fewer block-key rows than the
/// writer did: sizing the skip by them once read a checkpoint inside a
/// 32K-token entry into an 8K state with every later region at the wrong
/// offset, silently.
pub(in crate::qwen4exp) fn attn_prefix_plan(
    heads: usize,
    capacity: usize,
    q8: bool,
    block_rows: usize,
    ratio: usize,
    tokens: usize,
    written: usize,
) -> Result<Vec<PrefixRegion>> {
    ensure!(tokens <= written, "prefix of {tokens} tokens from a layout of {written}");
    ensure!(tokens <= capacity, "prefix of {tokens} exceeds capacity {capacity}");
    let (blocks, written_blocks) = (tokens.div_ceil(ratio), written.div_ceil(ratio));
    ensure!(
        blocks <= block_rows,
        "prefix of {tokens} tokens needs {blocks} block keys, the state holds {block_rows}"
    );
    let per_token = |store, first| PrefixRegion {
        store,
        first,
        rows: tokens,
        skip: written - tokens,
    };
    let mut out = Vec::with_capacity(4 * heads + 2);
    let per_head: &[AttnStore] = if q8 {
        &[AttnStore::K, AttnStore::V, AttnStore::KScales, AttnStore::VScales]
    } else {
        &[AttnStore::K, AttnStore::V]
    };
    for &store in per_head {
        out.extend((0..heads).map(|h| per_token(store, h * capacity)));
    }
    out.push(per_token(AttnStore::IdxKeys, 0));
    out.push(PrefixRegion {
        store: AttnStore::BlkKeys,
        first: 0,
        rows: blocks,
        skip: written_blocks - blocks,
    });
    Ok(out)
}

/// The plan fixes the file order and the indexer's block rounding. The
/// visitor handles byte lengths and the tails of partially restored regions.
pub(in crate::qwen4exp) fn attn_prefix_regions(
    lstate: &LayerState,
    tokens: usize,
    written: usize,
    ratio: usize,
    visitor: &mut PrefixVisitor<'_>,
) -> Result<()> {
    let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } = lstate else {
        return Ok(());
    };
    let format = Kv::pair_format(&k_cache.kv(), &v_cache.kv())?;
    let (heads, capacity, _) = k_cache.kv().shape();
    ensure!(idx_keys.shape()[0] == capacity, "attention caches of mismatched capacity");
    let plan = attn_prefix_plan(
        heads,
        capacity,
        format != KvFormat::Bf16,
        blk_keys.shape()[0],
        ratio,
        tokens,
        written,
    )?;
    let scales = |c: &'_ KvCache| -> Result<Tensor> {
        c.scales.clone().ok_or_else(|| anyhow::anyhow!("q8 region of a bf16 cache"))
    };
    for region in plan {
        let owned;
        let store = match region.store {
            AttnStore::K => &k_cache.values,
            AttnStore::V => &v_cache.values,
            AttnStore::KScales => {
                owned = scales(k_cache)?;
                &owned
            }
            AttnStore::VScales => {
                owned = scales(v_cache)?;
                &owned
            }
            AttnStore::IdxKeys => idx_keys,
            AttnStore::BlkKeys => blk_keys,
        };
        let width = store.shape()[store.shape().len() - 1];
        visitor.rows(store, region.first, region.rows, region.skip, width)?;
    }
    Ok(())
}

/// Copies of `sources`, in order, made in one GPU pass and one wait. A
/// recurrent snapshot copies 74 tensors with the full model: a pass and a
/// wait per tensor took 17 ms in all, one pass for all of them takes 7.3 ms,
/// most of which is `Tensor::zeros`' allocation and first touch (about
/// 5 ms).
pub(in crate::qwen4exp) fn clone_tensors(
    ctx: &MetalContext,
    sources: &[&Tensor],
) -> Result<Vec<Tensor>> {
    let copies = sources
        .iter()
        .map(|t| Tensor::zeros(ctx, t.shape(), t.dtype()))
        .collect::<Result<Vec<_>>>()?;
    crate::engine::cache::blit_tensors(ctx, sources.iter().copied().zip(&copies))?;
    Ok(copies)
}

/// Copies the first `rows` rows of every `[heads, cap, d]` head block from
/// `src` to `dst` (one dtype, possibly different capacities).
pub(in crate::qwen4exp) fn head_block_copies<'t>(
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

/// [`head_block_copies`] of a K or V cache's values and, when q8, scales.
pub(in crate::qwen4exp) fn kv_copies<'t>(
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
    Ok(())
}

/// Copies the first `rows` rows of a `[cap, d]` store (both bf16, possibly
/// different capacities). Rows either side lacks are an error, as in
/// [`head_block_copies`], not a shorter copy: a prefix cut short here would
/// leave the destination's tail rows stale without a word.
pub(in crate::qwen4exp) fn row_copy<'t>(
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

impl DecodeState {
    /// Returns the state to position zero. KV and indexer caches need no
    /// clearing: rows past `pos` are never read and get overwritten. The GPU
    /// must be idle on this state's buffers.
    /// Whether the active speculative drafter for this session is DFlash2
    /// (`false` when only `blk.40` MTP is loaded or when a hybrid session has
    /// switched to `blk.40` MTP).
    pub(in crate::qwen4exp) fn use_dflash2(&self) -> bool {
        if self.dflash2.is_none() {
            return false;
        }
        self.hybrid.as_ref().is_none_or(|h| {
            h.active() == crate::qwen4exp::dflash2::DrafterKind::DFlash2
        })
    }

    pub fn reset(&mut self) -> Result<()> {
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
        self.draft_vocab = Default::default();
        self.pos = 0;
        self.rope_delta = 0;
        self.conv_slot = 0;
        Ok(())
    }

    pub(in crate::qwen4exp) fn attn_caches(
        ctx: &MetalContext,
        kv_format: KvFormat,
        kv_heads: usize,
        head_dim: usize,
        ratio: usize,
        capacity: usize,
    ) -> Result<LayerState> {
        Ok(LayerState::Attn {
            k_cache: KvCache::zeros(ctx, kv_format, kv_heads, capacity, head_dim)?,
            v_cache: KvCache::zeros(ctx, kv_format, kv_heads, capacity, head_dim)?,
            idx_keys: Tensor::zeros(ctx, &[capacity, INDEXER_D], DType::BF16)?,
            blk_keys: Tensor::zeros(
                ctx,
                &[block_key_rows(capacity, ratio), INDEXER_D],
                DType::BF16,
            )?,
        })
    }

    /// Per-token cache bytes for `capacity` tokens across all attention
    /// layers, the draft head's included.
    pub(in crate::qwen4exp) fn cache_bytes(&self, capacity: usize) -> usize {
        let attn_layers =
            self.layers.iter().filter(|l| matches!(l, LayerState::Attn { .. })).count()
                + usize::from(self.mtp.is_some());
        let per_token =
            2 * self.kv_heads * self.kv_format.row_bytes(self.head_dim) + INDEXER_D * 2;
        let blocks = block_key_rows(capacity, self.ratio) * INDEXER_D * 2;
        attn_layers * (capacity * per_token + blocks)
    }

    /// Replaces an attention layer's caches with ones of `capacity` tokens,
    /// copying the first `pos` entries. GPU idle.
    pub(in crate::qwen4exp) fn grow_attn(
        &self,
        ctx: &MetalContext,
        lstate: &mut LayerState,
        capacity: usize,
    ) -> Result<()> {
        let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } = lstate else {
            return Ok(());
        };
        let LayerState::Attn { k_cache: k2, v_cache: v2, idx_keys: i2, blk_keys: b2 } =
            DecodeState::attn_caches(
                ctx,
                self.kv_format,
                self.kv_heads,
                self.head_dim,
                self.ratio,
                capacity,
            )?
        else {
            unreachable!()
        };
        let mut copies = Vec::new();
        kv_copies(k_cache, &k2, self.pos, &mut copies)?;
        kv_copies(v_cache, &v2, self.pos, &mut copies)?;
        row_copy(idx_keys, &i2, self.pos, &mut copies)?;
        row_copy(blk_keys, &b2, self.pos.div_ceil(self.ratio), &mut copies)?;
        ctx.blit_copy(&copies)?;
        drop(copies);
        *k_cache = k2;
        *v_cache = v2;
        *idx_keys = i2;
        *blk_keys = b2;
        Ok(())
    }
}

/// Copies the first `tokens` entries of one attention layer's caches.
pub(in crate::qwen4exp) fn attn_prefix_copies<'t>(
    dst: &'t LayerState,
    src: &'t LayerState,
    tokens: usize,
    ratio: usize,
    out: &mut Vec<BlitCopy<'t>>,
) -> Result<()> {
    if let (
        LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
        LayerState::Attn { k_cache: k0, v_cache: v0, idx_keys: i0, blk_keys: b0 },
    ) = (dst, src)
    {
        kv_copies(k0, k_cache, tokens, out)?;
        kv_copies(v0, v_cache, tokens, out)?;
        row_copy(i0, idx_keys, tokens, out)?;
        row_copy(b0, blk_keys, tokens.div_ceil(ratio), out)?;
    }
    Ok(())
}

impl Qwen4ExpModel {
    pub fn new_state(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<DecodeState> {
        let capacity = round_capacity(capacity)?;
        let cfg = &self.config;
        let c = cfg.gdn_conv_channels();
        let kd = cfg.linear_conv_kernel_dim;
        let heads = cfg.linear_num_value_heads;
        let ratio = cfg.indexer.compress_ratio;
        let layers = self
            .weights
            .layers
            .iter()
            .map(|layer| match &layer.mixer {
                Mixer::Gdn(_) => Ok(LayerState::Gdn {
                    state: Tensor::zeros(
                        ctx,
                        &[heads, GDN_HEAD_DIM, GDN_HEAD_DIM],
                        GDN_STATE_DTYPE,
                    )?,
                    conv_windows: [
                        Tensor::zeros(ctx, &[c, kd - 1], DType::BF16)?,
                        Tensor::zeros(ctx, &[c, kd - 1], DType::BF16)?,
                    ],
                }),
                Mixer::Attn(_) => DecodeState::attn_caches(
                    ctx,
                    self.kv_format,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    ratio,
                    capacity,
                ),
            })
            .collect::<Result<Vec<_>>>()?;
        let ple = cfg
            .ple
            .as_ref()
            .map(|p| {
                let s = p.conv_state_len();
                Ok::<_, anyhow::Error>(PleState {
                    hist: [p.eos_token_id, p.eos_token_id],
                    conv_windows: [
                        Tensor::zeros(ctx, &[cfg.hc_width(), s], DType::BF16)?,
                        Tensor::zeros(ctx, &[cfg.hc_width(), s], DType::BF16)?,
                    ],
                    eos: p.eos_token_id,
                })
            })
            .transpose()?;
        let mtp = match &self.weights.mtp {
            Some(_) => Some(MtpState {
                layer: DecodeState::attn_caches(
                    ctx,
                    self.kv_format,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    ratio,
                    capacity,
                )?,
                hidden: Tensor::zeros(ctx, &[cfg.hc_width()], DType::BF16)?,
            }),
            None => None,
        };
        let dflash2 = self
            .weights
            .dflash2
            .as_ref()
            .map(|df| crate::qwen4exp::dflash2::DFlash2State::new(ctx, &df.config))
            .transpose()?;
        let hybrid = match (&self.weights.dflash2, &self.weights.mtp) {
            (Some(df), Some(_)) => Some(crate::qwen4exp::dflash2::HybridDrafter::new(
                df.config.sliding_window,
            )),
            _ => None,
        };
        let starts_dflash2 = dflash2.is_some();
        static NEXT_STATE_ID: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(1);
        let id = NEXT_STATE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(DecodeState {
            id,
            pos: 0,
            rope_delta: 0,
            capacity,
            layers,
            conv_slot: 0,
            ple,
            mtp,
            dflash2,
            hybrid,
            last_draft_dflash2: starts_dflash2,
            last_verified_dflash2: starts_dflash2,
            spec: None,
            #[cfg(target_os = "linux")]
            ahead: Default::default(),
            draft_vocab: Default::default(),
            kv_format: self.kv_format,
            cached_states: self.cached_states,
            kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            ratio,
        })
    }
}

/// GPU bytes one session holds with caches for `capacity` tokens and
/// `checkpoints` recurrent snapshots, the draft head's cache and hidden
/// included when `mtp`: what `DecodeState::bytes` and `Snapshot::bytes` add
/// up to, from the config alone, so that the expert cache's plan can reserve
/// a session before any state exists. `warm_up` in the server compares it
/// with a real state and snapshot of the loaded model.
pub(crate) fn session_bytes(
    cfg: &Qwen4ExpConfig,
    mtp: bool,
    kv_format: KvFormat,
    capacity: usize,
    checkpoints: usize,
) -> Result<u64> {
    session_bytes_for(cfg, mtp, kv_format, CachedStates::Exact, capacity, checkpoints)
}

pub(crate) fn session_bytes_for(
    cfg: &Qwen4ExpConfig,
    mtp: bool,
    kv_format: KvFormat,
    cached_states: CachedStates,
    capacity: usize,
    checkpoints: usize,
) -> Result<u64> {
    use crate::qwen4exp::config::LayerType;
    let capacity = round_capacity(capacity)?;
    let count =
        |kind: LayerType| cfg.layer_types.iter().filter(|t| **t == kind).count();
    // `DecodeState::cache_bytes`: every attention layer, the draft head's too.
    let attn_layers = count(LayerType::FullAttention) + usize::from(mtp);
    let caches = attn_layers * attn_layer_bytes(cfg, kv_format, capacity);
    // `Qwen4ExpModel::new_state`: per GDN layer the state and two conv
    // windows (a snapshot keeps one), the PLE's two windows (one), the draft
    // head's hidden.
    let state = cfg.linear_num_value_heads
        * GDN_HEAD_DIM
        * GDN_HEAD_DIM
        * GDN_STATE_DTYPE.size();
    let state_snap = match cached_states {
        CachedStates::Exact => state,
        CachedStates::Int8 => state_codec_layer_bytes(
            cfg.linear_num_value_heads * GDN_HEAD_DIM,
            GDN_HEAD_DIM,
        ),
    };
    let conv =
        cfg.gdn_conv_channels() * (cfg.linear_conv_kernel_dim - 1) * DType::BF16.size();
    let ple = cfg
        .ple
        .as_ref()
        .map_or(0, |p| cfg.hc_width() * p.conv_state_len() * DType::BF16.size());
    let hidden = if mtp { cfg.hc_width() * DType::BF16.size() } else { 0 };
    let gdn_layers = count(LayerType::LinearAttention);
    let live = caches + gdn_layers * (state + 2 * conv) + 2 * ple + hidden;
    let snapshot = gdn_layers * (state_snap + conv) + ple + hidden;
    Ok((live + checkpoints * snapshot) as u64)
}

/// The most GPU memory one session holds on its way to `capacity` tokens
/// with `checkpoints` snapshots: [`session_bytes`] at that capacity plus the
/// one attention layer's caches that `ensure_capacity` holds twice while it
/// replaces them (the old ones are freed layer by layer, after the copy).
pub(crate) fn session_peak(
    cfg: &Qwen4ExpConfig,
    mtp: bool,
    kv_format: KvFormat,
    capacity: usize,
    checkpoints: usize,
) -> Result<u64> {
    Ok(session_bytes(cfg, mtp, kv_format, capacity, checkpoints)?
        + attn_layer_bytes(cfg, kv_format, round_capacity(capacity)?) as u64)
}

/// The longest context, from `cap` down by capacity steps to 4096, whose
/// [`session_peak`] (growth to the context and the speculative lookahead,
/// `checkpoints` snapshots) fits `room` bytes; 4096 when none longer does
/// (the caller refuses that unless it fits).
pub(crate) fn longest_context(
    cfg: &Qwen4ExpConfig,
    mtp: bool,
    kv_format: KvFormat,
    cap: usize,
    room: u64,
    checkpoints: usize,
) -> Result<usize> {
    let peak = |context: usize| {
        session_peak(
            cfg,
            mtp,
            kv_format,
            (context + LOOKAHEAD).min(MAX_SEQ),
            checkpoints,
        )
    };
    let mut context = cap;
    while context > 4096 && peak(context)? > room {
        // The next smaller capacity step, less the lookahead.
        let capacity = round_capacity(context + LOOKAHEAD)?;
        context = capacity.saturating_sub(CAPACITY_STEP + LOOKAHEAD).max(4096);
    }
    Ok(context)
}

/// One attention layer's per-token caches for `capacity` tokens
/// (`DecodeState::cache_bytes` per layer).
pub(crate) fn attn_layer_bytes(
    cfg: &Qwen4ExpConfig,
    kv_format: KvFormat,
    capacity: usize,
) -> usize {
    let per_token =
        2 * cfg.num_key_value_heads * kv_format.row_bytes(cfg.head_dim) + INDEXER_D * 2;
    capacity * per_token
        + block_key_rows(capacity, cfg.indexer.compress_ratio) * INDEXER_D * 2
}

/// `LILY_KV_CACHE` (`bf16` or `q8`), which overrides the K/V format of
/// every load (`--kv-cache`, `LoadOptions::kv_format`, the inherent
/// loaders' default): measurement and tests run either format through the
/// same binaries.
pub(in crate::qwen4exp) fn kv_format_from_env() -> Result<Option<KvFormat>> {
    std::env::var("LILY_KV_CACHE").ok().map(|v| v.parse()).transpose()
}

/// Rounds a requested capacity up to the growth step, within the kernel limit.
pub(in crate::qwen4exp) fn round_capacity(tokens: usize) -> Result<usize> {
    ensure!(tokens <= MAX_SEQ, "capacity {tokens} exceeds kernel limit {MAX_SEQ}");
    Ok(tokens.max(1).div_ceil(CAPACITY_STEP).saturating_mul(CAPACITY_STEP).min(MAX_SEQ))
}

impl DecodeStateApi for DecodeState {
    fn set_rope_delta(&mut self, delta: i64) -> Result<()> {
        self.rope_delta = delta;
        Ok(())
    }

    type Snapshot = Snapshot;

    fn pos(&self) -> usize {
        self.pos
    }

    fn advance(&mut self, n: usize) {
        self.pos += n;
    }

    fn reset(&mut self) -> Result<()> {
        DecodeState::reset(self)
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn ensure_capacity(&mut self, ctx: &MetalContext, tokens: usize) -> Result<()> {
        if tokens <= self.capacity {
            return Ok(());
        }
        let capacity = round_capacity(tokens)?;
        let mut layers = std::mem::take(&mut self.layers);
        for lstate in &mut layers {
            self.grow_attn(ctx, lstate, capacity)?;
        }
        self.layers = layers;
        if let Some(mut mtp) = self.mtp.take() {
            self.grow_attn(ctx, &mut mtp.layer, capacity)?;
            self.mtp = Some(mtp);
        }
        self.capacity = capacity;
        Ok(())
    }

    fn bytes(&self) -> usize {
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
        let dflash2 = self.dflash2.as_ref().map_or(0, |d| d.bytes());
        recurrent + ple + mtp + dflash2 + self.cache_bytes(self.capacity)
    }

    fn snapshot(&self, ctx: &MetalContext) -> Result<Snapshot> {
        // Mid-step the recurrent state holds rows the draft pass may still
        // roll back, and the position counts them.
        ensure!(self.spec.is_none(), "snapshot while a speculative step is pending");
        let slot = self.conv_slot;
        let gdn_state_refs: Vec<&Tensor> = self
            .layers
            .iter()
            .filter_map(|lstate| match lstate {
                LayerState::Gdn { state, .. } => Some(state),
                LayerState::Attn { .. } => None,
            })
            .collect();
        let mut aux_sources = Vec::new();
        for lstate in &self.layers {
            if let LayerState::Gdn { conv_windows, .. } = lstate {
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

        let mut copies = clone_tensors(ctx, &aux_sources)?.into_iter();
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
        Ok(Snapshot {
            pos: self.pos,
            gdn_states,
            gdn_windows,
            ple,
            mtp_hidden,
            dflash2,
            hybrid_mtp_valid,
            draft_vocab: self.draft_vocab.at(self.pos),
        })
    }

    fn restore(&mut self, ctx: &MetalContext, snapshot: &Snapshot) -> Result<()> {
        ensure!(
            snapshot.pos <= self.capacity,
            "snapshot position {} exceeds capacity {}",
            snapshot.pos,
            self.capacity
        );
        let live_gdn: Vec<(&Tensor, &Tensor)> = self
            .layers
            .iter()
            .filter_map(|lstate| match lstate {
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
            _ => anyhow::bail!("snapshot PLE state mismatch"),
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
            _ => anyhow::bail!("snapshot draft-head state mismatch"),
        }
        ctx.blit_copy(&copies)?;
        match (&mut self.dflash2, &snapshot.dflash2) {
            (Some(dst), Some(snap)) => dst.restore(ctx, snap)?,
            (None, None) => {}
            _ => anyhow::bail!("snapshot DFlash2 state mismatch"),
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
        self.draft_vocab = snapshot.draft_vocab;
        Ok(())
    }

    fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        ensure!(
            tokens <= from.pos,
            "source state has fed {} tokens, {tokens} requested",
            from.pos
        );
        self.ensure_capacity(ctx, tokens)?;
        let mut copies = Vec::new();
        for (dst, src) in self.layers.iter().zip(&from.layers) {
            attn_prefix_copies(dst, src, tokens, self.ratio, &mut copies)?;
        }
        match (&self.mtp, &from.mtp) {
            (Some(dst), Some(src)) => attn_prefix_copies(
                &dst.layer,
                &src.layer,
                tokens,
                self.ratio,
                &mut copies,
            )?,
            (None, None) => {}
            _ => anyhow::bail!("draft-head state mismatch between sessions"),
        }
        // The fork restores the checkpoint's DFlash2 rings and hybrid
        // validity immediately afterwards. The source's live rings can
        // already be many tokens past that checkpoint.
        ensure!(
            self.dflash2.is_some() == from.dflash2.is_some(),
            "DFlash2 state mismatch between sessions"
        );
        ctx.blit_copy(&copies)
    }

    fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        ensure!(written <= MAX_SEQ, "invalid Qwen4 prefix length");
        for lstate in self.layers.iter().chain(self.mtp.as_ref().map(|m| &m.layer)) {
            attn_prefix_regions(lstate, tokens, written, self.ratio, visitor)?;
        }
        Ok(())
    }

    fn live_layout(&self) -> Result<Vec<Segment>> {
        ensure!(self.spec.is_none(), "a speculative step is still pending");
        ensure!(
            self.dflash2.is_none(),
            "sessions with DFlash2 do not persist to the disk tier"
        );
        let slot = self.conv_slot;
        match self.cached_states {
            CachedStates::Exact => Ok(recurrent_layout(
                self.pos,
                self.layers.iter().filter_map(|l| match l {
                    LayerState::Gdn { state, conv_windows } => {
                        Some((state, &conv_windows[slot]))
                    }
                    LayerState::Attn { .. } => None,
                }),
                self.ple.as_ref().map(|p| (p.hist, &p.conv_windows[slot])),
                self.mtp.as_ref().map(|m| &m.hidden),
            )),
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
                Ok(recurrent_layout_int8(
                    self.pos,
                    Segment::Bytes(codes),
                    windows.into_iter(),
                    self.ple.as_ref().map(|p| (p.hist, &p.conv_windows[slot])),
                    self.mtp.as_ref().map(|m| &m.hidden),
                ))
            }
        }
    }
}
