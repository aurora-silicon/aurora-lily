//! Qwen3.6 behind the engine's [`LanguageModel`] interface: what the server
//! and the bench drive. Resident loads share GPU passes across sessions.
//! Drafting models can also rotate at complete verifier boundaries.

use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, ensure};

use super::model::{
    LayerState, Logits, PREFILL_ROWS_LIMITED, Qwen36Model, Qwen36State, Scratch,
};
use crate::engine::cache::{clone_tensor, host_copy, host_copy_at};
use crate::engine::draft_vocab::DraftVocab;
use crate::engine::{
    BatchRow, CountsSlot, DecodeStateApi, Draw, LanguageModel, LoadOptions,
    PrefixVisitor, RowsInFlight, RowsStepTiming, ScratchApi, Segment, SnapshotApi,
    VerifyBlock,
};
use crate::engine::{prefill, rows};
use crate::kernels::attention::{KvCache, KvFormat, MAX_SEQ};
use crate::kernels::sample::{
    SamplingParams, VerifyBarriers, VerifySampling, sample_f32, samples,
};
use crate::metal::{EncodedPass, MetalContext, PendingPass};
use crate::tensor::{DType, Tensor};

/// Copies the first `tokens` rows of every head of a `[heads, capacity, D]`
/// cache into another of a different capacity.
fn copy_cache_rows(src: &KvCache, dst: &KvCache, tokens: usize) {
    for (s, d) in src.tensors().zip(dst.tensors()) {
        let (heads, sc, dc) = (s.shape()[0], s.shape()[1], d.shape()[1]);
        let row = s.byte_len() / (heads * sc);
        for h in 0..heads {
            host_copy_at(s, h * sc * row, d, h * dc * row, tokens * row);
        }
    }
}

/// The capacity a state of `capacity` rows grows to for `tokens`: doubling,
/// at most `max` (both multiples of 4; `tokens <= max`).
pub(crate) fn grown_capacity(capacity: usize, tokens: usize, max: usize) -> usize {
    tokens.max(capacity.saturating_mul(2)).next_multiple_of(4).min(max)
}

/// Whether a draft may be proposed for the token at `p`: its verify pass
/// feeds rows `p` and `p + 1`, and the head's catch-up after it writes its
/// row `p + 2`.
pub(crate) fn draft_fits(p: usize, max_capacity: usize) -> bool {
    p + 3 <= max_capacity
}

/// The MTP pairs a finished verify pass from `pos0` writes, head rows
/// `pos0 + 1 ..= pos0 + pairs`, within `capacity` rows: the kept rows', and
/// with `propose` the new pending token's, whose output is the draft.
/// Returns the pairs and whether the draft pair is among them.
pub(crate) fn mtp_pairs(
    pos0: usize,
    accepted: usize,
    propose: bool,
    capacity: usize,
) -> (usize, bool) {
    let want = accepted + usize::from(propose);
    let room = capacity.saturating_sub(pos0 + 1);
    (want.min(room), propose && want <= room)
}

pub(super) use crate::engine::checkpoint::{checkpoint_identity, file_generation};

/// Hash the full key so the directory name stays bounded even when the
/// prefill policy describes the placement of hundreds of layers.
#[cfg(test)]
fn disk_format(
    cfg: &super::Config,
    kv: KvFormat,
    checkpoint: &str,
    mtp: Option<&str>,
    prefill_rows: usize,
) -> String {
    disk_format_for(
        cfg,
        kv,
        crate::kernels::state_codec::CachedStates::Exact,
        checkpoint,
        mtp,
        prefill_rows,
    )
}

fn disk_format_for(
    cfg: &super::Config,
    kv: KvFormat,
    cached_states: crate::kernels::state_codec::CachedStates,
    checkpoint: &str,
    mtp: Option<&str>,
    prefill_rows: usize,
) -> String {
    let states_part = match cached_states {
        crate::kernels::state_codec::CachedStates::Exact => "",
        crate::kernels::state_codec::CachedStates::Int8 => ";states=int8",
    };
    let identity = format!(
        "{checkpoint};os={};mtp={};rows={prefill_rows};kv={}x{};hidden={};gdn={}x{}x{};layers={:?}{states_part}",
        std::env::consts::OS,
        mtp.unwrap_or("none"),
        cfg.n_head_kv,
        cfg.head_dim,
        cfg.hidden,
        cfg.gdn_k_heads,
        cfg.gdn_v_heads,
        cfg.gdn_dim,
        cfg.recurrent,
    );
    let hash = crate::sha256::hex(&crate::sha256::sha256(identity.as_bytes()));
    let suffix = match cached_states {
        crate::kernels::state_codec::CachedStates::Exact => "",
        crate::kernels::state_codec::CachedStates::Int8 => "-int8",
    };
    format!("qwen36-v1-{}-{}{suffix}-{hash}", cfg.arch, kv.name())
}

/// The three little-endian words ahead of the recurrent tensors. Plain
/// decode can leave MTP behind the trunk. A zero marks an absent head,
/// otherwise the word is its next row plus one. Draft history likewise
/// distinguishes a wide token at position zero from no wide token.
#[derive(Clone, Copy)]
struct Checkpoint {
    pos: usize,
    mtp_pos: Option<usize>,
    draft_vocab: DraftVocab,
}

impl Checkpoint {
    fn of(state: &Qwen36State) -> Self {
        Self {
            pos: state.pos,
            mtp_pos: state.mtp.as_ref().map(|m| m.pos.min(state.pos)),
            draft_vocab: state.draft_vocab.at(state.pos),
        }
    }

    fn layout<'a>(self, tensors: impl IntoIterator<Item = &'a Tensor>) -> Vec<Segment> {
        let mut header = Vec::with_capacity(24);
        for word in [
            self.pos,
            self.mtp_pos.map_or(0, |p| p + 1),
            self.draft_vocab.disk_position(),
        ] {
            header.extend_from_slice(&(word as u64).to_le_bytes());
        }
        let mut out = vec![Segment::Bytes(header)];
        out.extend(tensors.into_iter().map(Segment::tensor));
        out
    }

    fn read(r: &mut dyn Read, max: usize, mtp: bool) -> Result<Self> {
        let mut word = || -> Result<usize> {
            let mut bytes = [0; 8];
            r.read_exact(&mut bytes)?;
            Ok(usize::try_from(u64::from_le_bytes(bytes))?)
        };
        let pos = word()?;
        ensure!(pos <= max, "Qwen3.6 snapshot past capacity");
        let mtp_pos = word()?.checked_sub(1);
        ensure!(mtp_pos.is_some() == mtp, "Qwen3.6 snapshot MTP mismatch");
        ensure!(mtp_pos.is_none_or(|p| p <= pos), "MTP past the checkpoint");
        let draft_vocab = DraftVocab::from_disk_position(pos, word()?)?;
        Ok(Self { pos, mtp_pos, draft_vocab })
    }
}

/// The recurrent part of a state: the GDN conv windows and states (plus any
/// DFlash / DFlash2 KV rings).
pub struct Qwen36Snapshot {
    checkpoint: Checkpoint,
    /// Uncompressed layout (`Exact`): conv/s pairs in layer order plus MTP pending_h.
    /// Packed layout (`Int8`): `None` here; `gdn_codes` holds all GDN `s` tensors
    /// and `aux_tensors` holds the conv windows plus optional MTP pending_h.
    tensors: Vec<Tensor>,
    gdn_codes: Option<(Tensor, usize, usize, usize)>,
    dflash2: Option<crate::dflash2::DFlash2Snapshot>,
}

impl SnapshotApi for Qwen36Snapshot {
    fn pos(&self) -> usize {
        self.checkpoint.pos
    }

    fn layout(&self) -> Result<Vec<Segment>> {
        ensure!(self.dflash2.is_none(), "DFlash2 sessions cannot be persisted");
        if let Some((codes, _, _, _)) = &self.gdn_codes {
            let mut out = self.checkpoint.layout(std::iter::once(codes));
            out.extend(self.tensors.iter().map(Segment::tensor));
            Ok(out)
        } else {
            Ok(self.checkpoint.layout(&self.tensors))
        }
    }

    fn bytes(&self) -> usize {
        self.tensors.iter().map(Tensor::byte_len).sum::<usize>()
            + self.gdn_codes.as_ref().map_or(0, |(c, _, _, _)| c.byte_len())
            + self.dflash2.as_ref().map_or(0, |d| d.bytes())
    }
}

impl Qwen36Snapshot {
    /// Derive every allocation from the validated model. The input supplies
    /// only bounded positions and data in the order of [`recurrent`].
    fn read(
        ctx: &MetalContext,
        cfg: &super::Config,
        cached_states: crate::kernels::state_codec::CachedStates,
        max: usize,
        mtp: bool,
        r: &mut dyn Read,
    ) -> Result<Self> {
        let checkpoint = Checkpoint::read(r, max, mtp)?;
        let mut tensors = Vec::new();
        let gdn_codes = match cached_states {
            crate::kernels::state_codec::CachedStates::Exact => {
                let mut read = |len| -> Result<()> {
                    let t = Tensor::uninit(ctx, &[len], DType::F32)?;
                    t.fill_from(r)?;
                    tensors.push(t);
                    Ok(())
                };
                for &gdn in &cfg.recurrent {
                    if gdn {
                        read(3 * cfg.gdn_qkv())?;
                        read(cfg.gdn_v_heads * cfg.gdn_dim * cfg.gdn_dim)?;
                    }
                }
                if mtp {
                    read(cfg.hidden)?;
                }
                None
            }
            crate::kernels::state_codec::CachedStates::Int8 => {
                let gdn_layers = cfg.recurrent.iter().filter(|g| **g).count();
                let rows = cfg.gdn_v_heads * cfg.gdn_dim;
                let cols = cfg.gdn_dim;
                let total = gdn_layers
                    * crate::kernels::state_codec::state_codec_layer_bytes(rows, cols);
                let codes = Tensor::uninit(ctx, &[total], DType::I8)?;
                if total > 0 {
                    codes.fill_from(r)?;
                }
                for &gdn in &cfg.recurrent {
                    if gdn {
                        let t = Tensor::uninit(ctx, &[3 * cfg.gdn_qkv()], DType::F32)?;
                        t.fill_from(r)?;
                        tensors.push(t);
                    }
                }
                if mtp {
                    let t = Tensor::uninit(ctx, &[cfg.hidden], DType::F32)?;
                    t.fill_from(r)?;
                    tensors.push(t);
                }
                Some((codes, gdn_layers, rows, cols))
            }
        };
        crate::engine::expect_layout_end(r, "snapshot")?;
        Ok(Self { checkpoint, tensors, gdn_codes, dflash2: None })
    }
}

/// The tensors a snapshot holds, in a fixed order: the GDN windows and
/// states, the MTP head's pending row.
fn recurrent(st: &Qwen36State) -> Vec<&Tensor> {
    st.layers
        .iter()
        .flat_map(|l| match l {
            LayerState::Gdn { conv, s, .. } => vec![conv, s],
            LayerState::Attn { .. } => vec![],
        })
        .chain(st.mtp.as_ref().map(|m| &m.pending_h))
        .collect()
}

/// The K/V caches of a state that grow with its capacity.
fn caches_mut(st: &mut Qwen36State) -> Vec<&mut KvCache> {
    let mut v: Vec<&mut KvCache> = Vec::new();
    for l in &mut st.layers {
        if let LayerState::Attn { k, v: vv } = l {
            v.push(k);
            v.push(vv);
        }
    }
    if let Some(m) = &mut st.mtp {
        v.push(&mut m.k);
        v.push(&mut m.v);
    }
    v
}

fn caches(st: &Qwen36State) -> Vec<&KvCache> {
    let mut v: Vec<&KvCache> = Vec::new();
    for l in &st.layers {
        if let LayerState::Attn { k, v: vv } = l {
            v.push(k);
            v.push(vv);
        }
    }
    if let Some(m) = &st.mtp {
        v.push(&m.k);
        v.push(&m.v);
    }
    v
}

impl DecodeStateApi for Qwen36State {
    type Snapshot = Qwen36Snapshot;

    fn pos(&self) -> usize {
        self.pos
    }

    fn advance(&mut self, n: usize) {
        self.pos += n;
        if n > 0
            && let Some(h) = &self.hybrid
        {
            h.invalidate_mtp();
        }
    }

    fn advance_batch(&mut self) {
        // Unlike single-session plain decode, the batch keeps both heads
        // current, including the fallback head on hybrid loads.
        self.pos += 1;
        if let Some(m) = &mut self.mtp {
            m.pos = self.pos;
        }
    }

    fn reset(&mut self) -> Result<()> {
        Qwen36State::reset(self);
        Ok(())
    }

    fn capacity(&self) -> usize {
        // A full-attention DFlash ring grows independently of the trunk
        // and may shrink on restore. Stop parking before either fills.
        self.dflash2
            .as_ref()
            .map_or(self.capacity, |d| self.capacity.min(d.full_capacity()))
    }

    fn ensure_capacity(&mut self, ctx: &MetalContext, tokens: usize) -> Result<()> {
        ensure!(
            tokens <= self.max_capacity,
            "a session of {tokens} tokens exceeds the {} rows this model serves",
            self.max_capacity
        );
        if let Some(dst) = &mut self.dflash2 {
            dst.ensure_full_capacity_for_pos(ctx, tokens, self.pos)?;
        }
        if tokens <= self.capacity {
            return Ok(());
        }
        let capacity = grown_capacity(self.capacity, tokens, self.max_capacity);
        let rows =
            self.pos.max(self.mtp.as_ref().map_or(0, |m| m.pos)).min(self.capacity);
        for c in caches_mut(self) {
            let (heads, _, d) = c.kv().shape();
            let format = c.kv().format()?;
            let n = KvCache::zeros(ctx, format, heads, capacity, d)?;
            copy_cache_rows(c, &n, rows);
            *c = n;
        }
        self.capacity = capacity;
        Ok(())
    }

    fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match l {
                LayerState::Gdn { conv, s, conv_alt, s_alt } => {
                    conv.byte_len()
                        + s.byte_len()
                        + conv_alt.byte_len()
                        + s_alt.byte_len()
                }
                LayerState::Attn { k, v } => k.bytes() + v.bytes(),
            })
            .sum::<usize>()
            + self
                .mtp
                .as_ref()
                .map_or(0, |m| m.k.bytes() + m.v.bytes() + m.pending_h.byte_len())
            + self.dflash2.as_ref().map_or(0, |d| d.bytes())
    }

    fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        ensure!(self.dflash2.is_none(), "DFlash2 sessions cannot be persisted");
        ensure!(written <= MAX_SEQ, "invalid Qwen3.6 prefix length");
        // K then V per attention layer, MTP last. Each store holds values
        // followed by optional scales, with one contiguous region per head.
        for cache in caches(self) {
            for store in cache.tensors() {
                let [heads, capacity, width] = *store.shape() else {
                    anyhow::bail!("invalid Qwen3.6 cache shape");
                };
                ensure!(tokens <= capacity, "Qwen3.6 prefix past capacity");
                for head in 0..heads {
                    visitor.rows(
                        store,
                        head * capacity,
                        tokens,
                        written - tokens,
                        width,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn live_layout(&self) -> Result<Vec<Segment>> {
        ensure!(self.dflash2.is_none(), "DFlash2 sessions cannot be persisted");
        ensure!(self.spec.is_none(), "a speculative step is still pending");
        match self.cached_states {
            crate::kernels::state_codec::CachedStates::Exact => {
                Ok(Checkpoint::of(self).layout(recurrent(self)))
            }
            crate::kernels::state_codec::CachedStates::Int8 => {
                let mut codes = Vec::new();
                let mut aux = Vec::new();
                for l in &self.layers {
                    if let LayerState::Gdn { conv, s, .. } = l {
                        let dim = crate::kernels::gdn::GDN_HEAD_DIM;
                        let total = s.numel();
                        ensure!(
                            total.is_multiple_of(dim),
                            "GDN state numel {total} not divisible by {dim}"
                        );
                        codes.extend_from_slice(
                            &crate::kernels::state_codec::quantize_f32_bytes_to_codec_bytes(
                                s.raw_bytes(),
                                total / dim,
                                dim,
                            )?,
                        );
                        aux.push(conv);
                    }
                }
                if let Some(m) = &self.mtp {
                    aux.push(&m.pending_h);
                }
                let mut out = Checkpoint::of(self).layout(aux);
                // Insert encoded GDN states immediately after the 24-byte header.
                out.insert(1, Segment::Bytes(codes));
                Ok(out)
            }
        }
    }

    fn snapshot(&self, ctx: &MetalContext) -> Result<Qwen36Snapshot> {
        ensure!(self.spec.is_none(), "snapshot while a speculative step is pending");
        let (tensors, gdn_codes) = match self.cached_states {
            crate::kernels::state_codec::CachedStates::Exact => {
                let tensors = recurrent(self)
                    .into_iter()
                    .map(|t| clone_tensor(ctx, t))
                    .collect::<Result<_>>()?;
                (tensors, None)
            }
            crate::kernels::state_codec::CachedStates::Int8 => {
                let state_refs: Vec<&Tensor> = self
                    .layers
                    .iter()
                    .filter_map(|l| match l {
                        LayerState::Gdn { s, .. } => Some(s),
                        LayerState::Attn { .. } => None,
                    })
                    .collect();
                let gdn_codes = if let Some(first) = state_refs.first() {
                    let dim = crate::kernels::gdn::GDN_HEAD_DIM;
                    let total = first.numel();
                    ensure!(
                        total.is_multiple_of(dim),
                        "GDN state numel {total} not divisible by {dim}"
                    );
                    let (rows, cols) = (total / dim, dim);
                    let layers = state_refs.len();
                    let bytes = layers
                        * crate::kernels::state_codec::state_codec_layer_bytes(
                            rows, cols,
                        );
                    let codes = Tensor::uninit(ctx, &[bytes], DType::I8)?;
                    crate::kernels::state_codec::quantize_f32_ptrs(
                        ctx,
                        &state_refs,
                        &codes,
                        rows,
                        cols,
                    )?;
                    Some((codes, layers, rows, cols))
                } else {
                    None
                };
                let aux = self
                    .layers
                    .iter()
                    .filter_map(|l| match l {
                        LayerState::Gdn { conv, .. } => Some(conv),
                        LayerState::Attn { .. } => None,
                    })
                    .chain(self.mtp.as_ref().map(|m| &m.pending_h))
                    .map(|t| clone_tensor(ctx, t))
                    .collect::<Result<_>>()?;
                (aux, gdn_codes)
            }
        };
        let dflash2 = self.dflash2.as_ref().map(|d| d.snapshot(ctx)).transpose()?;
        Ok(Qwen36Snapshot {
            checkpoint: Checkpoint::of(self),
            tensors,
            gdn_codes,
            dflash2,
        })
    }

    fn restore(&mut self, ctx: &MetalContext, snapshot: &Qwen36Snapshot) -> Result<()> {
        let checkpoint = snapshot.checkpoint;
        ensure!(checkpoint.pos <= self.capacity, "snapshot past the state's capacity");
        ensure!(
            self.mtp.is_some() == checkpoint.mtp_pos.is_some()
                && self.dflash2.is_some() == snapshot.dflash2.is_some(),
            "Qwen3.6 snapshot drafter mismatch"
        );
        if let Some((codes, layers, rows, cols)) = &snapshot.gdn_codes {
            let state_refs: Vec<&Tensor> = self
                .layers
                .iter()
                .filter_map(|l| match l {
                    LayerState::Gdn { s, .. } => Some(s),
                    LayerState::Attn { .. } => None,
                })
                .collect();
            ensure!(
                state_refs.len() == *layers,
                "Qwen3.6 snapshot INT8 GDN layer count mismatch"
            );
            if *layers > 0 {
                crate::kernels::state_codec::dequantize_f32_ptrs(
                    ctx,
                    codes,
                    &state_refs,
                    *rows,
                    *cols,
                )?;
            }
            let aux: Vec<&Tensor> = self
                .layers
                .iter()
                .filter_map(|l| match l {
                    LayerState::Gdn { conv, .. } => Some(conv),
                    LayerState::Attn { .. } => None,
                })
                .chain(self.mtp.as_ref().map(|m| &m.pending_h))
                .collect();
            ensure!(
                aux.len() == snapshot.tensors.len()
                    && aux.iter().zip(&snapshot.tensors).all(|(dst, src)| {
                        dst.shape() == src.shape() && dst.dtype() == src.dtype()
                    }),
                "Qwen3.6 snapshot aux layout mismatch"
            );
            for (dst, src) in aux.into_iter().zip(&snapshot.tensors) {
                host_copy(src, dst, src.byte_len());
            }
        } else {
            let live = recurrent(self);
            ensure!(
                live.len() == snapshot.tensors.len()
                    && live.iter().zip(&snapshot.tensors).all(|(dst, src)| {
                        dst.shape() == src.shape() && dst.dtype() == src.dtype()
                    }),
                "Qwen3.6 snapshot layout mismatch"
            );
            for (dst, src) in live.into_iter().zip(&snapshot.tensors) {
                host_copy(src, dst, src.byte_len());
            }
        }
        if let (Some(dst), Some(snap)) = (&mut self.dflash2, &snapshot.dflash2) {
            dst.restore(ctx, snap)?;
        }
        if let Some(h) = &mut self.hybrid {
            h.reset_for_generation();
        }
        self.pos = checkpoint.pos;
        if let (Some(m), Some(pos)) = (&mut self.mtp, checkpoint.mtp_pos) {
            m.pos = pos;
        }
        self.draft_vocab = checkpoint.draft_vocab;
        self.last_mtp_drafts.clear();
        self.last_draft_dflash2 = self.dflash2.is_some();
        self.last_verified_dflash2 = self.dflash2.is_some();
        self.spec = None;
        Ok(())
    }

    fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        ensure!(tokens <= from.pos, "prefix of {tokens} from a state at {}", from.pos);
        self.ensure_capacity(ctx, tokens)?;
        ensure!(
            self.mtp.is_some() == from.mtp.is_some(),
            "prefix copy between states with and without the MTP head"
        );
        for (dst, src) in caches(self).into_iter().zip(caches(from)) {
            copy_cache_rows(src, dst, tokens);
        }
        // Do not copy `from.dflash2` here: `copy_prefix_from` is followed by
        // `restore(snapshot)`, which installs the checkpoint's DFlash2 rings
        // directly; copying `from`'s live rings first would unnecessarily grow
        // full-attention buffers to `from`'s live capacity before `restore`.
        if let Some(h) = &mut self.hybrid {
            h.reset_for_generation();
            if let Some(src_h) = &from.hybrid {
                h.set_mtp_valid(src_h.mtp_valid());
            }
        }
        self.draft_vocab = from.draft_vocab.at(tokens);
        self.last_mtp_drafts.clear();
        self.last_draft_dflash2 = self.dflash2.is_some();
        self.last_verified_dflash2 = self.dflash2.is_some();
        self.spec = None;
        Ok(())
    }
}

impl ScratchApi for Scratch {
    fn next_token(&self) -> &Tensor {
        &self.next_token
    }

    fn logits(&self) -> &Tensor {
        &self.logits_last
    }

    fn begin_request(&self) {
        self.sampler().reset_counts();
    }
}

impl Qwen36Model {
    /// Feeds `tokens` in runs of [`Qwen36Model::prefill_rows`], drawing after the last
    /// when `draw`; before committing each run, stops if `stop` says so
    /// (the state then sits at a run boundary). Returns the tokens fed.
    fn prefill_chunks(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen36State,
        scratch: &mut Scratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(!tokens.is_empty(), "empty prefill");
        super::model::check_tokens(tokens, self.cfg.vocab)?;
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        if let (Some(df), Some(dst)) = (&self.dflash2, &mut state.dflash2) {
            dst.ensure_full_capacity(
                ctx,
                &df.config,
                state.pos + tokens.len(),
                state.pos,
            )?;
        }
        prefill::chunks(tokens, self.prefill_rows, stop, |chunk, last| {
            scratch.stage_tokens(chunk)?;
            let logits =
                if last && draw.is_some() { Logits::Last } else { Logits::None };
            let sc: &Scratch = scratch;
            let mtp = self.mtp.is_some() && state.mtp.is_some();
            if let Some(m) = &state.mtp {
                // The head's pairs of this run start with the session's
                // pending row.
                Qwen36Model::hbuf(sc)
                    .view(0, &[self.cfg.hidden])?
                    .write_bytes(m.pending_h.contents())?;
            }
            // Materialize every chunk into DFlash's KV rings: required for
            // full-attention draft layers (Qwen3.5-4B/9B layer 5) and keeps
            // cancelled prefills hole-free for sliding layers too.
            let df_tail = self.dflash2.as_ref().map_or(0, |_| chunk.len());
            let df_aux = (df_tail > 0)
                .then(|| {
                    sc.dflash2.as_ref().map(|dsc| (&dsc.aux_prefill, 0usize, df_tail))
                })
                .flatten();
            let pos0 = state.pos;
            let st: &Qwen36State = state;
            self.run_rows_with_aux(
                ctx,
                st,
                sc,
                chunk.len(),
                logits,
                None,
                df_aux,
                |pass| {
                    if df_tail > 0
                        && let (Some(df), Some(dst), Some(dsc)) =
                            (&self.dflash2, &st.dflash2, &sc.dflash2)
                    {
                        df.materialize_ctx(
                            ctx,
                            pass,
                            dst,
                            dsc,
                            &dsc.aux_prefill,
                            df_tail,
                            crate::kernels::Arg::Const(df_tail),
                            pos0,
                            0,
                            &sc.dflash2_dequant,
                        )?;
                    }
                    if let (true, Some(d)) = (last, draw) {
                        let out = sc.next_token.view(0, &[1])?;
                        sample_f32(
                            ctx,
                            pass,
                            &sc.logits_last,
                            sc.sampler(),
                            d.params,
                            d.step,
                            &out,
                        )?;
                    }
                    if mtp {
                        pass.memory_barrier()?;
                        self.encode_mtp_prompt(ctx, pass, st, sc, pos0, chunk.len())?;
                    }
                    Ok(())
                },
            )?;
            if let Some(m) = &mut state.mtp {
                self.copy_row(Qwen36Model::hbuf(sc), chunk.len(), &m.pending_h)?;
                m.pos = pos0 + chunk.len();
            }
            state.draft_vocab.note(pos0, chunk);
            state.last_mtp_drafts.clear();
            scratch.copy_drafts.clear();
            state.pos += chunk.len();
            Ok(())
        })
    }
}

/// A greedy draft whose probability under the MTP head is below this is not
/// proposed (GLM's heuristic, `glm53::engine`): the raw MTP softmax at
/// temperature 1, not a calibrated acceptance probability.
const DRAFT_MIN_PROB: f32 = 0.3;

/// Minimum cumulative probability `prod(p_0..=p_i)` for chained greedy
/// proposals past the first token (default 0.55, overridable via
/// `LILY_QWEN36_CHAIN_PROB`). Because token `i` is only reached if all earlier
/// drafts are accepted, gating on the cumulative chain probability keeps
/// high-confidence chains intact while pruning weak tail drafts that would
/// otherwise inflate trunk verify cost.
const DRAFT_CHAIN_MIN_PROB: f32 = 0.55;

fn chain_min_prob() -> f32 {
    static PROB: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *PROB.get_or_init(|| {
        std::env::var("LILY_QWEN36_CHAIN_PROB")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|p| p.is_finite() && (0.0..=1.0).contains(p))
            .unwrap_or(DRAFT_CHAIN_MIN_PROB)
    })
}

/// Whether `verify` runs exact Leviathan–Chen `sample_spec_f32` against the
/// distributions in `Scratch::sampling`: true under stochastic sampling
/// when `drafts` are either the last MTP proposals or `ContextCopy` proposals
/// staged via [`crate::engine::Speculation::set_copy_draft_dists`].
pub(crate) fn use_spec_sampling(
    stochastic: bool,
    drafts: &[u32],
    last_mtp_drafts: &[u32],
    copy_drafts: &[u32],
) -> bool {
    if !stochastic || drafts.is_empty() {
        return false;
    }
    let is_mtp = drafts.len() <= last_mtp_drafts.len()
        && drafts == &last_mtp_drafts[..drafts.len()];
    let is_copy =
        drafts.len() <= copy_drafts.len() && drafts == &copy_drafts[..drafts.len()];
    is_mtp || is_copy
}

impl Qwen36Model {
    /// Collects the `limit` chained proposals written by [`Self::encode_mtp_chain`]
    /// into `scratch.mtp_io[1..=limit]` and `scratch.mtp_prob[0..limit]`.
    /// Under greedy decoding, gates slot 0 by `self.draft_min_prob` and later
    /// slots by cumulative chain probability `prod(p_0..=p_i) >= chain_min_prob()`
    /// so weak tail drafts do not inflate verify passes; under stochastic
    /// sampling (`T > 0`), keeps the full chain so Leviathan-Chen speculative
    /// sampling retains full distribution acceptance.
    fn collect_proposals(
        &self,
        state: &mut Qwen36State,
        scratch: &Scratch,
        limit: usize,
        params: &SamplingParams,
    ) -> Result<Vec<u32>> {
        crate::engine::proposals::Proposals::after_anchor(
            &scratch.mtp_io,
            &scratch.mtp_prob,
        )
        .stage_chain(limit, &mut state.last_mtp_drafts, |ids, probs| {
            if samples(params) {
                return ids.to_vec();
            }
            let chain_floor = chain_min_prob();
            let mut cum_prob = 1.0f32;
            for (i, &prob) in probs.iter().enumerate() {
                cum_prob *= prob;
                let floor = if i == 0 { self.draft_min_prob } else { chain_floor };
                if cum_prob < floor {
                    return ids[..i].to_vec();
                }
            }
            ids.to_vec()
        })
    }

    fn collect_dflash2_proposals(
        &self,
        state: &mut Qwen36State,
        scratch: &Scratch,
        limit: usize,
    ) -> Result<Vec<u32>> {
        use crate::dflash2::{Proposals, VerifyCost};

        // Dense targets amortize weight reads more cheaply than MoE targets.
        let cost =
            if self.cfg.is_moe() { VerifyCost::DEFAULT } else { VerifyCost::DENSE };
        let gate = cost.gate(crate::dflash2::draft_gate_env(), self.dflash2.as_deref());
        Proposals::after_anchor(&scratch.mtp_io, &scratch.mtp_prob).stage(
            limit,
            gate,
            &mut state.last_mtp_drafts,
        )
    }
}

use crate::engine::scheduling::swap_session_sampler;

impl crate::engine::ModelState for Qwen36Model {
    type State = Qwen36State;
    type Scratch = Scratch;
}

impl crate::engine::MemoryPolicy for Qwen36Model {
    fn session_bytes(&self, capacity: usize, checkpoints: usize) -> Option<u64> {
        Some(Qwen36Model::session_bytes(self, capacity, checkpoints))
    }

    fn bytes_per_token(&self) -> usize {
        // K and V rows of every full-attention layer and the MTP head's.
        let layers = self.cfg.attn_layers() + usize::from(self.mtp.is_some());
        2 * layers * self.kv_format.row_bytes(self.cfg.head_dim) * self.cfg.n_head_kv
    }

    fn memory_limit(&self) -> Option<u64> {
        self.memory_limit
    }

    fn extra_resident_bytes(&self) -> usize {
        self.ane_non_vulkan_bytes()
    }

    fn kv_format(&self) -> crate::kernels::attention::KvFormat {
        self.kv_format
    }

    fn weight_buffers(&self) -> Vec<crate::metal::Buffer> {
        Qwen36Model::weight_buffers(self)
    }

    fn prefill_chunk_tokens(&self) -> Option<usize> {
        Some(self.prefill_rows)
    }
}

impl crate::engine::Persistence for Qwen36Model {
    fn persistence_format(&self) -> Option<String> {
        self.dflash2.is_none().then(|| {
            disk_format_for(
                &self.cfg,
                self.kv_format,
                self.cached_states,
                &self.checkpoint_id,
                self.mtp.as_ref().map(|m| m.checkpoint_id.as_str()),
                self.prefill_rows,
            )
        })
    }

    fn read_snapshot(
        &self,
        ctx: &MetalContext,
        r: &mut dyn Read,
    ) -> Result<Qwen36Snapshot> {
        ensure!(self.dflash2.is_none(), "DFlash2 sessions cannot be persisted");
        Qwen36Snapshot::read(
            ctx,
            &self.cfg,
            self.cached_states,
            super::model::capacity_cap(self.context_cap),
            self.mtp.is_some(),
            r,
        )
    }
}

impl crate::engine::Prefill for Qwen36Model {
    fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen36State,
        scratch: &mut Scratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
    ) -> Result<()> {
        self.prefill_chunks(ctx, state, scratch, tokens, draw, &|| false).map(drop)
    }

    fn prefill_until(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen36State,
        scratch: &mut Scratch,
        tokens: &[u32],
        vision: Option<&crate::engine::media::VisionInput<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(vision.is_none(), "lily serves Qwen3.6 as text only");
        self.prefill_chunks(ctx, state, scratch, tokens, None, stop)
    }
}

impl rows::BatchScratch for Scratch {
    fn buffers(&self) -> rows::Buffers<'_> {
        rows::Buffers { tokens: &self.tokens, logits: &self.logits, draws: &self.draws }
    }
    fn sampler_at(
        &self,
        slot: usize,
    ) -> Option<&crate::kernels::sample::SamplerScratch> {
        self.session_samplers.get(slot).map(|s| &s.sampler)
    }
}

impl rows::DeviceGraph for Qwen36Model {
    fn encode_batch<'c>(
        &self,
        ctx: &'c MetalContext,
        sc: &Scratch,
        layout: rows::Layout<'_, Self::State>,
        ids: &Tensor,
    ) -> Result<crate::metal::ComputePass<'c>> {
        let pass = self.begin(ctx)?;
        pass.set_label("decode rows");
        // Each prefill chunk materializes its taps before yielding. Batches
        // can reuse those rows even when wider than the solo verifier.
        let aux = sc.dflash2.as_ref().map(|d| (&d.aux_prefill, 0, layout.len()));
        self.encode_rows(
            ctx,
            &pass,
            &layout,
            sc,
            ids,
            Logits::All,
            None,
            0..self.cfg.n_layer,
            aux,
        )?;
        if let Some(df) = &self.dflash2 {
            let dsc = sc.dflash2.as_ref().context("missing DFlash2 scratch")?;
            // Sliding rings reserve 32 extra slots, so tentative writes
            // cannot evict a live key. Full-attention rings grow with the
            // session. Both read only the prefix selected at finish.
            df.materialize_ctx_rows(
                ctx,
                &pass,
                dsc,
                &dsc.aux_prefill,
                layout.len(),
                |i| {
                    let (st, within) = layout.state_and_offset_at(i);
                    Ok((
                        st.dflash2.as_ref().context("missing DFlash2 state")?,
                        st.pos + within,
                        0,
                    ))
                },
                &sc.dflash2_dequant,
            )?;
        }
        if let Some(w) = &self.mtp {
            self.encode_mtp_sessions(ctx, &pass, &layout, sc, ids, w)?;
        }
        Ok(pass)
    }

    fn note_input(state: &mut Self::State, pos: usize, token: u32) {
        state.draft_vocab.note(pos, &[token]);
        state.last_mtp_drafts.clear();
    }
}

impl crate::engine::Scheduling for Qwen36Model {
    fn max_batch_rows(&self) -> usize {
        // Fitted loads budget one session.
        if self.memory_limit.is_some() { 0 } else { super::model::MAX_ROWS }
    }

    fn max_verify_batch_rows(&self, sc: &Scratch) -> usize {
        if self.memory_limit.is_some() { 0 } else { sc.draws.numel() }
    }

    fn max_verify_block_drafts(&self) -> usize {
        // Each run fits one fused GDN step. A single draft (including
        // ContextCopy on base loads) only needs the pending-row snapshot.
        // Longer runs require the per-layer replay scratch.
        self.verify_max_drafts().clamp(1, super::model::MAX_ROWS - 1)
    }

    fn verify_batch(
        &self,
        ctx: &MetalContext,
        sc: &mut Scratch,
        blocks: &mut [VerifyBlock<'_, Self::State>],
    ) -> Result<Vec<u32>> {
        ensure!(
            blocks.iter().all(|b| b.row.state.spec.is_none()),
            "a verify pass is already pending"
        );
        sc.copy_drafts.clear();
        sc.packed_verify = true;
        let draws = rows::verify(self, ctx, sc, blocks);
        sc.packed_verify = false;
        draws
    }

    fn finish_verify_block(
        &self,
        ctx: &MetalContext,
        sc: &mut Scratch,
        block: &mut VerifyBlock<'_, Self::State>,
        offset: usize,
        draws: &[u32],
        kept: usize,
    ) -> Result<()> {
        rows::finish_block(sc, block, draws, kept)?;
        let state = &mut *block.row.state;
        if kept < draws.len() {
            state.take_gdn_snapshots();
            if kept > 1 {
                let pass = self.begin(ctx)?;
                self.encode_replay_gdn(ctx, &pass, state, sc, offset, kept - 1)?;
                pass.commit_wait()?;
            }
        }
        if draws.len() > 1
            && let Some(mtp) = &state.mtp
        {
            self.copy_row(&sc.hidden_norm, offset + kept - 1, &mtp.pending_h)?;
        }
        let pos = state.pos - kept;
        state.draft_vocab.note(pos, &[block.row.token]);
        state.draft_vocab.note(pos + 1, &block.drafts[..kept - 1]);
        state.last_verified_dflash2 = state.last_draft_dflash2;
        state.last_mtp_drafts.clear();
        Ok(())
    }

    fn supports_speculation_turns(&self) -> bool {
        self.has_drafter()
    }

    rows::device_batch!();

    fn rotation_reserve(&self, max_seq: usize, checkpoints: usize) -> Option<usize> {
        if self.memory_limit.is_some() {
            return None;
        }
        // Allow the last verify to cross the context boundary and the
        // last cache growth to double capacity.
        let need = max_seq + self.verify_max_drafts() + 2;
        let capacity = (2 * need)
            .next_multiple_of(4)
            .min(super::model::capacity_cap(self.context_cap));
        usize::try_from(self.session_bytes(capacity, checkpoints)).ok()
    }

    fn resize_session_slots(
        &self,
        ctx: &MetalContext,
        scratch: &mut Scratch,
        slots: usize,
    ) -> Result<()> {
        if self.memory_limit.is_none() {
            scratch.reserve_batch_verify(ctx, &self.cfg, slots)?;
        }
        let rows = scratch.verify_rows;
        crate::engine::scheduling::resize_slots(
            &mut scratch.session_samplers,
            slots,
            || super::model::SessionSampler::new(ctx, self.cfg.vocab, rows),
        )
    }

    fn move_sampler_counts(
        &self,
        ctx: &MetalContext,
        scratch: &mut Scratch,
        from: CountsSlot,
        to: CountsSlot,
    ) -> Result<()> {
        rows::ensure_slot(self, ctx, scratch, to)?;
        // ContextCopy is staged immediately before verification. Its
        // marker must never identify a different session's distribution.
        scratch.copy_drafts.clear();
        swap_session_sampler(
            &mut scratch.sampling,
            &mut scratch.session_samplers,
            from,
            to,
        )
    }
}

impl crate::engine::Speculation for Qwen36Model {
    #[cfg(target_os = "linux")]
    fn calibration_head(&mut self) -> Option<&mut crate::dflash2::DFlash2Weights> {
        self.dflash2.as_deref_mut()
    }

    /// Both dense and MoE checkpoints can draft via built-in MTP or DFlash/DFlash2.
    fn max_drafts(&self) -> usize {
        if self.has_drafter() { self.draft_depth } else { 0 }
    }

    fn max_copy_drafts(&self) -> usize {
        self.verify_max_drafts()
    }

    fn supports_sampled_copy(&self) -> bool {
        self.has_drafter()
    }

    fn reset_draft_rng(&self, state: &mut Qwen36State) {
        if let Some(d) = &state.dflash2 {
            d.reset_rng();
        }
        if let Some(h) = &mut state.hybrid {
            h.reset_for_generation();
        }
        state.last_draft_dflash2 = state.use_dflash2();
        state.last_verified_dflash2 = state.last_draft_dflash2;
    }

    fn self_gating_drafts(&self, state: &Qwen36State, _drafts: usize) -> bool {
        state.use_dflash2() && crate::dflash2::draft_gate_env()
    }

    fn observe_spec_step(
        &self,
        state: &mut Qwen36State,
        max_drafts: usize,
        proposed: usize,
        accepted: usize,
        step_ms: f64,
        from_copy: bool,
    ) {
        let Some(h) = &mut state.hybrid else {
            return;
        };
        let verified_kind = if state.last_verified_dflash2 {
            crate::dflash2::DrafterKind::DFlash2
        } else {
            crate::dflash2::DrafterKind::Mtp
        };
        h.observe(
            state.pos,
            verified_kind,
            max_drafts,
            proposed,
            accepted,
            step_ms,
            from_copy,
        );
    }

    fn set_copy_draft_dists(
        &self,
        scratch: &mut Scratch,
        drafts: &[u32],
    ) -> Result<()> {
        ensure!(self.has_drafter(), "set_copy_draft_dists without a drafter");
        ensure!(
            drafts.len() <= self.verify_max_drafts(),
            "{} ContextCopy drafts exceed verify limit {}",
            drafts.len(),
            self.verify_max_drafts()
        );
        super::model::check_tokens(drafts, self.cfg.vocab)?;
        scratch.sampling.draft_dists.write_point_mass(drafts)?;
        scratch.copy_drafts.clear();
        scratch.copy_drafts.extend_from_slice(drafts);
        Ok(())
    }

    fn draft_initial(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen36State,
        scratch: &mut Scratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        super::model::check_tokens(&[first], self.cfg.vocab)?;
        scratch.copy_drafts.clear();
        let p = state.pos;
        if drafts == 0 || !draft_fits(p, state.max_capacity) {
            // The context's last rows: plain steps to the end.
            state.last_mtp_drafts.clear();
            return Ok(Vec::new());
        }
        let use_df2 = state.use_dflash2();
        state.last_draft_dflash2 = use_df2;
        let max_for_drafter = if use_df2 {
            self.max_drafts()
        } else {
            super::model::MTP_MAX_DRAFTS.min(self.max_drafts())
        };
        let room = state.max_capacity.saturating_sub(p + 2);
        let limit = drafts.min(max_for_drafter).min(room);
        if limit == 0 {
            state.last_mtp_drafts.clear();
            return Ok(Vec::new());
        }
        let need_cap = (p + 1 + limit).max(p + 3).min(state.max_capacity);
        state.ensure_capacity(ctx, need_cap)?;
        if let (Some(df), Some(dst)) = (&self.dflash2, &mut state.dflash2) {
            dst.ensure_full_capacity(ctx, &df.config, need_cap, p)?;
        }
        state.draft_vocab.note(p, &[first]);
        let wide = state.draft_vocab.wide(p + 1);
        if use_df2 {
            let df = self.dflash2.as_ref().expect("checked");
            let dst = state.dflash2.as_ref().expect("checked");
            let dsc = scratch
                .dflash2
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("no DFlash2 scratch"))?;
            let attn_len = df.config.attn_block_len(limit);
            let mut block_ids = vec![df.config.mask_token_id; attn_len];
            block_ids[0] = first;
            dsc.block_ids
                .view(0, &[attn_len])?
                .write_bytes(bytemuck::cast_slice(&block_ids))?;
            let rng_step = dst.next_rng_step(limit);
            let pass = self.begin(ctx)?;
            self.encode_dflash2_draft(
                ctx, &pass, dst, dsc, scratch, p, limit, wide, params, rng_step,
            )?;
            pass.commit_wait()?;
            return self.collect_dflash2_proposals(state, scratch, limit);
        }
        let m = state.mtp.as_mut().ok_or_else(|| anyhow::anyhow!("no MTP state"))?;
        // The pair (hidden at p - 1, first) at head row p; a head that fell
        // behind (rows fed without it) resumes here.
        m.pos = p;
        crate::glm53::model::write_words(&scratch.mtp_io, &[first])?;
        Qwen36Model::hbuf(scratch)
            .view(0, &[self.cfg.hidden])?
            .write_bytes(m.pending_h.contents())?;
        let sc: &Scratch = scratch;
        let st: &Qwen36State = state;
        let pass = self.begin(ctx)?;
        let token = sc.mtp_io.view(0, &[1])?;
        let hin = Qwen36Model::hbuf(sc).view(0, &[self.cfg.hidden])?;
        self.encode_mtp_hidden_into(
            ctx, &pass, st, sc, &token, &hin, p, 1, 1, &sc.mtp_hn,
        )?;
        // In hybrid mode, allocate MTP proposal RNG indices from the same
        // monotonic counter used by `finish_speculation` so a decode-checkpoint
        // restart can never collide with an earlier or later hybrid MTP draw.
        let mtp_step0 =
            st.hybrid.as_ref().map_or(step0, |h| h.next_mtp_rng_step(limit));
        self.encode_mtp_chain(
            ctx,
            &pass,
            st,
            sc,
            0,
            p + 1,
            limit,
            wide,
            params,
            mtp_step0,
        )?;
        pass.commit_wait()?;
        if let Some(m) = &mut state.mtp {
            m.pos = p + 1;
        }
        self.collect_proposals(state, scratch, limit, params)
    }

    fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut Qwen36State,
        scratch: &mut Scratch,
        pending: u32,
        drafts: &[u32],
        params: &SamplingParams,
        step0: usize,
        next_drafts: usize,
    ) -> Result<(Vec<u32>, PendingPass<'a>)> {
        ensure!(
            drafts.len() <= self.verify_max_drafts(),
            "too many drafts: {} (max {})",
            drafts.len(),
            self.verify_max_drafts()
        );
        ensure!(state.spec.is_none(), "a verify pass is already pending");
        ensure!(
            state.pos < state.max_capacity,
            "a session of {} tokens exceeds the {} rows this model serves",
            state.pos + 1,
            state.max_capacity
        );
        let fit_drafts = drafts.len().min(state.max_capacity - state.pos - 1);
        let drafts = &drafts[..fit_drafts];
        let rows = 1 + drafts.len();
        ensure!(
            rows <= scratch.verify_rows,
            "verify of {rows} rows exceeds scratch capacity {}",
            scratch.verify_rows
        );
        state.ensure_capacity(ctx, state.pos + rows)?;
        // And the head's row after them, where the context leaves one.
        let after = (state.pos + rows + 1).min(state.max_capacity);
        state.ensure_capacity(ctx, after)?;
        if let (Some(df), Some(dst)) = (&self.dflash2, &mut state.dflash2) {
            dst.ensure_full_capacity(ctx, &df.config, after, state.pos)?;
        }
        super::model::check_tokens(&[pending], self.cfg.vocab)?;
        super::model::check_tokens(drafts, self.cfg.vocab)?;
        let toks: Vec<u32> =
            std::iter::once(pending).chain(drafts.iter().copied()).collect();
        crate::glm53::model::write_words(&scratch.spec_tokens, &toks)?;
        crate::glm53::model::write_words(&scratch.tokens, &toks)?;
        // The GDN keeps its state after row 0 aside: the rollback if row 1's
        // draft is rejected.
        let snap = (rows > 1).then_some(0);
        // Exact Leviathan-Chen speculative sampling when `drafts` are either
        // the MTP/DFlash proposals or `ContextCopy` proposals staged via
        // `set_copy_draft_dists`, whose distributions live in `scratch.sampling.draft_dists`.
        let use_spec = use_spec_sampling(
            samples(params),
            drafts,
            &state.last_mtp_drafts,
            &scratch.copy_drafts,
        );
        scratch.copy_drafts.clear();
        // With the head caught up (its row at the pending token written) and
        // room for a row a pair, run the MTP transformer block over every
        // row's pair (hidden row r, draw r) in this pass without running the
        // LM head when MTP is the active drafter.
        let fold = !state.use_dflash2()
            && state.mtp.as_ref().is_some_and(|m| m.pos == state.pos + 1)
            && state.pos + 1 + rows <= state.capacity;
        let sc: &Scratch = scratch;
        let st: &Qwen36State = state;
        let h = self.cfg.hidden;
        let df_aux = sc.dflash2.as_ref().map(|dsc| (&dsc.aux_verify, 0usize, rows));
        self.run_rows_with_aux(ctx, st, sc, rows, Logits::All, snap, df_aux, |pass| {
            VerifySampling {
                logits: &sc.logits,
                tokens: &sc.spec_tokens,
                draws: &sc.draws,
                sampler: sc.sampler(),
                params,
                step0,
                rows,
                use_spec,
                barriers: VerifyBarriers::AfterEachRow,
            }
            .encode(ctx, pass, |r| sc.sampling.draft_dists.slot(r))?;
            if fold {
                let tokens = sc.draws.view(0, &[rows])?;
                let hin = sc.hidden_norm.view(0, &[rows * h])?;
                self.encode_mtp_hidden_into(
                    ctx,
                    pass,
                    st,
                    sc,
                    &tokens,
                    &hin,
                    st.pos + 1,
                    rows,
                    rows,
                    &sc.mtp_hn,
                )?;
            }
            Ok(())
        })?;
        let (draws, done) =
            crate::generate::completed_verification(ctx, &scratch.draws, rows)?;
        state.spec = Some(super::model::VerifiedRows {
            pos: state.pos,
            pending,
            rows,
            draws: draws.clone(),
            folded: fold,
            next_drafts,
            params: *params,
            step0,
            verified_dflash2: state.last_draft_dflash2,
        });
        state.pos += rows;
        Ok((draws, done))
    }

    fn finish_speculation(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen36State,
        scratch: &mut Scratch,
        accepted: usize,
        propose: bool,
        draft: PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        draft.wait()?;
        let super::model::VerifiedRows {
            pos: pos0,
            pending,
            rows,
            draws,
            folded,
            next_drafts,
            params,
            step0,
            verified_dflash2,
        } = state
            .spec
            .take()
            .ok_or_else(|| anyhow::anyhow!("no verify pass pending"))?;
        let kept = crate::spec_control::kept_rows(accepted, rows)?;
        state.pos = pos0 + kept;
        state.last_verified_dflash2 = verified_dflash2;
        state.draft_vocab.note(pos0 + 1, &draws[..=accepted]);
        state.last_mtp_drafts.clear();
        scratch.copy_drafts.clear();
        let need_replay = kept < rows && accepted > 0;
        if kept < rows {
            // Back to the state after row 0; any accepted prefix past row 0
            // is replayed in the same pass as drafting below.
            state.take_gdn_snapshots();
        }
        if params.uses_penalties() {
            scratch.sampler().uncount_rejected(&draws, kept);
        }
        let use_df2 = state.use_dflash2();
        state.last_draft_dflash2 = use_df2;
        let has_df2 = self.dflash2.is_some()
            && state.dflash2.is_some()
            && scratch.dflash2.is_some();
        let has_mtp = self.mtp.is_some() && state.mtp.is_some();

        let propose =
            propose && next_drafts > 0 && draft_fits(pos0 + kept, state.max_capacity);
        let (pairs, draft_ok) = mtp_pairs(pos0, accepted, propose, state.capacity);
        let limit = if draft_ok {
            let room = state.max_capacity.saturating_sub(state.pos + 2);
            let cap = if use_df2 {
                self.max_drafts()
            } else {
                self.max_drafts().min(super::model::MTP_MAX_DRAFTS)
            };
            next_drafts.min(cap).min(room)
        } else {
            0
        };
        let next_mtp_pos = pos0 + 1 + pairs;
        if has_mtp && folded {
            if let Some(m) = &mut state.mtp {
                m.pos = next_mtp_pos;
            }
        }
        if limit > 1 {
            let grow_to = (next_mtp_pos + limit - 1).min(state.max_capacity);
            state.ensure_capacity(ctx, grow_to)?;
            if let (Some(df), Some(dst)) = (&self.dflash2, &mut state.dflash2) {
                dst.ensure_full_capacity(ctx, &df.config, grow_to, state.pos)?;
            }
        }
        let need_pending_mtp = has_mtp
            && !folded
            && state.mtp.as_ref().is_some_and(|m| m.pos == pos0)
            && pos0 < state.capacity;
        let need_mtp_hidden = has_mtp && pairs > 0 && !folded;
        let need_mtp_chain = has_mtp && !use_df2 && limit > 0;
        let need_df2_draft = has_df2 && use_df2 && limit > 0;
        if need_pending_mtp {
            let h = self.cfg.hidden;
            crate::glm53::model::write_words(&scratch.tokens, &[pending])?;
            if let Some(m) = &state.mtp {
                Qwen36Model::hbuf(scratch)
                    .view(0, &[h])?
                    .write_bytes(m.pending_h.contents())?;
            }
        }
        if need_df2_draft {
            let df = self.dflash2.as_ref().expect("checked");
            let dsc = scratch.dflash2.as_ref().expect("checked");
            let attn_len = df.config.attn_block_len(limit);
            let mut block_ids = vec![df.config.mask_token_id; attn_len];
            block_ids[0] = draws[accepted];
            dsc.block_ids
                .view(0, &[attn_len])?
                .write_bytes(bytemuck::cast_slice(&block_ids))?;
        }
        if need_replay
            || has_df2
            || need_pending_mtp
            || need_mtp_hidden
            || need_mtp_chain
            || need_df2_draft
        {
            let sc: &Scratch = scratch;
            let st: &Qwen36State = state;
            let h = self.cfg.hidden;
            let pass = self.begin(ctx)?;
            if need_replay {
                self.encode_replay_gdn(ctx, &pass, st, sc, 0, accepted)?;
                if has_df2
                    || need_pending_mtp
                    || need_mtp_hidden
                    || need_mtp_chain
                    || need_df2_draft
                {
                    pass.memory_barrier()?;
                }
            }
            // Always materialize the `accepted + 1` accepted verified rows into
            // DFlash's KV rings so prefix caching and hybrid handoffs stay exact.
            if let (Some(df), Some(dst), Some(dsc)) =
                (&self.dflash2, &st.dflash2, &sc.dflash2)
            {
                df.materialize_ctx(
                    ctx,
                    &pass,
                    dst,
                    dsc,
                    &dsc.aux_verify,
                    kept,
                    crate::kernels::Arg::Const(kept),
                    pos0,
                    0,
                    &sc.dflash2_dequant,
                )?;
            }
            if need_pending_mtp {
                let tok = sc.tokens.view(0, &[1])?;
                let hin = Qwen36Model::hbuf(sc).view(0, &[h])?;
                self.encode_mtp_hidden_into(
                    ctx, &pass, st, sc, &tok, &hin, pos0, 1, 0, &sc.mtp_hn,
                )?;
                if need_mtp_hidden || need_mtp_chain {
                    pass.memory_barrier()?;
                }
            }
            if need_mtp_hidden {
                let tokens = sc.draws.view(0, &[pairs])?;
                let hin = sc.hidden_norm.view(0, &[pairs * h])?;
                self.encode_mtp_hidden_into(
                    ctx,
                    &pass,
                    st,
                    sc,
                    &tokens,
                    &hin,
                    pos0 + 1,
                    pairs,
                    usize::from(need_mtp_chain),
                    &sc.mtp_hn,
                )?;
                if need_df2_draft {
                    pass.memory_barrier()?;
                }
            }
            if need_df2_draft {
                let dst = st.dflash2.as_ref().expect("checked");
                let dsc = sc.dflash2.as_ref().expect("checked");
                let wide = st.draft_vocab.wide(st.pos);
                let rng_step = dst.next_rng_step(limit);
                self.encode_dflash2_draft(
                    ctx,
                    &pass,
                    dst,
                    dsc,
                    sc,
                    pos0 + kept,
                    limit,
                    wide,
                    &params,
                    rng_step,
                )?;
            } else if need_mtp_chain {
                let row0 = if folded { accepted } else { 0 };
                let wide = st.draft_vocab.wide(st.pos);
                let chain_step0 = st
                    .hybrid
                    .as_ref()
                    .map_or(step0 + kept, |h| h.next_mtp_rng_step(limit));
                self.encode_mtp_chain(
                    ctx,
                    &pass,
                    st,
                    sc,
                    row0,
                    next_mtp_pos,
                    limit,
                    wide,
                    &params,
                    chain_step0,
                )?;
            }
            pass.commit_wait()?;
        }
        if let Some(m) = &mut state.mtp {
            m.pos = next_mtp_pos;
            if limit == 0 || use_df2 {
                self.copy_row(&scratch.hidden_norm, accepted, &m.pending_h)?;
            }
        }
        if limit == 0 {
            return Ok(Vec::new());
        }
        if use_df2 {
            self.collect_dflash2_proposals(state, scratch, limit)
        } else {
            self.collect_proposals(state, scratch, limit, &params)
        }
    }
}

impl LanguageModel for Qwen36Model {
    const MODEL_ID: &'static str = "qwen3.6-35b-a3b";

    fn gguf_stop_ids(g: &crate::gguf::Gguf) -> Result<Option<Vec<u32>>> {
        super::tokenizer::stop_ids(g).map(Some)
    }

    /// Qwen3.6's id for a `qwen35moe` file; a dense `qwen35` file's from its
    /// `general.name`, lowercased with dashes for spaces ("Agnes 3.0 Flash"
    /// is `agnes-3.0-flash`), or `qwen3.5` without one. Leaked once: a
    /// process serves one model.
    fn served_id(path: &Path) -> &'static str {
        let Ok(g) = crate::gguf::Gguf::open(path) else { return Self::MODEL_ID };
        if g.architecture().ok() != Some(super::config::ARCH_DENSE) {
            return Self::MODEL_ID;
        }
        let name = g.str("general.name").unwrap_or("qwen3.5");
        let mut id = String::new();
        for c in name.chars().flat_map(char::to_lowercase) {
            if c.is_ascii_alphanumeric() || c == '.' {
                id.push(c);
            } else if !id.is_empty() && !id.ends_with('-') {
                id.push('-');
            }
        }
        let id = id.trim_end_matches('-');
        if id.is_empty() {
            "qwen3.5"
        } else {
            Box::leak(id.to_string().into_boxed_str())
        }
    }

    fn load(ctx: &MetalContext, path: &Path, options: &LoadOptions) -> Result<Self> {
        let mut model = Qwen36Model::load(ctx, path)?;
        // The logs name the file's architecture (`qwen35moe` for Qwen3.6,
        // `qwen35` for the dense models).
        let arch = model.cfg.arch;
        model.draft_min_prob = DRAFT_MIN_PROB;
        model.memory_limit = options.memory_limit;
        model.cached_states = crate::kernels::state_codec::CachedStates::from_env()?
            .unwrap_or(options.cached_states);
        if model.memory_limit.is_some() {
            model.prefill_rows = limited_prefill_rows(model.prefill_rows);
        }
        let dflash2_dir = if options.mtp_drafts > 0 {
            options.dflash2.clone().or_else(crate::dflash2::dflash2_dir_from_env)
        } else {
            None
        };
        #[cfg(not(target_os = "linux"))]
        if dflash2_dir.is_some() {
            anyhow::bail!(
                "--dflash2 / LILY_DFLASH2 is currently supported on Linux Vulkan only"
            );
        }
        if let Some(df_dir) = &dflash2_dir {
            let pack = crate::dflash2::resolve_dflash2_pack(
                model.memory_limit.is_some() && !ctx.matrix_units(),
            );
            let mut df = crate::dflash2::DFlash2Weights::load_with_pack(
                ctx, df_dir, &model.cfg, pack,
            )?;
            let load_hybrid_mtp =
                model.memory_limit.is_none() && crate::dflash2::dflash2_hybrid_env();
            if load_hybrid_mtp && let Some(p) = model.find_mtp(path)? {
                model.load_mtp(ctx, &p)?;
                df.hybrid_path = Some(p.clone());
                eprintln!("{arch}: MTP head from {} (hybrid fallback)", p.display());
            } else if std::env::var_os("LILY_NO_DRAFT_HEAD").is_none_or(|v| v == "0") {
                let _ = model.build_draft_head(ctx);
            }
            let kind = if df.config.is_v2 { "dflash2" } else { "dflash" };
            let hybrid_note =
                if model.mtp.is_some() { ", hybrid MTP fallback enabled" } else { "" };
            eprintln!(
                "{arch} {kind}: loaded {} layers (block_size={}, window={}, {}, {:.1} MiB{hybrid_note}) from {}",
                df.config.num_hidden_layers,
                df.config.block_size,
                df.config.sliding_window,
                pack.label(),
                df.bytes as f64 / (1024.0 * 1024.0),
                df_dir.display(),
            );
            model.dflash2 = Some(Box::new(df));
        } else if options.mtp_drafts > 0 {
            match model.find_mtp(path)? {
                Some(p) => {
                    model.load_mtp(ctx, &p)?;
                    eprintln!("{arch}: MTP head from {}", p.display());
                }
                None => eprintln!(
                    "{arch}: no mtp-*.gguf beside {}: decoding without drafts",
                    path.display()
                ),
            }
        }
        let (draft_depth, verify_max_drafts) = if let Some(df) = &model.dflash2 {
            let depth = options
                .mtp_drafts
                .clamp(1, df.config.max_drafts().min(super::model::WIDE_MAX_DRAFTS));
            let wide_ok = model.memory_limit.is_none()
                && ctx.recommended_working_set() as u64
                    >= super::model::WIDE_MIN_WORKING_SET;
            let vmax =
                if wide_ok { super::model::WIDE_MAX_DRAFTS.max(depth) } else { depth };
            (depth, vmax)
        } else {
            super::model::plan_draft_limits(
                model.mtp.is_some(),
                options.mtp_drafts,
                model.memory_limit,
                ctx.recommended_working_set() as u64,
            )
        };
        model.draft_depth = draft_depth;
        model.verify_max_drafts = verify_max_drafts;
        if let Some(limit) = model.memory_limit {
            // The weights, scratch (made here once to measure it), and any
            // non-Vulkan ANE kernel memory, then the longest context whose
            // session fits the rest: the server caps --max-seq there.
            let before = ctx.current_allocated();
            let probe = Qwen36Model::new_scratch(&model, ctx)?;
            let scratch = ctx.current_allocated().saturating_sub(before);
            drop(probe);
            let ane = model.ane_non_vulkan_bytes();
            let allocated = before + scratch + ane;
            let checkpoints = options.session_checkpoints.unwrap_or(
                crate::serve::CHECKPOINTS_PER_SESSION
                    + crate::serve::DECODE_CHECKPOINTS_PER_SESSION,
            );
            let context = model.fit_context(limit, allocated as u64, checkpoints)?;
            let ane_note = if ane > 0 {
                format!(" (including {:.2} GB ANE outside Vulkan)", ane as f64 / 1e9)
            } else {
                String::new()
            };
            eprintln!(
                "{arch}: --memory-limit-gb {:.1} ({:.1} GB) leaves {:.2} GB after {:.1} GB of weights and \
                 scratch{ane_note}: contexts of up to {context} tokens (one session of {:.2} GB with \
                 {checkpoints} snapshots); --max-seq is capped there",
                limit as f64 / (1u64 << 30) as f64,
                limit as f64 / 1e9,
                limit.saturating_sub(allocated as u64) as f64 / 1e9,
                allocated as f64 / 1e9,
                model.session_bytes(super::model::capacity_cap(context), checkpoints)
                    as f64
                    / 1e9,
            );
        }
        Ok(model)
    }

    /// The file's context, or less: what the attention kernel or the
    /// memory limit takes ([`Qwen36Model::fit_context`]).
    fn max_position_embeddings(&self) -> usize {
        self.context_cap
    }

    fn eos_token_ids(&self) -> Vec<u32> {
        vec![self.cfg.eos, self.cfg.pad]
    }

    fn vocab_size(&self) -> usize {
        self.cfg.vocab
    }

    fn new_state(&self, ctx: &MetalContext, capacity: usize) -> Result<Qwen36State> {
        Qwen36Model::new_state(self, ctx, capacity.max(4))
    }

    fn new_scratch_with_capacity(
        &self,
        ctx: &MetalContext,
        capacity_tokens: usize,
    ) -> Result<Scratch> {
        let _ = capacity_tokens;
        self.new_scratch(ctx)
    }

    fn prepare_step_inputs(
        &self,
        state: &mut Qwen36State,
        _scratch: &Scratch,
        token: u32,
    ) -> Result<()> {
        let pos = state.pos;
        <Self as rows::DeviceGraph>::note_input(state, pos, token);
        Ok(())
    }

    fn encode_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Qwen36State,
        scratch: &Scratch,
        slot_in: usize,
        slot_out: usize,
        draw: Draw<'_>,
    ) -> Result<EncodedPass<'a>> {
        ensure!(state.pos < state.capacity, "decode step past the state's capacity");
        let pass = self.begin(ctx)?;
        let token = scratch.next_token.view(slot_in, &[1])?;
        let n = self.cfg.n_layer;
        let df_aux = scratch.dflash2.as_ref().map(|dsc| (&dsc.aux_verify, 0usize, 1));
        self.encode_layers_with_aux(
            ctx,
            &pass,
            state,
            scratch,
            &token,
            1,
            Logits::Last,
            None,
            0..n,
            df_aux,
        )?;
        if let (Some(df), Some(dst), Some(dsc)) =
            (&self.dflash2, &state.dflash2, &scratch.dflash2)
        {
            df.materialize_ctx(
                ctx,
                &pass,
                dst,
                dsc,
                &dsc.aux_verify,
                1,
                crate::kernels::Arg::Const(1),
                state.pos,
                0,
                &scratch.dflash2_dequant,
            )?;
        }
        let out = scratch.next_token.view(slot_out, &[1])?;
        sample_f32(
            ctx,
            &pass,
            &scratch.logits_last,
            scratch.sampler(),
            draw.params,
            draw.step,
            &out,
        )?;
        pass.end()
    }
}

/// Caps `prefill_rows` for `--memory-limit-gb` without raising it above a
/// smaller model cap (such as H16 ANE `chunk_m = 256`).
fn limited_prefill_rows(current: usize) -> usize {
    current.min(PREFILL_ROWS_LIMITED)
}

#[cfg(test)]
#[path = "../../tests/unit/qwen36/engine.rs"]
mod tests;
