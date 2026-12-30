//! Unified, composable per-session state and snapshot substrate for
//! [`super::engine::GraphModel`].
//!
//! Instead of maintaining a separate state and snapshot struct for each model
//! backend, the graph compiler emits a flat `Vec<LayerStatePlan>` at load time.
//! [`UnifiedState`] allocates one `Vec<LayerStateSlot>` from that blueprint and
//! provides O(1) indexed buffer access alongside shared capacity growth,
//! prefix persistence, prefix copying, and batched GPU snapshot/restore across
//! linear KV caches, sliding-window rings, shared KV references, GDN
//! recurrent layers, and auxiliary per-session tensors.

use std::io::Read;

use anyhow::{Context as _, Result, bail, ensure};

use crate::engine::cache::Ring;
use crate::engine::{
    DecodeStateApi, PrefixVisitor, Segment, SnapshotApi, checkpoint, expect_layout_end,
};
use crate::kernels::attention::{
    KV_NVFP4_GROUP, KV_Q4_GROUP, KV_Q8_GROUP, KvCache, KvFormat,
};
use crate::kernels::gdn;
use crate::kernels::state_codec::{self, CachedStates};
use crate::metal::{BlitCopy, MetalContext};
use crate::tensor::{DType, Tensor};

/// Immutable per-layer state blueprint produced by the graph compiler at load
/// time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum LayerStatePlan {
    /// Append-only KV cache (`[kv_heads, capacity, head_dim]`) truncatable by
    /// position alone. Covers Qwen3.6, Glimmer global, Gemma4 global, and
    /// Inkling2 global attention layers.
    LinearKv { kv_heads: usize, head_dim: usize, format: KvFormat },
    /// Append-only row-major KV cache (`k: [capacity, k_dim]`,
    /// `v: [capacity, v_dim]` of `dtype`), matching Gemma 4 global (where
    /// `k_eq_v` layers store fewer rotated K pairs than V), Glimmer global,
    /// and Inkling 2 global Vulkan shader layouts directly with zero extra
    /// copies.
    RowMajorKv { k_dim: usize, v_dim: usize, dtype: DType },
    /// Fixed-size row-major sliding-window KV ring (`[ring_slots, kv_dim]` of
    /// `dtype`), matching Gemma 4 SWA, Glimmer SWA, and Inkling 2 SWA Vulkan
    /// shader layouts directly with zero extra copies.
    RowMajorRingKv { kv_dim: usize, dtype: DType, window: usize, ring_slots: usize },
    /// Alias referencing another layer's KV slot by index. Covers Gemma4
    /// shared KV layers.
    SharedKv { source_layer: usize },
    /// Recurrent Gated DeltaNet state and causal convolution window. Covers
    /// Qwen3.6 and Qwen4 GDN layers.
    Gdn {
        qkv_dim: usize,
        conv_kernel: usize,
        v_heads: usize,
        head_dim: usize,
        with_alt: bool,
    },
    /// One fixed per-session auxiliary GPU tensor (`[elems]` of `dtype`), such
    /// as Gemma 4 `h_last`.
    AuxTensor { elems: usize, dtype: DType, snapshot: bool },
}

impl LayerStatePlan {
    /// Incremental bytes per additional token of capacity.
    pub(crate) fn bytes_per_token(&self) -> usize {
        match *self {
            Self::LinearKv { kv_heads, head_dim, format } => {
                2 * kv_heads * format.row_bytes(head_dim)
            }
            Self::RowMajorKv { k_dim, v_dim, dtype } => (k_dim + v_dim) * dtype.size(),
            Self::RowMajorRingKv { .. }
            | Self::SharedKv { .. }
            | Self::Gdn { .. }
            | Self::AuxTensor { .. } => 0,
        }
    }

    /// Whether this layer carries state that prevents arbitrary historical
    /// reconstruction via [`UnifiedState::snapshot_at`].
    fn blocks_snapshot_at(&self) -> bool {
        match *self {
            Self::Gdn { .. } => true,
            Self::LinearKv { .. }
            | Self::RowMajorKv { .. }
            | Self::RowMajorRingKv { .. }
            | Self::SharedKv { .. }
            | Self::AuxTensor { .. } => false,
        }
    }
}

/// Alternate GDN buffers used for O(1) swap rollback after a rejected
/// speculative verify pass.
pub(crate) struct GdnAlt {
    pub(crate) state: Tensor,
    pub(crate) conv: Tensor,
    pub(crate) conv_bf16: Option<Tensor>,
}

impl GdnAlt {
    fn alloc(
        ctx: &MetalContext,
        qkv_dim: usize,
        conv_len: usize,
        v_heads: usize,
        head_dim: usize,
        has_conv_bf16: bool,
    ) -> Result<Self> {
        let conv_bf16 = if has_conv_bf16 {
            Some(Tensor::zeros(ctx, &[qkv_dim, 3], DType::BF16)?)
        } else {
            None
        };
        Ok(Self {
            state: Tensor::zeros(ctx, &[v_heads, head_dim, head_dim], DType::F32)?,
            conv: Tensor::zeros(ctx, &[qkv_dim, conv_len.max(1)], DType::F32)?,
            conv_bf16,
        })
    }

    fn bytes(&self) -> usize {
        self.state.byte_len()
            + self.conv.byte_len()
            + self.conv_bf16.as_ref().map_or(0, Tensor::byte_len)
    }
}

/// Live GPU buffers for a single layer, allocated from a [`LayerStatePlan`].
pub(crate) enum LayerStateSlot {
    /// Append-only KV cache (`[kv_heads, capacity, head_dim]`).
    LinearKv {
        k: KvCache,
        v: KvCache,
        kv_heads: usize,
        head_dim: usize,
        format: KvFormat,
    },
    /// Append-only row-major KV cache (`k: [capacity, k_dim]`,
    /// `v: [capacity, v_dim]` of `dtype`).
    RowMajorKv { k: Tensor, v: Tensor, k_dim: usize, v_dim: usize, dtype: DType },
    /// Fixed-size row-major sliding-window KV ring (`[ring_slots, kv_dim]` of
    /// `dtype`).
    RowMajorRingKv { k: Tensor, v: Tensor, window: usize, ring_slots: usize },
    /// Alias pointing to another layer's KV slot.
    SharedKv { source_layer: usize },
    /// Recurrent Gated DeltaNet state and causal convolution buffers.
    Gdn {
        state: Tensor,
        conv: Tensor,
        conv_bf16: Option<Tensor>,
        alt: Option<Box<GdnAlt>>,
        qkv_dim: usize,
        conv_len: usize,
        v_heads: usize,
        head_dim: usize,
    },
    /// Fixed per-session auxiliary GPU tensor (`[elems]` of `dtype`).
    AuxTensor { tensor: Option<Tensor>, snapshot: bool },
}

impl LayerStateSlot {
    /// Allocates one live slot from `plan` at the given initial `capacity`.
    fn allocate(
        ctx: &MetalContext,
        plan: &LayerStatePlan,
        capacity: usize,
    ) -> Result<Self> {
        Ok(match *plan {
            LayerStatePlan::LinearKv { kv_heads, head_dim, format } => Self::LinearKv {
                k: KvCache::zeros(ctx, format, kv_heads, capacity, head_dim)?,
                v: KvCache::zeros(ctx, format, kv_heads, capacity, head_dim)?,
                kv_heads,
                head_dim,
                format,
            },
            LayerStatePlan::RowMajorKv { k_dim, v_dim, dtype } => Self::RowMajorKv {
                k: Tensor::zeros(ctx, &[capacity, k_dim], dtype)?,
                v: Tensor::zeros(ctx, &[capacity, v_dim], dtype)?,
                k_dim,
                v_dim,
                dtype,
            },
            LayerStatePlan::RowMajorRingKv { kv_dim, dtype, window, ring_slots } => {
                Self::RowMajorRingKv {
                    k: Tensor::zeros(ctx, &[ring_slots, kv_dim], dtype)?,
                    v: Tensor::zeros(ctx, &[ring_slots, kv_dim], dtype)?,
                    window,
                    ring_slots,
                }
            }
            LayerStatePlan::SharedKv { source_layer } => {
                Self::SharedKv { source_layer }
            }
            LayerStatePlan::Gdn {
                qkv_dim,
                conv_kernel,
                v_heads,
                head_dim,
                with_alt,
            } => {
                let conv_len = conv_kernel.saturating_sub(1);
                let has_conv_bf16 = gdn_has_conv_bf16(head_dim, conv_kernel);
                let conv_bf16 = if has_conv_bf16 {
                    Some(Tensor::zeros(ctx, &[qkv_dim, 3], DType::BF16)?)
                } else {
                    None
                };
                let alt = if with_alt {
                    Some(Box::new(GdnAlt::alloc(
                        ctx,
                        qkv_dim,
                        conv_len,
                        v_heads,
                        head_dim,
                        has_conv_bf16,
                    )?))
                } else {
                    None
                };
                Self::Gdn {
                    state: Tensor::zeros(
                        ctx,
                        &[v_heads, head_dim, head_dim],
                        DType::F32,
                    )?,
                    conv: Tensor::zeros(ctx, &[qkv_dim, conv_len.max(1)], DType::F32)?,
                    conv_bf16,
                    alt,
                    qkv_dim,
                    conv_len,
                    v_heads,
                    head_dim,
                }
            }
            LayerStatePlan::AuxTensor { elems, dtype, snapshot } => {
                let tensor = (elems > 0)
                    .then(|| Tensor::zeros(ctx, &[elems], dtype))
                    .transpose()?;
                Self::AuxTensor { tensor, snapshot }
            }
        })
    }

    /// Total live GPU bytes owned by this slot.
    pub(crate) fn bytes(&self) -> usize {
        match self {
            Self::SharedKv { .. } => 0,
            Self::LinearKv { k, v, .. } => k.bytes() + v.bytes(),
            Self::RowMajorKv { k, v, .. } | Self::RowMajorRingKv { k, v, .. } => {
                k.byte_len() + v.byte_len()
            }
            Self::Gdn { state, conv, conv_bf16, alt, .. } => {
                state.byte_len()
                    + conv.byte_len()
                    + conv_bf16.as_ref().map_or(0, Tensor::byte_len)
                    + alt.as_ref().map_or(0, |a| a.bytes())
            }
            Self::AuxTensor { tensor, .. } => {
                tensor.as_ref().map_or(0, Tensor::byte_len)
            }
        }
    }

    /// Bytes that do not grow with sequence capacity.
    fn fixed_bytes(&self) -> usize {
        match self {
            Self::SharedKv { .. } | Self::LinearKv { .. } | Self::RowMajorKv { .. } => {
                0
            }
            Self::RowMajorRingKv { .. } | Self::Gdn { .. } | Self::AuxTensor { .. } => {
                self.bytes()
            }
        }
    }

    /// Bytes this slot holds once every growing slot has at least `rows` rows.
    /// A slot that already holds more keeps its size, as it does in
    /// [`UnifiedState::ensure_capacity`].
    fn bytes_at_capacity(&self, rows: usize) -> usize {
        let (held, row_bytes) = match self {
            Self::LinearKv { k, kv_heads, head_dim, format, .. } => {
                (k.values.shape()[1], 2 * kv_heads * format.row_bytes(*head_dim))
            }
            Self::RowMajorKv { k, k_dim, v_dim, dtype, .. } => {
                (k.shape()[0], (k_dim + v_dim) * dtype.size())
            }
            Self::RowMajorRingKv { .. }
            | Self::SharedKv { .. }
            | Self::Gdn { .. }
            | Self::AuxTensor { .. } => return self.bytes(),
        };
        held.max(rows).saturating_mul(row_bytes)
    }

    /// Whether this slot prevents arbitrary historical reconstruction via
    /// [`UnifiedState::snapshot_at`].
    fn blocks_snapshot_at(&self) -> bool {
        match self {
            Self::Gdn { .. } => true,
            Self::LinearKv { .. }
            | Self::RowMajorKv { .. }
            | Self::RowMajorRingKv { .. }
            | Self::SharedKv { .. }
            | Self::AuxTensor { .. } => false,
        }
    }

    /// Zeroes any recurrent or auxiliary state owned by this slot (GPU idle).
    fn reset_recurrent(&self) {
        match self {
            Self::Gdn { state, conv, conv_bf16, .. } => {
                state.zero_fill();
                conv.zero_fill();
                if let Some(cb) = conv_bf16 {
                    cb.zero_fill();
                }
            }
            Self::AuxTensor { tensor, .. } => {
                if let Some(t) = tensor {
                    t.zero_fill();
                }
            }
            Self::LinearKv { .. }
            | Self::RowMajorKv { .. }
            | Self::RowMajorRingKv { .. }
            | Self::SharedKv { .. } => {}
        }
    }
}

/// Compact host/GPU snapshot for a single [`LayerStateSlot`].
///
/// Only recurrent and sliding-window ring slots store payload data; linear KV,
/// shared KV, and non-snapshotted auxiliary slots are truncatable by position
/// alone.
#[derive(Clone)]
pub(crate) enum SlotSnapshot {
    /// No snapshot bytes needed (shared, non-snapshotted, or append-only
    /// slot).
    None,
    /// Chronological packed bytes for each tensor in a
    /// [`LayerStateSlot::RowMajorRingKv`] (`k`, `v`), in chronological order
    /// for `pos.min(window)` rows.
    Ring { buffers: Vec<Vec<u8>> },
    /// GPU snapshot of a [`LayerStateSlot::Gdn`] slot (uncompressed FP32
    /// recurrent state).
    Gdn { state: Tensor, conv: Tensor, conv_bf16: Option<Tensor> },
    /// GPU snapshot of a [`LayerStateSlot::Gdn`] slot whose FP32 recurrent
    /// state is packed in [`UnifiedSnapshot::gdn_codes`].
    GdnCompressed { conv: Tensor, conv_bf16: Option<Tensor> },
    /// GPU snapshot of a snapshotted [`LayerStateSlot::AuxTensor`] slot.
    AuxTensor { data: Tensor },
}

impl SlotSnapshot {
    /// Total snapshot payload size in bytes for this slot.
    pub(crate) fn bytes(&self) -> usize {
        match self {
            Self::None => 0,
            Self::Ring { buffers } => buffers.iter().map(Vec::len).sum(),
            Self::Gdn { state, conv, conv_bf16 } => {
                state.byte_len()
                    + conv.byte_len()
                    + conv_bf16.as_ref().map_or(0, Tensor::byte_len)
            }
            Self::GdnCompressed { conv, conv_bf16 } => {
                conv.byte_len() + conv_bf16.as_ref().map_or(0, Tensor::byte_len)
            }
            Self::AuxTensor { data } => data.byte_len(),
        }
    }

    fn push_layout(&self, out: &mut Vec<Segment>) {
        match self {
            Self::None => {}
            Self::Ring { buffers } => {
                for buf in buffers {
                    if !buf.is_empty() {
                        out.push(Segment::host(buf));
                    }
                }
            }
            Self::Gdn { state, conv, conv_bf16 } => {
                out.push(Segment::tensor(state));
                out.push(Segment::tensor(conv));
                if let Some(cb) = conv_bf16 {
                    out.push(Segment::tensor(cb));
                }
            }
            Self::GdnCompressed { conv, conv_bf16 } => {
                out.push(Segment::tensor(conv));
                if let Some(cb) = conv_bf16 {
                    out.push(Segment::tensor(cb));
                }
            }
            Self::AuxTensor { data } => {
                out.push(Segment::tensor(data));
            }
        }
    }
}

/// Position and per-slot recurrent/ring snapshot captured from a
/// [`UnifiedState`].
#[derive(Clone)]
pub(crate) struct UnifiedSnapshot {
    pos: usize,
    slots: Vec<SlotSnapshot>,
    /// Packed INT8 + BF16-scale GDN recurrent states when captured or read in
    /// [`CachedStates::Int8`] mode. Serialized immediately after the 8-byte
    /// position header, matching `qwen36::engine`.
    gdn_codes: Option<Tensor>,
}

impl UnifiedSnapshot {
    /// Sequence position recorded by this snapshot.
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    /// Total snapshot payload size in bytes across all slots and any packed
    /// INT8 GDN state codes.
    pub(crate) fn bytes(&self) -> usize {
        self.gdn_codes.as_ref().map_or(0, Tensor::byte_len)
            + self.slots.iter().map(SlotSnapshot::bytes).sum::<usize>()
    }

    /// Disk serialization segment layout matching
    /// [`UnifiedState::live_layout`].
    pub(crate) fn layout(&self) -> Result<Vec<Segment>> {
        let mut out = checkpoint::layout(self.pos, []);
        if let Some(codes) = &self.gdn_codes {
            out.push(Segment::tensor(codes));
        }
        for slot in &self.slots {
            slot.push_layout(&mut out);
        }
        Ok(out)
    }

    /// Packed INT8 GDN recurrent state tensor, if this snapshot was captured
    /// or read in [`CachedStates::Int8`] mode.
    #[allow(dead_code)]
    pub(crate) fn gdn_codes(&self) -> Option<&Tensor> {
        self.gdn_codes.as_ref()
    }

    /// Per-slot snapshot entries in layer order.
    #[allow(dead_code)]
    pub(crate) fn slots(&self) -> &[SlotSnapshot] {
        &self.slots
    }

    /// Snapshot entry for layer `idx`.
    #[allow(dead_code)]
    pub(crate) fn slot(&self, idx: usize) -> &SlotSnapshot {
        &self.slots[idx]
    }
}

impl SnapshotApi for UnifiedSnapshot {
    fn pos(&self) -> usize {
        self.pos
    }

    fn bytes(&self) -> usize {
        self.bytes()
    }

    fn layout(&self) -> Result<Vec<Segment>> {
        self.layout()
    }
}

/// Composable per-session state owning a flat `Vec<LayerStateSlot>` allocated
/// from a model's [`LayerStatePlan`] slice.
pub(crate) struct UnifiedState {
    pos: usize,
    capacity: usize,
    max_seq: usize,
    verified_end: usize,
    rope_delta: i64,
    supports_rope_delta: bool,
    cached_states: CachedStates,
    slots: Vec<LayerStateSlot>,
    bytes_per_token: usize,
    fixed_bytes: usize,
}

/// Target step in rows once the KV cache reaches 16K rows (`MAX_KV_GROW_STEP`).
/// Below 16K capacity doubles; between 16K and 64K it steps by 16K; above 64K
/// it grows by 25% so incremental growth stays O(N) instead of O(N^2) at very
/// long contexts while avoiding doubling all the way from 64K to 128K in one
/// jump on 16 GB machines.
pub(crate) const MAX_KV_GROW_STEP: usize = 16_384;

/// Next KV cache capacity when growing from `cur` to hold at least `tokens`
/// rows (bounded by `max_seq`). Shared between [`UnifiedState::ensure_capacity`]
/// and the reservation [`UnifiedState::ensure_capacity_accounted`] makes for it.
pub(crate) fn next_kv_capacity(cur: usize, tokens: usize, max_seq: usize) -> usize {
    if tokens <= cur {
        return cur;
    }
    let step = cur.min(MAX_KV_GROW_STEP.max(cur / 4));
    let grown = cur.saturating_add(step);
    tokens.max(grown).min(max_seq)
}

impl UnifiedState {
    /// Validates `plans` and allocates all live layer slots at `capacity`
    /// (clamped to at least `1` token, up to `max_seq`). Defaults
    /// `cached_states` to [`CachedStates::Exact`].
    pub(crate) fn new(
        ctx: &MetalContext,
        plans: &[LayerStatePlan],
        capacity: usize,
        max_seq: usize,
        supports_rope_delta: bool,
    ) -> Result<Self> {
        ensure!(max_seq > 0, "max_seq must be greater than 0");
        ensure!(
            capacity <= max_seq,
            "requested initial capacity {capacity} exceeds max_seq {max_seq}"
        );
        validate_plans(plans)?;
        let capacity = capacity.max(1);
        let mut slots = Vec::with_capacity(plans.len());
        let mut bytes_per_token = 0usize;
        let mut fixed_bytes = 0usize;
        for plan in plans {
            let slot = LayerStateSlot::allocate(ctx, plan, capacity)?;
            bytes_per_token = bytes_per_token
                .checked_add(plan.bytes_per_token())
                .context("bytes_per_token overflow")?;
            fixed_bytes = fixed_bytes
                .checked_add(slot.fixed_bytes())
                .context("fixed_bytes overflow")?;
            slots.push(slot);
        }
        Ok(Self {
            pos: 0,
            capacity,
            max_seq,
            verified_end: 0,
            rope_delta: 0,
            supports_rope_delta,
            cached_states: CachedStates::Exact,
            slots,
            bytes_per_token,
            fixed_bytes,
        })
    }

    /// Configures the snapshot storage format for GDN recurrent states.
    #[allow(dead_code)]
    pub(crate) fn set_cached_states(&mut self, mode: CachedStates) {
        self.cached_states = mode;
    }

    /// Returns the configured snapshot storage format for GDN recurrent
    /// states.
    #[allow(dead_code)]
    pub(crate) fn cached_states(&self) -> CachedStates {
        self.cached_states
    }

    /// Current sequence position.
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    /// Advances the position cursor after a committed GPU pass.
    pub(crate) fn advance(&mut self, n: usize) {
        self.pos += n;
    }

    /// Furthest provisional speculative write recorded past `self.pos`.
    pub(crate) fn verified_end(&self) -> usize {
        self.verified_end
    }

    /// Records the furthest provisional speculative write past `self.pos` so
    /// [`Self::snapshot_at`] accurately checks ring-slot retention.
    #[allow(dead_code)]
    pub(crate) fn set_verified_end(&mut self, end: usize) {
        self.verified_end = end.max(self.pos);
    }

    /// Current rotary position delta (for multimodal mRoPE models).
    #[allow(dead_code)]
    pub(crate) fn rope_delta(&self) -> i64 {
        self.rope_delta
    }

    /// Sets the rotary position delta; rejected when `supports_rope_delta` is
    /// `false` and `delta != 0`.
    pub(crate) fn set_rope_delta(&mut self, delta: i64) -> Result<()> {
        if !self.supports_rope_delta {
            ensure!(
                delta == 0,
                "this model has no image positions (rope delta {delta})"
            );
            return Ok(());
        }
        self.rope_delta = delta;
        Ok(())
    }

    /// Clamps the state cursor back to `pos`. Recurrent and sliding-window
    /// slots are not rewound; `verified_end` is kept non-decreasing because
    /// truncated ring slots still contain previously written speculative rows.
    /// Use [`Self::restore`] or [`Self::reset`] to invalidate them.
    pub(crate) fn truncate(&mut self, pos: usize) {
        self.pos = self.pos.min(pos);
    }

    /// Rewinds the state cursor back to `pos`, failing if `pos` is past the
    /// current position.
    pub(crate) fn rollback(&mut self, pos: usize) -> Result<()> {
        ensure!(pos <= self.pos, "cannot rollback from {} to {pos}", self.pos);
        self.pos = pos;
        self.verified_end = pos;
        Ok(())
    }

    /// Resets the position cursor to `0` and zeroes all recurrent and tail
    /// state tensors (GPU idle).
    pub(crate) fn reset(&mut self) -> Result<()> {
        for slot in &self.slots {
            slot.reset_recurrent();
        }
        self.pos = 0;
        self.verified_end = 0;
        self.rope_delta = 0;
        Ok(())
    }

    /// Rows every per-token cache holds at least. After a growth that failed
    /// partway some slots hold more, so this bounds positions but is not a
    /// stride: a [`LayerStateSlot::LinearKv`] head starts every
    /// `values.shape()[1]` rows of its own tensors.
    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    /// Maximum sequence length allowed for growth.
    #[allow(dead_code)]
    pub(crate) fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Incremental bytes per additional token of capacity.
    #[allow(dead_code)]
    pub(crate) fn bytes_per_token(&self) -> usize {
        self.bytes_per_token
    }

    /// Bytes that do not scale with sequence capacity (rings, recurrent
    /// states, tails, and allocated rollback alternates).
    #[allow(dead_code)]
    pub(crate) fn fixed_bytes(&self) -> usize {
        self.fixed_bytes
    }

    /// Total live GPU bytes owned by this state across all slots.
    pub(crate) fn bytes(&self) -> usize {
        self.slots.iter().map(LayerStateSlot::bytes).sum()
    }

    /// Total live GPU bytes once every growing slot holds at least `new_cap`
    /// rows. Exact also when slots differ in capacity, which a growth that
    /// failed partway leaves behind.
    pub(crate) fn planned_bytes_for_capacity(&self, new_cap: usize) -> usize {
        self.slots
            .iter()
            .map(|slot| slot.bytes_at_capacity(new_cap))
            .fold(0usize, usize::saturating_add)
    }

    /// Resolves `idx` through [`LayerStateSlot::SharedKv`] in O(1) to the
    /// backing slot.
    #[allow(dead_code)]
    pub(crate) fn resolve_slot(&self, idx: usize) -> &LayerStateSlot {
        match &self.slots[idx] {
            LayerStateSlot::SharedKv { source_layer } => &self.slots[*source_layer],
            slot => slot,
        }
    }

    /// All live layer slots in plan order.
    #[allow(dead_code)]
    pub(crate) fn slots(&self) -> &[LayerStateSlot] {
        &self.slots
    }

    /// Lazily allocates rollback swap buffers for GDN slot `idx` if absent.
    #[allow(dead_code)]
    pub(crate) fn ensure_gdn_rollback_alt(
        &mut self,
        ctx: &MetalContext,
        idx: usize,
    ) -> Result<()> {
        let slot = self
            .slots
            .get_mut(idx)
            .with_context(|| format!("layer slot index {idx} out of bounds"))?;
        let LayerStateSlot::Gdn {
            conv_bf16,
            alt,
            qkv_dim,
            conv_len,
            v_heads,
            head_dim,
            ..
        } = slot
        else {
            bail!("layer slot {idx} is not a Gdn slot");
        };
        if alt.is_some() {
            return Ok(());
        }
        let allocated = GdnAlt::alloc(
            ctx,
            *qkv_dim,
            *conv_len,
            *v_heads,
            *head_dim,
            conv_bf16.is_some(),
        )?;
        self.fixed_bytes = self
            .fixed_bytes
            .checked_add(allocated.bytes())
            .context("fixed_bytes overflow")?;
        *alt = Some(Box::new(allocated));
        Ok(())
    }

    /// Returns O(1) `(k, v)` tensor references for a [`LayerStateSlot::RowMajorKv`]
    /// or [`LayerStateSlot::RowMajorRingKv`] slot (resolving
    /// [`LayerStateSlot::SharedKv`] aliases).
    #[allow(dead_code)]
    pub(crate) fn row_major_kv(&self, idx: usize) -> Result<(&Tensor, &Tensor)> {
        let slot = self
            .slots
            .get(idx)
            .with_context(|| format!("layer slot index {idx} out of bounds"))?;
        let resolved = match slot {
            LayerStateSlot::SharedKv { source_layer } => self
                .slots
                .get(*source_layer)
                .with_context(|| {
                    format!(
                        "SharedKv slot {idx} references out-of-bounds layer {source_layer}"
                    )
                })?,
            other => other,
        };
        match resolved {
            LayerStateSlot::RowMajorKv { k, v, .. }
            | LayerStateSlot::RowMajorRingKv { k, v, .. } => Ok((k, v)),
            _ => bail!("layer slot {idx} is not a row-major KV slot"),
        }
    }

    /// Returns O(1) access to the backing GPU tensor for a
    /// [`LayerStateSlot::AuxTensor`] slot.
    #[allow(dead_code)]
    pub(crate) fn aux_tensor(&self, idx: usize) -> Result<&Tensor> {
        let slot = self
            .slots
            .get(idx)
            .with_context(|| format!("layer slot index {idx} out of bounds"))?;
        let LayerStateSlot::AuxTensor { tensor, .. } = slot else {
            bail!("layer slot {idx} is not an AuxTensor slot");
        };
        tensor
            .as_ref()
            .with_context(|| format!("layer slot {idx} AuxTensor has zero elements"))
    }

    /// Swaps GDN slot `idx` with its rollback alternate in O(1). Returns
    /// `false` if `idx` is out of bounds, is not a GDN slot, or has no
    /// rollback alternate allocated.
    #[allow(dead_code)]
    pub(crate) fn swap_gdn_alt(&mut self, idx: usize) -> bool {
        let Some(LayerStateSlot::Gdn { state, conv, conv_bf16, alt, .. }) =
            self.slots.get_mut(idx)
        else {
            return false;
        };
        let Some(alt_buf) = alt.as_mut() else {
            return false;
        };
        std::mem::swap(state, &mut alt_buf.state);
        std::mem::swap(conv, &mut alt_buf.conv);
        if let (Some(live_cb), Some(alt_cb)) =
            (conv_bf16.as_mut(), alt_buf.conv_bf16.as_mut())
        {
            std::mem::swap(live_cb, alt_cb);
        }
        true
    }

    /// Swaps GDN slot `idx` with its rollback alternate in O(1). Returns
    /// `true` if rollback buffers were allocated.
    #[allow(dead_code)]
    pub(crate) fn take_gdn_rollback_snapshot(&mut self, idx: usize) -> Result<bool> {
        let slot = self
            .slots
            .get(idx)
            .with_context(|| format!("layer slot index {idx} out of bounds"))?;
        ensure!(
            matches!(slot, LayerStateSlot::Gdn { .. }),
            "layer slot {idx} is not a Gdn slot"
        );
        Ok(self.swap_gdn_alt(idx))
    }

    /// Grows all capacity-bearing slots so at least `tokens` positions fit,
    /// replacing one layer's `(K, V)` pair at a time so peak memory stays
    /// bounded by one replacement pair instead of doubling every layer at once.
    ///
    /// On an error the state stays usable at its old [`Self::capacity`]: every
    /// slot keeps its live prefix, and the ones already replaced keep their
    /// larger pair, which a retry then skips.
    pub(crate) fn ensure_capacity(
        &mut self,
        ctx: &MetalContext,
        tokens: usize,
    ) -> Result<()> {
        if tokens <= self.capacity {
            return Ok(());
        }
        ensure!(
            tokens <= self.max_seq,
            "requested KV capacity {tokens} exceeds max_seq {}",
            self.max_seq
        );
        let new_cap = next_kv_capacity(self.capacity, tokens, self.max_seq);
        let pos = self.pos;

        for slot in &mut self.slots {
            match slot {
                LayerStateSlot::LinearKv { k, v, kv_heads, head_dim, format } => {
                    if k.values.shape()[1] < new_cap || v.values.shape()[1] < new_cap {
                        let nk = KvCache::zeros(
                            ctx, *format, *kv_heads, new_cap, *head_dim,
                        )?;
                        let nv = KvCache::zeros(
                            ctx, *format, *kv_heads, new_cap, *head_dim,
                        )?;
                        if pos > 0 {
                            let mut copies = Vec::new();
                            push_kv_prefix_copies(k, &nk, pos, &mut copies)?;
                            push_kv_prefix_copies(v, &nv, pos, &mut copies)?;
                            ctx.blit_copy(&copies)?;
                        }
                        *k = nk;
                        *v = nv;
                    }
                }
                LayerStateSlot::RowMajorKv { k, v, k_dim, v_dim, dtype } => {
                    if k.shape()[0] < new_cap || v.shape()[0] < new_cap {
                        let nk = Tensor::zeros(ctx, &[new_cap, *k_dim], *dtype)?;
                        let nv = Tensor::zeros(ctx, &[new_cap, *v_dim], *dtype)?;
                        if pos > 0 {
                            let mut copies = Vec::new();
                            push_row_prefix_copy(k, &nk, pos, &mut copies)?;
                            push_row_prefix_copy(v, &nv, pos, &mut copies)?;
                            ctx.blit_copy(&copies)?;
                        }
                        *k = nk;
                        *v = nv;
                    }
                }
                LayerStateSlot::RowMajorRingKv { .. }
                | LayerStateSlot::SharedKv { .. }
                | LayerStateSlot::Gdn { .. }
                | LayerStateSlot::AuxTensor { .. } => {}
            }
        }
        self.capacity = new_cap;
        Ok(())
    }

    /// [`Self::ensure_capacity`] for a state whose bytes a budget tracks.
    /// `report` gets the planned size before anything is allocated, then the
    /// size the slots really hold if that differs, as after a growth that
    /// failed partway. `accounted` is the size last reported.
    pub(crate) fn ensure_capacity_accounted(
        &mut self,
        ctx: &MetalContext,
        tokens: usize,
        accounted: &mut u64,
        mut report: impl FnMut(u64) -> Result<()>,
    ) -> Result<()> {
        let new_cap = next_kv_capacity(self.capacity, tokens, self.max_seq);
        // Never below what is accounted already: the budget would lend out
        // bytes this state still holds, right before it allocates more.
        let reserved =
            (self.planned_bytes_for_capacity(new_cap) as u64).max(*accounted);
        report(reserved)?;
        let grown = self.ensure_capacity(ctx, tokens);
        *accounted = self.bytes() as u64;
        let settled = if *accounted == reserved { Ok(()) } else { report(*accounted) };
        grown.and(settled)
    }

    /// Whether [`Self::snapshot_at`] can reconstruct historical states from
    /// this model's slot composition.
    pub(crate) fn can_snapshot_at(&self) -> bool {
        !self.slots.iter().any(LayerStateSlot::blocks_snapshot_at)
    }

    /// Captures a snapshot of all recurrent and sliding-window ring slots at
    /// `self.pos` using a single batched GPU blit submission for GPU tensors.
    pub(crate) fn snapshot(&self, ctx: &MetalContext) -> Result<UnifiedSnapshot> {
        self.capture_snapshot(ctx, self.pos)
    }

    /// Captures a snapshot at an earlier `pos` when all slots allow historical
    /// reconstruction and every sliding-window ring still retains `pos`.
    pub(crate) fn snapshot_at(
        &self,
        ctx: &MetalContext,
        pos: usize,
        fed_from: usize,
    ) -> Result<Option<UnifiedSnapshot>> {
        if !self.can_snapshot_at() || pos < fed_from || pos > self.pos {
            return Ok(None);
        }
        let ahead = self.verified_end.saturating_sub(self.pos);
        let all_held = self.slots.iter().all(|slot| match slot {
            LayerStateSlot::RowMajorRingKv { window, ring_slots, .. } => {
                Ring { window: *window, slots: *ring_slots }
                    .holds(self.pos, fed_from, pos, ahead)
            }
            _ => true,
        });
        if !all_held {
            return Ok(None);
        }
        self.capture_snapshot(ctx, pos).map(Some)
    }

    fn capture_snapshot(
        &self,
        ctx: &MetalContext,
        pos: usize,
    ) -> Result<UnifiedSnapshot> {
        let mut snap_slots = Vec::with_capacity(self.slots.len());
        let mut gpu_pairs: Vec<(&Tensor, usize)> = Vec::new();
        let mut gpu_dsts: Vec<Tensor> = Vec::new();
        let use_int8 = self.cached_states == CachedStates::Int8;
        let mut gdn_state_refs: Vec<&Tensor> = Vec::new();
        let mut gdn_dims: Vec<(usize, usize)> = Vec::new();

        for slot in &self.slots {
            match slot {
                LayerStateSlot::RowMajorRingKv { k, v, window, ring_slots } => {
                    let buffers =
                        pack_row_major_ring_kv(k, v, *window, *ring_slots, pos);
                    snap_slots.push(SlotSnapshot::Ring { buffers });
                }
                LayerStateSlot::Gdn {
                    state,
                    conv,
                    conv_bf16,
                    v_heads,
                    head_dim,
                    ..
                } => {
                    let c_dst = Tensor::uninit(ctx, conv.shape(), conv.dtype())?;
                    let c_idx = gpu_dsts.len();
                    gpu_dsts.push(c_dst.clone());
                    gpu_pairs.push((conv, c_idx));
                    let cb_dst = if let Some(cb) = conv_bf16 {
                        let dst = Tensor::uninit(ctx, cb.shape(), cb.dtype())?;
                        let idx = gpu_dsts.len();
                        gpu_dsts.push(dst.clone());
                        gpu_pairs.push((cb, idx));
                        Some(dst)
                    } else {
                        None
                    };
                    if use_int8 {
                        let rows = v_heads
                            .checked_mul(*head_dim)
                            .context("GDN state codec rows overflow")?;
                        gdn_dims.push((rows, *head_dim));
                        gdn_state_refs.push(state);
                        snap_slots.push(SlotSnapshot::GdnCompressed {
                            conv: c_dst,
                            conv_bf16: cb_dst,
                        });
                    } else {
                        let s_dst = Tensor::uninit(ctx, state.shape(), state.dtype())?;
                        let s_idx = gpu_dsts.len();
                        gpu_dsts.push(s_dst.clone());
                        gpu_pairs.push((state, s_idx));
                        snap_slots.push(SlotSnapshot::Gdn {
                            state: s_dst,
                            conv: c_dst,
                            conv_bf16: cb_dst,
                        });
                    }
                }
                LayerStateSlot::AuxTensor { tensor: Some(t), snapshot: true } => {
                    let dst = Tensor::uninit(ctx, t.shape(), t.dtype())?;
                    let idx = gpu_dsts.len();
                    gpu_dsts.push(dst.clone());
                    gpu_pairs.push((t, idx));
                    snap_slots.push(SlotSnapshot::AuxTensor { data: dst });
                }
                LayerStateSlot::LinearKv { .. }
                | LayerStateSlot::RowMajorKv { .. }
                | LayerStateSlot::SharedKv { .. }
                | LayerStateSlot::AuxTensor { snapshot: false, .. }
                | LayerStateSlot::AuxTensor { tensor: None, .. } => {
                    snap_slots.push(SlotSnapshot::None);
                }
            }
        }

        let gdn_codes = if use_int8 {
            if let Some((layers, rows, cols)) = uniform_gdn_codec_shape(gdn_dims)? {
                let state_bytes = checked_f32_bytes(rows, cols)?;
                for state in &gdn_state_refs {
                    ensure!(
                        state.dtype() == DType::F32 && state.byte_len() == state_bytes,
                        "GDN state codec expects FP32 state of {state_bytes} bytes, got {:?} {} bytes",
                        state.dtype(),
                        state.byte_len()
                    );
                }
                let layer_bytes = checked_codec_layer_bytes(rows, cols)?;
                let total = layers
                    .checked_mul(layer_bytes)
                    .context("GDN state codec snapshot size overflow")?;
                let codes = Tensor::uninit(ctx, &[total], DType::I8)?;
                state_codec::quantize_f32_ptrs(
                    ctx,
                    &gdn_state_refs,
                    &codes,
                    rows,
                    cols,
                )?;
                Some(codes)
            } else {
                None
            }
        } else {
            None
        };

        if !gpu_pairs.is_empty() {
            let copies: Vec<BlitCopy<'_>> = gpu_pairs
                .into_iter()
                .map(|(src, dst_idx)| BlitCopy {
                    src,
                    src_offset: 0,
                    dst: &gpu_dsts[dst_idx],
                    dst_offset: 0,
                    len: src.byte_len(),
                })
                .collect();
            ctx.blit_copy(&copies)?;
        }

        Ok(UnifiedSnapshot { pos, slots: snap_slots, gdn_codes })
    }

    /// Restores all recurrent and sliding-window ring slots and the position
    /// cursor from `snapshot`, validating every slot before mutating live
    /// state.
    pub(crate) fn restore(
        &mut self,
        ctx: &MetalContext,
        snapshot: &UnifiedSnapshot,
    ) -> Result<()> {
        ensure!(
            snapshot.pos <= self.capacity,
            "snapshot pos {} exceeds state capacity {}",
            snapshot.pos,
            self.capacity
        );
        ensure!(
            snapshot.slots.len() == self.slots.len(),
            "snapshot slot count {} != state slot count {}",
            snapshot.slots.len(),
            self.slots.len()
        );

        let mut copies: Vec<BlitCopy<'_>> = Vec::new();
        let mut ring_restores: Vec<(usize, &[Vec<u8>])> = Vec::new();
        let has_gdn_codes = snapshot.gdn_codes.is_some();
        let mut gdn_state_refs: Vec<&Tensor> = Vec::new();
        let mut gdn_dims: Vec<(usize, usize)> = Vec::new();

        for (idx, (dst, src)) in self.slots.iter().zip(&snapshot.slots).enumerate() {
            match (dst, src) {
                (
                    LayerStateSlot::RowMajorRingKv { k, v, window, .. },
                    SlotSnapshot::Ring { buffers },
                ) => {
                    validate_row_major_ring_kv_buffers(
                        k,
                        v,
                        *window,
                        snapshot.pos,
                        buffers,
                    )?;
                    ring_restores.push((idx, buffers.as_slice()));
                }
                (
                    LayerStateSlot::Gdn { state: ds, conv: dc, conv_bf16: dcb, .. },
                    SlotSnapshot::Gdn { state: ss, conv: sc, conv_bf16: scb },
                ) => {
                    ensure!(
                        !has_gdn_codes,
                        "slot {idx} uncompressed GDN snapshot conflicts with gdn_codes buffer"
                    );
                    ensure!(
                        ss.byte_len() == ds.byte_len(),
                        "slot {idx} GDN state len {} != expected {}",
                        ss.byte_len(),
                        ds.byte_len()
                    );
                    ensure!(
                        sc.byte_len() == dc.byte_len(),
                        "slot {idx} GDN conv len {} != expected {}",
                        sc.byte_len(),
                        dc.byte_len()
                    );
                    copies.push(full_blit(ss, ds));
                    copies.push(full_blit(sc, dc));
                    match (dcb, scb) {
                        (Some(dst_cb), Some(src_cb)) => {
                            ensure!(
                                src_cb.byte_len() == dst_cb.byte_len(),
                                "slot {idx} GDN conv_bf16 len {} != expected {}",
                                src_cb.byte_len(),
                                dst_cb.byte_len()
                            );
                            copies.push(full_blit(src_cb, dst_cb));
                        }
                        (None, None) => {}
                        _ => bail!("slot {idx} GDN conv_bf16 presence mismatch"),
                    }
                }
                (
                    LayerStateSlot::Gdn {
                        state: ds,
                        conv: dc,
                        conv_bf16: dcb,
                        v_heads,
                        head_dim,
                        ..
                    },
                    SlotSnapshot::GdnCompressed { conv: sc, conv_bf16: scb },
                ) => {
                    ensure!(
                        has_gdn_codes,
                        "slot {idx} compressed GDN snapshot missing gdn_codes buffer"
                    );
                    ensure!(
                        sc.byte_len() == dc.byte_len(),
                        "slot {idx} GDN conv len {} != expected {}",
                        sc.byte_len(),
                        dc.byte_len()
                    );
                    copies.push(full_blit(sc, dc));
                    match (dcb, scb) {
                        (Some(dst_cb), Some(src_cb)) => {
                            ensure!(
                                src_cb.byte_len() == dst_cb.byte_len(),
                                "slot {idx} GDN conv_bf16 len {} != expected {}",
                                src_cb.byte_len(),
                                dst_cb.byte_len()
                            );
                            copies.push(full_blit(src_cb, dst_cb));
                        }
                        (None, None) => {}
                        _ => bail!("slot {idx} GDN conv_bf16 presence mismatch"),
                    }
                    let rows = v_heads
                        .checked_mul(*head_dim)
                        .context("GDN state codec rows overflow")?;
                    gdn_dims.push((rows, *head_dim));
                    gdn_state_refs.push(ds);
                }
                (
                    LayerStateSlot::AuxTensor { tensor: Some(dt), snapshot: true },
                    SlotSnapshot::AuxTensor { data: st },
                ) => {
                    ensure!(
                        st.byte_len() == dt.byte_len(),
                        "slot {idx} AuxTensor len {} != expected {}",
                        st.byte_len(),
                        dt.byte_len()
                    );
                    copies.push(full_blit(st, dt));
                }
                (
                    LayerStateSlot::LinearKv { .. }
                    | LayerStateSlot::RowMajorKv { .. }
                    | LayerStateSlot::SharedKv { .. }
                    | LayerStateSlot::AuxTensor { snapshot: false, .. }
                    | LayerStateSlot::AuxTensor { tensor: None, .. },
                    SlotSnapshot::None,
                ) => {}
                _ => bail!("snapshot slot {idx} kind does not match live state"),
            }
        }

        let pending_dequant = if let Some(codes) = &snapshot.gdn_codes {
            let Some((layers, rows, cols)) = uniform_gdn_codec_shape(gdn_dims)? else {
                bail!(
                    "snapshot carries gdn_codes but state has no compressed GDN slots"
                );
            };
            let state_bytes = checked_f32_bytes(rows, cols)?;
            for state in &gdn_state_refs {
                ensure!(
                    state.dtype() == DType::F32 && state.byte_len() == state_bytes,
                    "GDN state codec expects FP32 state of {state_bytes} bytes, got {:?} {} bytes",
                    state.dtype(),
                    state.byte_len()
                );
            }
            let expected = layers
                .checked_mul(checked_codec_layer_bytes(rows, cols)?)
                .context("GDN state codec snapshot size overflow")?;
            ensure!(
                codes.dtype() == DType::I8 && codes.byte_len() == expected,
                "GDN state codec buffer mismatch: {:?} {} bytes != expected I8 {expected} bytes",
                codes.dtype(),
                codes.byte_len()
            );
            Some((codes, rows, cols))
        } else {
            None
        };

        if !copies.is_empty() {
            ctx.blit_copy(&copies)?;
        }
        if let Some((codes, rows, cols)) = pending_dequant {
            state_codec::dequantize_f32_ptrs(ctx, codes, &gdn_state_refs, rows, cols)?;
        }
        for (idx, buffers) in ring_restores {
            match &self.slots[idx] {
                LayerStateSlot::RowMajorRingKv { k, v, window, ring_slots } => {
                    unpack_row_major_ring_kv(
                        k,
                        v,
                        *window,
                        *ring_slots,
                        snapshot.pos,
                        buffers,
                    );
                }
                _ => unreachable!("validated ring slot"),
            }
        }
        self.pos = snapshot.pos;
        self.verified_end = snapshot.pos;
        Ok(())
    }

    /// Visits all append-only per-token cache rows in persistence order for
    /// disk session tier reads and writes.
    pub(crate) fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        ensure!(
            written <= self.max_seq,
            "prefix written len {written} exceeds max_seq {}",
            self.max_seq
        );
        ensure!(tokens <= written, "prefix tokens {tokens} exceeds written {written}");
        let skip = written - tokens;
        for (idx, slot) in self.slots.iter().enumerate() {
            match slot {
                LayerStateSlot::LinearKv { k, v, .. } => {
                    visit_kv_cache(k, tokens, skip, visitor, idx)?;
                    visit_kv_cache(v, tokens, skip, visitor, idx)?;
                }
                LayerStateSlot::RowMajorKv { k, v, k_dim, v_dim, .. } => {
                    ensure!(
                        tokens <= k.shape()[0] && tokens <= v.shape()[0],
                        "slot {idx} RowMajorKv prefix {tokens} past capacity (k={}, v={})",
                        k.shape()[0],
                        v.shape()[0]
                    );
                    visitor.rows(k, 0, tokens, skip, *k_dim)?;
                    visitor.rows(v, 0, tokens, skip, *v_dim)?;
                }
                LayerStateSlot::RowMajorRingKv { .. }
                | LayerStateSlot::SharedKv { .. }
                | LayerStateSlot::Gdn { .. }
                | LayerStateSlot::AuxTensor { .. } => {}
            }
        }
        Ok(())
    }

    /// Disk serialization layout of the live recurrent and sliding-window ring
    /// state, matching [`UnifiedSnapshot::layout`] byte-for-byte.
    pub(crate) fn live_layout(&self) -> Result<Vec<Segment>> {
        let mut out = checkpoint::layout(self.pos, []);
        let use_int8 = self.cached_states == CachedStates::Int8;
        if use_int8 {
            let mut gdn_dims = Vec::new();
            let mut gdn_states = Vec::new();
            for slot in &self.slots {
                if let LayerStateSlot::Gdn { state, v_heads, head_dim, .. } = slot {
                    let rows = v_heads
                        .checked_mul(*head_dim)
                        .context("GDN state codec rows overflow")?;
                    gdn_dims.push((rows, *head_dim));
                    gdn_states.push((state, rows, *head_dim));
                }
            }
            if let Some((_layers, _rows, _cols)) = uniform_gdn_codec_shape(gdn_dims)? {
                let mut encoded_codes = Vec::new();
                for (state, rows, cols) in gdn_states {
                    let state_bytes = checked_f32_bytes(rows, cols)?;
                    ensure!(
                        state.dtype() == DType::F32 && state.byte_len() == state_bytes,
                        "GDN state codec expects FP32 state of {state_bytes} bytes, got {:?} {} bytes",
                        state.dtype(),
                        state.byte_len()
                    );
                    encoded_codes.extend_from_slice(
                        &state_codec::quantize_f32_bytes_to_codec_bytes(
                            state.raw_bytes(),
                            rows,
                            cols,
                        )?,
                    );
                }
                out.push(Segment::Bytes(encoded_codes));
            }
        }
        for slot in &self.slots {
            match slot {
                LayerStateSlot::RowMajorRingKv { k, v, window, ring_slots } => {
                    let ring = Ring { window: *window, slots: *ring_slots };
                    for store in [k, v] {
                        let [slots, width] = *store.shape() else {
                            bail!(
                                "invalid RowMajorRingKv tensor shape {:?}",
                                store.shape()
                            );
                        };
                        ensure!(
                            slots == *ring_slots,
                            "RowMajorRingKv tensor slots {slots} != expected {ring_slots}"
                        );
                        let row_bytes = width * store.dtype().size();
                        let raw = store.contents();
                        for (start, count) in ring.runs(self.pos) {
                            let lo = start * row_bytes;
                            let hi = lo + count * row_bytes;
                            out.push(Segment::host(&raw[lo..hi]));
                        }
                    }
                }
                LayerStateSlot::Gdn { state, conv, conv_bf16, .. } => {
                    if !use_int8 {
                        out.push(Segment::tensor(state));
                    }
                    out.push(Segment::tensor(conv));
                    if let Some(cb) = conv_bf16 {
                        out.push(Segment::tensor(cb));
                    }
                }
                LayerStateSlot::AuxTensor { tensor: Some(t), snapshot: true } => {
                    out.push(Segment::tensor(t));
                }
                LayerStateSlot::LinearKv { .. }
                | LayerStateSlot::RowMajorKv { .. }
                | LayerStateSlot::SharedKv { .. }
                | LayerStateSlot::AuxTensor { snapshot: false, .. }
                | LayerStateSlot::AuxTensor { tensor: None, .. } => {}
            }
        }
        Ok(out)
    }

    /// Copies the first `tokens` rows of every append-only per-token cache
    /// from `from` into `self` in a single batched GPU blit. When
    /// `tokens == from.pos`, recurrent slots are copied as well so full-state
    /// forks remain exact even without a follow-up [`Self::restore`].
    ///
    /// Per [`DecodeStateApi::copy_prefix_from`], callers follow up with
    /// [`Self::restore`] to update recurrent state (for partial prefixes) and
    /// `self.pos`.
    pub(crate) fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        ensure!(tokens <= from.pos, "prefix of {tokens} from a state at {}", from.pos);
        ensure!(
            self.slots.len() == from.slots.len(),
            "state slot count {} != source {}",
            self.slots.len(),
            from.slots.len()
        );
        self.ensure_capacity(ctx, tokens)?;

        let copy_recurrent = tokens == from.pos;
        let mut copies: Vec<BlitCopy<'_>> = Vec::new();
        for (idx, (dst, src)) in self.slots.iter().zip(&from.slots).enumerate() {
            match (dst, src) {
                (
                    LayerStateSlot::LinearKv { k: dk, v: dv, .. },
                    LayerStateSlot::LinearKv { k: sk, v: sv, .. },
                ) => {
                    push_kv_prefix_copies(sk, dk, tokens, &mut copies)?;
                    push_kv_prefix_copies(sv, dv, tokens, &mut copies)?;
                }
                (
                    LayerStateSlot::RowMajorKv { k: dk, v: dv, .. },
                    LayerStateSlot::RowMajorKv { k: sk, v: sv, .. },
                ) => {
                    push_row_prefix_copy(sk, dk, tokens, &mut copies)?;
                    push_row_prefix_copy(sv, dv, tokens, &mut copies)?;
                }
                (
                    LayerStateSlot::RowMajorRingKv {
                        k: dk,
                        v: dv,
                        window: d_w,
                        ring_slots: d_rs,
                        ..
                    },
                    LayerStateSlot::RowMajorRingKv {
                        k: sk,
                        v: sv,
                        window: s_w,
                        ring_slots: s_rs,
                        ..
                    },
                ) => {
                    ensure!(
                        d_w == s_w
                            && d_rs == s_rs
                            && sk.shape() == dk.shape()
                            && sk.dtype() == dk.dtype()
                            && sv.shape() == dv.shape()
                            && sv.dtype() == dv.dtype(),
                        "slot {idx} RowMajorRingKv geometry mismatch"
                    );
                    let ring = Ring { window: *s_w, slots: *s_rs };
                    if tokens > 0
                        && (copy_recurrent || ring.holds(from.pos, 0, tokens, 0))
                    {
                        let row_bytes = sk.shape()[1] * sk.dtype().size();
                        for (start, count) in ring.runs(tokens) {
                            let offset = start * row_bytes;
                            let len = count * row_bytes;
                            copies.push(BlitCopy {
                                src: sk,
                                src_offset: offset,
                                dst: dk,
                                dst_offset: offset,
                                len,
                            });
                            copies.push(BlitCopy {
                                src: sv,
                                src_offset: offset,
                                dst: dv,
                                dst_offset: offset,
                                len,
                            });
                        }
                    }
                }
                (
                    LayerStateSlot::Gdn { state: ds, conv: dc, conv_bf16: dcb, .. },
                    LayerStateSlot::Gdn { state: ss, conv: sc, conv_bf16: scb, .. },
                ) => {
                    if copy_recurrent {
                        ensure!(
                            ss.byte_len() == ds.byte_len()
                                && sc.byte_len() == dc.byte_len(),
                            "slot {idx} GDN size mismatch"
                        );
                        copies.push(full_blit(ss, ds));
                        copies.push(full_blit(sc, dc));
                        copy_optional_full(
                            idx,
                            scb.as_ref(),
                            dcb.as_ref(),
                            &mut copies,
                        )?;
                    }
                }
                (
                    LayerStateSlot::AuxTensor { tensor: dt, snapshot: d_snap },
                    LayerStateSlot::AuxTensor { tensor: st, snapshot: s_snap },
                ) => {
                    ensure!(
                        d_snap == s_snap,
                        "slot {idx} AuxTensor snapshot flag mismatch"
                    );
                    if copy_recurrent && *d_snap {
                        copy_optional_full(idx, st.as_ref(), dt.as_ref(), &mut copies)?;
                    }
                }
                (LayerStateSlot::SharedKv { .. }, LayerStateSlot::SharedKv { .. }) => {}
                _ => bail!("copy_prefix_from slot {idx} kind mismatch"),
            }
        }
        ctx.blit_copy(&copies)
    }

    /// Reads a serialized [`UnifiedSnapshot`] from `r` according to `plans`
    /// in [`CachedStates::Exact`] mode.
    pub(crate) fn read_snapshot(
        ctx: &MetalContext,
        plans: &[LayerStatePlan],
        max_seq: usize,
        r: &mut dyn Read,
    ) -> Result<UnifiedSnapshot> {
        Self::read_snapshot_with_mode(ctx, plans, max_seq, CachedStates::Exact, r)
    }

    /// Reads a serialized [`UnifiedSnapshot`] from `r` according to `plans`
    /// and `cached_states`.
    #[allow(dead_code)]
    pub(crate) fn read_snapshot_with_mode(
        ctx: &MetalContext,
        plans: &[LayerStatePlan],
        max_seq: usize,
        cached_states: CachedStates,
        r: &mut dyn Read,
    ) -> Result<UnifiedSnapshot> {
        let snapshot = Self::read_snapshot_head(ctx, plans, max_seq, cached_states, r)?;
        expect_layout_end(r, "snapshot")?;
        Ok(snapshot)
    }

    /// [`Self::read_snapshot_with_mode`] for a file that goes on after the
    /// snapshot. Leaves `r` there.
    pub(crate) fn read_snapshot_head(
        ctx: &MetalContext,
        plans: &[LayerStatePlan],
        max_seq: usize,
        cached_states: CachedStates,
        r: &mut dyn Read,
    ) -> Result<UnifiedSnapshot> {
        validate_plans(plans)?;
        let pos = checkpoint::read_position(r, max_seq)?;
        let use_int8 = cached_states == CachedStates::Int8;
        let gdn_codes = if use_int8 {
            let mut gdn_dims = Vec::new();
            for plan in plans {
                if let LayerStatePlan::Gdn { v_heads, head_dim, .. } = *plan {
                    let rows = v_heads
                        .checked_mul(head_dim)
                        .context("GDN state codec rows overflow")?;
                    gdn_dims.push((rows, head_dim));
                }
            }
            if let Some((layers, rows, cols)) = uniform_gdn_codec_shape(gdn_dims)? {
                let total = layers
                    .checked_mul(checked_codec_layer_bytes(rows, cols)?)
                    .context("GDN state codec snapshot size overflow")?;
                let codes = Tensor::uninit(ctx, &[total], DType::I8)?;
                if total > 0 {
                    codes.fill_from(r)?;
                }
                Some(codes)
            } else {
                None
            }
        } else {
            None
        };
        let mut slots = Vec::with_capacity(plans.len());
        for (idx, plan) in plans.iter().enumerate() {
            let snap = match *plan {
                LayerStatePlan::LinearKv { .. }
                | LayerStatePlan::RowMajorKv { .. }
                | LayerStatePlan::SharedKv { .. } => SlotSnapshot::None,
                LayerStatePlan::RowMajorRingKv { kv_dim, dtype, window, .. } => {
                    let rows = pos.min(window);
                    let len = rows
                        .checked_mul(kv_dim)
                        .and_then(|n| n.checked_mul(dtype.size()))
                        .with_context(|| {
                            format!("slot {idx} RowMajorRingKv snapshot size overflow")
                        })?;
                    let mut buffers = Vec::with_capacity(2);
                    for _ in 0..2 {
                        let mut buf = vec![0u8; len];
                        if len > 0 {
                            r.read_exact(&mut buf)?;
                        }
                        buffers.push(buf);
                    }
                    SlotSnapshot::Ring { buffers }
                }
                LayerStatePlan::Gdn {
                    qkv_dim, conv_kernel, v_heads, head_dim, ..
                } => {
                    let state_elems = v_heads
                        .checked_mul(head_dim)
                        .and_then(|n| n.checked_mul(head_dim))
                        .with_context(|| {
                            format!("slot {idx} GDN state size overflow")
                        })?;
                    let conv_elems = qkv_dim
                        .checked_mul(conv_kernel.saturating_sub(1).max(1))
                        .with_context(|| {
                            format!("slot {idx} GDN conv size overflow")
                        })?;
                    if use_int8 {
                        let conv =
                            checkpoint::read_tensor(ctx, r, conv_elems, DType::F32)?;
                        let conv_bf16 = if gdn_has_conv_bf16(head_dim, conv_kernel) {
                            let elems = qkv_dim.checked_mul(3).with_context(|| {
                                format!("slot {idx} GDN conv_bf16 size overflow")
                            })?;
                            Some(checkpoint::read_tensor(ctx, r, elems, DType::BF16)?)
                        } else {
                            None
                        };
                        SlotSnapshot::GdnCompressed { conv, conv_bf16 }
                    } else {
                        let state =
                            checkpoint::read_tensor(ctx, r, state_elems, DType::F32)?;
                        let conv =
                            checkpoint::read_tensor(ctx, r, conv_elems, DType::F32)?;
                        let conv_bf16 = if gdn_has_conv_bf16(head_dim, conv_kernel) {
                            let elems = qkv_dim.checked_mul(3).with_context(|| {
                                format!("slot {idx} GDN conv_bf16 size overflow")
                            })?;
                            Some(checkpoint::read_tensor(ctx, r, elems, DType::BF16)?)
                        } else {
                            None
                        };
                        SlotSnapshot::Gdn { state, conv, conv_bf16 }
                    }
                }
                LayerStatePlan::AuxTensor { elems, dtype, snapshot } => {
                    if snapshot && elems > 0 {
                        let data = checkpoint::read_tensor(ctx, r, elems, dtype)?;
                        SlotSnapshot::AuxTensor { data }
                    } else {
                        SlotSnapshot::None
                    }
                }
            };
            slots.push(snap);
        }
        Ok(UnifiedSnapshot { pos, slots, gdn_codes })
    }

    /// Whether a plan slice permits historical snapshots via
    /// [`Self::snapshot_at`].
    #[allow(dead_code)]
    pub(crate) fn plans_allow_snapshot_at(plans: &[LayerStatePlan]) -> bool {
        !plans.iter().any(LayerStatePlan::blocks_snapshot_at)
    }
}

impl DecodeStateApi for UnifiedState {
    type Snapshot = UnifiedSnapshot;

    fn pos(&self) -> usize {
        self.pos
    }

    fn advance(&mut self, n: usize) {
        self.advance(n);
    }

    fn set_rope_delta(&mut self, delta: i64) -> Result<()> {
        self.set_rope_delta(delta)
    }

    fn reset(&mut self) -> Result<()> {
        self.reset()
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn ensure_capacity(&mut self, ctx: &MetalContext, tokens: usize) -> Result<()> {
        self.ensure_capacity(ctx, tokens)
    }

    fn bytes(&self) -> usize {
        self.bytes()
    }

    fn snapshot(&self, ctx: &MetalContext) -> Result<Self::Snapshot> {
        self.snapshot(ctx)
    }

    fn snapshot_at(
        &self,
        ctx: &MetalContext,
        pos: usize,
        fed_from: usize,
    ) -> Result<Option<Self::Snapshot>> {
        self.snapshot_at(ctx, pos, fed_from)
    }

    fn can_snapshot_at(&self) -> bool {
        self.can_snapshot_at()
    }

    fn restore(&mut self, ctx: &MetalContext, snapshot: &Self::Snapshot) -> Result<()> {
        self.restore(ctx, snapshot)
    }

    fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        self.copy_prefix_from(ctx, from, tokens)
    }

    fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        self.visit_prefix(tokens, written, visitor)
    }

    fn live_layout(&self) -> Result<Vec<Segment>> {
        self.live_layout()
    }
}

fn gdn_has_conv_bf16(head_dim: usize, conv_kernel: usize) -> bool {
    head_dim == gdn::GDN_HEAD_DIM && conv_kernel == 4
}

fn uniform_gdn_codec_shape(
    dims: impl IntoIterator<Item = (usize, usize)>,
) -> Result<Option<(usize, usize, usize)>> {
    let mut count = 0usize;
    let mut shape: Option<(usize, usize)> = None;
    for (rows, cols) in dims {
        ensure!(
            rows > 0 && cols > 0 && cols.is_multiple_of(state_codec::STATE_CODEC_BLOCK),
            "GDN state codec requires non-zero rows and columns divisible by {}, got {rows}x{cols}",
            state_codec::STATE_CODEC_BLOCK
        );
        match shape {
            None => shape = Some((rows, cols)),
            Some(prev) => ensure!(
                prev == (rows, cols),
                "GDN state codec requires uniform layer shapes, got {prev:?} and ({rows}, {cols})"
            ),
        }
        count += 1;
    }
    Ok(shape.map(|(rows, cols)| (count, rows, cols)))
}

fn checked_f32_bytes(rows: usize, cols: usize) -> Result<usize> {
    rows.checked_mul(cols)
        .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
        .context("GDN state byte size overflow")
}

fn checked_codec_layer_bytes(rows: usize, cols: usize) -> Result<usize> {
    let codes = rows.checked_mul(cols).context("GDN state codec codes overflow")?;
    let scales = (cols / state_codec::STATE_CODEC_BLOCK)
        .checked_mul(2)
        .and_then(|b| b.checked_mul(rows))
        .context("GDN state codec scales overflow")?;
    codes.checked_add(scales).context("GDN state codec layer bytes overflow")
}

fn kv_format_row_bytes(format: KvFormat, head_dim: usize) -> Result<Vec<usize>> {
    match format {
        KvFormat::Bf16 => Ok(vec![head_dim * DType::BF16.size()]),
        KvFormat::Q8 => {
            ensure!(
                head_dim.is_multiple_of(KV_Q8_GROUP),
                "q8 KV cache requires head_dim divisible by {KV_Q8_GROUP}, got {head_dim}"
            );
            Ok(vec![
                head_dim * DType::I8.size(),
                (head_dim / KV_Q8_GROUP) * DType::F16.size(),
            ])
        }
        KvFormat::Q4 => {
            ensure!(
                head_dim.is_multiple_of(KV_Q4_GROUP),
                "q4 KV cache requires head_dim divisible by {KV_Q4_GROUP}, got {head_dim}"
            );
            Ok(vec![
                (head_dim / 2) * DType::I8.size(),
                2 * (head_dim / KV_Q4_GROUP) * DType::F16.size(),
            ])
        }
        KvFormat::Nvfp4 => {
            ensure!(
                head_dim.is_multiple_of(KV_NVFP4_GROUP),
                "nvfp4 KV cache requires head_dim divisible by {KV_NVFP4_GROUP}, got {head_dim}"
            );
            Ok(vec![
                (head_dim / 2) * DType::I8.size(),
                (head_dim / KV_NVFP4_GROUP) * DType::I8.size(),
            ])
        }
        KvFormat::Nvfp4H => bail!("nvfp4h K/V caches are for Qwen4 only"),
    }
}

fn validate_plans(plans: &[LayerStatePlan]) -> Result<()> {
    for (idx, plan) in plans.iter().enumerate() {
        match *plan {
            LayerStatePlan::LinearKv { kv_heads, head_dim, format } => {
                ensure!(
                    kv_heads > 0 && head_dim > 0,
                    "slot {idx} LinearKv requires non-zero kv_heads and head_dim"
                );
                let _ = kv_format_row_bytes(format, head_dim)?;
            }
            LayerStatePlan::RowMajorKv { k_dim, v_dim, .. } => {
                ensure!(
                    k_dim > 0 && v_dim > 0,
                    "slot {idx} RowMajorKv requires non-zero k_dim and v_dim"
                );
            }
            LayerStatePlan::RowMajorRingKv { kv_dim, window, ring_slots, .. } => {
                ensure!(
                    kv_dim > 0,
                    "slot {idx} RowMajorRingKv requires non-zero kv_dim"
                );
                ensure!(
                    window > 0 && ring_slots >= window,
                    "slot {idx} RowMajorRingKv requires ring_slots ({ring_slots}) >= window ({window}) > 0"
                );
            }
            LayerStatePlan::SharedKv { source_layer } => {
                ensure!(
                    source_layer < plans.len(),
                    "slot {idx} SharedKv references out-of-bounds layer {source_layer}"
                );
                ensure!(
                    source_layer != idx,
                    "slot {idx} SharedKv cannot reference itself"
                );
                ensure!(
                    !matches!(plans[source_layer], LayerStatePlan::SharedKv { .. }),
                    "slot {idx} SharedKv cannot chain to another SharedKv slot ({source_layer})"
                );
            }
            LayerStatePlan::Gdn { qkv_dim, v_heads, head_dim, .. } => {
                ensure!(
                    qkv_dim > 0 && v_heads > 0 && head_dim > 0,
                    "slot {idx} Gdn requires non-zero qkv_dim, v_heads, and head_dim"
                );
            }
            LayerStatePlan::AuxTensor { .. } => {}
        }
    }
    Ok(())
}

fn full_blit<'t>(src: &'t Tensor, dst: &'t Tensor) -> BlitCopy<'t> {
    BlitCopy { src, src_offset: 0, dst, dst_offset: 0, len: src.byte_len() }
}

fn copy_optional_full<'t>(
    slot_idx: usize,
    src: Option<&'t Tensor>,
    dst: Option<&'t Tensor>,
    copies: &mut Vec<BlitCopy<'t>>,
) -> Result<()> {
    match (src, dst) {
        (Some(s), Some(d)) => {
            ensure!(
                s.byte_len() == d.byte_len(),
                "slot {slot_idx} tensor size mismatch ({} != {})",
                s.byte_len(),
                d.byte_len()
            );
            copies.push(full_blit(s, d));
            Ok(())
        }
        (None, None) => Ok(()),
        _ => bail!("slot {slot_idx} optional tensor presence mismatch"),
    }
}

fn push_kv_prefix_copies<'t>(
    src: &'t KvCache,
    dst: &'t KvCache,
    tokens: usize,
    copies: &mut Vec<BlitCopy<'t>>,
) -> Result<()> {
    ensure!(
        src.scales.is_some() == dst.scales.is_some(),
        "KV cache scale presence mismatch"
    );
    for (s_t, d_t) in src.tensors().zip(dst.tensors()) {
        let [s_heads, s_cap, s_width] = *s_t.shape() else {
            bail!("invalid source KV tensor shape {:?}", s_t.shape());
        };
        let [d_heads, d_cap, d_width] = *d_t.shape() else {
            bail!("invalid destination KV tensor shape {:?}", d_t.shape());
        };
        ensure!(
            s_t.dtype() == d_t.dtype() && s_heads == d_heads && s_width == d_width,
            "KV tensor geometry mismatch: {:?} {:?} vs {:?} {:?}",
            s_t.dtype(),
            s_t.shape(),
            d_t.dtype(),
            d_t.shape()
        );
        ensure!(
            tokens <= s_cap && tokens <= d_cap,
            "KV prefix of {tokens} exceeds capacity (src={s_cap}, dst={d_cap})"
        );
        if tokens == 0 {
            continue;
        }
        let row_bytes = s_width * s_t.dtype().size();
        let len = tokens * row_bytes;
        for h in 0..s_heads {
            copies.push(BlitCopy {
                src: s_t,
                src_offset: h * s_cap * row_bytes,
                dst: d_t,
                dst_offset: h * d_cap * row_bytes,
                len,
            });
        }
    }
    Ok(())
}

fn push_row_prefix_copy<'t>(
    src: &'t Tensor,
    dst: &'t Tensor,
    rows: usize,
    copies: &mut Vec<BlitCopy<'t>>,
) -> Result<()> {
    ensure!(
        src.dtype() == dst.dtype()
            && src.shape().len() == 2
            && dst.shape().len() == 2
            && src.shape()[1] == dst.shape()[1],
        "row prefix tensor mismatch: {:?} {:?} vs {:?} {:?}",
        src.dtype(),
        src.shape(),
        dst.dtype(),
        dst.shape()
    );
    ensure!(
        rows <= src.shape()[0] && rows <= dst.shape()[0],
        "row prefix of {rows} exceeds capacity (src={}, dst={})",
        src.shape()[0],
        dst.shape()[0]
    );
    if rows == 0 {
        return Ok(());
    }
    copies.push(BlitCopy {
        src,
        src_offset: 0,
        dst,
        dst_offset: 0,
        len: rows * src.shape()[1] * src.dtype().size(),
    });
    Ok(())
}

fn visit_kv_cache(
    cache: &KvCache,
    tokens: usize,
    skip: usize,
    visitor: &mut PrefixVisitor<'_>,
    slot_idx: usize,
) -> Result<()> {
    for store in cache.tensors() {
        let [heads, capacity, width] = *store.shape() else {
            bail!("slot {slot_idx} invalid KV cache shape {:?}", store.shape());
        };
        ensure!(
            tokens <= capacity,
            "slot {slot_idx} prefix {tokens} past cache capacity {capacity}"
        );
        for h in 0..heads {
            visitor.rows(store, h * capacity, tokens, skip, width)?;
        }
    }
    Ok(())
}

fn pack_row_major_ring_kv(
    k: &Tensor,
    v: &Tensor,
    window: usize,
    ring_slots: usize,
    pos: usize,
) -> Vec<Vec<u8>> {
    let ring = Ring { window, slots: ring_slots };
    let rows = pos.min(window);
    let mut buffers = Vec::with_capacity(2);
    for store in [k, v] {
        let row_bytes = store.shape()[1] * store.dtype().size();
        let mut buf = vec![0u8; rows * row_bytes];
        if rows > 0 {
            let raw = store.contents();
            for (live_off, packed_off, bytes) in ring.transfers(pos, row_bytes) {
                buf[packed_off..packed_off + bytes]
                    .copy_from_slice(&raw[live_off..live_off + bytes]);
            }
        }
        buffers.push(buf);
    }
    buffers
}

fn validate_row_major_ring_kv_buffers(
    k: &Tensor,
    v: &Tensor,
    window: usize,
    pos: usize,
    buffers: &[Vec<u8>],
) -> Result<()> {
    ensure!(
        buffers.len() == 2,
        "RowMajorRingKv snapshot buffer count {} != expected 2",
        buffers.len()
    );
    let rows = pos.min(window);
    for (store, buf) in [k, v].into_iter().zip(buffers) {
        let s = store.shape();
        ensure!(
            s.len() == 2,
            "invalid RowMajorRingKv tensor shape {:?}",
            store.shape()
        );
        let expected = rows
            .checked_mul(s[1])
            .and_then(|n| n.checked_mul(store.dtype().size()))
            .context("RowMajorRingKv snapshot size overflow")?;
        ensure!(
            buf.len() == expected,
            "RowMajorRingKv snapshot buffer len {} != expected {expected}",
            buf.len()
        );
    }
    Ok(())
}

fn unpack_row_major_ring_kv(
    k: &Tensor,
    v: &Tensor,
    window: usize,
    ring_slots: usize,
    pos: usize,
    buffers: &[Vec<u8>],
) {
    let rows = pos.min(window);
    if rows == 0 {
        return;
    }
    let ring = Ring { window, slots: ring_slots };
    for (store, buf) in [k, v].into_iter().zip(buffers) {
        let row_bytes = store.shape()[1] * store.dtype().size();
        for (live_off, packed_off, bytes) in ring.transfers(pos, row_bytes) {
            let src_slice = &buf[packed_off..packed_off + bytes];
            // SAFETY: `store` is idle host-visible shared storage and
            // `live_off + bytes <= store.byte_len()` holds by `ring.transfers`
            // and `ring_slots >= window`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src_slice.as_ptr(),
                    store.contents_ptr().add(live_off),
                    bytes,
                );
            }
        }
    }
}
