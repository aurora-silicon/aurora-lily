//! Unified, composable per-session state and snapshot substrate for
//! [`super::engine::GraphModel`].
//!
//! Instead of maintaining a separate state and snapshot struct for each model
//! backend, the graph compiler emits a flat `Vec<LayerStatePlan>` at load time.
//! [`UnifiedState`] allocates one `Vec<LayerStateSlot>` from that blueprint and
//! provides O(1) indexed buffer access alongside shared capacity growth,
//! prefix persistence, prefix copying, and batched GPU snapshot/restore across
//! linear KV caches, sliding-window rings, shared KV references, GDN/GDP
//! recurrent layers, QSA/MLA/DSA sparse caches, and short-convolution histories.

use std::io::Read;

use anyhow::{Context as _, Result, bail, ensure};

use crate::engine::cache::Ring;
use crate::engine::{
    DecodeStateApi, PrefixVisitor, Segment, SnapshotApi, checkpoint,
    expect_layout_end,
};
use crate::kernels::attention::{KV_NVFP4_GROUP, KV_Q8_GROUP, KvCache, KvFormat};
use crate::kernels::gdn;
use crate::metal::{BlitCopy, MetalContext};
use crate::tensor::{DType, Tensor};

/// Immutable per-layer state blueprint produced by the graph compiler at load
/// time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum LayerStatePlan {
    /// Layer holds no persistent state (for example, pure MLP or residual).
    None,
    /// Append-only KV cache (`[kv_heads, capacity, head_dim]`) truncatable by
    /// position alone. Covers Qwen3.6, Glimmer global, Gemma4 global, and
    /// Inkling2 global attention layers.
    LinearKv { kv_heads: usize, head_dim: usize, format: KvFormat },
    /// Fixed-size sliding-window KV ring retaining the most recent `window`
    /// positions inside `ring_slots` physical slots. Covers Gemma4 SWA and
    /// Glimmer SWA layers.
    RingKv {
        kv_heads: usize,
        head_dim: usize,
        format: KvFormat,
        window: usize,
        ring_slots: usize,
    },
    /// Append-only row-major KV cache (`[capacity, kv_dim]` of `dtype`),
    /// matching Gemma 4 global, Glimmer global, and Inkling 2 global Vulkan
    /// shader layouts directly with zero extra copies.
    RowMajorKv { kv_dim: usize, dtype: DType },
    /// Fixed-size row-major sliding-window KV ring (`[ring_slots, kv_dim]` of
    /// `dtype`), matching Gemma 4 SWA, Glimmer SWA, and Inkling 2 SWA Vulkan
    /// shader layouts directly with zero extra copies.
    RowMajorRingKv {
        kv_dim: usize,
        dtype: DType,
        window: usize,
        ring_slots: usize,
    },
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
    /// Qwen4 sparse attention cache: KV caches plus per-token indexer keys
    /// and block-pooled indexer keys.
    Qsa {
        kv_heads: usize,
        head_dim: usize,
        kv_format: KvFormat,
        idx_heads: usize,
        idx_dim: usize,
        block_size: usize,
    },
    /// Compressed MLA latent/pooled caches with optional fixed sliding tail
    /// tensors (`tail_k` / `tail_g`). Covers both GLM 5.3 and DeepSeek 4.
    Mla { comp_dim: usize, idx_dim: usize, window_slots: usize },
    /// Mistral 5 GDP recurrent state and causal convolution history.
    Gdp { state_elems: usize, conv_elems: usize },
    /// Mistral 5 DSA append-only F32 key, value, and indexer caches.
    Dsa { kv_heads: usize, head_dim: usize, idx_dim: usize },
    /// Contiguous F32 short-convolution histories (`[count, kernel - 1,
    /// channels]`). Covers Inkling 2 4-tap short-convs.
    ShortConv { channels: usize, kernel: usize, count: usize },
    /// One contiguous packed GPU slab (`[bytes / 4]` F32 when divisible by 4,
    /// or `[bytes]` I8 otherwise). Covers Inkling 2's contiguous `histories`
    /// slab and Mistral 5's contiguous `recurrent` slab.
    PackedSlab { bytes: usize, persistent: bool },
    /// One fixed per-session auxiliary GPU tensor (`[elems]` of `dtype`), such
    /// as Gemma 4 `h_last`, GLM 5.3 `pool_scores`, or DeepSeek 4 `scores` /
    /// `rope_plain` / `rope_yarn`.
    AuxTensor { elems: usize, dtype: DType, snapshot: bool },
}

impl LayerStatePlan {
    /// Incremental bytes per additional token of capacity (excluding rounded
    /// block-pooled tensors, which are accounted directly in
    /// [`LayerStateSlot::bytes`]).
    pub(crate) fn bytes_per_token(&self) -> usize {
        match *self {
            Self::LinearKv { kv_heads, head_dim, format } => {
                2 * kv_heads * format.row_bytes(head_dim)
            }
            Self::RowMajorKv { kv_dim, dtype } => 2 * kv_dim * dtype.size(),
            Self::Qsa { kv_heads, head_dim, kv_format, idx_dim, .. } => {
                2 * kv_heads * kv_format.row_bytes(head_dim)
                    + idx_dim * DType::BF16.size()
            }
            Self::Mla { comp_dim, .. } => comp_dim * DType::F16.size(),
            Self::Dsa { kv_heads, head_dim, idx_dim } => {
                (2 * kv_heads * head_dim + idx_dim) * DType::F32.size()
            }
            Self::None
            | Self::RingKv { .. }
            | Self::RowMajorRingKv { .. }
            | Self::SharedKv { .. }
            | Self::Gdn { .. }
            | Self::Gdp { .. }
            | Self::ShortConv { .. }
            | Self::PackedSlab { .. }
            | Self::AuxTensor { .. } => 0,
        }
    }

    /// Whether this layer carries state that prevents arbitrary historical
    /// reconstruction via [`UnifiedState::snapshot_at`].
    fn blocks_snapshot_at(&self) -> bool {
        match *self {
            Self::Gdn { .. } | Self::Gdp { .. } => true,
            Self::Mla { window_slots, .. } => window_slots > 0,
            Self::ShortConv { channels, kernel, count } => {
                count > 0 && kernel > 1 && channels > 0
            }
            Self::PackedSlab { bytes, persistent } => persistent && bytes > 0,
            Self::None
            | Self::LinearKv { .. }
            | Self::RingKv { .. }
            | Self::RowMajorKv { .. }
            | Self::RowMajorRingKv { .. }
            | Self::SharedKv { .. }
            | Self::Qsa { .. }
            | Self::Dsa { .. }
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
    /// Empty slot for stateless layers.
    None,
    /// Append-only KV cache (`[kv_heads, capacity, head_dim]`).
    LinearKv {
        k: KvCache,
        v: KvCache,
        kv_heads: usize,
        head_dim: usize,
        format: KvFormat,
        capacity: usize,
    },
    /// Fixed-size sliding-window KV ring (`[kv_heads, ring_slots, head_dim]`).
    RingKv {
        k: KvCache,
        v: KvCache,
        kv_heads: usize,
        head_dim: usize,
        format: KvFormat,
        window: usize,
        ring_slots: usize,
    },
    /// Append-only row-major KV cache (`[capacity, kv_dim]` of `dtype`).
    RowMajorKv {
        k: Tensor,
        v: Tensor,
        kv_dim: usize,
        dtype: DType,
        capacity: usize,
    },
    /// Fixed-size row-major sliding-window KV ring (`[ring_slots, kv_dim]` of
    /// `dtype`).
    RowMajorRingKv {
        k: Tensor,
        v: Tensor,
        kv_dim: usize,
        dtype: DType,
        window: usize,
        ring_slots: usize,
    },
    /// Alias pointing to another layer's KV slot.
    SharedKv { source_layer: usize },
    /// Recurrent Gated DeltaNet state and causal convolution buffers.
    Gdn {
        state: Tensor,
        conv: Tensor,
        conv_bf16: Option<Tensor>,
        alt: Option<Box<GdnAlt>>,
        qkv_dim: usize,
        conv_kernel: usize,
        conv_len: usize,
        v_heads: usize,
        head_dim: usize,
    },
    /// Qwen4 sparse attention caches and indexer keys.
    Qsa {
        k: KvCache,
        v: KvCache,
        idx_keys: Tensor,
        blk_keys: Tensor,
        kv_heads: usize,
        head_dim: usize,
        kv_format: KvFormat,
        idx_heads: usize,
        idx_dim: usize,
        block_size: usize,
        capacity: usize,
    },
    /// Compressed MLA latent/pooled caches and optional fixed sliding tail.
    Mla {
        latent: Tensor,
        pooled: Tensor,
        tail_k: Option<Tensor>,
        tail_g: Option<Tensor>,
        comp_dim: usize,
        idx_dim: usize,
        window_slots: usize,
        capacity: usize,
    },
    /// Mistral 5 GDP recurrent state and convolution history.
    Gdp {
        state: Option<Tensor>,
        conv: Option<Tensor>,
        state_elems: usize,
        conv_elems: usize,
    },
    /// Mistral 5 DSA append-only F32 key, value, and indexer caches.
    Dsa {
        k: Tensor,
        v: Tensor,
        idx: Tensor,
        kv_heads: usize,
        head_dim: usize,
        idx_dim: usize,
        capacity: usize,
    },
    /// Contiguous F32 short-convolution histories (`[count, hist_len,
    /// channels]`).
    ShortConv {
        histories: Option<Tensor>,
        channels: usize,
        kernel: usize,
        hist_len: usize,
        count: usize,
    },
    /// Contiguous packed GPU slab (`[bytes / 4]` F32 or `[bytes]` I8).
    PackedSlab {
        slab: Option<Tensor>,
        bytes: usize,
        persistent: bool,
    },
    /// Fixed per-session auxiliary GPU tensor (`[elems]` of `dtype`).
    AuxTensor {
        tensor: Option<Tensor>,
        elems: usize,
        dtype: DType,
        snapshot: bool,
    },
}

impl LayerStateSlot {
    /// Allocates one live slot from `plan` at the given initial `capacity`.
    fn allocate(
        ctx: &MetalContext,
        plan: &LayerStatePlan,
        capacity: usize,
    ) -> Result<Self> {
        Ok(match *plan {
            LayerStatePlan::None => Self::None,
            LayerStatePlan::LinearKv { kv_heads, head_dim, format } => Self::LinearKv {
                k: KvCache::zeros(ctx, format, kv_heads, capacity, head_dim)?,
                v: KvCache::zeros(ctx, format, kv_heads, capacity, head_dim)?,
                kv_heads,
                head_dim,
                format,
                capacity,
            },
            LayerStatePlan::RingKv {
                kv_heads,
                head_dim,
                format,
                window,
                ring_slots,
            } => Self::RingKv {
                k: KvCache::zeros(ctx, format, kv_heads, ring_slots, head_dim)?,
                v: KvCache::zeros(ctx, format, kv_heads, ring_slots, head_dim)?,
                kv_heads,
                head_dim,
                format,
                window,
                ring_slots,
            },
            LayerStatePlan::RowMajorKv { kv_dim, dtype } => Self::RowMajorKv {
                k: Tensor::zeros(ctx, &[capacity, kv_dim], dtype)?,
                v: Tensor::zeros(ctx, &[capacity, kv_dim], dtype)?,
                kv_dim,
                dtype,
                capacity,
            },
            LayerStatePlan::RowMajorRingKv { kv_dim, dtype, window, ring_slots } => {
                Self::RowMajorRingKv {
                    k: Tensor::zeros(ctx, &[ring_slots, kv_dim], dtype)?,
                    v: Tensor::zeros(ctx, &[ring_slots, kv_dim], dtype)?,
                    kv_dim,
                    dtype,
                    window,
                    ring_slots,
                }
            }
            LayerStatePlan::SharedKv { source_layer } => Self::SharedKv { source_layer },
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
                    conv_kernel,
                    conv_len,
                    v_heads,
                    head_dim,
                }
            }
            LayerStatePlan::Qsa {
                kv_heads,
                head_dim,
                kv_format,
                idx_heads,
                idx_dim,
                block_size,
            } => {
                let blk_rows = qsa_block_rows(capacity, block_size);
                Self::Qsa {
                    k: KvCache::zeros(ctx, kv_format, kv_heads, capacity, head_dim)?,
                    v: KvCache::zeros(ctx, kv_format, kv_heads, capacity, head_dim)?,
                    idx_keys: Tensor::zeros(ctx, &[capacity, idx_dim], DType::BF16)?,
                    blk_keys: Tensor::zeros(ctx, &[blk_rows, idx_dim], DType::BF16)?,
                    kv_heads,
                    head_dim,
                    kv_format,
                    idx_heads,
                    idx_dim,
                    block_size,
                    capacity,
                }
            }
            LayerStatePlan::Mla { comp_dim, idx_dim, window_slots } => {
                let pooled_rows = mla_pooled_rows(capacity);
                let tail_k = if window_slots > 0 {
                    Some(Tensor::zeros(ctx, &[window_slots, idx_dim], DType::F32)?)
                } else {
                    None
                };
                let tail_g = if window_slots > 0 {
                    Some(Tensor::zeros(ctx, &[window_slots, idx_dim], DType::F32)?)
                } else {
                    None
                };
                Self::Mla {
                    latent: Tensor::zeros(ctx, &[capacity, comp_dim], DType::F16)?,
                    pooled: Tensor::zeros(ctx, &[pooled_rows, idx_dim], DType::F16)?,
                    tail_k,
                    tail_g,
                    comp_dim,
                    idx_dim,
                    window_slots,
                    capacity,
                }
            }
            LayerStatePlan::Gdp { state_elems, conv_elems } => Self::Gdp {
                state: (state_elems > 0)
                    .then(|| Tensor::zeros(ctx, &[state_elems], DType::F32))
                    .transpose()?,
                conv: (conv_elems > 0)
                    .then(|| Tensor::zeros(ctx, &[conv_elems], DType::F32))
                    .transpose()?,
                state_elems,
                conv_elems,
            },
            LayerStatePlan::Dsa { kv_heads, head_dim, idx_dim } => {
                let kv_width = kv_heads
                    .checked_mul(head_dim)
                    .context("DSA KV width overflow")?;
                Self::Dsa {
                    k: Tensor::zeros(ctx, &[capacity, kv_width], DType::F32)?,
                    v: Tensor::zeros(ctx, &[capacity, kv_width], DType::F32)?,
                    idx: Tensor::zeros(ctx, &[capacity, idx_dim], DType::F32)?,
                    kv_heads,
                    head_dim,
                    idx_dim,
                    capacity,
                }
            }
            LayerStatePlan::ShortConv { channels, kernel, count } => {
                let hist_len = kernel.saturating_sub(1);
                let histories = if count > 0 && hist_len > 0 && channels > 0 {
                    Some(Tensor::zeros(ctx, &[count, hist_len, channels], DType::F32)?)
                } else {
                    None
                };
                Self::ShortConv { histories, channels, kernel, hist_len, count }
            }
            LayerStatePlan::PackedSlab { bytes, persistent } => {
                let slab = if bytes > 0 {
                    let (elems, dtype) = packed_slab_layout(bytes);
                    Some(Tensor::zeros(ctx, &[elems], dtype)?)
                } else {
                    None
                };
                Self::PackedSlab { slab, bytes, persistent }
            }
            LayerStatePlan::AuxTensor { elems, dtype, snapshot } => {
                let tensor = (elems > 0)
                    .then(|| Tensor::zeros(ctx, &[elems], dtype))
                    .transpose()?;
                Self::AuxTensor { tensor, elems, dtype, snapshot }
            }
        })
    }

    /// Total live GPU bytes owned by this slot.
    pub(crate) fn bytes(&self) -> usize {
        match self {
            Self::None | Self::SharedKv { .. } => 0,
            Self::LinearKv { k, v, .. } | Self::RingKv { k, v, .. } => {
                k.bytes() + v.bytes()
            }
            Self::RowMajorKv { k, v, .. } | Self::RowMajorRingKv { k, v, .. } => {
                k.byte_len() + v.byte_len()
            }
            Self::Gdn { state, conv, conv_bf16, alt, .. } => {
                state.byte_len()
                    + conv.byte_len()
                    + conv_bf16.as_ref().map_or(0, Tensor::byte_len)
                    + alt.as_ref().map_or(0, |a| a.bytes())
            }
            Self::Qsa { k, v, idx_keys, blk_keys, .. } => {
                k.bytes() + v.bytes() + idx_keys.byte_len() + blk_keys.byte_len()
            }
            Self::Mla { latent, pooled, tail_k, tail_g, .. } => {
                latent.byte_len()
                    + pooled.byte_len()
                    + tail_k.as_ref().map_or(0, Tensor::byte_len)
                    + tail_g.as_ref().map_or(0, Tensor::byte_len)
            }
            Self::Gdp { state, conv, .. } => {
                state.as_ref().map_or(0, Tensor::byte_len)
                    + conv.as_ref().map_or(0, Tensor::byte_len)
            }
            Self::Dsa { k, v, idx, .. } => {
                k.byte_len() + v.byte_len() + idx.byte_len()
            }
            Self::ShortConv { histories, .. } => {
                histories.as_ref().map_or(0, Tensor::byte_len)
            }
            Self::PackedSlab { slab, .. } => slab.as_ref().map_or(0, Tensor::byte_len),
            Self::AuxTensor { tensor, .. } => {
                tensor.as_ref().map_or(0, Tensor::byte_len)
            }
        }
    }

    /// Bytes that do not grow with sequence capacity.
    fn fixed_bytes(&self) -> usize {
        match self {
            Self::None
            | Self::SharedKv { .. }
            | Self::LinearKv { .. }
            | Self::RowMajorKv { .. }
            | Self::Qsa { .. }
            | Self::Dsa { .. } => 0,
            Self::RingKv { .. }
            | Self::RowMajorRingKv { .. }
            | Self::Gdn { .. }
            | Self::Gdp { .. }
            | Self::ShortConv { .. }
            | Self::PackedSlab { .. }
            | Self::AuxTensor { .. } => self.bytes(),
            Self::Mla { tail_k, tail_g, .. } => {
                tail_k.as_ref().map_or(0, Tensor::byte_len)
                    + tail_g.as_ref().map_or(0, Tensor::byte_len)
            }
        }
    }

    /// Whether this slot prevents arbitrary historical reconstruction via
    /// [`UnifiedState::snapshot_at`].
    fn blocks_snapshot_at(&self) -> bool {
        match self {
            Self::Gdn { .. } | Self::Gdp { .. } => true,
            Self::Mla { tail_k, .. } => tail_k.is_some(),
            Self::ShortConv { histories, .. } => histories.is_some(),
            Self::PackedSlab { slab, persistent, .. } => *persistent && slab.is_some(),
            Self::None
            | Self::LinearKv { .. }
            | Self::RingKv { .. }
            | Self::RowMajorKv { .. }
            | Self::RowMajorRingKv { .. }
            | Self::SharedKv { .. }
            | Self::Qsa { .. }
            | Self::Dsa { .. }
            | Self::AuxTensor { .. } => false,
        }
    }

    /// Zeroes any recurrent, slab, auxiliary, or tail state owned by this slot
    /// (GPU idle).
    fn reset_recurrent(&self) {
        match self {
            Self::Gdn { state, conv, conv_bf16, .. } => {
                state.zero_fill();
                conv.zero_fill();
                if let Some(cb) = conv_bf16 {
                    cb.zero_fill();
                }
            }
            Self::Mla { tail_k, tail_g, .. } => {
                if let Some(t) = tail_k {
                    t.zero_fill();
                }
                if let Some(t) = tail_g {
                    t.zero_fill();
                }
            }
            Self::Gdp { state, conv, .. } => {
                if let Some(t) = state {
                    t.zero_fill();
                }
                if let Some(t) = conv {
                    t.zero_fill();
                }
            }
            Self::ShortConv { histories, .. } => {
                if let Some(t) = histories {
                    t.zero_fill();
                }
            }
            Self::PackedSlab { slab, .. } => {
                if let Some(t) = slab {
                    t.zero_fill();
                }
            }
            Self::AuxTensor { tensor, .. } => {
                if let Some(t) = tensor {
                    t.zero_fill();
                }
            }
            Self::None
            | Self::LinearKv { .. }
            | Self::RingKv { .. }
            | Self::RowMajorKv { .. }
            | Self::RowMajorRingKv { .. }
            | Self::SharedKv { .. }
            | Self::Qsa { .. }
            | Self::Dsa { .. } => {}
        }
    }

    /// Returns a `[hist_len, channels]` view of short-conv history `index`
    /// when this slot is [`LayerStateSlot::ShortConv`].
    #[allow(dead_code)]
    pub(crate) fn conv_history(&self, index: usize) -> Result<Tensor> {
        let Self::ShortConv { histories, channels, hist_len, count, .. } = self else {
            bail!("layer slot is not a ShortConv slot");
        };
        ensure!(index < *count, "short-conv index {index} out of bounds ({count})");
        let h = histories
            .as_ref()
            .context("short-conv slot has no allocated history buffer")?;
        h.view(index * hist_len * channels, &[*hist_len, *channels])
    }
}

/// Compact host/GPU snapshot for a single [`LayerStateSlot`].
///
/// Only recurrent and sliding-window ring slots store payload data; linear KV,
/// QSA, DSA, shared KV, and stateless slots are truncatable by position alone.
#[derive(Clone)]
pub(crate) enum SlotSnapshot {
    /// No snapshot bytes needed (stateless, shared, non-persistent, or
    /// append-only slot).
    None,
    /// Chronological packed bytes for each tensor in a [`LayerStateSlot::RingKv`]
    /// (`k.values`, optional `k.scales`, `v.values`, optional `v.scales`) or
    /// [`LayerStateSlot::RowMajorRingKv`] (`k`, `v`), in head-major
    /// chronological order for `pos.min(window)` rows.
    Ring { buffers: Vec<Vec<u8>> },
    /// GPU snapshot of a [`LayerStateSlot::Gdn`] slot.
    Gdn { state: Tensor, conv: Tensor, conv_bf16: Option<Tensor> },
    /// GPU snapshot of a [`LayerStateSlot::Mla`] slot's sliding tail tensors.
    MlaTail { tail_k: Tensor, tail_g: Tensor },
    /// GPU snapshot of a [`LayerStateSlot::Gdp`] slot.
    Gdp { state: Option<Tensor>, conv: Option<Tensor> },
    /// GPU snapshot of a [`LayerStateSlot::ShortConv`] slot.
    ShortConv { histories: Tensor },
    /// GPU snapshot of a persistent [`LayerStateSlot::PackedSlab`] slot.
    PackedSlab { data: Tensor },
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
            Self::MlaTail { tail_k, tail_g } => tail_k.byte_len() + tail_g.byte_len(),
            Self::Gdp { state, conv } => {
                state.as_ref().map_or(0, Tensor::byte_len)
                    + conv.as_ref().map_or(0, Tensor::byte_len)
            }
            Self::ShortConv { histories } => histories.byte_len(),
            Self::PackedSlab { data } | Self::AuxTensor { data } => data.byte_len(),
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
            Self::MlaTail { tail_k, tail_g } => {
                out.push(Segment::tensor(tail_k));
                out.push(Segment::tensor(tail_g));
            }
            Self::Gdp { state, conv } => {
                if let Some(s) = state {
                    out.push(Segment::tensor(s));
                }
                if let Some(c) = conv {
                    out.push(Segment::tensor(c));
                }
            }
            Self::ShortConv { histories } => {
                out.push(Segment::tensor(histories));
            }
            Self::PackedSlab { data } | Self::AuxTensor { data } => {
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
}

impl UnifiedSnapshot {
    /// Sequence position recorded by this snapshot.
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    /// Total snapshot payload size in bytes across all slots.
    pub(crate) fn bytes(&self) -> usize {
        self.slots.iter().map(SlotSnapshot::bytes).sum()
    }

    /// Disk serialization segment layout matching
    /// [`UnifiedState::live_layout`].
    pub(crate) fn layout(&self) -> Result<Vec<Segment>> {
        let mut out = checkpoint::layout(self.pos, []);
        for slot in &self.slots {
            slot.push_layout(&mut out);
        }
        Ok(out)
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
    slots: Vec<LayerStateSlot>,
    bytes_per_token: usize,
    fixed_bytes: usize,
}

impl UnifiedState {
    /// Validates `plans` and allocates all live layer slots at `capacity`
    /// (clamped to at least `1` token, up to `max_seq`).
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
            slots,
            bytes_per_token,
            fixed_bytes,
        })
    }

    /// Current sequence position.
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    /// Advances the position cursor after a committed GPU pass.
    pub(crate) fn advance(&mut self, n: usize) {
        self.pos += n;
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
    /// slots are not rewound; use [`Self::restore`] or [`Self::reset`] to
    /// invalidate them.
    pub(crate) fn truncate(&mut self, pos: usize) {
        self.pos = self.pos.min(pos);
        self.verified_end = self.verified_end.min(self.pos);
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

    /// Current per-token cache capacity.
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

    /// Immutable O(1) access to layer slot `idx`.
    pub(crate) fn slot(&self, idx: usize) -> &LayerStateSlot {
        &self.slots[idx]
    }

    /// Mutable O(1) access to layer slot `idx`.
    pub(crate) fn slot_mut(&mut self, idx: usize) -> &mut LayerStateSlot {
        &mut self.slots[idx]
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

    /// Returns O(1) access to the backing GPU slab tensor for a
    /// [`LayerStateSlot::PackedSlab`] slot.
    #[allow(dead_code)]
    pub(crate) fn packed_slab(&self, idx: usize) -> Result<&Tensor> {
        let slot = self
            .slots
            .get(idx)
            .with_context(|| format!("layer slot index {idx} out of bounds"))?;
        let LayerStateSlot::PackedSlab { slab, .. } = slot else {
            bail!("layer slot {idx} is not a PackedSlab slot");
        };
        slab.as_ref()
            .with_context(|| format!("layer slot {idx} PackedSlab has zero bytes"))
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
        if let (Some(live_cb), Some(alt_cb)) = (conv_bf16.as_mut(), alt_buf.conv_bf16.as_mut())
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

    /// Grows all capacity-bearing slots (doubling up to `max_seq`) so at least
    /// `tokens` positions fit, copying the live prefix in a single batched GPU
    /// blit before committing the replacement buffers.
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
        let new_cap = tokens.max(self.capacity.saturating_mul(2)).min(self.max_seq);
        let pos = self.pos;

        let mut pending: Vec<(usize, GrownSlot)> = Vec::new();
        for (idx, slot) in self.slots.iter().enumerate() {
            match slot {
                LayerStateSlot::LinearKv { kv_heads, head_dim, format, .. } => {
                    pending.push((
                        idx,
                        GrownSlot::LinearKv {
                            k: KvCache::zeros(ctx, *format, *kv_heads, new_cap, *head_dim)?,
                            v: KvCache::zeros(ctx, *format, *kv_heads, new_cap, *head_dim)?,
                        },
                    ));
                }
                LayerStateSlot::RowMajorKv { kv_dim, dtype, .. } => {
                    pending.push((
                        idx,
                        GrownSlot::RowMajorKv {
                            k: Tensor::zeros(ctx, &[new_cap, *kv_dim], *dtype)?,
                            v: Tensor::zeros(ctx, &[new_cap, *kv_dim], *dtype)?,
                        },
                    ));
                }
                LayerStateSlot::Qsa {
                    kv_heads,
                    head_dim,
                    kv_format,
                    idx_dim,
                    block_size,
                    ..
                } => {
                    let blk_rows = qsa_block_rows(new_cap, *block_size);
                    pending.push((
                        idx,
                        GrownSlot::Qsa {
                            k: KvCache::zeros(
                                ctx,
                                *kv_format,
                                *kv_heads,
                                new_cap,
                                *head_dim,
                            )?,
                            v: KvCache::zeros(
                                ctx,
                                *kv_format,
                                *kv_heads,
                                new_cap,
                                *head_dim,
                            )?,
                            idx_keys: Tensor::zeros(
                                ctx,
                                &[new_cap, *idx_dim],
                                DType::BF16,
                            )?,
                            blk_keys: Tensor::zeros(
                                ctx,
                                &[blk_rows, *idx_dim],
                                DType::BF16,
                            )?,
                        },
                    ));
                }
                LayerStateSlot::Mla { comp_dim, idx_dim, .. } => {
                    let pooled_rows = mla_pooled_rows(new_cap);
                    pending.push((
                        idx,
                        GrownSlot::Mla {
                            latent: Tensor::zeros(
                                ctx,
                                &[new_cap, *comp_dim],
                                DType::F16,
                            )?,
                            pooled: Tensor::zeros(
                                ctx,
                                &[pooled_rows, *idx_dim],
                                DType::F16,
                            )?,
                        },
                    ));
                }
                LayerStateSlot::Dsa { kv_heads, head_dim, idx_dim, .. } => {
                    let kv_width = kv_heads
                        .checked_mul(*head_dim)
                        .context("DSA KV width overflow")?;
                    pending.push((
                        idx,
                        GrownSlot::Dsa {
                            k: Tensor::zeros(ctx, &[new_cap, kv_width], DType::F32)?,
                            v: Tensor::zeros(ctx, &[new_cap, kv_width], DType::F32)?,
                            idx: Tensor::zeros(ctx, &[new_cap, *idx_dim], DType::F32)?,
                        },
                    ));
                }
                LayerStateSlot::None
                | LayerStateSlot::RingKv { .. }
                | LayerStateSlot::RowMajorRingKv { .. }
                | LayerStateSlot::SharedKv { .. }
                | LayerStateSlot::Gdn { .. }
                | LayerStateSlot::Gdp { .. }
                | LayerStateSlot::ShortConv { .. }
                | LayerStateSlot::PackedSlab { .. }
                | LayerStateSlot::AuxTensor { .. } => {}
            }
        }

        if pos > 0 && !pending.is_empty() {
            let mut copies: Vec<BlitCopy<'_>> = Vec::new();
            for (idx, grown) in &pending {
                match (&self.slots[*idx], grown) {
                    (
                        LayerStateSlot::LinearKv { k: ok, v: ov, .. },
                        GrownSlot::LinearKv { k: nk, v: nv },
                    ) => {
                        push_kv_prefix_copies(ok, nk, pos, &mut copies)?;
                        push_kv_prefix_copies(ov, nv, pos, &mut copies)?;
                    }
                    (
                        LayerStateSlot::RowMajorKv { k: ok, v: ov, .. },
                        GrownSlot::RowMajorKv { k: nk, v: nv },
                    ) => {
                        push_row_prefix_copy(ok, nk, pos, &mut copies)?;
                        push_row_prefix_copy(ov, nv, pos, &mut copies)?;
                    }
                    (
                        LayerStateSlot::Qsa {
                            k: ok,
                            v: ov,
                            idx_keys: oi,
                            blk_keys: ob,
                            block_size,
                            ..
                        },
                        GrownSlot::Qsa {
                            k: nk,
                            v: nv,
                            idx_keys: ni,
                            blk_keys: nb,
                        },
                    ) => {
                        push_kv_prefix_copies(ok, nk, pos, &mut copies)?;
                        push_kv_prefix_copies(ov, nv, pos, &mut copies)?;
                        push_row_prefix_copy(oi, ni, pos, &mut copies)?;
                        let blk_pos = pos.div_ceil(*block_size).min(ob.shape()[0]);
                        push_row_prefix_copy(ob, nb, blk_pos, &mut copies)?;
                    }
                    (
                        LayerStateSlot::Mla { latent: ol, pooled: op, .. },
                        GrownSlot::Mla { latent: nl, pooled: np },
                    ) => {
                        push_row_prefix_copy(ol, nl, pos, &mut copies)?;
                        push_row_prefix_copy(op, np, pos / 4, &mut copies)?;
                    }
                    (
                        LayerStateSlot::Dsa { k: ok, v: ov, idx: oi, .. },
                        GrownSlot::Dsa { k: nk, v: nv, idx: ni },
                    ) => {
                        push_row_prefix_copy(ok, nk, pos, &mut copies)?;
                        push_row_prefix_copy(ov, nv, pos, &mut copies)?;
                        push_row_prefix_copy(oi, ni, pos, &mut copies)?;
                    }
                    _ => unreachable!("pending grown slot matches source slot"),
                }
            }
            ctx.blit_copy(&copies)?;
        }

        for (idx, grown) in pending {
            match (&mut self.slots[idx], grown) {
                (
                    LayerStateSlot::LinearKv { k, v, capacity, .. },
                    GrownSlot::LinearKv { k: nk, v: nv },
                ) => {
                    *k = nk;
                    *v = nv;
                    *capacity = new_cap;
                }
                (
                    LayerStateSlot::RowMajorKv { k, v, capacity, .. },
                    GrownSlot::RowMajorKv { k: nk, v: nv },
                ) => {
                    *k = nk;
                    *v = nv;
                    *capacity = new_cap;
                }
                (
                    LayerStateSlot::Qsa {
                        k,
                        v,
                        idx_keys,
                        blk_keys,
                        capacity,
                        ..
                    },
                    GrownSlot::Qsa {
                        k: nk,
                        v: nv,
                        idx_keys: ni,
                        blk_keys: nb,
                    },
                ) => {
                    *k = nk;
                    *v = nv;
                    *idx_keys = ni;
                    *blk_keys = nb;
                    *capacity = new_cap;
                }
                (
                    LayerStateSlot::Mla { latent, pooled, capacity, .. },
                    GrownSlot::Mla { latent: nl, pooled: np },
                ) => {
                    *latent = nl;
                    *pooled = np;
                    *capacity = new_cap;
                }
                (
                    LayerStateSlot::Dsa { k, v, idx, capacity, .. },
                    GrownSlot::Dsa { k: nk, v: nv, idx: ni },
                ) => {
                    *k = nk;
                    *v = nv;
                    *idx = ni;
                    *capacity = new_cap;
                }
                _ => unreachable!("pending grown slot matches source slot"),
            }
        }
        self.capacity = new_cap;
        Ok(())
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
            LayerStateSlot::RingKv { window, ring_slots, .. }
            | LayerStateSlot::RowMajorRingKv { window, ring_slots, .. } => {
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

        for slot in &self.slots {
            match slot {
                LayerStateSlot::RingKv { k, v, window, ring_slots, .. } => {
                    let buffers = pack_ring_kv(k, v, *window, *ring_slots, pos);
                    snap_slots.push(SlotSnapshot::Ring { buffers });
                }
                LayerStateSlot::RowMajorRingKv { k, v, window, ring_slots, .. } => {
                    let buffers =
                        pack_row_major_ring_kv(k, v, *window, *ring_slots, pos);
                    snap_slots.push(SlotSnapshot::Ring { buffers });
                }
                LayerStateSlot::Gdn { state, conv, conv_bf16, .. } => {
                    let s_dst = Tensor::uninit(ctx, state.shape(), state.dtype())?;
                    let c_dst = Tensor::uninit(ctx, conv.shape(), conv.dtype())?;
                    let s_idx = gpu_dsts.len();
                    gpu_dsts.push(s_dst.clone());
                    gpu_pairs.push((state, s_idx));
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
                    snap_slots.push(SlotSnapshot::Gdn {
                        state: s_dst,
                        conv: c_dst,
                        conv_bf16: cb_dst,
                    });
                }
                LayerStateSlot::Mla {
                    tail_k: Some(tk),
                    tail_g: Some(tg),
                    ..
                } => {
                    let tk_dst = Tensor::uninit(ctx, tk.shape(), tk.dtype())?;
                    let tg_dst = Tensor::uninit(ctx, tg.shape(), tg.dtype())?;
                    let tk_idx = gpu_dsts.len();
                    gpu_dsts.push(tk_dst.clone());
                    gpu_pairs.push((tk, tk_idx));
                    let tg_idx = gpu_dsts.len();
                    gpu_dsts.push(tg_dst.clone());
                    gpu_pairs.push((tg, tg_idx));
                    snap_slots.push(SlotSnapshot::MlaTail {
                        tail_k: tk_dst,
                        tail_g: tg_dst,
                    });
                }
                LayerStateSlot::Gdp { state, conv, .. } => {
                    let s_dst = if let Some(s) = state {
                        let dst = Tensor::uninit(ctx, s.shape(), s.dtype())?;
                        let idx = gpu_dsts.len();
                        gpu_dsts.push(dst.clone());
                        gpu_pairs.push((s, idx));
                        Some(dst)
                    } else {
                        None
                    };
                    let c_dst = if let Some(c) = conv {
                        let dst = Tensor::uninit(ctx, c.shape(), c.dtype())?;
                        let idx = gpu_dsts.len();
                        gpu_dsts.push(dst.clone());
                        gpu_pairs.push((c, idx));
                        Some(dst)
                    } else {
                        None
                    };
                    snap_slots.push(SlotSnapshot::Gdp { state: s_dst, conv: c_dst });
                }
                LayerStateSlot::ShortConv { histories: Some(h), .. } => {
                    let dst = Tensor::uninit(ctx, h.shape(), h.dtype())?;
                    let idx = gpu_dsts.len();
                    gpu_dsts.push(dst.clone());
                    gpu_pairs.push((h, idx));
                    snap_slots.push(SlotSnapshot::ShortConv { histories: dst });
                }
                LayerStateSlot::PackedSlab {
                    slab: Some(s),
                    persistent: true,
                    ..
                } => {
                    let dst = Tensor::uninit(ctx, s.shape(), s.dtype())?;
                    let idx = gpu_dsts.len();
                    gpu_dsts.push(dst.clone());
                    gpu_pairs.push((s, idx));
                    snap_slots.push(SlotSnapshot::PackedSlab { data: dst });
                }
                LayerStateSlot::AuxTensor {
                    tensor: Some(t),
                    snapshot: true,
                    ..
                } => {
                    let dst = Tensor::uninit(ctx, t.shape(), t.dtype())?;
                    let idx = gpu_dsts.len();
                    gpu_dsts.push(dst.clone());
                    gpu_pairs.push((t, idx));
                    snap_slots.push(SlotSnapshot::AuxTensor { data: dst });
                }
                LayerStateSlot::None
                | LayerStateSlot::LinearKv { .. }
                | LayerStateSlot::RowMajorKv { .. }
                | LayerStateSlot::SharedKv { .. }
                | LayerStateSlot::Qsa { .. }
                | LayerStateSlot::Mla { tail_k: None, .. }
                | LayerStateSlot::Mla { tail_g: None, .. }
                | LayerStateSlot::Dsa { .. }
                | LayerStateSlot::ShortConv { histories: None, .. }
                | LayerStateSlot::PackedSlab { persistent: false, .. }
                | LayerStateSlot::PackedSlab { slab: None, .. }
                | LayerStateSlot::AuxTensor { snapshot: false, .. }
                | LayerStateSlot::AuxTensor { tensor: None, .. } => {
                    snap_slots.push(SlotSnapshot::None);
                }
            }
        }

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

        Ok(UnifiedSnapshot { pos, slots: snap_slots })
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

        for (idx, (dst, src)) in self.slots.iter().zip(&snapshot.slots).enumerate() {
            match (dst, src) {
                (
                    LayerStateSlot::RingKv { k, v, window, .. },
                    SlotSnapshot::Ring { buffers },
                ) => {
                    validate_ring_kv_buffers(k, v, *window, snapshot.pos, buffers)?;
                    ring_restores.push((idx, buffers.as_slice()));
                }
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
                    LayerStateSlot::Gdn {
                        state: ds,
                        conv: dc,
                        conv_bf16: dcb,
                        ..
                    },
                    SlotSnapshot::Gdn {
                        state: ss,
                        conv: sc,
                        conv_bf16: scb,
                    },
                ) => {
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
                    LayerStateSlot::Mla {
                        tail_k: Some(dk),
                        tail_g: Some(dg),
                        ..
                    },
                    SlotSnapshot::MlaTail { tail_k: sk, tail_g: sg },
                ) => {
                    ensure!(
                        sk.byte_len() == dk.byte_len()
                            && sg.byte_len() == dg.byte_len(),
                        "slot {idx} MLA tail snapshot size mismatch"
                    );
                    copies.push(full_blit(sk, dk));
                    copies.push(full_blit(sg, dg));
                }
                (
                    LayerStateSlot::Gdp { state: ds, conv: dc, .. },
                    SlotSnapshot::Gdp { state: ss, conv: sc },
                ) => {
                    match (ds, ss) {
                        (Some(d), Some(s)) => {
                            ensure!(
                                s.byte_len() == d.byte_len(),
                                "slot {idx} GDP state len {} != expected {}",
                                s.byte_len(),
                                d.byte_len()
                            );
                            copies.push(full_blit(s, d));
                        }
                        (None, None) => {}
                        _ => bail!("slot {idx} GDP state presence mismatch"),
                    }
                    match (dc, sc) {
                        (Some(d), Some(s)) => {
                            ensure!(
                                s.byte_len() == d.byte_len(),
                                "slot {idx} GDP conv len {} != expected {}",
                                s.byte_len(),
                                d.byte_len()
                            );
                            copies.push(full_blit(s, d));
                        }
                        (None, None) => {}
                        _ => bail!("slot {idx} GDP conv presence mismatch"),
                    }
                }
                (
                    LayerStateSlot::ShortConv { histories: Some(dh), .. },
                    SlotSnapshot::ShortConv { histories: sh },
                ) => {
                    ensure!(
                        sh.byte_len() == dh.byte_len(),
                        "slot {idx} ShortConv len {} != expected {}",
                        sh.byte_len(),
                        dh.byte_len()
                    );
                    copies.push(full_blit(sh, dh));
                }
                (
                    LayerStateSlot::PackedSlab {
                        slab: Some(ds),
                        persistent: true,
                        ..
                    },
                    SlotSnapshot::PackedSlab { data: ss },
                ) => {
                    ensure!(
                        ss.byte_len() == ds.byte_len(),
                        "slot {idx} PackedSlab len {} != expected {}",
                        ss.byte_len(),
                        ds.byte_len()
                    );
                    copies.push(full_blit(ss, ds));
                }
                (
                    LayerStateSlot::AuxTensor {
                        tensor: Some(dt),
                        snapshot: true,
                        ..
                    },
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
                    LayerStateSlot::None
                    | LayerStateSlot::LinearKv { .. }
                    | LayerStateSlot::RowMajorKv { .. }
                    | LayerStateSlot::SharedKv { .. }
                    | LayerStateSlot::Qsa { .. }
                    | LayerStateSlot::Mla { tail_k: None, .. }
                    | LayerStateSlot::Mla { tail_g: None, .. }
                    | LayerStateSlot::Dsa { .. }
                    | LayerStateSlot::ShortConv { histories: None, .. }
                    | LayerStateSlot::PackedSlab { persistent: false, .. }
                    | LayerStateSlot::PackedSlab { slab: None, .. }
                    | LayerStateSlot::AuxTensor { snapshot: false, .. }
                    | LayerStateSlot::AuxTensor { tensor: None, .. },
                    SlotSnapshot::None,
                ) => {}
                _ => bail!("snapshot slot {idx} kind does not match live state"),
            }
        }

        if !copies.is_empty() {
            ctx.blit_copy(&copies)?;
        }
        for (idx, buffers) in ring_restores {
            match &self.slots[idx] {
                LayerStateSlot::RingKv { k, v, window, ring_slots, .. } => {
                    unpack_ring_kv(k, v, *window, *ring_slots, snapshot.pos, buffers);
                }
                LayerStateSlot::RowMajorRingKv { k, v, window, ring_slots, .. } => {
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
        ensure!(
            tokens <= written,
            "prefix tokens {tokens} exceeds written {written}"
        );
        let skip = written - tokens;
        for (idx, slot) in self.slots.iter().enumerate() {
            match slot {
                LayerStateSlot::LinearKv { k, v, .. } => {
                    visit_kv_cache(k, tokens, skip, visitor, idx)?;
                    visit_kv_cache(v, tokens, skip, visitor, idx)?;
                }
                LayerStateSlot::RowMajorKv { k, v, kv_dim, .. } => {
                    ensure!(
                        tokens <= k.shape()[0] && tokens <= v.shape()[0],
                        "slot {idx} RowMajorKv prefix {tokens} past capacity (k={}, v={})",
                        k.shape()[0],
                        v.shape()[0]
                    );
                    visitor.rows(k, 0, tokens, skip, *kv_dim)?;
                    visitor.rows(v, 0, tokens, skip, *kv_dim)?;
                }
                LayerStateSlot::Qsa {
                    k,
                    v,
                    idx_keys,
                    blk_keys,
                    block_size,
                    ..
                } => {
                    visit_kv_cache(k, tokens, skip, visitor, idx)?;
                    visit_kv_cache(v, tokens, skip, visitor, idx)?;
                    ensure!(
                        tokens <= idx_keys.shape()[0],
                        "slot {idx} QSA prefix {tokens} past idx capacity {}",
                        idx_keys.shape()[0]
                    );
                    visitor.rows(idx_keys, 0, tokens, skip, idx_keys.shape()[1])?;
                    let blocks = tokens.div_ceil(*block_size);
                    let written_blocks = written.div_ceil(*block_size);
                    ensure!(
                        blocks <= blk_keys.shape()[0],
                        "slot {idx} QSA prefix needs {blocks} block keys, state holds {}",
                        blk_keys.shape()[0]
                    );
                    visitor.rows(
                        blk_keys,
                        0,
                        blocks,
                        written_blocks - blocks,
                        blk_keys.shape()[1],
                    )?;
                }
                LayerStateSlot::Mla { latent, pooled, comp_dim, idx_dim, .. } => {
                    ensure!(
                        tokens <= latent.shape()[0],
                        "slot {idx} MLA prefix {tokens} past latent capacity {}",
                        latent.shape()[0]
                    );
                    visitor.rows(latent, 0, tokens, skip, *comp_dim)?;
                    let pooled_tokens = tokens / 4;
                    let pooled_written = written / 4;
                    ensure!(
                        pooled_tokens <= pooled.shape()[0],
                        "slot {idx} MLA prefix needs {pooled_tokens} pooled rows, state holds {}",
                        pooled.shape()[0]
                    );
                    visitor.rows(
                        pooled,
                        0,
                        pooled_tokens,
                        pooled_written - pooled_tokens,
                        *idx_dim,
                    )?;
                }
                LayerStateSlot::Dsa { k, v, idx: idx_t, .. } => {
                    ensure!(
                        tokens <= k.shape()[0],
                        "slot {idx} DSA prefix {tokens} past capacity {}",
                        k.shape()[0]
                    );
                    visitor.rows(k, 0, tokens, skip, k.shape()[1])?;
                    visitor.rows(v, 0, tokens, skip, v.shape()[1])?;
                    visitor.rows(idx_t, 0, tokens, skip, idx_t.shape()[1])?;
                }
                LayerStateSlot::None
                | LayerStateSlot::RingKv { .. }
                | LayerStateSlot::RowMajorRingKv { .. }
                | LayerStateSlot::SharedKv { .. }
                | LayerStateSlot::Gdn { .. }
                | LayerStateSlot::Gdp { .. }
                | LayerStateSlot::ShortConv { .. }
                | LayerStateSlot::PackedSlab { .. }
                | LayerStateSlot::AuxTensor { .. } => {}
            }
        }
        Ok(())
    }

    /// Disk serialization layout of the live recurrent and sliding-window ring
    /// state, matching [`UnifiedSnapshot::layout`] byte-for-byte.
    pub(crate) fn live_layout(&self) -> Result<Vec<Segment>> {
        let mut out = checkpoint::layout(self.pos, []);
        for slot in &self.slots {
            match slot {
                LayerStateSlot::RingKv { k, v, window, ring_slots, .. } => {
                    let ring = Ring { window: *window, slots: *ring_slots };
                    for store in k.tensors().chain(v.tensors()) {
                        let [heads, slots, width] = *store.shape() else {
                            bail!("invalid RingKv tensor shape {:?}", store.shape());
                        };
                        let row_bytes = width * store.dtype().size();
                        let raw = store.contents();
                        for h in 0..heads {
                            let head_base = h * slots * row_bytes;
                            for (start, count) in ring.runs(self.pos) {
                                let lo = head_base + start * row_bytes;
                                let hi = lo + count * row_bytes;
                                out.push(Segment::host(&raw[lo..hi]));
                            }
                        }
                    }
                }
                LayerStateSlot::RowMajorRingKv { k, v, window, ring_slots, .. } => {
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
                    out.push(Segment::tensor(state));
                    out.push(Segment::tensor(conv));
                    if let Some(cb) = conv_bf16 {
                        out.push(Segment::tensor(cb));
                    }
                }
                LayerStateSlot::Mla {
                    tail_k: Some(tk),
                    tail_g: Some(tg),
                    ..
                } => {
                    out.push(Segment::tensor(tk));
                    out.push(Segment::tensor(tg));
                }
                LayerStateSlot::Gdp { state, conv, .. } => {
                    if let Some(s) = state {
                        out.push(Segment::tensor(s));
                    }
                    if let Some(c) = conv {
                        out.push(Segment::tensor(c));
                    }
                }
                LayerStateSlot::ShortConv { histories: Some(h), .. } => {
                    out.push(Segment::tensor(h));
                }
                LayerStateSlot::PackedSlab {
                    slab: Some(s),
                    persistent: true,
                    ..
                } => {
                    out.push(Segment::tensor(s));
                }
                LayerStateSlot::AuxTensor {
                    tensor: Some(t),
                    snapshot: true,
                    ..
                } => {
                    out.push(Segment::tensor(t));
                }
                LayerStateSlot::None
                | LayerStateSlot::LinearKv { .. }
                | LayerStateSlot::RowMajorKv { .. }
                | LayerStateSlot::SharedKv { .. }
                | LayerStateSlot::Qsa { .. }
                | LayerStateSlot::Mla { tail_k: None, .. }
                | LayerStateSlot::Mla { tail_g: None, .. }
                | LayerStateSlot::Dsa { .. }
                | LayerStateSlot::ShortConv { histories: None, .. }
                | LayerStateSlot::PackedSlab { persistent: false, .. }
                | LayerStateSlot::PackedSlab { slab: None, .. }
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
        ensure!(
            tokens <= from.pos,
            "prefix of {tokens} from a state at {}",
            from.pos
        );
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
                    LayerStateSlot::Qsa {
                        k: dk,
                        v: dv,
                        idx_keys: di,
                        blk_keys: db,
                        block_size: d_bs,
                        ..
                    },
                    LayerStateSlot::Qsa {
                        k: sk,
                        v: sv,
                        idx_keys: si,
                        blk_keys: sb,
                        block_size: s_bs,
                        ..
                    },
                ) => {
                    ensure!(
                        d_bs == s_bs,
                        "slot {idx} QSA block_size mismatch ({d_bs} != {s_bs})"
                    );
                    push_kv_prefix_copies(sk, dk, tokens, &mut copies)?;
                    push_kv_prefix_copies(sv, dv, tokens, &mut copies)?;
                    push_row_prefix_copy(si, di, tokens, &mut copies)?;
                    push_row_prefix_copy(sb, db, tokens.div_ceil(*d_bs), &mut copies)?;
                }
                (
                    LayerStateSlot::Mla {
                        latent: dl,
                        pooled: dp,
                        tail_k: dtk,
                        tail_g: dtg,
                        ..
                    },
                    LayerStateSlot::Mla {
                        latent: sl,
                        pooled: sp,
                        tail_k: stk,
                        tail_g: stg,
                        ..
                    },
                ) => {
                    push_row_prefix_copy(sl, dl, tokens, &mut copies)?;
                    push_row_prefix_copy(sp, dp, tokens / 4, &mut copies)?;
                    if copy_recurrent {
                        copy_optional_full(idx, stk.as_ref(), dtk.as_ref(), &mut copies)?;
                        copy_optional_full(idx, stg.as_ref(), dtg.as_ref(), &mut copies)?;
                    }
                }
                (
                    LayerStateSlot::Dsa { k: dk, v: dv, idx: di, .. },
                    LayerStateSlot::Dsa { k: sk, v: sv, idx: si, .. },
                ) => {
                    push_row_prefix_copy(sk, dk, tokens, &mut copies)?;
                    push_row_prefix_copy(sv, dv, tokens, &mut copies)?;
                    push_row_prefix_copy(si, di, tokens, &mut copies)?;
                }
                (
                    LayerStateSlot::Gdn {
                        state: ds,
                        conv: dc,
                        conv_bf16: dcb,
                        ..
                    },
                    LayerStateSlot::Gdn {
                        state: ss,
                        conv: sc,
                        conv_bf16: scb,
                        ..
                    },
                ) => {
                    if copy_recurrent {
                        ensure!(
                            ss.byte_len() == ds.byte_len()
                                && sc.byte_len() == dc.byte_len(),
                            "slot {idx} GDN size mismatch"
                        );
                        copies.push(full_blit(ss, ds));
                        copies.push(full_blit(sc, dc));
                        copy_optional_full(idx, scb.as_ref(), dcb.as_ref(), &mut copies)?;
                    }
                }
                (
                    LayerStateSlot::Gdp { state: ds, conv: dc, .. },
                    LayerStateSlot::Gdp { state: ss, conv: sc, .. },
                ) => {
                    if copy_recurrent {
                        copy_optional_full(idx, ss.as_ref(), ds.as_ref(), &mut copies)?;
                        copy_optional_full(idx, sc.as_ref(), dc.as_ref(), &mut copies)?;
                    }
                }
                (
                    LayerStateSlot::ShortConv { histories: dh, .. },
                    LayerStateSlot::ShortConv { histories: sh, .. },
                ) => {
                    if copy_recurrent {
                        copy_optional_full(idx, sh.as_ref(), dh.as_ref(), &mut copies)?;
                    }
                }
                (
                    LayerStateSlot::PackedSlab {
                        slab: ds,
                        persistent: d_persist,
                        ..
                    },
                    LayerStateSlot::PackedSlab {
                        slab: ss,
                        persistent: s_persist,
                        ..
                    },
                ) => {
                    ensure!(
                        d_persist == s_persist,
                        "slot {idx} PackedSlab persistence mismatch"
                    );
                    if copy_recurrent && *d_persist {
                        copy_optional_full(idx, ss.as_ref(), ds.as_ref(), &mut copies)?;
                    }
                }
                (
                    LayerStateSlot::AuxTensor {
                        tensor: dt,
                        snapshot: d_snap,
                        ..
                    },
                    LayerStateSlot::AuxTensor {
                        tensor: st,
                        snapshot: s_snap,
                        ..
                    },
                ) => {
                    ensure!(
                        d_snap == s_snap,
                        "slot {idx} AuxTensor snapshot flag mismatch"
                    );
                    if copy_recurrent && *d_snap {
                        copy_optional_full(idx, st.as_ref(), dt.as_ref(), &mut copies)?;
                    }
                }
                (LayerStateSlot::None, LayerStateSlot::None)
                | (LayerStateSlot::RingKv { .. }, LayerStateSlot::RingKv { .. })
                | (LayerStateSlot::SharedKv { .. }, LayerStateSlot::SharedKv { .. }) => {}
                _ => bail!("copy_prefix_from slot {idx} kind mismatch"),
            }
        }
        ctx.blit_copy(&copies)
    }

    /// Reads a serialized [`UnifiedSnapshot`] from `r` according to `plans`.
    pub(crate) fn read_snapshot(
        ctx: &MetalContext,
        plans: &[LayerStatePlan],
        max_seq: usize,
        r: &mut dyn Read,
    ) -> Result<UnifiedSnapshot> {
        validate_plans(plans)?;
        let pos = checkpoint::read_position(r, max_seq)?;
        let mut slots = Vec::with_capacity(plans.len());
        for (idx, plan) in plans.iter().enumerate() {
            let snap = match *plan {
                LayerStatePlan::None
                | LayerStatePlan::LinearKv { .. }
                | LayerStatePlan::RowMajorKv { .. }
                | LayerStatePlan::SharedKv { .. }
                | LayerStatePlan::Qsa { .. }
                | LayerStatePlan::Dsa { .. } => SlotSnapshot::None,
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
                LayerStatePlan::RingKv { kv_heads, head_dim, format, window, .. } => {
                    let rows = pos.min(window);
                    let row_sizes = kv_format_row_bytes(format, head_dim)?;
                    let mut buffers = Vec::with_capacity(row_sizes.len() * 2);
                    for _ in 0..2 {
                        for &row_bytes in &row_sizes {
                            let len = kv_heads
                                .checked_mul(rows)
                                .and_then(|n| n.checked_mul(row_bytes))
                                .with_context(|| {
                                    format!("slot {idx} RingKv snapshot size overflow")
                                })?;
                            let mut buf = vec![0u8; len];
                            if len > 0 {
                                r.read_exact(&mut buf)?;
                            }
                            buffers.push(buf);
                        }
                    }
                    SlotSnapshot::Ring { buffers }
                }
                LayerStatePlan::Gdn {
                    qkv_dim,
                    conv_kernel,
                    v_heads,
                    head_dim,
                    ..
                } => {
                    let state_elems = v_heads
                        .checked_mul(head_dim)
                        .and_then(|n| n.checked_mul(head_dim))
                        .with_context(|| format!("slot {idx} GDN state size overflow"))?;
                    let conv_elems = qkv_dim
                        .checked_mul(conv_kernel.saturating_sub(1).max(1))
                        .with_context(|| format!("slot {idx} GDN conv size overflow"))?;
                    let state = checkpoint::read_tensor(ctx, r, state_elems, DType::F32)?;
                    let conv = checkpoint::read_tensor(ctx, r, conv_elems, DType::F32)?;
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
                LayerStatePlan::Mla { idx_dim, window_slots, .. } => {
                    if window_slots > 0 {
                        let elems = window_slots.checked_mul(idx_dim).with_context(
                            || format!("slot {idx} MLA tail size overflow"),
                        )?;
                        let tail_k = checkpoint::read_tensor(ctx, r, elems, DType::F32)?;
                        let tail_g = checkpoint::read_tensor(ctx, r, elems, DType::F32)?;
                        SlotSnapshot::MlaTail { tail_k, tail_g }
                    } else {
                        SlotSnapshot::None
                    }
                }
                LayerStatePlan::Gdp { state_elems, conv_elems } => {
                    let state = (state_elems > 0)
                        .then(|| checkpoint::read_tensor(ctx, r, state_elems, DType::F32))
                        .transpose()?;
                    let conv = (conv_elems > 0)
                        .then(|| checkpoint::read_tensor(ctx, r, conv_elems, DType::F32))
                        .transpose()?;
                    SlotSnapshot::Gdp { state, conv }
                }
                LayerStatePlan::ShortConv { channels, kernel, count } => {
                    let hist_len = kernel.saturating_sub(1);
                    if count > 0 && hist_len > 0 && channels > 0 {
                        let elems = count
                            .checked_mul(hist_len)
                            .and_then(|n| n.checked_mul(channels))
                            .with_context(|| {
                                format!("slot {idx} ShortConv snapshot size overflow")
                            })?;
                        let histories =
                            checkpoint::read_tensor(ctx, r, elems, DType::F32)?;
                        SlotSnapshot::ShortConv { histories }
                    } else {
                        SlotSnapshot::None
                    }
                }
                LayerStatePlan::PackedSlab { bytes, persistent } => {
                    if persistent && bytes > 0 {
                        let (elems, dtype) = packed_slab_layout(bytes);
                        let data = checkpoint::read_tensor(ctx, r, elems, dtype)?;
                        SlotSnapshot::PackedSlab { data }
                    } else {
                        SlotSnapshot::None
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
        expect_layout_end(r, "snapshot")?;
        Ok(UnifiedSnapshot { pos, slots })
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

/// Newly allocated replacement tensors staged during
/// [`UnifiedState::ensure_capacity`].
enum GrownSlot {
    LinearKv { k: KvCache, v: KvCache },
    RowMajorKv { k: Tensor, v: Tensor },
    Qsa { k: KvCache, v: KvCache, idx_keys: Tensor, blk_keys: Tensor },
    Mla { latent: Tensor, pooled: Tensor },
    Dsa { k: Tensor, v: Tensor, idx: Tensor },
}

fn packed_slab_layout(bytes: usize) -> (usize, DType) {
    if bytes.is_multiple_of(4) {
        (bytes / 4, DType::F32)
    } else {
        (bytes, DType::I8)
    }
}

fn gdn_has_conv_bf16(head_dim: usize, conv_kernel: usize) -> bool {
    head_dim == gdn::GDN_HEAD_DIM && conv_kernel == 4
}

fn qsa_block_rows(capacity: usize, block_size: usize) -> usize {
    (capacity / block_size).max(1)
}

fn mla_pooled_rows(capacity: usize) -> usize {
    capacity / 4 + 1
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
    }
}

fn validate_plans(plans: &[LayerStatePlan]) -> Result<()> {
    for (idx, plan) in plans.iter().enumerate() {
        match *plan {
            LayerStatePlan::None => {}
            LayerStatePlan::LinearKv { kv_heads, head_dim, format } => {
                ensure!(
                    kv_heads > 0 && head_dim > 0,
                    "slot {idx} LinearKv requires non-zero kv_heads and head_dim"
                );
                let _ = kv_format_row_bytes(format, head_dim)?;
            }
            LayerStatePlan::RowMajorKv { kv_dim, .. } => {
                ensure!(
                    kv_dim > 0,
                    "slot {idx} RowMajorKv requires non-zero kv_dim"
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
            LayerStatePlan::RingKv {
                kv_heads,
                head_dim,
                format,
                window,
                ring_slots,
            } => {
                ensure!(
                    kv_heads > 0 && head_dim > 0,
                    "slot {idx} RingKv requires non-zero kv_heads and head_dim"
                );
                ensure!(
                    window > 0 && ring_slots >= window,
                    "slot {idx} RingKv requires ring_slots ({ring_slots}) >= window ({window}) > 0"
                );
                let _ = kv_format_row_bytes(format, head_dim)?;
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
            LayerStatePlan::Qsa {
                kv_heads,
                head_dim,
                kv_format,
                idx_dim,
                block_size,
                ..
            } => {
                ensure!(
                    kv_heads > 0 && head_dim > 0 && idx_dim > 0 && block_size > 0,
                    "slot {idx} Qsa requires non-zero kv_heads, head_dim, idx_dim, and block_size"
                );
                let _ = kv_format_row_bytes(kv_format, head_dim)?;
            }
            LayerStatePlan::Mla { comp_dim, idx_dim, .. } => {
                ensure!(
                    comp_dim > 0 && idx_dim > 0,
                    "slot {idx} Mla requires non-zero comp_dim and idx_dim"
                );
            }
            LayerStatePlan::Gdp { .. } => {}
            LayerStatePlan::Dsa { kv_heads, head_dim, idx_dim } => {
                ensure!(
                    kv_heads > 0 && head_dim > 0 && idx_dim > 0,
                    "slot {idx} Dsa requires non-zero kv_heads, head_dim, and idx_dim"
                );
            }
            LayerStatePlan::ShortConv { channels, kernel, count } => {
                if count > 0 && kernel > 1 {
                    ensure!(
                        channels > 0,
                        "slot {idx} ShortConv requires non-zero channels when active"
                    );
                }
            }
            LayerStatePlan::PackedSlab { .. } | LayerStatePlan::AuxTensor { .. } => {}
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

fn pack_ring_kv(
    k: &KvCache,
    v: &KvCache,
    window: usize,
    ring_slots: usize,
    pos: usize,
) -> Vec<Vec<u8>> {
    let ring = Ring { window, slots: ring_slots };
    let rows = pos.min(window);
    let mut buffers = Vec::new();
    for store in k.tensors().chain(v.tensors()) {
        let s = store.shape();
        let (heads, slots, width) = (s[0], s[1], s[2]);
        let row_bytes = width * store.dtype().size();
        let head_packed_bytes = rows * row_bytes;
        let mut buf = vec![0u8; heads * head_packed_bytes];
        if rows > 0 {
            let raw = store.contents();
            for h in 0..heads {
                let src_head = h * slots * row_bytes;
                let dst_head = h * head_packed_bytes;
                for (live_off, packed_off, bytes) in ring.transfers(pos, row_bytes) {
                    let s_lo = src_head + live_off;
                    let d_lo = dst_head + packed_off;
                    buf[d_lo..d_lo + bytes].copy_from_slice(&raw[s_lo..s_lo + bytes]);
                }
            }
        }
        buffers.push(buf);
    }
    buffers
}

fn validate_ring_kv_buffers(
    k: &KvCache,
    v: &KvCache,
    window: usize,
    pos: usize,
    buffers: &[Vec<u8>],
) -> Result<()> {
    let stores: Vec<&Tensor> = k.tensors().chain(v.tensors()).collect();
    ensure!(
        buffers.len() == stores.len(),
        "RingKv snapshot buffer count {} != expected {}",
        buffers.len(),
        stores.len()
    );
    let rows = pos.min(window);
    for (store, buf) in stores.into_iter().zip(buffers) {
        let s = store.shape();
        let expected = s[0] * rows * s[2] * store.dtype().size();
        ensure!(
            buf.len() == expected,
            "RingKv snapshot buffer len {} != expected {expected}",
            buf.len()
        );
    }
    Ok(())
}

fn unpack_ring_kv(
    k: &KvCache,
    v: &KvCache,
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
    for (store, buf) in k.tensors().chain(v.tensors()).zip(buffers) {
        let s = store.shape();
        let (heads, slots, width) = (s[0], s[1], s[2]);
        let row_bytes = width * store.dtype().size();
        let head_packed_bytes = rows * row_bytes;
        for h in 0..heads {
            let dst_head = h * slots * row_bytes;
            let src_head = h * head_packed_bytes;
            for (live_off, packed_off, bytes) in ring.transfers(pos, row_bytes) {
                let src_slice = &buf[src_head + packed_off..src_head + packed_off + bytes];
                // SAFETY: `store` is idle host-visible shared storage and
                // `dst_head + live_off + bytes <= store.byte_len()` holds by
                // `ring.transfers` and `slots >= window`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src_slice.as_ptr(),
                        store.contents_ptr().add(dst_head + live_off),
                        bytes,
                    );
                }
            }
        }
    }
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
