//! Native GPU executor for validated and optimized [`ModelGraphSpec`] graphs.
//!
//! Loads weights directly through [`crate::weights::Loader`] (supporting both
//! MLX 4/6/8-bit affine triples and raw BF16 matrices), allocates per-attention
//! KV caches and reusable scratch buffers on [`MetalContext`], and dispatches
//! Lily's native Vulkan (Borealis) kernels.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context as _, Result, bail, ensure};
use half::bf16;

use crate::gguf::{self, GgmlType, Gguf};
use crate::graph_ir::spec::{
    GraphOp, ModelGraphSpec, expand_layer_template, strip_weight_suffix,
};
use crate::kernels::attention::{self, KvCache, KvFormat};
use crate::kernels::qwen_gguf::QWeight;
use crate::kernels::{
    Rope, elementwise, gdn, gemm, glm53, mlx_ext, moe, norm, quant, qwen_gguf, qwen36,
    skinny,
};
use crate::metal::{ComputePass, MetalContext};
use crate::safetensors::{Checkpoint, SafetensorsDType};
use crate::tensor::{DType, Tensor};
use crate::weights::{GgufLinear, LinearWeights, Loader, QuantMode, QuantWeights};

/// Maximum sequence chunk fed to a single GPU prefill pass. Larger prompts
/// are processed in chunks of at most this size so `skinny` kernels cover
/// short prompts and matrix-unit chunked GDN prefill (`>= 128` rows) runs
/// without allocating massive BF16 dequant staging buffers.
pub(crate) const PREFILL_CHUNK: usize = 256;

/// Scheduling parameters for chunked prefill and batched decode execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillBatchConfig {
    /// Tokens processed per forward chunk (`1..=PREFILL_CHUNK`).
    pub chunk_size: usize,
    /// Optional hint for concurrent decode batching (reserved for callers
    /// batching multiple requests over shared weights).
    pub decode_batch_hint: usize,
}

impl Default for PrefillBatchConfig {
    fn default() -> Self {
        Self { chunk_size: PREFILL_CHUNK, decode_batch_hint: 1 }
    }
}

/// Summary returned by [`GraphRunner::smoke_test`].
#[derive(Clone, Debug)]
pub struct SmokeReport {
    pub prompt_len: usize,
    pub vocab_size: usize,
    pub all_finite: bool,
    /// `(token_id, probability)` sorted descending.
    pub top5: Vec<(u32, f32)>,
}

/// Embedding table storage: raw BF16 (GPU gather), MLX affine, or raw GGUF.
enum EmbedTable {
    Bf16(Tensor),
    Affine(QuantWeights),
    Gguf(QWeight),
}

struct LoadedLayer {
    ops: Vec<LoadedOp>,
}

struct LoadedGdn {
    qkv: LinearWeights,
    gate: LinearWeights,
    alpha: LinearWeights,
    beta: LinearWeights,
    out: LinearWeights,
    /// F32 `[qkv_dim, conv_kernel]` channel-major conv weights for `kernels::qwen36`.
    conv_w_f32_ck: Tensor,
    /// BF16 `[conv_kernel, qkv_dim]` tap-major conv weights for `kernels::gdn`.
    conv_w_bf16_kc: Tensor,
    /// F32 `[v_heads]` `-exp(A_log)` for `kernels::qwen36`.
    ssm_a_neg_exp_f32: Tensor,
    /// F32 `[v_heads]` `A_log` for `kernels::gdn`.
    a_log_f32: Tensor,
    /// F32 `[v_heads]` dt bias for `kernels::qwen36`.
    dt_bias_f32: Tensor,
    /// BF16 `[v_heads]` dt bias for `kernels::gdn`.
    dt_bias_bf16: Tensor,
    /// F32 `[head_dim]` output gated RMSNorm weights.
    norm_w_f32: Tensor,
    /// F32 `[qkv_dim * conv_kernel]` tap-major causal depthwise conv weights (host fallback).
    conv_w: Vec<f32>,
    /// F32 `[v_heads]` raw `ssm_a` parameter as stored in the checkpoint (host fallback).
    ssm_a: Vec<f32>,
    /// F32 `[v_heads]` dt bias (host fallback).
    dt_bias: Vec<f32>,
    /// F32 `[head_dim]` output gated RMSNorm weights (host fallback).
    norm_w: Vec<f32>,
    k_heads: usize,
    v_heads: usize,
    head_dim: usize,
    conv_kernel: usize,
    eps: f32,
    ssm_a_is_neg_exp: bool,
    tiled_key_heads: bool,
}

struct LoadedMoe {
    router: LinearWeights,
    expert_gate: LinearWeights,
    expert_up: LinearWeights,
    expert_down: LinearWeights,
    num_experts: usize,
    top_k: usize,
    intermediate_size: usize,
    norm_topk_prob: bool,
    shared_gate: Option<LinearWeights>,
    shared_up: Option<LinearWeights>,
    shared_down: Option<LinearWeights>,
    shared_expert_gate: Option<LinearWeights>,
}

enum LoadedOp {
    RmsNorm {
        input: String,
        output: String,
        weight: Tensor,
        eps: f32,
        w_bias: f32,
    },
    Linear {
        input: String,
        output: String,
        weight: LinearWeights,
        bias: Option<Tensor>,
    },
    FusedLinear {
        input: String,
        outputs: Vec<(String, usize)>,
        weight: LinearWeights,
        total_out: usize,
    },
    Rope {
        q: String,
        k: String,
        head_dim: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        rot: usize,
    },
    QkNorm {
        q: String,
        k: String,
        q_weight: Tensor,
        k_weight: Tensor,
        head_dim: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        w_bias: f32,
    },
    SplitQGate {
        input: String,
        q: String,
        gate: String,
        num_q_heads: usize,
        head_dim: usize,
    },
    GqaAttention {
        kv_index: usize,
        shared_kv: bool,
        q: String,
        k: String,
        v: String,
        output: String,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        sliding_window: Option<usize>,
        logit_softcap: Option<f32>,
        gate: Option<String>,
    },
    SiluMul {
        gate: String,
        up: String,
        output: String,
    },
    GeluMul {
        gate: String,
        up: String,
        output: String,
    },
    SigmoidMul {
        input: String,
        gate: String,
        output: String,
    },
    SquaredRelu {
        input: String,
        output: String,
        tanh_clamp_scale: Option<f32>,
    },
    GdnBlock {
        gdn_index: usize,
        input: String,
        output: String,
        gdn: Box<LoadedGdn>,
    },
    Add {
        a: String,
        b: String,
        output: String,
    },
    Scale {
        input: String,
        output: String,
        factor: f32,
    },
    MoeBlock {
        input: String,
        output: String,
        moe: Box<LoadedMoe>,
    },
}

pub(crate) struct AttentionState {
    pub(crate) k: KvCache,
    pub(crate) v: KvCache,
    pub(crate) max_seq: usize,
    pub(crate) num_kv_heads: usize,
    pub(crate) head_dim: usize,
}

impl AttentionState {
    pub(crate) fn new(
        ctx: &MetalContext,
        capacity: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let capacity = capacity.max(1);
        let k = KvCache::zeros(ctx, KvFormat::Bf16, num_kv_heads, capacity, head_dim)?;
        let v = KvCache::zeros(ctx, KvFormat::Bf16, num_kv_heads, capacity, head_dim)?;
        Ok(Self { k, v, max_seq: capacity, num_kv_heads, head_dim })
    }

    pub(crate) fn bytes(&self) -> usize {
        self.k.bytes() + self.v.bytes()
    }

    pub(crate) fn k_cache(&self) -> &KvCache {
        &self.k
    }

    pub(crate) fn v_cache(&self) -> &KvCache {
        &self.v
    }

    /// Copies the first `tokens` rows of every KV head from `src` into `self`.
    /// Both caches must have identical `(num_kv_heads, head_dim)` and the GPU
    /// must be idle on both buffers.
    pub(crate) fn copy_prefix_from(&self, src: &Self, tokens: usize) -> Result<()> {
        if tokens == 0 {
            return Ok(());
        }
        ensure!(
            self.num_kv_heads == src.num_kv_heads && self.head_dim == src.head_dim,
            "KV shape mismatch: [{}, {}] vs [{}, {}]",
            self.num_kv_heads,
            self.head_dim,
            src.num_kv_heads,
            src.head_dim
        );
        ensure!(
            tokens <= src.max_seq && tokens <= self.max_seq,
            "KV prefix copy of {tokens} exceeds capacity (src={}, dst={})",
            src.max_seq,
            self.max_seq
        );
        let hd = self.head_dim;
        for h in 0..self.num_kv_heads {
            let src_off = h * src.max_seq * hd;
            let dst_off = h * self.max_seq * hd;
            let k_src = src.k.values.view(src_off, &[tokens, hd])?;
            let k_dst = self.k.values.view(dst_off, &[tokens, hd])?;
            k_dst.write_bytes(k_src.contents())?;
            let v_src = src.v.values.view(src_off, &[tokens, hd])?;
            let v_dst = self.v.values.view(dst_off, &[tokens, hd])?;
            v_dst.write_bytes(v_src.contents())?;
        }
        Ok(())
    }
}

/// Reusable ping-pong activation buffer pool so no GPU kernel ever aliases
/// read-only input with writable output.
pub(crate) struct ActPool {
    max_m: usize,
    /// `(slot_name, width) -> [buf0, buf1]`.
    slots: HashMap<(String, usize), [Tensor; 2]>,
    active: HashMap<String, (usize, usize)>,
}

impl ActPool {
    fn new(max_m: usize) -> Self {
        Self { max_m, slots: HashMap::new(), active: HashMap::new() }
    }

    fn clear_active(&mut self) {
        self.active.clear();
    }

    fn get(&self, name: &str, m: usize) -> Result<Tensor> {
        let &(width, parity) = self
            .active
            .get(name)
            .with_context(|| format!("activation {name:?} is not bound"))?;
        let pair = self
            .slots
            .get(&(name.to_string(), width))
            .with_context(|| format!("activation slot ({name:?}, {width}) missing"))?;
        pair[parity].view(0, &[m, width])
    }

    /// Allocates or retrieves an output buffer guaranteed not to alias any of
    /// `avoid` (the current op's input activation names).
    fn alloc_out(
        &mut self,
        ctx: &MetalContext,
        name: &str,
        width: usize,
        m: usize,
        avoid: &[&str],
    ) -> Result<Tensor> {
        let key = (name.to_string(), width);
        if !self.slots.contains_key(&key) {
            let b0 = Tensor::zeros(ctx, &[self.max_m, width], DType::BF16)?;
            let b1 = Tensor::zeros(ctx, &[self.max_m, width], DType::BF16)?;
            self.slots.insert(key.clone(), [b0, b1]);
        }
        let avoid_same_parity = avoid.iter().find_map(|&inp| {
            (inp == name).then(|| self.active.get(inp).map(|&(_, p)| p)).flatten()
        });
        let parity = match avoid_same_parity {
            Some(p) => 1 - p,
            None => self.active.get(name).map_or(0, |&(_, p)| p),
        };
        let pair = self.slots.get(&key).expect("inserted above");
        let view = pair[parity].view(0, &[m, width])?;
        self.active.insert(name.to_string(), (width, parity));
        Ok(view)
    }
}

/// Per-layer recurrent state for a [`GraphOp::GdnBlock`] layer.
pub(crate) struct GdnState {
    /// FP32 recurrent state `[v_heads, head_dim, head_dim]`.
    pub(crate) state: Tensor,
    /// FP32 causal conv window: `[3, qkv_dim]` for `kernels::qwen36` tiled
    /// layers, or `[qkv_dim, conv_kernel - 1]` for host fallback.
    pub(crate) conv: Tensor,
    /// BF16 causal conv window `[qkv_dim, 3]` channel-major for `kernels::gdn`
    /// when `head_dim == 128 && conv_kernel == 4`.
    pub(crate) conv_bf16: Option<Tensor>,
    pub(crate) qkv_dim: usize,
    pub(crate) conv_len: usize,
    pub(crate) v_heads: usize,
    pub(crate) head_dim: usize,
}

impl GdnState {
    pub(crate) fn new(
        ctx: &MetalContext,
        qkv_dim: usize,
        conv_kernel: usize,
        v_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let conv_len = conv_kernel.saturating_sub(1);
        let conv_bf16 = if head_dim == gdn::GDN_HEAD_DIM && conv_kernel == 4 {
            Some(Tensor::zeros(ctx, &[qkv_dim, 3], DType::BF16)?)
        } else {
            None
        };
        Ok(Self {
            state: Tensor::zeros(ctx, &[v_heads, head_dim, head_dim], DType::F32)?,
            conv: Tensor::zeros(ctx, &[qkv_dim, conv_len.max(1)], DType::F32)?,
            conv_bf16,
            qkv_dim,
            conv_len,
            v_heads,
            head_dim,
        })
    }

    pub(crate) fn state_tensor(&self) -> &Tensor {
        &self.state
    }

    pub(crate) fn conv_tensor(&self) -> &Tensor {
        &self.conv
    }

    pub(crate) fn conv_bf16_tensor(&self) -> Option<&Tensor> {
        self.conv_bf16.as_ref()
    }

    pub(crate) fn reset(&self) -> Result<()> {
        let z_s = vec![0u8; self.state.byte_len()];
        self.state.write_bytes(&z_s)?;
        let z_c = vec![0u8; self.conv.byte_len()];
        self.conv.write_bytes(&z_c)?;
        if let Some(cb) = &self.conv_bf16 {
            let z_cb = vec![0u8; cb.byte_len()];
            cb.write_bytes(&z_cb)?;
        }
        Ok(())
    }

    pub(crate) fn bytes(&self) -> usize {
        self.state.byte_len()
            + self.conv.byte_len()
            + self.conv_bf16.as_ref().map_or(0, Tensor::byte_len)
    }

    pub(crate) fn snapshot_host(&self) -> Result<(Vec<u8>, Vec<u8>)> {
        let mut conv = self.conv.raw_bytes().to_vec();
        if let Some(cb) = &self.conv_bf16 {
            conv.extend_from_slice(cb.raw_bytes());
        }
        Ok((self.state.raw_bytes().to_vec(), conv))
    }

    pub(crate) fn restore_host(
        &self,
        state_bytes: &[u8],
        conv_bytes: &[u8],
    ) -> Result<()> {
        ensure!(
            state_bytes.len() == self.state.byte_len(),
            "GDN state len {} != expected {}",
            state_bytes.len(),
            self.state.byte_len()
        );
        let f32_len = self.conv.byte_len();
        if let Some(cb) = &self.conv_bf16 {
            let expected = f32_len + cb.byte_len();
            ensure!(
                conv_bytes.len() == expected,
                "GDN conv len {} != expected {expected}",
                conv_bytes.len()
            );
            self.state.write_bytes(state_bytes)?;
            self.conv.write_bytes(&conv_bytes[..f32_len])?;
            cb.write_bytes(&conv_bytes[f32_len..])?;
        } else {
            ensure!(
                conv_bytes.len() == f32_len,
                "GDN conv len {} != expected {f32_len}",
                conv_bytes.len()
            );
            self.state.write_bytes(state_bytes)?;
            self.conv.write_bytes(conv_bytes)?;
        }
        Ok(())
    }

    pub(crate) fn copy_from(&self, src: &Self) -> Result<()> {
        ensure!(
            self.qkv_dim == src.qkv_dim
                && self.conv_len == src.conv_len
                && self.v_heads == src.v_heads
                && self.head_dim == src.head_dim,
            "GDN state shape mismatch"
        );
        self.state.write_bytes(src.state.raw_bytes())?;
        self.conv.write_bytes(src.conv.raw_bytes())?;
        if let (Some(dst_cb), Some(src_cb)) = (&self.conv_bf16, &src.conv_bf16) {
            dst_cb.write_bytes(src_cb.raw_bytes())?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default)]
struct GdnScratchCfg {
    has_tiled: bool,
    has_grouped: bool,
    max_qkv_dim: usize,
    max_v_dim: usize,
    max_v_heads: usize,
    max_k_heads: usize,
}

impl GdnScratchCfg {
    #[allow(clippy::too_many_arguments)]
    fn record(
        &mut self,
        qkv_dim: usize,
        v_dim: usize,
        k_heads: usize,
        v_heads: usize,
        head_dim: usize,
        conv_kernel: usize,
        tiled_key_heads: bool,
    ) {
        if head_dim == qwen36::GDN_DIM && conv_kernel == 4 {
            if tiled_key_heads {
                self.has_tiled = true;
            } else {
                self.has_grouped = true;
            }
            self.max_qkv_dim = self.max_qkv_dim.max(qkv_dim);
            self.max_v_dim = self.max_v_dim.max(v_dim);
            self.max_v_heads = self.max_v_heads.max(v_heads);
            self.max_k_heads = self.max_k_heads.max(k_heads);
        }
    }
}

#[derive(Clone, Debug, Default)]
struct MoeScratchCfg {
    max_experts: usize,
    max_topk: usize,
    max_inter: usize,
    max_shared_inter: usize,
    /// `(max_pairs, max_experts, down_cols, hidden)` keyed by unique `(down_cols, hidden)`.
    gguf_groups: Vec<(usize, usize, usize, usize)>,
}

impl MoeScratchCfg {
    fn record(&mut self, moe: &LoadedMoe, hidden: usize) {
        self.max_experts = self.max_experts.max(moe.num_experts);
        self.max_topk = self.max_topk.max(moe.top_k);
        self.max_inter = self.max_inter.max(moe.intermediate_size);
        if let Some(sg) = &moe.shared_gate {
            self.max_shared_inter = self.max_shared_inter.max(sg.out_features());
        }
        if let (LinearWeights::Gguf(g), LinearWeights::Gguf(u), LinearWeights::Gguf(d)) =
            (&moe.expert_gate, &moe.expert_up, &moe.expert_down)
            && g.parts.len() == 1
            && u.parts.len() == 1
            && d.parts.len() == 1
            && moe.num_experts <= 512
        {
            let (gq, dq) = (&g.parts[0], &d.parts[0]);
            if qwen_gguf::moe_grouped_supports(gq.ty, dq.ty)
                || qwen_gguf::moe_grouped_sgemm_supports(gq.ty, dq.ty)
            {
                let pairs = PREFILL_CHUNK * moe.top_k;
                if let Some(entry) = self
                    .gguf_groups
                    .iter_mut()
                    .find(|e| e.2 == dq.cols && e.3 == hidden)
                {
                    entry.0 = entry.0.max(pairs);
                    entry.1 = entry.1.max(moe.num_experts);
                } else {
                    self.gguf_groups.push((pairs, moe.num_experts, dq.cols, hidden));
                }
            }
        }
    }
}

struct GdnTiledScratch {
    qkv_f32: Tensor,
    gate_f32: Tensor,
    alpha_f32: Tensor,
    beta_f32: Tensor,
    c_f32: Tensor,
    o_f32: Tensor,
    y_f32: Tensor,
    y_bf16: Tensor,
    /// Optional staging for `qwen36::gdn` chunked WY matrix-unit prefill.
    gchunk: Option<[Tensor; 5]>,
    gchunk_max_m: usize,
}

struct GdnGroupedScratch {
    qkv_bf16: Tensor,
    conv_out_bf16: Tensor,
    conv_win_out_bf16: Tensor,
    gate_bf16: Tensor,
    alpha_bf16: Tensor,
    beta_bf16: Tensor,
    y_bf16: Tensor,
    qk_norm_bf16: Tensor,
    decay_f32: Tensor,
    beta_f32: Tensor,
}

struct GdnScratch {
    tiled: Option<GdnTiledScratch>,
    grouped: Option<GdnGroupedScratch>,
}

impl GdnScratch {
    fn new(ctx: &MetalContext, cfg: &GdnScratchCfg, max_m: usize) -> Result<Self> {
        let tiled = if cfg.has_tiled {
            let (gchunk, gchunk_max_m) = if max_m >= qwen36::GDN_CHUNK_MIN_ROWS
                && cfg.max_k_heads > 0
                && cfg.max_v_heads > 0
                && ctx.matrix_units()
            {
                let shapes =
                    qwen36::gdn_chunk_shapes(max_m, cfg.max_k_heads, cfg.max_v_heads);
                let t = |i: usize| Tensor::zeros(ctx, &[shapes[i].0], shapes[i].1);
                (Some([t(0)?, t(1)?, t(2)?, t(3)?, t(4)?]), max_m)
            } else {
                (None, 0)
            };
            Some(GdnTiledScratch {
                qkv_f32: Tensor::zeros(
                    ctx,
                    &[PREFILL_CHUNK * cfg.max_qkv_dim],
                    DType::F32,
                )?,
                gate_f32: Tensor::zeros(
                    ctx,
                    &[PREFILL_CHUNK * cfg.max_v_dim],
                    DType::F32,
                )?,
                alpha_f32: Tensor::zeros(
                    ctx,
                    &[PREFILL_CHUNK * cfg.max_v_heads],
                    DType::F32,
                )?,
                beta_f32: Tensor::zeros(
                    ctx,
                    &[PREFILL_CHUNK * cfg.max_v_heads],
                    DType::F32,
                )?,
                c_f32: Tensor::zeros(
                    ctx,
                    &[PREFILL_CHUNK * cfg.max_qkv_dim],
                    DType::F32,
                )?,
                o_f32: Tensor::zeros(
                    ctx,
                    &[PREFILL_CHUNK * cfg.max_v_dim],
                    DType::F32,
                )?,
                y_f32: Tensor::zeros(
                    ctx,
                    &[PREFILL_CHUNK * cfg.max_v_dim],
                    DType::F32,
                )?,
                y_bf16: Tensor::zeros(
                    ctx,
                    &[PREFILL_CHUNK, cfg.max_v_dim],
                    DType::BF16,
                )?,
                gchunk,
                gchunk_max_m,
            })
        } else {
            None
        };
        let grouped = if cfg.has_grouped {
            Some(GdnGroupedScratch {
                qkv_bf16: Tensor::zeros(
                    ctx,
                    &[PREFILL_CHUNK, cfg.max_qkv_dim],
                    DType::BF16,
                )?,
                conv_out_bf16: Tensor::zeros(
                    ctx,
                    &[PREFILL_CHUNK, cfg.max_qkv_dim],
                    DType::BF16,
                )?,
                conv_win_out_bf16: Tensor::zeros(
                    ctx,
                    &[cfg.max_qkv_dim, 3],
                    DType::BF16,
                )?,
                gate_bf16: Tensor::zeros(
                    ctx,
                    &[PREFILL_CHUNK, cfg.max_v_dim],
                    DType::BF16,
                )?,
                alpha_bf16: Tensor::zeros(
                    ctx,
                    &[PREFILL_CHUNK, cfg.max_v_heads],
                    DType::BF16,
                )?,
                beta_bf16: Tensor::zeros(
                    ctx,
                    &[PREFILL_CHUNK, cfg.max_v_heads],
                    DType::BF16,
                )?,
                y_bf16: Tensor::zeros(
                    ctx,
                    &[PREFILL_CHUNK, cfg.max_v_dim],
                    DType::BF16,
                )?,
                qk_norm_bf16: Tensor::zeros(
                    ctx,
                    &[PREFILL_CHUNK, 2 * cfg.max_k_heads * gdn::GDN_HEAD_DIM],
                    DType::BF16,
                )?,
                decay_f32: Tensor::zeros(
                    ctx,
                    &[PREFILL_CHUNK, cfg.max_v_heads],
                    DType::F32,
                )?,
                beta_f32: Tensor::zeros(
                    ctx,
                    &[PREFILL_CHUNK, cfg.max_v_heads],
                    DType::F32,
                )?,
            })
        } else {
            None
        };
        Ok(Self { tiled, grouped })
    }
}

struct MoeScratch {
    router_logits: Tensor,
    topk_idx: Tensor,
    topk_scores: Tensor,
    expert_act: Tensor,
    shared_buf: Tensor,
    shared_zero_buf: Tensor,
    shared_gate_f32: Tensor,
    shared_gate_open: Tensor,
    shared_g: Option<Tensor>,
    shared_u: Option<Tensor>,
    shared_a: Option<Tensor>,
    gguf_groups: Vec<((usize, usize), qwen_gguf::MoeGroupScratch)>,
}

impl MoeScratch {
    fn new(ctx: &MetalContext, cfg: &MoeScratchCfg, h: usize) -> Result<Self> {
        let e = cfg.max_experts.max(1);
        let k = cfg.max_topk.max(1);
        let inter = cfg.max_inter.max(1);
        let (shared_g, shared_u, shared_a) = if cfg.max_shared_inter > 0 {
            let si = cfg.max_shared_inter;
            (
                Some(Tensor::zeros(ctx, &[PREFILL_CHUNK, si], DType::BF16)?),
                Some(Tensor::zeros(ctx, &[PREFILL_CHUNK, si], DType::BF16)?),
                Some(Tensor::zeros(ctx, &[PREFILL_CHUNK, si], DType::BF16)?),
            )
        } else {
            (None, None, None)
        };
        let mut gguf_groups = Vec::with_capacity(cfg.gguf_groups.len());
        for &(pairs, experts, down_cols, hidden) in &cfg.gguf_groups {
            let sc = qwen_gguf::MoeGroupScratch::new(
                ctx, pairs, experts, down_cols, hidden,
            )?;
            gguf_groups.push(((down_cols, hidden), sc));
        }
        Ok(Self {
            router_logits: Tensor::zeros(ctx, &[PREFILL_CHUNK, e], DType::F32)?,
            topk_idx: Tensor::zeros(ctx, &[PREFILL_CHUNK, k], DType::U32)?,
            topk_scores: Tensor::zeros(ctx, &[PREFILL_CHUNK, k], DType::F32)?,
            expert_act: Tensor::zeros(ctx, &[PREFILL_CHUNK * k, inter], DType::BF16)?,
            shared_buf: Tensor::zeros(ctx, &[PREFILL_CHUNK, h], DType::BF16)?,
            shared_zero_buf: Tensor::zeros(ctx, &[PREFILL_CHUNK, h], DType::BF16)?,
            shared_gate_f32: Tensor::zeros(ctx, &[PREFILL_CHUNK], DType::F32)?,
            shared_gate_open: Tensor::from_f32(
                ctx,
                &vec![20.0f32; PREFILL_CHUNK],
                &[PREFILL_CHUNK],
            )?,
            shared_g,
            shared_u,
            shared_a,
            gguf_groups,
        })
    }

    fn gguf_group(
        &self,
        down_cols: usize,
        hidden: usize,
    ) -> Option<&qwen_gguf::MoeGroupScratch> {
        self.gguf_groups
            .iter()
            .find(|((dc, hi), _)| *dc == down_cols && *hi == hidden)
            .map(|(_, sc)| sc)
    }
}

/// Loaded immutable weights and compiled schedule for a [`ModelGraphSpec`],
/// shared by [`GraphRunner`] and [`crate::graph_ir::GraphModel`].
pub(crate) struct LoadedGraph {
    pub(crate) spec: ModelGraphSpec,
    pub(crate) checkpoint_id: String,
    pub(crate) spec_hash: String,
    embed: EmbedTable,
    final_norm: Tensor,
    lm_head: Option<LinearWeights>,
    layers: Vec<LoadedLayer>,
    /// `(num_kv_heads, head_dim)` for each unique KV cache in layer order.
    pub(crate) kv_shapes: Vec<(usize, usize)>,
    /// `(qkv_dim, conv_kernel, v_heads, head_dim)` for each `GdnBlock` layer.
    pub(crate) gdn_shapes: Vec<(usize, usize, usize, usize)>,
    pub(crate) max_nq: usize,
    pub(crate) max_hd: usize,
    pub(crate) max_dequant_elems: usize,
    pub(crate) max_linear_k: usize,
    pub(crate) max_fused_out: usize,
    gdn_scratch_cfg: Option<GdnScratchCfg>,
    moe_scratch_cfg: Option<MoeScratchCfg>,
}

/// Mutable per-engine execution workspace (reusable across sessions).
pub(crate) struct ExecScratch {
    splits: usize,
    split_partials: Tensor,
    split_stats: Tensor,
    dequant_scratch: Tensor,
    fused_scratch: Tensor,
    ids_buf: Tensor,
    embed_host_buf: Vec<bf16>,
    final_norm_out: Tensor,
    gdn: Option<GdnScratch>,
    moe: Option<MoeScratch>,
    acts: ActPool,
}

impl ExecScratch {
    pub(crate) fn new(
        ctx: &MetalContext,
        graph: &LoadedGraph,
        max_seq: usize,
    ) -> Result<Self> {
        let max_seq = max_seq.max(1);
        let max_m = max_seq.clamp(1, PREFILL_CHUNK);
        let splits = attention::sdpa_split_scratch_splits(max_seq).max(1);
        let h = graph.spec.dims.hidden_size;
        let gdn = match &graph.gdn_scratch_cfg {
            Some(cfg) => Some(GdnScratch::new(ctx, cfg, max_m)?),
            None => None,
        };
        let moe = match &graph.moe_scratch_cfg {
            Some(cfg) => Some(MoeScratch::new(ctx, cfg, h)?),
            None => None,
        };
        let mut dequant_bytes = graph.max_dequant_elems.max(1).saturating_mul(2);
        #[cfg(target_os = "linux")]
        if ctx.matrix16_int8() && graph.max_linear_k > 0 {
            let k_q4 = (graph.max_linear_k + 255) & !255;
            let k_q8 = (graph.max_linear_k + 31) & !31;
            if let Some(need) =
                qwen_gguf::gemm_q4_k_i8_scratch_bytes(PREFILL_CHUNK, k_q4)
            {
                dequant_bytes = dequant_bytes.max(need);
            }
            if let Some(need) =
                qwen_gguf::gemm_q8_0_i8_scratch_bytes(PREFILL_CHUNK, k_q8)
            {
                dequant_bytes = dequant_bytes.max(need);
            }
        }
        let dequant_elems = dequant_bytes.div_ceil(2);
        Ok(Self {
            splits,
            split_partials: Tensor::zeros(
                ctx,
                &[graph.max_nq * splits * graph.max_hd],
                DType::F32,
            )?,
            split_stats: Tensor::zeros(ctx, &[graph.max_nq * splits * 2], DType::F32)?,
            dequant_scratch: Tensor::zeros(ctx, &[dequant_elems], DType::BF16)?,
            fused_scratch: Tensor::zeros(
                ctx,
                &[PREFILL_CHUNK, graph.max_fused_out.max(1)],
                DType::BF16,
            )?,
            ids_buf: Tensor::zeros(ctx, &[PREFILL_CHUNK], DType::U32)?,
            embed_host_buf: Vec::new(),
            final_norm_out: Tensor::zeros(ctx, &[1, h], DType::BF16)?,
            gdn,
            moe,
            acts: ActPool::new(PREFILL_CHUNK),
        })
    }

    pub(crate) fn ensure_splits(
        &mut self,
        ctx: &MetalContext,
        graph: &LoadedGraph,
        max_seq: usize,
    ) -> Result<()> {
        let needed = attention::sdpa_split_scratch_splits(max_seq.max(1)).max(1);
        if needed <= self.splits {
            return Ok(());
        }
        self.split_partials =
            Tensor::zeros(ctx, &[graph.max_nq * needed * graph.max_hd], DType::F32)?;
        self.split_stats =
            Tensor::zeros(ctx, &[graph.max_nq * needed * 2], DType::F32)?;
        self.splits = needed;
        Ok(())
    }
}

/// GPU executor for any validated [`ModelGraphSpec`].
pub struct GraphRunner {
    ctx: Arc<MetalContext>,
    graph: LoadedGraph,
    max_seq: usize,
    pos: usize,
    kv_caches: Vec<AttentionState>,
    gdn_states: Vec<GdnState>,
    exec: ExecScratch,
    logits_buf: Tensor,
}

impl LoadedGraph {
    /// Loads all weights described by `spec` from `ckpt` onto `ctx`.
    pub(crate) fn load(
        ctx: &MetalContext,
        ckpt: Checkpoint,
        spec: &ModelGraphSpec,
    ) -> Result<Self> {
        let loader = Loader::new(
            ctx,
            ckpt,
            crate::config::QuantizationConfig { group_size: 64, bits: 4 },
            &[],
            Box::new(|_| 4),
        )
        .with_inferred_bits();
        #[cfg(target_os = "linux")]
        let loader = loader.with_native_ext_bits();

        let h = spec.dims.hidden_size;
        let vocab = spec.dims.vocab_size;

        // Load embeddings (BF16 or MLX affine).
        let embed_base = strip_weight_suffix(&spec.embeddings.embed_tokens);
        let embed = if loader
            .checkpoint()
            .meta(&format!("{embed_base}.scales"))
            .is_some()
        {
            match loader.linear(&[embed_base], h)? {
                LinearWeights::Affine(qw) => {
                    ensure!(
                        qw.out_features() == vocab && qw.in_features() == h,
                        "embed_tokens shape [{}, {}] != [{vocab}, {h}]",
                        qw.out_features(),
                        qw.in_features()
                    );
                    EmbedTable::Affine(qw)
                }
                LinearWeights::Gguf(_) => {
                    bail!("unexpected non-affine embed_tokens")
                }
            }
        } else {
            let w_name = format!("{embed_base}.weight");
            let meta = loader
                .checkpoint()
                .meta(&w_name)
                .with_context(|| format!("tensor {w_name} not in checkpoint"))?;
            ensure!(
                matches!(meta.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16),
                "embed_tokens must be BF16 or F16, got {:?}",
                meta.dtype
            );
            let t = loader.tensor_bf16(&w_name)?;
            ensure!(
                t.shape() == [vocab, h],
                "embed_tokens must have shape [{vocab}, {h}], got {:?}",
                t.shape()
            );
            EmbedTable::Bf16(t)
        };

        let final_norm = load_norm_bf16(ctx, &loader, &spec.embeddings.final_norm)?;

        let lm_head = if let Some(ref head_name) = spec.embeddings.lm_head {
            let base = strip_weight_suffix(head_name);
            Some(load_linear_any(ctx, &loader, &[base], vocab, h)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(spec.dims.num_layers);
        let mut kv_shapes = Vec::new();
        let mut layer_to_kv: HashMap<usize, usize> = HashMap::new();
        let mut gdn_shapes = Vec::new();
        let mut max_dequant_elems = h * h;
        let mut max_linear_k = h;
        let mut max_fused_out = 1usize;
        let mut max_nq = spec.dims.num_attention_heads;
        let mut max_hd = spec.dims.head_dim;
        let mut gdn_scratch_cfg = GdnScratchCfg::default();
        let mut moe_scratch_cfg = MoeScratchCfg::default();
        let mut has_gdn = false;
        let mut has_moe = false;

        for (layer_idx, tpl_name) in spec.layer_schedule.iter().enumerate() {
            let ops_spec = spec.layer_templates.get(tpl_name).with_context(|| {
                format!("layer {layer_idx}: unknown template {tpl_name:?}")
            })?;
            let mut ops = Vec::with_capacity(ops_spec.len());
            for op in ops_spec {
                let loaded = match op {
                    GraphOp::RmsNorm { input, output, weight, eps, zero_centered } => {
                        let full = expand_layer_template(weight, layer_idx);
                        let w = load_norm_bf16(ctx, &loader, &full)?;
                        LoadedOp::RmsNorm {
                            input: input.clone(),
                            output: output.clone(),
                            weight: w,
                            eps: *eps,
                            w_bias: if *zero_centered { 1.0 } else { 0.0 },
                        }
                    }
                    GraphOp::Linear {
                        input,
                        output,
                        weight,
                        bias,
                        out_features,
                        in_features,
                    } => {
                        let full = expand_layer_template(weight, layer_idx);
                        let base = strip_weight_suffix(&full);
                        max_linear_k = max_linear_k.max(*in_features);
                        let w = load_linear_any(
                            ctx,
                            &loader,
                            &[base],
                            *out_features,
                            *in_features,
                        )?;
                        if matches!(w, LinearWeights::Affine(_)) {
                            max_dequant_elems =
                                max_dequant_elems.max(out_features * in_features);
                        }
                        let b = if let Some(b_tpl) = bias {
                            let b_full = expand_layer_template(b_tpl, layer_idx);
                            Some(load_norm_bf16(ctx, &loader, &b_full)?)
                        } else {
                            None
                        };
                        LoadedOp::Linear {
                            input: input.clone(),
                            output: output.clone(),
                            weight: w,
                            bias: b,
                        }
                    }
                    GraphOp::FusedLinear { input, outputs, weights, in_features } => {
                        let expanded: Vec<String> = weights
                            .iter()
                            .map(|w| {
                                strip_weight_suffix(&expand_layer_template(
                                    w, layer_idx,
                                ))
                                .to_string()
                            })
                            .collect();
                        let bases: Vec<&str> =
                            expanded.iter().map(String::as_str).collect();
                        let total_out: usize = outputs.iter().map(|(_, n)| *n).sum();
                        max_fused_out = max_fused_out.max(total_out);
                        max_linear_k = max_linear_k.max(*in_features);
                        let w = load_linear_any(
                            ctx,
                            &loader,
                            &bases,
                            total_out,
                            *in_features,
                        )?;
                        if matches!(w, LinearWeights::Affine(_)) {
                            max_dequant_elems =
                                max_dequant_elems.max(total_out * in_features);
                        }
                        LoadedOp::FusedLinear {
                            input: input.clone(),
                            outputs: outputs.clone(),
                            weight: w,
                            total_out,
                        }
                    }
                    GraphOp::Rope {
                        q,
                        k,
                        head_dim,
                        num_q_heads,
                        num_kv_heads,
                        partial_rotary_factor,
                    } => {
                        let rot_raw = ((*head_dim as f32) * partial_rotary_factor)
                            .round() as usize;
                        let rot = (rot_raw & !1).clamp(2.min(*head_dim), *head_dim);
                        LoadedOp::Rope {
                            q: q.clone(),
                            k: k.clone(),
                            head_dim: *head_dim,
                            num_q_heads: *num_q_heads,
                            num_kv_heads: *num_kv_heads,
                            rot,
                        }
                    }
                    GraphOp::QkNorm {
                        q,
                        k,
                        q_weight,
                        k_weight,
                        head_dim,
                        num_q_heads,
                        num_kv_heads,
                        eps,
                        zero_centered,
                    } => {
                        let qw = load_norm_bf16(
                            ctx,
                            &loader,
                            &expand_layer_template(q_weight, layer_idx),
                        )?;
                        let kw = load_norm_bf16(
                            ctx,
                            &loader,
                            &expand_layer_template(k_weight, layer_idx),
                        )?;
                        LoadedOp::QkNorm {
                            q: q.clone(),
                            k: k.clone(),
                            q_weight: qw,
                            k_weight: kw,
                            head_dim: *head_dim,
                            num_q_heads: *num_q_heads,
                            num_kv_heads: *num_kv_heads,
                            eps: *eps,
                            w_bias: if *zero_centered { 1.0 } else { 0.0 },
                        }
                    }
                    GraphOp::SplitQGate { input, q, gate, num_q_heads, head_dim } => {
                        LoadedOp::SplitQGate {
                            input: input.clone(),
                            q: q.clone(),
                            gate: gate.clone(),
                            num_q_heads: *num_q_heads,
                            head_dim: *head_dim,
                        }
                    }
                    GraphOp::GqaAttention {
                        q,
                        k,
                        v,
                        output,
                        num_q_heads,
                        num_kv_heads,
                        head_dim,
                        scale,
                        sliding_window,
                        logit_softcap,
                        gate,
                        kv_source_layer,
                    } => {
                        let (kv_index, shared_kv) = if let Some(src) = kv_source_layer {
                            let idx = *layer_to_kv.get(src).with_context(|| {
                                format!(
                                    "layer {layer_idx}: kv_source_layer {src} has no KV cache"
                                )
                            })?;
                            (idx, true)
                        } else {
                            let idx = kv_shapes.len();
                            kv_shapes.push((*num_kv_heads, *head_dim));
                            layer_to_kv.insert(layer_idx, idx);
                            (idx, false)
                        };
                        max_nq = max_nq.max(*num_q_heads);
                        max_hd = max_hd.max(*head_dim);
                        LoadedOp::GqaAttention {
                            kv_index,
                            shared_kv,
                            q: q.clone(),
                            k: k.clone(),
                            v: v.clone(),
                            output: output.clone(),
                            num_q_heads: *num_q_heads,
                            num_kv_heads: *num_kv_heads,
                            head_dim: *head_dim,
                            scale: scale
                                .unwrap_or_else(|| 1.0 / (*head_dim as f32).sqrt()),
                            sliding_window: *sliding_window,
                            logit_softcap: *logit_softcap,
                            gate: gate.clone(),
                        }
                    }
                    GraphOp::SiluMul { gate, up, output } => LoadedOp::SiluMul {
                        gate: gate.clone(),
                        up: up.clone(),
                        output: output.clone(),
                    },
                    GraphOp::GeluMul { gate, up, output } => LoadedOp::GeluMul {
                        gate: gate.clone(),
                        up: up.clone(),
                        output: output.clone(),
                    },
                    GraphOp::SigmoidMul { input, gate, output } => {
                        LoadedOp::SigmoidMul {
                            input: input.clone(),
                            gate: gate.clone(),
                            output: output.clone(),
                        }
                    }
                    GraphOp::SquaredRelu { input, output, tanh_clamp_scale } => {
                        LoadedOp::SquaredRelu {
                            input: input.clone(),
                            output: output.clone(),
                            tanh_clamp_scale: *tanh_clamp_scale,
                        }
                    }
                    GraphOp::GdnBlock {
                        input,
                        output,
                        qkv_weight,
                        gate_weight,
                        alpha_weight,
                        beta_weight,
                        out_weight,
                        conv_weight,
                        ssm_a,
                        dt_bias,
                        norm_weight,
                        k_heads,
                        v_heads,
                        head_dim,
                        conv_kernel,
                        eps,
                        ssm_a_is_neg_exp,
                        tiled_key_heads,
                    } => {
                        let qkv_dim = (2 * k_heads + v_heads) * head_dim;
                        let v_dim = v_heads * head_dim;
                        let gdn_index = gdn_shapes.len();
                        gdn_shapes.push((qkv_dim, *conv_kernel, *v_heads, *head_dim));
                        has_gdn = true;
                        gdn_scratch_cfg.record(
                            qkv_dim,
                            v_dim,
                            *k_heads,
                            *v_heads,
                            *head_dim,
                            *conv_kernel,
                            *tiled_key_heads,
                        );
                        let qkv_f = expand_layer_template(qkv_weight, layer_idx);
                        let gate_f = expand_layer_template(gate_weight, layer_idx);
                        let alpha_f = expand_layer_template(alpha_weight, layer_idx);
                        let beta_f = expand_layer_template(beta_weight, layer_idx);
                        let out_f = expand_layer_template(out_weight, layer_idx);
                        let qkv = load_linear_any(
                            ctx,
                            &loader,
                            &[strip_weight_suffix(&qkv_f)],
                            qkv_dim,
                            h,
                        )?;
                        let gate = load_linear_any(
                            ctx,
                            &loader,
                            &[strip_weight_suffix(&gate_f)],
                            v_dim,
                            h,
                        )?;
                        let alpha = load_linear_any(
                            ctx,
                            &loader,
                            &[strip_weight_suffix(&alpha_f)],
                            *v_heads,
                            h,
                        )?;
                        let beta = load_linear_any(
                            ctx,
                            &loader,
                            &[strip_weight_suffix(&beta_f)],
                            *v_heads,
                            h,
                        )?;
                        let out = load_linear_any(
                            ctx,
                            &loader,
                            &[strip_weight_suffix(&out_f)],
                            h,
                            v_dim,
                        )?;
                        max_linear_k = max_linear_k.max(v_dim);
                        let conv_name = expand_layer_template(conv_weight, layer_idx);
                        let conv_meta =
                            loader.checkpoint().meta(&conv_name).or_else(|| {
                                loader.checkpoint().meta(&format!("{conv_name}.weight"))
                            });
                        let conv_is_channel_major = conv_meta.is_some_and(|meta| {
                            let non_one: Vec<usize> = meta
                                .shape
                                .iter()
                                .copied()
                                .filter(|&d| d != 1)
                                .collect();
                            non_one == [qkv_dim, *conv_kernel]
                        });
                        let conv_w =
                            load_norm_bf16(ctx, &loader, &conv_name)?.to_f32()?;
                        let ssm_a = load_norm_bf16(
                            ctx,
                            &loader,
                            &expand_layer_template(ssm_a, layer_idx),
                        )?
                        .to_f32()?;
                        let dt_bias = load_norm_bf16(
                            ctx,
                            &loader,
                            &expand_layer_template(dt_bias, layer_idx),
                        )?
                        .to_f32()?;
                        let norm_w = load_norm_bf16(
                            ctx,
                            &loader,
                            &expand_layer_template(norm_weight, layer_idx),
                        )?
                        .to_f32()?;
                        let gdn = build_loaded_gdn(
                            ctx,
                            qkv,
                            gate,
                            alpha,
                            beta,
                            out,
                            conv_w,
                            conv_is_channel_major,
                            ssm_a,
                            dt_bias,
                            norm_w,
                            *k_heads,
                            *v_heads,
                            *head_dim,
                            *conv_kernel,
                            *eps,
                            *ssm_a_is_neg_exp,
                            *tiled_key_heads,
                        )?;
                        LoadedOp::GdnBlock {
                            gdn_index,
                            input: input.clone(),
                            output: output.clone(),
                            gdn: Box::new(gdn),
                        }
                    }
                    GraphOp::Add { a, b, output } => LoadedOp::Add {
                        a: a.clone(),
                        b: b.clone(),
                        output: output.clone(),
                    },
                    GraphOp::Scale { input, output, factor } => LoadedOp::Scale {
                        input: input.clone(),
                        output: output.clone(),
                        factor: *factor,
                    },
                    GraphOp::MoeBlock {
                        input,
                        output,
                        router_weight,
                        gate_weight,
                        up_weight,
                        down_weight,
                        num_experts,
                        top_k,
                        intermediate_size,
                        norm_topk_prob,
                        shared_gate_weight,
                        shared_up_weight,
                        shared_down_weight,
                        shared_expert_gate,
                    } => {
                        let r_base = strip_weight_suffix(&expand_layer_template(
                            router_weight,
                            layer_idx,
                        ))
                        .to_string();
                        let g_base = strip_weight_suffix(&expand_layer_template(
                            gate_weight,
                            layer_idx,
                        ))
                        .to_string();
                        let u_base = strip_weight_suffix(&expand_layer_template(
                            up_weight, layer_idx,
                        ))
                        .to_string();
                        let d_base = strip_weight_suffix(&expand_layer_template(
                            down_weight,
                            layer_idx,
                        ))
                        .to_string();
                        let router =
                            load_linear_any(ctx, &loader, &[&r_base], *num_experts, h)?;
                        let expert_gate = load_linear_any(
                            ctx,
                            &loader,
                            &[&g_base],
                            num_experts * intermediate_size,
                            h,
                        )?;
                        let expert_up = load_linear_any(
                            ctx,
                            &loader,
                            &[&u_base],
                            num_experts * intermediate_size,
                            h,
                        )?;
                        let expert_down = load_linear_any(
                            ctx,
                            &loader,
                            &[&d_base],
                            num_experts * h,
                            *intermediate_size,
                        )?;
                        max_linear_k = max_linear_k.max(*intermediate_size);

                        let (shared_gate, shared_up, shared_down) = match (
                            shared_gate_weight,
                            shared_up_weight,
                            shared_down_weight,
                        ) {
                            (Some(sg), Some(su), Some(sd)) => {
                                let sg_f = expand_layer_template(sg, layer_idx);
                                let su_f = expand_layer_template(su, layer_idx);
                                let sd_f = expand_layer_template(sd, layer_idx);
                                let sg_b = strip_weight_suffix(&sg_f);
                                let su_b = strip_weight_suffix(&su_f);
                                let sd_b = strip_weight_suffix(&sd_f);
                                let s_inter = loader
                                    .checkpoint()
                                    .meta(&format!("{sg_b}.weight"))
                                    .map(|m| {
                                        m.shape[..m.shape.len() - 1].iter().product()
                                    })
                                    .unwrap_or(*intermediate_size);
                                max_linear_k = max_linear_k.max(s_inter);
                                (
                                    Some(load_linear_any(
                                        ctx,
                                        &loader,
                                        &[sg_b],
                                        s_inter,
                                        h,
                                    )?),
                                    Some(load_linear_any(
                                        ctx,
                                        &loader,
                                        &[su_b],
                                        s_inter,
                                        h,
                                    )?),
                                    Some(load_linear_any(
                                        ctx,
                                        &loader,
                                        &[sd_b],
                                        h,
                                        s_inter,
                                    )?),
                                )
                            }
                            _ => (None, None, None),
                        };
                        let shared_expert_gate = match shared_expert_gate {
                            Some(seg) => {
                                let seg_f = expand_layer_template(seg, layer_idx);
                                let seg_b = strip_weight_suffix(&seg_f);
                                Some(load_linear_any(ctx, &loader, &[seg_b], 1, h)?)
                            }
                            None => None,
                        };

                        let loaded_moe = LoadedMoe {
                            router,
                            expert_gate,
                            expert_up,
                            expert_down,
                            num_experts: *num_experts,
                            top_k: *top_k,
                            intermediate_size: *intermediate_size,
                            norm_topk_prob: *norm_topk_prob,
                            shared_gate,
                            shared_up,
                            shared_down,
                            shared_expert_gate,
                        };
                        has_moe = true;
                        moe_scratch_cfg.record(&loaded_moe, h);
                        LoadedOp::MoeBlock {
                            input: input.clone(),
                            output: output.clone(),
                            moe: Box::new(loaded_moe),
                        }
                    }
                };
                ops.push(loaded);
            }
            layers.push(LoadedLayer { ops });
        }

        let shards: BTreeSet<&Path> = loader
            .checkpoint()
            .names()
            .filter_map(|n| loader.checkpoint().meta(n).map(|m| m.shard()))
            .collect();
        let checkpoint_id = if shards.is_empty() {
            compute_checkpoint_id(&spec.name, spec.dims.num_layers as u64, 0)
        } else {
            shards_checkpoint_id(&shards, &spec.name)
        };
        let spec_hash = compute_spec_hash(spec)?;
        drop(loader);
        Ok(Self {
            spec: spec.clone(),
            checkpoint_id,
            spec_hash,
            embed,
            final_norm,
            lm_head,
            layers,
            kv_shapes,
            gdn_shapes,
            max_nq,
            max_hd,
            max_dequant_elems,
            max_linear_k,
            max_fused_out,
            gdn_scratch_cfg: has_gdn.then_some(gdn_scratch_cfg),
            moe_scratch_cfg: has_moe.then_some(moe_scratch_cfg),
        })
    }

    /// Loads all weights described by `spec` directly from a GGUF file onto `ctx`.
    pub(crate) fn load_gguf(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
    ) -> Result<Self> {
        let h = spec.dims.hidden_size;
        let vocab = spec.dims.vocab_size;

        let embed_q =
            load_gguf_qweight(ctx, gguf, &spec.embeddings.embed_tokens, vocab, h)?;
        let embed = EmbedTable::Gguf(embed_q);
        let final_norm = load_gguf_norm_bf16(ctx, gguf, &spec.embeddings.final_norm)?;
        let lm_head = match &spec.embeddings.lm_head {
            Some(name) => Some(LinearWeights::Gguf(GgufLinear {
                parts: vec![load_gguf_qweight(ctx, gguf, name, vocab, h)?],
            })),
            None => None,
        };

        let mut layers = Vec::with_capacity(spec.dims.num_layers);
        let mut kv_shapes = Vec::new();
        let mut layer_to_kv: HashMap<usize, usize> = HashMap::new();
        let mut gdn_shapes = Vec::new();
        let mut max_dequant_elems = h * h;
        let mut max_linear_k = h;
        let mut max_fused_out = 1usize;
        let mut max_nq = spec.dims.num_attention_heads;
        let mut max_hd = spec.dims.head_dim;
        let mut gdn_scratch_cfg = GdnScratchCfg::default();
        let mut moe_scratch_cfg = MoeScratchCfg::default();
        let mut has_gdn = false;
        let mut has_moe = false;

        for (layer_idx, tpl_name) in spec.layer_schedule.iter().enumerate() {
            let ops_spec = spec.layer_templates.get(tpl_name).with_context(|| {
                format!("layer {layer_idx}: unknown template {tpl_name:?}")
            })?;
            let mut ops = Vec::with_capacity(ops_spec.len());
            for op in ops_spec {
                let loaded = match op {
                    GraphOp::RmsNorm { input, output, weight, eps, zero_centered } => {
                        let w = load_gguf_norm_bf16(
                            ctx,
                            gguf,
                            &expand_layer_template(weight, layer_idx),
                        )?;
                        LoadedOp::RmsNorm {
                            input: input.clone(),
                            output: output.clone(),
                            weight: w,
                            eps: *eps,
                            w_bias: if *zero_centered { 1.0 } else { 0.0 },
                        }
                    }
                    GraphOp::Linear {
                        input,
                        output,
                        weight,
                        bias,
                        out_features,
                        in_features,
                    } => {
                        let q = load_gguf_qweight(
                            ctx,
                            gguf,
                            &expand_layer_template(weight, layer_idx),
                            *out_features,
                            *in_features,
                        )?;
                        max_linear_k = max_linear_k.max(*in_features);
                        max_dequant_elems =
                            max_dequant_elems.max(out_features * in_features);
                        let b = if let Some(b_tpl) = bias {
                            Some(load_gguf_norm_bf16(
                                ctx,
                                gguf,
                                &expand_layer_template(b_tpl, layer_idx),
                            )?)
                        } else {
                            None
                        };
                        LoadedOp::Linear {
                            input: input.clone(),
                            output: output.clone(),
                            weight: LinearWeights::Gguf(GgufLinear { parts: vec![q] }),
                            bias: b,
                        }
                    }
                    GraphOp::FusedLinear { input, outputs, weights, in_features } => {
                        ensure!(
                            outputs.len() == weights.len() && !outputs.is_empty(),
                            "layer {layer_idx}: fused_linear must have equal non-empty outputs and weights"
                        );
                        let total_out: usize = outputs.iter().map(|(_, n)| *n).sum();
                        max_fused_out = max_fused_out.max(total_out);
                        max_linear_k = max_linear_k.max(*in_features);
                        let mut parts = Vec::with_capacity(weights.len());
                        for ((_, out_f), w) in outputs.iter().zip(weights.iter()) {
                            max_dequant_elems =
                                max_dequant_elems.max(out_f * in_features);
                            parts.push(load_gguf_qweight(
                                ctx,
                                gguf,
                                &expand_layer_template(w, layer_idx),
                                *out_f,
                                *in_features,
                            )?);
                        }
                        ensure!(
                            parts.len() == outputs.len(),
                            "layer {layer_idx}: fused_linear loaded {} parts for {} outputs",
                            parts.len(),
                            outputs.len()
                        );
                        LoadedOp::FusedLinear {
                            input: input.clone(),
                            outputs: outputs.clone(),
                            weight: LinearWeights::Gguf(GgufLinear { parts }),
                            total_out,
                        }
                    }
                    GraphOp::Rope {
                        q,
                        k,
                        head_dim,
                        num_q_heads,
                        num_kv_heads,
                        partial_rotary_factor,
                    } => {
                        let rot_raw = ((*head_dim as f32) * partial_rotary_factor)
                            .round() as usize;
                        let rot = (rot_raw & !1).clamp(2.min(*head_dim), *head_dim);
                        LoadedOp::Rope {
                            q: q.clone(),
                            k: k.clone(),
                            head_dim: *head_dim,
                            num_q_heads: *num_q_heads,
                            num_kv_heads: *num_kv_heads,
                            rot,
                        }
                    }
                    GraphOp::QkNorm {
                        q,
                        k,
                        q_weight,
                        k_weight,
                        head_dim,
                        num_q_heads,
                        num_kv_heads,
                        eps,
                        zero_centered,
                    } => {
                        let qw = load_gguf_norm_bf16(
                            ctx,
                            gguf,
                            &expand_layer_template(q_weight, layer_idx),
                        )?;
                        let kw = load_gguf_norm_bf16(
                            ctx,
                            gguf,
                            &expand_layer_template(k_weight, layer_idx),
                        )?;
                        LoadedOp::QkNorm {
                            q: q.clone(),
                            k: k.clone(),
                            q_weight: qw,
                            k_weight: kw,
                            head_dim: *head_dim,
                            num_q_heads: *num_q_heads,
                            num_kv_heads: *num_kv_heads,
                            eps: *eps,
                            w_bias: if *zero_centered { 1.0 } else { 0.0 },
                        }
                    }
                    GraphOp::SplitQGate { input, q, gate, num_q_heads, head_dim } => {
                        LoadedOp::SplitQGate {
                            input: input.clone(),
                            q: q.clone(),
                            gate: gate.clone(),
                            num_q_heads: *num_q_heads,
                            head_dim: *head_dim,
                        }
                    }
                    GraphOp::GqaAttention {
                        q,
                        k,
                        v,
                        output,
                        num_q_heads,
                        num_kv_heads,
                        head_dim,
                        scale,
                        sliding_window,
                        logit_softcap,
                        gate,
                        kv_source_layer,
                    } => {
                        let (kv_index, shared_kv) = if let Some(src) = kv_source_layer {
                            let idx = *layer_to_kv.get(src).with_context(|| {
                                format!(
                                    "layer {layer_idx}: kv_source_layer {src} has no KV cache"
                                )
                            })?;
                            (idx, true)
                        } else {
                            let idx = kv_shapes.len();
                            kv_shapes.push((*num_kv_heads, *head_dim));
                            layer_to_kv.insert(layer_idx, idx);
                            (idx, false)
                        };
                        max_nq = max_nq.max(*num_q_heads);
                        max_hd = max_hd.max(*head_dim);
                        LoadedOp::GqaAttention {
                            kv_index,
                            shared_kv,
                            q: q.clone(),
                            k: k.clone(),
                            v: v.clone(),
                            output: output.clone(),
                            num_q_heads: *num_q_heads,
                            num_kv_heads: *num_kv_heads,
                            head_dim: *head_dim,
                            scale: scale
                                .unwrap_or_else(|| 1.0 / (*head_dim as f32).sqrt()),
                            sliding_window: *sliding_window,
                            logit_softcap: *logit_softcap,
                            gate: gate.clone(),
                        }
                    }
                    GraphOp::SiluMul { gate, up, output } => LoadedOp::SiluMul {
                        gate: gate.clone(),
                        up: up.clone(),
                        output: output.clone(),
                    },
                    GraphOp::GeluMul { gate, up, output } => LoadedOp::GeluMul {
                        gate: gate.clone(),
                        up: up.clone(),
                        output: output.clone(),
                    },
                    GraphOp::SigmoidMul { input, gate, output } => {
                        LoadedOp::SigmoidMul {
                            input: input.clone(),
                            gate: gate.clone(),
                            output: output.clone(),
                        }
                    }
                    GraphOp::SquaredRelu { input, output, tanh_clamp_scale } => {
                        LoadedOp::SquaredRelu {
                            input: input.clone(),
                            output: output.clone(),
                            tanh_clamp_scale: *tanh_clamp_scale,
                        }
                    }
                    GraphOp::Add { a, b, output } => LoadedOp::Add {
                        a: a.clone(),
                        b: b.clone(),
                        output: output.clone(),
                    },
                    GraphOp::Scale { input, output, factor } => LoadedOp::Scale {
                        input: input.clone(),
                        output: output.clone(),
                        factor: *factor,
                    },
                    GraphOp::GdnBlock {
                        input,
                        output,
                        qkv_weight,
                        gate_weight,
                        alpha_weight,
                        beta_weight,
                        out_weight,
                        conv_weight,
                        ssm_a,
                        dt_bias,
                        norm_weight,
                        k_heads,
                        v_heads,
                        head_dim,
                        conv_kernel,
                        eps,
                        ssm_a_is_neg_exp,
                        tiled_key_heads,
                    } => {
                        let qkv_dim = (2 * k_heads + v_heads) * head_dim;
                        let v_dim = v_heads * head_dim;
                        let gdn_index = gdn_shapes.len();
                        gdn_shapes.push((qkv_dim, *conv_kernel, *v_heads, *head_dim));
                        has_gdn = true;
                        gdn_scratch_cfg.record(
                            qkv_dim,
                            v_dim,
                            *k_heads,
                            *v_heads,
                            *head_dim,
                            *conv_kernel,
                            *tiled_key_heads,
                        );
                        let qkv = LinearWeights::Gguf(GgufLinear {
                            parts: vec![load_gguf_qweight(
                                ctx,
                                gguf,
                                &expand_layer_template(qkv_weight, layer_idx),
                                qkv_dim,
                                h,
                            )?],
                        });
                        let gate = LinearWeights::Gguf(GgufLinear {
                            parts: vec![load_gguf_qweight(
                                ctx,
                                gguf,
                                &expand_layer_template(gate_weight, layer_idx),
                                v_dim,
                                h,
                            )?],
                        });
                        let alpha = LinearWeights::Gguf(GgufLinear {
                            parts: vec![load_gguf_qweight(
                                ctx,
                                gguf,
                                &expand_layer_template(alpha_weight, layer_idx),
                                *v_heads,
                                h,
                            )?],
                        });
                        let beta = LinearWeights::Gguf(GgufLinear {
                            parts: vec![load_gguf_qweight(
                                ctx,
                                gguf,
                                &expand_layer_template(beta_weight, layer_idx),
                                *v_heads,
                                h,
                            )?],
                        });
                        let out = LinearWeights::Gguf(GgufLinear {
                            parts: vec![load_gguf_qweight(
                                ctx,
                                gguf,
                                &expand_layer_template(out_weight, layer_idx),
                                h,
                                v_dim,
                            )?],
                        });
                        max_linear_k = max_linear_k.max(v_dim);
                        max_dequant_elems = max_dequant_elems
                            .max(qkv_dim * h)
                            .max(v_dim * h)
                            .max(h * v_dim);
                        let conv_resolved = resolve_gguf_name(
                            gguf,
                            &expand_layer_template(conv_weight, layer_idx),
                        );
                        let conv_info =
                            gguf.require(&conv_resolved).with_context(|| {
                                format!("missing GGUF tensor {conv_resolved}")
                            })?;
                        let conv_is_ck = conv_info.dims.len() == 2
                            && conv_info.dims[0] == *conv_kernel as u64
                            && conv_info.dims[1] == qkv_dim as u64;
                        let conv_w = load_gguf_f32_vec(gguf, &conv_resolved)?;
                        let ssm_a = load_gguf_f32_vec(
                            gguf,
                            &expand_layer_template(ssm_a, layer_idx),
                        )?;
                        let dt_bias = load_gguf_f32_vec(
                            gguf,
                            &expand_layer_template(dt_bias, layer_idx),
                        )?;
                        let norm_w = load_gguf_f32_vec(
                            gguf,
                            &expand_layer_template(norm_weight, layer_idx),
                        )?;
                        let gdn = build_loaded_gdn(
                            ctx,
                            qkv,
                            gate,
                            alpha,
                            beta,
                            out,
                            conv_w,
                            conv_is_ck,
                            ssm_a,
                            dt_bias,
                            norm_w,
                            *k_heads,
                            *v_heads,
                            *head_dim,
                            *conv_kernel,
                            *eps,
                            *ssm_a_is_neg_exp,
                            *tiled_key_heads,
                        )?;
                        LoadedOp::GdnBlock {
                            gdn_index,
                            input: input.clone(),
                            output: output.clone(),
                            gdn: Box::new(gdn),
                        }
                    }
                    GraphOp::MoeBlock {
                        input,
                        output,
                        router_weight,
                        gate_weight,
                        up_weight,
                        down_weight,
                        num_experts,
                        top_k,
                        intermediate_size,
                        norm_topk_prob,
                        shared_gate_weight,
                        shared_up_weight,
                        shared_down_weight,
                        shared_expert_gate,
                    } => {
                        let router = LinearWeights::Gguf(GgufLinear {
                            parts: vec![load_gguf_qweight(
                                ctx,
                                gguf,
                                &expand_layer_template(router_weight, layer_idx),
                                *num_experts,
                                h,
                            )?],
                        });
                        let expert_gate = LinearWeights::Gguf(GgufLinear {
                            parts: vec![load_gguf_qweight(
                                ctx,
                                gguf,
                                &expand_layer_template(gate_weight, layer_idx),
                                num_experts * intermediate_size,
                                h,
                            )?],
                        });
                        let expert_up = LinearWeights::Gguf(GgufLinear {
                            parts: vec![load_gguf_qweight(
                                ctx,
                                gguf,
                                &expand_layer_template(up_weight, layer_idx),
                                num_experts * intermediate_size,
                                h,
                            )?],
                        });
                        let expert_down = LinearWeights::Gguf(GgufLinear {
                            parts: vec![load_gguf_qweight(
                                ctx,
                                gguf,
                                &expand_layer_template(down_weight, layer_idx),
                                num_experts * h,
                                *intermediate_size,
                            )?],
                        });
                        max_linear_k = max_linear_k.max(*intermediate_size);
                        max_dequant_elems = max_dequant_elems.max(num_experts * h);
                        let (shared_gate, shared_up, shared_down) = match (
                            shared_gate_weight,
                            shared_up_weight,
                            shared_down_weight,
                        ) {
                            (Some(sg), Some(su), Some(sd)) => {
                                let sg_f = expand_layer_template(sg, layer_idx);
                                let sg_r = resolve_gguf_name(gguf, &sg_f);
                                let s_inter = gguf
                                    .tensor(&sg_r)
                                    .map_or(*intermediate_size, |t| t.rows());
                                max_linear_k = max_linear_k.max(s_inter);
                                max_dequant_elems =
                                    max_dequant_elems.max(s_inter * h).max(h * s_inter);
                                (
                                    Some(LinearWeights::Gguf(GgufLinear {
                                        parts: vec![load_gguf_qweight(
                                            ctx, gguf, &sg_f, s_inter, h,
                                        )?],
                                    })),
                                    Some(LinearWeights::Gguf(GgufLinear {
                                        parts: vec![load_gguf_qweight(
                                            ctx,
                                            gguf,
                                            &expand_layer_template(su, layer_idx),
                                            s_inter,
                                            h,
                                        )?],
                                    })),
                                    Some(LinearWeights::Gguf(GgufLinear {
                                        parts: vec![load_gguf_qweight(
                                            ctx,
                                            gguf,
                                            &expand_layer_template(sd, layer_idx),
                                            h,
                                            s_inter,
                                        )?],
                                    })),
                                )
                            }
                            _ => (None, None, None),
                        };
                        let shared_expert_gate = match shared_expert_gate {
                            Some(seg) => Some(LinearWeights::Gguf(GgufLinear {
                                parts: vec![load_gguf_qweight(
                                    ctx,
                                    gguf,
                                    &expand_layer_template(seg, layer_idx),
                                    1,
                                    h,
                                )?],
                            })),
                            None => None,
                        };
                        let loaded_moe = LoadedMoe {
                            router,
                            expert_gate,
                            expert_up,
                            expert_down,
                            num_experts: *num_experts,
                            top_k: *top_k,
                            intermediate_size: *intermediate_size,
                            norm_topk_prob: *norm_topk_prob,
                            shared_gate,
                            shared_up,
                            shared_down,
                            shared_expert_gate,
                        };
                        has_moe = true;
                        moe_scratch_cfg.record(&loaded_moe, h);
                        LoadedOp::MoeBlock {
                            input: input.clone(),
                            output: output.clone(),
                            moe: Box::new(loaded_moe),
                        }
                    }
                };
                ops.push(loaded);
            }
            layers.push(LoadedLayer { ops });
        }

        let checkpoint_id = path_checkpoint_id(&gguf.path, &spec.name);
        let spec_hash = compute_spec_hash(spec)?;
        Ok(Self {
            spec: spec.clone(),
            checkpoint_id,
            spec_hash,
            embed,
            final_norm,
            lm_head,
            layers,
            kv_shapes,
            gdn_shapes,
            max_nq,
            max_hd,
            max_dequant_elems,
            max_linear_k,
            max_fused_out,
            gdn_scratch_cfg: has_gdn.then_some(gdn_scratch_cfg),
            moe_scratch_cfg: has_moe.then_some(moe_scratch_cfg),
        })
    }

    /// Validates, optimizes, and loads a bare `.gguf` file using `spec` without
    /// requiring a sidecar `lily-graph.json`.
    pub fn load_gguf_with_spec(
        ctx: &MetalContext,
        gguf_path: &Path,
        spec: ModelGraphSpec,
    ) -> Result<Self> {
        let gguf = Gguf::open(gguf_path)?;
        let validated = crate::graph_ir::validate::validate_spec_gguf(&spec, &gguf)
            .map_err(|report| {
                anyhow::anyhow!(
                    "invalid spec for {}: {}",
                    gguf_path.display(),
                    report.to_repair_prompt()
                )
            })?;
        let (opt, _report) =
            crate::graph_ir::optimize::optimize_spec_gguf(&validated.spec, &gguf);
        Self::load_gguf(ctx, &gguf, &opt)
    }

    /// Short hex identifier derived from checkpoint path and file metadata.
    pub(crate) fn checkpoint_id(&self) -> &str {
        &self.checkpoint_id
    }

    /// Short hex identifier derived from the serialized [`ModelGraphSpec`].
    pub(crate) fn spec_hash(&self) -> &str {
        &self.spec_hash
    }

    /// Collects every unique backing weight buffer owned by this graph (for `WeightPin`).
    pub(crate) fn weight_buffers(&self) -> Vec<crate::metal::Buffer> {
        fn push_tensor(
            seen: &mut HashSet<usize>,
            out: &mut Vec<crate::metal::Buffer>,
            t: &Tensor,
        ) {
            let b = t.shared_buffer();
            let key = b.contents().as_ptr() as usize;
            if seen.insert(key) {
                out.push(b);
            }
        }
        fn push_linear(
            seen: &mut HashSet<usize>,
            out: &mut Vec<crate::metal::Buffer>,
            w: &LinearWeights,
        ) {
            match w {
                LinearWeights::Affine(qw) => {
                    push_tensor(seen, out, &qw.codes);
                    push_tensor(seen, out, &qw.scales);
                    push_tensor(seen, out, &qw.biases);
                }
                LinearWeights::Gguf(gw) => {
                    for p in &gw.parts {
                        push_tensor(seen, out, &p.t);
                    }
                }
            }
        }
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        match &self.embed {
            EmbedTable::Bf16(t) => push_tensor(&mut seen, &mut out, t),
            EmbedTable::Affine(qw) => {
                push_tensor(&mut seen, &mut out, &qw.codes);
                push_tensor(&mut seen, &mut out, &qw.scales);
                push_tensor(&mut seen, &mut out, &qw.biases);
            }
            EmbedTable::Gguf(q) => push_tensor(&mut seen, &mut out, &q.t),
        }
        push_tensor(&mut seen, &mut out, &self.final_norm);
        if let Some(lm) = &self.lm_head {
            push_linear(&mut seen, &mut out, lm);
        }
        for layer in &self.layers {
            for op in &layer.ops {
                match op {
                    LoadedOp::RmsNorm { weight, .. } => {
                        push_tensor(&mut seen, &mut out, weight)
                    }
                    LoadedOp::Linear { weight, bias, .. } => {
                        push_linear(&mut seen, &mut out, weight);
                        if let Some(b) = bias {
                            push_tensor(&mut seen, &mut out, b);
                        }
                    }
                    LoadedOp::FusedLinear { weight, .. } => {
                        push_linear(&mut seen, &mut out, weight)
                    }
                    LoadedOp::QkNorm { q_weight, k_weight, .. } => {
                        push_tensor(&mut seen, &mut out, q_weight);
                        push_tensor(&mut seen, &mut out, k_weight);
                    }
                    LoadedOp::GdnBlock { gdn, .. } => {
                        push_linear(&mut seen, &mut out, &gdn.qkv);
                        push_linear(&mut seen, &mut out, &gdn.gate);
                        push_linear(&mut seen, &mut out, &gdn.alpha);
                        push_linear(&mut seen, &mut out, &gdn.beta);
                        push_linear(&mut seen, &mut out, &gdn.out);
                        push_tensor(&mut seen, &mut out, &gdn.conv_w_f32_ck);
                        push_tensor(&mut seen, &mut out, &gdn.conv_w_bf16_kc);
                        push_tensor(&mut seen, &mut out, &gdn.ssm_a_neg_exp_f32);
                        push_tensor(&mut seen, &mut out, &gdn.a_log_f32);
                        push_tensor(&mut seen, &mut out, &gdn.dt_bias_f32);
                        push_tensor(&mut seen, &mut out, &gdn.dt_bias_bf16);
                        push_tensor(&mut seen, &mut out, &gdn.norm_w_f32);
                    }
                    LoadedOp::MoeBlock { moe, .. } => {
                        push_linear(&mut seen, &mut out, &moe.router);
                        push_linear(&mut seen, &mut out, &moe.expert_gate);
                        push_linear(&mut seen, &mut out, &moe.expert_up);
                        push_linear(&mut seen, &mut out, &moe.expert_down);
                        if let Some(w) = &moe.shared_gate {
                            push_linear(&mut seen, &mut out, w);
                        }
                        if let Some(w) = &moe.shared_up {
                            push_linear(&mut seen, &mut out, w);
                        }
                        if let Some(w) = &moe.shared_down {
                            push_linear(&mut seen, &mut out, w);
                        }
                        if let Some(w) = &moe.shared_expert_gate {
                            push_linear(&mut seen, &mut out, w);
                        }
                    }
                    LoadedOp::Rope { .. }
                    | LoadedOp::SplitQGate { .. }
                    | LoadedOp::GqaAttention { .. }
                    | LoadedOp::SiluMul { .. }
                    | LoadedOp::GeluMul { .. }
                    | LoadedOp::SigmoidMul { .. }
                    | LoadedOp::SquaredRelu { .. }
                    | LoadedOp::Add { .. }
                    | LoadedOp::Scale { .. } => {}
                }
            }
        }
        out
    }

    /// Runs a single chunk (`1..=PREFILL_CHUNK` tokens) against caller-owned KV
    /// caches and execution scratch, committing and waiting before returning.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_chunk(
        &self,
        ctx: &MetalContext,
        kv_caches: &mut [AttentionState],
        gdn_states: &mut [GdnState],
        pos: &mut usize,
        exec: &mut ExecScratch,
        logits_buf: &Tensor,
        tokens: &[u32],
        need_logits: bool,
    ) -> Result<()> {
        let mut pass = None;
        self.forward_chunk_pass(
            ctx,
            kv_caches,
            gdn_states,
            pos,
            exec,
            logits_buf,
            tokens,
            need_logits,
            &mut pass,
        )?;
        flush_pass(&mut pass)
    }

    /// Encodes a single chunk (`1..=PREFILL_CHUNK` tokens) into one reusable
    /// concurrent [`ComputePass`], only flushing to the host on ops that
    /// genuinely lack a GPU kernel (e.g. unsupported GGUF quant types or tiny
    /// synthetic test dims).
    ///
    /// On return, any still-open GPU work remains encoded in `pass` with a
    /// trailing [`ComputePass::memory_barrier`] so callers (such as
    /// [`crate::graph_ir::GraphModel`]) can append GPU sampling and commit the
    /// entire step in a single command buffer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_chunk_pass<'a>(
        &self,
        ctx: &'a MetalContext,
        kv_caches: &mut [AttentionState],
        gdn_states: &mut [GdnState],
        pos: &mut usize,
        exec: &mut ExecScratch,
        logits_buf: &Tensor,
        tokens: &[u32],
        need_logits: bool,
        pass: &mut Option<ComputePass<'a>>,
    ) -> Result<()> {
        let m = tokens.len();
        ensure!(
            m > 0 && m <= PREFILL_CHUNK,
            "chunk len {m} out of 1..={PREFILL_CHUNK}"
        );
        // Ensure no prior GPU work touches scratch buffers before host writes.
        flush_pass(pass)?;
        let base_pos = *pos;
        let h = self.spec.dims.hidden_size;
        let vocab = self.spec.dims.vocab_size;
        for &tok in tokens {
            ensure!((tok as usize) < vocab, "token id {tok} out of vocab {vocab}");
        }
        exec.acts.clear_active();

        // 1. Token embedding lookup -> activation "x" [m, h].
        let x_init = exec.acts.alloc_out(ctx, "x", h, m, &[])?;
        match &self.embed {
            EmbedTable::Bf16(table) => {
                let ids = exec.ids_buf.view(0, &[m])?;
                ids.write_bytes(bytemuck::cast_slice(tokens))?;
                let p = open_pass(ctx, pass)?;
                elementwise::gather_rows_bf16(ctx, p, table, &ids, &x_init)?;
                p.memory_barrier()?;
            }
            EmbedTable::Affine(qw) => {
                exec.embed_host_buf.resize(m * h, bf16::from_f32(0.0));
                for (r, &tok) in tokens.iter().enumerate() {
                    ensure!(
                        (tok as usize) < qw.out_features(),
                        "token id {tok} out of vocab {}",
                        qw.out_features()
                    );
                    dequant_affine_row_into(
                        qw,
                        tok as usize,
                        &mut exec.embed_host_buf[r * h..(r + 1) * h],
                    )?;
                }
                x_init
                    .write_bytes(bytemuck::cast_slice(&exec.embed_host_buf[..m * h]))?;
            }
            EmbedTable::Gguf(q) => {
                let gpu_ok = matches!(
                    q.ty,
                    GgmlType::Bf16
                        | GgmlType::Q8_0
                        | GgmlType::Q6K
                        | GgmlType::Q5K
                        | GgmlType::Q4K
                        | GgmlType::Iq4Nl
                ) && (q.ty == GgmlType::Bf16 || q.cols.is_multiple_of(32));
                if gpu_ok {
                    let ids = exec.ids_buf.view(0, &[m])?;
                    ids.write_bytes(bytemuck::cast_slice(tokens))?;
                    let p = open_pass(ctx, pass)?;
                    qwen_gguf::embed_bf16(ctx, p, q, &ids, &x_init, m)?;
                    p.memory_barrier()?;
                } else {
                    exec.embed_host_buf.resize(m * h, bf16::from_f32(0.0));
                    let mut row_f32 = vec![0.0f32; h];
                    for (r, &tok) in tokens.iter().enumerate() {
                        ensure!(
                            (tok as usize) < q.rows,
                            "token id {tok} out of vocab {}",
                            q.rows
                        );
                        let start = (tok as usize) * q.row_bytes;
                        let raw = &q.t.raw_bytes()[start..start + q.row_bytes];
                        gguf::dequantize(q.ty, raw, &mut row_f32)?;
                        for (dst, &src) in exec.embed_host_buf[r * h..(r + 1) * h]
                            .iter_mut()
                            .zip(&row_f32)
                        {
                            *dst = bf16::from_f32(src);
                        }
                    }
                    x_init.write_bytes(bytemuck::cast_slice(
                        &exec.embed_host_buf[..m * h],
                    ))?;
                }
            }
        }

        // 2. Execute each layer in schedule order.
        for layer in &self.layers {
            for op in &layer.ops {
                match op {
                    LoadedOp::RmsNorm { input, output, weight, eps, w_bias } => {
                        let inp = exec.acts.get(input, m)?;
                        let width = inp.shape()[1];
                        let out =
                            exec.acts.alloc_out(ctx, output, width, m, &[input])?;
                        let p = open_pass(ctx, pass)?;
                        norm::rmsnorm_bf16(ctx, p, &inp, weight, &out, *eps, *w_bias)?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::Linear { input, output, weight, bias } => {
                        let inp = exec.acts.get(input, m)?;
                        let out_f = weight.out_features();
                        let out =
                            exec.acts.alloc_out(ctx, output, out_f, m, &[input])?;
                        if linear_uses_gpu_for(
                            ctx,
                            weight,
                            &inp,
                            m,
                            out.dtype(),
                            exec.dequant_scratch.byte_len(),
                        ) {
                            let p = open_pass(ctx, pass)?;
                            dispatch_linear(
                                ctx,
                                p,
                                weight,
                                &inp,
                                &out,
                                m,
                                &exec.dequant_scratch,
                            )?;
                            p.memory_barrier()?;
                        } else {
                            flush_pass(pass)?;
                            dispatch_linear_host(weight, &inp, &out, m)?;
                        }
                        if let Some(b) = bias {
                            let p = open_pass(ctx, pass)?;
                            elementwise::add_bias_rows_bf16(ctx, p, &out, b, m, out_f)?;
                            p.memory_barrier()?;
                        }
                    }
                    LoadedOp::FusedLinear { input, outputs, weight, total_out } => {
                        let inp = exec.acts.get(input, m)?;
                        let mut out_tensors = Vec::with_capacity(outputs.len());
                        for (out_name, out_f) in outputs {
                            out_tensors.push(exec.acts.alloc_out(
                                ctx,
                                out_name,
                                *out_f,
                                m,
                                &[input],
                            )?);
                        }
                        let scratch_bytes = exec.dequant_scratch.byte_len();
                        if let LinearWeights::Gguf(gw) = weight
                            && gw.parts.len() == out_tensors.len()
                            && gw.parts.iter().zip(&out_tensors).all(|(part, dst)| {
                                qweight_route(
                                    ctx,
                                    part,
                                    &inp,
                                    m,
                                    dst.dtype(),
                                    scratch_bytes,
                                )
                                .is_some()
                            })
                        {
                            let p = open_pass(ctx, pass)?;
                            let all_gemv = m <= qwen_gguf::GEMV_MAX_ROWS_CMAT
                                && gw.parts.iter().zip(&out_tensors).all(
                                    |(part, dst)| {
                                        qweight_route(
                                            ctx,
                                            part,
                                            &inp,
                                            m,
                                            dst.dtype(),
                                            scratch_bytes,
                                        ) == Some(GgufRoute::Gemv)
                                    },
                                );
                            let dispatched_grouped = if all_gemv {
                                let sets: Vec<(&QWeight, &Tensor)> =
                                    gw.parts.iter().zip(&out_tensors).collect();
                                dispatch_gguf_gemv_grouped(ctx, p, &inp, &sets, m)?;
                                true
                            } else {
                                false
                            };
                            #[cfg(target_os = "linux")]
                            let dispatched_i8 = if !dispatched_grouped
                                && ctx.matrix_units()
                                && m > qwen_gguf::GEMV_MAX_ROWS_CMAT
                            {
                                let all_q4k = gw.parts.iter().zip(&out_tensors).all(
                                    |(part, dst)| {
                                        qweight_route(
                                            ctx,
                                            part,
                                            &inp,
                                            m,
                                            dst.dtype(),
                                            scratch_bytes,
                                        ) == Some(GgufRoute::I8Q4k)
                                    },
                                );
                                let all_q8_0 = !all_q4k
                                    && gw.parts.iter().zip(&out_tensors).all(
                                        |(part, dst)| {
                                            qweight_route(
                                                ctx,
                                                part,
                                                &inp,
                                                m,
                                                dst.dtype(),
                                                scratch_bytes,
                                            ) == Some(GgufRoute::I8Q8_0)
                                        },
                                    );
                                if all_q4k || all_q8_0 {
                                    let sets: Vec<(&[QWeight], &Tensor)> = gw
                                        .parts
                                        .iter()
                                        .zip(&out_tensors)
                                        .map(|(part, dst)| {
                                            (std::slice::from_ref(part), dst)
                                        })
                                        .collect();
                                    if all_q4k {
                                        qwen_gguf::gemm_q4_k_i8_sets(
                                            ctx,
                                            p,
                                            &inp,
                                            &sets,
                                            &exec.dequant_scratch,
                                        )?;
                                    } else {
                                        qwen_gguf::gemm_q8_0_i8_sets(
                                            ctx,
                                            p,
                                            &inp,
                                            &sets,
                                            &exec.dequant_scratch,
                                        )?;
                                    }
                                    true
                                } else {
                                    false
                                }
                            } else {
                                false
                            };
                            #[cfg(not(target_os = "linux"))]
                            let dispatched_i8 = false;
                            if !dispatched_grouped && !dispatched_i8 {
                                let last_idx = gw.parts.len().saturating_sub(1);
                                for (i, (part, dst)) in
                                    gw.parts.iter().zip(&out_tensors).enumerate()
                                {
                                    let route = dispatch_qweight(
                                        ctx,
                                        p,
                                        part,
                                        &inp,
                                        dst,
                                        m,
                                        &exec.dequant_scratch,
                                    )?;
                                    if i < last_idx && route_uses_dequant_scratch(route)
                                    {
                                        p.level_barrier(&[dst])?;
                                    }
                                }
                            }
                            p.memory_barrier()?;
                        } else {
                            let fused_out =
                                exec.fused_scratch.view(0, &[m, *total_out])?;
                            let dst_refs: Vec<&Tensor> = out_tensors.iter().collect();
                            if linear_uses_gpu_for(
                                ctx,
                                weight,
                                &inp,
                                m,
                                DType::BF16,
                                scratch_bytes,
                            ) {
                                let p = open_pass(ctx, pass)?;
                                dispatch_linear(
                                    ctx,
                                    p,
                                    weight,
                                    &inp,
                                    &fused_out,
                                    m,
                                    &exec.dequant_scratch,
                                )?;
                                p.level_barrier(&[&fused_out])?;
                                if (2..=4).contains(&dst_refs.len()) {
                                    elementwise::split_cols_bf16(
                                        ctx, p, &fused_out, &dst_refs,
                                    )?;
                                    p.memory_barrier()?;
                                } else {
                                    flush_pass(pass)?;
                                    split_cols_host(&fused_out, &dst_refs, m)?;
                                }
                            } else {
                                flush_pass(pass)?;
                                dispatch_linear_host(weight, &inp, &fused_out, m)?;
                                split_cols_host(&fused_out, &dst_refs, m)?;
                            }
                        }
                    }
                    LoadedOp::Rope {
                        q,
                        k,
                        head_dim,
                        num_q_heads,
                        num_kv_heads,
                        rot,
                    } => {
                        let q_t = exec.acts.get(q, m)?;
                        let k_t = exec.acts.get(k, m)?;
                        let q_v = q_t.view(0, &[m, *num_q_heads, *head_dim])?;
                        let k_v = k_t.view(0, &[m, *num_kv_heads, *head_dim])?;
                        let p = open_pass(ctx, pass)?;
                        if !self.spec.rope.traditional {
                            attention::rope_neox(
                                ctx,
                                p,
                                &q_v,
                                *num_q_heads,
                                *rot,
                                base_pos,
                                self.spec.rope.theta,
                                Rope::Delta(0),
                            )?;
                            if q == k {
                                p.memory_barrier()?;
                            }
                            attention::rope_neox(
                                ctx,
                                p,
                                &k_v,
                                *num_kv_heads,
                                *rot,
                                base_pos,
                                self.spec.rope.theta,
                                Rope::Delta(0),
                            )?;
                        } else {
                            attention::rope_traditional(
                                ctx,
                                p,
                                &q_v,
                                *num_q_heads,
                                *rot,
                                base_pos,
                                self.spec.rope.theta,
                            )?;
                            if q == k {
                                p.memory_barrier()?;
                            }
                            attention::rope_traditional(
                                ctx,
                                p,
                                &k_v,
                                *num_kv_heads,
                                *rot,
                                base_pos,
                                self.spec.rope.theta,
                            )?;
                        }
                        p.memory_barrier()?;
                    }
                    LoadedOp::QkNorm {
                        q,
                        k,
                        q_weight,
                        k_weight,
                        head_dim,
                        num_q_heads,
                        num_kv_heads,
                        eps,
                        w_bias,
                    } => {
                        let q_in = exec
                            .acts
                            .get(q, m)?
                            .view(0, &[m * num_q_heads, *head_dim])?;
                        let q_out = exec
                            .acts
                            .alloc_out(ctx, q, num_q_heads * head_dim, m, &[q])?
                            .view(0, &[m * num_q_heads, *head_dim])?;
                        let k_in = exec
                            .acts
                            .get(k, m)?
                            .view(0, &[m * num_kv_heads, *head_dim])?;
                        let k_out = exec
                            .acts
                            .alloc_out(ctx, k, num_kv_heads * head_dim, m, &[k])?
                            .view(0, &[m * num_kv_heads, *head_dim])?;
                        let p = open_pass(ctx, pass)?;
                        norm::rmsnorm_bf16(
                            ctx, p, &q_in, q_weight, &q_out, *eps, *w_bias,
                        )?;
                        if q == k {
                            p.memory_barrier()?;
                        }
                        norm::rmsnorm_bf16(
                            ctx, p, &k_in, k_weight, &k_out, *eps, *w_bias,
                        )?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::SplitQGate { input, q, gate, num_q_heads, head_dim } => {
                        let inp_v = exec
                            .acts
                            .get(input, m)?
                            .view(0, &[m * num_q_heads, 2 * head_dim])?;
                        let width = num_q_heads * head_dim;
                        let q_v = exec
                            .acts
                            .alloc_out(ctx, q, width, m, &[input])?
                            .view(0, &[m * num_q_heads, *head_dim])?;
                        let gate_v = exec
                            .acts
                            .alloc_out(ctx, gate, width, m, &[input, q])?
                            .view(0, &[m * num_q_heads, *head_dim])?;
                        let p = open_pass(ctx, pass)?;
                        attention::split_q_gate(ctx, p, &inp_v, &q_v, &gate_v)?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::GqaAttention {
                        kv_index,
                        shared_kv,
                        q,
                        k,
                        v,
                        output,
                        num_q_heads,
                        num_kv_heads,
                        head_dim,
                        scale,
                        sliding_window,
                        logit_softcap,
                        gate,
                    } => {
                        let q_t = exec
                            .acts
                            .get(q, m)?
                            .view(0, &[m, *num_q_heads, *head_dim])?;
                        let gate_t = match gate.as_deref() {
                            Some(gn) => Some((gn, exec.acts.get(gn, m)?)),
                            None => None,
                        };
                        let out_t = match gate.as_deref() {
                            Some(gn) => exec.acts.alloc_out(
                                ctx,
                                output,
                                num_q_heads * head_dim,
                                m,
                                &[q, k, v, gn],
                            )?,
                            None => exec.acts.alloc_out(
                                ctx,
                                output,
                                num_q_heads * head_dim,
                                m,
                                &[q, k, v],
                            )?,
                        }
                        .view(0, &[m, *num_q_heads, *head_dim])?;
                        let kv = &kv_caches[*kv_index];

                        // Scatter new K/V tokens into the cache on GPU unless this
                        // layer reuses an earlier layer's already-written cache.
                        if !*shared_kv {
                            let k_t = exec
                                .acts
                                .get(k, m)?
                                .view(0, &[m, *num_kv_heads, *head_dim])?;
                            let v_t = exec
                                .acts
                                .get(v, m)?
                                .view(0, &[m, *num_kv_heads, *head_dim])?;
                            let p = open_pass(ctx, pass)?;
                            attention::scatter_kv(ctx, p, &kv.k, &k_t, base_pos)?;
                            attention::scatter_kv(ctx, p, &kv.v, &v_t, base_pos)?;
                            p.level_barrier(&[&kv.k.values, &kv.v.values])?;
                        }

                        {
                            let p = open_pass(ctx, pass)?;
                            let need_masked_sdpa = logit_softcap.is_some()
                                || sliding_window.is_some_and(|w| base_pos + m > w);
                            if need_masked_sdpa {
                                attention::sdpa_masked_bf16(
                                    ctx,
                                    p,
                                    &q_t,
                                    &kv.k,
                                    &kv.v,
                                    &out_t,
                                    base_pos,
                                    *scale,
                                    *sliding_window,
                                    *logit_softcap,
                                )?;
                            } else if m == 1 {
                                attention::sdpa_decode(
                                    ctx,
                                    p,
                                    &q_t,
                                    &kv.k,
                                    &kv.v,
                                    &out_t,
                                    base_pos + 1,
                                    *scale,
                                    Some((&exec.split_partials, &exec.split_stats)),
                                )?;
                            } else if *head_dim == 256
                                && *num_q_heads / *num_kv_heads <= 8
                            {
                                attention::sdpa_prefill(
                                    ctx,
                                    p,
                                    &q_t,
                                    &kv.k.values,
                                    &kv.v.values,
                                    &out_t,
                                    base_pos,
                                    *scale,
                                )?;
                            } else {
                                // `sdpa_prefill` requires head_dim == 256; run causal
                                // `sdpa_decode` per query row for arbitrary head dims.
                                let q_stride = num_q_heads * head_dim;
                                for t in 0..m {
                                    let len_t = base_pos + t + 1;
                                    let q_row = q_t.view(
                                        t * q_stride,
                                        &[*num_q_heads, *head_dim],
                                    )?;
                                    let o_row = out_t.view(
                                        t * q_stride,
                                        &[*num_q_heads, *head_dim],
                                    )?;
                                    attention::sdpa_decode(
                                        ctx,
                                        p,
                                        &q_row,
                                        &kv.k,
                                        &kv.v,
                                        &o_row,
                                        len_t,
                                        *scale,
                                        Some((&exec.split_partials, &exec.split_stats)),
                                    )?;
                                    if len_t > attention::SDPA_SPLIT && t + 1 < m {
                                        p.level_barrier(&[
                                            &exec.split_partials,
                                            &exec.split_stats,
                                        ])?;
                                    }
                                }
                            }
                            p.memory_barrier()?;
                        }
                        if let Some((gate_name, g_t)) = gate_t {
                            let gated = exec.acts.alloc_out(
                                ctx,
                                output,
                                num_q_heads * head_dim,
                                m,
                                &[output, gate_name],
                            )?;
                            let o_flat = out_t.view(0, &[m, num_q_heads * head_dim])?;
                            let p = open_pass(ctx, pass)?;
                            elementwise::sigmoid_mul_bf16(
                                ctx, p, &g_t, &o_flat, &gated,
                            )?;
                            p.memory_barrier()?;
                        }
                    }
                    LoadedOp::SiluMul { gate, up, output } => {
                        let g = exec.acts.get(gate, m)?;
                        let u = exec.acts.get(up, m)?;
                        let width = g.shape()[1];
                        let out =
                            exec.acts.alloc_out(ctx, output, width, m, &[gate, up])?;
                        let p = open_pass(ctx, pass)?;
                        elementwise::silu_mul_bf16(ctx, p, &g, &u, &out)?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::GeluMul { gate, up, output } => {
                        let g = exec.acts.get(gate, m)?;
                        let u = exec.acts.get(up, m)?;
                        let width = g.shape()[1];
                        let out =
                            exec.acts.alloc_out(ctx, output, width, m, &[gate, up])?;
                        let p = open_pass(ctx, pass)?;
                        elementwise::gelu_mul_bf16(ctx, p, &g, &u, &out)?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::SigmoidMul { input, gate, output } => {
                        let inp = exec.acts.get(input, m)?;
                        let g = exec.acts.get(gate, m)?;
                        let width = inp.shape()[1];
                        let out = exec.acts.alloc_out(
                            ctx,
                            output,
                            width,
                            m,
                            &[input, gate],
                        )?;
                        let p = open_pass(ctx, pass)?;
                        elementwise::sigmoid_mul_bf16(ctx, p, &g, &inp, &out)?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::SquaredRelu { input, output, tanh_clamp_scale } => {
                        let inp = exec.acts.get(input, m)?;
                        let width = inp.shape()[1];
                        let out =
                            exec.acts.alloc_out(ctx, output, width, m, &[input])?;
                        let p = open_pass(ctx, pass)?;
                        elementwise::squared_relu_bf16(
                            ctx,
                            p,
                            &inp,
                            &out,
                            *tanh_clamp_scale,
                        )?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::GdnBlock { gdn_index, input, output, gdn } => {
                        let inp = exec.acts.get(input, m)?;
                        let out = exec.acts.alloc_out(ctx, output, h, m, &[input])?;
                        run_gdn_block(
                            ctx,
                            pass,
                            gdn,
                            &gdn_states[*gdn_index],
                            &inp,
                            &out,
                            m,
                            &exec.dequant_scratch,
                            exec.gdn.as_ref(),
                        )?;
                    }
                    LoadedOp::Add { a, b, output } => {
                        let ta = exec.acts.get(a, m)?;
                        let tb = exec.acts.get(b, m)?;
                        let width = ta.shape()[1];
                        let out =
                            exec.acts.alloc_out(ctx, output, width, m, &[a, b])?;
                        let p = open_pass(ctx, pass)?;
                        elementwise::add_bf16(ctx, p, &ta, &tb, &out)?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::Scale { input, output, factor } => {
                        let inp = exec.acts.get(input, m)?;
                        let width = inp.shape()[1];
                        let out =
                            exec.acts.alloc_out(ctx, output, width, m, &[input])?;
                        let p = open_pass(ctx, pass)?;
                        elementwise::scale_bf16(ctx, p, &inp, &out, *factor)?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::MoeBlock { input, output, moe: m_cfg } => {
                        let inp = exec.acts.get(input, m)?;
                        let out = exec.acts.alloc_out(ctx, output, h, m, &[input])?;
                        run_moe_block(
                            ctx,
                            pass,
                            m_cfg,
                            &inp,
                            &out,
                            m,
                            h,
                            &exec.dequant_scratch,
                            exec.moe.as_ref().context("MoE scratch missing")?,
                        )?;
                    }
                }
            }
        }

        *pos += m;
        if !need_logits {
            return Ok(());
        }

        // 3. Final norm on last token + lm_head -> F32 logits.
        let x_final = exec.acts.get("x", m)?;
        let x_last = x_final.view((m - 1) * h, &[1, h])?;
        {
            let p = open_pass(ctx, pass)?;
            norm::rmsnorm_bf16(
                ctx,
                p,
                &x_last,
                &self.final_norm,
                &exec.final_norm_out,
                self.spec.dims.rms_norm_eps,
                if self.spec.embeddings.final_norm_zero_centered { 1.0 } else { 0.0 },
            )?;
            p.level_barrier(&[&exec.final_norm_out])?;
        }

        match &self.lm_head {
            Some(w) => {
                if linear_uses_gpu_for(
                    ctx,
                    w,
                    &exec.final_norm_out,
                    1,
                    logits_buf.dtype(),
                    exec.dequant_scratch.byte_len(),
                ) {
                    let p = open_pass(ctx, pass)?;
                    dispatch_linear(
                        ctx,
                        p,
                        w,
                        &exec.final_norm_out,
                        logits_buf,
                        1,
                        &exec.dequant_scratch,
                    )?;
                    p.memory_barrier()?;
                } else {
                    flush_pass(pass)?;
                    dispatch_linear_host(w, &exec.final_norm_out, logits_buf, 1)?;
                }
            }
            None => match &self.embed {
                EmbedTable::Affine(qw) => {
                    let p = open_pass(ctx, pass)?;
                    quant::gemv_quant(ctx, p, qw, &exec.final_norm_out, logits_buf)?;
                    p.memory_barrier()?;
                }
                EmbedTable::Bf16(table) => {
                    let q = QWeight::new(
                        table.clone(),
                        GgmlType::Bf16,
                        h,
                        self.spec.dims.vocab_size,
                    )?;
                    let p = open_pass(ctx, pass)?;
                    qwen_gguf::gemv(ctx, p, &q, &exec.final_norm_out, logits_buf, 1)?;
                    p.memory_barrier()?;
                }
                EmbedTable::Gguf(q) => {
                    let lw = LinearWeights::Gguf(GgufLinear { parts: vec![q.clone()] });
                    if linear_uses_gpu_for(
                        ctx,
                        &lw,
                        &exec.final_norm_out,
                        1,
                        logits_buf.dtype(),
                        exec.dequant_scratch.byte_len(),
                    ) {
                        let p = open_pass(ctx, pass)?;
                        dispatch_linear(
                            ctx,
                            p,
                            &lw,
                            &exec.final_norm_out,
                            logits_buf,
                            1,
                            &exec.dequant_scratch,
                        )?;
                        p.memory_barrier()?;
                    } else {
                        flush_pass(pass)?;
                        dispatch_linear_host(&lw, &exec.final_norm_out, logits_buf, 1)?;
                    }
                }
            },
        }

        let scale = self.spec.embeddings.logit_scale;
        let cap = self.spec.embeddings.logit_softcap.filter(|&c| c > 0.0);
        if scale.is_some() || cap.is_some() {
            let p = open_pass(ctx, pass)?;
            elementwise::scale_softcap_f32(
                ctx,
                p,
                logits_buf,
                scale.unwrap_or(1.0),
                cap.unwrap_or(0.0),
            )?;
            p.memory_barrier()?;
        }
        Ok(())
    }
}

pub(crate) fn open_pass<'a, 'b>(
    ctx: &'a MetalContext,
    pass: &'b mut Option<ComputePass<'a>>,
) -> Result<&'b ComputePass<'a>> {
    Ok(match pass {
        Some(p) => p,
        None => pass.insert(ctx.begin_concurrent()?),
    })
}

pub(crate) fn flush_pass(pass: &mut Option<ComputePass<'_>>) -> Result<()> {
    if let Some(p) = pass.take() {
        p.commit_wait()?;
    }
    Ok(())
}

impl GraphRunner {
    /// Loads all weights described by `spec` from `model_dir` onto `ctx`.
    pub fn load(
        ctx: Arc<MetalContext>,
        model_dir: &Path,
        spec: &ModelGraphSpec,
    ) -> Result<Self> {
        let ckpt = Checkpoint::open(model_dir)?;
        Self::load_from_checkpoint(ctx, ckpt, spec, spec.dims.max_position_embeddings)
    }

    /// Loads `spec` from an already-opened [`Gguf`] file with an explicit
    /// KV-cache `max_seq` cap.
    pub fn load_gguf(
        ctx: Arc<MetalContext>,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
    ) -> Result<Self> {
        let max_seq = max_seq.max(1);
        let graph = LoadedGraph::load_gguf(&ctx, gguf, spec)?;
        Self::from_loaded(ctx, graph, max_seq)
    }

    /// Loads `spec` from an already-opened [`Checkpoint`] with an explicit
    /// KV-cache `max_seq` cap (useful for tests and tight-memory runs).
    pub fn load_from_checkpoint(
        ctx: Arc<MetalContext>,
        ckpt: Checkpoint,
        spec: &ModelGraphSpec,
        max_seq: usize,
    ) -> Result<Self> {
        let max_seq = max_seq.max(1);
        let graph = LoadedGraph::load(&ctx, ckpt, spec)?;
        Self::from_loaded(ctx, graph, max_seq)
    }

    fn from_loaded(
        ctx: Arc<MetalContext>,
        graph: LoadedGraph,
        max_seq: usize,
    ) -> Result<Self> {
        let kv_caches = graph
            .kv_shapes
            .iter()
            .map(|&(kvh, hd)| AttentionState::new(&ctx, max_seq, kvh, hd))
            .collect::<Result<Vec<_>>>()?;
        let gdn_states = graph
            .gdn_shapes
            .iter()
            .map(|&(qkv_dim, ck, vh, hd)| GdnState::new(&ctx, qkv_dim, ck, vh, hd))
            .collect::<Result<Vec<_>>>()?;
        let exec = ExecScratch::new(&ctx, &graph, max_seq)?;
        let logits_buf =
            Tensor::zeros(&ctx, &[1, graph.spec.dims.vocab_size], DType::F32)?;

        Ok(Self {
            ctx,
            graph,
            max_seq,
            pos: 0,
            kv_caches,
            gdn_states,
            exec,
            logits_buf,
        })
    }

    /// The loaded [`ModelGraphSpec`].
    pub fn spec(&self) -> &ModelGraphSpec {
        &self.graph.spec
    }

    /// Number of unique attention KV caches allocated by this runner.
    pub fn kv_layer_count(&self) -> usize {
        self.kv_caches.len()
    }

    /// Number of recurrent Gated DeltaNet states allocated by this runner.
    pub fn gdn_layer_count(&self) -> usize {
        self.gdn_states.len()
    }

    /// Configured KV-cache capacity.
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Resets KV position and recurrent GDN states to zero for a new sequence.
    pub fn reset(&mut self) {
        self.pos = 0;
        for g in &self.gdn_states {
            let _ = g.reset();
        }
    }

    /// Exact KV truncation back to `pos` (clamped to current position).
    /// Note: models with recurrent GDN layers cannot rewind via truncation;
    /// use [`Self::reset`] for those.
    pub fn truncate(&mut self, pos: usize) {
        self.pos = self.pos.min(pos);
    }

    /// Current sequence position (number of cached tokens).
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Prefills `tokens` (advancing KV caches and GDN states) and returns
    /// last-token logits.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.prefill_with_config(tokens, PrefillBatchConfig::default())
    }

    /// Prefills `tokens` with explicit chunking/batching hints and returns
    /// last-token logits.
    pub fn prefill_with_config(
        &mut self,
        tokens: &[u32],
        cfg: PrefillBatchConfig,
    ) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        ensure!(
            self.pos + tokens.len() <= self.max_seq,
            "prefill ({} + {}) exceeds max_seq {}",
            self.pos,
            tokens.len(),
            self.max_seq
        );
        let chunk_sz = cfg.chunk_size.clamp(1, PREFILL_CHUNK);
        let target_pos = self.pos + tokens.len();
        for chunk in tokens.chunks(chunk_sz) {
            let is_last = self.pos + chunk.len() == target_pos;
            self.graph.forward_chunk(
                &self.ctx,
                &mut self.kv_caches,
                &mut self.gdn_states,
                &mut self.pos,
                &mut self.exec,
                &self.logits_buf,
                chunk,
                is_last,
            )?;
        }
        self.logits_buf.to_f32()
    }

    /// Runs a single decode step for `token` and returns next-token logits.
    pub fn decode_step(&mut self, token: u32) -> Result<Vec<f32>> {
        ensure!(
            self.pos < self.max_seq,
            "decode position {} exceeds max_seq {}",
            self.pos,
            self.max_seq
        );
        self.graph.forward_chunk(
            &self.ctx,
            &mut self.kv_caches,
            &mut self.gdn_states,
            &mut self.pos,
            &mut self.exec,
            &self.logits_buf,
            &[token],
            true,
        )?;
        self.logits_buf.to_f32()
    }

    /// Verifies that `prompt_tokens` produces finite non-NaN logits and returns
    /// the top-5 token IDs and softmax probabilities.
    pub fn smoke_test(&mut self, prompt_tokens: &[u32]) -> Result<SmokeReport> {
        self.reset();
        let logits = self.prefill(prompt_tokens)?;
        let all_finite = logits.iter().all(|v| v.is_finite());
        ensure!(all_finite, "smoke test failed: logits contain NaN or Inf");
        let top5 = top_k_probs(&logits, 5);
        Ok(SmokeReport {
            prompt_len: prompt_tokens.len(),
            vocab_size: logits.len(),
            all_finite,
            top5,
        })
    }
}

fn resolve_gguf_name(gguf: &Gguf, name: &str) -> String {
    if gguf.tensor(name).is_some() {
        name.to_string()
    } else {
        let with_w = format!("{name}.weight");
        if gguf.tensor(&with_w).is_some() { with_w } else { name.to_string() }
    }
}

fn load_gguf_qweight(
    ctx: &MetalContext,
    gguf: &Gguf,
    name: &str,
    out_rows: usize,
    in_cols: usize,
) -> Result<QWeight> {
    let resolved = resolve_gguf_name(gguf, name);
    let info = gguf
        .require(&resolved)
        .with_context(|| format!("missing GGUF tensor {resolved}"))?;
    ensure!(
        info.row_len() == in_cols && info.rows() == out_rows,
        "GGUF tensor {resolved}: [{}, {}] != expected [{in_cols}, {out_rows}]",
        info.row_len(),
        info.rows()
    );
    let raw = gguf.read_bytes(info.offset, info.bytes as usize)?;
    let t = Tensor::from_bytes(ctx, &raw, &[raw.len()], DType::I8)?;
    QWeight::new(t, info.ty, in_cols, out_rows)
}

fn load_gguf_f32_vec(gguf: &Gguf, name: &str) -> Result<Vec<f32>> {
    let resolved = resolve_gguf_name(gguf, name);
    let info = gguf
        .require(&resolved)
        .with_context(|| format!("missing GGUF tensor {resolved}"))?;
    let total: usize = info.dims.iter().map(|&d| d as usize).product();
    let raw = gguf.read_bytes(info.offset, info.bytes as usize)?;
    let mut out = vec![0.0f32; total];
    gguf::dequantize(info.ty, &raw, &mut out)?;
    Ok(out)
}

fn load_gguf_norm_bf16(ctx: &MetalContext, gguf: &Gguf, name: &str) -> Result<Tensor> {
    let vals = load_gguf_f32_vec(gguf, name)?;
    let n = vals.len();
    Tensor::from_f32_as_bf16(ctx, &vals, &[n])
}

fn load_norm_bf16(
    _ctx: &MetalContext,
    loader: &Loader<'_>,
    name: &str,
) -> Result<Tensor> {
    let resolved = if loader.checkpoint().meta(name).is_some() {
        name.to_string()
    } else {
        format!("{name}.weight")
    };
    loader.tensor_bf16(&resolved)
}

fn load_linear_any(
    ctx: &MetalContext,
    loader: &Loader<'_>,
    bases: &[&str],
    out_rows: usize,
    in_cols: usize,
) -> Result<LinearWeights> {
    ensure!(!bases.is_empty(), "empty linear base list");
    let first_scales = format!("{}.scales", bases[0]);
    if loader.checkpoint().meta(&first_scales).is_some() {
        let lw = loader.linear(bases, in_cols)?;
        ensure!(
            lw.out_features() == out_rows && lw.in_features() == in_cols,
            "{}: loaded [{}, {}] != expected [{out_rows}, {in_cols}]",
            bases[0],
            lw.out_features(),
            lw.in_features()
        );
        return Ok(lw);
    }
    if bases.len() == 1 {
        return loader.linear_bf16(bases[0], out_rows, in_cols);
    }
    // Concatenate multiple raw BF16/F16 matrices along the row dimension (converting F16 -> BF16).
    let buf = ctx.new_buffer(out_rows * in_cols * DType::BF16.size())?;
    let mut offset = 0usize;
    for base in bases {
        let w_name = format!("{base}.weight");
        let meta = loader
            .checkpoint()
            .meta(&w_name)
            .with_context(|| format!("missing tensor {w_name}"))?;
        ensure!(
            matches!(meta.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16),
            "{w_name} must be BF16 or F16, got {:?}",
            meta.dtype
        );
        let is_f16 = meta.dtype == SafetensorsDType::F16;
        let len = meta.byte_len();
        loader.mark_consumed(&w_name);
        loader.checkpoint().read_with(&w_name, |m| {
            let start = offset;
            // SAFETY: freshly allocated buffer; disjoint row range for each matrix.
            Ok(unsafe {
                core::slice::from_raw_parts_mut(
                    buf.contents().as_ptr().cast::<u8>().add(start),
                    m.byte_len(),
                )
            })
        })?;
        if is_f16 {
            // SAFETY: freshly allocated buffer; disjoint row range for this matrix.
            let dst = unsafe {
                core::slice::from_raw_parts_mut(
                    buf.contents().as_ptr().cast::<u8>().add(offset),
                    len,
                )
            };
            crate::weights::f16_bytes_to_bf16_in_place(dst);
        }
        offset += len;
    }
    ensure!(offset == out_rows * in_cols * 2, "fused BF16 byte count mismatch");
    let t = Tensor::from_buffer(buf, &[out_rows, in_cols], DType::BF16)?;
    let q = QWeight::new(t, GgmlType::Bf16, in_cols, out_rows)?;
    Ok(LinearWeights::Gguf(GgufLinear { parts: vec![q] }))
}

fn compute_checkpoint_id(label: &str, size_hint: u64, mtime_ns: u128) -> String {
    let mut h = crate::sha256::Sha256::new();
    h.update(label.as_bytes());
    h.update(&size_hint.to_le_bytes());
    h.update(&mtime_ns.to_le_bytes());
    let digest = h.finish();
    crate::sha256::hex(&digest)[..16].to_string()
}

fn compute_spec_hash(spec: &ModelGraphSpec) -> Result<String> {
    let bytes = serde_json::to_vec(spec)
        .context("serializing ModelGraphSpec for persistence hash")?;
    let digest = crate::sha256::sha256(&bytes);
    Ok(crate::sha256::hex(&digest)[..16].to_string())
}

fn shard_meta(path: &Path) -> (u64, u128) {
    match std::fs::metadata(path) {
        Ok(m) => {
            let t = m
                .modified()
                .ok()
                .and_then(|st| st.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0u128, |d| d.as_nanos());
            (m.len(), t)
        }
        Err(_) => (0, 0),
    }
}

fn shards_checkpoint_id(shards: &BTreeSet<&Path>, spec_name: &str) -> String {
    let mut h = crate::sha256::Sha256::new();
    h.update(spec_name.as_bytes());
    for shard in shards {
        let (size, mtime_ns) = shard_meta(shard);
        h.update(shard.display().to_string().as_bytes());
        h.update(&size.to_le_bytes());
        h.update(&mtime_ns.to_le_bytes());
    }
    let digest = h.finish();
    crate::sha256::hex(&digest)[..16].to_string()
}

fn path_checkpoint_id(path: &Path, spec_name: &str) -> String {
    let (size, mtime_ns) = shard_meta(path);
    let label = format!("{spec_name}:{}", path.display());
    compute_checkpoint_id(&label, size, mtime_ns)
}

#[allow(clippy::too_many_arguments)]
fn build_loaded_gdn(
    ctx: &MetalContext,
    qkv: LinearWeights,
    gate: LinearWeights,
    alpha: LinearWeights,
    beta: LinearWeights,
    out: LinearWeights,
    conv_raw: Vec<f32>,
    conv_is_channel_major: bool,
    ssm_a: Vec<f32>,
    dt_bias: Vec<f32>,
    norm_w: Vec<f32>,
    k_heads: usize,
    v_heads: usize,
    head_dim: usize,
    conv_kernel: usize,
    eps: f32,
    ssm_a_is_neg_exp: bool,
    tiled_key_heads: bool,
) -> Result<LoadedGdn> {
    let qkv_dim = (2 * k_heads + v_heads) * head_dim;
    ensure!(
        conv_raw.len() == qkv_dim * conv_kernel,
        "GDN conv weight len {} != qkv_dim({qkv_dim}) * conv_kernel({conv_kernel})",
        conv_raw.len()
    );
    ensure!(
        ssm_a.len() == v_heads && dt_bias.len() == v_heads,
        "GDN ssm_a/dt_bias len mismatch for v_heads={v_heads}"
    );
    ensure!(
        norm_w.len() == head_dim,
        "GDN norm_w len {} != head_dim({head_dim})",
        norm_w.len()
    );
    let (conv_w_ck, conv_w_kc) = if conv_is_channel_major {
        let mut kc = vec![0.0f32; qkv_dim * conv_kernel];
        for c in 0..qkv_dim {
            for k in 0..conv_kernel {
                kc[k * qkv_dim + c] = conv_raw[c * conv_kernel + k];
            }
        }
        (conv_raw, kc)
    } else {
        let mut ck = vec![0.0f32; qkv_dim * conv_kernel];
        for k in 0..conv_kernel {
            for c in 0..qkv_dim {
                ck[c * conv_kernel + k] = conv_raw[k * qkv_dim + c];
            }
        }
        (ck, conv_raw)
    };
    let (ssm_a_neg_exp, a_log) = if ssm_a_is_neg_exp {
        let al = ssm_a.iter().map(|&a| (-a).max(1e-30).ln()).collect::<Vec<_>>();
        (ssm_a.clone(), al)
    } else {
        let ne = ssm_a.iter().map(|&a| -a.exp()).collect::<Vec<_>>();
        (ne, ssm_a.clone())
    };
    let conv_w_f32_ck = Tensor::from_f32(ctx, &conv_w_ck, &[qkv_dim, conv_kernel])?;
    let conv_w_bf16_kc =
        Tensor::from_f32_as_bf16(ctx, &conv_w_kc, &[conv_kernel, qkv_dim])?;
    let ssm_a_neg_exp_f32 = Tensor::from_f32(ctx, &ssm_a_neg_exp, &[v_heads])?;
    let a_log_f32 = Tensor::from_f32(ctx, &a_log, &[v_heads])?;
    let dt_bias_f32 = Tensor::from_f32(ctx, &dt_bias, &[v_heads])?;
    let dt_bias_bf16 = Tensor::from_f32_as_bf16(ctx, &dt_bias, &[v_heads])?;
    let norm_w_f32 = Tensor::from_f32(ctx, &norm_w, &[head_dim])?;
    Ok(LoadedGdn {
        qkv,
        gate,
        alpha,
        beta,
        out,
        conv_w_f32_ck,
        conv_w_bf16_kc,
        ssm_a_neg_exp_f32,
        a_log_f32,
        dt_bias_f32,
        dt_bias_bf16,
        norm_w_f32,
        conv_w: conv_w_kc,
        ssm_a,
        dt_bias,
        norm_w,
        k_heads,
        v_heads,
        head_dim,
        conv_kernel,
        eps,
        ssm_a_is_neg_exp,
        tiled_key_heads,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GgufRoute {
    Gemv,
    Glm53Bx,
    #[cfg(target_os = "linux")]
    I8Q4k,
    #[cfg(target_os = "linux")]
    I8Q8_0,
    DequantBf16Gemm,
    Sgemm,
    Bf16Gemm,
}

fn route_uses_dequant_scratch(route: GgufRoute) -> bool {
    match route {
        GgufRoute::DequantBf16Gemm => true,
        #[cfg(target_os = "linux")]
        GgufRoute::I8Q4k | GgufRoute::I8Q8_0 => true,
        _ => false,
    }
}

fn linear_uses_dequant_scratch(
    ctx: &MetalContext,
    w: &LinearWeights,
    x: &Tensor,
    m: usize,
    out_dtype: DType,
    scratch_bytes: usize,
) -> bool {
    match w {
        LinearWeights::Affine(_) => m > skinny::DENSE_SMALLM_THRESHOLD,
        LinearWeights::Gguf(gw) => {
            gw.parts.len() == 1
                && qweight_route(ctx, &gw.parts[0], x, m, out_dtype, scratch_bytes)
                    .is_some_and(route_uses_dequant_scratch)
        }
    }
}

fn gguf_part_if_gemv<'a>(
    ctx: &MetalContext,
    w: &'a LinearWeights,
    x: &Tensor,
    m: usize,
    out_dtype: DType,
    scratch_bytes: usize,
) -> Option<&'a QWeight> {
    let LinearWeights::Gguf(gw) = w else {
        return None;
    };
    let [q] = gw.parts.as_slice() else {
        return None;
    };
    (qweight_route(ctx, q, x, m, out_dtype, scratch_bytes) == Some(GgufRoute::Gemv))
        .then_some(q)
}

fn dispatch_gguf_gemv_grouped(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    sets: &[(&QWeight, &Tensor)],
    m: usize,
) -> Result<()> {
    let mut done = vec![false; sets.len()];
    let mut group: Vec<(&QWeight, &Tensor)> = Vec::with_capacity(4);
    for i in 0..sets.len() {
        if done[i] {
            continue;
        }
        group.clear();
        let (w0, y0) = sets[i];
        let key = (w0.ty, w0.layout, w0.cols, w0.row_bytes, y0.dtype());
        for j in i..sets.len() {
            if done[j] {
                continue;
            }
            let (wj, yj) = sets[j];
            if (wj.ty, wj.layout, wj.cols, wj.row_bytes, yj.dtype()) == key {
                done[j] = true;
                group.push((wj, yj));
                if group.len() == 4 {
                    break;
                }
            }
        }
        if group.len() == 1 {
            qwen_gguf::gemv(ctx, pass, group[0].0, x, group[0].1, m)?;
        } else {
            qwen_gguf::gemv_sets(ctx, pass, x, &group, m, w0.cols, None)?;
        }
    }
    Ok(())
}

fn qweight_route(
    ctx: &MetalContext,
    q: &QWeight,
    x: &Tensor,
    m: usize,
    out_dtype: DType,
    scratch_bytes: usize,
) -> Option<GgufRoute> {
    if m == 0
        || x.dtype() != DType::BF16
        || !matches!(out_dtype, DType::BF16 | DType::F32)
    {
        return None;
    }
    let gemv_ty_ok = matches!(
        q.ty,
        GgmlType::Bf16
            | GgmlType::F16
            | GgmlType::F32
            | GgmlType::Q8_0
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Iq4Nl
    );
    if m <= qwen_gguf::GEMV_MAX_ROWS_CMAT
        && gemv_ty_ok
        && q.rows > 0
        && q.cols > 0
        && q.cols.is_multiple_of(32)
        && qwen_gguf::gemv_supports_part(ctx, q, x, m)
    {
        return Some(GgufRoute::Gemv);
    }
    if q.ty == GgmlType::Bf16
        && out_dtype == DType::BF16
        && q.rows > 0
        && q.cols > 0
        && q.row_bytes == q.cols * 2
    {
        return Some(GgufRoute::Bf16Gemm);
    }
    if ctx.matrix_units() && m > qwen_gguf::GEMV_MAX_ROWS_CMAT {
        if out_dtype == DType::F32
            && q.rows > 0
            && q.cols > 0
            && q.cols.is_multiple_of(64)
            && q.layout == glm53::QWeightLayout::RowMajor
            && glm53::gemm_bx_takes(q)
        {
            return Some(GgufRoute::Glm53Bx);
        }
        if out_dtype == DType::BF16 && q.rows > 0 && q.cols > 0 {
            #[cfg(target_os = "linux")]
            {
                if q.ty == GgmlType::Q4K
                    && qwen_gguf::i8_q4k_dense_enabled(ctx)
                    && q.cols.is_multiple_of(256)
                    && q.t.binding().1.is_multiple_of(2)
                    && qwen_gguf::gemm_q4_k_i8_scratch_bytes(m, q.cols)
                        .is_some_and(|need| scratch_bytes >= need)
                {
                    return Some(GgufRoute::I8Q4k);
                }
                if q.ty == GgmlType::Q8_0
                    && qwen_gguf::i8_dense_enabled(ctx)
                    && q.cols.is_multiple_of(32)
                    && qwen_gguf::gemm_q8_0_i8_scratch_bytes(m, q.cols)
                        .is_some_and(|need| scratch_bytes >= need)
                {
                    return Some(GgufRoute::I8Q8_0);
                }
            }
            if matches!(
                q.ty,
                GgmlType::Q8_0
                    | GgmlType::F16
                    | GgmlType::F32
                    | GgmlType::Bf16
                    | GgmlType::Q4K
                    | GgmlType::Q5K
                    | GgmlType::Q6K
                    | GgmlType::Iq4Nl
                    | GgmlType::Q5_1
            ) && q.cols.is_multiple_of(32)
                && q.rows
                    .checked_mul(q.cols)
                    .and_then(|e| e.checked_mul(2))
                    .is_some_and(|need| scratch_bytes >= need)
            {
                return Some(GgufRoute::DequantBf16Gemm);
            }
        }
    }
    if qwen_gguf::sgemm_supports_type(q.ty)
        && q.rows > 0
        && q.cols > 0
        && q.cols.is_multiple_of(32)
    {
        return Some(GgufRoute::Sgemm);
    }
    None
}

fn dispatch_qweight(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &QWeight,
    x: &Tensor,
    y: &Tensor,
    m: usize,
    dequant_scratch: &Tensor,
) -> Result<GgufRoute> {
    let route = qweight_route(ctx, q, x, m, y.dtype(), dequant_scratch.byte_len());
    match route {
        Some(GgufRoute::Gemv) => {
            qwen_gguf::gemv(ctx, pass, q, x, y, m)?;
            Ok(GgufRoute::Gemv)
        }
        Some(GgufRoute::Glm53Bx) => {
            glm53::gemm_bx(ctx, pass, q, x, y, m)?;
            Ok(GgufRoute::Glm53Bx)
        }
        #[cfg(target_os = "linux")]
        Some(GgufRoute::I8Q4k) => {
            let x2 = x.view(0, &[m, q.cols])?;
            qwen_gguf::gemm_q4_k_i8_sets(
                ctx,
                pass,
                &x2,
                &[(std::slice::from_ref(q), y)],
                dequant_scratch,
            )?;
            Ok(GgufRoute::I8Q4k)
        }
        #[cfg(target_os = "linux")]
        Some(GgufRoute::I8Q8_0) => {
            let x2 = x.view(0, &[m, q.cols])?;
            qwen_gguf::gemm_q8_0_i8_sets(
                ctx,
                pass,
                &x2,
                &[(std::slice::from_ref(q), y)],
                dequant_scratch,
            )?;
            Ok(GgufRoute::I8Q8_0)
        }
        Some(GgufRoute::DequantBf16Gemm) => {
            let x2 = x.view(0, &[m, q.cols])?;
            let staged = dequant_scratch.view(0, &[q.rows, q.cols])?;
            qwen_gguf::dequant_bf16(ctx, pass, q, &staged)?;
            pass.level_barrier(&[&staged])?;
            gemm::gemm_bf16_nt_prefill(ctx, pass, &x2, &staged, y)?;
            Ok(GgufRoute::DequantBf16Gemm)
        }
        Some(GgufRoute::Sgemm) => {
            qwen_gguf::sgemm_part(ctx, pass, x, q, y, m, q.cols, q.rows, 0)?;
            Ok(GgufRoute::Sgemm)
        }
        Some(GgufRoute::Bf16Gemm) => {
            let x2 = x.view(0, &[m, q.cols])?;
            gemm::gemm_bf16_nt_raw(ctx, pass, &x2, q, y)?;
            Ok(GgufRoute::Bf16Gemm)
        }
        None => bail!(
            "no GPU route for GGUF {:?} [{}, {}] m={m} out={:?}",
            q.ty,
            q.rows,
            q.cols,
            y.dtype()
        ),
    }
}

/// Returns true when [`dispatch_linear`] encodes GPU kernels into `pass`
/// without reading `x` or writing `y` on the host.
fn linear_uses_gpu_for(
    ctx: &MetalContext,
    w: &LinearWeights,
    x: &Tensor,
    m: usize,
    out_dtype: DType,
    scratch_bytes: usize,
) -> bool {
    match w {
        LinearWeights::Affine(_) => {
            if x.dtype() != DType::BF16 {
                return false;
            }
            if m <= skinny::DENSE_SMALLM_THRESHOLD {
                matches!(out_dtype, DType::BF16 | DType::F32)
            } else {
                out_dtype == DType::BF16
            }
        }
        LinearWeights::Gguf(gw) => {
            gw.parts.len() == 1
                && qweight_route(ctx, &gw.parts[0], x, m, out_dtype, scratch_bytes)
                    .is_some()
        }
    }
}

fn dispatch_linear_host(
    w: &LinearWeights,
    x: &Tensor,
    y: &Tensor,
    m: usize,
) -> Result<()> {
    let LinearWeights::Gguf(gw) = w else {
        bail!("host linear fallback called on non-GGUF weight");
    };
    let x_f = x.to_f32()?;
    let k = gw.in_features();
    let total_out = gw.out_features();
    let mut y_f = vec![0.0f32; m * total_out];
    let mut row_off = 0usize;
    for q in &gw.parts {
        let mut w_row = vec![0.0f32; q.cols];
        for r in 0..q.rows {
            let start = r * q.row_bytes;
            gguf::dequantize(
                q.ty,
                &q.t.raw_bytes()[start..start + q.row_bytes],
                &mut w_row,
            )?;
            for t in 0..m {
                let xr = &x_f[t * k..(t + 1) * k];
                let mut acc = 0.0f32;
                for c in 0..k {
                    acc += xr[c] * w_row[c];
                }
                y_f[t * total_out + row_off + r] = acc;
            }
        }
        row_off += q.rows;
    }
    if y.dtype() == DType::F32 {
        y.write_bytes(bytemuck::cast_slice(&y_f))
    } else {
        let y_bf: Vec<bf16> = y_f.into_iter().map(bf16::from_f32).collect();
        y.write_bytes(bytemuck::cast_slice(&y_bf))
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_linear(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &LinearWeights,
    x: &Tensor,
    y: &Tensor,
    m: usize,
    dequant_scratch: &Tensor,
) -> Result<()> {
    match w {
        LinearWeights::Affine(qw) => {
            if m == 1 {
                quant::gemv_quant(ctx, pass, qw, x, y)
            } else if m <= skinny::DENSE_SMALLM_THRESHOLD {
                let x2 = x.view(0, &[m, qw.in_features()])?;
                #[cfg(target_os = "linux")]
                match qw.mode() {
                    QuantMode::Mxfp8 => {
                        return mlx_ext::mlx_gemv_mxfp8(
                            ctx,
                            pass,
                            &qw.codes,
                            &qw.scales,
                            qw.in_features(),
                            qw.out_features(),
                            &x2,
                            y,
                        );
                    }
                    QuantMode::Affine if matches!(qw.bits, 2 | 3 | 5 | 6) => {
                        return mlx_ext::mlx_gemv_ext(
                            ctx,
                            pass,
                            &qw.codes,
                            &qw.scales,
                            &qw.biases,
                            qw.bits,
                            qw.group_size,
                            qw.in_features(),
                            qw.out_features(),
                            &x2,
                            y,
                        );
                    }
                    _ => {}
                }
                match qw.bits {
                    4 if qw.mode() == QuantMode::Affine => {
                        skinny::gemm_skinny_q4_nt(ctx, pass, &x2, qw, y)
                    }
                    8 if qw.mode() == QuantMode::Affine => {
                        skinny::gemm_skinny_q8_nt(ctx, pass, &x2, qw, y)
                    }
                    other => bail!(
                        "unsupported quantized linear {:?} {other}-bit",
                        qw.mode()
                    ),
                }
            } else {
                let x2 = x.view(0, &[m, qw.in_features()])?;
                quant::gemm_quant_bf16_nt(ctx, pass, &x2, qw, y, dequant_scratch)
            }
        }
        LinearWeights::Gguf(gw) => {
            if gw.parts.len() == 1
                && qweight_route(
                    ctx,
                    &gw.parts[0],
                    x,
                    m,
                    y.dtype(),
                    dequant_scratch.byte_len(),
                )
                .is_some()
            {
                return dispatch_qweight(
                    ctx,
                    pass,
                    &gw.parts[0],
                    x,
                    y,
                    m,
                    dequant_scratch,
                )
                .map(|_| ());
            }
            // Exact host fallback for multi-part fused GGUF linears or types
            // outside the native GEMV/SGEMM/BF16-GEMM fast paths (callers that
            // hold an open pass check `linear_uses_gpu_for` and flush before
            // calling `dispatch_linear_host`).
            dispatch_linear_host(w, x, y, m)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_linear_pass<'a>(
    ctx: &'a MetalContext,
    pass: &mut Option<ComputePass<'a>>,
    w: &LinearWeights,
    x: &Tensor,
    y: &Tensor,
    m: usize,
    dequant_scratch: &Tensor,
) -> Result<()> {
    if linear_uses_gpu_for(ctx, w, x, m, y.dtype(), dequant_scratch.byte_len()) {
        let p = open_pass(ctx, pass)?;
        dispatch_linear(ctx, p, w, x, y, m, dequant_scratch)?;
        p.memory_barrier()
    } else {
        flush_pass(pass)?;
        dispatch_linear_host(w, x, y, m)
    }
}

fn gguf_moe_gate_up_supports(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Iq2Xxs
            | GgmlType::Q4K
            | GgmlType::Q8_0
            | GgmlType::Q6K
            | GgmlType::Q5K
            | GgmlType::Iq4Xs
            | GgmlType::Iq4Nl
            | GgmlType::Iq3Xxs
            | GgmlType::Iq2S
            | GgmlType::Iq2Xs
            | GgmlType::Iq1M
            | GgmlType::Iq1S
            | GgmlType::Bf16
    )
}

fn gguf_moe_down_supports(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q2K
            | GgmlType::Mxfp4
            | GgmlType::Q8_0
            | GgmlType::Q6K
            | GgmlType::Q5K
            | GgmlType::Q4K
            | GgmlType::Iq4Xs
            | GgmlType::Iq4Nl
            | GgmlType::Iq3Xxs
            | GgmlType::Iq2S
            | GgmlType::Iq2Xs
            | GgmlType::Iq2Xxs
            | GgmlType::Bf16
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_shared_expert<'a>(
    ctx: &'a MetalContext,
    pass: &mut Option<ComputePass<'a>>,
    m_cfg: &LoadedMoe,
    inp: &Tensor,
    m: usize,
    dequant_scratch: &Tensor,
    shared_buf: &Tensor,
    shared_gate_f32: &Tensor,
    ms: &MoeScratch,
) -> Result<bool> {
    let (Some(sg), Some(su), Some(sd)) =
        (&m_cfg.shared_gate, &m_cfg.shared_up, &m_cfg.shared_down)
    else {
        return Ok(false);
    };
    let si = sg.out_features();
    let g_s =
        ms.shared_g.as_ref().context("shared_g scratch missing")?.view(0, &[m, si])?;
    let u_s =
        ms.shared_u.as_ref().context("shared_u scratch missing")?.view(0, &[m, si])?;
    let a_s =
        ms.shared_a.as_ref().context("shared_a scratch missing")?.view(0, &[m, si])?;
    dispatch_linear_pass(ctx, pass, sg, inp, &g_s, m, dequant_scratch)?;
    dispatch_linear_pass(ctx, pass, su, inp, &u_s, m, dequant_scratch)?;
    {
        let p = open_pass(ctx, pass)?;
        elementwise::silu_mul_bf16(ctx, p, &g_s, &u_s, &a_s)?;
        p.level_barrier(&[&a_s])?;
    }
    dispatch_linear_pass(ctx, pass, sd, &a_s, shared_buf, m, dequant_scratch)?;
    if let Some(seg) = &m_cfg.shared_expert_gate {
        dispatch_linear_pass(ctx, pass, seg, inp, shared_gate_f32, m, dequant_scratch)?;
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn run_moe_block<'a>(
    ctx: &'a MetalContext,
    pass: &mut Option<ComputePass<'a>>,
    m_cfg: &LoadedMoe,
    inp: &Tensor,
    out: &Tensor,
    m: usize,
    h: usize,
    dequant_scratch: &Tensor,
    ms: &MoeScratch,
) -> Result<()> {
    let e = m_cfg.num_experts;
    let k = m_cfg.top_k;
    let inter = m_cfg.intermediate_size;

    let router_logits = ms.router_logits.view(0, &[m, e])?;
    let topk_idx = ms.topk_idx.view(0, &[m, k])?;
    let topk_scores = ms.topk_scores.view(0, &[m, k])?;
    let expert_act = ms.expert_act.view(0, &[m * k, inter])?;
    let shared_buf = ms.shared_buf.view(0, &[m, h])?;
    let shared_zero_buf = ms.shared_zero_buf.view(0, &[m, h])?;
    let shared_gate_f32 = ms.shared_gate_f32.view(0, &[m])?;
    let shared_gate_open = ms.shared_gate_open.view(0, &[m])?;

    dispatch_linear_pass(
        ctx,
        pass,
        &m_cfg.router,
        inp,
        &router_logits,
        m,
        dequant_scratch,
    )?;
    {
        let p = open_pass(ctx, pass)?;
        if m == 1 {
            let rl1 = router_logits.view(0, &[e])?;
            let idx1 = topk_idx.view(0, &[k])?;
            let sc1 = topk_scores.view(0, &[k])?;
            moe::moe_router_topk(ctx, p, &rl1, &idx1, &sc1, m_cfg.norm_topk_prob)?;
        } else {
            moe::moe_router_topk_rows(
                ctx,
                p,
                &router_logits,
                &topk_idx,
                &topk_scores,
                m_cfg.norm_topk_prob,
            )?;
        }
        p.level_barrier(&[&topk_idx, &topk_scores])?;
    }

    #[cfg(target_os = "linux")]
    let ext_moe_ok = match (&m_cfg.expert_gate, &m_cfg.expert_up, &m_cfg.expert_down) {
        (
            LinearWeights::Affine(g),
            LinearWeights::Affine(u),
            LinearWeights::Affine(d),
        ) => {
            g.mode() == QuantMode::Affine
                && u.mode() == QuantMode::Affine
                && d.mode() == QuantMode::Affine
                && matches!(g.bits, 2 | 3 | 5 | 6)
                && u.bits == g.bits
                && u.group_size == g.group_size
                && matches!(d.bits, 2 | 3 | 5 | 6)
                && matches!(g.group_size, 32 | 64 | 128)
                && matches!(d.group_size, 32 | 64 | 128)
        }
        _ => false,
    };
    #[cfg(target_os = "linux")]
    if ext_moe_ok {
        let (
            LinearWeights::Affine(g),
            LinearWeights::Affine(u),
            LinearWeights::Affine(d),
        ) = (&m_cfg.expert_gate, &m_cfg.expert_up, &m_cfg.expert_down)
        else {
            unreachable!()
        };
        {
            let p = open_pass(ctx, pass)?;
            mlx_ext::moe_mlx_gate_up_ext(
                ctx,
                p,
                &g.codes,
                &g.scales,
                &g.biases,
                &u.codes,
                &u.scales,
                &u.biases,
                g.bits,
                g.group_size,
                h,
                inter,
                inp,
                &topk_idx,
                &expert_act,
            )?;
            p.level_barrier(&[&expert_act])?;
        }
        let has_shared = dispatch_shared_expert(
            ctx,
            pass,
            m_cfg,
            inp,
            m,
            dequant_scratch,
            &shared_buf,
            &shared_gate_f32,
            ms,
        )?;
        let shared_gate = if m_cfg.shared_expert_gate.is_some() {
            &shared_gate_f32
        } else {
            &shared_gate_open
        };
        let shared_pair = has_shared.then_some((&shared_buf, shared_gate));
        let p = open_pass(ctx, pass)?;
        mlx_ext::moe_mlx_down_combine_ext(
            ctx,
            p,
            &d.codes,
            &d.scales,
            &d.biases,
            d.bits,
            d.group_size,
            inter,
            h,
            &expert_act,
            &topk_idx,
            &topk_scores,
            shared_pair,
            out,
        )?;
        return p.memory_barrier();
    }

    let affine_ok = match (&m_cfg.expert_gate, &m_cfg.expert_up, &m_cfg.expert_down) {
        (
            LinearWeights::Affine(g),
            LinearWeights::Affine(u),
            LinearWeights::Affine(d),
        ) => {
            let bits_ok = if cfg!(target_os = "linux") {
                g.mode() == QuantMode::Affine
                    && u.mode() == QuantMode::Affine
                    && d.mode() == QuantMode::Affine
                    && g.bits == u.bits
                    && g.bits == d.bits
                    && matches!(g.bits, 4 | 8)
            } else {
                g.mode() == QuantMode::Affine
                    && u.mode() == QuantMode::Affine
                    && d.mode() == QuantMode::Affine
                    && g.bits == 4
                    && u.bits == 4
                    && d.bits == 4
            };
            bits_ok
                && g.group_size.is_multiple_of(32)
                && u.group_size.is_multiple_of(32)
                && d.group_size.is_multiple_of(32)
                && m == 1
        }
        _ => false,
    };

    if affine_ok {
        let (
            LinearWeights::Affine(g),
            LinearWeights::Affine(u),
            LinearWeights::Affine(d),
        ) = (&m_cfg.expert_gate, &m_cfg.expert_up, &m_cfg.expert_down)
        else {
            unreachable!()
        };
        {
            let p = open_pass(ctx, pass)?;
            moe::moe_gather_gemv_gate_up(
                ctx,
                p,
                g,
                u,
                inter,
                inp,
                &topk_idx,
                &expert_act,
            )?;
            p.level_barrier(&[&expert_act])?;
        }
        let has_shared = dispatch_shared_expert(
            ctx,
            pass,
            m_cfg,
            inp,
            1,
            dequant_scratch,
            &shared_buf,
            &shared_gate_f32,
            ms,
        )?;
        let shared_gate = if m_cfg.shared_expert_gate.is_some() {
            &shared_gate_f32
        } else {
            &shared_gate_open
        };
        let shared_pair = has_shared.then_some((&shared_buf, shared_gate));
        let out1 = out.view(0, &[h])?;
        let idx1 = topk_idx.view(0, &[k])?;
        let sc1 = topk_scores.view(0, &[k])?;
        let p = open_pass(ctx, pass)?;
        moe::moe_gather_gemv_down_combine(
            ctx,
            p,
            d,
            h,
            &expert_act,
            &idx1,
            &sc1,
            shared_pair,
            &out1,
        )?;
        return p.memory_barrier();
    }

    if let (LinearWeights::Gguf(g), LinearWeights::Gguf(u), LinearWeights::Gguf(d)) =
        (&m_cfg.expert_gate, &m_cfg.expert_up, &m_cfg.expert_down)
        && g.parts.len() == 1
        && u.parts.len() == 1
        && d.parts.len() == 1
    {
        let (gq, uq, dq) = (&g.parts[0], &u.parts[0], &d.parts[0]);
        let shapes_match = gq.ty == uq.ty
            && gq.cols == uq.cols
            && gq.row_bytes == uq.row_bytes
            && gq.rows == e * inter
            && uq.rows == e * inter
            && dq.rows == e * h
            && inter <= dq.cols
            && inter > 0
            && h > 0
            && e > 0;
        let grouped_cmat = m > 1
            && shapes_match
            && e <= 512
            && ctx.matrix_units()
            && qwen_gguf::moe_grouped_supports(gq.ty, dq.ty)
            && gq.cols.is_multiple_of(64)
            && dq.cols.is_multiple_of(64)
            && inter.is_multiple_of(32)
            && h.is_multiple_of(64)
            && ms.gguf_group(dq.cols, h).is_some_and(|sc| sc.capacity() >= m * k);
        let grouped_sgemm = m > 1
            && shapes_match
            && e <= 512
            && !ctx.matrix_units()
            && qwen_gguf::moe_grouped_sgemm_supports(gq.ty, dq.ty)
            && gq.cols.is_multiple_of(32)
            && dq.cols.is_multiple_of(32)
            && ms.gguf_group(dq.cols, h).is_some_and(|sc| sc.capacity() >= m * k);
        if grouped_cmat || grouped_sgemm {
            let has_shared = dispatch_shared_expert(
                ctx,
                pass,
                m_cfg,
                inp,
                m,
                dequant_scratch,
                &shared_buf,
                &shared_gate_f32,
                ms,
            )?;
            let shared = if has_shared {
                let sg = if m_cfg.shared_expert_gate.is_some() {
                    &shared_gate_f32
                } else {
                    &shared_gate_open
                };
                qwen_gguf::SharedAdd { out: &shared_buf, gate: sg }
            } else {
                qwen_gguf::SharedAdd { out: &shared_zero_buf, gate: &shared_gate_open }
            };
            let sc = ms.gguf_group(dq.cols, h).context("MoE group scratch missing")?;
            let p = open_pass(ctx, pass)?;
            if grouped_cmat {
                qwen_gguf::moe_grouped(
                    ctx,
                    p,
                    gq,
                    uq,
                    dq,
                    inter,
                    h,
                    inp,
                    &topk_idx,
                    &topk_scores,
                    shared,
                    out,
                    sc,
                    None,
                    m,
                    k,
                    e,
                )?;
            } else {
                qwen_gguf::moe_grouped_sgemm(
                    ctx,
                    p,
                    gq,
                    uq,
                    dq,
                    inter,
                    h,
                    inp,
                    &topk_idx,
                    &topk_scores,
                    shared,
                    out,
                    sc,
                    None,
                    m,
                    k,
                    e,
                )?;
            }
            return p.memory_barrier();
        }
        let ungrouped_ok = shapes_match
            && gguf_moe_gate_up_supports(gq.ty)
            && gguf_moe_down_supports(dq.ty)
            && gq.cols.is_multiple_of(32)
            && inter.is_multiple_of(32);
        if ungrouped_ok {
            {
                let p = open_pass(ctx, pass)?;
                qwen_gguf::moe_gate_up(
                    ctx,
                    p,
                    gq,
                    uq,
                    inter,
                    inp,
                    &topk_idx,
                    &expert_act,
                    m,
                    k,
                )?;
                p.level_barrier(&[&expert_act])?;
            }
            let has_shared = dispatch_shared_expert(
                ctx,
                pass,
                m_cfg,
                inp,
                m,
                dequant_scratch,
                &shared_buf,
                &shared_gate_f32,
                ms,
            )?;
            let shared = has_shared.then(|| {
                let sg = if m_cfg.shared_expert_gate.is_some() {
                    &shared_gate_f32
                } else {
                    &shared_gate_open
                };
                qwen_gguf::SharedAdd { out: &shared_buf, gate: sg }
            });
            let p = open_pass(ctx, pass)?;
            qwen_gguf::moe_down(
                ctx,
                p,
                dq,
                inter,
                h,
                &expert_act,
                &topk_idx,
                &topk_scores,
                shared,
                out,
                m,
                k,
            )?;
            return p.memory_barrier();
        }
    }

    // Exact f32 fallback for unsupported expert formats or tiny synthetic dims.
    flush_pass(pass)?;
    let indices = topk_idx.to_u32()?;
    let scores = topk_scores.to_f32()?;
    let inp_f32 = inp.to_f32()?;
    let mut out_f32 = vec![0.0f32; m * h];
    for r in 0..m {
        let x_row = &inp_f32[r * h..(r + 1) * h];
        let acc = &mut out_f32[r * h..(r + 1) * h];
        for s in 0..k {
            let ex = indices[r * k + s] as usize;
            let w_s = scores[r * k + s];
            let mut gate_v = vec![0.0f32; inter];
            let mut up_v = vec![0.0f32; inter];
            let mut act_v = vec![0.0f32; inter];
            matvec_linear_rows(
                &m_cfg.expert_gate,
                ex * inter,
                inter,
                x_row,
                &mut gate_v,
            )?;
            matvec_linear_rows(&m_cfg.expert_up, ex * inter, inter, x_row, &mut up_v)?;
            for i in 0..inter {
                let gv = gate_v[i];
                act_v[i] = (gv / (1.0 + (-gv).exp())) * up_v[i];
            }
            let mut down_v = vec![0.0f32; h];
            matvec_linear_rows(&m_cfg.expert_down, ex * h, h, &act_v, &mut down_v)?;
            for i in 0..h {
                acc[i] += w_s * down_v[i];
            }
        }
        if let (Some(sg), Some(su), Some(sd)) =
            (&m_cfg.shared_gate, &m_cfg.shared_up, &m_cfg.shared_down)
        {
            let si = sg.out_features();
            let mut g_v = vec![0.0f32; si];
            let mut u_v = vec![0.0f32; si];
            let mut a_v = vec![0.0f32; si];
            let mut d_v = vec![0.0f32; h];
            matvec_linear_rows(sg, 0, si, x_row, &mut g_v)?;
            matvec_linear_rows(su, 0, si, x_row, &mut u_v)?;
            for i in 0..si {
                let gv = g_v[i];
                a_v[i] = (gv / (1.0 + (-gv).exp())) * u_v[i];
            }
            matvec_linear_rows(sd, 0, h, &a_v, &mut d_v)?;
            let scale = if let Some(seg) = &m_cfg.shared_expert_gate {
                let mut sg_out = [0.0f32; 1];
                matvec_linear_rows(seg, 0, 1, x_row, &mut sg_out)?;
                1.0 / (1.0 + (-sg_out[0]).exp())
            } else {
                1.0
            };
            for i in 0..h {
                acc[i] += scale * d_v[i];
            }
        }
    }
    let out_bf16: Vec<bf16> = out_f32.into_iter().map(bf16::from_f32).collect();
    out.write_bytes(bytemuck::cast_slice(&out_bf16))
}

fn matvec_linear_rows(
    w: &LinearWeights,
    row_start: usize,
    rows: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let k = x.len();
    match w {
        LinearWeights::Affine(qw) => {
            let mut row_buf = vec![bf16::from_f32(0.0); k];
            for (r, slot) in out.iter_mut().take(rows).enumerate() {
                dequant_affine_row_into(qw, row_start + r, &mut row_buf)?;
                let mut acc = 0.0f32;
                for i in 0..k {
                    acc += row_buf[i].to_f32() * x[i];
                }
                *slot = acc;
            }
        }
        LinearWeights::Gguf(gw) => {
            let mut remaining = rows;
            let mut cur_start = row_start;
            let mut out_off = 0usize;
            for q in &gw.parts {
                if cur_start >= q.rows {
                    cur_start -= q.rows;
                    continue;
                }
                let take = remaining.min(q.rows - cur_start);
                let mut row_f = vec![0.0f32; k];
                for r in 0..take {
                    let start = (cur_start + r) * q.row_bytes;
                    gguf::dequantize(
                        q.ty,
                        &q.t.raw_bytes()[start..start + q.row_bytes],
                        &mut row_f,
                    )?;
                    let mut acc = 0.0f32;
                    for i in 0..k {
                        acc += row_f[i] * x[i];
                    }
                    out[out_off + r] = acc;
                }
                out_off += take;
                remaining -= take;
                cur_start = 0;
                if remaining == 0 {
                    break;
                }
            }
        }
    }
    Ok(())
}

fn dequant_affine_row_into(
    qw: &QuantWeights,
    row: usize,
    dst: &mut [bf16],
) -> Result<()> {
    let k = qw.in_features();
    ensure!(dst.len() == k, "row buffer len {} != K {k}", dst.len());
    if qw.mode() == QuantMode::Mxfp8 {
        let groups = k / 32;
        let code_bytes = qw.codes.raw_bytes();
        let scale_bytes = qw.scales.raw_bytes();
        let c_row = &code_bytes[row * k..(row + 1) * k];
        let s_row = &scale_bytes[row * groups..(row + 1) * groups];
        for (i, d) in dst.iter_mut().enumerate() {
            let b = c_row[i];
            let s = match s_row[i / 32] {
                0 => f32::from_bits(0x0040_0000),
                255 => f32::NAN,
                e => f32::from_bits(u32::from(e) << 23),
            };
            let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
            let exp = (b >> 3) & 0x0f;
            let man = f32::from(b & 0x07);
            let q = if exp == 15 && (b & 0x07) == 7 {
                f32::NAN
            } else if exp == 0 {
                sign * man * f32::from_bits((127 - 9) << 23)
            } else {
                sign * (1.0 + man / 8.0)
                    * f32::from_bits((127 + u32::from(exp) - 7) << 23)
            };
            *d = bf16::from_f32(q * s);
        }
        return Ok(());
    }
    let gs = qw.group_size;
    let groups = k / gs;
    let words = qw.codes.shape()[1];
    let codes: &[u32] = bytemuck::cast_slice(qw.codes.raw_bytes());
    let scales: &[bf16] = bytemuck::cast_slice(qw.scales.raw_bytes());
    let biases: &[bf16] = bytemuck::cast_slice(qw.biases.raw_bytes());
    let c_row = &codes[row * words..(row + 1) * words];
    let s_row = &scales[row * groups..(row + 1) * groups];
    let b_row = &biases[row * groups..(row + 1) * groups];
    let bits = qw.bits;
    let mask = (1u32 << bits) - 1;
    for (i, d) in dst.iter_mut().enumerate() {
        let g = i / gs;
        let bit_pos = i * bits;
        let w_idx = bit_pos >> 5;
        let bit_off = bit_pos & 31;
        let mut q = (c_row[w_idx] >> bit_off) & mask;
        if bit_off + bits > 32 {
            q |= (c_row[w_idx + 1] << (32 - bit_off)) & mask;
        }
        let w = s_row[g].to_f32() * (q as f32) + b_row[g].to_f32();
        *d = bf16::from_f32(w);
    }
    Ok(())
}

fn split_cols_host(src: &Tensor, dsts: &[&Tensor], m: usize) -> Result<()> {
    let total: usize = src.numel() / m;
    let raw: &[bf16] = bytemuck::cast_slice(src.raw_bytes());
    let mut col_off = 0usize;
    for d in dsts {
        let w = d.numel() / m;
        let mut out = vec![bf16::from_f32(0.0); m * w];
        for r in 0..m {
            out[r * w..(r + 1) * w]
                .copy_from_slice(&raw[r * total + col_off..r * total + col_off + w]);
        }
        d.write_bytes(bytemuck::cast_slice(&out))?;
        col_off += w;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_gdn_block<'a>(
    ctx: &'a MetalContext,
    pass: &mut Option<ComputePass<'a>>,
    gdn: &LoadedGdn,
    st: &GdnState,
    inp: &Tensor,
    out: &Tensor,
    m: usize,
    dequant_scratch: &Tensor,
    scratch: Option<&GdnScratch>,
) -> Result<()> {
    let qkv_dim = (2 * gdn.k_heads + gdn.v_heads) * gdn.head_dim;
    let v_dim = gdn.v_heads * gdn.head_dim;

    if gdn.head_dim == qwen36::GDN_DIM
        && gdn.conv_kernel == 4
        && gdn.k_heads > 0
        && gdn.v_heads.is_multiple_of(gdn.k_heads)
        && let Some(gdn_sc) = scratch
    {
        let scratch_bytes = dequant_scratch.byte_len();
        if gdn.tiled_key_heads
            && let Some(gs) = &gdn_sc.tiled
            && linear_uses_gpu_for(ctx, &gdn.qkv, inp, m, DType::F32, scratch_bytes)
            && linear_uses_gpu_for(ctx, &gdn.gate, inp, m, DType::F32, scratch_bytes)
            && linear_uses_gpu_for(ctx, &gdn.alpha, inp, m, DType::F32, scratch_bytes)
            && linear_uses_gpu_for(ctx, &gdn.beta, inp, m, DType::F32, scratch_bytes)
        {
            let qkv_f = gs.qkv_f32.view(0, &[m * qkv_dim])?;
            let gate_f = gs.gate_f32.view(0, &[m * v_dim])?;
            let alpha_f = gs.alpha_f32.view(0, &[m * gdn.v_heads])?;
            let beta_f = gs.beta_f32.view(0, &[m * gdn.v_heads])?;
            let y_f = gs.y_f32.view(0, &[m * v_dim])?;
            let y_bf = gs.y_bf16.view(0, &[m, v_dim])?;
            {
                let p = open_pass(ctx, pass)?;
                if let (Some(qq), Some(qg), Some(qa), Some(qb)) = (
                    gguf_part_if_gemv(ctx, &gdn.qkv, inp, m, DType::F32, scratch_bytes),
                    gguf_part_if_gemv(
                        ctx,
                        &gdn.gate,
                        inp,
                        m,
                        DType::F32,
                        scratch_bytes,
                    ),
                    gguf_part_if_gemv(
                        ctx,
                        &gdn.alpha,
                        inp,
                        m,
                        DType::F32,
                        scratch_bytes,
                    ),
                    gguf_part_if_gemv(
                        ctx,
                        &gdn.beta,
                        inp,
                        m,
                        DType::F32,
                        scratch_bytes,
                    ),
                ) {
                    dispatch_gguf_gemv_grouped(
                        ctx,
                        p,
                        inp,
                        &[(qq, &qkv_f), (qg, &gate_f), (qa, &alpha_f), (qb, &beta_f)],
                        m,
                    )?;
                } else {
                    dispatch_linear(ctx, p, &gdn.qkv, inp, &qkv_f, m, dequant_scratch)?;
                    if linear_uses_dequant_scratch(
                        ctx,
                        &gdn.qkv,
                        inp,
                        m,
                        DType::F32,
                        scratch_bytes,
                    ) {
                        p.level_barrier(&[&qkv_f])?;
                    }
                    dispatch_linear(
                        ctx,
                        p,
                        &gdn.gate,
                        inp,
                        &gate_f,
                        m,
                        dequant_scratch,
                    )?;
                    if linear_uses_dequant_scratch(
                        ctx,
                        &gdn.gate,
                        inp,
                        m,
                        DType::F32,
                        scratch_bytes,
                    ) {
                        p.level_barrier(&[&gate_f])?;
                    }
                    dispatch_linear(
                        ctx,
                        p,
                        &gdn.alpha,
                        inp,
                        &alpha_f,
                        m,
                        dequant_scratch,
                    )?;
                    if linear_uses_dequant_scratch(
                        ctx,
                        &gdn.alpha,
                        inp,
                        m,
                        DType::F32,
                        scratch_bytes,
                    ) {
                        p.level_barrier(&[&alpha_f])?;
                    }
                    dispatch_linear(
                        ctx,
                        p,
                        &gdn.beta,
                        inp,
                        &beta_f,
                        m,
                        dequant_scratch,
                    )?;
                }
                p.memory_barrier()?;
                let params = qwen36::GdnParams {
                    conv_w: &gdn.conv_w_f32_ck,
                    ssm_a: &gdn.ssm_a_neg_exp_f32,
                    dt_bias: &gdn.dt_bias_f32,
                    norm: &gdn.norm_w_f32,
                };
                let state = qwen36::GdnState { conv: &st.conv, s: &st.state };
                if m <= 4 {
                    qwen36::gdn_step(
                        ctx,
                        p,
                        &params,
                        &state,
                        None,
                        &qkv_f,
                        &alpha_f,
                        &beta_f,
                        &gate_f,
                        &y_f,
                        m,
                        gdn.k_heads,
                        gdn.eps,
                    )?;
                    p.memory_barrier()?;
                    qwen36::gdn_conv_window(ctx, p, &params, &state, None, &qkv_f, m)?;
                } else {
                    let c_f = gs.c_f32.view(0, &[m * qkv_dim])?;
                    let o_f = gs.o_f32.view(0, &[m * v_dim])?;
                    let gchunk_views = if m >= qwen36::GDN_CHUNK_MIN_ROWS
                        && m <= gs.gchunk_max_m
                        && gdn.v_heads / gdn.k_heads <= 3
                        && let Some(gc) = &gs.gchunk
                    {
                        let shapes =
                            qwen36::gdn_chunk_shapes(m, gdn.k_heads, gdn.v_heads);
                        Some([
                            gc[0].view(0, &[shapes[0].0])?,
                            gc[1].view(0, &[shapes[1].0])?,
                            gc[2].view(0, &[shapes[2].0])?,
                            gc[3].view(0, &[shapes[3].0])?,
                            gc[4].view(0, &[shapes[4].0])?,
                        ])
                    } else {
                        None
                    };
                    let chunk_ref = gchunk_views
                        .as_ref()
                        .map(|[qkv, w, u, p, g]| qwen36::GdnChunk { qkv, w, u, p, g });
                    qwen36::gdn(
                        ctx,
                        p,
                        &params,
                        &state,
                        None,
                        chunk_ref.as_ref(),
                        &qkv_f,
                        &alpha_f,
                        &beta_f,
                        &gate_f,
                        &c_f,
                        &o_f,
                        &y_f,
                        m,
                        gdn.k_heads,
                        gdn.eps,
                    )?;
                }
                p.memory_barrier()?;
                elementwise::cast_f32_to_bf16(ctx, p, &y_f, &y_bf)?;
                p.memory_barrier()?;
            }
            return dispatch_linear_pass(
                ctx,
                pass,
                &gdn.out,
                &y_bf,
                out,
                m,
                dequant_scratch,
            );
        }

        if !gdn.tiled_key_heads
            && let Some(gs) = &gdn_sc.grouped
            && let Some(conv_win) = &st.conv_bf16
            && linear_uses_gpu_for(ctx, &gdn.qkv, inp, m, DType::BF16, scratch_bytes)
            && linear_uses_gpu_for(ctx, &gdn.gate, inp, m, DType::BF16, scratch_bytes)
            && linear_uses_gpu_for(ctx, &gdn.alpha, inp, m, DType::BF16, scratch_bytes)
            && linear_uses_gpu_for(ctx, &gdn.beta, inp, m, DType::BF16, scratch_bytes)
        {
            let qkv_bf = gs.qkv_bf16.view(0, &[m, qkv_dim])?;
            let conv_out_bf = gs.conv_out_bf16.view(0, &[m, qkv_dim])?;
            let gate_bf = gs.gate_bf16.view(0, &[m, v_dim])?;
            let alpha_bf = gs.alpha_bf16.view(0, &[m, gdn.v_heads])?;
            let beta_bf = gs.beta_bf16.view(0, &[m, gdn.v_heads])?;
            let y_bf = gs.y_bf16.view(0, &[m, v_dim])?;
            let scale = (gdn::GDN_HEAD_DIM as f32).sqrt().recip();
            {
                let p = open_pass(ctx, pass)?;
                if let (Some(qq), Some(qg), Some(qa), Some(qb)) = (
                    gguf_part_if_gemv(
                        ctx,
                        &gdn.qkv,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                    ),
                    gguf_part_if_gemv(
                        ctx,
                        &gdn.gate,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                    ),
                    gguf_part_if_gemv(
                        ctx,
                        &gdn.alpha,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                    ),
                    gguf_part_if_gemv(
                        ctx,
                        &gdn.beta,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                    ),
                ) {
                    dispatch_gguf_gemv_grouped(
                        ctx,
                        p,
                        inp,
                        &[
                            (qq, &qkv_bf),
                            (qg, &gate_bf),
                            (qa, &alpha_bf),
                            (qb, &beta_bf),
                        ],
                        m,
                    )?;
                } else {
                    dispatch_linear(
                        ctx,
                        p,
                        &gdn.qkv,
                        inp,
                        &qkv_bf,
                        m,
                        dequant_scratch,
                    )?;
                    if linear_uses_dequant_scratch(
                        ctx,
                        &gdn.qkv,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                    ) {
                        p.level_barrier(&[&qkv_bf])?;
                    }
                    dispatch_linear(
                        ctx,
                        p,
                        &gdn.gate,
                        inp,
                        &gate_bf,
                        m,
                        dequant_scratch,
                    )?;
                    if linear_uses_dequant_scratch(
                        ctx,
                        &gdn.gate,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                    ) {
                        p.level_barrier(&[&gate_bf])?;
                    }
                    dispatch_linear(
                        ctx,
                        p,
                        &gdn.alpha,
                        inp,
                        &alpha_bf,
                        m,
                        dequant_scratch,
                    )?;
                    if linear_uses_dequant_scratch(
                        ctx,
                        &gdn.alpha,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                    ) {
                        p.level_barrier(&[&alpha_bf])?;
                    }
                    dispatch_linear(
                        ctx,
                        p,
                        &gdn.beta,
                        inp,
                        &beta_bf,
                        m,
                        dequant_scratch,
                    )?;
                }
                p.memory_barrier()?;
                if m == 1 {
                    let qkv1 = qkv_bf.view(0, &[qkv_dim])?;
                    let conv_out1 = conv_out_bf.view(0, &[qkv_dim])?;
                    let gate1 = gate_bf.view(0, &[v_dim])?;
                    let alpha1 = alpha_bf.view(0, &[gdn.v_heads])?;
                    let beta1 = beta_bf.view(0, &[gdn.v_heads])?;
                    let y1 = y_bf.view(0, &[v_dim])?;
                    #[cfg(target_os = "linux")]
                    let fused = gdn::gdn_step_conv_gated_fused(
                        ctx,
                        p,
                        &qkv1,
                        conv_win,
                        &gdn.conv_w_bf16_kc,
                        &alpha1,
                        &beta1,
                        &gdn.a_log_f32,
                        &gdn.dt_bias_bf16,
                        &st.state,
                        &gate1,
                        &gdn.norm_w_f32,
                        &y1,
                        scale,
                        gdn.k_heads,
                        gdn.eps,
                        gdn::GdnGate::Silu,
                    )?;
                    #[cfg(not(target_os = "linux"))]
                    let fused = false;
                    if !fused {
                        gdn::conv1d_step(
                            ctx,
                            p,
                            conv_win,
                            &qkv1,
                            &gdn.conv_w_bf16_kc,
                            &conv_out1,
                        )?;
                        p.memory_barrier()?;
                        gdn::gdn_step_gated_fused(
                            ctx,
                            p,
                            &conv_out1,
                            &alpha1,
                            &beta1,
                            &gdn.a_log_f32,
                            &gdn.dt_bias_bf16,
                            &st.state,
                            &gate1,
                            &gdn.norm_w_f32,
                            &y1,
                            scale,
                            gdn.k_heads,
                            gdn.eps,
                            gdn::GdnGate::Silu,
                        )?;
                    }
                } else {
                    let win_out = gs.conv_win_out_bf16.view(0, &[qkv_dim, 3])?;
                    let conv_win_v = conv_win.view(0, &[qkv_dim, 3])?;
                    let qk_norm = gs
                        .qk_norm_bf16
                        .view(0, &[m, 2 * gdn.k_heads * gdn::GDN_HEAD_DIM])?;
                    let decay = gs.decay_f32.view(0, &[m, gdn.v_heads])?;
                    let beta_f = gs.beta_f32.view(0, &[m, gdn.v_heads])?;
                    let staging = gdn::GdnRegscanStaging {
                        qk_norm: &qk_norm,
                        decay: &decay,
                        beta: &beta_f,
                        chunk: None,
                    };
                    gdn::conv1d_prefill(
                        ctx,
                        p,
                        &conv_win_v,
                        &win_out,
                        &qkv_bf,
                        &gdn.conv_w_bf16_kc,
                        &conv_out_bf,
                    )?;
                    p.memory_barrier()?;
                    elementwise::copy_words(ctx, p, &win_out, &conv_win_v)?;
                    gdn::gdn_prefill(
                        ctx,
                        p,
                        &conv_out_bf,
                        &alpha_bf,
                        &beta_bf,
                        &gdn.a_log_f32,
                        &gdn.dt_bias_bf16,
                        &staging,
                        &st.state,
                        &y_bf,
                        scale,
                        gdn.k_heads,
                    )?;
                    p.memory_barrier()?;
                    gdn::gated_rmsnorm(
                        ctx,
                        p,
                        &y_bf,
                        &gate_bf,
                        &gdn.norm_w_f32,
                        &y_bf,
                        gdn.eps,
                        gdn::GdnGate::Silu,
                    )?;
                }
                p.memory_barrier()?;
            }
            return dispatch_linear_pass(
                ctx,
                pass,
                &gdn.out,
                &y_bf,
                out,
                m,
                dequant_scratch,
            );
        }
    }

    flush_pass(pass)?;
    run_gdn_block_host(ctx, gdn, st, inp, out, m, dequant_scratch)
}

#[allow(clippy::too_many_arguments)]
fn run_gdn_block_host(
    ctx: &MetalContext,
    gdn: &LoadedGdn,
    st: &GdnState,
    inp: &Tensor,
    out: &Tensor,
    m: usize,
    dequant_scratch: &Tensor,
) -> Result<()> {
    let qkv_dim = (2 * gdn.k_heads + gdn.v_heads) * gdn.head_dim;
    let v_dim = gdn.v_heads * gdn.head_dim;
    let k_dim = gdn.k_heads * gdn.head_dim;
    let qkv_t = Tensor::zeros(ctx, &[m, qkv_dim], DType::BF16)?;
    let gate_t = Tensor::zeros(ctx, &[m, v_dim], DType::BF16)?;
    let alpha_t = Tensor::zeros(ctx, &[m, gdn.v_heads], DType::BF16)?;
    let beta_t = Tensor::zeros(ctx, &[m, gdn.v_heads], DType::BF16)?;

    let mut pass = None;
    dispatch_linear_pass(ctx, &mut pass, &gdn.qkv, inp, &qkv_t, m, dequant_scratch)?;
    dispatch_linear_pass(ctx, &mut pass, &gdn.gate, inp, &gate_t, m, dequant_scratch)?;
    dispatch_linear_pass(
        ctx,
        &mut pass,
        &gdn.alpha,
        inp,
        &alpha_t,
        m,
        dequant_scratch,
    )?;
    dispatch_linear_pass(ctx, &mut pass, &gdn.beta, inp, &beta_t, m, dequant_scratch)?;
    flush_pass(&mut pass)?;

    let qkv_f = qkv_t.to_f32()?;
    let gate_f = gate_t.to_f32()?;
    let alpha_f = alpha_t.to_f32()?;
    let beta_f = beta_t.to_f32()?;
    let mut state = st.state.to_f32()?;
    let mut conv_win = st.conv.to_f32()?;
    let conv_len = st.conv_len;
    let conv_row_major =
        gdn.tiled_key_heads && gdn.head_dim == qwen36::GDN_DIM && gdn.conv_kernel == 4;
    let hd = gdn.head_dim;
    let vpk = gdn.v_heads / gdn.k_heads;
    let scale = (hd as f32).sqrt().recip();
    let mut y_bf = vec![bf16::from_f32(0.0); m * v_dim];

    for t in 0..m {
        // Depthwise causal conv1d + SiLU on qkv[t].
        let mut conv_out = vec![0.0f32; qkv_dim];
        for c in 0..qkv_dim {
            let x_c = qkv_f[t * qkv_dim + c];
            let mut acc = 0.0f32;
            for k in 0..conv_len {
                let w_prev = if conv_row_major {
                    conv_win[k * qkv_dim + c]
                } else {
                    conv_win[c * conv_len.max(1) + k]
                };
                acc += w_prev * gdn.conv_w[k * qkv_dim + c];
            }
            acc += x_c * gdn.conv_w[conv_len * qkv_dim + c];
            if conv_len > 0 {
                if conv_row_major {
                    for k in 0..conv_len - 1 {
                        conv_win[k * qkv_dim + c] = conv_win[(k + 1) * qkv_dim + c];
                    }
                    conv_win[(conv_len - 1) * qkv_dim + c] = x_c;
                } else {
                    let row = &mut conv_win[c * conv_len..(c + 1) * conv_len];
                    row.copy_within(1..conv_len, 0);
                    row[conv_len - 1] = x_c;
                }
            }
            conv_out[c] = acc / (1.0 + (-acc).exp());
        }

        let q = &conv_out[..k_dim];
        let k_vec = &conv_out[k_dim..2 * k_dim];
        let v_vec = &conv_out[2 * k_dim..];

        for vh in 0..gdn.v_heads {
            let kh = if gdn.tiled_key_heads { vh % gdn.k_heads } else { vh / vpk };
            let mut qn = q[kh * hd..(kh + 1) * hd].to_vec();
            let mut kn = k_vec[kh * hd..(kh + 1) * hd].to_vec();
            let q_norm = qn.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            let k_norm = kn.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            for x in &mut qn {
                *x = (*x / q_norm) * scale;
            }
            for x in &mut kn {
                *x /= k_norm;
            }

            let ax = alpha_f[t * gdn.v_heads + vh] + gdn.dt_bias[vh];
            let sp = if ax > 20.0 { ax } else { (1.0 + ax.exp()).ln() };
            let neg_exp_a =
                if gdn.ssm_a_is_neg_exp { gdn.ssm_a[vh] } else { -gdn.ssm_a[vh].exp() };
            let decay = (neg_exp_a * sp).exp();
            let beta = 1.0 / (1.0 + (-beta_f[t * gdn.v_heads + vh]).exp());

            let mat = &mut state[vh * hd * hd..(vh + 1) * hd * hd];
            for x in mat.iter_mut() {
                *x *= decay;
            }
            let mut head_out = vec![0.0f32; hd];
            for vi in 0..hd {
                let mut kv = 0.0f32;
                for ki in 0..hd {
                    kv += kn[ki] * mat[ki * hd + vi];
                }
                let delta = (v_vec[vh * hd + vi] - kv) * beta;
                let mut o = 0.0f32;
                for ki in 0..hd {
                    mat[ki * hd + vi] += kn[ki] * delta;
                    o += qn[ki] * mat[ki * hd + vi];
                }
                head_out[vi] = o;
            }

            // Gated RMSNorm with SiLU(gate).
            let rms = (head_out.iter().map(|x| x * x).sum::<f32>() / (hd as f32)
                + gdn.eps)
                .sqrt();
            let g_base = t * v_dim + vh * hd;
            for vi in 0..hd {
                let gv = gate_f[g_base + vi];
                let z = gv / (1.0 + (-gv).exp());
                let norm = (head_out[vi] / rms) * gdn.norm_w[vi];
                y_bf[g_base + vi] = bf16::from_f32(norm * z);
            }
        }
    }

    st.state.write_bytes(bytemuck::cast_slice(&state))?;
    st.conv.write_bytes(bytemuck::cast_slice(&conv_win))?;

    let y_t =
        Tensor::from_bytes(ctx, bytemuck::cast_slice(&y_bf), &[m, v_dim], DType::BF16)?;
    let mut pass = None;
    dispatch_linear_pass(ctx, &mut pass, &gdn.out, &y_t, out, m, dequant_scratch)?;
    flush_pass(&mut pass)
}

fn top_k_probs(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let denom: f32 = logits.iter().map(|v| (*v - max_l).exp()).sum();
    let mut pairs: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, v)| (i as u32, (*v - max_l).exp() / denom.max(1e-30)))
        .collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    pairs.truncate(k);
    pairs
}
