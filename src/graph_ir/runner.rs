//! Native GPU executor for validated and optimized [`ModelGraphSpec`] graphs.
//!
//! Loads weights directly through [`crate::weights::Loader`] (supporting both
//! MLX 4/6/8-bit affine triples and raw BF16 matrices), allocates per-attention
//! KV caches and reusable scratch buffers on [`MetalContext`], and dispatches
//! Lily's native Vulkan (Borealis) kernels.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context as _, Result, bail, ensure};
use half::bf16;

use crate::gguf::{self, GgmlType, Gguf};
use crate::graph_ir::spec::{
    GraphOp, ModelGraphSpec, expand_layer_template, strip_weight_suffix,
};
use crate::kernels::attention::{self, KvCache, KvFormat};
use crate::kernels::mlx_ext;
use crate::kernels::qwen_gguf::QWeight;
use crate::kernels::{Rope, elementwise, gemm, moe, norm, quant, qwen_gguf, skinny};
use crate::metal::{ComputePass, MetalContext};
use crate::safetensors::{Checkpoint, SafetensorsDType};
use crate::tensor::{DType, Tensor};
use crate::weights::{GgufLinear, LinearWeights, Loader, QuantMode, QuantWeights};

/// Maximum sequence chunk fed to a single GPU prefill pass. Larger prompts
/// are processed in chunks of at most this size so `skinny` kernels cover
/// short prompts without allocating massive BF16 dequant staging buffers.
pub(crate) const PREFILL_CHUNK: usize = 64;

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
    /// F32 `[qkv_dim * conv_kernel]` tap-major causal depthwise conv weights.
    conv_w: Vec<f32>,
    /// F32 `[v_heads]` `A_log` decay parameter.
    ssm_a: Vec<f32>,
    /// F32 `[v_heads]` dt bias.
    dt_bias: Vec<f32>,
    /// F32 `[head_dim]` output gated RMSNorm weights.
    norm_w: Vec<f32>,
    k_heads: usize,
    v_heads: usize,
    head_dim: usize,
    eps: f32,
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
    /// FP32 causal conv window `[qkv_dim, conv_kernel - 1]` (oldest first).
    pub(crate) conv: Tensor,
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
        Ok(Self {
            state: Tensor::zeros(ctx, &[v_heads, head_dim, head_dim], DType::F32)?,
            conv: Tensor::zeros(ctx, &[qkv_dim, conv_len.max(1)], DType::F32)?,
            qkv_dim,
            conv_len,
            v_heads,
            head_dim,
        })
    }

    pub(crate) fn reset(&self) -> Result<()> {
        let z_s = vec![0u8; self.state.byte_len()];
        self.state.write_bytes(&z_s)?;
        let z_c = vec![0u8; self.conv.byte_len()];
        self.conv.write_bytes(&z_c)?;
        Ok(())
    }

    pub(crate) fn bytes(&self) -> usize {
        self.state.byte_len() + self.conv.byte_len()
    }

    pub(crate) fn snapshot_host(&self) -> Result<(Vec<u8>, Vec<u8>)> {
        Ok((self.state.raw_bytes().to_vec(), self.conv.raw_bytes().to_vec()))
    }

    pub(crate) fn restore_host(
        &self,
        state_bytes: &[u8],
        conv_bytes: &[u8],
    ) -> Result<()> {
        self.state.write_bytes(state_bytes)?;
        self.conv.write_bytes(conv_bytes)?;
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
        Ok(())
    }
}

/// Loaded immutable weights and compiled schedule for a [`ModelGraphSpec`],
/// shared by [`GraphRunner`] and [`crate::graph_ir::GraphModel`].
pub(crate) struct LoadedGraph {
    pub(crate) spec: ModelGraphSpec,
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
    pub(crate) max_fused_out: usize,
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
    acts: ActPool,
}

impl ExecScratch {
    pub(crate) fn new(
        ctx: &MetalContext,
        graph: &LoadedGraph,
        max_seq: usize,
    ) -> Result<Self> {
        let max_seq = max_seq.max(1);
        let splits = attention::sdpa_split_scratch_splits(max_seq).max(1);
        let h = graph.spec.dims.hidden_size;
        Ok(Self {
            splits,
            split_partials: Tensor::zeros(
                ctx,
                &[graph.max_nq * splits * graph.max_hd],
                DType::F32,
            )?,
            split_stats: Tensor::zeros(ctx, &[graph.max_nq * splits * 2], DType::F32)?,
            dequant_scratch: Tensor::zeros(
                ctx,
                &[graph.max_dequant_elems.max(1)],
                DType::BF16,
            )?,
            fused_scratch: Tensor::zeros(
                ctx,
                &[PREFILL_CHUNK, graph.max_fused_out.max(1)],
                DType::BF16,
            )?,
            ids_buf: Tensor::zeros(ctx, &[PREFILL_CHUNK], DType::U32)?,
            embed_host_buf: Vec::new(),
            final_norm_out: Tensor::zeros(ctx, &[1, h], DType::BF16)?,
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
        let mut max_fused_out = 1usize;
        let mut max_nq = spec.dims.num_attention_heads;
        let mut max_hd = spec.dims.head_dim;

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
                    } => {
                        let qkv_dim = (2 * k_heads + v_heads) * head_dim;
                        let v_dim = v_heads * head_dim;
                        let gdn_index = gdn_shapes.len();
                        gdn_shapes.push((qkv_dim, *conv_kernel, *v_heads, *head_dim));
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
                        let conv_w = load_norm_bf16(
                            ctx,
                            &loader,
                            &expand_layer_template(conv_weight, layer_idx),
                        )?
                        .to_f32()?;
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
                        LoadedOp::GdnBlock {
                            gdn_index,
                            input: input.clone(),
                            output: output.clone(),
                            gdn: Box::new(LoadedGdn {
                                qkv,
                                gate,
                                alpha,
                                beta,
                                out,
                                conv_w,
                                ssm_a,
                                dt_bias,
                                norm_w,
                                k_heads: *k_heads,
                                v_heads: *v_heads,
                                head_dim: *head_dim,
                                eps: *eps,
                            }),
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

                        LoadedOp::MoeBlock {
                            input: input.clone(),
                            output: output.clone(),
                            moe: Box::new(LoadedMoe {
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
                            }),
                        }
                    }
                };
                ops.push(loaded);
            }
            layers.push(LoadedLayer { ops });
        }

        drop(loader);
        Ok(Self {
            spec: spec.clone(),
            embed,
            final_norm,
            lm_head,
            layers,
            kv_shapes,
            gdn_shapes,
            max_nq,
            max_hd,
            max_dequant_elems,
            max_fused_out,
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
        let max_dequant_elems = h * h;
        let mut max_fused_out = 1usize;
        let mut max_nq = spec.dims.num_attention_heads;
        let mut max_hd = spec.dims.head_dim;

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
                        let total_out: usize = outputs.iter().map(|(_, n)| *n).sum();
                        max_fused_out = max_fused_out.max(total_out);
                        let mut parts = Vec::with_capacity(weights.len());
                        for ((_, out_f), w) in outputs.iter().zip(weights.iter()) {
                            parts.push(load_gguf_qweight(
                                ctx,
                                gguf,
                                &expand_layer_template(w, layer_idx),
                                *out_f,
                                *in_features,
                            )?);
                        }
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
                    } => {
                        let qkv_dim = (2 * k_heads + v_heads) * head_dim;
                        let v_dim = v_heads * head_dim;
                        let gdn_index = gdn_shapes.len();
                        gdn_shapes.push((qkv_dim, *conv_kernel, *v_heads, *head_dim));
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
                        let conv_w = load_gguf_f32_vec(
                            gguf,
                            &expand_layer_template(conv_weight, layer_idx),
                        )?;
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
                        LoadedOp::GdnBlock {
                            gdn_index,
                            input: input.clone(),
                            output: output.clone(),
                            gdn: Box::new(LoadedGdn {
                                qkv,
                                gate,
                                alpha,
                                beta,
                                out,
                                conv_w,
                                ssm_a,
                                dt_bias,
                                norm_w,
                                k_heads: *k_heads,
                                v_heads: *v_heads,
                                head_dim: *head_dim,
                                eps: *eps,
                            }),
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
                        LoadedOp::MoeBlock {
                            input: input.clone(),
                            output: output.clone(),
                            moe: Box::new(LoadedMoe {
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
                            }),
                        }
                    }
                };
                ops.push(loaded);
            }
            layers.push(LoadedLayer { ops });
        }

        Ok(Self {
            spec: spec.clone(),
            embed,
            final_norm,
            lm_head,
            layers,
            kv_shapes,
            gdn_shapes,
            max_nq,
            max_hd,
            max_dequant_elems,
            max_fused_out,
        })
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
    /// require CPU fallback (e.g. traditional RoPE, softcap/sliding-window
    /// attention, multi-token linear bias, `GdnBlock`, `MoeBlock`, or logit
    /// scaling/softcap).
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
                    for (dst, &src) in
                        exec.embed_host_buf[r * h..(r + 1) * h].iter_mut().zip(&row_f32)
                    {
                        *dst = bf16::from_f32(src);
                    }
                }
                x_init
                    .write_bytes(bytemuck::cast_slice(&exec.embed_host_buf[..m * h]))?;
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
                        if linear_uses_gpu(weight, m) {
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
                            if m == 1 {
                                let out2 = exec.acts.alloc_out(
                                    ctx,
                                    output,
                                    out_f,
                                    1,
                                    &[output],
                                )?;
                                let p = open_pass(ctx, pass)?;
                                elementwise::add_bf16(ctx, p, &out, b, &out2)?;
                                p.memory_barrier()?;
                            } else {
                                flush_pass(pass)?;
                                add_bias_host(&out, b, m, out_f)?;
                            }
                        }
                    }
                    LoadedOp::FusedLinear { input, outputs, weight, total_out } => {
                        let inp = exec.acts.get(input, m)?;
                        let fused_out = exec.fused_scratch.view(0, &[m, *total_out])?;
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
                        let dst_refs: Vec<&Tensor> = out_tensors.iter().collect();
                        if linear_uses_gpu(weight, m) {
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
                        if !self.spec.rope.traditional {
                            let q_v = q_t.view(0, &[m, *num_q_heads, *head_dim])?;
                            let k_v = k_t.view(0, &[m, *num_kv_heads, *head_dim])?;
                            let p = open_pass(ctx, pass)?;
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
                            p.memory_barrier()?;
                        } else {
                            flush_pass(pass)?;
                            rope_traditional_host(
                                &q_t,
                                m,
                                *num_q_heads,
                                *head_dim,
                                *rot,
                                base_pos,
                                self.spec.rope.theta,
                            )?;
                            rope_traditional_host(
                                &k_t,
                                m,
                                *num_kv_heads,
                                *head_dim,
                                *rot,
                                base_pos,
                                self.spec.rope.theta,
                            )?;
                        }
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

                        let gpu_ok =
                            sliding_window.is_none() && logit_softcap.is_none();
                        if gpu_ok {
                            let p = open_pass(ctx, pass)?;
                            if m == 1 {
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
                        } else {
                            flush_pass(pass)?;
                            attention_host_masked(
                                &q_t,
                                kv,
                                &out_t,
                                base_pos,
                                m,
                                *num_q_heads,
                                *scale,
                                *sliding_window,
                                *logit_softcap,
                            )?;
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
                                ctx, p, &o_flat, &g_t, &gated,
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
                        flush_pass(pass)?;
                        let g = exec.acts.get(gate, m)?;
                        let u = exec.acts.get(up, m)?;
                        let width = g.shape()[1];
                        let out =
                            exec.acts.alloc_out(ctx, output, width, m, &[gate, up])?;
                        gelu_mul_host(&g, &u, &out)?;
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
                        elementwise::sigmoid_mul_bf16(ctx, p, &inp, &g, &out)?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::SquaredRelu { input, output, tanh_clamp_scale } => {
                        flush_pass(pass)?;
                        let inp = exec.acts.get(input, m)?;
                        let width = inp.shape()[1];
                        let out =
                            exec.acts.alloc_out(ctx, output, width, m, &[input])?;
                        squared_relu_host(&inp, &out, *tanh_clamp_scale)?;
                    }
                    LoadedOp::GdnBlock { gdn_index, input, output, gdn } => {
                        flush_pass(pass)?;
                        let inp = exec.acts.get(input, m)?;
                        let out = exec.acts.alloc_out(ctx, output, h, m, &[input])?;
                        run_gdn_block(
                            ctx,
                            gdn,
                            &gdn_states[*gdn_index],
                            &inp,
                            &out,
                            m,
                            h,
                            &exec.dequant_scratch,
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
                        flush_pass(pass)?;
                        let inp = exec.acts.get(input, m)?;
                        let width = inp.shape()[1];
                        let out =
                            exec.acts.alloc_out(ctx, output, width, m, &[input])?;
                        scale_host(&inp, &out, *factor)?;
                    }
                    LoadedOp::MoeBlock { input, output, moe: m_cfg } => {
                        flush_pass(pass)?;
                        let inp = exec.acts.get(input, m)?;
                        let out = exec.acts.alloc_out(ctx, output, h, m, &[input])?;
                        run_moe_block(
                            ctx,
                            m_cfg,
                            &inp,
                            &out,
                            m,
                            h,
                            &exec.dequant_scratch,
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
                if linear_uses_gpu(w, 1) {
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
                    if linear_uses_gpu(&lw, 1) {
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
            flush_pass(pass)?;
            let mut logits = logits_buf.to_f32()?;
            for v in &mut logits {
                if let Some(s) = scale {
                    *v *= s;
                }
                if let Some(c) = cap {
                    *v = c * (*v / c).tanh();
                }
            }
            logits_buf.write_bytes(bytemuck::cast_slice(&logits))?;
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

/// Returns true when [`dispatch_linear`] encodes GPU kernels into `pass`
/// without reading `x` or writing `y` on the host.
fn linear_uses_gpu(w: &LinearWeights, m: usize) -> bool {
    match w {
        LinearWeights::Affine(_) => true,
        LinearWeights::Gguf(gw) => {
            if gw.parts.len() != 1 {
                return false;
            }
            let q = &gw.parts[0];
            let gpu_gemv_ok = matches!(
                q.ty,
                GgmlType::Bf16
                    | GgmlType::F16
                    | GgmlType::Q4_0
                    | GgmlType::Q8_0
                    | GgmlType::Q2K
                    | GgmlType::Q4K
                    | GgmlType::Q5K
                    | GgmlType::Q6K
            );
            (gpu_gemv_ok && m <= qwen_gguf::GEMV_MAX_ROWS_CMAT)
                || q.ty == GgmlType::Bf16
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
            if gw.parts.len() == 1 {
                let q = &gw.parts[0];
                let gpu_gemv_ok = matches!(
                    q.ty,
                    GgmlType::Bf16
                        | GgmlType::F16
                        | GgmlType::Q4_0
                        | GgmlType::Q8_0
                        | GgmlType::Q2K
                        | GgmlType::Q4K
                        | GgmlType::Q5K
                        | GgmlType::Q6K
                );
                if gpu_gemv_ok && m <= qwen_gguf::GEMV_MAX_ROWS_CMAT {
                    return qwen_gguf::gemv(ctx, pass, q, x, y, m);
                }
                if q.ty == GgmlType::Bf16 {
                    let x2 = x.view(0, &[m, q.cols])?;
                    return gemm::gemm_bf16_nt_raw(ctx, pass, &x2, q, y);
                }
            }
            // Exact host fallback for multi-part fused GGUF linears or types
            // outside the native GEMV/BF16-GEMM fast path (callers that hold an
            // open pass check `linear_uses_gpu` and flush before calling
            // `dispatch_linear_host`).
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
    if linear_uses_gpu(w, m) {
        let p = open_pass(ctx, pass)?;
        dispatch_linear(ctx, p, w, x, y, m, dequant_scratch)?;
        p.memory_barrier()
    } else {
        flush_pass(pass)?;
        dispatch_linear_host(w, x, y, m)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_moe_block(
    ctx: &MetalContext,
    m_cfg: &LoadedMoe,
    inp: &Tensor,
    out: &Tensor,
    m: usize,
    h: usize,
    dequant_scratch: &Tensor,
) -> Result<()> {
    let e = m_cfg.num_experts;
    let k = m_cfg.top_k;
    let inter = m_cfg.intermediate_size;

    let router_logits = Tensor::zeros(ctx, &[m, e], DType::F32)?;
    let topk_idx = Tensor::zeros(ctx, &[m, k], DType::U32)?;
    let topk_scores = Tensor::zeros(ctx, &[m, k], DType::F32)?;

    let mut pass = None;
    dispatch_linear_pass(
        ctx,
        &mut pass,
        &m_cfg.router,
        inp,
        &router_logits,
        m,
        dequant_scratch,
    )?;
    {
        let p = open_pass(ctx, &mut pass)?;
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
        let expert_act = Tensor::zeros(ctx, &[m * k, inter], DType::BF16)?;
        {
            let p = open_pass(ctx, &mut pass)?;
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
        let shared_buf = Tensor::zeros(ctx, &[m, h], DType::BF16)?;
        let shared_gate_f32 = if m_cfg.shared_expert_gate.is_some() {
            Tensor::zeros(ctx, &[m], DType::F32)?
        } else {
            Tensor::from_f32(ctx, &vec![20.0f32; m], &[m])?
        };
        let shared_pair = if let (Some(sg), Some(su), Some(sd)) =
            (&m_cfg.shared_gate, &m_cfg.shared_up, &m_cfg.shared_down)
        {
            let si = sg.out_features();
            let g_s = Tensor::zeros(ctx, &[m, si], DType::BF16)?;
            let u_s = Tensor::zeros(ctx, &[m, si], DType::BF16)?;
            let a_s = Tensor::zeros(ctx, &[m, si], DType::BF16)?;
            dispatch_linear_pass(ctx, &mut pass, sg, inp, &g_s, m, dequant_scratch)?;
            dispatch_linear_pass(ctx, &mut pass, su, inp, &u_s, m, dequant_scratch)?;
            {
                let p = open_pass(ctx, &mut pass)?;
                elementwise::silu_mul_bf16(ctx, p, &g_s, &u_s, &a_s)?;
                p.level_barrier(&[&a_s])?;
            }
            dispatch_linear_pass(
                ctx,
                &mut pass,
                sd,
                &a_s,
                &shared_buf,
                m,
                dequant_scratch,
            )?;
            if let Some(seg) = &m_cfg.shared_expert_gate {
                dispatch_linear_pass(
                    ctx,
                    &mut pass,
                    seg,
                    inp,
                    &shared_gate_f32,
                    m,
                    dequant_scratch,
                )?;
            }
            Some((&shared_buf, &shared_gate_f32))
        } else {
            None
        };
        {
            let p = open_pass(ctx, &mut pass)?;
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
        }
        return flush_pass(&mut pass);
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
        let expert_act = Tensor::zeros(ctx, &[k, inter], DType::BF16)?;
        {
            let p = open_pass(ctx, &mut pass)?;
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
        let shared_buf = Tensor::zeros(ctx, &[1, h], DType::BF16)?;
        let shared_gate_f32 = if m_cfg.shared_expert_gate.is_some() {
            Tensor::zeros(ctx, &[1], DType::F32)?
        } else {
            // Un-gated shared expert: large positive logit -> sigmoid(20) ~ 1.0.
            Tensor::from_f32(ctx, &[20.0f32], &[1])?
        };
        let shared_pair = if let (Some(sg), Some(su), Some(sd)) =
            (&m_cfg.shared_gate, &m_cfg.shared_up, &m_cfg.shared_down)
        {
            let si = sg.out_features();
            let g_s = Tensor::zeros(ctx, &[1, si], DType::BF16)?;
            let u_s = Tensor::zeros(ctx, &[1, si], DType::BF16)?;
            let a_s = Tensor::zeros(ctx, &[1, si], DType::BF16)?;
            dispatch_linear_pass(ctx, &mut pass, sg, inp, &g_s, 1, dequant_scratch)?;
            dispatch_linear_pass(ctx, &mut pass, su, inp, &u_s, 1, dequant_scratch)?;
            {
                let p = open_pass(ctx, &mut pass)?;
                elementwise::silu_mul_bf16(ctx, p, &g_s, &u_s, &a_s)?;
                p.level_barrier(&[&a_s])?;
            }
            dispatch_linear_pass(
                ctx,
                &mut pass,
                sd,
                &a_s,
                &shared_buf,
                1,
                dequant_scratch,
            )?;
            if let Some(seg) = &m_cfg.shared_expert_gate {
                dispatch_linear_pass(
                    ctx,
                    &mut pass,
                    seg,
                    inp,
                    &shared_gate_f32,
                    1,
                    dequant_scratch,
                )?;
            }
            Some((&shared_buf, &shared_gate_f32))
        } else {
            None
        };
        let out1 = out.view(0, &[h])?;
        let idx1 = topk_idx.view(0, &[k])?;
        let sc1 = topk_scores.view(0, &[k])?;
        {
            let p = open_pass(ctx, &mut pass)?;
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
        }
        return flush_pass(&mut pass);
    }

    // Exact f32 fallback for multi-row MoE or raw BF16 experts.
    flush_pass(&mut pass)?;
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

fn add_bias_host(out: &Tensor, bias: &Tensor, m: usize, n: usize) -> Result<()> {
    let mut data = out.to_f32()?;
    let b = bias.to_f32()?;
    for r in 0..m {
        for c in 0..n {
            data[r * n + c] += b[c];
        }
    }
    let bf: Vec<bf16> = data.into_iter().map(bf16::from_f32).collect();
    out.write_bytes(bytemuck::cast_slice(&bf))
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

fn gelu_mul_host(g: &Tensor, u: &Tensor, out: &Tensor) -> Result<()> {
    let gv = g.to_f32()?;
    let uv = u.to_f32()?;
    let c = (2.0f32 / core::f32::consts::PI).sqrt();
    let res: Vec<bf16> = gv
        .iter()
        .zip(&uv)
        .map(|(&x, &y)| {
            let gelu = 0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh());
            bf16::from_f32(gelu * y)
        })
        .collect();
    out.write_bytes(bytemuck::cast_slice(&res))
}

fn squared_relu_host(
    inp: &Tensor,
    out: &Tensor,
    tanh_clamp_scale: Option<f32>,
) -> Result<()> {
    let res: Vec<bf16> = inp
        .to_f32()?
        .into_iter()
        .map(|x| {
            let r = x.max(0.0);
            let mut v = r * r;
            if let Some(s) = tanh_clamp_scale
                && s > 0.0
            {
                v = s * (v / s).tanh();
            }
            bf16::from_f32(v)
        })
        .collect();
    out.write_bytes(bytemuck::cast_slice(&res))
}

#[allow(clippy::too_many_arguments)]
fn run_gdn_block(
    ctx: &MetalContext,
    gdn: &LoadedGdn,
    st: &GdnState,
    inp: &Tensor,
    out: &Tensor,
    m: usize,
    h: usize,
    dequant_scratch: &Tensor,
) -> Result<()> {
    let qkv_dim = (2 * gdn.k_heads + gdn.v_heads) * gdn.head_dim;
    let v_dim = gdn.v_heads * gdn.head_dim;
    let k_dim = gdn.k_heads * gdn.head_dim;
    let qkv_t = Tensor::zeros(ctx, &[m, qkv_dim], DType::BF16)?;
    let gate_t = Tensor::zeros(ctx, &[m, v_dim], DType::BF16)?;
    let alpha_t = Tensor::zeros(ctx, &[m, gdn.v_heads], DType::BF16)?;
    let beta_t = Tensor::zeros(ctx, &[m, gdn.v_heads], DType::BF16)?;

    let pass = ctx.begin()?;
    dispatch_linear(ctx, &pass, &gdn.qkv, inp, &qkv_t, m, dequant_scratch)?;
    dispatch_linear(ctx, &pass, &gdn.gate, inp, &gate_t, m, dequant_scratch)?;
    dispatch_linear(ctx, &pass, &gdn.alpha, inp, &alpha_t, m, dequant_scratch)?;
    dispatch_linear(ctx, &pass, &gdn.beta, inp, &beta_t, m, dequant_scratch)?;
    pass.commit_wait()?;

    let qkv_f = qkv_t.to_f32()?;
    let gate_f = gate_t.to_f32()?;
    let alpha_f = alpha_t.to_f32()?;
    let beta_f = beta_t.to_f32()?;
    let mut state = st.state.to_f32()?;
    let mut conv_win = st.conv.to_f32()?;
    let conv_len = st.conv_len;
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
                acc += conv_win[c * conv_len.max(1) + k] * gdn.conv_w[k * qkv_dim + c];
            }
            acc += x_c * gdn.conv_w[conv_len * qkv_dim + c];
            if conv_len > 0 {
                let row = &mut conv_win[c * conv_len..(c + 1) * conv_len];
                row.copy_within(1..conv_len, 0);
                row[conv_len - 1] = x_c;
            }
            conv_out[c] = acc / (1.0 + (-acc).exp());
        }

        let q = &conv_out[..k_dim];
        let k_vec = &conv_out[k_dim..2 * k_dim];
        let v_vec = &conv_out[2 * k_dim..];

        for vh in 0..gdn.v_heads {
            let kh = vh / vpk;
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
            let decay = (-gdn.ssm_a[vh].exp() * sp).exp();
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
    let _ = h;
    let pass = ctx.begin()?;
    dispatch_linear(ctx, &pass, &gdn.out, &y_t, out, m, dequant_scratch)?;
    pass.commit_wait()
}

fn scale_host(inp: &Tensor, out: &Tensor, factor: f32) -> Result<()> {
    let res: Vec<bf16> =
        inp.to_f32()?.into_iter().map(|v| bf16::from_f32(v * factor)).collect();
    out.write_bytes(bytemuck::cast_slice(&res))
}

fn rope_traditional_host(
    t: &Tensor,
    m: usize,
    heads: usize,
    hd: usize,
    rot: usize,
    base_pos: usize,
    theta: f32,
) -> Result<()> {
    let mut data = t.to_f32()?;
    let stride = heads * hd;
    for r in 0..m {
        let pos = (base_pos + r) as f32;
        for h in 0..heads {
            let base = r * stride + h * hd;
            for i in (0..rot).step_by(2) {
                let freq = pos / theta.powf((i as f32) / (rot as f32));
                let (sin, cos) = freq.sin_cos();
                let x0 = data[base + i];
                let x1 = data[base + i + 1];
                data[base + i] = x0 * cos - x1 * sin;
                data[base + i + 1] = x0 * sin + x1 * cos;
            }
        }
    }
    let bf: Vec<bf16> = data.into_iter().map(bf16::from_f32).collect();
    t.write_bytes(bytemuck::cast_slice(&bf))
}

#[allow(clippy::too_many_arguments)]
fn attention_host_masked(
    q: &Tensor,
    kv: &AttentionState,
    out: &Tensor,
    base_pos: usize,
    m: usize,
    num_q_heads: usize,
    scale: f32,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
) -> Result<()> {
    let q_f = q.to_f32()?;
    let k_raw: &[bf16] = bytemuck::cast_slice(kv.k.values.raw_bytes());
    let v_raw: &[bf16] = bytemuck::cast_slice(kv.v.values.raw_bytes());
    let (kvh, max_seq, hd) = (kv.num_kv_heads, kv.max_seq, kv.head_dim);
    let group = num_q_heads / kvh;
    let mut o_bf = vec![bf16::from_f32(0.0); m * num_q_heads * hd];
    for t in 0..m {
        let end = base_pos + t + 1;
        let start = sliding_window.map_or(0, |w| end.saturating_sub(w));
        for qh in 0..num_q_heads {
            let kvh_i = qh / group;
            let q_vec =
                &q_f[(t * num_q_heads + qh) * hd..(t * num_q_heads + qh + 1) * hd];
            let mut scores = Vec::with_capacity(end - start);
            let mut max_s = f32::NEG_INFINITY;
            for p in start..end {
                let k_off = (kvh_i * max_seq + p) * hd;
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += q_vec[d] * k_raw[k_off + d].to_f32();
                }
                let mut s = dot * scale;
                if let Some(cap) = logit_softcap
                    && cap > 0.0
                {
                    s = cap * (s / cap).tanh();
                }
                if s > max_s {
                    max_s = s;
                }
                scores.push(s);
            }
            let mut sum = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum += *s;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for d in 0..hd {
                let mut acc = 0.0f32;
                for (j, p) in (start..end).enumerate() {
                    let v_off = (kvh_i * max_seq + p) * hd;
                    acc += scores[j] * inv * v_raw[v_off + d].to_f32();
                }
                o_bf[(t * num_q_heads + qh) * hd + d] = bf16::from_f32(acc);
            }
        }
    }
    out.write_bytes(bytemuck::cast_slice(&o_bf))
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
