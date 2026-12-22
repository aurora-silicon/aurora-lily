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
use half::{bf16, f16};

use crate::gguf::{self, GgmlType, Gguf};
use crate::graph_ir::spec::{
    GraphOp, ModelGraphSpec, expand_layer_template, strip_weight_suffix,
};
use crate::graph_ir::state::{GdnAlt, LayerStatePlan, LayerStateSlot, UnifiedState};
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

/// Default prompt prefill chunk cap on unconstrained matrix-unit GPUs,
/// matching [`crate::qwen36::Qwen36Model::PREFILL_ROWS`] so 1024–2048 token
/// prompts read all model weights once instead of splitting across multiple
/// passes.
pub(crate) const PREFILL_CHUNK: usize = 2048;

/// Conservative prompt prefill chunk cap on non-matrix-unit GPUs (e.g. M4) or
/// under `--memory-limit-gb` so scratch stays within tight memory budgets.
pub(crate) const PREFILL_CHUNK_LIMITED: usize = 512;

/// Hard upper bound honored when `LILY_PREFILL_CHUNK` overrides the default.
const PREFILL_CHUNK_MAX: usize = 4096;

/// Chooses the per-graph prefill chunk size from device capabilities, memory
/// policy, optional `LILY_PREFILL_CHUNK` override, model `max_pos`, and any
/// active Linux ANE chunk cap.
fn choose_prefill_chunk(
    ctx: &MetalContext,
    max_pos: usize,
    constrained_memory: bool,
    ane_chunk_m: Option<usize>,
) -> usize {
    let default_cap = if ctx.matrix_units() && !constrained_memory {
        PREFILL_CHUNK
    } else {
        PREFILL_CHUNK_LIMITED
    };
    let requested = std::env::var("LILY_PREFILL_CHUNK")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&c| c > 0)
        .map_or(default_cap, |c| c.clamp(MAX_BATCH_ROWS, PREFILL_CHUNK_MAX));
    let mut cap = max_pos.max(1).min(requested);
    if let Some(cm) = ane_chunk_m {
        cap = cap.min(cm.max(1));
    }
    cap.max(1)
}

/// Maximum chained neural MTP drafts per step (`--mtp-drafts` up to 7,
/// verifying 8 rows including the pending token).
pub(crate) const MTP_MAX_DRAFTS: usize = 7;

/// Maximum drafts verified in a single wide pass (16 rows including the
/// pending token, matching wide verbatim `ContextCopy` bursts on full-resident
/// `>= 48 GiB` devices).
pub(crate) const WIDE_MAX_DRAFTS: usize = qwen_gguf::GEMV_MAX_ROWS_CMAT - 1;

/// Maximum concurrent session / verify rows supported by
/// [`LoadedGraph::forward_layout_pass`] with [`LogitsMode::All`] (16, matching
/// `qwen36::MAX_ROWS` / `qwen_gguf::GEMV_MAX_ROWS_CMAT` and enabling 1+15
/// verbatim `ContextCopy` verification on full-resident `>= 48 GiB` devices).
pub(crate) const MAX_BATCH_ROWS: usize = qwen_gguf::GEMV_MAX_ROWS_CMAT;
/// Alias matching `qwen36::MAX_ROWS`.
pub(crate) const MAX_ROWS: usize = MAX_BATCH_ROWS;
const _: () = assert!(MAX_BATCH_ROWS == 16);
const _: () = assert!(MAX_BATCH_ROWS <= qwen_gguf::GEMV_MAX_ROWS_CMAT);
const _: () = assert!(MAX_BATCH_ROWS <= PREFILL_CHUNK_LIMITED);
const _: () = assert!(MAX_BATCH_ROWS <= PREFILL_CHUNK);

/// Lookahead rows reserved past `context_cap` so a wide verify pass never
/// crosses the KV cache boundary.
const LOOKAHEAD: usize = MAX_ROWS;

/// A greedy draft whose probability under the MTP head is below this is not
/// proposed (GLM's heuristic): raw MTP softmax at temperature 1.
const DRAFT_MIN_PROB: f32 = 0.3;

/// Minimum cumulative probability `prod(p_0..=p_i)` for chained greedy MTP
/// proposals past the first token (overridable via `LILY_QWEN36_CHAIN_PROB`).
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

/// Maximum KV cache capacity (rounded down to a multiple of 4) for `context`,
/// reserving [`LOOKAHEAD`] speculative verification rows.
pub(crate) fn capacity_cap(context: usize) -> usize {
    (context + LOOKAHEAD).min(attention::MAX_SEQ) / 4 * 4
}

/// Whether a draft may be proposed for the token at `p`: its verify pass feeds
/// rows `p` and `p + 1`, and the MTP head's catch-up writes row `p + 2`.
pub(crate) fn draft_fits(p: usize, max_capacity: usize) -> bool {
    p + 3 <= max_capacity
}

/// The MTP pairs a finished verify pass from `pos0` writes (`pos0 + 1 ..= pos0 + pairs`)
/// within `capacity` rows. Returns `(pairs, draft_ok)`.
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

/// Plans `(draft_depth, verify_max_drafts)` for a loaded model given whether a
/// drafter is present, the requested `--mtp-drafts`, any `--memory-limit-gb`
/// cap, and the device's recommended GPU working set.
pub(crate) fn plan_draft_limits(
    has_drafter: bool,
    requested_drafts: usize,
    memory_limit: Option<u64>,
    working_set_bytes: u64,
) -> (usize, usize) {
    if !has_drafter || requested_drafts == 0 {
        return (0, 0);
    }
    let draft_depth = requested_drafts.min(MTP_MAX_DRAFTS);
    let wide_ok =
        crate::engine::calibration::wide_verify_ok(memory_limit, working_set_bytes);
    let verify_max_drafts = if wide_ok { WIDE_MAX_DRAFTS } else { draft_depth };
    (draft_depth, verify_max_drafts)
}

/// Converts one Q8_0 block (f16 scale, 32 int8) into a Q4_0 block (f16 scale,
/// 16 bytes of nibbles: value `j` low, `j + 16` high), matching llama.cpp's
/// `quantize_row_q4_0_ref`.
fn q8_0_to_q4_0(b: &[u8], out: &mut [u8]) {
    let d8 = f16::from_le_bytes([b[0], b[1]]).to_f32();
    let x: [f32; 32] = std::array::from_fn(|i| d8 * f32::from(b[2 + i] as i8));
    let max =
        x.iter().copied().fold(0f32, |m, v| if v.abs() > m.abs() { v } else { m });
    let d = max / -8.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    out[..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
    let q = |v: f32| ((v * id + 8.5) as i32).clamp(0, 15) as u8;
    for j in 0..16 {
        out[2 + j] = q(x[j]) | (q(x[j + 16]) << 4);
    }
}

/// Optional loader flags for [`LoadedGraph::load_gguf_with_options`].
#[derive(Clone, Debug)]
pub(crate) struct GraphLoadOptions {
    /// Path to a DFlash / DFlash2 draft checkpoint directory, if requested.
    pub(crate) dflash2: Option<std::path::PathBuf>,
    /// Maximum speculative draft depth requested (`0` disables drafter loading).
    pub(crate) draft_depth: usize,
    /// Optional byte limit from `--memory-limit-gb`. When `Some`, selects compact
    /// DFlash2 packing (on non-MU GPUs), limits prefill chunk size, disables
    /// wide 16-row verification and hybrid MTP fallback, and runs `fit_context`.
    pub(crate) memory_limit: Option<u64>,
    /// Maximum checkpoints per session used when fitting `--memory-limit-gb`.
    pub(crate) session_checkpoints: Option<usize>,
    /// How cached GDN states are stored in session snapshots (`Exact` or `Int8`).
    pub(crate) cached_states: crate::kernels::state_codec::CachedStates,
    /// Maximum speculative draft count requested (`--mtp-drafts`).
    pub(crate) mtp_drafts: usize,
    /// Original model path for sibling `mtp-*.gguf` discovery when `gguf.path`
    /// differs from the user-supplied checkpoint path.
    pub(crate) source_path: Option<std::path::PathBuf>,
    /// Enable ANE prefill offload for dense `qwen35` GGUFs on non-matrix-unit Linux GPUs.
    pub(crate) enable_ane: bool,
}

impl Default for GraphLoadOptions {
    fn default() -> Self {
        Self {
            dflash2: None,
            draft_depth: 0,
            memory_limit: None,
            session_checkpoints: None,
            cached_states: crate::kernels::state_codec::CachedStates::default(),
            mtp_drafts: 0,
            source_path: None,
            enable_ane: true,
        }
    }
}

/// One contiguous session slice packed inside a [`LoadedGraph::forward_layout_pass`] batch.
pub(crate) struct SessionRun<'s> {
    pub state: &'s UnifiedState,
    pub pos: usize,
    pub len: usize,
}

/// Which output rows [`LoadedGraph::forward_layout_pass`] projects through `lm_head`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LogitsMode {
    None,
    Last,
    All,
}

/// Scheduling parameters for chunked prefill and batched decode execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillBatchConfig {
    /// Tokens processed per forward chunk (`1..=prefill_chunk`).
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

fn kv_slot(state: &UnifiedState, kv_index: usize) -> Result<(&KvCache, &KvCache)> {
    let slot = state
        .slots()
        .get(kv_index)
        .with_context(|| format!("KV slot index {kv_index} out of bounds"))?;
    match slot {
        LayerStateSlot::LinearKv { k, v, .. } => Ok((k, v)),
        _ => bail!("layer slot {kv_index} is not a LinearKv slot"),
    }
}

struct GdnSlotRef<'a> {
    state: &'a Tensor,
    conv: &'a Tensor,
    conv_bf16: Option<&'a Tensor>,
    alt: Option<&'a GdnAlt>,
    conv_len: usize,
}

fn gdn_slot(
    state: &UnifiedState,
    kv_count: usize,
    gdn_index: usize,
) -> Result<GdnSlotRef<'_>> {
    let idx = kv_count + gdn_index;
    let slot = state
        .slots()
        .get(idx)
        .with_context(|| format!("GDN slot index {idx} out of bounds"))?;
    match slot {
        LayerStateSlot::Gdn { state, conv, conv_bf16, alt, conv_len, .. } => {
            Ok(GdnSlotRef {
                state,
                conv,
                conv_bf16: conv_bf16.as_ref(),
                alt: alt.as_deref(),
                conv_len: *conv_len,
            })
        }
        _ => bail!("layer slot {idx} is not a Gdn slot"),
    }
}

/// Pre-allocated ping-pong activation buffer pool so forward passes borrow
/// [`ExecScratch`] immutably and no GPU kernel ever aliases a read-only input
/// with a writable output.
pub(crate) struct ActPool {
    /// Pre-allocated `slot_name -> (width -> [buf0, buf1])`.
    slots: HashMap<String, HashMap<usize, [Tensor; 2]>>,
}

impl ActPool {
    fn new(
        ctx: &MetalContext,
        max_m: usize,
        act_slots: &[(String, usize)],
    ) -> Result<Self> {
        let mut slots: HashMap<String, HashMap<usize, [Tensor; 2]>> = HashMap::new();
        for (name, width) in act_slots {
            if *width == 0 {
                continue;
            }
            let by_w = slots.entry(name.clone()).or_default();
            if let std::collections::hash_map::Entry::Vacant(e) = by_w.entry(*width) {
                let b0 = Tensor::zeros(ctx, &[max_m, *width], DType::BF16)?;
                let b1 = Tensor::zeros(ctx, &[max_m, *width], DType::BF16)?;
                e.insert([b0, b1]);
            }
        }
        Ok(Self { slots })
    }

    fn state<'p, 'n>(&'p self) -> ActState<'p, 'n> {
        ActState { pool: self, active: HashMap::new() }
    }
}

/// Per-forward-pass activation parity map kept on the stack so [`ActPool`]
/// stays immutable across calls.
struct ActState<'p, 'n> {
    pool: &'p ActPool,
    active: HashMap<&'n str, (usize, usize)>,
}

impl<'p, 'n> ActState<'p, 'n> {
    fn get(&self, name: &str, m: usize) -> Result<Tensor> {
        let &(width, parity) = self
            .active
            .get(name)
            .with_context(|| format!("activation {name:?} is not bound"))?;
        let pair =
            self.pool.slots.get(name).and_then(|by_w| by_w.get(&width)).with_context(
                || format!("activation slot ({name:?}, {width}) missing"),
            )?;
        pair[parity].view(0, &[m, width])
    }

    /// Retrieves a pre-allocated output buffer guaranteed not to alias any of
    /// `avoid` (the current op's input activation names).
    fn alloc_out(
        &mut self,
        name: &'n str,
        width: usize,
        m: usize,
        avoid: &[&str],
    ) -> Result<Tensor> {
        let pair =
            self.pool.slots.get(name).and_then(|by_w| by_w.get(&width)).with_context(
                || format!("activation slot ({name:?}, {width}) was not pre-allocated"),
            )?;
        let avoid_same_parity = avoid.iter().find_map(|&inp| {
            (inp == name).then(|| self.active.get(inp).map(|&(_, p)| p)).flatten()
        });
        let parity = match avoid_same_parity {
            Some(p) => 1 - p,
            None => self.active.get(name).map_or(0, |&(_, p)| p),
        };
        let view = pair[parity].view(0, &[m, width])?;
        self.active.insert(name, (width, parity));
        Ok(view)
    }
}

fn same_binding(a: &Tensor, b: &Tensor) -> bool {
    a.identity() == b.identity()
}

fn collect_layer_act_slots(h: usize, layer: &LoadedLayer) -> Vec<(String, usize)> {
    collect_act_slots_inner(h, "mtp_x", std::slice::from_ref(layer))
}

fn collect_act_slots(
    spec: &ModelGraphSpec,
    layers: &[LoadedLayer],
) -> Vec<(String, usize)> {
    collect_act_slots_inner(spec.dims.hidden_size, "x", layers)
}

fn collect_act_slots_inner(
    h: usize,
    initial_slot: &str,
    layers: &[LoadedLayer],
) -> Vec<(String, usize)> {
    fn record(
        widths: &mut HashMap<String, usize>,
        slots: &mut BTreeSet<(String, usize)>,
        name: &str,
        width: usize,
    ) {
        if width > 0 {
            widths.insert(name.to_string(), width);
            slots.insert((name.to_string(), width));
        }
    }
    let mut widths: HashMap<String, usize> = HashMap::new();
    let mut slots: BTreeSet<(String, usize)> = BTreeSet::new();
    record(&mut widths, &mut slots, initial_slot, h);
    for layer in layers {
        for op in &layer.ops {
            match op {
                LoadedOp::RmsNorm { input, output, weight, .. } => {
                    let w =
                        widths.get(input).copied().unwrap_or_else(|| weight.numel());
                    record(&mut widths, &mut slots, output, w);
                }
                LoadedOp::Linear { output, weight, .. } => {
                    record(&mut widths, &mut slots, output, weight.out_features());
                }
                LoadedOp::FusedLinear { outputs, .. } => {
                    for (out_name, out_f) in outputs {
                        record(&mut widths, &mut slots, out_name, *out_f);
                    }
                }
                LoadedOp::SplitQGate { q, gate, num_q_heads, head_dim, .. } => {
                    let w = num_q_heads * head_dim;
                    record(&mut widths, &mut slots, q, w);
                    record(&mut widths, &mut slots, gate, w);
                }
                LoadedOp::QkNorm {
                    q, k, num_q_heads, num_kv_heads, head_dim, ..
                }
                | LoadedOp::Rope {
                    q, k, num_q_heads, num_kv_heads, head_dim, ..
                } => {
                    record(&mut widths, &mut slots, q, num_q_heads * head_dim);
                    record(&mut widths, &mut slots, k, num_kv_heads * head_dim);
                }
                LoadedOp::GqaAttention { output, num_q_heads, head_dim, .. } => {
                    record(&mut widths, &mut slots, output, num_q_heads * head_dim);
                }
                LoadedOp::SiluMul { gate, up, output }
                | LoadedOp::GeluMul { gate, up, output } => {
                    if let Some(&w) = widths.get(gate).or_else(|| widths.get(up)) {
                        record(&mut widths, &mut slots, output, w);
                    }
                }
                LoadedOp::SigmoidMul { input, gate, output } => {
                    if let Some(&w) = widths.get(input).or_else(|| widths.get(gate)) {
                        record(&mut widths, &mut slots, output, w);
                    }
                }
                LoadedOp::SquaredRelu { input, output, .. }
                | LoadedOp::Scale { input, output, .. } => {
                    if let Some(&w) = widths.get(input) {
                        record(&mut widths, &mut slots, output, w);
                    }
                }
                LoadedOp::Add { a, b, output } => {
                    if let Some(&w) = widths.get(a).or_else(|| widths.get(b)) {
                        record(&mut widths, &mut slots, output, w);
                    }
                }
                LoadedOp::GdnBlock { output, .. }
                | LoadedOp::MoeBlock { output, .. } => {
                    record(&mut widths, &mut slots, output, h);
                }
            }
        }
    }
    slots.into_iter().collect()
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
    /// `(max_topk, max_experts, down_cols, hidden)` keyed by unique `(down_cols, hidden)`.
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
                if let Some(entry) = self
                    .gguf_groups
                    .iter_mut()
                    .find(|e| e.2 == dq.cols && e.3 == hidden)
                {
                    entry.0 = entry.0.max(moe.top_k);
                    entry.1 = entry.1.max(moe.num_experts);
                } else {
                    self.gguf_groups.push((
                        moe.top_k,
                        moe.num_experts,
                        dq.cols,
                        hidden,
                    ));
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
    y_bf16: Tensor,
    /// BF16 staging buffer so affine weights can run tiled GPU GDN prefill
    /// (`m > DENSE_SMALLM_THRESHOLD`) via `gemm_quant_bf16_nt` + `cast_bf16_to_f32`.
    proj_bf16: Tensor,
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
                    &[max_m * cfg.max_qkv_dim],
                    DType::F32,
                )?,
                gate_f32: Tensor::zeros(
                    ctx,
                    &[max_m * cfg.max_v_dim],
                    DType::F32,
                )?,
                alpha_f32: Tensor::zeros(
                    ctx,
                    &[max_m * cfg.max_v_heads],
                    DType::F32,
                )?,
                beta_f32: Tensor::zeros(
                    ctx,
                    &[max_m * cfg.max_v_heads],
                    DType::F32,
                )?,
                c_f32: Tensor::zeros(
                    ctx,
                    &[max_m * cfg.max_qkv_dim],
                    DType::F32,
                )?,
                o_f32: Tensor::zeros(
                    ctx,
                    &[max_m * cfg.max_v_dim],
                    DType::F32,
                )?,
                y_bf16: Tensor::zeros(
                    ctx,
                    &[max_m, cfg.max_v_dim],
                    DType::BF16,
                )?,
                proj_bf16: Tensor::zeros(
                    ctx,
                    &[
                        max_m,
                        cfg.max_qkv_dim.max(cfg.max_v_dim).max(cfg.max_v_heads).max(1),
                    ],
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
                    &[max_m, cfg.max_qkv_dim],
                    DType::BF16,
                )?,
                conv_out_bf16: Tensor::zeros(
                    ctx,
                    &[max_m, cfg.max_qkv_dim],
                    DType::BF16,
                )?,
                conv_win_out_bf16: Tensor::zeros(
                    ctx,
                    &[cfg.max_qkv_dim, 3],
                    DType::BF16,
                )?,
                gate_bf16: Tensor::zeros(
                    ctx,
                    &[max_m, cfg.max_v_dim],
                    DType::BF16,
                )?,
                alpha_bf16: Tensor::zeros(
                    ctx,
                    &[max_m, cfg.max_v_heads],
                    DType::BF16,
                )?,
                beta_bf16: Tensor::zeros(
                    ctx,
                    &[max_m, cfg.max_v_heads],
                    DType::BF16,
                )?,
                y_bf16: Tensor::zeros(
                    ctx,
                    &[max_m, cfg.max_v_dim],
                    DType::BF16,
                )?,
                qk_norm_bf16: Tensor::zeros(
                    ctx,
                    &[max_m, 2 * cfg.max_k_heads * gdn::GDN_HEAD_DIM],
                    DType::BF16,
                )?,
                decay_f32: Tensor::zeros(
                    ctx,
                    &[max_m, cfg.max_v_heads],
                    DType::F32,
                )?,
                beta_f32: Tensor::zeros(
                    ctx,
                    &[max_m, cfg.max_v_heads],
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
    fn new(
        ctx: &MetalContext,
        cfg: &MoeScratchCfg,
        h: usize,
        max_m: usize,
    ) -> Result<Self> {
        let e = cfg.max_experts.max(1);
        let k = cfg.max_topk.max(1);
        let inter = cfg.max_inter.max(1);
        let (shared_g, shared_u, shared_a) = if cfg.max_shared_inter > 0 {
            let si = cfg.max_shared_inter;
            (
                Some(Tensor::zeros(ctx, &[max_m, si], DType::BF16)?),
                Some(Tensor::zeros(ctx, &[max_m, si], DType::BF16)?),
                Some(Tensor::zeros(ctx, &[max_m, si], DType::BF16)?),
            )
        } else {
            (None, None, None)
        };
        let mut gguf_groups = Vec::with_capacity(cfg.gguf_groups.len());
        for &(top_k, experts, down_cols, hidden) in &cfg.gguf_groups {
            let pairs = max_m.saturating_mul(top_k);
            let sc = qwen_gguf::MoeGroupScratch::new(
                ctx, pairs, experts, down_cols, hidden,
            )?;
            gguf_groups.push(((down_cols, hidden), sc));
        }
        Ok(Self {
            router_logits: Tensor::zeros(ctx, &[max_m, e], DType::F32)?,
            topk_idx: Tensor::zeros(ctx, &[max_m, k], DType::U32)?,
            topk_scores: Tensor::zeros(ctx, &[max_m, k], DType::F32)?,
            expert_act: Tensor::zeros(ctx, &[max_m * k, inter], DType::BF16)?,
            shared_buf: Tensor::zeros(ctx, &[max_m, h], DType::BF16)?,
            shared_zero_buf: Tensor::zeros(ctx, &[max_m, h], DType::BF16)?,
            shared_gate_f32: Tensor::zeros(ctx, &[max_m], DType::F32)?,
            shared_gate_open: Tensor::from_f32(ctx, &vec![20.0f32; max_m], &[max_m])?,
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

/// Complementary GPU slice weights when a dense ANE FFN layer splits its
/// intermediate channels (`ane.i_gpu > 0`).
#[cfg(target_os = "linux")]
struct AneGpuFfnSlice {
    gate: QWeight,
    up: QWeight,
    down: QWeight,
    i_gpu: usize,
}

/// F32 staging buffers used by Linux ANE dense FFN and mixer prefill
/// (allocated only when [`LoadedGraph::ane_ffn`] is `Some`).
#[cfg(target_os = "linux")]
struct AneExecScratch {
    xn_f32: Tensor,
    sout_f32: Tensor,
    /// F32 GDN output staging (`[chunk_m, max_v_dim]`) so ANE `ssm_out`
    /// reads `qwen36::gdn`'s F32 output directly without a BF16 round-trip.
    gdn_y_f32: Option<Tensor>,
    /// F32 attention projection staging for ANE mixer offload.
    attn_qg_f32: Option<Tensor>,
    attn_k_f32: Option<Tensor>,
    attn_v_f32: Option<Tensor>,
    attn_y_f32: Option<Tensor>,
    split_g: Option<Tensor>,
    split_u: Option<Tensor>,
    split_act: Option<Tensor>,
    split_out_bf16: Option<Tensor>,
}

/// Borrowed Linux ANE mixer execution context passed into [`run_gdn_block_layout`].
#[cfg(target_os = "linux")]
struct AneGdnCtx<'s, 'r> {
    ane: &'s crate::ane_ffn::AneDenseFfn,
    layer_idx: usize,
    ring: &'s mut crate::ane_ffn::PendingRing<'r>,
    scratch: &'s AneExecScratch,
}

/// Per-layer tiled GDN inputs captured during speculative verify so accepted
/// draft rows `1..=accepted` can be replayed after rollback without re-running
/// the trunk projections.
struct GdnLayerReplayBuf {
    qkv_f32: Tensor,
    gate_f32: Tensor,
    alpha_f32: Tensor,
    beta_f32: Tensor,
}

/// Reusable GDN replay workspace sized for `MAX_BATCH_ROWS`.
pub(crate) struct GdnReplayScratch {
    layers: Vec<Option<GdnLayerReplayBuf>>,
    #[cfg(target_os = "linux")]
    replay_ptrs: Tensor,
    #[cfg(target_os = "linux")]
    replay_ptrs_cache: std::sync::Mutex<Vec<u64>>,
}

impl GdnReplayScratch {
    fn new(ctx: &MetalContext, graph: &LoadedGraph) -> Result<Self> {
        let mut layers = Vec::with_capacity(graph.gdn_shapes.len());
        let mut gdn_idx = 0usize;
        let mut tiled_count = 0usize;
        for layer in &graph.layers {
            for op in &layer.ops {
                if let LoadedOp::GdnBlock { gdn, .. } = op {
                    if gdn.tiled_key_heads
                        && gdn.head_dim == qwen36::GDN_DIM
                        && gdn.conv_kernel == 4
                    {
                        let qkv_dim = (2 * gdn.k_heads + gdn.v_heads) * gdn.head_dim;
                        let v_dim = gdn.v_heads * gdn.head_dim;
                        layers.push(Some(GdnLayerReplayBuf {
                            qkv_f32: Tensor::zeros(
                                ctx,
                                &[MAX_BATCH_ROWS * qkv_dim],
                                DType::F32,
                            )?,
                            gate_f32: Tensor::zeros(
                                ctx,
                                &[MAX_BATCH_ROWS * v_dim],
                                DType::F32,
                            )?,
                            alpha_f32: Tensor::zeros(
                                ctx,
                                &[MAX_BATCH_ROWS * gdn.v_heads],
                                DType::F32,
                            )?,
                            beta_f32: Tensor::zeros(
                                ctx,
                                &[MAX_BATCH_ROWS * gdn.v_heads],
                                DType::F32,
                            )?,
                        }));
                        tiled_count += 1;
                    } else {
                        layers.push(None);
                    }
                    gdn_idx += 1;
                }
            }
        }
        debug_assert_eq!(gdn_idx, graph.gdn_shapes.len());
        #[cfg(target_os = "linux")]
        let replay_ptrs = Tensor::zeros(
            ctx,
            &[(tiled_count.max(1)) * qwen36::GDN_REPLAY_PTRS_PER_LAYER * 2],
            DType::U32,
        )?;
        Ok(Self {
            layers,
            #[cfg(target_os = "linux")]
            replay_ptrs,
            #[cfg(target_os = "linux")]
            replay_ptrs_cache: std::sync::Mutex::new(Vec::new()),
        })
    }
}

/// The companion Qwen3.5/3.6 MTP block (`blk.<n_layer>` of `mtp-*.gguf`): a
/// full-attention block with its MoE or dense MLP, fed by `eh_proj` of the next
/// token's normed embedding and the trunk's normed hidden state, reusing the
/// trunk's embedding and LM head.
struct MtpW {
    layer: LoadedLayer,
    attn_norm: Tensor,
    kv_weight: LinearWeights,
    k_norm: Tensor,
    eh_proj: LinearWeights,
    enorm: Tensor,
    hnorm: Tensor,
    head_norm: Tensor,
    kv_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    rope_theta: f32,
    rms_eps: f32,
    mapped: gguf::Mapped,
    checkpoint_id: String,
}

/// Per-session state for the companion Qwen3.5/3.6 MTP head.
pub(crate) struct GenericMtpState {
    pub(crate) k: KvCache,
    pub(crate) v: KvCache,
    pub(crate) pending_h: Tensor,
    pub(crate) pos: usize,
    pub(crate) max_capacity: usize,
}

impl GenericMtpState {
    pub(crate) fn new(
        ctx: &MetalContext,
        kv_heads: usize,
        head_dim: usize,
        hidden: usize,
        capacity: usize,
        max_capacity: usize,
    ) -> Result<Self> {
        let cap = capacity.max(4).next_multiple_of(4);
        Ok(Self {
            k: KvCache::zeros(ctx, KvFormat::Bf16, kv_heads, cap, head_dim)?,
            v: KvCache::zeros(ctx, KvFormat::Bf16, kv_heads, cap, head_dim)?,
            pending_h: Tensor::zeros(ctx, &[hidden], DType::F32)?,
            pos: 0,
            max_capacity: max_capacity.max(cap),
        })
    }

    pub(crate) fn capacity(&self) -> usize {
        self.k.values.shape()[1]
    }

    pub(crate) fn bytes(&self) -> usize {
        self.k.bytes() + self.v.bytes() + self.pending_h.byte_len()
    }

    pub(crate) fn reset(&mut self) {
        self.pos = 0;
        self.pending_h.zero_fill();
    }

    pub(crate) fn truncate(&mut self, pos: usize) {
        if pos < self.pos {
            self.pos = pos;
        }
    }

    pub(crate) fn ensure_capacity(
        &mut self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<()> {
        let cur = self.capacity();
        if capacity <= cur {
            return Ok(());
        }
        let next = capacity
            .max(cur.saturating_mul(2).min(self.max_capacity))
            .next_multiple_of(4);
        let s = self.k.values.shape();
        let (heads, hd) = (s[0], s[2]);
        let new_k = KvCache::zeros(ctx, KvFormat::Bf16, heads, next, hd)?;
        let new_v = KvCache::zeros(ctx, KvFormat::Bf16, heads, next, hd)?;
        let row_bytes = hd * DType::BF16.size();
        let copy_rows = cur.min(self.pos);
        if copy_rows > 0 {
            let src_k = self.k.values.contents();
            let src_v = self.v.values.contents();
            let row_elems = copy_rows * hd;
            let len = copy_rows * row_bytes;
            for h in 0..heads {
                let s_off = h * cur * row_bytes;
                let d_elem = h * next * hd;
                new_k
                    .values
                    .view(d_elem, &[row_elems])?
                    .write_bytes(&src_k[s_off..s_off + len])?;
                new_v
                    .values
                    .view(d_elem, &[row_elems])?
                    .write_bytes(&src_v[s_off..s_off + len])?;
            }
        }
        self.k = new_k;
        self.v = new_v;
        Ok(())
    }

    pub(crate) fn copy_prefix_from(
        &mut self,
        from: &GenericMtpState,
        len: usize,
    ) -> Result<()> {
        ensure!(
            len <= from.capacity() && len <= self.capacity(),
            "MTP prefix copy {len} exceeds capacities ({}, {})",
            from.capacity(),
            self.capacity()
        );
        let s = self.k.values.shape();
        let (heads, hd) = (s[0], s[2]);
        let src_cap = from.capacity();
        let dst_cap = self.capacity();
        let row_bytes = hd * DType::BF16.size();
        if len > 0 {
            let src_k = from.k.values.contents();
            let src_v = from.v.values.contents();
            let row_elems = len * hd;
            let bytes = len * row_bytes;
            for h in 0..heads {
                let s_off = h * src_cap * row_bytes;
                let d_elem = h * dst_cap * hd;
                self.k
                    .values
                    .view(d_elem, &[row_elems])?
                    .write_bytes(&src_k[s_off..s_off + bytes])?;
                self.v
                    .values
                    .view(d_elem, &[row_elems])?
                    .write_bytes(&src_v[s_off..s_off + bytes])?;
            }
        }
        self.pending_h.write_bytes(from.pending_h.contents())?;
        self.pos = from.pos.min(len);
        Ok(())
    }
}

/// Host snapshot of a session's [`GenericMtpState`] metadata, [`DraftVocab`],
/// and optional hybrid MTP validity bit. MTP KV rows are append-only and never
/// mutated at `< pos`, so the snapshot omits the KV prefix.
#[derive(Clone)]
pub(crate) struct GenericMtpSnapshot {
    pub(crate) pos: usize,
    pub(crate) pending_h: Vec<u8>,
    pub(crate) draft_vocab: crate::engine::draft_vocab::DraftVocab,
    pub(crate) mtp_valid: Option<bool>,
}

impl GenericMtpSnapshot {
    pub(crate) fn bytes(&self) -> usize {
        self.pending_h.len()
    }
}

/// Pending speculative verify state recorded between [`LoadedGraph::verify`]
/// and [`LoadedGraph::finish_speculation`].
pub(crate) struct VerifiedGraphRows {
    pub(crate) pos: usize,
    pub(crate) pending: u32,
    pub(crate) rows: usize,
    pub(crate) draws: Vec<u32>,
    pub(crate) folded: bool,
    pub(crate) next_drafts: usize,
    pub(crate) params: crate::kernels::sample::SamplingParams,
    pub(crate) step0: usize,
    pub(crate) had_gdn_snapshot: bool,
    pub(crate) verified_dflash2: bool,
}

/// Per-session speculative decoding state (DFlash2 KV rings, companion MTP
/// state, hybrid switcher, draft vocabulary history, and staged drafts).
pub(crate) struct GraphSpecState {
    dflash2: Option<crate::dflash2::DFlash2State>,
    mtp: Option<GenericMtpState>,
    hybrid: Option<crate::spec::control::HybridDrafter>,
    draft_vocab: crate::engine::draft_vocab::DraftVocab,
    last_draft_dflash2: bool,
    last_verified_dflash2: bool,
    last_drafts: Vec<u32>,
    pending: Option<VerifiedGraphRows>,
}

impl GraphSpecState {
    pub(crate) fn new_with_capacity(
        ctx: &MetalContext,
        graph: &LoadedGraph,
        capacity: usize,
        max_capacity: usize,
    ) -> Result<Self> {
        let dflash2 = graph
            .dflash2
            .as_ref()
            .map(|df| {
                let full_slots = if df.config.has_full_attention() {
                    crate::dflash2::full_ring_slots_for_tokens(
                        capacity.max(df.config.sliding_window),
                    )?
                } else {
                    df.config.ring_slots
                };
                crate::dflash2::DFlash2State::new_with_full_slots(
                    ctx, &df.config, full_slots,
                )
            })
            .transpose()?;
        let mtp = graph
            .mtp
            .as_ref()
            .map(|m| {
                GenericMtpState::new(
                    ctx,
                    m.kv_heads,
                    m.head_dim,
                    graph.spec.dims.hidden_size,
                    capacity,
                    max_capacity,
                )
            })
            .transpose()?;
        let hybrid = if graph.dflash2.is_some()
            && graph.mtp.is_some()
            && crate::spec::control::dflash2_hybrid_env()
            && graph.memory_limit.is_none()
        {
            graph.dflash2.as_ref().map(|df| {
                crate::spec::control::HybridDrafter::new(df.config.sliding_window)
            })
        } else {
            None
        };
        let has_df2 = dflash2.is_some();
        Ok(Self {
            dflash2,
            mtp,
            hybrid,
            draft_vocab: crate::engine::draft_vocab::DraftVocab::default(),
            last_draft_dflash2: has_df2,
            last_verified_dflash2: has_df2,
            last_drafts: Vec::new(),
            pending: None,
        })
    }

    pub(crate) fn dflash2_state(&self) -> Option<&crate::dflash2::DFlash2State> {
        self.dflash2.as_ref()
    }

    pub(crate) fn dflash2_state_mut(
        &mut self,
    ) -> Option<&mut crate::dflash2::DFlash2State> {
        self.dflash2.as_mut()
    }

    pub(crate) fn mtp_state(&self) -> Option<&GenericMtpState> {
        self.mtp.as_ref()
    }

    pub(crate) fn mtp_state_mut(&mut self) -> Option<&mut GenericMtpState> {
        self.mtp.as_mut()
    }

    pub(crate) fn hybrid_mut(
        &mut self,
    ) -> Option<&mut crate::spec::control::HybridDrafter> {
        self.hybrid.as_mut()
    }

    pub(crate) fn use_dflash2(&self) -> bool {
        if self.dflash2.is_none() {
            return false;
        }
        match &self.hybrid {
            Some(h) => {
                h.active() == crate::spec::control::DrafterKind::DFlash2
                    || !h.mtp_valid()
            }
            None => true,
        }
    }

    pub(crate) fn last_verified_dflash2(&self) -> bool {
        self.last_verified_dflash2
    }

    pub(crate) fn note_input(&mut self, pos: usize, tokens: &[u32]) {
        self.draft_vocab.note(pos, tokens);
        self.last_drafts.clear();
    }

    pub(crate) fn truncate(&mut self, pos: usize) {
        if let Some(m) = &mut self.mtp {
            m.truncate(pos);
        }
        if let Some(h) = &self.hybrid {
            h.invalidate_mtp();
        }
        self.draft_vocab = self.draft_vocab.at(pos);
        self.last_drafts.clear();
        self.pending = None;
    }

    pub(crate) fn reset(&mut self) {
        if let Some(d) = &self.dflash2 {
            d.reset();
        }
        if let Some(m) = &mut self.mtp {
            m.reset();
        }
        if let Some(h) = &mut self.hybrid {
            h.reset();
        }
        self.draft_vocab = crate::engine::draft_vocab::DraftVocab::default();
        self.last_draft_dflash2 = self.use_dflash2();
        self.last_verified_dflash2 = self.last_draft_dflash2;
        self.last_drafts.clear();
        self.pending = None;
    }

    pub(crate) fn reset_rng(&mut self) {
        if let Some(d) = &self.dflash2 {
            d.reset_rng();
        }
        if let Some(h) = &mut self.hybrid {
            h.reset_for_generation();
        }
    }

    pub(crate) fn bytes(&self) -> usize {
        self.dflash2.as_ref().map_or(0, |d| d.bytes())
            + self.mtp.as_ref().map_or(0, GenericMtpState::bytes)
    }

    pub(crate) fn ensure_capacity(
        &mut self,
        ctx: &MetalContext,
        graph: &LoadedGraph,
        tokens: usize,
        pos: usize,
    ) -> Result<()> {
        if let (Some(df), Some(dst)) = (&graph.dflash2, &mut self.dflash2) {
            dst.ensure_full_capacity(ctx, &df.config, tokens, pos)?;
        }
        if let Some(m) = &mut self.mtp {
            m.ensure_capacity(ctx, tokens)?;
        }
        Ok(())
    }

    pub(crate) fn snapshot(
        &self,
        ctx: &MetalContext,
    ) -> Result<Option<crate::dflash2::DFlash2Snapshot>> {
        self.dflash2.as_ref().map(|d| d.snapshot(ctx)).transpose()
    }

    pub(crate) fn restore(
        &mut self,
        ctx: &MetalContext,
        snap: Option<&crate::dflash2::DFlash2Snapshot>,
    ) -> Result<()> {
        ensure!(
            self.dflash2.is_some() == snap.is_some(),
            "GraphSpecState DFlash2 snapshot mismatch"
        );
        if let (Some(dst), Some(s)) = (&mut self.dflash2, snap) {
            dst.restore(ctx, s)?;
        }
        if let Some(h) = &mut self.hybrid {
            h.reset_for_generation();
        }
        self.last_draft_dflash2 = self.use_dflash2();
        self.last_verified_dflash2 = self.last_draft_dflash2;
        self.last_drafts.clear();
        self.pending = None;
        Ok(())
    }

    pub(crate) fn snapshot_mtp(&self, pos: usize) -> Option<GenericMtpSnapshot> {
        let m = self.mtp.as_ref()?;
        let mtp_pos = m.pos.min(pos);
        Some(GenericMtpSnapshot {
            pos: mtp_pos,
            pending_h: m.pending_h.contents().to_vec(),
            draft_vocab: self.draft_vocab.at(pos),
            mtp_valid: self.hybrid.as_ref().map(|h| h.mtp_valid()),
        })
    }

    pub(crate) fn restore_mtp(
        &mut self,
        snap: Option<&GenericMtpSnapshot>,
    ) -> Result<()> {
        ensure!(
            self.mtp.is_some() == snap.is_some(),
            "GraphSpecState MTP snapshot mismatch"
        );
        if let (Some(m), Some(s)) = (&mut self.mtp, snap) {
            m.pending_h.write_bytes(&s.pending_h)?;
            m.pos = s.pos;
            self.draft_vocab = s.draft_vocab;
            if let (Some(h), Some(valid)) = (&mut self.hybrid, s.mtp_valid) {
                h.set_mtp_valid(valid);
            }
        }
        self.last_draft_dflash2 = self.use_dflash2();
        self.last_verified_dflash2 = self.last_draft_dflash2;
        Ok(())
    }

    pub(crate) fn mtp_pending_snapshot(&self) -> Option<(usize, Vec<u8>)> {
        let m = self.mtp.as_ref()?;
        Some((m.pos, m.pending_h.contents().to_vec()))
    }

    pub(crate) fn restore_mtp_pending(
        &mut self,
        pos: usize,
        bytes: &[u8],
    ) -> Result<()> {
        let m = self.mtp.as_mut().context("missing MTP state")?;
        m.pending_h.write_bytes(bytes)?;
        m.pos = pos;
        self.draft_vocab =
            crate::engine::draft_vocab::DraftVocab::after_disk_restore(pos);
        Ok(())
    }

    pub(crate) fn copy_prefix_from(
        &mut self,
        from: &GraphSpecState,
        len: usize,
    ) -> Result<()> {
        ensure!(
            self.mtp.is_some() == from.mtp.is_some(),
            "GraphSpecState MTP prefix copy mismatch"
        );
        if let (Some(dst), Some(src)) = (&mut self.mtp, &from.mtp) {
            dst.copy_prefix_from(src, len)?;
        }
        if let Some(h) = &mut self.hybrid {
            h.reset_for_generation();
            if let Some(src_h) = &from.hybrid {
                h.set_mtp_valid(src_h.mtp_valid());
            } else {
                h.invalidate_mtp();
            }
        }
        self.draft_vocab = from.draft_vocab.at(len);
        self.last_drafts.clear();
        self.last_draft_dflash2 = self.use_dflash2();
        self.last_verified_dflash2 = self.last_draft_dflash2;
        self.pending = None;
        Ok(())
    }

    pub(crate) fn is_pending(&self) -> bool {
        self.pending.is_some()
    }

    pub(crate) fn clear_last_drafts(&mut self) {
        self.last_drafts.clear();
    }
}

/// Reusable speculative decoding scratch workspace (sized for `MAX_BATCH_ROWS`).
pub(crate) struct GraphSpecScratch {
    pub(crate) verify_rows: usize,
    pub(crate) tokens: Tensor,
    pub(crate) spec_tokens: Tensor,
    pub(crate) draws: Tensor,
    pub(crate) draft_tokens: Tensor,
    pub(crate) draft_probs: Tensor,
    pub(crate) draft_dists: crate::kernels::sample::DraftDists,
    pub(crate) copy_drafts: Vec<u32>,
    dflash2: Option<crate::dflash2::DFlash2Scratch>,
    dflash2_dequant: Tensor,
    gdn_replay: Option<GdnReplayScratch>,
    mtp_hn: Tensor,
    mtp_hn_bf16: Tensor,
    mtp_hn_step: Tensor,
    mtp_io: Tensor,
    mtp_prob: Tensor,
    mtp_hbuf: Tensor,
    mtp_hidden_norm_bf16: Tensor,
    mtp_e_f32: Tensor,
    mtp_e_bf16: Tensor,
    mtp_cat_f32: Tensor,
    mtp_cat_bf16: Tensor,
    mtp_logits: Tensor,
    mtp_narrow_logits: Tensor,
    mtp_draft_argmax_sums: Tensor,
    mtp_tokens_buf: Tensor,
}

impl GraphSpecScratch {
    pub(crate) fn new(ctx: &MetalContext, graph: &LoadedGraph) -> Result<Self> {
        let verify_rows = MAX_BATCH_ROWS;
        let prefill_cap = graph.prefill_chunk_rows();
        let h = graph.spec.dims.hidden_size;
        let vocab = graph.spec.dims.vocab_size;
        let dflash2 = graph
            .dflash2
            .as_ref()
            .map(|df| {
                crate::dflash2::DFlash2Scratch::new_with_prefill_cap(
                    ctx,
                    &df.config,
                    prefill_cap,
                    verify_rows,
                    None,
                )
            })
            .transpose()?;
        let dflash2_dequant = Tensor::zeros(
            ctx,
            &[graph
                .dflash2
                .as_ref()
                .map_or(2, |df| df.config.dequant_scratch_elems(prefill_cap))],
            DType::BF16,
        )?;
        let gdn_replay = if !graph.gdn_shapes.is_empty() {
            Some(GdnReplayScratch::new(ctx, graph)?)
        } else {
            None
        };
        let has_mtp = graph.mtp.is_some();
        let mtp_prefill_cap = if has_mtp { prefill_cap.max(verify_rows) } else { 0 };
        let mtp_hn =
            Tensor::zeros(ctx, &[if has_mtp { verify_rows * h } else { 1 }], DType::F32)?;
        let mtp_hn_bf16 = Tensor::zeros(
            ctx,
            &[if has_mtp { verify_rows * h } else { 2 }],
            DType::BF16,
        )?;
        let mtp_hn_step = Tensor::zeros(ctx, &[if has_mtp { h } else { 1 }], DType::F32)?;
        let mtp_io = Tensor::zeros(
            ctx,
            &[if has_mtp { 1 + verify_rows } else { 1 }],
            DType::U32,
        )?;
        let mtp_prob =
            Tensor::zeros(ctx, &[if has_mtp { verify_rows } else { 1 }], DType::F32)?;
        let mtp_hbuf = Tensor::zeros(
            ctx,
            &[if has_mtp { (mtp_prefill_cap + 1) * h } else { 1 }],
            DType::F32,
        )?;
        let mtp_hidden_norm_bf16 = Tensor::zeros(
            ctx,
            &[if has_mtp { mtp_prefill_cap * h } else { 2 }],
            DType::BF16,
        )?;
        let mtp_e_f32 = Tensor::zeros(
            ctx,
            &[if has_mtp { mtp_prefill_cap * h } else { 1 }],
            DType::F32,
        )?;
        let mtp_e_bf16 = Tensor::zeros(
            ctx,
            &[if has_mtp { mtp_prefill_cap * h } else { 2 }],
            DType::BF16,
        )?;
        let mtp_cat_f32 = Tensor::zeros(
            ctx,
            &[if has_mtp { mtp_prefill_cap * 2 * h } else { 1 }],
            DType::F32,
        )?;
        let mtp_cat_bf16 = Tensor::zeros(
            ctx,
            &[if has_mtp { mtp_prefill_cap * 2 * h } else { 2 }],
            DType::BF16,
        )?;
        let mtp_logits =
            Tensor::zeros(ctx, &[if has_mtp { vocab } else { 1 }], DType::F32)?;
        let mtp_narrow_logits = Tensor::zeros(
            ctx,
            &[if has_mtp && graph.draft_narrow { vocab } else { 1 }],
            DType::F32,
        )?;
        if has_mtp && graph.draft_narrow {
            let neg_inf = vec![f32::NEG_INFINITY; vocab];
            mtp_narrow_logits.write_bytes(bytemuck::cast_slice(&neg_inf))?;
        }
        let mtp_draft_argmax_sums = Tensor::zeros(
            ctx,
            &[if has_mtp { elementwise::ARGMAX_GROUPS } else { 1 }],
            DType::F32,
        )?;
        let mtp_tokens_buf = Tensor::zeros(
            ctx,
            &[if has_mtp { mtp_prefill_cap } else { 1 }],
            DType::U32,
        )?;
        Ok(Self {
            verify_rows,
            tokens: Tensor::zeros(ctx, &[verify_rows], DType::U32)?,
            spec_tokens: Tensor::zeros(ctx, &[verify_rows], DType::U32)?,
            draws: Tensor::zeros(ctx, &[verify_rows], DType::U32)?,
            draft_tokens: Tensor::zeros(ctx, &[verify_rows], DType::U32)?,
            draft_probs: Tensor::zeros(ctx, &[verify_rows], DType::F32)?,
            draft_dists: crate::kernels::sample::DraftDists::new(ctx, verify_rows)?,
            copy_drafts: Vec::new(),
            dflash2,
            dflash2_dequant,
            gdn_replay,
            mtp_hn,
            mtp_hn_bf16,
            mtp_hn_step,
            mtp_io,
            mtp_prob,
            mtp_hbuf,
            mtp_hidden_norm_bf16,
            mtp_e_f32,
            mtp_e_bf16,
            mtp_cat_f32,
            mtp_cat_bf16,
            mtp_logits,
            mtp_narrow_logits,
            mtp_draft_argmax_sums,
            mtp_tokens_buf,
        })
    }

    pub(crate) fn clear_copy_drafts(&mut self) {
        self.copy_drafts.clear();
    }

    pub(crate) fn dflash2_aux_prefill(&self) -> Option<&Tensor> {
        self.dflash2.as_ref().map(|d| &d.aux_prefill)
    }

    pub(crate) fn dflash2_aux_verify(&self) -> Option<&Tensor> {
        self.dflash2.as_ref().map(|d| &d.aux_verify)
    }

    pub(crate) fn mtp_hidden_norm(&self) -> &Tensor {
        &self.mtp_hidden_norm_bf16
    }

    pub(crate) fn mtp_hbuf(&self) -> &Tensor {
        &self.mtp_hbuf
    }

    pub(crate) fn mtp_tokens_buf(&self) -> &Tensor {
        &self.mtp_tokens_buf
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
    pub(crate) max_decode_splits: usize,
    pub(crate) max_dequant_elems: usize,
    pub(crate) max_linear_k: usize,
    pub(crate) max_fused_out: usize,
    /// Maximum projection output width across layer ops (excluding `vocab_size`),
    /// sizing [`ExecScratch::f32_gemm_scratch`] for `GgufRoute::Glm53BxToBf16`.
    pub(crate) max_out_features: usize,
    /// Per-graph prompt prefill chunk cap chosen at load time.
    prefill_chunk: usize,
    /// Precomputed `(slot_name, width)` activation slots allocated once in
    /// [`ExecScratch::new`].
    act_slots: Vec<(String, usize)>,
    gdn_scratch_cfg: Option<GdnScratchCfg>,
    moe_scratch_cfg: Option<MoeScratchCfg>,
    dflash2: Option<Box<crate::dflash2::DFlash2Weights>>,
    mtp: Option<Box<MtpW>>,
    draft_head: Option<QWeight>,
    draft_narrow: bool,
    draft_min_prob: f32,
    draft_depth: usize,
    verify_max_drafts: usize,
    memory_limit: Option<u64>,
    acquire_reserve: Option<u64>,
    context_cap: usize,
    cached_states: crate::kernels::state_codec::CachedStates,
    #[cfg(target_os = "linux")]
    ane_ffn: Option<crate::ane_ffn::AneDenseFfn>,
    #[cfg(target_os = "linux")]
    ane_gpu_ffn: Vec<Option<AneGpuFfnSlice>>,
    /// F32 `(q_norm, k_norm)` weights for full-attention layers offloaded to
    /// ANE `run_mixer_in`, matching `qwen36::attn_prep`'s F32 norm inputs.
    #[cfg(target_os = "linux")]
    ane_attn_norms: Vec<Option<(Tensor, Tensor)>>,
}

/// Reusable per-engine execution workspace (borrowable immutably during
/// [`LoadedGraph::forward_layout_pass`]).
pub(crate) struct ExecScratch {
    max_m: usize,
    splits: usize,
    split_partials_per_slot: usize,
    split_stats_per_slot: usize,
    split_partials: Tensor,
    split_stats: Tensor,
    attn_gated_scratch_per_slot: usize,
    attn_gated_scratch: Tensor,
    dequant_scratch: Tensor,
    f32_gemm_scratch: Tensor,
    fused_scratch: Tensor,
    ids_buf: Tensor,
    final_norm_out: Tensor,
    final_norm_out_batch: Tensor,
    gdn: Option<GdnScratch>,
    moe: Option<MoeScratch>,
    #[cfg(target_os = "linux")]
    ane: Option<AneExecScratch>,
    acts: ActPool,
}

impl ExecScratch {
    pub(crate) fn new(
        ctx: &MetalContext,
        graph: &LoadedGraph,
        max_seq: usize,
    ) -> Result<Self> {
        let max_seq = max_seq.max(1);
        let max_m = max_seq.clamp(1, graph.prefill_chunk_rows());
        let splits = graph
            .max_decode_splits
            .min(max_seq.div_ceil(attention::SDPA_SPLIT64))
            .max(attention::sdpa_split_scratch_splits(max_seq))
            .max(1);
        let split_partials_per_slot = graph.max_nq * splits * graph.max_hd;
        let split_stats_per_slot = graph.max_nq * splits * 2;
        let attn_gated_scratch_per_slot =
            (graph.max_nq * graph.max_hd).max(2).next_multiple_of(2);
        let h = graph.spec.dims.hidden_size;
        let gdn = match &graph.gdn_scratch_cfg {
            Some(cfg) => Some(GdnScratch::new(ctx, cfg, max_m)?),
            None => None,
        };
        let moe = match &graph.moe_scratch_cfg {
            Some(cfg) => Some(MoeScratch::new(ctx, cfg, h, max_m)?),
            None => None,
        };
        #[cfg(target_os = "linux")]
        let ane = match &graph.ane_ffn {
            Some(a) => {
                let cm = a.chunk_m;
                let mut max_gdn_v_dim = 0usize;
                let mut max_attn_qg_w = 0usize;
                let mut max_attn_kv_w = 0usize;
                let mut max_attn_y_w = 0usize;
                for (il, layer) in graph.layers.iter().enumerate() {
                    if !a.has_mixer_layer(il) {
                        continue;
                    }
                    for op_idx in 0..layer.ops.len() {
                        if let LoadedOp::GdnBlock { gdn, .. } = &layer.ops[op_idx] {
                            if a.has_mixer_out(il)
                                && gdn.tiled_key_heads
                                && gdn.head_dim == qwen36::GDN_DIM
                                && gdn.conv_kernel == 4
                            {
                                max_gdn_v_dim =
                                    max_gdn_v_dim.max(gdn.v_heads * gdn.head_dim);
                            }
                        } else if let Some(m_attn) =
                            match_dense_attn_at(&layer.ops, op_idx, h)
                        {
                            let q_w = m_attn.num_q_heads * m_attn.head_dim;
                            let kv_w = m_attn.num_kv_heads * m_attn.head_dim;
                            max_attn_y_w = max_attn_y_w.max(q_w);
                            if a.has_mixer_in(il)
                                && graph
                                    .ane_attn_norms
                                    .get(il)
                                    .and_then(|o| o.as_ref())
                                    .is_some()
                            {
                                max_attn_qg_w = max_attn_qg_w.max(2 * q_w);
                                max_attn_kv_w = max_attn_kv_w.max(kv_w);
                            }
                        }
                    }
                }
                let gdn_y_f32 = (max_gdn_v_dim > 0)
                    .then(|| Tensor::zeros(ctx, &[cm, max_gdn_v_dim], DType::F32))
                    .transpose()?;
                let (attn_qg_f32, attn_k_f32, attn_v_f32) =
                    if max_attn_qg_w > 0 && max_attn_kv_w > 0 {
                        (
                            Some(Tensor::zeros(ctx, &[cm, max_attn_qg_w], DType::F32)?),
                            Some(Tensor::zeros(ctx, &[cm, max_attn_kv_w], DType::F32)?),
                            Some(Tensor::zeros(ctx, &[cm, max_attn_kv_w], DType::F32)?),
                        )
                    } else {
                        (None, None, None)
                    };
                let attn_y_f32 = (max_attn_y_w > 0)
                    .then(|| Tensor::zeros(ctx, &[cm, max_attn_y_w], DType::F32))
                    .transpose()?;
                let (split_g, split_u, split_act, split_out_bf16) = if a.i_gpu > 0 {
                    (
                        Some(Tensor::zeros(ctx, &[cm, a.i_gpu], DType::BF16)?),
                        Some(Tensor::zeros(ctx, &[cm, a.i_gpu], DType::BF16)?),
                        Some(Tensor::zeros(ctx, &[cm, a.i_gpu], DType::BF16)?),
                        Some(Tensor::zeros(ctx, &[cm, h], DType::BF16)?),
                    )
                } else {
                    (None, None, None, None)
                };
                Some(AneExecScratch {
                    xn_f32: Tensor::zeros(ctx, &[cm, h], DType::F32)?,
                    sout_f32: Tensor::zeros(ctx, &[cm, h], DType::F32)?,
                    gdn_y_f32,
                    attn_qg_f32,
                    attn_k_f32,
                    attn_v_f32,
                    attn_y_f32,
                    split_g,
                    split_u,
                    split_act,
                    split_out_bf16,
                })
            }
            None => None,
        };
        let (dequant_bytes, f32_gemm_elems) = exec_scratch_caps(ctx, graph, max_m);
        let dequant_elems = dequant_bytes.div_ceil(2);
        let final_norm_out_batch =
            Tensor::zeros(ctx, &[MAX_BATCH_ROWS, h], DType::BF16)?;
        let final_norm_out = final_norm_out_batch.view(0, &[1, h])?;
        Ok(Self {
            max_m,
            splits,
            split_partials_per_slot,
            split_stats_per_slot,
            split_partials: Tensor::zeros(
                ctx,
                &[MAX_BATCH_ROWS * split_partials_per_slot],
                DType::F32,
            )?,
            split_stats: Tensor::zeros(
                ctx,
                &[MAX_BATCH_ROWS * split_stats_per_slot],
                DType::F32,
            )?,
            attn_gated_scratch_per_slot,
            attn_gated_scratch: Tensor::zeros(
                ctx,
                &[MAX_BATCH_ROWS * attn_gated_scratch_per_slot],
                DType::BF16,
            )?,
            dequant_scratch: Tensor::zeros(ctx, &[dequant_elems], DType::BF16)?,
            f32_gemm_scratch: Tensor::zeros(ctx, &[f32_gemm_elems], DType::F32)?,
            fused_scratch: Tensor::zeros(
                ctx,
                &[max_m, graph.max_fused_out.max(1)],
                DType::BF16,
            )?,
            ids_buf: Tensor::zeros(ctx, &[max_m], DType::U32)?,
            final_norm_out,
            final_norm_out_batch,
            gdn,
            moe,
            #[cfg(target_os = "linux")]
            ane,
            acts: ActPool::new(ctx, max_m, &graph.act_slots)?,
        })
    }

    pub(crate) fn max_m(&self) -> usize {
        self.max_m
    }

    pub(crate) fn ensure_splits(
        &mut self,
        ctx: &MetalContext,
        graph: &LoadedGraph,
        max_seq: usize,
    ) -> Result<()> {
        let max_seq = max_seq.max(1);
        let needed = graph
            .max_decode_splits
            .min(max_seq.div_ceil(attention::SDPA_SPLIT64))
            .max(attention::sdpa_split_scratch_splits(max_seq))
            .max(1);
        if needed <= self.splits {
            return Ok(());
        }
        let split_partials_per_slot = graph.max_nq * needed * graph.max_hd;
        let split_stats_per_slot = graph.max_nq * needed * 2;
        self.split_partials = Tensor::zeros(
            ctx,
            &[MAX_BATCH_ROWS * split_partials_per_slot],
            DType::F32,
        )?;
        self.split_stats =
            Tensor::zeros(ctx, &[MAX_BATCH_ROWS * split_stats_per_slot], DType::F32)?;
        self.split_partials_per_slot = split_partials_per_slot;
        self.split_stats_per_slot = split_stats_per_slot;
        self.splits = needed;
        Ok(())
    }
}

/// GPU executor for any validated [`ModelGraphSpec`].
pub struct GraphRunner {
    ctx: Arc<MetalContext>,
    graph: LoadedGraph,
    max_seq: usize,
    state: UnifiedState,
    exec: ExecScratch,
    logits_buf: Tensor,
}

impl LoadedGraph {
    /// Rejects schema fields that require a specialized GraphIR executor and
    /// are not implemented by the generic runner.
    fn ensure_generic_runner_supported(spec: &ModelGraphSpec) -> Result<()> {
        if spec.embeddings.embed_norm_eps.is_some() {
            bail!(
                "embeddings.embed_norm_eps requires a specialized GraphIR executor \
                 and is not supported by the generic runner"
            );
        }
        for (tpl_name, ops) in &spec.layer_templates {
            for op in ops {
                match op {
                    GraphOp::Rope { theta: Some(_), .. } => bail!(
                        "template {tpl_name:?}: rope.theta requires a specialized \
                         GraphIR executor and is not supported by the generic runner"
                    ),
                    GraphOp::Rope { freqs_weight: Some(_), .. } => bail!(
                        "template {tpl_name:?}: rope.freqs_weight requires a specialized \
                         GraphIR executor and is not supported by the generic runner"
                    ),
                    GraphOp::QkNorm { v: Some(_), .. } => bail!(
                        "template {tpl_name:?}: qk_norm.v requires a specialized \
                         GraphIR executor and is not supported by the generic runner"
                    ),
                    GraphOp::Scale { weight: Some(_), .. } => bail!(
                        "template {tpl_name:?}: scale.weight requires a specialized \
                         GraphIR executor and is not supported by the generic runner"
                    ),
                    GraphOp::MoeBlock { gate_up_weight: Some(_), .. } => bail!(
                        "template {tpl_name:?}: moe_block.gate_up_weight requires a \
                         specialized GraphIR executor and is not supported by the \
                         generic runner"
                    ),
                    GraphOp::MoeBlock { gelu: true, .. } => bail!(
                        "template {tpl_name:?}: moe_block.gelu requires a specialized \
                         GraphIR executor and is not supported by the generic runner"
                    ),
                    GraphOp::MoeBlock { router_scale_weight: Some(_), .. } => bail!(
                        "template {tpl_name:?}: moe_block.router_scale_weight requires a \
                         specialized GraphIR executor and is not supported by the \
                         generic runner"
                    ),
                    GraphOp::MoeBlock { expert_scale_weight: Some(_), .. } => bail!(
                        "template {tpl_name:?}: moe_block.expert_scale_weight requires a \
                         specialized GraphIR executor and is not supported by the \
                         generic runner"
                    ),
                    GraphOp::HyperConnect { .. }
                    | GraphOp::MlaAttention { .. }
                    | GraphOp::KdaBlock { .. }
                    | GraphOp::QsaAttention { .. }
                    | GraphOp::GdpBlock { .. }
                    | GraphOp::DsaAttention { .. }
                    | GraphOp::ShortConv { .. }
                    | GraphOp::AttnResMix { .. }
                    | GraphOp::PerLayerEmbedding { .. } => bail!(
                        "template {tpl_name:?}: op requires a specialized GraphIR \
                         executor and is not yet supported by the generic runner"
                    ),
                    GraphOp::GdnBlock { gate_sigmoid: true, .. }
                    | GraphOp::GqaAttention { rel_pos: true, .. }
                    | GraphOp::GqaAttention { zero_sink: true, .. }
                    | GraphOp::GqaAttention { l2_clip: Some(_), .. }
                    | GraphOp::GqaAttention { log_tau: true, .. }
                    | GraphOp::MoeBlock { situ: true, .. }
                    | GraphOp::MoeBlock { concurrent_shortcut: true, .. }
                    | GraphOp::MoeBlock { routed_scaling_factor: Some(_), .. } => bail!(
                        "template {tpl_name:?}: specialized op flag requires a \
                         specialized GraphIR executor and is not yet supported by the \
                         generic runner"
                    ),
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// Loads all weights described by `spec` from `ckpt` onto `ctx`.
    pub(crate) fn load(
        ctx: &MetalContext,
        ckpt: Checkpoint,
        spec: &ModelGraphSpec,
    ) -> Result<Self> {
        Self::load_inner(ctx, ckpt, spec, &GraphLoadOptions::default(), false)
    }

    /// Optimizes and loads a Qwen3.5/3.6 (or general safetensors/MLX)
    /// checkpoint directory described by `spec` with strict tensor coverage
    /// and optional DFlash2 speculative drafter configuration.
    ///
    /// Note: `AneDenseFfn::maybe_load` currently accepts GGUF checkpoints only,
    /// so `options.enable_ane` is a no-op for safetensors/MLX directories.
    pub(crate) fn load_mlx_with_options(
        ctx: &MetalContext,
        dir: &Path,
        spec: ModelGraphSpec,
        options: &GraphLoadOptions,
    ) -> Result<Self> {
        let ckpt = Checkpoint::open(dir)?;
        let opt = crate::graph_ir::optimize::optimize_spec(&spec, &ckpt);
        Self::load_inner(ctx, ckpt, &opt, options, true)
    }

    fn load_inner(
        ctx: &MetalContext,
        ckpt: Checkpoint,
        spec: &ModelGraphSpec,
        options: &GraphLoadOptions,
        strict_coverage: bool,
    ) -> Result<Self> {
        Self::ensure_generic_runner_supported(spec)?;
        let skip_refs: Vec<&str> = if strict_coverage {
            spec.skip_prefixes.iter().map(String::as_str).collect()
        } else {
            Vec::new()
        };
        let loader = Loader::new(
            ctx,
            ckpt,
            crate::config::QuantizationConfig { group_size: 64, bits: 4 },
            &skip_refs,
            Box::new(|_| 4),
        )
        .with_inferred_bits();
        #[cfg(target_os = "linux")]
        let loader = loader.with_native_ext_bits();

        let h = spec.dims.hidden_size;
        let vocab = spec.dims.vocab_size;
        let mut max_dequant_elems = h * h;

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
            let w = load_linear_any(ctx, &loader, &[base], vocab, h)?;
            if !is_plain_bf16_linear(&w) {
                max_dequant_elems = max_dequant_elems.max(vocab.saturating_mul(h));
            }
            Some(w)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(spec.dims.num_layers);
        let mut kv_shapes = Vec::new();
        let mut layer_to_kv: HashMap<usize, usize> = HashMap::new();
        let mut gdn_shapes = Vec::new();
        let mut max_linear_k = h;
        let mut max_fused_out = 1usize;
        let mut max_out_features = 0usize;
        let mut max_nq = spec.dims.num_attention_heads;
        let mut max_hd = spec.dims.head_dim;
        let mut max_decode_splits = attention::sdpa_decode_scratch_splits(
            ctx,
            max_nq.max(1),
            spec.dims.num_key_value_heads.max(1),
            max_hd.max(1),
        );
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
                        max_out_features = max_out_features.max(*out_features);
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
                        max_out_features = max_out_features.max(total_out);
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
                        ..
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
                        ..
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
                        ..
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
                        max_decode_splits = max_decode_splits.max(
                            attention::sdpa_decode_scratch_splits(
                                ctx,
                                *num_q_heads,
                                *num_kv_heads,
                                *head_dim,
                            ),
                        );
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
                        ..
                    } => {
                        let qkv_dim = (2 * k_heads + v_heads) * head_dim;
                        let v_dim = v_heads * head_dim;
                        let gdn_index = gdn_shapes.len();
                        gdn_shapes.push((qkv_dim, *conv_kernel, *v_heads, *head_dim));
                        has_gdn = true;
                        let qkv_f = expand_layer_template(qkv_weight, layer_idx);
                        let gate_f = expand_layer_template(gate_weight, layer_idx);
                        let alpha_f = expand_layer_template(alpha_weight, layer_idx);
                        let beta_f = expand_layer_template(beta_weight, layer_idx);
                        let out_f = expand_layer_template(out_weight, layer_idx);
                        let mut qkv = load_linear_any(
                            ctx,
                            &loader,
                            &[strip_weight_suffix(&qkv_f)],
                            qkv_dim,
                            h,
                        )?;
                        let mut gate = load_linear_any(
                            ctx,
                            &loader,
                            &[strip_weight_suffix(&gate_f)],
                            v_dim,
                            h,
                        )?;
                        let mut alpha = load_linear_any(
                            ctx,
                            &loader,
                            &[strip_weight_suffix(&alpha_f)],
                            *v_heads,
                            h,
                        )?;
                        let mut beta = load_linear_any(
                            ctx,
                            &loader,
                            &[strip_weight_suffix(&beta_f)],
                            *v_heads,
                            h,
                        )?;
                        let mut out = load_linear_any(
                            ctx,
                            &loader,
                            &[strip_weight_suffix(&out_f)],
                            h,
                            v_dim,
                        )?;
                        for (lw, rows, cols) in [
                            (&qkv, qkv_dim, h),
                            (&gate, v_dim, h),
                            (&alpha, *v_heads, h),
                            (&beta, *v_heads, h),
                            (&out, h, v_dim),
                        ] {
                            if !is_plain_bf16_linear(lw) {
                                max_dequant_elems =
                                    max_dequant_elems.max(rows.saturating_mul(cols));
                            }
                        }
                        max_linear_k = max_linear_k.max(v_dim);
                        max_out_features = max_out_features
                            .max(qkv_dim)
                            .max(v_dim)
                            .max(*v_heads)
                            .max(h);
                        let conv_name = expand_layer_template(conv_weight, layer_idx);
                        let conv_meta =
                            loader.checkpoint().meta(&conv_name).or_else(|| {
                                loader.checkpoint().meta(&format!("{conv_name}.weight"))
                            });
                        let mut conv_is_channel_major = conv_meta.is_some_and(|meta| {
                            let non_one: Vec<usize> = meta
                                .shape
                                .iter()
                                .copied()
                                .filter(|&d| d != 1)
                                .collect();
                            non_one == [qkv_dim, *conv_kernel]
                        });
                        let mut conv_w = load_f32_vec(&loader, &conv_name)?;
                        let mut ssm_a = load_f32_vec(
                            &loader,
                            &expand_layer_template(ssm_a, layer_idx),
                        )?;
                        let mut dt_bias = load_f32_vec(
                            &loader,
                            &expand_layer_template(dt_bias, layer_idx),
                        )?;
                        let norm_w = load_f32_vec(
                            &loader,
                            &expand_layer_template(norm_weight, layer_idx),
                        )?;
                        // Losslessly reorder HF/MLX grouped value heads into
                        // tiled order on load so `qwen36::gdn` handles decode,
                        // WY chunked prefill, odd `v_heads` batching, and
                        // DFlash2 rollback snapshots natively.
                        let mut loaded_tiled_key_heads = *tiled_key_heads;
                        if !loaded_tiled_key_heads
                            && can_permute_gdn_to_tiled(
                                &qkv,
                                &gate,
                                &alpha,
                                &beta,
                                &out,
                                *k_heads,
                                *v_heads,
                                *head_dim,
                                *conv_kernel,
                            )
                        {
                            let kd = k_heads * head_dim;
                            qkv = permute_linear_rows(
                                ctx,
                                qkv,
                                2 * kd,
                                *k_heads,
                                *v_heads,
                                *head_dim,
                            )?;
                            gate = permute_linear_rows(
                                ctx, gate, 0, *k_heads, *v_heads, *head_dim,
                            )?;
                            alpha = permute_linear_rows(
                                ctx, alpha, 0, *k_heads, *v_heads, 1,
                            )?;
                            beta = permute_linear_rows(
                                ctx, beta, 0, *k_heads, *v_heads, 1,
                            )?;
                            out = permute_linear_cols(
                                ctx, out, *k_heads, *v_heads, *head_dim,
                            )?;
                            conv_w = permute_conv_to_tiled(
                                conv_w,
                                &mut conv_is_channel_major,
                                *k_heads,
                                *v_heads,
                                *head_dim,
                                *conv_kernel,
                            )?;
                            if *v_heads != *k_heads {
                                ssm_a = (0..*v_heads)
                                    .map(|t| {
                                        ssm_a[crate::qwen36::mlx::v_head_src(
                                            t, *k_heads, *v_heads,
                                        )]
                                    })
                                    .collect();
                                dt_bias = (0..*v_heads)
                                    .map(|t| {
                                        dt_bias[crate::qwen36::mlx::v_head_src(
                                            t, *k_heads, *v_heads,
                                        )]
                                    })
                                    .collect();
                            }
                            loaded_tiled_key_heads = true;
                        }
                        gdn_scratch_cfg.record(
                            qkv_dim,
                            v_dim,
                            *k_heads,
                            *v_heads,
                            *head_dim,
                            *conv_kernel,
                            loaded_tiled_key_heads,
                        );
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
                            loaded_tiled_key_heads,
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
                    GraphOp::Scale { input, output, factor, .. } => LoadedOp::Scale {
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
                        ..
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
                        let router = if strict_coverage {
                            load_linear_f32_or_affine(
                                ctx,
                                &loader,
                                &r_base,
                                *num_experts,
                                h,
                            )?
                        } else {
                            load_linear_any(ctx, &loader, &[&r_base], *num_experts, h)?
                        };
                        if !is_plain_bf16_linear(&router) {
                            max_dequant_elems =
                                max_dequant_elems.max(num_experts.saturating_mul(h));
                        }
                        max_out_features = max_out_features.max(*num_experts);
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
                                let sg_w =
                                    load_linear_any(ctx, &loader, &[sg_b], s_inter, h)?;
                                let su_w =
                                    load_linear_any(ctx, &loader, &[su_b], s_inter, h)?;
                                let sd_w =
                                    load_linear_any(ctx, &loader, &[sd_b], h, s_inter)?;
                                for (lw, rows, cols) in [
                                    (&sg_w, s_inter, h),
                                    (&su_w, s_inter, h),
                                    (&sd_w, h, s_inter),
                                ] {
                                    if !is_plain_bf16_linear(lw) {
                                        max_dequant_elems = max_dequant_elems
                                            .max(rows.saturating_mul(cols));
                                    }
                                }
                                max_linear_k = max_linear_k.max(s_inter);
                                max_out_features = max_out_features.max(s_inter).max(h);
                                (Some(sg_w), Some(su_w), Some(sd_w))
                            }
                            _ => (None, None, None),
                        };
                        let shared_expert_gate = match shared_expert_gate {
                            Some(seg) => {
                                let seg_f = expand_layer_template(seg, layer_idx);
                                let seg_b = strip_weight_suffix(&seg_f);
                                max_out_features = max_out_features.max(1);
                                let w = if strict_coverage {
                                    load_linear_f32_or_affine(
                                        ctx, &loader, seg_b, 1, h,
                                    )?
                                } else {
                                    load_linear_any(ctx, &loader, &[seg_b], 1, h)?
                                };
                                if !is_plain_bf16_linear(&w) {
                                    max_dequant_elems = max_dequant_elems.max(h);
                                }
                                Some(w)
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
                    GraphOp::HyperConnect { .. }
                    | GraphOp::MlaAttention { .. }
                    | GraphOp::KdaBlock { .. }
                    | GraphOp::QsaAttention { .. }
                    | GraphOp::GdpBlock { .. }
                    | GraphOp::DsaAttention { .. }
                    | GraphOp::ShortConv { .. }
                    | GraphOp::AttnResMix { .. }
                    | GraphOp::PerLayerEmbedding { .. } => {
                        bail!(
                            "layer {layer_idx} ({tpl_name}): op requires a specialized \
                             GraphIR executor and is not supported by the generic \
                             safetensors loader"
                        );
                    }
                };
                ops.push(loaded);
            }
            layers.push(LoadedLayer { ops });
        }

        if strict_coverage {
            loader.finish()?;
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
        let act_slots = collect_act_slots(spec, &layers);
        drop(loader);
        let cached_states = crate::kernels::state_codec::CachedStates::from_env()?
            .unwrap_or(options.cached_states);
        let constrained_memory = options.memory_limit.is_some();
        let prefill_chunk = choose_prefill_chunk(
            ctx,
            spec.dims.max_position_embeddings,
            constrained_memory,
            None,
        );
        let context_cap = spec.dims.max_position_embeddings.min(attention::MAX_SEQ);
        let mut graph = Self {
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
            max_decode_splits,
            max_dequant_elems,
            max_linear_k,
            max_fused_out,
            max_out_features,
            prefill_chunk,
            act_slots,
            gdn_scratch_cfg: has_gdn.then_some(gdn_scratch_cfg),
            moe_scratch_cfg: has_moe.then_some(moe_scratch_cfg),
            dflash2: None,
            mtp: None,
            draft_head: None,
            draft_narrow: false,
            draft_min_prob: DRAFT_MIN_PROB,
            draft_depth: 0,
            verify_max_drafts: 0,
            memory_limit: options.memory_limit,
            acquire_reserve: None,
            context_cap,
            cached_states,
            #[cfg(target_os = "linux")]
            ane_ffn: None,
            #[cfg(target_os = "linux")]
            ane_gpu_ffn: Vec::new(),
            #[cfg(target_os = "linux")]
            ane_attn_norms: Vec::new(),
        };
        graph.attach_dflash2(ctx, h, vocab, options)?;
        graph.plan_and_fit(ctx, &spec.arch_family, options)?;
        Ok(graph)
    }

    fn attach_dflash2(
        &mut self,
        ctx: &MetalContext,
        h: usize,
        vocab: usize,
        options: &GraphLoadOptions,
    ) -> Result<()> {
        let requested_drafts = if options.mtp_drafts > 0 {
            options.mtp_drafts
        } else {
            options.draft_depth
        };
        let max_spec_rows = self.max_spec_verify_rows(ctx);
        let max_spec_drafts = max_spec_rows.saturating_sub(1);
        let dflash2_dir = if requested_drafts > 0 && max_spec_drafts > 0 {
            options.dflash2.clone().or_else(crate::dflash2::dflash2_dir_from_env)
        } else {
            if requested_drafts > 0
                && (options.dflash2.is_some()
                    || crate::dflash2::dflash2_dir_from_env().is_some())
            {
                eprintln!(
                    "graph_ir: disabling DFlash2 (GDN rollback requires tiled GPU GDN layers)"
                );
            }
            None
        };
        #[cfg(not(target_os = "linux"))]
        if dflash2_dir.is_some() {
            bail!(
                "--dflash2 / LILY_DFLASH2 is currently supported on Linux Vulkan only"
            );
        }
        let dflash2 = if let Some(df_dir) = &dflash2_dir {
            let target_info = crate::dflash2::DFlash2TargetInfo {
                hidden_size: h,
                vocab_size: vocab,
                valid_vocab_size: vocab,
                num_hidden_layers: self.spec.dims.num_layers,
                allow_final_norm_tap: false,
            };
            let pack = crate::dflash2::resolve_dflash2_pack(
                options.memory_limit.is_some() && !ctx.matrix_units(),
            );
            let df = crate::dflash2::DFlash2Weights::load_with_pack(
                ctx,
                df_dir,
                target_info,
                pack,
            )?;
            let kind = if df.config.is_v2 { "dflash2" } else { "dflash" };
            eprintln!(
                "graph_ir {kind}: loaded {} layers (block_size={}, window={}, {}, {:.1} MiB) from {}",
                df.config.num_hidden_layers,
                df.config.block_size,
                df.config.sliding_window,
                pack.label(),
                df.bytes as f64 / (1024.0 * 1024.0),
                df_dir.display(),
            );
            Some(Box::new(df))
        } else {
            None
        };
        self.dflash2 = dflash2;
        Ok(())
    }

    fn plan_and_fit(
        &mut self,
        ctx: &MetalContext,
        arch: &str,
        options: &GraphLoadOptions,
    ) -> Result<()> {
        let requested_drafts = if options.mtp_drafts > 0 {
            options.mtp_drafts
        } else {
            options.draft_depth
        };
        let max_spec_rows = self.max_spec_verify_rows(ctx);
        let max_spec_drafts = max_spec_rows.saturating_sub(1);
        let wide_ok = crate::engine::calibration::wide_verify_ok(
            self.memory_limit,
            ctx.recommended_working_set() as u64,
        );
        let (draft_depth, verify_max_drafts) = if let Some(df) = &self.dflash2 {
            let depth = if max_spec_drafts == 0 {
                0
            } else {
                requested_drafts.clamp(
                    1,
                    df.config.max_drafts().min(WIDE_MAX_DRAFTS).min(max_spec_drafts),
                )
            };
            let vmax = max_spec_drafts
                .min(if wide_ok { WIDE_MAX_DRAFTS.max(depth) } else { depth });
            (depth, vmax)
        } else if self.mtp.is_some() {
            let (depth, vmax) = plan_draft_limits(
                true,
                requested_drafts,
                self.memory_limit,
                ctx.recommended_working_set() as u64,
            );
            (depth.min(max_spec_drafts), vmax.min(max_spec_drafts))
        } else {
            (0, max_spec_drafts.min(if wide_ok { WIDE_MAX_DRAFTS } else { MTP_MAX_DRAFTS }))
        };
        self.draft_depth = draft_depth;
        self.verify_max_drafts = verify_max_drafts;
        if let Some(limit) = self.memory_limit {
            let before = ctx.current_allocated();
            let probe_exec = ExecScratch::new(ctx, self, self.context_cap)?;
            let probe_spec = GraphSpecScratch::new(ctx, self)?;
            let scratch = ctx.current_allocated().saturating_sub(before);
            drop(probe_spec);
            drop(probe_exec);
            let ane = self.ane_non_vulkan_bytes();
            let allocated = before + scratch + ane;
            let checkpoints = options.session_checkpoints.unwrap_or(
                crate::serve::CHECKPOINTS_PER_SESSION
                    + crate::serve::DECODE_CHECKPOINTS_PER_SESSION,
            );
            let context = self.fit_context(limit, allocated as u64, checkpoints)?;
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
                self.session_bytes_for(capacity_cap(context), checkpoints) as f64 / 1e9,
            );
        }
        Ok(())
    }

    /// Discovers the companion `mtp-*.gguf` file for a `qwen35`/`qwen35moe`
    /// model at `path`: honors `LILY_QWEN36_MTP`, inline `blk.<n_layer>.nextn.eh_proj.weight`,
    /// or the first sorted `mtp-*.gguf` in `path.parent()` with matching
    /// architecture and embedding width.
    pub(crate) fn find_mtp(
        &self,
        gguf: &Gguf,
        path: &Path,
        qcfg: &crate::qwen36::config::Config,
    ) -> Result<Option<std::path::PathBuf>> {
        if let Some(p) = std::env::var_os("LILY_QWEN36_MTP") {
            return Ok(Some(p.into()));
        }
        if gguf
            .tensor(&format!("blk.{}.nextn.eh_proj.weight", qcfg.n_layer))
            .is_some()
        {
            return Ok(Some(path.to_path_buf()));
        }
        let Some(dir) = path.parent() else { return Ok(None) };
        let mut found = Vec::new();
        for e in std::fs::read_dir(dir)? {
            let p = e?.path();
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !(name.starts_with("mtp-") && name.ends_with(".gguf")) {
                continue;
            }
            let g = Gguf::open(&p)?;
            let arch = qcfg.arch;
            if g.architecture()? == arch
                && g.u64(&format!("{arch}.embedding_length"))? as usize == qcfg.hidden
            {
                found.push(p);
            }
        }
        found.sort();
        Ok(found.into_iter().next())
    }

    /// Maps the companion MTP block (`blk.<n_layer>`) of `path` and updates
    /// graph scratch caps, activation slots, and optional compact Q4_0 draft head.
    pub(crate) fn load_mtp(
        &mut self,
        ctx: &MetalContext,
        path: &Path,
        qcfg: &crate::qwen36::config::Config,
    ) -> Result<()> {
        let generation = crate::engine::checkpoint::file_generation(path)?;
        let g = Gguf::open(path)?;
        let arch = qcfg.arch;
        ensure!(g.architecture()? == arch, "{} is not a {arch} GGUF", path.display());
        ensure!(
            g.u64(&format!("{arch}.nextn_predict_layers"))? == 1,
            "{} has no single MTP layer",
            path.display()
        );
        let il = qcfg.n_layer;
        validate_mtp_gguf(&g, qcfg, il)?;
        let prefix = format!("blk.{il}.");
        let mapped = gguf::Mapped::map_only(ctx, &g, |t| t.name.starts_with(&prefix))?;
        let n = |s: &str| format!("blk.{il}.{s}");
        let nextn = |s: &str| format!("blk.{il}.nextn.{s}.weight");
        let h = qcfg.hidden;
        let q_heads = qcfg.n_head;
        let kv_heads = qcfg.n_head_kv;
        let head_dim = qcfg.head_dim;
        let q_gate = qcfg.q_gate();
        let kv_w = qcfg.kv_width();
        let q_w = q_heads * head_dim;
        let eps = qcfg.rms_eps;
        let rope_dim = (qcfg.rope_dim & !1).clamp(2.min(head_dim), head_dim);
        let rope_theta = qcfg.rope_theta;

        let attn_norm = load_gguf_norm_bf16(ctx, &g, &n("attn_norm.weight"))?;
        let post_norm =
            load_gguf_norm_bf16(ctx, &g, &n("post_attention_norm.weight"))?;
        let q_norm = load_gguf_norm_bf16(ctx, &g, &n("attn_q_norm.weight"))?;
        let k_norm = load_gguf_norm_bf16(ctx, &g, &n("attn_k_norm.weight"))?;
        let head_norm = load_gguf_norm_bf16(ctx, &g, &nextn("shared_head_norm"))?;
        let enorm = mapped.f32(&nextn("enorm"))?;
        let hnorm = mapped.f32(&nextn("hnorm"))?;
        let eh_proj_q = load_gguf_qweight(&g, &mapped, &nextn("eh_proj"), h, 2 * h)?;
        let attn_q =
            load_gguf_qweight(&g, &mapped, &n("attn_q.weight"), q_gate, h)?;
        let attn_k = load_gguf_qweight(&g, &mapped, &n("attn_k.weight"), kv_w, h)?;
        let attn_v = load_gguf_qweight(&g, &mapped, &n("attn_v.weight"), kv_w, h)?;
        let attn_o =
            load_gguf_qweight(&g, &mapped, &n("attn_output.weight"), h, q_w)?;

        self.max_linear_k = self.max_linear_k.max(2 * h).max(q_w);
        self.max_out_features =
            self.max_out_features.max(q_gate).max(kv_w).max(h);
        self.max_dequant_elems = self
            .max_dequant_elems
            .max(h * 2 * h)
            .max(q_gate * h)
            .max(kv_w * h)
            .max(h * q_w);
        self.max_nq = self.max_nq.max(q_heads);
        self.max_hd = self.max_hd.max(head_dim);
        self.max_decode_splits = self.max_decode_splits.max(
            attention::sdpa_decode_scratch_splits(ctx, q_heads, kv_heads, head_dim),
        );

        let kv_weight = LinearWeights::Gguf(GgufLinear {
            parts: vec![attn_k.clone(), attn_v.clone()],
        });
        let qkv_out = q_gate + 2 * kv_w;
        self.max_fused_out = self.max_fused_out.max(qkv_out);

        let mut ops = vec![
            LoadedOp::RmsNorm {
                input: "mtp_x".into(),
                output: "mtp_xn".into(),
                weight: attn_norm.clone(),
                eps,
                w_bias: 0.0,
            },
            LoadedOp::FusedLinear {
                input: "mtp_xn".into(),
                outputs: vec![
                    ("mtp_qg".into(), q_gate),
                    ("mtp_k".into(), kv_w),
                    ("mtp_v".into(), kv_w),
                ],
                weight: LinearWeights::Gguf(GgufLinear {
                    parts: vec![attn_q, attn_k, attn_v],
                }),
                total_out: qkv_out,
            },
            LoadedOp::SplitQGate {
                input: "mtp_qg".into(),
                q: "mtp_q".into(),
                gate: "mtp_gate".into(),
                num_q_heads: q_heads,
                head_dim,
            },
            LoadedOp::QkNorm {
                q: "mtp_q".into(),
                k: "mtp_k".into(),
                q_weight: q_norm,
                k_weight: k_norm.clone(),
                head_dim,
                num_q_heads: q_heads,
                num_kv_heads: kv_heads,
                eps,
                w_bias: 0.0,
            },
            LoadedOp::Rope {
                q: "mtp_q".into(),
                k: "mtp_k".into(),
                head_dim,
                num_q_heads: q_heads,
                num_kv_heads: kv_heads,
                rot: rope_dim,
            },
            LoadedOp::GqaAttention {
                kv_index: 0,
                shared_kv: false,
                q: "mtp_q".into(),
                k: "mtp_k".into(),
                v: "mtp_v".into(),
                output: "mtp_attn".into(),
                num_q_heads: q_heads,
                num_kv_heads: kv_heads,
                head_dim,
                scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                logit_softcap: None,
                gate: Some("mtp_gate".into()),
            },
            LoadedOp::Linear {
                input: "mtp_attn".into(),
                output: "mtp_ao".into(),
                weight: LinearWeights::Gguf(GgufLinear { parts: vec![attn_o] }),
                bias: None,
            },
            LoadedOp::Add {
                a: "mtp_x".into(),
                b: "mtp_ao".into(),
                output: "mtp_x".into(),
            },
            LoadedOp::RmsNorm {
                input: "mtp_x".into(),
                output: "mtp_fn".into(),
                weight: post_norm,
                eps,
                w_bias: 0.0,
            },
        ];

        if qcfg.is_moe() {
            let e = qcfg.n_expert;
            let k = qcfg.n_expert_used;
            let inter = qcfg.ff_expert;
            let s_inter = qcfg.ff_shared;
            let router = LinearWeights::Gguf(GgufLinear {
                parts: vec![load_gguf_qweight(
                    &g,
                    &mapped,
                    &n("ffn_gate_inp.weight"),
                    e,
                    h,
                )?],
            });
            let expert_gate = LinearWeights::Gguf(GgufLinear {
                parts: vec![load_gguf_qweight(
                    &g,
                    &mapped,
                    &n("ffn_gate_exps.weight"),
                    e * inter,
                    h,
                )?],
            });
            let expert_up = LinearWeights::Gguf(GgufLinear {
                parts: vec![load_gguf_qweight(
                    &g,
                    &mapped,
                    &n("ffn_up_exps.weight"),
                    e * inter,
                    h,
                )?],
            });
            let expert_down = LinearWeights::Gguf(GgufLinear {
                parts: vec![load_gguf_qweight(
                    &g,
                    &mapped,
                    &n("ffn_down_exps.weight"),
                    e * h,
                    inter,
                )?],
            });
            let shared_gate = LinearWeights::Gguf(GgufLinear {
                parts: vec![load_gguf_qweight(
                    &g,
                    &mapped,
                    &n("ffn_gate_shexp.weight"),
                    s_inter,
                    h,
                )?],
            });
            let shared_up = LinearWeights::Gguf(GgufLinear {
                parts: vec![load_gguf_qweight(
                    &g,
                    &mapped,
                    &n("ffn_up_shexp.weight"),
                    s_inter,
                    h,
                )?],
            });
            let shared_down = LinearWeights::Gguf(GgufLinear {
                parts: vec![load_gguf_qweight(
                    &g,
                    &mapped,
                    &n("ffn_down_shexp.weight"),
                    h,
                    s_inter,
                )?],
            });
            let shared_expert_gate = LinearWeights::Gguf(GgufLinear {
                parts: vec![load_gguf_qweight(
                    &g,
                    &mapped,
                    &n("ffn_gate_inp_shexp.weight"),
                    1,
                    h,
                )?],
            });
            self.max_linear_k = self.max_linear_k.max(inter).max(s_inter);
            self.max_out_features = self.max_out_features.max(e).max(s_inter);
            self.max_dequant_elems =
                self.max_dequant_elems.max(e * h).max(s_inter * h).max(h * s_inter);
            let loaded_moe = LoadedMoe {
                router,
                expert_gate,
                expert_up,
                expert_down,
                num_experts: e,
                top_k: k,
                intermediate_size: inter,
                norm_topk_prob: true,
                shared_gate: Some(shared_gate),
                shared_up: Some(shared_up),
                shared_down: Some(shared_down),
                shared_expert_gate: Some(shared_expert_gate),
            };
            self.moe_scratch_cfg
                .get_or_insert_with(MoeScratchCfg::default)
                .record(&loaded_moe, h);
            ops.push(LoadedOp::MoeBlock {
                input: "mtp_fn".into(),
                output: "mtp_fo".into(),
                moe: Box::new(loaded_moe),
            });
        } else {
            let inter = qcfg.ff_dense;
            let fg =
                load_gguf_qweight(&g, &mapped, &n("ffn_gate.weight"), inter, h)?;
            let fu = load_gguf_qweight(&g, &mapped, &n("ffn_up.weight"), inter, h)?;
            let fd =
                load_gguf_qweight(&g, &mapped, &n("ffn_down.weight"), h, inter)?;
            self.max_linear_k = self.max_linear_k.max(inter);
            self.max_out_features = self.max_out_features.max(inter);
            self.max_dequant_elems =
                self.max_dequant_elems.max(inter * h).max(h * inter);
            let gate_up_out = 2 * inter;
            self.max_fused_out = self.max_fused_out.max(gate_up_out);
            ops.extend([
                LoadedOp::FusedLinear {
                    input: "mtp_fn".into(),
                    outputs: vec![
                        ("mtp_fg".into(), inter),
                        ("mtp_fu".into(), inter),
                    ],
                    weight: LinearWeights::Gguf(GgufLinear {
                        parts: vec![fg, fu],
                    }),
                    total_out: gate_up_out,
                },
                LoadedOp::SiluMul {
                    gate: "mtp_fg".into(),
                    up: "mtp_fu".into(),
                    output: "mtp_fa".into(),
                },
                LoadedOp::Linear {
                    input: "mtp_fa".into(),
                    output: "mtp_fo".into(),
                    weight: LinearWeights::Gguf(GgufLinear { parts: vec![fd] }),
                    bias: None,
                },
            ]);
        }
        ops.push(LoadedOp::Add {
            a: "mtp_x".into(),
            b: "mtp_fo".into(),
            output: "mtp_x".into(),
        });

        let mtp_layer = LoadedLayer { ops };
        let mut slot_set: BTreeSet<(String, usize)> =
            self.act_slots.iter().cloned().collect();
        slot_set.insert(("mtp_x".into(), h));
        for extra in collect_layer_act_slots(h, &mtp_layer) {
            slot_set.insert(extra);
        }
        self.act_slots = slot_set.into_iter().collect();

        let checkpoint_id =
            crate::engine::checkpoint::checkpoint_identity(&g, &generation)?;
        self.mtp = Some(Box::new(MtpW {
            layer: mtp_layer,
            attn_norm,
            kv_weight,
            k_norm,
            eh_proj: LinearWeights::Gguf(GgufLinear { parts: vec![eh_proj_q] }),
            enorm,
            hnorm,
            head_norm,
            kv_heads,
            head_dim,
            rope_dim,
            rope_theta,
            rms_eps: eps,
            mapped,
            checkpoint_id,
        }));
        self.draft_narrow = self.spec.dims.vocab_size
            == crate::engine::draft_vocab::QWEN38_VOCAB
            && crate::engine::draft_vocab::narrow_head_env();
        if std::env::var_os("LILY_NO_DRAFT_HEAD").is_none_or(|v| v == "0")
            && let Some(w) = self.lm_head_qweight()
            && w.ty == GgmlType::Q8_0
            && w.rows >= 65536
        {
            // Best-effort compact Q4_0 draft head (halves MTP LM-head DRAM
            // traffic on large vocabularies; falls back to the exact LM head
            // if tight on GPU memory).
            let _ = self.build_draft_head(ctx);
        }
        Ok(())
    }

    /// Returns the single GGUF `QWeight` backing `lm_head` (or the tied GGUF
    /// embedding table when `lm_head` is absent).
    fn lm_head_qweight(&self) -> Option<&QWeight> {
        match &self.lm_head {
            Some(LinearWeights::Gguf(gw)) if gw.parts.len() == 1 => {
                gw.parts.first()
            }
            Some(_) => None,
            None => match &self.embed {
                EmbedTable::Gguf(q) => Some(q),
                _ => None,
            },
        }
    }

    /// Requantizes a Q8_0 output head to Q4_0 for MTP draft proposals only.
    /// Verification always runs against the exact LM head, so emitted tokens
    /// are unchanged.
    pub(crate) fn build_draft_head(&mut self, ctx: &MetalContext) -> Result<()> {
        let Some(w) = self.lm_head_qweight() else {
            return Ok(());
        };
        if w.ty != GgmlType::Q8_0 || !w.cols.is_multiple_of(32) {
            return Ok(());
        }
        let src = w.t.contents();
        let blocks = w.rows * w.cols / 32;
        ensure!(src.len() >= blocks * 34, "Q8_0 head of {} bytes", src.len());
        let mut dst = vec![0u8; blocks * 18];
        let threads =
            std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
        let per = blocks.div_ceil(threads);
        std::thread::scope(|scope| {
            for (t, out) in dst.chunks_mut(per * 18).enumerate() {
                let src = &src[t * per * 34..];
                scope.spawn(move || {
                    for (b, o) in out.chunks_mut(18).enumerate() {
                        q8_0_to_q4_0(&src[b * 34..b * 34 + 34], o);
                    }
                });
            }
        });
        self.draft_head = Some(QWeight::from_bytes(
            ctx,
            &dst,
            GgmlType::Q4_0,
            w.cols,
            w.rows,
        )?);
        Ok(())
    }

    /// Loads all weights described by `spec` directly from a GGUF file onto `ctx`,
    /// zero-copy mapping quantized weight tensors via [`gguf::Mapped`].
    pub(crate) fn load_gguf(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
    ) -> Result<Self> {
        Self::load_gguf_inner(ctx, gguf, spec, &GraphLoadOptions::default())
    }

    fn load_gguf_inner(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        options: &GraphLoadOptions,
    ) -> Result<Self> {
        Self::ensure_generic_runner_supported(spec)?;
        let draft_prefix = format!("blk.{}.", spec.dims.num_layers);
        let mapped =
            gguf::Mapped::map_only(ctx, gguf, |t| !t.name.starts_with(&draft_prefix))?;
        let h = spec.dims.hidden_size;
        let vocab = spec.dims.vocab_size;
        let mut max_dequant_elems = h * h;

        let embed_q =
            load_gguf_qweight(gguf, &mapped, &spec.embeddings.embed_tokens, vocab, h)?;
        let embed = EmbedTable::Gguf(embed_q);
        let final_norm = load_gguf_norm_bf16(ctx, gguf, &spec.embeddings.final_norm)?;
        let lm_head = match &spec.embeddings.lm_head {
            Some(name) => Some(LinearWeights::Gguf(GgufLinear {
                parts: vec![load_gguf_qweight(gguf, &mapped, name, vocab, h)?],
            })),
            None => None,
        };

        let mut layers = Vec::with_capacity(spec.dims.num_layers);
        let mut kv_shapes = Vec::new();
        let mut layer_to_kv: HashMap<usize, usize> = HashMap::new();
        let mut gdn_shapes = Vec::new();
        let mut max_linear_k = h;
        let mut max_fused_out = 1usize;
        let mut max_out_features = 0usize;
        let mut max_nq = spec.dims.num_attention_heads;
        let mut max_hd = spec.dims.head_dim;
        let mut max_decode_splits = attention::sdpa_decode_scratch_splits(
            ctx,
            max_nq.max(1),
            spec.dims.num_key_value_heads.max(1),
            max_hd.max(1),
        );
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
                            gguf,
                            &mapped,
                            &expand_layer_template(weight, layer_idx),
                            *out_features,
                            *in_features,
                        )?;
                        max_linear_k = max_linear_k.max(*in_features);
                        max_out_features = max_out_features.max(*out_features);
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
                        max_out_features = max_out_features.max(total_out);
                        max_linear_k = max_linear_k.max(*in_features);
                        let mut parts = Vec::with_capacity(weights.len());
                        for ((_, out_f), w) in outputs.iter().zip(weights.iter()) {
                            max_dequant_elems =
                                max_dequant_elems.max(out_f * in_features);
                            parts.push(load_gguf_qweight(
                                gguf,
                                &mapped,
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
                        ..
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
                        ..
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
                        ..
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
                        max_decode_splits = max_decode_splits.max(
                            attention::sdpa_decode_scratch_splits(
                                ctx,
                                *num_q_heads,
                                *num_kv_heads,
                                *head_dim,
                            ),
                        );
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
                    GraphOp::Scale { input, output, factor, .. } => LoadedOp::Scale {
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
                        ..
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
                                gguf,
                                &mapped,
                                &expand_layer_template(qkv_weight, layer_idx),
                                qkv_dim,
                                h,
                            )?],
                        });
                        let gate = LinearWeights::Gguf(GgufLinear {
                            parts: vec![load_gguf_qweight(
                                gguf,
                                &mapped,
                                &expand_layer_template(gate_weight, layer_idx),
                                v_dim,
                                h,
                            )?],
                        });
                        let alpha = LinearWeights::Gguf(GgufLinear {
                            parts: vec![load_gguf_qweight(
                                gguf,
                                &mapped,
                                &expand_layer_template(alpha_weight, layer_idx),
                                *v_heads,
                                h,
                            )?],
                        });
                        let beta = LinearWeights::Gguf(GgufLinear {
                            parts: vec![load_gguf_qweight(
                                gguf,
                                &mapped,
                                &expand_layer_template(beta_weight, layer_idx),
                                *v_heads,
                                h,
                            )?],
                        });
                        let out = LinearWeights::Gguf(GgufLinear {
                            parts: vec![load_gguf_qweight(
                                gguf,
                                &mapped,
                                &expand_layer_template(out_weight, layer_idx),
                                h,
                                v_dim,
                            )?],
                        });
                        max_linear_k = max_linear_k.max(v_dim);
                        max_out_features = max_out_features
                            .max(qkv_dim)
                            .max(v_dim)
                            .max(*v_heads)
                            .max(h);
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
                        ..
                    } => {
                        let router = LinearWeights::Gguf(GgufLinear {
                            parts: vec![load_gguf_qweight(
                                gguf,
                                &mapped,
                                &expand_layer_template(router_weight, layer_idx),
                                *num_experts,
                                h,
                            )?],
                        });
                        max_out_features = max_out_features.max(*num_experts);
                        let expert_gate = LinearWeights::Gguf(GgufLinear {
                            parts: vec![load_gguf_qweight(
                                gguf,
                                &mapped,
                                &expand_layer_template(gate_weight, layer_idx),
                                num_experts * intermediate_size,
                                h,
                            )?],
                        });
                        let expert_up = LinearWeights::Gguf(GgufLinear {
                            parts: vec![load_gguf_qweight(
                                gguf,
                                &mapped,
                                &expand_layer_template(up_weight, layer_idx),
                                num_experts * intermediate_size,
                                h,
                            )?],
                        });
                        let expert_down = LinearWeights::Gguf(GgufLinear {
                            parts: vec![load_gguf_qweight(
                                gguf,
                                &mapped,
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
                                max_out_features = max_out_features.max(s_inter).max(h);
                                max_dequant_elems =
                                    max_dequant_elems.max(s_inter * h).max(h * s_inter);
                                (
                                    Some(LinearWeights::Gguf(GgufLinear {
                                        parts: vec![load_gguf_qweight(
                                            gguf, &mapped, &sg_f, s_inter, h,
                                        )?],
                                    })),
                                    Some(LinearWeights::Gguf(GgufLinear {
                                        parts: vec![load_gguf_qweight(
                                            gguf,
                                            &mapped,
                                            &expand_layer_template(su, layer_idx),
                                            s_inter,
                                            h,
                                        )?],
                                    })),
                                    Some(LinearWeights::Gguf(GgufLinear {
                                        parts: vec![load_gguf_qweight(
                                            gguf,
                                            &mapped,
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
                            Some(seg) => {
                                max_out_features = max_out_features.max(1);
                                Some(LinearWeights::Gguf(GgufLinear {
                                    parts: vec![load_gguf_qweight(
                                        gguf,
                                        &mapped,
                                        &expand_layer_template(seg, layer_idx),
                                        1,
                                        h,
                                    )?],
                                }))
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
                    GraphOp::HyperConnect { .. }
                    | GraphOp::MlaAttention { .. }
                    | GraphOp::KdaBlock { .. }
                    | GraphOp::QsaAttention { .. }
                    | GraphOp::GdpBlock { .. }
                    | GraphOp::DsaAttention { .. }
                    | GraphOp::ShortConv { .. }
                    | GraphOp::AttnResMix { .. }
                    | GraphOp::PerLayerEmbedding { .. } => {
                        bail!(
                            "layer {layer_idx} ({tpl_name}): op requires a specialized \
                             GraphIR executor and is not supported by the generic GGUF \
                             loader"
                        );
                    }
                };
                ops.push(loaded);
            }
            layers.push(LoadedLayer { ops });
        }

        let mut checkpoint_id = path_checkpoint_id(&gguf.path, &spec.name);
        let spec_hash = compute_spec_hash(spec)?;
        let act_slots = collect_act_slots(spec, &layers);
        #[cfg(target_os = "linux")]
        let (ane_ffn, ane_gpu_ffn, ane_attn_norms) = if options.enable_ane
            && spec.arch_family == "qwen35"
            && !has_moe
            && !ctx.matrix_units()
            && let Ok(qcfg) = crate::qwen36::config::Config::from_gguf(gguf)
            && !qcfg.is_moe()
        {
            match crate::ane_ffn::AneDenseFfn::maybe_load(ctx, gguf, &qcfg) {
                Ok(Some(ane)) => {
                    let mut slices: Vec<Option<AneGpuFfnSlice>> =
                        (0..layers.len()).map(|_| None).collect();
                    let mut slice_ok = true;
                    if ane.i_gpu > 0 {
                        let i_ane = ane.i_ane;
                        let i_gpu = ane.i_gpu;
                        for (il, layer) in layers.iter().enumerate() {
                            if !ane.has_layer(il) {
                                continue;
                            }
                            let Some((gate, up, down)) =
                                find_dense_ffn_qweights(&layer.ops)
                            else {
                                eprintln!(
                                    "ane_ffn: layer {il} does not match dense SwiGLU FFN; falling back to GPU prefill"
                                );
                                slice_ok = false;
                                break;
                            };
                            let build = (|| -> Result<AneGpuFfnSlice> {
                                let g_off = i_ane * gate.row_bytes;
                                let g_bytes = i_gpu * gate.row_bytes;
                                let u_off = i_ane * up.row_bytes;
                                let u_bytes = i_gpu * up.row_bytes;
                                let gate_s = QWeight::new(
                                    gate.t.view(g_off, &[g_bytes])?,
                                    gate.ty,
                                    gate.cols,
                                    i_gpu,
                                )?;
                                let up_s = QWeight::new(
                                    up.t.view(u_off, &[u_bytes])?,
                                    up.ty,
                                    up.cols,
                                    i_gpu,
                                )?;
                                let down_raw =
                                    crate::ane_ffn::calibration::slice_quant_cols(
                                        down.t.contents(),
                                        down.ty,
                                        down.rows,
                                        down.cols,
                                        i_ane,
                                        i_gpu,
                                    )?;
                                let down_s = QWeight::from_bytes(
                                    ctx, &down_raw, down.ty, i_gpu, down.rows,
                                )?;
                                Ok(AneGpuFfnSlice {
                                    gate: gate_s,
                                    up: up_s,
                                    down: down_s,
                                    i_gpu,
                                })
                            })();
                            match build {
                                Ok(gs) => slices[il] = Some(gs),
                                Err(e) => {
                                    eprintln!(
                                        "ane_ffn: failed to build GPU slice for layer {il} ({e:#}); falling back to GPU prefill"
                                    );
                                    slice_ok = false;
                                    break;
                                }
                            }
                        }
                    }
                    if slice_ok {
                        let mut attn_norms: Vec<Option<(Tensor, Tensor)>> =
                            (0..layers.len()).map(|_| None).collect();
                        for (il, tpl_name) in spec.layer_schedule.iter().enumerate() {
                            if !ane.has_mixer_in(il) {
                                continue;
                            }
                            let Some(tpl_ops) = spec.layer_templates.get(tpl_name)
                            else {
                                continue;
                            };
                            let Some((q_w_name, k_w_name)) =
                                tpl_ops.iter().find_map(|op| match op {
                                    GraphOp::QkNorm {
                                        q_weight,
                                        k_weight,
                                        zero_centered: false,
                                        ..
                                    } => Some((q_weight.as_str(), k_weight.as_str())),
                                    _ => None,
                                })
                            else {
                                continue;
                            };
                            let load_pair = (|| -> Result<(Tensor, Tensor)> {
                                let qv = load_gguf_f32_vec(
                                    gguf,
                                    &expand_layer_template(q_w_name, il),
                                )?;
                                let kv = load_gguf_f32_vec(
                                    gguf,
                                    &expand_layer_template(k_w_name, il),
                                )?;
                                let qt = Tensor::from_f32(ctx, &qv, &[qv.len()])?;
                                let kt = Tensor::from_f32(ctx, &kv, &[kv.len()])?;
                                Ok((qt, kt))
                            })();
                            match load_pair {
                                Ok(pair) => {
                                    if let Some(slot) = attn_norms.get_mut(il) {
                                        *slot = Some(pair);
                                    }
                                }
                                Err(e) => {
                                    eprintln!(
                                        "ane_ffn: failed to load F32 QK norms for layer {il} ({e:#}); attention in_proj staying on GPU"
                                    );
                                }
                            }
                        }
                        checkpoint_id.push_str(&format!(
                            "-ane-{}-{}-{}-",
                            ane.quant.name(),
                            ane.chunk_m,
                            ane.min_rows
                        ));
                        if ane.i_gpu > 0 {
                            checkpoint_id.push_str(&format!("split-{}-", ane.i_ane));
                        }
                        for il in 0..qcfg.n_layer {
                            let mask = u8::from(ane.has_layer(il))
                                | (u8::from(ane.has_mixer_in(il)) << 1)
                                | (u8::from(ane.has_mixer_out(il)) << 2);
                            checkpoint_id.push(char::from(b'0' + mask));
                        }
                        (Some(ane), slices, attn_norms)
                    } else {
                        (None, Vec::new(), Vec::new())
                    }
                }
                Ok(None) => (None, Vec::new(), Vec::new()),
                Err(e) => {
                    eprintln!(
                        "ane_ffn: initialization failed ({e:#}); falling back to GPU prefill"
                    );
                    (None, Vec::new(), Vec::new())
                }
            }
        } else {
            (None, Vec::new(), Vec::new())
        };
        #[cfg(target_os = "linux")]
        let ane_chunk_m = ane_ffn.as_ref().map(|a| a.chunk_m);
        #[cfg(not(target_os = "linux"))]
        let ane_chunk_m: Option<usize> = None;
        let cached_states = crate::kernels::state_codec::CachedStates::from_env()?
            .unwrap_or(options.cached_states);
        let constrained_memory = options.memory_limit.is_some();
        let prefill_chunk = choose_prefill_chunk(
            ctx,
            spec.dims.max_position_embeddings,
            constrained_memory,
            ane_chunk_m,
        );
        let context_cap = spec.dims.max_position_embeddings.min(attention::MAX_SEQ);
        let mut graph = Self {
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
            max_decode_splits,
            max_dequant_elems,
            max_linear_k,
            max_fused_out,
            max_out_features,
            prefill_chunk,
            act_slots,
            gdn_scratch_cfg: has_gdn.then_some(gdn_scratch_cfg),
            moe_scratch_cfg: has_moe.then_some(moe_scratch_cfg),
            dflash2: None,
            mtp: None,
            draft_head: None,
            draft_narrow: false,
            draft_min_prob: DRAFT_MIN_PROB,
            draft_depth: 0,
            verify_max_drafts: 0,
            memory_limit: options.memory_limit,
            acquire_reserve: None,
            context_cap,
            cached_states,
            #[cfg(target_os = "linux")]
            ane_ffn,
            #[cfg(target_os = "linux")]
            ane_gpu_ffn,
            #[cfg(target_os = "linux")]
            ane_attn_norms,
        };
        graph.attach_dflash2(ctx, h, vocab, options)?;
        let requested_drafts = if options.mtp_drafts > 0 {
            options.mtp_drafts
        } else {
            options.draft_depth
        };
        let model_path = options.source_path.as_deref().unwrap_or(gguf.path.as_path());
        let arch = gguf.architecture().unwrap_or(&spec.arch_family).to_string();
        if crate::qwen36::config::is_arch(&arch) && requested_drafts > 0 {
            if let Ok(qcfg) = crate::qwen36::config::Config::from_gguf(gguf) {
                if graph.dflash2.is_some() {
                    let load_hybrid_mtp = graph.memory_limit.is_none()
                        && crate::spec::control::dflash2_hybrid_env();
                    if load_hybrid_mtp
                        && let Some(p) = graph.find_mtp(gguf, model_path, &qcfg)?
                    {
                        graph.load_mtp(ctx, &p, &qcfg)?;
                        if let Some(df) = graph.dflash2.as_deref_mut() {
                            df.hybrid_path = Some(p.clone());
                        }
                        eprintln!(
                            "{arch}: MTP head from {} (hybrid fallback)",
                            p.display()
                        );
                    }
                } else {
                    match graph.find_mtp(gguf, model_path, &qcfg)? {
                        Some(p) => {
                            graph.load_mtp(ctx, &p, &qcfg)?;
                            eprintln!("{arch}: MTP head from {}", p.display());
                        }
                        None => eprintln!(
                            "{arch}: no mtp-*.gguf beside {}: decoding without drafts",
                            model_path.display()
                        ),
                    }
                }
            }
        }
        graph.plan_and_fit(ctx, &arch, options)?;
        Ok(graph)
    }

    /// Validates, optimizes, and loads a bare `.gguf` file with optional ANE
    /// prefill and DFlash2 speculative drafter configuration.
    pub(crate) fn load_gguf_with_options(
        ctx: &MetalContext,
        gguf_path: &Path,
        spec: ModelGraphSpec,
        options: &GraphLoadOptions,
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
        Self::load_gguf_inner(ctx, &gguf, &opt, options)
    }

    /// Returns `true` iff every op in `self` executes entirely on the GPU
    /// (never calling `flush_pass`) for all packed row counts `1..=max_rows`
    /// when token IDs are supplied on-device.
    pub(crate) fn is_fully_gpu_for_rows(
        &self,
        ctx: &MetalContext,
        max_rows: usize,
    ) -> bool {
        if max_rows == 0 || max_rows > MAX_BATCH_ROWS {
            return false;
        }
        let Ok(dummy_x) = Tensor::zeros(ctx, &[1], DType::BF16) else {
            return false;
        };
        let (scratch_bytes, f32_scratch_elems) =
            exec_scratch_caps(ctx, self, self.prefill_chunk_rows());
        (1..=max_rows).all(|m| {
            self.is_fully_gpu_for_m(
                ctx,
                &dummy_x,
                m,
                false,
                scratch_bytes,
                f32_scratch_elems,
            )
        })
    }

    /// Returns `true` iff embeddings, all layer ops, and final norm/`lm_head`
    /// execute entirely on the GPU for packed row count `m` when token IDs are
    /// supplied on-device. When `single_run` is `true`, grouped GDN layers do
    /// not require `v_heads` to be even.
    fn is_fully_gpu_for_m(
        &self,
        ctx: &MetalContext,
        dummy_x: &Tensor,
        m: usize,
        single_run: bool,
        scratch_bytes: usize,
        f32_scratch_elems: usize,
    ) -> bool {
        let embed_ok = match &self.embed {
            EmbedTable::Bf16(_) => true,
            EmbedTable::Affine(qw) => gpu_embed_affine_ok(qw),
            EmbedTable::Gguf(q) => gpu_embed_gguf_ok(q),
        };
        if !embed_ok {
            return false;
        }
        self.layers_fully_gpu_for_m(
            ctx,
            dummy_x,
            m,
            single_run,
            scratch_bytes,
            f32_scratch_elems,
        ) && self.logits_fully_gpu_for_m(
            ctx,
            dummy_x,
            m,
            scratch_bytes,
            f32_scratch_elems,
        )
    }

    /// Returns `true` iff every layer op and final norm/`lm_head` (at `m = 1`
    /// for [`LogitsMode::Last`]) executes entirely on the GPU without calling
    /// `flush_pass` during a single-run prefill of `m` rows.
    ///
    /// Host token embedding (e.g. `EmbedTable::Affine`) runs before the layer
    /// loop and therefore does not prevent pipelining passes across layers.
    fn layers_fully_gpu_for_prefill(
        &self,
        ctx: &MetalContext,
        dummy_x: &Tensor,
        m: usize,
        scratch_bytes: usize,
        f32_scratch_elems: usize,
    ) -> bool {
        self.layers_fully_gpu_for_m(
            ctx,
            dummy_x,
            m,
            true,
            scratch_bytes,
            f32_scratch_elems,
        ) && self.logits_fully_gpu_for_m(
            ctx,
            dummy_x,
            1,
            scratch_bytes,
            f32_scratch_elems,
        )
    }

    fn layers_fully_gpu_for_m(
        &self,
        ctx: &MetalContext,
        dummy_x: &Tensor,
        m: usize,
        single_run: bool,
        scratch_bytes: usize,
        f32_scratch_elems: usize,
    ) -> bool {
        let linear_ok = |w: &LinearWeights, out_dtype: DType| {
            linear_uses_gpu_for(
                ctx,
                w,
                dummy_x,
                m,
                out_dtype,
                scratch_bytes,
                f32_scratch_elems,
            )
        };
        let h = self.spec.dims.hidden_size;

        for layer in &self.layers {
            for op in &layer.ops {
                let op_ok = match op {
                    LoadedOp::Linear { weight, .. } => linear_ok(weight, DType::BF16),
                    LoadedOp::FusedLinear { weight, outputs, .. } => {
                        let gguf_parts_ok = matches!(
                            weight,
                            LinearWeights::Gguf(gw)
                                if gw.parts.len() == outputs.len()
                                    && gw.parts.iter().all(|part| {
                                        qweight_route(
                                            ctx,
                                            part,
                                            dummy_x,
                                            m,
                                            DType::BF16,
                                            scratch_bytes,
                                            f32_scratch_elems,
                                        )
                                        .is_some()
                                    })
                        );
                        gguf_parts_ok
                            || ((2..=4).contains(&outputs.len())
                                && linear_ok(weight, DType::BF16))
                    }
                    LoadedOp::GdnBlock { gdn, .. } => {
                        let shape_ok = gdn.head_dim == qwen36::GDN_DIM
                            && gdn.head_dim == gdn::GDN_HEAD_DIM
                            && gdn.conv_kernel == 4
                            && gdn.k_heads > 0
                            && gdn.v_heads.is_multiple_of(gdn.k_heads);
                        if !shape_ok {
                            false
                        } else if gdn.tiled_key_heads {
                            self.gdn_scratch_cfg.as_ref().is_some_and(|c| c.has_tiled)
                                && linear_ok(&gdn.qkv, DType::F32)
                                && linear_ok(&gdn.gate, DType::F32)
                                && linear_ok(&gdn.alpha, DType::F32)
                                && linear_ok(&gdn.beta, DType::F32)
                                && linear_ok(&gdn.out, DType::BF16)
                        } else {
                            self.gdn_scratch_cfg.as_ref().is_some_and(|c| c.has_grouped)
                                && (single_run
                                    || m == 1
                                    || gdn.v_heads.is_multiple_of(2))
                                && linear_ok(&gdn.qkv, DType::BF16)
                                && linear_ok(&gdn.gate, DType::BF16)
                                && linear_ok(&gdn.alpha, DType::BF16)
                                && linear_ok(&gdn.beta, DType::BF16)
                                && linear_ok(&gdn.out, DType::BF16)
                        }
                    }
                    LoadedOp::MoeBlock { moe, .. } => {
                        let Some(moe_cfg) = self.moe_scratch_cfg.as_ref() else {
                            return false;
                        };
                        let shared_ok = match (
                            &moe.shared_gate,
                            &moe.shared_up,
                            &moe.shared_down,
                        ) {
                            (Some(sg), Some(su), Some(sd)) => {
                                linear_ok(sg, DType::BF16)
                                    && linear_ok(su, DType::BF16)
                                    && linear_ok(sd, DType::BF16)
                            }
                            _ => true,
                        } && moe
                            .shared_expert_gate
                            .as_ref()
                            .is_none_or(|seg| linear_ok(seg, DType::F32));
                        let experts_ok = moe_experts_use_gpu(ctx, moe, moe_cfg, m, h);
                        linear_ok(&moe.router, DType::F32) && shared_ok && experts_ok
                    }
                    LoadedOp::RmsNorm { .. }
                    | LoadedOp::Rope { .. }
                    | LoadedOp::QkNorm { .. }
                    | LoadedOp::SplitQGate { .. }
                    | LoadedOp::GqaAttention { .. }
                    | LoadedOp::SiluMul { .. }
                    | LoadedOp::GeluMul { .. }
                    | LoadedOp::SigmoidMul { .. }
                    | LoadedOp::SquaredRelu { .. }
                    | LoadedOp::Add { .. }
                    | LoadedOp::Scale { .. } => true,
                };
                if !op_ok {
                    return false;
                }
            }
        }
        true
    }

    fn logits_fully_gpu_for_m(
        &self,
        ctx: &MetalContext,
        dummy_x: &Tensor,
        m: usize,
        scratch_bytes: usize,
        f32_scratch_elems: usize,
    ) -> bool {
        let h = self.spec.dims.hidden_size;
        let vocab = self.spec.dims.vocab_size;
        match &self.lm_head {
            Some(w) => linear_uses_gpu_for(
                ctx,
                w,
                dummy_x,
                m,
                DType::F32,
                scratch_bytes,
                f32_scratch_elems,
            ),
            None => match &self.embed {
                EmbedTable::Affine(_) => m <= skinny::DENSE_SMALLM_THRESHOLD,
                EmbedTable::Bf16(table) => {
                    let Ok(q) = QWeight::new(table.clone(), GgmlType::Bf16, h, vocab)
                    else {
                        return false;
                    };
                    qweight_route(
                        ctx,
                        &q,
                        dummy_x,
                        m,
                        DType::F32,
                        scratch_bytes,
                        f32_scratch_elems,
                    )
                    .is_some()
                }
                EmbedTable::Gguf(q) => qweight_route(
                    ctx,
                    q,
                    dummy_x,
                    m,
                    DType::F32,
                    scratch_bytes,
                    f32_scratch_elems,
                )
                .is_some(),
            },
        }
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
        if let Some(m) = &self.mtp {
            for b in m.mapped.buffers() {
                let key = b.contents().as_ptr() as usize;
                if seen.insert(key) {
                    out.push(b);
                }
            }
            push_tensor(&mut seen, &mut out, &m.attn_norm);
            push_tensor(&mut seen, &mut out, &m.k_norm);
            push_tensor(&mut seen, &mut out, &m.head_norm);
            push_tensor(&mut seen, &mut out, &m.enorm);
            push_tensor(&mut seen, &mut out, &m.hnorm);
            push_linear(&mut seen, &mut out, &m.eh_proj);
        }
        if let Some(dh) = &self.draft_head {
            push_tensor(&mut seen, &mut out, &dh.t);
        }
        if let Some(df) = &self.dflash2 {
            for b in &df.buffers {
                let key = b.contents().as_ptr() as usize;
                if seen.insert(key) {
                    out.push(b.clone());
                }
            }
        }
        out
    }

    /// Returns resident bytes owned by the Linux ANE runtime outside Vulkan.
    pub(crate) fn ane_non_vulkan_bytes(&self) -> usize {
        #[cfg(target_os = "linux")]
        {
            self.ane_ffn.as_ref().map_or(0, |a| a.non_vulkan_resident_bytes())
        }
        #[cfg(not(target_os = "linux"))]
        {
            0
        }
    }

    /// Preferred prefill chunk size chosen at load time (up to
    /// [`PREFILL_CHUNK`] on unconstrained matrix-unit GPUs,
    /// [`PREFILL_CHUNK_LIMITED`] on non-MU or constrained GPUs, capped by
    /// `max_position_embeddings` and Linux ANE `chunk_m`).
    pub(crate) fn prefill_chunk_rows(&self) -> usize {
        self.prefill_chunk
    }

    pub(crate) fn has_dflash2(&self) -> bool {
        self.dflash2.is_some()
    }

    pub(crate) fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub(crate) fn has_drafter(&self) -> bool {
        self.mtp.is_some() || self.dflash2.is_some()
    }

    pub(crate) fn mtp_checkpoint_id(&self) -> Option<&str> {
        self.mtp.as_ref().map(|m| m.checkpoint_id.as_str())
    }

    pub(crate) fn memory_limit(&self) -> Option<u64> {
        self.memory_limit
    }

    pub(crate) fn acquire_reserve(&self) -> Option<u64> {
        self.acquire_reserve
    }

    pub(crate) fn context_cap(&self) -> usize {
        self.context_cap
    }

    pub(crate) fn cached_states(&self) -> crate::kernels::state_codec::CachedStates {
        self.cached_states
    }

    /// Maximum concurrent batch rows (`0` when fitted under `--memory-limit-gb`,
    /// else [`MAX_ROWS`] = 16).
    pub(crate) fn max_batch_rows(&self) -> usize {
        if self.memory_limit.is_some() { 0 } else { MAX_ROWS }
    }

    /// Maximum draft count allowed inside one packed verify block.
    pub(crate) fn max_verify_block_drafts(&self) -> usize {
        self.verify_max_drafts.clamp(1, MAX_ROWS - 1)
    }

    /// GPU bytes one session holds with caches for `capacity` tokens and
    /// `checkpoints` snapshots (KV caches including optional MTP head, GDN
    /// windows/states and verify alternates, MTP `pending_h`, and DFlash2 KV rings).
    pub(crate) fn session_bytes_for(&self, capacity: usize, checkpoints: usize) -> u64 {
        let cap = capacity.next_multiple_of(4) as u64;
        let mut kv_row_bytes_total = 0u64;
        for &(kvh, hd) in &self.kv_shapes {
            kv_row_bytes_total +=
                kvh as u64 * KvFormat::Bf16.row_bytes(hd) as u64;
        }
        if let Some(m) = &self.mtp {
            kv_row_bytes_total +=
                m.kv_heads as u64 * KvFormat::Bf16.row_bytes(m.head_dim) as u64;
        }
        let kv = 2 * kv_row_bytes_total * cap;
        let mut gdn_conv = 0u64;
        let mut gdn_state = 0u64;
        let mut gdn_state_snap = 0u64;
        for &(qkv_dim, ck, vh, hd) in &self.gdn_shapes {
            let conv_taps = ck.saturating_sub(1);
            let conv_bf16 = if hd == crate::kernels::gdn::GDN_HEAD_DIM && ck == 4 {
                2 * (3 * qkv_dim) as u64
            } else {
                0
            };
            gdn_conv += 4 * (conv_taps * qkv_dim) as u64 + conv_bf16;
            let st_bytes = 4 * (vh * hd * hd) as u64;
            gdn_state += st_bytes;
            gdn_state_snap += match self.cached_states {
                crate::kernels::state_codec::CachedStates::Exact => st_bytes,
                crate::kernels::state_codec::CachedStates::Int8 => {
                    crate::kernels::state_codec::state_codec_layer_bytes(vh * hd, hd)
                        as u64
                }
            };
        }
        let gdn_live = gdn_conv + gdn_state;
        let gdn_snap = gdn_conv + gdn_state_snap;
        let pending = if self.mtp.is_some() {
            4 * self.spec.dims.hidden_size as u64
        } else {
            0
        };
        let df_ring = self.dflash2.as_ref().map_or(0u64, |df| {
            let full_slots = if df.config.has_full_attention() {
                crate::dflash2::full_ring_slots_for_tokens(
                    capacity.max(df.config.sliding_window),
                )
                .unwrap_or(df.config.ring_slots)
            } else {
                df.config.ring_slots
            };
            df.config
                .layer_sliding_window
                .iter()
                .map(|w| {
                    let slots =
                        if w.is_some() { df.config.ring_slots } else { full_slots };
                    2u64 * slots as u64
                        * df.config.num_key_value_heads as u64
                        * df.config.head_dim as u64
                        * 2
                })
                .sum()
        });
        kv + 2 * gdn_live
            + pending
            + df_ring
            + checkpoints as u64 * (gdn_snap + pending + df_ring)
    }

    /// Under `--memory-limit-gb`: binary searches the longest context whose
    /// session (with `checkpoints` snapshots, growth to full capacity, and
    /// speculative lookahead) fits what `limit` leaves after `allocated` bytes
    /// (weights + scratch + optional ANE non-Vulkan memory).
    pub(crate) fn fit_context(
        &mut self,
        limit: u64,
        allocated: u64,
        checkpoints: usize,
    ) -> Result<usize> {
        let room = limit.saturating_sub(allocated);
        let max_ctx = self.spec.dims.max_position_embeddings.min(attention::MAX_SEQ)
            / 4
            * 4;
        let mut lo = 0usize;
        let mut hi = max_ctx / 4;
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            let ctx_cand = mid * 4;
            if self.session_bytes_for(capacity_cap(ctx_cand), checkpoints) <= room {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let context = lo * 4;
        ensure!(
            context >= 4096,
            "--memory-limit-gb {:.1} leaves {:.2} GB after {:.1} GB of weights and scratch: a context \
             of {context} tokens (lily wants at least 4096)",
            limit as f64 / (1u64 << 30) as f64,
            room as f64 / 1e9,
            allocated as f64 / 1e9
        );
        self.context_cap = context;
        self.acquire_reserve =
            Some(self.session_bytes_for(capacity_cap(context), checkpoints));
        Ok(context)
    }

    /// Memory reserve required for session rotation on unconstrained loads
    /// (`None` when fitted under `--memory-limit-gb`).
    pub(crate) fn rotation_reserve(
        &self,
        max_seq: usize,
        checkpoints: usize,
    ) -> Option<usize> {
        if self.memory_limit.is_some() {
            return None;
        }
        let need = max_seq + self.verify_max_drafts + 2;
        let capacity = (2 * need)
            .next_multiple_of(4)
            .min(capacity_cap(self.context_cap));
        usize::try_from(self.session_bytes_for(capacity, checkpoints)).ok()
    }

    /// Persistence format key for `qwen35`/`qwen35moe` sessions (includes MTP
    /// checkpoint identity and `cached_states`). Returns `None` when DFlash2 is
    /// attached (DFlash2 sessions are not persisted).
    pub(crate) fn persistence_format_for(
        &self,
        arch: &str,
        kv: KvFormat,
    ) -> Option<String> {
        if self.dflash2.is_some() {
            return None;
        }
        let states_part = match self.cached_states {
            crate::kernels::state_codec::CachedStates::Exact => "",
            crate::kernels::state_codec::CachedStates::Int8 => ";states=int8",
        };
        let identity = format!(
            "{};spec={};os={};mtp={};rows={};kv={:?};hidden={};gdn={:?}{states_part}",
            self.checkpoint_id,
            self.spec_hash,
            std::env::consts::OS,
            self.mtp_checkpoint_id().unwrap_or("none"),
            self.prefill_chunk,
            self.kv_shapes,
            self.spec.dims.hidden_size,
            self.gdn_shapes,
        );
        let hash = crate::sha256::hex(&crate::sha256::sha256(identity.as_bytes()));
        let suffix = match self.cached_states {
            crate::kernels::state_codec::CachedStates::Exact => "",
            crate::kernels::state_codec::CachedStates::Int8 => "-int8",
        };
        Some(format!("qwen36-v1-{arch}-{}{suffix}-{hash}", kv.name()))
    }

    /// Builds the flat [`LayerStatePlan`] blueprint consumed by
    /// [`UnifiedState`]. Slots `0..self.kv_shapes.len()` hold append-only BF16
    /// linear KV caches and slots `self.kv_shapes.len()..` hold GDN recurrent
    /// state buffers.
    pub(crate) fn state_plans(&self) -> Vec<LayerStatePlan> {
        let mut plans =
            Vec::with_capacity(self.kv_shapes.len() + self.gdn_shapes.len());
        for &(kvh, hd) in &self.kv_shapes {
            plans.push(LayerStatePlan::LinearKv {
                kv_heads: kvh,
                head_dim: hd,
                format: KvFormat::Bf16,
            });
        }
        let with_alt = self.has_dflash2() || self.has_mtp();
        for &(qkv_dim, ck, vh, hd) in &self.gdn_shapes {
            plans.push(LayerStatePlan::Gdn {
                qkv_dim,
                conv_kernel: ck,
                v_heads: vh,
                head_dim: hd,
                with_alt,
            });
        }
        plans
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn dflash2_weights_mut(
        &mut self,
    ) -> Option<&mut crate::dflash2::DFlash2Weights> {
        self.dflash2.as_deref_mut()
    }

    pub(crate) fn max_drafts(&self) -> usize {
        if self.has_drafter() { self.draft_depth } else { 0 }
    }

    pub(crate) fn max_copy_drafts(&self) -> usize {
        self.verify_max_drafts
    }

    pub(crate) fn supports_sampled_copy(&self) -> bool {
        true
    }

    pub(crate) fn self_gating_drafts(
        &self,
        spec_state: &GraphSpecState,
        _drafts: usize,
    ) -> bool {
        spec_state.use_dflash2() && crate::spec::control::draft_gate_env()
    }

    pub(crate) fn set_copy_draft_dists(
        &self,
        spec_sc: &mut GraphSpecScratch,
        drafts: &[u32],
    ) -> Result<()> {
        crate::spec::accept::validate_copy_drafts(
            drafts,
            self.verify_max_drafts,
            self.spec.dims.vocab_size,
        )?;
        spec_sc.draft_dists.write_point_mass(drafts)?;
        spec_sc.copy_drafts.clear();
        spec_sc.copy_drafts.extend_from_slice(drafts);
        Ok(())
    }

    /// Materializes `len` prefilled prompt rows from `spec_sc.dflash2.aux_prefill`
    /// into the session's DFlash2 KV rings starting at `pos0`.
    pub(crate) fn materialize_dflash2_prefill(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        spec_state: &GraphSpecState,
        spec_sc: &GraphSpecScratch,
        pos0: usize,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let (Some(df), Some(dst), Some(dsc)) =
            (&self.dflash2, &spec_state.dflash2, &spec_sc.dflash2)
        else {
            return Ok(());
        };
        df.materialize_ctx(
            ctx,
            pass,
            dst,
            dsc,
            &dsc.aux_prefill,
            len,
            crate::kernels::Arg::Const(len),
            pos0,
            0,
            &spec_sc.dflash2_dequant,
        )
    }

    /// Materializes `len` decoded rows from `spec_sc.dflash2.aux_verify` into
    /// the session's DFlash2 KV rings starting at `pos0`.
    pub(crate) fn materialize_dflash2_verify(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        spec_state: &GraphSpecState,
        spec_sc: &GraphSpecScratch,
        pos0: usize,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let (Some(df), Some(dst), Some(dsc)) =
            (&self.dflash2, &spec_state.dflash2, &spec_sc.dflash2)
        else {
            return Ok(());
        };
        df.materialize_ctx(
            ctx,
            pass,
            dst,
            dsc,
            &dsc.aux_verify,
            len,
            crate::kernels::Arg::Const(len),
            pos0,
            0,
            &spec_sc.dflash2_dequant,
        )
    }

    /// Materializes `rows` packed auxiliary tap rows (from `aux_prefill` when
    /// `use_prefill` is true, else `aux_verify`) into per-row DFlash2 KV rings.
    pub(crate) fn materialize_dflash2_rows<'s>(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        spec_sc: &GraphSpecScratch,
        use_prefill: bool,
        rows: usize,
        at: impl Fn(usize) -> Result<(&'s crate::dflash2::DFlash2State, usize, i64)>,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (Some(df), Some(dsc)) = (&self.dflash2, &spec_sc.dflash2) else {
            return Ok(());
        };
        let aux = if use_prefill { &dsc.aux_prefill } else { &dsc.aux_verify };
        df.materialize_ctx_rows(ctx, pass, dsc, aux, rows, at, &spec_sc.dflash2_dequant)
    }

    /// Returns `true` iff speculative verification rollback is supported up to
    /// `max_rows`: either the graph has no GDN layers, or every GDN layer uses
    /// the tiled replay-capable layout and executes fully on the GPU for all
    /// packed row counts `1..=max_rows`.
    pub(crate) fn supports_spec_rollback(
        &self,
        ctx: &MetalContext,
        max_rows: usize,
    ) -> bool {
        self.gdn_shapes.is_empty()
            || (self.all_gdn_tiled_for_replay()
                && self.is_fully_gpu_for_rows(ctx, max_rows))
    }

    fn max_spec_verify_rows(&self, ctx: &MetalContext) -> usize {
        (2..=MAX_BATCH_ROWS)
            .rev()
            .find(|&r| self.supports_spec_rollback(ctx, r))
            .unwrap_or(0)
    }

    fn all_gdn_tiled_for_replay(&self) -> bool {
        for layer in &self.layers {
            for op in &layer.ops {
                if let LoadedOp::GdnBlock { gdn, .. } = op
                    && (!gdn.tiled_key_heads
                        || gdn.head_dim != qwen36::GDN_DIM
                        || gdn.conv_kernel != 4)
                {
                    return false;
                }
            }
        }
        true
    }

    fn tied_lm_head(&self) -> Result<Option<LinearWeights>> {
        if self.lm_head.is_some() {
            return Ok(None);
        }
        let h = self.spec.dims.hidden_size;
        let vocab = self.spec.dims.vocab_size;
        match &self.embed {
            EmbedTable::Affine(qw) => Ok(Some(LinearWeights::Affine(qw.clone()))),
            EmbedTable::Bf16(table) => {
                let q = QWeight::new(table.clone(), GgmlType::Bf16, h, vocab)?;
                Ok(Some(LinearWeights::Gguf(GgufLinear { parts: vec![q] })))
            }
            EmbedTable::Gguf(q) => {
                Ok(Some(LinearWeights::Gguf(GgufLinear { parts: vec![q.clone()] })))
            }
        }
    }

    fn dflash2_gate(&self) -> Option<crate::dflash2::VerifyCost> {
        let cost = if self.moe_scratch_cfg.is_some() {
            crate::dflash2::VerifyCost::DEFAULT
        } else {
            crate::dflash2::VerifyCost::DENSE
        };
        cost.gate(crate::spec::control::draft_gate_env(), self.dflash2.as_deref())
    }

    fn embed_tokens_host_if_needed(
        &self,
        tokens: &[u32],
        dst: &Tensor,
    ) -> Result<bool> {
        let h = self.spec.dims.hidden_size;
        match &self.embed {
            EmbedTable::Bf16(_) => Ok(false),
            EmbedTable::Affine(qw) if gpu_embed_affine_ok(qw) => Ok(false),
            EmbedTable::Gguf(q) if gpu_embed_gguf_ok(q) => Ok(false),
            EmbedTable::Affine(qw) => {
                embed_affine_host(qw, tokens, h, dst)?;
                Ok(true)
            }
            EmbedTable::Gguf(q) => {
                embed_gguf_host(q, tokens, h, dst)?;
                Ok(true)
            }
        }
    }

    fn encode_dflash2_embed_if_gpu(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        blk_ids: &Tensor,
        x_bf16: &Tensor,
        attn_len: usize,
    ) -> Result<()> {
        match &self.embed {
            EmbedTable::Bf16(table) => {
                elementwise::gather_rows_bf16(ctx, pass, table, blk_ids, x_bf16)?;
                pass.memory_barrier()?;
            }
            EmbedTable::Affine(qw) if gpu_embed_affine_ok(qw) => {
                quant::gather_rows_quant(ctx, pass, qw, blk_ids, x_bf16)?;
                pass.memory_barrier()?;
            }
            EmbedTable::Gguf(q) if gpu_embed_gguf_ok(q) => {
                qwen_gguf::embed_bf16(ctx, pass, q, blk_ids, x_bf16, attn_len)?;
                pass.memory_barrier()?;
            }
            EmbedTable::Affine(_) | EmbedTable::Gguf(_) => {}
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dflash2_draft(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        dst: &crate::dflash2::DFlash2State,
        dsc: &crate::dflash2::DFlash2Scratch,
        spec_sc: &GraphSpecScratch,
        base_pos: usize,
        limit: usize,
        params: &crate::kernels::sample::SamplingParams,
        rng_step: usize,
        host_embedded: bool,
    ) -> Result<()> {
        let df = self
            .dflash2
            .as_ref()
            .context("encode_dflash2_draft without DFlash2 weights")?;
        let h = self.spec.dims.hidden_size;
        let attn_len = df.config.attn_block_len(limit);
        let blk_ids = dsc.block_ids.view(0, &[attn_len])?;
        let x_bf16 = dsc.x.view(0, &[attn_len, h])?;
        if !host_embedded {
            self.encode_dflash2_embed_if_gpu(ctx, pass, &blk_ids, &x_bf16, attn_len)?;
        }
        let owned_head = self.tied_lm_head()?;
        let head = self
            .lm_head
            .as_ref()
            .or(owned_head.as_ref())
            .context("missing lm_head for DFlash2 drafting")?;
        let out_tokens = spec_sc.draft_tokens.view(0, &[limit])?;
        let out_probs = spec_sc.draft_probs.view(0, &[limit])?;
        df.encode_draft_block(
            ctx,
            pass,
            dst,
            dsc,
            head,
            true,
            &blk_ids,
            crate::kernels::Pos::host(base_pos),
            0,
            limit,
            params,
            rng_step,
            &out_tokens,
            &out_probs,
            &spec_sc.draft_dists,
            &spec_sc.dflash2_dequant,
        )
    }

    /// Projects one normed MTP hidden row (`[hidden]`, F32) through the draft
    /// LM head, using the narrow 98.6k-row view when `!wide && self.draft_narrow`
    /// and falling back to the full vocabulary otherwise.
    fn draft_head_logits<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: &mut Option<ComputePass<'a>>,
        spec_sc: &GraphSpecScratch,
        hn: &Tensor,
        wide: bool,
    ) -> Result<Tensor> {
        use crate::engine::draft_vocab::{
            DRAFT_LOW_ROWS, DRAFT_SPECIAL_FROM, QWEN38_VOCAB,
        };
        let head = self
            .draft_head
            .as_ref()
            .or_else(|| self.lm_head_qweight())
            .context("missing LM head for MTP drafting")?;
        if !wide
            && self.draft_narrow
            && head.rows == QWEN38_VOCAB
            && head.mlx.is_none()
            && (DRAFT_SPECIAL_FROM * head.row_bytes).is_multiple_of(4)
        {
            let low_bytes = DRAFT_LOW_ROWS * head.row_bytes;
            let spec_rows = QWEN38_VOCAB - DRAFT_SPECIAL_FROM;
            let spec_off = DRAFT_SPECIAL_FROM * head.row_bytes;
            let low = QWeight {
                t: head.t.view(0, &[low_bytes])?,
                ty: head.ty,
                cols: head.cols,
                rows: DRAFT_LOW_ROWS,
                row_bytes: head.row_bytes,
                layout: head.layout,
                mlx: None,
            };
            let special = QWeight {
                t: head.t.view(spec_off, &[spec_rows * head.row_bytes])?,
                ty: head.ty,
                cols: head.cols,
                rows: spec_rows,
                row_bytes: head.row_bytes,
                layout: head.layout,
                mlx: None,
            };
            let low_out = spec_sc.mtp_narrow_logits.view(0, &[DRAFT_LOW_ROWS])?;
            let spec_out =
                spec_sc.mtp_narrow_logits.view(DRAFT_SPECIAL_FROM, &[spec_rows])?;
            let p = open_pass(ctx, pass)?;
            if qwen36::gemv_q8_0_k4096_takes(head) {
                qwen36::gemv_q8_0_k4096(ctx, p, &low, hn, &low_out, 1)?;
                qwen36::gemv_q8_0_k4096(ctx, p, &special, hn, &spec_out, 1)?;
            } else {
                glm53::gemv_sets(
                    ctx,
                    p,
                    &[(&low, &low_out), (&special, &spec_out)],
                    hn,
                    1,
                )?;
            }
            p.memory_barrier()?;
            return Ok(spec_sc.mtp_narrow_logits.clone());
        }
        let vocab = self.spec.dims.vocab_size;
        let out = spec_sc.mtp_logits.view(0, &[vocab])?;
        let p = open_pass(ctx, pass)?;
        glm53::gemv(ctx, p, head, hn, &out, 1)?;
        p.memory_barrier()?;
        Ok(out)
    }

    /// Embeds `tokens` (`[m]` U32), combines them with `hin` (`[m * h]` F32)
    /// via `qwen36::mtp_cat`, and projects through `eh_proj` into `out_x`
    /// (`[m, h]` BF16).
    #[allow(clippy::too_many_arguments)]
    fn mtp_input<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: &mut Option<ComputePass<'a>>,
        exec: &ExecScratch,
        spec_sc: &GraphSpecScratch,
        w: &MtpW,
        tokens: &Tensor,
        hin: &Tensor,
        out_x: &Tensor,
        m: usize,
    ) -> Result<()> {
        let h = self.spec.dims.hidden_size;
        let e_f32 = spec_sc.mtp_e_f32.view(0, &[m * h])?;
        match &self.embed {
            EmbedTable::Gguf(q)
                if matches!(q.ty, GgmlType::Q4K | GgmlType::Q8_0) =>
            {
                let p = open_pass(ctx, pass)?;
                qwen36::embed(ctx, p, q, tokens, &e_f32, m)?;
                p.memory_barrier()?;
            }
            EmbedTable::Gguf(q) if gpu_embed_gguf_ok(q) => {
                let e_bf = spec_sc.mtp_e_bf16.view(0, &[m, h])?;
                let p = open_pass(ctx, pass)?;
                qwen_gguf::embed_bf16(ctx, p, q, tokens, &e_bf, m)?;
                p.memory_barrier()?;
                crate::kernels::dflash2::cast_bf16_to_f32(
                    ctx,
                    p,
                    &e_bf,
                    &e_f32,
                    m * h,
                )?;
                p.memory_barrier()?;
            }
            EmbedTable::Bf16(table) => {
                let e_bf = spec_sc.mtp_e_bf16.view(0, &[m, h])?;
                let p = open_pass(ctx, pass)?;
                elementwise::gather_rows_bf16(ctx, p, table, tokens, &e_bf)?;
                p.memory_barrier()?;
                crate::kernels::dflash2::cast_bf16_to_f32(
                    ctx,
                    p,
                    &e_bf,
                    &e_f32,
                    m * h,
                )?;
                p.memory_barrier()?;
            }
            EmbedTable::Affine(qw) if gpu_embed_affine_ok(qw) => {
                let e_bf = spec_sc.mtp_e_bf16.view(0, &[m, h])?;
                let p = open_pass(ctx, pass)?;
                quant::gather_rows_quant(ctx, p, qw, tokens, &e_bf)?;
                p.memory_barrier()?;
                crate::kernels::dflash2::cast_bf16_to_f32(
                    ctx,
                    p,
                    &e_bf,
                    &e_f32,
                    m * h,
                )?;
                p.memory_barrier()?;
            }
            EmbedTable::Affine(qw) => {
                flush_pass(pass)?;
                let ids = tokens.to_u32()?;
                let e_bf = spec_sc.mtp_e_bf16.view(0, &[m, h])?;
                embed_affine_host(qw, &ids[..m], h, &e_bf)?;
                let p = open_pass(ctx, pass)?;
                crate::kernels::dflash2::cast_bf16_to_f32(
                    ctx,
                    p,
                    &e_bf,
                    &e_f32,
                    m * h,
                )?;
                p.memory_barrier()?;
            }
            EmbedTable::Gguf(q) => {
                flush_pass(pass)?;
                let ids = tokens.to_u32()?;
                let e_bf = spec_sc.mtp_e_bf16.view(0, &[m, h])?;
                embed_gguf_host(q, &ids[..m], h, &e_bf)?;
                let p = open_pass(ctx, pass)?;
                crate::kernels::dflash2::cast_bf16_to_f32(
                    ctx,
                    p,
                    &e_bf,
                    &e_f32,
                    m * h,
                )?;
                p.memory_barrier()?;
            }
        }
        let cat_f32 = spec_sc.mtp_cat_f32.view(0, &[m * 2 * h])?;
        let cat_bf16 = spec_sc.mtp_cat_bf16.view(0, &[m, 2 * h])?;
        let p = open_pass(ctx, pass)?;
        qwen36::mtp_cat(
            ctx,
            p,
            &e_f32,
            hin,
            &w.enorm,
            &w.hnorm,
            &cat_f32,
            m,
            h,
            w.rms_eps,
        )?;
        p.memory_barrier()?;
        elementwise::cast_f32_to_bf16(ctx, p, &cat_f32, &cat_bf16)?;
        p.memory_barrier()?;
        dispatch_linear_pass(
            ctx,
            pass,
            &w.eh_proj,
            &cat_bf16,
            out_x,
            m,
            &exec.dequant_scratch,
            &exec.f32_gemm_scratch,
        )
    }

    /// Runs the companion MTP block (`w.layer`) over `m` tokens starting at
    /// `pos0` against `ms.k` / `ms.v`, writing `keep` normed hidden rows into
    /// `hn_out[0..keep * h]` (F32).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_mtp_hidden_into<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: &mut Option<ComputePass<'a>>,
        ms: &GenericMtpState,
        exec: &ExecScratch,
        spec_sc: &GraphSpecScratch,
        tokens: &Tensor,
        hin: &Tensor,
        pos0: usize,
        m: usize,
        keep: usize,
        hn_out: &Tensor,
    ) -> Result<()> {
        let w = self.mtp.as_ref().context("no MTP head loaded")?;
        let h = self.spec.dims.hidden_size;
        ensure!(
            keep <= m.min(spec_sc.verify_rows),
            "{keep} hiddens of {m} MTP pairs"
        );
        ensure!((1..=exec.max_m).contains(&m), "MTP over {m} pairs");
        ensure!(pos0 + m <= ms.capacity(), "MTP rows past the state's capacity");
        let mut pool = exec.acts.state();
        let x_in = pool.alloc_out("mtp_x", h, m, &[])?;
        self.mtp_input(ctx, pass, exec, spec_sc, w, tokens, hin, &x_in, m)?;
        if keep == 0 {
            // Only the KV cache rows are observable when `keep == 0`
            // (prompt catch-up and non-drafting pending updates): skip Q,
            // SDPA, attention output projection, FFN, and head_norm.
            let xn = pool.alloc_out("mtp_xn", h, m, &["mtp_x"])?;
            let p = open_pass(ctx, pass)?;
            norm::rmsnorm_bf16(ctx, p, &x_in, &w.attn_norm, &xn, w.rms_eps, 0.0)?;
            p.memory_barrier()?;
            let kv_w = w.kv_heads * w.head_dim;
            let k_out = pool.alloc_out("mtp_k", kv_w, m, &["mtp_xn"])?;
            let v_out = pool.alloc_out("mtp_v", kv_w, m, &["mtp_xn"])?;
            dispatch_fused_linear_pass(
                ctx,
                pass,
                None,
                &w.kv_weight,
                &xn,
                &[k_out, v_out.clone()],
                2 * kv_w,
                m,
                exec,
            )?;
            let k_in = pool.get("mtp_k", m)?.view(0, &[m * w.kv_heads, w.head_dim])?;
            let k_normed = pool
                .alloc_out("mtp_k", kv_w, m, &["mtp_k"])?
                .view(0, &[m * w.kv_heads, w.head_dim])?;
            let p = open_pass(ctx, pass)?;
            norm::rmsnorm_bf16(ctx, p, &k_in, &w.k_norm, &k_normed, w.rms_eps, 0.0)?;
            p.memory_barrier()?;
            let k_rope = k_normed.view(0, &[m, w.kv_heads, w.head_dim])?;
            attention::rope_neox(
                ctx,
                p,
                &k_rope,
                w.kv_heads,
                w.rope_dim,
                pos0,
                w.rope_theta,
                Rope::Delta(0),
            )?;
            p.memory_barrier()?;
            let v_sc = v_out.view(0, &[m, w.kv_heads, w.head_dim])?;
            attention::scatter_kv(ctx, p, &ms.k, &k_rope, pos0)?;
            attention::scatter_kv(ctx, p, &ms.v, &v_sc, pos0)?;
            p.level_barrier(&[&ms.k.values, &ms.v.values])?;
            return Ok(());
        }
        let hn_bf = spec_sc.mtp_hn_bf16.view(0, &[keep, h])?;
        let mut head_norm_done = false;
        let mut op_idx = 0usize;
        while op_idx < w.layer.ops.len() {
            if op_idx + 2 < w.layer.ops.len()
                && let (
                    LoadedOp::SplitQGate {
                        input: qg_name,
                        q: sq_q,
                        gate: sq_gate,
                        num_q_heads: sq_nq,
                        head_dim: sq_hd,
                    },
                    LoadedOp::QkNorm {
                        q: qn_q,
                        k: qn_k,
                        q_weight,
                        k_weight,
                        head_dim: qn_hd,
                        num_q_heads: qn_nq,
                        num_kv_heads: qn_nkv,
                        eps,
                        w_bias,
                    },
                    LoadedOp::Rope {
                        q: rp_q,
                        k: rp_k,
                        head_dim: rp_hd,
                        num_q_heads: rp_nq,
                        num_kv_heads: rp_nkv,
                        rot,
                    },
                ) = (
                    &w.layer.ops[op_idx],
                    &w.layer.ops[op_idx + 1],
                    &w.layer.ops[op_idx + 2],
                )
                && sq_q == qn_q
                && qn_q == rp_q
                && qn_k == rp_k
                && sq_q != qn_k
                && sq_gate != qn_k
                && sq_q != sq_gate
                && qg_name != qn_k
                && qg_name != sq_q
                && qg_name != sq_gate
                && sq_nq == qn_nq
                && qn_nq == rp_nq
                && qn_nkv == rp_nkv
                && *sq_hd == qwen36::HEAD_DIM
                && *qn_hd == qwen36::HEAD_DIM
                && *rp_hd == qwen36::HEAD_DIM
                && !self.spec.rope.traditional
                && *rot > 0
                && *rot <= qwen36::HEAD_DIM
                && rot.is_multiple_of(64)
                && q_weight.dtype() == DType::BF16
                && k_weight.dtype() == DType::BF16
            {
                let q_stride = sq_nq * sq_hd;
                let kv_stride = qn_nkv * qn_hd;
                let qg_t = pool
                    .get(qg_name, m)?
                    .view(0, &[m, *sq_nq, 2 * *sq_hd])?;
                let k_in_t =
                    pool.get(qn_k, m)?.view(0, &[m, *qn_nkv, *qn_hd])?;
                let q_out_t = pool
                    .alloc_out(sq_q, q_stride, m, &[qg_name, qn_k])?
                    .view(0, &[m, *sq_nq, *sq_hd])?;
                let gate_out_t = pool
                    .alloc_out(sq_gate, q_stride, m, &[qg_name, qn_k, sq_q])?
                    .view(0, &[m, *sq_nq, *sq_hd])?;
                let k_out_t = pool
                    .alloc_out(
                        qn_k,
                        kv_stride,
                        m,
                        &[qg_name, qn_k, sq_q, sq_gate],
                    )?
                    .view(0, &[m, *qn_nkv, *qn_hd])?;
                let p = open_pass(ctx, pass)?;
                qwen36::attn_prep_bf16(
                    ctx,
                    p,
                    &qg_t,
                    &k_in_t,
                    q_weight,
                    k_weight,
                    &q_out_t,
                    &k_out_t,
                    &gate_out_t,
                    m,
                    *sq_nq,
                    *qn_nkv,
                    pos0,
                    *rot,
                    w.rope_theta,
                    *eps,
                    *w_bias,
                )?;
                p.memory_barrier()?;
                op_idx += 3;
                continue;
            }
            match &w.layer.ops[op_idx] {
                LoadedOp::RmsNorm { input, output, weight, eps, w_bias } => {
                    let inp = pool.get(input, m)?;
                    let width = inp.shape()[1];
                    let out = pool.alloc_out(output, width, m, &[input])?;
                    let p = open_pass(ctx, pass)?;
                    norm::rmsnorm_bf16(ctx, p, &inp, weight, &out, *eps, *w_bias)?;
                    p.memory_barrier()?;
                }
                LoadedOp::Linear { input, output, weight, bias } => {
                    let inp = pool.get(input, m)?;
                    let out_f = weight.out_features();
                    let out = pool.alloc_out(output, out_f, m, &[input])?;
                    dispatch_linear_pass(
                        ctx,
                        pass,
                        weight,
                        &inp,
                        &out,
                        m,
                        &exec.dequant_scratch,
                        &exec.f32_gemm_scratch,
                    )?;
                    ensure!(
                        bias.is_none(),
                        "companion MTP linear op does not support bias"
                    );
                }
                LoadedOp::FusedLinear { input, outputs, weight, total_out } => {
                    let inp = pool.get(input, m)?;
                    let mut out_tensors = Vec::with_capacity(outputs.len());
                    for (out_name, out_f) in outputs {
                        out_tensors.push(pool.alloc_out(
                            out_name,
                            *out_f,
                            m,
                            &[input],
                        )?);
                    }
                    dispatch_fused_linear_pass(
                        ctx,
                        pass,
                        None,
                        weight,
                        &inp,
                        &out_tensors,
                        *total_out,
                        m,
                        exec,
                    )?;
                }
                LoadedOp::SplitQGate { input, q, gate, num_q_heads, head_dim } => {
                    let inp_v = pool
                        .get(input, m)?
                        .view(0, &[m * num_q_heads, 2 * head_dim])?;
                    let width = num_q_heads * head_dim;
                    let q_v = pool
                        .alloc_out(q, width, m, &[input])?
                        .view(0, &[m * num_q_heads, *head_dim])?;
                    let gate_v = pool
                        .alloc_out(gate, width, m, &[input, q])?
                        .view(0, &[m * num_q_heads, *head_dim])?;
                    let p = open_pass(ctx, pass)?;
                    attention::split_q_gate(ctx, p, &inp_v, &q_v, &gate_v)?;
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
                    let q_in =
                        pool.get(q, m)?.view(0, &[m * num_q_heads, *head_dim])?;
                    let q_out = pool
                        .alloc_out(q, num_q_heads * head_dim, m, &[q])?
                        .view(0, &[m * num_q_heads, *head_dim])?;
                    let k_in =
                        pool.get(k, m)?.view(0, &[m * num_kv_heads, *head_dim])?;
                    let k_out = pool
                        .alloc_out(k, num_kv_heads * head_dim, m, &[k])?
                        .view(0, &[m * num_kv_heads, *head_dim])?;
                    let p = open_pass(ctx, pass)?;
                    norm::rmsnorm_bf16(
                        ctx, p, &q_in, q_weight, &q_out, *eps, *w_bias,
                    )?;
                    norm::rmsnorm_bf16(
                        ctx, p, &k_in, k_weight, &k_out, *eps, *w_bias,
                    )?;
                    p.memory_barrier()?;
                }
                LoadedOp::Rope { q, k, head_dim, num_q_heads, num_kv_heads, rot } => {
                    let q_v = pool
                        .get(q, m)?
                        .view(0, &[m, *num_q_heads, *head_dim])?;
                    let k_v = pool
                        .get(k, m)?
                        .view(0, &[m, *num_kv_heads, *head_dim])?;
                    let p = open_pass(ctx, pass)?;
                    attention::rope_neox(
                        ctx,
                        p,
                        &q_v,
                        *num_q_heads,
                        *rot,
                        pos0,
                        w.rope_theta,
                        Rope::Delta(0),
                    )?;
                    attention::rope_neox(
                        ctx,
                        p,
                        &k_v,
                        *num_kv_heads,
                        *rot,
                        pos0,
                        w.rope_theta,
                        Rope::Delta(0),
                    )?;
                    p.memory_barrier()?;
                }
                LoadedOp::GqaAttention {
                    q,
                    k,
                    v,
                    output,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    scale,
                    gate,
                    ..
                } => {
                    let q_t = pool.get(q, m)?;
                    let k_t = pool.get(k, m)?;
                    let v_t = pool.get(v, m)?;
                    let gate_t = match gate.as_deref() {
                        Some(gn) => Some((gn, pool.get(gn, m)?)),
                        None => None,
                    };
                    let q_stride = num_q_heads * head_dim;
                    let out_t = match gate.as_deref() {
                        Some(gn) => {
                            pool.alloc_out(output, q_stride, m, &[q, k, v, gn])?
                        }
                        None => pool.alloc_out(output, q_stride, m, &[q, k, v])?,
                    };
                    let p = open_pass(ctx, pass)?;
                    let k_v = k_t.view(0, &[m, *num_kv_heads, *head_dim])?;
                    let v_v = v_t.view(0, &[m, *num_kv_heads, *head_dim])?;
                    attention::scatter_kv(ctx, p, &ms.k, &k_v, pos0)?;
                    attention::scatter_kv(ctx, p, &ms.v, &v_v, pos0)?;
                    p.level_barrier(&[&ms.k.values, &ms.v.values])?;
                    let q_v = q_t.view(0, &[m, *num_q_heads, *head_dim])?;
                    let out_v = out_t.view(0, &[m, *num_q_heads, *head_dim])?;
                    let mut gate_fused = false;
                    if m <= MAX_BATCH_ROWS {
                        if let Some((_, ref g_t)) = gate_t {
                            let g_m = g_t.view(0, &[m, *num_q_heads, *head_dim])?;
                            attention::sdpa_decode_split64_bf16_gated_rows(
                                ctx,
                                p,
                                &q_v,
                                |r| Ok(((&ms.k).into(), (&ms.v).into(), pos0 + r + 1)),
                                &g_m,
                                &out_v,
                                &exec.attn_gated_scratch,
                                exec.attn_gated_scratch_per_slot,
                                *scale,
                                &exec.split_partials,
                                exec.split_partials_per_slot,
                                &exec.split_stats,
                                exec.split_stats_per_slot,
                            )?;
                            gate_fused = true;
                        } else {
                            for r in 0..m {
                                let q_r =
                                    q_v.view(r * q_stride, &[*num_q_heads, *head_dim])?;
                                let o_r = out_v
                                    .view(r * q_stride, &[*num_q_heads, *head_dim])?;
                                let sp = exec.split_partials.view(
                                    r * exec.split_partials_per_slot,
                                    &[exec.split_partials_per_slot],
                                )?;
                                let ss = exec.split_stats.view(
                                    r * exec.split_stats_per_slot,
                                    &[exec.split_stats_per_slot],
                                )?;
                                attention::sdpa_decode_split64(
                                    ctx,
                                    p,
                                    &q_r,
                                    &ms.k,
                                    &ms.v,
                                    &o_r,
                                    pos0 + r + 1,
                                    *scale,
                                    (&sp, &ss),
                                )?;
                            }
                        }
                    } else if *head_dim == 256 && *num_q_heads / *num_kv_heads <= 8 {
                        attention::sdpa_prefill(
                            ctx,
                            p,
                            &q_v,
                            &ms.k.values,
                            &ms.v.values,
                            &out_v,
                            pos0,
                            *scale,
                        )?;
                    } else {
                        for t in 0..m {
                            let q_row =
                                q_v.view(t * q_stride, &[*num_q_heads, *head_dim])?;
                            let o_row =
                                out_v.view(t * q_stride, &[*num_q_heads, *head_dim])?;
                            attention::sdpa_decode(
                                ctx,
                                p,
                                &q_row,
                                &ms.k,
                                &ms.v,
                                &o_row,
                                pos0 + t + 1,
                                *scale,
                                Some((&exec.split_partials, &exec.split_stats)),
                            )?;
                            if pos0 + t + 1 > attention::SDPA_SPLIT {
                                p.level_barrier(&[
                                    &exec.split_partials,
                                    &exec.split_stats,
                                ])?;
                            }
                        }
                    }
                    p.memory_barrier()?;
                    if !gate_fused && let Some((gate_name, g_t)) = gate_t {
                        let gated = pool.alloc_out(
                            output,
                            q_stride,
                            m,
                            &[output, gate_name],
                        )?;
                        let o_flat = out_t.view(0, &[m, q_stride])?;
                        let p = open_pass(ctx, pass)?;
                        elementwise::sigmoid_mul_bf16(ctx, p, &g_t, &o_flat, &gated)?;
                        p.memory_barrier()?;
                    }
                }
                LoadedOp::SiluMul { gate, up, output } => {
                    let g = pool.get(gate, m)?;
                    let u = pool.get(up, m)?;
                    let width = g.shape()[1];
                    let out = pool.alloc_out(output, width, m, &[gate, up])?;
                    let p = open_pass(ctx, pass)?;
                    elementwise::silu_mul_bf16(ctx, p, &g, &u, &out)?;
                    p.memory_barrier()?;
                }
                LoadedOp::Add { a, b, output } => {
                    let mut fused_handled = false;
                    if a != b && (output == a || output == b) {
                        let (x_name, addend_name) =
                            if output == a { (a, b) } else { (b, a) };
                        if let Some(LoadedOp::RmsNorm {
                            input: norm_in,
                            output: norm_out,
                            weight,
                            eps,
                            w_bias,
                        }) = w.layer.ops.get(op_idx + 1)
                            && norm_in == x_name
                            && norm_out != x_name
                            && norm_out != addend_name
                        {
                            let x_t = pool.get(x_name, m)?;
                            let add_t = pool.get(addend_name, m)?;
                            let width = x_t.shape()[1];
                            if width == add_t.shape()[1]
                                && !same_binding(&x_t, &add_t)
                                && x_t.dtype() == DType::BF16
                                && add_t.dtype() == DType::BF16
                                && weight.dtype() == DType::BF16
                                && weight.numel() == width
                            {
                                let out_t = pool.alloc_out(
                                    norm_out,
                                    width,
                                    m,
                                    &[x_name, addend_name],
                                )?;
                                ensure!(
                                    !same_binding(&out_t, &x_t)
                                        && !same_binding(&out_t, &add_t),
                                    "MTP add_rmsnorm_bf16 output aliases an input"
                                );
                                let p = open_pass(ctx, pass)?;
                                norm::add_rmsnorm_bf16(
                                    ctx, p, &x_t, &add_t, weight, &out_t, *eps,
                                    *w_bias,
                                )?;
                                p.memory_barrier()?;
                                op_idx += 2;
                                fused_handled = true;
                            }
                        } else if op_idx + 1 == w.layer.ops.len()
                            && output == "mtp_x"
                        {
                            let x_t = pool.get(x_name, m)?;
                            let add_t = pool.get(addend_name, m)?;
                            let width = x_t.shape()[1];
                            if width == h
                                && add_t.shape()[1] == h
                                && x_t.dtype() == DType::BF16
                                && add_t.dtype() == DType::BF16
                                && w.head_norm.dtype() == DType::BF16
                                && w.head_norm.numel() == h
                            {
                                let row_off = (m - keep) * h;
                                let x_tail = x_t.view(row_off, &[keep, h])?;
                                let add_tail = add_t.view(row_off, &[keep, h])?;
                                if !same_binding(&x_tail, &add_tail)
                                    && !same_binding(&hn_bf, &x_tail)
                                    && !same_binding(&hn_bf, &add_tail)
                                {
                                    // `x_tail` is dead after this op, so fuse
                                    // the final residual add directly into `head_norm`.
                                    let p = open_pass(ctx, pass)?;
                                    norm::add_rmsnorm_bf16(
                                        ctx,
                                        p,
                                        &x_tail,
                                        &add_tail,
                                        &w.head_norm,
                                        &hn_bf,
                                        w.rms_eps,
                                        0.0,
                                    )?;
                                    p.memory_barrier()?;
                                    head_norm_done = true;
                                    op_idx += 1;
                                    fused_handled = true;
                                }
                            }
                        }
                    }
                    if fused_handled {
                        continue;
                    }
                    let ta = pool.get(a, m)?;
                    let tb = pool.get(b, m)?;
                    let width = ta.shape()[1];
                    let out = pool.alloc_out(output, width, m, &[a, b])?;
                    let p = open_pass(ctx, pass)?;
                    elementwise::add_bf16(ctx, p, &ta, &tb, &out)?;
                    p.memory_barrier()?;
                }
                LoadedOp::MoeBlock { input, output, moe: m_cfg } => {
                    let inp = pool.get(input, m)?;
                    let out = pool.alloc_out(output, h, m, &[input])?;
                    run_moe_block(
                        ctx,
                        pass,
                        m_cfg,
                        &inp,
                        &out,
                        m,
                        h,
                        &exec.dequant_scratch,
                        &exec.f32_gemm_scratch,
                        exec.moe.as_ref().context("MoE scratch missing")?,
                    )?;
                }
                _ => bail!("unsupported op inside companion MTP layer"),
            }
            op_idx += 1;
        }
        let hn_dst = hn_out.view(0, &[keep * h])?;
        let p = open_pass(ctx, pass)?;
        if !head_norm_done {
            let x_final = pool.get("mtp_x", m)?;
            let x_tail = x_final.view((m - keep) * h, &[keep, h])?;
            norm::rmsnorm_bf16(
                ctx,
                p,
                &x_tail,
                &w.head_norm,
                &hn_bf,
                w.rms_eps,
                0.0,
            )?;
            p.memory_barrier()?;
        }
        crate::kernels::dflash2::cast_bf16_to_f32(
            ctx,
            p,
            &hn_bf,
            &hn_dst,
            keep * h,
        )?;
        p.memory_barrier()
    }

    /// Chains `limit` MTP proposals inside a single command buffer, starting
    /// from the already-computed normed MTP hidden row `spec_sc.mtp_hn[row0]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_mtp_chain<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: &mut Option<ComputePass<'a>>,
        ms: &GenericMtpState,
        exec: &ExecScratch,
        spec_sc: &GraphSpecScratch,
        sampler: &crate::kernels::sample::SamplerScratch,
        row0: usize,
        next_pos: usize,
        limit: usize,
        wide: bool,
        params: &crate::kernels::sample::SamplingParams,
        step0: usize,
    ) -> Result<()> {
        if limit == 0 {
            return Ok(());
        }
        let max_chain = MTP_MAX_DRAFTS.min(spec_sc.verify_rows.saturating_sub(1));
        ensure!(limit <= max_chain, "MTP chain of {limit} exceeds {max_chain}");
        let h = self.spec.dims.hidden_size;
        let head_params = crate::kernels::sample::draft_params(params);
        for i in 0..limit {
            let hn = if i == 0 {
                spec_sc.mtp_hn.view(row0 * h, &[h])?
            } else {
                spec_sc.mtp_hn_step.clone()
            };
            let logits = self.draft_head_logits(ctx, pass, spec_sc, &hn, wide)?;
            let out = spec_sc.mtp_io.view(1 + i, &[1])?;
            let prob = spec_sc.mtp_prob.view(i, &[1])?;
            let dist = spec_sc.draft_dists.slot(i)?;
            let p = open_pass(ctx, pass)?;
            crate::kernels::sample::sample_draft_prob_f32(
                ctx,
                p,
                &logits,
                sampler,
                &head_params,
                crate::kernels::sample::draft_step(step0 + i),
                &out,
                &dist,
                &prob,
                &spec_sc.mtp_draft_argmax_sums,
            )?;
            p.memory_barrier()?;
            if i + 1 < limit {
                self.encode_mtp_hidden_into(
                    ctx,
                    pass,
                    ms,
                    exec,
                    spec_sc,
                    &out,
                    &hn,
                    next_pos + i,
                    1,
                    1,
                    &spec_sc.mtp_hn_step,
                )?;
            }
        }
        Ok(())
    }

    /// For a prompt run with the MTP head: `spec_sc.mtp_hidden_norm_bf16`
    /// already holds the `m` normed trunk hidden rows (and `spec_sc.mtp_hbuf[0..h]`
    /// holds the session's `pending_h`). Casts rows `0..m` into `mtp_hbuf[h..]`
    /// and runs the MTP block over `(tokens[0..m], mtp_hbuf[0..m])` at `pos0..`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_mtp_prompt<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: &mut Option<ComputePass<'a>>,
        ms: &GenericMtpState,
        exec: &ExecScratch,
        spec_sc: &GraphSpecScratch,
        tokens: &Tensor,
        pos0: usize,
        m: usize,
    ) -> Result<()> {
        let h = self.spec.dims.hidden_size;
        let norm_bf = spec_sc.mtp_hidden_norm_bf16.view(0, &[m * h])?;
        let norm_dst = spec_sc.mtp_hbuf.view(h, &[m * h])?;
        let p = open_pass(ctx, pass)?;
        crate::kernels::dflash2::cast_bf16_to_f32(
            ctx,
            p,
            &norm_bf,
            &norm_dst,
            m * h,
        )?;
        // No barrier here: `mtp_input`'s embedding gather does not read
        // `mtp_hbuf`, and the barrier after `embed` orders both before `mtp_cat`.
        let hin = spec_sc.mtp_hbuf.view(0, &[m * h])?;
        self.encode_mtp_hidden_into(
            ctx,
            pass,
            ms,
            exec,
            spec_sc,
            tokens,
            &hin,
            pos0,
            m,
            0,
            &spec_sc.mtp_hn,
        )
    }

    /// Batched MTP prefix update for packed multi-session decode/verify passes:
    /// computes only the MTP K/V projections (+ QK norm and RoPE on K), scatters
    /// each session's rows into its `GenericMtpState` KV cache, and updates
    /// single-row `pending_h`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_mtp_sessions<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: &mut Option<ComputePass<'a>>,
        runs: &[SessionRun<'_>],
        mtp_states: &[Option<&GenericMtpState>],
        exec: &ExecScratch,
        spec_sc: &GraphSpecScratch,
        ids: &Tensor,
    ) -> Result<()> {
        let Some(w) = self.mtp.as_ref() else {
            return Ok(());
        };
        ensure!(runs.len() == mtp_states.len(), "MTP session slice length mismatch");
        let h = self.spec.dims.hidden_size;
        let m: usize = runs.iter().map(|r| r.len).sum();
        if m == 0 {
            return Ok(());
        }
        let mut off = 0usize;
        for (run, ms_opt) in runs.iter().zip(mtp_states.iter()) {
            let ms = ms_opt.as_ref().context("missing MTP state in batch")?;
            let start = off * h;
            let p = open_pass(ctx, pass)?;
            elementwise::copy_words(
                ctx,
                p,
                &ms.pending_h,
                &spec_sc.mtp_hbuf.view(start, &[h])?,
            )?;
            if run.len > 1 {
                let width = (run.len - 1) * h;
                let src_bf =
                    spec_sc.mtp_hidden_norm_bf16.view(start, &[width])?;
                let dst_f = spec_sc.mtp_hbuf.view(start + h, &[width])?;
                crate::kernels::dflash2::cast_bf16_to_f32(
                    ctx, p, &src_bf, &dst_f, width,
                )?;
            }
            off += run.len;
        }
        let mut pool = exec.acts.state();
        let x_in = pool.alloc_out("mtp_x", h, m, &[])?;
        let hin = spec_sc.mtp_hbuf.view(0, &[m * h])?;
        // No barrier before `mtp_input`: `embed` does not read `mtp_hbuf`,
        // and the barrier after `embed` orders both before `mtp_cat`.
        self.mtp_input(ctx, pass, exec, spec_sc, w, ids, &hin, &x_in, m)?;
        let xn = pool.alloc_out("mtp_xn", h, m, &["mtp_x"])?;
        let p = open_pass(ctx, pass)?;
        norm::rmsnorm_bf16(ctx, p, &x_in, &w.attn_norm, &xn, w.rms_eps, 0.0)?;
        p.memory_barrier()?;
        let kv_w = w.kv_heads * w.head_dim;
        let k_out = pool.alloc_out("mtp_k", kv_w, m, &["mtp_xn"])?;
        let v_out = pool.alloc_out("mtp_v", kv_w, m, &["mtp_xn"])?;
        dispatch_fused_linear_pass(
            ctx,
            pass,
            None,
            &w.kv_weight,
            &xn,
            &[k_out.clone(), v_out.clone()],
            2 * kv_w,
            m,
            exec,
        )?;
        let k_in = k_out.view(0, &[m * w.kv_heads, w.head_dim])?;
        let k_normed = pool
            .alloc_out("mtp_k", kv_w, m, &["mtp_k"])?
            .view(0, &[m * w.kv_heads, w.head_dim])?;
        let p = open_pass(ctx, pass)?;
        norm::rmsnorm_bf16(ctx, p, &k_in, &w.k_norm, &k_normed, w.rms_eps, 0.0)?;
        p.memory_barrier()?;
        // Stage 1: RoPE on every session that will append new KV rows.
        let mut run_off = 0usize;
        let mut any_kv = false;
        let p = open_pass(ctx, pass)?;
        for (run, ms_opt) in runs.iter().zip(mtp_states.iter()) {
            let ms = ms_opt.as_ref().context("missing MTP state in batch")?;
            let skip = usize::from(ms.pos > run.pos);
            if run.len > skip {
                let k_view =
                    k_normed.view(run_off * kv_w, &[run.len, w.kv_heads, w.head_dim])?;
                attention::rope_neox(
                    ctx,
                    p,
                    &k_view,
                    w.kv_heads,
                    w.rope_dim,
                    run.pos,
                    w.rope_theta,
                    Rope::Delta(0),
                )?;
                any_kv = true;
            }
            run_off += run.len;
        }
        if any_kv {
            p.memory_barrier()?;
        }
        // Stage 2: Scatter K/V rows for every session with new rows.
        let mut run_off = 0usize;
        let mut barriers: Vec<&Tensor> = Vec::with_capacity(runs.len() * 2);
        for (run, ms_opt) in runs.iter().zip(mtp_states.iter()) {
            let ms = ms_opt.as_ref().context("missing MTP state in batch")?;
            let skip = usize::from(ms.pos > run.pos);
            if run.len > skip {
                let k_sc = k_normed.view(
                    (run_off + skip) * kv_w,
                    &[run.len - skip, w.kv_heads, w.head_dim],
                )?;
                let v_sc = v_out.view(
                    (run_off + skip) * kv_w,
                    &[run.len - skip, w.kv_heads, w.head_dim],
                )?;
                attention::scatter_kv(ctx, p, &ms.k, &k_sc, run.pos + skip)?;
                attention::scatter_kv(ctx, p, &ms.v, &v_sc, run.pos + skip)?;
                barriers.push(&ms.k.values);
                barriers.push(&ms.v.values);
            }
            run_off += run.len;
        }
        if !barriers.is_empty() {
            p.level_barrier(&barriers)?;
        }
        // Stage 3: Update pending_h for every single-row decode session.
        let mut run_off = 0usize;
        let mut any_pending = false;
        for (run, ms_opt) in runs.iter().zip(mtp_states.iter()) {
            let ms = ms_opt.as_ref().context("missing MTP state in batch")?;
            if run.len == 1 {
                let src_bf = spec_sc
                    .mtp_hidden_norm_bf16
                    .view(run_off * h, &[h])?;
                crate::kernels::dflash2::cast_bf16_to_f32(
                    ctx,
                    p,
                    &src_bf,
                    &ms.pending_h,
                    h,
                )?;
                any_pending = true;
            }
            run_off += run.len;
        }
        if any_pending {
            p.memory_barrier()?;
        }
        Ok(())
    }

    /// Runs trunk prefill and companion MTP catch-up over `tokens` in chunks
    /// up to `exec.max_m()`, updating `state`, `spec_state.mtp`, and
    /// `spec_state.draft_vocab`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_mtp(
        &self,
        ctx: &MetalContext,
        state: &mut UnifiedState,
        exec: &ExecScratch,
        logits_buf: &Tensor,
        spec_state: &mut GraphSpecState,
        spec_sc: &mut GraphSpecScratch,
        tokens: &[u32],
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        let h = self.spec.dims.hidden_size;
        let has_mtp = self.mtp.is_some() && spec_state.mtp.is_some();
        let has_df2 = self.dflash2.is_some()
            && spec_state.dflash2.is_some()
            && spec_sc.dflash2.is_some();
        let step_cap = exec.max_m().max(1);
        let mut fed = 0usize;
        while fed < tokens.len() {
            if fed > 0 && stop() {
                break;
            }
            let chunk_len = (tokens.len() - fed).min(step_cap);
            let chunk = &tokens[fed..fed + chunk_len];
            let pos0 = state.pos();
            spec_state.note_input(pos0, chunk);
            if has_mtp {
                spec_state.ensure_capacity(ctx, self, pos0 + chunk_len, pos0)?;
                let m = spec_state.mtp.as_ref().context("missing MTP state")?;
                spec_sc
                    .mtp_hbuf
                    .view(0, &[h])?
                    .write_bytes(m.pending_h.contents())?;
                spec_sc
                    .mtp_tokens_buf
                    .view(0, &[chunk_len])?
                    .write_bytes(bytemuck::cast_slice(chunk))?;
            }
            let df_aux = spec_sc
                .dflash2
                .as_ref()
                .map(|dsc| (&dsc.aux_prefill, 0usize, chunk_len));
            let mtp_hidden_out =
                has_mtp.then_some(&spec_sc.mtp_hidden_norm_bf16);
            let mut pass = None;
            let run = SessionRun { state: &*state, pos: pos0, len: chunk_len };
            self.forward_layout_pass_inner(
                ctx,
                &mut pass,
                None,
                &[run],
                exec,
                None,
                Some(chunk),
                logits_buf,
                LogitsMode::None,
                None,
                df_aux,
                None,
                mtp_hidden_out,
            )?;
            if has_df2 {
                let p = open_pass(ctx, &mut pass)?;
                self.materialize_dflash2_prefill(
                    ctx, p, spec_state, spec_sc, pos0, chunk_len,
                )?;
            }
            if has_mtp {
                let tok_v = spec_sc.mtp_tokens_buf.view(0, &[chunk_len])?;
                let ms = spec_state.mtp.as_ref().context("missing MTP state")?;
                self.encode_mtp_prompt(
                    ctx, &mut pass, ms, exec, spec_sc, &tok_v, pos0, chunk_len,
                )?;
            }
            if let Some(p) = pass.take() {
                p.commit_wait()?;
            }
            if let Some(ms) = &mut spec_state.mtp {
                let last_bf = spec_sc
                    .mtp_hidden_norm_bf16
                    .view((chunk_len - 1) * h, &[h])?;
                let last_f32: Vec<f32> = bytemuck::cast_slice::<u8, bf16>(
                    last_bf.contents(),
                )
                .iter()
                .map(|v| v.to_f32())
                .collect();
                ms.pending_h.write_bytes(bytemuck::cast_slice(&last_f32))?;
                ms.pos = pos0 + chunk_len;
            }
            state.advance(chunk_len);
            fed += chunk_len;
        }
        if let Some(h) = &mut spec_state.hybrid {
            h.reset_for_generation();
        }
        Ok(fed)
    }

    fn collect_mtp_proposals(
        &self,
        spec_state: &mut GraphSpecState,
        spec_sc: &GraphSpecScratch,
        limit: usize,
        params: &crate::kernels::sample::SamplingParams,
    ) -> Result<Vec<u32>> {
        crate::engine::proposals::Proposals::after_anchor(
            &spec_sc.mtp_io,
            &spec_sc.mtp_prob,
        )
        .stage_chain(limit, &mut spec_state.last_drafts, |ids, probs| {
            if crate::kernels::sample::samples(params) {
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
        spec_state: &mut GraphSpecState,
        spec_sc: &GraphSpecScratch,
        limit: usize,
    ) -> Result<Vec<u32>> {
        crate::dflash2::Proposals::new(&spec_sc.draft_tokens, &spec_sc.draft_probs)
            .stage(limit, self.dflash2_gate(), &mut spec_state.last_drafts)
    }

    /// Runs an initial draft block from anchor token `first` at `pos`,
    /// supporting DFlash2, companion MTP, and hybrid DFlash2+MTP switching.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_initial_with_exec(
        &self,
        ctx: &MetalContext,
        exec: &ExecScratch,
        sampler: &crate::kernels::sample::SamplerScratch,
        spec_state: &mut GraphSpecState,
        spec_sc: &mut GraphSpecScratch,
        pos: usize,
        max_capacity: usize,
        first: u32,
        drafts: usize,
        params: &crate::kernels::sample::SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        self.draft_initial_inner(
            ctx,
            Some(exec),
            Some(sampler),
            spec_state,
            spec_sc,
            pos,
            max_capacity,
            first,
            drafts,
            params,
            step0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_initial_inner(
        &self,
        ctx: &MetalContext,
        exec: Option<&ExecScratch>,
        sampler: Option<&crate::kernels::sample::SamplerScratch>,
        spec_state: &mut GraphSpecState,
        spec_sc: &mut GraphSpecScratch,
        pos: usize,
        max_capacity: usize,
        first: u32,
        drafts: usize,
        params: &crate::kernels::sample::SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        let vocab = self.spec.dims.vocab_size;
        ensure!((first as usize) < vocab, "token id {first} out of vocab {vocab}");
        spec_sc.copy_drafts.clear();
        if !self.has_drafter() {
            spec_state.last_drafts.clear();
            return Ok(Vec::new());
        }
        let use_df2 = spec_state.use_dflash2();
        spec_state.last_draft_dflash2 = use_df2;
        let room = max_capacity.saturating_sub(pos + 2);
        let cap = if use_df2 {
            self.max_drafts()
        } else {
            self.max_drafts().min(MTP_MAX_DRAFTS)
        };
        let limit = drafts.min(cap).min(room);
        if limit == 0 {
            spec_state.last_drafts.clear();
            return Ok(Vec::new());
        }
        let need_cap = (pos + 1 + limit).max(pos + 3).min(max_capacity);
        spec_state.ensure_capacity(ctx, self, need_cap, pos)?;
        spec_state.draft_vocab.note(pos, &[first]);
        let wide = spec_state.draft_vocab.wide(pos + 1);
        if use_df2 {
            let df = self.dflash2.as_ref().context("missing DFlash2 weights")?;
            let dst =
                spec_state.dflash2.as_ref().context("missing DFlash2 state")?;
            let dsc =
                spec_sc.dflash2.as_ref().context("missing DFlash2 scratch")?;
            let attn_len = df.config.attn_block_len(limit);
            let mut block_ids = vec![df.config.mask_token_id; attn_len];
            block_ids[0] = first;
            dsc.block_ids
                .view(0, &[attn_len])?
                .write_bytes(bytemuck::cast_slice(&block_ids))?;
            let h = self.spec.dims.hidden_size;
            let x_bf16 = dsc.x.view(0, &[attn_len, h])?;
            let host_embedded =
                self.embed_tokens_host_if_needed(&block_ids, &x_bf16)?;
            let rng_step = dst.next_rng_step(limit);
            let pass = ctx.begin_concurrent()?;
            #[cfg(target_os = "linux")]
            pass.set_short();
            self.encode_dflash2_draft(
                ctx,
                &pass,
                dst,
                dsc,
                spec_sc,
                pos,
                limit,
                params,
                rng_step,
                host_embedded,
            )?;
            pass.commit_wait()?;
            return self.collect_dflash2_proposals(spec_state, spec_sc, limit);
        }
        let exec = exec.context(
            "companion MTP drafting requires ExecScratch; use draft_initial_with_exec",
        )?;
        let sampler = sampler.context(
            "companion MTP drafting requires SamplerScratch; use draft_initial_with_exec",
        )?;
        let h = self.spec.dims.hidden_size;
        let m = spec_state.mtp.as_mut().context("missing MTP state")?;
        // The pair (hidden at pos - 1, first) at head row pos; a head that fell
        // behind (rows fed without it) resumes here.
        m.pos = pos;
        spec_sc.mtp_io.view(0, &[1])?.write_bytes(bytemuck::cast_slice(&[first]))?;
        spec_sc.mtp_hbuf.view(0, &[h])?.write_bytes(m.pending_h.contents())?;
        let ms = spec_state.mtp.as_ref().context("missing MTP state")?;
        let mtp_step0 = spec_state
            .hybrid
            .as_ref()
            .map_or(step0, |h| h.next_mtp_rng_step(limit));
        let token = spec_sc.mtp_io.view(0, &[1])?;
        let hin = spec_sc.mtp_hbuf.view(0, &[h])?;
        let mut pass = Some(ctx.begin_concurrent()?);
        #[cfg(target_os = "linux")]
        if let Some(p) = pass.as_ref() {
            p.set_short();
        }
        self.encode_mtp_hidden_into(
            ctx,
            &mut pass,
            ms,
            exec,
            spec_sc,
            &token,
            &hin,
            pos,
            1,
            1,
            &spec_sc.mtp_hn,
        )?;
        self.encode_mtp_chain(
            ctx,
            &mut pass,
            ms,
            exec,
            spec_sc,
            sampler,
            0,
            pos + 1,
            limit,
            wide,
            params,
            mtp_step0,
        )?;
        if let Some(p) = pass.take() {
            p.commit_wait()?;
        }
        if let Some(m) = &mut spec_state.mtp {
            m.pos = pos + 1;
        }
        self.collect_mtp_proposals(spec_state, spec_sc, limit, params)
    }

    /// Runs speculative verification over `[pending, drafts...]` using
    /// [`LogitsMode::All`] and [`crate::kernels::sample::VerifySampling`].
    /// Captures post-row-0 GDN rollback snapshots when `rows > 1` and the model
    /// has tiled GDN layers, and folds companion MTP hidden catch-up when
    /// drafting with MTP.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut UnifiedState,
        max_capacity: usize,
        exec: &ExecScratch,
        logits_buf: &Tensor,
        sampler: &crate::kernels::sample::SamplerScratch,
        spec_state: &mut GraphSpecState,
        spec_sc: &mut GraphSpecScratch,
        pending: u32,
        drafts: &[u32],
        params: &crate::kernels::sample::SamplingParams,
        step0: usize,
        next_drafts: usize,
    ) -> Result<(Vec<u32>, crate::metal::PendingPass<'a>)> {
        ensure!(
            drafts.len() <= self.verify_max_drafts,
            "too many drafts: {} (max {})",
            drafts.len(),
            self.verify_max_drafts
        );
        ensure!(spec_state.pending.is_none(), "a verify pass is already pending");
        let pos = state.pos();
        ensure!(
            pos < max_capacity,
            "a session of {} tokens exceeds capacity {max_capacity}",
            pos + 1
        );
        let fit_drafts = drafts.len().min(max_capacity - pos - 1);
        let drafts = &drafts[..fit_drafts];
        let rows = 1 + drafts.len();
        ensure!(
            rows <= spec_sc.verify_rows && rows <= MAX_BATCH_ROWS,
            "verify of {rows} rows exceeds scratch capacity {}",
            spec_sc.verify_rows
        );
        let vocab = self.spec.dims.vocab_size;
        ensure!((pending as usize) < vocab, "token id {pending} out of vocab {vocab}");
        for &tok in drafts {
            ensure!((tok as usize) < vocab, "token id {tok} out of vocab {vocab}");
        }
        let had_gdn_snapshot = if rows > 1 && !self.gdn_shapes.is_empty() {
            ensure!(
                self.all_gdn_tiled_for_replay(),
                "speculative verify rollback requires tiled GDN layers"
            );
            let kv_count = self.kv_shapes.len();
            for g in 0..self.gdn_shapes.len() {
                state.ensure_gdn_rollback_alt(ctx, kv_count + g)?;
            }
            true
        } else {
            false
        };
        let after = (pos + rows + 1).min(max_capacity);
        spec_state.ensure_capacity(ctx, self, after, pos)?;
        let toks: Vec<u32> =
            std::iter::once(pending).chain(drafts.iter().copied()).collect();
        spec_sc
            .spec_tokens
            .view(0, &[rows])?
            .write_bytes(bytemuck::cast_slice(&toks))?;
        spec_sc.tokens.view(0, &[rows])?.write_bytes(bytemuck::cast_slice(&toks))?;
        let use_spec = crate::spec::accept::use_spec_sampling(
            crate::kernels::sample::samples(params),
            drafts,
            &spec_state.last_drafts,
            &spec_sc.copy_drafts,
        );
        spec_sc.copy_drafts.clear();
        let snap_row = had_gdn_snapshot.then_some(0);
        let df_aux =
            spec_sc.dflash2.as_ref().map(|dsc| (&dsc.aux_verify, 0usize, rows));
        let has_mtp = self.mtp.is_some() && spec_state.mtp.is_some();
        let mtp_cap = spec_state.mtp.as_ref().map_or(0, GenericMtpState::capacity);
        // With the head caught up (its row at the pending token written) and
        // room for a row per pair, fold the MTP block over every verified pair
        // (hidden row r, draw r) right after sampling without waiting on the GPU.
        let fold = !spec_state.use_dflash2()
            && has_mtp
            && spec_state.mtp.as_ref().is_some_and(|m| m.pos == pos + 1)
            && pos + 1 + rows <= mtp_cap.min(max_capacity);
        let mtp_hidden_out = has_mtp.then_some(&spec_sc.mtp_hidden_norm_bf16);
        let mut pass: Option<ComputePass<'a>> = None;
        let run = SessionRun { state: &*state, pos, len: rows };
        self.forward_layout_pass_inner(
            ctx,
            &mut pass,
            None,
            &[run],
            exec,
            None,
            Some(&toks),
            logits_buf,
            LogitsMode::All,
            snap_row,
            df_aux,
            spec_sc.gdn_replay.as_ref(),
            mtp_hidden_out,
        )?;
        let p = open_pass(ctx, &mut pass)?;
        #[cfg(target_os = "linux")]
        p.set_short();
        crate::kernels::sample::VerifySampling {
            logits: logits_buf,
            tokens: &spec_sc.spec_tokens,
            draws: &spec_sc.draws,
            sampler,
            params,
            step0,
            rows,
            use_spec,
            barriers: crate::kernels::sample::VerifyBarriers::AfterEachRow,
        }
        .encode(ctx, p, |r| spec_sc.draft_dists.slot(r))?;
        if fold && let Some(ms) = spec_state.mtp.as_ref() {
            let h = self.spec.dims.hidden_size;
            let norm_bf = spec_sc.mtp_hidden_norm_bf16.view(0, &[rows * h])?;
            let hin = spec_sc.mtp_hbuf.view(0, &[rows * h])?;
            let p = open_pass(ctx, &mut pass)?;
            #[cfg(target_os = "linux")]
            p.set_short();
            crate::kernels::dflash2::cast_bf16_to_f32(
                ctx,
                p,
                &norm_bf,
                &hin,
                rows * h,
            )?;
            // No barrier here: `mtp_input`'s embedding gather does not read
            // `hin`, and the barrier after `embed` orders both before `mtp_cat`.
            let draw_toks = spec_sc.draws.view(0, &[rows])?;
            self.encode_mtp_hidden_into(
                ctx,
                &mut pass,
                ms,
                exec,
                spec_sc,
                &draw_toks,
                &hin,
                pos + 1,
                rows,
                rows,
                &spec_sc.mtp_hn,
            )?;
        }
        flush_pass(&mut pass)?;
        let (draws, done) =
            crate::generate::completed_verification(ctx, &spec_sc.draws, rows)?;
        spec_state.pending = Some(VerifiedGraphRows {
            pos,
            pending,
            rows,
            draws: draws.clone(),
            folded: fold,
            next_drafts,
            params: *params,
            step0,
            had_gdn_snapshot,
            verified_dflash2: spec_state.last_draft_dflash2,
        });
        state.advance(rows);
        Ok((draws, done))
    }

    /// Commits `accepted` verified drafts with full companion MTP catch-up,
    /// MTP chain drafting, DFlash2 ring materialization, and hybrid switching.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finish_speculation_with_exec(
        &self,
        ctx: &MetalContext,
        state: &mut UnifiedState,
        max_capacity: usize,
        exec: &ExecScratch,
        sampler: &crate::kernels::sample::SamplerScratch,
        spec_state: &mut GraphSpecState,
        spec_sc: &mut GraphSpecScratch,
        accepted: usize,
        propose: bool,
        draft: crate::metal::PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        self.finish_speculation_inner(
            ctx,
            state,
            max_capacity,
            Some(exec),
            sampler,
            spec_state,
            spec_sc,
            accepted,
            propose,
            draft,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_speculation_inner(
        &self,
        ctx: &MetalContext,
        state: &mut UnifiedState,
        max_capacity: usize,
        exec: Option<&ExecScratch>,
        sampler: &crate::kernels::sample::SamplerScratch,
        spec_state: &mut GraphSpecState,
        spec_sc: &mut GraphSpecScratch,
        accepted: usize,
        propose: bool,
        draft: crate::metal::PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        draft.wait()?;
        let VerifiedGraphRows {
            pos: pos0,
            pending,
            rows,
            draws,
            folded,
            next_drafts,
            params,
            step0,
            had_gdn_snapshot,
            verified_dflash2,
        } = spec_state.pending.take().context("no graph_ir verify pass pending")?;
        let rb = crate::spec::accept::RollbackState::from_step(
            pos0, rows, step0, &draws, accepted,
        )?;
        let kept = rb.kept;
        state.rollback(rb.new_pos)?;
        spec_state.last_verified_dflash2 = verified_dflash2;
        spec_state.draft_vocab.note(pos0 + 1, &draws[..=accepted]);
        spec_state.last_drafts.clear();
        spec_sc.copy_drafts.clear();
        let need_replay = rb.need_replay && had_gdn_snapshot;
        if rb.rollback && had_gdn_snapshot {
            let kv_count = self.kv_shapes.len();
            for g in 0..self.gdn_shapes.len() {
                state.take_gdn_rollback_snapshot(kv_count + g)?;
            }
        }
        rb.uncount_if_penalized(&params, &draws, sampler);

        let use_df2 = spec_state.use_dflash2();
        spec_state.last_draft_dflash2 = use_df2;
        let has_df2 = self.dflash2.is_some()
            && spec_state.dflash2.is_some()
            && spec_sc.dflash2.is_some();
        let has_mtp = self.mtp.is_some() && spec_state.mtp.is_some();

        let propose = propose && next_drafts > 0 && draft_fits(pos0 + kept, max_capacity);
        let mtp_cap = spec_state
            .mtp
            .as_ref()
            .map_or(max_capacity, GenericMtpState::capacity);
        let (pairs, draft_ok) = mtp_pairs(pos0, accepted, propose, mtp_cap);
        let limit = if (has_mtp && draft_ok) || (has_df2 && use_df2 && propose) {
            let room = max_capacity.saturating_sub(state.pos() + 2);
            let cap = if use_df2 {
                self.max_drafts()
            } else {
                self.max_drafts().min(MTP_MAX_DRAFTS)
            };
            next_drafts.min(cap).min(room)
        } else {
            0
        };
        let next_mtp_pos = pos0 + 1 + pairs;
        if has_mtp && folded && let Some(m) = &mut spec_state.mtp {
            m.pos = next_mtp_pos;
        }
        if limit > 0 {
            let grow_to = (next_mtp_pos + limit - 1).min(max_capacity);
            spec_state.ensure_capacity(ctx, self, grow_to, state.pos())?;
        }
        let need_pending_mtp = has_mtp
            && !folded
            && spec_state.mtp.as_ref().is_some_and(|m| m.pos == pos0)
            && pos0 < spec_state.mtp.as_ref().map_or(0, GenericMtpState::capacity);
        let need_mtp_hidden = has_mtp && pairs > 0 && !folded;
        let need_mtp_chain = has_mtp && !use_df2 && limit > 0;
        let need_df2_draft = has_df2 && use_df2 && limit > 0;
        let h = self.spec.dims.hidden_size;

        if need_pending_mtp || need_mtp_hidden || need_mtp_chain {
            ensure!(
                exec.is_some(),
                "companion MTP catch-up/drafting requires ExecScratch; use finish_speculation_with_exec"
            );
        }
        if need_pending_mtp {
            spec_sc
                .mtp_tokens_buf
                .view(0, &[1])?
                .write_bytes(bytemuck::cast_slice(&[pending]))?;
            if let Some(m) = &spec_state.mtp {
                spec_sc
                    .mtp_hbuf
                    .view(0, &[h])?
                    .write_bytes(m.pending_h.contents())?;
            }
        }
        let host_embedded = if need_df2_draft {
            let df = self.dflash2.as_ref().expect("checked");
            let dsc = spec_sc.dflash2.as_ref().expect("checked");
            let attn_len = df.config.attn_block_len(limit);
            let mut block_ids = vec![df.config.mask_token_id; attn_len];
            block_ids[0] = draws[accepted];
            dsc.block_ids
                .view(0, &[attn_len])?
                .write_bytes(bytemuck::cast_slice(&block_ids))?;
            let x_bf16 = dsc.x.view(0, &[attn_len, h])?;
            self.embed_tokens_host_if_needed(&block_ids, &x_bf16)?
        } else {
            false
        };

        if need_replay
            || has_df2
            || need_pending_mtp
            || need_mtp_hidden
            || need_mtp_chain
            || need_df2_draft
        {
            let mut pass = Some(ctx.begin_concurrent()?);
            #[cfg(target_os = "linux")]
            if let Some(p) = pass.as_ref() {
                p.set_short();
            }
            if need_replay {
                let p = open_pass(ctx, &mut pass)?;
                self.encode_replay_gdn(ctx, p, state, spec_sc, 0, accepted)?;
                if has_df2
                    || need_pending_mtp
                    || need_mtp_hidden
                    || need_mtp_chain
                    || need_df2_draft
                {
                    p.memory_barrier()?;
                }
            }
            if let (Some(df), Some(dst), Some(dsc)) =
                (&self.dflash2, &spec_state.dflash2, &spec_sc.dflash2)
            {
                let p = open_pass(ctx, &mut pass)?;
                df.materialize_ctx(
                    ctx,
                    p,
                    dst,
                    dsc,
                    &dsc.aux_verify,
                    kept,
                    crate::kernels::Arg::Const(kept),
                    pos0,
                    0,
                    &spec_sc.dflash2_dequant,
                )?;
            }
            if need_pending_mtp
                && let (Some(ex), Some(ms)) = (exec, spec_state.mtp.as_ref())
            {
                let tok = spec_sc.mtp_tokens_buf.view(0, &[1])?;
                let hin = spec_sc.mtp_hbuf.view(0, &[h])?;
                self.encode_mtp_hidden_into(
                    ctx,
                    &mut pass,
                    ms,
                    ex,
                    spec_sc,
                    &tok,
                    &hin,
                    pos0,
                    1,
                    0,
                    &spec_sc.mtp_hn,
                )?;
                if need_mtp_hidden || need_mtp_chain {
                    open_pass(ctx, &mut pass)?.memory_barrier()?;
                }
            }
            if need_mtp_hidden
                && let (Some(ex), Some(ms)) = (exec, spec_state.mtp.as_ref())
            {
                let norm_bf = spec_sc.mtp_hidden_norm_bf16.view(0, &[pairs * h])?;
                let hin = spec_sc.mtp_hbuf.view(0, &[pairs * h])?;
                let p = open_pass(ctx, &mut pass)?;
                crate::kernels::dflash2::cast_bf16_to_f32(
                    ctx,
                    p,
                    &norm_bf,
                    &hin,
                    pairs * h,
                )?;
                // No barrier here: `mtp_input`'s embedding gather does not read
                // `hin`, and the barrier after `embed` orders both before `mtp_cat`.
                let tok_v = spec_sc.draws.view(0, &[pairs])?;
                self.encode_mtp_hidden_into(
                    ctx,
                    &mut pass,
                    ms,
                    ex,
                    spec_sc,
                    &tok_v,
                    &hin,
                    pos0 + 1,
                    pairs,
                    usize::from(need_mtp_chain),
                    &spec_sc.mtp_hn,
                )?;
                if need_df2_draft {
                    open_pass(ctx, &mut pass)?.memory_barrier()?;
                }
            }
            if need_df2_draft {
                let dst = spec_state.dflash2.as_ref().expect("checked");
                let dsc = spec_sc.dflash2.as_ref().expect("checked");
                let rng_step = dst.next_rng_step(limit);
                let p = open_pass(ctx, &mut pass)?;
                self.encode_dflash2_draft(
                    ctx,
                    p,
                    dst,
                    dsc,
                    spec_sc,
                    pos0 + kept,
                    limit,
                    &params,
                    rng_step,
                    host_embedded,
                )?;
            } else if need_mtp_chain
                && let (Some(ex), Some(ms)) = (exec, spec_state.mtp.as_ref())
            {
                let row0 = if folded { accepted } else { 0 };
                let wide = spec_state.draft_vocab.wide(state.pos());
                let chain_step0 = spec_state
                    .hybrid
                    .as_ref()
                    .map_or(step0 + kept, |h| h.next_mtp_rng_step(limit));
                self.encode_mtp_chain(
                    ctx,
                    &mut pass,
                    ms,
                    ex,
                    spec_sc,
                    sampler,
                    row0,
                    next_mtp_pos,
                    limit,
                    wide,
                    &params,
                    chain_step0,
                )?;
            }
            if let Some(p) = pass.take() {
                p.commit_wait()?;
            }
        }
        if let Some(ms) = &mut spec_state.mtp {
            let last_bf =
                spec_sc.mtp_hidden_norm_bf16.view(accepted * h, &[h])?;
            let last_f32: Vec<f32> =
                bytemuck::cast_slice::<u8, bf16>(last_bf.contents())
                    .iter()
                    .map(|v| v.to_f32())
                    .collect();
            ms.pending_h.write_bytes(bytemuck::cast_slice(&last_f32))?;
            ms.pos = next_mtp_pos;
        }
        if limit == 0 {
            return Ok(Vec::new());
        }
        if use_df2 {
            self.collect_dflash2_proposals(spec_state, spec_sc, limit)
        } else {
            self.collect_mtp_proposals(spec_state, spec_sc, limit, &params)
        }
    }

    /// Replays `rows` accepted tiled-GDN draft rows starting at `offset + 1`
    /// from `spec_sc.gdn_replay` onto `state` (which must already hold the
    /// post-row-0 snapshot via [`UnifiedState::take_gdn_rollback_snapshot`]).
    pub(crate) fn encode_replay_gdn(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &UnifiedState,
        spec_sc: &GraphSpecScratch,
        offset: usize,
        rows: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let replay = spec_sc
            .gdn_replay
            .as_ref()
            .context("missing GDN replay scratch for encode_replay_gdn")?;
        let row_offset = offset + 1;
        let need_rows = row_offset + rows;
        let kv_count = self.kv_shapes.len();
        let mut gdn_list: Vec<(usize, &LoadedGdn)> = Vec::new();
        for layer in &self.layers {
            for op in &layer.ops {
                if let LoadedOp::GdnBlock { gdn_index, gdn, .. } = op {
                    ensure!(
                        gdn.tiled_key_heads
                            && gdn.head_dim == qwen36::GDN_DIM
                            && gdn.conv_kernel == 4,
                        "encode_replay_gdn requires tiled GDN layers"
                    );
                    gdn_list.push((*gdn_index, gdn));
                }
            }
        }
        if gdn_list.is_empty() {
            return Ok(());
        }
        #[cfg(target_os = "linux")]
        {
            let first = gdn_list[0].1;
            let same_shape = gdn_list.iter().all(|(_, g)| {
                g.k_heads == first.k_heads
                    && g.v_heads == first.v_heads
                    && g.eps == first.eps
            });
            if same_shape && rows <= qwen36::gdn_replay_batched_max_rows(ctx) {
                let qkv_w = (2 * first.k_heads + first.v_heads) * qwen36::GDN_DIM;
                let s_len = first.v_heads * qwen36::GDN_DIM * qwen36::GDN_DIM;
                let mut addrs = Vec::with_capacity(
                    gdn_list.len() * qwen36::GDN_REPLAY_PTRS_PER_LAYER,
                );
                for &(gdn_index, gdn) in &gdn_list {
                    let st = gdn_slot(state, kv_count, gdn_index)?;
                    let buf = replay.layers[gdn_index]
                        .as_ref()
                        .context("missing GDN layer replay buffer")?;
                    ensure!(
                        buf.qkv_f32.numel() >= need_rows * qkv_w
                            && buf.alpha_f32.numel() >= need_rows * first.v_heads
                            && buf.beta_f32.numel() >= need_rows * first.v_heads,
                        "GDN replay inputs too small for offset {offset} + {rows} rows"
                    );
                    ensure!(
                        st.conv.numel() == 3 * qkv_w
                            && st.state.numel() == s_len
                            && gdn.conv_w_f32_ck.numel() == 4 * qkv_w,
                        "GDN replay state/weight shape mismatch"
                    );
                    let addr = |t: &Tensor| {
                        let (b, o) = t.binding();
                        b.address() + o as u64
                    };
                    addrs.extend_from_slice(&[
                        addr(&buf.qkv_f32),
                        addr(&gdn.conv_w_f32_ck),
                        addr(st.conv),
                        addr(&buf.alpha_f32),
                        addr(&buf.beta_f32),
                        addr(&gdn.ssm_a_neg_exp_f32),
                        addr(&gdn.dt_bias_f32),
                        addr(st.state),
                    ]);
                }
                let ptr_words = gdn_list.len() * qwen36::GDN_REPLAY_PTRS_PER_LAYER * 2;
                if replay.replay_ptrs.numel() >= ptr_words {
                    let ptrs_view = replay.replay_ptrs.view(0, &[ptr_words])?;
                    {
                        let mut cache = replay
                            .replay_ptrs_cache
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        if *cache != addrs {
                            ptrs_view.write_bytes(bytemuck::cast_slice(&addrs))?;
                            cache.clear();
                            cache.extend_from_slice(&addrs);
                        }
                    }
                    qwen36::gdn_replay_batched(
                        ctx,
                        pass,
                        &ptrs_view,
                        gdn_list.len(),
                        first.k_heads,
                        first.v_heads,
                        rows,
                        row_offset,
                        first.eps,
                    )?;
                    pass.memory_barrier()?;
                    qwen36::gdn_conv_window_batched(
                        ctx,
                        pass,
                        &ptrs_view,
                        gdn_list.len(),
                        first.k_heads,
                        first.v_heads,
                        rows,
                        row_offset,
                    )?;
                    return Ok(());
                }
            }
        }
        // Fallback: replay layer-by-layer in chunks of <= 4 rows using
        // `qwen36::gdn_step` + `gdn_conv_window`.
        let max_v_dim = gdn_list
            .iter()
            .map(|(_, g)| g.v_heads * qwen36::GDN_DIM)
            .max()
            .unwrap_or(1);
        let max_chunk = rows.min(4);
        let y_dummy = Tensor::zeros(ctx, &[max_chunk * max_v_dim], DType::BF16)?;
        for &(gdn_index, gdn) in &gdn_list {
            let st = gdn_slot(state, kv_count, gdn_index)?;
            let buf = replay.layers[gdn_index]
                .as_ref()
                .context("missing GDN layer replay buffer")?;
            let qkv_w = (2 * gdn.k_heads + gdn.v_heads) * qwen36::GDN_DIM;
            let v_dim = gdn.v_heads * qwen36::GDN_DIM;
            let params = qwen36::GdnParams {
                conv_w: &gdn.conv_w_f32_ck,
                ssm_a: &gdn.ssm_a_neg_exp_f32,
                dt_bias: &gdn.dt_bias_f32,
                norm: &gdn.norm_w_f32,
            };
            let gdn_st = qwen36::GdnState { conv: st.conv, s: st.state };
            for start in (0..rows).step_by(4) {
                let chunk = (rows - start).min(4);
                let r0 = row_offset + start;
                let qkv_r = buf.qkv_f32.view(r0 * qkv_w, &[chunk * qkv_w])?;
                let ga_r =
                    buf.alpha_f32.view(r0 * gdn.v_heads, &[chunk * gdn.v_heads])?;
                let gb_r =
                    buf.beta_f32.view(r0 * gdn.v_heads, &[chunk * gdn.v_heads])?;
                let z_r = buf.gate_f32.view(r0 * v_dim, &[chunk * v_dim])?;
                let y_r = y_dummy.view(0, &[chunk * v_dim])?;
                qwen36::gdn_step(
                    ctx,
                    pass,
                    &params,
                    &gdn_st,
                    None,
                    &qkv_r,
                    &ga_r,
                    &gb_r,
                    &z_r,
                    &y_r,
                    chunk,
                    gdn.k_heads,
                    gdn.eps,
                )?;
                pass.memory_barrier()?;
                qwen36::gdn_conv_window(
                    ctx, pass, &params, &gdn_st, None, &qkv_r, chunk,
                )?;
                pass.memory_barrier()?;
            }
        }
        Ok(())
    }

    /// Encodes a packed multi-session verification pass (`Layout::Blocks`) with
    /// [`LogitsMode::All`], saving post-row-0 GDN snapshots when any run has
    /// `len > 1`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_batch_runs<'a>(
        &self,
        ctx: &'a MetalContext,
        runs: &[SessionRun<'_>],
        exec: &ExecScratch,
        spec_sc: &GraphSpecScratch,
        tokens_gpu: &Tensor,
        logits_buf: &Tensor,
    ) -> Result<ComputePass<'a>> {
        let total: usize = runs.iter().map(|r| r.len).sum();
        ensure!(
            (1..=MAX_BATCH_ROWS).contains(&total),
            "verify_batch_runs total rows {total} out of 1..={MAX_BATCH_ROWS}"
        );
        let any_multi = runs.iter().any(|r| r.len > 1);
        if any_multi && !self.gdn_shapes.is_empty() {
            ensure!(
                self.all_gdn_tiled_for_replay(),
                "verify_batch_runs rollback requires tiled GDN layers"
            );
            let kv_count = self.kv_shapes.len();
            for run in runs {
                if run.len > 1 {
                    for g in 0..self.gdn_shapes.len() {
                        let st = gdn_slot(run.state, kv_count, g)?;
                        ensure!(
                            st.alt.is_some(),
                            "call UnifiedState::ensure_gdn_rollback_alt before verify_batch_runs"
                        );
                    }
                }
            }
        }
        let snap_row = (any_multi && !self.gdn_shapes.is_empty()).then_some(0);
        let df_aux =
            spec_sc.dflash2.as_ref().map(|dsc| (&dsc.aux_verify, 0usize, total));
        let mut pass = Some(ctx.begin_concurrent()?);
        #[cfg(target_os = "linux")]
        if let Some(p) = pass.as_ref() {
            p.set_short();
        }
        let mtp_hidden_out =
            self.mtp.is_some().then_some(&spec_sc.mtp_hidden_norm_bf16);
        self.forward_layout_pass_inner(
            ctx,
            &mut pass,
            None,
            runs,
            exec,
            Some(tokens_gpu),
            None,
            logits_buf,
            LogitsMode::All,
            snap_row,
            df_aux,
            spec_sc.gdn_replay.as_ref(),
            mtp_hidden_out,
        )?;
        pass.context("GPU verify_batch pass unexpectedly flushed")
    }

    /// Rolls back a single session block after [`Self::verify_batch_runs`]:
    /// restores post-row-0 GDN snapshot when `kept < total_rows` and replays
    /// the remaining `kept - 1` accepted rows when `kept > 1`.
    pub(crate) fn finish_verify_block(
        &self,
        ctx: &MetalContext,
        state: &mut UnifiedState,
        spec_sc: &GraphSpecScratch,
        offset: usize,
        total_rows: usize,
        kept: usize,
    ) -> Result<()> {
        if self.gdn_shapes.is_empty() || kept >= total_rows {
            return Ok(());
        }
        let kv_count = self.kv_shapes.len();
        for g in 0..self.gdn_shapes.len() {
            state.take_gdn_rollback_snapshot(kv_count + g)?;
        }
        if kept > 1 {
            let pass = ctx.begin_concurrent()?;
            #[cfg(target_os = "linux")]
            pass.set_short();
            self.encode_replay_gdn(ctx, &pass, state, spec_sc, offset, kept - 1)?;
            pass.commit_wait()?;
        }
        Ok(())
    }

    /// [`Self::finish_verify_block`] that also updates `spec_state`'s companion
    /// MTP `pending_h` row when `total_rows > 1` and notes verified tokens in
    /// `draft_vocab`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finish_verify_block_with_mtp(
        &self,
        ctx: &MetalContext,
        state: &mut UnifiedState,
        spec_state: &mut GraphSpecState,
        spec_sc: &GraphSpecScratch,
        offset: usize,
        total_rows: usize,
        kept: usize,
        pending_token: u32,
        accepted_drafts: &[u32],
    ) -> Result<()> {
        self.finish_verify_block(ctx, state, spec_sc, offset, total_rows, kept)?;
        if total_rows > 1
            && let Some(ms) = &mut spec_state.mtp
        {
            let h = self.spec.dims.hidden_size;
            let row_bf = spec_sc
                .mtp_hidden_norm_bf16
                .view((offset + kept - 1) * h, &[h])?;
            let row_f32: Vec<f32> =
                bytemuck::cast_slice::<u8, bf16>(row_bf.contents())
                    .iter()
                    .map(|v| v.to_f32())
                    .collect();
            ms.pending_h.write_bytes(bytemuck::cast_slice(&row_f32))?;
            ms.pos = state.pos();
        }
        let pos = state.pos().saturating_sub(kept);
        spec_state.draft_vocab.note(pos, &[pending_token]);
        spec_state.draft_vocab.note(pos + 1, accepted_drafts);
        spec_state.last_verified_dflash2 = spec_state.last_draft_dflash2;
        spec_state.last_drafts.clear();
        Ok(())
    }

    /// Runs a single chunk (`1..=exec.max_m()` tokens) against caller-owned KV
    /// caches and execution scratch, committing and waiting before returning.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_chunk(
        &self,
        ctx: &MetalContext,
        state: &mut UnifiedState,
        exec: &ExecScratch,
        logits_buf: &Tensor,
        tokens: &[u32],
        need_logits: bool,
    ) -> Result<()> {
        let mut pass = None;
        let mut pending = std::collections::VecDeque::new();
        self.forward_chunk_pass(
            ctx,
            state,
            exec,
            logits_buf,
            tokens,
            need_logits,
            &mut pass,
            Some(&mut pending),
        )?;
        flush_pass(&mut pass)?;
        for p in pending {
            p.wait()?;
        }
        Ok(())
    }

    /// Encodes a single chunk (`1..=exec.max_m()` tokens) into one reusable
    /// concurrent [`ComputePass`] (or pipelined 4-layer passes when `pending`
    /// is supplied for a fully GPU-resident prefill chunk), delegating to
    /// [`Self::forward_layout_pass`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_chunk_pass<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut UnifiedState,
        exec: &ExecScratch,
        logits_buf: &Tensor,
        tokens: &[u32],
        need_logits: bool,
        pass: &mut Option<ComputePass<'a>>,
        pending: Option<&mut std::collections::VecDeque<crate::metal::PendingPass<'a>>>,
    ) -> Result<()> {
        let runs = [SessionRun { state: &*state, pos: state.pos(), len: tokens.len() }];
        let mode = if need_logits { LogitsMode::Last } else { LogitsMode::None };
        self.forward_layout_pass(
            ctx,
            pass,
            pending,
            &runs,
            exec,
            None,
            Some(tokens),
            logits_buf,
            mode,
        )?;
        state.advance(tokens.len());
        Ok(())
    }

    /// Encodes one packed batch of session runs (`1..=exec.max_m()` total rows)
    /// into one reusable concurrent [`ComputePass`], borrowing `exec` immutably.
    /// When `pending` is `Some` for a single-run GPU-resident prefill chunk
    /// (`m > MAX_BATCH_ROWS`), commits a pass every 4 layers (up to 2 in flight)
    /// so CPU encode overlaps GPU execution, leaving the final layers, norm,
    /// and `lm_head` in `pass`.
    ///
    /// Dense ops, fused Residual+RMSNorm ops, and GDN/attention projections run
    /// once across all packed rows while RoPE, KV scatter/SDPA, and recurrent
    /// GDN updates run per session slice against each run's disjoint state.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_layout_pass<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: &mut Option<ComputePass<'a>>,
        pending: Option<&mut std::collections::VecDeque<crate::metal::PendingPass<'a>>>,
        runs: &[SessionRun<'_>],
        exec: &ExecScratch,
        tokens_gpu: Option<&Tensor>,
        tokens_host: Option<&[u32]>,
        logits_buf: &Tensor,
        logits_mode: LogitsMode,
    ) -> Result<()> {
        self.forward_layout_pass_with_spec(
            ctx,
            pass,
            pending,
            runs,
            exec,
            tokens_gpu,
            tokens_host,
            logits_buf,
            logits_mode,
            None,
            None,
            None,
        )
    }

    /// Generalized [`Self::forward_layout_pass`] with optional GDN rollback
    /// snapshot row, DFlash2 auxiliary tap capture, and tiled-GDN replay
    /// capture buffers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_layout_pass_with_spec<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: &mut Option<ComputePass<'a>>,
        pending: Option<
            &mut std::collections::VecDeque<crate::metal::PendingPass<'a>>,
        >,
        runs: &[SessionRun<'_>],
        exec: &ExecScratch,
        tokens_gpu: Option<&Tensor>,
        tokens_host: Option<&[u32]>,
        logits_buf: &Tensor,
        logits_mode: LogitsMode,
        snap_row: Option<usize>,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
        gdn_replay: Option<&GdnReplayScratch>,
    ) -> Result<()> {
        self.forward_layout_pass_inner(
            ctx,
            pass,
            pending,
            runs,
            exec,
            tokens_gpu,
            tokens_host,
            logits_buf,
            logits_mode,
            snap_row,
            dflash2_aux,
            gdn_replay,
            None,
        )
    }

    /// [`Self::forward_layout_pass_with_spec`] that also captures the normed
    /// final trunk hidden rows (`[m, h]` BF16) into `mtp_hidden_out` for
    /// companion MTP catch-up and batch prefix updates.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_layout_pass_with_mtp<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: &mut Option<ComputePass<'a>>,
        pending: Option<
            &mut std::collections::VecDeque<crate::metal::PendingPass<'a>>,
        >,
        runs: &[SessionRun<'_>],
        exec: &ExecScratch,
        tokens_gpu: Option<&Tensor>,
        tokens_host: Option<&[u32]>,
        logits_buf: &Tensor,
        logits_mode: LogitsMode,
        snap_row: Option<usize>,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
        gdn_replay: Option<&GdnReplayScratch>,
        mtp_hidden_out: Option<&Tensor>,
    ) -> Result<()> {
        self.forward_layout_pass_inner(
            ctx,
            pass,
            pending,
            runs,
            exec,
            tokens_gpu,
            tokens_host,
            logits_buf,
            logits_mode,
            snap_row,
            dflash2_aux,
            gdn_replay,
            mtp_hidden_out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_layout_pass_inner<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: &mut Option<ComputePass<'a>>,
        mut pending: Option<
            &mut std::collections::VecDeque<crate::metal::PendingPass<'a>>,
        >,
        runs: &[SessionRun<'_>],
        exec: &ExecScratch,
        tokens_gpu: Option<&Tensor>,
        tokens_host: Option<&[u32]>,
        logits_buf: &Tensor,
        logits_mode: LogitsMode,
        snap_row: Option<usize>,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
        gdn_replay: Option<&GdnReplayScratch>,
        mtp_hidden_out: Option<&Tensor>,
    ) -> Result<()> {
        ensure!(!runs.is_empty(), "forward_layout_pass requires at least one run");
        let mut m = 0usize;
        let expected_slots = self.kv_shapes.len() + self.gdn_shapes.len();
        for run in runs {
            ensure!(run.len >= 1, "session run len must be >= 1");
            ensure!(
                run.state.slots().len() == expected_slots,
                "state slot count {} != graph {expected_slots}",
                run.state.slots().len()
            );
            m = m.checked_add(run.len).context("packed batch row count overflow")?;
        }
        ensure!(
            m > 0 && m <= exec.max_m,
            "packed row count {m} out of 1..={}",
            exec.max_m
        );
        ensure!(
            tokens_gpu.is_some() ^ tokens_host.is_some(),
            "provide exactly one of tokens_gpu or tokens_host"
        );
        let h = self.spec.dims.hidden_size;
        let vocab = self.spec.dims.vocab_size;
        if let Some(ids_gpu) = tokens_gpu {
            ensure!(
                ids_gpu.dtype() == DType::U32 && ids_gpu.numel() >= m,
                "tokens_gpu must be U32 with at least {m} elements"
            );
        }
        if let Some(ids_host) = tokens_host {
            ensure!(
                ids_host.len() == m,
                "tokens_host len {} != packed rows {m}",
                ids_host.len()
            );
            for &tok in ids_host {
                ensure!((tok as usize) < vocab, "token id {tok} out of vocab {vocab}");
            }
        }
        match logits_mode {
            LogitsMode::None => {}
            LogitsMode::Last => {
                ensure!(
                    logits_buf.numel() >= vocab,
                    "logits_buf numel {} < vocab {vocab}",
                    logits_buf.numel()
                );
            }
            LogitsMode::All => {
                ensure!(
                    m <= MAX_BATCH_ROWS,
                    "LogitsMode::All row count {m} exceeds MAX_BATCH_ROWS {MAX_BATCH_ROWS}"
                );
                ensure!(
                    logits_buf.numel() >= m.saturating_mul(vocab),
                    "logits_buf numel {} < {m} * {vocab}",
                    logits_buf.numel()
                );
            }
        }

        let mut pool = exec.acts.state();

        // 1. Token embedding lookup -> activation "x" [m, h].
        let x_init = pool.alloc_out("x", h, m, &[])?;
        match (tokens_gpu, tokens_host) {
            (Some(ids_gpu), None) => match &self.embed {
                EmbedTable::Bf16(table) => {
                    let ids = ids_gpu.view(0, &[m])?;
                    let p = open_pass(ctx, pass)?;
                    elementwise::gather_rows_bf16(ctx, p, table, &ids, &x_init)?;
                    p.memory_barrier()?;
                }
                EmbedTable::Affine(qw) if gpu_embed_affine_ok(qw) => {
                    let ids = ids_gpu.view(0, &[m])?;
                    let p = open_pass(ctx, pass)?;
                    quant::gather_rows_quant(ctx, p, qw, &ids, &x_init)?;
                    p.memory_barrier()?;
                }
                EmbedTable::Gguf(q) if gpu_embed_gguf_ok(q) => {
                    let ids = ids_gpu.view(0, &[m])?;
                    let p = open_pass(ctx, pass)?;
                    qwen_gguf::embed_bf16(ctx, p, q, &ids, &x_init, m)?;
                    p.memory_barrier()?;
                }
                EmbedTable::Affine(qw) => {
                    flush_pass_and_pending(pass, &mut pending)?;
                    let host_ids = ids_gpu.to_u32()?;
                    embed_affine_host(qw, &host_ids[..m], h, &x_init)?;
                }
                EmbedTable::Gguf(q) => {
                    flush_pass_and_pending(pass, &mut pending)?;
                    let host_ids = ids_gpu.to_u32()?;
                    embed_gguf_host(q, &host_ids[..m], h, &x_init)?;
                }
            },
            (None, Some(tokens)) => {
                // Ensure no prior GPU work touches scratch buffers before host writes.
                flush_pass_and_pending(pass, &mut pending)?;
                match &self.embed {
                    EmbedTable::Bf16(table) => {
                        let ids = exec.ids_buf.view(0, &[m])?;
                        ids.write_bytes(bytemuck::cast_slice(tokens))?;
                        let p = open_pass(ctx, pass)?;
                        elementwise::gather_rows_bf16(ctx, p, table, &ids, &x_init)?;
                        p.memory_barrier()?;
                    }
                    EmbedTable::Affine(qw) => {
                        embed_affine_host(qw, tokens, h, &x_init)?;
                    }
                    EmbedTable::Gguf(q) if gpu_embed_gguf_ok(q) => {
                        let ids = exec.ids_buf.view(0, &[m])?;
                        ids.write_bytes(bytemuck::cast_slice(tokens))?;
                        let p = open_pass(ctx, pass)?;
                        qwen_gguf::embed_bf16(ctx, p, q, &ids, &x_init, m)?;
                        p.memory_barrier()?;
                    }
                    EmbedTable::Gguf(q) => {
                        embed_gguf_host(q, tokens, h, &x_init)?;
                    }
                }
            }
            _ => bail!("invalid token input combination"),
        }
        if let Some(s) = self.spec.embeddings.embed_scale
            && s != 1.0
        {
            let scaled = pool.alloc_out("x", h, m, &["x"])?;
            let p = open_pass(ctx, pass)?;
            elementwise::scale_bf16(ctx, p, &x_init, &scaled, s)?;
            p.memory_barrier()?;
        }

        let scratch_bytes = exec.dequant_scratch.byte_len();
        let f32_scratch_elems = exec.f32_gemm_scratch.numel();
        let is_short = m <= MAX_BATCH_ROWS;
        #[cfg(target_os = "linux")]
        if is_short && let Some(p) = pass.as_ref() {
            p.set_short();
        }
        #[cfg(target_os = "linux")]
        let ane_active = self.ane_ffn.as_ref().filter(|a| {
            runs.len() == 1
                && logits_mode != LogitsMode::All
                && snap_row.is_none()
                && m >= a.min_rows
                && m <= a.chunk_m
                && exec.ane.is_some()
        });
        #[cfg(target_os = "linux")]
        let mut ane_ring = AneRingGuard(ane_active.map(|_| {
            crate::ane_ffn::PendingRing::new(crate::ane_ffn::DEFAULT_PENDING_RING)
        }));
        let pipeline_every: usize = if pending.is_some()
            && m > MAX_BATCH_ROWS
            && tokens_gpu.is_none()
            && runs.len() == 1
            && {
                #[cfg(target_os = "linux")]
                let no_ane = ane_active.is_none();
                #[cfg(not(target_os = "linux"))]
                let no_ane = true;
                no_ane
            }
            && self.layers_fully_gpu_for_prefill(
                ctx,
                &exec.final_norm_out,
                m,
                scratch_bytes,
                f32_scratch_elems,
            ) {
            4
        } else {
            if let Some(q) = pending.as_deref_mut() {
                while let Some(p) = q.pop_front() {
                    p.wait()?;
                }
            }
            0
        };
        let mut skip_first_norm = false;
        let mut final_norm_done = false;
        let final_norm_w_bias =
            if self.spec.embeddings.final_norm_zero_centered { 1.0 } else { 0.0 };

        // 2. Execute each layer in schedule order, fusing Residual Add + RMSNorm
        //    (intra-layer, cross-layer, and into the model's final norm).
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let mut op_idx = 0usize;
            while op_idx < layer.ops.len() {
                if op_idx == 0 && skip_first_norm {
                    skip_first_norm = false;
                    op_idx += 1;
                    continue;
                }
                #[cfg(target_os = "linux")]
                if let Some(ane) = ane_active
                    && ane.has_layer(layer_idx)
                    && let Some(ane_sc) = exec.ane.as_ref()
                    && let Some((inp_name, out_name, consumed)) =
                        match_dense_ffn_at(&layer.ops, op_idx)
                {
                    let inp_bf = pool.get(inp_name, m)?;
                    let out_bf = pool.alloc_out(out_name, h, m, &[inp_name])?;
                    let xn_f32 = ane_sc.xn_f32.view(0, &[m, h])?;
                    let sout_f32 = ane_sc.sout_f32.view(0, &[m, h])?;
                    {
                        let p = open_pass(ctx, pass)?;
                        crate::kernels::dflash2::cast_bf16_to_f32(
                            ctx,
                            p,
                            &inp_bf,
                            &xn_f32,
                            m * h,
                        )?;
                        p.memory_barrier()?;
                    }
                    let owned_pass = pass.take().context("ANE FFN missing pass")?;
                    let ring = ane_ring.0.as_mut().context("ANE FFN missing ring")?;
                    let next_pass = if ane.i_gpu > 0
                        && let Some(gs) =
                            self.ane_gpu_ffn.get(layer_idx).and_then(|o| o.as_ref())
                        && let (Some(sg_b), Some(su_b), Some(sa_b), Some(so_b)) = (
                            &ane_sc.split_g,
                            &ane_sc.split_u,
                            &ane_sc.split_act,
                            &ane_sc.split_out_bf16,
                        ) {
                        let i_gpu = gs.i_gpu;
                        let sg = sg_b.view(0, &[m, i_gpu])?;
                        let su = su_b.view(0, &[m, i_gpu])?;
                        let sa = sa_b.view(0, &[m, i_gpu])?;
                        let so = so_b.view(0, &[m, h])?;
                        ane.run_ffn_layer_split(
                            ctx,
                            owned_pass,
                            ring,
                            |c| c.begin_concurrent(),
                            layer_idx,
                            &xn_f32,
                            &sout_f32,
                            m,
                            |p| {
                                let g_route = dispatch_qweight(
                                    ctx,
                                    p,
                                    &gs.gate,
                                    &inp_bf,
                                    &sg,
                                    m,
                                    &exec.dequant_scratch,
                                    &exec.f32_gemm_scratch,
                                )?;
                                if route_uses_dequant_scratch(g_route)
                                    || route_uses_f32_scratch(g_route)
                                {
                                    p.level_barrier(&[&sg, &exec.f32_gemm_scratch])?;
                                }
                                dispatch_qweight(
                                    ctx,
                                    p,
                                    &gs.up,
                                    &inp_bf,
                                    &su,
                                    m,
                                    &exec.dequant_scratch,
                                    &exec.f32_gemm_scratch,
                                )?;
                                p.memory_barrier()?;
                                elementwise::silu_mul_bf16(ctx, p, &sg, &su, &sa)?;
                                p.memory_barrier()?;
                                dispatch_qweight(
                                    ctx,
                                    p,
                                    &gs.down,
                                    &sa,
                                    &so,
                                    m,
                                    &exec.dequant_scratch,
                                    &exec.f32_gemm_scratch,
                                )?;
                                p.memory_barrier()?;
                                crate::kernels::dflash2::cast_bf16_to_f32(
                                    ctx,
                                    p,
                                    &so,
                                    &sout_f32,
                                    m * h,
                                )?;
                                p.memory_barrier()
                            },
                        )?
                    } else {
                        ane.run_ffn_layer(
                            ctx,
                            owned_pass,
                            ring,
                            |c| c.begin_concurrent(),
                            layer_idx,
                            &xn_f32,
                            &sout_f32,
                            m,
                        )?
                    };
                    elementwise::cast_f32_to_bf16(ctx, &next_pass, &sout_f32, &out_bf)?;
                    next_pass.memory_barrier()?;
                    *pass = Some(next_pass);
                    op_idx += consumed;
                    continue;
                }
                #[cfg(target_os = "linux")]
                if let Some(ane) = ane_active
                    && ane.has_mixer_in(layer_idx)
                    && m > MAX_BATCH_ROWS
                    && !self.spec.rope.traditional
                    && let Some(ane_sc) = exec.ane.as_ref()
                    && let (
                        Some((q_norm_f32, k_norm_f32)),
                        Some(qg_buf),
                        Some(k_buf),
                        Some(v_buf),
                        Some(y_buf),
                    ) = (
                        self.ane_attn_norms.get(layer_idx).and_then(|o| o.as_ref()),
                        ane_sc.attn_qg_f32.as_ref(),
                        ane_sc.attn_k_f32.as_ref(),
                        ane_sc.attn_v_f32.as_ref(),
                        ane_sc.attn_y_f32.as_ref(),
                    )
                    && let Some(m_attn) = match_dense_attn_at(&layer.ops, op_idx, h)
                {
                    let (nq, nkv, hd) =
                        (m_attn.num_q_heads, m_attn.num_kv_heads, m_attn.head_dim);
                    let q_w = nq * hd;
                    let qg_w = 2 * q_w;
                    let kv_w = nkv * hd;
                    if qg_buf.numel() >= m * qg_w
                        && k_buf.numel() >= m * kv_w
                        && v_buf.numel() >= m * kv_w
                        && y_buf.numel() >= m * q_w
                    {
                        let inp_bf = pool.get(m_attn.inp_name, m)?;
                        let qb_t =
                            pool.alloc_out(m_attn.q_name, q_w, m, &[m_attn.inp_name])?;
                        let kb_t = pool.alloc_out(
                            m_attn.k_name,
                            kv_w,
                            m,
                            &[m_attn.inp_name, m_attn.q_name],
                        )?;
                        let vb_t = pool.alloc_out(
                            m_attn.v_name,
                            kv_w,
                            m,
                            &[m_attn.inp_name, m_attn.q_name, m_attn.k_name],
                        )?;
                        let attn_bf = pool.alloc_out(
                            m_attn.attn_out_name,
                            q_w,
                            m,
                            &[m_attn.q_name, m_attn.k_name, m_attn.v_name],
                        )?;
                        let o_bf = pool.alloc_out(
                            m_attn.o_out_name,
                            h,
                            m,
                            &[m_attn.attn_out_name],
                        )?;
                        let xn_f32 = ane_sc.xn_f32.view(0, &[m, h])?;
                        let qg_f32 = qg_buf.view(0, &[m, qg_w])?;
                        let k_f32 = k_buf.view(0, &[m, kv_w])?;
                        let v_f32 = v_buf.view(0, &[m, kv_w])?;
                        let y_f32 = y_buf.view(0, &[m, q_w])?;
                        let sout_f32 = ane_sc.sout_f32.view(0, &[m, h])?;
                        {
                            let p = open_pass(ctx, pass)?;
                            crate::kernels::dflash2::cast_bf16_to_f32(
                                ctx,
                                p,
                                &inp_bf,
                                &xn_f32,
                                m * h,
                            )?;
                            p.memory_barrier()?;
                        }
                        let owned_pass =
                            pass.take().context("ANE attn in missing pass")?;
                        let ring =
                            ane_ring.0.as_mut().context("ANE attn in missing ring")?;
                        let mid_pass = ane.run_mixer_in(
                            ctx,
                            owned_pass,
                            ring,
                            |c| c.begin_concurrent(),
                            layer_idx,
                            &xn_f32,
                            m,
                            &[
                                (&qg_f32, 0, qg_w),
                                (&k_f32, qg_w, kv_w),
                                (&v_f32, qg_w + kv_w, kv_w),
                            ],
                            |_| Ok(()),
                        )?;
                        let run = &runs[0];
                        let (kv_k, kv_v) = kv_slot(run.state, m_attn.kv_index)?;
                        qwen36::attn_prep(
                            ctx,
                            &mid_pass,
                            &qg_f32,
                            &k_f32,
                            &v_f32,
                            q_norm_f32,
                            k_norm_f32,
                            &qb_t,
                            &kb_t,
                            &vb_t,
                            m,
                            nq,
                            nkv,
                            run.pos,
                            m_attn.rot,
                            self.spec.rope.theta,
                            m_attn.eps,
                        )?;
                        mid_pass.memory_barrier()?;
                        let kb_v = kb_t.view(0, &[m, nkv, hd])?;
                        let vb_v = vb_t.view(0, &[m, nkv, hd])?;
                        attention::scatter_kv(ctx, &mid_pass, kv_k, &kb_v, run.pos)?;
                        attention::scatter_kv(ctx, &mid_pass, kv_v, &vb_v, run.pos)?;
                        mid_pass.memory_barrier()?;
                        let qb_v = qb_t.view(0, &[m, nq, hd])?;
                        let attn_v = attn_bf.view(0, &[m, nq, hd])?;
                        attention::sdpa_prefill(
                            ctx,
                            &mid_pass,
                            &qb_v,
                            &kv_k.values,
                            &kv_v.values,
                            &attn_v,
                            run.pos,
                            m_attn.scale,
                        )?;
                        mid_pass.memory_barrier()?;
                        qwen36::attn_gate(
                            ctx, &mid_pass, &attn_bf, &qg_f32, &y_f32, m, nq,
                        )?;
                        mid_pass.memory_barrier()?;
                        if ane.has_mixer_out(layer_idx) {
                            let out_pass = ane.run_mixer_out(
                                ctx,
                                mid_pass,
                                ring,
                                |c| c.begin_concurrent(),
                                layer_idx,
                                &y_f32,
                                &sout_f32,
                                m,
                            )?;
                            elementwise::cast_f32_to_bf16(
                                ctx, &out_pass, &sout_f32, &o_bf,
                            )?;
                            out_pass.memory_barrier()?;
                            *pass = Some(out_pass);
                        } else {
                            elementwise::cast_f32_to_bf16(
                                ctx, &mid_pass, &y_f32, &attn_bf,
                            )?;
                            mid_pass.memory_barrier()?;
                            *pass = Some(mid_pass);
                            dispatch_linear_pass(
                                ctx,
                                pass,
                                m_attn.o_weight,
                                &attn_bf,
                                &o_bf,
                                m,
                                &exec.dequant_scratch,
                                &exec.f32_gemm_scratch,
                            )?;
                            open_pass(ctx, pass)?.memory_barrier()?;
                        }
                        op_idx += m_attn.ops_consumed;
                        continue;
                    }
                }
                if op_idx + 2 < layer.ops.len()
                    && let (
                        LoadedOp::SplitQGate {
                            input: qg_name,
                            q: sq_q,
                            gate: sq_gate,
                            num_q_heads: sq_nq,
                            head_dim: sq_hd,
                        },
                        LoadedOp::QkNorm {
                            q: qn_q,
                            k: qn_k,
                            q_weight,
                            k_weight,
                            head_dim: qn_hd,
                            num_q_heads: qn_nq,
                            num_kv_heads: qn_nkv,
                            eps,
                            w_bias,
                        },
                        LoadedOp::Rope {
                            q: rp_q,
                            k: rp_k,
                            head_dim: rp_hd,
                            num_q_heads: rp_nq,
                            num_kv_heads: rp_nkv,
                            rot,
                        },
                    ) = (
                        &layer.ops[op_idx],
                        &layer.ops[op_idx + 1],
                        &layer.ops[op_idx + 2],
                    )
                    && sq_q == qn_q
                    && qn_q == rp_q
                    && qn_k == rp_k
                    && sq_q != qn_k
                    && sq_gate != qn_k
                    && sq_q != sq_gate
                    && qg_name != qn_k
                    && qg_name != sq_q
                    && qg_name != sq_gate
                    && sq_nq == qn_nq
                    && qn_nq == rp_nq
                    && qn_nkv == rp_nkv
                    && *sq_hd == qwen36::HEAD_DIM
                    && *qn_hd == qwen36::HEAD_DIM
                    && *rp_hd == qwen36::HEAD_DIM
                    && !self.spec.rope.traditional
                    && *rot > 0
                    && *rot <= qwen36::HEAD_DIM
                    && rot.is_multiple_of(64)
                    && q_weight.dtype() == DType::BF16
                    && k_weight.dtype() == DType::BF16
                {
                    let q_stride = sq_nq * sq_hd;
                    let kv_stride = qn_nkv * qn_hd;
                    let qg_t = pool.get(qg_name, m)?;
                    let k_in_t = pool.get(qn_k, m)?;
                    let q_out_t =
                        pool.alloc_out(sq_q, q_stride, m, &[qg_name, qn_k])?;
                    let gate_out_t =
                        pool.alloc_out(sq_gate, q_stride, m, &[qg_name, qn_k, sq_q])?;
                    let k_out_t = pool.alloc_out(
                        qn_k,
                        kv_stride,
                        m,
                        &[qg_name, qn_k, sq_q, sq_gate],
                    )?;
                    let p = open_pass(ctx, pass)?;
                    let mut off = 0usize;
                    for run in runs {
                        let qg_r = qg_t
                            .view(off * 2 * q_stride, &[run.len, *sq_nq, 2 * *sq_hd])?;
                        let k_in_r = k_in_t
                            .view(off * kv_stride, &[run.len, *qn_nkv, *qn_hd])?;
                        let q_out_r =
                            q_out_t.view(off * q_stride, &[run.len, *sq_nq, *sq_hd])?;
                        let k_out_r = k_out_t
                            .view(off * kv_stride, &[run.len, *qn_nkv, *qn_hd])?;
                        let gate_out_r = gate_out_t
                            .view(off * q_stride, &[run.len, *sq_nq, *sq_hd])?;
                        qwen36::attn_prep_bf16(
                            ctx,
                            p,
                            &qg_r,
                            &k_in_r,
                            q_weight,
                            k_weight,
                            &q_out_r,
                            &k_out_r,
                            &gate_out_r,
                            run.len,
                            *sq_nq,
                            *qn_nkv,
                            run.pos,
                            *rot,
                            self.spec.rope.theta,
                            *eps,
                            *w_bias,
                        )?;
                        off += run.len;
                    }
                    p.memory_barrier()?;
                    op_idx += 3;
                    continue;
                }
                match &layer.ops[op_idx] {
                    LoadedOp::RmsNorm { input, output, weight, eps, w_bias } => {
                        let inp = pool.get(input, m)?;
                        let width = inp.shape()[1];
                        let out = pool.alloc_out(output, width, m, &[input])?;
                        let p = open_pass(ctx, pass)?;
                        norm::rmsnorm_bf16(ctx, p, &inp, weight, &out, *eps, *w_bias)?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::Linear { input, output, weight, bias } => {
                        #[cfg(target_os = "linux")]
                        if bias.is_none()
                            && op_idx > 0
                            && let Some(ane) = ane_active
                            && ane.has_mixer_out(layer_idx)
                            && !ane.has_mixer_in(layer_idx)
                            && let Some(ane_sc) = exec.ane.as_ref()
                            && let Some(attn_y_buf) = ane_sc.attn_y_f32.as_ref()
                            && let LoadedOp::GqaAttention {
                                output: ga_out,
                                num_q_heads,
                                head_dim,
                                ..
                            } = &layer.ops[op_idx - 1]
                            && input == ga_out
                            && weight.out_features() == h
                            && weight.in_features() == num_q_heads * head_dim
                            && attn_y_buf.numel() >= m * weight.in_features()
                        {
                            let inp_bf = pool.get(input, m)?;
                            let out_bf = pool.alloc_out(output, h, m, &[input])?;
                            let y_w = weight.in_features();
                            let y_f32 = attn_y_buf.view(0, &[m, y_w])?;
                            let sout_f32 = ane_sc.sout_f32.view(0, &[m, h])?;
                            {
                                let p = open_pass(ctx, pass)?;
                                crate::kernels::dflash2::cast_bf16_to_f32(
                                    ctx,
                                    p,
                                    &inp_bf,
                                    &y_f32,
                                    m * y_w,
                                )?;
                                p.memory_barrier()?;
                            }
                            let owned_pass =
                                pass.take().context("ANE attn out missing pass")?;
                            let ring = ane_ring
                                .0
                                .as_mut()
                                .context("ANE attn out missing ring")?;
                            let next_pass = ane.run_mixer_out(
                                ctx,
                                owned_pass,
                                ring,
                                |c| c.begin_concurrent(),
                                layer_idx,
                                &y_f32,
                                &sout_f32,
                                m,
                            )?;
                            elementwise::cast_f32_to_bf16(
                                ctx, &next_pass, &sout_f32, &out_bf,
                            )?;
                            next_pass.memory_barrier()?;
                            *pass = Some(next_pass);
                            op_idx += 1;
                            continue;
                        }
                        let inp = pool.get(input, m)?;
                        let out_f = weight.out_features();
                        let out = pool.alloc_out(output, out_f, m, &[input])?;
                        if linear_uses_gpu_for(
                            ctx,
                            weight,
                            &inp,
                            m,
                            out.dtype(),
                            scratch_bytes,
                            f32_scratch_elems,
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
                                &exec.f32_gemm_scratch,
                            )?;
                            p.memory_barrier()?;
                        } else {
                            flush_pass_and_pending(pass, &mut pending)?;
                            dispatch_linear_host(weight, &inp, &out, m)?;
                        }
                        if let Some(b) = bias {
                            let p = open_pass(ctx, pass)?;
                            elementwise::add_bias_rows_bf16(ctx, p, &out, b, m, out_f)?;
                            p.memory_barrier()?;
                        }
                    }
                    LoadedOp::FusedLinear { input, outputs, weight, total_out } => {
                        let inp = pool.get(input, m)?;
                        let mut out_tensors = Vec::with_capacity(outputs.len());
                        for (out_name, out_f) in outputs {
                            out_tensors.push(pool.alloc_out(
                                out_name,
                                *out_f,
                                m,
                                &[input],
                            )?);
                        }
                        dispatch_fused_linear_pass(
                            ctx,
                            pass,
                            pending.as_deref_mut(),
                            weight,
                            &inp,
                            &out_tensors,
                            *total_out,
                            m,
                            exec,
                        )?;
                    }
                    LoadedOp::Rope {
                        q,
                        k,
                        head_dim,
                        num_q_heads,
                        num_kv_heads,
                        rot,
                    } => {
                        let q_t = pool.get(q, m)?;
                        let k_t = pool.get(k, m)?;
                        let q_stride = num_q_heads * head_dim;
                        let k_stride = num_kv_heads * head_dim;
                        let p = open_pass(ctx, pass)?;
                        let mut off = 0usize;
                        for run in runs {
                            let q_v = q_t.view(
                                off * q_stride,
                                &[run.len, *num_q_heads, *head_dim],
                            )?;
                            let k_v = k_t.view(
                                off * k_stride,
                                &[run.len, *num_kv_heads, *head_dim],
                            )?;
                            if !self.spec.rope.traditional {
                                attention::rope_neox(
                                    ctx,
                                    p,
                                    &q_v,
                                    *num_q_heads,
                                    *rot,
                                    run.pos,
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
                                    run.pos,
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
                                    run.pos,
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
                                    run.pos,
                                    self.spec.rope.theta,
                                )?;
                            }
                            off += run.len;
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
                        let q_in =
                            pool.get(q, m)?.view(0, &[m * num_q_heads, *head_dim])?;
                        let q_out = pool
                            .alloc_out(q, num_q_heads * head_dim, m, &[q])?
                            .view(0, &[m * num_q_heads, *head_dim])?;
                        let k_in =
                            pool.get(k, m)?.view(0, &[m * num_kv_heads, *head_dim])?;
                        let k_out = pool
                            .alloc_out(k, num_kv_heads * head_dim, m, &[k])?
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
                        let inp_v = pool
                            .get(input, m)?
                            .view(0, &[m * num_q_heads, 2 * head_dim])?;
                        let width = num_q_heads * head_dim;
                        let q_v = pool
                            .alloc_out(q, width, m, &[input])?
                            .view(0, &[m * num_q_heads, *head_dim])?;
                        let gate_v = pool
                            .alloc_out(gate, width, m, &[input, q])?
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
                        let q_t = pool.get(q, m)?;
                        let kv_inputs = if !*shared_kv {
                            Some((pool.get(k, m)?, pool.get(v, m)?))
                        } else {
                            None
                        };
                        let gate_t = match gate.as_deref() {
                            Some(gn) => Some((gn, pool.get(gn, m)?)),
                            None => None,
                        };
                        let q_stride = num_q_heads * head_dim;
                        let kv_stride = num_kv_heads * head_dim;
                        let out_t = match gate.as_deref() {
                            Some(gn) => {
                                pool.alloc_out(output, q_stride, m, &[q, k, v, gn])?
                            }
                            None => pool.alloc_out(output, q_stride, m, &[q, k, v])?,
                        };

                        // Step A: scatter new K/V tokens for all runs in parallel.
                        if let Some((k_t, v_t)) = kv_inputs {
                            let p = open_pass(ctx, pass)?;
                            let mut off = 0usize;
                            let mut touched: Vec<&Tensor> =
                                Vec::with_capacity(runs.len() * 2);
                            for run in runs {
                                let (kv_k, kv_v) = kv_slot(run.state, *kv_index)?;
                                let k_v = k_t.view(
                                    off * kv_stride,
                                    &[run.len, *num_kv_heads, *head_dim],
                                )?;
                                let v_v = v_t.view(
                                    off * kv_stride,
                                    &[run.len, *num_kv_heads, *head_dim],
                                )?;
                                attention::scatter_kv(ctx, p, kv_k, &k_v, run.pos)?;
                                attention::scatter_kv(ctx, p, kv_v, &v_v, run.pos)?;
                                touched.push(&kv_k.values);
                                touched.push(&kv_v.values);
                                off += run.len;
                            }
                            p.level_barrier(&touched)?;
                        }

                        // Step B: SDPA for each session run.
                        // Route decode and speculative verify rows (m <= MAX_BATCH_ROWS)
                        // through the batched split64 decode kernel (fused gate, bit-exact
                        // with m == 1 decode so speculation matches plain greedy).
                        let need_masked_any = runs.iter().any(|r| {
                            logit_softcap.is_some()
                                || sliding_window.is_some_and(|w| r.pos + r.len > w)
                        });
                        let all_decode_or_verify_unmasked =
                            !need_masked_any && m <= MAX_BATCH_ROWS;
                        let mut gate_fused = false;
                        if all_decode_or_verify_unmasked {
                            let p = open_pass(ctx, pass)?;
                            let mut row_map: [(usize, usize); MAX_BATCH_ROWS] =
                                [(0, 0); MAX_BATCH_ROWS];
                            let mut row_i = 0usize;
                            for (run_idx, run) in runs.iter().enumerate() {
                                for within in 0..run.len {
                                    row_map[row_i] = (run_idx, within);
                                    row_i += 1;
                                }
                            }
                            if let Some((_, ref g_t)) = gate_t {
                                let q_m = q_t.view(0, &[m, *num_q_heads, *head_dim])?;
                                let g_m = g_t.view(0, &[m, *num_q_heads, *head_dim])?;
                                let o_m =
                                    out_t.view(0, &[m, *num_q_heads, *head_dim])?;
                                attention::sdpa_decode_split64_bf16_gated_rows(
                                    ctx,
                                    p,
                                    &q_m,
                                    |r| {
                                        let (run_idx, within) = row_map[r];
                                        let run = &runs[run_idx];
                                        let (kv_k, kv_v) =
                                            kv_slot(run.state, *kv_index)?;
                                        Ok((
                                            kv_k.into(),
                                            kv_v.into(),
                                            run.pos + within + 1,
                                        ))
                                    },
                                    &g_m,
                                    &o_m,
                                    &exec.attn_gated_scratch,
                                    exec.attn_gated_scratch_per_slot,
                                    *scale,
                                    &exec.split_partials,
                                    exec.split_partials_per_slot,
                                    &exec.split_stats,
                                    exec.split_stats_per_slot,
                                )?;
                                gate_fused = true;
                            } else {
                                for (r, &(run_idx, within)) in
                                    row_map[..m].iter().enumerate()
                                {
                                    let run = &runs[run_idx];
                                    let (kv_k, kv_v) = kv_slot(run.state, *kv_index)?;
                                    let q_r = q_t.view(
                                        r * q_stride,
                                        &[*num_q_heads, *head_dim],
                                    )?;
                                    let o_r = out_t.view(
                                        r * q_stride,
                                        &[*num_q_heads, *head_dim],
                                    )?;
                                    let sp = exec.split_partials.view(
                                        r * exec.split_partials_per_slot,
                                        &[exec.split_partials_per_slot],
                                    )?;
                                    let ss = exec.split_stats.view(
                                        r * exec.split_stats_per_slot,
                                        &[exec.split_stats_per_slot],
                                    )?;
                                    attention::sdpa_decode_split64(
                                        ctx,
                                        p,
                                        &q_r,
                                        kv_k,
                                        kv_v,
                                        &o_r,
                                        run.pos + within + 1,
                                        *scale,
                                        (&sp, &ss),
                                    )?;
                                }
                            }
                            p.memory_barrier()?;
                        } else {
                            let p = open_pass(ctx, pass)?;
                            let mut off = 0usize;
                            let mut split_dirty = false;
                            for run in runs {
                                let (kv_k, kv_v) = kv_slot(run.state, *kv_index)?;
                                let q_v = q_t.view(
                                    off * q_stride,
                                    &[run.len, *num_q_heads, *head_dim],
                                )?;
                                let out_v = out_t.view(
                                    off * q_stride,
                                    &[run.len, *num_q_heads, *head_dim],
                                )?;
                                let need_masked_sdpa = logit_softcap.is_some()
                                    || sliding_window
                                        .is_some_and(|w| run.pos + run.len > w);
                                if need_masked_sdpa {
                                    attention::sdpa_masked_bf16(
                                        ctx,
                                        p,
                                        &q_v,
                                        kv_k,
                                        kv_v,
                                        &out_v,
                                        run.pos,
                                        *scale,
                                        *sliding_window,
                                        *logit_softcap,
                                    )?;
                                } else if run.len == 1 {
                                    let len_t = run.pos + 1;
                                    if split_dirty && len_t > attention::SDPA_SPLIT {
                                        p.level_barrier(&[
                                            &exec.split_partials,
                                            &exec.split_stats,
                                        ])?;
                                        split_dirty = false;
                                    }
                                    attention::sdpa_decode(
                                        ctx,
                                        p,
                                        &q_v,
                                        kv_k,
                                        kv_v,
                                        &out_v,
                                        len_t,
                                        *scale,
                                        Some((&exec.split_partials, &exec.split_stats)),
                                    )?;
                                    if len_t > attention::SDPA_SPLIT {
                                        split_dirty = true;
                                    }
                                } else if *head_dim == 256
                                    && *num_q_heads / *num_kv_heads <= 8
                                {
                                    attention::sdpa_prefill(
                                        ctx,
                                        p,
                                        &q_v,
                                        &kv_k.values,
                                        &kv_v.values,
                                        &out_v,
                                        run.pos,
                                        *scale,
                                    )?;
                                } else {
                                    // `sdpa_prefill` requires head_dim == 256; run causal
                                    // `sdpa_decode` per query row for arbitrary head dims.
                                    for t in 0..run.len {
                                        let len_t = run.pos + t + 1;
                                        if split_dirty && len_t > attention::SDPA_SPLIT
                                        {
                                            p.level_barrier(&[
                                                &exec.split_partials,
                                                &exec.split_stats,
                                            ])?;
                                            split_dirty = false;
                                        }
                                        let q_row = q_v.view(
                                            t * q_stride,
                                            &[*num_q_heads, *head_dim],
                                        )?;
                                        let o_row = out_v.view(
                                            t * q_stride,
                                            &[*num_q_heads, *head_dim],
                                        )?;
                                        attention::sdpa_decode(
                                            ctx,
                                            p,
                                            &q_row,
                                            kv_k,
                                            kv_v,
                                            &o_row,
                                            len_t,
                                            *scale,
                                            Some((
                                                &exec.split_partials,
                                                &exec.split_stats,
                                            )),
                                        )?;
                                        if len_t > attention::SDPA_SPLIT {
                                            split_dirty = true;
                                        }
                                    }
                                }
                                off += run.len;
                            }
                            p.memory_barrier()?;
                        }

                        // Step C: optional sigmoid gate over all packed rows at once.
                        if !gate_fused && let Some((gate_name, g_t)) = gate_t {
                            let gated = pool.alloc_out(
                                output,
                                q_stride,
                                m,
                                &[output, gate_name],
                            )?;
                            let o_flat = out_t.view(0, &[m, q_stride])?;
                            let p = open_pass(ctx, pass)?;
                            elementwise::sigmoid_mul_bf16(
                                ctx, p, &g_t, &o_flat, &gated,
                            )?;
                            p.memory_barrier()?;
                        }
                    }
                    LoadedOp::SiluMul { gate, up, output } => {
                        let g = pool.get(gate, m)?;
                        let u = pool.get(up, m)?;
                        let width = g.shape()[1];
                        let out = pool.alloc_out(output, width, m, &[gate, up])?;
                        let p = open_pass(ctx, pass)?;
                        elementwise::silu_mul_bf16(ctx, p, &g, &u, &out)?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::GeluMul { gate, up, output } => {
                        let g = pool.get(gate, m)?;
                        let u = pool.get(up, m)?;
                        let width = g.shape()[1];
                        let out = pool.alloc_out(output, width, m, &[gate, up])?;
                        let p = open_pass(ctx, pass)?;
                        elementwise::gelu_mul_bf16(ctx, p, &g, &u, &out)?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::SigmoidMul { input, gate, output } => {
                        let inp = pool.get(input, m)?;
                        let g = pool.get(gate, m)?;
                        let width = inp.shape()[1];
                        let out = pool.alloc_out(output, width, m, &[input, gate])?;
                        let p = open_pass(ctx, pass)?;
                        elementwise::sigmoid_mul_bf16(ctx, p, &g, &inp, &out)?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::SquaredRelu { input, output, tanh_clamp_scale } => {
                        let inp = pool.get(input, m)?;
                        let width = inp.shape()[1];
                        let out = pool.alloc_out(output, width, m, &[input])?;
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
                        let inp = pool.get(input, m)?;
                        let out = pool.alloc_out(output, h, m, &[input])?;
                        #[cfg(target_os = "linux")]
                        let ane_gdn = match (
                            ane_active,
                            exec.ane.as_ref(),
                            ane_ring.0.as_mut(),
                        ) {
                            (Some(ane), Some(ane_sc), Some(ring))
                                if ane.has_mixer_layer(layer_idx) =>
                            {
                                Some(AneGdnCtx {
                                    ane,
                                    layer_idx,
                                    ring,
                                    scratch: ane_sc,
                                })
                            }
                            _ => None,
                        };
                        run_gdn_block_layout(
                            ctx,
                            pass,
                            gdn,
                            runs,
                            self.kv_shapes.len(),
                            *gdn_index,
                            &inp,
                            &out,
                            m,
                            h,
                            &exec.dequant_scratch,
                            &exec.f32_gemm_scratch,
                            exec.gdn.as_ref(),
                            snap_row,
                            gdn_replay,
                            #[cfg(target_os = "linux")]
                            ane_gdn,
                        )?;
                    }
                    LoadedOp::Add { a, b, output } => {
                        let mut fused_handled = false;
                        if a != b && (output == a || output == b) {
                            let (x_name, addend_name) =
                                if output == a { (a, b) } else { (b, a) };
                            let next_same_layer = layer.ops.get(op_idx + 1);
                            let next_cross_layer = if op_idx + 1 == layer.ops.len() {
                                self.layers
                                    .get(layer_idx + 1)
                                    .and_then(|nl| nl.ops.first())
                            } else {
                                None
                            };
                            if let Some(LoadedOp::RmsNorm {
                                input: norm_in,
                                output: norm_out,
                                weight,
                                eps,
                                w_bias,
                            }) = next_same_layer.or(next_cross_layer)
                                && norm_in == x_name
                                && norm_out != x_name
                                && norm_out != addend_name
                            {
                                let x_t = pool.get(x_name, m)?;
                                let add_t = pool.get(addend_name, m)?;
                                let width = x_t.shape()[1];
                                if width == add_t.shape()[1]
                                    && !same_binding(&x_t, &add_t)
                                    && x_t.dtype() == DType::BF16
                                    && add_t.dtype() == DType::BF16
                                    && weight.dtype() == DType::BF16
                                    && weight.numel() == width
                                {
                                    // `x_t` is updated in place; keep `x_name` bound to its slot.
                                    let out_t = pool.alloc_out(
                                        norm_out,
                                        width,
                                        m,
                                        &[x_name, addend_name],
                                    )?;
                                    ensure!(
                                        !same_binding(&out_t, &x_t)
                                            && !same_binding(&out_t, &add_t),
                                        "add_rmsnorm_bf16 output aliases an input"
                                    );
                                    let p = open_pass(ctx, pass)?;
                                    norm::add_rmsnorm_bf16(
                                        ctx, p, &x_t, &add_t, weight, &out_t, *eps,
                                        *w_bias,
                                    )?;
                                    p.memory_barrier()?;
                                    if next_same_layer.is_some() {
                                        op_idx += 2;
                                    } else {
                                        skip_first_norm = true;
                                        op_idx += 1;
                                    }
                                    fused_handled = true;
                                }
                            } else if layer_idx + 1 == self.layers.len()
                                && op_idx + 1 == layer.ops.len()
                                && x_name == "x"
                                && logits_mode != LogitsMode::None
                                && (m == 1 || logits_mode == LogitsMode::All)
                            {
                                let x_t = pool.get(x_name, m)?;
                                let add_t = pool.get(addend_name, m)?;
                                let width = x_t.shape()[1];
                                if width == h
                                    && add_t.shape()[1] == h
                                    && !same_binding(&x_t, &add_t)
                                    && x_t.dtype() == DType::BF16
                                    && add_t.dtype() == DType::BF16
                                    && self.final_norm.dtype() == DType::BF16
                                    && self.final_norm.numel() == h
                                {
                                    let norm_out_t = if logits_mode == LogitsMode::All {
                                        exec.final_norm_out_batch.view(0, &[m, h])?
                                    } else {
                                        exec.final_norm_out.view(0, &[1, h])?
                                    };
                                    ensure!(
                                        !same_binding(&norm_out_t, &x_t)
                                            && !same_binding(&norm_out_t, &add_t),
                                        "final add_rmsnorm_bf16 output aliases an input"
                                    );
                                    let p = open_pass(ctx, pass)?;
                                    norm::add_rmsnorm_bf16(
                                        ctx,
                                        p,
                                        &x_t,
                                        &add_t,
                                        &self.final_norm,
                                        &norm_out_t,
                                        self.spec.dims.rms_norm_eps,
                                        final_norm_w_bias,
                                    )?;
                                    p.memory_barrier()?;
                                    final_norm_done = true;
                                    op_idx += 1;
                                    fused_handled = true;
                                }
                            }
                        }
                        if fused_handled {
                            continue;
                        }
                        let ta = pool.get(a, m)?;
                        let tb = pool.get(b, m)?;
                        let width = ta.shape()[1];
                        let out = pool.alloc_out(output, width, m, &[a, b])?;
                        let p = open_pass(ctx, pass)?;
                        elementwise::add_bf16(ctx, p, &ta, &tb, &out)?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::Scale { input, output, factor } => {
                        let inp = pool.get(input, m)?;
                        let width = inp.shape()[1];
                        let out = pool.alloc_out(output, width, m, &[input])?;
                        let p = open_pass(ctx, pass)?;
                        elementwise::scale_bf16(ctx, p, &inp, &out, *factor)?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::MoeBlock { input, output, moe: m_cfg } => {
                        let inp = pool.get(input, m)?;
                        let out = pool.alloc_out(output, h, m, &[input])?;
                        run_moe_block(
                            ctx,
                            pass,
                            m_cfg,
                            &inp,
                            &out,
                            m,
                            h,
                            &exec.dequant_scratch,
                            &exec.f32_gemm_scratch,
                            exec.moe.as_ref().context("MoE scratch missing")?,
                        )?;
                    }
                }
                op_idx += 1;
            }
            if let (Some(df), Some((dst_aux, skip, count))) =
                (&self.dflash2, dflash2_aux)
                && let Some(tap) =
                    df.config.target_layer_ids.iter().position(|&t| t == layer_idx)
            {
                let x_t = pool.get("x", m)?;
                let p = open_pass(ctx, pass)?;
                crate::kernels::dflash2::pack_aux_hc_mean_bf16(
                    ctx,
                    p,
                    &x_t,
                    dst_aux,
                    h,
                    1,
                    df.config.target_layer_ids.len(),
                    tap,
                    skip,
                    count,
                )?;
                p.level_barrier(&[dst_aux])?;
            }
            if pipeline_every > 0
                && (layer_idx + 1).is_multiple_of(pipeline_every)
                && layer_idx + 1 < self.layers.len()
                && let (Some(q), Some(p)) = (pending.as_deref_mut(), pass.take())
            {
                while q.len() >= 2 {
                    q.pop_front().context("in-flight prefill pass")?.wait()?;
                }
                q.push_back(p.commit()?);
                // Immediately open the next pass so `pass` is never `None` while
                // `pending` is non-empty: if any downstream helper hits a host
                // fallback and calls `flush_pass(pass)`, committing and waiting on
                // this pass orders after every earlier pass in `pending`.
                let _ = open_pass(ctx, pass)?;
            }
        }

        // 3. Final norm + lm_head -> F32 logits (and optional MTP hidden rows).
        let logits_res = match logits_mode {
            LogitsMode::None => {
                if let Some(dst) = mtp_hidden_out {
                    let x_final = pool.get("x", m)?;
                    let dst_v = dst.view(0, &[m, h])?;
                    let p = open_pass(ctx, pass)?;
                    norm::rmsnorm_bf16(
                        ctx,
                        p,
                        &x_final,
                        &self.final_norm,
                        &dst_v,
                        self.spec.dims.rms_norm_eps,
                        final_norm_w_bias,
                    )?;
                    p.level_barrier(&[&dst_v])?;
                }
                Ok(())
            }
            LogitsMode::Last => {
                if let Some(dst) = mtp_hidden_out {
                    let dst_v = dst.view(0, &[m, h])?;
                    if !final_norm_done {
                        let x_final = pool.get("x", m)?;
                        let p = open_pass(ctx, pass)?;
                        norm::rmsnorm_bf16(
                            ctx,
                            p,
                            &x_final,
                            &self.final_norm,
                            &dst_v,
                            self.spec.dims.rms_norm_eps,
                            final_norm_w_bias,
                        )?;
                        p.level_barrier(&[&dst_v])?;
                        let last_src = dst_v.view((m - 1) * h, &[1, h])?;
                        elementwise::copy_words(
                            ctx,
                            p,
                            &last_src,
                            &exec.final_norm_out,
                        )?;
                        p.level_barrier(&[&exec.final_norm_out])?;
                        final_norm_done = true;
                    } else {
                        // Fused final norm (m == 1) wrote only `exec.final_norm_out`.
                        let p = open_pass(ctx, pass)?;
                        elementwise::copy_words(
                            ctx,
                            p,
                            &exec.final_norm_out,
                            &dst_v,
                        )?;
                    }
                }
                if !final_norm_done {
                    let x_final = pool.get("x", m)?;
                    let x_last = x_final.view((m - 1) * h, &[1, h])?;
                    let p = open_pass(ctx, pass)?;
                    norm::rmsnorm_bf16(
                        ctx,
                        p,
                        &x_last,
                        &self.final_norm,
                        &exec.final_norm_out,
                        self.spec.dims.rms_norm_eps,
                        final_norm_w_bias,
                    )?;
                    p.level_barrier(&[&exec.final_norm_out])?;
                }
                let out_view = logits_buf.view(0, &[1, vocab])?;
                self.project_logits_pass(
                    ctx,
                    pass,
                    &exec.final_norm_out,
                    &out_view,
                    1,
                    exec,
                )?;
                self.apply_logit_post_pass(ctx, pass, &out_view)
            }
            LogitsMode::All => {
                let norm_out = exec.final_norm_out_batch.view(0, &[m, h])?;
                if !final_norm_done {
                    let x_final = pool.get("x", m)?;
                    let p = open_pass(ctx, pass)?;
                    norm::rmsnorm_bf16(
                        ctx,
                        p,
                        &x_final,
                        &self.final_norm,
                        &norm_out,
                        self.spec.dims.rms_norm_eps,
                        final_norm_w_bias,
                    )?;
                    p.level_barrier(&[&norm_out])?;
                }
                if let Some(dst) = mtp_hidden_out {
                    let dst_v = dst.view(0, &[m, h])?;
                    let p = open_pass(ctx, pass)?;
                    elementwise::copy_words(ctx, p, &norm_out, &dst_v)?;
                }
                let out_view = logits_buf.view(0, &[m, vocab])?;
                self.project_logits_pass(ctx, pass, &norm_out, &out_view, m, exec)?;
                let flat_logits = logits_buf.view(0, &[m * vocab])?;
                self.apply_logit_post_pass(ctx, pass, &flat_logits)
            }
        };
        #[cfg(target_os = "linux")]
        if is_short && let Some(p) = pass.as_ref() {
            p.set_short();
        }
        #[cfg(target_os = "linux")]
        if let Err(e) = ane_ring.finish(pass) {
            return logits_res.and(Err(e));
        }
        let _ = is_short;
        logits_res
    }

    fn project_logits_pass<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: &mut Option<ComputePass<'a>>,
        norm_in: &Tensor,
        logits_out: &Tensor,
        m: usize,
        exec: &ExecScratch,
    ) -> Result<()> {
        let h = self.spec.dims.hidden_size;
        let vocab = self.spec.dims.vocab_size;
        match &self.lm_head {
            Some(w) => dispatch_linear_pass(
                ctx,
                pass,
                w,
                norm_in,
                logits_out,
                m,
                &exec.dequant_scratch,
                &exec.f32_gemm_scratch,
            ),
            None => match &self.embed {
                EmbedTable::Affine(qw) => {
                    let lw = LinearWeights::Affine(qw.clone());
                    dispatch_linear_pass(
                        ctx,
                        pass,
                        &lw,
                        norm_in,
                        logits_out,
                        m,
                        &exec.dequant_scratch,
                        &exec.f32_gemm_scratch,
                    )
                }
                EmbedTable::Bf16(table) => {
                    let q = QWeight::new(table.clone(), GgmlType::Bf16, h, vocab)?;
                    let lw = LinearWeights::Gguf(GgufLinear { parts: vec![q] });
                    dispatch_linear_pass(
                        ctx,
                        pass,
                        &lw,
                        norm_in,
                        logits_out,
                        m,
                        &exec.dequant_scratch,
                        &exec.f32_gemm_scratch,
                    )
                }
                EmbedTable::Gguf(q) => {
                    let lw = LinearWeights::Gguf(GgufLinear { parts: vec![q.clone()] });
                    dispatch_linear_pass(
                        ctx,
                        pass,
                        &lw,
                        norm_in,
                        logits_out,
                        m,
                        &exec.dequant_scratch,
                        &exec.f32_gemm_scratch,
                    )
                }
            },
        }
    }

    fn apply_logit_post_pass<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: &mut Option<ComputePass<'a>>,
        logits: &Tensor,
    ) -> Result<()> {
        let scale = self.spec.embeddings.logit_scale;
        let cap = self.spec.embeddings.logit_softcap.filter(|&c| c > 0.0);
        if scale.is_some() || cap.is_some() {
            let p = open_pass(ctx, pass)?;
            elementwise::scale_softcap_f32(
                ctx,
                p,
                logits,
                scale.unwrap_or(1.0),
                cap.unwrap_or(0.0),
            )?;
            p.memory_barrier()?;
        }
        Ok(())
    }
}

fn exec_scratch_caps(
    ctx: &MetalContext,
    graph: &LoadedGraph,
    max_m: usize,
) -> (usize, usize) {
    let mut dequant_bytes = graph.max_dequant_elems.max(1).saturating_mul(2);
    #[cfg(target_os = "linux")]
    if ctx.matrix16_int8() && graph.max_linear_k > 0 {
        let k_q4 = (graph.max_linear_k + 255) & !255;
        let k_q8 = (graph.max_linear_k + 31) & !31;
        if let Some(need) = qwen_gguf::gemm_q4_k_i8_scratch_bytes(max_m, k_q4) {
            dequant_bytes = dequant_bytes.max(need);
        }
        if let Some(need) = qwen_gguf::gemm_q8_0_i8_scratch_bytes(max_m, k_q8) {
            dequant_bytes = dequant_bytes.max(need);
        }
    }
    let f32_gemm_elems = if ctx.matrix_units() && graph.max_out_features > 0 {
        max_m.saturating_mul(graph.max_out_features).max(1)
    } else {
        1
    };
    (dequant_bytes, f32_gemm_elems)
}

fn moe_experts_use_gpu(
    ctx: &MetalContext,
    moe: &LoadedMoe,
    moe_cfg: &MoeScratchCfg,
    m: usize,
    h: usize,
) -> bool {
    #[cfg(target_os = "linux")]
    {
        let ext_ok = matches!(
            (&moe.expert_gate, &moe.expert_up, &moe.expert_down),
            (
                LinearWeights::Affine(g),
                LinearWeights::Affine(u),
                LinearWeights::Affine(d),
            ) if g.mode() == QuantMode::Affine
                && u.mode() == QuantMode::Affine
                && d.mode() == QuantMode::Affine
                && matches!(g.bits, 2 | 3 | 5 | 6)
                && u.bits == g.bits
                && u.group_size == g.group_size
                && matches!(d.bits, 2 | 3 | 5 | 6)
                && matches!(g.group_size, 32 | 64 | 128)
                && matches!(d.group_size, 32 | 64 | 128)
        );
        if ext_ok {
            return true;
        }
    }
    let affine_ok = m == 1
        && matches!(
            (&moe.expert_gate, &moe.expert_up, &moe.expert_down),
            (
                LinearWeights::Affine(g),
                LinearWeights::Affine(u),
                LinearWeights::Affine(d),
            ) if g.mode() == QuantMode::Affine
                && u.mode() == QuantMode::Affine
                && d.mode() == QuantMode::Affine
                && if cfg!(target_os = "linux") {
                    g.bits == u.bits && g.bits == d.bits && matches!(g.bits, 4 | 8)
                } else {
                    g.bits == 4 && u.bits == 4 && d.bits == 4
                }
                && g.group_size.is_multiple_of(32)
                && u.group_size.is_multiple_of(32)
                && d.group_size.is_multiple_of(32)
        );
    if affine_ok {
        return true;
    }
    if let (LinearWeights::Gguf(g), LinearWeights::Gguf(u), LinearWeights::Gguf(d)) =
        (&moe.expert_gate, &moe.expert_up, &moe.expert_down)
        && g.parts.len() == 1
        && u.parts.len() == 1
        && d.parts.len() == 1
    {
        let (gq, uq, dq) = (&g.parts[0], &u.parts[0], &d.parts[0]);
        let e = moe.num_experts;
        let k = moe.top_k;
        let inter = moe.intermediate_size;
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
        let group_ok = moe_cfg
            .gguf_groups
            .iter()
            .any(|&(top_k, _ex, dc, hi)| dc == dq.cols && hi == h && top_k >= k);
        let grouped_cmat = m > 1
            && shapes_match
            && e <= 512
            && ctx.matrix_units()
            && qwen_gguf::moe_grouped_supports(gq.ty, dq.ty)
            && gq.cols.is_multiple_of(64)
            && dq.cols.is_multiple_of(64)
            && inter.is_multiple_of(32)
            && h.is_multiple_of(64)
            && group_ok;
        let grouped_sgemm = m > 1
            && shapes_match
            && e <= 512
            && !ctx.matrix_units()
            && qwen_gguf::moe_grouped_sgemm_supports(gq.ty, dq.ty)
            && gq.cols.is_multiple_of(32)
            && dq.cols.is_multiple_of(32)
            && group_ok;
        let ungrouped_ok = shapes_match
            && gguf_moe_gate_up_supports(gq.ty)
            && gguf_moe_down_supports(dq.ty)
            && gq.cols.is_multiple_of(32)
            && inter.is_multiple_of(32);
        return grouped_cmat || grouped_sgemm || ungrouped_ok;
    }
    false
}

fn gpu_embed_gguf_ok(q: &QWeight) -> bool {
    matches!(
        q.ty,
        GgmlType::Bf16
            | GgmlType::Q8_0
            | GgmlType::Q6K
            | GgmlType::Q5K
            | GgmlType::Q4K
            | GgmlType::Iq4Nl
    ) && (q.ty == GgmlType::Bf16 || q.cols.is_multiple_of(32))
}

fn gpu_embed_affine_ok(qw: &QuantWeights) -> bool {
    if qw.mode() != QuantMode::Affine || qw.group_size == 0 {
        return false;
    }
    let k = qw.in_features();
    if !k.is_multiple_of(qw.group_size) {
        return false;
    }
    match qw.bits {
        4 | 8 => {
            qw.group_size.is_multiple_of(128 / qw.bits)
                && (!cfg!(target_os = "linux") || qw.group_size.is_power_of_two())
                && k.is_multiple_of(32 / qw.bits)
        }
        2 | 3 | 5 | 6 => matches!(qw.group_size, 32 | 64 | 128),
        _ => false,
    }
}

fn embed_affine_host(
    qw: &QuantWeights,
    tokens: &[u32],
    h: usize,
    x_init: &Tensor,
) -> Result<()> {
    let m = tokens.len();
    let mut host_buf = vec![bf16::from_f32(0.0); m * h];
    for (r, &tok) in tokens.iter().enumerate() {
        ensure!(
            (tok as usize) < qw.out_features(),
            "token id {tok} out of vocab {}",
            qw.out_features()
        );
        dequant_affine_row_into(qw, tok as usize, &mut host_buf[r * h..(r + 1) * h])?;
    }
    x_init.write_bytes(bytemuck::cast_slice(&host_buf))
}

fn embed_gguf_host(
    q: &QWeight,
    tokens: &[u32],
    h: usize,
    x_init: &Tensor,
) -> Result<()> {
    let m = tokens.len();
    let mut host_buf = vec![bf16::from_f32(0.0); m * h];
    let mut row_f32 = vec![0.0f32; h];
    for (r, &tok) in tokens.iter().enumerate() {
        ensure!((tok as usize) < q.rows, "token id {tok} out of vocab {}", q.rows);
        let start = (tok as usize) * q.row_bytes;
        let raw = &q.t.raw_bytes()[start..start + q.row_bytes];
        gguf::dequantize(q.ty, raw, &mut row_f32)?;
        for (dst, &src) in host_buf[r * h..(r + 1) * h].iter_mut().zip(&row_f32) {
            *dst = bf16::from_f32(src);
        }
    }
    x_init.write_bytes(bytemuck::cast_slice(&host_buf))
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

fn flush_pass_and_pending(
    pass: &mut Option<ComputePass<'_>>,
    pending: &mut Option<
        &mut std::collections::VecDeque<crate::metal::PendingPass<'_>>,
    >,
) -> Result<()> {
    if let Some(q) = pending.as_deref_mut() {
        while let Some(p) = q.pop_front() {
            p.wait()?;
        }
    }
    flush_pass(pass)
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
        let plans = graph.state_plans();
        let state = UnifiedState::new(&ctx, &plans, max_seq, max_seq, false)?;
        let exec = ExecScratch::new(&ctx, &graph, max_seq)?;
        let logits_buf =
            Tensor::zeros(&ctx, &[1, graph.spec.dims.vocab_size], DType::F32)?;

        Ok(Self { ctx, graph, max_seq, state, exec, logits_buf })
    }

    /// The loaded [`ModelGraphSpec`].
    pub fn spec(&self) -> &ModelGraphSpec {
        &self.graph.spec
    }

    /// Number of unique attention KV caches allocated by this runner.
    pub fn kv_layer_count(&self) -> usize {
        self.graph.kv_shapes.len()
    }

    /// Number of recurrent Gated DeltaNet states allocated by this runner.
    pub fn gdn_layer_count(&self) -> usize {
        self.graph.gdn_shapes.len()
    }

    /// Configured KV-cache capacity.
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Resets KV position and recurrent GDN states to zero for a new sequence.
    pub fn reset(&mut self) {
        let _ = self.state.reset();
    }

    /// Exact KV truncation back to `pos` (clamped to current position).
    /// Note: models with recurrent GDN layers cannot rewind via truncation;
    /// use [`Self::reset`] for those.
    pub fn truncate(&mut self, pos: usize) {
        self.state.truncate(pos);
    }

    /// Current sequence position (number of cached tokens).
    pub fn position(&self) -> usize {
        self.state.pos()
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
            self.state.pos() + tokens.len() <= self.max_seq,
            "prefill ({} + {}) exceeds max_seq {}",
            self.state.pos(),
            tokens.len(),
            self.max_seq
        );
        let chunk_sz = cfg.chunk_size.clamp(1, self.exec.max_m);
        let target_pos = self.state.pos() + tokens.len();
        for chunk in tokens.chunks(chunk_sz) {
            let is_last = self.state.pos() + chunk.len() == target_pos;
            self.graph.forward_chunk(
                &self.ctx,
                &mut self.state,
                &self.exec,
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
            self.state.pos() < self.max_seq,
            "decode position {} exceeds max_seq {}",
            self.state.pos(),
            self.max_seq
        );
        self.graph.forward_chunk(
            &self.ctx,
            &mut self.state,
            &self.exec,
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
    gguf: &Gguf,
    mapped: &gguf::Mapped,
    name: &str,
    out_rows: usize,
    in_cols: usize,
) -> Result<QWeight> {
    let resolved = resolve_gguf_name(gguf, name);
    let (_, _, info) = mapped.get(&resolved)?;
    ensure!(
        info.row_len() == in_cols && info.rows() == out_rows,
        "GGUF tensor {resolved}: [{}, {}] != expected [{in_cols}, {out_rows}]",
        info.row_len(),
        info.rows()
    );
    mapped.q(&resolved)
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

/// Validates the companion Qwen3.5/3.6 MTP block (`blk.<il>`) in `g`:
/// required tensors present, expected ggml dimensions, supported types,
/// 32-byte offset alignment, and matching routed-expert gate/up types.
fn validate_mtp_gguf(
    g: &Gguf,
    c: &crate::qwen36::config::Config,
    il: usize,
) -> Result<()> {
    const ALIGNMENT: u64 = 32;
    const F32: &[GgmlType] = &[GgmlType::F32];
    const DENSE: &[GgmlType] = &[
        GgmlType::Q8_0,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Iq4Nl,
        GgmlType::Bf16,
    ];
    let check_spec = |name: String, dims: &[usize], types: &[GgmlType]| -> Result<()> {
        let t = g.require(&name)?;
        let expected: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
        ensure!(
            t.dims == expected,
            "tensor {name} has dimensions {:?}, MTP needs {expected:?}",
            t.dims
        );
        ensure!(
            types.contains(&t.ty),
            "tensor {name} is {}, MTP kernels expect one of {:?}",
            t.ty.name(),
            types.iter().map(|ty| ty.name()).collect::<Vec<_>>()
        );
        ensure!(
            t.offset.is_multiple_of(ALIGNMENT),
            "tensor {name} is at offset {}, not a multiple of {ALIGNMENT}",
            t.offset
        );
        Ok(())
    };
    let h = c.hidden;
    let n = |s: &str| format!("blk.{il}.{s}");
    check_spec(n("attn_norm.weight"), &[h], F32)?;
    check_spec(n("post_attention_norm.weight"), &[h], F32)?;
    check_spec(n("attn_q.weight"), &[h, c.q_gate()], DENSE)?;
    check_spec(n("attn_k.weight"), &[h, c.kv_width()], DENSE)?;
    check_spec(n("attn_v.weight"), &[h, c.kv_width()], DENSE)?;
    check_spec(n("attn_q_norm.weight"), &[c.head_dim], F32)?;
    check_spec(n("attn_k_norm.weight"), &[c.head_dim], F32)?;
    check_spec(n("attn_output.weight"), &[c.n_head * c.head_dim, h], DENSE)?;
    if c.is_moe() {
        check_spec(n("ffn_gate_inp.weight"), &[h, c.n_expert], F32)?;
        check_spec(
            n("ffn_gate_exps.weight"),
            &[h, c.ff_expert, c.n_expert],
            DENSE,
        )?;
        check_spec(
            n("ffn_up_exps.weight"),
            &[h, c.ff_expert, c.n_expert],
            DENSE,
        )?;
        check_spec(
            n("ffn_down_exps.weight"),
            &[c.ff_expert, h, c.n_expert],
            DENSE,
        )?;
        check_spec(n("ffn_gate_inp_shexp.weight"), &[h], F32)?;
        check_spec(n("ffn_gate_shexp.weight"), &[h, c.ff_shared], DENSE)?;
        check_spec(n("ffn_up_shexp.weight"), &[h, c.ff_shared], DENSE)?;
        check_spec(n("ffn_down_shexp.weight"), &[c.ff_shared, h], DENSE)?;
        let g_ty = g.require(&n("ffn_gate_exps.weight"))?.ty;
        let u_ty = g.require(&n("ffn_up_exps.weight"))?.ty;
        ensure!(
            g_ty == u_ty,
            "MTP expert gate ({}) and up ({}) types must match",
            g_ty.name(),
            u_ty.name()
        );
    } else {
        check_spec(n("ffn_gate.weight"), &[h, c.ff_dense], DENSE)?;
        check_spec(n("ffn_up.weight"), &[h, c.ff_dense], DENSE)?;
        check_spec(n("ffn_down.weight"), &[c.ff_dense, h], DENSE)?;
    }
    check_spec(n("nextn.eh_proj.weight"), &[2 * h, h], DENSE)?;
    for s in ["enorm", "hnorm", "shared_head_norm"] {
        check_spec(n(&format!("nextn.{s}.weight")), &[h], F32)?;
    }
    Ok(())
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

fn is_plain_bf16_linear(w: &LinearWeights) -> bool {
    matches!(w, LinearWeights::Gguf(gw) if gw.parts.len() == 1 && gw.parts[0].ty == GgmlType::Bf16)
}

/// Reads a BF16, F16, or F32 safetensors tensor directly into host `Vec<f32>`
/// without losing precision to a BF16 round-trip.
fn load_f32_vec(loader: &Loader<'_>, name: &str) -> Result<Vec<f32>> {
    let resolved = if loader.checkpoint().meta(name).is_some() {
        name.to_string()
    } else {
        format!("{name}.weight")
    };
    loader.mark_consumed(&resolved);
    let ckpt = loader.checkpoint();
    let meta = ckpt
        .meta(&resolved)
        .with_context(|| format!("tensor {resolved} not in checkpoint"))?;
    let bytes = ckpt.read(&resolved)?;
    match meta.dtype {
        SafetensorsDType::F32 => Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()),
        SafetensorsDType::BF16 => Ok(bytes
            .chunks_exact(2)
            .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect()),
        SafetensorsDType::F16 => Ok(bytes
            .chunks_exact(2)
            .map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect()),
        ref other => {
            bail!("{resolved} has dtype {other:?}, expected BF16, F16, or F32")
        }
    }
}

/// Loads an MLX quantized linear weight, or widens an unquantized BF16/F16/F32
/// matrix to `GgmlType::F32` (matching `src/qwen36/mlx.rs` for MoE routers and
/// `shared_expert_gate`).
fn load_linear_f32_or_affine(
    ctx: &MetalContext,
    loader: &Loader<'_>,
    base: &str,
    out_rows: usize,
    in_cols: usize,
) -> Result<LinearWeights> {
    if loader.checkpoint().meta(&format!("{base}.scales")).is_some() {
        let lw = loader.linear(&[base], in_cols)?;
        ensure!(
            lw.out_features() == out_rows && lw.in_features() == in_cols,
            "{base}: loaded [{}, {}] != expected [{out_rows}, {in_cols}]",
            lw.out_features(),
            lw.in_features()
        );
        return Ok(lw);
    }
    let w_name = format!("{base}.weight");
    let meta = loader
        .checkpoint()
        .meta(&w_name)
        .with_context(|| format!("missing tensor {w_name}"))?;
    ensure!(
        meta.shape.len() >= 2,
        "{w_name} shape {:?} must have rank >= 2",
        meta.shape
    );
    let rows: usize = meta.shape[..meta.shape.len() - 1].iter().product();
    let cols = *meta.shape.last().context("rank >= 2")?;
    ensure!(
        rows == out_rows && cols == in_cols,
        "{w_name}: [{rows}, {cols}] != expected [{out_rows}, {in_cols}]"
    );
    let vals = load_f32_vec(loader, &w_name)?;
    let t = Tensor::from_f32(ctx, &vals, &[out_rows, in_cols])?;
    let q = QWeight::new(t, GgmlType::F32, in_cols, out_rows)?;
    Ok(LinearWeights::Gguf(GgufLinear { parts: vec![q] }))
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
        let w_name = format!("{}.weight", bases[0]);
        let meta = loader
            .checkpoint()
            .meta(&w_name)
            .with_context(|| format!("missing tensor {w_name}"))?;
        if meta.dtype == SafetensorsDType::F32 {
            ensure!(
                meta.shape.len() >= 2,
                "{w_name} shape {:?} must have rank >= 2",
                meta.shape
            );
            let rows: usize = meta.shape[..meta.shape.len() - 1].iter().product();
            let cols = *meta.shape.last().context("rank >= 2")?;
            ensure!(
                rows == out_rows && cols == in_cols,
                "{w_name}: [{rows}, {cols}] != expected [{out_rows}, {in_cols}]"
            );
            loader.mark_consumed(&w_name);
            let raw = loader.checkpoint().read(&w_name)?;
            ensure!(
                raw.len() == out_rows * in_cols * 4,
                "{w_name}: byte len {} != expected {}",
                raw.len(),
                out_rows * in_cols * 4
            );
            let t = Tensor::from_bytes(ctx, &raw, &[out_rows, in_cols], DType::F32)?;
            let q = QWeight::new(t, GgmlType::F32, in_cols, out_rows)?;
            return Ok(LinearWeights::Gguf(GgufLinear { parts: vec![q] }));
        }
        if meta.shape.len() > 2
            && matches!(meta.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16)
        {
            let rows: usize = meta.shape[..meta.shape.len() - 1].iter().product();
            let cols = *meta.shape.last().context("rank >= 2")?;
            ensure!(
                rows == out_rows && cols == in_cols,
                "{w_name}: [{rows}, {cols}] != expected [{out_rows}, {in_cols}]"
            );
            let t = loader.tensor_bf16(&w_name)?.view(0, &[out_rows, in_cols])?;
            let q = QWeight::new(t, GgmlType::Bf16, in_cols, out_rows)?;
            return Ok(LinearWeights::Gguf(GgufLinear { parts: vec![q] }));
        }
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

fn permute_tensor_rows(
    ctx: &MetalContext,
    src: &Tensor,
    start_row: usize,
    k_heads: usize,
    v_heads: usize,
    head_dim: usize,
) -> Result<Tensor> {
    if v_heads == k_heads {
        return Ok(src.clone());
    }
    let shape = src.shape();
    let total_rows = shape[0];
    ensure!(total_rows > 0, "cannot permute 0 rows");
    let row_bytes = src.byte_len() / total_rows;
    let out = crate::qwen36::mlx::permute_head_rows_bytes(
        src.contents(),
        total_rows,
        row_bytes,
        start_row,
        k_heads,
        v_heads,
        head_dim,
    )?;
    Tensor::from_bytes(ctx, &out, shape, src.dtype())
}

fn permute_tensor_cols(
    ctx: &MetalContext,
    src: &Tensor,
    k_heads: usize,
    v_heads: usize,
    head_dim: usize,
    logical_cols: usize,
) -> Result<Tensor> {
    if v_heads == k_heads {
        return Ok(src.clone());
    }
    ensure!(
        src.shape().len() == 2,
        "column permute expects 2D tensor, got {:?}",
        src.shape()
    );
    ensure!(
        logical_cols == v_heads * head_dim,
        "column permute logical_cols {logical_cols} != {v_heads} * {head_dim}"
    );
    let rows = src.shape()[0];
    let stored_cols = src.shape()[1];
    ensure!(
        stored_cols.is_multiple_of(v_heads),
        "stored column count {stored_cols} not divisible by v_heads={v_heads}"
    );
    let head_bytes = (stored_cols / v_heads) * src.dtype().size();
    let out = crate::qwen36::mlx::permute_head_cols_bytes(
        src.contents(),
        rows,
        k_heads,
        v_heads,
        head_bytes,
    )?;
    Tensor::from_bytes(ctx, &out, src.shape(), src.dtype())
}

#[allow(clippy::too_many_arguments)]
fn can_permute_gdn_to_tiled(
    qkv: &LinearWeights,
    gate: &LinearWeights,
    alpha: &LinearWeights,
    beta: &LinearWeights,
    out: &LinearWeights,
    k_heads: usize,
    v_heads: usize,
    head_dim: usize,
    conv_kernel: usize,
) -> bool {
    if head_dim != qwen36::GDN_DIM
        || conv_kernel != 4
        || k_heads == 0
        || !v_heads.is_multiple_of(k_heads)
    {
        return false;
    }
    if v_heads == k_heads {
        return true;
    }
    if !head_dim.is_multiple_of(32) {
        return false;
    }
    let row_ok = |w: &LinearWeights| match w {
        LinearWeights::Affine(_) => true,
        LinearWeights::Gguf(gw) => {
            gw.parts.len() == 1
                && matches!(
                    gw.parts[0].ty,
                    GgmlType::Bf16 | GgmlType::F16 | GgmlType::F32
                )
        }
    };
    let out_ok = match out {
        LinearWeights::Affine(qw) => {
            head_dim.is_multiple_of(qw.group_size)
                && qw.codes.shape().len() == 2
                && qw.codes.shape()[1].is_multiple_of(v_heads)
                && qw.scales.shape().len() == 2
                && qw.scales.shape()[1].is_multiple_of(v_heads)
                && (qw.biases.numel() == 0
                    || (qw.biases.shape().len() == 2
                        && qw.biases.shape()[1].is_multiple_of(v_heads)))
        }
        LinearWeights::Gguf(gw) => {
            gw.parts.len() == 1
                && matches!(
                    gw.parts[0].ty,
                    GgmlType::Bf16 | GgmlType::F16 | GgmlType::F32
                )
                && gw.parts[0].row_bytes.is_multiple_of(v_heads)
        }
    };
    row_ok(qkv) && row_ok(gate) && row_ok(alpha) && row_ok(beta) && out_ok
}

fn permute_linear_rows(
    ctx: &MetalContext,
    w: LinearWeights,
    start_row: usize,
    k_heads: usize,
    v_heads: usize,
    head_dim: usize,
) -> Result<LinearWeights> {
    if v_heads == k_heads {
        return Ok(w);
    }
    match w {
        LinearWeights::Affine(qw) => {
            let codes = permute_tensor_rows(
                ctx, &qw.codes, start_row, k_heads, v_heads, head_dim,
            )?;
            let scales = permute_tensor_rows(
                ctx, &qw.scales, start_row, k_heads, v_heads, head_dim,
            )?;
            let biases = if qw.biases.numel() > 0 {
                permute_tensor_rows(
                    ctx, &qw.biases, start_row, k_heads, v_heads, head_dim,
                )?
            } else {
                qw.biases
            };
            Ok(LinearWeights::Affine(QuantWeights {
                codes,
                scales,
                biases,
                group_size: qw.group_size,
                bits: qw.bits,
            }))
        }
        LinearWeights::Gguf(mut gw) => {
            ensure!(gw.parts.len() == 1, "expected single-part GDN linear weight");
            let q = gw.parts.remove(0);
            let permuted = crate::qwen36::mlx::permute_head_rows_bytes(
                q.t.contents(),
                q.rows,
                q.row_bytes,
                start_row,
                k_heads,
                v_heads,
                head_dim,
            )?;
            let new_t = Tensor::from_bytes(ctx, &permuted, q.t.shape(), q.t.dtype())?;
            let new_q = QWeight::new(new_t, q.ty, q.cols, q.rows)?;
            Ok(LinearWeights::Gguf(GgufLinear { parts: vec![new_q] }))
        }
    }
}

fn permute_linear_cols(
    ctx: &MetalContext,
    w: LinearWeights,
    k_heads: usize,
    v_heads: usize,
    head_dim: usize,
) -> Result<LinearWeights> {
    if v_heads == k_heads {
        return Ok(w);
    }
    let logical_cols = v_heads * head_dim;
    match w {
        LinearWeights::Affine(qw) => {
            let codes = permute_tensor_cols(
                ctx,
                &qw.codes,
                k_heads,
                v_heads,
                head_dim,
                logical_cols,
            )?;
            let scales = permute_tensor_cols(
                ctx,
                &qw.scales,
                k_heads,
                v_heads,
                head_dim,
                logical_cols,
            )?;
            let biases = if qw.biases.numel() > 0 {
                permute_tensor_cols(
                    ctx,
                    &qw.biases,
                    k_heads,
                    v_heads,
                    head_dim,
                    logical_cols,
                )?
            } else {
                qw.biases
            };
            Ok(LinearWeights::Affine(QuantWeights {
                codes,
                scales,
                biases,
                group_size: qw.group_size,
                bits: qw.bits,
            }))
        }
        LinearWeights::Gguf(mut gw) => {
            ensure!(gw.parts.len() == 1, "expected single-part GDN out weight");
            let q = gw.parts.remove(0);
            ensure!(
                q.row_bytes.is_multiple_of(v_heads),
                "GDN out row_bytes {} not divisible by v_heads={v_heads}",
                q.row_bytes
            );
            let head_bytes = q.row_bytes / v_heads;
            let permuted = crate::qwen36::mlx::permute_head_cols_bytes(
                q.t.contents(),
                q.rows,
                k_heads,
                v_heads,
                head_bytes,
            )?;
            let new_t = Tensor::from_bytes(ctx, &permuted, q.t.shape(), q.t.dtype())?;
            let new_q = QWeight::new(new_t, q.ty, q.cols, q.rows)?;
            Ok(LinearWeights::Gguf(GgufLinear { parts: vec![new_q] }))
        }
    }
}

fn permute_conv_to_tiled(
    conv_raw: Vec<f32>,
    conv_is_channel_major: &mut bool,
    k_heads: usize,
    v_heads: usize,
    head_dim: usize,
    conv_kernel: usize,
) -> Result<Vec<f32>> {
    if v_heads == k_heads {
        return Ok(conv_raw);
    }
    let ch = (2 * k_heads + v_heads) * head_dim;
    ensure!(
        conv_raw.len() == ch * conv_kernel,
        "GDN conv weight len {} != ch({ch}) * conv_kernel({conv_kernel})",
        conv_raw.len()
    );
    let ck = if *conv_is_channel_major {
        conv_raw
    } else {
        let mut transposed = vec![0.0f32; ch * conv_kernel];
        for k in 0..conv_kernel {
            for c in 0..ch {
                transposed[c * conv_kernel + k] = conv_raw[k * ch + c];
            }
        }
        *conv_is_channel_major = true;
        transposed
    };
    let raw_bytes: Vec<u8> = ck.iter().flat_map(|v| v.to_le_bytes()).collect();
    let permuted = crate::qwen36::mlx::permute_head_rows_bytes(
        &raw_bytes,
        ch,
        conv_kernel * 4,
        2 * k_heads * head_dim,
        k_heads,
        v_heads,
        head_dim,
    )?;
    Ok(permuted
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn gdn_f32_proj_gpu_ok(
    ctx: &MetalContext,
    w: &LinearWeights,
    x: &Tensor,
    m: usize,
    scratch_bytes: usize,
    f32_scratch_elems: usize,
    proj_bf16_elems: usize,
) -> bool {
    if linear_uses_gpu_for(ctx, w, x, m, DType::F32, scratch_bytes, f32_scratch_elems) {
        return true;
    }
    matches!(w, LinearWeights::Affine(_))
        && m > skinny::DENSE_SMALLM_THRESHOLD
        && linear_uses_gpu_for(
            ctx,
            w,
            x,
            m,
            DType::BF16,
            scratch_bytes,
            f32_scratch_elems,
        )
        && proj_bf16_elems >= m.saturating_mul(w.out_features())
}

#[allow(clippy::too_many_arguments)]
fn dispatch_gdn_f32_proj(
    ctx: &MetalContext,
    p: &ComputePass<'_>,
    w: &LinearWeights,
    inp: &Tensor,
    dst_f32: &Tensor,
    m: usize,
    dequant_scratch: &Tensor,
    f32_gemm_scratch: &Tensor,
    proj_bf16: &Tensor,
) -> Result<bool> {
    if linear_uses_gpu_for(
        ctx,
        w,
        inp,
        m,
        DType::F32,
        dequant_scratch.byte_len(),
        f32_gemm_scratch.numel(),
    ) {
        dispatch_linear(ctx, p, w, inp, dst_f32, m, dequant_scratch, f32_gemm_scratch)?;
        return Ok(linear_uses_dequant_scratch(
            ctx,
            w,
            inp,
            m,
            DType::F32,
            dequant_scratch.byte_len(),
            f32_gemm_scratch.numel(),
        ));
    }
    let out_f = w.out_features();
    let bf_view = proj_bf16.view(0, &[m, out_f])?;
    dispatch_linear(ctx, p, w, inp, &bf_view, m, dequant_scratch, f32_gemm_scratch)?;
    p.level_barrier(&[&bf_view])?;
    crate::kernels::dflash2::cast_bf16_to_f32(ctx, p, &bf_view, dst_f32, m * out_f)?;
    p.level_barrier(&[dst_f32, &bf_view])?;
    Ok(false)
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
    Glm53BxToBf16,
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

fn route_uses_f32_scratch(route: GgufRoute) -> bool {
    matches!(route, GgufRoute::Glm53BxToBf16)
}

#[allow(clippy::too_many_arguments)]
fn linear_uses_dequant_scratch(
    ctx: &MetalContext,
    w: &LinearWeights,
    x: &Tensor,
    m: usize,
    out_dtype: DType,
    scratch_bytes: usize,
    f32_scratch_elems: usize,
) -> bool {
    match w {
        LinearWeights::Affine(_) => m > skinny::DENSE_SMALLM_THRESHOLD,
        LinearWeights::Gguf(gw) => {
            gw.parts.len() == 1
                && qweight_route(
                    ctx,
                    &gw.parts[0],
                    x,
                    m,
                    out_dtype,
                    scratch_bytes,
                    f32_scratch_elems,
                )
                .is_some_and(route_uses_dequant_scratch)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn linear_uses_f32_scratch(
    ctx: &MetalContext,
    w: &LinearWeights,
    x: &Tensor,
    m: usize,
    out_dtype: DType,
    scratch_bytes: usize,
    f32_scratch_elems: usize,
) -> bool {
    match w {
        LinearWeights::Affine(_) => false,
        LinearWeights::Gguf(gw) => {
            gw.parts.len() == 1
                && qweight_route(
                    ctx,
                    &gw.parts[0],
                    x,
                    m,
                    out_dtype,
                    scratch_bytes,
                    f32_scratch_elems,
                )
                .is_some_and(route_uses_f32_scratch)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gguf_part_if_gemv<'a>(
    ctx: &MetalContext,
    w: &'a LinearWeights,
    x: &Tensor,
    m: usize,
    out_dtype: DType,
    scratch_bytes: usize,
    f32_scratch_elems: usize,
) -> Option<&'a QWeight> {
    let LinearWeights::Gguf(gw) = w else {
        return None;
    };
    let [q] = gw.parts.as_slice() else {
        return None;
    };
    (qweight_route(ctx, q, x, m, out_dtype, scratch_bytes, f32_scratch_elems)
        == Some(GgufRoute::Gemv))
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

#[allow(clippy::too_many_arguments)]
fn qweight_route(
    ctx: &MetalContext,
    q: &QWeight,
    x: &Tensor,
    m: usize,
    out_dtype: DType,
    scratch_bytes: usize,
    f32_scratch_elems: usize,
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
            if glm53::gemm_bx_takes(q)
                && q.cols.is_multiple_of(64)
                && q.layout == glm53::QWeightLayout::RowMajor
                && 2 * m < q.cols
                && m.checked_mul(q.rows).is_some_and(|need| f32_scratch_elems >= need)
            {
                return Some(GgufRoute::Glm53BxToBf16);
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

#[allow(clippy::too_many_arguments)]
fn dispatch_qweight(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &QWeight,
    x: &Tensor,
    y: &Tensor,
    m: usize,
    dequant_scratch: &Tensor,
    f32_gemm_scratch: &Tensor,
) -> Result<GgufRoute> {
    let route = qweight_route(
        ctx,
        q,
        x,
        m,
        y.dtype(),
        dequant_scratch.byte_len(),
        f32_gemm_scratch.numel(),
    );
    match route {
        Some(GgufRoute::Gemv) => {
            qwen_gguf::gemv(ctx, pass, q, x, y, m)?;
            Ok(GgufRoute::Gemv)
        }
        Some(GgufRoute::Glm53Bx) => {
            glm53::gemm_bx(ctx, pass, q, x, y, m)?;
            Ok(GgufRoute::Glm53Bx)
        }
        Some(GgufRoute::Glm53BxToBf16) => {
            let tmp = f32_gemm_scratch.view(0, &[m * q.rows])?;
            glm53::gemm_bx(ctx, pass, q, x, &tmp, m)?;
            pass.level_barrier(&[&tmp])?;
            elementwise::cast_f32_to_bf16(ctx, pass, &tmp, y)?;
            Ok(GgufRoute::Glm53BxToBf16)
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
#[allow(clippy::too_many_arguments)]
fn linear_uses_gpu_for(
    ctx: &MetalContext,
    w: &LinearWeights,
    x: &Tensor,
    m: usize,
    out_dtype: DType,
    scratch_bytes: usize,
    f32_scratch_elems: usize,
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
                && qweight_route(
                    ctx,
                    &gw.parts[0],
                    x,
                    m,
                    out_dtype,
                    scratch_bytes,
                    f32_scratch_elems,
                )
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
    f32_gemm_scratch: &Tensor,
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
                    f32_gemm_scratch.numel(),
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
                    f32_gemm_scratch,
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
fn dispatch_fused_linear_pass<'a>(
    ctx: &'a MetalContext,
    pass: &mut Option<ComputePass<'a>>,
    mut pending: Option<
        &mut std::collections::VecDeque<crate::metal::PendingPass<'a>>,
    >,
    weight: &LinearWeights,
    inp: &Tensor,
    out_tensors: &[Tensor],
    total_out: usize,
    m: usize,
    exec: &ExecScratch,
) -> Result<()> {
    let scratch_bytes = exec.dequant_scratch.byte_len();
    let f32_scratch_elems = exec.f32_gemm_scratch.numel();
    if let LinearWeights::Gguf(gw) = weight
        && gw.parts.len() == out_tensors.len()
        && gw.parts.iter().zip(out_tensors).all(|(part, dst)| {
            qweight_route(
                ctx,
                part,
                inp,
                m,
                dst.dtype(),
                scratch_bytes,
                f32_scratch_elems,
            )
            .is_some()
        })
    {
        let p = open_pass(ctx, pass)?;
        let all_gemv = m <= qwen_gguf::GEMV_MAX_ROWS_CMAT
            && gw.parts.iter().zip(out_tensors).all(|(part, dst)| {
                qweight_route(
                    ctx,
                    part,
                    inp,
                    m,
                    dst.dtype(),
                    scratch_bytes,
                    f32_scratch_elems,
                ) == Some(GgufRoute::Gemv)
            });
        let dispatched_grouped = if all_gemv {
            let sets: Vec<(&QWeight, &Tensor)> =
                gw.parts.iter().zip(out_tensors).collect();
            dispatch_gguf_gemv_grouped(ctx, p, inp, &sets, m)?;
            true
        } else {
            false
        };
        #[cfg(target_os = "linux")]
        let dispatched_i8 = if !dispatched_grouped
            && ctx.matrix_units()
            && m > qwen_gguf::GEMV_MAX_ROWS_CMAT
        {
            let all_q4k = gw.parts.iter().zip(out_tensors).all(|(part, dst)| {
                qweight_route(
                    ctx,
                    part,
                    inp,
                    m,
                    dst.dtype(),
                    scratch_bytes,
                    f32_scratch_elems,
                ) == Some(GgufRoute::I8Q4k)
            });
            let all_q8_0 = !all_q4k
                && gw.parts.iter().zip(out_tensors).all(|(part, dst)| {
                    qweight_route(
                        ctx,
                        part,
                        inp,
                        m,
                        dst.dtype(),
                        scratch_bytes,
                        f32_scratch_elems,
                    ) == Some(GgufRoute::I8Q8_0)
                });
            if all_q4k || all_q8_0 {
                let sets: Vec<(&[QWeight], &Tensor)> = gw
                    .parts
                    .iter()
                    .zip(out_tensors)
                    .map(|(part, dst)| (std::slice::from_ref(part), dst))
                    .collect();
                if all_q4k {
                    qwen_gguf::gemm_q4_k_i8_sets(
                        ctx,
                        p,
                        inp,
                        &sets,
                        &exec.dequant_scratch,
                    )?;
                } else {
                    qwen_gguf::gemm_q8_0_i8_sets(
                        ctx,
                        p,
                        inp,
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
        let all_bx_bf16 = !dispatched_grouped
            && !dispatched_i8
            && ctx.matrix_units()
            && m > qwen_gguf::GEMV_MAX_ROWS_CMAT
            && m.checked_mul(total_out)
                .is_some_and(|need| exec.f32_gemm_scratch.numel() >= need)
            && gw.parts.iter().zip(out_tensors).all(|(part, dst)| {
                qweight_route(
                    ctx,
                    part,
                    inp,
                    m,
                    dst.dtype(),
                    scratch_bytes,
                    f32_scratch_elems,
                ) == Some(GgufRoute::Glm53BxToBf16)
            });
        let dispatched_bx_bf16 = if all_bx_bf16 {
            let mut tmps = Vec::with_capacity(gw.parts.len());
            let mut off = 0usize;
            for part in &gw.parts {
                let elems = m * part.rows;
                let tmp = exec.f32_gemm_scratch.view(off, &[elems])?;
                glm53::gemm_bx(ctx, p, part, inp, &tmp, m)?;
                tmps.push(tmp);
                off += elems;
            }
            p.level_barrier(&[&exec.f32_gemm_scratch])?;
            for (tmp, dst) in tmps.iter().zip(out_tensors) {
                elementwise::cast_f32_to_bf16(ctx, p, tmp, dst)?;
            }
            true
        } else {
            false
        };
        if !dispatched_grouped && !dispatched_i8 && !dispatched_bx_bf16 {
            let last_idx = gw.parts.len().saturating_sub(1);
            for (i, (part, dst)) in gw.parts.iter().zip(out_tensors).enumerate() {
                let route = dispatch_qweight(
                    ctx,
                    p,
                    part,
                    inp,
                    dst,
                    m,
                    &exec.dequant_scratch,
                    &exec.f32_gemm_scratch,
                )?;
                if i < last_idx {
                    if route_uses_f32_scratch(route) {
                        p.level_barrier(&[dst, &exec.f32_gemm_scratch])?;
                    } else if route_uses_dequant_scratch(route) {
                        p.level_barrier(&[dst])?;
                    }
                }
            }
        }
        return p.memory_barrier();
    }
    let fused_out = exec.fused_scratch.view(0, &[m, total_out])?;
    let dst_refs: Vec<&Tensor> = out_tensors.iter().collect();
    if linear_uses_gpu_for(
        ctx,
        weight,
        inp,
        m,
        DType::BF16,
        scratch_bytes,
        f32_scratch_elems,
    ) {
        let p = open_pass(ctx, pass)?;
        dispatch_linear(
            ctx,
            p,
            weight,
            inp,
            &fused_out,
            m,
            &exec.dequant_scratch,
            &exec.f32_gemm_scratch,
        )?;
        p.level_barrier(&[&fused_out])?;
        if (2..=4).contains(&dst_refs.len()) {
            elementwise::split_cols_bf16(ctx, p, &fused_out, &dst_refs)?;
            p.memory_barrier()
        } else {
            flush_pass_and_pending(pass, &mut pending)?;
            split_cols_host(&fused_out, &dst_refs, m)
        }
    } else {
        flush_pass_and_pending(pass, &mut pending)?;
        dispatch_linear_host(weight, inp, &fused_out, m)?;
        split_cols_host(&fused_out, &dst_refs, m)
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
    f32_gemm_scratch: &Tensor,
) -> Result<()> {
    if linear_uses_gpu_for(
        ctx,
        w,
        x,
        m,
        y.dtype(),
        dequant_scratch.byte_len(),
        f32_gemm_scratch.numel(),
    ) {
        let p = open_pass(ctx, pass)?;
        dispatch_linear(ctx, p, w, x, y, m, dequant_scratch, f32_gemm_scratch)?;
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
    f32_gemm_scratch: &Tensor,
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
    dispatch_linear_pass(
        ctx,
        pass,
        sg,
        inp,
        &g_s,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
    dispatch_linear_pass(
        ctx,
        pass,
        su,
        inp,
        &u_s,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
    {
        let p = open_pass(ctx, pass)?;
        elementwise::silu_mul_bf16(ctx, p, &g_s, &u_s, &a_s)?;
        p.level_barrier(&[&a_s])?;
    }
    dispatch_linear_pass(
        ctx,
        pass,
        sd,
        &a_s,
        shared_buf,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
    if let Some(seg) = &m_cfg.shared_expert_gate {
        dispatch_linear_pass(
            ctx,
            pass,
            seg,
            inp,
            shared_gate_f32,
            m,
            dequant_scratch,
            f32_gemm_scratch,
        )?;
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
    f32_gemm_scratch: &Tensor,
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
        f32_gemm_scratch,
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
            f32_gemm_scratch,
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
            f32_gemm_scratch,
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
                f32_gemm_scratch,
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
                f32_gemm_scratch,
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

/// Guard that drains any pending Linux ANE passes on exit or early error.
#[cfg(target_os = "linux")]
struct AneRingGuard<'a>(Option<crate::ane_ffn::PendingRing<'a>>);

#[cfg(target_os = "linux")]
impl<'a> AneRingGuard<'a> {
    fn finish(&mut self, pass: &mut Option<ComputePass<'a>>) -> Result<()> {
        if let Some(mut ring) = self.0.take() {
            if let Some(p) = pass.take() {
                ring.push(p.commit()?)?;
            }
            ring.wait_all()?;
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
impl Drop for AneRingGuard<'_> {
    fn drop(&mut self) {
        if let Some(ring) = self.0.take() {
            let _ = ring.wait_all();
        }
    }
}

/// Matches a dense SwiGLU FFN sequence (`gate` + `up` -> `SiluMul` -> `down`)
/// starting at `op_idx` in either fused (3-op) or unfused (4-op) form.
/// Returns `(input_name, output_name, ops_consumed)`.
#[cfg(target_os = "linux")]
fn match_dense_ffn_at<'a>(
    ops: &'a [LoadedOp],
    op_idx: usize,
) -> Option<(&'a str, &'a str, usize)> {
    if op_idx + 2 < ops.len()
        && let (
            LoadedOp::FusedLinear {
                input,
                outputs,
                weight: LinearWeights::Gguf(gw),
                ..
            },
            LoadedOp::SiluMul { gate, up, output: act_out },
            LoadedOp::Linear {
                input: down_in,
                output: ffn_out,
                weight: LinearWeights::Gguf(dw),
                bias: None,
            },
        ) = (&ops[op_idx], &ops[op_idx + 1], &ops[op_idx + 2])
        && outputs.len() == 2
        && gw.parts.len() == 2
        && dw.parts.len() == 1
        && down_in == act_out
        && ((gate == &outputs[0].0 && up == &outputs[1].0)
            || (gate == &outputs[1].0 && up == &outputs[0].0))
    {
        return Some((input.as_str(), ffn_out.as_str(), 3));
    }
    if op_idx + 3 < ops.len()
        && let (
            LoadedOp::Linear {
                input: g_in,
                output: g_out,
                weight: LinearWeights::Gguf(gw),
                bias: None,
            },
            LoadedOp::Linear {
                input: u_in,
                output: u_out,
                weight: LinearWeights::Gguf(uw),
                bias: None,
            },
            LoadedOp::SiluMul { gate, up, output: act_out },
            LoadedOp::Linear {
                input: down_in,
                output: ffn_out,
                weight: LinearWeights::Gguf(dw),
                bias: None,
            },
        ) = (&ops[op_idx], &ops[op_idx + 1], &ops[op_idx + 2], &ops[op_idx + 3])
        && g_in == u_in
        && gw.parts.len() == 1
        && uw.parts.len() == 1
        && dw.parts.len() == 1
        && down_in == act_out
        && ((gate == g_out && up == u_out) || (gate == u_out && up == g_out))
    {
        return Some((g_in.as_str(), ffn_out.as_str(), 4));
    }
    None
}

/// Extracts `(gate, up, down)` GGUF `QWeight` references from a dense SwiGLU
/// layer for ANE/GPU channel-split slicing.
#[cfg(target_os = "linux")]
fn find_dense_ffn_qweights(ops: &[LoadedOp]) -> Option<(&QWeight, &QWeight, &QWeight)> {
    for op_idx in 0..ops.len() {
        let Some((_, _, consumed)) = match_dense_ffn_at(ops, op_idx) else {
            continue;
        };
        if consumed == 3
            && let (
                LoadedOp::FusedLinear {
                    outputs, weight: LinearWeights::Gguf(gw), ..
                },
                LoadedOp::SiluMul { gate, .. },
                LoadedOp::Linear { weight: LinearWeights::Gguf(dw), .. },
            ) = (&ops[op_idx], &ops[op_idx + 1], &ops[op_idx + 2])
        {
            let (g_part, u_part) = if gate == &outputs[0].0 {
                (&gw.parts[0], &gw.parts[1])
            } else {
                (&gw.parts[1], &gw.parts[0])
            };
            return Some((g_part, u_part, &dw.parts[0]));
        }
        if consumed == 4
            && let (
                LoadedOp::Linear {
                    output: o0, weight: LinearWeights::Gguf(w0), ..
                },
                LoadedOp::Linear { weight: LinearWeights::Gguf(w1), .. },
                LoadedOp::SiluMul { gate, .. },
                LoadedOp::Linear { weight: LinearWeights::Gguf(dw), .. },
            ) = (&ops[op_idx], &ops[op_idx + 1], &ops[op_idx + 2], &ops[op_idx + 3])
        {
            let (g_part, u_part) = if gate == o0 {
                (&w0.parts[0], &w1.parts[0])
            } else {
                (&w1.parts[0], &w0.parts[0])
            };
            return Some((g_part, u_part, &dw.parts[0]));
        }
    }
    None
}

/// Matched full-attention dense mixer sequence (`q`/`k`/`v` projections in
/// fused or unfused form, followed by `SplitQGate -> QkNorm -> Rope ->
/// GqaAttention -> Linear(o)`).
#[cfg(target_os = "linux")]
struct DenseAttnMatch<'a> {
    inp_name: &'a str,
    q_name: &'a str,
    k_name: &'a str,
    v_name: &'a str,
    attn_out_name: &'a str,
    o_out_name: &'a str,
    o_weight: &'a LinearWeights,
    kv_index: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rot: usize,
    eps: f32,
    scale: f32,
    ops_consumed: usize,
}

/// Matches a Qwen3.5/3.6 gated full-attention block starting at `op_idx`
/// regardless of how `optimize_spec_gguf` partitioned `attn_q`/`attn_k`/
/// `attn_v` across `Linear` and `FusedLinear` ops.
#[cfg(target_os = "linux")]
fn match_dense_attn_at<'a>(
    ops: &'a [LoadedOp],
    op_idx: usize,
    hidden: usize,
) -> Option<DenseAttnMatch<'a>> {
    let mut proj_end = op_idx;
    let mut inp_name: Option<&'a str> = None;
    let mut proj_outs: Vec<(&'a str, usize)> = Vec::with_capacity(3);
    while proj_end < ops.len() && proj_outs.len() < 3 {
        match &ops[proj_end] {
            LoadedOp::Linear { input, output, weight, bias: None } => {
                if let Some(prev) = inp_name {
                    if prev != input.as_str() {
                        return None;
                    }
                } else {
                    inp_name = Some(input.as_str());
                }
                if output == input || proj_outs.iter().any(|&(o, _)| o == output) {
                    return None;
                }
                proj_outs.push((output.as_str(), weight.out_features()));
            }
            LoadedOp::FusedLinear { input, outputs, .. } => {
                if let Some(prev) = inp_name {
                    if prev != input.as_str() {
                        return None;
                    }
                } else {
                    inp_name = Some(input.as_str());
                }
                if proj_outs.len() + outputs.len() > 3 {
                    return None;
                }
                for (output, out_f) in outputs {
                    if output == input || proj_outs.iter().any(|&(o, _)| o == output) {
                        return None;
                    }
                    proj_outs.push((output.as_str(), *out_f));
                }
            }
            _ => break,
        }
        proj_end += 1;
    }
    let inp_name = inp_name?;
    if proj_outs.len() != 3 || proj_end + 4 >= ops.len() {
        return None;
    }
    let (
        LoadedOp::SplitQGate {
            input: sq_in,
            q: sq_q,
            gate: sq_gate,
            num_q_heads: sq_nq,
            head_dim: sq_hd,
        },
        LoadedOp::QkNorm {
            q: qn_q,
            k: qn_k,
            num_q_heads: qn_nq,
            num_kv_heads: qn_nkv,
            head_dim: qn_hd,
            eps,
            w_bias,
            ..
        },
        LoadedOp::Rope {
            q: rp_q,
            k: rp_k,
            head_dim: rp_hd,
            num_q_heads: rp_nq,
            num_kv_heads: rp_nkv,
            rot,
        },
        LoadedOp::GqaAttention {
            kv_index,
            shared_kv: false,
            q: ga_q,
            k: ga_k,
            v: ga_v,
            output: ga_out,
            num_q_heads: ga_nq,
            num_kv_heads: ga_nkv,
            head_dim: ga_hd,
            scale,
            sliding_window: None,
            logit_softcap: None,
            gate: Some(ga_gate),
        },
        LoadedOp::Linear { input: o_in, output: o_out, weight: o_weight, bias: None },
    ) = (
        &ops[proj_end],
        &ops[proj_end + 1],
        &ops[proj_end + 2],
        &ops[proj_end + 3],
        &ops[proj_end + 4],
    )
    else {
        return None;
    };
    if *sq_nq == 0
        || *qn_nkv == 0
        || *sq_nq != *qn_nq
        || *qn_nq != *rp_nq
        || *rp_nq != *ga_nq
        || *qn_nkv != *rp_nkv
        || *rp_nkv != *ga_nkv
        || *sq_hd != qwen36::HEAD_DIM
        || *qn_hd != qwen36::HEAD_DIM
        || *rp_hd != qwen36::HEAD_DIM
        || *ga_hd != qwen36::HEAD_DIM
        || sq_q != qn_q
        || qn_q != rp_q
        || rp_q != ga_q
        || qn_k != rp_k
        || rp_k != ga_k
        || sq_gate != ga_gate
        || sq_q == sq_gate
        || sq_q == qn_k
        || sq_gate == qn_k
        || ga_out != o_in
        || *w_bias != 0.0
        || *rot == 0
        || *rot > qwen36::HEAD_DIM
        || !rot.is_multiple_of(2)
        || o_weight.in_features() != sq_nq * sq_hd
        || o_weight.out_features() != hidden
        || sq_in == qn_k
        || sq_in == ga_v
        || qn_k == ga_v
    {
        return None;
    }
    let qg_w = 2 * sq_nq * sq_hd;
    let kv_w = qn_nkv * qn_hd;
    let has_out = |name: &str, width: usize| {
        proj_outs.iter().any(|&(o, w)| o == name && w == width)
    };
    if !has_out(sq_in.as_str(), qg_w)
        || !has_out(qn_k.as_str(), kv_w)
        || !has_out(ga_v.as_str(), kv_w)
    {
        return None;
    }
    Some(DenseAttnMatch {
        inp_name,
        q_name: sq_q.as_str(),
        k_name: qn_k.as_str(),
        v_name: ga_v.as_str(),
        attn_out_name: ga_out.as_str(),
        o_out_name: o_out.as_str(),
        o_weight,
        kv_index: *kv_index,
        num_q_heads: *sq_nq,
        num_kv_heads: *qn_nkv,
        head_dim: *sq_hd,
        rot: *rot,
        eps: *eps,
        scale: *scale,
        ops_consumed: (proj_end + 5) - op_idx,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_gdn_block_layout<'a>(
    ctx: &'a MetalContext,
    pass: &mut Option<ComputePass<'a>>,
    gdn: &LoadedGdn,
    runs: &[SessionRun<'_>],
    kv_count: usize,
    gdn_index: usize,
    inp: &Tensor,
    out: &Tensor,
    m: usize,
    h: usize,
    dequant_scratch: &Tensor,
    f32_gemm_scratch: &Tensor,
    scratch: Option<&GdnScratch>,
    snap_row: Option<usize>,
    gdn_replay: Option<&GdnReplayScratch>,
    #[cfg(target_os = "linux")] mut ane_ctx: Option<AneGdnCtx<'_, 'a>>,
) -> Result<()> {
    let qkv_dim = (2 * gdn.k_heads + gdn.v_heads) * gdn.head_dim;
    let v_dim = gdn.v_heads * gdn.head_dim;
    let scratch_bytes = dequant_scratch.byte_len();
    let f32_scratch_elems = f32_gemm_scratch.numel();

    if gdn.head_dim == qwen36::GDN_DIM
        && gdn.conv_kernel == 4
        && gdn.k_heads > 0
        && gdn.v_heads.is_multiple_of(gdn.k_heads)
        && let Some(gdn_sc) = scratch
    {
        #[cfg(target_os = "linux")]
        let (use_ane_in, use_ane_out) = match ane_ctx.as_ref() {
            Some(ac) => {
                let common =
                    m <= ac.ane.chunk_m && runs.len() == 1 && snap_row.is_none();
                let u_in = common
                    && ac.ane.has_mixer_in(ac.layer_idx)
                    && ac.scratch.xn_f32.numel() >= m * h
                    && gdn_sc.tiled.as_ref().is_some_and(|gs| {
                        gs.qkv_f32.numel() >= m * qkv_dim
                            && gs.gate_f32.numel() >= m * v_dim
                    });
                let u_out = common
                    && ac.ane.has_mixer_out(ac.layer_idx)
                    && ac.scratch.sout_f32.numel() >= m * h
                    && ac
                        .scratch
                        .gdn_y_f32
                        .as_ref()
                        .is_some_and(|t| t.numel() >= m * v_dim);
                (u_in, u_out)
            }
            None => (false, false),
        };
        #[cfg(not(target_os = "linux"))]
        let (use_ane_in, use_ane_out) = (false, false);

        if gdn.tiled_key_heads
            && let Some(gs) = &gdn_sc.tiled
            && (use_ane_in
                || (gdn_f32_proj_gpu_ok(
                    ctx,
                    &gdn.qkv,
                    inp,
                    m,
                    scratch_bytes,
                    f32_scratch_elems,
                    gs.proj_bf16.numel(),
                ) && gdn_f32_proj_gpu_ok(
                    ctx,
                    &gdn.gate,
                    inp,
                    m,
                    scratch_bytes,
                    f32_scratch_elems,
                    gs.proj_bf16.numel(),
                )))
            && gdn_f32_proj_gpu_ok(
                ctx,
                &gdn.alpha,
                inp,
                m,
                scratch_bytes,
                f32_scratch_elems,
                gs.proj_bf16.numel(),
            )
            && gdn_f32_proj_gpu_ok(
                ctx,
                &gdn.beta,
                inp,
                m,
                scratch_bytes,
                f32_scratch_elems,
                gs.proj_bf16.numel(),
            )
        {
            let rep_buf = if snap_row.is_some() && m <= MAX_BATCH_ROWS {
                gdn_replay
                    .and_then(|r| r.layers.get(gdn_index))
                    .and_then(|o| o.as_ref())
            } else {
                None
            };
            let qkv_f =
                rep_buf.map_or(&gs.qkv_f32, |b| &b.qkv_f32).view(0, &[m * qkv_dim])?;
            let gate_f =
                rep_buf.map_or(&gs.gate_f32, |b| &b.gate_f32).view(0, &[m * v_dim])?;
            let alpha_f = rep_buf
                .map_or(&gs.alpha_f32, |b| &b.alpha_f32)
                .view(0, &[m * gdn.v_heads])?;
            let beta_f = rep_buf
                .map_or(&gs.beta_f32, |b| &b.beta_f32)
                .view(0, &[m * gdn.v_heads])?;
            let y_bf = gs.y_bf16.view(0, &[m, v_dim])?;
            #[cfg(target_os = "linux")]
            let y_f32 = if use_ane_out {
                Some(
                    ane_ctx
                        .as_ref()
                        .context("ANE GDN out missing ctx")?
                        .scratch
                        .gdn_y_f32
                        .as_ref()
                        .context("ANE GDN out missing y_f32")?
                        .view(0, &[m, v_dim])?,
                )
            } else {
                None
            };
            #[cfg(not(target_os = "linux"))]
            let y_f32: Option<Tensor> = None;
            let y_target = y_f32.as_ref().unwrap_or(&y_bf);

            #[cfg(target_os = "linux")]
            if use_ane_in && let Some(ac) = ane_ctx.as_mut() {
                let xn_f32 = ac.scratch.xn_f32.view(0, &[m, h])?;
                {
                    let p = open_pass(ctx, pass)?;
                    crate::kernels::dflash2::cast_bf16_to_f32(
                        ctx,
                        p,
                        inp,
                        &xn_f32,
                        m * h,
                    )?;
                    p.memory_barrier()?;
                }
                let owned_pass = pass.take().context("ANE GDN in missing pass")?;
                let next_pass = ac.ane.run_mixer_in(
                    ctx,
                    owned_pass,
                    ac.ring,
                    |c| c.begin_concurrent(),
                    ac.layer_idx,
                    &xn_f32,
                    m,
                    &[(&qkv_f, 0, qkv_dim), (&gate_f, qkv_dim, v_dim)],
                    |p| {
                        dispatch_linear(
                            ctx,
                            p,
                            &gdn.alpha,
                            inp,
                            &alpha_f,
                            m,
                            dequant_scratch,
                            f32_gemm_scratch,
                        )?;
                        if linear_uses_dequant_scratch(
                            ctx,
                            &gdn.alpha,
                            inp,
                            m,
                            DType::F32,
                            scratch_bytes,
                            f32_scratch_elems,
                        ) || linear_uses_f32_scratch(
                            ctx,
                            &gdn.alpha,
                            inp,
                            m,
                            DType::F32,
                            scratch_bytes,
                            f32_scratch_elems,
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
                            f32_gemm_scratch,
                        )
                    },
                )?;
                *pass = Some(next_pass);
            }
            {
                let p = open_pass(ctx, pass)?;
                if !use_ane_in {
                    if let (Some(qq), Some(qg), Some(qa), Some(qb)) = (
                        gguf_part_if_gemv(
                            ctx,
                            &gdn.qkv,
                            inp,
                            m,
                            DType::F32,
                            scratch_bytes,
                            f32_scratch_elems,
                        ),
                        gguf_part_if_gemv(
                            ctx,
                            &gdn.gate,
                            inp,
                            m,
                            DType::F32,
                            scratch_bytes,
                            f32_scratch_elems,
                        ),
                        gguf_part_if_gemv(
                            ctx,
                            &gdn.alpha,
                            inp,
                            m,
                            DType::F32,
                            scratch_bytes,
                            f32_scratch_elems,
                        ),
                        gguf_part_if_gemv(
                            ctx,
                            &gdn.beta,
                            inp,
                            m,
                            DType::F32,
                            scratch_bytes,
                            f32_scratch_elems,
                        ),
                    ) {
                        dispatch_gguf_gemv_grouped(
                            ctx,
                            p,
                            inp,
                            &[
                                (qq, &qkv_f),
                                (qg, &gate_f),
                                (qa, &alpha_f),
                                (qb, &beta_f),
                            ],
                            m,
                        )?;
                    } else {
                        if dispatch_gdn_f32_proj(
                            ctx,
                            p,
                            &gdn.qkv,
                            inp,
                            &qkv_f,
                            m,
                            dequant_scratch,
                            f32_gemm_scratch,
                            &gs.proj_bf16,
                        )? {
                            p.level_barrier(&[&qkv_f])?;
                        }
                        if dispatch_gdn_f32_proj(
                            ctx,
                            p,
                            &gdn.gate,
                            inp,
                            &gate_f,
                            m,
                            dequant_scratch,
                            f32_gemm_scratch,
                            &gs.proj_bf16,
                        )? {
                            p.level_barrier(&[&gate_f])?;
                        }
                        if dispatch_gdn_f32_proj(
                            ctx,
                            p,
                            &gdn.alpha,
                            inp,
                            &alpha_f,
                            m,
                            dequant_scratch,
                            f32_gemm_scratch,
                            &gs.proj_bf16,
                        )? {
                            p.level_barrier(&[&alpha_f])?;
                        }
                        dispatch_gdn_f32_proj(
                            ctx,
                            p,
                            &gdn.beta,
                            inp,
                            &beta_f,
                            m,
                            dequant_scratch,
                            f32_gemm_scratch,
                            &gs.proj_bf16,
                        )?;
                    }
                    p.memory_barrier()?;
                }
                let params = qwen36::GdnParams {
                    conv_w: &gdn.conv_w_f32_ck,
                    ssm_a: &gdn.ssm_a_neg_exp_f32,
                    dt_bias: &gdn.dt_bias_f32,
                    norm: &gdn.norm_w_f32,
                };
                // Wave 1: run every session's recurrent step (or chunked scan)
                // in parallel against its disjoint state and activation slice.
                let mut off = 0usize;
                let mut any_short = false;
                for run in runs {
                    let st = gdn_slot(run.state, kv_count, gdn_index)?;
                    let state = qwen36::GdnState { conv: st.conv, s: st.state };
                    let snap = snap_row
                        .filter(|&row| run.len > 1 && row < run.len)
                        .and_then(|row| {
                            st.alt.map(|alt| qwen36::GdnSnapshot {
                                row,
                                conv: &alt.conv,
                                s: &alt.state,
                            })
                        });
                    let qkv_r = qkv_f.view(off * qkv_dim, &[run.len * qkv_dim])?;
                    let alpha_r =
                        alpha_f.view(off * gdn.v_heads, &[run.len * gdn.v_heads])?;
                    let beta_r =
                        beta_f.view(off * gdn.v_heads, &[run.len * gdn.v_heads])?;
                    let gate_r = gate_f.view(off * v_dim, &[run.len * v_dim])?;
                    let y_r = y_target.view(off * v_dim, &[run.len * v_dim])?;
                    if run.len <= 4 {
                        any_short = true;
                        qwen36::gdn_step(
                            ctx,
                            p,
                            &params,
                            &state,
                            snap.as_ref(),
                            &qkv_r,
                            &alpha_r,
                            &beta_r,
                            &gate_r,
                            &y_r,
                            run.len,
                            gdn.k_heads,
                            gdn.eps,
                        )?;
                    } else {
                        let c_r = gs.c_f32.view(off * qkv_dim, &[run.len * qkv_dim])?;
                        let o_r = gs.o_f32.view(off * v_dim, &[run.len * v_dim])?;
                        let gchunk_views = if runs.len() == 1
                            && snap.is_none()
                            && run.len >= qwen36::GDN_CHUNK_MIN_ROWS
                            && run.len <= gs.gchunk_max_m
                            && gdn.v_heads / gdn.k_heads <= 3
                            && let Some(gc) = &gs.gchunk
                        {
                            let shapes = qwen36::gdn_chunk_shapes(
                                run.len,
                                gdn.k_heads,
                                gdn.v_heads,
                            );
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
                        let chunk_ref =
                            gchunk_views.as_ref().map(|[qkv, w, u, p, g]| {
                                qwen36::GdnChunk { qkv, w, u, p, g }
                            });
                        qwen36::gdn(
                            ctx,
                            p,
                            &params,
                            &state,
                            snap.as_ref(),
                            chunk_ref.as_ref(),
                            &qkv_r,
                            &alpha_r,
                            &beta_r,
                            &gate_r,
                            &c_r,
                            &o_r,
                            &y_r,
                            run.len,
                            gdn.k_heads,
                            gdn.eps,
                        )?;
                    }
                    off += run.len;
                }
                // Make `y` visible to `gdn.out` and finish reading `st.conv`
                // before `gdn_conv_window` updates it. `gdn_conv_window` only
                // reads `qkv_f` and writes `st.conv`, so it overlaps in parallel
                // with `gdn.out` (which reads `y_bf` and ends with its own
                // memory barrier, matching `qwen36/model.rs`).
                p.memory_barrier()?;
                // Wave 2: advance conv windows in parallel for all `len <= 4` runs.
                if any_short {
                    let mut off = 0usize;
                    for run in runs {
                        if run.len <= 4 {
                            let st = gdn_slot(run.state, kv_count, gdn_index)?;
                            let state =
                                qwen36::GdnState { conv: st.conv, s: st.state };
                            let snap = snap_row
                                .filter(|&row| run.len > 1 && row < run.len)
                                .and_then(|row| {
                                    st.alt.map(|alt| qwen36::GdnSnapshot {
                                        row,
                                        conv: &alt.conv,
                                        s: &alt.state,
                                    })
                                });
                            let qkv_r =
                                qkv_f.view(off * qkv_dim, &[run.len * qkv_dim])?;
                            qwen36::gdn_conv_window(
                                ctx,
                                p,
                                &params,
                                &state,
                                snap.as_ref(),
                                &qkv_r,
                                run.len,
                            )?;
                        }
                        off += run.len;
                    }
                }
            }
            #[cfg(target_os = "linux")]
            if use_ane_out
                && let Some(ac) = ane_ctx.as_mut()
                && let Some(y_in) = y_f32.as_ref()
            {
                let sout_f32 = ac.scratch.sout_f32.view(0, &[m, h])?;
                let owned_pass = pass.take().context("ANE GDN out missing pass")?;
                let next_pass = ac.ane.run_mixer_out(
                    ctx,
                    owned_pass,
                    ac.ring,
                    |c| c.begin_concurrent(),
                    ac.layer_idx,
                    y_in,
                    &sout_f32,
                    m,
                )?;
                elementwise::cast_f32_to_bf16(ctx, &next_pass, &sout_f32, out)?;
                next_pass.memory_barrier()?;
                *pass = Some(next_pass);
                return Ok(());
            }
            return dispatch_linear_pass(
                ctx,
                pass,
                &gdn.out,
                &y_bf,
                out,
                m,
                dequant_scratch,
                f32_gemm_scratch,
            );
        }

        ensure!(
            snap_row.is_none(),
            "GDN rollback snapshot requires tiled GPU GDN path"
        );

        if !gdn.tiled_key_heads
            && let Some(gs) = &gdn_sc.grouped
            && runs.iter().all(|r| {
                gdn_slot(r.state, kv_count, gdn_index)
                    .is_ok_and(|s| s.conv_bf16.is_some())
            })
            && (runs.len() == 1 || gdn.v_heads.is_multiple_of(2))
            && linear_uses_gpu_for(
                ctx,
                &gdn.qkv,
                inp,
                m,
                DType::BF16,
                scratch_bytes,
                f32_scratch_elems,
            )
            && linear_uses_gpu_for(
                ctx,
                &gdn.gate,
                inp,
                m,
                DType::BF16,
                scratch_bytes,
                f32_scratch_elems,
            )
            && linear_uses_gpu_for(
                ctx,
                &gdn.alpha,
                inp,
                m,
                DType::BF16,
                scratch_bytes,
                f32_scratch_elems,
            )
            && linear_uses_gpu_for(
                ctx,
                &gdn.beta,
                inp,
                m,
                DType::BF16,
                scratch_bytes,
                f32_scratch_elems,
            )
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
                        f32_scratch_elems,
                    ),
                    gguf_part_if_gemv(
                        ctx,
                        &gdn.gate,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ),
                    gguf_part_if_gemv(
                        ctx,
                        &gdn.alpha,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ),
                    gguf_part_if_gemv(
                        ctx,
                        &gdn.beta,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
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
                        f32_gemm_scratch,
                    )?;
                    if linear_uses_dequant_scratch(
                        ctx,
                        &gdn.qkv,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ) || linear_uses_f32_scratch(
                        ctx,
                        &gdn.qkv,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ) {
                        p.level_barrier(&[&qkv_bf, f32_gemm_scratch])?;
                    }
                    dispatch_linear(
                        ctx,
                        p,
                        &gdn.gate,
                        inp,
                        &gate_bf,
                        m,
                        dequant_scratch,
                        f32_gemm_scratch,
                    )?;
                    if linear_uses_dequant_scratch(
                        ctx,
                        &gdn.gate,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ) || linear_uses_f32_scratch(
                        ctx,
                        &gdn.gate,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ) {
                        p.level_barrier(&[&gate_bf, f32_gemm_scratch])?;
                    }
                    dispatch_linear(
                        ctx,
                        p,
                        &gdn.alpha,
                        inp,
                        &alpha_bf,
                        m,
                        dequant_scratch,
                        f32_gemm_scratch,
                    )?;
                    if linear_uses_dequant_scratch(
                        ctx,
                        &gdn.alpha,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ) || linear_uses_f32_scratch(
                        ctx,
                        &gdn.alpha,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ) {
                        p.level_barrier(&[&alpha_bf, f32_gemm_scratch])?;
                    }
                    dispatch_linear(
                        ctx,
                        p,
                        &gdn.beta,
                        inp,
                        &beta_bf,
                        m,
                        dequant_scratch,
                        f32_gemm_scratch,
                    )?;
                }
                p.memory_barrier()?;
                let all_single = runs.iter().all(|r| r.len == 1);
                if all_single {
                    let mut fallback_runs: Vec<(usize, GdnSlotRef<'_>)> = Vec::new();
                    for (off, run) in runs.iter().enumerate() {
                        let st = gdn_slot(run.state, kv_count, gdn_index)?;
                        let conv_win = st
                            .conv_bf16
                            .context("grouped GDN conv_bf16 missing")?;
                        let qkv1 = qkv_bf.view(off * qkv_dim, &[qkv_dim])?;
                        let conv_out1 = conv_out_bf.view(off * qkv_dim, &[qkv_dim])?;
                        let gate1 = gate_bf.view(off * v_dim, &[v_dim])?;
                        let alpha1 =
                            alpha_bf.view(off * gdn.v_heads, &[gdn.v_heads])?;
                        let beta1 = beta_bf.view(off * gdn.v_heads, &[gdn.v_heads])?;
                        let y1 = y_bf.view(off * v_dim, &[v_dim])?;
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
                            st.state,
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
                            fallback_runs.push((off, st));
                        }
                    }
                    if !fallback_runs.is_empty() {
                        p.memory_barrier()?;
                        for (r_off, st) in fallback_runs {
                            let conv_out1 =
                                conv_out_bf.view(r_off * qkv_dim, &[qkv_dim])?;
                            let gate1 = gate_bf.view(r_off * v_dim, &[v_dim])?;
                            let alpha1 =
                                alpha_bf.view(r_off * gdn.v_heads, &[gdn.v_heads])?;
                            let beta1 =
                                beta_bf.view(r_off * gdn.v_heads, &[gdn.v_heads])?;
                            let y1 = y_bf.view(r_off * v_dim, &[v_dim])?;
                            gdn::gdn_step_gated_fused(
                                ctx,
                                p,
                                &conv_out1,
                                &alpha1,
                                &beta1,
                                &gdn.a_log_f32,
                                &gdn.dt_bias_bf16,
                                st.state,
                                &gate1,
                                &gdn.norm_w_f32,
                                &y1,
                                scale,
                                gdn.k_heads,
                                gdn.eps,
                                gdn::GdnGate::Silu,
                            )?;
                        }
                    }
                } else {
                    let qk_stride = 2 * gdn.k_heads * gdn::GDN_HEAD_DIM;
                    let win_out = gs.conv_win_out_bf16.view(0, &[qkv_dim, 3])?;
                    let mut off = 0usize;
                    for run in runs {
                        let st = gdn_slot(run.state, kv_count, gdn_index)?;
                        let conv_win = st
                            .conv_bf16
                            .context("grouped GDN conv_bf16 missing")?;
                        if run.len == 1 {
                            let qkv1 = qkv_bf.view(off * qkv_dim, &[qkv_dim])?;
                            let conv_out1 =
                                conv_out_bf.view(off * qkv_dim, &[qkv_dim])?;
                            let gate1 = gate_bf.view(off * v_dim, &[v_dim])?;
                            let alpha1 =
                                alpha_bf.view(off * gdn.v_heads, &[gdn.v_heads])?;
                            let beta1 =
                                beta_bf.view(off * gdn.v_heads, &[gdn.v_heads])?;
                            let y1 = y_bf.view(off * v_dim, &[v_dim])?;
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
                                st.state,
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
                                    st.state,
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
                            let qkv_r =
                                qkv_bf.view(off * qkv_dim, &[run.len, qkv_dim])?;
                            let conv_out_r =
                                conv_out_bf.view(off * qkv_dim, &[run.len, qkv_dim])?;
                            let gate_r =
                                gate_bf.view(off * v_dim, &[run.len, v_dim])?;
                            let alpha_r = alpha_bf
                                .view(off * gdn.v_heads, &[run.len, gdn.v_heads])?;
                            let beta_r = beta_bf
                                .view(off * gdn.v_heads, &[run.len, gdn.v_heads])?;
                            let y_r = y_bf.view(off * v_dim, &[run.len, v_dim])?;
                            let conv_win_v = conv_win.view(0, &[qkv_dim, 3])?;
                            let qk_norm = gs
                                .qk_norm_bf16
                                .view(off * qk_stride, &[run.len, qk_stride])?;
                            let decay = gs
                                .decay_f32
                                .view(off * gdn.v_heads, &[run.len, gdn.v_heads])?;
                            let beta_f = gs
                                .beta_f32
                                .view(off * gdn.v_heads, &[run.len, gdn.v_heads])?;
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
                                &qkv_r,
                                &gdn.conv_w_bf16_kc,
                                &conv_out_r,
                            )?;
                            p.memory_barrier()?;
                            elementwise::copy_words(ctx, p, &win_out, &conv_win_v)?;
                            gdn::gdn_prefill(
                                ctx,
                                p,
                                &conv_out_r,
                                &alpha_r,
                                &beta_r,
                                &gdn.a_log_f32,
                                &gdn.dt_bias_bf16,
                                &staging,
                                st.state,
                                &y_r,
                                scale,
                                gdn.k_heads,
                            )?;
                            p.memory_barrier()?;
                            gdn::gated_rmsnorm(
                                ctx,
                                p,
                                &y_r,
                                &gate_r,
                                &gdn.norm_w_f32,
                                &y_r,
                                gdn.eps,
                                gdn::GdnGate::Silu,
                            )?;
                        }
                        off += run.len;
                    }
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
                f32_gemm_scratch,
            );
        }
    }

    flush_pass(pass)?;
    let mut off = 0usize;
    for run in runs {
        let inp_r = inp.view(off * h, &[run.len, h])?;
        let out_r = out.view(off * h, &[run.len, h])?;
        let st = gdn_slot(run.state, kv_count, gdn_index)?;
        run_gdn_block_host(
            ctx,
            gdn,
            &st,
            &inp_r,
            &out_r,
            run.len,
            dequant_scratch,
            f32_gemm_scratch,
        )?;
        off += run.len;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_gdn_block_host(
    ctx: &MetalContext,
    gdn: &LoadedGdn,
    st: &GdnSlotRef<'_>,
    inp: &Tensor,
    out: &Tensor,
    m: usize,
    dequant_scratch: &Tensor,
    f32_gemm_scratch: &Tensor,
) -> Result<()> {
    let qkv_dim = (2 * gdn.k_heads + gdn.v_heads) * gdn.head_dim;
    let v_dim = gdn.v_heads * gdn.head_dim;
    let k_dim = gdn.k_heads * gdn.head_dim;
    let qkv_t = Tensor::zeros(ctx, &[m, qkv_dim], DType::BF16)?;
    let gate_t = Tensor::zeros(ctx, &[m, v_dim], DType::BF16)?;
    let alpha_t = Tensor::zeros(ctx, &[m, gdn.v_heads], DType::BF16)?;
    let beta_t = Tensor::zeros(ctx, &[m, gdn.v_heads], DType::BF16)?;

    let mut pass = None;
    dispatch_linear_pass(
        ctx,
        &mut pass,
        &gdn.qkv,
        inp,
        &qkv_t,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
    dispatch_linear_pass(
        ctx,
        &mut pass,
        &gdn.gate,
        inp,
        &gate_t,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
    dispatch_linear_pass(
        ctx,
        &mut pass,
        &gdn.alpha,
        inp,
        &alpha_t,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
    dispatch_linear_pass(
        ctx,
        &mut pass,
        &gdn.beta,
        inp,
        &beta_t,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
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
    dispatch_linear_pass(
        ctx,
        &mut pass,
        &gdn.out,
        &y_t,
        out,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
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
