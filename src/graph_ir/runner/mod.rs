//! Native GPU executor for validated and optimized [`ModelGraphSpec`] graphs.
//!
//! Loads weights directly through [`crate::weights::Loader`] (supporting both
//! MLX 4/6/8-bit affine triples and raw BF16 matrices), allocates per-attention
//! KV caches and reusable scratch buffers on [`MetalContext`], and dispatches
//! Lily's native Vulkan (Borealis) kernels.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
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

mod experts;
mod forward;
mod load;
mod mamba;
mod mtp;
mod projection;
mod recurrent;
mod spec;

use experts::{gguf_moe_down_supports, gguf_moe_gate_up_supports};
#[cfg(target_os = "linux")]
use forward::match_dense_attn_at;
use projection::dequant_affine_row_into;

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
/// policy, optional `LILY_PREFILL_CHUNK` override and model `max_pos`.
/// A successful ANE load can subsequently reduce it to the program width.
fn choose_prefill_chunk(
    ctx: &MetalContext,
    max_pos: usize,
    constrained_memory: bool,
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
    max_pos.max(1).min(requested)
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
    context.saturating_add(LOOKAHEAD).min(attention::MAX_SEQ) / 4 * 4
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

/// Optional loader flags for [`LoadedGraph::load_validated_gguf_with_options`].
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
    /// Context to reserve before admitting optional dense ANE programs.
    #[cfg(target_os = "linux")]
    pub(crate) session_max_seq: Option<usize>,
    /// How cached GDN states are stored in session snapshots (`Exact` or `Int8`).
    pub(crate) cached_states: crate::kernels::state_codec::CachedStates,
    /// Maximum speculative draft count requested (`--mtp-drafts`).
    pub(crate) mtp_drafts: usize,
    /// Explicit second gate: generic server defaults can request drafts.
    pub(crate) transcribe_mtp: bool,
    /// Original model path for sibling `mtp-*.gguf` discovery when `gguf.path`
    /// differs from the user-supplied checkpoint path.
    pub(crate) source_path: Option<std::path::PathBuf>,
    /// Enable ANE prefill offload for dense `qwen35` GGUFs on non-matrix-unit Linux GPUs.
    pub(crate) enable_ane: bool,
    /// Requested attention K/V cache format (`--kv-cache` / `LILY_KV_CACHE`).
    pub(crate) kv_format: KvFormat,
    /// Optional runtime LoRA adapter directory (`--lora <DIR>`).
    pub(crate) lora: Option<std::path::PathBuf>,
}

impl Default for GraphLoadOptions {
    fn default() -> Self {
        Self {
            dflash2: None,
            draft_depth: 0,
            memory_limit: None,
            session_checkpoints: None,
            #[cfg(target_os = "linux")]
            session_max_seq: None,
            cached_states: crate::kernels::state_codec::CachedStates::default(),
            mtp_drafts: 0,
            transcribe_mtp: false,
            source_path: None,
            enable_ane: true,
            kv_format: KvFormat::Bf16,
            lora: None,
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
    /// Ungated ReLU² routed and shared experts (Nemotron-H); `expert_gate`
    /// then aliases `expert_up` and `shared_gate` is `None`.
    relu2: bool,
    /// Sigmoid routing with this F32 `[num_experts]` selection bias
    /// (`None`: softmax routing).
    router_bias: Option<Tensor>,
    /// Multiplier of the routed experts' weights (sigmoid routing only).
    routed_scale: f32,
}

/// A loaded Mamba-2 mixer ([`crate::graph_ir::spec::GraphOp::Mamba2Block`]).
struct LoadedMamba {
    /// `[z | xBC | dt]` input projection and the output projection.
    in_proj: LinearWeights,
    out_proj: LinearWeights,
    /// F32 `[conv_dim, conv_kernel]` conv taps (oldest first) and `[conv_dim]` bias.
    conv_w: Tensor,
    conv_b: Tensor,
    /// F32 `[heads]`: `-exp(A_log)`, the skip `D` and the dt bias.
    a: Tensor,
    d: Tensor,
    dt_bias: Tensor,
    /// F32 `[heads * head_dim]` gated group RMSNorm weights.
    norm_w: Tensor,
    dims: crate::kernels::mamba2::ScanDims,
    conv_kernel: usize,
    eps: f32,
}

impl LoadedMamba {
    /// The input projection's width: z, xBC and dt.
    fn proj_dim(&self) -> usize {
        self.dims.inner() + self.dims.conv_dim() + self.dims.heads
    }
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
    /// Mamba-2 mixer; its recurrent state and conv window ride in the GDN
    /// slot `gdn_index` (`gdn_shapes` holds an equal-sized GDN geometry).
    Mamba2Block {
        gdn_index: usize,
        input: String,
        output: String,
        mamba: Box<LoadedMamba>,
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

#[derive(Clone, Copy)]
enum ActRows {
    Prefill,
    Verify,
}

impl ActRows {
    fn capacity(self, max_m: usize) -> usize {
        match self {
            Self::Prefill => max_m,
            Self::Verify => max_m.min(MAX_BATCH_ROWS),
        }
    }
}

type ActSlots = BTreeMap<(String, usize), ActRows>;

/// MTP prompt and packed session catch-up only materialize keys and values.
/// The remaining block runs on a draft token or a bounded verification window.
fn add_mtp_slots(slots: &mut ActSlots, extra: Vec<(String, usize)>) {
    for (name, width) in extra {
        let rows = match name.as_str() {
            "mtp_x" | "mtp_xn" | "mtp_k" | "mtp_v" => ActRows::Prefill,
            _ => ActRows::Verify,
        };
        // A wired trunk may already use the same name and width at full length.
        slots.entry((name, width)).or_insert(rows);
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
    fn new(ctx: &MetalContext, max_m: usize, act_slots: &ActSlots) -> Result<Self> {
        let mut slots: HashMap<String, HashMap<usize, [Tensor; 2]>> = HashMap::new();
        for ((name, width), rows) in act_slots {
            let shape = [rows.capacity(max_m), *width];
            let b0 = Tensor::zeros(ctx, &shape, DType::BF16)?;
            let b1 = Tensor::zeros(ctx, &shape, DType::BF16)?;
            slots.entry(name.clone()).or_default().insert(*width, [b0, b1]);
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

fn collect_act_slots(spec: &ModelGraphSpec, layers: &[LoadedLayer]) -> ActSlots {
    collect_act_slots_inner(spec.dims.hidden_size, "x", layers)
        .into_iter()
        .map(|slot| (slot, ActRows::Prefill))
        .collect()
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
                | LoadedOp::MoeBlock { output, .. }
                | LoadedOp::Mamba2Block { output, .. } => {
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
    max_proj_bf16: usize,
}

impl GdnScratchCfg {
    fn record(&mut self, gdn: &LoadedGdn) {
        if gdn.head_dim != qwen36::GDN_DIM || gdn.conv_kernel != 4 {
            return;
        }
        if gdn.tiled_key_heads {
            self.has_tiled = true;
            // Only affine inputs can take the BF16 staging route in
            // dispatch_gdn_f32_proj. Each cast releases the shared buffer.
            for w in [&gdn.qkv, &gdn.gate, &gdn.alpha, &gdn.beta] {
                if matches!(w, LinearWeights::Affine(_)) {
                    self.max_proj_bf16 = self.max_proj_bf16.max(w.out_features());
                }
            }
        } else {
            self.has_grouped = true;
        }
        let qkv_dim = (2 * gdn.k_heads + gdn.v_heads) * gdn.head_dim;
        self.max_qkv_dim = self.max_qkv_dim.max(qkv_dim);
        self.max_v_dim = self.max_v_dim.max(gdn.v_heads * gdn.head_dim);
        self.max_v_heads = self.max_v_heads.max(gdn.v_heads);
        self.max_k_heads = self.max_k_heads.max(gdn.k_heads);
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
        if let Some(sg) = moe.shared_gate.as_ref().or(moe.shared_up.as_ref()) {
            self.max_shared_inter = self.max_shared_inter.max(sg.out_features());
        }
        if let (LinearWeights::Gguf(g), LinearWeights::Gguf(u), LinearWeights::Gguf(d)) =
            (&moe.expert_gate, &moe.expert_up, &moe.expert_down)
            && g.parts.len() == 1
            && u.parts.len() == 1
            && d.parts.len() == 1
            && moe.num_experts <= 512
        {
            let (gq, uq, dq) = (&g.parts[0], &u.parts[0], &d.parts[0]);
            let grouped = if moe.relu2 {
                // `experts::run_relu2_moe_block`'s grouped prefill.
                qwen_gguf::moe_grouped_relu2_supports(uq.ty, dq.ty)
            } else {
                qwen_gguf::moe_grouped_supports(gq.ty, dq.ty)
                    || qwen_gguf::moe_grouped_sgemm_supports(gq.ty, dq.ty)
            };
            if grouped {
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
    /// Precomputed `(decay, beta)` or `(log_decay, beta)` gate pairs for
    /// hoisted `qwen36::gdn_with_prep` (`[max_m_pad * max_v_heads * 2]` F32).
    gates_f32: Tensor,
    /// Optional 5-tensor staging for non-NAX M8 32-row two-pass chunked GDN
    /// prefill (`qwen36_gdn_wy_m8` + `qwen36_gdn_scan_m8`), gated by hardware
    /// capability (`qwen36::gdn_m8_chunk_supported`).
    m8_chunk: Option<[Tensor; 5]>,
    m8_max_m: usize,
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
            let (m8_chunk, m8_max_m) = if max_m >= qwen36::GDN_M8_CHUNK_MIN_ROWS
                && cfg.max_k_heads > 0
                && cfg.max_v_heads > 0
                && qwen36::gdn_m8_chunk_supported(ctx)
            {
                let shapes = qwen36::gdn_m8_chunk_shapes(
                    max_m,
                    cfg.max_k_heads,
                    cfg.max_v_heads,
                );
                let t = |i: usize| Tensor::zeros(ctx, &[shapes[i].0], shapes[i].1);
                (Some([t(0)?, t(1)?, t(2)?, t(3)?, t(4)?]), max_m)
            } else {
                (None, 0)
            };
            let gates_rows = if m8_chunk.is_some() {
                max_m.next_multiple_of(qwen36::GDN_M8_CHUNK)
            } else {
                max_m
            };
            Some(GdnTiledScratch {
                qkv_f32: Tensor::zeros(ctx, &[max_m * cfg.max_qkv_dim], DType::F32)?,
                gate_f32: Tensor::zeros(ctx, &[max_m * cfg.max_v_dim], DType::F32)?,
                alpha_f32: Tensor::zeros(ctx, &[max_m * cfg.max_v_heads], DType::F32)?,
                beta_f32: Tensor::zeros(ctx, &[max_m * cfg.max_v_heads], DType::F32)?,
                c_f32: Tensor::zeros(ctx, &[max_m * cfg.max_qkv_dim], DType::F32)?,
                o_f32: Tensor::zeros(ctx, &[max_m * cfg.max_v_dim], DType::F32)?,
                y_bf16: Tensor::zeros(ctx, &[max_m, cfg.max_v_dim], DType::BF16)?,
                proj_bf16: Tensor::zeros(
                    ctx,
                    &[(max_m * cfg.max_proj_bf16).max(1)],
                    DType::BF16,
                )?,
                gchunk,
                gchunk_max_m,
                gates_f32: Tensor::zeros(
                    ctx,
                    &[gates_rows * cfg.max_v_heads.max(1) * 2],
                    DType::F32,
                )?,
                m8_chunk,
                m8_max_m,
            })
        } else {
            None
        };
        let grouped = if cfg.has_grouped {
            Some(GdnGroupedScratch {
                qkv_bf16: Tensor::zeros(ctx, &[max_m, cfg.max_qkv_dim], DType::BF16)?,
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
                gate_bf16: Tensor::zeros(ctx, &[max_m, cfg.max_v_dim], DType::BF16)?,
                alpha_bf16: Tensor::zeros(ctx, &[max_m, cfg.max_v_heads], DType::BF16)?,
                beta_bf16: Tensor::zeros(ctx, &[max_m, cfg.max_v_heads], DType::BF16)?,
                y_bf16: Tensor::zeros(ctx, &[max_m, cfg.max_v_dim], DType::BF16)?,
                qk_norm_bf16: Tensor::zeros(
                    ctx,
                    &[max_m, 2 * cfg.max_k_heads * gdn::GDN_HEAD_DIM],
                    DType::BF16,
                )?,
                decay_f32: Tensor::zeros(ctx, &[max_m, cfg.max_v_heads], DType::F32)?,
                beta_f32: Tensor::zeros(ctx, &[max_m, cfg.max_v_heads], DType::F32)?,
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

/// Per-pass Mamba-2 buffers sized for the widest layer and `max_m` rows:
/// the BF16 input projection, the F32 conv output, the F32 scan output and
/// the BF16 normalized output fed to the output projection.
struct MambaScratch {
    proj: Tensor,
    xbc: Tensor,
    y: Tensor,
    yn: Tensor,
}

impl MambaScratch {
    /// `None` when no layer is a Mamba-2 mixer.
    fn for_graph(
        ctx: &MetalContext,
        layers: &[LoadedLayer],
        max_m: usize,
    ) -> Result<Option<Self>> {
        let (mut proj, mut conv, mut inner) = (0usize, 0usize, 0usize);
        for layer in layers {
            for op in &layer.ops {
                if let LoadedOp::Mamba2Block { mamba, .. } = op {
                    proj = proj.max(mamba.proj_dim());
                    conv = conv.max(mamba.dims.conv_dim());
                    inner = inner.max(mamba.dims.inner());
                }
            }
        }
        if proj == 0 {
            return Ok(None);
        }
        Ok(Some(Self {
            proj: Tensor::zeros(ctx, &[max_m, proj], DType::BF16)?,
            xbc: Tensor::zeros(ctx, &[max_m, conv], DType::F32)?,
            y: Tensor::zeros(ctx, &[max_m, inner], DType::F32)?,
            yn: Tensor::zeros(ctx, &[max_m, inner], DType::BF16)?,
        }))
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
                } else if matches!(op, LoadedOp::Mamba2Block { .. }) {
                    // Mamba only uses the two-row snapshot path, never GDN replay.
                    layers.push(None);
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

/// Qwen normalizes and rotates its keys and uses a final RMSNorm. Nemotron
/// instead has plain NoPE keys and a bias-free LayerNorm on the draft head.
enum MtpNorm {
    Qwen { k_norm: Tensor },
    Nemotron { zero_bias: Tensor, eps: f32 },
}

/// A companion or inline MTP block (`blk.<n_layer>`): a
/// full-attention block with its MoE or dense MLP, fed by `eh_proj` of the next
/// token's normed embedding and the trunk's normed hidden state, reusing the
/// trunk's embedding and LM head.
struct MtpW {
    layer: LoadedLayer,
    attn_norm: Tensor,
    kv_weight: LinearWeights,
    norm: MtpNorm,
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

/// Per-session state for a companion or inline MTP head.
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
    /// Per-call script guard; only the Transcribe verifier installs it.
    pub(in crate::graph_ir) transcribe_mask: Option<Tensor>,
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
        let mtp_hn = Tensor::zeros(
            ctx,
            &[if has_mtp { verify_rows * h } else { 1 }],
            DType::F32,
        )?;
        let mtp_hn_bf16 = Tensor::zeros(
            ctx,
            &[if has_mtp { verify_rows * h } else { 2 }],
            DType::BF16,
        )?;
        let mtp_hn_step =
            Tensor::zeros(ctx, &[if has_mtp { h } else { 1 }], DType::F32)?;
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
            transcribe_mask: None,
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
    act_slots: ActSlots,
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
    /// Attention K/V cache format for `LinearKv` slots (`Bf16` or `Q4`).
    pub(crate) kv_format: KvFormat,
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
    /// Optional BF16 K/V staging buffers (`[max_kvh, cap, 256]`) used to
    /// dequantize `KvFormat::Q4` caches for matrix-unit `sdpa_prefill`.
    kv_staging: Option<[Tensor; 2]>,
    dequant_scratch: Tensor,
    f32_gemm_scratch: Tensor,
    fused_scratch: Tensor,
    ids_buf: Tensor,
    final_norm_out: Tensor,
    final_norm_out_batch: Tensor,
    gdn: Option<GdnScratch>,
    moe: Option<MoeScratch>,
    mamba: Option<MambaScratch>,
    /// Soft-token rows for the next forward pass: `(row within the packed
    /// rows, BF16 [len, hidden])`, copied over the looked-up embeddings
    /// (speech prompts, `GraphModel::prefill_until_media`). Set right before
    /// a chunk and cleared right after it.
    pub(crate) media_rows: std::cell::RefCell<Vec<(usize, Tensor)>>,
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
        let mamba = MambaScratch::for_graph(ctx, &graph.layers, max_m)?;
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
        let max_kvh = graph.kv_shapes.iter().map(|&(kvh, _)| kvh).max().unwrap_or(0);
        let has_hd256 = graph.kv_shapes.iter().any(|&(_, hd)| hd == 256);
        let kv_staging = if graph.kv_format == KvFormat::Q4 && max_kvh > 0 && has_hd256
        {
            let cap = max_seq.min(16384);
            Some([
                Tensor::zeros(ctx, &[max_kvh, cap, 256], DType::BF16)?,
                Tensor::zeros(ctx, &[max_kvh, cap, 256], DType::BF16)?,
            ])
        } else {
            None
        };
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
            kv_staging,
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
            mamba,
            media_rows: std::cell::RefCell::new(Vec::new()),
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
        if graph.kv_format == KvFormat::Q4 {
            let want_cap = max_seq.min(16384);
            if let Some([ks, _]) = &self.kv_staging
                && ks.shape()[1] < want_cap
            {
                let max_kvh = ks.shape()[0];
                self.kv_staging = Some([
                    Tensor::zeros(ctx, &[max_kvh, want_cap, 256], DType::BF16)?,
                    Tensor::zeros(ctx, &[max_kvh, want_cap, 256], DType::BF16)?,
                ]);
            }
        }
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
    if moe.relu2 {
        // `experts::run_relu2_moe_block`'s kernel conditions.
        let _ = moe_cfg;
        return match (&moe.expert_up, &moe.expert_down) {
            (LinearWeights::Gguf(u), LinearWeights::Gguf(d))
                if u.parts.len() == 1 && d.parts.len() == 1 =>
            {
                let (uq, dq) = (&u.parts[0], &d.parts[0]);
                let (e, inter) = (moe.num_experts, moe.intermediate_size);
                qwen_gguf::moe_up_relu2_supports(uq.ty)
                    && gguf_moe_down_supports(dq.ty)
                    && uq.rows == e * inter
                    && dq.rows == e * h
                    && inter <= dq.cols
                    && uq.cols == h
                    && h.is_multiple_of(32)
                    && inter.is_multiple_of(32)
                    && e <= crate::kernels::mamba2::MAX_ROUTER_EXPERTS
                    && moe.top_k <= 32
                    && m > 0
            }
            _ => false,
        };
    }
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

    #[cfg(all(test, target_os = "linux"))]
    pub(super) fn dequant_scratch_bytes(&self) -> usize {
        self.exec.dequant_scratch.byte_len()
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

    #[cfg(test)]
    pub(super) fn tiled_proj_scratch_elems(&self) -> Option<usize> {
        Some(self.exec.gdn.as_ref()?.tiled.as_ref()?.proj_bf16.numel())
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

#[cfg(test)]
#[path = "../../../tests/unit/graph_ir/runner_slots.rs"]
mod slots_tests;
