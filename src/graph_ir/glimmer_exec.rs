//! Standalone Graph IR execution engine for Muse Glimmer (`muse-glimmer`) GGUF
//! checkpoints, driven directly by a validated [`ModelGraphSpec`].
//!
//! Runs full 52-layer Muse Glimmer 1.5 30B through the exact same fast Vulkan
//! (Borealis) kernels and memory layout as `Glimmer` (`glimmer_qkv`,
//! `glimmer_residual`, `glimmer_logits`, `inkling2::glimmer_attention` with
//! Split-K / GQA-16 Ozaki / prefill-R4, SWA ring + linear global F16 KV cache,
//! optional `Q8_0` NAX 16x32 tile repacking, and `ProjectionRows` / `glm53`
//! projections) without depending on `crate::glimmer::Glimmer` or
//! `crate::glimmer::engine::*`.
//!
//! Compact synthetic geometries (such as [`crate::graph_ir::glimmer_spec_from_dims`])
//! execute through the same spec-driven state, scratch, and projection pipeline
//! using a host fallback only for the three shape-specialized Glimmer shaders
//! (`glimmer_qkv`, `glimmer_residual`, and `glimmer_attention`).

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::io::Read;

use anyhow::{Context as _, Result, bail, ensure};
use half::f16;

use crate::engine::cache::{Ring, copy_prefix};
use crate::engine::checkpoint;
use crate::engine::prefill;
use crate::engine::rows::{self, Layout, Run};
use crate::engine::scheduling::DEFAULT_MAX_BATCH;
use crate::engine::{PrefixVisitor, Segment, expect_layout_end};
use crate::gguf::{GgmlType, Gguf, Mapped};
use crate::glimmer::{ARCH, H, STOPS};
use crate::graph_ir::spec::{
    GraphOp, ModelGraphSpec, expand_layer_template, strip_weight_suffix,
};
use crate::graph_ir::validate::validate_spec_gguf;
use crate::kernels::elementwise::scale_softcap_f32;
use crate::kernels::gemma4;
use crate::kernels::glm53::{self, GemvMode, QWeight};
use crate::kernels::inkling2;
use crate::kernels::projection::ProjectionRows;
use crate::kernels::sample::SamplerScratch;
use crate::kernels::u32_bytes;
use crate::metal::{
    Buffer, ComputePass, GpuBuffer, Grid, MetalContext, MslVersion, PendingPass,
};
use crate::tensor::{DType, Tensor};

const CANONICAL_FF: usize = 19968;
const CANONICAL_Q: usize = 4096;
const CANONICAL_KV: usize = 256;
const CANONICAL_NQ: usize = 32;
const CANONICAL_NKV: usize = 2;
const CANONICAL_HD: usize = 128;
const CANONICAL_LAYERS: usize = 52;
const CANONICAL_WINDOW: usize = 2048;
const CANONICAL_CONTEXT: usize = 1 << 20;

const PREFILL_CHUNK: usize = 512;
const VERIFY: usize = 16;

const EMBED_NORM_EPS: f32 = 1e-5;
const PRE_NORM_EPS: f32 = 1e-5;
const POST_NORM_EPS: f32 = 1e-8;
const QK_NORM_EPS: f32 = 1e-5;
const DEFAULT_ROPE_THETA: f32 = 500_000.0;
const DEFAULT_LOGIT_SCALE: f32 = 0.19611613;
const DEFAULT_LOGIT_SOFTCAP: f32 = 20.0;

const CANONICAL_PARTIAL_ROW: usize =
    CANONICAL_NQ * inkling2::ATTN_SPLIT_MAX_CHUNKS * (CANONICAL_HD + 2);

const CANONICAL_PERSIST_FORMAT: &str = "glimmer15-f16-v1";

struct LayerSpec {
    q: String,
    k: String,
    v: String,
    gate: String,
    o: String,
    up: String,
    ff_gate: String,
    down: String,
    pre_attn: String,
    post_attn: String,
    q_norm: String,
    k_norm: String,
    pre_ff: String,
    post_ff: String,
    pre_attn_eps: f32,
    post_attn_eps: f32,
    pre_ff_eps: f32,
    post_ff_eps: f32,
    qk_eps: f32,
    is_local: bool,
    has_rope: bool,
    window: usize,
}

struct LayerWeights {
    q: QWeight,
    k: QWeight,
    v: QWeight,
    gate: QWeight,
    o: QWeight,
    up: QWeight,
    ff_gate: QWeight,
    down: QWeight,
    pre_attn: Tensor,
    post_attn: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    pre_ff: Tensor,
    post_ff: Tensor,
    pre_attn_eps: f32,
    post_attn_eps: f32,
    pre_ff_eps: f32,
    post_ff_eps: f32,
    qk_eps: f32,
    is_local: bool,
    has_rope: bool,
    window: usize,
}

impl LayerWeights {
    fn repackable_names(spec: &LayerSpec) -> [&str; 8] {
        [
            &spec.q,
            &spec.k,
            &spec.v,
            &spec.gate,
            &spec.o,
            &spec.up,
            &spec.ff_gate,
            &spec.down,
        ]
    }
}

/// Snapshot of a [`GlimmerGraphState`]'s local sliding-window rings in
/// chronological order. Global KV layers are append-only and prefix-reused.
#[derive(Clone)]
pub(crate) struct GlimmerGraphSnapshot {
    pos: usize,
    rings: Vec<Tensor>,
}

impl GlimmerGraphSnapshot {
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    pub(crate) fn bytes(&self) -> usize {
        self.rings.iter().map(Tensor::byte_len).sum()
    }

    pub(crate) fn layout(&self) -> Result<Vec<Segment>> {
        Ok(snapshot_layout(self.pos, self.rings.iter().cloned()))
    }
}

fn snapshot_layout(
    pos: usize,
    tensors: impl IntoIterator<Item = Tensor>,
) -> Vec<Segment> {
    let mut out = vec![Segment::Bytes((pos as u64).to_le_bytes().to_vec())];
    out.extend(tensors.into_iter().map(|t| Segment::tensor(&t)));
    out
}

/// Per-session F16 KV state for [`GlimmerGraphExec`]. Local layers use a ring
/// of `window + PREFILL_CHUNK` slots; global layers grow linearly up to `max`.
pub(crate) struct GlimmerGraphState {
    pos: usize,
    kv: Vec<[Tensor; 2]>,
    local_mask: Vec<bool>,
    window: usize,
    ring_slots: usize,
    kv_dim: usize,
    capacity: usize,
    max: usize,
}

fn alloc_kv_pair(
    ctx: &MetalContext,
    slots: usize,
    kv_dim: usize,
) -> Result<[Tensor; 2]> {
    let alloc = || Tensor::zeros(ctx, &[slots, kv_dim], DType::F16);
    Ok([alloc()?, alloc()?])
}

impl GlimmerGraphState {
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    pub(crate) fn advance(&mut self, n: usize) {
        self.pos += n;
    }

    pub(crate) fn reset(&mut self) -> Result<()> {
        self.pos = 0;
        Ok(())
    }

    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(crate) fn truncate(&mut self, pos: usize) {
        self.pos = self.pos.min(pos);
    }

    pub(crate) fn rollback(&mut self, n: usize) {
        self.pos = self.pos.saturating_sub(n);
    }

    pub(crate) fn bytes(&self) -> usize {
        self.kv.iter().flatten().map(Tensor::byte_len).sum()
    }

    pub(crate) fn can_snapshot_at(&self) -> bool {
        true
    }

    pub(crate) fn ensure_capacity(
        &mut self,
        ctx: &MetalContext,
        tokens: usize,
    ) -> Result<()> {
        if tokens <= self.capacity {
            return Ok(());
        }
        ensure!(tokens <= self.max, "Glimmer context exceeds {} tokens", self.max);
        let cap = tokens.max(self.capacity.saturating_mul(2)).min(self.max);
        for (i, old) in self.kv.iter_mut().enumerate() {
            if self.local_mask[i] {
                continue;
            }
            let new = alloc_kv_pair(ctx, cap, self.kv_dim)?;
            for (dst, src) in new.iter().zip(old.iter()) {
                copy_prefix(src, dst, self.pos * self.kv_dim)?;
            }
            *old = new;
        }
        self.capacity = cap;
        Ok(())
    }

    fn local_ring(&self) -> Ring {
        Ring { window: self.window, slots: self.ring_slots }
    }

    fn window_views(&self, pos: usize) -> Result<Vec<Tensor>> {
        let mut out = Vec::new();
        let plan = self.local_ring();
        for (i, pair) in self.kv.iter().enumerate() {
            if !self.local_mask[i] {
                continue;
            }
            for t in pair {
                for (start, count) in plan.runs(pos) {
                    out.push(t.view(start * self.kv_dim, &[count * self.kv_dim])?);
                }
            }
        }
        Ok(out)
    }

    fn take_snapshot(
        &self,
        ctx: &MetalContext,
        pos: usize,
    ) -> Result<GlimmerGraphSnapshot> {
        let rings = self
            .window_views(pos)?
            .into_iter()
            .map(|t| Tensor::from_bytes(ctx, t.raw_bytes(), t.shape(), t.dtype()))
            .collect::<Result<_>>()?;
        Ok(GlimmerGraphSnapshot { pos, rings })
    }

    pub(crate) fn snapshot(&self, ctx: &MetalContext) -> Result<GlimmerGraphSnapshot> {
        self.take_snapshot(ctx, self.pos)
    }

    pub(crate) fn snapshot_at(
        &self,
        ctx: &MetalContext,
        pos: usize,
        fed_from: usize,
    ) -> Result<Option<GlimmerGraphSnapshot>> {
        if !self.local_ring().holds(self.pos, fed_from, pos, VERIFY) {
            return Ok(None);
        }
        self.take_snapshot(ctx, pos).map(Some)
    }

    pub(crate) fn restore(
        &mut self,
        _ctx: &MetalContext,
        snapshot: &GlimmerGraphSnapshot,
    ) -> Result<()> {
        ensure!(snapshot.pos <= self.capacity, "snapshot exceeds context");
        let dst = self.window_views(snapshot.pos)?;
        ensure!(dst.len() == snapshot.rings.len(), "incompatible Glimmer snapshot");
        for (a, b) in dst.iter().zip(&snapshot.rings) {
            ensure!(
                a.byte_len() == b.byte_len(),
                "Glimmer snapshot ring length mismatch ({} != {})",
                b.byte_len(),
                a.byte_len()
            );
            a.write_bytes(b.raw_bytes())?;
        }
        self.pos = snapshot.pos;
        Ok(())
    }

    pub(crate) fn live_layout(&self) -> Result<Vec<Segment>> {
        Ok(snapshot_layout(self.pos, self.window_views(self.pos)?))
    }

    pub(crate) fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        ensure!(tokens <= from.pos, "prefix exceeds source");
        ensure!(
            self.local_mask == from.local_mask && self.kv_dim == from.kv_dim,
            "incompatible Glimmer state geometry"
        );
        self.ensure_capacity(ctx, tokens)?;
        for (i, dst_pair) in self.kv.iter().enumerate() {
            if self.local_mask[i] {
                continue;
            }
            for (dst, src) in dst_pair.iter().zip(&from.kv[i]) {
                copy_prefix(src, dst, tokens * self.kv_dim)?;
            }
        }
        Ok(())
    }

    pub(crate) fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        ensure!(tokens <= written, "Glimmer prefix {tokens} exceeds written {written}");
        for (i, pair) in self.kv.iter().enumerate() {
            if !self.local_mask[i] {
                for t in pair {
                    visitor.rows(t, 0, tokens, written - tokens, self.kv_dim)?;
                }
            }
        }
        Ok(())
    }
}

/// Reusable activation and attention scratch buffers for [`GlimmerGraphExec`].
pub(crate) struct GlimmerGraphScratch {
    tokens: Tensor,
    next: Tensor,
    verify_logits: Tensor,
    logits: Tensor,
    x: Tensor,
    h: Tensor,
    y: Tensor,
    xb: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    gate: Tensor,
    heads: Tensor,
    partial: Tensor,
    q_pack: Tensor,
    up: Tensor,
    ff_gate: Tensor,
}

impl GlimmerGraphScratch {
    pub(crate) fn new(ctx: &MetalContext, exec: &GlimmerGraphExec) -> Result<Self> {
        let f = |n| Tensor::zeros(ctx, &[n], DType::F32);
        let u = |n| Tensor::zeros(ctx, &[n], DType::U32);
        let logits_buf = f(VERIFY * exec.vocab_size)?;
        let partial_len = if exec.canonical {
            let partial_rows = if ctx.matrix_units() { VERIFY } else { PREFILL_CHUNK };
            partial_rows * CANONICAL_PARTIAL_ROW
        } else {
            1
        };
        let q_pack_len = if exec.canonical {
            VERIFY * inkling2::GLIMMER_Q_PACK_U32_PER_ROW
        } else {
            1
        };
        let xb_cols = if exec.canonical { exec.ff } else { exec.ff.max(exec.h) };
        Ok(Self {
            tokens: u(PREFILL_CHUNK)?,
            next: u(2)?,
            logits: logits_buf.view(0, &[exec.vocab_size])?,
            verify_logits: logits_buf,
            x: f(PREFILL_CHUNK * exec.h)?,
            h: f(PREFILL_CHUNK * exec.h)?,
            y: f(PREFILL_CHUNK * exec.h)?,
            xb: Tensor::zeros(ctx, &[PREFILL_CHUNK * xb_cols], DType::BF16)?,
            q: f(PREFILL_CHUNK * exec.q_dim)?,
            k: f(PREFILL_CHUNK * exec.kv_dim)?,
            v: f(PREFILL_CHUNK * exec.kv_dim)?,
            gate: f(PREFILL_CHUNK * exec.q_dim)?,
            heads: f(PREFILL_CHUNK * exec.q_dim)?,
            partial: f(partial_len)?,
            q_pack: u(q_pack_len)?,
            up: f(PREFILL_CHUNK * exec.ff)?,
            ff_gate: f(PREFILL_CHUNK * exec.ff)?,
        })
    }

    pub(crate) fn next_token(&self) -> &Tensor {
        &self.next
    }

    pub(crate) fn logits(&self) -> &Tensor {
        &self.logits
    }

    fn stage_tokens(&self, ids: &[u32], vocab_size: usize) -> Result<()> {
        ensure!(
            ids.iter().all(|&tok| (tok as usize) < vocab_size),
            "invalid Glimmer token id for vocab size {vocab_size}"
        );
        self.tokens.view(0, &[ids.len()])?.write_bytes(bytemuck::cast_slice(ids))
    }
}

/// Scratch buffers and per-session samplers for batched decode through
/// [`GlimmerGraphExec`].
pub(crate) struct GlimmerGraphBatchScratch {
    scratch: GlimmerGraphScratch,
    draws: Tensor,
    session_samplers: Vec<SamplerScratch>,
}

impl GlimmerGraphBatchScratch {
    pub(crate) fn new(ctx: &MetalContext, exec: &GlimmerGraphExec) -> Result<Self> {
        Ok(Self {
            scratch: GlimmerGraphScratch::new(ctx, exec)?,
            draws: Tensor::zeros(ctx, &[VERIFY], DType::U32)?,
            session_samplers: Vec::new(),
        })
    }

    pub(crate) fn scratch(&self) -> &GlimmerGraphScratch {
        &self.scratch
    }

    pub(crate) fn scratch_mut(&mut self) -> &mut GlimmerGraphScratch {
        &mut self.scratch
    }

    pub(crate) fn buffers(&self) -> rows::Buffers<'_> {
        rows::Buffers {
            tokens: &self.scratch.tokens,
            logits: &self.scratch.verify_logits,
            draws: &self.draws,
        }
    }

    pub(crate) fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        self.session_samplers.get(slot)
    }

    pub(crate) fn session_samplers_mut(&mut self) -> &mut Vec<SamplerScratch> {
        &mut self.session_samplers
    }

    pub(crate) fn resize_session_slots(
        &mut self,
        ctx: &MetalContext,
        vocab_size: usize,
        count: usize,
    ) -> Result<()> {
        crate::engine::scheduling::resize_slots(
            &mut self.session_samplers,
            count,
            || SamplerScratch::new(ctx, vocab_size),
        )
    }
}

/// Standalone Graph IR executor for Muse Glimmer GGUF checkpoints.
pub(crate) struct GlimmerGraphExec {
    layers: Vec<LayerWeights>,
    embed: QWeight,
    output: QWeight,
    norm: Tensor,
    buffers: Vec<Buffer>,
    vocab_size: usize,
    h: usize,
    ff: usize,
    q_dim: usize,
    kv_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rope_theta: f32,
    window: usize,
    ring_slots: usize,
    max_seq: usize,
    eos_token_ids: Vec<u32>,
    logit_scale: f32,
    logit_softcap: Option<f32>,
    final_norm_eps: f32,
    num_local: usize,
    num_global: usize,
    local_mask: Vec<bool>,
    /// True when the spec matches the canonical Muse Glimmer Vulkan ABI
    /// (`H = 6656`, `nq = 32`, `nkv = 2`, `head_dim = 128`, `window = 2048` on
    /// local layers, `rope_theta = 500_000.0`, pre-norms `1e-5`, post-norms
    /// `1e-8`, QK-norms `1e-5`).
    canonical: bool,
    /// True when `canonical` holds and final logits match `glimmer_logits`
    /// (`scale = 0.19611613`, `softcap = 20.0`).
    canonical_logits: bool,
    /// Original GGUF embedding bytes if `embed` cannot run on `gemma4::embed`
    /// (only populated for non-canonical compact tests using F32 or unaligned H).
    embed_host: Option<(GgmlType, usize, Vec<u8>)>,
    /// True when all projection weights can run through `glm53` GPU kernels.
    gpu_projections: bool,
}

fn supported_canonical_weight(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0 | GgmlType::Bf16
    )
}

fn resolve_weight_name(gguf: &Gguf, raw: &str) -> Result<String> {
    if gguf.require(raw).is_ok() {
        return Ok(raw.to_owned());
    }
    let with_suffix = format!("{}.weight", strip_weight_suffix(raw));
    ensure!(
        gguf.require(&with_suffix).is_ok(),
        "GGUF is missing tensor {raw:?} (also tried {with_suffix:?})"
    );
    Ok(with_suffix)
}

fn parse_layer_spec(
    spec: &ModelGraphSpec,
    gguf: &Gguf,
    layer_idx: usize,
) -> Result<LayerSpec> {
    let tpl_name = spec.layer_schedule.get(layer_idx).with_context(|| {
        format!("missing layer_schedule entry for layer {layer_idx}")
    })?;
    let ops = spec
        .layer_templates
        .get(tpl_name)
        .with_context(|| format!("unknown layer template {tpl_name:?}"))?;

    let expand =
        |name: &str| resolve_weight_name(gguf, &expand_layer_template(name, layer_idx));
    let is_glimmer_arch = spec.arch_family == ARCH;
    let norm_post_eps = |eps: f32| {
        if is_glimmer_arch && (eps - PRE_NORM_EPS).abs() < 1e-9 {
            POST_NORM_EPS
        } else {
            eps
        }
    };

    let mut pre_attn = None;
    let mut pre_attn_eps = spec.dims.rms_norm_eps;
    let mut post_attn = None;
    let mut post_attn_eps = POST_NORM_EPS;
    let mut pre_ff = None;
    let mut pre_ff_eps = spec.dims.rms_norm_eps;
    let mut post_ff = None;
    let mut post_ff_eps = POST_NORM_EPS;
    let mut q_norm = None;
    let mut k_norm = None;
    let mut qk_eps = spec.dims.rms_norm_eps;

    let mut linears_by_out: HashMap<&str, &str> = HashMap::new();
    let mut attn_q = None;
    let mut attn_k = None;
    let mut attn_v = None;
    let mut attn_gate_name = None;
    let mut attn_out_name = None;
    let mut attn_gate = None;
    let mut attn_o = None;
    let mut is_local = false;
    let mut window = 0usize;
    let mut has_rope = false;

    let mut silu_gate_name = None;
    let mut silu_up_name = None;
    let mut silu_out_name = None;
    let mut ffn_down = None;

    let mut seen_attn = false;
    let mut seen_attn_add = false;
    let mut seen_silu = false;

    for op in ops {
        match op {
            GraphOp::RmsNorm { input, output, weight, eps, zero_centered } => {
                ensure!(
                    !zero_centered,
                    "GlimmerGraphExec does not support zero-centered RMSNorm on layer {layer_idx}"
                );
                let w = expand(weight)?;
                if !seen_attn && input == "x" {
                    pre_attn = Some(w);
                    pre_attn_eps = *eps;
                } else if seen_attn
                    && !seen_attn_add
                    && Some(input.as_str()) == attn_out_name
                {
                    post_attn = Some(w);
                    post_attn_eps = norm_post_eps(*eps);
                } else if seen_attn_add && !seen_silu && input == "x" {
                    pre_ff = Some(w);
                    pre_ff_eps = *eps;
                } else if seen_silu && output != "h" {
                    post_ff = Some(w);
                    post_ff_eps = norm_post_eps(*eps);
                }
            }
            GraphOp::Linear { input, output, weight, bias, .. } => {
                ensure!(
                    bias.is_none(),
                    "GlimmerGraphExec does not support biased linear op {weight:?} on layer {layer_idx}"
                );
                linears_by_out.insert(output.as_str(), weight.as_str());
                if seen_attn && !seen_attn_add && attn_o.is_none() {
                    attn_o = Some(expand(weight)?);
                    attn_out_name = Some(output.as_str());
                } else if seen_silu
                    && silu_out_name == Some(input.as_str())
                    && ffn_down.is_none()
                {
                    ffn_down = Some(expand(weight)?);
                }
            }
            GraphOp::QkNorm { q_weight, k_weight, eps, zero_centered, .. } => {
                ensure!(
                    !zero_centered,
                    "GlimmerGraphExec does not support zero-centered QK-norm on layer {layer_idx}"
                );
                q_norm = Some(expand(q_weight)?);
                k_norm = Some(expand(k_weight)?);
                qk_eps = *eps;
            }
            GraphOp::Rope { .. } => {
                has_rope = true;
            }
            GraphOp::GqaAttention {
                q,
                k,
                v,
                gate,
                sliding_window,
                logit_softcap,
                kv_source_layer,
                ..
            } => {
                ensure!(
                    kv_source_layer.is_none(),
                    "GlimmerGraphExec does not support shared KV layers on layer {layer_idx}"
                );
                ensure!(
                    logit_softcap.is_none(),
                    "GlimmerGraphExec does not support attention logit softcap on layer {layer_idx}"
                );
                seen_attn = true;
                attn_q =
                    linears_by_out.get(q.as_str()).map(|w| expand(w)).transpose()?;
                attn_k =
                    linears_by_out.get(k.as_str()).map(|w| expand(w)).transpose()?;
                attn_v =
                    linears_by_out.get(v.as_str()).map(|w| expand(w)).transpose()?;
                if let Some(g) = gate.as_deref() {
                    attn_gate_name = Some(g);
                    attn_gate = linears_by_out.get(g).map(|w| expand(w)).transpose()?;
                }
                if let Some(win) = sliding_window {
                    is_local = true;
                    window = *win;
                }
            }
            GraphOp::SiluMul { gate, up, output } => {
                seen_silu = true;
                silu_gate_name = Some(gate.as_str());
                silu_up_name = Some(up.as_str());
                silu_out_name = Some(output.as_str());
            }
            GraphOp::Add { .. } => {
                if seen_attn && !seen_attn_add {
                    seen_attn_add = true;
                }
            }
            other => {
                bail!("unsupported op {other:?} in GlimmerGraphExec layer {layer_idx}");
            }
        }
    }

    ensure!(
        attn_gate_name.is_some(),
        "GlimmerGraphExec layer {layer_idx} requires output-gated GqaAttention"
    );
    let ff_gate = silu_gate_name
        .and_then(|n| linears_by_out.get(n))
        .map(|w| expand(w))
        .transpose()?
        .with_context(|| format!("layer {layer_idx} missing ffn_gate projection"))?;
    let up = silu_up_name
        .and_then(|n| linears_by_out.get(n))
        .map(|w| expand(w))
        .transpose()?
        .with_context(|| format!("layer {layer_idx} missing ffn_up projection"))?;

    Ok(LayerSpec {
        q: attn_q.with_context(|| format!("layer {layer_idx} missing attn_q"))?,
        k: attn_k.with_context(|| format!("layer {layer_idx} missing attn_k"))?,
        v: attn_v.with_context(|| format!("layer {layer_idx} missing attn_v"))?,
        gate: attn_gate
            .with_context(|| format!("layer {layer_idx} missing attn_gate"))?,
        o: attn_o.with_context(|| format!("layer {layer_idx} missing attn_output"))?,
        up,
        ff_gate,
        down: ffn_down
            .with_context(|| format!("layer {layer_idx} missing ffn_down"))?,
        pre_attn: pre_attn
            .with_context(|| format!("layer {layer_idx} missing attn_norm"))?,
        post_attn: post_attn.with_context(|| {
            format!("layer {layer_idx} missing post_attention_norm")
        })?,
        q_norm: q_norm
            .with_context(|| format!("layer {layer_idx} missing attn_q_norm"))?,
        k_norm: k_norm
            .with_context(|| format!("layer {layer_idx} missing attn_k_norm"))?,
        pre_ff: pre_ff
            .with_context(|| format!("layer {layer_idx} missing ffn_norm"))?,
        post_ff: post_ff
            .with_context(|| format!("layer {layer_idx} missing post_ffw_norm"))?,
        pre_attn_eps,
        post_attn_eps,
        pre_ff_eps,
        post_ff_eps,
        qk_eps,
        is_local,
        has_rope,
        window,
    })
}

impl GlimmerGraphExec {
    /// Loads a validated Muse Glimmer [`ModelGraphSpec`] from an open GGUF,
    /// enabling `Q8_0` NAX 16x32 tile repacking when `LILY_REPACK_Q8=1`.
    pub(crate) fn load_gguf(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
    ) -> Result<Self> {
        Self::load_gguf_with_repack(ctx, gguf, spec, max_seq, false)
    }

    /// Loads a validated Muse Glimmer [`ModelGraphSpec`] from an open GGUF
    /// with explicit `repack_q8` control (also honoring `LILY_REPACK_Q8=1`).
    pub(crate) fn load_gguf_with_repack(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
        repack_q8: bool,
    ) -> Result<Self> {
        let validated = validate_spec_gguf(spec, gguf).map_err(|report| {
            anyhow::anyhow!(
                "invalid Muse Glimmer graph spec: {}",
                report.to_repair_prompt()
            )
        })?;
        let spec = &validated.spec;
        let d = &spec.dims;
        ensure!(d.num_layers > 0, "GlimmerGraphExec requires at least 1 layer");
        ensure!(
            d.num_key_value_heads > 0
                && d.num_attention_heads.is_multiple_of(d.num_key_value_heads),
            "num_attention_heads ({}) must be a multiple of num_key_value_heads ({})",
            d.num_attention_heads,
            d.num_key_value_heads
        );

        let embed_name = resolve_weight_name(gguf, &spec.embeddings.embed_tokens)?;
        let norm_name = resolve_weight_name(gguf, &spec.embeddings.final_norm)?;
        let lm_head_name = if d.tie_word_embeddings || spec.embeddings.lm_head.is_none()
        {
            embed_name.clone()
        } else {
            resolve_weight_name(
                gguf,
                spec.embeddings.lm_head.as_deref().expect("checked is_some"),
            )?
        };
        ensure!(
            !spec.embeddings.final_norm_zero_centered,
            "GlimmerGraphExec does not support zero-centered final norm"
        );

        let mut layer_specs = Vec::with_capacity(d.num_layers);
        for i in 0..d.num_layers {
            layer_specs.push(parse_layer_spec(spec, gguf, i)?);
        }

        let window = layer_specs
            .iter()
            .filter(|l| l.is_local)
            .map(|l| l.window)
            .max()
            .unwrap_or(0);
        ensure!(
            layer_specs.iter().filter(|l| l.is_local).all(|l| l.window == window),
            "GlimmerGraphExec requires a uniform sliding window across local layers"
        );

        let q_dim = d.num_attention_heads * d.head_dim;
        let kv_dim = d.num_key_value_heads * d.head_dim;
        let logit_scale = spec.embeddings.logit_scale.unwrap_or(DEFAULT_LOGIT_SCALE);
        let logit_softcap = spec.embeddings.logit_softcap;

        let canonical = d.hidden_size == H
            && d.intermediate_size == CANONICAL_FF
            && q_dim == CANONICAL_Q
            && kv_dim == CANONICAL_KV
            && d.num_attention_heads == CANONICAL_NQ
            && d.num_key_value_heads == CANONICAL_NKV
            && d.head_dim == CANONICAL_HD
            && (spec.rope.theta - DEFAULT_ROPE_THETA).abs() < 1e-2
            && layer_specs.iter().all(|l| {
                l.has_rope == l.is_local
                    && (!l.is_local || l.window == CANONICAL_WINDOW)
                    && (l.pre_attn_eps - PRE_NORM_EPS).abs() < 1e-9
                    && (l.pre_ff_eps - PRE_NORM_EPS).abs() < 1e-9
                    && (l.qk_eps - QK_NORM_EPS).abs() < 1e-9
                    && (l.post_attn_eps - POST_NORM_EPS).abs() < 1e-12
                    && (l.post_ff_eps - POST_NORM_EPS).abs() < 1e-12
            });
        let canonical_logits = canonical
            && (logit_scale - DEFAULT_LOGIT_SCALE).abs() < 1e-6
            && logit_softcap.is_some_and(|c| (c - DEFAULT_LOGIT_SOFTCAP).abs() < 1e-6);

        if canonical {
            for name in [&embed_name, &lm_head_name] {
                let t = gguf.require(name)?;
                ensure!(
                    supported_canonical_weight(t.ty),
                    "expected {name} in {{Q4K, Q5K, Q6K, Q8_0, Bf16}}, got {:?}",
                    t.ty
                );
            }
            for ls in &layer_specs {
                for name in LayerWeights::repackable_names(ls) {
                    let t = gguf.require(name)?;
                    ensure!(
                        supported_canonical_weight(t.ty),
                        "expected {name} in {{Q4K, Q5K, Q6K, Q8_0, Bf16}}, got {:?}",
                        t.ty
                    );
                }
            }
        }

        let do_repack = cfg!(target_os = "linux")
            && ctx.matrix_units()
            && glm53::repack_q8_enabled(repack_q8);
        let mut repack_names: HashSet<String> = HashSet::new();
        if do_repack {
            let mut consider = |name: &str| {
                if name == embed_name {
                    return;
                }
                if let Ok(t) = gguf.require(name)
                    && t.ty == GgmlType::Q8_0
                    && t.row_len() >= 32
                    && t.row_len().is_multiple_of(32)
                {
                    repack_names.insert(name.to_owned());
                }
            };
            for ls in &layer_specs {
                for name in LayerWeights::repackable_names(ls) {
                    consider(name);
                }
            }
            consider(&lm_head_name);
        }

        let mapped = if repack_names.is_empty() {
            Mapped::map(ctx, gguf)?
        } else {
            Mapped::map_only(ctx, gguf, |t| !repack_names.contains(t.name.as_str()))?
        };
        let mut buffers = mapped.buffers();
        let mut repacked: HashMap<String, QWeight> =
            HashMap::with_capacity(repack_names.len());
        if !repack_names.is_empty() {
            let t0 = std::time::Instant::now();
            let mut total_bytes: u64 = 0;
            // Repack in 4-layer chunks (~2 GiB temporary mapping peak) into
            // 512-byte-aligned contiguous slabs.
            let mut batches: Vec<Vec<String>> = Vec::new();
            for chunk in layer_specs.chunks(4) {
                let mut names = Vec::new();
                for ls in chunk {
                    for name in LayerWeights::repackable_names(ls) {
                        if repack_names.contains(name) {
                            names.push(name.to_owned());
                        }
                    }
                }
                if !names.is_empty() {
                    batches.push(names);
                }
            }
            if repack_names.contains(&lm_head_name) {
                batches.push(vec![lm_head_name.clone()]);
            }
            for batch in batches {
                let batch_set: HashSet<&str> =
                    batch.iter().map(String::as_str).collect();
                let tmp = Mapped::map_only(ctx, gguf, |t| {
                    batch_set.contains(t.name.as_str())
                })?;
                let mut plan = Vec::with_capacity(batch.len());
                let mut slab_bytes = 0usize;
                for name in &batch {
                    let src = tmp.q(name)?;
                    let bytes = glm53::repack_q8_0_nax_tile_bytes(src.cols, src.rows)?;
                    let off = slab_bytes.next_multiple_of(512);
                    slab_bytes = off + bytes;
                    plan.push((name.clone(), src, off, bytes));
                }
                let slab_buf = ctx.new_buffer_uninit(slab_bytes)?;
                let slab_t =
                    Tensor::from_buffer(slab_buf.clone(), &[slab_bytes], DType::I8)?;
                let pass = ctx.begin_concurrent()?;
                let mut out_batch = Vec::with_capacity(plan.len());
                for (name, src, off, bytes) in plan {
                    let view = slab_t.view(off, &[bytes])?;
                    let dst = glm53::repack_q8_0_nax_tile_into(ctx, &pass, &src, view)?;
                    total_bytes += bytes as u64;
                    out_batch.push((name, dst));
                }
                pass.commit_wait()?;
                drop(tmp);
                buffers.push(slab_buf);
                for (name, dst) in out_batch {
                    repacked.insert(name, dst);
                }
            }
            eprintln!(
                "glimmer_exec: repacked {} Q8_0 tensors ({:.2} GiB) into NAX 16x32 tiles in {:.2}s",
                repacked.len(),
                total_bytes as f64 / (1u64 << 30) as f64,
                t0.elapsed().as_secs_f64()
            );
        }

        let mut take_q = |name: &str| -> Result<QWeight> {
            if let Some(w) = repacked.remove(name) { Ok(w) } else { mapped.q(name) }
        };

        let mut layers = Vec::with_capacity(layer_specs.len());
        let mut local_mask = Vec::with_capacity(layer_specs.len());
        for ls in &layer_specs {
            local_mask.push(ls.is_local);
            layers.push(LayerWeights {
                q: take_q(&ls.q)?,
                k: take_q(&ls.k)?,
                v: take_q(&ls.v)?,
                gate: take_q(&ls.gate)?,
                o: take_q(&ls.o)?,
                up: take_q(&ls.up)?,
                ff_gate: take_q(&ls.ff_gate)?,
                down: take_q(&ls.down)?,
                pre_attn: mapped.f32(&ls.pre_attn)?,
                post_attn: mapped.f32(&ls.post_attn)?,
                q_norm: mapped.f32(&ls.q_norm)?,
                k_norm: mapped.f32(&ls.k_norm)?,
                pre_ff: mapped.f32(&ls.pre_ff)?,
                post_ff: mapped.f32(&ls.post_ff)?,
                pre_attn_eps: ls.pre_attn_eps,
                post_attn_eps: ls.post_attn_eps,
                pre_ff_eps: ls.pre_ff_eps,
                post_ff_eps: ls.post_ff_eps,
                qk_eps: ls.qk_eps,
                is_local: ls.is_local,
                has_rope: ls.has_rope,
                window: ls.window,
            });
        }

        let embed = mapped.q(&embed_name)?;
        let output = if lm_head_name == embed_name {
            embed.clone()
        } else {
            take_q(&lm_head_name)?
        };
        let norm = mapped.f32(&norm_name)?;

        let embed_gpu_ok = d.hidden_size.is_multiple_of(32)
            && matches!(
                embed.ty,
                GgmlType::Q8_0
                    | GgmlType::Q5K
                    | GgmlType::Q6K
                    | GgmlType::Q4K
                    | GgmlType::Bf16
            );
        let embed_host = if embed_gpu_ok {
            None
        } else {
            let info = gguf.require(&embed_name)?;
            let raw = gguf.read_bytes(info.offset, info.bytes as usize)?;
            Some((info.ty, info.row_len(), raw))
        };

        let gpu_projections = layers.iter().all(|l| {
            [&l.q, &l.k, &l.v, &l.gate, &l.o, &l.up, &l.ff_gate, &l.down]
                .into_iter()
                .all(|w| w.cols.is_multiple_of(32) && supported_canonical_weight(w.ty))
        }) && output.cols.is_multiple_of(32)
            && supported_canonical_weight(output.ty);

        let num_local = local_mask.iter().filter(|&&l| l).count();
        let num_global = local_mask.len() - num_local;
        let ring_slots = if window > 0 { window + PREFILL_CHUNK } else { 0 };
        let spec_max = d.max_position_embeddings.max(1);
        let clamped_max = if canonical {
            max_seq.clamp(1, spec_max.min(CANONICAL_CONTEXT))
        } else {
            max_seq.clamp(1, spec_max)
        };
        let eos_token_ids = if d.eos_token_ids.is_empty() {
            STOPS.to_vec()
        } else {
            d.eos_token_ids.clone()
        };

        Ok(Self {
            layers,
            embed,
            output,
            norm,
            buffers,
            vocab_size: d.vocab_size,
            h: d.hidden_size,
            ff: d.intermediate_size,
            q_dim,
            kv_dim,
            num_q_heads: d.num_attention_heads,
            num_kv_heads: d.num_key_value_heads,
            head_dim: d.head_dim,
            rope_theta: spec.rope.theta,
            window,
            ring_slots,
            max_seq: clamped_max,
            eos_token_ids,
            logit_scale,
            logit_softcap,
            final_norm_eps: d.rms_norm_eps,
            num_local,
            num_global,
            local_mask,
            canonical,
            canonical_logits,
            embed_host,
            gpu_projections,
        })
    }

    pub(crate) fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub(crate) fn max_seq(&self) -> usize {
        self.max_seq
    }

    pub(crate) fn eos_token_ids(&self) -> Vec<u32> {
        self.eos_token_ids.clone()
    }

    pub(crate) fn prefill_chunk_tokens(&self) -> usize {
        PREFILL_CHUNK
    }

    pub(crate) fn kv_format_name(&self) -> &'static str {
        "f16"
    }

    pub(crate) fn is_canonical(&self) -> bool {
        self.canonical
    }

    #[allow(dead_code)]
    pub(crate) fn weight_buffers(&self) -> Vec<&GpuBuffer> {
        self.buffers.iter().map(std::rc::Rc::as_ref).collect()
    }

    pub(crate) fn owned_weight_buffers(&self) -> Vec<Buffer> {
        self.buffers.clone()
    }

    pub(crate) fn bytes_per_token(&self) -> usize {
        self.num_global * 4 * self.kv_dim
    }

    pub(crate) fn session_bytes(&self, capacity: usize, checkpoints: usize) -> usize {
        let local = self.num_local * 4 * self.kv_dim;
        let checkpoint_rows = checkpoints.saturating_mul(capacity.min(self.window));
        capacity
            .saturating_mul(self.bytes_per_token())
            .saturating_add(local.saturating_mul(self.ring_slots))
            .saturating_add(checkpoint_rows.saturating_mul(local))
    }

    #[allow(dead_code)]
    pub(crate) fn rotation_reserve(&self, max_seq: usize) -> usize {
        self.rotation_reserve_with_checkpoints(max_seq, 0)
    }

    pub(crate) fn rotation_reserve_with_checkpoints(
        &self,
        max_seq: usize,
        checkpoints: usize,
    ) -> usize {
        let cap = max_seq.saturating_add(VERIFY).saturating_mul(2).min(self.max_seq);
        self.session_bytes(cap, checkpoints)
            .saturating_add(cap.saturating_mul(4 * self.kv_dim))
    }

    pub(crate) fn max_batch_rows(&self) -> usize {
        if self.canonical { VERIFY.min(DEFAULT_MAX_BATCH) } else { 0 }
    }

    pub(crate) fn persistence_format(&self) -> String {
        if self.canonical
            && self.layers.len() == CANONICAL_LAYERS
            && self.window == CANONICAL_WINDOW
        {
            CANONICAL_PERSIST_FORMAT.to_owned()
        } else {
            format!(
                "glimmer-graph-f16-v1-l{}-k{}-w{}",
                self.layers.len(),
                self.kv_dim,
                self.window
            )
        }
    }

    pub(crate) fn read_snapshot(
        &self,
        ctx: &MetalContext,
        r: &mut dyn Read,
    ) -> Result<GlimmerGraphSnapshot> {
        let pos = checkpoint::read_position(r, self.max_seq)?;
        let mut rings = Vec::new();
        if self.num_local > 0 {
            let plan = Ring { window: self.window, slots: self.ring_slots };
            for _ in 0..(2 * self.num_local) {
                for (_, n) in plan.runs(pos) {
                    let t = Tensor::zeros(ctx, &[n * self.kv_dim], DType::F16)?;
                    t.fill_from(r)?;
                    rings.push(t);
                }
            }
        }
        expect_layout_end(r, "Glimmer snapshot")?;
        Ok(GlimmerGraphSnapshot { pos, rings })
    }

    pub(crate) fn new_state(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<GlimmerGraphState> {
        let capacity = capacity.max(1);
        let max = if self.canonical {
            self.max_seq.saturating_add(VERIFY).min(CANONICAL_CONTEXT)
        } else {
            self.max_seq
        };
        ensure!(capacity <= max, "Glimmer capacity {capacity} exceeds {max}");
        let kv = self
            .local_mask
            .iter()
            .map(|&is_local| {
                alloc_kv_pair(
                    ctx,
                    if is_local { self.ring_slots } else { capacity },
                    self.kv_dim,
                )
            })
            .collect::<Result<_>>()?;
        Ok(GlimmerGraphState {
            pos: 0,
            kv,
            local_mask: self.local_mask.clone(),
            window: self.window,
            ring_slots: self.ring_slots,
            kv_dim: self.kv_dim,
            capacity,
            max,
        })
    }

    #[allow(dead_code)]
    pub(crate) fn new_scratch(
        &self,
        ctx: &MetalContext,
    ) -> Result<GlimmerGraphScratch> {
        GlimmerGraphScratch::new(ctx, self)
    }

    pub(crate) fn new_batch_scratch(
        &self,
        ctx: &MetalContext,
    ) -> Result<GlimmerGraphBatchScratch> {
        GlimmerGraphBatchScratch::new(ctx, self)
    }

    /// Runs prefill over `tokens` in chunks of [`PREFILL_CHUNK`], returning the
    /// final token's logits when `logits` is true.
    pub(crate) fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut GlimmerGraphState,
        scratch: &mut GlimmerGraphScratch,
        tokens: &[u32],
        logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        ensure!(!tokens.is_empty(), "empty Glimmer prefill");
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        prefill::chunks(tokens, PREFILL_CHUNK, &|| false, |part, last| {
            let need_logits = usize::from(last && logits);
            scratch.stage_tokens(part, self.vocab_size)?;
            let layout = Layout::Sequence { state, len: part.len() };
            self.forward_and_wait(ctx, &layout, scratch, &scratch.tokens, need_logits)?;
            state.pos += part.len();
            Ok(())
        })?;
        if logits { Ok(Some(scratch.logits.to_f32()?)) } else { Ok(None) }
    }

    /// Runs a single decode step for `token`, advancing `state.pos` by 1 and
    /// returning the resulting `[vocab_size]` F32 logits.
    pub(crate) fn decode_step(
        &self,
        ctx: &MetalContext,
        state: &mut GlimmerGraphState,
        scratch: &GlimmerGraphScratch,
        token: u32,
    ) -> Result<Vec<f32>> {
        ensure!((token as usize) < self.vocab_size, "invalid Glimmer token {token}");
        state.ensure_capacity(ctx, state.pos + 1)?;
        scratch.stage_tokens(&[token], self.vocab_size)?;
        let layout = Layout::Sequence { state, len: 1 };
        let token_view = scratch.tokens.view(0, &[1])?;
        self.forward_and_wait(ctx, &layout, scratch, &token_view, 1)?;
        state.pos += 1;
        scratch.logits.to_f32()
    }

    /// Encodes a pipelined single-token decode pass on canonical Muse Glimmer
    /// without waiting for GPU completion, reading the input token from
    /// `token_buf` and writing F32 logits into `out_logits`.
    #[allow(dead_code)]
    pub(crate) fn encode_decode_step<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &GlimmerGraphState,
        scratch: &GlimmerGraphScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<PendingPass<'c>> {
        self.encode_decode_step_pass(ctx, state, scratch, token_buf, out_logits)?
            .commit()
    }

    /// Same as [`Self::encode_decode_step`], returning the open [`ComputePass`]
    /// so callers can fuse `sample_f32` into the same GPU submission.
    pub(crate) fn encode_decode_step_pass<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &GlimmerGraphState,
        scratch: &GlimmerGraphScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<ComputePass<'c>> {
        ensure!(
            self.canonical,
            "pipelined GPU decode requires canonical Muse Glimmer geometry"
        );
        ensure!(
            state.pos + 1 <= state.capacity(),
            "Glimmer step exceeds cache capacity"
        );
        ensure!(
            out_logits.dtype() == DType::F32 && out_logits.numel() >= self.vocab_size,
            "out_logits must be F32 with at least {} elements",
            self.vocab_size
        );
        let p = ctx.begin_concurrent()?;
        p.set_short();
        let layout = Layout::Sequence { state, len: 1 };
        self.encode_canonical_rows(
            ctx,
            &p,
            &layout,
            scratch,
            token_buf,
            1,
            Some(out_logits),
        )?;
        Ok(p)
    }

    /// Encodes a continuous-batch decode pass for canonical Muse Glimmer and
    /// commits it as a [`PendingPass`].
    #[allow(dead_code)]
    pub(crate) fn encode_batch<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &GlimmerGraphBatchScratch,
        layout: &Layout<'_, GlimmerGraphState>,
        ids: &Tensor,
    ) -> Result<PendingPass<'c>> {
        self.encode_batch_pass(ctx, batch_scratch, layout, ids)?.commit()
    }

    /// Same as [`Self::encode_batch`], returning the open [`ComputePass`] so
    /// [`rows::DeviceGraph`] callers can chain batched sampling in the same pass.
    #[allow(dead_code)]
    pub(crate) fn encode_batch_pass<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &GlimmerGraphBatchScratch,
        layout: &Layout<'_, GlimmerGraphState>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let runs: Vec<Run<'_, GlimmerGraphState>> = layout.runs().collect();
        self.encode_batch_runs(
            ctx,
            batch_scratch,
            runs,
            layout.len(),
            matches!(layout, Layout::Blocks(_)),
            ids,
        )
    }

    /// Encodes a continuous-batch pass from extracted [`Run`]s, allowing
    /// enum-wrapped [`rows::DeviceGraph`] callers to dispatch without
    /// rebuilding a slice of typed `BatchRow`s.
    pub(crate) fn encode_batch_runs<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &GlimmerGraphBatchScratch,
        runs: Vec<Run<'_, GlimmerGraphState>>,
        total_len: usize,
        is_blocks: bool,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        ensure!(
            self.canonical,
            "pipelined GPU batching requires canonical Muse Glimmer geometry"
        );
        let p = ctx.begin_concurrent()?;
        p.set_short();
        p.set_label("decode rows");
        self.encode_canonical_runs(
            ctx,
            &p,
            &runs,
            total_len,
            is_blocks,
            &batch_scratch.scratch,
            ids,
            total_len,
            None,
        )?;
        Ok(p)
    }

    fn forward_and_wait(
        &self,
        ctx: &MetalContext,
        layout: &Layout<'_, GlimmerGraphState>,
        sc: &GlimmerGraphScratch,
        ids: &Tensor,
        logits: usize,
    ) -> Result<()> {
        if self.canonical {
            let p = ctx.begin_concurrent()?;
            if layout.len() <= VERIFY {
                p.set_short();
            }
            self.encode_canonical_rows(ctx, &p, layout, sc, ids, logits, None)?;
            p.commit_wait()
        } else {
            self.forward_compact(ctx, layout, sc, ids, logits)
        }
    }

    fn project(
        ctx: &MetalContext,
        p: &ComputePass<'_>,
        xb: &Tensor,
        x: &Tensor,
        sets: &[(&QWeight, &Tensor)],
        rows: usize,
    ) -> Result<()> {
        let policy = ProjectionRows { len: rows, gemv_limit: VERIFY };
        policy.project_with_scratch(ctx, p, xb, x, sets, GemvMode::Standard)?;
        p.memory_barrier()
    }

    fn apply_logits(
        &self,
        ctx: &MetalContext,
        p: &ComputePass<'_>,
        logits_buf: &Tensor,
        logits_rows: usize,
    ) -> Result<()> {
        if self.canonical_logits {
            let pipeline = ctx.pipeline("glimmer_logits", "", MslVersion::V3_1)?;
            p.dispatch_at(
                &pipeline,
                &[logits_buf.binding()],
                &[],
                Grid::Threads {
                    grid: (logits_rows * self.vocab_size, 1, 1),
                    threadgroup: (256, 1, 1),
                },
            )?;
        } else {
            let n = logits_rows * self.vocab_size;
            let view = if logits_buf.numel() == n {
                Cow::Borrowed(logits_buf)
            } else {
                Cow::Owned(logits_buf.view(0, &[n])?)
            };
            scale_softcap_f32(
                ctx,
                p,
                &view,
                self.logit_scale,
                self.logit_softcap.unwrap_or(0.0),
            )?;
        }
        p.memory_barrier()
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_canonical_rows(
        &self,
        ctx: &MetalContext,
        p: &ComputePass<'_>,
        layout: &Layout<'_, GlimmerGraphState>,
        sc: &GlimmerGraphScratch,
        ids: &Tensor,
        logits: usize,
        out_logits: Option<&Tensor>,
    ) -> Result<()> {
        let runs: Vec<Run<'_, GlimmerGraphState>> = layout.runs().collect();
        self.encode_canonical_runs(
            ctx,
            p,
            &runs,
            layout.len(),
            matches!(layout, Layout::Blocks(_)),
            sc,
            ids,
            logits,
            out_logits,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_canonical_runs(
        &self,
        ctx: &MetalContext,
        p: &ComputePass<'_>,
        runs: &[Run<'_, GlimmerGraphState>],
        m: usize,
        is_blocks: bool,
        sc: &GlimmerGraphScratch,
        ids: &Tensor,
        logits: usize,
        out_logits: Option<&Tensor>,
    ) -> Result<()> {
        ensure!(
            (1..=PREFILL_CHUNK).contains(&m) && logits <= m.min(VERIFY),
            "invalid Glimmer run len={m} logits={logits}"
        );
        for run in runs {
            ensure!(
                run.state.pos + run.len <= run.state.capacity(),
                "Glimmer step ({} + {}) exceeds cache capacity {}",
                run.state.pos,
                run.len,
                run.state.capacity()
            );
        }

        gemma4::embed(ctx, p, &self.embed, ids, &sc.y, m, 1.0)?;
        p.memory_barrier()?;
        inkling2::rms_norm(ctx, p, &sc.y, None, &sc.x, m, self.h, EMBED_NORM_EPS)?;
        p.memory_barrier()?;
        inkling2::rms_norm(
            ctx,
            p,
            &sc.x,
            Some(&self.layers[0].pre_attn),
            &sc.h,
            m,
            self.h,
            self.layers[0].pre_attn_eps,
        )?;
        p.memory_barrier()?;

        let qkv_pipe = ctx.pipeline("glimmer_qkv", "", MslVersion::V3_1)?;
        let res_pipe = ctx.pipeline("glimmer_residual", "", MslVersion::V3_1)?;

        for (i, l) in self.layers.iter().enumerate() {
            Self::project(
                ctx,
                p,
                &sc.xb,
                &sc.h,
                &[(&l.q, &sc.q), (&l.k, &sc.k), (&l.v, &sc.v), (&l.gate, &sc.gate)],
                m,
            )?;

            for run in runs {
                let [k, v] = &run.state.kv[i];
                p.dispatch_at(
                    &qkv_pipe,
                    &[
                        run.packed(&sc.q, self.q_dim)?.binding(),
                        run.packed(&sc.k, self.kv_dim)?.binding(),
                        run.packed(&sc.v, self.kv_dim)?.binding(),
                        l.q_norm.binding(),
                        l.k_norm.binding(),
                        k.binding(),
                        v.binding(),
                    ],
                    &[
                        &u32_bytes(run.state.pos),
                        &u32_bytes(k.shape()[0]),
                        &u32_bytes(usize::from(l.is_local)),
                    ],
                    Grid::Threadgroups {
                        groups: (9, run.len, 1),
                        threadgroup: (128, 1, 1),
                    },
                )?;
            }
            p.memory_barrier()?;

            for run in runs {
                let [k, v] = &run.state.kv[i];
                let window = if l.is_local { l.window } else { 0 };
                let width = if is_blocks {
                    inkling2::glimmer_run_width(
                        run.state.pos,
                        run.len,
                        window,
                        ctx.matrix_units(),
                    )
                } else {
                    run.len
                };
                for within in (0..run.len).step_by(width) {
                    let sub_len = width.min(run.len - within);
                    let sub = Run {
                        state: run.state,
                        len: sub_len,
                        offset: run.offset + within,
                    };
                    let q_pack = if sub.len <= VERIFY {
                        sub.packed(&sc.q_pack, inkling2::GLIMMER_Q_PACK_U32_PER_ROW)?
                    } else {
                        Cow::Borrowed(&sc.q_pack)
                    };
                    inkling2::glimmer_attention(
                        ctx,
                        p,
                        &*sub.packed(&sc.q, self.q_dim)?,
                        k,
                        v,
                        &*sub.packed(&sc.gate, self.q_dim)?,
                        &*sub.packed(&sc.heads, self.q_dim)?,
                        &*sub.packed(&sc.partial, CANONICAL_PARTIAL_ROW)?,
                        &*q_pack,
                        sub.len,
                        sub.state.pos + within,
                        window,
                        sub.len > VERIFY && ctx.matrix_units(),
                    )?;
                }
            }
            p.memory_barrier()?;

            Self::project(ctx, p, &sc.xb, &sc.heads, &[(&l.o, &sc.y)], m)?;
            p.dispatch_at(
                &res_pipe,
                &[
                    sc.y.binding(),
                    sc.x.binding(),
                    l.post_attn.binding(),
                    l.pre_ff.binding(),
                    sc.h.binding(),
                ],
                &[],
                Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (832, 1, 1) },
            )?;
            p.memory_barrier()?;

            Self::project(
                ctx,
                p,
                &sc.xb,
                &sc.h,
                &[(&l.ff_gate, &sc.ff_gate), (&l.up, &sc.up)],
                m,
            )?;
            inkling2::silu_mul(ctx, p, &sc.ff_gate, &sc.up, &sc.up, m * self.ff)?;
            p.memory_barrier()?;

            Self::project(ctx, p, &sc.xb, &sc.up, &[(&l.down, &sc.y)], m)?;
            let next_norm = self.layers.get(i + 1).map_or(&self.norm, |n| &n.pre_attn);
            p.dispatch_at(
                &res_pipe,
                &[
                    sc.y.binding(),
                    sc.x.binding(),
                    l.post_ff.binding(),
                    next_norm.binding(),
                    sc.h.binding(),
                ],
                &[],
                Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (832, 1, 1) },
            )?;
            p.memory_barrier()?;
        }

        if logits != 0 {
            let x = sc.h.view((m - logits) * self.h, &[logits * self.h])?;
            let dst = out_logits.unwrap_or(&sc.verify_logits);
            GemvMode::Standard.sets_chunked(
                ctx,
                p,
                &[(&self.output, dst)],
                &x,
                logits,
            )?;
            p.memory_barrier()?;
            self.apply_logits(ctx, p, dst, logits)?;
        }
        Ok(())
    }

    fn forward_compact(
        &self,
        ctx: &MetalContext,
        layout: &Layout<'_, GlimmerGraphState>,
        sc: &GlimmerGraphScratch,
        ids: &Tensor,
        logits: usize,
    ) -> Result<()> {
        let m = layout.len();
        ensure!(
            (1..=PREFILL_CHUNK).contains(&m) && logits <= m.min(VERIFY),
            "invalid Glimmer run len={m} logits={logits}"
        );
        for run in layout.runs() {
            ensure!(
                run.state.pos + run.len <= run.state.capacity(),
                "Glimmer step exceeds cache capacity"
            );
        }

        if let Some((ty, row_len, raw)) = &self.embed_host {
            let tok_ids = ids.view(0, &[m])?.to_u32()?;
            let row_bytes = ty.row_bytes(*row_len)?;
            let mut y = vec![0.0f32; m * self.h];
            for (r, &tok) in tok_ids.iter().enumerate() {
                ensure!(
                    (tok as usize) < self.vocab_size,
                    "invalid Glimmer token {tok}"
                );
                let start = (tok as usize) * row_bytes;
                crate::gguf::dequantize(
                    *ty,
                    &raw[start..start + row_bytes],
                    &mut y[r * self.h..(r + 1) * self.h],
                )?;
            }
            sc.y.view(0, &[m * self.h])?.write_bytes(bytemuck::cast_slice(&y))?;
        } else {
            let p = ctx.begin_concurrent()?;
            gemma4::embed(ctx, &p, &self.embed, ids, &sc.y, m, 1.0)?;
            p.commit_wait()?;
        }

        let p = ctx.begin_concurrent()?;
        inkling2::rms_norm(ctx, &p, &sc.y, None, &sc.x, m, self.h, EMBED_NORM_EPS)?;
        p.memory_barrier()?;
        inkling2::rms_norm(
            ctx,
            &p,
            &sc.x,
            Some(&self.layers[0].pre_attn),
            &sc.h,
            m,
            self.h,
            self.layers[0].pre_attn_eps,
        )?;
        p.commit_wait()?;

        ensure!(
            self.gpu_projections,
            "compact GlimmerGraphExec requires GPU-compatible projection dtypes and cols % 32 == 0"
        );

        for (i, l) in self.layers.iter().enumerate() {
            let p = ctx.begin_concurrent()?;
            Self::project(
                ctx,
                &p,
                &sc.xb,
                &sc.h,
                &[(&l.q, &sc.q), (&l.k, &sc.k), (&l.v, &sc.v), (&l.gate, &sc.gate)],
                m,
            )?;
            p.commit_wait()?;

            self.compact_qkv_and_attn(layout, sc, i, l)?;

            let p = ctx.begin_concurrent()?;
            Self::project(ctx, &p, &sc.xb, &sc.heads, &[(&l.o, &sc.y)], m)?;
            p.commit_wait()?;
            self.compact_residual_norm(
                sc,
                &l.post_attn,
                l.post_attn_eps,
                &l.pre_ff,
                l.pre_ff_eps,
                m,
            )?;

            let p = ctx.begin_concurrent()?;
            Self::project(
                ctx,
                &p,
                &sc.xb,
                &sc.h,
                &[(&l.ff_gate, &sc.ff_gate), (&l.up, &sc.up)],
                m,
            )?;
            p.memory_barrier()?;
            inkling2::silu_mul(ctx, &p, &sc.ff_gate, &sc.up, &sc.up, m * self.ff)?;
            p.memory_barrier()?;
            Self::project(ctx, &p, &sc.xb, &sc.up, &[(&l.down, &sc.y)], m)?;
            p.commit_wait()?;

            let next_norm = self.layers.get(i + 1).map_or(&self.norm, |n| &n.pre_attn);
            let next_eps =
                self.layers.get(i + 1).map_or(self.final_norm_eps, |n| n.pre_attn_eps);
            self.compact_residual_norm(
                sc,
                &l.post_ff,
                l.post_ff_eps,
                next_norm,
                next_eps,
                m,
            )?;
        }

        if logits != 0 {
            let p = ctx.begin_concurrent()?;
            let x = sc.h.view((m - logits) * self.h, &[logits * self.h])?;
            GemvMode::Standard.sets_chunked(
                ctx,
                &p,
                &[(&self.output, &sc.verify_logits)],
                &x,
                logits,
            )?;
            p.memory_barrier()?;
            self.apply_logits(ctx, &p, &sc.verify_logits, logits)?;
            p.commit_wait()?;
        }
        Ok(())
    }

    fn compact_residual_norm(
        &self,
        sc: &GlimmerGraphScratch,
        post_w: &Tensor,
        post_eps: f32,
        pre_w: &Tensor,
        pre_eps: f32,
        m: usize,
    ) -> Result<()> {
        let h = self.h;
        let y = sc.y.view(0, &[m * h])?.to_f32()?;
        let mut x = sc.x.view(0, &[m * h])?.to_f32()?;
        let pw = post_w.to_f32()?;
        let nw = pre_w.to_f32()?;
        let mut out_h = vec![0.0f32; m * h];
        for r in 0..m {
            let yr = &y[r * h..(r + 1) * h];
            let xr = &mut x[r * h..(r + 1) * h];
            let hr = &mut out_h[r * h..(r + 1) * h];
            let sum_y: f32 = yr.iter().map(|v| v * v).sum();
            let inv_y = 1.0 / (sum_y / h as f32 + post_eps).sqrt();
            let mut sum_x = 0.0f32;
            for j in 0..h {
                xr[j] += yr[j] * inv_y * pw[j];
                sum_x += xr[j] * xr[j];
            }
            let inv_x = 1.0 / (sum_x / h as f32 + pre_eps).sqrt();
            for j in 0..h {
                hr[j] = xr[j] * inv_x * nw[j];
            }
        }
        sc.x.view(0, &[m * h])?.write_bytes(bytemuck::cast_slice(&x))?;
        sc.h.view(0, &[m * h])?.write_bytes(bytemuck::cast_slice(&out_h))
    }

    fn compact_qkv_and_attn(
        &self,
        layout: &Layout<'_, GlimmerGraphState>,
        sc: &GlimmerGraphScratch,
        layer_idx: usize,
        l: &LayerWeights,
    ) -> Result<()> {
        let m = layout.len();
        let nq = self.num_q_heads;
        let nkv = self.num_kv_heads;
        let hd = self.head_dim;
        let group = nq / nkv;
        let scale = 1.0 / (hd as f32).sqrt();

        let mut q = sc.q.view(0, &[m * self.q_dim])?.to_f32()?;
        let mut k = sc.k.view(0, &[m * self.kv_dim])?.to_f32()?;
        let v = sc.v.view(0, &[m * self.kv_dim])?.to_f32()?;
        let gate = sc.gate.view(0, &[m * self.q_dim])?.to_f32()?;
        let qn = l.q_norm.to_f32()?;
        let kn = l.k_norm.to_f32()?;
        let mut out = vec![0.0f32; m * self.q_dim];

        let rms_rope = |vec: &mut [f32], w: &[f32], pos: usize, apply_rope: bool| {
            let sum: f32 = vec.iter().map(|val| val * val).sum();
            let inv = 1.0 / (sum / hd as f32 + l.qk_eps).sqrt();
            for d in 0..hd {
                vec[d] *= inv * w[d];
            }
            if apply_rope {
                for j in 0..(hd / 2) {
                    let freq = self.rope_theta.powf(-(2.0 * j as f32) / hd as f32);
                    let angle = pos as f32 * freq;
                    let (s, c) = angle.sin_cos();
                    let x0 = vec[2 * j];
                    let x1 = vec[2 * j + 1];
                    vec[2 * j] = x0 * c - x1 * s;
                    vec[2 * j + 1] = x0 * s + x1 * c;
                }
            }
        };

        for run in layout.runs() {
            let [k_cache, v_cache] = &run.state.kv[layer_idx];
            let slots = k_cache.shape()[0];
            let k_bytes = k_cache.contents();
            let v_bytes = v_cache.contents();
            let mut k_f16: Vec<u16> = bytemuck::cast_slice(k_bytes).to_vec();
            let mut v_f16: Vec<u16> = bytemuck::cast_slice(v_bytes).to_vec();

            for r in 0..run.len {
                let row = run.offset + r;
                let pos = run.state.pos + r;
                let slot = if l.is_local { pos % slots } else { pos };

                for head in 0..nq {
                    let off = row * self.q_dim + head * hd;
                    rms_rope(&mut q[off..off + hd], &qn, pos, l.has_rope);
                }
                for head in 0..nkv {
                    let off = row * self.kv_dim + head * hd;
                    rms_rope(&mut k[off..off + hd], &kn, pos, l.has_rope);
                    let dst_off = slot * self.kv_dim + head * hd;
                    for d in 0..hd {
                        k_f16[dst_off + d] = f16::from_f32(k[off + d]).to_bits();
                        v_f16[dst_off + d] = f16::from_f32(v[off + d]).to_bits();
                    }
                }
            }

            k_cache.write_bytes(bytemuck::cast_slice(&k_f16))?;
            v_cache.write_bytes(bytemuck::cast_slice(&v_f16))?;

            for r in 0..run.len {
                let row = run.offset + r;
                let pos = run.state.pos + r;
                let k_start =
                    if l.is_local { (pos + 1).saturating_sub(l.window) } else { 0 };
                for head in 0..nq {
                    let kv_h = head / group;
                    let q_off = row * self.q_dim + head * hd;
                    let q_vec = &q[q_off..q_off + hd];
                    let g_vec = &gate[q_off..q_off + hd];
                    let mut scores = Vec::with_capacity(pos + 1 - k_start);
                    let mut max_s = f32::NEG_INFINITY;
                    for key_pos in k_start..=pos {
                        let slot = if l.is_local { key_pos % slots } else { key_pos };
                        let k_off = slot * self.kv_dim + kv_h * hd;
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += q_vec[d] * f16::from_bits(k_f16[k_off + d]).to_f32();
                        }
                        let s = dot * scale;
                        max_s = max_s.max(s);
                        scores.push((slot, s));
                    }
                    let mut denom = 0.0f32;
                    let mut acc = vec![0.0f32; hd];
                    for (slot, s) in scores {
                        let p = (s - max_s).exp();
                        denom += p;
                        let v_off = slot * self.kv_dim + kv_h * hd;
                        for d in 0..hd {
                            acc[d] += p * f16::from_bits(v_f16[v_off + d]).to_f32();
                        }
                    }
                    let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                    for d in 0..hd {
                        let sig = 1.0 / (1.0 + (-g_vec[d]).exp());
                        out[q_off + d] = acc[d] * inv * sig;
                    }
                }
            }
        }

        sc.heads.view(0, &[m * self.q_dim])?.write_bytes(bytemuck::cast_slice(&out))
    }
}
