//! Adapts Lily's declarative [`LoadedGraph`] executor to the server,
//! benchmark, and probe [`LanguageModel`] contracts.
//!
//! Each session owns an independent set of position-indexed BF16 KV caches
//! and optional FP32 GDN recurrent states ([`GraphState`]). Pure-attention
//! snapshots carry zero GPU payload bytes; hybrid GDN snapshots clone each
//! layer's FP32 state and conv window, and both support the disk session tier
//! via [`Persistence`]. Fully GPU-resident graphs pipeline single-token
//! decode via [`LanguageModel::encode_decode_step`] and continuous batching
//! across up to [`MAX_BATCH_ROWS`] concurrent sessions via
//! [`rows::DeviceGraph`]; graphs requiring host fallbacks stay on
//! [`Scheduling::run_adaptive_decode_step`].

use std::cell::RefCell;
use std::io::Read;
use std::path::Path;

use anyhow::{Context as _, Result, ensure};

use crate::engine::{
    BatchRow, CountsSlot, DecodeStateApi, Draw, LanguageModel, LoadOptions,
    MemoryPolicy, ModelState, Persistence, Prefill, PrefixVisitor, RowsInFlight,
    RowsStepTiming, Scheduling, ScratchApi, Segment, SnapshotApi, Speculation,
    checkpoint, expect_layout_end, prefill, rows,
};
use crate::gguf::Gguf;
use crate::graph_ir::presets;
use crate::graph_ir::runner::{
    AttentionState, ExecScratch, GdnState, LoadedGraph, LogitsMode, MAX_BATCH_ROWS,
    PREFILL_CHUNK, SessionRun, flush_pass, open_pass,
};
use crate::graph_ir::spec::ModelGraphSpec;
use crate::graph_ir::validate::{validate_spec, validate_spec_gguf};
use crate::kernels::attention::KvFormat;
use crate::kernels::sample::{SamplerScratch, sample_f32};
use crate::metal::{Buffer, ComputePass, EncodedPass, MetalContext, PendingPass};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};

/// Architecture identifier registered in [`crate::generation_backends!`].
pub const ARCH: &str = "graph_ir";

/// Immutable weights and compiled schedule for a declarative `lily-graph.json` model.
pub struct GraphModel {
    graph: LoadedGraph,
    max_seq: usize,
    prefill_chunk: usize,
    gpu_decode: bool,
    gpu_batch: bool,
}

/// Snapshot recording the exact position of a KV cache and (for hybrid GDN
/// models) cloned FP32 recurrent state and conv windows. Zero GPU payload bytes
/// for pure-attention graphs; on disk, an 8-byte little-endian position header
/// precedes the per-layer GDN state and conv byte ranges (matching
/// [`GraphState::live_layout`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphSnapshot {
    pos: usize,
    gdn: Vec<(Vec<u8>, Vec<u8>)>,
}

impl SnapshotApi for GraphSnapshot {
    fn pos(&self) -> usize {
        self.pos
    }

    fn bytes(&self) -> usize {
        self.gdn.iter().map(|(s, c)| s.len() + c.len()).sum()
    }

    fn layout(&self) -> Result<Vec<Segment>> {
        let mut out = Vec::with_capacity(1 + self.gdn.len() * 2);
        out.push(Segment::Bytes((self.pos as u64).to_le_bytes().to_vec()));
        for (state, conv) in &self.gdn {
            out.push(Segment::host(state));
            out.push(Segment::host(conv));
        }
        Ok(out)
    }
}

/// Per-session KV caches, optional recurrent GDN states, and sequence position
/// for [`GraphModel`].
pub struct GraphState {
    kv_caches: Vec<AttentionState>,
    gdn_states: Vec<GdnState>,
    pos: usize,
    capacity: usize,
    max_seq: usize,
}

impl GraphState {
    /// Exact KV truncation back to `pos` (clamped to the current position).
    /// Note: models with recurrent GDN layers cannot rewind via truncation;
    /// restore from a [`GraphSnapshot`] or call [`DecodeStateApi::reset`].
    pub fn truncate(&mut self, pos: usize) {
        self.pos = self.pos.min(pos);
    }
}

impl DecodeStateApi for GraphState {
    type Snapshot = GraphSnapshot;

    fn pos(&self) -> usize {
        self.pos
    }

    fn advance(&mut self, n: usize) {
        self.pos += n;
    }

    fn reset(&mut self) -> Result<()> {
        self.pos = 0;
        for g in &self.gdn_states {
            g.reset()?;
        }
        Ok(())
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn ensure_capacity(&mut self, ctx: &MetalContext, tokens: usize) -> Result<()> {
        if tokens <= self.capacity {
            return Ok(());
        }
        ensure!(
            tokens <= self.max_seq,
            "requested KV capacity {tokens} exceeds max_position_embeddings {}",
            self.max_seq
        );
        let new_cap = tokens.max(self.capacity.saturating_mul(2)).min(self.max_seq);
        let mut next = Vec::with_capacity(self.kv_caches.len());
        for old in &self.kv_caches {
            let grown =
                AttentionState::new(ctx, new_cap, old.num_kv_heads, old.head_dim)?;
            grown.copy_prefix_from(old, self.pos)?;
            next.push(grown);
        }
        self.kv_caches = next;
        self.capacity = new_cap;
        Ok(())
    }

    fn bytes(&self) -> usize {
        self.kv_caches.iter().map(AttentionState::bytes).sum::<usize>()
            + self.gdn_states.iter().map(GdnState::bytes).sum::<usize>()
    }

    fn snapshot(&self, _ctx: &MetalContext) -> Result<Self::Snapshot> {
        let gdn = self
            .gdn_states
            .iter()
            .map(GdnState::snapshot_host)
            .collect::<Result<Vec<_>>>()?;
        Ok(GraphSnapshot { pos: self.pos, gdn })
    }

    fn snapshot_at(
        &self,
        _ctx: &MetalContext,
        pos: usize,
        fed_from: usize,
    ) -> Result<Option<Self::Snapshot>> {
        if !self.gdn_states.is_empty() {
            return Ok(None);
        }
        Ok((pos >= fed_from && pos <= self.pos)
            .then_some(GraphSnapshot { pos, gdn: Vec::new() }))
    }

    fn can_snapshot_at(&self) -> bool {
        self.gdn_states.is_empty()
    }

    fn restore(
        &mut self,
        _ctx: &MetalContext,
        snapshot: &Self::Snapshot,
    ) -> Result<()> {
        ensure!(
            snapshot.pos <= self.capacity,
            "snapshot pos {} exceeds state capacity {}",
            snapshot.pos,
            self.capacity
        );
        ensure!(
            snapshot.gdn.len() == self.gdn_states.len(),
            "snapshot GDN layer count {} != state {}",
            snapshot.gdn.len(),
            self.gdn_states.len()
        );
        for (dst, (sb, cb)) in self.gdn_states.iter().zip(&snapshot.gdn) {
            ensure!(
                sb.len() == dst.state_tensor().byte_len(),
                "snapshot GDN state len {} != expected {}",
                sb.len(),
                dst.state_tensor().byte_len()
            );
            let expected_conv = dst.conv_tensor().byte_len()
                + dst.conv_bf16_tensor().map_or(0, Tensor::byte_len);
            ensure!(
                cb.len() == expected_conv,
                "snapshot GDN conv len {} != expected {}",
                cb.len(),
                expected_conv
            );
            dst.restore_host(sb, cb)?;
        }
        self.pos = snapshot.pos;
        Ok(())
    }

    fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        ensure!(
            written <= self.max_seq,
            "graph_ir prefix len {written} exceeds max_seq {}",
            self.max_seq
        );
        ensure!(
            tokens <= written,
            "graph_ir prefix tokens {tokens} exceeds written {written}"
        );
        for kv in &self.kv_caches {
            for cache in [kv.k_cache(), kv.v_cache()] {
                for store in cache.tensors() {
                    let [heads, capacity, width] = *store.shape() else {
                        anyhow::bail!(
                            "invalid graph_ir KV cache shape {:?}",
                            store.shape()
                        );
                    };
                    ensure!(
                        tokens <= capacity,
                        "graph_ir prefix {tokens} past cache capacity {capacity}"
                    );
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
        }
        Ok(())
    }

    fn live_layout(&self) -> Result<Vec<Segment>> {
        let mut out = Vec::with_capacity(1 + self.gdn_states.len() * 3);
        out.push(Segment::Bytes((self.pos as u64).to_le_bytes().to_vec()));
        for g in &self.gdn_states {
            out.push(Segment::tensor(g.state_tensor()));
            out.push(Segment::tensor(g.conv_tensor()));
            if let Some(cb) = g.conv_bf16_tensor() {
                out.push(Segment::tensor(cb));
            }
        }
        Ok(out)
    }

    fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        ensure!(tokens <= from.pos, "prefix of {tokens} from a state at {}", from.pos);
        ensure!(
            self.gdn_states.is_empty() || tokens == from.pos,
            "cannot copy partial prefix ({tokens} < {}) of recurrent GDN state",
            from.pos
        );
        self.ensure_capacity(ctx, tokens)?;
        for (dst, src) in self.kv_caches.iter().zip(&from.kv_caches) {
            dst.copy_prefix_from(src, tokens)?;
        }
        for (dst, src) in self.gdn_states.iter().zip(&from.gdn_states) {
            dst.copy_from(src)?;
        }
        Ok(())
    }
}

/// Reusable per-engine buffers and sampler state for [`GraphModel`].
pub struct GraphScratch {
    next_token: Tensor,
    logits: Tensor,
    batch_tokens: Tensor,
    batch_draws: Tensor,
    batch_logits: Tensor,
    sampler: SamplerScratch,
    session_samplers: Vec<SamplerScratch>,
    exec: RefCell<ExecScratch>,
}

impl ScratchApi for GraphScratch {
    fn next_token(&self) -> &Tensor {
        &self.next_token
    }

    fn logits(&self) -> &Tensor {
        &self.logits
    }

    fn begin_request(&self) {
        self.sampler.reset_counts();
    }
}

impl ModelState for GraphModel {
    type State = GraphState;
    type Scratch = GraphScratch;
}

impl MemoryPolicy for GraphModel {
    fn prefill_chunk_tokens(&self) -> Option<usize> {
        Some(self.prefill_chunk)
    }

    fn bytes_per_token(&self) -> usize {
        self.graph
            .kv_shapes
            .iter()
            .map(|&(kvh, hd)| 2 * kvh * hd * DType::BF16.size())
            .sum()
    }

    fn kv_format(&self) -> KvFormat {
        KvFormat::Bf16
    }

    fn cache_budget_floor(&self) -> Option<usize> {
        Some(self.bytes_per_token().saturating_mul(256).max(1 << 20))
    }

    fn weight_buffers(&self) -> Vec<Buffer> {
        self.graph.weight_buffers()
    }

    fn session_bytes(&self, capacity: usize, checkpoints: usize) -> Option<u64> {
        let kv = (capacity.max(1) as u64).checked_mul(self.bytes_per_token() as u64)?;
        let gdn = self.gdn_bytes_per_copy();
        let gdn_total = gdn.checked_mul(1u64.saturating_add(checkpoints as u64))?;
        kv.checked_add(gdn_total)
    }
}

impl Persistence for GraphModel {
    fn persistence_format(&self) -> Option<String> {
        Some(checkpoint::tag(
            "graph_ir",
            self.graph.checkpoint_id(),
            (
                self.graph.spec_hash(),
                self.graph.spec.arch_family.as_str(),
                self.graph.spec.dims.num_layers,
                &self.graph.kv_shapes,
                &self.graph.gdn_shapes,
            ),
        ))
    }

    fn read_snapshot(
        &self,
        _ctx: &MetalContext,
        r: &mut dyn Read,
    ) -> Result<GraphSnapshot> {
        let pos = checkpoint::read_position(r, self.max_seq)?;
        let mut gdn = Vec::with_capacity(self.graph.gdn_shapes.len());
        for &(qkv_dim, conv_kernel, v_heads, head_dim) in &self.graph.gdn_shapes {
            let conv_len = conv_kernel.saturating_sub(1).max(1);
            let state_len = v_heads
                .checked_mul(head_dim)
                .and_then(|n| n.checked_mul(head_dim))
                .and_then(|n| n.checked_mul(DType::F32.size()))
                .context("GDN state byte length overflow")?;
            let conv_f32_len = qkv_dim
                .checked_mul(conv_len)
                .and_then(|n| n.checked_mul(DType::F32.size()))
                .context("GDN conv byte length overflow")?;
            let conv_bf16_len =
                if head_dim == crate::kernels::gdn::GDN_HEAD_DIM && conv_kernel == 4 {
                    qkv_dim
                        .checked_mul(3)
                        .and_then(|n| n.checked_mul(DType::BF16.size()))
                        .context("GDN conv_bf16 byte length overflow")?
                } else {
                    0
                };
            let conv_bytes_len = conv_f32_len
                .checked_add(conv_bf16_len)
                .context("GDN total conv byte length overflow")?;
            let mut state_bytes = vec![0u8; state_len];
            r.read_exact(&mut state_bytes)?;
            let mut conv_bytes = vec![0u8; conv_bytes_len];
            r.read_exact(&mut conv_bytes)?;
            gdn.push((state_bytes, conv_bytes));
        }
        expect_layout_end(r, "snapshot")?;
        Ok(GraphSnapshot { pos, gdn })
    }
}

// Multi-row ContextCopy verification waits on a per-row logits helper in
// `runner.rs`; `forward_chunk_pass` currently computes only the last row's logits.
impl Speculation for GraphModel {}

impl GraphModel {
    fn gdn_bytes_per_copy(&self) -> u64 {
        self.graph
            .gdn_shapes
            .iter()
            .map(|&(qkv_dim, conv_kernel, v_heads, head_dim)| {
                let conv_len = conv_kernel.saturating_sub(1).max(1) as u64;
                let state = (v_heads as u64)
                    .saturating_mul(head_dim as u64)
                    .saturating_mul(head_dim as u64)
                    .saturating_mul(DType::F32.size() as u64);
                let conv = (qkv_dim as u64)
                    .saturating_mul(conv_len)
                    .saturating_mul(DType::F32.size() as u64);
                let conv_bf16 = if head_dim == crate::kernels::gdn::GDN_HEAD_DIM
                    && conv_kernel == 4
                {
                    (qkv_dim as u64)
                        .saturating_mul(3)
                        .saturating_mul(DType::BF16.size() as u64)
                } else {
                    0
                };
                state.saturating_add(conv).saturating_add(conv_bf16)
            })
            .sum()
    }
    /// Loaded declarative graph specification.
    pub fn spec(&self) -> &ModelGraphSpec {
        &self.graph.spec
    }

    /// Configured chunk size for prefill scheduling (`1..=PREFILL_CHUNK`).
    pub fn prefill_chunk_size(&self) -> usize {
        self.prefill_chunk
    }

    /// Sets the chunk size used by [`Prefill`] (`1..=PREFILL_CHUNK`).
    pub fn set_prefill_chunk_size(&mut self, chunk: usize) -> Result<()> {
        ensure!(
            (1..=PREFILL_CHUNK).contains(&chunk),
            "graph_ir prefill chunk {chunk} out of 1..={PREFILL_CHUNK}"
        );
        self.prefill_chunk = chunk;
        Ok(())
    }

    fn prefill_inner(
        &self,
        ctx: &MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(!tokens.is_empty(), "empty graph_ir prefill");
        let vocab = self.vocab_size();
        for &tok in tokens {
            ensure!((tok as usize) < vocab, "token id {tok} out of vocab {vocab}");
        }
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        let exec = scratch.exec.get_mut();
        exec.ensure_splits(ctx, &self.graph, state.capacity)?;
        prefill::chunks(tokens, self.prefill_chunk, stop, |part, last| {
            let need_logits = last && draw.is_some();
            let logits_view = scratch.logits.view(0, &[1, vocab])?;
            let mut pass = None;
            let mut pending = std::collections::VecDeque::new();
            self.graph.forward_chunk_pass(
                ctx,
                &state.kv_caches,
                &state.gdn_states,
                &mut state.pos,
                exec,
                &logits_view,
                part,
                need_logits,
                &mut pass,
                Some(&mut pending),
            )?;
            if last && let Some(d) = draw {
                let p = open_pass(ctx, &mut pass)?;
                sample_f32(
                    ctx,
                    p,
                    &scratch.logits,
                    &scratch.sampler,
                    d.params,
                    d.step,
                    &scratch.next_token.view(0, &[1])?,
                )?;
            }
            flush_pass(&mut pass)?;
            for p in pending {
                p.wait()?;
            }
            Ok(())
        })
    }
}

impl Prefill for GraphModel {
    fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
    ) -> Result<()> {
        self.prefill_inner(ctx, state, scratch, tokens, draw, &|| false).map(|_| ())
    }

    fn prefill_until(
        &self,
        ctx: &MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        tokens: &[u32],
        vision: Option<&crate::engine::media::VisionInput<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(vision.is_none(), "graph_ir has no vision path");
        self.prefill_inner(ctx, state, scratch, tokens, None, stop)
    }
}

impl rows::BatchScratch for GraphScratch {
    fn buffers(&self) -> rows::Buffers<'_> {
        rows::Buffers {
            tokens: &self.batch_tokens,
            logits: &self.batch_logits,
            draws: &self.batch_draws,
        }
    }

    fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        self.session_samplers.get(slot)
    }
}

impl rows::DeviceGraph for GraphModel {
    fn encode_batch<'c>(
        &self,
        ctx: &'c MetalContext,
        sc: &GraphScratch,
        layout: rows::Layout<'_, GraphState>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let runs: Vec<SessionRun<'_>> = layout
            .runs()
            .map(|r| SessionRun {
                kv_caches: &r.state.kv_caches,
                gdn_states: &r.state.gdn_states,
                pos: r.state.pos,
                len: r.len,
            })
            .collect();
        let max_cap = layout.runs().map(|r| r.state.capacity).max().unwrap_or(1);
        sc.exec.borrow_mut().ensure_splits(ctx, &self.graph, max_cap)?;
        let mut pass = Some(ctx.begin_concurrent()?);
        self.graph.forward_layout_pass(
            ctx,
            &mut pass,
            None,
            &runs,
            &sc.exec.borrow(),
            Some(ids),
            None,
            &sc.batch_logits,
            LogitsMode::All,
        )?;
        pass.context("GPU batch pass unexpectedly flushed")
    }
}

impl Scheduling for GraphModel {
    // Fully GPU-resident graphs pipeline decode through `encode_decode_step`;
    // graphs needing host fallbacks stay on `run_adaptive_decode_step`.
    fn uses_adaptive_decode(&self) -> bool {
        !self.gpu_decode
    }

    fn max_batch_rows(&self) -> usize {
        if self.gpu_batch { MAX_BATCH_ROWS } else { 0 }
    }

    rows::device_batch!();

    fn rotation_reserve(&self, max_seq: usize, checkpoints: usize) -> Option<usize> {
        if !self.gpu_batch {
            return None;
        }
        // `GraphState::ensure_capacity` doubles up to `self.max_seq`, and during
        // growth both old and new KV allocations coexist briefly. Reserve for
        // the doubled peak capacity, matching `Qwen36Model::rotation_reserve`.
        let peak_cap = max_seq.saturating_add(2).saturating_mul(2).min(self.max_seq);
        self.session_bytes(peak_cap, checkpoints).and_then(|b| usize::try_from(b).ok())
    }

    fn resize_session_slots(
        &self,
        ctx: &MetalContext,
        scratch: &mut GraphScratch,
        slots: usize,
    ) -> Result<()> {
        crate::engine::scheduling::resize_slots(
            &mut scratch.session_samplers,
            slots,
            || SamplerScratch::new(ctx, self.vocab_size()),
        )
    }

    fn move_sampler_counts(
        &self,
        ctx: &MetalContext,
        scratch: &mut GraphScratch,
        from: CountsSlot,
        to: CountsSlot,
    ) -> Result<()> {
        rows::ensure_slot(self, ctx, scratch, to)?;
        crate::engine::scheduling::swap_session_sampler(
            &mut scratch.sampler,
            &mut scratch.session_samplers,
            from,
            to,
        )
    }

    fn run_adaptive_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut GraphState,
        scratch: &GraphScratch,
        _slot_in: usize,
        slot_out: usize,
        token: u32,
        draw: Draw<'_>,
    ) -> Result<Option<PendingPass<'a>>> {
        let vocab = self.vocab_size();
        ensure!((token as usize) < vocab, "token id {token} out of vocab {vocab}");
        ensure!(slot_out < 2, "invalid draw slot {slot_out}");
        state.ensure_capacity(ctx, state.pos + 1)?;
        scratch.exec.borrow_mut().ensure_splits(ctx, &self.graph, state.capacity)?;
        let exec = scratch.exec.borrow();
        let logits_view = scratch.logits.view(0, &[1, vocab])?;
        let mut pass = None;
        self.graph.forward_chunk_pass(
            ctx,
            &state.kv_caches,
            &state.gdn_states,
            &mut state.pos,
            &exec,
            &logits_view,
            &[token],
            true,
            &mut pass,
            None,
        )?;
        let p = match pass {
            Some(p) => p,
            None => ctx.begin_concurrent()?,
        };
        sample_f32(
            ctx,
            &p,
            &scratch.logits,
            &scratch.sampler,
            draw.params,
            draw.step,
            &scratch.next_token.view(slot_out, &[1])?,
        )?;
        Ok(Some(p.commit()?))
    }
}

impl GraphModel {
    /// Loads a GGUF checkpoint directly with an explicit [`ModelGraphSpec`],
    /// taking the machine-wide instance lock before mapping weights.
    pub fn load_with_spec(
        ctx: &MetalContext,
        gguf_path: &Path,
        spec: ModelGraphSpec,
    ) -> Result<Self> {
        crate::instance::acquire()?;
        Self::from_gguf_with_spec(ctx, gguf_path, spec)
    }

    /// Loads a GGUF checkpoint using the built-in preset for its
    /// `general.architecture` (`qwen35`, `qwen35moe`, `gemma4`, or
    /// `muse-glimmer`), taking the machine-wide instance lock.
    pub fn load_gguf_preset(ctx: &MetalContext, gguf_path: &Path) -> Result<Self> {
        crate::instance::acquire()?;
        Self::load_gguf_preset_unlocked(ctx, gguf_path)
    }

    /// Builds the built-in [`ModelGraphSpec`] preset for a supported GGUF
    /// architecture, or `Ok(None)` when the architecture has no preset.
    pub fn gguf_preset_spec(g: &Gguf) -> Result<Option<ModelGraphSpec>> {
        let Some(arch) =
            g.metadata.get("general.architecture").and_then(|v| v.as_str())
        else {
            return Ok(None);
        };
        let spec = match arch {
            crate::qwen36::config::ARCH | crate::qwen36::config::ARCH_DENSE => {
                let cfg = crate::qwen36::config::Config::from_gguf(g)?;
                presets::qwen36_spec_from_gguf(g, &cfg)
            }
            crate::gemma4::config::ARCH => {
                let cfg = crate::gemma4::config::Config::from_gguf(g)?;
                presets::gemma4_spec_from_config(&cfg)
            }
            crate::glimmer::ARCH => presets::glimmer_spec(),
            _ => return Ok(None),
        };
        Ok(Some(spec))
    }

    fn from_graph(ctx: &MetalContext, graph: LoadedGraph, max_seq: usize) -> Self {
        let gpu_decode = graph.is_fully_gpu_for_rows(ctx, 1);
        let gpu_batch = gpu_decode && graph.is_fully_gpu_for_rows(ctx, MAX_BATCH_ROWS);
        Self { graph, max_seq, prefill_chunk: PREFILL_CHUNK, gpu_decode, gpu_batch }
    }

    fn from_gguf_with_spec(
        ctx: &MetalContext,
        gguf_path: &Path,
        spec: ModelGraphSpec,
    ) -> Result<Self> {
        let graph = LoadedGraph::load_gguf_with_spec(ctx, gguf_path, spec)?;
        let max_seq =
            graph.spec.dims.max_position_embeddings.clamp(1, Self::KERNEL_CONTEXT);
        Ok(Self::from_graph(ctx, graph, max_seq))
    }

    fn load_gguf_preset_unlocked(ctx: &MetalContext, gguf_path: &Path) -> Result<Self> {
        let g = Gguf::open(gguf_path)?;
        let arch = g.metadata.get("general.architecture").and_then(|v| v.as_str());
        let spec = Self::gguf_preset_spec(&g)?.with_context(|| {
            format!(
                "no built-in graph_ir preset for GGUF {} (architecture {arch:?})",
                gguf_path.display()
            )
        })?;
        Self::from_gguf_with_spec(ctx, gguf_path, spec)
    }

    /// Loads a direct GGUF checkpoint (via its built-in preset) or a
    /// `lily-graph.json` checkpoint directory using a caller-supplied instance
    /// lock hook. Production callers use [`LanguageModel::load`] (which takes
    /// the machine-wide [`crate::instance::acquire`] lock); unit tests pass a
    /// no-op hook so they can run alongside a live server.
    pub(crate) fn load_locked(
        ctx: &MetalContext,
        dir: &Path,
        _options: &LoadOptions,
        acquire: impl FnOnce() -> Result<()>,
    ) -> Result<Self> {
        acquire()?;
        if crate::gguf::is_gguf(dir) {
            return Self::load_gguf_preset_unlocked(ctx, dir);
        }
        let graph_path = dir.join("lily-graph.json");
        let bytes = std::fs::read(&graph_path)
            .with_context(|| format!("reading {}", graph_path.display()))?;
        let spec: ModelGraphSpec = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing {}", graph_path.display()))?;
        if let Some(gguf_path) = find_single_gguf(dir) {
            let gguf = Gguf::open(&gguf_path)?;
            let validated = validate_spec_gguf(&spec, &gguf).map_err(|report| {
                anyhow::anyhow!(
                    "invalid {} for {}: {}",
                    graph_path.display(),
                    gguf_path.display(),
                    report.to_repair_prompt()
                )
            })?;
            let max_seq = validated
                .spec
                .dims
                .max_position_embeddings
                .clamp(1, Self::KERNEL_CONTEXT);
            let graph = LoadedGraph::load_gguf(ctx, &gguf, &validated.spec)?;
            return Ok(Self::from_graph(ctx, graph, max_seq));
        }
        let ckpt = Checkpoint::open(dir)?;
        let validated = validate_spec(&spec, &ckpt).map_err(|report| {
            anyhow::anyhow!(
                "invalid {}: {}",
                graph_path.display(),
                report.to_repair_prompt()
            )
        })?;
        let max_seq =
            validated.spec.dims.max_position_embeddings.clamp(1, Self::KERNEL_CONTEXT);
        let graph = LoadedGraph::load(ctx, ckpt, &validated.spec)?;
        Ok(Self::from_graph(ctx, graph, max_seq))
    }
}

fn find_single_gguf(dir: &Path) -> Option<std::path::PathBuf> {
    let entries = std::fs::read_dir(dir).ok()?;
    let mut ggufs: Vec<std::path::PathBuf> = entries
        .filter_map(std::result::Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    if ggufs.len() == 1 { ggufs.pop() } else { None }
}

impl LanguageModel for GraphModel {
    const MODEL_ID: &'static str = ARCH;

    fn load(ctx: &MetalContext, dir: &Path, options: &LoadOptions) -> Result<Self> {
        Self::load_locked(ctx, dir, options, crate::instance::acquire)
    }

    fn max_position_embeddings(&self) -> usize {
        self.max_seq
    }

    fn eos_token_ids(&self) -> Vec<u32> {
        self.graph.spec.dims.eos_token_ids.clone()
    }

    fn vocab_size(&self) -> usize {
        self.graph.spec.dims.vocab_size
    }

    fn new_state(&self, ctx: &MetalContext, capacity: usize) -> Result<GraphState> {
        let cap = capacity.max(1).min(self.max_seq);
        let kv_caches = self
            .graph
            .kv_shapes
            .iter()
            .map(|&(kvh, hd)| AttentionState::new(ctx, cap, kvh, hd))
            .collect::<Result<Vec<_>>>()?;
        let gdn_states = self
            .graph
            .gdn_shapes
            .iter()
            .map(|&(qkv_dim, ck, vh, hd)| GdnState::new(ctx, qkv_dim, ck, vh, hd))
            .collect::<Result<Vec<_>>>()?;
        Ok(GraphState {
            kv_caches,
            gdn_states,
            pos: 0,
            capacity: cap,
            max_seq: self.max_seq,
        })
    }

    fn new_scratch_with_capacity(
        &self,
        ctx: &MetalContext,
        capacity_tokens: usize,
    ) -> Result<GraphScratch> {
        let vocab = self.vocab_size();
        let batch_logits = if self.gpu_batch {
            Tensor::zeros(ctx, &[MAX_BATCH_ROWS, vocab], DType::F32)?
        } else {
            Tensor::zeros(ctx, &[vocab], DType::F32)?
        };
        let logits = batch_logits.view(0, &[vocab])?;
        Ok(GraphScratch {
            next_token: Tensor::zeros(ctx, &[2], DType::U32)?,
            logits,
            batch_tokens: Tensor::zeros(ctx, &[MAX_BATCH_ROWS], DType::U32)?,
            batch_draws: Tensor::zeros(ctx, &[MAX_BATCH_ROWS], DType::U32)?,
            batch_logits,
            sampler: SamplerScratch::new(ctx, vocab)?,
            session_samplers: Vec::new(),
            exec: RefCell::new(ExecScratch::new(
                ctx,
                &self.graph,
                capacity_tokens.min(self.max_seq),
            )?),
        })
    }

    fn prepare_step_inputs(
        &self,
        _state: &mut GraphState,
        _scratch: &GraphScratch,
        token: u32,
    ) -> Result<()> {
        let vocab = self.vocab_size();
        ensure!((token as usize) < vocab, "token id {token} out of vocab {vocab}");
        Ok(())
    }

    fn encode_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &GraphState,
        scratch: &GraphScratch,
        slot_in: usize,
        slot_out: usize,
        draw: Draw<'_>,
    ) -> Result<EncodedPass<'a>> {
        ensure!(
            self.gpu_decode,
            "graph_ir uses adaptive single-step decode (run_adaptive_decode_step)"
        );
        ensure!(state.pos < state.capacity, "decode step past state capacity");
        ensure!(slot_in < 2 && slot_out < 2, "invalid draw slot");
        scratch.exec.borrow_mut().ensure_splits(ctx, &self.graph, state.capacity)?;
        let vocab = self.vocab_size();
        let tok_in = scratch.next_token.view(slot_in, &[1])?;
        let tok_out = scratch.next_token.view(slot_out, &[1])?;
        let logits_view = scratch.logits.view(0, &[1, vocab])?;
        let run = SessionRun {
            kv_caches: &state.kv_caches,
            gdn_states: &state.gdn_states,
            pos: state.pos,
            len: 1,
        };
        let mut pass = Some(ctx.begin_concurrent()?);
        self.graph.forward_layout_pass(
            ctx,
            &mut pass,
            None,
            &[run],
            &scratch.exec.borrow(),
            Some(&tok_in),
            None,
            &logits_view,
            LogitsMode::Last,
        )?;
        let p = pass.context("GPU decode pass unexpectedly flushed")?;
        sample_f32(
            ctx,
            &p,
            &scratch.logits,
            &scratch.sampler,
            draw.params,
            draw.step,
            &tok_out,
        )?;
        p.end()
    }
}
