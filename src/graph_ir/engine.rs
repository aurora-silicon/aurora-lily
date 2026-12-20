//! Adapts Lily's declarative [`LoadedGraph`] executor to the server,
//! benchmark, and probe [`LanguageModel`] contracts.
//!
//! Each session owns an independent set of position-indexed BF16 KV caches
//! ([`GraphState`]), so snapshots are zero-byte position markers and rollback
//! or truncation is exact. Single-token decode encodes the full forward pass
//! and sampling into one reusable concurrent [`ComputePass`] (only flushing on
//! ops that require CPU fallbacks) via [`Scheduling::run_adaptive_decode_step`].

use std::cell::RefCell;
use std::path::Path;

use anyhow::{Context as _, Result, ensure};

use crate::engine::{
    DecodeStateApi, Draw, LanguageModel, LoadOptions, MemoryPolicy, ModelState,
    Persistence, Prefill, Scheduling, ScratchApi, SnapshotApi, Speculation, prefill,
};
use crate::gguf::Gguf;
use crate::graph_ir::runner::{
    AttentionState, ExecScratch, GdnState, LoadedGraph, PREFILL_CHUNK, flush_pass,
    open_pass,
};
use crate::graph_ir::spec::ModelGraphSpec;
use crate::graph_ir::validate::{validate_spec, validate_spec_gguf};
use crate::kernels::attention::KvFormat;
use crate::kernels::sample::{SamplerScratch, sample_f32};
use crate::metal::{EncodedPass, MetalContext, PendingPass};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};

/// Architecture identifier registered in [`crate::generation_backends!`].
pub const ARCH: &str = "graph_ir";

/// Immutable weights and compiled schedule for a declarative `lily-graph.json` model.
pub struct GraphModel {
    graph: LoadedGraph,
    max_seq: usize,
    prefill_chunk: usize,
}

/// Snapshot recording the exact position of a KV cache and (for hybrid GDN
/// models) cloned FP32 recurrent state and conv windows. Zero bytes for
/// pure-attention graphs.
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
            dst.restore_host(sb, cb)?;
        }
        self.pos = snapshot.pos;
        Ok(())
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
    sampler: SamplerScratch,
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

    fn session_bytes(&self, capacity: usize, _checkpoints: usize) -> Option<u64> {
        Some((capacity.max(1) * self.bytes_per_token()) as u64)
    }
}

impl Persistence for GraphModel {}

impl Speculation for GraphModel {}

impl GraphModel {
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
            self.graph.forward_chunk_pass(
                ctx,
                &mut state.kv_caches,
                &mut state.gdn_states,
                &mut state.pos,
                exec,
                &logits_view,
                part,
                need_logits,
                &mut pass,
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

impl Scheduling for GraphModel {
    // Declarative graphs batch all GPU ops + sampling into one concurrent pass
    // per step, flushing only when an op needs a host fallback, so callers wait
    // on the returned PendingPass before starting the next step.
    fn uses_adaptive_decode(&self) -> bool {
        true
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
        let mut exec = scratch.exec.borrow_mut();
        exec.ensure_splits(ctx, &self.graph, state.capacity)?;
        let logits_view = scratch.logits.view(0, &[1, vocab])?;
        let mut pass = None;
        self.graph.forward_chunk_pass(
            ctx,
            &mut state.kv_caches,
            &mut state.gdn_states,
            &mut state.pos,
            &mut exec,
            &logits_view,
            &[token],
            true,
            &mut pass,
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
    /// Loads a `lily-graph.json` checkpoint using a caller-supplied instance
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
            return Ok(Self { graph, max_seq, prefill_chunk: PREFILL_CHUNK });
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
        Ok(Self { graph, max_seq, prefill_chunk: PREFILL_CHUNK })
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
        Ok(GraphScratch {
            next_token: Tensor::zeros(ctx, &[2], DType::U32)?,
            logits: Tensor::zeros(ctx, &[vocab], DType::F32)?,
            sampler: SamplerScratch::new(ctx, vocab)?,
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
        _ctx: &'a MetalContext,
        _state: &GraphState,
        _scratch: &GraphScratch,
        _slot_in: usize,
        _slot_out: usize,
        _draw: Draw<'_>,
    ) -> Result<EncodedPass<'a>> {
        anyhow::bail!(
            "graph_ir uses adaptive single-step decode (run_adaptive_decode_step)"
        )
    }
}
