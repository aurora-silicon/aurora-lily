//! Reusable decode, prefill, pipelined-ANE, and speculative-decoding scratch
//! buffers for [`Qwen4ExpModel`]. Extracted from `model.rs`.

use super::*;

/// Sparse-attention scratch shared by decode (one query) and prefill
/// sub-batches (up to `QSA_QUERY_BATCH` queries), viewed per use.
pub(in crate::qwen4exp) struct QsaScratch {
    /// F32 `[QB, max_blocks]`.
    pub(in crate::qwen4exp) scores: Tensor,
    /// U32 `[QB, k_max]`.
    pub(in crate::qwen4exp) sel: Tensor,
    /// U32 `[QB]`.
    pub(in crate::qwen4exp) n_sel: Tensor,
    /// F32 `[slots * NQ, D]`, indexed `[QB*NQ, splits, D]` per dispatch
    /// (`qsa::split_scratch_slots`).
    pub(in crate::qwen4exp) partials: Tensor,
    /// F32 `[slots * NQ, 2]`.
    pub(in crate::qwen4exp) stats: Tensor,
    /// How sub-batches past the dense limit attend (`LILY_QSA_ROUTE`).
    pub(in crate::qwen4exp) route: SparseAttnRoute,
}

impl QsaScratch {
    pub(in crate::qwen4exp) fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        max_seq: usize,
        qb: usize,
    ) -> Result<Self> {
        let idx = &cfg.indexer;
        let max_blocks = (max_seq / idx.compress_ratio).max(1);
        let k_max = idx.block_topk();
        let slots = qsa::split_scratch_slots(qb, k_max, idx.compress_ratio);
        let nq = cfg.num_attention_heads;
        Ok(Self {
            scores: Tensor::zeros(ctx, &[qb, max_blocks], DType::F32)?,
            sel: Tensor::zeros(ctx, &[qb, k_max], DType::U32)?,
            n_sel: Tensor::zeros(ctx, &[qb], DType::U32)?,
            partials: Tensor::zeros(ctx, &[slots * nq, cfg.head_dim], DType::F32)?,
            stats: Tensor::zeros(ctx, &[slots * nq, 2], DType::F32)?,
            route: if ctx.matrix_units() || qsa::qsa_attention_m8_supported(ctx) {
                SparseAttnRoute::from_env()
            } else {
                SparseAttnRoute::Split
            },
        })
    }

    pub(in crate::qwen4exp) fn split_scratch(&self) -> SparseSplitScratch<'_> {
        SparseSplitScratch { partials: &self.partials, stats: &self.stats }
    }
}

/// Single-token PLE intermediates.
pub(in crate::qwen4exp) struct PleScratch {
    /// U32 `[rows, heads]`: hashed row ids (resident table) or the
    /// sequential ids of the staged rows (paged table).
    pub(in crate::qwen4exp) ids: Tensor,
    /// Gathered rows for the paged table, at full capacity.
    pub(in crate::qwen4exp) stage: Option<Rc<StagedRows>>,
    /// A second staging buffer of the same size (prefill scratch only): a
    /// chunked prefill stages the next chunk's rows here while the GPU reads
    /// the current chunk's from `stage`, alternating per chunk.
    pub(in crate::qwen4exp) stage_alt: Option<Rc<StagedRows>>,
    pub(in crate::qwen4exp) emb: Tensor,
    pub(in crate::qwen4exp) key: Tensor,
    pub(in crate::qwen4exp) key_n: Tensor,
    pub(in crate::qwen4exp) query_n: Tensor,
    pub(in crate::qwen4exp) value: Tensor,
    pub(in crate::qwen4exp) gated: Tensor,
    pub(in crate::qwen4exp) gated_n: Tensor,
}

impl PleScratch {
    pub(in crate::qwen4exp) fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        rows: usize,
        table: &NgramTable,
        double_staging: bool,
    ) -> Result<Self> {
        let ple = cfg.ple.as_ref().expect("PLE scratch without PLE config");
        let (h, wide) = (cfg.hidden_size, cfg.hc_width());
        let bf = DType::BF16;
        let heads = ple.ngram_heads();
        let (ids, stage, stage_alt) = match table {
            NgramTable::Resident(_) => {
                (Tensor::zeros(ctx, &[rows, heads], DType::U32)?, None, None)
            }
            NgramTable::Paged(paged) => {
                // Staged rows are gathered with their own sequential ids.
                let seq: Vec<u32> = (0..(rows * heads) as u32).collect();
                let ids = Tensor::from_bytes(
                    ctx,
                    bytemuck::cast_slice(&seq),
                    &[rows, heads],
                    DType::U32,
                )?;
                let stage = |ctx| -> Result<Rc<StagedRows>> {
                    Ok(Rc::new(StagedRows::new(ctx, paged, rows * heads)?))
                };
                let alt = if double_staging { Some(stage(ctx)?) } else { None };
                (ids, Some(stage(ctx)?), alt)
            }
        };
        Ok(Self {
            ids,
            stage,
            stage_alt,
            emb: Tensor::zeros(ctx, &[rows, ple.embed_dim], bf)?,
            key: Tensor::zeros(ctx, &[rows, wide], bf)?,
            key_n: Tensor::zeros(ctx, &[rows, wide], bf)?,
            query_n: Tensor::zeros(ctx, &[rows, wide], bf)?,
            value: Tensor::zeros(ctx, &[rows, h], bf)?,
            gated: Tensor::zeros(ctx, &[rows, wide], bf)?,
            gated_n: Tensor::zeros(ctx, &[rows, wide], bf)?,
        })
    }

    pub(in crate::qwen4exp) fn rows(&self, m: usize) -> Result<Self> {
        self.rows_on(m, 0)
    }

    /// [`Self::rows`] reading its staged rows from staging buffer `buffer`
    /// (0 is `stage`, 1 is `stage_alt`, which must exist for a paged table).
    /// The view's `stage` is that buffer and it has no second one.
    pub(in crate::qwen4exp) fn rows_on(&self, m: usize, buffer: usize) -> Result<Self> {
        let stage = match buffer {
            0 => self.stage.clone(),
            1 => {
                ensure!(
                    self.stage_alt.is_some() || self.stage.is_none(),
                    "no second n-gram staging buffer"
                );
                self.stage_alt.clone()
            }
            _ => anyhow::bail!("n-gram staging buffer {buffer} of 2"),
        };
        Ok(Self {
            ids: prefix_rows(&self.ids, m)?,
            stage,
            stage_alt: None,
            emb: prefix_rows(&self.emb, m)?,
            key: prefix_rows(&self.key, m)?,
            key_n: prefix_rows(&self.key_n, m)?,
            query_n: prefix_rows(&self.query_n, m)?,
            value: prefix_rows(&self.value, m)?,
            gated: prefix_rows(&self.gated, m)?,
            gated_n: prefix_rows(&self.gated_n, m)?,
        })
    }
}

/// Hyper-connection read intermediates for `rows` tokens. The fused decode
/// read (`hc_read_decode`) only touches `down`, `inj`, `inv_rms` and
/// `mixed`. The fused small-batch read also writes `act`, including for
/// up to eight rows of compatible Vulkan verification. The unfused batched
/// read writes every buffer.
pub(in crate::qwen4exp) struct HcScratch {
    /// `[rows, G*H]` normed streams.
    pub(in crate::qwen4exp) hn: Tensor,
    /// `[rows, lowrank]` read-gate logits and activation.
    pub(in crate::qwen4exp) down: Tensor,
    pub(in crate::qwen4exp) act: Tensor,
    /// `[rows, G*H]` per-element gate logits.
    pub(in crate::qwen4exp) up: Tensor,
    /// `[rows, H]` the block input.
    pub(in crate::qwen4exp) mixed: Tensor,
    /// `[rows, G]` write-gate logits.
    pub(in crate::qwen4exp) inj: Tensor,
    /// `[rows, G]` F32 stream RMS reciprocals handed from the fused down
    /// kernel to the fused up kernel.
    pub(in crate::qwen4exp) inv_rms: Tensor,
}

impl HcScratch {
    pub(in crate::qwen4exp) fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        rows: usize,
    ) -> Result<Self> {
        let (h, wide, g) = (cfg.hidden_size, cfg.hc_width(), cfg.hc_count);
        let bf = DType::BF16;
        Ok(Self {
            hn: Tensor::zeros(ctx, &[rows, wide], bf)?,
            down: Tensor::zeros(ctx, &[rows, cfg.hc_lowrank], bf)?,
            act: Tensor::zeros(ctx, &[rows, cfg.hc_lowrank], bf)?,
            up: Tensor::zeros(ctx, &[rows, wide], bf)?,
            mixed: Tensor::zeros(ctx, &[rows, h], bf)?,
            inj: Tensor::zeros(ctx, &[rows, g], bf)?,
            inv_rms: Tensor::zeros(ctx, &[rows, g], DType::F32)?,
        })
    }

    pub(in crate::qwen4exp) fn rows(&self, m: usize) -> Result<Self> {
        Ok(Self {
            hn: prefix_rows(&self.hn, m)?,
            down: prefix_rows(&self.down, m)?,
            act: prefix_rows(&self.act, m)?,
            up: prefix_rows(&self.up, m)?,
            mixed: prefix_rows(&self.mixed, m)?,
            inj: prefix_rows(&self.inj, m)?,
            inv_rms: prefix_rows(&self.inv_rms, m)?,
        })
    }
}

/// Per-step intermediates, allocated once. Projection outputs that share one
/// fused matvec (`gdn_in`, `attn_qkv`, `mlp_gu`) are single buffers whose
/// named segments are views.
pub struct Scratch {
    pub(in crate::qwen4exp) x: Tensor,
    /// `[G*H]` the hyper-connection residual stream.
    pub(in crate::qwen4exp) hyper: Tensor,
    pub(in crate::qwen4exp) hc: HcScratch,
    pub(in crate::qwen4exp) branch_out: Tensor,
    pub(in crate::qwen4exp) gdn_in: Tensor,
    pub(in crate::qwen4exp) attn_qkv: Tensor,
    pub(in crate::qwen4exp) mlp_gu: Tensor,
    pub(in crate::qwen4exp) mlp_gate: Tensor,
    pub(in crate::qwen4exp) mlp_up: Tensor,
    pub(in crate::qwen4exp) mlp_act: Tensor,
    pub(in crate::qwen4exp) qkv: Tensor,
    pub(in crate::qwen4exp) qkv_conv: Tensor,
    pub(in crate::qwen4exp) z: Tensor,
    pub(in crate::qwen4exp) a: Tensor,
    pub(in crate::qwen4exp) b: Tensor,
    pub(in crate::qwen4exp) gdn_gated: Tensor,
    pub(in crate::qwen4exp) qg: Tensor,
    pub(in crate::qwen4exp) q: Tensor,
    pub(in crate::qwen4exp) gate: Tensor,
    pub(in crate::qwen4exp) k_new: Tensor,
    pub(in crate::qwen4exp) v_new: Tensor,
    pub(in crate::qwen4exp) attn_o: Tensor,
    pub(in crate::qwen4exp) attn_gated: Tensor,
    /// `[(NH+1)*INDEXER_D]` indexer projection and its prepared queries.
    pub(in crate::qwen4exp) idx_qk: Tensor,
    pub(in crate::qwen4exp) idx_q: Tensor,
    pub(in crate::qwen4exp) qsa: QsaScratch,
    pub(in crate::qwen4exp) ple: Option<PleScratch>,
    pub(in crate::qwen4exp) logits: Tensor,
    pub(in crate::qwen4exp) sdpa_partials: Tensor,
    pub(in crate::qwen4exp) sdpa_stats: Tensor,
    pub(in crate::qwen4exp) sampler: SamplerScratch,
    /// Tokens written by the in-graph sampler (`U32[2]`): two ping-pong
    /// slots so the pipelined loop can host-read step N's token while the
    /// in-flight step N+1 writes the other slot.
    pub next_token: Tensor,
    /// bf16 `[H]`: the decode step's token row from a paged embedding
    /// (`super::embed`), staged by [`Qwen4ExpModel::prepare_step_inputs`].
    pub(in crate::qwen4exp) embed_row: Option<Tensor>,
    /// Prefill staging for the largest quantized projection.
    pub(in crate::qwen4exp) dequant: Tensor,
    pub(in crate::qwen4exp) moe: MoeScratch,
    /// Session-lived batched prefill intermediates, grown on demand and capped
    /// at `PREFILL_CHUNK` rows.
    pub(in crate::qwen4exp) prefill: Option<PrefillScratch>,
    /// Minimal microbatch-`B` scratch for 2-microbatch GPU<->ANE prefill
    /// pipelining, allocated lazily alongside `prefill` only when pipelining
    /// is enabled.
    #[cfg(target_os = "linux")]
    pub(in crate::qwen4exp) prefill_pipe: Option<PrefillPipelineScratch>,
    /// Speculative-decoding intermediates (models with a draft head).
    pub(in crate::qwen4exp) spec: Option<SpecScratch>,
    /// DFlash2 parallel block-diffusion drafter scratch.
    pub(in crate::qwen4exp) dflash2: Option<crate::qwen4exp::dflash2::DFlash2Scratch>,
    /// Adaptive-Looped-Qwen4 decode-side scratch (`m = 1`).
    pub(in crate::qwen4exp) loop_decode:
        Option<crate::qwen4exp::loop_sidecar::LoopDecodeScratch>,
    /// Handshake for passes committed ahead of their host inputs.
    pub(in crate::qwen4exp) sync: StepSync,
    /// The vision tower's intermediates, allocated by the first image and
    /// grown to the largest patch count seen; `None` until then.
    pub(in crate::qwen4exp) vision: Option<VisionScratch>,
    /// Routing log for measurement (`Qwen4ExpModel::enable_expert_log`):
    /// `U32 [layers, capacity, top_k]`, the experts each prefilled position
    /// was routed to, per MoE layer.
    pub(in crate::qwen4exp) expert_log: Option<Tensor>,
    /// Cross-layer routing prediction log for measurement
    /// (`Qwen4ExpModel::enable_expert_prediction`).
    pub(in crate::qwen4exp) expert_pred: Option<ExpertPredLog>,
    /// Final hidden-state log for measurement, `BF16 [capacity, hidden]`
    /// (`Qwen4ExpModel::enable_hidden_log`).
    pub(in crate::qwen4exp) hidden_log: Option<Tensor>,
    /// Mid-trunk read and router log for measurement
    /// (`Qwen4ExpModel::enable_trunk_log`).
    pub(in crate::qwen4exp) trunk_log: Option<TrunkLog>,
    /// Batched decode across sessions (`batch`): per-slot samplers and
    /// per-row attention scratch, allocated by the first batched step.
    pub(in crate::qwen4exp) batch: Option<batch::BatchScratch>,
}

impl Scratch {
    /// The arrival probe event (`LILY_PROBE_ARRIVAL`), for benchmarks.
    pub fn arrival_probe(&self) -> Option<&SharedEvent> {
        self.sync.arrival.as_ref()
    }

    /// The resumed probe event (`LILY_PROBE_ARRIVAL`), for benchmarks.
    pub fn resumed_probe(&self) -> Option<&SharedEvent> {
        self.sync.resumed.as_ref()
    }
}

/// Lookaheads the prediction log holds per variant: 0 (the plumbing check,
/// which must reproduce the logged routing exactly), 1 and 2.
pub const EXPERT_PRED_LOOKAHEADS: usize = 3;

/// Predictor variants in the prediction log. A: layer `l + d`'s router on
/// layer `l`'s gate input (the single-stream papers' form). B: layer
/// `l + d`'s own MoE read-in (hyper-connection read, its norm included) on
/// the four streams right after layer `l`'s MoE inject, then its router.
pub const EXPERT_PRED_VARIANTS: usize = 2;

/// Predicted experts the prediction log keeps per row, in units of the
/// model's top-k: the predicting router selects `EXPERT_PRED_WIDTH *
/// top_k` (the real routing stays top-k), so wider predicted sets and score
/// thresholds can be measured from one run.
pub const EXPERT_PRED_WIDTH: usize = 2;

/// The cross-layer prediction log and the scratch its predictions run in,
/// kept apart from the real layer's so a prediction never touches what the
/// layer itself consumes.
pub(in crate::qwen4exp) struct ExpertPredLog {
    /// `U32 [EXPERT_PRED_VARIANTS, EXPERT_PRED_LOOKAHEADS, layers, capacity,
    /// w]` with `w = EXPERT_PRED_WIDTH * top_k`: entry `(v, d, l, p)` holds
    /// the top-`w` that variant `v` with lookahead `d` predicts for layer
    /// `l` at position `p`, from layer `l - d`, in the router kernel's
    /// selection order (score descending, ties to the lowest id; the host
    /// takes its top-k by score, `route_predict::top_by_score`). Entries
    /// with `l < d` are never written. Lookahead 0 is the check: A reruns
    /// layer `l`'s router on its own gate input, B reruns layer `l`'s
    /// read-in and router on the streams its real read consumed (before its
    /// MoE inject); the top-k of either must be the logged routing.
    pub(in crate::qwen4exp) log: Tensor,
    /// `F32`, the shape of `log`: each pick's router score as the top-k
    /// kernel writes it (with the model's renormalisation, over the `w`
    /// picks, so it ranks like the real router's but is not its value).
    pub(in crate::qwen4exp) scores: Tensor,
    /// Prefill rows (`rows` the prefill chunk at enable time): bf16
    /// `[rows, E]` logits, U32 `[rows, w]` indices, F32 `[rows, w]` scores,
    /// and a hyper-connection read's intermediates.
    pub(in crate::qwen4exp) rows_logits: Tensor,
    pub(in crate::qwen4exp) rows_indices: Tensor,
    pub(in crate::qwen4exp) rows_scores: Tensor,
    pub(in crate::qwen4exp) rows_hc: HcScratch,
    /// Decode: F32 `[E]` logits, U32 `[w]` indices, F32 `[w]` picked
    /// scores, one read's intermediates.
    pub(in crate::qwen4exp) logits: Tensor,
    pub(in crate::qwen4exp) indices: Tensor,
    pub(in crate::qwen4exp) picked_scores: Tensor,
    pub(in crate::qwen4exp) hc: HcScratch,
}

/// The mid-trunk log ([`Qwen4ExpModel::enable_trunk_log`]) and the
/// scratch it runs in, kept apart from the layer's own.
pub(in crate::qwen4exp) struct TrunkLog {
    /// Layers after which the read is logged, ascending.
    pub(in crate::qwen4exp) cuts: Vec<usize>,
    /// Positions the log holds.
    pub(in crate::qwen4exp) capacity: usize,
    /// `BF16 [cuts, capacity, hidden]`: entry `(c, p)` is layer `cuts[c] +
    /// 1`'s MoE read-in (its norm included) over the streams of position
    /// `p` right after layer `cuts[c]`'s MoE inject. `None` without cuts.
    pub(in crate::qwen4exp) reads: Option<Tensor>,
    /// `U32 [layers, capacity, w]` and `F32` of the same shape: each
    /// layer's own router over its gate input, its top `w` picks in the
    /// router kernel's order and their scores (as the top-k kernel writes
    /// them: renormalised over the `w` picks when the model renormalises
    /// its top-k). `None` for `w = 0`.
    pub(in crate::qwen4exp) router: Option<(Tensor, Tensor)>,
    /// Prefill rows: a read's intermediates, and the router's bf16 `[rows,
    /// E]` logits, U32 `[rows, w]` picks and F32 `[rows, w]` scores.
    pub(in crate::qwen4exp) rows_hc: HcScratch,
    pub(in crate::qwen4exp) rows_logits: Tensor,
    pub(in crate::qwen4exp) rows_indices: Tensor,
    pub(in crate::qwen4exp) rows_scores: Tensor,
}

/// What a verify pass records so a draft pass can roll the recurrent state
/// back to the accepted prefix, plus the draft head's small buffers.
pub(in crate::qwen4exp) struct SpecScratch {
    // The GGUF decode path projects both gates into F32. Preserve that
    // precision during verification without widening the prompt scratch.
    pub(in crate::qwen4exp) verify_gates: Option<(Tensor, Tensor)>,
    /// Per GDN layer: F32 `[MAX_DRAFTS, H, 128, 128]`, the state after each
    /// verified row but the last (empty on Linux when prefix replay is active).
    pub(in crate::qwen4exp) mid: Vec<Tensor>,
    /// Per GDN layer (Linux replay mode): F32 `[H, 128, 128]` pre-verify state
    /// snapshot (`60 MiB` total instead of `max_drafts * 60 MiB`).
    #[cfg(target_os = "linux")]
    pub(in crate::qwen4exp) state_before: Vec<Tensor>,
    /// Per GDN layer (Linux replay mode): F32 `[MAX_DRAFTS + 1, 2, H]` saved
    /// `(decay, beta)` gates for bit-exact prefix replay on partial acceptance.
    #[cfg(target_os = "linux")]
    pub(in crate::qwen4exp) gdn_gates: Vec<Tensor>,
    /// Per GDN layer: bf16 `[MAX_DRAFTS + 1, C]`, the verified rows' conv inputs.
    pub(in crate::qwen4exp) conv_in: Vec<Tensor>,
    /// bf16 `[MAX_DRAFTS + 1, G*H]`: the PLE conv inputs.
    pub(in crate::qwen4exp) ple_conv_in: Option<Tensor>,
    /// F32 `[MAX_DRAFTS + 1, vocab]`.
    pub(in crate::qwen4exp) logits: Tensor,
    /// F32 `[vocab]`: the draft head's logits from its narrow LM head
    /// (`spec.rs`, `DRAFT_LOW_ROWS`); the ids it leaves out stay -inf.
    pub(in crate::qwen4exp) draft_logits: Option<Tensor>,
    /// F32 `[MAX_DRAFTS]`: each proposal's probability under the head (the
    /// draft gate's input), and the argmax's partial sums behind it.
    pub(in crate::qwen4exp) draft_probs: Tensor,
    pub(in crate::qwen4exp) prob_sums: Tensor,
    /// U32 `[MAX_DRAFTS + 1]`: the trunk's draw per verified row.
    pub(in crate::qwen4exp) verify_tokens: Tensor,
    /// U32 `[MAX_DRAFTS]`: the draft head's proposals.
    pub(in crate::qwen4exp) draft_tokens: Tensor,
    /// The distributions the proposals were drawn from under a sampling
    /// request (one slot per draft), for the verify pass's speculative draws.
    pub(in crate::qwen4exp) dists: DraftDists,
    /// U32 `[MAX_DRAFTS + 1]`: host-written tokens for the head's catch-up rows.
    pub(in crate::qwen4exp) mtp_ids: Tensor,
    /// U32 control block the GPU fills with the accepted count and what
    /// follows from it (`kernels::spec`), read by the draft pass's dispatches.
    pub(in crate::qwen4exp) ctrl: Tensor,
    /// U32 `[MAX_DRAFTS * 3]`: indirect dispatch commands for gated draft
    /// chain LM-head projections (written on GPU when earlier proposals fell
    /// below the confidence gate).
    pub(in crate::qwen4exp) draft_indirect: Tensor,
    /// Host-written grid specs and GPU-written indirect command tables for
    /// skipping entire dead speculative draft chain steps (`i >= 2`, up to
    /// `DRAFT_GATE_SLOTS` dispatches per step).
    #[cfg(target_os = "linux")]
    pub(in crate::qwen4exp) draft_gate_specs: Tensor,
    #[cfg(target_os = "linux")]
    pub(in crate::qwen4exp) draft_gate_ind: Tensor,
    /// Batched GDN rollback pointer tables (Linux): `(mid_addr, state_addr)`
    /// pairs (`4 * gdn_layers` U32s) for mid-state copy mode, per-`conv_slot`
    /// `(state_in, state_out, win_in, conv_in, conv_w, gates)` 6-tuples
    /// (`12 * gdn_layers` U32s) for replay mode, and per-`conv_slot`
    /// `(win_in, conv_in, win_out)` triplets (`6 * gdn_layers` U32s),
    /// populated lazily per state.
    #[cfg(target_os = "linux")]
    pub(in crate::qwen4exp) rollback_copy_ptrs: Tensor,
    #[cfg(target_os = "linux")]
    pub(in crate::qwen4exp) rollback_replay_ptrs: [Tensor; 2],
    #[cfg(target_os = "linux")]
    pub(in crate::qwen4exp) rollback_conv_ptrs: [Tensor; 2],
    #[cfg(target_os = "linux")]
    pub(in crate::qwen4exp) rollback_ptrs_tag: std::sync::atomic::AtomicU64,
    /// bf16 `[1, G*H]`: the head residual row the chain continues from.
    pub(in crate::qwen4exp) chain_in: Tensor,
}

impl SpecScratch {
    pub(in crate::qwen4exp) fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        max_drafts: usize,
    ) -> Result<Self> {
        let max_drafts = max_drafts.clamp(1, MAX_DRAFTS);
        let heads = cfg.linear_num_value_heads;
        let c = cfg.gdn_conv_channels();
        let gdn_layers = cfg
            .layer_types
            .iter()
            .filter(|t| {
                matches!(t, crate::qwen4exp::config::LayerType::LinearAttention)
            })
            .count();
        let rows = max_drafts + 1;
        #[cfg(target_os = "linux")]
        let use_replay = gdn_layers > 0
            && crate::kernels::gdn::gdn_replay_enabled(ctx)
            && cfg.linear_conv_kernel_dim == 4
            && heads > 0
            && cfg.linear_num_key_heads > 0
            && heads.is_multiple_of(cfg.linear_num_key_heads);
        #[cfg(not(target_os = "linux"))]
        let use_replay = false;
        Ok(Self {
            verify_gates: if cfg!(target_os = "linux") && cfg.gguf_down_cols.is_some() {
                Some((
                    Tensor::zeros(ctx, &[rows, cfg.num_experts], DType::F32)?,
                    Tensor::zeros(ctx, &[rows], DType::F32)?,
                ))
            } else {
                None
            },
            mid: if use_replay {
                Vec::new()
            } else {
                (0..gdn_layers)
                    .map(|_| {
                        Tensor::zeros(
                            ctx,
                            &[max_drafts, heads, GDN_HEAD_DIM, GDN_HEAD_DIM],
                            GDN_STATE_DTYPE,
                        )
                    })
                    .collect::<Result<_>>()?
            },
            #[cfg(target_os = "linux")]
            state_before: if use_replay {
                (0..gdn_layers)
                    .map(|_| {
                        Tensor::zeros(
                            ctx,
                            &[heads, GDN_HEAD_DIM, GDN_HEAD_DIM],
                            GDN_STATE_DTYPE,
                        )
                    })
                    .collect::<Result<_>>()?
            } else {
                Vec::new()
            },
            #[cfg(target_os = "linux")]
            gdn_gates: if use_replay {
                (0..gdn_layers)
                    .map(|_| Tensor::zeros(ctx, &[rows, 2, heads], DType::F32))
                    .collect::<Result<_>>()?
            } else {
                Vec::new()
            },
            conv_in: (0..gdn_layers)
                .map(|_| Tensor::zeros(ctx, &[rows, c], DType::BF16))
                .collect::<Result<_>>()?,
            ple_conv_in: cfg
                .ple
                .as_ref()
                .map(|_| Tensor::zeros(ctx, &[rows, cfg.hc_width()], DType::BF16))
                .transpose()?,
            logits: Tensor::zeros(ctx, &[rows, cfg.vocab_size], DType::F32)?,
            draft_logits: crate::qwen4exp::spec::has_narrow_head(cfg)
                .then(|| {
                    Tensor::from_f32(
                        ctx,
                        &vec![f32::NEG_INFINITY; cfg.vocab_size],
                        &[cfg.vocab_size],
                    )
                })
                .transpose()?,
            draft_probs: Tensor::zeros(ctx, &[max_drafts], DType::F32)?,
            prob_sums: Tensor::zeros(
                ctx,
                &[crate::kernels::elementwise::ARGMAX_GROUPS],
                DType::F32,
            )?,
            verify_tokens: Tensor::zeros(ctx, &[rows], DType::U32)?,
            draft_tokens: Tensor::zeros(ctx, &[max_drafts], DType::U32)?,
            dists: DraftDists::new(ctx, max_drafts)?,
            mtp_ids: Tensor::zeros(ctx, &[rows], DType::U32)?,
            ctrl: Tensor::zeros(ctx, &[ctrl_words(max_drafts)], DType::U32)?,
            draft_indirect: Tensor::zeros(ctx, &[max_drafts * 3], DType::U32)?,
            #[cfg(target_os = "linux")]
            draft_gate_specs: Tensor::zeros(ctx, &[max_drafts * 96 * 3], DType::U32)?,
            #[cfg(target_os = "linux")]
            draft_gate_ind: Tensor::zeros(ctx, &[max_drafts * 96 * 3], DType::U32)?,
            #[cfg(target_os = "linux")]
            rollback_copy_ptrs: Tensor::zeros(
                ctx,
                &[(gdn_layers * 4).max(4)],
                DType::U32,
            )?,
            #[cfg(target_os = "linux")]
            rollback_replay_ptrs: [
                Tensor::zeros(ctx, &[(gdn_layers * 12).max(12)], DType::U32)?,
                Tensor::zeros(ctx, &[(gdn_layers * 12).max(12)], DType::U32)?,
            ],
            #[cfg(target_os = "linux")]
            rollback_conv_ptrs: [
                Tensor::zeros(ctx, &[(gdn_layers * 6).max(6)], DType::U32)?,
                Tensor::zeros(ctx, &[(gdn_layers * 6).max(6)], DType::U32)?,
            ],
            #[cfg(target_os = "linux")]
            rollback_ptrs_tag: std::sync::atomic::AtomicU64::new(0),
            chain_in: Tensor::zeros(ctx, &[1, cfg.hc_width()], DType::BF16)?,
        })
    }
}

/// Where a batched attention pass runs: the position of its first row and,
/// when the GPU supplies that position, the indexer block the pass completes
/// (block index and 0/1 count), written earlier in the same pass. A
/// GPU-supplied position is limited to single-row passes whose position range
/// spans less than one indexer block, so at most one block completes.
#[derive(Clone, Copy)]
pub(in crate::qwen4exp) struct AttnPos<'t> {
    pub(in crate::qwen4exp) pos: Pos<'t>,
    pub(in crate::qwen4exp) block: Option<(&'t Tensor, &'t Tensor)>,
}

impl<'t> AttnPos<'t> {
    pub(in crate::qwen4exp) fn host(pos: usize) -> Self {
        Self { pos: Pos::host(pos), block: None }
    }

    /// `pos` (a U32 word in `min..=max`), `block` and `count`: the words a
    /// `kernels::spec::spec_accept` dispatch wrote for this row.
    pub(in crate::qwen4exp) fn gpu(
        pos: &'t Tensor,
        min: usize,
        max: usize,
        block: &'t Tensor,
        count: &'t Tensor,
    ) -> Self {
        Self { pos: Pos::gpu(pos, min, max), block: Some((block, count)) }
    }
}

/// Batched prefill intermediates at a capacity that only grows; each chunk
/// uses exact row-prefix views.
pub(in crate::qwen4exp) struct PrefillScratch {
    pub(in crate::qwen4exp) verify: bool,
    pub(in crate::qwen4exp) m: usize,
    pub(in crate::qwen4exp) ids: Tensor,
    pub(in crate::qwen4exp) x: Tensor,
    pub(in crate::qwen4exp) hyper: Tensor,
    pub(in crate::qwen4exp) hc: HcScratch,
    pub(in crate::qwen4exp) branch_out: Tensor,
    pub(in crate::qwen4exp) mlp_gate: Tensor,
    pub(in crate::qwen4exp) mlp_up: Tensor,
    pub(in crate::qwen4exp) mlp_act: Tensor,
    pub(in crate::qwen4exp) qkv: Tensor,
    pub(in crate::qwen4exp) qkv_conv: Tensor,
    pub(in crate::qwen4exp) z: Tensor,
    pub(in crate::qwen4exp) a: Tensor,
    pub(in crate::qwen4exp) b: Tensor,
    pub(in crate::qwen4exp) gdn_out: Tensor,
    pub(in crate::qwen4exp) gdn_gated: Tensor,
    pub(in crate::qwen4exp) gdn_stage: GdnStageScratch,
    pub(in crate::qwen4exp) qg: Tensor,
    pub(in crate::qwen4exp) q: Tensor,
    pub(in crate::qwen4exp) gate: Tensor,
    pub(in crate::qwen4exp) k_new: Tensor,
    pub(in crate::qwen4exp) v_new: Tensor,
    pub(in crate::qwen4exp) attn_o: Tensor,
    pub(in crate::qwen4exp) attn_gated: Tensor,
    pub(in crate::qwen4exp) idx_qk: Tensor,
    pub(in crate::qwen4exp) idx_q: Tensor,
    pub(in crate::qwen4exp) stack: Tensor,
    pub(in crate::qwen4exp) moe: PrefillMoeScratch,
    pub(in crate::qwen4exp) qsa: QsaScratch,
    pub(in crate::qwen4exp) ple: Option<PleScratch>,
    /// Draft head: its residual stream and the trunk hiddens feeding it,
    /// bf16 `[m, G*H]` each (models with a draft head only).
    pub(in crate::qwen4exp) mtp_hyper: Option<Tensor>,
    pub(in crate::qwen4exp) mtp_hidden_in: Option<Tensor>,
    /// U32 `[m + ratio, 3]`: the 3-axis rotary positions a chunk of a prompt
    /// with an image reads (its rows, the head's row before it and the first
    /// token of every block it completes, up to `ratio` rows earlier).
    pub(in crate::qwen4exp) positions: Tensor,
    /// q8 caches only: K and V of the dense window as bf16
    /// (`[KVH, dense_limit, D]` each), which the dense tensor-op prefill
    /// kernel reads; rows past the indexer's dense limit never go dense.
    pub(in crate::qwen4exp) kv_staging: Option<[Tensor; 2]>,
    /// F32: the split few-row attention's tiles (`sdpa_rows_split`), for
    /// chunks of at most `SDPA_ROWS_SPLIT_MAX_ROWS` rows over the dense
    /// window. Vulkan only.
    #[cfg(target_os = "linux")]
    pub(in crate::qwen4exp) attn_rows_split: Tensor,
    /// The paged token embedding (`super::embed`): [`Self::chunk`] stages a
    /// chunk's rows into `x` from it.
    pub(in crate::qwen4exp) embed:
        Option<std::sync::Arc<crate::qwen4exp::embed::PagedEmbed>>,
    /// Adaptive-Looped-Qwen4 prefill/verify scratch (`m <= prefill_chunk`).
    pub(in crate::qwen4exp) loop_prefill:
        Option<crate::qwen4exp::loop_sidecar::LoopPrefillScratch>,
}

pub(in crate::qwen4exp) struct GdnStageScratch {
    pub(in crate::qwen4exp) qk_norm: Tensor,
    pub(in crate::qwen4exp) decay: Tensor,
    pub(in crate::qwen4exp) beta: Tensor,
    /// The chunked scan's per-chunk WY staging (`gdn_chunk_staging_shapes`),
    /// allocated only on GPUs with matrix units.
    pub(in crate::qwen4exp) chunk: Option<[Tensor; 4]>,
}

impl GdnStageScratch {
    pub(in crate::qwen4exp) fn new(
        ctx: &MetalContext,
        m: usize,
        hk: usize,
        heads: usize,
    ) -> Result<Self> {
        let chunk = if ctx.matrix_units() {
            let [w, u, p, g] = gdn_chunk_staging_shapes(m, heads);
            Some([
                Tensor::zeros(ctx, &w.0, w.1)?,
                Tensor::zeros(ctx, &u.0, u.1)?,
                Tensor::zeros(ctx, &p.0, p.1)?,
                Tensor::zeros(ctx, &g.0, g.1)?,
            ])
        } else {
            None
        };
        Ok(Self {
            qk_norm: Tensor::zeros(ctx, &[m, 2 * hk * GDN_HEAD_DIM], DType::BF16)?,
            decay: Tensor::zeros(ctx, &[m, heads], DType::F32)?,
            beta: Tensor::zeros(ctx, &[m, heads], DType::F32)?,
            chunk,
        })
    }

    pub(in crate::qwen4exp) fn prefix(&self, m: usize) -> Result<Self> {
        let chunk = match &self.chunk {
            Some([w, u, p, g]) => Some([
                prefix_rows(w, m)?,
                prefix_rows(u, m)?,
                prefix_rows(p, m)?,
                prefix_rows(g, m)?,
            ]),
            None => None,
        };
        Ok(Self {
            qk_norm: prefix_rows(&self.qk_norm, m)?,
            decay: prefix_rows(&self.decay, m)?,
            beta: prefix_rows(&self.beta, m)?,
            chunk,
        })
    }

    pub(in crate::qwen4exp) fn staging(&self) -> GdnRegscanStaging<'_> {
        GdnRegscanStaging {
            qk_norm: &self.qk_norm,
            decay: &self.decay,
            beta: &self.beta,
            chunk: self.chunk.as_ref().map(|[w, u, p, g]| GdnChunkStaging {
                w,
                u,
                p,
                g,
            }),
        }
    }
}

impl PrefillScratch {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        capacity: usize,
        max_seq: usize,
        table: Option<&NgramTable>,
        with_mtp: bool,
        kv_format: KvFormat,
        embed: Option<std::sync::Arc<crate::qwen4exp::embed::PagedEmbed>>,
        loop_sidecar: Option<&crate::qwen4exp::loop_sidecar::LoopSidecarWeights>,
    ) -> Result<Self> {
        ensure!(capacity > 0, "prefill scratch capacity must be nonzero");
        let m = capacity;
        let h = cfg.hidden_size;
        let inter = cfg.shared_expert_intermediate_size;
        let dim_v = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let conv_c = cfg.gdn_conv_channels();
        let heads = cfg.linear_num_value_heads;
        let hk = cfg.linear_num_key_heads;
        let (nq, nkv, hd) =
            (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let nh = cfg.indexer.n_heads;
        let bf = DType::BF16;
        Ok(Self {
            verify: false,
            m,
            ids: Tensor::zeros(ctx, &[m], DType::U32)?,
            x: Tensor::zeros(ctx, &[m, h], bf)?,
            hyper: Tensor::zeros(ctx, &[m, cfg.hc_width()], bf)?,
            hc: HcScratch::new(ctx, cfg, m)?,
            branch_out: Tensor::zeros(ctx, &[m, h], bf)?,
            mlp_gate: Tensor::zeros(ctx, &[m, inter], bf)?,
            mlp_up: Tensor::zeros(ctx, &[m, inter], bf)?,
            mlp_act: Tensor::zeros(ctx, &[m, inter], bf)?,
            qkv: Tensor::zeros(ctx, &[m, conv_c], bf)?,
            qkv_conv: Tensor::zeros(ctx, &[m, conv_c], bf)?,
            z: Tensor::zeros(ctx, &[m, dim_v], bf)?,
            a: Tensor::zeros(ctx, &[m, heads], bf)?,
            b: Tensor::zeros(ctx, &[m, heads], bf)?,
            gdn_out: Tensor::zeros(ctx, &[m, heads, GDN_HEAD_DIM], bf)?,
            gdn_gated: Tensor::zeros(ctx, &[m, dim_v], bf)?,
            gdn_stage: GdnStageScratch::new(ctx, m, hk, heads)?,
            qg: Tensor::zeros(ctx, &[m, nq * 2 * hd], bf)?,
            q: Tensor::zeros(ctx, &[m, nq, hd], bf)?,
            gate: Tensor::zeros(ctx, &[m, nq, hd], bf)?,
            k_new: Tensor::zeros(ctx, &[m, nkv, hd], bf)?,
            v_new: Tensor::zeros(ctx, &[m, nkv, hd], bf)?,
            attn_o: Tensor::zeros(ctx, &[m, nq, hd], bf)?,
            attn_gated: Tensor::zeros(ctx, &[m, nq * hd], bf)?,
            idx_qk: Tensor::zeros(ctx, &[m, (nh + 1) * INDEXER_D], bf)?,
            idx_q: Tensor::zeros(ctx, &[m, nh, INDEXER_D], bf)?,
            stack: {
                // Rows cap at the largest chunk eligible for fused projection.
                let rows = m.min(skinny::DENSE_SMALLM_THRESHOLD);
                let width = (conv_c + dim_v + 2 * heads)
                    .max((nq * 2 + 2 * nkv) * hd)
                    .max(2 * inter);
                Tensor::zeros(ctx, &[rows, width], bf)?
            },
            moe: PrefillMoeScratch::new(ctx, &moe_dims(cfg), m)?,
            qsa: QsaScratch::new(ctx, cfg, max_seq, QSA_QUERY_BATCH.min(m))?,
            ple: table.map(|t| PleScratch::new(ctx, cfg, m, t, true)).transpose()?,
            mtp_hyper: with_mtp
                .then(|| Tensor::zeros(ctx, &[m, cfg.hc_width()], bf))
                .transpose()?,
            mtp_hidden_in: with_mtp
                .then(|| Tensor::zeros(ctx, &[m, cfg.hc_width()], bf))
                .transpose()?,
            positions: Tensor::zeros(
                ctx,
                &[m + cfg.indexer.compress_ratio, 3],
                DType::U32,
            )?,
            #[cfg(target_os = "linux")]
            attn_rows_split: Tensor::zeros(
                ctx,
                &[if matches!(kv_format, KvFormat::Q8 | KvFormat::Nvfp4) {
                    // Quantized verification uses decode's 64-key splits, which
                    // also cover the prefill kernel's 128-key tiles.
                    sdpa_rows_split_q8_scratch_numel(
                        m.min(SDPA_ROWS_SPLIT_MAX_ROWS),
                        nq,
                        hd,
                        cfg.indexer.dense_limit() + SDPA_ROWS_SPLIT_MAX_ROWS,
                    )
                } else if ctx.matrix_units() {
                    sdpa_rows_split_scratch_numel(
                        m.min(SDPA_ROWS_SPLIT_MAX_ROWS),
                        nq,
                        hd,
                        cfg.indexer.dense_limit() + SDPA_ROWS_SPLIT_MAX_ROWS,
                    )
                } else {
                    1
                }],
                DType::F32,
            )?,
            kv_staging: match kv_format {
                KvFormat::Bf16 => None,
                KvFormat::Q8 | KvFormat::Nvfp4 => {
                    let cap = if cfg!(target_os = "linux")
                        && (ctx.matrix_units() || qsa::qsa_attention_m8_supported(ctx))
                    {
                        max_seq.min(16384).max(cfg.indexer.dense_limit())
                    } else {
                        cfg.indexer.dense_limit()
                    };
                    let shape = [nkv, cap, hd];
                    Some([
                        Tensor::zeros(ctx, &shape, bf)?,
                        Tensor::zeros(ctx, &shape, bf)?,
                    ])
                }
            },
            embed,
            loop_prefill: loop_sidecar
                .filter(|sc| sc.num_passes > 1)
                .map(|sc| {
                    crate::qwen4exp::loop_sidecar::LoopPrefillScratch::new(
                        ctx, cfg, sc, kv_format, m,
                    )
                })
                .transpose()?,
        })
    }

    /// Views of the capacity scratch for one chunk of `tokens`, uploading the
    /// token ids (the GPU is idle here: chunks are commit_wait-synchronized).
    pub(in crate::qwen4exp) fn chunk(&self, tokens: &[u32]) -> Result<Self> {
        let chunk = self.rows(tokens.len())?;
        chunk.ids.write_bytes(bytemuck::cast_slice(tokens))?;
        // A paged embedding: the trunk's rows for these tokens, from the
        // file (the trunk's embedding level then reads `x` as staged).
        if let Some(e) = &self.embed {
            e.fill(tokens, &chunk.x)?;
        }
        Ok(chunk)
    }

    pub(in crate::qwen4exp) fn for_verify(mut self, s: &Scratch) -> Result<Self> {
        self.verify = true;
        if let Some((router, gate)) =
            s.spec.as_ref().and_then(|sp| sp.verify_gates.as_ref())
        {
            self.moe.router_logits = prefix_rows(router, self.m)?;
            self.moe.shared_gate = prefix_rows(gate, self.m)?;
        }
        Ok(self)
    }

    /// Row-prefix views for `m` rows without touching the ids.
    pub(in crate::qwen4exp) fn rows(&self, m: usize) -> Result<Self> {
        ensure!(m <= self.m, "chunk of {m} tokens exceeds scratch capacity {}", self.m);
        let ids = prefix_rows(&self.ids, m)?;
        Ok(Self {
            verify: false,
            m,
            ids,
            x: prefix_rows(&self.x, m)?,
            hyper: prefix_rows(&self.hyper, m)?,
            hc: self.hc.rows(m)?,
            branch_out: prefix_rows(&self.branch_out, m)?,
            mlp_gate: prefix_rows(&self.mlp_gate, m)?,
            mlp_up: prefix_rows(&self.mlp_up, m)?,
            mlp_act: prefix_rows(&self.mlp_act, m)?,
            qkv: prefix_rows(&self.qkv, m)?,
            qkv_conv: prefix_rows(&self.qkv_conv, m)?,
            z: prefix_rows(&self.z, m)?,
            a: prefix_rows(&self.a, m)?,
            b: prefix_rows(&self.b, m)?,
            gdn_out: prefix_rows(&self.gdn_out, m)?,
            gdn_gated: prefix_rows(&self.gdn_gated, m)?,
            gdn_stage: self.gdn_stage.prefix(m)?,
            qg: prefix_rows(&self.qg, m)?,
            q: prefix_rows(&self.q, m)?,
            gate: prefix_rows(&self.gate, m)?,
            k_new: prefix_rows(&self.k_new, m)?,
            v_new: prefix_rows(&self.v_new, m)?,
            attn_o: prefix_rows(&self.attn_o, m)?,
            attn_gated: prefix_rows(&self.attn_gated, m)?,
            idx_qk: prefix_rows(&self.idx_qk, m)?,
            idx_q: prefix_rows(&self.idx_q, m)?,
            // Kept at full extent: `project_stack_or_slices` views the exact
            // [m, n_total] prefix per level and never fuses past the threshold.
            stack: self.stack.view(0, self.stack.shape())?,
            moe: self.moe.chunk(m)?,
            // Sub-batch views are taken per use inside the attention branch.
            qsa: QsaScratch {
                scores: self.qsa.scores.view(0, self.qsa.scores.shape())?,
                sel: self.qsa.sel.view(0, self.qsa.sel.shape())?,
                n_sel: self.qsa.n_sel.view(0, self.qsa.n_sel.shape())?,
                partials: self.qsa.partials.view(0, self.qsa.partials.shape())?,
                stats: self.qsa.stats.view(0, self.qsa.stats.shape())?,
                route: self.qsa.route,
            },
            ple: self.ple.as_ref().map(|p| p.rows(m)).transpose()?,
            mtp_hyper: self
                .mtp_hyper
                .as_ref()
                .map(|t| prefix_rows(t, m))
                .transpose()?,
            mtp_hidden_in: self
                .mtp_hidden_in
                .as_ref()
                .map(|t| prefix_rows(t, m))
                .transpose()?,
            // Full extent: the chunk's slice is viewed at upload.
            positions: self.positions.view(0, self.positions.shape())?,
            #[cfg(target_os = "linux")]
            attn_rows_split: self
                .attn_rows_split
                .view(0, self.attn_rows_split.shape())?,
            kv_staging: self
                .kv_staging
                .as_ref()
                .map(|[k, v]| {
                    Ok::<_, anyhow::Error>([
                        k.view(0, k.shape())?,
                        v.view(0, v.shape())?,
                    ])
                })
                .transpose()?,
            embed: self.embed.clone(),
            loop_prefill: self
                .loop_prefill
                .as_ref()
                .map(|lp| lp.rows(m))
                .transpose()?,
        })
    }
}

/// Estimates the extra GPU memory footprint of [`PrefillPipelineScratch`]
/// (excluding optional [`crate::qwen4exp::loop_sidecar::LoopPipeScratch`]) for
/// `prefill_chunk` tokens so GGUF memory budgeting accounts for it before
/// sizing the expert cache slab.
pub(crate) fn configured_prefill_chunk() -> usize {
    std::env::var("LILY_PREFILL_CHUNK")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|c| c.is_power_of_two() && (256..=PREFILL_CHUNK * 2).contains(c))
        .unwrap_or(PREFILL_CHUNK)
}

#[cfg(target_os = "linux")]
pub(crate) fn prefill_pipeline_scratch_budget_bytes(
    cfg: &Qwen4ExpConfig,
    prefill_chunk: usize,
    embed_paged: bool,
) -> u64 {
    let m = prefill_chunk as u64;
    let h = cfg.hidden_size as u64;
    let g = cfg.hc_count as u64;
    let w = cfg.hc_width() as u64;
    let dim_v = (cfg.linear_num_value_heads * cfg.linear_value_head_dim) as u64;
    let attn_hq = (cfg.num_attention_heads * cfg.head_dim) as u64;
    let gated_w = dim_v.max(attn_hq);
    let conv_c = cfg.gdn_conv_channels() as u64;
    let kd_minus_1 = cfg.linear_conv_kernel_dim.saturating_sub(1) as u64;
    let bf16_b = DType::BF16.size() as u64;
    let u32_b = DType::U32.size() as u64;

    let ids = m.saturating_mul(u32_b);
    let x = if embed_paged { m.saturating_mul(h).saturating_mul(bf16_b) } else { 0 };
    let per_tok_bf16 =
        w.saturating_add(h).saturating_add(g).saturating_add(h).saturating_add(gated_w);
    let rows_bf16 = m.saturating_mul(per_tok_bf16).saturating_mul(bf16_b);
    let mid_conv = conv_c.saturating_mul(kd_minus_1).saturating_mul(bf16_b);
    let ple_extra = cfg.ple.as_ref().map_or(0u64, |p| {
        let conv = w.saturating_mul(p.conv_state_len() as u64).saturating_mul(bf16_b);
        let ple_ids = m.saturating_mul(p.ngram_heads() as u64).saturating_mul(u32_b);
        conv.saturating_add(ple_ids)
    });
    ids.saturating_add(x)
        .saturating_add(rows_bf16)
        .saturating_add(mid_conv)
        .saturating_add(ple_extra)
}

/// Minimal microbatch-`B` scratch for 2-microbatch GPU<->ANE prefill
/// pipelining.
///
/// Only tensors simultaneously live across microbatches `A` and `B` are
/// duplicated (`hyper`, `hc_mixed`, `hc_inj`, `branch_out`, `mixer_gated`,
/// `ids`, optional paged `x`, a 48 KiB `mid_conv_window`, optional resident
/// `ple_ids` / `mid_ple_conv_window`, and minimal looped per-token state); all
/// large mixer/MoE/PLE intermediates (`qkv`, `gdn_stage`, `qg`, `moe.ea`,
/// `moe.gguf`, `qsa`, `kv_staging`, `hc.hn/up`, `ple.emb/key/value/gated`) are
/// shared with microbatch `A`'s [`PrefillScratch`], and paged PLE tables reuse
/// `PleScratch::stage_alt`.
#[cfg(target_os = "linux")]
pub(in crate::qwen4exp) struct PrefillPipelineScratch {
    pub(in crate::qwen4exp) m: usize,
    pub(in crate::qwen4exp) ids: Tensor,
    pub(in crate::qwen4exp) x: Option<Tensor>,
    pub(in crate::qwen4exp) hyper: Tensor,
    pub(in crate::qwen4exp) hc_mixed: Tensor,
    pub(in crate::qwen4exp) hc_inj: Tensor,
    pub(in crate::qwen4exp) branch_out: Tensor,
    pub(in crate::qwen4exp) mixer_gated: Tensor,
    /// Intermediate GDN conv window bridging microbatch `A` -> microbatch `B`
    /// so `conv_windows[conv_slot]` stays read-only across `commit_p1` passes
    /// and `conv_windows[1 - conv_slot]` holds the exact post-`(A+B)` window.
    pub(in crate::qwen4exp) mid_conv_window: Tensor,
    /// Separate hashed n-gram ids for microbatch `B` when PLE uses a resident
    /// table (`None` for paged tables, which reuse `PleScratch::stage_alt`).
    pub(in crate::qwen4exp) ple_ids: Option<Tensor>,
    /// Intermediate PLE conv window bridging microbatch `A` -> microbatch `B`
    /// so `pst.conv_windows[conv_slot]` stays read-only and
    /// `pst.conv_windows[1 - conv_slot]` holds the exact post-`(A+B)` window.
    pub(in crate::qwen4exp) mid_ple_conv_window: Option<Tensor>,
    pub(in crate::qwen4exp) loop_pipe:
        Option<crate::qwen4exp::loop_sidecar::LoopPipeScratch>,
}

#[cfg(target_os = "linux")]
impl PrefillPipelineScratch {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        capacity: usize,
        kv_format: KvFormat,
        embed_paged: bool,
        ple_table: Option<&NgramTable>,
        loop_sidecar: Option<&crate::qwen4exp::loop_sidecar::LoopSidecarWeights>,
    ) -> Result<Self> {
        ensure!(capacity > 0, "prefill pipeline scratch capacity must be nonzero");
        let m = capacity;
        let h = cfg.hidden_size;
        let g = cfg.hc_count;
        let dim_v = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let attn_hq = cfg.num_attention_heads * cfg.head_dim;
        let gated_w = dim_v.max(attn_hq);
        let conv_c = cfg.gdn_conv_channels();
        let kd = cfg.linear_conv_kernel_dim;
        let bf = DType::BF16;
        let ple_ids = match (&cfg.ple, ple_table) {
            (Some(ple), Some(NgramTable::Resident(_))) => {
                Some(Tensor::zeros(ctx, &[m, ple.ngram_heads()], DType::U32)?)
            }
            _ => None,
        };
        let mid_ple_conv_window = cfg
            .ple
            .as_ref()
            .map(|ple| Tensor::zeros(ctx, &[cfg.hc_width(), ple.conv_state_len()], bf))
            .transpose()?;
        Ok(Self {
            m,
            ids: Tensor::zeros(ctx, &[m], DType::U32)?,
            x: embed_paged.then(|| Tensor::zeros(ctx, &[m, h], bf)).transpose()?,
            hyper: Tensor::zeros(ctx, &[m, cfg.hc_width()], bf)?,
            hc_mixed: Tensor::zeros(ctx, &[m, h], bf)?,
            hc_inj: Tensor::zeros(ctx, &[m, g], bf)?,
            branch_out: Tensor::zeros(ctx, &[m, h], bf)?,
            mixer_gated: Tensor::zeros(ctx, &[m, gated_w], bf)?,
            mid_conv_window: Tensor::zeros(ctx, &[conv_c, kd - 1], bf)?,
            ple_ids,
            mid_ple_conv_window,
            loop_pipe: loop_sidecar
                .filter(|sc| sc.num_passes > 1)
                .map(|sc| {
                    crate::qwen4exp::loop_sidecar::LoopPipeScratch::new(
                        ctx, cfg, sc, kv_format, m,
                    )
                })
                .transpose()?,
        })
    }

    /// Builds a `PrefillScratch` view for microbatch `B` (`tokens_b`) that
    /// uses this struct's microbatch-`B` buffers while sharing all non-overlapping
    /// mixer/MoE/QSA/PLE work scratch with `capacity`, and uploads `tokens_b`
    /// into `ids` (and paged embeddings into `x` if paged).
    pub(in crate::qwen4exp) fn microbatch_b_view(
        &self,
        cfg: &Qwen4ExpConfig,
        capacity: &PrefillScratch,
        tokens_b: &[u32],
    ) -> Result<PrefillScratch> {
        let m = tokens_b.len();
        ensure!(
            m <= self.m,
            "microbatch B rows {m} exceed pipeline scratch {}",
            self.m
        );
        let dim_v = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let attn_hq = cfg.num_attention_heads * cfg.head_dim;
        let mut ps_b = capacity.rows(m)?;
        ps_b.ids = prefix_rows(&self.ids, m)?;
        ps_b.ids.write_bytes(bytemuck::cast_slice(tokens_b))?;
        if let Some(x_b) = &self.x {
            ps_b.x = prefix_rows(x_b, m)?;
            if let Some(e) = &capacity.embed {
                e.fill(tokens_b, &ps_b.x)?;
            }
        }
        ps_b.hyper = prefix_rows(&self.hyper, m)?;
        ps_b.hc.mixed = prefix_rows(&self.hc_mixed, m)?;
        ps_b.hc.inj = prefix_rows(&self.hc_inj, m)?;
        ps_b.branch_out = prefix_rows(&self.branch_out, m)?;
        ps_b.gdn_gated = self.mixer_gated.view(0, &[m, dim_v])?;
        ps_b.attn_gated = self.mixer_gated.view(0, &[m, attn_hq])?;
        if let Some(cap_ple) = &capacity.ple {
            ps_b.ple = Some(if cap_ple.stage_alt.is_some() {
                cap_ple.rows_on(m, 1)?
            } else {
                let mut ple_b = cap_ple.rows_on(m, 0)?;
                let ids_b = self.ple_ids.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("resident PLE pipeline ids missing")
                })?;
                ple_b.ids = prefix_rows(ids_b, m)?;
                ple_b
            });
        }
        ps_b.loop_prefill = None;
        Ok(ps_b)
    }
}

/// What a verify pass records per layer for rollback: either the GDN states
/// after each row but the last (`mid`) or the pre-verify state + scalar gates
/// (`state_before`, Linux replay mode), plus the rows' conv inputs (GDN and
/// PLE) so the conv windows can be rewound.
pub(in crate::qwen4exp) struct Capture {
    pub(in crate::qwen4exp) mid: Option<Tensor>,
    #[cfg(target_os = "linux")]
    pub(in crate::qwen4exp) state_before: Option<(Tensor, Tensor)>,
    pub(in crate::qwen4exp) conv_in: Tensor,
    pub(in crate::qwen4exp) ple_conv_in: Option<Tensor>,
}

impl Qwen4ExpModel {
    /// Scratch whose split-decode and sparse-attention buffers are sized for
    /// `capacity_tokens` of context rather than the engine's ceiling.
    pub fn new_scratch_with_capacity(
        &self,
        ctx: &MetalContext,
        capacity_tokens: usize,
    ) -> Result<Scratch> {
        let cfg = &self.config;
        // Dense decode only ever runs up to the indexer's dense limit.
        let splits = crate::kernels::attention::sdpa_split64_scratch_splits(
            capacity_tokens.min(cfg.indexer.dense_limit()),
        );
        let h = cfg.hidden_size;
        let wide = cfg.hc_width();
        let inter = cfg.shared_expert_intermediate_size;
        let dim_v = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let conv_c = cfg.gdn_conv_channels();
        let heads = cfg.linear_num_value_heads;
        let (nq, nkv, hd) =
            (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let nh = cfg.indexer.n_heads;
        let bf = DType::BF16;
        let gdn_in = Tensor::zeros(ctx, &[conv_c + dim_v + 2 * heads], bf)?;
        let attn_qkv = Tensor::zeros(ctx, &[(nq * 2 + 2 * nkv) * hd], bf)?;
        let mlp_gu = Tensor::zeros(ctx, &[2 * inter], bf)?;
        // Largest dense projection the batched fallback may stage. Expert
        // stacks use native grouped Q4 kernels and never dequant in full;
        // non-matrix-unit GGUF loads use fused sgemm and never stage either.
        let ple_embed = cfg.ple.as_ref().map_or(0, |p| p.embed_dim);
        let dflash2_fc = self.weights.dflash2.as_ref().map_or(0, |df| {
            df.config.hidden_size
                * df.config.target_layer_ids.len()
                * df.config.hidden_size
        });
        let dequant_numel = if self.weights.lm_head.gguf().is_some()
            && crate::kernels::qwen_gguf::use_g16_kernels(ctx)
        {
            1
        } else {
            [
                conv_c * h,
                dim_v * h,
                heads * h,
                h * dim_v,
                nq * 2 * hd * h,
                nkv * hd * h,
                h * nq * hd,
                cfg.num_experts * h,
                cfg.moe_intermediate_size * h,
                h * cfg.moe_intermediate_size,
                inter * h,
                h * inter,
                cfg.hc_lowrank * wide,
                cfg.hc_count * wide,
                (nh + 1) * INDEXER_D * h,
                wide * ple_embed,
                h * ple_embed,
                dflash2_fc,
            ]
            .into_iter()
            .max()
            .unwrap_or(0)
        };
        let mut scratch = Scratch {
            sync: StepSync::new(ctx)?,
            x: Tensor::zeros(ctx, &[h], bf)?,
            hyper: Tensor::zeros(ctx, &[wide], bf)?,
            hc: HcScratch::new(ctx, cfg, 1)?,
            branch_out: Tensor::zeros(ctx, &[h], bf)?,
            mlp_gate: mlp_gu.view(0, &[inter])?,
            mlp_up: mlp_gu.view(inter, &[inter])?,
            mlp_act: Tensor::zeros(ctx, &[inter], bf)?,
            qkv: gdn_in.view(0, &[conv_c])?,
            qkv_conv: Tensor::zeros(ctx, &[conv_c], bf)?,
            z: gdn_in.view(conv_c, &[dim_v])?,
            a: gdn_in.view(conv_c + dim_v, &[heads])?,
            b: gdn_in.view(conv_c + dim_v + heads, &[heads])?,
            gdn_gated: Tensor::zeros(ctx, &[dim_v], bf)?,
            qg: attn_qkv.view(0, &[nq, 2 * hd])?,
            q: Tensor::zeros(ctx, &[nq, hd], bf)?,
            gate: Tensor::zeros(ctx, &[nq, hd], bf)?,
            k_new: attn_qkv.view(nq * 2 * hd, &[nkv, hd])?,
            v_new: attn_qkv.view((nq * 2 + nkv) * hd, &[nkv, hd])?,
            attn_o: Tensor::zeros(ctx, &[nq, hd], bf)?,
            attn_gated: Tensor::zeros(ctx, &[nq * hd], bf)?,
            idx_qk: Tensor::zeros(ctx, &[(nh + 1) * INDEXER_D], bf)?,
            idx_q: Tensor::zeros(ctx, &[nh, INDEXER_D], bf)?,
            qsa: QsaScratch::new(ctx, cfg, capacity_tokens, 1)?,
            ple: self
                .ple_table()
                .map(|t| PleScratch::new(ctx, cfg, 1, t, false))
                .transpose()?,
            gdn_in,
            attn_qkv,
            mlp_gu,
            logits: Tensor::zeros(ctx, &[cfg.vocab_size], DType::F32)?,
            sdpa_partials: Tensor::zeros(ctx, &[nq, splits, hd], DType::F32)?,
            sdpa_stats: Tensor::zeros(ctx, &[nq, splits, 2], DType::F32)?,
            sampler: SamplerScratch::new(ctx, cfg.vocab_size)?,
            next_token: Tensor::zeros(ctx, &[2], DType::U32)?,
            embed_row: self
                .weights
                .embed_paged
                .as_ref()
                .map(|_| Tensor::zeros(ctx, &[h], bf))
                .transpose()?,
            dequant: Tensor::zeros(ctx, &[dequant_numel], bf)?,
            moe: MoeScratch::new(ctx, &moe_dims(cfg))?,
            prefill: None,
            #[cfg(target_os = "linux")]
            prefill_pipe: None,
            vision: None,
            expert_log: None,
            expert_pred: None,
            hidden_log: None,
            trunk_log: None,
            batch: None,
            spec: (self.weights.mtp.is_some() || self.weights.dflash2.is_some())
                .then(|| SpecScratch::new(ctx, cfg, self.verify_max_drafts))
                .transpose()?,
            dflash2: self
                .weights
                .dflash2
                .as_ref()
                .map(|df| {
                    let narrow = (df.config.vocab_size
                        == crate::qwen4exp::spec::QWEN38_VOCAB)
                        .then_some((
                            crate::qwen4exp::spec::DRAFT_LOW_ROWS,
                            crate::qwen4exp::spec::DRAFT_SPECIAL_FROM,
                        ));
                    crate::qwen4exp::dflash2::DFlash2Scratch::new(
                        ctx,
                        &df.config,
                        self.verify_max_drafts + 1,
                        narrow,
                    )
                })
                .transpose()?,
            loop_decode: self
                .weights
                .loop_sidecar
                .as_deref()
                .filter(|sc| sc.num_passes > 1)
                .map(|sc| {
                    crate::qwen4exp::loop_sidecar::LoopDecodeScratch::new(
                        ctx,
                        cfg,
                        sc,
                        self.kv_format,
                    )
                })
                .transpose()?,
        };
        // Under a memory limit the prefill scratch is there from the start,
        // at its full chunk, so what the server sees allocated after its
        // warm-up is the footprint a long prompt reaches.
        if self.prefill_upfront {
            self.ensure_prefill_scratch(ctx, &mut scratch, self.prefill_chunk)?;
        }
        Ok(scratch)
    }

    /// Makes sure `s.prefill` can hold chunks of `needed` rows.
    pub(in crate::qwen4exp) fn ensure_prefill_scratch(
        &self,
        ctx: &MetalContext,
        s: &mut Scratch,
        needed: usize,
    ) -> Result<()> {
        let needed = needed.min(self.prefill_chunk);
        let have = s.prefill.as_ref().map_or(0, |p| p.m);
        if have < needed {
            let target = needed.next_power_of_two().min(self.prefill_chunk);
            s.prefill = None;
            s.prefill = Some(PrefillScratch::new(
                ctx,
                &self.config,
                target,
                MAX_SEQ,
                self.ple_table(),
                self.weights.mtp.is_some(),
                self.kv_format,
                self.weights.embed_paged.clone(),
                self.weights.loop_sidecar.as_deref(),
            )?);
            #[cfg(target_os = "linux")]
            if self.weights.ane_prefill.as_ref().is_some_and(|a| {
                a.pipeline_enabled
                    && a.dmabuf_sync
                    && self.prefill_chunk >= a.pipeline_min_mb
            }) {
                s.prefill_pipe = None;
                s.prefill_pipe = Some(PrefillPipelineScratch::new(
                    ctx,
                    &self.config,
                    target,
                    self.kv_format,
                    self.weights.embed_paged.is_some(),
                    self.ple_table(),
                    self.weights.loop_sidecar.as_deref(),
                )?);
            }
        }
        #[cfg(target_os = "linux")]
        if self.weights.ane_prefill.as_ref().is_some_and(|a| {
            a.pipeline_enabled
                && a.dmabuf_sync
                && self.prefill_chunk >= a.pipeline_min_mb
        }) {
            let cap_m = s.prefill.as_ref().map_or(0, |p| p.m);
            let have_pipe = s.prefill_pipe.as_ref().map_or(0, |p| p.m);
            if have_pipe < cap_m {
                s.prefill_pipe = None;
                s.prefill_pipe = Some(PrefillPipelineScratch::new(
                    ctx,
                    &self.config,
                    cap_m,
                    self.kv_format,
                    self.weights.embed_paged.is_some(),
                    self.ple_table(),
                    self.weights.loop_sidecar.as_deref(),
                )?);
            }
        }
        Ok(())
    }
}

impl ScratchApi for Scratch {
    fn next_token(&self) -> &Tensor {
        &self.next_token
    }

    fn arrival_probe(&self) -> Option<&SharedEvent> {
        Scratch::arrival_probe(self)
    }

    fn resumed_probe(&self) -> Option<&SharedEvent> {
        Scratch::resumed_probe(self)
    }

    fn logits(&self) -> &Tensor {
        &self.logits
    }

    fn begin_request(&self) {
        self.sampler.reset_counts();
    }

    /// The block selection of the last sparse-attention decode step (query
    /// row 0): `null` until a step ran past the dense limit.
    fn debug_json(&self) -> Result<serde_json::Value> {
        let n = self.qsa.n_sel.to_u32()?[0] as usize;
        let k_max = self.qsa.sel.shape()[1];
        let sel = self.qsa.sel.to_u32()?;
        // The score row is valid up to the query's visible block count, which
        // the reader derives from the position; cap the dump for sanity.
        let scores = self.qsa.scores.to_f32()?;
        let dumped = scores.len().min(self.qsa.scores.shape()[1]).min(65536);
        Ok(serde_json::json!({
            "selected_blocks": &sel[..n.min(k_max)],
            "block_scores": &scores[..dumped],
        }))
    }
}
