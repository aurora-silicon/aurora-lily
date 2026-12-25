//! Multi-branch speculative tree drafting and verification for
//! [`Qwen4ExpGraphExec`] (`Qwen4-35B-A3B` / `Qwen3.8-Flash-Next` + DFlash2).
//!
//! Uses DFlash2's shared rank-256 bilinear Markov tree selector
//! (`dflash2_tree_selector_bf16`) to build an optimal `<= 16`-node speculative
//! draft tree and verifies all nodes in a single trunk pass using Qwen4's
//! tree-aware kernels (`src/kernels/qwen4_tree.rs`):
//! - Layer-1 PLE dilated causal conv1d along each node's parent chain.
//! - Fused GDN 4-tap tree conv1d + DFS branch-checkpointed recurrence
//!   (`<= 8` branch slots, leaving live GDN states and conv windows untouched).
//! - Depth-indexed Q/K RoPE (`pos0 + tree_depths[r]`) with tree-masked dense
//!   SDPA and exact long-context QSA sparse attention.
//! - Ascending in-place compaction of KV caches, indexer keys, and DFlash2 aux
//!   taps along the winning path, plus deferred batched GDN + conv-window
//!   commit so exact rollback holds even when generation stops mid-path.

use std::cell::RefCell;
use std::collections::HashMap;

use anyhow::{Context as _, Result, ensure};

use crate::engine::TreeOutcome;
use crate::kernels::dflash2 as df;
use crate::kernels::qsa::INDEXER_D;
use crate::kernels::qwen4_tree::{
    self as qt, QSA_TREE_SPLIT, SDPA_TREE_SPLIT, TREE_MAX_CKPT, TREE_MAX_NODES,
    TreeSchedule,
};
use crate::kernels::sample::samples;
use crate::spec::control::{tree_min_logp_env, tree_usize_env};
use crate::spec::tree::{
    TreeAccept, TreePolicy, VerifyBudget, VerifyTree, accept_greedy_tree,
};

use super::state::{PleScratch, PrefillScratch};
use super::*;

/// Default enable flag for `LILY_QWEN4_TREE` when the environment variable is
/// unset. Kept `false` (opt-in via `LILY_QWEN4_TREE=1`): on `Qwen4-35B-A3B`
/// (256-expert top-8 MoE) measured on `ewb-m5u`, tree verification lifts mean
/// accepted tokens/step across prose, math, and code and wins wall-clock tok/s
/// on structured math/code/deterministic streaks, but each extra tree node
/// activates additional MoE experts, so open-ended prose remains faster with
/// linear verification + hybrid MTP fallback.
const QWEN4_TREE_DEFAULT_ENABLED: bool = false;

/// Default node budget for Qwen4 MoE tree verification when
/// `LILY_QWEN4_TREE_BUDGET` is unset: capped at `GEMV_MAX_ROWS_WIDE` (8) so
/// every trunk pass stays on the fused MoE `r8` + fused HC `m8` + fused HC
/// inject epilogue fast path (`m > 8` doubles MoE dispatches and drops fused
/// HC). Callers may still raise `LILY_QWEN4_TREE_BUDGET` up to 16.
const QWEN4_TREE_DEFAULT_BUDGET: usize = GEMV_MAX_ROWS_WIDE;

/// Default cumulative-probability pruning floor when `LILY_QWEN4_TREE_MIN_PROB`
/// is unset: trims low-probability tail branches so uncertain steps shrink `m`
/// instead of paying full 8-row MoE expert bandwidth for unlikely leaves.
const QWEN4_TREE_DEFAULT_MIN_PROB: f32 = 0.05;

/// Key identifying a `TreeGpuScratch` instance compatible with one
/// `(MetalContext, Qwen4ExpConfig)` geometry.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ScratchKey {
    ctx_ptr: usize,
    gdn_layers: usize,
    gdn_heads: usize,
    conv_c: usize,
    nq: usize,
    head_dim: usize,
    dense_limit: usize,
    qsa_budget: usize,
    qsa_ratio: usize,
    ple_wide: usize,
    ple_kd: usize,
}

struct TreeGpuScratch {
    tree_tokens: Tensor,
    tree_parents: Tensor,
    tree_depths: Tensor,
    tree_masks: Tensor,
    tree_meta: Tensor,
    path_nodes: Tensor,
    path_lut: Tensor,
    gdn_conv_taps: Tensor,
    gdn_dfs_ops: Tensor,
    ple_tap_src: Option<Tensor>,
    gdn_ckpt: Option<Tensor>,
    gdn_deferred_kv: Vec<Tensor>,
    gdn_deferred_gates: Vec<Tensor>,
    gdn_conv_in: Vec<Tensor>,
    ple_conv_in: Option<Tensor>,
    gdn_commit_ptrs: Tensor,
    gdn_conv_commit_ptrs: [Tensor; 2],
    ple_conv_commit_ptrs: [Tensor; 2],
    ptrs_tag: u64,
    attn_partials: Tensor,
    attn_stats: Tensor,
    qsa_extra_blk_keys: Tensor,
}

impl TreeGpuScratch {
    fn key(ctx: &MetalContext, exec: &Qwen4ExpGraphExec) -> ScratchKey {
        let cfg = &exec.cfg;
        let gdn_layers = cfg
            .layer_types
            .iter()
            .filter(|t| matches!(t, LayerType::LinearAttention))
            .count();
        let (ple_wide, ple_kd) =
            cfg.ple.as_ref().map_or((0, 0), |p| (cfg.hc_width(), p.conv_kernel_size));
        ScratchKey {
            ctx_ptr: ctx as *const MetalContext as usize,
            gdn_layers,
            gdn_heads: cfg.linear_num_value_heads,
            conv_c: cfg.gdn_conv_channels(),
            nq: cfg.num_attention_heads,
            head_dim: cfg.head_dim,
            dense_limit: cfg.indexer.dense_limit(),
            qsa_budget: cfg.indexer.budget,
            qsa_ratio: cfg.indexer.compress_ratio,
            ple_wide,
            ple_kd,
        }
    }

    fn new(ctx: &MetalContext, exec: &Qwen4ExpGraphExec) -> Result<Self> {
        let cfg = &exec.cfg;
        let gdn_layers = cfg
            .layer_types
            .iter()
            .filter(|t| matches!(t, LayerType::LinearAttention))
            .count();
        let heads = cfg.linear_num_value_heads;
        let conv_c = cfg.gdn_conv_channels();
        let nq = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let ratio = cfg.indexer.compress_ratio.max(1);
        let sdpa_splits = (cfg.indexer.dense_limit() + TREE_MAX_NODES)
            .div_ceil(SDPA_TREE_SPLIT)
            .max(1);
        let qsa_splits = (cfg.indexer.budget + ratio).div_ceil(QSA_TREE_SPLIT).max(1);
        let splits_cap = sdpa_splits.max(qsa_splits);
        let max_extra_blks = (TREE_MAX_NODES + ratio) / ratio;

        let gdn_ckpt = (gdn_layers > 0)
            .then(|| {
                Tensor::zeros(
                    ctx,
                    &[TREE_MAX_CKPT, heads, GDN_HEAD_DIM, GDN_HEAD_DIM],
                    GDN_STATE_DTYPE,
                )
            })
            .transpose()?;
        let gdn_deferred_kv = (0..gdn_layers)
            .map(|_| {
                Tensor::zeros(
                    ctx,
                    &[TREE_MAX_NODES, 2 * heads, GDN_HEAD_DIM],
                    DType::BF16,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let gdn_deferred_gates = (0..gdn_layers)
            .map(|_| Tensor::zeros(ctx, &[TREE_MAX_NODES, 3, heads], DType::F32))
            .collect::<Result<Vec<_>>>()?;
        let gdn_conv_in = (0..gdn_layers)
            .map(|_| Tensor::zeros(ctx, &[TREE_MAX_NODES, conv_c], DType::BF16))
            .collect::<Result<Vec<_>>>()?;
        let ple_tap_src = cfg
            .ple
            .as_ref()
            .map(|p| {
                Tensor::zeros(
                    ctx,
                    &[TREE_MAX_NODES * p.conv_kernel_size.saturating_sub(1).max(1)],
                    DType::U32,
                )
            })
            .transpose()?;
        let ple_conv_in = cfg
            .ple
            .as_ref()
            .map(|_| Tensor::zeros(ctx, &[TREE_MAX_NODES, cfg.hc_width()], DType::BF16))
            .transpose()?;

        Ok(Self {
            tree_tokens: Tensor::zeros(ctx, &[TREE_MAX_NODES], DType::U32)?,
            tree_parents: Tensor::zeros(ctx, &[TREE_MAX_NODES], DType::U32)?,
            tree_depths: Tensor::zeros(ctx, &[TREE_MAX_NODES], DType::U32)?,
            tree_masks: Tensor::zeros(ctx, &[TREE_MAX_NODES], DType::U32)?,
            tree_meta: Tensor::zeros(ctx, &[2], DType::U32)?,
            path_nodes: Tensor::zeros(ctx, &[TREE_MAX_NODES], DType::U32)?,
            path_lut: Tensor::zeros(
                ctx,
                &[TREE_MAX_NODES * TREE_MAX_NODES],
                DType::U32,
            )?,
            gdn_conv_taps: Tensor::zeros(ctx, &[TREE_MAX_NODES * 3], DType::U32)?,
            gdn_dfs_ops: Tensor::zeros(ctx, &[TREE_MAX_NODES], DType::U32)?,
            ple_tap_src,
            gdn_ckpt,
            gdn_deferred_kv,
            gdn_deferred_gates,
            gdn_conv_in,
            ple_conv_in,
            gdn_commit_ptrs: Tensor::zeros(
                ctx,
                &[(gdn_layers * 6).max(6)],
                DType::U32,
            )?,
            gdn_conv_commit_ptrs: [
                Tensor::zeros(ctx, &[(gdn_layers * 6).max(6)], DType::U32)?,
                Tensor::zeros(ctx, &[(gdn_layers * 6).max(6)], DType::U32)?,
            ],
            ple_conv_commit_ptrs: [
                Tensor::zeros(ctx, &[6], DType::U32)?,
                Tensor::zeros(ctx, &[6], DType::U32)?,
            ],
            ptrs_tag: 0,
            attn_partials: Tensor::zeros(
                ctx,
                &[TREE_MAX_NODES * nq * splits_cap, hd],
                DType::F32,
            )?,
            attn_stats: Tensor::zeros(
                ctx,
                &[TREE_MAX_NODES * nq * splits_cap, 2],
                DType::F32,
            )?,
            qsa_extra_blk_keys: Tensor::zeros(
                ctx,
                &[TREE_MAX_NODES, max_extra_blks, INDEXER_D],
                DType::BF16,
            )?,
        })
    }

    fn populate_commit_ptrs(&mut self, state: &Qwen4ExpGraphState) -> Result<usize> {
        let gdn_count = self.gdn_deferred_kv.len();
        if gdn_count == 0 && state.ple.is_none() {
            return Ok(0);
        }
        let tag_seed = if gdn_count > 0 {
            let (b, o) = self.gdn_deferred_kv[0].binding();
            state.id ^ (b.address() + o as u64).rotate_left(23)
        } else {
            state.id.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        };
        let tag = if tag_seed == 0 { 1 } else { tag_seed };
        if self.ptrs_tag == tag {
            return Ok(gdn_count);
        }
        if gdn_count > 0 {
            let mut gdn_addrs = Vec::with_capacity(gdn_count * 3);
            let mut conv_addrs =
                [Vec::with_capacity(gdn_count * 3), Vec::with_capacity(gdn_count * 3)];
            let mut gi = 0usize;
            for lstate in &state.layers {
                if let LayerState::Gdn { state: st, conv_windows } = lstate {
                    let (sb, so) = st.binding();
                    let (kvb, kvo) = self.gdn_deferred_kv[gi].binding();
                    let (gb, go) = self.gdn_deferred_gates[gi].binding();
                    let (xb, xo) = self.gdn_conv_in[gi].binding();
                    let (w0b, w0o) = conv_windows[0].binding();
                    let (w1b, w1o) = conv_windows[1].binding();
                    let x_addr = xb.address() + xo as u64;
                    let w0_addr = w0b.address() + w0o as u64;
                    let w1_addr = w1b.address() + w1o as u64;
                    gdn_addrs.extend_from_slice(&[
                        sb.address() + so as u64,
                        kvb.address() + kvo as u64,
                        gb.address() + go as u64,
                    ]);
                    // conv_slot == 0: read win[0], write win[1].
                    conv_addrs[0].extend_from_slice(&[w0_addr, x_addr, w1_addr]);
                    // conv_slot == 1: read win[1], write win[0].
                    conv_addrs[1].extend_from_slice(&[w1_addr, x_addr, w0_addr]);
                    gi += 1;
                }
            }
            ensure!(gi == gdn_count, "GDN layer count mismatch in tree commit table");
            self.gdn_commit_ptrs.write_bytes(bytemuck::cast_slice(&gdn_addrs))?;
            self.gdn_conv_commit_ptrs[0]
                .write_bytes(bytemuck::cast_slice(&conv_addrs[0]))?;
            self.gdn_conv_commit_ptrs[1]
                .write_bytes(bytemuck::cast_slice(&conv_addrs[1]))?;
        }
        if let (Some(pst), Some(ple_x)) = (&state.ple, &self.ple_conv_in) {
            let (xb, xo) = ple_x.binding();
            let (w0b, w0o) = pst.conv_windows[0].binding();
            let (w1b, w1o) = pst.conv_windows[1].binding();
            let x_addr = xb.address() + xo as u64;
            let w0_addr = w0b.address() + w0o as u64;
            let w1_addr = w1b.address() + w1o as u64;
            let p0 = [w0_addr, x_addr, w1_addr];
            let p1 = [w1_addr, x_addr, w0_addr];
            self.ple_conv_commit_ptrs[0].write_bytes(bytemuck::cast_slice(&p0))?;
            self.ple_conv_commit_ptrs[1].write_bytes(bytemuck::cast_slice(&p1))?;
        }
        self.ptrs_tag = tag;
        Ok(gdn_count)
    }
}

struct TreeDeferredCommit {
    expected_pos: usize,
    path_nodes: Vec<u32>,
    scratch_key: ScratchKey,
}

struct TreePendingVerify {
    pos_before: usize,
    hist_before: Option<[u32; 2]>,
    path_nodes: Vec<u32>,
    path_input_tokens: Vec<u32>,
    out_tokens: Vec<u32>,
    expected_confirmed: usize,
    queued_tree: bool,
    next_drafts: usize,
    params: SamplingParams,
    step0: usize,
    scratch_key: ScratchKey,
}

#[derive(Default)]
struct TreeSession {
    staged_tree: Option<VerifyTree>,
    pending: Option<TreePendingVerify>,
    deferred: Option<TreeDeferredCommit>,
    resume_after_linear: bool,
}

#[derive(Default)]
struct TreeStore {
    scratches: HashMap<ScratchKey, TreeGpuScratch>,
    sessions: HashMap<u64, TreeSession>,
}

thread_local! {
    static TREE_STORE: RefCell<TreeStore> = RefCell::new(TreeStore::default());
}

fn with_store<R>(f: impl FnOnce(&mut TreeStore) -> R) -> R {
    TREE_STORE.with(|cell| f(&mut cell.borrow_mut()))
}

fn qwen4_tree_policy(max_verify: usize) -> TreePolicy {
    let enabled = match std::env::var("LILY_QWEN4_TREE").ok().as_deref() {
        Some("1") | Some("true") | Some("yes") => true,
        Some("0") | Some("false") | Some("no") => false,
        _ => QWEN4_TREE_DEFAULT_ENABLED,
    };
    TreePolicy {
        enabled,
        budget_override: tree_usize_env("LILY_QWEN4_TREE_BUDGET", 2, max_verify)
            .or_else(|| Some(QWEN4_TREE_DEFAULT_BUDGET.min(max_verify))),
        depth_override: tree_usize_env(
            "LILY_QWEN4_TREE_DEPTH",
            1,
            max_verify.saturating_sub(1),
        ),
        min_logp_override: tree_min_logp_env("LILY_QWEN4_TREE_MIN_PROB")
            .or_else(|| Some(QWEN4_TREE_DEFAULT_MIN_PROB.ln())),
    }
}

impl Qwen4ExpGraphExec {
    fn max_tree_nodes(&self) -> usize {
        (self.verify_max_drafts() + 1).min(TREE_MAX_NODES)
    }

    fn tree_policy(&self) -> TreePolicy {
        qwen4_tree_policy(self.max_tree_nodes().max(2))
    }

    fn tree_budget(&self) -> VerifyBudget {
        VerifyBudget::from_policy(self.max_tree_nodes().max(2), self.tree_policy())
    }

    fn tree_spec_active(
        &self,
        ctx: &MetalContext,
        state: &Qwen4ExpGraphState,
        params: &SamplingParams,
    ) -> bool {
        let cfg = &self.cfg;
        self.tree_policy().enabled
            && state.use_dflash2()
            && self
                .dflash2
                .as_deref()
                .is_some_and(DFlash2Weights::supports_tree_selector)
            && !samples(params)
            && self.loop_sidecar.as_deref().is_none_or(|sc| sc.num_passes <= 1)
            && self.max_tree_nodes() >= 2
            && cfg.linear_conv_kernel_dim == 4
            && cfg.head_dim <= 256
            && cfg.head_dim.is_multiple_of(32)
            && cfg.linear_num_value_heads > 0
            && cfg.linear_num_key_heads > 0
            && cfg.linear_num_value_heads.is_multiple_of(cfg.linear_num_key_heads)
            && ctx.max_workgroup_invocations() >= 512
            && qt::supports_kv_format(self.kv_format).is_ok()
    }

    fn ensure_tree_scratch(&self, ctx: &MetalContext) -> Result<ScratchKey> {
        let key = TreeGpuScratch::key(ctx, self);
        let need_alloc = with_store(|st| !st.scratches.contains_key(&key));
        if need_alloc {
            let sc = TreeGpuScratch::new(ctx, self)?;
            with_store(|st| {
                st.scratches.insert(key, sc);
            });
        }
        Ok(key)
    }

    fn encode_deferred_tree_commit(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &mut Qwen4ExpGraphState,
        ts: &mut TreeGpuScratch,
        path_nodes: &[u32],
    ) -> Result<()> {
        let keep_len = path_nodes.len();
        if keep_len == 0 {
            return Ok(());
        }
        ts.path_nodes
            .view(0, &[keep_len])?
            .write_bytes(bytemuck::cast_slice(path_nodes))?;
        let gdn_count = ts.populate_commit_ptrs(state)?;
        let slot = state.conv_slot;
        if gdn_count > 0 {
            qt::gdn_tree_commit_batched(
                ctx,
                pass,
                &ts.gdn_commit_ptrs,
                &ts.path_nodes,
                gdn_count,
                self.cfg.linear_num_value_heads,
                keep_len,
            )?;
            qt::conv_window_tree_commit_batched(
                ctx,
                pass,
                &ts.gdn_conv_commit_ptrs[slot],
                &ts.path_nodes,
                gdn_count,
                self.cfg.gdn_conv_channels(),
                self.cfg.linear_conv_kernel_dim.saturating_sub(1),
                keep_len,
            )?;
        }
        if let Some(ple_cfg) = &self.cfg.ple {
            qt::conv_window_tree_commit_batched(
                ctx,
                pass,
                &ts.ple_conv_commit_ptrs[slot],
                &ts.path_nodes,
                1,
                self.cfg.hc_width(),
                ple_cfg.conv_state_len(),
                keep_len,
            )?;
        }
        state.conv_slot = 1 - slot;
        Ok(())
    }

    fn flush_tree_deferred_into_pass(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &mut Qwen4ExpGraphState,
        key: ScratchKey,
    ) -> Result<bool> {
        let def = with_store(|st| {
            let sess = st.sessions.get_mut(&state.id)?;
            sess.deferred.take()
        });
        let Some(def) = def else {
            return Ok(false);
        };
        if def.expected_pos != state.pos {
            return Ok(false);
        }
        let commit_key = def.scratch_key;
        ensure!(commit_key == key, "tree deferred commit scratch key mismatch");
        with_store(|st| {
            let ts = st.scratches.get_mut(&commit_key).ok_or_else(|| {
                anyhow::anyhow!("missing tree GPU scratch for commit")
            })?;
            self.encode_deferred_tree_commit(ctx, pass, state, ts, &def.path_nodes)
        })?;
        Ok(true)
    }

    /// Flushes any pending deferred tree GDN + conv-window commit synchronously
    /// into `state`'s live buffers.
    pub(crate) fn flush_tree_deferred_gdn(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
    ) -> Result<()> {
        let def = with_store(|st| {
            st.sessions.get_mut(&state.id).and_then(|s| s.deferred.take())
        });
        let Some(def) = def else {
            return Ok(());
        };
        if def.expected_pos != state.pos {
            return Ok(());
        }
        let pass = ctx.begin_concurrent()?;
        pass.set_label("qwen4exp tree_gdn_flush");
        pass.set_short();
        with_store(|st| {
            let ts = st
                .scratches
                .get_mut(&def.scratch_key)
                .ok_or_else(|| anyhow::anyhow!("missing tree GPU scratch for flush"))?;
            self.encode_deferred_tree_commit(ctx, &pass, state, ts, &def.path_nodes)
        })?;
        pass.commit()?.wait()
    }

    /// Called right before linear `verify` (e.g. when `ContextCopy` takes over
    /// a step): flushes any deferred tree GDN state and remembers to resume
    /// tree drafting once the linear step completes.
    pub(crate) fn flush_tree_before_linear(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
    ) -> Result<()> {
        self.flush_tree_deferred_gdn(ctx, state)?;
        with_store(|st| {
            if let Some(sess) = st.sessions.get_mut(&state.id)
                && sess.staged_tree.take().is_some()
            {
                sess.resume_after_linear = true;
            }
        });
        Ok(())
    }

    /// Returns true if `state` has an active tree verification or a post-copy
    /// tree resumption pending for `finish_speculation`.
    pub(crate) fn has_pending_tree_spec(&self, state: &Qwen4ExpGraphState) -> bool {
        with_store(|st| {
            st.sessions
                .get(&state.id)
                .is_some_and(|s| s.pending.is_some() || s.resume_after_linear)
        })
    }

    /// Stages a multi-branch DFlash2 draft tree from `first` and returns its
    /// primary chain for `ContextCopy` merging, falling back to `draft_initial`
    /// when tree speculation is disabled or ineligible.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_initial_tree(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        batch: &mut Qwen4ExpGraphBatchScratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        with_store(|st| {
            if let Some(sess) = st.sessions.get_mut(&state.id) {
                sess.staged_tree = None;
                sess.resume_after_linear = false;
                if state.pos == 0 {
                    sess.deferred = None;
                    sess.pending = None;
                }
            }
        });
        if drafts == 0 || !self.tree_spec_active(ctx, state, params) {
            return self.draft_initial(ctx, state, batch, first, drafts, params, step0);
        }
        let df = match self.dflash2.as_ref() {
            Some(df) => df,
            None => {
                return self
                    .draft_initial(ctx, state, batch, first, drafts, params, step0);
            }
        };
        let room = self.context_cap.saturating_sub(state.pos + 1);
        let tp = self.tree_budget().params_for(state.pos, room, df.config.max_drafts());
        if tp.budget < 2 || tp.max_depth < 1 {
            return self.draft_initial(ctx, state, batch, first, drafts, params, step0);
        }
        ensure!(
            (first as usize) < self.cfg.vocab_size,
            "invalid Qwen4 tree anchor {first}"
        );
        ensure!(state.pos > 0, "draft_initial_tree before any token was fed");
        ensure!(
            state.spec.is_none(),
            "draft_initial_tree during a pending speculative step"
        );
        state.draft_vocab.note(state.pos, &[first]);
        state.last_draft_dflash2 = true;
        if let Some(h) = &state.hybrid {
            h.set_mtp_valid(false);
        }

        let s = &mut batch.scratch;
        state.ensure_capacity(ctx, state.pos + tp.budget + self.verify_max_drafts())?;
        s.ensure_prefill(ctx, self, tp.budget)?;
        let key = self.ensure_tree_scratch(ctx)?;

        let pass = ctx.begin_concurrent()?;
        pass.set_label("qwen4exp dflash2_tree_initial");
        pass.set_short();
        with_store(|st| {
            let ts = st
                .scratches
                .get(&key)
                .ok_or_else(|| anyhow::anyhow!("missing tree GPU scratch"))?;
            self.encode_assistant_tree_into(
                ctx,
                &pass,
                state,
                s,
                ts,
                state.pos,
                first,
                tp.budget,
                tp.max_depth,
                tp.min_logp,
            )
        })?;
        s.sync.signal_done(&pass)?;
        pass.end()?.commit()?.wait()?;
        self.collect_tree(state.id, key)
    }

    /// Verifies the staged multi-branch draft tree in one Qwen4 trunk pass,
    /// compacts the winning path's KV / indexer / DFlash2 aux state, and
    /// overlaps the next tree draft in the returned [`PendingPass`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_tree<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut Qwen4ExpGraphState,
        batch: &mut Qwen4ExpGraphBatchScratch,
        pending: u32,
        _drafts: &[u32],
        params: &SamplingParams,
        step0: usize,
        next_drafts: usize,
    ) -> Result<Option<(TreeOutcome, PendingPass<'a>)>> {
        let tree = with_store(|st| {
            st.sessions.get_mut(&state.id).and_then(|s| s.staged_tree.take())
        });
        let Some(tree) = tree else {
            return Ok(None);
        };
        if samples(params)
            || state.spec.is_some()
            || !self.tree_spec_active(ctx, state, params)
            || !tree.validate_for_verify(pending, state.pos, self.context_cap)
            || tree.len() > self.max_tree_nodes()
        {
            return Ok(None);
        }

        let m = tree.len();
        let pos0 = state.pos;
        let hist_before = state.ple.as_ref().map(|p| p.hist);
        let sched = TreeSchedule::build(&tree)?;
        let key = self.ensure_tree_scratch(ctx)?;

        let core = &batch.core;
        let s = &mut batch.scratch;
        state.ensure_capacity(ctx, pos0 + m + self.verify_max_drafts())?;
        s.ensure_prefill(ctx, self, m)?;
        let s = &*s;
        let capacity = s.prefill.as_ref().expect("prefill scratch just ensured");
        let ps = capacity.rows(m)?.for_verify(s)?;

        // Stage tree schedules + tokens on GPU and PLE n-grams along tree parent chains.
        let tree_tokens_host = tree.tokens();
        let ple_w = self.layers.iter().find_map(|l| l.ple.as_deref());
        if let (Some(w), Some(p), Some(pst)) = (ple_w, &ps.ple, &state.ple) {
            let hists = TreeSchedule::ple_node_hists(&tree, pst.hist);
            self.stage_tree_ngram_rows(w, p, &tree_tokens_host, &hists)?;
        }
        if let Some(paged) = &self.embed_paged {
            paged.fill(&tree_tokens_host, &ps.x)?;
        }
        let ple_taps_host = self
            .cfg
            .ple
            .as_ref()
            .map(|p| sched.ple_tap_sources(p.conv_kernel_size, p.ngram_size))
            .transpose()?;
        with_store(|st| -> Result<()> {
            let ts = st
                .scratches
                .get(&key)
                .ok_or_else(|| anyhow::anyhow!("missing tree GPU scratch"))?;
            ts.tree_tokens
                .view(0, &[m])?
                .write_bytes(bytemuck::cast_slice(&tree_tokens_host))?;
            ts.tree_depths
                .view(0, &[TREE_MAX_NODES])?
                .write_bytes(bytemuck::cast_slice(&sched.depths))?;
            ts.tree_masks
                .view(0, &[TREE_MAX_NODES])?
                .write_bytes(bytemuck::cast_slice(&sched.masks))?;
            ts.path_lut.write_bytes(bytemuck::cast_slice(&sched.path_lut))?;
            ts.gdn_conv_taps.write_bytes(bytemuck::cast_slice(&sched.gdn_conv_taps))?;
            ts.gdn_dfs_ops.write_bytes(bytemuck::cast_slice(&sched.gdn_dfs_ops))?;
            if let (Some(taps), Some(dst)) = (&ple_taps_host, &ts.ple_tap_src) {
                dst.view(0, &[taps.len()])?.write_bytes(bytemuck::cast_slice(taps))?;
            }
            Ok(())
        })?;

        // Pass 1: flush any pending deferred GDN commit, run tree forward, sample draws.
        let p1 = ctx.begin_concurrent()?;
        p1.set_label("qwen4exp verify_tree");
        p1.set_short();
        let mut flushed_gdn = false;
        if let Some(def) = state.deferred_gdn.take() {
            let sp =
                s.spec.as_ref().filter(|sp| !sp.deferred_kv.is_empty()).ok_or_else(
                    || {
                        anyhow::anyhow!(
                            "deferred GDN state pending without deferred scratch"
                        )
                    },
                )?;
            self.encode_deferred_gdn_commit(ctx, &p1, state, sp, def.m, def.keep)?;
            flushed_gdn = true;
        }
        if self.flush_tree_deferred_into_pass(ctx, &p1, state, key)? {
            flushed_gdn = true;
        }
        if flushed_gdn {
            p1.level_barrier(&[])?;
        }

        with_store(|st| {
            let ts = st
                .scratches
                .get(&key)
                .ok_or_else(|| anyhow::anyhow!("missing tree GPU scratch"))?;
            self.forward_tree(ctx, &p1, state, s, core, &ps, ts, &sched, params, step0)
        })?;
        s.sync.signal_done(&p1)?;
        p1.end()?.commit()?.wait()?;

        let sp = s.spec.as_ref().ok_or_else(|| anyhow::anyhow!("no spec scratch"))?;
        let draws = sp.verify_tokens.view(0, &[m])?.to_u32()?;
        let accept: TreeAccept = accept_greedy_tree(&tree, &draws)?;
        let keep_len = accept.path_nodes.len();
        let confirmed = accept.confirmed;
        let bonus = accept.bonus;
        let new_pos = pos0 + keep_len;
        let path_input_tokens: Vec<u32> =
            accept.path_nodes.iter().map(|&n| tree.rows[n as usize].token).collect();

        // Pass 2 (overlapped): compact KV/idx/aux, materialize DFlash2 ctx, draft next tree.
        let p2 = ctx.begin_concurrent()?;
        p2.set_label("qwen4exp tree_compact_and_draft");
        p2.set_short();
        let mut queued_tree = false;
        with_store(|st| -> Result<()> {
            let ts = st
                .scratches
                .get(&key)
                .ok_or_else(|| anyhow::anyhow!("missing tree GPU scratch"))?;
            self.compact_tree_state(ctx, &p2, state, s, ts, pos0, &accept.path_nodes)?;
            let room = self.context_cap.saturating_sub(new_pos + 1);
            if next_drafts > 0
                && room >= 1
                && (bonus as usize) < self.cfg.vocab_size
                && let Some(df) = &self.dflash2
            {
                let tp = self.tree_budget().params_for(
                    new_pos,
                    room,
                    df.config.max_drafts(),
                );
                if tp.budget >= 2 && tp.max_depth >= 1 {
                    self.encode_assistant_tree_into(
                        ctx,
                        &p2,
                        state,
                        s,
                        ts,
                        new_pos,
                        bonus,
                        tp.budget,
                        tp.max_depth,
                        tp.min_logp,
                    )?;
                    queued_tree = true;
                }
            }
            Ok(())
        })?;
        s.sync.signal_done(&p2)?;
        let done = p2.end()?.commit()?;

        state.pos = new_pos;
        state.last_verified_dflash2 = true;
        state.last_draft_dflash2 = true;
        if let Some(h) = &state.hybrid {
            h.set_mtp_valid(false);
        }

        let out_tokens = accept.out_tokens.clone();
        let path_nodes = accept.path_nodes.clone();
        let outcome = accept.into_outcome(m);
        with_store(|st| {
            let sess = st.sessions.entry(state.id).or_default();
            sess.pending = Some(TreePendingVerify {
                pos_before: pos0,
                hist_before,
                path_nodes,
                path_input_tokens,
                out_tokens,
                expected_confirmed: confirmed,
                queued_tree,
                next_drafts,
                params: *params,
                step0,
                scratch_key: key,
            });
        });

        Ok(Some((outcome, done)))
    }

    /// Completes a pending tree verification (or resumes tree drafting after a
    /// `ContextCopy` linear step).
    pub(crate) fn finish_tree_speculation(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        batch: &mut Qwen4ExpGraphBatchScratch,
        accepted: usize,
        propose: bool,
        draft: PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        let pending = with_store(|st| {
            st.sessions.get_mut(&state.id).and_then(|s| s.pending.take())
        });
        let Some(pending) = pending else {
            // Post-ContextCopy linear step: let linear finish_speculation
            // complete cleanly, then resume tree drafting on the accepted token.
            let resume = with_store(|st| {
                st.sessions
                    .get_mut(&state.id)
                    .map(|s| std::mem::take(&mut s.resume_after_linear))
                    .unwrap_or(false)
            });
            if resume
                && propose
                && let Some(sp_lin) = state.spec.as_ref()
            {
                let anchor = sp_lin.sampled.get(accepted).copied();
                let next_k = sp_lin.chain;
                let step = sp_lin.pos_before + accepted + 1;
                let _ =
                    self.finish_speculation(ctx, state, batch, accepted, false, draft)?;
                if let Some(tok) = anchor
                    && next_k > 0
                {
                    return self.draft_initial_tree(
                        ctx,
                        state,
                        batch,
                        tok,
                        next_k,
                        &SamplingParams::greedy(),
                        step,
                    );
                }
                return Ok(Vec::new());
            }
            return self
                .finish_speculation(ctx, state, batch, accepted, propose, draft);
        };

        draft.wait()?;
        ensure!(
            accepted <= pending.expected_confirmed,
            "tree finish accepted {accepted} > confirmed {}",
            pending.expected_confirmed
        );
        let final_keep = accepted + 1;
        let final_pos = pending.pos_before + final_keep;
        state.pos = final_pos;
        state
            .draft_vocab
            .note(pending.pos_before + 1, &pending.out_tokens[..=accepted]);
        if let (Some(pst), Some(before)) = (&mut state.ple, pending.hist_before) {
            pst.hist =
                NgramHasher::advance(before, &pending.path_input_tokens[..=accepted]);
        }

        let commit_path = pending.path_nodes[..final_keep].to_vec();
        if !propose {
            // Generation ended, hit a stop/length/thinking hook, or is about to
            // checkpoint: materialize GDN + conv windows synchronously now.
            let pass = ctx.begin_concurrent()?;
            pass.set_label("qwen4exp tree_gdn_commit_stop");
            pass.set_short();
            with_store(|st| {
                let ts = st
                    .scratches
                    .get_mut(&pending.scratch_key)
                    .ok_or_else(|| anyhow::anyhow!("missing tree GPU scratch"))?;
                self.encode_deferred_tree_commit(ctx, &pass, state, ts, &commit_path)
            })?;
            batch.scratch.sync.signal_done(&pass)?;
            pass.end()?.commit()?.wait()?;
            with_store(|st| {
                if let Some(sess) = st.sessions.get_mut(&state.id) {
                    sess.staged_tree = None;
                    sess.deferred = None;
                }
            });
            return Ok(Vec::new());
        }

        // Continuing speculation: defer the GDN + conv-window commit into the
        // start of the next verify pass (zero extra submit on the hot path!).
        with_store(|st| {
            let sess = st.sessions.entry(state.id).or_default();
            sess.deferred = Some(TreeDeferredCommit {
                expected_pos: final_pos,
                path_nodes: commit_path,
                scratch_key: pending.scratch_key,
            });
        });

        if accepted == pending.expected_confirmed && pending.queued_tree {
            return self.collect_tree(state.id, pending.scratch_key);
        }

        // Rare mid-path truncation while continuing: re-materialize DFlash2
        // context for the truncated prefix (`aux_verify` already compacted)
        // and re-draft a fresh tree from `out_tokens[accepted]`.
        if let (Some(df), Some(dst), Some(dsc)) =
            (&self.dflash2, &state.dflash2, &batch.scratch.dflash2)
        {
            let pass = ctx.begin_concurrent()?;
            pass.set_label("qwen4exp tree_rematerialize");
            pass.set_short();
            df.materialize_ctx(
                ctx,
                &pass,
                dst,
                dsc,
                &dsc.aux_verify,
                final_keep,
                Arg::Const(final_keep),
                pending.pos_before,
                0,
                &batch.scratch.dequant,
            )?;
            batch.scratch.sync.signal_done(&pass)?;
            pass.end()?.commit()?.wait()?;
        }
        self.draft_initial_tree(
            ctx,
            state,
            batch,
            pending.out_tokens[accepted],
            pending.next_drafts,
            &pending.params,
            pending.step0 + final_keep,
        )
    }

    // --- internal tree forward, compaction, and assistant drafting ---------

    fn collect_tree(&self, state_id: u64, key: ScratchKey) -> Result<Vec<u32>> {
        let max_nodes = self.max_tree_nodes();
        let pair = with_store(|st| -> Result<Option<(Vec<u32>, Vec<u32>)>> {
            let ts = st
                .scratches
                .get(&key)
                .ok_or_else(|| anyhow::anyhow!("missing tree GPU scratch"))?;
            let meta = ts.tree_meta.view(0, &[2])?.to_u32()?;
            let tree_len = (meta[0] as usize).min(max_nodes);
            if tree_len < 2 {
                return Ok(None);
            }
            let tokens = ts.tree_tokens.view(0, &[tree_len])?.to_u32()?;
            let parents = ts.tree_parents.view(0, &[tree_len])?.to_u32()?;
            Ok(Some((tokens, parents)))
        })?;
        let Some((tokens, parents)) = pair else {
            with_store(|st| {
                if let Some(sess) = st.sessions.get_mut(&state_id) {
                    sess.staged_tree = None;
                }
            });
            return Ok(Vec::new());
        };
        let tree = VerifyTree::from_tokens_parents(tokens, parents)?;
        let primary = tree.primary_chain();
        with_store(|st| {
            st.sessions.entry(state_id).or_default().staged_tree = Some(tree);
        });
        Ok(primary)
    }

    fn stage_tree_ngram_rows(
        &self,
        w: &PleW,
        p: &PleScratch,
        tokens: &[u32],
        hists: &[[u32; 2]],
    ) -> Result<()> {
        let hasher = self.hasher.as_ref().expect("PLE weights without hasher");
        let mut ids = Vec::with_capacity(tokens.len() * hasher.heads());
        for (&token, &hist) in tokens.iter().zip(hists) {
            hasher.ids(&[token], hist, &mut ids);
        }
        match &w.table {
            NgramTable::Resident(_) => p.ids.write_bytes(bytemuck::cast_slice(&ids)),
            NgramTable::Paged(table) => {
                let stage = p.stage.as_ref().expect("paged table without staging");
                stage.fill(table, &ids)
            }
        }
    }

    fn gather_tree_ngram(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &PleW,
        p: &PleScratch,
        rows: usize,
    ) -> Result<()> {
        let heads = self.cfg.ple.as_ref().expect("PLE config").ngram_heads();
        match &w.table {
            NgramTable::Resident(table) => {
                ple::ple_gather_quant(ctx, pass, table, &p.ids, heads, &p.emb)
            }
            NgramTable::Paged(_) => {
                let stage = p.stage.as_ref().expect("paged table without staging");
                if stage.is_gguf() {
                    let q = stage.as_qweight(rows * heads)?;
                    dequant_bf16(ctx, pass, &q, &p.emb)
                } else {
                    let staged = stage.as_table(rows * heads)?;
                    ple::ple_gather_quant(ctx, pass, &staged, &p.ids, heads, &p.emb)
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn tree_project_branch_out(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        x: &Tensor,
        w: &LinearWeights,
        branch_out: &Tensor,
        dequant: &Tensor,
        m: usize,
        hc_inject: Option<HcInjectTarget<'_>>,
    ) -> Result<bool> {
        if let Some(hc) = hc_inject
            && !w.has_lora()
        {
            if let Some(g) = w.gguf()
                && g.parts.len() == 1
                && crate::kernels::qwen_gguf::gemv_q8_0_hc_inject_supported(
                    ctx,
                    &g.parts[0],
                    x,
                    m,
                    hc.g,
                )
            {
                crate::kernels::qwen_gguf::gemv_q8_0_hc_inject(
                    ctx,
                    pass,
                    x,
                    &g.parts[0],
                    hc,
                    m,
                )?;
                return Ok(true);
            }
            if !self.hc_unfused
                && let Ok(aw) = w.affine()
                && skinny::gemm_skinny_cmat_hc_inject_supported(ctx, aw, x, m, hc.g)
            {
                skinny::gemm_skinny_cmat_hc_inject(
                    ctx, pass, x, aw, hc.hyper, hc.inj, m, hc.g,
                )?;
                return Ok(true);
            }
            if !self.hc_unfused
                && let Ok(aw) = w.affine()
                && skinny::gemm_skinny_quant_hc_inject_supported(aw, x, m, hc.g)
            {
                skinny::gemm_skinny_quant_hc_inject(
                    ctx, pass, x, aw, hc.hyper, hc.inj, m, hc.g,
                )?;
                return Ok(true);
            }
        }
        project_mat(ctx, pass, x, w, branch_out, dequant)?;
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn ple_tree(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &PleW,
        p: &PleScratch,
        win_in: &Tensor,
        hyper: &Tensor,
        dequant: &Tensor,
        m: usize,
        ts: &TreeGpuScratch,
    ) -> Result<()> {
        let ple_cfg = self.cfg.ple.as_ref().expect("PLE weights without PLE config");
        let (h, g, eps) =
            (self.cfg.hidden_size, self.cfg.hc_count, self.cfg.rms_norm_eps);
        self.gather_tree_ngram(ctx, pass, w, p, m)?;
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            hyper,
            &w.norm_query,
            &p.query_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.emb, &p.query_n])?;
        project_mat(ctx, pass, &p.emb, &w.key_proj, &p.key, dequant)?;
        project_mat(ctx, pass, &p.emb, &w.value_proj, &p.value, dequant)?;
        pass.level_barrier(&[&p.key, &p.value])?;
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            &p.key,
            &w.norm_key,
            &p.key_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.key_n])?;
        ple::ple_gate_value_bf16(
            ctx, pass, &p.key_n, &p.query_n, &p.value, &p.gated, h, g,
        )?;
        pass.level_barrier(&[&p.gated])?;
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            &p.gated,
            &w.norm_conv,
            &p.gated_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.gated_n])?;
        let ple_conv_in = ts
            .ple_conv_in
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing tree PLE conv_in scratch"))?;
        let tap_src = ts
            .ple_tap_src
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing tree PLE tap_src scratch"))?;
        copy_words(ctx, pass, &p.gated_n, &prefix_rows(ple_conv_in, m)?)?;
        qt::ple_conv1d_tree_bf16(
            ctx,
            pass,
            win_in,
            &p.gated_n,
            &w.conv_w,
            &p.gated,
            hyper,
            tap_src,
            ple_cfg.ngram_size,
        )?;
        pass.level_barrier(&[hyper])
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_tree(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &Qwen4ExpGraphState,
        s: &Qwen4ExpGraphScratch,
        core: &UnifiedScratch,
        ps: &PrefillScratch,
        ts: &TreeGpuScratch,
        sched: &TreeSchedule,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let m = sched.m;
        let pos0 = state.pos;
        let conv_slot = state.conv_slot;
        let dsc = s.dflash2.as_ref();
        let tree_tokens_view = ts.tree_tokens.view(0, &[m])?;

        if self.embed_paged.is_none() {
            embed_rows(ctx, pass, &self.embed_tokens, &tree_tokens_view, &ps.x)?;
        }
        pass.level_barrier(&[&ps.x])?;
        hc_broadcast_bf16(ctx, pass, &ps.x, &ps.hyper, h, g)?;
        pass.level_barrier(&[&ps.hyper])?;

        let fuse_epilogue = m <= GEMV_MAX_ROWS_WIDE;
        let mut pending_inject = false;
        let mut gdn_index = 0usize;
        let num_layers = self.layers.len();
        let idx = &cfg.indexer;
        let (nq, hd) = (cfg.num_attention_heads, cfg.head_dim);
        let rot = cfg.rotary_dim();
        let theta = cfg.rope_parameters.rope_theta;
        let eps = cfg.rms_norm_eps;

        for (li, (layer, lstate)) in self.layers.iter().zip(&state.layers).enumerate() {
            if let (Some(w), Some(p), Some(pst)) = (&layer.ple, &ps.ple, &state.ple) {
                if pending_inject {
                    hc_inject_bf16(
                        ctx,
                        pass,
                        &ps.hyper,
                        &ps.branch_out,
                        &ps.hc.inj,
                        h,
                        g,
                    )?;
                    pass.level_barrier(&[&ps.hyper])?;
                    pending_inject = false;
                }
                self.ple_tree(
                    ctx,
                    pass,
                    w,
                    p,
                    &pst.conv_windows[conv_slot],
                    &ps.hyper,
                    &s.dequant,
                    m,
                    ts,
                )?;
            }

            let prev = if pending_inject { Some(&ps.branch_out) } else { None };
            self.hc_read_rows_with_inject(
                ctx,
                pass,
                &layer.attn_hc,
                &ps.hyper,
                &ps.hc,
                m,
                &s.dequant,
                prev,
                true,
            )?;
            if let (Some(df), Some(dsc)) = (&self.dflash2, dsc)
                && let Some(tap) = df.config.tap_index_at_layer_entry(li)
            {
                pack_aux_bf16(
                    ctx,
                    pass,
                    &ps.hc.mixed,
                    &dsc.aux_verify,
                    h,
                    df.config.target_layer_ids.len(),
                    tap,
                    0,
                    m,
                )?;
            }

            let mixer_hc = fuse_epilogue.then_some(HcInjectTarget {
                hyper: &ps.hyper,
                inj: &ps.hc.inj,
                g,
            });
            let mixer_injected = match (&layer.mixer, lstate) {
                (MixerW::Gdn(w), LayerState::Gdn { state: gs, conv_windows }) => {
                    let gi = gdn_index;
                    gdn_index += 1;
                    project_stack_or_slices(
                        ctx,
                        pass,
                        &ps.hc.mixed,
                        &w.in_proj,
                        &ps.stack,
                        [
                            (&w.in_proj_qkv, &ps.qkv),
                            (&w.in_proj_z, &ps.z),
                            (&w.in_proj_a, &ps.a),
                            (&w.in_proj_b, &ps.b),
                        ],
                        &s.dequant,
                    )?;
                    pass.level_barrier(&[&ps.qkv, &ps.z, &ps.a, &ps.b])?;
                    let ckpt = ts
                        .gdn_ckpt
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("missing tree GDN ckpt"))?;
                    qt::gdn_tree_verify_fused(
                        ctx,
                        pass,
                        &ps.qkv,
                        &conv_windows[conv_slot],
                        &w.conv_w,
                        &ps.a,
                        &ps.b,
                        &w.a_log,
                        &w.dt_bias,
                        gs,
                        &ps.z,
                        &w.norm_w,
                        &ps.gdn_gated,
                        ckpt,
                        &ts.gdn_deferred_kv[gi],
                        &ts.gdn_deferred_gates[gi],
                        &ts.gdn_conv_in[gi],
                        &ts.gdn_conv_taps,
                        &ts.gdn_dfs_ops,
                        self.gdn_scale,
                        cfg.linear_num_key_heads,
                        eps,
                        self.gdn_gate,
                    )?;
                    pass.level_barrier(&[&ps.gdn_gated])?;
                    self.tree_project_branch_out(
                        ctx,
                        pass,
                        &ps.gdn_gated,
                        &w.out_proj,
                        &ps.branch_out,
                        &s.dequant,
                        m,
                        mixer_hc,
                    )?
                }
                (
                    MixerW::Attn(w),
                    LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
                ) => {
                    let grouped = gguf_project_sets(
                        ctx,
                        pass,
                        &ps.hc.mixed,
                        &[
                            (&w.q_proj, &ps.qg),
                            (&w.k_proj, &ps.k_new),
                            (&w.v_proj, &ps.v_new),
                            (&w.indexer.qk_proj, &ps.idx_qk),
                        ],
                    )?;
                    if !grouped {
                        project_stack_or_slices(
                            ctx,
                            pass,
                            &ps.hc.mixed,
                            &w.qkv_proj,
                            &ps.stack,
                            [
                                (&w.q_proj, &ps.qg),
                                (&w.k_proj, &ps.k_new),
                                (&w.v_proj, &ps.v_new),
                            ],
                            &s.dequant,
                        )?;
                        project_mat(
                            ctx,
                            pass,
                            &ps.hc.mixed,
                            &w.indexer.qk_proj,
                            &ps.idx_qk,
                            &s.dequant,
                        )?;
                    }
                    pass.level_barrier(&[&ps.qg, &ps.k_new, &ps.v_new, &ps.idx_qk])?;
                    qt::attn_tree_prep(
                        ctx,
                        pass,
                        &ps.qg,
                        &w.q_norm,
                        &ps.q,
                        &ps.gate,
                        &ps.k_new,
                        &w.k_norm,
                        k_cache,
                        &ps.v_new,
                        v_cache,
                        &ps.idx_qk,
                        &w.indexer.q_norm,
                        &ps.idx_q,
                        idx_keys,
                        &ts.tree_depths,
                        nq,
                        idx.n_heads,
                        rot,
                        pos0,
                        m,
                        theta,
                        eps,
                        state.rope_delta,
                    )?;
                    pass.level_barrier(&[
                        &ps.q,
                        &ps.gate,
                        &k_cache.values,
                        &v_cache.values,
                        &ps.idx_q,
                        idx_keys,
                    ])?;
                    if pos0 + sched.max_depth < idx.dense_limit() {
                        qt::sdpa_tree_gated(
                            ctx,
                            pass,
                            &ps.q,
                            k_cache,
                            v_cache,
                            &ps.gate,
                            &ps.attn_gated,
                            &ts.attn_partials,
                            &ts.attn_stats,
                            &ts.tree_masks,
                            pos0,
                            m,
                            nq,
                            self.attn_scale,
                        )?;
                    } else {
                        let q_view = ps.q.view(0, &[m, nq, hd])?;
                        qt::qsa_tree_attention_gated(
                            ctx,
                            pass,
                            &q_view,
                            k_cache,
                            v_cache,
                            &ps.idx_q,
                            idx_keys,
                            &w.indexer.k_norm,
                            blk_keys,
                            &ts.qsa_extra_blk_keys,
                            &ps.qsa.scores,
                            &ps.qsa.sel,
                            &ps.qsa.n_sel,
                            &ps.gate,
                            &ps.attn_gated,
                            &ts.attn_partials,
                            &ts.attn_stats,
                            &ts.tree_depths,
                            &ts.path_lut,
                            pos0,
                            sched.max_depth,
                            m,
                            nq,
                            idx.n_heads,
                            idx.compress_ratio,
                            idx.block_topk(),
                            rot,
                            theta,
                            eps,
                            state.rope_delta,
                            self.attn_scale,
                        )?;
                    }
                    pass.level_barrier(&[&ps.attn_gated])?;
                    self.tree_project_branch_out(
                        ctx,
                        pass,
                        &ps.attn_gated,
                        &w.o_proj,
                        &ps.branch_out,
                        &s.dequant,
                        m,
                        mixer_hc,
                    )?
                }
                _ => bail!("layer/state kind mismatch at layer {li}"),
            };

            if mixer_injected {
                pass.level_barrier(&[&ps.hyper])?;
                self.hc_read_rows_with_inject(
                    ctx,
                    pass,
                    &layer.mlp_hc,
                    &ps.hyper,
                    &ps.hc,
                    m,
                    &s.dequant,
                    None,
                    true,
                )?;
            } else {
                pass.level_barrier(&[&ps.branch_out])?;
                self.hc_read_rows_with_inject(
                    ctx,
                    pass,
                    &layer.mlp_hc,
                    &ps.hyper,
                    &ps.hc,
                    m,
                    &s.dequant,
                    Some(&ps.branch_out),
                    true,
                )?;
            }

            let moe_hc = fuse_epilogue.then_some(HcInjectTarget {
                hyper: &ps.hyper,
                inj: &ps.hc.inj,
                g,
            });
            let moe_injected = prefill_moe(
                ctx,
                pass,
                &moe_dims(cfg),
                &layer.ffn,
                &PrefillMoeIo {
                    x: &ps.hc.mixed,
                    out: &ps.branch_out,
                    stack: &ps.stack,
                    mlp_gate: &ps.mlp_gate,
                    mlp_up: &ps.mlp_up,
                    mlp_act: &ps.mlp_act,
                    dequant: &s.dequant,
                    hc_inject: moe_hc,
                },
                &ps.moe,
            )?;
            let hc_mean_tap = dsc.and_then(|d| {
                self.dflash2.as_ref().and_then(|df| {
                    df.config.tap_index_at_layer_exit(li).map(|tap| (df, d, tap))
                })
            });
            if moe_injected {
                pass.level_barrier(&[&ps.hyper])?;
                if let Some((df, d, tap)) = hc_mean_tap {
                    pack_aux_hc_mean_bf16(
                        ctx,
                        pass,
                        &ps.hyper,
                        &d.aux_verify,
                        h,
                        g,
                        df.config.target_layer_ids.len(),
                        tap,
                        0,
                        m,
                    )?;
                    pass.level_barrier(&[&d.aux_verify])?;
                }
                pending_inject = false;
            } else {
                pass.level_barrier(&[&ps.branch_out])?;
                let defer = li + 1 < num_layers
                    && self.layers[li + 1].ple.is_none()
                    && hc_mean_tap.is_none();
                if !defer {
                    hc_inject_bf16(
                        ctx,
                        pass,
                        &ps.hyper,
                        &ps.branch_out,
                        &ps.hc.inj,
                        h,
                        g,
                    )?;
                    pass.level_barrier(&[&ps.hyper])?;
                    if let Some((df, d, tap)) = hc_mean_tap {
                        pack_aux_hc_mean_bf16(
                            ctx,
                            pass,
                            &ps.hyper,
                            &d.aux_verify,
                            h,
                            g,
                            df.config.target_layer_ids.len(),
                            tap,
                            0,
                            m,
                        )?;
                        pass.level_barrier(&[&d.aux_verify])?;
                    }
                }
                pending_inject = defer;
            }
        }

        if pending_inject {
            hc_inject_bf16(ctx, pass, &ps.hyper, &ps.branch_out, &ps.hc.inj, h, g)?;
            pass.level_barrier(&[&ps.hyper])?;
        }
        let sp = s
            .spec
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("tree verify without spec scratch"))?;
        self.hc_read_rows_with_inject(
            ctx,
            pass,
            &self.final_mixer,
            &ps.hyper,
            &ps.hc,
            m,
            &s.dequant,
            None,
            true,
        )?;
        let logits = prefix_rows(&sp.logits, m)?;
        project_mat(ctx, pass, &ps.hc.mixed, &self.lm_head, &logits, &s.dequant)?;
        pass.level_barrier(&[&logits])?;
        VerifySampling {
            logits: &logits,
            tokens: &tree_tokens_view,
            draws: &sp.verify_tokens,
            sampler: &core.sampler,
            params,
            step0,
            rows: m,
            use_spec: false,
            barriers: VerifyBarriers::AfterEachLevel,
        }
        .encode(ctx, pass, |j| sp.dists.slot(j))
    }

    #[allow(clippy::too_many_arguments)]
    fn compact_tree_state(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &Qwen4ExpGraphState,
        s: &Qwen4ExpGraphScratch,
        ts: &TreeGpuScratch,
        pos0: usize,
        path_nodes: &[u32],
    ) -> Result<()> {
        let keep_len = path_nodes.len();
        ensure!(
            (1..=TREE_MAX_NODES).contains(&keep_len),
            "invalid tree keep_len={keep_len}"
        );
        let needs_compact =
            path_nodes.iter().enumerate().any(|(j, &n)| n as usize != j);
        if needs_compact {
            ts.path_nodes
                .view(0, &[keep_len])?
                .write_bytes(bytemuck::cast_slice(path_nodes))?;
            for lstate in &state.layers {
                if let LayerState::Attn { k_cache, v_cache, idx_keys, .. } = lstate {
                    qt::kv_idx_compact_tree(
                        ctx,
                        pass,
                        k_cache,
                        v_cache,
                        idx_keys,
                        &ts.path_nodes,
                        pos0,
                        keep_len,
                    )?;
                }
            }
            if let (Some(df), Some(dsc)) = (&self.dflash2, &s.dflash2) {
                let row_elems = df.config.target_layer_ids.len() * self.cfg.hidden_size;
                qt::aux_compact_tree(
                    ctx,
                    pass,
                    &dsc.aux_verify,
                    &ts.path_nodes,
                    row_elems,
                    keep_len,
                )?;
            }
            pass.level_barrier(&[])?;
        }

        // Rebuild any QSA block keys completed within [pos0 .. pos0 + keep_len).
        let cfg = &self.cfg;
        let ratio = cfg.indexer.compress_ratio;
        let first_block = pos0 / ratio;
        let complete = (pos0 + keep_len) / ratio;
        if complete > first_block {
            let rot = cfg.rotary_dim();
            let theta = cfg.rope_parameters.rope_theta;
            let eps = cfg.rms_norm_eps;
            let rope = Rope::Delta(state.rope_delta);
            for (layer, lstate) in self.layers.iter().zip(&state.layers) {
                if let (MixerW::Attn(w), LayerState::Attn { idx_keys, blk_keys, .. }) =
                    (&layer.mixer, lstate)
                {
                    qsa::qsa_block_keys(
                        ctx,
                        pass,
                        idx_keys,
                        &w.indexer.k_norm,
                        blk_keys,
                        ratio,
                        first_block,
                        complete - first_block,
                        rot,
                        theta,
                        eps,
                        rope,
                    )?;
                }
            }
            pass.level_barrier(&[])?;
        }

        // Materialize compacted DFlash2 context taps into DFlash2's sliding KV ring.
        if let (Some(df), Some(dst), Some(dsc)) =
            (&self.dflash2, &state.dflash2, &s.dflash2)
        {
            df.materialize_ctx(
                ctx,
                pass,
                dst,
                dsc,
                &dsc.aux_verify,
                keep_len,
                Arg::Const(keep_len),
                pos0,
                0,
                &s.dequant,
            )?;
            pass.level_barrier(&[&s.dequant])?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_assistant_tree_into(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &Qwen4ExpGraphState,
        s: &Qwen4ExpGraphScratch,
        ts: &TreeGpuScratch,
        base_pos: usize,
        anchor: u32,
        budget: usize,
        depth: usize,
        min_logp: f32,
    ) -> Result<()> {
        let df = self.dflash2.as_ref().context("missing Qwen4 DFlash2 drafter")?;
        let dst = state.dflash2.as_ref().context("missing Qwen4 DFlash2 state")?;
        let dsc = s.dflash2.as_ref().context("missing Qwen4 DFlash2 scratch")?;
        let h = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        let block_len = df.config.attn_block_len(depth);
        let mut ids = vec![df.config.mask_token_id; block_len];
        ids[0] = anchor;
        dsc.block_ids.view(0, &[block_len])?.write_bytes(bytemuck::cast_slice(&ids))?;
        if let Some(paged) = &self.embed_paged {
            paged.fill(&ids, &dsc.x.view(0, &[block_len, h])?)?;
        } else {
            self.embed_draft_rows(
                ctx,
                pass,
                &dsc.block_ids.view(0, &[block_len])?,
                &dsc.x.view(0, &[block_len, h])?,
            )?;
            pass.level_barrier(&[&dsc.x])?;
        }

        let pred_hs = df.encode_draft_block_body(
            ctx,
            pass,
            dst,
            dsc,
            Pos::host(base_pos),
            state.rope_delta,
            depth,
            &s.dequant,
        )?;

        let wide_head = !self.draft_narrow || state.draft_vocab.wide(base_pos);
        let (pred_logits, topk_layout) = if !wide_head
            && let Some((low_rows, spec_from)) = dsc.narrow_range
            && let LinearWeights::Affine(q) = &self.lm_head
        {
            let spec_rows = vocab - spec_from;
            let low_w = LinearWeights::Affine(q.view_rows(0, low_rows)?);
            let spec_w = LinearWeights::Affine(q.view_rows(spec_from, spec_rows)?);
            let low_out = dsc.pred_logits.view(0, &[depth, low_rows])?;
            let spec_out =
                dsc.pred_logits.view(depth * low_rows, &[depth, spec_rows])?;
            project_mat(ctx, pass, &pred_hs, &low_w, &low_out, &s.dequant)?;
            project_mat(ctx, pass, &pred_hs, &spec_w, &spec_out, &s.dequant)?;
            (
                dsc.pred_logits.view(0, &[depth * (low_rows + spec_rows)])?,
                df::TopkLayout::CompactNarrow {
                    low_end: low_rows,
                    high_start: spec_from,
                },
            )
        } else {
            let full = prefix_rows(&dsc.pred_logits, depth)?;
            project_mat(ctx, pass, &pred_hs, &self.lm_head, &full, &s.dequant)?;
            (full, df::TopkLayout::Full)
        };

        df.encode_draft_tree_tail(
            ctx,
            pass,
            dsc,
            &pred_hs,
            &pred_logits,
            topk_layout,
            &dsc.block_ids,
            depth,
            budget,
            min_logp,
            &ts.tree_tokens,
            &ts.tree_parents,
            &ts.tree_depths,
            &ts.tree_masks,
            &ts.tree_meta,
            &s.dequant,
        )
    }
}
