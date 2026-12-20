//! Unified speculative draft tree primitives: preorder layout, ancestor masks,
//! Markov/bilinear edge scoring, greedy and exact sampled tree rejection
//! sampling, online [`StepCosts`], and [`VerifyBudget`] scheduling.
//!
//! Built directly around Glimmer's existing 16-node Markov `verify_tree` path
//! (`src/glimmer/spec.rs`, matching `glimmer_tree.comp`) so Glimmer uses this
//! module directly and future dense or MoE DFlash2 targets can plug straight in.

use anyhow::{Result, ensure};
use std::collections::BinaryHeap;

use super::control::{tree_enabled_env, tree_min_logp_env, tree_usize_env};

/// Maximum nodes supported by a 32-bit `ancestor_mask`.
pub const MAX_TREE_NODES: usize = 32;

/// One node in a speculative draft tree stored in topological/preorder layout
/// (root at index `0`, every non-root `parent < index`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VerifyTreeRow {
    pub token: u32,
    pub parent: Option<u32>,
    pub depth: u16,
    /// Prediction slot offset inside the drafter block (`0` for root).
    pub slot: u16,
    /// Cumulative log-probability from root (`0.0` at root).
    pub log_prob: f32,
    /// Bitmask of all ancestors including `self` (`1 << idx`).
    pub ancestor_mask: u32,
}

/// Flat topological/preorder speculative verification tree.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifyTree {
    pub rows: Vec<VerifyTreeRow>,
}

impl VerifyTree {
    /// Builds a [`VerifyTree`] from validated preorder rows (`rows[0]` is root,
    /// every `parent < idx`).
    pub fn from_rows(rows: Vec<VerifyTreeRow>) -> Result<Self> {
        ensure!(!rows.is_empty(), "verify tree must not be empty");
        ensure!(
            rows.len() <= MAX_TREE_NODES,
            "verify tree has {} nodes (max {MAX_TREE_NODES})",
            rows.len()
        );
        ensure!(rows[0].parent.is_none(), "verify tree root must have no parent");
        for (i, row) in rows.iter().enumerate().skip(1) {
            let p = row.parent.ok_or_else(|| {
                anyhow::anyhow!("non-root verify tree node {i} missing parent")
            })? as usize;
            ensure!(
                p < i,
                "verify tree parent {p} must precede child {i} in preorder layout"
            );
        }
        Ok(Self { rows })
    }

    /// Constructs a [`VerifyTree`] from the parallel `(tokens, parents)` arrays
    /// emitted by GPU tree selectors such as `dflash2_tree_selector_bf16`.
    /// Computes node depths and 32-bit ancestor masks in a single forward pass.
    pub fn from_tokens_parents(tokens: Vec<u32>, parents: Vec<u32>) -> Result<Self> {
        ensure!(
            !tokens.is_empty() && tokens.len() == parents.len(),
            "tree tokens ({}) and parents ({}) mismatch or empty",
            tokens.len(),
            parents.len()
        );
        let n = tokens.len();
        ensure!(
            n <= MAX_TREE_NODES,
            "verify tree has {n} nodes (max {MAX_TREE_NODES})"
        );
        let mut rows = Vec::with_capacity(n);
        rows.push(VerifyTreeRow {
            token: tokens[0],
            parent: None,
            depth: 0,
            slot: 0,
            log_prob: 0.0,
            ancestor_mask: 1,
        });
        for i in 1..n {
            let p = parents[i] as usize;
            ensure!(p < i, "tree parent {p} must precede child {i}");
            let parent_row = rows[p];
            let depth = parent_row.depth.saturating_add(1);
            let ancestor_mask = parent_row.ancestor_mask | (1u32 << i);
            rows.push(VerifyTreeRow {
                token: tokens[i],
                parent: Some(p as u32),
                depth,
                slot: depth,
                log_prob: 0.0,
                ancestor_mask,
            });
        }
        Ok(Self { rows })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    #[inline]
    pub fn root_token(&self) -> u32 {
        self.rows[0].token
    }

    #[inline]
    pub fn max_depth(&self) -> u16 {
        self.rows.iter().map(|r| r.depth).max().unwrap_or(0)
    }

    /// Whether this tree is valid to verify starting from `pending` at `pos`
    /// inside a session with capacity `context`.
    #[inline]
    pub fn validate_for_verify(
        &self,
        pending: u32,
        pos: usize,
        context: usize,
    ) -> bool {
        self.rows.len() >= 2
            && self.rows[0].token == pending
            && pos + self.rows.len() <= context
    }

    pub fn tokens(&self) -> Vec<u32> {
        self.rows.iter().map(|r| r.token).collect()
    }

    pub fn parents(&self) -> Vec<u32> {
        self.rows.iter().map(|r| r.parent.unwrap_or(0)).collect()
    }

    pub fn depths(&self) -> Vec<u32> {
        self.rows.iter().map(|r| r.depth as u32).collect()
    }

    pub fn ancestor_masks(&self) -> Vec<u32> {
        self.rows.iter().map(|r| r.ancestor_mask).collect()
    }

    /// Iterates direct children of `parent` in preorder index order.
    pub fn children_of(&self, parent: usize) -> impl Iterator<Item = usize> + '_ {
        self.rows
            .iter()
            .enumerate()
            .skip(parent + 1)
            .filter_map(move |(i, r)| (r.parent == Some(parent as u32)).then_some(i))
    }

    /// Returns the first-child primary chain starting after root (`node 0`).
    /// Used to expose a linear chain to `ContextCopy` so copy drafting only
    /// overrides the tree on longer verbatim streaks.
    pub fn primary_chain(&self) -> Vec<u32> {
        let mut primary = Vec::new();
        let mut cur = 0usize;
        while let Some(child) = self.children_of(cur).next() {
            primary.push(self.rows[child].token);
            cur = child;
        }
        primary
    }

    /// Returns node indices along the path from root (`0`) down to `node`.
    pub fn path_to_root(&self, mut node: usize) -> Result<Vec<u32>> {
        ensure!(node < self.rows.len(), "tree node {node} out of range");
        let mut path = Vec::new();
        loop {
            path.push(node as u32);
            match self.rows[node].parent {
                Some(p) => node = p as usize,
                None => break,
            }
        }
        path.reverse();
        Ok(path)
    }

    /// Returns `true` if `ancestor` is an ancestor of (or equal to) `node`.
    #[inline]
    pub fn is_ancestor(&self, ancestor: usize, node: usize) -> bool {
        if ancestor >= MAX_TREE_NODES || node >= self.rows.len() {
            return false;
        }
        (self.rows[node].ancestor_mask & (1u32 << ancestor)) != 0
    }
}

// ---------------------------------------------------------------------------
// Markov / bilinear transition scoring & host tree builder
// ---------------------------------------------------------------------------

/// Computes the DFlash2 bilinear Markov edge score matching
/// `dflash2_tree_selector_bf16` in `glimmer_tree.comp`:
///
/// `tr = dot(pred_vec * hidden_proj, succ_vec)`
/// `u = cand_logit * output_mult`, optional `softcap` before/after adding `tr`.
#[inline]
pub fn markov_edge_score(
    cand_logit: f32,
    pred_vec: &[f32],
    hidden_proj: &[f32],
    succ_vec: &[f32],
    output_mult: f32,
    softcap: f32,
    softcap_after: bool,
) -> f32 {
    let mut tr = 0.0f32;
    for ((&p, &h), &s) in pred_vec.iter().zip(hidden_proj.iter()).zip(succ_vec.iter()) {
        tr += (p * h) * s;
    }
    let mut u = cand_logit * output_mult;
    if softcap > 0.0 && !softcap_after {
        u = (u / softcap).tanh() * softcap;
    }
    let mut s = u + tr;
    if softcap > 0.0 && softcap_after {
        s = (s / softcap).tanh() * softcap;
    }
    s
}

/// Optional host-side Markov bilinear transition scorer.
pub struct MarkovScorer<'a> {
    pub hidden_proj: &'a [f32],
    pub pred_cb: &'a [f32],
    pub succ_cb: &'a [f32],
    pub vocab_size: usize,
    pub rank: usize,
    pub output_mult: f32,
    pub softcap: f32,
    pub softcap_after: bool,
}

impl MarkovScorer<'_> {
    /// Scores all candidates `(token, base_logit)` extending `parent_token` at
    /// prediction `depth`, returning normalized log-probabilities.
    pub fn score_children(
        &self,
        parent_token: u32,
        depth: usize,
        candidates: &[(u32, f32)],
    ) -> Vec<f32> {
        let hp = if self.rank > 0 {
            let off = depth * self.rank;
            &self.hidden_proj[off..off + self.rank]
        } else {
            &[]
        };
        let pred_ok = (parent_token as usize) < self.vocab_size && self.rank > 0;
        let pred = if pred_ok {
            let off = parent_token as usize * self.rank;
            &self.pred_cb[off..off + self.rank]
        } else {
            &[]
        };
        let scores: Vec<f32> = candidates
            .iter()
            .map(|&(cid, logit)| {
                if (cid as usize) >= self.vocab_size {
                    return f32::NEG_INFINITY;
                }
                let succ = if pred_ok {
                    let off = cid as usize * self.rank;
                    &self.succ_cb[off..off + self.rank]
                } else {
                    &[]
                };
                markov_edge_score(
                    logit,
                    pred,
                    hp,
                    succ,
                    self.output_mult,
                    self.softcap,
                    self.softcap_after,
                )
            })
            .collect();
        log_softmax(&scores)
    }
}

/// Numerically stable log-softmax treating `-inf` entries as masked out.
pub fn log_softmax(scores: &[f32]) -> Vec<f32> {
    if scores.is_empty() {
        return Vec::new();
    }
    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !mx.is_finite() {
        return vec![f32::NEG_INFINITY; scores.len()];
    }
    let sum_exp: f32 =
        scores.iter().map(|&s| if s.is_finite() { (s - mx).exp() } else { 0.0 }).sum();
    let log_z = mx + sum_exp.max(1e-30).ln();
    scores
        .iter()
        .map(|&s| if s.is_finite() { s - log_z } else { f32::NEG_INFINITY })
        .collect()
}

/// Configuration for building a speculative draft tree from per-depth
/// top-K candidates.
#[derive(Clone, Copy, Debug)]
pub struct TreeBuildConfig {
    pub budget: usize,
    pub max_depth: usize,
    pub min_logp: f32,
}

#[derive(Clone, Copy, Debug)]
struct HeapEntry {
    log_prob: f32,
    parent: usize,
    token: u32,
    depth: u16,
    tie: usize,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.log_prob.to_bits() == other.log_prob.to_bits() && self.tie == other.tie
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.log_prob.total_cmp(&other.log_prob).then_with(|| other.tie.cmp(&self.tie))
    }
}

/// Builds a best-first preorder [`VerifyTree`] from per-depth top-K candidates
/// `candidates_by_depth[d]` (`(token, logit)`). Matches the greedy global
/// cumulative log-probability expansion of `dflash2_tree_selector_bf16`.
pub fn build_tree_from_candidates(
    anchor: u32,
    candidates_by_depth: &[Vec<(u32, f32)>],
    scorer: Option<&MarkovScorer<'_>>,
    cfg: TreeBuildConfig,
) -> VerifyTree {
    let budget = cfg.budget.clamp(1, MAX_TREE_NODES);
    let max_depth = cfg.max_depth.min(candidates_by_depth.len());
    let mut rows = Vec::with_capacity(budget);
    rows.push(VerifyTreeRow {
        token: anchor,
        parent: None,
        depth: 0,
        slot: 0,
        log_prob: 0.0,
        ancestor_mask: 1,
    });
    let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::new();
    let mut tie = 0usize;

    let push_children = |parent_idx: usize,
                         parent_tok: u32,
                         parent_depth: u16,
                         parent_lp: f32,
                         heap: &mut BinaryHeap<HeapEntry>,
                         tie: &mut usize| {
        let d = parent_depth as usize;
        if d >= max_depth {
            return;
        }
        let cands = &candidates_by_depth[d];
        if cands.is_empty() {
            return;
        }
        let log_ps = match scorer {
            Some(sc) => sc.score_children(parent_tok, d, cands),
            None => {
                let raw: Vec<f32> = cands.iter().map(|&(_, l)| l).collect();
                log_softmax(&raw)
            }
        };
        for (&(tok, _), &lp) in cands.iter().zip(&log_ps) {
            let cum_lp = parent_lp + lp;
            if cum_lp.is_finite() && cum_lp >= cfg.min_logp {
                heap.push(HeapEntry {
                    log_prob: cum_lp,
                    parent: parent_idx,
                    token: tok,
                    depth: parent_depth + 1,
                    tie: *tie,
                });
                *tie += 1;
            }
        }
    };

    push_children(0, anchor, 0, 0.0, &mut heap, &mut tie);
    while rows.len() < budget {
        let Some(entry) = heap.pop() else {
            break;
        };
        let idx = rows.len();
        let parent_mask = rows[entry.parent].ancestor_mask;
        rows.push(VerifyTreeRow {
            token: entry.token,
            parent: Some(entry.parent as u32),
            depth: entry.depth,
            slot: entry.depth,
            log_prob: entry.log_prob,
            ancestor_mask: parent_mask | (1u32 << idx),
        });
        push_children(
            idx,
            entry.token,
            entry.depth,
            entry.log_prob,
            &mut heap,
            &mut tie,
        );
    }
    VerifyTree { rows }
}

// ---------------------------------------------------------------------------
// Tree acceptance (greedy & exact sampled rejection sampling)
// ---------------------------------------------------------------------------

/// Result of accepting a path through a verified [`VerifyTree`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeAccept {
    /// Preorder node indices along the accepted path, always starting with `0`.
    pub path_nodes: Vec<u32>,
    /// Emitted tokens: accepted draft tokens followed by the bonus token
    /// (`out_tokens.len() == path_nodes.len()`).
    pub out_tokens: Vec<u32>,
    /// Number of drafted child nodes confirmed (`path_nodes.len() - 1`).
    pub confirmed: usize,
    /// Fresh token drawn from the final accepted node (`*out_tokens.last()`).
    pub bonus: u32,
}

impl TreeAccept {
    /// True when accepted nodes are not already packed at slots `0..path_nodes.len()`.
    #[inline]
    pub fn needs_compact(&self) -> bool {
        self.path_nodes.iter().enumerate().any(|(j, &n)| n as usize != j)
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub fn into_outcome(self, tree_len: usize) -> crate::engine::TreeOutcome {
        crate::engine::TreeOutcome {
            tokens: self.out_tokens,
            verified: tree_len.saturating_sub(1),
        }
    }
}

/// Walks the greedy accepted path starting at root node `0`.
///
/// At each node `cur`, emits `pred = draws[cur]` and advances to the first
/// direct child matching `pred` if one exists; otherwise terminates with
/// `pred` as the bonus token.
pub fn accept_greedy_tree(tree: &VerifyTree, draws: &[u32]) -> Result<TreeAccept> {
    let m = tree.len();
    ensure!(
        draws.len() >= m && m >= 1,
        "greedy tree accept got {} draws for {m} nodes",
        draws.len()
    );
    let mut cur = 0usize;
    let mut path_nodes = Vec::with_capacity(m);
    path_nodes.push(0u32);
    let mut out_tokens = Vec::with_capacity(m);
    loop {
        let pred = draws[cur];
        out_tokens.push(pred);
        if let Some(child) = tree.children_of(cur).find(|&c| tree.rows[c].token == pred)
        {
            path_nodes.push(child as u32);
            cur = child;
        } else {
            break;
        }
    }
    let confirmed = path_nodes.len() - 1;
    let bonus = *out_tokens.last().expect("at least one draw");
    Ok(TreeAccept { path_nodes, out_tokens, confirmed, bonus })
}

/// Exact recursive SpecInfer / Leviathan–Chen tree rejection sampling.
///
/// At node `cur`, inspects its direct children in order. For each child token
/// `t` with draft probability `q = child_draft_probs[child_idx]` and remaining
/// target mass `p_rem[t]`:
/// - Accepts `child` with probability `min(1.0, p_rem[t] / q)` using a draw
///   from `uniform_01(cur, child)`.
/// - On rejection, subtracts `q` from `p_rem[t]` (clamped at `0.0`) so the
///   remaining target distribution stays exact across sibling branches.
/// - If all children are rejected (or `cur` is a leaf), draws the bonus token
///   from the normalized residual distribution `p_rem` via `sample_residual`.
///
/// `target_dist(node)` returns `(token, prob)` pairs summing to `1.0`.
/// `child_draft_prob(child)` returns the drafter's conditional probability `q`
/// assigned to `tree.rows[child]` given its parent.
#[allow(clippy::too_many_arguments)]
pub fn accept_sampled_tree<FT, FQ, FU, FR>(
    tree: &VerifyTree,
    mut target_dist: FT,
    mut child_draft_prob: FQ,
    mut uniform_01: FU,
    mut sample_residual: FR,
) -> Result<TreeAccept>
where
    FT: FnMut(usize) -> Vec<(u32, f32)>,
    FQ: FnMut(usize) -> f32,
    FU: FnMut(usize, usize) -> f32,
    FR: FnMut(usize, &[(u32, f32)]) -> u32,
{
    let m = tree.len();
    ensure!(m >= 1, "sampled tree accept on empty tree");
    let mut cur = 0usize;
    let mut path_nodes = Vec::with_capacity(m);
    path_nodes.push(0u32);
    let mut out_tokens = Vec::with_capacity(m);

    loop {
        let mut p_rem = target_dist(cur);
        let children: Vec<usize> = tree.children_of(cur).collect();
        let mut accepted_child: Option<(usize, u32)> = None;

        for child in children {
            let tok = tree.rows[child].token;
            let q = child_draft_prob(child).max(0.0);
            if q <= 0.0 {
                continue;
            }
            let p_tok = p_rem
                .iter()
                .find(|&&(t, _)| t == tok)
                .map_or(0.0, |&(_, p)| p.max(0.0));
            let accept_prob = (p_tok / q).min(1.0);
            let r = uniform_01(cur, child).clamp(0.0, 1.0);
            if r < accept_prob {
                accepted_child = Some((child, tok));
                break;
            }
            if let Some(entry) = p_rem.iter_mut().find(|(t, _)| *t == tok) {
                entry.1 = (entry.1 - q).max(0.0);
            }
        }

        if let Some((child, tok)) = accepted_child {
            out_tokens.push(tok);
            path_nodes.push(child as u32);
            cur = child;
        } else {
            let sum: f32 = p_rem.iter().map(|&(_, p)| p.max(0.0)).sum();
            let norm: Vec<(u32, f32)> = if sum > 0.0 {
                p_rem.into_iter().map(|(t, p)| (t, p.max(0.0) / sum)).collect()
            } else {
                p_rem
            };
            let bonus = sample_residual(cur, &norm);
            out_tokens.push(bonus);
            return Ok(TreeAccept {
                confirmed: path_nodes.len() - 1,
                path_nodes,
                out_tokens,
                bonus,
            });
        }
    }
}

// ---------------------------------------------------------------------------
// Online StepCosts & VerifyBudget
// ---------------------------------------------------------------------------

/// Decayed per-width step latency model with optional context-length slope.
#[derive(Clone, Debug)]
pub struct StepCosts {
    max_rows: usize,
    row_ms: Vec<Option<f64>>,
    /// Relative first-row-beyond-1 jump and marginal cost per extra verify row.
    first_ratio: f64,
    marginal_ratio: f64,
    /// Optional latency growth per 64k context tokens (in ms per row).
    ctx_slope_ms_per_64k: f64,
    decay: f64,
}

impl StepCosts {
    pub fn new(max_rows: usize, first_ratio: f64, marginal_ratio: f64) -> Self {
        Self {
            max_rows: max_rows.max(1),
            row_ms: vec![None; max_rows.max(1) + 1],
            first_ratio: first_ratio.max(1.0),
            marginal_ratio: marginal_ratio.max(0.0),
            ctx_slope_ms_per_64k: 0.0,
            decay: 0.85,
        }
    }

    pub fn from_curve(max_rows: usize, first: f32, marginal: f32) -> Self {
        Self::new(max_rows, first as f64, marginal as f64)
    }

    pub fn with_ctx_slope(mut self, ms_per_64k: f64) -> Self {
        self.ctx_slope_ms_per_64k = ms_per_64k.max(0.0);
        self
    }

    pub fn record(&mut self, rows: usize, _pos: usize, step_ms: f64) {
        if rows == 0 || rows > self.max_rows || !step_ms.is_finite() || step_ms <= 0.01
        {
            return;
        }
        let slot = &mut self.row_ms[rows];
        match slot {
            Some(prev) => {
                let clamped = step_ms.min(*prev * 4.0);
                *prev = self.decay * *prev + (1.0 - self.decay) * clamped;
            }
            None => *slot = Some(step_ms),
        }
    }

    /// Estimates wall-clock step time (ms) for verifying `rows` nodes at `pos`.
    pub fn estimate_ms(&self, rows: usize, pos: usize) -> f64 {
        let rows = rows.clamp(1, self.max_rows);
        let ctx_add = (pos as f64 / 65_536.0) * self.ctx_slope_ms_per_64k;
        if let Some(ms) = self.row_ms[rows] {
            return ms + ctx_add * 0.0; // measured EWMA already reflects current ctx
        }
        let anchor = self
            .row_ms
            .iter()
            .enumerate()
            .skip(1)
            .filter_map(|(r, v)| v.map(|ms| (r, ms)))
            .min_by_key(|&(r, _)| r.abs_diff(rows));
        let ratio = |r: usize| -> f64 {
            if r <= 1 {
                1.0
            } else {
                self.first_ratio + self.marginal_ratio * (r - 2) as f64
            }
        };
        match anchor {
            Some((ref_r, ref_ms)) => {
                (ref_ms * (ratio(rows) / ratio(ref_r))).max(0.05) + ctx_add
            }
            None => ratio(rows) + ctx_add,
        }
    }

    pub fn measured(&self, rows: usize) -> Option<f64> {
        self.row_ms.get(rows).copied().flatten()
    }
}

/// Tree shape parameters selected by [`VerifyBudget`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeParams {
    pub budget: usize,
    pub max_depth: usize,
    pub min_logp: f32,
}

/// Environment-driven enable/override policy for speculative tree verification.
#[derive(Clone, Copy, Debug)]
pub struct TreePolicy {
    pub enabled: bool,
    pub budget_override: Option<usize>,
    pub depth_override: Option<usize>,
    pub min_logp_override: Option<f32>,
}

impl TreePolicy {
    /// Reads `<prefix>`, `<prefix>_BUDGET`, `<prefix>_DEPTH`, and
    /// `<prefix>_MIN_PROB` (e.g. `LILY_GLIMMER_TREE`).
    pub fn from_env_prefix(prefix: &str, max_verify: usize) -> Self {
        let budget_var = format!("{prefix}_BUDGET");
        let depth_var = format!("{prefix}_DEPTH");
        let min_prob_var = format!("{prefix}_MIN_PROB");
        Self {
            enabled: tree_enabled_env(prefix),
            budget_override: tree_usize_env(&budget_var, 2, max_verify),
            depth_override: tree_usize_env(&depth_var, 1, max_verify.saturating_sub(1)),
            min_logp_override: tree_min_logp_env(&min_prob_var),
        }
    }

    /// Reads Glimmer's `#234` env vars (`LILY_GLIMMER_TREE*`).
    pub fn glimmer_from_env(max_verify: usize) -> Self {
        Self::from_env_prefix("LILY_GLIMMER_TREE", max_verify)
    }
}

/// Online speculative tree budget selector.
///
/// Combines:
/// - Explicit environment overrides (`budget`, `depth`, `min_logp`).
/// - The calibrated context-position schedule from Glimmer `#234`
///   (`<64k -> 16`, `<192k -> 12`, `<384k -> 8`, else `6`).
/// - Optional online [`StepCosts`] tracking and acceptance EWMA so callers can
///   adapt tree width dynamically when hardware timings are recorded.
#[derive(Clone, Debug)]
pub struct VerifyBudget {
    max_verify: usize,
    budget_override: Option<usize>,
    depth_override: Option<usize>,
    min_logp_override: Option<f32>,
    pub costs: StepCosts,
    ewma_acc_per_budget: f64,
    observations: usize,
}

impl VerifyBudget {
    pub fn new(max_verify: usize) -> Self {
        Self {
            max_verify: max_verify.max(2),
            budget_override: None,
            depth_override: None,
            min_logp_override: None,
            costs: StepCosts::new(max_verify.max(2), 1.06, 0.06),
            ewma_acc_per_budget: 0.0,
            observations: 0,
        }
    }

    pub fn from_policy(max_verify: usize, policy: TreePolicy) -> Self {
        Self {
            budget_override: policy.budget_override,
            depth_override: policy.depth_override,
            min_logp_override: policy.min_logp_override,
            ..Self::new(max_verify)
        }
    }

    /// Base tree node budget for context position `pos`, matching Glimmer `#234`
    /// defaults unless overridden.
    pub fn budget_for(&self, pos: usize, room: usize) -> usize {
        let base = self.budget_override.unwrap_or(if pos < 65_536 {
            16
        } else if pos < 196_608 {
            12
        } else if pos < 393_216 {
            8
        } else {
            6
        });
        base.min(room.saturating_add(1)).min(self.max_verify)
    }

    /// Maximum tree depth for `budget` and remaining session `room`.
    pub fn depth_for(&self, budget: usize, room: usize, max_drafts: usize) -> usize {
        let base = self.depth_override.unwrap_or(12);
        base.min(max_drafts).min(room).min(budget.saturating_sub(1))
    }

    /// Cumulative log-probability pruning floor for context position `pos`.
    pub fn min_logp_for(&self, pos: usize) -> f32 {
        self.min_logp_override.unwrap_or(if pos < 65_536 {
            0.005f32.ln()
        } else {
            0.02f32.ln()
        })
    }

    /// Computes `(budget, max_depth, min_logp)` in one call.
    pub fn params_for(&self, pos: usize, room: usize, max_drafts: usize) -> TreeParams {
        let budget = self.budget_for(pos, room);
        let max_depth = self.depth_for(budget, room, max_drafts);
        let min_logp = self.min_logp_for(pos);
        TreeParams { budget, max_depth, min_logp }
    }

    /// Records a completed tree verification step into online cost and yield EWMAs.
    pub fn observe(
        &mut self,
        budget: usize,
        confirmed: usize,
        pos: usize,
        step_ms: f64,
    ) {
        self.costs.record(budget, pos, step_ms);
        if budget > 1 {
            let y = confirmed as f64 / (budget - 1) as f64;
            if self.observations == 0 {
                self.ewma_acc_per_budget = y;
            } else {
                self.ewma_acc_per_budget = 0.85 * self.ewma_acc_per_budget + 0.15 * y;
            }
            self.observations += 1;
        }
    }

    pub fn mean_yield(&self) -> Option<f64> {
        (self.observations > 0).then_some(self.ewma_acc_per_budget)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/spec/tree.rs"]
mod tests;
