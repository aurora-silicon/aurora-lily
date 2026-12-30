//! Rust dispatch wrappers and host schedule builders for Qwen4 multi-branch
//! speculative tree verification (`src/kernels/vulkan/qwen4_tree.comp`).
//!
//! Every tree kernel operates on `1..=TREE_MAX_NODES` (`16`) nodes stored in
//! topological preorder (`node 0` is root, every non-root satisfies
//! `parent[r] < r` and `depth[r] = depth[parent[r]] + 1`). Host-side schedule
//! builders precompute the small integer lookup tables (conv1d ancestor taps,
//! DFS branch-checkpoint operations, and per-node depth-to-slot paths) so GPU
//! kernels stay branchless, register-resident, and bit-exact with serial chain
//! execution along every root-to-leaf path.

use anyhow::{Result, bail, ensure};

use crate::kernels::attention::{Kv, KvCache, KvFormat};
use crate::kernels::gdn::{GDN_HEAD_DIM, GdnGate};
use crate::kernels::qsa::{INDEXER_D, raw_key_mask};
use crate::kernels::{f32_bytes, u32_bytes};
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
use crate::spec::tree::VerifyTree;
use crate::tensor::{DType, Tensor};

const SOURCE: &str = "";

/// Maximum speculative tree nodes supported by `qwen4_tree.comp`.
pub const TREE_MAX_NODES: usize = 16;

/// Maximum branch-point GDN state checkpoints simultaneously live during DFS
/// traversal of a `<= 16`-node tree (at most `floor((16 - 1) / 2) = 7` branch
/// points exist in total; visiting the largest subtree last bounds simultaneous
/// live slots to `<= 4`).
pub const TREE_MAX_CKPT: usize = 8;

/// Sentinel packed into `dfs_ops` when no checkpoint load/save is required.
pub const TREE_NO_SLOT: u32 = 0xFF;

/// Bit 31 set in `conv_taps` / `ple_tap_src` indicates a pre-tree `win_in`
/// slot (`slot = entry & 0x7FFF_FFFF`); clear indicates a tree node index.
pub const TREE_WIN_FLAG: u32 = 0x8000_0000;

/// Keys per split in `qwen4_sdpa_tree_split_*`.
pub const SDPA_TREE_SPLIT: usize = 64;

/// Tokens per split in `qwen4_qsa_tree_attn_split_*`.
pub const QSA_TREE_SPLIT: usize = 256;

/// Precomputed host schedules for one [`VerifyTree`] (`m <= 16`).
#[derive(Clone, Debug)]
pub struct TreeSchedule {
    pub m: usize,
    pub max_depth: usize,
    pub depths: [u32; TREE_MAX_NODES],
    pub masks: [u32; TREE_MAX_NODES],
    /// `path_lut[r * 16 + d]` is the tree node index at depth `d` on the
    /// root-to-`r` path (`0 <= d <= depth[r]`).
    pub path_lut: [u32; TREE_MAX_NODES * TREE_MAX_NODES],
    /// GDN 4-tap conv1d ancestor taps (`[16 * 3]`): for node `r`, lags `3, 2, 1`.
    pub gdn_conv_taps: [u32; TREE_MAX_NODES * 3],
    /// DFS recurrence schedule (`[16]`): packed `(node | (load_slot << 8) | (save_slot << 16))`.
    pub gdn_dfs_ops: [u32; TREE_MAX_NODES],
    /// Peak branch-point checkpoint slots simultaneously live (`<= TREE_MAX_CKPT`).
    pub peak_ckpt_slots: usize,
}

impl TreeSchedule {
    /// Builds all host lookup tables for `tree` (`1..=TREE_MAX_NODES`).
    pub fn build(tree: &VerifyTree) -> Result<Self> {
        let m = tree.len();
        ensure!(
            (1..=TREE_MAX_NODES).contains(&m),
            "Qwen4 tree size {m} out of 1..={TREE_MAX_NODES}"
        );
        let mut depths = [0u32; TREE_MAX_NODES];
        let mut masks = [0u32; TREE_MAX_NODES];
        let mut parents = [0usize; TREE_MAX_NODES];
        let mut path_lut = [0u32; TREE_MAX_NODES * TREE_MAX_NODES];
        let mut max_depth = 0usize;

        for (r, row) in tree.rows.iter().enumerate() {
            let d = row.depth as usize;
            ensure!(d < TREE_MAX_NODES, "tree node {r} depth {d} >= {TREE_MAX_NODES}");
            depths[r] = d as u32;
            masks[r] = row.ancestor_mask;
            parents[r] = row.parent.unwrap_or(0) as usize;
            max_depth = max_depth.max(d);
            // Populate root-to-r path at every depth 0..=d.
            let mut cur = r;
            for step in (0..=d).rev() {
                path_lut[r * TREE_MAX_NODES + step] = cur as u32;
                if step > 0 {
                    cur = parents[cur];
                }
            }
        }

        // GDN 4-tap conv1d taps (KD = 4, dilation = 1, S = 3): lags 3, 2, 1.
        let mut gdn_conv_taps = [0u32; TREE_MAX_NODES * 3];
        for r in 0..m {
            let d = depths[r] as usize;
            for t in 0..3 {
                let lag = 3 - t;
                gdn_conv_taps[r * 3 + t] = if d >= lag {
                    path_lut[r * TREE_MAX_NODES + (d - lag)]
                } else {
                    TREE_WIN_FLAG | ((3 - lag + d) as u32)
                };
            }
        }

        // Build children lists and subtree sizes for DFS branch checkpointing.
        let mut children: [Vec<usize>; TREE_MAX_NODES] =
            std::array::from_fn(|_| Vec::new());
        for r in 1..m {
            children[parents[r]].push(r);
        }
        let mut subtree_size = [1usize; TREE_MAX_NODES];
        for r in (1..m).rev() {
            subtree_size[parents[r]] += subtree_size[r];
        }
        // Visit largest subtree LAST so parent's checkpoint slot is freed before
        // recursing into the deepest branch, bounding simultaneous slots <= 4.
        for ch in &mut children[..m] {
            ch.sort_by_key(|&c| subtree_size[c]);
        }

        let mut gdn_dfs_ops = [0u32; TREE_MAX_NODES];
        let mut step = 0usize;
        let mut prev_node: Option<usize> = None;
        let mut slot_in_use = [false; TREE_MAX_CKPT];
        let mut peak_ckpt_slots = 0usize;

        struct Frame {
            node: usize,
            parent_slot: Option<usize>,
            free_parent_slot: bool,
        }
        let mut stack =
            vec![Frame { node: 0, parent_slot: None, free_parent_slot: false }];
        while let Some(frame) = stack.pop() {
            let u = frame.node;
            let need_load = match (u == 0, prev_node) {
                (true, _) => false,
                (false, Some(prev)) if parents[u] == prev => false,
                _ => true,
            };
            let load_slot = if need_load {
                let slot = frame.parent_slot.ok_or_else(|| {
                    anyhow::anyhow!(
                        "DFS branch node {u} missing parent checkpoint slot"
                    )
                })?;
                if frame.free_parent_slot {
                    slot_in_use[slot] = false;
                }
                slot as u32
            } else {
                if frame.free_parent_slot
                    && let Some(slot) = frame.parent_slot
                {
                    slot_in_use[slot] = false;
                }
                TREE_NO_SLOT
            };

            let deg = children[u].len();
            let save_slot_opt = if deg >= 2 {
                let slot = slot_in_use
                    .iter()
                    .position(|&used| !used)
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "tree exceeded {TREE_MAX_CKPT} simultaneous checkpoint slots"
                        )
                    })?;
                slot_in_use[slot] = true;
                let live = slot_in_use.iter().filter(|&&used| used).count();
                peak_ckpt_slots = peak_ckpt_slots.max(live);
                Some(slot)
            } else {
                None
            };
            let save_slot = save_slot_opt.map_or(TREE_NO_SLOT, |s| s as u32);

            gdn_dfs_ops[step] = (u as u32) | (load_slot << 8) | (save_slot << 16);
            step += 1;
            prev_node = Some(u);

            // Push in reverse so children[u][0] is popped first and
            // children[u][deg - 1] (largest subtree) is popped last.
            for idx in (0..deg).rev() {
                let child = children[u][idx];
                stack.push(Frame {
                    node: child,
                    parent_slot: save_slot_opt,
                    free_parent_slot: save_slot_opt.is_some() && idx + 1 == deg,
                });
            }
        }
        ensure!(step == m, "DFS visited {step} nodes out of {m}");

        Ok(Self {
            m,
            max_depth,
            depths,
            masks,
            path_lut,
            gdn_conv_taps,
            gdn_dfs_ops,
            peak_ckpt_slots,
        })
    }

    /// Builds dilated causal conv1d tap sources (`[m * (kd - 1)]`) for Layer-1
    /// PLE (`KD = 4`, `dilation = ngram_size = 3`, `S = (KD - 1) * dilation`).
    pub fn ple_tap_sources(&self, kd: usize, dilation: usize) -> Result<Vec<u32>> {
        ensure!(
            kd >= 2 && dilation >= 1,
            "invalid PLE conv kd={kd} dilation={dilation}"
        );
        let s = (kd - 1) * dilation;
        let taps = kd - 1;
        let mut out = vec![0u32; self.m * taps];
        for r in 0..self.m {
            let d = self.depths[r] as usize;
            for t in 0..taps {
                let lag = (kd - 1 - t) * dilation;
                out[r * taps + t] = if d >= lag {
                    self.path_lut[r * TREE_MAX_NODES + (d - lag)]
                } else {
                    TREE_WIN_FLAG | ((s - lag + d) as u32)
                };
            }
        }
        Ok(out)
    }

    /// Computes per-node PLE 2-token n-gram histories along the tree parent
    /// chains, starting from `hist0` before node 0 (root).
    pub fn ple_node_hists(tree: &VerifyTree, hist0: [u32; 2]) -> Vec<[u32; 2]> {
        let m = tree.len();
        let mut hists = vec![hist0; m];
        for (r, row) in tree.rows.iter().enumerate().skip(1) {
            let p = row.parent.unwrap_or(0) as usize;
            hists[r] = [hists[p][1], tree.rows[p].token];
        }
        hists
    }
}

/// Tree-aware dilated causal conv1d for PLE (`hyper[r, c] += base[r, c] + silu(conv)`).
#[allow(clippy::too_many_arguments)]
pub fn ple_conv1d_tree_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    win_in: &Tensor,
    x: &Tensor,
    w: &Tensor,
    base: &Tensor,
    hyper: &Tensor,
    tap_src: &Tensor,
    dilation: usize,
) -> Result<()> {
    ensure!(x.shape().len() == 2 && x.dtype() == DType::BF16, "x must be BF16 [M, C]");
    let (m, c) = (x.shape()[0], x.shape()[1]);
    ensure!(
        (1..=TREE_MAX_NODES).contains(&m),
        "PLE tree conv M={m} out of 1..={TREE_MAX_NODES}"
    );
    ensure!(
        w.dtype() == DType::BF16 && w.numel().is_multiple_of(c),
        "PLE conv w must be BF16 [KD, C]"
    );
    let kd = w.numel() / c;
    let s = (kd - 1) * dilation;
    ensure!(
        win_in.dtype() == DType::BF16 && win_in.numel() == c * s,
        "PLE win_in must be BF16 [{c}, {s}]"
    );
    ensure!(
        base.dtype() == DType::BF16 && base.numel() == m * c,
        "PLE base must be BF16 [{m}, {c}]"
    );
    ensure!(
        hyper.dtype() == DType::BF16 && hyper.numel() == m * c,
        "PLE hyper must be BF16 [{m}, {c}]"
    );
    ensure!(
        tap_src.dtype() == DType::U32 && tap_src.numel() >= m * (kd - 1),
        "PLE tap_src must be U32 [>= {}]",
        m * (kd - 1)
    );
    let pipe = ctx.pipeline("qwen4_ple_conv1d_tree_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipe,
        &[
            win_in.binding(),
            x.binding(),
            w.binding(),
            base.binding(),
            hyper.binding(),
            tap_src.binding(),
        ],
        &[&u32_bytes(c), &u32_bytes(kd), &u32_bytes(s), &u32_bytes(m)],
        Grid::Threads { grid: (c, m, 1), threadgroup: (c.min(256), 1, 1) },
    )
}

/// Tree-aware fused GDN 4-tap conv1d + DFS branch-checkpointed recurrence +
/// gated RMSNorm. Never modifies `state` or `win_in`; records `deferred_kv`,
/// `deferred_gates`, and `conv_in_out` for exact winning-path commit.
#[allow(clippy::too_many_arguments)]
pub fn gdn_tree_verify_fused(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qkv: &Tensor,
    win_in: &Tensor,
    conv_w: &Tensor,
    a: &Tensor,
    b: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    state: &Tensor,
    z: &Tensor,
    norm_w: &Tensor,
    out: &Tensor,
    ckpt: &Tensor,
    deferred_kv: &Tensor,
    deferred_gates: &Tensor,
    conv_in_out: &Tensor,
    conv_taps: &Tensor,
    dfs_ops: &Tensor,
    scale: f32,
    num_k_heads: usize,
    eps: f32,
    gate: GdnGate,
) -> Result<()> {
    ensure!(
        qkv.shape().len() == 2 && qkv.dtype() == DType::BF16,
        "qkv must be BF16 [M, C]"
    );
    let (m, c) = (qkv.shape()[0], qkv.shape()[1]);
    ensure!(
        (1..=TREE_MAX_NODES).contains(&m),
        "GDN tree M={m} out of 1..={TREE_MAX_NODES}"
    );
    let heads = state.shape()[0];
    ensure!(
        state.shape() == [heads, GDN_HEAD_DIM, GDN_HEAD_DIM]
            && state.dtype() == DType::F32,
        "GDN state must be F32 [H, 128, 128]"
    );
    ensure!(
        num_k_heads > 0 && heads.is_multiple_of(num_k_heads),
        "invalid GDN head ratio H={heads}, HK={num_k_heads}"
    );
    let vpk = heads / num_k_heads;
    ensure!(
        c == (2 * num_k_heads + heads) * GDN_HEAD_DIM,
        "GDN conv_c={c} mismatch for H={heads}, HK={num_k_heads}"
    );
    ensure!(
        win_in.dtype() == DType::BF16 && win_in.numel() == c * 3,
        "GDN win_in must be BF16 [{c}, 3]"
    );
    ensure!(
        conv_w.dtype() == DType::BF16 && conv_w.numel() == 4 * c,
        "GDN conv_w must be BF16 [4, {c}]"
    );
    ensure!(
        ckpt.dtype() == DType::F32
            && ckpt.numel() >= TREE_MAX_CKPT * heads * GDN_HEAD_DIM * GDN_HEAD_DIM,
        "GDN ckpt too small"
    );
    ensure!(
        deferred_kv.dtype() == DType::BF16
            && deferred_kv.numel() >= m * heads * 2 * GDN_HEAD_DIM,
        "GDN deferred_kv too small"
    );
    ensure!(
        deferred_gates.dtype() == DType::F32 && deferred_gates.numel() >= m * 3 * heads,
        "GDN deferred_gates too small"
    );
    ensure!(
        conv_in_out.dtype() == DType::BF16 && conv_in_out.numel() >= m * c,
        "GDN conv_in_out too small"
    );
    let gate_act: usize = match gate {
        GdnGate::Silu => 0,
        GdnGate::Sigmoid => 1,
    };
    let pipe = ctx.pipeline("qwen4_gdn_tree_verify_fused", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipe,
        &[
            qkv.binding(),
            win_in.binding(),
            conv_w.binding(),
            a.binding(),
            b.binding(),
            a_log.binding(),
            dt_bias.binding(),
            state.binding(),
            z.binding(),
            norm_w.binding(),
            out.binding(),
            ckpt.binding(),
            deferred_kv.binding(),
            deferred_gates.binding(),
            conv_in_out.binding(),
            conv_taps.binding(),
            dfs_ops.binding(),
        ],
        &[
            &f32_bytes(scale),
            &u32_bytes(m),
            &u32_bytes(heads),
            &u32_bytes(vpk),
            &f32_bytes(eps),
            &u32_bytes(gate_act),
        ],
        Grid::Threadgroups { groups: (heads, 1, 1), threadgroup: (512, 1, 1) },
    )
}

/// Replays winning-path `path_nodes[0..keep_len]` from deferred K/V/gates into
/// live FP32 GDN states across `layers` layers in one dispatch.
pub fn gdn_tree_commit_batched(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    ptrs: &Tensor,
    path_nodes: &Tensor,
    layers: usize,
    heads: usize,
    keep_len: usize,
) -> Result<()> {
    if layers == 0 || keep_len == 0 {
        return Ok(());
    }
    ensure!(
        (1..=TREE_MAX_NODES).contains(&keep_len),
        "GDN tree commit keep_len={keep_len} out of 1..={TREE_MAX_NODES}"
    );
    let pipe =
        ctx.pipeline("qwen4_gdn_tree_commit_batched", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipe,
        &[ptrs.binding(), path_nodes.binding()],
        &[&u32_bytes(heads), &u32_bytes(keep_len)],
        Grid::Threadgroups { groups: (heads, layers, 1), threadgroup: (512, 1, 1) },
    )
}

/// Updates conv windows (`[C, S]` BF16) along winning-path `path_nodes[0..keep_len]`
/// across `layers` layers in one dispatch (`win_in` and `win_out` must be distinct).
#[allow(clippy::too_many_arguments)]
pub fn conv_window_tree_commit_batched(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    ptrs: &Tensor,
    path_nodes: &Tensor,
    layers: usize,
    c: usize,
    s: usize,
    keep_len: usize,
) -> Result<()> {
    if layers == 0 || keep_len == 0 {
        return Ok(());
    }
    ensure!(
        (1..=TREE_MAX_NODES).contains(&keep_len) && (1..=16).contains(&s),
        "conv window tree commit invalid keep_len={keep_len} s={s}"
    );
    let pipe = ctx.pipeline(
        "qwen4_conv_window_tree_commit_batched",
        SOURCE,
        MslVersion::V3_1,
    )?;
    pass.dispatch_at(
        &pipe,
        &[ptrs.binding(), path_nodes.binding()],
        &[&u32_bytes(c), &u32_bytes(s), &u32_bytes(keep_len)],
        Grid::Threadgroups {
            groups: (c.div_ceil(256), layers, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

fn kv_scales_binding(cache: &KvCache) -> (&crate::metal::GpuBuffer, usize) {
    cache.scales.as_ref().map_or_else(|| cache.values.binding(), Tensor::binding)
}

/// Depth-indexed fused Q/K RMSNorm + NeoX RoPE (`pos0 + tree_depths[r]`) +
/// KV scatter (`pos0 + r`) + QSA indexer query prep + raw key scatter.
#[allow(clippy::too_many_arguments)]
pub fn attn_tree_prep(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qg: &Tensor,
    q_norm: &Tensor,
    q_out: &Tensor,
    gate_out: &Tensor,
    k_new: &Tensor,
    k_norm: &Tensor,
    k_cache: &KvCache,
    v_new: &Tensor,
    v_cache: &KvCache,
    idx_qk: &Tensor,
    idx_q_norm: &Tensor,
    idx_q_out: &Tensor,
    idx_keys: &Tensor,
    tree_depths: &Tensor,
    nq: usize,
    n_idx: usize,
    rot: usize,
    pos0: usize,
    m: usize,
    theta: f32,
    eps: f32,
    rope_delta: i64,
) -> Result<()> {
    let format = Kv::pair_format(&k_cache.kv(), &v_cache.kv())?;
    let (nkv, max_seq, d) = k_cache.kv().shape();
    ensure!(
        d <= 256 && d.is_multiple_of(32),
        "attn_tree_prep requires head_dim <= 256 multiple of 32, got {d}"
    );
    ensure!(
        (1..=TREE_MAX_NODES).contains(&m) && pos0 + m <= max_seq,
        "attn_tree_prep range pos0={pos0} m={m} exceeds max_seq={max_seq}"
    );
    let ring_mask = raw_key_mask(idx_keys, m)?;
    let kernel = match format {
        KvFormat::Bf16 => "qwen4_attn_tree_prep_bf16",
        KvFormat::Q8 => "qwen4_attn_tree_prep_q8",
        KvFormat::Q4 => "qwen4_attn_tree_prep_q4",
        KvFormat::Nvfp4 => "qwen4_attn_tree_prep_nvfp4",
        KvFormat::Nvfp4H => bail!("tree verify has no nvfp4h kernels"),
    };
    let pipe = ctx.pipeline(kernel, SOURCE, MslVersion::V3_1)?;
    let delta_i32 = crate::kernels::Rope::delta_i32(rope_delta)?;
    pass.dispatch_at(
        &pipe,
        &[
            qg.binding(),
            q_norm.binding(),
            q_out.binding(),
            gate_out.binding(),
            k_new.binding(),
            k_norm.binding(),
            k_cache.values.binding(),
            kv_scales_binding(k_cache),
            v_new.binding(),
            v_cache.values.binding(),
            kv_scales_binding(v_cache),
            idx_qk.binding(),
            idx_q_norm.binding(),
            idx_q_out.binding(),
            idx_keys.binding(),
            tree_depths.binding(),
        ],
        &[
            &u32_bytes(d),
            &u32_bytes(INDEXER_D),
            &u32_bytes(rot),
            &u32_bytes(pos0),
            &f32_bytes(theta),
            &f32_bytes(eps),
            &u32_bytes(max_seq),
            &delta_i32.to_ne_bytes(),
            &u32_bytes(nq),
            &u32_bytes(nkv),
            &u32_bytes(n_idx),
            &ring_mask.to_ne_bytes(),
        ],
        Grid::Threadgroups {
            groups: (nq + 2 * nkv + n_idx + 1, m, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// Tree-masked split-64 dense attention + gated BF16 combine across all KV formats.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_tree_gated(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &KvCache,
    v_cache: &KvCache,
    gate: &Tensor,
    out: &Tensor,
    partials: &Tensor,
    stats: &Tensor,
    tree_masks: &Tensor,
    pos0: usize,
    m: usize,
    nq: usize,
    scale: f32,
) -> Result<()> {
    let format = Kv::pair_format(&k_cache.kv(), &v_cache.kv())?;
    let (nkv, max_seq, d) = k_cache.kv().shape();
    ensure!(
        d <= 256 && d.is_multiple_of(32) && nq.is_multiple_of(nkv),
        "sdpa_tree_gated invalid dims nq={nq} nkv={nkv} d={d}"
    );
    ensure!(
        (1..=TREE_MAX_NODES).contains(&m) && pos0 + m <= max_seq,
        "sdpa_tree_gated range pos0={pos0} m={m} exceeds max_seq={max_seq}"
    );
    let group = nq / nkv;
    let splits = (pos0 + m).div_ceil(SDPA_TREE_SPLIT).max(1);
    let total_heads = m * nq;
    ensure!(
        partials.numel() >= total_heads * splits * d
            && stats.numel() >= total_heads * splits * 2,
        "sdpa_tree_gated scratch too small for splits={splits}"
    );
    let h_groups_per_kv = group.div_ceil(4);
    let kernel = match format {
        KvFormat::Bf16 => "qwen4_sdpa_tree_split_bf16",
        KvFormat::Q8 => "qwen4_sdpa_tree_split_q8",
        KvFormat::Q4 => "qwen4_sdpa_tree_split_q4",
        KvFormat::Nvfp4 => "qwen4_sdpa_tree_split_nvfp4",
        KvFormat::Nvfp4H => bail!("tree verify has no nvfp4h kernels"),
    };
    let split_pipe = ctx.pipeline(kernel, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &split_pipe,
        &[
            q.binding(),
            k_cache.values.binding(),
            kv_scales_binding(k_cache),
            v_cache.values.binding(),
            kv_scales_binding(v_cache),
            partials.binding(),
            stats.binding(),
            tree_masks.binding(),
        ],
        &[
            &u32_bytes(d),
            &u32_bytes(max_seq),
            &u32_bytes(pos0),
            &u32_bytes(splits),
            &u32_bytes(nq),
            &u32_bytes(group),
            &f32_bytes(scale),
        ],
        Grid::Threadgroups {
            groups: (nkv * h_groups_per_kv, splits, m),
            threadgroup: (256, 1, 1),
        },
    )?;
    pass.level_barrier(&[partials, stats])?;

    let combine_pipe =
        ctx.pipeline("qwen4_sdpa_tree_combine_gate", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &combine_pipe,
        &[partials.binding(), stats.binding(), gate.binding(), out.binding()],
        &[&u32_bytes(d), &u32_bytes(splits), &u32_bytes(total_heads)],
        Grid::Threadgroups { groups: (total_heads, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Exact long-context QSA sparse tree attention + gated BF16 combine across all
/// KV formats. Computes per-node tree-local block keys, scores all visible
/// blocks, selects top-`k_max` blocks, attends over selected blocks + tail with
/// `path_lut` slot remapping, and applies the sigmoid output gate.
#[allow(clippy::too_many_arguments)]
pub fn qsa_tree_attention_gated(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &KvCache,
    v_cache: &KvCache,
    idx_q: &Tensor,
    idx_keys: &Tensor,
    idx_k_norm: &Tensor,
    blk_keys: &Tensor,
    extra_blk_keys: &Tensor,
    scores: &Tensor,
    sel: &Tensor,
    n_sel: &Tensor,
    gate: &Tensor,
    out: &Tensor,
    partials: &Tensor,
    stats: &Tensor,
    tree_depths: &Tensor,
    path_lut: &Tensor,
    pos0: usize,
    max_depth: usize,
    m: usize,
    nq: usize,
    n_idx: usize,
    ratio: usize,
    k_max: usize,
    rot: usize,
    theta: f32,
    eps: f32,
    rope_delta: i64,
    scale: f32,
) -> Result<()> {
    let format = Kv::pair_format(&k_cache.kv(), &v_cache.kv())?;
    let (nkv, max_seq, d) = k_cache.kv().shape();
    ensure!(
        d <= 256 && d.is_multiple_of(32) && nq.is_multiple_of(nkv),
        "qsa_tree_attention_gated invalid dims nq={nq} nkv={nkv} d={d}"
    );
    ensure!(
        (1..=TREE_MAX_NODES).contains(&m) && pos0 + m <= max_seq,
        "qsa_tree_attention_gated range pos0={pos0} m={m} exceeds max_seq={max_seq}"
    );
    ensure!(
        n_idx > 0 && n_idx <= 4 && ratio > 0,
        "qsa_tree_attention_gated requires 1 <= n_idx <= 4 and ratio > 0, got n_idx={n_idx} ratio={ratio}"
    );
    let nb_prefix = pos0 / ratio;
    let nb_max = (pos0 + max_depth + 1) / ratio;
    let max_extra = nb_max.saturating_sub(nb_prefix);
    let delta_i32 = crate::kernels::Rope::delta_i32(rope_delta)?;

    if max_extra > 0 {
        ensure!(
            extra_blk_keys.numel() >= m * max_extra * INDEXER_D,
            "extra_blk_keys too small for m={m} max_extra={max_extra}"
        );
        // The path rows lie past `pos0` and the open block before it.
        let ring_mask = raw_key_mask(idx_keys, m.max(ratio))?;
        let eb_pipe =
            ctx.pipeline("qwen4_qsa_tree_extra_blk_keys", SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &eb_pipe,
            &[
                idx_keys.binding(),
                idx_k_norm.binding(),
                extra_blk_keys.binding(),
                tree_depths.binding(),
                path_lut.binding(),
            ],
            &[
                &u32_bytes(INDEXER_D),
                &u32_bytes(ratio),
                &u32_bytes(pos0),
                &u32_bytes(max_extra),
                &u32_bytes(rot),
                &f32_bytes(theta),
                &f32_bytes(eps),
                &delta_i32.to_ne_bytes(),
                &ring_mask.to_ne_bytes(),
            ],
            Grid::Threadgroups {
                groups: (max_extra, m, 1),
                threadgroup: (INDEXER_D, 1, 1),
            },
        )?;
        pass.level_barrier(&[extra_blk_keys])?;
    }

    if nb_max > 0 {
        ensure!(
            scores.numel() >= m * nb_max,
            "QSA tree scores scratch too small for m={m} nb_max={nb_max}"
        );
        let inv_sqrt_d = 1.0f32 / (INDEXER_D as f32).sqrt();
        let sc_pipe =
            ctx.pipeline("qwen4_qsa_tree_scores_f32", SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &sc_pipe,
            &[
                idx_q.binding(),
                blk_keys.binding(),
                extra_blk_keys.binding(),
                scores.binding(),
                tree_depths.binding(),
            ],
            &[
                &u32_bytes(INDEXER_D),
                &u32_bytes(n_idx),
                &u32_bytes(nb_max),
                &u32_bytes(pos0),
                &u32_bytes(ratio),
                &u32_bytes(max_extra.max(1)),
                &f32_bytes(inv_sqrt_d),
            ],
            Grid::Threadgroups {
                groups: (nb_max.div_ceil(256), m, 1),
                threadgroup: (256, 1, 1),
            },
        )?;
        pass.level_barrier(&[scores])?;
    }

    let sel_pipe =
        ctx.pipeline("qwen4_qsa_tree_select_blocks", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &sel_pipe,
        &[scores.binding(), sel.binding(), n_sel.binding(), tree_depths.binding()],
        &[
            &u32_bytes(nb_max.max(1)),
            &u32_bytes(pos0),
            &u32_bytes(ratio),
            &u32_bytes(k_max),
        ],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (512, 1, 1) },
    )?;
    pass.level_barrier(&[sel, n_sel])?;

    let group = nq / nkv;
    let max_toks = k_max.min(nb_max) * ratio + ratio.saturating_sub(1);
    let splits = max_toks.div_ceil(QSA_TREE_SPLIT).max(1);
    let total_heads = m * nq;
    ensure!(
        partials.numel() >= total_heads * splits * d
            && stats.numel() >= total_heads * splits * 2,
        "qsa_tree_attention_gated partials/stats too small for splits={splits}"
    );
    let h_groups_per_kv = group.div_ceil(4);
    let attn_kernel = match format {
        KvFormat::Bf16 => "qwen4_qsa_tree_attn_split_bf16",
        KvFormat::Q8 => "qwen4_qsa_tree_attn_split_q8",
        KvFormat::Q4 => "qwen4_qsa_tree_attn_split_q4",
        KvFormat::Nvfp4 => "qwen4_qsa_tree_attn_split_nvfp4",
        KvFormat::Nvfp4H => bail!("tree verify has no nvfp4h kernels"),
    };
    let attn_pipe = ctx.pipeline(attn_kernel, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &attn_pipe,
        &[
            q.binding(),
            k_cache.values.binding(),
            kv_scales_binding(k_cache),
            v_cache.values.binding(),
            kv_scales_binding(v_cache),
            sel.binding(),
            n_sel.binding(),
            partials.binding(),
            stats.binding(),
            tree_depths.binding(),
            path_lut.binding(),
        ],
        &[
            &u32_bytes(d),
            &u32_bytes(max_seq),
            &u32_bytes(nq),
            &u32_bytes(group),
            &u32_bytes(k_max),
            &u32_bytes(ratio),
            &u32_bytes(pos0),
            &u32_bytes(splits),
            &f32_bytes(scale),
        ],
        Grid::Threadgroups {
            groups: (nkv * h_groups_per_kv, splits, m),
            threadgroup: (256, 1, 1),
        },
    )?;
    pass.level_barrier(&[partials, stats])?;

    let combine_pipe =
        ctx.pipeline("qwen4_sdpa_tree_combine_gate", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &combine_pipe,
        &[partials.binding(), stats.binding(), gate.binding(), out.binding()],
        &[&u32_bytes(d), &u32_bytes(splits), &u32_bytes(total_heads)],
        Grid::Threadgroups { groups: (total_heads, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// In-place ascending winning-path compaction of `k_cache`, `v_cache`, and
/// `idx_keys` (`pos0 + path_nodes[j]` -> `pos0 + j` for `j = 1..keep_len`).
#[allow(clippy::too_many_arguments)]
pub fn kv_idx_compact_tree(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    k_cache: &KvCache,
    v_cache: &KvCache,
    idx_keys: &Tensor,
    path_nodes: &Tensor,
    pos0: usize,
    keep_len: usize,
) -> Result<()> {
    if keep_len <= 1 {
        return Ok(());
    }
    let format = Kv::pair_format(&k_cache.kv(), &v_cache.kv())?;
    let (nkv, max_seq, d) = k_cache.kv().shape();
    ensure!(
        keep_len <= TREE_MAX_NODES && pos0 + keep_len <= max_seq,
        "kv_idx_compact_tree range pos0={pos0} keep_len={keep_len} exceeds TREE_MAX_NODES/max_seq={max_seq}"
    );
    ensure!(
        d <= 256 && d.is_multiple_of(32),
        "kv_idx_compact_tree requires head_dim <= 256 multiple of 32, got {d}"
    );
    let ring_mask = raw_key_mask(idx_keys, keep_len)?;
    let kernel = match format {
        KvFormat::Bf16 => "qwen4_kv_idx_compact_tree_bf16",
        KvFormat::Q8 => "qwen4_kv_idx_compact_tree_q8",
        KvFormat::Q4 => "qwen4_kv_idx_compact_tree_q4",
        KvFormat::Nvfp4 => "qwen4_kv_idx_compact_tree_nvfp4",
        KvFormat::Nvfp4H => bail!("tree verify has no nvfp4h kernels"),
    };
    let pipe = ctx.pipeline(kernel, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipe,
        &[
            k_cache.values.binding(),
            kv_scales_binding(k_cache),
            v_cache.values.binding(),
            kv_scales_binding(v_cache),
            idx_keys.binding(),
            path_nodes.binding(),
        ],
        &[
            &u32_bytes(d),
            &u32_bytes(INDEXER_D),
            &u32_bytes(max_seq),
            &u32_bytes(nkv),
            &u32_bytes(pos0),
            &u32_bytes(keep_len),
            &ring_mask.to_ne_bytes(),
        ],
        Grid::Threadgroups { groups: (nkv + 1, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// In-place ascending winning-path compaction of DFlash2 auxiliary taps
/// (`aux_buf` `[M, k_taps * H]` BF16, packed as `row_u32s = k_taps * H / 2`).
pub fn aux_compact_tree(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    aux_buf: &Tensor,
    path_nodes: &Tensor,
    row_bf16_elems: usize,
    keep_len: usize,
) -> Result<()> {
    if keep_len <= 1 {
        return Ok(());
    }
    ensure!(
        keep_len <= TREE_MAX_NODES && aux_buf.numel() >= keep_len * row_bf16_elems,
        "aux_compact_tree keep_len={keep_len} row_bf16_elems={row_bf16_elems} exceeds aux_buf numel={}",
        aux_buf.numel()
    );
    ensure!(
        row_bf16_elems.is_multiple_of(2),
        "aux_compact_tree requires even BF16 row width, got {row_bf16_elems}"
    );
    let row_u32s = row_bf16_elems / 2;
    let pipe = ctx.pipeline("qwen4_aux_compact_tree", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipe,
        &[aux_buf.binding(), path_nodes.binding()],
        &[&u32_bytes(row_u32s), &u32_bytes(keep_len)],
        Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Validates that `qwen4_tree` kernels support `kv_format`.
pub fn supports_kv_format(format: KvFormat) -> Result<()> {
    match format {
        KvFormat::Bf16 | KvFormat::Q8 | KvFormat::Q4 | KvFormat::Nvfp4 => Ok(()),
        // Drafts then verify as a linear chain, which nvfp4h supports.
        KvFormat::Nvfp4H => bail!("tree verify has no nvfp4h kernels"),
    }
}

/// Ensures `path_nodes` is a strictly ascending winning root-to-node path.
pub fn validate_path_nodes(path_nodes: &[u32], m: usize) -> Result<()> {
    ensure!(
        !path_nodes.is_empty() && path_nodes.len() <= m && m <= TREE_MAX_NODES,
        "invalid tree path length {} for m={m}",
        path_nodes.len()
    );
    ensure!(path_nodes[0] == 0, "winning path must start at root 0");
    for w in path_nodes.windows(2) {
        if w[1] <= w[0] || (w[1] as usize) >= m {
            bail!("winning path {path_nodes:?} not strictly ascending in 0..{m}");
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/qwen4_tree.rs"]
mod tests;
