//! Comprehensive unit tests for Qwen4 multi-branch speculative tree
//! verification schedules and GPU kernels (`src/kernels/qwen4_tree.rs` /
//! `src/kernels/vulkan/qwen4_tree.comp`).
//!
//! Every tree GPU kernel (PLE tree conv1d, GDN fused tree verify + branch
//! checkpointing + batched commit, batched conv-window commit, depth-indexed
//! Q/K/V + QSA indexer prep, dense tree-masked SDPA across all 4 KV formats,
//! long-context QSA sparse tree attention straddling block boundaries, and
//! winning-path KV/idx/aux compaction) is verified against serial chain
//! execution along EVERY root-to-leaf path in a multi-branch tree.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::cpu_ref;
use crate::engine::ngram::NgramHasher;
use crate::kernels::attention::{
    k_norm_rope_scatter_rows, kv_dequant_nvfp4, kv_dequant_q4, kv_dequant_q8,
    q_norm_rope_split_rows, scatter_kv, sdpa_prefill,
};
use crate::kernels::elementwise::sigmoid_mul_bf16;
use crate::kernels::gdn::{GdnVerifyRollback, gdn_verify_conv_gated_fused};
use crate::kernels::ple::ple_conv1d_prefill;
use crate::kernels::qsa::{
    self, SparseSplitScratch, qsa_attention_bf16_gated, qsa_block_keys, qsa_prep_q,
    qsa_scatter_keys, qsa_scores, qsa_select_blocks,
};
use crate::kernels::{Pos, Rope};

fn random_f32(rng: &mut StdRng, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..n).map(|_| rng.gen_range(lo..hi)).collect()
}

/// 16-node multi-branch tree with 5 distinct root-to-leaf paths, multiple
/// branch points (nodes 0, 1, 2, 4, 7), and depths up to 6:
///
/// ```text
/// 0 (d=0)
/// ├── 1 (d=1)
/// │   ├── 2 (d=2)
/// │   │   ├── 5 (d=3) -> 9 (d=4) -> 13 (d=5) -> 15 (d=6)
/// │   │   └── 6 (d=3)
/// │   └── 3 (d=2) -> 7 (d=3)
/// │       ├── 10 (d=4)
/// │       └── 11 (d=4) -> 14 (d=5)
/// └── 4 (d=1)
///     ├── 8 (d=2) -> 12 (d=3)
///     └── (root also branches directly to 4)
/// ```
fn sample_branching_tree_16() -> VerifyTree {
    let tokens: Vec<u32> = (100..116).collect();
    let parents: Vec<u32> = vec![
        0,  // 0: root
        0,  // 1
        1,  // 2
        1,  // 3
        0,  // 4
        2,  // 5
        2,  // 6
        3,  // 7
        4,  // 8
        5,  // 9
        7,  // 10
        7,  // 11
        8,  // 12
        9,  // 13
        11, // 14
        13, // 15
    ];
    VerifyTree::from_tokens_parents(tokens, parents).expect("valid 16-node tree")
}

/// 12-node multi-branch tree for attention / QSA tests (4 distinct leaves,
/// depths up to 5).
fn sample_branching_tree_12() -> VerifyTree {
    let tokens: Vec<u32> = (200..212).collect();
    let parents: Vec<u32> = vec![
        0, // 0: root
        0, // 1
        0, // 2
        1, // 3
        1, // 4
        2, // 5
        3, // 6
        4, // 7
        5, // 8
        6, // 9
        7, // 10
        9, // 11
    ];
    VerifyTree::from_tokens_parents(tokens, parents).expect("valid 12-node tree")
}

/// Returns all root-to-leaf node-index paths in `tree`.
fn root_to_leaf_paths(tree: &VerifyTree) -> Vec<Vec<u32>> {
    let m = tree.len();
    let mut has_child = vec![false; m];
    for row in tree.rows.iter().skip(1) {
        has_child[row.parent.unwrap_or(0) as usize] = true;
    }
    let mut paths = Vec::new();
    for (leaf, &has_children) in has_child.iter().enumerate() {
        if !has_children {
            paths.push(tree.path_to_root(leaf).expect("path to root"));
        }
    }
    paths
}

fn gather_rows(data: &[f32], cols: usize, path: &[u32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(path.len() * cols);
    for &node in path {
        let start = node as usize * cols;
        out.extend_from_slice(&data[start..start + cols]);
    }
    out
}

fn assert_u16_exact(actual: &[u16], expected: &[u16], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            a, b,
            "{label}: first mismatch at elem {i}: got 0x{a:04x} expected 0x{b:04x}"
        );
    }
}

fn tensor_u16_bits(t: &Tensor) -> Vec<u16> {
    bytemuck::cast_slice::<u8, u16>(t.raw_bytes()).to_vec()
}

// --- CPU schedule tests ----------------------------------------------------

#[test]
fn tree_schedule_linear_chain_uses_zero_checkpoints() {
    let tokens: Vec<u32> = (10..26).collect();
    let parents: Vec<u32> = (0..16).map(|i| if i == 0 { 0 } else { i - 1 }).collect();
    let tree = VerifyTree::from_tokens_parents(tokens, parents).expect("chain");
    let sched = TreeSchedule::build(&tree).expect("schedule");
    assert_eq!(sched.m, 16);
    assert_eq!(sched.max_depth, 15);
    assert_eq!(sched.peak_ckpt_slots, 0);
    for step in 0..16 {
        let op = sched.gdn_dfs_ops[step];
        let node = (op & 0xFF) as usize;
        let load = (op >> 8) & 0xFF;
        let save = (op >> 16) & 0xFF;
        assert_eq!(node, step);
        assert_eq!(load, TREE_NO_SLOT);
        assert_eq!(save, TREE_NO_SLOT);
    }
}

fn verify_dfs_schedule_simulation(
    tree: &VerifyTree,
    max_expected_slots: usize,
) -> usize {
    let sched = TreeSchedule::build(tree).expect("schedule");
    assert!(
        sched.peak_ckpt_slots <= max_expected_slots
            && sched.peak_ckpt_slots <= TREE_MAX_CKPT,
        "peak ckpt slots {} exceeded bound {max_expected_slots}",
        sched.peak_ckpt_slots
    );

    // Simulate state evolution with integer tags: state_of(node) = (state_of(parent) * 31 + node + 1).
    let mut cur_state = 7u64;
    let mut ckpt = [0u64; TREE_MAX_CKPT];
    let mut visited = vec![false; sched.m];
    let mut final_state = vec![0u64; sched.m];

    for step in 0..sched.m {
        let op = sched.gdn_dfs_ops[step];
        let node = (op & 0xFF) as usize;
        let load = ((op >> 8) & 0xFF) as usize;
        let save = ((op >> 16) & 0xFF) as usize;
        assert!(!visited[node], "node {node} visited twice");
        visited[node] = true;
        if load < TREE_MAX_CKPT {
            cur_state = ckpt[load];
        }
        cur_state = cur_state.wrapping_mul(31).wrapping_add(node as u64 + 1);
        final_state[node] = cur_state;
        if save < TREE_MAX_CKPT {
            ckpt[save] = cur_state;
        }
    }
    assert!(visited.iter().all(|&v| v));

    // Verify every node's simulated state matches direct root-to-node replay.
    for (node, &state) in final_state.iter().enumerate() {
        let path = tree.path_to_root(node).expect("path");
        let mut expected = 7u64;
        for &p in &path {
            expected = expected.wrapping_mul(31).wrapping_add(p as u64 + 1);
        }
        assert_eq!(
            state, expected,
            "DFS checkpoint simulation mismatch at node {node}"
        );
    }
    sched.peak_ckpt_slots
}

#[test]
fn tree_schedule_dfs_branch_checkpointing_is_exact() {
    verify_dfs_schedule_simulation(&sample_branching_tree_16(), 4);

    // 1-node degenerate tree: zero checkpoints.
    let single = VerifyTree::from_tokens_parents(vec![42], vec![0]).expect("1-node");
    assert_eq!(verify_dfs_schedule_simulation(&single, 0), 0);

    // Depth-1 star with 15 children (16 nodes total): root checkpoint reused by all 15 leaves.
    let star =
        VerifyTree::from_tokens_parents((0..16).collect(), vec![0; 16]).expect("star");
    assert_eq!(verify_dfs_schedule_simulation(&star, 1), 1);

    // 7-branch caterpillar (16 nodes: spine 0->1->...->8, each of 0..7 also has a leaf).
    let mut cat_parents = vec![0u32];
    cat_parents.extend(0..8);
    cat_parents.extend(0..7);
    let caterpillar =
        VerifyTree::from_tokens_parents((0..16).collect(), cat_parents).expect("cat");
    assert_eq!(verify_dfs_schedule_simulation(&caterpillar, 1), 1);

    // 16-node complete binary tree (parents[i] = (i - 1) / 2): peak_ckpt_slots == 3.
    let bin_parents: Vec<u32> =
        (0..16u32).map(|i| if i == 0 { 0 } else { (i - 1) / 2 }).collect();
    let binary =
        VerifyTree::from_tokens_parents((0..16).collect(), bin_parents).expect("bin");
    assert_eq!(verify_dfs_schedule_simulation(&binary, 3), 3);
}

#[test]
fn ple_node_hists_match_serial_ngram_advance() {
    let tree = sample_branching_tree_16();
    let hist0 = [42u32, 99u32];
    let hists = TreeSchedule::ple_node_hists(&tree, hist0);
    assert_eq!(hists.len(), tree.len());
    for (node, &hist) in hists.iter().enumerate() {
        let path = tree.path_to_root(node).expect("path");
        let prefix_tokens: Vec<u32> = path[..path.len() - 1]
            .iter()
            .map(|&n| tree.rows[n as usize].token)
            .collect();
        let expected = NgramHasher::advance(hist0, &prefix_tokens);
        assert_eq!(hist, expected, "PLE hist mismatch at node {node}");
    }
}

// --- GPU kernel tests ------------------------------------------------------

#[test]
fn ple_conv1d_tree_and_window_commit_match_serial_every_path() {
    let ctx = MetalContext::new().expect("vulkan context");
    let mut rng = StdRng::seed_from_u64(401);
    let tree = sample_branching_tree_16();
    let sched = TreeSchedule::build(&tree).expect("schedule");
    let (m, c, kd, dil) = (tree.len(), 512usize, 4usize, 3usize);
    let s = (kd - 1) * dil;

    let win0 = cpu_ref::round_bf16(&random_f32(&mut rng, c * s, -0.5, 0.5));
    let x_all = cpu_ref::round_bf16(&random_f32(&mut rng, m * c, -0.5, 0.5));
    let w_conv = cpu_ref::round_bf16(&random_f32(&mut rng, kd * c, -0.4, 0.4));
    let base_all = cpu_ref::round_bf16(&random_f32(&mut rng, m * c, -0.5, 0.5));
    let hyper0_all = cpu_ref::round_bf16(&random_f32(&mut rng, m * c, -0.5, 0.5));

    let taps = sched.ple_tap_sources(kd, dil).expect("ple taps");
    let t_win0 = Tensor::from_f32_as_bf16(&ctx, &win0, &[c, s]).expect("win0");
    let t_x = Tensor::from_f32_as_bf16(&ctx, &x_all, &[m, c]).expect("x");
    let t_w = Tensor::from_f32_as_bf16(&ctx, &w_conv, &[kd, c]).expect("w");
    let t_base = Tensor::from_f32_as_bf16(&ctx, &base_all, &[m, c]).expect("base");
    let t_hyper_tree =
        Tensor::from_f32_as_bf16(&ctx, &hyper0_all, &[m, c]).expect("hyper");
    let t_taps = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&taps),
        &[taps.len()],
        DType::U32,
    )
    .expect("taps");

    let pass = ctx.begin().expect("pass");
    ple_conv1d_tree_bf16(
        &ctx,
        &pass,
        &t_win0,
        &t_x,
        &t_w,
        &t_base,
        &t_hyper_tree,
        &t_taps,
        dil,
    )
    .expect("ple tree");
    pass.commit_wait().expect("commit");
    let tree_hyper_bits = tensor_u16_bits(&t_hyper_tree);

    let t_path = Tensor::zeros(&ctx, &[TREE_MAX_NODES], DType::U32).expect("path");
    let t_win_commit = Tensor::zeros(&ctx, &[c, s], DType::BF16).expect("win_commit");
    let t_ptrs = Tensor::zeros(&ctx, &[6], DType::U32).expect("ptrs");
    let (w0b, w0o) = t_win0.binding();
    let (xb, xo) = t_x.binding();
    let (wcb, wco) = t_win_commit.binding();
    let ptrs_u64 = [
        w0b.address() + w0o as u64,
        xb.address() + xo as u64,
        wcb.address() + wco as u64,
    ];
    t_ptrs.write_bytes(bytemuck::cast_slice(&ptrs_u64)).expect("ptrs");

    for path in root_to_leaf_paths(&tree) {
        let len = path.len();
        let x_p = gather_rows(&x_all, c, &path);
        let base_p = gather_rows(&base_all, c, &path);
        let hyper0_p = gather_rows(&hyper0_all, c, &path);

        let t_x_p = Tensor::from_f32_as_bf16(&ctx, &x_p, &[len, c]).expect("x_p");
        let t_base_p =
            Tensor::from_f32_as_bf16(&ctx, &base_p, &[len, c]).expect("base_p");
        let t_hyper_p =
            Tensor::from_f32_as_bf16(&ctx, &hyper0_p, &[len, c]).expect("hyper_p");
        let t_win_serial = Tensor::zeros(&ctx, &[c, s], DType::BF16).expect("win_ser");

        t_path
            .view(0, &[len])
            .expect("path view")
            .write_bytes(bytemuck::cast_slice(&path))
            .expect("path write");
        let pass = ctx.begin().expect("pass");
        ple_conv1d_prefill(
            &ctx,
            &pass,
            &t_win0,
            &t_win_serial,
            &t_x_p,
            &t_w,
            &t_base_p,
            &t_hyper_p,
            dil,
        )
        .expect("serial ple");
        conv_window_tree_commit_batched(&ctx, &pass, &t_ptrs, &t_path, 1, c, s, len)
            .expect("win commit");
        pass.commit_wait().expect("commit");

        let ser_hyper_bits = tensor_u16_bits(&t_hyper_p);
        for (j, &node) in path.iter().enumerate() {
            let n = node as usize;
            assert_u16_exact(
                &tree_hyper_bits[n * c..(n + 1) * c],
                &ser_hyper_bits[j * c..(j + 1) * c],
                &format!("PLE hyper path={path:?} node={node}"),
            );
        }
        assert_u16_exact(
            &tensor_u16_bits(&t_win_commit),
            &tensor_u16_bits(&t_win_serial),
            &format!("PLE conv window commit path={path:?}"),
        );
    }
}

fn run_gdn_tree_parity(gate: GdnGate) {
    let ctx = MetalContext::new().expect("vulkan context");
    if ctx.max_workgroup_invocations() < 512 {
        return;
    }
    let mut rng = StdRng::seed_from_u64(match gate {
        GdnGate::Sigmoid => 402,
        GdnGate::Silu => 403,
    });
    let tree = sample_branching_tree_16();
    let sched = TreeSchedule::build(&tree).expect("schedule");
    let (m, h, hk) = (tree.len(), 8usize, 4usize);
    let c = (2 * hk + h) * GDN_HEAD_DIM;
    let dim_v = h * GDN_HEAD_DIM;
    let scale = 1.0f32 / (GDN_HEAD_DIM as f32).sqrt();
    let eps = 1e-6f32;

    let qkv_all = cpu_ref::round_bf16(&random_f32(&mut rng, m * c, -0.4, 0.4));
    let win0 = cpu_ref::round_bf16(&random_f32(&mut rng, c * 3, -0.4, 0.4));
    let conv_w = cpu_ref::round_bf16(&random_f32(&mut rng, 4 * c, -0.3, 0.3));
    let a_all = cpu_ref::round_bf16(&random_f32(&mut rng, m * h, -1.0, 1.0));
    let b_all = cpu_ref::round_bf16(&random_f32(&mut rng, m * h, -1.0, 1.0));
    let a_log = random_f32(&mut rng, h, -2.0, 0.5);
    let dt_bias = cpu_ref::round_bf16(&random_f32(&mut rng, h, -0.5, 0.5));
    let state0 = random_f32(&mut rng, h * GDN_HEAD_DIM * GDN_HEAD_DIM, -0.2, 0.2);
    let z_all = cpu_ref::round_bf16(&random_f32(&mut rng, m * dim_v, -0.8, 0.8));
    let norm_w = random_f32(&mut rng, GDN_HEAD_DIM, 0.5, 1.5);

    let t_qkv = Tensor::from_f32_as_bf16(&ctx, &qkv_all, &[m, c]).expect("qkv");
    let t_win0 = Tensor::from_f32_as_bf16(&ctx, &win0, &[c, 3]).expect("win0");
    let t_cw = Tensor::from_f32_as_bf16(&ctx, &conv_w, &[4, c]).expect("cw");
    let t_a = Tensor::from_f32_as_bf16(&ctx, &a_all, &[m, h]).expect("a");
    let t_b = Tensor::from_f32_as_bf16(&ctx, &b_all, &[m, h]).expect("b");
    let t_alog = Tensor::from_f32(&ctx, &a_log, &[h]).expect("a_log");
    let t_dt = Tensor::from_f32_as_bf16(&ctx, &dt_bias, &[h]).expect("dt");
    let t_state0 =
        Tensor::from_f32(&ctx, &state0, &[h, GDN_HEAD_DIM, GDN_HEAD_DIM]).expect("s0");
    let t_z = Tensor::from_f32_as_bf16(&ctx, &z_all, &[m, dim_v]).expect("z");
    let t_nw = Tensor::from_f32(&ctx, &norm_w, &[GDN_HEAD_DIM]).expect("nw");
    let t_out_tree = Tensor::zeros(&ctx, &[m, dim_v], DType::BF16).expect("out");
    let t_ckpt = Tensor::zeros(
        &ctx,
        &[TREE_MAX_CKPT, h, GDN_HEAD_DIM, GDN_HEAD_DIM],
        DType::F32,
    )
    .expect("ckpt");
    let t_def_kv =
        Tensor::zeros(&ctx, &[TREE_MAX_NODES, 2 * h, GDN_HEAD_DIM], DType::BF16)
            .expect("def_kv");
    let t_def_g =
        Tensor::zeros(&ctx, &[TREE_MAX_NODES, 3, h], DType::F32).expect("def_g");
    let t_conv_in =
        Tensor::zeros(&ctx, &[TREE_MAX_NODES, c], DType::BF16).expect("conv_in");
    let t_taps = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&sched.gdn_conv_taps),
        &[TREE_MAX_NODES * 3],
        DType::U32,
    )
    .expect("taps");
    let t_dfs = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&sched.gdn_dfs_ops),
        &[TREE_MAX_NODES],
        DType::U32,
    )
    .expect("dfs");

    let pass = ctx.begin().expect("pass");
    gdn_tree_verify_fused(
        &ctx,
        &pass,
        &t_qkv,
        &t_win0,
        &t_cw,
        &t_a,
        &t_b,
        &t_alog,
        &t_dt,
        &t_state0,
        &t_z,
        &t_nw,
        &t_out_tree,
        &t_ckpt,
        &t_def_kv,
        &t_def_g,
        &t_conv_in,
        &t_taps,
        &t_dfs,
        scale,
        hk,
        eps,
        gate,
    )
    .expect("gdn tree verify");
    pass.commit_wait().expect("commit");

    // Live state0 must remain completely untouched after tree verify.
    assert_eq!(t_state0.to_f32().expect("s0 after"), state0);
    let tree_out_bits = tensor_u16_bits(&t_out_tree);

    let t_path = Tensor::zeros(&ctx, &[TREE_MAX_NODES], DType::U32).expect("path");
    let t_gdn_ptrs = Tensor::zeros(&ctx, &[6], DType::U32).expect("gdn ptrs");
    let t_win_ptrs = Tensor::zeros(&ctx, &[6], DType::U32).expect("win ptrs");

    for full_path in root_to_leaf_paths(&tree) {
        // Test both the full root-to-leaf path AND a mid-path truncation (e.g.
        // stop token mid-branch).
        let mut prefixes = vec![full_path.clone()];
        if full_path.len() >= 3 {
            prefixes.push(full_path[..full_path.len() - 1].to_vec());
        }
        for path in prefixes {
            let len = path.len();
            let qkv_p = gather_rows(&qkv_all, c, &path);
            let a_p = gather_rows(&a_all, h, &path);
            let b_p = gather_rows(&b_all, h, &path);
            let z_p = gather_rows(&z_all, dim_v, &path);

            let t_qkv_p =
                Tensor::from_f32_as_bf16(&ctx, &qkv_p, &[len, c]).expect("qkv_p");
            let t_a_p = Tensor::from_f32_as_bf16(&ctx, &a_p, &[len, h]).expect("a_p");
            let t_b_p = Tensor::from_f32_as_bf16(&ctx, &b_p, &[len, h]).expect("b_p");
            let t_z_p =
                Tensor::from_f32_as_bf16(&ctx, &z_p, &[len, dim_v]).expect("z_p");
            let t_state_ser =
                Tensor::from_f32(&ctx, &state0, &[h, GDN_HEAD_DIM, GDN_HEAD_DIM])
                    .expect("s_ser");
            let t_win_ser = Tensor::zeros(&ctx, &[c, 3], DType::BF16).expect("w_ser");
            let t_out_ser =
                Tensor::zeros(&ctx, &[len, dim_v], DType::BF16).expect("o_ser");

            let t_state_commit =
                Tensor::from_f32(&ctx, &state0, &[h, GDN_HEAD_DIM, GDN_HEAD_DIM])
                    .expect("s_commit");
            let t_win_commit =
                Tensor::zeros(&ctx, &[c, 3], DType::BF16).expect("w_commit");

            let (scb, sco) = t_state_commit.binding();
            let (kvb, kvo) = t_def_kv.binding();
            let (gb, go) = t_def_g.binding();
            t_gdn_ptrs
                .write_bytes(bytemuck::cast_slice(&[
                    scb.address() + sco as u64,
                    kvb.address() + kvo as u64,
                    gb.address() + go as u64,
                ]))
                .expect("gdn ptrs");

            let (w0b, w0o) = t_win0.binding();
            let (cib, cio) = t_conv_in.binding();
            let (wcb, wco) = t_win_commit.binding();
            t_win_ptrs
                .write_bytes(bytemuck::cast_slice(&[
                    w0b.address() + w0o as u64,
                    cib.address() + cio as u64,
                    wcb.address() + wco as u64,
                ]))
                .expect("win ptrs");

            t_path
                .view(0, &[len])
                .expect("path view")
                .write_bytes(bytemuck::cast_slice(&path))
                .expect("path write");

            let pass = ctx.begin().expect("pass");
            let did_fused = gdn_verify_conv_gated_fused(
                &ctx,
                &pass,
                &t_qkv_p,
                &t_win0,
                &t_win_ser,
                &t_cw,
                &t_a_p,
                &t_b_p,
                &t_alog,
                &t_dt,
                &t_state_ser,
                &t_z_p,
                &t_nw,
                &t_out_ser,
                scale,
                hk,
                GdnVerifyRollback::None,
                None,
                true,
                eps,
                gate,
            )
            .expect("serial gdn");
            assert!(did_fused, "serial GDN fused verify must be available");
            gdn_tree_commit_batched(&ctx, &pass, &t_gdn_ptrs, &t_path, 1, h, len)
                .expect("gdn commit");
            conv_window_tree_commit_batched(
                &ctx,
                &pass,
                &t_win_ptrs,
                &t_path,
                1,
                c,
                3,
                len,
            )
            .expect("win commit");
            pass.commit_wait().expect("commit");

            let ser_out_bits = tensor_u16_bits(&t_out_ser);
            for (j, &node) in path.iter().enumerate() {
                let n = node as usize;
                assert_u16_exact(
                    &tree_out_bits[n * dim_v..(n + 1) * dim_v],
                    &ser_out_bits[j * dim_v..(j + 1) * dim_v],
                    &format!("GDN out gate={gate:?} path={path:?} node={node}"),
                );
            }
            cpu_ref::assert_close(
                &t_state_commit.to_f32().expect("s_commit"),
                &t_state_ser.to_f32().expect("s_ser"),
                1e-6,
                1e-6,
            );
            assert_u16_exact(
                &tensor_u16_bits(&t_win_commit),
                &tensor_u16_bits(&t_win_ser),
                &format!("GDN conv window commit gate={gate:?} path={path:?}"),
            );
        }
    }
}

#[test]
fn gdn_tree_verify_and_commit_match_serial_sigmoid() {
    run_gdn_tree_parity(GdnGate::Sigmoid);
}

#[test]
fn gdn_tree_verify_and_commit_match_serial_silu() {
    run_gdn_tree_parity(GdnGate::Silu);
}

/// Rows of the tree arms' raw-key ring; the serial arms keep every row.
const TREE_RING: usize = 32;

/// The ring that a session at `pos0` holds of the raw keys `all`.
fn raw_key_ring(ctx: &MetalContext, all: &Tensor, pos0: usize) -> Tensor {
    let row = 2 * INDEXER_D;
    let mut bytes = vec![0u8; TREE_RING * row];
    for p in pos0 - TREE_RING..pos0 {
        bytes[p % TREE_RING * row..][..row]
            .copy_from_slice(&all.raw_bytes()[p * row..][..row]);
    }
    Tensor::from_bytes(ctx, &bytes, &[TREE_RING, INDEXER_D], DType::BF16).expect("ring")
}

fn run_dense_attn_tree_parity(format: KvFormat) {
    let ctx = MetalContext::new().expect("vulkan context");
    let mut rng = StdRng::seed_from_u64(410 + format as u64);
    let tree = sample_branching_tree_12();
    let sched = TreeSchedule::build(&tree).expect("schedule");
    let (m, nq, nkv, d, rot, n_idx) =
        (tree.len(), 16usize, 2usize, 256usize, 64usize, 4usize);
    // Past SDPA_TREE_SPLIT=64, and the tree wraps the raw-key ring at 96.
    let pos0 = 90usize;
    let cap = 256usize;
    let theta = 10_000_000.0f32;
    let eps = 1e-6f32;
    let scale = 1.0f32 / (d as f32).sqrt();

    // Random prefix K/V + indexer keys in [0..pos0).
    let pre_k = cpu_ref::round_bf16(&random_f32(&mut rng, pos0 * nkv * d, -0.5, 0.5));
    let pre_v = cpu_ref::round_bf16(&random_f32(&mut rng, pos0 * nkv * d, -0.5, 0.5));
    let pre_idx =
        cpu_ref::round_bf16(&random_f32(&mut rng, pos0 * INDEXER_D, -0.5, 0.5));

    let q_norm = cpu_ref::round_bf16(&random_f32(&mut rng, d, -0.2, 0.2));
    let k_norm = cpu_ref::round_bf16(&random_f32(&mut rng, d, -0.2, 0.2));
    let idx_q_norm = cpu_ref::round_bf16(&random_f32(&mut rng, INDEXER_D, -0.2, 0.2));

    let qg_all = cpu_ref::round_bf16(&random_f32(&mut rng, m * nq * 2 * d, -0.4, 0.4));
    let k_all = cpu_ref::round_bf16(&random_f32(&mut rng, m * nkv * d, -0.4, 0.4));
    let v_all = cpu_ref::round_bf16(&random_f32(&mut rng, m * nkv * d, -0.4, 0.4));
    let idx_qk_all = cpu_ref::round_bf16(&random_f32(
        &mut rng,
        m * (n_idx + 1) * INDEXER_D,
        -0.4,
        0.4,
    ));

    let make_prefix_caches = || -> (KvCache, KvCache, Tensor) {
        let kc = KvCache::zeros(&ctx, format, nkv, cap, d).expect("kc");
        let vc = KvCache::zeros(&ctx, format, nkv, cap, d).expect("vc");
        let t_pre_k =
            Tensor::from_f32_as_bf16(&ctx, &pre_k, &[pos0, nkv, d]).expect("pk");
        let t_pre_v =
            Tensor::from_f32_as_bf16(&ctx, &pre_v, &[pos0, nkv, d]).expect("pv");
        let idx_keys = Tensor::zeros(&ctx, &[cap, INDEXER_D], DType::BF16).expect("ik");
        let t_pre_idx =
            Tensor::from_f32_as_bf16(&ctx, &pre_idx, &[pos0, INDEXER_D]).expect("pi");
        let pass = ctx.begin().expect("pass");
        scatter_kv(&ctx, &pass, &kc, &t_pre_k, Pos::host(0)).expect("sk");
        scatter_kv(&ctx, &pass, &vc, &t_pre_v, Pos::host(0)).expect("sv");
        crate::kernels::elementwise::copy_words(
            &ctx,
            &pass,
            &t_pre_idx,
            &idx_keys.view(0, &[pos0, INDEXER_D]).expect("ikv"),
        )
        .expect("copy idx");
        pass.commit_wait().expect("commit");
        (kc, vc, idx_keys)
    };

    let (kc_tree, vc_tree, idx_all) = make_prefix_caches();
    let idx_tree = raw_key_ring(&ctx, &idx_all, pos0);
    let t_qn = Tensor::from_f32_as_bf16(&ctx, &q_norm, &[d]).expect("qn");
    let t_kn = Tensor::from_f32_as_bf16(&ctx, &k_norm, &[d]).expect("kn");
    let t_iqn = Tensor::from_f32_as_bf16(&ctx, &idx_q_norm, &[INDEXER_D]).expect("iqn");
    let t_qg = Tensor::from_f32_as_bf16(&ctx, &qg_all, &[m, nq * 2 * d]).expect("qg");
    let t_k = Tensor::from_f32_as_bf16(&ctx, &k_all, &[m, nkv, d]).expect("k");
    let t_v = Tensor::from_f32_as_bf16(&ctx, &v_all, &[m, nkv, d]).expect("v");
    let t_iqk =
        Tensor::from_f32_as_bf16(&ctx, &idx_qk_all, &[m, (n_idx + 1) * INDEXER_D])
            .expect("iqk");
    let t_q = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).expect("q");
    let t_gate = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).expect("gate");
    let t_iq = Tensor::zeros(&ctx, &[m, n_idx, INDEXER_D], DType::BF16).expect("iq");
    let t_out_tree = Tensor::zeros(&ctx, &[m, nq * d], DType::BF16).expect("out");
    let splits = (pos0 + m).div_ceil(SDPA_TREE_SPLIT);
    let t_partials =
        Tensor::zeros(&ctx, &[m * nq * splits, d], DType::F32).expect("part");
    let t_stats =
        Tensor::zeros(&ctx, &[m * nq * splits, 2], DType::F32).expect("stats");
    let t_depths = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&sched.depths),
        &[TREE_MAX_NODES],
        DType::U32,
    )
    .expect("depths");
    let t_masks = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&sched.masks),
        &[TREE_MAX_NODES],
        DType::U32,
    )
    .expect("masks");

    let pass = ctx.begin().expect("pass");
    attn_tree_prep(
        &ctx, &pass, &t_qg, &t_qn, &t_q, &t_gate, &t_k, &t_kn, &kc_tree, &t_v,
        &vc_tree, &t_iqk, &t_iqn, &t_iq, &idx_tree, &t_depths, nq, n_idx, rot, pos0, m,
        theta, eps, 0,
    )
    .expect("attn tree prep");
    pass.memory_barrier().expect("barrier");
    sdpa_tree_gated(
        &ctx,
        &pass,
        &t_q,
        &kc_tree,
        &vc_tree,
        &t_gate,
        &t_out_tree,
        &t_partials,
        &t_stats,
        &t_masks,
        pos0,
        m,
        nq,
        scale,
    )
    .expect("sdpa tree");
    pass.commit_wait().expect("commit");
    let out_tree_f32 = t_out_tree.to_f32().expect("out f32");

    // Compare against production serial Q/K prep + SDPA + sigmoid_mul on every path.
    let mut compacted_checked = false;
    for path in root_to_leaf_paths(&tree) {
        let len = path.len();
        let (kc_s, vc_s, idx_s) = make_prefix_caches();
        let qg_p = gather_rows(&qg_all, nq * 2 * d, &path);
        let k_p = gather_rows(&k_all, nkv * d, &path);
        let v_p = gather_rows(&v_all, nkv * d, &path);
        let iqk_p = gather_rows(&idx_qk_all, (n_idx + 1) * INDEXER_D, &path);

        let t_qg_p =
            Tensor::from_f32_as_bf16(&ctx, &qg_p, &[len, nq * 2 * d]).expect("qgp");
        let t_k_p = Tensor::from_f32_as_bf16(&ctx, &k_p, &[len, nkv, d]).expect("kp");
        let t_v_p = Tensor::from_f32_as_bf16(&ctx, &v_p, &[len, nkv, d]).expect("vp");
        let t_iqk_p =
            Tensor::from_f32_as_bf16(&ctx, &iqk_p, &[len, (n_idx + 1) * INDEXER_D])
                .expect("iqkp");
        let t_q_p = Tensor::zeros(&ctx, &[len, nq, d], DType::BF16).expect("qp");
        let t_gate_p = Tensor::zeros(&ctx, &[len, nq, d], DType::BF16).expect("gp");
        let t_attn_o = Tensor::zeros(&ctx, &[len, nq, d], DType::BF16).expect("ao");
        let t_out_ser = Tensor::zeros(&ctx, &[len, nq * d], DType::BF16).expect("os");

        let pass = ctx.begin().expect("pass");
        q_norm_rope_split_rows(
            &ctx,
            &pass,
            &t_qg_p,
            &t_qn,
            &t_q_p,
            &t_gate_p,
            rot,
            Pos::host(pos0),
            theta,
            eps,
            0,
        )
        .expect("q prep");
        k_norm_rope_scatter_rows(
            &ctx,
            &pass,
            &t_k_p,
            &t_kn,
            &kc_s,
            rot,
            Pos::host(pos0),
            theta,
            eps,
            0,
        )
        .expect("k prep");
        scatter_kv(&ctx, &pass, &vc_s, &t_v_p, Pos::host(pos0)).expect("v scat");
        qsa_scatter_keys(&ctx, &pass, &t_iqk_p, &idx_s, n_idx, Pos::host(pos0))
            .expect("idx scat");
        pass.memory_barrier().expect("barrier");

        let (k_bf16, v_bf16) = if format == KvFormat::Bf16 {
            (kc_s.values.clone(), vc_s.values.clone())
        } else {
            let ks = Tensor::zeros(&ctx, &[nkv, cap, d], DType::BF16).expect("ks");
            let vs = Tensor::zeros(&ctx, &[nkv, cap, d], DType::BF16).expect("vs");
            match format {
                KvFormat::Q8 => {
                    kv_dequant_q8(&ctx, &pass, &kc_s, &ks, pos0 + len).expect("dqk");
                    kv_dequant_q8(&ctx, &pass, &vc_s, &vs, pos0 + len).expect("dqv");
                }
                KvFormat::Q4 => {
                    kv_dequant_q4(&ctx, &pass, &kc_s, &ks, pos0 + len).expect("dqk");
                    kv_dequant_q4(&ctx, &pass, &vc_s, &vs, pos0 + len).expect("dqv");
                }
                KvFormat::Nvfp4 => {
                    kv_dequant_nvfp4(&ctx, &pass, &kc_s, &ks, pos0 + len).expect("dqk");
                    kv_dequant_nvfp4(&ctx, &pass, &vc_s, &vs, pos0 + len).expect("dqv");
                }
                KvFormat::Bf16 | KvFormat::Nvfp4H => unreachable!(),
            }
            pass.memory_barrier().expect("barrier");
            (ks, vs)
        };
        sdpa_prefill(
            &ctx,
            &pass,
            &t_q_p,
            &k_bf16,
            &v_bf16,
            &t_attn_o,
            Pos::host(pos0),
            scale,
        )
        .expect("sdpa ser");
        pass.memory_barrier().expect("barrier");
        sigmoid_mul_bf16(&ctx, &pass, &t_gate_p, &t_attn_o, &t_out_ser)
            .expect("sigmul");
        pass.commit_wait().expect("commit");

        let out_ser_f32 = t_out_ser.to_f32().expect("ser f32");
        let row_w = nq * d;
        for (j, &node) in path.iter().enumerate() {
            let n = node as usize;
            cpu_ref::assert_close(
                &out_tree_f32[n * row_w..(n + 1) * row_w],
                &out_ser_f32[j * row_w..(j + 1) * row_w],
                3e-3,
                1e-2,
            );
        }

        // Verify winning-path KV + indexer compaction on a non-contiguous path.
        if !compacted_checked && path.iter().enumerate().any(|(j, &n)| n as usize != j)
        {
            compacted_checked = true;
            let t_path =
                Tensor::zeros(&ctx, &[TREE_MAX_NODES], DType::U32).expect("path");
            t_path
                .view(0, &[len])
                .expect("pv")
                .write_bytes(bytemuck::cast_slice(&path))
                .expect("pw");
            let pass = ctx.begin().expect("pass");
            kv_idx_compact_tree(
                &ctx, &pass, &kc_tree, &vc_tree, &idx_tree, &t_path, pos0, len,
            )
            .expect("compact");
            pass.commit_wait().expect("commit");

            // Check compacted KV + idx_keys rows [0..pos0+len) match serial bit-for-bit!
            let val_row_bytes = kc_s.values.shape()[2] * kc_s.values.dtype().size();
            for h_i in 0..nkv {
                let off = h_i * cap * val_row_bytes;
                let span = (pos0 + len) * val_row_bytes;
                assert_eq!(
                    &kc_tree.values.raw_bytes()[off..off + span],
                    &kc_s.values.raw_bytes()[off..off + span],
                    "KV K values compaction mismatch format={format:?} head={h_i}"
                );
                assert_eq!(
                    &vc_tree.values.raw_bytes()[off..off + span],
                    &vc_s.values.raw_bytes()[off..off + span],
                    "KV V values compaction mismatch format={format:?} head={h_i}"
                );
                if let (Some(ks_t), Some(ks_s)) = (&kc_tree.scales, &kc_s.scales) {
                    let s_row = ks_s.shape()[2] * ks_s.dtype().size();
                    let soff = h_i * cap * s_row;
                    let sspan = (pos0 + len) * s_row;
                    assert_eq!(
                        &ks_t.raw_bytes()[soff..soff + sspan],
                        &ks_s.raw_bytes()[soff..soff + sspan],
                        "KV K scales compaction mismatch format={format:?} head={h_i}"
                    );
                }
                if let (Some(vs_t), Some(vs_s)) = (&vc_tree.scales, &vc_s.scales) {
                    let s_row = vs_s.shape()[2] * vs_s.dtype().size();
                    let soff = h_i * cap * s_row;
                    let sspan = (pos0 + len) * s_row;
                    assert_eq!(
                        &vs_t.raw_bytes()[soff..soff + sspan],
                        &vs_s.raw_bytes()[soff..soff + sspan],
                        "KV V scales compaction mismatch format={format:?} head={h_i}"
                    );
                }
            }
            let row = 2 * INDEXER_D;
            for p in pos0 - 4..pos0 + len {
                assert_eq!(
                    &idx_tree.raw_bytes()[p % TREE_RING * row..][..row],
                    &idx_s.raw_bytes()[p * row..][..row],
                    "idx_keys compaction mismatch format={format:?} token={p}"
                );
            }
        }
    }
    assert!(compacted_checked, "expected at least one non-contiguous branch path");
}

#[test]
fn attn_dense_tree_and_compact_match_serial_bf16() {
    run_dense_attn_tree_parity(KvFormat::Bf16);
}

#[test]
fn attn_dense_tree_and_compact_match_serial_q8() {
    run_dense_attn_tree_parity(KvFormat::Q8);
}

#[test]
fn attn_dense_tree_and_compact_match_serial_q4() {
    run_dense_attn_tree_parity(KvFormat::Q4);
}

#[test]
fn attn_dense_tree_and_compact_match_serial_nvfp4() {
    run_dense_attn_tree_parity(KvFormat::Nvfp4);
}

fn run_qsa_sparse_tree_parity(format: KvFormat, rope_delta: i64) {
    let ctx = MetalContext::new().expect("vulkan context");
    if ctx.max_workgroup_invocations() < 512 {
        return;
    }
    let mut rng =
        StdRng::seed_from_u64(420 + format as u64 + rope_delta.unsigned_abs());
    let tree = sample_branching_tree_12();
    let sched = TreeSchedule::build(&tree).expect("schedule");
    let (m, nq, nkv, d, rot, n_idx) =
        (tree.len(), 16usize, 2usize, 256usize, 64usize, 4usize);
    let ratio = 4usize;
    let k_max = 12usize; // nb_prefix = 23 > k_max = 12 => true sparse block selection!
    // Straddles a ratio=4 block (94 % 4 == 2), and the tree wraps the raw-key
    // ring at 96.
    let pos0 = 94usize;
    let cap = 256usize;
    let max_blocks = cap / ratio;
    let theta = 10_000_000.0f32;
    let eps = 1e-6f32;
    let scale = 1.0f32 / (d as f32).sqrt();

    let pre_k = cpu_ref::round_bf16(&random_f32(&mut rng, pos0 * nkv * d, -0.5, 0.5));
    let pre_v = cpu_ref::round_bf16(&random_f32(&mut rng, pos0 * nkv * d, -0.5, 0.5));
    let pre_idx =
        cpu_ref::round_bf16(&random_f32(&mut rng, pos0 * INDEXER_D, -0.5, 0.5));

    let q_norm = cpu_ref::round_bf16(&random_f32(&mut rng, d, -0.2, 0.2));
    let k_norm = cpu_ref::round_bf16(&random_f32(&mut rng, d, -0.2, 0.2));
    let idx_q_norm = cpu_ref::round_bf16(&random_f32(&mut rng, INDEXER_D, -0.2, 0.2));
    let idx_k_norm = cpu_ref::round_bf16(&random_f32(&mut rng, INDEXER_D, -0.2, 0.2));

    let qg_all = cpu_ref::round_bf16(&random_f32(&mut rng, m * nq * 2 * d, -0.4, 0.4));
    let k_all = cpu_ref::round_bf16(&random_f32(&mut rng, m * nkv * d, -0.4, 0.4));
    let v_all = cpu_ref::round_bf16(&random_f32(&mut rng, m * nkv * d, -0.4, 0.4));
    let idx_qk_all = cpu_ref::round_bf16(&random_f32(
        &mut rng,
        m * (n_idx + 1) * INDEXER_D,
        -0.4,
        0.4,
    ));

    let t_ikn = Tensor::from_f32_as_bf16(&ctx, &idx_k_norm, &[INDEXER_D]).expect("ikn");

    let make_prefix_caches = || -> (KvCache, KvCache, Tensor, Tensor) {
        let kc = KvCache::zeros(&ctx, format, nkv, cap, d).expect("kc");
        let vc = KvCache::zeros(&ctx, format, nkv, cap, d).expect("vc");
        let t_pre_k =
            Tensor::from_f32_as_bf16(&ctx, &pre_k, &[pos0, nkv, d]).expect("pk");
        let t_pre_v =
            Tensor::from_f32_as_bf16(&ctx, &pre_v, &[pos0, nkv, d]).expect("pv");
        let idx_keys = Tensor::zeros(&ctx, &[cap, INDEXER_D], DType::BF16).expect("ik");
        let blk_keys =
            Tensor::zeros(&ctx, &[max_blocks, INDEXER_D], DType::BF16).expect("bk");
        let t_pre_idx =
            Tensor::from_f32_as_bf16(&ctx, &pre_idx, &[pos0, INDEXER_D]).expect("pi");
        let pass = ctx.begin().expect("pass");
        scatter_kv(&ctx, &pass, &kc, &t_pre_k, Pos::host(0)).expect("sk");
        scatter_kv(&ctx, &pass, &vc, &t_pre_v, Pos::host(0)).expect("sv");
        crate::kernels::elementwise::copy_words(
            &ctx,
            &pass,
            &t_pre_idx,
            &idx_keys.view(0, &[pos0, INDEXER_D]).expect("ikv"),
        )
        .expect("copy idx");
        pass.memory_barrier().expect("barrier");
        qsa_block_keys(
            &ctx,
            &pass,
            &idx_keys,
            &t_ikn,
            &blk_keys,
            ratio,
            0,
            pos0 / ratio,
            rot,
            theta,
            eps,
            Rope::Delta(rope_delta),
        )
        .expect("pre blk");
        pass.commit_wait().expect("commit");
        (kc, vc, idx_keys, blk_keys)
    };

    let (kc_tree, vc_tree, idx_all, blk_tree) = make_prefix_caches();
    let idx_tree = raw_key_ring(&ctx, &idx_all, pos0);
    let t_qn = Tensor::from_f32_as_bf16(&ctx, &q_norm, &[d]).expect("qn");
    let t_kn = Tensor::from_f32_as_bf16(&ctx, &k_norm, &[d]).expect("kn");
    let t_iqn = Tensor::from_f32_as_bf16(&ctx, &idx_q_norm, &[INDEXER_D]).expect("iqn");
    let t_qg = Tensor::from_f32_as_bf16(&ctx, &qg_all, &[m, nq * 2 * d]).expect("qg");
    let t_k = Tensor::from_f32_as_bf16(&ctx, &k_all, &[m, nkv, d]).expect("k");
    let t_v = Tensor::from_f32_as_bf16(&ctx, &v_all, &[m, nkv, d]).expect("v");
    let t_iqk =
        Tensor::from_f32_as_bf16(&ctx, &idx_qk_all, &[m, (n_idx + 1) * INDEXER_D])
            .expect("iqk");
    let t_q = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).expect("q");
    let t_gate = Tensor::zeros(&ctx, &[m, nq, d], DType::BF16).expect("gate");
    let t_iq = Tensor::zeros(&ctx, &[m, n_idx, INDEXER_D], DType::BF16).expect("iq");
    let t_out_tree = Tensor::zeros(&ctx, &[m, nq * d], DType::BF16).expect("out");
    let t_extra = Tensor::zeros(&ctx, &[TREE_MAX_NODES, 5, INDEXER_D], DType::BF16)
        .expect("extra");
    let t_scores = Tensor::zeros(&ctx, &[m, max_blocks], DType::F32).expect("scores");
    let t_sel = Tensor::zeros(&ctx, &[m, k_max], DType::U32).expect("sel");
    let t_nsel = Tensor::zeros(&ctx, &[m], DType::U32).expect("nsel");
    let splits = (k_max * ratio + ratio).div_ceil(QSA_TREE_SPLIT).max(1);
    let t_partials =
        Tensor::zeros(&ctx, &[m * nq * splits, d], DType::F32).expect("part");
    let t_stats =
        Tensor::zeros(&ctx, &[m * nq * splits, 2], DType::F32).expect("stats");
    let t_depths = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&sched.depths),
        &[TREE_MAX_NODES],
        DType::U32,
    )
    .expect("depths");
    let t_lut = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&sched.path_lut),
        &[TREE_MAX_NODES * TREE_MAX_NODES],
        DType::U32,
    )
    .expect("lut");

    let pass = ctx.begin().expect("pass");
    attn_tree_prep(
        &ctx, &pass, &t_qg, &t_qn, &t_q, &t_gate, &t_k, &t_kn, &kc_tree, &t_v,
        &vc_tree, &t_iqk, &t_iqn, &t_iq, &idx_tree, &t_depths, nq, n_idx, rot, pos0, m,
        theta, eps, rope_delta,
    )
    .expect("prep");
    pass.memory_barrier().expect("barrier");
    qsa_tree_attention_gated(
        &ctx,
        &pass,
        &t_q,
        &kc_tree,
        &vc_tree,
        &t_iq,
        &idx_tree,
        &t_ikn,
        &blk_tree,
        &t_extra,
        &t_scores,
        &t_sel,
        &t_nsel,
        &t_gate,
        &t_out_tree,
        &t_partials,
        &t_stats,
        &t_depths,
        &t_lut,
        pos0,
        sched.max_depth,
        m,
        nq,
        n_idx,
        ratio,
        k_max,
        rot,
        theta,
        eps,
        rope_delta,
        scale,
    )
    .expect("qsa tree");
    pass.commit_wait().expect("commit");
    let out_tree_f32 = t_out_tree.to_f32().expect("out tree");

    for path in root_to_leaf_paths(&tree) {
        let len = path.len();
        let (kc_s, vc_s, idx_s, blk_s) = make_prefix_caches();
        let qg_p = gather_rows(&qg_all, nq * 2 * d, &path);
        let k_p = gather_rows(&k_all, nkv * d, &path);
        let v_p = gather_rows(&v_all, nkv * d, &path);
        let iqk_p = gather_rows(&idx_qk_all, (n_idx + 1) * INDEXER_D, &path);

        let t_qg_p =
            Tensor::from_f32_as_bf16(&ctx, &qg_p, &[len, nq * 2 * d]).expect("qgp");
        let t_k_p = Tensor::from_f32_as_bf16(&ctx, &k_p, &[len, nkv, d]).expect("kp");
        let t_v_p = Tensor::from_f32_as_bf16(&ctx, &v_p, &[len, nkv, d]).expect("vp");
        let t_iqk_p =
            Tensor::from_f32_as_bf16(&ctx, &iqk_p, &[len, (n_idx + 1) * INDEXER_D])
                .expect("iqkp");
        let t_q_p = Tensor::zeros(&ctx, &[len, nq, d], DType::BF16).expect("qp");
        let t_gate_p = Tensor::zeros(&ctx, &[len, nq, d], DType::BF16).expect("gp");
        let t_iq_p =
            Tensor::zeros(&ctx, &[len, n_idx, INDEXER_D], DType::BF16).expect("iqp");
        let t_ao_p = Tensor::zeros(&ctx, &[len, nq, d], DType::BF16).expect("aop");
        let t_out_s = Tensor::zeros(&ctx, &[len, nq, d], DType::BF16).expect("os");

        let nb_max = qsa::visible_blocks(pos0 + len - 1, ratio);
        let t_sc_s = Tensor::zeros(&ctx, &[len, max_blocks], DType::F32).expect("scs");
        let t_sel_s = Tensor::zeros(&ctx, &[len, k_max], DType::U32).expect("sels");
        let t_nsel_s = Tensor::zeros(&ctx, &[len], DType::U32).expect("nsels");
        let slots = qsa::split_scratch_slots(len, k_max, ratio);
        let t_part_s = Tensor::zeros(&ctx, &[slots * nq, d], DType::F32).expect("ps");
        let t_stat_s = Tensor::zeros(&ctx, &[slots * nq, 2], DType::F32).expect("ss");

        let pass = ctx.begin().expect("pass");
        q_norm_rope_split_rows(
            &ctx,
            &pass,
            &t_qg_p,
            &t_qn,
            &t_q_p,
            &t_gate_p,
            rot,
            Pos::host(pos0),
            theta,
            eps,
            rope_delta,
        )
        .expect("q prep");
        k_norm_rope_scatter_rows(
            &ctx,
            &pass,
            &t_k_p,
            &t_kn,
            &kc_s,
            rot,
            Pos::host(pos0),
            theta,
            eps,
            rope_delta,
        )
        .expect("k prep");
        scatter_kv(&ctx, &pass, &vc_s, &t_v_p, Pos::host(pos0)).expect("v scat");
        qsa_prep_q(
            &ctx,
            &pass,
            &t_iqk_p,
            &t_iqn,
            &t_iq_p,
            n_idx,
            rot,
            Pos::host(pos0),
            theta,
            eps,
            Rope::Delta(rope_delta),
        )
        .expect("qsa prep q");
        qsa_scatter_keys(&ctx, &pass, &t_iqk_p, &idx_s, n_idx, Pos::host(pos0))
            .expect("qsa scat");
        pass.memory_barrier().expect("barrier");
        let fb = pos0 / ratio;
        let comp = (pos0 + len) / ratio;
        if comp > fb {
            qsa_block_keys(
                &ctx,
                &pass,
                &idx_s,
                &t_ikn,
                &blk_s,
                ratio,
                fb,
                comp - fb,
                rot,
                theta,
                eps,
                Rope::Delta(rope_delta),
            )
            .expect("blk");
            pass.memory_barrier().expect("barrier");
        }
        qsa_scores(
            &ctx,
            &pass,
            &t_iq_p,
            &blk_s,
            &t_sc_s,
            n_idx,
            nb_max,
            Pos::host(pos0),
            ratio,
        )
        .expect("scores");
        pass.memory_barrier().expect("barrier");
        qsa_select_blocks(
            &ctx,
            &pass,
            &t_sc_s,
            &t_sel_s,
            &t_nsel_s,
            len,
            nb_max,
            Pos::host(pos0),
            ratio,
            k_max,
        )
        .expect("select");
        pass.memory_barrier().expect("barrier");
        qsa_attention_bf16_gated(
            &ctx,
            &pass,
            &t_q_p,
            &kc_s,
            &vc_s,
            &t_sel_s,
            &t_nsel_s,
            &t_gate_p,
            &t_out_s,
            &t_ao_p,
            &SparseSplitScratch { partials: &t_part_s, stats: &t_stat_s },
            len,
            k_max,
            ratio,
            Pos::host(pos0),
            scale,
        )
        .expect("qsa attn");
        pass.commit_wait().expect("commit");

        let out_ser_f32 = t_out_s.to_f32().expect("ser f32");
        let row_w = nq * d;
        for (j, &node) in path.iter().enumerate() {
            let n = node as usize;
            cpu_ref::assert_close(
                &out_tree_f32[n * row_w..(n + 1) * row_w],
                &out_ser_f32[j * row_w..(j + 1) * row_w],
                3e-3,
                1e-2,
            );
        }
    }
}

#[test]
fn qsa_sparse_tree_matches_serial_every_path_q8() {
    run_qsa_sparse_tree_parity(KvFormat::Q8, 0);
}

#[test]
fn qsa_sparse_tree_matches_serial_every_path_bf16() {
    run_qsa_sparse_tree_parity(KvFormat::Bf16, 0);
}

#[test]
fn qsa_sparse_tree_matches_serial_every_path_q4() {
    run_qsa_sparse_tree_parity(KvFormat::Q4, 0);
}

#[test]
fn qsa_sparse_tree_matches_serial_every_path_nvfp4() {
    run_qsa_sparse_tree_parity(KvFormat::Nvfp4, 0);
}

#[test]
fn qsa_sparse_tree_matches_serial_every_path_q8_rope_delta() {
    run_qsa_sparse_tree_parity(KvFormat::Q8, -17);
}

#[test]
fn aux_compact_tree_preserves_winning_path_rows() {
    let ctx = MetalContext::new().expect("vulkan context");
    let mut rng = StdRng::seed_from_u64(430);
    let (m, row_elems) = (16usize, 5 * 2048usize);
    let raw: Vec<u16> = (0..m * row_elems).map(|_| rng.r#gen()).collect();
    let aux = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&raw),
        &[m, row_elems],
        DType::BF16,
    )
    .expect("aux");
    let path = [0u32, 3, 6, 11, 14];
    let t_path = Tensor::zeros(&ctx, &[TREE_MAX_NODES], DType::U32).expect("path");
    t_path
        .view(0, &[path.len()])
        .expect("pv")
        .write_bytes(bytemuck::cast_slice(&path))
        .expect("pw");

    let pass = ctx.begin().expect("pass");
    aux_compact_tree(&ctx, &pass, &aux, &t_path, row_elems, path.len())
        .expect("compact");
    pass.commit_wait().expect("commit");

    let got = tensor_u16_bits(&aux);
    for (j, &src) in path.iter().enumerate() {
        let s = src as usize;
        assert_u16_exact(
            &got[j * row_elems..(j + 1) * row_elems],
            &raw[s * row_elems..(s + 1) * row_elems],
            &format!("aux_compact_tree j={j} src={src}"),
        );
    }
}
