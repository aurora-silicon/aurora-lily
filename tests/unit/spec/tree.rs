use super::*;

#[test]
fn verify_tree_from_tokens_parents_computes_depths_and_ancestor_masks() {
    // Tree:
    //   0 (tok=10, root)
    //   ├── 1 (tok=20)
    //   │   └── 3 (tok=40)
    //   └── 2 (tok=30)
    //       └── 4 (tok=50)
    let tree =
        VerifyTree::from_tokens_parents(vec![10, 20, 30, 40, 50], vec![0, 0, 0, 1, 2])
            .unwrap();
    assert_eq!(tree.len(), 5);
    assert_eq!(tree.max_depth(), 2);
    assert_eq!(tree.depths(), vec![0, 1, 1, 2, 2]);
    assert_eq!(
        tree.ancestor_masks(),
        vec![
            0b00001, // 0
            0b00011, // 0, 1
            0b00101, // 0, 2
            0b01011, // 0, 1, 3
            0b10101, // 0, 2, 4
        ]
    );
    assert!(tree.is_ancestor(0, 3));
    assert!(tree.is_ancestor(1, 3));
    assert!(!tree.is_ancestor(2, 3));
    assert!(!tree.is_ancestor(1, 4));
    assert_eq!(tree.primary_chain(), vec![20, 40]);
    assert_eq!(tree.path_to_root(4).unwrap(), vec![0, 2, 4]);
    assert!(tree.validate_for_verify(10, 100, 105));
    assert!(!tree.validate_for_verify(99, 100, 105));
    assert!(!tree.validate_for_verify(10, 101, 105));
}

#[test]
fn verify_tree_rejects_invalid_preorder_or_oversized_inputs() {
    assert!(VerifyTree::from_tokens_parents(vec![], vec![]).is_err());
    assert!(VerifyTree::from_tokens_parents(vec![1, 2], vec![0]).is_err());
    assert!(VerifyTree::from_tokens_parents(vec![1, 2, 3], vec![0, 2, 0]).is_err());
    let too_many = MAX_TREE_NODES + 1;
    assert!(
        VerifyTree::from_tokens_parents(vec![1; too_many], vec![0; too_many]).is_err()
    );
}

#[test]
fn greedy_tree_accept_walks_secondary_branch_and_flags_compaction() {
    let tree =
        VerifyTree::from_tokens_parents(vec![10, 20, 30, 40, 50], vec![0, 0, 0, 1, 2])
            .unwrap();
    // Root predicts 30 (node 2), node 2 predicts 50 (node 4), node 4 predicts bonus 99.
    let draws = [30, 777, 50, 888, 99];
    let acc = accept_greedy_tree(&tree, &draws).unwrap();
    assert_eq!(acc.path_nodes, vec![0, 2, 4]);
    assert_eq!(acc.out_tokens, vec![30, 50, 99]);
    assert_eq!(acc.confirmed, 2);
    assert_eq!(acc.bonus, 99);
    assert!(acc.needs_compact());

    // Primary chain [0, 1, 3] is not contiguous at 0..3 either (node 3 is at slot 3).
    let acc_primary = accept_greedy_tree(&tree, &[20, 40, 0, 77, 0]).unwrap();
    assert_eq!(acc_primary.path_nodes, vec![0, 1, 3]);
    assert!(acc_primary.needs_compact());

    // Root rejects immediately -> path [0] needs no compaction.
    let acc_none = accept_greedy_tree(&tree, &[123, 0, 0, 0, 0]).unwrap();
    assert_eq!(acc_none.path_nodes, vec![0]);
    assert_eq!(acc_none.confirmed, 0);
    assert_eq!(acc_none.bonus, 123);
    assert!(!acc_none.needs_compact());
}

#[test]
fn sampled_tree_accept_preserves_exact_target_distribution() {
    // Root 0 with two sibling branches: child 1 (tok=1) with q=0.5, child 2 (tok=2) with q=0.3.
    // Target distribution at root: p(1)=0.3, p(2)=0.5, p(3)=0.2.
    // Exact SpecInfer probabilities of emitted first token:
    //   - accept child 1: min(1, 0.3 / 0.5) = 0.6 -> P(emit 1) = 0.5 * 0.6 = 0.3
    //     Wait: with deterministic sequential acceptance:
    //     P(accept child 1) = min(1, p(1)/q(1)) = 0.6
    //     If rejected (prob 0.4), residual p_rem = {1: 0, 2: 0.5, 3: 0.2}
    //     P(accept child 2 | rej 1) = min(1, 0.5 / 0.3) = 1.0!
    let tree = VerifyTree::from_tokens_parents(vec![99, 1, 2], vec![0, 0, 0]).unwrap();
    let target = |node: usize| -> Vec<(u32, f32)> {
        match node {
            0 => vec![(1, 0.3), (2, 0.5), (3, 0.2)],
            1 => vec![(10, 1.0)],
            2 => vec![(20, 1.0)],
            _ => vec![(0, 1.0)],
        }
    };
    let q_prob = |child: usize| if child == 1 { 0.5 } else { 0.3 };

    // Case 1: u=0.59 < 0.6 accepts child 1, then draws bonus 10 from leaf 1.
    let acc1 = accept_sampled_tree(
        &tree,
        target,
        q_prob,
        |_cur, child| if child == 1 { 0.59 } else { 0.0 },
        |_cur, norm| norm[0].0,
    )
    .unwrap();
    assert_eq!(acc1.path_nodes, vec![0, 1]);
    assert_eq!(acc1.out_tokens, vec![1, 10]);

    // Case 2: u=0.61 rejects child 1, then u=0.99 < 1.0 accepts child 2, bonus 20.
    let acc2 = accept_sampled_tree(
        &tree,
        target,
        q_prob,
        |_cur, child| if child == 1 { 0.61 } else { 0.99 },
        |_cur, norm| norm[0].0,
    )
    .unwrap();
    assert_eq!(acc2.path_nodes, vec![0, 2]);
    assert_eq!(acc2.out_tokens, vec![2, 20]);

    // Case 3: when target puts zero mass on both drafted children, residual
    // keeps token 3 with probability 1.0.
    let acc3 = accept_sampled_tree(
        &tree,
        |node| {
            if node == 0 { vec![(1, 0.0), (2, 0.0), (3, 1.0)] } else { vec![(0, 1.0)] }
        },
        q_prob,
        |_cur, _child| 0.0,
        |_cur, norm| {
            let &(tok, p) = norm.iter().find(|&&(t, _)| t == 3).unwrap();
            assert!((p - 1.0).abs() < 1e-6);
            tok
        },
    )
    .unwrap();
    assert_eq!(acc3.path_nodes, vec![0]);
    assert_eq!(acc3.out_tokens, vec![3]);
}

#[test]
fn markov_edge_score_and_tree_builder_match_bilinear_formula() {
    // 2-dim codebooks, vocab 4, rank 2.
    let pred_cb = [
        1.0, 0.0, // tok 0
        0.0, 1.0, // tok 1
        1.0, 1.0, // tok 2
        0.0, 0.0, // tok 3
    ];
    let succ_cb = [
        0.0, 0.0, // tok 0
        1.0, 0.0, // tok 1
        0.0, 3.0, // tok 2
        2.0, 0.0, // tok 3
    ];
    let hidden_proj = [1.0, 1.0, 1.0, 1.0];
    let scorer = MarkovScorer {
        hidden_proj: &hidden_proj,
        pred_cb: &pred_cb,
        succ_cb: &succ_cb,
        vocab_size: 4,
        rank: 2,
        output_mult: 1.0,
        softcap: 0.0,
        softcap_after: false,
    };
    // From parent tok 1 (pred=[0, 1]), transition favors tok 2 (tr=3.0) over tok 1 (tr=0.0).
    let s1 =
        markov_edge_score(0.5, &[0.0, 1.0], &[1.0, 1.0], &[1.0, 0.0], 1.0, 0.0, false);
    let s2 =
        markov_edge_score(0.5, &[0.0, 1.0], &[1.0, 1.0], &[0.0, 3.0], 1.0, 0.0, false);
    assert!((s1 - 0.5).abs() < 1e-6);
    assert!((s2 - 3.5).abs() < 1e-6);

    let cands = vec![vec![(1, 0.5), (2, 0.5)], vec![(1, 0.5), (2, 0.5)]];
    let tree = build_tree_from_candidates(
        1,
        &cands,
        Some(&scorer),
        TreeBuildConfig { budget: 4, max_depth: 2, min_logp: -10.0 },
    );
    assert_eq!(tree.len(), 4);
    assert_eq!(tree.rows[0].token, 1);
    // First expanded child must be token 2 due to the +3.0 Markov bonus.
    assert_eq!(tree.rows[1].token, 2);
    assert_eq!(tree.rows[1].parent, Some(0));
    assert_eq!(tree.rows[1].depth, 1);
    // Verify preorder invariant and ancestor masks on every node.
    for (i, r) in tree.rows.iter().enumerate().skip(1) {
        let p = r.parent.unwrap() as usize;
        assert!(p < i);
        assert_eq!(r.ancestor_mask, tree.rows[p].ancestor_mask | (1u32 << i));
    }
}

#[test]
fn verify_budget_matches_glimmer_schedule_and_records_step_costs() {
    let mut b = VerifyBudget::new(16);
    assert_eq!(b.budget_for(1024, 100), 16);
    assert_eq!(b.budget_for(100_000, 100), 12);
    assert_eq!(b.budget_for(250_000, 100), 8);
    assert_eq!(b.budget_for(500_000, 100), 6);
    assert_eq!(b.budget_for(1024, 3), 4);
    assert_eq!(b.depth_for(16, 100, 15), 12);
    assert_eq!(b.depth_for(4, 100, 15), 3);
    assert!((b.min_logp_for(1024) - 0.005f32.ln()).abs() < 1e-6);
    assert!((b.min_logp_for(100_000) - 0.02f32.ln()).abs() < 1e-6);

    b.observe(8, 4, 10_000, 14.0);
    b.observe(8, 2, 10_000, 16.0);
    assert!(b.costs.measured(8).is_some());
    assert!(b.costs.estimate_ms(16, 10_000) > b.costs.estimate_ms(8, 10_000));
    let y = b.mean_yield().unwrap();
    assert!(y > 0.0 && y < 1.0);
}

#[test]
fn verify_tree_from_tokens_parents_logps_branching_and_truncate() {
    let linear = VerifyTree::from_tokens_parents_logps(
        vec![10, 20, 30, 40],
        vec![0, 0, 1, 2],
        vec![0.0, -0.05, -0.10, -0.15],
    )
    .unwrap();
    assert!(!linear.is_branching());
    assert!((linear.rows[2].log_prob - (-0.10)).abs() < 1e-6);

    let branching = VerifyTree::from_tokens_parents_logps(
        vec![10, 20, 30, 40, 50],
        vec![0, 0, 0, 1, 2],
        vec![0.0, -0.5, -0.7, -0.8, -1.0],
    )
    .unwrap();
    assert!(branching.is_branching());
    assert!(!branching.truncate(2).unwrap().is_branching());
    let t3 = branching.truncate(3).unwrap();
    assert!(t3.is_branching());
    assert_eq!(t3.tokens(), vec![10, 20, 30]);
    assert_eq!(t3.ancestor_masks(), vec![0b001, 0b011, 0b101]);
    assert!(branching.truncate(0).is_err());
    assert!(branching.truncate(6).is_err());
    assert!(
        VerifyTree::from_tokens_parents_logps(vec![10, 20], vec![0, 0], vec![0.0])
            .is_err()
    );
}

#[test]
fn select_tree_or_linear_falls_back_to_linear_on_high_confidence_det_chain() {
    // High-confidence deterministic chain (p=0.99 per step) with a tiny sibling (p=0.01):
    // linear verification should win and keep the full primary chain.
    let tree = VerifyTree::from_tokens_parents_logps(
        vec![1, 10, 11, 12, 13, 14, 15, 99],
        vec![0, 0, 1, 2, 3, 4, 5, 0],
        vec![
            0.0,
            0.99f32.ln(),
            (0.99f32.powi(2)).ln(),
            (0.99f32.powi(3)).ln(),
            (0.99f32.powi(4)).ln(),
            (0.99f32.powi(5)).ln(),
            (0.99f32.powi(6)).ln(),
            0.01f32.ln(),
        ],
    )
    .unwrap();
    let dec = select_tree_or_linear(&tree, VerifyCost::DEFAULT, 0.08, 8, 2.0, 2.0);
    // Matches `gate_dflash2_proposals_with_cost` with `CAL = 0.85` on a 6-token
    // p=0.99 chain (keeps 5 drafts and never launches a branching tree).
    let expected = crate::spec::control::gate_dflash2_proposals_with_cost(
        vec![10, 11, 12, 13, 14, 15],
        &[0.99; 6],
        VerifyCost::DEFAULT.first,
        VerifyCost::DEFAULT.marginal,
        false,
    );
    assert_eq!(dec, TreeDecision::Linear(expected));
}

#[test]
fn select_tree_or_linear_falls_back_to_linear_on_low_prob_prose_branches() {
    // Uncertain prose fork: two weak children at depth 1 (0.35, 0.25) and weak
    // grandchildren (0.12, 0.09). Tree overhead + marginal cost outweigh the
    // tiny extra mass, so linear fallback should win and trim the chain.
    let tree = VerifyTree::from_tokens_parents_logps(
        vec![1, 10, 20, 11, 21],
        vec![0, 0, 0, 1, 2],
        vec![0.0, 0.35f32.ln(), 0.25f32.ln(), 0.12f32.ln(), 0.09f32.ln()],
    )
    .unwrap();
    let dec = select_tree_or_linear(&tree, VerifyCost::DEFAULT, 0.10, 8, 2.0, 2.0);
    assert_eq!(dec, TreeDecision::Linear(vec![10]));
}

#[test]
fn select_tree_or_linear_picks_pruned_tree_on_high_prob_math_fork() {
    // High-confidence 2-way math fork (e.g. `= 2` vs `= 3`), each continuing
    // cleanly for 2 more tokens, plus a low-prob tail node (0.04) that should
    // be pruned off the winning tree.
    let tree = VerifyTree::from_tokens_parents_logps(
        vec![1, 10, 20, 11, 21, 12, 22, 99],
        vec![0, 0, 0, 1, 2, 3, 4, 0],
        vec![
            0.0,
            0.50f32.ln(),
            0.46f32.ln(),
            0.48f32.ln(),
            0.44f32.ln(),
            0.46f32.ln(),
            0.42f32.ln(),
            0.04f32.ln(),
        ],
    )
    .unwrap();
    let dec = select_tree_or_linear(&tree, VerifyCost::DEFAULT, 0.06, 8, 2.0, 1.0);
    match dec {
        TreeDecision::Tree(pruned) => {
            assert!(pruned.is_branching());
            // Tail node 99 (p=0.04) must be pruned away.
            assert_eq!(pruned.len(), 7);
            assert_eq!(pruned.tokens(), vec![1, 10, 20, 11, 21, 12, 22]);
        }
        TreeDecision::Linear(drafts) => {
            panic!(
                "expected branching tree win on strong math fork, got Linear({drafts:?})"
            )
        }
    }
}

#[test]
fn select_tree_or_linear_respects_tree_overhead_and_moe_wide_cap() {
    // Strong 10-node 3-way depth-3 fork (each branch has high depth-1..3 mass
    // so wide nodes 9..10 remain profitable when marginal cost stays flat, but
    // are pruned back to <= moe_wide_cap when wide_marginal_mult > 1).
    let tree = VerifyTree::from_tokens_parents_logps(
        vec![1, 10, 20, 30, 11, 21, 31, 12, 22, 32],
        vec![0, 0, 0, 0, 1, 2, 3, 4, 5, 6],
        vec![
            0.0,
            0.35f32.ln(),
            0.33f32.ln(),
            0.31f32.ln(),
            0.34f32.ln(),
            0.32f32.ln(),
            0.30f32.ln(),
            0.33f32.ln(),
            0.31f32.ln(),
            0.29f32.ln(),
        ],
    )
    .unwrap();

    // Very high tree overhead must force linear fallback.
    assert!(matches!(
        select_tree_or_linear(&tree, VerifyCost::DENSE, 0.80, 8, 2.0, 1.0),
        TreeDecision::Linear(_)
    ));

    // With steep wide penalty above moe_wide_cap = 8, tree stays capped at <= 8.
    let capped = select_tree_or_linear(&tree, VerifyCost::DENSE, 0.04, 8, 4.0, 1.0);
    match capped {
        TreeDecision::Tree(pruned) => {
            assert!(
                pruned.len() <= 8,
                "expected moe_wide_cap=8 with 4x penalty to cap len <= 8, got {}",
                pruned.len()
            );
        }
        TreeDecision::Linear(_) => panic!("expected tree win at low overhead"),
    }

    // With flat wide cost (wide_marginal_mult = 1.0), tree expands past 8.
    let uncapped = select_tree_or_linear(&tree, VerifyCost::DENSE, 0.04, 8, 1.0, 1.0);
    match uncapped {
        TreeDecision::Tree(pruned) => {
            assert!(
                pruned.len() > 8,
                "expected wide_marginal_mult=1.0 to expand past 8, got {}",
                pruned.len()
            );
        }
        TreeDecision::Linear(_) => panic!("expected tree win at low overhead"),
    }
}

#[test]
fn select_tree_or_linear_linear_fallback_matches_gate_dflash2_length() {
    // Pure linear chain with conditional probs [0.70, 0.60, 0.40, 0.25, 0.15].
    let cond = [0.70f32, 0.60, 0.40, 0.25, 0.15];
    let mut logps = vec![0.0f32];
    let mut acc_lp = 0.0f32;
    for &p in &cond {
        acc_lp += p.ln();
        logps.push(acc_lp);
    }
    let tokens = vec![1, 10, 11, 12, 13, 14];
    let parents = vec![0, 0, 1, 2, 3, 4];
    let tree = VerifyTree::from_tokens_parents_logps(tokens, parents, logps).unwrap();
    let dec = select_tree_or_linear(&tree, VerifyCost::DEFAULT, 0.10, 8, 2.0, 2.0);
    let expected = crate::spec::control::gate_dflash2_proposals_with_cost(
        vec![10, 11, 12, 13, 14],
        &cond,
        VerifyCost::DEFAULT.first,
        VerifyCost::DEFAULT.marginal,
        false,
    );
    assert_eq!(dec, TreeDecision::Linear(expected));
}

#[test]
fn select_tree_or_linear_slices_matches_struct_entry_point() {
    let tokens = vec![1, 10, 20, 11, 21, 12, 22, 99];
    let parents = vec![0, 0, 0, 1, 2, 3, 4, 0];
    let logps = vec![
        0.0,
        0.50f32.ln(),
        0.46f32.ln(),
        0.48f32.ln(),
        0.44f32.ln(),
        0.46f32.ln(),
        0.42f32.ln(),
        0.04f32.ln(),
    ];
    let tree = VerifyTree::from_tokens_parents_logps(
        tokens.clone(),
        parents.clone(),
        logps.clone(),
    )
    .unwrap();
    for ov in [0.02f32, 0.06, 0.14, 0.25] {
        for bm in [1.0f32, 2.0] {
            let d_struct =
                select_tree_or_linear(&tree, VerifyCost::DEFAULT, ov, 8, 2.0, bm);
            let d_slices = select_tree_or_linear_slices(
                &tokens,
                &parents,
                &logps,
                VerifyCost::DEFAULT,
                ov,
                8,
                2.0,
                bm,
            )
            .unwrap();
            assert_eq!(
                d_struct, d_slices,
                "mismatch at overhead={ov} branch_mult={bm}"
            );
        }
    }
}

#[test]
fn select_tree_or_linear_prices_moe_branch_siblings_on_m5_ultra() {
    // Moderate wide fork under VerifyCost::M5_ULTRA (marginal = 0.08): without
    // sibling MoE branch pricing (branch_mult = 1.0) this 6-node fork looks
    // profitable at ov = 0.14, but charging 2x marginal for disjoint MoE
    // sibling experts correctly rejects it back to linear.
    let tree = VerifyTree::from_tokens_parents_logps(
        vec![1, 10, 20, 30, 11, 21],
        vec![0, 0, 0, 0, 1, 2],
        vec![0.0, 0.45f32.ln(), 0.32f32.ln(), 0.22f32.ln(), 0.30f32.ln(), 0.24f32.ln()],
    )
    .unwrap();
    assert!(matches!(
        select_tree_or_linear(&tree, VerifyCost::M5_ULTRA, 0.14, 8, 2.0, 1.0),
        TreeDecision::Tree(_)
    ));
    assert!(matches!(
        select_tree_or_linear(&tree, VerifyCost::M5_ULTRA, 0.14, 8, 2.0, 2.0),
        TreeDecision::Linear(_)
    ));
}
