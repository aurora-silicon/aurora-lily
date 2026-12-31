use std::io::Cursor;

use super::*;
use crate::deepseek4::config::{Config, EngramConfig, Variant};
use crate::deepseek4::engram::{advance_hist, engram_hash};
use crate::engine::{layout_len, write_layout};

fn tiny_config(with_engram: bool) -> Config {
    let engram = with_engram.then(|| EngramConfig {
        layers: vec![0],
        ngram_size: 4,
        heads_per_ngram: 2,
        head_dim: 8,
        multipliers: vec![13, 29, 47, 71],
        head_offsets: vec![0, 11, 22, 33, 44, 55],
        head_vocab_sizes: vec![11, 11, 11, 11, 11, 11],
        pad_token_id: 0,
        token_map: (0..512).collect(),
    });
    Config {
        variant: if with_engram { Variant::V41 } else { Variant::V4 },
        n_layer: 3,
        hidden: 64,
        vocab: 512,
        n_head: 2,
        head_dim: 64,
        n_rot: 64,
        q_lora: 64,
        o_lora: 64,
        o_groups: 1,
        n_expert: 4,
        n_expert_used: 2,
        ff_expert: 64,
        n_hash_layer: 0,
        expert_weight_scale: 1.0,
        swiglu_limit: 0.0,
        window: d::WINDOW,
        indexer_heads: 4,
        indexer_dim: 64,
        indexer_top_k: 8,
        n_hc: 4,
        sinkhorn_iters: 1,
        hc_eps: 1e-6,
        rms_eps: 1e-6,
        rope_base: 10000.0,
        rope_scale: 1.0,
        rope_orig_ctx: 4096,
        yarn_beta_fast: 32.0,
        yarn_beta_slow: 1.0,
        compress_rope_base: 10000.0,
        compress_ratios: vec![0, 0, if with_engram { 2 } else { 4 }],
        kv_src: vec![None, None, Some(2)],
        topk_src: vec![None, None, Some(2)],
        cand_source_layer: None,
        cand_block_size: 0,
        cand_topk_blocks: 0,
        engram,
        context_length: 128,
        bos: 1,
        eos: 2,
    }
}

#[test]
fn v41_engram_snapshot_round_trip_preserves_history() {
    let ctx = MetalContext::new().expect("gpu ctx");
    let cfg = tiny_config(true);
    let eg_cfg = cfg.engram.as_ref().unwrap();

    let mut state = Ds4GraphState::new(&ctx, &cfg, 32, 32).expect("state");
    let prefix = [17u32, 42, 101, 202, 303];
    state.pos = prefix.len();
    advance_hist(&mut state.engram_hist, &prefix);
    assert_eq!(state.engram_hist, vec![101, 202, 303]);

    let snap = state.snapshot(&ctx).expect("snapshot");
    assert_eq!(snap.engram_hist, vec![101, 202, 303]);

    let snap_layout = snap.layout().expect("snap.layout");
    let live_layout = state.live_layout().expect("state.live_layout");
    assert_eq!(layout_len(&snap_layout), layout_len(&live_layout));

    let mut snap_bytes = Vec::new();
    let mut live_bytes = Vec::new();
    // SAFETY: `snap` and `state` stay alive and idle for the duration of `write_layout`.
    unsafe {
        write_layout(&snap_layout, &mut snap_bytes, None).expect("write snap");
        write_layout(&live_layout, &mut live_bytes, None).expect("write live");
    }
    assert_eq!(snap_bytes, live_bytes);

    let restored_snap =
        read_snapshot_for_cfg(&ctx, &cfg, &mut Cursor::new(&snap_bytes))
            .expect("read_snapshot_for_cfg");
    assert_eq!(restored_snap.pos, prefix.len());
    assert_eq!(restored_snap.engram_hist, vec![101, 202, 303]);

    let mut restored_state =
        Ds4GraphState::new(&ctx, &cfg, 32, 32).expect("restored state");
    restored_state.restore(&ctx, &restored_snap).expect("restore");
    assert_eq!(restored_state.pos, prefix.len());
    assert_eq!(restored_state.engram_hist, vec![101, 202, 303]);

    // Verify next-token Engram hashes match the original state and differ from a zeroed history.
    let next = [77u32, 88];
    let mut orig_ids = Vec::new();
    let mut restored_ids = Vec::new();
    let mut zero_ids = Vec::new();
    engram_hash(eg_cfg, 0, &next, state.pos, &state.engram_hist, &mut orig_ids);
    engram_hash(
        eg_cfg,
        0,
        &next,
        restored_state.pos,
        &restored_state.engram_hist,
        &mut restored_ids,
    );
    engram_hash(eg_cfg, 0, &next, state.pos, &[0, 0, 0], &mut zero_ids);
    assert_eq!(restored_ids, orig_ids);
    assert_ne!(restored_ids, zero_ids);

    // Truncated history and trailing garbage must both fail validation.
    let truncated = &snap_bytes[..snap_bytes.len() - 1];
    assert!(read_snapshot_for_cfg(&ctx, &cfg, &mut Cursor::new(truncated)).is_err());
    let mut extended = snap_bytes.clone();
    extended.push(0);
    assert!(read_snapshot_for_cfg(&ctx, &cfg, &mut Cursor::new(&extended)).is_err());

    // Non-Engram snapshots omit history bytes and round-trip with empty engram_hist.
    let mut v41_no_engram = tiny_config(true);
    v41_no_engram.engram = None;
    let mut no_eg_state =
        Ds4GraphState::new(&ctx, &v41_no_engram, 32, 32).expect("no-engram state");
    no_eg_state.pos = prefix.len();
    let no_eg_layout = no_eg_state.live_layout().expect("no-engram live_layout");
    let mut no_eg_bytes = Vec::new();
    // SAFETY: `no_eg_state` stays alive and idle for the duration of `write_layout`.
    unsafe {
        write_layout(&no_eg_layout, &mut no_eg_bytes, None).expect("write no-eg")
    };
    assert_eq!(no_eg_bytes.len() + 3 * 4, snap_bytes.len());
    let no_eg_restored =
        read_snapshot_for_cfg(&ctx, &v41_no_engram, &mut Cursor::new(&no_eg_bytes))
            .expect("read no-engram snapshot");
    assert!(no_eg_restored.engram_hist.is_empty());

    let v4_cfg = tiny_config(false);
    let mut v4_state = Ds4GraphState::new(&ctx, &v4_cfg, 32, 32).expect("v4 state");
    v4_state.pos = prefix.len();
    let v4_layout = v4_state.live_layout().expect("v4 live_layout");
    let mut v4_bytes = Vec::new();
    // SAFETY: `v4_state` stays alive and idle for the duration of `write_layout`.
    unsafe { write_layout(&v4_layout, &mut v4_bytes, None).expect("write v4") };
    let v4_restored = read_snapshot_for_cfg(&ctx, &v4_cfg, &mut Cursor::new(&v4_bytes))
        .expect("read v4 snapshot");
    assert!(v4_restored.engram_hist.is_empty());
}
