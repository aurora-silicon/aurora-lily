//! What `fit_context` charges a Qwen4 session, and the longest context it then
//! finds. Sizes only: no GPU and no checkpoint.

use super::*;
use CachedStates::{Exact, Int8};
use KvFormat::{Bf16, Nvfp4, Q4, Q8};

const CHUNK: usize = PREFILL_CHUNK;

/// A config with the session sizes of Qwen4-35B-A3B: 30 GDN and 10 attention
/// layers. The MTP layer comes on top.
fn config_35b() -> Qwen4ExpConfig {
    let json = include_bytes!("../../goldens/qwen4exp_config_l4_vision.json");
    let mut cfg = Qwen4ExpConfig::from_json(json).expect("fixture parses");
    cfg.hidden_size = 2048;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 256;
    cfg.indexer.compress_ratio = 4;
    cfg.linear_num_value_heads = 32;
    cfg.layer_types = (0..40)
        .map(|i| match i % 4 {
            3 => LayerType::FullAttention,
            _ => LayerType::LinearAttention,
        })
        .collect();
    cfg
}

/// The peak is the session in the format its checkpoints are kept in, as the
/// expert plan sizes it, and a second copy of what grows in one attention layer.
#[test]
fn session_peak_counts_checkpoints_in_the_format_they_are_kept_in() {
    let cfg = config_35b();
    for format in [Nvfp4, Q4, Q8, Bf16] {
        for mtp in [false, true] {
            for capacity in [16_384, 131_072, MAX_SEQ] {
                let peak = |states, checkpoints| {
                    compute_session_peak(
                        &cfg,
                        mtp,
                        format,
                        states,
                        CHUNK,
                        capacity,
                        checkpoints,
                    )
                    .unwrap()
                };
                let name = format.name();
                for states in [Exact, Int8] {
                    let session = compute_session_bytes_for(
                        &cfg, mtp, format, states, CHUNK, capacity, 7,
                    )
                    .unwrap();
                    let growth = attn_layer_bytes(&cfg, format, capacity) as u64;
                    assert_eq!(peak(states, 7), session + growth, "{name}");
                }
                // Per checkpoint, 30 layers of 128 x 128 x 32 values: 4 bytes
                // each against 1 and a BF16 scale per 32.
                assert_eq!(peak(Exact, 0), peak(Int8, 0), "{name}");
                for checkpoints in [1, 3, 7] {
                    assert_eq!(
                        peak(Exact, checkpoints) - peak(Int8, checkpoints),
                        checkpoints as u64 * 46_202_880,
                        "{name}, {checkpoints} checkpoints at {capacity}"
                    );
                }
            }
        }
    }
}

/// Room for a session with INT8 checkpoints holds its whole context. Counted as
/// FP32, the same checkpoints clip it.
#[test]
fn longest_context_is_not_clipped_by_the_fp32_size_of_int8_checkpoints() {
    let cfg = config_35b();
    for format in [Nvfp4, Q4, Q8, Bf16] {
        for context in [131_072 - LOOKAHEAD, MAX_SEQ - LOOKAHEAD] {
            let peak = |states| {
                let capacity = context + LOOKAHEAD;
                compute_session_peak(&cfg, true, format, states, CHUNK, capacity, 7)
                    .unwrap()
            };
            let longest = |states, room| {
                compute_longest_context(
                    &cfg, true, format, states, CHUNK, context, room, 7,
                )
                .unwrap()
            };
            let name = format.name();
            assert_eq!(longest(Int8, peak(Int8)), context, "{name}");
            assert!(longest(Int8, peak(Int8) - 1) < context, "{name}");
            assert!(longest(Exact, peak(Int8)) < context, "{name}");
            assert_eq!(longest(Exact, peak(Exact)), context, "{name}");
        }
    }
}

/// At the kernel limit the lookahead has no room of its own. The search clamps
/// it in both places instead of asking for a capacity past the limit.
#[test]
fn longest_context_clamps_the_lookahead_at_the_kernel_limit() {
    let cfg = config_35b();
    let below = MAX_SEQ - CAPACITY_STEP;
    for states in [Exact, Int8] {
        let room =
            compute_session_peak(&cfg, true, Nvfp4, states, CHUNK, below, 3).unwrap();
        for cap in [MAX_SEQ - LOOKAHEAD, MAX_SEQ - 1, MAX_SEQ] {
            let longest = |room| {
                compute_longest_context(&cfg, true, Nvfp4, states, CHUNK, cap, room, 3)
                    .unwrap()
            };
            assert_eq!(longest(u64::MAX), cap);
            assert_eq!(longest(room), below - LOOKAHEAD);
            assert_eq!(longest(0), 4096);
        }
    }
}

/// The raw indexer keys cost a ring per layer, whatever the context, and four
/// rows per layer and checkpoint.
#[test]
fn raw_keys_cost_a_ring_and_a_checkpoint_tail_and_nothing_per_token() {
    let cfg = config_35b();
    let bytes = |chunk, capacity, checkpoints| {
        compute_session_bytes_for(&cfg, true, Q8, Int8, chunk, capacity, checkpoints)
            .unwrap()
    };
    // Eleven layers. A token takes 1088 bytes of q8 K/V and 64 of block key.
    assert_eq!(bytes(4096, 262_144, 0) - bytes(4096, 131_072, 0), 1_660_944_384);
    // Rings of 8192 against 1024 rows of 256 bytes.
    assert_eq!(bytes(4096, 262_144, 0) - bytes(512, 262_144, 0), 20_185_088);
    assert_eq!(bytes(256, 262_144, 0), bytes(512, 262_144, 0));
    // A checkpoint: 30 INT8 states and convolution windows, the draft head's
    // hidden row, and the tail.
    let state = 30 * (32 * 128 * 128 + 32 * 128 * 128 / 32 * 2);
    let conv = 30 * cfg.gdn_conv_channels() * (cfg.linear_conv_kernel_dim - 1) * 2;
    let ple = cfg.ple.as_ref().map_or(0, |p| cfg.hc_width() * p.conv_state_len() * 2);
    let without_tail = (state + conv + ple + cfg.hc_width() * 2) as u64;
    let checkpoint = bytes(4096, 16_384, 1) - bytes(4096, 16_384, 0);
    assert_eq!(checkpoint - without_tail, 11 * 1024);
}

/// What [`ExpertLender`] can lend a new session: the plan less its checkpoints,
/// the session's first step and the two steps kept free. The raw-key ring is in
/// the plan and in the session, so it cancels out whatever its size.
#[test]
fn the_raw_key_ring_takes_nothing_from_what_is_lent() {
    let cfg = config_35b();
    for format in [Nvfp4, KvFormat::Nvfp4H, Q8, Bf16] {
        let layer = |capacity| attn_layer_bytes(&cfg, format, capacity);
        for checkpoints in [0, 1, 7] {
            for steps in [4, 9, 32] {
                let longest = steps * CAPACITY_STEP;
                let lendable = lendable(&cfg, format, 4096, longest, checkpoints);
                for chunk in [512, 1024, 2048] {
                    let other =
                        self::lendable(&cfg, format, chunk, longest, checkpoints);
                    assert_eq!(other, lendable, "{} at {chunk}", format.name());
                }
                // Eleven layers grow from the third step to the last, and the
                // copy made at the end is larger than the one made now.
                let idle = 11 * (layer(longest) - layer(3 * CAPACITY_STEP))
                    + layer(longest)
                    - layer(CAPACITY_STEP);
                assert_eq!(lendable, idle as u64, "{}", format.name());
            }
        }
    }
}

#[test]
fn caches_that_do_not_grow_need_no_room() {
    assert_eq!(kv_growth_bytes(0, 10, 30), 0);
    assert_eq!(kv_growth_bytes(11, 30, 30), 0);
    assert_eq!(kv_growth_bytes(11, 10, 30), 11 * 20 + 10);
}

/// The planned context alone decides whether a block fits. A smaller session
/// (the ring) can keep a longer prefill chunk above the 32768 tokens the fit
/// asks for; the chunk's scratch then takes the room of a block.
#[test]
fn a_context_kept_short_by_a_longer_chunk_leaves_no_room_for_a_block() {
    let cfg = config_35b();
    // A layer of a 2-bit Qwen4-35B-A3B, the smallest there is.
    let block = 230 << 20;
    let longest = |chunk, room| {
        let cap = 131_072;
        compute_longest_context(&cfg, true, Nvfp4, Int8, chunk, cap, room, 1).unwrap()
    };
    let lends = |chunk, context: usize| {
        lendable(&cfg, Nvfp4, chunk, context + LOOKAHEAD, 1) >= block
    };
    let room = compute_session_peak(&cfg, true, Nvfp4, Int8, 2048, 40_960, 1).unwrap();
    let context = longest(2048, room);
    assert_eq!(context, 40_960 - LOOKAHEAD);
    assert!(!lends(2048, context));
    // Half the chunk gives back 1024 rows of scratch.
    let context = longest(1024, room + (1024 * LAYER_GROUP_ROW_BYTES) as u64);
    assert!(context > 73_728, "{context}");
    assert!(lends(1024, context));
}

fn lendable(
    cfg: &Qwen4ExpConfig,
    format: KvFormat,
    chunk: usize,
    longest: usize,
    checkpoints: usize,
) -> u64 {
    let peak = |checkpoints| {
        compute_session_peak(cfg, true, format, Int8, chunk, longest, checkpoints)
            .unwrap()
    };
    let margin = peak(checkpoints) - peak(0);
    let session =
        compute_session_bytes_for(cfg, true, format, Int8, chunk, CAPACITY_STEP, 0)
            .unwrap();
    let layer = |capacity| attn_layer_bytes(cfg, format, capacity);
    let soon = (3 * CAPACITY_STEP).min(longest);
    let growth = kv_growth_bytes(11, layer(CAPACITY_STEP), layer(soon)) as u64;
    peak(checkpoints).saturating_sub(margin + session + growth)
}
