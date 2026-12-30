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
