//! A layer-major prefill against the chunk-major one it replaces: the reads
//! it saves by the cache's own policy, and the same bits on a small made-up
//! 26B-A4B whose experts stream from its file.

use super::*;
use crate::engine::LoadOptions;
use crate::experts::cache_replay::{CacheSim, ReplayConfig, ReplayCounts};
use crate::experts::expert_store::UsageRanking;
use crate::graph_ir::tests::{
    SyntheticGgufMeta as Meta, TempDir, write_synthetic_gguf_with_meta,
};

const LAYERS: usize = 4;
const EXPERTS: usize = 64;
const USED: usize = 8;
const HIDDEN: usize = 256;
const FF: usize = 256;
const FF_EXPERT: usize = 64;
const VOCAB: usize = 512;
/// One of `EXPERTS` with `FF_EXPERT x HIDDEN` gate, up and down in Q8_0.
const EXPERT_BYTES: u64 = (3 * FF_EXPERT * HIDDEN / 32 * 34) as u64;

/// `rows` rows of `cols` Q8_0 values with one scale, from a fixed stream.
fn q8_0(cols: usize, rows: usize, seed: u64) -> Vec<u8> {
    let scale = half::f16::from_f32(1.0 / 1024.0).to_le_bytes();
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut out = Vec::with_capacity(rows * cols / 32 * 34);
    for _ in 0..rows * cols / 32 {
        out.extend_from_slice(&scale);
        for _ in 0..32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            out.push(((s >> 32) % 255) as u8 ^ 0x80);
        }
    }
    out
}

/// A Gemma 4 MoE GGUF with the real window and head width, small otherwise.
fn small_moe(dir: &std::path::Path) -> Gguf {
    let u = |k: &'static str, v: usize| (k, Meta::U32(v as u32));
    let f = |k: &'static str, v: f32| (k, Meta::F32(v));
    let meta = [
        ("general.architecture", Meta::Str("gemma4")),
        u("gemma4.block_count", LAYERS),
        ("gemma4.attention.sliding_window_pattern", {
            Meta::BoolArray(&[true, true, false, true])
        }),
        u("gemma4.attention.head_count", 2),
        u("gemma4.attention.head_count_kv", 1),
        u("gemma4.expert_count", EXPERTS),
        u("gemma4.expert_used_count", USED),
        u("gemma4.expert_feed_forward_length", FF_EXPERT),
        u("gemma4.embedding_length", HIDDEN),
        u("gemma4.feed_forward_length", FF),
        u("gemma4.attention.key_length", 256),
        u("gemma4.attention.key_length_swa", 256),
        u("gemma4.attention.value_length", 256),
        u("gemma4.attention.value_length_swa", 256),
        u("gemma4.rope.dimension_count", 256),
        u("gemma4.attention.sliding_window", 1024),
        f("gemma4.rope.freq_base", 1e6),
        f("gemma4.rope.freq_base_swa", 1e4),
        f("gemma4.attention.layer_norm_rms_epsilon", 1e-6),
        f("gemma4.final_logit_softcapping", 30.0),
        u("gemma4.context_length", 16384),
        u("tokenizer.ggml.bos_token_id", 2),
        u("tokenizer.ggml.eos_token_id", 1),
    ];
    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    let mut seed = 0;
    let mut q = |name: String, cols: usize, rows: &[usize]| {
        seed += 1;
        let dims = std::iter::once(cols).chain(rows.iter().copied());
        let bytes = q8_0(cols, rows.iter().product(), seed);
        (name, dims.map(|d| d as u64).collect(), 8, bytes)
    };
    let ones = |name: String, n: usize| {
        let bytes = bytemuck::cast_slice(&vec![1.0f32; n]).to_vec();
        (name, vec![n as u64], 0, bytes)
    };
    tensors.push(q("token_embd.weight".into(), HIDDEN, &[VOCAB]));
    tensors.push(ones("output_norm.weight".into(), HIDDEN));
    for il in 0..LAYERS {
        let n = |s: &str| format!("blk.{il}.{s}.weight");
        for (name, cols, rows) in [
            ("attn_q", HIDDEN, &[2 * 256][..]),
            ("attn_k", HIDDEN, &[256]),
            ("attn_v", HIDDEN, &[256]),
            ("attn_output", 2 * 256, &[HIDDEN]),
            ("ffn_gate", HIDDEN, &[FF]),
            ("ffn_up", HIDDEN, &[FF]),
            ("ffn_down", FF, &[HIDDEN]),
            ("ffn_gate_inp", HIDDEN, &[EXPERTS]),
            ("ffn_gate_up_exps", HIDDEN, &[2 * FF_EXPERT, EXPERTS]),
            ("ffn_down_exps", FF_EXPERT, &[HIDDEN, EXPERTS]),
        ] {
            tensors.push(q(n(name), cols, rows));
        }
        for name in [
            "attn_norm",
            "post_attention_norm",
            "ffn_norm",
            "post_ffw_norm",
            "post_ffw_norm_1",
            "pre_ffw_norm_2",
            "post_ffw_norm_2",
        ] {
            tensors.push(ones(n(name), HIDDEN));
        }
        tensors.push(ones(n("attn_q_norm"), 256));
        tensors.push(ones(n("attn_k_norm"), 256));
        tensors.push(ones(format!("blk.{il}.ffn_gate_inp.scale.weight"), HIDDEN));
        tensors.push(ones(format!("blk.{il}.ffn_down_exps.scale.weight"), EXPERTS));
    }
    let refs: Vec<_> = tensors
        .iter()
        .map(|(n, d, t, b)| (n.as_str(), d.clone(), *t, b.clone()))
        .collect();
    let path = write_synthetic_gguf_with_meta(dir, "gemma4-moe.gguf", &meta, &refs);
    Gguf::open(&path).expect("open the made-up GGUF")
}

fn load(ctx: &MetalContext, gguf: &Gguf, options: &LoadOptions) -> Gemma4GraphExec {
    let spec = crate::graph_ir::engine::GraphModel::gguf_preset_spec(gguf)
        .expect("preset")
        .expect("a Gemma 4 GGUF");
    let exec =
        Gemma4GraphExec::load_gguf_with_options(ctx, gguf, &spec, 16384, options)
            .expect("model");
    assert!(exec.expert_cache.is_some(), "the experts must stream");
    exec
}

/// Prefills prompts of every shape with and without groups, compares the
/// logits of the prompt and of a continuation bit for bit, and returns the
/// expert misses of both on the longest one.
fn compare(ctx: &MetalContext, exec: &Gemma4GraphExec) -> [u64; 2] {
    let chunk = exec.prefill_rows;
    let rows = exec.layer_group_rows().expect("a layer-major prefill");
    let mut scratch = exec.new_batch_scratch(ctx, 3 * rows).expect("scratch");
    let mut group = scratch.layer_group.take();
    assert_eq!(group.as_ref().map(|g| g.rows), Some(rows));
    let link = exec.expert_cache.as_ref().expect("expert cache").link();
    let vocab = exec.cfg.vocab as u32;
    let mut misses = [0; 2];
    // A short last chunk, which takes other kernels; a whole group; a group and
    // a chunk; a group and a part of one.
    for len in [chunk + 1, rows, rows + chunk, rows + chunk + 300] {
        let tokens: Vec<u32> =
            (0..len as u32).map(|i| i.wrapping_mul(7919) / 3 % vocab).collect();
        let run = |scratch: &mut Gemma4GraphBatchScratch| {
            let mut state = exec.new_state(ctx, len + 8).expect("state");
            let before = link.stats();
            let first = exec
                .prefill(ctx, &mut state, scratch, &tokens, true)
                .expect("prefill")
                .expect("logits");
            let missed = link.stats().since(before).misses;
            assert_eq!(state.position(), len);
            let h_last = state.h_last().expect("h_last").to_f32().expect("read");
            let next = exec
                .prefill(ctx, &mut state, scratch, &[11, 12, 13], true)
                .expect("continue")
                .expect("logits");
            assert!(first.iter().all(|x| x.is_finite()));
            assert!(first.iter().any(|x| *x != first[0]), "flat logits prove nothing");
            let bits = [first, h_last, next]
                .map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            (bits, missed)
        };
        let (chunk_major, chunk_misses) = run(&mut scratch);
        scratch.layer_group = group.take();
        let (layer_major, layer_misses) = run(&mut scratch);
        group = scratch.layer_group.take();
        assert!(chunk_major == layer_major, "{len} tokens in chunks of {chunk}");
        eprintln!(
            "{len} tokens: {chunk_misses} misses by chunk, {layer_misses} by layer"
        );
        misses = [chunk_misses, layer_misses];
    }
    misses
}

#[test]
fn group_rows_are_whole_chunks() {
    assert_eq!(parse_group_rows(None), 4096);
    assert_eq!(parse_group_rows(Some("bogus")), 4096);
    assert_eq!(parse_group_rows(Some("0")), 0);
    assert_eq!(parse_group_rows(Some("1024")), 0, "one chunk is no group");
    assert_eq!(parse_group_rows(Some("5000")), 4096);
    assert_eq!(parse_group_rows(Some("8192")), 8192);
    // Two F32 streams and a token id a row.
    assert_eq!(group_bytes(4096, 2816), (88 << 20) + (16 << 10));
}

#[test]
fn the_streams_come_out_of_the_slots() {
    let dir = TempDir::new("gemma4-group-slots");
    let gguf = small_moe(dir.path());
    let store =
        GgufExpertStore::open_fused_gate_up(&gguf, LAYERS, EXPERTS, FF_EXPERT, HIDDEN)
            .expect("store");
    assert_eq!(store.slab_bytes(&[1]), EXPERT_BYTES);
    let beside = |slots, streams| slots_beside_group(&store, &[slots], streams);
    assert_eq!(beside(160, 10 * EXPERT_BYTES), Some(vec![150]));
    assert_eq!(beside(160, 10 * EXPERT_BYTES + 1), Some(vec![149]));
    // Down to one layer's experts and no further.
    assert_eq!(beside(EXPERTS + 1, EXPERT_BYTES), Some(vec![EXPERTS]));
    assert_eq!(beside(EXPERTS, 1), None);
    assert_eq!(beside(160, 1 << 40), None);
}

/// The cache's own policy, on the host: a 4096-token prompt on 26B-A4B whose
/// chunks route to nearly every expert of a layer, for slabs from two layers
/// to three quarters of the model.
#[test]
fn a_group_reads_each_layer_once() {
    let (layers, experts, chunks) = (30, 128, 4);
    let routed = |layer: usize, chunk: usize| -> Vec<u32> {
        // Eight experts a chunk does not route to, others in each.
        let idle = |e: usize| (e + 5 * layer + 31 * chunk) % experts < 8;
        (0..experts * 4)
            .map(|i| i % experts)
            .filter(|&e| !idle(e))
            .map(|e| e as u32)
            .collect()
    };
    for slots in [2 * experts, 1536, 2880] {
        let replay = |order: &mut dyn Iterator<Item = (usize, usize)>| {
            let config = ReplayConfig {
                slots,
                lru_share: 1.0,
                adapt: false,
                prefill_chunk: PREFILL_CHUNK,
                prefetch: None,
                half_life: None,
                timing: None,
                speculation: None,
            };
            let ranking = UsageRanking::uniform(layers, experts);
            let mut sim = CacheSim::new(&ranking, USED, config).expect("sim");
            let mut counts = ReplayCounts::default();
            for (layer, chunk) in order {
                sim.request(layer, &routed(layer, chunk), &mut counts);
            }
            assert_eq!((counts.full, counts.decode_lookups), (0, 0));
            counts
        };
        let by_chunk =
            replay(&mut (0..chunks).flat_map(|c| (0..layers).map(move |l| (l, c))));
        let by_layer = replay(&mut passes(layers, chunks));
        assert_eq!(by_chunk.prefill_lookups, by_layer.prefill_lookups);
        assert!(
            2 * by_layer.prefill_misses <= by_chunk.prefill_misses,
            "{slots} slots: {} misses by layer, {} by chunk",
            by_layer.prefill_misses,
            by_chunk.prefill_misses
        );
    }
}

#[test]
fn layer_major_prefill_is_bit_exact_and_reads_less() {
    let dir = TempDir::new("gemma4-layer-major");
    let gguf = small_moe(dir.path());
    let ctx = MetalContext::new().expect("GPU context");
    let options = LoadOptions {
        expert_slots: Some(LAYERS * EXPERTS / 2),
        vision: crate::engine::VisionMode::Off,
        ..Default::default()
    };
    let exec = load(&ctx, &gguf, &options);
    let [by_chunk, by_layer] = compare(&ctx, &exec);
    assert!(
        2 * by_layer <= by_chunk,
        "{by_layer} misses by layer, {by_chunk} by chunk"
    );
}

#[test]
#[ignore = "requires LILY_GEMMA4_GGUF pointing to a Gemma 4 26B-A4B GGUF"]
fn layer_major_prefill_is_bit_exact_on_a_checkpoint() {
    let path = std::env::var("LILY_GEMMA4_GGUF").expect("LILY_GEMMA4_GGUF");
    crate::instance::acquire().expect("one model at a time");
    let ctx = MetalContext::new().expect("GPU context");
    let gguf = Gguf::open(std::path::Path::new(&path)).expect("checkpoint");
    let options = LoadOptions {
        memory_limit: Some(10 << 30),
        vision: crate::engine::VisionMode::Off,
        ..Default::default()
    };
    let exec = load(&ctx, &gguf, &options);
    let [by_chunk, by_layer] = compare(&ctx, &exec);
    assert!(
        2 * by_layer <= by_chunk,
        "{by_layer} misses by layer, {by_chunk} by chunk"
    );
}
