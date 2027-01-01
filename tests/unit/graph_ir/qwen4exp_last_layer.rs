//! The last trunk layer of a prefill whose output rows nobody reads only fills
//! its caches. Here it must leave the session that a full layer leaves, bit for
//! bit, and must still run in full for everything that reads its rows.
//!
//! The model is a random four-layer Qwen4-35B-A3B with eight experts, written to
//! a sparse file: the real executor and kernels, without a checkpoint.

use std::io::{Seek as _, SeekFrom, Write as _};
use std::sync::atomic::{AtomicU64, Ordering};

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::forward::last_rows_read;
use super::state::LayerGroupScratch;
use super::*;

const HIDDEN: usize = 2048;
const VOCAB: usize = 248_320;
const EXPERTS: usize = 8;
const LAYERS: usize = 4;
/// Embedding and head rows with random weights. The rest of both is a hole.
const USED_VOCAB: usize = 1024;
const CHUNK: usize = 256;

/// Numbers the model files, so that tests running side by side own theirs.
static NEXT_MODEL: AtomicU64 = AtomicU64::new(0);

struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

enum Meta {
    U32(u32),
    F32(f32),
    Str(&'static str),
    Array(Vec<u32>),
}

fn metadata() -> Vec<(String, Meta)> {
    let mut out = vec![("general.architecture".to_string(), Meta::Str("qwen4exp"))];
    for (key, v) in [
        ("block_count", LAYERS + 1),
        ("nextn_predict_layers", 1),
        ("context_length", 262_144),
        ("embedding_length", HIDDEN),
        ("vocab_size", VOCAB),
        ("attention.head_count", 16),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 256),
        ("attention.value_length", 256),
        ("attention.indexer.head_count", 4),
        ("attention.indexer.key_length", 128),
        ("attention.indexer.top_k", 2048),
        ("expert_count", EXPERTS),
        ("expert_used_count", 8),
        ("expert_feed_forward_length", 512),
        ("expert_shared_feed_forward_length", 512),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 128),
        ("ssm.group_count", 16),
        ("ssm.time_step_rank", 32),
        ("ssm.inner_size", 4096),
        ("full_attention_interval", 4),
        ("hyper_connection.count", 4),
        ("hyper_connection.low_rank", 256),
        ("rope.dimension_count", 64),
    ] {
        out.push((format!("qwen4exp.{key}"), Meta::U32(v as u32)));
    }
    let arch = |key: &str| format!("qwen4exp.{key}");
    out.push((arch("rope.freq_base"), Meta::F32(1e7)));
    out.push((arch("attention.layer_norm_rms_epsilon"), Meta::F32(1e-6)));
    out.push((arch("attention.compress_ratios"), Meta::Array(vec![0, 0, 0, 4, 4])));
    out.push((arch("ple.layers"), Meta::Array(Vec::new())));
    out.push(("tokenizer.ggml.eos_token_id".to_string(), Meta::U32(248_046)));
    out
}

/// Name, type and ggml dimensions of every tensor the loader reads.
fn tensors() -> Vec<(String, GgmlType, Vec<usize>)> {
    use GgmlType::{F32, Q4K, Q8_0};
    let (h, wide) = (HIDDEN, 4 * HIDDEN);
    let mut out = Vec::new();
    let mut put =
        |name: String, ty, dims: &[usize]| out.push((name, ty, dims.to_vec()));
    put("token_embd.weight".into(), Q4K, &[h, VOCAB]);
    put("output.weight".into(), Q4K, &[h, VOCAB]);
    type Put<'a> = dyn FnMut(String, GgmlType, &[usize]) + 'a;
    let hc = |put: &mut Put<'_>, p: &str, inject: bool| {
        put(format!("{p}_norm.weight"), F32, &[wide]);
        put(format!("{p}_up.weight"), Q4K, &[256, wide]);
        if inject {
            put(format!("{p}_down_inject.weight"), Q4K, &[wide, 256 + 4]);
        } else {
            put(format!("{p}_down.weight"), Q4K, &[wide, 256]);
        }
    };
    hc(&mut put, "output_hc", false);
    for l in 0..=LAYERS {
        let b = format!("blk.{l}.");
        hc(&mut put, &format!("{b}hc_attn"), true);
        hc(&mut put, &format!("{b}hc_ffn"), true);
        if l >= 3 {
            put(format!("{b}attn_q.weight"), Q4K, &[h, 2 * 16 * 256]);
            put(format!("{b}attn_k.weight"), Q4K, &[h, 2 * 256]);
            put(format!("{b}attn_v.weight"), Q4K, &[h, 2 * 256]);
            put(format!("{b}attn_output.weight"), Q4K, &[16 * 256, h]);
            put(format!("{b}attn_q_norm.weight"), F32, &[256]);
            put(format!("{b}attn_k_norm.weight"), F32, &[256]);
            put(format!("{b}indexer.q_proj.weight"), Q4K, &[h, 4 * 128]);
            put(format!("{b}indexer.k_proj.weight"), Q4K, &[h, 128]);
            put(format!("{b}indexer.q_norm.weight"), F32, &[128]);
            put(format!("{b}indexer.k_norm.weight"), F32, &[128]);
        } else {
            put(format!("{b}attn_qkv_gate.weight"), Q4K, &[h, 8192 + 4096]);
            put(format!("{b}ssm_out.weight"), Q4K, &[4096, h]);
            put(format!("{b}ssm_beta_alpha.weight"), Q8_0, &[h, 64]);
            put(format!("{b}ssm_a"), F32, &[32]);
            put(format!("{b}ssm_dt.bias"), F32, &[32]);
            put(format!("{b}ssm_conv1d.weight"), F32, &[4, 8192]);
            put(format!("{b}ssm_norm.weight"), F32, &[128]);
        }
        put(format!("{b}ffn_gate_inp.weight"), F32, &[h, EXPERTS]);
        put(format!("{b}ffn_gate_exps.weight"), Q4K, &[h, 512, EXPERTS]);
        put(format!("{b}ffn_up_exps.weight"), Q4K, &[h, 512, EXPERTS]);
        put(format!("{b}ffn_down_exps.weight"), Q4K, &[512, h, EXPERTS]);
        put(format!("{b}ffn_gate_shexp.weight"), Q4K, &[h, 512]);
        put(format!("{b}ffn_up_shexp.weight"), Q4K, &[h, 512]);
        put(format!("{b}ffn_down_shexp.weight"), Q4K, &[512, h]);
        put(format!("{b}ffn_gate_inp_shexp.weight"), F32, &[h]);
    }
    let b = format!("blk.{LAYERS}.nextn.");
    put(format!("{b}eh_proj.weight"), Q4K, &[2 * h, h]);
    put(format!("{b}enorm.weight"), F32, &[h]);
    put(format!("{b}hnorm.weight"), F32, &[wide]);
    hc(&mut put, &format!("{b}hc_head"), false);
    out
}

/// `rows` rows of random weights: 0.02 about zero, one for a norm, minus one for
/// `ssm_a`, which has to be negative. The loader wants the F32 ones to be exact in
/// bf16, a norm after it takes the one off, so they are multiples of 2^-12.
fn payload(
    rng: &mut StdRng,
    name: &str,
    ty: GgmlType,
    cols: usize,
    rows: usize,
) -> Vec<u8> {
    if ty == GgmlType::F32 {
        let base = if name.contains("norm") {
            1.0
        } else if name.ends_with("ssm_a") {
            -1.0
        } else {
            0.0
        };
        return (0..cols * rows)
            .flat_map(|_| {
                let v = f32::from(rng.gen_range(-80i16..=80)) / 4096.0;
                (base + v).to_le_bytes()
            })
            .collect();
    }
    let mut raw = vec![0u8; ty.row_bytes(cols).unwrap() * rows];
    rng.fill(&mut raw[..]);
    match ty {
        // A scale and a minimum per 256 values, then random codes.
        GgmlType::Q4K => raw.chunks_exact_mut(144).for_each(|b| {
            b[..2].copy_from_slice(&f16::from_f32(1e-4).to_le_bytes());
            b[2..4].copy_from_slice(&f16::from_f32(7.5e-4).to_le_bytes());
        }),
        GgmlType::Q8_0 => raw.chunks_exact_mut(34).for_each(|b| {
            b[..2].copy_from_slice(&f16::from_f32(2e-4).to_le_bytes());
        }),
        other => panic!("no random {other:?}"),
    }
    raw
}

fn write_model() -> TempFile {
    let path = std::env::temp_dir().join(format!(
        "lily-qwen4-last-layer-{}-{}.gguf",
        std::process::id(),
        NEXT_MODEL.fetch_add(1, Ordering::Relaxed)
    ));
    let mut head = Vec::from(&b"GGUF"[..]);
    let push_str = |out: &mut Vec<u8>, s: &str| {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    };
    let (meta, tensors) = (metadata(), tensors());
    head.extend(3u32.to_le_bytes());
    head.extend((tensors.len() as u64).to_le_bytes());
    head.extend((meta.len() as u64).to_le_bytes());
    for (key, value) in &meta {
        push_str(&mut head, key);
        match value {
            Meta::U32(v) => {
                head.extend(4u32.to_le_bytes());
                head.extend(v.to_le_bytes());
            }
            Meta::F32(v) => {
                head.extend(6u32.to_le_bytes());
                head.extend(v.to_le_bytes());
            }
            Meta::Str(v) => {
                head.extend(8u32.to_le_bytes());
                push_str(&mut head, v);
            }
            Meta::Array(vs) => {
                head.extend(9u32.to_le_bytes());
                head.extend(4u32.to_le_bytes());
                head.extend((vs.len() as u64).to_le_bytes());
                vs.iter().for_each(|v| head.extend(v.to_le_bytes()));
            }
        }
    }
    let mut offsets = Vec::new();
    let mut end = 0u64;
    for (name, ty, dims) in &tensors {
        push_str(&mut head, name);
        head.extend((dims.len() as u32).to_le_bytes());
        dims.iter().for_each(|&d| head.extend((d as u64).to_le_bytes()));
        head.extend((*ty as u32).to_le_bytes());
        head.extend(end.to_le_bytes());
        offsets.push(end);
        let rows: usize = dims[1..].iter().product();
        let bytes = ty.row_bytes(dims[0]).unwrap() * rows;
        end = (end + bytes as u64).next_multiple_of(32);
    }
    head.resize(head.len().next_multiple_of(32), 0);

    let file = TempFile(path);
    let mut out = std::fs::File::create(&file.0).expect("model file");
    out.write_all(&head).expect("header");
    let mut rng = StdRng::seed_from_u64(5135);
    for ((name, ty, dims), offset) in tensors.iter().zip(offsets) {
        let rows: usize = dims[1..].iter().product();
        let rows = if rows == VOCAB { USED_VOCAB } else { rows };
        out.seek(SeekFrom::Start(head.len() as u64 + offset)).expect("seek");
        out.write_all(&payload(&mut rng, name, *ty, dims[0], rows)).expect("weights");
    }
    out.set_len(head.len() as u64 + end).expect("length");
    file
}

/// The model in chunks of [`CHUNK`] on the GPU alone, with or without its MTP
/// head.
fn load(ctx: &MetalContext, file: &TempFile, mtp: bool) -> Qwen4ExpGraphExec {
    let gguf = Gguf::open(&file.0).expect("checkpoint");
    let spec = crate::graph_ir::engine::GraphModel::gguf_preset_spec(&gguf)
        .expect("preset")
        .expect("a Qwen4 GGUF");
    let options = LoadOptions {
        mtp_drafts: if mtp { 2 } else { 0 },
        vision: VisionMode::Off,
        ..Default::default()
    };
    let mut exec =
        Qwen4ExpGraphExec::load_gguf_for_options(ctx, &gguf, &spec, 4096, &options)
            .expect("model");
    assert_eq!(exec.mtp.is_some(), mtp);
    #[cfg(target_os = "linux")]
    {
        exec.ane_prefill = None;
    }
    exec.set_prefill_chunk(CHUNK).expect("chunk");
    exec
}

fn prompt(len: usize) -> Vec<u32> {
    (0..len).map(|i| (i * 379 % USED_VOCAB) as u32).collect()
}

/// Everything a session keeps. The caches start as zeros, so all of them count.
fn session(state: &Qwen4ExpGraphState) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for layer in state.layers.iter().chain(state.mtp.as_ref().map(|m| &m.layer)) {
        match layer {
            LayerState::Gdn { state: s, conv_windows } => {
                out.push(s.raw_bytes().to_vec());
                out.push(conv_windows[state.conv_slot].raw_bytes().to_vec());
            }
            LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } => {
                for cache in [k_cache, v_cache] {
                    out.push(cache.values.raw_bytes().to_vec());
                    out.extend(cache.scales.iter().map(|t| t.raw_bytes().to_vec()));
                }
                out.push(idx_keys.raw_bytes().to_vec());
                out.push(blk_keys.raw_bytes().to_vec());
            }
        }
    }
    out.extend(state.mtp.iter().map(|m| m.hidden.raw_bytes().to_vec()));
    if let Some(d) = &state.dflash2 {
        out.extend(d.k_rings.iter().chain(&d.v_rings).map(|t| t.raw_bytes().to_vec()));
    }
    out
}

struct Run {
    session: Vec<Vec<u8>>,
    /// The residual streams the last chunk left in the scratch.
    rows: Vec<u8>,
    /// Bits of the logits of three tokens fed after the prompt.
    next: Vec<u32>,
}

/// What a caller asks of the prompt's rows.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Ask {
    Nothing,
    /// Logits after every chunk, so that no chunk leaves its rows unread.
    EveryChunk,
    AllLogits,
    Draw,
}

fn run(
    ctx: &MetalContext,
    exec: &Qwen4ExpGraphExec,
    scratch: &mut Qwen4ExpGraphBatchScratch,
    tokens: &[u32],
    ask: Ask,
) -> Run {
    let mut state = exec.new_state(ctx, tokens.len() + 8).expect("state");
    match ask {
        Ask::Nothing => {
            exec.prefill(ctx, &mut state, scratch, tokens, false).expect("prefill");
        }
        Ask::EveryChunk => {
            for part in tokens.chunks(CHUNK) {
                exec.prefill(ctx, &mut state, scratch, part, true).expect("prefill");
            }
        }
        Ask::AllLogits => {
            exec.prefill_logits(ctx, &mut state, scratch, tokens, Logits::All)
                .expect("prefill");
        }
        Ask::Draw => {
            let draw = Draw { params: &SamplingParams::greedy(), step: 0 };
            exec.prefill_with_vision(
                ctx,
                &mut state,
                scratch,
                tokens,
                Some(draw),
                None,
            )
            .expect("prefill");
        }
    }
    assert_eq!(state.pos, tokens.len());
    let hyper = match &scratch.scratch.layer_group {
        Some(group) if tokens.len() > CHUNK => &group.hyper,
        _ => &scratch.scratch.prefill.as_ref().expect("prefill scratch").hyper,
    };
    let last = (tokens.len() - 1) % CHUNK + 1;
    let first =
        if scratch.scratch.layer_group.is_some() { tokens.len() - last } else { 0 };
    let row = exec.cfg.hc_width() * 2;
    let rows = hyper.raw_bytes()[first * row..(first + last) * row].to_vec();
    let session = session(&state);
    let next = exec
        .prefill(ctx, &mut state, scratch, &[11, 12, 13], true)
        .expect("continue")
        .expect("logits");
    assert!(next.iter().all(|v| v.is_finite()) && next.iter().any(|&v| v != 0.0));
    Run { session, rows, next: next.iter().map(|v| v.to_bits()).collect() }
}

/// Each reader alone keeps the last layer whole. A DFlash2 tap does so only on
/// that layer, and the taps of the 35B drafter end at layer 35 of 40.
#[test]
fn every_reader_of_the_last_rows_keeps_the_layer_whole() {
    use Logits::{All, Last, None};
    let read = |logits, draws, mtp, looped, taps: &[usize]| {
        last_rows_read(logits, draws, mtp, looped, taps, 39)
    };
    assert!(!read(None, false, false, false, &[]));
    assert!(!read(None, false, false, false, &[19, 23, 27, 31, 35]));
    assert!(read(Last, false, false, false, &[]));
    assert!(read(All, false, false, false, &[]));
    assert!(read(None, true, false, false, &[]));
    assert!(read(None, false, true, false, &[]));
    assert!(read(None, false, false, true, &[]));
    assert!(read(None, false, false, false, &[23, 27, 31, 35, 39]));
}

/// Without a reader the last layer leaves its output rows out and the session as
/// it was. Logits for all rows, a draw and the MTP head each keep it whole.
#[test]
fn unread_last_layer_leaves_the_session_of_a_full_one() {
    let ctx = MetalContext::new().expect("GPU context");
    let file = write_model();
    for mtp in [false, true] {
        let mut exec = load(&ctx, &file, mtp);
        // The fused Q/K/V kernel, then the separate ones.
        for format in [KvFormat::Q8, KvFormat::Bf16] {
            exec.set_kv_format(format);
            let mut scratch = exec.new_batch_scratch(&ctx, 4096).expect("scratch");
            // Short chunks take other kernels than wide ones; 519 is two full
            // chunks and one that ends inside an indexer block.
            for len in [1, 5, 40, CHUNK, 2 * CHUNK + 7] {
                let tokens = prompt(len);
                let what = format!("{len} tokens, {format:?}, MTP {mtp}");
                let mut run = |ask| run(&ctx, &exec, &mut scratch, &tokens, ask);
                let full = run(Ask::EveryChunk);
                for ask in [Ask::Nothing, Ask::AllLogits, Ask::Draw] {
                    let got = run(ask);
                    assert!(got.session == full.session, "session: {ask:?}, {what}");
                    assert!(got.next == full.next, "logits: {ask:?}, {what}");
                    let whole = mtp || ask != Ask::Nothing;
                    assert_eq!(got.rows == full.rows, whole, "rows: {ask:?}, {what}");
                }
            }
        }
    }
}

/// The same for a layer-major prefill, where only the group's last chunk can
/// have a reader.
#[test]
fn layer_major_prefill_skips_only_unread_rows() {
    let ctx = MetalContext::new().expect("GPU context");
    let file = write_model();
    let exec = load(&ctx, &file, false);
    let tokens = prompt(2 * CHUNK + 7);
    let mut scratch = exec.new_batch_scratch(&ctx, 4096).expect("scratch");
    let full = run(&ctx, &exec, &mut scratch, &tokens, Ask::EveryChunk);
    let rows = 4 * CHUNK;
    scratch.scratch.layer_group = Some(LayerGroupScratch {
        rows,
        hyper: Tensor::zeros(&ctx, &[rows, exec.cfg.hc_width()], DType::BF16)
            .expect("streams"),
        aux: None,
    });
    for (ask, whole) in [(Ask::Nothing, false), (Ask::Draw, true)] {
        let got = run(&ctx, &exec, &mut scratch, &tokens, ask);
        assert!(got.session == full.session, "session: {ask:?}");
        assert!(got.next == full.next, "logits: {ask:?}");
        assert_eq!(got.rows == full.rows, whole, "rows: {ask:?}");
    }
}

/// A random one-layer DFlash2 drafter on one tap. A second version without
/// causal layers taps the rows a layer leaves, a first one those that the next
/// layer's attention reads.
fn drafter(ctx: &MetalContext, tap: usize, at_exit: bool) -> DFlash2Weights {
    use crate::dflash2::{DFlash2LayerWeights, SoftcapMode, ring_slots_for_window};
    use crate::kernels::glm53::QWeight;
    let (h, heads, head_dim, ff, window) = (HIDDEN, 2, 128, 256, 1024);
    let config = DFlash2Config {
        is_v2: at_exit,
        hidden_size: h,
        vocab_size: VOCAB,
        valid_vocab_size: VOCAB,
        num_hidden_layers: 1,
        intermediate_size: ff,
        num_attention_heads: heads,
        num_key_value_heads: heads,
        head_dim,
        rms_norm_eps: 1e-6,
        is_causal: false,
        layer_is_causal: vec![false],
        layer_sliding_window: vec![Some(window)],
        sliding_window: window,
        ring_slots: ring_slots_for_window(window).expect("ring"),
        rope_theta: 10_000.0,
        block_size: 8,
        target_layer_ids: vec![tap],
        mask_token_id: 1,
        conv_kernel_size: 0,
        conv_group_size: 0,
        selector_rank: 0,
        selector_top_k: 16,
        output_multiplier: 1.0,
        final_logit_softcapping: 0.0,
        softcap_mode: SoftcapMode::BeforeCorrection,
        identity: [0; 32],
    };
    let mut rng = StdRng::seed_from_u64(5291);
    let mut random = |n: usize| -> Vec<u8> {
        (0..n)
            .flat_map(|_| bf16::from_f32(rng.gen_range(-0.05..0.05)).to_le_bytes())
            .collect()
    };
    let mut norm = |n: usize| {
        Tensor::from_bytes(ctx, &random(n), &[n], DType::BF16).expect("norm")
    };
    let (hidden_norm, last_norm) = (norm(h), norm(h));
    let (input_layernorm, post_attention_layernorm) = (norm(h), norm(h));
    let (q_norm, k_norm) = (norm(head_dim), norm(head_dim));
    let mut linear = |rows: usize, cols: usize| {
        let raw = random(rows * cols);
        let part = QWeight::from_bytes(ctx, &raw, GgmlType::Bf16, cols, rows);
        LinearWeights::Gguf(GgufLinear { parts: vec![part.expect("weight")] })
    };
    DFlash2Weights {
        verify_cost: None,
        hybrid_path: None,
        fc: linear(h, h),
        hidden_norm,
        layers: vec![DFlash2LayerWeights {
            input_layernorm,
            post_attention_layernorm,
            q_norm,
            k_norm,
            q_proj: linear(heads * head_dim, h),
            k_proj: linear(heads * head_dim, h),
            v_proj: linear(heads * head_dim, h),
            o_proj: linear(h, heads * head_dim),
            gate_proj: linear(ff, h),
            up_proj: linear(ff, h),
            down_proj: linear(h, ff),
            attention_conv: None,
            mlp_conv: None,
        }],
        norm: last_norm,
        selector: None,
        buffers: Vec::new(),
        bytes: 0,
        config,
    }
}

/// The drafter's rings are the same with every tap, and only a tap on the rows
/// that the last layer leaves keeps the layer whole.
#[test]
fn dflash2_tap_on_the_last_layer_keeps_it_whole() {
    let ctx = MetalContext::new().expect("GPU context");
    let file = write_model();
    let mut exec = load(&ctx, &file, false);
    let tokens = prompt(2 * CHUNK + 7);
    for (tap, at_exit, whole) in [
        (LAYERS - 1, true, true),
        (LAYERS - 2, true, false),
        (LAYERS - 2, false, false),
    ] {
        exec.dflash2 = Some(Box::new(drafter(&ctx, tap, at_exit)));
        let mut scratch = exec.new_batch_scratch(&ctx, 4096).expect("scratch");
        let what = format!("tap {tap}, at exit {at_exit}");
        let full = run(&ctx, &exec, &mut scratch, &tokens, Ask::EveryChunk);
        let got = run(&ctx, &exec, &mut scratch, &tokens, Ask::Nothing);
        let ring = full.session.last().expect("a ring");
        assert!(ring.iter().any(|&b| b != 0), "no tap reached the drafter: {what}");
        assert!(got.session == full.session, "session: {what}");
        assert!(got.next == full.next, "logits: {what}");
        assert_eq!(got.rows == full.rows, whole, "rows: {what}");
    }
}
