//! Qwen3.8-Flash-Next's GGUF metadata (ds4's Q2 file): the published
//! header parses to the supported shape, and malformed or unsupported
//! variants of it are errors, never panics or allocations sized from them.

use std::collections::BTreeMap;

use half::bf16;

use super::*;
use crate::weights::{GgufLinear, LinearWeights, MlpWeights, MoeWeights};

/// The keys lily reads from ds4's `Qwen3.8-Flash-Next-Q2.gguf`, with its
/// values.
fn published() -> BTreeMap<String, Value> {
    let mut m = BTreeMap::new();
    m.insert("general.architecture".to_string(), Value::Str(ARCH.into()));
    for (k, v) in [
        ("block_count", 49u64),
        ("nextn_predict_layers", 1),
        ("context_length", 262144),
        ("embedding_length", 2560),
        ("vocab_size", 248320),
        ("attention.head_count", 24),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 256),
        ("attention.value_length", 256),
        ("attention.indexer.head_count", 4),
        ("attention.indexer.key_length", 128),
        ("attention.indexer.top_k", 2048),
        ("expert_count", 512),
        ("expert_used_count", 10),
        ("expert_feed_forward_length", 640),
        ("expert_shared_feed_forward_length", 640),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 128),
        ("ssm.group_count", 16),
        ("ssm.time_step_rank", 48),
        ("ssm.inner_size", 6144),
        ("full_attention_interval", 4),
        ("hyper_connection.count", 4),
        ("hyper_connection.low_rank", 320),
        ("rope.dimension_count", 64),
        ("ple.ngram_size", 3),
        ("ple.heads_per_ngram", 8),
        ("ple.conv_kernel", 4),
        ("ple.eos_token_id", 248044),
        ("embedding_length_per_layer_input", 160),
        ("ple.row_count", 320001536),
    ] {
        m.insert(format!("{ARCH}.{k}"), Value::U32(v as u32));
    }
    m.insert(format!("{ARCH}.rope.freq_base"), Value::F32(1e7));
    m.insert(format!("{ARCH}.attention.layer_norm_rms_epsilon"), Value::F32(1e-6));
    let arr = |v: &[u64]| Value::Array(v.iter().map(|&x| Value::U64(x)).collect());
    let ratios: Vec<u64> =
        (0..49).map(|i| if i == 48 || i % 4 == 3 { 4 } else { 0 }).collect();
    m.insert(format!("{ARCH}.attention.compress_ratios"), arr(&ratios));
    m.insert(format!("{ARCH}.ple.layers"), arr(&[1]));
    m.insert(
        format!("{ARCH}.ple.layer_multipliers"),
        arr(&[23703573157769, 20109073645365, 8052911324071]),
    );
    let sizes = [
        20000003u64,
        20000023,
        20000033,
        20000047,
        20000059,
        20000063,
        20000069,
        20000077,
        20000081,
        20000093,
        20000107,
        20000147,
        20000153,
        20000159,
        20000161,
        20000171,
    ];
    let mut offsets = vec![0u64];
    for s in &sizes[..15] {
        offsets.push(offsets.last().unwrap() + s);
    }
    m.insert(format!("{ARCH}.ple.head_vocab_sizes"), arr(&sizes));
    m.insert(format!("{ARCH}.ple.head_offsets"), arr(&offsets));
    m.insert("tokenizer.ggml.eos_token_id".to_string(), Value::U32(248046));
    m.insert("tokenizer.ggml.padding_token_id".to_string(), Value::U32(248044));
    m
}

fn with(k: &str, v: Value) -> BTreeMap<String, Value> {
    let mut m = published();
    m.insert(k.to_string(), v);
    m
}

fn err(m: &BTreeMap<String, Value>) -> String {
    match std::panic::catch_unwind(|| config_from_metadata(m, 768)) {
        Ok(Ok(_)) => panic!("accepted"),
        Ok(Err(e)) => format!("{e:#}"),
        Err(_) => panic!("panicked"),
    }
}

fn k(name: &str) -> String {
    format!("{ARCH}.{name}")
}

#[test]
fn the_published_header_parses() {
    let c = config_from_metadata(&published(), 768).unwrap();
    assert_eq!(c.num_hidden_layers, 48);
    assert_eq!(
        c.layer_types.iter().filter(|t| **t == LayerType::FullAttention).count(),
        12
    );
    assert_eq!(c.mtp.as_ref().map(|m| m.layers), Some(1));
    assert_eq!(c.ple.as_ref().map(|p| (p.layer, p.embed_dim)), Some((1, 2560)));
    assert_eq!(c.eos_token_id.as_vec(), [248046, 248044]);
    assert_eq!(c.gguf_down_cols, Some(768));
    assert_eq!(c.rotary_dim(), 64);
}

#[test]
fn counts_are_bounded_before_anything_is_sized() {
    let e = err(&with(&k("block_count"), Value::U64(u64::MAX)));
    assert!(e.contains("block_count"), "{e}");
    assert!(
        err(&with(&k("full_attention_interval"), Value::U32(0))).contains("interval")
    );
    assert!(err(&with(&k("nextn_predict_layers"), Value::U32(49))).contains("nextn"));
    assert!(
        err(&with(&k("context_length"), Value::U64(1 << 40)))
            .contains("context_length")
    );
    assert!(err(&with(&k("vocab_size"), Value::U64(u64::MAX))).contains("vocab_size"));
    assert!(err(&with(&k("ple.ngram_size"), Value::U32(1))).contains("n-gram"));
    assert!(
        err(&with(&k("ple.heads_per_ngram"), Value::U32(1 << 30)))
            .contains("heads_per")
    );
}

#[test]
fn wrong_types_and_bad_values_are_errors() {
    assert!(err(&with(&k("block_count"), Value::F32(49.0))).contains("block_count"));
    assert!(
        err(&with(&k("nextn_predict_layers"), Value::Str("1".into())))
            .contains("nextn")
    );
    assert!(
        err(&with(&k("rope.freq_base"), Value::F32(f32::NAN))).contains("freq_base")
    );
    assert!(
        err(&with(&k("attention.layer_norm_rms_epsilon"), Value::F32(-1e-6)))
            .contains("epsilon")
    );
    assert!(
        err(&with("tokenizer.ggml.eos_token_id", Value::U32(248320)))
            .contains("vocabulary")
    );
    assert!(
        err(&with(&k("ple.eos_token_id"), Value::U32(1 << 19))).contains("vocabulary")
    );
    assert!(
        err(&with(&k("ple.layers"), Value::Array(vec![Value::U64(60)])))
            .contains("PLE layer")
    );
    let short = Value::Array(vec![Value::U64(1), Value::U64(2)]);
    assert!(err(&with(&k("ple.layer_multipliers"), short)).contains("hashing"));
    assert!(
        err(&with("general.architecture", Value::Str("qwen35moe".into())))
            .contains("not a")
    );
}

#[test]
fn shapes_the_kernels_do_not_take_are_refused() {
    for (key, v) in [
        ("expert_used_count", 8u32),
        ("expert_count", 256),
        ("embedding_length", 4096),
        ("expert_feed_forward_length", 512),
        ("hyper_connection.low_rank", 256),
    ] {
        assert!(
            err(&with(&k(key), Value::U32(v)))
                .contains("supported Qwen3.8-Flash-Next or Qwen4-35B-A3B shape"),
            "{key}"
        );
    }
}

/// A GGUF file of one F32 tensor named `name` of `n` values (`fill` from
/// value 0), no metadata.
fn one_tensor_gguf(path: &Path, name: u8, n: u64, fill: impl Fn(u64) -> f32) {
    let mut f = Vec::from(&b"GGUF"[..]);
    f.extend(3u32.to_le_bytes());
    f.extend(1u64.to_le_bytes());
    f.extend(0u64.to_le_bytes());
    f.extend(1u64.to_le_bytes());
    f.push(name);
    f.extend(1u32.to_le_bytes());
    f.extend(n.to_le_bytes());
    f.extend(0u32.to_le_bytes());
    f.extend(0u64.to_le_bytes());
    f.resize(f.len().next_multiple_of(32), 0);
    for i in 0..n {
        f.extend(fill(i).to_le_bytes());
    }
    std::fs::write(path, f).unwrap();
}

/// The persisted sessions' key: the same file, n-gram checkpoint, and
/// vision projector give the same identity wherever they are; another header,
/// sampled payload, n-gram checkpoint, or vision projector gives another.
#[test]
fn the_gguf_identity_follows_the_file_and_the_ngram_checkpoint() {
    let dir = std::env::temp_dir().join(format!("lily-gguf-id-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let n = 1 << 18;
    let id = |name: &str, ngram: Option<&Path>, mmproj: Option<&str>| {
        let mm = mmproj.map(|m| Gguf::open(&dir.join(m)).unwrap());
        gguf_identity(&Gguf::open(&dir.join(name)).unwrap(), ngram, mm.as_ref())
            .unwrap()
    };
    one_tensor_gguf(&dir.join("a.gguf"), b't', n, |i| i as f32);
    std::fs::copy(dir.join("a.gguf"), dir.join("copy.gguf")).unwrap();
    one_tensor_gguf(&dir.join("name.gguf"), b'u', n, |i| i as f32);
    one_tensor_gguf(&dir.join("first.gguf"), b't', n, |i| {
        if i == 0 { 1.0 } else { i as f32 }
    });
    one_tensor_gguf(&dir.join("last.gguf"), b't', n, |i| {
        if i == n - 1 { 0.5 } else { i as f32 }
    });
    let a = id("a.gguf", None, None);
    assert_eq!(a.len(), crate::qwen4exp::config::CHECKPOINT_ID_HEX);
    assert_eq!(a, id("a.gguf", None, None));
    assert_eq!(a, id("copy.gguf", None, None));
    for other in ["name.gguf", "first.gguf", "last.gguf"] {
        assert_ne!(a, id(other, None, None), "{other}");
    }
    // The n-gram checkpoint: lily's own identity of its directory.
    for (sub, config) in
        [("ng1", "{\"a\":1}"), ("ng2", "{\"a\":2}"), ("ng1b", "{\"a\":1}")]
    {
        std::fs::create_dir_all(dir.join(sub)).unwrap();
        std::fs::write(dir.join(sub).join("config.json"), config).unwrap();
        std::fs::write(dir.join(sub).join("model.safetensors.index.json"), "{}")
            .unwrap();
    }
    let ng1 = id("a.gguf", Some(&dir.join("ng1")), None);
    assert_ne!(ng1, a);
    assert_eq!(ng1, id("a.gguf", Some(&dir.join("ng1b")), None));
    assert_ne!(ng1, id("a.gguf", Some(&dir.join("ng2")), None));
    // Vision projector (`mmproj`): switching projectors changes the checkpoint
    // identity so persisted image-derived state stays isolated per projector.
    one_tensor_gguf(&dir.join("mm1.gguf"), b'v', n, |i| i as f32);
    std::fs::copy(dir.join("mm1.gguf"), dir.join("mm1-copy.gguf")).unwrap();
    one_tensor_gguf(&dir.join("mm2.gguf"), b'v', n, |i| {
        if i == 0 { 2.0 } else { i as f32 }
    });
    let with_mm1 = id("a.gguf", None, Some("mm1.gguf"));
    assert_ne!(with_mm1, a);
    assert_eq!(with_mm1, id("a.gguf", None, Some("mm1-copy.gguf")));
    assert_ne!(with_mm1, id("a.gguf", None, Some("mm2.gguf")));
    assert_ne!(
        id("a.gguf", Some(&dir.join("ng1")), Some("mm1.gguf")),
        id("a.gguf", Some(&dir.join("ng1")), Some("mm2.gguf"))
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// ds4's published tensor table, the n-gram table aside: name to type and
/// ggml dimensions (row length first). Checked equal to the file's header.
fn published_tensors() -> BTreeMap<String, (GgmlType, Vec<u64>)> {
    use GgmlType::{Bf16, F16, F32, Iq2Xxs, Mxfp4, Q2K, Q4K, Q8_0};
    let mut t = BTreeMap::new();
    let mut put = |name: String, ty: GgmlType, dims: &[u64]| {
        t.insert(name, (ty, dims.to_vec()));
    };
    let (h, wide, lr) = (2560, 10240, 320);
    let hc = |put: &mut dyn FnMut(String, GgmlType, &[u64]), p: &str, inject: bool| {
        put(format!("{p}_norm.weight"), F32, &[wide]);
        put(format!("{p}_down.weight"), F16, &[wide, lr]);
        put(format!("{p}_up.weight"), F16, &[lr, wide]);
        if inject {
            put(format!("{p}_inject.weight"), F16, &[wide, 4]);
        }
    };
    put("token_embd.weight".into(), Bf16, &[h, 248320]);
    put("output.weight".into(), Q8_0, &[h, 248320]);
    hc(&mut put, "output_hc", false);
    for il in 0..49 {
        let b = format!("blk.{il}.");
        hc(&mut put, &format!("{b}hc_attn"), true);
        hc(&mut put, &format!("{b}hc_ffn"), true);
        if il == 48 || il % 4 == 3 {
            put(format!("{b}attn_q.weight"), Q8_0, &[h, 12288]);
            put(format!("{b}attn_k.weight"), Q8_0, &[h, 512]);
            put(format!("{b}attn_v.weight"), Q8_0, &[h, 512]);
            put(format!("{b}attn_output.weight"), Q8_0, &[6144, h]);
            put(format!("{b}attn_q_norm.weight"), F32, &[256]);
            put(format!("{b}attn_k_norm.weight"), F32, &[256]);
            put(format!("{b}indexer.q_proj.weight"), Q8_0, &[h, 512]);
            put(format!("{b}indexer.k_proj.weight"), Q8_0, &[h, 128]);
            put(format!("{b}indexer.q_norm.weight"), F32, &[128]);
            put(format!("{b}indexer.k_norm.weight"), F32, &[128]);
        } else {
            put(format!("{b}attn_qkv.weight"), Q8_0, &[h, wide]);
            put(format!("{b}attn_gate.weight"), Q8_0, &[h, 6144]);
            put(format!("{b}ssm_out.weight"), Q8_0, &[6144, h]);
            put(format!("{b}ssm_alpha.weight"), F32, &[h, 48]);
            put(format!("{b}ssm_beta.weight"), F32, &[h, 48]);
            put(format!("{b}ssm_a"), F32, &[48]);
            put(format!("{b}ssm_dt.bias"), F32, &[48]);
            put(format!("{b}ssm_norm.weight"), F32, &[128]);
            put(format!("{b}ssm_conv1d.weight"), F32, &[4, wide]);
        }
        let (gate_up, down, down_cols) =
            if il == 48 { (Q4K, Mxfp4, 640) } else { (Iq2Xxs, Q2K, 768) };
        put(format!("{b}ffn_gate_inp.weight"), F32, &[h, 512]);
        put(format!("{b}ffn_gate_exps.weight"), gate_up, &[h, 640, 512]);
        put(format!("{b}ffn_up_exps.weight"), gate_up, &[h, 640, 512]);
        put(format!("{b}ffn_down_exps.weight"), down, &[down_cols, h, 512]);
        put(format!("{b}ffn_gate_shexp.weight"), Q8_0, &[h, 640]);
        put(format!("{b}ffn_up_shexp.weight"), Q8_0, &[h, 640]);
        put(format!("{b}ffn_down_shexp.weight"), Q8_0, &[640, h]);
        put(format!("{b}ffn_gate_inp_shexp.weight"), F32, &[h]);
        if il == 1 {
            put(format!("{b}ple_key.weight"), Q8_0, &[h, wide]);
            put(format!("{b}ple_value.weight"), Q8_0, &[h, h]);
            for n in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                put(format!("{b}{n}.weight"), F32, &[wide]);
            }
            put(format!("{b}ple_conv1d.weight"), F32, &[4, wide]);
        }
    }
    let b = "blk.48.nextn.";
    put(format!("{b}eh_proj.weight"), Q8_0, &[2 * h, h]);
    put(format!("{b}enorm.weight"), F32, &[h]);
    put(format!("{b}hnorm.weight"), F32, &[wide]);
    hc(&mut put, &format!("{b}hc_head"), false);
    t
}

fn schema(
    tensors: &BTreeMap<String, (GgmlType, Vec<u64>)>,
    c: &Qwen4ExpConfig,
) -> Result<()> {
    validate_tensors(
        &|name| tensors.get(name).cloned().with_context(|| format!("no tensor {name}")),
        c,
        true,
    )
}

#[test]
fn the_published_tensor_table_passes_and_wrong_axes_do_not() {
    let c = config_from_metadata(&published(), 768).unwrap();
    let tensors = published_tensors();
    schema(&tensors, &c).unwrap();
    let with = |name: &str, dims: &[u64]| {
        let mut t = tensors.clone();
        t.get_mut(name).unwrap().1 = dims.to_vec();
        schema(&t, &c).unwrap_err().to_string()
    };
    // Equal products, other expert grouping: [hidden, experts, ff].
    let e = with("blk.5.ffn_gate_exps.weight", &[2560, 512, 640]);
    assert!(e.contains("blk.5.ffn_gate_exps.weight is [2560, 512, 640]"), "{e}");
    let e = with("blk.5.ffn_down_exps.weight", &[768, 512, 2560]);
    assert!(e.contains("blk.5.ffn_down_exps.weight"), "{e}");
    // A flattened rank.
    let e = with("blk.48.ffn_up_exps.weight", &[2560, 640 * 512]);
    assert!(e.contains("blk.48.ffn_up_exps.weight"), "{e}");
    let e = with("blk.3.attn_q.weight", &[2560, 6144, 2]);
    assert!(e.contains("blk.3.attn_q.weight"), "{e}");
    // Transposed.
    let e = with("blk.0.ssm_out.weight", &[2560, 6144]);
    assert!(e.contains("blk.0.ssm_out.weight"), "{e}");
    // Padded down rows past a block.
    let e = with("blk.5.ffn_down_exps.weight", &[640 + 256, 2560, 512]);
    assert!(e.contains("blk.5.ffn_down_exps.weight"), "{e}");
    let mut t = tensors.clone();
    t.remove("blk.48.nextn.hnorm.weight");
    assert!(schema(&t, &c).unwrap_err().to_string().contains("hnorm"));
}

#[test]
fn compression_ratios_and_rope_scaling_the_graph_does_not_take_are_refused() {
    let ratios = |f: &dyn Fn(usize) -> u64, n: usize| {
        Value::Array((0..n).map(|i| Value::U64(f(i))).collect())
    };
    let published_ratio = |i: usize| if i == 48 || i % 4 == 3 { 4 } else { 0 };
    let key = k("attention.compress_ratios");
    for (m, want) in [
        // Truncated to the first entry.
        (with(&key, Value::Array(vec![Value::U64(4)])), "1 compression ratios for 49"),
        (with(&key, ratios(&published_ratio, 48)), "48 compression ratios for 49"),
        // Ratio 8 on one later attention layer.
        (
            with(&key, ratios(&|i| if i == 7 { 8 } else { published_ratio(i) }, 49)),
            "layer 7: compression ratio 8, expected 4",
        ),
        // A draft head without QSA, a GDN layer with it.
        (
            with(&key, ratios(&|i| if i == 48 { 0 } else { published_ratio(i) }, 49)),
            "layer 48: compression ratio 0, expected 4",
        ),
        (
            with(&key, ratios(&|i| if i == 0 { 4 } else { published_ratio(i) }, 49)),
            "layer 0: compression ratio 4, expected 0",
        ),
        (with(&k("rope.scaling.type"), Value::Str("yarn".into())), "RoPE scaling"),
        (with(&k("rope.scaling.factor"), Value::F32(4.0)), "RoPE scaling"),
        (with(&k("rope.scale_linear"), Value::F32(2.0)), "RoPE scaling"),
        (
            with(
                &k("rope.dimension_sections"),
                Value::Array([24, 20, 20, 0].map(Value::U64).to_vec()),
            ),
            "rope.dimension_sections",
        ),
    ] {
        let e = err(&m);
        assert!(e.contains(want), "{want}: {e}");
    }
    // The sections lily implements, as llama.cpp writes them, are accepted.
    let ok = with(
        &k("rope.dimension_sections"),
        Value::Array([11, 11, 10, 0].map(Value::U64).to_vec()),
    );
    config_from_metadata(&ok, 768).unwrap();
}

fn qwen4_35b_meta() -> BTreeMap<String, Value> {
    let mut m = BTreeMap::new();
    m.insert("general.architecture".to_string(), Value::Str(ARCH.into()));
    for (key, v) in [
        ("block_count", 41u64),
        ("nextn_predict_layers", 1),
        ("context_length", 262144),
        ("embedding_length", 2048),
        ("vocab_size", 248320),
        ("attention.head_count", 16),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 256),
        ("attention.value_length", 256),
        ("attention.indexer.head_count", 4),
        ("attention.indexer.key_length", 128),
        ("attention.indexer.top_k", 2048),
        ("expert_count", 256),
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
        ("ple.ngram_size", 3),
        ("ple.heads_per_ngram", 8),
        ("ple.conv_kernel", 4),
        ("ple.eos_token_id", 248044),
        ("embedding_length_per_layer_input", 128),
    ] {
        m.insert(format!("{ARCH}.{key}"), Value::U32(v as u32));
    }
    m.insert(format!("{ARCH}.rope.freq_base"), Value::F32(1e7));
    m.insert(format!("{ARCH}.attention.layer_norm_rms_epsilon"), Value::F32(1e-6));
    let arr = |v: &[u64]| Value::Array(v.iter().map(|&x| Value::U64(x)).collect());
    let ratios: Vec<u64> =
        (0..41).map(|i| if i == 40 || i % 4 == 3 { 4 } else { 0 }).collect();
    m.insert(format!("{ARCH}.attention.compress_ratios"), arr(&ratios));
    m.insert(format!("{ARCH}.ple.layers"), arr(&[1]));
    m.insert(
        format!("{ARCH}.ple.layer_multipliers"),
        arr(&[23703573157769, 20109073645365, 8052911324071]),
    );
    let sizes = [10_000_019u64; 16];
    let mut offsets = vec![0u64];
    for s in &sizes[..15] {
        offsets.push(offsets.last().unwrap() + s);
    }
    m.insert(format!("{ARCH}.ple.head_vocab_sizes"), arr(&sizes));
    m.insert(format!("{ARCH}.ple.head_offsets"), arr(&offsets));
    m.insert("tokenizer.ggml.eos_token_id".to_string(), Value::U32(248046));
    m.insert("tokenizer.ggml.padding_token_id".to_string(), Value::U32(248044));
    m
}

/// Qwen4-35B-A3B metadata (Unsloth GGUF layout: 40 trunk + 1 MTP, H=2048,
/// E=256, k=8, F=512, nq=16, n_v=32, hc_lr=256, ple_head_dim=128, no
/// `ple.row_count` key) and merged GGUF tensors across all four RAM tiers.
#[test]
fn qwen4_35b_a3b_header_and_merged_tensors_pass() {
    use GgmlType::*;
    let m = qwen4_35b_meta();

    let c = config_from_metadata(&m, 512).unwrap();
    assert_eq!(c.num_hidden_layers, 40);
    assert_eq!(c.hidden_size, 2048);
    assert_eq!(c.num_experts, 256);
    assert_eq!(c.num_experts_per_tok, 8);
    assert_eq!(c.moe_intermediate_size, 512);
    assert_eq!(c.hc_lowrank, 256);
    assert_eq!(
        c.ple.as_ref().map(|p| (p.embed_dim, p.head_dim(), p.padded_vocab_size)),
        Some((2048, 128, 16 * 10_000_019))
    );

    // Build merged-tensor tables for all four RAM tiers (16 / 32 / 64 / 128 GB),
    // and for low-bit builds whose dense projections are IQ4_XS, with the
    // published expert count and with REAP's smaller ones.
    for (embed_ty, dense_ty, gu_ty, down_ty, experts) in [
        (Q4K, Q4K, Iq1M, Iq2Xxs, 256),   // 16 GB UD-IQ1_M
        (Iq4Nl, Q5K, Iq4Nl, Iq4Nl, 256), // 32 GB UD-IQ4_NL
        (Q6K, Q6K, Q6K, Q6K, 256),       // 64 GB UD-Q6_K_XL
        (Bf16, Bf16, Q8_0, Q8_0, 256),   // 128 GB UD-Q8_K_XL
        (Q4K, Iq4Xs, Iq2Xs, Iq3Xxs, 256),
        (Q4K, Iq4Xs, Iq3Xxs, Iq4Xs, 128),
        (Iq4Nl, Q4K, Iq4Xs, Iq4Xs, 192),
        (Q4K, Q5K, Iq3Xxs, Iq4Xs, 154),
    ] {
        let mut m = m.clone();
        m.insert(format!("{ARCH}.expert_count"), Value::U32(experts as u32));
        let c = config_from_metadata(&m, 512).unwrap();
        assert_eq!(c.num_experts, experts);
        let mut t = BTreeMap::new();
        let mut put = |name: String, ty: GgmlType, dims: &[usize]| {
            t.insert(name, (ty, dims.iter().map(|&d| d as u64).collect()));
        };
        let (h, wide, v, e, f, fs) = (2048, 8192, 248320, experts, 512, 512);
        let (nq, nkv, hd, lr, hc_c) = (16, 2, 256, 256, 4);
        put("token_embd.weight".into(), embed_ty, &[h, v]);
        put("output_norm.weight".into(), F32, &[h]);
        put("output.weight".into(), dense_ty, &[h, v]);
        let hc = |put: &mut dyn FnMut(String, GgmlType, &[usize]),
                  p: &str,
                  inject: bool| {
            put(format!("{p}_norm.weight"), F32, &[wide]);
            put(format!("{p}_up.weight"), dense_ty, &[lr, wide]);
            if inject {
                put(format!("{p}_down_inject.weight"), dense_ty, &[wide, lr + hc_c]);
            } else {
                put(format!("{p}_down.weight"), dense_ty, &[wide, lr]);
            }
        };
        hc(&mut put, "output_hc", false);
        for l in 0..=40 {
            let b = format!("blk.{l}.");
            hc(&mut put, &format!("{b}hc_attn"), true);
            hc(&mut put, &format!("{b}hc_ffn"), true);
            if l == 40 || l % 4 == 3 {
                put(format!("{b}attn_q.weight"), dense_ty, &[h, 2 * nq * hd]);
                put(format!("{b}attn_k.weight"), dense_ty, &[h, nkv * hd]);
                put(format!("{b}attn_v.weight"), dense_ty, &[h, nkv * hd]);
                put(format!("{b}attn_output.weight"), dense_ty, &[nq * hd, h]);
                put(format!("{b}attn_q_norm.weight"), F32, &[hd]);
                put(format!("{b}attn_k_norm.weight"), F32, &[hd]);
                put(format!("{b}indexer.q_proj.weight"), dense_ty, &[h, 4 * 128]);
                put(format!("{b}indexer.k_proj.weight"), dense_ty, &[h, 128]);
                put(format!("{b}indexer.q_norm.weight"), F32, &[128]);
                put(format!("{b}indexer.k_norm.weight"), F32, &[128]);
            } else {
                // Merged attn_qkv_gate + merged ssm_beta_alpha (quantized Q8_0).
                put(format!("{b}attn_qkv_gate.weight"), dense_ty, &[h, 8192 + 4096]);
                put(format!("{b}ssm_out.weight"), dense_ty, &[4096, h]);
                put(format!("{b}ssm_beta_alpha.weight"), Q8_0, &[h, 64]);
                put(format!("{b}ssm_a"), F32, &[32]);
                put(format!("{b}ssm_dt.bias"), F32, &[32]);
                put(format!("{b}ssm_conv1d.weight"), F32, &[4, 8192]);
                put(format!("{b}ssm_norm.weight"), F32, &[128]);
            }
            put(format!("{b}ffn_gate_inp.weight"), F32, &[h, e]);
            put(format!("{b}ffn_gate_exps.weight"), gu_ty, &[h, f, e]);
            put(format!("{b}ffn_up_exps.weight"), gu_ty, &[h, f, e]);
            put(format!("{b}ffn_down_exps.weight"), down_ty, &[f, h, e]);
            put(format!("{b}ffn_gate_shexp.weight"), dense_ty, &[h, fs]);
            put(format!("{b}ffn_up_shexp.weight"), dense_ty, &[h, fs]);
            put(format!("{b}ffn_down_shexp.weight"), dense_ty, &[fs, h]);
            let shexp_dims: &[usize] =
                if dense_ty == Bf16 && l == 0 { &[h, 1] } else { &[h] };
            put(format!("{b}ffn_gate_inp_shexp.weight"), F32, shexp_dims);
            if l == 1 {
                put(format!("{b}ple_key.weight"), dense_ty, &[h, wide]);
                put(format!("{b}ple_value.weight"), dense_ty, &[h, h]);
                for n in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                    put(format!("{b}{n}.weight"), F32, &[wide]);
                }
                put(format!("{b}ple_conv1d.weight"), F16, &[4, wide]);
            }
        }
        let b = "blk.40.nextn.";
        put(format!("{b}eh_proj.weight"), dense_ty, &[2 * h, h]);
        put(format!("{b}enorm.weight"), F32, &[h]);
        put(format!("{b}hnorm.weight"), F32, &[wide]);
        hc(&mut put, &format!("{b}hc_head"), false);
        schema(&t, &c).unwrap_or_else(|e| {
            panic!(
                "tier ({embed_ty:?}, {dense_ty:?}, {gu_ty:?}, {down_ty:?}, \
                 {experts} experts): {e:#}"
            )
        });
        // A file whose routed experts were not pruned with its header.
        let gate = "blk.0.ffn_gate_exps.weight".to_string();
        t.insert(gate.clone(), (gu_ty, vec![2048, 512, experts as u64 + 1]));
        let err = schema(&t, &c).unwrap_err().to_string();
        assert!(err.contains(&gate), "{err}");
    }
}

/// Split 2-file Unsloth GGUF auto-discovers sibling `*-00002-of-00002.gguf`,
/// and an explicit `--ngram-checkpoint` overrides it.
#[test]
fn resolve_ngram_source_auto_discovers_split_file2_and_respects_override() {
    fn tiny_gguf(has_engram: bool) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend(b"GGUF");
        out.extend(3u32.to_le_bytes());
        out.extend((u64::from(has_engram)).to_le_bytes());
        out.extend(0u64.to_le_bytes());
        if has_engram {
            let name = NGRAM_TABLE.as_bytes();
            out.extend((name.len() as u64).to_le_bytes());
            out.extend(name);
            out.extend(2u32.to_le_bytes());
            out.extend(32u64.to_le_bytes());
            out.extend(2u64.to_le_bytes());
            out.extend((GgmlType::Bf16 as u32).to_le_bytes());
            out.extend(0u64.to_le_bytes());
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        if has_engram {
            out.extend(vec![0u8; 2 * 32 * 2]);
        }
        out
    }

    let dir =
        std::env::temp_dir().join(format!("lily-ngram-resolve-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f1 = dir.join("Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf");
    let f2 = dir.join("Qwen4-35B-A3B-UD-IQ4_NL-00002-of-00002.gguf");
    let custom = dir.join("engram-BF16.gguf");
    std::fs::write(&f1, tiny_gguf(false)).unwrap();
    std::fs::write(&f2, tiny_gguf(true)).unwrap();
    std::fs::write(&custom, tiny_gguf(true)).unwrap();

    let g1 = Gguf::open(&f1).unwrap();
    assert_eq!(resolve_ngram_source(&f1, &g1, None).unwrap(), f2);
    assert_eq!(resolve_ngram_source(&f1, &g1, Some(&custom)).unwrap(), custom);
    // Single-file GGUF carrying its own engram resolves to itself.
    let g2 = Gguf::open(&f2).unwrap();
    assert_eq!(resolve_ngram_source(&f2, &g2, None).unwrap(), f2);

    std::fs::remove_dir_all(&dir).ok();
}

/// Unsloth Qwen4-35B-A3B GGUFs omit `qwen4exp.vocab_size`; the loader falls
/// back to `tokenizer.ggml.tokens.len()`.
#[test]
fn vocab_size_falls_back_to_tokenizer_tokens_len() {
    let mut m = qwen4_35b_meta();
    m.remove("qwen4exp.vocab_size");
    m.insert(
        "tokenizer.ggml.tokens".into(),
        Value::Array(vec![Value::Str(String::new()); 248_320]),
    );
    let c = config_from_metadata(&m, 512).unwrap();
    assert_eq!(c.vocab_size, 248_320);
}

/// Zero-sized PLE heads (which would panic on `% size`) and declared
/// `ple.row_count` smaller than `offset + size` are rejected on load.
#[test]
fn zero_sized_or_out_of_bounds_ple_head_is_refused() {
    let mut zero_head = qwen4_35b_meta();
    let mut sizes = vec![Value::U64(10_000_019); 16];
    sizes[3] = Value::U64(0);
    zero_head.insert(format!("{ARCH}.ple.head_vocab_sizes"), Value::Array(sizes));
    let err = config_from_metadata(&zero_head, 512).unwrap_err().to_string();
    assert!(err.contains("zero vocab size"), "{err}");

    let mut short_rows = qwen4_35b_meta();
    short_rows.insert(format!("{ARCH}.ple.row_count"), Value::U32(1000));
    let err = config_from_metadata(&short_rows, 512).unwrap_err().to_string();
    assert!(err.contains("smaller than head range"), "{err}");
}

/// Column-regrouping a K-quant `ssm_out` tensor whose 256-value super-blocks
/// span two 128-wide value heads dequantizes, regroups, and repacks to Q8_0.
#[test]
fn regrouped_columns_repacks_kquant_heads_to_q8_0() {
    let ctx = MetalContext::new().unwrap();
    let cols = 512usize; // 4 heads * 128 values, 2 Q4_K blocks per row
    let rows = 3usize;
    let n_k = 2usize;
    let r = 2usize;
    let head = 128usize;

    // Synthesize deterministic valid Q4_K blocks (144 bytes each).
    let q4k_rb = GgmlType::Q4K.row_bytes(cols).unwrap();
    let mut raw = vec![0u8; rows * q4k_rb];
    for (i, b) in raw.iter_mut().enumerate() {
        *b = ((i * 73 + 19) % 251) as u8;
    }
    for blk in raw.chunks_exact_mut(144) {
        blk[0..2].copy_from_slice(&f16::from_f32(0.05).to_le_bytes());
        blk[2..4].copy_from_slice(&f16::from_f32(0.02).to_le_bytes());
    }

    let mut file = Vec::from(&b"GGUF"[..]);
    file.extend(3u32.to_le_bytes());
    file.extend(1u64.to_le_bytes());
    file.extend(0u64.to_le_bytes());
    let name = b"blk.0.ssm_out.weight";
    file.extend((name.len() as u64).to_le_bytes());
    file.extend(name);
    file.extend(2u32.to_le_bytes());
    file.extend((cols as u64).to_le_bytes());
    file.extend((rows as u64).to_le_bytes());
    file.extend((GgmlType::Q4K as u32).to_le_bytes());
    file.extend(0u64.to_le_bytes());
    file.resize(file.len().next_multiple_of(32), 0);
    file.extend(&raw);

    let path = std::env::temp_dir()
        .join(format!("lily-regroup-q4k-{}.gguf", std::process::id()));
    std::fs::write(&path, &file).unwrap();
    let g = Gguf::open(&path).unwrap();
    let qw =
        regrouped(&ctx, &g, "blk.0.ssm_out.weight", 0, head, n_k, r, true).unwrap();
    std::fs::remove_file(&path).ok();

    assert_eq!(qw.ty, GgmlType::Q8_0);
    assert_eq!(qw.cols, cols);
    assert_eq!(qw.rows, rows);
    let got_raw = qw.t.raw_bytes();
    let q8_rb = GgmlType::Q8_0.row_bytes(cols).unwrap();
    for row in 0..rows {
        let mut src_f = vec![0f32; cols];
        crate::gguf::dequantize(
            GgmlType::Q4K,
            &raw[row * q4k_rb..(row + 1) * q4k_rb],
            &mut src_f,
        )
        .unwrap();
        let mut want = vec![0f32; cols];
        regroup(
            bytemuck::cast_slice(&src_f),
            4 * head,
            n_k,
            r,
            bytemuck::cast_slice_mut(&mut want),
        );
        let mut got = vec![0f32; cols];
        crate::gguf::dequantize(
            GgmlType::Q8_0,
            &got_raw[row * q8_rb..(row + 1) * q8_rb],
            &mut got,
        )
        .unwrap();
        for (b, (wb, gb)) in want.chunks_exact(32).zip(got.chunks_exact(32)).enumerate()
        {
            let amax = wb.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let tol = (amax / 127.0) * 0.55 + 1e-4;
            for (j, (&w, &v)) in wb.iter().zip(gb).enumerate() {
                assert!(
                    (w - v).abs() <= tol,
                    "row {row} col {}: want {w}, got {v} (diff {}, amax {amax})",
                    b * 32 + j,
                    (w - v).abs()
                );
            }
        }
    }
}

#[test]
fn memory_limit_is_capped_to_gpu_working_set_with_headroom() {
    use crate::engine::memory::{GPU_WORKING_SET_HEADROOM, cap_limit_to_working_set};

    const GIB: u64 = 1 << 30;
    // 64 GB Linux with default 50% gpu_mem_limit_pct (~32.45 GB working set):
    // a 44.7 GiB request is lowered to working_set - headroom.
    let working_set = 32_449_232_896u64;
    let requested = (44.7 * GIB as f64) as u64;
    assert_eq!(
        cap_limit_to_working_set(requested, working_set),
        working_set - GPU_WORKING_SET_HEADROOM,
    );
    // A request already within working_set - headroom is preserved verbatim.
    let smaller = (29.5 * GIB as f64) as u64;
    assert_eq!(cap_limit_to_working_set(smaller, working_set), smaller);
    // Raised GPU heap (e.g. 84% of 64 GB) leaves 44.7 GiB untouched.
    let raised = 54_500_000_000u64;
    assert_eq!(cap_limit_to_working_set(requested, raised), requested);
    // Unknown / degenerate working set does not clamp to zero.
    assert_eq!(cap_limit_to_working_set(requested, 0), requested);
    assert_eq!(
        cap_limit_to_working_set(requested, GPU_WORKING_SET_HEADROOM),
        requested
    );
}

/// Auto memory limit activates on 16–32 GB machines where unconstrained GGUF
/// serving would OOM, respects live `MemAvailable` on desktop sessions, honors
/// `LILY_MEMORY_GB` simulations, and leaves 128 GB machines unconstrained.
#[test]
fn auto_gguf_memory_limit_fits_small_machines_and_leaves_128gb_unconstrained() {
    use crate::engine::memory::auto_gguf_memory_limit;
    use crate::engine::memory::parse_aurora_gpu_budget;

    const GB: u64 = 1_000_000_000;
    const GIB: u64 = 1 << 30;

    // 16 GB M1 Air headless (16.19 GB RAM, 14.5 GB available, 13.6 GB working set,
    // raised gpu_mem_limit_pct=84 -> 13.6 GB aurora cap) + UD-IQ1_M (10.81 GB):
    // auto-derives 75% of RAM (~12.14 GB / 11.31 GiB).
    let m1_16 = auto_gguf_memory_limit(
        10_810_000_000,
        Some(16_190_000_000),
        Some(14_500_000_000),
        13_600_000_000,
        Some(13_600_000_000),
        false,
    );
    assert_eq!(m1_16, Some(16_190_000_000 - 16_190_000_000 / 4));

    // 16 GB M1 Air on stock 50% Vulkan heap (8.11 GB working set, 13.5 GB
    // MemAvailable): keeps 512 MiB driver headroom below working_set (~7.05 GiB)
    // instead of double-counting host headroom against an already-halved heap.
    let m1_stock50 = auto_gguf_memory_limit(
        10_810_000_000,
        Some(16_217_194_496),
        Some(13_500_000_000),
        8_108_597_248,
        None,
        false,
    );
    assert_eq!(m1_stock50, Some(8_108_597_248 - (512 << 20)));

    // 16 GB M4 Air with active desktop + raised gpu_mem_limit_pct (10.5 GB MemAvailable):
    // lowers target to 9.0 GB (avail - 1.5 GB headroom) so GGUF SSD expert streaming engages.
    let m4_desktop = auto_gguf_memory_limit(
        10_810_000_000,
        Some(16_190_000_000),
        Some(10_500_000_000),
        13_600_000_000,
        Some(11_400_000_000),
        false,
    );
    assert_eq!(m4_desktop, Some(9_000_000_000));

    // When aurora reports `limit 0` / `client_limit 0`, parse_aurora_gpu_budget
    // returns None (no artificial 50% cap); auto_gguf_memory_limit uses live
    // MemAvailable (more than half of RAM), and the loader's dynamic slab probe
    // adapts only if a kernel refuses allocation at runtime.
    let stock_txt = "user_committed 2483760312\nlimit 0\nclient_limit 0\n";
    assert_eq!(parse_aurora_gpu_budget(stock_txt, None, false), None);
    let m4_stock = auto_gguf_memory_limit(
        10_810_000_000,
        Some(15_824_384 * 1024),
        Some(10_500_000_000),
        12_150_000_000,
        None,
        false,
    );
    assert_eq!(m4_stock, Some(9_000_000_000));
    // Nonzero explicit aurora limit subtracts already-committed GPU memory.
    let explicit_txt =
        "user_committed 2000000000\nlimit 13000000000\nclient_limit 13000000000\n";
    assert_eq!(
        parse_aurora_gpu_budget(explicit_txt, None, false),
        Some(11_000_000_000)
    );

    // Exhausted aurora global budget (`user_committed >= limit`) is preserved as
    // `Some(0)` rather than discarded.
    let exhausted_txt = "user_committed 8000000000\nlimit 7500000000\nclient_limit 0\n";
    assert_eq!(parse_aurora_gpu_budget(exhausted_txt, None, false), Some(0));
    assert_eq!(
        auto_gguf_memory_limit(
            10_810_000_000,
            Some(16 * GIB),
            Some(10 * GB),
            12 * GB,
            Some(0),
            false,
        ),
        Some(0)
    );
    // Exhausted live MemAvailable (below headroom) is also preserved as Some(0).
    assert_eq!(
        auto_gguf_memory_limit(
            10_810_000_000,
            Some(16 * GIB),
            Some(GB),
            12 * GB,
            None,
            false,
        ),
        Some(0)
    );

    // 32 GB Mac + UD-IQ4_NL (21.57 GB): auto-derives 75% of RAM (24 GiB).
    let m_32 = auto_gguf_memory_limit(
        21_570_000_000,
        Some(32 * GIB),
        Some(29 * GB),
        26_800_000_000,
        Some(26_800_000_000),
        false,
    );
    assert_eq!(m_32, Some(24 * GIB));

    // 64 GB Mac + UD-Q6_K_XL (30.45 GB): fits comfortably unconstrained.
    let m_64 = auto_gguf_memory_limit(
        30_450_000_000,
        Some(64 * GIB),
        Some(58 * GB),
        53 * GB,
        Some(53 * GB),
        false,
    );
    assert_eq!(m_64, None);

    // 128 GB Mac + UD-Q8_K_XL (40.53 GB): stays unconstrained even at stock 50% (64 GiB).
    let m_128 = auto_gguf_memory_limit(
        40_530_000_000,
        Some(128 * GIB),
        Some(118 * GB),
        103 * GB,
        Some(64 * GIB),
        false,
    );
    assert_eq!(m_128, None);

    // Simulated 16 GB via LILY_MEMORY_GB on a 128 GB host ignores the host's
    // working set and available memory, capping at 75% of simulated RAM (12 GiB).
    let sim_16 = auto_gguf_memory_limit(
        10_810_000_000,
        Some(16 * GIB),
        None,
        103 * GB,
        None,
        true,
    );
    assert_eq!(sim_16, Some(12 * GIB));
}

/// The kernel's per-client unreclaimable share (half of RAM by default) caps
/// the whole load only where it bounds every object: on GPUs without idle VM
/// reclaim, where Borealis's heap and budget are the share, and with the stock
/// driver, which admits half of RAM. With idle reclaim (G17) and a driver that
/// admits more, the budget is above the share and only host/available/heap
/// limits remain.
#[test]
fn aurora_unreclaimable_share_caps_the_load_only_when_the_driver_does() {
    use crate::engine::memory::auto_gguf_memory_limit;
    use crate::engine::memory::parse_aurora_gpu_budget;

    const MIB: u64 = 1 << 20;
    // `gpu_memory` of a 32 GB M5 MacBook Air on 7.3.0 (2026-12-13).
    let m5 = "user_committed 917417472\nuser_resident 915418624\n\
              kernel_resident 61423616\nlimit 0\nclient_limit 0\nrefused 8\n\
              user_kept 0\nheld_limit 15947677696\nuser_unreclaimable 574975488\n\
              unreclaimable_limit 21369888112\n\
              client_unreclaimable_limit 15947677696\n";
    const SHARE: u64 = 15_947_677_696;
    // Its Borealis heapBudget with the stock driver (half of RAM as the driver
    // counts it, rounded down to a MiB) and with `heap_memory_percent=0.84`.
    const STOCK_BUDGET: u64 = 15_946_743_808;
    const RAISED_BUDGET: u64 = 21_011_365_888;

    // No driver budget (Metal, or no VK_EXT_memory_budget): the share.
    assert_eq!(parse_aurora_gpu_budget(m5, None, true), Some(SHARE));
    // The stock driver admits no more than the share: it still counts, also
    // when the two RAM totals put the driver's half up to the margin above it.
    assert_eq!(parse_aurora_gpu_budget(m5, Some(STOCK_BUDGET), true), Some(SHARE));
    assert_eq!(parse_aurora_gpu_budget(m5, Some(SHARE + 256 * MIB), true), Some(SHARE));
    // A driver that admits more on a GPU with idle reclaim: the share is left
    // out, and nothing else here is an explicit limit.
    assert_eq!(parse_aurora_gpu_budget(m5, Some(SHARE + 256 * MIB + 1), true), None);
    assert_eq!(parse_aurora_gpu_budget(m5, Some(RAISED_BUDGET), true), None);
    // Borealis's budget follows free memory (about 0.9 x 0.84 of what is
    // available above its reserve at 0.84): with 19 GB available it is about
    // 13.5 GB, below the share, which counts again as on main.
    assert_eq!(parse_aurora_gpu_budget(m5, Some(13_500_000_000), true), Some(SHARE));
    // The same raised budget where the share bounds all GPU memory: a device
    // that does not page device memory out (no idle reclaim: an older Borealis
    // or a `BRL_SYSMEM` override can still report a heap above the share), or
    // a kernel with idle reclaim off (`held_limit 0`).
    assert_eq!(parse_aurora_gpu_budget(m5, Some(RAISED_BUDGET), false), Some(SHARE));
    let unheld = m5.replace("held_limit 15947677696", "held_limit 0");
    assert_eq!(
        parse_aurora_gpu_budget(&unheld, Some(RAISED_BUDGET), true),
        Some(SHARE)
    );
    let no_held = m5.replace("held_limit 15947677696\n", "");
    assert_eq!(
        parse_aurora_gpu_budget(&no_held, Some(RAISED_BUDGET), true),
        Some(SHARE)
    );

    // `client_limit` still counts above any budget.
    let client = "limit 0\nclient_limit 13000000000\nheld_limit 15947677696\n\
                  client_unreclaimable_limit 15947677696\n";
    assert_eq!(
        parse_aurora_gpu_budget(client, Some(RAISED_BUDGET), true),
        Some(13_000_000_000)
    );

    // A 16 GB GPU without idle reclaim: the kernel exports the share, so
    // Borealis's heap and budget are at most the share, which counts; so it
    // does when a driver reports more.
    let m1 = "user_committed 0\nlimit 0\nclient_limit 0\nheld_limit 8107589632\n\
              unreclaimable_limit 10865344512\nclient_unreclaimable_limit 8107589632\n";
    for budget in [7_000_000_000, 8_107_589_632, 12_000_000_000] {
        assert_eq!(
            parse_aurora_gpu_budget(m1, Some(budget), false),
            Some(8_107_589_632)
        );
    }

    // Qwen4-35B-A3B UD-IQ4_XS (first file 20.52 GB) on the 32 GB M5 with
    // 28.86 GB available: the stock driver keeps the 14.48 GiB fit; with the
    // raised heap (24.95 GiB) the fit is 75% of RAM, as on other 32 GB Macs.
    let ram = 31_894_536_192;
    let stock = auto_gguf_memory_limit(
        20_516_282_464,
        Some(ram),
        Some(28_864_000_000),
        31_894_536_192,
        parse_aurora_gpu_budget(m5, Some(STOCK_BUDGET), true),
        false,
    );
    assert_eq!(stock, Some(SHARE - 384 * MIB));
    let raised = auto_gguf_memory_limit(
        20_516_282_464,
        Some(ram),
        Some(28_864_000_000),
        26_791_116_800,
        parse_aurora_gpu_budget(m5, Some(RAISED_BUDGET), true),
        false,
    );
    assert_eq!(raised, Some(ram - ram / 4));
}

/// End-to-end GPU test of GGUF SSD expert streaming across heterogeneous quant
/// buckets: forces evictions and disk reloads across 4 layers (2 buckets) and
/// verifies bit-exact parity with resident weights for decode (`m=1`), verify
/// (`m=3`, `moe_verify_grouped`), and prefill (`m=8`, `moe_grouped_sgemm`).
#[test]
fn gguf_expert_cache_heterogeneous_buckets_match_resident_bit_exact() {
    // Two distinct quant buckets interleaved across layers, mirroring UD-IQ1_M.
    let even = (GgmlType::Iq2Xxs, GgmlType::Iq2Xs);
    let odd = (GgmlType::Iq1M, GgmlType::Iq2Xxs);
    let layers = [even, odd, even, odd];
    gguf_expert_cache_matches_resident("mixed", layers, &[1, 3, 8, 1], false);
}

/// The same with idle KV memory lent and taken back between the rounds, so
/// that every kernel reads both blocks and the slab, and each move is seen by
/// the round after it.
#[test]
fn gguf_expert_cache_with_lent_layers_matches_resident_bit_exact() {
    let even = (GgmlType::Iq2Xxs, GgmlType::Iq2Xs);
    let odd = (GgmlType::Iq1M, GgmlType::Iq2Xxs);
    let layers = [even, odd, even, odd];
    let rows = [1, 3, 8, 1, 3, 8, 1, 1];
    gguf_expert_cache_matches_resident("lent", layers, &rows, true);
}

/// A split request runs the resident experts while the service thread reads
/// the missing ones, and must give the bytes a resident layer gives. The
/// single rows in between read the slot tables the split requests left, and
/// the paired `m=16` rounds exercise both `qg_moe_group_slots_small` (`pairs=64`)
/// and an all-hits split pass (`missed == 0`).
#[cfg(target_os = "linux")]
#[test]
fn gguf_expert_cache_split_requests_match_resident_bit_exact() {
    if !MetalContext::new().expect("GPU context").matrix16_int8() {
        return;
    }
    // The two expert buckets of Qwen4-35B-A3B UD-IQ4_XS.
    let even = (GgmlType::Iq4Xs, GgmlType::Q4K);
    let odd = (GgmlType::Q5K, GgmlType::Q5K);
    gguf_expert_cache_matches_resident(
        "split",
        [even, odd, even, odd],
        &[40, 1, 40, 40, 1, 16, 16, 67],
        false,
    );
}

/// Split requests over layers that move to a block and back.
#[cfg(target_os = "linux")]
#[test]
fn gguf_expert_cache_split_requests_with_lent_layers_match_resident_bit_exact() {
    if !MetalContext::new().expect("GPU context").matrix16_int8() {
        return;
    }
    let even = (GgmlType::Iq4Xs, GgmlType::Q4K);
    let odd = (GgmlType::Q5K, GgmlType::Q5K);
    gguf_expert_cache_matches_resident(
        "split-lent",
        [even, odd, even, odd],
        &[40, 40, 1, 40, 16, 16, 67, 1],
        true,
    );
}

/// Runs each row count of `rows` over every layer through a cache holding
/// half the experts and compares it with the resident weights. More than 8
/// rows go as split requests through the INT8 kernels. With `lend`, a layer of
/// each bucket has a block in the first two rounds of every three.
fn gguf_expert_cache_matches_resident(
    tag: &str,
    layer_tys: [(GgmlType, GgmlType); 4],
    rows: &[usize],
    lend: bool,
) {
    use std::io::Write as _;

    use crate::experts::expert_cache::ExpertCache;
    use crate::experts::expert_cache::lend::LendableMoe;
    use crate::experts::expert_store::{GgufExpertStore, UsageRanking};
    use crate::kernels::moe as moe_k;
    use crate::kernels::qwen_gguf::{
        LateExperts, MoeGroupScratch, SharedAdd, moe_down, moe_gate_up, moe_grouped_i8,
        moe_grouped_i8_x_bytes_for, moe_grouped_sgemm, moe_verify_grouped,
    };

    let ctx = MetalContext::new().expect("GPU context");
    let (layers, experts, ff, hidden, used) =
        (4usize, 8usize, 256usize, 256usize, 4usize);

    // Deterministic synthetic GGUF blocks (valid finite f16 scales).
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u32 = || {
        state =
            state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 32) as u32
    };
    let mut make_blocks = |ty: GgmlType, total_rows: usize, cols: usize| -> Vec<u8> {
        let rb = ty.row_bytes(cols).unwrap();
        let bs = ty.block_bytes();
        let mut raw = vec![0u8; total_rows * rb];
        for blk in raw.chunks_exact_mut(bs) {
            for b in blk.iter_mut() {
                *b = next_u32() as u8;
            }
            // Keep f16 scales modest and finite so outputs never overflow.
            let d = half::f16::from_f32(0.05).to_le_bytes();
            match ty {
                GgmlType::Iq2Xxs | GgmlType::Iq2Xs | GgmlType::Iq4Xs => {
                    blk[0] = d[0];
                    blk[1] = d[1];
                }
                GgmlType::Iq1M => {
                    // IQ1_M stores f16 scale across the top 4 bits of the 4 u16s at 48..56.
                    let bits = half::f16::from_f32(0.05).to_bits();
                    for i in 0..4 {
                        let off = 48 + 2 * i;
                        let mut v = u16::from_le_bytes([blk[off], blk[off + 1]]);
                        v = (v & 0x0fff) | (((bits >> (4 * i)) & 0xf) << 12);
                        blk[off..off + 2].copy_from_slice(&v.to_le_bytes());
                    }
                }
                GgmlType::Q4K | GgmlType::Q5K => {
                    let d = half::f16::from_f32(0.002).to_le_bytes();
                    blk[..4].copy_from_slice(&[d[0], d[1], d[0], d[1]]);
                }
                _ => {}
            }
        }
        raw
    };

    struct TensorEntry {
        name: String,
        dims: [u64; 3],
        ty: GgmlType,
        data: Vec<u8>,
    }
    let mut entries = Vec::new();
    let mut resident: Vec<(QWeight, QWeight, QWeight)> = Vec::new();
    for (l, &(gu_ty, dn_ty)) in layer_tys.iter().enumerate() {
        let g_raw = make_blocks(gu_ty, experts * ff, hidden);
        let u_raw = make_blocks(gu_ty, experts * ff, hidden);
        let d_raw = make_blocks(dn_ty, experts * hidden, ff);
        resident.push((
            QWeight::from_bytes(&ctx, &g_raw, gu_ty, hidden, experts * ff).unwrap(),
            QWeight::from_bytes(&ctx, &u_raw, gu_ty, hidden, experts * ff).unwrap(),
            QWeight::from_bytes(&ctx, &d_raw, dn_ty, ff, experts * hidden).unwrap(),
        ));
        entries.push(TensorEntry {
            name: format!("blk.{l}.ffn_gate_exps.weight"),
            dims: [hidden as u64, ff as u64, experts as u64],
            ty: gu_ty,
            data: g_raw,
        });
        entries.push(TensorEntry {
            name: format!("blk.{l}.ffn_up_exps.weight"),
            dims: [hidden as u64, ff as u64, experts as u64],
            ty: gu_ty,
            data: u_raw,
        });
        entries.push(TensorEntry {
            name: format!("blk.{l}.ffn_down_exps.weight"),
            dims: [ff as u64, hidden as u64, experts as u64],
            ty: dn_ty,
            data: d_raw,
        });
    }

    // Write a minimal valid GGUF v3 file to a unique temp path.
    let tmp_path = std::env::temp_dir()
        .join(format!("lily-gguf-expert-cache-{tag}-{}.gguf", std::process::id()));
    {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&0u64.to_le_bytes());
        let mut rel_off = 0u64;
        for e in &entries {
            hdr.extend_from_slice(&(e.name.len() as u64).to_le_bytes());
            hdr.extend_from_slice(e.name.as_bytes());
            hdr.extend_from_slice(&3u32.to_le_bytes());
            for d in e.dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&(e.ty as u32).to_le_bytes());
            hdr.extend_from_slice(&rel_off.to_le_bytes());
            rel_off = (rel_off + e.data.len() as u64).next_multiple_of(32);
        }
        let data_start = hdr.len().next_multiple_of(32);
        hdr.resize(data_start, 0);
        let mut f = std::fs::File::create(&tmp_path).unwrap();
        f.write_all(&hdr).unwrap();
        let mut written = 0usize;
        for e in &entries {
            f.write_all(&e.data).unwrap();
            written += e.data.len();
            let pad = written.next_multiple_of(32) - written;
            if pad > 0 {
                f.write_all(&vec![0u8; pad]).unwrap();
                written += pad;
            }
        }
        f.flush().unwrap();
    }

    let g = Gguf::open(&tmp_path).unwrap();
    let mut cfg = config_from_metadata(&published(), ff).unwrap();
    cfg.num_hidden_layers = layers;
    cfg.num_experts = experts;
    cfg.num_experts_per_tok = used;
    cfg.moe_intermediate_size = ff;
    cfg.hidden_size = hidden;

    let store = GgufExpertStore::open(&g, &cfg).unwrap();
    assert_eq!(store.buckets().len(), 2);
    // Give each bucket only `experts` slots (half of its 2*experts capacity),
    // guaranteeing misses, evictions, and disk reloads across layers 0..4!
    let bucket_slots = store.split_slots_for_total(2 * experts).unwrap();
    assert_eq!(bucket_slots, vec![experts, experts]);
    let lent_bytes: usize =
        store.buckets().iter().map(|b| experts * b.slice_bytes()).sum();

    let mut cache = ExpertCache::new_gguf(&ctx, &store, &bucket_slots).unwrap();
    let ranking = UsageRanking::uniform(layers, experts);
    cache
        .fill_and_serve_gguf(store, &ranking, used, Some(0.1), 500, true, None)
        .unwrap();
    let link = cache.link();
    let moe: Vec<LendableMoe> =
        (0..layers).map(|layer| moe_of_cached_layer(&ctx, &cache, layer)).collect();
    if lend {
        cache.enable_lending(1 << 40, 0, |layer| &moe[layer]).unwrap();
    }

    let mut rand_f32 = |n: usize| -> Vec<f32> {
        (0..n).map(|_| (next_u32() as f32 / u32::MAX as f32 - 0.5) * 0.5).collect()
    };

    let mut directs = 0usize;
    // Split requests that found some experts resident and others missing, and
    // split requests that found every expert resident.
    let mut mixed = 0usize;
    let mut all_hits = 0usize;
    for (round, &m) in rows.iter().enumerate() {
        if let Some(lender) = cache.lender() {
            let before = ctx.current_allocated();
            match round % 3 {
                0 => lender.lend(&ctx, 0).unwrap(),
                2 => lender.make_room(&ctx, 1 << 40).unwrap(),
                _ => {}
            }
            // One layer of each bucket, with all its experts.
            let blocks = if round % 3 == 2 { 0 } else { lent_bytes };
            assert_eq!(lender.lent_bytes(), blocks, "round {round}");
            match round % 3 {
                0 => assert!(ctx.current_allocated() >= before + lent_bytes),
                2 => assert!(ctx.current_allocated() + lent_bytes <= before),
                _ => {}
            }
        }
        let pairs = m * used;
        let x = Tensor::from_f32_as_bf16(&ctx, &rand_f32(m * hidden), &[m * hidden])
            .unwrap();
        let sh = Tensor::from_f32_as_bf16(&ctx, &rand_f32(m * hidden), &[m * hidden])
            .unwrap();
        let sg = Tensor::from_f32(&ctx, &rand_f32(m), &[m]).unwrap();
        let scores = Tensor::from_f32(
            &ctx,
            &(0..pairs).map(|i| 0.1 + 0.05 * (i % 5) as f32).collect::<Vec<_>>(),
            &[pairs],
        )
        .unwrap();
        let sc = MoeGroupScratch::new(&ctx, pairs, experts, ff, hidden).unwrap();
        let act_res = Tensor::zeros(&ctx, &[pairs * ff], DType::BF16).unwrap();
        let act_cch = Tensor::zeros(&ctx, &[pairs * ff], DType::BF16).unwrap();
        let slots_buf = Tensor::zeros(&ctx, &[pairs], DType::U32).unwrap();

        for (layer, (rg, ru, rd)) in resident.iter().enumerate() {
            // Route every expert on m=8 (full prefill sweep), subsets on m=1,3.
            // Split requests route five that shift by round, so part of
            // them is still resident from the round before; `m == 16` routes
            // a fixed 4-expert set per layer so two back-to-back rounds fit in
            // the 8-slot buckets and produce an all-hits split request.
            let split = m > 8;
            let sel: Vec<u32> = (0..pairs)
                .map(|i| {
                    let e = if m == 16 {
                        layer + i % 4
                    } else if split {
                        round + layer + i % 5
                    } else {
                        layer * 3 + i
                    };
                    (e % experts) as u32
                })
                .collect();
            let tsel = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sel),
                &[pairs],
                DType::U32,
            )
            .unwrap();
            let weights = moe[layer].get();
            let stack = |w: &LinearWeights| w.gguf().unwrap().parts[0].clone();
            let cg = stack(&weights.expert_gate);
            let cu = stack(&weights.expert_up);
            let cd = stack(&weights.expert_down);
            let table = weights.slot_of.clone().unwrap();
            let out_res = Tensor::zeros(&ctx, &[m * hidden], DType::BF16).unwrap();
            let out_cch = Tensor::zeros(&ctx, &[m * hidden], DType::BF16).unwrap();

            let before = link.stats();
            let pass = ctx.begin().unwrap();
            // The next layer, in the other bucket, predicted half right: two
            // it routes to, two it does not, a repeat and an id no layer has.
            let next = (layer + 1) % layers;
            let e = |i: usize| ((next * 3 + i) % experts) as u32;
            let guess = [e(0), e(5), e(1), e(6), e(0), u32::MAX];
            let tguess = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&guess),
                &[6],
                DType::U32,
            )
            .unwrap();
            // Single rows as decode sends them, answered inside the pass with
            // the next layer's predictions packed in the same direct post.
            let direct = (m == 1)
                .then(|| {
                    link.encode_direct_request(
                        &pass,
                        layer,
                        &tsel,
                        pairs,
                        Some((next, &tguess, 6)),
                    )
                    .unwrap()
                })
                .flatten();
            if split {
                #[cfg(target_os = "linux")]
                {
                    let req = link.enqueue_split(layer, &tsel, pairs).unwrap();
                    pass.signal_event(&link.routed, req.seq).unwrap();
                    pass.wait_event(&link.ready, req.hits_seq).unwrap();
                    let need = moe_grouped_i8_x_bytes_for(m, hidden, rg.ty).unwrap();
                    let x_i8 =
                        Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).unwrap();
                    let wait = |p: &crate::metal::ComputePass<'_>| {
                        p.wait_event(&link.ready, req.seq)
                    };
                    let late = LateExperts { slots: req.late_slots, wait: &wait };
                    for (g, u, d, out, table, late) in [
                        (&cg, &cu, &cd, &out_cch, Some(&table), Some(late)),
                        (rg, ru, rd, &out_res, None, None),
                    ] {
                        moe_grouped_i8(
                            &ctx,
                            &pass,
                            g,
                            u,
                            d,
                            ff,
                            hidden,
                            &x,
                            &tsel,
                            &scores,
                            SharedAdd { out: &sh, gate: &sg },
                            out,
                            &sc,
                            &x_i8,
                            table,
                            late,
                            m,
                            used,
                            experts,
                        )
                        .unwrap();
                        pass.memory_barrier().unwrap();
                    }
                }
            } else if let Some(seq) = direct {
                directs += 1;
                link.encode_direct_wait(&pass, seq).unwrap();
                pass.memory_barrier().unwrap();
            } else {
                let seq =
                    link.enqueue_ahead(layer, &tsel, pairs, Some((next, &tguess, 6)));
                pass.signal_event(&link.routed, seq).unwrap();
                pass.wait_event(&link.ready, seq).unwrap();
            }
            if split {
                // Encoded above.
            } else if m == 1 {
                moe_k::moe_remap_slots(&ctx, &pass, &tsel, &table, &slots_buf, pairs)
                    .unwrap();
                pass.memory_barrier().unwrap();
                moe_gate_up(
                    &ctx, &pass, &cg, &cu, ff, &x, &slots_buf, &act_cch, m, used,
                )
                .unwrap();
                pass.memory_barrier().unwrap();
                moe_down(
                    &ctx,
                    &pass,
                    &cd,
                    ff,
                    hidden,
                    &act_cch,
                    &slots_buf,
                    &scores,
                    Some(SharedAdd { out: &sh, gate: &sg }),
                    &out_cch,
                    m,
                    used,
                )
                .unwrap();

                moe_gate_up(&ctx, &pass, rg, ru, ff, &x, &tsel, &act_res, m, used)
                    .unwrap();
                pass.memory_barrier().unwrap();
                moe_down(
                    &ctx,
                    &pass,
                    rd,
                    ff,
                    hidden,
                    &act_res,
                    &tsel,
                    &scores,
                    Some(SharedAdd { out: &sh, gate: &sg }),
                    &out_res,
                    m,
                    used,
                )
                .unwrap();
            } else if m == 3 {
                moe_verify_grouped(
                    &ctx,
                    &pass,
                    &cg,
                    &cu,
                    &cd,
                    ff,
                    hidden,
                    &x,
                    &tsel,
                    &scores,
                    SharedAdd { out: &sh, gate: &sg },
                    &out_cch,
                    &sc,
                    Some(&table),
                    m,
                    used,
                    experts,
                )
                .unwrap();
                pass.memory_barrier().unwrap();
                moe_verify_grouped(
                    &ctx,
                    &pass,
                    rg,
                    ru,
                    rd,
                    ff,
                    hidden,
                    &x,
                    &tsel,
                    &scores,
                    SharedAdd { out: &sh, gate: &sg },
                    &out_res,
                    &sc,
                    None,
                    m,
                    used,
                    experts,
                )
                .unwrap();
            } else {
                moe_grouped_sgemm(
                    &ctx,
                    &pass,
                    &cg,
                    &cu,
                    &cd,
                    ff,
                    hidden,
                    &x,
                    &tsel,
                    &scores,
                    SharedAdd { out: &sh, gate: &sg },
                    &out_cch,
                    &sc,
                    Some(&table),
                    m,
                    used,
                    experts,
                )
                .unwrap();
                pass.memory_barrier().unwrap();
                moe_grouped_sgemm(
                    &ctx,
                    &pass,
                    rg,
                    ru,
                    rd,
                    ff,
                    hidden,
                    &x,
                    &tsel,
                    &scores,
                    SharedAdd { out: &sh, gate: &sg },
                    &out_res,
                    &sc,
                    None,
                    m,
                    used,
                    experts,
                )
                .unwrap();
            }
            pass.commit().unwrap().wait().unwrap();
            let after = link.stats();
            let missed = after.misses - before.misses;
            if split && missed > 0 && missed < after.lookups - before.lookups {
                mixed += 1;
            }
            if split && missed == 0 && after.lookups > before.lookups {
                all_hits += 1;
            }
            assert!(out_res.to_f32().unwrap().iter().all(|v| v.is_finite()));
            assert_eq!(
                out_cch.raw_bytes(),
                out_res.raw_bytes(),
                "GGUF expert cache m={m} round={round} layer={layer} differs from resident"
            );
        }
    }
    let stats = link.stats();
    assert!(stats.lookups > 0 && stats.misses > 0, "expected disk reloads: {stats:?}");
    assert!(
        directs > 0 || !rows.contains(&1),
        "no request was answered inside its pass"
    );
    assert!(
        mixed > 0 || rows.iter().all(|&m| m <= 8),
        "no split request had both hits and misses"
    );
    assert!(all_hits > 0 || !rows.contains(&16), "no split request hit every expert");
    let ahead = stats.prefetch;
    assert!(
        ahead.useful > 0 && ahead.issued > ahead.useful,
        "expected right and wrong predictions: {ahead:?}"
    );
    drop(moe);
    drop(cache);

    // Budget below the minimum 1-layer-per-bucket slab must fail rather than
    // silently returning an oversized slab.
    let store_check = GgufExpertStore::open(&g, &cfg).unwrap();
    assert!(
        store_check.split_slots_for_budget(store_check.min_slab_bytes() - 1).is_err()
    );
    assert!(store_check.split_slots_for_budget(store_check.min_slab_bytes()).is_ok());

    // Mismatched usage ranking dimensions must return Err (never panic).
    let mut cache_bad = ExpertCache::new_gguf(&ctx, &store_check, &[4, 4]).unwrap();
    let short_ranking = UsageRanking::uniform(1, experts);
    assert!(
        cache_bad
            .fill_and_serve_gguf(
                store_check,
                &short_ranking,
                used,
                Some(0.25),
                1000,
                false,
                None
            )
            .is_err()
    );
    drop(cache_bad);

    let _ = std::fs::remove_file(&tmp_path);
}

/// `layer`'s FFN weights over `cache`; what is not an expert is a stand-in.
fn moe_of_cached_layer(
    ctx: &MetalContext,
    cache: &crate::experts::expert_cache::ExpertCache,
    layer: usize,
) -> crate::experts::expert_cache::lend::LendableMoe {
    let linear = |q: QWeight| LinearWeights::Gguf(GgufLinear { parts: vec![q] });
    let other = || {
        let t = Tensor::zeros(ctx, &[4], DType::F32).unwrap();
        linear(QWeight::new(t, GgmlType::F32, 4, 1).unwrap())
    };
    let (gate, up, down, table) = cache.gguf_layer_weights(layer).unwrap();
    crate::experts::expert_cache::lend::LendableMoe::new(Box::new(MoeWeights {
        gate: other(),
        expert_gate: linear(gate),
        expert_up: linear(up),
        expert_down: linear(down),
        slot_of: Some(table),
        cache: Some((cache.link(), layer)),
        ahead: None,
        shared: MlpWeights {
            gate_up_proj: other(),
            gate_proj: other(),
            up_proj: other(),
            down_proj: other(),
        },
        shared_gate: other(),
    }))
}

fn push_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

enum SyntheticKv<'a> {
    U32(&'a str, u32),
    F32(&'a str, f32),
    Bool(&'a str, bool),
    Str(&'a str, &'a str),
    F32Arr(&'a str, &'a [f32]),
    BoolArr(&'a str, &'a [bool]),
    StrArr(&'a str, &'a [&'a str]),
}

fn write_synthetic_gguf(
    path: &Path,
    kvs: &[SyntheticKv<'_>],
    tensors: &[(&str, &[u64], GgmlType, &[u8])],
) {
    let mut out = Vec::from(&b"GGUF"[..]);
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend((kvs.len() as u64).to_le_bytes());
    for kv in kvs {
        match *kv {
            SyntheticKv::U32(k, v) => {
                push_gguf_str(&mut out, k);
                out.extend(4u32.to_le_bytes());
                out.extend(v.to_le_bytes());
            }
            SyntheticKv::F32(k, v) => {
                push_gguf_str(&mut out, k);
                out.extend(6u32.to_le_bytes());
                out.extend(v.to_le_bytes());
            }
            SyntheticKv::Bool(k, v) => {
                push_gguf_str(&mut out, k);
                out.extend(7u32.to_le_bytes());
                out.push(u8::from(v));
            }
            SyntheticKv::Str(k, v) => {
                push_gguf_str(&mut out, k);
                out.extend(8u32.to_le_bytes());
                push_gguf_str(&mut out, v);
            }
            SyntheticKv::F32Arr(k, vs) => {
                push_gguf_str(&mut out, k);
                out.extend(9u32.to_le_bytes());
                out.extend(6u32.to_le_bytes());
                out.extend((vs.len() as u64).to_le_bytes());
                for &v in vs {
                    out.extend(v.to_le_bytes());
                }
            }
            SyntheticKv::BoolArr(k, vs) => {
                push_gguf_str(&mut out, k);
                out.extend(9u32.to_le_bytes());
                out.extend(7u32.to_le_bytes());
                out.extend((vs.len() as u64).to_le_bytes());
                for &v in vs {
                    out.push(u8::from(v));
                }
            }
            SyntheticKv::StrArr(k, vs) => {
                push_gguf_str(&mut out, k);
                out.extend(9u32.to_le_bytes());
                out.extend(8u32.to_le_bytes());
                out.extend((vs.len() as u64).to_le_bytes());
                for &v in vs {
                    push_gguf_str(&mut out, v);
                }
            }
        }
    }
    let mut offset = 0u64;
    for &(name, dims, ty, data) in tensors {
        push_gguf_str(&mut out, name);
        out.extend((dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend(d.to_le_bytes());
        }
        out.extend((ty as u32).to_le_bytes());
        out.extend(offset.to_le_bytes());
        offset = (offset + data.len() as u64).next_multiple_of(32);
    }
    out.resize(out.len().next_multiple_of(32), 0);
    for &(_, _, _, data) in tensors {
        out.extend(data);
        let pad = data.len().next_multiple_of(32) - data.len();
        out.resize(out.len() + pad, 0);
    }
    std::fs::write(path, &out).unwrap();
}

#[test]
fn mmproj_gguf_discovers_interleaves_patch_embd_and_runs_forward() {
    use crate::qwen4exp::vision::VisionTower;
    use crate::qwen4exp::vision_weights;

    let tmp =
        std::env::temp_dir().join(format!("lily-mmproj-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let sub = tmp.join("UD-Q6_K_XL");
    std::fs::create_dir_all(&sub).unwrap();

    let (h, heads, inter, p, c_in, pos_n, out_h) =
        (72usize, 1usize, 144usize, 2usize, 3usize, 16usize, 64usize);
    let m = h * 4;

    let text_path = sub.join("Qwen4-test-00001-of-00002.gguf");
    write_synthetic_gguf(
        &text_path,
        &[
            SyntheticKv::Str("general.architecture", ARCH),
            SyntheticKv::StrArr(
                "tokenizer.ggml.tokens",
                &[
                    "a",
                    "<|vision_start|>",
                    "<|vision_end|>",
                    "<|image_pad|>",
                    "<|video_pad|>",
                ],
            ),
        ],
        &[],
    );

    // Distinct marker values in patch_embd.weight (t=0) vs .1 (t=1) to prove
    // [H, C, T=2, P, P] interleaving.
    let pp = p * p;
    let mut p0_f32 = vec![0.0f32; h * c_in * pp];
    let mut p1_f32 = vec![0.0f32; h * c_in * pp];
    for o in 0..h {
        for c in 0..c_in {
            for k in 0..pp {
                let idx = (o * c_in + c) * pp + k;
                p0_f32[idx] =
                    ((o % 7) as f32 * 0.01) + (c as f32 * 0.1) + 0.001 * k as f32;
                p1_f32[idx] =
                    -(((o % 5) as f32 * 0.01) + (c as f32 * 0.1) + 0.002 * k as f32);
            }
        }
    }
    let zeros_f32 = |n: usize| vec![0u8; n * 4];
    let ones_f32 = |n: usize| -> Vec<u8> {
        vec![1.0f32; n].iter().flat_map(|v| v.to_le_bytes()).collect()
    };
    let small_bf16 = |n: usize| -> Vec<u8> {
        (0..n)
            .flat_map(|i| bf16::from_f32(((i % 13) as f32 - 6.0) * 0.01).to_le_bytes())
            .collect()
    };
    let small_f16 = |n: usize| -> Vec<u8> {
        (0..n)
            .flat_map(|i| f16::from_f32(((i % 11) as f32 - 5.0) * 0.01).to_le_bytes())
            .collect()
    };

    let p0_bytes: Vec<u8> = p0_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let p1_bytes: Vec<u8> = p1_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let patch_b = zeros_f32(h);
    let ln_w = ones_f32(h);
    let ln_b = zeros_f32(h);
    let qkv_w = small_bf16(3 * h * h);
    let qkv_b = zeros_f32(3 * h);
    let proj_w = small_f16(h * h); // exercise F16 -> BF16 conversion too
    let proj_b = zeros_f32(h);
    let fc1_w = small_bf16(inter * h);
    let fc1_b = zeros_f32(inter);
    let fc2_w = small_bf16(h * inter);
    let fc2_b = zeros_f32(h);
    let mm0_w = small_bf16(m * m);
    let mm0_b = zeros_f32(m);
    let mm2_w = small_bf16(out_h * m);
    let mm2_b = zeros_f32(out_h);

    let write_mmproj = |dest: &Path,
                        file_type: u32,
                        proj_dim: u32,
                        deepstack: bool,
                        spatial_merge: u32,
                        qkv_ty: GgmlType,
                        pos_rows: usize| {
        let pos_buf = zeros_f32(pos_rows * h);
        let qkv_bytes = if qkv_ty == GgmlType::Q8_0 {
            vec![0u8; (3 * h * h / 32) * 34]
        } else {
            qkv_w.clone()
        };
        write_synthetic_gguf(
            dest,
            &[
                SyntheticKv::Str("general.architecture", "clip"),
                SyntheticKv::U32("general.file_type", file_type),
                SyntheticKv::Bool("clip.has_vision_encoder", true),
                SyntheticKv::Str("clip.projector_type", "qwen3vl_merger"),
                SyntheticKv::U32("clip.vision.projection_dim", proj_dim),
                SyntheticKv::U32("clip.vision.block_count", 1),
                SyntheticKv::U32("clip.vision.embedding_length", h as u32),
                SyntheticKv::U32("clip.vision.attention.head_count", heads as u32),
                SyntheticKv::U32("clip.vision.feed_forward_length", inter as u32),
                SyntheticKv::U32("clip.vision.patch_size", p as u32),
                SyntheticKv::U32("clip.vision.spatial_merge_size", spatial_merge),
                SyntheticKv::F32("clip.vision.attention.layer_norm_epsilon", 1e-6),
                SyntheticKv::F32Arr("clip.vision.image_mean", &[0.5, 0.5, 0.5]),
                SyntheticKv::F32Arr("clip.vision.image_std", &[0.5, 0.5, 0.5]),
                SyntheticKv::BoolArr("clip.vision.is_deepstack_layers", &[deepstack]),
            ],
            &[
                (
                    "v.patch_embd.weight",
                    &[p as u64, p as u64, c_in as u64, h as u64],
                    GgmlType::F32,
                    &p0_bytes,
                ),
                (
                    "v.patch_embd.weight.1",
                    &[p as u64, p as u64, c_in as u64, h as u64],
                    GgmlType::F32,
                    &p1_bytes,
                ),
                ("v.patch_embd.bias", &[h as u64], GgmlType::F32, &patch_b),
                (
                    "v.position_embd.weight",
                    &[h as u64, pos_rows as u64],
                    GgmlType::F32,
                    &pos_buf,
                ),
                ("v.blk.0.ln1.weight", &[h as u64], GgmlType::F32, &ln_w),
                ("v.blk.0.ln1.bias", &[h as u64], GgmlType::F32, &ln_b),
                (
                    "v.blk.0.attn_qkv.weight",
                    &[h as u64, (3 * h) as u64],
                    qkv_ty,
                    &qkv_bytes,
                ),
                ("v.blk.0.attn_qkv.bias", &[(3 * h) as u64], GgmlType::F32, &qkv_b),
                (
                    "v.blk.0.attn_out.weight",
                    &[h as u64, h as u64],
                    GgmlType::F16,
                    &proj_w,
                ),
                ("v.blk.0.attn_out.bias", &[h as u64], GgmlType::F32, &proj_b),
                ("v.blk.0.ln2.weight", &[h as u64], GgmlType::F32, &ln_w),
                ("v.blk.0.ln2.bias", &[h as u64], GgmlType::F32, &ln_b),
                (
                    "v.blk.0.ffn_up.weight",
                    &[h as u64, inter as u64],
                    GgmlType::Bf16,
                    &fc1_w,
                ),
                ("v.blk.0.ffn_up.bias", &[inter as u64], GgmlType::F32, &fc1_b),
                (
                    "v.blk.0.ffn_down.weight",
                    &[inter as u64, h as u64],
                    GgmlType::Bf16,
                    &fc2_w,
                ),
                ("v.blk.0.ffn_down.bias", &[h as u64], GgmlType::F32, &fc2_b),
                ("v.post_ln.weight", &[h as u64], GgmlType::F32, &ln_w),
                ("v.post_ln.bias", &[h as u64], GgmlType::F32, &ln_b),
                ("mm.0.weight", &[m as u64, m as u64], GgmlType::Bf16, &mm0_w),
                ("mm.0.bias", &[m as u64], GgmlType::F32, &mm0_b),
                ("mm.2.weight", &[m as u64, out_h as u64], GgmlType::Bf16, &mm2_w),
                ("mm.2.bias", &[out_h as u64], GgmlType::F32, &mm2_b),
            ],
        );
    };

    // Parent directory has both F16 and BF16 -> BF16 wins.
    let parent_f16 = tmp.join("mmproj-F16.gguf");
    let parent_bf16 = tmp.join("mmproj-BF16.gguf");
    write_mmproj(&parent_f16, 1, out_h as u32, false, 2, GgmlType::Bf16, pos_n);
    write_mmproj(&parent_bf16, 32, out_h as u32, false, 2, GgmlType::Bf16, pos_n);
    assert_eq!(
        resolve_mmproj(&text_path, out_h, None).unwrap(),
        Some(parent_bf16.clone())
    );

    // Mismatched projection_dim and deepstack flags are rejected explicitly.
    let bad_dim = tmp.join("mmproj-bad-dim.gguf");
    write_mmproj(&bad_dim, 32, 999, false, 2, GgmlType::Bf16, pos_n);
    assert!(resolve_mmproj(&text_path, out_h, Some(&bad_dim)).is_err());
    let bad_ds = tmp.join("mmproj-bad-ds.gguf");
    write_mmproj(&bad_ds, 32, out_h as u32, true, 2, GgmlType::Bf16, pos_n);
    assert!(resolve_mmproj(&text_path, out_h, Some(&bad_ds)).is_err());

    // Incompatible sibling candidates (non-2x2 spatial_merge_size, quantized
    // tensor dtype, non-square position table) must be rejected explicitly AND
    // skipped during auto-discovery so the supported parent file is still used.
    let bad_merge = sub.join("mmproj-BF16-merge3.gguf");
    write_mmproj(&bad_merge, 32, out_h as u32, false, 3, GgmlType::Bf16, pos_n);
    assert!(resolve_mmproj(&text_path, out_h, Some(&bad_merge)).is_err());
    let bad_quant = sub.join("mmproj-Q8_0.gguf");
    write_mmproj(&bad_quant, 7, out_h as u32, false, 2, GgmlType::Q8_0, pos_n);
    assert!(resolve_mmproj(&text_path, out_h, Some(&bad_quant)).is_err());
    let bad_pos = sub.join("mmproj-BF16-nonsquare.gguf");
    write_mmproj(&bad_pos, 32, out_h as u32, false, 2, GgmlType::Bf16, 6);
    assert!(resolve_mmproj(&text_path, out_h, Some(&bad_pos)).is_err());
    assert_eq!(
        resolve_mmproj(&text_path, out_h, None).unwrap(),
        Some(parent_bf16.clone())
    );

    // A supported sibling takes precedence over the parent directory even when
    // incompatible siblings sit beside it.
    let sibling = sub.join("mmproj-F32.gguf");
    write_mmproj(&sibling, 0, out_h as u32, false, 2, GgmlType::Bf16, pos_n);
    assert_eq!(resolve_mmproj(&text_path, out_h, None).unwrap(), Some(sibling));

    // Parse config + load weights + verify patch_embd [H, C, 2, P, P] interleaving + GPU forward.
    let text_g = Gguf::open(&text_path).unwrap();
    let mm_g = Gguf::open(&parent_bf16).unwrap();
    let mm_f16_g = Gguf::open(&parent_f16).unwrap();
    assert_ne!(
        gguf_identity(&text_g, None, Some(&mm_g)).unwrap(),
        gguf_identity(&text_g, None, Some(&mm_f16_g)).unwrap(),
        "switching between BF16 and F16 mmproj must separate disk cache namespaces"
    );
    let vcfg = vision_config_from_mmproj(&mm_g, &text_g, out_h).unwrap();
    assert_eq!(vcfg.vision_start_token_id, 1);
    assert_eq!(vcfg.vision_end_token_id, 2);
    assert_eq!(vcfg.image_token_id, 3);
    assert_eq!(vcfg.video_token_id, 4);

    let ctx = MetalContext::new().unwrap();
    let weights = vision_weights::load_gguf(&ctx, &mm_g, &vcfg).unwrap();
    let got_patch = weights.patch_proj_w.to_f32().unwrap();
    for o in 0..h {
        for c in 0..c_in {
            for k in 0..pp {
                let src_idx = (o * c_in + c) * pp + k;
                let dst0 = ((o * c_in + c) * 2) * pp + k;
                let dst1 = ((o * c_in + c) * 2 + 1) * pp + k;
                assert_eq!(got_patch[dst0], bf16::from_f32(p0_f32[src_idx]).to_f32());
                assert_eq!(got_patch[dst1], bf16::from_f32(p1_f32[src_idx]).to_f32());
            }
        }
    }

    let mut tower = VisionTower::new(vcfg.clone(), weights).unwrap();
    let pixels = vec![0.25f32; 16 * vcfg.patch_dim()];
    let out = tower.forward(&ctx, &pixels, 4, 4).unwrap();
    let vals = out.merged.to_f32().unwrap();
    assert_eq!(vals.len(), 4 * out_h);
    assert!(vals.iter().all(|v| v.is_finite()));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
#[ignore = "requires LILY_QWEN4_GGUF pointing to a Qwen4-35B-A3B GGUF with mmproj beside it"]
fn real_qwen4_mmproj_loads_and_encodes_images() {
    use crate::qwen4exp::image::{RgbImage, patchify};
    use crate::qwen4exp::vision::VisionTower;
    use crate::qwen4exp::vision_weights;

    let path =
        PathBuf::from(std::env::var("LILY_QWEN4_GGUF").expect("LILY_QWEN4_GGUF"));
    let text_g = Gguf::open(&path).unwrap();
    let mut cfg = config_from_gguf(&text_g).unwrap();
    let mp = resolve_mmproj(&path, cfg.hidden_size, None)
        .unwrap()
        .expect("mmproj auto-discovered beside Qwen4 GGUF");
    let mm_g = Gguf::open(&mp).unwrap();
    let vcfg = vision_config_from_mmproj(&mm_g, &text_g, cfg.hidden_size).unwrap();
    cfg.vision = Some(vcfg.clone());
    cfg.validate_vision().unwrap();

    let ctx = MetalContext::new().unwrap();
    let weights = vision_weights::load_gguf(&ctx, &mm_g, &vcfg).unwrap();
    eprintln!(
        "loaded real mmproj {} ({:.2} GB, {} blocks)",
        mp.display(),
        weights.bytes() as f64 / 1e9,
        vcfg.depth
    );
    let mut tower = VisionTower::new(vcfg, weights).unwrap();

    let solid = |r: u8, g: u8, b: u8| {
        let mut data = Vec::with_capacity(256 * 256 * 3);
        for _ in 0..256 * 256 {
            data.extend_from_slice(&[r, g, b]);
        }
        patchify(&RgbImage::new(256, 256, data).unwrap()).unwrap()
    };
    let red = solid(220, 30, 30);
    let blue = solid(30, 30, 220);

    let out_r = tower.forward(&ctx, &red.data, red.grid_h, red.grid_w).unwrap();
    let vr = out_r.merged.to_f32().unwrap();
    eprintln!(
        "256x256 red: {} tokens x {}, gpu {:.1} ms, host {:.1} ms",
        red.tokens(),
        cfg.hidden_size,
        out_r.gpu_secs * 1e3,
        out_r.host_secs * 1e3
    );
    let out_b = tower.forward(&ctx, &blue.data, blue.grid_h, blue.grid_w).unwrap();
    let vb = out_b.merged.to_f32().unwrap();
    eprintln!(
        "256x256 blue: {} tokens x {}, gpu {:.1} ms, host {:.1} ms",
        blue.tokens(),
        cfg.hidden_size,
        out_b.gpu_secs * 1e3,
        out_b.host_secs * 1e3
    );

    assert_eq!(vr.len(), red.tokens() * cfg.hidden_size);
    assert!(vr.iter().all(|v| v.is_finite()));
    assert!(vb.iter().all(|v| v.is_finite()));
    let dot: f64 = vr.iter().zip(&vb).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
    let nr = vr.iter().map(|&a| f64::from(a) * f64::from(a)).sum::<f64>().sqrt();
    let nb = vb.iter().map(|&b| f64::from(b) * f64::from(b)).sum::<f64>().sqrt();
    let cos = dot / (nr * nb);
    let rms_r = (nr * nr / vr.len() as f64).sqrt();
    eprintln!("red rms={rms_r:.4}, cos(red, blue)={cos:.4}");
    assert!(rms_r > 0.01 && rms_r < 100.0, "unexpected rms {rms_r}");
    assert!(cos < 0.99, "red and blue embeddings collapsed (cos={cos})");
}

/// Agnes-3.1-Flash GGUF metadata (48 trunk layers + 1 MTP layer = 49 blocks,
/// hidden_size=2048, 256 experts, 1M context, 160M-row PLE) parses and passes
/// schema validation with `blk.48.nextn.*` and `IQ4_XS`/`Q8_0`/`Q6_K`/`BF16`
/// tensors; 49 trunk layers (block_count=50, nextn=1) are refused.
#[test]
fn agnes_31_flash_48_layer_header_and_schema_pass() {
    use GgmlType::*;

    let mut m = qwen4_35b_meta();
    m.insert(format!("{ARCH}.block_count"), Value::U32(49));
    m.insert(format!("{ARCH}.nextn_predict_layers"), Value::U32(1));
    m.insert(format!("{ARCH}.context_length"), Value::U32(1_048_576));
    m.insert(format!("{ARCH}.ple.row_count"), Value::U32(160_003_584));
    let ratios: Vec<Value> = (0..49)
        .map(|i| Value::U64(if i == 48 || i % 4 == 3 { 4 } else { 0 }))
        .collect();
    m.insert(format!("{ARCH}.attention.compress_ratios"), Value::Array(ratios));

    let c = config_from_metadata(&m, 512).expect("Agnes-3.1-Flash header parses");
    assert_eq!(c.num_hidden_layers, 48);
    assert_eq!(c.hidden_size, 2048);
    assert_eq!(c.num_experts, 256);
    assert_eq!(c.num_experts_per_tok, 8);
    assert_eq!(c.max_position_embeddings, 1_048_576);
    assert_eq!(
        c.layer_types.iter().filter(|t| **t == LayerType::FullAttention).count(),
        12
    );
    assert_eq!(
        c.layer_types.iter().filter(|t| **t == LayerType::LinearAttention).count(),
        36
    );
    assert_eq!(c.mtp.as_ref().map(|mtp| mtp.layers), Some(1));
    assert_eq!(
        c.ple.as_ref().map(|p| (
            p.layer,
            p.embed_dim,
            p.head_dim(),
            p.padded_vocab_size
        )),
        Some((1, 2048, 128, 160_003_584))
    );

    // Exact Preyazz/Agnes-3.1-Flash-IQ4_XS.gguf tensor layout across blk.0..=48.
    let mut t = BTreeMap::new();
    let mut put = |name: String, ty: GgmlType, dims: &[usize]| {
        t.insert(name, (ty, dims.iter().map(|&d| d as u64).collect()));
    };
    let (h, wide, v, e, f, fs) = (2048, 8192, 248320, 256, 512, 512);
    let (nq, nkv, hd, lr, hc_c) = (16, 2, 256, 256, 4);
    put("token_embd.weight".into(), Q6K, &[h, v]);
    put("output_norm.weight".into(), F32, &[h]);
    put("output.weight".into(), Q6K, &[h, v]);
    let hc =
        |put: &mut dyn FnMut(String, GgmlType, &[usize]), p: &str, inject: bool| {
            put(format!("{p}_norm.weight"), F32, &[wide]);
            put(format!("{p}_up.weight"), Q8_0, &[lr, wide]);
            if inject {
                put(format!("{p}_down_inject.weight"), Q8_0, &[wide, lr + hc_c]);
            } else {
                put(format!("{p}_down.weight"), Q8_0, &[wide, lr]);
            }
        };
    hc(&mut put, "output_hc", false);
    for l in 0..=48 {
        let b = format!("blk.{l}.");
        hc(&mut put, &format!("{b}hc_attn"), true);
        hc(&mut put, &format!("{b}hc_ffn"), true);
        if l == 48 || l % 4 == 3 {
            put(format!("{b}attn_q.weight"), Q8_0, &[h, 2 * nq * hd]);
            put(format!("{b}attn_k.weight"), Q8_0, &[h, nkv * hd]);
            put(format!("{b}attn_v.weight"), Q8_0, &[h, nkv * hd]);
            put(format!("{b}attn_output.weight"), Q8_0, &[nq * hd, h]);
            put(format!("{b}attn_q_norm.weight"), F32, &[hd]);
            put(format!("{b}attn_k_norm.weight"), F32, &[hd]);
            put(format!("{b}indexer.q_proj.weight"), Bf16, &[h, 4 * 128]);
            put(format!("{b}indexer.k_proj.weight"), Bf16, &[h, 128]);
            put(format!("{b}indexer.q_norm.weight"), F32, &[128]);
            put(format!("{b}indexer.k_norm.weight"), F32, &[128]);
        } else {
            put(format!("{b}attn_qkv_gate.weight"), Q8_0, &[h, 8192 + 4096]);
            put(format!("{b}ssm_out.weight"), Q8_0, &[4096, h]);
            put(format!("{b}ssm_beta_alpha.weight"), Q8_0, &[h, 64]);
            put(format!("{b}ssm_a"), F32, &[32]);
            put(format!("{b}ssm_dt.bias"), F32, &[32]);
            put(format!("{b}ssm_conv1d.weight"), F32, &[4, 8192]);
            put(format!("{b}ssm_norm.weight"), F32, &[128]);
        }
        put(format!("{b}ffn_gate_inp.weight"), F32, &[h, e]);
        put(format!("{b}ffn_gate_exps.weight"), Iq4Xs, &[h, f, e]);
        put(format!("{b}ffn_up_exps.weight"), Iq4Xs, &[h, f, e]);
        put(format!("{b}ffn_down_exps.weight"), Iq4Xs, &[f, h, e]);
        put(format!("{b}ffn_gate_shexp.weight"), Q8_0, &[h, fs]);
        put(format!("{b}ffn_up_shexp.weight"), Q8_0, &[h, fs]);
        put(format!("{b}ffn_down_shexp.weight"), Q8_0, &[fs, h]);
        put(format!("{b}ffn_gate_inp_shexp.weight"), F32, &[h]);
        if l == 1 {
            put(format!("{b}ple_key.weight"), Q8_0, &[h, wide]);
            put(format!("{b}ple_value.weight"), Q8_0, &[h, h]);
            for n in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                put(format!("{b}{n}.weight"), F32, &[wide]);
            }
            put(format!("{b}ple_conv1d.weight"), F16, &[4, wide]);
        }
    }
    let b = "blk.48.nextn.";
    put(format!("{b}eh_proj.weight"), Iq4Xs, &[2 * h, h]);
    put(format!("{b}enorm.weight"), F32, &[h]);
    put(format!("{b}hnorm.weight"), F32, &[wide]);
    hc(&mut put, &format!("{b}hc_head"), false);
    schema(&t, &c).expect("Agnes-3.1-Flash IQ4_XS schema passes");

    // 49 trunk layers (block_count=50, nextn=1) must still be refused.
    let mut bad = m;
    bad.insert(format!("{ARCH}.block_count"), Value::U32(50));
    let bad_ratios: Vec<Value> = (0..50)
        .map(|i| Value::U64(if i == 49 || i % 4 == 3 { 4 } else { 0 }))
        .collect();
    bad.insert(format!("{ARCH}.attention.compress_ratios"), Value::Array(bad_ratios));
    let err = config_from_metadata(&bad, 512).unwrap_err().to_string();
    assert!(err.contains("not a supported"), "{err}");
}
