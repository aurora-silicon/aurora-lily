use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use half::{bf16, f16};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::{Value, json};

use super::*;
use crate::graph_ir::spec::expand_layer_template;
use crate::safetensors::Checkpoint;

static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

pub(super) struct TempDir(PathBuf);

impl TempDir {
    pub(super) fn new(prefix: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir()
            .join(format!("lily-graph-ir-{prefix}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    pub(super) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[expect(
    clippy::arc_with_non_send_sync,
    reason = "GraphRunner requires an Arc, but the context stays on the test thread."
)]
fn runner_context() -> std::sync::Arc<crate::metal::MetalContext> {
    std::sync::Arc::new(crate::metal::MetalContext::new().expect("gpu ctx"))
}

struct TensorEntry {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn write_safetensors_dir(dir: &Path, config: Option<Value>, entries: &[TensorEntry]) {
    if let Some(cfg) = config {
        fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&cfg).expect("config json"),
        )
        .expect("write config.json");
    }

    let mut header = BTreeMap::<String, Value>::new();
    let mut blob = Vec::<u8>::new();
    for e in entries {
        let start = blob.len() as u64;
        blob.extend_from_slice(&e.data);
        let end = blob.len() as u64;
        header.insert(
            e.name.clone(),
            json!({
                "dtype": e.dtype,
                "shape": e.shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&header).expect("header json");
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + blob.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&blob);
    fs::write(dir.join("model.safetensors"), file_bytes)
        .expect("write model.safetensors");
}

fn push_bf16(
    entries: &mut Vec<TensorEntry>,
    name: impl Into<String>,
    shape: Vec<usize>,
    vals: &[f32],
) {
    let bf: Vec<bf16> = vals.iter().copied().map(bf16::from_f32).collect();
    entries.push(TensorEntry {
        name: name.into(),
        dtype: "BF16",
        shape,
        data: bytemuck::cast_slice(&bf).to_vec(),
    });
}

/// Generates an MLX affine packed tensor triple (`{base}.weight`, `.scales`, `.biases`)
/// and returns its exact dequantized BF16-rounded matrix `[out, in]` as f32.
fn push_affine(
    entries: &mut Vec<TensorEntry>,
    rng: &mut StdRng,
    base: &str,
    [out_f, in_f]: [usize; 2],
    bits: usize,
    group_size: usize,
    scale_mag: f32,
) -> Vec<f32> {
    assert!(matches!(bits, 4 | 8));
    assert!(in_f.is_multiple_of(group_size));
    let per_word = 32 / bits;
    let words = in_f / per_word;
    let groups = in_f / group_size;
    let max_q = (1u32 << bits) - 1;

    let mut codes = vec![0u32; out_f * words];
    let mut scales = vec![bf16::from_f32(0.0); out_f * groups];
    let mut biases = vec![bf16::from_f32(0.0); out_f * groups];
    let mut dequant = vec![0.0f32; out_f * in_f];

    for r in 0..out_f {
        for g in 0..groups {
            let s = bf16::from_f32(rng.gen_range(0.5 * scale_mag..scale_mag));
            let b = bf16::from_f32(-s.to_f32() * (max_q as f32) * 0.5);
            scales[r * groups + g] = s;
            biases[r * groups + g] = b;
            let sf = s.to_f32();
            let bf = b.to_f32();
            for j in 0..group_size {
                let c = g * group_size + j;
                let q = rng.gen_range(0..=max_q);
                codes[r * words + c / per_word] |= q << ((c % per_word) * bits);
                dequant[r * in_f + c] = bf16::from_f32(sf * (q as f32) + bf).to_f32();
            }
        }
    }

    entries.push(TensorEntry {
        name: format!("{base}.weight"),
        dtype: "U32",
        shape: vec![out_f, words],
        data: bytemuck::cast_slice(&codes).to_vec(),
    });
    entries.push(TensorEntry {
        name: format!("{base}.scales"),
        dtype: "BF16",
        shape: vec![out_f, groups],
        data: bytemuck::cast_slice(&scales).to_vec(),
    });
    entries.push(TensorEntry {
        name: format!("{base}.biases"),
        dtype: "BF16",
        shape: vec![out_f, groups],
        data: bytemuck::cast_slice(&biases).to_vec(),
    });
    dequant
}

fn push_dummy_affine(
    entries: &mut Vec<TensorEntry>,
    base: &str,
    out_f: usize,
    in_f: usize,
    bits: usize,
    gs: usize,
) {
    let words = in_f / (32 / bits);
    let groups = in_f / gs;
    entries.push(TensorEntry {
        name: format!("{base}.weight"),
        dtype: "U32",
        shape: vec![out_f, words],
        data: vec![0u8; out_f * words * 4],
    });
    entries.push(TensorEntry {
        name: format!("{base}.scales"),
        dtype: "BF16",
        shape: vec![out_f, groups],
        data: vec![0u8; out_f * groups * 2],
    });
    entries.push(TensorEntry {
        name: format!("{base}.biases"),
        dtype: "BF16",
        shape: vec![out_f, groups],
        data: vec![0u8; out_f * groups * 2],
    });
}

/// Builds a synthetic Llama-style checkpoint matching `spec` (using tiny dims)
/// with mixed 4-bit / 8-bit affine projections and returns weights for CPU ref.
struct SynthModelWeights {
    embed: Vec<f32>,
    final_norm: Vec<f32>,
    lm_head: Vec<f32>,
    layers: Vec<SynthLayerWeights>,
}

struct SynthLayerWeights {
    in_norm: Vec<f32>,
    q: Vec<f32>,
    q_bias: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k: Vec<f32>,
    k_norm: Option<Vec<f32>>,
    v: Vec<f32>,
    o: Vec<f32>,
    post_norm: Vec<f32>,
    gate: Vec<f32>,
    gate_bias: Option<Vec<f32>>,
    up: Vec<f32>,
    down: Vec<f32>,
}

fn build_synthetic_llama_dir(
    dir: &Path,
    spec: &ModelGraphSpec,
    q_bits: usize,
    k_bits: usize,
    v_bits: usize,
    gate_bits: usize,
    up_bits: usize,
) -> SynthModelWeights {
    let mut rng = StdRng::seed_from_u64(42);
    let h = spec.dims.hidden_size;
    let vocab = spec.dims.vocab_size;
    let inter = spec.dims.intermediate_size;
    let nq = spec.dims.num_attention_heads;
    let nkv = spec.dims.num_key_value_heads;
    let hd = spec.dims.head_dim;
    let gs = 64;

    let mut entries = Vec::new();
    let embed_raw: Vec<f32> = (0..vocab * h)
        .map(|_| bf16::from_f32(rng.gen_range(-0.2f32..0.2)).to_f32())
        .collect();
    push_bf16(&mut entries, "model.embed_tokens.weight", vec![vocab, h], &embed_raw);

    let final_norm_raw: Vec<f32> =
        (0..h).map(|_| bf16::from_f32(rng.gen_range(0.8f32..1.2)).to_f32()).collect();
    push_bf16(&mut entries, "model.norm.weight", vec![h], &final_norm_raw);

    let lm_head =
        push_affine(&mut entries, &mut rng, "lm_head", [vocab, h], 8, gs, 0.02);

    let mut layers = Vec::with_capacity(spec.dims.num_layers);
    for l in 0..spec.dims.num_layers {
        let in_norm: Vec<f32> = (0..h)
            .map(|_| bf16::from_f32(rng.gen_range(0.8f32..1.2)).to_f32())
            .collect();
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.input_layernorm.weight", l),
            vec![h],
            &in_norm,
        );
        let q = push_affine(
            &mut entries,
            &mut rng,
            &expand_layer_template("model.layers.{layer}.self_attn.q_proj", l),
            [nq * hd, h],
            q_bits,
            gs,
            0.03,
        );
        let k = push_affine(
            &mut entries,
            &mut rng,
            &expand_layer_template("model.layers.{layer}.self_attn.k_proj", l),
            [nkv * hd, h],
            k_bits,
            gs,
            0.03,
        );
        let v = push_affine(
            &mut entries,
            &mut rng,
            &expand_layer_template("model.layers.{layer}.self_attn.v_proj", l),
            [nkv * hd, h],
            v_bits,
            gs,
            0.03,
        );
        let o = push_affine(
            &mut entries,
            &mut rng,
            &expand_layer_template("model.layers.{layer}.self_attn.o_proj", l),
            [h, nq * hd],
            4,
            gs,
            0.03,
        );
        let post_norm: Vec<f32> = (0..h)
            .map(|_| bf16::from_f32(rng.gen_range(0.8f32..1.2)).to_f32())
            .collect();
        push_bf16(
            &mut entries,
            expand_layer_template(
                "model.layers.{layer}.post_attention_layernorm.weight",
                l,
            ),
            vec![h],
            &post_norm,
        );
        let gate = push_affine(
            &mut entries,
            &mut rng,
            &expand_layer_template("model.layers.{layer}.mlp.gate_proj", l),
            [inter, h],
            gate_bits,
            gs,
            0.03,
        );
        let up = push_affine(
            &mut entries,
            &mut rng,
            &expand_layer_template("model.layers.{layer}.mlp.up_proj", l),
            [inter, h],
            up_bits,
            gs,
            0.03,
        );
        let down = push_affine(
            &mut entries,
            &mut rng,
            &expand_layer_template("model.layers.{layer}.mlp.down_proj", l),
            [h, inter],
            4,
            gs,
            0.03,
        );
        layers.push(SynthLayerWeights {
            in_norm,
            q,
            q_bias: None,
            q_norm: None,
            k,
            k_norm: None,
            v,
            o,
            post_norm,
            gate,
            gate_bias: None,
            up,
            down,
        });
    }

    let cfg = json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": vocab,
        "hidden_size": h,
        "num_hidden_layers": spec.dims.num_layers,
        "num_attention_heads": nq,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "intermediate_size": inter,
        "rms_norm_eps": spec.dims.rms_norm_eps,
        "max_position_embeddings": spec.dims.max_position_embeddings,
        "rope_theta": spec.rope.theta,
        "tie_word_embeddings": spec.dims.tie_word_embeddings,
        "quantization": { "bits": 4, "group_size": gs, "mode": "affine" }
    });
    write_safetensors_dir(dir, Some(cfg), &entries);
    SynthModelWeights { embed: embed_raw, final_norm: final_norm_raw, lm_head, layers }
}

#[test]
fn inspect_collapses_layers_compactly() {
    let dir = TempDir::new("inspect-40");
    let mut entries = Vec::new();
    let (h, inter, nq, nkv, hd, vocab, gs) = (64, 128, 4, 2, 16, 128, 32);
    entries.push(TensorEntry {
        name: "model.embed_tokens.weight".into(),
        dtype: "BF16",
        shape: vec![vocab, h],
        data: vec![0u8; vocab * h * 2],
    });
    entries.push(TensorEntry {
        name: "model.norm.weight".into(),
        dtype: "BF16",
        shape: vec![h],
        data: vec![0u8; h * 2],
    });
    push_dummy_affine(&mut entries, "lm_head", vocab, h, 8, gs);

    let mut quant_map = serde_json::Map::new();
    quant_map.insert("bits".into(), json!(4));
    quant_map.insert("group_size".into(), json!(gs));
    quant_map.insert("mode".into(), json!("affine"));

    for l in 0..40 {
        entries.push(TensorEntry {
            name: format!("model.layers.{l}.input_layernorm.weight"),
            dtype: "BF16",
            shape: vec![h],
            data: vec![0u8; h * 2],
        });
        entries.push(TensorEntry {
            name: format!("model.layers.{l}.post_attention_layernorm.weight"),
            dtype: "BF16",
            shape: vec![h],
            data: vec![0u8; h * 2],
        });
        for (proj, out_f, in_f) in [
            ("self_attn.q_proj", nq * hd, h),
            ("self_attn.k_proj", nkv * hd, h),
            ("self_attn.v_proj", nkv * hd, h),
            ("self_attn.o_proj", h, nq * hd),
            ("mlp.gate_proj", inter, h),
            ("mlp.up_proj", inter, h),
            ("mlp.down_proj", h, inter),
        ] {
            let full = format!("model.layers.{l}.{proj}");
            push_dummy_affine(&mut entries, &full, out_f, in_f, 4, gs);
            quant_map
                .insert(full, json!({ "bits": 4, "group_size": gs, "mode": "affine" }));
        }
    }

    let cfg = json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": 40,
        "hidden_size": h,
        "quantization": quant_map,
    });
    write_safetensors_dir(dir.path(), Some(cfg), &entries);

    let summary = summarize_checkpoint(dir.path()).expect("summarize");
    let text = summary.to_compact_text();
    let json = summary.to_compact_json().expect("json");
    assert_eq!(summary.total_tensors, 5 + 40 * (2 + 7 * 3));
    assert!(
        text.len() < 3072,
        "compact text too large ({} bytes):\n{text}",
        text.len()
    );
    assert!(
        json.len() < 3072,
        "compact json too large ({} bytes):\n{json}",
        json.len()
    );
    assert!(text.contains("layers=0..40"), "missing collapsed range:\n{text}");
    assert!(text.contains("4b/gs=32/affine"), "missing quant summary:\n{text}");
}

#[test]
fn validate_catches_unconsumed_and_shape_mismatch() {
    let dir = TempDir::new("validate");
    let mut spec = example_llama_spec();
    spec.dims.vocab_size = 128;
    spec.dims.hidden_size = 128;
    spec.dims.intermediate_size = 256;
    spec.dims.num_attention_heads = 4;
    spec.dims.num_key_value_heads = 2;
    spec.dims.head_dim = 32;
    if let Some(ops) = spec.layer_templates.get_mut("dense") {
        for op in ops.iter_mut() {
            match op {
                GraphOp::Linear { weight, out_features, in_features, .. } => {
                    if weight.ends_with("q_proj") {
                        *out_features = 128;
                        *in_features = 128;
                    } else if weight.ends_with("k_proj") || weight.ends_with("v_proj") {
                        *out_features = 64;
                        *in_features = 128;
                    } else if weight.ends_with("o_proj") {
                        *out_features = 128;
                        *in_features = 128;
                    } else if weight.ends_with("gate_proj")
                        || weight.ends_with("up_proj")
                    {
                        *out_features = 256;
                        *in_features = 128;
                    } else if weight.ends_with("down_proj") {
                        *out_features = 128;
                        *in_features = 256;
                    }
                }
                GraphOp::Rope { head_dim, .. }
                | GraphOp::GqaAttention { head_dim, .. } => {
                    *head_dim = 32;
                }
                _ => {}
            }
        }
    }

    build_synthetic_llama_dir(dir.path(), &spec, 4, 4, 4, 4, 4);
    // Append an unconsumed tensor to the checkpoint.
    let mut extra_entries = Vec::new();
    let ckpt_orig = Checkpoint::open(dir.path()).expect("open");
    for name in ckpt_orig.names() {
        let m = ckpt_orig.meta(name).expect("meta");
        let dtype = match m.dtype {
            crate::safetensors::SafetensorsDType::BF16 => "BF16",
            crate::safetensors::SafetensorsDType::U32 => "U32",
            _ => "BF16",
        };
        extra_entries.push(TensorEntry {
            name: name.to_string(),
            dtype,
            shape: m.shape.clone(),
            data: ckpt_orig.read(name).expect("read"),
        });
    }
    push_bf16(&mut extra_entries, "model.extra_rogue.weight", vec![16], &[0.0; 16]);
    write_safetensors_dir(dir.path(), None, &extra_entries);

    // Corrupt q_proj out_features to trigger shape mismatch + SSA mismatch.
    let mut bad = spec.clone();
    if let Some(ops) = bad.layer_templates.get_mut("dense") {
        for op in ops.iter_mut() {
            if let GraphOp::Linear { weight, out_features, .. } = op
                && weight.ends_with("q_proj")
            {
                *out_features = 64;
            }
        }
    }

    let ckpt = Checkpoint::open(dir.path()).expect("open");
    let report = validate_spec(&bad, &ckpt).expect_err("must fail validation");
    let prompt = report.to_repair_prompt();
    assert!(
        prompt.contains("model.extra_rogue.weight"),
        "expected unconsumed tensor diagnostic:\n{prompt}"
    );
    assert!(
        prompt.contains("q_proj.weight") && prompt.contains("shape"),
        "expected shape mismatch diagnostic:\n{prompt}"
    );
}

#[test]
fn optimize_fuses_qkv_and_gate_up() {
    let dir_same = TempDir::new("opt-same");
    let dir_mixed = TempDir::new("opt-mixed");
    let mut spec = example_llama_spec();
    spec.dims.vocab_size = 128;
    spec.dims.hidden_size = 128;
    spec.dims.intermediate_size = 256;
    spec.dims.num_attention_heads = 4;
    spec.dims.num_key_value_heads = 2;
    spec.dims.head_dim = 32;
    if let Some(ops) = spec.layer_templates.get_mut("dense") {
        for op in ops.iter_mut() {
            match op {
                GraphOp::Linear { weight, out_features, in_features, .. } => {
                    if weight.ends_with("q_proj") || weight.ends_with("o_proj") {
                        *out_features = 128;
                        *in_features = 128;
                    } else if weight.ends_with("k_proj") || weight.ends_with("v_proj") {
                        *out_features = 64;
                        *in_features = 128;
                    } else if weight.ends_with("gate_proj")
                        || weight.ends_with("up_proj")
                    {
                        *out_features = 256;
                        *in_features = 128;
                    } else if weight.ends_with("down_proj") {
                        *out_features = 128;
                        *in_features = 256;
                    }
                }
                GraphOp::Rope { head_dim, .. }
                | GraphOp::GqaAttention { head_dim, .. } => {
                    *head_dim = 32;
                }
                _ => {}
            }
        }
    }

    // Matching bit-widths: q/k/v (4b) fuse into 1 group (2 saved), gate/up (4b) fuse into 1 group (1 saved).
    build_synthetic_llama_dir(dir_same.path(), &spec, 4, 4, 4, 4, 4);
    let ckpt_same = Checkpoint::open(dir_same.path()).expect("open");
    let (opt_same, rep_same) = optimize_spec_with_report(&spec, &ckpt_same);
    assert_eq!(rep_same.fused_groups, 2, "{:?}", rep_same.descriptions);
    assert_eq!(rep_same.dispatches_saved_per_layer, 3);
    let fused_count = opt_same.layer_templates["dense"]
        .iter()
        .filter(|op| matches!(op, GraphOp::FusedLinear { .. }))
        .count();
    assert_eq!(fused_count, 2);

    // Mismatched bit-widths: q=4b, k=8b, v=4b and gate=4b, up=8b -> ZERO fusions!
    build_synthetic_llama_dir(dir_mixed.path(), &spec, 4, 8, 4, 4, 8);
    let ckpt_mixed = Checkpoint::open(dir_mixed.path()).expect("open");
    let (opt_mixed, rep_mixed) = optimize_spec_with_report(&spec, &ckpt_mixed);
    assert_eq!(rep_mixed.fused_groups, 0, "must not fuse mismatched bit-widths");
    assert_eq!(rep_mixed.dispatches_saved_per_layer, 0);
    assert_eq!(opt_mixed, spec);
}

struct MockSynth {
    round: usize,
    bad_reply: String,
    good_reply: String,
    saw_repair_prompt: bool,
}

impl GraphSynthesizer for MockSynth {
    fn generate(&mut self, messages: &[ChatMsg]) -> Result<String, anyhow::Error> {
        self.round += 1;
        if self.round == 1 {
            Ok(self.bad_reply.clone())
        } else {
            self.saw_repair_prompt = messages.last().is_some_and(|m| {
                m.role == "user"
                    && m.content.contains("failed strict static validation")
            });
            Ok(self.good_reply.clone())
        }
    }
}

#[test]
fn auto_wire_self_repairs_broken_draft() {
    let dir = TempDir::new("auto-wire");
    let mut spec = example_llama_spec();
    spec.dims.vocab_size = 128;
    spec.dims.hidden_size = 128;
    spec.dims.intermediate_size = 256;
    spec.dims.num_attention_heads = 4;
    spec.dims.num_key_value_heads = 2;
    spec.dims.head_dim = 32;
    if let Some(ops) = spec.layer_templates.get_mut("dense") {
        for op in ops.iter_mut() {
            match op {
                GraphOp::Linear { weight, out_features, in_features, .. } => {
                    if weight.ends_with("q_proj") || weight.ends_with("o_proj") {
                        *out_features = 128;
                        *in_features = 128;
                    } else if weight.ends_with("k_proj") || weight.ends_with("v_proj") {
                        *out_features = 64;
                        *in_features = 128;
                    } else if weight.ends_with("gate_proj")
                        || weight.ends_with("up_proj")
                    {
                        *out_features = 256;
                        *in_features = 128;
                    } else if weight.ends_with("down_proj") {
                        *out_features = 128;
                        *in_features = 256;
                    }
                }
                GraphOp::Rope { head_dim, .. }
                | GraphOp::GqaAttention { head_dim, .. } => {
                    *head_dim = 32;
                }
                _ => {}
            }
        }
    }
    build_synthetic_llama_dir(dir.path(), &spec, 4, 4, 4, 4, 4);

    let mut bad = spec.clone();
    bad.embeddings.final_norm = "model.nonexistent_norm.weight".into();
    if let Some(ops) = bad.layer_templates.get_mut("dense") {
        for op in ops.iter_mut() {
            if let GraphOp::Linear { weight, out_features, .. } = op
                && weight.ends_with("v_proj")
            {
                *out_features = 32;
            }
        }
    }

    let mut synth = MockSynth {
        round: 0,
        bad_reply: format!(
            "```json\n{}\n```",
            serde_json::to_string(&bad).expect("bad")
        ),
        good_reply: format!(
            "```json\n{}\n```",
            serde_json::to_string(&spec).expect("good")
        ),
        saw_repair_prompt: false,
    };

    let outcome = auto_wire(dir.path(), &mut synth, 3).expect("auto_wire");
    assert_eq!(outcome.rounds_used, 2);
    assert!(synth.saw_repair_prompt, "round 2 must receive ValidationReport prompt");
    assert!(outcome.output_path.exists(), "lily-graph.json must be written");
    assert_eq!(outcome.optimization.fused_groups, 2);

    let saved: ModelGraphSpec =
        serde_json::from_str(&fs::read_to_string(&outcome.output_path).expect("read"))
            .expect("parse saved graph");
    assert_eq!(saved, outcome.optimized_spec);
}

fn cpu_rmsnorm_rows(x: &[f32], w: &[f32], h: usize, eps: f32) -> Vec<f32> {
    let m = x.len() / h;
    let mut out = vec![0.0f32; x.len()];
    for r in 0..m {
        let row = &x[r * h..(r + 1) * h];
        let ss: f32 = row.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / h as f32 + eps).sqrt();
        for c in 0..h {
            out[r * h + c] = row[c] * inv * w[c];
        }
    }
    out
}

fn cpu_matmul_nt(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f32;
            for i in 0..k {
                acc += x[r * k + i] * w[c * k + i];
            }
            out[r * n + c] = acc;
        }
    }
    out
}

fn cpu_rope_neox(x: &mut [f32], heads: usize, hd: usize, base_pos: usize, theta: f32) {
    let stride = heads * hd;
    let m = x.len() / stride;
    let half = hd / 2;
    for r in 0..m {
        let pos = (base_pos + r) as f32;
        for h in 0..heads {
            let base = r * stride + h * hd;
            for i in 0..half {
                let freq = pos / theta.powf((2 * i) as f32 / hd as f32);
                let (sin, cos) = freq.sin_cos();
                let x0 = x[base + i];
                let x1 = x[base + half + i];
                x[base + i] = x0 * cos - x1 * sin;
                x[base + half + i] = x0 * sin + x1 * cos;
            }
        }
    }
}

/// Computes elementwise `input * sigmoid(gate)` (matching `sigmoid_mul_bf16`).
fn cpu_sigmoid_mul(input: &[f32], gate: &[f32]) -> Vec<f32> {
    assert_eq!(input.len(), gate.len());
    input.iter().zip(gate).map(|(&x, &g)| x / (1.0 + (-g).exp())).collect()
}

fn cpu_add_bias_rows(x: &mut [f32], bias: &[f32], width: usize) {
    assert_eq!(bias.len(), width);
    for row in x.chunks_exact_mut(width) {
        for (v, &b) in row.iter_mut().zip(bias) {
            *v += b;
        }
    }
}

fn cpu_split_q_gate(
    qg: &[f32],
    m: usize,
    nq: usize,
    hd: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut q = vec![0.0f32; m * nq * hd];
    let mut gate = vec![0.0f32; m * nq * hd];
    for h in 0..m * nq {
        let src = &qg[h * 2 * hd..(h + 1) * 2 * hd];
        q[h * hd..(h + 1) * hd].copy_from_slice(&src[..hd]);
        gate[h * hd..(h + 1) * hd].copy_from_slice(&src[hd..]);
    }
    (q, gate)
}

struct CpuRefModel<'a> {
    spec: &'a ModelGraphSpec,
    w: &'a SynthModelWeights,
    k_cache: Vec<Vec<Vec<f32>>>,
    v_cache: Vec<Vec<Vec<f32>>>,
}

impl<'a> CpuRefModel<'a> {
    fn new(spec: &'a ModelGraphSpec, w: &'a SynthModelWeights) -> Self {
        let nl = spec.dims.num_layers;
        Self { spec, w, k_cache: vec![Vec::new(); nl], v_cache: vec![Vec::new(); nl] }
    }

    fn forward(&mut self, tokens: &[u32]) -> Vec<f32> {
        let m = tokens.len();
        let h = self.spec.dims.hidden_size;
        let inter = self.spec.dims.intermediate_size;
        let nq = self.spec.dims.num_attention_heads;
        let nkv = self.spec.dims.num_key_value_heads;
        let hd = self.spec.dims.head_dim;
        let group = nq / nkv;
        let default_scale = 1.0 / (hd as f32).sqrt();
        let eps = self.spec.dims.rms_norm_eps;
        let theta = self.spec.rope.theta;
        let base_pos = self.k_cache[0].len();

        let mut x = vec![0.0f32; m * h];
        for (r, &tok) in tokens.iter().enumerate() {
            let t = tok as usize;
            x[r * h..(r + 1) * h].copy_from_slice(&self.w.embed[t * h..(t + 1) * h]);
        }

        for l in 0..self.spec.dims.num_layers {
            let tpl_name = &self.spec.layer_schedule[l];
            let ops = &self.spec.layer_templates[tpl_name];
            let has_split_q_gate =
                ops.iter().any(|op| matches!(op, GraphOp::SplitQGate { .. }));
            let has_attn_gate = ops
                .iter()
                .any(|op| matches!(op, GraphOp::GqaAttention { gate: Some(_), .. }));
            let (scale, sliding_window, logit_softcap) = ops
                .iter()
                .find_map(|op| match op {
                    GraphOp::GqaAttention {
                        scale,
                        sliding_window,
                        logit_softcap,
                        ..
                    } => Some((
                        scale.unwrap_or(default_scale),
                        *sliding_window,
                        *logit_softcap,
                    )),
                    _ => None,
                })
                .unwrap_or((default_scale, None, None));
            let qk_norm = ops.iter().find_map(|op| match op {
                GraphOp::QkNorm { eps, zero_centered, .. } => {
                    Some((*eps, *zero_centered))
                }
                _ => None,
            });
            let sigmoid_mul_op = ops.iter().find_map(|op| match op {
                GraphOp::SigmoidMul { input, gate, .. } => {
                    Some((input.as_str(), gate.as_str()))
                }
                _ => None,
            });

            let lw = &self.w.layers[l];
            let norm1 = cpu_rmsnorm_rows(&x, &lw.in_norm, h, eps);
            let (mut q, q_gate) = if has_split_q_gate {
                let mut qg = cpu_matmul_nt(&norm1, &lw.q, m, 2 * nq * hd, h);
                if let Some(qb) = &lw.q_bias {
                    cpu_add_bias_rows(&mut qg, qb, 2 * nq * hd);
                }
                let (q, gate) = cpu_split_q_gate(&qg, m, nq, hd);
                (q, Some(gate))
            } else {
                let mut q = cpu_matmul_nt(&norm1, &lw.q, m, nq * hd, h);
                if let Some(qb) = &lw.q_bias {
                    cpu_add_bias_rows(&mut q, qb, nq * hd);
                }
                (q, None)
            };
            let mut k = cpu_matmul_nt(&norm1, &lw.k, m, nkv * hd, h);
            let v = cpu_matmul_nt(&norm1, &lw.v, m, nkv * hd, h);

            if let Some((qk_eps, zero_centered)) = qk_norm {
                let qw_src = lw.q_norm.as_deref().expect("missing q_norm weights");
                let kw_src = lw.k_norm.as_deref().expect("missing k_norm weights");
                let bias = if zero_centered { 1.0 } else { 0.0 };
                let qw: Vec<f32> = qw_src.iter().map(|&v| v + bias).collect();
                let kw: Vec<f32> = kw_src.iter().map(|&v| v + bias).collect();
                q = cpu_rmsnorm_rows(&q, &qw, hd, qk_eps);
                k = cpu_rmsnorm_rows(&k, &kw, hd, qk_eps);
            }

            cpu_rope_neox(&mut q, nq, hd, base_pos, theta);
            cpu_rope_neox(&mut k, nkv, hd, base_pos, theta);

            for r in 0..m {
                self.k_cache[l].push(k[r * nkv * hd..(r + 1) * nkv * hd].to_vec());
                self.v_cache[l].push(v[r * nkv * hd..(r + 1) * nkv * hd].to_vec());
            }

            let mut attn = vec![0.0f32; m * nq * hd];
            for r in 0..m {
                let end = base_pos + r + 1;
                let start = match sliding_window {
                    Some(w) if w > 0 => end.saturating_sub(w),
                    _ => 0,
                };
                for qh in 0..nq {
                    let kvh_i = qh / group;
                    let qv = &q[(r * nq + qh) * hd..(r * nq + qh + 1) * hd];
                    let mut scores = vec![0.0f32; end - start];
                    let mut max_s = f32::NEG_INFINITY;
                    for p in start..end {
                        let kv_row = &self.k_cache[l][p][kvh_i * hd..(kvh_i + 1) * hd];
                        let mut s: f32 =
                            qv.iter().zip(kv_row).map(|(a, b)| a * b).sum::<f32>()
                                * scale;
                        if let Some(cap) = logit_softcap
                            && cap > 0.0
                        {
                            s = cap * (s / cap).clamp(-20.0, 20.0).tanh();
                        }
                        scores[p - start] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum += *s;
                    }
                    for d in 0..hd {
                        let mut acc = 0.0f32;
                        for p in start..end {
                            acc += (scores[p - start] / sum)
                                * self.v_cache[l][p][kvh_i * hd + d];
                        }
                        attn[(r * nq + qh) * hd + d] = acc;
                    }
                }
            }

            if has_attn_gate {
                let g = q_gate.as_deref().expect("GqaAttention gate requires q_gate");
                attn = cpu_sigmoid_mul(&attn, g);
            }

            let o = cpu_matmul_nt(&attn, &lw.o, m, h, nq * hd);
            for i in 0..x.len() {
                x[i] += o[i];
            }

            let norm2 = cpu_rmsnorm_rows(&x, &lw.post_norm, h, eps);
            let mut gate = cpu_matmul_nt(&norm2, &lw.gate, m, inter, h);
            if let Some(gb) = &lw.gate_bias {
                cpu_add_bias_rows(&mut gate, gb, inter);
            }
            let up = cpu_matmul_nt(&norm2, &lw.up, m, inter, h);
            let act: Vec<f32> = if let Some((inp_name, gate_name)) = sigmoid_mul_op {
                match (inp_name, gate_name) {
                    ("up", "gate") => cpu_sigmoid_mul(&up, &gate),
                    ("gate", "up") => cpu_sigmoid_mul(&gate, &up),
                    other => panic!("unexpected SigmoidMul operands: {other:?}"),
                }
            } else {
                gate.iter()
                    .zip(&up)
                    .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                    .collect()
            };
            let mlp = cpu_matmul_nt(&act, &lw.down, m, h, inter);
            for i in 0..x.len() {
                x[i] += mlp[i];
            }
        }

        let last = &x[(m - 1) * h..m * h];
        let normed = cpu_rmsnorm_rows(last, &self.w.final_norm, h, eps);
        cpu_matmul_nt(&normed, &self.w.lm_head, 1, self.spec.dims.vocab_size, h)
    }
}

#[test]
fn graph_runner_matches_cpu_reference() {
    let dir = TempDir::new("gpu-parity");
    let mut spec = example_llama_spec();
    spec.dims.vocab_size = 128;
    spec.dims.hidden_size = 256;
    spec.dims.intermediate_size = 512;
    spec.dims.num_attention_heads = 4;
    spec.dims.num_key_value_heads = 2;
    spec.dims.head_dim = 64;
    spec.dims.max_position_embeddings = 64;

    // Mix 4-bit (q/k/v/o/down) and 8-bit (gate/up/lm_head) affine weights.
    let weights = build_synthetic_llama_dir(dir.path(), &spec, 4, 4, 4, 8, 8);

    let mut synth = MockSynth {
        round: 0,
        bad_reply: serde_json::to_string(&spec).expect("json"),
        good_reply: serde_json::to_string(&spec).expect("json"),
        saw_repair_prompt: false,
    };
    let outcome = auto_wire(dir.path(), &mut synth, 2).expect("auto_wire");
    assert_eq!(outcome.rounds_used, 1);
    assert_eq!(outcome.optimization.fused_groups, 2);

    let ctx = runner_context();
    let mut runner = GraphRunner::load(ctx, dir.path(), &outcome.optimized_spec)
        .expect("load runner");
    let mut cpu = CpuRefModel::new(&spec, &weights);

    let prompt = [3u32, 17, 42, 7];
    let gpu_prefill = runner.prefill(&prompt).expect("gpu prefill");
    let cpu_prefill = cpu.forward(&prompt);
    assert_logits_close("prefill", &gpu_prefill, &cpu_prefill);

    for (step, &tok) in [11u32, 23, 5, 19].iter().enumerate() {
        let gpu_step = runner.decode_step(tok).expect("gpu decode");
        let cpu_step = cpu.forward(&[tok]);
        assert_logits_close(&format!("decode[{step}]"), &gpu_step, &cpu_step);
    }

    let smoke = runner.smoke_test(&prompt).expect("smoke");
    assert!(smoke.all_finite);
    assert_eq!(smoke.top5.len(), 5);
}

fn assert_logits_close(label: &str, gpu: &[f32], cpu: &[f32]) {
    assert_eq!(gpu.len(), cpu.len());
    let mut max_abs = 0.0f32;
    let mut dot = 0.0f64;
    let mut ng = 0.0f64;
    let mut nc = 0.0f64;
    for (&g, &c) in gpu.iter().zip(cpu.iter()) {
        assert!(g.is_finite() && c.is_finite(), "{label}: non-finite logit");
        max_abs = max_abs.max((g - c).abs());
        dot += (g as f64) * (c as f64);
        ng += (g as f64) * (g as f64);
        nc += (c as f64) * (c as f64);
    }
    let cos = dot / (ng.sqrt() * nc.sqrt()).max(1e-12);
    let max_mag = cpu.iter().fold(1.0f32, |acc, &v| acc.max(v.abs()));
    let rel_max = max_abs / max_mag;
    let gpu_arg =
        gpu.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i);
    let cpu_arg =
        cpu.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i);
    assert!(
        cos > 0.999 && rel_max < 0.03 && gpu_arg == cpu_arg,
        "{label}: parity mismatch cos={cos:.6} max_abs={max_abs:.6} rel_max={rel_max:.4} argmax={gpu_arg:?}/{cpu_arg:?}"
    );
}

#[test]
fn checkpoint_model_type_routes_builtin_and_graph_ir() {
    let mut spec = example_llama_spec();
    spec.dims.eos_token_ids = vec![2, 9];
    spec.dims.max_position_embeddings = 128;
    let spec_json = serde_json::to_vec_pretty(&spec).expect("spec json");

    // 1. Unknown model_type needs --auto-wire until lily-graph.json is present.
    let unknown_dir = TempDir::new("detect-unknown");
    fs::write(
        unknown_dir.path().join("config.json"),
        serde_json::to_vec(&json!({ "model_type": "custom_unseen_mlx" })).expect("cfg"),
    )
    .expect("write config");
    assert!(crate::registry::needs_auto_wire(unknown_dir.path()));
    fs::write(unknown_dir.path().join("lily-graph.json"), &spec_json)
        .expect("write graph");
    assert!(!crate::registry::needs_auto_wire(unknown_dir.path()));
    assert_eq!(
        crate::registry::checkpoint_model_type(unknown_dir.path()).expect("type"),
        crate::graph_ir::ARCH
    );

    // 2. Built-in directory model_type (qwen4_exp) routes directly to graph_ir
    //    with or without lily-graph.json.
    let builtin_dir = TempDir::new("detect-builtin");
    fs::write(
        builtin_dir.path().join("config.json"),
        serde_json::to_vec(&json!({ "model_type": "qwen4_exp" })).expect("cfg"),
    )
    .expect("write config");
    assert!(!crate::registry::needs_auto_wire(builtin_dir.path()));
    assert_eq!(
        crate::registry::checkpoint_model_type(builtin_dir.path()).expect("builtin"),
        crate::graph_ir::ARCH
    );
    fs::write(builtin_dir.path().join("lily-graph.json"), &spec_json)
        .expect("write graph");
    assert!(!crate::registry::needs_auto_wire(builtin_dir.path()));
    assert_eq!(
        crate::registry::checkpoint_model_type(builtin_dir.path()).expect("graph"),
        crate::graph_ir::ARCH
    );

    // 3. Directories declaring an oMLX model_type without MLX weights still
    //    require --auto-wire until lily-graph.json is present.
    for mt in ["qwen3_5", "gemma4"] {
        let dir = TempDir::new(&format!("detect-omlx-no-weights-{mt}"));
        fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&json!({ "model_type": mt })).expect("cfg"),
        )
        .expect("write config");
        assert!(crate::registry::needs_auto_wire(dir.path()));
        fs::write(dir.path().join("lily-graph.json"), &spec_json).expect("write graph");
        assert!(!crate::registry::needs_auto_wire(dir.path()));
        assert_eq!(
            crate::registry::checkpoint_model_type(dir.path()).expect("graph_ir"),
            crate::graph_ir::ARCH
        );
    }

    // 4. Directory with a GGUF-only model_type (e.g. muse-glimmer) needs
    //    --auto-wire until lily-graph.json is present.
    let gguf_only_dir = TempDir::new("detect-gguf-only");
    fs::write(
        gguf_only_dir.path().join("config.json"),
        serde_json::to_vec(&json!({ "model_type": "muse-glimmer" })).expect("cfg"),
    )
    .expect("write config");
    assert!(crate::registry::needs_auto_wire(gguf_only_dir.path()));
    fs::write(gguf_only_dir.path().join("lily-graph.json"), &spec_json)
        .expect("write graph");
    assert!(!crate::registry::needs_auto_wire(gguf_only_dir.path()));
    assert_eq!(
        crate::registry::checkpoint_model_type(gguf_only_dir.path())
            .expect("gguf-only dir"),
        crate::graph_ir::ARCH
    );

    // 5. Embedding checkpoints keep their own model_type and never need --auto-wire.
    for emb in [crate::embeddinggemma2::config::ARCH, crate::mistral_embed::MODEL_TYPE]
    {
        let dir = TempDir::new(&format!("detect-embed-{emb}"));
        fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&json!({ "model_type": emb })).expect("cfg"),
        )
        .expect("write config");
        assert!(!crate::registry::needs_auto_wire(dir.path()));
        assert_eq!(
            crate::registry::checkpoint_model_type(dir.path()).expect("embed"),
            emb
        );
    }

    // 6. Directory with lily-graph.json and no config.json -> graph_ir.
    let bare_dir = TempDir::new("detect-bare");
    fs::write(bare_dir.path().join("lily-graph.json"), &spec_json)
        .expect("write graph");
    assert_eq!(
        crate::registry::checkpoint_model_type(bare_dir.path()).expect("bare"),
        crate::graph_ir::ARCH
    );
}

#[test]
fn graph_model_routes_direct_backends_and_preserves_pre_branch_spec_json() {
    // 1. glm5_next, deepseek_v4, qwen4_exp, and qwen4_moe directories route
    //    directly to graph_ir without needing lily-graph.json.
    for mt in ["glm5_next", "deepseek_v4", "qwen4_exp", "qwen4_moe"] {
        let dir = TempDir::new(&format!("detect-direct-{mt}"));
        fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&json!({ "model_type": mt })).expect("cfg"),
        )
        .expect("write config");
        assert!(!crate::registry::needs_auto_wire(dir.path()));
        assert_eq!(
            crate::registry::checkpoint_model_type(dir.path()).expect("graph_ir"),
            crate::graph_ir::ARCH
        );
    }

    // 2. Mistral 5 directory (params.json + tekken.json) routes directly to
    //    graph_ir on Linux.
    #[cfg(target_os = "linux")]
    {
        let dir = TempDir::new("detect-direct-mistral5");
        let params = json!({
            "dim": 3072,
            "n_layers": 72,
            "head_dim": 256,
            "n_heads": 16,
            "n_kv_heads": 1,
            "hidden_dim": 12288,
            "vocab_size": crate::mistral5::VOCAB,
            "max_position_embeddings": crate::mistral5::CONTEXT,
            "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
            "norm_eps": 1e-5,
            "nope": "nope",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "moe": {
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "routed_scale": 3.16,
                "expert_hidden_dim": 4096,
                "expert_latent_dim": 768,
                "num_shared_experts": 1,
                "shortcut_moe_pos1": true,
                "expert_latent_rms_norm": true,
                "router_bias_space": "score",
                "renorm_strategy": "NORMALIZED_SIGMOID"
            },
            "gdp": {
                "n_qk_heads": 24,
                "n_v_heads": 24,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "num_householder": 3,
                "output_gate": "mamba2",
                "decay": { "activation": "softplus", "lower_bound": null }
            },
            "residual": {
                "wide_residual": {
                    "num_residuals": 3,
                    "retention": { "max_forget": 0.1 }
                }
            },
            "dsa": {
                "topk": 2048,
                "n_heads": 4,
                "head_dim": 128,
                "norm_eps": 1e-6,
                "rope_head_dim": 0
            },
            "converted": { "PackMxfp4RoutedExperts": true }
        });
        fs::write(
            dir.path().join("params.json"),
            serde_json::to_vec(&params).expect("params"),
        )
        .expect("write params");
        fs::write(dir.path().join("tekken.json"), b"{}").expect("write tekken");
        assert!(!crate::registry::needs_auto_wire(dir.path()));
        assert_eq!(
            crate::registry::checkpoint_model_type(dir.path())
                .expect("graph_ir mistral5"),
            crate::graph_ir::ARCH
        );
    }

    // 3. A pre-branch lily-graph.json without the new optional fields deserializes
    //    cleanly and re-serializes without emitting them (preserving spec_hash).
    let pre_branch = json!({
        "schema_version": 1,
        "name": "legacy-moe",
        "arch_family": "qwen_moe",
        "dims": {
            "vocab_size": 1024,
            "hidden_size": 256,
            "num_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "intermediate_size": 128,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 2048,
            "eos_token_ids": [151645],
            "tie_word_embeddings": true
        },
        "rope": {
            "theta": 1_000_000.0,
            "partial_rotary_factor": 1.0,
            "traditional": false
        },
        "embeddings": {
            "embed_tokens": "model.embed_tokens",
            "final_norm": "model.norm.weight",
            "final_norm_zero_centered": false,
            "lm_head": null,
            "logit_scale": null,
            "logit_softcap": null
        },
        "skip_prefixes": [],
        "layer_templates": {
            "moe": [
                {
                    "op": "qk_norm",
                    "q": "q",
                    "k": "k",
                    "q_weight": "q_norm.weight",
                    "k_weight": "k_norm.weight",
                    "head_dim": 64,
                    "num_q_heads": 4,
                    "num_kv_heads": 2,
                    "eps": 1e-6,
                    "zero_centered": false
                },
                {
                    "op": "rope",
                    "q": "q",
                    "k": "k",
                    "head_dim": 64,
                    "num_q_heads": 4,
                    "num_kv_heads": 2,
                    "partial_rotary_factor": 1.0
                },
                {
                    "op": "scale",
                    "input": "x",
                    "output": "x",
                    "factor": 1.0
                },
                {
                    "op": "moe_block",
                    "input": "x",
                    "output": "x",
                    "router_weight": "gate",
                    "gate_weight": "gate_proj",
                    "up_weight": "up_proj",
                    "down_weight": "down_proj",
                    "num_experts": 8,
                    "top_k": 2,
                    "intermediate_size": 128,
                    "norm_topk_prob": true,
                    "shared_gate_weight": null,
                    "shared_up_weight": null,
                    "shared_down_weight": null,
                    "shared_expert_gate": null
                }
            ]
        },
        "layer_schedule": ["moe"]
    });
    let spec: ModelGraphSpec =
        serde_json::from_value(pre_branch.clone()).expect("deserialize legacy spec");
    let reserialized = serde_json::to_value(&spec).expect("reserialize legacy spec");
    let emb = reserialized["embeddings"].as_object().expect("embeddings");
    assert!(!emb.contains_key("embed_scale"));
    assert!(!emb.contains_key("embed_norm_eps"));
    assert_eq!(
        emb.keys().collect::<std::collections::BTreeSet<_>>(),
        pre_branch["embeddings"]
            .as_object()
            .expect("legacy embeddings")
            .keys()
            .collect::<std::collections::BTreeSet<_>>(),
    );
    let ops = reserialized["layer_templates"]["moe"].as_array().expect("ops");
    let legacy_ops =
        pre_branch["layer_templates"]["moe"].as_array().expect("legacy ops");
    assert_eq!(ops.len(), legacy_ops.len());
    for (op, legacy_op) in ops.iter().zip(legacy_ops.iter()) {
        assert_eq!(
            op.as_object()
                .expect("op")
                .keys()
                .collect::<std::collections::BTreeSet<_>>(),
            legacy_op
                .as_object()
                .expect("legacy op")
                .keys()
                .collect::<std::collections::BTreeSet<_>>(),
        );
    }
    let qk = ops[0].as_object().expect("qk_norm");
    assert!(!qk.contains_key("v"));
    let rope = ops[1].as_object().expect("rope");
    assert!(!rope.contains_key("theta"));
    assert!(!rope.contains_key("freqs_weight"));
    let scale = ops[2].as_object().expect("scale");
    assert!(!scale.contains_key("weight"));
    let moe = ops[3].as_object().expect("moe_block");
    assert!(!moe.contains_key("gate_up_weight"));
    assert!(!moe.contains_key("gelu"));
    assert!(!moe.contains_key("router_scale_weight"));
    assert!(!moe.contains_key("expert_scale_weight"));
    assert_eq!(spec.embeddings.embed_scale, None);
    assert_eq!(spec.embeddings.embed_norm_eps, None);
    let roundtrip: ModelGraphSpec =
        serde_json::from_value(reserialized).expect("roundtrip legacy spec");
    assert_eq!(roundtrip, spec);
}

#[test]
fn graph_model_serves_synthetic_mlx_checkpoint() {
    use crate::engine::{
        Capabilities, DecodeStateApi, Draw, LanguageModel, LoadOptions, MemoryPolicy,
        Prefill, Scheduling, ScratchApi, SnapshotApi, Speculation,
    };
    use crate::kernels::sample::SamplingParams;

    let dir = TempDir::new("graph-model");
    let mut spec = example_llama_spec();
    spec.dims.vocab_size = 128;
    spec.dims.hidden_size = 256;
    spec.dims.intermediate_size = 512;
    spec.dims.num_attention_heads = 4;
    spec.dims.num_key_value_heads = 2;
    spec.dims.head_dim = 64;
    spec.dims.max_position_embeddings = 128;
    spec.dims.eos_token_ids = vec![2, 15];

    let weights = build_synthetic_llama_dir(dir.path(), &spec, 4, 4, 4, 8, 8);
    // Overwrite config.json with an unseen model_type so auto-detection picks graph_ir.
    fs::write(
        dir.path().join("config.json"),
        serde_json::to_vec_pretty(&json!({
            "model_type": "custom_mlx_graph_test",
            "eos_token_id": [2, 15],
        }))
        .expect("cfg"),
    )
    .expect("write config");
    fs::write(
        dir.path().join("lily-graph.json"),
        serde_json::to_vec_pretty(&spec).expect("spec"),
    )
    .expect("write lily-graph.json");

    assert_eq!(
        crate::registry::checkpoint_model_type(dir.path()).expect("detect"),
        crate::graph_ir::ARCH
    );

    let ctx = crate::metal::MetalContext::new().expect("gpu ctx");
    let model =
        GraphModel::load_locked(&ctx, dir.path(), &LoadOptions::default(), || Ok(()))
            .expect("GraphModel::load_locked");
    assert_eq!(model.vocab_size(), 128);
    assert_eq!(model.eos_token_ids(), vec![2, 15]);
    assert_eq!(model.max_position_embeddings(), 128);

    let caps = Capabilities::of(&model, 64, 0);
    assert_eq!(caps.model, crate::graph_ir::ARCH);
    assert!(caps.disk);
    assert_eq!(caps.draft_tokens, 0);
    assert_eq!(caps.gpu_rows, crate::graph_ir::runner::MAX_BATCH_ROWS);
    assert!(!model.uses_adaptive_decode());
    assert!(model.supports_rows_parking());
    assert!(!model.supports_speculation_turns());
    assert!(!model.has_neural_batch_drafter());
    assert!(!model.verifies_plain_steps());
    assert!(!model.can_trim_drafts(1));
    assert!(model.supports_sampled_copy());
    assert_eq!(model.session_bytes(usize::MAX, 0), Some(u64::MAX));
    assert_eq!(model.rotation_reserve(usize::MAX, 0), None);
    assert_eq!(model.default_mtp_drafts(&ctx), 2);

    let mut state = model.new_state(&ctx, 16).expect("new_state");
    assert_eq!(
        model.session_bytes(16, 0),
        Some(state.bytes() as u64),
        "session_bytes must match allocated KV cache bytes"
    );
    let mut scratch = model.new_scratch_with_capacity(&ctx, 16).expect("new_scratch");
    let greedy = SamplingParams::greedy();

    // 1. Prefill chunk cancellation stops cleanly at chunk boundary (0 here).
    let prompt = [3u32, 17, 42, 7];
    let stopped = model
        .prefill_until(&ctx, &mut state, &mut scratch, &prompt, None, &|| true)
        .expect("prefill_until stopped");
    assert_eq!(stopped, 0);
    assert_eq!(state.pos(), 0);

    // 2. Full prefill with greedy draw matches CPU reference.
    scratch.begin_request();
    model
        .prefill(
            &ctx,
            &mut state,
            &mut scratch,
            &prompt,
            Some(Draw { params: &greedy, step: 0 }),
        )
        .expect("prefill");
    assert_eq!(state.pos(), prompt.len());
    let mut cpu = CpuRefModel::new(&spec, &weights);
    let cpu_prefill = cpu.forward(&prompt);
    let gpu_prefill = scratch.logits().to_f32().expect("prefill logits");
    assert_logits_close("graph_model_prefill", &gpu_prefill, &cpu_prefill);
    let first_tok =
        scratch.next_token().view(0, &[1]).expect("tok0").to_u32().expect("u32")[0];
    let expected_first = cpu_prefill
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("argmax")
        .0 as u32;
    assert_eq!(first_tok, expected_first);

    // 3. Snapshot + single decode step + truncate + re-decode must match bit-for-bit.
    let snap = state.snapshot(&ctx).expect("snapshot");
    assert_eq!(snap.pos(), prompt.len());
    assert_eq!(snap.bytes(), 0);

    crate::engine::submit_decode(
        &model,
        &ctx,
        &mut state,
        &scratch,
        0,
        first_tok,
        Draw { params: &greedy, step: 1 },
    )
    .expect("submit_decode")
    .wait()
    .expect("wait decode");
    assert_eq!(state.pos(), prompt.len() + 1);
    let cpu_step1 = cpu.forward(&[first_tok]);
    let gpu_step1 = scratch.logits().to_f32().expect("step1 logits");
    assert_logits_close("graph_model_decode1", &gpu_step1, &cpu_step1);

    // Decode one extra token, then truncate back to prompt.len() and verify exact replay.
    let tok2 =
        scratch.next_token().view(1, &[1]).expect("tok1").to_u32().expect("u32")[0];
    crate::engine::submit_decode(
        &model,
        &ctx,
        &mut state,
        &scratch,
        1,
        tok2,
        Draw { params: &greedy, step: 2 },
    )
    .expect("submit_decode 2")
    .wait()
    .expect("wait decode 2");
    assert_eq!(state.pos(), prompt.len() + 2);

    state.truncate(prompt.len());
    assert_eq!(state.pos(), prompt.len());
    // `encode_decode_step` reads `next_token[slot_in]` on the GPU, and the
    // second decode step overwrote slot 0. Re-stage `first_tok` for replay.
    scratch
        .next_token()
        .view(0, &[1])
        .expect("slot0")
        .write_bytes(bytemuck::bytes_of(&first_tok))
        .expect("restage first_tok");
    crate::engine::submit_decode(
        &model,
        &ctx,
        &mut state,
        &scratch,
        0,
        first_tok,
        Draw { params: &greedy, step: 1 },
    )
    .expect("submit_decode replay")
    .wait()
    .expect("wait replay");
    let gpu_replay = scratch.logits().to_f32().expect("replay logits");
    for (i, (&a, &b)) in gpu_step1.iter().zip(&gpu_replay).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "truncate replay logit {i}");
    }

    // 4. Growth and prefix fork keep state intact.
    state.restore(&ctx, &snap).expect("restore");
    let mut fork = model.new_state(&ctx, 2).expect("fork");
    fork.copy_prefix_from(&ctx, &state, prompt.len()).expect("copy_prefix_from");
    fork.restore(&ctx, &snap).expect("fork restore");
    assert_eq!(fork.pos(), prompt.len());
    fork.ensure_capacity(&ctx, prompt.len() + 1).expect("fork ensure_capacity");
    scratch
        .next_token()
        .view(0, &[1])
        .expect("slot0")
        .write_bytes(bytemuck::cast_slice(&[first_tok]))
        .expect("stage first_tok for fork");
    crate::engine::submit_decode(
        &model,
        &ctx,
        &mut fork,
        &scratch,
        0,
        first_tok,
        Draw { params: &greedy, step: 1 },
    )
    .expect("fork decode")
    .wait()
    .expect("wait fork");
    let gpu_fork = scratch.logits().to_f32().expect("fork logits");
    for (i, (&a, &b)) in gpu_step1.iter().zip(&gpu_fork).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "fork logit {i}");
    }
}

fn write_synthetic_gguf(
    dir: &Path,
    filename: &str,
    tensors: &[(&str, Vec<u64>, u32, Vec<u8>)],
) -> PathBuf {
    let path = dir.join(filename);
    let align = 32u64;
    let mut out = Vec::<u8>::new();
    // Header: magic "GGUF", version 3, tensor_count, metadata_kv_count = 0.
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());

    let mut offsets = Vec::with_capacity(tensors.len());
    let mut cur = 0u64;
    for (_, _, _, bytes) in tensors {
        let pad = (align - (cur % align)) % align;
        cur += pad;
        offsets.push(cur);
        cur += bytes.len() as u64;
    }

    for (i, (name, dims, ty_id, _)) in tensors.iter().enumerate() {
        out.extend_from_slice(&(name.len() as u64).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&ty_id.to_le_bytes());
        out.extend_from_slice(&offsets[i].to_le_bytes());
    }
    let pad = (align as usize - (out.len() % align as usize)) % align as usize;
    out.resize(out.len() + pad, 0);
    let data_start = out.len();
    for (i, (_, _, _, bytes)) in tensors.iter().enumerate() {
        let target = data_start + offsets[i] as usize;
        if out.len() < target {
            out.resize(target, 0);
        }
        out.extend_from_slice(bytes);
    }
    fs::write(&path, out).expect("write gguf");
    path
}

fn f32_bytes(n: usize, val: f32) -> Vec<u8> {
    let v = vec![val; n];
    bytemuck::cast_slice(&v).to_vec()
}

fn bf16_bytes(n: usize, seed: u32) -> Vec<u8> {
    let mut rng = StdRng::seed_from_u64(seed as u64);
    let v: Vec<bf16> =
        (0..n).map(|_| bf16::from_f32(rng.gen_range(-0.1..0.1))).collect();
    bytemuck::cast_slice(&v).to_vec()
}

#[test]
fn presets_roundtrip_and_cover_expected_schedules() {
    let m5 = mistral5_nano_spec();
    assert_eq!(m5.dims.num_layers, 72);
    assert_eq!(m5.layer_schedule.len(), 72);
    let m5_json = serde_json::to_string(&m5).expect("serialize mistral5");
    let m5_back: ModelGraphSpec =
        serde_json::from_str(&m5_json).expect("deserialize mistral5");
    assert_eq!(m5, m5_back);

    let glimmer = glimmer_spec();
    assert_eq!(glimmer.dims.num_layers, 52);
    assert_eq!(glimmer.embeddings.logit_scale, Some(0.19611613));
    assert_eq!(glimmer.embeddings.logit_softcap, Some(20.0));
    assert_eq!(glimmer.layer_schedule.iter().filter(|t| *t == "local_swa").count(), 39);
    assert_eq!(
        glimmer.layer_schedule.iter().filter(|t| *t == "global_nope").count(),
        13
    );
    let gl_json = serde_json::to_string(&glimmer).expect("serialize glimmer");
    let gl_back: ModelGraphSpec =
        serde_json::from_str(&gl_json).expect("deserialize glimmer");
    assert_eq!(glimmer, gl_back);

    let q36 = example_qwen36_hybrid_spec();
    assert_eq!(q36.layer_schedule, vec!["gdn", "full_attn"]);
    let q36_json = serde_json::to_string(&q36).expect("serialize qwen36");
    let q36_back: ModelGraphSpec =
        serde_json::from_str(&q36_json).expect("deserialize qwen36");
    assert_eq!(q36, q36_back);
}

#[test]
fn validate_gguf_qwen36_hybrid_and_optimize_fuses_linears() {
    let spec = example_qwen36_hybrid_spec();
    let h = spec.dims.hidden_size as u64;
    let vocab = spec.dims.vocab_size as u64;
    let ff = spec.dims.intermediate_size as u64;
    let nq = spec.dims.num_attention_heads as u64;
    let nkv = spec.dims.num_key_value_heads as u64;
    let hd = spec.dims.head_dim as u64;
    let qkv_dim = (2 * 2 + 4) * 16u64;
    let v_dim = 4 * 16u64;
    let f32_id = crate::gguf::GgmlType::F32 as u32;
    let bf16_id = crate::gguf::GgmlType::Bf16 as u32;

    let tensors = vec![
        (
            "token_embd.weight",
            vec![h, vocab],
            bf16_id,
            bf16_bytes((h * vocab) as usize, 1),
        ),
        ("output_norm.weight", vec![h], f32_id, f32_bytes(h as usize, 1.0)),
        ("output.weight", vec![h, vocab], bf16_id, bf16_bytes((h * vocab) as usize, 2)),
        // Layer 0: GDN
        ("blk.0.attn_norm.weight", vec![h], f32_id, f32_bytes(h as usize, 1.0)),
        (
            "blk.0.attn_qkv.weight",
            vec![h, qkv_dim],
            bf16_id,
            bf16_bytes((h * qkv_dim) as usize, 3),
        ),
        (
            "blk.0.attn_gate.weight",
            vec![h, v_dim],
            bf16_id,
            bf16_bytes((h * v_dim) as usize, 4),
        ),
        (
            "blk.0.ssm_alpha.weight",
            vec![h, 4],
            bf16_id,
            bf16_bytes((h * 4) as usize, 5),
        ),
        ("blk.0.ssm_beta.weight", vec![h, 4], bf16_id, bf16_bytes((h * 4) as usize, 6)),
        (
            "blk.0.ssm_out.weight",
            vec![v_dim, h],
            bf16_id,
            bf16_bytes((v_dim * h) as usize, 7),
        ),
        (
            "blk.0.ssm_conv1d.weight",
            vec![qkv_dim, 4],
            f32_id,
            f32_bytes((qkv_dim * 4) as usize, 0.1),
        ),
        ("blk.0.ssm_a", vec![4], f32_id, f32_bytes(4, 0.0)),
        ("blk.0.ssm_dt.bias", vec![4], f32_id, f32_bytes(4, 0.0)),
        ("blk.0.ssm_norm.weight", vec![16], f32_id, f32_bytes(16, 1.0)),
        (
            "blk.0.post_attention_norm.weight",
            vec![h],
            f32_id,
            f32_bytes(h as usize, 1.0),
        ),
        (
            "blk.0.ffn_gate.weight",
            vec![h, ff],
            bf16_id,
            bf16_bytes((h * ff) as usize, 8),
        ),
        ("blk.0.ffn_up.weight", vec![h, ff], bf16_id, bf16_bytes((h * ff) as usize, 9)),
        (
            "blk.0.ffn_down.weight",
            vec![ff, h],
            bf16_id,
            bf16_bytes((ff * h) as usize, 10),
        ),
        // Layer 1: Full attention + QK-norm + RoPE
        ("blk.1.attn_norm.weight", vec![h], f32_id, f32_bytes(h as usize, 1.0)),
        (
            "blk.1.attn_q.weight",
            vec![h, nq * hd],
            bf16_id,
            bf16_bytes((h * nq * hd) as usize, 11),
        ),
        (
            "blk.1.attn_k.weight",
            vec![h, nkv * hd],
            bf16_id,
            bf16_bytes((h * nkv * hd) as usize, 12),
        ),
        (
            "blk.1.attn_v.weight",
            vec![h, nkv * hd],
            bf16_id,
            bf16_bytes((h * nkv * hd) as usize, 13),
        ),
        ("blk.1.attn_q_norm.weight", vec![hd], f32_id, f32_bytes(hd as usize, 1.0)),
        ("blk.1.attn_k_norm.weight", vec![hd], f32_id, f32_bytes(hd as usize, 1.0)),
        (
            "blk.1.attn_output.weight",
            vec![nq * hd, h],
            bf16_id,
            bf16_bytes((nq * hd * h) as usize, 14),
        ),
        (
            "blk.1.post_attention_norm.weight",
            vec![h],
            f32_id,
            f32_bytes(h as usize, 1.0),
        ),
        (
            "blk.1.ffn_gate.weight",
            vec![h, ff],
            bf16_id,
            bf16_bytes((h * ff) as usize, 15),
        ),
        (
            "blk.1.ffn_up.weight",
            vec![h, ff],
            bf16_id,
            bf16_bytes((h * ff) as usize, 16),
        ),
        (
            "blk.1.ffn_down.weight",
            vec![ff, h],
            bf16_id,
            bf16_bytes((ff * h) as usize, 17),
        ),
    ];

    let tmp = TempDir::new("gguf-qwen36");
    let gguf_path = write_synthetic_gguf(tmp.path(), "model.gguf", &tensors);
    let gguf = crate::gguf::Gguf::open(&gguf_path).expect("open gguf");

    let validated = validate_spec_gguf(&spec, &gguf)
        .unwrap_or_else(|r| panic!("validation failed:\n{}", r.to_repair_prompt()));
    assert_eq!(validated.num_kv_layers, 1);
    assert_eq!(validated.num_gdn_layers, 1);
    assert_eq!(validated.skipped_tensors, 0);

    let (opt, report) = optimize_spec_gguf(&spec, &gguf);
    assert!(
        report.fused_groups >= 2,
        "expected qkv and gate/up fusion, got {report:?}"
    );
    validate_spec_gguf(&opt, &gguf).unwrap_or_else(|r| {
        panic!("optimized validation failed:\n{}", r.to_repair_prompt())
    });
}

#[test]
fn validate_gguf_glimmer_and_gemma4_specs() {
    let f32_id = crate::gguf::GgmlType::F32 as u32;
    let bf16_id = crate::gguf::GgmlType::Bf16 as u32;

    // 1. Compact Glimmer (3 local SWA + 1 global NoPE, output-gated GQA, sandwich norms)
    let gl = glimmer_spec_from_dims(128, 64, 4, 4, 2, 16, 128, 32, 256);
    let h = 64u64;
    let vocab = 128u64;
    let ff = 128u64;
    let q = 64u64;
    let kv = 32u64;
    let hd = 16u64;
    let mut gl_tensors = vec![
        (
            "token_embd.weight".to_string(),
            vec![h, vocab],
            bf16_id,
            bf16_bytes((h * vocab) as usize, 1),
        ),
        ("output_norm.weight".to_string(), vec![h], f32_id, f32_bytes(h as usize, 1.0)),
        (
            "output.weight".to_string(),
            vec![h, vocab],
            bf16_id,
            bf16_bytes((h * vocab) as usize, 2),
        ),
    ];
    for il in 0..4u32 {
        gl_tensors.push((
            format!("blk.{il}.attn_norm.weight"),
            vec![h],
            f32_id,
            f32_bytes(h as usize, 1.0),
        ));
        gl_tensors.push((
            format!("blk.{il}.attn_q.weight"),
            vec![h, q],
            bf16_id,
            bf16_bytes((h * q) as usize, 10 + il),
        ));
        gl_tensors.push((
            format!("blk.{il}.attn_k.weight"),
            vec![h, kv],
            bf16_id,
            bf16_bytes((h * kv) as usize, 20 + il),
        ));
        gl_tensors.push((
            format!("blk.{il}.attn_v.weight"),
            vec![h, kv],
            bf16_id,
            bf16_bytes((h * kv) as usize, 30 + il),
        ));
        gl_tensors.push((
            format!("blk.{il}.attn_gate.weight"),
            vec![h, q],
            bf16_id,
            bf16_bytes((h * q) as usize, 40 + il),
        ));
        gl_tensors.push((
            format!("blk.{il}.attn_q_norm.weight"),
            vec![hd],
            f32_id,
            f32_bytes(hd as usize, 1.0),
        ));
        gl_tensors.push((
            format!("blk.{il}.attn_k_norm.weight"),
            vec![hd],
            f32_id,
            f32_bytes(hd as usize, 1.0),
        ));
        gl_tensors.push((
            format!("blk.{il}.attn_output.weight"),
            vec![q, h],
            bf16_id,
            bf16_bytes((q * h) as usize, 50 + il),
        ));
        gl_tensors.push((
            format!("blk.{il}.post_attention_norm.weight"),
            vec![h],
            f32_id,
            f32_bytes(h as usize, 1.0),
        ));
        gl_tensors.push((
            format!("blk.{il}.ffn_norm.weight"),
            vec![h],
            f32_id,
            f32_bytes(h as usize, 1.0),
        ));
        gl_tensors.push((
            format!("blk.{il}.ffn_gate.weight"),
            vec![h, ff],
            bf16_id,
            bf16_bytes((h * ff) as usize, 60 + il),
        ));
        gl_tensors.push((
            format!("blk.{il}.ffn_up.weight"),
            vec![h, ff],
            bf16_id,
            bf16_bytes((h * ff) as usize, 70 + il),
        ));
        gl_tensors.push((
            format!("blk.{il}.ffn_down.weight"),
            vec![ff, h],
            bf16_id,
            bf16_bytes((ff * h) as usize, 80 + il),
        ));
        gl_tensors.push((
            format!("blk.{il}.post_ffw_norm.weight"),
            vec![h],
            f32_id,
            f32_bytes(h as usize, 1.0),
        ));
    }
    let refs: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = gl_tensors
        .iter()
        .map(|(n, d, t, b)| (n.as_str(), d.clone(), *t, b.clone()))
        .collect();
    let tmp = TempDir::new("gguf-glimmer");
    let gl_path = write_synthetic_gguf(tmp.path(), "glimmer.gguf", &refs);
    let gl_gguf = crate::gguf::Gguf::open(&gl_path).expect("open glimmer gguf");
    let gl_val = validate_spec_gguf(&gl, &gl_gguf).unwrap_or_else(|r| {
        panic!("glimmer validation failed:\n{}", r.to_repair_prompt())
    });
    assert_eq!(gl_val.num_kv_layers, 4);
    assert_eq!(gl_val.num_gdn_layers, 0);

    // 2. Compact Gemma 4 (1 SWA + 1 global + 1 shared-KV SWA)
    let g4_cfg = crate::gemma4::config::Config {
        n_layer: 3,
        hidden: 64,
        vocab: 128,
        ff: vec![128, 128, 128],
        ff_expert: 0,
        n_expert: 0,
        n_expert_used: 0,
        ple_dim: 0,
        shared_kv_layers: 1,
        kv_source: vec![0, 1, 0],
        n_head: 4,
        swa: vec![true, false, true],
        n_head_kv: vec![2, 2, 2],
        head_dim: 16,
        head_dim_swa: 16,
        window: 32,
        rope_base: 10_000.0,
        rope_base_swa: 10_000.0,
        rms_eps: 1e-6,
        softcap: 30.0,
        context_length: 256,
        bos: 1,
        eos: 2,
        k_rot: vec![8, 8, 8],
    };
    let g4 = gemma4_spec_from_config(&g4_cfg);
    let mut g4_tensors = vec![
        (
            "token_embd.weight".to_string(),
            vec![h, vocab],
            bf16_id,
            bf16_bytes((h * vocab) as usize, 100),
        ),
        ("output_norm.weight".to_string(), vec![h], f32_id, f32_bytes(h as usize, 0.0)),
    ];
    for il in 0..3u32 {
        g4_tensors.push((
            format!("blk.{il}.attn_norm.weight"),
            vec![h],
            f32_id,
            f32_bytes(h as usize, 0.0),
        ));
        g4_tensors.push((
            format!("blk.{il}.attn_q.weight"),
            vec![h, q],
            bf16_id,
            bf16_bytes((h * q) as usize, 110 + il),
        ));
        if il < 2 {
            g4_tensors.push((
                format!("blk.{il}.attn_k.weight"),
                vec![h, kv],
                bf16_id,
                bf16_bytes((h * kv) as usize, 120 + il),
            ));
            g4_tensors.push((
                format!("blk.{il}.attn_v.weight"),
                vec![h, kv],
                bf16_id,
                bf16_bytes((h * kv) as usize, 130 + il),
            ));
            g4_tensors.push((
                format!("blk.{il}.attn_k_norm.weight"),
                vec![hd],
                f32_id,
                f32_bytes(hd as usize, 0.0),
            ));
        }
        g4_tensors.push((
            format!("blk.{il}.attn_q_norm.weight"),
            vec![hd],
            f32_id,
            f32_bytes(hd as usize, 0.0),
        ));
        g4_tensors.push((
            format!("blk.{il}.attn_output.weight"),
            vec![q, h],
            bf16_id,
            bf16_bytes((q * h) as usize, 140 + il),
        ));
        g4_tensors.push((
            format!("blk.{il}.post_attention_norm.weight"),
            vec![h],
            f32_id,
            f32_bytes(h as usize, 0.0),
        ));
        g4_tensors.push((
            format!("blk.{il}.ffn_norm.weight"),
            vec![h],
            f32_id,
            f32_bytes(h as usize, 0.0),
        ));
        g4_tensors.push((
            format!("blk.{il}.ffn_gate.weight"),
            vec![h, ff],
            bf16_id,
            bf16_bytes((h * ff) as usize, 150 + il),
        ));
        g4_tensors.push((
            format!("blk.{il}.ffn_up.weight"),
            vec![h, ff],
            bf16_id,
            bf16_bytes((h * ff) as usize, 160 + il),
        ));
        g4_tensors.push((
            format!("blk.{il}.ffn_down.weight"),
            vec![ff, h],
            bf16_id,
            bf16_bytes((ff * h) as usize, 170 + il),
        ));
        g4_tensors.push((
            format!("blk.{il}.post_ffw_norm.weight"),
            vec![h],
            f32_id,
            f32_bytes(h as usize, 0.0),
        ));
    }
    let g4_refs: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = g4_tensors
        .iter()
        .map(|(n, d, t, b)| (n.as_str(), d.clone(), *t, b.clone()))
        .collect();
    let g4_path = write_synthetic_gguf(tmp.path(), "gemma4.gguf", &g4_refs);
    let g4_gguf = crate::gguf::Gguf::open(&g4_path).expect("open gemma4 gguf");
    let g4_val = validate_spec_gguf(&g4, &g4_gguf).unwrap_or_else(|r| {
        panic!("gemma4 validation failed:\n{}", r.to_repair_prompt())
    });
    assert_eq!(g4_val.num_kv_layers, 2);
}

#[test]
fn validate_squared_relu_subblock_safetensors() {
    let spec = example_squared_relu_spec();
    let mut rng = StdRng::seed_from_u64(42);
    let mut entries = Vec::new();
    let h = spec.dims.hidden_size;
    let ff = spec.dims.intermediate_size;
    let vocab = spec.dims.vocab_size;

    let mut rand_vec =
        |n: usize| -> Vec<f32> { (0..n).map(|_| rng.gen_range(-0.1..0.1)).collect() };
    push_bf16(
        &mut entries,
        "tok_embeddings.weight",
        vec![vocab, h],
        &rand_vec(vocab * h),
    );
    push_bf16(&mut entries, "norm.weight", vec![h], &vec![1.0; h]);
    for il in 0..spec.dims.num_layers {
        push_bf16(
            &mut entries,
            format!("layers.{il}.ffn_norm.weight"),
            vec![h],
            &vec![1.0; h],
        );
        push_bf16(
            &mut entries,
            format!("layers.{il}.ffn.ffn.w1.weight"),
            vec![ff, h],
            &rand_vec(ff * h),
        );
        push_bf16(
            &mut entries,
            format!("layers.{il}.ffn.ffn.w2.weight"),
            vec![h, ff],
            &rand_vec(h * ff),
        );
    }
    let tmp = TempDir::new("sqrelu");
    write_safetensors_dir(tmp.path(), None, &entries);
    let ckpt = Checkpoint::open(tmp.path()).expect("open sqrelu ckpt");
    let validated = validate_spec(&spec, &ckpt).unwrap_or_else(|r| {
        panic!("sqrelu validation failed:\n{}", r.to_repair_prompt())
    });
    assert_eq!(validated.num_kv_layers, 0);
    assert_eq!(validated.num_gdn_layers, 0);
}

fn push_f16(
    entries: &mut Vec<TensorEntry>,
    name: impl Into<String>,
    shape: Vec<usize>,
    vals: &[f32],
) {
    let f16s: Vec<f16> = vals.iter().copied().map(f16::from_f32).collect();
    entries.push(TensorEntry {
        name: name.into(),
        dtype: "F16",
        shape,
        data: bytemuck::cast_slice(&f16s).to_vec(),
    });
}

fn safetensors_dtype_str(dt: &crate::safetensors::SafetensorsDType) -> &'static str {
    match dt {
        crate::safetensors::SafetensorsDType::BF16 => "BF16",
        crate::safetensors::SafetensorsDType::F16 => "F16",
        crate::safetensors::SafetensorsDType::F32 => "F32",
        crate::safetensors::SafetensorsDType::U32 => "U32",
        crate::safetensors::SafetensorsDType::U8 => "U8",
        crate::safetensors::SafetensorsDType::F8E4M3 => "F8_E4M3",
        crate::safetensors::SafetensorsDType::I64 => "I64",
        crate::safetensors::SafetensorsDType::Other(_) => "BF16",
    }
}

#[test]
fn f16_bytes_to_bf16_edge_cases() {
    let inputs: [f16; 9] = [
        f16::from_f32(0.0),
        f16::from_f32(-0.0),
        f16::from_f32(1.0),
        f16::from_f32(-65504.0),
        f16::from_f32(65504.0),
        f16::from_bits(0x0001), // smallest positive subnormal
        f16::INFINITY,
        f16::NEG_INFINITY,
        f16::NAN,
    ];
    let src: &[u8] = bytemuck::cast_slice(&inputs);
    let mut dst = vec![0u8; src.len()];
    crate::weights::f16_bytes_to_bf16(src, &mut dst);
    let mut in_place = src.to_vec();
    crate::weights::f16_bytes_to_bf16_in_place(&mut in_place);
    assert_eq!(dst, in_place);

    let out: &[bf16] = bytemuck::cast_slice(&dst);
    for (i, (&inp, &got)) in inputs.iter().zip(out.iter()).enumerate() {
        let want = bf16::from_f32(inp.to_f32());
        if want.is_nan() {
            assert!(got.is_nan(), "idx {i}: expected NaN, got {got:?}");
        } else {
            assert_eq!(got.to_bits(), want.to_bits(), "idx {i}: mismatch for {inp:?}");
        }
    }
}

#[test]
fn f16_mlx_checkpoint_matches_bf16_bitwise() {
    use crate::engine::{
        DecodeStateApi, Draw, LanguageModel, LoadOptions, Prefill, ScratchApi,
    };
    use crate::kernels::sample::SamplingParams;

    let src_dir = TempDir::new("f16-src");
    let bf16_dir = TempDir::new("f16-ref-bf16");
    let f16_dir = TempDir::new("f16-ckpt");

    let mut spec = example_llama_spec();
    spec.dims.vocab_size = 128;
    spec.dims.hidden_size = 256;
    spec.dims.intermediate_size = 512;
    spec.dims.num_attention_heads = 4;
    spec.dims.num_key_value_heads = 2;
    spec.dims.head_dim = 64;
    spec.dims.max_position_embeddings = 64;
    build_synthetic_llama_dir(src_dir.path(), &spec, 4, 4, 4, 4, 4);

    // Build two checkpoints from identical F16-quantized float payloads:
    // one stored as F16, and one pre-converted to BF16. Because F16 loads
    // convert F16 -> BF16 on load, the two must produce bit-identical logits.
    let ckpt_src = Checkpoint::open(src_dir.path()).expect("open src");
    let mut f16_entries = Vec::new();
    let mut bf16_entries = Vec::new();
    for name in ckpt_src.names() {
        let m = ckpt_src.meta(name).expect("meta");
        let raw = ckpt_src.read(name).expect("read");
        if m.dtype == crate::safetensors::SafetensorsDType::BF16 {
            let f16_vals: Vec<f16> = raw
                .chunks_exact(2)
                .map(|c| f16::from_f32(bf16::from_le_bytes([c[0], c[1]]).to_f32()))
                .collect();
            let bf16_vals: Vec<bf16> =
                f16_vals.iter().map(|v| bf16::from_f32(v.to_f32())).collect();
            f16_entries.push(TensorEntry {
                name: name.to_string(),
                dtype: "F16",
                shape: m.shape.clone(),
                data: bytemuck::cast_slice(&f16_vals).to_vec(),
            });
            bf16_entries.push(TensorEntry {
                name: name.to_string(),
                dtype: "BF16",
                shape: m.shape.clone(),
                data: bytemuck::cast_slice(&bf16_vals).to_vec(),
            });
        } else {
            let dtype = safetensors_dtype_str(&m.dtype);
            f16_entries.push(TensorEntry {
                name: name.to_string(),
                dtype,
                shape: m.shape.clone(),
                data: raw.clone(),
            });
            bf16_entries.push(TensorEntry {
                name: name.to_string(),
                dtype,
                shape: m.shape.clone(),
                data: raw,
            });
        }
    }
    write_safetensors_dir(f16_dir.path(), None, &f16_entries);
    write_safetensors_dir(bf16_dir.path(), None, &bf16_entries);

    let ckpt_f16 = Checkpoint::open(f16_dir.path()).expect("open f16");
    let ckpt_bf16 = Checkpoint::open(bf16_dir.path()).expect("open bf16");
    let _ = validate_spec(&spec, &ckpt_f16)
        .unwrap_or_else(|r| panic!("F16 validation failed:\n{}", r.to_repair_prompt()));
    let _ = validate_spec(&spec, &ckpt_bf16).unwrap_or_else(|r| {
        panic!("BF16 validation failed:\n{}", r.to_repair_prompt())
    });
    let opt_f16 = optimize_spec(&spec, &ckpt_f16);
    let opt_bf16 = optimize_spec(&spec, &ckpt_bf16);
    assert_eq!(
        opt_f16, opt_bf16,
        "F16 and BF16 checkpoints should optimize identically"
    );

    // Verify GraphModel single-pass prefill + decode matches bitwise.
    let cfg = json!({ "model_type": "custom_f16_graph_test", "eos_token_id": [2] });
    for (dir, opt) in [(f16_dir.path(), &opt_f16), (bf16_dir.path(), &opt_bf16)] {
        fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg).unwrap())
            .unwrap();
        fs::write(dir.join("lily-graph.json"), serde_json::to_vec_pretty(opt).unwrap())
            .unwrap();
    }

    let ctx = crate::metal::MetalContext::new().expect("gpu ctx");
    let m_f16 =
        GraphModel::load_locked(&ctx, f16_dir.path(), &LoadOptions::default(), || {
            Ok(())
        })
        .expect("load f16 GraphModel");
    let m_bf16 =
        GraphModel::load_locked(&ctx, bf16_dir.path(), &LoadOptions::default(), || {
            Ok(())
        })
        .expect("load bf16 GraphModel");

    let mut s_f16 = m_f16.new_state(&ctx, 16).unwrap();
    let mut s_bf16 = m_bf16.new_state(&ctx, 16).unwrap();
    let mut sc_f16 = m_f16.new_scratch_with_capacity(&ctx, 16).unwrap();
    let mut sc_bf16 = m_bf16.new_scratch_with_capacity(&ctx, 16).unwrap();
    let greedy = SamplingParams::greedy();
    let prompt = [3u32, 17, 42, 7];

    sc_f16.begin_request();
    sc_bf16.begin_request();
    m_f16
        .prefill(
            &ctx,
            &mut s_f16,
            &mut sc_f16,
            &prompt,
            Some(Draw { params: &greedy, step: 0 }),
        )
        .unwrap();
    m_bf16
        .prefill(
            &ctx,
            &mut s_bf16,
            &mut sc_bf16,
            &prompt,
            Some(Draw { params: &greedy, step: 0 }),
        )
        .unwrap();
    assert_eq!(
        sc_f16.logits().to_f32().unwrap(),
        sc_bf16.logits().to_f32().unwrap(),
        "F16 and BF16 prefill logits must be bit-identical"
    );
    let tok0 = sc_f16.next_token().view(0, &[1]).unwrap().to_u32().unwrap()[0];
    assert_eq!(tok0, sc_bf16.next_token().view(0, &[1]).unwrap().to_u32().unwrap()[0]);

    crate::engine::submit_decode(
        &m_f16,
        &ctx,
        &mut s_f16,
        &sc_f16,
        0,
        tok0,
        Draw { params: &greedy, step: 1 },
    )
    .unwrap()
    .wait()
    .unwrap();
    crate::engine::submit_decode(
        &m_bf16,
        &ctx,
        &mut s_bf16,
        &sc_bf16,
        0,
        tok0,
        Draw { params: &greedy, step: 1 },
    )
    .unwrap()
    .wait()
    .unwrap();
    assert_eq!(
        sc_f16.logits().to_f32().unwrap(),
        sc_bf16.logits().to_f32().unwrap(),
        "F16 and BF16 single-pass decode logits must be bit-identical"
    );
    assert_eq!(s_f16.pos(), prompt.len() + 1);
}

#[test]
fn qkv_f16_bias_single_pass_decode_matches_multi_token_prefill() {
    let dir = TempDir::new("qkv-f16-bias");
    let mut spec = example_llama_spec();
    spec.dims.vocab_size = 128;
    spec.dims.hidden_size = 256;
    spec.dims.intermediate_size = 512;
    spec.dims.num_attention_heads = 4;
    spec.dims.num_key_value_heads = 2;
    spec.dims.head_dim = 64;
    spec.dims.max_position_embeddings = 64;
    if let Some(ops) = spec.layer_templates.get_mut("dense") {
        for op in ops.iter_mut() {
            if let GraphOp::Linear { weight, bias, .. } = op
                && (weight.ends_with("q_proj")
                    || weight.ends_with("k_proj")
                    || weight.ends_with("v_proj"))
            {
                *bias = Some(format!("{weight}.bias"));
            }
        }
    }

    build_synthetic_llama_dir(dir.path(), &spec, 4, 4, 4, 4, 4);
    let ckpt_orig = Checkpoint::open(dir.path()).expect("open");
    let mut entries = Vec::new();
    for name in ckpt_orig.names() {
        let m = ckpt_orig.meta(name).expect("meta");
        let dtype = safetensors_dtype_str(&m.dtype);
        entries.push(TensorEntry {
            name: name.to_string(),
            dtype,
            shape: m.shape.clone(),
            data: ckpt_orig.read(name).expect("read"),
        });
    }
    let mut rng = StdRng::seed_from_u64(0xB1A5);
    let q_dim = spec.dims.num_attention_heads * spec.dims.head_dim;
    let kv_dim = spec.dims.num_key_value_heads * spec.dims.head_dim;
    for l in 0..spec.dims.num_layers {
        let qb: Vec<f32> = (0..q_dim).map(|_| rng.gen_range(-0.2f32..0.2)).collect();
        let kb: Vec<f32> = (0..kv_dim).map(|_| rng.gen_range(-0.2f32..0.2)).collect();
        let vb: Vec<f32> = (0..kv_dim).map(|_| rng.gen_range(-0.2f32..0.2)).collect();
        push_f16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.self_attn.q_proj.bias", l),
            vec![q_dim],
            &qb,
        );
        push_f16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.self_attn.k_proj.bias", l),
            vec![kv_dim],
            &kb,
        );
        push_f16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.self_attn.v_proj.bias", l),
            vec![kv_dim],
            &vb,
        );
    }
    write_safetensors_dir(dir.path(), None, &entries);

    let ckpt = Checkpoint::open(dir.path()).expect("open with biases");
    let _ = validate_spec(&spec, &ckpt).unwrap_or_else(|r| {
        panic!("bias validation failed:\n{}", r.to_repair_prompt())
    });
    let opt = optimize_spec(&spec, &ckpt);

    let ctx = runner_context();
    let mut runner = GraphRunner::load_from_checkpoint(ctx, ckpt, &opt, 64)
        .expect("load biased runner");

    // Both multi-token prefill and single-pass token-by-token decode apply
    // bias on GPU via elementwise::add_bias_rows_bf16 and must match.
    let seq = [3u32, 17, 42, 7, 9];
    let prefill_all = runner.prefill(&seq).expect("prefill all");

    runner.reset();
    let _ = runner.prefill(&seq[..1]).expect("prefill 1");
    let mut last = Vec::new();
    for &tok in &seq[1..] {
        last = runner.decode_step(tok).expect("decode step");
    }
    assert_logits_close("qkv_f16_bias_gpu_vs_host", &last, &prefill_all);
}

#[test]
fn gated_attn_split_q_gate_and_sigmoid_mul_match_cpu_reference() {
    let dir = TempDir::new("gated-attn-sigmoid-mul");
    let h = 256usize;
    let vocab = 128usize;
    let inter = 512usize;
    let nq = 4usize;
    let nkv = 2usize;
    let hd = 64usize;
    let nl = 2usize;
    let eps = 1e-5f32;
    let theta = 10_000.0f32;

    let ops = vec![
        GraphOp::RmsNorm {
            input: "x".into(),
            output: "h".into(),
            weight: "model.layers.{layer}.input_layernorm.weight".into(),
            eps,
            zero_centered: false,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "qg".into(),
            weight: "model.layers.{layer}.self_attn.q_proj".into(),
            bias: Some("model.layers.{layer}.self_attn.q_proj.bias".into()),
            out_features: 2 * nq * hd,
            in_features: h,
        },
        GraphOp::SplitQGate {
            input: "qg".into(),
            q: "q".into(),
            gate: "q_gate".into(),
            num_q_heads: nq,
            head_dim: hd,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "k".into(),
            weight: "model.layers.{layer}.self_attn.k_proj".into(),
            bias: None,
            out_features: nkv * hd,
            in_features: h,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "v".into(),
            weight: "model.layers.{layer}.self_attn.v_proj".into(),
            bias: None,
            out_features: nkv * hd,
            in_features: h,
        },
        GraphOp::QkNorm {
            q: "q".into(),
            k: "k".into(),
            v: None,
            q_weight: "model.layers.{layer}.self_attn.q_norm.weight".into(),
            k_weight: "model.layers.{layer}.self_attn.k_norm.weight".into(),
            head_dim: hd,
            num_q_heads: nq,
            num_kv_heads: nkv,
            eps,
            zero_centered: false,
        },
        GraphOp::Rope {
            q: "q".into(),
            k: "k".into(),
            head_dim: hd,
            num_q_heads: nq,
            num_kv_heads: nkv,
            partial_rotary_factor: 1.0,
            theta: None,
            freqs_weight: None,
        },
        GraphOp::GqaAttention {
            q: "q".into(),
            k: "k".into(),
            v: "v".into(),
            output: "attn".into(),
            num_q_heads: nq,
            num_kv_heads: nkv,
            head_dim: hd,
            scale: None,
            sliding_window: None,
            logit_softcap: None,
            gate: Some("q_gate".into()),
            kv_source_layer: None,
            rel_pos: false,
            zero_sink: false,
            l2_clip: None,
            log_tau: false,
        },
        GraphOp::Linear {
            input: "attn".into(),
            output: "o".into(),
            weight: "model.layers.{layer}.self_attn.o_proj".into(),
            bias: None,
            out_features: h,
            in_features: nq * hd,
        },
        GraphOp::Add { a: "x".into(), b: "o".into(), output: "x".into() },
        GraphOp::RmsNorm {
            input: "x".into(),
            output: "h2".into(),
            weight: "model.layers.{layer}.post_attention_layernorm.weight".into(),
            eps,
            zero_centered: false,
        },
        GraphOp::Linear {
            input: "h2".into(),
            output: "gate".into(),
            weight: "model.layers.{layer}.mlp.gate_proj".into(),
            bias: Some("model.layers.{layer}.mlp.gate_proj.bias".into()),
            out_features: inter,
            in_features: h,
        },
        GraphOp::Linear {
            input: "h2".into(),
            output: "up".into(),
            weight: "model.layers.{layer}.mlp.up_proj".into(),
            bias: None,
            out_features: inter,
            in_features: h,
        },
        GraphOp::SigmoidMul {
            input: "up".into(),
            gate: "gate".into(),
            output: "act".into(),
        },
        GraphOp::Linear {
            input: "act".into(),
            output: "mlp".into(),
            weight: "model.layers.{layer}.mlp.down_proj".into(),
            bias: None,
            out_features: h,
            in_features: inter,
        },
        GraphOp::Add { a: "x".into(), b: "mlp".into(), output: "x".into() },
    ];
    let mut layer_templates = BTreeMap::new();
    layer_templates.insert("dense".into(), ops);
    let spec = ModelGraphSpec {
        schema_version: SCHEMA_VERSION,
        name: "synthetic_gated_attn".into(),
        arch_family: "synthetic_gated_attn".into(),
        stream_topology: crate::graph_ir::StreamTopology::SingleStream,
        dims: ModelDims {
            vocab_size: vocab,
            hidden_size: h,
            num_layers: nl,
            num_attention_heads: nq,
            num_key_value_heads: nkv,
            head_dim: hd,
            intermediate_size: inter,
            rms_norm_eps: eps,
            max_position_embeddings: 64,
            eos_token_ids: vec![2],
            tie_word_embeddings: false,
        },
        rope: RopeSpec { theta, partial_rotary_factor: 1.0, traditional: false },
        embeddings: EmbeddingsSpec {
            embed_tokens: "model.embed_tokens.weight".into(),
            final_norm: "model.norm.weight".into(),
            final_norm_zero_centered: false,
            lm_head: Some("lm_head".into()),
            logit_scale: None,
            logit_softcap: None,
            embed_scale: None,
            embed_norm_eps: None,
            logits_bf16: false,
        },
        skip_prefixes: vec![],
        layer_templates,
        layer_schedule: vec!["dense".into(); nl],
    };

    let mut rng = StdRng::seed_from_u64(0x6A7E);
    fn rand_bf16(rng: &mut StdRng, n: usize, mag: f32) -> Vec<f32> {
        (0..n).map(|_| bf16::from_f32(rng.gen_range(-mag..mag)).to_f32()).collect()
    }
    let mut entries = Vec::new();
    let embed = rand_bf16(&mut rng, vocab * h, 0.2);
    push_bf16(&mut entries, "model.embed_tokens.weight", vec![vocab, h], &embed);
    let final_norm: Vec<f32> =
        (0..h).map(|_| bf16::from_f32(rng.gen_range(0.8..1.2)).to_f32()).collect();
    push_bf16(&mut entries, "model.norm.weight", vec![h], &final_norm);
    let lm_head = rand_bf16(&mut rng, vocab * h, 0.12);
    push_bf16(&mut entries, "lm_head.weight", vec![vocab, h], &lm_head);

    let mut layers = Vec::with_capacity(nl);
    for l in 0..nl {
        let in_norm: Vec<f32> =
            (0..h).map(|_| bf16::from_f32(rng.gen_range(0.8..1.2)).to_f32()).collect();
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.input_layernorm.weight", l),
            vec![h],
            &in_norm,
        );
        let q = rand_bf16(&mut rng, 2 * nq * hd * h, 0.12);
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.self_attn.q_proj.weight", l),
            vec![2 * nq * hd, h],
            &q,
        );
        // Zero bias on the Q half and strongly asymmetric +/-3.5 bias on the gate
        // half so swapping `input` and `gate` in sigmoid_mul_bf16 fails decisively.
        let mut q_bias = vec![0.0f32; 2 * nq * hd];
        for qh in 0..nq {
            for d in 0..hd {
                let g_val = if d % 2 == 0 { 3.5 } else { -3.5 };
                q_bias[qh * 2 * hd + hd + d] = bf16::from_f32(g_val).to_f32();
            }
        }
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.self_attn.q_proj.bias", l),
            vec![2 * nq * hd],
            &q_bias,
        );
        let k = rand_bf16(&mut rng, nkv * hd * h, 0.12);
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.self_attn.k_proj.weight", l),
            vec![nkv * hd, h],
            &k,
        );
        let v = rand_bf16(&mut rng, nkv * hd * h, 0.12);
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.self_attn.v_proj.weight", l),
            vec![nkv * hd, h],
            &v,
        );
        let q_norm: Vec<f32> =
            (0..hd).map(|_| bf16::from_f32(rng.gen_range(0.8..1.2)).to_f32()).collect();
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.self_attn.q_norm.weight", l),
            vec![hd],
            &q_norm,
        );
        let k_norm: Vec<f32> =
            (0..hd).map(|_| bf16::from_f32(rng.gen_range(0.8..1.2)).to_f32()).collect();
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.self_attn.k_norm.weight", l),
            vec![hd],
            &k_norm,
        );
        let o = rand_bf16(&mut rng, h * nq * hd, 0.12);
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.self_attn.o_proj.weight", l),
            vec![h, nq * hd],
            &o,
        );
        let post_norm: Vec<f32> =
            (0..h).map(|_| bf16::from_f32(rng.gen_range(0.8..1.2)).to_f32()).collect();
        push_bf16(
            &mut entries,
            expand_layer_template(
                "model.layers.{layer}.post_attention_layernorm.weight",
                l,
            ),
            vec![h],
            &post_norm,
        );
        let gate = rand_bf16(&mut rng, inter * h, 0.08);
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.mlp.gate_proj.weight", l),
            vec![inter, h],
            &gate,
        );
        // Strongly asymmetric +/-4.0 gate bias against small zero-mean `up` so
        // `up * sigmoid(gate)` and `gate * sigmoid(up)` diverge dramatically.
        let gate_bias: Vec<f32> = (0..inter)
            .map(|i| bf16::from_f32(if i % 2 == 0 { 4.0 } else { -4.0 }).to_f32())
            .collect();
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.mlp.gate_proj.bias", l),
            vec![inter],
            &gate_bias,
        );
        let up = rand_bf16(&mut rng, inter * h, 0.12);
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.mlp.up_proj.weight", l),
            vec![inter, h],
            &up,
        );
        let down = rand_bf16(&mut rng, h * inter, 0.12);
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.mlp.down_proj.weight", l),
            vec![h, inter],
            &down,
        );
        layers.push(SynthLayerWeights {
            in_norm,
            q,
            q_bias: Some(q_bias),
            q_norm: Some(q_norm),
            k,
            k_norm: Some(k_norm),
            v,
            o,
            post_norm,
            gate,
            gate_bias: Some(gate_bias),
            up,
            down,
        });
    }
    let weights = SynthModelWeights { embed, final_norm, lm_head, layers };
    write_safetensors_dir(dir.path(), None, &entries);

    let ckpt = Checkpoint::open(dir.path()).expect("open gated ckpt");
    let _ = validate_spec(&spec, &ckpt).unwrap_or_else(|r| {
        panic!("gated attn validation failed:\n{}", r.to_repair_prompt())
    });
    let opt = optimize_spec(&spec, &ckpt);
    assert!(
        opt.layer_templates["dense"]
            .iter()
            .any(|op| matches!(op, GraphOp::SplitQGate { .. })),
        "SplitQGate must survive optimization"
    );
    assert!(
        opt.layer_templates["dense"]
            .iter()
            .any(|op| matches!(op, GraphOp::SigmoidMul { .. })),
        "SigmoidMul must survive optimization"
    );

    let ctx = runner_context();
    let mut runner = GraphRunner::load(ctx, dir.path(), &opt).expect("load runner");
    let mut cpu = CpuRefModel::new(&spec, &weights);

    let prompt = [3u32, 17, 42, 7];
    let gpu_prefill = runner.prefill(&prompt).expect("gpu prefill");
    let cpu_prefill = cpu.forward(&prompt);
    assert_logits_close("gated_attn_prefill", &gpu_prefill, &cpu_prefill);

    for (step, &tok) in [11u32, 23, 5, 19].iter().enumerate() {
        let gpu_step = runner.decode_step(tok).expect("gpu decode");
        let cpu_step = cpu.forward(&[tok]);
        assert_logits_close(
            &format!("gated_attn_decode[{step}]"),
            &gpu_step,
            &cpu_step,
        );
    }
}

#[test]
fn graph_model_persistence_roundtrip_pure_attention() {
    use std::io::Cursor;

    use crate::engine::{
        DecodeStateApi, Draw, LanguageModel, LoadOptions, Persistence, Prefill,
        ScratchApi, SnapshotApi, layout_len, write_layout,
    };
    use crate::kernels::sample::SamplingParams;
    use crate::tensor::DType;

    let dir = TempDir::new("persist-pure-attn");
    let mut spec = example_llama_spec();
    spec.dims.vocab_size = 128;
    spec.dims.hidden_size = 256;
    spec.dims.intermediate_size = 512;
    spec.dims.num_attention_heads = 4;
    spec.dims.num_key_value_heads = 2;
    spec.dims.head_dim = 64;
    spec.dims.max_position_embeddings = 64;

    build_synthetic_llama_dir(dir.path(), &spec, 4, 4, 4, 8, 8);
    fs::write(
        dir.path().join("config.json"),
        serde_json::to_vec_pretty(&json!({ "model_type": "custom_persist_test" }))
            .expect("cfg"),
    )
    .expect("write config");
    fs::write(
        dir.path().join("lily-graph.json"),
        serde_json::to_vec_pretty(&spec).expect("spec"),
    )
    .expect("write lily-graph.json");

    let ctx = crate::metal::MetalContext::new().expect("gpu ctx");
    let model =
        GraphModel::load_locked(&ctx, dir.path(), &LoadOptions::default(), || Ok(()))
            .expect("load pure-attention GraphModel");
    let fmt = model.persistence_format().expect("persistence_format");
    assert!(!fmt.is_empty());
    assert_eq!(Some(fmt.as_str()), model.persistence_format().as_deref());

    let mut state = model.new_state(&ctx, 16).expect("new_state");
    let mut scratch = model.new_scratch_with_capacity(&ctx, 16).expect("new_scratch");
    let greedy = SamplingParams::greedy();
    let prompt = [3u32, 17, 42, 7];
    scratch.begin_request();
    model
        .prefill(
            &ctx,
            &mut state,
            &mut scratch,
            &prompt,
            Some(Draw { params: &greedy, step: 0 }),
        )
        .expect("prefill");
    let first_tok =
        scratch.next_token().view(0, &[1]).expect("tok0").to_u32().expect("u32")[0];

    let snap = state.snapshot(&ctx).expect("snapshot");
    assert_eq!(snap.pos(), prompt.len());
    assert_eq!(snap.bytes(), 0);
    let mut snap_bytes = Vec::new();
    snap.write_to(&mut snap_bytes).expect("snap.write_to");
    let live = state.live_layout().expect("live_layout");
    let mut live_bytes = Vec::new();
    // SAFETY: `state` is idle and borrowed for the duration of `write_layout`.
    unsafe { write_layout(&live, &mut live_bytes, None) }.expect("write_layout");
    assert_eq!(snap_bytes, live_bytes);
    assert_eq!(snap_bytes.len(), 8);

    let restored_snap = model
        .read_snapshot(&ctx, &mut Cursor::new(&snap_bytes))
        .expect("read_snapshot");
    assert_eq!(restored_snap.pos(), prompt.len());

    // `prefix_layout` drives `visit_prefix`: verify every KV head of every layer.
    let expected_segs = spec.dims.num_layers * 2 * spec.dims.num_key_value_heads;
    let expected_seg_bytes = prompt.len() * spec.dims.head_dim * DType::BF16.size();
    let prefix = state.prefix_layout(prompt.len()).expect("prefix_layout");
    assert_eq!(prefix.len(), expected_segs);
    for seg in &prefix {
        assert_eq!(seg.len(), expected_seg_bytes);
    }
    assert_eq!(layout_len(&prefix), expected_segs * expected_seg_bytes);

    let mut prefix_bytes = Vec::new();
    state.write_prefix(prompt.len(), &mut prefix_bytes).expect("write_prefix");
    assert_eq!(prefix_bytes.len(), expected_segs * expected_seg_bytes);

    // Prepare both a `copy_prefix_from` state and a `read_prefix` state before
    // advancing the original state.
    let mut copied = model.new_state(&ctx, 16).expect("copied state");
    copied.copy_prefix_from(&ctx, &state, prompt.len()).expect("copy_prefix_from");
    copied.restore(&ctx, &restored_snap).expect("copied restore");

    let mut disk = model.new_state(&ctx, 16).expect("disk state");
    disk.read_prefix(&ctx, prompt.len(), prompt.len(), &mut Cursor::new(&prefix_bytes))
        .expect("read_prefix");
    disk.restore(&ctx, &restored_snap).expect("disk restore");

    crate::engine::submit_decode(
        &model,
        &ctx,
        &mut state,
        &scratch,
        0,
        first_tok,
        Draw { params: &greedy, step: 1 },
    )
    .expect("orig decode")
    .wait()
    .expect("wait orig");
    let orig_logits = scratch.logits().to_f32().expect("orig logits");

    for (label, target) in [("copied", &mut copied), ("disk", &mut disk)] {
        assert_eq!(target.pos(), prompt.len());
        crate::engine::submit_decode(
            &model,
            &ctx,
            target,
            &scratch,
            0,
            first_tok,
            Draw { params: &greedy, step: 1 },
        )
        .expect("restored decode")
        .wait()
        .expect("wait restored");
        let got_logits = scratch.logits().to_f32().expect("restored logits");
        for (i, (&a, &b)) in orig_logits.iter().zip(&got_logits).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{label} logit {i}");
        }
    }
}

#[test]
fn graph_model_persistence_roundtrip_gdn_hybrid() {
    use std::io::Cursor;

    use crate::engine::{
        DecodeStateApi, Draw, LanguageModel, LoadOptions, MemoryPolicy, Persistence,
        Prefill, ScratchApi, SnapshotApi, write_layout,
    };
    use crate::kernels::sample::SamplingParams;
    use crate::tensor::DType;

    let cfg = crate::qwen36::config::Config {
        arch: crate::qwen36::config::ARCH_DENSE,
        n_layer: 2,
        hidden: 64,
        vocab: 128,
        rms_eps: 1e-5,
        n_head: 4,
        n_head_kv: 2,
        head_dim: 16,
        rope_dim: 16,
        rope_theta: 10_000.0,
        n_expert: 0,
        n_expert_used: 0,
        ff_expert: 0,
        ff_shared: 0,
        ff_dense: 128,
        gdn_k_heads: 2,
        gdn_v_heads: 2,
        gdn_dim: 128,
        gdn_conv: 4,
        recurrent: vec![true, false],
        context_length: 64,
        eos: 2,
        pad: 0,
    };
    let h = cfg.hidden as u64;
    let vocab = cfg.vocab as u64;
    let ff = cfg.ff_dense as u64;
    let nq = cfg.n_head as u64;
    let nkv = cfg.n_head_kv as u64;
    let hd = cfg.head_dim as u64;
    let kh = cfg.gdn_k_heads as u64;
    let vh = cfg.gdn_v_heads as u64;
    let gd = cfg.gdn_dim as u64;
    let gc = cfg.gdn_conv as u64;
    let qkv_dim = (2 * kh + vh) * gd;
    let v_dim = vh * gd;
    let f32_id = crate::gguf::GgmlType::F32 as u32;
    let bf16_id = crate::gguf::GgmlType::Bf16 as u32;

    let tensors = vec![
        (
            "token_embd.weight",
            vec![h, vocab],
            bf16_id,
            bf16_bytes((h * vocab) as usize, 101),
        ),
        ("output_norm.weight", vec![h], f32_id, f32_bytes(h as usize, 1.0)),
        (
            "output.weight",
            vec![h, vocab],
            bf16_id,
            bf16_bytes((h * vocab) as usize, 102),
        ),
        // Layer 0: GDN (`head_dim = 128, conv_kernel = 4`)
        ("blk.0.attn_norm.weight", vec![h], f32_id, f32_bytes(h as usize, 1.0)),
        (
            "blk.0.attn_qkv.weight",
            vec![h, qkv_dim],
            bf16_id,
            bf16_bytes((h * qkv_dim) as usize, 103),
        ),
        (
            "blk.0.attn_gate.weight",
            vec![h, v_dim],
            bf16_id,
            bf16_bytes((h * v_dim) as usize, 104),
        ),
        (
            "blk.0.ssm_alpha.weight",
            vec![h, vh],
            bf16_id,
            bf16_bytes((h * vh) as usize, 105),
        ),
        (
            "blk.0.ssm_beta.weight",
            vec![h, vh],
            bf16_id,
            bf16_bytes((h * vh) as usize, 106),
        ),
        (
            "blk.0.ssm_out.weight",
            vec![v_dim, h],
            bf16_id,
            bf16_bytes((v_dim * h) as usize, 107),
        ),
        (
            "blk.0.ssm_conv1d.weight",
            vec![gc, qkv_dim],
            f32_id,
            f32_bytes((gc * qkv_dim) as usize, 0.05),
        ),
        ("blk.0.ssm_a", vec![vh], f32_id, f32_bytes(vh as usize, -0.5)),
        ("blk.0.ssm_dt.bias", vec![vh], f32_id, f32_bytes(vh as usize, 0.1)),
        ("blk.0.ssm_norm.weight", vec![gd], f32_id, f32_bytes(gd as usize, 1.0)),
        (
            "blk.0.post_attention_norm.weight",
            vec![h],
            f32_id,
            f32_bytes(h as usize, 1.0),
        ),
        (
            "blk.0.ffn_gate.weight",
            vec![h, ff],
            bf16_id,
            bf16_bytes((h * ff) as usize, 108),
        ),
        (
            "blk.0.ffn_up.weight",
            vec![h, ff],
            bf16_id,
            bf16_bytes((h * ff) as usize, 109),
        ),
        (
            "blk.0.ffn_down.weight",
            vec![ff, h],
            bf16_id,
            bf16_bytes((ff * h) as usize, 110),
        ),
        // Layer 1: Gated full attention (`attn_q` projects to `2 * nq * hd`)
        ("blk.1.attn_norm.weight", vec![h], f32_id, f32_bytes(h as usize, 1.0)),
        (
            "blk.1.attn_q.weight",
            vec![h, 2 * nq * hd],
            bf16_id,
            bf16_bytes((h * 2 * nq * hd) as usize, 111),
        ),
        (
            "blk.1.attn_k.weight",
            vec![h, nkv * hd],
            bf16_id,
            bf16_bytes((h * nkv * hd) as usize, 112),
        ),
        (
            "blk.1.attn_v.weight",
            vec![h, nkv * hd],
            bf16_id,
            bf16_bytes((h * nkv * hd) as usize, 113),
        ),
        ("blk.1.attn_q_norm.weight", vec![hd], f32_id, f32_bytes(hd as usize, 1.0)),
        ("blk.1.attn_k_norm.weight", vec![hd], f32_id, f32_bytes(hd as usize, 1.0)),
        (
            "blk.1.attn_output.weight",
            vec![nq * hd, h],
            bf16_id,
            bf16_bytes((nq * hd * h) as usize, 114),
        ),
        (
            "blk.1.post_attention_norm.weight",
            vec![h],
            f32_id,
            f32_bytes(h as usize, 1.0),
        ),
        (
            "blk.1.ffn_gate.weight",
            vec![h, ff],
            bf16_id,
            bf16_bytes((h * ff) as usize, 115),
        ),
        (
            "blk.1.ffn_up.weight",
            vec![h, ff],
            bf16_id,
            bf16_bytes((h * ff) as usize, 116),
        ),
        (
            "blk.1.ffn_down.weight",
            vec![ff, h],
            bf16_id,
            bf16_bytes((ff * h) as usize, 117),
        ),
    ];

    let tmp = TempDir::new("persist-gdn-hybrid");
    let gguf_path = write_synthetic_gguf(tmp.path(), "model.gguf", &tensors);
    let gguf = crate::gguf::Gguf::open(&gguf_path).expect("open gguf");
    let spec = qwen36_spec_from_gguf(&gguf, &cfg);
    validate_spec_gguf(&spec, &gguf).unwrap_or_else(|r| {
        panic!("GDN hybrid validation failed:\n{}", r.to_repair_prompt())
    });
    fs::write(
        tmp.path().join("lily-graph.json"),
        serde_json::to_vec_pretty(&spec).expect("spec json"),
    )
    .expect("write lily-graph.json");

    let ctx = crate::metal::MetalContext::new().expect("gpu ctx");
    let exact_opts = LoadOptions {
        cached_states: crate::kernels::state_codec::CachedStates::Exact,
        ..LoadOptions::default()
    };
    let model = GraphModel::load_locked(&ctx, tmp.path(), &exact_opts, || Ok(()))
        .expect("load GDN hybrid GraphModel");
    assert!(!model.weight_buffers().is_empty());
    let fmt = model.persistence_format().expect("persistence_format");
    assert!(!fmt.is_empty());
    assert_eq!(Some(fmt.as_str()), model.persistence_format().as_deref());

    let cap = 16usize;
    let gdn_state_bytes = vh * gd * gd * DType::F32.size() as u64;
    let gdn_conv_f32_bytes = qkv_dim * (gc - 1) * DType::F32.size() as u64;
    let gdn_conv_bf16_bytes = qkv_dim * 3 * DType::BF16.size() as u64;
    let gdn_per_copy = gdn_state_bytes + gdn_conv_f32_bytes + gdn_conv_bf16_bytes;
    let kv_bytes_per_tok = 2 * nkv * hd * DType::BF16.size() as u64;
    // The generic runner charges only growing KV in its floor. GDN copies
    // and snapshots belong to the session estimate below.
    assert_eq!(model.bytes_per_token() as u64, kv_bytes_per_tok);
    assert_eq!(
        model.cache_budget_floor(),
        Some((256 * kv_bytes_per_tok as usize).max(1 << 20))
    );
    assert_eq!(model.expert_cache_slots(), None);
    assert!(model.expert_cache_stats().is_none());
    assert!(!model.uses_single_session_expert_plan());
    assert_eq!(model.ngram_table_bytes(), None);
    assert_eq!(model.paged_storage_bytes(), 0);
    assert!(model.paged_table().is_none());
    assert_eq!(model.warm_storage(false).expect("no storage"), 0);

    let mut state = model.new_state(&ctx, cap).expect("new_state");
    assert_eq!(state.bytes() as u64, cap as u64 * kv_bytes_per_tok + gdn_per_copy);
    assert_eq!(model.session_bytes(cap, usize::MAX), Some(u64::MAX));
    let live_gdn_copies =
        if crate::engine::Speculation::max_copy_drafts(&model) > 0 { 2 } else { 1 };
    assert_eq!(
        model.session_bytes(cap, 0),
        Some(cap as u64 * kv_bytes_per_tok + live_gdn_copies * gdn_per_copy)
    );
    assert_eq!(
        model.session_bytes(cap, 1),
        Some(cap as u64 * kv_bytes_per_tok + (live_gdn_copies + 1) * gdn_per_copy)
    );

    let mut scratch = model.new_scratch_with_capacity(&ctx, cap).expect("new_scratch");
    let greedy = SamplingParams::greedy();
    let prompt = [3u32, 17, 42, 7];
    scratch.begin_request();
    model
        .prefill(
            &ctx,
            &mut state,
            &mut scratch,
            &prompt,
            Some(Draw { params: &greedy, step: 0 }),
        )
        .expect("prefill");
    assert_eq!(state.pos(), prompt.len());
    let first_tok =
        scratch.next_token().view(0, &[1]).expect("tok0").to_u32().expect("u32")[0];

    let snap = state.snapshot(&ctx).expect("snapshot");
    assert_eq!(snap.pos(), prompt.len());
    assert!(snap.bytes() > 0);
    assert_eq!(snap.bytes() as u64, gdn_per_copy);

    let mut snap_bytes = Vec::new();
    snap.write_to(&mut snap_bytes).expect("snap.write_to");
    let live = state.live_layout().expect("live_layout");
    let mut live_bytes = Vec::new();
    // SAFETY: `state` is idle and borrowed for the duration of `write_layout`.
    unsafe { write_layout(&live, &mut live_bytes, None) }.expect("write_layout");
    assert_eq!(snap_bytes, live_bytes);
    assert_eq!(snap_bytes.len() as u64, 8 + gdn_per_copy);

    let restored_snap = model
        .read_snapshot(&ctx, &mut Cursor::new(&snap_bytes))
        .expect("read_snapshot");
    assert_eq!(restored_snap.pos(), prompt.len());

    let mut prefix_bytes = Vec::new();
    state.write_prefix(prompt.len(), &mut prefix_bytes).expect("write_prefix");
    let mut restored = model.new_state(&ctx, cap).expect("restored state");
    restored
        .read_prefix(&ctx, prompt.len(), prompt.len(), &mut Cursor::new(&prefix_bytes))
        .expect("read_prefix");
    restored.restore(&ctx, &restored_snap).expect("restore");
    assert_eq!(restored.pos(), prompt.len());

    // Continue both states and confirm bit-identical logits.
    crate::engine::submit_decode(
        &model,
        &ctx,
        &mut state,
        &scratch,
        0,
        first_tok,
        Draw { params: &greedy, step: 1 },
    )
    .expect("orig decode")
    .wait()
    .expect("wait orig");
    let orig_logits = scratch.logits().to_f32().expect("orig logits");

    crate::engine::submit_decode(
        &model,
        &ctx,
        &mut restored,
        &scratch,
        0,
        first_tok,
        Draw { params: &greedy, step: 1 },
    )
    .expect("restored decode")
    .wait()
    .expect("wait restored");
    let got_logits = scratch.logits().to_f32().expect("restored logits");
    for (i, (&a, &b)) in orig_logits.iter().zip(&got_logits).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "GDN hybrid restored logit {i}");
    }

    // The source advanced past the checkpoint. A fork needs the older KV
    // prefix from that source and the GDN recurrence saved at the split.
    let mut fork = model.new_state(&ctx, cap).expect("fork state");
    assert!(state.pos() > prompt.len());
    fork.copy_prefix_from(&ctx, &state, prompt.len()).expect("copy older prefix");
    fork.restore(&ctx, &snap).expect("restore fork");
    crate::engine::submit_decode(
        &model,
        &ctx,
        &mut fork,
        &scratch,
        0,
        first_tok,
        Draw { params: &greedy, step: 1 },
    )
    .expect("fork decode")
    .wait()
    .expect("wait fork");
    let fork_logits = scratch.logits().to_f32().expect("fork logits");
    assert_eq!(orig_logits.len(), fork_logits.len());
    for (i, (&a, &b)) in orig_logits.iter().zip(&fork_logits).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "GDN hybrid fork logit {i}");
    }

    // Also exercise default CachedStates::Int8 persistence (snapshot/live_layout/read_snapshot/restore).
    let int8_model =
        GraphModel::load_locked(&ctx, tmp.path(), &LoadOptions::default(), || Ok(()))
            .expect("load GDN hybrid GraphModel (int8)");
    let gdn_snap_state_bytes = crate::kernels::state_codec::state_codec_layer_bytes(
        (vh * gd) as usize,
        gd as usize,
    ) as u64;
    let gdn_snap_int8 = gdn_snap_state_bytes + gdn_conv_f32_bytes + gdn_conv_bf16_bytes;
    assert_eq!(
        int8_model.session_bytes(cap, 1),
        Some(
            cap as u64 * kv_bytes_per_tok
                + live_gdn_copies * gdn_per_copy
                + gdn_snap_int8
        )
    );
    let mut int8_state = int8_model.new_state(&ctx, cap).expect("int8 state");
    let mut int8_sc =
        int8_model.new_scratch_with_capacity(&ctx, cap).expect("int8 scratch");
    int8_sc.begin_request();
    int8_model
        .prefill(
            &ctx,
            &mut int8_state,
            &mut int8_sc,
            &prompt,
            Some(Draw { params: &greedy, step: 0 }),
        )
        .expect("int8 prefill");
    let int8_snap = int8_state.snapshot(&ctx).expect("int8 snapshot");
    assert_eq!(int8_snap.bytes() as u64, gdn_snap_int8);
    let mut int8_snap_bytes = Vec::new();
    int8_snap.write_to(&mut int8_snap_bytes).expect("int8 snap.write_to");
    let int8_live = int8_state.live_layout().expect("int8 live_layout");
    let mut int8_live_bytes = Vec::new();
    unsafe { write_layout(&int8_live, &mut int8_live_bytes, None) }
        .expect("int8 write_layout");
    assert_eq!(int8_snap_bytes, int8_live_bytes);
    let int8_restored_snap = int8_model
        .read_snapshot(&ctx, &mut Cursor::new(&int8_snap_bytes))
        .expect("int8 read_snapshot");
    let mut int8_restored = int8_model.new_state(&ctx, cap).expect("int8 restored");
    int8_restored.restore(&ctx, &int8_restored_snap).expect("int8 restore");
    assert_eq!(int8_restored.pos(), prompt.len());
}

#[test]
fn qwen36_spec_from_gguf_metadata_and_skip_prefixes() {
    let cfg = crate::qwen36::config::Config {
        arch: crate::qwen36::config::ARCH_DENSE,
        n_layer: 2,
        hidden: 64,
        vocab: 128,
        rms_eps: 1e-5,
        n_head: 4,
        n_head_kv: 2,
        head_dim: 16,
        rope_dim: 16,
        rope_theta: 10_000.0,
        n_expert: 0,
        n_expert_used: 0,
        ff_expert: 0,
        ff_shared: 0,
        ff_dense: 128,
        gdn_k_heads: 2,
        gdn_v_heads: 4,
        gdn_dim: 16,
        gdn_conv: 4,
        recurrent: vec![true, false],
        context_length: 256,
        eos: 2,
        pad: 0,
    };
    let h = cfg.hidden as u64;
    let vocab = cfg.vocab as u64;
    let ff = cfg.ff_dense as u64;
    let nq = cfg.n_head as u64;
    let nkv = cfg.n_head_kv as u64;
    let hd = cfg.head_dim as u64;
    let qkv_dim = (2 * cfg.gdn_k_heads + cfg.gdn_v_heads) as u64 * cfg.gdn_dim as u64;
    let v_dim = cfg.gdn_v_heads as u64 * cfg.gdn_dim as u64;
    let f32_id = crate::gguf::GgmlType::F32 as u32;
    let bf16_id = crate::gguf::GgmlType::Bf16 as u32;

    let build_gguf =
        |dir: &Path, filename: &str, with_output: bool, with_nextn: bool| {
            let mut tensors = vec![
                (
                    "token_embd.weight".to_string(),
                    vec![h, vocab],
                    bf16_id,
                    bf16_bytes((h * vocab) as usize, 1),
                ),
                (
                    "output_norm.weight".to_string(),
                    vec![h],
                    f32_id,
                    f32_bytes(h as usize, 1.0),
                ),
            ];
            if with_output {
                tensors.push((
                    "output.weight".to_string(),
                    vec![h, vocab],
                    bf16_id,
                    bf16_bytes((h * vocab) as usize, 2),
                ));
            }
            tensors.extend([
                (
                    "blk.0.attn_norm.weight".to_string(),
                    vec![h],
                    f32_id,
                    f32_bytes(h as usize, 1.0),
                ),
                (
                    "blk.0.attn_qkv.weight".to_string(),
                    vec![h, qkv_dim],
                    bf16_id,
                    bf16_bytes((h * qkv_dim) as usize, 3),
                ),
                (
                    "blk.0.attn_gate.weight".to_string(),
                    vec![h, v_dim],
                    bf16_id,
                    bf16_bytes((h * v_dim) as usize, 4),
                ),
                (
                    "blk.0.ssm_alpha.weight".to_string(),
                    vec![h, cfg.gdn_v_heads as u64],
                    bf16_id,
                    bf16_bytes((h as usize) * cfg.gdn_v_heads, 5),
                ),
                (
                    "blk.0.ssm_beta.weight".to_string(),
                    vec![h, cfg.gdn_v_heads as u64],
                    bf16_id,
                    bf16_bytes((h as usize) * cfg.gdn_v_heads, 6),
                ),
                (
                    "blk.0.ssm_out.weight".to_string(),
                    vec![v_dim, h],
                    bf16_id,
                    bf16_bytes((v_dim * h) as usize, 7),
                ),
                (
                    "blk.0.ssm_conv1d.weight".to_string(),
                    vec![cfg.gdn_conv as u64, qkv_dim],
                    f32_id,
                    f32_bytes(cfg.gdn_conv * qkv_dim as usize, 0.05),
                ),
                (
                    "blk.0.ssm_a".to_string(),
                    vec![cfg.gdn_v_heads as u64],
                    f32_id,
                    f32_bytes(cfg.gdn_v_heads, -0.5),
                ),
                (
                    "blk.0.ssm_dt.bias".to_string(),
                    vec![cfg.gdn_v_heads as u64],
                    f32_id,
                    f32_bytes(cfg.gdn_v_heads, 0.1),
                ),
                (
                    "blk.0.ssm_norm.weight".to_string(),
                    vec![cfg.gdn_dim as u64],
                    f32_id,
                    f32_bytes(cfg.gdn_dim, 1.0),
                ),
                (
                    "blk.0.post_attention_norm.weight".to_string(),
                    vec![h],
                    f32_id,
                    f32_bytes(h as usize, 1.0),
                ),
                (
                    "blk.0.ffn_gate.weight".to_string(),
                    vec![h, ff],
                    bf16_id,
                    bf16_bytes((h * ff) as usize, 8),
                ),
                (
                    "blk.0.ffn_up.weight".to_string(),
                    vec![h, ff],
                    bf16_id,
                    bf16_bytes((h * ff) as usize, 9),
                ),
                (
                    "blk.0.ffn_down.weight".to_string(),
                    vec![ff, h],
                    bf16_id,
                    bf16_bytes((ff * h) as usize, 10),
                ),
                (
                    "blk.1.attn_norm.weight".to_string(),
                    vec![h],
                    f32_id,
                    f32_bytes(h as usize, 1.0),
                ),
                (
                    "blk.1.attn_q.weight".to_string(),
                    vec![h, 2 * nq * hd],
                    bf16_id,
                    bf16_bytes((h * 2 * nq * hd) as usize, 11),
                ),
                (
                    "blk.1.attn_k.weight".to_string(),
                    vec![h, nkv * hd],
                    bf16_id,
                    bf16_bytes((h * nkv * hd) as usize, 12),
                ),
                (
                    "blk.1.attn_v.weight".to_string(),
                    vec![h, nkv * hd],
                    bf16_id,
                    bf16_bytes((h * nkv * hd) as usize, 13),
                ),
                (
                    "blk.1.attn_q_norm.weight".to_string(),
                    vec![hd],
                    f32_id,
                    f32_bytes(hd as usize, 1.0),
                ),
                (
                    "blk.1.attn_k_norm.weight".to_string(),
                    vec![hd],
                    f32_id,
                    f32_bytes(hd as usize, 1.0),
                ),
                (
                    "blk.1.attn_output.weight".to_string(),
                    vec![nq * hd, h],
                    bf16_id,
                    bf16_bytes((nq * hd * h) as usize, 14),
                ),
                (
                    "blk.1.post_attention_norm.weight".to_string(),
                    vec![h],
                    f32_id,
                    f32_bytes(h as usize, 1.0),
                ),
                (
                    "blk.1.ffn_gate.weight".to_string(),
                    vec![h, ff],
                    bf16_id,
                    bf16_bytes((h * ff) as usize, 15),
                ),
                (
                    "blk.1.ffn_up.weight".to_string(),
                    vec![h, ff],
                    bf16_id,
                    bf16_bytes((h * ff) as usize, 16),
                ),
                (
                    "blk.1.ffn_down.weight".to_string(),
                    vec![ff, h],
                    bf16_id,
                    bf16_bytes((ff * h) as usize, 17),
                ),
            ]);
            if with_nextn {
                tensors.push((
                    format!("blk.{}.nextn.eh_proj.weight", cfg.n_layer),
                    vec![h, h],
                    bf16_id,
                    bf16_bytes((h * h) as usize, 18),
                ));
            }
            let refs: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = tensors
                .iter()
                .map(|(n, d, t, b)| (n.as_str(), d.clone(), *t, b.clone()))
                .collect();
            let path = write_synthetic_gguf(dir, filename, &refs);
            crate::gguf::Gguf::open(&path).expect("open synthetic qwen36 gguf")
        };

    let assert_common_ops = |spec: &ModelGraphSpec| {
        let attn = &spec.layer_templates["full_attn"];
        assert!(attn.iter().any(|op| matches!(
            op,
            GraphOp::Linear { weight, output, out_features, .. }
                if weight == "blk.{layer}.attn_q"
                    && output == "qg"
                    && *out_features == 2 * cfg.n_head * cfg.head_dim
        )));
        assert!(attn.iter().any(|op| matches!(
            op,
            GraphOp::SplitQGate { input, q, gate, num_q_heads, head_dim }
                if input == "qg"
                    && q == "q"
                    && gate == "q_gate"
                    && *num_q_heads == cfg.n_head
                    && *head_dim == cfg.head_dim
        )));
        assert!(attn.iter().any(|op| matches!(
            op,
            GraphOp::GqaAttention { gate, .. } if gate.as_deref() == Some("q_gate")
        )));

        let gdn = &spec.layer_templates["gdn"];
        assert!(gdn.iter().any(|op| matches!(
            op,
            GraphOp::GdnBlock { ssm_a_is_neg_exp: true, tiled_key_heads: true, .. }
        )));
    };

    let tmp = TempDir::new("qwen36-spec-from-gguf");

    // 1. Untied embeddings (output.weight present) and no extra NextN/MTP block.
    let g_untied = build_gguf(tmp.path(), "untied.gguf", true, false);
    let spec_untied = qwen36_spec_from_gguf(&g_untied, &cfg);
    assert_common_ops(&spec_untied);
    assert!(!spec_untied.dims.tie_word_embeddings);
    assert_eq!(spec_untied.embeddings.lm_head.as_deref(), Some("output"));
    assert!(spec_untied.skip_prefixes.is_empty());
    let val_untied = validate_spec_gguf(&spec_untied, &g_untied).unwrap_or_else(|r| {
        panic!("untied qwen36 validation failed:\n{}", r.to_repair_prompt())
    });
    assert_eq!(val_untied.skipped_tensors, 0);

    // 2. Tied embeddings (output.weight absent) plus embedded NextN block at blk.{n_layer}.*.
    let g_tied = build_gguf(tmp.path(), "tied-nextn.gguf", false, true);
    let spec_tied = qwen36_spec_from_gguf(&g_tied, &cfg);
    assert_common_ops(&spec_tied);
    assert!(spec_tied.dims.tie_word_embeddings);
    assert_eq!(spec_tied.embeddings.lm_head, None);
    let mtp_prefix = format!("blk.{}.", cfg.n_layer);
    assert_eq!(spec_tied.skip_prefixes, vec![mtp_prefix]);
    let val_tied = validate_spec_gguf(&spec_tied, &g_tied).unwrap_or_else(|r| {
        panic!("tied qwen36 validation failed:\n{}", r.to_repair_prompt())
    });
    assert_eq!(val_tied.skipped_tensors, 1);
}

#[test]
fn validate_rejects_zero_sliding_window() {
    let dir = TempDir::new("validate-zero-swa");
    let mut spec = example_llama_spec();
    spec.dims.vocab_size = 128;
    spec.dims.max_position_embeddings = 64;
    if let Some(ops) = spec.layer_templates.get_mut("dense") {
        for op in ops.iter_mut() {
            if let GraphOp::GqaAttention { sliding_window, .. } = op {
                *sliding_window = Some(0);
            }
        }
    }

    build_synthetic_llama_dir(dir.path(), &spec, 4, 4, 4, 4, 4);
    let ckpt = Checkpoint::open(dir.path()).expect("open");
    let report = validate_spec(&spec, &ckpt)
        .expect_err("sliding_window = Some(0) must fail validation");
    let prompt = report.to_repair_prompt();
    assert!(
        !prompt.is_empty() && prompt.contains("sliding_window"),
        "expected sliding_window diagnostic:\n{prompt}"
    );
}

#[test]
fn persistence_format_changes_when_spec_semantics_change() {
    use crate::engine::{LoadOptions, Persistence};

    let dir = TempDir::new("persist-fmt-semantics");
    let mut spec = example_llama_spec();
    spec.dims.vocab_size = 128;
    spec.dims.max_position_embeddings = 64;
    spec.rope.theta = 10_000.0;

    build_synthetic_llama_dir(dir.path(), &spec, 4, 4, 4, 8, 8);
    fs::write(
        dir.path().join("config.json"),
        serde_json::to_vec_pretty(
            &json!({ "model_type": "custom_fmt_semantics_test" }),
        )
        .expect("cfg"),
    )
    .expect("write config");
    fs::write(
        dir.path().join("lily-graph.json"),
        serde_json::to_vec_pretty(&spec).expect("spec"),
    )
    .expect("write lily-graph.json");

    let ctx = crate::metal::MetalContext::new().expect("gpu ctx");
    let model1 =
        GraphModel::load_locked(&ctx, dir.path(), &LoadOptions::default(), || Ok(()))
            .expect("load model1");
    let fmt1 = model1.persistence_format().expect("fmt1");
    drop(model1);

    // Mutate a semantic field that does not alter weights or KV/GDN cache shapes.
    spec.rope.theta = 500_000.0;
    fs::write(
        dir.path().join("lily-graph.json"),
        serde_json::to_vec_pretty(&spec).expect("updated spec"),
    )
    .expect("rewrite lily-graph.json");

    let model2 =
        GraphModel::load_locked(&ctx, dir.path(), &LoadOptions::default(), || Ok(()))
            .expect("load model2");
    let fmt2 = model2.persistence_format().expect("fmt2");
    assert_ne!(
        fmt1, fmt2,
        "persistence_format must change when spec.rope.theta changes"
    );
}

#[test]
fn sliding_window_and_logit_softcap_runner_matches_cpu_reference() {
    let dir = TempDir::new("swa-softcap-parity");
    let h = 256usize;
    let inter = 512usize;
    let nq = 4usize;
    let nkv = 2usize;
    let hd = 64usize;
    let vocab = 128usize;
    let nl = 2usize;

    let mut spec = example_llama_spec();
    spec.dims.vocab_size = vocab;
    spec.dims.hidden_size = h;
    spec.dims.intermediate_size = inter;
    spec.dims.num_attention_heads = nq;
    spec.dims.num_key_value_heads = nkv;
    spec.dims.head_dim = hd;
    spec.dims.num_layers = nl;
    spec.dims.max_position_embeddings = 64;

    let base_ops = spec.layer_templates.remove("dense").expect("dense template");
    let mut l0_ops = base_ops.clone();
    for op in &mut l0_ops {
        if let GraphOp::GqaAttention { sliding_window, logit_softcap, .. } = op {
            *sliding_window = Some(3);
            *logit_softcap = None;
        }
    }
    let mut l1_ops = base_ops;
    for op in &mut l1_ops {
        if let GraphOp::GqaAttention { sliding_window, logit_softcap, .. } = op {
            *sliding_window = Some(4);
            *logit_softcap = Some(15.0);
        }
    }
    spec.layer_templates.insert("swa_l0".into(), l0_ops);
    spec.layer_templates.insert("swa_cap_l1".into(), l1_ops);
    spec.layer_schedule = vec!["swa_l0".into(), "swa_cap_l1".into()];

    let mut rng = StdRng::seed_from_u64(0x5A1A_C490);
    fn rand_bf16(rng: &mut StdRng, n: usize, mag: f32) -> Vec<f32> {
        (0..n).map(|_| bf16::from_f32(rng.gen_range(-mag..mag)).to_f32()).collect()
    }
    let mut entries = Vec::new();
    let embed = rand_bf16(&mut rng, vocab * h, 0.25);
    push_bf16(&mut entries, "model.embed_tokens.weight", vec![vocab, h], &embed);
    let final_norm: Vec<f32> =
        (0..h).map(|_| bf16::from_f32(rng.gen_range(0.8..1.2)).to_f32()).collect();
    push_bf16(&mut entries, "model.norm.weight", vec![h], &final_norm);
    let lm_head = rand_bf16(&mut rng, vocab * h, 0.12);
    push_bf16(&mut entries, "lm_head.weight", vec![vocab, h], &lm_head);

    let mut layers = Vec::with_capacity(nl);
    for l in 0..nl {
        let in_norm: Vec<f32> =
            (0..h).map(|_| bf16::from_f32(rng.gen_range(0.8..1.2)).to_f32()).collect();
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.input_layernorm.weight", l),
            vec![h],
            &in_norm,
        );
        // Slightly larger Q/K magnitudes keep layer 1's pre-softcap scores near
        // or above +/-15 so logit_softcap clamping materially affects the output.
        let q = rand_bf16(&mut rng, nq * hd * h, 0.25);
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.self_attn.q_proj.weight", l),
            vec![nq * hd, h],
            &q,
        );
        let k = rand_bf16(&mut rng, nkv * hd * h, 0.25);
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.self_attn.k_proj.weight", l),
            vec![nkv * hd, h],
            &k,
        );
        let v = rand_bf16(&mut rng, nkv * hd * h, 0.12);
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.self_attn.v_proj.weight", l),
            vec![nkv * hd, h],
            &v,
        );
        let o = rand_bf16(&mut rng, h * nq * hd, 0.12);
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.self_attn.o_proj.weight", l),
            vec![h, nq * hd],
            &o,
        );
        let post_norm: Vec<f32> =
            (0..h).map(|_| bf16::from_f32(rng.gen_range(0.8..1.2)).to_f32()).collect();
        push_bf16(
            &mut entries,
            expand_layer_template(
                "model.layers.{layer}.post_attention_layernorm.weight",
                l,
            ),
            vec![h],
            &post_norm,
        );
        let gate = rand_bf16(&mut rng, inter * h, 0.1);
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.mlp.gate_proj.weight", l),
            vec![inter, h],
            &gate,
        );
        let up = rand_bf16(&mut rng, inter * h, 0.1);
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.mlp.up_proj.weight", l),
            vec![inter, h],
            &up,
        );
        let down = rand_bf16(&mut rng, h * inter, 0.1);
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.mlp.down_proj.weight", l),
            vec![h, inter],
            &down,
        );
        layers.push(SynthLayerWeights {
            in_norm,
            q,
            q_bias: None,
            q_norm: None,
            k,
            k_norm: None,
            v,
            o,
            post_norm,
            gate,
            gate_bias: None,
            up,
            down,
        });
    }
    let weights = SynthModelWeights { embed, final_norm, lm_head, layers };
    write_safetensors_dir(dir.path(), None, &entries);

    let ckpt = Checkpoint::open(dir.path()).expect("open swa ckpt");
    let _ = validate_spec(&spec, &ckpt)
        .unwrap_or_else(|r| panic!("swa validation failed:\n{}", r.to_repair_prompt()));
    let opt = optimize_spec(&spec, &ckpt);

    let ctx = runner_context();
    let mut runner = GraphRunner::load(ctx, dir.path(), &opt).expect("load runner");

    // 1. 2-token prefill (within window=3 and window=4), then 4 decode steps
    //    crossing both window=3 (layer 0) and window=4 (layer 1).
    let seq = [3u32, 17, 42, 7, 11, 23];
    let mut cpu = CpuRefModel::new(&spec, &weights);
    let gpu_prefill2 = runner.prefill(&seq[..2]).expect("gpu prefill 2");
    let cpu_prefill2 = cpu.forward(&seq[..2]);
    assert_logits_close("swa_softcap_prefill2", &gpu_prefill2, &cpu_prefill2);

    for (step, &tok) in seq[2..].iter().enumerate() {
        let gpu_step = runner.decode_step(tok).expect("gpu decode");
        let cpu_step = cpu.forward(&[tok]);
        assert_logits_close(
            &format!("swa_softcap_decode[{step}]"),
            &gpu_step,
            &cpu_step,
        );
    }

    // 2. Full 6-token prefill from reset exercises both masked and unmasked rows.
    runner.reset();
    let mut cpu_full = CpuRefModel::new(&spec, &weights);
    let gpu_prefill6 = runner.prefill(&seq).expect("gpu prefill 6");
    let cpu_prefill6 = cpu_full.forward(&seq);
    assert_logits_close("swa_softcap_prefill6", &gpu_prefill6, &cpu_prefill6);
}

#[test]
fn tiled_gdn_gpu_prefill_and_decode_match_cpu_reference() {
    let h = 256usize;
    let inter = 512usize;
    let vocab = 64usize;
    let k_heads = 2usize;
    let v_heads = 4usize;
    let gd = 128usize;
    let gc = 4usize;
    let eps = 1e-5f32;
    let qkv_dim = (2 * k_heads + v_heads) * gd;
    let v_dim = v_heads * gd;
    let k_dim = k_heads * gd;

    let mut rng = StdRng::seed_from_u64(0x6D17_1136);
    fn rand_bf16(rng: &mut StdRng, n: usize, mag: f32) -> (Vec<f32>, Vec<u8>) {
        let vals: Vec<bf16> =
            (0..n).map(|_| bf16::from_f32(rng.gen_range(-mag..mag))).collect();
        let f32s = vals.iter().map(|v| v.to_f32()).collect();
        let bytes = bytemuck::cast_slice(&vals).to_vec();
        (f32s, bytes)
    }
    fn rand_f32(rng: &mut StdRng, n: usize, lo: f32, hi: f32) -> (Vec<f32>, Vec<u8>) {
        let vals: Vec<f32> = (0..n).map(|_| rng.gen_range(lo..hi)).collect();
        let bytes = bytemuck::cast_slice(&vals).to_vec();
        (vals, bytes)
    }

    let (embed, embed_b) = rand_bf16(&mut rng, vocab * h, 0.2);
    let (final_norm, final_norm_b) = rand_f32(&mut rng, h, 0.8, 1.2);
    let (lm_head, lm_head_b) = rand_bf16(&mut rng, vocab * h, 0.12);

    let (attn_norm, attn_norm_b) = rand_f32(&mut rng, h, 0.8, 1.2);
    let (qkv_w, qkv_w_b) = rand_bf16(&mut rng, qkv_dim * h, 0.12);
    let (gate_w, gate_w_b) = rand_bf16(&mut rng, v_dim * h, 0.12);
    let (alpha_w, alpha_w_b) = rand_bf16(&mut rng, v_heads * h, 0.15);
    let (beta_w, beta_w_b) = rand_bf16(&mut rng, v_heads * h, 0.15);
    let (out_w, out_w_b) = rand_bf16(&mut rng, h * v_dim, 0.12);
    // Channel-major [4, qkv_dim] GGUF dims (`conv_raw[ch * 4 + k]`), matching
    // `qwen36::gdn` and `qwen36::gdn_step`.
    let (conv_w_ck, conv_w_b) = rand_f32(&mut rng, qkv_dim * gc, -0.3, 0.3);
    let ssm_a = vec![-0.35f32, -0.75f32, -0.20f32, -0.55f32];
    let ssm_a_b = bytemuck::cast_slice(&ssm_a).to_vec();
    let dt_bias = vec![0.15f32, -0.25f32, 0.30f32, -0.10f32];
    let dt_bias_b = bytemuck::cast_slice(&dt_bias).to_vec();
    let (ssm_norm, ssm_norm_b) = rand_f32(&mut rng, gd, 0.8, 1.2);

    let (post_norm, post_norm_b) = rand_f32(&mut rng, h, 0.8, 1.2);
    let (ffn_gate_w, ffn_gate_w_b) = rand_bf16(&mut rng, inter * h, 0.1);
    let (ffn_up_w, ffn_up_w_b) = rand_bf16(&mut rng, inter * h, 0.1);
    let (ffn_down_w, ffn_down_w_b) = rand_bf16(&mut rng, h * inter, 0.1);

    let f32_id = crate::gguf::GgmlType::F32 as u32;
    let bf16_id = crate::gguf::GgmlType::Bf16 as u32;
    let tensors = vec![
        ("token_embd.weight", vec![h as u64, vocab as u64], bf16_id, embed_b),
        ("output_norm.weight", vec![h as u64], f32_id, final_norm_b),
        ("output.weight", vec![h as u64, vocab as u64], bf16_id, lm_head_b),
        ("blk.0.attn_norm.weight", vec![h as u64], f32_id, attn_norm_b),
        ("blk.0.attn_qkv.weight", vec![h as u64, qkv_dim as u64], bf16_id, qkv_w_b),
        ("blk.0.attn_gate.weight", vec![h as u64, v_dim as u64], bf16_id, gate_w_b),
        ("blk.0.ssm_alpha.weight", vec![h as u64, v_heads as u64], bf16_id, alpha_w_b),
        ("blk.0.ssm_beta.weight", vec![h as u64, v_heads as u64], bf16_id, beta_w_b),
        ("blk.0.ssm_out.weight", vec![v_dim as u64, h as u64], bf16_id, out_w_b),
        ("blk.0.ssm_conv1d.weight", vec![gc as u64, qkv_dim as u64], f32_id, conv_w_b),
        ("blk.0.ssm_a", vec![v_heads as u64], f32_id, ssm_a_b),
        ("blk.0.ssm_dt.bias", vec![v_heads as u64], f32_id, dt_bias_b),
        ("blk.0.ssm_norm.weight", vec![gd as u64], f32_id, ssm_norm_b),
        ("blk.0.post_attention_norm.weight", vec![h as u64], f32_id, post_norm_b),
        ("blk.0.ffn_gate.weight", vec![h as u64, inter as u64], bf16_id, ffn_gate_w_b),
        ("blk.0.ffn_up.weight", vec![h as u64, inter as u64], bf16_id, ffn_up_w_b),
        ("blk.0.ffn_down.weight", vec![inter as u64, h as u64], bf16_id, ffn_down_w_b),
    ];

    let ops = vec![
        GraphOp::RmsNorm {
            input: "x".into(),
            output: "h".into(),
            weight: "blk.{layer}.attn_norm.weight".into(),
            eps,
            zero_centered: false,
        },
        GraphOp::GdnBlock {
            input: "h".into(),
            output: "gdn_out".into(),
            qkv_weight: "blk.{layer}.attn_qkv.weight".into(),
            gate_weight: "blk.{layer}.attn_gate.weight".into(),
            alpha_weight: "blk.{layer}.ssm_alpha.weight".into(),
            beta_weight: "blk.{layer}.ssm_beta.weight".into(),
            out_weight: "blk.{layer}.ssm_out.weight".into(),
            conv_weight: "blk.{layer}.ssm_conv1d.weight".into(),
            ssm_a: "blk.{layer}.ssm_a".into(),
            dt_bias: "blk.{layer}.ssm_dt.bias".into(),
            norm_weight: "blk.{layer}.ssm_norm.weight".into(),
            k_heads,
            v_heads,
            head_dim: gd,
            conv_kernel: gc,
            eps,
            ssm_a_is_neg_exp: true,
            tiled_key_heads: true,
            gate_sigmoid: false,
        },
        GraphOp::Add { a: "x".into(), b: "gdn_out".into(), output: "x".into() },
        GraphOp::RmsNorm {
            input: "x".into(),
            output: "h".into(),
            weight: "blk.{layer}.post_attention_norm.weight".into(),
            eps,
            zero_centered: false,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "gate".into(),
            weight: "blk.{layer}.ffn_gate".into(),
            bias: None,
            out_features: inter,
            in_features: h,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "up".into(),
            weight: "blk.{layer}.ffn_up".into(),
            bias: None,
            out_features: inter,
            in_features: h,
        },
        GraphOp::SiluMul { gate: "gate".into(), up: "up".into(), output: "act".into() },
        GraphOp::Linear {
            input: "act".into(),
            output: "ffn_out".into(),
            weight: "blk.{layer}.ffn_down".into(),
            bias: None,
            out_features: h,
            in_features: inter,
        },
        GraphOp::Add { a: "x".into(), b: "ffn_out".into(), output: "x".into() },
    ];
    let mut layer_templates = BTreeMap::new();
    layer_templates.insert("gdn".into(), ops);
    let spec = ModelGraphSpec {
        schema_version: SCHEMA_VERSION,
        name: "synthetic_tiled_gdn".into(),
        arch_family: "synthetic_tiled_gdn".into(),
        stream_topology: crate::graph_ir::StreamTopology::SingleStream,
        dims: ModelDims {
            vocab_size: vocab,
            hidden_size: h,
            num_layers: 1,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            intermediate_size: inter,
            rms_norm_eps: eps,
            max_position_embeddings: 64,
            eos_token_ids: vec![2],
            tie_word_embeddings: false,
        },
        rope: RopeSpec {
            theta: 10_000.0,
            partial_rotary_factor: 1.0,
            traditional: false,
        },
        embeddings: EmbeddingsSpec {
            embed_tokens: "token_embd.weight".into(),
            final_norm: "output_norm.weight".into(),
            final_norm_zero_centered: false,
            lm_head: Some("output".into()),
            logit_scale: None,
            logit_softcap: None,
            embed_scale: None,
            embed_norm_eps: None,
            logits_bf16: false,
        },
        skip_prefixes: vec![],
        layer_templates,
        layer_schedule: vec!["gdn".into()],
    };

    let tmp = TempDir::new("tiled-gdn-parity");
    let gguf_path = write_synthetic_gguf(tmp.path(), "model.gguf", &tensors);
    let gguf = crate::gguf::Gguf::open(&gguf_path).expect("open gguf");
    validate_spec_gguf(&spec, &gguf).unwrap_or_else(|r| {
        panic!("tiled GDN validation failed:\n{}", r.to_repair_prompt())
    });

    // f32 CPU reference matching `src/kernels/vulkan/qwen36.comp` (`qwen36_gdn_*`).
    let silu = |v: f32| v / (1.0 + (-v).exp());
    let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
    let scale = (gd as f32).sqrt().recip();
    let cpu_forward =
        |tokens: &[u32], state: &mut Vec<f32>, conv_win: &mut Vec<f32>| -> Vec<f32> {
            let m = tokens.len();
            let mut x = vec![0.0f32; m * h];
            for (r, &tok) in tokens.iter().enumerate() {
                let t = tok as usize;
                x[r * h..(r + 1) * h].copy_from_slice(&embed[t * h..(t + 1) * h]);
            }
            let norm1 = cpu_rmsnorm_rows(&x, &attn_norm, h, eps);
            let qkv = cpu_matmul_nt(&norm1, &qkv_w, m, qkv_dim, h);
            let gate = cpu_matmul_nt(&norm1, &gate_w, m, v_dim, h);
            let alpha = cpu_matmul_nt(&norm1, &alpha_w, m, v_heads, h);
            let beta_raw = cpu_matmul_nt(&norm1, &beta_w, m, v_heads, h);

            let mut y = vec![0.0f32; m * v_dim];
            for t in 0..m {
                let mut conv_out = vec![0.0f32; qkv_dim];
                for ch in 0..qkv_dim {
                    let x0 = conv_win[ch];
                    let x1 = conv_win[qkv_dim + ch];
                    let x2 = conv_win[2 * qkv_dim + ch];
                    let xn = qkv[t * qkv_dim + ch];
                    let acc = x0 * conv_w_ck[ch * gc]
                        + x1 * conv_w_ck[ch * gc + 1]
                        + x2 * conv_w_ck[ch * gc + 2]
                        + xn * conv_w_ck[ch * gc + 3];
                    conv_out[ch] = silu(acc);
                    conv_win[ch] = x1;
                    conv_win[qkv_dim + ch] = x2;
                    conv_win[2 * qkv_dim + ch] = xn;
                }

                let q_all = &conv_out[..k_dim];
                let k_all = &conv_out[k_dim..2 * k_dim];
                let v_all = &conv_out[2 * k_dim..];

                for vh in 0..v_heads {
                    // Tiled head order in `qwen36.comp`: `const uint kh = h % HK;`.
                    let kh = vh % k_heads;
                    let qs = &q_all[kh * gd..(kh + 1) * gd];
                    let ks = &k_all[kh * gd..(kh + 1) * gd];
                    let qq: f32 = qs.iter().map(|v| v * v).sum();
                    let kk: f32 = ks.iter().map(|v| v * v).sum();
                    let q_inv = (qq + eps).sqrt().recip();
                    let k_inv = (kk + eps).sqrt().recip();
                    let qn: Vec<f32> = qs.iter().map(|&v| v * q_inv).collect();
                    let kn: Vec<f32> = ks.iter().map(|&v| v * k_inv).collect();

                    let ax = alpha[t * v_heads + vh] + dt_bias[vh];
                    let sp = if ax > 20.0 { ax } else { (1.0 + ax.exp()).ln() };
                    let decay = (sp * ssm_a[vh]).exp();
                    let beta = sigmoid(beta_raw[t * v_heads + vh]);

                    let mat = &mut state[vh * gd * gd..(vh + 1) * gd * gd];
                    let mut head_out = vec![0.0f32; gd];
                    for j in 0..gd {
                        let col = &mut mat[j * gd..(j + 1) * gd];
                        let mut kv = 0.0f32;
                        for i in 0..gd {
                            col[i] *= decay;
                            kv += col[i] * kn[i];
                        }
                        let d = (v_all[vh * gd + j] - kv) * beta;
                        let mut o = 0.0f32;
                        for i in 0..gd {
                            col[i] += kn[i] * d;
                            o += col[i] * qn[i];
                        }
                        head_out[j] = o * scale;
                    }

                    let ss: f32 = head_out.iter().map(|v| v * v).sum();
                    let norm_inv = (ss / gd as f32 + eps).sqrt().recip();
                    let base = t * v_dim + vh * gd;
                    for j in 0..gd {
                        y[base + j] = (head_out[j] * norm_inv * ssm_norm[j])
                            * silu(gate[base + j]);
                    }
                }
            }

            let gdn_out = cpu_matmul_nt(&y, &out_w, m, h, v_dim);
            for i in 0..x.len() {
                x[i] += gdn_out[i];
            }
            let norm2 = cpu_rmsnorm_rows(&x, &post_norm, h, eps);
            let ffn_gate = cpu_matmul_nt(&norm2, &ffn_gate_w, m, inter, h);
            let ffn_up = cpu_matmul_nt(&norm2, &ffn_up_w, m, inter, h);
            let act: Vec<f32> =
                ffn_gate.iter().zip(&ffn_up).map(|(&g, &u)| silu(g) * u).collect();
            let ffn_out = cpu_matmul_nt(&act, &ffn_down_w, m, h, inter);
            for i in 0..x.len() {
                x[i] += ffn_out[i];
            }
            let last = &x[(m - 1) * h..m * h];
            let normed = cpu_rmsnorm_rows(last, &final_norm, h, eps);
            cpu_matmul_nt(&normed, &lm_head, 1, vocab, h)
        };

    let ctx = runner_context();
    #[cfg(target_os = "linux")]
    let expected_dequant_bytes = if ctx.matrix_units() || ctx.matrix16_int8() {
        qkv_dim * h * 2
    } else {
        2 // One BF16 placeholder.
    };
    let mut runner =
        GraphRunner::load_gguf(ctx, &gguf, &spec, 64).expect("load tiled GDN runner");
    #[cfg(target_os = "linux")]
    assert_eq!(runner.dequant_scratch_bytes(), expected_dequant_bytes);

    // 1. 6-token prefill (m = 6 > 4, exercising `qwen36::gdn`) + 2 decode steps
    //    (m = 1 <= 4, exercising `qwen36::gdn_step` + `qwen36::gdn_conv_window`).
    let seq = [3u32, 17, 42, 7, 11, 23, 5, 19];
    let mut state_p = vec![0.0f32; v_heads * gd * gd];
    let mut conv_p = vec![0.0f32; (gc - 1) * qkv_dim];
    let gpu_prefill = runner.prefill(&seq[..6]).expect("gpu tiled gdn prefill 6");
    let cpu_prefill = cpu_forward(&seq[..6], &mut state_p, &mut conv_p);
    assert_logits_close("tiled_gdn_prefill6_vs_cpu", &gpu_prefill, &cpu_prefill);
    // All four projections are GGUF. Only the BF16 placeholder is needed.
    assert_eq!(runner.tiled_proj_scratch_elems(), Some(1));

    let mut gpu_prefill_decodes = Vec::with_capacity(2);
    for (step, &tok) in seq[6..].iter().enumerate() {
        let gpu_step = runner.decode_step(tok).expect("gpu tiled gdn decode");
        let cpu_step = cpu_forward(&[tok], &mut state_p, &mut conv_p);
        assert_logits_close(
            &format!("tiled_gdn_prefill_decode[{step}]_vs_cpu"),
            &gpu_step,
            &cpu_step,
        );
        gpu_prefill_decodes.push(gpu_step);
    }

    // 2. Token-by-token run (6 x m=1 + 2 x m=1) matches both CPU ref and prefill path.
    runner.reset();
    let mut state_s = vec![0.0f32; v_heads * gd * gd];
    let mut conv_s = vec![0.0f32; (gc - 1) * qkv_dim];
    let mut gpu_last = runner.prefill(&seq[..1]).expect("gpu tiled gdn prefill 1");
    let mut cpu_last = cpu_forward(&seq[..1], &mut state_s, &mut conv_s);
    assert_logits_close("tiled_gdn_step[0]_vs_cpu", &gpu_last, &cpu_last);
    for (idx, &tok) in seq[1..].iter().enumerate() {
        let step = idx + 1;
        gpu_last = runner.decode_step(tok).expect("gpu tiled gdn step");
        cpu_last = cpu_forward(&[tok], &mut state_s, &mut conv_s);
        assert_logits_close(
            &format!("tiled_gdn_step[{step}]_vs_cpu"),
            &gpu_last,
            &cpu_last,
        );
        if step == 5 {
            assert_logits_close("tiled_gdn_step5_vs_prefill6", &gpu_last, &gpu_prefill);
        } else if step >= 6 {
            assert_logits_close(
                &format!("tiled_gdn_step{step}_vs_prefill_decode"),
                &gpu_last,
                &gpu_prefill_decodes[step - 6],
            );
        }
    }
}

fn verify_batch_matches_solo(
    ctx: &crate::metal::MetalContext,
    model: &GraphModel,
    prompts: &[&[u32]],
    label: &str,
) {
    use crate::engine::{
        BatchRow, DecodeStateApi, Draw, LanguageModel, Prefill, Scheduling, ScratchApi,
    };
    use crate::kernels::sample::SamplingParams;

    let greedy = SamplingParams::greedy();
    let cap = 32usize;
    let mut solo_sc = model.new_scratch_with_capacity(ctx, cap).expect("solo scratch");
    let mut batch_sc =
        model.new_scratch_with_capacity(ctx, cap).expect("batch scratch");

    let mut sessions = Vec::with_capacity(prompts.len());
    let mut first_tokens = Vec::with_capacity(prompts.len());
    let mut expected = Vec::with_capacity(prompts.len());

    for (i, &prompt) in prompts.iter().enumerate() {
        let mut st = model.new_state(ctx, cap).expect("session state");
        let mut ref_st = model.new_state(ctx, cap).expect("ref state");
        solo_sc.begin_request();
        model
            .prefill(
                ctx,
                &mut st,
                &mut solo_sc,
                prompt,
                Some(Draw { params: &greedy, step: 0 }),
            )
            .expect("prefill session");
        let first_tok = solo_sc
            .next_token()
            .view(0, &[1])
            .expect("tok0 view")
            .to_u32()
            .expect("tok0 u32")[0];
        let snap = st.snapshot(ctx).expect("snapshot");
        ref_st.copy_prefix_from(ctx, &st, prompt.len()).expect("copy prefix");
        ref_st.restore(ctx, &snap).expect("restore ref");

        // Independent single-session decode reference for 4 steps.
        let mut ref_draws = Vec::with_capacity(4);
        let mut slot = 0usize;
        let mut cur_tok = first_tok;
        for step in 1..=4usize {
            crate::engine::submit_decode(
                model,
                ctx,
                &mut ref_st,
                &solo_sc,
                slot,
                cur_tok,
                Draw { params: &greedy, step },
            )
            .unwrap_or_else(|e| panic!("{label} solo s{i} step {step}: {e}"))
            .wait()
            .expect("wait solo");
            slot = 1 - slot;
            cur_tok = solo_sc
                .next_token()
                .view(slot, &[1])
                .expect("draw view")
                .to_u32()
                .expect("draw u32")[0];
            ref_draws.push(cur_tok);
        }
        assert_eq!(ref_st.pos(), prompt.len() + 4);

        sessions.push(st);
        first_tokens.push(first_tok);
        expected.push(ref_draws);
    }

    // Steps 1..=2 via `decode_rows`.
    let mut cur_tokens = first_tokens;
    for step in 1..=2usize {
        let mut rows: Vec<_> = sessions
            .iter_mut()
            .enumerate()
            .map(|(i, state)| BatchRow {
                state,
                token: cur_tokens[i],
                draw: Draw { params: &greedy, step },
                slot: i,
            })
            .collect();
        let draws = model
            .decode_rows(ctx, &mut batch_sc, &mut rows)
            .unwrap_or_else(|e| panic!("{label} decode_rows step {step}: {e}"));
        assert_eq!(draws.len(), prompts.len());
        for (i, &tok) in draws.iter().enumerate() {
            assert_eq!(
                tok,
                expected[i][step - 1],
                "{label} decode_rows session {i} step {step}"
            );
            assert_eq!(sessions[i].pos(), prompts[i].len() + step);
        }
        cur_tokens = draws;
    }

    // Steps 3..=4 via pipelined `commit_rows` + `park_rows` + `finish_rows` +
    // `release_rows` + `finish_rows`.
    let mut rows: Vec<_> = sessions
        .iter_mut()
        .enumerate()
        .map(|(i, state)| BatchRow {
            state,
            token: cur_tokens[i],
            draw: Draw { params: &greedy, step: 3 },
            slot: i,
        })
        .collect();
    let step3 = model
        .commit_rows(ctx, &mut batch_sc, &mut rows, false)
        .unwrap_or_else(|e| panic!("{label} commit_rows step 3: {e}"));
    for row in &mut rows {
        row.token = u32::MAX;
        row.draw.step = 4;
    }
    let mut step4 = model
        .park_rows(ctx, &batch_sc, &mut rows, &step3, false)
        .unwrap_or_else(|e| panic!("{label} park_rows step 4: {e}"));
    assert!(step4.is_parked());
    let (draws3, _) = model
        .finish_rows(&batch_sc, step3)
        .unwrap_or_else(|e| panic!("{label} finish_rows step 3: {e}"));
    assert_eq!(draws3.len(), prompts.len());
    for (i, row) in rows.iter_mut().enumerate() {
        assert_eq!(draws3[i], expected[i][2], "{label} commit_rows session {i} step 3");
        row.token = draws3[i];
    }
    model
        .release_rows(&batch_sc, &mut step4, &mut rows)
        .unwrap_or_else(|e| panic!("{label} release_rows step 4: {e}"));
    assert!(!step4.is_parked());
    let (draws4, _) = model
        .finish_rows(&batch_sc, step4)
        .unwrap_or_else(|e| panic!("{label} finish_rows step 4: {e}"));
    assert_eq!(draws4.len(), prompts.len());
    for (i, &tok) in draws4.iter().enumerate() {
        assert_eq!(tok, expected[i][3], "{label} parked step 4 session {i}");
        assert_eq!(sessions[i].pos(), prompts[i].len() + 4);
    }
}

#[test]
fn graph_model_continuous_batching_pure_attention() {
    use crate::engine::{Capabilities, LoadOptions, Scheduling};

    let dir = TempDir::new("batch-pure-attn");
    let mut spec = example_llama_spec();
    spec.dims.vocab_size = 128;
    spec.dims.hidden_size = 256;
    spec.dims.intermediate_size = 512;
    spec.dims.num_attention_heads = 4;
    spec.dims.num_key_value_heads = 2;
    spec.dims.head_dim = 64;
    spec.dims.max_position_embeddings = 64;

    let mut rng = StdRng::seed_from_u64(1234);
    let h = spec.dims.hidden_size;
    let vocab = spec.dims.vocab_size;
    let inter = spec.dims.intermediate_size;
    let nq = spec.dims.num_attention_heads;
    let nkv = spec.dims.num_key_value_heads;
    let hd = spec.dims.head_dim;
    let mut rand_bf16 = |n: usize, mag: f32| -> Vec<f32> {
        (0..n).map(|_| bf16::from_f32(rng.gen_range(-mag..mag)).to_f32()).collect()
    };

    let mut entries = Vec::new();
    push_bf16(
        &mut entries,
        "model.embed_tokens.weight",
        vec![vocab, h],
        &rand_bf16(vocab * h, 0.2),
    );
    let norm_ones: Vec<f32> = vec![1.0; h];
    push_bf16(&mut entries, "model.norm.weight", vec![h], &norm_ones);
    push_bf16(
        &mut entries,
        "lm_head.weight",
        vec![vocab, h],
        &rand_bf16(vocab * h, 0.05),
    );
    for l in 0..spec.dims.num_layers {
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.input_layernorm.weight", l),
            vec![h],
            &norm_ones,
        );
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.self_attn.q_proj.weight", l),
            vec![nq * hd, h],
            &rand_bf16(nq * hd * h, 0.05),
        );
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.self_attn.k_proj.weight", l),
            vec![nkv * hd, h],
            &rand_bf16(nkv * hd * h, 0.05),
        );
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.self_attn.v_proj.weight", l),
            vec![nkv * hd, h],
            &rand_bf16(nkv * hd * h, 0.05),
        );
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.self_attn.o_proj.weight", l),
            vec![h, nq * hd],
            &rand_bf16(h * nq * hd, 0.05),
        );
        push_bf16(
            &mut entries,
            expand_layer_template(
                "model.layers.{layer}.post_attention_layernorm.weight",
                l,
            ),
            vec![h],
            &norm_ones,
        );
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.mlp.gate_proj.weight", l),
            vec![inter, h],
            &rand_bf16(inter * h, 0.05),
        );
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.mlp.up_proj.weight", l),
            vec![inter, h],
            &rand_bf16(inter * h, 0.05),
        );
        push_bf16(
            &mut entries,
            expand_layer_template("model.layers.{layer}.mlp.down_proj.weight", l),
            vec![h, inter],
            &rand_bf16(h * inter, 0.05),
        );
    }
    write_safetensors_dir(
        dir.path(),
        Some(json!({ "model_type": "custom_batch_bf16_test" })),
        &entries,
    );
    fs::write(
        dir.path().join("lily-graph.json"),
        serde_json::to_vec_pretty(&spec).expect("spec"),
    )
    .expect("write lily-graph.json");

    let ctx = crate::metal::MetalContext::new().expect("gpu ctx");
    let model =
        GraphModel::load_locked(&ctx, dir.path(), &LoadOptions::default(), || Ok(()))
            .expect("load BF16 pure-attention GraphModel");
    let caps = Capabilities::of(&model, 32, 0);
    assert_eq!(caps.gpu_rows, crate::graph_ir::runner::MAX_BATCH_ROWS);
    assert!(model.supports_rows_parking());
    assert!(!model.uses_adaptive_decode());

    let p0 = [3u32, 17];
    let p1 = [9u32, 42, 7, 11];
    let p2 = [1u32, 23, 5, 19, 31, 63];
    verify_batch_matches_solo(&ctx, &model, &[&p0, &p1, &p2], "pure_attn");
}

#[test]
fn graph_model_continuous_batching_gdn_hybrid() {
    use crate::engine::{LoadOptions, Scheduling};

    let cfg = crate::qwen36::config::Config {
        arch: crate::qwen36::config::ARCH_DENSE,
        n_layer: 2,
        hidden: 64,
        vocab: 128,
        rms_eps: 1e-5,
        n_head: 4,
        n_head_kv: 2,
        head_dim: 16,
        rope_dim: 16,
        rope_theta: 10_000.0,
        n_expert: 0,
        n_expert_used: 0,
        ff_expert: 0,
        ff_shared: 0,
        ff_dense: 128,
        gdn_k_heads: 2,
        gdn_v_heads: 4,
        gdn_dim: 128,
        gdn_conv: 4,
        recurrent: vec![true, false],
        context_length: 64,
        eos: 2,
        pad: 0,
    };
    let h = cfg.hidden as u64;
    let vocab = cfg.vocab as u64;
    let ff = cfg.ff_dense as u64;
    let nq = cfg.n_head as u64;
    let nkv = cfg.n_head_kv as u64;
    let hd = cfg.head_dim as u64;
    let kh = cfg.gdn_k_heads as u64;
    let vh = cfg.gdn_v_heads as u64;
    let gd = cfg.gdn_dim as u64;
    let gc = cfg.gdn_conv as u64;
    let qkv_dim = (2 * kh + vh) * gd;
    let v_dim = vh * gd;
    let f32_id = crate::gguf::GgmlType::F32 as u32;
    let bf16_id = crate::gguf::GgmlType::Bf16 as u32;

    let tensors = vec![
        (
            "token_embd.weight",
            vec![h, vocab],
            bf16_id,
            bf16_bytes((h * vocab) as usize, 201),
        ),
        ("output_norm.weight", vec![h], f32_id, f32_bytes(h as usize, 1.0)),
        (
            "output.weight",
            vec![h, vocab],
            bf16_id,
            bf16_bytes((h * vocab) as usize, 202),
        ),
        // Layer 0: tiled GDN (`k_heads = 2, v_heads = 4, head_dim = 128, conv_kernel = 4`)
        ("blk.0.attn_norm.weight", vec![h], f32_id, f32_bytes(h as usize, 1.0)),
        (
            "blk.0.attn_qkv.weight",
            vec![h, qkv_dim],
            bf16_id,
            bf16_bytes((h * qkv_dim) as usize, 203),
        ),
        (
            "blk.0.attn_gate.weight",
            vec![h, v_dim],
            bf16_id,
            bf16_bytes((h * v_dim) as usize, 204),
        ),
        (
            "blk.0.ssm_alpha.weight",
            vec![h, vh],
            bf16_id,
            bf16_bytes((h * vh) as usize, 205),
        ),
        (
            "blk.0.ssm_beta.weight",
            vec![h, vh],
            bf16_id,
            bf16_bytes((h * vh) as usize, 206),
        ),
        (
            "blk.0.ssm_out.weight",
            vec![v_dim, h],
            bf16_id,
            bf16_bytes((v_dim * h) as usize, 207),
        ),
        (
            "blk.0.ssm_conv1d.weight",
            vec![gc, qkv_dim],
            f32_id,
            f32_bytes((gc * qkv_dim) as usize, 0.05),
        ),
        ("blk.0.ssm_a", vec![vh], f32_id, f32_bytes(vh as usize, -0.5)),
        ("blk.0.ssm_dt.bias", vec![vh], f32_id, f32_bytes(vh as usize, 0.1)),
        ("blk.0.ssm_norm.weight", vec![gd], f32_id, f32_bytes(gd as usize, 1.0)),
        (
            "blk.0.post_attention_norm.weight",
            vec![h],
            f32_id,
            f32_bytes(h as usize, 1.0),
        ),
        (
            "blk.0.ffn_gate.weight",
            vec![h, ff],
            bf16_id,
            bf16_bytes((h * ff) as usize, 208),
        ),
        (
            "blk.0.ffn_up.weight",
            vec![h, ff],
            bf16_id,
            bf16_bytes((h * ff) as usize, 209),
        ),
        (
            "blk.0.ffn_down.weight",
            vec![ff, h],
            bf16_id,
            bf16_bytes((ff * h) as usize, 210),
        ),
        // Layer 1: gated GQA (`nq = 4, nkv = 2, hd = 16`)
        ("blk.1.attn_norm.weight", vec![h], f32_id, f32_bytes(h as usize, 1.0)),
        (
            "blk.1.attn_q.weight",
            vec![h, 2 * nq * hd],
            bf16_id,
            bf16_bytes((h * 2 * nq * hd) as usize, 211),
        ),
        (
            "blk.1.attn_k.weight",
            vec![h, nkv * hd],
            bf16_id,
            bf16_bytes((h * nkv * hd) as usize, 212),
        ),
        (
            "blk.1.attn_v.weight",
            vec![h, nkv * hd],
            bf16_id,
            bf16_bytes((h * nkv * hd) as usize, 213),
        ),
        ("blk.1.attn_q_norm.weight", vec![hd], f32_id, f32_bytes(hd as usize, 1.0)),
        ("blk.1.attn_k_norm.weight", vec![hd], f32_id, f32_bytes(hd as usize, 1.0)),
        (
            "blk.1.attn_output.weight",
            vec![nq * hd, h],
            bf16_id,
            bf16_bytes((nq * hd * h) as usize, 214),
        ),
        (
            "blk.1.post_attention_norm.weight",
            vec![h],
            f32_id,
            f32_bytes(h as usize, 1.0),
        ),
        (
            "blk.1.ffn_gate.weight",
            vec![h, ff],
            bf16_id,
            bf16_bytes((h * ff) as usize, 215),
        ),
        (
            "blk.1.ffn_up.weight",
            vec![h, ff],
            bf16_id,
            bf16_bytes((h * ff) as usize, 216),
        ),
        (
            "blk.1.ffn_down.weight",
            vec![ff, h],
            bf16_id,
            bf16_bytes((ff * h) as usize, 217),
        ),
    ];

    let tmp = TempDir::new("batch-gdn-hybrid");
    let gguf_path = write_synthetic_gguf(tmp.path(), "model.gguf", &tensors);
    let gguf = crate::gguf::Gguf::open(&gguf_path).expect("open gguf");
    let spec = qwen36_spec_from_gguf(&gguf, &cfg);
    validate_spec_gguf(&spec, &gguf).unwrap_or_else(|r| {
        panic!("GDN hybrid batch validation failed:\n{}", r.to_repair_prompt())
    });
    fs::write(
        tmp.path().join("lily-graph.json"),
        serde_json::to_vec_pretty(&spec).expect("spec json"),
    )
    .expect("write lily-graph.json");

    let ctx = crate::metal::MetalContext::new().expect("gpu ctx");
    let exact_opts = LoadOptions {
        cached_states: crate::kernels::state_codec::CachedStates::Exact,
        ..LoadOptions::default()
    };
    let model = GraphModel::load_locked(&ctx, tmp.path(), &exact_opts, || Ok(()))
        .expect("load GDN hybrid GraphModel");
    assert_eq!(model.max_batch_rows(), crate::graph_ir::runner::MAX_BATCH_ROWS);
    assert!(model.supports_rows_parking());
    assert!(!model.uses_adaptive_decode());

    let p0 = [3u32, 17, 42];
    let p1 = [7u32, 11, 23, 5, 19];
    verify_batch_matches_solo(&ctx, &model, &[&p0, &p1], "gdn_hybrid");
}

#[test]
fn graph_model_kernel_context_and_served_id() {
    use crate::engine::LanguageModel;
    use crate::graph_ir::engine::gemma4_served_id_of;

    assert_eq!(GraphModel::KERNEL_CONTEXT, 1_048_576);

    assert_eq!(gemma4_served_id_of("Gemma 4 E2B", 256, 35), "gemma-4-e2b");
    assert_eq!(gemma4_served_id_of("Gemma 4 E4B", 256, 42), "gemma-4-e4b");
    assert_eq!(gemma4_served_id_of("Gemma 4 26B A4B", 0, 30), "gemma-4-26b-a4b");
    assert_eq!(gemma4_served_id_of("MedGemma 2 E4B", 256, 42), "medgemma-2-e4b-it");
    assert_eq!(
        gemma4_served_id_of("MedGemma 2 26B A4B", 0, 30),
        "medgemma-2-26b-a4b-it"
    );

    let tmp = TempDir::new("served-id");
    for (config, arch, id) in [
        (
            r#"{"model_type":"qwen4_exp","text_config":{"hidden_size":2560}}"#,
            "qwen4_exp",
            "Qwen3.8-Flash-Next",
        ),
        (
            r#"{"text_config":{"model_type":"qwen4_exp","hidden_size":2048}}"#,
            "qwen4_exp",
            "qwen4-35b-a3b",
        ),
        (
            r#"{"model_type":"qwen4_moe","text_config":{"hidden_size":2048}}"#,
            "qwen4_moe",
            "qwen4-35b-a3b",
        ),
    ] {
        fs::write(tmp.path().join("config.json"), config).expect("write config");
        assert_eq!(crate::registry::checkpoint_architecture(tmp.path()).unwrap(), arch);
        assert_eq!(
            crate::registry::checkpoint_model_type(tmp.path()).unwrap(),
            "graph_ir"
        );
        assert_eq!(GraphModel::served_id(tmp.path()), id);
    }
    fs::write(tmp.path().join("lily-graph.json"), b"{}").expect("write marker");
    assert_eq!(
        crate::registry::checkpoint_architecture(tmp.path()).unwrap(),
        "graph_ir"
    );
    assert_eq!(GraphModel::served_id(tmp.path()), "graph_ir");
    assert_eq!(
        GraphModel::served_id(&tmp.path().join("nonexistent-model.gguf")),
        "graph_ir"
    );
}

#[test]
fn generic_mtp_snapshot_omits_kv_and_preserves_hybrid_valid() {
    use crate::engine::draft_vocab::DraftVocab;
    use crate::graph_ir::runner::GenericMtpSnapshot;
    use crate::spec::control::HybridDrafter;

    let hidden = 256usize;
    let pending_bytes = hidden * std::mem::size_of::<f32>();
    let mut dv = DraftVocab::default();
    dv.note(11, &[200_000, 200_000]);

    let snap_small = GenericMtpSnapshot {
        pos: 0,
        pending_h: vec![0u8; pending_bytes],
        draft_vocab: dv.at(0),
        mtp_valid: Some(true),
    };
    let snap_mid = GenericMtpSnapshot {
        pos: 64,
        pending_h: vec![1u8; pending_bytes],
        draft_vocab: dv.at(64),
        mtp_valid: Some(true),
    };
    let snap_large = GenericMtpSnapshot {
        pos: 8192,
        pending_h: vec![2u8; pending_bytes],
        draft_vocab: dv.at(8192),
        mtp_valid: Some(false),
    };
    // MTP KV is append-only and omitted from host snapshots, so bytes() is
    // strictly O(hidden) and independent of sequence position.
    assert_eq!(snap_small.bytes(), pending_bytes);
    assert_eq!(snap_mid.bytes(), pending_bytes);
    assert_eq!(snap_large.bytes(), pending_bytes);
    assert_eq!(snap_small.mtp_valid, Some(true));
    assert_eq!(snap_large.mtp_valid, Some(false));
    assert!(!snap_small.draft_vocab.wide(12));
    assert!(snap_mid.draft_vocab.wide(64));

    // HybridDrafter::reset_for_generation preserves mtp_valid in both states.
    let mut hybrid = HybridDrafter::new(128);
    assert!(hybrid.mtp_valid());
    hybrid.reset_for_generation();
    assert!(hybrid.mtp_valid());

    hybrid.invalidate_mtp();
    assert!(!hybrid.mtp_valid());
    hybrid.reset_for_generation();
    assert!(!hybrid.mtp_valid());

    hybrid.set_mtp_valid(snap_mid.mtp_valid.expect("mtp_valid"));
    assert!(hybrid.mtp_valid());
}

#[test]
fn plan_draft_limits_and_mtp_pairs_edge_cases() {
    use crate::graph_ir::runner::{
        MTP_MAX_DRAFTS, WIDE_MAX_DRAFTS, draft_fits, mtp_pairs, plan_draft_limits,
    };

    // draft_fits reserves two verify rows plus one MTP catch-up row.
    assert!(!draft_fits(62, 64));
    assert!(!draft_fits(63, 64));
    assert!(draft_fits(61, 64));

    // Partial accept: accepted = 0, room abundant.
    assert_eq!(mtp_pairs(10, 0, true, 64), (1, true));
    assert_eq!(mtp_pairs(10, 0, false, 64), (0, false));
    // Partial accept: accepted = 2 of 4 drafts.
    assert_eq!(mtp_pairs(10, 2, true, 64), (3, true));
    assert_eq!(mtp_pairs(10, 2, false, 64), (2, false));
    // Full accept: accepted = 3 with plenty of room.
    assert_eq!(mtp_pairs(10, 3, true, 64), (4, true));
    assert_eq!(mtp_pairs(10, 3, false, 64), (3, false));
    // Exact capacity boundary: pos0 = 60, capacity = 64 -> room = 3.
    assert_eq!(mtp_pairs(60, 2, true, 64), (3, true));
    assert_eq!(mtp_pairs(60, 3, true, 64), (3, false));
    assert_eq!(mtp_pairs(60, 3, false, 64), (3, false));
    // Past capacity boundary: pos0 + 1 >= capacity -> room = 0.
    assert_eq!(mtp_pairs(63, 0, true, 64), (0, false));
    assert_eq!(mtp_pairs(64, 1, false, 64), (0, false));

    // plan_draft_limits: disabled, clamped to MTP_MAX_DRAFTS, narrow vs wide.
    let huge_mem = 128u64 << 30;
    assert_eq!(plan_draft_limits(false, 4, None, huge_mem), (0, 0));
    assert_eq!(plan_draft_limits(true, 0, None, huge_mem), (0, 0));
    assert_eq!(plan_draft_limits(true, 4, None, huge_mem), (4, WIDE_MAX_DRAFTS));
    assert_eq!(
        plan_draft_limits(true, 16, None, huge_mem),
        (MTP_MAX_DRAFTS, WIDE_MAX_DRAFTS)
    );
    assert_eq!(plan_draft_limits(true, 4, Some(1u64 << 30), huge_mem), (4, 4));
}

pub(super) enum SyntheticGgufMeta<'a> {
    Str(&'a str),
    U32(u32),
    F32(f32),
    BoolArray(&'a [bool]),
}

pub(super) fn write_synthetic_gguf_with_meta(
    dir: &Path,
    filename: &str,
    meta: &[(&str, SyntheticGgufMeta<'_>)],
    tensors: &[(&str, Vec<u64>, u32, Vec<u8>)],
) -> PathBuf {
    let path = dir.join(filename);
    let align = 32u64;
    let mut out = Vec::<u8>::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(meta.len() as u64).to_le_bytes());

    for (key, val) in meta {
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        match val {
            SyntheticGgufMeta::Str(s) => {
                out.extend_from_slice(&8u32.to_le_bytes());
                out.extend_from_slice(&(s.len() as u64).to_le_bytes());
                out.extend_from_slice(s.as_bytes());
            }
            SyntheticGgufMeta::U32(v) => {
                out.extend_from_slice(&4u32.to_le_bytes());
                out.extend_from_slice(&v.to_le_bytes());
            }
            SyntheticGgufMeta::F32(v) => {
                out.extend_from_slice(&6u32.to_le_bytes());
                out.extend_from_slice(&v.to_le_bytes());
            }
            SyntheticGgufMeta::BoolArray(vals) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&7u32.to_le_bytes());
                out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
                for &b in *vals {
                    out.push(u8::from(b));
                }
            }
        }
    }

    let mut offsets = Vec::with_capacity(tensors.len());
    let mut cur = 0u64;
    for (_, _, _, bytes) in tensors {
        let pad = (align - (cur % align)) % align;
        cur += pad;
        offsets.push(cur);
        cur += bytes.len() as u64;
    }

    for (i, (name, dims, ty_id, _)) in tensors.iter().enumerate() {
        out.extend_from_slice(&(name.len() as u64).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&ty_id.to_le_bytes());
        out.extend_from_slice(&offsets[i].to_le_bytes());
    }
    let pad = (align as usize - (out.len() % align as usize)) % align as usize;
    out.resize(out.len() + pad, 0);
    let data_start = out.len();
    for (i, (_, _, _, bytes)) in tensors.iter().enumerate() {
        let target = data_start + offsets[i] as usize;
        if out.len() < target {
            out.resize(target, 0);
        }
        out.extend_from_slice(bytes);
    }
    fs::write(&path, out).expect("write gguf with meta");
    path
}

#[test]
fn graph_model_mtp_warmup_and_folded_verify_gdn_hybrid() {
    use crate::engine::{
        DecodeStateApi, Draw, LanguageModel, LoadOptions, Prefill, ScratchApi,
        SnapshotApi, Speculation,
    };
    use crate::kernels::sample::SamplingParams;

    let cfg = crate::qwen36::config::Config {
        arch: crate::qwen36::config::ARCH_DENSE,
        n_layer: 2,
        hidden: 256,
        vocab: 256,
        rms_eps: 1e-5,
        n_head: 4,
        n_head_kv: 2,
        head_dim: 256,
        rope_dim: 64,
        rope_theta: 10_000.0,
        n_expert: 0,
        n_expert_used: 0,
        ff_expert: 0,
        ff_shared: 0,
        ff_dense: 1024,
        gdn_k_heads: 2,
        gdn_v_heads: 2,
        gdn_dim: 128,
        gdn_conv: 4,
        recurrent: vec![true, false],
        context_length: 64,
        eos: 2,
        pad: 0,
    };
    let h = cfg.hidden as u64;
    let vocab = cfg.vocab as u64;
    let ff = cfg.ff_dense as u64;
    let nq = cfg.n_head as u64;
    let nkv = cfg.n_head_kv as u64;
    let hd = cfg.head_dim as u64;
    let kh = cfg.gdn_k_heads as u64;
    let vh = cfg.gdn_v_heads as u64;
    let gd = cfg.gdn_dim as u64;
    let gc = cfg.gdn_conv as u64;
    let qkv_dim = (2 * kh + vh) * gd;
    let v_dim = vh * gd;
    let f32_id = crate::gguf::GgmlType::F32 as u32;
    let bf16_id = crate::gguf::GgmlType::Bf16 as u32;

    let trunk_meta = [
        ("general.architecture", SyntheticGgufMeta::Str("qwen35")),
        ("qwen35.block_count", SyntheticGgufMeta::U32(cfg.n_layer as u32)),
        ("qwen35.embedding_length", SyntheticGgufMeta::U32(cfg.hidden as u32)),
        (
            "qwen35.attention.layer_norm_rms_epsilon",
            SyntheticGgufMeta::F32(cfg.rms_eps),
        ),
        ("qwen35.attention.head_count", SyntheticGgufMeta::U32(cfg.n_head as u32)),
        (
            "qwen35.attention.head_count_kv",
            SyntheticGgufMeta::U32(cfg.n_head_kv as u32),
        ),
        ("qwen35.attention.key_length", SyntheticGgufMeta::U32(cfg.head_dim as u32)),
        ("qwen35.attention.value_length", SyntheticGgufMeta::U32(cfg.head_dim as u32)),
        ("qwen35.rope.dimension_count", SyntheticGgufMeta::U32(cfg.rope_dim as u32)),
        ("qwen35.rope.freq_base", SyntheticGgufMeta::F32(cfg.rope_theta)),
        ("qwen35.feed_forward_length", SyntheticGgufMeta::U32(cfg.ff_dense as u32)),
        ("qwen35.ssm.time_step_rank", SyntheticGgufMeta::U32(cfg.gdn_v_heads as u32)),
        (
            "qwen35.ssm.inner_size",
            SyntheticGgufMeta::U32((cfg.gdn_v_heads * cfg.gdn_dim) as u32),
        ),
        ("qwen35.ssm.group_count", SyntheticGgufMeta::U32(cfg.gdn_k_heads as u32)),
        ("qwen35.ssm.state_size", SyntheticGgufMeta::U32(cfg.gdn_dim as u32)),
        ("qwen35.ssm.conv_kernel", SyntheticGgufMeta::U32(cfg.gdn_conv as u32)),
        (
            "qwen35.attention.recurrent_layers",
            SyntheticGgufMeta::BoolArray(&[true, false]),
        ),
        ("qwen35.context_length", SyntheticGgufMeta::U32(cfg.context_length as u32)),
        ("tokenizer.ggml.eos_token_id", SyntheticGgufMeta::U32(cfg.eos)),
        ("tokenizer.ggml.padding_token_id", SyntheticGgufMeta::U32(cfg.pad)),
    ];
    let trunk_tensors = vec![
        (
            "token_embd.weight",
            vec![h, vocab],
            bf16_id,
            bf16_bytes((h * vocab) as usize, 301),
        ),
        ("output_norm.weight", vec![h], f32_id, f32_bytes(h as usize, 1.0)),
        (
            "output.weight",
            vec![h, vocab],
            bf16_id,
            bf16_bytes((h * vocab) as usize, 302),
        ),
        ("blk.0.attn_norm.weight", vec![h], f32_id, f32_bytes(h as usize, 1.0)),
        (
            "blk.0.attn_qkv.weight",
            vec![h, qkv_dim],
            bf16_id,
            bf16_bytes((h * qkv_dim) as usize, 303),
        ),
        (
            "blk.0.attn_gate.weight",
            vec![h, v_dim],
            bf16_id,
            bf16_bytes((h * v_dim) as usize, 304),
        ),
        (
            "blk.0.ssm_alpha.weight",
            vec![h, vh],
            bf16_id,
            bf16_bytes((h * vh) as usize, 305),
        ),
        (
            "blk.0.ssm_beta.weight",
            vec![h, vh],
            bf16_id,
            bf16_bytes((h * vh) as usize, 306),
        ),
        (
            "blk.0.ssm_out.weight",
            vec![v_dim, h],
            bf16_id,
            bf16_bytes((v_dim * h) as usize, 307),
        ),
        (
            "blk.0.ssm_conv1d.weight",
            vec![gc, qkv_dim],
            f32_id,
            f32_bytes((gc * qkv_dim) as usize, 0.05),
        ),
        ("blk.0.ssm_a", vec![vh], f32_id, f32_bytes(vh as usize, -0.5)),
        ("blk.0.ssm_dt.bias", vec![vh], f32_id, f32_bytes(vh as usize, 0.1)),
        ("blk.0.ssm_norm.weight", vec![gd], f32_id, f32_bytes(gd as usize, 1.0)),
        (
            "blk.0.post_attention_norm.weight",
            vec![h],
            f32_id,
            f32_bytes(h as usize, 1.0),
        ),
        (
            "blk.0.ffn_gate.weight",
            vec![h, ff],
            bf16_id,
            bf16_bytes((h * ff) as usize, 308),
        ),
        (
            "blk.0.ffn_up.weight",
            vec![h, ff],
            bf16_id,
            bf16_bytes((h * ff) as usize, 309),
        ),
        (
            "blk.0.ffn_down.weight",
            vec![ff, h],
            bf16_id,
            bf16_bytes((ff * h) as usize, 310),
        ),
        ("blk.1.attn_norm.weight", vec![h], f32_id, f32_bytes(h as usize, 1.0)),
        (
            "blk.1.attn_q.weight",
            vec![h, 2 * nq * hd],
            bf16_id,
            bf16_bytes((h * 2 * nq * hd) as usize, 311),
        ),
        (
            "blk.1.attn_k.weight",
            vec![h, nkv * hd],
            bf16_id,
            bf16_bytes((h * nkv * hd) as usize, 312),
        ),
        (
            "blk.1.attn_v.weight",
            vec![h, nkv * hd],
            bf16_id,
            bf16_bytes((h * nkv * hd) as usize, 313),
        ),
        ("blk.1.attn_q_norm.weight", vec![hd], f32_id, f32_bytes(hd as usize, 1.0)),
        ("blk.1.attn_k_norm.weight", vec![hd], f32_id, f32_bytes(hd as usize, 1.0)),
        (
            "blk.1.attn_output.weight",
            vec![nq * hd, h],
            bf16_id,
            bf16_bytes((nq * hd * h) as usize, 314),
        ),
        (
            "blk.1.post_attention_norm.weight",
            vec![h],
            f32_id,
            f32_bytes(h as usize, 1.0),
        ),
        (
            "blk.1.ffn_gate.weight",
            vec![h, ff],
            bf16_id,
            bf16_bytes((h * ff) as usize, 315),
        ),
        (
            "blk.1.ffn_up.weight",
            vec![h, ff],
            bf16_id,
            bf16_bytes((h * ff) as usize, 316),
        ),
        (
            "blk.1.ffn_down.weight",
            vec![ff, h],
            bf16_id,
            bf16_bytes((ff * h) as usize, 317),
        ),
    ];

    let mtp_meta = [
        ("general.architecture", SyntheticGgufMeta::Str("qwen35")),
        ("qwen35.block_count", SyntheticGgufMeta::U32(3)),
        ("qwen35.nextn_predict_layers", SyntheticGgufMeta::U32(1)),
        ("qwen35.embedding_length", SyntheticGgufMeta::U32(cfg.hidden as u32)),
    ];
    let mtp_tensors = vec![
        ("blk.2.attn_norm.weight", vec![h], f32_id, f32_bytes(h as usize, 1.0)),
        (
            "blk.2.post_attention_norm.weight",
            vec![h],
            f32_id,
            f32_bytes(h as usize, 1.0),
        ),
        (
            "blk.2.attn_q.weight",
            vec![h, 2 * nq * hd],
            bf16_id,
            bf16_bytes((h * 2 * nq * hd) as usize, 401),
        ),
        (
            "blk.2.attn_k.weight",
            vec![h, nkv * hd],
            bf16_id,
            bf16_bytes((h * nkv * hd) as usize, 402),
        ),
        (
            "blk.2.attn_v.weight",
            vec![h, nkv * hd],
            bf16_id,
            bf16_bytes((h * nkv * hd) as usize, 403),
        ),
        ("blk.2.attn_q_norm.weight", vec![hd], f32_id, f32_bytes(hd as usize, 1.0)),
        ("blk.2.attn_k_norm.weight", vec![hd], f32_id, f32_bytes(hd as usize, 1.0)),
        (
            "blk.2.attn_output.weight",
            vec![nq * hd, h],
            bf16_id,
            bf16_bytes((nq * hd * h) as usize, 404),
        ),
        (
            "blk.2.ffn_gate.weight",
            vec![h, ff],
            bf16_id,
            bf16_bytes((h * ff) as usize, 405),
        ),
        (
            "blk.2.ffn_up.weight",
            vec![h, ff],
            bf16_id,
            bf16_bytes((h * ff) as usize, 406),
        ),
        (
            "blk.2.ffn_down.weight",
            vec![ff, h],
            bf16_id,
            bf16_bytes((ff * h) as usize, 407),
        ),
        (
            "blk.2.nextn.eh_proj.weight",
            vec![2 * h, h],
            bf16_id,
            bf16_bytes((2 * h * h) as usize, 408),
        ),
        ("blk.2.nextn.enorm.weight", vec![h], f32_id, f32_bytes(h as usize, 1.0)),
        ("blk.2.nextn.hnorm.weight", vec![h], f32_id, f32_bytes(h as usize, 1.0)),
        (
            "blk.2.nextn.shared_head_norm.weight",
            vec![h],
            f32_id,
            f32_bytes(h as usize, 1.0),
        ),
    ];

    let tmp = TempDir::new("mtp-gdn-hybrid");
    let gguf_path = write_synthetic_gguf_with_meta(
        tmp.path(),
        "model.gguf",
        &trunk_meta,
        &trunk_tensors,
    );
    let _mtp_path = write_synthetic_gguf_with_meta(
        tmp.path(),
        "mtp-test.gguf",
        &mtp_meta,
        &mtp_tensors,
    );
    let gguf = crate::gguf::Gguf::open(&gguf_path).expect("open trunk gguf");
    let spec = qwen36_spec_from_gguf(&gguf, &cfg);
    validate_spec_gguf(&spec, &gguf).unwrap_or_else(|r| {
        panic!("GDN hybrid MTP validation failed:\n{}", r.to_repair_prompt())
    });
    fs::write(
        tmp.path().join("lily-graph.json"),
        serde_json::to_vec_pretty(&spec).expect("spec json"),
    )
    .expect("write lily-graph.json");

    let ctx = crate::metal::MetalContext::new().expect("gpu ctx");
    let opts = LoadOptions { mtp_drafts: 3, ..LoadOptions::default() };
    let model = GraphModel::load_locked(&ctx, &gguf_path, &opts, || Ok(()))
        .expect("load GDN hybrid GraphModel with MTP");
    assert_eq!(model.max_drafts(), 3);

    let greedy = SamplingParams::greedy();
    let mut state = model.new_state(&ctx, 32).expect("new_state");
    let mut scratch = model.new_scratch_with_capacity(&ctx, 32).expect("new_scratch");
    // Finding E: self_gating_drafts must be false when drafting with MTP.
    assert!(!model.self_gating_drafts(&state, 3));

    // Prompt catch-up must still span more rows than a verification window.
    {
        let mut prompt_state = model.new_state(&ctx, 32).expect("prompt state");
        let long = [1u32; crate::graph_ir::runner::MAX_BATCH_ROWS + 1];
        model
            .prefill(&ctx, &mut prompt_state, &mut scratch, &long, None)
            .expect("MTP prompt catch-up");
        assert_eq!(prompt_state.pos(), long.len());
    }

    // Early cancellation must not consume the first MTP chunk.
    let fed = model
        .prefill_until(&ctx, &mut state, &mut scratch, &[1, 2], None, &|| true)
        .expect("cancel MTP prefill before submission");
    assert_eq!(fed, 0);
    assert_eq!(state.pos(), 0);

    // Blocker A regression: warm_up sequence (prefill -> plain decode -> draft_initial).
    scratch.begin_request();
    model
        .prefill(
            &ctx,
            &mut state,
            &mut scratch,
            &[1, 2],
            Some(Draw { params: &greedy, step: 0 }),
        )
        .expect("warm_up prefill");
    let mut tok =
        scratch.next_token().view(0, &[1]).expect("tok").to_u32().expect("u32")[0];
    for (step, slot) in [(1usize, 0usize), (2, 1)] {
        crate::engine::submit_decode(
            &model,
            &ctx,
            &mut state,
            &scratch,
            slot,
            tok,
            Draw { params: &greedy, step },
        )
        .expect("plain decode")
        .wait()
        .expect("wait plain decode");
        tok = scratch
            .next_token()
            .view(1 - slot, &[1])
            .expect("tok")
            .to_u32()
            .expect("u32")[0];
    }
    let warm_drafts = model
        .draft_initial(&ctx, &mut state, &mut scratch, tok, 3, &greedy, 3)
        .expect("draft_initial after plain decode must not abort");
    assert!(warm_drafts.iter().all(|&t| (t as usize) < cfg.vocab));

    // Compute plain-decode greedy baseline tokens [b0, b1, b2, b3, b4] from [1, 2, 3, 4].
    let prompt = [1u32, 2, 3, 4];
    let mut base_state = model.new_state(&ctx, 32).expect("base_state");
    scratch.begin_request();
    model
        .prefill(
            &ctx,
            &mut base_state,
            &mut scratch,
            &prompt,
            Some(Draw { params: &greedy, step: 0 }),
        )
        .expect("baseline prefill");
    let mut baseline = Vec::with_capacity(5);
    let mut cur =
        scratch.next_token().view(0, &[1]).expect("b0").to_u32().expect("u32")[0];
    baseline.push(cur);
    for step in 1..5 {
        let slot_in = (step - 1) & 1;
        crate::engine::submit_decode(
            &model,
            &ctx,
            &mut base_state,
            &scratch,
            slot_in,
            cur,
            Draw { params: &greedy, step },
        )
        .expect("baseline decode")
        .wait()
        .expect("wait baseline decode");
        cur = scratch
            .next_token()
            .view(1 - slot_in, &[1])
            .expect("bi")
            .to_u32()
            .expect("u32")[0];
        baseline.push(cur);
    }

    // Blocker B regression (partial accept: accepted = 0 < drafts.len()).
    let mut partial_state = model.new_state(&ctx, 32).expect("partial_state");
    scratch.begin_request();
    model
        .prefill(
            &ctx,
            &mut partial_state,
            &mut scratch,
            &prompt,
            Some(Draw { params: &greedy, step: 0 }),
        )
        .expect("partial prefill");
    let snap_at_4 = partial_state.snapshot(&ctx).expect("snapshot at pos 4");
    let _ = model
        .draft_initial(
            &ctx,
            &mut partial_state,
            &mut scratch,
            baseline[0],
            3,
            &greedy,
            1,
        )
        .expect("partial draft_initial");
    let wrong0 = (baseline[1] + 1) % cfg.vocab as u32;
    let wrong1 = (baseline[2] + 1) % cfg.vocab as u32;
    let (draws, pending) = model
        .verify(
            &ctx,
            &mut partial_state,
            &mut scratch,
            baseline[0],
            &[wrong0, wrong1],
            &greedy,
            1,
            3,
        )
        .expect("partial verify");
    assert_eq!(draws[0], baseline[1]);
    let _ = model
        .finish_speculation(&ctx, &mut partial_state, &mut scratch, 0, true, pending)
        .expect("partial finish_speculation");
    // Follow-up verify runs with folded MTP catch-up (ms.pos == state.pos() + 1).
    let (draws2, pending2) = model
        .verify(
            &ctx,
            &mut partial_state,
            &mut scratch,
            baseline[1],
            &[baseline[2]],
            &greedy,
            2,
            3,
        )
        .expect("partial follow-up folded verify");
    assert_eq!(draws2[0], baseline[2]);
    assert_eq!(draws2[1], baseline[3]);
    let _ = model
        .finish_speculation(&ctx, &mut partial_state, &mut scratch, 1, false, pending2)
        .expect("partial follow-up finish");

    // Blocker B regression (full accept: accepted == drafts.len()).
    let mut full_state = model.new_state(&ctx, 32).expect("full_state");
    scratch.begin_request();
    model
        .prefill(
            &ctx,
            &mut full_state,
            &mut scratch,
            &prompt,
            Some(Draw { params: &greedy, step: 0 }),
        )
        .expect("full prefill");
    let _ = model
        .draft_initial(&ctx, &mut full_state, &mut scratch, baseline[0], 3, &greedy, 1)
        .expect("full draft_initial");
    let (fdraws, fpending) = model
        .verify(
            &ctx,
            &mut full_state,
            &mut scratch,
            baseline[0],
            &[baseline[1], baseline[2]],
            &greedy,
            1,
            3,
        )
        .expect("full verify");
    assert_eq!(fdraws[0], baseline[1]);
    assert_eq!(fdraws[1], baseline[2]);
    assert_eq!(fdraws[2], baseline[3]);
    let _ = model
        .finish_speculation(&ctx, &mut full_state, &mut scratch, 2, true, fpending)
        .expect("full finish_speculation");
    // Follow-up 1-row verify exercises folded catch-up on rows == 1 after full accept.
    let (fdraws2, fpending2) = model
        .verify(&ctx, &mut full_state, &mut scratch, baseline[3], &[], &greedy, 4, 3)
        .expect("full follow-up folded verify");
    assert_eq!(fdraws2[0], baseline[4]);
    let _ = model
        .finish_speculation(&ctx, &mut full_state, &mut scratch, 0, false, fpending2)
        .expect("full follow-up finish");

    // Finding C regression: snapshot size is independent of sequence position.
    let snap_at_8 = full_state.snapshot(&ctx).expect("snapshot at pos 8");
    assert_eq!(snap_at_4.bytes(), snap_at_8.bytes());
    full_state.restore(&ctx, &snap_at_4).expect("restore snap_at_4");
    let restored_drafts = model
        .draft_initial(&ctx, &mut full_state, &mut scratch, baseline[0], 3, &greedy, 1)
        .expect("draft_initial after restore");
    assert!(restored_drafts.iter().all(|&t| (t as usize) < cfg.vocab));

    // Split-prefill regression (serve.rs prefill(n - 1) + generate_checkpointed(1)):
    // a 1-token final prefill with fused final norm must still update MTP `pending_h`
    // to match a single-pass prefill of the whole prompt.
    let mut whole_state = model.new_state(&ctx, 32).expect("whole_state");
    scratch.begin_request();
    model
        .prefill(
            &ctx,
            &mut whole_state,
            &mut scratch,
            &prompt,
            Some(Draw { params: &greedy, step: 0 }),
        )
        .expect("whole prefill");
    let whole_pending = whole_state.snapshot(&ctx).expect("whole snapshot");
    let whole_layout = whole_pending.layout().expect("whole layout");
    let whole_h: Vec<f32> = match whole_layout.last().expect("whole pending_h") {
        crate::engine::Segment::Bytes(b) => bytemuck::cast_slice::<u8, f32>(b).to_vec(),
        crate::engine::Segment::Host(_) => {
            panic!("expected Bytes segment for pending_h")
        }
    };

    // Poison scratch with an unrelated prefill before the 1-token final step.
    let mut poison_state = model.new_state(&ctx, 32).expect("poison_state");
    model
        .prefill(
            &ctx,
            &mut poison_state,
            &mut scratch,
            &[15, 14, 13, 12],
            Some(Draw { params: &greedy, step: 0 }),
        )
        .expect("poison prefill");

    let mut split_state = model.new_state(&ctx, 32).expect("split_state");
    scratch.begin_request();
    model
        .prefill(
            &ctx,
            &mut split_state,
            &mut scratch,
            &prompt[..prompt.len() - 1],
            None,
        )
        .expect("split prefix prefill");
    model
        .prefill(
            &ctx,
            &mut split_state,
            &mut scratch,
            &prompt[prompt.len() - 1..],
            Some(Draw { params: &greedy, step: 0 }),
        )
        .expect("split 1-token final prefill");
    let split_pending = split_state.snapshot(&ctx).expect("split snapshot");
    let split_layout = split_pending.layout().expect("split layout");
    let split_h: Vec<f32> = match split_layout.last().expect("split pending_h") {
        crate::engine::Segment::Bytes(b) => bytemuck::cast_slice::<u8, f32>(b).to_vec(),
        crate::engine::Segment::Host(_) => {
            panic!("expected Bytes segment for pending_h")
        }
    };
    assert_eq!(whole_h.len(), split_h.len());
    let max_diff = whole_h
        .iter()
        .zip(split_h.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff <= 1e-2,
        "1-token final prefill left MTP pending_h stale (max_diff={max_diff})"
    );
}

#[test]
fn graph_model_gguf_dispatch_validation_sidecar_and_mmproj_errors() {
    use crate::engine::LoadOptions;

    let h = 16usize;
    let vocab = 16usize;
    let f32_id = crate::gguf::GgmlType::F32 as u32;
    let bf16_id = crate::gguf::GgmlType::Bf16 as u32;
    let embed_bytes = vec![0u8; h * vocab * 2];
    let norm_bytes = vec![0u8; h * 4];
    let tensors = vec![
        ("token_embd.weight", vec![h as u64, vocab as u64], bf16_id, embed_bytes),
        ("output_norm.weight", vec![h as u64], f32_id, norm_bytes.clone()),
        ("blk.0.attn_norm.weight", vec![h as u64], f32_id, norm_bytes),
    ];

    let valid_spec = ModelGraphSpec {
        schema_version: crate::graph_ir::SCHEMA_VERSION,
        name: "synthetic-generic".into(),
        arch_family: "synthetic_generic".into(),
        dims: ModelDims {
            vocab_size: vocab,
            hidden_size: h,
            num_layers: 1,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            head_dim: h,
            intermediate_size: h,
            rms_norm_eps: 1e-5,
            max_position_embeddings: 32,
            eos_token_ids: vec![2],
            tie_word_embeddings: true,
        },
        rope: crate::graph_ir::RopeSpec {
            theta: 10_000.0,
            partial_rotary_factor: 1.0,
            traditional: false,
        },
        embeddings: EmbeddingsSpec {
            embed_tokens: "token_embd.weight".into(),
            final_norm: "output_norm.weight".into(),
            final_norm_zero_centered: false,
            lm_head: None,
            logit_scale: None,
            logit_softcap: None,
            embed_scale: None,
            embed_norm_eps: None,
            logits_bf16: false,
        },
        stream_topology: crate::graph_ir::StreamTopology::SingleStream,
        skip_prefixes: Vec::new(),
        layer_templates: BTreeMap::from([(
            "norm_only".into(),
            vec![GraphOp::RmsNorm {
                input: "x".into(),
                output: "x".into(),
                weight: "blk.{layer}.attn_norm.weight".into(),
                eps: 1e-5,
                zero_centered: false,
            }],
        )]),
        layer_schedule: vec!["norm_only".into()],
    };

    let tmp = TempDir::new("gguf-dispatch");
    let gguf_path = write_synthetic_gguf_with_meta(
        tmp.path(),
        "model.gguf",
        &[("general.architecture", SyntheticGgufMeta::Str("synthetic_generic"))],
        &tensors,
    );
    let gguf = crate::gguf::Gguf::open(&gguf_path).expect("open gguf");
    validate_spec_gguf(&valid_spec, &gguf).unwrap_or_else(|r| {
        panic!("synthetic generic spec must validate:\n{}", r.to_repair_prompt())
    });

    let ctx = crate::metal::MetalContext::new().expect("gpu ctx");

    // 1. Direct bare GGUF with unsupported architecture fails with preset error.
    let err =
        match GraphModel::load_locked(&ctx, &gguf_path, &LoadOptions::default(), || {
            Ok(())
        }) {
            Ok(_) => panic!("expected unsupported preset error"),
            Err(err) => err,
        };
    let msg = err.to_string();
    assert!(
        msg.contains("no built-in graph_ir preset for GGUF"),
        "unexpected unsupported-arch error: {msg}"
    );

    // 2. Explicit lily-graph.json validation runs BEFORE --loop-sidecar rejection.
    let mut invalid_spec = valid_spec.clone();
    invalid_spec.dims.num_layers = 2;
    fs::write(
        tmp.path().join("lily-graph.json"),
        serde_json::to_vec_pretty(&invalid_spec).expect("invalid spec json"),
    )
    .expect("write invalid lily-graph.json");
    let sidecar_opts = LoadOptions {
        loop_sidecar: Some(crate::engine::sidecar::LoopSidecarOptions {
            path: tmp.path().join("unused.sidecar"),
            num_passes: None,
            adaptive: None,
            tau_p1: None,
            tau_p2: None,
        }),
        ..LoadOptions::default()
    };
    let err = match GraphModel::load_locked(&ctx, tmp.path(), &sidecar_opts, || Ok(()))
    {
        Ok(_) => panic!("expected explicit validation error before sidecar check"),
        Err(err) => err,
    };
    let msg = err.to_string();
    assert!(
        msg.contains("lily-graph.json") && !msg.contains("--loop-sidecar"),
        "expected explicit validation error before sidecar check, got: {msg}"
    );

    // 3. Valid explicit non-Qwen4 lily-graph.json + GGUF rejects --loop-sidecar.
    fs::write(
        tmp.path().join("lily-graph.json"),
        serde_json::to_vec_pretty(&valid_spec).expect("valid spec json"),
    )
    .expect("write valid lily-graph.json");
    let err = match GraphModel::load_locked(&ctx, tmp.path(), &sidecar_opts, || Ok(()))
    {
        Ok(_) => panic!("expected --loop-sidecar error"),
        Err(err) => err,
    };
    assert!(
        err.to_string()
            .contains("--loop-sidecar is only supported for Qwen4 checkpoints"),
        "unexpected sidecar error: {err}"
    );

    // 4. Valid explicit generic lily-graph.json + GGUF rejects --mmproj with dir path.
    let mmproj_opts = LoadOptions {
        mmproj: Some(tmp.path().join("mmproj.gguf")),
        ..LoadOptions::default()
    };
    let err = match GraphModel::load_locked(&ctx, tmp.path(), &mmproj_opts, || Ok(())) {
        Ok(_) => panic!("expected --mmproj rejection"),
        Err(err) => err,
    };
    let msg = err.to_string();
    let expected = format!(
        "--mmproj is not supported for lily-graph.json checkpoints ({})",
        tmp.path().display()
    );
    assert!(msg.contains(&expected), "unexpected mmproj error: {msg}");
}
