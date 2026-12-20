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

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir()
            .join(format!("lily-graph-ir-{prefix}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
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
    out_f: usize,
    in_f: usize,
    bits: usize,
    group_size: usize,
    scale_mag: f32,
) -> Vec<f32> {
    assert!(matches!(bits, 4 | 8));
    assert!(in_f % group_size == 0);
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
    k: Vec<f32>,
    v: Vec<f32>,
    o: Vec<f32>,
    post_norm: Vec<f32>,
    gate: Vec<f32>,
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

    let lm_head = push_affine(&mut entries, &mut rng, "lm_head", vocab, h, 8, gs, 0.02);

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
            nq * hd,
            h,
            q_bits,
            gs,
            0.03,
        );
        let k = push_affine(
            &mut entries,
            &mut rng,
            &expand_layer_template("model.layers.{layer}.self_attn.k_proj", l),
            nkv * hd,
            h,
            k_bits,
            gs,
            0.03,
        );
        let v = push_affine(
            &mut entries,
            &mut rng,
            &expand_layer_template("model.layers.{layer}.self_attn.v_proj", l),
            nkv * hd,
            h,
            v_bits,
            gs,
            0.03,
        );
        let o = push_affine(
            &mut entries,
            &mut rng,
            &expand_layer_template("model.layers.{layer}.self_attn.o_proj", l),
            h,
            nq * hd,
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
            inter,
            h,
            gate_bits,
            gs,
            0.03,
        );
        let up = push_affine(
            &mut entries,
            &mut rng,
            &expand_layer_template("model.layers.{layer}.mlp.up_proj", l),
            inter,
            h,
            up_bits,
            gs,
            0.03,
        );
        let down = push_affine(
            &mut entries,
            &mut rng,
            &expand_layer_template("model.layers.{layer}.mlp.down_proj", l),
            h,
            inter,
            4,
            gs,
            0.03,
        );
        layers.push(SynthLayerWeights {
            in_norm,
            q,
            k,
            v,
            o,
            post_norm,
            gate,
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
        let scale = 1.0 / (hd as f32).sqrt();
        let eps = self.spec.dims.rms_norm_eps;
        let theta = self.spec.rope.theta;
        let base_pos = self.k_cache[0].len();

        let mut x = vec![0.0f32; m * h];
        for (r, &tok) in tokens.iter().enumerate() {
            let t = tok as usize;
            x[r * h..(r + 1) * h].copy_from_slice(&self.w.embed[t * h..(t + 1) * h]);
        }

        for l in 0..self.spec.dims.num_layers {
            let lw = &self.w.layers[l];
            let norm1 = cpu_rmsnorm_rows(&x, &lw.in_norm, h, eps);
            let mut q = cpu_matmul_nt(&norm1, &lw.q, m, nq * hd, h);
            let mut k = cpu_matmul_nt(&norm1, &lw.k, m, nkv * hd, h);
            let v = cpu_matmul_nt(&norm1, &lw.v, m, nkv * hd, h);

            cpu_rope_neox(&mut q, nq, hd, base_pos, theta);
            cpu_rope_neox(&mut k, nkv, hd, base_pos, theta);

            for r in 0..m {
                self.k_cache[l].push(k[r * nkv * hd..(r + 1) * nkv * hd].to_vec());
                self.v_cache[l].push(v[r * nkv * hd..(r + 1) * nkv * hd].to_vec());
            }

            let mut attn = vec![0.0f32; m * nq * hd];
            for r in 0..m {
                let end = base_pos + r + 1;
                for qh in 0..nq {
                    let kvh_i = qh / group;
                    let qv = &q[(r * nq + qh) * hd..(r * nq + qh + 1) * hd];
                    let mut scores = vec![0.0f32; end];
                    let mut max_s = f32::NEG_INFINITY;
                    for p in 0..end {
                        let kv_row = &self.k_cache[l][p][kvh_i * hd..(kvh_i + 1) * hd];
                        let s: f32 =
                            qv.iter().zip(kv_row).map(|(a, b)| a * b).sum::<f32>()
                                * scale;
                        scores[p] = s;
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
                        for p in 0..end {
                            acc +=
                                (scores[p] / sum) * self.v_cache[l][p][kvh_i * hd + d];
                        }
                        attn[(r * nq + qh) * hd + d] = acc;
                    }
                }
            }

            let o = cpu_matmul_nt(&attn, &lw.o, m, h, nq * hd);
            for i in 0..x.len() {
                x[i] += o[i];
            }

            let norm2 = cpu_rmsnorm_rows(&x, &lw.post_norm, h, eps);
            let gate = cpu_matmul_nt(&norm2, &lw.gate, m, inter, h);
            let up = cpu_matmul_nt(&norm2, &lw.up, m, inter, h);
            let act: Vec<f32> = gate
                .iter()
                .zip(&up)
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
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

    let ctx = std::sync::Arc::new(crate::metal::MetalContext::new().expect("gpu ctx"));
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
fn checkpoint_model_type_detects_graph_ir_and_preserves_native() {
    let mut spec = example_llama_spec();
    spec.dims.eos_token_ids = vec![2, 9];
    spec.dims.max_position_embeddings = 128;
    let spec_json = serde_json::to_vec_pretty(&spec).expect("spec json");

    // 1. Unknown model_type with lily-graph.json -> graph_ir.
    let unknown_dir = TempDir::new("detect-unknown");
    fs::write(
        unknown_dir.path().join("config.json"),
        serde_json::to_vec(&json!({ "model_type": "custom_unseen_mlx" })).expect("cfg"),
    )
    .expect("write config");
    assert!(crate::serve::needs_auto_wire_with(unknown_dir.path(), false));
    fs::write(unknown_dir.path().join("lily-graph.json"), &spec_json)
        .expect("write graph");
    assert!(!crate::serve::needs_auto_wire_with(unknown_dir.path(), false));
    assert_eq!(
        crate::serve::checkpoint_model_type_with(unknown_dir.path(), false)
            .expect("type"),
        crate::graph_ir::ARCH
    );

    // 2. Directory-native model_type (qwen4_exp) preserves native unless overridden.
    let native_dir = TempDir::new("detect-native");
    fs::write(
        native_dir.path().join("config.json"),
        serde_json::to_vec(&json!({ "model_type": "qwen4_exp" })).expect("cfg"),
    )
    .expect("write config");
    assert!(!crate::serve::needs_auto_wire_with(native_dir.path(), false));
    assert!(crate::serve::needs_auto_wire_with(native_dir.path(), true));
    fs::write(native_dir.path().join("lily-graph.json"), &spec_json)
        .expect("write graph");
    assert_eq!(
        crate::serve::checkpoint_model_type_with(native_dir.path(), false)
            .expect("native"),
        "qwen4_exp"
    );

    // 3. LILY_USE_GRAPH_IR=1 (force_graph = true) overrides native when lily-graph.json exists.
    assert_eq!(
        crate::serve::checkpoint_model_type_with(native_dir.path(), true)
            .expect("override"),
        crate::graph_ir::ARCH
    );

    // 4. Directories declaring an oMLX model_type without compatible native
    //    safetensors weights still route to graph_ir / --auto-wire cleanly
    //    (preventing raw HF layouts or existing lily-graph.json directories
    //    from failing hard in a native loader).
    for mt in ["qwen3_5", "gemma4", "glm5_next", "deepseek_v4"] {
        let dir = TempDir::new(&format!("detect-omlx-no-weights-{mt}"));
        fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&json!({ "model_type": mt })).expect("cfg"),
        )
        .expect("write config");
        assert!(crate::serve::needs_auto_wire_with(dir.path(), false));
        fs::write(dir.path().join("lily-graph.json"), &spec_json).expect("write graph");
        assert!(!crate::serve::needs_auto_wire_with(dir.path(), false));
        assert_eq!(
            crate::serve::checkpoint_model_type_with(dir.path(), false)
                .expect("fallback graph_ir"),
            crate::graph_ir::ARCH
        );
    }

    // 5. Directory with a GGUF-only model_type (e.g. muse-glimmer) still routes to
    //    graph_ir because the native backend does not load safetensors directories.
    let gguf_only_dir = TempDir::new("detect-gguf-only");
    fs::write(
        gguf_only_dir.path().join("config.json"),
        serde_json::to_vec(&json!({ "model_type": "muse-glimmer" })).expect("cfg"),
    )
    .expect("write config");
    assert!(crate::serve::needs_auto_wire_with(gguf_only_dir.path(), false));
    fs::write(gguf_only_dir.path().join("lily-graph.json"), &spec_json)
        .expect("write graph");
    assert!(!crate::serve::needs_auto_wire_with(gguf_only_dir.path(), false));
    assert_eq!(
        crate::serve::checkpoint_model_type_with(gguf_only_dir.path(), false)
            .expect("gguf-only dir"),
        crate::graph_ir::ARCH
    );

    // 6. Directory with lily-graph.json and no config.json -> graph_ir.
    let bare_dir = TempDir::new("detect-bare");
    fs::write(bare_dir.path().join("lily-graph.json"), &spec_json)
        .expect("write graph");
    assert_eq!(
        crate::serve::checkpoint_model_type_with(bare_dir.path(), false).expect("bare"),
        crate::graph_ir::ARCH
    );
}

#[test]
fn graph_model_serves_synthetic_mlx_checkpoint() {
    use crate::engine::{
        Capabilities, DecodeStateApi, Draw, LanguageModel, LoadOptions, MemoryPolicy,
        Prefill, ScratchApi, SnapshotApi,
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
        crate::serve::checkpoint_model_type(dir.path()).expect("detect"),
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
    assert!(!caps.disk);
    assert_eq!(caps.draft_tokens, 0);
    assert_eq!(caps.gpu_rows, 0);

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
                format!("blk.{il}.attn_q_norm.weight"),
                vec![hd],
                f32_id,
                f32_bytes(hd as usize, 0.0),
            ));
            g4_tensors.push((
                format!("blk.{il}.attn_k_norm.weight"),
                vec![hd],
                f32_id,
                f32_bytes(hd as usize, 0.0),
            ));
        }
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

    let ctx = std::sync::Arc::new(crate::metal::MetalContext::new().expect("gpu ctx"));
    let mut runner = GraphRunner::load_from_checkpoint(ctx, ckpt, &opt, 64)
        .expect("load biased runner");

    // Multi-token prefill uses host add_bias_host; token-by-token decode uses
    // single-pass GPU elementwise::add_bf16. Both must produce matching logits.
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
