use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use half::bf16;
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

#[cfg(any(target_os = "macos", target_os = "linux"))]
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

#[cfg(any(target_os = "macos", target_os = "linux"))]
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

#[cfg(any(target_os = "macos", target_os = "linux"))]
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

#[cfg(any(target_os = "macos", target_os = "linux"))]
struct CpuRefModel<'a> {
    spec: &'a ModelGraphSpec,
    w: &'a SynthModelWeights,
    k_cache: Vec<Vec<Vec<f32>>>,
    v_cache: Vec<Vec<Vec<f32>>>,
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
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

#[cfg(any(target_os = "macos", target_os = "linux"))]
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

#[cfg(any(target_os = "macos", target_os = "linux"))]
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

#[cfg(any(target_os = "macos", target_os = "linux"))]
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

    // 4. Directory with a GGUF-only model_type (e.g. gemma4) still routes to graph_ir
    //    because the native gemma4 backend does not load safetensors directories yet.
    let gguf_only_dir = TempDir::new("detect-gguf-only");
    fs::write(
        gguf_only_dir.path().join("config.json"),
        serde_json::to_vec(&json!({ "model_type": "gemma4" })).expect("cfg"),
    )
    .expect("write config");
    assert!(crate::serve::needs_auto_wire_with(gguf_only_dir.path(), false));
    fs::write(gguf_only_dir.path().join("lily-graph.json"), &spec_json)
        .expect("write graph");
    assert!(!crate::serve::needs_auto_wire_with(gguf_only_dir.path(), false));
    assert_eq!(
        crate::serve::checkpoint_model_type_with(gguf_only_dir.path(), false)
            .expect("gemma4 dir"),
        crate::graph_ir::ARCH
    );

    // 5. Directory with lily-graph.json and no config.json -> graph_ir.
    let bare_dir = TempDir::new("detect-bare");
    fs::write(bare_dir.path().join("lily-graph.json"), &spec_json)
        .expect("write graph");
    assert_eq!(
        crate::serve::checkpoint_model_type_with(bare_dir.path(), false).expect("bare"),
        crate::graph_ir::ARCH
    );
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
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
