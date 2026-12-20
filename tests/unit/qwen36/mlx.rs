//! Unit tests for the native oMLX / MLX safetensors Qwen3.5/3.6 loader.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use half::bf16;
use serde_json::json;

use super::*;
use crate::qwen36::config::{ARCH, ARCH_DENSE, Config, is_mlx_model_type};

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir()
            .join(format!("lily-qwen36-mlx-{label}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Real `mlx-works/Qwen3.5-9B-oQ4e-mtp` `config.json` layout.
fn real_qwen35_9b_config() -> serde_json::Value {
    let mut layer_types = Vec::new();
    for il in 0..32 {
        layer_types.push(if (il + 1) % 4 == 0 {
            "full_attention"
        } else {
            "linear_attention"
        });
    }
    json!({
        "model_type": "qwen3_5",
        "tie_word_embeddings": false,
        "quantization": {
            "group_size": 64,
            "bits": 4,
            "mode": "affine",
            "language_model.model.layers.0.self_attn.q_proj": { "bits": 6, "group_size": 64, "mode": "affine" },
            "language_model.model.layers.0.mlp.down_proj": { "bits": 5, "group_size": 64, "mode": "affine" },
            "language_model.lm_head": { "bits": 8, "group_size": 64, "mode": "affine" },
            "language_model.model.layers.1.linear_attn.in_proj_a": false
        },
        "text_config": {
            "hidden_size": 4096,
            "intermediate_size": 12288,
            "num_hidden_layers": 32,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "full_attention_interval": 4,
            "layer_types": layer_types,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "vocab_size": 248320,
            "eos_token_id": [248046, 248044],
            "rope_parameters": {
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": true
            }
        }
    })
}

#[test]
fn parses_qwen35_9b_oq4e_mtp_config() {
    let raw = real_qwen35_9b_config();
    assert!(is_mlx_model_type("qwen3_5"));
    assert!(is_mlx_model_type("qwen3_5_text"));
    assert!(is_mlx_model_type("qwen3_5_moe"));
    assert!(is_mlx_model_type("qwen35"));
    assert!(is_mlx_model_type("qwen35moe"));
    assert!(!is_mlx_model_type("qwen4_moe"));

    let cfg = Config::from_mlx_json(&raw).unwrap();
    assert_eq!(cfg.arch, ARCH_DENSE);
    assert!(!cfg.is_moe());
    assert_eq!(cfg.n_layer, 32);
    assert_eq!(cfg.hidden, 4096);
    assert_eq!(cfg.ff_dense, 12288);
    assert_eq!(cfg.vocab, 248320);
    assert_eq!(cfg.n_head, 16);
    assert_eq!(cfg.n_head_kv, 4);
    assert_eq!(cfg.head_dim, 256);
    assert_eq!(cfg.rope_dim, 64);
    assert!((cfg.rope_theta - 1e7).abs() < 1.0);
    assert_eq!(cfg.gdn_k_heads, 16);
    assert_eq!(cfg.gdn_v_heads, 32);
    assert_eq!(cfg.gdn_dim, 128);
    assert_eq!(cfg.gdn_conv, 4);
    assert_eq!(cfg.context_length, 262144);
    assert_eq!(cfg.eos, 248046);
    assert_eq!(cfg.pad, 248044);
    assert_eq!(cfg.attn_layers(), 8);
    assert!(cfg.recurrent[0]);
    assert!(!cfg.recurrent[3]);
    assert!(!Config::mlx_tie_word_embeddings(&raw));
}

#[test]
fn parses_dense_top_level_and_moe_configs() {
    let dense = json!({
        "model_type": "qwen3_5_text",
        "hidden_size": 2560,
        "intermediate_size": 6144,
        "num_hidden_layers": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "full_attention_interval": 4,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "rms_norm_eps": 1e-6,
        "vocab_size": 1000,
        "eos_token_id": 42,
        "tie_word_embeddings": true,
        "rope_theta": 1000000.0,
        "partial_rotary_factor": 0.25,
        "quantization_config": { "bits": 8, "group_size": 128, "mode": "affine" }
    });
    let cfg = Config::from_mlx_json(&dense).unwrap();
    assert_eq!(cfg.arch, ARCH_DENSE);
    assert_eq!(cfg.eos, 42);
    assert_eq!(cfg.pad, 42);
    assert_eq!(cfg.recurrent, vec![true, true, true, false]);
    assert!(Config::mlx_tie_word_embeddings(&dense));

    let moe = json!({
        "model_type": "qwen3_5_moe",
        "quantization": { "bits": 8, "group_size": 32, "mode": "mxfp8" },
        "text_config": {
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "norm_topk_prob": true,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "rms_norm_eps": 1e-6,
            "vocab_size": 248320,
            "eos_token_id": [248046, 248044],
            "rope_parameters": { "rope_theta": 10000000.0, "partial_rotary_factor": 0.25 }
        }
    });
    let cfg = Config::from_mlx_json(&moe).unwrap();
    assert_eq!(cfg.arch, ARCH);
    assert!(cfg.is_moe());
    assert_eq!(cfg.n_expert, 256);
    assert_eq!(cfg.n_expert_used, 8);
    assert_eq!(cfg.ff_expert, 512);
    assert_eq!(cfg.ff_shared, 512);
}

#[test]
fn rejects_unsupported_mlx_configs() {
    let mut bad = real_qwen35_9b_config();
    bad["model_type"] = json!("llama");
    assert!(Config::from_mlx_json(&bad).is_err());

    let mut bad = real_qwen35_9b_config();
    bad["quantization"]["mode"] = json!("nvfp4");
    assert!(Config::from_mlx_json(&bad).is_err());

    let mut bad = real_qwen35_9b_config();
    bad["quantization"]["layer.0"]["bits"] = json!(7);
    assert!(Config::from_mlx_json(&bad).is_err());

    let mut bad = real_qwen35_9b_config();
    bad["quantization"]["layer.0"]["group_size"] = json!(16);
    assert!(Config::from_mlx_json(&bad).is_err());

    let mut bad = real_qwen35_9b_config();
    bad["quantization"] = json!({ "mode": "mxfp8", "bits": 8, "group_size": 64 });
    assert!(Config::from_mlx_json(&bad).is_err());

    let mut bad = real_qwen35_9b_config();
    bad["text_config"]["linear_value_head_dim"] = json!(64);
    assert!(Config::from_mlx_json(&bad).is_err());

    let mut bad = real_qwen35_9b_config();
    bad["text_config"]["rope_scaling"] = json!({ "type": "yarn", "factor": 2.0 });
    assert!(Config::from_mlx_json(&bad).is_err());

    let mut bad = real_qwen35_9b_config();
    bad["model_type"] = json!("qwen3_5_moe");
    bad["text_config"]["num_experts"] = json!(256);
    bad["text_config"]["num_experts_per_tok"] = json!(8);
    bad["text_config"]["moe_intermediate_size"] = json!(512);
    bad["text_config"]["shared_expert_intermediate_size"] = json!(512);
    bad["text_config"]["norm_topk_prob"] = json!(false);
    assert!(Config::from_mlx_json(&bad).is_err());
}

#[test]
fn v_head_permutation_matches_llama_cpp_tiled_order() {
    // hk=2, hv=6 (r=3): grouped [k0v0, k0v1, k0v2, k1v0, k1v1, k1v2]
    // -> tiled [k0v0, k1v0, k0v1, k1v1, k0v2, k1v2]
    let got: Vec<usize> = (0..6).map(|t| v_head_src(t, 2, 6)).collect();
    assert_eq!(got, vec![0, 3, 1, 4, 2, 5]);

    // Check bijection for hk=16, hv=32 (r=2).
    let mut seen = vec![false; 32];
    for t in 0..32 {
        let g = v_head_src(t, 16, 32);
        // Key head of grouped `g` must equal `t % hk`.
        assert_eq!(g / 2, t % 16);
        assert!(!seen[g]);
        seen[g] = true;
    }

    // Row permutation keeps prefix rows untouched and reorders value heads.
    let prefix = 2usize;
    let total = prefix + 6 * 2;
    let src: Vec<u8> = (0..total as u8).collect();
    let dst = permute_head_rows_bytes(&src, total, 1, prefix, 2, 6, 2).unwrap();
    assert_eq!(&dst[..prefix], &[0, 1]);
    assert_eq!(&dst[prefix..], &[2, 3, 8, 9, 4, 5, 10, 11, 6, 7, 12, 13]);

    // Column permutation reorders each row's head slices independently.
    let row0: Vec<u8> = (0..12u8).collect();
    let row1: Vec<u8> = (100..112u8).collect();
    let mut cols_src = Vec::new();
    cols_src.extend_from_slice(&row0);
    cols_src.extend_from_slice(&row1);
    let cols_dst = permute_head_cols_bytes(&cols_src, 2, 2, 6, 2).unwrap();
    assert_eq!(&cols_dst[..12], &[0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11]);
    assert_eq!(
        &cols_dst[12..],
        &[100, 101, 106, 107, 102, 103, 108, 109, 104, 105, 110, 111]
    );
}

struct SafetensorsWriter {
    entries: BTreeMap<String, (String, Vec<usize>, Vec<u8>)>,
}

impl SafetensorsWriter {
    fn new() -> Self {
        Self { entries: BTreeMap::new() }
    }

    fn insert(&mut self, name: String, dtype: &str, shape: Vec<usize>, data: Vec<u8>) {
        self.entries.insert(name, (dtype.to_string(), shape, data));
    }

    fn insert_f32(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
        self.insert(name.into(), "F32", shape, bytemuck::cast_slice(vals).to_vec());
    }

    fn insert_bf16(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        vals: &[f32],
    ) {
        let raw: Vec<u16> = vals.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        self.insert(name.into(), "BF16", shape, bytemuck::cast_slice(&raw).to_vec());
    }

    fn insert_affine(
        &mut self,
        base: impl AsRef<str>,
        out: usize,
        inp: usize,
        bits: usize,
        gs: usize,
        scale: f32,
        bias: f32,
        seed: u32,
    ) {
        let base = base.as_ref();
        let words_per_row = (inp * bits) / 32;
        let groups = inp / gs;
        let mut codes = vec![0u32; out * words_per_row];
        let mask = (1u32 << bits) - 1;
        for r in 0..out {
            for i in 0..inp {
                let q = (r as u32 * 3 + i as u32 * 5 + seed) & mask;
                let bit_pos = i * bits;
                let w_idx = r * words_per_row + bit_pos / 32;
                let bit_off = bit_pos % 32;
                codes[w_idx] |= q << bit_off;
                if bit_off + bits > 32 {
                    codes[w_idx + 1] |= q >> (32 - bit_off);
                }
            }
        }
        let s = bf16::from_f32(scale).to_bits();
        let b = bf16::from_f32(bias).to_bits();
        let scales = vec![s; out * groups];
        let biases = vec![b; out * groups];
        self.insert(
            format!("{base}.weight"),
            "U32",
            vec![out, words_per_row],
            bytemuck::cast_slice(&codes).to_vec(),
        );
        self.insert(
            format!("{base}.scales"),
            "BF16",
            vec![out, groups],
            bytemuck::cast_slice(&scales).to_vec(),
        );
        self.insert(
            format!("{base}.biases"),
            "BF16",
            vec![out, groups],
            bytemuck::cast_slice(&biases).to_vec(),
        );
    }

    fn insert_mxfp8(&mut self, base: impl AsRef<str>, out: usize, inp: usize) {
        let base = base.as_ref();
        // FP8 E4M3 0x38 = 1.0, UE8M0 120 = 2^-7 (small finite weights).
        let codes = vec![0x38u8; out * inp];
        let scales = vec![120u8; out * (inp / 32)];
        self.insert(format!("{base}.weight"), "U8", vec![out, inp], codes);
        self.insert(format!("{base}.scales"), "U8", vec![out, inp / 32], scales);
    }

    fn write(&self, path: &Path) {
        let mut header = serde_json::Map::new();
        let mut blob = Vec::new();
        for (name, (dtype, shape, data)) in &self.entries {
            let start = blob.len();
            blob.extend_from_slice(data);
            let end = blob.len();
            header.insert(
                name.clone(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let mut header_bytes = serde_json::to_vec(&header).unwrap();
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + blob.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&blob);
        std::fs::write(path, file_bytes).unwrap();
    }
}

fn write_synthetic_2layer_dense(dir: &Path) {
    let h = 256;
    let ff = 1024;
    let vocab = 64;
    let n_head = 2;
    let n_head_kv = 1;
    let head_dim = 256;
    let hk = 2;
    let hv = 4;
    let gdn_dim = 128;
    let qkv = (2 * hk + hv) * gdn_dim;
    let vd = hv * gdn_dim;

    let cfg = json!({
        "model_type": "qwen3_5",
        "tie_word_embeddings": false,
        "quantization": {
            "bits": 4,
            "group_size": 64,
            "mode": "affine",
            "language_model.lm_head": { "bits": 8, "group_size": 64, "mode": "affine" },
            "language_model.model.layers.0.linear_attn.in_proj_z": { "bits": 5, "group_size": 64, "mode": "affine" },
            "language_model.model.layers.0.linear_attn.in_proj_a": { "bits": 6, "group_size": 64, "mode": "affine" },
            "language_model.model.layers.0.linear_attn.in_proj_b": { "bits": 8, "group_size": 64, "mode": "affine" },
            "language_model.model.layers.0.mlp.gate_proj": { "bits": 2, "group_size": 32, "mode": "affine" },
            "language_model.model.layers.0.mlp.up_proj": { "bits": 3, "group_size": 128, "mode": "affine" },
            "language_model.model.layers.0.mlp.down_proj": { "bits": 8, "group_size": 32, "mode": "mxfp8" },
            "language_model.model.layers.1.self_attn.q_proj": { "bits": 6, "group_size": 64, "mode": "affine" }
        },
        "text_config": {
            "hidden_size": h,
            "intermediate_size": ff,
            "num_hidden_layers": 2,
            "num_attention_heads": n_head,
            "num_key_value_heads": n_head_kv,
            "head_dim": head_dim,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": gdn_dim,
            "linear_num_key_heads": hk,
            "linear_num_value_heads": hv,
            "linear_value_head_dim": gdn_dim,
            "max_position_embeddings": 128,
            "rms_norm_eps": 1e-6,
            "vocab_size": vocab,
            "eos_token_id": [1, 2],
            "rope_parameters": {
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": true
            }
        }
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg).unwrap())
        .unwrap();

    let mut w = SafetensorsWriter::new();
    let p = "language_model.model.";
    w.insert_affine(format!("{p}embed_tokens"), vocab, h, 4, 64, 0.01, -0.05, 1);
    w.insert_affine("language_model.lm_head", vocab, h, 8, 64, 0.002, -0.1, 2);
    // Final norm: zero-centered (0.25 -> 1.25 after +1.0).
    w.insert_bf16(format!("{p}norm.weight"), vec![h], &vec![0.25; h]);

    // Layer 0: GDN linear attention + mixed 2/3-bit affine & MXFP8 dense MLP.
    let l0 = format!("{p}layers.0.");
    w.insert_bf16(format!("{l0}input_layernorm.weight"), vec![h], &vec![0.125; h]);
    w.insert_bf16(
        format!("{l0}post_attention_layernorm.weight"),
        vec![h],
        &vec![-0.125; h],
    );
    let la = format!("{l0}linear_attn.");
    w.insert_affine(format!("{la}in_proj_qkv"), qkv, h, 4, 64, 0.005, -0.02, 3);
    w.insert_affine(format!("{la}in_proj_z"), vd, h, 5, 64, 0.002, -0.02, 4);
    w.insert_affine(format!("{la}in_proj_a"), hv, h, 6, 64, 0.001, -0.02, 5);
    w.insert_affine(format!("{la}in_proj_b"), hv, h, 8, 64, 0.0005, -0.02, 6);
    w.insert_affine(format!("{la}out_proj"), h, vd, 4, 64, 0.004, -0.02, 7);
    // MLX Conv1d layout [C, K, 1] with distinct values per channel.
    let conv_vals: Vec<f32> =
        (0..qkv * 4).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
    w.insert_bf16(format!("{la}conv1d.weight"), vec![qkv, 4, 1], &conv_vals);
    // Grouped A_log = [0.0, 1.0, 2.0, 3.0] -> tiled [0.0, 2.0, 1.0, 3.0] -> -exp(...)
    w.insert_f32(format!("{la}A_log"), vec![hv], &[0.0, 1.0, 2.0, 3.0]);
    w.insert_bf16(format!("{la}dt_bias"), vec![hv], &[0.1, 0.2, 0.3, 0.4]);
    // Gated RMSNorm is NOT zero-centered (stays 0.75).
    w.insert_bf16(format!("{la}norm.weight"), vec![gdn_dim], &vec![0.75; gdn_dim]);
    w.insert_affine(format!("{l0}mlp.gate_proj"), ff, h, 2, 32, 0.02, -0.02, 8);
    w.insert_affine(format!("{l0}mlp.up_proj"), ff, h, 3, 128, 0.01, -0.02, 9);
    w.insert_mxfp8(format!("{l0}mlp.down_proj"), h, ff);

    // Layer 1: Full attention + 4/5/6-bit dense MLP.
    let l1 = format!("{p}layers.1.");
    w.insert_bf16(format!("{l1}input_layernorm.weight"), vec![h], &vec![0.0; h]);
    w.insert_bf16(
        format!("{l1}post_attention_layernorm.weight"),
        vec![h],
        &vec![0.0; h],
    );
    let sa = format!("{l1}self_attn.");
    w.insert_affine(
        format!("{sa}q_proj"),
        2 * n_head * head_dim,
        h,
        6,
        64,
        0.001,
        -0.02,
        10,
    );
    w.insert_affine(
        format!("{sa}k_proj"),
        n_head_kv * head_dim,
        h,
        8,
        64,
        0.0005,
        -0.02,
        11,
    );
    w.insert_affine(
        format!("{sa}v_proj"),
        n_head_kv * head_dim,
        h,
        8,
        64,
        0.0005,
        -0.02,
        12,
    );
    w.insert_affine(
        format!("{sa}o_proj"),
        h,
        n_head * head_dim,
        4,
        64,
        0.004,
        -0.02,
        13,
    );
    w.insert_bf16(format!("{sa}q_norm.weight"), vec![head_dim], &vec![0.5; head_dim]);
    w.insert_bf16(format!("{sa}k_norm.weight"), vec![head_dim], &vec![-0.25; head_dim]);
    w.insert_affine(format!("{l1}mlp.gate_proj"), ff, h, 4, 64, 0.004, -0.02, 14);
    w.insert_affine(format!("{l1}mlp.up_proj"), ff, h, 5, 64, 0.002, -0.02, 15);
    w.insert_affine(format!("{l1}mlp.down_proj"), h, ff, 6, 64, 0.001, -0.02, 16);

    // Optional MTP tensor: must be skipped cleanly by loader.finish().
    w.insert_f32("language_model.mtp.fc.weight", vec![h, 2 * h], &vec![0.0; h * 2 * h]);

    w.write(&dir.join("model.safetensors"));
}

#[test]
fn detects_and_reads_mlx_dir_metadata() {
    let tmp = TempDir::new("meta");
    let model_dir = tmp.path().join("Qwen3.5-9B-oQ4e-mtp");
    std::fs::create_dir_all(&model_dir).unwrap();
    assert!(!is_mlx_dir(&model_dir));
    write_synthetic_2layer_dense(&model_dir);
    assert!(is_mlx_dir(&model_dir));
    let val = mlx_config(&model_dir).unwrap();
    assert_eq!(val["model_type"], "qwen3_5");
    assert_eq!(served_id(&model_dir), "qwen3.5-9b-oq4e-mtp");
    let cfg = Config::from_mlx_dir(&model_dir).unwrap();
    assert_eq!(cfg.n_layer, 2);
    assert_eq!(cfg.hidden, 256);
}

#[cfg(target_os = "linux")]
#[test]
fn loads_and_runs_synthetic_2layer_mixed_quant_mlx_checkpoint() {
    let ctx = match MetalContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping GPU forward test (no device): {e}");
            return;
        }
    };
    let tmp = TempDir::new("synth-2layer");
    write_synthetic_2layer_dense(tmp.path());

    let model = load_model_locked(&ctx, tmp.path(), || Ok(())).unwrap();
    assert!(model.gguf.is_none());
    assert!(!model.weight_buffers().is_empty());
    // Synthetic checkpoint stores conv1d.weight as [C, K, 1] (mlx-lm converted),
    // so RMSNorm weights (written as 0.25) must stay unshifted (not 1.25).
    let norm_vals = model.output_norm.to_f32().unwrap();
    assert!(
        norm_vals.iter().all(|&v| (v - 0.25).abs() < 0.02),
        "mlx-lm [C, K, 1] conv1d checkpoint must not double-shift norms (got {:?})",
        &norm_vals[..norm_vals.len().min(4)]
    );

    let mut st = model.new_state(&ctx, 16).unwrap();
    let mut sc = model.new_scratch(&ctx).unwrap();
    model
        .forward(&ctx, &mut st, &mut sc, &[3, 7], crate::qwen36::Logits::Last)
        .unwrap();
    let logits = sc.logits_last.to_f32().unwrap();
    assert_eq!(logits.len(), model.cfg.vocab);
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "expected finite logits from synthetic MLX 2-layer model"
    );
}
