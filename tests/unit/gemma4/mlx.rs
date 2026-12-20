use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use half::bf16;
use serde_json::{Value, json};

use super::*;
use crate::gemma4::model::{Gemma4Model, Logits};
use crate::metal::MetalContext;

static NEXT_DIR_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = NEXT_DIR_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir()
            .join(format!("lily-{prefix}-{}-{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp checkpoint dir");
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

struct SafetensorsBuilder {
    entries: BTreeMap<String, Value>,
    data: Vec<u8>,
}

impl SafetensorsBuilder {
    fn new() -> Self {
        Self { entries: BTreeMap::new(), data: Vec::new() }
    }

    fn push(
        &mut self,
        name: impl Into<String>,
        dtype: &str,
        shape: &[usize],
        raw: &[u8],
    ) {
        let start = self.data.len();
        self.data.extend_from_slice(raw);
        let end = self.data.len();
        self.entries.insert(
            name.into(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }

    fn push_f32(&mut self, name: impl Into<String>, shape: &[usize], vals: &[f32]) {
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.push(name, "F32", shape, &raw);
    }

    fn push_bf16(&mut self, name: impl Into<String>, shape: &[usize], vals: &[bf16]) {
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.push(name, "BF16", shape, &raw);
    }

    fn push_u32(&mut self, name: impl Into<String>, shape: &[usize], vals: &[u32]) {
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.push(name, "U32", shape, &raw);
    }

    fn push_affine_2d(
        &mut self,
        base: &str,
        rows: usize,
        cols: usize,
        bits: usize,
        gs: usize,
        seed: u32,
    ) {
        let words = (cols / 32) * bits;
        let groups = cols / gs;
        let codes = make_packed_codes(rows * words, seed);
        let scales: Vec<bf16> = (0..rows * groups)
            .map(|i| bf16::from_f32(0.01 * ((i % 5 + 1) as f32)))
            .collect();
        let biases: Vec<bf16> = (0..rows * groups)
            .map(|i| bf16::from_f32(-0.02 + 0.01 * ((i % 4) as f32)))
            .collect();
        self.push_u32(format!("{base}.weight"), &[rows, words], &codes);
        self.push_bf16(format!("{base}.scales"), &[rows, groups], &scales);
        self.push_bf16(format!("{base}.biases"), &[rows, groups], &biases);
    }

    fn push_affine_3d(
        &mut self,
        base: &str,
        n_expert: usize,
        rows: usize,
        cols: usize,
        bits: usize,
        gs: usize,
        seed: u32,
    ) -> (Vec<u32>, Vec<bf16>, Vec<bf16>) {
        let words = (cols / 32) * bits;
        let groups = cols / gs;
        let codes = make_packed_codes(n_expert * rows * words, seed);
        let scales: Vec<bf16> = (0..n_expert * rows * groups)
            .map(|i| bf16::from_f32(0.005 * ((i % 7 + 1) as f32)))
            .collect();
        let biases: Vec<bf16> = (0..n_expert * rows * groups)
            .map(|i| bf16::from_f32(-0.015 + 0.005 * ((i % 6) as f32)))
            .collect();
        self.push_u32(format!("{base}.weight"), &[n_expert, rows, words], &codes);
        self.push_bf16(format!("{base}.scales"), &[n_expert, rows, groups], &scales);
        self.push_bf16(format!("{base}.biases"), &[n_expert, rows, groups], &biases);
        (codes, scales, biases)
    }

    fn push_mxfp8_2d(
        &mut self,
        base: &str,
        rows: usize,
        cols: usize,
        byte_codes: bool,
    ) {
        let groups = cols / 32;
        if byte_codes {
            // Simple small positive E4M3FN byte value 0x38 (= 1.0).
            let codes = vec![0x38u8; rows * cols];
            self.push(format!("{base}.weight"), "F8_E4M3", &[rows, cols], &codes);
        } else {
            let codes = vec![0x3838_3838u32; rows * (cols / 4)];
            self.push_u32(format!("{base}.weight"), &[rows, cols / 4], &codes);
        }
        // UE8M0 exponent 120 = 2^-7 (small finite weight).
        let scales = vec![120u8; rows * groups];
        self.push(format!("{base}.scales"), "U8", &[rows, groups], &scales);
    }

    fn push_mxfp8_3d(&mut self, base: &str, n_expert: usize, rows: usize, cols: usize) {
        let groups = cols / 32;
        let codes = vec![0x38u8; n_expert * rows * cols];
        let scales = vec![120u8; n_expert * rows * groups];
        self.push(format!("{base}.weight"), "F8_E4M3", &[n_expert, rows, cols], &codes);
        self.push(format!("{base}.scales"), "U8", &[n_expert, rows, groups], &scales);
    }

    fn write_to(&self, path: &Path) {
        let header = serde_json::to_vec(&self.entries).expect("serialize header");
        let mut out = Vec::with_capacity(8 + header.len() + self.data.len());
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(&header);
        out.extend_from_slice(&self.data);
        std::fs::write(path, out).expect("write safetensors");
    }
}

fn make_packed_codes(len: usize, seed: u32) -> Vec<u32> {
    let mut x = seed.wrapping_add(1);
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        })
        .collect()
}

fn real_26b_a4b_config_json() -> Value {
    let layer_types: Vec<&str> = (0..30)
        .map(|il| if il % 6 == 5 { "full_attention" } else { "sliding_attention" })
        .collect();
    json!({
        "model_type": "gemma4",
        "eos_token_id": [1, 106],
        "text_config": {
            "hidden_size": 2816,
            "intermediate_size": 2112,
            "moe_intermediate_size": 704,
            "enable_moe_block": true,
            "num_experts": 128,
            "top_k_experts": 8,
            "num_hidden_layers": 30,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "num_global_key_value_heads": 2,
            "head_dim": 256,
            "global_head_dim": 512,
            "attention_k_eq_v": true,
            "layer_types": layer_types,
            "sliding_window": 1024,
            "final_logit_softcapping": 30.0,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true,
            "vocab_size": 262144,
            "max_position_embeddings": 262144,
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional"
                },
                "sliding_attention": {
                    "rope_theta": 10000.0,
                    "rope_type": "default"
                }
            }
        },
        "quantization": {
            "group_size": 64,
            "bits": 6,
            "mode": "affine",
            "language_model.model.layers.0.mlp.gate_proj": {
                "bits": 8,
                "group_size": 64,
                "mode": "affine"
            },
            "language_model.model.layers.0.self_attn.q_proj": {
                "bits": 8,
                "group_size": 64,
                "mode": "affine"
            }
        }
    })
}

#[test]
fn parse_real_26b_a4b_config() {
    let hf = parse_hf_value(&real_26b_a4b_config_json()).expect("parse 26B-A4B config");
    let c = &hf.cfg;
    assert_eq!(c.n_layer, 30);
    assert_eq!(c.hidden, 2816);
    assert_eq!(c.vocab, 262144);
    assert_eq!(c.ff, vec![2112; 30]);
    assert_eq!(c.ff_expert, 704);
    assert_eq!(c.n_expert, 128);
    assert_eq!(c.n_expert_used, 8);
    assert_eq!(c.n_head, 16);
    assert_eq!(c.head_dim, 512);
    assert_eq!(c.head_dim_swa, 256);
    assert_eq!(c.window, 1024);
    assert_eq!(c.rope_base, 1_000_000.0);
    assert_eq!(c.rope_base_swa, 10_000.0);
    assert_eq!(c.rms_eps, 1e-6);
    assert_eq!(c.softcap, 30.0);
    assert_eq!(c.context_length, 262144);
    assert!(hf.attention_k_eq_v);
    assert!(hf.tie_word_embeddings);
    assert_eq!(hf.eos_ids, vec![1, 106]);
    assert_eq!(c.eos, 1);
    for il in 0..30 {
        if il % 6 == 5 {
            assert!(!c.swa[il]);
            assert_eq!(c.n_head_kv[il], 2);
            assert_eq!(c.k_rot[il], 64);
        } else {
            assert!(c.swa[il]);
            assert_eq!(c.n_head_kv[il], 8);
            assert_eq!(c.k_rot[il], 128);
        }
    }
    assert_eq!(hf.rope_freqs.len(), 256);
    assert!(hf.rope_freqs[..64].iter().all(|&v| v == 1.0));
    assert!(hf.rope_freqs[64..].iter().all(|&v| v == 1e30));
}

#[test]
fn parse_dense_untied_mxfp8_and_reject_invalid() {
    let dense = json!({
        "model_type": "gemma4",
        "eos_token_id": 106,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "enable_moe_block": false,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "global_head_dim": 512,
        "layer_types": ["sliding_attention", "full_attention"],
        "sliding_window": 512,
        "final_logit_softcapping": 30.0,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false,
        "vocab_size": 128,
        "max_position_embeddings": 8192,
        "quantization_config": {
            "mode": "mxfp8",
            "group_size": 32
        }
    });
    let hf = parse_hf_value(&dense).expect("parse dense MXFP8 config");
    assert!(!hf.cfg.is_moe());
    assert!(!hf.tie_word_embeddings);
    assert_eq!(hf.eos_ids, vec![106]);
    assert_eq!(hf.cfg.k_rot, vec![128, 256]);

    // Unsupported quantization mode must fail.
    let mut bad_mode = dense.clone();
    bad_mode["quantization_config"] = json!({"mode": "nvfp4", "group_size": 16});
    assert!(parse_hf_value(&bad_mode).is_err());

    // Unsupported affine bit width must fail.
    let mut bad_bits = dense.clone();
    bad_bits["quantization_config"] =
        json!({"mode": "affine", "bits": 7, "group_size": 64});
    assert!(parse_hf_value(&bad_bits).is_err());

    // Unsupported group size must fail.
    let mut bad_gs = dense.clone();
    bad_gs["quantization_config"] =
        json!({"mode": "affine", "bits": 4, "group_size": 16});
    assert!(parse_hf_value(&bad_gs).is_err());

    // Wrong model_type must fail.
    let mut bad_type = dense;
    bad_type["model_type"] = json!("llama");
    assert!(parse_hf_value(&bad_type).is_err());
}

#[test]
fn build_rope_freqs_and_infer_affine_spec_matrix() {
    assert_eq!(build_rope_freqs(512, 1.0).unwrap(), vec![1.0; 256]);
    let prop = build_rope_freqs(512, 0.25).unwrap();
    assert_eq!(prop.len(), 256);
    assert!(prop[..64].iter().all(|&v| v == 1.0));
    assert!(prop[64..].iter().all(|&v| v == 1e30));
    assert!(build_rope_freqs(512, 0.0).is_err());
    assert!(build_rope_freqs(512, 1.5).is_err());

    for bits in [2usize, 3, 4, 5, 6, 8] {
        for gs in [32usize, 64, 128] {
            let cols = 256;
            let rows = 8;
            let words = (cols / 32) * bits;
            let groups = cols / gs;
            let got = infer_affine_spec(
                "w",
                words,
                &[rows, groups],
                &[rows, groups],
                rows,
                cols,
            )
            .unwrap();
            assert_eq!(got, (bits, gs));
        }
    }
    assert!(infer_affine_spec("w", 56, &[8, 4], &[8, 4], 8, 256).is_err()); // bits=7
    assert!(infer_affine_spec("w", 32, &[8, 16], &[8, 16], 8, 256).is_err()); // gs=16
    assert!(infer_affine_spec("w", 32, &[8, 4], &[8, 2], 8, 256).is_err()); // mismatch
}

fn write_synthetic_2layer_moe(
    dir: &Path,
    prefix: &str,
    head_prefix: &str,
    tie_embeddings: bool,
    mxfp8: bool,
) -> (Vec<u32>, Vec<bf16>, Vec<bf16>, Vec<u32>, Vec<bf16>, Vec<bf16>) {
    let hidden = 256usize;
    let ff = 64usize;
    let ff_expert = 64usize;
    let n_expert = 4usize;
    let top_k = 2usize;
    let n_head = 4usize;
    let kv_swa = 2usize;
    let kv_global = 2usize;
    let head_dim_swa = 256usize;
    let head_dim = 512usize;
    let vocab = 64usize;

    let quant_json = if mxfp8 {
        json!({"mode": "mxfp8", "group_size": 32})
    } else {
        json!({
            "group_size": 64,
            "bits": 6,
            "mode": "affine",
            format!("{prefix}layers.0.mlp.gate_proj"): {
                "bits": 8,
                "group_size": 64,
                "mode": "affine"
            }
        })
    };
    let config = json!({
        "model_type": "gemma4",
        "eos_token_id": [1, 5],
        "text_config": {
            "hidden_size": hidden,
            "intermediate_size": ff,
            "moe_intermediate_size": ff_expert,
            "enable_moe_block": true,
            "num_experts": n_expert,
            "top_k_experts": top_k,
            "num_hidden_layers": 2,
            "num_attention_heads": n_head,
            "num_key_value_heads": kv_swa,
            "num_global_key_value_heads": kv_global,
            "head_dim": head_dim_swa,
            "global_head_dim": head_dim,
            "attention_k_eq_v": true,
            "layer_types": ["sliding_attention", "full_attention"],
            "sliding_window": 1024,
            "final_logit_softcapping": 30.0,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": tie_embeddings,
            "vocab_size": vocab,
            "max_position_embeddings": 1024,
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional"
                },
                "sliding_attention": {
                    "rope_theta": 10000.0,
                    "rope_type": "default"
                }
            }
        },
        "quantization": quant_json
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&config).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&json!({
            "model": {
                "vocab": {
                    "<eos>": 1,
                    "<bos>": 2,
                    "<turn|>": 5,
                    "<|tool_response>": 6
                }
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let mut st = SafetensorsBuilder::new();
    let push_lin =
        |st: &mut SafetensorsBuilder, base: &str, r: usize, c: usize, seed: u32| {
            if mxfp8 {
                st.push_mxfp8_2d(base, r, c, true);
            } else {
                st.push_affine_2d(base, r, c, 8, 64, seed);
            }
        };

    push_lin(&mut st, &format!("{prefix}embed_tokens"), vocab, hidden, 1);
    if !tie_embeddings {
        push_lin(&mut st, &format!("{head_prefix}lm_head"), vocab, hidden, 99);
    }
    st.push_f32(format!("{prefix}norm.weight"), &[hidden], &vec![1.0; hidden]);

    let mut saved_l0 =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());

    for il in 0..2 {
        let lp = format!("{prefix}layers.{il}");
        let is_swa = il == 0;
        let d = if is_swa { head_dim_swa } else { head_dim };
        let qw = n_head * d;
        let kw = (if is_swa { kv_swa } else { kv_global }) * d;
        let seed0 = 100 * (il as u32 + 1);

        st.push_f32(
            format!("{lp}.input_layernorm.weight"),
            &[hidden],
            &vec![1.0; hidden],
        );
        st.push_f32(
            format!("{lp}.post_attention_layernorm.weight"),
            &[hidden],
            &vec![1.0; hidden],
        );
        st.push_f32(
            format!("{lp}.pre_feedforward_layernorm.weight"),
            &[hidden],
            &vec![1.0; hidden],
        );
        st.push_f32(
            format!("{lp}.post_feedforward_layernorm.weight"),
            &[hidden],
            &vec![1.0; hidden],
        );
        st.push_f32(
            format!("{lp}.post_feedforward_layernorm_1.weight"),
            &[hidden],
            &vec![1.0; hidden],
        );
        st.push_f32(
            format!("{lp}.pre_feedforward_layernorm_2.weight"),
            &[hidden],
            &vec![1.0; hidden],
        );
        st.push_f32(
            format!("{lp}.post_feedforward_layernorm_2.weight"),
            &[hidden],
            &vec![1.0; hidden],
        );
        st.push_f32(format!("{lp}.layer_scalar"), &[1], &[1.0]);

        st.push_f32(format!("{lp}.self_attn.q_norm.weight"), &[d], &vec![1.0; d]);
        st.push_f32(format!("{lp}.self_attn.k_norm.weight"), &[d], &vec![1.0; d]);
        push_lin(&mut st, &format!("{lp}.self_attn.q_proj"), qw, hidden, seed0 + 1);
        push_lin(&mut st, &format!("{lp}.self_attn.k_proj"), kw, hidden, seed0 + 2);
        // Layer 1 is full_attention with attention_k_eq_v = true: omit v_proj.
        if is_swa {
            push_lin(&mut st, &format!("{lp}.self_attn.v_proj"), kw, hidden, seed0 + 3);
        }
        push_lin(&mut st, &format!("{lp}.self_attn.o_proj"), hidden, qw, seed0 + 4);

        push_lin(&mut st, &format!("{lp}.mlp.gate_proj"), ff, hidden, seed0 + 5);
        push_lin(&mut st, &format!("{lp}.mlp.up_proj"), ff, hidden, seed0 + 6);
        push_lin(&mut st, &format!("{lp}.mlp.down_proj"), hidden, ff, seed0 + 7);

        let router_w: Vec<bf16> = (0..n_expert * hidden)
            .map(|i| bf16::from_f32(((i % 13) as f32 - 6.0) * 0.01))
            .collect();
        st.push_bf16(
            format!("{lp}.router.proj.weight"),
            &[n_expert, hidden],
            &router_w,
        );
        st.push_f32(format!("{lp}.router.scale"), &[hidden], &vec![1.0; hidden]);
        st.push_f32(
            format!("{lp}.router.per_expert_scale"),
            &[n_expert],
            &vec![1.0; n_expert],
        );

        let g_base = format!("{lp}.experts.switch_glu.gate_proj");
        let u_base = format!("{lp}.experts.switch_glu.up_proj");
        let d_base = format!("{lp}.experts.switch_glu.down_proj");
        if mxfp8 {
            st.push_mxfp8_3d(&g_base, n_expert, ff_expert, hidden);
            st.push_mxfp8_3d(&u_base, n_expert, ff_expert, hidden);
            st.push_mxfp8_3d(&d_base, n_expert, hidden, ff_expert);
        } else {
            let (gc, gs, gb) = st.push_affine_3d(
                &g_base,
                n_expert,
                ff_expert,
                hidden,
                6,
                64,
                seed0 + 10,
            );
            let (uc, us, ub) = st.push_affine_3d(
                &u_base,
                n_expert,
                ff_expert,
                hidden,
                6,
                64,
                seed0 + 20,
            );
            st.push_affine_3d(&d_base, n_expert, hidden, ff_expert, 6, 64, seed0 + 30);
            if il == 0 {
                saved_l0 = (gc, gs, gb, uc, us, ub);
            }
        }
    }

    // Optional skipped tensors (vision + MTP).
    st.push_f32("vision_tower.dummy.weight", &[4], &[1.0, 2.0, 3.0, 4.0]);
    st.push_f32("language_model.mtp.dummy.weight", &[4], &[0.0, 0.0, 0.0, 0.0]);

    st.write_to(&dir.join("model.safetensors"));
    saved_l0
}

#[test]
fn load_and_forward_synthetic_2layer_moe_mlx() {
    let Ok(ctx) = MetalContext::new() else {
        eprintln!("skipping GPU forward smoke test: no Metal/Vulkan device");
        return;
    };

    let tmp = TempDir::new("gemma4-mlx-affine");
    let (gc, gs, gb, uc, us, ub) = write_synthetic_2layer_moe(
        tmp.path(),
        "language_model.model.",
        "language_model.",
        true,
        false,
    );

    let model = Gemma4Model::load_locked(&ctx, tmp.path(), || Ok(()))
        .expect("load synthetic 2-layer Gemma 4 MoE MLX model");

    assert!(model.gguf.is_none());
    assert!(!model.weight_buffers().is_empty());
    assert!(!model.q8x);
    assert!(!model.q8x_experts);
    assert!(!model.xh_experts);
    assert_eq!(model.cfg.k_rot, vec![128, 64]);
    assert!(model.layers[0].v.is_some());
    assert!(model.layers[1].v.is_none()); // attention_k_eq_v omitted v_proj
    assert_eq!(model.stop_ids, vec![1, 5, 6]);

    // Verify byte-exact interleaving of experts.switch_glu.{gate_proj, up_proj}.
    let gu_mlx = model.layers[0]
        .moe
        .as_ref()
        .unwrap()
        .gate_up_exps
        .mlx
        .as_ref()
        .expect("MLX gate_up_exps");
    let n_expert = 4usize;
    let ff = 64usize;
    let code_words = (256 / 32) * 6;
    let groups = 256 / 64;
    assert_eq!(gu_mlx.bits, 6);
    assert_eq!(gu_mlx.group_size, 64);
    assert_eq!(gu_mlx.codes.shape(), [n_expert * 2 * ff, code_words]);

    let loaded_codes: Vec<u32> = gu_mlx
        .codes
        .raw_bytes()
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let loaded_scales: Vec<u16> = gu_mlx
        .scales
        .raw_bytes()
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let loaded_biases: Vec<u16> = gu_mlx
        .biases
        .raw_bytes()
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect();

    for e in 0..n_expert {
        let g_c_src = &gc[e * ff * code_words..(e + 1) * ff * code_words];
        let u_c_src = &uc[e * ff * code_words..(e + 1) * ff * code_words];
        assert_eq!(
            &loaded_codes[(2 * e) * ff * code_words..(2 * e + 1) * ff * code_words],
            g_c_src
        );
        assert_eq!(
            &loaded_codes[(2 * e + 1) * ff * code_words..(2 * e + 2) * ff * code_words],
            u_c_src
        );
        let g_s_src: Vec<u16> = gs[e * ff * groups..(e + 1) * ff * groups]
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let u_s_src: Vec<u16> = us[e * ff * groups..(e + 1) * ff * groups]
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(
            &loaded_scales[(2 * e) * ff * groups..(2 * e + 1) * ff * groups],
            g_s_src.as_slice()
        );
        assert_eq!(
            &loaded_scales[(2 * e + 1) * ff * groups..(2 * e + 2) * ff * groups],
            u_s_src.as_slice()
        );
        let g_b_src: Vec<u16> = gb[e * ff * groups..(e + 1) * ff * groups]
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let u_b_src: Vec<u16> = ub[e * ff * groups..(e + 1) * ff * groups]
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(
            &loaded_biases[(2 * e) * ff * groups..(2 * e + 1) * ff * groups],
            g_b_src.as_slice()
        );
        assert_eq!(
            &loaded_biases[(2 * e + 1) * ff * groups..(2 * e + 2) * ff * groups],
            u_b_src.as_slice()
        );
    }

    // Smoke-test decode (m=1), verify (m=3), and chunked prefill (m=6 > MAX_ROWS).
    let mut state = model.new_state(&ctx, 64).expect("state");
    let scratch = model.new_scratch(&ctx, 64).expect("scratch");
    for seq in [&[2u32][..], &[3, 4, 7][..], &[8, 9, 10, 11, 12, 13][..]] {
        model
            .forward(&ctx, &mut state, &scratch, seq, Logits::Last)
            .unwrap_or_else(|e| panic!("forward failed for m={}: {e:#}", seq.len()));
        let logits = scratch.logits_last.to_f32().expect("read logits");
        assert_eq!(logits.len(), model.cfg.vocab);
        assert!(
            logits.iter().all(|v| v.is_finite() && v.abs() <= 30.001),
            "non-finite or un-softcapped logits for m={}",
            seq.len()
        );
    }
}

#[test]
fn load_and_forward_synthetic_mxfp8_model_prefix_untied() {
    let Ok(ctx) = MetalContext::new() else {
        eprintln!("skipping GPU MXFP8 smoke test: no Metal/Vulkan device");
        return;
    };

    let tmp = TempDir::new("gemma4-mlx-mxfp8");
    write_synthetic_2layer_moe(tmp.path(), "model.", "", false, true);

    let model = Gemma4Model::load_locked(&ctx, tmp.path(), || Ok(()))
        .expect("load synthetic MXFP8 Gemma 4 MoE model");
    assert!(model.lm_head.is_some());

    let mut state = model.new_state(&ctx, 32).expect("state");
    let scratch = model.new_scratch(&ctx, 32).expect("scratch");
    model
        .forward(&ctx, &mut state, &scratch, &[2, 3], Logits::Last)
        .expect("MXFP8 forward");
    let logits = scratch.logits_last.to_f32().expect("read logits");
    assert!(logits.iter().all(|v| v.is_finite() && v.abs() <= 30.001));
}

#[test]
fn unconsumed_unexpected_tensor_fails_loudly() {
    let Ok(ctx) = MetalContext::new() else {
        eprintln!("skipping unconsumed-tensor test: no Metal/Vulkan device");
        return;
    };

    let tmp = TempDir::new("gemma4-mlx-unexpected");
    write_synthetic_2layer_moe(
        tmp.path(),
        "language_model.model.",
        "language_model.",
        true,
        false,
    );
    // Re-open the shard and append an unexpected tensor.
    let ckpt = Checkpoint::open(tmp.path()).unwrap();
    let mut st = SafetensorsBuilder::new();
    for name in ckpt.names() {
        let meta = ckpt.meta(name).unwrap();
        let dtype_str = match &meta.dtype {
            SafetensorsDType::BF16 => "BF16",
            SafetensorsDType::F16 => "F16",
            SafetensorsDType::F32 => "F32",
            SafetensorsDType::U32 => "U32",
            SafetensorsDType::U8 => "U8",
            SafetensorsDType::F8E4M3 => "F8_E4M3",
            SafetensorsDType::I64 => "I64",
            SafetensorsDType::Other(s) => s.as_str(),
        };
        let raw = ckpt.read(name).unwrap();
        st.push(name, dtype_str, &meta.shape, &raw);
    }
    st.push_f32("language_model.model.unexpected_weight", &[4], &[0.0; 4]);
    st.write_to(&tmp.path().join("model.safetensors"));

    let err = Gemma4Model::load_locked(&ctx, tmp.path(), || Ok(()))
        .err()
        .expect("must reject unexpected tensor");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("unconsumed tensor"),
        "expected unconsumed tensor error, got: {msg}"
    );
}
