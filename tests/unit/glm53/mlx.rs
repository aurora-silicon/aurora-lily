use super::*;
use serde_json::json;

fn full_glm53_config_json() -> serde_json::Value {
    let mut layer_types = Vec::with_capacity(45);
    for il in 0..45 {
        if il % 4 != 3 {
            layer_types.push("linear_attention");
        } else {
            layer_types.push("deepseek_sparse_attention");
        }
    }
    json!({
        "model_type": "glm5_next",
        "text_config": {
            "hidden_size": 4096,
            "vocab_size": 154880,
            "intermediate_size": 12288,
            "moe_intermediate_size": 2048,
            "n_routed_experts": 288,
            "num_experts_per_tok": 8,
            "first_k_dense_replace": 3,
            "routed_scaling_factor": 2.5,
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-5,
            "num_attention_heads": 64,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "index_kpool": 4,
            "index_kpool_always_select_tail": true,
            "index_kpool_compress": true,
            "indexer_rope_interleave": true,
            "linear_num_heads": 64,
            "linear_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "hc_mult": 4,
            "hc_sinkhorn_iters": 20,
            "hc_eps": 1e-6,
            "num_hidden_layers": 45,
            "num_nextn_predict_layers": 1,
            "layer_types": layer_types,
            "bos_token_id": 154822,
            "eos_token_id": [154820, 154827, 154829]
        },
        "quantization": {
            "group_size": 64,
            "bits": 2,
            "mode": "affine",
            "model.embed_tokens": { "group_size": 64, "bits": 8, "mode": "affine" },
            "lm_head": { "group_size": 64, "bits": 4, "mode": "affine" }
        }
    })
}

#[test]
fn parses_and_validates_full_glm53_config_json() {
    let val = full_glm53_config_json();
    let cfg = Config::from_config_json(&val).expect("valid glm5_next config");
    assert_eq!(cfg.n_layer, 46);
    assert_eq!(cfg.n_trunk, 45);
    assert_eq!(cfg.hidden, 4096);
    assert_eq!(cfg.vocab, 154880);
    assert_eq!(cfg.ff_dense, 12288);
    assert_eq!(cfg.ff_expert, 2048);
    assert_eq!(cfg.n_expert, 288);
    assert_eq!(cfg.n_expert_used, 8);
    assert_eq!(cfg.n_leading_dense, 3);
    assert_eq!(cfg.q_lora, 1536);
    assert_eq!(cfg.kv_lora, 512);
    assert_eq!(cfg.key_dim, 256);
    assert_eq!(cfg.value_dim, 256);
    assert_eq!(cfg.indexer_heads, 32);
    assert_eq!(cfg.indexer_dim, 128);
    assert_eq!(cfg.indexer_top_k, 2048);
    assert_eq!(cfg.indexer_pool, 4);
    assert_eq!(cfg.n_hc, 4);
    assert_eq!(cfg.sinkhorn_iters, 20);
    assert_eq!((cfg.eos, cfg.eot, cfg.eom), (154820, 154827, 154829));
    assert_eq!(cfg.kinds[0], LayerKind::Kda);
    assert_eq!(cfg.kinds[3], LayerKind::Dsa);
    assert_eq!(cfg.kinds[45], LayerKind::Dsa);

    assert_eq!(quant_spec(&val, "anything"), Some((64, 2, "affine")));
    assert_eq!(
        quant_spec(&val, "language_model.model.embed_tokens"),
        Some((64, 8, "affine"))
    );
    assert_eq!(quant_spec(&val, "lm_head"), Some((64, 4, "affine")));
}

#[test]
fn rejects_wrong_model_type() {
    let val = json!({ "model_type": "other", "num_hidden_layers": 1 });
    assert!(Config::from_config_json(&val).is_err());
}

#[test]
fn empty_gguf_stub_opens_and_cleans_up() {
    let g = empty_gguf().expect("empty gguf");
    assert_eq!(g.tensors.len(), 0);
    assert!(g.metadata.is_empty());
    assert!(!g.path.exists(), "temporary stub must be removed after open");
}

struct StWriter {
    header: serde_json::Map<String, serde_json::Value>,
    data: Vec<u8>,
}

impl StWriter {
    fn new() -> Self {
        Self { header: serde_json::Map::new(), data: Vec::new() }
    }

    fn push(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) {
        let start = self.data.len() as u64;
        self.data.extend_from_slice(bytes);
        let end = self.data.len() as u64;
        self.header.insert(
            name.to_string(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }

    fn push_bf16(&mut self, name: &str, shape: &[usize], fill: f32) {
        let n: usize = shape.iter().product();
        let vals: Vec<u16> = vec![bf16::from_f32(fill).to_bits(); n];
        self.push(name, "BF16", shape, bytemuck::cast_slice(&vals));
    }

    fn push_f32(&mut self, name: &str, shape: &[usize], fill: f32) {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = vec![fill; n];
        self.push(name, "F32", shape, bytemuck::cast_slice(&vals));
    }

    fn push_affine(
        &mut self,
        base: &str,
        leading: &[usize],
        cols: usize,
        bits: usize,
        gs: usize,
    ) {
        let words = (cols / 32) * bits;
        let groups = cols / gs;
        let mut ws = leading.to_vec();
        ws.push(words);
        let mut ss = leading.to_vec();
        ss.push(groups);
        let w_len: usize = ws.iter().product();
        let g_len: usize = ss.iter().product();
        let w_vals = vec![0x1234_5678u32; w_len];
        let s_vals = vec![bf16::from_f32(0.25).to_bits(); g_len];
        let b_vals = vec![bf16::from_f32(-0.125).to_bits(); g_len];
        self.push(&format!("{base}.weight"), "U32", &ws, bytemuck::cast_slice(&w_vals));
        self.push(
            &format!("{base}.scales"),
            "BF16",
            &ss,
            bytemuck::cast_slice(&s_vals),
        );
        self.push(
            &format!("{base}.biases"),
            "BF16",
            &ss,
            bytemuck::cast_slice(&b_vals),
        );
    }

    fn write_to(&self, path: &Path) {
        let hdr = serde_json::to_vec(&self.header).expect("serialize header");
        let mut file = Vec::with_capacity(8 + hdr.len() + self.data.len());
        file.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        file.extend_from_slice(&hdr);
        file.extend_from_slice(&self.data);
        std::fs::write(path, file).expect("write safetensors");
    }
}

#[test]
fn loads_synthetic_glm53_mlx_checkpoint() {
    let Ok(ctx) = MetalContext::new() else {
        return;
    };
    let dir =
        std::env::temp_dir().join(format!("lily-glm53-mlx-syn-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");

    let h = 64;
    let vocab = 32;
    let ff_dense = 64;
    let ff_exp = 32;
    let n_exp = 4;
    let k_exp = 2;
    let n_head = 2;
    let key_dim = 32;
    let value_dim = 32;
    let q_lora = 32;
    let kv_lora = 64;
    let idx_h = 2;
    let idx_d = 32;
    let idx_pool = 4;
    let kda_h = 2;
    let kda_d = 32;
    let kda_conv = 4;
    let kda_proj = kda_h * kda_d;
    let hc_mult = 4;
    let hc_dim = hc_mult * h;
    let hc_mix = hc_mult * (hc_mult + 2);

    let cfg = json!({
        "model_type": "glm5_next",
        "hidden_size": h,
        "vocab_size": vocab,
        "intermediate_size": ff_dense,
        "moe_intermediate_size": ff_exp,
        "n_routed_experts": n_exp,
        "num_experts_per_tok": k_exp,
        "first_k_dense_replace": 1,
        "num_attention_heads": n_head,
        "key_dim": key_dim,
        "v_head_dim": value_dim,
        "q_lora_rank": q_lora,
        "kv_lora_rank": kv_lora,
        "index_n_heads": idx_h,
        "index_head_dim": idx_d,
        "index_topk": 8,
        "index_kpool": idx_pool,
        "linear_num_heads": kda_h,
        "linear_head_dim": kda_d,
        "linear_conv_kernel_dim": kda_conv,
        "hc_mult": hc_mult,
        "hc_sinkhorn_iters": 4,
        "hc_eps": 1e-6,
        "rms_norm_eps": 1e-5,
        "num_hidden_layers": 2,
        "num_nextn_predict_layers": 1,
        "layer_types": ["linear_attention", "deepseek_sparse_attention"],
        "bos_token_id": 1,
        "eos_token_id": [2, 3, 4],
        "quantization": { "group_size": 32, "bits": 4, "mode": "affine" }
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

    let mut w = StWriter::new();
    let mp = "language_model.model.";
    w.push_affine(&format!("{mp}embed_tokens"), &[vocab], h, 8, 32);
    w.push_affine("language_model.lm_head", &[vocab], h, 4, 32);
    w.push_f32(&format!("{mp}norm.weight"), &[h], 1.0);

    // Layer 0: KDA + Dense.
    let l0 = format!("{mp}layers.0.");
    w.push_f32(&format!("{l0}input_layernorm.weight"), &[h], 1.0);
    w.push_f32(&format!("{l0}post_attention_layernorm.weight"), &[h], 1.0);
    for side in ["attn_hc", "ffn_hc"] {
        w.push_bf16(&format!("{l0}{side}.fn"), &[hc_mix, hc_dim], 0.01);
        w.push_f32(&format!("{l0}{side}.scale"), &[3], 0.1);
        w.push_f32(&format!("{l0}{side}.base"), &[hc_mix], 0.0);
    }
    let sa0 = format!("{l0}self_attn");
    w.push_affine(&format!("{sa0}.q_proj"), &[kda_proj], h, 2, 32);
    w.push_affine(&format!("{sa0}.k_proj"), &[kda_proj], h, 2, 32);
    w.push_affine(&format!("{sa0}.v_proj"), &[kda_proj], h, 2, 32);
    w.push_affine(&format!("{sa0}.o_proj"), &[h], kda_proj, 4, 32);
    w.push_affine(&format!("{sa0}.b_proj"), &[kda_h], h, 4, 32);
    w.push_affine(&format!("{sa0}.g_a_proj"), &[kda_d], h, 4, 32);
    w.push_affine(&format!("{sa0}.g_b_proj"), &[kda_proj], kda_d, 4, 32);
    w.push_affine(&format!("{sa0}.forget_gate.f_a_proj"), &[kda_d], h, 4, 32);
    w.push_affine(&format!("{sa0}.forget_gate.f_b_proj"), &[kda_proj], kda_d, 4, 32);
    w.push_f32(&format!("{sa0}.forget_gate.A_log"), &[kda_h], -1.0);
    w.push_f32(&format!("{sa0}.forget_gate.dt_bias"), &[kda_proj], 0.0);
    w.push_f32(&format!("{sa0}.o_norm.weight"), &[kda_d], 1.0);
    w.push_f32(&format!("{sa0}.conv1d.weight"), &[3 * kda_proj, kda_conv, 1], 0.1);
    w.push_affine(&format!("{l0}mlp.gate_proj"), &[ff_dense], h, 4, 32);
    w.push_affine(&format!("{l0}mlp.up_proj"), &[ff_dense], h, 4, 32);
    w.push_affine(&format!("{l0}mlp.down_proj"), &[h], ff_dense, 4, 32);

    // Layer 1 (DSA + MoE with indexer) and Layer 2 (MTP DSA + MoE without indexer/hc).
    for il in [1usize, 2usize] {
        let lp = format!("{mp}layers.{il}.");
        w.push_f32(&format!("{lp}input_layernorm.weight"), &[h], 1.0);
        w.push_f32(&format!("{lp}post_attention_layernorm.weight"), &[h], 1.0);
        if il < 2 {
            for side in ["attn_hc", "ffn_hc"] {
                w.push_bf16(&format!("{lp}{side}.fn"), &[hc_mix, hc_dim], 0.01);
                w.push_f32(&format!("{lp}{side}.scale"), &[3], 0.1);
                w.push_f32(&format!("{lp}{side}.base"), &[hc_mix], 0.0);
            }
        }
        let sa = format!("{lp}self_attn");
        w.push_affine(&format!("{sa}.q_a_proj"), &[q_lora], h, 4, 32);
        w.push_f32(&format!("{sa}.q_a_layernorm.weight"), &[q_lora], 1.0);
        w.push_affine(&format!("{sa}.q_b_proj"), &[n_head * key_dim], q_lora, 4, 32);
        w.push_affine(&format!("{sa}.kv_a_proj_with_mqa"), &[kv_lora], h, 4, 32);
        w.push_f32(&format!("{sa}.kv_a_layernorm.weight"), &[kv_lora], 1.0);
        w.push_bf16(&format!("{sa}.embed_q.weight"), &[n_head, kv_lora, key_dim], 0.01);
        w.push_bf16(
            &format!("{sa}.unembed_out.weight"),
            &[n_head, value_dim, kv_lora],
            0.01,
        );
        w.push_affine(&format!("{sa}.o_proj"), &[h], n_head * value_dim, 4, 32);
        if il < 2 {
            let ix = format!("{sa}.indexer");
            w.push_affine(&format!("{ix}.wk"), &[idx_d], h, 4, 32);
            w.push_affine(&format!("{ix}.wq_b"), &[idx_h * idx_d], q_lora, 4, 32);
            w.push_affine(&format!("{ix}.weights_proj"), &[idx_h], h, 4, 32);
            w.push_affine(
                &format!("{ix}.index_kpool_compress_gate"),
                &[idx_d],
                h,
                4,
                32,
            );
            w.push_f32(&format!("{ix}.k_norm.weight"), &[idx_d], 1.0);
            w.push_f32(&format!("{ix}.k_norm.bias"), &[idx_d], 0.0);
            w.push_bf16(
                &format!("{ix}.index_kpool_compress_ape"),
                &[idx_pool, idx_d],
                0.0,
            );
        }
        let mlp = format!("{lp}mlp");
        w.push_affine(&format!("{mlp}.gate"), &[n_exp], h, 8, 32);
        w.push_f32(&format!("{mlp}.gate.e_score_correction_bias"), &[n_exp], 0.0);
        w.push_affine(&format!("{mlp}.shared_experts.gate_proj"), &[ff_exp], h, 4, 32);
        w.push_affine(&format!("{mlp}.shared_experts.up_proj"), &[ff_exp], h, 4, 32);
        w.push_affine(&format!("{mlp}.shared_experts.down_proj"), &[h], ff_exp, 4, 32);
        // 3D switch_mlp stacks `[E, out, words]`.
        w.push_affine(
            &format!("{mlp}.switch_mlp.gate_proj"),
            &[n_exp, ff_exp],
            h,
            2,
            32,
        );
        w.push_affine(&format!("{mlp}.switch_mlp.up_proj"), &[n_exp, ff_exp], h, 2, 32);
        w.push_affine(
            &format!("{mlp}.switch_mlp.down_proj"),
            &[n_exp, h],
            ff_exp,
            2,
            32,
        );
    }

    let mtp = format!("{mp}layers.2.");
    w.push_affine(&format!("{mtp}eh_proj"), &[h], 2 * h, 4, 32);
    w.push_f32(&format!("{mtp}enorm.weight"), &[h], 1.0);
    w.push_f32(&format!("{mtp}hnorm.weight"), &[h], 1.0);
    w.push_f32(&format!("{mtp}shared_head.norm.weight"), &[h], 1.0);
    w.write_to(&dir.join("model.safetensors"));

    let model = load_model_inner(&ctx, &dir, false).expect("load synthetic glm53 mlx");
    assert_eq!(model.cfg.n_layer, 3);
    assert!(!model.weight_buffers().is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}
