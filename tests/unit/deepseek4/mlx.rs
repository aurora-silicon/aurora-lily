use super::*;
use half::bf16;
use serde_json::json;

fn e2m1_ref(code: u8) -> f32 {
    const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = MAG[(code & 7) as usize];
    if code & 8 != 0 { -v } else { v }
}

fn ue8m0_ref(e: u8) -> f32 {
    assert!(e < 255, "255 is NaN in OCP MXFP4");
    if e == 0 {
        f32::from_bits(0x0040_0000) // 2^-127
    } else {
        f32::from_bits((u32::from(e)) << 23) // 2^(e - 127)
    }
}

#[test]
fn mxfp4_repack_matches_ggml_dequant_bit_for_bit() {
    // Cover every finite UE8M0 exponent (0..=254) and every E2M1 code (0..=15)
    // across all 32 positions in a block.
    let blocks = 255usize;
    let mut words = vec![0u32; blocks * 4];
    let mut scales = vec![0u8; blocks];
    let mut expected = vec![0f32; blocks * 32];

    for b in 0..blocks {
        let e = b as u8;
        scales[b] = e;
        let s = ue8m0_ref(e);
        for i in 0..32usize {
            let code = ((b * 7 + i * 3 + 1) & 0xf) as u8;
            words[b * 4 + i / 8] |= u32::from(code) << ((i % 8) * 4);
            expected[b * 32 + i] = e2m1_ref(code) * s;
        }
    }

    let mut ggml_bytes = vec![0u8; blocks * MXFP4_BLOCK_BYTES];
    repack_mlx_mxfp4_to_ggml(&words, &scales, &mut ggml_bytes).expect("repack");

    let mut decoded = vec![0f32; blocks * 32];
    crate::gguf::dequantize(GgmlType::Mxfp4, &ggml_bytes, &mut decoded)
        .expect("gguf dequantize");

    for (idx, (&got, &want)) in decoded.iter().zip(&expected).enumerate() {
        // GGML's `KVALUES_MXFP4` table stores integer `0i8` for both E2M1 `+0.0`
        // (code 0) and `-0.0` (code 8), so negative zero normalizes to `+0.0`.
        if want == 0.0 {
            assert_eq!(
                got,
                0.0,
                "expected zero at block {} elem {}, got {got}",
                idx / 32,
                idx % 32
            );
            continue;
        }
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "mismatch at block {} elem {}: got {got} ({:#x}), want {want} ({:#x})",
            idx / 32,
            idx % 32,
            got.to_bits(),
            want.to_bits()
        );
    }
}

fn full_ds4_config_json() -> serde_json::Value {
    let compress_ratios: Vec<usize> = (0..43)
        .map(|il| match il {
            0 | 1 => 0,
            _ if il % 2 == 0 => 4,
            _ => 128,
        })
        .collect();
    json!({
        "model_type": "deepseek_v4",
        "hidden_size": 4096,
        "num_hidden_layers": 43,
        "vocab_size": 129280,
        "head_dim": 512,
        "num_attention_heads": 64,
        "num_key_value_heads": 1,
        "q_lora_rank": 1024,
        "o_lora_rank": 1024,
        "o_groups": 8,
        "qk_rope_head_dim": 64,
        "index_head_dim": 128,
        "index_n_heads": 64,
        "index_topk": 512,
        "n_routed_experts": 256,
        "num_experts_per_tok": 6,
        "moe_intermediate_size": 2048,
        "n_shared_experts": 1,
        "num_hash_layers": 3,
        "hc_mult": 4,
        "hc_eps": 1e-6,
        "hc_sinkhorn_iters": 20,
        "routed_scaling_factor": 1.5,
        "swiglu_limit": 10.0,
        "sliding_window": 128,
        "compress_rope_theta": 160000,
        "compress_ratios": compress_ratios,
        "rope_theta": 10000,
        "rope_scaling": {
            "type": "yarn",
            "factor": 16.0,
            "original_max_position_embeddings": 65536,
            "beta_fast": 32.0,
            "beta_slow": 1.0
        },
        "rms_norm_eps": 1e-6,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "quantization": {
            "group_size": 64,
            "bits": 4,
            "mode": "affine",
            "model.layers.0.attn.wkv": { "group_size": 32, "bits": 8, "mode": "mxfp8" },
            "model.layers.0.ffn.switch_mlp.gate_proj": { "group_size": 32, "bits": 4, "mode": "mxfp4" }
        }
    })
}

#[test]
fn parses_and_validates_full_ds4_config_json() {
    let val = full_ds4_config_json();
    let cfg = Config::from_config_json(&val).expect("valid deepseek_v4 config");
    assert_eq!(cfg.n_layer, 43);
    assert_eq!(cfg.hidden, 4096);
    assert_eq!(cfg.vocab, 129280);
    assert_eq!(cfg.n_head, 64);
    assert_eq!(cfg.head_dim, 512);
    assert_eq!(cfg.n_rot, 64);
    assert_eq!(cfg.q_lora, 1024);
    assert_eq!(cfg.o_lora, 1024);
    assert_eq!(cfg.o_groups, 8);
    assert_eq!(cfg.n_expert, 256);
    assert_eq!(cfg.n_expert_used, 6);
    assert_eq!(cfg.ff_expert, 2048);
    assert_eq!(cfg.n_hash_layer, 3);
    assert_eq!(cfg.window, 128);
    assert_eq!(cfg.indexer_heads, 64);
    assert_eq!(cfg.indexer_dim, 128);
    assert_eq!(cfg.indexer_top_k, 512);
    assert_eq!(cfg.n_hc, 4);
    assert_eq!(cfg.eos, 1);
    assert_eq!(cfg.ratio(0), 0);
    assert_eq!(cfg.ratio(2), 4);
    assert_eq!(cfg.ratio(3), 128);
    assert_eq!(quant_spec(&val, "model.layers.0.attn.wkv"), Some((32, 8, "mxfp8")));
    assert_eq!(
        quant_spec(&val, "model.layers.0.ffn.switch_mlp.gate_proj"),
        Some((32, 4, "mxfp4"))
    );
}

#[test]
fn rejects_wrong_ds4_model_type() {
    let val = json!({ "model_type": "deepseek_v3", "num_hidden_layers": 1 });
    assert!(Config::from_config_json(&val).is_err());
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

    fn push_f16(&mut self, name: &str, shape: &[usize], fill: f32) {
        let n: usize = shape.iter().product();
        let vals: Vec<u16> = vec![half::f16::from_f32(fill).to_bits(); n];
        self.push(name, "F16", shape, bytemuck::cast_slice(&vals));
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
        let w_vals = vec![0x0102_0304u32; w_len];
        let s_vals = vec![bf16::from_f32(0.5).to_bits(); g_len];
        let b_vals = vec![bf16::from_f32(0.0).to_bits(); g_len];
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

    fn push_mxfp8(&mut self, base: &str, leading: &[usize], cols: usize) {
        let mut ws = leading.to_vec();
        ws.push(cols / 4);
        let mut ss = leading.to_vec();
        ss.push(cols / 32);
        let w_len: usize = ws.iter().product();
        let s_len: usize = ss.iter().product();
        let w_vals = vec![0x3838_3838u32; w_len];
        let s_vals = vec![127u8; s_len];
        self.push(&format!("{base}.weight"), "U32", &ws, bytemuck::cast_slice(&w_vals));
        self.push(&format!("{base}.scales"), "U8", &ss, &s_vals);
    }

    fn push_mxfp4(&mut self, base: &str, leading: &[usize], cols: usize) {
        let mut ws = leading.to_vec();
        ws.push(cols / 8);
        let mut ss = leading.to_vec();
        ss.push(cols / 32);
        let w_len: usize = ws.iter().product();
        let s_len: usize = ss.iter().product();
        let w_vals = vec![0x7654_3210u32; w_len];
        let s_vals = vec![127u8; s_len];
        self.push(&format!("{base}.weight"), "U32", &ws, bytemuck::cast_slice(&w_vals));
        self.push(&format!("{base}.scales"), "U8", &ss, &s_vals);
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
fn loads_synthetic_ds4_mlx_checkpoint() {
    let Ok(ctx) = MetalContext::new() else {
        return;
    };
    let dir =
        std::env::temp_dir().join(format!("lily-ds4-mlx-syn-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");

    let h = 64;
    let vocab = 16;
    let n_head = 4;
    let head_dim = 32;
    let q_lora = 32;
    let o_lora = 32;
    let o_groups = 2;
    let group_in = (n_head / o_groups) * head_dim;
    let n_exp = 4;
    let k_exp = 2;
    let ff_exp = 32;
    let idx_h = 2;
    let idx_d = 32;
    let hc_mult = 4;
    let hc_dim = hc_mult * h;
    let hc_mix = hc_mult * (hc_mult + 2);

    let cfg = json!({
        "model_type": "deepseek_v4",
        "hidden_size": h,
        "num_hidden_layers": 2,
        "vocab_size": vocab,
        "head_dim": head_dim,
        "num_attention_heads": n_head,
        "num_key_value_heads": 1,
        "q_lora_rank": q_lora,
        "o_lora_rank": o_lora,
        "o_groups": o_groups,
        "qk_rope_head_dim": 16,
        "index_head_dim": idx_d,
        "index_n_heads": idx_h,
        "index_topk": 8,
        "n_routed_experts": n_exp,
        "num_experts_per_tok": k_exp,
        "moe_intermediate_size": ff_exp,
        "n_shared_experts": 1,
        "num_hash_layers": 1,
        "hc_mult": hc_mult,
        "hc_eps": 1e-6,
        "hc_sinkhorn_iters": 4,
        "routed_scaling_factor": 1.5,
        "swiglu_limit": 10.0,
        "sliding_window": 16,
        "compress_rope_theta": 160000,
        "compress_ratios": [0, 4],
        "rope_theta": 10000,
        "rms_norm_eps": 1e-6,
        "eos_token_id": 1,
        "quantization": { "group_size": 32, "bits": 4, "mode": "affine" }
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

    let mut w = StWriter::new();
    w.push_affine("model.embed_tokens", &[vocab], h, 8, 32);
    w.push_affine("lm_head", &[vocab], h, 8, 32);
    w.push_f32("model.norm.weight", &[h], 1.0);
    w.push_bf16("model.hc_head.fn", &[hc_mult, hc_dim], 0.01);
    w.push_f32("model.hc_head.scale", &[1], 0.1);
    w.push_f32("model.hc_head.base", &[hc_mult], 0.0);

    for il in 0..2usize {
        let lp = format!("model.layers.{il}.");
        w.push_f32(&format!("{lp}attn_norm.weight"), &[h], 1.0);
        w.push_f32(&format!("{lp}ffn_norm.weight"), &[h], 1.0);
        for side in ["attn_hc", "ffn_hc"] {
            w.push_bf16(&format!("{lp}{side}.fn"), &[hc_mix, hc_dim], 0.01);
            w.push_f32(&format!("{lp}{side}.scale"), &[3], 0.1);
            w.push_f32(&format!("{lp}{side}.base"), &[hc_mix], 0.0);
        }
        let ap = format!("{lp}attn");
        w.push_mxfp8(&format!("{ap}.wq_a"), &[q_lora], h);
        w.push_f32(&format!("{ap}.q_norm.weight"), &[q_lora], 1.0);
        w.push_mxfp8(&format!("{ap}.wq_b"), &[n_head * head_dim], q_lora);
        w.push_mxfp8(&format!("{ap}.wkv"), &[head_dim], h);
        w.push_f32(&format!("{ap}.kv_norm.weight"), &[head_dim], 1.0);
        w.push_f32(&format!("{ap}.sinks"), &[n_head], 0.0);
        w.push_mxfp8(&format!("{ap}.wo_a"), &[o_groups, o_lora], group_in);
        w.push_mxfp8(&format!("{ap}.wo_b"), &[h], o_groups * o_lora);
        if il == 1 {
            let cw = 2 * head_dim;
            w.push_affine(&format!("{ap}.compressor.wkv"), &[cw], h, 4, 32);
            w.push_affine(&format!("{ap}.compressor.wgate"), &[cw], h, 4, 32);
            w.push_f16(&format!("{ap}.compressor.ape"), &[4, cw], 0.0);
            w.push_f32(&format!("{ap}.compressor.norm.weight"), &[head_dim], 1.0);

            let ix = format!("{ap}.indexer");
            let iw = 2 * idx_d;
            w.push_affine(&format!("{ix}.compressor.wkv"), &[iw], h, 4, 32);
            w.push_affine(&format!("{ix}.compressor.wgate"), &[iw], h, 4, 32);
            w.push_f16(&format!("{ix}.compressor.ape"), &[4, iw], 0.0);
            w.push_f32(&format!("{ix}.compressor.norm.weight"), &[idx_d], 1.0);
            w.push_mxfp8(&format!("{ix}.wq_b"), &[idx_h * idx_d], q_lora);
            w.push_affine(&format!("{ix}.weights_proj"), &[idx_h], h, 4, 32);
        }
        let fp = format!("{lp}ffn");
        w.push_affine(&format!("{fp}.gate"), &[n_exp], h, 8, 32);
        if il == 0 {
            let ids: Vec<i32> =
                (0..(vocab * k_exp)).map(|i| (i % n_exp) as i32).collect();
            w.push(
                &format!("{fp}.gate.tid2eid"),
                "I32",
                &[vocab, k_exp],
                bytemuck::cast_slice(&ids),
            );
        } else {
            w.push_f32(&format!("{fp}.gate.e_score_correction_bias"), &[n_exp], 0.0);
        }
        w.push_mxfp8(&format!("{fp}.shared_experts.gate_proj"), &[ff_exp], h);
        w.push_mxfp8(&format!("{fp}.shared_experts.up_proj"), &[ff_exp], h);
        w.push_mxfp8(&format!("{fp}.shared_experts.down_proj"), &[h], ff_exp);
        w.push_mxfp4(&format!("{fp}.switch_mlp.gate_proj"), &[n_exp, ff_exp], h);
        w.push_mxfp4(&format!("{fp}.switch_mlp.up_proj"), &[n_exp, ff_exp], h);
        w.push_mxfp4(&format!("{fp}.switch_mlp.down_proj"), &[n_exp, h], ff_exp);
    }
    w.write_to(&dir.join("model.safetensors"));

    let model = load_model_inner(&ctx, &dir, false).expect("load synthetic ds4 mlx");
    assert_eq!(model.cfg.n_layer, 2);
    assert!(!model.weight_buffers().is_empty());
    assert!(model.layers[0].out_a.mlx.is_some(), "wo_a should be native MXFP8");
    assert_eq!(
        model.layers[0].gate.ty,
        GgmlType::Mxfp4,
        "switch_mlp should repack to Mxfp4"
    );
    assert!(
        model.layers[1].comp.is_some(),
        "compressed layer 1 should load compressor"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
