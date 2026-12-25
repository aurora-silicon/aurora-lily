//! Unit tests for `crate::lora`: PEFT/MLX config and safetensors parsing,
//! key normalization, error handling, and GPU vs f32 CPU reference parity.

use std::path::Path;

use half::{bf16, f16};

use super::*;

/// Writes a minimal valid safetensors file containing the named tensors
/// `(name, dtype_str, shape, raw_bytes)`.
fn write_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], Vec<u8>)]) {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = payload.len() as u64;
        payload.extend_from_slice(bytes);
        let end = payload.len() as u64;
        header.insert(
            (*name).to_owned(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&header).expect("serialize header");
    let mut file = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file.extend_from_slice(&header_bytes);
    file.extend_from_slice(&payload);
    std::fs::write(path, &file).expect("write safetensors");
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir()
            .join(format!("lily-lora-unit-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("mkdir temp dir");
        Self(p)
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

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let b: Vec<bf16> = vals.iter().map(|&x| bf16::from_f32(x)).collect();
    bytemuck::cast_slice(&b).to_vec()
}

fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    let b: Vec<f16> = vals.iter().map(|&x| f16::from_f32(x)).collect();
    bytemuck::cast_slice(&b).to_vec()
}

fn f32_raw_bytes(vals: &[f32]) -> Vec<u8> {
    bytemuck::cast_slice(vals).to_vec()
}

fn det_vals(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

#[test]
fn key_normalization_peft_mlx_and_gguf() {
    assert_eq!(
        parse_lora_tensor_key(
            "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight"
        ),
        Some(("layers.3.self_attn.q_proj".to_owned(), LoraFactor::A, false))
    );
    assert_eq!(
        parse_lora_tensor_key(
            "base_model.model.model.language_model.layers.12.self_attn.o_proj.lora_B.default.weight"
        ),
        Some(("layers.12.self_attn.o_proj".to_owned(), LoraFactor::B, false))
    );
    assert_eq!(
        parse_lora_tensor_key(
            "language_model.model.layers.7.mlp.shared_expert.down_proj.lora_a"
        ),
        Some(("layers.7.mlp.shared_expert.down_proj".to_owned(), LoraFactor::A, true))
    );
    assert_eq!(
        parse_lora_tensor_key("model.layers.0.linear_attn.in_proj_qkv.lora_b"),
        Some(("layers.0.linear_attn.in_proj_qkv".to_owned(), LoraFactor::B, true))
    );

    let cands_q = candidate_canonical_keys("blk.5.attn_q.weight");
    assert!(cands_q.contains(&"layers.5.self_attn.q_proj".to_owned()));
    assert!(cands_q.contains(&"blk.5.attn_q".to_owned()));

    let cands_qkv = candidate_canonical_keys("blk.2.attn_qkv.weight");
    assert!(cands_qkv.contains(&"layers.2.linear_attn.in_proj_qkv".to_owned()));
    assert!(cands_qkv.contains(&"layers.2.self_attn.qkv_proj".to_owned()));

    let cands_shexp = candidate_canonical_keys("blk.1.ffn_gate_shexp.weight");
    assert!(cands_shexp.contains(&"layers.1.mlp.shared_expert.gate_proj".to_owned()));
    assert!(cands_shexp.contains(&"layers.1.mlp.shared_experts.gate_proj".to_owned()));

    let cands_lm = candidate_canonical_keys("output.weight");
    assert!(cands_lm.contains(&"lm_head".to_owned()));
}

#[test]
fn parse_peft_adapter_config_and_safetensors() {
    let dir = TempDir::new("peft-parse");
    std::fs::write(
        dir.path().join("adapter_config.json"),
        serde_json::to_vec(&serde_json::json!({
            "peft_type": "LORA",
            "r": 8,
            "lora_alpha": 16.0,
            "use_rslora": false,
            "alpha_pattern": {
                "layers.0.self_attn.v_proj": 32.0
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let a0 = bf16_bytes(&det_vals(8 * 16, 1, 0.2));
    let b0 = f16_bytes(&det_vals(24 * 8, 2, 0.2));
    let a1 = f32_raw_bytes(&det_vals(8 * 16, 3, 0.2));
    let b1 = bf16_bytes(&det_vals(20 * 8, 4, 0.2));
    write_safetensors(
        &dir.path().join("adapter_model.safetensors"),
        &[
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                "BF16",
                &[8, 16],
                a0,
            ),
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                "F16",
                &[24, 8],
                b0,
            ),
            (
                "base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight",
                "F32",
                &[8, 16],
                a1,
            ),
            (
                "base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight",
                "BF16",
                &[20, 8],
                b1,
            ),
        ],
    );

    let adapter = LoraAdapter::open(dir.path()).expect("open PEFT adapter");
    assert_eq!(adapter.config.format, AdapterFormat::Peft);
    assert_eq!(adapter.len(), 2);

    let q = adapter.pairs().get("layers.0.self_attn.q_proj").expect("q_proj");
    assert!(!q.mlx_transposed);
    assert_eq!((q.rank, q.in_features, q.out_features), (8, 16, 24));
    assert!((q.scale - 2.0).abs() < 1e-6);

    let v = adapter.pairs().get("layers.0.self_attn.v_proj").expect("v_proj");
    assert_eq!((v.rank, v.in_features, v.out_features), (8, 16, 20));
    assert!((v.scale - 4.0).abs() < 1e-6);
}

#[test]
fn parse_mlx_adapter_and_transpose_layout() {
    let dir = TempDir::new("mlx-parse");
    std::fs::write(
        dir.path().join("adapter_config.json"),
        serde_json::to_vec(&serde_json::json!({
            "fine_tune_type": "lora",
            "lora_parameters": {
                "rank": 4,
                "scale": 10.0,
                "dropout": 0.0
            }
        }))
        .unwrap(),
    )
    .unwrap();
    // MLX layout: lora_a is [K=6, r=4], lora_b is [r=4, N=5].
    let a_vals: Vec<f32> = (0..24).map(|i| (i as f32) * 0.25).collect();
    let b_vals: Vec<f32> = (0..20).map(|i| (i as f32) * -0.5).collect();
    write_safetensors(
        &dir.path().join("adapters.safetensors"),
        &[
            (
                "model.layers.1.mlp.down_proj.lora_a",
                "BF16",
                &[6, 4],
                bf16_bytes(&a_vals),
            ),
            (
                "model.layers.1.mlp.down_proj.lora_b",
                "F32",
                &[4, 5],
                f32_raw_bytes(&b_vals),
            ),
        ],
    );

    let adapter = LoraAdapter::open(dir.path()).expect("open MLX adapter");
    assert_eq!(adapter.config.format, AdapterFormat::Mlx);
    let p = adapter.pairs().get("layers.1.mlp.down_proj").expect("down_proj");
    assert!(p.mlx_transposed);
    assert_eq!((p.rank, p.in_features, p.out_features), (4, 6, 5));
    assert!((p.scale - 10.0).abs() < 1e-6);

    // Verify transpose [K=6, r=4] -> [r=4, K=6].
    let a_t = adapter
        .read_bf16_matrix(&p.a_name, p.a_shape, p.mlx_transposed)
        .expect("read transposed A");
    for j in 0..4 {
        for k in 0..6 {
            assert_eq!(a_t[j * 6 + k], bf16::from_f32(a_vals[k * 4 + j]));
        }
    }
    // Verify transpose [r=4, N=5] -> [N=5, r=4].
    let b_t = adapter
        .read_bf16_matrix(&p.b_name, p.b_shape, p.mlx_transposed)
        .expect("read transposed B");
    for n in 0..5 {
        for j in 0..4 {
            assert_eq!(b_t[n * 4 + j], bf16::from_f32(b_vals[j * 5 + n]));
        }
    }
}

#[test]
fn parse_rslora_scale_and_error_cases() {
    // 1. use_rslora = true -> scale = alpha / sqrt(r).
    let cfg = LoraConfig::from_json_bytes(
        br#"{"peft_type":"LORA","r":16,"lora_alpha":32.0,"use_rslora":true}"#,
        false,
    )
    .expect("rslora config");
    assert!(
        (cfg.scale_for("layers.0.self_attn.q_proj", 16).unwrap() - 8.0).abs() < 1e-6
    );

    // 2. Invalid rank == 0.
    let err = LoraConfig::from_json_bytes(
        br#"{"peft_type":"LORA","r":0,"lora_alpha":8.0}"#,
        false,
    )
    .unwrap_err();
    assert!(format!("{err:#}").contains("rank must be > 0"));

    // 3. Unsupported PEFT type.
    let err = LoraConfig::from_json_bytes(br#"{"peft_type":"IA3","r":8}"#, false)
        .unwrap_err();
    assert!(format!("{err:#}").contains("unsupported PEFT adapter type"));

    // 4. Orphan lora_A without lora_B.
    let dir = TempDir::new("orphan");
    std::fs::write(
        dir.path().join("adapter_config.json"),
        br#"{"peft_type":"LORA","r":4,"lora_alpha":4.0}"#,
    )
    .unwrap();
    write_safetensors(
        &dir.path().join("adapter_model.safetensors"),
        &[(
            "model.layers.0.self_attn.q_proj.lora_A.weight",
            "BF16",
            &[4, 8],
            bf16_bytes(&[0.0; 32]),
        )],
    );
    let err = LoraAdapter::open(dir.path()).err().expect("orphan must fail");
    assert!(format!("{err:#}").contains("without matching lora_B"));

    // 5. Incompatible factor shapes.
    let dir2 = TempDir::new("bad-shape");
    std::fs::write(
        dir2.path().join("adapter_config.json"),
        br#"{"peft_type":"LORA","r":4,"lora_alpha":4.0}"#,
    )
    .unwrap();
    write_safetensors(
        &dir2.path().join("adapter_model.safetensors"),
        &[
            (
                "model.layers.0.self_attn.q_proj.lora_A.weight",
                "BF16",
                &[4, 8],
                bf16_bytes(&[0.0; 32]),
            ),
            (
                "model.layers.0.self_attn.q_proj.lora_B.weight",
                "BF16",
                &[12, 6],
                bf16_bytes(&[0.0; 72]),
            ),
        ],
    );
    let err = LoraAdapter::open(dir2.path()).err().expect("bad shape must fail");
    assert!(format!("{err:#}").contains("incompatible factor shapes"));

    // 6. Tensor rank disagrees with config rank.
    let dir3 = TempDir::new("rank-mismatch");
    std::fs::write(
        dir3.path().join("adapter_config.json"),
        br#"{"peft_type":"LORA","r":8,"lora_alpha":16.0}"#,
    )
    .unwrap();
    write_safetensors(
        &dir3.path().join("adapter_model.safetensors"),
        &[
            (
                "model.layers.0.self_attn.q_proj.lora_A.weight",
                "BF16",
                &[4, 16],
                bf16_bytes(&[0.0; 64]),
            ),
            (
                "model.layers.0.self_attn.q_proj.lora_B.weight",
                "BF16",
                &[16, 4],
                bf16_bytes(&[0.0; 64]),
            ),
        ],
    );
    let err = LoraAdapter::open(dir3.path()).err().expect("rank mismatch must fail");
    assert!(format!("{err:#}").contains("tensor rank 4 != config rank 8"));
}

#[test]
fn lora_set_shape_mismatch_and_zero_match_errors() {
    let ctx = MetalContext::new().expect("gpu context");
    let dir = TempDir::new("zero-match");
    std::fs::write(
        dir.path().join("adapter_config.json"),
        br#"{"peft_type":"LORA","r":8,"lora_alpha":16.0}"#,
    )
    .unwrap();
    write_safetensors(
        &dir.path().join("adapter_model.safetensors"),
        &[
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                "BF16",
                &[8, 32],
                bf16_bytes(&det_vals(8 * 32, 11, 0.1)),
            ),
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                "BF16",
                &[64, 8],
                bf16_bytes(&det_vals(64 * 8, 12, 0.1)),
            ),
        ],
    );

    let set = LoraSet::load(&ctx, dir.path()).expect("load set");
    // Unmatched target returns Ok(None).
    assert!(set.match_tensor("blk.0.attn_k.weight", 64, 32).unwrap().is_none());
    // Finishing with zero matches must error loudly.
    let err = set.finish().unwrap_err();
    assert!(format!("{err:#}").contains("matched 0 of 1"));

    // Shape mismatch against base weight must error loudly.
    let err =
        set.match_tensor("blk.0.attn_q.weight", 128, 32).err().expect("shape mismatch");
    assert!(format!("{err:#}").contains("shape mismatch"));

    // Matching with exact shape succeeds and finish() reports 1/1.
    let att = set
        .match_tensor("blk.0.attn_q.weight", 64, 32)
        .expect("match ok")
        .expect("matched");
    assert_eq!(att.slices().len(), 1);
    let summary = set.finish().expect("finish ok");
    assert_eq!((summary.matched, summary.total), (1, 1));
    assert!(summary.unmatched.is_empty());
}

#[allow(clippy::too_many_arguments)]
fn run_gpu_lora_case(
    ctx: &MetalContext,
    m: usize,
    k: usize,
    n: usize,
    r: usize,
    scale: f32,
    y_col_off: usize,
    y_row_stride: usize,
    x_dtype: DType,
    y_dtype: DType,
    zero_b: bool,
    seed: u64,
) {
    let x_raw = det_vals(m * k, seed + 1, 0.5);
    let a_raw = det_vals(r * k, seed + 2, 0.25);
    let b_raw =
        if zero_b { vec![0.0f32; n * r] } else { det_vals(n * r, seed + 3, 0.25) };
    let mut y_base_raw = det_vals(m * y_row_stride, seed + 4, 1.0);
    if zero_b && !y_base_raw.is_empty() {
        // Include -0.0 to confirm zero-LoRA leaves every output bit untouched.
        y_base_raw[0] = -0.0;
    }

    let x_bf: Vec<bf16> = x_raw.iter().map(|&v| bf16::from_f32(v)).collect();
    let a_bf: Vec<bf16> = a_raw.iter().map(|&v| bf16::from_f32(v)).collect();
    let b_bf: Vec<bf16> = b_raw.iter().map(|&v| bf16::from_f32(v)).collect();
    let y_base_bf: Vec<bf16> = y_base_raw.iter().map(|&v| bf16::from_f32(v)).collect();

    let x_ref: Vec<f32> = match x_dtype {
        DType::BF16 => x_bf.iter().map(|v| v.to_f32()).collect(),
        DType::F32 => x_raw.clone(),
        _ => unreachable!(),
    };
    let a_ref: Vec<f32> = a_bf.iter().map(|v| v.to_f32()).collect();
    let b_ref: Vec<f32> = b_bf.iter().map(|v| v.to_f32()).collect();
    let y_base_ref: Vec<f32> = match y_dtype {
        DType::BF16 => y_base_bf.iter().map(|v| v.to_f32()).collect(),
        DType::F32 => y_base_raw.clone(),
        _ => unreachable!(),
    };

    let x_t = match x_dtype {
        DType::BF16 => {
            Tensor::from_bytes(ctx, bytemuck::cast_slice(&x_bf), &[m, k], DType::BF16)
                .unwrap()
        }
        DType::F32 => Tensor::from_f32(ctx, &x_raw, &[m, k]).unwrap(),
        _ => unreachable!(),
    };
    let a_t =
        Tensor::from_bytes(ctx, bytemuck::cast_slice(&a_bf), &[r, k], DType::BF16)
            .unwrap();
    let b_t =
        Tensor::from_bytes(ctx, bytemuck::cast_slice(&b_bf), &[n, r], DType::BF16)
            .unwrap();
    let y_t = match y_dtype {
        DType::BF16 => Tensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&y_base_bf),
            &[m, y_row_stride],
            DType::BF16,
        )
        .unwrap(),
        DType::F32 => Tensor::from_f32(ctx, &y_base_raw, &[m, y_row_stride]).unwrap(),
        _ => unreachable!(),
    };

    let scratch = LoraScratch::new(ctx, r).unwrap();
    let pair = LoraPair::new(a_t, b_t, scale, scratch).unwrap();
    let att = LoraAttachment::single(pair);

    let pass = ctx.begin_concurrent().unwrap();
    apply_lora_batch(
        ctx,
        &pass,
        &[LoraDispatch {
            lora: &att,
            x: &x_t,
            y: &y_t,
            x_row_stride: k,
            y_col_offset: y_col_off,
            y_row_stride,
        }],
        m,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    if zero_b {
        // Exact bit-identity check (including -0.0).
        let got_bytes = y_t.raw_bytes();
        let want_bytes: &[u8] = match y_dtype {
            DType::BF16 => bytemuck::cast_slice(&y_base_bf),
            DType::F32 => bytemuck::cast_slice(&y_base_raw),
            _ => unreachable!(),
        };
        assert_eq!(
            got_bytes, want_bytes,
            "zero-LoRA (B=0) must be bit-identical for m={m} k={k} n={n} r={r} x={x_dtype:?} y={y_dtype:?}"
        );
        return;
    }

    let want = crate::cpu_ref::lora_add_ref(
        &y_base_ref,
        &x_ref,
        &a_ref,
        &b_ref,
        m,
        k,
        n,
        r,
        scale,
        y_col_off,
        y_row_stride,
    );
    let got = y_t.to_f32().unwrap();
    assert_eq!(got.len(), want.len());

    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (idx, (&g, &w)) in got.iter().zip(&want).enumerate() {
        let w_cmp = if y_dtype == DType::BF16 { bf16::from_f32(w).to_f32() } else { w };
        let abs = (g - w_cmp).abs();
        let denom = w_cmp.abs().max(1.0);
        max_abs = max_abs.max(abs);
        max_rel = max_rel.max(abs / denom);
        let tol = if y_dtype == DType::BF16 { 2e-2 } else { 5e-4 };
        assert!(
            abs <= tol * denom + if y_dtype == DType::BF16 { 1e-2 } else { 5e-4 },
            "mismatch at idx={idx} (m={m} k={k} n={n} r={r} x={x_dtype:?} y={y_dtype:?}): \
             got={g} want={w_cmp} abs={abs} max_rel={max_rel}"
        );
    }
    let _ = (max_abs, max_rel);
}

#[test]
fn gpu_lora_bf16_and_f32_parity_across_shapes_and_ranks() {
    let ctx = MetalContext::new().expect("gpu context");
    // 1. Aligned shapes across M = 1, 4, 32, 128 and r = 8, 16, 32, 64.
    for &(m, r) in &[(1, 8), (4, 16), (32, 32), (128, 64)] {
        run_gpu_lora_case(
            &ctx,
            m,
            256,
            192,
            r,
            2.0,
            0,
            192,
            DType::BF16,
            DType::BF16,
            false,
            (m * 100 + r) as u64,
        );
        run_gpu_lora_case(
            &ctx,
            m,
            256,
            192,
            r,
            1.5,
            0,
            192,
            DType::F32,
            DType::F32,
            false,
            (m * 200 + r) as u64,
        );
    }
    // 2. Mixed BF16 input -> F32 output (e.g., GDN / logits paths).
    run_gpu_lora_case(
        &ctx,
        16,
        128,
        64,
        16,
        0.75,
        0,
        64,
        DType::BF16,
        DType::F32,
        false,
        777,
    );

    // 3. Odd K / odd N / odd rank (exercises scalar fallback + edge workgroups).
    for &(m, k, n, r) in
        &[(1, 17, 23, 8), (4, 65, 131, 13), (32, 37, 259, 16), (128, 19, 11, 7)]
    {
        run_gpu_lora_case(
            &ctx,
            m,
            k,
            n,
            r,
            1.25,
            0,
            n,
            DType::BF16,
            DType::BF16,
            false,
            (m * 300 + k) as u64,
        );
        run_gpu_lora_case(
            &ctx,
            m,
            k,
            n,
            r,
            1.25,
            0,
            n,
            DType::F32,
            DType::F32,
            false,
            (m * 400 + k) as u64,
        );
    }

    // 4. Fused column-offset slice (e.g. k_proj inside qkv_proj).
    run_gpu_lora_case(
        &ctx,
        16,
        128,
        64,
        16,
        2.0,
        128,
        256,
        DType::BF16,
        DType::BF16,
        false,
        901,
    );
    run_gpu_lora_case(
        &ctx,
        5,
        65,
        33,
        8,
        1.5,
        17,
        71,
        DType::F32,
        DType::F32,
        false,
        902,
    );
}

#[test]
fn gpu_lora_zero_b_is_bit_identical_and_position_invariant() {
    let ctx = MetalContext::new().expect("gpu context");
    // Exact zero-LoRA identity across M = 1, 4, 32, 128 and both dtypes.
    for &(m, k, n, r) in
        &[(1, 256, 256, 16), (4, 65, 131, 8), (32, 128, 64, 32), (128, 256, 128, 64)]
    {
        run_gpu_lora_case(
            &ctx,
            m,
            k,
            n,
            r,
            2.0,
            0,
            n,
            DType::BF16,
            DType::BF16,
            true,
            (m * 500 + r) as u64,
        );
        run_gpu_lora_case(
            &ctx,
            m,
            k,
            n,
            r,
            2.0,
            0,
            n,
            DType::F32,
            DType::F32,
            true,
            (m * 600 + r) as u64,
        );
    }

    // Position invariance: row 0 of M = 32 must be bit-identical to M = 1.
    let (k, n, r) = (256, 192, 16);
    let x32: Vec<bf16> =
        det_vals(32 * k, 42, 0.5).into_iter().map(bf16::from_f32).collect();
    let a: Vec<bf16> =
        det_vals(r * k, 43, 0.25).into_iter().map(bf16::from_f32).collect();
    let b: Vec<bf16> =
        det_vals(n * r, 44, 0.25).into_iter().map(bf16::from_f32).collect();
    let y32_init: Vec<bf16> =
        det_vals(32 * n, 45, 1.0).into_iter().map(bf16::from_f32).collect();

    let scratch = LoraScratch::new(&ctx, r).unwrap();
    let att = LoraAttachment::single(
        LoraPair::new(
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&a), &[r, k], DType::BF16)
                .unwrap(),
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&b), &[n, r], DType::BF16)
                .unwrap(),
            2.0,
            scratch,
        )
        .unwrap(),
    );

    let x1_t =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&x32[..k]), &[1, k], DType::BF16)
            .unwrap();
    let y1_t = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&y32_init[..n]),
        &[1, n],
        DType::BF16,
    )
    .unwrap();
    let pass = ctx.begin_concurrent().unwrap();
    apply_lora_single(&ctx, &pass, &att, &x1_t, &y1_t, 1, k, n).unwrap();
    pass.commit_wait().unwrap();

    let x32_t =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&x32), &[32, k], DType::BF16)
            .unwrap();
    let y32_t = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&y32_init),
        &[32, n],
        DType::BF16,
    )
    .unwrap();
    let pass = ctx.begin_concurrent().unwrap();
    apply_lora_single(&ctx, &pass, &att, &x32_t, &y32_t, 32, k, n).unwrap();
    pass.commit_wait().unwrap();

    assert_eq!(
        y1_t.raw_bytes(),
        &y32_t.raw_bytes()[..n * 2],
        "M=1 and M=32 row 0 must be bit-identical"
    );
}
