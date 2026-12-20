use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use half::{bf16, f16};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::{Value, json};

use super::*;
use crate::gguf::{GgmlType, dequantize};
use crate::inkling2::config::{Config, LoopLayout, QuantMap, QuantSpec};
use crate::metal::MetalContext;

fn make_temp_dir(tag: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir()
        .join(format!("lily-inkling2-omlx-{tag}-{}-{id}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct DirGuard(PathBuf);
impl Drop for DirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct StWriter {
    header: serde_json::Map<String, Value>,
    data: Vec<u8>,
}

impl StWriter {
    fn new() -> Self {
        Self { header: serde_json::Map::new(), data: Vec::new() }
    }

    fn push_raw(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) {
        // Align each tensor to 8 bytes so U32/F32/BF16 zero-copy views stay aligned.
        while !self.data.len().is_multiple_of(8) {
            self.data.push(0);
        }
        let start = self.data.len();
        self.data.extend_from_slice(bytes);
        let end = self.data.len();
        self.header.insert(
            name.to_string(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }

    fn push_f32(&mut self, name: &str, shape: &[usize], vals: &[f32]) {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.push_raw(name, "F32", shape, &bytes);
    }

    fn push_bf16(&mut self, name: &str, shape: &[usize], vals: &[bf16]) {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.push_raw(name, "BF16", shape, &bytes);
    }

    fn push_u32(&mut self, name: &str, shape: &[usize], vals: &[u32]) {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.push_raw(name, "U32", shape, &bytes);
    }

    fn push_u8(&mut self, name: &str, shape: &[usize], vals: &[u8]) {
        self.push_raw(name, "U8", shape, vals);
    }

    fn write_to(&self, path: &Path) {
        let mut hdr_bytes = serde_json::to_vec(&Value::Object(self.header.clone()))
            .expect("serialize safetensors header");
        while !hdr_bytes.len().is_multiple_of(8) {
            hdr_bytes.push(b' ');
        }
        let mut file = Vec::with_capacity(8 + hdr_bytes.len() + self.data.len());
        file.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        file.extend_from_slice(&hdr_bytes);
        file.extend_from_slice(&self.data);
        fs::write(path, file).expect("write safetensors");
    }
}

fn pack_mlx_affine_row(q: &[u32], bits: usize) -> Vec<u32> {
    assert!(q.len().is_multiple_of(32));
    let mask = (1u32 << bits) - 1;
    let mut out = Vec::with_capacity((q.len() / 32) * bits);
    for chunk in q.chunks_exact(32) {
        let mut words = vec![0u32; bits];
        for (j, &v) in chunk.iter().enumerate() {
            let bit = j * bits;
            let wi = bit / 32;
            let bo = bit % 32;
            let val = v & mask;
            words[wi] |= val << bo;
            if bo + bits > 32 {
                words[wi + 1] |= val >> (32 - bo);
            }
        }
        out.extend_from_slice(&words);
    }
    out
}

fn make_affine_bytes(
    rng: &mut StdRng,
    n_expert: usize,
    rows: usize,
    cols: usize,
    bits: usize,
    gs: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<f32>) {
    let mask = (1u32 << bits) - 1;
    let words_per_row = (cols / 32) * bits;
    let groups = cols / gs;
    let mut codes = Vec::with_capacity(n_expert * rows * words_per_row);
    let mut scales = Vec::with_capacity(n_expert * rows * groups);
    let mut biases = Vec::with_capacity(n_expert * rows * groups);
    let mut ref_w = vec![0.0f32; n_expert * rows * cols];

    let q_scale = 1.0f32 / (mask.max(1) as f32);
    for e in 0..n_expert {
        for r in 0..rows {
            let mut row_q = Vec::with_capacity(cols);
            for g in 0..groups {
                let s = bf16::from_f32(rng.gen_range(0.05f32..0.3f32) * q_scale);
                let b = bf16::from_f32(rng.gen_range(-0.15f32..0.15f32));
                scales.push(s);
                biases.push(b);
                let sf = s.to_f32();
                let bf = b.to_f32();
                for j in 0..gs {
                    let q = rng.gen_range(0..=mask);
                    row_q.push(q);
                    ref_w[(e * rows + r) * cols + g * gs + j] = sf * (q as f32) + bf;
                }
            }
            codes.extend_from_slice(&pack_mlx_affine_row(&row_q, bits));
        }
    }

    let w_bytes: Vec<u8> = codes.iter().flat_map(|v| v.to_le_bytes()).collect();
    let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b_bytes: Vec<u8> = biases.iter().flat_map(|v| v.to_le_bytes()).collect();
    (w_bytes, s_bytes, b_bytes, ref_w)
}

fn push_affine_dense(
    st: &mut StWriter,
    rng: &mut StdRng,
    prefix: &str,
    rows: usize,
    cols: usize,
    bits: usize,
    gs: usize,
) -> (Vec<u32>, Vec<bf16>, Vec<bf16>) {
    let mask = (1u32 << bits) - 1;
    let words = (cols / 32) * bits;
    let groups = cols / gs;
    let mut codes = Vec::with_capacity(rows * words);
    let mut scales = Vec::with_capacity(rows * groups);
    let mut biases = Vec::with_capacity(rows * groups);
    let q_scale = 0.25f32 / (mask.max(1) as f32);
    for _ in 0..rows {
        let mut row_q = Vec::with_capacity(cols);
        for _ in 0..groups {
            scales.push(bf16::from_f32(rng.gen_range(0.05f32..0.2f32) * q_scale));
            biases.push(bf16::from_f32(rng.gen_range(-0.02f32..0.02f32)));
            for _ in 0..gs {
                row_q.push(rng.gen_range(0..=mask));
            }
        }
        codes.extend_from_slice(&pack_mlx_affine_row(&row_q, bits));
    }
    st.push_u32(&format!("{prefix}.weight"), &[rows, words], &codes);
    st.push_bf16(&format!("{prefix}.scales"), &[rows, groups], &scales);
    st.push_bf16(&format!("{prefix}.biases"), &[rows, groups], &biases);
    (codes, scales, biases)
}

fn push_nvfp4_experts(
    st: &mut StWriter,
    rng: &mut StdRng,
    prefix: &str,
    n_expert: usize,
    rows: usize,
    cols: usize,
    emit_zero_biases: bool,
) -> (Vec<u32>, Vec<u8>, Vec<f32>) {
    let words = cols / 8;
    let groups = cols / 16;
    let codes: Vec<u32> = (0..n_expert * rows * words).map(|_| rng.r#gen()).collect();
    let scales: Vec<u8> =
        (0..n_expert * rows * groups).map(|_| rng.gen_range(1u8..0x48u8)).collect();
    let global_scale: Vec<f32> = (0..n_expert).map(|e| 10.0 + e as f32 * 2.5).collect();
    st.push_u32(&format!("{prefix}.weight"), &[n_expert, rows, words], &codes);
    st.push_u8(&format!("{prefix}.scales"), &[n_expert, rows, groups], &scales);
    st.push_f32(&format!("{prefix}.global_scale"), &[n_expert], &global_scale);
    if emit_zero_biases {
        let zeros = vec![0u8; n_expert * rows * groups * 2];
        st.push_raw(
            &format!("{prefix}.biases"),
            "BF16",
            &[n_expert, rows, groups],
            &zeros,
        );
    }
    (codes, scales, global_scale)
}

#[test]
fn quant_map_parses_oq4e_and_rejects_invalid() {
    let root = json!({
        "model_type": "inkling2_loop",
        "eos_token_id": 200006,
        "quantization": {
            "group_size": 64,
            "bits": 4,
            "mode": "affine",
            "model.embed": { "bits": 8, "group_size": 64, "mode": "affine" },
            "lm_head": { "bits": 8, "group_size": 64, "mode": "affine" },
            "model.layers.0.attn.in_proj": { "bits": 8, "group_size": 64, "mode": "affine" },
            "model.layers.0.mlp.experts.w13": { "bits": 4, "group_size": 16, "mode": "nvfp4" },
            "model.layers.0.mlp.experts.w2": { "bits": 4, "group_size": 16, "mode": "nvfp4" },
            "model.layers.20.mlp.router": false
        }
    });
    let qmap = QuantMap::from_json(&root).unwrap();
    assert_eq!(
        qmap.for_module("model.layers.20.mlp.experts.w13"),
        Some(&QuantSpec { bits: 4, group_size: 64, mode: "affine".to_string() })
    );
    assert_eq!(
        qmap.for_module("model.layers.21.mlp.experts.w13"),
        Some(&QuantSpec { bits: 4, group_size: 64, mode: "affine".to_string() })
    );
    assert_eq!(
        qmap.for_module("model.embed"),
        Some(&QuantSpec { bits: 8, group_size: 64, mode: "affine".to_string() })
    );
    assert_eq!(
        qmap.for_module("model.layers.0.mlp.experts.w13"),
        Some(&QuantSpec { bits: 4, group_size: 16, mode: "nvfp4".to_string() })
    );
    assert_eq!(qmap.for_module("model.layers.20.mlp.router"), None);

    // Falls back to quantization_config when quantization is absent.
    let qc = json!({
        "quantization_config": {
            "bits": 8,
            "group_size": 32,
            "mode": "mxfp8"
        }
    });
    let qmap2 = QuantMap::from_json(&qc).unwrap();
    assert_eq!(
        qmap2.for_module("any.layer"),
        Some(&QuantSpec { bits: 8, group_size: 32, mode: "mxfp8".to_string() })
    );

    // Invalid recipes must fail.
    for bad in [
        json!({"quantization": {"bits": 7, "group_size": 64, "mode": "affine"}}),
        json!({"quantization": {"bits": 4, "group_size": 48, "mode": "affine"}}),
        json!({"quantization": {"bits": 4, "group_size": 32, "mode": "nvfp4"}}),
        json!({"quantization": {"bits": 4, "group_size": 32, "mode": "mxfp8"}}),
        json!({"quantization": {"bits": 4, "group_size": 64, "mode": "bogus"}}),
    ] {
        assert!(QuantMap::from_json(&bad).is_err(), "expected error for {bad}");
    }
}

#[test]
fn mlx_nvfp4_u32_repack_matches_e2m1_e4m3_and_outer_scale() {
    let mut rng = StdRng::seed_from_u64(0x5EED_0001);
    let (e, ff, cols) = (2usize, 4usize, 128usize);
    let n_rows = 2 * ff;
    let words = cols / 8;
    let w_u32: Vec<u32> = (0..e * n_rows * words).map(|_| rng.r#gen()).collect();
    let w_bytes: Vec<u8> = w_u32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let scale_u8: Vec<u8> =
        (0..e * n_rows * (cols / 16)).map(|_| rng.gen_range(1u8..0x7eu8)).collect();

    const E2M1: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0,
        -4.0, -6.0,
    ];

    for deinterleave in [false, true] {
        let packed =
            repack_nvfp4_experts(&w_bytes, &scale_u8, e, n_rows, cols, deinterleave)
                .unwrap();
        let mut got = vec![0.0f32; e * n_rows * cols];
        dequantize(GgmlType::Nvfp4, &packed, &mut got).unwrap();

        for exp in 0..e {
            for out_r in 0..n_rows {
                let src_r = if deinterleave {
                    if out_r < ff { 2 * out_r } else { 2 * (out_r - ff) + 1 }
                } else {
                    out_r
                };
                for c in 0..cols {
                    let word = w_u32[(exp * n_rows + src_r) * words + (c / 8)];
                    let nib = (word >> ((c % 8) * 4)) & 0xf;
                    let sb = scale_u8[(exp * n_rows + src_r) * (cols / 16) + (c / 16)];
                    let want = E2M1[nib as usize] * fp8_e4m3fn_to_f32(sb);
                    let g = got[(exp * n_rows + out_r) * cols + c];
                    if want == 0.0 {
                        assert_eq!(
                            g, 0.0,
                            "deinterleave={deinterleave} e={exp} r={out_r} c={c}: got={g} want={want}"
                        );
                    } else {
                        assert_eq!(
                            g.to_bits(),
                            want.to_bits(),
                            "deinterleave={deinterleave} e={exp} r={out_r} c={c}: got={g} want={want}"
                        );
                    }
                }
            }
        }
    }

    let scales = compute_nvfp4_outer_scales(
        &[2688.0, 1344.0],
        &[NVFP4_OUTER_SCALE_DENOM],
        2,
        "global_scale",
        "denom",
    )
    .unwrap();
    assert_eq!(scales, vec![1.0, 0.5]);
}

#[test]
fn mlx_affine_repack_to_q8_0_all_bits_and_group_sizes() {
    let mut rng = StdRng::seed_from_u64(0xAFF1_2345);
    let (e, ff, cols) = (2usize, 4usize, 128usize);
    let n_rows = 2 * ff;

    for &bits in &[2usize, 3, 4, 5, 6, 8] {
        for &gs in &[32usize, 64, 128] {
            let (w_bytes, s_bytes, b_bytes, ref_w) =
                make_affine_bytes(&mut rng, e, n_rows, cols, bits, gs);
            let packed = repack_mlx_affine_to_q8_0_experts(
                &w_bytes, &s_bytes, &b_bytes, e, n_rows, cols, bits, gs, true,
            )
            .unwrap();
            let mut got = vec![0.0f32; e * n_rows * cols];
            dequantize(GgmlType::Q8_0, &packed, &mut got).unwrap();

            for exp in 0..e {
                for out_r in 0..n_rows {
                    let src_r =
                        if out_r < ff { 2 * out_r } else { 2 * (out_r - ff) + 1 };
                    for b in 0..(cols / 32) {
                        let base_ref = (exp * n_rows + src_r) * cols + b * 32;
                        let base_got = (exp * n_rows + out_r) * cols + b * 32;
                        let amax = ref_w[base_ref..base_ref + 32]
                            .iter()
                            .copied()
                            .fold(0.0f32, |m, v| m.max(v.abs()));
                        let d_f16 = f16::from_f32(amax / 127.0).to_f32();
                        let tol = d_f16.max(1e-5) * 0.55 + amax * 1e-3;
                        for j in 0..32 {
                            let g = got[base_got + j];
                            let w = ref_w[base_ref + j];
                            assert!(
                                (g - w).abs() <= tol,
                                "bits={bits} gs={gs} e={exp} r={out_r} b={b} j={j}: got={g} want={w} tol={tol}"
                            );
                        }
                    }
                }
            }
        }
    }

    // Reject unsupported bits/gs and misaligned dimensions.
    let z = Vec::new();
    assert!(
        repack_mlx_affine_to_q8_0_experts(&z, &z, &z, 1, 2, 128, 7, 64, true).is_err()
    );
    assert!(
        repack_mlx_affine_to_q8_0_experts(&z, &z, &z, 1, 2, 128, 4, 48, true).is_err()
    );
    assert!(
        repack_mlx_affine_to_q8_0_experts(&z, &z, &z, 1, 2, 96, 4, 64, true).is_err()
    );
    assert!(
        repack_mlx_affine_to_q8_0_experts(&z, &z, &z, 1, 3, 128, 4, 64, true).is_err()
    );
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn synthetic_omlx_checkpoint_loads_and_runs_forward() -> Result<()> {
    let Ok(ctx) = MetalContext::new() else {
        eprintln!("skipping synthetic_omlx_checkpoint_loads_and_runs_forward: no GPU");
        return Ok(());
    };

    let dir = DirGuard(make_temp_dir("synth"));
    let mut rng = StdRng::seed_from_u64(0x2026_1220);

    let h = 256usize;
    let vocab = 64usize;
    let n_phys = 4usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 64usize;
    let qw = nh * hd; // 256
    let kw = nkv * hd; // 128
    let rel_len = 16usize;
    let window = 64usize;
    let rel_extent = 64usize;
    let n_conv = 4usize;
    let n_expert = 4usize;
    let ff = 64usize;
    let rank = 4usize;

    let cfg_json = json!({
        "model_type": "inkling2_loop",
        "eos_token_id": 200006,
        "text_config": {
            "num_hidden_layers": n_phys,
            "hidden_size": h,
            "vocab_size": vocab,
            "unpadded_vocab_size": vocab,
            "num_attention_heads": nh,
            "num_key_value_heads": nkv,
            "head_dim": hd,
            "sliding_window_size": window,
            "d_rel": rel_len,
            "rel_extent": rel_extent,
            "sconv_kernel_size": n_conv,
            "n_layers_per_attn_res_block": 1,
            "n_routed_experts": n_expert,
            "num_experts_per_tok": 2,
            "intermediate_size": ff,
            "local_layer_ids": [0, 1, 2],
            "loop_config": {
                "core_start": 1,
                "core_end": 3,
                "num_passes": 2,
                "gate_rank": rank
            }
        },
        "quantization": {
            "group_size": 64,
            "bits": 4,
            "mode": "affine",
            "model.embed": { "bits": 8, "group_size": 64, "mode": "affine" },
            "lm_head": { "bits": 8, "group_size": 64, "mode": "affine" },
            "model.layers.0.attn.in_proj": { "bits": 8, "group_size": 64, "mode": "affine" },
            "model.layers.0.attn.o_proj": { "bits": 8, "group_size": 64, "mode": "affine" },
            "model.layers.1.attn.in_proj": { "bits": 8, "group_size": 64, "mode": "affine" },
            "model.layers.1.attn.o_proj": { "bits": 8, "group_size": 64, "mode": "affine" },
            "model.layers.2.attn.in_proj": { "bits": 8, "group_size": 64, "mode": "affine" },
            "model.layers.2.attn.o_proj": { "bits": 8, "group_size": 64, "mode": "affine" },
            "model.layers.3.attn.q_proj": { "bits": 8, "group_size": 64, "mode": "affine" },
            "model.layers.3.attn.k_proj": { "bits": 8, "group_size": 64, "mode": "affine" },
            "model.layers.3.attn.v_proj": { "bits": 8, "group_size": 64, "mode": "affine" },
            "model.layers.3.attn.o_proj": { "bits": 8, "group_size": 64, "mode": "affine" },
            "model.layers.0.mlp.experts.w13": { "bits": 4, "group_size": 16, "mode": "nvfp4" },
            "model.layers.0.mlp.experts.w2": { "bits": 4, "group_size": 16, "mode": "nvfp4" },
            "model.layers.1.mlp.experts.w13": { "bits": 4, "group_size": 16, "mode": "nvfp4" },
            "model.layers.1.mlp.experts.w2": { "bits": 4, "group_size": 16, "mode": "nvfp4" },
            "model.layers.3.mlp.experts.w13": { "bits": 8, "group_size": 32, "mode": "mxfp8" },
            "model.layers.3.mlp.experts.w2": { "bits": 8, "group_size": 32, "mode": "mxfp8" }
        }
    });
    fs::write(dir.0.join("config.json"), serde_json::to_vec_pretty(&cfg_json)?)?;

    let mut st = StWriter::new();
    let ones = |n: usize| vec![1.0f32; n];
    let rand_f32 = |r: &mut StdRng, n: usize, scale: f32| -> Vec<f32> {
        (0..n).map(|_| r.gen_range(-scale..scale)).collect()
    };

    push_affine_dense(&mut st, &mut rng, "model.embed", vocab, h, 8, 64);
    push_affine_dense(&mut st, &mut rng, "lm_head", vocab, h, 8, 64);
    st.push_f32("model.embed_norm.weight", &[h], &ones(h));
    st.push_f32("model.norm.weight", &[h], &ones(h));
    st.push_f32("model.final_input.query", &[1, h], &rand_f32(&mut rng, h, 0.05));

    let mut rel_ref = Vec::new();
    let mut k_static_ref = Vec::new();
    let mut v_static_ref = Vec::new();
    let mut down_ref = Vec::new();
    let mut gf_ref = Vec::new();
    let mut l0_w13_gs = Vec::new();
    let mut l0_w2_gs = Vec::new();

    for i in 0..n_phys {
        let p = |s: &str| format!("model.layers.{i}.{s}");
        let is_swa = i < 3;
        let extent = if is_swa { window } else { rel_extent };
        let rel_rows = nh * rel_len;

        let rel_vals = rand_f32(&mut rng, rel_len * extent, 0.05);
        if i == 0 {
            rel_ref = rel_vals.clone();
        }
        st.push_bf16(
            &p("attn.rel_proj"),
            &[rel_len, extent],
            &rel_vals.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>(),
        );

        st.push_bf16(
            &p("attn.q_scale"),
            &[nh, hd],
            &vec![bf16::from_f32(1.0); nh * hd],
        );
        st.push_bf16(
            &p("attn.r_scale"),
            &[nh, rel_len],
            &vec![bf16::from_f32(1.0); nh * rel_len],
        );
        st.push_bf16(
            &p("attn_conv"),
            &[h, n_conv],
            &rand_f32(&mut rng, h * n_conv, 0.05)
                .into_iter()
                .map(bf16::from_f32)
                .collect::<Vec<_>>(),
        );
        st.push_bf16(
            &p("mlp_conv"),
            &[h, n_conv],
            &rand_f32(&mut rng, h * n_conv, 0.05)
                .into_iter()
                .map(bf16::from_f32)
                .collect::<Vec<_>>(),
        );

        if is_swa {
            let total = qw + kw + kw + rel_rows + qw + nh;
            push_affine_dense(&mut st, &mut rng, &p("attn.in_proj"), total, h, 8, 64);
            st.push_bf16(
                &p("attn.k_conv"),
                &[kw, n_conv],
                &rand_f32(&mut rng, kw * n_conv, 0.05)
                    .into_iter()
                    .map(bf16::from_f32)
                    .collect::<Vec<_>>(),
            );
            st.push_bf16(
                &p("attn.v_conv"),
                &[kw, n_conv],
                &rand_f32(&mut rng, kw * n_conv, 0.05)
                    .into_iter()
                    .map(bf16::from_f32)
                    .collect::<Vec<_>>(),
            );
            st.push_f32(&p("attn_norm.weight"), &[h], &ones(h));
        } else {
            let q_total = qw + rel_rows + qw + nh;
            let kv_total = kw + n_conv * nkv;
            push_affine_dense(&mut st, &mut rng, &p("attn.q_proj"), q_total, h, 8, 64);
            push_affine_dense(&mut st, &mut rng, &p("attn.k_proj"), kv_total, h, 8, 64);
            push_affine_dense(&mut st, &mut rng, &p("attn.v_proj"), kv_total, h, 8, 64);
            let ks = rand_f32(&mut rng, n_conv * kw, 0.05);
            let vs = rand_f32(&mut rng, n_conv * kw, 0.05);
            k_static_ref = ks.clone();
            v_static_ref = vs.clone();
            st.push_bf16(
                &p("attn.k_static"),
                &[n_conv, kw],
                &ks.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>(),
            );
            st.push_bf16(
                &p("attn.v_static"),
                &[n_conv, kw],
                &vs.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>(),
            );
            st.push_f32(&p("q_input_norm.weight"), &[h], &ones(h));
            st.push_f32(&p("k_input_norm.weight"), &[h], &ones(h));
            st.push_f32(&p("v_input_norm.weight"), &[h], &ones(h));
        }
        push_affine_dense(&mut st, &mut rng, &p("attn.o_proj"), h, qw, 8, 64);

        if i > 0 {
            let qshape: &[usize] = if is_swa { &[1, h] } else { &[3, h] };
            let qn: usize = qshape.iter().product();
            st.push_f32(&p("attn_input.query"), qshape, &rand_f32(&mut rng, qn, 0.05));
        }
        st.push_f32(&p("mlp_input.query"), &[1, h], &rand_f32(&mut rng, h, 0.05));
        st.push_f32(&p("mlp_norm.weight"), &[h], &ones(h));

        if i == 1 || i == 2 {
            let mq = rand_f32(&mut rng, 4 * h, 0.05);
            let ld = rand_f32(&mut rng, 4 * 2 * h * rank, 0.05);
            let lgf = rand_f32(&mut rng, 4 * rank * 2 * h, 0.05);
            if i == 1 {
                down_ref = ld.clone();
                gf_ref = lgf.clone();
            }
            st.push_f32(&p("loop_message.query"), &[4, h], &mq);
            st.push_f32(&p("loop_down"), &[4, 2, h, rank], &ld);
            st.push_f32(&p("loop_gain_forget"), &[4, rank, 2 * h], &lgf);
        }

        st.push_f32(
            &p("mlp.router_weight"),
            &[n_expert, h],
            &rand_f32(&mut rng, n_expert * h, 0.05),
        );
        st.push_f32(
            &p("mlp.router_bias"),
            &[n_expert],
            &rand_f32(&mut rng, n_expert, 0.01),
        );

        match i {
            0 | 1 => {
                // Layer 1 also emits zero-filled `.biases` to test the compatibility guard.
                let (_, _, gs13) = push_nvfp4_experts(
                    &mut st,
                    &mut rng,
                    &p("mlp.experts.w13"),
                    n_expert,
                    2 * ff,
                    h,
                    i == 1,
                );
                let (_, _, gs2) = push_nvfp4_experts(
                    &mut st,
                    &mut rng,
                    &p("mlp.experts.w2"),
                    n_expert,
                    h,
                    ff,
                    i == 1,
                );
                if i == 0 {
                    l0_w13_gs = gs13;
                    l0_w2_gs = gs2;
                }
            }
            2 => {
                let (w13, s13, b13, _) =
                    make_affine_bytes(&mut rng, n_expert, 2 * ff, h, 4, 64);
                st.push_raw(
                    &p("mlp.experts.w13.weight"),
                    "U32",
                    &[n_expert, 2 * ff, (h / 32) * 4],
                    &w13,
                );
                st.push_raw(
                    &p("mlp.experts.w13.scales"),
                    "BF16",
                    &[n_expert, 2 * ff, h / 64],
                    &s13,
                );
                st.push_raw(
                    &p("mlp.experts.w13.biases"),
                    "BF16",
                    &[n_expert, 2 * ff, h / 64],
                    &b13,
                );
                let (w2, s2, b2, _) =
                    make_affine_bytes(&mut rng, n_expert, h, ff, 4, 64);
                st.push_raw(
                    &p("mlp.experts.w2.weight"),
                    "U32",
                    &[n_expert, h, (ff / 32) * 4],
                    &w2,
                );
                st.push_raw(
                    &p("mlp.experts.w2.scales"),
                    "BF16",
                    &[n_expert, h, ff / 64],
                    &s2,
                );
                st.push_raw(
                    &p("mlp.experts.w2.biases"),
                    "BF16",
                    &[n_expert, h, ff / 64],
                    &b2,
                );
            }
            3 => {
                let w13: Vec<u32> =
                    (0..n_expert * 2 * ff * (h / 4)).map(|_| rng.r#gen()).collect();
                let s13: Vec<u8> = (0..n_expert * 2 * ff * (h / 32))
                    .map(|_| rng.gen_range(120..129))
                    .collect();
                st.push_u32(
                    &p("mlp.experts.w13.weight"),
                    &[n_expert, 2 * ff, h / 4],
                    &w13,
                );
                st.push_u8(
                    &p("mlp.experts.w13.scales"),
                    &[n_expert, 2 * ff, h / 32],
                    &s13,
                );
                let w2: Vec<u32> =
                    (0..n_expert * h * (ff / 4)).map(|_| rng.r#gen()).collect();
                let s2: Vec<u8> = (0..n_expert * h * (ff / 32))
                    .map(|_| rng.gen_range(120..129))
                    .collect();
                st.push_u32(&p("mlp.experts.w2.weight"), &[n_expert, h, ff / 4], &w2);
                st.push_u8(&p("mlp.experts.w2.scales"), &[n_expert, h, ff / 32], &s2);
            }
            _ => unreachable!(),
        }
    }

    st.write_to(&dir.0.join("model.safetensors"));

    let cfg = Config::from_hf_dir(&dir.0)?;
    assert_eq!(cfg.loop_layout, LoopLayout::Unsloth);
    assert_eq!(cfg.n_visits, 6);

    let model = load_model(&ctx, &dir.0)?;
    assert!(model.tok_embd.mlx.is_some());
    assert_eq!(model.tok_embd.row_bytes, 0);
    assert!(model.output.mlx.is_some());
    assert_eq!(model.layers.len(), n_phys);

    // Check SWA layer 0 sliced projections & NVFP4 outer scales.
    let l0 = &model.layers[0];
    assert!(l0.is_swa);
    assert_eq!(l0.wq.rows, qw);
    assert_eq!(l0.wk.rows, kw);
    assert_eq!(l0.wv.rows, kw);
    assert_eq!(l0.attn_rel.rows, nh * rel_len);
    assert_eq!(l0.attn_gate.rows, qw);
    assert_eq!(l0.attn_sink_proj.rows, nh);
    assert!(l0.wq.mlx.is_some() && l0.attn_gate.mlx.is_some());
    assert!(l0.attn_res_query.is_none());
    assert_eq!(l0.gate_up_exps.ty, GgmlType::Nvfp4);
    assert_eq!(l0.down_exps.ty, GgmlType::Nvfp4);
    let got_s13 = l0.gate_up_scale.as_ref().unwrap().to_f32()?;
    let got_s2 = l0.down_scale.as_ref().unwrap().to_f32()?;
    for e in 0..n_expert {
        assert!((got_s13[e] - l0_w13_gs[e] / NVFP4_OUTER_SCALE_DENOM).abs() < 1e-6);
        assert!((got_s2[e] - l0_w2_gs[e] / NVFP4_OUTER_SCALE_DENOM).abs() < 1e-6);
    }

    // QWeight::from_bytes stores F32 matrices as raw DType::I8 byte buffers.
    let read_qweight_f32 = |t: &Tensor| -> Vec<f32> {
        t.contents()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    };

    // Check attn.rel_proj transpose [rel_len, extent] -> [extent, rel_len].
    let rel_t_got = read_qweight_f32(&l0.attn_rel_bias.t);
    for r in 0..rel_len {
        for e in 0..window {
            let want = bf16::from_f32(rel_ref[r * window + e]).to_f32();
            assert_eq!(rel_t_got[e * rel_len + r].to_bits(), want.to_bits());
        }
    }

    // Check layer 1 loop controller transposes (`loop_down`, `loop_gain_forget`).
    let lc = model.layers[1].loop_core.as_ref().unwrap();
    for m in 0..4 {
        let down_got = read_qweight_f32(&lc.ctrl[m].down.t);
        let gain_got = read_qweight_f32(&lc.ctrl[m].gain.t);
        let forget_got = read_qweight_f32(&lc.ctrl[m].forget.t);
        for r in 0..rank {
            for half in 0..2 {
                for col in 0..h {
                    let want = down_ref[((m * 2 + half) * h + col) * rank + r];
                    assert_eq!(
                        down_got[r * (2 * h) + half * h + col].to_bits(),
                        want.to_bits()
                    );
                }
            }
        }
        for row in 0..h {
            for r in 0..rank {
                assert_eq!(
                    gain_got[row * rank + r].to_bits(),
                    gf_ref[(m * rank + r) * (2 * h) + row].to_bits()
                );
                assert_eq!(
                    forget_got[row * rank + r].to_bits(),
                    gf_ref[(m * rank + r) * (2 * h) + h + row].to_bits()
                );
            }
        }
    }

    // Check layer 2 affine -> Q8_0 and layer 3 MXFP8 -> Q8_0 + flipped static convs.
    assert_eq!(model.layers[2].gate_up_exps.ty, GgmlType::Q8_0);
    assert!(model.layers[2].gate_up_scale.is_none());
    let l3 = &model.layers[3];
    assert!(!l3.is_swa);
    assert_eq!(l3.gate_up_exps.ty, GgmlType::Q8_0);
    assert!(l3.gate_up_scale.is_none());
    assert!(l3.attn_k_conv_proj.is_some() && l3.attn_v_conv_proj.is_some());
    assert_eq!(l3.attn_k_conv_proj.as_ref().unwrap().rows, n_conv * nkv);
    let kc_got = l3.attn_k_conv.to_f32()?;
    let vc_got = l3.attn_v_conv.to_f32()?;
    for c in 0..kw {
        for tap in 0..n_conv {
            let want_k =
                bf16::from_f32(k_static_ref[(n_conv - 1 - tap) * kw + c]).to_f32();
            let want_v =
                bf16::from_f32(v_static_ref[(n_conv - 1 - tap) * kw + c]).to_f32();
            assert_eq!(kc_got[c * n_conv + tap].to_bits(), want_k.to_bits());
            assert_eq!(vc_got[c * n_conv + tap].to_bits(), want_v.to_bits());
        }
    }

    // Run real GPU forward smoke tests (rows=1 decode and rows=2 prefill/verify).
    let state = model.new_state(&ctx, 64)?;
    let sc = model.new_scratch(&ctx, 4)?;
    sc.stage_tokens(&[1, 2])?;
    model.forward_rows(&ctx, &state, &sc, 2, false, true, None)?;
    let logits_2 = sc.logits.to_f32()?;
    assert_eq!(logits_2.len(), vocab);
    assert!(logits_2.iter().all(|v| v.is_finite()), "non-finite logits (rows=2)");

    sc.stage_tokens(&[3])?;
    model.forward_rows(&ctx, &state, &sc, 1, false, true, None)?;
    let logits_1 = sc.logits.to_f32()?;
    assert!(logits_1.iter().all(|v| v.is_finite()), "non-finite logits (rows=1)");

    Ok(())
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn nvfp4_loader_rejects_nonzero_biases_and_broadcasts_scalar_global_scale() -> Result<()>
{
    let Ok(ctx) = MetalContext::new() else {
        eprintln!("skipping nvfp4_loader_rejects_nonzero_biases: no GPU");
        return Ok(());
    };
    let dir = DirGuard(make_temp_dir("nvfp4-bias"));
    let mut rng = StdRng::seed_from_u64(0xB1A5_0001);
    let mut st = StWriter::new();
    let (n_expert, rows, cols) = (2usize, 8usize, 64usize);

    let (codes, scales, _) =
        push_nvfp4_experts(&mut st, &mut rng, "good", n_expert, rows, cols, true);
    let _ = (codes, scales);
    // Overwrite with scalar global_scale test prefix.
    let w_scalar: Vec<u32> = (0..n_expert * rows * (cols / 8)).map(|_| 0u32).collect();
    let s_scalar: Vec<u8> = vec![0x38u8; n_expert * rows * (cols / 16)];
    st.push_u32("scalar.weight", &[n_expert, rows, cols / 8], &w_scalar);
    st.push_u8("scalar.scales", &[n_expert, rows, cols / 16], &s_scalar);
    st.push_f32("scalar.global_scale", &[1], &[2688.0]);

    // Non-zero bias must be rejected.
    st.push_u32("bad.weight", &[n_expert, rows, cols / 8], &w_scalar);
    st.push_u8("bad.scales", &[n_expert, rows, cols / 16], &s_scalar);
    st.push_f32("bad.global_scale", &[n_expert], &[2688.0, 2688.0]);
    let mut bad_bias = vec![0u8; n_expert * rows * (cols / 16) * 2];
    bad_bias[0] = 1;
    st.push_raw("bad.biases", "BF16", &[n_expert, rows, cols / 16], &bad_bias);

    let path = dir.0.join("model.safetensors");
    st.write_to(&path);

    let ckpt = Checkpoint::open_file(&path)?;
    let qmap = QuantMap::from_json(&json!({
        "quantization": { "bits": 4, "group_size": 16, "mode": "nvfp4" }
    }))?;

    let (_, s_opt, _) =
        load_omlx_expert_pair(&ctx, &ckpt, &qmap, "good", n_expert, rows, cols, true)?;
    assert!(s_opt.is_some());

    let (_, scalar_opt, _) = load_omlx_expert_pair(
        &ctx, &ckpt, &qmap, "scalar", n_expert, rows, cols, false,
    )?;
    assert_eq!(scalar_opt.unwrap().to_f32()?, vec![1.0, 1.0]);

    assert!(
        load_omlx_expert_pair(&ctx, &ckpt, &qmap, "bad", n_expert, rows, cols, false)
            .is_err()
    );
    Ok(())
}
