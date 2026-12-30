use super::*;
use crate::kernels::attention::KvCache;
use crate::kernels::loop_sidecar::{loop_hc_syndrome, loop_select_rows};

fn hc_syndrome_cpu(x: &[f32], g: usize, h: usize) -> f32 {
    let mut u = vec![0.0f32; g * h];
    let mut mean = vec![0.0f32; h];
    for s in 0..g {
        let stream = &x[s * h..(s + 1) * h];
        let norm = stream.iter().map(|&v| v * v).sum::<f32>().sqrt();
        let inv = 1.0 / (norm + 1e-8);
        for d in 0..h {
            let val = stream[d] * inv;
            u[s * h + d] = val;
            mean[d] += val;
        }
    }
    for m in &mut mean {
        *m /= g as f32;
    }
    let mut syn = 0.0f32;
    for s in 0..g {
        for (d, &md) in mean.iter().enumerate() {
            let diff = u[s * h + d] - md;
            syn += diff * diff;
        }
    }
    syn
}

#[test]
fn hc_syndrome_matches_analytical_bounds() {
    // Identical streams: u_0 = u_1 = u_2 = u_3 => syn = 0.
    let mut same = vec![0.0f32; 4 * 8];
    for s in 0..4 {
        same[s * 8] = 3.5;
        same[s * 8 + 1] = -1.25;
    }
    let syn_same = hc_syndrome_cpu(&same, 4, 8);
    assert!(syn_same.abs() < 1e-5, "identical streams syn={syn_same}");

    // All-zero streams: u_s = 0 => syn = 0 (no catastrophic cancellation).
    let zero = vec![0.0f32; 4 * 8];
    let syn_zero = hc_syndrome_cpu(&zero, 4, 8);
    assert!(syn_zero.abs() < 1e-6, "zero streams syn={syn_zero}");

    // Four mutually orthogonal unit streams: syn = 3.0.
    let mut ortho = vec![0.0f32; 4 * 8];
    for s in 0..4 {
        ortho[s * 8 + s] = 2.0;
    }
    let syn_ortho = hc_syndrome_cpu(&ortho, 4, 8);
    assert!((syn_ortho - 3.0).abs() < 1e-5, "orthogonal streams syn={syn_ortho}");

    // Two opposing pairs: sum u = 0 => syn = 4.0.
    let mut cancel = vec![0.0f32; 4 * 8];
    cancel[0] = 1.0;
    cancel[8] = -1.0;
    cancel[16 + 1] = 1.0;
    cancel[24 + 1] = -1.0;
    let syn_cancel = hc_syndrome_cpu(&cancel, 4, 8);
    assert!((syn_cancel - 4.0).abs() < 1e-5, "cancelling streams syn={syn_cancel}");
}

#[test]
fn resolve_sidecar_paths_rejects_non_safetensors_file() {
    let dir = std::env::temp_dir()
        .join(format!("lily_loop_sidecar_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let json_path = dir.join("loop_sidecar.json");
    std::fs::write(&json_path, "{}").expect("write json");
    let err = resolve_sidecar_paths(&json_path).unwrap_err();
    assert!(err.to_string().contains(".safetensors"), "unexpected error: {err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn prefold_gate_clamps_pass_and_rem_slots() {
    let base = vec![0.5f32, -0.25];
    let pass_tbl = (2usize, vec![0.1, 0.2, 0.3, 0.4]);
    let rem_tbl = (2usize, vec![-0.1, 0.05, 0.2, -0.3]);
    // T=3: pass_idx=0 -> pi=0, rem_idx=1 -> ri=1 (max_trained_slot=1)
    let p0 = prefold_gate(&base, Some(&pass_tbl), Some(&rem_tbl), 0, 1, 1, true);
    assert!((p0[0] - (0.5f32 + 0.1 + 0.2).tanh()).abs() < 1e-6);
    assert!((p0[1] - (-0.25f32 + 0.2 - 0.3).tanh()).abs() < 1e-6);
    // pass_idx=1 -> pi=1, rem_idx=0 -> ri=0
    let p1 = prefold_gate(&base, Some(&pass_tbl), Some(&rem_tbl), 1, 0, 1, false);
    assert!((p1[0] - (0.5f32 + 0.3 - 0.1)).abs() < 1e-6);
    assert!((p1[1] - (-0.25f32 + 0.4 + 0.05)).abs() < 1e-6);
}

#[test]
fn parses_loop_sidecar_json_envelope() {
    let json = r#"{
        "version": 3,
        "T_max": 3,
        "loop_config": {
            "core_start": 12,
            "core_end": 28,
            "num_passes": 3,
            "max_trained_passes": 3,
            "hc_count": 4,
            "hidden_size": 2048,
            "entry_rank": 128,
            "mixer_rank": 128,
            "delta_rms_match": true,
            "mixer_layers": [15, 19, 23, 27],
            "mixer_source": "core_exit",
            "s_hat_mode": "rms_match"
        }
    }"#;
    let env: LoopJsonEnvelope = serde_json::from_str(json).expect("parse");
    let cfg = env.loop_config.expect("loop_config");
    assert_eq!(cfg.core_start, 12);
    assert_eq!(cfg.core_end, 28);
    assert_eq!(cfg.max_trained_slot(), 1);
    assert!(!cfg.s_hat_mul_ref_rms());
    assert_eq!(cfg.mixer_layers, vec![15, 19, 23, 27]);
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e3779b97f4a7c15);
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn bf16_round(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| bf16::from_f32(x).to_f32()).collect()
}

fn rms_match_vec(src: &[f32], ref_v: &[f32], eps: f32) -> Vec<f32> {
    let h = src.len() as f32;
    let s_rms = (src.iter().map(|&x| x * x).sum::<f32>() / h + eps).sqrt();
    let r_rms = (ref_v.iter().map(|&x| x * x).sum::<f32>() / h + eps).sqrt();
    let k = r_rms / s_rms;
    src.iter().map(|&x| x * k).collect()
}

fn grouped_rmsnorm_cpu(x: &[f32], w: &[f32], g: usize, h: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; g * h];
    for s in 0..g {
        let xs = &x[s * h..(s + 1) * h];
        let ws = &w[s * h..(s + 1) * h];
        let inv =
            1.0 / (xs.iter().map(|&v| v * v).sum::<f32>() / h as f32 + eps).sqrt();
        for d in 0..h {
            out[s * h + d] = xs[d] * inv * ws[d];
        }
    }
    out
}

fn matmul_nt_cpu(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += a[i * k + p] * b[j * k + p];
            }
            c[i * n + j] = acc;
        }
    }
    c
}

#[test]
fn gpu_loop_sidecar_kernels_match_reference() {
    let Ok(ctx) = MetalContext::new() else {
        return;
    };
    let (rows, g, h, rank) = (4usize, 4usize, 256usize, 64usize);
    let w = g * h;

    // 1. HC syndrome + select_rows (include an all-zero row to guard against cancellation)
    let mut x_raw = bf16_round(&det_vec(rows * w, 1, 2.0));
    x_raw[(rows - 1) * w..rows * w].fill(0.0);
    let x_gpu = Tensor::from_f32_as_bf16(&ctx, &x_raw, &[rows, w]).expect("x");
    let syn_gpu = Tensor::zeros(&ctx, &[rows], DType::F32).expect("syn");
    {
        let pass = ctx.begin_concurrent().expect("pass");
        loop_hc_syndrome(&ctx, &pass, &x_gpu, &syn_gpu, rows, h, g).expect("syn");
        pass.end().expect("end").commit().expect("commit").wait_polled().expect("wait");
    }
    let syn_got = syn_gpu.to_f32().expect("read syn");
    for r in 0..rows {
        let exp = hc_syndrome_cpu(&x_raw[r * w..(r + 1) * w], g, h);
        assert!(
            (syn_got[r] - exp).abs() < 1e-4,
            "row {r} syndrome gpu={} cpu={exp}",
            syn_got[r]
        );
    }

    // select_rows truth table across 4 rows
    let p1_vals = bf16_round(&vec![1.0f32; rows * w]);
    let p2_vals = bf16_round(&vec![2.0f32; rows * w]);
    let p3_vals = bf16_round(&vec![3.0f32; rows * w]);
    let out_h = Tensor::from_f32_as_bf16(&ctx, &p1_vals, &[rows, w]).expect("out_h");
    let h_p2 = Tensor::from_f32_as_bf16(&ctx, &p2_vals, &[rows, w]).expect("h_p2");
    let h_p3 = Tensor::from_f32_as_bf16(&ctx, &p3_vals, &[rows, w]).expect("h_p3");
    // row 0: p1 exit (s1<=2.5), row 1: p2 exit (s1>2.5, s2<=2.6),
    // row 2: p3 full (s1>2.5, s2>2.6), row 3: p1 exit even though s2>2.6
    let s1 = Tensor::from_f32(&ctx, &[2.0, 3.0, 3.0, 2.0], &[rows]).expect("s1");
    let s2 = Tensor::from_f32(&ctx, &[2.0, 2.1, 3.1, 3.5], &[rows]).expect("s2");
    {
        let pass = ctx.begin_concurrent().expect("pass");
        loop_select_rows(&ctx, &pass, &out_h, &h_p2, &s1, &s1, rows, w, 2.5, 2.6, 0)
            .expect("sel0");
        pass.level_barrier(&[&out_h]).expect("bar");
        loop_select_rows(&ctx, &pass, &h_p3, &out_h, &s1, &s2, rows, w, 2.5, 2.6, 1)
            .expect("sel1");
        pass.end().expect("end").commit().expect("commit").wait_polled().expect("wait");
    }
    let sel_got = h_p3.to_f32().expect("read sel");
    let expected_rows = [1.0f32, 2.0, 3.0, 1.0];
    for r in 0..rows {
        assert_eq!(sel_got[r * w], expected_rows[r], "row {r} select mismatch");
        assert_eq!(
            sel_got[r * w + w - 1],
            expected_rows[r],
            "row {r} tail select mismatch"
        );
    }

    // 2. Full WorkspaceEntry parity vs CPU FP32 reference
    let anchor_v = bf16_round(&det_vec(rows * w, 10, 1.5));
    let s_prev_v = bf16_round(&det_vec(rows * w, 20, 1.5));
    let norm_s_v: Vec<f32> =
        det_vec(w, 30, 0.05).into_iter().map(|v| 2.0 + v).collect();
    let norm_a_v: Vec<f32> =
        det_vec(w, 40, 0.05).into_iter().map(|v| 2.0 + v).collect();
    let gs_v: Vec<f32> = det_vec(w, 50, 0.05).into_iter().map(f32::tanh).collect();
    let gm_v: Vec<f32> = det_vec(w, 60, 0.02).into_iter().map(f32::tanh).collect();
    let ea_v = bf16_round(&det_vec(rank * 2 * w, 70, 0.05));
    let eb_v = bf16_round(&det_vec(w * rank, 80, 0.05));

    let anchor_t = Tensor::from_f32_as_bf16(&ctx, &anchor_v, &[rows, w]).expect("a");
    let s_prev_t = Tensor::from_f32_as_bf16(&ctx, &s_prev_v, &[rows, w]).expect("s");
    let norm_s_t = Tensor::from_f32(&ctx, &norm_s_v, &[w]).expect("ns");
    let norm_a_t = Tensor::from_f32(&ctx, &norm_a_v, &[w]).expect("na");
    let gs_t = Tensor::from_f32(&ctx, &gs_v, &[w]).expect("gs");
    let gm_t = Tensor::from_f32(&ctx, &gm_v, &[w]).expect("gm");
    let ea_t = Tensor::from_f32_as_bf16(&ctx, &ea_v, &[rank, 2 * w]).expect("ea");
    let eb_t = Tensor::from_f32_as_bf16(&ctx, &eb_v, &[w, rank]).expect("eb");

    let cat_t = Tensor::zeros(&ctx, &[rows, 2 * w], DType::BF16).expect("cat");
    let base_t = Tensor::zeros(&ctx, &[rows, w], DType::F32).expect("base");
    let rrms_t = Tensor::zeros(&ctx, &[rows, g], DType::F32).expect("rrms");
    let hid_t = Tensor::zeros(&ctx, &[rows, rank], DType::BF16).expect("hid");
    let delta_t = Tensor::zeros(&ctx, &[rows, w], DType::BF16).expect("delta");
    let dst_t = Tensor::zeros(&ctx, &[rows, w], DType::BF16).expect("dst");
    {
        let pass = ctx.begin_concurrent().expect("pass");
        loop_entry_prep(
            &ctx,
            &pass,
            &anchor_t,
            &s_prev_t,
            &norm_s_t,
            &norm_a_t,
            &gs_t,
            &cat_t,
            &base_t,
            &rrms_t,
            rows,
            h,
            g,
            LOOP_RMS_EPS,
            false,
        )
        .expect("prep");
        pass.level_barrier(&[&cat_t, &base_t, &rrms_t]).expect("b1");
        gemm_bf16_nt(&ctx, &pass, &cat_t, &ea_t, &hid_t).expect("ga");
        pass.level_barrier(&[&hid_t]).expect("b2");
        gemm_bf16_nt(&ctx, &pass, &hid_t, &eb_t, &delta_t).expect("gb");
        pass.level_barrier(&[&delta_t]).expect("b3");
        loop_entry_combine(
            &ctx,
            &pass,
            &base_t,
            &delta_t,
            &rrms_t,
            &gm_t,
            &dst_t,
            rows,
            h,
            g,
            LOOP_RMS_EPS,
            true,
        )
        .expect("comb");
        pass.end().expect("end").commit().expect("commit").wait_polled().expect("wait");
    }
    let got_entry = dst_t.to_f32().expect("read entry");
    let mut max_entry_err = 0.0f32;
    for r in 0..rows {
        let af = &anchor_v[r * w..(r + 1) * w];
        let sf = &s_prev_v[r * w..(r + 1) * w];
        let ns = grouped_rmsnorm_cpu(sf, &norm_s_v, g, h, LOOP_RMS_EPS);
        let na = grouped_rmsnorm_cpu(af, &norm_a_v, g, h, LOOP_RMS_EPS);
        let mut cat = Vec::with_capacity(2 * w);
        cat.extend_from_slice(&ns);
        cat.extend_from_slice(&na);
        let hid = matmul_nt_cpu(&cat, &ea_v, 1, rank, 2 * w);
        let delta = matmul_nt_cpu(&hid, &eb_v, 1, w, rank);
        for s in 0..g {
            let s_hat = rms_match_vec(
                &ns[s * h..(s + 1) * h],
                &af[s * h..(s + 1) * h],
                LOOP_RMS_EPS,
            );
            let d_eff = rms_match_vec(
                &delta[s * h..(s + 1) * h],
                &af[s * h..(s + 1) * h],
                LOOP_RMS_EPS,
            );
            for d in 0..h {
                let idx = s * h + d;
                let exp =
                    af[idx] + gs_v[idx] * (s_hat[d] - af[idx]) + gm_v[idx] * d_eff[d];
                let err = (got_entry[r * w + idx] - exp).abs();
                max_entry_err = max_entry_err.max(err);
            }
        }
    }
    assert!(
        max_entry_err < 0.02,
        "entry max_err={max_entry_err} exceeds bf16 tolerance"
    );

    // 3. Full CrossPassMixer parity vs CPU FP32 reference
    let mx_v = bf16_round(&det_vec(rows * w, 90, 1.5));
    let mp_v = bf16_round(&det_vec(rows * w, 100, 1.5));
    let mnw_v: Vec<f32> = det_vec(w, 110, 0.05).into_iter().map(|v| 2.0 + v).collect();
    let dk_v: Vec<f32> = det_vec(w, 120, 0.01).into_iter().map(f32::tanh).collect();
    let ge_v: Vec<f32> = det_vec(w, 130, 0.01).into_iter().map(f32::tanh).collect();
    let ma_v = bf16_round(&det_vec(rank * w, 140, 0.05));
    let mb_v = bf16_round(&det_vec(w * rank, 150, 0.05));

    let mx_t = Tensor::from_f32_as_bf16(&ctx, &mx_v, &[rows, w]).expect("mx");
    let mp_t = Tensor::from_f32_as_bf16(&ctx, &mp_v, &[rows, w]).expect("mp");
    let mnw_t = Tensor::from_f32(&ctx, &mnw_v, &[w]).expect("mnw");
    let dk_t = Tensor::from_f32(&ctx, &dk_v, &[w]).expect("dk");
    let ge_t = Tensor::from_f32(&ctx, &ge_v, &[w]).expect("ge");
    let ma_t = Tensor::from_f32_as_bf16(&ctx, &ma_v, &[rank, w]).expect("ma");
    let mb_t = Tensor::from_f32_as_bf16(&ctx, &mb_v, &[w, rank]).expect("mb");
    let u_t = Tensor::zeros(&ctx, &[rows, w], DType::BF16).expect("u");
    {
        let pass = ctx.begin_concurrent().expect("pass");
        loop_mixer_norm(&ctx, &pass, &mp_t, &mnw_t, &u_t, rows, h, g, LOOP_RMS_EPS)
            .expect("mnorm");
        pass.level_barrier(&[&u_t]).expect("mb1");
        gemm_bf16_nt(&ctx, &pass, &u_t, &ma_t, &hid_t).expect("mga");
        pass.level_barrier(&[&hid_t]).expect("mb2");
        gemm_bf16_nt(&ctx, &pass, &hid_t, &mb_t, &delta_t).expect("mgb");
        pass.level_barrier(&[&delta_t]).expect("mb3");
        loop_mixer_combine(
            &ctx,
            &pass,
            &mx_t,
            &delta_t,
            &dk_t,
            &ge_t,
            rows,
            h,
            g,
            LOOP_RMS_EPS,
            true,
        )
        .expect("mcomb");
        pass.end().expect("end").commit().expect("commit").wait_polled().expect("wait");
    }
    let got_mix = mx_t.to_f32().expect("read mix");
    let mut max_mix_err = 0.0f32;
    for r in 0..rows {
        let xf = &mx_v[r * w..(r + 1) * w];
        let mf = &mp_v[r * w..(r + 1) * w];
        let u = grouped_rmsnorm_cpu(mf, &mnw_v, g, h, LOOP_RMS_EPS);
        let hid = matmul_nt_cpu(&u, &ma_v, 1, rank, w);
        let delta = matmul_nt_cpu(&hid, &mb_v, 1, w, rank);
        for s in 0..g {
            let d_eff = rms_match_vec(
                &delta[s * h..(s + 1) * h],
                &xf[s * h..(s + 1) * h],
                LOOP_RMS_EPS,
            );
            for (d, &de) in d_eff.iter().enumerate() {
                let idx = s * h + d;
                let exp = xf[idx] + dk_v[idx] * xf[idx] + ge_v[idx] * de;
                let err = (got_mix[r * w + idx] - exp).abs();
                max_mix_err = max_mix_err.max(err);
            }
        }
    }
    assert!(max_mix_err < 0.02, "mixer max_err={max_mix_err} exceeds bf16 tolerance");
    eprintln!(
        "loop_sidecar GPU parity ok: entry max_err={max_entry_err:.5}, mixer max_err={max_mix_err:.5}"
    );
}

#[test]
fn peek_core_range_reads_sidecar_metadata_and_respects_pass_count() {
    let dir = std::env::temp_dir()
        .join(format!("lily_loop_peek_core_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let st_path = dir.join("loop_sidecar.safetensors");
    let json_path = dir.join("loop_sidecar.json");
    std::fs::write(&st_path, b"").expect("write dummy safetensors");
    std::fs::write(
        &json_path,
        r#"{"loop_config":{"core_start":12,"core_end":28,"num_passes":3}}"#,
    )
    .expect("write json");

    let mut opts = LoopSidecarOptions {
        path: st_path.clone(),
        num_passes: None,
        adaptive: None,
        tau_p1: None,
        tau_p2: None,
    };
    assert_eq!(opts.peek_core_range(40).expect("peek"), Some((12, 28)));

    // Single pass disables core looping.
    opts.num_passes = Some(1);
    assert_eq!(opts.peek_core_range(40).expect("peek p1"), None);

    // Out-of-range core_end returns None.
    opts.num_passes = Some(3);
    assert_eq!(opts.peek_core_range(20).expect("peek oob"), None);

    // core_start < 2 (invalid for LoopSidecarWeights::load) returns None.
    std::fs::write(
        &json_path,
        r#"{"loop_config":{"core_start":1,"core_end":28,"num_passes":3}}"#,
    )
    .expect("write invalid start json");
    assert_eq!(opts.peek_core_range(40).expect("peek low start"), None);

    let _ = std::fs::remove_dir_all(&dir);
}

/// The Qwen4-35B-A3B layout.
fn config_35b() -> Qwen4ExpConfig {
    use crate::qwen4exp::config::{
        EosTokenIds, GateAct, IndexerConfig, QuantizationConfig, RopeParameters,
        StoragePolicy,
    };

    // Qwen4-35B-A3B layout: 40 layers with 3 GDN + 1 FullAttention per 4-layer block.
    let layer_types: Vec<LayerType> = (0..40)
        .map(|i| {
            if i % 4 == 3 {
                LayerType::FullAttention
            } else {
                LayerType::LinearAttention
            }
        })
        .collect();
    Qwen4ExpConfig {
        hidden_size: 2048,
        num_hidden_layers: 40,
        layer_types,
        vocab_size: 248_320,
        rms_norm_eps: 1e-6,
        max_position_embeddings: 262_144,
        num_attention_heads: 16,
        num_key_value_heads: 2,
        head_dim: 256,
        rope_parameters: RopeParameters {
            rope_theta: 10_000_000.0,
            partial_rotary_factor: 0.25,
            mrope_interleaved: Some(true),
            mrope_section: Some(vec![11, 11, 10]),
        },
        indexer: IndexerConfig {
            n_heads: 4,
            head_dim: 128,
            budget: 2048,
            compress_ratio: 4,
        },
        linear_num_key_heads: 16,
        linear_key_head_dim: 128,
        linear_num_value_heads: 32,
        linear_value_head_dim: 128,
        linear_conv_kernel_dim: 4,
        gdn_gate: GateAct::Silu,
        hc_count: 4,
        hc_lowrank: 64,
        num_experts: 256,
        num_experts_per_tok: 8,
        moe_intermediate_size: 512,
        shared_expert_intermediate_size: 512,
        norm_topk_prob: true,
        eos_token_id: EosTokenIds::One(248_044),
        ple: None,
        mtp: None,
        vision: None,
        quantization: QuantizationConfig { bits: 4, group_size: 64 },
        storage: StoragePolicy::Q4,
        gguf_down_cols: None,
        checkpoint_layout: crate::qwen4exp::config::CheckpointLayout::Lily,
    }
}

#[test]
fn loop_sidecar_budget_bytes_accounts_for_weights_and_scratch() {
    let cfg = config_35b();

    // No loop core or invalid range reserves 0 bytes.
    assert_eq!(loop_sidecar_budget_bytes(&cfg, None, 512, KvFormat::Q8), 0);
    assert_eq!(loop_sidecar_budget_bytes(&cfg, Some((12, 12)), 512, KvFormat::Q8), 0);
    assert_eq!(loop_sidecar_budget_bytes(&cfg, Some((12, 41)), 512, KvFormat::Q8), 0);

    // Core 12..28 (12 GDN + 4 FullAttention): weights (~23 MiB) + decode GDN
    // snapshots (48 MiB) + prefill GDN snapshots (48 MiB) + work/QSA scratch.
    let q8_512 = loop_sidecar_budget_bytes(&cfg, Some((12, 28)), 512, KvFormat::Q8);
    let bf16_512 = loop_sidecar_budget_bytes(&cfg, Some((12, 28)), 512, KvFormat::Bf16);
    let q8_1024 = loop_sidecar_budget_bytes(&cfg, Some((12, 28)), 1024, KvFormat::Q8);
    assert!(
        q8_512 > (150 << 20) && q8_512 < (200 << 20),
        "unexpected 512-row Q8 loop sidecar budget: {q8_512} bytes"
    );
    assert!(bf16_512 > q8_512, "BF16 QSA snapshots must exceed Q8");
    assert!(q8_1024 > q8_512, "1024-row prefill scratch must exceed 512-row");
    // Doubling prefill_chunk from 512 to 1024 adds 3*512*8192*2 = 24 MiB for
    // anchor_h/s_prev/out_h plus syn1/syn2 and 512 rows of QSA snapshots.
    let delta = q8_1024 - q8_512;
    assert!(
        delta > (24 << 20) && delta < (32 << 20),
        "unexpected chunk delta: {delta}"
    );
}

/// Pass 1's raw keys leave the ring in token order and go back to the same rows
/// where the chunk wraps the ring's end.
#[test]
fn qsa_layer_copy_follows_the_raw_key_ring_across_its_end() {
    let ctx = MetalContext::new().expect("metal context");
    let cfg = config_35b();
    let (ring, pos, m, ratio) = (16usize, 45usize, 6usize, 4usize);
    let row = 2 * INDEXER_D;
    let bytes: Vec<u8> = (0..ring * row).map(|i| (i / row * 13 + i) as u8).collect();
    let layer = LayerState::Attn {
        k_cache: KvCache::zeros(&ctx, KvFormat::Q8, 2, 64, 256).expect("k"),
        v_cache: KvCache::zeros(&ctx, KvFormat::Q8, 2, 64, 256).expect("v"),
        idx_keys: Tensor::from_bytes(&ctx, &bytes, &[ring, INDEXER_D], DType::BF16)
            .expect("ring"),
        blk_keys: Tensor::zeros(&ctx, &[16, INDEXER_D], DType::BF16).expect("blocks"),
    };
    let LayerState::Attn { idx_keys, .. } = &layer else { unreachable!() };
    let snap = QsaLayerSnap::new(&ctx, &cfg, KvFormat::Q8, 8).expect("snap");
    let copy = |to_snap| {
        let pass = ctx.begin().expect("pass");
        copy_qsa_layer(&ctx, &pass, &layer, &snap, pos, m, ratio, to_snap)
            .expect("copy");
        pass.commit_wait().expect("commit");
    };
    // Tokens 45..51 of a 16-row ring.
    let rows = [13usize, 14, 15, 0, 1, 2];
    copy(true);
    for (i, r) in rows.into_iter().enumerate() {
        assert_eq!(
            snap.idx_keys.raw_bytes()[i * row..][..row],
            bytes[r * row..][..row],
            "token {}",
            pos + i
        );
    }
    idx_keys.zero_fill();
    copy(false);
    for r in 0..ring {
        let got = &idx_keys.raw_bytes()[r * row..][..row];
        if rows.contains(&r) {
            assert_eq!(got, &bytes[r * row..][..row], "row {r}");
        } else {
            assert!(got.iter().all(|&b| b == 0), "row {r} is not the chunk's");
        }
    }
}
