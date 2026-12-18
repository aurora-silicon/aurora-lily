//! End-to-end synthetic GPU-vs-CPU parity tests for multimodal EmbeddingGemma 2
//! (`VisionTower` + `AudioTower` + `MultimodalScratch` + `embed_multimodal`).

use half::bf16;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::cpu_ref::{
    assert_close, eg2_a_attn_rpe_128, eg2_a_conv_dw5_norm_silu, eg2_a_sscp_conv2d,
    eg2_attention, eg2_gelu_tanh, eg2_l2_normalize, eg2_mean_pool, eg2_rmsnorm_row,
    eg2_rope_neox, eg2_v_pool_norm, eg2_v_rope2d_64,
};
use crate::embeddinggemma2::audio::{AudioLayerW, AudioTower};
use crate::embeddinggemma2::config::{Config, Pooling};
use crate::embeddinggemma2::media::{
    AudioMelChunk, DecodedVideo, RgbImage, VisionInput, format_video_timestamp,
    preprocess_image_rgb, sscp_output_frames,
};
use crate::embeddinggemma2::mmproj::{
    AudioConfig, ClipClamp, MmProjConfig, VisionConfig,
};
use crate::embeddinggemma2::multimodal::{
    MmProj, MultimodalInput, MultimodalPart, MultimodalScratch,
};
use crate::embeddinggemma2::vision::{VisionLayerW, VisionTower};
use crate::gguf::{GgmlType, dequantize};
use crate::kernels::glm53::QWeight;

fn put_f16(b: &mut [u8], at: usize, v: f32) {
    b[at..at + 2].copy_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
}

fn rand_qweight(
    ctx: &MetalContext,
    rng: &mut StdRng,
    ty: GgmlType,
    cols: usize,
    rows: usize,
    scale: f32,
) -> (QWeight, Vec<f32>) {
    let nb = (rows * cols) / ty.block_values();
    let bb = ty.block_bytes();
    let mut raw = vec![0u8; nb * bb];
    for b in &mut raw {
        *b = rng.r#gen();
    }
    for blk in raw.chunks_exact_mut(bb) {
        match ty {
            GgmlType::Q8_0 => {
                put_f16(blk, 0, rng.gen_range((scale / 128.0)..(scale / 32.0)));
            }
            GgmlType::Bf16 => {
                blk.copy_from_slice(
                    &bf16::from_f32(rng.gen_range(-scale..scale))
                        .to_bits()
                        .to_le_bytes(),
                );
            }
            other => panic!("unexpected synthetic weight type {other:?}"),
        }
    }
    let mut cpu = vec![0.0f32; rows * cols];
    dequantize(ty, &raw, &mut cpu).unwrap();
    let qw = QWeight::from_bytes(ctx, &raw, ty, cols, rows).unwrap();
    (qw, cpu)
}

fn rand_f32(
    ctx: &MetalContext,
    rng: &mut StdRng,
    len: usize,
    lo: f32,
    hi: f32,
) -> (Tensor, Vec<f32>) {
    let v: Vec<f32> = (0..len).map(|_| rng.gen_range(lo..hi)).collect();
    let t = Tensor::from_f32(ctx, &v, &[len]).unwrap();
    (t, v)
}

fn matmul(w: &[f32], x: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut s = 0.0f32;
            for l in 0..k {
                s += x[r * k + l] * w[c * k + l];
            }
            out[r * n + c] = s;
        }
    }
    out
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x.clamp(-80.0, 80.0)).exp())
}

struct CpuVisionLayer {
    ln1: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    ao: Vec<f32>,
    qn: Vec<f32>,
    kn: Vec<f32>,
    pa: Vec<f32>,
    ln2: Vec<f32>,
    fg: Vec<f32>,
    fu: Vec<f32>,
    fd: Vec<f32>,
    pf: Vec<f32>,
}

fn cpu_vision_encode(
    cfg: &VisionConfig,
    patch_w: &[f32],
    pos_tbl: &[f32],
    layers: &[CpuVisionLayer],
    mm_w: &[f32],
    inputs: &[&VisionInput],
) -> Vec<f32> {
    let h = cfg.hidden;
    let pd = 3 * cfg.patch_size * cfg.patch_size;
    let m: usize = inputs.iter().map(|i| i.n_patches).sum();
    let mut flat_p = Vec::with_capacity(m * pd);
    let mut px = Vec::with_capacity(m);
    let mut py = Vec::with_capacity(m);
    let mut bounds = Vec::with_capacity(2 * m);
    let mut pool_meta = Vec::new();
    let mut base = 0usize;
    for &vis in inputs {
        flat_p.extend_from_slice(&vis.patches);
        px.extend_from_slice(&vis.pos_x);
        py.extend_from_slice(&vis.pos_y);
        for _ in 0..vis.n_patches {
            bounds.push(base as u32);
            bounds.push((base + vis.n_patches) as u32);
        }
        let sw = vis.grid_w / cfg.merge_size;
        let sh = vis.grid_h / cfg.merge_size;
        for oy in 0..sh {
            for ox in 0..sw {
                pool_meta.extend_from_slice(&[
                    base as u32,
                    vis.grid_w as u32,
                    ox as u32,
                    oy as u32,
                ]);
            }
        }
        base += vis.n_patches;
    }

    let mut x = matmul(patch_w, &flat_p, m, pd, h);
    for r in 0..m {
        let tx = &pos_tbl[px[r] as usize * h..(px[r] as usize + 1) * h];
        let ty = &pos_tbl[(cfg.pos_size + py[r] as usize) * h
            ..(cfg.pos_size + py[r] as usize + 1) * h];
        for c in 0..h {
            x[r * h + c] += tx[c] + ty[c];
        }
    }

    for l in layers {
        let mut hn = vec![0.0f32; m * h];
        for r in 0..m {
            hn[r * h..(r + 1) * h].copy_from_slice(&eg2_rmsnorm_row(
                &x[r * h..(r + 1) * h],
                Some(&l.ln1),
                cfg.rms_eps,
            ));
        }
        let mut q = matmul(&l.q, &hn, m, h, h);
        let mut k = matmul(&l.k, &hn, m, h, h);
        let mut v = matmul(&l.v, &hn, m, h, h);
        for r in 0..m {
            for hi in 0..cfg.n_head {
                let s = (r * cfg.n_head + hi) * 64;
                let mut qh = eg2_rmsnorm_row(&q[s..s + 64], Some(&l.qn), cfg.rms_eps);
                eg2_v_rope2d_64(&mut qh, px[r], py[r], cfg.rope_theta);
                q[s..s + 64].copy_from_slice(&qh);

                let mut kh = eg2_rmsnorm_row(&k[s..s + 64], Some(&l.kn), cfg.rms_eps);
                eg2_v_rope2d_64(&mut kh, px[r], py[r], cfg.rope_theta);
                k[s..s + 64].copy_from_slice(&kh);

                let vh = eg2_rmsnorm_row(&v[s..s + 64], None, cfg.rms_eps);
                v[s..s + 64].copy_from_slice(&vh);
            }
        }
        let heads = eg2_attention(&q, &k, &v, &bounds, cfg.n_head, cfg.n_head, 64, 0);
        let ao = matmul(&l.ao, &heads, m, h, h);
        for r in 0..m {
            let n = eg2_rmsnorm_row(&ao[r * h..(r + 1) * h], Some(&l.pa), cfg.rms_eps);
            for c in 0..h {
                x[r * h + c] += n[c];
            }
        }
        let mut fn_in = vec![0.0f32; m * h];
        for r in 0..m {
            fn_in[r * h..(r + 1) * h].copy_from_slice(&eg2_rmsnorm_row(
                &x[r * h..(r + 1) * h],
                Some(&l.ln2),
                cfg.rms_eps,
            ));
        }
        let g = matmul(&l.fg, &fn_in, m, h, cfg.ff);
        let u = matmul(&l.fu, &fn_in, m, h, cfg.ff);
        let mid: Vec<f32> =
            g.iter().zip(&u).map(|(&a, &b)| eg2_gelu_tanh(a) * b).collect();
        let fo = matmul(&l.fd, &mid, m, cfg.ff, h);
        for r in 0..m {
            let n = eg2_rmsnorm_row(&fo[r * h..(r + 1) * h], Some(&l.pf), cfg.rms_eps);
            for c in 0..h {
                x[r * h + c] += n[c];
            }
        }
    }

    let soft = pool_meta.len() / 4;
    let pooled = eg2_v_pool_norm(&x, &pool_meta, h, cfg.merge_size, cfg.rms_eps);
    matmul(mm_w, &pooled, soft, h, cfg.proj_dim)
}

struct CpuAudioLayer {
    ffn_norm: Vec<f32>,
    ffn_up: Vec<f32>,
    ffn_down: Vec<f32>,
    ffn_post_norm: Vec<f32>,
    c_ffn_up: ClipClamp,
    c_ffn_down: ClipClamp,
    attn_pre_norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    k_rel: Vec<f32>,
    o: Vec<f32>,
    attn_post_norm: Vec<f32>,
    pds: Vec<f32>,
    c_q: ClipClamp,
    c_k: ClipClamp,
    c_v: ClipClamp,
    c_o: ClipClamp,
    conv_pre_norm: Vec<f32>,
    conv_pw1: Vec<f32>,
    conv_dw: Vec<f32>,
    conv_post_dw_norm: Vec<f32>,
    conv_pw2: Vec<f32>,
    c_pw1: ClipClamp,
    c_pw2: ClipClamp,
    ffn_norm_1: Vec<f32>,
    ffn_up_1: Vec<f32>,
    ffn_down_1: Vec<f32>,
    ffn_post_norm_1: Vec<f32>,
    ln2: Vec<f32>,
    c_ffn_up_1: ClipClamp,
    c_ffn_down_1: ClipClamp,
}

type AudioMatmul = fn(&[f32], &[f32], usize, usize, usize) -> Vec<f32>;

// All projections in this short audio fixture take BF16 matrix operands on
// matrix units. Round the activations and the dequantized Q8_0 weights at each
// projection boundary, keeping accumulation and the Conformer residuals in F32.
fn matmul_bf16(w: &[f32], x: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let round =
        |v: &[f32]| v.iter().map(|&f| bf16::from_f32(f).to_f32()).collect::<Vec<_>>();
    matmul(&round(w), &round(x), m, k, n)
}

#[allow(clippy::too_many_arguments)]
fn cpu_audio_ffn(
    matmul: AudioMatmul,
    x: &mut [f32],
    m: usize,
    h: usize,
    ff: usize,
    eps: f32,
    nw: &[f32],
    up_w: &[f32],
    dn_w: &[f32],
    pw: &[f32],
    ow: Option<&[f32]>,
    c_up: &ClipClamp,
    c_dn: &ClipClamp,
) {
    let mut xn = vec![0.0f32; m * h];
    for r in 0..m {
        let nr = eg2_rmsnorm_row(&x[r * h..(r + 1) * h], Some(nw), eps);
        for c in 0..h {
            xn[r * h + c] = nr[c].clamp(c_up.inp_min, c_up.inp_max);
        }
    }
    let up = matmul(up_w, &xn, m, h, ff);
    let mid: Vec<f32> = up
        .iter()
        .map(|&v| {
            silu(v.clamp(c_up.out_min, c_up.out_max)).clamp(c_dn.inp_min, c_dn.inp_max)
        })
        .collect();
    let dn = matmul(dn_w, &mid, m, ff, h);
    for r in 0..m {
        let cl: Vec<f32> = dn[r * h..(r + 1) * h]
            .iter()
            .map(|&v| v.clamp(c_dn.out_min, c_dn.out_max))
            .collect();
        let pn = eg2_rmsnorm_row(&cl, Some(pw), eps);
        for c in 0..h {
            x[r * h + c] += 0.5 * pn[c];
        }
        if let Some(lw) = ow {
            let ln = eg2_rmsnorm_row(&x[r * h..(r + 1) * h], Some(lw), eps);
            x[r * h..(r + 1) * h].copy_from_slice(&ln);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_audio_encode(
    matmul: AudioMatmul,
    cfg: &AudioConfig,
    conv0_w: &[f32],
    conv0_nw: &[f32],
    conv1_w: &[f32],
    conv1_nw: &[f32],
    inp_proj_w: &[f32],
    layers: &[CpuAudioLayer],
    out_w: &[f32],
    out_b: &[f32],
    mm_w: &[f32],
    chunk: &AudioMelChunk,
) -> Vec<f32> {
    let h = cfg.hidden;
    let t1 = (chunk.n_frames - 1) / 2 + 1;
    let f1 = (cfg.n_mel - 1) / 2 + 1;
    let m = sscp_output_frames(chunk.n_frames);
    let c0 = eg2_a_sscp_conv2d(
        &chunk.data,
        conv0_w,
        conv0_nw,
        chunk.n_frames,
        cfg.n_mel,
        1,
        cfg.conv0_ch,
        cfg.rms_eps,
    );
    let c1 = eg2_a_sscp_conv2d(
        &c0,
        conv1_w,
        conv1_nw,
        t1,
        f1,
        cfg.conv0_ch,
        cfg.conv1_ch,
        cfg.rms_eps,
    );
    let mut x = matmul(inp_proj_w, &c1, m, h, h);

    let rpe_len = cfg.max_past + 1;
    let num_ts = h / 2;
    let log_inc = 10_000.0f32.ln() / (num_ts - 1) as f32;
    let mut pos_emb = vec![0.0f32; rpe_len * h];
    for p in 0..rpe_len {
        let pos = (cfg.max_past - p) as f32;
        for i in 0..num_ts {
            let (s, c) = (pos * (-(i as f32) * log_inc).exp()).sin_cos();
            pos_emb[p * h + i] = s;
            pos_emb[p * h + num_ts + i] = c;
        }
    }
    let q_scale = (1.0f32 / (cfg.head_dim as f32).sqrt()) / 2.0f32.ln();
    let k_scale = (1.0f32 + 1.0f32.exp()).ln() / 2.0f32.ln();

    for l in layers {
        cpu_audio_ffn(
            matmul,
            &mut x,
            m,
            h,
            cfg.ff,
            cfg.rms_eps,
            &l.ffn_norm,
            &l.ffn_up,
            &l.ffn_down,
            &l.ffn_post_norm,
            None,
            &l.c_ffn_up,
            &l.c_ffn_down,
        );

        let rpe_k = matmul(&l.k_rel, &pos_emb, rpe_len, h, h);
        let project_qkv = |w: &[f32], cl: &ClipClamp| {
            let mut xn = vec![0.0f32; m * h];
            for r in 0..m {
                let nr = eg2_rmsnorm_row(
                    &x[r * h..(r + 1) * h],
                    Some(&l.attn_pre_norm),
                    cfg.rms_eps,
                );
                for c in 0..h {
                    xn[r * h + c] = nr[c].clamp(cl.inp_min, cl.inp_max);
                }
            }
            matmul(w, &xn, m, h, h)
        };
        let q = project_qkv(&l.q, &l.c_q);
        let k = project_qkv(&l.k, &l.c_k);
        let v = project_qkv(&l.v, &l.c_v);
        let attn = eg2_a_attn_rpe_128(
            &q,
            &k,
            &v,
            &rpe_k,
            &l.pds,
            cfg.n_head,
            m,
            cfg.max_past,
            q_scale,
            k_scale,
            cfg.softcap,
            (l.c_q.out_min, l.c_q.out_max),
            (l.c_k.out_min, l.c_k.out_max),
            (l.c_v.out_min, l.c_v.out_max),
            (l.c_o.inp_min, l.c_o.inp_max),
        );
        let ao = matmul(&l.o, &attn, m, h, h);
        for r in 0..m {
            let cl: Vec<f32> = ao[r * h..(r + 1) * h]
                .iter()
                .map(|&v| v.clamp(l.c_o.out_min, l.c_o.out_max))
                .collect();
            let pn = eg2_rmsnorm_row(&cl, Some(&l.attn_post_norm), cfg.rms_eps);
            for c in 0..h {
                x[r * h + c] += pn[c];
            }
        }

        let mut cn = vec![0.0f32; m * h];
        for r in 0..m {
            let nr = eg2_rmsnorm_row(
                &x[r * h..(r + 1) * h],
                Some(&l.conv_pre_norm),
                cfg.rms_eps,
            );
            for c in 0..h {
                cn[r * h + c] = nr[c].clamp(l.c_pw1.inp_min, l.c_pw1.inp_max);
            }
        }
        let pw1 = matmul(&l.conv_pw1, &cn, m, h, 2 * h);
        let mut glu = vec![0.0f32; m * h];
        for r in 0..m {
            for c in 0..h {
                let a = pw1[r * 2 * h + c].clamp(l.c_pw1.out_min, l.c_pw1.out_max);
                let b = pw1[r * 2 * h + h + c].clamp(l.c_pw1.out_min, l.c_pw1.out_max);
                glu[r * h + c] = a / (1.0 + (-b).exp());
            }
        }
        let dw = eg2_a_conv_dw5_norm_silu(
            &glu,
            &l.conv_dw,
            &l.conv_post_dw_norm,
            h,
            m,
            cfg.rms_eps,
            l.c_pw2.inp_min,
            l.c_pw2.inp_max,
        );
        let pw2 = matmul(&l.conv_pw2, &dw, m, h, h);
        for r in 0..m {
            for c in 0..h {
                x[r * h + c] += pw2[r * h + c].clamp(l.c_pw2.out_min, l.c_pw2.out_max);
            }
        }

        cpu_audio_ffn(
            matmul,
            &mut x,
            m,
            h,
            cfg.ff,
            cfg.rms_eps,
            &l.ffn_norm_1,
            &l.ffn_up_1,
            &l.ffn_down_1,
            &l.ffn_post_norm_1,
            Some(&l.ln2),
            &l.c_ffn_up_1,
            &l.c_ffn_down_1,
        );
    }

    let pre_out = matmul(out_w, &x, m, h, cfg.out_proj_dim);
    let mut normed = Vec::with_capacity(m * cfg.out_proj_dim);
    for r in 0..m {
        let sum: Vec<f32> = pre_out[r * cfg.out_proj_dim..(r + 1) * cfg.out_proj_dim]
            .iter()
            .zip(out_b)
            .map(|(&a, &b)| a + b)
            .collect();
        normed.extend(eg2_rmsnorm_row(&sum, None, cfg.rms_eps));
    }
    let proj = matmul(mm_w, &normed, m, cfg.out_proj_dim, cfg.proj_dim);
    proj[..chunk.n_out_tokens * cfg.proj_dim].to_vec()
}

#[allow(clippy::type_complexity)]
#[test]
fn multimodal_vision_audio_video_and_text_end_to_end_matches_cpu() {
    let ctx = MetalContext::new().expect("MetalContext");
    let mut rng = StdRng::seed_from_u64(99);

    let tcfg = Config {
        n_layer: 2,
        hidden: 512,
        ple_dim: 512,
        embd_out: 768,
        vocab: 262_144,
        ff: 512,
        n_head: 4,
        swa: vec![true, false],
        n_head_kv: vec![2, 1],
        head_dim: 512,
        head_dim_swa: 256,
        window: 64,
        half_window: 32,
        rope_base: 1e6,
        rope_base_swa: 1e4,
        rms_eps: 1e-6,
        context_length: 2048,
        pooling: Pooling::Mean,
        bos: 2,
        eos: 1,
        add_bos: true,
        add_eos: true,
    };
    let mut vcfg = VisionConfig::embeddinggemma_2();
    vcfg.n_layer = 2;
    vcfg.ff = 768;
    vcfg.pos_size = 32;

    let mut acfg = AudioConfig::embeddinggemma_2();
    acfg.n_layer = 2;
    acfg.ff = 1024;

    let tok =
        crate::embeddinggemma2::tokenizer::EmbeddingTokenizer::from_test_vocab(&tcfg)
            .unwrap();

    // Build small synthetic text backbone (small vocab table mapped via BF16; only IDs < 200 or special IDs touched? Wait: embed reads up to vocab!).
    // Use vocab=256 only? Wait: special tokens need to fit vocab < 256 if we use a tiny table!
    // Instead test with full 512-row QWeight or shrink special IDs? Even better: test vocab = 262144? 262144 * 512 * 2 = 268 MB! Let's use vocab = 512 and override mm_tokens IDs via tiny JSON, OR just test run! Wait: 512 rows is 512 KB and JSON maps <|image> etc to 3..9!
    let mut tcfg = tcfg;
    tcfg.vocab = 512;
    // Actually EmbeddingTokenizer::from_test_vocab mapped special tokens at 255999+; let's map them cleanly for small synthetic vocab below:
    drop(tok);
    let mut vocab_map = serde_json::Map::new();
    for (name, id) in [
        ("<eos>", tcfg.eos),
        ("<bos>", tcfg.bos),
        ("<|image>", 3u32),
        ("<image|>", 4u32),
        ("<|audio>", 5u32),
        ("<audio|>", 6u32),
        ("<|image|>", 7u32),
        ("<|audio|>", 8u32),
        ("<|video|>", 9u32),
    ] {
        vocab_map.insert(name.into(), serde_json::json!(id));
    }
    for (idx, b) in (32u8..=126u8).enumerate() {
        let id = 20 + idx as u32;
        let ch = if b == b' ' { 'Ġ' } else { b as char };
        vocab_map.entry(ch.to_string()).or_insert_with(|| serde_json::json!(id));
    }
    let spec = serde_json::json!({
        "version": "1.0",
        "model": { "type": "BPE", "vocab": vocab_map, "merges": [] },
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false
        }
    });
    let tok_inner =
        tokenizers::Tokenizer::from_bytes(spec.to_string().as_bytes()).unwrap();
    let tok = crate::embeddinggemma2::tokenizer::EmbeddingTokenizer::from_raw_parts(
        tok_inner, &tcfg,
    );

    // 1. Vision 2-layer weights.
    let (v_patch, v_patch_cpu) =
        rand_qweight(&ctx, &mut rng, GgmlType::Bf16, 768, vcfg.hidden, 0.04);
    let (v_pos, v_pos_cpu) =
        rand_f32(&ctx, &mut rng, 2 * vcfg.pos_size * vcfg.hidden, -0.3, 0.3);
    let (v_mm, v_mm_cpu) =
        rand_qweight(&ctx, &mut rng, GgmlType::Bf16, vcfg.hidden, vcfg.proj_dim, 0.04);
    let mut v_layers = Vec::new();
    let mut v_cpu_layers = Vec::new();
    for _ in 0..vcfg.n_layer {
        let (ln1, c_ln1) = rand_f32(&ctx, &mut rng, vcfg.hidden, 0.8, 1.3);
        let (q, c_q) = rand_qweight(
            &ctx,
            &mut rng,
            GgmlType::Q8_0,
            vcfg.hidden,
            vcfg.hidden,
            0.04,
        );
        let (k, c_k) = rand_qweight(
            &ctx,
            &mut rng,
            GgmlType::Q8_0,
            vcfg.hidden,
            vcfg.hidden,
            0.04,
        );
        let (v, c_v) = rand_qweight(
            &ctx,
            &mut rng,
            GgmlType::Q8_0,
            vcfg.hidden,
            vcfg.hidden,
            0.04,
        );
        let (attn_out, c_ao) = rand_qweight(
            &ctx,
            &mut rng,
            GgmlType::Q8_0,
            vcfg.hidden,
            vcfg.hidden,
            0.04,
        );
        let (q_norm, c_qn) = rand_f32(&ctx, &mut rng, 64, 0.8, 1.3);
        let (k_norm, c_kn) = rand_f32(&ctx, &mut rng, 64, 0.8, 1.3);
        let (attn_post_norm, c_pa) = rand_f32(&ctx, &mut rng, vcfg.hidden, 0.8, 1.3);
        let (ln2, c_ln2) = rand_f32(&ctx, &mut rng, vcfg.hidden, 0.8, 1.3);
        let (ffn_gate, c_fg) =
            rand_qweight(&ctx, &mut rng, GgmlType::Q8_0, vcfg.hidden, vcfg.ff, 0.04);
        let (ffn_up, c_fu) =
            rand_qweight(&ctx, &mut rng, GgmlType::Q8_0, vcfg.hidden, vcfg.ff, 0.04);
        let (ffn_down, c_fd) =
            rand_qweight(&ctx, &mut rng, GgmlType::Q8_0, vcfg.ff, vcfg.hidden, 0.04);
        let (ffn_post_norm, c_pf) = rand_f32(&ctx, &mut rng, vcfg.hidden, 0.8, 1.3);
        v_layers.push(VisionLayerW {
            ln1,
            q,
            k,
            v,
            attn_out,
            q_norm,
            k_norm,
            attn_post_norm,
            ln2,
            ffn_gate,
            ffn_up,
            ffn_down,
            ffn_post_norm,
            q_clamp: ClipClamp::default(),
            k_clamp: ClipClamp::default(),
            v_clamp: ClipClamp::default(),
            attn_out_clamp: ClipClamp::default(),
            ffn_gate_clamp: ClipClamp::default(),
            ffn_up_clamp: ClipClamp::default(),
            ffn_down_clamp: ClipClamp::default(),
        });
        v_cpu_layers.push(CpuVisionLayer {
            ln1: c_ln1,
            q: c_q,
            k: c_k,
            v: c_v,
            ao: c_ao,
            qn: c_qn,
            kn: c_kn,
            pa: c_pa,
            ln2: c_ln2,
            fg: c_fg,
            fu: c_fu,
            fd: c_fd,
            pf: c_pf,
        });
    }
    let v_tower =
        VisionTower::from_parts(&ctx, vcfg.clone(), v_patch, v_pos, v_layers, v_mm)
            .unwrap();

    // 2. Audio 2-layer weights (distinct non-trivial clamps at realistic Q8_0 magnitude!).
    let (a_c0w, c_c0w) = rand_f32(&ctx, &mut rng, 9 * acfg.conv0_ch, -0.2, 0.2);
    let (a_c0n, c_c0n) = rand_f32(&ctx, &mut rng, acfg.conv0_ch, 0.8, 1.3);
    let (a_c1w, c_c1w) =
        rand_f32(&ctx, &mut rng, 9 * acfg.conv0_ch * acfg.conv1_ch, -0.1, 0.1);
    let (a_c1n, c_c1n) = rand_f32(&ctx, &mut rng, acfg.conv1_ch, 0.8, 1.3);
    let (a_in, c_ain) =
        rand_qweight(&ctx, &mut rng, GgmlType::Bf16, acfg.hidden, acfg.hidden, 0.03);
    let (a_out, c_aout) = rand_qweight(
        &ctx,
        &mut rng,
        GgmlType::Q8_0,
        acfg.hidden,
        acfg.out_proj_dim,
        0.04,
    );
    let (a_ob, c_aob) = rand_f32(&ctx, &mut rng, acfg.out_proj_dim, -0.1, 0.1);
    let (a_mm, c_amm) = rand_qweight(
        &ctx,
        &mut rng,
        GgmlType::Q8_0,
        acfg.out_proj_dim,
        acfg.proj_dim,
        0.04,
    );
    let mut a_layers = Vec::new();
    let mut a_cpu_layers = Vec::new();
    let mk_clamp = |lo: f32, hi: f32| ClipClamp {
        inp_min: -lo,
        inp_max: hi,
        out_min: -lo * 1.1,
        out_max: hi * 1.1,
    };
    for il in 0..acfg.n_layer {
        let ah = acfg.hidden;
        let af = acfg.ff;
        let (ffn_norm, c_fn) = rand_f32(&ctx, &mut rng, ah, 0.8, 1.3);
        let (ffn_up, c_fu) = rand_qweight(&ctx, &mut rng, GgmlType::Q8_0, ah, af, 0.04);
        let (ffn_down, c_fd) =
            rand_qweight(&ctx, &mut rng, GgmlType::Q8_0, af, ah, 0.04);
        let (ffn_post_norm, c_fpn) = rand_f32(&ctx, &mut rng, ah, 0.8, 1.3);
        let (attn_pre_norm, c_apn) = rand_f32(&ctx, &mut rng, ah, 0.8, 1.3);
        let (attn_q, c_aq) = rand_qweight(&ctx, &mut rng, GgmlType::Q8_0, ah, ah, 0.04);
        let (attn_k, c_ak) = rand_qweight(&ctx, &mut rng, GgmlType::Q8_0, ah, ah, 0.04);
        let (attn_v, c_av) = rand_qweight(&ctx, &mut rng, GgmlType::Q8_0, ah, ah, 0.04);
        let (attn_k_rel, c_akr) =
            rand_qweight(&ctx, &mut rng, GgmlType::Q8_0, ah, ah, 0.04);
        let (attn_out, c_ao) =
            rand_qweight(&ctx, &mut rng, GgmlType::Q8_0, ah, ah, 0.04);
        let (attn_post_norm, c_apo) = rand_f32(&ctx, &mut rng, ah, 0.8, 1.3);
        let (per_dim_scale, c_pds) = rand_f32(&ctx, &mut rng, 128, 0.1, 1.4);
        let (conv_pre_norm, c_cpn) = rand_f32(&ctx, &mut rng, ah, 0.8, 1.3);
        let (conv_pw1, c_pw1) =
            rand_qweight(&ctx, &mut rng, GgmlType::Q8_0, ah, 2 * ah, 0.04);
        let (conv_dw, c_dw) = rand_f32(&ctx, &mut rng, 5 * ah, -0.3, 0.3);
        let (conv_post_dw_norm, c_cdn) = rand_f32(&ctx, &mut rng, ah, 0.8, 1.3);
        let (conv_pw2, c_pw2) =
            rand_qweight(&ctx, &mut rng, GgmlType::Q8_0, ah, ah, 0.04);
        let (ffn_norm_1, c_fn1) = rand_f32(&ctx, &mut rng, ah, 0.8, 1.3);
        let (ffn_up_1, c_fu1) =
            rand_qweight(&ctx, &mut rng, GgmlType::Q8_0, ah, af, 0.04);
        let (ffn_down_1, c_fd1) =
            rand_qweight(&ctx, &mut rng, GgmlType::Q8_0, af, ah, 0.04);
        let (ffn_post_norm_1, c_fpn1) = rand_f32(&ctx, &mut rng, ah, 0.8, 1.3);
        let (ln2, c_ln2) = rand_f32(&ctx, &mut rng, ah, 0.8, 1.3);

        // Layer 1 tests non-uniform Q/K/V inp clamps as well!
        let c_ffn_up = mk_clamp(1.2, 1.3);
        let c_ffn_down = mk_clamp(1.4, 1.5);
        let c_q = mk_clamp(1.1, 1.2);
        let c_k = if il == 0 { c_q } else { mk_clamp(0.95, 1.25) };
        let c_v = if il == 0 { c_q } else { mk_clamp(1.05, 1.35) };
        let c_attn_out = mk_clamp(1.3, 1.4);
        let c_conv_pw1 = mk_clamp(1.2, 1.3);
        let c_conv_pw2 = mk_clamp(1.1, 1.2);
        let c_ffn_up_1 = mk_clamp(1.3, 1.4);
        let c_ffn_down_1 = mk_clamp(1.2, 1.5);

        a_layers.push(AudioLayerW {
            ffn_norm,
            ffn_up,
            ffn_down,
            ffn_post_norm,
            c_ffn_up,
            c_ffn_down,
            attn_pre_norm,
            attn_q,
            attn_k,
            attn_v,
            attn_k_rel,
            attn_out,
            attn_post_norm,
            per_dim_scale,
            c_q,
            c_k,
            c_v,
            c_attn_out,
            conv_pre_norm,
            conv_pw1,
            conv_dw,
            conv_post_dw_norm,
            conv_pw2,
            c_conv_pw1,
            c_conv_pw2,
            ffn_norm_1,
            ffn_up_1,
            ffn_down_1,
            ffn_post_norm_1,
            ln2,
            c_ffn_up_1,
            c_ffn_down_1,
        });
        a_cpu_layers.push(CpuAudioLayer {
            ffn_norm: c_fn,
            ffn_up: c_fu,
            ffn_down: c_fd,
            ffn_post_norm: c_fpn,
            c_ffn_up,
            c_ffn_down,
            attn_pre_norm: c_apn,
            q: c_aq,
            k: c_ak,
            v: c_av,
            k_rel: c_akr,
            o: c_ao,
            attn_post_norm: c_apo,
            pds: c_pds,
            c_q,
            c_k,
            c_v,
            c_o: c_attn_out,
            conv_pre_norm: c_cpn,
            conv_pw1: c_pw1,
            conv_dw: c_dw,
            conv_post_dw_norm: c_cdn,
            conv_pw2: c_pw2,
            c_pw1: c_conv_pw1,
            c_pw2: c_conv_pw2,
            ffn_norm_1: c_fn1,
            ffn_up_1: c_fu1,
            ffn_down_1: c_fd1,
            ffn_post_norm_1: c_fpn1,
            ln2: c_ln2,
            c_ffn_up_1,
            c_ffn_down_1,
        });
    }
    let a_tower = AudioTower::from_parts(
        &ctx,
        acfg.clone(),
        a_c0w,
        a_c0n,
        a_c1w,
        a_c1n,
        a_in,
        a_layers,
        a_out,
        a_ob,
        a_mm,
    )
    .unwrap();
    let mmproj = MmProj::from_parts(
        MmProjConfig { vision: Some(vcfg.clone()), audio: Some(acfg.clone()) },
        Some(v_tower),
        Some(a_tower),
    );

    // 3. Text backbone 2-layer weights.
    let (embed, embed_cpu) =
        rand_qweight(&ctx, &mut rng, GgmlType::Bf16, tcfg.hidden, tcfg.vocab, 0.05);
    let (ple_proj, ple_proj_cpu) = rand_qweight(
        &ctx,
        &mut rng,
        GgmlType::Bf16,
        tcfg.hidden,
        tcfg.n_layer * tcfg.ple_dim,
        0.04,
    );
    let (ple_norm, ple_norm_cpu) = rand_f32(&ctx, &mut rng, tcfg.ple_dim, 0.8, 1.3);
    let (out_norm, out_norm_cpu) = rand_f32(&ctx, &mut rng, tcfg.hidden, 0.8, 1.3);
    let (output, out_cpu) =
        rand_qweight(&ctx, &mut rng, GgmlType::Q8_0, tcfg.hidden, tcfg.embd_out, 0.04);
    let mut t_layers = Vec::new();
    let mut t_cpu = Vec::new();
    for il in 0..2 {
        let qw = tcfg.q_width(il);
        let kvw = tcfg.kv_width(il);
        let d = tcfg.head_dim_of(il);
        let (attn_norm, c_an) = rand_f32(&ctx, &mut rng, tcfg.hidden, 0.8, 1.3);
        let (q, c_q) =
            rand_qweight(&ctx, &mut rng, GgmlType::Q8_0, tcfg.hidden, qw, 0.04);
        let (k, c_k) =
            rand_qweight(&ctx, &mut rng, GgmlType::Q8_0, tcfg.hidden, kvw, 0.04);
        let (v, c_v) =
            rand_qweight(&ctx, &mut rng, GgmlType::Q8_0, tcfg.hidden, kvw, 0.04);
        let (attn_out, c_ao) =
            rand_qweight(&ctx, &mut rng, GgmlType::Q8_0, qw, tcfg.hidden, 0.04);
        let (q_norm, c_qn) = rand_f32(&ctx, &mut rng, d, 0.8, 1.3);
        let (k_norm, c_kn) = rand_f32(&ctx, &mut rng, d, 0.8, 1.3);
        let (post_attn_norm, c_pa) = rand_f32(&ctx, &mut rng, tcfg.hidden, 0.8, 1.3);
        let (ffn_norm, c_fn) = rand_f32(&ctx, &mut rng, tcfg.hidden, 0.8, 1.3);
        let (ffn_gate, c_fg) =
            rand_qweight(&ctx, &mut rng, GgmlType::Q8_0, tcfg.hidden, tcfg.ff, 0.04);
        let (ffn_up, c_fu) =
            rand_qweight(&ctx, &mut rng, GgmlType::Q8_0, tcfg.hidden, tcfg.ff, 0.04);
        let (ffn_down, c_fd) =
            rand_qweight(&ctx, &mut rng, GgmlType::Q8_0, tcfg.ff, tcfg.hidden, 0.04);
        let (post_ffw_norm, c_pf) = rand_f32(&ctx, &mut rng, tcfg.hidden, 0.8, 1.3);
        let (inp_gate, c_ig) = rand_qweight(
            &ctx,
            &mut rng,
            GgmlType::Q8_0,
            tcfg.hidden,
            tcfg.ple_dim,
            0.04,
        );
        let (proj, c_pr) = rand_qweight(
            &ctx,
            &mut rng,
            GgmlType::Q8_0,
            tcfg.ple_dim,
            tcfg.hidden,
            0.04,
        );
        let (post_norm, c_pn) = rand_f32(&ctx, &mut rng, tcfg.hidden, 0.8, 1.3);
        let (out_scale, c_os) = rand_f32(&ctx, &mut rng, 1, 0.7, 0.9);
        t_layers.push(LayerW {
            attn_norm,
            q,
            k,
            v,
            attn_out,
            q_norm,
            k_norm,
            post_attn_norm,
            ffn_norm,
            ffn_gate,
            ffn_up,
            ffn_down,
            post_ffw_norm,
            inp_gate,
            proj,
            post_norm,
            out_scale,
        });
        t_cpu.push((
            c_an, c_q, c_k, c_v, c_ao, c_qn, c_kn, c_pa, c_fn, c_fg, c_fu, c_fd, c_pf,
            c_ig, c_pr, c_pn, c_os,
        ));
    }
    let model = EmbeddingGemma2Model::from_parts_mm(
        &ctx,
        tcfg.clone(),
        Some(tok.clone()),
        Some(mmproj),
        t_layers,
        embed,
        ple_proj,
        ple_norm,
        out_norm,
        output,
    )
    .unwrap();

    // 4. Construct synthetic inputs (Text+Image, Image+Audio, Video+Timestamps+Audio).
    let mk_rgb = |w: usize, h: usize, seed: u8| {
        let mut data = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                data.push(((x * 7 + y * 3 + seed as usize) % 256) as u8);
                data.push(((x * 5 + y * 11 + seed as usize) % 256) as u8);
                data.push(((x * 13 + y * 2 + seed as usize) % 256) as u8);
            }
        }
        RgbImage::new(w, h, data).unwrap()
    };
    let img0 = preprocess_image_rgb(&mk_rgb(96, 48, 1), &vcfg, 2, None).unwrap();
    let img1 = preprocess_image_rgb(&mk_rgb(48, 48, 2), &vcfg, 1, None).unwrap();
    let vid_f0 = preprocess_image_rgb(&mk_rgb(48, 48, 3), &vcfg, 1, None).unwrap();
    let vid_f1 = preprocess_image_rgb(&mk_rgb(48, 48, 4), &vcfg, 1, None).unwrap();

    let mel_frames = 17usize;
    let mel_data: Vec<f32> =
        (0..mel_frames * acfg.n_mel).map(|_| rng.gen_range(-6.0..0.5)).collect();
    let audio_chunk = AudioMelChunk {
        data: mel_data,
        n_frames: mel_frames,
        n_mel: acfg.n_mel,
        n_out_tokens: sscp_output_frames(mel_frames),
    };

    let inputs = vec![
        MultimodalInput {
            parts: vec![
                MultimodalPart::Text("hi ".into()),
                MultimodalPart::Image(img0.clone()),
                MultimodalPart::Text("ok".into()),
            ],
        },
        MultimodalInput {
            parts: vec![
                MultimodalPart::Image(img1.clone()),
                MultimodalPart::Audio(vec![audio_chunk.clone()]),
            ],
        },
        MultimodalInput {
            parts: vec![MultimodalPart::Video {
                decoded: DecodedVideo {
                    frames: vec![vid_f0.clone(), vid_f1.clone()],
                    frame_timestamps_s: vec![0.0, 1.0],
                    duration_s: 2.0,
                    audio: vec![audio_chunk.clone()],
                },
                add_timestamps: true,
            }],
        },
    ];

    let mut mm_sc =
        MultimodalScratch::new(&ctx, &tcfg, model.mmproj.as_ref(), 256, 8).unwrap();
    let (gpu_embs, prompt_toks) =
        model.embed_multimodal(&ctx, &mut mm_sc, &inputs, None, true).unwrap();
    assert_eq!(gpu_embs.len(), 3);
    assert!(prompt_toks > 20);

    // Reference CPU run.
    let cpu_vis_all = cpu_vision_encode(
        &vcfg,
        &v_patch_cpu,
        &v_pos_cpu,
        &v_cpu_layers,
        &v_mm_cpu,
        &[&img0, &img1, &vid_f0, &vid_f1],
    );
    let audio_reference = |project: AudioMatmul| {
        cpu_audio_encode(
            project,
            &acfg,
            &c_c0w,
            &c_c0n,
            &c_c1w,
            &c_c1n,
            &c_ain,
            &a_cpu_layers,
            &c_aout,
            &c_aob,
            &c_amm,
            &audio_chunk,
        )
    };
    // Keep the full-precision reference for cosine and end-to-end fidelity.
    let cpu_aud = audio_reference(matmul);

    // Verify VisionTower and AudioTower independently before backbone assembly.
    let mmproj_ref = model.mmproj.as_ref().unwrap();
    let v_tower_ref = mmproj_ref.vision.as_ref().unwrap();
    let mut v_sc = v_tower_ref.new_scratch(&ctx, 256).unwrap();
    let gpu_vis_all = v_tower_ref
        .encode_batch(&ctx, &mut v_sc, &[&img0, &img1, &vid_f0, &vid_f1])
        .unwrap();
    let vis_cos: f32 =
        gpu_vis_all.iter().zip(&cpu_vis_all).map(|(a, b)| a * b).sum::<f32>()
            / (gpu_vis_all.iter().map(|v| v * v).sum::<f32>().sqrt()
                * cpu_vis_all.iter().map(|v| v * v).sum::<f32>().sqrt());
    assert!(vis_cos > 0.999, "direct VisionTower cosine {vis_cos}");
    assert_close(&gpu_vis_all, &cpu_vis_all, 5e-2, 5e-2);

    let a_tower_ref = mmproj_ref.audio.as_ref().unwrap();
    let mut a_sc = a_tower_ref.new_scratch(&ctx, 64).unwrap();
    let gpu_aud = a_tower_ref.encode_chunk(&ctx, &mut a_sc, &audio_chunk).unwrap();
    let aud_cos: f32 = gpu_aud.iter().zip(&cpu_aud).map(|(a, b)| a * b).sum::<f32>()
        / (gpu_aud.iter().map(|v| v * v).sum::<f32>().sqrt()
            * cpu_aud.iter().map(|v| v * v).sum::<f32>().sqrt());
    assert!(aud_cos > 0.999, "direct AudioTower cosine {aud_cos}");
    if ctx.matrix_units() {
        assert_close(&gpu_aud, &audio_reference(matmul_bf16), 1.5e-1, 1.5e-1);
    } else {
        assert_close(&gpu_aud, &cpu_aud, 1.5e-1, 1.5e-1);
    }

    let mmt = tok.mm_tokens();
    let h = tcfg.hidden;
    let soft0 = &cpu_vis_all[..img0.soft_tokens * h];
    let soft1 =
        &cpu_vis_all[img0.soft_tokens * h..(img0.soft_tokens + img1.soft_tokens) * h];
    let soft_vf0 = &cpu_vis_all[(img0.soft_tokens + img1.soft_tokens) * h
        ..(img0.soft_tokens + img1.soft_tokens + vid_f0.soft_tokens) * h];
    let soft_vf1 =
        &cpu_vis_all[(img0.soft_tokens + img1.soft_tokens + vid_f0.soft_tokens) * h..];

    let mut cpu_seqs: Vec<(Vec<u32>, Vec<f32>, Vec<usize>)> = Vec::new();
    // Seq 0
    {
        let mut ids = vec![tcfg.bos];
        let mut soft = Vec::new();
        let mut rows = Vec::new();
        ids.extend(tok.encode_raw("hi ").unwrap());
        ids.push(mmt.boi);
        for _ in 0..img0.soft_tokens {
            rows.push(ids.len());
            ids.push(mmt.image);
        }
        soft.extend_from_slice(soft0);
        ids.push(mmt.eoi);
        ids.extend(tok.encode_raw("ok").unwrap());
        ids.push(tcfg.eos);
        cpu_seqs.push((ids, soft, rows));
    }
    // Seq 1
    {
        let mut ids = vec![tcfg.bos, mmt.boi];
        let mut soft = Vec::new();
        let mut rows = Vec::new();
        for _ in 0..img1.soft_tokens {
            rows.push(ids.len());
            ids.push(mmt.image);
        }
        soft.extend_from_slice(soft1);
        ids.push(mmt.eoi);
        ids.push(mmt.boa);
        for _ in 0..audio_chunk.n_out_tokens {
            rows.push(ids.len());
            ids.push(mmt.audio);
        }
        soft.extend_from_slice(&cpu_aud);
        ids.push(mmt.eoa);
        ids.push(tcfg.eos);
        cpu_seqs.push((ids, soft, rows));
    }
    // Seq 2
    {
        let mut ids = vec![tcfg.bos];
        let mut soft = Vec::new();
        let mut rows = Vec::new();
        for (fi, (f, sf)) in [(0, soft_vf0), (1, soft_vf1)].iter().enumerate() {
            if fi > 0 {
                ids.extend(tok.encode_raw(" ").unwrap());
            }
            ids.extend(
                tok.encode_raw(&format!("{} ", format_video_timestamp(*f as f64)))
                    .unwrap(),
            );
            ids.push(mmt.boi);
            let n_s = sf.len() / h;
            for _ in 0..n_s {
                rows.push(ids.len());
                ids.push(mmt.image);
            }
            soft.extend_from_slice(sf);
            ids.push(mmt.eoi);
        }
        ids.extend(tok.encode_raw(" ").unwrap());
        ids.push(mmt.boa);
        for _ in 0..audio_chunk.n_out_tokens {
            rows.push(ids.len());
            ids.push(mmt.audio);
        }
        soft.extend_from_slice(&cpu_aud);
        ids.push(mmt.eoa);
        ids.push(tcfg.eos);
        cpu_seqs.push((ids, soft, rows));
    }

    let sqrt_h = (h as f32).sqrt();
    let seq_refs: Vec<&[u32]> =
        cpu_seqs.iter().map(|(ids, _, _)| ids.as_slice()).collect();
    let packed = PackedBatch::pack(&seq_refs, tcfg.vocab, tcfg.context_length).unwrap();
    let m = packed.total_tokens();
    let mut x = vec![0.0f32; m * h];
    for (r, &id) in packed.tokens.iter().enumerate() {
        for c in 0..h {
            x[r * h + c] = embed_cpu[id as usize * h + c] * sqrt_h;
        }
    }
    let mut off = 0usize;
    for (ids, soft, rows) in &cpu_seqs {
        for (si, &rel) in rows.iter().enumerate() {
            x[(off + rel) * h..(off + rel + 1) * h]
                .copy_from_slice(&soft[si * h..(si + 1) * h]);
        }
        off += ids.len();
    }

    // Run CPU backbone from combined `x`.
    let ple_raw = matmul(&ple_proj_cpu, &x, m, h, tcfg.n_layer * tcfg.ple_dim);
    let mut ple = vec![vec![0.0f32; m * tcfg.ple_dim]; tcfg.n_layer];
    for r in 0..m {
        for (il, p_il) in ple.iter_mut().enumerate() {
            let src = &ple_raw[(r * tcfg.n_layer + il) * tcfg.ple_dim
                ..(r * tcfg.n_layer + il + 1) * tcfg.ple_dim];
            let scaled: Vec<f32> = src.iter().map(|&v| v / sqrt_h).collect();
            p_il[r * tcfg.ple_dim..(r + 1) * tcfg.ple_dim].copy_from_slice(
                &eg2_rmsnorm_row(&scaled, Some(&ple_norm_cpu), tcfg.rms_eps),
            );
        }
    }
    for (il, lw) in t_cpu.iter().enumerate() {
        let (
            an,
            qw_m,
            kw_m,
            vw_m,
            ao_m,
            qn,
            kn,
            pa,
            fn_m,
            fg,
            fu,
            fd,
            pf,
            ig,
            pr,
            pn,
            os,
        ) = lw;
        let nh = tcfg.n_head;
        let kvh = tcfg.n_head_kv[il];
        let d = tcfg.head_dim_of(il);
        let hw = if tcfg.swa[il] { tcfg.half_window } else { 0 };
        let base = tcfg.rope_base_of(il);
        let mut hn = vec![0.0f32; m * h];
        for r in 0..m {
            hn[r * h..(r + 1) * h].copy_from_slice(&eg2_rmsnorm_row(
                &x[r * h..(r + 1) * h],
                Some(an),
                tcfg.rms_eps,
            ));
        }
        let mut q = matmul(qw_m, &hn, m, h, nh * d);
        let mut k = matmul(kw_m, &hn, m, h, kvh * d);
        let mut v = matmul(vw_m, &hn, m, h, kvh * d);
        for r in 0..m {
            for hi in 0..nh {
                let s = (r * nh + hi) * d;
                let mut qh = eg2_rmsnorm_row(&q[s..s + d], Some(qn), tcfg.rms_eps);
                eg2_rope_neox(&mut qh, packed.positions[r], base);
                q[s..s + d].copy_from_slice(&qh);
            }
            for khi in 0..kvh {
                let s = (r * kvh + khi) * d;
                let mut kh = eg2_rmsnorm_row(&k[s..s + d], Some(kn), tcfg.rms_eps);
                eg2_rope_neox(&mut kh, packed.positions[r], base);
                k[s..s + d].copy_from_slice(&kh);
                let vh = eg2_rmsnorm_row(&v[s..s + d], None, tcfg.rms_eps);
                v[s..s + d].copy_from_slice(&vh);
            }
        }
        let heads = eg2_attention(&q, &k, &v, &packed.seq_bounds, nh, kvh, d, hw);
        let ao = matmul(ao_m, &heads, m, nh * d, h);
        for r in 0..m {
            let n = eg2_rmsnorm_row(&ao[r * h..(r + 1) * h], Some(pa), tcfg.rms_eps);
            for c in 0..h {
                x[r * h + c] += n[c];
            }
        }
        let mut fin = vec![0.0f32; m * h];
        for r in 0..m {
            fin[r * h..(r + 1) * h].copy_from_slice(&eg2_rmsnorm_row(
                &x[r * h..(r + 1) * h],
                Some(fn_m),
                tcfg.rms_eps,
            ));
        }
        let g = matmul(fg, &fin, m, h, tcfg.ff);
        let u = matmul(fu, &fin, m, h, tcfg.ff);
        let mid: Vec<f32> =
            g.iter().zip(&u).map(|(&a, &b)| eg2_gelu_tanh(a) * b).collect();
        let fo = matmul(fd, &mid, m, tcfg.ff, h);
        for r in 0..m {
            let n = eg2_rmsnorm_row(&fo[r * h..(r + 1) * h], Some(pf), tcfg.rms_eps);
            for c in 0..h {
                x[r * h + c] += n[c];
            }
        }
        let ig_v = matmul(ig, &x, m, h, tcfg.ple_dim);
        let gp: Vec<f32> =
            ig_v.iter().zip(&ple[il]).map(|(&a, &b)| eg2_gelu_tanh(a) * b).collect();
        let po = matmul(pr, &gp, m, tcfg.ple_dim, h);
        for r in 0..m {
            let n = eg2_rmsnorm_row(&po[r * h..(r + 1) * h], Some(pn), tcfg.rms_eps);
            for c in 0..h {
                x[r * h + c] = (x[r * h + c] + n[c]) * os[0];
            }
        }
    }
    let mut hf = vec![0.0f32; m * h];
    for r in 0..m {
        hf[r * h..(r + 1) * h].copy_from_slice(&eg2_rmsnorm_row(
            &x[r * h..(r + 1) * h],
            Some(&out_norm_cpu),
            tcfg.rms_eps,
        ));
    }
    let pooled = eg2_mean_pool(&hf, &packed.seq_starts, h);
    let raw = matmul(&out_cpu, &pooled, 3, h, tcfg.embd_out);

    let (single0, _) =
        model.embed_multimodal(&ctx, &mut mm_sc, &inputs[..1], None, true).unwrap();
    let s0_iso: f32 = single0[0].iter().zip(&gpu_embs[0]).map(|(a, b)| a * b).sum();
    assert!(s0_iso > 0.9995, "packed vs single seq 0 cosine {s0_iso}");
    for i in 0..3 {
        let mut cpu_v = raw[i * tcfg.embd_out..(i + 1) * tcfg.embd_out].to_vec();
        eg2_l2_normalize(&mut cpu_v);
        let dot: f32 = gpu_embs[i].iter().zip(&cpu_v).map(|(a, b)| a * b).sum();
        assert!(dot > 0.995, "multimodal seq {i} cosine {dot}");
        assert_close(&gpu_embs[i], &cpu_v, 8e-2, 8e-2);
    }

    // Matryoshka 256-dim truncation + unit norm check.
    let (m256, _) = model
        .embed_multimodal(&ctx, &mut mm_sc, &inputs[..1], Some(256), true)
        .unwrap();
    assert_eq!(m256[0].len(), 256);
    let n256: f32 = m256[0].iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((n256 - 1.0).abs() < 1e-4);

    // Refuses media cleanly when mmproj is absent.
    let (e2, _) =
        rand_qweight(&ctx, &mut rng, GgmlType::Bf16, tcfg.hidden, tcfg.vocab, 0.05);
    let (p2, _) = rand_qweight(
        &ctx,
        &mut rng,
        GgmlType::Bf16,
        tcfg.hidden,
        tcfg.n_layer * tcfg.ple_dim,
        0.04,
    );
    let (pn2, _) = rand_f32(&ctx, &mut rng, tcfg.ple_dim, 0.8, 1.3);
    let (on2, _) = rand_f32(&ctx, &mut rng, tcfg.hidden, 0.8, 1.3);
    let (o2, _) =
        rand_qweight(&ctx, &mut rng, GgmlType::Q8_0, tcfg.hidden, tcfg.embd_out, 0.04);
    let text_only_model = EmbeddingGemma2Model::from_parts_mm(
        &ctx,
        tcfg,
        Some(tok),
        None,
        Vec::new(),
        e2,
        p2,
        pn2,
        on2,
        o2,
    )
    .unwrap();
    assert!(
        text_only_model
            .embed_multimodal(&ctx, &mut mm_sc, &inputs[..1], None, true)
            .is_err()
    );
}

#[test]
#[ignore = "requires local BF16/Q8_0 checkpoints and /tmp/eg2_mm_fixtures/refs_*.json"]
fn local_multimodal_parity_matches_llama_server() {
    use std::path::Path;

    use crate::embeddinggemma2::media::{
        VideoOptions, compute_gemma4a_log_mel, decode_audio_pcm16k, decode_video,
        preprocess_image_bytes,
    };

    let ctx = MetalContext::new().expect("MetalContext");
    let dir = Path::new("/tmp/eg2_mm_fixtures");
    let models = std::env::var("LILY_EG2_DIR").expect("LILY_EG2_DIR");
    let models = Path::new(&models);
    let png_bytes = std::fs::read(dir.join("768x768.png")).unwrap();
    let png_640_bytes = std::fs::read(dir.join("640x480.png")).unwrap();
    let jpg_bytes = std::fs::read(dir.join("640x480.jpg")).unwrap();
    let wav_bytes = std::fs::read(dir.join("3s.wav")).unwrap();
    let mp3_bytes = std::fs::read(dir.join("3s.mp3")).unwrap();
    let mp4_bytes = std::fs::read(dir.join("4s.mp4")).unwrap();

    for (tag, m_path, mm_path, ref_path) in [
        (
            "BF16",
            models.join("embeddinggemma-2-BF16.gguf"),
            models.join("mmproj-embeddinggemma-2-BF16.gguf"),
            dir.join("refs_bf16.json"),
        ),
        (
            "Q8_0",
            models.join("embeddinggemma-2-Q8_0.gguf"),
            models.join("mmproj-embeddinggemma-2-Q8_0.gguf"),
            dir.join("refs_q8_0.json"),
        ),
    ] {
        let refs: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&ref_path).unwrap()).unwrap();
        let model =
            EmbeddingGemma2Model::load_with_mmproj(&ctx, &m_path, Some(&mm_path))
                .unwrap();
        let mm = model.mmproj.as_ref().unwrap();
        let vcfg = mm.vision.as_ref().unwrap().cfg.clone();
        let acfg = mm.audio.as_ref().unwrap().cfg.clone();
        let limits = crate::embeddinggemma2::media::ImageLimits::default();

        // Match llama-server clip dyn_size default: [70, 1120] soft tokens per image.
        let png_in =
            preprocess_image_bytes(&png_bytes, &limits, &vcfg, 1120, Some(70)).unwrap();
        let png_640_in =
            preprocess_image_bytes(&png_640_bytes, &limits, &vcfg, 1120, Some(70))
                .unwrap();
        let jpg_in =
            preprocess_image_bytes(&jpg_bytes, &limits, &vcfg, 1120, Some(70)).unwrap();
        let wav_mel =
            compute_gemma4a_log_mel(&decode_audio_pcm16k(&wav_bytes).unwrap(), &acfg)
                .unwrap();
        let mp3_mel =
            compute_gemma4a_log_mel(&decode_audio_pcm16k(&mp3_bytes).unwrap(), &acfg)
                .unwrap();
        let vid_opts = VideoOptions {
            fps: 1.0,
            max_frames: 4,
            max_soft_tokens_per_frame: 1120,
            add_timestamps: true,
            include_audio: true,
            ..VideoOptions::default()
        };
        let vid_decoded =
            decode_video(&mp4_bytes, &vid_opts, &limits, &vcfg, Some(&acfg), Some(70))
                .unwrap();

        let cases: Vec<(&str, &str, f32, MultimodalInput)> = vec![
            (
                "text",
                "text",
                0.9999,
                MultimodalInput {
                    parts: vec![MultimodalPart::Text(
                        "A golden retriever running on a sunny beach".into(),
                    )],
                },
            ),
            (
                "png",
                "png",
                0.9999,
                MultimodalInput { parts: vec![MultimodalPart::Image(png_in.clone())] },
            ),
            (
                "png_640x480",
                "png_640x480",
                0.9999,
                MultimodalInput { parts: vec![MultimodalPart::Image(png_640_in)] },
            ),
            // zune-jpeg differs slightly from stb_image on IDCT/YCbCr rounding (~0.99983);
            // png_640x480 above verifies identical 640x480 -> 624x480 bicubic resize at >= 0.9999.
            (
                "jpg",
                "jpg",
                0.9995,
                MultimodalInput { parts: vec![MultimodalPart::Image(jpg_in)] },
            ),
            (
                "wav",
                "wav",
                0.9999,
                MultimodalInput { parts: vec![MultimodalPart::Audio(wav_mel.clone())] },
            ),
            (
                "mp3",
                "mp3",
                0.9999,
                MultimodalInput { parts: vec![MultimodalPart::Audio(mp3_mel)] },
            ),
            (
                "video_mp4",
                "video_frames_audio",
                0.9999,
                MultimodalInput {
                    parts: vec![MultimodalPart::Video {
                        decoded: vid_decoded,
                        add_timestamps: true,
                    }],
                },
            ),
            (
                "mixed",
                "mixed",
                0.9999,
                MultimodalInput {
                    parts: vec![
                        MultimodalPart::Text("Photo and sound clip: ".into()),
                        MultimodalPart::Image(png_in),
                        MultimodalPart::Text(" ".into()),
                        MultimodalPart::Audio(wav_mel),
                    ],
                },
            ),
        ];

        let mut mm_sc = MultimodalScratch::new(
            &ctx,
            &model.cfg,
            model.mmproj.as_ref(),
            crate::embeddinggemma2::model::MAX_PACK_TOKENS,
            8,
        )
        .unwrap();

        let mut failures = Vec::new();
        for (label, ref_key, min_cos, inp) in &cases {
            let (embs, pt) = model
                .embed_multimodal(
                    &ctx,
                    &mut mm_sc,
                    std::slice::from_ref(inp),
                    None,
                    true,
                )
                .unwrap();
            let entry = &refs[ref_key];
            let ref_pt = entry["prompt_tokens"].as_u64().unwrap() as usize;
            let ref_vec: Vec<f32> = entry["embedding"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            let cos: f32 = embs[0].iter().zip(&ref_vec).map(|(a, b)| a * b).sum();
            eprintln!("[{tag}] {label}: lily_pt={pt} ref_pt={ref_pt} cosine={cos:.6}");
            if pt != ref_pt || cos < *min_cos {
                failures
                    .push(format!("[{tag}] {label}: pt={pt}/{ref_pt} cos={cos:.6}"));
            }
        }
        assert!(failures.is_empty(), "parity failures: {failures:?}");
    }
}
