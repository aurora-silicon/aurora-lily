//! DSpark GGUF layouts: the lily layout and the llama.cpp mainline layout of the same
//! drafter parse to the same config, files that are neither (or that `load` would
//! refuse) are refused while `find_beside` chooses, `load` takes every file
//! `from_gguf` accepts, the load-time conversions of the mainline tensors (mask rows,
//! fusion rows) are exact, and the mainline draft head (`unembed(h) + markov_w2(z) +
//! b`) gives the logits of the unfolded head.

use std::sync::atomic::{AtomicUsize, Ordering};

use half::bf16;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::gguf::GgmlType;

enum Kv {
    U(u32),
    F(f32),
    B(bool),
    S(&'static str),
    Us(Vec<u32>),
    Bs(Vec<bool>),
}

/// One tensor of a synthetic file: name, ggml dims, F32 values (empty = zeros), and
/// whether it is stored as Q4_0 zeros (the draft layers' weights, to keep files small).
struct T {
    name: String,
    dims: Vec<u64>,
    data: Vec<f32>,
    q4: bool,
}

fn t(name: impl Into<String>, dims: &[u64]) -> T {
    T { name: name.into(), dims: dims.to_vec(), data: Vec::new(), q4: false }
}

fn t_data(name: impl Into<String>, data: Vec<f32>) -> T {
    T { name: name.into(), dims: vec![data.len() as u64], data, q4: false }
}

/// A weight matrix stored as Q4_0 zeros.
fn w(name: impl Into<String>, dims: &[u64]) -> T {
    T { q4: true, ..t(name, dims) }
}

/// The same tensors with every weight stored as F32 (a larger file, as a BF16 drafter
/// is larger than a Q8_0 one).
fn wide(tensors: Vec<T>) -> Vec<T> {
    tensors.into_iter().map(|x| T { q4: false, ..x }).collect()
}

/// A GGUF v3 file with `kv` metadata and F32 or Q4_0 tensors.
fn gguf(kv: &[(&str, Kv)], tensors: &[T]) -> Vec<u8> {
    let mut f = Vec::from(&b"GGUF"[..]);
    f.extend(3u32.to_le_bytes());
    f.extend((tensors.len() as u64).to_le_bytes());
    f.extend((kv.len() as u64).to_le_bytes());
    let s = |f: &mut Vec<u8>, v: &str| {
        f.extend((v.len() as u64).to_le_bytes());
        f.extend(v.as_bytes());
    };
    for (k, v) in kv {
        s(&mut f, k);
        match v {
            Kv::U(x) => {
                f.extend(4u32.to_le_bytes());
                f.extend(x.to_le_bytes());
            }
            Kv::F(x) => {
                f.extend(6u32.to_le_bytes());
                f.extend(x.to_le_bytes());
            }
            Kv::B(x) => {
                f.extend(7u32.to_le_bytes());
                f.push(u8::from(*x));
            }
            Kv::S(x) => {
                f.extend(8u32.to_le_bytes());
                s(&mut f, x);
            }
            Kv::Us(xs) => {
                f.extend(9u32.to_le_bytes());
                f.extend(4u32.to_le_bytes());
                f.extend((xs.len() as u64).to_le_bytes());
                for x in xs {
                    f.extend(x.to_le_bytes());
                }
            }
            Kv::Bs(xs) => {
                f.extend(9u32.to_le_bytes());
                f.extend(7u32.to_le_bytes());
                f.extend((xs.len() as u64).to_le_bytes());
                for x in xs {
                    f.push(u8::from(*x));
                }
            }
        }
    }
    let mut offsets = Vec::new();
    let mut offset = 0u64;
    for tensor in tensors {
        s(&mut f, &tensor.name);
        f.extend((tensor.dims.len() as u32).to_le_bytes());
        for d in &tensor.dims {
            f.extend(d.to_le_bytes());
        }
        let n = tensor.dims.iter().product::<u64>();
        let bytes = if tensor.q4 {
            assert!(tensor.data.is_empty() && tensor.dims[0].is_multiple_of(32));
            f.extend(2u32.to_le_bytes()); // Q4_0: 18 bytes a block of 32
            n / 32 * 18
        } else {
            f.extend(0u32.to_le_bytes()); // F32
            n * 4
        };
        f.extend(offset.to_le_bytes());
        offsets.push(offset);
        offset = (offset + bytes).next_multiple_of(32);
    }
    f.resize(f.len().next_multiple_of(32), 0);
    let data_start = f.len();
    f.resize(data_start + offset as usize, 0);
    for (tensor, off) in tensors.iter().zip(offsets) {
        let at = data_start + off as usize;
        for (i, v) in tensor.data.iter().enumerate() {
            f[at + 4 * i..at + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    f
}

// The published drafter's shapes, with 2 query heads over 1 K/V head, an MLP width of
// 64, a small Markov rank and vocabulary so the synthetic files stay small: hidden
// 2304, 3 layers, 4 target layers, rank 8, vocabulary 1002 of 1024 padded rows.
const H: u64 = 2304;
const HEAD_DIM: u64 = 128;
const N_HEAD: u64 = 2;
const N_HEAD_KV: u64 = 1;
const FF: u64 = 64;
const RANK: u64 = 8;
const N_LAYER: usize = 3;
const NT: usize = 4;
const VOCAB: u64 = 1002;
const VOCAB_PADDED: u64 = 1024;

/// The published drafter's metadata; `window` as stored in the file, `None` leaves the
/// key out.
fn dflash_kv(
    window: Option<u32>,
    extra: Vec<(&'static str, Kv)>,
) -> Vec<(&'static str, Kv)> {
    let mut kv = vec![
        ("general.architecture", Kv::S("dflash")),
        ("dflash.block_count", Kv::U(N_LAYER as u32)),
        ("dflash.embedding_length", Kv::U(H as u32)),
        ("dflash.feed_forward_length", Kv::U(FF as u32)),
        ("dflash.attention.head_count", Kv::U(N_HEAD as u32)),
        ("dflash.attention.head_count_kv", Kv::U(N_HEAD_KV as u32)),
        ("dflash.attention.key_length", Kv::U(HEAD_DIM as u32)),
        ("dflash.rope.freq_base", Kv::F(1_000_000.0)),
        ("dflash.attention.layer_norm_rms_epsilon", Kv::F(1e-6)),
        ("dflash.block_size", Kv::U(8)),
        ("dflash.attention.sliding_window_pattern", Kv::Bs(vec![true, false, true])),
        ("dflash.target_layers", Kv::Us(vec![5, 23, 41, 48])),
        ("dflash.final_logit_softcapping", Kv::F(30.0)),
    ];
    if let Some(w) = window {
        kv.push(("dflash.attention.sliding_window", Kv::U(w)));
    }
    kv.extend(extra);
    kv
}

/// The tensors both layouts share: the draft layers (`ctx_norm` is the layout's name
/// of the context norm), the final norm and the Markov head's input side.
fn common_tensors(ctx_norm: &str) -> Vec<T> {
    let (q, kv) = (N_HEAD * HEAD_DIM, N_HEAD_KV * HEAD_DIM);
    let mut v = vec![
        t("markov_w1.weight", &[RANK, VOCAB_PADDED]),
        t("joint_proj.weight", &[2 * RANK + 2 * H, 3 * RANK]),
        t("joint_proj.bias", &[3 * RANK]),
        t("output_norm.weight", &[H]),
    ];
    for il in 0..N_LAYER {
        let n = |s: &str| format!("blk.{il}.{s}");
        v.extend([
            t(n("attn_norm.weight"), &[H]),
            t(n("ffn_norm.weight"), &[H]),
            t(n(ctx_norm), &[H]),
            t(n("attn_q_norm.weight"), &[HEAD_DIM]),
            t(n("attn_k_norm.weight"), &[HEAD_DIM]),
            t(n("attn_k_ctx_norm.weight"), &[HEAD_DIM]),
            w(n("attn_q.weight"), &[H, q]),
            w(n("attn_k.weight"), &[H, kv]),
            w(n("attn_v.weight"), &[H, kv]),
            w(n("attn_output.weight"), &[q, H]),
            w(n("attn_k_ctx.weight"), &[H, kv]),
            w(n("attn_v_ctx.weight"), &[H, kv]),
            w(n("ffn_gate.weight"), &[H, FF]),
            w(n("ffn_up.weight"), &[H, FF]),
            w(n("ffn_down.weight"), &[FF, H]),
        ]);
    }
    v
}

fn lily_tensors() -> Vec<T> {
    let mut v = common_tensors("dflare_norm.weight");
    v.push(t("mask_embd.weight", &[H]));
    v.push(t("dspark_norm.weight", &[H]));
    v.push(t("dspark_hidden_out.weight", &[RANK, H]));
    v.push(t("dspark_hidden_out.bias", &[H]));
    v.push(t("dspark_fuse.weight", &[NT as u64, N_LAYER as u64 + 1]));
    v
}

/// The mainline layout with `markov_w2` of `w2_rows` rows.
fn mainline_tensors(w2_rows: u64) -> Vec<T> {
    let mut v = common_tensors("ctx_norm.weight");
    v.push(t("mask_embd.weight", &[H, 7]));
    v.push(t("markov_ctx_norm.weight", &[H]));
    v.push(t("markov_w2.weight", &[RANK, w2_rows]));
    v.push(t("markov_w2.bias", &[w2_rows]));
    for row in 0..=N_LAYER {
        v.push(t_data(mix_name(row, N_LAYER), vec![0.25; NT]));
    }
    v
}

/// A folder of its own under the temporary directory for each call.
fn temp_dir(tag: &str) -> PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir()
        .join(format!("lily-dspark-{tag}-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    dir
}

fn target() -> Config {
    let json = serde_json::json!({
        "model_type": "inkling2_loop",
        "num_hidden_layers": 24,
        "hidden_size": H,
        "vocab_size": VOCAB_PADDED,
        "unpadded_vocab_size": VOCAB,
        "eos_token_id": 1000,
        "pad_token_id": 999,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "n_routed_experts": 128,
        "num_experts_per_tok": 8,
        "intermediate_size": 1152,
        "loop_config": {
            "core_start": 6,
            "core_end": 18,
            "num_passes": 3,
            "gate_rank": 64,
            "is_varloop": false
        }
    });
    let dir = temp_dir("target");
    std::fs::write(dir.join("config.json"), json.to_string()).expect("write");
    let cfg = Config::from_hf_dir(&dir).expect("target config");
    let _ = std::fs::remove_dir_all(&dir);
    cfg
}

/// Parses a synthetic file: `(layout, config)`.
fn parse(
    tag: &str,
    kv: &[(&str, Kv)],
    tensors: &[T],
) -> Result<(GgufLayout, DsparkConfig)> {
    let dir = temp_dir(tag);
    let p = dir.join("dspark.gguf");
    std::fs::write(&p, gguf(kv, tensors)).expect("write");
    let r = Gguf::open(&p).and_then(|g| {
        let layout = GgufLayout::detect(&g)?;
        Ok((layout, DsparkConfig::from_gguf(&g, &target())?))
    });
    let _ = std::fs::remove_dir_all(&dir);
    r
}

fn mainline_kv(window: Option<u32>) -> Vec<(&'static str, Kv)> {
    dflash_kv(window, vec![("dflash.has_markov_context", Kv::B(true))])
}

#[test]
fn both_layouts_parse_to_the_same_config() {
    let (lily_layout, lily) =
        parse("lily", &dflash_kv(Some(1024), vec![]), &lily_tensors()).unwrap();
    let (main_layout, main) =
        parse("mainline", &mainline_kv(Some(1025)), &mainline_tensors(VOCAB)).unwrap();
    assert_eq!(lily_layout, GgufLayout::Lily);
    assert_eq!(main_layout, GgufLayout::Mainline);
    // The mainline converter writes `window + 1`; lily's window is the same 1024.
    assert_eq!(lily.window, 1024);
    assert_eq!(lily.markov_rank, RANK as usize);
    assert_eq!(format!("{lily:?}"), format!("{main:?}"));

    // Without `has_markov_context` the mainline file counts as having it.
    let (_, no_key) =
        parse("nokey", &dflash_kv(Some(1025), vec![]), &mainline_tensors(VOCAB))
            .unwrap();
    assert_eq!(format!("{no_key:?}"), format!("{lily:?}"));
}

#[test]
fn a_missing_window_is_lily_default_in_both_layouts() {
    let (_, lily) =
        parse("lily-nowin", &dflash_kv(None, vec![]), &lily_tensors()).unwrap();
    let (_, main) =
        parse("main-nowin", &mainline_kv(None), &mainline_tensors(VOCAB)).unwrap();
    assert_eq!(lily.window, 1024);
    assert_eq!(main.window, 1024);
}

#[test]
fn files_without_a_usable_markov_head_are_refused() {
    let no_ctx = parse(
        "noctx",
        &dflash_kv(Some(1025), vec![("dflash.has_markov_context", Kv::B(false))]),
        &mainline_tensors(VOCAB),
    );
    let msg = format!("{:#}", no_ctx.expect_err("has_markov_context = false"));
    assert!(msg.contains("has_markov_context"), "{msg}");

    let neither = parse(
        "neither",
        &dflash_kv(Some(1024), vec![]),
        &[t("markov_w1.weight", &[RANK, VOCAB_PADDED])],
    );
    let msg = format!("{:#}", neither.expect_err("no Markov output tensor"));
    assert!(msg.contains("dspark_hidden_out") && msg.contains("markov_w2"), "{msg}");
}

/// What `load` would refuse is refused by `from_gguf`, so `find_beside` skips the file.
#[test]
fn files_load_would_refuse_are_refused_while_choosing() {
    let refused = |tag: &str, edit: &dyn Fn(&mut Vec<T>), want: &str| {
        let mut tensors = mainline_tensors(VOCAB);
        edit(&mut tensors);
        let r = parse(tag, &mainline_kv(Some(1025)), &tensors);
        let msg = format!("{:#}", r.expect_err(tag));
        assert!(msg.contains(want), "{tag}: {msg}");
    };
    let set = |name: &'static str, dims: &'static [u64]| {
        move |v: &mut Vec<T>| {
            let x = v.iter_mut().find(|x| x.name == name).expect(name);
            x.dims = dims.to_vec();
        }
    };
    // A reduced draft vocabulary (`d2t`) is smaller than the full file and would be
    // chosen first.
    refused("d2t", &set("markov_w2.weight", &[RANK, 500]), "reduced draft vocabulary");
    refused("w2bias", &set("markov_w2.bias", &[500]), "markov_w2.bias");
    refused("w1short", &set("markov_w1.weight", &[RANK, 900]), "markov_w1");
    refused("joint", &set("joint_proj.weight", &[2 * H, 3 * RANK]), "joint_proj");
    refused("mask", &set("mask_embd.weight", &[H - 1]), "mask_embd");
    refused(
        "nomix",
        &|v: &mut Vec<T>| v.retain(|x| x.name != "markov_ctx_mix.weight"),
        "markov_ctx_mix",
    );
    refused(
        "rawmix",
        &|v: &mut Vec<T>| {
            let x = v.iter_mut().find(|x| x.name == "blk.1.ctx_mix.weight").unwrap();
            x.data = vec![0.9, -0.2, 1.4, 0.0];
        },
        "blk.1.ctx_mix",
    );
    refused(
        "masks",
        &|v: &mut Vec<T>| {
            let x = v.iter_mut().find(|x| x.name == "mask_embd.weight").unwrap();
            x.data = vec![0.0; (7 * H) as usize];
            x.data[(3 * H + 5) as usize] = 1.0;
        },
        "mask_embd",
    );
    refused(
        "nonorm",
        &|v: &mut Vec<T>| v.retain(|x| x.name != "blk.2.ctx_norm.weight"),
        "blk.2.ctx_norm",
    );
}

/// Every tensor `load` reads is checked while choosing: without any one of them (but
/// the optional `markov_w2.bias`), `from_gguf` refuses the file and names the tensor.
/// With `files_from_gguf_accepts_load` (`load` takes the complete files) this covers
/// every tensor `load` needs.
#[test]
fn every_tensor_load_reads_is_checked_while_choosing() {
    let layouts: [(&str, Vec<(&str, Kv)>, fn() -> Vec<T>); 2] = [
        ("lily", dflash_kv(Some(1024), vec![]), lily_tensors),
        ("mainline", mainline_kv(Some(1025)), || mainline_tensors(VOCAB)),
    ];
    for (tag, kv, tensors) in &layouts {
        parse(tag, kv, &tensors()).expect(tag);
        for name in tensors().iter().map(|x| x.name.clone()) {
            if name == "markov_w2.bias" {
                continue;
            }
            let mut without = tensors();
            without.retain(|x| x.name != name);
            let msg = format!("{:#}", parse(tag, kv, &without).expect_err(&name));
            assert!(msg.contains(&name), "{tag} without {name}: {msg}");
        }
    }
    // Wrong shapes of the draft layers' tensors.
    let refused = |name: &str, dims: &[u64]| {
        let mut tensors = mainline_tensors(VOCAB);
        let x = tensors.iter_mut().find(|x| x.name == name).expect(name);
        x.dims = dims.to_vec();
        let r = parse("shape", &mainline_kv(Some(1025)), &tensors);
        let msg = format!("{:#}", r.expect_err(name));
        assert!(msg.contains(name), "{name}: {msg}");
    };
    let q = N_HEAD * HEAD_DIM;
    refused("blk.1.attn_q.weight", &[q, H]);
    refused("blk.0.attn_k_ctx.weight", &[H, q]);
    refused("blk.2.attn_output.weight", &[H, q]);
    refused("blk.0.ffn_down.weight", &[H, FF]);
    refused("blk.1.ffn_gate.weight", &[H, 2 * FF]);
    refused("blk.2.attn_k_norm.weight", &[H]);
    refused("blk.0.ffn_norm.weight", &[HEAD_DIM]);
    refused("output_norm.weight", &[H, 2]);
}

/// The review case: a smaller file `load` would refuse (here without `output_norm` or
/// with a reduced vocabulary) must not displace a working, larger drafter.
#[test]
fn find_beside_skips_a_refused_drafter_for_the_next() {
    let dir = temp_dir("beside");
    let model = dir.join("Inkling-2-Mini-UD-Q2_K_XL.gguf");
    let model_kv = [("general.architecture", Kv::S("inkling2"))];
    std::fs::write(&model, gguf(&model_kv, &[t("token_embd.weight", &[H, 4])]))
        .expect("write");
    let kv = mainline_kv(Some(1025));
    let d2t = gguf(&kv, &mainline_tensors(500));
    let mut no_out = mainline_tensors(VOCAB);
    no_out.retain(|x| x.name != "output_norm.weight");
    let no_out = gguf(&kv, &no_out);
    // The working drafter is the old layout with F32 weights, the largest file.
    let good_bytes = gguf(&dflash_kv(Some(1024), vec![]), &wide(lily_tensors()));
    assert!(d2t.len() < good_bytes.len() && no_out.len() < good_bytes.len());
    std::fs::write(dir.join("dspark-d2t.gguf"), d2t).expect("write");
    std::fs::write(dir.join("dspark-Inkling-2-Mini-Q8_0.gguf"), no_out).expect("write");
    std::fs::create_dir_all(dir.join("dspark")).expect("mkdir");
    let good = dir.join("dspark").join("dspark-Inkling-2-Mini-BF16.gguf");
    std::fs::write(&good, good_bytes).expect("write");
    let found = find_beside(&model, &target());
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(found.unwrap(), Some(good));
}

/// `load` takes the complete files of both layouts (and a mainline file without the
/// optional `markov_w2.bias`), so it needs no tensor the synthetic files lack.
#[test]
fn files_from_gguf_accepts_load() {
    let ctx = MetalContext::new().expect("GPU context");
    let mut no_bias = mainline_tensors(VOCAB);
    no_bias.retain(|x| x.name != "markov_w2.bias");
    let files = [
        ("lily", dflash_kv(Some(1024), vec![]), lily_tensors(), false),
        ("mainline", mainline_kv(Some(1025)), mainline_tensors(VOCAB), true),
        ("nobias", mainline_kv(Some(1025)), no_bias, true),
    ];
    for (tag, kv, tensors, vocab_head) in files {
        let dir = temp_dir(tag);
        let p = dir.join("dspark.gguf");
        std::fs::write(&p, gguf(&kv, &tensors)).expect("write");
        let r = Inkling2Dspark::load(&ctx, &p, &target());
        let _ = std::fs::remove_dir_all(&dir);
        let d = r.unwrap_or_else(|e| panic!("{tag}: {e:#}"));
        assert_eq!(d.layers.len(), N_LAYER, "{tag}");
        assert_eq!(
            matches!(d.markov_out, MarkovOut::Vocab { .. }),
            vocab_head,
            "{tag}"
        );
    }
}

#[test]
fn a_bare_model_file_name_searches_the_working_folder() {
    let [a, b] = beside_dirs(Path::new("model.gguf")).unwrap();
    assert_eq!((a.as_path(), b.as_path()), (Path::new("."), Path::new("./dspark")));
    let [a, b] = beside_dirs(Path::new("/m/model.gguf")).unwrap();
    assert_eq!((a.as_path(), b.as_path()), (Path::new("/m"), Path::new("/m/dspark")));
}

#[test]
fn mask_rows_collapse_only_when_identical() {
    let h = 4;
    let row = vec![0.5f32, -1.0, 2.0, 0.25];
    assert_eq!(single_mask_row(row.clone(), h).unwrap(), row);
    let repeated: Vec<f32> = row.iter().copied().cycle().take(7 * h).collect();
    assert_eq!(single_mask_row(repeated.clone(), h).unwrap(), row);
    let mut differs = repeated;
    differs[5 * h + 2] = 2.5;
    assert!(single_mask_row(differs, h).is_err());
    assert!(single_mask_row(vec![0.0; 6], h).is_err());
    assert!(single_mask_row(Vec::new(), h).is_err());
}

#[test]
fn mainline_mix_rows_match_lily_softmax() {
    let nt = 4;
    let raw = [
        -0.2f32, 0.0001, 1.8, -0.06, 0.69, 0.29, 0.74, -0.5, -0.03, -1.14, 0.44, 0.93,
        0.86, -1.73, 2.17, -0.89,
    ];
    let lily = softmax_rows(&raw, nt);
    for (r, row) in raw.chunks(nt).enumerate() {
        // The converter's softmax, as stored in the mainline file (F32).
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let e: Vec<f64> = row.iter().map(|&v| (v as f64 - mx).exp()).collect();
        let sum: f64 = e.iter().sum();
        let stored: Vec<f32> = e.iter().map(|v| (v / sum) as f32).collect();
        check_mix_row("ctx_mix", &stored, nt).unwrap();
        for (a, b) in stored.iter().zip(&lily[r * nt..(r + 1) * nt]) {
            assert!((a - b).abs() <= 1e-6, "row {r}: {a} vs {b}");
        }
        // Raw logits are not a softmaxed row.
        assert!(check_mix_row("ctx_mix", row, nt).is_err());
    }
    assert!(check_mix_row("ctx_mix", &[0.5, 0.5], nt).is_err());
}

fn bf16_round(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| bf16::from_f32(x).to_f32()).collect()
}

fn bf16_qw(ctx: &MetalContext, data: &[f32], rows: usize, cols: usize) -> QWeight {
    let bits: Vec<u16> = data.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
    let t = Tensor::from_bytes(
        ctx,
        bytemuck::cast_slice(&bits),
        &[rows, cols],
        DType::BF16,
    )
    .unwrap();
    QWeight::new(t, GgmlType::Bf16, cols, rows).unwrap()
}

/// `vocab_head` (the mainline draft head) against the lily layout's unfolded head on
/// the same weights: `unembed(h) + (unembed @ hidden_out)(z) + unembed @ b` against
/// `unembed(h + hidden_out(z) + b)`, through the in-place `add3` and the argmax.
#[test]
fn vocab_head_matches_the_unfolded_head() {
    let ctx = MetalContext::new().expect("GPU context");
    let mut rng = StdRng::seed_from_u64(0xd5ba);
    let (h, rank, vocab, padded) = (256usize, 64usize, 1002usize, 1024usize);
    let mut f32s = |n: usize, a: f32| -> Vec<f32> {
        (0..n).map(|_| rng.gen_range(-a..a)).collect()
    };
    let unembed = bf16_round(&f32s(padded * h, 0.05)); // [padded, h], as stored (BF16)
    let hidden_out = f32s(h * rank, 0.1); // [h, rank]
    let hidden_b = f32s(h, 0.1);
    let x = f32s(h, 1.0);
    let z = f32s(rank, 1.0);

    // The converter's fold in f64, stored as BF16 (weight) and F32 (bias).
    let mut w2 = vec![0.0f32; vocab * rank];
    let mut c = vec![0.0f32; vocab];
    for v in 0..vocab {
        let u = &unembed[v * h..(v + 1) * h];
        for r in 0..rank {
            w2[v * rank + r] = (0..h)
                .map(|i| u[i] as f64 * hidden_out[i * rank + r] as f64)
                .sum::<f64>() as f32;
        }
        c[v] = (0..h).map(|i| u[i] as f64 * hidden_b[i] as f64).sum::<f64>() as f32;
    }
    // A clear winner so the argmax does not hinge on rounding.
    let winner = 777;
    c[winner] += 4.0;
    let w2 = bf16_round(&w2);

    // CPU: the folded sum (what the GPU computes) and the unfolded head.
    let dot = |a: &[f32], b: &[f32]| {
        a.iter().zip(b).map(|(p, q)| *p as f64 * *q as f64).sum::<f64>()
    };
    let combined: Vec<f32> = (0..h)
        .map(|i| {
            x[i] + dot(&hidden_out[i * rank..(i + 1) * rank], &z) as f32 + hidden_b[i]
        })
        .collect();
    let folded: Vec<f64> = (0..vocab)
        .map(|v| {
            dot(&unembed[v * h..(v + 1) * h], &x)
                + dot(&w2[v * rank..(v + 1) * rank], &z)
                + c[v] as f64
        })
        .collect();
    let unfolded: Vec<f64> = (0..vocab)
        .map(|v| {
            dot(&unembed[v * h..(v + 1) * h], &combined)
                + if v == winner { 4.0 } else { 0.0 }
        })
        .collect();
    for v in 0..vocab {
        // Only the BF16 storage of `markov_w2` separates the two.
        assert!(
            (folded[v] - unfolded[v]).abs() < 2e-2,
            "{v}: {} vs {}",
            folded[v],
            unfolded[v]
        );
    }

    let unembed_w = bf16_qw(&ctx, &unembed, padded, h);
    let w2_w = bf16_qw(&ctx, &w2, vocab, rank);
    let b = Tensor::from_f32(&ctx, &c, &[vocab]).unwrap();
    let tx = Tensor::from_f32(&ctx, &x, &[h]).unwrap();
    let tz = Tensor::from_f32(&ctx, &z, &[rank]).unwrap();
    let markov = Tensor::zeros(&ctx, &[vocab], DType::F32).unwrap();
    let logits_raw = Tensor::zeros(&ctx, &[padded], DType::F32).unwrap();
    let sampler = SamplerScratch::new(&ctx, vocab).unwrap();
    let out_tok = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();
    let pass = ctx.begin().unwrap();
    Inkling2Dspark::vocab_head(
        &ctx,
        &pass,
        &unembed_w,
        &tx,
        &w2_w,
        &b,
        &tz,
        &markov,
        &logits_raw,
        vocab,
        &sampler,
        &out_tok,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    let got = logits_raw.to_f32().unwrap();
    for v in 0..vocab {
        assert!(
            (got[v] as f64 - folded[v]).abs() < 1e-2,
            "{v}: {} vs {}",
            got[v],
            folded[v]
        );
    }
    let argmax =
        |l: &[f64]| (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap();
    assert_eq!(argmax(&unfolded), winner);
    assert_eq!(out_tok.to_u32().unwrap()[0] as usize, winner);
}
