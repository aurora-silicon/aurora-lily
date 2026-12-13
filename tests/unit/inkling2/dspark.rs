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
    let (mut f, offsets, data_len) = gguf_header(kv, tensors);
    let data_start = f.len();
    f.resize(data_start + data_len as usize, 0);
    for (tensor, off) in tensors.iter().zip(offsets) {
        let at = data_start + off as usize;
        for (i, v) in tensor.data.iter().enumerate() {
            f[at + 4 * i..at + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    f
}

/// The same file written sparse: the header and the tensors with values, the rest a
/// hole (`set_len`), so files with the published drafter's shapes cost no memory.
fn write_sparse(path: &Path, kv: &[(&str, Kv)], tensors: &[T]) {
    use std::io::{Seek, SeekFrom, Write};
    let (header, offsets, data_len) = gguf_header(kv, tensors);
    let mut f = std::fs::File::create(path).expect("create");
    f.write_all(&header).expect("write");
    for (tensor, off) in tensors.iter().zip(offsets) {
        if !tensor.data.is_empty() {
            let bytes: Vec<u8> =
                tensor.data.iter().flat_map(|v| v.to_le_bytes()).collect();
            f.seek(SeekFrom::Start(header.len() as u64 + off)).expect("seek");
            f.write_all(&bytes).expect("write");
        }
    }
    f.set_len(header.len() as u64 + data_len).expect("set_len");
}

/// The header up to the data (padded to 32 bytes), each tensor's data offset, and the
/// data's length.
fn gguf_header(kv: &[(&str, Kv)], tensors: &[T]) -> (Vec<u8>, Vec<u64>, u64) {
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
    (f, offsets, offset)
}

/// A drafter's shapes: hidden, head count, K/V heads, MLP width, Markov rank, and the
/// target's vocabulary (unpadded, padded). Head size 128, 3 layers, 4 target layers.
struct Shape {
    h: u64,
    n_head: u64,
    n_head_kv: u64,
    ff: u64,
    rank: u64,
    vocab: u64,
    padded: u64,
}

/// The shapes of the synthetic files: small, with every width different (hidden 320,
/// q 512, k/v 256, head 128, MLP 64) so a check that mixes two of them fails.
const SMALL: Shape = Shape {
    h: 320,
    n_head: 4,
    n_head_kv: 2,
    ff: 64,
    rank: 8,
    vocab: 1002,
    padded: 1024,
};
/// `unsloth/Inkling-2-Mini-GGUF`'s drafter and target (`published_shapes_pass`).
const PUBLISHED: Shape = Shape {
    h: 2304,
    n_head: 24,
    n_head_kv: 8,
    ff: 9216,
    rank: 256,
    vocab: 200058,
    padded: 201024,
};
const H: u64 = SMALL.h;
const HEAD_DIM: u64 = 128;
const RANK: u64 = SMALL.rank;
const N_LAYER: usize = 3;
const NT: usize = 4;
const VOCAB: u64 = SMALL.vocab;
const VOCAB_PADDED: u64 = SMALL.padded;

/// The published drafter's metadata with the small shapes; `window` as stored in the
/// file, `None` leaves the key out.
fn dflash_kv(
    window: Option<u32>,
    extra: Vec<(&'static str, Kv)>,
) -> Vec<(&'static str, Kv)> {
    dflash_kv_of(&SMALL, window, extra)
}

fn dflash_kv_of(
    d: &Shape,
    window: Option<u32>,
    extra: Vec<(&'static str, Kv)>,
) -> Vec<(&'static str, Kv)> {
    let mut kv = vec![
        ("general.architecture", Kv::S("dflash")),
        ("dflash.block_count", Kv::U(N_LAYER as u32)),
        ("dflash.embedding_length", Kv::U(d.h as u32)),
        ("dflash.feed_forward_length", Kv::U(d.ff as u32)),
        ("dflash.attention.head_count", Kv::U(d.n_head as u32)),
        ("dflash.attention.head_count_kv", Kv::U(d.n_head_kv as u32)),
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
fn common_tensors(d: &Shape, ctx_norm: &str, w1_rows: u64) -> Vec<T> {
    let (h, ff, r) = (d.h, d.ff, d.rank);
    let (q, kv) = (d.n_head * HEAD_DIM, d.n_head_kv * HEAD_DIM);
    let mut v = vec![
        t("markov_w1.weight", &[r, w1_rows]),
        t("joint_proj.weight", &[2 * r + 2 * h, 3 * r]),
        t("joint_proj.bias", &[3 * r]),
        t("output_norm.weight", &[h]),
    ];
    for il in 0..N_LAYER {
        let n = |s: &str| format!("blk.{il}.{s}");
        v.extend([
            t(n("attn_norm.weight"), &[h]),
            t(n("ffn_norm.weight"), &[h]),
            t(n(ctx_norm), &[h]),
            t(n("attn_q_norm.weight"), &[HEAD_DIM]),
            t(n("attn_k_norm.weight"), &[HEAD_DIM]),
            t(n("attn_k_ctx_norm.weight"), &[HEAD_DIM]),
            w(n("attn_q.weight"), &[h, q]),
            w(n("attn_k.weight"), &[h, kv]),
            w(n("attn_v.weight"), &[h, kv]),
            w(n("attn_output.weight"), &[q, h]),
            w(n("attn_k_ctx.weight"), &[h, kv]),
            w(n("attn_v_ctx.weight"), &[h, kv]),
            w(n("ffn_gate.weight"), &[h, ff]),
            w(n("ffn_up.weight"), &[h, ff]),
            w(n("ffn_down.weight"), &[ff, h]),
        ]);
    }
    v
}

fn lily_tensors() -> Vec<T> {
    lily_tensors_of(&SMALL)
}

/// The lily layout: `markov_w1` over the padded vocabulary, as published.
fn lily_tensors_of(d: &Shape) -> Vec<T> {
    let (h, r) = (d.h, d.rank);
    let mut v = common_tensors(d, "dflare_norm.weight", d.padded);
    v.push(t("mask_embd.weight", &[h]));
    v.push(t("dspark_norm.weight", &[h]));
    v.push(t("dspark_hidden_out.weight", &[r, h]));
    v.push(t("dspark_hidden_out.bias", &[h]));
    v.push(t("dspark_fuse.weight", &[NT as u64, N_LAYER as u64 + 1]));
    v
}

/// The mainline layout with `markov_w2` of `w2_rows` rows.
fn mainline_tensors(w2_rows: u64) -> Vec<T> {
    mainline_tensors_of(&SMALL, w2_rows)
}

/// The mainline layout: `markov_w1` over the unpadded vocabulary, as published.
fn mainline_tensors_of(d: &Shape, w2_rows: u64) -> Vec<T> {
    let (h, r) = (d.h, d.rank);
    let mut v = common_tensors(d, "ctx_norm.weight", d.vocab);
    v.push(t("mask_embd.weight", &[h, 7]));
    v.push(t("markov_ctx_norm.weight", &[h]));
    v.push(t("markov_w2.weight", &[r, w2_rows]));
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
    target_of(&SMALL)
}

fn target_of(d: &Shape) -> Config {
    let json = serde_json::json!({
        "model_type": "inkling2_loop",
        "num_hidden_layers": 24,
        "hidden_size": d.h,
        "vocab_size": d.padded,
        "unpadded_vocab_size": d.vocab,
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

/// A layout's tag, metadata and tensors.
type Layout = (&'static str, Vec<(&'static str, Kv)>, fn() -> Vec<T>);

/// Every tensor `load` reads is checked while choosing: without any one of them (but
/// the optional `markov_w2.bias`), `from_gguf` refuses the file and names the tensor.
/// With `load_takes_every_file_from_gguf_accepts` (the complete files load) this covers
/// every tensor `load` needs.
#[test]
fn every_tensor_load_reads_is_checked_while_choosing() {
    let layouts: [Layout; 2] = [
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
    // Wrong shapes: every draft-layer weight transposed (its two widths differ, as
    // every width of the small shapes does), every layer norm with the other norm
    // length, in both layouts.
    for (tag, kv, tensors) in &layouts {
        for (i, x) in tensors().iter().enumerate() {
            let dims: Vec<u64> = match x.dims[..] {
                [a, b] if x.q4 => vec![b, a],
                [n] if x.name.starts_with("blk.") => {
                    vec![if n == HEAD_DIM { H } else { HEAD_DIM }]
                }
                _ => continue,
            };
            let mut wrong = tensors();
            wrong[i].dims = dims;
            let r = parse(tag, kv, &wrong);
            let msg = format!("{:#}", r.expect_err(&x.name));
            assert!(msg.contains(&x.name), "{tag} {}: {msg}", x.name);
        }
    }
    let mut tensors = mainline_tensors(VOCAB);
    tensors.iter_mut().find(|x| x.name == "output_norm.weight").unwrap().dims =
        vec![H, 2];
    let r = parse("outnorm", &mainline_kv(Some(1025)), &tensors);
    assert!(format!("{:#}", r.unwrap_err()).contains("output_norm.weight"));
}

/// The checks take the published drafter's shapes (hidden 2304, 24 heads over 8 K/V
/// heads, head 128, MLP 9216, rank 256, vocabulary 200058 of 201024) in both layouts,
/// and still refuse a transposed weight. The files are sparse: `from_gguf` reads only
/// the mask and fusion rows.
#[test]
fn published_shapes_pass_the_checks() {
    let target = target_of(&PUBLISHED);
    let check = |tag: &str, kv: &[(&str, Kv)], tensors: &[T]| {
        let dir = temp_dir(tag);
        let p = dir.join("dspark.gguf");
        write_sparse(&p, kv, tensors);
        let r = Gguf::open(&p).and_then(|g| DsparkConfig::from_gguf(&g, &target));
        let _ = std::fs::remove_dir_all(&dir);
        r
    };
    let lily_kv = dflash_kv_of(&PUBLISHED, Some(1024), vec![]);
    let main_kv = dflash_kv_of(
        &PUBLISHED,
        Some(1025),
        vec![("dflash.has_markov_context", Kv::B(true))],
    );
    let lily = check("pub-lily", &lily_kv, &lily_tensors_of(&PUBLISHED)).unwrap();
    let main =
        check("pub-main", &main_kv, &mainline_tensors_of(&PUBLISHED, PUBLISHED.vocab))
            .unwrap();
    assert_eq!(format!("{lily:?}"), format!("{main:?}"));
    assert_eq!(
        (lily.n_head, lily.n_head_kv, lily.ff, lily.markov_rank),
        (24, 8, 9216, 256)
    );

    let mut wrong = mainline_tensors_of(&PUBLISHED, PUBLISHED.vocab);
    let x = wrong.iter_mut().find(|x| x.name == "blk.1.attn_k_ctx.weight").unwrap();
    x.dims.reverse();
    let msg = format!("{:#}", check("pub-wrong", &main_kv, &wrong).unwrap_err());
    assert!(msg.contains("blk.1.attn_k_ctx.weight"), "{msg}");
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
fn load_takes_every_file_from_gguf_accepts() {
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
        let mut d = r.unwrap_or_else(|e| panic!("{tag}: {e:#}"));
        assert_eq!(d.layers.len(), N_LAYER, "{tag}");
        assert_eq!(
            matches!(d.markov_out, MarkovOut::Vocab { .. }),
            vocab_head,
            "{tag}"
        );
        // The engine's measurement after load: none for the lily layout; for the
        // mainline layout the count `batched_rows_exact` finds for this head (one
        // row at a time kept as no batching). The head is 256 values wide, a width
        // the GEMV takes with and without matrix units; without them it refuses
        // the drafter's 320, so `batched_rows_exact` would fail on such a GPU.
        let mut rng = StdRng::seed_from_u64(0x1d);
        let (h, n) = (256, target().vocab_padded);
        let raw = random_blocks(&mut rng, GgmlType::Bf16, n * h);
        let head = QWeight::from_bytes(&ctx, &raw, GgmlType::Bf16, h, n).unwrap();
        let got = d.measure_batched_unembed(&ctx, &head).unwrap();
        if !vocab_head {
            assert_eq!(got, None, "{tag}");
            assert!(d.batched_unembed.is_none(), "{tag}");
            continue;
        }
        let slots = (d.scratch.max_block - 1).min(MAX_DRAFTS);
        let exact = Inkling2Dspark::batched_rows_exact(&ctx, &head, slots).unwrap();
        eprintln!("{tag}: GEMVs of up to {exact} rows of a BF16 head of {n} x {h}");
        let want = if exact >= 2 { exact } else { 0 };
        assert_eq!(got, Some(want), "{tag}");
        assert_eq!(
            d.batched_unembed.map_or(1, |b| b.rows_per_gemv(&head)),
            exact.max(1)
        );
        // A head whose GEMV cannot run on any GPU (Q8_0 rows of the drafter's 320
        // values) measures as no batching instead of stopping the load.
        let h = H as usize;
        let raw = random_blocks(&mut rng, GgmlType::Q8_0, n * h);
        let q8 = QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, h, n).unwrap();
        assert_eq!(d.measure_batched_unembed(&ctx, &q8).unwrap(), Some(0), "{tag}");
        assert!(d.batched_unembed.is_none(), "{tag}");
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

/// `unembed_slots` + `vocab_head` (the mainline draft head) against the lily layout's
/// unfolded head on the same weights, for three draft slots in one pass:
/// `unembed(h) + (unembed @ hidden_out)(z) + unembed @ b` against
/// `unembed(h + hidden_out(z) + b)`, through the in-place `add3` and the argmax.
#[test]
fn vocab_head_matches_the_unfolded_head() {
    let ctx = MetalContext::new().expect("GPU context");
    let mut rng = StdRng::seed_from_u64(0xd5ba);
    let (h, rank, vocab, padded, slots) =
        (256usize, 64usize, 1002usize, 1024usize, 3usize);
    let mut f32s = |n: usize, a: f32| -> Vec<f32> {
        (0..n).map(|_| rng.gen_range(-a..a)).collect()
    };
    let unembed = bf16_round(&f32s(padded * h, 0.05)); // [padded, h], as stored (BF16)
    let hidden_out = f32s(h * rank, 0.1); // [h, rank]
    let hidden_b = f32s(h, 0.1);
    let mut xs = f32s(slots * h, 1.0); // [slots, h]
    let zs = f32s(slots * rank, 1.0); // [slots, rank]
    // A clear winner per slot so the argmax does not hinge on rounding: push each
    // slot's row towards one token's unembedding row (+~4 logits for that token).
    let winners = [777usize, 12, 500];
    for (s, &w) in winners.iter().enumerate() {
        for i in 0..h {
            xs[s * h + i] += 20.0 * unembed[w * h + i];
        }
    }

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
    let w2 = bf16_round(&w2);

    let dot = |a: &[f32], b: &[f32]| {
        a.iter().zip(b).map(|(p, q)| *p as f64 * *q as f64).sum::<f64>()
    };
    let argmax =
        |l: &[f64]| (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap();
    // CPU per slot: the folded sum (what the GPU computes) and the unfolded head.
    let mut folded = Vec::new();
    for s in 0..slots {
        let (x, z) = (&xs[s * h..(s + 1) * h], &zs[s * rank..(s + 1) * rank]);
        let combined: Vec<f32> = (0..h)
            .map(|i| {
                x[i] + dot(&hidden_out[i * rank..(i + 1) * rank], z) as f32
                    + hidden_b[i]
            })
            .collect();
        let f: Vec<f64> = (0..vocab)
            .map(|v| {
                dot(&unembed[v * h..(v + 1) * h], x)
                    + dot(&w2[v * rank..(v + 1) * rank], z)
                    + c[v] as f64
            })
            .collect();
        let u: Vec<f64> =
            (0..vocab).map(|v| dot(&unembed[v * h..(v + 1) * h], &combined)).collect();
        for v in 0..vocab {
            // Only the BF16 storage of `markov_w2` separates the two.
            assert!(
                (f[v] - u[v]).abs() < 2e-2,
                "slot {s} token {v}: {} vs {}",
                f[v],
                u[v]
            );
        }
        assert_eq!(argmax(&u), winners[s], "slot {s}");
        folded.push(f);
    }

    let unembed_w = bf16_qw(&ctx, &unembed, padded, h);
    let w2_w = bf16_qw(&ctx, &w2, vocab, rank);
    let b = Tensor::from_f32(&ctx, &c, &[vocab]).unwrap();
    let tx = Tensor::from_f32(&ctx, &xs, &[slots, h]).unwrap();
    let tz: Vec<Tensor> = (0..slots)
        .map(|s| {
            Tensor::from_f32(&ctx, &zs[s * rank..(s + 1) * rank], &[rank]).unwrap()
        })
        .collect();
    let markov = Tensor::zeros(&ctx, &[vocab], DType::F32).unwrap();
    let logits_raw = Tensor::zeros(&ctx, &[slots * padded], DType::F32).unwrap();
    let sampler = SamplerScratch::new(&ctx, vocab).unwrap();
    let out_tok = Tensor::zeros(&ctx, &[slots], DType::U32).unwrap();
    // A concurrent pass, as the draft loop's: only the barriers order the stages.
    let pass = ctx.begin_concurrent().unwrap();
    Inkling2Dspark::unembed_slots(
        &ctx,
        &pass,
        &unembed_w,
        &tx,
        &logits_raw,
        slots,
        slots,
    )
    .unwrap();
    for (s, z) in tz.iter().enumerate() {
        let logits = logits_raw.view(s * padded, &[vocab]).unwrap();
        let tok = out_tok.view(s, &[1]).unwrap();
        Inkling2Dspark::vocab_head(
            &ctx, &pass, &w2_w, &b, z, &markov, &logits, vocab, &sampler, &tok,
        )
        .unwrap();
    }
    pass.commit_wait().unwrap();

    let got = logits_raw.to_f32().unwrap();
    let toks = out_tok.to_u32().unwrap();
    for s in 0..slots {
        for v in 0..vocab {
            let g = got[s * padded + v] as f64;
            assert!(
                (g - folded[s][v]).abs() < 1e-2,
                "slot {s} token {v}: {g} vs {}",
                folded[s][v]
            );
        }
        assert_eq!(toks[s] as usize, winners[s], "slot {s}");
    }
    // A scratch too small for the slots is refused, not overrun.
    let small = Tensor::zeros(&ctx, &[padded], DType::F32).unwrap();
    let pass = ctx.begin().unwrap();
    for per_gemv in [slots, 1] {
        let r = Inkling2Dspark::unembed_slots(
            &ctx, &pass, &unembed_w, &tx, &small, slots, per_gemv,
        );
        assert!(r.is_err());
    }
    pass.commit_wait().unwrap();
}

/// Random GGUF blocks of `ty` with small finite scales.
fn random_blocks(rng: &mut StdRng, ty: GgmlType, values: usize) -> Vec<u8> {
    let bb = ty.block_bytes();
    let mut b: Vec<u8> =
        (0..values / ty.block_values() * bb).map(|_| rng.r#gen()).collect();
    let mut put_f16 = |blk: &mut [u8], off: usize, lo: f32, hi: f32| {
        let v = half::f16::from_f32(rng.gen_range(lo..hi));
        blk[off..off + 2].copy_from_slice(&v.to_bits().to_le_bytes());
    };
    for blk in b.chunks_exact_mut(bb) {
        match ty {
            GgmlType::Q4_0 | GgmlType::Q8_0 => put_f16(blk, 0, 0.001, 0.02),
            GgmlType::Q4K | GgmlType::Q5K => {
                put_f16(blk, 0, 0.001, 0.01);
                put_f16(blk, 2, 0.001, 0.01);
            }
            GgmlType::Q2K => {
                put_f16(blk, 80, 0.001, 0.01);
                put_f16(blk, 82, 0.001, 0.01);
            }
            GgmlType::Q6K => put_f16(blk, 208, 0.0001, 0.001),
            GgmlType::Bf16 => {
                let v = bf16::from_f32((blk[0] as f32 - 128.0) / 1280.0);
                blk.copy_from_slice(&v.to_bits().to_le_bytes());
            }
            _ => unreachable!("{ty:?}"),
        }
    }
    b
}

/// `measure_batched_unembed` decides from this GPU how many draft slots one GEMV may
/// unembed: each row must carry the bits of a one-row GEMV, so the batching does not
/// change the drafts. For the draft head types (Q4_K, Q5_K, Q6_K, Q8_0 and Q2_K heads;
/// Q8_0 and Q4_0 are also a BF16 head's drafting copies; BF16 for completeness) at
/// the size of a real vocabulary (from 32768 rows some types take other one-row
/// kernels), the count measured on fixed inputs must hold on random ones:
/// `unembed_slots` with that count gives the one-row bits at 2, 3 and 7 slots, and so
/// do GEMVs of fewer rows over 7 slots (each at its offset, the last one shorter), as
/// a GPU that measures fewer rows than its drafts runs them. And it must not be too
/// low: one row more than measured differs on random inputs too (or cannot run). The
/// counts are printed; they can differ between GPUs. Types not listed (IQ quants,
/// Q5_0) are measured the same way at load.
#[test]
fn measured_batching_gives_the_one_row_bits() {
    let ctx = MetalContext::new().expect("GPU context");
    let mut rng = StdRng::seed_from_u64(0x5107);
    let (h, vocab) = (2304usize, 33792usize);
    let types = [
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Q8_0,
        GgmlType::Bf16,
        GgmlType::Q4_0,
        GgmlType::Q2K,
    ];
    let mut report = Vec::new();
    let mut ok = true;
    for ty in types {
        let raw = random_blocks(&mut rng, ty, vocab * h);
        let w = QWeight::from_bytes(&ctx, &raw, ty, h, vocab).unwrap();
        let exact = Inkling2Dspark::batched_rows_exact(&ctx, &w, MAX_DRAFTS).unwrap();
        let mut line = format!("{ty:?}: GEMVs of up to {exact} rows;");
        let x: Vec<f32> =
            (0..MAX_DRAFTS * h).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let tx = Tensor::from_f32(&ctx, &x, &[MAX_DRAFTS, h]).unwrap();
        let single = Tensor::zeros(&ctx, &[MAX_DRAFTS * vocab], DType::F32).unwrap();
        let pass = ctx.begin().unwrap();
        for s in 0..MAX_DRAFTS {
            let xs = tx.view(s * h, &[h]).unwrap();
            let ys = single.view(s * vocab, &[vocab]).unwrap();
            Inkling2Dspark::dispatch_linear(&ctx, &pass, &w, &xs, &ys, 1).unwrap();
        }
        pass.commit_wait().unwrap();
        let one = single.to_f32().unwrap();
        let differ = |t: &Tensor, rows: usize| {
            let v = t.to_f32().unwrap();
            (0..rows * vocab).filter(|&i| v[i].to_bits() != one[i].to_bits()).count()
        };
        for slots in [2usize, 3, 7] {
            let got = Tensor::zeros(&ctx, &[slots * vocab], DType::F32).unwrap();
            let pass = ctx.begin().unwrap();
            let xs = tx.view(0, &[slots, h]).unwrap();
            Inkling2Dspark::unembed_slots(&ctx, &pass, &w, &xs, &got, slots, exact)
                .unwrap();
            pass.commit_wait().unwrap();
            let d = differ(&got, slots);
            ok &= d == 0;
            line += &format!(" {slots} slots: {d} differ;");
        }
        for per_gemv in 2..exact {
            let got = Tensor::zeros(&ctx, &[MAX_DRAFTS * vocab], DType::F32).unwrap();
            let pass = ctx.begin().unwrap();
            let xs = tx.view(0, &[MAX_DRAFTS, h]).unwrap();
            Inkling2Dspark::unembed_slots(
                &ctx, &pass, &w, &xs, &got, MAX_DRAFTS, per_gemv,
            )
            .unwrap();
            pass.commit_wait().unwrap();
            let d = differ(&got, MAX_DRAFTS);
            ok &= d == 0;
            line += &format!(" {MAX_DRAFTS} slots in GEMVs of {per_gemv}: {d} differ;");
        }
        if exact < MAX_DRAFTS {
            let m = exact + 1;
            let all = Tensor::zeros(&ctx, &[m * vocab], DType::F32).unwrap();
            let pass = ctx.begin().unwrap();
            let xs = tx.view(0, &[m, h]).unwrap();
            let ran =
                Inkling2Dspark::dispatch_linear(&ctx, &pass, &w, &xs, &all, m).is_ok();
            pass.commit_wait().unwrap();
            let d = if ran { differ(&all, m) } else { usize::MAX };
            ok &= d > 0;
            line += &format!(" one GEMV of {m} rows: {d} differ;");
        }
        report.push(line);
    }
    let report = report.join("\n");
    eprintln!("{report}");
    assert!(ok, "{report}");
}

/// The measured count applies to the measured head only.
#[test]
fn batched_unembed_counts_only_for_the_measured_head() {
    let ctx = MetalContext::new().expect("GPU context");
    let q4k = vec![0u8; 1024 * 144];
    let w = QWeight::from_bytes(&ctx, &q4k, GgmlType::Q4K, 256, 1024).unwrap();
    let b = BatchedUnembed { ty: GgmlType::Q4K, rows: 1024, cols: 256, max_rows: 4 };
    assert_eq!(b.rows_per_gemv(&w), 4);
    let other = QWeight::from_bytes(&ctx, &q4k, GgmlType::Q4K, 512, 512).unwrap();
    assert_eq!(b.rows_per_gemv(&other), 1);
    let q8 = vec![0u8; 1024 * 8 * 34];
    let other = QWeight::from_bytes(&ctx, &q8, GgmlType::Q8_0, 256, 1024).unwrap();
    assert_eq!(b.rows_per_gemv(&other), 1);
}
