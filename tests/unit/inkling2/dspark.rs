//! DSpark GGUF layouts: the lily layout and the llama.cpp mainline layout of the same
//! drafter parse to the same config, files that are neither are refused, and the
//! load-time conversions of the mainline tensors (mask rows, fusion rows) are exact.

use super::*;
use crate::inkling2::config::Config;

enum Kv {
    U(u32),
    F(f32),
    B(bool),
    S(&'static str),
    Us(Vec<u32>),
    Bs(Vec<bool>),
}

/// A GGUF v3 file with `kv` metadata and zero-filled F32 tensors `(name, dims)`.
fn gguf(kv: &[(&str, Kv)], tensors: &[(&str, Vec<u64>)]) -> Vec<u8> {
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
    let mut offset = 0u64;
    let mut sizes = Vec::new();
    for (name, dims) in tensors {
        s(&mut f, name);
        f.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            f.extend(d.to_le_bytes());
        }
        f.extend(0u32.to_le_bytes()); // F32
        f.extend(offset.to_le_bytes());
        let bytes = dims.iter().product::<u64>() * 4;
        sizes.push(bytes);
        offset = (offset + bytes).next_multiple_of(32);
    }
    f.resize(f.len().next_multiple_of(32), 0);
    f.resize(f.len() + offset as usize, 0);
    f
}

/// The published drafter's metadata, with the window as stored in the file.
fn dflash_kv(window: u32, extra: Vec<(&'static str, Kv)>) -> Vec<(&'static str, Kv)> {
    let mut kv = vec![
        ("general.architecture", Kv::S("dflash")),
        ("dflash.block_count", Kv::U(3)),
        ("dflash.embedding_length", Kv::U(2304)),
        ("dflash.feed_forward_length", Kv::U(9216)),
        ("dflash.attention.head_count", Kv::U(24)),
        ("dflash.attention.head_count_kv", Kv::U(8)),
        ("dflash.attention.key_length", Kv::U(128)),
        ("dflash.rope.freq_base", Kv::F(1_000_000.0)),
        ("dflash.attention.layer_norm_rms_epsilon", Kv::F(1e-6)),
        ("dflash.block_size", Kv::U(8)),
        ("dflash.attention.sliding_window", Kv::U(window)),
        ("dflash.attention.sliding_window_pattern", Kv::Bs(vec![true, false, true])),
        ("dflash.target_layers", Kv::Us(vec![5, 23, 41, 48])),
        ("dflash.final_logit_softcapping", Kv::F(30.0)),
    ];
    kv.extend(extra);
    kv
}

fn target() -> Config {
    let json = serde_json::json!({
        "model_type": "inkling2_loop",
        "num_hidden_layers": 24,
        "hidden_size": 2304,
        "vocab_size": 201024,
        "unpadded_vocab_size": 200058,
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
    let dir =
        std::env::temp_dir().join(format!("lily-dspark-target-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    std::fs::write(dir.join("config.json"), json.to_string()).expect("write");
    let cfg = Config::from_hf_dir(&dir).expect("target config");
    let _ = std::fs::remove_dir_all(&dir);
    cfg
}

/// Parses a synthetic file: `(layout, config)`.
fn parse(
    tag: &str,
    kv: &[(&str, Kv)],
    tensors: &[(&str, Vec<u64>)],
) -> Result<(GgufLayout, DsparkConfig)> {
    let dir =
        std::env::temp_dir().join(format!("lily-dspark-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let p = dir.join("dspark.gguf");
    std::fs::write(&p, gguf(kv, tensors)).expect("write");
    let r = Gguf::open(&p).and_then(|g| {
        let layout = GgufLayout::detect(&g)?;
        Ok((layout, DsparkConfig::from_gguf(&g, &target())?))
    });
    let _ = std::fs::remove_dir_all(&dir);
    r
}

const LILY: &[(&str, &[u64])] =
    &[("markov_w1.weight", &[256, 4]), ("dspark_hidden_out.weight", &[256, 8])];
const MAINLINE: &[(&str, &[u64])] =
    &[("markov_w1.weight", &[256, 4]), ("markov_w2.weight", &[256, 4])];

fn tensors(list: &[(&'static str, &[u64])]) -> Vec<(&'static str, Vec<u64>)> {
    list.iter().map(|(n, d)| (*n, d.to_vec())).collect()
}

#[test]
fn both_layouts_parse_to_the_same_config() {
    let (lily_layout, lily) =
        parse("lily", &dflash_kv(1024, vec![]), &tensors(LILY)).unwrap();
    let (main_layout, main) = parse(
        "mainline",
        &dflash_kv(1025, vec![("dflash.has_markov_context", Kv::B(true))]),
        &tensors(MAINLINE),
    )
    .unwrap();
    assert_eq!(lily_layout, GgufLayout::Lily);
    assert_eq!(main_layout, GgufLayout::Mainline);
    // The mainline converter writes `window + 1`; lily's window is the same 1024.
    assert_eq!(lily.window, 1024);
    assert_eq!(format!("{lily:?}"), format!("{main:?}"));
}

#[test]
fn files_without_a_usable_markov_head_are_refused() {
    let no_ctx = parse(
        "noctx",
        &dflash_kv(1025, vec![("dflash.has_markov_context", Kv::B(false))]),
        &tensors(MAINLINE),
    );
    assert!(no_ctx.is_err(), "has_markov_context = false must be refused");

    let neither = parse(
        "neither",
        &dflash_kv(1024, vec![]),
        &tensors(&[("markov_w1.weight", &[256, 4])]),
    );
    let msg =
        format!("{:#}", neither.expect_err("no Markov output tensor must be refused"));
    assert!(msg.contains("dspark_hidden_out") && msg.contains("markov_w2"), "{msg}");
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
