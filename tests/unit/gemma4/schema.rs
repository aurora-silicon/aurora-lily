//! The tensor schema against the published files' tables: the published
//! layout passes; swapped expert axes, a flattened rank, a type the
//! kernels do not read and a missing tensor are refused.

use std::collections::BTreeMap;

use super::*;

/// A tensor table: each name's dims and block type.
type Table = BTreeMap<String, (Vec<u64>, GgmlType)>;

/// The tensor table of unsloth's UD-Q5_K_M file (dims and types as its
/// header lists them).
fn published(cfg: &Config) -> Table {
    let mut m = BTreeMap::new();
    for x in target(cfg) {
        if x.optional {
            continue;
        }
        let ty = if x.name.ends_with("ffn_gate_up_exps.weight") {
            GgmlType::Q5K
        } else {
            x.types[0]
        };
        m.insert(x.name, (x.dims, ty));
    }
    m
}

fn check(m: &Table, cfg: &Config) -> Result<()> {
    validate(&target(cfg), |n| m.get(n).cloned())
}

#[test]
fn the_published_layout_passes() {
    let cfg = Config::gemma4_26b_a4b();
    let m = published(&cfg);
    check(&m, &cfg).unwrap();
    // What the header lists for layer 0 and the global layer 5.
    assert_eq!(m["blk.0.ffn_gate_up_exps.weight"].0, vec![2816, 1408, 128]);
    assert_eq!(m["blk.0.ffn_down_exps.weight"].0, vec![704, 2816, 128]);
    assert_eq!(m["blk.0.attn_k.weight"].0, vec![2816, 2048]);
    assert_eq!(m["blk.5.attn_k.weight"].0, vec![2816, 1024]);
    assert_eq!(m["blk.5.attn_q_norm.weight"].0, vec![512]);
    assert!(!m.contains_key("blk.5.attn_v.weight"));
    assert_eq!(m["rope_freqs.weight"].0, vec![256]);
}

#[test]
fn tensors_of_another_arrangement_or_type_are_refused() {
    let cfg = Config::gemma4_26b_a4b();
    let err = |f: &dyn Fn(&mut Table)| {
        let mut m = published(&cfg);
        f(&mut m);
        format!("{:#}", check(&m, &cfg).unwrap_err())
    };
    // The same element count with the expert axes swapped, or flattened.
    let e = err(&|m| {
        m.get_mut("blk.3.ffn_gate_up_exps.weight").unwrap().0 = vec![2816, 128, 1408]
    });
    assert!(e.contains("blk.3.ffn_gate_up_exps.weight is [2816, 128, 1408]"), "{e}");
    let e = err(&|m| {
        m.get_mut("blk.0.ffn_down_exps.weight").unwrap().0 = vec![704, 2816 * 128]
    });
    assert!(e.contains("ffn_down_exps"), "{e}");
    let e = err(&|m| m.get_mut("blk.0.attn_q.weight").unwrap().0 = vec![4096, 2816]);
    assert!(e.contains("attn_q.weight"), "{e}");
    let e = err(&|m| m.get_mut("blk.1.attn_norm.weight").unwrap().0 = vec![2816, 1]);
    assert!(e.contains("attn_norm"), "{e}");
    // Types the kernels of the role do not read.
    let e =
        err(&|m| m.get_mut("blk.0.ffn_down_exps.weight").unwrap().1 = GgmlType::Q5K);
    assert!(e.contains("Q5K"), "{e}");
    let e = err(&|m| {
        m.get_mut("blk.0.ffn_gate_up_exps.weight").unwrap().1 = GgmlType::Q5_0
    });
    assert!(e.contains("Q5_0"), "{e}");
    let e =
        err(&|m| m.get_mut("blk.0.ffn_gate_inp.weight").unwrap().1 = GgmlType::Q8_0);
    assert!(e.contains("ffn_gate_inp"), "{e}");
    let e = err(&|m| m.get_mut("token_embd.weight").unwrap().1 = GgmlType::Iq2Xxs);
    assert!(e.contains("token_embd"), "{e}");
    // ggml-org MedGemma 2 26B Q4_K_M / Q6_K / BF16 expert types pass.
    for (gu, dn) in [
        (GgmlType::Q4K, GgmlType::Q5_0),
        (GgmlType::Q6K, GgmlType::Q8_0),
        (GgmlType::Q4K, GgmlType::Q5_1),
        (GgmlType::Bf16, GgmlType::Bf16),
    ] {
        let mut m = published(&cfg);
        m.get_mut("blk.0.ffn_gate_up_exps.weight").unwrap().1 = gu;
        m.get_mut("blk.0.ffn_down_exps.weight").unwrap().1 = dn;
        check(&m, &cfg).unwrap();
    }
    // A sliding-window layer must have its V projection; a global one may.
    let e = err(&|m| {
        m.remove("blk.0.attn_v.weight");
    });
    assert!(e.contains("no tensor blk.0.attn_v.weight"), "{e}");
    let mut m = published(&cfg);
    m.insert("blk.5.attn_v.weight".into(), (vec![2816, 1024], GgmlType::Q8_0));
    check(&m, &cfg).unwrap();
}

#[test]
fn e4b_dense_ple_shared_kv_schema_passes() {
    let cfg = Config::gemma4_e4b();
    let expect = target(&cfg);
    let mut m: Table = expect
        .iter()
        .filter(|x| !x.optional)
        .map(|x| (x.name.clone(), (x.dims.clone(), x.types[0])))
        .collect();
    assert_eq!(m["per_layer_token_embd.weight"].0, vec![10752, 262144]);
    assert_eq!(m["per_layer_model_proj.weight"].0, vec![2560, 10752]);
    assert_eq!(m["per_layer_proj_norm.weight"].0, vec![256]);
    assert_eq!(m["blk.0.inp_gate.weight"].0, vec![2560, 256]);
    assert_eq!(m["blk.0.proj.weight"].0, vec![256, 2560]);
    assert!(m.contains_key("blk.23.attn_k.weight"));
    assert!(!m.contains_key("blk.24.attn_k.weight"));
    assert!(!m.contains_key("blk.0.ffn_gate_up_exps.weight"));
    // Unused trailing attn_k quantized to Q4_0 in ggml-org GGUF is ignored.
    m.insert("blk.24.attn_k.weight".into(), (vec![2560, 512], GgmlType::Q4_0));
    validate(&expect, |n| m.get(n).cloned()).unwrap();
}

/// One MLP width a layer (E2B's form): each layer's gate, up and down are
/// checked against its own width.
#[test]
fn per_layer_mlp_widths_are_checked_per_layer() {
    let mut cfg = Config::gemma4_e4b();
    cfg.ff = (0..cfg.n_layer).map(|il| if il < 24 { 6144 } else { 12288 }).collect();
    cfg.validate().unwrap();
    let expect = target(&cfg);
    let mut m: Table = expect
        .iter()
        .filter(|x| !x.optional)
        .map(|x| (x.name.clone(), (x.dims.clone(), x.types[0])))
        .collect();
    assert_eq!(m["blk.0.ffn_gate.weight"].0, vec![2560, 6144]);
    assert_eq!(m["blk.23.ffn_up.weight"].0, vec![2560, 6144]);
    assert_eq!(m["blk.24.ffn_gate.weight"].0, vec![2560, 12288]);
    assert_eq!(m["blk.41.ffn_down.weight"].0, vec![12288, 2560]);
    validate(&expect, |n| m.get(n).cloned()).unwrap();
    // A layer whose tensors have another layer's width is refused.
    m.get_mut("blk.0.ffn_down.weight").unwrap().0 = vec![12288, 2560];
    assert!(validate(&expect, |n| m.get(n).cloned()).is_err());
}

#[test]
fn the_draft_models_tensors_are_checked_too() {
    let cfg = Config::gemma4_26b_a4b();
    let swa = [true, true, true, false];
    let expect = draft(&cfg, 1024, 8192, 16, &swa);
    let mut m: Table =
        expect.iter().map(|x| (x.name.clone(), (x.dims.clone(), x.types[0]))).collect();
    assert_eq!(m["nextn.pre_projection.weight"].0, vec![5632, 1024]);
    assert_eq!(m["blk.3.attn_q.weight"].0, vec![1024, 8192]);
    validate(&expect, |n| m.get(n).cloned()).unwrap();
    m.get_mut("nextn.post_projection.weight").unwrap().0 = vec![2816, 1024];
    assert!(validate(&expect, |n| m.get(n).cloned()).is_err());
}

/// E4B's draft model has 4 query heads to the target's 8: its q and o
/// projections are sized by its own heads (the published
/// `mtp-gemma-4-E4B-it.gguf` shapes).
#[test]
fn a_draft_model_with_fewer_heads_than_the_target_is_checked_by_its_own() {
    let cfg = Config::gemma4_e4b();
    let swa = [true, true, true, false];
    let expect = draft(&cfg, 256, 2048, 4, &swa);
    let mut m: Table =
        expect.iter().map(|x| (x.name.clone(), (x.dims.clone(), x.types[0]))).collect();
    assert_eq!(m["nextn.pre_projection.weight"].0, vec![5120, 256]);
    assert_eq!(m["blk.0.attn_q.weight"].0, vec![256, 1024]);
    assert_eq!(m["blk.0.attn_output.weight"].0, vec![1024, 256]);
    assert_eq!(m["blk.3.attn_q.weight"].0, vec![256, 2048]);
    assert_eq!(m["blk.3.attn_output.weight"].0, vec![2048, 256]);
    assert_eq!(m["blk.3.attn_q_norm.weight"].0, vec![512]);
    assert_eq!(m["nextn.post_projection.weight"].0, vec![256, 2560]);
    assert_eq!(m["token_embd.weight"].0, vec![256, 262144]);
    assert_eq!(m["rope_freqs.weight"].0, vec![256]);
    validate(&expect, |n| m.get(n).cloned()).unwrap();
    // A q projection for the target's 8 heads is refused.
    m.get_mut("blk.0.attn_q.weight").unwrap().0 = vec![256, 2048];
    assert!(validate(&expect, |n| m.get(n).cloned()).is_err());
}
