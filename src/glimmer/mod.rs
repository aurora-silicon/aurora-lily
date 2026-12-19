//! Muse Glimmer 1.5 30B GGUF (Q4_K / Q5_K / Q6_K / Q8_0 / BF16) and optional
//! DFlash2 assistant. The geometry is part of the Vulkan ABI. Validate it
//! before mapping weights.

mod cache;
mod engine;
mod graph;
mod spec;
pub(crate) mod vision;

use crate::dflash2::{DFlash2TargetInfo, DFlash2Weights};
use crate::gguf::{GgmlType, Gguf, Value};
use crate::kernels::glm53::QWeight;
use crate::metal::Buffer;
use crate::tensor::Tensor;
use anyhow::{Result, ensure};

pub const ARCH: &str = "muse-glimmer";
pub(crate) const VOCAB: usize = 202048;
pub(crate) const STOPS: [u32; 2] = [200001, 200008];
pub(crate) const H: usize = 6656;
const FF: usize = 19968;
const Q: usize = 4096;
const KV: usize = 256;
const LAYERS: usize = 52;
const WINDOW: usize = 2048;
const CONTEXT: usize = 1 << 20;
const PREFILL: usize = 512;
const VERIFY: usize = 16;
const TARGET: DFlash2TargetInfo = DFlash2TargetInfo {
    hidden_size: H,
    vocab_size: VOCAB,
    valid_vocab_size: VOCAB,
    num_hidden_layers: LAYERS,
    allow_final_norm_tap: false,
};
fn local(i: usize) -> bool {
    i % 4 != 3
}

struct Layer {
    q: QWeight,
    k: QWeight,
    v: QWeight,
    gate: QWeight,
    o: QWeight,
    up: QWeight,
    ff_gate: QWeight,
    down: QWeight,
    pre_attn: Tensor,
    post_attn: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    pre_ff: Tensor,
    post_ff: Tensor,
}

pub struct Glimmer {
    layers: Vec<Layer>,
    embed: QWeight,
    output: QWeight,
    norm: Tensor,
    buffers: Vec<Buffer>,
    vision: Option<vision::GlimmerVision>,
    draft: Option<DFlash2Weights>,
    draft_gate: bool,
    queue_draft: bool,
    context: usize,
    limit: Option<u64>,
    reserve: Option<u64>,
}

fn supported_weight(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0 | GgmlType::Bf16
    )
}

pub(crate) fn validate(g: &Gguf) -> Result<()> {
    ensure!(g.architecture()? == ARCH, "expected a Muse Glimmer GGUF");
    for (name, n) in [
        ("block_count", LAYERS),
        ("embedding_length", H),
        ("feed_forward_length", FF),
        ("attention.head_count", 32),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 128),
        ("attention.value_length", 128),
        ("attention.sliding_window", WINDOW),
        ("context_length", CONTEXT),
    ] {
        ensure!(
            g.u64(&format!("{ARCH}.{name}"))? == n as u64,
            "Glimmer 1.5 expects {name}={n}"
        );
    }
    // llama.cpp GGUF conversions omit optional keys that match tensor shapes or key_length.
    for (name, n) in [("rope.dimension_count", 128usize), ("vocab_size", VOCAB)] {
        let key = format!("{ARCH}.{name}");
        if g.get(&key).is_some() {
            ensure!(g.u64(&key)? == n as u64, "Glimmer 1.5 expects {name}={n}");
        }
    }
    let freq_base_swa = format!("{ARCH}.rope.freq_base_swa");
    if g.get(&freq_base_swa).is_some() {
        ensure!(g.f32(&freq_base_swa)? == 500000., "unexpected Glimmer rope.freq_base_swa");
    } else {
        ensure!(
            g.f32(&format!("{ARCH}.rope.freq_base"))? == 500000.,
            "unexpected Glimmer rope.freq_base"
        );
    }
    for (name, v) in [
        ("attention.layer_norm_rms_epsilon", 1e-5),
        ("logit_scale", 0.19611613),
        ("final_logit_softcapping", 20.),
    ] {
        ensure!(g.f32(&format!("{ARCH}.{name}"))? == v, "unexpected Glimmer {name}");
    }
    let pattern = g.get("muse-glimmer.attention.sliding_window_pattern");
    ensure!(
        matches!(pattern, Some(Value::Array(a)) if a.len() == LAYERS
            && a.iter().enumerate().all(|(i, v)| matches!(v, Value::Bool(b) if *b == local(i)))),
        "expected three local layers then one global layer"
    );
    ensure!(
        g.u64("tokenizer.ggml.bos_token_id")? == 200000
            && g.u64("tokenizer.ggml.eos_token_id")? == STOPS[0] as u64
            && g.u64("tokenizer.ggml.eot_token_id")? == STOPS[1] as u64,
        "unexpected Glimmer control ids"
    );
    let dims_match = |actual: &[u64], expected: &[u64]| -> bool {
        actual.len() >= expected.len()
            && &actual[..expected.len()] == expected
            && actual[expected.len()..].iter().all(|&d| d == 1)
    };
    let check_weight = |name: &str, dims: &[u64]| -> Result<()> {
        let t = g.require(name)?;
        ensure!(
            dims_match(&t.dims, dims) && supported_weight(t.ty),
            "expected {name} in {{Q4K, Q5K, Q6K, Q8_0, Bf16}} {dims:?}, got {:?} {:?}",
            t.ty,
            t.dims
        );
        Ok(())
    };
    let check_f32 = |name: &str, dims: &[u64]| -> Result<()> {
        let t = g.require(name)?;
        ensure!(
            dims_match(&t.dims, dims) && t.ty == GgmlType::F32,
            "expected {name} F32 {dims:?}, got {:?} {:?}",
            t.ty,
            t.dims
        );
        Ok(())
    };
    for name in ["token_embd.weight", "output.weight"] {
        check_weight(name, &[H as u64, VOCAB as u64])?;
    }
    check_f32("output_norm.weight", &[H as u64])?;
    for i in 0..LAYERS {
        for (name, x, y) in [
            ("attn_q", H, Q),
            ("attn_k", H, KV),
            ("attn_v", H, KV),
            ("attn_gate", H, Q),
            ("attn_output", Q, H),
            ("ffn_gate", H, FF),
            ("ffn_up", H, FF),
            ("ffn_down", FF, H),
        ] {
            check_weight(&format!("blk.{i}.{name}.weight"), &[x as u64, y as u64])?;
        }
        for (name, n) in [
            ("attn_norm", H),
            ("post_attention_norm", H),
            ("ffn_norm", H),
            ("post_ffw_norm", H),
            ("attn_q_norm", 128),
            ("attn_k_norm", 128),
        ] {
            check_f32(&format!("blk.{i}.{name}.weight"), &[n as u64])?;
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../tests/unit/glimmer.rs"]
mod tests;
