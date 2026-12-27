//! Qwen3.8-Flash-Next from a GGUF file in llama.cpp's `qwen4exp` schema
//! (antirez's ds4 publishes it at Q2: IQ2_XXS gate/up and Q2_K down
//! experts, Q8_0 projections, F16 hyper-connection mixers, F32 norms and
//! routers). The blocks are read in place (`kernels::qwen_gguf`), except
//! where the file's layout differs from what lily's graph reads, which the
//! loader undoes with exact moves of whole rows or blocks, or with values
//! it checks round-trip:
//!
//! - The converter (llama.cpp's `conversion/qwen.py`,
//!   `_LinearAttentionVReorderBase`) reorders the GDN value heads from
//!   grouped by key head (v head `h` reads key head `h / 3`, lily's
//!   kernels) to tiled (key head `h % 16`): the v rows of `attn_qkv`,
//!   `attn_gate`, `ssm_alpha`/`ssm_beta`, `ssm_a`, `ssm_dt.bias`, the v
//!   channels of `ssm_conv1d` and the input columns of `ssm_out`. The loader
//!   puts them back in grouped order.
//! - Zero-centred norm weights are stored folded, `1 + w`; lily keeps `w`
//!   in bfloat16 and adds the 1 in its kernels. `w` is exact in bfloat16
//!   (checked per value), so the gains are the file's.
//! - `ssm_a` is `-exp(A_log)`; lily's kernels take `A_log`.
//! - Conv weights are channel-major; lily's are tap-major.
//! - The draft head's `fc_embedding | fc_hidden` are one `eh_proj` with
//!   `[e ; h]` input columns: two column views of it.
//!
//! The 95 GB BF16 n-gram table at the end of the file is not mapped. Its
//! rows are read on demand from lily's own checkpoint of the model (the
//! same table at 4 bits, `LILY_NGRAM_TABLE`: a q4-xl directory), whose
//! hashing constants must equal the file's.

use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, bail, ensure};
#[cfg(test)]
use half::f16;
#[cfg(any(target_os = "linux", test))]
use rayon::prelude::*;

use super::config::{
    EosTokenIds, GateAct, IndexerConfig, LayerType, MtpConfig, PleConfig,
    QuantizationConfig, Qwen4ExpConfig, RopeParameters, StoragePolicy, VisionConfig,
};
use crate::gguf::{GgmlType, Gguf, Value};
#[cfg(test)]
use crate::kernels::qwen_gguf::QWeight;
#[cfg(test)]
use crate::metal::MetalContext;
#[cfg(test)]
use crate::tensor::{DType, Tensor};

/// The GGUF architecture name.
pub const ARCH: &str = "qwen4exp";

/// The n-gram table, which is never mapped.
const NGRAM_TABLE: &str = "per_layer_token_embd.weight";
/// Whether `path` is a GGUF of this architecture.
pub fn is_qwen_gguf(path: &Path) -> bool {
    crate::gguf::is_gguf(path)
        && Gguf::open(path).is_ok_and(|g| g.architecture().is_ok_and(|a| a == ARCH))
}

/// Metadata to read a config from: a GGUF's, or a map (tests).
pub trait Meta {
    fn value(&self, key: &str) -> Option<&Value>;
    /// Every key, sorted.
    fn keys(&self) -> Box<dyn Iterator<Item = &str> + '_>;
}

impl Meta for Gguf {
    fn value(&self, key: &str) -> Option<&Value> {
        self.get(key)
    }
    fn keys(&self) -> Box<dyn Iterator<Item = &str> + '_> {
        Box::new(self.metadata.keys().map(String::as_str))
    }
}

impl Meta for std::collections::BTreeMap<String, Value> {
    fn value(&self, key: &str) -> Option<&Value> {
        self.get(key)
    }
    fn keys(&self) -> Box<dyn Iterator<Item = &str> + '_> {
        Box::new(self.keys().map(String::as_str))
    }
}

fn meta_u64(g: &dyn Meta, key: &str) -> Result<u64> {
    g.value(key)
        .and_then(Value::as_u64)
        .with_context(|| format!("GGUF metadata {key} missing or not an integer"))
}

fn meta_f32(g: &dyn Meta, key: &str) -> Result<f32> {
    g.value(key)
        .and_then(Value::as_f32)
        .with_context(|| format!("GGUF metadata {key} missing or not a float"))
}

fn u64s(g: &dyn Meta, key: &str) -> Result<Vec<u64>> {
    match g.value(key) {
        Some(Value::Array(v)) => v
            .iter()
            .map(|x| x.as_u64().context("non-integer entry"))
            .collect::<Result<_>>()
            .with_context(|| format!("reading {key}")),
        _ => bail!("GGUF metadata {key} missing"),
    }
}

/// The largest value a dimension key may hold before anything is sized from
/// it (the exact shape is checked after, by `validate_flash_next`).
const MAX_DIM: u64 = 1 << 20;

/// An integer key of the architecture, at most `max`.
fn key_max(g: &dyn Meta, k: &str, max: u64) -> Result<usize> {
    let key = format!("{ARCH}.{k}");
    let v = meta_u64(g, &key)?;
    ensure!(v <= max, "GGUF metadata {key} = {v} exceeds {max}");
    Ok(usize::try_from(v)?)
}

/// A dimension key: at most [`MAX_DIM`].
fn key(g: &dyn Meta, k: &str) -> Result<usize> {
    key_max(g, k, MAX_DIM)
}

/// A positive finite float key.
fn positive(g: &dyn Meta, k: &str) -> Result<f32> {
    let v = meta_f32(g, &format!("{ARCH}.{k}"))?;
    ensure!(v.is_finite() && v > 0.0, "GGUF metadata {ARCH}.{k} = {v} is not positive");
    Ok(v)
}

/// The model's configuration from the file's metadata
/// ([`config_from_metadata`]), the routed down rows' stored width from the
/// tensor table.
pub fn config_from_gguf(g: &Gguf) -> Result<Qwen4ExpConfig> {
    config_from_metadata(g, g.require("blk.0.ffn_down_exps.weight")?.row_len())
}

/// The model's configuration from metadata (a GGUF's, or a map in the
/// tests), `down_cols` the routed down rows' stored width. Every count is
/// bounded before anything is sized from it; the exact shape the kernels
/// take is checked last (`validate_flash_next`). Qwen3.8-Flash-Next facts
/// the schema has no key for (the M-RoPE sections, the sigmoid GDN gate,
/// the renormalized top-k) are its HF config's.
pub fn config_from_metadata(g: &dyn Meta, down_cols: usize) -> Result<Qwen4ExpConfig> {
    let arch = g.value("general.architecture").and_then(Value::as_str);
    ensure!(arch == Some(ARCH), "not a {ARCH} GGUF");
    // Every count bounded before a vector is sized from it.
    let blocks = key_max(g, "block_count", 256)?;
    let nextn = match g.value(&format!("{ARCH}.nextn_predict_layers")) {
        None => 0,
        Some(_) => key_max(g, "nextn_predict_layers", 1)?,
    };
    ensure!(nextn < blocks, "{blocks} blocks with {nextn} MTP layers");
    let trunk = blocks - nextn;
    let mut layers = trunk;
    let mut nextn = nextn;
    // Diagnostic: the first N trunk layers only, without the draft head
    // (a partly downloaded file, a quick run).
    if let Some(n) = std::env::var("LILY_QWEN_LAYERS").ok().and_then(|v| v.parse().ok())
    {
        layers = layers.min(n);
        nextn = 0;
    }
    let interval = key_max(g, "full_attention_interval", 256)?;
    ensure!(interval > 0, "full attention interval 0");
    let layer_types = (0..layers)
        .map(|i| {
            if (i + 1) % interval == 0 {
                LayerType::FullAttention
            } else {
                LayerType::LinearAttention
            }
        })
        .collect();
    let head_dim = key(g, "attention.key_length")?;
    ensure!(head_dim == key(g, "attention.value_length")?, "k and v head dims differ");
    let rope_dim = key(g, "rope.dimension_count")?;
    let theta = positive(g, "rope.freq_base")?;
    // lily's RoPE is plain M-RoPE over its fixed sections, unscaled.
    if let Some(k) = g.keys().find(|k| {
        k.strip_prefix(ARCH)
            .and_then(|r| r.strip_prefix(".rope."))
            .is_some_and(|r| r.starts_with("scaling.") || r == "scale_linear")
    }) {
        bail!("{k}: lily does not implement RoPE scaling");
    }
    if g.value(&format!("{ARCH}.rope.dimension_sections")).is_some() {
        let sections = u64s(g, &format!("{ARCH}.rope.dimension_sections"))?;
        let ours = super::config::MROPE_SECTION.iter().map(|&s| s as u64);
        ensure!(
            sections.iter().copied().eq(ours.chain(std::iter::repeat_n(
                0,
                sections.len().saturating_sub(super::config::MROPE_SECTION.len())
            ))),
            "rope.dimension_sections {sections:?}; lily takes {:?}",
            super::config::MROPE_SECTION
        );
    }
    let n_k = key(g, "ssm.group_count")?;
    let n_v = key(g, "ssm.time_step_rank")?;
    let d_state = key(g, "ssm.state_size")?;
    ensure!(key(g, "ssm.inner_size")? == n_v * d_state, "GDN inner size");
    let vocab = match g.value(&format!("{ARCH}.vocab_size")) {
        Some(_) => key(g, "vocab_size")?,
        None => match g.value("tokenizer.ggml.tokens") {
            Some(Value::Array(v)) => {
                ensure!(
                    v.len() as u64 <= MAX_DIM,
                    "tokenizer.ggml.tokens = {} exceeds {MAX_DIM}",
                    v.len()
                );
                v.len()
            }
            _ => bail!(
                "GGUF metadata {ARCH}.vocab_size and tokenizer.ggml.tokens both missing"
            ),
        },
    };
    // One ratio for every attention layer, the draft head's included (the
    // graph has one), and none for the GDN layers.
    let ratios = u64s(g, &format!("{ARCH}.attention.compress_ratios"))?;
    ensure!(
        ratios.len() == blocks,
        "{} compression ratios for {blocks} blocks",
        ratios.len()
    );
    let ratio = ratios.iter().copied().find(|&r| r > 0).context("no QSA layer")?;
    ensure!(ratio <= 64, "QSA compress ratio {ratio}");
    for (i, &r) in ratios.iter().enumerate() {
        let attention = i >= trunk || (i + 1) % interval == 0;
        let want = if attention { ratio } else { 0 };
        ensure!(r == want, "layer {i}: compression ratio {r}, expected {want}");
    }
    let token = |k: &str| -> Result<u32> {
        let id = meta_u64(g, k)?;
        ensure!(id < vocab as u64, "{k} {id} is outside the vocabulary of {vocab}");
        Ok(id as u32)
    };
    let tok_eos = token("tokenizer.ggml.eos_token_id")?;
    let ple_layers = u64s(g, &format!("{ARCH}.ple.layers"))?;
    let ple = match ple_layers.as_slice() {
        [] => None,
        &[layer] => {
            let heads_per = key_max(g, "ple.heads_per_ngram", 64)?;
            let ngram = key_max(g, "ple.ngram_size", 8)?;
            ensure!(
                ngram >= 2 && heads_per > 0,
                "PLE n-gram {ngram}, {heads_per} heads each"
            );
            let dim = key_max(g, "embedding_length_per_layer_input", 4096)?;
            let heads = (ngram - 1) * heads_per;
            let multipliers = u64s(g, &format!("{ARCH}.ple.layer_multipliers"))?;
            let sizes = u64s(g, &format!("{ARCH}.ple.head_vocab_sizes"))?;
            let offsets = u64s(g, &format!("{ARCH}.ple.head_offsets"))?;
            ensure!(
                multipliers.len() == ngram
                    && sizes.len() == heads
                    && offsets.len() == heads,
                "PLE hashing constants: {} multipliers, {} sizes, {} offsets for {heads} heads",
                multipliers.len(),
                sizes.len(),
                offsets.len()
            );
            ensure!(layer < layers as u64, "PLE layer {layer} of {layers}");
            let mut min_rows = 0u64;
            for (i, (&s, &o)) in sizes.iter().zip(&offsets).enumerate() {
                ensure!(s > 0, "PLE head {i} has zero vocab size");
                let end = o.checked_add(s).with_context(|| {
                    format!("PLE head {i} range {o} + {s} overflows")
                })?;
                min_rows = min_rows.max(end);
            }
            let padded_vocab_size =
                if g.value(&format!("{ARCH}.ple.row_count")).is_some() {
                    let declared = key_max(g, "ple.row_count", u32::MAX.into())?;
                    ensure!(
                        declared as u64 >= min_rows,
                        "PLE row_count {declared} is smaller than head range {min_rows}"
                    );
                    declared
                } else {
                    usize::try_from(min_rows)?
                };
            Some(PleConfig {
                layer: usize::try_from(layer)?,
                embed_dim: dim * heads,
                conv_kernel_size: key_max(g, "ple.conv_kernel", 16)?,
                ngram_size: ngram,
                heads_per_ngram: heads_per,
                eos_token_id: {
                    let id = key(g, "ple.eos_token_id")?;
                    ensure!(id < vocab, "PLE eos {id} is outside the vocabulary");
                    id as u32
                },
                layer_multipliers: multipliers,
                head_vocab_sizes: sizes,
                head_offsets: offsets,
                padded_vocab_size,
                // The table this loader pages (split file 2, the GGUF itself,
                // or lily's q4-xl checkpoint dir).
                table_shards: 0,
                quantization: QuantizationConfig { group_size: 32, bits: 4 },
            })
        }
        more => bail!("only one PLE layer is supported, got {more:?}"),
    };
    let mut eos = vec![tok_eos];
    if let Some(p) = &ple
        && p.eos_token_id != tok_eos
    {
        eos.push(p.eos_token_id);
    }
    let config = Qwen4ExpConfig {
        hidden_size: key(g, "embedding_length")?,
        num_hidden_layers: layers,
        layer_types,
        vocab_size: vocab,
        rms_norm_eps: positive(g, "attention.layer_norm_rms_epsilon")?,
        max_position_embeddings: key_max(g, "context_length", 1 << 24)?,
        eos_token_id: EosTokenIds::Many(eos),
        num_experts: key(g, "expert_count")?,
        num_experts_per_tok: key(g, "expert_used_count")?,
        moe_intermediate_size: key(g, "expert_feed_forward_length")?,
        shared_expert_intermediate_size: key(g, "expert_shared_feed_forward_length")?,
        norm_topk_prob: true,
        num_attention_heads: key(g, "attention.head_count")?,
        num_key_value_heads: key(g, "attention.head_count_kv")?,
        head_dim,
        rope_parameters: RopeParameters {
            rope_theta: theta,
            partial_rotary_factor: rope_dim as f32 / head_dim as f32,
            mrope_section: Some(super::config::MROPE_SECTION.to_vec()),
            mrope_interleaved: Some(true),
        },
        linear_num_key_heads: n_k,
        linear_num_value_heads: n_v,
        linear_key_head_dim: d_state,
        linear_value_head_dim: d_state,
        linear_conv_kernel_dim: key(g, "ssm.conv_kernel")?,
        gdn_gate: GateAct::Sigmoid,
        hc_count: key(g, "hyper_connection.count")?,
        hc_lowrank: key(g, "hyper_connection.low_rank")?,
        ple,
        indexer: IndexerConfig {
            n_heads: key(g, "attention.indexer.head_count")?,
            head_dim: key(g, "attention.indexer.key_length")?,
            budget: key(g, "attention.indexer.top_k")?,
            compress_ratio: usize::try_from(ratio)?,
        },
        quantization: QuantizationConfig { group_size: 64, bits: 4 },
        storage: StoragePolicy::Q4,
        mtp: (nextn > 0).then_some(MtpConfig { layers: nextn, rope_theta: theta }),
        vision: None,
        gguf_down_cols: Some(down_cols),
        checkpoint_layout: super::config::CheckpointLayout::Lily,
    };
    config.validate_flash_next()?;
    Ok(config)
}

/// Projection types every path takes: the GEMVs (decode, verify) and the
/// dequantization of the staged prefill GEMM.
const DENSE: &[GgmlType] = &[
    GgmlType::Q8_0,
    GgmlType::Q6K,
    GgmlType::Q5K,
    GgmlType::Q4K,
    GgmlType::Iq4Nl,
    GgmlType::F16,
    GgmlType::F32,
    GgmlType::Bf16,
];
const F32: &[GgmlType] = &[GgmlType::F32];
const CONV_TYPES: &[GgmlType] = &[GgmlType::F32, GgmlType::F16, GgmlType::Bf16];
const EMBED_TYPES: &[GgmlType] = &[
    GgmlType::Bf16,
    GgmlType::Q8_0,
    GgmlType::Q6K,
    GgmlType::Q5K,
    GgmlType::Q4K,
    GgmlType::Iq4Nl,
];
/// Routed experts: gate/up and down types supported across Qwen3.8-Flash-Next
/// and Qwen4-35B-A3B tiers (both grouped prefill GEMMs and decode gathers).
const EXPERT_GATE_UP: &[GgmlType] = &[
    GgmlType::Q8_0,
    GgmlType::Q6K,
    GgmlType::Q5K,
    GgmlType::Q4K,
    GgmlType::Iq4Xs,
    GgmlType::Iq4Nl,
    GgmlType::Iq3Xxs,
    GgmlType::Iq2S,
    GgmlType::Iq2Xs,
    GgmlType::Iq2Xxs,
    GgmlType::Iq1M,
    GgmlType::Iq1S,
    GgmlType::Bf16,
];
const EXPERT_DOWN: &[GgmlType] = &[
    GgmlType::Q8_0,
    GgmlType::Q6K,
    GgmlType::Q5K,
    GgmlType::Q4K,
    GgmlType::Q2K,
    GgmlType::Iq4Xs,
    GgmlType::Iq4Nl,
    GgmlType::Iq3Xxs,
    GgmlType::Iq2S,
    GgmlType::Iq2Xs,
    GgmlType::Iq2Xxs,
    GgmlType::Mxfp4,
    GgmlType::Bf16,
];

/// Checks, before anything is mapped, that every tensor the graph reads is
/// in the file with a type its kernels take and exactly the dimensions the
/// config says, in ggml order (row length first: `[cols]` for a vector,
/// `[cols, rows]` for a matrix, `[cols, ff or hidden, experts]` for routed
/// experts, whose down rows may be padded past the experts' width by less
/// than a block of 256, ds4's Q2_K rows). The load reads nothing else and
/// nothing it reads goes past what this checked.
pub fn validate_schema(g: &Gguf, c: &Qwen4ExpConfig, with_mtp: bool) -> Result<()> {
    validate_tensors(
        &|name| {
            let t = g.require(name)?;
            Ok((t.ty, t.dims.clone()))
        },
        c,
        with_mtp,
    )
}

/// The tensor named `name`: its type and ggml dimensions.
type TensorLookup<'a> = dyn Fn(&str) -> Result<(GgmlType, Vec<u64>)> + 'a;

/// [`validate_schema`] over `tensor`.
fn validate_tensors(
    tensor: &TensorLookup<'_>,
    c: &Qwen4ExpConfig,
    with_mtp: bool,
) -> Result<()> {
    let (h, wide) = (c.hidden_size, c.hc_width());
    let typed = |name: &str, types: &[GgmlType]| -> Result<(GgmlType, Vec<u64>)> {
        let (ty, dims) = tensor(name)?;
        ensure!(types.contains(&ty), "{name} is {ty:?}; lily takes {types:?}");
        Ok((ty, dims))
    };
    let check_dims = |name: &str, types: &[GgmlType], want: &[usize]| -> Result<()> {
        let (_, dims) = typed(name, types)?;
        ensure!(
            dims.iter().copied().eq(want.iter().map(|&d| d as u64)),
            "{name} is {dims:?}, expected {want:?}"
        );
        Ok(())
    };
    let check =
        |name: &str, types: &[GgmlType], rows: usize, cols: usize| -> Result<()> {
            if rows == 1 {
                let (_, dims) = typed(name, types)?;
                let c = cols as u64;
                ensure!(
                    dims == [c] || dims == [c, 1],
                    "{name} is {dims:?}, expected [{cols}] or [{cols}, 1]"
                );
                Ok(())
            } else {
                check_dims(name, types, &[cols, rows])
            }
        };
    let hc = |p: &str, inject: bool| -> Result<()> {
        check(&format!("{p}_norm.weight"), F32, 1, wide)?;
        check(&format!("{p}_up.weight"), DENSE, wide, c.hc_lowrank)?;
        if inject && tensor(&format!("{p}_down_inject.weight")).is_ok() {
            check(
                &format!("{p}_down_inject.weight"),
                DENSE,
                c.hc_lowrank + c.hc_count,
                wide,
            )?;
        } else {
            check(&format!("{p}_down.weight"), DENSE, c.hc_lowrank, wide)?;
            if inject {
                check(&format!("{p}_inject.weight"), DENSE, c.hc_count, wide)?;
            }
        }
        Ok(())
    };
    let (e, f, fs) =
        (c.num_experts, c.moe_intermediate_size, c.shared_expert_intermediate_size);
    let (nq, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
    let (ih, id) = (c.indexer.n_heads, c.indexer.head_dim);
    let attn = |b: &str| -> Result<()> {
        check(&format!("{b}attn_q.weight"), DENSE, 2 * nq * hd, h)?;
        check(&format!("{b}attn_k.weight"), DENSE, nkv * hd, h)?;
        check(&format!("{b}attn_v.weight"), DENSE, nkv * hd, h)?;
        check(&format!("{b}attn_output.weight"), DENSE, h, nq * hd)?;
        check(&format!("{b}attn_q_norm.weight"), F32, 1, hd)?;
        check(&format!("{b}attn_k_norm.weight"), F32, 1, hd)?;
        check(&format!("{b}indexer.q_proj.weight"), DENSE, ih * id, h)?;
        check(&format!("{b}indexer.k_proj.weight"), DENSE, id, h)?;
        check(&format!("{b}indexer.q_norm.weight"), F32, 1, id)?;
        check(&format!("{b}indexer.k_norm.weight"), F32, 1, id)
    };
    let ffn = |b: &str| -> Result<()> {
        check(&format!("{b}ffn_gate_inp.weight"), F32, e, h)?;
        check_dims(&format!("{b}ffn_gate_exps.weight"), EXPERT_GATE_UP, &[h, f, e])?;
        check_dims(&format!("{b}ffn_up_exps.weight"), EXPERT_GATE_UP, &[h, f, e])?;
        let gate = tensor(&format!("{b}ffn_gate_exps.weight"))?.0;
        ensure!(
            tensor(&format!("{b}ffn_up_exps.weight"))?.0 == gate,
            "{b}: gate and up experts of different types"
        );
        let (ty, dims) = typed(&format!("{b}ffn_down_exps.weight"), EXPERT_DOWN)?;
        let (h64, e64, f64_) = (h as u64, e as u64, f as u64);
        ensure!(
            matches!(dims[..], [cols, hh, ee] if hh == h64 && ee == e64
                && cols >= f64_ && cols - f64_ < 256)
                && f.is_multiple_of(32),
            "{b}ffn_down_exps.weight is {ty:?} {dims:?}: lily takes [{f} to {}, {h}, {e}]",
            f + 255
        );
        check(&format!("{b}ffn_gate_shexp.weight"), DENSE, fs, h)?;
        check(&format!("{b}ffn_up_shexp.weight"), DENSE, fs, h)?;
        check(&format!("{b}ffn_down_shexp.weight"), DENSE, h, fs)?;
        check(&format!("{b}ffn_gate_inp_shexp.weight"), F32, 1, h)
    };
    let (n_v, dv) = (c.linear_num_value_heads, c.linear_value_head_dim);
    for (il, kind) in c.layer_types.iter().enumerate() {
        let b = format!("blk.{il}.");
        hc(&format!("{b}hc_attn"), true)?;
        hc(&format!("{b}hc_ffn"), true)?;
        match kind {
            LayerType::LinearAttention => {
                let conv = c.gdn_conv_channels();
                if tensor(&format!("{b}attn_qkv_gate.weight")).is_ok() {
                    check(
                        &format!("{b}attn_qkv_gate.weight"),
                        DENSE,
                        conv + n_v * dv,
                        h,
                    )?;
                } else {
                    check(&format!("{b}attn_qkv.weight"), DENSE, conv, h)?;
                    check(&format!("{b}attn_gate.weight"), DENSE, n_v * dv, h)?;
                }
                check(&format!("{b}ssm_out.weight"), DENSE, h, n_v * dv)?;
                if tensor(&format!("{b}ssm_beta_alpha.weight")).is_ok() {
                    check(&format!("{b}ssm_beta_alpha.weight"), DENSE, 2 * n_v, h)?;
                } else {
                    check(&format!("{b}ssm_alpha.weight"), DENSE, n_v, h)?;
                    check(&format!("{b}ssm_beta.weight"), DENSE, n_v, h)?;
                }
                check(&format!("{b}ssm_a"), F32, 1, n_v)?;
                check(&format!("{b}ssm_dt.bias"), F32, 1, n_v)?;
                check(&format!("{b}ssm_norm.weight"), F32, 1, dv)?;
                check(
                    &format!("{b}ssm_conv1d.weight"),
                    F32,
                    conv,
                    c.linear_conv_kernel_dim,
                )?;
            }
            LayerType::FullAttention => attn(&b)?,
        }
        ffn(&b)?;
        if let Some(p) = c.ple.as_ref().filter(|p| p.layer == il) {
            check(&format!("{b}ple_key.weight"), DENSE, wide, p.embed_dim)?;
            check(&format!("{b}ple_value.weight"), DENSE, h, p.embed_dim)?;
            for n in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                check(&format!("{b}{n}.weight"), F32, 1, wide)?;
            }
            check(
                &format!("{b}ple_conv1d.weight"),
                CONV_TYPES,
                wide,
                p.conv_kernel_size,
            )?;
        }
    }
    check("token_embd.weight", EMBED_TYPES, c.vocab_size, h)?;
    check("output.weight", DENSE, c.vocab_size, h)?;
    hc("output_hc", false)?;
    if with_mtp && c.mtp.is_some() {
        let b = format!("blk.{}.", c.num_hidden_layers);
        // Its fc_embedding | fc_hidden halves are column views: whole blocks.
        let (eh, _) = typed(&format!("{b}nextn.eh_proj.weight"), DENSE)?;
        ensure!(
            h.is_multiple_of(eh.block_values()),
            "{b}nextn.eh_proj.weight is {eh:?}"
        );
        check(&format!("{b}nextn.eh_proj.weight"), DENSE, h, 2 * h)?;
        check(&format!("{b}nextn.enorm.weight"), F32, 1, h)?;
        check(&format!("{b}nextn.hnorm.weight"), F32, 1, wide)?;
        hc(&format!("{b}nextn.hc_head"), false)?;
        hc(&format!("{b}hc_attn"), true)?;
        hc(&format!("{b}hc_ffn"), true)?;
        attn(&b)?;
        ffn(&b)?;
    }
    Ok(())
}

/// The grouped-order v head of tiled index... the tiled index of grouped
/// head `h` (`n_k` key heads, `r` value heads each).
#[cfg(any(target_os = "linux", test))]
fn tiled_of_grouped(h: usize, n_k: usize, r: usize) -> usize {
    (h % r) * n_k + h / r
}

/// Dequantizes a GGUF matrix tensor `name` into row-major `Vec<f32>`
/// (`[rows, cols]`).
#[cfg(target_os = "linux")]
fn dequant_gguf_matrix(g: &Gguf, name: &str) -> Result<(Vec<f32>, usize, usize)> {
    let t = g.require(name)?;
    let raw = g.read_bytes(t.offset, t.bytes as usize)?;
    let rows = t.rows();
    let cols = t.row_len();
    let rb = t.row_bytes();
    let mut out = vec![0.0f32; rows * cols];
    out.par_chunks_exact_mut(cols)
        .zip(raw.par_chunks_exact(rb))
        .try_for_each(|(dst, src)| crate::gguf::dequantize(t.ty, src, dst))?;
    Ok((out, rows, cols))
}

/// Dequantizes and head-regroups layer `il`'s GDN projections for ANE prefill:
/// returns `(fused_qkv_z [conv_c + n_v*dv, h], out [h, n_v*dv])`, matching
/// `Load::gdn`'s exact tiled value-head layout.
#[cfg(target_os = "linux")]
pub(super) fn dequant_gdn_ane(
    g: &Gguf,
    cfg: &Qwen4ExpConfig,
    il: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let b = format!("blk.{il}.");
    let h = cfg.hidden_size;
    let (n_k, n_v) = (cfg.linear_num_key_heads, cfg.linear_num_value_heads);
    let r = n_v / n_k;
    let dv = cfg.linear_value_head_dim;
    let qk = 2 * n_k * cfg.linear_key_head_dim;
    let conv_c = cfg.gdn_conv_channels();
    let z_rows = n_v * dv;
    let row_unit_bytes = dv * h * 4;

    let merged_qkvz = format!("{b}attn_qkv_gate.weight");
    let (qkv_raw, z_raw) = if g.tensor(&merged_qkvz).is_some() {
        let (all, rows, cols) = dequant_gguf_matrix(g, &merged_qkvz)?;
        ensure!(
            rows == conv_c + z_rows && cols == h,
            "{merged_qkvz} shape [{rows}, {cols}] != [{}, {h}]",
            conv_c + z_rows
        );
        let split = conv_c * h;
        (all[..split].to_vec(), all[split..].to_vec())
    } else {
        let (qkv, qr, qc) = dequant_gguf_matrix(g, &format!("{b}attn_qkv.weight"))?;
        let (z, zr, zc) = dequant_gguf_matrix(g, &format!("{b}attn_gate.weight"))?;
        ensure!(
            qr == conv_c && qc == h && zr == z_rows && zc == h,
            "layer {il} GDN shape mismatch"
        );
        (qkv, z)
    };

    let mut fused = vec![0.0f32; (conv_c + z_rows) * h];
    fused[..qk * h].copy_from_slice(&qkv_raw[..qk * h]);
    regroup(
        bytemuck::cast_slice(&qkv_raw[qk * h..]),
        row_unit_bytes,
        n_k,
        r,
        bytemuck::cast_slice_mut(&mut fused[qk * h..conv_c * h]),
    );
    regroup(
        bytemuck::cast_slice(&z_raw),
        row_unit_bytes,
        n_k,
        r,
        bytemuck::cast_slice_mut(&mut fused[conv_c * h..]),
    );

    let (out_raw, or, oc) = dequant_gguf_matrix(g, &format!("{b}ssm_out.weight"))?;
    ensure!(
        or == h && oc == z_rows,
        "layer {il} ssm_out shape [{or}, {oc}] != [{h}, {z_rows}]"
    );
    let mut out_regrouped = vec![0.0f32; h * z_rows];
    let col_unit_bytes = dv * 4;
    out_regrouped
        .par_chunks_exact_mut(z_rows)
        .zip(out_raw.par_chunks_exact(z_rows))
        .for_each(|(dst, src)| {
            regroup(
                bytemuck::cast_slice(src),
                col_unit_bytes,
                n_k,
                r,
                bytemuck::cast_slice_mut(dst),
            );
        });
    Ok((fused, out_regrouped))
}

/// Dequantizes layer `il`'s full-attention projections for ANE prefill:
/// returns `(fused_q_k_v [qg + 2*kv, h], o [h, hq])`.
#[cfg(target_os = "linux")]
pub(super) fn dequant_attn_ane(
    g: &Gguf,
    cfg: &Qwen4ExpConfig,
    il: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let b = format!("blk.{il}.");
    let h = cfg.hidden_size;
    let qg = 2 * cfg.num_attention_heads * cfg.head_dim;
    let kv = cfg.num_key_value_heads * cfg.head_dim;
    let hq = cfg.num_attention_heads * cfg.head_dim;

    let (q, qr, qc) = dequant_gguf_matrix(g, &format!("{b}attn_q.weight"))?;
    let (k, kr, kc) = dequant_gguf_matrix(g, &format!("{b}attn_k.weight"))?;
    let (v, vr, vc) = dequant_gguf_matrix(g, &format!("{b}attn_v.weight"))?;
    let (o, or, oc) = dequant_gguf_matrix(g, &format!("{b}attn_output.weight"))?;
    ensure!(
        qr == qg
            && qc == h
            && kr == kv
            && kc == h
            && vr == kv
            && vc == h
            && or == h
            && oc == hq,
        "layer {il} Attention ANE weight shape mismatch"
    );
    let mut fused = Vec::with_capacity((qg + 2 * kv) * h);
    fused.extend_from_slice(&q);
    fused.extend_from_slice(&k);
    fused.extend_from_slice(&v);
    Ok((fused, o))
}

/// Dequantizes layer `il`'s shared-expert SwiGLU FFN weights for ANE prefill:
/// returns `(gate [fs, h], up [fs, h], down [h, fs])`.
#[cfg(target_os = "linux")]
pub(super) fn dequant_shared_ffn_ane(
    g: &Gguf,
    cfg: &Qwen4ExpConfig,
    il: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let b = format!("blk.{il}.");
    let h = cfg.hidden_size;
    let fs = cfg.shared_expert_intermediate_size;
    let (gate, gr, gc) = dequant_gguf_matrix(g, &format!("{b}ffn_gate_shexp.weight"))?;
    let (up, ur, uc) = dequant_gguf_matrix(g, &format!("{b}ffn_up_shexp.weight"))?;
    let (down, dr, dc) = dequant_gguf_matrix(g, &format!("{b}ffn_down_shexp.weight"))?;
    ensure!(
        gr == fs && gc == h && ur == fs && uc == h && dr == h && dc == fs,
        "layer {il} shared FFN ANE weight shape mismatch"
    );
    Ok((gate, up, down))
}

/// `count` units of `unit` bytes: grouped unit `h` takes tiled unit
/// `tiled_of_grouped(h)`.
#[cfg(any(target_os = "linux", test))]
fn regroup(src: &[u8], unit: usize, n_k: usize, r: usize, dst: &mut [u8]) {
    for h in 0..n_k * r {
        let s = tiled_of_grouped(h, n_k, r);
        dst[h * unit..(h + 1) * unit].copy_from_slice(&src[s * unit..(s + 1) * unit]);
    }
}

/// Packs `src` (multiple of 32 f32 values) into `GgmlType::Q8_0` blocks.
#[cfg(test)]
fn quantize_q8_0_row(src: &[f32], dst: &mut [u8]) {
    for (vals, blk) in src.chunks_exact(32).zip(dst.chunks_exact_mut(34)) {
        let amax = vals.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let d = f16::from_f32(amax / 127.0);
        let id = if d.to_f32() != 0.0 { 1.0 / d.to_f32() } else { 0.0 };
        blk[0..2].copy_from_slice(&d.to_le_bytes());
        for (i, &x) in vals.iter().enumerate() {
            blk[2 + i] = (x * id).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
}

/// A GDN projection read into a buffer of its own with its value heads in
/// grouped order: rows from `first_v_row` on are `heads` heads of `head_rows`
/// rows (`attn_qkv`, `attn_gate`), or, with `columns`, every row's columns
/// are heads of `head_rows` values (`ssm_out`).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn regrouped(
    ctx: &MetalContext,
    g: &Gguf,
    name: &str,
    first_v_row: usize,
    head_rows: usize,
    n_k: usize,
    r: usize,
    columns: bool,
) -> Result<QWeight> {
    let t = g.require(name)?.clone();
    let raw = g.read_bytes(t.offset, t.bytes as usize)?;
    let rb = t.row_bytes();
    if columns {
        let cols = t.row_len();
        ensure!(head_rows * n_k * r == cols, "{name}: rows are not {} heads", n_k * r);
        if head_rows.is_multiple_of(t.ty.block_values()) {
            let unit = t.ty.row_bytes(head_rows)?;
            let mut out = vec![0u8; raw.len()];
            for (s, d) in raw.chunks_exact(rb).zip(out.chunks_exact_mut(rb)) {
                regroup(s, unit, n_k, r, d);
            }
            let buf = Tensor::from_bytes(ctx, &out, &[out.len()], DType::I8)?;
            return QWeight::new(buf, t.ty, cols, t.rows());
        }
        // A K-quant super-block (256 values) spans two 128-wide value heads, so
        // raw blocks cannot be permuted across heads. Dequantize each row,
        // regroup its heads, and repack into Q8_0 (32-value blocks: 8-bit
        // precision exceeds Q4_K/Q5_K/Q6_K at half the memory of BF16).
        ensure!(
            cols.is_multiple_of(GgmlType::Q8_0.block_values()),
            "{name}: column count {cols} is not a multiple of 32"
        );
        let q8_rb = GgmlType::Q8_0.row_bytes(cols)?;
        let mut out = vec![0u8; t.rows() * q8_rb];
        out.par_chunks_exact_mut(q8_rb).zip(raw.par_chunks_exact(rb)).try_for_each(
            |(dst_row, src_row)| -> Result<()> {
                let mut f = vec![0f32; cols];
                crate::gguf::dequantize(t.ty, src_row, &mut f)?;
                let mut g = vec![0f32; cols];
                regroup(
                    bytemuck::cast_slice(&f),
                    4 * head_rows,
                    n_k,
                    r,
                    bytemuck::cast_slice_mut(&mut g),
                );
                quantize_q8_0_row(&g, dst_row);
                Ok(())
            },
        )?;
        let buf = Tensor::from_bytes(ctx, &out, &[out.len()], DType::I8)?;
        return QWeight::new(buf, GgmlType::Q8_0, cols, t.rows());
    }
    let mut out = raw.clone();
    let at = first_v_row * rb;
    ensure!(
        t.rows() == first_v_row + n_k * r * head_rows,
        "{name}: {} rows are not {first_v_row} + {} heads",
        t.rows(),
        n_k * r
    );
    regroup(&raw[at..], head_rows * rb, n_k, r, &mut out[at..]);
    let buf = Tensor::from_bytes(ctx, &out, &[out.len()], DType::I8)?;
    QWeight::new(buf, t.ty, t.row_len(), t.rows())
}
/// Bytes of tensor data hashed per sample, and the samples, for
/// [`gguf_identity`].
const IDENTITY_SAMPLE_BYTES: u64 = 64 << 10;
const IDENTITY_SAMPLES: u64 = 16;

fn hash_gguf_file(hash: &mut crate::sha256::Sha256, g: &Gguf) -> Result<()> {
    use std::io::{Read as _, Seek as _, SeekFrom};
    let mut file = std::fs::File::open(&g.path)
        .with_context(|| format!("opening {}", g.path.display()))?;
    let data = g.tensors.iter().map(|t| t.offset).min().unwrap_or(g.file_len);
    hash.update(&g.file_len.to_le_bytes());
    let mut buf = vec![0u8; 1 << 20];
    let mut hash_range =
        |file: &mut std::fs::File, start: u64, len: u64| -> Result<()> {
            file.seek(SeekFrom::Start(start))?;
            let mut left = len;
            while left > 0 {
                let n = left.min(buf.len() as u64) as usize;
                file.read_exact(&mut buf[..n])
                    .with_context(|| format!("reading {}", g.path.display()))?;
                hash.update(&buf[..n]);
                left -= n as u64;
            }
            Ok(())
        };
    hash_range(&mut file, 0, data)?;
    let span = g.file_len - data;
    for i in 0..IDENTITY_SAMPLES {
        let start = data + span / IDENTITY_SAMPLES * i;
        hash_range(&mut file, start, IDENTITY_SAMPLE_BYTES.min(g.file_len - start))?;
    }
    Ok(())
}

/// The disk tier's identity of a GGUF load, as
/// [`super::config::checkpoint_identity`] is a checkpoint directory's: the
/// SHA-256 of the file's length, its header and tensor table (every byte
/// before the first tensor's data), [`IDENTITY_SAMPLES`] blocks of
/// [`IDENTITY_SAMPLE_BYTES`] spread evenly over the tensor data, the
/// identity of the n-gram table source (`ngram`, either a checkpoint dir or
/// an engram GGUF file), and the identity of the loaded vision projector
/// (`mmproj`, when vision is enabled).
pub fn gguf_identity(
    g: &Gguf,
    ngram: Option<&Path>,
    mmproj: Option<&Gguf>,
) -> Result<String> {
    let mut hash = crate::sha256::Sha256::new();
    hash_gguf_file(&mut hash, g)?;
    if let Some(source) = ngram {
        if source.is_dir() {
            hash.update(b"ngram:");
            hash.update(super::config::checkpoint_identity(source)?.as_bytes());
        } else if source != g.path {
            hash.update(b"ngram-gguf:");
            let ng = Gguf::open(source)?;
            hash_gguf_file(&mut hash, &ng)?;
        }
    }
    if let Some(mm) = mmproj {
        hash.update(b"mmproj-gguf:");
        hash_gguf_file(&mut hash, mm)?;
    }
    let mut id = crate::sha256::hex(&hash.finish());
    id.truncate(super::config::CHECKPOINT_ID_HEX);
    Ok(id)
}

/// Resolves the n-gram table source for a GGUF model:
/// 1. explicit `--ngram-checkpoint` or `LILY_NGRAM_TABLE` (directory or GGUF file),
/// 2. sibling split file 2 (`-00002-of-00002.gguf`) for a 2-file GGUF split,
/// 3. the model GGUF itself when it embeds `per_layer_token_embd.weight`.
pub fn resolve_ngram_source(
    model_path: &Path,
    g: &Gguf,
    given: Option<&Path>,
) -> Result<PathBuf> {
    if let Some(p) = given
        .map(Path::to_path_buf)
        .or_else(|| std::env::var_os("LILY_NGRAM_TABLE").map(PathBuf::from))
    {
        return Ok(p);
    }
    if g.tensor(NGRAM_TABLE).is_some() {
        return Ok(model_path.to_path_buf());
    }
    if let Some(name) = model_path.file_name().and_then(|s| s.to_str())
        && let Some(stem) = name.strip_suffix("-00001-of-00002.gguf")
    {
        let sibling = model_path.with_file_name(format!("{stem}-00002-of-00002.gguf"));
        if sibling.is_file() {
            return Ok(sibling);
        }
    }
    bail!(
        "no n-gram table found beside {}: place the split table file \
         (*-00002-of-00002.gguf) beside the model or pass --ngram-checkpoint \
         (or set LILY_NGRAM_TABLE) to an engram GGUF file or lily checkpoint directory",
        model_path.display()
    )
}

pub fn ngram_table_dir(given: Option<&Path>) -> Result<PathBuf> {
    given
        .map(Path::to_path_buf)
        .or_else(|| std::env::var_os("LILY_NGRAM_TABLE").map(PathBuf::from))
        .context(
            "pass --ngram-checkpoint (or set LILY_NGRAM_TABLE) to an engram GGUF file or \
         a lily checkpoint directory",
        )
}

/// Checks that `mmproj` is a `qwen3vl_merger` CLIP vision projector matching
/// `text_hidden` and returns its parsed hyperparameters (without token ids).
fn check_mmproj_header(mmproj: &Gguf, text_hidden: usize) -> Result<VisionConfig> {
    let arch = mmproj.architecture()?;
    ensure!(arch == "clip", "mmproj architecture is {arch:?}, expected \"clip\"");
    if let Some(Value::Bool(has_v)) = mmproj.get("clip.has_vision_encoder") {
        ensure!(*has_v, "mmproj declares clip.has_vision_encoder = false");
    }
    let proj_type = mmproj
        .str("clip.projector_type")
        .or_else(|_| mmproj.str("clip.vision.projector_type"))?;
    ensure!(
        proj_type == "qwen3vl_merger",
        "mmproj projector_type is {proj_type:?}, expected \"qwen3vl_merger\""
    );
    let out_hidden_size = mmproj.u64("clip.vision.projection_dim")? as usize;
    ensure!(
        out_hidden_size == text_hidden,
        "mmproj clip.vision.projection_dim {out_hidden_size} != text hidden_size {text_hidden}"
    );
    let depth = mmproj.u64("clip.vision.block_count")? as usize;
    let hidden_size = mmproj.u64("clip.vision.embedding_length")? as usize;
    let num_heads = mmproj.u64("clip.vision.attention.head_count")? as usize;
    let intermediate_size = mmproj.u64("clip.vision.feed_forward_length")? as usize;
    let patch_size = mmproj.u64("clip.vision.patch_size")? as usize;
    let spatial_merge_size =
        mmproj.u64("clip.vision.spatial_merge_size").unwrap_or(2) as usize;
    ensure!(
        num_heads > 0
            && hidden_size.is_multiple_of(num_heads)
            && hidden_size / num_heads == crate::kernels::vision::ATTN_D,
        "mmproj head dim {} / {} != compiled attention head dim {}",
        hidden_size,
        num_heads,
        crate::kernels::vision::ATTN_D
    );
    if let Some(Value::Array(flags)) = mmproj.get("clip.vision.is_deepstack_layers") {
        ensure!(
            !flags.iter().any(|v| matches!(v, Value::Bool(true))),
            "mmproj enables deepstack vision layers, which lily does not support"
        );
    }
    if let Ok(eps) = mmproj.f32("clip.vision.attention.layer_norm_epsilon") {
        ensure!(
            (eps - 1e-6).abs() <= 1e-7,
            "mmproj layer_norm_epsilon {eps} != expected 1e-6"
        );
    }
    for key in ["clip.vision.image_mean", "clip.vision.image_std"] {
        if let Some(Value::Array(vals)) = mmproj.get(key) {
            ensure!(
                vals.len() == 3
                    && vals
                        .iter()
                        .all(|v| v.as_f32().is_some_and(|x| (x - 0.5).abs() <= 1e-4)),
                "mmproj {key} must be [0.5, 0.5, 0.5]"
            );
        }
    }
    let pos = mmproj.require("v.position_embd.weight")?;
    ensure!(
        pos.dims.len() == 2 && pos.dims[0] as usize == hidden_size,
        "mmproj v.position_embd.weight dims {:?} do not match hidden_size {hidden_size}",
        pos.dims
    );
    let num_position_embeddings = pos.dims[1] as usize;
    let p0 = mmproj.require("v.patch_embd.weight")?;
    let p1 = mmproj.require("v.patch_embd.weight.1")?;
    ensure!(
        p0.dims.len() == 4
            && p0.dims[0] as usize == patch_size
            && p0.dims[1] as usize == patch_size
            && p0.dims[3] as usize == hidden_size
            && p1.dims == p0.dims,
        "mmproj v.patch_embd.weight dims {:?} / {:?} do not match patch_size {patch_size} and hidden_size {hidden_size}",
        p0.dims,
        p1.dims
    );
    let in_channels = p0.dims[2] as usize;
    ensure!(in_channels == 3, "mmproj in_channels {in_channels} != 3");

    let cfg = VisionConfig {
        depth,
        hidden_size,
        num_heads,
        intermediate_size,
        patch_size,
        temporal_patch_size: 2,
        spatial_merge_size,
        in_channels,
        num_position_embeddings,
        out_hidden_size,
        hidden_act: "gelu_pytorch_tanh".to_owned(),
        deepstack_visual_indexes: Vec::new(),
        image_token_id: 0,
        video_token_id: 0,
        vision_start_token_id: 0,
        vision_end_token_id: 0,
        tensors: 3 + 12 * depth + 6,
    };
    cfg.validate(text_hidden)?;
    super::vision_weights::validate_gguf_tensors(mmproj, &cfg)?;
    Ok(cfg)
}

/// Parses a `VisionConfig` from a `qwen3vl_merger` `mmproj` GGUF and resolves
/// its special vision token ids from the companion text GGUF's vocabulary.
pub fn vision_config_from_mmproj(
    mmproj: &Gguf,
    text: &Gguf,
    text_hidden: usize,
) -> Result<VisionConfig> {
    let mut cfg = check_mmproj_header(mmproj, text_hidden)?;
    let Some(Value::Array(tokens)) = text.get("tokenizer.ggml.tokens") else {
        bail!("text GGUF has no tokenizer.ggml.tokens array");
    };
    let (mut start, mut end, mut image, mut video) = (None, None, None, None);
    for (idx, v) in tokens.iter().enumerate().rev() {
        let Some(s) = v.as_str() else { continue };
        match s {
            "<|vision_start|>" if start.is_none() => start = Some(idx),
            "<|vision_end|>" if end.is_none() => end = Some(idx),
            "<|image_pad|>" if image.is_none() => image = Some(idx),
            "<|video_pad|>" if video.is_none() => video = Some(idx),
            _ => continue,
        }
        if start.is_some() && end.is_some() && image.is_some() && video.is_some() {
            break;
        }
    }
    let to_u32 = |id: Option<usize>, name: &str| -> Result<u32> {
        let idx = id.with_context(|| format!("text GGUF vocabulary missing {name}"))?;
        Ok(u32::try_from(idx)?)
    };
    cfg.vision_start_token_id = to_u32(start, "<|vision_start|>")?;
    cfg.vision_end_token_id = to_u32(end, "<|vision_end|>")?;
    cfg.image_token_id = to_u32(image, "<|image_pad|>")?;
    cfg.video_token_id = to_u32(video, "<|video_pad|>")?;
    Ok(cfg)
}

fn mmproj_precision_rank(path: &Path, g: &Gguf) -> u8 {
    let ft = g.u64("general.file_type").ok();
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if ft == Some(32) || name.contains("bf16") {
        0
    } else if ft == Some(1) || name.contains("f16") {
        1
    } else if ft == Some(0) || name.contains("f32") {
        2
    } else {
        3
    }
}

/// Resolves a compatible `qwen3vl_merger` `mmproj` GGUF for `model_path`:
/// 1. explicit `--mmproj <PATH>` (validated immediately),
/// 2. auto-discovered `mmproj*.gguf` in `model_path`'s directory,
/// 3. auto-discovered `mmproj*.gguf` in `model_path`'s parent directory
///    (matching Unsloth's repo layout where `mmproj-BF16.gguf` sits beside the
///    per-quant folders such as `UD-Q6_K_XL/`).
///
/// When several precisions exist in the same directory, prefers BF16 > F16 > F32.
pub fn resolve_mmproj(
    model_path: &Path,
    text_hidden: usize,
    given: Option<&Path>,
) -> Result<Option<PathBuf>> {
    if let Some(path) = given {
        let g = Gguf::open(path)
            .with_context(|| format!("opening mmproj {}", path.display()))?;
        check_mmproj_header(&g, text_hidden)
            .with_context(|| format!("invalid mmproj {}", path.display()))?;
        return Ok(Some(path.to_path_buf()));
    }
    let dirs = [model_path.parent(), model_path.parent().and_then(Path::parent)];
    for dir in dirs.into_iter().flatten() {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        let mut found: Vec<(u8, String, PathBuf)> = Vec::new();
        for entry in entries.flatten() {
            let p = entry.path();
            if p == model_path || p.extension().and_then(|e| e.to_str()) != Some("gguf")
            {
                continue;
            }
            let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if !name.to_ascii_lowercase().contains("mmproj") {
                continue;
            }
            let Ok(g) = Gguf::open(&p) else {
                continue;
            };
            if check_mmproj_header(&g, text_hidden).is_ok() {
                found.push((mmproj_precision_rank(&p, &g), name.to_owned(), p));
            }
        }
        if !found.is_empty() {
            found.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
            if let Some((_, _, best)) = found.into_iter().next() {
                return Ok(Some(best));
            }
        }
    }
    Ok(None)
}

#[cfg(test)]
#[path = "../../tests/unit/qwen4exp/gguf.rs"]
mod tests;
