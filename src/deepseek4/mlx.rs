//! Native oMLX / MLX safetensors checkpoint loader for DeepSeek V4 Flash
//! (`Jundot/DeepSeek-V4-Flash-0731-oQ4e-mtp`, `model_type: "deepseek_v4"`).
//!
//! - Affine projections (`bits ∈ {4, 8}`, `group_size = 64`) and OCP MXFP8
//!   projections (`bits = 8`, `group_size = 32`: `attn.{wkv,wo_a,wo_b,wq_a,wq_b}`,
//!   `attn.indexer.wq_b`, `ffn.shared_experts.*`) load directly into
//!   [`QWeight::from_mlx`] with zero repacking.
//! - Routed MoE MXFP4 stacks (`ffn.switch_mlp.{gate_proj,up_proj,down_proj}`)
//!   repack at load time from MLX sequential-nibble `[E, N, K/8]` U32 +
//!   `[E, N, K/32]` U8 UE8M0 scales into Lily's native GGML `block_mxfp4`
//!   split-half format (`[E * N, (K / 32) * 17]` bytes, where byte `1 + j`
//!   stores element `j` in the low nibble and element `j + 16` in the high
//!   nibble, matching `src/kernels/vulkan/glm53_quant.glsl::glm53_decode_mxfp4`
//!   and `src/gguf.rs::dequant_mxfp4`).
//! - Hyper-connection control matrices (`attn_hc.fn`, `ffn_hc.fn`, `hc_head.fn`)
//!   stay unquantized `BF16`/`F16` as required by `glm53::hc_post_mix`.

use std::path::Path;

use anyhow::{Context as _, Result, bail, ensure};
use rayon::prelude::*;

use super::config::Config;
use super::model::{CompW, Ds4Model, HcW, IndexerW, LayerW};
use crate::gguf::GgmlType;
use crate::glm53::mlx::{
    MlxReader, dir_checkpoint_id, empty_gguf, quant_spec, read_raw_bytes,
};
use crate::kernels::glm53::QWeight;
use crate::metal::MetalContext;
use crate::safetensors::{Checkpoint, SafetensorsDType};
use crate::tensor::{DType, Tensor};

/// Bytes per GGML `block_mxfp4` (1 UE8M0 scale byte + 16 nibble bytes for 32
/// elements).
pub const MXFP4_BLOCK_BYTES: usize = 17;

/// Returns `true` when `dir` is a DeepSeek V4 (`deepseek_v4`) MLX / oMLX
/// safetensors directory compatible with this loader.
pub fn is_mlx_dir(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let has_weights = dir.join("model.safetensors.index.json").is_file()
        || dir.join("model.safetensors").is_file();
    if !has_weights {
        return false;
    }
    let Ok(bytes) = std::fs::read(dir.join("config.json")) else {
        return false;
    };
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return false;
    };
    Config::from_config_json(&val).is_ok()
}

/// Repacks MLX MXFP4 (`words`: sequential LSB-first 4-bit E2M1 codes, 8 per
/// `u32`, `4` words per 32-element block; `scales`: 1 UE8M0 byte per 32-element
/// block) into GGML `block_mxfp4` split-half layout (`dst`: 17 bytes per block,
/// byte `0` = exponent, byte `1 + j` = `code[j] | (code[j + 16] << 4)`).
pub fn repack_mlx_mxfp4_to_ggml(
    words: &[u32],
    scales: &[u8],
    dst: &mut [u8],
) -> Result<()> {
    let blocks = scales.len();
    ensure!(
        words.len() == blocks * 4,
        "MXFP4 words length {} != {} blocks * 4",
        words.len(),
        blocks
    );
    ensure!(
        dst.len() == blocks * MXFP4_BLOCK_BYTES,
        "MXFP4 destination length {} != {} blocks * {MXFP4_BLOCK_BYTES}",
        dst.len(),
        blocks
    );
    dst.par_chunks_exact_mut(MXFP4_BLOCK_BYTES)
        .zip(scales.par_iter())
        .enumerate()
        .for_each(|(b, (out, &e))| {
            let w0 = words[b * 4];
            let w1 = words[b * 4 + 1];
            let w2 = words[b * 4 + 2];
            let w3 = words[b * 4 + 3];
            out[0] = e;
            for j in 0..8 {
                let lo = (w0 >> (j * 4)) & 0xf;
                let hi = (w2 >> (j * 4)) & 0xf;
                out[1 + j] = (lo | (hi << 4)) as u8;
            }
            for j in 0..8 {
                let lo = (w1 >> (j * 4)) & 0xf;
                let hi = (w3 >> (j * 4)) & 0xf;
                out[9 + j] = (lo | (hi << 4)) as u8;
            }
        });
    Ok(())
}

/// Picks the first tensor key prefix that exists in `r` for `suffix`.
fn first_existing<'a>(
    r: &MlxReader<'_>,
    candidates: &[String],
    check: &str,
) -> Option<String> {
    candidates.iter().find(|p| r.has(&format!("{p}{check}"))).cloned()
}

/// Reads an optional-`.weight` float tensor (e.g. `attn.sinks` or
/// `attn.sinks.weight`).
fn tensor_f32_opt_weight(
    r: &mut MlxReader<'_>,
    base: &str,
    expected_len: usize,
) -> Result<Tensor> {
    let w = format!("{base}.weight");
    let name = if r.has(&w) { w } else { base.to_string() };
    r.tensor_f32(&name, Some(expected_len))
}

/// Loads a DeepSeek V4 compressor's 4 tensors (`kv`, `gate`, `ape`, `norm`),
/// accepting the common MLX naming variants.
fn load_comp(
    r: &mut MlxReader<'_>,
    candidates: &[String],
    hidden: usize,
    lanes: usize,
    dim: usize,
    ratio: usize,
) -> Result<CompW> {
    let w = lanes * dim;
    let check_candidates = [".wkv.weight", ".kv.weight", "_kv.weight"];
    for prefix in candidates {
        if let Some(style) =
            check_candidates.iter().find(|s| r.has(&format!("{prefix}{s}")))
        {
            let (kv_name, gate_name, ape_name, norm_name) = match *style {
                ".wkv.weight" => (
                    format!("{prefix}.wkv"),
                    format!("{prefix}.wgate"),
                    format!("{prefix}.ape"),
                    format!("{prefix}.norm.weight"),
                ),
                ".kv.weight" => (
                    format!("{prefix}.kv"),
                    format!("{prefix}.gate"),
                    format!("{prefix}.ape"),
                    format!("{prefix}.norm.weight"),
                ),
                _ => (
                    format!("{prefix}_kv"),
                    format!("{prefix}_gate"),
                    format!("{prefix}_ape"),
                    format!("{prefix}_norm.weight"),
                ),
            };
            let ape_key = if r.has(&format!("{ape_name}.weight")) {
                format!("{ape_name}.weight")
            } else {
                ape_name
            };
            let norm_key = if r.has(&norm_name) {
                norm_name
            } else {
                norm_name.trim_end_matches(".weight").to_string()
            };
            return Ok(CompW {
                kv: r.qweight(&kv_name, hidden, w)?,
                gate: r.qweight(&gate_name, hidden, w)?,
                ape: r.tensor_f16(&ape_key, ratio * w)?,
                norm: r.tensor_f32(&norm_key, Some(dim))?,
            });
        }
    }
    bail!("cannot find compressor tensors under any of {candidates:?}")
}

/// Loads a routed MoE tensor (`ffn.switch_mlp.{gate,up,down}_proj`),
/// repacking MLX MXFP4 (`bits=4, gs=32`, no `.biases`) into GGML
/// `block_mxfp4`.
fn load_switch_mlp_weight(
    r: &mut MlxReader<'_>,
    base: &str,
    expected_cols: usize,
    expected_rows: usize,
) -> Result<QWeight> {
    let w_name = format!("{base}.weight");
    let s_name = format!("{base}.scales");
    let b_name = format!("{base}.biases");
    if r.has(&s_name) && !r.has(&b_name) {
        let wm = r.meta(&w_name)?;
        let sm = r.meta(&s_name)?;
        let w_last = *wm.shape.last().context("empty weight shape")?;
        let s_last = *sm.shape.last().context("empty scales shape")?;
        let is_mxfp4 = quant_spec(r.cfg_val, base).map(|(_, _, m)| m) == Some("mxfp4")
            || (expected_cols.is_multiple_of(32)
                && w_last == expected_cols / 8
                && s_last == expected_cols / 32);
        if is_mxfp4 {
            ensure!(
                wm.dtype == SafetensorsDType::U32,
                "{w_name}: MXFP4 weight must be U32, got {:?}",
                wm.dtype
            );
            ensure!(
                sm.dtype == SafetensorsDType::U8,
                "{s_name}: MXFP4 scales must be U8, got {:?}",
                sm.dtype
            );
            ensure!(
                expected_cols.is_multiple_of(32),
                "{base}: MXFP4 cols {expected_cols} must be a multiple of 32"
            );
            let w_rows: usize = wm.shape[..wm.shape.len() - 1].iter().product();
            let s_rows: usize = sm.shape[..sm.shape.len() - 1].iter().product();
            ensure!(
                w_rows == expected_rows && s_rows == expected_rows,
                "{base}: MXFP4 rows {w_rows}/{s_rows}, expected {expected_rows}"
            );
            ensure!(
                w_last == expected_cols / 8 && s_last == expected_cols / 32,
                "{base}: MXFP4 shapes {:?} / {:?} do not match cols={expected_cols}",
                wm.shape,
                sm.shape
            );
            let w_raw = r.ckpt.read(&w_name)?;
            let s_raw = r.ckpt.read(&s_name)?;
            let words: Vec<u32> = w_raw
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            let total_bytes = expected_rows * (expected_cols / 32) * MXFP4_BLOCK_BYTES;
            let buf = r.ctx.new_buffer(total_bytes)?;
            // SAFETY: freshly allocated shared buffer of exact total_bytes.
            let dst = unsafe {
                core::slice::from_raw_parts_mut(
                    buf.contents().as_ptr().cast::<u8>(),
                    total_bytes,
                )
            };
            repack_mlx_mxfp4_to_ggml(&words, &s_raw, dst)?;
            r.buffers.push(buf.clone());
            let t = Tensor::from_buffer(buf, &[total_bytes], DType::I8)?;
            return QWeight::new(t, GgmlType::Mxfp4, expected_cols, expected_rows);
        }
    }
    r.qweight(base, expected_cols, expected_rows)
}

/// Loads and validates a hash layer's `tid2eid` table (`I32 [vocab, k]`).
fn load_tid2eid(
    r: &mut MlxReader<'_>,
    base: &str,
    vocab: usize,
    k: usize,
    n_expert: usize,
) -> Result<QWeight> {
    let name = if r.has(&format!("{base}.weight")) {
        format!("{base}.weight")
    } else {
        base.to_string()
    };
    let meta = r.meta(&name)?;
    let numel: usize = meta.shape.iter().product();
    ensure!(numel == vocab * k, "{name}: has {numel} elems, expected {vocab} * {k}");
    let raw = if matches!(meta.dtype, SafetensorsDType::Other(_)) {
        read_raw_bytes(meta)?
    } else {
        r.ckpt.read(&name)?
    };
    let ids: Vec<i32> = match &meta.dtype {
        SafetensorsDType::Other(s) if s == "I32" => raw
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        SafetensorsDType::U32 => raw
            .chunks_exact(4)
            .map(|b| {
                i32::try_from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .context("tid2eid entry exceeds i32")
            })
            .collect::<Result<_>>()?,
        SafetensorsDType::I64 => raw
            .chunks_exact(8)
            .map(|b| {
                i32::try_from(i64::from_le_bytes([
                    b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                ]))
                .context("tid2eid entry exceeds i32")
            })
            .collect::<Result<_>>()?,
        other => bail!("{name}: unsupported tid2eid dtype {other:?}"),
    };
    if let Some((pos, &e)) = ids
        .iter()
        .enumerate()
        .find(|&(_, &e)| usize::try_from(e).map_or(true, |idx| idx >= n_expert))
    {
        bail!("{name}: token {} names expert {e}, outside 0..{n_expert}", pos / k);
    }
    let t = r.alloc_bytes(bytemuck::cast_slice(&ids), &[vocab * k], DType::U32)?;
    QWeight::new(t, GgmlType::I32, k, vocab)
}

/// Loads a DeepSeek V4 Flash oMLX / MLX safetensors checkpoint directory.
pub fn load_model(ctx: &MetalContext, dir: &Path) -> Result<Ds4Model> {
    load_model_inner(ctx, dir, true)
}

/// [`load_model`] with optional full-shape validation (disabled only in small
/// synthetic unit tests).
pub(crate) fn load_model_inner(
    ctx: &MetalContext,
    dir: &Path,
    validate: bool,
) -> Result<Ds4Model> {
    let cfg_path = dir.join("config.json");
    let cfg_bytes = std::fs::read(&cfg_path)
        .with_context(|| format!("reading {}", cfg_path.display()))?;
    let cfg_val: serde_json::Value = serde_json::from_slice(&cfg_bytes)
        .with_context(|| format!("parsing {}", cfg_path.display()))?;
    let cfg = if validate {
        Config::from_config_json(&cfg_val)?
    } else {
        Config::from_config_json_unchecked(&cfg_val)?
    };
    let ckpt = Checkpoint::open(dir)?;
    let mut r = MlxReader::new(ctx, &ckpt, &cfg_val);

    let model_prefix = if r.has("language_model.model.embed_tokens.weight") {
        "language_model.model."
    } else if r.has("model.language_model.embed_tokens.weight") {
        "model.language_model."
    } else if r.has("model.embed_tokens.weight") {
        "model."
    } else {
        bail!("cannot find embed_tokens.weight in {}", dir.display());
    };
    let lm_head_base = if r.has("language_model.lm_head.weight") {
        "language_model.lm_head"
    } else if r.has("model.language_model.lm_head.weight") {
        "model.language_model.lm_head"
    } else if r.has("lm_head.weight") {
        "lm_head"
    } else {
        bail!("cannot find lm_head.weight in {}", dir.display());
    };

    let h = cfg.hidden;
    let embed = r.qweight(&format!("{model_prefix}embed_tokens"), h, cfg.vocab)?;
    ensure!(
        embed.mlx.is_some() || embed.ty == GgmlType::F16,
        "DeepSeek V4 MLX checkpoint {model_prefix}embed_tokens must be MLX-quantized \
         or F16 (got {:?})",
        embed.ty
    );
    let output = r.qweight(lm_head_base, h, cfg.vocab)?;
    let output_norm = r.tensor_f32(&format!("{model_prefix}norm.weight"), Some(h))?;
    let hc_head_prefix = format!("{model_prefix}hc_head");
    let out_hc = HcW {
        fn_w: r.hc_fn(&format!("{hc_head_prefix}.fn"), cfg.hc_dim(), cfg.n_hc)?,
        scale: r.hc_vec(&format!("{hc_head_prefix}.scale"), 1)?,
        base: r.hc_vec(&format!("{hc_head_prefix}.base"), cfg.n_hc)?,
    };

    let group_in = cfg.o_group_heads() * cfg.head_dim;
    let mut layers = Vec::with_capacity(cfg.n_layer);
    for il in 0..cfg.n_layer {
        let p = format!("{model_prefix}layers.{il}.");
        let attn_norm_name = if r.has(&format!("{p}attn_norm.weight")) {
            format!("{p}attn_norm.weight")
        } else {
            format!("{p}input_layernorm.weight")
        };
        let ffn_norm_name = if r.has(&format!("{p}ffn_norm.weight")) {
            format!("{p}ffn_norm.weight")
        } else {
            format!("{p}post_attention_layernorm.weight")
        };
        let attn_norm = r.tensor_f32(&attn_norm_name, Some(h))?;
        let ffn_norm = r.tensor_f32(&ffn_norm_name, Some(h))?;

        let side = |r: &mut MlxReader<'_>, kind: &str| -> Result<HcW> {
            let hp = format!("{p}{kind}_hc");
            Ok(HcW {
                fn_w: r.hc_fn(&format!("{hp}.fn"), cfg.hc_dim(), cfg.hc_mix())?,
                scale: r.hc_vec(&format!("{hp}.scale"), 3)?,
                base: r.hc_vec(&format!("{hp}.base"), cfg.hc_mix())?,
            })
        };
        let hc = [side(&mut r, "attn")?, side(&mut r, "ffn")?];

        let ap = format!("{p}attn");
        let q_a_norm_name = first_existing(
            &r,
            &[
                format!("{ap}.q_norm"),
                format!("{ap}.q_a_norm"),
                format!("{ap}.q_a_layernorm"),
            ],
            ".weight",
        )
        .with_context(|| format!("layer {il}: missing q_norm"))?;
        let kv_norm_name = first_existing(
            &r,
            &[
                format!("{ap}.kv_norm"),
                format!("{ap}.kv_a_norm"),
                format!("{ap}.kv_a_layernorm"),
            ],
            ".weight",
        )
        .with_context(|| format!("layer {il}: missing kv_norm"))?;
        let sinks_base =
            if r.has(&format!("{ap}.sinks")) || r.has(&format!("{ap}.sinks.weight")) {
                format!("{ap}.sinks")
            } else {
                format!("{ap}.attn_sinks")
            };

        let comp = if cfg.ratio(il) != 0 {
            Some(load_comp(
                &mut r,
                &[
                    format!("{ap}.compressor"),
                    format!("{ap}.attn_compressor"),
                    format!("{ap}.kv_compressor"),
                ],
                h,
                cfg.compress_lanes(il),
                cfg.head_dim,
                cfg.ratio(il),
            )?)
        } else {
            None
        };
        let indexer = if cfg.has_indexer(il) {
            let ix = format!("{ap}.indexer");
            let proj_base = if r.has(&format!("{ix}.weights_proj.weight")) {
                format!("{ix}.weights_proj")
            } else {
                format!("{ix}.proj")
            };
            Some(IndexerW {
                comp: load_comp(
                    &mut r,
                    &[format!("{ix}.compressor"), format!("{ap}.indexer_compressor")],
                    h,
                    cfg.compress_lanes(il),
                    cfg.indexer_dim,
                    cfg.ratio(il),
                )?,
                q_b: r.qweight(
                    &format!("{ix}.wq_b"),
                    cfg.q_lora,
                    cfg.indexer_heads * cfg.indexer_dim,
                )?,
                proj: r.qweight(&proj_base, h, cfg.indexer_heads)?,
            })
        } else {
            None
        };

        let fp = format!("{p}ffn");
        let is_hash = cfg.is_hash_layer(il);
        let bias = if !is_hash {
            Some(r.tensor_f32(
                &format!("{fp}.gate.e_score_correction_bias"),
                Some(cfg.n_expert),
            )?)
        } else {
            None
        };
        let hash = if is_hash {
            Some(load_tid2eid(
                &mut r,
                &format!("{fp}.gate.tid2eid"),
                cfg.vocab,
                cfg.n_expert_used,
                cfg.n_expert,
            )?)
        } else {
            None
        };

        let gate = load_switch_mlp_weight(
            &mut r,
            &format!("{fp}.switch_mlp.gate_proj"),
            h,
            cfg.n_expert * cfg.ff_expert,
        )?;
        let up = load_switch_mlp_weight(
            &mut r,
            &format!("{fp}.switch_mlp.up_proj"),
            h,
            cfg.n_expert * cfg.ff_expert,
        )?;
        let down = load_switch_mlp_weight(
            &mut r,
            &format!("{fp}.switch_mlp.down_proj"),
            cfg.ff_expert,
            cfg.n_expert * h,
        )?;
        let all_mlx = gate.mlx.is_some() && up.mlx.is_some() && down.mlx.is_some();
        let all_mxfp4 = gate.mlx.is_none()
            && up.mlx.is_none()
            && down.mlx.is_none()
            && gate.ty == GgmlType::Mxfp4
            && up.ty == GgmlType::Mxfp4
            && down.ty == GgmlType::Mxfp4;
        ensure!(
            all_mlx || all_mxfp4,
            "layer {il}: switch_mlp gate/up/down must all be MLX-quantized or all MXFP4 \
             (got {:?}/{:?}/{:?}, mlx={}/{}/{})",
            gate.ty,
            up.ty,
            down.ty,
            gate.mlx.is_some(),
            up.mlx.is_some(),
            down.mlx.is_some()
        );
        layers.push(LayerW {
            attn_norm,
            ffn_norm,
            hc,
            q_a: r.qweight(&format!("{ap}.wq_a"), h, cfg.q_lora)?,
            q_a_norm: r
                .tensor_f32(&format!("{q_a_norm_name}.weight"), Some(cfg.q_lora))?,
            q_b: r.qweight(&format!("{ap}.wq_b"), cfg.q_lora, cfg.q_dim())?,
            kv: r.qweight(&format!("{ap}.wkv"), h, cfg.head_dim)?,
            kv_norm: r
                .tensor_f32(&format!("{kv_norm_name}.weight"), Some(cfg.head_dim))?,
            sinks: tensor_f32_opt_weight(&mut r, &sinks_base, cfg.n_head)?,
            out_a: r.qweight(
                &format!("{ap}.wo_a"),
                group_in,
                cfg.o_groups * cfg.o_lora,
            )?,
            out_b: r.qweight(&format!("{ap}.wo_b"), cfg.o_groups * cfg.o_lora, h)?,
            comp,
            indexer,
            router: r.qweight(&format!("{fp}.gate"), h, cfg.n_expert)?,
            bias,
            hash,
            gate,
            up,
            down,
            sh_gate: r.qweight(
                &format!("{fp}.shared_experts.gate_proj"),
                h,
                cfg.ff_expert,
            )?,
            sh_up: r.qweight(
                &format!("{fp}.shared_experts.up_proj"),
                h,
                cfg.ff_expert,
            )?,
            sh_down: r.qweight(
                &format!("{fp}.shared_experts.down_proj"),
                cfg.ff_expert,
                h,
            )?,
        });
    }

    let checkpoint_id = dir_checkpoint_id(dir, &cfg_bytes)?;
    #[cfg(target_os = "linux")]
    let checkpoint_id =
        format!("{checkpoint_id}-mu{}-m8{}", ctx.matrix_units(), ctx.matrix8_f16());

    let stop_ids = super::tokenizer::stop_ids_from_dir(dir, &cfg);
    let gguf = empty_gguf()?;
    let extra_buffers = r.buffers;
    Ok(Ds4Model::from_mlx_parts(
        cfg,
        checkpoint_id,
        gguf,
        extra_buffers,
        Some(stop_ids),
        layers,
        embed,
        output,
        output_norm,
        out_hc,
    ))
}

#[cfg(test)]
#[path = "../../tests/unit/deepseek4/mlx.rs"]
mod tests;
