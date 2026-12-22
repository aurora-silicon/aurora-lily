//! Native oMLX / MLX safetensors checkpoint loader helpers for DeepSeek V4
//! Flash (`Jundot/DeepSeek-V4-Flash-0731-oQ4e-mtp`, `model_type: "deepseek_v4"`).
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

use anyhow::{Result, ensure};
use rayon::prelude::*;

use super::config::Config;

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

#[cfg(test)]
#[path = "../../tests/unit/deepseek4/mlx.rs"]
mod tests;
