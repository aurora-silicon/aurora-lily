//! Native oMLX / MLX safetensors metadata and GDN value-head permutation
//! helpers for Qwen3.5 and Qwen3.6 dense and MoE models.
//!
//! GDN value heads are reordered losslessly from HF/MLX grouped order
//! (`h / (Hv / Hk)`) to `qwen36.comp`'s tiled order (`h % Hk`) directly on
//! packed row/column slices (bit-exact across all affine bit widths, group
//! sizes, and MXFP8). Execution runs through [`crate::graph_ir`].

use std::path::Path;

use anyhow::{Context, Result, ensure};

use super::config::{Config, is_mlx_model_type};

/// Returns `true` when `dir` looks like a Qwen3.5/3.6 MLX / oMLX safetensors
/// directory (`config.json` with a supported `model_type` plus an index or
/// single `model.safetensors`).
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
    val.get("model_type")
        .or_else(|| val.get("text_config").and_then(|t| t.get("model_type")))
        .and_then(|v| v.as_str())
        .is_some_and(is_mlx_model_type)
}

/// Reads and validates an MLX / oMLX Qwen3.5/3.6 checkpoint's `config.json`.
pub fn mlx_config(dir: &Path) -> Result<serde_json::Value> {
    let path = dir.join("config.json");
    let bytes =
        std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let val: serde_json::Value = serde_json::from_slice(&bytes)
        .with_context(|| format!("parsing {}", path.display()))?;
    Config::from_mlx_json(&val)?;
    Ok(val)
}

/// Derives the served model id for an MLX / oMLX Qwen3.5/3.6 directory.
pub fn served_id(dir: &Path) -> &'static str {
    let is_moe = Config::from_mlx_dir(dir).is_ok_and(|c| c.is_moe());
    if is_moe {
        return "qwen3.6-35b-a3b";
    }
    let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("qwen3.5");
    let mut id = String::new();
    for c in name.chars().flat_map(char::to_lowercase) {
        if c.is_ascii_alphanumeric() || c == '.' {
            id.push(c);
        } else if !id.is_empty() && !id.ends_with('-') {
            id.push('-');
        }
    }
    let id = id.trim_end_matches('-');
    if id.is_empty() { "qwen3.5" } else { Box::leak(id.to_string().into_boxed_str()) }
}

/// Maps a destination tiled value-head index `dst_h` (key head `dst_h % k_heads`)
/// back to its source grouped HF/MLX index (key head `src_h / (v_heads / k_heads)`).
pub(crate) fn v_head_src(dst_h: usize, k_heads: usize, v_heads: usize) -> usize {
    let v_per_k = v_heads / k_heads;
    let k = dst_h % k_heads;
    let v = dst_h / k_heads;
    k * v_per_k + v
}

/// Reorders `[prefix | v_heads * head_dim]` rows of `row_bytes` each from
/// grouped HF/MLX order to tiled `qwen36.comp` order.
pub(crate) fn permute_head_rows_bytes(
    src: &[u8],
    total_rows: usize,
    row_bytes: usize,
    start_row: usize,
    k_heads: usize,
    v_heads: usize,
    head_dim: usize,
) -> Result<Vec<u8>> {
    let v_rows = v_heads * head_dim;
    ensure!(
        start_row + v_rows == total_rows,
        "head row permute: start_row ({start_row}) + {v_rows} != total_rows ({total_rows})"
    );
    ensure!(
        src.len() == total_rows * row_bytes,
        "head row permute: buffer length {} != expected {}",
        src.len(),
        total_rows * row_bytes
    );
    if v_heads == k_heads {
        return Ok(src.to_vec());
    }
    ensure!(
        k_heads > 0 && v_heads.is_multiple_of(k_heads),
        "head row permute: {v_heads} value heads not divisible by {k_heads} key heads"
    );
    let mut dst = vec![0u8; src.len()];
    let prefix_bytes = start_row * row_bytes;
    dst[..prefix_bytes].copy_from_slice(&src[..prefix_bytes]);
    let head_bytes = head_dim * row_bytes;
    for t in 0..v_heads {
        let g = v_head_src(t, k_heads, v_heads);
        let s_off = prefix_bytes + g * head_bytes;
        let d_off = prefix_bytes + t * head_bytes;
        dst[d_off..d_off + head_bytes].copy_from_slice(&src[s_off..s_off + head_bytes]);
    }
    Ok(dst)
}

/// Reorders `v_heads` contiguous column blocks of `head_bytes` bytes each
/// within every row of length `v_heads * head_bytes` from grouped HF/MLX order
/// to tiled `qwen36.comp` order.
pub(crate) fn permute_head_cols_bytes(
    src: &[u8],
    rows: usize,
    k_heads: usize,
    v_heads: usize,
    head_bytes: usize,
) -> Result<Vec<u8>> {
    let row_bytes = v_heads * head_bytes;
    ensure!(
        src.len() == rows * row_bytes,
        "head col permute: buffer length {} != expected {}",
        src.len(),
        rows * row_bytes
    );
    if v_heads == k_heads {
        return Ok(src.to_vec());
    }
    ensure!(
        k_heads > 0 && v_heads.is_multiple_of(k_heads),
        "head col permute: {v_heads} value heads not divisible by {k_heads} key heads"
    );
    let mut dst = vec![0u8; src.len()];
    for r in 0..rows {
        let base = r * row_bytes;
        for t in 0..v_heads {
            let g = v_head_src(t, k_heads, v_heads);
            let s_off = base + g * head_bytes;
            let d_off = base + t * head_bytes;
            dst[d_off..d_off + head_bytes]
                .copy_from_slice(&src[s_off..s_off + head_bytes]);
        }
    }
    Ok(dst)
}

#[cfg(test)]
#[path = "../../tests/unit/qwen36/mlx.rs"]
mod tests;
