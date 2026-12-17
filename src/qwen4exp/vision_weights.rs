//! The vision tower's weights (`model.visual.*`), resident bf16 on the GPU
//! exactly as the converter copied them (`docs/qwen38-flash-next-checkpoint-format.md`).
//! Every shape is checked against `VisionConfig`, so a checkpoint whose
//! `config.json` and tensors disagree fails at load. Loading only: the
//! compute is `docs/architecture.md`, "The vision tower", and the layouts here are
//! the ones it will consume (`tools/reference/VISION.md`, "The tower").

use anyhow::{Result, bail, ensure};
use half::{bf16, f16};

use crate::gguf::{GgmlType, Gguf};
use crate::metal::MetalContext;
use crate::tensor::{DType, Tensor};
use crate::weights::{Loader, expect_shape};

use super::config::{VISION_PREFIX, VisionConfig};

/// One transformer block: pre-norm attention and pre-norm MLP, both
/// LayerNorm with bias, every projection with bias.
pub struct VisionBlockWeights {
    /// `[hidden]` each.
    pub norm1_w: Tensor,
    pub norm1_b: Tensor,
    /// `[3 * hidden, hidden]`: q | k | v rows.
    pub qkv_w: Tensor,
    /// `[3 * hidden]`.
    pub qkv_b: Tensor,
    /// `[hidden, hidden]`.
    pub proj_w: Tensor,
    pub proj_b: Tensor,
    pub norm2_w: Tensor,
    pub norm2_b: Tensor,
    /// `[intermediate, hidden]`.
    pub fc1_w: Tensor,
    pub fc1_b: Tensor,
    /// `[hidden, intermediate]`.
    pub fc2_w: Tensor,
    pub fc2_b: Tensor,
}

pub struct VisionWeights {
    /// The patch embedding's `Conv3d` weight `[hidden, C, T, P, P]` viewed as
    /// the `[hidden, C * T * P * P]` linear map it is when the kernel takes one
    /// step per patch. Row-major flattening of the trailing dims is the
    /// (C, T, H, W) order of a preprocessed pixel row, so this is a reshape of
    /// the checkpoint bytes, not a permutation.
    pub patch_proj_w: Tensor,
    /// `[hidden]`.
    pub patch_proj_b: Tensor,
    /// `[num_position_embeddings, hidden]`: the learned table, resampled to
    /// the image grid at run time.
    pub pos_embed: Tensor,
    pub blocks: Vec<VisionBlockWeights>,
    /// `[hidden]` each: the pre-shuffle LayerNorm of the merger.
    pub merger_norm_w: Tensor,
    pub merger_norm_b: Tensor,
    /// `[merge_dim, merge_dim]` with `merge_dim = hidden * merge * merge`.
    pub merger_fc1_w: Tensor,
    pub merger_fc1_b: Tensor,
    /// `[out_hidden, merge_dim]`: lands in the text model's hidden size.
    pub merger_fc2_w: Tensor,
    pub merger_fc2_b: Tensor,
    bytes: usize,
}

impl VisionWeights {
    /// GPU bytes the tower occupies.
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

/// Reads every tower tensor into GPU memory, checking dtype and shape.
pub(crate) fn load(loader: &Loader<'_>, v: &VisionConfig) -> Result<VisionWeights> {
    let h = v.hidden_size;
    let bytes = std::cell::Cell::new(0usize);
    let tensor = |name: &str, shape: &[usize]| -> Result<Tensor> {
        let full = format!("{VISION_PREFIX}{name}");
        let t = loader.tensor(&full)?;
        ensure!(
            t.dtype() == DType::BF16,
            "{full} is {:?}, expected BF16 (the tower is stored unquantized)",
            t.dtype()
        );
        expect_shape(&t, shape, &full)?;
        bytes.set(bytes.get() + t.byte_len());
        Ok(t)
    };

    let conv = tensor(
        "patch_embed.proj.weight",
        &[h, v.in_channels, v.temporal_patch_size, v.patch_size, v.patch_size],
    )?;
    let patch_proj_w = conv.view(0, &[h, v.patch_dim()])?;
    let patch_proj_b = tensor("patch_embed.proj.bias", &[h])?;
    let pos_embed = tensor("pos_embed.weight", &[v.num_position_embeddings, h])?;

    let mut blocks = Vec::with_capacity(v.depth);
    for i in 0..v.depth {
        let p = format!("blocks.{i}.");
        blocks.push(VisionBlockWeights {
            norm1_w: tensor(&format!("{p}norm1.weight"), &[h])?,
            norm1_b: tensor(&format!("{p}norm1.bias"), &[h])?,
            qkv_w: tensor(&format!("{p}attn.qkv.weight"), &[3 * h, h])?,
            qkv_b: tensor(&format!("{p}attn.qkv.bias"), &[3 * h])?,
            proj_w: tensor(&format!("{p}attn.proj.weight"), &[h, h])?,
            proj_b: tensor(&format!("{p}attn.proj.bias"), &[h])?,
            norm2_w: tensor(&format!("{p}norm2.weight"), &[h])?,
            norm2_b: tensor(&format!("{p}norm2.bias"), &[h])?,
            fc1_w: tensor(
                &format!("{p}mlp.linear_fc1.weight"),
                &[v.intermediate_size, h],
            )?,
            fc1_b: tensor(&format!("{p}mlp.linear_fc1.bias"), &[v.intermediate_size])?,
            fc2_w: tensor(
                &format!("{p}mlp.linear_fc2.weight"),
                &[h, v.intermediate_size],
            )?,
            fc2_b: tensor(&format!("{p}mlp.linear_fc2.bias"), &[h])?,
        });
    }

    let m = v.merge_dim();
    let merger_norm_w = tensor("merger.norm.weight", &[h])?;
    let merger_norm_b = tensor("merger.norm.bias", &[h])?;
    let merger_fc1_w = tensor("merger.linear_fc1.weight", &[m, m])?;
    let merger_fc1_b = tensor("merger.linear_fc1.bias", &[m])?;
    let merger_fc2_w = tensor("merger.linear_fc2.weight", &[v.out_hidden_size, m])?;
    let merger_fc2_b = tensor("merger.linear_fc2.bias", &[v.out_hidden_size])?;

    Ok(VisionWeights {
        patch_proj_w,
        patch_proj_b,
        pos_embed,
        blocks,
        merger_norm_w,
        merger_norm_b,
        merger_fc1_w,
        merger_fc1_b,
        merger_fc2_w,
        merger_fc2_b,
        bytes: bytes.get(),
    })
}

/// Decodes a BF16/F16/F32 GGUF tensor into host `bf16` values after validating
/// its exact ggml dimensions (`dims[0]` innermost).
fn read_gguf_bf16(g: &Gguf, name: &str, gguf_dims: &[u64]) -> Result<Vec<bf16>> {
    let info = g.require(name)?;
    ensure!(
        info.dims.as_slice() == gguf_dims,
        "mmproj {name} has GGUF dims {:?}, expected {gguf_dims:?}",
        info.dims
    );
    let len = usize::try_from(info.bytes)?;
    let raw = g.read_bytes(info.offset, len)?;
    let count: usize = gguf_dims
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
        .ok_or_else(|| {
            anyhow::anyhow!("mmproj {name} shape {gguf_dims:?} overflows usize")
        })?;
    match info.ty {
        GgmlType::Bf16 => {
            ensure!(raw.len() == count * 2, "mmproj {name} byte length mismatch");
            Ok(raw.chunks_exact(2).map(|b| bf16::from_le_bytes([b[0], b[1]])).collect())
        }
        GgmlType::F16 => {
            ensure!(raw.len() == count * 2, "mmproj {name} byte length mismatch");
            Ok(raw
                .chunks_exact(2)
                .map(|b| bf16::from_f32(f16::from_le_bytes([b[0], b[1]]).to_f32()))
                .collect())
        }
        GgmlType::F32 => {
            ensure!(raw.len() == count * 4, "mmproj {name} byte length mismatch");
            Ok(raw
                .chunks_exact(4)
                .map(|b| bf16::from_f32(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
                .collect())
        }
        other => bail!(
            "mmproj {name} has unsupported dtype {other:?} (expected BF16, F16 or F32)"
        ),
    }
}

/// Validates from the GGUF tensor table (without reading tensor payloads) that
/// every required vision tower tensor exists with the exact dims and a
/// supported floating-point dtype (`BF16`, `F16`, or `F32`) accepted by
/// [`load_gguf`].
pub(crate) fn validate_gguf_tensors(g: &Gguf, v: &VisionConfig) -> Result<()> {
    let h = v.hidden_size as u64;
    let inter = v.intermediate_size as u64;
    let m = v.merge_dim() as u64;
    let out_h = v.out_hidden_size as u64;
    let patch_dims = [
        v.patch_size as u64,
        v.patch_size as u64,
        v.in_channels as u64,
        h,
    ];
    let check = |name: &str, expected_dims: &[u64]| -> Result<()> {
        let info = g.require(name)?;
        ensure!(
            info.dims.as_slice() == expected_dims,
            "mmproj {name} has GGUF dims {:?}, expected {expected_dims:?}",
            info.dims
        );
        ensure!(
            matches!(info.ty, GgmlType::Bf16 | GgmlType::F16 | GgmlType::F32),
            "mmproj {name} has unsupported dtype {:?} (expected BF16, F16 or F32)",
            info.ty
        );
        Ok(())
    };
    check("v.patch_embd.weight", &patch_dims)?;
    check("v.patch_embd.weight.1", &patch_dims)?;
    check("v.patch_embd.bias", &[h])?;
    check("v.position_embd.weight", &[h, v.num_position_embeddings as u64])?;
    for i in 0..v.depth {
        let p = format!("v.blk.{i}.");
        check(&format!("{p}ln1.weight"), &[h])?;
        check(&format!("{p}ln1.bias"), &[h])?;
        check(&format!("{p}attn_qkv.weight"), &[h, 3 * h])?;
        check(&format!("{p}attn_qkv.bias"), &[3 * h])?;
        check(&format!("{p}attn_out.weight"), &[h, h])?;
        check(&format!("{p}attn_out.bias"), &[h])?;
        check(&format!("{p}ln2.weight"), &[h])?;
        check(&format!("{p}ln2.bias"), &[h])?;
        check(&format!("{p}ffn_up.weight"), &[h, inter])?;
        check(&format!("{p}ffn_up.bias"), &[inter])?;
        check(&format!("{p}ffn_down.weight"), &[inter, h])?;
        check(&format!("{p}ffn_down.bias"), &[h])?;
    }
    check("v.post_ln.weight", &[h])?;
    check("v.post_ln.bias", &[h])?;
    check("mm.0.weight", &[m, m])?;
    check("mm.0.bias", &[m])?;
    check("mm.2.weight", &[m, out_h])?;
    check("mm.2.bias", &[out_h])?;
    Ok(())
}

/// Reads every tower tensor from a llama.cpp `qwen3vl_merger` `mmproj` GGUF
/// into GPU BF16 tensors, checking every shape against `v`. Supports
/// `mmproj-BF16.gguf`, `mmproj-F16.gguf`, and `mmproj-F32.gguf`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn load_gguf(
    ctx: &MetalContext,
    g: &Gguf,
    v: &VisionConfig,
) -> Result<VisionWeights> {
    load_gguf_in(ctx, g, v, false)
}

/// Like [`load_gguf`], placing the vision tower weights in GPU-addressable
/// host-visible system RAM when `host_spill` is true on a discrete GPU.
pub(crate) fn load_gguf_in(
    ctx: &MetalContext,
    g: &Gguf,
    v: &VisionConfig,
    host_spill: bool,
) -> Result<VisionWeights> {
    let h = v.hidden_size;
    let inter = v.intermediate_size;
    let m = v.merge_dim();
    let bytes = std::cell::Cell::new(0usize);
    let make_bf16 = |raw: &[u8], shape: &[usize]| -> Result<Tensor> {
        if host_spill {
            Tensor::from_bytes_host(ctx, raw, shape, DType::BF16)
        } else {
            Tensor::from_bytes(ctx, raw, shape, DType::BF16)
        }
    };

    let load_tensor =
        |name: &str, gguf_dims: &[u64], shape: &[usize]| -> Result<Tensor> {
            let info = g.require(name)?;
            ensure!(
                info.dims.as_slice() == gguf_dims,
                "mmproj {name} has GGUF dims {:?}, expected {gguf_dims:?}",
                info.dims
            );
            let t = if info.ty == GgmlType::Bf16 {
                let len = usize::try_from(info.bytes)?;
                let raw = g.read_bytes(info.offset, len)?;
                make_bf16(&raw, shape)?
            } else {
                let vals = read_gguf_bf16(g, name, gguf_dims)?;
                make_bf16(bytemuck::cast_slice(&vals), shape)?
            };
            bytes.set(bytes.get() + t.byte_len());
            Ok(t)
        };

    // llama.cpp splits the 5D Conv3d patch embedding [H, C, T=2, P, P] into two
    // 4D GGUF tensors [P, P, C, H] (t = 0 and t = 1). Interleave them per (o, c)
    // back into row-major [H, C, 2, P, P] flattened as [H, C * 2 * P * P].
    let patch_dims =
        [v.patch_size as u64, v.patch_size as u64, v.in_channels as u64, h as u64];
    let t0 = read_gguf_bf16(g, "v.patch_embd.weight", &patch_dims)?;
    let t1 = read_gguf_bf16(g, "v.patch_embd.weight.1", &patch_dims)?;
    let pp = v.patch_size * v.patch_size;
    let mut packed = Vec::with_capacity(h * v.patch_dim());
    for o in 0..h {
        for c in 0..v.in_channels {
            let base = (o * v.in_channels + c) * pp;
            packed.extend_from_slice(&t0[base..base + pp]);
            packed.extend_from_slice(&t1[base..base + pp]);
        }
    }
    let patch_proj_w = make_bf16(bytemuck::cast_slice(&packed), &[h, v.patch_dim()])?;
    bytes.set(bytes.get() + patch_proj_w.byte_len());

    let patch_proj_b = load_tensor("v.patch_embd.bias", &[h as u64], &[h])?;
    let pos_embed = load_tensor(
        "v.position_embd.weight",
        &[h as u64, v.num_position_embeddings as u64],
        &[v.num_position_embeddings, h],
    )?;

    let mut blocks = Vec::with_capacity(v.depth);
    for i in 0..v.depth {
        let p = format!("v.blk.{i}.");
        blocks.push(VisionBlockWeights {
            norm1_w: load_tensor(&format!("{p}ln1.weight"), &[h as u64], &[h])?,
            norm1_b: load_tensor(&format!("{p}ln1.bias"), &[h as u64], &[h])?,
            qkv_w: load_tensor(
                &format!("{p}attn_qkv.weight"),
                &[h as u64, (3 * h) as u64],
                &[3 * h, h],
            )?,
            qkv_b: load_tensor(
                &format!("{p}attn_qkv.bias"),
                &[(3 * h) as u64],
                &[3 * h],
            )?,
            proj_w: load_tensor(
                &format!("{p}attn_out.weight"),
                &[h as u64, h as u64],
                &[h, h],
            )?,
            proj_b: load_tensor(&format!("{p}attn_out.bias"), &[h as u64], &[h])?,
            norm2_w: load_tensor(&format!("{p}ln2.weight"), &[h as u64], &[h])?,
            norm2_b: load_tensor(&format!("{p}ln2.bias"), &[h as u64], &[h])?,
            fc1_w: load_tensor(
                &format!("{p}ffn_up.weight"),
                &[h as u64, inter as u64],
                &[inter, h],
            )?,
            fc1_b: load_tensor(&format!("{p}ffn_up.bias"), &[inter as u64], &[inter])?,
            fc2_w: load_tensor(
                &format!("{p}ffn_down.weight"),
                &[inter as u64, h as u64],
                &[h, inter],
            )?,
            fc2_b: load_tensor(&format!("{p}ffn_down.bias"), &[h as u64], &[h])?,
        });
    }

    let merger_norm_w = load_tensor("v.post_ln.weight", &[h as u64], &[h])?;
    let merger_norm_b = load_tensor("v.post_ln.bias", &[h as u64], &[h])?;
    let merger_fc1_w = load_tensor("mm.0.weight", &[m as u64, m as u64], &[m, m])?;
    let merger_fc1_b = load_tensor("mm.0.bias", &[m as u64], &[m])?;
    let merger_fc2_w = load_tensor(
        "mm.2.weight",
        &[m as u64, v.out_hidden_size as u64],
        &[v.out_hidden_size, m],
    )?;
    let merger_fc2_b =
        load_tensor("mm.2.bias", &[v.out_hidden_size as u64], &[v.out_hidden_size])?;

    Ok(VisionWeights {
        patch_proj_w,
        patch_proj_b,
        pos_embed,
        blocks,
        merger_norm_w,
        merger_norm_b,
        merger_fc1_w,
        merger_fc1_b,
        merger_fc2_w,
        merger_fc2_b,
        bytes: bytes.get(),
    })
}

#[cfg(test)]
#[path = "../../tests/unit/qwen4exp/vision_weights.rs"]
mod tests;
