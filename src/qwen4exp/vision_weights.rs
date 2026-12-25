//! The vision tower's weights (`model.visual.*` or `vision_tower.*`),
//! resident on the GPU in either BF16 (`docs/qwen38-flash-next-checkpoint-format.md`)
//! or MLX affine-quantized (`*.weight` + `*.scales` + `*.biases`) form.
//! Every shape is checked against `VisionConfig`, so a checkpoint whose
//! `config.json` and tensors disagree fails at load.

use anyhow::{Context as _, Result, bail, ensure};
use half::{bf16, f16};

use crate::gguf::{GgmlType, Gguf};
use crate::metal::MetalContext;
use crate::safetensors::SafetensorsDType;
use crate::tensor::{DType, Tensor};
use crate::weights::{Loader, QuantWeights, expect_shape, infer_affine_bits};

use super::config::{OMLX_VISION_PREFIX, VISION_PREFIX, VisionConfig};

/// One linear layer's weight matrix in the vision tower: either resident BF16
/// `[out, in]` or MLX affine-quantized (`U32` codes + `BF16` scales/biases).
pub enum VisionLinearWeight {
    Bf16(Tensor),
    Affine(QuantWeights),
}

impl VisionLinearWeight {
    pub fn out_features(&self) -> usize {
        match self {
            Self::Bf16(t) => t.shape()[0],
            Self::Affine(q) => q.out_features(),
        }
    }

    pub fn in_features(&self) -> usize {
        match self {
            Self::Bf16(t) => t.shape()[1],
            Self::Affine(q) => q.in_features(),
        }
    }

    /// Logical `[out_features, in_features]` shape.
    pub fn shape(&self) -> [usize; 2] {
        [self.out_features(), self.in_features()]
    }

    /// Resident GPU byte footprint.
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Bf16(t) => t.byte_len(),
            Self::Affine(q) => {
                q.codes.byte_len() + q.scales.byte_len() + q.biases.byte_len()
            }
        }
    }

    pub fn bf16(&self) -> Option<&Tensor> {
        match self {
            Self::Bf16(t) => Some(t),
            Self::Affine(_) => None,
        }
    }

    pub fn affine(&self) -> Option<&QuantWeights> {
        match self {
            Self::Bf16(_) => None,
            Self::Affine(q) => Some(q),
        }
    }

    pub fn is_quantized(&self) -> bool {
        matches!(self, Self::Affine(_))
    }

    /// Reads the logical `[out, in]` matrix into host `f32`, dequantizing
    /// affine weights in `f32` (`w = scale * q + bias`).
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        match self {
            Self::Bf16(t) => t.to_f32(),
            Self::Affine(q) => dequant_affine_host(q),
        }
    }
}

/// Allows unquantized BF16 callers (such as `graph_ir::vision`) to borrow a
/// [`VisionLinearWeight`] as `&Tensor` without changing their call sites. For
/// `Affine` weights this borrows the packed `codes` tensor (so buffer inventory
/// sees the resident allocation, and BF16-only kernels reject the `U32` dtype
/// cleanly rather than panicking).
impl std::ops::Deref for VisionLinearWeight {
    type Target = Tensor;

    fn deref(&self) -> &Tensor {
        match self {
            Self::Bf16(t) => t,
            Self::Affine(q) => &q.codes,
        }
    }
}

/// CPU reference dequantization of an MLX affine-quantized matrix.
fn dequant_affine_host(q: &QuantWeights) -> Result<Vec<f32>> {
    let out_f = q.out_features();
    let in_f = q.in_features();
    let packed_cols = q.codes.shape()[1];
    let groups = in_f / q.group_size;
    let codes = q.codes.to_u32()?;
    let scales = q.scales.to_f32()?;
    let biases = q.biases.to_f32()?;
    let mask = (1u32 << q.bits) - 1;
    let mut out = vec![0.0f32; out_f * in_f];
    for r in 0..out_f {
        let c_row = &codes[r * packed_cols..(r + 1) * packed_cols];
        let s_row = &scales[r * groups..(r + 1) * groups];
        let b_row = &biases[r * groups..(r + 1) * groups];
        for col in 0..in_f {
            let bit_pos = col * q.bits;
            let w_idx = bit_pos / 32;
            let bit_off = bit_pos % 32;
            let mut code = (c_row[w_idx] >> bit_off) & mask;
            if bit_off + q.bits > 32 {
                code |= (c_row[w_idx + 1] << (32 - bit_off)) & mask;
            }
            let g = col / q.group_size;
            out[r * in_f + col] = (code as f32).mul_add(s_row[g], b_row[g]);
        }
    }
    Ok(out)
}

/// One transformer block: pre-norm attention and pre-norm MLP, both
/// LayerNorm with bias, every projection with bias.
pub struct VisionBlockWeights {
    /// `[hidden]` each.
    pub norm1_w: Tensor,
    pub norm1_b: Tensor,
    /// `[3 * hidden, hidden]`: q | k | v rows.
    pub qkv_w: VisionLinearWeight,
    /// `[3 * hidden]`.
    pub qkv_b: Tensor,
    /// `[hidden, hidden]`.
    pub proj_w: VisionLinearWeight,
    pub proj_b: Tensor,
    pub norm2_w: Tensor,
    pub norm2_b: Tensor,
    /// `[intermediate, hidden]`.
    pub fc1_w: VisionLinearWeight,
    pub fc1_b: Tensor,
    /// `[hidden, intermediate]`.
    pub fc2_w: VisionLinearWeight,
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
    pub merger_fc1_w: VisionLinearWeight,
    pub merger_fc1_b: Tensor,
    /// `[out_hidden, merge_dim]`: lands in the text model's hidden size.
    pub merger_fc2_w: VisionLinearWeight,
    pub merger_fc2_b: Tensor,
    pub(crate) bytes: usize,
}

impl VisionWeights {
    /// GPU bytes the tower occupies.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Whether any linear projection in the tower uses affine quantization.
    pub fn has_quantized_weights(&self) -> bool {
        self.max_quantized_numel() > 0
    }

    /// Largest logical `out * in` element count across all quantized linear
    /// weights (0 when every linear weight is resident BF16).
    pub fn max_quantized_numel(&self) -> usize {
        let mut max_n = 0usize;
        let mut consider = |w: &VisionLinearWeight| {
            if w.is_quantized() {
                max_n = max_n.max(w.out_features() * w.in_features());
            }
        };
        for b in &self.blocks {
            consider(&b.qkv_w);
            consider(&b.proj_w);
            consider(&b.fc1_w);
            consider(&b.fc2_w);
        }
        consider(&self.merger_fc1_w);
        consider(&self.merger_fc2_w);
        max_n
    }
}

/// Loads one vision linear projection: auto-detects MLX affine quantization
/// (`{full_base}.scales` present alongside `U32` `{full_base}.weight` and
/// `{full_base}.biases`) vs unquantized BF16/F16 `{full_base}.weight`.
fn load_linear(
    loader: &Loader<'_>,
    full_base: &str,
    out_features: usize,
    in_features: usize,
) -> Result<VisionLinearWeight> {
    let w_name = format!("{full_base}.weight");
    let s_name = format!("{full_base}.scales");
    let b_name = format!("{full_base}.biases");
    if let Some(sm) = loader.checkpoint().meta(&s_name) {
        let wm = loader
            .checkpoint()
            .meta(&w_name)
            .with_context(|| format!("tensor {w_name} not in checkpoint"))?;
        let bm = loader
            .checkpoint()
            .meta(&b_name)
            .with_context(|| format!("tensor {b_name} not in checkpoint"))?;
        ensure!(
            wm.dtype == SafetensorsDType::U32,
            "{w_name} is {:?}, expected U32 packed affine codes",
            wm.dtype
        );
        ensure!(
            matches!(sm.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16)
                && matches!(bm.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16),
            "{full_base} scales/biases must be BF16 or F16, got {:?}/{:?}",
            sm.dtype,
            bm.dtype
        );
        ensure!(
            wm.shape.len() == 2 && wm.shape[0] == out_features,
            "{w_name} shape {:?} != expected [{out_features}, packed_cols]",
            wm.shape
        );
        let packed_cols = wm.shape[1];
        let bits = infer_affine_bits(packed_cols, in_features).with_context(|| {
            format!(
                "cannot infer affine bit width for {w_name} ({packed_cols} packed cols, in={in_features})"
            )
        })?;
        ensure!(
            sm.shape.len() == 2 && sm.shape[0] == out_features && bm.shape == sm.shape,
            "{full_base} scales {:?} / biases {:?} mismatch [{out_features}, groups]",
            sm.shape,
            bm.shape
        );
        let groups = sm.shape[1];
        ensure!(
            groups > 0 && in_features.is_multiple_of(groups),
            "{full_base}: in_features {in_features} not divisible by scale cols {groups}"
        );
        let group_size = in_features / groups;
        ensure!(
            group_size.is_power_of_two() && group_size >= 8,
            "{full_base}: inferred group size {group_size} must be a power of 2 >= 8"
        );
        let codes = loader.tensor(&w_name)?;
        let scales = loader.tensor_bf16(&s_name)?;
        let biases = loader.tensor_bf16(&b_name)?;
        Ok(VisionLinearWeight::Affine(QuantWeights {
            codes,
            scales,
            biases,
            group_size,
            bits,
            lora: None,
        }))
    } else {
        let meta = loader
            .checkpoint()
            .meta(&w_name)
            .with_context(|| format!("tensor {w_name} not in checkpoint"))?;
        ensure!(
            matches!(meta.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16),
            "{w_name} is {:?}, expected BF16/F16 (or affine U32 with .scales/.biases)",
            meta.dtype
        );
        let t = loader.tensor_bf16(&w_name)?;
        expect_shape(&t, &[out_features, in_features], &w_name)?;
        Ok(VisionLinearWeight::Bf16(t))
    }
}

/// Reads every tower tensor into GPU memory, checking dtype and shape.
/// Supports both unquantized BF16/F16 checkpoints and MLX affine-quantized
/// vision towers (`*.weight` + `*.scales` + `*.biases` per linear layer),
/// under either `model.visual.` or `vision_tower.`.
pub(crate) fn load(loader: &Loader<'_>, v: &VisionConfig) -> Result<VisionWeights> {
    let prefix = if loader
        .checkpoint()
        .meta(&format!("{VISION_PREFIX}patch_embed.proj.weight"))
        .is_some()
    {
        VISION_PREFIX
    } else if loader
        .checkpoint()
        .meta(&format!("{OMLX_VISION_PREFIX}patch_embed.proj.weight"))
        .is_some()
    {
        OMLX_VISION_PREFIX
    } else {
        VISION_PREFIX
    };

    let h = v.hidden_size;
    let bytes = std::cell::Cell::new(0usize);
    let tensor = |name: &str, shape: &[usize]| -> Result<Tensor> {
        let full = format!("{prefix}{name}");
        let meta = loader
            .checkpoint()
            .meta(&full)
            .with_context(|| format!("tensor {full} not in checkpoint"))?;
        ensure!(
            matches!(meta.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16),
            "{full} is {:?}, expected BF16 or F16",
            meta.dtype
        );
        let t = loader.tensor_bf16(&full)?;
        expect_shape(&t, shape, &full)?;
        bytes.set(bytes.get() + t.byte_len());
        Ok(t)
    };
    let linear =
        |base: &str, out_f: usize, in_f: usize| -> Result<VisionLinearWeight> {
            let full = format!("{prefix}{base}");
            let w = load_linear(loader, &full, out_f, in_f)?;
            bytes.set(bytes.get() + w.byte_len());
            Ok(w)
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
            qkv_w: linear(&format!("{p}attn.qkv"), 3 * h, h)?,
            qkv_b: tensor(&format!("{p}attn.qkv.bias"), &[3 * h])?,
            proj_w: linear(&format!("{p}attn.proj"), h, h)?,
            proj_b: tensor(&format!("{p}attn.proj.bias"), &[h])?,
            norm2_w: tensor(&format!("{p}norm2.weight"), &[h])?,
            norm2_b: tensor(&format!("{p}norm2.bias"), &[h])?,
            fc1_w: linear(&format!("{p}mlp.linear_fc1"), v.intermediate_size, h)?,
            fc1_b: tensor(&format!("{p}mlp.linear_fc1.bias"), &[v.intermediate_size])?,
            fc2_w: linear(&format!("{p}mlp.linear_fc2"), h, v.intermediate_size)?,
            fc2_b: tensor(&format!("{p}mlp.linear_fc2.bias"), &[h])?,
        });
    }

    let m = v.merge_dim();
    let merger_norm_w = tensor("merger.norm.weight", &[h])?;
    let merger_norm_b = tensor("merger.norm.bias", &[h])?;
    let merger_fc1_w = linear("merger.linear_fc1", m, m)?;
    let merger_fc1_b = tensor("merger.linear_fc1.bias", &[m])?;
    let merger_fc2_w = linear("merger.linear_fc2", v.out_hidden_size, m)?;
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
    let patch_dims =
        [v.patch_size as u64, v.patch_size as u64, v.in_channels as u64, h];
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
pub(crate) fn load_gguf(
    ctx: &MetalContext,
    g: &Gguf,
    v: &VisionConfig,
) -> Result<VisionWeights> {
    let h = v.hidden_size;
    let inter = v.intermediate_size;
    let m = v.merge_dim();
    let bytes = std::cell::Cell::new(0usize);

    let load_tensor = |name: &str,
                       gguf_dims: &[u64],
                       shape: &[usize]|
     -> Result<Tensor> {
        let info = g.require(name)?;
        ensure!(
            info.dims.as_slice() == gguf_dims,
            "mmproj {name} has GGUF dims {:?}, expected {gguf_dims:?}",
            info.dims
        );
        let t = if info.ty == GgmlType::Bf16 {
            let len = usize::try_from(info.bytes)?;
            let raw = g.read_bytes(info.offset, len)?;
            Tensor::from_bytes(ctx, &raw, shape, DType::BF16)?
        } else {
            let vals = read_gguf_bf16(g, name, gguf_dims)?;
            Tensor::from_bytes(ctx, bytemuck::cast_slice(&vals), shape, DType::BF16)?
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
    let patch_proj_w = Tensor::from_bytes(
        ctx,
        bytemuck::cast_slice(&packed),
        &[h, v.patch_dim()],
        DType::BF16,
    )?;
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
            qkv_w: VisionLinearWeight::Bf16(load_tensor(
                &format!("{p}attn_qkv.weight"),
                &[h as u64, (3 * h) as u64],
                &[3 * h, h],
            )?),
            qkv_b: load_tensor(
                &format!("{p}attn_qkv.bias"),
                &[(3 * h) as u64],
                &[3 * h],
            )?,
            proj_w: VisionLinearWeight::Bf16(load_tensor(
                &format!("{p}attn_out.weight"),
                &[h as u64, h as u64],
                &[h, h],
            )?),
            proj_b: load_tensor(&format!("{p}attn_out.bias"), &[h as u64], &[h])?,
            norm2_w: load_tensor(&format!("{p}ln2.weight"), &[h as u64], &[h])?,
            norm2_b: load_tensor(&format!("{p}ln2.bias"), &[h as u64], &[h])?,
            fc1_w: VisionLinearWeight::Bf16(load_tensor(
                &format!("{p}ffn_up.weight"),
                &[h as u64, inter as u64],
                &[inter, h],
            )?),
            fc1_b: load_tensor(&format!("{p}ffn_up.bias"), &[inter as u64], &[inter])?,
            fc2_w: VisionLinearWeight::Bf16(load_tensor(
                &format!("{p}ffn_down.weight"),
                &[inter as u64, h as u64],
                &[h, inter],
            )?),
            fc2_b: load_tensor(&format!("{p}ffn_down.bias"), &[h as u64], &[h])?,
        });
    }

    let merger_norm_w = load_tensor("v.post_ln.weight", &[h as u64], &[h])?;
    let merger_norm_b = load_tensor("v.post_ln.bias", &[h as u64], &[h])?;
    let merger_fc1_w = VisionLinearWeight::Bf16(load_tensor(
        "mm.0.weight",
        &[m as u64, m as u64],
        &[m, m],
    )?);
    let merger_fc1_b = load_tensor("mm.0.bias", &[m as u64], &[m])?;
    let merger_fc2_w = VisionLinearWeight::Bf16(load_tensor(
        "mm.2.weight",
        &[m as u64, v.out_hidden_size as u64],
        &[v.out_hidden_size, m],
    )?);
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
