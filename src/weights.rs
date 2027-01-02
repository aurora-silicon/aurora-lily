//! The checkpoint loader the architectures share: it maps tensor names onto
//! device tensors, reading each byte range straight into a shared-storage
//! Metal buffer, and holds the weight structs (affine packed
//! `{weight, scales, biases}` triples) the kernels consume. Every tensor in
//! the file must be consumed or explicitly skip-listed by the caller — a
//! name-scheme drift fails loudly at load instead of silently dropping
//! weights.

use std::cell::RefCell;
use std::collections::HashSet;

use anyhow::{Context as _, Result, ensure};
use half::{bf16, f16};

use crate::config::QuantizationConfig;
use crate::metal::MetalContext;
use crate::safetensors::{Checkpoint, SafetensorsDType};
use crate::tensor::{DType, Tensor};

/// Quantization encoding carried by [`QuantWeights`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum QuantMode {
    /// MLX affine: packed `U32` codes, `BF16` scales and biases (`w = s * q + b`).
    #[default]
    Affine,
    /// OCP MXFP8: FP8 E4M3 codes (4 per `U32`), UE8M0 byte scales (`group_size = 32`), no bias.
    Mxfp8,
    /// NVIDIA NVFP4: packed FP4 codes, FP8 E4M3 byte scales (`group_size = 16`), no bias.
    Nvfp4,
    /// OCP MXFP4: packed FP4 codes, UE8M0 byte scales (`group_size = 32`), no bias.
    Mxfp4,
}

/// One linear layer's weights in MLX packed form: `codes` packs elements
/// LSB-first across `U32` words along the input dim, dequantized per
/// `group_size` input elements. Affine tensors use `BF16` `scales` and `biases`
/// (`w = scale * q + bias`) with `bits ∈ {2, 3, 4, 5, 6, 8}`; block-FP tensors
/// ([`QuantMode::Mxfp8`], [`QuantMode::Nvfp4`], [`QuantMode::Mxfp4`]) store raw
/// byte scales as `DType::I8` with an empty `biases` tensor.
#[derive(Clone)]
pub struct QuantWeights {
    /// U32 `[out, in * bits / 32]`.
    pub codes: Tensor,
    /// BF16 `[out, in/group_size]` for affine, or I8 (raw bytes) for MX/NVFP.
    pub scales: Tensor,
    /// BF16 `[out, in/group_size]` for affine, or empty for MX/NVFP.
    pub biases: Tensor,
    pub group_size: usize,
    pub bits: usize,
    /// Optional runtime LoRA adapter (`None` when `--lora` is not passed).
    pub lora: Option<crate::lora::LoraAttachment>,
}

impl QuantWeights {
    /// Infers the quantization encoding from `scales` dtype, `bits`, and
    /// `group_size`. Existing struct literals stay unchanged because affine
    /// tensors store `BF16` scales while MX/NVFP tensors store raw byte scales
    /// as `DType::I8`.
    pub fn mode(&self) -> QuantMode {
        if self.scales.dtype() == DType::I8 {
            match (self.bits, self.group_size) {
                (8, 32) => QuantMode::Mxfp8,
                (4, 16) => QuantMode::Nvfp4,
                (4, 32) => QuantMode::Mxfp4,
                _ => QuantMode::Affine,
            }
        } else {
            QuantMode::Affine
        }
    }

    pub fn out_features(&self) -> usize {
        self.codes.shape()[0]
    }

    pub fn in_features(&self) -> usize {
        (self.codes.shape()[1] * 32) / self.bits
    }

    /// A row-range view (`[rows, in]` starting at `start_row`) sharing the
    /// underlying buffers — how fused projections hand out their segments.
    pub fn view_rows(&self, start_row: usize, rows: usize) -> Result<Self> {
        let words = self.codes.shape()[1];
        let groups = self.scales.shape()[1];
        let biases = if self.biases.numel() == 0 {
            self.biases.clone()
        } else {
            let b_groups = self.biases.shape()[1];
            self.biases.view(start_row * b_groups, &[rows, b_groups])?
        };
        let lora = match &self.lora {
            Some(l) => l.view_rows(start_row, rows)?,
            None => None,
        };
        Ok(Self {
            codes: self.codes.view(start_row * words, &[rows, words])?,
            scales: self.scales.view(start_row * groups, &[rows, groups])?,
            biases,
            group_size: self.group_size,
            bits: self.bits,
            lora,
        })
    }
}

/// One linear layer as a GGUF file stores it (`crate::kernels::qwen_gguf`):
/// blocks read in place, one or more weights whose outputs concatenate (a
/// fused stack such as the GDN `qkv | z | a | b`, whose parts the file holds
/// as separate tensors, not all of one type).
#[derive(Clone)]
pub struct GgufLinear {
    pub parts: Vec<crate::kernels::qwen_gguf::QWeight>,
}

impl GgufLinear {
    pub fn out_features(&self) -> usize {
        self.parts.iter().map(|p| p.rows).sum()
    }

    pub fn in_features(&self) -> usize {
        self.parts.first().map_or(0, |p| p.cols)
    }

    pub fn has_lora(&self) -> bool {
        self.parts.iter().any(|p| p.lora.is_some())
    }
}

/// A linear layer in either storage: lily's MLX affine checkpoints, or the
/// GGUF blocks of a llama.cpp/ds4 file. The kernels of each are separate;
/// the graph dispatches on the variant (`crate::qwen4exp::proj`).
#[derive(Clone)]
pub enum LinearWeights {
    Affine(QuantWeights),
    Gguf(GgufLinear),
}

impl LinearWeights {
    /// The affine weights, for the paths only lily's checkpoints take.
    pub fn affine(&self) -> Result<&QuantWeights> {
        match self {
            Self::Affine(w) => Ok(w),
            Self::Gguf(_) => anyhow::bail!("this path takes affine weights only"),
        }
    }

    pub fn gguf(&self) -> Option<&GgufLinear> {
        match self {
            Self::Affine(_) => None,
            Self::Gguf(g) => Some(g),
        }
    }

    pub fn out_features(&self) -> usize {
        match self {
            Self::Affine(w) => w.out_features(),
            Self::Gguf(g) => g.out_features(),
        }
    }

    pub fn in_features(&self) -> usize {
        match self {
            Self::Affine(w) => w.in_features(),
            Self::Gguf(g) => g.in_features(),
        }
    }

    pub fn has_lora(&self) -> bool {
        match self {
            Self::Affine(w) => w.lora.is_some(),
            Self::Gguf(g) => g.has_lora(),
        }
    }

    /// A row-range view: [`QuantWeights::view_rows`], or for GGUF the parts
    /// the range covers exactly (a fused stack's segments are its parts).
    pub fn view_rows(&self, start_row: usize, rows: usize) -> Result<Self> {
        match self {
            Self::Affine(w) => Ok(Self::Affine(w.view_rows(start_row, rows)?)),
            Self::Gguf(g) => {
                let mut at = 0;
                let mut parts = Vec::new();
                for p in &g.parts {
                    if at >= start_row && at + p.rows <= start_row + rows {
                        parts.push(p.clone());
                    }
                    at += p.rows;
                }
                ensure!(
                    parts.iter().map(|p| p.rows).sum::<usize>() == rows,
                    "rows {start_row}..{} are not whole parts of the GGUF stack",
                    start_row + rows
                );
                Ok(Self::Gguf(GgufLinear { parts }))
            }
        }
    }

    pub(crate) fn expect_features(
        &self,
        out: usize,
        inp: usize,
        name: &str,
    ) -> Result<()> {
        ensure!(
            self.out_features() == out && self.in_features() == inp,
            "{name} is [{}, {}], expected [{out}, {inp}]",
            self.out_features(),
            self.in_features(),
        );
        Ok(())
    }
}

#[derive(Clone)]
pub struct MlpWeights {
    /// `[2*inter, h]` — gate rows then up rows; `gate_proj`/`up_proj` are
    /// row-range views of it, so prefill's separate GEMMs and decode's single
    /// fused matvec share the same bytes.
    pub gate_up_proj: LinearWeights,
    pub gate_proj: LinearWeights,
    pub up_proj: LinearWeights,
    pub down_proj: LinearWeights,
}

/// Sparse-MoE FFN: a router over stacked expert projections plus the
/// always-on shared expert with a sigmoid gate. Expert stacks are flattened
/// `[E * rows, cols]` so expert `e` is the row range `e*rows .. (e+1)*rows`
/// (`view_rows` for prefill's per-expert GEMMs, base-offset arithmetic for
/// the decode gather kernels).
#[derive(Clone)]
pub struct MoeWeights {
    /// Router `[num_experts, h]` (8-bit in mlx-quantized checkpoints).
    pub gate: LinearWeights,
    /// `[E * inter, h]`.
    pub expert_gate: LinearWeights,
    /// `[E * inter, h]`.
    pub expert_up: LinearWeights,
    /// `[E * h, inter]`.
    pub expert_down: LinearWeights,
    /// With an expert cache (machines the experts do not fit): the three
    /// expert stacks above are the cache's slab, shared by every layer, and
    /// this `U32 [E]` table maps the layer's expert ids to slab slots
    /// (`ExpertCache::NONE` for experts not resident). `None`: the stacks
    /// are the layer's own experts.
    pub slot_of: Option<Tensor>,
    /// With a served cache: the protocol handle and this layer's index, so
    /// a pass can have misses resolved before it reads the slab.
    pub cache:
        Option<(std::rc::Rc<crate::experts::expert_cache::ExpertCacheLink>, usize)>,
    /// With a cache that reads ahead: the next cached layer's router and
    /// index. Run on this layer's input it predicts what that layer routes to.
    pub ahead: Option<(LinearWeights, usize)>,
    pub shared: MlpWeights,
    /// `[1, h]`, sigmoid-gating the shared expert's output.
    pub shared_gate: LinearWeights,
}

fn to_dtype(dtype: &SafetensorsDType) -> Result<DType> {
    match dtype {
        SafetensorsDType::BF16 => Ok(DType::BF16),
        SafetensorsDType::F16 => Ok(DType::F16),
        SafetensorsDType::F32 => Ok(DType::F32),
        SafetensorsDType::U32 => Ok(DType::U32),
        SafetensorsDType::U8 | SafetensorsDType::F8E4M3 | SafetensorsDType::I64 => {
            anyhow::bail!("unsupported checkpoint dtype {dtype:?}")
        }
        SafetensorsDType::Other(s) => anyhow::bail!("unsupported checkpoint dtype {s}"),
    }
}

/// The bit width a projection is expected to be stored at, keyed by the
/// tensor bases being loaded. Each model layout has its own policy, which
/// may depend on what the checkpoint's config records (a closure over it).
pub(crate) type BitsPolicy<'a> = Box<dyn Fn(&[&str]) -> usize + 'a>;

/// Checkpoint access that records every consumed tensor name so `finish` can
/// verify nothing in the file was silently ignored.
pub(crate) struct Loader<'a> {
    ctx: &'a MetalContext,
    ckpt: Checkpoint,
    skip_prefixes: &'a [&'a str],
    expected_bits: BitsPolicy<'a>,
    infer_bits: bool,
    native_ext_bits: bool,
    lora: Option<std::rc::Rc<crate::lora::LoraSet>>,
    consumed: RefCell<HashSet<String>>,
}

impl<'a> Loader<'a> {
    pub(crate) fn new(
        ctx: &'a MetalContext,
        ckpt: Checkpoint,
        _quant: QuantizationConfig,
        skip_prefixes: &'a [&'a str],
        expected_bits: BitsPolicy<'a>,
    ) -> Self {
        Self {
            ctx,
            ckpt,
            skip_prefixes,
            expected_bits,
            infer_bits: false,
            native_ext_bits: false,
            lora: None,
            consumed: RefCell::new(HashSet::new()),
        }
    }

    /// Attaches an optional runtime LoRA adapter set so every loaded linear
    /// projection automatically matches and attaches its adapter slices.
    pub(crate) fn with_lora(
        mut self,
        lora: Option<std::rc::Rc<crate::lora::LoraSet>>,
    ) -> Self {
        self.lora = lora;
        self
    }

    /// Matches optional LoRA slices for one or more fused projection bases.
    pub(crate) fn match_lora(
        &self,
        parts: &[(&str, usize)],
        in_features: usize,
    ) -> Result<Option<crate::lora::LoraAttachment>> {
        match &self.lora {
            Some(l) => l.match_fused(parts, in_features),
            None => Ok(None),
        }
    }

    /// Infer each projection's bit width directly from its packed `.weight`
    /// shape instead of checking `expected_bits` (for oMLX/MLX checkpoints
    /// whose per-tensor quantization varies by layer).
    pub(crate) fn with_inferred_bits(mut self) -> Self {
        self.infer_bits = true;
        self
    }

    /// Keep 6-bit affine tensors in native 6-bit storage instead of unpacking
    /// them to 8-bit (unless fused with an 8-bit sibling).
    #[allow(dead_code)]
    pub(crate) fn with_native_ext_bits(mut self) -> Self {
        self.native_ext_bits = true;
        self
    }
}

impl Loader<'_> {
    pub(crate) fn checkpoint(&self) -> &Checkpoint {
        &self.ckpt
    }

    /// Records a tensor as used without reading it (for weights served from
    /// the checkpoint files at runtime).
    pub(crate) fn mark_consumed(&self, name: &str) {
        self.consumed.borrow_mut().insert(name.to_string());
    }

    /// Reads one tensor straight into a fresh shared-storage Metal buffer.
    /// Rejects `F16` so callers that expect `BF16`/`F32` cannot silently bind
    /// raw `F16` bytes; use [`Self::tensor_bf16`] or [`Self::tensor_f32`] when
    /// `F16` inputs should be converted on load.
    pub(crate) fn tensor(&self, name: &str) -> Result<Tensor> {
        let meta = self
            .ckpt
            .meta(name)
            .with_context(|| format!("tensor {name} not in checkpoint"))?;
        ensure!(
            meta.dtype != SafetensorsDType::F16,
            "tensor {name} is F16; use tensor_bf16 or tensor_f32 to convert on load"
        );
        self.tensor_any(name)
    }

    fn tensor_any(&self, name: &str) -> Result<Tensor> {
        self.consumed.borrow_mut().insert(name.to_string());
        let meta = self
            .ckpt
            .meta(name)
            .with_context(|| format!("tensor {name} not in checkpoint"))?;
        let dtype = to_dtype(&meta.dtype)?;
        let shape = meta.shape.clone();
        let buf = self.ctx.new_buffer(meta.byte_len())?;
        self.ckpt.read_with(name, |meta| {
            // SAFETY: freshly allocated shared buffer of exactly byte_len bytes.
            Ok(unsafe {
                core::slice::from_raw_parts_mut(
                    buf.contents().as_ptr().cast::<u8>(),
                    meta.byte_len(),
                )
            })
        })?;
        Tensor::from_buffer(buf, &shape, dtype)
    }

    /// Like [`Self::tensor`] but upcasts BF16/F16 to F32 host-side — for the few
    /// small parameters whose kernels want f32 while mlx checkpoints store
    /// bf16 or f16 (the GDN GatedNorm weight).
    pub(crate) fn tensor_f32(&self, name: &str) -> Result<Tensor> {
        let t = self.tensor_any(name)?;
        match t.dtype() {
            DType::F32 => Ok(t),
            DType::BF16 | DType::F16 => {
                Tensor::from_f32(self.ctx, &t.to_f32()?, t.shape())
            }
            other => anyhow::bail!("{name} is {other:?}, expected float"),
        }
    }

    /// Reads a float tensor (`BF16`, `F16`, or `F32`) into a `BF16` device
    /// tensor, converting `F16` in place (single GPU buffer) and `F32` on load.
    pub(crate) fn tensor_bf16(&self, name: &str) -> Result<Tensor> {
        self.consumed.borrow_mut().insert(name.to_string());
        let meta = self
            .ckpt
            .meta(name)
            .with_context(|| format!("tensor {name} not in checkpoint"))?;
        match meta.dtype {
            SafetensorsDType::BF16 => self.tensor_any(name),
            SafetensorsDType::F16 => {
                let shape = meta.shape.clone();
                let byte_len = meta.byte_len();
                let buf = self.ctx.new_buffer(byte_len)?;
                self.ckpt.read_with(name, |m| {
                    // SAFETY: freshly allocated shared buffer of exactly byte_len bytes.
                    Ok(unsafe {
                        core::slice::from_raw_parts_mut(
                            buf.contents().as_ptr().cast::<u8>(),
                            m.byte_len(),
                        )
                    })
                })?;
                // SAFETY: freshly allocated shared buffer not yet submitted to the GPU.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(
                        buf.contents().as_ptr().cast::<u8>(),
                        byte_len,
                    )
                };
                f16_bytes_to_bf16_in_place(dst);
                Tensor::from_buffer(buf, &shape, DType::BF16)
            }
            SafetensorsDType::F32 => {
                let t = self.tensor_any(name)?;
                Tensor::from_f32_as_bf16(self.ctx, &t.to_f32()?, t.shape())
            }
            ref other => {
                anyhow::bail!("{name} is {other:?}, expected BF16, F16, or F32")
            }
        }
    }

    /// Loads several `[n_i, k]` row-major tensors of one dtype into a single
    /// `[sum(n_i), k]` buffer (each read lands at its row offset), so decode
    /// can run one fused matvec while per-segment views keep the original
    /// tensors addressable.
    fn concat_rows(&self, names: &[String], k: usize) -> Result<Tensor> {
        let mut rows = 0usize;
        let mut dtype: Option<DType> = None;
        for name in names {
            self.consumed.borrow_mut().insert(name.clone());
            let meta = self
                .ckpt
                .meta(name)
                .with_context(|| format!("tensor {name} not in checkpoint"))?;
            // Stacked expert tensors are [E, I, k]; flatten leading dims.
            ensure!(
                meta.shape.len() >= 2 && *meta.shape.last().expect("shape") == k,
                "{name} shape {:?} not [.., {k}]",
                meta.shape
            );
            let d = to_dtype(&meta.dtype)?;
            ensure!(
                dtype.is_none() || dtype == Some(d),
                "{name} dtype mismatch in fuse"
            );
            dtype = Some(d);
            rows += meta.shape[..meta.shape.len() - 1].iter().product::<usize>();
        }
        let dtype = dtype.ok_or_else(|| anyhow::anyhow!("empty fuse list"))?;
        let buf = self.ctx.new_buffer(rows * k * dtype.size())?;
        let mut offset = 0usize;
        for name in names {
            self.ckpt.read_with(name, |meta| {
                let start = offset;
                // SAFETY: freshly allocated shared buffer; [start,
                // start+byte_len) is this tensor's disjoint row range.
                Ok(unsafe {
                    core::slice::from_raw_parts_mut(
                        buf.contents().as_ptr().cast::<u8>().add(start),
                        meta.byte_len(),
                    )
                })
            })?;
            let meta =
                self.ckpt.meta(name).with_context(|| format!("{name} missing"))?;
            offset += meta.byte_len();
        }
        Tensor::from_buffer(buf, &[rows, k], dtype)
    }

    /// Reads a 1D `I64` metadata tensor (e.g. oMLX PLE hashing constants),
    /// validates non-negative values, and returns them as `Vec<u64>`.
    pub(crate) fn read_i64_as_u64(
        &self,
        name: &str,
        expected_len: usize,
    ) -> Result<Vec<u64>> {
        self.consumed.borrow_mut().insert(name.to_string());
        let meta = self
            .ckpt
            .meta(name)
            .with_context(|| format!("tensor {name} not in checkpoint"))?;
        ensure!(
            meta.dtype == SafetensorsDType::I64,
            "{name} is {:?}, expected I64",
            meta.dtype
        );
        ensure!(
            meta.shape == [expected_len],
            "{name} shape {:?} != expected [{expected_len}]",
            meta.shape
        );
        let bytes = self.ckpt.read(name)?;
        let mut out = Vec::with_capacity(expected_len);
        for (i, chunk) in bytes.chunks_exact(8).enumerate() {
            let v = i64::from_le_bytes(chunk.try_into().expect("8 bytes"));
            ensure!(v >= 0, "{name}[{i}] = {v} must be non-negative");
            out.push(v as u64);
        }
        Ok(out)
    }

    /// Consumes a scalar BF16/F16 `weight_scale` tensor and verifies it equals 1.0.
    pub(crate) fn check_weight_scale_one(&self, name: &str) -> Result<()> {
        self.consumed.borrow_mut().insert(name.to_string());
        let meta = self
            .ckpt
            .meta(name)
            .with_context(|| format!("tensor {name} not in checkpoint"))?;
        ensure!(
            matches!(meta.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16),
            "{name} is {:?}, expected BF16 or F16",
            meta.dtype
        );
        ensure!(
            meta.shape.iter().product::<usize>() == 1,
            "{name} shape {:?} is not a scalar",
            meta.shape
        );
        let bytes = self.ckpt.read(name)?;
        let val = match meta.dtype {
            SafetensorsDType::BF16 => {
                bf16::from_le_bytes(bytes[..2].try_into().expect("2 bytes")).to_f32()
            }
            SafetensorsDType::F16 => {
                f16::from_le_bytes(bytes[..2].try_into().expect("2 bytes")).to_f32()
            }
            _ => unreachable!(),
        };
        ensure!(
            (val - 1.0).abs() < 1e-6,
            "{name} = {val}; only weight_scale == 1.0 is supported"
        );
        Ok(())
    }

    /// Loads an unquantized BF16/F16 `[rows, cols]` projection as a single-part
    /// [`LinearWeights::Gguf`] (`GgmlType::Bf16`) so existing BF16 dispatch
    /// paths handle it without new kernels.
    pub(crate) fn linear_bf16(
        &self,
        base: &str,
        rows: usize,
        cols: usize,
    ) -> Result<LinearWeights> {
        let name = format!("{base}.weight");
        let meta = self
            .ckpt
            .meta(&name)
            .with_context(|| format!("tensor {name} not in checkpoint"))?;
        ensure!(
            matches!(meta.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16),
            "{name} must be BF16 or F16, got {:?}",
            meta.dtype
        );
        let t = self.tensor_bf16(&name)?;
        expect_shape(&t, &[rows, cols], &name)?;
        let mut q = crate::kernels::qwen_gguf::QWeight::new(
            t,
            crate::gguf::GgmlType::Bf16,
            cols,
            rows,
        )?;
        q.lora = self.match_lora(&[(base, rows)], cols)?;
        Ok(LinearWeights::Gguf(GgufLinear { parts: vec![q] }))
    }

    /// Loads several `[n_i, k]` BF16/F16 tensors with possibly different group
    /// sizes (all powers of two `>= min_gs`) into one `[sum(n_i), k / min_gs]`
    /// BF16 buffer, rounding `F16 -> BF16` on load (from 10 to 7 mantissa bits)
    /// and repeating each coarser group value `gs_i / min_gs` times
    /// bit-identically.
    fn concat_rows_upscaled(
        &self,
        names: &[String],
        group_sizes: &[usize],
        min_gs: usize,
        k: usize,
    ) -> Result<Tensor> {
        let target_cols = k / min_gs;
        let mut total_rows = 0usize;
        let mut meta_rows = Vec::with_capacity(names.len());
        for (name, &gs) in names.iter().zip(group_sizes) {
            self.consumed.borrow_mut().insert(name.clone());
            let meta = self
                .ckpt
                .meta(name)
                .with_context(|| format!("tensor {name} not in checkpoint"))?;
            let d = to_dtype(&meta.dtype)?;
            ensure!(
                matches!(d, DType::BF16 | DType::F16),
                "{name} must be BF16 or F16, got {d:?}"
            );
            let src_cols = k / gs;
            ensure!(
                meta.shape.len() >= 2 && *meta.shape.last().expect("shape") == src_cols,
                "{name} shape {:?} not [.., {src_cols}]",
                meta.shape
            );
            let rows = meta.shape[..meta.shape.len() - 1].iter().product::<usize>();
            meta_rows.push((rows, src_cols, gs / min_gs, d));
            total_rows += rows;
        }
        let buf = self.ctx.new_buffer(total_rows * target_cols * DType::BF16.size())?;
        let mut byte_offset = 0usize;
        for (name, (rows, src_cols, repeat, d)) in names.iter().zip(meta_rows) {
            let dst_bytes = rows * target_cols * 2;
            if repeat == 1 && d == DType::BF16 {
                self.ckpt.read_with(name, |meta| {
                    let start = byte_offset;
                    // SAFETY: freshly allocated shared buffer; [start, start + byte_len)
                    // is this tensor's disjoint row range.
                    Ok(unsafe {
                        core::slice::from_raw_parts_mut(
                            buf.contents().as_ptr().cast::<u8>().add(start),
                            meta.byte_len(),
                        )
                    })
                })?;
            } else {
                let raw = self.ckpt.read(name)?;
                // SAFETY: freshly allocated shared buffer; [byte_offset, byte_offset + dst_bytes)
                // is this tensor's disjoint row range.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(
                        buf.contents().as_ptr().cast::<u8>().add(byte_offset),
                        dst_bytes,
                    )
                };
                if d == DType::F16 {
                    if repeat == 1 {
                        f16_bytes_to_bf16(&raw, dst);
                    } else {
                        let mut bf = vec![0u8; raw.len()];
                        f16_bytes_to_bf16(&raw, &mut bf);
                        upscale_bf16_groups(&bf, dst, rows, src_cols, repeat);
                    }
                } else {
                    upscale_bf16_groups(&raw, dst, rows, src_cols, repeat);
                }
            }
            byte_offset += dst_bytes;
        }
        Tensor::from_buffer(buf, &[total_rows, target_cols], DType::BF16)
    }

    /// Loads one quantized projection, or several fused along the output dim,
    /// inferring each tensor's group size from its `.scales` shape. Mixed group
    /// sizes are upscaled to the minimum group size; 6-bit affine codes are
    /// unpacked losslessly to 8-bit unless [`Self::with_native_ext_bits`] is set.
    /// MXFP8 projections (`U8`/`U32` weight, `U8` `[N, K/32]` scales, no biases)
    /// are loaded with [`QuantMode::Mxfp8`].
    pub(crate) fn linear(&self, bases: &[&str], k: usize) -> Result<LinearWeights> {
        self.linear_inner(bases, k, None, self.native_ext_bits)
    }

    /// Loads a quantized projection with an explicit group size, preserving
    /// native `2/3/5/6`-bit packing when not fusing with an 8-bit sibling.
    pub(crate) fn linear_grouped_native(
        &self,
        bases: &[&str],
        k: usize,
        group_size: usize,
    ) -> Result<LinearWeights> {
        self.linear_inner(bases, k, Some(group_size), true)
    }

    fn load_mxfp8(
        &self,
        bases: &[&str],
        weights: &[String],
        scales: &[String],
        k: usize,
        explicit_gs: Option<usize>,
    ) -> Result<LinearWeights> {
        ensure!(k.is_multiple_of(32), "MXFP8 in_features {k} must be divisible by 32");
        if let Some(req) = explicit_gs {
            ensure!(req == 32, "{}: MXFP8 group size is 32, expected {req}", bases[0]);
        }
        if !self.infer_bits {
            let expected_bits = (self.expected_bits)(bases);
            ensure!(
                expected_bits == 8,
                "{} uses MXFP8 (8-bit) storage; expected {expected_bits}-bit for this projection",
                weights[0]
            );
        }
        let s_cols = k / 32;
        let w_words = k / 4;
        let mut total_rows = 0usize;
        let mut w_meta = Vec::with_capacity(bases.len());
        let mut s_meta = Vec::with_capacity(bases.len());
        for i in 0..bases.len() {
            ensure!(
                self.ckpt.meta(&format!("{}.biases", bases[i])).is_none(),
                "{}: cannot fuse MXFP8 tensor with affine tensor carrying .biases",
                bases[i]
            );
            let wm = self
                .ckpt
                .meta(&weights[i])
                .with_context(|| format!("tensor {} not in checkpoint", weights[i]))?;
            let sm = self
                .ckpt
                .meta(&scales[i])
                .with_context(|| format!("tensor {} not in checkpoint", scales[i]))?;
            ensure!(
                sm.dtype == SafetensorsDType::U8,
                "{}: MXFP8 scales must be U8, got {:?}",
                scales[i],
                sm.dtype
            );
            ensure!(
                wm.shape.len() >= 2 && sm.shape.len() >= 2,
                "{}: MXFP8 shapes must be [.., cols]",
                bases[i]
            );
            let w_rows: usize = wm.shape[..wm.shape.len() - 1].iter().product();
            let s_rows: usize = sm.shape[..sm.shape.len() - 1].iter().product();
            ensure!(
                w_rows == s_rows,
                "{}: weight rows {w_rows} != scale rows {s_rows}",
                bases[i]
            );
            let wc = *wm.shape.last().expect("shape");
            let sc = *sm.shape.last().expect("shape");
            ensure!(
                sc == s_cols,
                "{}: MXFP8 scale cols {sc} != expected {s_cols}",
                scales[i]
            );
            match wm.dtype {
                SafetensorsDType::U32 => ensure!(
                    wc == w_words,
                    "{}: MXFP8 U32 weight cols {wc} != expected {w_words}",
                    weights[i]
                ),
                SafetensorsDType::U8 | SafetensorsDType::F8E4M3 => ensure!(
                    wc == k,
                    "{}: MXFP8 byte weight cols {wc} != expected {k}",
                    weights[i]
                ),
                ref other => anyhow::bail!(
                    "{}: MXFP8 weight must be U32, U8 or F8E4M3, got {other:?}",
                    weights[i]
                ),
            }
            w_meta.push(w_rows * w_words * 4);
            s_meta.push(s_rows * s_cols);
            total_rows += w_rows;
        }
        let codes_buf = self.ctx.new_buffer(total_rows * w_words * 4)?;
        let scales_buf = self.ctx.new_buffer(total_rows * s_cols)?;
        let mut c_off = 0usize;
        let mut s_off = 0usize;
        for i in 0..bases.len() {
            self.consumed.borrow_mut().insert(weights[i].clone());
            self.consumed.borrow_mut().insert(scales[i].clone());
            let c_len = w_meta[i];
            self.ckpt.read_with(&weights[i], |meta| {
                ensure!(
                    meta.byte_len() == c_len,
                    "{} byte length mismatch",
                    weights[i]
                );
                let start = c_off;
                // SAFETY: freshly allocated shared buffer; disjoint row range.
                Ok(unsafe {
                    core::slice::from_raw_parts_mut(
                        codes_buf.contents().as_ptr().cast::<u8>().add(start),
                        c_len,
                    )
                })
            })?;
            c_off += c_len;
            let s_len = s_meta[i];
            self.ckpt.read_with(&scales[i], |meta| {
                ensure!(meta.byte_len() == s_len, "{} byte length mismatch", scales[i]);
                let start = s_off;
                // SAFETY: freshly allocated shared buffer; disjoint row range.
                Ok(unsafe {
                    core::slice::from_raw_parts_mut(
                        scales_buf.contents().as_ptr().cast::<u8>().add(start),
                        s_len,
                    )
                })
            })?;
            s_off += s_len;
        }
        let codes = Tensor::from_buffer(codes_buf, &[total_rows, w_words], DType::U32)?;
        let scales = Tensor::from_buffer(scales_buf, &[total_rows, s_cols], DType::I8)?;
        let biases = Tensor::zeros(self.ctx, &[total_rows, 0], DType::BF16)?;
        let parts: Vec<(&str, usize)> = bases
            .iter()
            .zip(&w_meta)
            .map(|(&b, &c_len)| (b, c_len / (w_words * 4)))
            .collect();
        let lora = self.match_lora(&parts, k)?;
        Ok(LinearWeights::Affine(QuantWeights {
            codes,
            scales,
            biases,
            group_size: 32,
            bits: 8,
            lora,
        }))
    }

    fn linear_inner(
        &self,
        bases: &[&str],
        k: usize,
        explicit_gs: Option<usize>,
        native_ext_bits: bool,
    ) -> Result<LinearWeights> {
        ensure!(!bases.is_empty(), "empty projection fuse list");
        let weights: Vec<String> =
            bases.iter().map(|b| format!("{b}.weight")).collect();
        let scales: Vec<String> = bases.iter().map(|b| format!("{b}.scales")).collect();
        let biases: Vec<String> = bases.iter().map(|b| format!("{b}.biases")).collect();
        let first_scale = self.ckpt.meta(&scales[0]).with_context(|| {
            format!("{} is not an MLX quantized projection", bases[0])
        })?;
        ensure!(k.is_multiple_of(8), "in_features {k} not divisible by 8");

        if self.ckpt.meta(&biases[0]).is_none()
            && first_scale.dtype == SafetensorsDType::U8
        {
            return self.load_mxfp8(bases, &weights, &scales, k, explicit_gs);
        }

        let mut src_bits = Vec::with_capacity(bases.len());
        let mut group_sizes = Vec::with_capacity(bases.len());
        let mut rows_per_part = Vec::with_capacity(bases.len());
        let mut total_rows = 0usize;

        for i in 0..bases.len() {
            let wm = self
                .ckpt
                .meta(&weights[i])
                .with_context(|| format!("tensor {} not in checkpoint", weights[i]))?;
            let sm = self
                .ckpt
                .meta(&scales[i])
                .with_context(|| format!("tensor {} not in checkpoint", scales[i]))?;
            let bm = self
                .ckpt
                .meta(&biases[i])
                .with_context(|| format!("tensor {} not in checkpoint", biases[i]))?;
            ensure!(wm.dtype == SafetensorsDType::U32, "quantized codes must be U32");
            ensure!(
                matches!(sm.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16)
                    && matches!(
                        bm.dtype,
                        SafetensorsDType::BF16 | SafetensorsDType::F16
                    ),
                "quantized scales/biases must be BF16 or F16"
            );
            ensure!(
                wm.shape.len() >= 2 && sm.shape.len() >= 2 && bm.shape == sm.shape,
                "{}: quantized shapes must be [.., cols] with matching scales/biases",
                bases[i]
            );
            let w_rows: usize = wm.shape[..wm.shape.len() - 1].iter().product();
            let s_rows: usize = sm.shape[..sm.shape.len() - 1].iter().product();
            ensure!(
                w_rows == s_rows,
                "{}: weight rows {w_rows} != scale rows {s_rows}",
                bases[i]
            );
            let cols = *wm.shape.last().expect("shape");
            let b_raw = infer_affine_bits(cols, k).with_context(|| {
                format!(
                    "cannot infer bit width for {} ({cols} packed cols, in={k})",
                    weights[i]
                )
            })?;
            let s_cols = *sm.shape.last().expect("shape");
            ensure!(
                s_cols > 0 && k.is_multiple_of(s_cols),
                "{}: in_features {k} not divisible by scale cols {s_cols}",
                bases[i]
            );
            let gs = k / s_cols;
            ensure!(
                gs.is_power_of_two() && gs >= 8,
                "{}: inferred group size {gs} must be a power of 2 >= 8",
                bases[i]
            );
            if let Some(req) = explicit_gs {
                ensure!(
                    gs == req,
                    "{}: inferred group size {gs} != expected {req}",
                    bases[i]
                );
            }
            src_bits.push((b_raw, cols));
            group_sizes.push(gs);
            rows_per_part.push(w_rows);
            total_rows += w_rows;
        }

        let has_q6 = src_bits.iter().any(|&(b, _)| b == 6);
        let has_q8 = src_bits.iter().any(|&(b, _)| b == 8);
        let mixed_bits = src_bits.iter().any(|&(b, _)| b != src_bits[0].0);
        let all_unpackable = src_bits.iter().all(|&(b, _)| matches!(b, 4 | 5 | 6 | 8));
        // Losslessly unpack sub-8-bit parts to 8-bit whenever a fused stack
        // mixes bit widths (e.g. oMLX 4-bit in_proj_qkv + 5-bit in_proj_z) or
        // contains 6-bit parts on a backend without native 6-bit kernels.
        let unpack_to_q8 =
            all_unpackable && ((has_q6 && (!native_ext_bits || has_q8)) || mixed_bits);
        let mut target_bits: Option<usize> = None;
        for (i, &(b_raw, _)) in src_bits.iter().enumerate() {
            let b_eff = if unpack_to_q8 { 8 } else { b_raw };
            if let Some(prev) = target_bits {
                ensure!(
                    prev == b_eff,
                    "{}: effective bit width {b_eff} mismatches {prev} in fuse",
                    bases[i]
                );
            } else {
                target_bits = Some(b_eff);
            }
        }
        let bits = target_bits.expect("non-empty bases");
        if !self.infer_bits {
            let expected_bits = (self.expected_bits)(bases);
            ensure!(
                src_bits[0].0 == expected_bits,
                "{} uses {}-bit storage; expected {expected_bits}-bit for this projection",
                weights[0],
                src_bits[0].0
            );
        }
        let min_gs = *group_sizes.iter().min().expect("non-empty bases");
        ensure!(
            k.is_multiple_of(min_gs),
            "in_features {k} not divisible by group size {min_gs}"
        );

        let codes = if unpack_to_q8 {
            let dst_words = k / 4;
            let buf =
                self.ctx.new_buffer(total_rows * dst_words * DType::U32.size())?;
            let mut byte_offset = 0usize;
            for i in 0..bases.len() {
                self.consumed.borrow_mut().insert(weights[i].clone());
                let (b_raw, _) = src_bits[i];
                let rows = rows_per_part[i];
                let dst_bytes = rows * dst_words * 4;
                if b_raw != 8 {
                    let raw = self.ckpt.read(&weights[i])?;
                    // SAFETY: freshly allocated shared buffer; disjoint row range.
                    let dst = unsafe {
                        core::slice::from_raw_parts_mut(
                            buf.contents().as_ptr().cast::<u8>().add(byte_offset),
                            dst_bytes,
                        )
                    };
                    match b_raw {
                        4 => unpack_q4_to_q8_bytes(&raw, dst, rows, k)?,
                        5 => unpack_q5_to_q8_bytes(&raw, dst, rows, k)?,
                        6 => unpack_q6_to_q8_bytes(&raw, dst, rows, k)?,
                        other => anyhow::bail!(
                            "{}: cannot unpack {other}-bit codes to 8-bit in fuse",
                            bases[i]
                        ),
                    }
                } else {
                    self.ckpt.read_with(&weights[i], |meta| {
                        let start = byte_offset;
                        // SAFETY: freshly allocated shared buffer; disjoint row range.
                        Ok(unsafe {
                            core::slice::from_raw_parts_mut(
                                buf.contents().as_ptr().cast::<u8>().add(start),
                                meta.byte_len(),
                            )
                        })
                    })?;
                }
                byte_offset += dst_bytes;
            }
            Tensor::from_buffer(buf, &[total_rows, dst_words], DType::U32)?
        } else {
            self.concat_rows(&weights, src_bits[0].1)?
        };

        let scales = self.concat_rows_upscaled(&scales, &group_sizes, min_gs, k)?;
        let biases = self.concat_rows_upscaled(&biases, &group_sizes, min_gs, k)?;
        let parts: Vec<(&str, usize)> =
            bases.iter().copied().zip(rows_per_part.iter().copied()).collect();
        let lora = self.match_lora(&parts, k)?;
        Ok(LinearWeights::Affine(QuantWeights {
            codes,
            scales,
            biases,
            group_size: min_gs,
            bits,
            lora,
        }))
    }

    /// Loads the conv1d weight, accepting the HF `[C, 1, KD]` or mlx
    /// `[C, KD, 1]` layout and transposing to the tap-major `[KD, C]` the conv
    /// kernel consumes.
    pub(crate) fn conv_weight(&self, name: &str) -> Result<Tensor> {
        self.consumed.borrow_mut().insert(name.to_string());
        let bytes = self.ckpt.read(name)?;
        let meta =
            self.ckpt.meta(name).with_context(|| format!("tensor {name} missing"))?;
        ensure!(
            matches!(meta.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16),
            "conv weight must be BF16 or F16"
        );
        ensure!(
            meta.shape.len() == 3 && (meta.shape[1] == 1 || meta.shape[2] == 1),
            "conv weight shape {:?} != [C, 1, KD] or [C, KD, 1]",
            meta.shape
        );
        let (c, kd) = (meta.shape[0], meta.shape[1].max(meta.shape[2]));
        let mut transposed = vec![bf16::from_f32(0.0); kd * c];
        if meta.dtype == SafetensorsDType::F16 {
            let src: &[f16] = bytemuck::cast_slice(&bytes);
            for ch in 0..c {
                for t in 0..kd {
                    transposed[t * c + ch] = bf16::from_f32(src[ch * kd + t].to_f32());
                }
            }
        } else {
            let src: &[bf16] = bytemuck::cast_slice(&bytes);
            for ch in 0..c {
                for t in 0..kd {
                    transposed[t * c + ch] = src[ch * kd + t];
                }
            }
        }
        Tensor::from_bytes(
            self.ctx,
            bytemuck::cast_slice(&transposed),
            &[kd, c],
            DType::BF16,
        )
    }

    /// Fails if the checkpoint holds tensors lily neither consumed nor
    /// skip-listed — the guard against silent name-scheme drift.
    pub(crate) fn finish(&self) -> Result<()> {
        let consumed = self.consumed.borrow();
        let mut unconsumed: Vec<&str> = self
            .ckpt
            .names()
            .filter(|n| {
                !consumed.contains(*n)
                    && !self.skip_prefixes.iter().any(|p| n.starts_with(p))
            })
            .collect();
        unconsumed.sort_unstable();
        ensure!(
            unconsumed.is_empty(),
            "{} checkpoint tensors were not consumed (name-scheme drift?): {:?}{}",
            unconsumed.len(),
            &unconsumed[..unconsumed.len().min(8)],
            if unconsumed.len() > 8 { " ..." } else { "" }
        );
        Ok(())
    }
}

pub(crate) fn expect_shape(t: &Tensor, shape: &[usize], name: &str) -> Result<()> {
    ensure!(t.shape() == shape, "{name} shape {:?} != expected {shape:?}", t.shape());
    Ok(())
}

/// Greatest common divisor for word-alignment checks in [`infer_affine_bits`].
const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Infers MLX packed affine bit width in `{2, 3, 4, 5, 6, 8}` from packed
/// `U32` column count `cols` and logical input width `k`.
pub(crate) fn infer_affine_bits(cols: usize, k: usize) -> Option<usize> {
    if cols == 0 || k == 0 {
        return None;
    }
    let num = 32usize.checked_mul(cols)?;
    if !num.is_multiple_of(k) {
        return None;
    }
    let bits = num / k;
    match bits {
        2 | 3 | 4 | 5 | 6 | 8 => {
            let elem_align = 32 / gcd(32, bits);
            k.is_multiple_of(elem_align).then_some(bits)
        }
        _ => None,
    }
}

/// Extracts `k` unsigned `bits`-wide LSB-first codes from one packed `U32` row
/// (`bits ∈ {2, 3, 4, 5, 6, 8}`). Matches MLX's packed bit-stream layout across
/// 32-bit word boundaries.
#[cfg(test)]
pub(crate) fn unpack_qbits_u32_row(words: &[u32], k: usize, bits: usize) -> Vec<u32> {
    let mask = (1u32 << bits) - 1;
    let mut out = Vec::with_capacity(k);
    for i in 0..k {
        let bit_pos = i * bits;
        let w_idx = bit_pos / 32;
        let bit_off = bit_pos % 32;
        let mut q = (words[w_idx] >> bit_off) & mask;
        if bit_off + bits > 32 {
            q |= (words[w_idx + 1] << (32 - bit_off)) & mask;
        }
        out.push(q);
    }
    out
}

/// Losslessly unpacks MLX 4-bit affine codes (little-endian 2 codes per byte)
/// into 8-bit affine codes (1 byte per element, keeping identical scales and
/// biases) for mixed-width fused projections.
pub(crate) fn unpack_q4_to_q8_bytes(
    src: &[u8],
    dst: &mut [u8],
    rows: usize,
    k: usize,
) -> Result<()> {
    ensure!(k.is_multiple_of(8), "4-bit unpack requires k ({k}) divisible by 8");
    let src_row_bytes = k / 2;
    ensure!(
        src.len() == rows * src_row_bytes,
        "4-bit source len {} != expected {}",
        src.len(),
        rows * src_row_bytes
    );
    ensure!(
        dst.len() == rows * k,
        "8-bit dest len {} != expected {}",
        dst.len(),
        rows * k
    );
    for (&b, out) in src.iter().zip(dst.chunks_exact_mut(2)) {
        out[0] = b & 0x0F;
        out[1] = b >> 4;
    }
    Ok(())
}

/// Losslessly unpacks MLX 5-bit affine codes (little-endian 32 codes per 5
/// `u32` words = 20 bytes) into 8-bit affine codes (1 byte per element, keeping
/// identical scales and biases) for mixed-width fused projections.
pub(crate) fn unpack_q5_to_q8_bytes(
    src: &[u8],
    dst: &mut [u8],
    rows: usize,
    k: usize,
) -> Result<()> {
    ensure!(k.is_multiple_of(32), "5-bit unpack requires k ({k}) divisible by 32");
    let src_row_bytes = (k / 32) * 20;
    ensure!(
        src.len() == rows * src_row_bytes,
        "5-bit source len {} != expected {}",
        src.len(),
        rows * src_row_bytes
    );
    ensure!(
        dst.len() == rows * k,
        "8-bit dest len {} != expected {}",
        dst.len(),
        rows * k
    );
    for (src_chunk, dst_chunk) in src.chunks_exact(20).zip(dst.chunks_exact_mut(32)) {
        let mut words = [0u32; 5];
        for (w, bytes) in words.iter_mut().zip(src_chunk.chunks_exact(4)) {
            *w = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        }
        for (j, out) in dst_chunk.iter_mut().enumerate() {
            let bit = j * 5;
            let wi = bit / 32;
            let sh = bit % 32;
            let mut val = words[wi] >> sh;
            if sh > 27 {
                val |= words[wi + 1] << (32 - sh);
            }
            *out = (val & 0x1F) as u8;
        }
    }
    Ok(())
}

/// Losslessly unpacks MLX 6-bit affine codes (little-endian 16 codes per 3
/// `u32` words = 12 bytes) into 8-bit affine codes (1 byte per element, 4
/// elements per `u32` word, keeping identical scales and biases).
pub(crate) fn unpack_q6_to_q8_bytes(
    src: &[u8],
    dst: &mut [u8],
    rows: usize,
    k: usize,
) -> Result<()> {
    ensure!(k.is_multiple_of(16), "6-bit unpack requires k ({k}) divisible by 16");
    let src_row_bytes = (k / 16) * 12;
    let dst_row_bytes = k;
    ensure!(
        src.len() == rows * src_row_bytes,
        "6-bit source len {} != expected {}",
        src.len(),
        rows * src_row_bytes
    );
    ensure!(
        dst.len() == rows * dst_row_bytes,
        "8-bit dest len {} != expected {}",
        dst.len(),
        rows * dst_row_bytes
    );
    for (src_chunk, dst_chunk) in src.chunks_exact(12).zip(dst.chunks_exact_mut(16)) {
        let w0 = u32::from_le_bytes(src_chunk[0..4].try_into().expect("4 bytes"));
        let w1 = u32::from_le_bytes(src_chunk[4..8].try_into().expect("4 bytes"));
        let w2 = u32::from_le_bytes(src_chunk[8..12].try_into().expect("4 bytes"));
        dst_chunk[0] = (w0 & 0x3F) as u8;
        dst_chunk[1] = ((w0 >> 6) & 0x3F) as u8;
        dst_chunk[2] = ((w0 >> 12) & 0x3F) as u8;
        dst_chunk[3] = ((w0 >> 18) & 0x3F) as u8;
        dst_chunk[4] = ((w0 >> 24) & 0x3F) as u8;
        dst_chunk[5] = (((w0 >> 30) | (w1 << 2)) & 0x3F) as u8;
        dst_chunk[6] = ((w1 >> 4) & 0x3F) as u8;
        dst_chunk[7] = ((w1 >> 10) & 0x3F) as u8;
        dst_chunk[8] = ((w1 >> 16) & 0x3F) as u8;
        dst_chunk[9] = ((w1 >> 22) & 0x3F) as u8;
        dst_chunk[10] = (((w1 >> 28) | (w2 << 4)) & 0x3F) as u8;
        dst_chunk[11] = ((w2 >> 2) & 0x3F) as u8;
        dst_chunk[12] = ((w2 >> 8) & 0x3F) as u8;
        dst_chunk[13] = ((w2 >> 14) & 0x3F) as u8;
        dst_chunk[14] = ((w2 >> 20) & 0x3F) as u8;
        dst_chunk[15] = ((w2 >> 26) & 0x3F) as u8;
    }
    Ok(())
}

/// Converts little-endian IEEE 754 `f16` bytes into little-endian `bf16` bytes.
pub(crate) fn f16_bytes_to_bf16(src: &[u8], dst: &mut [u8]) {
    assert_eq!(src.len(), dst.len(), "f16_bytes_to_bf16 buffer length mismatch");
    assert!(src.len().is_multiple_of(2), "f16_bytes_to_bf16 odd byte length");
    for (s, d) in src.chunks_exact(2).zip(dst.chunks_exact_mut(2)) {
        let v = f16::from_le_bytes([s[0], s[1]]).to_f32();
        d.copy_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
}

/// Converts little-endian IEEE 754 `f16` bytes into little-endian `bf16` bytes
/// in place.
pub(crate) fn f16_bytes_to_bf16_in_place(buf: &mut [u8]) {
    assert!(buf.len().is_multiple_of(2), "f16_bytes_to_bf16_in_place odd byte length");
    for elem in buf.chunks_exact_mut(2) {
        let v = f16::from_le_bytes([elem[0], elem[1]]).to_f32();
        elem.copy_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
}

/// Repeats each BF16 group value in `[rows, src_cols]` `repeat` times along
/// the group axis into `[rows, src_cols * repeat]` (raw little-endian bytes).
pub(crate) fn upscale_bf16_groups(
    src: &[u8],
    dst: &mut [u8],
    rows: usize,
    src_cols: usize,
    repeat: usize,
) {
    debug_assert_eq!(src.len(), rows * src_cols * 2);
    debug_assert_eq!(dst.len(), rows * src_cols * repeat * 2);
    let mut out = dst.chunks_exact_mut(2);
    for elem in src.chunks_exact(2) {
        for _ in 0..repeat {
            if let Some(d) = out.next() {
                d.copy_from_slice(elem);
            }
        }
    }
}
