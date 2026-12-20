//! Native oMLX / MLX safetensors checkpoint loader for GLM 5.3 Flash
//! (`Jundot/GLM-5.3-Flash-oQ2e-mtp`, `model_type: "glm5_next"`).
//!
//! Loads affine MLX quantized projections (`bits ∈ {2, 3, 4, 5, 6, 8}`,
//! `group_size ∈ {32, 64, 128}`) and OCP MXFP8 (`gs = 32`) directly into
//! [`QWeight::from_mlx`] with zero GGUF repacking, flattening 3D MoE
//! `switch_mlp` tensors `[E, out, words]` into `[E * out, words]`.
//! Hyper-connection control projections (`attn_hc.fn`, `ffn_hc.fn`) stay
//! unquantized `BF16`/`F16` as required by `glm53::hc_post_mix`.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context as _, Result, bail, ensure};
use half::{bf16, f16};

use super::config::{Config, LayerKind};
use super::model::{
    AttnW, DsaW, FfnW, Glm53Model, HcW, IndexerW, KdaW, LayerW, NextnW,
};
use crate::gguf::{GgmlType, Gguf};
use crate::kernels::glm53::QWeight;
use crate::metal::{Buffer, MetalContext};
use crate::safetensors::{Checkpoint, SafetensorsDType, TensorMeta};
use crate::tensor::{DType, Tensor};
use crate::weights::QuantWeights;

/// Builds a valid empty GGUF v3 header handle so [`Glm53Model::gguf`] and
/// [`Ds4Model::gguf`](crate::deepseek4::Ds4Model::gguf) keep their public
/// field type without altering unrelated GGUF-only binaries.
pub(crate) fn empty_gguf() -> Result<Gguf> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir()
        .join(format!("lily-mlx-empty-{}-{seq}.gguf", std::process::id()));
    struct Guard(std::path::PathBuf);
    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let mut header = Vec::with_capacity(24);
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3u32.to_le_bytes()); // version 3
    header.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
    header.extend_from_slice(&0u64.to_le_bytes()); // kv_count
    std::fs::write(&path, &header)
        .with_context(|| format!("writing temporary stub {}", path.display()))?;
    let _guard = Guard(path.clone());
    Gguf::open(&path)
}

/// Returns `true` when `dir` is a GLM-5.3 / `glm5_next` MLX / oMLX safetensors
/// directory compatible with this loader.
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

/// Computes a deterministic checkpoint identity for a safetensors directory,
/// hashing `config.json` and every shard's `file_generation` (dev, inode, ctime,
/// size) so in-place re-conversions invalidate disk-tier caches.
pub(crate) fn dir_checkpoint_id(dir: &Path, cfg_bytes: &[u8]) -> Result<String> {
    let mut material = Vec::with_capacity(cfg_bytes.len() + 256);
    material.extend_from_slice(b"mlx-dir-v2\0");
    material.extend_from_slice(cfg_bytes);
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .with_context(|| format!("listing {}", dir.display()))?
        .filter_map(|e| e.ok())
        .filter(|e| {
            let n = e.file_name();
            let s = n.to_string_lossy();
            s.ends_with(".safetensors") || s == "model.safetensors.index.json"
        })
        .collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        material.push(b'\0');
        material.extend_from_slice(entry.file_name().to_string_lossy().as_bytes());
        material.push(b'=');
        material.extend_from_slice(
            crate::engine::checkpoint::file_generation(&path)?.as_bytes(),
        );
    }
    let hash = crate::sha256::hex(&crate::sha256::sha256(&material));
    let generation = crate::engine::checkpoint::file_generation(dir)?;
    Ok(format!("{hash}-{generation}"))
}

/// Reads any safetensors tensor's raw bytes, including dtypes parsed as
/// `SafetensorsDType::Other` (such as `I32` hash tables and `F16` APE tables).
pub(crate) fn read_raw_bytes(meta: &TensorMeta) -> Result<Vec<u8>> {
    let mut buf = vec![0u8; meta.byte_len()];
    let mut file = File::open(meta.shard())
        .with_context(|| format!("opening {}", meta.shard().display()))?;
    file.seek(SeekFrom::Start(meta.start()))
        .with_context(|| format!("seeking {}", meta.shard().display()))?;
    file.read_exact(&mut buf)
        .with_context(|| format!("reading {}", meta.shard().display()))?;
    Ok(buf)
}

/// Returns the parsed `quantization` JSON block for `base`, respecting
/// per-module overrides in `config.json`.
pub(crate) fn quant_spec<'a>(
    cfg_val: &'a serde_json::Value,
    base: &str,
) -> Option<(usize, usize, &'a str)> {
    let q = cfg_val.get("quantization")?;
    let def_gs = q.get("group_size").and_then(|v| v.as_u64()).unwrap_or(64) as usize;
    let def_bits = q.get("bits").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
    let def_mode = q.get("mode").and_then(|v| v.as_str()).unwrap_or("affine");
    // Exact key first, then stripped `language_model.` prefix.
    let candidates = [Some(base), base.strip_prefix("language_model.")];
    for cand in candidates.into_iter().flatten() {
        if let Some(ov) = q.get(cand).and_then(|v| v.as_object()) {
            let gs =
                ov.get("group_size").and_then(|v| v.as_u64()).unwrap_or(def_gs as u64)
                    as usize;
            let bits =
                ov.get("bits").and_then(|v| v.as_u64()).unwrap_or(def_bits as u64)
                    as usize;
            let mode = ov.get("mode").and_then(|v| v.as_str()).unwrap_or(def_mode);
            return Some((gs, bits, mode));
        }
    }
    Some((def_gs, def_bits, def_mode))
}

/// Helper holding the checkpoint handle and tracking allocated weight buffers.
pub(crate) struct MlxReader<'a> {
    pub ctx: &'a MetalContext,
    pub ckpt: &'a Checkpoint,
    pub cfg_val: &'a serde_json::Value,
    pub buffers: Vec<Buffer>,
}

impl<'a> MlxReader<'a> {
    pub fn new(
        ctx: &'a MetalContext,
        ckpt: &'a Checkpoint,
        cfg_val: &'a serde_json::Value,
    ) -> Self {
        Self { ctx, ckpt, cfg_val, buffers: Vec::new() }
    }

    pub fn has(&self, name: &str) -> bool {
        self.ckpt.meta(name).is_some()
    }

    pub fn meta(&self, name: &str) -> Result<&'a TensorMeta> {
        self.ckpt
            .meta(name)
            .with_context(|| format!("missing tensor {name} in checkpoint"))
    }

    pub fn alloc_bytes(
        &mut self,
        bytes: &[u8],
        shape: &[usize],
        dtype: DType,
    ) -> Result<Tensor> {
        let buf = self.ctx.new_buffer(bytes.len().max(1))?;
        if !bytes.is_empty() {
            // SAFETY: freshly allocated shared buffer of at least bytes.len().
            unsafe {
                core::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    buf.contents().as_ptr().cast::<u8>(),
                    bytes.len(),
                );
            }
        }
        self.buffers.push(buf.clone());
        Tensor::from_buffer(buf, shape, dtype)
    }

    pub fn alloc_f32(&mut self, vals: &[f32], shape: &[usize]) -> Result<Tensor> {
        self.alloc_bytes(bytemuck::cast_slice(vals), shape, DType::F32)
    }

    /// Reads raw bytes for a named tensor into a fresh GPU buffer.
    pub fn read_to_gpu(
        &mut self,
        name: &str,
        shape: &[usize],
        dtype: DType,
    ) -> Result<Tensor> {
        let meta = self.meta(name)?;
        let buf = self.ctx.new_buffer(meta.byte_len().max(1))?;
        if matches!(meta.dtype, SafetensorsDType::Other(_)) {
            let raw = read_raw_bytes(meta)?;
            // SAFETY: freshly allocated shared buffer matching raw.len().
            unsafe {
                core::ptr::copy_nonoverlapping(
                    raw.as_ptr(),
                    buf.contents().as_ptr().cast::<u8>(),
                    raw.len(),
                );
            }
        } else {
            self.ckpt.read_with(name, |m| {
                // SAFETY: freshly allocated shared buffer of exact byte_len.
                Ok(unsafe {
                    core::slice::from_raw_parts_mut(
                        buf.contents().as_ptr().cast::<u8>(),
                        m.byte_len(),
                    )
                })
            })?;
        }
        self.buffers.push(buf.clone());
        Tensor::from_buffer(buf, shape, dtype)
    }

    /// Reads any float tensor (`F32`, `BF16`, `F16`) as host `Vec<f32>`.
    pub fn read_as_f32_vec(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let meta = self.meta(name)?;
        let shape = meta.shape.clone();
        let raw = if matches!(meta.dtype, SafetensorsDType::Other(_)) {
            read_raw_bytes(meta)?
        } else {
            self.ckpt.read(name)?
        };
        let vals = match &meta.dtype {
            SafetensorsDType::F32 => raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            SafetensorsDType::BF16 => raw
                .chunks_exact(2)
                .map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect(),
            SafetensorsDType::F16 => raw
                .chunks_exact(2)
                .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect(),
            other => bail!("tensor {name} is {other:?}, expected F32/BF16/F16"),
        };
        Ok((shape, vals))
    }

    /// Reads a float tensor and uploads it as `F32` (flattening to `expected_len`
    /// if provided).
    pub fn tensor_f32(
        &mut self,
        name: &str,
        expected_len: Option<usize>,
    ) -> Result<Tensor> {
        let (_shape, vals) = self.read_as_f32_vec(name)?;
        if let Some(n) = expected_len {
            ensure!(
                vals.len() == n,
                "tensor {name} has {} elements, expected {n}",
                vals.len()
            );
        }
        let n = vals.len();
        self.alloc_f32(&vals, &[n])
    }

    /// Reads a float tensor and uploads it as `BF16` bytes (for `pool_ape` /
    /// `hc.fn`).
    pub fn tensor_bf16(&mut self, name: &str, expected_len: usize) -> Result<Tensor> {
        let meta = self.meta(name)?;
        if meta.dtype == SafetensorsDType::BF16 {
            let numel: usize = meta.shape.iter().product();
            ensure!(
                numel == expected_len,
                "{name} has {numel} elems, expected {expected_len}"
            );
            return self.read_to_gpu(name, &[expected_len], DType::BF16);
        }
        let (_shape, vals) = self.read_as_f32_vec(name)?;
        ensure!(
            vals.len() == expected_len,
            "{name} has {} elems, expected {expected_len}",
            vals.len()
        );
        let out: Vec<u16> =
            vals.into_iter().map(|v| bf16::from_f32(v).to_bits()).collect();
        self.alloc_bytes(bytemuck::cast_slice(&out), &[expected_len], DType::BF16)
    }

    /// Reads a float tensor and uploads it as `F16` bytes (for DeepSeek V4
    /// compressor `ape`).
    pub fn tensor_f16(&mut self, name: &str, expected_len: usize) -> Result<Tensor> {
        let meta = self.meta(name)?;
        if meta.dtype == SafetensorsDType::F16 {
            let numel: usize = meta.shape.iter().product();
            ensure!(
                numel == expected_len,
                "{name} has {numel} elems, expected {expected_len}"
            );
            return self.read_to_gpu(name, &[expected_len], DType::F16);
        }
        let (_shape, vals) = self.read_as_f32_vec(name)?;
        ensure!(
            vals.len() == expected_len,
            "{name} has {} elems, expected {expected_len}",
            vals.len()
        );
        let out: Vec<u16> =
            vals.into_iter().map(|v| f16::from_f32(v).to_bits()).collect();
        self.alloc_bytes(bytemuck::cast_slice(&out), &[expected_len], DType::F16)
    }

    /// Loads a projection weight (quantized affine, MXFP8, or unquantized
    /// `BF16`/`F16`/`F32`), flattening leading dims so 3D `[E, out, cols]`
    /// stacks become 2D `[E * out, cols]`.
    pub fn qweight(
        &mut self,
        base: &str,
        expected_cols: usize,
        expected_rows: usize,
    ) -> Result<QWeight> {
        let w_name = format!("{base}.weight");
        let s_name = format!("{base}.scales");
        let b_name = format!("{base}.biases");
        if self.has(&s_name) {
            let wm = self.meta(&w_name)?;
            let sm = self.meta(&s_name)?;
            ensure!(
                wm.shape.len() >= 2 && sm.shape.len() >= 2,
                "{base}: expected >=2D tensors"
            );
            let w_rows: usize = wm.shape[..wm.shape.len() - 1].iter().product();
            let s_rows: usize = sm.shape[..sm.shape.len() - 1].iter().product();
            ensure!(
                w_rows == expected_rows && s_rows == expected_rows,
                "{base}: rows {w_rows}/{s_rows}, expected {expected_rows}"
            );
            let w_last = *wm
                .shape
                .last()
                .ok_or_else(|| anyhow::anyhow!("{w_name}: empty shape"))?;
            let s_last = *sm
                .shape
                .last()
                .ok_or_else(|| anyhow::anyhow!("{s_name}: empty shape"))?;
            ensure!(
                s_last > 0 && expected_cols.is_multiple_of(s_last),
                "{base}: bad scales width {s_last} for cols {expected_cols}"
            );
            let group_size = expected_cols / s_last;

            if self.has(&b_name) {
                // MLX affine quantization.
                ensure!(
                    wm.dtype == SafetensorsDType::U32,
                    "{w_name}: expected U32, got {:?}",
                    wm.dtype
                );
                ensure!(
                    matches!(sm.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16),
                    "{s_name}: expected BF16 or F16, got {:?}",
                    sm.dtype
                );
                let bm = self.meta(&b_name)?;
                ensure!(
                    matches!(bm.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16),
                    "{b_name}: expected BF16 or F16, got {:?}",
                    bm.dtype
                );
                let s_is_f16 = sm.dtype == SafetensorsDType::F16;
                let b_is_f16 = bm.dtype == SafetensorsDType::F16;
                ensure!(
                    expected_cols.is_multiple_of(32),
                    "{base}: affine cols {expected_cols} not divisible by 32"
                );
                let block_words = expected_cols / 32;
                ensure!(
                    w_last.is_multiple_of(block_words),
                    "{w_name}: packed width {w_last} not divisible by {block_words}"
                );
                let bits = w_last / block_words;
                let codes = self.read_to_gpu(&w_name, &[w_rows, w_last], DType::U32)?;
                let scales = if s_is_f16 {
                    let mut raw = self.ckpt.read(&s_name)?;
                    crate::weights::f16_bytes_to_bf16_in_place(&mut raw);
                    self.alloc_bytes(&raw, &[s_rows, s_last], DType::BF16)?
                } else {
                    self.read_to_gpu(&s_name, &[s_rows, s_last], DType::BF16)?
                };
                let biases = if b_is_f16 {
                    let mut raw = self.ckpt.read(&b_name)?;
                    crate::weights::f16_bytes_to_bf16_in_place(&mut raw);
                    self.alloc_bytes(&raw, &[s_rows, s_last], DType::BF16)?
                } else {
                    self.read_to_gpu(&b_name, &[s_rows, s_last], DType::BF16)?
                };
                let qw = QuantWeights { codes, scales, biases, group_size, bits };
                return QWeight::from_mlx(qw);
            }

            // No `.biases`: OCP MXFP8 (`gs = 32, bits = 8`).
            ensure!(
                group_size == 32 && matches!(sm.dtype, SafetensorsDType::U8),
                "{base}: unexpected scale-only quant (gs={group_size}, scale dtype={:?})",
                sm.dtype
            );
            ensure!(
                !(wm.dtype == SafetensorsDType::U32 && w_last == expected_cols / 8),
                "{base}: MXFP4 weight must be converted with the MXFP4 repacker"
            );
            ensure!(
                expected_cols.is_multiple_of(32),
                "{base}: MXFP8 cols not multiple of 32"
            );
            let codes = match wm.dtype {
                SafetensorsDType::U32 => {
                    ensure!(
                        w_last == expected_cols / 4,
                        "{w_name}: U32 width {w_last} != {}",
                        expected_cols / 4
                    );
                    self.read_to_gpu(&w_name, &[w_rows, expected_cols / 4], DType::U32)?
                }
                SafetensorsDType::U8 | SafetensorsDType::F8E4M3 => {
                    ensure!(
                        w_last == expected_cols,
                        "{w_name}: byte width {w_last} != {expected_cols}"
                    );
                    self.read_to_gpu(&w_name, &[w_rows, expected_cols / 4], DType::U32)?
                }
                ref other => bail!("{w_name}: unexpected MXFP8 weight dtype {other:?}"),
            };
            let scales =
                self.read_to_gpu(&s_name, &[s_rows, expected_cols / 32], DType::I8)?;
            let biases = self.alloc_bytes(&[], &[0], DType::BF16)?;
            let qw = QuantWeights { codes, scales, biases, group_size: 32, bits: 8 };
            return QWeight::from_mlx(qw);
        }

        // Unquantized weight (`BF16`, `F16`, `F32`).
        let wm = self.meta(&w_name)?;
        ensure!(
            wm.shape.len() >= 2,
            "{w_name}: expected >=2D tensor, got {:?}",
            wm.shape
        );
        let rows: usize = wm.shape[..wm.shape.len() - 1].iter().product();
        let cols =
            *wm.shape.last().ok_or_else(|| anyhow::anyhow!("{w_name}: empty shape"))?;
        ensure!(
            rows == expected_rows && cols == expected_cols,
            "{w_name}: shape [{rows}, {cols}], expected [{expected_rows}, {expected_cols}]"
        );
        let (dtype, gty) = match &wm.dtype {
            SafetensorsDType::BF16 => (DType::BF16, GgmlType::Bf16),
            SafetensorsDType::F32 => (DType::F32, GgmlType::F32),
            SafetensorsDType::F16 => (DType::F16, GgmlType::F16),
            other => bail!("{w_name}: unsupported unquantized dtype {other:?}"),
        };
        let t = self.read_to_gpu(&w_name, &[rows * cols], dtype)?;
        QWeight::new(t, gty, cols, rows)
    }

    /// Loads an unquantized `BF16`/`F16` hyper-connection control matrix
    /// (`[hc_mix, hc_dim]`), converting from `F32` or dequantizing if needed so
    /// `glm53::hc_post_mix` always receives `GgmlType::Bf16` or `F16`.
    pub fn hc_fn(
        &mut self,
        base: &str,
        hc_dim: usize,
        hc_mix: usize,
    ) -> Result<QWeight> {
        let w_name = format!("{base}.weight");
        let s_name = format!("{base}.scales");
        if self.has(&s_name) {
            let deq = self.dequant_to_bf16(base, hc_dim, hc_mix)?;
            let t = self.alloc_bytes(
                bytemuck::cast_slice(&deq),
                &[hc_mix * hc_dim],
                DType::BF16,
            )?;
            return QWeight::new(t, GgmlType::Bf16, hc_dim, hc_mix);
        }
        let name = if self.has(&w_name) { w_name } else { base.to_string() };
        let wm = self.meta(&name)?;
        let numel: usize = wm.shape.iter().product();
        ensure!(
            numel == hc_mix * hc_dim,
            "{name}: {} elems, expected {hc_mix} * {hc_dim}",
            numel
        );
        match &wm.dtype {
            SafetensorsDType::BF16 => {
                let t = self.read_to_gpu(&name, &[hc_mix * hc_dim], DType::BF16)?;
                QWeight::new(t, GgmlType::Bf16, hc_dim, hc_mix)
            }
            SafetensorsDType::F16 => {
                let t = self.read_to_gpu(&name, &[hc_mix * hc_dim], DType::F16)?;
                QWeight::new(t, GgmlType::F16, hc_dim, hc_mix)
            }
            _ => {
                let t = self.tensor_bf16(&name, hc_mix * hc_dim)?;
                QWeight::new(t, GgmlType::Bf16, hc_dim, hc_mix)
            }
        }
    }

    /// Loads a `[rows]` HC param vector (`scale` or `base`) accepting either
    /// `{base}.weight` or bare `{base}`.
    pub fn hc_vec(&mut self, base: &str, len: usize) -> Result<Tensor> {
        let w = format!("{base}.weight");
        let name = if self.has(&w) { w } else { base.to_string() };
        self.tensor_f32(&name, Some(len))
    }

    /// Host-dequantizes a small MLX affine matrix into BF16 (used only if a
    /// checkpoint unexpectedly quantizes an HC control matrix).
    fn dequant_to_bf16(
        &self,
        base: &str,
        cols: usize,
        rows: usize,
    ) -> Result<Vec<u16>> {
        let w_raw = self.ckpt.read(&format!("{base}.weight"))?;
        let s_raw = self.ckpt.read(&format!("{base}.scales"))?;
        let b_name = format!("{base}.biases");
        ensure!(self.has(&b_name), "{base}: only affine dequant supported for HC fn");
        let b_raw = self.ckpt.read(&b_name)?;
        let wm = self.meta(&format!("{base}.weight"))?;
        let sm = self.meta(&format!("{base}.scales"))?;
        let w_last = *wm
            .shape
            .last()
            .ok_or_else(|| anyhow::anyhow!("{base}.weight: empty shape"))?;
        let s_last = *sm
            .shape
            .last()
            .ok_or_else(|| anyhow::anyhow!("{base}.scales: empty shape"))?;
        let gs = cols / s_last;
        let bits = w_last / (cols / 32);
        let mask = (1u32 << bits) - 1;
        let words: Vec<u32> = w_raw
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let scales: Vec<u16> =
            s_raw.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        let biases: Vec<u16> =
            b_raw.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                let bit_off = c * bits;
                let wi = r * w_last + bit_off / 32;
                let sh = bit_off % 32;
                let mut q = (words[wi] >> sh) & mask;
                if sh + bits > 32 {
                    q |= (words[wi + 1] << (32 - sh)) & mask;
                }
                let gi = r * s_last + c / gs;
                let s = bf16::from_bits(scales[gi]).to_f32();
                let b = bf16::from_bits(biases[gi]).to_f32();
                out.push(bf16::from_f32(s * q as f32 + b).to_bits());
            }
        }
        Ok(out)
    }

    /// Loads a 3D per-head projection (`embed_q` = `[H, kv_lora, key_dim]` or
    /// `unembed_out` = `[H, value_dim, kv_lora]`), transposing the last two
    /// dims per head if an unquantized checkpoint stores them swapped.
    fn head_3d(
        &mut self,
        base: &str,
        heads: usize,
        rows_per_head: usize,
        cols: usize,
    ) -> Result<QWeight> {
        let w_name = format!("{base}.weight");
        if self.has(&format!("{base}.scales")) {
            return self.qweight(base, cols, heads * rows_per_head);
        }
        let wm = self.meta(&w_name)?;
        if wm.shape == [heads, rows_per_head, cols]
            || wm.shape == [heads * rows_per_head, cols]
        {
            return self.qweight(base, cols, heads * rows_per_head);
        }
        if wm.shape == [heads, cols, rows_per_head] {
            let (_s, vals) = self.read_as_f32_vec(&w_name)?;
            let mut out = vec![0u16; heads * rows_per_head * cols];
            for h in 0..heads {
                let src_base = h * cols * rows_per_head;
                let dst_base = h * rows_per_head * cols;
                for r in 0..rows_per_head {
                    for c in 0..cols {
                        out[dst_base + r * cols + c] =
                            bf16::from_f32(vals[src_base + c * rows_per_head + r])
                                .to_bits();
                    }
                }
            }
            let t = self.alloc_bytes(
                bytemuck::cast_slice(&out),
                &[heads * rows_per_head * cols],
                DType::BF16,
            )?;
            return QWeight::new(t, GgmlType::Bf16, cols, heads * rows_per_head);
        }
        bail!(
            "{w_name}: unexpected shape {:?} (expected [{heads}, {rows_per_head}, {cols}] or transposed)",
            wm.shape
        );
    }

    /// Reads GLM 5.3 `self_attn.conv1d.weight` (`[3 * proj, conv]` in any
    /// singleton-padded layout) and splits it into `(q_conv, k_conv, v_conv)`.
    fn kda_conv(
        &mut self,
        name: &str,
        proj: usize,
        conv: usize,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (_shape, vals) = self.read_as_f32_vec(name)?;
        let per = proj * conv;
        ensure!(
            vals.len() == 3 * per,
            "{name}: {} elements, expected 3 * {proj} * {conv} = {}",
            vals.len(),
            3 * per
        );
        let q = self.alloc_f32(&vals[0..per], &[per])?;
        let k = self.alloc_f32(&vals[per..2 * per], &[per])?;
        let v = self.alloc_f32(&vals[2 * per..3 * per], &[per])?;
        Ok((q, k, v))
    }
}

/// Loads a GLM 5.3 Flash oMLX / MLX safetensors checkpoint directory.
pub fn load_model(ctx: &MetalContext, dir: &Path) -> Result<Glm53Model> {
    load_model_inner(ctx, dir, true)
}

/// [`load_model`] with optional full-shape validation (disabled only in small
/// synthetic unit tests).
pub(crate) fn load_model_inner(
    ctx: &MetalContext,
    dir: &Path,
    validate: bool,
) -> Result<Glm53Model> {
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
        embed.mlx.is_some() || embed.ty == GgmlType::Q8_0,
        "GLM-5.3 MLX checkpoint {model_prefix}embed_tokens must be MLX-quantized \
         (got unquantized {:?})",
        embed.ty
    );
    let output = r.qweight(lm_head_base, h, cfg.vocab)?;
    let output_norm = r.tensor_f32(&format!("{model_prefix}norm.weight"), Some(h))?;

    let kda_proj = cfg.kda_projection();
    let hq = cfg.n_head * cfg.key_dim;
    let mut layers = Vec::with_capacity(cfg.n_layer);
    for il in 0..cfg.n_layer {
        let p = format!("{model_prefix}layers.{il}.");
        let attn_norm = r.tensor_f32(&format!("{p}input_layernorm.weight"), Some(h))?;
        let ffn_norm =
            r.tensor_f32(&format!("{p}post_attention_layernorm.weight"), Some(h))?;
        let hc = if il < cfg.n_trunk {
            let side = |r: &mut MlxReader<'_>, kind: &str| -> Result<HcW> {
                let hp = format!("{p}{kind}_hc");
                Ok(HcW {
                    fn_w: r.hc_fn(&format!("{hp}.fn"), cfg.hc_dim(), cfg.hc_mix())?,
                    scale: r.hc_vec(&format!("{hp}.scale"), 3)?,
                    base: r.hc_vec(&format!("{hp}.base"), cfg.hc_mix())?,
                })
            };
            Some([side(&mut r, "attn")?, side(&mut r, "ffn")?])
        } else {
            None
        };
        let attn = match cfg.kinds[il] {
            LayerKind::Kda => {
                let sa = format!("{p}self_attn");
                let (q_conv, k_conv, v_conv) =
                    r.kda_conv(&format!("{sa}.conv1d.weight"), kda_proj, cfg.kda_conv)?;
                AttnW::Kda(KdaW {
                    q: r.qweight(&format!("{sa}.q_proj"), h, kda_proj)?,
                    k: r.qweight(&format!("{sa}.k_proj"), h, kda_proj)?,
                    v: r.qweight(&format!("{sa}.v_proj"), h, kda_proj)?,
                    f_a: r.qweight(
                        &format!("{sa}.forget_gate.f_a_proj"),
                        h,
                        cfg.kda_dim,
                    )?,
                    f_b: r.qweight(
                        &format!("{sa}.forget_gate.f_b_proj"),
                        cfg.kda_dim,
                        kda_proj,
                    )?,
                    beta: r.qweight(&format!("{sa}.b_proj"), h, cfg.kda_heads)?,
                    g_a: r.qweight(&format!("{sa}.g_a_proj"), h, cfg.kda_dim)?,
                    g_b: r.qweight(&format!("{sa}.g_b_proj"), cfg.kda_dim, kda_proj)?,
                    out: r.qweight(&format!("{sa}.o_proj"), kda_proj, h)?,
                    q_conv,
                    k_conv,
                    v_conv,
                    a_log: r.tensor_f32(
                        &format!("{sa}.forget_gate.A_log"),
                        Some(cfg.kda_heads),
                    )?,
                    dt_bias: r.tensor_f32(
                        &format!("{sa}.forget_gate.dt_bias"),
                        Some(kda_proj),
                    )?,
                    o_norm: r.tensor_f32(
                        &format!("{sa}.o_norm.weight"),
                        Some(cfg.kda_dim),
                    )?,
                })
            }
            LayerKind::Dsa => {
                let sa = format!("{p}self_attn");
                let indexer = if il < cfg.n_trunk {
                    let ix = format!("{sa}.indexer");
                    let ape_base = format!("{ix}.index_kpool_compress_ape");
                    let ape_name = if r.has(&format!("{ape_base}.weight")) {
                        format!("{ape_base}.weight")
                    } else {
                        ape_base
                    };
                    Some(IndexerW {
                        q_b: r.qweight(
                            &format!("{ix}.wq_b"),
                            cfg.q_lora,
                            cfg.indexer_heads * cfg.indexer_dim,
                        )?,
                        k: r.qweight(&format!("{ix}.wk"), h, cfg.indexer_dim)?,
                        proj: r.qweight(
                            &format!("{ix}.weights_proj"),
                            h,
                            cfg.indexer_heads,
                        )?,
                        gate: r.qweight(
                            &format!("{ix}.index_kpool_compress_gate"),
                            h,
                            cfg.indexer_dim,
                        )?,
                        norm_w: r.tensor_f32(
                            &format!("{ix}.k_norm.weight"),
                            Some(cfg.indexer_dim),
                        )?,
                        norm_b: r.tensor_f32(
                            &format!("{ix}.k_norm.bias"),
                            Some(cfg.indexer_dim),
                        )?,
                        ape: r.tensor_bf16(
                            &ape_name,
                            cfg.indexer_pool * cfg.indexer_dim,
                        )?,
                    })
                } else {
                    None
                };
                AttnW::Dsa(DsaW {
                    q_a: r.qweight(&format!("{sa}.q_a_proj"), h, cfg.q_lora)?,
                    q_a_norm: r.tensor_f32(
                        &format!("{sa}.q_a_layernorm.weight"),
                        Some(cfg.q_lora),
                    )?,
                    q_b: r.qweight(&format!("{sa}.q_b_proj"), cfg.q_lora, hq)?,
                    kv_a: r.qweight(
                        &format!("{sa}.kv_a_proj_with_mqa"),
                        h,
                        cfg.kv_lora,
                    )?,
                    kv_a_norm: r.tensor_f32(
                        &format!("{sa}.kv_a_layernorm.weight"),
                        Some(cfg.kv_lora),
                    )?,
                    k_b: r.head_3d(
                        &format!("{sa}.embed_q"),
                        cfg.n_head,
                        cfg.kv_lora,
                        cfg.key_dim,
                    )?,
                    v_b: r.head_3d(
                        &format!("{sa}.unembed_out"),
                        cfg.n_head,
                        cfg.value_dim,
                        cfg.kv_lora,
                    )?,
                    out: r.qweight(
                        &format!("{sa}.o_proj"),
                        cfg.n_head * cfg.value_dim,
                        h,
                    )?,
                    indexer,
                })
            }
        };
        let ffn = if cfg.is_moe(il) {
            let mp = format!("{p}mlp");
            FfnW::Moe {
                router: r.qweight(&format!("{mp}.gate"), h, cfg.n_expert)?,
                bias: r.tensor_f32(
                    &format!("{mp}.gate.e_score_correction_bias"),
                    Some(cfg.n_expert),
                )?,
                gate: r.qweight(
                    &format!("{mp}.switch_mlp.gate_proj"),
                    h,
                    cfg.n_expert * cfg.ff_expert,
                )?,
                up: r.qweight(
                    &format!("{mp}.switch_mlp.up_proj"),
                    h,
                    cfg.n_expert * cfg.ff_expert,
                )?,
                down: r.qweight(
                    &format!("{mp}.switch_mlp.down_proj"),
                    cfg.ff_expert,
                    cfg.n_expert * h,
                )?,
                sh_gate: r.qweight(
                    &format!("{mp}.shared_experts.gate_proj"),
                    h,
                    cfg.ff_expert,
                )?,
                sh_up: r.qweight(
                    &format!("{mp}.shared_experts.up_proj"),
                    h,
                    cfg.ff_expert,
                )?,
                sh_down: r.qweight(
                    &format!("{mp}.shared_experts.down_proj"),
                    cfg.ff_expert,
                    h,
                )?,
            }
        } else {
            let mp = format!("{p}mlp");
            FfnW::Dense {
                gate: r.qweight(&format!("{mp}.gate_proj"), h, cfg.ff_dense)?,
                up: r.qweight(&format!("{mp}.up_proj"), h, cfg.ff_dense)?,
                down: r.qweight(&format!("{mp}.down_proj"), cfg.ff_dense, h)?,
            }
        };
        layers.push(LayerW { attn_norm, ffn_norm, hc, attn, ffn });
    }

    let mp = format!("{model_prefix}layers.{}.", cfg.mtp_layer());
    let sh_norm_name = if r.has(&format!("{mp}shared_head.norm.weight")) {
        format!("{mp}shared_head.norm.weight")
    } else {
        format!("{mp}shared_head_norm.weight")
    };
    let nextn = NextnW {
        eh_proj: r.qweight(&format!("{mp}eh_proj"), 2 * h, h)?,
        enorm: r.tensor_f32(&format!("{mp}enorm.weight"), Some(h))?,
        hnorm: r.tensor_f32(&format!("{mp}hnorm.weight"), Some(h))?,
        shared_head_norm: r.tensor_f32(&sh_norm_name, Some(h))?,
    };

    let checkpoint_id = dir_checkpoint_id(dir, &cfg_bytes)?;
    #[cfg(target_os = "linux")]
    let checkpoint_id =
        format!("{checkpoint_id}-mu{}-m8{}", ctx.matrix_units(), ctx.matrix8_f16());

    let gguf = empty_gguf()?;
    let extra_buffers = r.buffers;
    Ok(Glm53Model::from_mlx_parts(
        cfg,
        checkpoint_id,
        gguf,
        extra_buffers,
        layers,
        nextn,
        embed,
        output,
        output_norm,
    ))
}

#[cfg(test)]
#[path = "../../tests/unit/glm53/mlx.rs"]
mod tests;
