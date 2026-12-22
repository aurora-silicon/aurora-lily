//! File-backed token embedding table read on demand instead of mapped into GPU
//! memory. Shared across GGUF models (Qwen3.8/Qwen4, Inkling 2 Mini) under a
//! memory limit (`--memory-limit-gb`).

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use anyhow::{Context as _, Result, ensure};
use half::bf16;

use crate::gguf::{GgmlType, dequantize};
use crate::tensor::{DType, Tensor};

/// A GGUF embedding table in a file: `rows` rows of `cols` values in `ty`
/// from byte `offset`.
pub struct PagedEmbed {
    file: File,
    offset: u64,
    rows: usize,
    cols: usize,
    ty: GgmlType,
    row_bytes: usize,
}

impl PagedEmbed {
    pub fn open(path: &Path, offset: u64, rows: usize, cols: usize) -> Result<Self> {
        Self::open_typed(path, offset, rows, cols, GgmlType::Bf16)
    }

    pub fn open_typed(
        path: &Path,
        offset: u64,
        rows: usize,
        cols: usize,
        ty: GgmlType,
    ) -> Result<Self> {
        let file =
            File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let row_bytes = ty.row_bytes(cols)?;
        let table_bytes = (rows as u64)
            .checked_mul(row_bytes as u64)
            .context("embedding table size overflow")?;
        let end = offset
            .checked_add(table_bytes)
            .context("embedding table end offset overflow")?;
        ensure!(
            file.metadata()?.len() >= end,
            "{} ends before its embedding table",
            path.display()
        );
        Ok(Self { file, offset, rows, cols, ty, row_bytes })
    }

    pub fn ty(&self) -> GgmlType {
        self.ty
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// The raw bytes of rows `start..start + n` in the table's storage type.
    pub fn read_rows(&self, start: usize, n: usize) -> Result<Vec<u8>> {
        let end = start.checked_add(n).context("embedding row range overflow")?;
        ensure!(end <= self.rows, "rows {start}..{end} past {}", self.rows);
        let byte_len = n
            .checked_mul(self.row_bytes())
            .context("embedding read length overflow")?;
        let off = (start as u64)
            .checked_mul(self.row_bytes() as u64)
            .and_then(|rel| self.offset.checked_add(rel))
            .context("embedding row offset overflow")?;
        let mut b = vec![0u8; byte_len];
        self.file.read_exact_at(&mut b, off)?;
        Ok(b)
    }

    /// Reads and dequantizes the rows of `tokens` directly into `F32`
    /// (`tokens.len() * cols` values) across GGUF block formats (including
    /// `IQ4_XS`).
    pub fn read_rows_f32(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let rb = self.row_bytes();
        let mut raw = vec![0u8; rb];
        let mut out = vec![0f32; tokens.len() * self.cols];
        for (i, &t) in tokens.iter().enumerate() {
            if i > 0 && t == tokens[i - 1] {
                let prev = (i - 1) * self.cols;
                out.copy_within(prev..prev + self.cols, i * self.cols);
                continue;
            }
            let idx = t as usize;
            ensure!(
                idx < self.rows,
                "token id {idx} outside the table of {}",
                self.rows
            );
            self.file.read_exact_at(&mut raw, self.offset + (idx * rb) as u64)?;
            let dst = &mut out[i * self.cols..(i + 1) * self.cols];
            if self.ty == GgmlType::F32 {
                for (o, b) in dst.iter_mut().zip(raw.chunks_exact(4)) {
                    *o = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                }
            } else {
                dequantize(self.ty, &raw, dst)?;
            }
        }
        Ok(out)
    }

    /// Writes the rows of `tokens` into `out` (`F32` `[tokens.len(), cols]` at
    /// its start) without BF16 rounding. The GPU must not be reading `out`.
    pub fn fill_f32(&self, tokens: &[u32], out: &Tensor) -> Result<()> {
        ensure!(
            out.dtype() == DType::F32 && out.numel() >= tokens.len() * self.cols,
            "embedding rows into {:?} of {}",
            out.dtype(),
            out.numel()
        );
        if tokens.is_empty() {
            return Ok(());
        }
        let rows = self.read_rows_f32(tokens)?;
        out.view(0, &[tokens.len() * self.cols])?
            .write_bytes(bytemuck::cast_slice(&rows))
    }

    /// Writes the rows of `tokens` into `out` (bfloat `[tokens.len(),
    /// cols]` at its start). The GPU must not be reading `out`.
    pub fn fill(&self, tokens: &[u32], out: &Tensor) -> Result<()> {
        ensure!(
            out.dtype() == DType::BF16 && out.numel() >= tokens.len() * self.cols,
            "embedding rows into {:?} of {}",
            out.dtype(),
            out.numel()
        );
        if tokens.is_empty() {
            return Ok(());
        }
        let rb = self.row_bytes();
        let mut raw = vec![0u8; tokens.len() * rb];
        for (row, &t) in raw.chunks_exact_mut(rb).zip(tokens) {
            let t = t as usize;
            ensure!(t < self.rows, "token id {t} outside the table of {}", self.rows);
            self.file.read_exact_at(row, self.offset + (t * rb) as u64)?;
        }
        if self.ty == GgmlType::Bf16 {
            return out.view(0, &[tokens.len() * self.cols])?.write_bytes(&raw);
        }
        let mut f32_row = vec![0f32; self.cols];
        let mut bf = vec![bf16::ZERO; tokens.len() * self.cols];
        for (src, dst) in raw.chunks_exact(rb).zip(bf.chunks_exact_mut(self.cols)) {
            dequantize(self.ty, src, &mut f32_row)?;
            for (o, &v) in dst.iter_mut().zip(&f32_row) {
                *o = bf16::from_f32(v);
            }
        }
        out.view(0, &[tokens.len() * self.cols])?.write_bytes(bytemuck::cast_slice(&bf))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/gguf/embed.rs"]
mod tests;
