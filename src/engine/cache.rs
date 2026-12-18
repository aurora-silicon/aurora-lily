//! Session storage operations shared by the generation graphs. The owner
//! chooses which tensors are append-only, which need a checkpoint, and when
//! the GPU has stopped using a buffer. None of the host operations submit work.

use crate::metal::{BlitCopy, MetalContext};
use crate::tensor::Tensor;
use anyhow::{Result, ensure};

/// A sliding window and its physical capacity, including write-ahead slots.
#[derive(Clone, Copy)]
pub(crate) struct Ring {
    pub window: usize,
    pub slots: usize,
}

impl Ring {
    /// Split the live rows below `pos` at the physical wrap. A short prefix
    /// uses only the rows that exist. The order is also the on-disk order.
    pub fn runs(self, pos: usize) -> impl Iterator<Item = (usize, usize)> {
        let rows = pos.min(self.window);
        let start = (pos - rows) % self.slots;
        let first = rows.min(self.slots - start);
        [(start, first), (0, rows - first)].into_iter().filter(|&(_, n)| n != 0)
    }

    /// A restore populated the window at `fed_from`. Newer writes include
    /// provisional rows that may have been rejected by the verifier.
    pub fn holds(
        self,
        current: usize,
        fed_from: usize,
        pos: usize,
        ahead: usize,
    ) -> bool {
        fed_from <= pos
            && pos <= current
            && ahead <= self.slots
            && current - pos.saturating_sub(self.window) <= self.slots - ahead
    }

    /// Byte offsets in the live ring and the packed checkpoint, then size.
    pub fn transfers(
        self,
        pos: usize,
        stride: usize,
    ) -> impl Iterator<Item = (usize, usize, usize)> {
        self.runs(pos).scan(0, move |packed, (start, count)| {
            let bytes = count * stride;
            let transfer = (start * stride, *packed, bytes);
            *packed += bytes;
            Some(transfer)
        })
    }
}

/// Copy an idle shared-storage prefix. Views already include their offsets.
#[inline]
pub(crate) fn host_copy(src: &Tensor, dst: &Tensor, bytes: usize) {
    host_copy_at(src, 0, dst, 0, bytes);
}

#[inline]
pub(crate) fn host_copy_at(
    src: &Tensor,
    from: usize,
    dst: &Tensor,
    to: usize,
    bytes: usize,
) {
    assert!(from <= src.byte_len() && bytes <= src.byte_len() - from);
    assert!(to <= dst.byte_len() && bytes <= dst.byte_len() - to);
    // SAFETY: both ranges are in idle, host-visible tensors. Views of one
    // allocation may overlap, which ptr::copy permits.
    unsafe {
        std::ptr::copy(src.contents_ptr().add(from), dst.contents_ptr().add(to), bytes);
    }
}

/// Copy a typed prefix without constructing temporary tensor views.
pub(crate) fn copy_prefix(src: &Tensor, dst: &Tensor, elements: usize) -> Result<()> {
    ensure!(
        src.dtype() == dst.dtype()
            && elements <= src.numel()
            && elements <= dst.numel(),
        "incompatible cache prefix of {elements} elements"
    );
    host_copy(src, dst, elements * src.dtype().size());
    Ok(())
}

pub(crate) fn clone_tensor(ctx: &MetalContext, src: &Tensor) -> Result<Tensor> {
    let dst = Tensor::zeros(ctx, src.shape(), src.dtype())?;
    host_copy(src, &dst, src.byte_len());
    Ok(dst)
}

/// Larger recurrent states already use a single GPU submission. Keep source
/// order and copy only its live allocation when a destination has grown.
pub(crate) fn blit_tensors<'a>(
    ctx: &MetalContext,
    pairs: impl Iterator<Item = (&'a Tensor, &'a Tensor)>,
) -> Result<()> {
    let copies: Vec<_> = pairs
        .map(|(src, dst)| BlitCopy {
            src,
            src_offset: 0,
            dst,
            dst_offset: 0,
            len: src.byte_len(),
        })
        .collect();
    ctx.blit_copy(&copies)
}

#[cfg(test)]
#[path = "../../tests/unit/engine/cache.rs"]
mod tests;
