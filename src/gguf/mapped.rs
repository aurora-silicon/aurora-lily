//! Build GPU views over selected GGUF ranges without copying the weights.

use super::{GgmlType, Gguf, TensorInfo};
use crate::kernels::glm53::QWeight;
use crate::metal::{Buffer, MetalContext};
use crate::tensor::{DType, Tensor};
use anyhow::{Context as _, Result, ensure};

/// Mapped regions are at most this large (single tensors larger than it get
/// a region of their own).
const REGION_BYTES: u64 = 1 << 30;

/// The tensors of a GGUF file, mapped (GLM's, DeepSeek's, Qwen3.6's and
/// Gemma 4's models).
pub(crate) struct Mapped {
    tensors: std::collections::HashMap<String, (Buffer, usize, TensorInfo)>,
    pub(crate) buffers: Vec<Buffer>,
    lora: Option<std::rc::Rc<crate::lora::LoraSet>>,
}

/// Count the union of the selected file ranges in offset order. Gaps left
/// by streamed weights cost nothing. Aliases count only once. This is a
/// lower bound before page rounding, workspaces and the session cache.
#[cfg(target_os = "linux")]
fn check_mapping_size(
    ranges: impl Iterator<Item = (u64, u64)>,
    heap: u64,
) -> Result<()> {
    let (mut end, mut needed) = (0u64, 0u64);
    for (start, bytes) in ranges {
        let next = start.checked_add(bytes).context("GGUF range overflow")?;
        needed += next.saturating_sub(start.max(end));
        end = end.max(next);
    }
    const GIB: f64 = (1u64 << 30) as f64;
    ensure!(
        needed <= heap,
        "selected GGUF weights alone need at least {:.2} GiB, exceeding the Vulkan heap of {:.2} GiB. Use a smaller quantization or a device with a larger heap",
        needed as f64 / GIB,
        heap as f64 / GIB
    );
    Ok(())
}

impl Mapped {
    pub(crate) fn map(ctx: &MetalContext, g: &Gguf) -> Result<Self> {
        Self::map_only(ctx, g, |_| true)
    }

    /// [`Self::map`] of the tensors `keep` selects only (Qwen3.6's MTP file
    /// also carries copies of the embedding and LM head it does not need).
    pub(crate) fn map_only(
        ctx: &MetalContext,
        g: &Gguf,
        keep: impl Fn(&TensorInfo) -> bool,
    ) -> Result<Self> {
        /// Break mapped regions across skipped gaps larger than 1 MiB (e.g.,
        /// skipped routed-expert tensors when streaming experts from SSD) so
        /// filtered-out ranges are not pinned into GPU memory.
        const MAX_MAPPED_GAP: u64 = 1 << 20;
        let mut order: Vec<&TensorInfo> =
            g.tensors.iter().filter(|t| keep(t)).collect();
        order.sort_by_key(|t| t.offset);
        // Metal's recommended working set is advisory. Vulkan mappings
        // all come from the same fixed heap on this backend.
        #[cfg(target_os = "linux")]
        check_mapping_size(
            order.iter().map(|t| (t.offset, t.bytes)),
            ctx.recommended_working_set() as u64,
        )
        .with_context(|| format!("mapping {}", g.path.display()))?;
        let mut tensors = std::collections::HashMap::new();
        let mut buffers = Vec::new();
        let mut i = 0;
        while i < order.len() {
            let start = order[i].offset;
            let mut end = start + order[i].bytes;
            let mut j = i + 1;
            while j < order.len()
                && order[j].offset.saturating_sub(end) <= MAX_MAPPED_GAP
                && order[j].offset + order[j].bytes - start <= REGION_BYTES
            {
                end = order[j].offset + order[j].bytes;
                j += 1;
            }
            let (buf, inner) = ctx
                .new_buffer_mapped(&g.path, start, usize::try_from(end - start)?)
                .with_context(|| format!("mapping {} bytes at {start}", end - start))?;
            for t in &order[i..j] {
                let at = inner + usize::try_from(t.offset - start)?;
                tensors.insert(t.name.clone(), (buf.clone(), at, (*t).clone()));
            }
            buffers.push(buf);
            i = j;
        }
        Ok(Self { tensors, buffers, lora: None })
    }

    pub(crate) fn from_buffers(buffers: Vec<Buffer>) -> Self {
        Self { tensors: std::collections::HashMap::new(), buffers, lora: None }
    }

    /// Attaches an optional runtime LoRA adapter set so every `Mapped::q` call
    /// automatically matches and attaches its adapter slices.
    pub(crate) fn with_lora(
        mut self,
        lora: Option<std::rc::Rc<crate::lora::LoraSet>>,
    ) -> Self {
        self.lora = lora;
        self
    }

    pub(crate) fn buffers(&self) -> Vec<Buffer> {
        self.buffers.clone()
    }

    pub(crate) fn get(&self, name: &str) -> Result<&(Buffer, usize, TensorInfo)> {
        self.tensors.get(name).with_context(|| format!("GGUF has no tensor {name}"))
    }

    pub(crate) fn q(&self, name: &str) -> Result<QWeight> {
        let (buf, at, t) = self.get(name)?;
        let whole = Tensor::from_buffer(buf.clone(), &[buf.length()], DType::I8)?;
        let view = whole.view(*at, &[t.bytes as usize])?;
        let mut q = QWeight::new(view, t.ty, t.row_len(), t.rows())?;
        if let Some(ref lora) = self.lora {
            q.lora = lora.match_tensor(name, q.rows, q.cols)?;
        }
        Ok(q)
    }

    pub(crate) fn f32(&self, name: &str) -> Result<Tensor> {
        let (buf, at, t) = self.get(name)?;
        ensure!(t.ty == GgmlType::F32, "{name} is {:?}, expected F32", t.ty);
        ensure!(at % 4 == 0, "{name} is not 4-byte aligned in its mapping");
        let n = t.row_len() * t.rows();
        let whole = Tensor::from_buffer(buf.clone(), &[buf.length() / 4], DType::F32)?;
        whole.view(at / 4, &[n])
    }

    /// Raw bytes as I8 (the BF16 `pool_ape`).
    pub(crate) fn bytes(&self, name: &str) -> Result<Tensor> {
        let (buf, at, t) = self.get(name)?;
        let whole = Tensor::from_buffer(buf.clone(), &[buf.length()], DType::I8)?;
        whole.view(*at, &[t.bytes as usize])
    }
}

#[cfg(test)]
#[path = "../../tests/unit/gguf/mapped.rs"]
mod tests;
