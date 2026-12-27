//! Memory accounting, KV cache format reporting, and weight-buffer residency
//! policy for [`GraphModel`].

use anyhow::Result;

use crate::engine::MemoryPolicy;
use crate::kernels::attention::KvFormat;
use crate::metal::Buffer;

use super::{GraphBackend, GraphModel};

impl MemoryPolicy for GraphModel {
    fn uses_single_session_expert_plan(&self) -> bool {
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.uses_single_session_expert_plan(),
            _ => false,
        }
    }

    fn expert_cache_stats(&self) -> Option<crate::experts::ExpertCacheStats> {
        match &self.backend {
            GraphBackend::Gemma4(exec) => exec.expert_cache_stats(),
            GraphBackend::Qwen4Exp(exec) => exec.expert_cache_stats(),
            GraphBackend::Inkling2(exec) => exec.expert_cache_stats(),
            _ => None,
        }
    }

    fn expert_cache_slots(&self) -> Option<usize> {
        match &self.backend {
            GraphBackend::Gemma4(exec) => exec.expert_cache_slots(),
            GraphBackend::Qwen4Exp(exec) => exec.expert_cache_slots(),
            GraphBackend::Inkling2(exec) => exec.expert_cache_slots(),
            _ => None,
        }
    }

    fn prefill_chunk_tokens(&self) -> Option<usize> {
        Some(self.prefill_chunk)
    }

    fn ngram_table_bytes(&self) -> Option<u64> {
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.ngram_table_bytes(),
            _ => None,
        }
    }

    fn warm_storage(&self, lock: bool) -> Result<u64> {
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.warm_storage(lock),
            _ => Ok(0),
        }
    }

    fn paged_table(&self) -> Option<std::sync::Arc<crate::engine::ngram::PagedTable>> {
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.paged_table(),
            _ => None,
        }
    }

    fn paged_storage_bytes(&self) -> usize {
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.paged_storage_bytes(),
            _ => 0,
        }
    }

    fn extra_resident_bytes(&self) -> usize {
        match &self.backend {
            GraphBackend::Generic(graph) => graph.ane_non_vulkan_bytes(),
            GraphBackend::Gemma4(exec) => exec.extra_resident_bytes(),
            GraphBackend::Glimmer(exec) => exec.extra_resident_bytes(),
            GraphBackend::Qwen4Exp(exec) => exec.ane_non_vulkan_bytes(),
            GraphBackend::Inkling2(exec) => exec.extra_resident_bytes(),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.extra_resident_bytes(),
            _ => 0,
        }
    }

    fn planned_memory(&self) -> Option<u64> {
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.planned_memory(),
            _ => None,
        }
    }

    fn memory_limit(&self) -> Option<u64> {
        dispatch_backend!(&self.backend, |exec| exec.memory_limit())
    }

    fn session_reserve(&self) -> Option<u64> {
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.session_reserve(),
            _ => None,
        }
    }

    fn acquire_reserve(&self) -> Option<u64> {
        match &self.backend {
            GraphBackend::Generic(graph) => graph.acquire_reserve(),
            GraphBackend::Gemma4(exec) => exec.acquire_reserve(),
            GraphBackend::Glimmer(exec) => exec.acquire_reserve(),
            GraphBackend::Glm53(exec) => exec.acquire_reserve(),
            GraphBackend::Ds4(exec) => exec.acquire_reserve(),
            GraphBackend::Qwen4Exp(exec) => exec.acquire_reserve(),
            GraphBackend::Inkling2(exec) => exec.acquire_reserve(),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(_) => None,
        }
    }

    fn bytes_per_token(&self) -> usize {
        dispatch_backend!(
            &self.backend,
            generic: |graph| graph
                .kv_shapes
                .iter()
                .map(|&(kvh, hd)| 2 * kvh * graph.kv_format.row_bytes(hd))
                .sum(),
            other: |exec| exec.bytes_per_token()
        )
    }

    fn kv_format(&self) -> KvFormat {
        match &self.backend {
            GraphBackend::Generic(graph) => graph.kv_format,
            GraphBackend::Qwen4Exp(exec) => exec.kv_format(),
            GraphBackend::Inkling2(exec) => exec.kv_format(),
            _ => KvFormat::Bf16,
        }
    }

    fn kv_format_name(&self) -> &'static str {
        match &self.backend {
            GraphBackend::Generic(graph) => graph.kv_format.name(),
            GraphBackend::Gemma4(_) => "f16",
            GraphBackend::Glimmer(exec) => exec.kv_format_name(),
            GraphBackend::Glm53(_) => "f16",
            GraphBackend::Ds4(_) => "f16",
            GraphBackend::Qwen4Exp(exec) => exec.kv_format().name(),
            GraphBackend::Inkling2(exec) => exec.kv_format_name(),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.kv_format_name(),
        }
    }

    fn cache_budget_floor(&self) -> Option<usize> {
        match &self.backend {
            GraphBackend::Generic(_) => {
                Some(self.bytes_per_token().saturating_mul(256).max(1 << 20))
            }
            GraphBackend::Gemma4(exec) => Some(exec.cache_budget_floor().max(1 << 20)),
            GraphBackend::Glimmer(exec) => {
                Some(exec.session_bytes(256, 0).max(1 << 20))
            }
            GraphBackend::Glm53(exec) => Some(exec.session_bytes(256, 0).max(1 << 20)),
            GraphBackend::Ds4(exec) => Some(exec.session_bytes(256, 0).max(1 << 20)),
            GraphBackend::Qwen4Exp(exec) => {
                Some(exec.session_bytes(256, 0).max(1 << 20))
            }
            GraphBackend::Inkling2(exec) => {
                Some(exec.session_bytes(256, 0).max(1 << 20))
            }
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => {
                Some(exec.cache_budget_floor().max(1 << 20))
            }
        }
    }

    fn weight_buffers(&self) -> Vec<Buffer> {
        match &self.backend {
            GraphBackend::Generic(graph) => graph.weight_buffers(),
            GraphBackend::Gemma4(exec) => exec.weight_buffer_handles(),
            GraphBackend::Glimmer(exec) => exec.owned_weight_buffers(),
            GraphBackend::Glm53(exec) => exec.weight_buffer_handles(),
            GraphBackend::Ds4(exec) => exec.weight_buffer_handles(),
            GraphBackend::Qwen4Exp(exec) => exec.weight_buffer_handles(),
            GraphBackend::Inkling2(exec) => exec.weight_buffer_handles(),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.weight_buffer_handles(),
        }
    }

    fn session_bytes(&self, capacity: usize, checkpoints: usize) -> Option<u64> {
        dispatch_backend!(
            &self.backend,
            generic: |graph| Some(graph.session_bytes_for(capacity, checkpoints)),
            other: |exec| Some(exec.session_bytes(capacity, checkpoints) as u64)
        )
    }
}
