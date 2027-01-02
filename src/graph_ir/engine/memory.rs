//! Executors describe their own session layout and any optional storage.
//! The adapter reports these resources without guessing from a model ID.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use anyhow::Result;

use crate::engine::MemoryPolicy;
use crate::engine::ngram::{NgramTable, PagedTable};
use crate::experts::expert_cache::ExpertCache;
use crate::kernels::attention::KvFormat;
use crate::metal::Buffer;

use super::{GraphBackend, GraphModel};

/// Session sizing is mandatory even for dense models. A fixed precision
/// executor must name its actual format for diagnostics, independently
/// of the common attention kernels' format selector.
pub(in crate::graph_ir) trait ExecutorMemory {
    fn bytes_per_token(&self) -> usize;
    fn session_bytes(&self, capacity: usize, checkpoints: usize) -> u64;
    fn memory_limit(&self) -> Option<u64>;
    fn weight_buffer_handles(&self) -> Vec<Buffer>;
    fn kv_format_name(&self) -> &'static str;

    fn kv_format(&self) -> KvFormat {
        KvFormat::Bf16
    }

    /// Match the short-session admission probe unless the model needs a
    /// different minimum (e.g. a fixed ring or multiple recurrent copies).
    fn cache_budget_floor(&self) -> usize {
        usize::try_from(self.session_bytes(256, 0)).unwrap_or(usize::MAX)
    }

    fn expert_cache(&self) -> Option<&ExpertCache> {
        None
    }

    /// A cache alone does not imply that loading reserved exactly one session.
    fn uses_single_session_expert_plan(&self) -> bool {
        false
    }

    fn ngram_table(&self) -> Option<&NgramTable> {
        None
    }

    fn planned_memory(&self) -> Option<u64> {
        None
    }

    fn session_reserve(&self) -> Option<u64> {
        None
    }

    fn acquire_reserve(&self) -> Option<u64> {
        None
    }

    fn extra_resident_bytes(&self) -> usize {
        0
    }
}

impl GraphModel {
    fn expert_cache(&self) -> Option<&ExpertCache> {
        dispatch_backend!(&self.backend, |exec| exec.expert_cache())
    }

    fn ngram_table(&self) -> Option<&NgramTable> {
        dispatch_backend!(&self.backend, |exec| exec.ngram_table())
    }

    fn paged_ngram_table(&self) -> Option<&Arc<PagedTable>> {
        match self.ngram_table()? {
            NgramTable::Paged(table) => Some(table),
            NgramTable::Resident(_) => None,
        }
    }
}

impl MemoryPolicy for GraphModel {
    fn uses_single_session_expert_plan(&self) -> bool {
        dispatch_backend!(&self.backend, |exec| exec.uses_single_session_expert_plan())
    }

    fn expert_cache_stats(&self) -> Option<crate::experts::ExpertCacheStats> {
        self.expert_cache().map(|cache| cache.link().stats())
    }

    fn expert_cache_slots(&self) -> Option<usize> {
        self.expert_cache().map(ExpertCache::n_slots)
    }

    fn prefill_chunk_tokens(&self) -> Option<usize> {
        Some(match &self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.prefill_group(self.prefill_chunk),
            GraphBackend::Gemma4(exec) => exec.prefill_group(self.prefill_chunk),
            _ => self.prefill_chunk,
        })
    }

    fn ngram_table_bytes(&self) -> Option<u64> {
        self.ngram_table().map(NgramTable::storage_bytes)
    }

    fn warm_storage(&self, lock: bool) -> Result<u64> {
        let Some(table) = self.paged_ngram_table() else { return Ok(0) };
        Ok(table.preload(lock, &AtomicBool::new(false))?.resident)
    }

    fn paged_table(&self) -> Option<Arc<PagedTable>> {
        self.paged_ngram_table().cloned()
    }

    fn paged_storage_bytes(&self) -> usize {
        self.paged_ngram_table().map_or(0, |table| table.bytes() as usize)
    }

    fn extra_resident_bytes(&self) -> usize {
        dispatch_backend!(&self.backend, |exec| exec.extra_resident_bytes())
    }

    fn lent_bytes(&self) -> usize {
        let lender = self.expert_cache().and_then(ExpertCache::lender);
        lender.map_or(0, |lender| lender.lent_bytes())
    }

    fn planned_memory(&self) -> Option<u64> {
        dispatch_backend!(&self.backend, |exec| exec.planned_memory())
    }

    fn memory_limit(&self) -> Option<u64> {
        dispatch_backend!(&self.backend, |exec| exec.memory_limit())
    }

    fn session_reserve(&self) -> Option<u64> {
        dispatch_backend!(&self.backend, |exec| exec.session_reserve())
    }

    fn acquire_reserve(&self) -> Option<u64> {
        dispatch_backend!(&self.backend, |exec| exec.acquire_reserve())
    }

    fn bytes_per_token(&self) -> usize {
        dispatch_backend!(&self.backend, |exec| exec.bytes_per_token())
    }

    fn kv_format(&self) -> KvFormat {
        dispatch_backend!(&self.backend, |exec| exec.kv_format())
    }

    fn kv_format_name(&self) -> &'static str {
        dispatch_backend!(&self.backend, |exec| exec.kv_format_name())
    }

    fn cache_budget_floor(&self) -> Option<usize> {
        Some(
            dispatch_backend!(&self.backend, |exec| exec.cache_budget_floor())
                .max(1 << 20),
        )
    }

    fn weight_buffers(&self) -> Vec<Buffer> {
        dispatch_backend!(&self.backend, |exec| exec.weight_buffer_handles())
    }

    fn session_bytes(&self, capacity: usize, checkpoints: usize) -> Option<u64> {
        Some(dispatch_backend!(&self.backend, |exec| exec
            .session_bytes(capacity, checkpoints)))
    }
}
