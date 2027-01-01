//! Layer-major prompt prefill for experts streamed from the SSD: every chunk
//! of a group passes a layer before the first enters the next, so a layer's
//! experts are read once per group instead of once per chunk. The Gemma 4
//! form of `Qwen4ExpGraphExec::prefill_layer_major`.

use super::*;
use crate::experts::expert_store::GgufExpertStore;

/// Prompt tokens a group takes by default. Two F32 streams of 2816 values
/// make 22 KiB a token on 26B-A4B, 88 MiB a group, which come out of the
/// expert slots. A prefill can be cancelled between groups only, and Gemma
/// takes several times longer per token than Qwen4, so its groups are half as
/// long.
const LAYER_GROUP_ROWS: usize = 4 * PREFILL_CHUNK;

/// The group size `LILY_PREFILL_LAYER_GROUP` asks for, 0 without groups.
pub(super) fn configured_group_rows() -> usize {
    parse_group_rows(std::env::var("LILY_PREFILL_LAYER_GROUP").ok().as_deref())
}

/// Whole chunks of the widest prompt run, so that a group ends where a chunk
/// of any run width does and the chunks stay those of a prefill without
/// groups. A group of one chunk is none.
fn parse_group_rows(raw: Option<&str>) -> usize {
    let rows = raw.and_then(|v| v.parse::<usize>().ok()).unwrap_or(LAYER_GROUP_ROWS);
    let rows = rows.min(MAX_SEQ) / PREFILL_CHUNK * PREFILL_CHUNK;
    if rows > PREFILL_CHUNK { rows } else { 0 }
}

/// GPU bytes of [`LayerGroupScratch`].
pub(super) fn group_bytes(rows: usize, hidden: usize) -> u64 {
    let row = (2 * hidden * DType::F32.size() + DType::U32.size()) as u64;
    row.saturating_mul(rows as u64)
}

/// The slots left once a group's `streams` come out of the slab, `None` when
/// they would not hold a layer of every quantization.
pub(super) fn slots_beside_group(
    store: &GgufExpertStore,
    slots: &[usize],
    streams: u64,
) -> Option<Vec<usize>> {
    let left = store.slab_bytes(slots).checked_sub(streams)?;
    store.split_slots_for_budget(left).ok()
}

/// The `(layer, chunk)` passes of a group in the order they run.
fn passes(layers: usize, chunks: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..layers).flat_map(move |layer| (0..chunks).map(move |chunk| (layer, chunk)))
}

/// What the chunks of a group keep between layers.
pub(super) struct LayerGroupScratch {
    /// Prompt tokens per group.
    pub(super) rows: usize,
    tokens: Tensor,
    /// The residual streams, F32 `[rows * hidden]`.
    x: Tensor,
    /// The next layer's normed input, F32 `[rows * hidden]`.
    h: Tensor,
}

impl LayerGroupScratch {
    pub(super) fn new(ctx: &MetalContext, rows: usize, hidden: usize) -> Result<Self> {
        Ok(Self {
            rows,
            tokens: Tensor::zeros(ctx, &[rows], DType::U32)?,
            x: Tensor::zeros(ctx, &[rows * hidden], DType::F32)?,
            h: Tensor::zeros(ctx, &[rows * hidden], DType::F32)?,
        })
    }

    /// `sc` with the streams of the chunk of `len` rows at `offset`. A layer
    /// writes its attention output over `h`, so both names move together.
    fn chunk(
        &self,
        sc: &Gemma4GraphScratch,
        offset: usize,
        len: usize,
    ) -> Result<Gemma4GraphScratch> {
        let stream = |t: &Tensor| t.view(offset * sc.hidden, &[len * sc.hidden]);
        let h = stream(&self.h)?;
        Ok(Gemma4GraphScratch { x: stream(&self.x)?, attn: h.clone(), h, ..sc.clone() })
    }
}

impl Gemma4GraphExec {
    /// The size of a layer-major prefill's groups, when this model uses them.
    pub(super) fn layer_group_rows(&self) -> Option<usize> {
        #[cfg(target_os = "linux")]
        if self.ane.is_some() {
            return None;
        }
        (self.expert_cache.is_some() && self.layer_group > self.prefill_rows)
            .then_some(self.layer_group)
    }

    /// How many prompt tokens to feed at once when callers would feed
    /// `chunk`: a whole layer-major group, unless the chunk was made smaller
    /// to keep a prefill short.
    pub(crate) fn prefill_group(&self, chunk: usize) -> usize {
        match self.layer_group_rows() {
            Some(rows) if chunk >= self.prefill_rows => rows,
            _ => chunk,
        }
    }

    /// Runs `tokens`, up to a group of chunks, one layer at a time without
    /// advancing `state`. The passes are those of [`Self::run_rows`], one per
    /// layer and chunk with two in flight, and a layer sees the chunks in the
    /// same order, so the result is the same. Each chunk's streams wait in
    /// `group`; the other scratch is dead between passes.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_layer_major(
        &self,
        ctx: &MetalContext,
        state: &Gemma4GraphState,
        core: &UnifiedScratch,
        sc: &Gemma4GraphScratch,
        group: &LayerGroupScratch,
        tokens: &[u32],
        logits: Logits,
    ) -> Result<()> {
        struct Chunk {
            pos: usize,
            len: usize,
            tokens: Tensor,
            scratch: Gemma4GraphScratch,
        }
        let pos = state.core.pos();
        ensure!(
            pos + tokens.len() <= state.core.capacity(),
            "Gemma prefill group exceeds cache capacity"
        );
        write_u32s(&group.tokens, tokens)?;
        let chunks = (0..tokens.len())
            .step_by(self.prefill_rows)
            .map(|offset| {
                let len = (tokens.len() - offset).min(self.prefill_rows);
                Ok(Chunk {
                    pos: pos + offset,
                    len,
                    tokens: group.tokens.view(offset, &[len])?,
                    scratch: group.chunk(sc, offset, len)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if let Some(cache) = &self.expert_cache {
            cache.link().set_position(None);
        }
        let mut pending: VecDeque<PendingPass<'_>> = VecDeque::new();
        for (il, ci) in passes(self.cfg.n_layer, chunks.len()) {
            let c = &chunks[ci];
            let want = if ci + 1 == chunks.len() { logits } else { Logits::None };
            let pass = self.begin(ctx)?;
            pass.gate_host_waits();
            self.encode_rows(
                ctx,
                &pass,
                &ExecLayout::sequence_at(state, c.pos, c.len),
                core,
                &c.scratch,
                &c.tokens,
                None,
                None,
                want,
                None,
                il..il + 1,
                0,
            )?;
            while pending.len() >= 2 {
                if let Some(p) = pending.pop_front() {
                    p.wait()?;
                }
            }
            pending.push_back(pass.commit()?);
        }
        for p in pending {
            p.wait()?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/graph_ir/gemma4_layer_major.rs"]
mod tests;
