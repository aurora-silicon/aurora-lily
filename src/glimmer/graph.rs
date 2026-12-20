//! F32 residuals, in-place GGUF projections and gated GQA. Short runs
//! share the decode GEMV reduction, including the rows of a verifier.

use super::cache::State;
use super::*;
use crate::dflash2::DFlash2Scratch;
use crate::engine::{ScratchApi, rows::Layout};
use crate::kernels::sample::{DraftDists, SamplerScratch};
use crate::kernels::{
    Arg, dflash2 as df, gemma4, glm53::GemvMode, inkling2, projection::ProjectionRows,
    u32_bytes,
};
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
use crate::tensor::DType;
use anyhow::Context;

const PARTIAL_ROW: usize = 32 * inkling2::ATTN_SPLIT_MAX_CHUNKS * 130;

/// Verification after a turn must use the probabilities that produced the
/// saved proposals, along with the same request's penalty counts.
pub(super) struct SessionSampler {
    pub(super) sampler: SamplerScratch,
    pub(super) dists: DraftDists,
    pub(super) staged: Vec<u32>,
}

impl SessionSampler {
    pub(super) fn new(ctx: &MetalContext) -> Result<Self> {
        Ok(Self {
            sampler: SamplerScratch::new(ctx, VOCAB)?,
            dists: DraftDists::new(ctx, VERIFY)?,
            staged: vec![],
        })
    }
}

/// Host copy of the active speculative draft tree staged in `Scratch.tree`.
#[cfg(target_os = "linux")]
#[derive(Clone, Debug)]
pub(super) struct DraftTree {
    pub(super) tokens: Vec<u32>,
    pub(super) parents: Vec<u32>,
}

/// GPU scratch for 16-node SpecInfer tree speculation (~256 KB).
#[cfg(target_os = "linux")]
pub(super) struct TreeScratch {
    pub(super) tokens: Tensor,
    pub(super) parents: Tensor,
    pub(super) depths: Tensor,
    pub(super) masks: Tensor,
    pub(super) meta: Tensor,
    pub(super) path_nodes: Tensor,
    pub(super) q_pack: Tensor,
    pub(super) host: Option<DraftTree>,
}

#[cfg(target_os = "linux")]
impl TreeScratch {
    fn new(ctx: &MetalContext) -> Result<Self> {
        let u = |n| Tensor::zeros(ctx, &[n], DType::U32);
        Ok(Self {
            tokens: u(VERIFY)?,
            parents: u(VERIFY)?,
            depths: u(VERIFY)?,
            masks: u(VERIFY)?,
            meta: u(2)?,
            path_nodes: u(VERIFY)?,
            q_pack: u(VERIFY * inkling2::GLIMMER_TREE_Q_PACK_U32_PER_ROW)?,
            host: None,
        })
    }
}

pub struct Scratch {
    pub(super) tokens: Tensor,
    pub(super) next: Tensor,
    pub(super) sampling: SessionSampler,
    pub(super) sessions: Vec<SessionSampler>,
    pub(super) verify_logits: Tensor,
    logits: Tensor,
    pub(super) draws: Tensor,
    pub(super) x: Tensor,
    h: Tensor,
    xb: Tensor,
    y: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    gate: Tensor,
    heads: Tensor,
    partial: Tensor,
    q_pack: Tensor,
    up: Tensor,
    ff_gate: Tensor,
    pub(super) draft: Option<DFlash2Scratch>,
    pub(super) dequant: Tensor,
    pub(super) draft_ctrl: Tensor,
    pub(super) proposals: Tensor,
    pub(super) probs: Tensor,
    #[cfg(target_os = "linux")]
    pub(super) tree: TreeScratch,
    soft_buf: Option<Tensor>,
    soft_rows: Option<Tensor>,
}

impl ScratchApi for Scratch {
    fn next_token(&self) -> &Tensor {
        &self.next
    }
    fn logits(&self) -> &Tensor {
        &self.logits
    }
    fn begin_request(&self) {
        self.sampling.sampler.reset_counts();
    }
}

/// Every consumer needs the whole projection group, including when a
/// mixed checkpoint requires more than one dispatch.
pub(super) fn project(
    ctx: &MetalContext,
    p: &ComputePass<'_>,
    xb: &Tensor,
    x: &Tensor,
    sets: &[(&QWeight, &Tensor)],
    rows: usize,
    mode: GemvMode,
) -> Result<()> {
    let policy = ProjectionRows { len: rows, gemv_limit: VERIFY };
    policy.project_with_scratch(ctx, p, xb, x, sets, mode)?;
    p.memory_barrier()
}

impl Scratch {
    pub(super) fn new(ctx: &MetalContext, model: &Glimmer) -> Result<Self> {
        let f = |n| Tensor::zeros(ctx, &[n], DType::F32);
        let u = |n| Tensor::zeros(ctx, &[n], DType::U32);
        let draft = model
            .draft
            .as_ref()
            .map(|d| {
                DFlash2Scratch::new_with_batch(
                    ctx,
                    &d.config,
                    PREFILL,
                    VERIFY,
                    crate::engine::scheduling::DEFAULT_MAX_BATCH,
                    None,
                )
            })
            .transpose()?;
        let dq =
            model.draft.as_ref().map_or(1, |d| d.config.dequant_scratch_elems(PREFILL));
        let logits = f(VERIFY * VOCAB)?;
        let partial_rows = if ctx.matrix_units() { VERIFY } else { PREFILL };
        Ok(Self {
            tokens: u(PREFILL)?,
            next: u(2)?,
            draws: u(VERIFY)?,
            sampling: SessionSampler::new(ctx)?,
            sessions: vec![],
            logits: logits.view(0, &[VOCAB])?,
            verify_logits: logits,
            x: f(PREFILL * H)?,
            h: f(PREFILL * H)?,
            y: f(PREFILL * H)?,
            xb: Tensor::zeros(ctx, &[PREFILL * FF], DType::BF16)?,
            q: f(PREFILL * Q)?,
            k: f(PREFILL * KV)?,
            v: f(PREFILL * KV)?,
            gate: f(PREFILL * Q)?,
            heads: f(PREFILL * Q)?,
            partial: f(partial_rows * PARTIAL_ROW)?,
            q_pack: u(VERIFY * inkling2::GLIMMER_Q_PACK_U32_PER_ROW)?,
            up: f(PREFILL * FF)?,
            ff_gate: f(PREFILL * FF)?,
            draft,
            dequant: Tensor::zeros(ctx, &[dq], DType::BF16)?,
            draft_ctrl: u(crate::kernels::spec::ctrl_words(1))?,
            proposals: u(VERIFY)?,
            probs: f(VERIFY)?,
            #[cfg(target_os = "linux")]
            tree: TreeScratch::new(ctx)?,
            soft_buf: None,
            soft_rows: None,
        })
    }

    pub(super) fn stage(&self, ids: &[u32]) -> Result<()> {
        ensure!(ids.iter().all(|&x| (x as usize) < VOCAB), "invalid Glimmer token");
        self.tokens.view(0, &[ids.len()])?.write_bytes(bytemuck::cast_slice(ids))
    }

    pub(super) fn stage_soft(
        &mut self,
        ctx: &MetalContext,
        embs: &[f32],
        rows: &[u32],
    ) -> Result<()> {
        let n = rows.len();
        ensure!(embs.len() == n * H, "soft embeddings len {} != {} * {H}", embs.len(), n);
        if n == 0 {
            return Ok(());
        }
        let need_f32 = PREFILL * H;
        if self.soft_buf.as_ref().is_none_or(|t| t.numel() < need_f32) {
            self.soft_buf = Some(Tensor::uninit(ctx, &[need_f32], DType::F32)?);
        }
        if self.soft_rows.as_ref().is_none_or(|t| t.numel() < PREFILL) {
            self.soft_rows = Some(Tensor::uninit(ctx, &[PREFILL], DType::U32)?);
        }
        self.soft_buf
            .as_ref()
            .expect("allocated above")
            .view(0, &[n * H])?
            .write_bytes(bytemuck::cast_slice(embs))?;
        self.soft_rows
            .as_ref()
            .expect("allocated above")
            .view(0, &[n])?
            .write_bytes(bytemuck::cast_slice(rows))
    }

    pub(super) fn soft_tensors(&self, n: usize) -> Option<(&Tensor, &Tensor, usize)> {
        if n == 0 {
            return None;
        }
        Some((
            self.soft_buf.as_ref().expect("soft_buf staged"),
            self.soft_rows.as_ref().expect("soft_rows staged"),
            n,
        ))
    }

    pub(super) fn residual(
        &self,
        ctx: &MetalContext,
        p: &ComputePass<'_>,
        post: &Tensor,
        pre: &Tensor,
        m: usize,
    ) -> Result<()> {
        let pipeline = ctx.pipeline("glimmer_residual", "", MslVersion::V3_1)?;
        p.dispatch_at(
            &pipeline,
            &[
                self.y.binding(),
                self.x.binding(),
                post.binding(),
                pre.binding(),
                self.h.binding(),
            ],
            &[],
            Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (832, 1, 1) },
        )?;
        p.memory_barrier()
    }

    fn qkv(
        &self,
        ctx: &MetalContext,
        p: &ComputePass<'_>,
        layout: &Layout<'_, State>,
        i: usize,
        l: &Layer,
    ) -> Result<()> {
        let pipeline = ctx.pipeline("glimmer_qkv", "", MslVersion::V3_1)?;
        for run in layout.runs() {
            let [k, v] = &run.state.kv[i];
            p.dispatch_at(
                &pipeline,
                &[
                    run.packed(&self.q, Q)?.binding(),
                    run.packed(&self.k, KV)?.binding(),
                    run.packed(&self.v, KV)?.binding(),
                    l.q_norm.binding(),
                    l.k_norm.binding(),
                    k.binding(),
                    v.binding(),
                ],
                &[
                    &u32_bytes(run.state.pos),
                    &u32_bytes(k.shape()[0]),
                    &u32_bytes(local(i) as usize),
                ],
                Grid::Threadgroups {
                    groups: (9, run.len, 1),
                    threadgroup: (128, 1, 1),
                },
            )?;
        }
        p.memory_barrier()?;
        // Split counts depend on the live length. Keep a disjoint partial
        // slice per run so the next split can overlap the previous combine.
        for run in layout.runs() {
            let [k, v] = &run.state.kv[i];
            let window = if local(i) { WINDOW } else { 0 };
            let width = if matches!(layout, Layout::Blocks(_)) {
                inkling2::glimmer_run_width(
                    run.state.pos,
                    run.len,
                    window,
                    ctx.matrix_units(),
                )
            } else {
                run.len
            };
            for within in (0..run.len).step_by(width) {
                let run = crate::engine::rows::Run {
                    state: run.state,
                    len: width,
                    offset: run.offset + within,
                };
                let q_pack = if run.len <= VERIFY {
                    run.packed(&self.q_pack, inkling2::GLIMMER_Q_PACK_U32_PER_ROW)?
                } else {
                    std::borrow::Cow::Borrowed(&self.q_pack)
                };
                inkling2::glimmer_attention(
                    ctx,
                    p,
                    &*run.packed(&self.q, Q)?,
                    k,
                    v,
                    &*run.packed(&self.gate, Q)?,
                    &*run.packed(&self.heads, Q)?,
                    &*run.packed(&self.partial, PARTIAL_ROW)?,
                    &*q_pack,
                    run.len,
                    run.state.pos + within,
                    window,
                    run.len > VERIFY && ctx.matrix_units(),
                )?;
            }
        }
        p.memory_barrier()
    }

    #[cfg(target_os = "linux")]
    fn qkv_tree(
        &self,
        ctx: &MetalContext,
        p: &ComputePass<'_>,
        s: &State,
        m: usize,
        i: usize,
        l: &Layer,
    ) -> Result<()> {
        let [k, v] = &s.kv[i];
        let pipeline = ctx.pipeline("glimmer_qkv_tree", "", MslVersion::V3_1)?;
        p.dispatch_at(
            &pipeline,
            &[
                self.q.binding(),
                self.k.binding(),
                self.v.binding(),
                l.q_norm.binding(),
                l.k_norm.binding(),
                k.binding(),
                v.binding(),
                self.tree.depths.binding(),
            ],
            &[
                &u32_bytes(s.pos),
                &u32_bytes(k.shape()[0]),
                &u32_bytes(local(i) as usize),
            ],
            Grid::Threadgroups { groups: (9, m, 1), threadgroup: (128, 1, 1) },
        )?;
        p.memory_barrier()?;
        let window = if local(i) { WINDOW } else { 0 };
        inkling2::glimmer_attention_tree(
            ctx,
            p,
            &self.q,
            k,
            v,
            &self.gate,
            &self.heads,
            &self.partial,
            &self.tree.q_pack,
            &self.tree.depths,
            &self.tree.masks,
            m,
            s.pos,
            window,
        )?;
        p.memory_barrier()
    }
}

impl Glimmer {
    /// Project only the last prompt row, or every row during verification.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &self,
        ctx: &MetalContext,
        p: &ComputePass<'_>,
        s: &State,
        sc: &Scratch,
        ids: &Tensor,
        m: usize,
        logits: usize,
    ) -> Result<()> {
        self.forward_with_soft(ctx, p, s, sc, ids, m, logits, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_with_soft(
        &self,
        ctx: &MetalContext,
        p: &ComputePass<'_>,
        s: &State,
        sc: &Scratch,
        ids: &Tensor,
        m: usize,
        logits: usize,
        soft: Option<(&Tensor, &Tensor, usize)>,
    ) -> Result<()> {
        use crate::engine::DecodeStateApi;
        ensure!(s.pos + m <= s.capacity(), "Glimmer step exceeds cache capacity");
        self.encode_rows_with_soft(
            ctx,
            p,
            &Layout::Sequence { state: s, len: m },
            sc,
            ids,
            logits,
            soft,
        )
    }

    pub(super) fn encode_rows(
        &self,
        ctx: &MetalContext,
        p: &ComputePass<'_>,
        layout: &Layout<'_, State>,
        sc: &Scratch,
        ids: &Tensor,
        logits: usize,
    ) -> Result<()> {
        self.encode_rows_with_soft(ctx, p, layout, sc, ids, logits, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rows_with_soft(
        &self,
        ctx: &MetalContext,
        p: &ComputePass<'_>,
        layout: &Layout<'_, State>,
        sc: &Scratch,
        ids: &Tensor,
        logits: usize,
        soft: Option<(&Tensor, &Tensor, usize)>,
    ) -> Result<()> {
        // Keep the same Q8_0 reduction across batch, decode and verification.
        let mode = if self.draft.is_some() {
            GemvMode::WideVerify
        } else {
            GemvMode::Standard
        };
        let m = layout.len();
        ensure!(
            (1..=PREFILL).contains(&m) && logits <= m.min(VERIFY),
            "invalid Glimmer run"
        );
        gemma4::embed(ctx, p, &self.embed, ids, &sc.y, m, 1.)?;
        p.memory_barrier()?;
        if let Some((soft_buf, dst_rows, n_soft)) = soft {
            gemma4::scatter_soft(ctx, p, soft_buf, dst_rows, &sc.y, H, n_soft)?;
            p.memory_barrier()?;
        }
        inkling2::rms_norm(ctx, p, &sc.y, None, &sc.x, m, H, 1e-5)?;
        p.memory_barrier()?;
        inkling2::rms_norm(
            ctx,
            p,
            &sc.x,
            Some(&self.layers[0].pre_attn),
            &sc.h,
            m,
            H,
            1e-5,
        )?;
        p.memory_barrier()?;
        for (i, l) in self.layers.iter().enumerate() {
            project(
                ctx,
                p,
                &sc.xb,
                &sc.h,
                &[(&l.q, &sc.q), (&l.k, &sc.k), (&l.v, &sc.v), (&l.gate, &sc.gate)],
                m,
                mode,
            )?;
            sc.qkv(ctx, p, layout, i, l)?;
            project(ctx, p, &sc.xb, &sc.heads, &[(&l.o, &sc.y)], m, mode)?;
            sc.residual(ctx, p, &l.post_attn, &l.pre_ff, m)?;
            project(
                ctx,
                p,
                &sc.xb,
                &sc.h,
                &[(&l.ff_gate, &sc.ff_gate), (&l.up, &sc.up)],
                m,
                mode,
            )?;
            inkling2::silu_mul(ctx, p, &sc.ff_gate, &sc.up, &sc.up, m * FF)?;
            p.memory_barrier()?;
            project(ctx, p, &sc.xb, &sc.up, &[(&l.down, &sc.y)], m, mode)?;
            let next = self.layers.get(i + 1).map_or(&self.norm, |n| &n.pre_attn);
            sc.residual(ctx, p, &l.post_ff, next, m)?;
            if let (Some(d), Some(ds)) = (&self.draft, &sc.draft)
                && let Some(tap) =
                    d.config.target_layer_ids.iter().position(|&id| id == i)
            {
                df::pack_aux_hc_mean_f32_bf16(
                    ctx,
                    p,
                    &sc.x,
                    &ds.aux_prefill,
                    H,
                    1,
                    d.config.target_layer_ids.len(),
                    tap,
                    0,
                    m,
                )?;
            }
        }
        if let Layout::Sequence { state: s, .. } = layout
            && let (Some(d), Some(ds), Some(state)) = (&self.draft, &sc.draft, &s.draft)
        {
            // Both rings have room for speculative rows past the live window.
            // Rejected positions are overwritten before the next query reads them.
            d.materialize_ctx(
                ctx,
                p,
                state,
                ds,
                &ds.aux_prefill,
                m,
                Arg::Const(m),
                s.pos,
                0,
                &sc.dequant,
            )?;
        } else if matches!(layout, Layout::Sessions(_) | Layout::Blocks(_))
            && let (Some(d), Some(ds)) = (&self.draft, &sc.draft)
        {
            // The taps are packed in run order. Each row advances its own
            // assistant ring even while the target is decoding plainly.
            d.materialize_ctx_rows(
                ctx,
                p,
                ds,
                &ds.aux_prefill,
                m,
                |i| {
                    let (s, within) = layout.state_and_offset_at(i);
                    let draft = s.draft.as_ref().context("missing assistant state")?;
                    Ok((draft, s.pos + within, 0))
                },
                &sc.dequant,
            )?;
        }
        if logits != 0 {
            let x = sc.h.view((m - logits) * H, &[logits * H])?;
            mode.sets_chunked(
                ctx,
                p,
                &[(&self.output, &sc.verify_logits)],
                &x,
                logits,
            )?;
            p.memory_barrier()?;
            let pipeline = ctx.pipeline("glimmer_logits", "", MslVersion::V3_1)?;
            p.dispatch_at(
                &pipeline,
                &[sc.verify_logits.binding()],
                &[],
                Grid::Threads {
                    grid: (logits * VOCAB, 1, 1),
                    threadgroup: (256, 1, 1),
                },
            )?;
            p.memory_barrier()?;
        }
        Ok(())
    }

    /// Forward pass over a `<=16`-node speculative draft tree (`sc.tree.{tokens,depths,masks}`),
    /// computing target logits for all `m` nodes while deferring DFlash-2 context
    /// materialization until the accepted path is compacted by [`Self::compact_tree_state`].
    #[cfg(target_os = "linux")]
    pub(super) fn forward_tree(
        &self,
        ctx: &MetalContext,
        p: &ComputePass<'_>,
        s: &State,
        sc: &Scratch,
        m: usize,
    ) -> Result<()> {
        use crate::engine::DecodeStateApi;
        ensure!(
            (1..=VERIFY).contains(&m) && s.pos + m <= s.capacity(),
            "Glimmer tree step exceeds cache capacity"
        );
        let mode = GemvMode::WideVerify;
        gemma4::embed(ctx, p, &self.embed, &sc.tree.tokens, &sc.y, m, 1.)?;
        p.memory_barrier()?;
        inkling2::rms_norm(ctx, p, &sc.y, None, &sc.x, m, H, 1e-5)?;
        p.memory_barrier()?;
        inkling2::rms_norm(
            ctx,
            p,
            &sc.x,
            Some(&self.layers[0].pre_attn),
            &sc.h,
            m,
            H,
            1e-5,
        )?;
        p.memory_barrier()?;
        for (i, l) in self.layers.iter().enumerate() {
            project(
                ctx,
                p,
                &sc.xb,
                &sc.h,
                &[(&l.q, &sc.q), (&l.k, &sc.k), (&l.v, &sc.v), (&l.gate, &sc.gate)],
                m,
                mode,
            )?;
            sc.qkv_tree(ctx, p, s, m, i, l)?;
            project(ctx, p, &sc.xb, &sc.heads, &[(&l.o, &sc.y)], m, mode)?;
            sc.residual(ctx, p, &l.post_attn, &l.pre_ff, m)?;
            project(
                ctx,
                p,
                &sc.xb,
                &sc.h,
                &[(&l.ff_gate, &sc.ff_gate), (&l.up, &sc.up)],
                m,
                mode,
            )?;
            inkling2::silu_mul(ctx, p, &sc.ff_gate, &sc.up, &sc.up, m * FF)?;
            p.memory_barrier()?;
            project(ctx, p, &sc.xb, &sc.up, &[(&l.down, &sc.y)], m, mode)?;
            let next = self.layers.get(i + 1).map_or(&self.norm, |n| &n.pre_attn);
            sc.residual(ctx, p, &l.post_ff, next, m)?;
            if let (Some(d), Some(ds)) = (&self.draft, &sc.draft)
                && let Some(tap) =
                    d.config.target_layer_ids.iter().position(|&id| id == i)
            {
                df::pack_aux_hc_mean_f32_bf16(
                    ctx,
                    p,
                    &sc.x,
                    &ds.aux_prefill,
                    H,
                    1,
                    d.config.target_layer_ids.len(),
                    tap,
                    0,
                    m,
                )?;
            }
        }
        mode.sets_chunked(
            ctx,
            p,
            &[(&self.output, &sc.verify_logits)],
            &sc.h,
            m,
        )?;
        p.memory_barrier()?;
        let pipeline = ctx.pipeline("glimmer_logits", "", MslVersion::V3_1)?;
        p.dispatch_at(
            &pipeline,
            &[sc.verify_logits.binding()],
            &[],
            Grid::Threads {
                grid: (m * VOCAB, 1, 1),
                threadgroup: (256, 1, 1),
            },
        )?;
        p.memory_barrier()
    }

    /// Compacts accepted tree KV slots `[0, n1, ..., nk-1]` -> `[0, 1, ..., k-1]`
    /// across all 52 layers, compacts `ds.aux_prefill`, and materializes those `k`
    /// accepted rows into DFlash-2's KV ring at `pos0`.
    #[cfg(target_os = "linux")]
    pub(super) fn compact_tree_state(
        &self,
        ctx: &MetalContext,
        p: &ComputePass<'_>,
        s: &State,
        sc: &Scratch,
        pos0: usize,
        path_nodes: &[u32],
    ) -> Result<()> {
        let keep_len = path_nodes.len();
        ensure!((1..=VERIFY).contains(&keep_len), "invalid tree keep_len={keep_len}");
        let needs_compact = path_nodes.iter().enumerate().any(|(j, &n)| n as usize != j);
        if needs_compact {
            sc.tree
                .path_nodes
                .view(0, &[keep_len])?
                .write_bytes(bytemuck::cast_slice(path_nodes))?;
            let kv_pipe =
                ctx.pipeline("glimmer_kv_compact_tree", "", MslVersion::V3_1)?;
            for [k, v] in &s.kv {
                p.dispatch_at(
                    &kv_pipe,
                    &[k.binding(), v.binding(), sc.tree.path_nodes.binding()],
                    &[
                        &u32_bytes(pos0),
                        &u32_bytes(k.shape()[0]),
                        &u32_bytes(keep_len),
                    ],
                    Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (128, 1, 1) },
                )?;
            }
            if let (Some(d), Some(ds)) = (&self.draft, &sc.draft) {
                let row_u32s = (d.config.target_layer_ids.len() * H) / 2;
                let aux_pipe =
                    ctx.pipeline("glimmer_aux_compact_tree", "", MslVersion::V3_1)?;
                p.dispatch_at(
                    &aux_pipe,
                    &[ds.aux_prefill.binding(), sc.tree.path_nodes.binding()],
                    &[&u32_bytes(row_u32s), &u32_bytes(keep_len)],
                    Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (256, 1, 1) },
                )?;
            }
            p.memory_barrier()?;
        }
        if let (Some(d), Some(ds), Some(state)) = (&self.draft, &sc.draft, &s.draft) {
            d.materialize_ctx(
                ctx,
                p,
                state,
                ds,
                &ds.aux_prefill,
                keep_len,
                Arg::Const(keep_len),
                pos0,
                0,
                &sc.dequant,
            )?;
            p.memory_barrier()?;
        }
        Ok(())
    }
}
