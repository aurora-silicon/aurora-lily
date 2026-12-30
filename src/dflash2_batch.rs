//! Shared batched DFlash2 drafting across concurrent sessions.
//!
//! Runs DFlash2's transformer layers (`batch * block_len` rows) and the target
//! `lm_head` (`sum(n_i)` prediction rows) in a single GPU compute pass,
//! amortizing weight reads across all concurrent requests in a batch while
//! keeping every session's sliding KV ring, rotary position, and candidate
//! sampling distributions strictly isolated.
//!
//! Also provides confidence-budgeted verify-row allocation helpers built on
//! [`crate::spec::control::allocate_batched_dflash2_budget`].

use anyhow::{Context as _, Result, ensure};

use crate::dflash2::{
    DFlash2Config, DFlash2Scratch, DFlash2State, DFlash2Weights, attention_chunks,
    dflash2_project_sets, write_batched_attn_descs,
};
use crate::engine::proposals::VerifyCost;
use crate::kernels::Pos;
use crate::kernels::dflash2 as kd;
use crate::kernels::elementwise::{add_bf16, copy_words, silu_mul_bf16};
use crate::kernels::glm53::QWeightLayout;
use crate::kernels::norm::rmsnorm_bf16;
use crate::kernels::qwen_gguf::{
    GEMV_MAX_ROWS, GEMV_MAX_ROWS_CMAT, GEMV_MAX_ROWS_WIDE, gemv_sets,
    gemv_supports_part,
};
use crate::kernels::sample::{DraftDists, SamplingParams};
use crate::kernels::skinny::DENSE_SMALLM_THRESHOLD;
use crate::metal::{ComputePass, MetalContext};
use crate::moe_ffn::{prefix_rows, project_mat};
use crate::spec::control::allocate_batched_dflash2_budget;
use crate::tensor::{DType, Tensor};
use crate::weights::LinearWeights;

/// One session's inputs to a shared batched DFlash2 draft pass.
pub struct DFlash2BatchRequest<'a> {
    pub state: &'a DFlash2State,
    pub pos: usize,
    pub rope_delta: i64,
    pub first: u32,
    pub drafts: usize,
    pub params: SamplingParams,
    pub wide_head: bool,
    pub dists: &'a DraftDists,
}

/// One session's raw proposals and top-1 softmax probabilities from a shared
/// batched DFlash2 draft pass.
#[derive(Clone, Debug, PartialEq)]
pub struct DFlash2BatchProposal {
    pub tokens: Vec<u32>,
    pub probs: Vec<f32>,
}

/// Pre-allocated GPU scratch for batched DFlash2 drafting across
/// `2..=max_batch` concurrent sessions.
pub struct DFlash2BatchScratch {
    pub max_batch: usize,
    pub max_total_pred: usize,
    pub inner: DFlash2Scratch,
    pub batch_pred_hs: Tensor,
    pub batch_pred_logits: Tensor,
    pub batch_pred_logits_narrow: Option<Tensor>,
    pub out_tokens: Tensor,
    pub out_probs: Tensor,
    pub dequant: Tensor,
}

impl DFlash2BatchScratch {
    /// Allocates batched DFlash2 scratch for up to `max_batch` concurrent
    /// sessions. `use_strided_narrow` allocates an `-inf`-initialized
    /// `[max_total_pred, vocab]` buffer for strided GGUF narrow-head writes;
    /// affine narrow heads reuse `batch_pred_logits` compactly without extra
    /// memory.
    pub fn new(
        ctx: &MetalContext,
        cfg: &DFlash2Config,
        max_batch: usize,
        narrow_range: Option<(usize, usize)>,
        use_strided_narrow: bool,
    ) -> Result<Self> {
        Self::new_with_max_pred(
            ctx,
            cfg,
            max_batch,
            max_batch.max(1) * cfg.max_drafts(),
            narrow_range,
            use_strided_narrow,
        )
    }

    /// Like [`Self::new`] for a caller that never asks for more than
    /// `max_total_pred` prediction rows in one pass.
    /// [`run_dflash2_draft_batch`] refuses a larger request.
    pub fn new_with_max_pred(
        ctx: &MetalContext,
        cfg: &DFlash2Config,
        max_batch: usize,
        max_total_pred: usize,
        narrow_range: Option<(usize, usize)>,
        use_strided_narrow: bool,
    ) -> Result<Self> {
        let max_batch = max_batch.max(1);
        ensure!(max_total_pred > 0, "DFlash2 max_drafts must be positive");
        // The batched pass neither packs taps nor materializes context, and it
        // projects into the `batch_pred_logits*` buffers below, so `inner` gets
        // one tap row and no narrow logits of its own.
        let mut inner =
            DFlash2Scratch::new_with_batch(ctx, cfg, 1, 1, max_batch, None)?;
        inner.narrow_range = narrow_range;
        if !needs_compact_logits(narrow_range, use_strided_narrow) {
            inner.pred_logits = Tensor::zeros(ctx, &[1], DType::F32)?;
        }
        let batch_pred_hs =
            Tensor::zeros(ctx, &[max_total_pred, cfg.hidden_size], DType::BF16)?;
        let batch_pred_logits =
            Tensor::zeros(ctx, &[max_total_pred, cfg.vocab_size], DType::F32)?;
        let batch_pred_logits_narrow = if use_strided_narrow && narrow_range.is_some() {
            Some(Tensor::from_f32(
                ctx,
                &vec![f32::NEG_INFINITY; max_total_pred * cfg.vocab_size],
                &[max_total_pred, cfg.vocab_size],
            )?)
        } else {
            None
        };
        let out_tokens = Tensor::zeros(ctx, &[max_total_pred], DType::U32)?;
        let out_probs = Tensor::zeros(ctx, &[max_total_pred], DType::F32)?;
        let dequant_elems = cfg
            .dequant_scratch_elems(max_batch * cfg.block_size)
            .max(max_total_pred * cfg.hidden_size);
        let dequant = Tensor::zeros(ctx, &[dequant_elems], DType::BF16)?;
        Ok(Self {
            max_batch,
            max_total_pred,
            inner,
            batch_pred_hs,
            batch_pred_logits,
            batch_pred_logits_narrow,
            out_tokens,
            out_probs,
            dequant,
        })
    }
}

/// Only an affine narrow head gathers each session's two logit ranges in
/// `inner.pred_logits`. The other heads leave them in the batch buffers.
fn needs_compact_logits(
    narrow_range: Option<(usize, usize)>,
    use_strided_narrow: bool,
) -> bool {
    narrow_range.is_some() && !use_strided_narrow
}

/// Runs DFlash2's transformer layers across `states.len()` concurrent sessions
/// in one shared GPU pass with uniform per-session `block_len` (`2..=block_size`)
/// and per-session `(state, pos, rope_delta)`.
///
/// Expects `sc.x[0..batch * block_len]` to already hold the stacked
/// `[anchor, mask, ..., mask]` embeddings for every session. Linear
/// projections and grouped causal convolutions run once over all
/// `batch * block_len` rows (with `block_size = block_len` isolating each
/// session's dynamic convolution window); for `batch > 1`, QK-norm/RoPE,
/// split-K ring-KV attention, and split-K combine execute as one grouped
/// dispatch per stage across all active lanes via `sc.attn_lane_descs` and
/// disjoint `sc.attn_partial` slices (zero inter-session barriers). Single-
/// session calls (`batch == 1`) stay on the zero-overhead solo fast path.
///
/// Because `sc.attn_lane_descs` is updated via host `write_bytes`, this
/// function must be called at most once per uncommitted `ComputePass` (and
/// only while no prior pass referencing `sc` is still in flight on the GPU).
///
/// Returns the `[batch * block_len, hidden_size]` BF16 post-final-norm view;
/// session `bi`'s prediction rows sit at `bi * block_len + 1 ..`.
#[allow(clippy::too_many_arguments)]
pub fn encode_draft_block_body_batch_varlen(
    weights: &DFlash2Weights,
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    states: &[(&DFlash2State, usize, i64)],
    sc: &DFlash2Scratch,
    block_len: usize,
    dequant: &Tensor,
) -> Result<Tensor> {
    let batch = states.len();
    if batch == 0 {
        return encode_draft_block_body_batch_lanes(
            weights,
            ctx,
            pass,
            &[],
            sc,
            block_len,
            dequant,
        );
    }
    if batch <= 64 {
        let mut stack_lanes = [(states[0].0, 0usize, 0i64, 0usize, 0usize); 64];
        for (bi, &(state, pos, rope_delta)) in states.iter().enumerate() {
            stack_lanes[bi] = (state, pos, rope_delta, bi * block_len, block_len);
        }
        return encode_draft_block_body_batch_lanes(
            weights,
            ctx,
            pass,
            &stack_lanes[..batch],
            sc,
            block_len,
            dequant,
        );
    }
    let lanes: Vec<(&DFlash2State, usize, i64, usize, usize)> = states
        .iter()
        .enumerate()
        .map(|(bi, &(state, pos, rope_delta))| {
            (state, pos, rope_delta, bi * block_len, block_len)
        })
        .collect();
    encode_draft_block_body_batch_lanes(
        weights, ctx, pass, &lanes, sc, block_len, dequant,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_draft_block_body_batch_lanes(
    weights: &DFlash2Weights,
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    lanes: &[(&DFlash2State, usize, i64, usize, usize)],
    sc: &DFlash2Scratch,
    block_len: usize,
    dequant: &Tensor,
) -> Result<Tensor> {
    let batch = lanes.len();
    let cfg = &weights.config;
    ensure!(
        batch >= 1 && batch <= sc.max_batch,
        "DFlash2 batch={batch} outside 1..={}",
        sc.max_batch
    );
    ensure!(
        (2..=cfg.block_size).contains(&block_len),
        "DFlash2 block_len={block_len} outside 2..={}",
        cfg.block_size
    );
    ensure!(
        !(cfg.is_v2 && !cfg.is_causal) || block_len == cfg.block_size,
        "bidirectional DFlash2 requires full block_size={} (got {block_len})",
        cfg.block_size
    );

    let total_rows = batch * block_len;
    let h = cfg.hidden_size;
    let nq = cfg.num_attention_heads;
    let nkv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;

    let x = prefix_rows(&sc.x, total_rows)?;
    let x_norm = prefix_rows(&sc.x_norm, total_rows)?;
    let x_conv = prefix_rows(&sc.x_conv, total_rows)?;
    let conv_delta = prefix_rows(&sc.conv_delta, total_rows)?;
    let q = prefix_rows(&sc.q, total_rows)?;
    let k = prefix_rows(&sc.k, total_rows)?;
    let v = prefix_rows(&sc.v, total_rows)?;
    let attn_out = prefix_rows(&sc.attn_out, total_rows)?;
    let o_out = prefix_rows(&sc.o_out, total_rows)?;
    let mlp_gate = prefix_rows(&sc.mlp_gate, total_rows)?;
    let mlp_up = prefix_rows(&sc.mlp_up, total_rows)?;
    let mlp_act = prefix_rows(&sc.mlp_act, total_rows)?;
    let mlp_out = prefix_rows(&sc.mlp_out, total_rows)?;

    let batch_plan =
        if batch > 1 { Some(write_batched_attn_descs(cfg, sc, lanes)?) } else { None };

    let project = |a: &Tensor, sets: &[(&LinearWeights, &Tensor)]| -> Result<()> {
        if block_len <= GEMV_MAX_ROWS_WIDE
            && total_rows > GEMV_MAX_ROWS_WIDE
            && total_rows <= GEMV_MAX_ROWS_CMAT
            && !ctx.matrix_units()
            && let Some(single) = sets
                .iter()
                .map(|&(w, y)| match w.gguf()?.parts.as_slice() {
                    [part] if part.ty == crate::gguf::GgmlType::Bf16 => Some((part, y)),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()
            && kd::draft_bf16_sets(ctx, pass, a, &single, total_rows)?
        {
            return Ok(());
        }
        dflash2_project_sets(ctx, pass, a, sets, dequant)
    };

    rmsnorm_bf16(
        ctx,
        pass,
        &x,
        &weights.layers[0].input_layernorm,
        &x_norm,
        cfg.rms_norm_eps,
        0.0,
    )?;
    pass.level_barrier(&[&x_norm])?;

    for (l, layer) in weights.layers.iter().enumerate() {
        let qkv_in = if let Some(aconv) = &layer.attention_conv {
            project(&x_norm, &[(&aconv.kernel_projection, &conv_delta)])?;
            pass.level_barrier(&[&conv_delta])?;
            kd::grouped_conv_bf16(
                ctx,
                pass,
                &x_norm,
                &conv_delta,
                &aconv.base_kernel,
                &x_conv,
                total_rows,
                h,
                cfg.conv_group_size,
                cfg.conv_kernel_size,
                0,
                block_len,
            )?;
            pass.level_barrier(&[&x_conv])?;
            &x_conv
        } else {
            &x_norm
        };

        let qkv_sets = [(&layer.q_proj, &q), (&layer.k_proj, &k), (&layer.v_proj, &v)];
        project(qkv_in, &qkv_sets)?;
        pass.level_barrier(&[&q, &k, &v])?;

        if let Some((max_rows_per_lane, max_chunks)) = batch_plan {
            let layer_descs = sc.attn_lane_descs.view(
                l * batch * kd::ATTN_LANE_DESC_U32S,
                &[batch * kd::ATTN_LANE_DESC_U32S],
            )?;
            kd::qk_norm_rope_batched_bf16(
                ctx,
                pass,
                &q,
                &k,
                &layer.q_norm,
                &layer.k_norm,
                &layer_descs,
                batch,
                max_rows_per_lane,
                nq,
                nkv,
                cfg.rms_norm_eps,
                cfg.rope_theta,
            )?;
            pass.level_barrier(&[&q, &k])?;

            kd::attn_batched_bf16(
                ctx,
                pass,
                &q,
                &k,
                &v,
                &sc.attn_partial,
                &attn_out,
                &layer_descs,
                batch,
                max_rows_per_lane,
                max_chunks,
                nq,
                nkv,
                cfg.layer_is_causal[l],
            )?;
        } else {
            let (state, pos, rope_delta, row_offset, row_count) = lanes[0];
            if row_count > 0 {
                let q_w = nq * hd;
                let kv_w = nkv * hd;
                let qb = q.view(row_offset * q_w, &[row_count, nq, hd])?;
                let kb = k.view(row_offset * kv_w, &[row_count, nkv, hd])?;
                let vb = v.view(row_offset * kv_w, &[row_count, nkv, hd])?;
                let ob = attn_out.view(row_offset * q_w, &[row_count, nq, hd])?;
                kd::qk_norm_rope_bf16(
                    ctx,
                    pass,
                    &qb,
                    &kb,
                    &layer.q_norm,
                    &layer.k_norm,
                    row_count,
                    Pos::host(pos),
                    rope_delta,
                    nq,
                    nkv,
                    cfg.rms_norm_eps,
                    cfg.rope_theta,
                )?;
                pass.level_barrier(&[&q, &k])?;

                let layer_ring = state.layer_ring_slots[l];
                let layer_window = cfg.layer_sliding_window[l]
                    .unwrap_or_else(|| layer_ring.saturating_sub(cfg.block_size));
                let chunks = attention_chunks(pos);
                kd::attn_bf16(
                    ctx,
                    pass,
                    &qb,
                    &state.k_rings[l],
                    &state.v_rings[l],
                    &kb,
                    &vb,
                    &sc.attn_partial,
                    &ob,
                    row_count,
                    Pos::host(pos),
                    nq,
                    nkv,
                    layer_ring,
                    layer_window,
                    chunks,
                    cfg.layer_is_causal[l],
                )?;
            }
        }

        project(&attn_out, &[(&layer.o_proj, &o_out)])?;
        pass.level_barrier(&[&o_out])?;

        if let Some(aconv) = &layer.attention_conv {
            if h <= kd::CONV_ADD_RMSNORM_MAX_H {
                kd::conv_add_rmsnorm_bf16(
                    ctx,
                    pass,
                    &o_out,
                    &conv_delta,
                    &aconv.base_kernel,
                    &x,
                    &layer.post_attention_layernorm,
                    &x_norm,
                    total_rows,
                    h,
                    cfg.conv_group_size,
                    cfg.conv_kernel_size,
                    1,
                    block_len,
                    cfg.rms_norm_eps,
                )?;
                pass.level_barrier(&[&x, &x_norm])?;
            } else {
                kd::grouped_conv_bf16(
                    ctx,
                    pass,
                    &o_out,
                    &conv_delta,
                    &aconv.base_kernel,
                    &x_conv,
                    total_rows,
                    h,
                    cfg.conv_group_size,
                    cfg.conv_kernel_size,
                    1,
                    block_len,
                )?;
                pass.level_barrier(&[&x_conv])?;
                add_bf16(ctx, pass, &x, &x_conv, &x)?;
                pass.level_barrier(&[&x])?;
                rmsnorm_bf16(
                    ctx,
                    pass,
                    &x,
                    &layer.post_attention_layernorm,
                    &x_norm,
                    cfg.rms_norm_eps,
                    0.0,
                )?;
                pass.level_barrier(&[&x_norm])?;
            }
        } else {
            add_bf16(ctx, pass, &x, &o_out, &x)?;
            pass.level_barrier(&[&x])?;
            rmsnorm_bf16(
                ctx,
                pass,
                &x,
                &layer.post_attention_layernorm,
                &x_norm,
                cfg.rms_norm_eps,
                0.0,
            )?;
            pass.level_barrier(&[&x_norm])?;
        }

        let mlp_in = if let Some(mconv) = &layer.mlp_conv {
            project(&x_norm, &[(&mconv.kernel_projection, &conv_delta)])?;
            pass.level_barrier(&[&conv_delta])?;
            kd::grouped_conv_bf16(
                ctx,
                pass,
                &x_norm,
                &conv_delta,
                &mconv.base_kernel,
                &x_conv,
                total_rows,
                h,
                cfg.conv_group_size,
                cfg.conv_kernel_size,
                0,
                block_len,
            )?;
            pass.level_barrier(&[&x_conv])?;
            &x_conv
        } else {
            &x_norm
        };

        let gu_sets = [(&layer.gate_proj, &mlp_gate), (&layer.up_proj, &mlp_up)];
        project(mlp_in, &gu_sets)?;
        pass.level_barrier(&[&mlp_gate, &mlp_up])?;
        silu_mul_bf16(ctx, pass, &mlp_gate, &mlp_up, &mlp_act)?;
        pass.level_barrier(&[&mlp_act])?;
        project(&mlp_act, &[(&layer.down_proj, &mlp_out)])?;
        pass.level_barrier(&[&mlp_out])?;

        let next_norm = if l + 1 < weights.layers.len() {
            &weights.layers[l + 1].input_layernorm
        } else {
            &weights.norm
        };
        if let Some(mconv) = &layer.mlp_conv {
            if h <= kd::CONV_ADD_RMSNORM_MAX_H {
                kd::conv_add_rmsnorm_bf16(
                    ctx,
                    pass,
                    &mlp_out,
                    &conv_delta,
                    &mconv.base_kernel,
                    &x,
                    next_norm,
                    &x_norm,
                    total_rows,
                    h,
                    cfg.conv_group_size,
                    cfg.conv_kernel_size,
                    1,
                    block_len,
                    cfg.rms_norm_eps,
                )?;
                pass.level_barrier(&[&x, &x_norm])?;
            } else {
                kd::grouped_conv_bf16(
                    ctx,
                    pass,
                    &mlp_out,
                    &conv_delta,
                    &mconv.base_kernel,
                    &x_conv,
                    total_rows,
                    h,
                    cfg.conv_group_size,
                    cfg.conv_kernel_size,
                    1,
                    block_len,
                )?;
                pass.level_barrier(&[&x_conv])?;
                add_bf16(ctx, pass, &x, &x_conv, &x)?;
                pass.level_barrier(&[&x])?;
                rmsnorm_bf16(ctx, pass, &x, next_norm, &x_norm, cfg.rms_norm_eps, 0.0)?;
                pass.level_barrier(&[&x_norm])?;
            }
        } else {
            add_bf16(ctx, pass, &x, &mlp_out, &x)?;
            pass.level_barrier(&[&x])?;
            rmsnorm_bf16(ctx, pass, &x, next_norm, &x_norm, cfg.rms_norm_eps, 0.0)?;
            pass.level_barrier(&[&x_norm])?;
        }
    }

    Ok(x_norm)
}

/// Projects `pred_hs` (`BF16 [total_pred, h]`) through `w` into `out`
/// (`F32 [total_pred, out_cols]`) in chunks of at most `LM_HEAD_CHUNK` (`16`)
/// rows so F32 `lm_head` projections stay on the fast quantized skinny/GEMV
/// path instead of falling back to full-matrix BF16 dequantization when
/// `total_pred > 16` (e.g. `B = 4` sessions drafting 5..=7 tokens each).
fn project_lm_head_chunked(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    pred_hs: &Tensor,
    w: &LinearWeights,
    out: &Tensor,
    (total_pred, h, out_cols): (usize, usize, usize),
    dequant: &Tensor,
) -> Result<()> {
    let chunk_max = GEMV_MAX_ROWS_CMAT.min(DENSE_SMALLM_THRESHOLD);
    if total_pred <= chunk_max {
        return project_mat(ctx, pass, pred_hs, w, out, dequant);
    }
    for r in (0..total_pred).step_by(chunk_max) {
        let rows = (total_pred - r).min(chunk_max);
        let a_r = pred_hs.view(r * h, &[rows, h])?;
        let c_r = out.view(r * out_cols, &[rows, out_cols])?;
        project_mat(ctx, pass, &a_r, w, &c_r, dequant)?;
        if r + chunk_max < total_pred {
            pass.level_barrier(&[dequant])?;
        }
    }
    Ok(())
}

/// Runs batched DFlash2 drafting for `requests` in a single GPU pass: one
/// weight read across DFlash2's layers (`batch * block_len` rows) and one
/// weight read across `target_lm_head` (`sum(n_i)` rows).
///
/// `embed_fn` writes the BF16 embeddings of `block_ids` (`U32 [total_block_rows]`)
/// into `x_out` (`BF16 [total_block_rows, H]`).
///
/// Returns one [`DFlash2BatchProposal`] per entry in `requests` (empty for
/// entries with `drafts == 0`).
#[allow(clippy::too_many_arguments)]
pub fn run_dflash2_draft_batch<F>(
    weights: &DFlash2Weights,
    ctx: &MetalContext,
    target_lm_head: &LinearWeights,
    sc: &DFlash2BatchScratch,
    dequant: &Tensor,
    requests: &[DFlash2BatchRequest<'_>],
    embed_fn: F,
) -> Result<Vec<DFlash2BatchProposal>>
where
    F: FnOnce(&ComputePass<'_>, &Tensor, &Tensor) -> Result<()>,
{
    let cfg = &weights.config;
    let h = cfg.hidden_size;
    let vocab = cfg.vocab_size;
    let max_drafts = cfg.max_drafts();

    let mut active: Vec<usize> = Vec::with_capacity(requests.len());
    let mut counts: Vec<usize> = Vec::with_capacity(requests.len());
    let mut total_pred = 0usize;
    let mut block_len = 0usize;
    let mut all_narrow = sc.inner.narrow_range.is_some();

    for (idx, req) in requests.iter().enumerate() {
        let n = req.drafts.min(max_drafts);
        counts.push(n);
        if n > 0 {
            ensure!(
                (req.first as usize) < vocab,
                "DFlash2 batch anchor {} >= vocab {vocab}",
                req.first
            );
            active.push(idx);
            total_pred += n;
            block_len = block_len.max(cfg.attn_block_len(n));
            if req.wide_head {
                all_narrow = false;
            }
        }
    }

    if active.is_empty() {
        return Ok(vec![
            DFlash2BatchProposal { tokens: Vec::new(), probs: Vec::new() };
            requests.len()
        ]);
    }

    let batch = active.len();
    ensure!(
        batch <= sc.max_batch,
        "DFlash2 active batch {batch} exceeds scratch max_batch {}",
        sc.max_batch
    );
    ensure!(
        total_pred <= sc.max_total_pred,
        "DFlash2 total_pred {total_pred} exceeds scratch max_total_pred {}",
        sc.max_total_pred
    );

    let total_block_rows = batch * block_len;
    let mut host_ids = vec![cfg.mask_token_id; total_block_rows];
    let mut lanes: Vec<(&DFlash2State, usize, i64, usize, usize)> =
        Vec::with_capacity(batch);
    for (bi, &idx) in active.iter().enumerate() {
        let req = &requests[idx];
        let n = counts[idx];
        let lane_rows = if cfg.is_causal { cfg.attn_block_len(n) } else { block_len };
        host_ids[bi * block_len] = req.first;
        lanes.push((req.state, req.pos, req.rope_delta, bi * block_len, lane_rows));
    }

    let block_ids_view = sc.inner.block_ids.view(0, &[total_block_rows])?;
    block_ids_view.write_bytes(bytemuck::cast_slice(&host_ids))?;

    let pass = ctx.begin_concurrent()?;
    pass.set_label("dflash2_draft_batch");
    #[cfg(target_os = "linux")]
    pass.set_short();

    let x_view = sc.inner.x.view(0, &[total_block_rows, h])?;
    embed_fn(&pass, &block_ids_view, &x_view)?;
    pass.level_barrier(&[&x_view])?;

    let all_norm = encode_draft_block_body_batch_lanes(
        weights, ctx, &pass, &lanes, &sc.inner, block_len, dequant,
    )?;

    // Pack every active session's prediction hidden states contiguously into
    // `batch_pred_hs[0..total_pred]` so `target_lm_head` executes in ONE read.
    let mut pred_offs = Vec::with_capacity(batch);
    let mut off = 0usize;
    for (bi, &idx) in active.iter().enumerate() {
        let n = counts[idx];
        pred_offs.push(off);
        let src = all_norm.view((bi * block_len + 1) * h, &[n, h])?;
        let dst = sc.batch_pred_hs.view(off * h, &[n, h])?;
        copy_words(ctx, &pass, &src, &dst)?;
        off += n;
    }
    pass.level_barrier(&[&sc.batch_pred_hs])?;

    let pred_hs_all = prefix_rows(&sc.batch_pred_hs, total_pred)?;

    // Shared `target_lm_head` projection across all `total_pred` rows.
    enum BatchLogitsMode {
        Full,
        StridedNarrow { low_rows: usize, spec_from: usize },
        AffineCompactNarrow { low_rows: usize, spec_from: usize },
    }

    // Preserve the serial GEMV reduction for top-k when each request fits
    // the wide kernel but their packed F32 logits cross its row limit.
    let logits_mode = if !all_narrow
        && block_len <= GEMV_MAX_ROWS_WIDE + 1
        && total_pred > GEMV_MAX_ROWS_WIDE
        && total_pred <= GEMV_MAX_ROWS_CMAT
        && !ctx.matrix_units()
        && let Some(g) = target_lm_head.gguf()
        && let [part] = g.parts.as_slice()
        && kd::draft_bf16_sets(
            ctx,
            &pass,
            &pred_hs_all,
            &[(part, &sc.batch_pred_logits)],
            total_pred,
        )? {
        BatchLogitsMode::Full
    } else if all_narrow
        && !target_lm_head.has_lora()
        && let Some((low_rows, spec_from)) = sc.inner.narrow_range
    {
        let spec_rows = vocab - spec_from;
        if let (Some(narrow_buf), Some(gguf)) =
            (&sc.batch_pred_logits_narrow, target_lm_head.gguf())
            && gguf.parts.len() == 1
            && gguf.parts[0].layout == QWeightLayout::RowMajor
        {
            let p = &gguf.parts[0];
            let mut low_w = p.clone();
            low_w.t = p.t.view(0, &[low_rows * p.row_bytes])?;
            low_w.rows = low_rows;
            let mut spec_w = p.clone();
            spec_w.t = p.t.view(spec_from * p.row_bytes, &[spec_rows * p.row_bytes])?;
            spec_w.rows = spec_rows;
            let mut r = 0usize;
            while r < total_pred {
                let rem = total_pred - r;
                let a_rem = sc.batch_pred_hs.view(r * h, &[rem, h])?;
                let rows = [
                    rem.min(GEMV_MAX_ROWS_CMAT),
                    rem.min(GEMV_MAX_ROWS_WIDE),
                    rem.min(GEMV_MAX_ROWS),
                ]
                .into_iter()
                .find(|&cand| {
                    cand <= GEMV_MAX_ROWS
                        || (gemv_supports_part(ctx, &low_w, &a_rem, cand)
                            && gemv_supports_part(ctx, &spec_w, &a_rem, cand))
                })
                .unwrap_or_else(|| rem.min(GEMV_MAX_ROWS));
                let a_r = sc.batch_pred_hs.view(r * h, &[rows, h])?;
                let base = r * vocab;
                let y_low = narrow_buf.view(base, &[narrow_buf.numel() - base])?;
                let y_spec = narrow_buf
                    .view(base + spec_from, &[narrow_buf.numel() - base - spec_from])?;
                gemv_sets(
                    ctx,
                    &pass,
                    &a_r,
                    &[(&low_w, &y_low), (&spec_w, &y_spec)],
                    rows,
                    h,
                    Some(vocab),
                )?;
                r += rows;
            }
            BatchLogitsMode::StridedNarrow { low_rows, spec_from }
        } else if let LinearWeights::Affine(q) = target_lm_head {
            let low_w = LinearWeights::Affine(q.view_rows(0, low_rows)?);
            let spec_w = LinearWeights::Affine(q.view_rows(spec_from, spec_rows)?);
            let low_out = sc.batch_pred_logits.view(0, &[total_pred, low_rows])?;
            let spec_out = sc
                .batch_pred_logits
                .view(total_pred * low_rows, &[total_pred, spec_rows])?;
            project_lm_head_chunked(
                ctx,
                &pass,
                &pred_hs_all,
                &low_w,
                &low_out,
                (total_pred, h, low_rows),
                dequant,
            )?;
            pass.level_barrier(&[dequant])?;
            project_lm_head_chunked(
                ctx,
                &pass,
                &pred_hs_all,
                &spec_w,
                &spec_out,
                (total_pred, h, spec_rows),
                dequant,
            )?;
            pass.level_barrier(&[&sc.batch_pred_logits])?;
            BatchLogitsMode::AffineCompactNarrow { low_rows, spec_from }
        } else {
            let all_logits = prefix_rows(&sc.batch_pred_logits, total_pred)?;
            project_lm_head_chunked(
                ctx,
                &pass,
                &pred_hs_all,
                target_lm_head,
                &all_logits,
                (total_pred, h, vocab),
                dequant,
            )?;
            BatchLogitsMode::Full
        }
    } else {
        let all_logits = prefix_rows(&sc.batch_pred_logits, total_pred)?;
        project_lm_head_chunked(
            ctx,
            &pass,
            &pred_hs_all,
            target_lm_head,
            &all_logits,
            (total_pred, h, vocab),
            dequant,
        )?;
        BatchLogitsMode::Full
    };

    for (bi, &idx) in active.iter().enumerate() {
        let n = counts[idx];
        let pred_off = pred_offs[bi];
        let req = &requests[idx];
        let pred_bi = sc.batch_pred_hs.view(pred_off * h, &[n, h])?;
        let blk_ids_bi = sc.inner.block_ids.view(bi * block_len, &[block_len])?;
        let out_tok = sc.out_tokens.view(pred_off, &[n])?;
        let out_prob = sc.out_probs.view(pred_off, &[n])?;

        let (logits_bi, topk_layout) = match logits_mode {
            BatchLogitsMode::Full => (
                sc.batch_pred_logits.view(pred_off * vocab, &[n, vocab])?,
                kd::TopkLayout::Full,
            ),
            BatchLogitsMode::StridedNarrow { low_rows, spec_from } => {
                let narrow_buf = sc
                    .batch_pred_logits_narrow
                    .as_ref()
                    .context("missing strided narrow logits buffer")?;
                (
                    narrow_buf.view(pred_off * vocab, &[n, vocab])?,
                    kd::TopkLayout::StridedNarrow {
                        low_end: low_rows,
                        high_start: spec_from,
                    },
                )
            }
            BatchLogitsMode::AffineCompactNarrow { low_rows, spec_from } => {
                let spec_rows = vocab - spec_from;
                let low_src =
                    sc.batch_pred_logits.view(pred_off * low_rows, &[n * low_rows])?;
                let spec_src = sc.batch_pred_logits.view(
                    total_pred * low_rows + pred_off * spec_rows,
                    &[n * spec_rows],
                )?;
                let low_dst = sc.inner.pred_logits.view(0, &[n * low_rows])?;
                let spec_dst =
                    sc.inner.pred_logits.view(n * low_rows, &[n * spec_rows])?;
                copy_words(ctx, &pass, &low_src, &low_dst)?;
                copy_words(ctx, &pass, &spec_src, &spec_dst)?;
                pass.level_barrier(&[&sc.inner.pred_logits])?;
                (
                    sc.inner.pred_logits.view(0, &[n * (low_rows + spec_rows)])?,
                    kd::TopkLayout::CompactNarrow {
                        low_end: low_rows,
                        high_start: spec_from,
                    },
                )
            }
        };

        weights.encode_draft_block_tail(
            ctx,
            &pass,
            &sc.inner,
            &pred_bi,
            &logits_bi,
            topk_layout,
            &blk_ids_bi,
            n,
            &req.params,
            req.state.next_rng_step(n),
            &out_tok,
            &out_prob,
            req.dists,
            dequant,
        )?;
        if bi + 1 < batch {
            pass.level_barrier(&[
                &sc.inner.h_proj,
                &sc.inner.topk_part_vals,
                &sc.inner.topk_part_ids,
                &sc.inner.cand_vals,
                &sc.inner.cand_ids,
                &sc.inner.pred_logits,
            ])?;
        }
    }

    pass.end()?.commit()?.wait_polled()?;

    let all_toks = sc.out_tokens.view(0, &[total_pred])?.to_u32()?;
    let all_probs = sc.out_probs.view(0, &[total_pred])?.to_f32()?;
    let mut results =
        vec![
            DFlash2BatchProposal { tokens: Vec::new(), probs: Vec::new() };
            requests.len()
        ];
    for (bi, &idx) in active.iter().enumerate() {
        let n = counts[idx];
        let pred_off = pred_offs[bi];
        results[idx] = DFlash2BatchProposal {
            tokens: all_toks[pred_off..pred_off + n].to_vec(),
            probs: all_probs[pred_off..pred_off + n].to_vec(),
        };
    }
    Ok(results)
}

/// Scales a single-session [`VerifyCost`] (`first`, `marginal` relative to a
/// 1-row plain step) into the cost of adding speculative verify rows on top of
/// a `batch_size`-row plain step.
///
/// At `batch_size <= 1`, returns `base` unchanged. At `batch_size > 1`, the
/// plain step already pays `plain_b = 1 + (batch_size - 1) * base.marginal`
/// relative to a 1-row step, so each additional verify row adds
/// `base.marginal / plain_b` and the first speculative row adds the amortized
/// overhead `(base.first - 1.0) / plain_b`.
pub(crate) fn batch_verify_cost(base: VerifyCost, batch_size: usize) -> VerifyCost {
    if batch_size <= 1 || base.first <= 0.0 || base.marginal < 0.0 {
        return base;
    }
    let plain_b = (1.0 + ((batch_size - 1) as f32) * base.marginal).max(1.0);
    VerifyCost {
        first: 1.0 + (base.first - 1.0).max(0.0) / plain_b,
        marginal: base.marginal / plain_b,
    }
}

/// Greedily allocates `total_spare` verify rows across `proposals` by marginal
/// conditional acceptance probability via [`allocate_batched_dflash2_budget`].
///
/// `batch_width` is the total number of concurrent requests in the packed step
/// (including non-neural copy/`left == 1` rows). When `cost` is `Some(c)`,
/// normalizes `c` for `batch_width` via [`batch_verify_cost`] and pads the
/// expected-token baseline to `batch_width` so adding a neural verify row is
/// judged against the true full-batch step throughput. When `cost` is `None`
/// (gating disabled), assigns all positive-gain proposals up to `caps` and
/// `total_spare`.
pub(crate) fn apply_batched_dflash2_budget(
    proposals: &[DFlash2BatchProposal],
    caps: &[usize],
    total_spare: usize,
    batch_width: usize,
    cost: Option<VerifyCost>,
) -> (Vec<Vec<u32>>, Vec<usize>) {
    let active_batch = proposals
        .iter()
        .zip(caps.iter())
        .filter(|(p, c)| !p.tokens.is_empty() && **c > 0)
        .count();
    let cost_width = batch_width.max(proposals.len()).max(active_batch).max(1);
    let mut prob_slices: Vec<&[f32]> = Vec::with_capacity(cost_width);
    prob_slices.extend(proposals.iter().map(|p| p.probs.as_slice()));
    let mut alloc_caps: Vec<usize> = Vec::with_capacity(cost_width);
    alloc_caps.extend_from_slice(&caps[..proposals.len().min(caps.len())]);
    while alloc_caps.len() < proposals.len() {
        alloc_caps.push(0);
    }
    while prob_slices.len() < cost_width {
        prob_slices.push(&[]);
        alloc_caps.push(0);
    }
    let (first_cost, marginal_slope) = match cost {
        Some(base) => {
            let scaled = batch_verify_cost(base, cost_width);
            (scaled.first, scaled.marginal)
        }
        None => (0.0, 0.0),
    };
    let mut alloc = allocate_batched_dflash2_budget(
        &prob_slices,
        &alloc_caps,
        total_spare,
        first_cost,
        marginal_slope,
    );
    alloc.truncate(proposals.len());
    let tokens = proposals
        .iter()
        .zip(alloc.iter())
        .map(|(p, &k)| p.tokens[..k.min(p.tokens.len())].to_vec())
        .collect();
    (tokens, alloc)
}

#[cfg(test)]
#[path = "../tests/unit/dflash2_batch.rs"]
mod tests;
