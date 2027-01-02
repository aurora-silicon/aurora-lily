//! N-gram staging, hyper-connection helpers, single-token decode, batched
//! layer cores, and continuous batching for [`Qwen4ExpGraphExec`].

use anyhow::Context as _;

use super::state::{HcScratch, PleScratch, PrefillScratch};
use super::*;

/// Minimum batch rows and output columns matching `moe_ffn::project_mat_affine_base`
/// for the direct 2x INT8 NAX dense affine Q4/Q8 GEMM (`gemm_q{4,8}_nt_nax_i8[_g64]_m128`).
#[cfg(target_os = "linux")]
const AFFINE_I8_DENSE_MIN_M: usize = 128;
#[cfg(target_os = "linux")]
const AFFINE_I8_DENSE_MIN_N: usize = 512;

/// Returns `(aw, use_g64)` when `quant::gemm_quant_i8_sets_prequantized` can
/// directly consume producer-emitted `(aq_b, sx_b, qs_b)` in `dequant` for `w`
/// without materializing BF16 `sample_a` or running standalone
/// `i8_quant_bf16_to_g{32,64}_b_qs`.
#[cfg(target_os = "linux")]
fn affine_i8_producer_target<'w>(
    ctx: &MetalContext,
    sample_a: &Tensor,
    w: &'w LinearWeights,
    branch_out: &Tensor,
    dequant: &Tensor,
    m: usize,
    hc_inject: Option<HcInjectTarget<'_>>,
) -> Option<(&'w QuantWeights, bool)> {
    let knobs = crate::env_tuning::knobs();
    if !knobs.fused_producer_i8_prep
        || !ctx.shader_int8()
        || m < AFFINE_I8_DENSE_MIN_M
        || hc_inject.is_some()
        || w.has_lora()
        || !dequant.binding().1.is_multiple_of(4)
    {
        return None;
    }
    let aw = w.affine().ok()?;
    let k = aw.in_features();
    // Fused group-64 can change logits even when the weights support it.
    // Keep group-32 unless the experiment is explicitly enabled.
    let use_g64 =
        knobs.fused_producer_i8_g64 && k.is_multiple_of(64) && aw.group_size >= 64;
    let scratch_need = if use_g64 {
        crate::kernels::quant::i8_b_qs_g64_scratch_bytes(m, k)
    } else {
        crate::kernels::quant::i8_b_qs_scratch_bytes(m, k)
    };
    if aw.out_features() >= AFFINE_I8_DENSE_MIN_N
        && crate::kernels::quant::affine_i8_dense_enabled(ctx)
        && crate::kernels::quant::affine_i8_dense_takes(sample_a, aw, branch_out)
        && scratch_need.is_some_and(|need| dequant.byte_len() >= need)
    {
        Some((aw, use_g64))
    } else {
        None
    }
}

/// The part of a batched pass to encode
/// ([`Qwen4ExpGraphExec::encode_batch_span`]).
pub(super) struct LayerSpan<'a> {
    pub(super) layers: std::ops::Range<usize>,
    /// Position of the batch's first row.
    pub(super) pos: usize,
    /// The convolution window the batch reads; it writes the other one.
    pub(super) conv_slot: usize,
    /// Embeds the rows first.
    pub(super) prologue: bool,
    /// Runs what follows the last layer: logits, draft heads.
    pub(super) epilogue: bool,
    /// Where the DFlash2 taps of the batch go, instead of the shared buffer.
    pub(super) aux: Option<&'a Tensor>,
    /// Nothing reads the rows the last layer leaves
    /// ([`Qwen4ExpGraphExec::last_rows_unread`]): it only fills its caches.
    pub(super) last_rows_unread: bool,
}

/// Whether anything reads the rows that the last trunk layer, `last`, leaves in
/// a prefill chunk: logits, a draw, the MTP head's catch-up, a looped core, or
/// one of the DFlash2 `taps` that the chunk fills. A session keeps none of these
/// rows, so nothing else can ask for them later.
pub(super) fn last_rows_read(
    logits: Logits,
    draws: bool,
    mtp: bool,
    looped: bool,
    taps: &[usize],
    last: usize,
) -> bool {
    logits != Logits::None || draws || mtp || looped || taps.iter().any(|&t| t >= last)
}

impl Qwen4ExpGraphExec {
    // --- n-gram staging / gather -------------------------------------------

    pub(super) fn stage_ngram(
        &self,
        w: &PleW,
        p: &PleScratch,
        tokens: &[u32],
        hist: [u32; 2],
    ) -> Result<()> {
        let hasher = self.hasher.as_ref().expect("PLE weights without hasher");
        let mut ids = Vec::with_capacity(tokens.len() * hasher.heads());
        hasher.ids(tokens, hist, &mut ids);
        match &w.table {
            NgramTable::Resident(_) => p.ids.write_bytes(bytemuck::cast_slice(&ids)),
            NgramTable::Paged(table) => {
                let stage = p.stage.as_ref().expect("paged table without staging");
                stage.fill(table, &ids)
            }
        }
    }

    fn stage_ngram_rows(
        &self,
        w: &PleW,
        p: &PleScratch,
        tokens: &[u32],
        hists: &[[u32; 2]],
    ) -> Result<()> {
        let hasher = self.hasher.as_ref().expect("PLE weights without hasher");
        let mut ids = Vec::with_capacity(tokens.len() * hasher.heads());
        for (&token, &hist) in tokens.iter().zip(hists) {
            hasher.ids(&[token], hist, &mut ids);
        }
        match &w.table {
            NgramTable::Resident(_) => p.ids.write_bytes(bytemuck::cast_slice(&ids)),
            NgramTable::Paged(table) => {
                let stage = p.stage.as_ref().expect("paged table without staging");
                stage.fill(table, &ids)
            }
        }
    }

    fn gather_ngram(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &PleW,
        p: &PleScratch,
        rows: usize,
    ) -> Result<()> {
        let heads = self.cfg.ple.as_ref().expect("PLE config").ngram_heads();
        match &w.table {
            NgramTable::Resident(table) => {
                ple::ple_gather_quant(ctx, pass, table, &p.ids, heads, &p.emb)
            }
            NgramTable::Paged(_) => {
                let stage = p.stage.as_ref().expect("paged table without staging");
                if stage.is_gguf() {
                    let q = stage.as_qweight(rows * heads)?;
                    dequant_bf16(ctx, pass, &q, &p.emb)
                } else {
                    let staged = stage.as_table(rows * heads)?;
                    ple::ple_gather_quant(ctx, pass, &staged, &p.ids, heads, &p.emb)
                }
            }
        }
    }

    fn narrow_embed(&self) -> Result<&QWeight> {
        self.embed_tokens
            .gguf()
            .and_then(|g| g.parts.first())
            .ok_or_else(|| anyhow::anyhow!("a paged embedding without its narrow rows"))
    }

    pub(super) fn embed_draft_rows(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        ids: &Tensor,
        out: &Tensor,
    ) -> Result<()> {
        if self.embed_paged.is_none() {
            return embed_rows(ctx, pass, &self.embed_tokens, ids, out);
        }
        crate::kernels::qwen_gguf::embed_narrow_bf16(
            ctx,
            pass,
            self.narrow_embed()?,
            DRAFT_LOW_ROWS,
            DRAFT_SPECIAL_FROM,
            ids,
            out,
            ids.numel(),
        )
    }

    pub(super) fn embed_draws_staged(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        draws: &Tensor,
        inputs: &Tensor,
        ps: &PrefillScratch,
    ) -> Result<()> {
        crate::kernels::qwen_gguf::embed_draws_bf16(
            ctx,
            pass,
            self.narrow_embed()?,
            DRAFT_LOW_ROWS,
            DRAFT_SPECIAL_FROM,
            draws,
            inputs,
            &ps.x,
            &ps.branch_out,
            ps.m,
        )?;
        pass.level_barrier(&[&ps.branch_out])?;
        copy_words(ctx, pass, &ps.branch_out, &ps.x)
    }

    pub(super) fn stage_draft_rows(
        &self,
        s: &Qwen4ExpGraphScratch,
        ids: &[u32],
    ) -> Result<()> {
        if let (Some(e), Some(ps)) = (&self.embed_paged, &s.prefill) {
            e.fill(ids, &ps.x)?;
        }
        Ok(())
    }

    /// Host-side preparation for the single-token decode step consuming
    /// `token` (stages PLE n-gram rows and advances the hash history, plus
    /// the token's row when the embedding table is paged).
    pub(crate) fn prepare_step_inputs(
        &self,
        state: &mut Qwen4ExpGraphState,
        scratch: &Qwen4ExpGraphScratch,
        token: u32,
    ) -> Result<()> {
        check_tokens(&[token], self.cfg.vocab_size)?;
        if let (Some(pst), Some(p)) = (&mut state.ple, &scratch.ple) {
            let w = self
                .layers
                .iter()
                .find_map(|l| l.ple.as_deref())
                .expect("PLE state without weights");
            self.stage_ngram(w, p, &[token], pst.hist)?;
            pst.hist = NgramHasher::advance(pst.hist, &[token]);
        }
        if let (Some(e), Some(row)) = (&self.embed_paged, &scratch.embed_row) {
            e.fill(&[token], row)?;
        }
        Ok(())
    }

    /// Host-side PLE staging for a continuous batch of single-token rows.
    #[allow(dead_code)]
    pub(crate) fn stage_batch_inputs(
        &self,
        batch_scratch: &Qwen4ExpGraphBatchScratch,
        rows: &mut [BatchRow<'_, Qwen4ExpGraphState>],
    ) -> Result<()> {
        let ple_w = self.layers.iter().find_map(|l| l.ple.as_deref());
        if let Some(w) = ple_w
            && let Some(p) = &batch_scratch.batch_prefill()?.ple
        {
            let tokens: Vec<u32> = rows.iter().map(|r| r.token).collect();
            let hists = rows
                .iter()
                .map(|r| r.state.ple.as_ref().map(|pst| pst.hist))
                .collect::<Option<Vec<_>>>()
                .context("PLE weights without PLE state")?;
            let p_view = p.rows(rows.len())?;
            self.stage_ngram_rows(w, &p_view, &tokens, &hists)?;
        }
        for row in rows.iter_mut() {
            if let Some(pst) = &mut row.state.ple {
                pst.hist = NgramHasher::advance(pst.hist, &[row.token]);
            }
        }
        Ok(())
    }

    /// Host-side PLE staging for extracted `(state, token)` batch rows.
    pub(crate) fn stage_batch_runs(
        &self,
        batch_scratch: &Qwen4ExpGraphBatchScratch,
        rows: &mut [(&mut Qwen4ExpGraphState, u32)],
    ) -> Result<()> {
        let ple_w = self.layers.iter().find_map(|l| l.ple.as_deref());
        if let Some(w) = ple_w
            && let Some(p) = &batch_scratch.batch_prefill()?.ple
        {
            let tokens: Vec<u32> = rows.iter().map(|&(_, tok)| tok).collect();
            let hists = rows
                .iter()
                .map(|(st, _)| st.ple.as_ref().map(|pst| pst.hist))
                .collect::<Option<Vec<_>>>()
                .context("PLE weights without PLE state")?;
            let p_view = p.rows(rows.len())?;
            self.stage_ngram_rows(w, &p_view, &tokens, &hists)?;
        }
        for (st, tok) in rows.iter_mut() {
            if let Some(pst) = &mut st.ple {
                pst.hist = NgramHasher::advance(pst.hist, &[*tok]);
            }
        }
        Ok(())
    }

    // --- HC helpers --------------------------------------------------------

    fn hc_read_fast_supported(
        &self,
        ctx: &MetalContext,
        hc: &HcW,
        hyper: &Tensor,
        out: &HcScratch,
        prev_branch: Option<&Tensor>,
    ) -> bool {
        #[cfg(target_os = "linux")]
        {
            let (h, g) = (self.cfg.hidden_size, self.cfg.hc_count);
            if let Some((down, up, inject)) = hc.gguf_parts()
                && !self.hc_unfused
            {
                return crate::kernels::qwen_gguf::hc_read_fast_supports(
                    ctx, down, up, inject, h, g,
                ) && hyper.binding().1.is_multiple_of(16)
                    && hc.norm.binding().1.is_multiple_of(16)
                    && out.hn.binding().1.is_multiple_of(16)
                    && prev_branch.is_none_or(|b| b.binding().1.is_multiple_of(16));
            }
            false
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (ctx, hc, hyper, out, prev_branch);
            false
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn hc_read_decode_after(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hc: &HcW,
        s: &Qwen4ExpGraphScratch,
        inject_branch: bool,
    ) -> Result<()> {
        let prev = if inject_branch { Some(&s.branch_out) } else { None };
        #[cfg(target_os = "linux")]
        if self.hc_read_fast_supported(ctx, hc, &s.hyper, &s.hc, prev)
            && let Some((down, up, inject)) = hc.gguf_parts()
        {
            crate::kernels::qwen_gguf::hc_read_fast_q8_0(
                ctx,
                pass,
                &s.hyper,
                prev,
                &hc.norm,
                down,
                inject,
                up,
                &s.hc.hn,
                &s.hc.act,
                &s.hc.inj,
                &s.hc.mixed,
                self.cfg.hidden_size,
                self.cfg.hc_count,
                self.cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
                1,
            )?;
            return pass.level_barrier(&[&s.hc.mixed]);
        }
        if let Some(branch) = prev {
            hc_inject_bf16(
                ctx,
                pass,
                &s.hyper,
                branch,
                &s.hc.inj,
                self.cfg.hidden_size,
                self.cfg.hc_count,
            )?;
            pass.level_barrier(&[&s.hyper])?;
        }
        self.hc_read_one(ctx, pass, hc, &s.hyper, &s.hc, &s.dequant)
    }

    fn hc_read_one(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hc: &HcW,
        hyper: &Tensor,
        out: &HcScratch,
        dequant: &Tensor,
    ) -> Result<()> {
        let (h, g) = (self.cfg.hidden_size, self.cfg.hc_count);
        let Some((down, up, inject)) =
            hc.affine().filter(|&(d, u, i)| fused_read_supported(d, u, i, h, g))
        else {
            if let Some((down, up, inject)) = hc.gguf_parts()
                && !self.hc_unfused
                && {
                    let down_align = if down.ty == GgmlType::Q8_0 { 32 } else { 8 };
                    let up_align = match up.ty {
                        GgmlType::F16 | GgmlType::Bf16 => 8,
                        GgmlType::Q8_0 => 32,
                        _ => 256,
                    };
                    g <= 4
                        && h.is_multiple_of(down_align)
                        && down.rows.is_multiple_of(up_align)
                }
            {
                hc_read_gguf(
                    ctx,
                    pass,
                    hyper,
                    &hc.norm,
                    down,
                    inject,
                    up,
                    &out.down,
                    &out.inj,
                    &out.inv_rms,
                    &out.mixed,
                    h,
                    g,
                    self.cfg.rms_norm_eps,
                    NORM_WEIGHT_BIAS,
                    1,
                )?;
                return pass.level_barrier(&[&out.mixed]);
            }
            return self.hc_read_rows_with_inject(
                ctx, pass, hc, hyper, out, 1, dequant, None, false,
            );
        };
        hc_read_down_q8(
            ctx,
            pass,
            hyper,
            &hc.norm,
            down,
            inject,
            &out.down,
            &out.inj,
            &out.inv_rms,
            h,
            g,
            self.cfg.rms_norm_eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&out.down, &out.inj, &out.inv_rms])?;
        hc_read_up_mix_q8(
            ctx,
            pass,
            up,
            &out.down,
            hyper,
            &hc.norm,
            &out.inv_rms,
            &out.mixed,
            h,
            g,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&out.mixed])
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn hc_read_rows_with_inject(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hc: &HcW,
        hyper: &Tensor,
        out: &HcScratch,
        m: usize,
        dequant: &Tensor,
        prev_branch: Option<&Tensor>,
        verify: bool,
    ) -> Result<()> {
        let (h, g) = (self.cfg.hidden_size, self.cfg.hc_count);
        #[cfg(target_os = "linux")]
        if let Some((down, up, inject)) = hc.gguf_parts()
            && !self.hc_unfused
            && crate::kernels::qwen_gguf::hc_read_fast_supports(
                ctx, down, up, inject, h, g,
            )
            && (1..=crate::kernels::qwen_gguf::hc_read_fast_max_rows(
                ctx, down, up, inject, &out.hn, &out.act, h, g,
            ))
                .contains(&m)
            && hyper.binding().1.is_multiple_of(16)
            && hc.norm.binding().1.is_multiple_of(16)
            && out.hn.binding().1.is_multiple_of(16)
            && prev_branch.is_none_or(|b| b.binding().1.is_multiple_of(16))
        {
            crate::kernels::qwen_gguf::hc_read_fast_q8_0(
                ctx,
                pass,
                hyper,
                prev_branch,
                &hc.norm,
                down,
                inject,
                up,
                &out.hn,
                &out.act,
                &out.inj,
                &out.mixed,
                h,
                g,
                self.cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
                m,
            )?;
            return pass.level_barrier(&[&out.mixed]);
        }
        if let Some((down, up, inject)) = hc.gguf_parts()
            && !self.hc_unfused
            && {
                let max_m = if down.ty == GgmlType::Q8_0
                    && matches!(
                        up.ty,
                        GgmlType::Bf16
                            | GgmlType::Q8_0
                            | GgmlType::Q4K
                            | GgmlType::Q5K
                            | GgmlType::Q6K
                    )
                    && ctx.shader_int8()
                {
                    GEMV_MAX_ROWS_WIDE
                } else {
                    GEMV_MAX_ROWS
                };
                let down_align = if down.ty == GgmlType::Q8_0 { 32 } else { 8 };
                let up_align = match up.ty {
                    GgmlType::F16 | GgmlType::Bf16 => 8,
                    GgmlType::Q8_0 => 32,
                    _ => 256,
                };
                m <= max_m
                    && g <= 4
                    && h.is_multiple_of(down_align)
                    && down.rows.is_multiple_of(up_align)
            }
        {
            if let Some(branch) = prev_branch {
                hc_inject_bf16(ctx, pass, hyper, branch, &out.inj, h, g)?;
                pass.level_barrier(&[hyper])?;
            }
            hc_read_gguf(
                ctx,
                pass,
                hyper,
                &hc.norm,
                down,
                inject,
                up,
                &out.down,
                &out.inj,
                &out.inv_rms,
                &out.mixed,
                h,
                g,
                self.cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
                m,
            )?;
            return pass.level_barrier(&[&out.mixed]);
        }
        // The wide fast-up shader reads act directly, so no additional
        // shared-memory staging is needed for verification rows 5..=8.
        let wide = cfg!(target_os = "linux")
            && verify
            && self.mtp_wide_row_invariant
            && m <= GEMV_MAX_ROWS_WIDE;
        if let Some((down, up, inject)) = hc.affine()
            && (m <= HC_FUSED_MAX_ROWS || wide)
            && fused_read_supported(down, up, inject, h, g)
        {
            if let Some(branch) = prev_branch {
                hc_inject_bf16(ctx, pass, hyper, branch, &out.inj, h, g)?;
                pass.level_barrier(&[hyper])?;
            }
            hc_read_down_q8_rows(
                ctx,
                pass,
                hyper,
                &hc.norm,
                down,
                inject,
                &out.down,
                &out.inj,
                &out.inv_rms,
                &out.act,
                h,
                g,
                self.cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
            )?;
            pass.level_barrier(&[&out.down, &out.inj, &out.inv_rms, &out.act])?;
            #[cfg(target_os = "linux")]
            if (wide && m > HC_FUSED_MAX_ROWS)
                || !self.hc_unfused
                    && crate::kernels::hc::hc_read_up_mix_fast_supported(
                        up, &out.act, h, g, m,
                    )
            {
                crate::kernels::hc::hc_read_up_mix_fast_q8_g4(
                    ctx,
                    pass,
                    up,
                    &out.act,
                    hyper,
                    &hc.norm,
                    &out.inv_rms,
                    &out.mixed,
                    h,
                    m,
                    NORM_WEIGHT_BIAS,
                )?;
                return pass.level_barrier(&[&out.mixed]);
            }
            hc_read_up_mix_q8_rows(
                ctx,
                pass,
                up,
                &out.act,
                hyper,
                &hc.norm,
                &out.inv_rms,
                &out.mixed,
                h,
                g,
                NORM_WEIGHT_BIAS,
            )?;
            return pass.level_barrier(&[&out.mixed]);
        }
        let inv_g = 1.0 / g as f32;
        #[cfg(target_os = "linux")]
        let fused_inj_q8 = if m > GEMV_MAX_ROWS
            && ctx.max_workgroup_invocations() >= 256
            && self.hc_fuse_inj
            && h <= 2048
            && h.is_multiple_of(32)
            && (1..=4).contains(&g)
            && hyper.binding().1.is_multiple_of(4)
            && hc.norm.binding().1.is_multiple_of(4)
            && out.hn.binding().1.is_multiple_of(4)
            && prev_branch.is_none_or(|b| b.binding().1.is_multiple_of(4))
            && let Some((_, _, Some(inject))) = hc.gguf_parts()
            && inject.ty == GgmlType::Q8_0
            && inject.rows == g
            && inject.cols == g * h
        {
            Some(inject)
        } else {
            None
        };
        #[cfg(target_os = "linux")]
        if let Some(inject) = fused_inj_q8 {
            if let Some(branch) = prev_branch {
                crate::kernels::qwen_gguf::hc_inject_rmsnorm_inj_q8_0(
                    ctx,
                    pass,
                    hyper,
                    branch,
                    &out.inj,
                    &hc.norm,
                    inject,
                    &out.hn,
                    &out.inj,
                    h,
                    g,
                    self.cfg.rms_norm_eps,
                    NORM_WEIGHT_BIAS,
                    m,
                )?;
                pass.level_barrier(&[hyper, &out.hn, &out.inj])?;
            } else {
                crate::kernels::qwen_gguf::rmsnorm_grouped_inj_q8_0(
                    ctx,
                    pass,
                    hyper,
                    &hc.norm,
                    inject,
                    &out.hn,
                    &out.inj,
                    h,
                    g,
                    self.cfg.rms_norm_eps,
                    NORM_WEIGHT_BIAS,
                    m,
                )?;
                pass.level_barrier(&[&out.hn, &out.inj])?;
            }
            if let Some((down, _, _)) = hc.gguf_parts()
                && m > GEMV_MAX_ROWS
                && !ctx.matrix_units()
                && ctx.matrix8_bf16()
                && !self.hc_prefill_unfused
                && matches!(down.ty, GgmlType::Q8_0 | GgmlType::Bf16)
                && down.cols.is_multiple_of(32)
                && out.hn.binding().1.is_multiple_of(4)
                && out.act.binding().1.is_multiple_of(4)
            {
                crate::kernels::qwen_gguf::hc_down_silu_prefill_m8(
                    ctx, pass, &out.hn, down, &out.act, m, inv_g,
                )?;
                pass.level_barrier(&[&out.act])?;
            } else {
                project_mat(ctx, pass, &out.hn, &hc.down, &out.down, dequant)?;
                pass.level_barrier(&[&out.down])?;
                silu_scaled_bf16(ctx, pass, &out.down, &out.act, inv_g)?;
                pass.level_barrier(&[&out.act])?;
            }
        } else {
            if let Some(branch) = prev_branch {
                hc_inject_bf16(ctx, pass, hyper, branch, &out.inj, h, g)?;
                pass.level_barrier(&[hyper])?;
            }
            rmsnorm_grouped_bf16(
                ctx,
                pass,
                hyper,
                &hc.norm,
                &out.hn,
                h,
                g,
                self.cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
            )?;
            pass.level_barrier(&[&out.hn])?;
            project_mat(ctx, pass, &out.hn, &hc.down, &out.down, dequant)?;
            if let Some(inject) = &hc.inject {
                project_mat(ctx, pass, &out.hn, inject, &out.inj, dequant)?;
            }
            pass.level_barrier(&[&out.down, &out.inj])?;
            silu_scaled_bf16(ctx, pass, &out.down, &out.act, inv_g)?;
            pass.level_barrier(&[&out.act])?;
        }
        #[cfg(not(target_os = "linux"))]
        {
            if let Some(branch) = prev_branch {
                hc_inject_bf16(ctx, pass, hyper, branch, &out.inj, h, g)?;
                pass.level_barrier(&[hyper])?;
            }
            rmsnorm_grouped_bf16(
                ctx,
                pass,
                hyper,
                &hc.norm,
                &out.hn,
                h,
                g,
                self.cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
            )?;
            pass.level_barrier(&[&out.hn])?;
            project_mat(ctx, pass, &out.hn, &hc.down, &out.down, dequant)?;
            if let Some(inject) = &hc.inject {
                project_mat(ctx, pass, &out.hn, inject, &out.inj, dequant)?;
            }
            pass.level_barrier(&[&out.down, &out.inj])?;
            silu_scaled_bf16(ctx, pass, &out.down, &out.act, inv_g)?;
            pass.level_barrier(&[&out.act])?;
        }
        #[cfg(target_os = "linux")]
        if m > GEMV_MAX_ROWS
            && !ctx.matrix_units()
            && ctx.matrix8_bf16()
            && !self.hc_prefill_unfused
            && let Some((_, up, _)) = hc.gguf_parts()
            && matches!(up.ty, GgmlType::Q8_0 | GgmlType::Bf16)
            && g <= 4
            && h.is_multiple_of(32)
            && up.cols.is_multiple_of(32)
            && out.act.binding().1.is_multiple_of(4)
            && out.hn.binding().1.is_multiple_of(4)
            && out.mixed.binding().1.is_multiple_of(4)
        {
            crate::kernels::qwen_gguf::hc_up_mix_prefill_m8(
                ctx, pass, &out.act, up, &out.hn, &out.mixed, m, h, g,
            )?;
            return pass.level_barrier(&[&out.mixed]);
        }
        #[cfg(target_os = "linux")]
        if m > GEMV_MAX_ROWS
            && ctx.matrix_units()
            && !self.hc_prefill_unfused
            && let Some((_, up, _)) = hc.gguf_parts()
            && g <= 4
            && h.is_multiple_of(64)
            && up.cols.is_multiple_of(16)
        {
            if up.ty == GgmlType::Bf16 && up.row_bytes == up.cols * 2 {
                crate::kernels::qwen_gguf::hc_up_mix_prefill_bf16(
                    ctx, pass, &out.act, up, &out.hn, &out.mixed, m, h, g,
                )?;
                return pass.level_barrier(&[&out.mixed]);
            }
            let elems = up.rows.saturating_mul(up.cols);
            if dequant.dtype() == DType::BF16 && dequant.numel() >= elems {
                let staged = dequant.view(0, &[up.rows, up.cols])?;
                dequant_bf16(ctx, pass, up, &staged)?;
                pass.level_barrier(&[&staged])?;
                let staged_w = QWeight::new(staged, GgmlType::Bf16, up.cols, up.rows)?;
                crate::kernels::qwen_gguf::hc_up_mix_prefill_bf16(
                    ctx, pass, &out.act, &staged_w, &out.hn, &out.mixed, m, h, g,
                )?;
                return pass.level_barrier(&[&out.mixed]);
            }
        }
        project_mat(ctx, pass, &out.act, &hc.up, &out.up, dequant)?;
        pass.level_barrier(&[&out.up])?;
        hc_mix_bf16(ctx, pass, &out.up, &out.hn, &out.mixed, h, g)?;
        pass.level_barrier(&[&out.mixed])
    }

    #[allow(clippy::too_many_arguments)]
    fn project_branch_out(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        x: &Tensor,
        w: &LinearWeights,
        branch_out: &Tensor,
        dequant: Option<&Tensor>,
        m: usize,
        hc_inject: Option<HcInjectTarget<'_>>,
    ) -> Result<bool> {
        #[cfg(target_os = "linux")]
        if let Some(hc) = hc_inject
            && !w.has_lora()
        {
            if let Some(g) = w.gguf()
                && g.parts.len() == 1
                && crate::kernels::qwen_gguf::gemv_q8_0_hc_inject_supported(
                    ctx,
                    &g.parts[0],
                    x,
                    m,
                    hc.g,
                )
            {
                crate::kernels::qwen_gguf::gemv_q8_0_hc_inject(
                    ctx,
                    pass,
                    x,
                    &g.parts[0],
                    hc,
                    m,
                )?;
                return Ok(true);
            }
            if !self.hc_unfused
                && m == 1
                && let Ok(aw) = w.affine()
                && crate::kernels::quant::gemv_q8_r1_i8_hc_inject_supported(
                    ctx, aw, x, hc.g,
                )
            {
                crate::kernels::quant::gemv_q8_r1_i8_hc_inject(
                    ctx, pass, aw, x, hc.hyper, hc.inj, hc.g,
                )?;
                return Ok(true);
            }
            if !self.hc_unfused
                && m == 1
                && let Ok(aw) = w.affine()
                && crate::kernels::quant::gemv_q8_r4_i8_hc_inject_supported(
                    ctx, aw, x, hc.g,
                )
            {
                crate::kernels::quant::gemv_q8_r4_i8_hc_inject(
                    ctx, pass, aw, x, hc.hyper, hc.inj, hc.g,
                )?;
                return Ok(true);
            }
            if !self.hc_unfused
                && let Ok(aw) = w.affine()
                && skinny::gemm_skinny_cmat_hc_inject_supported(ctx, aw, x, m, hc.g)
            {
                skinny::gemm_skinny_cmat_hc_inject(
                    ctx, pass, x, aw, hc.hyper, hc.inj, m, hc.g,
                )?;
                return Ok(true);
            }
            if !self.hc_unfused
                && let Ok(aw) = w.affine()
                && skinny::gemm_skinny_quant_hc_inject_supported(aw, x, m, hc.g)
            {
                skinny::gemm_skinny_quant_hc_inject(
                    ctx, pass, x, aw, hc.hyper, hc.inj, m, hc.g,
                )?;
                return Ok(true);
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = hc_inject;
        match dequant {
            Some(dq) => project_mat(ctx, pass, x, w, branch_out, dq)?,
            None => linear_gemv(ctx, pass, w, x, branch_out)?,
        }
        Ok(false)
    }

    // --- single-token decode -----------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn ple_decode(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &PleW,
        p: &PleScratch,
        pst: &PleState,
        conv_slot: usize,
        s: &Qwen4ExpGraphScratch,
    ) -> Result<()> {
        let ple = self.cfg.ple.as_ref().expect("PLE weights without PLE config");
        let (h, g, eps) =
            (self.cfg.hidden_size, self.cfg.hc_count, self.cfg.rms_norm_eps);
        self.gather_ngram(ctx, pass, w, p, 1)?;
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            &s.hyper,
            &w.norm_query,
            &p.query_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.emb, &p.query_n])?;
        linear_gemv_sets(
            ctx,
            pass,
            &p.emb,
            &[(&w.key_proj, &p.key), (&w.value_proj, &p.value)],
        )?;
        pass.level_barrier(&[&p.key, &p.value])?;
        if ple::ple_decode_fused_step(
            ctx,
            pass,
            &p.key,
            &w.norm_key,
            &p.query_n,
            &p.value,
            &w.norm_conv,
            &pst.conv_windows[conv_slot],
            &w.conv_w,
            &s.hyper,
            h,
            g,
            ple.ngram_size,
            eps,
            NORM_WEIGHT_BIAS,
        )? {
            return pass.level_barrier(&[&s.hyper, &pst.conv_windows[conv_slot]]);
        }
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            &p.key,
            &w.norm_key,
            &p.key_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.key_n])?;
        ple::ple_gate_value_bf16(
            ctx, pass, &p.key_n, &p.query_n, &p.value, &p.gated, h, g,
        )?;
        pass.level_barrier(&[&p.gated])?;
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            &p.gated,
            &w.norm_conv,
            &p.gated_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.gated_n])?;
        ple::ple_conv1d_step(
            ctx,
            pass,
            &pst.conv_windows[conv_slot],
            &p.gated_n,
            &w.conv_w,
            &p.gated,
            &s.hyper,
            ple.ngram_size,
        )?;
        pass.level_barrier(&[&s.hyper, &pst.conv_windows[conv_slot]])
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_decode_branch(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &GdnW,
        s: &Qwen4ExpGraphScratch,
        gdn_state: &Tensor,
        conv_window: &Tensor,
        hc_inject: Option<HcInjectTarget<'_>>,
    ) -> Result<bool> {
        #[cfg(target_os = "linux")]
        if !w.in_proj.has_lora()
            && let Ok(in_w) = w.in_proj.affine()
            && crate::kernels::quant::gemv_q8_r1_i8_bf16_conv4_supported(
                ctx,
                in_w,
                &s.hc.mixed,
                &s.gdn_in,
                conv_window,
                &w.conv_w,
                &s.qkv_conv,
            )
            && crate::kernels::gdn::gdn_step_gated_coalesced_fast_supported(
                ctx,
                &s.qkv_conv,
                &s.a,
                &s.b,
                &w.a_log,
                &w.dt_bias,
                gdn_state,
                &s.z,
                &w.norm_w,
                &s.gdn_gated,
                self.cfg.linear_num_key_heads,
            )
        {
            crate::kernels::quant::gemv_q8_r1_i8_bf16_conv4(
                ctx,
                pass,
                in_w,
                &s.hc.mixed,
                &s.gdn_in,
                conv_window,
                &w.conv_w,
                &s.qkv_conv,
            )?;
            pass.level_barrier(&[&s.qkv_conv, &s.gdn_in, conv_window])?;
            let did_fast = crate::kernels::gdn::gdn_step_gated_coalesced_fast(
                ctx,
                pass,
                &s.qkv_conv,
                &s.a,
                &s.b,
                &w.a_log,
                &w.dt_bias,
                gdn_state,
                &s.z,
                &w.norm_w,
                &s.gdn_gated,
                self.gdn_scale,
                self.cfg.linear_num_key_heads,
                self.cfg.rms_norm_eps,
                self.gdn_gate,
            )?;
            ensure!(did_fast, "gdn_step_gated_coalesced_fast unexpectedly declined");
            pass.level_barrier(&[&s.gdn_gated, gdn_state])?;
            return self.project_branch_out(
                ctx,
                pass,
                &s.gdn_gated,
                &w.out_proj,
                &s.branch_out,
                None,
                1,
                hc_inject,
            );
        }
        linear_gemv(ctx, pass, &w.in_proj, &s.hc.mixed, &s.gdn_in)?;
        pass.level_barrier(&[&s.gdn_in])?;
        #[cfg(target_os = "linux")]
        let did_fused_step = crate::kernels::gdn::gdn_step_conv_gated_fused(
            ctx,
            pass,
            &s.qkv,
            conv_window,
            &w.conv_w,
            &s.a,
            &s.b,
            &w.a_log,
            &w.dt_bias,
            gdn_state,
            &s.z,
            &w.norm_w,
            &s.gdn_gated,
            self.gdn_scale,
            self.cfg.linear_num_key_heads,
            self.cfg.rms_norm_eps,
            self.gdn_gate,
        )?;
        #[cfg(not(target_os = "linux"))]
        let did_fused_step = false;
        if did_fused_step {
            pass.level_barrier(&[&s.gdn_gated, gdn_state, conv_window])?;
        } else {
            conv1d_step(ctx, pass, conv_window, &s.qkv, &w.conv_w, &s.qkv_conv)?;
            pass.level_barrier(&[&s.qkv_conv, conv_window])?;
            gdn_step_gated_fused(
                ctx,
                pass,
                &s.qkv_conv,
                &s.a,
                &s.b,
                &w.a_log,
                &w.dt_bias,
                gdn_state,
                &s.z,
                &w.norm_w,
                &s.gdn_gated,
                self.gdn_scale,
                self.cfg.linear_num_key_heads,
                self.cfg.rms_norm_eps,
                self.gdn_gate,
            )?;
            pass.level_barrier(&[&s.gdn_gated, gdn_state])?;
        }
        self.project_branch_out(
            ctx,
            pass,
            &s.gdn_gated,
            &w.out_proj,
            &s.branch_out,
            None,
            1,
            hc_inject,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_decode_branch(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnW,
        s: &Qwen4ExpGraphScratch,
        k_cache: &KvCache,
        v_cache: &KvCache,
        idx_keys: &Tensor,
        blk_keys: &Tensor,
        pos: usize,
        rope_delta: i64,
        hc_inject: Option<HcInjectTarget<'_>>,
    ) -> Result<bool> {
        let cfg = &self.cfg;
        let eps = cfg.rms_norm_eps;
        let rot = cfg.rotary_dim();
        let theta = cfg.rope_parameters.rope_theta;
        let idx = &cfg.indexer;
        let len = pos + 1;
        ensure!(
            pos as i64 + rope_delta >= 0,
            "rotary position {pos} + {rope_delta} is negative"
        );
        linear_gemv_sets(
            ctx,
            pass,
            &s.hc.mixed,
            &[(&w.qkv_proj, &s.attn_qkv), (&w.indexer.qk_proj, &s.idx_qk)],
        )?;
        pass.level_barrier(&[&s.attn_qkv, &s.idx_qk])?;
        #[cfg(target_os = "linux")]
        let did_fused_prep = crate::kernels::attention::attn_qkv_qsa_prep_q8(
            ctx,
            pass,
            &s.qg,
            &w.q_norm,
            &s.q,
            &s.gate,
            &s.k_new,
            &w.k_norm,
            k_cache,
            &s.v_new,
            v_cache,
            &s.idx_qk,
            &w.indexer.q_norm,
            &s.idx_q,
            idx_keys,
            cfg.num_attention_heads,
            idx.n_heads,
            rot,
            pos,
            1,
            theta,
            eps,
            rope_delta,
        )?;
        #[cfg(not(target_os = "linux"))]
        let did_fused_prep = false;
        if !did_fused_prep {
            q_norm_rope_split_decode(
                ctx, pass, &s.qg, &w.q_norm, &s.q, &s.gate, rot, pos, theta, eps,
                rope_delta,
            )?;
            k_norm_rope_scatter_decode(
                ctx, pass, &s.k_new, &w.k_norm, k_cache, rot, pos, theta, eps,
                rope_delta,
            )?;
            scatter_kv(ctx, pass, v_cache, &s.v_new, pos)?;
            qsa::qsa_prep_q(
                ctx,
                pass,
                &s.idx_qk,
                &w.indexer.q_norm,
                &s.idx_q,
                idx.n_heads,
                rot,
                pos,
                theta,
                eps,
                Rope::Delta(rope_delta),
            )?;
            qsa::qsa_scatter_keys(ctx, pass, &s.idx_qk, idx_keys, idx.n_heads, pos)?;
        }
        pass.level_barrier(&[
            &s.q,
            &s.gate,
            &k_cache.values,
            &v_cache.values,
            &s.idx_q,
            idx_keys,
        ])?;
        let mut deferred_blk_keys = false;
        if len.is_multiple_of(idx.compress_ratio) {
            let block = len / idx.compress_ratio - 1;
            qsa::qsa_block_keys(
                ctx,
                pass,
                idx_keys,
                &w.indexer.k_norm,
                blk_keys,
                idx.compress_ratio,
                block,
                1,
                rot,
                theta,
                eps,
                Rope::Delta(rope_delta),
            )?;
            // Dense SDPA does not read block keys. Fold their barrier into
            // the post-SDPA barrier, but keep it before sparse scoring.
            if cfg!(target_os = "linux")
                && len <= idx.dense_limit()
                && crate::env_tuning::knobs().qsa_blk_overlap
            {
                deferred_blk_keys = true;
            } else {
                pass.level_barrier(&[blk_keys])?;
            }
        }
        if len <= idx.dense_limit() {
            sdpa_decode_split64_bf16_gated(
                ctx,
                pass,
                &s.q,
                k_cache,
                v_cache,
                &s.gate,
                &s.attn_gated,
                &s.attn_o,
                len,
                self.attn_scale,
                (&s.sdpa_partials, &s.sdpa_stats),
            )?;
        } else {
            let nb = qsa::visible_blocks(pos, idx.compress_ratio);
            qsa::qsa_scores(
                ctx,
                pass,
                &s.idx_q,
                blk_keys,
                &s.qsa.scores,
                idx.n_heads,
                nb,
                pos,
                idx.compress_ratio,
            )?;
            pass.level_barrier(&[&s.qsa.scores])?;
            qsa::qsa_select_blocks(
                ctx,
                pass,
                &s.qsa.scores,
                &s.qsa.sel,
                &s.qsa.n_sel,
                1,
                nb,
                pos,
                idx.compress_ratio,
                idx.block_topk(),
            )?;
            pass.level_barrier(&[&s.qsa.sel, &s.qsa.n_sel])?;
            qsa::qsa_attention_bf16_gated(
                ctx,
                pass,
                &s.q,
                k_cache,
                v_cache,
                &s.qsa.sel,
                &s.qsa.n_sel,
                &s.gate,
                &s.attn_gated,
                &s.attn_o,
                &s.qsa.split_scratch(),
                1,
                idx.block_topk(),
                idx.compress_ratio,
                pos,
                self.attn_scale,
            )?;
        }
        if deferred_blk_keys {
            pass.level_barrier(&[&s.attn_gated, blk_keys])?;
        } else {
            pass.level_barrier(&[&s.attn_gated])?;
        }
        self.project_branch_out(
            ctx,
            pass,
            &s.attn_gated,
            &w.o_proj,
            &s.branch_out,
            None,
            1,
            hc_inject,
        )
    }

    /// Encodes a single-token decode step reading the token id from GPU buffer
    /// `token_buf` and writing vocab-sized F32 logits into `out_logits`.
    /// Callers with a PLE layer must call [`Self::prepare_step_inputs`] first.
    /// Returns the open [`ComputePass`] so callers can append GPU sampling.
    pub(crate) fn encode_decode_pass<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Qwen4ExpGraphState,
        scratch: &Qwen4ExpGraphScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<ComputePass<'c>> {
        self.encode_decode_pass_parked(ctx, state, scratch, token_buf, out_logits, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_decode_layer(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &Qwen4ExpGraphState,
        scratch: &Qwen4ExpGraphScratch,
        li: usize,
        park: &mut Option<u64>,
        mut pending_inject: bool,
        allow_defer_next: bool,
    ) -> Result<bool> {
        let (h, g) = (self.cfg.hidden_size, self.cfg.hc_count);
        let conv_slot = state.conv_slot;
        let num_layers = self.layers.len();
        let layer = &self.layers[li];
        let lstate = &state.layers[li];

        if let (Some(ple_w), Some(ple_s), Some(pst)) =
            (&layer.ple, &scratch.ple, &state.ple)
        {
            if let Some(value) = park.take() {
                scratch.sync.encode_wait(pass, value)?;
            }
            if pending_inject {
                hc_inject_bf16(
                    ctx,
                    pass,
                    &scratch.hyper,
                    &scratch.branch_out,
                    &scratch.hc.inj,
                    h,
                    g,
                )?;
                pass.level_barrier(&[&scratch.hyper])?;
                pending_inject = false;
            }
            self.ple_decode(ctx, pass, ple_w, ple_s, pst, conv_slot, scratch)?;
        }

        self.hc_read_decode_after(ctx, pass, &layer.attn_hc, scratch, pending_inject)?;
        pending_inject = false;
        let decode_hc =
            Some(HcInjectTarget { hyper: &scratch.hyper, inj: &scratch.hc.inj, g });
        let mixer_injected = match (&layer.mixer, lstate) {
            (MixerW::Gdn(w), LayerState::Gdn { state: gs, conv_windows }) => self
                .gdn_decode_branch(
                    ctx,
                    pass,
                    w,
                    scratch,
                    gs,
                    &conv_windows[conv_slot],
                    decode_hc,
                )?,
            (
                MixerW::Attn(w),
                LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
            ) => self.attn_decode_branch(
                ctx,
                pass,
                w,
                scratch,
                k_cache,
                v_cache,
                idx_keys,
                blk_keys,
                state.pos,
                state.rope_delta,
                decode_hc,
            )?,
            _ => bail!("layer/state kind mismatch at layer {li}"),
        };
        let defer_attn_inject = if mixer_injected {
            pass.level_barrier(&[&scratch.hyper])?;
            false
        } else {
            pass.level_barrier(&[&scratch.branch_out])?;
            let defer = self.hc_read_fast_supported(
                ctx,
                &layer.mlp_hc,
                &scratch.hyper,
                &scratch.hc,
                Some(&scratch.branch_out),
            );
            if !defer {
                hc_inject_bf16(
                    ctx,
                    pass,
                    &scratch.hyper,
                    &scratch.branch_out,
                    &scratch.hc.inj,
                    h,
                    g,
                )?;
                pass.level_barrier(&[&scratch.hyper])?;
            }
            defer
        };

        self.hc_read_decode_after(
            ctx,
            pass,
            &layer.mlp_hc,
            scratch,
            defer_attn_inject,
        )?;
        let moe_injected = decode_moe(
            ctx,
            pass,
            &moe_dims(&self.cfg),
            &layer.ffn.get(),
            &DecodeMoeIo {
                x: &scratch.hc.mixed,
                out: &scratch.branch_out,
                mlp_gu: &scratch.mlp_gu,
                mlp_gate: &scratch.mlp_gate,
                mlp_up: &scratch.mlp_up,
                mlp_act: &scratch.mlp_act,
                hc_inject: decode_hc,
            },
            &scratch.moe,
        )?;
        if moe_injected {
            pass.level_barrier(&[&scratch.hyper])?;
        } else {
            pass.level_barrier(&[&scratch.branch_out])?;
            let next_hc = if li + 1 < num_layers {
                self.layers[li + 1]
                    .ple
                    .is_none()
                    .then_some(&self.layers[li + 1].attn_hc)
            } else {
                Some(&self.final_mixer)
            };
            let defer_mlp = allow_defer_next
                && next_hc.is_some_and(|hc| {
                    self.hc_read_fast_supported(
                        ctx,
                        hc,
                        &scratch.hyper,
                        &scratch.hc,
                        Some(&scratch.branch_out),
                    )
                });
            if defer_mlp {
                pending_inject = true;
            } else {
                hc_inject_bf16(
                    ctx,
                    pass,
                    &scratch.hyper,
                    &scratch.branch_out,
                    &scratch.hc.inj,
                    h,
                    g,
                )?;
                pass.level_barrier(&[&scratch.hyper])?;
            }
        }
        Ok(pending_inject)
    }

    /// [`Self::encode_decode_pass`] with optional parked-step [`StepSync`] wait
    /// encoded immediately before the first host-staged PLE n-gram gather.
    pub(crate) fn encode_decode_pass_parked<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Qwen4ExpGraphState,
        scratch: &Qwen4ExpGraphScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
        mut park: Option<u64>,
    ) -> Result<ComputePass<'c>> {
        #[cfg(target_os = "linux")]
        {
            ensure!(
                state.deferred_gdn.is_none(),
                "deferred GDN state is still pending"
            );
            ensure!(
                state.tree.as_ref().is_none_or(|t| !t.has_deferred()),
                "deferred tree GDN state is still pending"
            );
        }
        ensure!(state.pos < state.capacity, "sequence full ({})", state.capacity);
        ensure!(
            token_buf.dtype() == DType::U32 && token_buf.numel() >= 1,
            "decode token_buf must hold at least 1 U32"
        );
        ensure!(
            out_logits.dtype() == DType::F32
                && out_logits.numel() >= self.cfg.vocab_size,
            "decode out_logits must hold at least {} F32 values",
            self.cfg.vocab_size
        );
        self.set_cache_position(Some(state.pos));
        let pass = ctx.begin_concurrent()?;
        pass.set_label("qwen4exp graph decode");
        #[cfg(target_os = "linux")]
        pass.set_short();
        let (h, g) = (self.cfg.hidden_size, self.cfg.hc_count);
        let conv_slot = state.conv_slot;

        let ids = token_buf.view(0, &[1])?;
        match &scratch.embed_row {
            Some(row) => {
                if let Some(value) = park.take() {
                    scratch.sync.encode_wait(&pass, value)?;
                }
                copy_words(ctx, &pass, row, &scratch.x)?;
            }
            None => embed_rows(ctx, &pass, &self.embed_tokens, &ids, &scratch.x)?,
        }
        pass.level_barrier(&[&scratch.x])?;
        hc_broadcast_bf16(ctx, &pass, &scratch.x, &scratch.hyper, h, g)?;
        pass.level_barrier(&[&scratch.hyper])?;

        let mut pending_inject = false;
        let num_layers = self.layers.len();
        if let Some(sidecar) =
            self.loop_sidecar.as_deref().filter(|sc| sc.num_passes > 1)
        {
            let ld = scratch.loop_decode.as_ref().ok_or_else(|| {
                anyhow::anyhow!("loop_decode scratch missing for looped decode")
            })?;
            let (cs, ce) = (sidecar.config.core_start, sidecar.config.core_end);
            let ratio = self.cfg.indexer.compress_ratio;
            for lid in 0..cs {
                pending_inject = self.encode_decode_layer(
                    ctx,
                    &pass,
                    state,
                    scratch,
                    lid,
                    &mut park,
                    pending_inject,
                    lid + 1 < cs,
                )?;
            }
            copy_words(ctx, &pass, &scratch.hyper, &ld.anchor_h)?;
            pass.level_barrier(&[&ld.anchor_h, &scratch.hyper])?;
            sidecar.snapshot_pre_decode(ctx, &pass, &state.layers, conv_slot, ld)?;

            for lid in cs..ce {
                pending_inject = self.encode_decode_layer(
                    ctx,
                    &pass,
                    state,
                    scratch,
                    lid,
                    &mut park,
                    pending_inject,
                    lid + 1 < ce,
                )?;
            }
            sidecar.barrier_core_state(&pass, &state.layers, conv_slot, true)?;
            sidecar.snapshot_p1_decode(
                ctx,
                &pass,
                &state.layers,
                conv_slot,
                state.pos,
                ratio,
                ld,
            )?;
            copy_words(ctx, &pass, &scratch.hyper, &ld.s_prev)?;
            if sidecar.adaptive {
                copy_words(ctx, &pass, &scratch.hyper, &ld.out_h)?;
                loop_hc_syndrome(ctx, &pass, &scratch.hyper, &ld.syn1, 1, h, g)?;
                pass.level_barrier(&[&ld.s_prev, &ld.out_h, &ld.syn1, &scratch.hyper])?;
            } else {
                pass.level_barrier(&[&ld.s_prev, &scratch.hyper])?;
            }

            let extra = sidecar.num_passes - 1;
            let work = ld.work_bufs();
            for pass_idx in 0..extra {
                sidecar.restore_pre_decode(ctx, &pass, &state.layers, conv_slot, ld)?;
                sidecar.apply_entry(
                    ctx,
                    &pass,
                    pass_idx,
                    &ld.anchor_h,
                    &ld.s_prev,
                    &scratch.hyper,
                    &work,
                    1,
                    false,
                )?;
                for lid in cs..ce {
                    if sidecar.has_mixer(lid) {
                        sidecar.apply_mixer(
                            ctx,
                            &pass,
                            pass_idx,
                            lid,
                            &scratch.hyper,
                            &ld.s_prev,
                            &work,
                            1,
                            false,
                        )?;
                    }
                    let allow_defer = lid + 1 < ce && !sidecar.has_mixer(lid + 1);
                    pending_inject = self.encode_decode_layer(
                        ctx,
                        &pass,
                        state,
                        scratch,
                        lid,
                        &mut None,
                        pending_inject,
                        allow_defer,
                    )?;
                }
                sidecar.barrier_core_state(&pass, &state.layers, conv_slot, true)?;
                if sidecar.adaptive {
                    if pass_idx == 0 {
                        copy_words(ctx, &pass, &scratch.hyper, &ld.s_prev)?;
                        loop_hc_syndrome(
                            ctx,
                            &pass,
                            &scratch.hyper,
                            &ld.syn2,
                            1,
                            h,
                            g,
                        )?;
                        loop_select_rows(
                            ctx,
                            &pass,
                            &ld.out_h,
                            &scratch.hyper,
                            &ld.syn1,
                            &ld.syn1,
                            1,
                            g * h,
                            sidecar.tau_p1,
                            sidecar.tau_p2,
                            0,
                        )?;
                        pass.level_barrier(&[
                            &ld.s_prev,
                            &ld.syn2,
                            &ld.out_h,
                            &scratch.hyper,
                        ])?;
                    } else {
                        loop_select_rows(
                            ctx,
                            &pass,
                            &scratch.hyper,
                            &ld.out_h,
                            &ld.syn1,
                            &ld.syn2,
                            1,
                            g * h,
                            sidecar.tau_p1,
                            sidecar.tau_p2,
                            1,
                        )?;
                        pass.level_barrier(&[&scratch.hyper, &ld.out_h])?;
                    }
                } else if pass_idx + 1 < extra {
                    copy_words(ctx, &pass, &scratch.hyper, &ld.s_prev)?;
                    pass.level_barrier(&[&ld.s_prev, &scratch.hyper])?;
                }
            }
            sidecar.restore_p1_decode(
                ctx,
                &pass,
                &state.layers,
                conv_slot,
                state.pos,
                ratio,
                ld,
            )?;
            for lid in ce..num_layers {
                pending_inject = self.encode_decode_layer(
                    ctx,
                    &pass,
                    state,
                    scratch,
                    lid,
                    &mut park,
                    pending_inject,
                    true,
                )?;
            }
        } else {
            for li in 0..num_layers {
                pending_inject = self.encode_decode_layer(
                    ctx,
                    &pass,
                    state,
                    scratch,
                    li,
                    &mut park,
                    pending_inject,
                    true,
                )?;
            }
        }

        self.hc_read_decode_after(
            ctx,
            &pass,
            &self.final_mixer,
            scratch,
            pending_inject,
        )?;
        let out_view = out_logits.view(0, &[self.cfg.vocab_size])?;
        linear_gemv(ctx, &pass, &self.lm_head, &scratch.hc.mixed, &out_view)?;
        pass.level_barrier(&[out_logits])?;
        Ok(pass)
    }

    /// True early-exit adaptive decode step for `Adaptive-Looped-Qwen4`
    /// (`adaptive && T == 3`): stops after Pass 1 (`syn1 <= tau_p1`, skipping
    /// both extra passes and Pass-1 cache snapshots) or Pass 2 (`syn2 <= tau_p2`,
    /// skipping Pass 3).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_adaptive_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut Qwen4ExpGraphState,
        scratch: &Qwen4ExpGraphBatchScratch,
        slot_in: usize,
        slot_out: usize,
        token: u32,
        draw: Draw<'_>,
    ) -> Result<Option<PendingPass<'a>>> {
        let Some(sidecar) =
            self.loop_sidecar.as_deref().filter(|sc| sc.uses_adaptive_decode())
        else {
            return Ok(None);
        };
        ensure!(state.spec.is_none(), "decode step during a pending speculative step");
        ensure!(state.pos < state.capacity, "sequence full ({})", state.capacity);
        let core = &scratch.core;
        let s = &scratch.scratch;
        let ld = s.loop_decode.as_ref().ok_or_else(|| {
            anyhow::anyhow!("loop_decode scratch missing for adaptive decode")
        })?;

        self.prepare_step_inputs(state, s, token)?;
        let cfg = &self.cfg;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let (cs, ce) = (sidecar.config.core_start, sidecar.config.core_end);
        let num_layers = self.layers.len();
        let conv_slot = state.conv_slot;
        let ratio = cfg.indexer.compress_ratio;
        let work = ld.work_bufs();
        self.set_cache_position(Some(state.pos));

        let encode_head = |pass: &ComputePass<'_>, pending: bool| -> Result<()> {
            self.hc_read_decode_after(ctx, pass, &self.final_mixer, s, pending)?;
            linear_gemv(ctx, pass, &self.lm_head, &s.hc.mixed, &core.logits)?;
            pass.level_barrier(&[&core.logits])?;
            let out = core.next_token.view(slot_out, &[1])?;
            sample_f32(
                ctx,
                pass,
                &core.logits,
                &core.sampler,
                draw.params,
                draw.step,
                &out,
            )?;
            pass.level_barrier(&[&core.next_token])?;
            s.sync.signal_done(pass)
        };

        // Pass A: embed + pre-core + core Pass 0 + syndrome 1.
        {
            let pass = ctx.begin_concurrent()?;
            pass.set_label("decode-loop-p1");
            let ids = core.next_token.view(slot_in, &[1])?;
            match &s.embed_row {
                Some(row) => copy_words(ctx, &pass, row, &s.x)?,
                None => embed_rows(ctx, &pass, &self.embed_tokens, &ids, &s.x)?,
            }
            pass.level_barrier(&[&s.x])?;
            hc_broadcast_bf16(ctx, &pass, &s.x, &s.hyper, h, g)?;
            pass.level_barrier(&[&s.hyper])?;
            let mut pending = false;
            for lid in 0..cs {
                pending = self.encode_decode_layer(
                    ctx,
                    &pass,
                    state,
                    s,
                    lid,
                    &mut None,
                    pending,
                    lid + 1 < cs,
                )?;
            }
            copy_words(ctx, &pass, &s.hyper, &ld.anchor_h)?;
            pass.level_barrier(&[&ld.anchor_h, &s.hyper])?;
            sidecar.snapshot_pre_decode(ctx, &pass, &state.layers, conv_slot, ld)?;
            for lid in cs..ce {
                pending = self.encode_decode_layer(
                    ctx,
                    &pass,
                    state,
                    s,
                    lid,
                    &mut None,
                    pending,
                    lid + 1 < ce,
                )?;
            }
            loop_hc_syndrome(ctx, &pass, &s.hyper, &ld.syn1, 1, h, g)?;
            pass.level_barrier(&[&ld.syn1, &s.hyper])?;
            pass.end()?.commit()?.wait_polled()?;
        }

        let syn1 = ld.syn1.to_f32()?[0];
        if syn1 <= sidecar.tau_p1 {
            sidecar.stats.record(1);
            let pass = ctx.begin_concurrent()?;
            pass.set_label("decode-loop-coda-p1");
            let mut pending = false;
            for lid in ce..num_layers {
                pending = self.encode_decode_layer(
                    ctx, &pass, state, s, lid, &mut None, pending, true,
                )?;
            }
            encode_head(&pass, pending)?;
            let committed = pass.end()?.commit()?;
            state.advance(1);
            return Ok(Some(committed));
        }

        // Pass B: snapshot commit_p1 + restore pre-core + Entry(0) + core Pass 1 + syndrome 2.
        {
            let pass = ctx.begin_concurrent()?;
            pass.set_label("decode-loop-p2");
            copy_words(ctx, &pass, &s.hyper, &ld.s_prev)?;
            pass.level_barrier(&[&ld.s_prev, &s.hyper])?;
            sidecar.snapshot_p1_decode(
                ctx,
                &pass,
                &state.layers,
                conv_slot,
                state.pos,
                ratio,
                ld,
            )?;
            sidecar.restore_pre_decode(ctx, &pass, &state.layers, conv_slot, ld)?;
            sidecar.apply_entry(
                ctx,
                &pass,
                0,
                &ld.anchor_h,
                &ld.s_prev,
                &s.hyper,
                &work,
                1,
                false,
            )?;
            let mut pending = false;
            for lid in cs..ce {
                if sidecar.has_mixer(lid) {
                    sidecar.apply_mixer(
                        ctx, &pass, 0, lid, &s.hyper, &ld.s_prev, &work, 1, false,
                    )?;
                }
                let allow_defer = lid + 1 < ce && !sidecar.has_mixer(lid + 1);
                pending = self.encode_decode_layer(
                    ctx,
                    &pass,
                    state,
                    s,
                    lid,
                    &mut None,
                    pending,
                    allow_defer,
                )?;
            }
            loop_hc_syndrome(ctx, &pass, &s.hyper, &ld.syn2, 1, h, g)?;
            pass.level_barrier(&[&ld.syn2, &s.hyper])?;
            pass.end()?.commit()?.wait_polled()?;
        }

        let syn2 = ld.syn2.to_f32()?[0];
        if syn2 <= sidecar.tau_p2 {
            sidecar.stats.record(2);
            let pass = ctx.begin_concurrent()?;
            pass.set_label("decode-loop-coda-p2");
            sidecar.restore_p1_decode(
                ctx,
                &pass,
                &state.layers,
                conv_slot,
                state.pos,
                ratio,
                ld,
            )?;
            let mut pending = false;
            for lid in ce..num_layers {
                pending = self.encode_decode_layer(
                    ctx, &pass, state, s, lid, &mut None, pending, true,
                )?;
            }
            encode_head(&pass, pending)?;
            let committed = pass.end()?.commit()?;
            state.advance(1);
            return Ok(Some(committed));
        }

        // Pass C + Coda: restore pre-core + Entry(1) + core Pass 2 + restore commit_p1 + coda.
        sidecar.stats.record(3);
        let pass = ctx.begin_concurrent()?;
        pass.set_label("decode-loop-p3-coda");
        copy_words(ctx, &pass, &s.hyper, &ld.s_prev)?;
        pass.level_barrier(&[&ld.s_prev, &s.hyper])?;
        sidecar.restore_pre_decode(ctx, &pass, &state.layers, conv_slot, ld)?;
        sidecar.apply_entry(
            ctx,
            &pass,
            1,
            &ld.anchor_h,
            &ld.s_prev,
            &s.hyper,
            &work,
            1,
            false,
        )?;
        let mut pending = false;
        for lid in cs..ce {
            if sidecar.has_mixer(lid) {
                sidecar.apply_mixer(
                    ctx, &pass, 1, lid, &s.hyper, &ld.s_prev, &work, 1, false,
                )?;
            }
            let allow_defer = lid + 1 < ce && !sidecar.has_mixer(lid + 1);
            pending = self.encode_decode_layer(
                ctx,
                &pass,
                state,
                s,
                lid,
                &mut None,
                pending,
                allow_defer,
            )?;
        }
        sidecar.barrier_core_state(&pass, &state.layers, conv_slot, true)?;
        sidecar.restore_p1_decode(
            ctx,
            &pass,
            &state.layers,
            conv_slot,
            state.pos,
            ratio,
            ld,
        )?;
        let mut pending = false;
        for lid in ce..num_layers {
            pending = self.encode_decode_layer(
                ctx, &pass, state, s, lid, &mut None, pending, true,
            )?;
        }
        encode_head(&pass, pending)?;
        let committed = pass.end()?.commit()?;
        state.advance(1);
        Ok(Some(committed))
    }

    /// Encodes and commits a single-token decode step reading from `token_buf`
    /// and writing logits into `out_logits`.
    #[allow(dead_code)]
    pub(crate) fn encode_decode_step<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Qwen4ExpGraphState,
        scratch: &Qwen4ExpGraphScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<PendingPass<'c>> {
        self.encode_decode_pass(ctx, state, scratch, token_buf, out_logits)?.commit()
    }

    /// Synchronous single-token decode step for `token`, advancing `state.pos`
    /// and returning vocab-sized F32 logits.
    #[allow(dead_code)]
    pub(crate) fn decode_step(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        scratch: &mut Qwen4ExpGraphBatchScratch,
        token: u32,
    ) -> Result<Vec<f32>> {
        #[cfg(target_os = "linux")]
        {
            ensure!(
                state.deferred_gdn.is_none(),
                "deferred GDN state is still pending"
            );
            ensure!(
                state.tree.as_ref().is_none_or(|t| !t.has_deferred()),
                "deferred tree GDN state is still pending"
            );
        }
        let core = &scratch.core;
        let scratch = &mut scratch.scratch;
        check_tokens(&[token], self.cfg.vocab_size)?;
        state.ensure_capacity(ctx, state.pos + 1)?;
        core.next_token.view(0, &[1])?.write_bytes(bytemuck::cast_slice(&[token]))?;
        self.prepare_step_inputs(state, scratch, token)?;
        let token_buf = core.next_token.view(0, &[1])?;
        let pending =
            self.encode_decode_step(ctx, state, scratch, &token_buf, &core.logits)?;
        pending.wait_polled()?;
        state.pos += 1;
        core.logits.to_f32()
    }

    // --- prefill -----------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub(super) fn ple_batched(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &PleW,
        p: &PleScratch,
        conv_in: &Tensor,
        conv_out: &Tensor,
        hyper: &Tensor,
        dequant: &Tensor,
        m: usize,
        conv_capture: Option<&Tensor>,
    ) -> Result<()> {
        let ple = self.cfg.ple.as_ref().expect("PLE weights without PLE config");
        let (h, g, eps) =
            (self.cfg.hidden_size, self.cfg.hc_count, self.cfg.rms_norm_eps);
        self.gather_ngram(ctx, pass, w, p, m)?;
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            hyper,
            &w.norm_query,
            &p.query_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.emb, &p.query_n])?;
        project_mat(ctx, pass, &p.emb, &w.key_proj, &p.key, dequant)?;
        project_mat(ctx, pass, &p.emb, &w.value_proj, &p.value, dequant)?;
        pass.level_barrier(&[&p.key, &p.value])?;
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            &p.key,
            &w.norm_key,
            &p.key_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.key_n])?;
        ple::ple_gate_value_bf16(
            ctx, pass, &p.key_n, &p.query_n, &p.value, &p.gated, h, g,
        )?;
        pass.level_barrier(&[&p.gated])?;
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            &p.gated,
            &w.norm_conv,
            &p.gated_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.gated_n])?;
        if let Some(keep) = conv_capture {
            copy_words(ctx, pass, &p.gated_n, keep)?;
        }
        ple::ple_conv1d_prefill(
            ctx,
            pass,
            conv_in,
            conv_out,
            &p.gated_n,
            &w.conv_w,
            &p.gated,
            hyper,
            ple.ngram_size,
        )?;
        pass.level_barrier(&[hyper, conv_out])
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gdn_batched_core(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &GdnW,
        ps: &PrefillScratch,
        gdn_state: &Tensor,
        conv_windows: &[Tensor; 2],
        conv_slot: usize,
        capture: Option<&Capture>,
    ) -> Result<()> {
        self.gdn_batched_core_with_conv(
            ctx,
            pass,
            w,
            ps,
            gdn_state,
            &conv_windows[conv_slot],
            &conv_windows[1 - conv_slot],
            capture,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gdn_batched_core_with_conv(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &GdnW,
        ps: &PrefillScratch,
        gdn_state: &Tensor,
        conv_in: &Tensor,
        conv_out: &Tensor,
        capture: Option<&Capture>,
    ) -> Result<()> {
        #[cfg(target_os = "linux")]
        let rollback = match capture {
            Some(c) => {
                if let Some((kv, gates)) = c.deferred.as_ref() {
                    crate::kernels::gdn::GdnVerifyRollback::Deferred {
                        kv_out: kv,
                        gates_out: gates,
                    }
                } else if let Some((sb, gates)) = c.state_before.as_ref() {
                    crate::kernels::gdn::GdnVerifyRollback::Replay {
                        state_before: sb,
                        gates_out: gates,
                    }
                } else if let Some(mid) = c.mid.as_ref() {
                    crate::kernels::gdn::GdnVerifyRollback::Mid(mid)
                } else {
                    crate::kernels::gdn::GdnVerifyRollback::None
                }
            }
            None => crate::kernels::gdn::GdnVerifyRollback::None,
        };
        #[cfg(target_os = "linux")]
        let did_fused_verify = crate::kernels::gdn::gdn_verify_conv_gated_fused(
            ctx,
            pass,
            &ps.qkv,
            conv_in,
            conv_out,
            &w.conv_w,
            &ps.a,
            &ps.b,
            &w.a_log,
            &w.dt_bias,
            gdn_state,
            &ps.z,
            &w.norm_w,
            &ps.gdn_gated,
            self.gdn_scale,
            self.cfg.linear_num_key_heads,
            rollback,
            capture.map(|c| &c.conv_in),
            capture.is_some(),
            self.cfg.rms_norm_eps,
            self.gdn_gate,
        )?;
        #[cfg(not(target_os = "linux"))]
        let did_fused_verify = false;
        if did_fused_verify {
            return pass.level_barrier(&[&ps.gdn_gated, gdn_state, conv_out]);
        }
        #[cfg(target_os = "linux")]
        ensure!(
            capture.is_none_or(|c| c.state_before.is_none() && c.deferred.is_none()),
            "GDN replay/deferred rollback capture requires fused verify kernel"
        );
        if let Some(c) = capture {
            copy_words(ctx, pass, &ps.qkv, &c.conv_in)?;
        }
        conv1d_prefill(ctx, pass, conv_in, conv_out, &ps.qkv, &w.conv_w, &ps.qkv_conv)?;
        pass.level_barrier(&[&ps.qkv_conv, conv_out])?;
        let staging = ps.gdn_stage.staging();
        gdn_prefill_mid(
            ctx,
            pass,
            &ps.qkv_conv,
            &ps.a,
            &ps.b,
            &w.a_log,
            &w.dt_bias,
            &staging,
            gdn_state,
            &ps.gdn_out,
            self.gdn_scale,
            self.cfg.linear_num_key_heads,
            capture.and_then(|c| c.mid.as_ref()),
        )?;
        pass.level_barrier(&[&ps.gdn_out, gdn_state])?;
        gated_rmsnorm(
            ctx,
            pass,
            &ps.gdn_out,
            &ps.z,
            &w.norm_w,
            &ps.gdn_gated,
            self.cfg.rms_norm_eps,
            self.gdn_gate,
        )?;
        pass.level_barrier(&[&ps.gdn_gated])
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gdn_batched_core_with_mid_step<'a>(
        &self,
        ctx: &'a MetalContext,
        mut pass: ComputePass<'a>,
        w: &GdnW,
        ps: &PrefillScratch,
        gdn_state: &Tensor,
        conv_in: &Tensor,
        conv_out: &Tensor,
        on_after_mid: impl FnOnce(ComputePass<'a>) -> Result<ComputePass<'a>>,
    ) -> Result<ComputePass<'a>> {
        conv1d_prefill(
            ctx,
            &pass,
            conv_in,
            conv_out,
            &ps.qkv,
            &w.conv_w,
            &ps.qkv_conv,
        )?;
        pass.level_barrier(&[&ps.qkv_conv, conv_out])?;
        let staging = ps.gdn_stage.staging();
        gdn_prefill_mid(
            ctx,
            &pass,
            &ps.qkv_conv,
            &ps.a,
            &ps.b,
            &w.a_log,
            &w.dt_bias,
            &staging,
            gdn_state,
            &ps.gdn_out,
            self.gdn_scale,
            self.cfg.linear_num_key_heads,
            None,
        )?;
        pass.level_barrier(&[&ps.gdn_out, gdn_state])?;
        pass = on_after_mid(pass)?;
        gated_rmsnorm(
            ctx,
            &pass,
            &ps.gdn_out,
            &ps.z,
            &w.norm_w,
            &ps.gdn_gated,
            self.cfg.rms_norm_eps,
            self.gdn_gate,
        )?;
        pass.level_barrier(&[&ps.gdn_gated])?;
        Ok(pass)
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_prefill_branch(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &GdnW,
        ps: &PrefillScratch,
        dequant: &Tensor,
        gdn_state: &Tensor,
        conv_windows: &[Tensor; 2],
        conv_slot: usize,
        capture: Option<&Capture>,
        hc_inject: Option<HcInjectTarget<'_>>,
    ) -> Result<bool> {
        project_stack_or_slices(
            ctx,
            pass,
            &ps.hc.mixed,
            &w.in_proj,
            &ps.stack,
            [
                (&w.in_proj_qkv, &ps.qkv),
                (&w.in_proj_z, &ps.z),
                (&w.in_proj_a, &ps.a),
                (&w.in_proj_b, &ps.b),
            ],
            dequant,
        )?;
        pass.level_barrier(&[&ps.qkv, &ps.z, &ps.a, &ps.b])?;
        #[cfg(target_os = "linux")]
        if ps.m > crate::kernels::gdn::GDN_VERIFY_MAX_ROWS
            && capture.is_none()
            && ps.gdn_out.binding().1.is_multiple_of(4)
            && ps.z.binding().1.is_multiple_of(4)
            && w.norm_w.binding().1.is_multiple_of(4)
            && let Some((aw, use_g64)) = affine_i8_producer_target(
                ctx,
                &ps.gdn_gated,
                &w.out_proj,
                &ps.branch_out,
                dequant,
                ps.m,
                hc_inject,
            )
        {
            let conv_in = &conv_windows[conv_slot];
            let conv_out = &conv_windows[1 - conv_slot];
            conv1d_prefill(
                ctx,
                pass,
                conv_in,
                conv_out,
                &ps.qkv,
                &w.conv_w,
                &ps.qkv_conv,
            )?;
            pass.level_barrier(&[&ps.qkv_conv, conv_out])?;
            let staging = ps.gdn_stage.staging();
            gdn_prefill_mid(
                ctx,
                pass,
                &ps.qkv_conv,
                &ps.a,
                &ps.b,
                &w.a_log,
                &w.dt_bias,
                &staging,
                gdn_state,
                &ps.gdn_out,
                self.gdn_scale,
                self.cfg.linear_num_key_heads,
                None,
            )?;
            pass.level_barrier(&[&ps.gdn_out, gdn_state])?;
            if use_g64 {
                crate::kernels::gdn::gated_rmsnorm_to_i8_g64_b_qs(
                    ctx,
                    pass,
                    &ps.gdn_out,
                    &ps.z,
                    &w.norm_w,
                    dequant,
                    ps.m,
                    self.cfg.linear_num_value_heads,
                    self.cfg.rms_norm_eps,
                    self.gdn_gate,
                )?;
            } else {
                crate::kernels::gdn::gated_rmsnorm_to_i8_g32_b_qs(
                    ctx,
                    pass,
                    &ps.gdn_out,
                    &ps.z,
                    &w.norm_w,
                    dequant,
                    ps.m,
                    self.cfg.linear_num_value_heads,
                    self.cfg.rms_norm_eps,
                    self.gdn_gate,
                )?;
            }
            pass.level_barrier(&[dequant])?;
            crate::kernels::quant::gemm_quant_i8_sets_prequantized(
                ctx,
                pass,
                dequant,
                ps.m,
                aw.in_features(),
                &[(aw, &ps.branch_out)],
                use_g64,
            )?;
            return Ok(false);
        }
        self.gdn_batched_core(
            ctx,
            pass,
            w,
            ps,
            gdn_state,
            conv_windows,
            conv_slot,
            capture,
        )?;
        self.project_branch_out(
            ctx,
            pass,
            &ps.gdn_gated,
            &w.out_proj,
            &ps.branch_out,
            Some(dequant),
            ps.m,
            hc_inject,
        )
    }

    /// The input projections of a batched attention layer: Q and its gate, K,
    /// V and the indexer's rows.
    fn attn_batched_project(
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnW,
        dequant: &Tensor,
        ps: &PrefillScratch,
    ) -> Result<()> {
        let grouped = gguf_project_sets(
            ctx,
            pass,
            &ps.hc.mixed,
            &[
                (&w.q_proj, &ps.qg),
                (&w.k_proj, &ps.k_new),
                (&w.v_proj, &ps.v_new),
                (&w.indexer.qk_proj, &ps.idx_qk),
            ],
        )?;
        if !grouped {
            project_stack_or_slices(
                ctx,
                pass,
                &ps.hc.mixed,
                &w.qkv_proj,
                &ps.stack,
                [(&w.q_proj, &ps.qg), (&w.k_proj, &ps.k_new), (&w.v_proj, &ps.v_new)],
                dequant,
            )?;
            project_mat(
                ctx,
                pass,
                &ps.hc.mixed,
                &w.indexer.qk_proj,
                &ps.idx_qk,
                dequant,
            )?;
        }
        pass.level_barrier(&[&ps.qg, &ps.k_new, &ps.v_new, &ps.idx_qk])
    }

    /// What a batched attention layer leaves in the session, and nothing else:
    /// the K/V rows, the raw indexer keys and the block keys they complete.
    ///
    /// Q is projected too, though nothing reads it. The kernels that project
    /// and store K and V are chosen for the whole group, so without Q they
    /// could be others, with other bits.
    #[allow(clippy::too_many_arguments)]
    fn attn_batched_caches_only(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnW,
        dequant: &Tensor,
        ps: &PrefillScratch,
        k_cache: &KvCache,
        v_cache: &KvCache,
        idx_keys: &Tensor,
        blk_keys: &Tensor,
        at: AttnPos<'_>,
        theta: f32,
        rope: Rope<'_>,
    ) -> Result<()> {
        Self::attn_batched_project(ctx, pass, w, dequant, ps)?;
        self.attn_batched_fill_caches(
            ctx, pass, w, ps, k_cache, v_cache, idx_keys, blk_keys, at, theta, rope,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attn_batched_theta(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnW,
        dequant: &Tensor,
        ps: &PrefillScratch,
        k_cache: &KvCache,
        v_cache: &KvCache,
        idx_keys: &Tensor,
        blk_keys: &Tensor,
        at: AttnPos<'_>,
        theta: f32,
        rope: Rope<'_>,
        hc_inject: Option<HcInjectTarget<'_>>,
    ) -> Result<bool> {
        Self::attn_batched_project(ctx, pass, w, dequant, ps)?;
        #[cfg(target_os = "linux")]
        let i8_target = if ps.gate.binding().1.is_multiple_of(4)
            && ps.attn_o.binding().1.is_multiple_of(4)
        {
            affine_i8_producer_target(
                ctx,
                &ps.attn_gated,
                &w.o_proj,
                &ps.branch_out,
                dequant,
                ps.m,
                hc_inject,
            )
        } else {
            None
        };
        #[cfg(target_os = "linux")]
        if let Some((aw, use_g64)) = i8_target {
            if self.attn_batched_core_inner(
                ctx,
                pass,
                w,
                ps,
                k_cache,
                v_cache,
                idx_keys,
                blk_keys,
                at,
                theta,
                rope,
                Some((dequant, use_g64)),
            )? {
                crate::kernels::quant::gemm_quant_i8_sets_prequantized(
                    ctx,
                    pass,
                    dequant,
                    ps.m,
                    aw.in_features(),
                    &[(aw, &ps.branch_out)],
                    use_g64,
                )?;
                return Ok(false);
            }
            return self.project_branch_out(
                ctx,
                pass,
                &ps.attn_gated,
                &w.o_proj,
                &ps.branch_out,
                Some(dequant),
                ps.m,
                hc_inject,
            );
        }
        self.attn_batched_core(
            ctx, pass, w, ps, k_cache, v_cache, idx_keys, blk_keys, at, theta, rope,
        )?;
        self.project_branch_out(
            ctx,
            pass,
            &ps.attn_gated,
            &w.o_proj,
            &ps.branch_out,
            Some(dequant),
            ps.m,
            hc_inject,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attn_batched_core(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnW,
        ps: &PrefillScratch,
        k_cache: &KvCache,
        v_cache: &KvCache,
        idx_keys: &Tensor,
        blk_keys: &Tensor,
        at: AttnPos<'_>,
        theta: f32,
        rope: Rope<'_>,
    ) -> Result<()> {
        let _ = self.attn_batched_core_inner(
            ctx, pass, w, ps, k_cache, v_cache, idx_keys, blk_keys, at, theta, rope,
            None,
        )?;
        Ok(())
    }

    /// Writes a batch's K/V rows, raw indexer keys and completed block keys from
    /// [`Self::attn_batched_project`]'s output, and prepares Q, its gate and the
    /// indexer queries for the attention that follows.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attn_batched_fill_caches(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnW,
        ps: &PrefillScratch,
        k_cache: &KvCache,
        v_cache: &KvCache,
        idx_keys: &Tensor,
        blk_keys: &Tensor,
        at: AttnPos<'_>,
        theta: f32,
        rope: Rope<'_>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let eps = cfg.rms_norm_eps;
        let rot = cfg.rotary_dim();
        let m = ps.m;
        let idx = &cfg.indexer;
        let (nq, hd) = (cfg.num_attention_heads, cfg.head_dim);
        let pos = at.pos;
        let ratio = idx.compress_ratio;

        #[cfg(target_os = "linux")]
        let fused_qk = hd == 256
            && m <= 65535
            && ctx.max_workgroup_invocations() >= 256
            && matches!(rope, Rope::Delta(_))
            && self.fused_qk_rows;
        #[cfg(not(target_os = "linux"))]
        let fused_qk = false;
        if fused_qk {
            #[cfg(target_os = "linux")]
            let did_fused_all = if let Rope::Delta(delta) = rope {
                crate::kernels::attention::attn_qkv_qsa_prep_q8(
                    ctx,
                    pass,
                    &ps.qg,
                    &w.q_norm,
                    &ps.q,
                    &ps.gate,
                    &ps.k_new,
                    &w.k_norm,
                    k_cache,
                    &ps.v_new,
                    v_cache,
                    &ps.idx_qk,
                    &w.indexer.q_norm,
                    &ps.idx_q,
                    idx_keys,
                    nq,
                    idx.n_heads,
                    rot,
                    pos,
                    m,
                    theta,
                    eps,
                    delta,
                )?
            } else {
                false
            };
            #[cfg(not(target_os = "linux"))]
            let did_fused_all = false;
            if !did_fused_all {
                #[cfg(target_os = "linux")]
                if let Rope::Delta(delta) = rope {
                    q_norm_rope_split_rows(
                        ctx, pass, &ps.qg, &w.q_norm, &ps.q, &ps.gate, rot, pos, theta,
                        eps, delta,
                    )?;
                    k_norm_rope_scatter_rows(
                        ctx, pass, &ps.k_new, &w.k_norm, k_cache, rot, pos, theta, eps,
                        delta,
                    )?;
                }
                scatter_kv(ctx, pass, v_cache, &ps.v_new, pos)?;
                qsa::qsa_prep_q(
                    ctx,
                    pass,
                    &ps.idx_qk,
                    &w.indexer.q_norm,
                    &ps.idx_q,
                    idx.n_heads,
                    rot,
                    pos,
                    theta,
                    eps,
                    rope,
                )?;
                qsa::qsa_scatter_keys(
                    ctx,
                    pass,
                    &ps.idx_qk,
                    idx_keys,
                    idx.n_heads,
                    pos,
                )?;
            }
            pass.level_barrier(&[
                &ps.q,
                &ps.gate,
                &k_cache.values,
                &v_cache.values,
                &ps.idx_q,
                idx_keys,
            ])?;
            let mut wrote_blocks = false;
            match (pos.arg, at.block) {
                (Arg::Const(p), _) => {
                    let first_block = p / ratio;
                    let complete = (p + m) / ratio;
                    if complete > first_block {
                        qsa::qsa_block_keys(
                            ctx,
                            pass,
                            idx_keys,
                            &w.indexer.k_norm,
                            blk_keys,
                            ratio,
                            first_block,
                            complete - first_block,
                            rot,
                            theta,
                            eps,
                            rope,
                        )?;
                        wrote_blocks = true;
                    }
                }
                (Arg::Gpu(_), Some((block, count))) => {
                    ensure!(m == 1, "a GPU-supplied position needs a single row");
                    let first_min = pos.min / ratio;
                    let completed_end = (pos.max + 1) / ratio;
                    if completed_end > first_min {
                        qsa::qsa_block_keys(
                            ctx,
                            pass,
                            idx_keys,
                            &w.indexer.k_norm,
                            blk_keys,
                            ratio,
                            Pos::gpu(block, first_min, completed_end - 1),
                            Pos::gpu(count, 0, 1),
                            rot,
                            theta,
                            eps,
                            rope,
                        )?;
                        wrote_blocks = true;
                    }
                }
                (Arg::Gpu(_), None) => {
                    bail!("a GPU-supplied position needs its block words")
                }
            }
            if wrote_blocks {
                pass.level_barrier(&[blk_keys])?;
            }
        } else {
            split_q_gate(ctx, pass, &ps.qg, &ps.q, &ps.gate)?;
            rmsnorm_bf16(
                ctx,
                pass,
                &ps.k_new,
                &w.k_norm,
                &ps.k_new,
                eps,
                NORM_WEIGHT_BIAS,
            )?;
            qsa::qsa_prep_q(
                ctx,
                pass,
                &ps.idx_qk,
                &w.indexer.q_norm,
                &ps.idx_q,
                idx.n_heads,
                rot,
                pos,
                theta,
                eps,
                rope,
            )?;
            qsa::qsa_scatter_keys(ctx, pass, &ps.idx_qk, idx_keys, idx.n_heads, pos)?;
            pass.level_barrier(&[&ps.q, &ps.gate, &ps.k_new, &ps.idx_q, idx_keys])?;
            rmsnorm_bf16(ctx, pass, &ps.q, &w.q_norm, &ps.q, eps, NORM_WEIGHT_BIAS)?;
            rope_neox(
                ctx,
                pass,
                &ps.k_new,
                cfg.num_key_value_heads,
                rot,
                pos,
                theta,
                rope,
            )?;
            match (pos.arg, at.block) {
                (Arg::Const(p), _) => {
                    let first_block = p / ratio;
                    let complete = (p + m) / ratio;
                    if complete > first_block {
                        qsa::qsa_block_keys(
                            ctx,
                            pass,
                            idx_keys,
                            &w.indexer.k_norm,
                            blk_keys,
                            ratio,
                            first_block,
                            complete - first_block,
                            rot,
                            theta,
                            eps,
                            rope,
                        )?;
                    }
                }
                (Arg::Gpu(_), Some((block, count))) => {
                    ensure!(m == 1, "a GPU-supplied position needs a single row");
                    let first_min = pos.min / ratio;
                    let completed_end = (pos.max + 1) / ratio;
                    if completed_end > first_min {
                        qsa::qsa_block_keys(
                            ctx,
                            pass,
                            idx_keys,
                            &w.indexer.k_norm,
                            blk_keys,
                            ratio,
                            Pos::gpu(block, first_min, completed_end - 1),
                            Pos::gpu(count, 0, 1),
                            rot,
                            theta,
                            eps,
                            rope,
                        )?;
                    }
                }
                (Arg::Gpu(_), None) => {
                    bail!("a GPU-supplied position needs its block words")
                }
            }
            pass.level_barrier(&[&ps.q, &ps.k_new, blk_keys])?;
            rope_neox(ctx, pass, &ps.q, nq, rot, pos, theta, rope)?;
            scatter_kv(ctx, pass, k_cache, &ps.k_new, pos)?;
            scatter_kv(ctx, pass, v_cache, &ps.v_new, pos)?;
            pass.level_barrier(&[&ps.q, &k_cache.values, &v_cache.values])?;
        }
        Ok(())
    }

    /// Runs batched attention and its output gate; when `fuse_i8_scratch` is
    /// `Some((dequant, use_g64))` and the unfused `sigmoid_mul_bf16` epilogue
    /// is reached, fuses `attn_gate_mul_to_i8_g{32,64}_b_qs` directly into
    /// `dequant` and returns `Ok(true)` so the caller can dispatch
    /// `quant::gemm_quant_i8_sets_prequantized` without materializing
    /// `ps.attn_gated` or taking an extra barrier.
    #[allow(clippy::too_many_arguments)]
    fn attn_batched_core_inner(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnW,
        ps: &PrefillScratch,
        k_cache: &KvCache,
        v_cache: &KvCache,
        idx_keys: &Tensor,
        blk_keys: &Tensor,
        at: AttnPos<'_>,
        theta: f32,
        rope: Rope<'_>,
        fuse_i8_scratch: Option<(&Tensor, bool)>,
    ) -> Result<bool> {
        self.attn_batched_fill_caches(
            ctx, pass, w, ps, k_cache, v_cache, idx_keys, blk_keys, at, theta, rope,
        )?;
        let cfg = &self.cfg;
        let m = ps.m;
        let idx = &cfg.indexer;
        let (nq, hd) = (cfg.num_attention_heads, cfg.head_dim);
        let pos = at.pos;

        let dense_kv = |len: usize| -> Result<(&Tensor, &Tensor)> {
            match &ps.kv_staging {
                None => Ok((&k_cache.values, &v_cache.values)),
                Some([ks, vs]) => {
                    match k_cache.kv().format()? {
                        KvFormat::Q8 => {
                            kv_dequant_q8(ctx, pass, k_cache, ks, len)?;
                            kv_dequant_q8(ctx, pass, v_cache, vs, len)?;
                        }
                        KvFormat::Q4 => {
                            kv_dequant_q4(ctx, pass, k_cache, ks, len)?;
                            kv_dequant_q4(ctx, pass, v_cache, vs, len)?;
                        }
                        KvFormat::Nvfp4 => {
                            kv_dequant_nvfp4(ctx, pass, k_cache, ks, len)?;
                            kv_dequant_nvfp4(ctx, pass, v_cache, vs, len)?;
                        }
                        KvFormat::Nvfp4H => {
                            kv_dequant_nvfp4h(ctx, pass, k_cache, ks, len)?;
                            kv_dequant_nvfp4h(ctx, pass, v_cache, vs, len)?;
                        }
                        KvFormat::Bf16 => unreachable!("bf16 has no kv_staging"),
                    }
                    pass.level_barrier(&[ks, vs])?;
                    Ok((ks, vs))
                }
            }
        };
        let dense_attn = |q: &Tensor,
                          k: &Tensor,
                          v: &Tensor,
                          out: &Tensor,
                          gated_target: Option<(&Tensor, &Tensor)>|
         -> Result<bool> {
            #[cfg(target_os = "linux")]
            if ctx.matrix_units()
                && q.shape()[0] <= SDPA_ROWS_SPLIT_MAX_ROWS
                && ps.attn_rows_split.numel()
                    >= sdpa_rows_split_scratch_numel(
                        q.shape()[0],
                        nq,
                        hd,
                        pos.max + q.shape()[0],
                    )
            {
                if let Some((g, gated_out)) = gated_target
                    && g.binding().1.is_multiple_of(4)
                    && gated_out.binding().1.is_multiple_of(4)
                {
                    crate::kernels::attention::sdpa_rows_split_bf16_gated(
                        ctx,
                        pass,
                        q,
                        k,
                        v,
                        g,
                        gated_out,
                        pos,
                        self.attn_scale,
                        &ps.attn_rows_split,
                    )?;
                    return Ok(true);
                }
                sdpa_rows_split(
                    ctx,
                    pass,
                    q,
                    k,
                    v,
                    out,
                    pos,
                    self.attn_scale,
                    &ps.attn_rows_split,
                )?;
                return Ok(false);
            }
            let _ = gated_target;
            sdpa_prefill(ctx, pass, q, k, v, out, pos, self.attn_scale)?;
            Ok(false)
        };
        let try_dense_split_q8 = |q: &Tensor,
                                  out: &Tensor,
                                  gate: Option<&Tensor>|
         -> Result<bool> {
            #[cfg(target_os = "linux")]
            {
                let q_rows = q.shape()[0];
                if !ctx.matrix_units()
                    && m <= SDPA_ROWS_SPLIT_MAX_ROWS
                    && k_cache.scales.is_some()
                    && q_rows <= SDPA_ROWS_SPLIT_MAX_ROWS
                    && 32 * (nq / cfg.num_key_value_heads)
                        <= ctx.max_workgroup_invocations()
                    && ps.attn_rows_split.numel()
                        >= sdpa_rows_split_q8_scratch_numel(
                            q_rows,
                            nq,
                            hd,
                            pos.max + q_rows,
                        )
                {
                    let g_ok = gate.filter(|g| {
                        g.binding().1.is_multiple_of(4)
                            && out.binding().1.is_multiple_of(4)
                    });
                    match (k_cache.kv().format()?, g_ok) {
                        (KvFormat::Q8, Some(g)) => {
                            crate::kernels::attention::sdpa_rows_split_q8_bf16_gated(
                                ctx,
                                pass,
                                q,
                                k_cache,
                                v_cache,
                                g,
                                out,
                                pos,
                                self.attn_scale,
                                &ps.attn_rows_split,
                            )?;
                            return Ok(true);
                        }
                        (KvFormat::Q8, None) => {
                            sdpa_rows_split_q8(
                                ctx,
                                pass,
                                q,
                                k_cache,
                                v_cache,
                                out,
                                pos,
                                self.attn_scale,
                                &ps.attn_rows_split,
                            )?;
                            return Ok(true);
                        }
                        (KvFormat::Q4, Some(g)) => {
                            crate::kernels::attention::sdpa_rows_split_q4_bf16_gated(
                                ctx,
                                pass,
                                q,
                                k_cache,
                                v_cache,
                                g,
                                out,
                                pos,
                                self.attn_scale,
                                &ps.attn_rows_split,
                            )?;
                            return Ok(true);
                        }
                        (KvFormat::Q4, None) => {
                            sdpa_rows_split_q4(
                                ctx,
                                pass,
                                q,
                                k_cache,
                                v_cache,
                                out,
                                pos,
                                self.attn_scale,
                                &ps.attn_rows_split,
                            )?;
                            return Ok(true);
                        }
                        (KvFormat::Nvfp4, Some(g)) => {
                            crate::kernels::attention::sdpa_rows_split_nvfp4_bf16_gated(
                                    ctx,
                                    pass,
                                    q,
                                    k_cache,
                                    v_cache,
                                    g,
                                    out,
                                    pos,
                                    self.attn_scale,
                                    &ps.attn_rows_split,
                                )?;
                            return Ok(true);
                        }
                        (KvFormat::Nvfp4, None) => {
                            sdpa_rows_split_nvfp4(
                                ctx,
                                pass,
                                q,
                                k_cache,
                                v_cache,
                                out,
                                pos,
                                self.attn_scale,
                                &ps.attn_rows_split,
                            )?;
                            return Ok(true);
                        }
                        (KvFormat::Nvfp4H, g) => {
                            crate::kernels::attention::sdpa_rows_split_nvfp4h(
                                ctx,
                                pass,
                                q,
                                k_cache,
                                v_cache,
                                g,
                                out,
                                pos,
                                self.attn_scale,
                                &ps.attn_rows_split,
                            )?;
                            return Ok(true);
                        }
                        (KvFormat::Bf16, _) => {}
                    }
                }
            }
            let _ = (q, out, gate);
            Ok(false)
        };

        // With a gated dense prefix on a small verify pass (`m <= MAX_DRAFTS + 1`),
        // at most MAX_DRAFTS sparse rows remain and must use Split so they are
        // gated in place too. Wide copy bursts (`m > MAX_DRAFTS + 1`) route
        // directly through the prefill FlashAttention / QSA path.
        const { assert!(MAX_DRAFTS < qsa::QSA_QUERY_MIN_ROWS) };
        let dense_rows = idx.dense_limit().saturating_sub(pos.max).min(m);
        #[cfg(target_os = "linux")]
        let dense_gated = if ps.verify
            && m <= MAX_DRAFTS + 1
            && ctx.matrix_units()
            && dense_rows > 0
            && k_cache.scales.is_some()
            && hd == 256
            && ctx.max_workgroup_invocations() >= 256
            && pos.max + dense_rows < GQA_FOLD_MIN_CONTEXT
            && let Arg::Const(base) = pos.arg
        {
            sdpa_verify_q8_gated(
                ctx,
                pass,
                &prefix_rows(&ps.q, dense_rows)?,
                k_cache,
                v_cache,
                &prefix_rows(&ps.gate, dense_rows)?,
                &prefix_rows(&ps.attn_gated, dense_rows)?,
                base,
                self.attn_scale,
                &ps.attn_rows_split,
            )?;
            if dense_rows == m {
                pass.level_barrier(&[&ps.attn_gated])?;
                return Ok(false);
            }
            true
        } else {
            false
        };
        #[cfg(not(target_os = "linux"))]
        let dense_gated = false;

        if pos.max + m <= idx.dense_limit() {
            let can_gate_in_combine = fuse_i8_scratch.is_none()
                && ps.gate.binding().1.is_multiple_of(4)
                && ps.attn_gated.binding().1.is_multiple_of(4);
            if can_gate_in_combine
                && try_dense_split_q8(&ps.q, &ps.attn_gated, Some(&ps.gate))?
            {
                pass.level_barrier(&[&ps.attn_gated])?;
                return Ok(false);
            }
            if !can_gate_in_combine && try_dense_split_q8(&ps.q, &ps.attn_o, None)? {
                // falls through to sigmoid_mul or fused i8 prep below
            } else {
                let (k_dense, v_dense) = dense_kv(pos.max + m)?;
                let gated_target =
                    can_gate_in_combine.then_some((&ps.gate, &ps.attn_gated));
                if dense_attn(&ps.q, k_dense, v_dense, &ps.attn_o, gated_target)? {
                    pass.level_barrier(&[&ps.attn_gated])?;
                    return Ok(false);
                }
            }
        } else {
            let sparse_rows = m.saturating_sub(dense_rows);
            let will_use_query = sparse_rows > 0
                && matches!(
                    ps.qsa.route.for_rows(sparse_rows.min(ps.qsa.n_sel.numel())),
                    SparseAttnRoute::Query
                );
            let stage_sparse_bf16 = cfg!(target_os = "linux")
                && (ctx.matrix_units() || qsa::qsa_attention_m8_supported(ctx))
                && will_use_query
                && ps
                    .kv_staging
                    .as_ref()
                    .is_some_and(|[ks, _]| pos.max + m <= ks.shape()[1])
                && self.qsa_stage_bf16;
            let staged_kv =
                if stage_sparse_bf16 { Some(dense_kv(pos.max + m)?) } else { None };
            if dense_rows > 0 && !dense_gated {
                let q = ps.q.view(0, &[dense_rows, nq, hd])?;
                let out = ps.attn_o.view(0, &[dense_rows, nq, hd])?;
                if staged_kv.is_some() || !try_dense_split_q8(&q, &out, None)? {
                    let (k_dense, v_dense) = match staged_kv {
                        Some(kv) => kv,
                        None => dense_kv(pos.max + dense_rows)?,
                    };
                    let _ = dense_attn(&q, k_dense, v_dense, &out, None)?;
                }
            }
            let mut gated_in_place = false;
            let qb_cap = ps.qsa.n_sel.numel();
            for q0 in (dense_rows..m).step_by(qb_cap) {
                let qb = qb_cap.min(m - q0);
                let base = pos.offset(q0)?;
                let nb_max = qsa::visible_blocks(base.max + qb - 1, idx.compress_ratio);
                let idx_q = ps.idx_q.view(
                    q0 * idx.n_heads * INDEXER_D,
                    &[qb, idx.n_heads, INDEXER_D],
                )?;
                let q = ps.q.view(q0 * nq * hd, &[qb, nq, hd])?;
                let out = ps.attn_o.view(q0 * nq * hd, &[qb, nq, hd])?;
                qsa::qsa_scores(
                    ctx,
                    pass,
                    &idx_q,
                    blk_keys,
                    &ps.qsa.scores,
                    idx.n_heads,
                    nb_max,
                    base,
                    idx.compress_ratio,
                )?;
                pass.level_barrier(&[&ps.qsa.scores])?;
                qsa::qsa_select_blocks(
                    ctx,
                    pass,
                    &ps.qsa.scores,
                    &ps.qsa.sel,
                    &ps.qsa.n_sel,
                    qb,
                    nb_max,
                    base,
                    idx.compress_ratio,
                    idx.block_topk(),
                )?;
                pass.level_barrier(&[&ps.qsa.sel, &ps.qsa.n_sel])?;
                match ps.qsa.route.for_rows(qb) {
                    SparseAttnRoute::Split
                        if dense_gated || (dense_rows == 0 && qb == m) =>
                    {
                        qsa::qsa_attention_bf16_gated(
                            ctx,
                            pass,
                            &q,
                            k_cache,
                            v_cache,
                            &ps.qsa.sel,
                            &ps.qsa.n_sel,
                            &ps.gate.view(q0 * nq * hd, &[qb, nq, hd])?,
                            &ps.attn_gated.view(q0 * nq * hd, &[qb, nq, hd])?,
                            &out,
                            &ps.qsa.split_scratch(),
                            qb,
                            idx.block_topk(),
                            idx.compress_ratio,
                            base,
                            self.attn_scale,
                        )?;
                        gated_in_place = true;
                    }
                    SparseAttnRoute::Split => qsa::qsa_attention(
                        ctx,
                        pass,
                        &q,
                        k_cache,
                        v_cache,
                        &ps.qsa.sel,
                        &ps.qsa.n_sel,
                        &out,
                        &ps.qsa.split_scratch(),
                        qb,
                        idx.block_topk(),
                        idx.compress_ratio,
                        base,
                        self.attn_scale,
                    )?,
                    SparseAttnRoute::Query => match staged_kv {
                        Some((ks, vs)) => qsa::qsa_attention_query(
                            ctx,
                            pass,
                            &q,
                            ks,
                            vs,
                            &ps.qsa.sel,
                            &ps.qsa.n_sel,
                            &out,
                            qb,
                            idx.block_topk(),
                            idx.compress_ratio,
                            base,
                            self.attn_scale,
                        )?,
                        None if matches!(
                            k_cache.kv().format()?,
                            KvFormat::Nvfp4 | KvFormat::Nvfp4H | KvFormat::Q4
                        ) || (!ctx.matrix_units()
                            && k_cache.scales.is_some()
                            && !ctx.shader_int8()) =>
                        {
                            qsa::qsa_attention(
                                ctx,
                                pass,
                                &q,
                                k_cache,
                                v_cache,
                                &ps.qsa.sel,
                                &ps.qsa.n_sel,
                                &out,
                                &ps.qsa.split_scratch(),
                                qb,
                                idx.block_topk(),
                                idx.compress_ratio,
                                base,
                                self.attn_scale,
                            )?
                        }
                        None => qsa::qsa_attention_query(
                            ctx,
                            pass,
                            &q,
                            k_cache,
                            v_cache,
                            &ps.qsa.sel,
                            &ps.qsa.n_sel,
                            &out,
                            qb,
                            idx.block_topk(),
                            idx.compress_ratio,
                            base,
                            self.attn_scale,
                        )?,
                    },
                }
                if q0 + qb < m {
                    pass.level_barrier(&[&out])?;
                }
            }
            if gated_in_place {
                pass.level_barrier(&[&ps.attn_gated])?;
                return Ok(false);
            }
        }
        pass.level_barrier(&[&ps.attn_o])?;
        #[cfg(target_os = "linux")]
        if let Some((dequant, use_g64)) = fuse_i8_scratch {
            if use_g64 {
                crate::kernels::attention::attn_gate_mul_to_i8_g64_b_qs(
                    ctx,
                    pass,
                    &ps.gate,
                    &ps.attn_o,
                    dequant,
                    m,
                    nq * hd,
                )?;
            } else {
                crate::kernels::attention::attn_gate_mul_to_i8_g32_b_qs(
                    ctx,
                    pass,
                    &ps.gate,
                    &ps.attn_o,
                    dequant,
                    m,
                    nq * hd,
                )?;
            }
            pass.level_barrier(&[dequant])?;
            return Ok(true);
        }
        #[cfg(not(target_os = "linux"))]
        let _ = fuse_i8_scratch;
        sigmoid_mul_bf16(ctx, pass, &ps.gate, &ps.attn_o, &ps.attn_gated)?;
        pass.level_barrier(&[&ps.attn_gated])?;
        Ok(false)
    }

    /// Whether a prefill chunk leaves its last layer's output rows unread, so
    /// that the layer only has to fill its caches ([`last_rows_read`]).
    pub(super) fn last_rows_unread(
        &self,
        logits: Logits,
        draws: bool,
        dflash2_tail: usize,
    ) -> bool {
        let last = self.layers.len() - 1;
        let taps = match &self.dflash2 {
            Some(df) if dflash2_tail > 0 => df.config.target_layer_ids.as_slice(),
            _ => &[],
        };
        let looped = self.loop_sidecar.as_deref().is_some_and(|sc| sc.num_passes > 1);
        matches!(self.layers[last].mixer, MixerW::Attn(_))
            && !last_rows_read(logits, draws, self.mtp.is_some(), looped, taps, last)
    }

    /// Encodes a batched trunk pass (prefill or speculative verify) without
    /// committing. Returns the [`EncodedPass`] with `s.sync.signal_done`
    /// already recorded.
    pub(super) fn encode_batch<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Qwen4ExpGraphState,
        s: &Qwen4ExpGraphScratch,
        core: &UnifiedScratch,
        ps: &PrefillScratch,
        mode: BatchMode<'_>,
    ) -> Result<EncodedPass<'a>> {
        self.encode_batch_with_tree_commit(ctx, state, s, core, ps, mode, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_batch_with_tree_commit<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Qwen4ExpGraphState,
        s: &Qwen4ExpGraphScratch,
        core: &UnifiedScratch,
        ps: &PrefillScratch,
        mode: BatchMode<'_>,
        tree_commit: Option<(usize, usize)>,
    ) -> Result<EncodedPass<'a>> {
        let pass = begin_batched(ctx, ps.m)?;
        #[cfg(target_os = "linux")]
        let conv_slot =
            if tree_commit.is_some() { 1 - state.conv_slot } else { state.conv_slot };
        #[cfg(not(target_os = "linux"))]
        let conv_slot = state.conv_slot;
        let span = LayerSpan {
            layers: 0..self.layers.len(),
            pos: state.pos,
            conv_slot,
            prologue: true,
            epilogue: true,
            aux: None,
            last_rows_unread: match mode {
                BatchMode::Prefill { logits, draw, dflash2_tail, .. } => {
                    self.last_rows_unread(logits, draw.is_some(), dflash2_tail)
                }
                BatchMode::Verify { .. } => false,
            },
        };
        self.encode_batch_span(
            ctx,
            &pass,
            state,
            s,
            core,
            ps,
            mode,
            tree_commit,
            &span,
        )?;
        s.sync.signal_done(&pass)?;
        pass.end()
    }

    /// Encodes the part of a batched pass `span` names. A whole pass is one
    /// span; a layer-major prefill encodes each layer over every chunk of the
    /// prompt before the next layer.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_batch_span(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &Qwen4ExpGraphState,
        s: &Qwen4ExpGraphScratch,
        core: &UnifiedScratch,
        ps: &PrefillScratch,
        mode: BatchMode<'_>,
        tree_commit: Option<(usize, usize)>,
        span: &LayerSpan<'_>,
    ) -> Result<()> {
        let m = ps.m;
        let (pos, conv_slot) = (span.pos, span.conv_slot);
        ensure!(pos + m <= state.capacity, "sequence full ({})", state.capacity);
        let cfg = &self.cfg;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        #[cfg(not(target_os = "linux"))]
        let _ = tree_commit;
        let verify = matches!(mode, BatchMode::Verify { .. });
        pass.set_label(if verify { "verify" } else { "qwen4exp graph prefill" });
        self.set_cache_position(verify.then_some(pos));
        if !verify && m > GATED_PREFILL_ROWS && self.expert_cache.is_some() {
            pass.gate_host_waits();
        }
        if verify {
            ensure!(
                m <= self.max_verify_drafts() + 1,
                "verify batch of {m} rows exceeds {}",
                self.max_verify_drafts() + 1
            );
            #[cfg(target_os = "linux")]
            if m <= MAX_DRAFTS + 1 {
                pass.set_short();
            }
        }
        let spec = if verify { s.spec.as_ref() } else { None };
        #[cfg(target_os = "linux")]
        {
            ensure!(
                state.deferred_gdn.is_none() || tree_commit.is_none(),
                "linear and tree deferred GDN commits cannot both be pending"
            );
            let mut flushed = false;
            if let Some(def) = state.deferred_gdn {
                let sp = s
                    .spec
                    .as_ref()
                    .filter(|sp| !sp.deferred_kv.is_empty())
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "deferred GDN state pending without deferred scratch"
                        )
                    })?;
                self.encode_deferred_gdn_commit(ctx, pass, state, sp, def.m, def.keep)?;
                flushed = true;
            }
            if let Some((commit_slot, keep_len)) = tree_commit {
                let ts = s.tree_scratch.as_deref().ok_or_else(|| {
                    anyhow::anyhow!(
                        "deferred tree GDN state pending without tree scratch"
                    )
                })?;
                self.encode_prepared_tree_deferred_commit(
                    ctx,
                    pass,
                    ts,
                    commit_slot,
                    keep_len,
                )?;
                flushed = true;
            }
            if flushed {
                pass.level_barrier(&[])?;
            }
        }
        let vision = match mode {
            BatchMode::Prefill { vision, .. } => vision,
            BatchMode::Verify { .. } => None,
        };
        let rope = match vision {
            Some(v) => v.rope(),
            None => Rope::Delta(state.rope_delta),
        };

        if span.prologue {
            if self.embed_paged.is_none() {
                embed_rows(ctx, pass, &self.embed_tokens, &ps.ids, &ps.x)?;
            }
            if let Some(v) = vision {
                let overrides = row_overrides(v.images, pos, m, h)?;
                if !overrides.is_empty() {
                    pass.level_barrier(&[&ps.x])?;
                    override_rows(ctx, pass, &ps.x, &overrides, h)?;
                }
            }
            pass.level_barrier(&[&ps.x])?;
            hc_broadcast_bf16(ctx, pass, &ps.x, &ps.hyper, h, g)?;
            pass.level_barrier(&[&ps.hyper])?;
        }

        let mut gdn_index = 0usize;
        let mut gdn_idx_of = Vec::with_capacity(self.layers.len());
        for lstate in &state.layers {
            if matches!(lstate, LayerState::Gdn { .. }) {
                gdn_idx_of.push(Some(gdn_index));
                gdn_index += 1;
            } else {
                gdn_idx_of.push(None);
            }
        }
        let dflash2_aux = match (&self.dflash2, &s.dflash2, mode) {
            (Some(_), Some(dsc), BatchMode::Verify { .. }) => {
                let dst = if m <= dsc.max_verify_rows {
                    &dsc.aux_verify
                } else {
                    ensure!(
                        m <= dsc.ctx_cap,
                        "verify batch of {m} rows exceeds DFlash2 aux_prefill cap {}",
                        dsc.ctx_cap
                    );
                    &dsc.aux_prefill
                };
                Some((dst, 0usize, m))
            }
            (Some(_), Some(dsc), BatchMode::Prefill { dflash2_tail, .. })
                if dflash2_tail > 0 =>
            {
                Some((
                    span.aux.unwrap_or(&dsc.aux_prefill),
                    m - dflash2_tail,
                    dflash2_tail,
                ))
            }
            _ => None,
        };

        let fuse_epilogue = m <= GEMV_MAX_ROWS_WIDE;
        #[cfg(target_os = "linux")]
        let fuse_mixer_epilogue = if crate::env_tuning::knobs().fused_mixer_hc_wide {
            m <= skinny::DENSE_SMALLM_THRESHOLD
        } else {
            fuse_epilogue
        };
        #[cfg(not(target_os = "linux"))]
        let fuse_mixer_epilogue = fuse_epilogue;
        let mut pending_inject = false;
        let num_layers = self.layers.len();
        let run_batch_layer = |li: usize,
                               capture_gdn: Option<usize>,
                               record_capture: bool,
                               mut pending_inject: bool,
                               allow_defer_next: bool|
         -> Result<bool> {
            let layer = &self.layers[li];
            let lstate = &state.layers[li];
            let capture = if record_capture {
                match (spec, lstate, capture_gdn) {
                    (Some(sp), LayerState::Gdn { .. }, Some(gi)) => {
                        #[cfg(target_os = "linux")]
                        let deferred_mode = !sp.deferred_kv.is_empty();
                        #[cfg(not(target_os = "linux"))]
                        let deferred_mode = false;
                        #[cfg(target_os = "linux")]
                        let replay_mode = !deferred_mode && !sp.state_before.is_empty();
                        #[cfg(not(target_os = "linux"))]
                        let replay_mode = false;
                        let mid = (m > 1 && !replay_mode && !deferred_mode)
                            .then(|| {
                                sp.mid[gi].view(
                                    0,
                                    &[
                                        m - 1,
                                        cfg.linear_num_value_heads,
                                        GDN_HEAD_DIM,
                                        GDN_HEAD_DIM,
                                    ],
                                )
                            })
                            .transpose()?;
                        #[cfg(target_os = "linux")]
                        let state_before = (m > 1 && replay_mode)
                            .then(|| {
                                Ok::<_, anyhow::Error>((
                                    sp.state_before[gi].clone(),
                                    sp.gdn_gates[gi]
                                        .view(0, &[m, 2, cfg.linear_num_value_heads])?,
                                ))
                            })
                            .transpose()?;
                        #[cfg(target_os = "linux")]
                        let deferred = (m > 1 && deferred_mode)
                            .then(|| {
                                Ok::<_, anyhow::Error>((
                                    sp.deferred_kv[gi].view(
                                        0,
                                        &[
                                            m,
                                            2 * cfg.linear_num_value_heads,
                                            GDN_HEAD_DIM,
                                        ],
                                    )?,
                                    sp.deferred_gates[gi]
                                        .view(0, &[m, 3, cfg.linear_num_value_heads])?,
                                ))
                            })
                            .transpose()?;
                        Some(Capture {
                            mid,
                            #[cfg(target_os = "linux")]
                            state_before,
                            #[cfg(target_os = "linux")]
                            deferred,
                            conv_in: prefix_rows(&sp.conv_in[gi], m)?,
                            ple_conv_in: sp
                                .ple_conv_in
                                .as_ref()
                                .map(|t| prefix_rows(t, m))
                                .transpose()?,
                        })
                    }
                    (Some(sp), LayerState::Attn { .. }, _) => {
                        let conv_in = if !sp.conv_in.is_empty() {
                            prefix_rows(&sp.conv_in[0], 0)?
                        } else {
                            sp.ctrl.view(0, &[0])?
                        };
                        Some(Capture {
                            mid: None,
                            #[cfg(target_os = "linux")]
                            state_before: None,
                            #[cfg(target_os = "linux")]
                            deferred: None,
                            conv_in,
                            ple_conv_in: sp
                                .ple_conv_in
                                .as_ref()
                                .map(|t| prefix_rows(t, m))
                                .transpose()?,
                        })
                    }
                    _ => None,
                }
            } else {
                None
            };

            if let (Some(w), Some(p), Some(pst)) = (&layer.ple, &ps.ple, &state.ple) {
                if pending_inject {
                    hc_inject_bf16(
                        ctx,
                        pass,
                        &ps.hyper,
                        &ps.branch_out,
                        &ps.hc.inj,
                        h,
                        g,
                    )?;
                    pass.level_barrier(&[&ps.hyper])?;
                    pending_inject = false;
                }
                self.ple_batched(
                    ctx,
                    pass,
                    w,
                    p,
                    &pst.conv_windows[conv_slot],
                    &pst.conv_windows[1 - conv_slot],
                    &ps.hyper,
                    &s.dequant,
                    m,
                    capture.as_ref().and_then(|c| c.ple_conv_in.as_ref()),
                )?;
            }

            let prev = if pending_inject { Some(&ps.branch_out) } else { None };
            self.hc_read_rows_with_inject(
                ctx,
                pass,
                &layer.attn_hc,
                &ps.hyper,
                &ps.hc,
                m,
                &s.dequant,
                prev,
                ps.verify,
            )?;
            if let (Some(df), Some((dst_aux, skip, count))) =
                (&self.dflash2, dflash2_aux)
                && let Some(tap) = df.config.tap_index_at_layer_entry(li)
            {
                pack_aux_bf16(
                    ctx,
                    pass,
                    &ps.hc.mixed,
                    dst_aux,
                    h,
                    df.config.target_layer_ids.len(),
                    tap,
                    skip,
                    count,
                )?;
            }

            if span.last_rows_unread
                && li + 1 == num_layers
                && let (
                    MixerW::Attn(w),
                    LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
                ) = (&layer.mixer, lstate)
            {
                self.attn_batched_caches_only(
                    ctx,
                    pass,
                    w,
                    &s.dequant,
                    ps,
                    k_cache,
                    v_cache,
                    idx_keys,
                    blk_keys,
                    AttnPos::host(pos),
                    cfg.rope_parameters.rope_theta,
                    rope,
                )?;
                return Ok(false);
            }

            let mixer_hc = fuse_mixer_epilogue.then_some(HcInjectTarget {
                hyper: &ps.hyper,
                inj: &ps.hc.inj,
                g,
            });
            let mixer_injected = match (&layer.mixer, lstate) {
                (MixerW::Gdn(w), LayerState::Gdn { state: gs, conv_windows }) => self
                    .gdn_prefill_branch(
                    ctx,
                    pass,
                    w,
                    ps,
                    &s.dequant,
                    gs,
                    conv_windows,
                    conv_slot,
                    capture.as_ref(),
                    mixer_hc,
                )?,
                (
                    MixerW::Attn(w),
                    LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
                ) => self.attn_batched_theta(
                    ctx,
                    pass,
                    w,
                    &s.dequant,
                    ps,
                    k_cache,
                    v_cache,
                    idx_keys,
                    blk_keys,
                    AttnPos::host(pos),
                    cfg.rope_parameters.rope_theta,
                    rope,
                    mixer_hc,
                )?,
                _ => bail!("layer/state kind mismatch at layer {li}"),
            };
            if mixer_injected {
                pass.level_barrier(&[&ps.hyper])?;
                self.hc_read_rows_with_inject(
                    ctx,
                    pass,
                    &layer.mlp_hc,
                    &ps.hyper,
                    &ps.hc,
                    m,
                    &s.dequant,
                    None,
                    ps.verify,
                )?;
            } else {
                pass.level_barrier(&[&ps.branch_out])?;
                self.hc_read_rows_with_inject(
                    ctx,
                    pass,
                    &layer.mlp_hc,
                    &ps.hyper,
                    &ps.hc,
                    m,
                    &s.dequant,
                    Some(&ps.branch_out),
                    ps.verify,
                )?;
            }

            let moe_hc = fuse_epilogue.then_some(HcInjectTarget {
                hyper: &ps.hyper,
                inj: &ps.hc.inj,
                g,
            });
            let moe_injected = prefill_moe(
                ctx,
                pass,
                &moe_dims(cfg),
                &layer.ffn.get(),
                &PrefillMoeIo {
                    x: &ps.hc.mixed,
                    out: &ps.branch_out,
                    stack: &ps.stack,
                    mlp_gate: &ps.mlp_gate,
                    mlp_up: &ps.mlp_up,
                    mlp_act: &ps.mlp_act,
                    dequant: &s.dequant,
                    hc_inject: moe_hc,
                },
                &ps.moe,
            )?;
            let hc_mean_tap = dflash2_aux.and_then(|aux| {
                self.dflash2.as_ref().and_then(|df| {
                    df.config.tap_index_at_layer_exit(li).map(|tap| (df, aux, tap))
                })
            });
            if moe_injected {
                pass.level_barrier(&[&ps.hyper])?;
                if let Some((df, (dst_aux, skip, count), tap)) = hc_mean_tap {
                    pack_aux_hc_mean_bf16(
                        ctx,
                        pass,
                        &ps.hyper,
                        dst_aux,
                        h,
                        g,
                        df.config.target_layer_ids.len(),
                        tap,
                        skip,
                        count,
                    )?;
                    pass.level_barrier(&[dst_aux])?;
                }
                pending_inject = false;
            } else {
                pass.level_barrier(&[&ps.branch_out])?;
                let defer = allow_defer_next
                    && li + 1 < num_layers
                    && self.layers[li + 1].ple.is_none()
                    && hc_mean_tap.is_none();
                if !defer {
                    hc_inject_bf16(
                        ctx,
                        pass,
                        &ps.hyper,
                        &ps.branch_out,
                        &ps.hc.inj,
                        h,
                        g,
                    )?;
                    pass.level_barrier(&[&ps.hyper])?;
                    if let Some((df, (dst_aux, skip, count), tap)) = hc_mean_tap {
                        pack_aux_hc_mean_bf16(
                            ctx,
                            pass,
                            &ps.hyper,
                            dst_aux,
                            h,
                            g,
                            df.config.target_layer_ids.len(),
                            tap,
                            skip,
                            count,
                        )?;
                        pass.level_barrier(&[dst_aux])?;
                    }
                }
                pending_inject = defer;
            }
            Ok(pending_inject)
        };

        if let Some(sidecar) =
            self.loop_sidecar.as_deref().filter(|sc| sc.num_passes > 1)
        {
            let lp = ps.loop_prefill.as_ref().ok_or_else(|| {
                anyhow::anyhow!("loop_prefill scratch missing for looped batch")
            })?;
            let (cs, ce) = (sidecar.config.core_start, sidecar.config.core_end);
            let ratio = cfg.indexer.compress_ratio;
            for (lid, &gdn_i) in gdn_idx_of[..cs].iter().enumerate() {
                pending_inject =
                    run_batch_layer(lid, gdn_i, true, pending_inject, lid + 1 < cs)?;
            }
            copy_words(ctx, pass, &ps.hyper, &lp.anchor_h)?;
            pass.level_barrier(&[&lp.anchor_h, &ps.hyper])?;
            sidecar.snapshot_pre_prefill(ctx, pass, &state.layers, lp)?;

            for (off, &gdn_i) in gdn_idx_of[cs..ce].iter().enumerate() {
                let lid = cs + off;
                pending_inject =
                    run_batch_layer(lid, gdn_i, true, pending_inject, lid + 1 < ce)?;
            }
            sidecar.barrier_core_state(pass, &state.layers, 1 - conv_slot, true)?;
            sidecar.snapshot_p1_prefill(
                ctx,
                pass,
                &state.layers,
                conv_slot,
                pos,
                m,
                ratio,
                lp,
            )?;
            copy_words(ctx, pass, &ps.hyper, &lp.s_prev)?;
            if sidecar.adaptive {
                copy_words(ctx, pass, &ps.hyper, &lp.out_h)?;
                loop_hc_syndrome(ctx, pass, &ps.hyper, &lp.syn1, m, h, g)?;
                pass.level_barrier(&[&lp.s_prev, &lp.out_h, &lp.syn1, &ps.hyper])?;
            } else {
                pass.level_barrier(&[&lp.s_prev, &ps.hyper])?;
            }

            let extra = sidecar.num_passes - 1;
            let work = lp.work_bufs();
            for pass_idx in 0..extra {
                sidecar.restore_pre_prefill(ctx, pass, &state.layers, lp)?;
                sidecar.apply_entry(
                    ctx,
                    pass,
                    pass_idx,
                    &lp.anchor_h,
                    &lp.s_prev,
                    &ps.hyper,
                    &work,
                    m,
                    true,
                )?;
                for lid in cs..ce {
                    if sidecar.has_mixer(lid) {
                        sidecar.apply_mixer(
                            ctx, pass, pass_idx, lid, &ps.hyper, &lp.s_prev, &work, m,
                            true,
                        )?;
                    }
                    let allow_defer = lid + 1 < ce && !sidecar.has_mixer(lid + 1);
                    pending_inject =
                        run_batch_layer(lid, None, false, pending_inject, allow_defer)?;
                }
                sidecar.barrier_core_state(pass, &state.layers, 1 - conv_slot, true)?;
                if sidecar.adaptive {
                    if pass_idx == 0 {
                        copy_words(ctx, pass, &ps.hyper, &lp.s_prev)?;
                        loop_hc_syndrome(ctx, pass, &ps.hyper, &lp.syn2, m, h, g)?;
                        loop_select_rows(
                            ctx,
                            pass,
                            &lp.out_h,
                            &ps.hyper,
                            &lp.syn1,
                            &lp.syn1,
                            m,
                            g * h,
                            sidecar.tau_p1,
                            sidecar.tau_p2,
                            0,
                        )?;
                        pass.level_barrier(&[
                            &lp.s_prev, &lp.syn2, &lp.out_h, &ps.hyper,
                        ])?;
                    } else {
                        loop_select_rows(
                            ctx,
                            pass,
                            &ps.hyper,
                            &lp.out_h,
                            &lp.syn1,
                            &lp.syn2,
                            m,
                            g * h,
                            sidecar.tau_p1,
                            sidecar.tau_p2,
                            1,
                        )?;
                        pass.level_barrier(&[&ps.hyper, &lp.out_h])?;
                    }
                } else if pass_idx + 1 < extra {
                    copy_words(ctx, pass, &ps.hyper, &lp.s_prev)?;
                    pass.level_barrier(&[&lp.s_prev, &ps.hyper])?;
                }
            }
            sidecar.restore_p1_prefill(
                ctx,
                pass,
                &state.layers,
                conv_slot,
                pos,
                m,
                ratio,
                lp,
            )?;

            for (off, &gdn_i) in gdn_idx_of[ce..num_layers].iter().enumerate() {
                let lid = ce + off;
                pending_inject = run_batch_layer(
                    lid,
                    gdn_i,
                    true,
                    pending_inject,
                    lid + 1 < num_layers,
                )?;
            }
        } else {
            for lid in span.layers.clone() {
                pending_inject = run_batch_layer(
                    lid,
                    gdn_idx_of[lid],
                    true,
                    pending_inject,
                    lid + 1 < span.layers.end,
                )?;
            }
        }
        if !span.epilogue {
            return Ok(());
        }

        match mode {
            BatchMode::Prefill { logits, draw, vision, dflash2_tail } => {
                if pending_inject {
                    hc_inject_bf16(
                        ctx,
                        pass,
                        &ps.hyper,
                        &ps.branch_out,
                        &ps.hc.inj,
                        h,
                        g,
                    )?;
                    pass.level_barrier(&[&ps.hyper])?;
                }
                if logits == Logits::Last || draw.is_some() {
                    gather_row_bf16(ctx, pass, &ps.hyper, &s.hyper, m - 1)?;
                    pass.level_barrier(&[&s.hyper])?;
                    self.hc_read_decode_after(ctx, pass, &self.final_mixer, s, false)?;
                    linear_gemv(ctx, pass, &self.lm_head, &s.hc.mixed, &core.logits)?;
                    pass.level_barrier(&[&core.logits])?;
                    if let Some(draw) = draw {
                        let out = core.next_token.view(0, &[1])?;
                        sample_f32(
                            ctx,
                            pass,
                            &core.logits,
                            &core.sampler,
                            draw.params,
                            draw.step,
                            &out,
                        )?;
                        pass.level_barrier(&[&core.next_token])?;
                    }
                }
                if let (Some(mtp), Some(mst)) = (&self.mtp, &state.mtp) {
                    let images = vision.map_or(&[][..], |v| v.images);
                    self.mtp_catch_up(ctx, pass, mtp, mst, pos, s, ps, rope, images)?;
                }
                if dflash2_tail > 0
                    && let (Some(df), Some(dst), Some(dsc)) =
                        (&self.dflash2, &state.dflash2, &s.dflash2)
                {
                    let tail = dflash2_tail.min(df.config.sliding_window).min(m);
                    let aux = span.aux.unwrap_or(&dsc.aux_prefill);
                    pass.level_barrier(&[aux, &s.dequant])?;
                    df.materialize_ctx(
                        ctx,
                        pass,
                        dst,
                        dsc,
                        aux,
                        tail,
                        Arg::Const(tail),
                        pos + m - tail,
                        0,
                        &s.dequant,
                    )?;
                }
            }
            BatchMode::Verify { params, step0 } => {
                let sp = s.spec.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("verify pass without spec scratch")
                })?;
                self.hc_read_rows_with_inject(
                    ctx,
                    pass,
                    &self.final_mixer,
                    &ps.hyper,
                    &ps.hc,
                    m,
                    &s.dequant,
                    None,
                    ps.verify,
                )?;
                let logits_cap = sp.logits.shape()[0];
                // Keep F32 LM-head projections within the skinny/GEMV row cap
                // (<= 16) so wide copy bursts never dequantize the full
                // `[vocab, hidden]` weight matrix into `s.dequant` and `sp.logits`
                // stays bounded to neural verify size.
                let head_chunk = match &self.lm_head {
                    LinearWeights::Affine(_) => {
                        skinny::DENSE_SMALLM_THRESHOLD.min(logits_cap)
                    }
                    LinearWeights::Gguf(g) => {
                        let mut chunk = GEMV_MAX_ROWS.min(logits_cap);
                        for cand in [
                            crate::kernels::qwen_gguf::GEMV_MAX_ROWS_CMAT,
                            GEMV_MAX_ROWS_WIDE,
                        ] {
                            let c = cand.min(logits_cap);
                            if c > chunk
                                && g.parts.iter().all(|p| {
                                    crate::kernels::qwen_gguf::gemv_supports_part(
                                        ctx,
                                        p,
                                        &ps.hc.mixed,
                                        c,
                                    )
                                })
                            {
                                chunk = c;
                                break;
                            }
                        }
                        chunk
                    }
                }
                .max(1);
                if m <= head_chunk
                    || (m <= logits_cap && crate::kernels::sample::samples(params))
                {
                    let logits = prefix_rows(&sp.logits, m)?;
                    project_mat(
                        ctx,
                        pass,
                        &ps.hc.mixed,
                        &self.lm_head,
                        &logits,
                        &s.dequant,
                    )?;
                    pass.level_barrier(&[&logits])?;
                    VerifySampling {
                        logits: &logits,
                        tokens: &ps.ids,
                        draws: &sp.verify_tokens,
                        sampler: &core.sampler,
                        params,
                        step0,
                        rows: m,
                        use_spec: true,
                        barriers: VerifyBarriers::AfterEachLevel,
                    }
                    .encode(ctx, pass, |j| sp.dists.slot(j))?;
                } else {
                    ensure!(
                        !crate::kernels::sample::samples(params),
                        "wide verify chunking ({m} rows) is greedy-only"
                    );
                    for r0 in (0..m).step_by(head_chunk) {
                        let rc = head_chunk.min(m - r0);
                        let x_sl = ps.hc.mixed.view(r0 * h, &[rc, h])?;
                        let logits = prefix_rows(&sp.logits, rc)?;
                        let ids_sl = ps.ids.view(r0, &[rc])?;
                        let draws_sl = sp.verify_tokens.view(r0, &[rc])?;
                        project_mat(
                            ctx,
                            pass,
                            &x_sl,
                            &self.lm_head,
                            &logits,
                            &s.dequant,
                        )?;
                        pass.level_barrier(&[&logits])?;
                        VerifySampling {
                            logits: &logits,
                            tokens: &ids_sl,
                            draws: &draws_sl,
                            sampler: &core.sampler,
                            params,
                            step0: step0 + r0,
                            rows: rc,
                            use_spec: false,
                            barriers: VerifyBarriers::AfterEachLevel,
                        }
                        .encode(ctx, pass, |j| sp.dists.slot(j))?;
                        if r0 + rc < m {
                            pass.level_barrier(&[&sp.logits])?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Projects every row of `ps.hyper` into vocab-sized F32 logits in chunks
    /// of `LOGITS_ALL_CHUNK`, appending them into `out`.
    pub(super) fn project_all_logits(
        &self,
        ctx: &MetalContext,
        s: &Qwen4ExpGraphScratch,
        ps: &PrefillScratch,
        buf: &Tensor,
        out: &mut Vec<f32>,
    ) -> Result<()> {
        let vocab = self.cfg.vocab_size;
        let wide = self.cfg.hc_width();
        let m = ps.m;
        for r0 in (0..m).step_by(LOGITS_ALL_CHUNK) {
            let rc = LOGITS_ALL_CHUNK.min(m - r0);
            let pass = begin_batched(ctx, rc)?;
            pass.set_label("qwen4exp graph logits_all");
            let hyper_sl = ps.hyper.view(r0 * wide, &[rc, wide])?;
            let hc_sl = ps.hc.rows(rc)?;
            let out_sl = buf.view(0, &[rc, vocab])?;
            self.hc_read_rows_with_inject(
                ctx,
                &pass,
                &self.final_mixer,
                &hyper_sl,
                &hc_sl,
                rc,
                &s.dequant,
                None,
                false,
            )?;
            project_mat(ctx, &pass, &hc_sl.mixed, &self.lm_head, &out_sl, &s.dequant)?;
            pass.level_barrier(&[&out_sl])?;
            pass.end()?.commit()?.wait_polled()?;
            out.extend_from_slice(&out_sl.to_f32()?);
        }
        Ok(())
    }

    // --- continuous batching (rows::DeviceGraph) ---------------------------

    /// Encodes a continuous batch over [`rows::Layout`] into an open
    /// [`ComputePass`], writing vocab-sized F32 logits for all `layout.len()`
    /// rows into `batch_scratch.buffers().logits`. Callers with a PLE layer
    /// must stage the batch's n-gram inputs first via
    /// [`Self::stage_batch_inputs`].
    #[allow(dead_code)]
    pub(crate) fn encode_batch_layout<'c>(
        &self,
        ctx: &'c MetalContext,
        bs: &Qwen4ExpGraphBatchScratch,
        layout: rows::Layout<'_, Qwen4ExpGraphState>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let runs: Vec<(&Qwen4ExpGraphState, usize, usize)> =
            layout.runs().map(|r| (r.state, r.offset, r.len)).collect();
        self.encode_batch_runs_parked(ctx, bs, runs, layout.len(), ids, None)
    }

    /// Encodes a continuous batch from extracted `(state, offset, len)` runs.
    /// Callers with a PLE layer must stage the batch's n-gram inputs first via
    /// [`Self::stage_batch_runs`].
    pub(crate) fn encode_batch_runs<'c>(
        &self,
        ctx: &'c MetalContext,
        bs: &Qwen4ExpGraphBatchScratch,
        runs: Vec<(&Qwen4ExpGraphState, usize, usize)>,
        total_len: usize,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        self.encode_batch_runs_parked(ctx, bs, runs, total_len, ids, None)
    }

    /// Encodes a continuous batch from extracted `(state, offset, len)` runs.
    /// When `park` is `Some(value)`, encodes `bs.sync.encode_wait(&pass, value)`
    /// right before the first n-gram gather so the embedding and earlier layers
    /// overlap host n-gram staging, mirroring `src/qwen4exp/batch.rs`.
    pub(crate) fn encode_batch_runs_parked<'c>(
        &self,
        ctx: &'c MetalContext,
        bs: &Qwen4ExpGraphBatchScratch,
        runs: Vec<(&Qwen4ExpGraphState, usize, usize)>,
        total_len: usize,
        ids: &Tensor,
        mut park: Option<u64>,
    ) -> Result<ComputePass<'c>> {
        #[cfg(target_os = "linux")]
        for &(state, _, _) in &runs {
            ensure!(
                state.deferred_gdn.is_none(),
                "deferred GDN state is still pending"
            );
            ensure!(
                state.tree.as_ref().is_none_or(|t| !t.has_deferred()),
                "deferred tree GDN state is still pending"
            );
        }
        let layout = ExecLayout {
            runs: runs
                .into_iter()
                .map(|(state, offset, len)| ExecRun { state, offset, len })
                .collect(),
            total_len,
        };
        let m = layout.len();
        ensure!(m > 0, "empty batch layout");
        let prefill = bs.batch_prefill()?;
        ensure!(
            m <= prefill.m,
            "batch of {m} rows exceeds batch scratch capacity {}",
            prefill.m
        );
        ensure!(
            ids.dtype() == DType::U32 && ids.shape() == [m],
            "batch ids {:?} {:?} do not match {m} rows",
            ids.dtype(),
            ids.shape()
        );
        for run in layout.runs() {
            ensure!(
                run.state.pos + run.len <= run.state.capacity,
                "batch run {}..{} exceeds session capacity {}",
                run.state.pos,
                run.state.pos + run.len,
                run.state.capacity
            );
            ensure!(
                run.state.pos as i64 + run.state.rope_delta >= 0,
                "batch rotary position {} + {} is negative",
                run.state.pos,
                run.state.rope_delta
            );
        }

        let ps = prefill.rows(m)?;
        let cfg = &self.cfg;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let pass = begin_batched(ctx, m)?;
        pass.set_label("qwen4exp graph batch");
        #[cfg(target_os = "linux")]
        pass.set_short();

        ensure!(
            self.embed_paged.is_none(),
            "batched decode over a paged token embedding"
        );
        embed_rows(ctx, &pass, &self.embed_tokens, ids, &ps.x)?;
        pass.level_barrier(&[&ps.x])?;
        hc_broadcast_bf16(ctx, &pass, &ps.x, &ps.hyper, h, g)?;
        pass.level_barrier(&[&ps.hyper])?;

        let dequant = &bs.scratch.dequant;
        for (li, layer) in self.layers.iter().enumerate() {
            if let (Some(w), Some(p)) = (&layer.ple, &ps.ple) {
                if let Some(value) = park.take() {
                    // First use of host-staged data: the n-gram rows. The
                    // embedding and any earlier layers ran while the host read
                    // the previous step's draws and staged them.
                    bs.sync.encode_wait(&pass, value)?;
                }
                let ple = cfg.ple.as_ref().expect("PLE weights without PLE config");
                let wide = cfg.hc_width();
                let eps = cfg.rms_norm_eps;
                self.gather_ngram(ctx, &pass, w, p, m)?;
                rmsnorm_grouped_bf16(
                    ctx,
                    &pass,
                    &ps.hyper,
                    &w.norm_query,
                    &p.query_n,
                    h,
                    g,
                    eps,
                    NORM_WEIGHT_BIAS,
                )?;
                pass.level_barrier(&[&p.emb, &p.query_n])?;
                project_mat(ctx, &pass, &p.emb, &w.key_proj, &p.key, dequant)?;
                project_mat(ctx, &pass, &p.emb, &w.value_proj, &p.value, dequant)?;
                pass.level_barrier(&[&p.key, &p.value])?;
                rmsnorm_grouped_bf16(
                    ctx,
                    &pass,
                    &p.key,
                    &w.norm_key,
                    &p.key_n,
                    h,
                    g,
                    eps,
                    NORM_WEIGHT_BIAS,
                )?;
                pass.level_barrier(&[&p.key_n])?;
                ple::ple_gate_value_bf16(
                    ctx, &pass, &p.key_n, &p.query_n, &p.value, &p.gated, h, g,
                )?;
                pass.level_barrier(&[&p.gated])?;
                rmsnorm_grouped_bf16(
                    ctx,
                    &pass,
                    &p.gated,
                    &w.norm_conv,
                    &p.gated_n,
                    h,
                    g,
                    eps,
                    NORM_WEIGHT_BIAS,
                )?;
                pass.level_barrier(&[&p.gated_n])?;
                for run in layout.runs() {
                    let pst = run
                        .state
                        .ple
                        .as_ref()
                        .context("PLE weights without PLE state")?;
                    for within in 0..run.len {
                        let r = run.offset + within;
                        ple::ple_conv1d_step(
                            ctx,
                            &pass,
                            &pst.conv_windows[run.state.conv_slot],
                            &p.gated_n.view(r * wide, &[wide])?,
                            &w.conv_w,
                            &p.gated.view(r * wide, &[wide])?,
                            &ps.hyper.view(r * wide, &[wide])?,
                            ple.ngram_size,
                        )?;
                        if within + 1 < run.len {
                            pass.level_barrier(&[
                                &ps.hyper,
                                &pst.conv_windows[run.state.conv_slot],
                            ])?;
                        }
                    }
                }
                pass.level_barrier(&[&ps.hyper])?;
            }

            self.hc_read_rows_with_inject(
                ctx,
                &pass,
                &layer.attn_hc,
                &ps.hyper,
                &ps.hc,
                m,
                dequant,
                None,
                false,
            )?;
            let hc_target =
                Some(HcInjectTarget { hyper: &ps.hyper, inj: &ps.hc.inj, g });
            let mixer_injected = match &layer.mixer {
                MixerW::Gdn(w) => self.gdn_batch_rows(
                    ctx, &pass, w, li, &layout, &ps, dequant, hc_target,
                )?,
                MixerW::Attn(w) => self.attn_batch_rows(
                    ctx, &pass, w, li, &layout, &ps, bs, dequant, hc_target,
                )?,
            };
            if mixer_injected {
                pass.level_barrier(&[&ps.hyper])?;
            } else {
                pass.level_barrier(&[&ps.branch_out])?;
                hc_inject_bf16(
                    ctx,
                    &pass,
                    &ps.hyper,
                    &ps.branch_out,
                    &ps.hc.inj,
                    h,
                    g,
                )?;
                pass.level_barrier(&[&ps.hyper])?;
            }

            self.hc_read_rows_with_inject(
                ctx,
                &pass,
                &layer.mlp_hc,
                &ps.hyper,
                &ps.hc,
                m,
                dequant,
                None,
                false,
            )?;
            let moe_injected = prefill_moe(
                ctx,
                &pass,
                &moe_dims(cfg),
                &layer.ffn.get(),
                &PrefillMoeIo {
                    x: &ps.hc.mixed,
                    out: &ps.branch_out,
                    stack: &ps.stack,
                    mlp_gate: &ps.mlp_gate,
                    mlp_up: &ps.mlp_up,
                    mlp_act: &ps.mlp_act,
                    dequant,
                    hc_inject: hc_target,
                },
                &ps.moe,
            )?;
            if moe_injected {
                pass.level_barrier(&[&ps.hyper])?;
            } else {
                pass.level_barrier(&[&ps.branch_out])?;
                hc_inject_bf16(
                    ctx,
                    &pass,
                    &ps.hyper,
                    &ps.branch_out,
                    &ps.hc.inj,
                    h,
                    g,
                )?;
                pass.level_barrier(&[&ps.hyper])?;
            }
        }

        self.hc_read_rows_with_inject(
            ctx,
            &pass,
            &self.final_mixer,
            &ps.hyper,
            &ps.hc,
            m,
            dequant,
            None,
            false,
        )?;
        let logits = bs.core.batch_logits.view(0, &[m, cfg.vocab_size])?;
        project_mat(ctx, &pass, &ps.hc.mixed, &self.lm_head, &logits, dequant)?;
        pass.level_barrier(&[&logits])?;
        if let Some(mtp) = &self.mtp
            && layout.runs().all(|r| r.len == 1 && r.state.pos >= 1)
        {
            self.mtp_rows(ctx, &pass, mtp, &layout, &bs.scratch, &ps, ids)?;
        }
        Ok(pass)
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_rows_cache_writes(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnW,
        rows: &[(&KvCache, &KvCache, &Tensor, &Tensor, usize, i64)],
        theta: f32,
        dequant: &Tensor,
        ps: &PrefillScratch,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let eps = cfg.rms_norm_eps;
        let rot = cfg.rotary_dim();
        let idx = &cfg.indexer;
        let ratio = idx.compress_ratio;
        let (nkv, hd) = (cfg.num_key_value_heads, cfg.head_dim);
        let nh = idx.n_heads;
        let qk_width = (nh + 1) * INDEXER_D;

        project_mat(ctx, pass, &ps.hc.mixed, &w.k_proj, &ps.k_new, dequant)?;
        project_mat(ctx, pass, &ps.hc.mixed, &w.v_proj, &ps.v_new, dequant)?;
        project_mat(ctx, pass, &ps.hc.mixed, &w.indexer.qk_proj, &ps.idx_qk, dequant)?;
        pass.level_barrier(&[&ps.k_new, &ps.v_new, &ps.idx_qk])?;

        let mut scatter_written: Vec<&Tensor> = Vec::with_capacity(rows.len() * 3);
        for (r, &(k_cache, v_cache, idx_keys, _, pos, rope_delta)) in
            rows.iter().enumerate()
        {
            ensure!(
                pos as i64 + rope_delta >= 0,
                "rotary position {pos} + {rope_delta} is negative"
            );
            k_norm_rope_scatter_decode(
                ctx,
                pass,
                &ps.k_new.view(r * nkv * hd, &[nkv, hd])?,
                &w.k_norm,
                k_cache,
                rot,
                pos,
                theta,
                eps,
                rope_delta,
            )?;
            scatter_kv(
                ctx,
                pass,
                v_cache,
                &ps.v_new.view(r * nkv * hd, &[nkv, hd])?,
                pos,
            )?;
            let idx_qk = ps.idx_qk.view(r * qk_width, &[qk_width])?;
            qsa::qsa_scatter_keys(ctx, pass, &idx_qk, idx_keys, nh, pos)?;
            scatter_written.push(&k_cache.values);
            scatter_written.push(&v_cache.values);
            scatter_written.push(idx_keys);
        }
        pass.level_barrier(&scatter_written)?;

        let mut completed_blk_keys: Vec<&Tensor> = Vec::new();
        for &(_, _, idx_keys, blk_keys, pos, rope_delta) in rows {
            let len = pos + 1;
            if len.is_multiple_of(ratio) {
                qsa::qsa_block_keys(
                    ctx,
                    pass,
                    idx_keys,
                    &w.indexer.k_norm,
                    blk_keys,
                    ratio,
                    len / ratio - 1,
                    1,
                    rot,
                    theta,
                    eps,
                    Rope::Delta(rope_delta),
                )?;
                completed_blk_keys.push(blk_keys);
            }
        }
        if !completed_blk_keys.is_empty() {
            pass.level_barrier(&completed_blk_keys)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn mtp_rows(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        mtp: &MtpW,
        layout: &ExecLayout<'_>,
        s: &Qwen4ExpGraphScratch,
        ps: &PrefillScratch,
        ids: &Tensor,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let (h, g, eps) = (cfg.hidden_size, cfg.hc_count, cfg.rms_norm_eps);
        let wide = cfg.hc_width();
        let m = layout.len();
        let hidden_in = ps
            .mtp_hidden_in
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("draft head without prefill scratch"))?;
        let hyper = ps
            .mtp_hyper
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("draft head without scratch"))?;
        ensure!(
            hidden_in.shape() == [m, wide] && hyper.shape() == [m, wide],
            "draft head scratch is not {m} rows wide"
        );
        let msts = layout
            .runs()
            .map(|r| r.state.mtp.as_ref())
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| anyhow::anyhow!("draft head weights without head state"))?;
        for (r, mst) in msts.iter().enumerate() {
            copy_words(ctx, pass, &mst.hidden, &hidden_in.view(r * wide, &[wide])?)?;
        }
        pass.level_barrier(&[hidden_in])?;
        let theta = self.mtp_theta();

        rmsnorm_grouped_bf16(
            ctx,
            pass,
            hidden_in,
            &mtp.norm_hidden,
            &ps.hc.hn,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        embed_rows(ctx, pass, &self.embed_tokens, ids, &ps.x)?;
        pass.level_barrier(&[&ps.hc.hn, &ps.x])?;
        let hn_streams = ps.hc.hn.view(0, &[m * g, h])?;
        let hyper_streams = hyper.view(0, &[m * g, h])?;
        project_mat(
            ctx,
            pass,
            &hn_streams,
            &mtp.fc_hidden,
            &hyper_streams,
            &s.dequant,
        )?;
        rmsnorm_bf16(
            ctx,
            pass,
            &ps.x,
            &mtp.norm_embedding,
            &ps.x,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[hyper, &ps.x])?;
        project_mat(ctx, pass, &ps.x, &mtp.fc_embedding, &ps.branch_out, &s.dequant)?;
        pass.level_barrier(&[&ps.branch_out])?;
        hc_broadcast_bf16(ctx, pass, &ps.branch_out, &ps.hc.up, h, g)?;
        pass.level_barrier(&[&ps.hc.up])?;
        add_bf16(ctx, pass, hyper, &ps.hc.up, hyper)?;
        pass.level_barrier(&[hyper])?;

        let MixerW::Attn(w) = &mtp.layer.mixer else {
            bail!("draft head block is not attention")
        };
        let attn: Vec<(&KvCache, &KvCache, &Tensor, &Tensor, usize, i64)> = layout
            .runs()
            .zip(&msts)
            .map(|(r, mst)| {
                let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } =
                    &mst.layer
                else {
                    bail!("draft head state is not attention")
                };
                Ok((
                    k_cache,
                    v_cache,
                    idx_keys,
                    blk_keys,
                    r.state.pos - 1,
                    r.state.rope_delta,
                ))
            })
            .collect::<Result<_>>()?;
        self.hc_read_rows_with_inject(
            ctx,
            pass,
            &mtp.layer.attn_hc,
            hyper,
            &ps.hc,
            m,
            &s.dequant,
            None,
            false,
        )?;
        self.attn_rows_cache_writes(ctx, pass, w, &attn, theta, &s.dequant, ps)?;

        let mut hidden_written: Vec<&Tensor> = Vec::with_capacity(msts.len());
        for (r, mst) in msts.iter().enumerate() {
            copy_words(ctx, pass, &ps.hyper.view(r * wide, &[wide])?, &mst.hidden)?;
            hidden_written.push(&mst.hidden);
        }
        pass.level_barrier(&hidden_written)
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_batch_rows(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &GdnW,
        layer: usize,
        layout: &ExecLayout<'_>,
        ps: &PrefillScratch,
        dequant: &Tensor,
        hc_inject: Option<HcInjectTarget<'_>>,
    ) -> Result<bool> {
        let cfg = &self.cfg;
        let c = cfg.gdn_conv_channels();
        let heads = cfg.linear_num_value_heads;
        let dim_v = heads * cfg.linear_value_head_dim;
        project_stack_or_slices(
            ctx,
            pass,
            &ps.hc.mixed,
            &w.in_proj,
            &ps.stack,
            [
                (&w.in_proj_qkv, &ps.qkv),
                (&w.in_proj_z, &ps.z),
                (&w.in_proj_a, &ps.a),
                (&w.in_proj_b, &ps.b),
            ],
            dequant,
        )?;
        pass.level_barrier(&[&ps.qkv, &ps.z, &ps.a, &ps.b])?;

        // Collect per-row state/window bindings; runs with multiple tokens
        // execute sequentially on their own state to preserve token order.
        let run_states: Vec<(&Tensor, &Tensor, usize, usize)> = layout
            .runs()
            .map(|run| match &run.state.layers[layer] {
                LayerState::Gdn { state, conv_windows } => {
                    Ok((state, &conv_windows[run.state.conv_slot], run.offset, run.len))
                }
                LayerState::Attn { .. } => {
                    bail!("row {}: layer {layer} state is not recurrent", run.offset)
                }
            })
            .collect::<Result<_>>()?;

        let all_single = run_states.iter().all(|&(_, _, _, len)| len == 1);
        #[cfg(target_os = "linux")]
        let did_fused_step = if all_single
            && let Some((st0, win0, off0, _)) = run_states.first()
        {
            let ok = crate::kernels::gdn::gdn_step_conv_gated_fused(
                ctx,
                pass,
                &ps.qkv.view(*off0 * c, &[c])?,
                win0,
                &w.conv_w,
                &ps.a.view(*off0 * heads, &[heads])?,
                &ps.b.view(*off0 * heads, &[heads])?,
                &w.a_log,
                &w.dt_bias,
                st0,
                &ps.z.view(*off0 * dim_v, &[dim_v])?,
                &w.norm_w,
                &ps.gdn_gated.view(*off0 * dim_v, &[dim_v])?,
                self.gdn_scale,
                cfg.linear_num_key_heads,
                cfg.rms_norm_eps,
                self.gdn_gate,
            )?;
            if ok {
                for &(st, win, off, _) in run_states.iter().skip(1) {
                    let row_ok = crate::kernels::gdn::gdn_step_conv_gated_fused(
                        ctx,
                        pass,
                        &ps.qkv.view(off * c, &[c])?,
                        win,
                        &w.conv_w,
                        &ps.a.view(off * heads, &[heads])?,
                        &ps.b.view(off * heads, &[heads])?,
                        &w.a_log,
                        &w.dt_bias,
                        st,
                        &ps.z.view(off * dim_v, &[dim_v])?,
                        &w.norm_w,
                        &ps.gdn_gated.view(off * dim_v, &[dim_v])?,
                        self.gdn_scale,
                        cfg.linear_num_key_heads,
                        cfg.rms_norm_eps,
                        self.gdn_gate,
                    )?;
                    ensure!(row_ok, "gdn_step_conv_gated_fused disagreed on row {off}");
                }
            }
            ok
        } else {
            false
        };
        #[cfg(not(target_os = "linux"))]
        let did_fused_step = false;

        if !did_fused_step {
            let max_within =
                run_states.iter().map(|&(_, _, _, l)| l).max().unwrap_or(0);
            for within in 0..max_within {
                for &(st, win, off, len) in &run_states {
                    if within >= len {
                        continue;
                    }
                    let r = off + within;
                    conv1d_step(
                        ctx,
                        pass,
                        win,
                        &ps.qkv.view(r * c, &[c])?,
                        &w.conv_w,
                        &ps.qkv_conv.view(r * c, &[c])?,
                    )?;
                    if !all_single {
                        pass.level_barrier(&[&ps.qkv_conv, win])?;
                        gdn_step_gated_fused(
                            ctx,
                            pass,
                            &ps.qkv_conv.view(r * c, &[c])?,
                            &ps.a.view(r * heads, &[heads])?,
                            &ps.b.view(r * heads, &[heads])?,
                            &w.a_log,
                            &w.dt_bias,
                            st,
                            &ps.z.view(r * dim_v, &[dim_v])?,
                            &w.norm_w,
                            &ps.gdn_gated.view(r * dim_v, &[dim_v])?,
                            self.gdn_scale,
                            cfg.linear_num_key_heads,
                            cfg.rms_norm_eps,
                            self.gdn_gate,
                        )?;
                        pass.level_barrier(&[&ps.gdn_gated, st])?;
                    }
                }
                if all_single {
                    pass.level_barrier(&[&ps.qkv_conv])?;
                    for &(st, _, off, _) in &run_states {
                        gdn_step_gated_fused(
                            ctx,
                            pass,
                            &ps.qkv_conv.view(off * c, &[c])?,
                            &ps.a.view(off * heads, &[heads])?,
                            &ps.b.view(off * heads, &[heads])?,
                            &w.a_log,
                            &w.dt_bias,
                            st,
                            &ps.z.view(off * dim_v, &[dim_v])?,
                            &w.norm_w,
                            &ps.gdn_gated.view(off * dim_v, &[dim_v])?,
                            self.gdn_scale,
                            cfg.linear_num_key_heads,
                            cfg.rms_norm_eps,
                            self.gdn_gate,
                        )?;
                    }
                }
            }
        }
        pass.level_barrier(&[&ps.gdn_gated])?;
        self.project_branch_out(
            ctx,
            pass,
            &ps.gdn_gated,
            &w.out_proj,
            &ps.branch_out,
            Some(dequant),
            layout.len(),
            hc_inject,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_batch_rows(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnW,
        layer: usize,
        layout: &ExecLayout<'_>,
        ps: &PrefillScratch,
        bs: &Qwen4ExpGraphBatchScratch,
        dequant: &Tensor,
        hc_inject: Option<HcInjectTarget<'_>>,
    ) -> Result<bool> {
        let cfg = &self.cfg;
        let eps = cfg.rms_norm_eps;
        let rot = cfg.rotary_dim();
        let theta = cfg.rope_parameters.rope_theta;
        let idx = &cfg.indexer;
        let ratio = idx.compress_ratio;
        let (nq, nkv, hd) =
            (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let nh = idx.n_heads;
        let qk_width = (nh + 1) * INDEXER_D;

        let mut attn_rows: Vec<(&KvCache, &KvCache, &Tensor, &Tensor, usize, i64)> =
            Vec::with_capacity(layout.len());
        for run in layout.runs() {
            let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } =
                &run.state.layers[layer]
            else {
                bail!("attention row over a recurrent layer's state at layer {layer}");
            };
            for within in 0..run.len {
                attn_rows.push((
                    k_cache,
                    v_cache,
                    idx_keys,
                    blk_keys,
                    run.state.pos + within,
                    run.state.rope_delta,
                ));
            }
        }
        ensure!(
            attn_rows.len() <= bs.row_attn.len(),
            "more attention rows ({}) than batch scratch ({})",
            attn_rows.len(),
            bs.row_attn.len()
        );

        let grouped = gguf_project_sets(
            ctx,
            pass,
            &ps.hc.mixed,
            &[
                (&w.q_proj, &ps.qg),
                (&w.k_proj, &ps.k_new),
                (&w.v_proj, &ps.v_new),
                (&w.indexer.qk_proj, &ps.idx_qk),
            ],
        )?;
        if !grouped {
            project_stack_or_slices(
                ctx,
                pass,
                &ps.hc.mixed,
                &w.qkv_proj,
                &ps.stack,
                [(&w.q_proj, &ps.qg), (&w.k_proj, &ps.k_new), (&w.v_proj, &ps.v_new)],
                dequant,
            )?;
            project_mat(
                ctx,
                pass,
                &ps.hc.mixed,
                &w.indexer.qk_proj,
                &ps.idx_qk,
                dequant,
            )?;
        }
        pass.level_barrier(&[&ps.qg, &ps.k_new, &ps.v_new, &ps.idx_qk])?;

        let q = |r: usize| ps.q.view(r * nq * hd, &[nq, hd]);
        let idx_q = |r: usize| ps.idx_q.view(r * nh * INDEXER_D, &[nh, INDEXER_D]);
        let idx_qk = |r: usize| ps.idx_qk.view(r * qk_width, &[qk_width]);
        let attn_o = |r: usize| ps.attn_o.view(r * nq * hd, &[nq, hd]);

        let mut prep_written: Vec<&Tensor> =
            Vec::with_capacity(3 + attn_rows.len() * 3);
        prep_written.extend_from_slice(&[&ps.q, &ps.gate, &ps.idx_q]);
        for (r, &(k_cache, v_cache, idx_keys, _, pos, rope_delta)) in
            attn_rows.iter().enumerate()
        {
            let qg_r = ps.qg.view(r * nq * 2 * hd, &[nq, 2 * hd])?;
            let q_r = q(r)?;
            let gate_r = ps.gate.view(r * nq * hd, &[nq, hd])?;
            let k_r = ps.k_new.view(r * nkv * hd, &[nkv, hd])?;
            let v_r = ps.v_new.view(r * nkv * hd, &[nkv, hd])?;
            let idx_qk_r = idx_qk(r)?;
            let idx_q_r = idx_q(r)?;
            #[cfg(target_os = "linux")]
            let did_fused_prep = crate::kernels::attention::attn_qkv_qsa_prep_q8(
                ctx,
                pass,
                &qg_r,
                &w.q_norm,
                &q_r,
                &gate_r,
                &k_r,
                &w.k_norm,
                k_cache,
                &v_r,
                v_cache,
                &idx_qk_r,
                &w.indexer.q_norm,
                &idx_q_r,
                idx_keys,
                nq,
                nh,
                rot,
                pos,
                1,
                theta,
                eps,
                rope_delta,
            )?;
            #[cfg(not(target_os = "linux"))]
            let did_fused_prep = false;
            if !did_fused_prep {
                q_norm_rope_split_decode(
                    ctx, pass, &qg_r, &w.q_norm, &q_r, &gate_r, rot, pos, theta, eps,
                    rope_delta,
                )?;
                k_norm_rope_scatter_decode(
                    ctx, pass, &k_r, &w.k_norm, k_cache, rot, pos, theta, eps,
                    rope_delta,
                )?;
                scatter_kv(ctx, pass, v_cache, &v_r, pos)?;
                qsa::qsa_prep_q(
                    ctx,
                    pass,
                    &idx_qk_r,
                    &w.indexer.q_norm,
                    &idx_q_r,
                    nh,
                    rot,
                    pos,
                    theta,
                    eps,
                    Rope::Delta(rope_delta),
                )?;
                qsa::qsa_scatter_keys(ctx, pass, &idx_qk_r, idx_keys, nh, pos)?;
            }
            prep_written.push(&k_cache.values);
            prep_written.push(&v_cache.values);
            prep_written.push(idx_keys);
        }
        pass.level_barrier(&prep_written)?;

        let mut completed_blk_keys: Vec<&Tensor> = Vec::new();
        for &(_, _, idx_keys, blk_keys, pos, rope_delta) in &attn_rows {
            let len = pos + 1;
            if len.is_multiple_of(ratio) {
                qsa::qsa_block_keys(
                    ctx,
                    pass,
                    idx_keys,
                    &w.indexer.k_norm,
                    blk_keys,
                    ratio,
                    len / ratio - 1,
                    1,
                    rot,
                    theta,
                    eps,
                    Rope::Delta(rope_delta),
                )?;
                completed_blk_keys.push(blk_keys);
            }
        }
        if !completed_blk_keys.is_empty() {
            pass.level_barrier(&completed_blk_keys)?;
        }

        let is_sparse = |row: &(&KvCache, &KvCache, &Tensor, &Tensor, usize, i64)| {
            row.4 + 1 > idx.dense_limit()
        };
        let mut sparse_scores: Vec<&Tensor> = Vec::new();
        for (r, &(k_cache, v_cache, _, blk_keys, pos, _)) in
            attn_rows.iter().enumerate()
        {
            let rs = &bs.row_attn[r];
            if pos + 1 > idx.dense_limit() {
                qsa::qsa_scores(
                    ctx,
                    pass,
                    &idx_q(r)?,
                    blk_keys,
                    &rs.qsa.scores,
                    nh,
                    qsa::visible_blocks(pos, ratio),
                    pos,
                    ratio,
                )?;
                sparse_scores.push(&rs.qsa.scores);
            } else {
                sdpa_decode(
                    ctx,
                    pass,
                    &q(r)?,
                    k_cache,
                    v_cache,
                    &attn_o(r)?,
                    pos + 1,
                    self.attn_scale,
                    Some((&rs.sdpa_partials, &rs.sdpa_stats)),
                )?;
            }
        }
        if !sparse_scores.is_empty() {
            pass.level_barrier(&sparse_scores)?;
            let mut sparse_sel: Vec<&Tensor> =
                Vec::with_capacity(sparse_scores.len() * 2);
            for (r, row) in
                attn_rows.iter().enumerate().filter(|(_, row)| is_sparse(row))
            {
                let rs = &bs.row_attn[r];
                let pos = row.4;
                qsa::qsa_select_blocks(
                    ctx,
                    pass,
                    &rs.qsa.scores,
                    &rs.qsa.sel,
                    &rs.qsa.n_sel,
                    1,
                    qsa::visible_blocks(pos, ratio),
                    pos,
                    ratio,
                    idx.block_topk(),
                )?;
                sparse_sel.push(&rs.qsa.sel);
                sparse_sel.push(&rs.qsa.n_sel);
            }
            pass.level_barrier(&sparse_sel)?;
            for (r, &(k_cache, v_cache, _, _, pos, _)) in
                attn_rows.iter().enumerate().filter(|(_, row)| is_sparse(row))
            {
                let rs = &bs.row_attn[r];
                qsa::qsa_attention(
                    ctx,
                    pass,
                    &q(r)?,
                    k_cache,
                    v_cache,
                    &rs.qsa.sel,
                    &rs.qsa.n_sel,
                    &attn_o(r)?,
                    &rs.qsa.split_scratch(),
                    1,
                    idx.block_topk(),
                    ratio,
                    pos,
                    self.attn_scale,
                )?;
            }
        }
        pass.level_barrier(&[&ps.attn_o])?;
        sigmoid_mul_bf16(ctx, pass, &ps.gate, &ps.attn_o, &ps.attn_gated)?;
        pass.level_barrier(&[&ps.attn_gated])?;
        self.project_branch_out(
            ctx,
            pass,
            &ps.attn_gated,
            &w.o_proj,
            &ps.branch_out,
            Some(dequant),
            attn_rows.len(),
            hc_inject,
        )
    }
}
