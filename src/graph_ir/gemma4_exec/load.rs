//! Shared Gemma 4 loading decisions. Both formats resolve the same graph
//! layer names and fit the assistant, ANE prefill and session to one budget.

use super::*;
use crate::embeddinggemma2::mmproj::find_mmproj_beside;
use crate::engine::{LoadOptions, VisionMode};
use crate::gemma4::config::ARCH as GEMMA4_ARCH;
use crate::graph_ir::fit::fit_with_ane_fallback;
use crate::graph_ir::spec::{GraphOp, expand_layer_template};

mod gguf;
mod mlx;

/// Tensor names resolved from one layer's [`ModelGraphSpec`] template (falling
/// back to canonical `blk.{il}.*` names for Gemma-specific optional or MoE/PLE
/// tensors that base `GraphOp` variants do not represent).
struct LayerNames {
    attn_norm: String,
    q: String,
    k: String,
    v: String,
    o: String,
    q_norm: String,
    k_norm: String,
    post_attn_norm: String,
    ffn_norm: String,
    gate: String,
    up: String,
    down: String,
    post_ffw_norm: String,
    router: String,
    router_scale: String,
    post_ffw_norm_1: String,
    pre_ffw_norm_2: String,
    gate_up_exps: String,
    down_exps: String,
    down_scale: String,
    post_ffw_norm_2: String,
    ple_inp_gate: String,
    ple_proj: String,
    ple_post_norm: String,
    out_scale: String,
    rope_freqs: Option<String>,
    rope_base_override: Option<f32>,
    kv_source_override: Option<usize>,
}

/// Extracts expanded tensor names and KV-sharing metadata for layer `il` from
/// `spec`.
fn extract_layer_names(spec: &ModelGraphSpec, il: usize) -> Result<LayerNames> {
    let tpl_name = spec
        .layer_schedule
        .get(il)
        .with_context(|| format!("spec.layer_schedule missing entry for layer {il}"))?;
    let ops = spec.layer_templates.get(tpl_name).with_context(|| {
        format!("spec.layer_templates missing template {tpl_name:?} for layer {il}")
    })?;
    let d = |suffix: &str| format!("blk.{il}.{suffix}");
    let mut names = LayerNames {
        attn_norm: d("attn_norm.weight"),
        q: d("attn_q.weight"),
        k: d("attn_k.weight"),
        v: d("attn_v.weight"),
        o: d("attn_output.weight"),
        q_norm: d("attn_q_norm.weight"),
        k_norm: d("attn_k_norm.weight"),
        post_attn_norm: d("post_attention_norm.weight"),
        ffn_norm: d("ffn_norm.weight"),
        gate: d("ffn_gate.weight"),
        up: d("ffn_up.weight"),
        down: d("ffn_down.weight"),
        post_ffw_norm: d("post_ffw_norm.weight"),
        router: d("ffn_gate_inp.weight"),
        router_scale: d("ffn_gate_inp.scale"),
        post_ffw_norm_1: d("post_ffw_norm_1.weight"),
        pre_ffw_norm_2: d("pre_ffw_norm_2.weight"),
        gate_up_exps: d("ffn_gate_up_exps.weight"),
        down_exps: d("ffn_down_exps.weight"),
        down_scale: d("ffn_down_exps.scale"),
        post_ffw_norm_2: d("post_ffw_norm_2.weight"),
        ple_inp_gate: d("inp_gate.weight"),
        ple_proj: d("proj.weight"),
        ple_post_norm: d("post_norm.weight"),
        out_scale: d("layer_output_scale.weight"),
        rope_freqs: None,
        rope_base_override: None,
        kv_source_override: None,
    };

    let exp = |s: &str| expand_layer_template(s, il);
    let mut seen_attn = false;
    for op in ops {
        match op {
            GraphOp::RmsNorm { input, output, weight, .. } => {
                let w = exp(weight);
                match output.as_str() {
                    "h" if input == "x" && !seen_attn => names.attn_norm = w,
                    "h" if input == "x" => names.ffn_norm = w,
                    "o" => names.post_attn_norm = w,
                    "m1" => names.post_ffw_norm_1 = w,
                    "n2" => names.pre_ffw_norm_2 = w,
                    "m2" => names.post_ffw_norm_2 = w,
                    "ffn_out" => names.post_ffw_norm = w,
                    _ => {}
                }
            }
            GraphOp::Linear { input, output, weight, .. } => {
                let w = exp(weight);
                match output.as_str() {
                    "q" => names.q = w,
                    "k" => names.k = w,
                    "v" => names.v = w,
                    "o" => names.o = w,
                    "gate" => names.gate = w,
                    "up" => names.up = w,
                    "m1" | "ffn_out" => names.down = w,
                    _ if input == "attn" => names.o = w,
                    _ if input == "act" => names.down = w,
                    _ => {}
                }
            }
            GraphOp::QkNorm { q_weight, k_weight, .. } => {
                if !q_weight.is_empty() {
                    names.q_norm = exp(q_weight);
                }
                if !k_weight.is_empty() {
                    names.k_norm = exp(k_weight);
                }
            }
            GraphOp::Rope { theta, freqs_weight, .. } => {
                names.rope_base_override = *theta;
                if let Some(fw) = freqs_weight {
                    names.rope_freqs = Some(exp(fw));
                }
            }
            GraphOp::GqaAttention { kv_source_layer, .. } => {
                seen_attn = true;
                names.kv_source_override = *kv_source_layer;
            }
            GraphOp::MoeBlock {
                router_weight,
                gate_up_weight,
                down_weight,
                router_scale_weight,
                expert_scale_weight,
                ..
            } => {
                if !router_weight.is_empty() {
                    names.router = exp(router_weight);
                }
                if let Some(gu) = gate_up_weight {
                    names.gate_up_exps = exp(gu);
                }
                if !down_weight.is_empty() {
                    names.down_exps = exp(down_weight);
                }
                if let Some(rs) = router_scale_weight {
                    names.router_scale = exp(rs);
                }
                if let Some(es) = expert_scale_weight {
                    names.down_scale = exp(es);
                }
            }
            GraphOp::Scale { weight: Some(w), .. } => {
                names.out_scale = exp(w);
            }
            _ => {}
        }
    }
    Ok(names)
}

impl Gemma4GraphExec {
    fn load_mmproj_if_enabled(
        ctx: &MetalContext,
        path: &Path,
        hidden: usize,
        options: &LoadOptions,
    ) -> Result<(MultimodalTower, Option<std::path::PathBuf>)> {
        if options.vision == VisionMode::Off {
            return Ok((MultimodalTower::None, None));
        }
        let mp = match options.mmproj.as_deref() {
            Some(p) => Some(p.to_path_buf()),
            None => find_mmproj_beside(path, hidden)?,
        };
        let Some(mp_path) = mp else {
            return Ok((MultimodalTower::None, None));
        };
        let mm = MmProj::load(ctx, &mp_path, hidden)
            .with_context(|| format!("loading mmproj {}", mp_path.display()))?;
        mm.prewarm(ctx)?;
        Ok((MultimodalTower::Gemma4 { mmproj: Box::new(mm) }, Some(mp_path)))
    }

    fn load_optional_draft(
        ctx: &MetalContext,
        path: &Path,
        cfg: &Config,
        kv_source: &[usize],
        options: &LoadOptions,
        effective_limit: Option<u64>,
        streaming: bool,
    ) -> Result<(Option<Gemma4GraphDraft>, usize, usize, f32)> {
        let draft_path = if let Some(dp) = options.dflash2.as_deref() {
            Some(dp.to_path_buf())
        } else if options.mtp_drafts > 0 {
            draft::find_beside(path, cfg.hidden)?
        } else {
            None
        };
        let Some(dp) = draft_path else {
            if options.mtp_drafts > 0 {
                eprintln!(
                    "draft model: none beside {} (a gemma4-assistant GGUF); no speculative decoding",
                    path.display()
                );
            }
            return Ok((None, 0, MAX_ROWS, 0.0));
        };
        let wide_ok = !streaming
            && crate::engine::calibration::wide_verify_ok(
                effective_limit,
                ctx.recommended_working_set() as u64,
            );
        let (draft_cap, verify_rows) = draft_caps(wide_ok);
        let cap_drafts = if options.mtp_drafts > 0 {
            options.mtp_drafts.min(draft_cap)
        } else {
            draft_cap
        };
        let verify_max_drafts = verify_rows - 1;
        let d = Gemma4GraphDraft::load_with_capacity(
            ctx,
            &dp,
            cfg,
            kv_source,
            cap_drafts,
            verify_max_drafts,
        )?;
        eprintln!("draft model: {} ({:.2} GB)", dp.display(), d.bytes() as f64 / 1e9);
        Ok((Some(d), cap_drafts, verify_rows, DRAFT_MIN_PROB))
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn maybe_load_ane(
        ctx: &MetalContext,
        cfg: &Config,
        layers: &[LayerW],
        memory_limit: Option<u64>,
        checkpoints: usize,
        swa_ring_slots: usize,
        verify_max_rows: usize,
        stream_min_slab: Option<u64>,
    ) -> Option<Gemma4AnePrefill> {
        let max_ane_bytes = memory_limit.map(|limit| {
            let used = ctx.current_allocated() as u64;
            let min_session = session_peak_with_ring(
                cfg,
                (4096 + verify_max_rows).min(MAX_SEQ),
                checkpoints,
                swa_ring_slots,
            )
            .saturating_add(4096u64.saturating_mul(partial_bytes_per_token(cfg)));
            let min_scratch = (384u64 << 20).saturating_add(PASS_ARENAS as u64);
            let min_slab = stream_min_slab.unwrap_or(0);
            let spare = limit.saturating_sub(
                used.saturating_add(min_scratch)
                    .saturating_add(min_session)
                    .saturating_add(min_slab),
            );
            if stream_min_slab.is_some() {
                // Streaming experts with explicit ANE or high residency:
                // cap ANE at 1/3 of spare headroom (up to 1.5 GiB).
                (spare / 3).min(1536 << 20)
            } else {
                (spare / 2).min(2560 << 20)
            }
        });
        let layer_refs: Vec<Gemma4AneLayerWeights<'_>> = layers
            .iter()
            .map(|l| Gemma4AneLayerWeights {
                q: &l.q,
                k: l.k.as_ref(),
                v: l.v.as_ref(),
                o: &l.o,
                gate: &l.gate,
                up: &l.up,
                down: &l.down,
            })
            .collect();
        match Gemma4AnePrefill::maybe_load_from(ctx, cfg, &layer_refs, max_ane_bytes) {
            Ok(a) => a,
            Err(e) => {
                eprintln!(
                    "gemma4 ane: initialization failed ({e:#}); falling back to GPU prefill"
                );
                None
            }
        }
    }

    fn fit_memory_limit(
        model: &mut Self,
        ctx: &MetalContext,
        limit: u64,
        checkpoints: usize,
        label: &str,
    ) -> Result<(usize, u64, usize)> {
        let before = ctx.current_allocated();
        let resident = (before + PASS_ARENAS + model.ane_non_vulkan_bytes()) as u64;
        let shortest = PREFILL_CHUNK / 4;
        let fit = PROMPT_RUN_POLICY
            .select([PREFILL_CHUNK, PREFILL_CHUNK / 2, shortest], |rows| {
                model.prefill_rows = rows;
                let scratch = plan::scratch_bytes(ctx, before, || {
                    model.new_batch_scratch(ctx, 1)
                })?;
                let allocated = resident + scratch;
                match model.fit_context(limit, allocated, checkpoints) {
                    Ok(context) => Ok(Some((allocated, context))),
                    Err(e) if rows == shortest => Err(e),
                    Err(_) => Ok(None),
                }
            })?
            .context("no Gemma prompt width fits")?;
        // Restore the selected width's session reserve after probing narrower runs.
        model.prefill_rows = fit.rows;
        let context = model.fit_context(limit, fit.allocated, checkpoints)?;
        let ane = model.ane_non_vulkan_bytes();
        let ane_note = if ane > 0 {
            format!(" (including {:.2} GB ANE outside Vulkan)", ane as f64 / 1e9)
        } else {
            String::new()
        };
        eprintln!(
            "{label}: --memory-limit-gb {:.1} ({:.1} GB) leaves {:.2} GB after {:.1} GB of weights and \
             scratch{ane_note}: contexts of up to {context} tokens (one session of at most {:.2} GB with \
             {checkpoints} snapshots), prompt runs of {} rows; --max-seq is capped there",
            limit as f64 / (1u64 << 30) as f64,
            limit as f64 / 1e9,
            limit.saturating_sub(fit.allocated) as f64 / 1e9,
            fit.allocated as f64 / 1e9,
            model.session_peak(capacity_cap(context), checkpoints) as f64 / 1e9,
            fit.rows,
        );
        Ok((fit.rows, fit.allocated, context))
    }
}
