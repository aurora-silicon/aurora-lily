//! Bind the text graph to the server, benchmark, and parity probe.

use super::cache::{PER_TOKEN, State};
use super::graph::{Scratch, SessionSampler};
use super::*;
use crate::engine::{
    BatchRow, RowsInFlight, RowsStepTiming, VerifyBlock, prefill, rows,
};
use crate::engine::{
    CountsSlot, DecodeStateApi, Draw, LanguageModel, LoadOptions, MemoryPolicy,
    ModelState, Prefill, Scheduling, ScratchApi, VisionMode, VisionTower, scheduling,
};
use crate::experts::expert_cache::plan;
use crate::gguf::Mapped;
use crate::kernels::sample::{SamplerScratch, sample_f32};
use crate::metal::{EncodedPass, MetalContext};
use anyhow::Context as _;
use std::path::Path;

/// Fits Glimmer's context length and session reserve under `limit`,
/// accounting for both Vulkan allocations (`vulkan_bytes`) and non-Vulkan
/// ANE kernel allocations (`extra_resident_bytes`).
pub(super) fn fit_context_for_limit(
    limit: u64,
    vulkan_bytes: usize,
    extra_resident_bytes: usize,
    scratch: u64,
    base_session: u64,
) -> Result<(usize, u64)> {
    let fixed = (vulkan_bytes as u64)
        .saturating_add(extra_resident_bytes as u64)
        .saturating_add(scratch)
        .saturating_add(base_session);
    // Grow one global K/V pair at a time. Reserve its old allocation
    // until the copy finishes as well as the verifier's lookahead.
    let peak = (PER_TOKEN + 4 * KV) as u64;
    let capacity = (limit.saturating_sub(fixed) / peak) as usize;
    let context = capacity.saturating_sub(VERIFY).min(CONTEXT);
    ensure!(
        context >= 512,
        "Glimmer weights, scratch and one session exceed the memory limit"
    );
    let reserve = base_session + (context + VERIFY).min(CONTEXT) as u64 * peak;
    Ok((context, reserve))
}

/// Per-layer projection groups matching `graph.rs`'s `project()` calls.
const LAYER_PROJECTION_GROUPS: [&[&str]; 4] = [
    &["attn_q", "attn_k", "attn_v", "attn_gate"],
    &["attn_output"],
    &["ffn_gate", "ffn_up"],
    &["ffn_down"],
];

/// Selects projection weights to repack at load time and computes the net
/// steady-state byte increase (`repacked_bytes - raw_bytes`) over the raw GGUF.
///
/// `Q4_K` repacking is gated per projection group: a group is repacked only if
/// every member is an eligible `Q4_K` tensor (same `cols`, `cols >= 256`,
/// `cols % 256 == 0`, fits signed 32-bit `uvec2` indices). Mixed-quant groups
/// (e.g. `Q4_K_M` where `attn_v` is `Q6_K`) are left raw so prefill never
/// falls through `can_use_i8_q4_k_repacked` into `glm53::gemm` with a
/// partially-repacked group.
pub(super) fn select_repack_tensors(
    lookup: impl Fn(&str) -> Option<(GgmlType, usize, usize, u64)>,
    layers: usize,
    repack_q8: bool,
    repack_q4k: bool,
) -> (std::collections::HashSet<String>, u64) {
    let mut repack_names = std::collections::HashSet::new();
    let mut extra_bytes: u64 = 0;
    let mut consider_group = |names: &[String]| {
        if repack_q4k {
            let mut group_cols: Option<usize> = None;
            let mut entries = Vec::with_capacity(names.len());
            let mut all_q4k = !names.is_empty();
            for name in names {
                let Some((ty, rows, cols, raw_bytes)) = lookup(name) else {
                    all_q4k = false;
                    break;
                };
                if ty != GgmlType::Q4K
                    || cols < 256
                    || !cols.is_multiple_of(256)
                    || group_cols.is_some_and(|c| c != cols)
                    || !crate::kernels::linear::repacked_q4_k_fits_i32(rows, cols)
                {
                    all_q4k = false;
                    break;
                }
                let Ok(rep_bytes) =
                    crate::kernels::glm53::repack_q4_k_nax_tile_bytes(cols, rows)
                else {
                    all_q4k = false;
                    break;
                };
                group_cols = Some(cols);
                entries.push((name, rep_bytes as u64, raw_bytes));
            }
            if all_q4k {
                for (name, rep_bytes, raw_bytes) in entries {
                    repack_names.insert(name.clone());
                    extra_bytes =
                        extra_bytes.saturating_add(rep_bytes.saturating_sub(raw_bytes));
                }
                return;
            }
        }
        if repack_q8 {
            for name in names {
                let Some((ty, rows, cols, raw_bytes)) = lookup(name) else {
                    continue;
                };
                if ty == GgmlType::Q8_0
                    && cols >= 32
                    && cols.is_multiple_of(32)
                    && let Ok(rep_bytes) =
                        crate::kernels::glm53::repack_q8_0_nax_tile_bytes(cols, rows)
                {
                    repack_names.insert(name.clone());
                    extra_bytes = extra_bytes
                        .saturating_add((rep_bytes as u64).saturating_sub(raw_bytes));
                }
            }
        }
    };
    for i in 0..layers {
        for group in LAYER_PROJECTION_GROUPS {
            let names: Vec<String> =
                group.iter().map(|w| format!("blk.{i}.{w}.weight")).collect();
            consider_group(&names);
        }
    }
    consider_group(&["output.weight".to_owned()]);
    (repack_names, extra_bytes)
}

impl Glimmer {
    /// Kernel-side ANE memory held outside Vulkan's `current_allocated()`.
    pub fn ane_non_vulkan_bytes(&self) -> usize {
        self.vision.as_ref().map_or(0, vision::GlimmerVision::ane_non_vulkan_bytes)
    }
}

impl ModelState for Glimmer {
    type State = State;
    type Scratch = Scratch;
}

impl LanguageModel for Glimmer {
    const MODEL_ID: &'static str = "muse-glimmer-1.5-30b";

    fn gguf_stop_ids(g: &crate::gguf::Gguf) -> Result<Option<Vec<u32>>> {
        validate(g)?;
        Ok(Some(STOPS.to_vec()))
    }

    const KERNEL_CONTEXT: usize = CONTEXT;

    fn load(ctx: &MetalContext, path: &Path, opts: &LoadOptions) -> Result<Self> {
        crate::instance::acquire()?;
        ensure!(
            opts.mmproj.is_none() || opts.vision != VisionMode::Off,
            "--mmproj cannot be combined with --vision off"
        );
        let g = Gguf::open(path)?;
        validate(&g)?;
        let (repack_names, repack_extra_bytes) = if cfg!(target_os = "linux")
            && ctx.matrix_units()
        {
            let repack_q8 = crate::kernels::glm53::repack_q8_enabled(opts.repack_q8);
            let repack_q4k = crate::kernels::glm53::repack_q4k_enabled(opts.repack_q4k)
                && crate::kernels::projection::projection_i8_available(ctx);
            if repack_q8 || repack_q4k {
                select_repack_tensors(
                    |name| {
                        g.require(name)
                            .ok()
                            .map(|t| (t.ty, t.rows(), t.row_len(), t.bytes))
                    },
                    LAYERS,
                    repack_q8,
                    repack_q4k,
                )
            } else {
                (std::collections::HashSet::new(), 0)
            }
        } else {
            (std::collections::HashSet::new(), 0)
        };
        let (mmproj_path, limit) = plan_memory(path, opts, |mmproj| {
            plan::memory_limit_with_extra(
                ctx,
                path,
                opts.memory_limit,
                mmproj,
                repack_extra_bytes,
            )
        })?;
        let mmproj_len = mmproj_path
            .as_ref()
            .and_then(|p| std::fs::metadata(p).ok().map(|m| m.len()))
            .unwrap_or(0);
        ensure!(
            limit.is_none_or(|n| n >= g.file_len + mmproj_len + repack_extra_bytes),
            "Glimmer weights alone exceed memory limit"
        );
        let mapped = if repack_names.is_empty() {
            Mapped::map(ctx, &g)?
        } else {
            Mapped::map_only(ctx, &g, |t| !repack_names.contains(t.name.as_str()))?
        };
        let mut repacked: std::collections::HashMap<String, QWeight> =
            std::collections::HashMap::with_capacity(repack_names.len());
        if !repack_names.is_empty() {
            let t0 = std::time::Instant::now();
            let mut total_bytes: u64 = 0;
            // Repack in 4-layer chunks (~2 GiB temporary mapping peak) with
            // minimal load-time overhead (steady-state memory matches raw Q8_0
            // for Q8_0 tiles, and adds ~11% per repacked Q4_K tensor).
            let mut batches: Vec<Vec<String>> = Vec::new();
            for chunk in (0..LAYERS).collect::<Vec<_>>().chunks(4) {
                let mut names = Vec::new();
                for &i in chunk {
                    for w in [
                        "attn_q",
                        "attn_k",
                        "attn_v",
                        "attn_gate",
                        "attn_output",
                        "ffn_up",
                        "ffn_gate",
                        "ffn_down",
                    ] {
                        let name = format!("blk.{i}.{w}.weight");
                        if repack_names.contains(&name) {
                            names.push(name);
                        }
                    }
                }
                if !names.is_empty() {
                    batches.push(names);
                }
            }
            if repack_names.contains("output.weight") {
                batches.push(vec!["output.weight".to_owned()]);
            }
            for batch in batches {
                let batch_set: std::collections::HashSet<&str> =
                    batch.iter().map(String::as_str).collect();
                let tmp =
                    Mapped::map_only(ctx, &g, |t| batch_set.contains(t.name.as_str()))?;
                // Pack each batch into a single contiguous uninitialized GPU
                // slab (256-byte aligned views) instead of 417 small buffers.
                let mut plan = Vec::with_capacity(batch.len());
                let mut slab_bytes = 0usize;
                for name in &batch {
                    let src = tmp.q(name)?;
                    let bytes = match src.ty {
                        GgmlType::Q8_0 => {
                            crate::kernels::glm53::repack_q8_0_nax_tile_bytes(
                                src.cols, src.rows,
                            )?
                        }
                        GgmlType::Q4K => {
                            crate::kernels::glm53::repack_q4_k_nax_tile_bytes(
                                src.cols, src.rows,
                            )?
                        }
                        other => anyhow::bail!(
                            "repack selected non-quantized type {other:?}"
                        ),
                    };
                    let off = slab_bytes.next_multiple_of(512);
                    slab_bytes = off + bytes;
                    plan.push((name.clone(), src, off, bytes));
                }
                let slab_buf = ctx.new_buffer_uninit(slab_bytes)?;
                let slab_t = Tensor::from_buffer(
                    slab_buf,
                    &[slab_bytes],
                    crate::tensor::DType::I8,
                )?;
                let p = ctx.begin_concurrent()?;
                let mut out_batch = Vec::with_capacity(plan.len());
                for (name, src, off, bytes) in plan {
                    let view = slab_t.view(off, &[bytes])?;
                    let dst = match src.ty {
                        GgmlType::Q8_0 => {
                            crate::kernels::glm53::repack_q8_0_nax_tile_into(
                                ctx, &p, &src, view,
                            )?
                        }
                        GgmlType::Q4K => {
                            crate::kernels::glm53::repack_q4_k_nax_tile_into(
                                ctx, &p, &src, view,
                            )?
                        }
                        other => anyhow::bail!(
                            "repack selected non-quantized type {other:?}"
                        ),
                    };
                    total_bytes += bytes as u64;
                    out_batch.push((name, dst));
                }
                p.commit_wait()?;
                drop(tmp);
                for (name, dst) in out_batch {
                    repacked.insert(name, dst);
                }
            }
            eprintln!(
                "glimmer: repacked {} tensors ({:.2} GiB) into NAX 16x32 tiles in {:.2}s",
                repacked.len(),
                total_bytes as f64 / (1u64 << 30) as f64,
                t0.elapsed().as_secs_f64()
            );
        }
        let mut take_q = |name: &str| -> Result<QWeight> {
            if let Some(w) = repacked.remove(name) { Ok(w) } else { mapped.q(name) }
        };
        let mut layers = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let f = |name: &str| mapped.f32(&format!("blk.{i}.{name}.weight"));
            layers.push(Layer {
                q: take_q(&format!("blk.{i}.attn_q.weight"))?,
                k: take_q(&format!("blk.{i}.attn_k.weight"))?,
                v: take_q(&format!("blk.{i}.attn_v.weight"))?,
                gate: take_q(&format!("blk.{i}.attn_gate.weight"))?,
                o: take_q(&format!("blk.{i}.attn_output.weight"))?,
                up: take_q(&format!("blk.{i}.ffn_up.weight"))?,
                ff_gate: take_q(&format!("blk.{i}.ffn_gate.weight"))?,
                down: take_q(&format!("blk.{i}.ffn_down.weight"))?,
                pre_attn: f("attn_norm")?,
                post_attn: f("post_attention_norm")?,
                q_norm: f("attn_q_norm")?,
                k_norm: f("attn_k_norm")?,
                pre_ff: f("ffn_norm")?,
                post_ff: f("post_ffw_norm")?,
            });
        }
        let vision = mmproj_path
            .as_deref()
            .map(|p| {
                vision::GlimmerVision::load(ctx, p, H)
                    .with_context(|| format!("loading Glimmer mmproj {}", p.display()))
            })
            .transpose()?;
        let draft = if opts.mtp_drafts > 0 {
            opts.dflash2
                .clone()
                .or_else(crate::dflash2::dflash2_dir_from_env)
                .map(|path| super::spec::load(ctx, &path))
                .transpose()?
        } else {
            None
        };
        let output = take_q("output.weight")?;
        let mut model = Self {
            layers,
            embed: mapped.q("token_embd.weight")?,
            output,
            norm: mapped.f32("output_norm.weight")?,
            buffers: mapped.buffers(),
            vision,
            draft,
            draft_gate: crate::dflash2::draft_gate_env(),
            queue_draft: std::env::var("LILY_GLIMMER_QUEUE_DRAFT").as_deref()
                == Ok("1"),
            context: CONTEXT,
            limit,
            reserve: None,
        };
        if let Some(limit) = limit {
            let checkpoints = opts.session_checkpoints.unwrap_or(
                crate::serve::CHECKPOINTS_PER_SESSION
                    + crate::serve::DECODE_CHECKPOINTS_PER_SESSION,
            );
            let base_session = model.session_cost(0, checkpoints * WINDOW);
            let fit_for_model = |m: &Self| -> Result<(usize, u64)> {
                let before = ctx.current_allocated();
                let scratch =
                    plan::scratch_bytes(ctx, before, || Scratch::new(ctx, m))?;
                fit_context_for_limit(
                    limit,
                    before,
                    m.ane_non_vulkan_bytes(),
                    scratch,
                    base_session,
                )
            };
            let (context, reserve) = match fit_for_model(&model) {
                Ok(fit) => fit,
                Err(e)
                    if model
                        .vision
                        .as_ref()
                        .is_some_and(vision::GlimmerVision::has_auto_ane) =>
                {
                    eprintln!(
                        "glimmer_ane_vision: dropping auto-enabled ANE programs ({e:#}) and retrying fit on GPU"
                    );
                    if let Some(v) = model.vision.as_mut() {
                        v.drop_ane();
                    }
                    fit_for_model(&model)?
                }
                Err(e) => return Err(e),
            };
            model.context = context;
            model.reserve = Some(reserve);
        }
        Ok(model)
    }
    fn max_position_embeddings(&self) -> usize {
        self.context
    }
    fn vocab_size(&self) -> usize {
        VOCAB
    }
    fn eos_token_ids(&self) -> Vec<u32> {
        STOPS.to_vec()
    }
    fn new_state(&self, ctx: &MetalContext, capacity: usize) -> Result<State> {
        self.state(ctx, capacity)
    }
    fn new_scratch_with_capacity(
        &self,
        ctx: &MetalContext,
        _capacity: usize,
    ) -> Result<Scratch> {
        Scratch::new(ctx, self)
    }
    fn prepare_step_inputs(
        &self,
        _state: &mut State,
        _scratch: &Scratch,
        token: u32,
    ) -> Result<()> {
        ensure!((token as usize) < VOCAB, "invalid Glimmer token {token}");
        Ok(())
    }
    fn encode_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &State,
        sc: &Scratch,
        slot_in: usize,
        slot_out: usize,
        draw: Draw<'_>,
    ) -> Result<EncodedPass<'a>> {
        let p = ctx.begin_concurrent()?;
        p.set_short();
        self.forward(ctx, &p, state, sc, &sc.next.view(slot_in, &[1])?, 1, 1)?;
        sample_f32(
            ctx,
            &p,
            sc.logits(),
            &sc.sampling.sampler,
            draw.params,
            draw.step,
            &sc.next.view(slot_out, &[1])?,
        )?;
        p.end()
    }
}

/// Find the projector the vision tower will map, then plan the memory limit.
/// An automatic limit has to count that file next to the text weights, as the
/// size check in `load` does.
pub(super) fn plan_memory(
    path: &Path,
    opts: &LoadOptions,
    limit: impl FnOnce(Option<&Path>) -> Option<u64>,
) -> Result<(Option<std::path::PathBuf>, Option<u64>)> {
    let mmproj = if opts.vision != VisionMode::Off {
        match opts.mmproj.as_ref() {
            Some(p) => Some(p.clone()),
            None => vision::find_mmproj_beside(path, H)?,
        }
    } else {
        None
    };
    let limit = limit(mmproj.as_deref());
    Ok((mmproj, limit))
}

impl MemoryPolicy for Glimmer {
    fn weight_buffers(&self) -> Vec<Buffer> {
        let mut out = self.buffers.clone();
        if let Some(v) = &self.vision {
            out.extend_from_slice(v.weight_buffers());
        }
        if let Some(d) = &self.draft {
            out.extend_from_slice(&d.buffers);
        }
        out
    }
    fn extra_resident_bytes(&self) -> usize {
        self.ane_non_vulkan_bytes()
    }
    fn bytes_per_token(&self) -> usize {
        PER_TOKEN
    }
    fn kv_format_name(&self) -> &'static str {
        "f16"
    }
    fn memory_limit(&self) -> Option<u64> {
        self.limit
    }
    fn acquire_reserve(&self) -> Option<u64> {
        self.reserve
    }
    fn session_bytes(&self, capacity: usize, checkpoints: usize) -> Option<u64> {
        Some(self.session_cost(capacity, checkpoints * capacity.min(WINDOW)))
    }
    fn prefill_chunk_tokens(&self) -> Option<usize> {
        Some(PREFILL)
    }
}

impl rows::BatchScratch for Scratch {
    fn buffers(&self) -> rows::Buffers<'_> {
        rows::Buffers {
            tokens: &self.tokens,
            logits: &self.verify_logits,
            draws: &self.draws,
        }
    }
    fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        self.sessions.get(slot).map(|s| &s.sampler)
    }
}

impl rows::DeviceGraph for Glimmer {
    fn encode_batch<'c>(
        &self,
        ctx: &'c MetalContext,
        sc: &Scratch,
        layout: rows::Layout<'_, Self::State>,
        ids: &Tensor,
    ) -> Result<crate::metal::ComputePass<'c>> {
        let pass = ctx.begin_concurrent()?;
        pass.set_short();
        pass.set_label("decode rows");
        self.encode_rows(ctx, &pass, &layout, sc, ids, layout.len())?;
        Ok(pass)
    }
}

impl Scheduling for Glimmer {
    fn max_batch_rows(&self) -> usize {
        // A fitted load has reserved just one live session.
        if self.limit.is_some() || self.reserve.is_some() {
            0
        } else {
            VERIFY.min(scheduling::DEFAULT_MAX_BATCH)
        }
    }

    fn supports_speculation_turns(&self) -> bool {
        self.draft.is_some() && self.max_batch_rows() > 0
    }

    fn max_verify_batch_rows(&self, _sc: &Scratch) -> usize {
        if self.max_batch_rows() > 0 { VERIFY } else { 0 }
    }

    fn verify_batch(
        &self,
        ctx: &MetalContext,
        sc: &mut Scratch,
        blocks: &mut [VerifyBlock<'_, State>],
    ) -> Result<Vec<u32>> {
        ensure!(
            blocks.iter().all(|b| b.row.state.pending.is_none()),
            "Glimmer verification still pending"
        );
        rows::verify(self, ctx, sc, blocks)
    }

    fn finish_verify_block(
        &self,
        _ctx: &MetalContext,
        sc: &mut Scratch,
        block: &mut VerifyBlock<'_, State>,
        _offset: usize,
        draws: &[u32],
        kept: usize,
    ) -> Result<()> {
        // The target and assistant rings both reserve a full verification
        // window. The next pass overwrites rejected entries before reading.
        rows::finish_block(sc, block, draws, kept)
    }

    rows::device_batch!();

    fn rotation_reserve(&self, max_seq: usize, checkpoints: usize) -> Option<usize> {
        if self.draft.is_some() || self.limit.is_some() {
            return None;
        }
        let cap = ((max_seq + VERIFY) * 2).min(CONTEXT);
        Some(self.session_cost(cap, checkpoints * WINDOW) as usize + cap * 4 * KV)
    }
    fn resize_session_slots(
        &self,
        ctx: &MetalContext,
        sc: &mut Scratch,
        n: usize,
    ) -> Result<()> {
        scheduling::resize_slots(&mut sc.sessions, n, || SessionSampler::new(ctx))
    }
    fn move_sampler_counts(
        &self,
        ctx: &MetalContext,
        sc: &mut Scratch,
        from: CountsSlot,
        to: CountsSlot,
    ) -> Result<()> {
        rows::ensure_slot(self, ctx, sc, to)?;
        scheduling::swap_session_sampler(&mut sc.sampling, &mut sc.sessions, from, to)
    }

    fn draft_initial_batch(
        &self,
        ctx: &MetalContext,
        sc: &mut Scratch,
        requests: &mut [crate::engine::DraftRequest<'_, State>],
    ) -> Result<Option<Vec<Vec<u32>>>> {
        self.draft_batch_assistant(ctx, sc, requests)
    }
}

impl Glimmer {
    #[allow(clippy::too_many_arguments)]
    fn chunks(
        &self,
        ctx: &MetalContext,
        s: &mut State,
        sc: &mut Scratch,
        ids: &[u32],
        media: &[(crate::engine::media::MediaSpan, &[f32])],
        draw: Option<Draw<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(!ids.is_empty(), "empty Glimmer prefill");
        s.ensure_capacity(ctx, s.pos + ids.len())?;
        let mut soft_f32: Vec<f32> = Vec::new();
        let mut soft_rows: Vec<u32> = Vec::new();
        prefill::chunks(ids, PREFILL, stop, |part, last| {
            let cur = s.pos;
            let chunk_end = cur + part.len();
            soft_f32.clear();
            soft_rows.clear();
            for &(sp, embs) in media {
                if sp.len == 0 || sp.end() <= cur || sp.start >= chunk_end {
                    continue;
                }
                ensure!(
                    embs.len() == sp.len * H,
                    "media span {:?} embedding len {} != {} * {H}",
                    sp,
                    embs.len(),
                    sp.len
                );
                let ov_lo = sp.start.max(cur);
                let ov_hi = sp.end().min(chunk_end);
                for pos in ov_lo..ov_hi {
                    soft_rows.push((pos - cur) as u32);
                    let src = (pos - sp.start) * H;
                    soft_f32.extend_from_slice(&embs[src..src + H]);
                }
            }
            sc.stage(part)?;
            let n_soft = soft_rows.len();
            if n_soft > 0 {
                sc.stage_soft(ctx, &soft_f32, &soft_rows)?;
            }
            let p = ctx.begin_concurrent()?;
            self.forward_with_soft(
                ctx,
                &p,
                s,
                sc,
                &sc.tokens,
                part.len(),
                usize::from(last),
                sc.soft_tensors(n_soft),
            )?;
            if last && let Some(d) = draw {
                sample_f32(
                    ctx,
                    &p,
                    sc.logits(),
                    &sc.sampling.sampler,
                    d.params,
                    d.step,
                    &sc.next.view(0, &[1])?,
                )?;
            }
            p.commit_wait()?;
            s.pos += part.len();
            Ok(())
        })
    }
}
impl Prefill for Glimmer {
    fn vision_tower(&self) -> Option<VisionTower> {
        let v = self.vision.as_ref()?;
        let bytes = v.weight_buffers().iter().map(|b| b.length()).sum();
        Some(VisionTower::Loaded { bytes, blocks: v.cfg.n_layer })
    }

    fn prefill(
        &self,
        ctx: &MetalContext,
        s: &mut State,
        sc: &mut Scratch,
        ids: &[u32],
        draw: Option<Draw<'_>>,
    ) -> Result<()> {
        self.chunks(ctx, s, sc, ids, &[], draw, &|| false).map(|_| ())
    }
    fn prefill_until(
        &self,
        ctx: &MetalContext,
        s: &mut State,
        sc: &mut Scratch,
        ids: &[u32],
        vision: Option<&crate::engine::media::VisionInput<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(vision.is_none(), "Qwen4 vision input is not valid for Glimmer");
        self.chunks(ctx, s, sc, ids, &[], None, stop)
    }
    fn encode_media(
        &self,
        ctx: &MetalContext,
        _scratch: &mut Scratch,
        media: &[crate::serve::api::PreparedGemma4Media],
        reused: usize,
    ) -> Result<Vec<(crate::engine::media::MediaSpan, Vec<f32>)>> {
        use crate::serve::api::Gemma4MediaPayload;
        let vision = self.vision.as_ref().context(
            "Glimmer vision tower is not loaded (provide a companion mmproj GGUF)",
        )?;
        let mut out = Vec::new();
        for item in media {
            if !item.spans.iter().any(|sp| sp.end() > reused) {
                continue;
            }
            match &item.payload {
                Gemma4MediaPayload::Image(v) => {
                    ensure!(
                        item.spans.len() == 1,
                        "expected 1 span for Glimmer image, got {}",
                        item.spans.len()
                    );
                    let span = item.spans[0];
                    let embs = vision.encode(ctx, v)?;
                    ensure!(
                        embs.len() == span.len * H,
                        "Glimmer vision output len {} != {} * {H}",
                        embs.len(),
                        span.len
                    );
                    out.push((span, embs));
                }
                Gemma4MediaPayload::Audio(_) => {
                    anyhow::bail!("audio input is not supported by Glimmer");
                }
            }
        }
        out.sort_by_key(|(sp, _)| sp.start);
        Ok(out)
    }
    fn prefill_until_media(
        &self,
        ctx: &MetalContext,
        s: &mut State,
        sc: &mut Scratch,
        tokens: &[u32],
        media: &[(crate::engine::media::MediaSpan, &[f32])],
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        self.chunks(ctx, s, sc, tokens, media, None, stop)
    }
}
