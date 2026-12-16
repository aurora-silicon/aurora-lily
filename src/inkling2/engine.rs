//! Inkling 2 Mini behind lily's [`LanguageModel`] interface: session cache,
//! snapshots, `--memory-limit-gb` fit for 16 GB / 32 GB / 64 GB / 128 GB
//! machines, DSpark speculative decoding, and `inkling2v` vision tower.

use std::path::Path;

use anyhow::{Context, Result, ensure};

use super::model::{
    Inkling2Model, Inkling2State, MAX_SEQ, Scratch, capacity_cap, check_tokens,
};
use crate::engine::{
    DecodeStateApi, Draw, LanguageModel, LoadOptions, ScratchApi, SnapshotApi,
};
use crate::kernels::sample::{
    SamplingParams, sample_f32, sample_f32_dyn, sample_spec_f32,
};
use crate::metal::{EncodedPass, MetalContext, PendingPass};
use crate::tensor::{DType, Tensor};

/// Public alias for server wiring.
pub type Inkling2Engine = Inkling2Model;

pub(super) fn host_copy(src: &Tensor, dst: &Tensor, bytes: usize) {
    assert!(bytes <= src.byte_len() && bytes <= dst.byte_len());
    // SAFETY: both tensors are host-visible shared buffers, GPU idle.
    unsafe {
        core::ptr::copy_nonoverlapping(src.contents_ptr(), dst.contents_ptr(), bytes);
    }
}

/// Recurrent state snapshot at one position: all 40 SWA KV rings, all 48
/// short-convolution states (K, V, attn_post, ffn_post), DSpark's recurrent
/// state (`f_rnn_last` + `pos`), and any DFlash2 KV rings.
pub struct Inkling2Snapshot {
    pos: usize,
    swa_kv: Vec<(Tensor, Tensor)>,
    sconv: Vec<[Tensor; 4]>,
    dspark_f_rnn: Option<Tensor>,
    dspark_pos: usize,
    dflash2: Option<crate::dflash2::DFlash2Snapshot>,
}

impl SnapshotApi for Inkling2Snapshot {
    fn pos(&self) -> usize {
        self.pos
    }

    fn bytes(&self) -> usize {
        let kv: usize =
            self.swa_kv.iter().map(|(k, v)| k.byte_len() + v.byte_len()).sum();
        let sc: usize =
            self.sconv.iter().flat_map(|a| a.iter()).map(Tensor::byte_len).sum();
        let ds = self.dspark_f_rnn.as_ref().map_or(0, Tensor::byte_len);
        let df2 = self.dflash2.as_ref().map_or(0, |d| d.bytes());
        kv + sc + ds + df2
    }
}

impl DecodeStateApi for Inkling2State {
    type Snapshot = Inkling2Snapshot;

    fn pos(&self) -> usize {
        self.pos
    }

    fn advance(&mut self, n: usize) {
        self.pos += n;
        if let Some(h) = &self.hybrid {
            h.invalidate_mtp();
        }
    }

    fn reset(&mut self) -> Result<()> {
        self.pos = 0;
        for s in &mut self.slots {
            for h in [&s.k_hist, &s.v_hist, &s.attn_hist, &s.ffn_hist] {
                h.zero_fill();
            }
        }
        if let Some(ds) = &mut self.dspark {
            ds.reset();
        }
        if let Some(d) = &self.dflash2 {
            d.reset();
        }
        if let Some(h) = &mut self.hybrid {
            h.reset();
        }
        self.last_draft_dflash2 = self.dflash2.is_some();
        self.last_verified_dflash2 = self.dflash2.is_some();
        self.last_dflash2_drafts.clear();
        Ok(())
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn ensure_capacity(&mut self, ctx: &MetalContext, tokens: usize) -> Result<()> {
        if tokens <= self.capacity {
            return Ok(());
        }
        ensure!(
            tokens <= self.max_capacity,
            "context {tokens} exceeds {}",
            self.max_capacity
        );
        let mut new_cap = self.capacity.max(64);
        while new_cap < tokens {
            new_cap = (new_cap * 2).min(self.max_capacity);
        }
        for s in &mut self.slots {
            if s.swa {
                continue;
            }
            let kw = s.k.shape()[1];
            let nk = Tensor::zeros(ctx, &[new_cap, kw], DType::F16)?;
            let nv = Tensor::zeros(ctx, &[new_cap, kw], DType::F16)?;
            let copy_bytes = self.pos * kw * 2;
            if copy_bytes > 0 {
                host_copy(&s.k, &nk, copy_bytes);
                host_copy(&s.v, &nv, copy_bytes);
            }
            s.k = nk;
            s.v = nv;
            s.slots = new_cap;
        }
        self.capacity = new_cap;
        if let Some(ds) = &mut self.dspark {
            ds.ensure_capacity(ctx, new_cap)?;
        }
        Ok(())
    }

    fn bytes(&self) -> usize {
        let slots_bytes: usize = self
            .slots
            .iter()
            .map(|s| {
                s.k.byte_len()
                    + s.v.byte_len()
                    + s.k_hist.byte_len()
                    + s.v_hist.byte_len()
                    + s.attn_hist.byte_len()
                    + s.ffn_hist.byte_len()
            })
            .sum();
        let ds_bytes: usize = self.dspark.as_ref().map_or(0, |ds| {
            ds.k_ctx.iter().map(Tensor::byte_len).sum::<usize>()
                + ds.v_ctx.iter().map(Tensor::byte_len).sum::<usize>()
                + ds.f_rnn_last.byte_len()
        });
        let df2_bytes = self.dflash2.as_ref().map_or(0, |d| d.bytes());
        slots_bytes + ds_bytes + df2_bytes
    }

    fn snapshot(&self, ctx: &MetalContext) -> Result<Inkling2Snapshot> {
        let mut swa_kv = Vec::new();
        let mut sconv = Vec::with_capacity(self.slots.len());
        for s in &self.slots {
            if s.swa {
                let k = Tensor::zeros(ctx, s.k.shape(), DType::F16)?;
                let v = Tensor::zeros(ctx, s.v.shape(), DType::F16)?;
                host_copy(&s.k, &k, s.k.byte_len());
                host_copy(&s.v, &v, s.v.byte_len());
                swa_kv.push((k, v));
            }
            let copy = |h: &Tensor| -> Result<Tensor> {
                let c = Tensor::zeros(ctx, h.shape(), DType::F32)?;
                host_copy(h, &c, h.byte_len());
                Ok(c)
            };
            sconv.push([
                copy(&s.k_hist)?,
                copy(&s.v_hist)?,
                copy(&s.attn_hist)?,
                copy(&s.ffn_hist)?,
            ]);
        }
        let (dspark_f_rnn, dspark_pos) = match &self.dspark {
            Some(ds) => {
                let f = Tensor::zeros(ctx, ds.f_rnn_last.shape(), DType::F32)?;
                host_copy(&ds.f_rnn_last, &f, ds.f_rnn_last.byte_len());
                (Some(f), ds.pos)
            }
            None => (None, 0),
        };
        let dflash2 = self.dflash2.as_ref().map(|d| d.snapshot(ctx)).transpose()?;
        Ok(Inkling2Snapshot {
            pos: self.pos,
            swa_kv,
            sconv,
            dspark_f_rnn,
            dspark_pos,
            dflash2,
        })
    }

    fn restore(&mut self, ctx: &MetalContext, snap: &Inkling2Snapshot) -> Result<()> {
        let mut swa_i = 0;
        for (i, s) in self.slots.iter_mut().enumerate() {
            if s.swa {
                let (sk, sv) = &snap.swa_kv[swa_i];
                host_copy(sk, &s.k, sk.byte_len().min(s.k.byte_len()));
                host_copy(sv, &s.v, sv.byte_len().min(s.v.byte_len()));
                swa_i += 1;
            }
            for (dst, src) in [&s.k_hist, &s.v_hist, &s.attn_hist, &s.ffn_hist]
                .into_iter()
                .zip(&snap.sconv[i])
            {
                host_copy(src, dst, src.byte_len());
            }
        }
        if let (Some(ds), Some(f_src)) = (&mut self.dspark, &snap.dspark_f_rnn) {
            host_copy(f_src, &ds.f_rnn_last, f_src.byte_len());
            ds.pos = snap.dspark_pos;
        }
        if let (Some(dst), Some(df_snap)) = (&mut self.dflash2, &snap.dflash2) {
            dst.restore(ctx, df_snap)?;
        }
        if let Some(h) = &mut self.hybrid {
            h.reset_for_generation();
        }
        self.pos = snap.pos;
        self.last_draft_dflash2 = self.dflash2.is_some();
        self.last_verified_dflash2 = self.dflash2.is_some();
        self.last_dflash2_drafts.clear();
        Ok(())
    }

    fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        ensure!(tokens <= from.pos, "copy_prefix {tokens} > {}", from.pos);
        self.ensure_capacity(ctx, tokens)?;
        for (dst, src) in self.slots.iter_mut().zip(&from.slots) {
            if dst.swa {
                continue;
            }
            let kw = dst.k.shape()[1];
            let bytes = tokens * kw * 2;
            if bytes > 0 {
                host_copy(&src.k, &dst.k, bytes);
                host_copy(&src.v, &dst.v, bytes);
            }
        }
        if let (Some(dst_ds), Some(src_ds)) = (&mut self.dspark, &from.dspark) {
            let ds_tokens = tokens.min(src_ds.pos);
            dst_ds.ensure_capacity(ctx, ds_tokens)?;
            let bytes = ds_tokens * dst_ds.kv_w * 2;
            if bytes > 0 {
                for l in 0..dst_ds.k_ctx.len() {
                    host_copy(&src_ds.k_ctx[l], &dst_ds.k_ctx[l], bytes);
                    host_copy(&src_ds.v_ctx[l], &dst_ds.v_ctx[l], bytes);
                }
            }
            host_copy(
                &src_ds.f_rnn_last,
                &dst_ds.f_rnn_last,
                src_ds.f_rnn_last.byte_len(),
            );
            dst_ds.pos = ds_tokens;
        }
        if let (Some(dst_df), Some(src_df)) = (&mut self.dflash2, &from.dflash2) {
            dst_df.copy_from(ctx, src_df)?;
        }
        if let Some(h) = &mut self.hybrid {
            h.reset_for_generation();
            if let Some(src_h) = &from.hybrid {
                h.set_mtp_valid(src_h.mtp_valid());
            }
        }
        self.pos = tokens;
        self.last_draft_dflash2 = self.dflash2.is_some();
        self.last_verified_dflash2 = self.dflash2.is_some();
        self.last_dflash2_drafts.clear();
        Ok(())
    }
}

impl ScratchApi for Scratch {
    fn next_token(&self) -> &Tensor {
        &self.next_token
    }

    fn logits(&self) -> &Tensor {
        &self.logits
    }

    fn begin_request(&self) {
        self.sampler.reset_counts();
    }
}

impl Inkling2Model {
    /// Fits the longest context whose session (global KV + recurrent + snapshots)
    /// stays under `limit` bytes after `base_allocated`.
    pub fn fit_context(
        &self,
        limit: u64,
        base_allocated: u64,
        checkpoints: usize,
    ) -> Result<usize> {
        let per_tok = (self.bytes_per_token() + self.widest_global_kv_bytes_per_token()) as u64;
        let rec = self.recurrent_bytes() as u64;
        let fixed = base_allocated + rec * (1 + checkpoints as u64);
        ensure!(
            limit > fixed,
            "Inkling 2 Mini needs at least {:.2} GB (limit {:.2} GB)",
            fixed as f64 / 1e9,
            limit as f64 / 1e9
        );
        let room = limit - fixed;
        let max_toks = if per_tok > 0 {
            let max_cap = (room / per_tok) as usize;
            max_cap
                .saturating_sub(super::model::LOOKAHEAD)
                .min(MAX_SEQ)
                .min(self.cfg.context_length)
        } else {
            MAX_SEQ.min(self.cfg.context_length)
        };
        ensure!(
            max_toks >= 512,
            "Inkling 2 Mini fits only {max_toks} tokens under {:.2} GB limit (need >= 512)",
            limit as f64 / 1e9
        );
        Ok(max_toks)
    }
}

impl LanguageModel for Inkling2Model {
    type State = Inkling2State;
    type Scratch = Scratch;

    const MODEL_ID: &'static str = "inkling-2-mini";

    fn load(ctx: &MetalContext, path: &Path, options: &LoadOptions) -> Result<Self> {
        let explicit_slots = std::env::var("LILY_EXPERT_SLOTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .or(options.expert_slots);
        let checkpoints = options.session_checkpoints.unwrap_or(
            crate::serve::CHECKPOINTS_PER_SESSION
                + crate::serve::DECODE_CHECKPOINTS_PER_SESSION,
        );

        // Derive an automatic memory limit when `--memory-limit-gb` is omitted
        // and the GGUF file won't fit comfortably in live available RAM / GPU
        // working set (matching `qwen4exp`), and cap explicit limits on Linux
        // to the GPU heap working set.
        let effective_limit = if !path.is_dir() {
            let working_set = ctx.recommended_working_set() as u64;
            options
                .memory_limit
                .map(|requested| {
                    #[cfg(target_os = "linux")]
                    {
                        crate::qwen4exp::model::cap_limit_to_working_set(
                            requested,
                            working_set,
                        )
                    }
                    #[cfg(not(target_os = "linux"))]
                    {
                        requested
                    }
                })
                .or_else(|| {
                    let file_bytes = std::fs::metadata(path).ok()?.len();
                    crate::qwen4exp::model::auto_gguf_memory_limit(
                        file_bytes,
                        crate::qwen4exp::weights::physical_memory(),
                        crate::qwen4exp::weights::available_memory(),
                        working_set,
                        crate::qwen4exp::weights::aurora_gpu_budget(ctx),
                        false,
                    )
                })
        } else {
            options.memory_limit
        };
        if options.memory_limit.is_none()
            && let Some(limit) = effective_limit
        {
            eprintln!(
                "inkling2: auto memory limit {:.1} GiB ({:.1} GB) from available RAM / GPU working set",
                limit as f64 / (1u64 << 30) as f64,
                limit as f64 / 1e9,
            );
        }

        // Decide before mapping the GGUF whether routed experts should stream
        // from SSD via `ExpertCache` (2-tensor fused gate+up + down layout),
        // skipping the 7.9+ GB routed-expert tensors from the GPU mmap so
        // 9-10 GB checkpoints fit on 16 GB laptops alongside a live desktop.
        let mut stream_store: Option<crate::qwen4exp::expert_store::GgufExpertStore> =
            None;
        if !path.is_dir() && (explicit_slots.is_some() || effective_limit.is_some()) {
            let g = crate::gguf::Gguf::open(path)?;
            let cfg = super::config::Config::from_gguf(&g)?;
            if cfg.n_expert > 0 {
                let store = crate::qwen4exp::expert_store::GgufExpertStore::open_fused_gate_up(
                    &g,
                    cfg.n_phys,
                    cfg.n_expert,
                    cfg.ff_expert,
                    cfg.hidden,
                )?;
                let want_stream = if explicit_slots.is_some() {
                    true
                } else if let Some(limit) = effective_limit {
                    let all_bytes: u64 = g.tensors.iter().map(|t| t.bytes).sum();
                    let min_session = super::model::session_peak_for_cfg(
                        &cfg,
                        capacity_cap(4096),
                        checkpoints,
                    );
                    let min_overhead = (256u64 << 20).saturating_add(min_session);
                    all_bytes.saturating_add(min_overhead) > limit
                } else {
                    false
                };
                if want_stream {
                    stream_store = Some(store);
                }
            }
        }

        let mut model = if stream_store.is_some() {
            Inkling2Model::load_gguf_with_mapped(ctx, path, true)?
        } else {
            Inkling2Model::load(ctx, path)?
        };
        model.memory_limit = effective_limit;

        // Optional external DFlash2 parallel block-diffusion drafter (`--dflash2`
        // / `LILY_DFLASH2`, e.g. `incoai/Inkling-2-Mini-DFlash2`), plus optional
        // bundled DSpark (`mtp.safetensors`) for hybrid fallback past 2K.
        let dflash2_dir = if options.mtp_drafts > 0 {
            options.dflash2.clone().or_else(crate::dflash2::dflash2_dir_from_env)
        } else {
            None
        };
        #[cfg(not(target_os = "linux"))]
        if dflash2_dir.is_some() {
            anyhow::bail!(
                "--dflash2 / LILY_DFLASH2 is currently supported on Linux Vulkan only"
            );
        }
        if let Some(df_dir) = &dflash2_dir {
            let pack = crate::dflash2::resolve_dflash2_pack(
                model.memory_limit.is_some() && !ctx.matrix_units(),
            );
            let df = crate::dflash2::DFlash2Weights::load_with_pack(
                ctx,
                df_dir,
                &model.cfg,
                pack,
            )?;
            // Inkling 2 Mini's target attention is mostly SWA-2048, so DFlash2's
            // 2048-token window outperforms DSpark across 1K (+17%), 4K (+28%
            // greedy / +35% sampled), and 8K (+100% greedy / +22% sampled) while
            // avoiding DSpark's 0.61 GB weights and per-step `inject_gpu` pass.
            // Keep hybrid DSpark fallback opt-in (`LILY_DFLASH2_HYBRID=1`).
            let load_hybrid_dspark = model.memory_limit.is_none()
                && std::env::var("LILY_DFLASH2_HYBRID").is_ok_and(|v| v == "1");
            if load_hybrid_dspark
                && let Some(dp) = super::dspark::find_beside(path, &model.cfg)?
            {
                let d = super::dspark::Inkling2Dspark::load(ctx, &dp, &model.cfg)?;
                eprintln!(
                    "inkling2 dspark: {} ({:.2} GB, hybrid fallback)",
                    dp.display(),
                    d.bytes as f64 / 1e9
                );
                model.dspark = Some(d);
            }
            let hybrid_note = if model.dspark.is_some() {
                ", hybrid DSpark fallback enabled"
            } else {
                ""
            };
            eprintln!(
                "inkling2 dflash2: loaded {} layers (block_size={}, window={}, {}, {:.1} MiB{hybrid_note}) from {}",
                df.config.num_hidden_layers,
                df.config.block_size,
                df.config.sliding_window,
                pack.label(),
                df.bytes as f64 / (1024.0 * 1024.0),
                df_dir.display(),
            );
            model.drafts = options
                .mtp_drafts
                .clamp(1, df.config.max_drafts().min(super::dspark::MAX_DRAFTS));
            model.dflash2 = Some(Box::new(df));
            if model.output.ty == crate::gguf::GgmlType::Bf16 {
                // Full-resident DFlash2 prefers Q8_0 over Q4_0 for the draft LM
                // head: `qwen_gguf::gemv_sets` runs all `m=1..=7` draft rows in
                // one single-read INT8 G16 pass directly from BF16 `pred_hs`
                // (~4× faster than splitting Q4_0 into two m<=4 passes) with
                // higher logit precision. Under `--memory-limit-gb`, stay with
                // the smaller Q4_0 copy.
                model.draft_output = Some(if model.memory_limit.is_none() {
                    super::native::quantize_bf16_to_q8_0(ctx, &model.output)?
                } else {
                    super::native::quantize_bf16_to_q4_0(ctx, &model.output)?
                });
            }
        } else if options.mtp_drafts > 0
            && let Some(dp) = super::dspark::find_beside(path, &model.cfg)?
        {
            let d = super::dspark::Inkling2Dspark::load(ctx, &dp, &model.cfg)?;
            eprintln!(
                "inkling2 dspark: {} ({:.2} GB)",
                dp.display(),
                d.bytes as f64 / 1e9
            );
            model.drafts = options.mtp_drafts.min(super::dspark::MAX_DRAFTS);
            model.dspark = Some(d);
            // When the main LM head is BF16 (~926 MB), build a Q8_0 copy (Q4_0
            // under a memory limit) for DSpark drafting only; verification still
            // uses exact BF16.
            if model.output.ty == crate::gguf::GgmlType::Bf16 {
                // Full-resident DFlash2 prefers Q8_0 over Q4_0 for the draft LM
                // head: `qwen_gguf::gemv_sets` runs all `m=1..=7` draft rows in
                // one single-read INT8 G16 pass directly from BF16 `pred_hs`
                // (~4× faster than splitting Q4_0 into two m<=4 passes) with
                // higher logit precision. Under `--memory-limit-gb`, stay with
                // the smaller Q4_0 copy.
                model.draft_output = Some(if model.memory_limit.is_none() {
                    super::native::quantize_bf16_to_q8_0(ctx, &model.output)?
                } else {
                    super::native::quantize_bf16_to_q4_0(ctx, &model.output)?
                });
            }
        }

        // With the draft head chosen (a BF16 head's copy above), a mainline-layout
        // DSpark drafter measures whether one GEMV of it may unembed all draft slots.
        if let Some(d) = model.dspark.as_mut() {
            let head = model.draft_output.as_ref().map_or(&model.output, |(q, _)| q);
            match d.measure_batched_unembed(ctx, head)? {
                Some(0) => eprintln!(
                    "inkling2 dspark: unembedding the draft slots one at a time: a GEMV of \
                     several rows of the {} draft head rounds differently on this GPU, or \
                     the measurement could not run",
                    head.ty.name()
                ),
                Some(n) => eprintln!(
                    "inkling2 dspark: unembedding the draft slots in GEMVs of up to {n} rows \
                     of the {} draft head",
                    head.ty.name()
                ),
                None => {}
            }
        }

        // Load optional ANE prefill projections for the 24 physical layers
        // (reused across all 48 visits), respecting `--memory-limit-gb` across
        // total ANE resident memory (Vulkan surfaces + non-Vulkan kernel HWX
        // segments and replay snapshots) so tight-memory loads preserve scratch
        // and KV-cache headroom.
        #[cfg(target_os = "linux")]
        let ane_auto = std::env::var("LILY_ANE_PREFILL").is_err();
        #[cfg(target_os = "linux")]
        {
            let skip_auto_ane = ane_auto
                && stream_store.as_ref().is_some_and(|store| {
                    let Some(limit) = model.memory_limit else {
                        return false;
                    };
                    let used = (ctx.current_allocated() + model.ane_non_vulkan_bytes()) as u64;
                    let min_session = model.recurrent_bytes() as u64
                        * (1 + checkpoints as u64)
                        + 4096 * model.bytes_per_token() as u64;
                    let min_scratch = 512u64 << 20;
                    let avail = limit.saturating_sub(
                        used.saturating_add(min_session).saturating_add(min_scratch),
                    );
                    // Under tight SSD expert streaming (< 75% of physical
                    // experts fit resident), preserve the full headroom for
                    // resident GPU experts rather than stealing slab slots for
                    // automatic ANE prefill.
                    avail.saturating_mul(4) < store.total_expert_bytes().saturating_mul(3)
                });
            if skip_auto_ane {
                eprintln!(
                    "inkling2 ane: skipped under tight SSD expert streaming (<75% resident); set LILY_ANE_PREFILL to force"
                );
            } else {
                let max_ane_bytes = model.memory_limit.map(|limit| {
                    let used = (ctx.current_allocated() + model.ane_non_vulkan_bytes()) as u64;
                    let min_session = model.recurrent_bytes() as u64
                        * (1 + checkpoints as u64)
                        + 512 * model.bytes_per_token() as u64;
                    let min_scratch = 512u64 << 20;
                    let min_slab = stream_store
                        .as_ref()
                        .map_or(0u64, |s| s.min_slab_bytes());
                    let spare = limit.saturating_sub(
                        used.saturating_add(min_session)
                            .saturating_add(min_scratch)
                            .saturating_add(min_slab),
                    );
                    if stream_store.is_some() {
                        (spare / 3).min(1536 << 20)
                    } else {
                        (spare / 2).min(2048 << 20)
                    }
                });
                model.ane = match super::ane_prefill::Inkling2AnePrefill::maybe_load(
                    ctx,
                    &model.cfg,
                    &model.layers,
                    max_ane_bytes,
                ) {
                    Ok(a) => a,
                    Err(e) => {
                        eprintln!(
                            "inkling2 ane: initialization failed ({e:#}); falling back to GPU prefill"
                        );
                        None
                    }
                };
            }
        }

        if let Some(store) = stream_store {
            if crate::qwen4exp::expert_store::GgufExpertStore::resolve_nocache(
                model.memory_limit,
            ) {
                store.set_nocache(true)?;
            }
            let bucket_slots = if let Some(n) = explicit_slots {
                store.split_slots_for_total(n)?
            } else {
                let limit = model
                    .memory_limit
                    .context("streaming without --expert-slots requires a memory limit")?;
                let used = (ctx.current_allocated() + model.ane_non_vulkan_bytes()) as u64;
                let probe_scratch = |m: &Inkling2Model, rows: usize| -> Result<u64> {
                    let before_sc = ctx.current_allocated();
                    let probe_sc = m.new_scratch(ctx, rows)?;
                    let est = ctx.current_allocated().saturating_sub(before_sc) as u64;
                    drop(probe_sc);
                    Ok(est)
                };
                let full_rows = model.prefill_rows;
                let half_rows = (full_rows / 2).max(256);
                let scratch_full = probe_scratch(&model, full_rows)?;
                let scratch_half = if half_rows < full_rows {
                    probe_scratch(&model, half_rows)?
                } else {
                    scratch_full
                };
                let target_ctx = options
                    .session_context
                    .map_or(8192, |s| s.max_seq)
                    .clamp(4096, 16384);
                let session_for = |ctx_len: usize| -> u64 {
                    model.session_peak(capacity_cap(ctx_len), checkpoints)
                };
                let fixed_for = |scratch_est: u64, ctx_len: usize| -> u64 {
                    used.saturating_add(scratch_est)
                        .saturating_add(session_for(ctx_len))
                };
                let budget_full = limit.saturating_sub(fixed_for(scratch_full, target_ctx));
                let budget_half = limit.saturating_sub(fixed_for(scratch_half, target_ctx));
                let slab_budget = if budget_full >= store.min_slab_bytes() {
                    budget_full
                } else if budget_half >= store.min_slab_bytes() {
                    budget_half
                } else {
                    limit.saturating_sub(fixed_for(scratch_half, 4096))
                };
                store.split_slots_for_budget(slab_budget)?
            };
            let slab_bytes: u64 = bucket_slots
                .iter()
                .zip(store.buckets())
                .map(|(&s, b)| s as u64 * b.slice_bytes() as u64)
                .sum();
            let total_slots: usize = bucket_slots.iter().sum();
            let total_exps = store.layers() * store.experts();
            let usage_out = std::env::var_os("LILY_EXPERT_USAGE_OUT")
                .map(std::path::PathBuf::from)
                .or_else(|| options.expert_usage_out.clone());
            let usage_env =
                std::env::var_os("LILY_EXPERT_USAGE").map(std::path::PathBuf::from);
            let (usage_path, usage_explicit) = match usage_env
                .or_else(|| options.expert_usage.clone())
            {
                Some(p) => (Some(p), true),
                None => (
                    usage_out.clone().filter(|p| p.exists()).or_else(|| {
                        let next_to_it = path.parent()?.join("expert-usage.json");
                        next_to_it.exists().then_some(next_to_it)
                    }),
                    false,
                ),
            };
            let ranking = match &usage_path {
                Some(p) => {
                    let loaded = crate::qwen4exp::expert_store::UsageRanking::load(p)?;
                    if loaded.layers == model.cfg.n_phys
                        && loaded.experts == model.cfg.n_expert
                    {
                        loaded
                    } else if usage_explicit {
                        anyhow::bail!(
                            "expert usage {} ({} layers, {} experts) does not match inkling2 ({} physical layers, {} experts)",
                            p.display(),
                            loaded.layers,
                            loaded.experts,
                            model.cfg.n_phys,
                            model.cfg.n_expert
                        );
                    } else {
                        crate::qwen4exp::expert_store::UsageRanking::uniform(
                            model.cfg.n_phys,
                            model.cfg.n_expert,
                        )
                    }
                }
                None => crate::qwen4exp::expert_store::UsageRanking::uniform(
                    model.cfg.n_phys,
                    model.cfg.n_expert,
                ),
            };
            let adapt = std::env::var("LILY_EXPERT_ADAPT").map_or(true, |v| v != "0");
            let half_life = std::env::var("LILY_EXPERT_HALF_LIFE")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(crate::qwen4exp::expert_store::LiveUsage::HALF_LIFE_TOKENS);
            let lru_share = std::env::var("LILY_EXPERT_LRU_SHARE")
                .ok()
                .and_then(|v| v.parse::<f64>().ok());
            let mut cache =
                crate::qwen4exp::expert_cache::ExpertCache::new_gguf(
                    ctx,
                    &store,
                    &bucket_slots,
                )?;
            cache.fill_and_serve_gguf(
                store,
                &ranking,
                model.cfg.n_expert_used,
                lru_share,
                half_life,
                adapt,
                usage_out,
            )?;
            eprintln!(
                "inkling2 expert cache: {total_slots}/{total_exps} physical slots ({:.1}% resident, {:.2} GiB slab)",
                100.0 * total_slots as f64 / total_exps.max(1) as f64,
                slab_bytes as f64 / (1u64 << 30) as f64,
            );
            model.attach_expert_cache(cache)?;
        }

        // Fit prompt chunk size and max context under `--memory-limit-gb`,
        // accounting for both Vulkan allocations and non-Vulkan ANE kernel RAM.
        if let Some(limit) = model.memory_limit {
            let checkpoints = options.session_checkpoints.unwrap_or(
                crate::serve::CHECKPOINTS_PER_SESSION
                    + crate::serve::DECODE_CHECKPOINTS_PER_SESSION,
            );
            let start_rows = model.prefill_rows;
            let fit_for_model = |m: &Inkling2Model| -> Result<(usize, u64, usize)> {
                let before = ctx.current_allocated();
                let ane = m.ane_non_vulkan_bytes();
                select_prefill_rows_for_limit(
                    start_rows,
                    limit,
                    |rows| {
                        let probe = m.new_scratch(ctx, rows)?;
                        let scratch_bytes =
                            ctx.current_allocated().saturating_sub(before);
                        drop(probe);
                        Ok((before + scratch_bytes + ane) as u64)
                    },
                    |allocated| m.fit_context(limit, allocated, checkpoints),
                )
            };
            let (rows, allocated, ctx_len) = match fit_for_model(&model) {
                Ok(fit) => fit,
                #[cfg(target_os = "linux")]
                Err(e) if ane_auto && model.ane.is_some() => {
                    eprintln!(
                        "inkling2 ane: dropping auto-enabled ANE programs ({e:#}) and retrying fit on GPU"
                    );
                    model.ane = None;
                    fit_for_model(&model)?
                }
                Err(e) => return Err(e),
            };
            model.prefill_rows = rows;
            model.fitted_context = Some(ctx_len);
            model.acquire_reserve =
                Some(model.session_peak(capacity_cap(ctx_len), checkpoints));
            let ane = model.ane_non_vulkan_bytes();
            let ane_note = if ane > 0 {
                format!(" (including {:.2} GB ANE outside Vulkan)", ane as f64 / 1e9)
            } else {
                String::new()
            };
            eprintln!(
                "inkling2: --memory-limit-gb {:.1} ({:.2} GB) leaves {:.2} GB after {:.2} GB weights+scratch{ane_note}: \
                 up to {ctx_len} tokens ({checkpoints} snapshots), prompt runs of {rows} rows",
                limit as f64 / (1u64 << 30) as f64,
                limit as f64 / 1e9,
                limit.saturating_sub(allocated) as f64 / 1e9,
                allocated as f64 / 1e9,
            );
        }

        Ok(model)
    }

    fn max_position_embeddings(&self) -> usize {
        self.fitted_context.unwrap_or(self.cfg.context_length.min(MAX_SEQ))
    }

    fn eos_token_ids(&self) -> Vec<u32> {
        vec![self.cfg.eos, self.cfg.pad]
    }

    fn vocab_size(&self) -> usize {
        self.cfg.vocab_unpadded
    }

    fn bytes_per_token(&self) -> usize {
        Inkling2Model::bytes_per_token(self)
    }

    fn weight_buffers(&self) -> Vec<crate::metal::Buffer> {
        Inkling2Model::weight_buffers(self)
    }

    fn extra_resident_bytes(&self) -> usize {
        Inkling2Model::ane_non_vulkan_bytes(self)
    }

    fn memory_limit(&self) -> Option<u64> {
        self.memory_limit
    }

    fn acquire_reserve(&self) -> Option<u64> {
        self.acquire_reserve
    }

    fn session_bytes(&self, capacity: usize, checkpoints: usize) -> Option<u64> {
        let per_tok = self.bytes_per_token() as u64;
        let rec = self.recurrent_bytes() as u64;
        Some(capacity_cap(capacity) as u64 * per_tok + rec * (1 + checkpoints as u64))
    }

    fn prefill_chunk_tokens(&self) -> Option<usize> {
        Some(self.prefill_rows)
    }

    fn new_state(&self, ctx: &MetalContext, capacity: usize) -> Result<Inkling2State> {
        Inkling2Model::new_state(self, ctx, capacity)
    }

    fn new_scratch_with_capacity(
        &self,
        ctx: &MetalContext,
        _capacity_tokens: usize,
    ) -> Result<Scratch> {
        self.new_scratch(ctx, self.prefill_rows)
    }

    fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut Inkling2State,
        scratch: &mut Scratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
    ) -> Result<()> {
        check_tokens(tokens, self.cfg.vocab_unpadded)?;
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        let chunk_max = scratch.max_rows;
        let mut off = 0;
        while off < tokens.len() {
            let chunk = (tokens.len() - off).min(chunk_max);
            let is_last = off + chunk == tokens.len();
            scratch.stage_tokens(&tokens[off..off + chunk])?;
            let has_ds = self.dspark.is_some();
            let df_aux =
                scratch.dflash2.as_ref().map(|dsc| (&dsc.aux_prefill, 0usize, chunk));
            self.forward_rows_prefill_with_aux(
                ctx,
                state,
                scratch,
                chunk,
                false,
                is_last && draw.is_some(),
                has_ds,
                df_aux,
            )?;
            if let (Some(df), Some(dst), Some(dsc)) =
                (&self.dflash2, &state.dflash2, &scratch.dflash2)
            {
                let cp = ctx.begin_concurrent()?;
                df.materialize_ctx(
                    ctx,
                    &cp,
                    dst,
                    dsc,
                    &dsc.aux_prefill,
                    chunk,
                    crate::kernels::Arg::Const(chunk),
                    state.pos,
                    0,
                    &scratch.dflash2_dequant,
                )?;
                cp.commit_wait()?;
            }
            if let (Some(ds), Some(ds_state), Some(cap_buf)) =
                (&self.dspark, &mut state.dspark, &scratch.dspark_cap)
            {
                ds.inject_gpu(
                    ctx,
                    ds_state,
                    cap_buf,
                    scratch.max_rows,
                    chunk,
                    state.pos,
                )?;
            }
            state.pos += chunk;
            off += chunk;
        }
        if let Some(d) = draw {
            let cp = ctx.begin_concurrent()?;
            let out = scratch.next_token.view(0, &[1])?;
            sample_f32(
                ctx,
                &cp,
                &scratch.logits,
                &scratch.sampler,
                d.params,
                d.step,
                &out,
            )?;
            cp.commit_wait()?;
        }
        Ok(())
    }

    fn prepare_step_inputs(
        &self,
        _state: &mut Inkling2State,
        scratch: &Scratch,
        token: u32,
    ) -> Result<()> {
        check_tokens(&[token], self.cfg.vocab_unpadded)?;
        scratch.stage_tokens(&[token])
    }

    fn encode_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Inkling2State,
        scratch: &Scratch,
        slot_in: usize,
        slot_out: usize,
        draw: Draw<'_>,
    ) -> Result<EncodedPass<'a>> {
        if let Some(cache) = &self.expert_cache {
            cache.link().set_position(Some(state.pos));
        }
        let cp = ctx.begin_concurrent()?;
        #[cfg(target_os = "linux")]
        cp.set_short();
        let tok_in = scratch.next_token.view(slot_in, &[1])?;
        let df_aux = scratch.dflash2.as_ref().map(|dsc| (&dsc.aux_verify, 0usize, 1));
        let res = (|| -> Result<EncodedPass<'a>> {
            self.encode_forward_rows_dyn_with_aux(
                ctx,
                &cp,
                state,
                scratch,
                1,
                Some(&tok_in),
                false,
                true,
                false,
                false,
                None,
                df_aux,
            )?;
            if let (Some(df), Some(dst), Some(dsc)) =
                (&self.dflash2, &state.dflash2, &scratch.dflash2)
            {
                df.materialize_ctx(
                    ctx,
                    &cp,
                    dst,
                    dsc,
                    &dsc.aux_verify,
                    1,
                    crate::kernels::Arg::Const(1),
                    state.pos,
                    0,
                    &scratch.dflash2_dequant,
                )?;
            }
            cp.memory_barrier()?;
            let out = scratch.next_token.view(slot_out, &[1])?;
            sample_f32(
                ctx,
                &cp,
                &scratch.logits,
                &scratch.sampler,
                draw.params,
                draw.step,
                &out,
            )?;
            cp.end()
        })();
        res
    }

    fn max_drafts(&self) -> usize {
        if self.dspark.is_some() || self.dflash2.is_some() { self.drafts } else { 0 }
    }

    /// A verify with no drafts is a one-row pass whose hidden state
    /// `finish_speculation` injects into DSpark like any kept row, so DSpark's
    /// context stays whole across plain steps. DFlash2 gates its own width and
    /// is left out.
    fn verifies_plain_steps(&self) -> bool {
        self.dspark.is_some() && self.dflash2.is_none()
    }

    fn reset_draft_rng(&self, state: &mut Inkling2State) {
        if let Some(d) = &state.dflash2 {
            d.reset_rng();
        }
        if let Some(h) = &mut state.hybrid {
            h.reset_for_generation();
        }
        state.last_draft_dflash2 = state.use_dflash2();
        state.last_verified_dflash2 = state.last_draft_dflash2;
        state.last_dflash2_drafts.clear();
    }

    fn self_gating_drafts(&self, state: &Inkling2State, _drafts: usize) -> bool {
        state.use_dflash2()
            && std::env::var("LILY_DRAFT_GATE").map_or(true, |v| v != "0")
    }

    fn observe_spec_step(
        &self,
        state: &mut Inkling2State,
        max_drafts: usize,
        proposed: usize,
        accepted: usize,
        step_ms: f64,
        from_copy: bool,
    ) {
        let Some(h) = &mut state.hybrid else {
            return;
        };
        let verified_kind = if state.last_verified_dflash2 {
            crate::dflash2::DrafterKind::DFlash2
        } else {
            crate::dflash2::DrafterKind::Mtp
        };
        h.observe(
            state.pos,
            verified_kind,
            max_drafts,
            proposed,
            accepted,
            step_ms,
            from_copy,
        );
    }

    fn draft_initial(
        &self,
        ctx: &MetalContext,
        state: &mut Inkling2State,
        scratch: &mut Scratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        _step0: usize,
    ) -> Result<Vec<u32>> {
        if drafts == 0 {
            state.last_dflash2_drafts.clear();
            return Ok(Vec::new());
        }
        let use_df2 = state.use_dflash2();
        state.last_draft_dflash2 = use_df2;
        if use_df2 {
            let (Some(df), Some(dst), Some(dsc), Some(vs)) =
                (&self.dflash2, &state.dflash2, &scratch.dflash2, &scratch.verify)
            else {
                return Ok(Vec::new());
            };
            check_tokens(&[first], self.cfg.vocab_unpadded)?;
            let limit = drafts.min(df.config.max_drafts()).min(vs.max_rows - 1);
            let attn_len = df.config.attn_block_len(limit);
            let mut block_ids = vec![df.config.mask_token_id; attn_len];
            block_ids[0] = first;
            dsc.block_ids
                .view(0, &[attn_len])?
                .write_bytes(bytemuck::cast_slice(&block_ids))?;
            let rng_step = dst.next_rng_step(limit);
            let cp = ctx.begin_concurrent()?;
            #[cfg(target_os = "linux")]
            cp.set_short();
            self.encode_dflash2_draft(
                ctx, &cp, dst, dsc, scratch, vs, state.pos, limit, params, rng_step,
            )?;
            cp.commit_wait()?;
            return self.collect_dflash2_proposals(state, vs, limit);
        }
        let (Some(ds), Some(ds_state)) = (&self.dspark, &state.dspark) else {
            return Ok(Vec::new());
        };
        check_tokens(&[first], self.cfg.vocab_unpadded)?;
        scratch.stage_tokens(&[first])?;
        ds.prepare_propose(first)?;
        let anchor_embd = scratch.logits_raw.view(0, &[self.cfg.hidden])?;
        let cp = ctx.begin_concurrent()?;
        #[cfg(target_os = "linux")]
        cp.set_short();
        crate::kernels::inkling2::embed(
            ctx,
            &cp,
            &scratch.ids,
            &self.tok_embd,
            &anchor_embd,
            1,
        )?;
        cp.memory_barrier()?;
        crate::kernels::inkling2::rms_norm(
            ctx,
            &cp,
            &anchor_embd,
            Some(&self.tok_norm),
            &anchor_embd,
            1,
            self.cfg.hidden,
            self.cfg.rms_eps,
        )?;
        cp.memory_barrier()?;
        ds.encode_propose(
            ctx,
            &cp,
            ds_state,
            &anchor_embd,
            self.draft_output_head(),
            self.cfg.vocab_unpadded,
            state.pos,
            drafts,
        )?;
        cp.commit_wait()?;
        ds.read_drafts(drafts)
    }

    fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut Inkling2State,
        scratch: &mut Scratch,
        pending: u32,
        drafts: &[u32],
        params: &SamplingParams,
        step0: usize,
        next_drafts: usize,
    ) -> Result<(Vec<u32>, PendingPass<'a>)> {
        let rows = 1 + drafts.len();
        state.ensure_capacity(ctx, state.pos + rows)?;
        let tokens: Vec<u32> =
            std::iter::once(pending).chain(drafts.iter().copied()).collect();
        check_tokens(&tokens, self.cfg.vocab_unpadded)?;

        let pos_before = state.pos;
        if let Some(ds_state) = &mut state.dspark {
            ds_state.ensure_capacity(ctx, pos_before + rows)?;
        }

        // Update cached GPU short-conv rollback pointer table if session buffers changed.
        let n_entries = state.slots.len() * 4;
        let max_hist_floats = self.cfg.hidden.max(
            (0..self.cfg.n_phys)
                .map(|p| self.cfg.kv_width(p))
                .max()
                .unwrap_or(self.cfg.hidden),
        ) * (self.cfg.sconv_l_cache - 1);
        {
            let vs_mut = scratch
                .verify
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("verify scratch not allocated"))?;
            ensure!(
                rows <= vs_mut.max_rows,
                "verify rows {rows} > {}",
                vs_mut.max_rows
            );
            let cur_key = (
                state.id,
                vs_mut.trace[0][0].buffer().address()
                    + vs_mut.trace[0][0].binding().1 as u64,
            );
            if vs_mut.rb_key != cur_key {
                let mut entries: Vec<u64> = Vec::with_capacity(n_entries * 3);
                for (slot, sc_slot) in state.slots.iter().enumerate() {
                    let tr = &vs_mut.trace[slot];
                    let kw_c = sc_slot.k_hist.shape()[1] as u64;
                    let h_c = sc_slot.attn_hist.shape()[1] as u64;
                    let pairs = [
                        (&tr[0], &sc_slot.k_hist, kw_c),
                        (&tr[1], &sc_slot.v_hist, kw_c),
                        (&tr[2], &sc_slot.attn_hist, h_c),
                        (&tr[3], &sc_slot.ffn_hist, h_c),
                    ];
                    for (t_src, h_dst, c_dim) in pairs {
                        entries
                            .push(t_src.buffer().address() + t_src.binding().1 as u64);
                        entries
                            .push(h_dst.buffer().address() + h_dst.binding().1 as u64);
                        entries.push(c_dim);
                    }
                }
                vs_mut.rb_table.write_bytes(bytemuck::cast_slice(&entries))?;
                vs_mut.rb_key = cur_key;
            }
        }

        let vs = scratch
            .verify
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("verify scratch not allocated"))?;

        let can_fast_spec = self.dflash2.is_none()
            && next_drafts > 0
            && self.dspark.as_ref().is_some_and(|ds| ds.cfg.head_dim == 128)
            && state.dspark.is_some()
            && scratch.dspark_cap.is_some();
        let no_penalties = !params.uses_penalties();
        let use_df2_spec = !params.is_greedy()
            && !params.uses_penalties()
            && state.last_draft_dflash2
            && !drafts.is_empty()
            && drafts.len() <= state.last_dflash2_drafts.len()
            && drafts == &state.last_dflash2_drafts[..drafts.len()];
        let can_dyn = can_fast_spec
            && no_penalties
            && self.can_use_dyn_pos_verify(ctx, state, rows, pos_before);

        let greedy = params.is_greedy() && no_penalties;
        scratch.stage_tokens(&tokens)?;
        if can_dyn {
            vs.pos_gpu.write_bytes(bytemuck::cast_slice(&[pos_before as u32]))?;
            if !greedy {
                let steps: Vec<u32> = (0..rows).map(|r| (step0 + r) as u32).collect();
                vs.step_gpu
                    .view(0, &[rows])?
                    .write_bytes(bytemuck::cast_slice(&steps))?;
            }
        }

        #[cfg(target_os = "linux")]
        let use_bk64 = self.cfg.rel_len == 16
            && self
                .layers
                .iter()
                .any(|l| l.attn_rel_bias.ty == crate::gguf::GgmlType::F32);

        #[cfg(target_os = "linux")]
        let cur_sample_key = super::model::VerifySampleKey::from_params(params);

        #[cfg(target_os = "linux")]
        let (cur_rb_key, cur_kv_key, cur_global_grid, cur_swa_grid, cur_dspark_grids) = {
            let ds_kv_addr = state
                .dspark
                .as_ref()
                .and_then(|d| d.k_ctx.first())
                .map_or(0u64, |t| t.buffer().address());
            let kv_key = (
                state.slots[0].k.buffer().address() ^ (state.capacity as u64),
                ds_kv_addr,
            );
            let global_grid = crate::kernels::inkling2::attn_mu_split_grid_ex(
                pos_before,
                rows,
                false,
                self.cfg.window,
                use_bk64,
            );
            let swa_grid = crate::kernels::inkling2::attn_mu_split_grid_ex(
                pos_before,
                rows,
                true,
                self.cfg.window,
                use_bk64,
            );
            let dspark_grids = self
                .dspark
                .as_ref()
                .map_or(((0, 0), (0, 0)), |ds| ds.split_grids(pos_before + rows));
            (vs.rb_key, kv_key, global_grid, swa_grid, dspark_grids)
        };

        #[cfg(target_os = "linux")]
        let ahead_pass = if can_dyn && self.expert_cache.is_none() {
            let ahead = scratch.verify.as_mut().and_then(|v| v.ahead.take());
            match ahead {
                Some(a)
                    if a.rows == rows
                        && a.next_drafts == next_drafts
                        && a.sample_key == cur_sample_key
                        && a.rb_key == cur_rb_key
                        && a.kv_key == cur_kv_key
                        && a.global_grid == cur_global_grid
                        && a.swa_grid == cur_swa_grid
                        && a.dspark_grids == cur_dspark_grids
                        && a.begun == ctx.passes_begun() =>
                {
                    Some(a.pass.attach(ctx)?)
                }
                _ => None,
            }
        } else {
            if let Some(v) = scratch.verify.as_mut() {
                v.ahead = None;
            }
            None
        };

        let pending_pass = {
            #[cfg(target_os = "linux")]
            let attached = ahead_pass;
            #[cfg(not(target_os = "linux"))]
            let attached: Option<crate::metal::EncodedPass<'_>> = None;

            if let Some(ep) = attached {
                ep.commit()?
            } else {
                let vs = scratch
                    .verify
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("verify scratch not allocated"))?;
                if let Some(cache) = &self.expert_cache {
                    cache.link().set_position(Some(pos_before));
                }
                let cp = ctx.begin_concurrent()?;
                #[cfg(target_os = "linux")]
                cp.set_short();
                self.encode_verify_body(
                    ctx,
                    &cp,
                    state,
                    scratch,
                    vs,
                    rows,
                    pos_before,
                    params,
                    step0,
                    next_drafts,
                    can_fast_spec,
                    can_dyn,
                    use_df2_spec,
                    n_entries,
                    max_hist_floats,
                )?;
                cp.commit()?
            }
        };

        // Overlap CPU command-buffer encoding of the next step's verify + DSpark pass
        // with this step's ~32 ms GPU execution so the next submission starts immediately!
        #[cfg(target_os = "linux")]
        if can_dyn
            && self.expert_cache.is_none()
            && !ctx.profiling()
            && let (Some(ds), Some(ds_state)) = (&self.dspark, &state.dspark)
        {
            let next_pos_est = pos_before + rows;
            let ds_cap = ds_state.k_ctx.first().map_or(0, |t| t.shape()[0]);
            if next_pos_est + rows <= state.capacity
                && next_pos_est + rows <= ds_cap
                && self.can_use_dyn_pos_verify(ctx, state, rows, next_pos_est)
            {
                let vs = scratch
                    .verify
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("verify scratch not allocated"))?;
                let cp = ctx.begin_concurrent()?;
                #[cfg(target_os = "linux")]
                cp.set_short();
                self.encode_verify_body(
                    ctx,
                    &cp,
                    state,
                    scratch,
                    vs,
                    rows,
                    next_pos_est,
                    params,
                    step0,
                    next_drafts,
                    true,
                    true,
                    false,
                    n_entries,
                    max_hist_floats,
                )?;
                let detached = cp.end()?.detach();
                let next_global_grid = crate::kernels::inkling2::attn_mu_split_grid_ex(
                    next_pos_est,
                    rows,
                    false,
                    self.cfg.window,
                    use_bk64,
                );
                let next_swa_grid = crate::kernels::inkling2::attn_mu_split_grid_ex(
                    next_pos_est,
                    rows,
                    true,
                    self.cfg.window,
                    use_bk64,
                );
                let next_dspark_grids = ds.split_grids(next_pos_est + rows);
                if let Some(vs_mut) = scratch.verify.as_mut() {
                    vs_mut.ahead = Some(super::model::VerifyAhead {
                        pass: detached,
                        rows,
                        next_drafts,
                        sample_key: cur_sample_key,
                        rb_key: cur_rb_key,
                        kv_key: cur_kv_key,
                        global_grid: next_global_grid,
                        swa_grid: next_swa_grid,
                        dspark_grids: next_dspark_grids,
                        begun: ctx.passes_begun(),
                    });
                }
            }
        }

        pending_pass.wait()?;

        let vs = scratch
            .verify
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("verify scratch not allocated"))?;
        let draws = vs.draws_gpu.to_u32()?[..rows].to_vec();
        let spec_fast_accepted =
            if can_fast_spec { Some(vs.spec_meta.to_u32()?[0] as usize) } else { None };

        if let Some(vs_mut) = scratch.verify.as_mut() {
            vs_mut.pending = Some(super::model::VerifyPending {
                pos_before,
                rows,
                draws: draws.clone(),
                next_drafts,
                spec_fast_accepted,
                verified_dflash2: state.last_draft_dflash2,
                params: *params,
                step0,
            });
        }
        state.pos = pos_before + rows;
        Ok((draws, PendingPass::already_done(ctx)))
    }

    fn finish_speculation(
        &self,
        ctx: &MetalContext,
        state: &mut Inkling2State,
        scratch: &mut Scratch,
        accepted: usize,
        propose: bool,
        draft: PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        draft.wait()?;
        let pending = scratch
            .verify
            .as_mut()
            .and_then(|v| v.pending.take())
            .ok_or_else(|| anyhow::anyhow!("finish_speculation without verify"))?;
        let kept = 1 + accepted;
        ensure!(
            kept <= pending.rows,
            "finish_speculation kept {kept} > {}",
            pending.rows
        );
        state.last_verified_dflash2 = pending.verified_dflash2;
        state.last_dflash2_drafts.clear();

        // Fast path: `verify()` already ran GPU rollback, DSpark inject, and DSpark propose
        // inside its single command buffer for this exact `accepted` count!
        if pending.spec_fast_accepted == Some(accepted)
            && propose
            && pending.next_drafts > 0
            && let (Some(ds), Some(ds_state)) = (&self.dspark, &mut state.dspark)
        {
            state.pos = pending.pos_before + kept;
            ds_state.pos = state.pos;
            return ds.read_drafts(pending.next_drafts);
        }

        // Fallback (EOS/stop cut `accepted < gpu_accepted`, or `!propose`, or non-fast path):
        // O(1) rollback of short-conv histories from intact `vs.trace`.
        if (kept < pending.rows || pending.spec_fast_accepted.is_some())
            && let Some(vs) = &scratch.verify
        {
            let row_idx = kept - 1;
            let hist_len = self.cfg.sconv_l_cache - 1;
            for (slot, sc_slot) in state.slots.iter_mut().enumerate() {
                let tr = &vs.trace[slot];
                let kw = sc_slot.k_hist.shape()[1];
                let h = sc_slot.attn_hist.shape()[1];
                let k_bytes = kw * hist_len * 4;
                let h_bytes = h * hist_len * 4;
                let k_src = tr[0].view(row_idx * kw, &[hist_len, kw])?;
                let v_src = tr[1].view(row_idx * kw, &[hist_len, kw])?;
                let a_src = tr[2].view(row_idx * h, &[hist_len, h])?;
                let f_src = tr[3].view(row_idx * h, &[hist_len, h])?;
                host_copy(&k_src, &sc_slot.k_hist, k_bytes);
                host_copy(&v_src, &sc_slot.v_hist, k_bytes);
                host_copy(&a_src, &sc_slot.attn_hist, h_bytes);
                host_copy(&f_src, &sc_slot.ffn_hist, h_bytes);
            }
        }
        state.pos = pending.pos_before + kept;
        for &token in &pending.draws[accepted + 1..] {
            scratch.sampler.uncount(token);
        }

        let use_df2 = state.use_dflash2();
        state.last_draft_dflash2 = use_df2;
        let has_df2 = self.dflash2.is_some()
            && state.dflash2.is_some()
            && scratch.dflash2.is_some();
        let has_ds = self.dspark.is_some()
            && state.dspark.is_some()
            && scratch.dspark_cap.is_some();
        let do_propose = propose && pending.next_drafts > 0;
        if let Some(ds_state) = &mut state.dspark {
            ds_state.ensure_capacity(ctx, pending.pos_before + kept)?;
        }
        let mut df2_limit = 0usize;
        if do_propose {
            let anchor = pending.draws[accepted];
            check_tokens(&[anchor], self.cfg.vocab_unpadded)?;
            if use_df2 && has_df2 {
                let df = self.dflash2.as_ref().expect("checked");
                let dsc = scratch.dflash2.as_ref().expect("checked");
                let vs = scratch
                    .verify
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("verify scratch not allocated"))?;
                df2_limit = pending
                    .next_drafts
                    .min(df.config.max_drafts())
                    .min(vs.max_rows - 1);
                let attn_len = df.config.attn_block_len(df2_limit);
                let mut block_ids = vec![df.config.mask_token_id; attn_len];
                block_ids[0] = anchor;
                dsc.block_ids
                    .view(0, &[attn_len])?
                    .write_bytes(bytemuck::cast_slice(&block_ids))?;
            } else if has_ds {
                let ds = self.dspark.as_ref().expect("checked");
                scratch.stage_tokens(&[anchor])?;
                ds.prepare_propose(anchor)?;
            }
        }

        let ds_drafts = if self.dflash2.is_some() {
            pending.next_drafts.min(4)
        } else {
            pending.next_drafts
        };
        if has_df2 || has_ds {
            let cp = ctx.begin_concurrent()?;
            #[cfg(target_os = "linux")]
            cp.set_short();
            if let (Some(df), Some(dst), Some(dsc)) =
                (&self.dflash2, &state.dflash2, &scratch.dflash2)
            {
                df.materialize_ctx(
                    ctx,
                    &cp,
                    dst,
                    dsc,
                    &dsc.aux_verify,
                    kept,
                    crate::kernels::Arg::Const(kept),
                    pending.pos_before,
                    0,
                    &scratch.dflash2_dequant,
                )?;
            }
            if let (Some(ds), Some(ds_state), Some(cap_buf)) =
                (&self.dspark, &mut state.dspark, &scratch.dspark_cap)
            {
                ds.encode_inject(
                    ctx,
                    &cp,
                    ds_state,
                    cap_buf,
                    scratch.max_rows,
                    kept,
                    pending.pos_before,
                )?;
            }
            if do_propose {
                if use_df2 && df2_limit > 0 {
                    let dst = state.dflash2.as_ref().expect("checked");
                    let dsc = scratch.dflash2.as_ref().expect("checked");
                    let vs = scratch.verify.as_ref().expect("checked");
                    let rng_step = dst.next_rng_step(df2_limit);
                    self.encode_dflash2_draft(
                        ctx,
                        &cp,
                        dst,
                        dsc,
                        scratch,
                        vs,
                        state.pos,
                        df2_limit,
                        &pending.params,
                        rng_step,
                    )?;
                } else if let (Some(ds), Some(ds_state)) = (&self.dspark, &state.dspark)
                {
                    cp.memory_barrier()?;
                    let anchor_embd = scratch.logits_raw.view(0, &[self.cfg.hidden])?;
                    crate::kernels::inkling2::embed(
                        ctx,
                        &cp,
                        &scratch.ids,
                        &self.tok_embd,
                        &anchor_embd,
                        1,
                    )?;
                    cp.memory_barrier()?;
                    crate::kernels::inkling2::rms_norm(
                        ctx,
                        &cp,
                        &anchor_embd,
                        Some(&self.tok_norm),
                        &anchor_embd,
                        1,
                        self.cfg.hidden,
                        self.cfg.rms_eps,
                    )?;
                    cp.memory_barrier()?;
                    ds.encode_propose(
                        ctx,
                        &cp,
                        ds_state,
                        &anchor_embd,
                        self.draft_output_head(),
                        self.cfg.vocab_unpadded,
                        state.pos,
                        ds_drafts,
                    )?;
                }
            }
            cp.commit_wait()?;
            if do_propose {
                if use_df2 && df2_limit > 0 {
                    let vs = scratch.verify.as_ref().expect("checked");
                    return self.collect_dflash2_proposals(state, vs, df2_limit);
                } else if let Some(ds) = &self.dspark {
                    return ds.read_drafts(ds_drafts);
                }
            }
        }
        Ok(Vec::new())
    }
}

impl Inkling2Model {
    fn collect_dflash2_proposals(
        &self,
        state: &mut Inkling2State,
        vs: &super::model::VerifyScratch,
        limit: usize,
    ) -> Result<Vec<u32>> {
        if limit == 0 {
            state.last_dflash2_drafts.clear();
            return Ok(Vec::new());
        }
        let ids = vs.dflash2_tokens.to_u32()?;
        let probs = vs.dflash2_probs.to_f32()?;
        let raw = ids[..limit].to_vec();
        let gate_on = std::env::var("LILY_DRAFT_GATE").map_or(true, |v| v != "0");
        let kept = if gate_on {
            // Inkling 2 Mini's looped grouped-MoE + BQ=8 Split-K verify has a
            // flatter marginal cost per extra draft (~0.07× base step) than
            // 256-expert MoE models (~0.16×), so use a calibrated slope.
            crate::dflash2::gate_dflash2_proposals_with_cost(
                raw,
                &probs[..limit],
                1.07,
                0.07,
                false,
            )
        } else {
            raw
        };
        state.last_dflash2_drafts.clear();
        state.last_dflash2_drafts.extend_from_slice(&kept);
        Ok(kept)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_verify_body(
        &self,
        ctx: &MetalContext,
        cp: &crate::metal::ComputePass<'_>,
        state: &Inkling2State,
        scratch: &Scratch,
        vs: &super::model::VerifyScratch,
        rows: usize,
        pos_est: usize,
        params: &SamplingParams,
        step0: usize,
        next_drafts: usize,
        can_fast_spec: bool,
        use_dyn_pos: bool,
        use_spec: bool,
        n_entries: usize,
        max_hist_floats: usize,
    ) -> Result<()> {
        let pos_gpu = use_dyn_pos.then_some((&vs.pos_gpu, pos_est));
        let df_aux =
            scratch.dflash2.as_ref().map(|dsc| (&dsc.aux_verify, 0usize, rows));
        self.encode_forward_rows_dyn_with_aux(
            ctx,
            cp,
            state,
            scratch,
            rows,
            None,
            false,
            true,
            self.dspark.is_some(),
            true,
            pos_gpu,
            df_aux,
        )?;
        cp.memory_barrier()?;
        let vocab = self.cfg.vocab_unpadded;
        if params.is_greedy() && !params.uses_penalties() {
            crate::kernels::inkling2::argmax_rows(
                ctx,
                cp,
                &vs.logits,
                &vs.argmax_val,
                &vs.argmax_idx,
                &vs.draws_gpu,
                rows,
                vocab,
            )?;
        } else {
            for r in 0..rows {
                let row_logits = vs.logits.view(r * vocab, &[vocab])?;
                let out = vs.draws_gpu.view(r, &[1])?;
                if use_spec && r + 1 < rows {
                    let dist = vs.draft_dists.slot(r)?;
                    let draft_tok = scratch.ids.view(1 + r, &[1])?;
                    sample_spec_f32(
                        ctx,
                        cp,
                        &row_logits,
                        &scratch.sampler,
                        params,
                        step0 + r,
                        &dist,
                        &draft_tok,
                        &out,
                    )?;
                } else if use_dyn_pos {
                    let step_slot = vs.step_gpu.view(r, &[1])?;
                    let (sb, so) = step_slot.binding();
                    sample_f32_dyn(
                        ctx,
                        cp,
                        &row_logits,
                        &scratch.sampler,
                        params,
                        crate::metal::Param::Gpu(sb, so),
                        &out,
                    )?;
                } else {
                    sample_f32(
                        ctx,
                        cp,
                        &row_logits,
                        &scratch.sampler,
                        params,
                        step0 + r,
                        &out,
                    )?;
                }
                if r + 1 < rows {
                    cp.memory_barrier()?;
                }
            }
        }

        if can_fast_spec
            && let (Some(ds), Some(ds_state), Some(cap_buf)) =
                (&self.dspark, &state.dspark, &scratch.dspark_cap)
        {
            let pos_param = if use_dyn_pos {
                let (b, o) = vs.pos_gpu.binding();
                crate::metal::Param::Gpu(b, o)
            } else {
                crate::metal::Param::U32(pos_est as u32)
            };
            cp.memory_barrier()?;
            crate::kernels::inkling2::spec_accept_dyn(
                ctx,
                cp,
                &scratch.ids,
                &vs.draws_gpu,
                &vs.spec_meta,
                ds.best_toks_tensor(),
                ds.rnn_state_tensor(),
                rows,
                pos_param,
                ds.cfg.markov_rank,
                ds.cfg.window,
            )?;
            cp.memory_barrier()?;
            let anchor_tok = vs.spec_meta.view(2, &[1])?;
            let anchor_embd = scratch.logits_raw.view(0, &[self.cfg.hidden])?;
            crate::kernels::inkling2::sconv_rollback(
                ctx,
                cp,
                &vs.spec_meta,
                &vs.rb_table,
                rows,
                self.cfg.sconv_l_cache - 1,
                n_entries,
                max_hist_floats,
            )?;
            crate::kernels::inkling2::embed(
                ctx,
                cp,
                &anchor_tok,
                &self.tok_embd,
                &anchor_embd,
                1,
            )?;
            ds.encode_inject_dynamic(
                ctx,
                cp,
                ds_state,
                cap_buf,
                scratch.max_rows,
                rows,
                pos_param,
                &vs.spec_meta,
            )?;
            cp.memory_barrier()?;
            crate::kernels::inkling2::rms_norm(
                ctx,
                cp,
                &anchor_embd,
                Some(&self.tok_norm),
                &anchor_embd,
                1,
                self.cfg.hidden,
                self.cfg.rms_eps,
            )?;
            cp.memory_barrier()?;
            ds.encode_propose_dynamic(
                ctx,
                cp,
                ds_state,
                &anchor_embd,
                self.draft_output_head(),
                vocab,
                pos_est + rows,
                &vs.spec_meta,
                next_drafts,
            )?;
        }
        Ok(())
    }
}

fn is_out_of_device_memory(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        let msg = cause.to_string();
        msg.contains("ERROR_OUT_OF_DEVICE_MEMORY")
            || msg.contains("ERROR_OUT_OF_HOST_MEMORY")
            || msg.contains("failed to allocate")
    })
}

fn select_prefill_rows_for_limit<FProbe, FFit>(
    start_rows: usize,
    limit: u64,
    mut probe_allocated: FProbe,
    mut fit_context: FFit,
) -> Result<(usize, u64, usize)>
where
    FProbe: FnMut(usize) -> Result<u64>,
    FFit: FnMut(u64) -> Result<usize>,
{
    let mut chosen = None;
    let mut last_oom = None;
    for rows in [1024, 512, 256, 128, 64, 32] {
        if rows > start_rows {
            continue;
        }
        let allocated = match probe_allocated(rows) {
            Ok(bytes) => bytes,
            Err(err) if is_out_of_device_memory(&err) => {
                last_oom = Some(err);
                continue;
            }
            Err(err) => return Err(err),
        };
        if let Ok(ctx_len) = fit_context(allocated) {
            chosen = Some((rows, allocated, ctx_len));
            if ctx_len >= 8192 {
                break;
            }
        }
    }
    if let Some(found) = chosen {
        return Ok(found);
    }
    if let Some(err) = last_oom {
        return Err(err.context(format!(
            "inkling2: weights and scratch exceed --memory-limit-gb {:.1}",
            limit as f64 / (1u64 << 30) as f64
        )));
    }
    anyhow::bail!(
        "inkling2: weights and scratch exceed --memory-limit-gb {:.1}",
        limit as f64 / (1u64 << 30) as f64
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_prefill_rows_steps_down_on_out_of_device_memory() {
        let mut tried = Vec::new();
        let (rows, alloc, ctx_len) = select_prefill_rows_for_limit(
            1024,
            24u64 << 30,
            |r| {
                tried.push(r);
                if r > 256 {
                    anyhow::bail!(
                        "failed to allocate {r}-row scratch buffer: ERROR_OUT_OF_DEVICE_MEMORY"
                    );
                }
                Ok(20u64 << 30)
            },
            |_alloc| Ok(32768),
        )
        .expect("should step down past OOM probes to 256");
        assert_eq!(tried, vec![1024, 512, 256]);
        assert_eq!((rows, alloc, ctx_len), (256, 20u64 << 30, 32768));
    }

    #[test]
    fn select_prefill_rows_propagates_non_oom_probe_errors() {
        let err = select_prefill_rows_for_limit(
            1024,
            24u64 << 30,
            |_r| anyhow::bail!("unexpected pipeline init failure"),
            |_alloc| Ok(32768),
        )
        .expect_err("non-OOM probe error should not be swallowed");
        assert!(err.to_string().contains("unexpected pipeline init failure"));
    }

    #[test]
    fn select_prefill_rows_reports_error_when_all_candidates_oom() {
        let mut tried = Vec::new();
        let err = select_prefill_rows_for_limit(
            1024,
            20u64 << 30,
            |r| {
                tried.push(r);
                anyhow::bail!("failed to allocate buffer: ERROR_OUT_OF_DEVICE_MEMORY");
            },
            |_alloc| Ok(8192),
        )
        .expect_err("all candidates OOM should fail");
        assert_eq!(tried, vec![1024, 512, 256, 128, 64, 32]);
        assert!(format!("{err:#}").contains("ERROR_OUT_OF_DEVICE_MEMORY"));
    }
}
