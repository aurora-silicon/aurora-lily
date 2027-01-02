//! Model loading, memory budgeting, expert-cache planning, and context fitting
//! for [`Qwen4ExpGraphExec`].

use anyhow::Context as _;
use rayon::prelude::*;

use super::*;

fn memory_reserve(ram: u64) -> u64 {
    const GB: u64 = 1 << 30;
    (12 * GB).max(ram / 6)
}

fn footprint_target(ram: u64, limit: Option<u64>) -> u64 {
    let target = ram.saturating_sub(memory_reserve(ram));
    limit.map_or(target, |l| target.min(l))
}

fn gguf_scratch_reserve(config: &Qwen4ExpConfig, has_matrix_units: bool) -> u64 {
    if config.hidden_size <= 2048 {
        if has_matrix_units { 1 << 30 } else { 768 << 20 }
    } else {
        2 << 30
    }
}

const EMBED_TYPES: &[GgmlType] = &[
    GgmlType::Bf16,
    GgmlType::Q8_0,
    GgmlType::Q6K,
    GgmlType::Q5K,
    GgmlType::Q4K,
    GgmlType::Iq4Nl,
];

fn gguf_resident_bytes(
    g: &Gguf,
    config: &Qwen4ExpConfig,
    first_unused: usize,
    embed_name: &str,
    paged_embed: bool,
    loads_draft_embed: bool,
) -> u64 {
    let trunk = config.num_hidden_layers;
    let dv = config.linear_value_head_dim;
    let mut bytes = 0u64;
    for t in &g.tensors {
        if t.name == NGRAM_TABLE {
            continue;
        }
        let blk = block_index(&t.name);
        if blk.is_some_and(|il| il >= first_unused) {
            continue;
        }
        if blk.is_some_and(|il| il < trunk)
            && GGUF_REGION_NAMES.iter().any(|s| t.name.ends_with(s))
        {
            continue;
        }
        if paged_embed && t.name == embed_name {
            if loads_draft_embed {
                let kept = DRAFT_LOW_ROWS
                    + config.vocab_size.saturating_sub(DRAFT_SPECIAL_FROM);
                bytes += (kept * t.row_bytes()) as u64;
            }
            continue;
        }
        if t.name.ends_with("ssm_out.weight") && !dv.is_multiple_of(t.ty.block_values())
        {
            let q8_rb = GgmlType::Q8_0.row_bytes(t.row_len()).unwrap_or(t.row_bytes());
            bytes += (t.rows() * q8_rb) as u64;
        } else {
            bytes += t.bytes;
        }
    }
    bytes
}

/// Which LM head the MTP draft head of a GGUF load reads.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DraftHeadPlan {
    /// The file's own, shared with the trunk.
    FromFile,
    /// A 4-bit copy of the narrow head's rows; drafts that need the whole
    /// vocabulary read the file's.
    Shortlist,
    /// A 4-bit copy of every row.
    Full,
}

/// What a memory limit leaves for experts before a draft head is built.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
struct ExpertRoom {
    free: u64,
    all_experts: u64,
    /// The smallest slab the expert cache accepts.
    min_slab: u64,
}

#[cfg(target_os = "linux")]
impl DraftHeadPlan {
    /// The whole 4-bit head takes 273 MiB for Qwen4-35B-A3B, which streamed
    /// experts put to better use, so it is built only when at least 70% of them
    /// stay resident. `room` is taken before the head itself, the ANE programs
    /// and a layer-major prefill's streams, so a `Full` is provisional until the
    /// slab is planned ([`AneBudget::downgrade_full_head`]).
    fn choose(
        vocab: usize,
        cols: usize,
        narrow: bool,
        room: Option<ExpertRoom>,
    ) -> Self {
        match room {
            Some(room)
                if room.free.saturating_mul(10)
                    < room.all_experts.saturating_mul(7) =>
            {
                Self::streaming(vocab, cols, narrow, room)
            }
            _ => Self::Full,
        }
    }

    /// The plan below 70%. The narrow head's rows take 108 MiB: they are packed
    /// for every model that has such a head (`narrow`), unless they would cost
    /// more than a sixteenth of the experts' room, or leave less than the cache
    /// needs to load at all.
    fn streaming(vocab: usize, cols: usize, narrow: bool, room: ExpertRoom) -> Self {
        let bytes = Self::Shortlist.bytes(vocab, cols);
        if narrow
            && room.free >= bytes.saturating_mul(16)
            && room.free >= bytes.saturating_add(room.min_slab)
        {
            Self::Shortlist
        } else {
            Self::FromFile
        }
    }

    /// Bytes of the 4-bit copy: the codes, and a BF16 scale and bias per 64
    /// weights.
    fn bytes(self, vocab: usize, cols: usize) -> u64 {
        let rows = match self {
            Self::FromFile => 0,
            Self::Shortlist => {
                DRAFT_LOW_ROWS + vocab.saturating_sub(DRAFT_SPECIAL_FROM)
            }
            Self::Full => vocab,
        };
        (rows * (cols / 2 + cols / 64 * 4)) as u64
    }

    fn label(self) -> &'static str {
        match self {
            Self::FromFile => "None",
            Self::Shortlist => "Shortlist",
            Self::Full => "Full",
        }
    }
}

/// Whether [`crate::kernels::qwen_gguf::quantize_affine_q4_g64`] reads this
/// type at this row length.
#[cfg(target_os = "linux")]
fn packs_to_affine_q4(ty: GgmlType, cols: usize) -> bool {
    match ty {
        GgmlType::Q6K => cols.is_multiple_of(256),
        GgmlType::Q8_0 | GgmlType::Bf16 | GgmlType::F16 => cols.is_multiple_of(64),
        _ => false,
    }
}

/// Packs the rows of the LM head `head` below `low` and from `special_from` on
/// to 4 bits, each as a weight of its own. Every 64 weights of a row get their
/// scale and bias alone, so the rows are those of the whole head's 4-bit copy.
#[cfg(target_os = "linux")]
fn pack_shortlist(
    ctx: &MetalContext,
    head: &LinearWeights,
    low: usize,
    special_from: usize,
) -> Result<[LinearWeights; 2]> {
    let pack = |start: usize, rows: usize| -> Result<LinearWeights> {
        let LinearWeights::Gguf(g) = head_rows(head, start, rows)? else {
            bail!("the draft shortlist packs a GGUF LM head only");
        };
        Ok(LinearWeights::Affine(crate::kernels::qwen_gguf::quantize_affine_q4_g64(
            ctx,
            &g.parts[0],
        )?))
    };
    let special = head
        .out_features()
        .checked_sub(special_from)
        .context("the LM head ends before the draft shortlist's special tokens")?;
    Ok([pack(0, low)?, pack(special_from, special)?])
}

/// Builds the 4-bit copy `plan` names, if any, from the LM head `head` into
/// `mtp`. Returns why a planned copy was not built: the drafts then read the
/// file's head.
#[cfg(target_os = "linux")]
fn build_draft_head(
    ctx: &MetalContext,
    plan: DraftHeadPlan,
    head: &LinearWeights,
    margin: u64,
    mtp: &mut MtpW,
) -> Result<Option<&'static str>> {
    if plan == DraftHeadPlan::FromFile {
        return Ok(None);
    }
    let part = match head.gguf().map(|g| g.parts.as_slice()) {
        Some([p]) if packs_to_affine_q4(p.ty, p.cols) => p,
        _ => return Ok(Some("the loaded LM head cannot be packed")),
    };
    // Drafts under an adapter on the LM head never take the narrow head.
    if plan == DraftHeadPlan::Shortlist && head.has_lora() {
        return Ok(Some("a LoRA adapter on the LM head needs the whole vocabulary"));
    }
    let bytes = plan.bytes(part.rows, part.cols);
    if probe_gpu_headroom(ctx, bytes.saturating_add(margin)).is_err() {
        return Ok(Some("the GPU headroom probe failed"));
    }
    if plan == DraftHeadPlan::Full {
        mtp.lm_head = Some(LinearWeights::Affine(
            crate::kernels::qwen_gguf::quantize_affine_q4_g64(ctx, part)?,
        ));
    } else {
        mtp.shortlist =
            Some(pack_shortlist(ctx, head, DRAFT_LOW_ROWS, DRAFT_SPECIAL_FROM)?);
    }
    Ok(None)
}

fn probe_gpu_headroom(ctx: &MetalContext, bytes: u64) -> Result<()> {
    const CHUNK: u64 = 512 << 20;
    let mut left = bytes;
    let mut held = Vec::new();
    while left > 0 {
        let n = left.min(CHUNK) as usize;
        held.push(Tensor::zeros(ctx, &[n], DType::I8)?);
        left -= n as u64;
    }
    drop(held);
    Ok(())
}

fn alloc_gguf_cache_dynamic(
    ctx: &MetalContext,
    store: &GgufExpertStore,
    initial_buckets: Vec<usize>,
    probe_bytes: u64,
    allow_shrink: bool,
) -> Result<(ExpertCache, Vec<usize>, bool)> {
    let try_alloc = |buckets: &[usize]| -> Result<ExpertCache> {
        let cache = ExpertCache::new_gguf(ctx, store, buckets)?;
        if probe_bytes > 0 {
            probe_gpu_headroom(ctx, probe_bytes)?;
        }
        Ok(cache)
    };
    let first_err = match try_alloc(&initial_buckets) {
        Ok(cache) => return Ok((cache, initial_buckets, false)),
        Err(e) if !allow_shrink => return Err(e),
        Err(e) => e,
    };
    let min_buckets: Vec<usize> = store
        .buckets()
        .iter()
        .map(|b| store.experts().min(b.layers.len() * store.experts()))
        .collect();
    let min_bytes = store.slab_bytes(&min_buckets);
    let mut hi = store.slab_bytes(&initial_buckets);
    let mut lo = min_bytes;
    if hi <= lo {
        return Err(first_err);
    }
    let mut best_buckets = min_buckets;
    let best_cache = try_alloc(&best_buckets).map_err(|_| first_err)?;
    drop(best_cache);
    const GRANULARITY: u64 = 128 << 20;
    while hi.saturating_sub(lo) > GRANULARITY {
        let mid = lo + (hi - lo) / 2;
        let cand = store.split_slots_for_budget(mid)?;
        match try_alloc(&cand) {
            Ok(c) => {
                drop(c);
                best_buckets = cand;
                lo = mid;
            }
            Err(_) => {
                hi = mid;
            }
        }
    }
    let mut final_budget = store.slab_bytes(&best_buckets);
    loop {
        match try_alloc(&best_buckets) {
            Ok(cache) => return Ok((cache, best_buckets, true)),
            Err(e) => {
                if final_budget <= min_bytes {
                    return Err(e);
                }
                final_budget = final_budget.saturating_sub(GRANULARITY).max(min_bytes);
                best_buckets = store.split_slots_for_budget(final_budget)?;
            }
        }
    }
}

fn plan_gguf_expert_buckets(
    store: &GgufExpertStore,
    resident_bytes: u64,
    memory_limit: Option<u64>,
    expert_slots: Option<usize>,
    scratch_reserve: u64,
    session_reserve: u64,
) -> Result<Option<Vec<usize>>> {
    let total_slices = store.layers() * store.experts();
    if let Some(n) = expert_slots {
        return Ok(Some(store.split_slots_for_total(n)?));
    }
    let Some(limit) = memory_limit else {
        return Ok(None);
    };
    let trunk_exps = store.total_expert_bytes();
    let fixed =
        resident_bytes.saturating_add(scratch_reserve).saturating_add(session_reserve);
    if fixed.saturating_add(trunk_exps) <= limit {
        return Ok(None);
    }
    let slab_budget = limit.saturating_sub(fixed);
    let min_slab = store.min_slab_bytes();
    ensure!(
        slab_budget >= min_slab,
        "memory limit {:.2} GiB cannot hold {:.2} GiB resident weights + {:.2} GiB \
         scratch/session + {:.2} GiB minimum GGUF expert slab",
        limit as f64 / (1u64 << 30) as f64,
        resident_bytes as f64 / (1u64 << 30) as f64,
        scratch_reserve.saturating_add(session_reserve) as f64 / (1u64 << 30) as f64,
        min_slab as f64 / (1u64 << 30) as f64,
    );
    let buckets = store.split_slots_for_budget(slab_budget)?;
    let chosen: usize = buckets.iter().sum();
    if chosen >= total_slices {
        return Ok(None);
    }
    Ok(Some(buckets))
}

/// What a GGUF load sets aside outside the expert slab. The parts that can
/// still be given up while the load is being fitted are the auto-enabled ANE
/// programs and the 4-bit copy of the whole LM head.
struct AneBudget {
    #[cfg(target_os = "linux")]
    ane_prefill: Option<Qwen4AnePrefill>,
    /// `base_resident_bytes` and the ANE programs.
    resident_bytes: u64,
    scratch_reserve: u64,
    #[cfg(target_os = "linux")]
    ane_pipe_scratch_reserve: u64,
    /// Every resident weight on the GPU, the planned draft head included.
    base_resident_bytes: u64,
    #[cfg(target_os = "linux")]
    ane_auto: bool,
    #[cfg(target_os = "linux")]
    draft_head: DraftHeadPlan,
}

impl AneBudget {
    fn drop_auto_ane(&mut self) -> bool {
        #[cfg(target_os = "linux")]
        if self.ane_auto && self.ane_prefill.is_some() {
            self.ane_prefill = None;
            self.resident_bytes = self.base_resident_bytes;
            self.scratch_reserve = self
                .scratch_reserve
                .saturating_sub(std::mem::take(&mut self.ane_pipe_scratch_reserve));
            return true;
        }
        false
    }

    /// Gives up the 4-bit copy of the whole LM head when the slab `buckets`
    /// holds fewer than 70% of the experts, for the shortlist or, where
    /// [`DraftHeadPlan::streaming`] refuses that, for the file's head. The bytes
    /// between the two leave the budget. Returns whether it did: the caller
    /// then plans the slab again, which turns them into expert slots.
    #[cfg(target_os = "linux")]
    fn downgrade_full_head(
        &mut self,
        store: &GgufExpertStore,
        buckets: &[usize],
        vocab: usize,
        cols: usize,
        narrow: bool,
    ) -> bool {
        let slots: usize = buckets.iter().sum();
        let all_slots = store.layers() * store.experts();
        if self.draft_head != DraftHeadPlan::Full
            || slots.saturating_mul(10) >= all_slots.saturating_mul(7)
        {
            return false;
        }
        let full = DraftHeadPlan::Full.bytes(vocab, cols);
        let room = ExpertRoom {
            free: store.slab_bytes(buckets).saturating_add(full),
            all_experts: store.total_expert_bytes(),
            min_slab: store.min_slab_bytes(),
        };
        self.draft_head = DraftHeadPlan::streaming(vocab, cols, narrow, room);
        let freed = full.saturating_sub(self.draft_head.bytes(vocab, cols));
        self.base_resident_bytes = self.base_resident_bytes.saturating_sub(freed);
        self.resident_bytes = self.resident_bytes.saturating_sub(freed);
        true
    }
}

fn plan_expert_slots(
    target: u64,
    experts: u64,
    other: u64,
    slices: u64,
    num_experts: usize,
    session: u64,
    fit_session: u64,
) -> Option<usize> {
    const GB: u64 = 1 << 30;
    let scratch = 5 * GB;
    if experts + other + scratch + fit_session <= target {
        return None;
    }
    let slice = experts / slices.max(1);
    let budget = target.saturating_sub(other + scratch + session);
    Some(((budget / slice.max(1)) as usize).max(2 * num_experts).min(slices as usize))
}

#[cfg(target_os = "linux")]
fn native_footprint_limit(
    ram: Option<u64>,
    limit: Option<u64>,
    heap: u64,
) -> Option<u64> {
    let target = ram.map_or(limit, |r| Some(footprint_target(r, limit)));
    let cap = cap_limit_to_working_set(u64::MAX, heap);
    if cap < target.unwrap_or(u64::MAX) { Some(cap) } else { limit }
}

#[allow(clippy::too_many_arguments)]
fn auto_expert_slots(
    ckpt: &Checkpoint,
    config: &Qwen4ExpConfig,
    storage: NgramStorage,
    load_mtp: bool,
    load_vision: bool,
    ram: Option<u64>,
    limit: Option<u64>,
    session: u64,
    fit_session: u64,
) -> Option<usize> {
    const GB: u64 = 1 << 30;
    let target = match (ram, limit) {
        (Some(ram), limit) => footprint_target(ram, limit),
        (None, Some(limit)) => limit,
        (None, None) => return None,
    };
    let (mut experts, mut other) = (0u64, 0u64);
    for name in ckpt.names() {
        let bytes = ckpt.meta(name)?.byte_len() as u64;
        if !load_mtp && name.starts_with(DIR_MTP_PREFIX) {
            continue;
        }
        if !load_vision
            && (name.starts_with(VISION_PREFIX) || name.starts_with(OMLX_VISION_PREFIX))
        {
            continue;
        }
        if (name.starts_with(DIR_PREFIX) || name.starts_with(DIR_OMLX_PREFIX))
            && (name.contains(".mlp.experts.") || name.contains(".mlp.switch_mlp."))
        {
            experts += bytes;
        } else if storage == NgramStorage::Paged
            && (name.contains("ngram_embedding.shard_")
                || name.contains("ngram_embedding.shards."))
        {
        } else {
            other += bytes;
        }
    }
    let slices = (config.num_hidden_layers * config.num_experts) as u64;
    let slice = experts / slices.max(1);
    let fit_session = if limit.is_some() { fit_session } else { 0 };
    let slots = plan_expert_slots(
        target,
        experts,
        other,
        slices,
        config.num_experts,
        session,
        fit_session,
    )?;
    eprintln!(
        "expert cache: a {:.1} GB footprint target ({}) holds {:.1} GB of resident weights, {:.1} GB for one full session and {} of {slices} experts ({:.1} of {:.1} GB); the rest is served from the checkpoint",
        target as f64 / GB as f64,
        match (ram, limit) {
            (Some(r), Some(l)) if l < footprint_target(r, None) =>
                format!("memory ceiling {:.1} GB", l as f64 / GB as f64),
            (Some(r), _) => format!(
                "{:.1} GB of memory less a {:.1} GB reserve",
                r as f64 / GB as f64,
                memory_reserve(r) as f64 / GB as f64
            ),
            (None, _) => "memory ceiling, the machine's memory unknown".into(),
        },
        other as f64 / GB as f64,
        session as f64 / GB as f64,
        slots,
        slots as f64 * slice as f64 / GB as f64,
        experts as f64 / GB as f64
    );
    if session > 0 {
        eprintln!(
            "expert cache: the session reserve costs {} slots ({:.1} GB); a shorter --max-seq keeps more experts resident",
            (session / slice.max(1)).min(slices),
            session as f64 / GB as f64
        );
    }
    Some(slots)
}

fn native_lru_share(
    requested: Option<f64>,
    uniform: bool,
    n_slots: usize,
    layers: usize,
    experts: usize,
) -> f64 {
    match requested {
        Some(req) => SlotPolicy::lru_share_for(req, experts, n_slots),
        None if uniform && n_slots < layers * experts => 1.0,
        None => SlotPolicy::lru_share_for(0.1, experts, n_slots),
    }
}

pub(super) fn compute_session_bytes_for(
    cfg: &Qwen4ExpConfig,
    mtp: bool,
    kv_format: KvFormat,
    cached_states: CachedStates,
    prefill_chunk: usize,
    capacity: usize,
    checkpoints: usize,
) -> Result<u64> {
    let capacity = round_capacity(capacity)?;
    let count =
        |kind: LayerType| cfg.layer_types.iter().filter(|t| **t == kind).count();
    let attn_layers = count(LayerType::FullAttention) + usize::from(mtp);
    let raw_keys = raw_key_bytes(qsa::raw_key_ring_rows(prefill_chunk));
    let caches = attn_layers.saturating_mul(
        attn_layer_bytes(cfg, kv_format, capacity).saturating_add(raw_keys),
    );
    let raw_tail =
        attn_layers.saturating_mul(raw_key_bytes(cfg.indexer.compress_ratio));
    let state = cfg.linear_num_value_heads
        * GDN_HEAD_DIM
        * GDN_HEAD_DIM
        * GDN_STATE_DTYPE.size();
    let state_snap = match cached_states {
        CachedStates::Exact => state,
        CachedStates::Int8 => state_codec_layer_bytes(
            cfg.linear_num_value_heads * GDN_HEAD_DIM,
            GDN_HEAD_DIM,
        ),
    };
    let conv =
        cfg.gdn_conv_channels() * (cfg.linear_conv_kernel_dim - 1) * DType::BF16.size();
    let ple = cfg
        .ple
        .as_ref()
        .map_or(0, |p| cfg.hc_width() * p.conv_state_len() * DType::BF16.size());
    let hidden = if mtp { cfg.hc_width() * DType::BF16.size() } else { 0 };
    let gdn_layers = count(LayerType::LinearAttention);
    let live = caches
        .saturating_add(
            gdn_layers.saturating_mul(state.saturating_add(conv.saturating_mul(2))),
        )
        .saturating_add(ple.saturating_mul(2))
        .saturating_add(hidden);
    let snapshot = gdn_layers
        .saturating_mul(state_snap.saturating_add(conv))
        .saturating_add(ple)
        .saturating_add(hidden)
        .saturating_add(raw_tail);
    let bytes = crate::engine::memory::with_snapshots(
        live as u64,
        snapshot as u64,
        checkpoints,
    );
    ensure!(bytes != u64::MAX, "Qwen4 session memory estimate overflow");
    Ok(bytes)
}

/// A session at its largest: all of it, and the second copy of the stores of
/// one attention layer that growing makes. Checkpoints count in the format they
/// are kept in, as in the plan: counted as FP32 where they are INT8, each would
/// take about 44 MiB of a Qwen4-35B-A3B context that nothing allocates.
pub(super) fn compute_session_peak(
    cfg: &Qwen4ExpConfig,
    mtp: bool,
    kv_format: KvFormat,
    cached_states: CachedStates,
    prefill_chunk: usize,
    capacity: usize,
    checkpoints: usize,
) -> Result<u64> {
    compute_session_bytes_for(
        cfg,
        mtp,
        kv_format,
        cached_states,
        prefill_chunk,
        capacity,
        checkpoints,
    )?
    .checked_add(attn_layer_bytes(cfg, kv_format, round_capacity(capacity)?) as u64)
    .context("Qwen4 session growth estimate overflow")
}

#[allow(clippy::too_many_arguments)]
fn compute_longest_context(
    cfg: &Qwen4ExpConfig,
    mtp: bool,
    kv_format: KvFormat,
    cached_states: CachedStates,
    prefill_chunk: usize,
    cap: usize,
    room: u64,
    checkpoints: usize,
) -> Result<usize> {
    let peak = |context: usize| {
        compute_session_peak(
            cfg,
            mtp,
            kv_format,
            cached_states,
            prefill_chunk,
            (context + LOOKAHEAD).min(MAX_SEQ),
            checkpoints,
        )
    };
    let mut context = cap;
    while context > 4096 && peak(context)? > room {
        let capacity = round_capacity((context + LOOKAHEAD).min(MAX_SEQ))?;
        context = capacity.saturating_sub(CAPACITY_STEP + LOOKAHEAD).max(4096);
    }
    Ok(context)
}

// --- GGUF loading helpers (reversing llama.cpp qwen4exp layout) ------------

fn f32s(g: &Gguf, name: &str) -> Result<(Vec<f32>, TensorInfo)> {
    let t = g.require(name)?.clone();
    ensure!(t.ty == GgmlType::F32, "{name} is {:?}, expected F32", t.ty);
    let raw = g.read_bytes(t.offset, t.bytes as usize)?;
    let vals = raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    Ok((vals, t))
}

fn exact_bf16(
    ctx: &MetalContext,
    v: &[f32],
    shape: &[usize],
    name: &str,
) -> Result<Tensor> {
    let b: Vec<bf16> = v.iter().map(|&x| bf16::from_f32(x)).collect();
    if let Some(i) = b.iter().zip(v).position(|(b, &x)| b.to_f32() != x) {
        bail!("{name}[{i}] = {} is not an exact bfloat16 value", v[i]);
    }
    Tensor::from_bytes(ctx, bytemuck::cast_slice(&b), shape, DType::BF16)
}

fn exact_bf16_weight(
    ctx: &MetalContext,
    v: &[f32],
    cols: usize,
    rows: usize,
) -> Result<QWeight> {
    let b: Vec<bf16> = v.iter().map(|&x| bf16::from_f32(x)).collect();
    if b.iter().zip(v).all(|(b, &x)| b.to_f32() == x) {
        QWeight::from_bytes(ctx, bytemuck::cast_slice(&b), GgmlType::Bf16, cols, rows)
    } else {
        QWeight::from_bytes(ctx, bytemuck::cast_slice(v), GgmlType::F32, cols, rows)
    }
}

fn unfold_norm(ctx: &MetalContext, g: &Gguf, name: &str) -> Result<Tensor> {
    let (v, _) = f32s(g, name)?;
    let w: Vec<f32> = v.iter().map(|&x| x - 1.0).collect();
    if let Some(i) = w.iter().zip(&v).position(|(&w, &x)| w + 1.0 != x) {
        bail!("{name}[{i}] does not unfold from 1 + w exactly");
    }
    exact_bf16(ctx, &w, &[w.len()], name)
}

fn tiled_of_grouped(h: usize, n_k: usize, r: usize) -> usize {
    (h % r) * n_k + h / r
}

fn regroup(src: &[u8], unit: usize, n_k: usize, r: usize, dst: &mut [u8]) {
    for h in 0..n_k * r {
        let s = tiled_of_grouped(h, n_k, r);
        dst[h * unit..(h + 1) * unit].copy_from_slice(&src[s * unit..(s + 1) * unit]);
    }
}

fn quantize_q8_0_row(src: &[f32], dst: &mut [u8]) {
    for (vals, blk) in src.chunks_exact(32).zip(dst.chunks_exact_mut(34)) {
        let amax = vals.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let d = f16::from_f32(amax / 127.0);
        let id = if d.to_f32() != 0.0 { 1.0 / d.to_f32() } else { 0.0 };
        blk[0..2].copy_from_slice(&d.to_le_bytes());
        for (i, &x) in vals.iter().enumerate() {
            blk[2 + i] = (x * id).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn regrouped(
    ctx: &MetalContext,
    g: &Gguf,
    name: &str,
    first_v_row: usize,
    head_rows: usize,
    n_k: usize,
    r: usize,
    columns: bool,
) -> Result<QWeight> {
    let t = g.require(name)?.clone();
    let raw = g.read_bytes(t.offset, t.bytes as usize)?;
    let rb = t.row_bytes();
    if columns {
        let cols = t.row_len();
        ensure!(head_rows * n_k * r == cols, "{name}: rows are not {} heads", n_k * r);
        if head_rows.is_multiple_of(t.ty.block_values()) {
            let unit = t.ty.row_bytes(head_rows)?;
            let mut out = vec![0u8; raw.len()];
            for (s, d) in raw.chunks_exact(rb).zip(out.chunks_exact_mut(rb)) {
                regroup(s, unit, n_k, r, d);
            }
            let buf = Tensor::from_bytes(ctx, &out, &[out.len()], DType::I8)?;
            return QWeight::new(buf, t.ty, cols, t.rows());
        }
        ensure!(
            cols.is_multiple_of(GgmlType::Q8_0.block_values()),
            "{name}: column count {cols} is not a multiple of 32"
        );
        let q8_rb = GgmlType::Q8_0.row_bytes(cols)?;
        let mut out = vec![0u8; t.rows() * q8_rb];
        out.par_chunks_exact_mut(q8_rb).zip(raw.par_chunks_exact(rb)).try_for_each(
            |(dst_row, src_row)| -> Result<()> {
                let mut f = vec![0f32; cols];
                crate::gguf::dequantize(t.ty, src_row, &mut f)?;
                let mut grouped = vec![0f32; cols];
                regroup(
                    bytemuck::cast_slice(&f),
                    4 * head_rows,
                    n_k,
                    r,
                    bytemuck::cast_slice_mut(&mut grouped),
                );
                quantize_q8_0_row(&grouped, dst_row);
                Ok(())
            },
        )?;
        let buf = Tensor::from_bytes(ctx, &out, &[out.len()], DType::I8)?;
        return QWeight::new(buf, GgmlType::Q8_0, cols, t.rows());
    }
    let mut out = raw.clone();
    let at = first_v_row * rb;
    ensure!(
        t.rows() == first_v_row + n_k * r * head_rows,
        "{name}: {} rows are not {first_v_row} + {} heads",
        t.rows(),
        n_k * r
    );
    regroup(&raw[at..], head_rows * rb, n_k, r, &mut out[at..]);
    let buf = Tensor::from_bytes(ctx, &out, &[out.len()], DType::I8)?;
    QWeight::new(buf, t.ty, t.row_len(), t.rows())
}

#[allow(clippy::too_many_arguments)]
fn regrouped_raw(
    ctx: &MetalContext,
    raw: &[u8],
    ty: GgmlType,
    cols: usize,
    rows: usize,
    row_bytes: usize,
    first_v_row: usize,
    head_rows: usize,
    n_k: usize,
    r: usize,
    name: &str,
) -> Result<QWeight> {
    ensure!(
        rows == first_v_row + n_k * r * head_rows,
        "{name}: {rows} rows are not {first_v_row} + {} heads",
        n_k * r
    );
    ensure!(raw.len() == rows * row_bytes, "{name}: byte length mismatch");
    let mut out = raw.to_vec();
    let at = first_v_row * row_bytes;
    regroup(&raw[at..], head_rows * row_bytes, n_k, r, &mut out[at..]);
    if ty == GgmlType::F32 {
        let vals: Vec<f32> = out
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        return exact_bf16_weight(ctx, &vals, cols, rows);
    }
    let buf = Tensor::from_bytes(ctx, &out, &[out.len()], DType::I8)?;
    QWeight::new(buf, ty, cols, rows)
}

fn regrouped_f32(
    g: &Gguf,
    name: &str,
    head: usize,
    n_k: usize,
    r: usize,
) -> Result<Vec<f32>> {
    let (v, _) = f32s(g, name)?;
    ensure!(v.len() == n_k * r * head, "{name} has {} values", v.len());
    let mut out = v.clone();
    regroup(
        bytemuck::cast_slice(&v),
        4 * head,
        n_k,
        r,
        bytemuck::cast_slice_mut(&mut out),
    );
    Ok(out)
}

fn conv_tap_major(
    ctx: &MetalContext,
    v: &[f32],
    channels: usize,
    taps: usize,
    name: &str,
    exact: bool,
) -> Result<Tensor> {
    ensure!(v.len() == channels * taps, "{name} has {} values", v.len());
    let mut t = vec![0f32; v.len()];
    for c in 0..channels {
        for k in 0..taps {
            t[k * channels + c] = v[c * taps + k];
        }
    }
    if exact {
        exact_bf16(ctx, &t, &[taps, channels], name)
    } else {
        let b: Vec<bf16> = t.iter().map(|&x| bf16::from_f32(x)).collect();
        Tensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&b),
            &[taps, channels],
            DType::BF16,
        )
    }
}

fn qweight_row_view(w: &QWeight, start_row: usize, rows: usize) -> Result<QWeight> {
    ensure!(
        start_row + rows <= w.rows,
        "row view {start_row}..{} past {}",
        start_row + rows,
        w.rows
    );
    let view = w.t.view(start_row * w.row_bytes, &[rows * w.row_bytes])?;
    let mut out = QWeight::new(view, w.ty, w.cols, rows)?;
    if let Some(ref lora) = w.lora {
        out.lora = lora.view_rows(start_row, rows)?;
    }
    Ok(out)
}

fn mapped_linear(m: &Mapped, names: &[&str]) -> Result<LinearWeights> {
    Ok(LinearWeights::Gguf(GgufLinear {
        parts: names.iter().map(|n| m.q(n)).collect::<Result<_>>()?,
    }))
}

fn open_ngram_table(source: &Path, ple: &PleConfig) -> Result<NgramTable> {
    if source.is_file() {
        let table = PagedTable::open_gguf(source, NGRAM_TABLE)?;
        ensure!(
            table.rows() >= ple.padded_vocab_size && table.width() == ple.head_dim(),
            "the n-gram table in {} is [{}, {}], expected [>={}, {}]",
            source.display(),
            table.rows(),
            table.width(),
            ple.padded_vocab_size,
            ple.head_dim()
        );
        return Ok(NgramTable::Paged(Arc::new(table)));
    }
    let theirs = Qwen4ExpConfig::from_model_dir(source)
        .with_context(|| format!("n-gram table checkpoint {}", source.display()))?;
    let t = theirs.ple.context("the n-gram table checkpoint has no PLE")?;
    ensure!(
        t.layer_multipliers == ple.layer_multipliers
            && t.head_vocab_sizes == ple.head_vocab_sizes
            && t.head_offsets == ple.head_offsets
            && t.padded_vocab_size == ple.padded_vocab_size
            && t.embed_dim == ple.embed_dim
            && t.heads_per_ngram == ple.heads_per_ngram,
        "the n-gram table at {} hashes differently from the GGUF",
        source.display()
    );
    ensure!(
        t.quantization.bits == PagedTable::BITS,
        "the n-gram table at {} is not {}-bit",
        source.display(),
        PagedTable::BITS
    );
    let ckpt = Checkpoint::open(source)?;
    let bases = ngram::shard_bases(
        &format!("model.language_model.layers.{}.ple.", t.layer),
        t.table_shards,
    );
    let table = PagedTable::open(&ckpt, &bases, t.quantization.group_size)?;
    ensure!(
        table.rows() == ple.padded_vocab_size && table.width() == ple.head_dim(),
        "the n-gram table is [{}, {}]",
        table.rows(),
        table.width()
    );
    Ok(NgramTable::Paged(Arc::new(table)))
}

/// Estimates extra GPU bytes allocated by load-time `Q8_0NaxTile16x32`
/// repacking of verified-safe dense projections (attention Q/K/V/O, indexer
/// Q/K, shared experts, PLE). Because the raw GGUF file stays mmapped, these
/// repacked copies add on top of the mapped file bytes.
fn gguf_repacked_q8_bytes(g: &Gguf, first_unused: usize) -> u64 {
    const REPACK_SUFFIXES: &[&str] = &[
        ".attn_q.weight",
        ".attn_k.weight",
        ".attn_v.weight",
        ".attn_output.weight",
        ".indexer.q_proj.weight",
        ".indexer.k_proj.weight",
        ".ffn_gate_shexp.weight",
        ".ffn_up_shexp.weight",
        ".ffn_down_shexp.weight",
        ".ple_key.weight",
        ".ple_value.weight",
    ];
    let mut bytes = 0u64;
    for t in &g.tensors {
        if t.ty != GgmlType::Q8_0 {
            continue;
        }
        if !block_index(&t.name).is_some_and(|il| il < first_unused) {
            continue;
        }
        if !REPACK_SUFFIXES.iter().any(|s| t.name.ends_with(s)) {
            continue;
        }
        let cols = t.row_len();
        let rows = t.rows();
        if cols < 32
            || !cols.is_multiple_of(32)
            || !crate::kernels::linear::repacked_q8_0_fits_i32(rows, cols)
        {
            continue;
        }
        if let Ok(n) = crate::kernels::glm53::repack_q8_0_nax_tile_bytes(cols, rows) {
            bytes = bytes.saturating_add(n as u64);
        }
    }
    bytes
}

struct GgufLoader<'a> {
    ctx: &'a MetalContext,
    g: &'a Gguf,
    m: &'a Mapped,
    cfg: &'a Qwen4ExpConfig,
    expert_cache: Option<&'a ExpertCache>,
    /// Repack verified-safe dense Q8_0 weights into `Q8_0NaxTile16x32`
    /// (`LILY_REPACK_Q8=1` / `--repack-q8`, Linux matrix-unit GPUs only).
    repack: bool,
    lora: Option<Rc<crate::lora::LoraSet>>,
}

impl GgufLoader<'_> {
    fn attach_lora(&self, name: &str, mut q: QWeight) -> Result<QWeight> {
        if let Some(ref lora) = self.lora {
            q.lora = lora.match_tensor(name, q.rows, q.cols)?;
        }
        Ok(q)
    }

    fn small_weight(&self, name: &str) -> Result<LinearWeights> {
        let (v, t) = f32s(self.g, name)?;
        let q = exact_bf16_weight(self.ctx, &v, t.row_len(), t.rows())?;
        Ok(LinearWeights::Gguf(GgufLinear { parts: vec![self.attach_lora(name, q)?] }))
    }
    /// Repacks `w` into `Q8_0NaxTile16x32` when repacking is enabled and `w`
    /// is an eligible whole Q8_0 tensor; otherwise returns `w` unchanged.
    /// Only call for weights that only ever go through standard dense
    /// linear dispatch (`gemm_q8_0_i8_sets` / `gemv_sets`); never for HC,
    /// GDN, expert, embedding, or `lm_head` weights.
    fn repack_if_eligible(&self, w: QWeight) -> Result<QWeight> {
        use crate::kernels::glm53::QWeightLayout;
        if !self.repack
            || w.ty != GgmlType::Q8_0
            || w.layout != QWeightLayout::RowMajor
            || w.cols < 32
            || !w.cols.is_multiple_of(32)
            || (w.cols / 32).checked_mul(34) != Some(w.row_bytes)
            || !crate::kernels::linear::repacked_q8_0_fits_i32(w.rows, w.cols)
        {
            return Ok(w);
        }
        let p = self.ctx.begin_concurrent()?;
        let dst = crate::kernels::glm53::repack_q8_0_nax_tile(self.ctx, &p, &w)?;
        p.commit_wait()?;
        Ok(dst)
    }

    /// [`mapped_linear`] with each part repacked when eligible.
    fn lin_repack(&self, names: &[&str]) -> Result<LinearWeights> {
        Ok(LinearWeights::Gguf(GgufLinear {
            parts: names
                .iter()
                .map(|n| self.repack_if_eligible(self.m.q(n)?))
                .collect::<Result<_>>()?,
        }))
    }
}

impl GgufLoader<'_> {
    fn hc(&self, prefix: &str, side: &str, inject: bool) -> Result<HcW> {
        let merged = format!("{prefix}{side}_down_inject.weight");
        let (down, inj) = if inject && self.g.tensor(&merged).is_some() {
            let di = self.m.q(&merged)?;
            let lr = self.cfg.hc_lowrank;
            let g = self.cfg.hc_count;
            let d = LinearWeights::Gguf(GgufLinear {
                parts: vec![qweight_row_view(&di, 0, lr)?],
            });
            let i = LinearWeights::Gguf(GgufLinear {
                parts: vec![qweight_row_view(&di, lr, g)?],
            });
            (d, Some(i))
        } else {
            let d = mapped_linear(self.m, &[&format!("{prefix}{side}_down.weight")])?;
            let i = if inject {
                Some(mapped_linear(
                    self.m,
                    &[&format!("{prefix}{side}_inject.weight")],
                )?)
            } else {
                None
            };
            (d, i)
        };
        Ok(HcW {
            norm: unfold_norm(
                self.ctx,
                self.g,
                &format!("{prefix}{side}_norm.weight"),
            )?,
            down,
            up: mapped_linear(self.m, &[&format!("{prefix}{side}_up.weight")])?,
            inject: inj,
        })
    }

    fn hc_with_norm(
        &self,
        prefix: &str,
        side: &str,
        norm_name: &str,
        inject: bool,
    ) -> Result<HcW> {
        let mut hc = self.hc(prefix, side, inject)?;
        if norm_name != format!("{prefix}{side}_norm.weight")
            && self.g.tensor(norm_name).is_some()
        {
            hc.norm = unfold_norm(self.ctx, self.g, norm_name)?;
        }
        Ok(hc)
    }

    fn gdn(&self, b: &str) -> Result<GdnW> {
        let c = self.cfg;
        let (n_k, n_v) = (c.linear_num_key_heads, c.linear_num_value_heads);
        let r = n_v / n_k;
        let dv = c.linear_value_head_dim;
        let qk = 2 * n_k * c.linear_key_head_dim;
        let conv_c = c.gdn_conv_channels();
        let merged_qkvz = format!("{b}attn_qkv_gate.weight");
        let (qkv, z) = if let Some(t) = self.g.tensor(&merged_qkvz).cloned() {
            let raw = self.g.read_bytes(t.offset, t.bytes as usize)?;
            let rb = t.row_bytes();
            let qkv_bytes = conv_c * rb;
            let qkv = regrouped_raw(
                self.ctx,
                &raw[..qkv_bytes],
                t.ty,
                t.row_len(),
                conv_c,
                rb,
                qk,
                dv,
                n_k,
                r,
                &merged_qkvz,
            )?;
            let z = regrouped_raw(
                self.ctx,
                &raw[qkv_bytes..],
                t.ty,
                t.row_len(),
                n_v * dv,
                rb,
                0,
                dv,
                n_k,
                r,
                &merged_qkvz,
            )?;
            (qkv, z)
        } else {
            let qkv = regrouped(
                self.ctx,
                self.g,
                &format!("{b}attn_qkv.weight"),
                qk,
                dv,
                n_k,
                r,
                false,
            )?;
            let z = regrouped(
                self.ctx,
                self.g,
                &format!("{b}attn_gate.weight"),
                0,
                dv,
                n_k,
                r,
                false,
            )?;
            (qkv, z)
        };
        let qkv = self.attach_lora(&format!("{b}attn_qkv.weight"), qkv)?;
        let z = self.attach_lora(&format!("{b}attn_gate.weight"), z)?;
        let out = self.attach_lora(
            &format!("{b}ssm_out.weight"),
            regrouped(
                self.ctx,
                self.g,
                &format!("{b}ssm_out.weight"),
                0,
                dv,
                n_k,
                r,
                true,
            )?,
        )?;
        let merged_ba = format!("{b}ssm_beta_alpha.weight");
        let (alpha, beta) = if let Some(t) = self.g.tensor(&merged_ba).cloned() {
            let raw = self.g.read_bytes(t.offset, t.bytes as usize)?;
            let rb = t.row_bytes();
            let half = n_v * rb;
            let beta = regrouped_raw(
                self.ctx,
                &raw[..half],
                t.ty,
                t.row_len(),
                n_v,
                rb,
                0,
                1,
                n_k,
                r,
                &merged_ba,
            )?;
            let alpha = regrouped_raw(
                self.ctx,
                &raw[half..],
                t.ty,
                t.row_len(),
                n_v,
                rb,
                0,
                1,
                n_k,
                r,
                &merged_ba,
            )?;
            (alpha, beta)
        } else {
            let ab = |name: &str| -> Result<QWeight> {
                let full = format!("{b}{name}.weight");
                let t = self.g.require(&full)?.clone();
                let raw = self.g.read_bytes(t.offset, t.bytes as usize)?;
                regrouped_raw(
                    self.ctx,
                    &raw,
                    t.ty,
                    t.row_len(),
                    n_v,
                    t.row_bytes(),
                    0,
                    1,
                    n_k,
                    r,
                    &full,
                )
            };
            (ab("ssm_alpha")?, ab("ssm_beta")?)
        };
        let alpha = self.attach_lora(&format!("{b}ssm_alpha.weight"), alpha)?;
        let beta = self.attach_lora(&format!("{b}ssm_beta.weight"), beta)?;
        let in_proj =
            LinearWeights::Gguf(GgufLinear { parts: vec![qkv, z, alpha, beta] });
        let (conv, _) = f32s(self.g, &format!("{b}ssm_conv1d.weight"))?;
        let taps = c.linear_conv_kernel_dim;
        let mut conv_g = conv.clone();
        regroup(
            bytemuck::cast_slice(&conv[qk * taps..]),
            4 * dv * taps,
            n_k,
            r,
            bytemuck::cast_slice_mut(&mut conv_g[qk * taps..]),
        );
        let a = regrouped_f32(self.g, &format!("{b}ssm_a"), 1, n_k, r)?;
        let a_log: Vec<f32> = a
            .iter()
            .map(|&a| {
                ensure!(a < 0.0, "{b}ssm_a holds {a}, not -exp(A_log)");
                Ok((-f64::from(a)).ln() as f32)
            })
            .collect::<Result<_>>()?;
        let dt = regrouped_f32(self.g, &format!("{b}ssm_dt.bias"), 1, n_k, r)?;
        let (norm_w, _) = f32s(self.g, &format!("{b}ssm_norm.weight"))?;
        Ok(GdnW {
            in_proj_qkv: in_proj.view_rows(0, conv_c)?,
            in_proj_z: in_proj.view_rows(conv_c, n_v * dv)?,
            in_proj_a: in_proj.view_rows(conv_c + n_v * dv, n_v)?,
            in_proj_b: in_proj.view_rows(conv_c + n_v * dv + n_v, n_v)?,
            in_proj,
            conv_w: conv_tap_major(
                self.ctx,
                &conv_g,
                conv_c,
                taps,
                "ssm_conv1d",
                true,
            )?,
            a_log: Tensor::from_f32(self.ctx, &a_log, &[n_v])?,
            dt_bias: exact_bf16(self.ctx, &dt, &[n_v], "ssm_dt.bias")?,
            norm_w: Tensor::from_f32(self.ctx, &norm_w, &[norm_w.len()])?,
            out_proj: LinearWeights::Gguf(GgufLinear { parts: vec![out] }),
        })
    }

    fn attn(&self, b: &str, names: &LayerNames) -> Result<AttnW> {
        let q_name =
            resolve_name_or_default(self.g, &names.q, &format!("{b}attn_q.weight"));
        let k_name =
            resolve_name_or_default(self.g, &names.k, &format!("{b}attn_k.weight"));
        let v_name =
            resolve_name_or_default(self.g, &names.v, &format!("{b}attn_v.weight"));
        let o_name = resolve_name_or_default(
            self.g,
            &names.o,
            &format!("{b}attn_output.weight"),
        );
        let qn_name = resolve_name_or_default(
            self.g,
            &names.q_norm,
            &format!("{b}attn_q_norm.weight"),
        );
        let kn_name = resolve_name_or_default(
            self.g,
            &names.k_norm,
            &format!("{b}attn_k_norm.weight"),
        );
        let qkv_proj = self.lin_repack(&[&q_name, &k_name, &v_name])?;
        let c = self.cfg;
        let q_rows = 2 * c.num_attention_heads * c.head_dim;
        let kv = c.num_key_value_heads * c.head_dim;
        let iq_name = format!("{b}indexer.q_proj.weight");
        let ik_name = format!("{b}indexer.k_proj.weight");
        let tq = self.g.require(&iq_name)?;
        let tk = self.g.require(&ik_name)?;
        let qk_proj = if tq.ty == tk.ty && tq.row_len() == tk.row_len() {
            let mut raw = Vec::with_capacity(usize::try_from(tq.bytes + tk.bytes)?);
            raw.extend_from_slice(&self.g.read_bytes(tq.offset, tq.bytes as usize)?);
            raw.extend_from_slice(&self.g.read_bytes(tk.offset, tk.bytes as usize)?);
            let mut q = QWeight::from_bytes(
                self.ctx,
                &raw,
                tq.ty,
                tq.row_len(),
                tq.rows() + tk.rows(),
            )?;
            if let Some(ref lora) = self.lora {
                q.lora = lora.match_fused(
                    &[(&iq_name, tq.rows()), (&ik_name, tk.rows())],
                    tq.row_len(),
                )?;
            }
            LinearWeights::Gguf(GgufLinear { parts: vec![self.repack_if_eligible(q)?] })
        } else {
            self.lin_repack(&[&iq_name, &ik_name])?
        };
        Ok(AttnW {
            q_proj: qkv_proj.view_rows(0, q_rows)?,
            k_proj: qkv_proj.view_rows(q_rows, kv)?,
            v_proj: qkv_proj.view_rows(q_rows + kv, kv)?,
            qkv_proj,
            q_norm: unfold_norm(self.ctx, self.g, &qn_name)?,
            k_norm: unfold_norm(self.ctx, self.g, &kn_name)?,
            o_proj: self.lin_repack(&[&o_name])?,
            indexer: IndexerW {
                qk_proj,
                q_norm: unfold_norm(
                    self.ctx,
                    self.g,
                    &format!("{b}indexer.q_norm.weight"),
                )?,
                k_norm: unfold_norm(
                    self.ctx,
                    self.g,
                    &format!("{b}indexer.k_norm.weight"),
                )?,
            },
        })
    }

    fn ffn(
        &self,
        b: &str,
        names: &LayerNames,
        cached_layer: Option<usize>,
    ) -> Result<Box<MoeWeights>> {
        let n = |s: &str| format!("{b}{s}.weight");
        let gate_up_proj =
            self.lin_repack(&[&n("ffn_gate_shexp"), &n("ffn_up_shexp")])?;
        let i = self.cfg.shared_expert_intermediate_size;
        let router_name =
            resolve_name_or_default(self.g, &names.router, &n("ffn_gate_inp"));
        let (expert_gate, expert_up, expert_down, slot_of, cache) =
            match (self.expert_cache, cached_layer) {
                (Some(cache), Some(layer)) => {
                    let (g, u, d, table) = cache.gguf_layer_weights(layer)?;
                    (
                        LinearWeights::Gguf(GgufLinear { parts: vec![g] }),
                        LinearWeights::Gguf(GgufLinear { parts: vec![u] }),
                        LinearWeights::Gguf(GgufLinear { parts: vec![d] }),
                        Some(table),
                        Some((cache.link(), layer)),
                    )
                }
                _ => {
                    let ge_name = resolve_name_or_default(
                        self.g,
                        &names.gate_exps,
                        &n("ffn_gate_exps"),
                    );
                    let ue_name = resolve_name_or_default(
                        self.g,
                        &names.up_exps,
                        &n("ffn_up_exps"),
                    );
                    let de_name = resolve_name_or_default(
                        self.g,
                        &names.down_exps,
                        &n("ffn_down_exps"),
                    );
                    (
                        mapped_linear(self.m, &[&ge_name])?,
                        mapped_linear(self.m, &[&ue_name])?,
                        mapped_linear(self.m, &[&de_name])?,
                        None,
                        None,
                    )
                }
            };
        let w = Box::new(MoeWeights {
            gate: self.small_weight(&router_name)?,
            expert_gate,
            expert_up,
            expert_down,
            slot_of,
            cache,
            ahead: None,
            shared: MlpWeights {
                gate_proj: gate_up_proj.view_rows(0, i)?,
                up_proj: gate_up_proj.view_rows(i, i)?,
                gate_up_proj,
                down_proj: self.lin_repack(&[&n("ffn_down_shexp")])?,
            },
            shared_gate: self.small_weight(&n("ffn_gate_inp_shexp"))?,
        });
        let (e, f, h) = (
            self.cfg.num_experts,
            self.cfg.moe_intermediate_size,
            self.cfg.hidden_size,
        );
        w.gate.expect_features(e, h, "router")?;
        if w.slot_of.is_some() {
            ensure!(
                w.expert_gate.in_features() == h
                    && w.expert_up.in_features() == h
                    && w.expert_gate.out_features().is_multiple_of(f)
                    && w.expert_up.out_features() == w.expert_gate.out_features()
                    && w.expert_down.out_features().is_multiple_of(h)
                    && w.expert_down.in_features() >= f
                    && w.expert_gate.out_features() / f
                        == w.expert_down.out_features() / h,
                "cached GGUF expert slab dimensions inconsistent"
            );
        } else {
            w.expert_gate.expect_features(e * f, h, "expert gate")?;
            w.expert_up.expect_features(e * f, h, "expert up")?;
            ensure!(
                w.expert_down.out_features() == e * h
                    && w.expert_down.in_features() >= f,
                "expert down is [{}, {}]",
                w.expert_down.out_features(),
                w.expert_down.in_features()
            );
        }
        w.shared_gate.expect_features(1, h, "shared expert gate")?;
        Ok(w)
    }

    fn ple(&self, b: &str, table: NgramTable) -> Result<PleW> {
        let n = |s: &str| format!("{b}{s}.weight");
        let conv_name = n("ple_conv1d");
        let conv_t = self.g.require(&conv_name)?.clone();
        let conv = self.g.read_rows_f32(&conv_t, 0..conv_t.rows())?;
        let ple = self.cfg.ple.as_ref().context("PLE layer without PLE config")?;
        Ok(PleW {
            table,
            key_proj: self.lin_repack(&[&n("ple_key")])?,
            value_proj: self.lin_repack(&[&n("ple_value")])?,
            norm_key: unfold_norm(self.ctx, self.g, &n("ple_norm_key"))?,
            norm_query: unfold_norm(self.ctx, self.g, &n("ple_norm_query"))?,
            norm_conv: unfold_norm(self.ctx, self.g, &n("ple_norm_conv"))?,
            conv_w: conv_tap_major(
                self.ctx,
                &conv,
                self.cfg.hc_width(),
                ple.conv_kernel_size,
                "ple_conv1d",
                conv_t.ty == GgmlType::F32,
            )?,
        })
    }

    fn mtp(&self, il: usize) -> Result<MtpW> {
        let b = format!("blk.{il}.");
        let h = self.cfg.hidden_size;
        let eh = self.m.q(&format!("{b}nextn.eh_proj.weight"))?;
        ensure!(
            eh.cols == 2 * h && eh.rows == h,
            "eh_proj is [{}, {}]",
            eh.rows,
            eh.cols
        );
        let half = eh.ty.row_bytes(h)?;
        let column_view = |at: usize| -> Result<LinearWeights> {
            Ok(LinearWeights::Gguf(GgufLinear {
                parts: vec![QWeight {
                    t: eh.t.view(at, &[eh.t.numel() - at])?,
                    ty: eh.ty,
                    cols: h,
                    rows: h,
                    row_bytes: eh.row_bytes,
                    layout: eh.layout,
                    mlx: None,
                    lora: None,
                    reduction: eh.reduction,
                }],
            }))
        };
        let d = |suffix: &str| format!("{b}{suffix}");
        let names = LayerNames {
            attn_norm: d("hc_attn_norm.weight"),
            q: d("attn_q.weight"),
            k: d("attn_k.weight"),
            v: d("attn_v.weight"),
            o: d("attn_output.weight"),
            q_norm: d("attn_q_norm.weight"),
            k_norm: d("attn_k_norm.weight"),
            ffn_norm: d("hc_ffn_norm.weight"),
            router: d("ffn_gate_inp.weight"),
            gate_exps: d("ffn_gate_exps.weight"),
            up_exps: d("ffn_up_exps.weight"),
            down_exps: d("ffn_down_exps.weight"),
        };
        let layer = LayerW {
            ple: None,
            attn_hc: self.hc(&b, "hc_attn", true)?,
            mixer: MixerW::Attn(Box::new(self.attn(&b, &names)?)),
            mlp_hc: self.hc(&b, "hc_ffn", true)?,
            ffn: LendableMoe::new(self.ffn(&b, &names, None)?),
        };
        Ok(MtpW {
            norm_embedding: unfold_norm(
                self.ctx,
                self.g,
                &format!("{b}nextn.enorm.weight"),
            )?,
            norm_hidden: unfold_norm(
                self.ctx,
                self.g,
                &format!("{b}nextn.hnorm.weight"),
            )?,
            fc_embedding: column_view(0)?,
            fc_hidden: column_view(half)?,
            layer,
            mixer: self.hc(&b, "nextn.hc_head", false)?,
            lm_head: None,
            shortlist: None,
        })
    }
}

// --- safetensors directory loading (Lily affine-v1 & oMLX affine) ----------

const DIR_PREFIX: &str = "model.language_model.";
const DIR_OMLX_PREFIX: &str = "language_model.model.";
const DIR_OMLX_LM_HEAD: &str = "language_model.lm_head";
const DIR_MTP_PREFIX: &str = "mtp.";
const DIR_MTP_LM_HEAD: &str = "mtp.lm_head";
const DIR_SKIP_PREFIXES_LILY: &[&str] = &[VISION_PREFIX, DIR_MTP_PREFIX];
const DIR_SKIP_PREFIXES_LILY_WITH_VISION: &[&str] = &[DIR_MTP_PREFIX];
const DIR_SKIP_PREFIXES_OMLX: &[&str] = &[OMLX_VISION_PREFIX, DIR_MTP_PREFIX];

/// Expected affine bit width for Lily `qwen4_exp-affine-v1` projections
/// (mirrors `src/qwen4exp/weights.rs` with zero dependency on that module).
fn dir_expected_bits(storage: StoragePolicy, bases: &[&str]) -> usize {
    let fixed_q8 = bases.len() == 1 && {
        let b = bases[0];
        b.ends_with(".mlp.gate")
            || b.ends_with(".mlp.shared_expert_gate")
            || b.ends_with(".input_mix_weight_down")
            || b.ends_with(".input_mix_weight_up")
            || b.ends_with(".block_inject_weight")
            || b.ends_with(".ple.key_proj")
            || b.ends_with(".ple.value_proj")
            || b.ends_with(".indexer.index_qk_proj")
            || b == "mtp.fc_embedding"
            || b == "mtp.fc_hidden"
    };
    if fixed_q8 {
        return 8;
    }
    let first = bases.first().and_then(|b| dir_q8_group(b));
    match first {
        Some(g) if bases.iter().all(|b| dir_q8_group(b) == Some(g)) => {
            if bases.iter().all(|b| b.starts_with(DIR_MTP_PREFIX)) {
                storage.draft_bits(g)
            } else {
                storage.bits(g)
            }
        }
        _ => 4,
    }
}

fn dir_q8_group(base: &str) -> Option<Q8Group> {
    const SUFFIXES: &[(&str, Q8Group)] = &[
        (".self_attn.q_proj", Q8Group::Attn),
        (".self_attn.k_proj", Q8Group::Attn),
        (".self_attn.v_proj", Q8Group::Attn),
        (".self_attn.o_proj", Q8Group::Attn),
        (".linear_attn.in_proj_qkv", Q8Group::Gdn),
        (".linear_attn.in_proj_z", Q8Group::Gdn),
        (".linear_attn.in_proj_a", Q8Group::Gdn),
        (".linear_attn.in_proj_b", Q8Group::Gdn),
        (".linear_attn.out_proj", Q8Group::Gdn),
        (".mlp.shared_expert.gate_proj", Q8Group::Shared),
        (".mlp.shared_expert.up_proj", Q8Group::Shared),
        (".mlp.shared_expert.down_proj", Q8Group::Shared),
    ];
    if base == "lm_head" || base == DIR_MTP_LM_HEAD {
        return Some(Q8Group::Head);
    }
    if base.strip_prefix(DIR_PREFIX) == Some("embed_tokens") {
        return Some(Q8Group::Embed);
    }
    SUFFIXES.iter().find(|(s, _)| base.ends_with(s)).map(|&(_, g)| g)
}

fn dir_load_hc(
    loader: &Loader<'_>,
    p: &str,
    config: &Qwen4ExpConfig,
    with_inject: bool,
) -> Result<HcW> {
    let wide = config.hc_width();
    let norm = loader.tensor(&format!("{p}hc_norm.weight"))?;
    expect_shape(&norm, &[wide], "hc_norm")?;
    let down = loader.linear(&[&format!("{p}input_mix_weight_down")], wide)?;
    down.expect_features(config.hc_lowrank, wide, "input_mix_weight_down")?;
    let up = loader.linear(&[&format!("{p}input_mix_weight_up")], config.hc_lowrank)?;
    up.expect_features(wide, config.hc_lowrank, "input_mix_weight_up")?;
    let inject = if with_inject {
        let w = loader.linear(&[&format!("{p}block_inject_weight")], wide)?;
        w.expect_features(config.hc_count, wide, "block_inject_weight")?;
        Some(w)
    } else {
        None
    };
    for (label, w) in [
        ("input_mix_weight_down", Some(&down)),
        ("input_mix_weight_up", Some(&up)),
        ("block_inject_weight", inject.as_ref()),
    ] {
        if let Some(Ok(a)) = w.map(LinearWeights::affine) {
            ensure!(
                a.mode() == QuantMode::Affine,
                "{label}: hyper-connection weights require affine quantization, got {:?}",
                a.mode()
            );
        }
    }
    Ok(HcW { norm, down, up, inject })
}

fn dir_load_mlp(
    loader: &Loader<'_>,
    prefix: &str,
    h: usize,
    i: usize,
) -> Result<MlpWeights> {
    let gate_up_proj = loader
        .linear(&[&format!("{prefix}gate_proj"), &format!("{prefix}up_proj")], h)?;
    gate_up_proj.expect_features(2 * i, h, "shared gate_up_proj")?;
    let gate_proj = gate_up_proj.view_rows(0, i)?;
    let up_proj = gate_up_proj.view_rows(i, i)?;
    let down_proj = loader.linear(&[&format!("{prefix}down_proj")], i)?;
    down_proj.expect_features(h, i, "shared down_proj")?;
    Ok(MlpWeights { gate_up_proj, gate_proj, up_proj, down_proj })
}

fn dir_load_ffn(
    loader: &Loader<'_>,
    p: &str,
    config: &Qwen4ExpConfig,
    cache: Option<(&ExpertCache, usize)>,
) -> Result<Box<MoeWeights>> {
    let h = config.hidden_size;
    let (e, i) = (config.num_experts, config.moe_intermediate_size);
    let gate_base = format!("{p}mlp.gate");
    let gate = if config.checkpoint_layout == CheckpointLayout::Omlx
        && loader.checkpoint().meta(&format!("{gate_base}.scales")).is_none()
    {
        loader.linear_bf16(&gate_base, e, h)?
    } else {
        let gate = loader.linear(&[&gate_base], h)?;
        gate.expect_features(e, h, "router gate")?;
        gate
    };
    let experts_dir = if config.checkpoint_layout == CheckpointLayout::Omlx {
        "switch_mlp"
    } else {
        "experts"
    };
    let (expert_gate, expert_up, expert_down, slot_of, cache_link) = match cache {
        Some((cache, layer)) => {
            for name in ["gate_proj", "up_proj", "down_proj"] {
                for suffix in ["weight", "scales", "biases"] {
                    loader.mark_consumed(&format!(
                        "{p}mlp.{experts_dir}.{name}.{suffix}"
                    ));
                }
            }
            let (g, u, d, t) = cache.layer_weights(layer)?;
            (
                LinearWeights::Affine(g),
                LinearWeights::Affine(u),
                LinearWeights::Affine(d),
                Some(t),
                Some((cache.link(), layer)),
            )
        }
        None => {
            let expert_gate =
                loader.linear(&[&format!("{p}mlp.{experts_dir}.gate_proj")], h)?;
            expert_gate.expect_features(e * i, h, "expert gate_proj")?;
            let expert_up =
                loader.linear(&[&format!("{p}mlp.{experts_dir}.up_proj")], h)?;
            expert_up.expect_features(e * i, h, "expert up_proj")?;
            let expert_down =
                loader.linear(&[&format!("{p}mlp.{experts_dir}.down_proj")], i)?;
            expert_down.expect_features(e * h, i, "expert down_proj")?;
            for (label, w) in [
                ("expert gate_proj", &expert_gate),
                ("expert up_proj", &expert_up),
                ("expert down_proj", &expert_down),
            ] {
                if let Ok(a) = w.affine() {
                    ensure!(
                        a.mode() == QuantMode::Affine,
                        "{label}: MoE experts require affine quantization, got {:?}",
                        a.mode()
                    );
                    #[cfg(not(target_os = "linux"))]
                    ensure!(
                        a.bits == 4,
                        "{label}: {}-bit affine experts are supported on Linux Vulkan only",
                        a.bits
                    );
                }
            }
            (expert_gate, expert_up, expert_down, None, None)
        }
    };
    let shared = dir_load_mlp(
        loader,
        &format!("{p}mlp.shared_expert."),
        h,
        config.shared_expert_intermediate_size,
    )?;
    let shared_gate = loader.linear(&[&format!("{p}mlp.shared_expert_gate")], h)?;
    shared_gate.expect_features(1, h, "shared_expert_gate")?;
    Ok(Box::new(MoeWeights {
        gate,
        expert_gate,
        expert_up,
        expert_down,
        slot_of,
        cache: cache_link,
        ahead: None,
        shared,
        shared_gate,
    }))
}

fn dir_load_gdn(loader: &Loader<'_>, p: &str, config: &Qwen4ExpConfig) -> Result<GdnW> {
    let h = config.hidden_size;
    let la = format!("{p}linear_attn.");
    let heads = config.linear_num_value_heads;
    let dim_v = heads * config.linear_value_head_dim;
    let conv_c = config.gdn_conv_channels();
    let in_proj = loader.linear(
        &[
            &format!("{la}in_proj_qkv"),
            &format!("{la}in_proj_z"),
            &format!("{la}in_proj_a"),
            &format!("{la}in_proj_b"),
        ],
        h,
    )?;
    in_proj.expect_features(conv_c + dim_v + 2 * heads, h, "in_proj")?;
    let in_proj_qkv = in_proj.view_rows(0, conv_c)?;
    let in_proj_z = in_proj.view_rows(conv_c, dim_v)?;
    let in_proj_a = in_proj.view_rows(conv_c + dim_v, heads)?;
    let in_proj_b = in_proj.view_rows(conv_c + dim_v + heads, heads)?;
    let conv_w = loader.conv_weight(&format!("{la}conv1d.weight"))?;
    let a_log = loader.tensor_f32(&format!("{la}A_log"))?;
    let dt_bias = loader.tensor(&format!("{la}dt_bias"))?;
    let norm_w = loader.tensor_f32(&format!("{la}norm.weight"))?;
    let out_proj = loader.linear(&[&format!("{la}out_proj")], dim_v)?;
    expect_shape(&conv_w, &[config.linear_conv_kernel_dim, conv_c], "conv_w")?;
    expect_shape(&a_log, &[heads], "A_log")?;
    expect_shape(&dt_bias, &[heads], "dt_bias")?;
    expect_shape(&norm_w, &[config.linear_value_head_dim], "gdn norm")?;
    out_proj.expect_features(h, dim_v, "out_proj")?;
    Ok(GdnW {
        in_proj,
        in_proj_qkv,
        in_proj_z,
        in_proj_a,
        in_proj_b,
        conv_w,
        a_log,
        dt_bias,
        norm_w,
        out_proj,
    })
}

fn dir_load_attn(
    loader: &Loader<'_>,
    p: &str,
    config: &Qwen4ExpConfig,
) -> Result<AttnW> {
    let h = config.hidden_size;
    let sa = format!("{p}self_attn.");
    let (hd, nq, nkv) =
        (config.head_dim, config.num_attention_heads, config.num_key_value_heads);
    let q_rows = 2 * nq * hd;
    let qkv_proj = loader.linear(
        &[&format!("{sa}q_proj"), &format!("{sa}k_proj"), &format!("{sa}v_proj")],
        h,
    )?;
    qkv_proj.expect_features(q_rows + 2 * nkv * hd, h, "qkv_proj")?;
    let q_proj = qkv_proj.view_rows(0, q_rows)?;
    let k_proj = qkv_proj.view_rows(q_rows, nkv * hd)?;
    let v_proj = qkv_proj.view_rows(q_rows + nkv * hd, nkv * hd)?;
    let q_norm = loader.tensor(&format!("{sa}q_norm.weight"))?;
    let k_norm = loader.tensor(&format!("{sa}k_norm.weight"))?;
    let o_proj = loader.linear(&[&format!("{sa}o_proj")], nq * hd)?;
    expect_shape(&q_norm, &[hd], "q_norm")?;
    expect_shape(&k_norm, &[hd], "k_norm")?;
    o_proj.expect_features(h, nq * hd, "o_proj")?;

    let ix = format!("{sa}indexer.");
    let idx = &config.indexer;
    let qk_proj = loader.linear(&[&format!("{ix}index_qk_proj")], h)?;
    qk_proj.expect_features((idx.n_heads + 1) * idx.head_dim, h, "index_qk_proj")?;
    let iq_norm = loader.tensor(&format!("{ix}q_layernorm.weight"))?;
    let ik_norm = loader.tensor(&format!("{ix}k_layernorm.weight"))?;
    expect_shape(&iq_norm, &[idx.head_dim], "indexer q_layernorm")?;
    expect_shape(&ik_norm, &[idx.head_dim], "indexer k_layernorm")?;
    Ok(AttnW {
        qkv_proj,
        q_proj,
        k_proj,
        v_proj,
        q_norm,
        k_norm,
        o_proj,
        indexer: IndexerW { qk_proj, q_norm: iq_norm, k_norm: ik_norm },
    })
}

fn dir_load_ple(
    loader: &Loader<'_>,
    p: &str,
    layout: CheckpointLayout,
    h: usize,
    wide: usize,
    ple: &mut PleConfig,
    storage: NgramStorage,
) -> Result<PleW> {
    let pp = format!("{p}ple.");
    let shard_names =
        ngram::detect_shard_bases(loader.checkpoint(), &pp, ple.table_shards);
    if layout == CheckpointLayout::Omlx {
        let multipliers = loader.read_i64_as_u64(
            &format!("{pp}ple_embedding.layer_multipliers"),
            ple.ngram_size,
        )?;
        let offsets = loader.read_i64_as_u64(
            &format!("{pp}ple_embedding.ngram_heads_offsets"),
            ple.ngram_heads(),
        )?;
        let vocab_sizes = loader.read_i64_as_u64(
            &format!("{pp}ple_embedding.ngram_heads_vocab_sizes"),
            ple.ngram_heads(),
        )?;
        loader.check_weight_scale_one(&format!(
            "{pp}ple_embedding.ngram_embedding.weight_scale"
        ))?;
        let head_dim = ple.head_dim();
        let mut total_rows = 0usize;
        let mut table_bits = None;
        let mut table_gs = None;
        for base in &shard_names {
            let wm = loader
                .checkpoint()
                .meta(&format!("{base}.weight"))
                .with_context(|| format!("{base}.weight missing"))?;
            let sm = loader
                .checkpoint()
                .meta(&format!("{base}.scales"))
                .with_context(|| format!("{base}.scales missing"))?;
            ensure!(
                wm.shape.len() == 2
                    && sm.shape.len() == 2
                    && wm.shape[0] == sm.shape[0],
                "{base}: unexpected n-gram shard shapes {:?} / {:?}",
                wm.shape,
                sm.shape
            );
            total_rows += wm.shape[0];
            let cols = wm.shape[1];
            let scols = sm.shape[1];
            let b = infer_affine_bits(cols, head_dim).with_context(|| {
                format!(
                    "{base}: cannot infer n-gram bit width from cols={cols}, head_dim={head_dim}"
                )
            })?;
            ensure!(
                scols > 0 && head_dim.is_multiple_of(scols),
                "{base}: cannot infer n-gram group size from scales cols={scols}, head_dim={head_dim}"
            );
            let gs = head_dim / scols;
            ensure!(
                gs.is_power_of_two() && gs >= 8,
                "{base}: n-gram group size {gs} must be a power of 2 >= 8"
            );
            ensure!(
                table_bits.is_none_or(|x| x == b) && table_gs.is_none_or(|x| x == gs),
                "{base}: n-gram shard quant ({b}b, gs={gs}) differs from earlier shard"
            );
            table_bits = Some(b);
            table_gs = Some(gs);
        }
        for (head_idx, (&off, &sz)) in
            offsets.iter().zip(vocab_sizes.iter()).enumerate()
        {
            ensure!(
                off.checked_add(sz).is_some_and(|end| end <= total_rows as u64),
                "PLE head {head_idx} range [{off}..+{sz}] exceeds n-gram table rows {total_rows}"
            );
        }
        ple.layer_multipliers = multipliers;
        ple.head_offsets = offsets;
        ple.head_vocab_sizes = vocab_sizes;
        ple.padded_vocab_size = total_rows;
        ple.quantization = crate::config::QuantizationConfig {
            group_size: table_gs.context("n-gram table has no shards")?,
            bits: table_bits.context("n-gram table has no shards")?,
        };
    }
    let table = match storage {
        NgramStorage::Resident => {
            let shard_refs: Vec<&str> =
                shard_names.iter().map(String::as_str).collect();
            let table = loader.linear_grouped_native(
                &shard_refs,
                ple.head_dim(),
                ple.quantization.group_size,
            )?;
            table.expect_features(
                ple.padded_vocab_size,
                ple.head_dim(),
                "ngram table",
            )?;
            let LinearWeights::Affine(table) = table else {
                bail!("the resident n-gram table is affine");
            };
            ensure!(
                table.bits == ple.quantization.bits,
                "ngram table bit width mismatch"
            );
            NgramTable::Resident(Box::new(table))
        }
        NgramStorage::Paged => {
            ensure!(
                matches!(ple.quantization.bits, 2 | 3 | 4 | 5 | 6 | 8),
                "paged n-gram table supports 2/3/4/5/6/8-bit tables only, got {}",
                ple.quantization.bits
            );
            for base in &shard_names {
                loader.mark_consumed(&format!("{base}.weight"));
                loader.mark_consumed(&format!("{base}.scales"));
                loader.mark_consumed(&format!("{base}.biases"));
            }
            let table = PagedTable::open(
                loader.checkpoint(),
                &shard_names,
                ple.quantization.group_size,
            )?;
            ensure!(
                table.affine_bits() == Some(ple.quantization.bits),
                "paged n-gram table bit width {:?} != expected {}",
                table.affine_bits(),
                ple.quantization.bits
            );
            ensure!(
                table.rows() == ple.padded_vocab_size
                    && table.width() == ple.head_dim(),
                "ngram table is [{}, {}], expected [{}, {}]",
                table.rows(),
                table.width(),
                ple.padded_vocab_size,
                ple.head_dim()
            );
            NgramTable::Paged(Arc::new(table))
        }
    };
    let key_proj = loader.linear(&[&format!("{pp}key_proj")], ple.embed_dim)?;
    key_proj.expect_features(wide, ple.embed_dim, "ple key_proj")?;
    let value_proj = loader.linear(&[&format!("{pp}value_proj")], ple.embed_dim)?;
    value_proj.expect_features(h, ple.embed_dim, "ple value_proj")?;
    let norm_key = loader.tensor(&format!("{pp}norm_key.weight"))?;
    let norm_query = loader.tensor(&format!("{pp}norm_query.weight"))?;
    let norm_conv = loader.tensor(&format!("{pp}norm_conv.weight"))?;
    for (name, t) in [
        ("norm_key", &norm_key),
        ("norm_query", &norm_query),
        ("norm_conv", &norm_conv),
    ] {
        expect_shape(t, &[wide], name)?;
    }
    let conv_w = loader.conv_weight(&format!("{pp}conv1d.weight"))?;
    expect_shape(&conv_w, &[ple.conv_kernel_size, wide], "ple conv_w")?;
    Ok(PleW { table, key_proj, value_proj, norm_key, norm_query, norm_conv, conv_w })
}

fn dir_load_mtp(loader: &Loader<'_>, config: &Qwen4ExpConfig) -> Result<MtpW> {
    let h = config.hidden_size;
    let wide = config.hc_width();
    let norm_embedding =
        loader.tensor(&format!("{DIR_MTP_PREFIX}pre_fc_norm_embedding.weight"))?;
    expect_shape(&norm_embedding, &[h], "mtp pre_fc_norm_embedding")?;
    let norm_hidden =
        loader.tensor(&format!("{DIR_MTP_PREFIX}pre_fc_norm_hidden.weight"))?;
    expect_shape(&norm_hidden, &[wide], "mtp pre_fc_norm_hidden")?;
    let fc_embedding = loader.linear(&[&format!("{DIR_MTP_PREFIX}fc_embedding")], h)?;
    fc_embedding.expect_features(h, h, "mtp fc_embedding")?;
    let fc_hidden = loader.linear(&[&format!("{DIR_MTP_PREFIX}fc_hidden")], h)?;
    fc_hidden.expect_features(h, h, "mtp fc_hidden")?;
    let p = format!("{DIR_MTP_PREFIX}layers.0.");
    let attn_hc =
        dir_load_hc(loader, &format!("{p}attn_hyper_connection."), config, true)?;
    let mixer_w = MixerW::Attn(Box::new(dir_load_attn(loader, &p, config)?));
    let mlp_hc =
        dir_load_hc(loader, &format!("{p}mlp_hyper_connection."), config, true)?;
    let ffn = dir_load_ffn(loader, &p, config, None)?;
    let mixer = dir_load_hc(
        loader,
        &format!("{DIR_MTP_PREFIX}hyper_connection_mixer."),
        config,
        false,
    )?;
    let lm_head = if config.storage.draft_head_copy() {
        let w = loader.linear(&[DIR_MTP_LM_HEAD], h)?;
        w.expect_features(config.vocab_size, h, "mtp lm_head")?;
        Some(w)
    } else {
        None
    };
    Ok(MtpW {
        norm_embedding,
        norm_hidden,
        fc_embedding,
        fc_hidden,
        layer: LayerW {
            ple: None,
            attn_hc,
            mixer: mixer_w,
            mlp_hc,
            ffn: LendableMoe::new(ffn),
        },
        mixer,
        lm_head,
        shortlist: None,
    })
}

impl Qwen4ExpGraphExec {
    /// Opens and zero-copy maps a Qwen4 GGUF (`qwen4exp` / `qwen4_exp` /
    /// `qwen4_moe`) using the validated [`ModelGraphSpec`].
    #[allow(dead_code)]
    pub(crate) fn load_gguf(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
    ) -> Result<Self> {
        let kv_format = kv_format_from_env()?.unwrap_or_default();
        let options = LoadOptions { kv_format, ..LoadOptions::default() };
        Self::load_gguf_for_options(ctx, gguf, spec, max_seq, &options)
    }

    /// [`Self::load_gguf`] with explicit K/V cache format and optional n-gram
    /// table checkpoint path.
    #[allow(dead_code)]
    pub(crate) fn load_gguf_with_options(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
        kv_format: KvFormat,
        ngram_checkpoint: Option<&Path>,
    ) -> Result<Self> {
        let options = LoadOptions {
            kv_format,
            ngram_checkpoint: ngram_checkpoint.map(Path::to_path_buf),
            ..LoadOptions::default()
        };
        Self::load_gguf_for_options(ctx, gguf, spec, max_seq, &options)
    }

    /// Opens and zero-copy maps a Qwen4 GGUF honoring [`LoadOptions`]
    /// (`kv_format`, `ngram_checkpoint`, `mtp_drafts`, `dflash2`,
    /// `memory_limit`, `session_checkpoints`, `repack_q8`), plus Linux ANE
    /// prefill when enabled and available.
    pub(crate) fn load_gguf_for_options(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
        options: &LoadOptions,
    ) -> Result<Self> {
        ensure!(
            matches!(
                spec.arch_family.as_str(),
                QWEN4EXP_GGUF_ARCH | "qwen4_exp" | "qwen4_moe"
            ),
            "Qwen4ExpGraphExec expected arch_family qwen4exp/qwen4_exp/qwen4_moe, got {:?}",
            spec.arch_family
        );
        let mut cfg = config_from_gguf(gguf)?;
        ensure!(
            spec.dims.num_layers == cfg.num_hidden_layers
                && spec.layer_schedule.len() == cfg.num_hidden_layers,
            "spec layer count ({} / schedule {}) does not match GGUF block_count {}",
            spec.dims.num_layers,
            spec.layer_schedule.len(),
            cfg.num_hidden_layers
        );
        ensure!(
            spec.dims.hidden_size == cfg.hidden_size
                && spec.dims.vocab_size == cfg.vocab_size,
            "spec dims (hidden={}, vocab={}) do not match GGUF (hidden={}, vocab={})",
            spec.dims.hidden_size,
            spec.dims.vocab_size,
            cfg.hidden_size,
            cfg.vocab_size
        );
        ensure!(
            spec.dims.num_attention_heads == cfg.num_attention_heads,
            "spec num_attention_heads {} does not match GGUF {}",
            spec.dims.num_attention_heads,
            cfg.num_attention_heads
        );
        ensure!(
            cfg.linear_key_head_dim == GDN_HEAD_DIM
                && cfg.linear_value_head_dim == GDN_HEAD_DIM,
            "GDN head dim {} unsupported (kernel expects {GDN_HEAD_DIM})",
            cfg.linear_key_head_dim
        );
        ensure!(
            cfg.indexer.head_dim == INDEXER_D,
            "indexer head dim {} unsupported (kernel expects {INDEXER_D})",
            cfg.indexer.head_dim
        );

        let mmproj_path = if options.vision == VisionMode::Off {
            ensure!(
                options.mmproj.is_none(),
                "--mmproj cannot be combined with --vision off"
            );
            None
        } else {
            resolve_mmproj(&gguf.path, cfg.hidden_size, options.mmproj.as_deref())?
        };
        let mmproj_gguf = if let Some(ref mp) = mmproj_path {
            let mm = Gguf::open(mp)
                .with_context(|| format!("opening mmproj {}", mp.display()))?;
            cfg.vision = Some(vision_config_from_mmproj(&mm, gguf, cfg.hidden_size)?);
            cfg.validate_vision()?;
            Some(mm)
        } else {
            None
        };

        let (kv_format, session_context) =
            options.resolve_gguf_session(kv_format_from_env()?);
        let cached_states = CachedStates::from_env()?.unwrap_or(options.cached_states);
        let expert_slots = std::env::var("LILY_EXPERT_SLOTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .or(options.expert_slots);
        let expert_usage = std::env::var_os("LILY_EXPERT_USAGE")
            .map(PathBuf::from)
            .or_else(|| options.expert_usage.clone());
        let expert_usage_out = options.expert_usage_out.clone();
        let loop_opts = match &options.loop_sidecar {
            Some(o) => Some(o.clone()),
            None => LoopSidecarOptions::from_env()?,
        };
        let loop_core = match &loop_opts {
            Some(opts) => opts.peek_core_range(cfg.num_hidden_layers)?,
            None => None,
        };
        let with_mtp = options.mtp_drafts > 0;
        let dflash2_dir = if with_mtp {
            options.dflash2.clone().or_else(dflash2_dir_from_env)
        } else {
            None
        };
        #[cfg(not(target_os = "linux"))]
        if dflash2_dir.is_some() {
            bail!(
                "--dflash2 / LILY_DFLASH2 is currently supported on Linux Vulkan only"
            );
        }

        let repack = cfg!(target_os = "linux")
            && ctx.matrix_units()
            && crate::kernels::linear::repack_q8_enabled(options.repack_q8);
        let context_cap = max_seq
            .max(1)
            .min(cfg.max_position_embeddings)
            .min(MAX_SEQ.saturating_sub(LOOKAHEAD));
        let dflash2_cfg = match &dflash2_dir {
            Some(df_dir) => Some(DFlash2Config::from_dir(df_dir, &cfg)?),
            None => None,
        };
        let dflash2_window = dflash2_cfg.as_ref().map(|c| c.sliding_window);
        let hybrid_env = dflash2_hybrid_env();
        let hybrid_forced = crate::spec::control::dflash2_hybrid_forced_env();
        let plan_load_mtp = crate::spec::control::decide_mtp_load(
            cfg.mtp.is_some(),
            with_mtp,
            dflash2_dir.is_some(),
            options.memory_limit.is_some(),
            dflash2_window,
            context_cap,
            hybrid_env,
            hybrid_forced,
        )
        .is_ok();
        let plan_first_unused = cfg.num_hidden_layers + usize::from(plan_load_mtp);
        let plan_repack_q8_bytes =
            if repack { gguf_repacked_q8_bytes(gguf, plan_first_unused) } else { 0 };

        let working_set = ctx.recommended_working_set() as u64;
        let machine_memory = std::env::var("LILY_MEMORY_GB")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .map(|gb| (gb * (1u64 << 30) as f64) as u64);
        let effective_limit = options
            .memory_limit
            .map(|requested| {
                #[cfg(target_os = "linux")]
                {
                    let capped = cap_limit_to_working_set(requested, working_set);
                    if capped < requested {
                        eprintln!(
                            "qwen3.8: lowering --memory-limit-gb {:.1} ({:.1} GB) to {:.1} \
                             ({:.1} GB) to stay within the GPU's {:.1} GB working set",
                            requested as f64 / (1u64 << 30) as f64,
                            requested as f64 / 1e9,
                            capped as f64 / (1u64 << 30) as f64,
                            capped as f64 / 1e9,
                            working_set as f64 / 1e9,
                        );
                    }
                    capped
                }
                #[cfg(not(target_os = "linux"))]
                {
                    requested
                }
            })
            .or_else(|| {
                let mut file_bytes = std::fs::metadata(&gguf.path)
                    .ok()?
                    .len()
                    .saturating_add(plan_repack_q8_bytes);
                if let Some(mp) = mmproj_path.as_deref()
                    && let Ok(meta) = std::fs::metadata(mp)
                {
                    file_bytes = file_bytes.saturating_add(meta.len());
                }
                let ram = machine_memory.or_else(physical_memory);
                let avail = machine_memory.is_none().then(available_memory).flatten();
                let aurora_cap = machine_memory
                    .is_none()
                    .then(|| crate::engine::memory::aurora_gpu_budget(ctx))
                    .flatten();
                auto_gguf_memory_limit(
                    file_bytes,
                    ram,
                    avail,
                    working_set,
                    aurora_cap,
                    machine_memory.is_some(),
                )
            });

        let mtp_decision = crate::spec::control::decide_mtp_load(
            cfg.mtp.is_some(),
            with_mtp,
            dflash2_dir.is_some(),
            effective_limit.is_some(),
            dflash2_window,
            context_cap,
            hybrid_env,
            hybrid_forced,
        );
        let load_mtp = mtp_decision.is_ok();
        if let Err(reason) = mtp_decision
            && cfg.mtp.is_some()
        {
            let mtp_blk = cfg.num_hidden_layers;
            let (skipped_tensors, skipped_bytes) = gguf
                .tensors
                .iter()
                .filter(|t| block_index(&t.name) == Some(mtp_blk))
                .fold((0usize, 0u64), |(n, b), t| (n + 1, b.saturating_add(t.bytes)));
            eprintln!(
                "qwen4 mtp: skipped loading idle MTP head ({skipped_tensors} tensors, {:.1} MiB; {})",
                skipped_bytes as f64 / (1024.0 * 1024.0),
                reason.describe(),
            );
        }
        validate_schema(gguf, &cfg, load_mtp)?;

        let generation = checkpoint::file_generation(&gguf.path)?;
        let ngram_path = match &cfg.ple {
            Some(_) => Some(resolve_ngram_source(
                &gguf.path,
                gguf,
                options.ngram_checkpoint.as_deref(),
            )?),
            None => None,
        };
        let table = match (&cfg.ple, ngram_path.as_deref()) {
            (Some(p), Some(src)) => Some(open_ngram_table(src, p)?),
            _ => None,
        };
        let id = gguf_identity(gguf, ngram_path.as_deref(), mmproj_gguf.as_ref())?;
        ensure!(
            checkpoint::file_generation(&gguf.path)? == generation,
            "checkpoint {} changed during load",
            gguf.path.display()
        );
        let checkpoint_id = format!("gguf-{id}-{generation}");

        let dflash2_pack =
            resolve_dflash2_pack(effective_limit.is_some() && !ctx.matrix_units());
        let dflash2_budget = match &dflash2_cfg {
            Some(df_cfg) => {
                Some((df_cfg.approx_fixed_bytes(dflash2_pack)?, df_cfg.ring_bytes()?))
            }
            None => None,
        };

        let trunk_layers = cfg.num_hidden_layers;
        let first_unused = if load_mtp { trunk_layers + 1 } else { trunk_layers };
        let repack_q8_bytes =
            if repack { gguf_repacked_q8_bytes(gguf, first_unused) } else { 0 };
        let prefill_chunk = configured_prefill_chunk();
        let checkpoints = options.session_checkpoints.unwrap_or(
            crate::engine::memory::CHECKPOINTS_PER_SESSION
                + crate::engine::memory::DECODE_CHECKPOINTS_PER_SESSION,
        );
        let dflash2_fixed_bytes = dflash2_budget.map_or(0u64, |(f, _)| f);
        let dflash2_ring_bytes = dflash2_budget.map_or(0u64, |(_, r)| r);
        let default_session_ctx = 16384.min(cfg.max_position_embeddings);
        let default_session = compute_session_bytes_for(
            &cfg,
            load_mtp,
            kv_format,
            cached_states,
            prefill_chunk,
            default_session_ctx,
            checkpoints,
        )?
        .saturating_add(dflash2_ring_bytes.saturating_mul(1 + checkpoints as u64));
        let requested_session = match session_context {
            Some(sc) => Some(
                compute_session_bytes_for(
                    &cfg,
                    load_mtp,
                    sc.kv_format,
                    cached_states,
                    prefill_chunk,
                    sc.max_seq,
                    sc.checkpoints,
                )?
                .saturating_add(
                    dflash2_ring_bytes.saturating_mul(1 + sc.checkpoints as u64),
                ),
            ),
            None => None,
        };
        #[cfg(target_os = "linux")]
        let requested_session_peak = match session_context {
            Some(sc) => Some(
                compute_session_peak(
                    &cfg,
                    load_mtp,
                    sc.kv_format,
                    cached_states,
                    prefill_chunk,
                    sc.max_seq,
                    sc.checkpoints,
                )?
                .saturating_add(
                    dflash2_ring_bytes.saturating_mul(1 + sc.checkpoints as u64),
                ),
            ),
            None => None,
        };
        let plan_session = match requested_session {
            Some(req) => req.min(default_session.max(512 << 20)),
            None => default_session,
        };
        let vision_bytes: u64 = mmproj_gguf
            .as_ref()
            .map(|mm| {
                mm.tensors
                    .iter()
                    .map(|t| t.dims.iter().product::<u64>().saturating_mul(2))
                    .sum()
            })
            .unwrap_or(0);
        let embed_name = resolve_name_or_default(
            gguf,
            &spec.embeddings.embed_tokens,
            "token_embd.weight",
        );
        let head_spec = spec.embeddings.lm_head.as_deref().unwrap_or("output.weight");
        let head_name = resolve_name_or_default(gguf, head_spec, "output.weight");
        let loads_draft_embed = load_mtp || dflash2_budget.is_some();
        let paged = effective_limit.is_some()
            && cfg.vocab_size == QWEN38_VOCAB
            && std::env::var("LILY_EMBED_PAGED").map_or(true, |v| v != "0");

        let loop_kv_format = session_context.map_or(kv_format, |s| s.kv_format);
        let loop_sidecar_reserve =
            loop_sidecar_budget_bytes(&cfg, loop_core, 512, loop_kv_format);
        let base_scratch_reserve = gguf_scratch_reserve(&cfg, ctx.matrix_units())
            .saturating_add(loop_sidecar_reserve);
        let base_resident_bytes = gguf_resident_bytes(
            gguf,
            &cfg,
            first_unused,
            &embed_name,
            paged,
            loads_draft_embed,
        )
        .saturating_add(repack_q8_bytes)
        .saturating_add(vision_bytes)
        .saturating_add(dflash2_fixed_bytes);

        #[cfg(target_os = "linux")]
        let ane_auto = std::env::var_os("LILY_ANE_PREFILL").is_none();
        #[cfg(target_os = "linux")]
        let ane_driver_key = probe_ane_driver_key();
        #[cfg(target_os = "linux")]
        let ane_prefill = if loop_core.is_some() || options.lora.is_some() {
            // Looped prefill (`num_passes > 1`) and runtime `--lora` skip ANE
            // prefill, so do not load or reserve memory for unused ANE programs.
            None
        } else {
            let max_ane_bytes = if let Some(limit) = effective_limit {
                let store = GgufExpertStore::open(gguf, &cfg)?;
                let plan_pipe_reserve = if pipeline_may_activate(ctx) {
                    prefill_pipeline_scratch_budget_bytes(&cfg, 512, paged)
                } else {
                    0
                };
                let base_fixed = base_resident_bytes
                    .saturating_add(base_scratch_reserve)
                    .saturating_add(plan_pipe_reserve);
                let fixed = base_fixed.saturating_add(plan_session);
                let ane_fixed = if let Some(req_peak) = requested_session_peak {
                    let chunk_pipe_extra = if pipeline_may_activate(ctx) {
                        prefill_pipeline_scratch_budget_bytes(
                            &cfg,
                            prefill_chunk,
                            paged,
                        )
                        .saturating_sub(plan_pipe_reserve)
                    } else {
                        0
                    };
                    let chunk_loop_extra = loop_sidecar_budget_bytes(
                        &cfg,
                        loop_core,
                        prefill_chunk,
                        loop_kv_format,
                    )
                    .saturating_sub(loop_sidecar_reserve);
                    base_fixed
                        .saturating_add(chunk_pipe_extra)
                        .saturating_add(chunk_loop_extra)
                        .saturating_add(req_peak)
                } else {
                    base_fixed.saturating_add(plan_session)
                };
                if let Some(n) = expert_slots {
                    let req_buckets = store.split_slots_for_total(n)?;
                    let req_slab = store.slab_bytes(&req_buckets);
                    Some(
                        limit
                            .saturating_sub(ane_fixed.saturating_add(req_slab))
                            .min(4096 << 20),
                    )
                } else {
                    let all_experts = store.total_expert_bytes();
                    if fixed.saturating_add(all_experts) <= limit {
                        Some(
                            limit
                                .saturating_sub(ane_fixed.saturating_add(all_experts))
                                .min(4096 << 20),
                        )
                    } else {
                        let spare = limit.saturating_sub(
                            fixed.saturating_add(store.min_slab_bytes()),
                        );
                        Some((spare / 4).min(1536 << 20))
                    }
                }
            } else {
                None
            };
            match Qwen4AnePrefill::maybe_load(ctx, gguf, &cfg, max_ane_bytes, loop_core)
            {
                Ok(a) => a,
                Err(e) => {
                    eprintln!(
                        "qwen4 ane: initialization failed ({e:#}); falling back to GPU prefill"
                    );
                    None
                }
            }
        };
        #[cfg(target_os = "linux")]
        let ane_total_bytes =
            ane_prefill.as_ref().map_or(0u64, |a| a.total_resident_bytes);
        #[cfg(not(target_os = "linux"))]
        let ane_total_bytes = 0u64;
        #[cfg(target_os = "linux")]
        let ane_pipe_scratch_reserve =
            if ane_prefill.as_ref().is_some_and(|a| a.pipeline_enabled) {
                prefill_pipeline_scratch_budget_bytes(&cfg, 512, paged)
            } else {
                0u64
            };
        #[cfg(not(target_os = "linux"))]
        let ane_pipe_scratch_reserve = 0u64;
        let scratch_reserve =
            base_scratch_reserve.saturating_add(ane_pipe_scratch_reserve);
        #[cfg(target_os = "linux")]
        let narrow_head = has_narrow_head(&cfg) && narrow_head_env();
        #[cfg(target_os = "linux")]
        let (draft_head, draft_head_bytes) = if load_mtp
            && std::env::var_os("LILY_NO_DRAFT_HEAD").is_none_or(|v| v == "0")
            && let Ok(t) = gguf.require(&head_name)
            && packs_to_affine_q4(t.ty, t.row_len())
        {
            let room = if let Some(limit) = effective_limit {
                let store = GgufExpertStore::open(gguf, &cfg)?;
                let fixed = base_resident_bytes
                    .saturating_add(scratch_reserve)
                    .saturating_add(plan_session);
                Some(ExpertRoom {
                    free: limit.saturating_sub(fixed),
                    all_experts: store.total_expert_bytes(),
                    min_slab: store.min_slab_bytes(),
                })
            } else {
                None
            };
            let plan =
                DraftHeadPlan::choose(cfg.vocab_size, t.row_len(), narrow_head, room);
            (plan, plan.bytes(cfg.vocab_size, t.row_len()))
        } else {
            (DraftHeadPlan::FromFile, 0)
        };
        #[cfg(not(target_os = "linux"))]
        let draft_head_bytes = 0u64;
        let base_resident_bytes = base_resident_bytes.saturating_add(draft_head_bytes);
        let resident_bytes = base_resident_bytes.saturating_add(ane_total_bytes);

        let plan_buckets = |res_bytes: u64,
                            scr_reserve: u64|
         -> Result<Option<(GgufExpertStore, Vec<usize>)>> {
            if expert_slots.is_some() || effective_limit.is_some() {
                let store = GgufExpertStore::open(gguf, &cfg)?;
                Ok(plan_gguf_expert_buckets(
                    &store,
                    res_bytes,
                    effective_limit,
                    expert_slots,
                    scr_reserve,
                    plan_session,
                )?
                .map(|buckets| (store, buckets)))
            } else {
                Ok(None)
            }
        };
        let mut ane_budget = AneBudget {
            #[cfg(target_os = "linux")]
            ane_prefill,
            resident_bytes,
            scratch_reserve,
            #[cfg(target_os = "linux")]
            ane_pipe_scratch_reserve,
            base_resident_bytes,
            #[cfg(target_os = "linux")]
            ane_auto,
            #[cfg(target_os = "linux")]
            draft_head,
        };
        let mut planned = fit_with_ane_fallback(
            &mut ane_budget,
            "qwen4 ane",
            |b| plan_buckets(b.resident_bytes, b.scratch_reserve),
            |b, _| b.drop_auto_ane(),
        )?;
        // A layer-major prefill's streams, and the scratch of a chunk above the
        // 512 rows the fixed reserve covers (without it the context fit would
        // halve the chunk to 512). Only a cached model runs one, so the
        // reserve comes out of its slots after the plan: it neither turns a
        // resident model into a cached one nor fails a load.
        let mut layer_group = 0;
        #[cfg(target_os = "linux")]
        let runs_ane = ane_budget.ane_prefill.is_some();
        #[cfg(not(target_os = "linux"))]
        let runs_ane = false;
        let group_rows = layer_group_rows();
        let group_chunk = layer_group_chunk();
        if let Some((store, buckets)) = &planned
            && !runs_ane
            && loop_core.is_none()
            && group_rows > group_chunk
        {
            let dflash2_aux = dflash2_cfg
                .as_ref()
                .map(|c| (c.sliding_window, c.target_layer_ids.len()));
            let bytes = layer_group_reserve_bytes(
                group_rows,
                group_chunk,
                cfg.hc_width(),
                cfg.hidden_size,
                dflash2_aux,
            );
            let reserve = ane_budget.scratch_reserve.saturating_add(bytes);
            let fits = if expert_slots.is_some() {
                let fixed = ane_budget
                    .resident_bytes
                    .saturating_add(reserve)
                    .saturating_add(plan_session)
                    .saturating_add(store.slab_bytes(buckets));
                effective_limit.is_none_or(|limit| fixed <= limit)
            } else if let Ok(Some(smaller)) =
                plan_buckets(ane_budget.resident_bytes, reserve)
            {
                planned = Some(smaller);
                true
            } else {
                false
            };
            if fits {
                ane_budget.scratch_reserve = reserve;
                layer_group = group_rows;
            }
        }
        // The head was chosen before its own bytes, the ANE programs and the
        // layer group came out of the experts' room.
        #[cfg(target_os = "linux")]
        if let Some((store, buckets)) = &planned
            && ane_budget.downgrade_full_head(
                store,
                buckets,
                cfg.vocab_size,
                cfg.hidden_size,
                narrow_head,
            )
        {
            planned =
                plan_buckets(ane_budget.resident_bytes, ane_budget.scratch_reserve)?;
        }
        let base_resident_bytes = ane_budget.base_resident_bytes;

        let recording = ctx.record_buffers()?;
        let map_with_optional_headroom =
            |skip_trunk: Option<usize>,
             check_resident_headroom: bool,
             scr_reserve: u64|
             -> Result<(Mapped, MultimodalTower, u64)> {
                let before = ctx.current_allocated() as u64;
                let mapped = Mapped::map_only(ctx, gguf, |t| {
                    t.name != NGRAM_TABLE
                        && !(paged && t.name == embed_name)
                        && !COPIED_SUFFIXES.iter().any(|c| t.name.ends_with(c))
                        && !block_index(&t.name).is_some_and(|il| il >= first_unused)
                        && !(skip_trunk.is_some_and(|trunk| {
                            block_index(&t.name).is_some_and(|il| il < trunk)
                                && GGUF_REGION_NAMES.iter().any(|s| t.name.ends_with(s))
                        }))
                })?;
                let vision = match (&cfg.vision, mmproj_gguf.as_ref()) {
                    (Some(v), Some(mm)) => {
                        ensure!(
                            v.head_dim() == ATTN_D,
                            "vision head dim {} is not the compiled attention head dim {ATTN_D}",
                            v.head_dim()
                        );
                        MultimodalTower::Qwen4 {
                            cfg: v.clone(),
                            weights: Box::new(vision_weights::load_gguf(ctx, mm, v)?),
                        }
                    }
                    _ => MultimodalTower::None,
                };
                let used = (ctx.current_allocated() as u64).saturating_sub(before);
                if check_resident_headroom {
                    let rem = base_resident_bytes.saturating_sub(used);
                    let need =
                        rem.saturating_add(scr_reserve).saturating_add(plan_session);
                    if need > 0 {
                        probe_gpu_headroom(ctx, need)?;
                    }
                }
                Ok((mapped, vision, used))
            };
        #[cfg(target_os = "linux")]
        let check_resident_headroom = planned.is_none()
            && ane_budget.ane_auto
            && ane_budget.ane_prefill.is_some();
        #[cfg(not(target_os = "linux"))]
        let check_resident_headroom = false;
        let mut map_state =
            (&mut ane_budget, &mut planned, check_resident_headroom, false);
        let (mapped, vision, mapped_bytes) = fit_with_ane_fallback(
            &mut map_state,
            "qwen4 ane",
            |(b, p, check_headroom, needs_replan)| {
                if *needs_replan {
                    **p = plan_buckets(b.resident_bytes, b.scratch_reserve)?;
                    *needs_replan = false;
                }
                let skip_trunk = p.as_ref().map(|_| trunk_layers);
                map_with_optional_headroom(
                    skip_trunk,
                    *check_headroom,
                    b.scratch_reserve,
                )
            },
            |(b, _, check_headroom, needs_replan), _| {
                if !b.drop_auto_ane() {
                    return false;
                }
                *check_headroom = false;
                *needs_replan = true;
                true
            },
        )?;

        let mut effective_limit = effective_limit;
        // The experts get the KV memory a session does not use yet, in blocks of
        // their own ([`ExpertLender`]). DFlash2's rings and the scratch of a
        // vision tower are allocated after the load and do not ask for it back,
        // and that scratch is in no budget, so such a load lends nothing.
        let lend_kv = effective_limit.is_some()
            && dflash2_budget.is_none()
            && mmproj_gguf.is_none()
            && lending_enabled();
        let expert_cache = match planned {
            Some((store, initial_buckets)) => {
                let allow_shrink = expert_slots.is_none();
                let fit_slab = |b: &mut AneBudget, slots: Vec<usize>, replan: bool| {
                    let mut slab_state = (b, slots, replan);
                    fit_with_ane_fallback(
                        &mut slab_state,
                        "qwen4 ane",
                        |(b, buckets, needs_replan)| {
                            if *needs_replan {
                                *buckets = plan_gguf_expert_buckets(
                                    &store,
                                    b.resident_bytes,
                                    effective_limit,
                                    expert_slots,
                                    b.scratch_reserve,
                                    plan_session,
                                )?
                                .unwrap_or_else(|| {
                                    store
                                        .buckets()
                                        .iter()
                                        .map(|bk| bk.layers.len() * store.experts())
                                        .collect()
                                });
                                *needs_replan = false;
                            }
                            let cur_probe_bytes = b
                                .base_resident_bytes
                                .saturating_sub(mapped_bytes)
                                .saturating_add(b.scratch_reserve)
                                .saturating_add(plan_session);
                            alloc_gguf_cache_dynamic(
                                ctx,
                                &store,
                                buckets.clone(),
                                cur_probe_bytes,
                                allow_shrink,
                            )
                        },
                        |(b, _, needs_replan), _| {
                            if !b.drop_auto_ane() {
                                return false;
                            }
                            *needs_replan = true;
                            true
                        },
                    )
                };
                #[cfg_attr(not(target_os = "linux"), allow(unused_mut))]
                let mut fitted = fit_slab(&mut ane_budget, initial_buckets, false)?;
                // The GPU's ceiling can shrink a slab that was planned above
                // 70%. The smaller one is freed before the second fit.
                #[cfg(target_os = "linux")]
                if ane_budget.downgrade_full_head(
                    &store,
                    &fitted.1,
                    cfg.vocab_size,
                    cfg.hidden_size,
                    narrow_head,
                ) {
                    drop(fitted);
                    fitted = fit_slab(&mut ane_budget, Vec::new(), true)?;
                }
                let (cache, bucket_slots, backed_off) = fitted;
                let chosen: usize = bucket_slots.iter().sum();
                let total_slices = cfg.num_hidden_layers * cfg.num_experts;
                let slab_bytes = store.slab_bytes(&bucket_slots);
                let trunk_exps = store.total_expert_bytes();
                let actual_target = ane_budget
                    .resident_bytes
                    .saturating_add(slab_bytes)
                    .saturating_add(ane_budget.scratch_reserve)
                    .saturating_add(plan_session);
                if backed_off {
                    effective_limit = Some(
                        effective_limit.map_or(actual_target, |l| l.min(actual_target)),
                    );
                }
                const GB: f64 = (1u64 << 30) as f64;
                eprintln!(
                    "expert cache (GGUF): a {:.1} GiB target{} holds {:.2} GiB of resident weights, {:.2} GiB scratch+session and {chosen} of {total_slices} experts ({:.2} of {:.2} GiB); the rest is streamed from disk",
                    effective_limit.unwrap_or(actual_target) as f64 / GB,
                    if backed_off { " (fitted to GPU allocation ceiling)" } else { "" },
                    ane_budget.resident_bytes as f64 / GB,
                    (ane_budget.scratch_reserve + plan_session) as f64 / GB,
                    slab_bytes as f64 / GB,
                    trunk_exps as f64 / GB,
                );
                let builder =
                    ExpertCacheBuilder::new(&gguf.path, expert_usage, expert_usage_out)
                        .with_borrow_budget(
                            crate::experts::expert_cache::BorrowBudget {
                                total_budget_bytes: effective_limit
                                    .unwrap_or(actual_target),
                                fixed_resident_bytes: ane_budget
                                    .resident_bytes
                                    .saturating_add(ane_budget.scratch_reserve),
                                // The slab was sized with `plan_session` left
                                // out. A load that lends puts that memory to use
                                // itself. Slots borrowed against it here would
                                // be dropped as the KV caches grow, and free no
                                // memory.
                                kv_reserved_bytes: if lend_kv {
                                    0
                                } else {
                                    plan_session
                                },
                                // Vision headroom stays 0 until `prefill.rs`
                                // wires vision borrow guards around image encoding.
                                vision_reserved_bytes: 0,
                                safety_margin_bytes: 0,
                            },
                        );
                let cache = builder.build(
                    store,
                    effective_limit,
                    cfg.num_experts_per_tok,
                    |_| Ok(cache),
                )?;
                Some(cache)
            }
            None => None,
        };

        let lora_set = options
            .lora
            .as_deref()
            .map(|d| crate::lora::LoraSet::load(ctx, d).map(Rc::new))
            .transpose()?;
        let mapped = mapped.with_lora(lora_set.clone());

        let loader = GgufLoader {
            ctx,
            g: gguf,
            m: &mapped,
            cfg: &cfg,
            expert_cache: expert_cache.as_ref(),
            repack,
            lora: lora_set.clone(),
        };
        let (embed_tokens, embed_paged) = if paged {
            let t = gguf.require(&embed_name)?;
            ensure!(
                EMBED_TYPES.contains(&t.ty)
                    && t.rows() == cfg.vocab_size
                    && t.row_len() == cfg.hidden_size,
                "token_embd is {:?} {} x {}",
                t.ty,
                t.rows(),
                t.row_len()
            );
            let table = PagedEmbed::open_typed(
                &gguf.path,
                t.offset,
                t.rows(),
                cfg.hidden_size,
                t.ty,
            )?;
            let parts = if loads_draft_embed {
                let (low, spec) = (DRAFT_LOW_ROWS, DRAFT_SPECIAL_FROM);
                let mut rows = table.read_rows(0, low)?;
                rows.extend(table.read_rows(spec, cfg.vocab_size - spec)?);
                let n = low + cfg.vocab_size - spec;
                vec![QWeight::new(
                    Tensor::from_bytes(ctx, &rows, &[rows.len()], DType::I8)?,
                    t.ty,
                    cfg.hidden_size,
                    n,
                )?]
            } else {
                Vec::new()
            };
            (LinearWeights::Gguf(GgufLinear { parts }), Some(Arc::new(table)))
        } else {
            let e = mapped_linear(&mapped, &[&embed_name])?;
            e.expect_features(cfg.vocab_size, cfg.hidden_size, "token_embd")?;
            (e, None)
        };
        let lm_head = mapped_linear(&mapped, &[&head_name])?;
        lm_head.expect_features(cfg.vocab_size, cfg.hidden_size, "lm_head")?;
        let final_mixer = loader.hc_with_norm(
            "output_",
            "hc",
            &resolve_name_or_default(
                gguf,
                &spec.embeddings.final_norm,
                "output_hc_norm.weight",
            ),
            false,
        )?;

        let cached_trunk = expert_cache.is_some();
        let mut table_slot = table;
        let mut layers = Vec::with_capacity(trunk_layers);
        for (il, &kind) in cfg.layer_types.iter().enumerate() {
            let b = format!("blk.{il}.");
            let names = extract_layer_names(spec, il)?;
            let ple_tbl = if cfg.ple.as_ref().is_some_and(|p| p.layer == il) {
                table_slot.take()
            } else {
                None
            };
            let ple = ple_tbl.map(|t| loader.ple(&b, t).map(Box::new)).transpose()?;
            let attn_hc = loader.hc_with_norm(&b, "hc_attn", &names.attn_norm, true)?;
            let mixer = match kind {
                LayerType::LinearAttention => MixerW::Gdn(Box::new(loader.gdn(&b)?)),
                LayerType::FullAttention => {
                    MixerW::Attn(Box::new(loader.attn(&b, &names)?))
                }
            };
            let mlp_hc = loader.hc_with_norm(&b, "hc_ffn", &names.ffn_norm, true)?;
            let ffn = loader.ffn(&b, &names, cached_trunk.then_some(il))?;
            let ffn = LendableMoe::new(ffn);
            layers.push(LayerW { ple, attn_hc, mixer, mlp_hc, ffn });
        }
        if let Some(cache) = expert_cache.as_ref()
            && crate::experts::expert_cache::lookahead_picks(
                cfg.num_experts_per_tok,
                cfg.num_experts,
            ) > 0
        {
            for il in 1..layers.len() {
                if !cache.fixed_gguf_layer(il) {
                    let gate =
                        layers[il].ffn.home().gate.view_rows(0, cfg.num_experts)?;
                    layers[il - 1].ffn.home_mut().ahead = Some((gate, il));
                }
            }
        }
        #[cfg_attr(not(target_os = "linux"), allow(unused_mut))]
        let mut mtp =
            if load_mtp { Some(Box::new(loader.mtp(trunk_layers)?)) } else { None };
        #[cfg(target_os = "linux")]
        if let Some(mtp) = mtp.as_mut()
            && mtp.lm_head.is_none()
        {
            let plan = ane_budget.draft_head;
            let margin = if expert_cache.is_some() { 256 << 20 } else { 512 << 20 };
            let (built, note) =
                match build_draft_head(ctx, plan, &lm_head, margin, mtp)? {
                    None => (plan, String::new()),
                    Some(why) => (
                        DraftHeadPlan::FromFile,
                        format!(", {} skipped: {why}", plan.label()),
                    ),
                };
            eprintln!(
                "qwen4 mtp: 4-bit draft head {} ({:.1} MiB){note}",
                built.label(),
                built.bytes(cfg.vocab_size, cfg.hidden_size) as f64
                    / (1u64 << 20) as f64
            );
        }

        let slab_addrs = expert_cache
            .as_ref()
            .map(ExpertCache::buffer_addresses)
            .unwrap_or_default();
        let mut weight_buffers: Vec<Buffer> = mapped
            .buffers()
            .into_iter()
            .filter(|b| !slab_addrs.contains(&b.address()))
            .collect();
        for buf in recording.finish() {
            if !slab_addrs.contains(&buf.address())
                && !weight_buffers.iter().any(|existing| Rc::ptr_eq(existing, &buf))
            {
                weight_buffers.push(buf);
            }
        }

        let dflash2 = if let Some(df_dir) = dflash2_dir {
            let df = DFlash2Weights::load_with_pack(ctx, &df_dir, &cfg, dflash2_pack)?;
            let hybrid_note =
                if mtp.is_some() { ", hybrid MTP fallback enabled" } else { "" };
            eprintln!(
                "qwen4 dflash2: loaded {} layers (block_size={}, window={}, {}, {:.1} MiB{hybrid_note}) from {}",
                df.config.num_hidden_layers,
                df.config.block_size,
                df.config.sliding_window,
                dflash2_pack.label(),
                df.bytes as f64 / (1024.0 * 1024.0),
                df_dir.display(),
            );
            weight_buffers.extend(df.buffers.iter().cloned());
            Some(Box::new(df))
        } else {
            None
        };

        let mut checkpoint_id = checkpoint_id;
        if let Some(ref lora) = lora_set {
            lora.finish()?;
            checkpoint_id = format!("{checkpoint_id};lora={}", lora.identity());
            weight_buffers.extend(lora.buffers());
        }
        let loop_sidecar = if let Some(ref opts) = loop_opts {
            let sc = LoopSidecarWeights::load(ctx, &cfg, opts)?;
            if sc.num_passes > 1 {
                ensure!(
                    dflash2.is_none(),
                    "--loop-sidecar (num_passes > 1) cannot be combined with --dflash2 / LILY_DFLASH2"
                );
                ensure!(
                    !with_mtp,
                    "--loop-sidecar (num_passes > 1) cannot be combined with speculative decoding (--mtp-drafts > 0)"
                );
                ensure!(
                    kv_format != KvFormat::Nvfp4H,
                    "--loop-sidecar (num_passes > 1) cannot be combined with --kv-cache nvfp4h"
                );
            }
            eprintln!(
                "qwen4 loop: loaded core [{}..{}) T={}, adaptive={}, tau=({:.3}, {:.3}), {:.1} MiB from {}",
                sc.config.core_start,
                sc.config.core_end,
                sc.num_passes,
                sc.adaptive,
                sc.tau_p1,
                sc.tau_p2,
                sc.bytes as f64 / (1024.0 * 1024.0),
                sc.path.display(),
            );
            checkpoint_id = format!("{checkpoint_id};loop={}", sc.identity);
            weight_buffers.extend(sc.buffers.iter().cloned());
            Some(Box::new(sc))
        } else {
            None
        };

        let hasher = match &cfg.ple {
            Some(p) => Some(NgramHasher::new(
                &p.layer_multipliers,
                &p.head_vocab_sizes,
                &p.head_offsets,
                p.heads_per_ngram,
                p.eos_token_id,
            )?),
            None => None,
        };
        let gdn_gate = match cfg.gdn_gate {
            GateAct::Silu => GdnGate::Silu,
            GateAct::Sigmoid => GdnGate::Sigmoid,
        };
        let attn_scale = 1.0 / (cfg.head_dim as f32).sqrt();
        let gdn_scale = 1.0 / (cfg.linear_key_head_dim as f32).sqrt();
        let g16_row_invariant = use_g16_moe(ctx);
        let wide_ok = expert_cache.is_none()
            && g16_verify_enabled()
            && Self::trunk_wide_row_invariant(
                ctx,
                &cfg,
                &layers,
                &final_mixer,
                &lm_head,
            );
        let mtp_wide_row_invariant = g16_row_invariant && wide_ok;
        let has_drafter = mtp.is_some() || dflash2.is_some();
        let wide_verify_ok = expert_cache.is_none()
            && crate::engine::calibration::wide_verify_ok(effective_limit, working_set);
        let spec_max_drafts = if let Some(df) = &dflash2 {
            if with_mtp {
                options.mtp_drafts.clamp(1, df.config.max_drafts())
            } else {
                0
            }
        } else if mtp.is_some() && with_mtp {
            options.mtp_drafts.clamp(3, MAX_DRAFTS)
        } else {
            0
        };
        let verify_max_drafts = if !has_drafter {
            0
        } else if wide_verify_ok {
            MAX_DRAFTS
        } else {
            spec_max_drafts
        };
        let copy_verify_max = resolve_copy_verify_max(
            ctx,
            &cfg,
            has_drafter,
            wide_verify_ok,
            verify_max_drafts,
            prefill_chunk,
            dflash2.as_deref(),
        );
        let mut exec = Self {
            cfg,
            checkpoint_id,
            mapped: Some(mapped),
            weight_buffers,
            embed_tokens,
            embed_paged,
            lm_head,
            draft_lm_head: None,
            final_mixer,
            layers,
            mtp,
            dflash2,
            loop_sidecar,
            expert_cache,
            vision,
            #[cfg(target_os = "linux")]
            ane_prefill: ane_budget.ane_prefill,
            #[cfg(target_os = "linux")]
            ane_driver_key,
            ane_cache_tag: String::new(),
            hasher,
            attn_scale,
            gdn_scale,
            gdn_gate,
            kv_format,
            cached_states,
            prefill_chunk,
            layer_group,
            prefill_upfront: false,
            context_cap,
            planned_memory: physical_memory(),
            memory_limit: effective_limit,
            session_reserve: None,
            acquire_reserve: None,
            draft_narrow: narrow_head_env(),
            draft_gate: draft_gate_env(),
            #[cfg(target_os = "linux")]
            default_drafts: if has_drafter { 2 } else { 0 },
            spec_max_drafts,
            verify_max_drafts,
            copy_verify_max,
            g16_row_invariant,
            mtp_wide_row_invariant,
            wide_row_invariant: wide_ok,
            wide_verify: wide_ok,
            hybrid_reduction: false,
            hc_unfused: crate::env_tuning::knobs().qwen_hc_unfused,
            hc_prefill_unfused: std::env::var_os("LILY_QWEN_HC_PREFILL_UNFUSED")
                .is_some(),
            hc_fuse_inj: std::env::var_os("LILY_HC_FUSE_INJ").is_none_or(|v| v != "0"),
            fused_qk_rows: std::env::var_os("LILY_FUSED_QK_ROWS")
                .is_none_or(|v| v != "0"),
            qsa_stage_bf16: qsa::qsa_stage_bf16_default(ctx, kv_format),
            draft_gate_force: std::env::var("LILY_DRAFT_GATE")
                .is_ok_and(|v| v == "force"),
            profile: std::env::var_os("LILY_PROFILE").is_some(),
            #[cfg(target_os = "linux")]
            trace_spec: crate::spec::control::trace_spec_env(),
            #[cfg(target_os = "linux")]
            tree_policy: super::tree::qwen4_tree_policy(
                (verify_max_drafts + 1)
                    .clamp(2, crate::kernels::qwen4_tree::TREE_MAX_NODES),
            ),
            #[cfg(target_os = "linux")]
            tree_overhead: super::tree::qwen4_tree_overhead(),
        };
        #[cfg(target_os = "linux")]
        {
            exec.configure_draft_depth(ctx);
            exec.prewarm_tree_pipelines(ctx)?;
        }
        exec.configure_trunk_reduction(ctx);
        if let (Some(limit), Some(_)) = (exec.memory_limit, exec.cfg.gguf_down_cols) {
            let context = exec.fit_context(ctx, limit, checkpoints, lend_kv)?;
            let source = if options.memory_limit.is_some() {
                "--memory-limit-gb"
            } else {
                "auto memory limit"
            };
            eprintln!(
                "qwen3.8: {source} {:.1} ({:.1} GB): contexts of up to {context} tokens \
                 (prefill chunks of {} rows)",
                limit as f64 / (1u64 << 30) as f64,
                limit as f64 / 1e9,
                exec.prefill_chunk,
            );
        }
        Ok(exec)
    }

    /// Loads a Lily `qwen4_exp-affine-v1` or oMLX `qwen4_exp`/`qwen4_moe`
    /// affine safetensors checkpoint directory honoring [`LoadOptions`]
    /// (`kv_format`, `ngram_storage`, `mtp_drafts`, `dflash2`, `memory_limit`,
    /// `session_checkpoints`), reusing [`Qwen4ExpConfig::from_model_dir`] and
    /// [`Loader`] with zero dependency on `Qwen4ExpModel` or
    /// `crate::qwen4exp::weights`.
    ///
    /// Note: Linux ANE prefill (`Qwen4AnePrefill::maybe_load`) currently
    /// accepts `&Gguf` only, so directory checkpoints keep `ane_prefill: None`
    /// until a safetensors ANE loader is added.
    pub(crate) fn load_dir_for_options(
        ctx: &MetalContext,
        dir: &Path,
        spec: &ModelGraphSpec,
        max_seq: usize,
        options: &LoadOptions,
    ) -> Result<Self> {
        ensure!(
            matches!(
                spec.arch_family.as_str(),
                QWEN4EXP_GGUF_ARCH | "qwen4_exp" | "qwen4_moe"
            ),
            "Qwen4ExpGraphExec expected arch_family qwen4exp/qwen4_exp/qwen4_moe, got {:?}",
            spec.arch_family
        );
        let mut cfg = Qwen4ExpConfig::from_model_dir(dir)?;
        ensure!(
            spec.dims.num_layers == cfg.num_hidden_layers
                && spec.layer_schedule.len() == cfg.num_hidden_layers,
            "spec layer count ({} / schedule {}) does not match checkpoint num_hidden_layers {}",
            spec.dims.num_layers,
            spec.layer_schedule.len(),
            cfg.num_hidden_layers
        );
        ensure!(
            spec.dims.hidden_size == cfg.hidden_size
                && spec.dims.vocab_size == cfg.vocab_size,
            "spec dims (hidden={}, vocab={}) do not match checkpoint (hidden={}, vocab={})",
            spec.dims.hidden_size,
            spec.dims.vocab_size,
            cfg.hidden_size,
            cfg.vocab_size
        );
        ensure!(
            spec.dims.num_attention_heads == cfg.num_attention_heads,
            "spec num_attention_heads {} does not match checkpoint {}",
            spec.dims.num_attention_heads,
            cfg.num_attention_heads
        );
        ensure!(
            cfg.linear_key_head_dim == GDN_HEAD_DIM
                && cfg.linear_value_head_dim == GDN_HEAD_DIM,
            "GDN head dim {} unsupported (kernel expects {GDN_HEAD_DIM})",
            cfg.linear_key_head_dim
        );
        ensure!(
            cfg.indexer.head_dim == INDEXER_D,
            "indexer head dim {} unsupported (kernel expects {INDEXER_D})",
            cfg.indexer.head_dim
        );

        let (kv_format, session_context) =
            options.resolve_session_kv(kv_format_from_env()?);
        let cached_states = CachedStates::from_env()?.unwrap_or(options.cached_states);
        let expert_slots = std::env::var("LILY_EXPERT_SLOTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .or(options.expert_slots);
        let expert_usage = std::env::var_os("LILY_EXPERT_USAGE")
            .map(PathBuf::from)
            .or_else(|| options.expert_usage.clone());
        let expert_usage_out = options.expert_usage_out.clone();
        let loop_opts = match &options.loop_sidecar {
            Some(o) => Some(o.clone()),
            None => LoopSidecarOptions::from_env()?,
        };
        let loop_core = match &loop_opts {
            Some(opts) => opts.peek_core_range(cfg.num_hidden_layers)?,
            None => None,
        };
        let with_mtp = options.mtp_drafts > 0;
        let dflash2_dir = if with_mtp {
            options.dflash2.clone().or_else(dflash2_dir_from_env)
        } else {
            None
        };
        #[cfg(not(target_os = "linux"))]
        if dflash2_dir.is_some() {
            bail!(
                "--dflash2 / LILY_DFLASH2 is currently supported on Linux Vulkan only"
            );
        }

        let working_set = ctx.recommended_working_set() as u64;
        let effective_limit = options.memory_limit.map(|requested| {
            #[cfg(target_os = "linux")]
            {
                let capped = cap_limit_to_working_set(requested, working_set);
                if capped < requested {
                    eprintln!(
                        "qwen3.8: lowering --memory-limit-gb {:.1} ({:.1} GB) to {:.1} \
                         ({:.1} GB) to stay within the GPU's {:.1} GB working set",
                        requested as f64 / (1u64 << 30) as f64,
                        requested as f64 / 1e9,
                        capped as f64 / (1u64 << 30) as f64,
                        capped as f64 / 1e9,
                        working_set as f64 / 1e9,
                    );
                }
                capped
            }
            #[cfg(not(target_os = "linux"))]
            {
                requested
            }
        });

        let dflash2_window = match &dflash2_dir {
            Some(df_dir) => Some(DFlash2Config::from_dir(df_dir, &cfg)?.sliding_window),
            None => None,
        };
        let context_cap = max_seq
            .max(1)
            .min(cfg.max_position_embeddings)
            .min(MAX_SEQ.saturating_sub(LOOKAHEAD));
        let mtp_decision = crate::spec::control::decide_mtp_load(
            cfg.mtp.is_some(),
            with_mtp,
            dflash2_dir.is_some(),
            effective_limit.is_some(),
            dflash2_window,
            context_cap,
            dflash2_hybrid_env(),
            crate::spec::control::dflash2_hybrid_forced_env(),
        );
        let load_mtp = mtp_decision.is_ok();
        let checkpoint_id = checkpoint_identity(dir)?;

        let dflash2_pack =
            resolve_dflash2_pack(effective_limit.is_some() && !ctx.matrix_units());

        if options.vision == VisionMode::Off {
            ensure!(
                options.mmproj.is_none(),
                "--mmproj cannot be combined with --vision off"
            );
        }
        let load_vision = options.vision == VisionMode::Auto && cfg.vision.is_some();
        let recording = ctx.record_buffers()?;
        let ckpt = Checkpoint::open(dir)?;
        if let Err(reason) = mtp_decision
            && cfg.mtp.is_some()
        {
            let (skipped_tensors, skipped_bytes) = ckpt
                .names()
                .filter(|n| n.starts_with(DIR_MTP_PREFIX))
                .fold((0usize, 0u64), |(cnt, bytes), n| {
                    let b = ckpt.meta(n).map_or(0u64, |m| m.byte_len() as u64);
                    (cnt + 1, bytes.saturating_add(b))
                });
            eprintln!(
                "qwen4 mtp: skipped loading idle MTP head ({skipped_tensors} tensors, {:.1} MiB; {})",
                skipped_bytes as f64 / (1024.0 * 1024.0),
                reason.describe(),
            );
        }
        let layout = cfg.checkpoint_layout;
        let (prefix, lm_head_name, skip) = match layout {
            CheckpointLayout::Lily => {
                ensure!(
                    ckpt.meta(&format!("{DIR_PREFIX}embed_tokens.weight")).is_some(),
                    "unsupported checkpoint layout; expected lily's qwen4_exp-affine-v1"
                );
                if cfg.vision.is_none() {
                    let stray =
                        ckpt.names().filter(|n| n.starts_with(VISION_PREFIX)).count();
                    ensure!(
                        stray == 0,
                        "checkpoint holds {stray} {VISION_PREFIX}* tensors but config.json declares no \
                         lily.vision block; re-run the converter's --vision-only or fix the config"
                    );
                }
                let skip = if load_vision {
                    DIR_SKIP_PREFIXES_LILY_WITH_VISION
                } else {
                    DIR_SKIP_PREFIXES_LILY
                };
                (DIR_PREFIX, "lm_head", skip)
            }
            CheckpointLayout::Omlx => {
                ensure!(
                    ckpt.meta(&format!("{DIR_OMLX_PREFIX}embed_tokens.weight"))
                        .is_some(),
                    "unsupported checkpoint layout; expected oMLX qwen4_moe ({DIR_OMLX_PREFIX}embed_tokens.weight missing)"
                );
                (DIR_OMLX_PREFIX, DIR_OMLX_LM_HEAD, DIR_SKIP_PREFIXES_OMLX)
            }
        };
        let lora_set = options
            .lora
            .as_deref()
            .map(|d| crate::lora::LoraSet::load(ctx, d).map(Rc::new))
            .transpose()?;
        let policy = cfg.storage;
        let mut loader = Loader::new(
            ctx,
            ckpt,
            cfg.quantization,
            skip,
            Box::new(move |bases| dir_expected_bits(policy, bases)),
        )
        .with_lora(lora_set.clone());
        if layout == CheckpointLayout::Omlx {
            loader = loader.with_inferred_bits();
            #[cfg(target_os = "linux")]
            if std::env::var("LILY_NATIVE_Q6").ok().as_deref() == Some("1") {
                loader = loader.with_native_ext_bits();
            }
        }
        let h = cfg.hidden_size;
        let wide = cfg.hc_width();

        let embed_tokens = loader.linear(&[&format!("{prefix}embed_tokens")], h)?;
        embed_tokens.expect_features(cfg.vocab_size, h, "embed_tokens")?;
        let lm_head = loader.linear(&[lm_head_name], h)?;
        lm_head.expect_features(cfg.vocab_size, h, "lm_head")?;
        let _ = loop_core;
        let final_mixer = dir_load_hc(
            &loader,
            &format!("{prefix}hyper_connection_mixer."),
            &cfg,
            false,
        )?;

        let drafts_under_cache = load_mtp;
        let session = match session_context {
            Some(s) => compute_session_bytes_for(
                &cfg,
                drafts_under_cache,
                s.kv_format,
                cached_states,
                configured_prefill_chunk(),
                s.max_seq,
                s.checkpoints,
            )?,
            None => 0,
        };
        let fit_session = match session_context {
            Some(s) => {
                session.max(crate::engine::memory::budget_floor(s.kv_format) as u64)
            }
            None => 0,
        };
        let machine_memory = std::env::var("LILY_MEMORY_GB")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .map(|gb| (gb * (1u64 << 30) as f64) as u64)
            .or_else(physical_memory);
        let planned = expert_slots.is_none();
        let expert_slots = expert_slots.or_else(|| {
            #[cfg(target_os = "linux")]
            let memory_limit = native_footprint_limit(
                machine_memory,
                options.memory_limit,
                working_set,
            );
            #[cfg(not(target_os = "linux"))]
            let memory_limit = options.memory_limit;
            auto_expert_slots(
                loader.checkpoint(),
                &cfg,
                options.ngram_storage,
                load_mtp,
                load_vision,
                machine_memory,
                memory_limit,
                session,
                fit_session,
            )
        });
        let session_reserve =
            (planned && expert_slots.is_some() && session_context.is_some())
                .then_some(session);
        let expert_cache = match expert_slots {
            Some(n_slots) => {
                ensure!(
                    layout == CheckpointLayout::Lily,
                    "expert cache is not yet supported for oMLX qwen4_moe checkpoints"
                );
                let (num_layers, e) = (cfg.num_hidden_layers, cfg.num_experts);
                let store = ExpertStore::open(loader.checkpoint(), &cfg)?;
                let nocache =
                    std::env::var("LILY_EXPERT_NOCACHE").is_ok_and(|v| v == "1");
                if nocache {
                    store.set_nocache(true)?;
                }
                let usage_out = std::env::var_os("LILY_EXPERT_USAGE_OUT")
                    .map(PathBuf::from)
                    .or(expert_usage_out);
                let usage = expert_usage
                    .or_else(|| usage_out.clone().filter(|p| p.exists()))
                    .or_else(|| {
                        let next_to_it = dir.join("expert-usage.json");
                        next_to_it.exists().then_some(next_to_it)
                    });
                let ranking = match &usage {
                    Some(path) => UsageRanking::load(path)
                        .with_context(|| format!("expert usage {}", path.display()))?,
                    None => UsageRanking::uniform(num_layers, e),
                };
                let adapt =
                    std::env::var("LILY_EXPERT_ADAPT").map_or(true, |v| v != "0");
                let half_life = std::env::var("LILY_EXPERT_HALF_LIFE")
                    .ok()
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(LiveUsage::HALF_LIFE_TOKENS);
                ensure!(
                    n_slots >= 2 * e,
                    "an expert cache needs at least {} slots (two layers' worth), got {n_slots}",
                    2 * e
                );
                let before_slab = ctx.current_allocated() as u64;
                let mut cache = ExpertCache::new(
                    ctx,
                    n_slots,
                    num_layers,
                    e,
                    cfg.moe_intermediate_size,
                    h,
                    cfg.quantization,
                )?;
                let borrow_init = cache.plan_affine_borrow(
                    crate::experts::expert_cache::BorrowBudget {
                        total_budget_bytes: options
                            .memory_limit
                            .or(machine_memory)
                            .unwrap_or(working_set),
                        fixed_resident_bytes: before_slab,
                        kv_reserved_bytes: session.max(fit_session),
                        // Vision headroom stays 0 until `prefill.rs` wires
                        // vision borrow guards around image encoding.
                        vision_reserved_bytes: 0,
                        safety_margin_bytes: 0,
                    },
                );
                let init_slots =
                    borrow_init.as_ref().map_or(n_slots, |init| init.plan.base_slots);
                if let Some(init) = borrow_init {
                    cache = cache.with_borrow_init(init)?;
                }
                let live =
                    LiveUsage::new(&ranking, init_slots, cfg.num_experts_per_tok)
                        .with_half_life(Some(half_life));
                let lru_share_env = std::env::var("LILY_EXPERT_LRU_SHARE")
                    .ok()
                    .and_then(|v| v.parse::<f64>().ok());
                let lru_share = native_lru_share(
                    lru_share_env,
                    ranking.is_uniform(),
                    init_slots,
                    num_layers,
                    e,
                );
                let policy =
                    SlotPolicy::new(init_slots, num_layers, e, &ranking, lru_share)?;
                let pinned_slots = policy.pinned();
                eprintln!(
                    "expert cache: {n_slots} slots for {} experts, usage {}, live promotion {}, usage half-life {}, persisted to {}",
                    num_layers * e,
                    usage
                        .as_ref()
                        .map_or("uniform".to_string(), |p| p.display().to_string()),
                    if !adapt {
                        "off (LILY_EXPERT_ADAPT=0)"
                    } else if pinned_slots == 0 {
                        "off (no pinned slots)"
                    } else {
                        "on"
                    },
                    if half_life == 0 {
                        "off".to_string()
                    } else {
                        format!("{half_life} tokens")
                    },
                    usage_out
                        .as_ref()
                        .map_or("nowhere".to_string(), |p| p.display().to_string())
                );
                if nocache {
                    eprintln!(
                        "expert cache: expert reads bypass the page cache (LILY_EXPERT_NOCACHE)"
                    );
                }
                let prefetch = PrefetchSetup::from_env(num_layers, e)?;
                if let Some(p) = &prefetch {
                    eprintln!(
                        "expert cache: prefetch from a prediction file, {}",
                        p.describe()
                    );
                }
                cache
                    .fill_and_serve(store, policy, live, adapt, usage_out, prefetch)?;
                Some(cache)
            }
            None => {
                if std::env::var_os("LILY_EXPERT_PREFETCH_FILE").is_some() {
                    eprintln!(
                        "expert cache: not engaged, so LILY_EXPERT_PREFETCH_FILE is ignored"
                    );
                }
                None
            }
        };

        let layer_types = cfg.layer_types.clone();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for (idx, layer_type) in layer_types.iter().enumerate() {
            let p = format!("{prefix}layers.{idx}.");
            let ple = match &mut cfg.ple {
                Some(ple) if ple.layer == idx => Some(Box::new(dir_load_ple(
                    &loader,
                    &p,
                    layout,
                    h,
                    wide,
                    ple,
                    options.ngram_storage,
                )?)),
                _ => None,
            };
            let attn_hc = dir_load_hc(
                &loader,
                &format!("{p}attn_hyper_connection."),
                &cfg,
                true,
            )?;
            let mixer = match layer_type {
                LayerType::LinearAttention => {
                    MixerW::Gdn(Box::new(dir_load_gdn(&loader, &p, &cfg)?))
                }
                LayerType::FullAttention => {
                    MixerW::Attn(Box::new(dir_load_attn(&loader, &p, &cfg)?))
                }
            };
            let mlp_hc =
                dir_load_hc(&loader, &format!("{p}mlp_hyper_connection."), &cfg, true)?;
            let ffn = dir_load_ffn(
                &loader,
                &p,
                &cfg,
                expert_cache.as_ref().map(|c| (c, idx)),
            )?;
            let ffn = LendableMoe::new(ffn);
            layers.push(LayerW { ple, attn_hc, mixer, mlp_hc, ffn });
        }

        let mtp =
            if load_mtp { Some(Box::new(dir_load_mtp(&loader, &cfg)?)) } else { None };
        let vision = match (&cfg.vision, load_vision) {
            (Some(v), true) => {
                ensure!(
                    v.head_dim() == ATTN_D,
                    "vision head dim {} is not the compiled attention head dim {ATTN_D}",
                    v.head_dim()
                );
                MultimodalTower::Qwen4 {
                    cfg: v.clone(),
                    weights: Box::new(vision_weights::load(&loader, v)?),
                }
            }
            _ => MultimodalTower::None,
        };
        loader.finish()?;
        let slab_addrs = expert_cache
            .as_ref()
            .map(ExpertCache::buffer_addresses)
            .unwrap_or_default();
        let mut weight_buffers: Vec<Buffer> = recording
            .finish()
            .into_iter()
            .filter(|b| !slab_addrs.contains(&b.address()))
            .collect();

        let dflash2 = if let Some(df_dir) = dflash2_dir {
            let df = DFlash2Weights::load_with_pack(ctx, &df_dir, &cfg, dflash2_pack)?;
            let hybrid_note =
                if mtp.is_some() { ", hybrid MTP fallback enabled" } else { "" };
            eprintln!(
                "qwen4 dflash2: loaded {} layers (block_size={}, window={}, {}, {:.1} MiB{hybrid_note}) from {}",
                df.config.num_hidden_layers,
                df.config.block_size,
                df.config.sliding_window,
                dflash2_pack.label(),
                df.bytes as f64 / (1024.0 * 1024.0),
                df_dir.display(),
            );
            weight_buffers.extend(df.buffers.iter().cloned());
            Some(Box::new(df))
        } else {
            None
        };

        let mut checkpoint_id = checkpoint_id;
        if let Some(ref lora) = lora_set {
            lora.finish()?;
            checkpoint_id = format!("{checkpoint_id};lora={}", lora.identity());
            weight_buffers.extend(lora.buffers());
        }
        let loop_sidecar = if let Some(ref opts) = loop_opts {
            let sc = LoopSidecarWeights::load(ctx, &cfg, opts)?;
            if sc.num_passes > 1 {
                ensure!(
                    dflash2.is_none(),
                    "--loop-sidecar (num_passes > 1) cannot be combined with --dflash2 / LILY_DFLASH2"
                );
                ensure!(
                    !with_mtp,
                    "--loop-sidecar (num_passes > 1) cannot be combined with speculative decoding (--mtp-drafts > 0)"
                );
                ensure!(
                    kv_format != KvFormat::Nvfp4H,
                    "--loop-sidecar (num_passes > 1) cannot be combined with --kv-cache nvfp4h"
                );
            }
            eprintln!(
                "qwen4 loop: loaded core [{}..{}) T={}, adaptive={}, tau=({:.3}, {:.3}), {:.1} MiB from {}",
                sc.config.core_start,
                sc.config.core_end,
                sc.num_passes,
                sc.adaptive,
                sc.tau_p1,
                sc.tau_p2,
                sc.bytes as f64 / (1024.0 * 1024.0),
                sc.path.display(),
            );
            checkpoint_id = format!("{checkpoint_id};loop={}", sc.identity);
            weight_buffers.extend(sc.buffers.iter().cloned());
            Some(Box::new(sc))
        } else {
            None
        };

        let prefill_chunk = configured_prefill_chunk();

        let hasher = match &cfg.ple {
            Some(p) => Some(NgramHasher::new(
                &p.layer_multipliers,
                &p.head_vocab_sizes,
                &p.head_offsets,
                p.heads_per_ngram,
                p.eos_token_id,
            )?),
            None => None,
        };
        let gdn_gate = match cfg.gdn_gate {
            GateAct::Silu => GdnGate::Silu,
            GateAct::Sigmoid => GdnGate::Sigmoid,
        };
        let attn_scale = 1.0 / (cfg.head_dim as f32).sqrt();
        let gdn_scale = 1.0 / (cfg.linear_key_head_dim as f32).sqrt();
        let g16_row_invariant = use_g16_moe(ctx);
        let wide_ok = expert_cache.is_none()
            && g16_verify_enabled()
            && Self::trunk_wide_row_invariant(
                ctx,
                &cfg,
                &layers,
                &final_mixer,
                &lm_head,
            );
        let mtp_wide_row_invariant = g16_row_invariant && wide_ok;
        let has_drafter = mtp.is_some() || dflash2.is_some();
        let wide_verify_ok = expert_cache.is_none()
            && crate::engine::calibration::wide_verify_ok(effective_limit, working_set);
        let spec_max_drafts = if let Some(df) = &dflash2 {
            if with_mtp {
                options.mtp_drafts.clamp(1, df.config.max_drafts())
            } else {
                0
            }
        } else if mtp.is_some() && with_mtp {
            options.mtp_drafts.clamp(3, MAX_DRAFTS)
        } else {
            0
        };
        let verify_max_drafts = if !has_drafter {
            0
        } else if wide_verify_ok {
            MAX_DRAFTS
        } else {
            spec_max_drafts
        };
        let copy_verify_max = resolve_copy_verify_max(
            ctx,
            &cfg,
            has_drafter,
            wide_verify_ok,
            verify_max_drafts,
            prefill_chunk,
            dflash2.as_deref(),
        );
        let mut exec = Self {
            cfg,
            checkpoint_id,
            mapped: None,
            weight_buffers,
            embed_tokens,
            embed_paged: None,
            lm_head,
            draft_lm_head: None,
            final_mixer,
            layers,
            mtp,
            dflash2,
            loop_sidecar,
            expert_cache,
            vision,
            #[cfg(target_os = "linux")]
            ane_prefill: None,
            #[cfg(target_os = "linux")]
            ane_driver_key: None,
            ane_cache_tag: String::new(),
            hasher,
            attn_scale,
            gdn_scale,
            gdn_gate,
            kv_format,
            cached_states,
            prefill_chunk,
            // This loader's plan has no reserve for the streams.
            layer_group: 0,
            prefill_upfront: false,
            context_cap,
            planned_memory: machine_memory,
            memory_limit: effective_limit.map(|l| match machine_memory {
                Some(ram) => footprint_target(ram, Some(l)),
                None => l,
            }),
            session_reserve,
            acquire_reserve: None,
            draft_narrow: narrow_head_env(),
            draft_gate: draft_gate_env(),
            #[cfg(target_os = "linux")]
            default_drafts: if has_drafter { 2 } else { 0 },
            spec_max_drafts,
            verify_max_drafts,
            copy_verify_max,
            g16_row_invariant,
            mtp_wide_row_invariant,
            wide_row_invariant: wide_ok,
            wide_verify: wide_ok,
            hybrid_reduction: false,
            hc_unfused: crate::env_tuning::knobs().qwen_hc_unfused,
            hc_prefill_unfused: std::env::var_os("LILY_QWEN_HC_PREFILL_UNFUSED")
                .is_some(),
            hc_fuse_inj: std::env::var_os("LILY_HC_FUSE_INJ").is_none_or(|v| v != "0"),
            fused_qk_rows: std::env::var_os("LILY_FUSED_QK_ROWS")
                .is_none_or(|v| v != "0"),
            qsa_stage_bf16: qsa::qsa_stage_bf16_default(ctx, kv_format),
            draft_gate_force: std::env::var("LILY_DRAFT_GATE")
                .is_ok_and(|v| v == "force"),
            profile: std::env::var_os("LILY_PROFILE").is_some(),
            #[cfg(target_os = "linux")]
            trace_spec: crate::spec::control::trace_spec_env(),
            #[cfg(target_os = "linux")]
            tree_policy: super::tree::qwen4_tree_policy(
                (verify_max_drafts + 1)
                    .clamp(2, crate::kernels::qwen4_tree::TREE_MAX_NODES),
            ),
            #[cfg(target_os = "linux")]
            tree_overhead: super::tree::qwen4_tree_overhead(),
        };
        #[cfg(target_os = "linux")]
        {
            exec.configure_draft_depth(ctx);
            exec.prewarm_tree_pipelines(ctx)?;
        }
        Ok(exec)
    }

    /// Fixes how the target trunk's `Q5_K`/`Q6_K` GEMVs sum for the session
    /// ([`trunk_gemv_reduction`]). Under `Cm8F32` a row's bits depend on the
    /// rows of its pass, so the trunk stops being row-invariant: chains are no
    /// longer trimmed at the end of a generation. The confidence gate still cuts
    /// them ([`Self::hybrid_reduction`]). The MTP layer and the draft head keep
    /// `Standard`: they only propose.
    fn configure_trunk_reduction(&mut self, ctx: &MetalContext) {
        let reduction = trunk_gemv_reduction(ctx, self.spec_max_drafts > 0);
        if reduction == GemvReduction::default() {
            return;
        }
        if let LinearWeights::Gguf(head) = &self.lm_head {
            self.draft_lm_head = Some(LinearWeights::Gguf(head.clone()));
        }
        let mut hybrid = set_reduction(&mut self.lm_head, reduction);
        for layer in &mut self.layers {
            for w in layer.gemv_weights_mut() {
                hybrid |= set_reduction(w, reduction);
            }
        }
        if hybrid {
            self.hybrid_reduction = true;
            self.g16_row_invariant = false;
            self.mtp_wide_row_invariant = false;
            self.wide_row_invariant = false;
        }
    }

    #[cfg(target_os = "linux")]
    fn configure_draft_depth(&mut self, ctx: &MetalContext) {
        let affine_expert_ok =
            |a: &QuantWeights| matches!(a.bits, 4 | 8) && a.group_size == 64;
        let affine = self.cfg.gguf_down_cols.is_none()
            && self.cfg.hc_count == 4
            && ((self.cfg.hidden_size == 2560 && self.layers.len() == 48)
                || (self.cfg.hidden_size == 2048
                    && matches!(self.layers.len(), 40 | 48)))
            && self.draft_gate
            && !self.hc_unfused
            && self.layers.iter().all(|layer| {
                let f = layer.ffn.home();
                [&f.expert_gate, &f.expert_up, &f.expert_down]
                    .iter()
                    .all(|w| w.affine().is_ok_and(affine_expert_ok))
            })
            && self
                .layers
                .iter()
                .flat_map(|l| [&l.attn_hc, &l.mlp_hc])
                .chain([&self.final_mixer])
                .all(|hc| {
                    hc.affine().is_some_and(|(d, u, i)| {
                        fused_read_supported(
                            d,
                            u,
                            i,
                            self.cfg.hidden_size,
                            self.cfg.hc_count,
                        ) && crate::kernels::hc::wide_up_weight_supported(
                            u,
                            self.cfg.hidden_size,
                        )
                    })
                });
        let resident_q8 = self.cfg.hidden_size == 2048
            && matches!(self.layers.len(), 40 | 48)
            && self.layers.iter().all(|layer| {
                let f = layer.ffn.home();
                [&f.expert_gate, &f.expert_up, &f.expert_down].iter().all(|w| {
                    w.gguf().is_some_and(|g| {
                        g.parts.len() == 1 && g.parts[0].ty == GgmlType::Q8_0
                    })
                })
            });
        let outcome = resolve_default_draft_depth(DraftDepthConfig {
            has_loop_sidecar: self.loop_sidecar.is_some(),
            matrix_units: ctx.matrix_units(),
            has_mtp: self.mtp.is_some(),
            dflash2_max_drafts: self.dflash2.as_ref().map(|df| df.config.max_drafts()),
            expert_cache: self.expert_cache.is_some(),
            has_memory_limit: self.memory_limit.is_some(),
            kv_format: self.kv_format(),
            verify_max_drafts: self.verify_max_drafts,
            spec_max_drafts: self.spec_max_drafts,
            current_default_drafts: self.default_drafts,
            affine,
            resident_q8,
            wide_row_invariant: self.wide_row_invariant,
            draft_gate: self.draft_gate,
            adaptive_depth: adaptive_depth_env(),
        });
        self.default_drafts = outcome.default_drafts;
        if outcome.set_mtp_wide_row_invariant {
            self.mtp_wide_row_invariant = true;
        }
        self.spec_max_drafts = outcome.spec_max_drafts;
    }

    /// Whether a trunk row computes the same bits alone and in a verify pass of
    /// up to [`GEMV_MAX_ROWS_WIDE`] rows. Not where a weight takes
    /// [`GemvReduction::Cm8F32`], whose kernels, and so the rounding, change with
    /// the row count; [`Self::configure_trunk_reduction`] sets it after this has
    /// run and clears the flags itself.
    fn trunk_wide_row_invariant(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        layers: &[LayerW],
        final_mixer: &HcW,
        lm_head: &LinearWeights,
    ) -> bool {
        if !ctx.shader_int8()
            || cfg.hc_count > 4
            || crate::env_tuning::knobs().qwen_hc_unfused
        {
            return false;
        }
        let h = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let hc_ok = |hc: &HcW| -> bool {
            let Some((down, up, _)) = hc.gguf_parts() else {
                return false;
            };
            let up_align = match up.ty {
                GgmlType::Bf16 => 8,
                GgmlType::Q8_0 => 32,
                GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K => 256,
                _ => return false,
            };
            down.ty == GgmlType::Q8_0
                && h.is_multiple_of(32)
                && down.rows.is_multiple_of(up_align)
        };
        let lin_ok = |w: &LinearWeights| -> bool {
            let Some(g) = w.gguf() else {
                return false;
            };
            g.parts.iter().all(|p| {
                p.reduction == GemvReduction::Standard
                    && gemv_supports_wide(ctx, p.ty, p.cols, p.rows, GEMV_MAX_ROWS_WIDE)
            })
        };
        fn expert_one(w: &LinearWeights) -> Option<&QWeight> {
            match w.gguf() {
                Some(g) if g.parts.len() == 1 => Some(&g.parts[0]),
                _ => None,
            }
        }
        if !hc_ok(final_mixer) || !lin_ok(lm_head) {
            return false;
        }
        for layer in layers {
            if !hc_ok(&layer.attn_hc) || !hc_ok(&layer.mlp_hc) {
                return false;
            }
            if let Some(ple) = &layer.ple
                && (!lin_ok(&ple.key_proj) || !lin_ok(&ple.value_proj))
            {
                return false;
            }
            let mixer_ok = match &layer.mixer {
                MixerW::Gdn(g) => {
                    lin_ok(&g.in_proj_qkv)
                        && lin_ok(&g.in_proj_z)
                        && lin_ok(&g.in_proj_a)
                        && lin_ok(&g.in_proj_b)
                        && lin_ok(&g.out_proj)
                }
                MixerW::Attn(a) => {
                    lin_ok(&a.q_proj)
                        && lin_ok(&a.k_proj)
                        && lin_ok(&a.v_proj)
                        && lin_ok(&a.o_proj)
                        && lin_ok(&a.indexer.qk_proj)
                }
            };
            if !mixer_ok {
                return false;
            }
            let ffn = layer.ffn.home();
            if !lin_ok(&ffn.gate)
                || !lin_ok(&ffn.shared_gate)
                || !lin_ok(&ffn.shared.gate_proj)
                || !lin_ok(&ffn.shared.up_proj)
                || !lin_ok(&ffn.shared.down_proj)
            {
                return false;
            }
            let (Some(eg), Some(eu), Some(ed)) = (
                expert_one(&ffn.expert_gate),
                expert_one(&ffn.expert_up),
                expert_one(&ffn.expert_down),
            ) else {
                return false;
            };
            if eg.ty != eu.ty {
                return false;
            }
            let moe_ok = (moe_verify_grouped_supports(eg.ty, ed.ty)
                && eg.cols.is_multiple_of(256)
                && inter.is_multiple_of(256)
                && ed.cols == inter)
                || (eg.ty == GgmlType::Q8_0 && ed.ty == GgmlType::Q8_0 && inter == 512);
            if !moe_ok {
                return false;
            }
        }
        true
    }

    fn fit_context(
        &mut self,
        ctx: &MetalContext,
        limit: u64,
        checkpoints: usize,
        lend_kv: bool,
    ) -> Result<usize> {
        let mtp = self.mtp.is_some();
        let df_ring_total = |exec: &Self| -> Result<u64> {
            exec.dflash2_ring_bytes()
                .checked_mul(1 + checkpoints as u64)
                .context("DFlash2 session ring bytes overflow")
        };
        let peak = |exec: &Self, context: usize| -> Result<u64> {
            let capacity = (context + LOOKAHEAD).min(MAX_SEQ);
            Ok(compute_session_peak(
                &exec.cfg,
                mtp,
                exec.kv_format,
                exec.cached_states,
                exec.prefill_chunk,
                capacity,
                checkpoints,
            )?
            .saturating_add(df_ring_total(exec)?))
        };
        self.prefill_upfront = true;
        let ane = self.ane_non_vulkan_bytes() as u64;
        // A fitted load serves one session at a time. Say so before measuring,
        // so that the scratch measured is the scratch the engine allocates.
        self.acquire_reserve = Some(0);
        let measure = |exec: &Self, capacity: usize| -> Result<u64> {
            let before = ctx.current_allocated();
            let s = exec.new_batch_scratch(ctx, capacity)?;
            let scratch = ctx.current_allocated().saturating_sub(before);
            drop(s);
            let ane = exec.ane_non_vulkan_bytes();
            Ok((before + scratch + ane) as u64)
        };
        let longest = |exec: &Self, allocated: u64| -> Result<usize> {
            compute_longest_context(
                &exec.cfg,
                mtp,
                exec.kv_format,
                exec.cached_states,
                exec.prefill_chunk,
                exec.context_cap,
                limit.saturating_sub(allocated).saturating_sub(df_ring_total(exec)?),
                checkpoints,
            )
        };
        let (mut allocated, mut context);
        loop {
            match measure(self, self.context_cap.min(32768)) {
                Ok(a) => {
                    allocated = a;
                    context = longest(self, allocated)?;
                    if context + LOOKAHEAD >= 32768 || self.prefill_chunk <= 512 {
                        break;
                    }
                }
                Err(_) if self.prefill_chunk > 512 => {}
                Err(e) => return Err(e),
            }
            let smaller = self.prefill_chunk / 2;
            self.set_prefill_chunk(smaller)?;
        }
        if context > 32768 {
            allocated = measure(self, context)?;
            context = longest(self, allocated)?;
        }
        ensure!(
            context > 4096 || allocated + peak(self, context)? <= limit,
            "--memory-limit-gb {:.1} leaves {:.2} GB after {:.1} GB of weights and scratch: not even a 4096-token session fits",
            limit as f64 / (1u64 << 30) as f64,
            limit.saturating_sub(allocated) as f64 / 1e9,
            allocated as f64 / 1e9
        );
        self.context_cap = context;
        let session = peak(self, context)?;
        self.acquire_reserve = Some(session);
        // What a session at this context would take is the experts' until one
        // does.
        if lend_kv && let Some(cache) = self.expert_cache.as_mut() {
            let capacity = (context + LOOKAHEAD).min(MAX_SEQ);
            let bare = compute_session_peak(
                &self.cfg,
                mtp,
                self.kv_format,
                self.cached_states,
                self.prefill_chunk,
                capacity,
                0,
            )?;
            let layers = &self.layers;
            cache.enable_lending(
                allocated.saturating_sub(ane) + session,
                session.saturating_sub(bare),
                |layer| &layers[layer].ffn,
            )?;
        }
        Ok(context)
    }

    /// Live [`crate::experts::expert_cache::ExpertBorrowStats`] when streaming
    /// experts with dynamic KV/vision borrowing enabled (`None` on resident
    /// loads).
    #[allow(dead_code)]
    pub(crate) fn expert_borrow_stats(
        &self,
    ) -> Option<crate::experts::expert_cache::ExpertBorrowStats> {
        self.expert_cache.as_ref().and_then(ExpertCache::borrow_stats)
    }

    /// Reclaims borrowed expert slots BEFORE KV growth or expands into freed KV
    /// headroom on low-RAM streaming loads (no-op on resident loads).
    #[allow(dead_code)]
    pub(crate) fn prepare_kv_bytes(
        &self,
        new_kv_active: u64,
    ) -> Result<crate::experts::expert_cache::BorrowDelta> {
        match &self.expert_cache {
            Some(cache) => cache.prepare_kv_bytes(new_kv_active),
            None => Ok(crate::experts::expert_cache::BorrowDelta::default()),
        }
    }
}

/// Resolves the wide `ContextCopy` verification ceiling (`copy_verify_max`),
/// decoupled from neural `verify_max_drafts` (`<= MAX_DRAFTS`).
///
/// Defaults to `COPY_VERIFY_MAX` (`255`) on Linux when `wide_verify_ok` and
/// deferred GDN verify are available, clamped by `prefill_chunk - 1`,
/// `GDN_VERIFY_MAX_ROWS - 1`, and DFlash2's `MAT_CHUNK_ROWS - 1`. Honors
/// `LILY_COPY_VERIFY_MAX=<n>` for A/B sweeps or tighter overrides.
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_copy_verify_max_with(
    env_raw: Option<&str>,
    has_drafter: bool,
    wide_verify_ok: bool,
    gdn_wide_ok: bool,
    verify_max_drafts: usize,
    prefill_chunk: usize,
    gdn_max_rows: usize,
    dflash2_mat_cap: Option<usize>,
) -> usize {
    if !has_drafter {
        return 0;
    }
    let chunk_cap = prefill_chunk.saturating_sub(1);
    let dflash2_cap = dflash2_mat_cap.map_or(usize::MAX, |cap| cap.saturating_sub(1));
    let hard_cap = if wide_verify_ok && gdn_wide_ok {
        COPY_VERIFY_MAX
            .min(gdn_max_rows.saturating_sub(1))
            .min(chunk_cap)
            .min(dflash2_cap)
            .max(verify_max_drafts)
    } else {
        verify_max_drafts
    };
    let Some(raw) = env_raw else {
        return hard_cap;
    };
    match raw.trim().parse::<usize>() {
        Ok(n) => n.min(hard_cap),
        Err(_) => hard_cap,
    }
}

fn resolve_copy_verify_max(
    ctx: &MetalContext,
    cfg: &Qwen4ExpConfig,
    has_drafter: bool,
    wide_verify_ok: bool,
    verify_max_drafts: usize,
    prefill_chunk: usize,
    dflash2: Option<&DFlash2Weights>,
) -> usize {
    let gdn_layers = cfg
        .layer_types
        .iter()
        .filter(|t| matches!(t, LayerType::LinearAttention))
        .count();
    #[cfg(target_os = "linux")]
    let (gdn_wide_ok, gdn_max_rows) = {
        let heads = cfg.linear_num_value_heads;
        let ok = gdn_layers == 0
            || (crate::kernels::gdn::gdn_deferred_enabled(ctx)
                && cfg.linear_conv_kernel_dim == 4
                && heads > 0
                && cfg.linear_num_key_heads > 0
                && heads.is_multiple_of(cfg.linear_num_key_heads));
        let max_rows = if gdn_layers == 0 {
            COPY_VERIFY_MAX + 1
        } else {
            crate::kernels::gdn::GDN_VERIFY_MAX_ROWS
        };
        (ok, max_rows)
    };
    #[cfg(not(target_os = "linux"))]
    let (gdn_wide_ok, gdn_max_rows) = {
        let _ = (ctx, gdn_layers);
        (false, MAX_DRAFTS + 1)
    };
    let dflash2_mat_cap =
        dflash2.map(|df| df.config.sliding_window.min(crate::dflash2::MAT_CHUNK_ROWS));
    resolve_copy_verify_max_with(
        std::env::var("LILY_COPY_VERIFY_MAX").ok().as_deref(),
        has_drafter,
        wide_verify_ok,
        gdn_wide_ok,
        verify_max_drafts,
        prefill_chunk,
        gdn_max_rows,
        dflash2_mat_cap,
    )
}

/// Inputs governing default speculative draft depth selection for a loaded
/// [`Qwen4ExpGraphExec`]. Kept free of GPU handles so host unit tests can
/// cover resident GGUF (`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`Q8_0`), DFlash2-only,
/// affine, expert-cache, loop-sidecar, and non-NAX configurations directly.
#[cfg(any(target_os = "linux", test))]
#[derive(Clone, Copy, Debug)]
pub(super) struct DraftDepthConfig {
    pub(super) has_loop_sidecar: bool,
    pub(super) matrix_units: bool,
    pub(super) has_mtp: bool,
    pub(super) dflash2_max_drafts: Option<usize>,
    pub(super) expert_cache: bool,
    pub(super) has_memory_limit: bool,
    pub(super) kv_format: KvFormat,
    pub(super) verify_max_drafts: usize,
    pub(super) spec_max_drafts: usize,
    pub(super) current_default_drafts: usize,
    pub(super) affine: bool,
    pub(super) resident_q8: bool,
    pub(super) wide_row_invariant: bool,
    pub(super) draft_gate: bool,
    pub(super) adaptive_depth: bool,
}

/// Resolved default draft depth and speculative cap updates produced by
/// [`resolve_default_draft_depth`].
#[cfg(any(target_os = "linux", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DraftDepthOutcome {
    pub(super) default_drafts: usize,
    pub(super) spec_max_drafts: usize,
    pub(super) set_mtp_wide_row_invariant: bool,
}

/// Pure host decision logic for [`Qwen4ExpGraphExec::configure_draft_depth`].
///
/// Resident Qwen4 GGUF checkpoints with wide verify support (`Q4_K`, `Q5_K`,
/// `Q6_K`, `IQ4_XS`, `Q8_0`) and a loaded DFlash2 assistant select up to
/// `GEMV_MAX_ROWS_WIDE - 1` (`7`) default drafts when confidence gating and
/// adaptive depth are active, even when no MTP head is loaded. Preserves
/// existing loop-sidecar, non-NAX, expert-cache, affine, resident-Q8 MTP, and
/// `--mtp-drafts 0` (`spec_max_drafts == 0`) behavior.
#[cfg(any(target_os = "linux", test))]
pub(super) fn resolve_default_draft_depth(cfg: DraftDepthConfig) -> DraftDepthOutcome {
    if cfg.has_loop_sidecar {
        return DraftDepthOutcome {
            default_drafts: 0,
            spec_max_drafts: cfg.spec_max_drafts,
            set_mtp_wide_row_invariant: false,
        };
    }
    let unchanged = DraftDepthOutcome {
        default_drafts: cfg.current_default_drafts,
        spec_max_drafts: cfg.spec_max_drafts,
        set_mtp_wide_row_invariant: false,
    };
    let has_drafter = cfg.has_mtp || cfg.dflash2_max_drafts.is_some();
    let resident = cfg.matrix_units
        && has_drafter
        && cfg.spec_max_drafts > 0
        && !cfg.expert_cache
        && !cfg.has_memory_limit
        && matches!(cfg.kv_format, KvFormat::Q8 | KvFormat::Q4)
        && cfg.verify_max_drafts == MAX_DRAFTS;
    if !resident {
        return unchanged;
    }
    let resident_gguf_dflash2 =
        cfg.dflash2_max_drafts.is_some() && cfg.wide_row_invariant;
    if !cfg.resident_q8 && !cfg.affine && !resident_gguf_dflash2 {
        return unchanged;
    }
    let mut default_drafts = cfg.current_default_drafts;
    if cfg.resident_q8 && cfg.dflash2_max_drafts.is_none() {
        default_drafts = 3;
    }
    if !(cfg.affine || cfg.wide_row_invariant) || !cfg.adaptive_depth {
        return DraftDepthOutcome {
            default_drafts,
            spec_max_drafts: cfg.spec_max_drafts,
            set_mtp_wide_row_invariant: false,
        };
    }
    let wide = GEMV_MAX_ROWS_WIDE - 1;
    let next_default = match cfg.dflash2_max_drafts {
        Some(df_max) if cfg.draft_gate => wide.min(df_max),
        Some(_) => {
            return DraftDepthOutcome {
                default_drafts,
                spec_max_drafts: cfg.spec_max_drafts,
                set_mtp_wide_row_invariant: false,
            };
        }
        None => wide,
    };
    DraftDepthOutcome {
        default_drafts: next_default,
        spec_max_drafts: cfg.spec_max_drafts.max(next_default),
        set_mtp_wide_row_invariant: true,
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/graph_ir/qwen4exp_load.rs"]
mod tests;

#[cfg(all(test, target_os = "linux"))]
#[path = "../../../tests/unit/graph_ir/qwen4exp_draft_head.rs"]
mod draft_head_tests;
