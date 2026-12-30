//! GPU token sampling: penalties, temperature, top-k / top-p / min-p, and the
//! draw itself, so pipelined decode never moves logits to the host.

use std::cell::Cell;

use anyhow::{Result, ensure};

use crate::kernels::elementwise::{ARGMAX_GROUPS, argmax_f32, argmax_groups_for};
use crate::kernels::{f32_bytes, u32_bytes};
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion, Param};
use crate::tensor::{DType, Tensor};

const SOURCE: &str = "";
const TG: usize = 1024;
const PREP_TG: usize = 256;
const PREP_GROUPS: usize = 64;
const PREP_GROUPS_MAX: usize = 256;
/// Largest candidate set the kernel considers; larger `top_k` values (and
/// "no top-k") are capped here.
pub const SAMPLE_K_CAP: usize = 1024;

/// One request's sampling configuration. `temperature == 0` means greedy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    /// `0` disables top-k (subject to [`SAMPLE_K_CAP`]).
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
    /// The draw may only return ids of the mask its [`SamplerScratch`] holds
    /// ([`SamplerScratch::set_mask`]). Set per draw by [`crate::constraint::arm`],
    /// never by a request.
    pub masked: bool,
}

impl SamplingParams {
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: 0,
            masked: false,
        }
    }

    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 || self.top_k == 1
    }

    pub fn uses_penalties(&self) -> bool {
        self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
            || self.repetition_penalty != 1.0
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.temperature.is_finite() && self.temperature >= 0.0,
            "temperature must be a finite number >= 0"
        );
        ensure!(
            self.top_p.is_finite() && self.top_p > 0.0 && self.top_p <= 1.0,
            "top_p must be in (0, 1]"
        );
        ensure!(
            self.min_p.is_finite() && (0.0..=1.0).contains(&self.min_p),
            "min_p must be in [0, 1]"
        );
        ensure!(
            self.repetition_penalty.is_finite() && self.repetition_penalty > 0.0,
            "repetition_penalty must be > 0"
        );
        ensure!(
            self.presence_penalty.is_finite() && self.frequency_penalty.is_finite(),
            "penalties must be finite"
        );
        Ok(())
    }

    /// The parameters as the kernel consumes them: greedy becomes an exact
    /// top-1 draw (penalties still apply), and the candidate cap is enforced.
    fn effective(&self) -> (f32, usize) {
        if self.is_greedy() {
            (1.0, 1)
        } else {
            let k = if self.top_k == 0 {
                SAMPLE_K_CAP
            } else {
                self.top_k.min(SAMPLE_K_CAP)
            };
            (self.temperature, k)
        }
    }
}

/// Threadgroups of the two-phase selection's first phase
/// (`LILY_SAMPLE_LOCAL_GROUPS` overrides it, for measurement) and the
/// largest candidate count it serves (the shader's SAMPLE_LOCAL_K_MAX).
const LOCAL_GROUPS: usize = 64;
const LOCAL_GROUPS_MAX: usize = 256;
const LOCAL_K_MAX: usize = 64;

fn prep_groups(ctx: &MetalContext) -> usize {
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| {
        std::env::var("LILY_SAMPLE_PREP_GROUPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|n| (1..=PREP_GROUPS_MAX).contains(n))
    });
    // Hill-climbed on M5 Ultra (80-core G17D, 2026-12-24): PREP_GROUPS=256 +
    // LOCAL_GROUPS=32 cut V=248320 top-k=20 sampling by 19.5% (53.3 -> 42.9 us,
    // 4/4 interleaved wins).
    env.unwrap_or_else(|| {
        #[cfg(target_os = "linux")]
        if ctx.is_m5_ultra() {
            return 256;
        }
        let _ = ctx;
        PREP_GROUPS
    })
}

fn local_groups(ctx: &MetalContext) -> usize {
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| {
        std::env::var("LILY_SAMPLE_LOCAL_GROUPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|n| (1..=LOCAL_GROUPS_MAX).contains(n))
    });
    env.unwrap_or_else(|| {
        #[cfg(target_os = "linux")]
        if ctx.is_m5_ultra() {
            return 32;
        }
        let _ = ctx;
        LOCAL_GROUPS
    })
}

/// Per-engine sampler buffers, sized for one vocabulary.
pub struct SamplerScratch {
    /// F32 `[V]`: penalised, temperature-scaled logits.
    adjusted: Tensor,
    /// U32 `[V]`: how often each id was emitted in the current request.
    counts: Tensor,
    /// F32 `[PREP_GROUPS_MAX]`: per-threadgroup maxima of the adjusted logits.
    maxima: Tensor,
    /// Partials for the exact argmax the greedy path uses.
    argmax_partials: Tensor,
    /// U32 `[LOCAL_GROUPS_MAX * LOCAL_K_MAX]`: the slices' top-k ids of the
    /// two-phase selection.
    local_ids: Tensor,
    /// U32 `[ceil(V / 32)]`: one bit per id a masked draw may return.
    mask: Tensor,
    /// Bits set in `mask`; 0 until the first [`Self::set_mask`].
    allowed: Cell<usize>,
}

impl SamplerScratch {
    pub fn new(ctx: &MetalContext, vocab: usize) -> Result<Self> {
        Ok(Self {
            adjusted: Tensor::zeros(ctx, &[vocab], DType::F32)?,
            counts: Tensor::zeros(ctx, &[vocab], DType::U32)?,
            maxima: Tensor::zeros(ctx, &[PREP_GROUPS_MAX], DType::F32)?,
            argmax_partials: Tensor::zeros(ctx, &[2 * ARGMAX_GROUPS], DType::U32)?,
            local_ids: Tensor::zeros(
                ctx,
                &[LOCAL_GROUPS_MAX * LOCAL_K_MAX],
                DType::U32,
            )?,
            mask: Tensor::zeros(ctx, &[vocab.div_ceil(32)], DType::U32)?,
            allowed: Cell::new(0),
        })
    }

    /// Sets the ids the next masked draw may return: bit `i % 32` of
    /// `words[i / 32]` allows id `i`. Ids past the end of `words` are
    /// blocked, bits past the vocabulary are dropped. The GPU must be idle
    /// on this scratch.
    ///
    /// A mask that allows nothing is an error, and leaves the scratch
    /// refusing masked draws: with every logit at `-inf` the top-k selection
    /// finds no candidate, takes the id `0xFFFFFFFF` of an empty slot and
    /// reads the logits 16 GB past their buffer.
    pub fn set_mask(&self, words: &[u32]) -> Result<()> {
        self.allowed.set(0);
        let (bits, allowed) = clip_mask(words, self.vocab());
        ensure!(allowed > 0, "the token mask allows no token of the vocabulary");
        self.mask.write_bytes(bytemuck::cast_slice(&bits))?;
        self.allowed.set(allowed);
        Ok(())
    }

    /// Greedy rows have no histogram updates or draft distribution reads.
    /// Reuse idle top-k scratch for the two partial arrays. A tiny vocabulary
    /// may leave too little room, in which case use the scalar path.
    #[cfg(target_os = "linux")]
    pub(crate) fn try_argmax_rows(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        logits: &Tensor,
        draws: &Tensor,
        rows: usize,
    ) -> Result<bool> {
        let groups = argmax_groups_for(ctx);
        if rows < 2 || rows > self.adjusted.numel().min(self.local_ids.numel()) / groups
        {
            return Ok(false);
        }
        super::elementwise::argmax_rows(
            ctx,
            pass,
            logits,
            &self.adjusted,
            &self.local_ids,
            draws,
            rows,
            self.vocab(),
        )?;
        Ok(true)
    }

    /// Undoes one count of `token` (a draw that was discarded). No committed
    /// pass may touch the counts (greedy draft passes never bind them).
    pub fn uncount(&self, token: u32) {
        let i = token as usize;
        if i >= self.counts.numel() {
            return;
        }
        // SAFETY: shared-storage buffer, GPU idle by contract, index in range.
        unsafe {
            let p = self.counts.contents_ptr().cast::<u32>().add(i);
            *p = (*p).saturating_sub(1);
        }
    }

    /// Undo only the rejected suffix after verification. The fresh draw at
    /// the end of the kept prefix is already counted, even on an early stop.
    /// As for [`Self::uncount`], the GPU must be idle on the histogram.
    pub(crate) fn uncount_rejected(&self, draws: &[u32], kept: usize) {
        for &token in &draws[kept..] {
            self.uncount(token);
        }
    }

    /// Clears the emission histogram at the start of a request. The GPU must
    /// be idle on this scratch.
    pub fn reset_counts(&self) {
        self.counts.zero_fill();
    }

    /// Takes over `other`'s emission histogram (a request moving between
    /// the engine's sampler and a batch slot's). The GPU must be idle on
    /// both scratches.
    pub fn copy_counts_from(&self, other: &SamplerScratch) -> Result<()> {
        ensure!(
            other.counts.numel() == self.counts.numel(),
            "sampler scratches for different vocabularies"
        );
        self.counts.write_bytes(other.counts.contents())
    }

    pub fn vocab(&self) -> usize {
        self.adjusted.numel()
    }

    /// The emission histogram, for tests. The GPU must be idle on it.
    #[cfg(test)]
    pub fn counts(&self) -> Result<Vec<u32>> {
        self.counts.to_u32()
    }
}

/// The distributions the draft head drew its proposals from, one slot per
/// draft: the kept candidate ids, their probabilities normalised over the
/// kept mass, and the kept count. Written by [`sample_draft_f32`] on the
/// GPU and read by [`sample_spec_f32`] in the verify pass that checks the
/// proposal, so nothing about them crosses to the host.
pub struct DraftDists {
    ids: Tensor,
    probs: Tensor,
    counts: Tensor,
}

/// One slot of a [`DraftDists`].
pub struct DraftDist {
    ids: Tensor,
    probs: Tensor,
    count: Tensor,
}

impl DraftDists {
    pub fn new(ctx: &MetalContext, slots: usize) -> Result<Self> {
        Ok(Self {
            ids: Tensor::zeros(ctx, &[slots * SAMPLE_K_CAP], DType::U32)?,
            probs: Tensor::zeros(ctx, &[slots * SAMPLE_K_CAP], DType::F32)?,
            counts: Tensor::zeros(ctx, &[slots], DType::U32)?,
        })
    }

    pub fn slot(&self, i: usize) -> Result<DraftDist> {
        Ok(DraftDist {
            ids: self.ids.view(i * SAMPLE_K_CAP, &[SAMPLE_K_CAP])?,
            probs: self.probs.view(i * SAMPLE_K_CAP, &[SAMPLE_K_CAP])?,
            count: self.counts.view(i, &[1])?,
        })
    }

    /// Raw GPU buffers `(ids, probs, counts)` for kernels (e.g. DFlash2's
    /// selector) that populate slots `0..num_pred` directly on the GPU.
    pub(crate) fn raw_buffers(&self) -> (&Tensor, &Tensor, &Tensor) {
        (&self.ids, &self.probs, &self.counts)
    }

    /// Writes point-mass (`q(d) = 1.0`) draft distributions for `drafts` so
    /// [`sample_spec_f32`] performs exact Leviathan–Chen speculative sampling
    /// against deterministic external proposals (such as `ContextCopy`).
    ///
    /// Caller must ensure no GPU pass is concurrently reading or writing
    /// `self` (e.g. after `finish_speculation` has waited on the draft pass).
    pub fn write_point_mass(&self, drafts: &[u32]) -> Result<()> {
        let cap = self.counts.numel();
        ensure!(
            drafts.len() <= cap,
            "{} point-mass drafts exceed DraftDists capacity {cap}",
            drafts.len()
        );
        for (i, &tok) in drafts.iter().enumerate() {
            let slot = self.slot(i)?;
            slot.ids.view(0, &[1])?.write_bytes(&tok.to_ne_bytes())?;
            slot.probs.view(0, &[1])?.write_bytes(&1.0f32.to_ne_bytes())?;
            slot.count.write_bytes(&1u32.to_ne_bytes())?;
        }
        Ok(())
    }
}

/// The RNG index of the draft head's draw for the proposal that the
/// request's draw `step` will check: its own domain (high bit set), so it
/// never shares a uniform with the trunk's draws or the residual draws.
pub fn draft_step(step: usize) -> usize {
    step | 0x4000_0000
}

/// The sampler the draft head draws with: the request's temperature and
/// truncation, without the penalties (the proposals are not emissions and
/// the draft pass never binds the histogram).
pub fn draft_params(params: &SamplingParams) -> SamplingParams {
    SamplingParams {
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        repetition_penalty: 1.0,
        // The mask is the trunk's next draw's, not a proposal's.
        masked: false,
        ..*params
    }
}

/// The sampler runs when the draw is not an exact argmax: sampling, or
/// greedy with penalties or a mask (a top-1 draw over the adjusted logits).
pub fn samples(params: &SamplingParams) -> bool {
    !params.is_greedy() || params.uses_penalties() || params.masked
}

/// `words` cut or zero-extended to a mask over `vocab` ids, with the number
/// of ids it allows.
fn clip_mask(words: &[u32], vocab: usize) -> (Vec<u32>, usize) {
    let mut bits = words[..words.len().min(vocab.div_ceil(32))].to_vec();
    bits.resize(vocab.div_ceil(32), 0);
    if !vocab.is_multiple_of(32)
        && let Some(last) = bits.last_mut()
    {
        *last &= (1 << (vocab % 32)) - 1;
    }
    let allowed = bits.iter().map(|w| w.count_ones() as usize).sum();
    (bits, allowed)
}

/// What a draw needs beyond the plain kernel.
enum Draw<'a> {
    Plain,
    /// Export the kept distribution to the slot.
    Draft(&'a DraftDist),
    /// Speculative draw against the slot's distribution and its proposal.
    Spec(&'a DraftDist, &'a Tensor),
}

#[allow(clippy::too_many_arguments)]
fn encode_draw(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    scratch: &SamplerScratch,
    params: &SamplingParams,
    step: Param<'_>,
    out: &Tensor,
    draw: Draw<'_>,
) -> Result<()> {
    let v = logits.numel();
    ensure!(v > 0 && logits.dtype() == DType::F32, "logits must be F32 [V]");
    ensure!(scratch.vocab() == v, "sampler scratch sized for a different vocabulary");
    ensure!(out.numel() == 1 && out.dtype() == DType::U32, "out must be U32 [1]");
    params.validate()?;
    let (temperature, mut top_k) = params.effective();
    if params.masked {
        // No more candidates than allowed ids, and never none (`set_mask`).
        let allowed = scratch.allowed.get();
        ensure!(allowed > 0, "masked draw without a token mask");
        top_k = top_k.min(allowed);
    }
    let penalties = u32_bytes(usize::from(params.uses_penalties()));
    let pg = prep_groups(ctx);
    let prepare =
        if params.masked { "sample_prepare_masked_f32" } else { "sample_prepare_f32" };
    let prepare = ctx.pipeline(prepare, SOURCE, MslVersion::V3_1)?;
    let bindings = [
        logits.binding(),
        scratch.adjusted.binding(),
        scratch.counts.binding(),
        scratch.maxima.binding(),
        scratch.mask.binding(),
    ];
    pass.dispatch_at(
        &prepare,
        &bindings[..if params.masked { 5 } else { 4 }],
        &[
            &f32_bytes(temperature),
            &f32_bytes(params.presence_penalty),
            &f32_bytes(params.frequency_penalty),
            &f32_bytes(params.repetition_penalty),
            &u32_bytes(v),
            &penalties,
            &u32_bytes(pg),
        ],
        Grid::Threadgroups { groups: (pg, 1, 1), threadgroup: (PREP_TG, 1, 1) },
    )?;
    pass.level_barrier(&[&scratch.adjusted, &scratch.maxima])?;
    // Two phases for small k (the server's top-k 20): threadgroups each
    // select their slice's top-k, and the draw selects over the union.
    // Never under a mask: a slice can hold no allowed id, and a selection
    // over `-inf` alone reads out of bounds (`SamplerScratch::set_mask`).
    let groups = local_groups(ctx);
    let two_phase = !params.masked
        && top_k <= LOCAL_K_MAX
        && v > 4 * groups * top_k
        && two_phase_on();
    let (select_v, mapped) = if two_phase {
        let local = ctx.pipeline("sample_local_topk_f32", SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &local,
            &[
                scratch.adjusted.binding(),
                scratch.maxima.binding(),
                scratch.local_ids.binding(),
            ],
            &[&u32_bytes(top_k), &u32_bytes(v), &u32_bytes(groups), &u32_bytes(pg)],
            Grid::Threadgroups { groups: (groups, 1, 1), threadgroup: (TG, 1, 1) },
        )?;
        pass.level_barrier(&[&scratch.local_ids])?;
        (groups * top_k, 1usize)
    } else {
        (v, 0usize)
    };
    let (name, mut buffers) = match &draw {
        Draw::Plain => ("sample_f32", Vec::new()),
        Draw::Draft(dist) => (
            "sample_draft_f32",
            vec![dist.ids.binding(), dist.probs.binding(), dist.count.binding()],
        ),
        Draw::Spec(dist, draft) => {
            ensure!(
                draft.numel() == 1 && draft.dtype() == DType::U32,
                "draft must be U32 [1]"
            );
            (
                "sample_spec_f32",
                vec![
                    dist.ids.binding(),
                    dist.probs.binding(),
                    dist.count.binding(),
                    draft.binding(),
                ],
            )
        }
    };
    let mut bindings = vec![
        scratch.adjusted.binding(),
        scratch.maxima.binding(),
        scratch.counts.binding(),
        out.binding(),
    ];
    bindings.append(&mut buffers);
    // The candidate map binds after the draw's own buffers and before the
    // constants (unused unless `mapped`).
    bindings.push(scratch.local_ids.binding());
    let select = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &select,
        &bindings,
        &[
            Param::F32(params.top_p),
            Param::F32(params.min_p),
            Param::U32(top_k as u32),
            Param::U32(select_v as u32),
            Param::U32((params.seed & 0xffff_ffff) as u32),
            Param::U32((params.seed >> 32) as u32),
            step,
            Param::U32(u32::from(params.uses_penalties())),
            Param::U32(mapped as u32),
            Param::U32(pg as u32),
        ],
        Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (TG, 1, 1) },
    )
}

/// `LILY_SAMPLE_TWO_PHASE=0` keeps every draw on the single-threadgroup
/// selection (for measurement).
fn two_phase_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LILY_SAMPLE_TWO_PHASE").as_deref() != Ok("0"))
}

/// Encodes one draw from `logits` (F32 `[V]`) into `out` (U32 `[1]`);
/// `step` indexes the request's draws for the RNG.
pub fn sample_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    scratch: &SamplerScratch,
    params: &SamplingParams,
    step: usize,
    out: &Tensor,
) -> Result<()> {
    sample_f32_dyn(ctx, pass, logits, scratch, params, Param::U32(step as u32), out)
}

/// [`sample_f32`] with a dynamic RNG draw index (`Param::U32` or `Param::Gpu`),
/// allowing pre-encoded command buffers to read the current step from GPU memory.
pub fn sample_f32_dyn(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    scratch: &SamplerScratch,
    params: &SamplingParams,
    step: Param<'_>,
    out: &Tensor,
) -> Result<()> {
    if !samples(params) {
        // Exact and cheap: the multi-threadgroup argmax.
        return argmax_f32(ctx, pass, logits, &scratch.argmax_partials, out);
    }
    encode_draw(ctx, pass, logits, scratch, params, step, out, Draw::Plain)
}

/// The draft head's draw of one proposal: as [`sample_f32`], and under a
/// sampler that samples the kept distribution goes to `dist` for the
/// verify pass. Greedy proposals (an argmax) export nothing: the verify
/// pass compares them exactly.
#[allow(clippy::too_many_arguments)]
pub fn sample_draft_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    scratch: &SamplerScratch,
    params: &SamplingParams,
    step: usize,
    out: &Tensor,
    dist: &DraftDist,
) -> Result<()> {
    if !samples(params) {
        return argmax_f32(ctx, pass, logits, &scratch.argmax_partials, out);
    }
    encode_draw(
        ctx,
        pass,
        logits,
        scratch,
        params,
        Param::U32(step as u32),
        out,
        Draw::Draft(dist),
    )
}

/// [`sample_draft_f32`] that also writes the proposal's probability under
/// the head into `prob` (F32 `[1]`), for the draft gate: an argmax's
/// softmax maximum computed with it (`sums` holds `ARGMAX_GROUPS` floats),
/// or under a sampler the top probability of the logits beside the draw.
#[allow(clippy::too_many_arguments)]
pub fn sample_draft_prob_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    scratch: &SamplerScratch,
    params: &SamplingParams,
    step: usize,
    out: &Tensor,
    dist: &DraftDist,
    prob: &Tensor,
    sums: &Tensor,
) -> Result<()> {
    if !samples(params) {
        return crate::kernels::elementwise::argmax_prob_f32(
            ctx,
            pass,
            logits,
            &scratch.argmax_partials,
            sums,
            out,
            prob,
        );
    }
    crate::kernels::glm53::top_prob(ctx, pass, logits, prob, logits.numel())?;
    encode_draw(
        ctx,
        pass,
        logits,
        scratch,
        params,
        Param::U32(step as u32),
        out,
        Draw::Draft(dist),
    )
}

/// The verify pass's draw for a row whose proposal `draft` (U32 `[1]`) the
/// draft head drew from `dist`: speculative sampling, which returns the
/// proposal exactly when it accepts it and otherwise a token from the
/// residual, distributed overall exactly as [`sample_f32`] would draw.
/// Under a greedy sampler this is the plain argmax (the proposal was one
/// too, and equality is the acceptance test).
#[allow(clippy::too_many_arguments)]
pub fn sample_spec_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    scratch: &SamplerScratch,
    params: &SamplingParams,
    step: usize,
    dist: &DraftDist,
    draft: &Tensor,
    out: &Tensor,
) -> Result<()> {
    if !samples(params) {
        return argmax_f32(ctx, pass, logits, &scratch.argmax_partials, out);
    }
    encode_draw(
        ctx,
        pass,
        logits,
        scratch,
        params,
        Param::U32(step as u32),
        out,
        Draw::Spec(dist, draft),
    )
}

/// Row ordering belongs to the graph. Some graphs explicitly fence each
/// draw (including the last, before a folded draft head), while others
/// retain their own dispatch ordering.
pub(crate) enum VerifyBarriers {
    AfterEachRow,
    /// Count the draw as a dependency level in concurrent graph profiles.
    AfterEachLevel,
    None,
}

/// A target pass samples row `r` against input `r + 1` when the model has
/// staged the matching distribution. The final row is always a plain draw.
pub(crate) struct VerifySampling<'a> {
    pub logits: &'a Tensor,
    pub tokens: &'a Tensor,
    pub draws: &'a Tensor,
    pub sampler: &'a SamplerScratch,
    pub params: &'a SamplingParams,
    pub step0: usize,
    pub rows: usize,
    pub use_spec: bool,
    pub barriers: VerifyBarriers,
}

impl VerifySampling<'_> {
    fn after_draw(&self, pass: &ComputePass<'_>) -> Result<()> {
        match self.barriers {
            VerifyBarriers::AfterEachRow => pass.memory_barrier(),
            VerifyBarriers::AfterEachLevel => pass.level_barrier(&[self.draws]),
            VerifyBarriers::None => Ok(()),
        }
    }

    pub fn encode(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        dist: impl Fn(usize) -> Result<DraftDist>,
    ) -> Result<()> {
        #[cfg(target_os = "linux")]
        if !samples(self.params)
            && self.sampler.try_argmax_rows(
                ctx,
                pass,
                self.logits,
                self.draws,
                self.rows,
            )?
        {
            // A folded draft may consume the draws in this same pass.
            return self.after_draw(pass);
        }
        let vocab = self.sampler.vocab();
        for r in 0..self.rows {
            let logits = self.logits.view(r * vocab, &[vocab])?;
            let out = self.draws.view(r, &[1])?;
            let step = self.step0 + r;
            if self.use_spec && r + 1 < self.rows {
                let draft = self.tokens.view(r + 1, &[1])?;
                sample_spec_f32(
                    ctx,
                    pass,
                    &logits,
                    self.sampler,
                    self.params,
                    step,
                    &dist(r)?,
                    &draft,
                    &out,
                )?;
            } else {
                sample_f32(ctx, pass, &logits, self.sampler, self.params, step, &out)?;
            }
            self.after_draw(pass)?;
        }
        Ok(())
    }
}

/// The kernel's uniform draw for `(seed, step)`, for tests and replay.
pub fn uniform_for(seed: u64, step: u32) -> f32 {
    let mut z = seed.wrapping_add((step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as u32) as f32 * (1.0 / 16_777_216.0)
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/sample.rs"]
mod tests;
