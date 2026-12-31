//! Standalone Graph IR execution engine for DeepSeek V4 Flash
//! (`deepseek4` / `deepseek_v4`, GGUF and oMLX).
//!
//! This module drives Lily's native DeepSeek V4, GLM 5.3, and Inkling 2
//! Vulkan/Metal kernels directly from a validated [`ModelGraphSpec`] and
//! [`crate::deepseek4::config::Config`] metadata, with zero dependency on
//! `crate::deepseek4::Ds4Model` or `crate::deepseek4::engine`.
//!
//! All fast paths from the dedicated DeepSeek V4 backend are preserved verbatim
//! for both M5 Max and M4:
//! - F32 activations and 4-stream manifold-constrained hyper-connections
//!   (`glm53::hc_post_mix`, `glm53::hc_pre2`, `deepseek4::out_collapse`).
//! - MLA attention with compressed KV and indexer rings (`comp_pool`,
//!   `comp_ring`, `kv_store`, `indexer_q`, `indexer_scores`, `topk`,
//!   `attend_fused_with`, overlapped `ring_store`) and the separate 8-call
//!   `glm53::gemm_bx_with` loop for `out_a` during prefill.
//! - Routed MoE (`deepseek4::router`, `x_f16_iq2` + `glm53::moe_gate_up_xh`,
//!   `glm53::moe_grouped_tiles(..., MoeTiles::R64)` prefill, `glm53::moe_down`,
//!   and OCP MXFP4 via `inkling2::moe_proj` + `inkling2::moe_down_sum`), plus
//!   `glm53::GemvMode::R2` (`sets_chunked`) and `glm53::gemm_bx`.
//! - [`PREFILL_CHUNK`] = 4096 with 1-layer-per-pass pipelining (at most 2
//!   passes in flight) and a 4-cut pass schedule for synchronous decode/verify.
//! - Continuous batching via [`crate::engine::rows::{BatchScratch, Layout}`],
//!   ring persistence matching `deepseek4` checkpoints (with `-mu{}-m8{}`
//!   identity gating on Linux), and memory accounting helpers.

use std::collections::VecDeque;
use std::io::Read;
use std::path::Path;
use std::rc::Rc;

use anyhow::{Context as _, Result, bail, ensure};
use rayon::prelude::*;

use crate::deepseek4::config::Config;
use crate::deepseek4::engram::{
    ENGRAM_TABLE, EngramTable, advance_hist, engram_hash, resolve_engram_source,
};
use crate::deepseek4::schema::{DsparkMeta, validate_dspark};
use crate::deepseek4::tokenizer;
use crate::engine::cache::{Ring, clone_tensor, host_copy};
use crate::engine::calibration::wide_verify_ok;
use crate::engine::ngram::NgramTable;
use crate::engine::{
    Draw, LoadOptions, PrefixVisitor, ScratchApi, Segment, checkpoint,
    expect_layout_end, rows,
};
use crate::gguf::{GgmlType, Gguf, Mapped};
use crate::glm53::mlx::{MlxReader, dir_checkpoint_id, quant_spec, read_raw_bytes};
use crate::graph_ir::engine::ExecutorMemory;
use crate::graph_ir::scratch::UnifiedScratch;
use crate::graph_ir::spec::{
    GraphOp, ModelGraphSpec, expand_layer_template, strip_weight_suffix,
};
use crate::kernels::deepseek4::{self as d, CompRows, CompressorGpu, RawWindow};
use crate::kernels::glm53::{
    self as k, GemmLayout, GemvLayout, GemvMode, MoeGroupScratch, MoeTiles, QWeight,
};
use crate::kernels::inkling2;
use crate::kernels::projection::{
    Bf16FallbackPolicy, ProjectionRows, gemv_with_chunked, row_chunks,
};
use crate::kernels::sample::{
    DraftDists, SamplerScratch, SamplingParams, VerifyBarriers, VerifySampling,
    sample_f32, samples,
};
use crate::metal::{Buffer, ComputePass, GpuBuffer, MetalContext, PendingPass};
use crate::safetensors::{Checkpoint, SafetensorsDType};
use crate::tensor::{DType, Tensor};

/// GGUF architecture name for DeepSeek V4 Flash.
const DS4_ARCH: &str = crate::deepseek4::config::ARCH;

/// GGUF architecture name for DeepSeek V4.1 Flash.
const DS41_ARCH: &str = crate::deepseek4::config::ARCH_V41;

/// Default DSpark confidence threshold (mirrors `deepseek4::dspark::CONFIDENCE`).
const DSPARK_CONFIDENCE: f32 = 0.6;

/// HuggingFace / oMLX `model_type` name for DeepSeek V4 Flash.
const DS4_MLX_ARCH: &str = "deepseek_v4";

/// HuggingFace / oMLX `model_type` name for DeepSeek V4.1 Flash.
const DS41_MLX_ARCH: &str = "deepseek_v41";

/// Prompt prefill chunk size. 4096 rows amortize routed-expert weight decoding
/// across twice as many tokens per layer as 2048.
pub(crate) const PREFILL_CHUNK: usize = 4096;

/// Leaner prefill chunk for DeepSeek V4.1 (5120 hidden, 96.7 GiB IQ1_S weights
/// inside a 102.73 GiB Vulkan heap).
/// Prefill chunk size for DeepSeek-V4.1 (2048 rows doubles average tokens per
/// routed expert from 16 to 32 at E=384/k=6 while keeping total scratch ~1.35 GiB).
const V41_PREFILL_CHUNK: usize = 2048;

/// Row chunk for V4.1 indexer scores and flat HC RMSNorm staging.
const V41_SCORE_CHUNK: usize = 256;

/// Exact f32 GEMV / attention row ceiling for decode, verification, and packed
/// batches.
pub(crate) const EXACT_ROWS: usize = 8;

/// Maximum verify row ceiling supported by exact scratch allocations.
pub(crate) const WIDE_VERIFY_ROWS: usize = 16;

/// Indexer top-k selection width (`indexer_top_k`).
pub(crate) const TOP_K: usize = 512;

/// Bytes per GGML `block_mxfp4` (1 UE8M0 scale byte + 16 nibble bytes for 32
/// elements).
const MXFP4_BLOCK_BYTES: usize = 17;

/// Fails if any token id is outside the model vocabulary.
fn check_tokens(tokens: &[u32], vocab: usize) -> Result<()> {
    if let Some(&t) = tokens.iter().find(|&&t| t as usize >= vocab) {
        bail!("token id {t} is outside the vocabulary of {vocab}");
    }
    Ok(())
}

/// Writes `words` to the prefix of a U32 GPU tensor and zeroes the tail.
fn write_words(t: &Tensor, words: &[u32]) -> Result<()> {
    ensure!(t.dtype() == DType::U32, "staging words into a {:?} tensor", t.dtype());
    let n = t.numel();
    ensure!(words.len() <= n, "{} words do not fit a tensor of {n}", words.len());
    let mut stack = [0u32; 64];
    if n <= stack.len() {
        stack[..words.len()].copy_from_slice(words);
        return t.write_bytes(bytemuck::cast_slice(&stack[..n]));
    }
    let mut all = vec![0u32; n];
    all[..words.len()].copy_from_slice(words);
    t.write_bytes(bytemuck::cast_slice(&all))
}

/// Resolves a spec tensor reference (with or without trailing `.weight`) to an
/// exact GGUF tensor name.
fn resolve_optional_name(gguf: &Gguf, raw: &str) -> Option<String> {
    if gguf.tensor(raw).is_some() {
        return Some(raw.to_string());
    }
    let base = strip_weight_suffix(raw);
    if base != raw && gguf.tensor(base).is_some() {
        return Some(base.to_string());
    }
    let with_weight = format!("{base}.weight");
    if gguf.tensor(&with_weight).is_some() {
        return Some(with_weight);
    }
    None
}

/// Resolves a required spec tensor reference to an exact GGUF tensor name.
fn resolve_tensor_name(gguf: &Gguf, raw: &str, role: &str) -> Result<String> {
    resolve_optional_name(gguf, raw)
        .with_context(|| format!("GGUF has no tensor for {role} (spec name {raw:?})"))
}

/// Loads a required `QWeight` and checks its `(cols, rows)` shape.
fn load_q_checked(
    mapped: &Mapped,
    name: &str,
    expected_cols: usize,
    expected_rows: usize,
) -> Result<QWeight> {
    let w = mapped.q(name)?;
    ensure!(
        w.cols == expected_cols && w.rows == expected_rows,
        "{name} has shape [cols={}, rows={}], expected [cols={expected_cols}, rows={expected_rows}]",
        w.cols,
        w.rows
    );
    Ok(w)
}

/// Loads a required F32 tensor and checks its element count.
fn load_f32_checked(
    mapped: &Mapped,
    name: &str,
    expected_len: usize,
) -> Result<Tensor> {
    let t = mapped.f32(name)?;
    ensure!(
        t.numel() == expected_len,
        "{name} has {} elements, expected {expected_len}",
        t.numel()
    );
    Ok(t)
}

/// Loads an F16 tensor view of a mapped F16 weight (compressor position bias).
fn f16_view_checked(
    mapped: &Mapped,
    name: &str,
    expected_len: usize,
) -> Result<Tensor> {
    let (buf, at, t) = mapped.get(name)?;
    ensure!(t.ty == GgmlType::F16, "{name} is {:?}, expected F16", t.ty);
    ensure!(at % 2 == 0, "{name} is not 2-byte aligned in its mapping");
    let n = t.row_len() * t.rows();
    ensure!(n == expected_len, "{name} has {n} elements, expected {expected_len}");
    let whole = Tensor::from_buffer(buf.clone(), &[buf.length() / 2], DType::F16)?;
    whole.view(at / 2, &[n])
}

/// Checks that every hash layer's `tid2eid` row indexes valid experts
/// `0..cfg.n_expert`.
fn validate_hash_table(gguf: &Gguf, name: &str, cfg: &Config) -> Result<()> {
    let info = gguf.require(name)?;
    let ids = gguf.read_rows_i32(info, 0..cfg.vocab)?;
    if let Some((i, &e)) = ids
        .iter()
        .enumerate()
        .find(|&(_, &e)| usize::try_from(e).map_or(true, |idx| idx >= cfg.n_expert))
    {
        bail!(
            "{name}: token {} names expert {e}, outside 0..{}",
            i / cfg.n_expert_used,
            cfg.n_expert
        );
    }
    Ok(())
}

/// Whether layers whose routed gate weights are of these types need the
/// grouped MoE's separate gate and up route (types without fused gate+up GEMM).
fn separate_gate_up(gate_types: impl IntoIterator<Item = GgmlType>) -> bool {
    gate_types.into_iter().any(|t| {
        !matches!(
            t,
            GgmlType::Iq2Xxs
                | GgmlType::Q1_0
                | GgmlType::Iq1S
                | GgmlType::Iq1M
                | GgmlType::Iq2Xs
                | GgmlType::Iq2S
        )
    })
}

/// Allocates grouped routed-expert scratch: compact fused layout for IQ2_XXS,
/// or separate gate/up buffers for Q2_K / MXFP4.
fn moe_group_scratch(
    ctx: &MetalContext,
    rows: usize,
    (used, e, ff, h): (usize, usize, usize, usize),
    separate: bool,
) -> Result<MoeGroupScratch> {
    if separate {
        MoeGroupScratch::new(ctx, rows * used, e, ff, h)
    } else {
        MoeGroupScratch::fused(ctx, rows, used, e, ff, h)
    }
}

/// Builds the plain and YaRN RoPE tables for positions `0..n`.
fn rope_tables(ctx: &MetalContext, cfg: &Config, n: usize) -> Result<(Tensor, Tensor)> {
    let plain = d::rope_table(&cfg.rope(0), 0, n);
    let yarn = d::rope_table(&cfg.rope(2), 0, n);
    Ok((
        Tensor::from_f32(ctx, &plain, &[plain.len()])?,
        Tensor::from_f32(ctx, &yarn, &[yarn.len()])?,
    ))
}

/// Compressor dimensions on layer `il`: attention compressor (when `ratio != 0`)
/// followed by indexer compressor (when `has_indexer`).
fn compressors(cfg: &Config, il: usize) -> impl Iterator<Item = usize> {
    (cfg.ratio(il) != 0)
        .then_some(cfg.head_dim)
        .into_iter()
        .chain(cfg.has_indexer(il).then_some(cfg.indexer_dim))
}

/// Shapes `(slots, width, dtype)` of all snapshot ring tensors in fixed order:
/// raw sliding window followed by each compressor's KV and score rings.
fn ring_shapes(cfg: &Config) -> Vec<(usize, usize, DType)> {
    let mut out = Vec::new();
    for il in 0..cfg.n_layer {
        out.push((d::WINDOW, d::KV_DIM, DType::F16));
        if cfg.is_v41() {
            if cfg.is_kv_source(il) && cfg.ratio(il) > 1 {
                let rows = cfg.ratio(il);
                out.push((rows, cfg.head_dim, DType::F32));
                out.push((rows, cfg.head_dim, DType::F32));
            }
        } else {
            let lanes = cfg.compress_lanes(il);
            let rows = lanes * cfg.ratio(il);
            for width in compressors(cfg, il) {
                out.push((rows, lanes * width, DType::F32));
                out.push((rows, lanes * width, DType::F32));
            }
        }
    }
    out
}

/// Builds disk serialization segments for `pos`, the ordered ring tensors, and
/// (when Engram is configured) the trailing `ngram_size - 1` token history.
fn ring_layout<'a>(
    pos: usize,
    tensors: impl IntoIterator<Item = &'a Tensor>,
    engram_hist: &[u32],
) -> Vec<Segment> {
    let mut out = checkpoint::layout(pos, []);
    for t in tensors {
        let slots = t.shape()[0];
        checkpoint::push_ring(&mut out, t, pos, Ring { slots, window: slots });
    }
    if !engram_hist.is_empty() {
        let mut bytes = Vec::with_capacity(engram_hist.len() * 4);
        for &tok in engram_hist {
            bytes.extend_from_slice(&tok.to_le_bytes());
        }
        out.push(Segment::Bytes(bytes));
    }
    out
}

/// Reads a serialized [`Ds4GraphSnapshot`] from `r` against `cfg`'s ring and
/// Engram history geometry.
fn read_snapshot_for_cfg(
    ctx: &MetalContext,
    cfg: &Config,
    r: &mut dyn Read,
) -> Result<Ds4GraphSnapshot> {
    let pos = checkpoint::read_position(r, cfg.context_length)?;
    let tensors = ring_shapes(cfg)
        .into_iter()
        .map(|(slots, width, dtype)| {
            checkpoint::read_ring(
                ctx,
                r,
                pos,
                Ring { slots, window: slots },
                width,
                dtype,
            )
        })
        .collect::<Result<_>>()?;
    let hist_len = cfg.engram.as_ref().map_or(0, |e| e.ngram_size.saturating_sub(1));
    let mut engram_hist = Vec::with_capacity(hist_len);
    for _ in 0..hist_len {
        let mut buf = [0u8; 4];
        r.read_exact(&mut buf).context("reading Engram token history")?;
        engram_hist.push(u32::from_le_bytes(buf));
    }
    expect_layout_end(r, "DeepSeek4 graph snapshot")?;
    Ok(Ds4GraphSnapshot { pos, tensors, engram_hist })
}

/// Exact-path / verify row ceiling for a loaded model: [`WIDE_VERIFY_ROWS`]
/// (16) on full-resident `>= 48 GiB` devices, [`EXACT_ROWS`] (8) otherwise.
fn verify_rows_for(wide_ok: bool) -> usize {
    if wide_ok { WIDE_VERIFY_ROWS } else { EXACT_ROWS }
}

/// The DSpark support file for the model at `model`: `LILY_DS4_DSPARK`, or
/// the one `*DSpark*.gguf` file beside it.
fn dspark_path(model: &Path) -> Result<std::path::PathBuf> {
    if let Some(p) = std::env::var_os("LILY_DS4_DSPARK") {
        return Ok(p.into());
    }
    let dir = model.parent().unwrap_or(Path::new("."));
    let found: Vec<std::path::PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension().is_some_and(|e| e == "gguf")
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.contains("DSpark"))
        })
        .collect();
    ensure!(
        found.len() == 1,
        "speculation needs DeepSeek V4 Flash's DSpark support file beside the model \
         (found {}); set LILY_DS4_DSPARK",
        found.len()
    );
    Ok(found[0].clone())
}

/// Loads one DSpark stage layer (`mtp.{s}`) from a validated support GGUF.
fn load_dspark_stage(mapped: &Mapped, prefix: &str) -> Result<LayerW> {
    let n = |s: &str| format!("{prefix}.{s}");
    let q = |s: &str| mapped.q(&n(s));
    let f = |s: &str| mapped.f32(&n(s));
    let side = |p: &str| -> Result<HcW> {
        Ok(HcW {
            fn_w: q(&format!("hc_{p}_fn.weight"))?,
            scale: f(&format!("hc_{p}_scale.weight"))?,
            base: f(&format!("hc_{p}_base.weight"))?,
        })
    };
    Ok(LayerW {
        attn_norm: f("attn_norm.weight")?,
        ffn_norm: f("ffn_norm.weight")?,
        hc: [side("attn")?, side("ffn")?],
        q_a: q("attn_q_a.weight")?,
        q_a_norm: f("attn_q_a_norm.weight")?,
        q_b: q("attn_q_b.weight")?,
        kv: q("attn_kv.weight")?,
        kv_norm: f("attn_kv_a_norm.weight")?,
        sinks: f("attn_sinks.weight")?,
        out_a: q("attn_output_a.weight")?,
        out_b: q("attn_output_b.weight")?,
        comp: None,
        indexer: None,
        comp_v41: None,
        indexer_v41: None,
        engram: None,
        router: q("ffn_gate_inp.weight")?,
        bias: Some(f("exp_probs_b.bias")?),
        hash: None,
        gate: q("ffn_gate_exps.weight")?,
        up: q("ffn_up_exps.weight")?,
        down: q("ffn_down_exps.weight")?,
        sh_gate: q("ffn_gate_shexp.weight")?,
        sh_up: q("ffn_up_shexp.weight")?,
        sh_down: q("ffn_down_shexp.weight")?,
    })
}

/// DSpark drafting schedule matching `deepseek4::engine::Schedule`.
const NO_DRAFT_SKIP: usize = 3;
const DRAFT_WINDOW: usize = 4;
const MIN_KEPT: f32 = 1.5;
const SLOW_SKIP: usize = 8;

#[derive(Default, Clone)]
struct DsparkSchedule {
    skip: usize,
    kept: Vec<usize>,
}

impl DsparkSchedule {
    fn draft_now(&mut self) -> bool {
        if self.skip > 0 {
            self.skip -= 1;
            return false;
        }
        true
    }

    fn drafted(&mut self, drafts: usize) {
        if drafts == 0 {
            self.skip = NO_DRAFT_SKIP;
        }
    }

    fn verified(&mut self, kept: usize) {
        self.kept.push(kept);
        if self.kept.len() >= DRAFT_WINDOW {
            let mean = self.kept.iter().sum::<usize>() as f32 / self.kept.len() as f32;
            if mean < MIN_KEPT {
                self.skip = SLOW_SKIP;
            }
            self.kept.clear();
        }
    }
}

/// Standalone DSpark block drafter weights (mirrors `deepseek4::model::dspark::Dspark`,
/// whose fields are private to `crate::deepseek4::model`).
struct GraphDspark {
    mapped: Mapped,
    stages: Vec<LayerW>,
    main_proj: QWeight,
    main_norm: Tensor,
    norm: Tensor,
    hc_head: HcW,
    w1: QWeight,
    w2: QWeight,
    conf: QWeight,
    block: usize,
    noise: u32,
    targets: Vec<usize>,
    threshold: f32,
}

/// Per-session DSpark support rings and seeded position range.
struct GraphDsState {
    rings: Vec<Tensor>,
    lo: usize,
    end: Option<usize>,
}

impl GraphDsState {
    fn bytes(&self) -> usize {
        self.rings.iter().map(Tensor::byte_len).sum()
    }

    fn invalidate(&mut self) {
        self.lo = 0;
        self.end = None;
    }

    fn note(&mut self, p0: usize, rows: usize) {
        match self.end {
            Some(end) if p0 >= self.lo && p0 <= end => self.end = Some(p0 + rows),
            _ => {
                self.lo = p0;
                self.end = Some(p0 + rows);
            }
        }
    }
}

/// Per-step scratch buffers for DSpark feature capture, seeding, and drafting.
struct GraphDsScratch {
    feat: Tensor,
    mainx: Tensor,
    kv: Tensor,
    kv16: Vec<Tensor>,
    emb_tok: Tensor,
    toks: Tensor,
    fvec: Tensor,
    conf: Tensor,
    mscore: Tensor,
    scores: Tensor,
}

impl GraphDspark {
    fn state_bytes(&self) -> usize {
        self.stages.len() * d::WINDOW * d::KV_DIM * 2
    }

    fn load(ctx: &MetalContext, path: &Path, cfg: &Config) -> Result<Self> {
        let gguf = Gguf::open(path)?;
        let meta = DsparkMeta::read(&gguf, cfg, EXACT_ROWS - 1)
            .with_context(|| format!("DSpark support file {}", path.display()))?;
        validate_dspark(&gguf, cfg, &meta)
            .with_context(|| format!("DSpark support file {}", path.display()))?;
        let mapped = Mapped::map(ctx, &gguf)?;
        let stages = (0..meta.stages)
            .map(|s| load_dspark_stage(&mapped, &format!("mtp.{s}")))
            .collect::<Result<Vec<_>>>()?;
        let last = format!("mtp.{}", meta.stages - 1);
        let f = |n: &str| mapped.f32(n);
        let q = |n: &str| mapped.q(n);
        Ok(Self {
            main_proj: q("mtp.0.main_proj.weight")?,
            main_norm: f("mtp.0.main_norm.weight")?,
            norm: f(&format!("{last}.norm.weight"))?,
            hc_head: HcW {
                fn_w: q(&format!("{last}.hc_head_fn.weight"))?,
                scale: f(&format!("{last}.hc_head_scale.weight"))?,
                base: f(&format!("{last}.hc_head_base.weight"))?,
            },
            w1: q(&format!("{last}.markov_head.markov_w1.weight"))?,
            w2: q(&format!("{last}.markov_head.markov_w2.weight"))?,
            conf: q(&format!("{last}.confidence_head.proj.weight"))?,
            mapped,
            stages,
            block: meta.block,
            noise: meta.noise as u32,
            targets: meta.targets,
            threshold: DSPARK_CONFIDENCE,
        })
    }

    fn new_state(&self, ctx: &MetalContext) -> Result<GraphDsState> {
        let rings = (0..self.stages.len())
            .map(|_| Tensor::zeros(ctx, &[d::WINDOW * d::KV_DIM], DType::F16))
            .collect::<Result<_>>()?;
        Ok(GraphDsState { rings, lo: 0, end: None })
    }

    fn new_scratch(&self, ctx: &MetalContext, cfg: &Config) -> Result<GraphDsScratch> {
        let f = |n: usize| Tensor::zeros(ctx, &[n], DType::F32);
        let u = |n: usize| Tensor::zeros(ctx, &[n], DType::U32);
        let rows = d::WINDOW;
        Ok(GraphDsScratch {
            feat: f(rows * self.targets.len() * cfg.hidden)?,
            mainx: f(rows * cfg.hidden)?,
            kv: f(rows * cfg.head_dim)?,
            kv16: (0..self.stages.len())
                .map(|_| Tensor::zeros(ctx, &[rows * cfg.head_dim], DType::F16))
                .collect::<Result<_>>()?,
            emb_tok: u(EXACT_ROWS)?,
            toks: u(EXACT_ROWS)?,
            fvec: f(self.conf.cols)?,
            conf: f(EXACT_ROWS)?,
            mscore: f(cfg.vocab)?,
            scores: f(cfg.vocab)?,
        })
    }

    fn weight_buffers(&self) -> Vec<Buffer> {
        self.mapped.buffers()
    }
}

/// Returns the first session sampler when every request is greedy (no sampling
/// and no penalties) and shares a vocabulary size.
fn greedy_scratch<'a>(
    requests: impl Iterator<Item = (usize, &'a SamplingParams)>,
    sampler_at: impl Fn(usize) -> Option<&'a SamplerScratch>,
) -> Option<&'a SamplerScratch> {
    let mut first: Option<&SamplerScratch> = None;
    for (slot, params) in requests {
        if samples(params) {
            return None;
        }
        let sampler = sampler_at(slot)?;
        if first.get_or_insert(sampler).vocab() != sampler.vocab() {
            return None;
        }
    }
    first
}

/// Computes the GPU bytes of one session at `capacity` tokens with
/// `checkpoints` snapshots and optional DSpark support rings.
fn session_size(
    cfg: &Config,
    capacity: usize,
    checkpoints: usize,
    support: usize,
) -> Option<u64> {
    let c = capacity.max(4) as u128;
    let rings: usize = ring_shapes(cfg)
        .into_iter()
        .map(|(rows, width, dtype)| rows * width * dtype.size())
        .sum();
    let mut bytes = (checkpoints as u128 + 1) * rings as u128 + support as u128;
    if cfg.is_v41() {
        bytes += 4 * (V41_SCORE_CHUNK as u128 * (c + 1) + 2 * c * cfg.n_rot as u128);
        if cfg.cand_source_layer.is_some() && cfg.cand_block_size > 0 {
            let blk_cap = (c + 1).div_ceil(cfg.cand_block_size as u128);
            bytes += 4 * V41_SCORE_CHUNK as u128 * blk_cap;
        }
        for il in 0..cfg.n_layer {
            if cfg.is_kv_source(il) {
                let r = cfg.ratio(il) as u128;
                bytes += 2 * (c / r + 1) * (cfg.head_dim + cfg.indexer_dim) as u128;
            }
        }
    } else {
        bytes += 4 * (PREFILL_CHUNK as u128 * (c / 4 + 1) + 2 * c * cfg.n_rot as u128);
        for il in 0..cfg.n_layer {
            for dim in compressors(cfg, il) {
                bytes += 2 * (c / cfg.ratio(il) as u128 + 1) * dim as u128;
            }
        }
    }
    u64::try_from(bytes).ok()
}

/// Computes the peak GPU bytes of one session growing to `capacity` tokens,
/// adding the temporary score matrix held during `ensure_capacity` (matching
/// `crate::engine::memory::compressed_peak`).
fn session_peak_bytes(
    cfg: &Config,
    capacity: usize,
    checkpoints: usize,
    support: usize,
) -> Option<u64> {
    let live = session_size(cfg, capacity, checkpoints, support)?;
    crate::engine::memory::compressed_peak(live, capacity, PREFILL_CHUNK)
}

/// Builds the monotonic 4-cut layer ranges covering `0..n_layers` (for
/// `n_layers == 43`: `[0..2, 2..14, 14..28, 28..43]`).
fn four_cut_ranges(n_layers: usize) -> Vec<std::ops::Range<usize>> {
    let mut ranges = Vec::with_capacity(4);
    let mut start = 0usize;
    for end in [2.min(n_layers), n_layers / 3, 2 * n_layers / 3] {
        if end > start && end < n_layers {
            ranges.push(start..end);
            start = end;
        }
    }
    ranges.push(start..n_layers);
    ranges
}

/// Tensor names resolved from one layer's [`ModelGraphSpec`] template, falling
/// back to canonical `blk.{il}.*` names for DeepSeek-specific mHC, MLA,
/// compressor, indexer, and hash-routing tensors not modeled by base `GraphOp`.
struct LayerNames {
    attn_norm: String,
    ffn_norm: String,
    q_a: String,
    q_b: String,
    kv: String,
    out_a: String,
    out_b: String,
    router: String,
    gate_exps: String,
    up_exps: String,
    down_exps: String,
    sh_gate: String,
    sh_up: String,
    sh_down: String,
}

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
        ffn_norm: d("ffn_norm.weight"),
        q_a: d("attn_q_a.weight"),
        q_b: d("attn_q_b.weight"),
        kv: d("attn_kv.weight"),
        out_a: d("attn_output_a.weight"),
        out_b: d("attn_output_b.weight"),
        router: d("ffn_gate_inp.weight"),
        gate_exps: d("ffn_gate_exps.weight"),
        up_exps: d("ffn_up_exps.weight"),
        down_exps: d("ffn_down_exps.weight"),
        sh_gate: d("ffn_gate_shexp.weight"),
        sh_up: d("ffn_up_shexp.weight"),
        sh_down: d("ffn_down_shexp.weight"),
    };

    let exp = |s: &str| expand_layer_template(s, il);
    let mut seen_norm = 0usize;
    for op in ops {
        match op {
            GraphOp::RmsNorm { output, weight, .. } => {
                let w = exp(weight);
                match output.as_str() {
                    "attn_norm" => names.attn_norm = w,
                    "ffn_norm" => names.ffn_norm = w,
                    _ if seen_norm == 0 => names.attn_norm = w,
                    _ if seen_norm == 1 => names.ffn_norm = w,
                    _ => {}
                }
                seen_norm += 1;
            }
            GraphOp::Linear { output, weight, .. } => {
                let w = exp(weight);
                match output.as_str() {
                    "q_a" | "qr" => names.q_a = w,
                    "q_b" | "q" => names.q_b = w,
                    "kv" => names.kv = w,
                    "out_a" | "low" => names.out_a = w,
                    "out_b" | "o" | "attn_out" => names.out_b = w,
                    _ => {}
                }
            }
            GraphOp::MoeBlock {
                router_weight,
                gate_weight,
                up_weight,
                down_weight,
                shared_gate_weight,
                shared_up_weight,
                shared_down_weight,
                ..
            } => {
                if !router_weight.is_empty() {
                    names.router = exp(router_weight);
                }
                if !gate_weight.is_empty() {
                    names.gate_exps = exp(gate_weight);
                }
                if !up_weight.is_empty() {
                    names.up_exps = exp(up_weight);
                }
                if !down_weight.is_empty() {
                    names.down_exps = exp(down_weight);
                }
                if let Some(sg) = shared_gate_weight {
                    names.sh_gate = exp(sg);
                }
                if let Some(su) = shared_up_weight {
                    names.sh_up = exp(su);
                }
                if let Some(sd) = shared_down_weight {
                    names.sh_down = exp(sd);
                }
            }
            _ => {}
        }
    }
    Ok(names)
}

/// Repacks MLX MXFP4 sequential-nibble words + UE8M0 scales into GGML
/// `block_mxfp4` split-half layout.
fn repack_mlx_mxfp4_to_ggml(
    words: &[u32],
    scales: &[u8],
    dst: &mut [u8],
) -> Result<()> {
    let blocks = scales.len();
    ensure!(
        words.len() == blocks * 4,
        "MXFP4 words length {} != {} blocks * 4",
        words.len(),
        blocks
    );
    ensure!(
        dst.len() == blocks * MXFP4_BLOCK_BYTES,
        "MXFP4 destination length {} != {} blocks * {MXFP4_BLOCK_BYTES}",
        dst.len(),
        blocks
    );
    dst.par_chunks_exact_mut(MXFP4_BLOCK_BYTES)
        .zip(scales.par_iter())
        .enumerate()
        .for_each(|(b, (out, &e))| {
            let w0 = words[b * 4];
            let w1 = words[b * 4 + 1];
            let w2 = words[b * 4 + 2];
            let w3 = words[b * 4 + 3];
            out[0] = e;
            for j in 0..8 {
                let lo = (w0 >> (j * 4)) & 0xf;
                let hi = (w2 >> (j * 4)) & 0xf;
                out[1 + j] = (lo | (hi << 4)) as u8;
            }
            for j in 0..8 {
                let lo = (w1 >> (j * 4)) & 0xf;
                let hi = (w3 >> (j * 4)) & 0xf;
                out[9 + j] = (lo | (hi << 4)) as u8;
            }
        });
    Ok(())
}

/// Picks the first tensor key prefix in `r` that has `{prefix}{check}`.
fn first_existing(
    r: &MlxReader<'_>,
    candidates: &[String],
    check: &str,
) -> Option<String> {
    candidates.iter().find(|p| r.has(&format!("{p}{check}"))).cloned()
}

/// Reads an optional-`.weight` F32 vector from an MLX checkpoint.
fn tensor_f32_opt_weight(
    r: &mut MlxReader<'_>,
    base: &str,
    expected_len: usize,
) -> Result<Tensor> {
    let w = format!("{base}.weight");
    let name = if r.has(&w) { w } else { base.to_string() };
    r.tensor_f32(&name, Some(expected_len))
}

/// Loads a DeepSeek V4 compressor's weights from an MLX checkpoint.
fn load_mlx_comp(
    r: &mut MlxReader<'_>,
    candidates: &[String],
    hidden: usize,
    lanes: usize,
    dim: usize,
    ratio: usize,
) -> Result<CompW> {
    let w = lanes * dim;
    let check_candidates = [".wkv.weight", ".kv.weight", "_kv.weight"];
    for prefix in candidates {
        if let Some(style) =
            check_candidates.iter().find(|s| r.has(&format!("{prefix}{s}")))
        {
            let (kv_name, gate_name, ape_name, norm_name) = match *style {
                ".wkv.weight" => (
                    format!("{prefix}.wkv"),
                    format!("{prefix}.wgate"),
                    format!("{prefix}.ape"),
                    format!("{prefix}.norm.weight"),
                ),
                ".kv.weight" => (
                    format!("{prefix}.kv"),
                    format!("{prefix}.gate"),
                    format!("{prefix}.ape"),
                    format!("{prefix}.norm.weight"),
                ),
                _ => (
                    format!("{prefix}_kv"),
                    format!("{prefix}_gate"),
                    format!("{prefix}_ape"),
                    format!("{prefix}_norm.weight"),
                ),
            };
            let ape_key = if r.has(&format!("{ape_name}.weight")) {
                format!("{ape_name}.weight")
            } else {
                ape_name
            };
            let norm_key = if r.has(&norm_name) {
                norm_name
            } else {
                norm_name.trim_end_matches(".weight").to_string()
            };
            return Ok(CompW {
                kv: r.qweight(&kv_name, hidden, w)?,
                gate: r.qweight(&gate_name, hidden, w)?,
                ape: r.tensor_f16(&ape_key, ratio * w)?,
                norm: r.tensor_f32(&norm_key, Some(dim))?,
            });
        }
    }
    bail!("cannot find compressor tensors under any of {candidates:?}")
}

/// Loads a routed MoE stack from MLX, repacking OCP MXFP4 into GGML
/// `block_mxfp4` when scale-only U32/U8 tensors are detected.
fn load_mlx_switch_mlp(
    r: &mut MlxReader<'_>,
    base: &str,
    expected_cols: usize,
    expected_rows: usize,
) -> Result<QWeight> {
    let w_name = format!("{base}.weight");
    let s_name = format!("{base}.scales");
    let b_name = format!("{base}.biases");
    if r.has(&s_name) && !r.has(&b_name) {
        let wm = r.meta(&w_name)?;
        let sm = r.meta(&s_name)?;
        let w_last = *wm.shape.last().context("empty weight shape")?;
        let s_last = *sm.shape.last().context("empty scales shape")?;
        let is_mxfp4 = quant_spec(r.cfg_val, base).map(|(_, _, m)| m) == Some("mxfp4")
            || (expected_cols.is_multiple_of(32)
                && w_last == expected_cols / 8
                && s_last == expected_cols / 32);
        if is_mxfp4 {
            ensure!(
                wm.dtype == SafetensorsDType::U32,
                "{w_name}: MXFP4 weight must be U32, got {:?}",
                wm.dtype
            );
            ensure!(
                sm.dtype == SafetensorsDType::U8,
                "{s_name}: MXFP4 scales must be U8, got {:?}",
                sm.dtype
            );
            ensure!(
                expected_cols.is_multiple_of(32),
                "{base}: MXFP4 cols {expected_cols} must be a multiple of 32"
            );
            let w_rows: usize = wm.shape[..wm.shape.len() - 1].iter().product();
            let s_rows: usize = sm.shape[..sm.shape.len() - 1].iter().product();
            ensure!(
                w_rows == expected_rows && s_rows == expected_rows,
                "{base}: MXFP4 rows {w_rows}/{s_rows}, expected {expected_rows}"
            );
            ensure!(
                w_last == expected_cols / 8 && s_last == expected_cols / 32,
                "{base}: MXFP4 shapes {:?} / {:?} do not match cols={expected_cols}",
                wm.shape,
                sm.shape
            );
            let w_raw = r.ckpt.read(&w_name)?;
            let s_raw = r.ckpt.read(&s_name)?;
            let words: Vec<u32> = w_raw
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            let total_bytes = expected_rows * (expected_cols / 32) * MXFP4_BLOCK_BYTES;
            let buf = r.ctx.new_buffer(total_bytes)?;
            // SAFETY: freshly allocated shared buffer of exact `total_bytes`.
            let dst = unsafe {
                core::slice::from_raw_parts_mut(
                    buf.contents().as_ptr().cast::<u8>(),
                    total_bytes,
                )
            };
            repack_mlx_mxfp4_to_ggml(&words, &s_raw, dst)?;
            r.buffers.push(buf.clone());
            let t = Tensor::from_buffer(buf, &[total_bytes], DType::I8)?;
            return QWeight::new(t, GgmlType::Mxfp4, expected_cols, expected_rows);
        }
    }
    r.qweight(base, expected_cols, expected_rows)
}

/// Loads and validates a hash layer's `tid2eid` table (`I32 [vocab, k]`) from MLX.
fn load_mlx_tid2eid(
    r: &mut MlxReader<'_>,
    base: &str,
    vocab: usize,
    k: usize,
    n_expert: usize,
) -> Result<QWeight> {
    let name = if r.has(&format!("{base}.weight")) {
        format!("{base}.weight")
    } else {
        base.to_string()
    };
    let meta = r.meta(&name)?;
    let numel: usize = meta.shape.iter().product();
    ensure!(numel == vocab * k, "{name}: has {numel} elems, expected {vocab} * {k}");
    let raw = if matches!(meta.dtype, SafetensorsDType::Other(_)) {
        read_raw_bytes(meta)?
    } else {
        r.ckpt.read(&name)?
    };
    let ids: Vec<i32> = match &meta.dtype {
        SafetensorsDType::Other(s) if s == "I32" => raw
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        SafetensorsDType::U32 => raw
            .chunks_exact(4)
            .map(|b| {
                i32::try_from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .context("tid2eid entry exceeds i32")
            })
            .collect::<Result<_>>()?,
        SafetensorsDType::I64 => raw
            .chunks_exact(8)
            .map(|b| {
                i32::try_from(i64::from_le_bytes([
                    b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                ]))
                .context("tid2eid entry exceeds i32")
            })
            .collect::<Result<_>>()?,
        other => bail!("{name}: unsupported tid2eid dtype {other:?}"),
    };
    if let Some((pos, &e)) = ids
        .iter()
        .enumerate()
        .find(|&(_, &e)| usize::try_from(e).map_or(true, |idx| idx >= n_expert))
    {
        bail!("{name}: token {} names expert {e}, outside 0..{n_expert}", pos / k);
    }
    let t = r.alloc_bytes(bytemuck::cast_slice(&ids), &[vocab * k], DType::U32)?;
    QWeight::new(t, GgmlType::I32, k, vocab)
}

struct HcW {
    fn_w: QWeight,
    scale: Tensor,
    base: Tensor,
}

struct CompW {
    kv: QWeight,
    gate: QWeight,
    ape: Tensor,
    norm: Tensor,
}

struct IndexerW {
    comp: CompW,
    q_b: QWeight,
    proj: QWeight,
}

struct CompV41W {
    kv: QWeight,
    gate: Option<QWeight>,
    norm: Tensor,
    idx_k: QWeight,
    idx_k_norm: Tensor,
}

struct IndexerV41W {
    q_b: QWeight,
    proj: QWeight,
}

struct EngramLayerW {
    kv: QWeight,
    gate: Tensor,
}

struct LayerW {
    attn_norm: Tensor,
    ffn_norm: Tensor,
    hc: [HcW; 2],
    q_a: QWeight,
    q_a_norm: Tensor,
    q_b: QWeight,
    kv: QWeight,
    kv_norm: Tensor,
    sinks: Tensor,
    out_a: QWeight,
    out_b: QWeight,
    comp: Option<CompW>,
    indexer: Option<IndexerW>,
    comp_v41: Option<CompV41W>,
    indexer_v41: Option<IndexerV41W>,
    engram: Option<EngramLayerW>,
    router: QWeight,
    bias: Option<Tensor>,
    hash: Option<QWeight>,
    gate: QWeight,
    up: QWeight,
    down: QWeight,
    sh_gate: QWeight,
    sh_up: QWeight,
    sh_down: QWeight,
}

impl LayerW {
    /// Binds each compressor to the session owning its cache. Pooling reads
    /// the old ring before the next dependency level updates it.
    fn compressors<'a>(
        &'a self,
        ls: &'a LayerState,
        b: &Bufs<'a>,
        cfg: &Config,
        il: usize,
    ) -> impl Iterator<Item = (CompressorGpu<'a>, &'a Tensor, &'a Tensor, &'a Tensor)>
    {
        let bind = |c: &'a CompW, s: &'a CompState, indexer| CompressorGpu {
            ape: &c.ape,
            norm: &c.norm,
            ring_kv: &s.ring_kv,
            ring_sc: &s.ring_sc,
            dim: if indexer { cfg.indexer_dim } else { cfg.head_dim },
            ratio: cfg.ratio(il),
            indexer,
        };
        let main = self.comp.as_ref().map(|c| {
            let s = ls.comp.as_ref().expect("compressed layer state");
            (bind(c, s, false), &s.cache, b.ckv, b.csc)
        });
        let index = self.indexer.as_ref().map(|ix| {
            let s = ls.index.as_ref().expect("indexer state");
            (bind(&ix.comp, s, true), &s.cache, b.ikv, b.isc)
        });
        main.into_iter().chain(index)
    }
}

/// Which rows' logits a forward pass computes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Logits {
    None,
    Last,
    All,
}

/// What a forward pass encodes besides the transformer layers.
#[derive(Clone, Copy)]
struct Enc {
    logits: Logits,
    /// Deferred verify pass: writes no ring until `commit_rows`.
    defer: bool,
    /// Capture DSpark target features and seed its support rows (when loaded).
    capture: bool,
}

/// One contiguous run of rows belonging to a single session inside a packed
/// activation tensor.
#[derive(Clone, Copy)]
struct ExecRun<'a> {
    state: &'a Ds4GraphState,
    offset: usize,
    len: usize,
}

impl<'a> ExecRun<'a> {
    fn to_rows_run(self) -> rows::Run<'a, Ds4GraphState> {
        rows::Run { state: self.state, offset: self.offset, len: self.len }
    }
}

/// Packed run layout shared by `rows::DeviceGraph` and direct encode helpers.
struct ExecLayout<'a> {
    runs: Vec<ExecRun<'a>>,
    total_len: usize,
    defer: bool,
}

impl<'a> ExecLayout<'a> {
    fn sequence(state: &'a Ds4GraphState, len: usize) -> Self {
        Self {
            runs: vec![ExecRun { state, offset: 0, len }],
            total_len: len,
            defer: false,
        }
    }

    fn from_rows_layout(layout: &rows::Layout<'a, Ds4GraphState>) -> Self {
        let defer = matches!(layout, rows::Layout::Blocks(_));
        let runs: Vec<ExecRun<'a>> = layout
            .runs()
            .map(|r| ExecRun { state: r.state, offset: r.offset, len: r.len })
            .collect();
        let total_len = layout.len();
        Self { runs, total_len, defer }
    }
}

/// Standalone DeepSeek V4 Flash execution engine driven by a validated
/// [`ModelGraphSpec`].
pub(crate) struct Ds4GraphExec {
    cfg: Config,
    checkpoint_id: String,
    fit: Option<crate::engine::memory::SessionFit>,
    mapped: Option<Mapped>,
    extra_buffers: Vec<Buffer>,
    stop_ids: Vec<u32>,
    layers: Vec<LayerW>,
    embed: QWeight,
    output: QWeight,
    output_norm: Tensor,
    out_hc: Option<HcW>,
    engram: Option<EngramTable>,
    dspark: Option<GraphDspark>,
    prefill_rows: usize,
    verify_max_rows: usize,
    max_seq: usize,
}

impl Ds4GraphExec {
    pub(in crate::graph_ir) fn decode_limits(
        &self,
    ) -> crate::graph_ir::engine::DecodeLimits {
        crate::graph_ir::engine::DecodeLimits {
            max_seq: self.max_seq(),
            gpu_decode: true,
        }
    }
}

impl ExecutorMemory for Ds4GraphExec {
    /// Compressed F16 KV and indexer cache bytes added per token.
    fn bytes_per_token(&self) -> usize {
        if self.cfg.is_v41() {
            return (0..self.cfg.n_layer)
                .filter(|&il| self.cfg.is_kv_source(il))
                .map(|il| {
                    let r = self.cfg.ratio(il);
                    (self.cfg.head_dim + self.cfg.indexer_dim) * 2 / r
                })
                .sum();
        }
        (0..self.cfg.n_layer)
            .map(|il| match self.cfg.ratio(il) {
                0 => 0,
                r => {
                    self.cfg.head_dim * 2 / r
                        + if self.cfg.has_indexer(il) {
                            self.cfg.indexer_dim * 2 / r
                        } else {
                            0
                        }
                }
            })
            .sum()
    }

    fn ngram_table(&self) -> Option<&NgramTable> {
        self.engram.as_ref().map(EngramTable::ngram_table)
    }

    /// Fitted memory limit in bytes, when loaded with `options.memory_limit`.
    fn memory_limit(&self) -> Option<u64> {
        self.fit.map(|f| f.limit)
    }

    /// Owned `Rc` handles to every mapped or uploaded GPU weight buffer (for
    /// `MemoryPolicy::weight_buffers`).
    fn weight_buffer_handles(&self) -> Vec<Buffer> {
        let mut out = match &self.mapped {
            Some(m) => m.buffers(),
            None => self.extra_buffers.clone(),
        };
        if let Some(ds) = &self.dspark {
            out.extend(ds.weight_buffers());
        }
        out
    }

    /// Total GPU bytes for one session of `capacity` tokens with `checkpoints`
    /// snapshots (including DSpark support rings when loaded).
    fn session_bytes(&self, capacity: usize, checkpoints: usize) -> u64 {
        let support = self.dspark.as_ref().map_or(0, GraphDspark::state_bytes);
        session_size(&self.cfg, capacity, checkpoints, support).unwrap_or(u64::MAX)
    }

    fn kv_format_name(&self) -> &'static str {
        "f16"
    }

    /// Reserved session bytes from `SessionFit`, when loaded with
    /// `options.memory_limit`.
    fn acquire_reserve(&self) -> Option<u64> {
        self.fit.map(|f| f.reserve)
    }
}

impl crate::graph_ir::engine::DraftPolicy for Ds4GraphExec {
    /// Maximum draft tokens a single [`Self::verify`] call accepts for
    /// `ContextCopy` bursts (15 on full-resident `>= 48 GiB`, 7 on narrow-RAM
    /// configs, 0 when DSpark is not loaded).
    fn max_copy_drafts(&self) -> usize {
        if self.dspark.is_some() { self.verify_max_rows.saturating_sub(1) } else { 0 }
    }

    /// Whether a greedy neural draft chain can be trimmed (false for DSpark,
    /// matching `Ds4Model`).
    fn can_trim_drafts(&self, _drafts: usize) -> bool {
        false
    }

    /// Whether [`Self::set_copy_draft_dists`] supports sampled `ContextCopy`.
    fn supports_sampled_copy(&self) -> bool {
        self.dspark.is_some()
    }
}

impl Ds4GraphExec {
    /// Opens and zero-copy maps a DeepSeek V4 Flash GGUF using the validated
    /// [`ModelGraphSpec`]'s tensor names and dimensions.
    #[allow(dead_code)]
    pub(crate) fn load_gguf(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
    ) -> Result<Self> {
        Self::load_gguf_with_options(ctx, gguf, spec, max_seq, &LoadOptions::default())
    }

    /// [`Self::load_gguf`] with [`LoadOptions`] (loads DSpark and widens the
    /// verify scratch ceiling on `>= 48 GiB` full-resident devices when
    /// `options.mtp_drafts > 0`).
    pub(crate) fn load_gguf_with_options(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
        options: &LoadOptions,
    ) -> Result<Self> {
        ensure!(
            matches!(
                spec.arch_family.as_str(),
                DS4_ARCH | DS41_ARCH | DS4_MLX_ARCH | DS41_MLX_ARCH
            ),
            "Ds4GraphExec expected arch_family {DS4_ARCH:?}/{DS41_ARCH:?}, got {:?}",
            spec.arch_family
        );
        let cfg = Config::from_gguf(gguf)?;
        Self::check_spec_dims(spec, &cfg)?;
        let is_v41 = cfg.is_v41();
        if is_v41 {
            crate::deepseek4::schema::validate(gguf, &cfg)?;
        }

        let generation = checkpoint::file_generation(&gguf.path)?;
        let lora_set = options
            .lora
            .as_deref()
            .map(|d| crate::lora::LoraSet::load(ctx, d).map(std::rc::Rc::new))
            .transpose()?;
        let mapped = if is_v41 {
            Mapped::map_only(ctx, gguf, |t| t.name != ENGRAM_TABLE)?
        } else {
            Mapped::map(ctx, gguf)?
        }
        .with_lora(lora_set.clone());
        let h = cfg.hidden;
        let group_in = cfg.o_group_heads() * cfg.head_dim;

        let embed_name =
            resolve_tensor_name(gguf, &spec.embeddings.embed_tokens, "embed_tokens")?;
        let embed = load_q_checked(&mapped, &embed_name, h, cfg.vocab)?;
        if !is_v41 {
            ensure!(
                embed.ty == GgmlType::F16,
                "{embed_name} is {:?}, expected F16",
                embed.ty
            );
        }

        let output_raw = spec.embeddings.lm_head.as_deref().unwrap_or("output.weight");
        let output_name = resolve_tensor_name(gguf, output_raw, "lm_head")?;
        let output = load_q_checked(&mapped, &output_name, h, cfg.vocab)?;

        let output_norm_name =
            resolve_tensor_name(gguf, &spec.embeddings.final_norm, "final_norm")?;
        let output_norm = load_f32_checked(&mapped, &output_norm_name, h)?;

        let out_hc = if is_v41 {
            None
        } else {
            Some(HcW {
                fn_w: load_q_checked(
                    &mapped,
                    "output_hc_fn.weight",
                    cfg.hc_dim(),
                    cfg.n_hc,
                )?,
                scale: load_f32_checked(&mapped, "output_hc_scale.weight", 1)?,
                base: load_f32_checked(&mapped, "output_hc_base.weight", cfg.n_hc)?,
            })
        };

        let engram = if let Some(ref eg_cfg) = cfg.engram {
            let path = resolve_engram_source(
                &gguf.path,
                gguf,
                options.ngram_checkpoint.as_deref(),
            )?;
            let tbl = EngramTable::open(&path, eg_cfg)
                .with_context(|| format!("opening Engram table {}", path.display()))?;
            eprintln!(
                "Engram table: {} ({:.2} GiB, {:?})",
                path.display(),
                tbl.bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                tbl.gguf_type()
            );
            Some(tbl)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let names = extract_layer_names(spec, il)?;
            let p = |s: &str| format!("blk.{il}.{s}");
            let load_hc = |kind: &str| -> Result<HcW> {
                Ok(HcW {
                    fn_w: load_q_checked(
                        &mapped,
                        &p(&format!("hc_{kind}_fn.weight")),
                        cfg.hc_dim(),
                        cfg.hc_mix(),
                    )?,
                    scale: load_f32_checked(
                        &mapped,
                        &p(&format!("hc_{kind}_scale.weight")),
                        3,
                    )?,
                    base: load_f32_checked(
                        &mapped,
                        &p(&format!("hc_{kind}_base.weight")),
                        cfg.hc_mix(),
                    )?,
                })
            };
            let load_comp = |prefix: &str, dim: usize| -> Result<CompW> {
                let ratio = cfg.ratio(il);
                let lanes = cfg.compress_lanes(il);
                let w = lanes * dim;
                Ok(CompW {
                    kv: load_q_checked(
                        &mapped,
                        &p(&format!("{prefix}_kv.weight")),
                        h,
                        w,
                    )?,
                    gate: load_q_checked(
                        &mapped,
                        &p(&format!("{prefix}_gate.weight")),
                        h,
                        w,
                    )?,
                    ape: f16_view_checked(
                        &mapped,
                        &p(&format!("{prefix}_ape.weight")),
                        w * ratio,
                    )?,
                    norm: load_f32_checked(
                        &mapped,
                        &p(&format!("{prefix}_norm.weight")),
                        dim,
                    )?,
                })
            };

            let attn_norm_name =
                resolve_tensor_name(gguf, &names.attn_norm, "attn_norm")?;
            let ffn_norm_name = resolve_tensor_name(gguf, &names.ffn_norm, "ffn_norm")?;
            let q_a_name = resolve_tensor_name(gguf, &names.q_a, "attn_q_a")?;
            let q_b_name = resolve_tensor_name(gguf, &names.q_b, "attn_q_b")?;
            let kv_name = resolve_tensor_name(gguf, &names.kv, "attn_kv")?;
            let out_a_name = resolve_tensor_name(gguf, &names.out_a, "attn_output_a")?;
            let out_b_name = resolve_tensor_name(gguf, &names.out_b, "attn_output_b")?;
            let router_name = resolve_tensor_name(gguf, &names.router, "ffn_gate_inp")?;
            let gate_name =
                resolve_tensor_name(gguf, &names.gate_exps, "ffn_gate_exps")?;
            let up_name = resolve_tensor_name(gguf, &names.up_exps, "ffn_up_exps")?;
            let down_name =
                resolve_tensor_name(gguf, &names.down_exps, "ffn_down_exps")?;
            let sh_gate_name =
                resolve_tensor_name(gguf, &names.sh_gate, "ffn_gate_shexp")?;
            let sh_up_name = resolve_tensor_name(gguf, &names.sh_up, "ffn_up_shexp")?;
            let sh_down_name =
                resolve_tensor_name(gguf, &names.sh_down, "ffn_down_shexp")?;

            let is_hash = cfg.is_hash_layer(il);
            let (bias, hash) = if is_hash {
                let hash_name = p("ffn_gate_tid2eid.weight");
                validate_hash_table(gguf, &hash_name, &cfg)?;
                let hw =
                    load_q_checked(&mapped, &hash_name, cfg.n_expert_used, cfg.vocab)?;
                ensure!(
                    hw.ty == GgmlType::I32,
                    "{hash_name} is {:?}, expected I32",
                    hw.ty
                );
                (None, Some(hw))
            } else {
                (
                    Some(load_f32_checked(
                        &mapped,
                        &p("exp_probs_b.bias"),
                        cfg.n_expert,
                    )?),
                    None,
                )
            };

            let gate =
                load_q_checked(&mapped, &gate_name, h, cfg.ff_expert * cfg.n_expert)?;
            let up =
                load_q_checked(&mapped, &up_name, h, cfg.ff_expert * cfg.n_expert)?;
            let down =
                load_q_checked(&mapped, &down_name, cfg.ff_expert, h * cfg.n_expert)?;
            ensure!(
                gate.ty == up.ty,
                "layer {il}: {gate_name} ({:?}) and {up_name} ({:?}) must share type",
                gate.ty,
                up.ty
            );
            let expert_ok = |ty: GgmlType| {
                if is_v41 {
                    matches!(
                        ty,
                        GgmlType::Q1_0
                            | GgmlType::Iq1S
                            | GgmlType::Iq1M
                            | GgmlType::Iq2Xxs
                            | GgmlType::Iq2Xs
                            | GgmlType::Iq2S
                            | GgmlType::Q2K
                            | GgmlType::Q4K
                            | GgmlType::Q8_0
                    )
                } else {
                    matches!(ty, GgmlType::Iq2Xxs | GgmlType::Q2K)
                }
            };
            ensure!(
                expert_ok(gate.ty),
                "layer {il}: unsupported routed expert type {:?}",
                gate.ty
            );
            ensure!(
                expert_ok(down.ty),
                "layer {il}: unsupported routed down expert type {:?}",
                down.ty
            );

            let (comp, indexer, comp_v41, indexer_v41, engram_w) = if is_v41 {
                let cv = if cfg.is_kv_source(il) {
                    let ratio = cfg.ratio(il);
                    Some(CompV41W {
                        kv: load_q_checked(
                            &mapped,
                            &p("attn_compressor_kv.weight"),
                            h,
                            cfg.head_dim,
                        )?,
                        gate: (ratio > 1)
                            .then(|| {
                                load_q_checked(
                                    &mapped,
                                    &p("attn_compressor_gate.weight"),
                                    h,
                                    cfg.head_dim,
                                )
                            })
                            .transpose()?,
                        norm: load_f32_checked(
                            &mapped,
                            &p("attn_compressor_norm.weight"),
                            cfg.head_dim,
                        )?,
                        idx_k: load_q_checked(
                            &mapped,
                            &p("indexer.attn_k.weight"),
                            cfg.head_dim,
                            cfg.indexer_dim,
                        )?,
                        idx_k_norm: load_f32_checked(
                            &mapped,
                            &p("indexer.k_norm.weight"),
                            cfg.indexer_dim,
                        )?,
                    })
                } else {
                    None
                };
                let iv = if cfg.is_topk_source(il) {
                    Some(IndexerV41W {
                        q_b: load_q_checked(
                            &mapped,
                            &p("indexer.attn_q_b.weight"),
                            cfg.q_lora,
                            cfg.indexer_heads * cfg.indexer_dim,
                        )?,
                        proj: load_q_checked(
                            &mapped,
                            &p("indexer.proj.weight"),
                            h,
                            cfg.indexer_heads,
                        )?,
                    })
                } else {
                    None
                };
                let ew = if let Some(ref eg_cfg) = cfg.engram
                    && eg_cfg.module_index(il).is_some()
                {
                    Some(EngramLayerW {
                        kv: load_q_checked(
                            &mapped,
                            &p("engram_kv.weight"),
                            eg_cfg.row_width(),
                            h * (cfg.n_hc + 1),
                        )?,
                        gate: load_f32_checked(
                            &mapped,
                            &p("engram_gate.weight"),
                            h * cfg.n_hc,
                        )?,
                    })
                } else {
                    None
                };
                (None, None, cv, iv, ew)
            } else {
                let comp = (cfg.ratio(il) != 0)
                    .then(|| load_comp("attn_compressor", cfg.head_dim))
                    .transpose()?;
                let indexer = if cfg.has_indexer(il) {
                    Some(IndexerW {
                        comp: load_comp("indexer_compressor", cfg.indexer_dim)?,
                        q_b: load_q_checked(
                            &mapped,
                            &p("indexer.attn_q_b.weight"),
                            cfg.q_lora,
                            cfg.indexer_heads * cfg.indexer_dim,
                        )?,
                        proj: load_q_checked(
                            &mapped,
                            &p("indexer.proj.weight"),
                            h,
                            cfg.indexer_heads,
                        )?,
                    })
                } else {
                    None
                };
                (comp, indexer, None, None, None)
            };

            layers.push(LayerW {
                attn_norm: load_f32_checked(&mapped, &attn_norm_name, h)?,
                ffn_norm: load_f32_checked(&mapped, &ffn_norm_name, h)?,
                hc: [load_hc("attn")?, load_hc("ffn")?],
                q_a: load_q_checked(&mapped, &q_a_name, h, cfg.q_lora)?,
                q_a_norm: load_f32_checked(
                    &mapped,
                    &p("attn_q_a_norm.weight"),
                    cfg.q_lora,
                )?,
                q_b: load_q_checked(&mapped, &q_b_name, cfg.q_lora, cfg.q_dim())?,
                kv: load_q_checked(&mapped, &kv_name, h, cfg.head_dim)?,
                kv_norm: load_f32_checked(
                    &mapped,
                    &p("attn_kv_a_norm.weight"),
                    cfg.head_dim,
                )?,
                sinks: load_f32_checked(&mapped, &p("attn_sinks.weight"), cfg.n_head)?,
                out_a: load_q_checked(
                    &mapped,
                    &out_a_name,
                    group_in,
                    cfg.o_groups * cfg.o_lora,
                )?,
                out_b: load_q_checked(
                    &mapped,
                    &out_b_name,
                    cfg.o_groups * cfg.o_lora,
                    h,
                )?,
                comp,
                indexer,
                comp_v41,
                indexer_v41,
                engram: engram_w,
                router: load_q_checked(&mapped, &router_name, h, cfg.n_expert)?,
                bias,
                hash,
                gate,
                up,
                down,
                sh_gate: load_q_checked(&mapped, &sh_gate_name, h, cfg.ff_expert)?,
                sh_up: load_q_checked(&mapped, &sh_up_name, h, cfg.ff_expert)?,
                sh_down: load_q_checked(&mapped, &sh_down_name, cfg.ff_expert, h)?,
            });
        }

        let checkpoint_id = checkpoint::checkpoint_identity(gguf, &generation)?;
        #[cfg(target_os = "linux")]
        let checkpoint_id =
            format!("{checkpoint_id}-mu{}-m8{}", ctx.matrix_units(), ctx.matrix8_f16());
        let (checkpoint_id, extra_buffers) = if let Some(ref lora) = lora_set {
            lora.finish()?;
            (format!("{checkpoint_id};lora={}", lora.identity()), lora.buffers())
        } else {
            (checkpoint_id, Vec::new())
        };

        let stop_ids = tokenizer::stop_ids(gguf).unwrap_or_else(|_| {
            if spec.dims.eos_token_ids.is_empty() {
                vec![cfg.eos]
            } else {
                spec.dims.eos_token_ids.clone()
            }
        });
        let max_seq = max_seq.max(4).min(cfg.context_length);

        let prefill_rows = if is_v41 { V41_PREFILL_CHUNK } else { PREFILL_CHUNK };
        let mut exec = Self {
            cfg,
            checkpoint_id,
            fit: None,
            mapped: Some(mapped),
            extra_buffers,
            stop_ids,
            layers,
            embed,
            output,
            output_norm,
            out_hc,
            engram,
            dspark: None,
            prefill_rows,
            verify_max_rows: EXACT_ROWS,
            max_seq,
        };
        if !is_v41
            && options.mtp_drafts > 0
            && (!gguf.path.is_dir() || std::env::var_os("LILY_DS4_DSPARK").is_some())
        {
            let support = dspark_path(&gguf.path)?;
            exec.load_dspark(ctx, &support)?;
            let wide_ok = wide_verify_ok(
                options.memory_limit,
                ctx.recommended_working_set() as u64,
            );
            exec.verify_max_rows = verify_rows_for(wide_ok);
            eprintln!("DSpark drafter: {}", support.display());
        }
        exec.fit = exec.compute_session_fit(ctx, options)?;
        Ok(exec)
    }

    /// Loads an oMLX / MLX safetensors DeepSeek V4 Flash checkpoint directory
    /// using `MlxReader`, repacking OCP MXFP4 routed experts into GGML
    /// `block_mxfp4` at load time.
    #[allow(dead_code)]
    pub(crate) fn load_mlx(
        ctx: &MetalContext,
        dir: &Path,
        spec: &ModelGraphSpec,
        max_seq: usize,
    ) -> Result<Self> {
        Self::load_mlx_with_options(ctx, dir, spec, max_seq, &LoadOptions::default())
    }

    /// [`Self::load_mlx`] with [`LoadOptions`] (loads DSpark when
    /// `options.mtp_drafts > 0` and `LILY_DS4_DSPARK` is set, widening the
    /// verify scratch ceiling on `>= 48 GiB` full-resident devices).
    pub(crate) fn load_mlx_with_options(
        ctx: &MetalContext,
        dir: &Path,
        spec: &ModelGraphSpec,
        max_seq: usize,
        options: &LoadOptions,
    ) -> Result<Self> {
        ensure!(
            spec.arch_family == DS4_ARCH || spec.arch_family == DS4_MLX_ARCH,
            "Ds4GraphExec expected arch_family {DS4_ARCH:?} or {DS4_MLX_ARCH:?}, got {:?}",
            spec.arch_family
        );
        let cfg_path = dir.join("config.json");
        ensure!(
            options.lora.is_none(),
            "--lora is currently supported for GGUF DeepSeek V4 checkpoints (not native MLX DeepSeek V4 directories yet)"
        );
        let cfg_bytes = std::fs::read(&cfg_path)
            .with_context(|| format!("reading {}", cfg_path.display()))?;
        let cfg_val: serde_json::Value = serde_json::from_slice(&cfg_bytes)
            .with_context(|| format!("parsing {}", cfg_path.display()))?;
        let cfg = Config::from_config_json(&cfg_val)?;
        Self::check_spec_dims(spec, &cfg)?;

        let ckpt = Checkpoint::open(dir)?;
        let mut r = MlxReader::new(ctx, &ckpt, &cfg_val);
        let model_prefix = if r.has("language_model.model.embed_tokens.weight") {
            "language_model.model."
        } else if r.has("model.language_model.embed_tokens.weight") {
            "model.language_model."
        } else if r.has("model.embed_tokens.weight") {
            "model."
        } else {
            bail!("cannot find embed_tokens.weight in {}", dir.display());
        };
        let lm_head_base = if r.has("language_model.lm_head.weight") {
            "language_model.lm_head"
        } else if r.has("model.language_model.lm_head.weight") {
            "model.language_model.lm_head"
        } else if r.has("lm_head.weight") {
            "lm_head"
        } else {
            bail!("cannot find lm_head.weight in {}", dir.display());
        };

        let h = cfg.hidden;
        let embed = r.qweight(&format!("{model_prefix}embed_tokens"), h, cfg.vocab)?;
        ensure!(
            embed.mlx.is_some() || embed.ty == GgmlType::F16,
            "DeepSeek V4 MLX checkpoint embed_tokens must be MLX-quantized or F16 (got {:?})",
            embed.ty
        );
        let output = r.qweight(lm_head_base, h, cfg.vocab)?;
        let output_norm =
            r.tensor_f32(&format!("{model_prefix}norm.weight"), Some(h))?;
        let hc_head_prefix = format!("{model_prefix}hc_head");
        let out_hc = HcW {
            fn_w: r.hc_fn(&format!("{hc_head_prefix}.fn"), cfg.hc_dim(), cfg.n_hc)?,
            scale: r.hc_vec(&format!("{hc_head_prefix}.scale"), 1)?,
            base: r.hc_vec(&format!("{hc_head_prefix}.base"), cfg.n_hc)?,
        };

        let group_in = cfg.o_group_heads() * cfg.head_dim;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let p = format!("{model_prefix}layers.{il}.");
            let attn_norm_name = if r.has(&format!("{p}attn_norm.weight")) {
                format!("{p}attn_norm.weight")
            } else {
                format!("{p}input_layernorm.weight")
            };
            let ffn_norm_name = if r.has(&format!("{p}ffn_norm.weight")) {
                format!("{p}ffn_norm.weight")
            } else {
                format!("{p}post_attention_layernorm.weight")
            };
            let attn_norm = r.tensor_f32(&attn_norm_name, Some(h))?;
            let ffn_norm = r.tensor_f32(&ffn_norm_name, Some(h))?;

            let side = |r: &mut MlxReader<'_>, kind: &str| -> Result<HcW> {
                let hp = format!("{p}{kind}_hc");
                Ok(HcW {
                    fn_w: r.hc_fn(&format!("{hp}.fn"), cfg.hc_dim(), cfg.hc_mix())?,
                    scale: r.hc_vec(&format!("{hp}.scale"), 3)?,
                    base: r.hc_vec(&format!("{hp}.base"), cfg.hc_mix())?,
                })
            };
            let hc = [side(&mut r, "attn")?, side(&mut r, "ffn")?];

            let ap = format!("{p}attn");
            let q_a_norm_name = first_existing(
                &r,
                &[
                    format!("{ap}.q_norm"),
                    format!("{ap}.q_a_norm"),
                    format!("{ap}.q_a_layernorm"),
                ],
                ".weight",
            )
            .with_context(|| format!("layer {il}: missing q_norm"))?;
            let kv_norm_name = first_existing(
                &r,
                &[
                    format!("{ap}.kv_norm"),
                    format!("{ap}.kv_a_norm"),
                    format!("{ap}.kv_a_layernorm"),
                ],
                ".weight",
            )
            .with_context(|| format!("layer {il}: missing kv_norm"))?;
            let sinks_base = if r.has(&format!("{ap}.sinks"))
                || r.has(&format!("{ap}.sinks.weight"))
            {
                format!("{ap}.sinks")
            } else {
                format!("{ap}.attn_sinks")
            };

            let comp = if cfg.ratio(il) != 0 {
                Some(load_mlx_comp(
                    &mut r,
                    &[
                        format!("{ap}.compressor"),
                        format!("{ap}.attn_compressor"),
                        format!("{ap}.kv_compressor"),
                    ],
                    h,
                    cfg.compress_lanes(il),
                    cfg.head_dim,
                    cfg.ratio(il),
                )?)
            } else {
                None
            };
            let indexer = if cfg.has_indexer(il) {
                let ix = format!("{ap}.indexer");
                let proj_base = if r.has(&format!("{ix}.weights_proj.weight")) {
                    format!("{ix}.weights_proj")
                } else {
                    format!("{ix}.proj")
                };
                Some(IndexerW {
                    comp: load_mlx_comp(
                        &mut r,
                        &[
                            format!("{ix}.compressor"),
                            format!("{ap}.indexer_compressor"),
                        ],
                        h,
                        cfg.compress_lanes(il),
                        cfg.indexer_dim,
                        cfg.ratio(il),
                    )?,
                    q_b: r.qweight(
                        &format!("{ix}.wq_b"),
                        cfg.q_lora,
                        cfg.indexer_heads * cfg.indexer_dim,
                    )?,
                    proj: r.qweight(&proj_base, h, cfg.indexer_heads)?,
                })
            } else {
                None
            };

            let fp = format!("{p}ffn");
            let is_hash = cfg.is_hash_layer(il);
            let bias = if !is_hash {
                Some(r.tensor_f32(
                    &format!("{fp}.gate.e_score_correction_bias"),
                    Some(cfg.n_expert),
                )?)
            } else {
                None
            };
            let hash = if is_hash {
                Some(load_mlx_tid2eid(
                    &mut r,
                    &format!("{fp}.gate.tid2eid"),
                    cfg.vocab,
                    cfg.n_expert_used,
                    cfg.n_expert,
                )?)
            } else {
                None
            };

            let gate = load_mlx_switch_mlp(
                &mut r,
                &format!("{fp}.switch_mlp.gate_proj"),
                h,
                cfg.n_expert * cfg.ff_expert,
            )?;
            let up = load_mlx_switch_mlp(
                &mut r,
                &format!("{fp}.switch_mlp.up_proj"),
                h,
                cfg.n_expert * cfg.ff_expert,
            )?;
            let down = load_mlx_switch_mlp(
                &mut r,
                &format!("{fp}.switch_mlp.down_proj"),
                cfg.ff_expert,
                cfg.n_expert * h,
            )?;
            let all_mlx = gate.mlx.is_some() && up.mlx.is_some() && down.mlx.is_some();
            let all_mxfp4 = gate.mlx.is_none()
                && up.mlx.is_none()
                && down.mlx.is_none()
                && gate.ty == GgmlType::Mxfp4
                && up.ty == GgmlType::Mxfp4
                && down.ty == GgmlType::Mxfp4;
            ensure!(
                all_mlx || all_mxfp4,
                "layer {il}: switch_mlp gate/up/down must all be MLX-quantized or all MXFP4"
            );

            layers.push(LayerW {
                attn_norm,
                ffn_norm,
                hc,
                q_a: r.qweight(&format!("{ap}.wq_a"), h, cfg.q_lora)?,
                q_a_norm: r
                    .tensor_f32(&format!("{q_a_norm_name}.weight"), Some(cfg.q_lora))?,
                q_b: r.qweight(&format!("{ap}.wq_b"), cfg.q_lora, cfg.q_dim())?,
                kv: r.qweight(&format!("{ap}.wkv"), h, cfg.head_dim)?,
                kv_norm: r.tensor_f32(
                    &format!("{kv_norm_name}.weight"),
                    Some(cfg.head_dim),
                )?,
                sinks: tensor_f32_opt_weight(&mut r, &sinks_base, cfg.n_head)?,
                out_a: r.qweight(
                    &format!("{ap}.wo_a"),
                    group_in,
                    cfg.o_groups * cfg.o_lora,
                )?,
                out_b: r.qweight(
                    &format!("{ap}.wo_b"),
                    cfg.o_groups * cfg.o_lora,
                    h,
                )?,
                comp,
                indexer,
                comp_v41: None,
                indexer_v41: None,
                engram: None,
                router: r.qweight(&format!("{fp}.gate"), h, cfg.n_expert)?,
                bias,
                hash,
                gate,
                up,
                down,
                sh_gate: r.qweight(
                    &format!("{fp}.shared_experts.gate_proj"),
                    h,
                    cfg.ff_expert,
                )?,
                sh_up: r.qweight(
                    &format!("{fp}.shared_experts.up_proj"),
                    h,
                    cfg.ff_expert,
                )?,
                sh_down: r.qweight(
                    &format!("{fp}.shared_experts.down_proj"),
                    cfg.ff_expert,
                    h,
                )?,
            });
        }

        let checkpoint_id = dir_checkpoint_id(dir, &cfg_bytes)?;
        #[cfg(target_os = "linux")]
        let checkpoint_id =
            format!("{checkpoint_id}-mu{}-m8{}", ctx.matrix_units(), ctx.matrix8_f16());

        let stop_ids = tokenizer::stop_ids_from_dir(dir, &cfg);
        let max_seq = max_seq.max(4).min(cfg.context_length);

        let mut exec = Self {
            cfg,
            checkpoint_id,
            fit: None,
            mapped: None,
            extra_buffers: r.buffers,
            stop_ids,
            layers,
            embed,
            output,
            output_norm,
            out_hc: Some(out_hc),
            engram: None,
            dspark: None,
            prefill_rows: PREFILL_CHUNK,
            verify_max_rows: EXACT_ROWS,
            max_seq,
        };
        if options.mtp_drafts > 0 && std::env::var_os("LILY_DS4_DSPARK").is_some() {
            let support = dspark_path(dir)?;
            exec.load_dspark(ctx, &support)?;
            let wide_ok = wide_verify_ok(
                options.memory_limit,
                ctx.recommended_working_set() as u64,
            );
            exec.verify_max_rows = verify_rows_for(wide_ok);
            eprintln!("DSpark drafter: {}", support.display());
        }
        exec.fit = exec.compute_session_fit(ctx, options)?;
        Ok(exec)
    }

    /// Loads the DSpark support GGUF onto this executor so new states keep its
    /// support rings and speculation proposes blocks.
    #[allow(dead_code)]
    pub(crate) fn load_dspark(
        &mut self,
        ctx: &MetalContext,
        path: &Path,
    ) -> Result<()> {
        self.dspark = Some(GraphDspark::load(ctx, path, &self.cfg)?);
        Ok(())
    }

    /// Whether the DSpark drafter is loaded.
    #[allow(dead_code)]
    pub(crate) fn has_dspark(&self) -> bool {
        self.dspark.is_some()
    }

    fn check_spec_dims(spec: &ModelGraphSpec, cfg: &Config) -> Result<()> {
        ensure!(
            spec.dims.num_layers == cfg.n_layer
                && spec.layer_schedule.len() == cfg.n_layer,
            "spec layer count ({} / schedule {}) does not match config {}",
            spec.dims.num_layers,
            spec.layer_schedule.len(),
            cfg.n_layer
        );
        ensure!(
            spec.dims.hidden_size == cfg.hidden && spec.dims.vocab_size == cfg.vocab,
            "spec dims (hidden={}, vocab={}) do not match config (hidden={}, vocab={})",
            spec.dims.hidden_size,
            spec.dims.vocab_size,
            cfg.hidden,
            cfg.vocab
        );
        ensure!(
            spec.dims.num_attention_heads == cfg.n_head,
            "spec num_attention_heads {} does not match config {}",
            spec.dims.num_attention_heads,
            cfg.n_head
        );
        Ok(())
    }

    /// Model configuration parsed from the checkpoint.
    #[allow(dead_code)]
    pub(crate) fn config(&self) -> &Config {
        &self.cfg
    }

    /// Vocabulary size.
    pub(crate) fn vocab_size(&self) -> usize {
        self.cfg.vocab
    }

    fn compute_session_fit(
        &self,
        ctx: &MetalContext,
        options: &LoadOptions,
    ) -> Result<Option<crate::engine::memory::SessionFit>> {
        let support = self.dspark.as_ref().map_or(0, GraphDspark::state_bytes);
        crate::engine::memory::SessionFit::for_compressed(
            ctx,
            options,
            self.cfg.context_length,
            self.prefill_rows,
            self.verify_max_rows,
            || self.new_batch_scratch(ctx, self.prefill_rows),
            |capacity, checkpoints| {
                session_size(&self.cfg, capacity, checkpoints, support)
            },
        )
    }

    /// Maximum sequence length served by this executor.
    pub(crate) fn max_seq(&self) -> usize {
        self.fit.map_or(self.max_seq, |f| f.context)
    }

    /// Stop / EOS token IDs.
    pub(crate) fn eos_token_ids(&self) -> Vec<u32> {
        self.stop_ids.clone()
    }

    /// Prompt prefill chunk size.
    pub(crate) fn prefill_rows(&self) -> usize {
        self.prefill_rows
    }

    /// Maximum exact-GEMV / verify row count.
    #[allow(dead_code)]
    pub(crate) fn verify_max_rows(&self) -> usize {
        self.verify_max_rows
    }

    /// Maximum rows allowed in a continuous-batching pass (up to
    /// [`EXACT_ROWS`]; disabled for fitted loads reserving one live session,
    /// while DSpark owns shared scratch, and for V4.1 with Engram).
    pub(crate) fn max_batch_rows(&self) -> usize {
        if self.fit.is_some() || self.dspark.is_some() || self.cfg.is_v41() {
            0
        } else {
            self.verify_max_rows.min(EXACT_ROWS)
        }
    }

    /// Maximum total rows allowed in a packed multi-request verification pass
    /// (kept within [`EXACT_ROWS`], matching `Ds4Model::max_verify_batch_rows`).
    #[allow(dead_code)]
    pub(crate) fn max_verify_batch_rows(&self, sc: &Ds4GraphScratch) -> usize {
        if self.max_batch_rows() == 0 { 0 } else { sc.verify_rows().min(EXACT_ROWS) }
    }

    /// Maximum drafts per block in a packed verification pass (matching
    /// `Scheduling::max_verify_block_drafts`).
    #[allow(dead_code)]
    pub(crate) fn max_verify_block_drafts(&self) -> usize {
        usize::MAX
    }

    /// Draft tokens a DSpark block proposes, `0` without DSpark loaded.
    #[allow(dead_code)]
    pub(crate) fn max_drafts(&self) -> usize {
        self.dspark.as_ref().map_or(0, |ds| ds.block)
    }

    /// Writes point-mass (`q(d) = 1.0`) draft distributions for `drafts` into
    /// `scratch.draft_dists` before a stochastic `ContextCopy` [`Self::verify`].
    #[allow(dead_code)]
    pub(crate) fn set_copy_draft_dists(
        &self,
        scratch: &mut Ds4GraphScratch,
        drafts: &[u32],
    ) -> Result<()> {
        let dists = scratch.draft_dists.as_ref().ok_or_else(|| {
            anyhow::anyhow!("set_copy_draft_dists without draft distributions")
        })?;
        let limit = self.verify_max_rows.min(scratch.verify_rows()).saturating_sub(1);
        ensure!(
            drafts.len() <= limit,
            "{} copy drafts exceed verify window {limit}",
            drafts.len()
        );
        dists.write_point_mass(drafts)?;
        scratch.copy_drafts.clear();
        scratch.copy_drafts.extend_from_slice(drafts);
        Ok(())
    }

    /// Proposes the initial DSpark block after prefill (matching
    /// `Ds4Model::draft_initial`).
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn draft_initial(
        &self,
        ctx: &MetalContext,
        state: &mut Ds4GraphState,
        scratch: &mut Ds4GraphBatchScratch,
        first: u32,
        drafts: usize,
        _params: &SamplingParams,
        _step0: usize,
    ) -> Result<Vec<u32>> {
        scratch.scratch.copy_drafts.clear();
        state.ensure_capacity(ctx, state.pos + self.max_drafts() + 1)?;
        self.scheduled_block(ctx, state, &scratch.scratch, &scratch.core, first, drafts)
    }

    /// Verifies `pending` and `drafts` in a single synchronous GPU pass
    /// (matching `Ds4Model::verify`). Caller must complete with
    /// [`Self::finish_speculation`] before reusing `state` or `scratch`.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut Ds4GraphState,
        scratch: &mut Ds4GraphBatchScratch,
        pending: u32,
        drafts: &[u32],
        params: &SamplingParams,
        step0: usize,
        next_drafts: usize,
    ) -> Result<(Vec<u32>, PendingPass<'a>)> {
        let copy_drafts = std::mem::take(&mut scratch.scratch.copy_drafts);
        let rows = 1 + drafts.len();
        let max_rows = self.verify_max_rows.min(scratch.scratch.verify_rows());
        ensure!(rows <= max_rows, "a verify pass of {rows} rows exceeds {max_rows}");
        ensure!(state.spec.is_none(), "a verify pass is already pending");
        state.ensure_capacity(ctx, state.pos + rows + self.max_drafts() + 1)?;
        let mut tok_buf = [0u32; WIDE_VERIFY_ROWS];
        tok_buf[0] = pending;
        tok_buf[1..rows].copy_from_slice(drafts);
        let tokens = &tok_buf[..rows];
        check_tokens(tokens, self.cfg.vocab)?;
        write_words(&scratch.scratch.spec_tokens, tokens)?;
        let use_spec = samples(params)
            && scratch.scratch.draft_dists.is_some()
            && !drafts.is_empty()
            && drafts == copy_drafts.as_slice();
        let sc: &Ds4GraphScratch = &scratch.scratch;
        let core: &UnifiedScratch = &scratch.core;
        let pass = ctx.begin_concurrent()?;
        if rows <= EXACT_ROWS {
            pass.set_short();
        }
        let enc = Enc {
            logits: Logits::All,
            defer: rows > 1,
            capture: self.dspark.is_some(),
        };
        let layout = ExecLayout::sequence(state, rows);
        self.encode_rows(
            ctx,
            &pass,
            &layout,
            sc,
            &sc.spec_tokens,
            enc,
            Some(&core.batch_logits),
            0..self.cfg.n_layer,
        )?;
        VerifySampling {
            logits: &core.batch_logits,
            tokens: &sc.spec_tokens,
            draws: &core.batch_draws,
            sampler: &core.sampler,
            params,
            step0,
            rows,
            use_spec,
            barriers: VerifyBarriers::AfterEachRow,
        }
        .encode(ctx, &pass, |r| {
            sc.draft_dists.as_ref().expect("draft_dists checked above").slot(r)
        })?;
        pass.commit_wait()?;
        let (draws, done) =
            crate::generate::completed_verification(ctx, &core.batch_draws, rows)?;
        state.spec = Some((state.pos, rows, draws.clone()));
        state.spec_k = next_drafts;
        state.pos += rows;
        Ok((draws, done))
    }

    /// Commits the accepted prefix of a pending [`Self::verify`] pass, uncounts
    /// rejected penalty draws, updates the DSpark schedule, and proposes the
    /// next block when `propose` is true (matching `Ds4Model::finish_speculation`).
    #[allow(dead_code)]
    pub(crate) fn finish_speculation(
        &self,
        ctx: &MetalContext,
        state: &mut Ds4GraphState,
        scratch: &mut Ds4GraphBatchScratch,
        accepted: usize,
        propose: bool,
        draft: PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        draft.wait()?;
        scratch.scratch.copy_drafts.clear();
        let (pos0, rows, draws) = state
            .spec
            .take()
            .ok_or_else(|| anyhow::anyhow!("no verify pass pending"))?;
        let kept = crate::spec_control::kept_rows(accepted, rows)?;
        if rows > 1 {
            self.commit_rows(ctx, state, &scratch.scratch, pos0, 0, kept)?;
        } else if let Some(ds) = state.ds.as_mut() {
            ds.note(pos0, 1);
        }
        state.pos = pos0 + kept;
        scratch.core.sampler.uncount_rejected(&draws, kept);
        if rows > 1 {
            state.sched.verified(accepted);
        }
        if !propose {
            return Ok(Vec::new());
        }
        let k = state.spec_k;
        self.scheduled_block(
            ctx,
            state,
            &scratch.scratch,
            &scratch.core,
            draws[accepted],
            k,
        )
    }

    /// Runs a packed multi-request verification batch matching
    /// `Ds4Model::verify_batch`. Each tuple is `(state, slot, pending, drafts,
    /// draw)`. Returns draws in packed row order; caller must call
    /// [`Self::finish_verify_block`] for every block before reusing scratch.
    #[allow(dead_code)]
    pub(crate) fn verify_batch_runs(
        &self,
        ctx: &MetalContext,
        batch_scratch: &mut Ds4GraphBatchScratch,
        blocks: &[(&Ds4GraphState, usize, u32, &[u32], Draw<'_>)],
    ) -> Result<Vec<u32>> {
        ensure!(
            blocks.iter().all(|(st, ..)| st.spec.is_none()),
            "a verify pass is already pending"
        );
        let slots = self.max_batch_rows().min(EXACT_ROWS);
        let n: usize = blocks.iter().map(|(_, _, _, d, _)| 1 + d.len()).sum();
        let max_rows = self.max_verify_batch_rows(&batch_scratch.scratch);
        ensure!(
            (2..=slots).contains(&blocks.len()) && n <= max_rows,
            "cannot verify {} requests in {n} rows",
            blocks.len()
        );
        let mut last_slot = 0usize;
        let mut depth = 0usize;
        let mut ids = Vec::with_capacity(n);
        let mut runs = Vec::with_capacity(blocks.len());
        let mut offset = 0usize;
        for (i, &(st, slot, token, drafts, _)) in blocks.iter().enumerate() {
            ensure!(
                slot < slots && blocks[..i].iter().all(|(_, prev, ..)| *prev != slot),
                "invalid or duplicate verification slot {slot}"
            );
            ensure!(
                st.pos > 0
                    && st.capacity.saturating_sub(st.pos) > drafts.len()
                    && drafts.len() <= self.max_verify_block_drafts(),
                "verification block {i} exceeds available rows"
            );
            last_slot = last_slot.max(slot);
            depth = depth.max(drafts.len());
            ids.push(token);
            ids.extend_from_slice(drafts);
            let len = 1 + drafts.len();
            runs.push(ExecRun { state: st, offset, len });
            offset += len;
        }
        check_tokens(&ids, self.cfg.vocab)?;
        if batch_scratch.sampler_at(last_slot).is_none() {
            batch_scratch.resize_session_slots(ctx, last_slot + 1)?;
        }
        let ids_view = batch_scratch.core.batch_tokens.view(0, &[n])?;
        ids_view.write_bytes(bytemuck::cast_slice(&ids))?;
        let exec_layout = ExecLayout { runs, total_len: n, defer: true };
        let pass =
            self.encode_exec_layout(ctx, batch_scratch, &exec_layout, &ids_view)?;
        let core = &batch_scratch.core;
        #[cfg(target_os = "linux")]
        if let Some(sampler) = greedy_scratch(
            blocks.iter().map(|&(_, slot, _, _, draw)| (slot, draw.params)),
            |slot| core.session_samplers.get(slot),
        ) && sampler.try_argmax_rows(
            ctx,
            &pass,
            &core.batch_logits,
            &core.batch_draws,
            n,
        )? {
            pass.commit_wait()?;
            return core.batch_draws.view(0, &[n])?.to_u32();
        }
        for local in 0..=depth {
            let mut row_off = 0usize;
            for &(_, slot, _, drafts, draw) in blocks {
                if local <= drafts.len() {
                    let sampler = core.session_samplers.get(slot).ok_or_else(|| {
                        anyhow::anyhow!("missing batch sampler {slot}")
                    })?;
                    let vocab = sampler.vocab();
                    let idx = row_off + local;
                    sample_f32(
                        ctx,
                        &pass,
                        &core.batch_logits.view(idx * vocab, &[vocab])?,
                        sampler,
                        draw.params,
                        draw.step + local,
                        &core.batch_draws.view(idx, &[1])?,
                    )?;
                }
                row_off += 1 + drafts.len();
            }
            if local < depth {
                pass.memory_barrier()?;
            }
        }
        pass.commit_wait()?;
        core.batch_draws.view(0, &[n])?.to_u32()
    }

    /// Finalizes one block from [`Self::verify_batch_runs`]: uncounts rejected
    /// suffix penalty draws, advances `state` by `kept`, and commits its
    /// deferred raw and compressor rings.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn finish_verify_block(
        &self,
        ctx: &MetalContext,
        batch_scratch: &mut Ds4GraphBatchScratch,
        state: &mut Ds4GraphState,
        slot: usize,
        params: &SamplingParams,
        drafts_len: usize,
        offset: usize,
        draws: &[u32],
        kept: usize,
    ) -> Result<()> {
        ensure!(
            draws.len() == 1 + drafts_len && (1..=draws.len()).contains(&kept),
            "invalid packed verification prefix"
        );
        if params.uses_penalties() && kept < draws.len() {
            batch_scratch
                .core
                .session_samplers
                .get(slot)
                .ok_or_else(|| anyhow::anyhow!("missing batch sampler {slot}"))?
                .uncount_rejected(draws, kept);
        }
        let pos0 = state.pos;
        for _ in 0..kept {
            state.advance(1);
        }
        self.commit_rows(ctx, state, &batch_scratch.scratch, pos0, offset, kept)
    }

    /// Allocates a new session state sized for `capacity` tokens.
    pub(crate) fn new_state(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Ds4GraphState> {
        let max_capacity = self.fit.map_or(self.max_seq, |f| f.capacity);
        if self.fit.is_some() {
            ensure!(
                capacity <= max_capacity,
                "session exceeds fitted capacity {max_capacity}"
            );
        }
        let cap = capacity.max(4).min(max_capacity);
        let mut st = Ds4GraphState::new(ctx, &self.cfg, cap, max_capacity)?;
        if let Some(ds) = &self.dspark {
            st.ds = Some(ds.new_state(ctx)?);
        }
        Ok(st)
    }

    /// Allocates a continuous-batching scratch wrapper for `rows::DeviceGraph`.
    pub(crate) fn new_batch_scratch(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Ds4GraphBatchScratch> {
        Ds4GraphBatchScratch::new(ctx, self, capacity)
    }

    /// Borrowed references to every mapped or uploaded GPU weight buffer.
    #[allow(dead_code)]
    pub(crate) fn weight_buffers(&self) -> Vec<&GpuBuffer> {
        let mut out: Vec<&GpuBuffer> = match &self.mapped {
            Some(m) => m.buffers.iter().map(Rc::as_ref).collect(),
            None => self.extra_buffers.iter().map(Rc::as_ref).collect(),
        };
        if let Some(ds) = &self.dspark {
            out.extend(ds.mapped.buffers.iter().map(Rc::as_ref));
        }
        out
    }

    /// Peak GPU bytes while a session grows to `capacity` tokens with
    /// `checkpoints` snapshots (including DSpark support rings when loaded).
    #[allow(dead_code)]
    pub(crate) fn session_peak(&self, capacity: usize, checkpoints: usize) -> usize {
        let support = self.dspark.as_ref().map_or(0, GraphDspark::state_bytes);
        session_peak_bytes(&self.cfg, capacity, checkpoints, support)
            .and_then(|n| usize::try_from(n).ok())
            .unwrap_or(usize::MAX)
    }

    /// Peak memory reserve required when rotating sessions up to `max_seq`.
    #[allow(dead_code)]
    pub(crate) fn rotation_reserve(&self, max_seq: usize) -> usize {
        self.rotation_reserve_with_checkpoints(
            max_seq,
            crate::engine::memory::CHECKPOINTS_PER_SESSION
                + crate::engine::memory::DECODE_CHECKPOINTS_PER_SESSION,
        )
    }

    /// Peak memory reserve for session rotation with an explicit checkpoint
    /// count (`0` when batching/rotation is disabled, e.g. with DSpark loaded).
    pub(crate) fn rotation_reserve_with_checkpoints(
        &self,
        max_seq: usize,
        checkpoints: usize,
    ) -> usize {
        if self.max_batch_rows() == 0 {
            return 0;
        }
        let Some(capacity) =
            max_seq.max(64).checked_next_multiple_of(4).and_then(|c| c.checked_mul(2))
        else {
            return usize::MAX;
        };
        let support = self.dspark.as_ref().map_or(0, GraphDspark::state_bytes);
        session_peak_bytes(&self.cfg, capacity, checkpoints, support)
            .and_then(|b| usize::try_from(b).ok())
            .unwrap_or(usize::MAX)
    }

    /// Persistence format tag binding disk snapshots to this checkpoint and
    /// execution policy (matching `deepseek4::engine`).
    pub(crate) fn persistence_format(&self) -> String {
        checkpoint::tag(
            "deepseek4",
            &self.checkpoint_id,
            (self.prefill_rows, self.verify_max_rows),
        )
    }

    /// Reads a serialized [`Ds4GraphSnapshot`] from `r`, validating position
    /// bounds, optional Engram history, and trailing EOF against this model's
    /// ring geometry.
    pub(crate) fn read_snapshot(
        &self,
        ctx: &MetalContext,
        r: &mut dyn Read,
    ) -> Result<Ds4GraphSnapshot> {
        read_snapshot_for_cfg(ctx, &self.cfg, r)
    }

    /// Host-side Engram n-gram hashing and NVMe table gathering for `tokens`
    /// starting at `st.pos`.
    fn stage_engram(
        &self,
        st: &Ds4GraphState,
        sc: &Ds4GraphScratch,
        tokens: &[u32],
    ) -> Result<()> {
        let (Some(eg_cfg), Some(eg_tbl)) = (&self.cfg.engram, &self.engram) else {
            return Ok(());
        };
        let n_cols = eg_cfg.n_cols();
        let row_bytes = eg_tbl.row_bytes();
        let mut ids = Vec::with_capacity(tokens.len() * n_cols);
        let mut raw = vec![0u8; tokens.len() * n_cols * row_bytes];
        for e in 0..eg_cfg.layers.len() {
            ids.clear();
            engram_hash(eg_cfg, e, tokens, st.pos, &st.engram_hist, &mut ids);
            eg_tbl.gather_raw(&ids, &mut raw)?;
            let dst = sc.engram_raw[e].view(0, &[raw.len()])?;
            dst.write_bytes(&raw)?;
        }
        Ok(())
    }

    /// Host-side preparation for a single-token pipelined GPU decode step
    /// consuming `token` (stages V4.1 Engram rows and advances n-gram history).
    pub(crate) fn prepare_step_inputs(
        &self,
        state: &mut Ds4GraphState,
        scratch: &Ds4GraphScratch,
        token: u32,
    ) -> Result<()> {
        check_tokens(&[token], self.cfg.vocab)?;
        if self.engram.is_some() {
            self.stage_engram(state, scratch, &[token])?;
            advance_hist(&mut state.engram_hist, &[token]);
        }
        Ok(())
    }

    /// Feeds prompt `tokens` in chunks of `self.prefill_rows` (using 1-layer
    /// prefill pass pipelining with at most 2 passes in flight). Returns the
    /// last row's logits when `logits` is true.
    pub(crate) fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut Ds4GraphState,
        scratch: &mut Ds4GraphBatchScratch,
        tokens: &[u32],
        logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        ensure!(!tokens.is_empty(), "empty DeepSeek 4 graph prefill");
        check_tokens(tokens, self.cfg.vocab)?;
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        let n_chunks = tokens.len().div_ceil(self.prefill_rows);
        for (i, chunk) in tokens.chunks(self.prefill_rows).enumerate() {
            scratch.stage_tokens(chunk)?;
            self.stage_engram(state, &scratch.scratch, chunk)?;
            let want =
                if logits && i + 1 == n_chunks { Logits::Last } else { Logits::None };
            self.run_rows(
                ctx,
                state,
                &scratch.scratch,
                &scratch.core,
                chunk.len(),
                want,
                None,
                |_| Ok(()),
            )?;
            self.note_seeded(state, chunk.len());
            advance_hist(&mut state.engram_hist, chunk);
            state.pos += chunk.len();
        }
        if logits { Ok(Some(scratch.core.logits.to_f32()?)) } else { Ok(None) }
    }

    /// Runs a single synchronous decode step for `token`, advances `state.pos`,
    /// and returns the resulting vocab-sized F32 logits vector.
    #[allow(dead_code)]
    pub(crate) fn decode_step(
        &self,
        ctx: &MetalContext,
        state: &mut Ds4GraphState,
        scratch: &mut Ds4GraphBatchScratch,
        token: u32,
    ) -> Result<Vec<f32>> {
        check_tokens(&[token], self.cfg.vocab)?;
        state.ensure_capacity(ctx, state.pos + 1)?;
        scratch.stage_tokens(&[token])?;
        self.stage_engram(state, &scratch.scratch, &[token])?;
        self.run_rows(
            ctx,
            state,
            &scratch.scratch,
            &scratch.core,
            1,
            Logits::Last,
            None,
            |_| Ok(()),
        )?;
        self.note_seeded(state, 1);
        advance_hist(&mut state.engram_hist, &[token]);
        state.pos += 1;
        scratch.core.logits.to_f32()
    }

    /// Encodes a single-token decode step reading the input token ID from GPU
    /// buffer `token_buf` and writing vocab-sized F32 logits into `out_logits`,
    /// returning the open [`ComputePass`] so callers can append GPU sampling
    /// before ending/committing.
    pub(crate) fn encode_decode_pass<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Ds4GraphState,
        scratch: &Ds4GraphBatchScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<ComputePass<'c>> {
        ensure!(state.pos < state.capacity, "decode step past state capacity");
        ensure!(
            token_buf.dtype() == DType::U32 && token_buf.numel() >= 1,
            "decode token_buf must hold at least 1 U32"
        );
        ensure!(
            out_logits.dtype() == DType::F32 && out_logits.numel() >= self.cfg.vocab,
            "decode out_logits must hold at least {} F32 values",
            self.cfg.vocab
        );
        let pass = ctx.begin_concurrent()?;
        pass.set_short();
        let layout = ExecLayout::sequence(state, 1);
        let enc =
            Enc { logits: Logits::Last, defer: false, capture: self.dspark.is_some() };
        self.encode_rows(
            ctx,
            &pass,
            &layout,
            &scratch.scratch,
            token_buf,
            enc,
            Some(out_logits),
            0..self.cfg.n_layer,
        )?;
        Ok(pass)
    }

    /// Encodes and commits a pipelined single-token GPU decode step reading
    /// from `token_buf` and writing logits into `out_logits`.
    #[allow(dead_code)]
    pub(crate) fn encode_decode_step<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Ds4GraphState,
        scratch: &Ds4GraphBatchScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<PendingPass<'c>> {
        self.encode_decode_pass(ctx, state, scratch, token_buf, out_logits)?.commit()
    }

    /// Encodes a continuous batch matching [`rows::DeviceGraph::encode_batch`]
    /// and returns the open [`ComputePass`] so [`rows`] can append sampling.
    #[allow(dead_code)]
    pub(crate) fn encode_batch_layout<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Ds4GraphBatchScratch,
        layout: rows::Layout<'_, Ds4GraphState>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let exec_layout = ExecLayout::from_rows_layout(&layout);
        self.encode_exec_layout(ctx, batch_scratch, &exec_layout, ids)
    }

    /// Encodes a continuous batch from extracted `(state, offset, len)` runs,
    /// allowing enum-wrapped [`rows::DeviceGraph`] callers to dispatch without
    /// rebuilding a slice of typed `BatchRow`s.
    #[allow(dead_code)]
    pub(crate) fn encode_batch_runs<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Ds4GraphBatchScratch,
        runs: Vec<(&Ds4GraphState, usize, usize)>,
        total_len: usize,
        defer: bool,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let exec_layout = ExecLayout {
            runs: runs
                .into_iter()
                .map(|(state, offset, len)| ExecRun { state, offset, len })
                .collect(),
            total_len,
            defer,
        };
        self.encode_exec_layout(ctx, batch_scratch, &exec_layout, ids)
    }

    /// Commits a deferred verify run's accepted prefix from `scratch.verify`
    /// (and DSpark stage support rows when loaded) into `state`'s rings at
    /// `pos0`.
    #[allow(dead_code)]
    pub(crate) fn commit_rows(
        &self,
        ctx: &MetalContext,
        state: &mut Ds4GraphState,
        scratch: &Ds4GraphScratch,
        pos0: usize,
        offset: usize,
        rows: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let run = rows::Run { state: &*state, offset, len: rows };
        let pass = ctx.begin_concurrent()?;
        if rows <= EXACT_ROWS {
            pass.set_short();
        }
        for (il, l) in self.layers.iter().enumerate() {
            let ls = &state.layers[il];
            let b = scratch.verify[il].bufs();
            let kv = run.packed(b.kv_run, cfg.head_dim)?;
            d::ring_store(ctx, &pass, &kv, &ls.ring, pos0, rows)?;
            for (cg, _, ckv, gate) in l.compressors(ls, &b, cfg, il) {
                let ckv = run.packed(ckv, cg.width())?;
                let gate = run.packed(gate, cg.width())?;
                d::comp_ring(ctx, &pass, &cg, &ckv, &gate, pos0, rows)?;
            }
        }
        if let (Some(ds), Some(dsc), Some(dst)) = (&self.dspark, &scratch.ds, &state.ds)
        {
            for s in 0..ds.stages.len() {
                let kv = run.packed(&dsc.kv16[s], cfg.head_dim)?;
                d::ring_store(ctx, &pass, &kv, &dst.rings[s], pos0, rows)?;
            }
        }
        pass.commit_wait()?;
        if let Some(dst) = state.ds.as_mut() {
            dst.note(pos0, rows);
        }
        Ok(())
    }

    fn encode_exec_layout<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Ds4GraphBatchScratch,
        exec_layout: &ExecLayout<'_>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let sc = &batch_scratch.scratch;
        for run in &exec_layout.runs {
            ensure!(
                run.state.pos + run.len <= run.state.capacity,
                "batched DeepSeek step exceeds session cache capacity"
            );
        }
        let pass = ctx.begin_concurrent()?;
        if exec_layout.total_len <= EXACT_ROWS {
            pass.set_short();
        }
        pass.set_label("deepseek4 graph batch");
        let enc = Enc { logits: Logits::All, defer: exec_layout.defer, capture: false };
        self.encode_rows(
            ctx,
            &pass,
            exec_layout,
            sc,
            ids,
            enc,
            Some(&batch_scratch.core.batch_logits),
            0..self.cfg.n_layer,
        )?;
        Ok(pass)
    }

    /// Runs `m` rows staged in `core.batch_tokens` without advancing `st.pos`.
    /// Small decode/verify runs (`m <= sc.verify_rows`) use a 4-cut pass
    /// schedule; prompt runs (`m > sc.verify_rows`) pipeline 1 layer per pass
    /// with at most 2 passes in flight.
    #[allow(clippy::too_many_arguments)]
    fn run_rows(
        &self,
        ctx: &MetalContext,
        st: &Ds4GraphState,
        sc: &Ds4GraphScratch,
        core: &UnifiedScratch,
        m: usize,
        logits: Logits,
        out_logits: Option<&Tensor>,
        tail: impl FnOnce(&ComputePass<'_>) -> Result<()>,
    ) -> Result<()> {
        ensure!(st.pos + m <= st.capacity, "DeepSeek step exceeds cache capacity");
        let n = self.cfg.n_layer;
        let layout = ExecLayout::sequence(st, m);
        let enc = Enc { logits, defer: false, capture: self.dspark.is_some() };
        let out_logits = out_logits.or(Some(&core.batch_logits));
        if m <= sc.verify_rows {
            let ranges = four_cut_ranges(n);
            let mut pending: Vec<PendingPass<'_>> =
                Vec::with_capacity(ranges.len().saturating_sub(1));
            let last_idx = ranges.len() - 1;
            let mut tail = Some(tail);
            for (idx, range) in ranges.into_iter().enumerate() {
                let pass = ctx.begin_concurrent()?;
                if m <= EXACT_ROWS {
                    pass.set_short();
                }
                self.encode_rows(
                    ctx,
                    &pass,
                    &layout,
                    sc,
                    &core.batch_tokens,
                    enc,
                    out_logits,
                    range,
                )?;
                if idx == last_idx {
                    if let Some(f) = tail.take() {
                        f(&pass)?;
                    }
                    let res = pass.commit_wait();
                    for p in pending {
                        p.wait()?;
                    }
                    return res;
                }
                pending.push(pass.commit()?);
            }
            return Ok(());
        }
        let mut pending: VecDeque<PendingPass<'_>> = VecDeque::new();
        let mut tail = Some(tail);
        for il in 0..n {
            let pass = ctx.begin_concurrent()?;
            self.encode_rows(
                ctx,
                &pass,
                &layout,
                sc,
                &core.batch_tokens,
                enc,
                out_logits,
                il..il + 1,
            )?;
            while pending.len() >= 2 {
                if let Some(p) = pending.pop_front() {
                    p.wait()?;
                }
            }
            if il + 1 == n {
                if let Some(f) = tail.take() {
                    f(&pass)?;
                }
                pass.commit_wait()?;
            } else {
                pending.push_back(pass.commit()?);
            }
        }
        for p in pending {
            p.wait()?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rows(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layout: &ExecLayout<'_>,
        sc: &Ds4GraphScratch,
        tokens: &Tensor,
        enc: Enc,
        out_logits: Option<&Tensor>,
        layers: std::ops::Range<usize>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let m = layout.total_len;
        ensure!((1..=self.prefill_rows).contains(&m), "run of {m} rows");
        ensure!(layers.end <= cfg.n_layer, "layers {layers:?} past {}", cfg.n_layer);
        ensure!(
            !enc.defer || m <= sc.verify_rows,
            "deferred verify pass of {m} rows exceeds {}",
            sc.verify_rows
        );
        let capture = enc.capture && self.dspark.is_some();
        let cap_rows = m.min(d::WINDOW);
        let cap = |slot: usize| capture.then_some((slot, m - cap_rows, cap_rows));
        if layers.start == 0 {
            if self.embed.mlx.is_some() || self.embed.ty == GgmlType::F16 {
                d::embed(ctx, pass, &self.embed, tokens, &sc.h, m)?;
            } else {
                inkling2::embed(ctx, pass, tokens, &self.embed, &sc.hidden, m)?;
                pass.memory_barrier()?;
                d::hc_broadcast(ctx, pass, &sc.hidden, &sc.h, m, cfg.hidden)?;
            }
            pass.memory_barrier()?;
        }
        if cfg.is_v41() {
            for il in layers.clone() {
                let l = &self.layers[il];
                if let (Some(eg_idx), Some(eg_w), Some(eg_cfg), Some(eg_tbl)) = (
                    cfg.engram_index(il),
                    l.engram.as_ref(),
                    cfg.engram.as_ref(),
                    self.engram.as_ref(),
                ) {
                    d::engram_dequant(
                        ctx,
                        pass,
                        &sc.engram_raw[eg_idx],
                        &sc.engram_rows,
                        m,
                        eg_cfg.n_cols(),
                        eg_cfg.head_dim,
                        eg_tbl.row_bytes(),
                        eg_tbl.gguf_type(),
                    )?;
                    pass.memory_barrier()?;
                    self.proj_b_scratch(
                        ctx,
                        pass,
                        &[(&eg_w.kv, &sc.engram_kv)],
                        &sc.engram_rows,
                        &sc.engram_rows_b,
                        m,
                        sc.verify_rows,
                    )?;
                    pass.memory_barrier()?;
                    d::engram_apply(
                        ctx,
                        pass,
                        &sc.h,
                        &sc.engram_kv,
                        &eg_w.gate,
                        m,
                        cfg.hidden,
                        cfg.rms_eps,
                    )?;
                    pass.memory_barrier()?;
                }
                self.hc41_pre(ctx, pass, sc, &l.hc[0], &l.attn_norm, m, il > 0)?;
                self.attention_v41(ctx, pass, layout, sc, l, il, enc.defer)?;
                k::hc_post(
                    ctx,
                    pass,
                    &sc.h,
                    &sc.attn_out,
                    &sc.split,
                    &sc.h,
                    m,
                    cfg.hidden,
                )?;
                pass.memory_barrier()?;
                self.hc41_pre(ctx, pass, sc, &l.hc[1], &l.ffn_norm, m, true)?;
                self.ffn(ctx, pass, sc, l, tokens, m)?;
                k::hc_post(
                    ctx,
                    pass,
                    &sc.h,
                    &sc.ffn_out,
                    &sc.split,
                    &sc.h,
                    m,
                    cfg.hidden,
                )?;
                pass.memory_barrier()?;
            }
            if layers.end < cfg.n_layer {
                return Ok(());
            }
            return self.head(ctx, pass, sc, m, enc.logits, out_logits);
        }
        for il in layers.clone() {
            let l = &self.layers[il];
            // Each HC pre fuses the HC post of the preceding sublayer.
            let prev = (il > 0).then_some(&sc.ffn_out);
            let slot = self.dspark.as_ref().and_then(|ds| {
                ds.targets.iter().position(|&t| t + 1 == il).and_then(cap)
            });
            self.hc_pre_capture(ctx, pass, sc, &l.hc[0], &l.attn_norm, m, prev, slot)?;
            self.attention(ctx, pass, layout, sc, l, il, enc.defer)?;
            self.hc_pre(ctx, pass, sc, &l.hc[1], &l.ffn_norm, m, Some(&sc.attn_out))?;
            self.ffn(ctx, pass, sc, l, tokens, m)?;
        }
        if layers.end < cfg.n_layer {
            return Ok(());
        }
        k::hc_post(ctx, pass, &sc.h, &sc.ffn_out, &sc.split, &sc.h, m, cfg.hidden)?;
        pass.memory_barrier()?;
        if let Some(ds) = self.dspark.as_ref().filter(|_| capture) {
            let (slot, row0, rows) = cap(ds.targets.len() - 1).expect("capturing");
            let st = layout.runs[0].state;
            if enc.logits != Logits::None {
                return self.capture_seeds_and_head(
                    ctx,
                    pass,
                    st,
                    sc,
                    m,
                    slot,
                    row0,
                    rows,
                    st.pos + row0,
                    enc.defer,
                    enc.logits,
                    out_logits,
                );
            }
            self.capture(ctx, pass, sc, slot, row0, rows)?;
            pass.memory_barrier()?;
            self.encode_seeds(ctx, pass, st, sc, st.pos + row0, rows, enc.defer)?;
        }
        self.head(ctx, pass, sc, m, enc.logits, out_logits)
    }

    fn scheduled_block(
        &self,
        ctx: &MetalContext,
        state: &mut Ds4GraphState,
        scratch: &Ds4GraphScratch,
        core: &UnifiedScratch,
        t: u32,
        limit: usize,
    ) -> Result<Vec<u32>> {
        if limit == 0 || !state.sched.draft_now() {
            return Ok(Vec::new());
        }
        let block = self.propose(ctx, state, scratch, core, t, limit)?;
        state.sched.drafted(block.len());
        Ok(block)
    }

    fn capture(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Ds4GraphScratch,
        slot: usize,
        row0: usize,
        rows: usize,
    ) -> Result<()> {
        let (Some(ds), Some(dsc)) = (&self.dspark, &sc.ds) else { return Ok(()) };
        d::hc_capture(
            ctx,
            pass,
            &sc.h,
            &dsc.feat,
            row0,
            rows,
            slot,
            ds.targets.len(),
            self.cfg.hidden,
        )
    }

    /// Overlaps DSpark final-layer capture and support-row seeding with the
    /// disjoint target LM head pipeline (`sc.flat`/`sc.opre`/`sc.hidden`/
    /// `sc.hidden_norm`/`target` vs `dsc.feat`/`dsc.mainx`/`dsc.kv`/`dsc.kv16`).
    #[allow(clippy::too_many_arguments)]
    fn capture_seeds_and_head(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        st: &Ds4GraphState,
        sc: &Ds4GraphScratch,
        m: usize,
        slot: usize,
        row0: usize,
        cap_rows: usize,
        p0: usize,
        defer: bool,
        logits: Logits,
        out_logits: Option<&Tensor>,
    ) -> Result<()> {
        let (Some(ds), Some(dsc), Some(dst)) = (&self.dspark, &sc.ds, &st.ds) else {
            return self.head(ctx, pass, sc, m, logits, out_logits);
        };
        let cfg = &self.cfg;
        let exact = sc.verify_rows;
        let (first, rows) = match logits {
            Logits::None => return Ok(()),
            Logits::Last => (m - 1, 1),
            Logits::All => (0, m),
        };
        ensure!(rows <= exact, "logits of {rows} rows exceeds {exact}");
        let target = out_logits.context("missing output logits buffer")?;
        let h = sc.h.view(first * cfg.hc_dim(), &[rows * cfg.hc_dim()])?;

        self.capture(ctx, pass, sc, slot, row0, cap_rows)?;
        k::rmsnorm(ctx, pass, &h, None, &sc.flat, rows, cfg.hc_dim(), cfg.rms_eps)?;
        pass.memory_barrier()?;

        self.proj(
            ctx,
            pass,
            &[(&ds.main_proj, &dsc.mainx)],
            &dsc.feat,
            cap_rows,
            exact,
        )?;
        let out_hc = self.out_hc.as_ref().context("DSpark requires output_hc")?;
        self.proj(ctx, pass, &[(&out_hc.fn_w, &sc.opre)], &sc.flat, rows, exact)?;
        pass.memory_barrier()?;

        k::rmsnorm(
            ctx,
            pass,
            &dsc.mainx,
            Some(&ds.main_norm),
            &dsc.mainx,
            cap_rows,
            cfg.hidden,
            cfg.rms_eps,
        )?;
        d::out_collapse(
            ctx,
            pass,
            &sc.opre,
            &out_hc.scale,
            &out_hc.base,
            &h,
            &sc.hidden,
            rows,
            cfg.hidden,
            cfg.hc_eps,
        )?;
        pass.memory_barrier()?;

        if let Some(l0) = ds.stages.first() {
            self.proj(ctx, pass, &[(&l0.kv, &dsc.kv)], &dsc.mainx, cap_rows, exact)?;
        }
        k::rmsnorm(
            ctx,
            pass,
            &sc.hidden,
            Some(&self.output_norm),
            &sc.hidden_norm,
            rows,
            cfg.hidden,
            cfg.rms_eps,
        )?;
        pass.memory_barrier()?;

        if let Some(l0) = ds.stages.first() {
            k::rmsnorm(
                ctx,
                pass,
                &dsc.kv,
                Some(&l0.kv_norm),
                &dsc.kv,
                cap_rows,
                cfg.head_dim,
                cfg.rms_eps,
            )?;
        }
        self.proj(ctx, pass, &[(&self.output, target)], &sc.hidden_norm, rows, exact)?;
        pass.memory_barrier()?;

        if !ds.stages.is_empty() {
            d::kv_store(
                ctx,
                pass,
                &dsc.kv,
                &dsc.kv16[0],
                &st.rope_plain,
                p0,
                cap_rows,
            )?;
            if !defer {
                pass.memory_barrier()?;
                d::ring_store(ctx, pass, &dsc.kv16[0], &dst.rings[0], p0, cap_rows)?;
            }
            for (s, l) in ds.stages.iter().enumerate().skip(1) {
                // Ensure prior `kv_store` (or `ring_store`) finishes before
                // reusing `dsc.kv`.
                pass.memory_barrier()?;
                self.proj(ctx, pass, &[(&l.kv, &dsc.kv)], &dsc.mainx, cap_rows, exact)?;
                pass.memory_barrier()?;
                k::rmsnorm(
                    ctx,
                    pass,
                    &dsc.kv,
                    Some(&l.kv_norm),
                    &dsc.kv,
                    cap_rows,
                    cfg.head_dim,
                    cfg.rms_eps,
                )?;
                pass.memory_barrier()?;
                d::kv_store(
                    ctx,
                    pass,
                    &dsc.kv,
                    &dsc.kv16[s],
                    &st.rope_plain,
                    p0,
                    cap_rows,
                )?;
                if !defer {
                    pass.memory_barrier()?;
                    d::ring_store(
                        ctx,
                        pass,
                        &dsc.kv16[s],
                        &dst.rings[s],
                        p0,
                        cap_rows,
                    )?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_seeds(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        st: &Ds4GraphState,
        sc: &Ds4GraphScratch,
        p0: usize,
        rows: usize,
        defer: bool,
    ) -> Result<()> {
        let (Some(ds), Some(dsc), Some(dst)) = (&self.dspark, &sc.ds, &st.ds) else {
            return Ok(());
        };
        let cfg = &self.cfg;
        let exact = sc.verify_rows;
        self.proj(ctx, pass, &[(&ds.main_proj, &dsc.mainx)], &dsc.feat, rows, exact)?;
        pass.memory_barrier()?;
        k::rmsnorm(
            ctx,
            pass,
            &dsc.mainx,
            Some(&ds.main_norm),
            &dsc.mainx,
            rows,
            cfg.hidden,
            cfg.rms_eps,
        )?;
        pass.memory_barrier()?;
        for (s, l) in ds.stages.iter().enumerate() {
            self.proj(ctx, pass, &[(&l.kv, &dsc.kv)], &dsc.mainx, rows, exact)?;
            pass.memory_barrier()?;
            k::rmsnorm(
                ctx,
                pass,
                &dsc.kv,
                Some(&l.kv_norm),
                &dsc.kv,
                rows,
                cfg.head_dim,
                cfg.rms_eps,
            )?;
            pass.memory_barrier()?;
            d::kv_store(ctx, pass, &dsc.kv, &dsc.kv16[s], &st.rope_plain, p0, rows)?;
            if !defer {
                pass.memory_barrier()?;
                d::ring_store(ctx, pass, &dsc.kv16[s], &dst.rings[s], p0, rows)?;
            }
        }
        pass.memory_barrier()
    }

    fn note_seeded(&self, st: &mut Ds4GraphState, m: usize) {
        let rows = m.min(d::WINDOW);
        let p0 = st.pos + m - rows;
        if let Some(ds) = st.ds.as_mut() {
            ds.note(p0, rows);
        }
    }

    /// Proposes up to `limit` DSpark draft tokens following `t` from the
    /// seeded support rows (matching `Ds4Model::propose`). Waits for the GPU.
    #[allow(dead_code)]
    pub(crate) fn propose(
        &self,
        ctx: &MetalContext,
        st: &Ds4GraphState,
        sc: &Ds4GraphScratch,
        core: &UnifiedScratch,
        t: u32,
        limit: usize,
    ) -> Result<Vec<u32>> {
        let (Some(ds), Some(dsc), Some(dst)) = (&self.dspark, &sc.ds, &st.ds) else {
            return Ok(Vec::new());
        };
        if limit == 0 || st.pos == 0 || dst.end != Some(st.pos) {
            return Ok(Vec::new());
        }
        let cfg = &self.cfg;
        let n = ds.block;
        let pos0 = st.pos;
        ensure!(pos0 + n <= st.capacity, "drafting past the state's capacity");
        let mut emb_stack = [ds.noise; EXACT_ROWS];
        let mut emb_heap;
        let emb: &mut [u32] = if n <= emb_stack.len() {
            &mut emb_stack[..n]
        } else {
            emb_heap = vec![ds.noise; n];
            &mut emb_heap
        };
        emb[0] = t;
        write_words(&dsc.emb_tok, emb)?;
        write_words(&dsc.toks, &[t])?;
        let pass = ctx.begin_concurrent()?;
        pass.set_short();
        d::embed(ctx, &pass, &self.embed, &dsc.emb_tok, &sc.h, n)?;
        pass.memory_barrier()?;
        for (s, l) in ds.stages.iter().enumerate() {
            let prev = (s > 0).then_some(&sc.ffn_out);
            self.hc_pre(ctx, &pass, sc, &l.hc[0], &l.attn_norm, n, prev)?;
            self.draft_attention(
                ctx,
                &pass,
                sc,
                l,
                &dst.rings[s],
                &st.rope_plain,
                pos0,
                n,
                dst.lo,
            )?;
            self.hc_pre(ctx, &pass, sc, &l.hc[1], &l.ffn_norm, n, Some(&sc.attn_out))?;
            self.ffn(ctx, &pass, sc, l, &dsc.emb_tok, n)?;
        }
        k::hc_post(ctx, &pass, &sc.h, &sc.ffn_out, &sc.split, &sc.h, n, cfg.hidden)?;
        pass.memory_barrier()?;
        let exact = sc.verify_rows;
        k::rmsnorm(ctx, &pass, &sc.h, None, &sc.flat, n, cfg.hc_dim(), cfg.rms_eps)?;
        pass.memory_barrier()?;
        self.proj(ctx, &pass, &[(&ds.hc_head.fn_w, &sc.opre)], &sc.flat, n, exact)?;
        pass.memory_barrier()?;
        d::out_collapse(
            ctx,
            &pass,
            &sc.opre,
            &ds.hc_head.scale,
            &ds.hc_head.base,
            &sc.h,
            &sc.hidden,
            n,
            cfg.hidden,
            cfg.hc_eps,
        )?;
        pass.memory_barrier()?;
        k::rmsnorm(
            ctx,
            &pass,
            &sc.hidden,
            Some(&ds.norm),
            &sc.hidden_norm,
            n,
            cfg.hidden,
            cfg.rms_eps,
        )?;
        pass.memory_barrier()?;
        self.proj(
            ctx,
            &pass,
            &[(&self.output, &core.batch_logits)],
            &sc.hidden_norm,
            n,
            exact,
        )?;
        pass.memory_barrier()?;
        let rank = ds.w1.cols;
        let state = dsc.fvec.view(cfg.hidden, &[rank])?;
        let greedy = SamplingParams::greedy();
        for i in 0..n {
            let hid = sc.hidden.view(i * cfg.hidden, &[cfg.hidden])?;
            d::markov_prep(
                ctx, &pass, &ds.w1, &dsc.toks, i, &hid, &dsc.fvec, cfg.hidden,
            )?;
            pass.memory_barrier()?;
            let conf = dsc.conf.view(i, &[1])?;
            k::gemv(ctx, &pass, &ds.conf, &dsc.fvec, &conf, 1)?;
            crate::lora::apply_lora_qweight_sets(
                ctx,
                &pass,
                &[(&ds.conf, &conf)],
                &dsc.fvec,
                1,
            )?;
            k::gemv(ctx, &pass, &ds.w2, &state, &dsc.mscore, 1)?;
            crate::lora::apply_lora_qweight_sets(
                ctx,
                &pass,
                &[(&ds.w2, &dsc.mscore)],
                &state,
                1,
            )?;
            pass.memory_barrier()?;
            let logits = core.batch_logits.view(i * cfg.vocab, &[cfg.vocab])?;
            k::add(ctx, &pass, &logits, &dsc.mscore, &dsc.scores, cfg.vocab)?;
            pass.memory_barrier()?;
            let out = dsc.toks.view(i + 1, &[1])?;
            sample_f32(ctx, &pass, &dsc.scores, &core.sampler, &greedy, 0, &out)?;
            if i + 1 < n {
                pass.memory_barrier()?;
            }
        }
        pass.commit_wait()?;
        let toks = dsc.toks.to_u32()?;
        let conf = dsc.conf.to_f32()?;
        Ok((0..n.min(limit))
            .take_while(|&i| 1.0 / (1.0 + (-conf[i]).exp()) >= ds.threshold)
            .map(|i| toks[i + 1])
            .collect())
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_attention(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Ds4GraphScratch,
        l: &LayerW,
        ring: &Tensor,
        table: &Tensor,
        pos0: usize,
        n: usize,
        lo: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let exact = sc.verify_rows;
        self.proj(ctx, pass, &[(&l.q_a, &sc.qr), (&l.kv, &sc.kv)], &sc.xn, n, exact)?;
        pass.memory_barrier()?;
        k::rmsnorm(
            ctx,
            pass,
            &sc.qr,
            Some(&l.q_a_norm),
            &sc.qr,
            n,
            cfg.q_lora,
            cfg.rms_eps,
        )?;
        k::rmsnorm(
            ctx,
            pass,
            &sc.kv,
            Some(&l.kv_norm),
            &sc.kv,
            n,
            cfg.head_dim,
            cfg.rms_eps,
        )?;
        pass.memory_barrier()?;
        self.proj(ctx, pass, &[(&l.q_b, &sc.q)], &sc.qr, n, exact)?;
        d::kv_store(ctx, pass, &sc.kv, &sc.kv_run, table, pos0, n)?;
        pass.memory_barrier()?;
        let raw = RawWindow { at: Some(pos0 + n - 1), window: d::WINDOW + n, lo };
        let fuse = d::PromptFuse { table, t0: pos0, eps: cfg.rms_eps };
        d::attend_fused_raw(
            ctx,
            pass,
            &sc.q,
            &sc.kv_run,
            ring,
            CompRows::None,
            &l.sinks,
            &sc.heads,
            n,
            cfg.n_head,
            pos0,
            raw,
            fuse,
        )?;
        pass.memory_barrier()?;
        self.grouped_out(ctx, pass, sc, l, n, false)
    }

    /// `y_s = w_s x` for `m` rows: exact `GemvMode::R2` chunks up to
    /// `exact_rows`, matrix units beyond.
    fn proj(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        m: usize,
        exact_rows: usize,
    ) -> Result<()> {
        self.proj_b(ctx, pass, sets, x, None, m, exact_rows)
    }

    /// [`Self::proj`]; a prompt run takes bfloat operand `xb` when `w` is
    /// accepted by [`k::gemm_bx_with_takes`].
    #[allow(clippy::too_many_arguments)]
    fn proj_b(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        xb: Option<&Tensor>,
        m: usize,
        exact_rows: usize,
    ) -> Result<()> {
        if m > exact_rows {
            for &(w, y) in sets {
                match xb {
                    Some(xb) if k::gemm_bx_with_takes(w) => {
                        k::gemm_bx(ctx, pass, w, xb, y, m)?
                    }
                    _ => k::gemm(ctx, pass, w, x, y, m)?,
                }
            }
            return crate::lora::apply_lora_qweight_sets(ctx, pass, sets, x, m);
        }
        // Keep the two-weight-row Q8_0 kernel for 1024-wide q_b in every
        // chunk, including the final partial one. Never mix MLX and non-MLX
        // weights in a single dispatch call.
        if sets.iter().any(|(w, _)| w.mlx.is_some()) {
            for &(w, y) in sets {
                GemvMode::R2.sets_chunked(ctx, pass, &[(w, y)], x, m)?;
            }
            return crate::lora::apply_lora_qweight_sets(ctx, pass, sets, x, m);
        }
        GemvMode::R2.sets_chunked(ctx, pass, sets, x, m)?;
        crate::lora::apply_lora_qweight_sets(ctx, pass, sets, x, m)
    }

    /// Fused HC post (of the preceding sublayer when `post` is `Some`) +
    /// control projection partial sums, then Sinkhorn split and RMSNorm into
    /// `sc.xn`.
    #[allow(clippy::too_many_arguments)]
    fn hc_pre(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Ds4GraphScratch,
        hc: &HcW,
        norm: &Tensor,
        m: usize,
        post: Option<&Tensor>,
    ) -> Result<()> {
        self.hc_pre_capture(ctx, pass, sc, hc, norm, m, post, None)
    }

    /// [`Self::hc_pre`], capturing DSpark's target features (`(slot, row0,
    /// rows)`) once the previous sublayer's post has been applied.
    #[allow(clippy::too_many_arguments)]
    fn hc_pre_capture(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Ds4GraphScratch,
        hc: &HcW,
        norm: &Tensor,
        m: usize,
        post: Option<&Tensor>,
        capture: Option<(usize, usize, usize)>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let post = post.map(|block| (block, &sc.split));
        k::hc_post_mix(
            ctx,
            pass,
            &sc.h,
            post,
            &hc.fn_w,
            &sc.hc_partial,
            m,
            cfg.hidden,
        )?;
        pass.memory_barrier()?;
        if let Some((slot, row0, rows)) = capture {
            self.capture(ctx, pass, sc, slot, row0, rows)?;
        }
        k::hc_pre2(
            ctx,
            pass,
            &sc.hc_partial,
            &hc.scale,
            &hc.base,
            &sc.h,
            norm,
            &sc.split,
            &sc.xn,
            m,
            cfg.hidden,
            cfg.sinkhorn_iters,
            cfg.hc_eps,
            cfg.rms_eps,
        )?;
        pass.memory_barrier()
    }

    /// [`Self::proj_b`], routing dense F32-I/O prompt runs (`Q8_0`, `Q4_K`,
    /// `Q5_K`, `Q6_K`) through [`ProjectionRows::project_large_with_scratch`]
    /// onto 2x INT8 NAX while reusing `scratch` and keeping `F16` / non-INT8
    /// / small-`m` fallbacks intact.
    #[allow(clippy::too_many_arguments)]
    fn proj_b_scratch(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        scratch: &Tensor,
        m: usize,
        exact_rows: usize,
    ) -> Result<()> {
        if sets.is_empty() {
            return Ok(());
        }
        if m <= exact_rows {
            return self.proj_b(ctx, pass, sets, x, None, m, exact_rows);
        }
        ProjectionRows { len: m, gemv_limit: exact_rows }.project_large_with_scratch(
            ctx,
            pass,
            scratch,
            x,
            sets,
            Bf16FallbackPolicy::AlwaysGemmBxWith,
            |rest, xb| self.proj_b(ctx, pass, rest, x, xb, m, exact_rows),
        )
    }

    /// Converts `m * width` F32 values in `x` to BF16 in `xb` for prompt runs.
    #[allow(clippy::too_many_arguments, dead_code)]
    fn bf16_copy<'a>(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        x: &Tensor,
        xb: &'a Tensor,
        m: usize,
        width: usize,
        exact_rows: usize,
    ) -> Result<Option<&'a Tensor>> {
        if m <= exact_rows {
            return Ok(None);
        }
        k::to_bf16(ctx, pass, x, xb, m * width)?;
        pass.memory_barrier()?;
        Ok(Some(xb))
    }

    /// V4.1 single-pass mHC pre-collapse + control projection + Sinkhorn split:
    /// fuses `rmsnorm(H) @ hc.fn_w^T` for F32 weights (split-K decode into
    /// `sc.hc_partial`, NAX 16-row prefill directly into `sc.hc_mix`), then
    /// collapses `H` with `pre_prev` (or copy 0 when `!use_pre`) + `norm` ->
    /// `sc.xn`, writes `sc.split`, and updates `sc.pre_prev` with the new `pre`.
    #[allow(clippy::too_many_arguments)]
    fn hc41_pre(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Ds4GraphScratch,
        hc: &HcW,
        norm: &Tensor,
        m: usize,
        use_pre: bool,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let hc_dim = cfg.hc_dim();
        let hc_mix = cfg.hc_mix();
        let exact = sc.verify_rows;
        let fused_f32 = hc.fn_w.ty == GgmlType::F32
            && hc.fn_w.mlx.is_none()
            && cfg.n_hc == 4
            && hc_mix == 24
            && hc_dim.is_multiple_of(64);
        let (mix_src, splits) = if fused_f32 && m <= exact {
            d::hc41_pre_mix_f32(
                ctx,
                pass,
                &sc.h,
                &hc.fn_w,
                &sc.hc_partial,
                m,
                hc_dim,
                d::HC41_PRE_MIX_SPLITS,
            )?;
            pass.memory_barrier()?;
            (&sc.hc_partial, d::HC41_PRE_MIX_SPLITS)
        } else if fused_f32 && m > exact && ctx.matrix_units() {
            d::hc41_pre_mix_f32_mu(
                ctx,
                pass,
                &sc.h,
                &hc.fn_w,
                &sc.hc_mix,
                m,
                hc_dim,
                cfg.rms_eps,
            )?;
            pass.memory_barrier()?;
            (&sc.hc_mix, 0)
        } else {
            for (off, cm) in row_chunks(m, V41_SCORE_CHUNK) {
                let h_v = sc.h.view(off * hc_dim, &[cm * hc_dim])?;
                let flat_v = sc.flat.view(0, &[cm * hc_dim])?;
                let mix_v = sc.hc_mix.view(off * hc_mix, &[cm * hc_mix])?;
                k::rmsnorm(ctx, pass, &h_v, None, &flat_v, cm, hc_dim, cfg.rms_eps)?;
                pass.memory_barrier()?;
                self.proj(ctx, pass, &[(&hc.fn_w, &mix_v)], &flat_v, cm, exact)?;
                pass.memory_barrier()?;
            }
            (&sc.hc_mix, 0)
        };
        d::hc41_split_collapse_norm_with_splits(
            ctx,
            pass,
            mix_src,
            &hc.scale,
            &hc.base,
            &sc.h,
            &sc.pre_prev,
            norm,
            &sc.split,
            &sc.xn,
            m,
            cfg.hidden,
            cfg.sinkhorn_iters,
            cfg.hc_eps,
            cfg.rms_eps,
            use_pre,
            true,
            splits,
        )?;
        pass.memory_barrier()
    }

    /// DeepSeek V4.1 attention sublayer from `sc.xn` to `sc.attn_out`.
    #[allow(clippy::too_many_arguments)]
    fn attention_v41(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layout: &ExecLayout<'_>,
        sc: &Ds4GraphScratch,
        l: &LayerW,
        il: usize,
        defer: bool,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let m = layout.total_len;
        let b = if defer { sc.verify[il].bufs() } else { sc.shared_bufs() };
        let ratio = cfg.ratio(il);
        let yarn = ratio != 0;
        let exact = sc.verify_rows;

        // Level 1: projections of xn.
        let mut sets = vec![(&l.q_a, &sc.qr), (&l.kv, &sc.kv)];
        if let Some(cv) = &l.comp_v41 {
            sets.push((&cv.kv, b.ckv));
            if let Some(g) = &cv.gate {
                sets.push((g, b.csc));
            }
        }
        if let Some(iv) = &l.indexer_v41 {
            sets.push((&iv.proj, &sc.iw));
        }
        self.proj_b_scratch(ctx, pass, &sets, &sc.xn, &sc.xb, m, exact)?;
        pass.memory_barrier()?;

        // Level 2: norms + V4.1 shared compressor & indexer K update on kv_src.
        k::rmsnorm(
            ctx,
            pass,
            &sc.qr,
            Some(&l.q_a_norm),
            &sc.qr,
            m,
            cfg.q_lora,
            cfg.rms_eps,
        )?;
        k::rmsnorm(
            ctx,
            pass,
            &sc.kv,
            Some(&l.kv_norm),
            &sc.kv,
            m,
            cfg.head_dim,
            cfg.rms_eps,
        )?;
        if let Some(cv) = &l.comp_v41 {
            for erun in &layout.runs {
                let run = erun.to_rows_run();
                let st = run.state;
                let ls = &st.layers[il];
                let cs = ls.comp.as_ref().expect("v41 kv_src comp state");
                let is = ls.index.as_ref().expect("v41 kv_src index state");
                let ckv_v = run.packed(b.ckv, cfg.head_dim)?;
                let (b0, n_blocks) = if ratio == 2 {
                    let csc_v = run.packed(b.csc, cfg.head_dim)?;
                    d::comp_pool_r2(
                        ctx,
                        pass,
                        ckv_v.as_ref(),
                        csc_v.as_ref(),
                        &cs.ring_kv,
                        &cs.ring_sc,
                        &cv.norm,
                        &sc.comp_latent,
                        st.pos,
                        run.len,
                        cfg.rms_eps,
                    )?
                } else {
                    k::rmsnorm(
                        ctx,
                        pass,
                        ckv_v.as_ref(),
                        Some(&cv.norm),
                        &sc.comp_latent,
                        run.len,
                        cfg.head_dim,
                        cfg.rms_eps,
                    )?;
                    (st.pos, run.len)
                };
                if n_blocks > 0 {
                    pass.memory_barrier()?;
                    self.proj_b_scratch(
                        ctx,
                        pass,
                        &[(&cv.idx_k, &sc.ik_buf)],
                        &sc.comp_latent,
                        &sc.xb,
                        n_blocks,
                        exact,
                    )?;
                    pass.memory_barrier()?;
                    k::rmsnorm(
                        ctx,
                        pass,
                        &sc.ik_buf,
                        Some(&cv.idx_k_norm),
                        &sc.ik_buf,
                        n_blocks,
                        cfg.indexer_dim,
                        cfg.rms_eps,
                    )?;
                    pass.memory_barrier()?;
                    d::rope_store_f16(
                        ctx,
                        pass,
                        &sc.comp_latent,
                        &sc.ik_buf,
                        &st.rope_yarn,
                        &cs.cache,
                        &is.cache,
                        b0,
                        n_blocks,
                        ratio,
                        0,
                    )?;
                }
                if !defer && ratio > 1 {
                    pass.memory_barrier()?;
                    let csc_v = run.packed(b.csc, cfg.head_dim)?;
                    let cg = CompressorGpu {
                        ape: &cv.norm, // unused by comp_ring
                        norm: &cv.norm,
                        ring_kv: &cs.ring_kv,
                        ring_sc: &cs.ring_sc,
                        dim: cfg.head_dim,
                        ratio,
                        indexer: false,
                    };
                    d::comp_ring(
                        ctx,
                        pass,
                        &cg,
                        ckv_v.as_ref(),
                        csc_v.as_ref(),
                        st.pos,
                        run.len,
                    )?;
                }
            }
        }
        pass.memory_barrier()?;

        // Level 3: Q_B, Indexer Q_B (on topk_src when sparse), and raw KV store.
        let run_selected = |erun: &ExecRun<'_>| {
            ratio != 0 && (erun.state.pos + erun.len) / ratio > TOP_K
        };
        let run_indexer =
            l.indexer_v41.is_some() && layout.runs.iter().any(run_selected);
        let mut q_sets = vec![(&l.q_b, &sc.q)];
        if let (true, Some(iv)) = (run_indexer, &l.indexer_v41) {
            q_sets.push((&iv.q_b, &sc.iq));
        }
        self.proj_b_scratch(ctx, pass, &q_sets, &sc.qr, &sc.qrb, m, exact)?;
        for erun in &layout.runs {
            let run = erun.to_rows_run();
            let st = run.state;
            let table = if yarn { &st.rope_yarn } else { &st.rope_plain };
            d::kv_store_v41(
                ctx,
                pass,
                run.packed(&sc.kv, cfg.head_dim)?.as_ref(),
                run.packed(b.kv_run, cfg.head_dim)?.as_ref(),
                table,
                st.pos,
                run.len,
            )?;
        }
        pass.memory_barrier()?;

        // Level 4: Indexer scoring, candidate block selection/masking, and top-k
        // (only on topk_src layers; consumers reuse sc.isel / sc.icount).
        if run_indexer {
            let kv_src = cfg.kv_source(il).expect("v41 topk_src must have kv_src");
            let iq_width = cfg.indexer_heads * cfg.indexer_dim;
            let scale = 1.0 / ((cfg.indexer_dim * cfg.indexer_heads) as f32).sqrt();
            let cand_limit = cfg.cand_topk_blocks * cfg.cand_block_size;
            let pick_cand = cfg.cand_source_layer == Some(il);
            let use_cand = cfg.cand_source_layer.is_some_and(|cs| il > cs);

            for erun in layout.runs.iter().filter(|r| run_selected(r)) {
                let run = erun.to_rows_run();
                d::head_norm_rope(
                    ctx,
                    pass,
                    run.packed(&sc.iq, iq_width)?.as_ref(),
                    &run.state.rope_yarn,
                    run.state.pos,
                    run.len,
                    cfg.indexer_heads,
                    cfg.indexer_dim,
                    cfg.n_rot,
                    cfg.rms_eps,
                    d::HeadOp::Rope,
                )?;
            }
            pass.memory_barrier()?;

            for erun in layout.runs.iter().filter(|r| run_selected(r)) {
                let run = erun.to_rows_run();
                let st = run.state;
                let pos0 = st.pos;
                let rm = run.len;
                let index = st.layers[kv_src].index.as_ref().expect("v41 index cache");
                let run_iq = run.packed(&sc.iq, iq_width)?;
                let run_iw = run.packed(&sc.iw, cfg.indexer_heads)?;
                let run_isel = run.packed(&sc.isel, TOP_K)?;
                let run_icount = run.packed(&sc.icount, 1)?;
                let max_vis = (pos0 + rm) / ratio;
                let cand_active = cand_limit > 0 && max_vis > cand_limit;

                for (c0, cm) in row_chunks(rm, V41_SCORE_CHUNK) {
                    let iq_c = run_iq.view(c0 * iq_width, &[cm * iq_width])?;
                    let iw_c = run_iw
                        .view(c0 * cfg.indexer_heads, &[cm * cfg.indexer_heads])?;
                    let sc_c = st.scores.view(0, &[cm * st.score_cap])?;
                    let sel_c = run_isel.view(c0 * TOP_K, &[cm * TOP_K])?;
                    let cnt_c = run_icount.view(c0, &[cm])?;

                    d::indexer_scores_ratio(
                        ctx,
                        pass,
                        &iq_c,
                        &iw_c,
                        &index.cache,
                        &sc_c,
                        cm,
                        cfg.indexer_heads,
                        st.score_cap,
                        pos0 + c0,
                        scale,
                        ratio,
                    )?;
                    pass.memory_barrier()?;

                    if cand_active && pick_cand {
                        let bscores = st.bscores.as_ref().expect("v41 bscores");
                        let blk_cap = st.score_cap.div_ceil(cfg.cand_block_size);
                        let bs_c = bscores.view(0, &[cm * blk_cap])?;
                        let csel_c =
                            run.packed(&sc.cand_sel, cfg.cand_topk_blocks)?.view(
                                c0 * cfg.cand_topk_blocks,
                                &[cm * cfg.cand_topk_blocks],
                            )?;
                        let ccnt_c = run.packed(&sc.cand_count, 1)?.view(c0, &[cm])?;
                        d::cand_block_max(
                            ctx,
                            pass,
                            &sc_c,
                            &bs_c,
                            cm,
                            st.score_cap,
                            blk_cap,
                            pos0 + c0,
                            ratio,
                            cfg.cand_block_size,
                        )?;
                        pass.memory_barrier()?;
                        d::topk_ratio(
                            ctx,
                            pass,
                            &bs_c,
                            &csel_c,
                            &ccnt_c,
                            cm,
                            blk_cap,
                            pos0 + c0,
                            cfg.cand_topk_blocks,
                            ratio,
                            cfg.cand_block_size,
                        )?;
                        pass.memory_barrier()?;
                    } else if cand_active && use_cand {
                        let csel_c =
                            run.packed(&sc.cand_sel, cfg.cand_topk_blocks)?.view(
                                c0 * cfg.cand_topk_blocks,
                                &[cm * cfg.cand_topk_blocks],
                            )?;
                        let ccnt_c = run.packed(&sc.cand_count, 1)?.view(c0, &[cm])?;
                        d::cand_mask(
                            ctx,
                            pass,
                            &sc_c,
                            &csel_c,
                            &ccnt_c,
                            cm,
                            st.score_cap,
                            cfg.cand_topk_blocks,
                            pos0 + c0,
                            ratio,
                            cfg.cand_block_size,
                        )?;
                        pass.memory_barrier()?;
                    }

                    d::topk_ratio(
                        ctx,
                        pass,
                        &sc_c,
                        &sel_c,
                        &cnt_c,
                        cm,
                        st.score_cap,
                        pos0 + c0,
                        TOP_K,
                        ratio,
                        1,
                    )?;
                    pass.memory_barrier()?;
                }
            }
        }

        // Level 5: Sink attention (Q RoPE only, no per-head Q RMSNorm).
        let matrix =
            m > exact && cfg.n_head.is_multiple_of(16) && l.out_a.mlx.is_none();
        for erun in &layout.runs {
            let run = erun.to_rows_run();
            let st = run.state;
            let ls = &st.layers[il];
            let pos0 = st.pos;
            let rm = run.len;
            let sel;
            let count;
            let rows = if let Some(ks) = cfg.kv_source(il) {
                let comp_cache =
                    &st.layers[ks].comp.as_ref().expect("v41 comp cache").cache;
                if run_selected(erun) {
                    sel = run.packed(&sc.isel, TOP_K)?;
                    count = run.packed(&sc.icount, 1)?;
                    CompRows::Selected {
                        cache: comp_cache,
                        sel: &sel,
                        count: &count,
                        k: TOP_K,
                    }
                } else {
                    CompRows::All { cache: comp_cache, ratio }
                }
            } else {
                CompRows::None
            };
            let table = if yarn { &st.rope_yarn } else { &st.rope_plain };
            let fuse = d::PromptFuse { table, t0: pos0, eps: cfg.rms_eps };
            let out = if matrix { &sc.headsb } else { &sc.heads };
            d::attend_fused_with_qnorm(
                ctx,
                pass,
                run.packed(&sc.q, cfg.q_dim())?.as_ref(),
                run.packed(b.kv_run, cfg.head_dim)?.as_ref(),
                &ls.ring,
                rows,
                &l.sinks,
                run.packed(out, cfg.q_dim())?.as_ref(),
                rm,
                cfg.n_head,
                pos0,
                fuse,
                matrix,
                false,
            )?;
        }
        pass.memory_barrier()?;

        if !defer {
            for erun in &layout.runs {
                let run = erun.to_rows_run();
                d::ring_store(
                    ctx,
                    pass,
                    run.packed(b.kv_run, cfg.head_dim)?.as_ref(),
                    &run.state.layers[il].ring,
                    run.state.pos,
                    run.len,
                )?;
            }
        }
        self.grouped_out(ctx, pass, sc, l, m, matrix)
    }

    /// MLA attention sublayer from `sc.xn` to `sc.attn_out`.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layout: &ExecLayout<'_>,
        sc: &Ds4GraphScratch,
        l: &LayerW,
        il: usize,
        defer: bool,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let m = layout.total_len;
        let b = if defer { sc.verify[il].bufs() } else { sc.shared_bufs() };
        let yarn = cfg.ratio(il) != 0;
        let exact = sc.verify_rows;

        // Level 1: projections of xn.
        let mut sets = vec![(&l.q_a, &sc.qr), (&l.kv, &sc.kv)];
        match (&l.comp, &l.indexer) {
            (Some(c), Some(ix)) => {
                sets.push((&c.kv, b.ckv));
                sets.push((&c.gate, b.csc));
                sets.push((&ix.comp.kv, b.ikv));
                sets.push((&ix.comp.gate, b.isc));
            }
            (Some(c), None) => {
                sets.push((&c.kv, b.ckv));
                sets.push((&c.gate, b.csc));
            }
            _ => {}
        }
        if let Some(ix) = &l.indexer {
            sets.push((&ix.proj, &sc.iw));
        }
        self.proj_b_scratch(ctx, pass, &sets, &sc.xn, &sc.xb, m, exact)?;
        pass.memory_barrier()?;

        // Level 2: norms and compressor pools.
        k::rmsnorm(
            ctx,
            pass,
            &sc.qr,
            Some(&l.q_a_norm),
            &sc.qr,
            m,
            cfg.q_lora,
            cfg.rms_eps,
        )?;
        k::rmsnorm(
            ctx,
            pass,
            &sc.kv,
            Some(&l.kv_norm),
            &sc.kv,
            m,
            cfg.head_dim,
            cfg.rms_eps,
        )?;
        for erun in &layout.runs {
            let run = erun.to_rows_run();
            let st = run.state;
            for (cg, cache, kv, gate) in l.compressors(&st.layers[il], &b, cfg, il) {
                d::comp_pool(
                    ctx,
                    pass,
                    &cg,
                    run.packed(kv, cg.width())?.as_ref(),
                    run.packed(gate, cg.width())?.as_ref(),
                    cache,
                    &st.rope_yarn,
                    0,
                    st.pos,
                    run.len,
                    cfg.rms_eps,
                )?;
            }
        }
        pass.memory_barrier()?;

        // Level 3: queries, KV store, compressor rings.
        let mut q_sets = vec![(&l.q_b, &sc.q)];
        let selected = |erun: &ExecRun<'_>| {
            l.indexer.is_some() && (erun.state.pos + erun.len) / 4 > TOP_K
        };
        let sparse = layout.runs.iter().any(selected);
        if let (true, Some(ix)) = (sparse, &l.indexer) {
            q_sets.push((&ix.q_b, &sc.iq));
        }
        self.proj_b_scratch(ctx, pass, &q_sets, &sc.qr, &sc.qrb, m, exact)?;
        for erun in &layout.runs {
            let run = erun.to_rows_run();
            let st = run.state;
            let table = if yarn { &st.rope_yarn } else { &st.rope_plain };
            d::kv_store(
                ctx,
                pass,
                run.packed(&sc.kv, cfg.head_dim)?.as_ref(),
                run.packed(b.kv_run, cfg.head_dim)?.as_ref(),
                table,
                st.pos,
                run.len,
            )?;
            if !defer {
                for (cg, _, kv, gate) in l.compressors(&st.layers[il], &b, cfg, il) {
                    d::comp_ring(
                        ctx,
                        pass,
                        &cg,
                        run.packed(kv, cg.width())?.as_ref(),
                        run.packed(gate, cg.width())?.as_ref(),
                        st.pos,
                        run.len,
                    )?;
                }
            }
        }
        pass.memory_barrier()?;

        // Level 4: indexer queries, scoring, top-k selection, fused attention.
        let iq_width = cfg.indexer_heads * cfg.indexer_dim;
        if sparse {
            for erun in layout.runs.iter().filter(|r| selected(r)) {
                let run = erun.to_rows_run();
                d::indexer_q(
                    ctx,
                    pass,
                    run.packed(&sc.iq, iq_width)?.as_ref(),
                    &run.state.rope_yarn,
                    run.state.pos,
                    run.len,
                    cfg.indexer_heads,
                )?;
            }
            pass.memory_barrier()?;
            for erun in layout.runs.iter().filter(|r| selected(r)) {
                let run = erun.to_rows_run();
                let st = run.state;
                let pos0 = st.pos;
                let rm = run.len;
                let index = st.layers[il].index.as_ref().expect("indexer state");
                let scale = 1.0 / ((cfg.indexer_dim * cfg.indexer_heads) as f32).sqrt();
                ensure!(rm <= PREFILL_CHUNK, "indexer scores of {rm} rows");
                if rm <= exact && rm > d::ATTEND_MU_ABOVE {
                    let run_iq = run.packed(&sc.iq, iq_width)?;
                    let run_iw = run.packed(&sc.iw, cfg.indexer_heads)?;
                    for (c0, chunk) in row_chunks(rm, d::ATTEND_MU_ABOVE) {
                        let iq = run_iq.view(c0 * iq_width, &[chunk * iq_width])?;
                        let iw = run_iw.view(
                            c0 * cfg.indexer_heads,
                            &[chunk * cfg.indexer_heads],
                        )?;
                        let scores = st
                            .scores
                            .view(c0 * st.score_cap, &[chunk * st.score_cap])?;
                        d::indexer_scores(
                            ctx,
                            pass,
                            &iq,
                            &iw,
                            &index.cache,
                            &scores,
                            chunk,
                            cfg.indexer_heads,
                            st.score_cap,
                            pos0 + c0,
                            scale,
                        )?;
                    }
                } else {
                    d::indexer_scores(
                        ctx,
                        pass,
                        run.packed(&sc.iq, iq_width)?.as_ref(),
                        run.packed(&sc.iw, cfg.indexer_heads)?.as_ref(),
                        &index.cache,
                        &st.scores,
                        rm,
                        cfg.indexer_heads,
                        st.score_cap,
                        pos0,
                        scale,
                    )?;
                }
            }
            pass.memory_barrier()?;
            for erun in layout.runs.iter().filter(|r| selected(r)) {
                let run = erun.to_rows_run();
                let st = run.state;
                d::topk(
                    ctx,
                    pass,
                    &st.scores,
                    run.packed(&sc.isel, TOP_K)?.as_ref(),
                    run.packed(&sc.icount, 1)?.as_ref(),
                    run.len,
                    st.score_cap,
                    st.pos,
                    TOP_K,
                )?;
            }
            pass.memory_barrier()?;
        }

        let matrix =
            m > exact && cfg.n_head.is_multiple_of(16) && l.out_a.mlx.is_none();
        for erun in &layout.runs {
            let run = erun.to_rows_run();
            let st = run.state;
            let ls = &st.layers[il];
            let pos0 = st.pos;
            let rm = run.len;
            let sel;
            let count;
            let rows = if selected(erun) {
                sel = run.packed(&sc.isel, TOP_K)?;
                count = run.packed(&sc.icount, 1)?;
                CompRows::Selected {
                    cache: &ls.comp.as_ref().expect("compressed state").cache,
                    sel: &sel,
                    count: &count,
                    k: TOP_K,
                }
            } else if let Some(s) = &ls.comp {
                CompRows::All { cache: &s.cache, ratio: cfg.ratio(il) }
            } else {
                CompRows::None
            };
            let table = if yarn { &st.rope_yarn } else { &st.rope_plain };
            let fuse = d::PromptFuse { table, t0: pos0, eps: cfg.rms_eps };
            let out = if matrix { &sc.headsb } else { &sc.heads };
            d::attend_fused_with(
                ctx,
                pass,
                run.packed(&sc.q, cfg.q_dim())?.as_ref(),
                run.packed(b.kv_run, cfg.head_dim)?.as_ref(),
                &ls.ring,
                rows,
                &l.sinks,
                run.packed(out, cfg.q_dim())?.as_ref(),
                rm,
                cfg.n_head,
                pos0,
                fuse,
                matrix,
            )?;
        }
        pass.memory_barrier()?;

        // Overlap ring_store with grouped_out: ring_store writes only the ring
        // from kv_run while grouped_out reads only heads/headsb.
        if !defer {
            for erun in &layout.runs {
                let run = erun.to_rows_run();
                d::ring_store(
                    ctx,
                    pass,
                    run.packed(b.kv_run, cfg.head_dim)?.as_ref(),
                    &run.state.layers[il].ring,
                    run.state.pos,
                    run.len,
                )?;
            }
        }
        self.grouped_out(ctx, pass, sc, l, m, matrix)
    }

    /// Grouped output projection from `sc.heads` (or `sc.headsb` when
    /// `bf16_heads`) to `sc.attn_out`, using the separate 8-call
    /// `gemm_bx_with` loop for prefill parity with `Ds4Model`.
    fn grouped_out(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Ds4GraphScratch,
        l: &LayerW,
        m: usize,
        bf16_heads: bool,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let exact = sc.verify_rows;
        let group_in = cfg.o_group_heads() * cfg.head_dim;
        debug_assert_eq!(l.out_a.cols, group_in);
        if m > exact && l.out_a.mlx.is_none() {
            let gl = GemmLayout {
                ldx: cfg.q_dim(),
                ldy: l.out_a.rows,
                batches: 1,
                x_batch: 0,
                w_batch: 0,
                y_batch: 0,
            };
            if !bf16_heads {
                k::to_bf16(ctx, pass, &sc.heads, &sc.headsb, m * cfg.q_dim())?;
                pass.memory_barrier()?;
            }
            let (n, rb) = (cfg.o_lora, l.out_a.row_bytes);
            for g in 0..cfg.o_groups {
                let wt = l.out_a.t.view(g * n * rb, &[n * rb])?;
                let w = QWeight::new(wt, l.out_a.ty, group_in, n)?;
                let x = sc
                    .headsb
                    .view(g * group_in, &[sc.headsb.numel() - g * group_in])?;
                let y = sc.low.view(g * n, &[sc.low.numel() - g * n])?;
                k::gemm_bx_with(ctx, pass, &w, &x, &y, m, n, gl)?;
            }
        } else {
            gemv_with_chunked(
                ctx,
                pass,
                &l.out_a,
                &sc.heads,
                &sc.low,
                m,
                GemvLayout {
                    x_group: cfg.o_lora,
                    x_row_stride: cfg.q_dim(),
                    y_row_stride: l.out_a.rows,
                },
            )?;
        }
        pass.memory_barrier()?;
        self.proj_b_scratch(
            ctx,
            pass,
            &[(&l.out_b, &sc.attn_out)],
            &sc.low,
            &sc.lowb,
            m,
            exact,
        )?;
        pass.memory_barrier()
    }

    /// MoE FFN sublayer (shared + routed experts) from `sc.xn` to `sc.ffn_out`.
    #[allow(clippy::too_many_arguments)]
    fn ffn(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Ds4GraphScratch,
        l: &LayerW,
        tokens: &Tensor,
        m: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let exact = sc.verify_rows;
        let lim = cfg.swiglu_limit;
        let used = cfg.n_expert_used;
        let xh = m <= exact && l.gate.mlx.is_none() && l.gate.ty == GgmlType::Iq2Xxs;
        if xh {
            d::x_f16_iq2(ctx, pass, &sc.xn, &sc.xh, m, cfg.hidden)?;
        }
        self.proj_b_scratch(
            ctx,
            pass,
            &[(&l.router, &sc.rlogits), (&l.sh_gate, &sc.fg), (&l.sh_up, &sc.fu)],
            &sc.xn,
            &sc.xb,
            m,
            exact,
        )?;
        pass.memory_barrier()?;
        d::router(
            ctx,
            pass,
            &sc.rlogits,
            l.bias.as_ref(),
            l.hash.as_ref(),
            tokens,
            &sc.rsel,
            &sc.rw,
            m,
            cfg.n_expert,
            used,
            cfg.expert_weight_scale,
        )?;
        k::swiglu(ctx, pass, &sc.fg, &sc.fu, &sc.fmid, m * cfg.ff_expert, lim)?;
        pass.memory_barrier()?;

        let is_mxfp4_moe = l.gate.mlx.is_none()
            && l.up.mlx.is_none()
            && l.down.mlx.is_none()
            && l.gate.ty == GgmlType::Mxfp4
            && l.up.ty == GgmlType::Mxfp4
            && l.down.ty == GgmlType::Mxfp4;
        if is_mxfp4_moe {
            self.proj_b_scratch(
                ctx,
                pass,
                &[(&l.sh_down, &sc.ffn_out)],
                &sc.fmid,
                &sc.fmidb,
                m,
                exact,
            )?;
            pass.memory_barrier()?;
            for (off, chunk) in row_chunks(m, exact) {
                let xn_v = sc.xn.view(off * cfg.hidden, &[chunk * cfg.hidden])?;
                let rsel_v = sc.rsel.view(off * used, &[chunk * used])?;
                let rw_v = sc.rw.view(off * used, &[chunk * used])?;
                let out_v = sc.ffn_out.view(off * cfg.hidden, &[chunk * cfg.hidden])?;
                let g_v = sc.moe_group.g.view(0, &[chunk * used * cfg.ff_expert])?;
                let u_v = sc.moe_group.u.view(0, &[chunk * used * cfg.ff_expert])?;
                let mid_v = sc.moe_mid.view(0, &[chunk * used * cfg.ff_expert])?;
                let tmp_v = sc.moe_group.down.view(0, &[chunk * cfg.hidden])?;
                let pairs = chunk * used;
                let plan_words = crate::kernels::fp4_moe::fp4_plan_words(pairs);
                if crate::kernels::fp4_moe::is_single_pass_verify(chunk)
                    && crate::kernels::fp4_moe::fp4_single_pass_enabled()
                    && sc.moe_group.g.numel() >= plan_words
                {
                    ensure!(
                        l.up.row_bytes == l.gate.row_bytes,
                        "MXFP4 gate/up row_bytes mismatch ({} vs {})",
                        l.gate.row_bytes,
                        l.up.row_bytes
                    );
                    let plan_v = sc
                        .moe_group
                        .g
                        .view(0, &[plan_words])?
                        .reinterpret(DType::U32)?;
                    let max_tiles = crate::kernels::fp4_moe::dispatch_fp4_expert_plan(
                        ctx, pass, &rsel_v, &plan_v, pairs,
                    )?;
                    pass.memory_barrier()?;
                    crate::kernels::fp4_moe::dispatch_mxfp4_ggml_gate_up(
                        ctx,
                        pass,
                        &l.gate.t,
                        &l.up.t,
                        &plan_v,
                        &xn_v,
                        &mid_v,
                        cfg.hidden,
                        cfg.ff_expert,
                        used,
                        l.gate.row_bytes,
                        max_tiles,
                        crate::kernels::fp4_moe::Fp4GateUpAct::Swiglu,
                        lim,
                    )?;
                    pass.memory_barrier()?;
                    let pair_out_v =
                        sc.moe_group.down.view(0, &[pairs * cfg.hidden])?;
                    crate::kernels::fp4_moe::dispatch_mxfp4_ggml_down(
                        ctx,
                        pass,
                        &l.down.t,
                        &plan_v,
                        &mid_v,
                        &pair_out_v,
                        cfg.ff_expert,
                        cfg.hidden,
                        l.down.row_bytes,
                        max_tiles,
                    )?;
                    pass.memory_barrier()?;
                    inkling2::moe_sum(
                        ctx,
                        pass,
                        &pair_out_v,
                        &rsel_v,
                        &rw_v,
                        None,
                        &sc.moe_group.u.view(0, &[chunk * cfg.hidden])?,
                        chunk,
                        used,
                        cfg.hidden,
                    )?;
                    pass.memory_barrier()?;
                    k::add(
                        ctx,
                        pass,
                        &out_v,
                        &sc.moe_group.u.view(0, &[chunk * cfg.hidden])?,
                        &out_v,
                        chunk * cfg.hidden,
                    )?;
                    pass.memory_barrier()?;
                } else {
                    inkling2::moe_proj(
                        ctx,
                        pass,
                        &xn_v,
                        &l.gate,
                        &rsel_v,
                        &g_v,
                        pairs,
                        cfg.ff_expert,
                        used,
                    )?;
                    inkling2::moe_proj(
                        ctx,
                        pass,
                        &xn_v,
                        &l.up,
                        &rsel_v,
                        &u_v,
                        pairs,
                        cfg.ff_expert,
                        used,
                    )?;
                    pass.memory_barrier()?;
                    k::swiglu(
                        ctx,
                        pass,
                        &g_v,
                        &u_v,
                        &mid_v,
                        pairs * cfg.ff_expert,
                        lim,
                    )?;
                    pass.memory_barrier()?;
                    inkling2::moe_down_sum(
                        ctx, pass, &mid_v, &l.down, &rsel_v, &rw_v, None, &tmp_v,
                        chunk, used, cfg.hidden,
                    )?;
                    pass.memory_barrier()?;
                    k::add(ctx, pass, &out_v, &tmp_v, &out_v, chunk * cfg.hidden)?;
                    pass.memory_barrier()?;
                }
            }
            return Ok(());
        }

        if m > exact {
            self.proj_b_scratch(
                ctx,
                pass,
                &[(&l.sh_down, &sc.ffn_out)],
                &sc.fmid,
                &sc.fmidb,
                m,
                exact,
            )?;
            pass.memory_barrier()?;
            if l.gate.mlx.is_some() || l.up.mlx.is_some() || l.down.mlx.is_some() {
                for (off, chunk) in row_chunks(m, exact) {
                    let xn_v = sc.xn.view(off * cfg.hidden, &[chunk * cfg.hidden])?;
                    let rsel_v = sc.rsel.view(off * used, &[chunk * used])?;
                    let rw_v = sc.rw.view(off * used, &[chunk * used])?;
                    let out_v =
                        sc.ffn_out.view(off * cfg.hidden, &[chunk * cfg.hidden])?;
                    k::moe_gate_up(
                        ctx,
                        pass,
                        &l.gate,
                        &l.up,
                        cfg.ff_expert,
                        &xn_v,
                        &rsel_v,
                        &rw_v,
                        &sc.moe_mid,
                        chunk,
                        used,
                        lim,
                    )?;
                    pass.memory_barrier()?;
                    k::moe_down(
                        ctx,
                        pass,
                        &l.down,
                        cfg.hidden,
                        &sc.moe_mid,
                        &rsel_v,
                        Some(&out_v),
                        &out_v,
                        chunk,
                        used,
                    )?;
                    pass.memory_barrier()?;
                }
                return Ok(());
            }
            k::moe_grouped_tiles(
                ctx,
                pass,
                &l.gate,
                &l.up,
                &l.down,
                cfg.ff_expert,
                cfg.hidden,
                &sc.xn,
                &sc.rsel,
                &sc.rw,
                &sc.ffn_out,
                &sc.moe_group,
                m,
                used,
                cfg.n_expert,
                lim,
                MoeTiles::R64,
            )?;
            return pass.memory_barrier();
        }

        if xh {
            k::moe_gate_up_xh(
                ctx,
                pass,
                &l.gate,
                &l.up,
                cfg.ff_expert,
                &sc.xh,
                &sc.rsel,
                &sc.rw,
                &sc.moe_mid,
                m,
                used,
                lim,
            )?;
        } else {
            k::moe_gate_up(
                ctx,
                pass,
                &l.gate,
                &l.up,
                cfg.ff_expert,
                &sc.xn,
                &sc.rsel,
                &sc.rw,
                &sc.moe_mid,
                m,
                used,
                lim,
            )?;
        }
        self.proj(ctx, pass, &[(&l.sh_down, &sc.ffn_out)], &sc.fmid, m, exact)?;
        pass.memory_barrier()?;
        k::moe_down(
            ctx,
            pass,
            &l.down,
            cfg.hidden,
            &sc.moe_mid,
            &sc.rsel,
            Some(&sc.ffn_out),
            &sc.ffn_out,
            m,
            used,
        )?;
        pass.memory_barrier()
    }

    /// Output head: HC collapse, RMSNorm, and vocabulary projection of the
    /// rows selected by `logits`.
    fn head(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Ds4GraphScratch,
        m: usize,
        logits: Logits,
        out_logits: Option<&Tensor>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let exact = sc.verify_rows;
        let (first, rows) = match logits {
            Logits::None => return Ok(()),
            Logits::Last => (m - 1, 1),
            Logits::All => (0, m),
        };
        ensure!(rows <= exact, "logits of {rows} rows exceeds {exact}");
        let target = out_logits.context("missing output logits buffer")?;
        let h = sc.h.view(first * cfg.hc_dim(), &[rows * cfg.hc_dim()])?;
        if cfg.is_v41() {
            let pre = sc.pre_prev.view(first * cfg.n_hc, &[rows * cfg.n_hc])?;
            d::hc41_split_collapse_norm(
                ctx,
                pass,
                &sc.hc_mix,
                &self.output_norm,
                &self.output_norm,
                &h,
                &pre,
                &self.output_norm,
                &sc.split,
                &sc.hidden_norm,
                rows,
                cfg.hidden,
                cfg.sinkhorn_iters,
                cfg.hc_eps,
                cfg.rms_eps,
                true,
                false,
            )?;
            pass.memory_barrier()?;
            self.proj(
                ctx,
                pass,
                &[(&self.output, target)],
                &sc.hidden_norm,
                rows,
                exact,
            )?;
            return pass.memory_barrier();
        }
        let out_hc = self.out_hc.as_ref().context("missing output_hc")?;
        k::rmsnorm(ctx, pass, &h, None, &sc.flat, rows, cfg.hc_dim(), cfg.rms_eps)?;
        pass.memory_barrier()?;
        self.proj(ctx, pass, &[(&out_hc.fn_w, &sc.opre)], &sc.flat, rows, exact)?;
        pass.memory_barrier()?;
        d::out_collapse(
            ctx,
            pass,
            &sc.opre,
            &out_hc.scale,
            &out_hc.base,
            &h,
            &sc.hidden,
            rows,
            cfg.hidden,
            cfg.hc_eps,
        )?;
        pass.memory_barrier()?;
        k::rmsnorm(
            ctx,
            pass,
            &sc.hidden,
            Some(&self.output_norm),
            &sc.hidden_norm,
            rows,
            cfg.hidden,
            cfg.rms_eps,
        )?;
        pass.memory_barrier()?;
        self.proj(ctx, pass, &[(&self.output, target)], &sc.hidden_norm, rows, exact)?;
        pass.memory_barrier()
    }
}

/// One compressor's append-only F16 cache and F32 sliding rings.
struct CompState {
    cache: Tensor,
    ring_kv: Tensor,
    ring_sc: Tensor,
}

impl CompState {
    fn new(
        ctx: &MetalContext,
        dim: usize,
        ratio: usize,
        capacity: usize,
        with_ring: bool,
    ) -> Result<Self> {
        let lanes = if ratio == 4 { 2 } else { 1 };
        let ring = if with_ring { [lanes * ratio, lanes * dim] } else { [1, 1] };
        Ok(Self {
            cache: Tensor::zeros(ctx, &[(capacity / ratio + 1) * dim], DType::F16)?,
            ring_kv: Tensor::zeros(ctx, &ring, DType::F32)?,
            ring_sc: Tensor::zeros(ctx, &ring, DType::F32)?,
        })
    }
}

/// One layer's raw sliding-window ring and optional compressor/indexer states.
struct LayerState {
    ring: Tensor,
    comp: Option<CompState>,
    index: Option<CompState>,
}

/// Snapshot of the non-append-only rings (raw attention windows and compressor
/// KV/score rings) matching `deepseek4::engine::Ds4Snapshot`.
#[derive(Clone)]
pub(crate) struct Ds4GraphSnapshot {
    pos: usize,
    tensors: Vec<Tensor>,
    engram_hist: Vec<u32>,
}

impl Ds4GraphSnapshot {
    /// Sequence position recorded by this snapshot.
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    /// Total GPU bytes held by this snapshot's ring tensors.
    pub(crate) fn bytes(&self) -> usize {
        self.tensors.iter().map(Tensor::byte_len).sum()
    }

    /// Disk serialization segment layout matching [`Ds4GraphState::live_layout`].
    pub(crate) fn layout(&self) -> Result<Vec<Segment>> {
        Ok(ring_layout(self.pos, &self.tensors, &self.engram_hist))
    }
}

/// Per-session caches, RoPE tables, and position cursor for [`Ds4GraphExec`].
pub(crate) struct Ds4GraphState {
    cfg: Config,
    pub(crate) pos: usize,
    pub(crate) capacity: usize,
    max_capacity: usize,
    layers: Vec<LayerState>,
    scores: Tensor,
    bscores: Option<Tensor>,
    score_cap: usize,
    rope_plain: Tensor,
    rope_yarn: Tensor,
    engram_hist: Vec<u32>,
    ds: Option<GraphDsState>,
    spec: Option<(usize, usize, Vec<u32>)>,
    spec_k: usize,
    sched: DsparkSchedule,
}

impl Ds4GraphState {
    fn new(
        ctx: &MetalContext,
        cfg: &Config,
        capacity: usize,
        max_capacity: usize,
    ) -> Result<Self> {
        ensure!(
            capacity <= max_capacity,
            "a session of {capacity} tokens exceeds max_capacity {max_capacity}"
        );
        let is_v41 = cfg.is_v41();
        let layers = (0..cfg.n_layer)
            .map(|il| -> Result<LayerState> {
                let r = cfg.ratio(il);
                let (comp, index) = if is_v41 {
                    let is_kv = cfg.is_kv_source(il);
                    (
                        is_kv
                            .then(|| {
                                CompState::new(ctx, cfg.head_dim, r, capacity, r > 1)
                            })
                            .transpose()?,
                        is_kv
                            .then(|| {
                                CompState::new(ctx, cfg.indexer_dim, r, capacity, false)
                            })
                            .transpose()?,
                    )
                } else {
                    (
                        (r != 0)
                            .then(|| {
                                CompState::new(ctx, cfg.head_dim, r, capacity, true)
                            })
                            .transpose()?,
                        cfg.has_indexer(il)
                            .then(|| {
                                CompState::new(ctx, cfg.indexer_dim, r, capacity, true)
                            })
                            .transpose()?,
                    )
                };
                Ok(LayerState {
                    ring: Tensor::zeros(ctx, &[d::WINDOW, d::KV_DIM], DType::F16)?,
                    comp,
                    index,
                })
            })
            .collect::<Result<_>>()?;
        let (score_cap, score_rows) = if is_v41 {
            (capacity + 1, V41_SCORE_CHUNK)
        } else {
            (capacity / 4 + 1, PREFILL_CHUNK)
        };
        let bscores =
            if is_v41 && cfg.cand_source_layer.is_some() && cfg.cand_block_size > 0 {
                let blk_cap = score_cap.div_ceil(cfg.cand_block_size);
                Some(Tensor::zeros(ctx, &[V41_SCORE_CHUNK * blk_cap], DType::F32)?)
            } else {
                None
            };
        let (rope_plain, rope_yarn) = rope_tables(ctx, cfg, capacity)?;
        let hist_len =
            cfg.engram.as_ref().map_or(0, |e| e.ngram_size.saturating_sub(1));
        Ok(Self {
            cfg: cfg.clone(),
            pos: 0,
            capacity,
            max_capacity,
            layers,
            scores: Tensor::zeros(ctx, &[score_rows * score_cap], DType::F32)?,
            bscores,
            score_cap,
            rope_plain,
            rope_yarn,
            engram_hist: vec![0; hist_len],
            ds: None,
            spec: None,
            spec_k: 0,
            sched: DsparkSchedule::default(),
        })
    }

    fn rings(&self) -> Vec<&Tensor> {
        let mut out = Vec::new();
        for (il, l) in self.layers.iter().enumerate() {
            out.push(&l.ring);
            if self.cfg.is_v41() {
                if self.cfg.is_kv_source(il)
                    && self.cfg.ratio(il) > 1
                    && let Some(c) = &l.comp
                {
                    out.push(&c.ring_kv);
                    out.push(&c.ring_sc);
                }
            } else {
                for c in l.comp.iter().chain(l.index.iter()) {
                    out.push(&c.ring_kv);
                    out.push(&c.ring_sc);
                }
            }
        }
        out
    }

    fn caches_mut(&mut self) -> Vec<(&mut CompState, usize, usize)> {
        let cfg = &self.cfg;
        self.layers
            .iter_mut()
            .enumerate()
            .flat_map(|(il, l)| {
                let r = cfg.ratio(il);
                let mut v = Vec::new();
                if let Some(c) = l.comp.as_mut() {
                    v.push((c, r, cfg.head_dim));
                }
                if let Some(c) = l.index.as_mut() {
                    v.push((c, r, cfg.indexer_dim));
                }
                v
            })
            .collect()
    }

    /// Current sequence position.
    pub(crate) fn position(&self) -> usize {
        self.pos
    }

    /// Current allocated KV capacity in tokens.
    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    /// Advances the position cursor after a committed GPU pass (recording
    /// seeded DSpark support rows when active).
    pub(crate) fn advance(&mut self, n: usize) {
        if let Some(ds) = self.ds.as_mut() {
            ds.note(self.pos, n);
        }
        self.pos += n;
    }

    /// Resets the state to position 0.
    pub(crate) fn reset(&mut self) -> Result<()> {
        self.pos = 0;
        self.engram_hist.fill(0);
        self.spec = None;
        self.sched = DsparkSchedule::default();
        if let Some(ds) = self.ds.as_mut() {
            ds.invalidate();
        }
        Ok(())
    }

    /// Clamps the position cursor back to `pos`.
    pub(crate) fn truncate(&mut self, pos: usize) {
        if pos < self.pos {
            self.spec = None;
            if let Some(ds) = self.ds.as_mut() {
                ds.invalidate();
            }
        }
        self.pos = self.pos.min(pos);
    }

    /// Rewinds the position cursor to `pos` (failing if `pos > self.pos`).
    pub(crate) fn rollback(&mut self, pos: usize) -> Result<()> {
        ensure!(pos <= self.pos, "cannot rollback from {} to {pos}", self.pos);
        if pos < self.pos {
            self.spec = None;
            if let Some(ds) = self.ds.as_mut() {
                ds.invalidate();
            }
        }
        self.pos = pos;
        Ok(())
    }

    /// Grows compressed caches, score matrix, and RoPE tables (doubling up to
    /// `max_capacity`) so at least `tokens` positions fit.
    pub(crate) fn ensure_capacity(
        &mut self,
        ctx: &MetalContext,
        tokens: usize,
    ) -> Result<()> {
        if tokens <= self.capacity {
            return Ok(());
        }
        ensure!(
            tokens <= self.max_capacity,
            "session exceeds fitted capacity {}",
            self.max_capacity
        );
        let capacity =
            tokens.max(self.capacity.saturating_mul(2)).min(self.max_capacity);
        let pos = self.pos;
        for (c, r, dim) in self.caches_mut() {
            let grown = Tensor::zeros(ctx, &[(capacity / r + 1) * dim], DType::F16)?;
            host_copy(&c.cache, &grown, (pos / r) * dim * 2);
            c.cache = grown;
        }
        let (score_cap, score_rows) = if self.cfg.is_v41() {
            (capacity + 1, V41_SCORE_CHUNK)
        } else {
            (capacity / 4 + 1, PREFILL_CHUNK)
        };
        self.score_cap = score_cap;
        self.scores = Tensor::zeros(ctx, &[score_rows * self.score_cap], DType::F32)?;
        if self.cfg.is_v41()
            && self.cfg.cand_source_layer.is_some()
            && self.cfg.cand_block_size > 0
        {
            let blk_cap = self.score_cap.div_ceil(self.cfg.cand_block_size);
            self.bscores =
                Some(Tensor::zeros(ctx, &[V41_SCORE_CHUNK * blk_cap], DType::F32)?);
        }
        let (plain, yarn) = rope_tables(ctx, &self.cfg, capacity)?;
        self.rope_plain = plain;
        self.rope_yarn = yarn;
        self.capacity = capacity;
        Ok(())
    }

    /// Total live GPU bytes owned by this state.
    pub(crate) fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| {
                l.ring.byte_len()
                    + l.comp
                        .iter()
                        .chain(l.index.iter())
                        .map(|c| {
                            c.cache.byte_len()
                                + c.ring_kv.byte_len()
                                + c.ring_sc.byte_len()
                        })
                        .sum::<usize>()
            })
            .sum::<usize>()
            + self.scores.byte_len()
            + self.bscores.as_ref().map_or(0, Tensor::byte_len)
            + self.rope_plain.byte_len()
            + self.rope_yarn.byte_len()
            + self.ds.as_ref().map_or(0, GraphDsState::bytes)
    }

    /// Clones all raw and compressor rings at `self.pos`.
    pub(crate) fn snapshot(&self, ctx: &MetalContext) -> Result<Ds4GraphSnapshot> {
        let tensors = self
            .rings()
            .into_iter()
            .map(|t| clone_tensor(ctx, t))
            .collect::<Result<_>>()?;
        Ok(Ds4GraphSnapshot {
            pos: self.pos,
            tensors,
            engram_hist: self.engram_hist.clone(),
        })
    }

    /// Restores all raw and compressor rings and position from `snapshot`.
    pub(crate) fn restore(
        &mut self,
        _ctx: &MetalContext,
        snapshot: &Ds4GraphSnapshot,
    ) -> Result<()> {
        ensure!(
            snapshot.pos <= self.capacity,
            "snapshot pos {} past state capacity {}",
            snapshot.pos,
            self.capacity
        );
        let dsts = self.rings();
        ensure!(
            dsts.len() == snapshot.tensors.len(),
            "snapshot ring count {} != state {}",
            snapshot.tensors.len(),
            dsts.len()
        );
        for (dst, src) in dsts.into_iter().zip(&snapshot.tensors) {
            ensure!(
                src.byte_len() == dst.byte_len(),
                "snapshot ring len {} != expected {}",
                src.byte_len(),
                dst.byte_len()
            );
            host_copy(src, dst, src.byte_len());
        }
        self.pos = snapshot.pos;
        ensure!(
            snapshot.engram_hist.len() == self.engram_hist.len(),
            "snapshot engram_hist len {} != state {}",
            snapshot.engram_hist.len(),
            self.engram_hist.len()
        );
        self.engram_hist.copy_from_slice(&snapshot.engram_hist);
        self.spec = None;
        if let Some(ds) = self.ds.as_mut() {
            ds.invalidate();
        }
        Ok(())
    }

    /// Disk serialization layout of the live raw and compressor rings.
    pub(crate) fn live_layout(&self) -> Result<Vec<Segment>> {
        Ok(ring_layout(self.pos, self.rings(), &self.engram_hist))
    }

    /// Visits append-only compressed cache rows for disk session tier
    /// persistence.
    pub(crate) fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        ensure!(tokens <= written, "prefix tokens {tokens} exceeds written {written}");
        // The writer may have had a larger session budget. Only retained
        // rows occupy the local cache. PrefixVisitor consumes each file tail.
        ensure!(
            written <= self.cfg.context_length,
            "prefix written {written} exceeds model context {}",
            self.cfg.context_length
        );
        ensure!(
            tokens <= self.capacity,
            "prefix tokens {tokens} exceeds capacity {}",
            self.capacity
        );
        for (il, l) in self.layers.iter().enumerate() {
            let r = self.cfg.ratio(il);
            for c in l.comp.iter().chain(l.index.iter()) {
                let width = c.cache.numel() / (self.capacity / r + 1);
                visitor.rows(
                    &c.cache,
                    0,
                    tokens / r,
                    written / r - tokens / r,
                    width,
                )?;
            }
        }
        Ok(())
    }

    /// Copies the first `tokens` compressed rows from `from` into `self`.
    pub(crate) fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        ensure!(tokens <= from.pos, "prefix of {tokens} from a state at {}", from.pos);
        self.ensure_capacity(ctx, tokens)?;
        let mut from_caches: Vec<&Tensor> = Vec::new();
        for l in &from.layers {
            for c in l.comp.iter().chain(l.index.iter()) {
                from_caches.push(&c.cache);
            }
        }
        for ((c, r, dim), src) in self.caches_mut().into_iter().zip(from_caches) {
            host_copy(src, &c.cache, (tokens / r) * dim * 2);
        }
        Ok(())
    }
}

/// Per-layer deferred KV and compressor projections for verify passes.
struct VerifyBufs {
    kv_run: Tensor,
    ckv: Tensor,
    csc: Tensor,
    ikv: Tensor,
    isc: Tensor,
}

impl VerifyBufs {
    fn new(ctx: &MetalContext, cfg: &Config, verify_rows: usize) -> Result<Self> {
        let m = verify_rows;
        let f = |n: usize| Tensor::zeros(ctx, &[n], DType::F32);
        Ok(Self {
            kv_run: Tensor::zeros(ctx, &[m * cfg.head_dim], DType::F16)?,
            ckv: f(m * 2 * cfg.head_dim)?,
            csc: f(m * 2 * cfg.head_dim)?,
            ikv: f(m * 2 * cfg.indexer_dim)?,
            isc: f(m * 2 * cfg.indexer_dim)?,
        })
    }

    fn bufs(&self) -> Bufs<'_> {
        Bufs {
            kv_run: &self.kv_run,
            ckv: &self.ckv,
            csc: &self.csc,
            ikv: &self.ikv,
            isc: &self.isc,
        }
    }
}

struct Bufs<'a> {
    kv_run: &'a Tensor,
    ckv: &'a Tensor,
    csc: &'a Tensor,
    ikv: &'a Tensor,
    isc: &'a Tensor,
}

/// Reusable per-run intermediates for up to [`PREFILL_CHUNK`] prompt rows and
/// `verify_rows` exact-path verify/batch rows.
pub(crate) struct Ds4GraphScratch {
    verify_rows: usize,
    h: Tensor,
    flat: Tensor,
    hc_partial: Tensor,
    split: Tensor,
    xn: Tensor,
    attn_out: Tensor,
    ffn_out: Tensor,
    qr: Tensor,
    q: Tensor,
    kv: Tensor,
    kv_run: Tensor,
    heads: Tensor,
    low: Tensor,
    ckv: Tensor,
    csc: Tensor,
    ikv: Tensor,
    isc: Tensor,
    iq: Tensor,
    iw: Tensor,
    isel: Tensor,
    icount: Tensor,
    fg: Tensor,
    fu: Tensor,
    fmid: Tensor,
    rlogits: Tensor,
    rsel: Tensor,
    rw: Tensor,
    moe_mid: Tensor,
    moe_group: MoeGroupScratch,
    opre: Tensor,
    hidden: Tensor,
    hidden_norm: Tensor,
    pub(crate) spec_tokens: Tensor,
    draft_dists: Option<DraftDists>,
    copy_drafts: Vec<u32>,
    ds: Option<GraphDsScratch>,
    verify: Vec<VerifyBufs>,
    xb: Tensor,
    qrb: Tensor,
    headsb: Tensor,
    lowb: Tensor,
    fmidb: Tensor,
    xh: Tensor,
    // DeepSeek-V4.1 scratch (1-element dummies for V4).
    pre_prev: Tensor,
    hc_mix: Tensor,
    comp_latent: Tensor,
    ik_buf: Tensor,
    engram_raw: Vec<Tensor>,
    engram_rows: Tensor,
    engram_rows_b: Tensor,
    engram_kv: Tensor,
    cand_sel: Tensor,
    cand_count: Tensor,
}

impl Ds4GraphScratch {
    /// Allocates reusable scratch and the shared [`UnifiedScratch`] core sized
    /// for `exec`.
    fn new(ctx: &MetalContext, exec: &Ds4GraphExec) -> Result<(Self, UnifiedScratch)> {
        let separate = separate_gate_up(exec.layers.iter().map(|l| l.gate.ty));
        let (mut sc, core) = Self::new_with_verify(
            ctx,
            &exec.cfg,
            separate,
            exec.verify_max_rows,
            exec.max_batch_rows(),
            exec.dspark.is_some(),
            exec.engram.as_ref(),
        )?;
        if let Some(ds) = &exec.dspark {
            sc.ds = Some(ds.new_scratch(ctx, &exec.cfg)?);
        }
        Ok((sc, core))
    }

    fn new_with_verify(
        ctx: &MetalContext,
        cfg: &Config,
        separate: bool,
        verify_rows: usize,
        max_batch: usize,
        with_draft_dists: bool,
        engram: Option<&EngramTable>,
    ) -> Result<(Self, UnifiedScratch)> {
        ensure!(
            (EXACT_ROWS..=WIDE_VERIFY_ROWS).contains(&verify_rows),
            "verify scratch of {verify_rows} rows out of {EXACT_ROWS}..={WIDE_VERIFY_ROWS}"
        );
        let is_v41 = cfg.is_v41();
        let m = if is_v41 { V41_PREFILL_CHUNK } else { PREFILL_CHUNK };
        let f = |n: usize| Tensor::zeros(ctx, &[n], DType::F32);
        let u = |n: usize| Tensor::zeros(ctx, &[n], DType::U32);
        let b = |n: usize| Tensor::zeros(ctx, &[n], DType::BF16);
        let hd = cfg.head_dim;
        let batch_tokens = u(m)?;
        let batch_logits = f(verify_rows * cfg.vocab)?;
        let logits = batch_logits.view(0, &[cfg.vocab])?;
        let batch_draws = u(verify_rows)?;
        let next_token = u(2)?;
        let sampler = SamplerScratch::new(ctx, cfg.vocab)?;
        let core = UnifiedScratch::from_parts(
            cfg.vocab,
            max_batch,
            next_token,
            logits,
            batch_tokens,
            batch_logits,
            batch_draws,
            sampler,
        );
        let (engram_raw, engram_rows, engram_rows_b, engram_kv) =
            if let (Some(eg_cfg), Some(eg_tbl)) = (&cfg.engram, engram) {
                let raw_bytes = m * eg_cfg.n_cols() * eg_tbl.row_bytes();
                let raw_bufs = (0..eg_cfg.layers.len())
                    .map(|_| Tensor::zeros(ctx, &[raw_bytes], DType::I8))
                    .collect::<Result<Vec<_>>>()?;
                let rw = eg_cfg.row_width();
                (raw_bufs, f(m * rw)?, b(m * rw)?, f(m * (cfg.n_hc + 1) * cfg.hidden)?)
            } else {
                (Vec::new(), f(1)?, b(1)?, f(1)?)
            };
        let cand_k = cfg.cand_topk_blocks.max(1);
        let scratch = Self {
            verify_rows,
            h: f(m * cfg.hc_dim())?,
            flat: f(if is_v41 { V41_SCORE_CHUNK } else { verify_rows } * cfg.hc_dim())?,
            hc_partial: f(if is_v41 {
                verify_rows * d::HC41_PRE_MIX_SPLITS * 25
            } else {
                m * k::hc_mix_groups(cfg.hidden) * 25
            })?,
            split: f(m * cfg.hc_mix())?,
            xn: f(m * cfg.hidden)?,
            attn_out: f(m * cfg.hidden)?,
            ffn_out: f(m * cfg.hidden)?,
            qr: f(m * cfg.q_lora)?,
            q: f(m * cfg.q_dim())?,
            kv: f(m * hd)?,
            kv_run: Tensor::zeros(ctx, &[m * hd], DType::F16)?,
            heads: f(m * cfg.q_dim())?,
            low: f(m * cfg.o_groups * cfg.o_lora)?,
            ckv: f(m * if is_v41 { hd } else { 2 * hd })?,
            csc: f(m * if is_v41 { hd } else { 2 * hd })?,
            ikv: f(if is_v41 { 1 } else { m * 2 * cfg.indexer_dim })?,
            isc: f(if is_v41 { 1 } else { m * 2 * cfg.indexer_dim })?,
            iq: f(m * cfg.indexer_heads * cfg.indexer_dim)?,
            iw: f(m * cfg.indexer_heads)?,
            isel: u(m * TOP_K)?,
            icount: u(m)?,
            fg: f(m * cfg.ff_expert)?,
            fu: f(m * cfg.ff_expert)?,
            fmid: f(m * cfg.ff_expert)?,
            rlogits: f(m * cfg.n_expert)?,
            rsel: u(m * cfg.n_expert_used)?,
            rw: f(m * cfg.n_expert_used)?,
            moe_mid: f(verify_rows * cfg.n_expert_used * cfg.ff_expert)?,
            moe_group: moe_group_scratch(
                ctx,
                m,
                (cfg.n_expert_used, cfg.n_expert, cfg.ff_expert, cfg.hidden),
                separate,
            )?,
            opre: f(if is_v41 { 1 } else { m * cfg.n_hc })?,
            hidden: f(m * cfg.hidden)?,
            hidden_norm: f(m * cfg.hidden)?,
            spec_tokens: u(verify_rows)?,
            draft_dists: with_draft_dists
                .then(|| DraftDists::new(ctx, verify_rows - 1))
                .transpose()?,
            copy_drafts: Vec::new(),
            ds: None,
            verify: (0..cfg.n_layer)
                .map(|_| VerifyBufs::new(ctx, cfg, verify_rows))
                .collect::<Result<_>>()?,
            xb: b(m * cfg.hidden)?,
            qrb: b(m * cfg.q_lora)?,
            headsb: b(m * cfg.q_dim())?,
            lowb: b(m * cfg.o_groups * cfg.o_lora)?,
            fmidb: b(m * cfg.ff_expert)?,
            xh: Tensor::zeros(ctx, &[verify_rows * cfg.hidden], DType::F16)?,
            pre_prev: f(if is_v41 { m * cfg.n_hc } else { 1 })?,
            hc_mix: f(if is_v41 { m * cfg.hc_mix() } else { 1 })?,
            comp_latent: f(if is_v41 { m * hd } else { 1 })?,
            ik_buf: f(if is_v41 { m * cfg.indexer_dim } else { 1 })?,
            engram_raw,
            engram_rows,
            engram_rows_b,
            engram_kv,
            cand_sel: u(if is_v41 { m * cand_k } else { 1 })?,
            cand_count: u(if is_v41 { m } else { 1 })?,
        };
        Ok((scratch, core))
    }

    fn shared_bufs(&self) -> Bufs<'_> {
        Bufs {
            kv_run: &self.kv_run,
            ckv: &self.ckv,
            csc: &self.csc,
            ikv: &self.ikv,
            isc: &self.isc,
        }
    }

    /// Maximum exact-path / verify rows sized by this scratch.
    #[allow(dead_code)]
    pub(crate) fn verify_rows(&self) -> usize {
        self.verify_rows
    }
}

/// Scratch wrapper composing [`UnifiedScratch`] for continuous batching and
/// single-step token/logit/sampler state through [`rows::DeviceGraph`].
pub(crate) struct Ds4GraphBatchScratch {
    pub(crate) core: UnifiedScratch,
    pub(crate) scratch: Ds4GraphScratch,
}

impl Ds4GraphBatchScratch {
    /// Allocates batching scratch sized for `exec` and `capacity` tokens.
    pub(crate) fn new(
        ctx: &MetalContext,
        exec: &Ds4GraphExec,
        _capacity: usize,
    ) -> Result<Self> {
        let (scratch, core) = Ds4GraphScratch::new(ctx, exec)?;
        Ok(Self { core, scratch })
    }

    /// Stages token IDs into `self.core.batch_tokens`.
    pub(crate) fn stage_tokens(&self, tokens: &[u32]) -> Result<()> {
        check_tokens(tokens, self.core.vocab)?;
        write_words(&self.core.batch_tokens, tokens)
    }

    /// The active sampler scratch.
    #[allow(dead_code)]
    pub(crate) fn sampler(&self) -> &SamplerScratch {
        &self.core.sampler
    }

    /// Returns the persistent sampler for batch slot `slot`, if allocated.
    pub(crate) fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        rows::BatchScratch::sampler_at(&self.core, slot)
    }

    /// Ensures `slots` persistent session samplers exist.
    pub(crate) fn resize_session_slots(
        &mut self,
        ctx: &MetalContext,
        slots: usize,
    ) -> Result<()> {
        self.core.resize_session_slots(ctx, slots)
    }
}

impl ScratchApi for Ds4GraphBatchScratch {
    fn next_token(&self) -> &Tensor {
        ScratchApi::next_token(&self.core)
    }

    fn logits(&self) -> &Tensor {
        ScratchApi::logits(&self.core)
    }

    fn begin_request(&self) {
        self.core.begin_request();
    }
}

impl rows::BatchScratch for Ds4GraphBatchScratch {
    fn buffers(&self) -> rows::Buffers<'_> {
        rows::BatchScratch::buffers(&self.core)
    }

    fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        rows::BatchScratch::sampler_at(&self.core, slot)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/graph_ir/deepseek4_exec.rs"]
mod tests;
