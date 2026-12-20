//! DeepSeek V4 Flash on the GPU: weights mapped read-only from the GGUF, the
//! per-session caches (each layer's raw window ring, compressed rows and
//! compressor rings), and the forward pass over a sequence of tokens or
//! one decode row per session.
//!
//! The graph is ds4's (`layer_forward_raw_swa_one`, ds4.c); `reference.rs`
//! holds the same graph on the CPU and `forward_traced` exposes each layer's
//! intermediates for a layer-by-layer comparison.

use std::path::Path;

use anyhow::{Result, ensure};

use super::config::Config;
use crate::engine::rows::{self, Layout};
use crate::gguf::Mapped;
use crate::gguf::{GgmlType, Gguf};
use crate::kernels::deepseek4::{self as d, CompRows, CompressorGpu, HeadOp};
use crate::kernels::glm53::{self as k, GemvLayout, QWeight};
use crate::kernels::projection::{gemv_with_chunked, row_chunks};
use crate::kernels::sample::DraftDists;
use crate::metal::{Buffer, ComputePass, MetalContext};
use crate::tensor::{DType, Tensor};

/// Rows a GEMV takes at once; longer runs go through it in chunks.
pub const MAX_ROWS: usize = k::GEMV_MAX_ROWS;

/// Runs of up to this many rows (decode, DSpark's verify passes of up to six
/// rows, the drafter's block of five) take the f32 GEMVs in chunks of
/// [`MAX_ROWS`]; longer runs the matrix units. Also the narrow verify ceiling
/// on `< 48 GiB` or memory-limited devices.
pub const EXACT_ROWS: usize = 8;

/// Maximum verify rows on full-resident `>= 48 GiB` devices (1 pending token
/// plus up to 15 verbatim `ContextCopy` drafts).
pub const WIDE_VERIFY_ROWS: usize = 16;

pub use crate::engine::calibration::WIDE_VERIFY_MIN_RAM;
pub(crate) use crate::engine::calibration::wide_verify_ok;

/// Exact-path / verify row ceiling for a loaded model: [`WIDE_VERIFY_ROWS`]
/// (16) on full-resident `>= 48 GiB` devices, [`EXACT_ROWS`] (8) otherwise.
pub(crate) fn verify_rows_for(wide_ok: bool) -> usize {
    if wide_ok { WIDE_VERIFY_ROWS } else { EXACT_ROWS }
}

/// Rows a forward run takes at most: 4 096 against 2 048 gives the routed
/// experts twice the rows a decoded weight serves (4500-token prefill
/// 901-920 -> 933-954 tok/s, 2026-11-15) for about 1.5 GB more scratch.
pub const PREFILL_ROWS: usize = 4096;

/// The indexer's selection width (`indexer_top_k`).
pub(super) const TOP_K: usize = 512;

pub(super) struct HcW {
    pub(super) fn_w: QWeight,
    pub(super) scale: Tensor,
    pub(super) base: Tensor,
}

/// A compressor's weights.
pub(super) struct CompW {
    pub(super) kv: QWeight,
    pub(super) gate: QWeight,
    pub(super) ape: Tensor,
    pub(super) norm: Tensor,
}

pub(super) struct IndexerW {
    pub(super) comp: CompW,
    pub(super) q_b: QWeight,
    pub(super) proj: QWeight,
}

pub(super) struct LayerW {
    pub(super) attn_norm: Tensor,
    pub(super) ffn_norm: Tensor,
    pub(super) hc: [HcW; 2],
    pub(super) q_a: QWeight,
    pub(super) q_a_norm: Tensor,
    pub(super) q_b: QWeight,
    pub(super) kv: QWeight,
    pub(super) kv_norm: Tensor,
    pub(super) sinks: Tensor,
    pub(super) out_a: QWeight,
    pub(super) out_b: QWeight,
    pub(super) comp: Option<CompW>,
    pub(super) indexer: Option<IndexerW>,
    pub(super) router: QWeight,
    pub(super) bias: Option<Tensor>,
    pub(super) hash: Option<QWeight>,
    pub(super) gate: QWeight,
    pub(super) up: QWeight,
    pub(super) down: QWeight,
    pub(super) sh_gate: QWeight,
    pub(super) sh_up: QWeight,
    pub(super) sh_down: QWeight,
}

/// The model's weights on the GPU.
pub struct Ds4Model {
    pub cfg: Config,
    pub(super) checkpoint_id: String,
    pub(super) fit: Option<crate::engine::memory::SessionFit>,
    pub gguf: Gguf,
    mapped: Option<Mapped>,
    extra_buffers: Vec<Buffer>,
    pub(super) stop_ids: Option<Vec<u32>>,
    pub(super) layers: Vec<LayerW>,
    embed: QWeight,
    output: QWeight,
    output_norm: Tensor,
    out_hc: HcW,
    /// The DSpark drafter, when loaded (`load_dspark`).
    pub(crate) dspark: Option<dspark::Dspark>,
    /// Maximum rows a single verify pass and `Scratch` support on the exact
    /// f32 GEMV/attention path ([`EXACT_ROWS`] = 8 by default, widened to
    /// [`WIDE_VERIFY_ROWS`] = 16 on full-resident `>= 48 GiB` devices with
    /// DSpark loaded).
    pub(crate) verify_max_rows: usize,
}

#[path = "dspark.rs"]
pub(crate) mod dspark;

/// One layer's weights, named `{prefix}.{tensor}` (`blk.N` in the model,
/// `mtp.N` in the DSpark support file): its compressors when `ratio` is not
/// 0, the indexer when `indexer`, the hash table or the router bias.
fn load_layer(
    mapped: &Mapped,
    prefix: &str,
    ratio: usize,
    indexer: bool,
    hash: bool,
) -> Result<LayerW> {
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
    let comp = |p: &str| -> Result<CompW> {
        Ok(CompW {
            kv: q(&format!("{p}_kv.weight"))?,
            gate: q(&format!("{p}_gate.weight"))?,
            ape: f16_view(mapped, &n(&format!("{p}_ape.weight")))?,
            norm: f(&format!("{p}_norm.weight"))?,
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
        comp: (ratio != 0).then(|| comp("attn_compressor")).transpose()?,
        indexer: if indexer {
            Some(IndexerW {
                comp: comp("indexer_compressor")?,
                q_b: q("indexer.attn_q_b.weight")?,
                proj: q("indexer.proj.weight")?,
            })
        } else {
            None
        },
        router: q("ffn_gate_inp.weight")?,
        bias: (!hash).then(|| f("exp_probs_b.bias")).transpose()?,
        hash: hash.then(|| q("ffn_gate_tid2eid.weight")).transpose()?,
        gate: q("ffn_gate_exps.weight")?,
        up: q("ffn_up_exps.weight")?,
        down: q("ffn_down_exps.weight")?,
        sh_gate: q("ffn_gate_shexp.weight")?,
        sh_up: q("ffn_up_shexp.weight")?,
        sh_down: q("ffn_down_shexp.weight")?,
    })
}

/// An F16 tensor view of a mapped F16 weight (the compressors' position
/// bias).
fn f16_view(mapped: &Mapped, name: &str) -> Result<Tensor> {
    let (buf, at, t) = mapped.get(name)?;
    ensure!(t.ty == GgmlType::F16, "{name} is {:?}, expected F16", t.ty);
    ensure!(at % 2 == 0, "{name} is not 2-byte aligned in its mapping");
    let whole = Tensor::from_buffer(buf.clone(), &[buf.length() / 2], DType::F16)?;
    whole.view(at / 2, &[t.row_len() * t.rows()])
}

impl Ds4Model {
    /// Opens and maps `path` (the GGUF file).
    pub fn load(ctx: &MetalContext, path: &Path) -> Result<Self> {
        Self::load_locked(ctx, path, crate::instance::acquire)
    }

    /// [`Self::load`] with the instance lock taken by `lock` first, before
    /// the file is opened or anything mapped.
    pub(crate) fn load_locked(
        ctx: &MetalContext,
        path: &Path,
        lock: impl FnOnce() -> Result<()>,
    ) -> Result<Self> {
        lock()?;
        if path.is_dir() {
            return super::mlx::load_model(ctx, path);
        }
        let generation = crate::engine::checkpoint::file_generation(path)?;
        let gguf = Gguf::open(path)?;
        let cfg = Config::from_gguf(&gguf)?;
        super::schema::validate(&gguf, &cfg)?;
        let mapped = Mapped::map(ctx, &gguf)?;
        let layers = (0..cfg.n_layer)
            .map(|il| {
                load_layer(
                    &mapped,
                    &format!("blk.{il}"),
                    cfg.ratio(il),
                    cfg.has_indexer(il),
                    cfg.is_hash_layer(il),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let embed = mapped.q("token_embd.weight")?;
        let output = mapped.q("output.weight")?;
        let output_norm = mapped.f32("output_norm.weight")?;
        let out_hc = HcW {
            fn_w: mapped.q("output_hc_fn.weight")?,
            scale: mapped.f32("output_hc_scale.weight")?,
            base: mapped.f32("output_hc_base.weight")?,
        };
        let checkpoint_id =
            crate::engine::checkpoint::checkpoint_identity(&gguf, &generation)?;
        #[cfg(target_os = "linux")]
        let checkpoint_id =
            format!("{checkpoint_id}-mu{}-m8{}", ctx.matrix_units(), ctx.matrix8_f16());
        Ok(Self {
            checkpoint_id,
            fit: None,
            cfg,
            gguf,
            mapped: Some(mapped),
            extra_buffers: Vec::new(),
            stop_ids: None,
            layers,
            embed,
            output,
            output_norm,
            out_hc,
            dspark: None,
            verify_max_rows: EXACT_ROWS,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_mlx_parts(
        cfg: Config,
        checkpoint_id: String,
        gguf: Gguf,
        extra_buffers: Vec<Buffer>,
        stop_ids: Option<Vec<u32>>,
        layers: Vec<LayerW>,
        embed: QWeight,
        output: QWeight,
        output_norm: Tensor,
        out_hc: HcW,
    ) -> Self {
        Self {
            checkpoint_id,
            fit: None,
            cfg,
            gguf,
            mapped: None,
            extra_buffers,
            stop_ids,
            layers,
            embed,
            output,
            output_norm,
            out_hc,
            dspark: None,
            verify_max_rows: EXACT_ROWS,
        }
    }

    /// The buffers holding the mapped file.
    pub fn weight_buffers(&self) -> Vec<Buffer> {
        let mut b = match &self.mapped {
            Some(m) => m.buffers(),
            None => self.extra_buffers.clone(),
        };
        if let Some(ds) = &self.dspark {
            b.extend(ds.weight_buffers());
        }
        b
    }

    pub fn new_state(&self, ctx: &MetalContext, capacity: usize) -> Result<Ds4State> {
        let max_capacity = self.fit.map_or(usize::MAX, |fit| fit.capacity);
        ensure!(
            capacity <= max_capacity,
            "session exceeds fitted capacity {max_capacity}"
        );
        let mut st = Ds4State::new(ctx, &self.cfg, capacity)?;
        st.max_capacity = max_capacity;
        if let Some(ds) = &self.dspark {
            st.ds = Some(ds.new_state(ctx)?);
        }
        Ok(st)
    }

    /// Maximum rows a single verify pass accepts on this loaded model.
    pub fn verify_max_rows(&self) -> usize {
        self.verify_max_rows
    }

    pub fn new_scratch(&self, ctx: &MetalContext) -> Result<Scratch> {
        let separate = separate_gate_up(self.layers.iter().map(|l| l.gate.ty));
        let mut sc = Scratch::new_with_verify(
            ctx,
            &self.cfg,
            separate,
            self.verify_max_rows,
            self.dspark.is_some(),
        )?;
        if let Some(ds) = &self.dspark {
            sc.ds = Some(ds.new_scratch(ctx, &self.cfg)?);
        }
        Ok(sc)
    }
}

/// One compressor's cache and ring.
pub struct CompState {
    /// f16 `[cap][dim]`: the compressed rows.
    pub cache: Tensor,
    pub(crate) ring_kv: Tensor,
    pub(crate) ring_sc: Tensor,
}

impl CompState {
    fn new(
        ctx: &MetalContext,
        dim: usize,
        ratio: usize,
        capacity: usize,
    ) -> Result<Self> {
        let lanes = if ratio == 4 { 2 } else { 1 };
        let ring = [lanes * ratio, lanes * dim];
        Ok(Self {
            cache: Tensor::zeros(ctx, &[(capacity / ratio + 1) * dim], DType::F16)?,
            ring_kv: Tensor::zeros(ctx, &ring, DType::F32)?,
            ring_sc: Tensor::zeros(ctx, &ring, DType::F32)?,
        })
    }
}

/// One layer's caches.
pub struct LayerState {
    /// f16 `[128][512]`: the raw window, slot = position % 128.
    pub ring: Tensor,
    pub comp: Option<CompState>,
    pub index: Option<CompState>,
}

/// A session: caches at position `pos`.
pub struct Ds4State {
    pub(crate) cfg: Config,
    pub pos: usize,
    pub capacity: usize,
    pub(super) max_capacity: usize,
    pub layers: Vec<LayerState>,
    /// Indexer scores `[PREFILL_ROWS][score_cap]`.
    pub(crate) scores: Tensor,
    pub(crate) score_cap: usize,
    /// RoPE tables of positions `0..capacity` (`kernels::deepseek4::rope_table`):
    /// the plain layers' and the compressed layers' (YaRN). Built once, so a
    /// step encoded while the one before runs writes nothing the GPU reads.
    pub(crate) rope_plain: Tensor,
    pub(crate) rope_yarn: Tensor,
    /// The DSpark drafter's per-session state, when the model has one.
    pub(crate) ds: Option<dspark::DsState>,
    /// A verify pass that fed rows from this position and the draws of its
    /// rows, until `finish_speculation` decides what stays.
    pub(crate) spec: Option<(usize, usize, Vec<u32>)>,
    /// Drafts the next block may propose (the verify pass's `next_drafts`).
    pub(crate) spec_k: usize,
    /// The drafting schedule (`engine::Schedule`).
    pub(crate) sched: super::engine::Schedule,
}

/// The RoPE tables of positions `0..n`.
pub(crate) fn rope_tables(
    ctx: &MetalContext,
    cfg: &Config,
    n: usize,
) -> Result<(Tensor, Tensor)> {
    let plain = d::rope_table(&cfg.rope(0), 0, n);
    let yarn = d::rope_table(&cfg.rope(2), 0, n);
    Ok((
        Tensor::from_f32(ctx, &plain, &[plain.len()])?,
        Tensor::from_f32(ctx, &yarn, &[yarn.len()])?,
    ))
}

impl Ds4State {
    pub fn new(ctx: &MetalContext, cfg: &Config, capacity: usize) -> Result<Self> {
        let layers = (0..cfg.n_layer)
            .map(|il| -> Result<LayerState> {
                let r = cfg.ratio(il);
                Ok(LayerState {
                    ring: Tensor::zeros(ctx, &[d::WINDOW, d::KV_DIM], DType::F16)?,
                    comp: (r != 0)
                        .then(|| CompState::new(ctx, cfg.head_dim, r, capacity))
                        .transpose()?,
                    index: cfg
                        .has_indexer(il)
                        .then(|| CompState::new(ctx, cfg.indexer_dim, r, capacity))
                        .transpose()?,
                })
            })
            .collect::<Result<_>>()?;
        let score_cap = capacity / 4 + 1;
        let (rope_plain, rope_yarn) = rope_tables(ctx, cfg, capacity)?;
        Ok(Self {
            cfg: cfg.clone(),
            pos: 0,
            capacity,
            max_capacity: usize::MAX,
            layers,
            scores: Tensor::zeros(ctx, &[PREFILL_ROWS * score_cap], DType::F32)?,
            score_cap,
            rope_plain,
            rope_yarn,
            ds: None,
            spec: None,
            spec_k: 0,
            sched: Default::default(),
        })
    }

    /// Back to position 0. The caches need no clearing: a row is read only
    /// after it is written; the compressor rings' first windows are handled
    /// by position.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.spec = None;
        self.sched = Default::default();
        if let Some(ds) = self.ds.as_mut() {
            ds.invalidate();
        }
    }
}

/// Per-run intermediates, for up to [`PREFILL_ROWS`] rows (and up to
/// `verify_rows` exact-path verify rows).
pub struct Scratch {
    /// Maximum rows sized for the exact GEMV / verify path (`EXACT_ROWS..=WIDE_VERIFY_ROWS`).
    verify_rows: usize,
    pub tokens: Tensor,
    /// The HC streams `[m][4][hidden]`.
    pub h: Tensor,
    flat: Tensor,
    hc_partial: Tensor,
    split: Tensor,
    pub xn: Tensor,
    pub attn_out: Tensor,
    pub ffn_out: Tensor,
    qr: Tensor,
    pub q: Tensor,
    pub kv: Tensor,
    kv_run: Tensor,
    pub heads: Tensor,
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
    pub rsel: Tensor,
    rw: Tensor,
    moe_mid: Tensor,
    moe_group: k::MoeGroupScratch,
    opre: Tensor,
    pub hidden: Tensor,
    hidden_norm: Tensor,
    /// `[verify_rows][vocab]`.
    pub logits: Tensor,
    /// The last (or only) row's logits: `logits[0..vocab]`.
    pub logits_last: Tensor,
    pub(crate) session_samplers: Vec<crate::kernels::sample::SamplerScratch>,
    pub(crate) sampler: crate::kernels::sample::SamplerScratch,
    /// U32[2]: the ping-pong slots the in-graph sampler draws into.
    pub next_token: Tensor,
    /// Per layer, a verify pass's KV rows and compressor projections (it
    /// writes no ring; see `Run::defer`).
    pub(crate) verify: Vec<VerifyBufs>,
    /// U32[verify_rows]: tokens a verify pass feeds, and its draws.
    pub(crate) spec_tokens: Tensor,
    pub(crate) draws: Tensor,
    /// Point-mass draft distributions for exact Leviathan–Chen sampled
    /// `ContextCopy` verification (`verify_rows - 1` slots when speculation is
    /// active).
    pub(crate) draft_dists: Option<DraftDists>,
    /// External `ContextCopy` drafts staged by `set_copy_draft_dists` for the
    /// immediately following `verify` pass under stochastic sampling.
    pub(crate) copy_drafts: Vec<u32>,
    /// The DSpark drafter's buffers, when the model has one.
    pub(crate) ds: Option<dspark::DsScratch>,
    /// Prompt runs: bfloat copies of the projections' inputs (`xn`, `qr`,
    /// `heads`, `low`, `fmid`), the bfloat-input GEMMs' operands.
    xb: Tensor,
    qrb: Tensor,
    headsb: Tensor,
    lowb: Tensor,
    fmidb: Tensor,
    /// Decode, verify and draft rows: the routed experts' input as f16
    /// (`x_f16_iq2`, `moe_gate_up_xh`).
    xh: Tensor,
}

/// A verify pass's per-layer rows (see [`Scratch::verify`]).
pub(crate) struct VerifyBufs {
    kv_run: Tensor,
    ckv: Tensor,
    csc: Tensor,
    ikv: Tensor,
    isc: Tensor,
}

/// The buffers a layer's attention writes its KV rows and compressor
/// projections to.
struct Bufs<'a> {
    kv_run: &'a Tensor,
    ckv: &'a Tensor,
    csc: &'a Tensor,
    ikv: &'a Tensor,
    isc: &'a Tensor,
}

impl LayerW {
    /// Bind each compressor to the session that owns its cache. Pooling
    /// reads the old ring before the next dependency level updates it.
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

/// Whether layers whose routed gate/up are of these types (gate and up
/// share one) need the grouped MoE's separate gate and up route: anything
/// but IQ2_XXS (the schema also accepts Q2_K), which has the fused GEMM.
pub(crate) fn separate_gate_up(gate_types: impl IntoIterator<Item = GgmlType>) -> bool {
    gate_types.into_iter().any(|t| t != GgmlType::Iq2Xxs)
}

/// The grouped routed experts' scratch for prompt runs of up to `rows`
/// rows of `used` pairs: with the separate gate and up outputs when
/// `separate` ([`separate_gate_up`]), else the fused route's compact one.
pub(crate) fn moe_group_scratch(
    ctx: &MetalContext,
    rows: usize,
    (used, e, ff, h): (usize, usize, usize, usize),
    separate: bool,
) -> Result<k::MoeGroupScratch> {
    if separate {
        k::MoeGroupScratch::new(ctx, rows * used, e, ff, h)
    } else {
        k::MoeGroupScratch::fused(ctx, rows, used, e, ff, h)
    }
}

impl Scratch {
    /// `separate`: some layer's routed gate/up take the separate grouped
    /// route (see [`moe_group_scratch`]); `verify_rows`: exact-path verify
    /// ceiling (`EXACT_ROWS..=WIDE_VERIFY_ROWS`); `with_draft_dists`: allocate
    /// `DraftDists` for sampled `ContextCopy` (`verify_rows - 1` slots).
    pub(crate) fn new_with_verify(
        ctx: &MetalContext,
        cfg: &Config,
        separate: bool,
        verify_rows: usize,
        with_draft_dists: bool,
    ) -> Result<Self> {
        ensure!(
            (EXACT_ROWS..=WIDE_VERIFY_ROWS).contains(&verify_rows),
            "verify scratch of {verify_rows} rows"
        );
        let m = PREFILL_ROWS;
        let f = |n: usize| Tensor::zeros(ctx, &[n], DType::F32);
        let u = |n: usize| Tensor::zeros(ctx, &[n], DType::U32);
        let b = |n: usize| Tensor::zeros(ctx, &[n], DType::BF16);
        let hd = cfg.head_dim;
        let logits = f(verify_rows * cfg.vocab)?;
        Ok(Self {
            verify_rows,
            tokens: u(m)?,
            h: f(m * cfg.hc_dim())?,
            // The head's and DSpark's collapse input: at most verify_rows rows.
            flat: f(verify_rows * cfg.hc_dim())?,
            hc_partial: f(m * k::hc_mix_groups(cfg.hidden) * 25)?,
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
            ckv: f(m * 2 * hd)?,
            csc: f(m * 2 * hd)?,
            ikv: f(m * 2 * cfg.indexer_dim)?,
            isc: f(m * 2 * cfg.indexer_dim)?,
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
            opre: f(m * cfg.n_hc)?,
            hidden: f(m * cfg.hidden)?,
            hidden_norm: f(m * cfg.hidden)?,
            logits_last: logits.view(0, &[cfg.vocab])?,
            logits,
            session_samplers: Vec::new(),
            sampler: crate::kernels::sample::SamplerScratch::new(ctx, cfg.vocab)?,
            next_token: u(2)?,
            verify: (0..cfg.n_layer)
                .map(|_| VerifyBufs::new(ctx, cfg, verify_rows))
                .collect::<Result<_>>()?,
            spec_tokens: u(verify_rows)?,
            draws: u(verify_rows)?,
            draft_dists: with_draft_dists
                .then(|| DraftDists::new(ctx, verify_rows - 1))
                .transpose()?,
            copy_drafts: Vec::new(),
            ds: None,
            xb: b(m * cfg.hidden)?,
            qrb: b(m * cfg.q_lora)?,
            headsb: b(m * cfg.q_dim())?,
            lowb: b(m * cfg.o_groups * cfg.o_lora)?,
            fmidb: b(m * cfg.ff_expert)?,
            xh: Tensor::zeros(ctx, &[verify_rows * cfg.hidden], DType::F16)?,
        })
    }

    /// Maximum verify rows this scratch's exact-path / logits / verify buffers hold.
    pub fn verify_rows(&self) -> usize {
        self.verify_rows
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

    pub(crate) fn stage_tokens(&self, tokens: &[u32]) -> Result<()> {
        crate::glm53::model::write_words(&self.tokens, tokens)
    }
}

/// What a run encodes besides the layers.
#[derive(Clone, Copy)]
pub struct Enc {
    pub logits: Logits,
    /// A verify pass: its rows write no ring until `commit_rows`.
    pub defer: bool,
    /// Capture DSpark's target features and seed its support rows (when the
    /// drafter is loaded).
    pub capture: bool,
}

/// Which rows' logits a run computes into `Scratch::logits`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Logits {
    None,
    /// The last row's, at `logits[0..vocab]`.
    Last,
    /// Every row's (at most [`EXACT_ROWS`] rows), row `i` at `logits[i * vocab..]`.
    All,
}

/// What a traced forward reads back after each layer (row-major over the
/// run's rows).
#[derive(Default, Clone)]
pub struct LayerTrace {
    pub attn_in: Vec<f32>,
    pub q: Vec<f32>,
    pub kv: Vec<f32>,
    pub heads: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub ffn_in: Vec<f32>,
    pub ffn_out: Vec<f32>,
    pub sel: Vec<u32>,
    /// The streams after the layer.
    pub h: Vec<f32>,
}

/// The packed rows and token ids on the GPU. Positions belong to sessions.
#[derive(Clone, Copy)]
struct Run<'t> {
    m: usize,
    tokens: &'t Tensor,
    /// A verify pass: no ring writes (see `Scratch::verify`).
    defer: bool,
    /// A traced run: every intermediate in its f32 tensor.
    traced: bool,
}

fn read(t: &Tensor, n: usize) -> Result<Vec<f32>> {
    Ok(t.to_f32()?[..n].to_vec())
}

impl Ds4Model {
    /// Feeds `tokens` at the state's position in runs of at most
    /// [`PREFILL_ROWS`] and leaves the logits `logits` asks for (of the
    /// last run) in `sc.logits`.
    pub fn forward(
        &self,
        ctx: &MetalContext,
        st: &mut Ds4State,
        sc: &Scratch,
        tokens: &[u32],
        logits: Logits,
    ) -> Result<()> {
        ensure!(!tokens.is_empty(), "forward of no tokens");
        ensure!(
            logits != Logits::All || tokens.len() <= sc.verify_rows,
            "logits of every row"
        );
        let n = tokens.len();
        for (i, chunk) in tokens.chunks(PREFILL_ROWS).enumerate() {
            let last = (i + 1) * PREFILL_ROWS >= n;
            self.run(
                ctx,
                st,
                sc,
                chunk,
                if last { logits } else { Logits::None },
                None,
            )?;
        }
        Ok(())
    }

    /// [`Self::forward`] of one run (at most [`PREFILL_ROWS`] tokens) reading
    /// each layer's intermediates back.
    pub fn forward_traced(
        &self,
        ctx: &MetalContext,
        st: &mut Ds4State,
        sc: &Scratch,
        tokens: &[u32],
        trace: &mut Vec<LayerTrace>,
    ) -> Result<()> {
        self.run(ctx, st, sc, tokens, Logits::Last, Some(trace))
    }

    pub(crate) fn run(
        &self,
        ctx: &MetalContext,
        st: &mut Ds4State,
        sc: &Scratch,
        tokens: &[u32],
        logits: Logits,
        trace: Option<&mut Vec<LayerTrace>>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let m = tokens.len();
        ensure!((1..=PREFILL_ROWS).contains(&m), "run of {m} rows");
        let pos0 = st.pos;
        ensure!(
            pos0 + m <= st.capacity,
            "state capacity {} for position {}",
            st.capacity,
            pos0 + m
        );
        for &t in tokens {
            ensure!((t as usize) < cfg.vocab, "token {t} outside the vocabulary");
        }
        sc.stage_tokens(tokens)?;
        if let Some(trace) = trace {
            self.run_traced(ctx, st, sc, m, trace)?;
            st.pos += m;
            return Ok(());
        }
        let n = cfg.n_layer;
        let enc = Enc { logits, defer: false, capture: self.dspark.is_some() };
        if m <= sc.verify_rows {
            let pass = ctx.begin_concurrent()?;
            self.encode_layers(ctx, &pass, st, sc, &sc.tokens, m, 0..n, enc)?;
            pass.commit_wait()?;
        } else {
            // A pass a layer keeps a command buffer's GPU time short: the
            // driver times one from its submission.
            for il in 0..n {
                let pass = ctx.begin_concurrent()?;
                self.encode_layers(ctx, &pass, st, sc, &sc.tokens, m, il..il + 1, enc)?;
                pass.commit_wait()?;
            }
        }
        if enc.capture {
            self.note_seeded(st, m);
        }
        st.pos += m;
        Ok(())
    }

    /// Encodes layers `layers` of a run of `m` rows at the state's position
    /// into `pass`, the token ids read from `tokens` (U32) on the GPU,
    /// without advancing the state: the embedding when they start at layer
    /// 0, the final HC post and the head when they end at the last layer.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_layers(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        st: &Ds4State,
        sc: &Scratch,
        tokens: &Tensor,
        m: usize,
        layers: std::ops::Range<usize>,
        enc: Enc,
    ) -> Result<()> {
        ensure!((1..=PREFILL_ROWS).contains(&m), "run of {m} rows");
        ensure!(st.pos + m <= st.capacity, "state capacity {}", st.capacity);
        self.encode_rows(
            ctx,
            pass,
            &Layout::Sequence { state: st, len: m },
            sc,
            tokens,
            layers,
            enc,
        )
    }

    /// Keep the projections, token-dependent routing and head packed for
    /// the whole pass. Only attention and DSpark seeds use session state.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_rows(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layout: &Layout<'_, Ds4State>,
        sc: &Scratch,
        tokens: &Tensor,
        layers: std::ops::Range<usize>,
        enc: Enc,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let m = layout.len();
        ensure!(layers.end <= cfg.n_layer, "layers {layers:?}");
        ensure!(!enc.defer || m <= sc.verify_rows, "a verify pass of {m} rows");
        let r = Run { m, tokens, defer: enc.defer, traced: false };
        // DSpark's target features: the rows whose support rows the drafter
        // can use (the last 128 of a run), captured after its target layers.
        let capture = enc.capture && self.dspark.is_some();
        let cap_rows = m.min(d::WINDOW);
        let cap = |slot: usize| capture.then_some((slot, m - cap_rows, cap_rows));
        if layers.start == 0 {
            d::embed(ctx, pass, &self.embed, tokens, &sc.h, m)?;
            pass.memory_barrier()?;
        }
        for il in layers.clone() {
            let l = &self.layers[il];
            // Each HC pre applies the HC post of the sublayer before it.
            let prev = (il > 0).then_some(&sc.ffn_out);
            // The streams after a target layer are complete once the next
            // layer's HC pre has applied its post.
            let slot = self.dspark.as_ref().and_then(|ds| {
                ds.targets.iter().position(|&t| t + 1 == il).and_then(cap)
            });
            self.hc_pre_capture(ctx, pass, sc, &l.hc[0], &l.attn_norm, m, prev, slot)?;
            self.attention(ctx, pass, layout, sc, l, il, r)?;
            self.hc_pre(ctx, pass, sc, &l.hc[1], &l.ffn_norm, m, Some(&sc.attn_out))?;
            self.ffn(ctx, pass, sc, l, r)?;
        }
        if layers.end < cfg.n_layer {
            return Ok(());
        }
        k::hc_post(ctx, pass, &sc.h, &sc.ffn_out, &sc.split, &sc.h, m, cfg.hidden)?;
        pass.memory_barrier()?;
        if let Some(ds) = self.dspark.as_ref().filter(|_| capture) {
            let (slot, row0, rows) = cap(ds.targets.len() - 1).expect("capturing");
            self.capture(ctx, pass, sc, slot, row0, rows)?;
            pass.memory_barrier()?;
            let st = layout.state_at(0);
            self.encode_seeds(ctx, pass, st, sc, st.pos + row0, rows, enc.defer)?;
        }
        self.head(ctx, pass, sc, m, enc.logits)
    }

    /// A run committing after every sublayer and reading its intermediates
    /// back (the tokens staged in `sc.tokens`).
    fn run_traced(
        &self,
        ctx: &MetalContext,
        st: &Ds4State,
        sc: &Scratch,
        m: usize,
        trace: &mut Vec<LayerTrace>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let r = Run { m, tokens: &sc.tokens, defer: false, traced: true };
        let mut pass = ctx.begin_concurrent()?;
        d::embed(ctx, &pass, &self.embed, &sc.tokens, &sc.h, m)?;
        pass.memory_barrier()?;
        for il in 0..cfg.n_layer {
            let l = &self.layers[il];
            self.hc_pre(ctx, &pass, sc, &l.hc[0], &l.attn_norm, m, None)?;
            pass.commit_wait()?;
            pass = ctx.begin_concurrent()?;
            let attn_in = read(&sc.xn, m * cfg.hidden)?;
            self.attention(
                ctx,
                &pass,
                &Layout::Sequence { state: st, len: m },
                sc,
                l,
                il,
                r,
            )?;
            k::hc_post(
                ctx,
                &pass,
                &sc.h,
                &sc.attn_out,
                &sc.split,
                &sc.h,
                m,
                cfg.hidden,
            )?;
            pass.memory_barrier()?;
            self.hc_pre(ctx, &pass, sc, &l.hc[1], &l.ffn_norm, m, None)?;
            pass.commit_wait()?;
            pass = ctx.begin_concurrent()?;
            let ffn_in = read(&sc.xn, m * cfg.hidden)?;
            self.ffn(ctx, &pass, sc, l, r)?;
            k::hc_post(
                ctx,
                &pass,
                &sc.h,
                &sc.ffn_out,
                &sc.split,
                &sc.h,
                m,
                cfg.hidden,
            )?;
            pass.memory_barrier()?;
            pass.commit_wait()?;
            pass = ctx.begin_concurrent()?;
            trace.push(LayerTrace {
                attn_in,
                q: read(&sc.q, m * cfg.q_dim())?,
                kv: read(&sc.kv, m * cfg.head_dim)?,
                heads: read(&sc.heads, m * cfg.q_dim())?,
                attn_out: read(&sc.attn_out, m * cfg.hidden)?,
                ffn_in,
                ffn_out: read(&sc.ffn_out, m * cfg.hidden)?,
                sel: sc.rsel.to_u32()?[..m * cfg.n_expert_used].to_vec(),
                h: read(&sc.h, m * cfg.hc_dim())?,
            });
        }
        self.head(ctx, &pass, sc, m, Logits::Last)?;
        pass.commit_wait()
    }

    /// `y_s = w_s x` for `m` rows: one GEMV dispatch per set and chunk of
    /// `gemv_max_rows(ty)` rows (f32 throughout) up to `exact_rows`, matrix
    /// units beyond.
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

    /// [`Self::proj`]; a prompt run takes `xb`, `x` as bfloat
    /// (`to_bf16`), when given: the bfloat-input GEMMs give the f32-input
    /// ones' results bit for bit, faster.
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
            // A prompt run: the matrix units (operands rounded to bfloat,
            // f32 accumulation).
            for &(w, y) in sets {
                match xb {
                    Some(xb) if k::gemm_bx_with_takes(w) => {
                        k::gemm_bx(ctx, pass, w, xb, y, m)?
                    }
                    _ => k::gemm(ctx, pass, w, x, y, m)?,
                }
            }
            return Ok(());
        }
        // Keep the two-weight-row Q8_0 kernel for 1024-wide q_b in every
        // chunk, including the final partial one. Never mix MLX and non-MLX
        // weights in a single `gemv_dispatch` call.
        if sets.iter().any(|(w, _)| w.mlx.is_some()) {
            for &(w, y) in sets {
                k::GemvMode::R2.sets_chunked(ctx, pass, &[(w, y)], x, m)?;
            }
            return Ok(());
        }
        k::GemvMode::R2.sets_chunked(ctx, pass, sets, x, m)
    }

    /// HC pre of a sublayer: the control projection of the normalized
    /// streams, the Sinkhorn split into `sc.split` and the normalized
    /// sublayer input `sc.xn`.
    #[allow(clippy::too_many_arguments)]
    fn hc_pre(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        hc: &HcW,
        norm: &Tensor,
        m: usize,
        post: Option<&Tensor>,
    ) -> Result<()> {
        self.hc_pre_capture(ctx, pass, sc, hc, norm, m, post, None)
    }

    /// [`Self::hc_pre`], capturing DSpark's target features (`(slot, row0,
    /// rows)`) of the streams once the previous sublayer's post is applied.
    #[allow(clippy::too_many_arguments)]
    fn hc_pre_capture(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        hc: &HcW,
        norm: &Tensor,
        m: usize,
        post: Option<&Tensor>,
        capture: Option<(usize, usize, usize)>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        // GLM's fused kernels: the previous sublayer's HC post (when `post`
        // gives its output; its weights are still in `sc.split`) with the
        // partial sums of the control projection over f32 streams, then
        // the Sinkhorn split and the normalized input. (The projection as
        // a bfloat GEMM at prefill cost the official-continuation score
        // 6 first-token matches, 2026-11-14.)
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

    /// The attention sublayer from `sc.xn` to `sc.attn_out`.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layout: &Layout<'_, Ds4State>,
        sc: &Scratch,
        l: &LayerW,
        il: usize,
        r: Run,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let m = r.m;
        // A verify pass keeps its rows' KV and compressor projections per
        // layer and writes no ring: `commit_rows` writes the accepted ones.
        let b = if r.defer { sc.verify[il].bufs() } else { sc.shared_bufs() };
        let yarn = cfg.ratio(il) != 0;
        // Level 1: the projections of xn.
        let exact = sc.verify_rows;
        let xb = self.bf16_copy(ctx, pass, &sc.xn, &sc.xb, m, cfg.hidden, exact)?;
        self.proj_b(
            ctx,
            pass,
            &[(&l.q_a, &sc.qr), (&l.kv, &sc.kv)],
            &sc.xn,
            xb,
            m,
            exact,
        )?;
        match (&l.comp, &l.indexer) {
            (Some(c), Some(ix)) => self.proj_b(
                ctx,
                pass,
                &[
                    (&c.kv, b.ckv),
                    (&c.gate, b.csc),
                    (&ix.comp.kv, b.ikv),
                    (&ix.comp.gate, b.isc),
                ],
                &sc.xn,
                xb,
                m,
                exact,
            )?,
            (Some(c), None) => self.proj_b(
                ctx,
                pass,
                &[(&c.kv, b.ckv), (&c.gate, b.csc)],
                &sc.xn,
                xb,
                m,
                exact,
            )?,
            _ => {}
        }
        if let Some(ix) = &l.indexer {
            self.proj_b(ctx, pass, &[(&ix.proj, &sc.iw)], &sc.xn, xb, m, exact)?;
        }
        pass.memory_barrier()?;
        // Level 2: norms, compressor pools.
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
        for run in layout.runs() {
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
        // Level 3: queries, the KV store, compressor rings.
        let qrb = self.bf16_copy(ctx, pass, &sc.qr, &sc.qrb, m, cfg.q_lora, exact)?;
        self.proj_b(ctx, pass, &[(&l.q_b, &sc.q)], &sc.qr, qrb, m, exact)?;
        // A packed projection may serve both short and long contexts.
        // Only sessions with more than TOP_K complete groups use the index.
        let selected = |run: &rows::Run<'_, Ds4State>| {
            l.indexer.is_some() && (run.state.pos + run.len) / 4 > TOP_K
        };
        let sparse = layout.runs().any(|run| selected(&run));
        if let (true, Some(ix)) = (sparse, &l.indexer) {
            self.proj_b(ctx, pass, &[(&ix.q_b, &sc.iq)], &sc.qr, qrb, m, exact)?;
        }
        for run in layout.runs() {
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
            if !r.defer {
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
        // The attention normalizes and rotates its queries as it loads them
        // and rotates its output back (a prompt run's into the grouped
        // output's bfloat operand); a traced run keeps every step.
        let fused = !r.traced;
        // Level 4: query norm and rotation; indexer queries.
        let iq_width = cfg.indexer_heads * cfg.indexer_dim;
        if !fused {
            let st = layout.state_at(0);
            let table = if yarn { &st.rope_yarn } else { &st.rope_plain };
            let t0 = st.pos;
            d::head_norm_rope(
                ctx,
                pass,
                &sc.q,
                table,
                t0,
                m,
                cfg.n_head,
                cfg.head_dim,
                cfg.n_rot,
                cfg.rms_eps,
                HeadOp::NormRope,
            )?;
        }
        if sparse {
            for run in layout.runs().filter(selected) {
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
        }
        if !fused || sparse {
            pass.memory_barrier()?;
        }
        if sparse {
            for run in layout.runs().filter(selected) {
                let st = run.state;
                let pos0 = st.pos;
                let m = run.len;
                let index = st.layers[il].index.as_ref().expect("indexer state");
                let scale = 1.0 / ((cfg.indexer_dim * cfg.indexer_heads) as f32).sqrt();
                ensure!(m <= PREFILL_ROWS, "indexer scores of {m} rows");
                if m <= exact && m > d::ATTEND_MU_ABOVE {
                    // Wide verify pass (9..=16 rows): chunk in <= 8-row slices so
                    // indexer scoring stays on the exact f32 kernel matching m = 1.
                    for (c0, chunk) in row_chunks(m, d::ATTEND_MU_ABOVE) {
                        let iq = sc.iq.view(
                            c0 * cfg.indexer_heads * cfg.indexer_dim,
                            &[chunk * cfg.indexer_heads * cfg.indexer_dim],
                        )?;
                        let iw = sc.iw.view(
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
                        m,
                        cfg.indexer_heads,
                        st.score_cap,
                        pos0,
                        scale,
                    )?;
                }
            }
            pass.memory_barrier()?;
            for run in layout.runs().filter(selected) {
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
        for run in layout.runs() {
            let st = run.state;
            let ls = &st.layers[il];
            let pos0 = st.pos;
            let m = run.len;
            let sel;
            let count;
            let rows = if selected(&run) {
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
            if fused {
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
                    m,
                    cfg.n_head,
                    pos0,
                    fuse,
                    matrix,
                )?;
            } else {
                d::attend_with(
                    ctx,
                    pass,
                    &sc.q,
                    b.kv_run,
                    &ls.ring,
                    rows,
                    &l.sinks,
                    &sc.heads,
                    m,
                    cfg.n_head,
                    pos0,
                    d::RawWindow::MODEL,
                    matrix,
                )?;
            }
        }
        pass.memory_barrier()?;
        // Only a single traced sequence needs the separate rotation.
        if !fused {
            let st = layout.state_at(0);
            let table = if yarn { &st.rope_yarn } else { &st.rope_plain };
            let t0 = st.pos;
            d::head_norm_rope(
                ctx,
                pass,
                &sc.heads,
                table,
                t0,
                m,
                cfg.n_head,
                cfg.head_dim,
                cfg.n_rot,
                0.0,
                HeadOp::InverseRope,
            )?;
        }
        // The ring takes the run's rows beside the grouped output (which
        // reads only the heads).
        if !r.defer {
            for run in layout.runs() {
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
        if !fused {
            pass.memory_barrier()?;
        }
        self.grouped_out(ctx, pass, sc, l, m, fused && matrix)
    }

    /// The grouped output projection from `sc.heads` (`sc.headsb` when
    /// `bf16_heads`, a prompt run's fused attention output) to `sc.attn_out`.
    fn grouped_out(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        l: &LayerW,
        m: usize,
        bf16_heads: bool,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let exact = sc.verify_rows;
        // The grouped output projection.
        let group_in = cfg.o_group_heads() * cfg.head_dim;
        debug_assert_eq!(l.out_a.cols, group_in);
        if m > exact && l.out_a.mlx.is_none() {
            // Per group: low[i][g] (1024) = out_a[g] (1024 x 4096) . heads[i][g],
            // a dispatch a group: the eight as one batched grid ran at 25
            // TFLOP/s, apart at 36 (gemm_bx_timing_ds4: 5.3 -> 3.8 ms a
            // 2048-row layer, 2026-11-15).
            let gl = k::GemmLayout {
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
        let lb = self.bf16_copy(
            ctx,
            pass,
            &sc.low,
            &sc.lowb,
            m,
            cfg.o_groups * cfg.o_lora,
            exact,
        )?;
        self.proj_b(ctx, pass, &[(&l.out_b, &sc.attn_out)], &sc.low, lb, m, exact)?;
        pass.memory_barrier()
    }

    /// For a prompt run (more than `exact_rows` rows): `xb` = the `m`
    /// rows of `width` values of `x` as bfloat, and a barrier; `None`
    /// otherwise.
    #[allow(clippy::too_many_arguments)]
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

    /// The FFN sublayer from `sc.xn` to `sc.ffn_out`.
    fn ffn(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        l: &LayerW,
        r: Run<'_>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let m = r.m;
        let exact = sc.verify_rows;
        let lim = cfg.swiglu_limit;
        let used = cfg.n_expert_used;
        let xb = self.bf16_copy(ctx, pass, &sc.xn, &sc.xb, m, cfg.hidden, exact)?;
        // Decode-sized runs: the routed gate/up read their input as f16 (half
        // the activation bytes; the kernel is bound by those loads).
        let xh = m <= exact && l.gate.ty == crate::gguf::GgmlType::Iq2Xxs;
        if xh {
            d::x_f16_iq2(ctx, pass, &sc.xn, &sc.xh, m, cfg.hidden)?;
        }
        self.proj_b(ctx, pass, &[(&l.router, &sc.rlogits)], &sc.xn, xb, m, exact)?;
        self.proj_b(
            ctx,
            pass,
            &[(&l.sh_gate, &sc.fg), (&l.sh_up, &sc.fu)],
            &sc.xn,
            xb,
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
            r.tokens,
            &sc.rsel,
            &sc.rw,
            m,
            cfg.n_expert,
            used,
            cfg.expert_weight_scale,
        )?;
        k::swiglu(ctx, pass, &sc.fg, &sc.fu, &sc.fmid, m * cfg.ff_expert, lim)?;
        pass.memory_barrier()?;
        let is_mxfp4_moe = l.gate.ty == GgmlType::Mxfp4
            && l.up.ty == GgmlType::Mxfp4
            && l.down.ty == GgmlType::Mxfp4;
        if is_mxfp4_moe {
            // Repacked OCP MXFP4 routed experts (from oMLX checkpoints) run
            // through `inkling2::moe_proj` + `k::swiglu` +
            // `inkling2::moe_down_sum`, which decode GGML `block_mxfp4`
            // directly in F32.
            let fb = if m > exact {
                self.bf16_copy(ctx, pass, &sc.fmid, &sc.fmidb, m, cfg.ff_expert, exact)?
            } else {
                None
            };
            self.proj_b(
                ctx,
                pass,
                &[(&l.sh_down, &sc.ffn_out)],
                &sc.fmid,
                fb,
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
                crate::kernels::inkling2::moe_proj(
                    ctx,
                    pass,
                    &xn_v,
                    &l.gate,
                    &rsel_v,
                    &g_v,
                    chunk * used,
                    cfg.ff_expert,
                    used,
                )?;
                crate::kernels::inkling2::moe_proj(
                    ctx,
                    pass,
                    &xn_v,
                    &l.up,
                    &rsel_v,
                    &u_v,
                    chunk * used,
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
                    chunk * used * cfg.ff_expert,
                    lim,
                )?;
                pass.memory_barrier()?;
                crate::kernels::inkling2::moe_down_sum(
                    ctx, pass, &mid_v, &l.down, &rsel_v, &rw_v, None, &tmp_v, chunk,
                    used, cfg.hidden,
                )?;
                pass.memory_barrier()?;
                k::add(ctx, pass, &out_v, &tmp_v, &out_v, chunk * cfg.hidden)?;
                pass.memory_barrier()?;
            }
            return Ok(());
        }
        if m > exact {
            // A prompt run: the shared expert, then the routed experts
            // grouped by expert on the matrix units (adding to it).
            let fb = self.bf16_copy(
                ctx,
                pass,
                &sc.fmid,
                &sc.fmidb,
                m,
                cfg.ff_expert,
                exact,
            )?;
            self.proj_b(
                ctx,
                pass,
                &[(&l.sh_down, &sc.ffn_out)],
                &sc.fmid,
                fb,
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
                // Tiles of 64 rows, also at a 4 096-row run's 96 pairs an
                // expert (2048-token prefill 898-915 -> 924-952 tok/s,
                // 4500-token 892-922 -> 945-962, 2026-11-15).
                k::MoeTiles::R64,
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

    /// The output head: HC collapse, norm, vocabulary projection of the
    /// rows `logits` asks for (the collapse of every row is kept in
    /// `sc.hidden`).
    fn head(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        m: usize,
        logits: Logits,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let exact = sc.verify_rows;
        let (first, rows) = match logits {
            Logits::None => return Ok(()),
            Logits::Last => (m - 1, 1),
            Logits::All => (0, m),
        };
        ensure!(rows <= exact, "logits of {rows} rows");
        // Only the rows whose logits are asked for, through the f32 GEMVs.
        let h = sc.h.view(first * cfg.hc_dim(), &[rows * cfg.hc_dim()])?;
        k::rmsnorm(ctx, pass, &h, None, &sc.flat, rows, cfg.hc_dim(), cfg.rms_eps)?;
        pass.memory_barrier()?;
        self.proj(ctx, pass, &[(&self.out_hc.fn_w, &sc.opre)], &sc.flat, rows, exact)?;
        pass.memory_barrier()?;
        d::out_collapse(
            ctx,
            pass,
            &sc.opre,
            &self.out_hc.scale,
            &self.out_hc.base,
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
        self.proj(
            ctx,
            pass,
            &[(&self.output, &sc.logits)],
            &sc.hidden_norm,
            rows,
            exact,
        )?;
        pass.memory_barrier()
    }
}
