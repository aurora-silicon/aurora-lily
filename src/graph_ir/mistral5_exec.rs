//! Standalone Graph IR execution engine for Mistral 5 Nano Preview
//! (`mistral5_nano`), driven directly from a validated [`ModelGraphSpec`] and
//! consolidated NemoChonk safetensors shards.
//!
//! This module drives Lily's native `mistral5*.comp` Vulkan shaders directly
//! via `ctx.pipeline(...)`, with zero dependency on `crate::mistral5::Nano`
//! or its private submodules.
//!
//! All trunk features and fast paths from the dedicated Mistral 5 Nano backend
//! are preserved verbatim:
//! - 44-block wide-residual (`3` streams) topology with GDP linear attention
//!   (`32` recurrent blocks), DSA sparse NoPE attention (`8` KV layers, top-2048
//!   selection), latent MXFP4 shortcut-MoE (`28` MoE layers, `512` experts,
//!   top-10 routing), and SquaredReLU tanh-16 FFN (`w1`/`w2`).
//! - Concurrent mixer + shortcut-MoE scheduling (`begin_concurrent` /
//!   `set_short` / `resume_serial`) for resident short steps (`<= 4` rows).
//! - Block-0 FP32 guard: wide BF16 matrix splitting (`nano_split` /
//!   `nano_matrix` / `nano_mx_fast`) begins at block 1 because block 0's
//!   recurrent state feeds every downstream router.
//! - Row-factor overrides (`LILY_NANO_LINEAR_R`, `LILY_NANO_GDP_R`,
//!   `LILY_NANO_EXPERT_R`, `LILY_NANO_MX_FAST`, `LILY_NANO_MATRIX`,
//!   `LILY_PREFILL_CHUNK`, `LILY_EXPERT_SLOTS`).
//! - Resident, per-layer LRU cached (`Cached`), and shared-staging (`Shared`)
//!   MXFP4 expert bank placements matching low-RAM M4 and 128 GB M5 Max.
//! - Continuous batching via [`crate::engine::rows::BatchScratch`] and
//!   [`crate::engine::rows::Layout`], including replay-checkpoint verify paths
//!   (`nano_conv_verify`, `nano_gdp_verify`) when unused scratch permits.

#![cfg(target_os = "linux")]

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::fs::File;
use std::io::{Read as IoRead, Seek, SeekFrom};
use std::path::Path;
use std::rc::Rc;

use anyhow::{Context as _, Result, ensure};

use crate::ane_ffn::parse_bool_env;
use crate::engine::{
    CountsSlot, PrefixVisitor, Segment, cache, checkpoint, expect_layout_end, prefill,
    rows::{self, Layout},
    scheduling,
};
use crate::graph_ir::spec::ModelGraphSpec;
use crate::kernels::sample::SamplerScratch;
use crate::metal::{
    Buffer, ComputePass, GpuBuffer, Grid, MetalContext, MslVersion, Param, PendingPass,
};
use crate::mistral5::{ARCH, CONTEXT, VOCAB, candidate, config};
use crate::safetensors::{Checkpoint, SafetensorsDType as Kind, TensorMeta};
use crate::sha256;
use crate::tensor::{DType, Tensor};

/// Hybrid layer pattern for Mistral 5 Nano Preview (72 entries: 44 blocks + 28 `E`).
const PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
const DIM: usize = 3072;
const DENSE_FF: usize = 12288;
const N_HEADS: usize = 16;
const N_KV_HEADS: usize = 1;
const HEAD_DIM: usize = 256;
const EOS_TOKEN_ID: u32 = 2;

const ROWS: usize = 8;
const MAX_PREFILL_ROWS: usize = 1024;
const SCORE_ROWS: usize = 32;
const SPLIT_WORDS: usize = 10 * 4096;

const MOE_LAYERS: usize = 28;
const EXPERT_BYTES: u64 = 2 * 4096 * (384 + 24);
const EXPERT_WIDTH: usize = 10 * 4096;

const GDP_WORDS: usize = 24 * 64 * 128 + 3 * (3072 + 9216 + 4608);
const RECURRENT: usize = 32 * GDP_WORDS;
const KV_WIDTHS: [usize; 3] = [256, 256, 128];
const KV_LAYERS: usize = 8;
const KV_TENSORS: usize = KV_LAYERS * 3;
const LAYER_BYTES: usize = (256 + 256 + 128) * 4;
const TOKEN_BYTES: usize = KV_LAYERS * LAYER_BYTES;

fn parse_row_factor_override(var: &str) -> Option<usize> {
    match std::env::var(var).ok().as_deref() {
        None | Some("") => None,
        Some("1") => Some(1),
        Some("2") => Some(2),
        Some("4") => Some(4),
        Some(other) => {
            eprintln!(
                "{var}={other}: unknown value (expected 1, 2, or 4), using default"
            );
            None
        }
    }
}

/// Output rows per subgroup for decode `nano_linear` (`LILY_NANO_LINEAR_R`:
/// `1`, `2`, or `4`; default `2` on matrix-unit GPUs, `1` elsewhere).
fn nano_linear_r(ctx: &MetalContext) -> usize {
    static OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    OVERRIDE
        .get_or_init(|| parse_row_factor_override("LILY_NANO_LINEAR_R"))
        .unwrap_or(if ctx.matrix_units() { 2 } else { 1 })
}

/// Output rows per subgroup for decode `nano_gdp_proj1` (`LILY_NANO_GDP_R`:
/// `1`, `2`, or `4`; default `2` on matrix-unit GPUs, `1` elsewhere).
fn nano_gdp_r(ctx: &MetalContext) -> usize {
    static OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    OVERRIDE
        .get_or_init(|| parse_row_factor_override("LILY_NANO_GDP_R"))
        .unwrap_or(if ctx.matrix_units() { 2 } else { 1 })
}

/// Output rows per subgroup for decode `nano_expert` (`LILY_NANO_EXPERT_R`:
/// `1`, `2`, or `4`; default `4`).
fn nano_expert_r() -> usize {
    static OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    OVERRIDE
        .get_or_init(|| parse_row_factor_override("LILY_NANO_EXPERT_R"))
        .unwrap_or(4)
}

/// Toggle multi-subgroup shared-LUT `nano_mx_fast` (`LILY_NANO_MX_FAST`:
/// `0` or `1`; default `1`).
fn nano_mx_fast() -> bool {
    static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FAST.get_or_init(|| match std::env::var("LILY_NANO_MX_FAST").ok().as_deref() {
        None | Some("") | Some("1") => true,
        Some("0") => false,
        Some(other) => {
            eprintln!(
                "LILY_NANO_MX_FAST={other}: unknown value (expected 0 or 1), using default 1"
            );
            true
        }
    })
}

fn env_usize(key: &str) -> Option<usize> {
    std::env::var(key).ok()?.parse().ok()
}

fn matrix_enabled(units: bool, setting: Option<&str>) -> bool {
    units && setting.is_none_or(|v| parse_bool_env(v) == Some(true))
}

fn extra_scratch(rows: usize) -> u64 {
    if rows * SPLIT_WORDS >= SCORE_ROWS * CONTEXT {
        return rows as u64 * (576 << 10);
    }
    (rows.saturating_sub(ROWS) as u64 * (640 << 10))
        + (rows.min(SCORE_ROWS).saturating_sub(ROWS) * CONTEXT * 4) as u64
}

fn width_fits(rows: usize, spare: u64) -> bool {
    rows.is_power_of_two()
        && (ROWS..=MAX_PREFILL_ROWS).contains(&rows)
        && extra_scratch(rows) <= spare
}

fn gpu_width(wide: bool, spare: u64, requested: Option<usize>) -> usize {
    if let Some(rows) = requested
        && width_fits(rows, spare)
    {
        return rows;
    }
    if wide {
        [1024, 512, 256, 128, 64, 32]
            .into_iter()
            .find(|&rows| extra_scratch(rows) <= spare)
            .unwrap_or(ROWS)
    } else {
        ROWS
    }
}

/// Each pending token plus one draft needs two activation rows and one
/// checkpoint. Borrow only the unused tail of a prefill buffer.
fn replay_slots(words: usize, width: usize) -> usize {
    (words / (RECURRENT + 2 * width)).min(scheduling::DEFAULT_MAX_BATCH).min(ROWS / 2)
}

/// Only two-token runs write checkpoints; their starts are at least two rows
/// apart even when interleaved with singletons.
pub(crate) fn replay_offset(packed: usize) -> usize {
    packed / 2 * RECURRENT
}

fn kv_len(j: usize, tokens: usize) -> usize {
    tokens * KV_WIDTHS[j % 3]
}

fn f32s(ctx: &MetalContext, n: usize) -> Result<Tensor> {
    Tensor::uninit(ctx, &[n], DType::F32)
}

/// Resident or streamed MXFP4 expert placement matching `mistral5::weights`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Placement {
    Resident,
    Cached(usize),
    Shared(usize),
}

impl Placement {
    fn plan(total: usize) -> Result<Self> {
        ensure!(total >= 10, "Nano needs at least ten expert slots");
        Ok(match total / MOE_LAYERS {
            512.. => Self::Resident,
            n @ 10.. => Self::Cached(n),
            _ => Self::Shared(total.min(ROWS * 10)),
        })
    }

    fn slots(self) -> usize {
        match self {
            Self::Resident => 512,
            Self::Cached(n) | Self::Shared(n) => n,
        }
    }

    fn rows(self) -> usize {
        (self.slots() / 10).min(ROWS)
    }
}

/// LRU order from oldest to newest. Reserve every hit in the batch before
/// filling misses. An I/O error leaves the victim slot invalid.
#[derive(Default)]
struct Slots {
    order: VecDeque<(u32, u32)>,
}

impl Slots {
    fn stage(
        &mut self,
        ids: &[u32],
        capacity: usize,
        mut load: impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<Vec<u32>> {
        ensure!(
            ids.len() <= capacity && ids.iter().all(|&i| i < 512),
            "invalid Nano selection"
        );
        let mut map = [None; 512];
        for &id in ids {
            if let Some(index) = self.order.iter().position(|&(e, _)| e == id) {
                let entry =
                    self.order.remove(index).context("missing cached expert")?;
                map[id as usize] = Some(entry.1);
                self.order.push_back(entry);
            }
        }
        ids.iter()
            .map(|&id| {
                let slot = &mut map[id as usize];
                if let Some(i) = *slot {
                    return Ok(i);
                }
                let next = if self.order.len() == capacity {
                    self.order.pop_front().context("empty expert cache")?.1
                } else {
                    self.order.len() as u32
                };
                if let Err(e) = load(next as usize, id as usize) {
                    // A partially filled slot cannot serve a later request.
                    self.order.clear();
                    return Err(e);
                }
                self.order.push_back((id, next));
                *slot = Some(next);
                Ok(next)
            })
            .collect()
    }
}

struct Bank {
    data: [Tensor; 4],
    disk: Vec<[TensorMeta; 4]>,
    cache: Option<RefCell<Slots>>,
}

impl Bank {
    fn allocate(ctx: &MetalContext, n: usize) -> Result<[Tensor; 4]> {
        let matrix = || Tensor::uninit(ctx, &[n, 4096 * 384], DType::I8);
        let scales = || Tensor::uninit(ctx, &[n, 4096 * 24], DType::I8);
        Ok([matrix()?, scales()?, matrix()?, scales()?])
    }

    fn load(
        l: &Loader<'_>,
        p: &str,
        slots: usize,
        staging: Option<&[Tensor; 4]>,
    ) -> Result<Self> {
        let mut bank = Self {
            data: match staging {
                Some(b) => b.clone(),
                None => Self::allocate(l.ctx, slots)?,
            },
            disk: Vec::new(),
            cache: (staging.is_none() && slots < 512).then(RefCell::default),
        };
        for id in 0..512 {
            let get = |name: &str, shape: &[usize]| {
                l.tensor(&format!("{p}.experts.{id}.{name}"), shape, Kind::U8)
            };
            let m = [
                get("w1.weight", &[4096, 384])?,
                get("w1.weight_scale", &[4096, 24])?,
                get("w2.weight", &[768, 2048])?,
                get("w2.weight_scale", &[768, 128])?,
            ];
            if slots < 512 {
                bank.disk.push(m);
            } else {
                bank.copy(id, &m)?;
            }
        }
        Ok(bank)
    }

    fn copy(&self, slot: usize, meta: &[TensorMeta; 4]) -> Result<()> {
        for (m, t) in meta.iter().zip(&self.data) {
            let n = m.byte_len();
            fill(&t.view(n * slot, &[n])?, m)?;
        }
        Ok(())
    }

    fn stage(&self, ids: &[u32]) -> Result<Vec<u32>> {
        let load = |slot, id: usize| self.copy(slot, &self.disk[id]);
        let cap = self.data[0].shape()[0];
        match &self.cache {
            Some(cache) => cache.borrow_mut().stage(ids, cap, load),
            None => Slots::default().stage(ids, cap, load),
        }
    }
}

struct ReadW {
    mix: Tensor,
    norm: Tensor,
}

struct ConnectionW {
    read: ReadW,
    write: Tensor,
    keep: Tensor,
}

struct GdpW {
    conv: [Tensor; 3],
    gate: Tensor,
    beta: Tensor,
    decay: Tensor,
    a: Tensor,
    dt: Tensor,
    norm: Tensor,
}

struct IndexerW {
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    q_norm: [Tensor; 2],
    k_norm: [Tensor; 2],
}

enum MixerW {
    Gdp(GdpW),
    Sparse(IndexerW),
}

struct ProjectionsW {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
}

struct AttentionW {
    conn: ConnectionW,
    proj: ProjectionsW,
    mixer: MixerW,
}

struct RoutedW {
    gate: Tensor,
    bias: Tensor,
    down: Tensor,
    norm: Tensor,
    up: Tensor,
    bank: Bank,
}

struct FfnW {
    conn: ConnectionW,
    w1: Tensor,
    w2: Tensor,
    routed: Option<(ReadW, RoutedW)>,
}

struct BlockW {
    attention: Option<AttentionW>,
    ffn: Option<FfnW>,
}

struct Weights {
    embedding: Tensor,
    blocks: Vec<BlockW>,
    readout: ReadW,
    output: Tensor,
}

struct Loader<'a> {
    ctx: &'a MetalContext,
    ck: Checkpoint,
}

fn fill(t: &Tensor, m: &TensorMeta) -> Result<()> {
    let mut f = File::open(m.shard())?;
    f.seek(SeekFrom::Start(m.start()))?;
    t.fill_from(&mut f)
}

impl Loader<'_> {
    fn tensor(&self, name: &str, dims: &[usize], kind: Kind) -> Result<TensorMeta> {
        let meta = self.ck.meta(name).with_context(|| format!("missing {name}"))?;
        ensure!(
            meta.shape == dims && meta.dtype == kind,
            "{name}: expected {kind:?} {dims:?}, found {:?} {:?}",
            meta.dtype,
            meta.shape
        );
        Ok(meta.clone())
    }

    fn bf(&self, name: &str, dims: &[usize]) -> Result<Tensor> {
        let m = self.tensor(name, dims, Kind::BF16)?;
        let t = Tensor::uninit(self.ctx, dims, DType::BF16)?;
        fill(&t, &m)?;
        Ok(t)
    }

    fn conn(&self, p: &str) -> Result<ConnectionW> {
        Ok(ConnectionW {
            read: ReadW {
                mix: self.bf(&format!("{p}_connection.reader.read_logit"), &[3])?,
                norm: self.bf(&format!("{p}_norm.weight"), &[DIM])?,
            },
            write: self.bf(&format!("{p}_connection.writer.write_logit"), &[3])?,
            keep: self
                .bf(&format!("{p}_connection.writer.discount.retention_logit"), &[3])?,
        })
    }

    fn projections(&self, p: &str, gdp: bool) -> Result<(ProjectionsW, MixerW)> {
        let get = |n: &str, s: &[usize]| self.bf(&format!("{p}.{n}"), s);
        let linear = |n: &str, rows| get(&format!("{n}.weight"), &[rows, DIM]);
        let norm = |n: &str, d| -> Result<_> {
            Ok([
                get(&format!("indexer.{n}.weight"), &[d])?,
                get(&format!("indexer.{n}.bias"), &[d])?,
            ])
        };
        let (q, k, v, out) =
            if gdp { (3072, 9216, 4608, 1536) } else { (4096, 256, 256, 4096) };
        let mixer = if gdp {
            MixerW::Gdp(GdpW {
                conv: [
                    get("q_conv1d.weight", &[q, 4])?,
                    get("k_conv1d.weight", &[k, 4])?,
                    get("v_conv1d.weight", &[v, 4])?,
                ],
                gate: linear("wo_gate", 1536)?,
                beta: linear("w_beta", 72)?,
                decay: linear("w_decay", 24)?,
                a: get("decay.A_log", &[24])?,
                dt: get("decay.dt_bias", &[24])?,
                norm: get("o_norm.weight", &[1536])?,
            })
        } else {
            MixerW::Sparse(IndexerW {
                q: linear("indexer.wq_b", 512)?,
                k: linear("indexer.wk", 128)?,
                weights: linear("indexer.weights_proj", 4)?,
                q_norm: norm("q_input_norm", DIM)?,
                k_norm: norm("k_norm", 128)?,
            })
        };
        Ok((
            ProjectionsW {
                q: linear("wq", q)?,
                k: linear("wk", k)?,
                v: linear("wv", v)?,
                out: get("wo.weight", &[DIM, out])?,
            },
            mixer,
        ))
    }

    fn attention(&self, i: usize, gdp: bool) -> Result<AttentionW> {
        let p = format!("layers.{i}.attention");
        let (proj, mixer) = self.projections(&p, gdp)?;
        Ok(AttentionW { conn: self.conn(&p)?, proj, mixer })
    }

    fn routed(
        &self,
        p: &str,
        slots: usize,
        staging: Option<&[Tensor; 4]>,
    ) -> Result<RoutedW> {
        let get = |n: &str, s: &[usize]| self.bf(&format!("{p}.{n}"), s);
        let bias = format!("{p}.router_biases");
        self.tensor(&bias, &[512], Kind::F32)?;
        Ok(RoutedW {
            gate: get("gate.weight", &[512, DIM])?,
            bias: Tensor::from_bytes(
                self.ctx,
                &self.ck.read(&bias)?,
                &[512],
                DType::F32,
            )?,
            down: get("routed_expert_down_proj.weight", &[768, DIM])?,
            norm: get("routed_expert_norm.weight", &[768])?,
            up: get("routed_expert_up_proj.weight", &[DIM, 768])?,
            bank: Bank::load(self, p, slots, staging)?,
        })
    }

    fn ffn(
        &self,
        i: usize,
        moe: bool,
        slots: usize,
        staging: Option<&[Tensor; 4]>,
    ) -> Result<FfnW> {
        let p = format!("layers.{i}");
        let get = |n: &str, s: &[usize]| self.bf(&format!("{p}.{n}"), s);
        let routed = if moe {
            Some((
                ReadW {
                    mix: get("shortcut_moe_reader.read_logit", &[3])?,
                    norm: get("shortcut_moe_pre_norm.weight", &[DIM])?,
                },
                self.routed(&p, slots, staging)?,
            ))
        } else {
            None
        };
        let (prefix, width) =
            if moe { ("shared_experts", 4096) } else { ("ffn.ffn", DENSE_FF) };
        Ok(FfnW {
            conn: self.conn(&format!("{p}.ffn"))?,
            routed,
            w1: get(&format!("{prefix}.w1.weight"), &[width, DIM])?,
            w2: get(&format!("{prefix}.w2.weight"), &[DIM, width])?,
        })
    }
}

impl Weights {
    fn load(ctx: &MetalContext, dir: &Path, placement: Placement) -> Result<Self> {
        let l = Loader {
            ctx,
            ck: Checkpoint::open_index(dir, "consolidated.safetensors.index.json")?,
        };
        let slots = placement.slots();
        let staging = matches!(placement, Placement::Shared(_))
            .then(|| Bank::allocate(ctx, slots))
            .transpose()?;
        let mut blocks = Vec::new();
        for (i, c) in PATTERN.bytes().enumerate() {
            if c == b'E' {
                continue;
            }
            let moe = PATTERN.as_bytes().get(i + 1) == Some(&b'E');
            blocks.push(BlockW {
                attention: (c != b'-')
                    .then(|| l.attention(i, c == b'M'))
                    .transpose()?,
                ffn: (moe || c == b'-')
                    .then(|| l.ffn(i, moe, slots, staging.as_ref()))
                    .transpose()?,
            });
        }
        Ok(Self {
            blocks,
            embedding: l.bf("tok_embeddings.weight", &[VOCAB, DIM])?,
            output: l.bf("output.weight", &[VOCAB, DIM])?,
            readout: ReadW {
                mix: l.bf("wide_residual_readout.read_logit", &[3])?,
                norm: l.bf("norm.weight", &[DIM])?,
            },
        })
    }
}

/// Host-resident snapshot of the 32 GDP recurrent states and conv histories.
#[derive(Clone)]
pub(crate) struct Mistral5GraphSnapshot {
    pos: usize,
    recurrent: Tensor,
}

impl Mistral5GraphSnapshot {
    /// Sequence position recorded by this snapshot.
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    /// Snapshot payload size in bytes.
    pub(crate) fn bytes(&self) -> usize {
        self.recurrent.byte_len()
    }

    /// Disk serialization segment layout matching
    /// [`Mistral5GraphState::live_layout`].
    pub(crate) fn layout(&self) -> Result<Vec<Segment>> {
        Ok(checkpoint::layout(self.pos, std::iter::once(&self.recurrent)))
    }
}

/// Per-session GDP recurrent state, sparse KV caches, and position cursor for
/// [`Mistral5GraphExec`].
pub(crate) struct Mistral5GraphState {
    pub(crate) pos: usize,
    pub(crate) capacity: usize,
    max_capacity: usize,
    recurrent: Tensor,
    kv: Vec<Tensor>,
}

impl Mistral5GraphState {
    /// Current sequence position.
    pub(crate) fn position(&self) -> usize {
        self.pos
    }

    /// Advances the position cursor after a committed GPU pass.
    pub(crate) fn advance(&mut self, n: usize) {
        self.pos += n;
    }

    /// Resets the recurrent state and position cursor to 0.
    pub(crate) fn reset(&mut self) -> Result<()> {
        self.recurrent.zero_fill();
        self.pos = 0;
        Ok(())
    }

    /// Total live GPU bytes owned by this state.
    pub(crate) fn bytes(&self) -> usize {
        self.recurrent.byte_len() + self.kv.len() / 3 * LAYER_BYTES * self.capacity
    }

    /// Grows sparse KV caches (doubling up to `max_capacity`) so at least
    /// `tokens` positions fit.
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
            "Mistral 5 Nano context exceeds {} tokens",
            self.max_capacity
        );
        let cap = tokens.max(self.capacity.saturating_mul(2)).min(self.max_capacity);
        if self.kv.is_empty() {
            let mut kv = Vec::with_capacity(KV_TENSORS);
            for j in 0..KV_TENSORS {
                kv.push(f32s(ctx, KV_WIDTHS[j % 3] * cap)?);
            }
            self.kv = kv;
        } else {
            for (j, slot) in self.kv.iter_mut().enumerate() {
                let width = KV_WIDTHS[j % 3];
                let buf = f32s(ctx, width * cap)?;
                if self.pos > 0 {
                    cache::copy_prefix(slot, &buf, kv_len(j, self.pos))?;
                }
                *slot = buf;
            }
        }
        self.capacity = cap;
        Ok(())
    }

    /// Captures a snapshot of all GDP recurrent states at `self.pos`.
    pub(crate) fn snapshot(&self, ctx: &MetalContext) -> Result<Mistral5GraphSnapshot> {
        Ok(Mistral5GraphSnapshot {
            pos: self.pos,
            recurrent: Tensor::from_bytes(
                ctx,
                self.recurrent.contents(),
                &[self.recurrent.numel()],
                DType::F32,
            )?,
        })
    }

    /// Restores the GDP recurrent states and position from `snapshot`.
    pub(crate) fn restore(
        &mut self,
        _ctx: &MetalContext,
        s: &Mistral5GraphSnapshot,
    ) -> Result<()> {
        ensure!(s.pos <= self.capacity, "snapshot exceeds cache");
        ensure!(
            s.recurrent.byte_len() == self.recurrent.byte_len(),
            "snapshot recurrent size {} != expected {}",
            s.recurrent.byte_len(),
            self.recurrent.byte_len()
        );
        self.recurrent.write_bytes(s.recurrent.contents())?;
        self.pos = s.pos;
        Ok(())
    }

    /// Disk serialization layout matching [`Mistral5GraphSnapshot::layout`].
    pub(crate) fn live_layout(&self) -> Result<Vec<Segment>> {
        Ok(checkpoint::layout(self.pos, std::iter::once(&self.recurrent)))
    }

    /// Visits sparse KV prefix rows for disk session tier persistence.
    pub(crate) fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        ensure!(written <= CONTEXT, "invalid Nano prefix length");
        ensure!(tokens <= written, "prefix tokens {tokens} exceeds written {written}");
        for (i, t) in self.kv.iter().enumerate() {
            let len = kv_len(i, tokens);
            visitor.rows(t, 0, len, kv_len(i, written) - len, 1)?;
        }
        Ok(())
    }

    /// Copies the first `tokens` sparse KV rows from `src` into `self`.
    pub(crate) fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        src: &Self,
        tokens: usize,
    ) -> Result<()> {
        ensure!(tokens <= src.pos, "prefix exceeds source");
        self.ensure_capacity(ctx, tokens)?;
        if tokens > 0 {
            for (j, (to, from)) in self.kv.iter().zip(&src.kv).enumerate() {
                cache::copy_prefix(from, to, kv_len(j, tokens))?;
            }
        }
        Ok(())
    }
}

/// Reusable per-step intermediates and batching I/O buffers for
/// [`Mistral5GraphExec`].
pub(crate) struct Mistral5GraphScratch {
    batch_replay: Option<Tensor>,
    pub(crate) next_token: Tensor,
    pub(crate) inputs: Tensor,
    pub(crate) logits: Tensor,
    pub(crate) batch_logits: Tensor,
    pub(crate) draws: Tensor,
    pub(crate) session_samplers: Vec<SamplerScratch>,
    pub(crate) sampler: SamplerScratch,
    wide: Tensor,
    x: Tensor,
    update: Tensor,
    shortcut: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    gate: Tensor,
    beta: Tensor,
    decay: Tensor,
    mixed: Tensor,
    iq: Tensor,
    ik: Tensor,
    iw: Tensor,
    scores: Tensor,
    selected: Tensor,
    router: Tensor,
    ids: Tensor,
    weights: Tensor,
    latent: Tensor,
    mid: Tensor,
    expert: Tensor,
    groups: Tensor,
    split: Option<Tensor>,
    routed: Tensor,
}

impl Mistral5GraphScratch {
    /// Active sampler scratch.
    #[allow(dead_code)]
    pub(crate) fn sampler(&self) -> &SamplerScratch {
        &self.sampler
    }

    /// Resets penalty counts on the active sampler.
    pub(crate) fn begin_request(&self) {
        self.sampler.reset_counts();
    }

    /// Optional replay checkpoint region borrowed from unused prefill scratch.
    #[allow(dead_code)]
    pub(crate) fn batch_replay(&self) -> Option<&Tensor> {
        self.batch_replay.as_ref()
    }
}

/// Scratch wrapper implementing [`rows::BatchScratch`] for continuous batching
/// through [`rows::DeviceGraph`].
pub(crate) struct Mistral5GraphBatchScratch {
    pub(crate) scratch: Mistral5GraphScratch,
}

impl Mistral5GraphBatchScratch {
    /// Allocates batching scratch sized for `exec` and `capacity` tokens.
    pub(crate) fn new(
        ctx: &MetalContext,
        exec: &Mistral5GraphExec,
        capacity: usize,
    ) -> Result<Self> {
        Ok(Self { scratch: exec.new_scratch(ctx, capacity)? })
    }

    /// Shared I/O buffers used by [`rows::DeviceGraph`].
    pub(crate) fn buffers(&self) -> rows::Buffers<'_> {
        rows::Buffers {
            tokens: &self.scratch.inputs,
            logits: &self.scratch.batch_logits,
            draws: &self.scratch.draws,
        }
    }

    /// Persistent sampler for batch slot `slot`, if allocated.
    pub(crate) fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        self.scratch.session_samplers.get(slot)
    }

    /// Ensures `slots` persistent session samplers exist.
    pub(crate) fn resize_session_slots(
        &mut self,
        ctx: &MetalContext,
        _exec: &Mistral5GraphExec,
        slots: usize,
    ) -> Result<()> {
        scheduling::resize_slots(&mut self.scratch.session_samplers, slots, || {
            SamplerScratch::new(ctx, VOCAB)
        })
    }

    /// Moves sampler penalty counts between the engine slot and a batch slot.
    pub(crate) fn move_sampler_counts(
        &mut self,
        ctx: &MetalContext,
        exec: &Mistral5GraphExec,
        from: CountsSlot,
        to: CountsSlot,
    ) -> Result<()> {
        if let CountsSlot::Batch(i) = to
            && self.scratch.session_samplers.get(i).is_none()
            && i < exec.max_batch_rows()
        {
            self.resize_session_slots(ctx, exec, i + 1)?;
        }
        scheduling::swap_session_sampler(
            &mut self.scratch.sampler,
            &mut self.scratch.session_samplers,
            from,
            to,
        )
    }
}

impl rows::BatchScratch for Mistral5GraphBatchScratch {
    fn buffers(&self) -> rows::Buffers<'_> {
        Mistral5GraphBatchScratch::buffers(self)
    }

    fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        Mistral5GraphBatchScratch::sampler_at(self, slot)
    }
}

#[derive(Clone, Copy)]
struct ExecRun<'a> {
    state: &'a Mistral5GraphState,
    offset: usize,
    len: usize,
}

impl ExecRun<'_> {
    fn packed<'a>(&self, t: &'a Tensor, width: usize) -> Result<Cow<'a, Tensor>> {
        if self.offset == 0 {
            Ok(Cow::Borrowed(t))
        } else {
            Ok(Cow::Owned(t.view(self.offset * width, &[self.len * width])?))
        }
    }
}

struct ExecLayout<'a> {
    runs: Vec<ExecRun<'a>>,
    total_len: usize,
    sessions: bool,
    blocks: bool,
}

impl<'a> ExecLayout<'a> {
    fn sequence(state: &'a Mistral5GraphState, len: usize) -> Self {
        Self {
            runs: vec![ExecRun { state, offset: 0, len }],
            total_len: len,
            sessions: false,
            blocks: false,
        }
    }

    fn from_rows_layout(layout: &Layout<'a, Mistral5GraphState>) -> Self {
        Self {
            runs: layout
                .runs()
                .map(|r| ExecRun { state: r.state, offset: r.offset, len: r.len })
                .collect(),
            total_len: layout.len(),
            sessions: matches!(layout, Layout::Sessions(_)),
            blocks: matches!(layout, Layout::Blocks(_)),
        }
    }

    fn len(&self) -> usize {
        self.total_len
    }

    fn runs(&self) -> impl Iterator<Item = ExecRun<'a>> + Clone + '_ {
        self.runs.iter().copied()
    }
}

struct Graph<'a> {
    split: Option<Tensor>,
    ctx: &'a MetalContext,
    pass: ComputePass<'a>,
    rows: usize,
}

impl Graph<'_> {
    fn run(
        &self,
        name: &'static str,
        t: &[&Tensor],
        params: &[usize],
        groups: (usize, usize),
        threads: usize,
    ) -> Result<()> {
        self.dispatch(name, t, params, (groups.0, groups.1, self.rows), threads)
    }

    fn dispatch(
        &self,
        name: &'static str,
        t: &[&Tensor],
        params: &[usize],
        groups: (usize, usize, usize),
        threads: usize,
    ) -> Result<()> {
        let pipeline = self.ctx.pipeline(name, "", MslVersion::V3_1)?;
        let buffers: Vec<_> = t.iter().map(|v| v.binding()).collect();
        let args: Vec<_> = params.iter().map(|&v| Param::U32(v as u32)).collect();
        self.pass.dispatch_with(
            &pipeline,
            &buffers,
            &args,
            Grid::Threadgroups { groups, threadgroup: (threads, 1, 1) },
        )
    }

    fn split_input(&self, x: &Tensor, split: &Tensor, elements: usize) -> Result<()> {
        ensure!(
            split.numel() >= elements && x.numel() >= elements,
            "Nano split scratch too small"
        );
        let size = elements / 4;
        self.dispatch(
            "nano_split",
            &[x, split],
            &[size],
            (size.div_ceil(256), 1, 1),
            256,
        )
    }

    fn mx_experts(
        &self,
        b: &[Tensor; 4],
        ids: &Tensor,
        groups: &Tensor,
        split: &Tensor,
        buffers: [&Tensor; 3],
    ) -> Result<()> {
        let [latent, mid, expert] = buffers;
        let slots = self.rows * 10;
        let tiles = slots.min(512 + slots.saturating_sub(512) / 16);
        ensure!(groups.numel() >= 4 + 20 * tiles, "Nano route scratch too small");
        self.dispatch("nano_group16", &[ids, groups], &[slots], (1, 1, 1), 256)?;
        self.split_input(latent, split, self.rows * 768)?;
        if nano_mx_fast() {
            self.dispatch(
                "nano_mx_fast",
                &[&b[0], &b[1], groups, split, mid],
                &[768, self.rows],
                (16, tiles, 1),
                128,
            )?;
            self.split_input(mid, split, slots * 4096)?;
            self.dispatch(
                "nano_mx_fast",
                &[&b[2], &b[3], groups, split, expert],
                &[4096, slots],
                (3, tiles, 1),
                128,
            )
        } else {
            self.dispatch(
                "nano_mx",
                &[&b[0], &b[1], groups, split, mid],
                &[768, self.rows],
                (64, tiles, 1),
                32,
            )?;
            self.split_input(mid, split, slots * 4096)?;
            self.dispatch(
                "nano_mx",
                &[&b[2], &b[3], groups, split, expert],
                &[4096, slots],
                (12, tiles, 1),
                32,
            )
        }
    }

    fn linear(&self, w: &Tensor, x: &Tensor, y: &Tensor, activate: bool) -> Result<()> {
        self.linear_rows(w, x, y, activate, self.rows)
    }

    fn linear_rows(
        &self,
        w: &Tensor,
        x: &Tensor,
        y: &Tensor,
        activate: bool,
        rows: usize,
    ) -> Result<()> {
        let (n, k) = (w.shape()[0], w.shape()[1]);
        ensure!(
            (1..=MAX_PREFILL_ROWS).contains(&rows)
                && x.numel() >= k * rows
                && y.numel() >= n * rows
                && n.is_multiple_of(4)
                && k.is_multiple_of(4),
            "invalid Nano projection"
        );
        if rows >= 32
            && n.is_multiple_of(64)
            && k.is_multiple_of(64)
            && let Some(split) = &self.split
        {
            self.split_input(x, split, k * rows)?;
            return self.dispatch(
                "nano_matrix",
                &[w, split, y],
                &[k, activate as usize, rows],
                (rows.div_ceil(32), n / 64, 1),
                32,
            );
        }
        if rows == 1 {
            let (name, param5, gx) = match nano_linear_r(self.ctx) {
                2 => ("nano_linear_r2", n, n.min(131072).div_ceil(8)),
                4 => ("nano_linear_r4", n, n.min(131072).div_ceil(16)),
                _ => ("nano_linear", rows, n.min(131072) / 4),
            };
            return self.dispatch(
                name,
                &[w, x, y],
                &[k, activate as usize, param5],
                (gx, n.div_ceil(131072), 1),
                128,
            );
        }
        self.dispatch(
            match rows {
                2 => "nano_linear2",
                3 => "nano_linear3",
                4 => "nano_linear4",
                5..=8 => "nano_linear8",
                9..=16 => "nano_linear16",
                _ => "nano_linear_wide",
            },
            &[w, x, y],
            &[k, activate as usize, rows],
            (
                n.min(131072) / 4,
                n.div_ceil(131072),
                if rows > 16 { rows.div_ceil(8) } else { 1 },
            ),
            128,
        )
    }

    fn read(&self, s: &Mistral5GraphScratch, r: &ReadW, dst: &Tensor) -> Result<()> {
        self.run("nano_read", &[&s.wide, &r.mix, &r.norm, dst], &[], (1, 1), 256)
    }

    fn write(
        &self,
        s: &Mistral5GraphScratch,
        c: &ConnectionW,
        routed: bool,
    ) -> Result<()> {
        self.run(
            "nano_write",
            &[&s.wide, &s.update, &s.routed, &c.write, &c.keep],
            &[routed as usize],
            (12, 1),
            256,
        )
    }

    fn gdp_inputs(
        &self,
        s: &Mistral5GraphScratch,
        a: &ProjectionsW,
        m: &GdpW,
    ) -> Result<()> {
        if self.rows <= 4 {
            let (name, gx) = if self.rows == 1 {
                match nano_gdp_r(self.ctx) {
                    2 => ("nano_gdp_proj1_r2", 18528 / 8),
                    4 => ("nano_gdp_proj1_r4", 18528 / 16),
                    _ => ("nano_gdp_proj1", 18528 / 4),
                }
            } else {
                let names = ["nano_gdp_proj2", "nano_gdp_proj3", "nano_gdp_proj4"];
                (names[self.rows - 2], 18528 / 4)
            };
            return self.dispatch(
                name,
                &[
                    &s.x, &a.q, &a.k, &a.v, &m.gate, &m.beta, &m.decay, &s.q, &s.k,
                    &s.v, &s.gate, &s.beta, &s.decay,
                ],
                &[],
                (gx, 1, 1),
                128,
            );
        }
        self.linear(&a.q, &s.x, &s.q, false)?;
        self.linear(&a.k, &s.x, &s.k, false)?;
        self.linear(&a.v, &s.x, &s.v, false)?;
        self.linear(&m.gate, &s.x, &s.gate, false)?;
        self.linear(&m.beta, &s.x, &s.beta, false)?;
        self.linear(&m.decay, &s.x, &s.decay, false)
    }

    fn gdp(
        &self,
        s: &Mistral5GraphScratch,
        g: &GdpW,
        layout: &ExecLayout<'_>,
        slot: usize,
        replay: Option<&Tensor>,
        route: Option<&RoutedW>,
    ) -> Result<()> {
        self.pass.memory_barrier()?;
        if let Some(r) = route {
            self.pick_experts(s, r)?;
        }
        let offset = slot * GDP_WORDS;
        for run in layout.runs() {
            let state = &run.state.recurrent;
            let mut history = offset + 24 * 64 * 128;
            for (x, w) in [&s.q, &s.k, &s.v].into_iter().zip(&g.conv) {
                let n = w.shape()[0];
                let x = run.packed(x, n)?;
                let hist = state.view(history, &[n * 3])?;
                let grid = (n / 256, 1, 1);
                if let Some(buf) = replay.filter(|_| run.len > 1) {
                    let checkpoints = buf.view(
                        replay_offset(run.offset) + history,
                        &[(run.len - 2) * RECURRENT + n * 3],
                    )?;
                    self.dispatch(
                        "nano_conv_verify",
                        &[&x, w, &hist, &checkpoints],
                        &[run.len, RECURRENT],
                        grid,
                        256,
                    )?;
                } else {
                    self.dispatch("nano_conv", &[&x, w, &hist], &[run.len], grid, 256)?;
                }
                history += n * 3;
            }
        }
        self.pass.memory_barrier()?;
        if let Some(r) = route {
            self.expert_first(s, r)?;
        }
        for run in layout.runs() {
            let matrix = run.state.recurrent.view(offset, &[24 * 64 * 128])?;
            let mut tensors: [&Tensor; 11] = [
                &*run.packed(&s.q, 3072)?,
                &*run.packed(&s.k, 9216)?,
                &*run.packed(&s.v, 4608)?,
                &*run.packed(&s.beta, 72)?,
                &*run.packed(&s.decay, 24)?,
                &g.a,
                &g.dt,
                &*run.packed(&s.gate, 1536)?,
                &matrix,
                &*run.packed(&s.mixed, 1536)?,
                &matrix,
            ];
            if let Some(buf) = replay.filter(|_| run.len > 1) {
                let checkpoints = buf.view(
                    replay_offset(run.offset) + offset,
                    &[(run.len - 2) * RECURRENT + matrix.numel()],
                )?;
                tensors[10] = &checkpoints;
                self.dispatch(
                    "nano_gdp_verify",
                    &tensors,
                    &[run.len, RECURRENT],
                    (384, 1, 1),
                    128,
                )?;
            } else {
                self.dispatch(
                    "nano_gdp",
                    &tensors[..10],
                    &[run.len],
                    (384, 1, 1),
                    128,
                )?;
            }
        }
        self.pass.memory_barrier()?;
        if let Some(r) = route {
            self.expert_second(s, r)?;
        }
        self.run("nano_gate_norm", &[&s.mixed, &g.norm], &[], (24, 1), 32)
    }

    fn append_kv(
        &self,
        s: &Mistral5GraphScratch,
        idx: &IndexerW,
        layout: &ExecLayout<'_>,
        slot: usize,
        a: &ProjectionsW,
    ) -> Result<()> {
        for run in layout.runs() {
            let kv = &run.state.kv[slot * 3..];
            let pos = run.state.pos;
            let x = run.packed(&s.x, DIM)?;
            for (w, dst) in [(&a.k, &kv[0]), (&a.v, &kv[1])] {
                self.linear_rows(
                    w,
                    &x,
                    &dst.view(pos * 256, &[run.len * 256])?,
                    false,
                    run.len,
                )?;
            }
        }
        self.linear(&idx.k, &s.x, &s.ik, false)?;
        self.pass.memory_barrier()?;
        for run in layout.runs() {
            let kv = &run.state.kv[slot * 3..];
            let pos = run.state.pos;
            self.dispatch(
                "nano_norm",
                &[
                    &*run.packed(&s.ik, 128)?,
                    &idx.k_norm[0],
                    &idx.k_norm[1],
                    &kv[2].view(pos * 128, &[run.len * 128])?,
                ],
                &[128, 1],
                (1, 1, run.len),
                256,
            )?;
        }
        Ok(())
    }

    fn sparse(
        &self,
        s: &Mistral5GraphScratch,
        idx: &IndexerW,
        layout: &ExecLayout<'_>,
        slot: usize,
        a: &ProjectionsW,
        route: Option<&RoutedW>,
    ) -> Result<()> {
        self.append_kv(s, idx, layout, slot, a)?;
        if let Some(r) = route {
            self.pick_experts(s, r)?;
        }
        let indexed = layout.runs().any(|run| run.state.pos + run.len > 2048);
        if indexed {
            self.run(
                "nano_norm",
                &[&s.x, &idx.q_norm[0], &idx.q_norm[1], &s.update],
                &[DIM, 1],
                (1, 1),
                256,
            )?;
        }
        self.pass.memory_barrier()?;
        if let Some(r) = route {
            self.expert_first(s, r)?;
        }
        if indexed {
            self.linear(&idx.q, &s.update, &s.iq, false)?;
            self.linear(&idx.weights, &s.x, &s.iw, false)?;
            self.pass.memory_barrier()?;
            if let Some(r) = route {
                self.expert_second(s, r)?;
            }
            for first in (0..self.rows).step_by(SCORE_ROWS) {
                let active = || {
                    layout.runs().filter_map(|run| {
                        if first >= run.len {
                            return None;
                        }
                        let kv = &run.state.kv[slot * 3..];
                        let pos = run.state.pos;
                        let rows = (run.len - first).min(SCORE_ROWS);
                        let end = pos + first + rows;
                        (end > 2048).then_some((run, kv, pos + first + 1, rows, end))
                    })
                };
                let mut any = false;
                for (run, kv, n, rows, end) in active() {
                    any = true;
                    let off = run.offset + first;
                    let iq = s.iq.view(off * 512, &[rows * 512])?;
                    let iw = s.iw.view(off * 4, &[rows * 4])?;
                    self.dispatch(
                        "nano_scores",
                        &[&kv[2], &iq, &iw, &*run.packed(&s.scores, CONTEXT)?],
                        &[n],
                        (end.div_ceil(8).min(32768), end.div_ceil(262144), rows),
                        256,
                    )?;
                }
                if !any {
                    continue;
                }
                self.pass.memory_barrier()?;
                for (run, _, n, rows, _) in active() {
                    let selected =
                        s.selected.view((first + run.offset) * 2048, &[rows * 2048])?;
                    self.dispatch(
                        "nano_select",
                        &[&*run.packed(&s.scores, CONTEXT)?, &selected],
                        &[n],
                        (1, 1, rows),
                        256,
                    )?;
                }
                self.pass.memory_barrier()?;
            }
        }
        for run in layout.runs() {
            let kv = &run.state.kv[slot * 3..];
            let pos = run.state.pos;
            self.dispatch(
                "nano_mqa",
                &[
                    &*run.packed(&s.q, 4096)?,
                    &kv[0],
                    &kv[1],
                    &*run.packed(&s.selected, 2048)?,
                    &*run.packed(&s.mixed, 4096)?,
                ],
                &[pos + 1],
                (16, 1, run.len),
                256,
            )?;
        }
        if !indexed && let Some(r) = route {
            self.pass.memory_barrier()?;
            self.expert_second(s, r)?;
        }
        Ok(())
    }

    fn pick_experts(&self, s: &Mistral5GraphScratch, r: &RoutedW) -> Result<()> {
        self.run(
            "nano_route",
            &[&s.router, &r.bias, &s.ids, &s.weights],
            &[],
            (1, 1),
            32,
        )
    }

    fn expert_first(&self, s: &Mistral5GraphScratch, r: &RoutedW) -> Result<()> {
        let b = &r.bank.data;
        let (name, row_r) = match nano_expert_r() {
            2 => ("nano_expert_r2", 2),
            4 => ("nano_expert_r4", 4),
            _ => ("nano_expert", 1),
        };
        self.run(
            name,
            &[&b[0], &b[1], &s.ids, &s.latent, &s.mid],
            &[768],
            (1024 / row_r, 10),
            128,
        )
    }

    fn expert_second(&self, s: &Mistral5GraphScratch, r: &RoutedW) -> Result<()> {
        let b = &r.bank.data;
        let (name, row_r) = match nano_expert_r() {
            2 => ("nano_expert_r2", 2),
            4 => ("nano_expert_r4", 4),
            _ => ("nano_expert", 1),
        };
        self.run(
            name,
            &[&b[2], &b[3], &s.ids, &s.mid, &s.expert],
            &[4096],
            (192 / row_r, 10),
            128,
        )
    }

    fn combine(&self, s: &Mistral5GraphScratch) -> Result<()> {
        self.run("nano_combine", &[&s.expert, &s.weights, &s.latent], &[], (3, 1), 256)
    }

    fn routed_norm(&self, s: &Mistral5GraphScratch, r: &RoutedW) -> Result<()> {
        self.run(
            "nano_norm",
            &[&s.latent, &r.norm, &r.norm, &s.latent],
            &[768, 0],
            (1, 1),
            256,
        )
    }

    fn route(
        &mut self,
        s: &Mistral5GraphScratch,
        r: &RoutedW,
        stream: bool,
    ) -> Result<()> {
        self.linear(&r.gate, &s.shortcut, &s.router, false)?;
        self.pick_experts(s, r)?;
        if stream {
            let completed = std::mem::replace(&mut self.pass, self.ctx.begin()?);
            completed.commit_wait()?;
            let ids = s.ids.view(0, &[self.rows * 10])?;
            let slots = r.bank.stage(&ids.to_u32()?)?;
            ids.write_bytes(bytemuck::cast_slice(&slots))?;
        }
        self.linear(&r.down, &s.shortcut, &s.latent, false)?;
        let b = &r.bank.data;
        let grouped =
            self.rows >= 32 && self.ctx.max_workgroup_shared_memory() >= 24 * 1024;
        if grouped
            && self.rows >= 128
            && let Some(split) = &self.split
        {
            self.mx_experts(
                b,
                &s.ids,
                &s.groups,
                split,
                [&s.latent, &s.mid, &s.expert],
            )?;
        } else if grouped {
            self.dispatch(
                "nano_group",
                &[&s.ids, &s.groups],
                &[self.rows * 10],
                (1, 1, 1),
                256,
            )?;
            self.dispatch(
                "nano_grouped",
                &[&b[0], &b[1], &s.groups, &s.latent, &s.mid],
                &[768],
                (1024, 256, 1),
                128,
            )?;
            self.dispatch(
                "nano_grouped",
                &[&b[2], &b[3], &s.groups, &s.mid, &s.expert],
                &[4096],
                (192, 256, 1),
                128,
            )?;
        } else {
            self.expert_first(s, r)?;
            self.expert_second(s, r)?;
        }
        self.combine(s)?;
        self.routed_norm(s, r)?;
        self.linear(&r.up, &s.latent, &s.routed, false)
    }
}

/// Standalone Mistral 5 Nano execution engine driven by a validated
/// [`ModelGraphSpec`].
pub(crate) struct Mistral5GraphExec {
    w: Weights,
    prefill_rows: usize,
    matrix: bool,
    placement: Placement,
    buffers: Vec<Buffer>,
    context: usize,
    format: String,
}

impl Mistral5GraphExec {
    /// Opens and loads a Mistral 5 Nano checkpoint directory using the
    /// validated [`ModelGraphSpec`].
    pub(crate) fn load_dir(
        ctx: &MetalContext,
        dir: &Path,
        spec: &ModelGraphSpec,
        max_seq: usize,
    ) -> Result<Self> {
        ensure!(
            spec.arch_family == ARCH,
            "Mistral5GraphExec expected arch_family {ARCH:?}, got {:?}",
            spec.arch_family
        );
        ensure!(
            spec.dims.vocab_size == VOCAB
                && spec.dims.hidden_size == DIM
                && spec.dims.num_layers == PATTERN.len()
                && spec.dims.num_attention_heads == N_HEADS
                && spec.dims.num_key_value_heads == N_KV_HEADS
                && spec.dims.head_dim == HEAD_DIM
                && spec.dims.intermediate_size == DENSE_FF
                && !spec.dims.tie_word_embeddings
                && spec.layer_schedule.len() == PATTERN.len(),
            "Mistral5GraphExec spec dimensions do not match Mistral 5 Nano"
        );
        ensure!(
            candidate(dir),
            "{} is not a Mistral 5 Nano checkpoint directory (expected params.json without config.json)",
            dir.display()
        );
        config(dir)?;

        let budget = ctx.heap_budget().unwrap_or(ctx.recommended_working_set() as u64);
        let fixed = (RECURRENT * 4) as u64;
        ensure!(
            budget >= 11_000_000_000,
            "Mistral 5 Nano needs at least 11 GB even with streamed experts"
        );
        // Reserve only a modest session slice when choosing expert placement so
        // passing the 1M architectural max_seq does not starve M4 LRU caches.
        let reserve_tokens = max_seq.min(4096);
        let session_fit = fixed + (reserve_tokens * TOKEN_BYTES) as u64;
        let fit = if budget >= 60_000_000_000u64.max(58_000_000_000 + session_fit) {
            MOE_LAYERS * 512
        } else {
            let target = budget
                .min(ctx.recommended_working_set().saturating_sub(6 << 30) as u64);
            ((target.saturating_sub(10_500_000_000 + session_fit) / EXPERT_BYTES)
                as usize)
                .clamp(ROWS * 10, MOE_LAYERS * 512 - 1)
        };
        let slots = std::env::var("LILY_EXPERT_SLOTS")
            .ok()
            .map(|s| s.parse::<usize>())
            .transpose()?
            .unwrap_or(fit);
        let placement = Placement::plan(slots.min(fit))?;
        eprintln!("Mistral 5 Nano (graph IR): BF16 and MXFP4, experts {placement:?}");

        let mut hash = sha256::Sha256::new();
        for name in
            ["params.json", "consolidated.safetensors.index.json", "tekken.json"]
        {
            hash.update(&std::fs::read(dir.join(name))?);
        }
        let mut format =
            format!("mistral5-nano-f32-v1-{}", sha256::hex(&hash.finish()));

        let recording = ctx.record_buffers()?;
        let w = Weights::load(ctx, dir, placement)?;
        let buffers = recording.finish();

        let reserve = fixed + (64 << 20);
        let free = budget.saturating_sub(ctx.current_allocated() as u64 + reserve);
        let session_reserve = (reserve_tokens.max(4) * TOKEN_BYTES) as u64;
        let spare = free.saturating_sub(session_reserve);
        let wide = matrix_enabled(
            ctx.matrix_units(),
            std::env::var("LILY_NANO_MATRIX").ok().as_deref(),
        );
        let prefill_rows = if placement == Placement::Resident {
            gpu_width(wide, spare, env_usize("LILY_PREFILL_CHUNK"))
        } else {
            placement.rows()
        };
        let matrix = prefill_rows >= 32 && wide;
        if matrix {
            format.push_str(&format!("-split-after-first-v1-{prefill_rows}"));
        }
        eprintln!(
            "Mistral 5 Nano (graph IR): prefill {prefill_rows} rows, split BF16 {matrix}"
        );
        let scratch_bytes = extra_scratch(prefill_rows);
        let available = budget
            .saturating_sub(ctx.current_allocated() as u64 + reserve + scratch_bytes);
        let context =
            max_seq.max(1).min(CONTEXT).min((available / TOKEN_BYTES as u64) as usize);
        ensure!(context >= 4, "no room for a Nano session");

        Ok(Self { w, prefill_rows, matrix, placement, buffers, context, format })
    }

    /// Vocabulary size (`262144`).
    pub(crate) fn vocab_size(&self) -> usize {
        VOCAB
    }

    /// Maximum sequence length served by this executor.
    pub(crate) fn max_seq(&self) -> usize {
        self.context
    }

    /// Stop / EOS token IDs.
    pub(crate) fn eos_token_ids(&self) -> Vec<u32> {
        vec![EOS_TOKEN_ID]
    }

    /// Prompt prefill chunk size.
    pub(crate) fn prefill_rows(&self) -> usize {
        self.prefill_rows
    }

    /// Name of the KV cache precision (`"f32"`).
    pub(crate) fn kv_format_name(&self) -> &'static str {
        "f32"
    }

    /// Whether all routed experts are resident in GPU memory.
    #[allow(dead_code)]
    pub(crate) fn is_resident(&self) -> bool {
        self.placement == Placement::Resident
    }

    /// Streaming steps submit intermediate passes and cannot pipeline decode.
    pub(crate) fn uses_adaptive_decode(&self) -> bool {
        self.placement != Placement::Resident
    }

    /// Borrowed references to every resident GPU weight buffer.
    #[allow(dead_code)]
    pub(crate) fn weight_buffers(&self) -> Vec<&GpuBuffer> {
        self.buffers.iter().map(Rc::as_ref).collect()
    }

    /// Owned `Rc` handles to every resident GPU weight buffer.
    pub(crate) fn weight_buffer_handles(&self) -> Vec<Buffer> {
        self.buffers.clone()
    }

    /// Sparse F32 K/V/indexer-K bytes per token across the 8 sparse layers.
    pub(crate) fn bytes_per_token(&self) -> usize {
        TOKEN_BYTES
    }

    /// Cache budget floor for one session (two recurrent copies plus 4K KV).
    pub(crate) fn cache_budget_floor(&self) -> usize {
        2 * RECURRENT * 4 + 4096 * TOKEN_BYTES
    }

    /// Total GPU bytes for one session of `capacity` tokens with `checkpoints`
    /// recurrent snapshots.
    pub(crate) fn session_bytes(&self, capacity: usize, checkpoints: usize) -> usize {
        capacity.saturating_mul(TOKEN_BYTES).saturating_add(
            1usize.saturating_add(checkpoints).saturating_mul(RECURRENT * 4),
        )
    }

    /// Peak memory reserve required when rotating sessions up to `max_seq`.
    #[allow(dead_code)]
    pub(crate) fn rotation_reserve(&self, max_seq: usize) -> usize {
        self.rotation_reserve_with_checkpoints(
            max_seq,
            crate::serve::CHECKPOINTS_PER_SESSION
                + crate::serve::DECODE_CHECKPOINTS_PER_SESSION,
        )
    }

    /// Peak memory reserve for session rotation with an explicit checkpoint count.
    pub(crate) fn rotation_reserve_with_checkpoints(
        &self,
        max_seq: usize,
        checkpoints: usize,
    ) -> usize {
        let cap_limit = self.context;
        let capacity =
            max_seq.saturating_add(ROWS).saturating_mul(2).max(64).min(cap_limit);
        // `ensure_capacity` replaces KV tensors one at a time; peak extra is
        // the widest single tensor (`256 * F32 * capacity`).
        let widest_kv = 256 * 4 * capacity;
        self.session_bytes(capacity, checkpoints).saturating_add(widest_kv)
    }

    /// Maximum rows allowed in a continuous-batching pass.
    pub(crate) fn max_batch_rows(&self) -> usize {
        if self.placement == Placement::Resident {
            scheduling::DEFAULT_MAX_BATCH
        } else {
            0
        }
    }

    /// Persistence format tag binding disk snapshots to this checkpoint and
    /// matrix-prefill configuration.
    pub(crate) fn persistence_format(&self) -> String {
        self.format.clone()
    }

    /// Reads a serialized [`Mistral5GraphSnapshot`] from `r`, validating
    /// position bounds and trailing EOF.
    pub(crate) fn read_snapshot(
        &self,
        ctx: &MetalContext,
        r: &mut dyn IoRead,
    ) -> Result<Mistral5GraphSnapshot> {
        let pos = checkpoint::read_position(r, CONTEXT)?;
        let recurrent = checkpoint::read_tensor(ctx, r, RECURRENT, DType::F32)?;
        expect_layout_end(r, "Mistral5 graph snapshot")?;
        Ok(Mistral5GraphSnapshot { pos, recurrent })
    }

    /// Allocates a new session state sized for `capacity` tokens.
    pub(crate) fn new_state(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Mistral5GraphState> {
        let max_capacity = self.context;
        let mut state = Mistral5GraphState {
            pos: 0,
            capacity: 0,
            max_capacity,
            recurrent: Tensor::zeros(ctx, &[RECURRENT], DType::F32)?,
            kv: Vec::new(),
        };
        state.ensure_capacity(ctx, capacity.max(1).min(max_capacity))?;
        Ok(state)
    }

    /// Allocates reusable scratch buffers sized for this executor's prefill
    /// width and continuous batching slots.
    pub(crate) fn new_scratch(
        &self,
        ctx: &MetalContext,
        _capacity: usize,
    ) -> Result<Mistral5GraphScratch> {
        let rows = ROWS.max(self.prefill_rows);
        let f = |n| f32s(ctx, rows * n);
        let u = |n| Tensor::zeros(ctx, &[n], DType::U32);
        let split = self.matrix.then(|| f(SPLIT_WORDS)).transpose()?;
        let score_words = rows.min(SCORE_ROWS) * CONTEXT;
        let scores = match &split {
            Some(buf) if buf.numel() >= score_words => buf.view(0, &[score_words])?,
            _ => f32s(ctx, score_words)?,
        };
        let mid = f(EXPERT_WIDTH)?;
        let slots = self.max_batch_rows();
        let mut outputs = slots.max(1);
        let mut batch_replay = None;
        if slots > 1 {
            for (buf, width) in [(&mid, EXPERT_WIDTH), (&scores, CONTEXT)] {
                let n = replay_slots(buf.numel(), width);
                if n >= 2 && 2 * n >= outputs {
                    outputs = 2 * n;
                    batch_replay = Some(buf.view(outputs * width, &[n * RECURRENT])?);
                }
            }
        }
        let batch_logits = f32s(ctx, outputs * VOCAB)?;
        Ok(Mistral5GraphScratch {
            batch_replay,
            next_token: u(2)?,
            inputs: u(rows)?,
            logits: batch_logits.view(0, &[VOCAB])?,
            batch_logits,
            draws: u(outputs)?,
            session_samplers: Vec::new(),
            sampler: SamplerScratch::new(ctx, VOCAB)?,
            wide: f(9216)?,
            x: f(DIM)?,
            update: f(DIM)?,
            shortcut: f(DIM)?,
            q: f(4096)?,
            k: f(9216)?,
            v: f(4608)?,
            gate: f(1536)?,
            beta: f(72)?,
            decay: f(24)?,
            mixed: f(4096)?,
            iq: f(512)?,
            ik: f(128)?,
            iw: f(4)?,
            scores,
            selected: u(rows * 2048)?,
            router: f(512)?,
            ids: u(rows * 10)?,
            weights: f(10)?,
            latent: f(768)?,
            mid,
            expert: f(7680)?,
            groups: u(rows * 10 * 20 + 4)?,
            split,
            routed: f(DIM)?,
        })
    }

    /// Allocates a continuous-batching scratch wrapper for `rows::DeviceGraph`.
    pub(crate) fn new_batch_scratch(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Mistral5GraphBatchScratch> {
        Mistral5GraphBatchScratch::new(ctx, self, capacity)
    }

    /// Feeds prompt `tokens` in chunks of [`Self::prefill_rows`], advancing
    /// `state.pos`. Returns the last row's logits when `logits` is true.
    pub(crate) fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut Mistral5GraphState,
        scratch: &mut Mistral5GraphScratch,
        tokens: &[u32],
        logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        ensure!(!tokens.is_empty(), "empty Mistral 5 Nano graph prefill");
        ensure!(
            tokens.iter().all(|&t| (t as usize) < VOCAB),
            "token outside Nano vocabulary"
        );
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        prefill::chunks(tokens, self.prefill_rows, &|| false, |chunk, last| {
            let input = scratch.inputs.view(0, &[chunk.len()])?;
            input.write_bytes(bytemuck::cast_slice(chunk))?;
            let mut g = self.target(ctx, state, scratch, &input, None)?;
            if logits && last {
                g.read(scratch, &self.w.readout, &scratch.x)?;
                let last_x = scratch.x.view((g.rows - 1) * DIM, &[DIM])?;
                g.rows = 1;
                g.linear(&self.w.output, &last_x, &scratch.logits, false)?;
            }
            g.pass.end()?.commit()?.wait()?;
            state.advance(chunk.len());
            Ok(())
        })?;
        if logits { Ok(Some(scratch.logits.to_f32()?)) } else { Ok(None) }
    }

    /// Runs a single synchronous decode step for `token`, advances `state.pos`,
    /// and returns the resulting vocab-sized F32 logits vector.
    #[allow(dead_code)]
    pub(crate) fn decode_step(
        &self,
        ctx: &MetalContext,
        state: &mut Mistral5GraphState,
        scratch: &mut Mistral5GraphScratch,
        token: u32,
    ) -> Result<Vec<f32>> {
        ensure!((token as usize) < VOCAB, "token outside Nano vocabulary");
        state.ensure_capacity(ctx, state.pos + 1)?;
        let input = scratch.inputs.view(0, &[1])?;
        input.write_bytes(bytemuck::cast_slice(&[token]))?;
        self.encode_decode_pass(ctx, state, scratch, &input, &scratch.logits)?
            .commit()?
            .wait()?;
        state.advance(1);
        scratch.logits.to_f32()
    }

    /// Encodes a single-token decode step reading the input token ID from
    /// `token_buf` and writing vocab-sized F32 logits into `out_logits`,
    /// returning the open [`ComputePass`] so callers can append GPU sampling.
    pub(crate) fn encode_decode_pass<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Mistral5GraphState,
        scratch: &Mistral5GraphScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<ComputePass<'c>> {
        ensure!(state.pos < state.capacity, "decode step past state capacity");
        ensure!(
            token_buf.dtype() == DType::U32 && token_buf.numel() >= 1,
            "decode token_buf must hold at least 1 U32"
        );
        ensure!(
            out_logits.dtype() == DType::F32 && out_logits.numel() >= VOCAB,
            "decode out_logits must hold at least {VOCAB} F32 values"
        );
        let tok = token_buf.view(0, &[1])?;
        let dst = out_logits.view(0, &[VOCAB])?;
        let g = self.target(ctx, state, scratch, &tok, None)?;
        g.read(scratch, &self.w.readout, &scratch.x)?;
        let last_x = scratch.x.view(0, &[DIM])?;
        g.linear(&self.w.output, &last_x, &dst, false)?;
        Ok(g.pass)
    }

    /// Encodes and commits a pipelined single-token GPU decode step reading
    /// from `token_buf` and writing logits into `out_logits`.
    #[allow(dead_code)]
    pub(crate) fn encode_decode_step<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Mistral5GraphState,
        scratch: &Mistral5GraphScratch,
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
        batch_scratch: &Mistral5GraphBatchScratch,
        layout: Layout<'_, Mistral5GraphState>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let exec_layout = ExecLayout::from_rows_layout(&layout);
        self.encode_exec_layout(ctx, batch_scratch, &exec_layout, ids)
    }

    /// Encodes a continuous batch from extracted `(state, offset, len)` runs.
    pub(crate) fn encode_batch_runs<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Mistral5GraphBatchScratch,
        runs: Vec<(&Mistral5GraphState, usize, usize)>,
        total_len: usize,
        sessions: bool,
        blocks: bool,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let exec_layout = ExecLayout {
            runs: runs
                .into_iter()
                .map(|(state, offset, len)| ExecRun { state, offset, len })
                .collect(),
            total_len,
            sessions,
            blocks,
        };
        self.encode_exec_layout(ctx, batch_scratch, &exec_layout, ids)
    }

    fn encode_exec_layout<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Mistral5GraphBatchScratch,
        layout: &ExecLayout<'_>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let sc = &batch_scratch.scratch;
        let ids = ids.view(0, &[layout.len()])?;
        for run in layout.runs() {
            ensure!(
                run.state.pos + run.len <= run.state.capacity,
                "batched Mistral 5 Nano step exceeds session cache capacity"
            );
        }
        let replay = if layout.blocks { sc.batch_replay.as_ref() } else { None };
        let g = self.target_rows(ctx, layout, sc, &ids, replay)?;
        g.read(sc, &self.w.readout, &sc.x)?;
        g.linear(&self.w.output, &sc.x, &sc.batch_logits, false)?;
        Ok(g.pass)
    }

    fn target<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Mistral5GraphState,
        s: &Mistral5GraphScratch,
        token: &Tensor,
        replay: Option<&Tensor>,
    ) -> Result<Graph<'a>> {
        ensure!(
            (1..=s.inputs.numel()).contains(&token.numel())
                && state.pos + token.numel() <= state.capacity,
            "Nano cache exhausted"
        );
        self.target_rows(
            ctx,
            &ExecLayout::sequence(state, token.numel()),
            s,
            token,
            replay,
        )
    }

    fn target_rows<'a>(
        &self,
        ctx: &'a MetalContext,
        layout: &ExecLayout<'_>,
        s: &Mistral5GraphScratch,
        token: &Tensor,
        replay: Option<&Tensor>,
    ) -> Result<Graph<'a>> {
        let overlap = token.numel() <= 4 && self.placement == Placement::Resident;
        let pass = if overlap { ctx.begin_concurrent()? } else { ctx.begin()? };
        if layout.sessions {
            pass.set_label("decode rows");
        }
        let mut g = Graph { split: None, ctx, pass, rows: token.numel() };
        // Keep long-context indexer sweeps and prefill on bounded submissions.
        if overlap && layout.runs().all(|run| run.state.pos + run.len <= 2048) {
            g.pass.set_short();
        }
        g.run("nano_embed", &[&self.w.embedding, token, &s.wide], &[], (12, 1), 256)?;
        let (mut recurrent, mut sparse) = (0, 0);
        for (block, b) in self.w.blocks.iter().enumerate() {
            g.pass.memory_barrier()?;
            // Block 0's recurrent state feeds every downstream router; keep it
            // on the exact FP32 reduction.
            if block == 1 && g.rows >= 32 {
                g.split = s.split.clone();
            }
            let mut routed = b.ffn.as_ref().and_then(|f| f.routed.as_ref());
            if let Some((read, _)) = routed {
                g.read(s, read, &s.shortcut)?;
            }
            let mut parallel = None;
            if let Some(a) = &b.attention {
                g.read(s, &a.conn.read, &s.x)?;
                g.pass.memory_barrier()?;
                if overlap && let Some((_, r)) = routed.take() {
                    g.linear(&r.gate, &s.shortcut, &s.router, false)?;
                    g.linear(&r.down, &s.shortcut, &s.latent, false)?;
                    parallel = Some(r);
                }
                match &a.mixer {
                    MixerW::Gdp(m) => {
                        g.gdp_inputs(s, &a.proj, m)?;
                        g.gdp(s, m, layout, recurrent, replay, parallel)?;
                        recurrent += 1;
                    }
                    MixerW::Sparse(m) => {
                        g.linear(&a.proj.q, &s.x, &s.q, false)?;
                        g.sparse(s, m, layout, sparse, &a.proj, parallel)?;
                        sparse += 1;
                    }
                }
                g.pass.memory_barrier()?;
                if parallel.is_some() {
                    g.combine(s)?;
                }
                g.linear(&a.proj.out, &s.mixed, &s.update, false)?;
                g.pass.memory_barrier()?;
                if let Some(r) = parallel {
                    g.routed_norm(s, r)?;
                }
                g.write(s, &a.conn, false)?;
            }
            if let Some(f) = &b.ffn {
                if b.attention.is_some() {
                    g.pass.memory_barrier()?;
                }
                if let Some((_, r)) = routed {
                    g.route(s, r, self.placement != Placement::Resident)?;
                }
                if let Some(r) = parallel {
                    g.linear(&r.up, &s.latent, &s.routed, false)?;
                }
                g.read(s, &f.conn.read, &s.x)?;
                g.pass.memory_barrier()?;
                g.linear(&f.w1, &s.x, &s.mid, true)?;
                g.pass.memory_barrier()?;
                g.linear(&f.w2, &s.mid, &s.update, false)?;
                g.pass.memory_barrier()?;
                g.write(s, &f.conn, f.routed.is_some())?;
            }
        }
        g.pass.resume_serial()?;
        Ok(g)
    }
}
