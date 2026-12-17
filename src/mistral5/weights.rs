//! Read the published BF16 tensors and pack the four disjoint expert arrays
//! per layer. Each MXFP4 block stays in its original nibble and scale order.
//! Short files or mismatched shapes must fail before any shader sees them.

use super::{PATTERN, VOCAB};
use crate::{
    metal::MetalContext,
    safetensors::{Checkpoint, SafetensorsDType as Kind, TensorMeta},
    tensor::{DType, Tensor},
};
use anyhow::{Context, Result, ensure};
use std::{
    cell::RefCell,
    fs::File,
    io::{Seek, SeekFrom},
    path::Path,
};

pub(super) struct Read {
    pub mix: Tensor,
    pub norm: Tensor,
}
pub(super) struct Connection {
    pub read: Read,
    pub write: Tensor,
    pub keep: Tensor,
}
pub(super) struct Gdp {
    pub conv: [Tensor; 3],
    pub gate: Tensor,
    pub beta: Tensor,
    pub decay: Tensor,
    pub a: Tensor,
    pub dt: Tensor,
    pub norm: Tensor,
}
pub(super) struct Indexer {
    pub q: Tensor,
    pub k: Tensor,
    pub weights: Tensor,
    pub q_norm: [Tensor; 2],
    pub k_norm: [Tensor; 2],
}
pub(super) enum Mixer {
    Gdp(Gdp),
    Sparse(Indexer),
}
pub(super) struct Attention {
    pub conn: Connection,
    pub proj: Projections,
    pub mixer: Mixer,
}
pub(super) struct Projections {
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub out: Tensor,
}
pub(super) struct Routed {
    pub gate: Tensor,
    pub bias: Tensor,
    pub down: Tensor,
    pub norm: Tensor,
    pub up: Tensor,
    pub bank: Bank,
}
pub(super) struct Ffn {
    pub conn: Connection,
    pub w1: Tensor,
    pub w2: Tensor,
    pub routed: Option<(Read, Routed)>,
}
pub(super) struct Block {
    pub attention: Option<Attention>,
    pub ffn: Option<Ffn>,
}
/// The draft block has one residual stream and no GDP. It shares the
/// embedding and output tables with the target.
pub(super) struct Mtp {
    pub norm_e: Tensor,
    pub norm_h: Tensor,
    pub linear: Tensor,
    pub attention_norm: Tensor,
    pub proj: Projections,
    pub indexer: Indexer,
    pub shortcut_norm: Tensor,
    pub routed: Routed,
    pub ffn_norm: Tensor,
    pub w1: Tensor,
    pub w2: Tensor,
    pub norm: Tensor,
}
pub(super) struct Weights {
    pub mtp: Option<Mtp>,
    pub embedding: Tensor,
    pub blocks: Vec<Block>,
    pub readout: Read,
    pub output: Tensor,
}

struct Loader<'a> {
    ctx: &'a MetalContext,
    ck: Checkpoint,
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
    fn conn(&self, p: &str) -> Result<Connection> {
        Ok(Connection {
            read: Read {
                mix: self.bf(&format!("{p}_connection.reader.read_logit"), &[3])?,
                norm: self.bf(&format!("{p}_norm.weight"), &[3072])?,
            },
            write: self.bf(&format!("{p}_connection.writer.write_logit"), &[3])?,
            keep: self
                .bf(&format!("{p}_connection.writer.discount.retention_logit"), &[3])?,
        })
    }
    fn projections(&self, p: &str, gdp: bool) -> Result<(Projections, Mixer)> {
        let get = |n: &str, s: &[usize]| self.bf(&format!("{p}.{n}"), s);
        let linear = |n: &str, rows| get(&format!("{n}.weight"), &[rows, 3072]);
        let norm = |n: &str, d| -> Result<_> {
            Ok([
                get(&format!("indexer.{n}.weight"), &[d])?,
                get(&format!("indexer.{n}.bias"), &[d])?,
            ])
        };
        let (q, k, v, out) =
            if gdp { (3072, 9216, 4608, 1536) } else { (4096, 256, 256, 4096) };
        let mixer = if gdp {
            Mixer::Gdp(Gdp {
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
            Mixer::Sparse(Indexer {
                q: linear("indexer.wq_b", 512)?,
                k: linear("indexer.wk", 128)?,
                weights: linear("indexer.weights_proj", 4)?,
                q_norm: norm("q_input_norm", 3072)?,
                k_norm: norm("k_norm", 128)?,
            })
        };
        Ok((
            Projections {
                q: linear("wq", q)?,
                k: linear("wk", k)?,
                v: linear("wv", v)?,
                out: get("wo.weight", &[3072, out])?,
            },
            mixer,
        ))
    }
    fn attention(&self, i: usize, gdp: bool) -> Result<Attention> {
        let p = format!("layers.{i}.attention");
        let (proj, mixer) = self.projections(&p, gdp)?;
        Ok(Attention { conn: self.conn(&p)?, proj, mixer })
    }
    fn mtp(&self) -> Result<Mtp> {
        let p = "mtp_layers.0";
        let norm = |name: &str| self.bf(&format!("{name}.weight"), &[3072]);
        let (proj, Mixer::Sparse(indexer)) =
            self.projections("mtp_layers.0.attention", false)?
        else {
            anyhow::bail!("expected a sparse MTP mixer");
        };
        Ok(Mtp {
            norm_e: norm("mtp_norm_e")?,
            norm_h: norm("mtp_norm_h")?,
            linear: self.bf("mtp_linear.weight", &[3072, 6144])?,
            attention_norm: norm("mtp_layers.0.attention_norm")?,
            proj,
            indexer,
            shortcut_norm: norm("mtp_layers.0.shortcut_moe_pre_norm")?,
            routed: self.routed(p, 512, None)?,
            ffn_norm: norm("mtp_layers.0.ffn_norm")?,
            w1: self.bf("mtp_layers.0.shared_experts.w1.weight", &[4096, 3072])?,
            w2: self.bf("mtp_layers.0.shared_experts.w2.weight", &[3072, 4096])?,
            norm: norm("mtp_norm")?,
        })
    }
    fn routed(
        &self,
        p: &str,
        slots: usize,
        staging: Option<&[Tensor; 4]>,
    ) -> Result<Routed> {
        let get = |n: &str, s: &[usize]| self.bf(&format!("{p}.{n}"), s);
        let bias = format!("{p}.router_biases");
        self.tensor(&bias, &[512], Kind::F32)?;
        Ok(Routed {
            gate: get("gate.weight", &[512, 3072])?,
            bias: Tensor::from_bytes(
                self.ctx,
                &self.ck.read(&bias)?,
                &[512],
                DType::F32,
            )?,
            down: get("routed_expert_down_proj.weight", &[768, 3072])?,
            norm: get("routed_expert_norm.weight", &[768])?,
            up: get("routed_expert_up_proj.weight", &[3072, 768])?,
            bank: Bank::load(self, p, slots, staging)?,
        })
    }
    fn ffn(
        &self,
        i: usize,
        moe: bool,
        slots: usize,
        staging: Option<&[Tensor; 4]>,
    ) -> Result<Ffn> {
        let p = format!("layers.{i}");
        let get = |n: &str, s: &[usize]| self.bf(&format!("{p}.{n}"), s);
        let routed = if moe {
            Some((
                Read {
                    mix: get("shortcut_moe_reader.read_logit", &[3])?,
                    norm: get("shortcut_moe_pre_norm.weight", &[3072])?,
                },
                self.routed(&p, slots, staging)?,
            ))
        } else {
            None
        };
        let (prefix, width) =
            if moe { ("shared_experts", 4096) } else { ("ffn.ffn", 12288) };
        Ok(Ffn {
            conn: self.conn(&format!("{p}.ffn"))?,
            routed,
            w1: get(&format!("{prefix}.w1.weight"), &[width, 3072])?,
            w2: get(&format!("{prefix}.w2.weight"), &[3072, width])?,
        })
    }
}

fn fill(t: &Tensor, m: &TensorMeta) -> Result<()> {
    let mut f = File::open(m.shard())?;
    f.seek(SeekFrom::Start(m.start()))?;
    t.fill_from(&mut f)
}

// Both directions have 4096 x 768 weights, with one scale per 32.
pub(super) const EXPERT_BYTES: u64 = 2 * 4096 * (384 + 24);
pub(super) const MOE_LAYERS: usize = 28;

/// A very small budget shares a single staging area across all layers.
/// Otherwise each router has its own cache, so a busy layer cannot evict
/// all of another layer's hot experts between two decode steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Placement {
    Resident,
    Cached(usize),
    Shared(usize),
}
impl Placement {
    pub fn plan(total: usize) -> Result<Self> {
        ensure!(total >= 10, "Nano needs at least ten expert slots");
        Ok(match total / MOE_LAYERS {
            512.. => Self::Resident,
            n @ 10.. => Self::Cached(n),
            _ => Self::Shared(total.min(super::ROWS * 10)),
        })
    }
    fn slots(self) -> usize {
        match self {
            Self::Resident => 512,
            Self::Cached(n) | Self::Shared(n) => n,
        }
    }
    pub fn rows(self) -> usize {
        (self.slots() / 10).min(super::ROWS)
    }
}

/// LRU order from oldest to newest. Reserve every hit in the batch
/// before filling misses. An I/O error leaves the victim slot invalid.
#[derive(Default)]
pub(super) struct Slots {
    order: std::collections::VecDeque<(u32, u32)>,
}
impl Slots {
    pub fn stage(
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

pub(super) struct Bank {
    pub data: [Tensor; 4],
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
                bank.disk.push(m)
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
    /// Several prompt rows may select the same expert. Read it just once
    /// and remap each selection to its slot in this layer's staging bank.
    pub fn stage(&self, ids: &[u32]) -> Result<Vec<u32>> {
        let load = |slot, id: usize| self.copy(slot, &self.disk[id]);
        let cap = self.data[0].shape()[0];
        match &self.cache {
            Some(cache) => cache.borrow_mut().stage(ids, cap, load),
            None => Slots::default().stage(ids, cap, load),
        }
    }
}

impl Weights {
    pub fn load(
        ctx: &MetalContext,
        dir: &Path,
        placement: Placement,
        mtp: bool,
    ) -> Result<Self> {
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
            blocks.push(Block {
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
            mtp: mtp.then(|| l.mtp()).transpose()?,
            embedding: l.bf("tok_embeddings.weight", &[VOCAB, 3072])?,
            output: l.bf("output.weight", &[VOCAB, 3072])?,
            readout: Read {
                mix: l.bf("wide_residual_readout.read_logit", &[3])?,
                norm: l.bf("norm.weight", &[3072])?,
            },
        })
    }
}
