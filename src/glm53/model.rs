//! GLM 5.3 Flash on the GPU: weights mapped read-only from the GGUF, the
//! per-session caches and recurrent state, and the forward pass over a
//! sequence of tokens or one decode row per session.
//!
//! The graph is ds4's (`glm_graph_forward_token`); `reference.rs` holds the
//! same graph on the CPU and `forward_traced` exposes each layer's
//! intermediates for a layer-by-layer comparison.

use std::path::Path;

use anyhow::{Result, ensure};

use super::config::{Config, LayerKind};
use crate::engine::rows::{Layout, Run};
use crate::engine::scheduling::DEFAULT_MAX_BATCH;
use crate::gguf::{Gguf, Mapped};
use crate::kernels::elementwise::copy_words;
use crate::kernels::glm53::{
    self as k, GemvLayout, KdaInputs, KdaParams, PoolParams, QWeight, Rows,
};
use crate::kernels::projection::{gemv_sets_chunked, gemv_with_chunked};
use crate::kernels::sample::{
    DraftDists, SamplerScratch, SamplingParams, draft_params, draft_step,
    sample_draft_prob_f32,
};
use crate::metal::{Buffer, ComputePass, GpuBuffer, MetalContext};
use crate::tensor::{DType, Tensor};

/// Maximum verify rows one decode/verify step takes (`1` pending token plus up
/// to [`MAX_DRAFTS`] speculative drafts).
pub const MAX_VERIFY_ROWS: usize = k::GEMV_MAX_ROWS_WIDE;

/// Maximum speculative draft tokens verified or chained in one step.
pub const MAX_DRAFTS: usize = MAX_VERIFY_ROWS - 1;

/// Rows one forward step takes without switching to the prefill GEMM/MoE path.
pub const MAX_ROWS: usize = MAX_VERIFY_ROWS;

/// Rows a prefill step takes (projections on the matrix units).
pub const PREFILL_ROWS: usize = 2048;

pub(super) struct HcW {
    pub(super) fn_w: QWeight,
    pub(super) scale: Tensor,
    pub(super) base: Tensor,
}

pub(super) struct KdaW {
    pub(super) q: QWeight,
    pub(super) k: QWeight,
    pub(super) v: QWeight,
    pub(super) f_a: QWeight,
    pub(super) f_b: QWeight,
    pub(super) beta: QWeight,
    pub(super) g_a: QWeight,
    pub(super) g_b: QWeight,
    pub(super) out: QWeight,
    pub(super) q_conv: Tensor,
    pub(super) k_conv: Tensor,
    pub(super) v_conv: Tensor,
    pub(super) a_log: Tensor,
    pub(super) dt_bias: Tensor,
    pub(super) o_norm: Tensor,
}

pub(super) struct IndexerW {
    pub(super) q_b: QWeight,
    pub(super) k: QWeight,
    pub(super) proj: QWeight,
    pub(super) gate: QWeight,
    pub(super) norm_w: Tensor,
    pub(super) norm_b: Tensor,
    pub(super) ape: Tensor,
}

pub(super) struct DsaW {
    pub(super) q_a: QWeight,
    pub(super) q_a_norm: Tensor,
    pub(super) q_b: QWeight,
    pub(super) kv_a: QWeight,
    pub(super) kv_a_norm: Tensor,
    pub(super) k_b: QWeight,
    pub(super) v_b: QWeight,
    pub(super) out: QWeight,
    pub(super) indexer: Option<IndexerW>,
}

pub(super) enum AttnW {
    Kda(KdaW),
    Dsa(DsaW),
}

pub(super) enum FfnW {
    Dense {
        gate: QWeight,
        up: QWeight,
        down: QWeight,
    },
    Moe {
        router: QWeight,
        bias: Tensor,
        gate: QWeight,
        up: QWeight,
        down: QWeight,
        sh_gate: QWeight,
        sh_up: QWeight,
        sh_down: QWeight,
    },
}

pub(super) struct LayerW {
    pub(super) attn_norm: Tensor,
    pub(super) ffn_norm: Tensor,
    pub(super) hc: Option<[HcW; 2]>,
    pub(super) attn: AttnW,
    pub(super) ffn: FfnW,
}

/// The MTP block's own weights besides its layer's (`blk.45.nextn.*`).
pub(super) struct NextnW {
    pub(super) eh_proj: QWeight,
    pub(super) enorm: Tensor,
    pub(super) hnorm: Tensor,
    pub(super) shared_head_norm: Tensor,
}

/// The model's weights on the GPU.
pub struct Glm53Model {
    pub cfg: Config,
    pub(super) checkpoint_id: String,
    pub(super) fit: Option<crate::engine::memory::SessionFit>,
    pub gguf: Gguf,
    mapped: Option<Mapped>,
    extra_buffers: Vec<Buffer>,
    layers: Vec<LayerW>,
    nextn: NextnW,
    embed: QWeight,
    output: QWeight,
    /// The output head requantized to Q4_0 (half the bytes) for the MTP
    /// draft only ([`Self::build_draft_head`]): what is emitted is decided
    /// by the full head of the verify pass.
    draft_head: Option<QWeight>,
    output_norm: Tensor,
    /// Optional external DFlash2 parallel block-diffusion drafter
    /// (`--dflash2` / `LILY_DFLASH2`).
    pub dflash2: Option<Box<crate::dflash2::DFlash2Weights>>,
    /// Whether the engine speculates with the built-in MTP block (standalone
    /// or as hybrid fallback when `dflash2` is also loaded).
    pub mtp: bool,
    /// Maximum neural draft tokens proposed per step (`0` when disabled,
    /// otherwise `1..=MAX_DRAFTS`).
    pub draft_depth: usize,
    /// The engine proposes the MTP block's draft only when its cumulative
    /// softmax probability is at least this; otherwise the next verify pass
    /// verifies fewer rows (or one row).
    pub draft_min_prob: f32,
    /// Whether DFlash2 selector confidence gating (`LILY_DRAFT_GATE`) is active.
    pub draft_gate: bool,
}

impl Glm53Model {
    /// Opens and maps `path` (the GGUF file).
    pub fn load(ctx: &MetalContext, path: &Path) -> Result<Self> {
        Self::load_locked(ctx, path, crate::instance::acquire)
    }

    /// [`Self::load`] with the instance lock taken by `lock`, first: before
    /// the file is opened or anything is mapped (one model on this machine
    /// at a time, `crate::instance`). Tests lock a file of their own.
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
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let n = |s: &str| format!("blk.{il}.{s}");
            let q = |s: &str| mapped.q(&n(s));
            let f = |s: &str| mapped.f32(&n(s));
            let hc = if il < cfg.n_trunk {
                let side = |p: &str| -> Result<HcW> {
                    Ok(HcW {
                        fn_w: q(&format!("hc_{p}_fn.weight"))?,
                        scale: f(&format!("hc_{p}_scale.weight"))?,
                        base: f(&format!("hc_{p}_base.weight"))?,
                    })
                };
                Some([side("attn")?, side("ffn")?])
            } else {
                None
            };
            let attn = match cfg.kinds[il] {
                LayerKind::Kda => AttnW::Kda(KdaW {
                    q: q("kda_q.weight")?,
                    k: q("kda_k.weight")?,
                    v: q("kda_v.weight")?,
                    f_a: q("kda_f_a.weight")?,
                    f_b: q("kda_f_b.weight")?,
                    beta: q("kda_beta.weight")?,
                    g_a: q("kda_g_a.weight")?,
                    g_b: q("kda_g_b.weight")?,
                    out: q("kda_output.weight")?,
                    q_conv: f("kda_q_conv.weight")?,
                    k_conv: f("kda_k_conv.weight")?,
                    v_conv: f("kda_v_conv.weight")?,
                    a_log: f("kda_a_log.weight")?,
                    dt_bias: f("kda_dt_bias.weight")?,
                    o_norm: f("kda_o_norm.weight")?,
                }),
                LayerKind::Dsa => AttnW::Dsa(DsaW {
                    q_a: q("attn_q_a.weight")?,
                    q_a_norm: f("attn_q_a_norm.weight")?,
                    q_b: q("attn_q_b.weight")?,
                    kv_a: q("attn_kv_a_mqa.weight")?,
                    kv_a_norm: f("attn_kv_a_norm.weight")?,
                    k_b: q("attn_k_b.weight")?,
                    v_b: q("attn_v_b.weight")?,
                    out: q("attn_output.weight")?,
                    indexer: if il < cfg.n_trunk {
                        Some(IndexerW {
                            q_b: q("indexer.attn_q_b.weight")?,
                            k: q("indexer.attn_k.weight")?,
                            proj: q("indexer.proj.weight")?,
                            gate: q("indexer.pool_gate.weight")?,
                            norm_w: f("indexer.k_norm.weight")?,
                            norm_b: f("indexer.k_norm.bias")?,
                            ape: mapped.bytes(&n("indexer.pool_ape.weight"))?,
                        })
                    } else {
                        None
                    },
                }),
            };
            let ffn = if cfg.is_moe(il) {
                FfnW::Moe {
                    router: q("ffn_gate_inp.weight")?,
                    bias: f("exp_probs_b.bias")?,
                    gate: q("ffn_gate_exps.weight")?,
                    up: q("ffn_up_exps.weight")?,
                    down: q("ffn_down_exps.weight")?,
                    sh_gate: q("ffn_gate_shexp.weight")?,
                    sh_up: q("ffn_up_shexp.weight")?,
                    sh_down: q("ffn_down_shexp.weight")?,
                }
            } else {
                FfnW::Dense {
                    gate: q("ffn_gate.weight")?,
                    up: q("ffn_up.weight")?,
                    down: q("ffn_down.weight")?,
                }
            };
            layers.push(LayerW {
                attn_norm: f("attn_norm.weight")?,
                ffn_norm: f("ffn_norm.weight")?,
                hc,
                attn,
                ffn,
            });
        }
        let embed = mapped.q("token_embd.weight")?;
        let output = mapped.q("output.weight")?;
        let output_norm = mapped.f32("output_norm.weight")?;
        let n = |s: &str| format!("blk.{}.nextn.{s}", cfg.mtp_layer());
        let nextn = NextnW {
            eh_proj: mapped.q(&n("eh_proj.weight"))?,
            enorm: mapped.f32(&n("enorm.weight"))?,
            hnorm: mapped.f32(&n("hnorm.weight"))?,
            shared_head_norm: mapped.f32(&n("shared_head_norm.weight"))?,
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
            layers,
            nextn,
            embed,
            output,
            draft_head: None,
            output_norm,
            dflash2: None,
            mtp: false,
            draft_depth: 0,
            draft_min_prob: 0.0,
            draft_gate: cfg!(target_os = "linux")
                && crate::spec::control::draft_gate_env(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_mlx_parts(
        cfg: Config,
        checkpoint_id: String,
        gguf: Gguf,
        extra_buffers: Vec<Buffer>,
        layers: Vec<LayerW>,
        nextn: NextnW,
        embed: QWeight,
        output: QWeight,
        output_norm: Tensor,
    ) -> Self {
        Self {
            checkpoint_id,
            fit: None,
            cfg,
            gguf,
            mapped: None,
            extra_buffers,
            layers,
            nextn,
            embed,
            output,
            draft_head: None,
            output_norm,
            dflash2: None,
            mtp: false,
            draft_depth: 0,
            draft_min_prob: 0.0,
            draft_gate: cfg!(target_os = "linux") && crate::dflash2::draft_gate_env(),
        }
    }

    /// Builds the MTP draft's Q4_0 output head from the Q8_0 head (each
    /// block's 32 values requantized as llama.cpp's Q4_0: the scale is the
    /// largest magnitude's signed value over -8). A draft step reads 0.36
    /// instead of 0.67 GB of head. No-op for a head that is not Q8_0.
    pub fn build_draft_head(&mut self, ctx: &MetalContext) -> Result<()> {
        let w = &self.output;
        if w.ty != crate::gguf::GgmlType::Q8_0 {
            return Ok(());
        }
        ensure!(w.cols.is_multiple_of(32), "head rows of {} values", w.cols);
        let src = w.t.contents();
        let blocks = w.rows * w.cols / 32;
        ensure!(src.len() >= blocks * 34, "Q8_0 head of {} bytes", src.len());
        let mut dst = vec![0u8; blocks * 18];
        let threads =
            std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
        let per = blocks.div_ceil(threads);
        std::thread::scope(|scope| {
            for (t, out) in dst.chunks_mut(per * 18).enumerate() {
                let src = &src[t * per * 34..];
                scope.spawn(move || {
                    for (b, o) in out.chunks_mut(18).enumerate() {
                        q8_0_to_q4_0(&src[b * 34..b * 34 + 34], o);
                    }
                });
            }
        });
        self.draft_head = Some(QWeight::from_bytes(
            ctx,
            &dst,
            crate::gguf::GgmlType::Q4_0,
            w.cols,
            w.rows,
        )?);
        Ok(())
    }

    /// The buffers holding the mapped file (and any loaded DFlash2 weights).
    pub fn weight_buffers(&self) -> Vec<Buffer> {
        let base = match &self.mapped {
            Some(m) => m.buffers.as_slice(),
            None => self.extra_buffers.as_slice(),
        };
        let mut bufs = weight_inventory(base, self.draft_head.as_ref().map(|w| &w.t));
        if let Some(df) = &self.dflash2 {
            bufs.extend(df.buffers.iter().cloned());
        }
        bufs
    }

    pub fn new_state(&self, ctx: &MetalContext, capacity: usize) -> Result<Glm53State> {
        let max_capacity = self.fit.map_or(usize::MAX, |fit| fit.capacity);
        ensure!(
            capacity <= max_capacity,
            "session exceeds fitted capacity {max_capacity}"
        );
        let mut st = Glm53State::new(ctx, &self.cfg, capacity)?;
        st.max_capacity = max_capacity;
        if let Some(df) = &self.dflash2 {
            st.dflash2 = Some(crate::dflash2::DFlash2State::new(ctx, &df.config)?);
            st.hybrid = self.mtp.then(|| {
                crate::spec::control::HybridDrafter::new(df.config.sliding_window)
            });
            st.last_draft_dflash2 = true;
            st.last_verified_dflash2 = true;
        }
        Ok(st)
    }

    pub fn new_scratch(&self, ctx: &MetalContext) -> Result<Scratch> {
        Scratch::new_with_dflash2(
            ctx,
            &self.cfg,
            self.dflash2.as_deref().map(|df| &df.config),
        )
    }
}

/// One layer's recurrent state or caches.
pub enum LayerState {
    /// A verify pass writes the state after its first row to the scratch's
    /// `kda_alt` of the layer, which becomes current when the draft is
    /// rejected ([`Glm53State::take_kda_snapshots`]).
    Kda {
        conv: Tensor,
        s: Tensor,
    },
    Dsa {
        latent: Tensor,
        pooled: Tensor,
        tail_k: Tensor,
        tail_g: Tensor,
    },
}

/// A verify pass that fed `rows` tokens from `pos` and sampled `draws`, held
/// until `finish_speculation` decides how many drafts stay.
pub(crate) struct VerifiedRows {
    pub(crate) pos: usize,
    pub(crate) rows: usize,
    pub(crate) draws: Vec<u32>,
    pub(crate) next_drafts: usize,
    pub(crate) params: SamplingParams,
    pub(crate) step0: usize,
    pub(crate) verified_dflash2: bool,
}

/// Source of slot `r` (`0..new_pos % 4`) of a trunk DSA layer's incomplete
/// indexer pool after rolling back a verify pass at `pos0` to `new_pos`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DsaTailSource {
    /// Kept from the pre-verify `(tail_k, tail_g)` buffer at slot `r`.
    PreVerify(usize),
    /// Taken from the verify pass's raw `(ik, ig)` at verify row `row`.
    VerifyRow(usize),
}

/// Plans which source populates each slot `0..new_pos % 4` of a trunk DSA
/// layer's `(tail_k, tail_g)` after rolling back a verify pass that started at
/// `pos0` to `new_pos` (`pos0 < new_pos`). Empty when `new_pos % 4 == 0`, as
/// the next step starts a fresh pool and never reads `tail_k`/`tail_g`.
pub(crate) fn dsa_tail_plan(pos0: usize, new_pos: usize) -> Vec<DsaTailSource> {
    let rem = new_pos % 4;
    if rem == 0 {
        return Vec::new();
    }
    let pool_start = (new_pos / 4) * 4;
    (0..rem)
        .map(|r| {
            let p = pool_start + r;
            if p < pos0 {
                DsaTailSource::PreVerify(r)
            } else {
                DsaTailSource::VerifyRow(p - pos0)
            }
        })
        .collect()
}

/// Builds the `count` dense-window row lists (`[count][s]`, padded with
/// `u32::MAX`) for chained MTP steps at positions `p .. p + count`.
pub(crate) fn mtp_sel_rows(
    mtp_min: Option<usize>,
    p: usize,
    count: usize,
    limit: usize,
) -> Vec<u32> {
    let s = limit.next_multiple_of(8);
    let base_min = mtp_min.unwrap_or(p);
    let mut rows = vec![u32::MAX; count * s];
    for j in 0..count {
        let pj = p + j;
        let first = base_min.max((pj + 1).saturating_sub(limit));
        let dst = &mut rows[j * s..(j + 1) * s];
        for (slot, row) in (first..=pj).enumerate() {
            dst[slot] = row as u32;
        }
    }
    rows
}

fn copy_host_bytes(src: &Tensor, from: usize, dst: &Tensor, to: usize, bytes: usize) {
    assert!(from + bytes <= src.byte_len() && to + bytes <= dst.byte_len());
    // SAFETY: both tensors are host-visible shared storage and the caller
    // guarantees the GPU is idle on both ranges.
    unsafe {
        core::ptr::copy_nonoverlapping(
            src.contents_ptr().add(from),
            dst.contents_ptr().add(to),
            bytes,
        );
    }
}

/// A session: caches and recurrent state at position `pos`.
pub struct Glm53State {
    pub pos: usize,
    pub capacity: usize,
    pub(super) max_capacity: usize,
    pub layers: Vec<LayerState>,
    /// Indexer pool scores, `[PREFILL_ROWS][pool_cap]` (scratch sized by the
    /// session's capacity).
    pub(crate) pool_scores: Tensor,
    pub(crate) pool_cap: usize,
    /// The first main position whose MTP cache row is written in the
    /// current run of MTP steps (the draft head attends from there).
    pub(crate) mtp_min: Option<usize>,
    /// The main position the next MTP step continues the run at.
    pub(crate) mtp_next: Option<usize>,
    /// A verify pass that fed rows from this position and the draws of its
    /// rows, until `finish_speculation` decides what stays.
    pub(crate) spec: Option<VerifiedRows>,
    /// Last drafts whose kept distributions live in `Scratch::draft_dists`.
    pub(crate) last_mtp_drafts: Vec<u32>,
    /// Optional per-session DFlash2 sliding KV ring state.
    pub(crate) dflash2: Option<crate::dflash2::DFlash2State>,
    /// Reactive DFlash2 <-> built-in MTP drafter switcher when both are loaded.
    pub(crate) hybrid: Option<crate::spec::control::HybridDrafter>,
    /// Whether the most recently queued proposals came from DFlash2.
    pub(crate) last_draft_dflash2: bool,
    /// Whether the most recently verified proposals came from DFlash2.
    pub(crate) last_verified_dflash2: bool,
}

impl Glm53State {
    pub(crate) fn use_dflash2(&self) -> bool {
        if self.dflash2.is_none() {
            return false;
        }
        self.hybrid
            .as_ref()
            .is_none_or(|h| h.active() == crate::spec::control::DrafterKind::DFlash2)
    }

    pub fn new(ctx: &MetalContext, cfg: &Config, capacity: usize) -> Result<Self> {
        let capacity = capacity.next_multiple_of(4);
        let p = cfg.kda_projection();
        // Every KDA layer's conv windows and states, views of one allocation
        // (about 70 allocations of their own cost ~5 ms a session), zeroed on
        // the GPU below: the recurrent state starts at zero.
        let conv_len = 3 * (cfg.kda_conv - 1) * p;
        let s_len = cfg.kda_heads * cfg.kda_dim * cfg.kda_dim;
        let n_kda = cfg.kinds.iter().filter(|k| **k == LayerKind::Kda).count();
        let kda_all = Tensor::uninit(ctx, &[n_kda * (conv_len + s_len)], DType::F32)?;
        let kda_at = std::cell::Cell::new(0usize);
        let take = |n: usize| -> Result<Tensor> {
            let at = kda_at.get();
            kda_at.set(at + n);
            kda_all.view(at, &[n])
        };
        let layers = (0..cfg.n_layer)
            .map(|il| -> Result<LayerState> {
                Ok(match cfg.kinds[il] {
                    LayerKind::Kda => {
                        LayerState::Kda { conv: take(conv_len)?, s: take(s_len)? }
                    }
                    LayerKind::Dsa => LayerState::Dsa {
                        latent: Tensor::zeros(
                            ctx,
                            &[capacity * cfg.kv_lora],
                            DType::F16,
                        )?,
                        pooled: Tensor::zeros(
                            ctx,
                            &[capacity / 4 * cfg.indexer_dim],
                            DType::F16,
                        )?,
                        tail_k: Tensor::zeros(ctx, &[4 * cfg.indexer_dim], DType::F32)?,
                        tail_g: Tensor::zeros(ctx, &[4 * cfg.indexer_dim], DType::F32)?,
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        // 305 MB zeroed on the GPU in well under a millisecond, where the
        // host's memset of fresh buffers took ~20 ms (2026-11-15).
        let pass = ctx.begin()?;
        k::zero(ctx, &pass, &kda_all)?;
        pass.commit_wait()?;
        let pool_cap = capacity / 4 + 1;
        let pool_scores = Tensor::zeros(ctx, &[PREFILL_ROWS * pool_cap], DType::F32)?;
        Ok(Self {
            pos: 0,
            capacity,
            max_capacity: usize::MAX,
            layers,
            pool_scores,
            pool_cap,
            mtp_min: None,
            mtp_next: None,
            spec: None,
            last_mtp_drafts: Vec::new(),
            dflash2: None,
            hybrid: None,
            last_draft_dflash2: false,
            last_verified_dflash2: false,
        })
    }

    /// Zeroes everything (GPU idle).
    pub fn reset(&mut self) {
        for l in &self.layers {
            match l {
                LayerState::Kda { conv, s, .. } => {
                    conv.zero_fill();
                    s.zero_fill();
                }
                LayerState::Dsa { tail_k, tail_g, .. } => {
                    tail_k.zero_fill();
                    tail_g.zero_fill();
                }
            }
        }
        self.pos = 0;
        self.mtp_min = None;
        self.mtp_next = None;
        self.spec = None;
        self.last_mtp_drafts.clear();
        if let Some(df) = &self.dflash2 {
            df.reset();
        }
        if let Some(h) = &mut self.hybrid {
            h.reset();
        }
        self.last_draft_dflash2 = self.dflash2.is_some();
        self.last_verified_dflash2 = self.dflash2.is_some();
    }

    /// Makes the KDA states a verify pass saved after its first row (the
    /// scratch's `kda_alt`) current; the former ones become the scratch's.
    pub(crate) fn take_kda_snapshots(&mut self, sc: &mut Scratch) {
        for (l, alt) in self.layers.iter_mut().zip(&mut sc.kda_alt) {
            if let (LayerState::Kda { conv, s }, Some((conv_alt, s_alt))) = (l, alt) {
                std::mem::swap(conv, conv_alt);
                std::mem::swap(s, s_alt);
            }
        }
    }

    /// Saves each trunk DSA layer's `(tail_k, tail_g)` before a multi-draft
    /// verify pass (`rows > 2`) so a partial rollback can reconstruct the
    /// incomplete pool's tail (GPU idle).
    pub(crate) fn save_dsa_tails(&self, sc: &Scratch) {
        for (l, save) in self.layers.iter().zip(&sc.dsa_tail_save) {
            if let (LayerState::Dsa { tail_k, tail_g, .. }, Some(save)) = (l, save) {
                copy_host_bytes(tail_k, 0, &save.tail_k, 0, tail_k.byte_len());
                copy_host_bytes(tail_g, 0, &save.tail_g, 0, tail_g.byte_len());
            }
        }
    }

    /// Reconstructs each trunk DSA layer's `(tail_k, tail_g)` at `new_pos`
    /// after rolling back a verify pass that started at `pos0` (GPU idle).
    pub(crate) fn restore_dsa_tails(
        &mut self,
        sc: &Scratch,
        pos0: usize,
        new_pos: usize,
    ) {
        let plan = dsa_tail_plan(pos0, new_pos);
        if plan.is_empty() {
            return;
        }
        for (l, save) in self.layers.iter().zip(&sc.dsa_tail_save) {
            let (LayerState::Dsa { tail_k, tail_g, .. }, Some(save)) = (l, save) else {
                continue;
            };
            let row_bytes = tail_k.byte_len() / 4;
            for (r, &src) in plan.iter().enumerate() {
                let dst_off = r * row_bytes;
                match src {
                    DsaTailSource::PreVerify(slot) => {
                        let src_off = slot * row_bytes;
                        copy_host_bytes(
                            &save.tail_k,
                            src_off,
                            tail_k,
                            dst_off,
                            row_bytes,
                        );
                        copy_host_bytes(
                            &save.tail_g,
                            src_off,
                            tail_g,
                            dst_off,
                            row_bytes,
                        );
                    }
                    DsaTailSource::VerifyRow(row) => {
                        let src_off = row * row_bytes;
                        copy_host_bytes(&save.ik, src_off, tail_k, dst_off, row_bytes);
                        copy_host_bytes(&save.ig, src_off, tail_g, dst_off, row_bytes);
                    }
                }
            }
        }
    }
}

/// The weight buffers a model holds: the mapped file's, and the buffer of
/// a generated weight (the MTP draft head) once, unless it is one of them.
fn weight_inventory(mapped: &[Buffer], generated: Option<&Tensor>) -> Vec<Buffer> {
    let mut all = mapped.to_vec();
    if let Some(t) = generated {
        let b = t.shared_buffer();
        if !all.iter().any(|x| std::ptr::eq::<GpuBuffer>(&**x, &*b)) {
            all.push(b);
        }
    }
    all
}

/// One Q8_0 block (f16 scale, 32 int8) as a Q4_0 block (f16 scale, 16
/// bytes of nibbles: value j low, j + 16 high), as llama.cpp's
/// `quantize_row_q4_0_ref` quantizes the block's values.
pub(crate) fn q8_0_to_q4_0(b: &[u8], out: &mut [u8]) {
    let d8 = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
    let x: [f32; 32] = std::array::from_fn(|i| d8 * f32::from(b[2 + i] as i8));
    let max =
        x.iter().copied().fold(0f32, |m, v| if v.abs() > m.abs() { v } else { m });
    let d = max / -8.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    out[..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
    let q = |v: f32| ((v * id + 8.5) as i32).clamp(0, 15) as u8;
    for j in 0..16 {
        out[2 + j] = q(x[j]) | (q(x[j + 16]) << 4);
    }
}

/// Per-KDA-layer raw projection inputs for verify rows `1..rows - 1`
/// (`MAX_VERIFY_ROWS - 2` rows), replayed from the row-0 snapshot in
/// `finish_speculation` when `0 < accepted < rows - 1`.
struct KdaReplay {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    gate: Tensor,
    beta: Tensor,
}

/// Per-trunk-DSA-layer pre-verify `(tail_k, tail_g)` and verify raw `(ik, ig)`
/// rows `0..rows - 1` so `finish_speculation` can restore the incomplete
/// indexer pool's tail on partial rollbacks.
struct DsaTailSave {
    tail_k: Tensor,
    tail_g: Tensor,
    ik: Tensor,
    ig: Tensor,
}

/// One packed allocation per tensor for prefill, with one precomputed view
/// per batch row. Even a short causal row has a full score stride, but the
/// kernels see only its actual width and use the same sums as solo decode.
struct DsaScratch {
    qk_low: Tensor,
    scores: Tensor,
    denom: Tensor,
    lat: Tensor,
    /// The DSA weighted sum's partial sums of a few rows' slot chunks.
    partial: Tensor,
    iq: Tensor,
    iw: Tensor,
    sel: Tensor,
    sel_count: Tensor,
}

impl DsaScratch {
    fn new(ctx: &MetalContext, cfg: &Config, m: usize) -> Result<Self> {
        let f = |n| Tensor::zeros(ctx, &[n], DType::F32);
        let u = |n| Tensor::zeros(ctx, &[n], DType::U32);
        let s = cfg.indexer_selected_limit().next_multiple_of(8);
        Ok(Self {
            qk_low: f(m * cfg.n_head * cfg.kv_lora)?,
            scores: f(m * cfg.n_head * s)?,
            denom: f(m * cfg.n_head)?,
            lat: f(m * cfg.n_head * cfg.kv_lora)?,
            partial: f(MAX_ROWS * k::DSA_LORA_CHUNKS * cfg.n_head * cfg.kv_lora)?,
            iq: f(m * cfg.indexer_heads * cfg.indexer_dim)?,
            iw: f(m * cfg.indexer_heads)?,
            sel: u(m * s)?,
            sel_count: u(m)?,
        })
    }

    fn row(&self, cfg: &Config, i: usize) -> Result<Self> {
        let view = |t: &Tensor, width| t.view(i * width, &[width]);
        let qk = cfg.n_head * cfg.kv_lora;
        let s = cfg.indexer_selected_limit().next_multiple_of(8);
        Ok(Self {
            qk_low: view(&self.qk_low, qk)?,
            scores: view(&self.scores, cfg.n_head * s)?,
            denom: view(&self.denom, cfg.n_head)?,
            lat: view(&self.lat, qk)?,
            partial: view(&self.partial, k::DSA_LORA_CHUNKS * qk)?,
            iq: view(&self.iq, cfg.indexer_heads * cfg.indexer_dim)?,
            iw: view(&self.iw, cfg.indexer_heads)?,
            sel: view(&self.sel, s)?,
            sel_count: view(&self.sel_count, 1)?,
        })
    }

    fn score_pools(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        cfg: &Config,
        st: &Glm53State,
        pooled: &Tensor,
        m: usize,
    ) -> Result<()> {
        k::indexer_scores(
            ctx,
            pass,
            &self.iq,
            &self.iw,
            pooled,
            &st.pool_scores,
            m,
            st.pool_cap,
            st.pos,
            1.0 / ((cfg.indexer_dim * cfg.indexer_heads) as f32).sqrt(),
        )
    }

    fn select(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        cfg: &Config,
        st: &Glm53State,
        m: usize,
    ) -> Result<Rows<'_>> {
        let s = cfg.indexer_selected_limit().next_multiple_of(8);
        k::indexer_topk(
            ctx,
            pass,
            &st.pool_scores,
            &self.sel,
            &self.sel_count,
            m,
            st.pool_cap,
            s,
            st.pos,
            cfg.indexer_top_k / cfg.indexer_pool,
        )?;
        Ok(Rows::Selected { sel: &self.sel, count: s })
    }

    /// The absorbed query projection can overlap all pool scores. Finish
    /// all selections before any session consumes its row of indices.
    fn sessions<'a>(
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        cfg: &Config,
        il: usize,
        scratch: &[Self],
        states: impl ExactSizeIterator<Item = &'a Glm53State> + Clone,
    ) -> Result<()> {
        let n = states.len();
        ensure!(n <= DEFAULT_MAX_BATCH && n <= scratch.len(), "DSA batch of {n}");
        let limit = cfg.indexer_selected_limit();
        let mut sparse = false;
        for (st, sc) in states.clone().zip(scratch) {
            if st.pos + 1 > limit {
                let LayerState::Dsa { pooled, .. } = &st.layers[il] else {
                    anyhow::bail!("layer {il}: expected DSA state");
                };
                sc.score_pools(ctx, pass, cfg, st, pooled, 1)?;
                sparse = true;
            }
        }
        if sparse {
            pass.memory_barrier()?;
        }
        let mut runs = [None; DEFAULT_MAX_BATCH];
        for ((st, sc), dst) in states.zip(scratch).zip(&mut runs) {
            let LayerState::Dsa { latent, .. } = &st.layers[il] else {
                anyhow::bail!("layer {il}: expected DSA state");
            };
            let rows = if st.pos + 1 > limit {
                sc.select(ctx, pass, cfg, st, 1)?
            } else {
                Rows::Causal { pos0: st.pos }
            };
            *dst = Some(k::DsaRun {
                qk_low: &sc.qk_low,
                cache: latent,
                rows,
                scores: &sc.scores,
                denom: &sc.denom,
                lat: &sc.lat,
                partial: &sc.partial,
                s: (st.pos + 1).min(limit).next_multiple_of(8),
            });
        }
        pass.memory_barrier()?;
        k::dsa_group(
            ctx,
            pass,
            runs[..n].iter().flatten().copied(),
            1,
            1.0 / (cfg.key_dim as f32).sqrt(),
        )?;
        pass.memory_barrier()
    }
}

/// Per-step intermediates, for up to [`MAX_ROWS`] rows.
pub struct Scratch {
    pub tokens: Tensor,
    pub h: Tensor,
    hc_partial: Tensor,
    split: Tensor,
    pub xn: Tensor,
    pub attn_out: Tensor,
    pub ffn_out: Tensor,
    // KDA
    kq: Tensor,
    kk: Tensor,
    kv: Tensor,
    kgate: Tensor,
    kbeta: Tensor,
    kog: Tensor,
    klow: Tensor,
    klow2: Tensor,
    kout: Tensor,
    /// BF16: a prompt run's GEMM input rounded once (bf16_input).
    xbf: Tensor,
    /// The conv windows before each chunk of a prompt run's KDA prepare.
    kedges: Tensor,
    // DSA
    qr: Tensor,
    q: Tensor,
    kv_raw: Tensor,
    dsa: DsaScratch,
    dsa_rows: Vec<DsaScratch>,
    heads: Tensor,
    ik: Tensor,
    ig: Tensor,
    // FFN
    fg: Tensor,
    fu: Tensor,
    fmid: Tensor,
    rlogits: Tensor,
    rsel: Tensor,
    rw: Tensor,
    moe_mid: Tensor,
    /// Per layer, a KDA layer's (conv, state) alternates a verify pass
    /// writes (one request at a time decodes: they are the scratch's, not
    /// every session's), views of one allocation.
    kda_alt: Vec<Option<(Tensor, Tensor)>>,
    /// Per KDA layer, raw projections for verify rows `1..rows - 1` so a
    /// partial rollback (`0 < accepted < rows - 1`) replays from `kda_alt`.
    kda_replay: Vec<Option<KdaReplay>>,
    /// Per trunk DSA layer, saved pre-verify tails and verify raw `(ik, ig)`.
    dsa_tail_save: Vec<Option<DsaTailSave>>,
    /// F16: a step's expert activations in the IQ2_XXS dot's pairing.
    xh: Tensor,
    moe_group: k::MoeGroupScratch,
    // Head
    /// The stream mean of the last step's rows (the MTP head's input).
    pub hidden: Tensor,
    hidden_norm: Tensor,
    pub logits: Tensor,
    /// The last (or only) row's logits: `logits[0..vocab]`.
    pub logits_last: Tensor,
    pub(crate) session_samplers: Vec<crate::kernels::sample::SamplerScratch>,
    pub(crate) sampler: SamplerScratch,
    /// U32[2]: the ping-pong slots the in-graph sampler draws into.
    pub next_token: Tensor,
    /// U32[MAX_ROWS]: a verify pass's draws, one a row.
    pub draws: Tensor,
    /// U32[MAX_ROWS]: tokens a verify pass feeds.
    pub spec_tokens: Tensor,
    /// U32[1 + MAX_DRAFTS]: input token at `[0]` and chained drafts at
    /// `[1..=count]`.
    pub mtp_io: Tensor,
    mtp_emb: Tensor,
    mtp_cat: Tensor,
    mtp_x: Tensor,
    mtp_h1: Tensor,
    /// Dedicated post-FFN residual of an MTP chain step so `hidden` is never
    /// clobbered and step `j + 1` reads `mtp_x_out` while `eh_proj` writes
    /// `mtp_x`.
    mtp_x_out: Tensor,
    /// U32[MAX_DRAFTS * S]: per-step cache row lists the MTP head attends.
    mtp_sel: Tensor,
    /// F32[MAX_DRAFTS]: each chained MTP draft's top softmax probability.
    pub mtp_prob: Tensor,
    /// Kept draft distributions for Leviathan-Chen speculative sampling.
    pub(crate) draft_dists: DraftDists,
    /// Draft tokens written via `set_copy_draft_dists` (point-mass `q(d)=1`).
    pub(crate) copy_drafts: Vec<u32>,
    /// Scratch for `argmax_prob_f32` during greedy MTP drafting.
    draft_argmax_sums: Tensor,
    /// Optional per-engine DFlash2 scratch buffers.
    pub(crate) dflash2: Option<crate::dflash2::DFlash2Scratch>,
    /// BF16 dequant / INT8 activation staging for DFlash2 `materialize_ctx`
    /// (`1` element when DFlash2 is disabled).
    pub(crate) dflash2_dequant: Tensor,
}

/// Writes `words` to the start of the U32 tensor `t` and zeroes the rest:
/// staging through this cannot disagree with the tensor's size. GPU idle on
/// `t`.
pub(crate) fn write_words(t: &Tensor, words: &[u32]) -> Result<()> {
    ensure!(t.dtype() == DType::U32, "staging words into a {:?} tensor", t.dtype());
    ensure!(
        words.len() <= t.numel(),
        "{} words do not fit a tensor of {}",
        words.len(),
        t.numel()
    );
    let mut all = vec![0u32; t.numel()];
    all[..words.len()].copy_from_slice(words);
    t.write_bytes(bytemuck::cast_slice(&all))
}

impl Scratch {
    /// Stages a prefill or decode run's token ids (at most PREFILL_ROWS).
    pub(crate) fn stage_tokens(&self, tokens: &[u32]) -> Result<()> {
        write_words(&self.tokens, tokens)
    }

    /// Stages a verify pass's rows: the pending token, then the drafts.
    pub(crate) fn stage_spec_tokens(&self, pending: u32, drafts: &[u32]) -> Result<()> {
        let rows: Vec<u32> =
            std::iter::once(pending).chain(drafts.iter().copied()).collect();
        ensure!(rows.len() <= MAX_ROWS, "verify of {} rows", rows.len());
        write_words(&self.spec_tokens, &rows)
    }

    /// Stages the MTP step's input token (its draft slot cleared).
    pub(crate) fn stage_mtp_token(&self, token: u32) -> Result<()> {
        write_words(&self.mtp_io, &[token])
    }

    #[cfg(test)]
    fn new(ctx: &MetalContext, cfg: &Config) -> Result<Self> {
        Self::new_with_dflash2(ctx, cfg, None)
    }

    fn new_with_dflash2(
        ctx: &MetalContext,
        cfg: &Config,
        df_cfg: Option<&crate::dflash2::DFlash2Config>,
    ) -> Result<Self> {
        let dflash2 = df_cfg
            .map(|c| crate::dflash2::DFlash2Scratch::new(ctx, c, MAX_VERIFY_ROWS, None))
            .transpose()?;
        let dequant_numel = df_cfg.map_or(1, |c| {
            let fc_elems = c.hidden_size * c.target_layer_ids.len() * c.hidden_size;
            #[cfg(target_os = "linux")]
            let i8_elems = crate::kernels::qwen_gguf::gemm_q8_0_i8_scratch_bytes(
                c.sliding_window.max(MAX_VERIFY_ROWS),
                c.target_layer_ids.len() * c.hidden_size,
            )
            .map_or(0, |b| b.div_ceil(2));
            #[cfg(not(target_os = "linux"))]
            let i8_elems = 0usize;
            fc_elems.max(i8_elems).max(1)
        });
        let dflash2_dequant = Tensor::zeros(ctx, &[dequant_numel], DType::BF16)?;
        let (kda_alt, kda_replay) = {
            let p = cfg.kda_projection();
            let conv_len = 3 * (cfg.kda_conv - 1) * p;
            let s_len = cfg.kda_heads * cfg.kda_dim * cfg.kda_dim;
            let n_kda = cfg.kinds.iter().filter(|k| **k == LayerKind::Kda).count();
            // Written by a verify pass before anything reads them.
            let all = Tensor::uninit(ctx, &[n_kda * (conv_len + s_len)], DType::F32)?;
            let replay_rows = MAX_VERIFY_ROWS - 2;
            let rep_proj = replay_rows * p;
            let rep_beta = replay_rows * cfg.kda_heads;
            let rep_per_layer = 4 * rep_proj + rep_beta;
            let rep_all = Tensor::uninit(ctx, &[n_kda * rep_per_layer], DType::F32)?;
            let mut at = 0;
            let mut rat = 0;
            let mut alt = Vec::with_capacity(cfg.n_layer);
            let mut replay = Vec::with_capacity(cfg.n_layer);
            for il in 0..cfg.n_layer {
                if cfg.kinds[il] == LayerKind::Kda {
                    let conv = all.view(at, &[conv_len])?;
                    let s = all.view(at + conv_len, &[s_len])?;
                    at += conv_len + s_len;
                    alt.push(Some((conv, s)));
                    let q = rep_all.view(rat, &[rep_proj])?;
                    let k = rep_all.view(rat + rep_proj, &[rep_proj])?;
                    let v = rep_all.view(rat + 2 * rep_proj, &[rep_proj])?;
                    let gate = rep_all.view(rat + 3 * rep_proj, &[rep_proj])?;
                    let beta = rep_all.view(rat + 4 * rep_proj, &[rep_beta])?;
                    rat += rep_per_layer;
                    replay.push(Some(KdaReplay { q, k, v, gate, beta }));
                } else {
                    alt.push(None);
                    replay.push(None);
                }
            }
            (alt, replay)
        };
        let dsa_tail_save = {
            let tail_len = 4 * cfg.indexer_dim;
            let save_rows_len = MAX_DRAFTS * cfg.indexer_dim;
            let per_layer = 2 * tail_len + 2 * save_rows_len;
            let n_trunk_dsa = cfg.kinds[..cfg.n_trunk]
                .iter()
                .filter(|k| **k == LayerKind::Dsa)
                .count();
            let all = Tensor::zeros(ctx, &[n_trunk_dsa * per_layer], DType::F32)?;
            let mut at = 0;
            let mut saves = Vec::with_capacity(cfg.n_layer);
            for il in 0..cfg.n_layer {
                if il < cfg.n_trunk && cfg.kinds[il] == LayerKind::Dsa {
                    let tail_k = all.view(at, &[tail_len])?;
                    let tail_g = all.view(at + tail_len, &[tail_len])?;
                    let ik = all.view(at + 2 * tail_len, &[save_rows_len])?;
                    let ig =
                        all.view(at + 2 * tail_len + save_rows_len, &[save_rows_len])?;
                    at += per_layer;
                    saves.push(Some(DsaTailSave { tail_k, tail_g, ik, ig }));
                } else {
                    saves.push(None);
                }
            }
            saves
        };
        let m = PREFILL_ROWS;
        let f = |n: usize| Tensor::zeros(ctx, &[n], DType::F32);
        let u = |n: usize| Tensor::zeros(ctx, &[n], DType::U32);
        let p = cfg.kda_projection();
        let hq = cfg.n_head * cfg.key_dim;
        let s = cfg.indexer_selected_limit().next_multiple_of(8);
        // Logits of every row only for steps of up to MAX_ROWS (verify,
        // scoring): 256 rows would be 158 MB.
        let dsa = DsaScratch::new(ctx, cfg, m)?;
        let dsa_rows =
            (0..DEFAULT_MAX_BATCH).map(|i| dsa.row(cfg, i)).collect::<Result<_>>()?;
        let logits = f(MAX_ROWS * cfg.vocab)?;
        Ok(Self {
            logits_last: logits.view(0, &[cfg.vocab])?,
            tokens: u(m)?,
            h: f(m * cfg.hc_dim())?,
            hc_partial: f(m * k::hc_mix_groups(cfg.hidden) * 25)?,
            split: f(m * cfg.hc_mix())?,
            xn: f(m * cfg.hidden)?,
            attn_out: f(m * cfg.hidden)?,
            ffn_out: f(m * cfg.hidden)?,
            kq: f(m * p)?,
            kk: f(m * p)?,
            kv: f(m * p)?,
            kgate: f(m * p)?,
            kbeta: f(m * cfg.kda_heads)?,
            kog: f(m * p)?,
            klow: f(m * cfg.kda_dim)?,
            klow2: f(m * cfg.kda_dim)?,
            kout: f(m * p)?,
            xbf: Tensor::zeros(
                ctx,
                &[m * [
                    cfg.hidden,
                    p,
                    cfg.ff_dense,
                    cfg.ff_expert,
                    cfg.n_head * cfg.value_dim,
                    cfg.q_lora,
                ]
                .into_iter()
                .max()
                .unwrap_or(0)],
                DType::BF16,
            )?,
            kedges: f(k::kda_edges_len(m, cfg.kda_heads))?,
            qr: f(m * cfg.q_lora)?,
            q: f(m * hq)?,
            kv_raw: f(m * cfg.kv_lora)?,
            dsa,
            dsa_rows,
            heads: f(m * cfg.n_head * cfg.value_dim)?,
            ik: f(m * cfg.indexer_dim)?,
            ig: f(m * cfg.indexer_dim)?,
            fg: f(m * cfg.ff_dense)?,
            fu: f(m * cfg.ff_dense)?,
            fmid: f(m * cfg.ff_dense)?,
            rlogits: f(m * cfg.n_expert)?,
            rsel: u(m * cfg.n_expert_used)?,
            rw: f(m * cfg.n_expert_used)?,
            moe_mid: f(MAX_ROWS * cfg.n_expert_used * cfg.ff_expert)?,
            xh: Tensor::zeros(ctx, &[MAX_ROWS * cfg.hidden], DType::F16)?,
            moe_group: k::MoeGroupScratch::new(
                ctx,
                m * cfg.n_expert_used,
                cfg.n_expert,
                cfg.ff_expert,
                cfg.hidden,
            )?,
            hidden: f(m * cfg.hidden)?,
            hidden_norm: f(m * cfg.hidden)?,
            logits,
            session_samplers: Vec::new(),
            sampler: SamplerScratch::new(ctx, cfg.vocab)?,
            next_token: u(2)?,
            // A verify pass's rows, not a prefill run's.
            draws: u(MAX_ROWS)?,
            spec_tokens: u(MAX_ROWS)?,
            mtp_io: u(1 + MAX_DRAFTS)?,
            mtp_emb: f(cfg.hc_dim())?,
            mtp_cat: f(2 * cfg.hidden)?,
            mtp_x: f(cfg.hidden)?,
            mtp_h1: f(cfg.hidden)?,
            mtp_x_out: f(cfg.hidden)?,
            mtp_sel: u(MAX_DRAFTS * s)?,
            mtp_prob: f(MAX_DRAFTS)?,
            draft_dists: DraftDists::new(ctx, MAX_DRAFTS)?,
            copy_drafts: Vec::new(),
            draft_argmax_sums: f(crate::kernels::elementwise::ARGMAX_GROUPS)?,
            kda_alt,
            kda_replay,
            dsa_tail_save,
            dflash2,
            dflash2_dequant,
        })
    }

    /// The sampler's buffers.
    pub fn sampler(&self) -> &SamplerScratch {
        &self.sampler
    }
}

/// Which rows' logits a forward step computes into `Scratch::logits`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Logits {
    None,
    /// The last row's, at `logits[0..vocab]`.
    Last,
    /// Every row's, row `i` at `logits[i * vocab..]` (scoring).
    All,
}

/// What a traced forward reads back after each layer (row-major over the
/// step's rows).
#[derive(Default, Clone)]
pub struct LayerTrace {
    pub attn_in: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub ffn_in: Vec<f32>,
    pub ffn_out: Vec<f32>,
    pub h: Vec<f32>,
}

/// One layer of [`Glm53Model::step_layers`], row-major over the step's rows.
#[derive(Default, Clone)]
pub struct StepLayer {
    pub attn_out: Vec<f32>,
    /// The FFN's input (after the HC pre).
    pub ffn_in: Vec<f32>,
    pub ffn_out: Vec<f32>,
    /// Routed layers: each row's selected experts, as the GPU chose them.
    pub sel: Vec<u32>,
    /// Routed layers: each row's 8th-best minus 9th-best selection score
    /// (sigmoid(logit) + bias), reconstructed on the CPU (its own `exp`)
    /// from the GPU's router logits: near-tie evidence, not the GPU's own
    /// scores.
    pub margin: Vec<f32>,
    /// Routed layers: each row's selection scores of every expert, by expert,
    /// reconstructed as `margin` is.
    pub scores: Vec<f32>,
}

/// The first fed position below `end`, and its layer, where two runs'
/// routing records (by state position: per layer the sorted selected
/// experts) differ; positions only one run has are skipped. `end` limits
/// the search to the rows both runs fed with the same tokens: for outputs
/// that first differ at decode token `d` after a prompt of `n` tokens it is
/// `n + d` (position `n + d - 1` consumes the last common token).
pub fn first_routing_difference(
    a: &std::collections::BTreeMap<usize, Vec<Vec<u32>>>,
    b: &std::collections::BTreeMap<usize, Vec<Vec<u32>>>,
    end: usize,
) -> Option<(usize, usize)> {
    a.range(..end).find_map(|(&p, la)| {
        let lb = b.get(&p)?;
        la.iter().zip(lb).position(|(x, y)| x != y).map(|il| (p, il))
    })
}

impl Glm53Model {
    /// Feeds `tokens` (at most [`MAX_ROWS`]) at the state's position and
    /// leaves the last row's logits in `scratch.logits` when `logits`.
    pub fn forward(
        &self,
        ctx: &MetalContext,
        st: &mut Glm53State,
        sc: &mut Scratch,
        tokens: &[u32],
        logits: bool,
    ) -> Result<()> {
        let l = if logits { Logits::Last } else { Logits::None };
        self.forward_inner(ctx, st, sc, tokens, l, None)
    }

    /// A decode/verify step of `tokens` (at most [`MAX_ROWS`]) through the
    /// production kernels (`run_step`'s), one pass a layer, reading each
    /// layer's intermediates back (diagnostics: `lily-glm53 spec-diff`).
    /// Advances the state; returns the layers and every row's logits.
    pub fn step_layers(
        &self,
        ctx: &MetalContext,
        st: &mut Glm53State,
        sc: &mut Scratch,
        tokens: &[u32],
    ) -> Result<(Vec<StepLayer>, Vec<f32>)> {
        let cfg = &self.cfg;
        let m = tokens.len();
        ensure!((1..=MAX_ROWS).contains(&m), "step of {m} rows");
        ensure!(st.pos + m <= st.capacity, "state capacity {}", st.capacity);
        sc.stage_tokens(tokens)?;
        let snap = (m > 1).then_some(0);
        let mut out = Vec::with_capacity(cfg.n_trunk);
        for il in 0..cfg.n_trunk {
            let pass = self.begin(ctx)?;
            let r = il..il + 1;
            self.encode_layers(
                ctx,
                &pass,
                st,
                sc,
                &sc.tokens,
                m,
                Logits::All,
                snap,
                r,
            )?;
            pass.commit_wait()?;
            let mut l = StepLayer {
                attn_out: read(&sc.attn_out, m * cfg.hidden)?,
                ffn_in: read(&sc.xn, m * cfg.hidden)?,
                ffn_out: read(&sc.ffn_out, m * cfg.hidden)?,
                ..Default::default()
            };
            if let FfnW::Moe { bias, .. } = &self.layers[il].ffn {
                let (e, k) = (cfg.n_expert, cfg.n_expert_used);
                l.sel = sc.rsel.to_u32()?[..m * k].to_vec();
                let logits = read(&sc.rlogits, m * e)?;
                let bias = bias.to_f32()?;
                for row in logits.chunks(e) {
                    let mut sc: Vec<f32> = row
                        .iter()
                        .zip(&bias)
                        .map(|(&x, &b)| 1.0 / (1.0 + (-x).exp()) + b)
                        .collect();
                    l.scores.extend_from_slice(&sc);
                    sc.sort_by(|a, b| b.total_cmp(a));
                    l.margin.push(sc[k - 1] - sc[k]);
                }
            }
            out.push(l);
        }
        let logits = read(&sc.logits, m * cfg.vocab)?;
        st.pos += m;
        Ok((out, logits))
    }

    /// [`Self::forward`] with the logits of every row.
    pub fn forward_all_logits(
        &self,
        ctx: &MetalContext,
        st: &mut Glm53State,
        sc: &mut Scratch,
        tokens: &[u32],
    ) -> Result<()> {
        self.forward_inner(ctx, st, sc, tokens, Logits::All, None)
    }

    /// [`Self::forward`] committing after every trunk layer and reading its
    /// intermediates back.
    pub fn forward_traced(
        &self,
        ctx: &MetalContext,
        st: &mut Glm53State,
        sc: &mut Scratch,
        tokens: &[u32],
        trace: &mut Vec<LayerTrace>,
    ) -> Result<()> {
        self.forward_inner(ctx, st, sc, tokens, Logits::Last, Some(trace))
    }

    /// Feeds a whole prompt in runs of [`MAX_ROWS`] rows.
    pub fn prefill(
        &self,
        ctx: &MetalContext,
        st: &mut Glm53State,
        sc: &mut Scratch,
        tokens: &[u32],
    ) -> Result<()> {
        let n = tokens.len();
        for (i, chunk) in tokens.chunks(PREFILL_ROWS).enumerate() {
            let last = (i + 1) * PREFILL_ROWS >= n;
            self.forward(ctx, st, sc, chunk, last)?;
        }
        Ok(())
    }

    fn forward_inner(
        &self,
        ctx: &MetalContext,
        st: &mut Glm53State,
        sc: &mut Scratch,
        tokens: &[u32],
        want_logits: Logits,
        trace: Option<&mut Vec<LayerTrace>>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let m = tokens.len();
        ensure!((1..=PREFILL_ROWS).contains(&m), "forward of {m} rows");
        let pos0 = st.pos;
        ensure!(
            pos0 + m <= st.capacity,
            "state capacity {} for position {}",
            st.capacity,
            pos0 + m
        );
        sc.stage_tokens(tokens)?;
        let Some(trace) = trace else {
            self.run_rows(ctx, st, sc, m, want_logits, |_| Ok(()))?;
            st.pos += m;
            return Ok(());
        };
        let mut pass = ctx.begin()?;
        k::embed(ctx, &pass, &self.embed, &sc.tokens, &sc.h, m)?;
        for il in 0..cfg.n_trunk {
            let l = &self.layers[il];
            let [hc_a, hc_f] = l.hc.as_ref().expect("trunk layer has HC");
            self.hc_pre(ctx, &pass, sc, hc_a, &l.attn_norm, m, None)?;
            pass.commit_wait()?;
            pass = ctx.begin()?;
            let attn_in = read(&sc.xn, m * cfg.hidden)?;
            self.attention(
                ctx,
                &pass,
                &Layout::Sequence { state: st, len: m },
                sc,
                &l.attn,
                il,
                None,
                None,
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
            self.hc_pre(ctx, &pass, sc, hc_f, &l.ffn_norm, m, None)?;
            pass.commit_wait()?;
            pass = ctx.begin()?;
            let ffn_in = read(&sc.xn, m * cfg.hidden)?;
            self.ffn(ctx, &pass, sc, &l.ffn, m)?;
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
            pass.commit_wait()?;
            pass = ctx.begin()?;
            trace.push(LayerTrace {
                attn_in,
                attn_out: read(&sc.attn_out, m * cfg.hidden)?,
                ffn_in,
                ffn_out: read(&sc.ffn_out, m * cfg.hidden)?,
                h: read(&sc.h, m * cfg.hc_dim())?,
            });
        }
        self.encode_head(ctx, &pass, sc, m, want_logits)?;
        pass.commit_wait()?;
        st.pos += m;
        Ok(())
    }

    /// Encodes one step of `m` rows at the state's position into `pass`,
    /// reading the token ids from `tokens` (U32, `m` words) on the GPU,
    /// without advancing the state.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        st: &Glm53State,
        sc: &Scratch,
        tokens: &Tensor,
        m: usize,
        logits: Logits,
        snap: Option<usize>,
    ) -> Result<()> {
        self.encode_layers_with_aux(
            ctx,
            pass,
            st,
            sc,
            tokens,
            m,
            logits,
            snap,
            0..self.cfg.n_trunk,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_with_aux(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        st: &Glm53State,
        sc: &Scratch,
        tokens: &Tensor,
        m: usize,
        logits: Logits,
        snap: Option<usize>,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
    ) -> Result<()> {
        self.encode_layers_with_aux(
            ctx,
            pass,
            st,
            sc,
            tokens,
            m,
            logits,
            snap,
            0..self.cfg.n_trunk,
            dflash2_aux,
        )
    }

    /// [`Self::encode`] of trunk layers `layers` only: the embedding when
    /// they start at layer 0, the final HC post and the head when they end
    /// at the last layer. Consecutive ranges in consecutive passes make one
    /// step.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_layers(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        st: &Glm53State,
        sc: &Scratch,
        tokens: &Tensor,
        m: usize,
        logits: Logits,
        snap: Option<usize>,
        layers: std::ops::Range<usize>,
    ) -> Result<()> {
        self.encode_layers_with_aux(
            ctx, pass, st, sc, tokens, m, logits, snap, layers, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_layers_with_aux(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        st: &Glm53State,
        sc: &Scratch,
        tokens: &Tensor,
        m: usize,
        logits: Logits,
        snap: Option<usize>,
        layers: std::ops::Range<usize>,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
    ) -> Result<()> {
        let pos0 = st.pos;
        ensure!((1..=PREFILL_ROWS).contains(&m), "step of {m} rows");
        ensure!(logits != Logits::All || m <= MAX_ROWS, "logits of {m} rows");
        ensure!(
            pos0 + m <= st.capacity,
            "state capacity {} for position {}",
            st.capacity,
            pos0 + m
        );
        self.encode_rows(
            ctx,
            pass,
            &Layout::Sequence { state: st, len: m },
            sc,
            tokens,
            logits,
            snap,
            layers,
            dflash2_aux,
        )
    }

    /// Share the weight reads across sessions. Only attention needs to
    /// distinguish a sequence from independent decode rows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_rows(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layout: &Layout<'_, Glm53State>,
        sc: &Scratch,
        tokens: &Tensor,
        logits: Logits,
        snap: Option<usize>,
        layers: std::ops::Range<usize>,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let m = layout.len();
        ensure!(layers.end <= cfg.n_trunk, "layers {layers:?}");
        if layers.start == 0 {
            k::embed(ctx, pass, &self.embed, tokens, &sc.h, m)?;
            pass.memory_barrier()?;
        }
        for il in layers.clone() {
            let l = &self.layers[il];
            let [hc_a, hc_f] = l.hc.as_ref().expect("trunk layer has HC");
            // Each HC pre applies the HC post of the sublayer before it, unless
            // the previous layer flushed `hc_post` early to capture its
            // contracted stream mean for DFlash2.
            let prev_flushed = il > 0
                && dflash2_aux.is_some()
                && self.dflash2.as_ref().is_some_and(|df| {
                    df.config.tap_index_at_layer_exit(il - 1).is_some()
                });
            let prev = (il > 0 && !prev_flushed).then_some(&sc.ffn_out);
            self.hc_pre(ctx, pass, sc, hc_a, &l.attn_norm, m, prev)?;
            self.attention(ctx, pass, layout, sc, &l.attn, il, snap, None)?;
            self.hc_pre(ctx, pass, sc, hc_f, &l.ffn_norm, m, Some(&sc.attn_out))?;
            self.ffn(ctx, pass, sc, &l.ffn, m)?;
            if let (Some(df), Some((dst_aux, skip, count))) =
                (&self.dflash2, dflash2_aux)
                && let Some(tap) = df.config.tap_index_at_layer_exit(il)
            {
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
                crate::kernels::dflash2::pack_aux_hc_mean_f32_bf16(
                    ctx,
                    pass,
                    &sc.h,
                    dst_aux,
                    cfg.hidden,
                    cfg.n_hc,
                    df.config.target_layer_ids.len(),
                    tap,
                    skip,
                    count,
                )?;
                pass.memory_barrier()?;
            }
        }
        if layers.end < cfg.n_trunk {
            return Ok(());
        }
        let last_flushed = dflash2_aux.is_some()
            && self.dflash2.as_ref().is_some_and(|df| {
                df.config.tap_index_at_layer_exit(cfg.n_trunk - 1).is_some()
            });
        if !last_flushed {
            k::hc_post(ctx, pass, &sc.h, &sc.ffn_out, &sc.split, &sc.h, m, cfg.hidden)?;
            pass.memory_barrier()?;
        }
        self.encode_head(ctx, pass, sc, m, logits)
    }

    /// Runs a step of the `m` rows staged in `sc.tokens` at the state's
    /// position (without advancing it), `tail` encoded at its end, and
    /// waits. A run of prompt rows takes a pass a layer: its dispatches run
    /// for milliseconds each, and the kernel driver times a command buffer
    /// from its submission (about two seconds), so one batched command
    /// buffer of a 1 024-row run, queued behind others or another client's
    /// work, ran out of time. At most two layers' passes are in flight.
    pub fn run_rows(
        &self,
        ctx: &MetalContext,
        st: &Glm53State,
        sc: &Scratch,
        m: usize,
        logits: Logits,
        tail: impl FnOnce(&ComputePass<'_>) -> Result<()>,
    ) -> Result<()> {
        self.run_rows_with_aux(ctx, st, sc, m, logits, None, tail)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_rows_with_aux(
        &self,
        ctx: &MetalContext,
        st: &Glm53State,
        sc: &Scratch,
        m: usize,
        logits: Logits,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
        tail: impl FnOnce(&ComputePass<'_>) -> Result<()>,
    ) -> Result<()> {
        let n = self.cfg.n_trunk;
        if m <= MAX_ROWS {
            return self.run_step_with_aux(
                ctx,
                st,
                sc,
                &sc.tokens,
                m,
                logits,
                None,
                dflash2_aux,
                tail,
            );
        }
        let mut pending: std::collections::VecDeque<crate::metal::PendingPass<'_>> =
            std::collections::VecDeque::new();
        let mut tail = Some(tail);
        for il in 0..n {
            let pass = self.begin(ctx)?;
            self.encode_layers_with_aux(
                ctx,
                &pass,
                st,
                sc,
                &sc.tokens,
                m,
                logits,
                None,
                il..il + 1,
                dflash2_aux,
            )?;
            // At most two passes in flight: wait for the oldest before
            // submitting a third.
            while pending.len() >= 2 {
                pending.pop_front().expect("in flight").wait()?;
            }
            if il + 1 == n {
                (tail.take().expect("tail runs once"))(&pass)?;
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

    /// Runs a step of `m` <= [`MAX_ROWS`] rows synchronously (the verify
    /// pass, `forward` and `run_rows`; tokens read from `tokens` on the
    /// GPU), `tail` encoded at its end, and waits. The engine's ordinary
    /// decode step (`encode_decode_step`) stays one pass: the generation
    /// loop encodes it while the step before runs. Here the step goes to
    /// the GPU in four passes, the first after two layers are encoded, so
    /// the GPU works while the host encodes the rest: in a speculative loop
    /// the host waits for every pass and its CPU slows down, and one pass a
    /// step left the GPU idle for its whole encoding. Verify pass on code
    /// (2026-11-14): one pass 39.1-39.2 ms, halves 37.7-37.9, thirds
    /// 36.9-37.6, layers 0-2 then thirds 36.86-36.90.
    ///
    /// Not transactional: when encoding a later pass (or `tail`) fails, the
    /// passes before it have run (they are waited for before the error
    /// returns), so the recurrent state and caches are partly advanced
    /// while `st.pos` is not. Discard the state or restore a snapshot taken
    /// before the step.
    #[allow(clippy::too_many_arguments)]
    pub fn run_step(
        &self,
        ctx: &MetalContext,
        st: &Glm53State,
        sc: &Scratch,
        tokens: &Tensor,
        m: usize,
        logits: Logits,
        snap: Option<usize>,
        tail: impl FnOnce(&ComputePass<'_>) -> Result<()>,
    ) -> Result<()> {
        self.run_step_with_aux(ctx, st, sc, tokens, m, logits, snap, None, tail)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_step_with_aux(
        &self,
        ctx: &MetalContext,
        st: &Glm53State,
        sc: &Scratch,
        tokens: &Tensor,
        m: usize,
        logits: Logits,
        snap: Option<usize>,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
        tail: impl FnOnce(&ComputePass<'_>) -> Result<()>,
    ) -> Result<()> {
        let n = self.cfg.n_trunk;
        let cuts = [0, 2.min(n), n / 3, 2 * n / 3];
        let mut pending = Vec::with_capacity(cuts.len());
        for w in cuts.windows(2) {
            if w[1] > w[0] {
                let pass = self.begin(ctx)?;
                self.encode_layers_with_aux(
                    ctx,
                    &pass,
                    st,
                    sc,
                    tokens,
                    m,
                    logits,
                    snap,
                    w[0]..w[1],
                    dflash2_aux,
                )?;
                pending.push(pass.commit()?);
            }
        }
        let pass = self.begin(ctx)?;
        let last = cuts[cuts.len() - 1].max(cuts[1]);
        self.encode_layers_with_aux(
            ctx,
            &pass,
            st,
            sc,
            tokens,
            m,
            logits,
            snap,
            last..n,
            dflash2_aux,
        )?;
        tail(&pass)?;
        let r = pass.commit_wait();
        for p in pending {
            p.wait()?;
        }
        r
    }

    /// Embeds `dsc.block_ids[0..attn_len]` into `dsc.x`, runs DFlash2's
    /// 5-layer bidirectional block, projects the `limit` prediction rows
    /// through `self.draft_head` (`Q4_0`) or `self.output` (`Q8_0`), and runs
    /// `topk16` + the bilinear Markov selector into `sc.mtp_io[1..=limit]`,
    /// `sc.mtp_prob[0..limit]`, and `sc.draft_dists`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_dflash2_draft(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        dst: &crate::dflash2::DFlash2State,
        dsc: &crate::dflash2::DFlash2Scratch,
        sc: &Scratch,
        base_pos: usize,
        limit: usize,
        params: &SamplingParams,
        rng_step: usize,
    ) -> Result<()> {
        let df = self
            .dflash2
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no DFlash2 weights"))?;
        let cfg = &self.cfg;
        let attn_len = df.config.attn_block_len(limit);
        k::embed(ctx, pass, &self.embed, &dsc.block_ids, &sc.h, attn_len)?;
        pass.memory_barrier()?;
        crate::kernels::dflash2::extract_stream0_f32_bf16(
            ctx, pass, &sc.h, &dsc.x, attn_len, cfg.n_hc, cfg.hidden,
        )?;
        pass.memory_barrier()?;
        let pred_hs = df.encode_draft_block_body(
            ctx,
            pass,
            dst,
            dsc,
            crate::kernels::Pos::host(base_pos),
            0,
            limit,
            &sc.dflash2_dequant,
        )?;
        crate::kernels::dflash2::cast_bf16_to_f32(
            ctx,
            pass,
            &pred_hs,
            &sc.hidden_norm,
            limit * cfg.hidden,
        )?;
        pass.memory_barrier()?;
        let head = self.draft_head.as_ref().unwrap_or(&self.output);
        let pred_logits = crate::moe_ffn::prefix_rows(&dsc.pred_logits, limit)?;
        gemv_chunked(ctx, pass, head, &sc.hidden_norm, &pred_logits, limit)?;
        pass.memory_barrier()?;
        let out_tokens = sc.mtp_io.view(1, &[limit])?;
        let out_probs = sc.mtp_prob.view(0, &[limit])?;
        df.encode_draft_block_tail(
            ctx,
            pass,
            dsc,
            &pred_hs,
            &pred_logits,
            crate::kernels::dflash2::TopkLayout::Full,
            &dsc.block_ids,
            limit,
            params,
            rng_step,
            &out_tokens,
            &out_probs,
            &sc.draft_dists,
            &sc.dflash2_dequant,
        )
    }

    fn encode_head(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        m: usize,
        logits: Logits,
    ) -> Result<()> {
        let cfg = &self.cfg;
        // The stream mean is kept (the MTP head reads it) even without logits.
        let (first, rows) = if logits == Logits::All { (0, m) } else { (m - 1, 1) };
        let h = sc.h.view(first * cfg.hc_dim(), &[rows * cfg.hc_dim()])?;
        k::hc_mean(ctx, pass, &h, &sc.hidden, rows, cfg.hidden)?;
        pass.memory_barrier()?;
        if logits == Logits::None {
            return Ok(());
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
        gemv_chunked(ctx, pass, &self.output, &sc.hidden_norm, &sc.logits, rows)?;
        pass.memory_barrier()
    }

    /// Pre-builds the `count` (`1..=MAX_DRAFTS`) dense-window row lists in
    /// `sc.mtp_sel` for a chained MTP pass starting at position `p` (GPU idle
    /// on `sc.mtp_sel`).
    pub(crate) fn prepare_mtp_sel(
        &self,
        st: &Glm53State,
        sc: &Scratch,
        p: usize,
        count: usize,
    ) -> Result<()> {
        ensure!((1..=MAX_DRAFTS).contains(&count), "MTP selection for {count} steps");
        let limit = self.cfg.indexer_selected_limit();
        let s = limit.next_multiple_of(8);
        let rows = mtp_sel_rows(st.mtp_min, p, count, limit);
        let dst = sc.mtp_sel.view(0, &[count * s])?;
        write_words(&dst, &rows)
    }

    fn encode_mtp_input(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        token: &Tensor,
        hidden: &Tensor,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let l = &self.layers[cfg.mtp_layer()];
        let nx = &self.nextn;
        k::embed(ctx, pass, &self.embed, token, &sc.mtp_emb, 1)?;
        pass.memory_barrier()?;
        let e = sc.mtp_emb.view(0, &[cfg.hidden])?;
        let cat_e = sc.mtp_cat.view(0, &[cfg.hidden])?;
        let cat_h = sc.mtp_cat.view(cfg.hidden, &[cfg.hidden])?;
        k::rmsnorm(ctx, pass, &e, Some(&nx.enorm), &cat_e, 1, cfg.hidden, cfg.rms_eps)?;
        k::rmsnorm(
            ctx,
            pass,
            hidden,
            Some(&nx.hnorm),
            &cat_h,
            1,
            cfg.hidden,
            cfg.rms_eps,
        )?;
        pass.memory_barrier()?;
        k::gemv(ctx, pass, &nx.eh_proj, &sc.mtp_cat, &sc.mtp_x, 1)?;
        pass.memory_barrier()?;
        k::rmsnorm(
            ctx,
            pass,
            &sc.mtp_x,
            Some(&l.attn_norm),
            &sc.xn,
            1,
            cfg.hidden,
            cfg.rms_eps,
        )?;
        pass.memory_barrier()
    }

    /// Runs the MTP block's input projection and latent-cache store at
    /// position `p` without running attention, FFN, or the draft head: used to
    /// catch up exact trunk latents (overwriting any speculative latents from
    /// the previous chain).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_mtp_catchup(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        st: &Glm53State,
        sc: &Scratch,
        token: &Tensor,
        hidden: &Tensor,
        p: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let il = cfg.mtp_layer();
        let l = &self.layers[il];
        self.encode_mtp_input(ctx, pass, sc, token, hidden)?;
        let (AttnW::Dsa(w), LayerState::Dsa { latent, .. }) = (&l.attn, &st.layers[il])
        else {
            anyhow::bail!("the MTP block's attention is not DSA");
        };
        k::gemv(ctx, pass, &w.kv_a, &sc.xn, &sc.kv_raw, 1)?;
        pass.memory_barrier()?;
        k::kv_store(ctx, pass, &sc.kv_raw, &w.kv_a_norm, latent, p, 1, cfg.rms_eps)?;
        pass.memory_barrier()
    }

    /// Chains `count` (`1..=MAX_DRAFTS`) MTP draft steps inside a single
    /// command buffer starting at main position `p`.
    ///
    /// Step `0` consumes `token0` and trunk `hidden0`, writes the exact MTP
    /// latent at `p`, and draws `draft_0` into `sc.mtp_io[1]`. Steps
    /// `j = 1..count` consume `sc.mtp_io[j]` (`draft_{j - 1}`) and the
    /// previous step's post-FFN residual (`sc.mtp_x_out`, leaving trunk
    /// `sc.hidden` untouched), write a speculative latent at `p + j`, attend
    /// `sc.mtp_sel[j * s..]` (staged via [`Self::prepare_mtp_sel`] before
    /// starting `pass`), and draw `draft_j` into `sc.mtp_io[1 + j]`. Each step
    /// exports its kept distribution to `sc.draft_dists.slot(j)` and raw top
    /// probability to `sc.mtp_prob[j]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_mtp_chain(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        st: &Glm53State,
        sc: &Scratch,
        token0: &Tensor,
        hidden0: &Tensor,
        p: usize,
        count: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<()> {
        ensure!((1..=MAX_DRAFTS).contains(&count), "MTP chain of {count} steps");
        ensure!(
            p + count <= st.capacity,
            "state capacity {} for MTP chain ending at {}",
            st.capacity,
            p + count
        );
        let cfg = &self.cfg;
        let il = cfg.mtp_layer();
        let l = &self.layers[il];
        let nx = &self.nextn;
        let s = cfg.indexer_selected_limit().next_multiple_of(8);
        let head = self.draft_head.as_ref().unwrap_or(&self.output);
        let head_params = draft_params(params);
        for j in 0..count {
            let tok = if j == 0 { token0.clone() } else { sc.mtp_io.view(j, &[1])? };
            let hin = if j == 0 { hidden0.clone() } else { sc.mtp_x_out.clone() };
            self.encode_mtp_input(ctx, pass, sc, &tok, &hin)?;
            let sel = sc.mtp_sel.view(j * s, &[s])?;
            self.attention(
                ctx,
                pass,
                &Layout::Sequence { state: st, len: 1 },
                sc,
                &l.attn,
                il,
                None,
                Some((p + j, &sel)),
            )?;
            k::add(ctx, pass, &sc.mtp_x, &sc.attn_out, &sc.mtp_h1, cfg.hidden)?;
            pass.memory_barrier()?;
            k::rmsnorm(
                ctx,
                pass,
                &sc.mtp_h1,
                Some(&l.ffn_norm),
                &sc.xn,
                1,
                cfg.hidden,
                cfg.rms_eps,
            )?;
            pass.memory_barrier()?;
            self.ffn(ctx, pass, sc, &l.ffn, 1)?;
            k::add(ctx, pass, &sc.mtp_h1, &sc.ffn_out, &sc.mtp_x_out, cfg.hidden)?;
            pass.memory_barrier()?;
            k::rmsnorm(
                ctx,
                pass,
                &sc.mtp_x_out,
                Some(&nx.shared_head_norm),
                &sc.hidden_norm,
                1,
                cfg.hidden,
                cfg.rms_eps,
            )?;
            pass.memory_barrier()?;
            k::gemv(ctx, pass, head, &sc.hidden_norm, &sc.logits, 1)?;
            pass.memory_barrier()?;
            let out = sc.mtp_io.view(1 + j, &[1])?;
            let prob = sc.mtp_prob.view(j, &[1])?;
            let dist = sc.draft_dists.slot(j)?;
            sample_draft_prob_f32(
                ctx,
                pass,
                &sc.logits_last,
                &sc.sampler,
                &head_params,
                draft_step(step0 + j),
                &out,
                &dist,
                &prob,
                &sc.draft_argmax_sums,
            )?;
            pass.memory_barrier()?;
        }
        Ok(())
    }

    /// One MTP step (ds4 `glm_graph_mtp_step`) at main position `p`: the
    /// token at `p + 1` (`token`, U32 `[1]`) and the main model's stream mean at
    /// `p` (`hidden`, 4096 f32) through the nextn block, whose latent row `p`
    /// it writes; with `draft`, the shared head's greedy token for `p + 2`
    /// goes to `sc.mtp_io[1]`. The head attends its own rows from
    /// `st.mtp_min` (at most the dense window: ds4 attends the whole run).
    /// Host-writes the row list, so the GPU must be idle on the scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_mtp(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        st: &Glm53State,
        sc: &Scratch,
        token: &Tensor,
        hidden: &Tensor,
        p: usize,
        draft: bool,
    ) -> Result<()> {
        if !draft {
            return self.encode_mtp_catchup(ctx, pass, st, sc, token, hidden, p);
        }
        self.prepare_mtp_sel(st, sc, p, 1)?;
        self.encode_mtp_chain(
            ctx,
            pass,
            st,
            sc,
            token,
            hidden,
            p,
            1,
            &SamplingParams::greedy(),
            0,
        )
    }

    /// Replays `rows` (`1..=MAX_VERIFY_ROWS - 2`) accepted draft rows of every
    /// KDA layer from its row-0 snapshot (already swapped into `st.layers`)
    /// using the raw projections saved in `sc.kda_replay` during `verify`.
    /// Each KDA layer writes its discarded output to a disjoint slice of
    /// `sc.kout` so layers never race.
    pub(crate) fn encode_replay_kda(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        st: &Glm53State,
        sc: &Scratch,
        rows: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let max_replay = MAX_VERIFY_ROWS - 2;
        ensure!(
            (1..=max_replay).contains(&rows),
            "KDA replay of {rows} rows (max {max_replay})"
        );
        let proj = cfg.kda_projection();
        let mut kda_idx = 0usize;
        for il in 0..cfg.n_trunk {
            let (AttnW::Kda(w), LayerState::Kda { conv, s }, Some(rep)) =
                (&self.layers[il].attn, &st.layers[il], &sc.kda_replay[il])
            else {
                continue;
            };
            let q = rep.q.view(0, &[rows * proj])?;
            let k = rep.k.view(0, &[rows * proj])?;
            let v = rep.v.view(0, &[rows * proj])?;
            let gate = rep.gate.view(0, &[rows * proj])?;
            let beta = rep.beta.view(0, &[rows * cfg.kda_heads])?;
            let out_gate = sc.kog.view(0, &[rows * proj])?;
            let kout = sc.kout.view(kda_idx * rows * proj, &[rows * proj])?;
            kda_idx += 1;
            let p = KdaParams {
                q_conv: &w.q_conv,
                k_conv: &w.k_conv,
                v_conv: &w.v_conv,
                a_log: &w.a_log,
                dt_bias: &w.dt_bias,
                o_norm: &w.o_norm,
                heads: cfg.kda_heads,
                lower_bound: cfg.kda_gate_lower_bound,
                eps: cfg.rms_eps,
            };
            let x = KdaInputs {
                q: &q,
                k: &k,
                v: &v,
                gate: &gate,
                beta: &beta,
                out_gate: &out_gate,
                edges: None,
            };
            k::kda(ctx, pass, &p, &x, conv, s, &kout, rows, None)?;
        }
        Ok(())
    }

    /// Projections of one input: the GEMV (several weights in one dispatch,
    /// chunked to `gemv_max_rows(ty)` when `m` exceeds it) up to [`MAX_ROWS`]
    /// rows, the matrix-unit GEMM beyond.
    /// `xb`: the input's bfloat copy ([`Self::bf16_input`]) when there is
    /// one, which the GEMMs over Q8_0 and Q4_K weights take.
    fn proj(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        xb: Option<&Tensor>,
        m: usize,
    ) -> Result<()> {
        if m <= MAX_ROWS {
            if sets.iter().any(|(w, _)| w.mlx.is_some()) {
                for &(w, y) in sets {
                    gemv_chunked(ctx, pass, w, x, y, m)?;
                }
                return Ok(());
            }
            return gemv_sets_chunked(ctx, pass, sets, x, m);
        }
        for &(w, y) in sets {
            match xb {
                Some(xb) if k::gemm_bx_takes(w) => k::gemm_bx(ctx, pass, w, xb, y, m)?,
                _ => k::gemm(ctx, pass, w, x, y, m)?,
            }
        }
        Ok(())
    }

    /// For a prompt run (more than [`MAX_ROWS`] rows): `x`'s `m` rows of
    /// `width` values rounded to bfloat into `sc.xbf`, its own dependency
    /// level, for the projections that read `x` next (the GEMMs round their
    /// input to bfloat anyway; once here instead of in every column tile).
    fn bf16_input<'s>(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &'s Scratch,
        x: &Tensor,
        width: usize,
        m: usize,
    ) -> Result<Option<&'s Tensor>> {
        if m <= MAX_ROWS {
            return Ok(None);
        }
        k::to_bf16(ctx, pass, x, &sc.xbf, m * width)?;
        pass.memory_barrier()?;
        Ok(Some(&sc.xbf))
    }

    /// The pass a step is encoded into: concurrent, its dependency levels
    /// separated by barriers; `LILY_GLM53_SERIAL=1` makes every dispatch its
    /// own level (A/B and debugging).
    pub fn begin<'c>(&self, ctx: &'c MetalContext) -> Result<ComputePass<'c>> {
        static SERIAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *SERIAL.get_or_init(|| std::env::var_os("LILY_GLM53_SERIAL").is_some()) {
            ctx.begin()
        } else {
            ctx.begin_concurrent()
        }
    }

    /// HC pre of a sublayer into `sc.split` and `sc.xn`, first applying the
    /// previous sublayer's HC post when `post` gives its output (the post
    /// weights are still in `sc.split`).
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

    /// The attention sublayer from `sc.xn` to `sc.attn_out`, in dependency
    /// levels: dispatches between two barriers are independent and may run
    /// side by side on a concurrent pass.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layout: &Layout<'_, Glm53State>,
        sc: &Scratch,
        a: &AttnW,
        il: usize,
        snap: Option<usize>,
        mtp: Option<(usize, &Tensor)>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let m = layout.len();
        match a {
            AttnW::Kda(w) => {
                let xb = self.bf16_input(ctx, pass, sc, &sc.xn, cfg.hidden, m)?;
                self.proj(ctx, pass, &[(&w.q, &sc.kq), (&w.k, &sc.kk)], &sc.xn, xb, m)?;
                self.proj(
                    ctx,
                    pass,
                    &[
                        (&w.v, &sc.kv),
                        (&w.f_a, &sc.klow),
                        (&w.beta, &sc.kbeta),
                        (&w.g_a, &sc.klow2),
                    ],
                    &sc.xn,
                    xb,
                    m,
                )?;
                pass.memory_barrier()?;
                // f_b and g_b read different inputs: one dispatch each.
                self.proj(ctx, pass, &[(&w.f_b, &sc.kgate)], &sc.klow, None, m)?;
                self.proj(ctx, pass, &[(&w.g_b, &sc.kog)], &sc.klow2, None, m)?;
                // Multi-draft verify (`m > 2`): save raw rows `1..m - 1` before
                // `k::kda` overwrites `q, k, v, gate` in place, so a partial
                // rollback (`0 < accepted < m - 1`) replays from `kda_alt`.
                let save_replay = snap.is_some() && m > 2;
                if save_replay {
                    let rep = sc.kda_replay[il]
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("layer {il}: no KDA replay"))?;
                    let n = m - 2;
                    let proj = cfg.kda_projection();
                    let heads = cfg.kda_heads;
                    copy_words(
                        ctx,
                        pass,
                        &sc.kq.view(proj, &[n * proj])?,
                        &rep.q.view(0, &[n * proj])?,
                    )?;
                    copy_words(
                        ctx,
                        pass,
                        &sc.kk.view(proj, &[n * proj])?,
                        &rep.k.view(0, &[n * proj])?,
                    )?;
                    copy_words(
                        ctx,
                        pass,
                        &sc.kv.view(proj, &[n * proj])?,
                        &rep.v.view(0, &[n * proj])?,
                    )?;
                    copy_words(
                        ctx,
                        pass,
                        &sc.kbeta.view(heads, &[n * heads])?,
                        &rep.beta.view(0, &[n * heads])?,
                    )?;
                }
                pass.memory_barrier()?;
                if save_replay {
                    let rep = sc.kda_replay[il]
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("layer {il}: no KDA replay"))?;
                    let n = m - 2;
                    let proj = cfg.kda_projection();
                    copy_words(
                        ctx,
                        pass,
                        &sc.kgate.view(proj, &[n * proj])?,
                        &rep.gate.view(0, &[n * proj])?,
                    )?;
                    pass.memory_barrier()?;
                }
                let p = KdaParams {
                    q_conv: &w.q_conv,
                    k_conv: &w.k_conv,
                    v_conv: &w.v_conv,
                    a_log: &w.a_log,
                    dt_bias: &w.dt_bias,
                    o_norm: &w.o_norm,
                    heads: cfg.kda_heads,
                    lower_bound: cfg.kda_gate_lower_bound,
                    eps: cfg.rms_eps,
                };
                let pw = cfg.kda_projection();
                for run in layout.runs() {
                    let LayerState::Kda { conv, s } = &run.state.layers[il] else {
                        anyhow::bail!("layer {il}: expected KDA state");
                    };
                    let x = KdaInputs {
                        q: &*run.packed(&sc.kq, pw)?,
                        k: &*run.packed(&sc.kk, pw)?,
                        v: &*run.packed(&sc.kv, pw)?,
                        gate: &*run.packed(&sc.kgate, pw)?,
                        beta: &*run.packed(&sc.kbeta, cfg.kda_heads)?,
                        out_gate: &*run.packed(&sc.kog, pw)?,
                        edges: Some(&sc.kedges),
                    };
                    let snap = match (snap, &sc.kda_alt[il]) {
                        (Some(row), Some((conv_alt, s_alt))) => {
                            Some(k::KdaSnapshot { row, conv: conv_alt, state: s_alt })
                        }
                        (None, _) => None,
                        (Some(_), None) => {
                            anyhow::bail!("layer {il}: no KDA alternate")
                        }
                    };
                    k::kda(
                        ctx,
                        pass,
                        &p,
                        &x,
                        conv,
                        s,
                        run.packed(&sc.kout, pw)?.as_ref(),
                        run.len,
                        snap,
                    )?;
                }
                pass.memory_barrier()?;
                let xb = self.bf16_input(ctx, pass, sc, &sc.kout, pw, m)?;
                self.proj(ctx, pass, &[(&w.out, &sc.attn_out)], &sc.kout, xb, m)?;
                pass.memory_barrier()
            }
            AttnW::Dsa(w) => {
                let kv = cfg.kv_lora;
                let hq = cfg.n_head * cfg.key_dim;
                let limit = cfg.indexer_selected_limit();
                // MTP advances its own position while the trunk stays put.
                let position = |st: &Glm53State| mtp.map_or(st.pos, |(p, _)| p);
                let selected = |run: &Run<'_, Glm53State>| {
                    w.indexer.is_some() && position(run.state) + run.len > limit
                };
                // Project a packed query if any session needs it. Short
                // histories still attend causally with their own length.
                let sparse = layout.runs().any(|run| selected(&run));
                // Level 1: everything that reads xn.
                let xb = self.bf16_input(ctx, pass, sc, &sc.xn, cfg.hidden, m)?;
                self.proj(
                    ctx,
                    pass,
                    &[(&w.q_a, &sc.qr), (&w.kv_a, &sc.kv_raw)],
                    &sc.xn,
                    xb,
                    m,
                )?;
                if let Some(ix) = &w.indexer {
                    let mut sets = vec![(&ix.k, &sc.ik), (&ix.gate, &sc.ig)];
                    if sparse {
                        sets.push((&ix.proj, &sc.dsa.iw));
                    }
                    self.proj(ctx, pass, &sets, &sc.xn, xb, m)?;
                }
                pass.memory_barrier()?;
                // Level 2: the norms, the latent store, the pooled keys.
                k::rmsnorm(
                    ctx,
                    pass,
                    &sc.qr,
                    Some(&w.q_a_norm),
                    &sc.qr,
                    m,
                    cfg.q_lora,
                    cfg.rms_eps,
                )?;
                for run in layout.runs() {
                    let pos0 = position(run.state);
                    let LayerState::Dsa { latent, pooled, tail_k, tail_g } =
                        &run.state.layers[il]
                    else {
                        anyhow::bail!("layer {il}: expected DSA state");
                    };
                    k::kv_store(
                        ctx,
                        pass,
                        run.packed(&sc.kv_raw, kv)?.as_ref(),
                        &w.kv_a_norm,
                        latent,
                        pos0,
                        run.len,
                        cfg.rms_eps,
                    )?;
                    if let Some(ix) = &w.indexer {
                        if snap.is_some() && m > 2 {
                            let save =
                                sc.dsa_tail_save[il].as_ref().ok_or_else(|| {
                                    anyhow::anyhow!("layer {il}: no DSA tail save")
                                })?;
                            let n = (m - 1) * cfg.indexer_dim;
                            copy_words(
                                ctx,
                                pass,
                                &sc.ik.view(0, &[n])?,
                                &save.ik.view(0, &[n])?,
                            )?;
                            copy_words(
                                ctx,
                                pass,
                                &sc.ig.view(0, &[n])?,
                                &save.ig.view(0, &[n])?,
                            )?;
                        }
                        let pp = PoolParams {
                            norm_w: &ix.norm_w,
                            norm_b: &ix.norm_b,
                            ape: &ix.ape,
                        };
                        k::indexer_pool_update(
                            ctx,
                            pass,
                            &pp,
                            run.packed(&sc.ik, cfg.indexer_dim)?.as_ref(),
                            run.packed(&sc.ig, cfg.indexer_dim)?.as_ref(),
                            pooled,
                            tail_k,
                            tail_g,
                            pos0,
                            run.len,
                        )?;
                    }
                }
                pass.memory_barrier()?;
                // Level 3: the queries.
                let xb = self.bf16_input(ctx, pass, sc, &sc.qr, cfg.q_lora, m)?;
                self.proj(ctx, pass, &[(&w.q_b, &sc.q)], &sc.qr, xb, m)?;
                if let (true, Some(ix)) = (sparse, &w.indexer) {
                    self.proj(ctx, pass, &[(&ix.q_b, &sc.dsa.iq)], &sc.qr, xb, m)?;
                }
                pass.memory_barrier()?;
                // Level 4: absorbed queries, pool scores.
                if m <= MAX_ROWS {
                    gemv_with_chunked(
                        ctx,
                        pass,
                        &w.k_b,
                        &sc.q,
                        &sc.dsa.qk_low,
                        m,
                        GemvLayout {
                            x_group: kv,
                            x_row_stride: hq,
                            y_row_stride: cfg.n_head * kv,
                        },
                    )?;
                } else {
                    // Per head: qk_low[i][h] (512) = k_b[h] (512 x 256) . q[i][h].
                    let l = k::GemmLayout {
                        ldx: hq,
                        ldy: cfg.n_head * kv,
                        batches: cfg.n_head,
                        x_batch: cfg.key_dim,
                        w_batch: kv,
                        y_batch: kv,
                    };
                    k::gemm_with(ctx, pass, &w.k_b, &sc.q, &sc.dsa.qk_low, m, kv, l)?;
                }
                if let Layout::Sessions(batch) = layout {
                    DsaScratch::sessions(
                        ctx,
                        pass,
                        cfg,
                        il,
                        &sc.dsa_rows,
                        batch.iter().map(|r| &*r.state),
                    )?;
                } else {
                    let st = layout.state_at(0);
                    let pos0 = position(st);
                    let LayerState::Dsa { latent, pooled, .. } = &st.layers[il] else {
                        anyhow::bail!("layer {il}: expected DSA state");
                    };
                    let rows = if sparse {
                        sc.dsa.score_pools(ctx, pass, cfg, st, pooled, m)?;
                        pass.memory_barrier()?;
                        sc.dsa.select(ctx, pass, cfg, st, m)?
                    } else if w.indexer.is_none() {
                        // The MTP head: the rows of its current step
                        // (`prepare_mtp_sel` writes them into `mtp_sel`).
                        Rows::Selected {
                            sel: mtp.map_or(&sc.mtp_sel, |(_, sel)| sel),
                            count: limit.next_multiple_of(8),
                        }
                    } else {
                        Rows::Causal { pos0 }
                    };
                    pass.memory_barrier()?;
                    let s = match rows {
                        Rows::Causal { .. } => (pos0 + m).next_multiple_of(8),
                        Rows::Selected { count, .. } => count,
                    };
                    if m <= MAX_ROWS && m > k::GEMV_MAX_ROWS {
                        // Keep verify passes of 5..=8 rows on the exact f32 SIMT
                        // DSA kernels (`m <= GEMV_MAX_ROWS`) so rows are bit-exact
                        // against 1-row decode instead of switching to the f16
                        // matrix-unit prefill attention kernels.
                        let qk_row = cfg.n_head * kv;
                        let score_row = cfg.n_head * s;
                        let partial_row = k::DSA_LORA_CHUNKS * cfg.n_head * kv;
                        for off in (0..m).step_by(k::GEMV_MAX_ROWS) {
                            let chunk = (m - off).min(k::GEMV_MAX_ROWS);
                            let qk_v =
                                sc.dsa.qk_low.view(off * qk_row, &[chunk * qk_row])?;
                            let sc_v = sc
                                .dsa
                                .scores
                                .view(off * score_row, &[chunk * score_row])?;
                            let dn_v = sc
                                .dsa
                                .denom
                                .view(off * cfg.n_head, &[chunk * cfg.n_head])?;
                            let lt_v =
                                sc.dsa.lat.view(off * qk_row, &[chunk * qk_row])?;
                            let pt_v = sc
                                .dsa
                                .partial
                                .view(off * partial_row, &[chunk * partial_row])?;
                            let sel_v;
                            let chunk_rows = match rows {
                                Rows::Causal { pos0 } => {
                                    Rows::Causal { pos0: pos0 + off }
                                }
                                Rows::Selected { sel, count } => {
                                    sel_v = sel.view(off * s, &[chunk * s])?;
                                    Rows::Selected { sel: &sel_v, count }
                                }
                            };
                            k::dsa_attend(
                                ctx,
                                pass,
                                &qk_v,
                                latent,
                                chunk_rows,
                                &sc_v,
                                &dn_v,
                                &lt_v,
                                &pt_v,
                                chunk,
                                s,
                                1.0 / (cfg.key_dim as f32).sqrt(),
                            )?;
                        }
                    } else {
                        k::dsa_attend(
                            ctx,
                            pass,
                            &sc.dsa.qk_low,
                            latent,
                            rows,
                            &sc.dsa.scores,
                            &sc.dsa.denom,
                            &sc.dsa.lat,
                            &sc.dsa.partial,
                            m,
                            s,
                            1.0 / (cfg.key_dim as f32).sqrt(),
                        )?;
                    }
                    pass.memory_barrier()?;
                }
                if m <= MAX_ROWS {
                    gemv_with_chunked(
                        ctx,
                        pass,
                        &w.v_b,
                        &sc.dsa.lat,
                        &sc.heads,
                        m,
                        GemvLayout {
                            x_group: cfg.value_dim,
                            x_row_stride: cfg.n_head * kv,
                            y_row_stride: cfg.n_head * cfg.value_dim,
                        },
                    )?;
                } else {
                    // Per head: heads[i][h] (256) = v_b[h] (256 x 512) . lat[i][h].
                    let l = k::GemmLayout {
                        ldx: cfg.n_head * kv,
                        ldy: cfg.n_head * cfg.value_dim,
                        batches: cfg.n_head,
                        x_batch: kv,
                        w_batch: cfg.value_dim,
                        y_batch: cfg.value_dim,
                    };
                    k::gemm_with(
                        ctx,
                        pass,
                        &w.v_b,
                        &sc.dsa.lat,
                        &sc.heads,
                        m,
                        cfg.value_dim,
                        l,
                    )?;
                }
                pass.memory_barrier()?;
                let hv = cfg.n_head * cfg.value_dim;
                let xb = self.bf16_input(ctx, pass, sc, &sc.heads, hv, m)?;
                self.proj(ctx, pass, &[(&w.out, &sc.attn_out)], &sc.heads, xb, m)?;
                pass.memory_barrier()
            }
        }
    }

    /// The FFN sublayer from `sc.xn` to `sc.ffn_out`, in dependency levels.
    fn ffn(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        f: &FfnW,
        m: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let lim = cfg.swiglu_limit;
        match f {
            FfnW::Dense { gate, up, down } => {
                let xb = self.bf16_input(ctx, pass, sc, &sc.xn, cfg.hidden, m)?;
                self.proj(ctx, pass, &[(gate, &sc.fg), (up, &sc.fu)], &sc.xn, xb, m)?;
                pass.memory_barrier()?;
                k::swiglu(ctx, pass, &sc.fg, &sc.fu, &sc.fmid, m * cfg.ff_dense, lim)?;
                pass.memory_barrier()?;
                let xb = self.bf16_input(ctx, pass, sc, &sc.fmid, cfg.ff_dense, m)?;
                self.proj(ctx, pass, &[(down, &sc.ffn_out)], &sc.fmid, xb, m)?;
                pass.memory_barrier()
            }
            FfnW::Moe { router, bias, gate, up, down, sh_gate, sh_up, sh_down } => {
                let used = cfg.n_expert_used;
                let xb = self.bf16_input(ctx, pass, sc, &sc.xn, cfg.hidden, m)?;
                // A step's IQ2_XXS experts (every row count up to MAX_ROWS:
                // a verify row is computed as a one-row step) read the
                // activations as f16 in the dot's pairing, half the bytes of
                // their loads (DeepSeek V4's `moe_gate_up_xh`).
                let xh = m <= MAX_ROWS && gate.ty == crate::gguf::GgmlType::Iq2Xxs;
                if xh {
                    crate::kernels::deepseek4::x_f16_iq2(
                        ctx, pass, &sc.xn, &sc.xh, m, cfg.hidden,
                    )?;
                }
                self.proj(ctx, pass, &[(router, &sc.rlogits)], &sc.xn, None, m)?;
                self.proj(
                    ctx,
                    pass,
                    &[(sh_gate, &sc.fg), (sh_up, &sc.fu)],
                    &sc.xn,
                    xb,
                    m,
                )?;
                pass.memory_barrier()?;
                k::router_topk(
                    ctx,
                    pass,
                    &sc.rlogits,
                    bias,
                    &sc.rsel,
                    &sc.rw,
                    m,
                    cfg.n_expert,
                    used,
                    cfg.expert_weight_scale,
                )?;
                k::swiglu(ctx, pass, &sc.fg, &sc.fu, &sc.fmid, m * cfg.ff_expert, lim)?;
                pass.memory_barrier()?;
                if m > MAX_ROWS {
                    let xb =
                        self.bf16_input(ctx, pass, sc, &sc.fmid, cfg.ff_expert, m)?;
                    self.proj(ctx, pass, &[(sh_down, &sc.ffn_out)], &sc.fmid, xb, m)?;
                    pass.memory_barrier()?;
                    if gate.mlx.is_some() || up.mlx.is_some() || down.mlx.is_some() {
                        // Native MLX routed experts execute through F32
                        // `mlx_f32` kernels rather than GGUF `moe_grouped_dot`.
                        // Chunk by `MAX_ROWS` so `sc.moe_mid` stays in bounds.
                        for (off, chunk) in
                            crate::kernels::projection::row_chunks(m, MAX_ROWS)
                        {
                            let xn_v =
                                sc.xn.view(off * cfg.hidden, &[chunk * cfg.hidden])?;
                            let rsel_v = sc.rsel.view(off * used, &[chunk * used])?;
                            let rw_v = sc.rw.view(off * used, &[chunk * used])?;
                            let out_v = sc
                                .ffn_out
                                .view(off * cfg.hidden, &[chunk * cfg.hidden])?;
                            k::moe_gate_up(
                                ctx,
                                pass,
                                gate,
                                up,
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
                                down,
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
                    // A prompt run: shared expert first, then the routed
                    // experts grouped by expert: an expert of at most four
                    // rows (one tile) by register dot products, the others
                    // on the matrix units (`moe_grouped_dot`).
                    k::moe_grouped_dot(
                        ctx,
                        pass,
                        gate,
                        up,
                        down,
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
                    )?;
                    return pass.memory_barrier();
                }
                if xh {
                    k::moe_gate_up_xh(
                        ctx,
                        pass,
                        gate,
                        up,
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
                        gate,
                        up,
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
                self.proj(ctx, pass, &[(sh_down, &sc.ffn_out)], &sc.fmid, None, m)?;
                pass.memory_barrier()?;
                // Routed sum plus the shared expert's output.
                k::moe_down(
                    ctx,
                    pass,
                    down,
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
        }
    }
}

fn gemv_chunked(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QWeight,
    x: &Tensor,
    y: &Tensor,
    m: usize,
) -> Result<()> {
    gemv_sets_chunked(ctx, pass, &[(w, y)], x, m)
}

fn read(t: &Tensor, n: usize) -> Result<Vec<f32>> {
    Ok(t.to_f32()?[..n].to_vec())
}

#[cfg(test)]
#[path = "../../tests/unit/glm53/model.rs"]
mod tests;
