//! Qwen3.6 on the GPU: weights mapped read-only from the GGUF, the
//! per-session caches and recurrent state, and the forward pass over up to
//! [`Qwen36Model::prefill_rows`] consecutive tokens at a time (decode is
//! one row), or independent decode and verification runs sharing the same weights.
//!
//! The graph is llama.cpp's `qwen35moe` (`src/models/qwen35moe.cpp`), which
//! defines what the file's tensors mean: 40 layers, three Gated DeltaNet
//! layers then one gated full-attention layer, each followed by a MoE of
//! 256 experts (top 8, softmax) plus a sigmoid-gated shared expert. Its
//! dense sibling `qwen35` (`src/models/qwen35.cpp`; Agnes 3.0 Flash) has the
//! same blocks with one SwiGLU in place of the MoE, which runs as the shared
//! expert does without its gate.

use std::path::Path;

use anyhow::{Context, Result, ensure};

use super::config::Config;
use crate::engine::draft_vocab::{
    DRAFT_LOW_ROWS, DRAFT_SPECIAL_FROM, DraftVocab, QWEN38_VOCAB, narrow_head_env,
};
use crate::engine::rows::Layout;
use crate::gguf::Mapped;
use crate::gguf::{GgmlType, Gguf};
use crate::kernels::attention::{self as attn, KvCache, KvFormat};
use crate::kernels::glm53::{self as g, QWeight};
use crate::kernels::projection::{ProjectionRows, gemv_chunks, gemv_sets_chunked};
use crate::kernels::qwen36::{self as k, GdnParams, GdnSnapshot, GdnState};
use crate::kernels::sample::{
    DraftDists, SamplerScratch, SamplingParams, draft_params, draft_step,
    sample_draft_prob_f32,
};
use crate::metal::{Buffer, ComputePass, MetalContext};
use crate::tensor::{DType, Tensor};

/// Rows a narrow GEMV step takes without chunking. Independent runs can
/// share a wider dispatch without increasing their individual lengths.
pub const MAX_ROWS: usize = g::GEMV_MAX_ROWS;

/// Maximum chained neural MTP drafts per step (`--mtp-drafts` up to 7,
/// verifying 8 rows including the pending token).
pub const MTP_MAX_DRAFTS: usize = 7;

/// Maximum drafts verified in a single wide pass (16 rows including the
/// pending token, matching wide verbatim `ContextCopy` bursts on full-resident
/// `>= 48 GiB` devices).
pub const WIDE_MAX_DRAFTS: usize = 15;

/// Minimum GPU recommended working set (48 GiB) required to automatically
/// widen `verify_max_drafts` to [`WIDE_MAX_DRAFTS`].
pub use crate::engine::calibration::WIDE_VERIFY_MIN_RAM as WIDE_MIN_WORKING_SET;

/// Plans `(draft_depth, verify_max_drafts)` for a loaded model given whether
/// an MTP head is present, the requested `--mtp-drafts`, any
/// `--memory-limit-gb` cap, and the device's recommended GPU working set.
///
/// Full-resident `>= 48 GiB` devices widen `verify_max_drafts` to
/// [`WIDE_MAX_DRAFTS`] (`15`, 16 verify rows) so `ContextCopy` can verify wide
/// verbatim bursts, while 16–32 GB devices and memory-limited loads keep
/// `verify_max_drafts == draft_depth` (4 solo verify rows at default
/// `mtp_drafts = 3`). Batching reserves independent rows at slot setup.
pub(crate) fn plan_draft_limits(
    has_mtp: bool,
    requested_drafts: usize,
    memory_limit: Option<u64>,
    working_set_bytes: u64,
) -> (usize, usize) {
    if !has_mtp || requested_drafts == 0 {
        return (0, 0);
    }
    let draft_depth = requested_drafts.min(MTP_MAX_DRAFTS);
    let wide_ok =
        crate::engine::calibration::wide_verify_ok(memory_limit, working_set_bytes);
    let verify_max_drafts = if wide_ok { WIDE_MAX_DRAFTS } else { draft_depth };
    (draft_depth, verify_max_drafts)
}

/// Verify-scratch row capacity for `verify_max_drafts` (always at least
/// [`MAX_ROWS`] so `Logits::All` tools like `lily-qwen36` work without MTP).
pub(crate) fn verify_scratch_rows(has_mtp: bool, verify_max_drafts: usize) -> usize {
    if has_mtp { (verify_max_drafts + 1).max(MAX_ROWS) } else { MAX_ROWS }
}

/// Whether `m` rows should use the 4-row K-split Qwen3.6 GEMVs
/// (`gemv_q8_0_k4096` / `gemv_k2048`) rather than falling through to the
/// single-read 8-row `glm53::gemv_sets` kernels (`gemv_sets_chunked`).
pub(crate) fn use_narrow_gemv(m: usize, ty: GgmlType) -> bool {
    m <= MAX_ROWS || g::gemv_max_rows(ty) <= MAX_ROWS
}

/// Rows a prompt step takes at most (projections on the matrix units):
/// [`Qwen36Model::prefill_rows`] is this or [`PREFILL_ROWS_LIMITED`].
pub const PREFILL_ROWS: usize = 2048;

/// Rows a prompt step takes under `--memory-limit-gb`: the scratch of 2048
/// rows is ~0.4 GB more, which the 32 and 64 GB settings' contexts need.
/// 2048 rows a step: 4K-token prefill 3530-3540 -> 3780-3880 tok/s
/// (lily-bench, 2026-11-15; each expert's grouped GEMM tiles about twice
/// as full).
pub const PREFILL_ROWS_LIMITED: usize = 1024;

pub(super) struct GdnW {
    pub qkv: QWeight,
    pub gate: QWeight,
    pub alpha: QWeight,
    pub beta: QWeight,
    pub out: QWeight,
    pub conv: Tensor,
    pub ssm_a: Tensor,
    pub dt_bias: Tensor,
    pub norm: Tensor,
}

pub(super) struct AttnW {
    pub q: QWeight,
    pub k: QWeight,
    pub v: QWeight,
    pub o: QWeight,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
}

pub(super) enum Mixer {
    Gdn(GdnW),
    Attn(AttnW),
}

/// The MLP: the MoE ([`MoeW`]) or one SwiGLU. One a layer, built at load
/// and only borrowed after, so the variants' sizes do not matter.
#[allow(clippy::large_enum_variant)]
pub(super) enum FfnW {
    Moe(MoeW),
    Dense { gate: QWeight, up: QWeight, down: QWeight },
}

pub(super) struct MoeW {
    pub router: QWeight,
    pub sh_gate_inp: QWeight,
    pub gate: QWeight,
    pub up: QWeight,
    pub down: QWeight,
    pub sh_gate: QWeight,
    pub sh_up: QWeight,
    pub sh_down: QWeight,
}

pub(super) struct LayerW {
    pub attn_norm: Tensor,
    pub post_norm: Tensor,
    pub mixer: Mixer,
    pub ffn: FfnW,
}

/// Complementary Borealis GPU channel slice (`i_ane..ff`) for channel-split
/// concurrent GPU + ANE dense FFN prefill.
///
/// `gate` and `up` are zero-copy row views into `LayerW`'s mapped weights;
/// `down` is a compact raw-block column copy (`down[:, i_ane..ff]`) so
/// existing quantized GEMM shaders run at full coalesced bandwidth with zero
/// re-quantization.
#[cfg(target_os = "linux")]
struct GpuFfnSlice {
    gate: QWeight,
    up: QWeight,
    down: QWeight,
    i_gpu: usize,
}

/// The model's weights on the GPU.
pub struct Qwen36Model {
    pub cfg: Config,
    pub gguf: Option<Gguf>,
    /// Identity of the loaded trunk and prefill implementation, captured
    /// before the checkpoint path can be reused for a different model.
    pub(super) checkpoint_id: String,
    mapped: Option<Mapped>,
    /// GPU buffers owned by native MLX/oMLX safetensors loads (`None` / empty
    /// for GGUF loads, whose buffers live in `mapped`).
    mlx_buffers: Vec<Buffer>,
    layers: Vec<LayerW>,
    embed: QWeight,
    output: QWeight,
    /// Optional Q4_0 copy of a wide Q8_0 output head for MTP drafting only
    /// ([`Self::build_draft_head`]); trunk verification always reads `output`
    /// so greedy output stays bit-identical.
    draft_head: Option<QWeight>,
    output_norm: Tensor,
    /// K/V cache element format.
    pub kv_format: KvFormat,
    /// Storage format for cached GDN recurrent-state checkpoints (`--cached-states`).
    pub cached_states: crate::kernels::state_codec::CachedStates,
    /// The multi-token-prediction head, when loaded ([`Self::load_mtp`]).
    pub mtp: Option<MtpW>,
    /// Optional external DFlash / DFlash2 parallel block-diffusion drafter
    /// (`--dflash2` / `LILY_DFLASH2`).
    pub dflash2: Option<Box<crate::dflash2::DFlash2Weights>>,
    /// `--memory-limit-gb`: what the server's session cache budget is
    /// capped to leave (the 32 GB tier runs with 24).
    pub memory_limit: Option<u64>,
    /// The longest request context served: the file's, the attention
    /// kernel's, or what the memory limit fits ([`Self::fit_context`]).
    pub context_cap: usize,
    /// A draft less probable than this under the MTP head is not proposed.
    pub draft_min_prob: f32,
    /// Whether MTP drafting uses the narrow 98.6k-row LM head view on
    /// Qwen3.5/3.6's 248,320-token vocabulary (automatically falling back to
    /// the full head for 96 positions whenever an out-of-range token is fed).
    pub(super) draft_narrow: bool,
    /// Requested neural MTP depth, capped to [`MTP_MAX_DRAFTS`].
    pub(super) draft_depth: usize,
    /// Maximum total drafts a single `verify` pass and `Scratch` support
    /// (`>= draft_depth`; widens to [`WIDE_MAX_DRAFTS`] on full-resident
    /// `>= 48 GiB` devices so `ContextCopy` can verify 16-row verbatim bursts
    /// without inflating 16–32 GB scratch).
    pub(super) verify_max_drafts: usize,
    /// Rows a prompt step takes (and its scratch holds).
    pub prefill_rows: usize,
    /// Optional ANE-accelerated dense FFN layers for prefill (`LILY_ANE_PREFILL`).
    #[cfg(target_os = "linux")]
    ane_ffn: Option<crate::ane_ffn::AneDenseFfn>,
    /// Complementary GPU slices (`i_ane..ff`) for channel-split ANE prefill.
    #[cfg(target_os = "linux")]
    ane_gpu_ffn: Vec<Option<GpuFfnSlice>>,
}

/// Cache rows a session needs past its request's tokens: a verify pass's
/// draft row and the MTP head's row after it.
pub const LOOKAHEAD: usize = 4;

/// The most cache rows a session holds for a context of `context` tokens
/// (a multiple of 4, at most the attention kernel's limit).
pub fn capacity_cap(context: usize) -> usize {
    (context + LOOKAHEAD).min(attn::MAX_SEQ) / 4 * 4
}

/// The MTP block (`blk.<n_layer>` of the `mtp-*.gguf` beside the model): a
/// full-attention block with its MoE, fed by `eh_proj` of the next token's
/// normed embedding and the trunk's normed hidden state; its own head norm,
/// the trunk's embedding and LM head (the file's copies of both are the
/// same weights and are not mapped).
pub struct MtpW {
    layer: LayerW,
    eh_proj: QWeight,
    enorm: Tensor,
    hnorm: Tensor,
    head_norm: Tensor,
    mapped: Mapped,
    pub path: std::path::PathBuf,
    pub(super) checkpoint_id: String,
}

fn load_block(m: &Mapped, cfg: &Config, il: usize, recurrent: bool) -> Result<LayerW> {
    let n = |s: &str| format!("blk.{il}.{s}");
    let q = |s: &str| m.q(&n(s));
    let f = |s: &str| m.f32(&n(s));
    let mixer = if recurrent {
        Mixer::Gdn(GdnW {
            qkv: q("attn_qkv.weight")?,
            gate: q("attn_gate.weight")?,
            alpha: q("ssm_alpha.weight")?,
            beta: q("ssm_beta.weight")?,
            out: q("ssm_out.weight")?,
            conv: f("ssm_conv1d.weight")?,
            ssm_a: f("ssm_a")?,
            dt_bias: f("ssm_dt.bias")?,
            norm: f("ssm_norm.weight")?,
        })
    } else {
        Mixer::Attn(AttnW {
            q: q("attn_q.weight")?,
            k: q("attn_k.weight")?,
            v: q("attn_v.weight")?,
            o: q("attn_output.weight")?,
            q_norm: f("attn_q_norm.weight")?,
            k_norm: f("attn_k_norm.weight")?,
        })
    };
    Ok(LayerW {
        attn_norm: f("attn_norm.weight")?,
        post_norm: f("post_attention_norm.weight")?,
        mixer,
        ffn: if cfg.is_moe() {
            FfnW::Moe(MoeW {
                router: q("ffn_gate_inp.weight")?,
                sh_gate_inp: q("ffn_gate_inp_shexp.weight")?,
                gate: q("ffn_gate_exps.weight")?,
                up: q("ffn_up_exps.weight")?,
                down: q("ffn_down_exps.weight")?,
                sh_gate: q("ffn_gate_shexp.weight")?,
                sh_up: q("ffn_up_shexp.weight")?,
                sh_down: q("ffn_down_shexp.weight")?,
            })
        } else {
            FfnW::Dense {
                gate: q("ffn_gate.weight")?,
                up: q("ffn_up.weight")?,
                down: q("ffn_down.weight")?,
            }
        },
    })
}

/// A single run advances one mixer state. A packed batch supplies one
/// state per run, including any local rollback point.
enum BlockState<'a, 'r> {
    Sequence {
        layer: &'a LayerState,
        pos: usize,
        snap: Option<usize>,
        replay: Option<&'a GdnInputs>,
    },
    Sessions {
        rows: &'a Layout<'r, Qwen36State>,
        il: usize,
    },
}

impl Qwen36Model {
    /// Opens and maps `path` (a GGUF file or an MLX/oMLX safetensors directory).
    pub fn load(ctx: &MetalContext, path: &Path) -> Result<Self> {
        if path.is_dir() {
            return super::mlx::load_model(ctx, path);
        }
        Self::load_locked(ctx, path, crate::instance::acquire)
    }

    /// Constructs a [`Qwen36Model`] from native MLX/oMLX safetensors weights.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_mlx(
        cfg: Config,
        checkpoint_id: String,
        layers: Vec<LayerW>,
        embed: QWeight,
        output: QWeight,
        output_norm: Tensor,
        mlx_buffers: Vec<Buffer>,
    ) -> Result<Self> {
        let context_cap = cfg.context_length.min(attn::MAX_SEQ);
        Ok(Self {
            cfg,
            gguf: None,
            checkpoint_id,
            mapped: None,
            mlx_buffers,
            layers,
            embed,
            output,
            draft_head: None,
            output_norm,
            kv_format: KvFormat::Bf16,
            cached_states: crate::kernels::state_codec::CachedStates::from_env()?
                .unwrap_or_default(),
            mtp: None,
            dflash2: None,
            memory_limit: None,
            context_cap,
            draft_min_prob: 0.0,
            draft_narrow: false,
            draft_depth: 1,
            verify_max_drafts: 1,
            prefill_rows: PREFILL_ROWS,
            #[cfg(target_os = "linux")]
            ane_ffn: None,
            #[cfg(target_os = "linux")]
            ane_gpu_ffn: Vec::new(),
        })
    }

    /// [`Self::load`] with the instance lock taken by `lock`, first (one
    /// model on this machine at a time, `crate::instance`).
    pub(crate) fn load_locked(
        ctx: &MetalContext,
        path: &Path,
        lock: impl FnOnce() -> Result<()>,
    ) -> Result<Self> {
        lock()?;
        let generation = super::engine::file_generation(path)?;
        let gguf = Gguf::open(path)?;
        let cfg = Config::from_gguf(&gguf)?;
        super::schema::validate(&gguf, &cfg)?;
        let draft_prefix = format!("blk.{}.", cfg.n_layer);
        let mapped =
            Mapped::map_only(ctx, &gguf, |t| !t.name.starts_with(&draft_prefix))?;
        let layers: Vec<LayerW> = (0..cfg.n_layer)
            .map(|il| load_block(&mapped, &cfg, il, cfg.recurrent[il]))
            .collect::<Result<_>>()?;
        let embed = mapped.q("token_embd.weight")?;
        let output = if gguf.tensor("output.weight").is_some() {
            mapped.q("output.weight")?
        } else {
            mapped.q("token_embd.weight")?
        };
        let output_norm = mapped.f32("output_norm.weight")?;
        let context_cap = cfg.context_length.min(attn::MAX_SEQ);
        let draft_narrow = cfg.vocab == QWEN38_VOCAB && narrow_head_env();
        #[cfg(target_os = "linux")]
        let (ane_ffn, ane_gpu_ffn) = if !cfg.is_moe() && !ctx.matrix_units() {
            match crate::ane_ffn::AneDenseFfn::maybe_load(ctx, &gguf, &cfg) {
                Ok(Some(ane)) => {
                    let mut slices: Vec<Option<GpuFfnSlice>> =
                        (0..cfg.n_layer).map(|_| None).collect();
                    let mut slice_ok = true;
                    if ane.i_gpu > 0 {
                        let i_ane = ane.i_ane;
                        let i_gpu = ane.i_gpu;
                        for (il, layer) in layers.iter().enumerate() {
                            if !ane.has_layer(il) {
                                continue;
                            }
                            let FfnW::Dense { gate, up, down } = &layer.ffn else {
                                continue;
                            };
                            let build = (|| -> Result<GpuFfnSlice> {
                                let g_off = i_ane * gate.row_bytes;
                                let g_bytes = i_gpu * gate.row_bytes;
                                let u_off = i_ane * up.row_bytes;
                                let u_bytes = i_gpu * up.row_bytes;
                                let gate_s = QWeight::new(
                                    gate.t.view(g_off, &[g_bytes])?,
                                    gate.ty,
                                    gate.cols,
                                    i_gpu,
                                )?;
                                let up_s = QWeight::new(
                                    up.t.view(u_off, &[u_bytes])?,
                                    up.ty,
                                    up.cols,
                                    i_gpu,
                                )?;
                                let down_raw =
                                    crate::ane_ffn::calibration::slice_quant_cols(
                                        down.t.contents(),
                                        down.ty,
                                        down.rows,
                                        down.cols,
                                        i_ane,
                                        i_gpu,
                                    )?;
                                let down_s = QWeight::from_bytes(
                                    ctx, &down_raw, down.ty, i_gpu, down.rows,
                                )?;
                                Ok(GpuFfnSlice {
                                    gate: gate_s,
                                    up: up_s,
                                    down: down_s,
                                    i_gpu,
                                })
                            })();
                            match build {
                                Ok(gs) => slices[il] = Some(gs),
                                Err(e) => {
                                    eprintln!(
                                        "ane_ffn: failed to build GPU slice for layer {il} ({e:#}); falling back to GPU prefill"
                                    );
                                    slice_ok = false;
                                    break;
                                }
                            }
                        }
                    }
                    if slice_ok { (Some(ane), slices) } else { (None, Vec::new()) }
                }
                Ok(None) => (None, Vec::new()),
                Err(e) => {
                    eprintln!(
                        "ane_ffn: initialization failed ({e:#}); falling back to GPU prefill"
                    );
                    (None, Vec::new())
                }
            }
        } else {
            (None, Vec::new())
        };
        #[cfg(target_os = "linux")]
        let prefill_rows = ane_ffn.as_ref().map_or(PREFILL_ROWS, |a| a.chunk_m);
        #[cfg(not(target_os = "linux"))]
        let prefill_rows = PREFILL_ROWS;
        let mut checkpoint_id = super::engine::checkpoint_identity(&gguf, &generation)?;
        // Precision and reduction order can change the entire cached prefix.
        checkpoint_id.push_str(if ctx.matrix_units() { "-matrix" } else { "-gpu" });
        #[cfg(target_os = "linux")]
        if let Some(a) = &ane_ffn {
            checkpoint_id.push_str(&format!(
                "-ane-{}-{}-{}-",
                a.quant.name(),
                a.chunk_m,
                a.min_rows
            ));
            if a.i_gpu > 0 {
                checkpoint_id.push_str(&format!("split-{}-", a.i_ane));
            }
            for il in 0..cfg.n_layer {
                let mask = u8::from(a.has_layer(il))
                    | (u8::from(a.has_mixer_in(il)) << 1)
                    | (u8::from(a.has_mixer_out(il)) << 2);
                checkpoint_id.push(char::from(b'0' + mask));
            }
        }
        Ok(Self {
            cfg,
            gguf: Some(gguf),
            checkpoint_id,
            mapped: Some(mapped),
            mlx_buffers: Vec::new(),
            layers,
            embed,
            output,
            draft_head: None,
            output_norm,
            kv_format: KvFormat::Bf16,
            cached_states: crate::kernels::state_codec::CachedStates::from_env()?
                .unwrap_or_default(),
            mtp: None,
            dflash2: None,
            memory_limit: None,
            context_cap,
            draft_min_prob: 0.0,
            draft_narrow,
            draft_depth: 1,
            verify_max_drafts: 1,
            prefill_rows,
            #[cfg(target_os = "linux")]
            ane_ffn,
            #[cfg(target_os = "linux")]
            ane_gpu_ffn,
        })
    }

    /// The MTP file for the model at `path`: `LILY_QWEN36_MTP`, else the one
    /// `mtp-*.gguf` in its directory of the same architecture and width.
    pub fn find_mtp(&self, path: &Path) -> Result<Option<std::path::PathBuf>> {
        let Some(gguf) = self.gguf.as_ref() else {
            return Ok(None);
        };
        if let Some(p) = std::env::var_os("LILY_QWEN36_MTP") {
            return Ok(Some(p.into()));
        }
        if gguf
            .tensor(&format!("blk.{}.nextn.eh_proj.weight", self.cfg.n_layer))
            .is_some()
        {
            return Ok(Some(path.to_path_buf()));
        }
        let Some(dir) = path.parent() else { return Ok(None) };
        let mut found = Vec::new();
        for e in std::fs::read_dir(dir)? {
            let p = e?.path();
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !(name.starts_with("mtp-") && name.ends_with(".gguf")) {
                continue;
            }
            let g = Gguf::open(&p)?;
            let arch = self.cfg.arch;
            if g.architecture()? == arch
                && g.u64(&format!("{arch}.embedding_length"))? as usize
                    == self.cfg.hidden
            {
                found.push(p);
            }
        }
        found.sort();
        Ok(found.into_iter().next())
    }

    /// Maps the MTP block of `path` (its `blk.<n_layer>` tensors only).
    pub fn load_mtp(&mut self, ctx: &MetalContext, path: &Path) -> Result<()> {
        let generation = super::engine::file_generation(path)?;
        let g = Gguf::open(path)?;
        let arch = self.cfg.arch;
        ensure!(g.architecture()? == arch, "{} is not a {arch} GGUF", path.display());
        ensure!(
            g.u64(&format!("{arch}.nextn_predict_layers"))? == 1,
            "{} has no single MTP layer",
            path.display()
        );
        let il = self.cfg.n_layer;
        let h = self.cfg.hidden;
        let mut specs = super::schema::block(&self.cfg, il, false);
        let f32_ = &[crate::gguf::GgmlType::F32][..];
        let spec = |n: &str, d: &[u64], t| super::schema::Spec {
            name: format!("blk.{il}.nextn.{n}.weight"),
            dims: d.to_vec(),
            types: t,
        };
        specs.push(spec("eh_proj", &[2 * h as u64, h as u64], super::schema::DENSE));
        for n in ["enorm", "hnorm", "shared_head_norm"] {
            specs.push(spec(n, &[h as u64], f32_));
        }
        super::schema::validate_specs(
            &g,
            &specs,
            &super::schema::fused_groups(&self.cfg, il, false),
        )?;
        let prefix = format!("blk.{il}.");
        let mapped = Mapped::map_only(ctx, &g, |t| t.name.starts_with(&prefix))?;
        let n = |s: &str| format!("blk.{il}.nextn.{s}.weight");
        self.mtp = Some(MtpW {
            layer: load_block(&mapped, &self.cfg, il, false)?,
            eh_proj: mapped.q(&n("eh_proj"))?,
            enorm: mapped.f32(&n("enorm"))?,
            hnorm: mapped.f32(&n("hnorm"))?,
            head_norm: mapped.f32(&n("shared_head_norm"))?,
            mapped,
            path: path.to_path_buf(),
            checkpoint_id: super::engine::checkpoint_identity(&g, &generation)?,
        });
        if std::env::var_os("LILY_NO_DRAFT_HEAD").is_none_or(|v| v == "0")
            && self.output.ty == crate::gguf::GgmlType::Q8_0
            && self.output.rows >= 65536
        {
            // Best-effort compact Q4_0 draft head (halves MTP LM-head DRAM
            // traffic on large vocabularies; falls back to `self.output` if
            // tight on GPU memory).
            let _ = self.build_draft_head(ctx);
        }
        Ok(())
    }

    /// Requantizes a Q8_0 output head to Q4_0 for MTP draft proposals only.
    /// Verification always runs against the exact `self.output`, so emitted
    /// tokens are unchanged.
    pub fn build_draft_head(&mut self, ctx: &MetalContext) -> Result<()> {
        let w = &self.output;
        if w.ty != crate::gguf::GgmlType::Q8_0 || !w.cols.is_multiple_of(32) {
            return Ok(());
        }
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
                        crate::glm53::model::q8_0_to_q4_0(&src[b * 34..b * 34 + 34], o);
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

    /// The buffers holding the mapped file or MLX weight tensors.
    pub fn weight_buffers(&self) -> Vec<Buffer> {
        let mut b = self.mapped.as_ref().map_or_else(Vec::new, Mapped::buffers);
        b.extend(self.mlx_buffers.iter().cloned());
        if let Some(m) = &self.mtp {
            b.extend(m.mapped.buffers());
        }
        if let Some(h) = &self.draft_head {
            b.push(h.t.shared_buffer());
        }
        if let Some(df) = &self.dflash2 {
            b.extend(df.buffers.iter().cloned());
        }
        b
    }

    pub fn new_state(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Qwen36State> {
        let mut st = Qwen36State::new(
            ctx,
            &self.cfg,
            self.kv_format,
            capacity,
            capacity_cap(self.context_cap),
            self.mtp.is_some(),
        )?;
        st.cached_states = self.cached_states;
        if let Some(df) = &self.dflash2 {
            let full_slots = if df.config.has_full_attention() {
                crate::dflash2::ring_slots_for_window(
                    capacity.max(df.config.sliding_window),
                )?
            } else {
                df.config.ring_slots
            };
            st.dflash2 = Some(crate::dflash2::DFlash2State::new_with_full_slots(
                ctx, &df.config, full_slots,
            )?);
            if self.mtp.is_some() && crate::spec::control::dflash2_hybrid_env() {
                st.hybrid = Some(crate::spec::control::HybridDrafter::new(
                    df.config.sliding_window,
                ));
            }
            st.last_draft_dflash2 = true;
            st.last_verified_dflash2 = true;
        }
        Ok(st)
    }

    /// GPU bytes one session holds with caches for `capacity` tokens and
    /// `checkpoints` snapshots: the K/V rows (the trunk's attention layers'
    /// and the MTP head's), the GDN windows and states and their verify
    /// alternates, the MTP pending row, and any DFlash KV rings.
    pub fn session_bytes(&self, capacity: usize, checkpoints: usize) -> u64 {
        let c = &self.cfg;
        let cap = capacity.next_multiple_of(4) as u64;
        let mtp = self.mtp.is_some();
        let kv_layers = (c.attn_layers() + usize::from(mtp)) as u64;
        let row = self.kv_format.row_bytes(c.head_dim) as u64;
        let kv = 2 * kv_layers * c.n_head_kv as u64 * cap * row;
        let gdn_layers = c.recurrent.iter().filter(|r| **r).count() as u64;
        let gdn_conv = gdn_layers * 4 * (3 * c.gdn_qkv()) as u64;
        let gdn_state = gdn_layers * 4 * (c.gdn_v_heads * c.gdn_dim * c.gdn_dim) as u64;
        let gdn_state_snap = match self.cached_states {
            crate::kernels::state_codec::CachedStates::Exact => gdn_state,
            crate::kernels::state_codec::CachedStates::Int8 => {
                gdn_layers
                    * crate::kernels::state_codec::state_codec_layer_bytes(
                        c.gdn_v_heads * c.gdn_dim,
                        c.gdn_dim,
                    ) as u64
            }
        };
        let gdn_live = gdn_conv + gdn_state;
        let gdn_snap = gdn_conv + gdn_state_snap;
        let pending = if mtp { 4 * c.hidden as u64 } else { 0 };
        let df_ring = self.dflash2.as_ref().map_or(0u64, |df| {
            let full_slots = if df.config.has_full_attention() {
                crate::dflash2::ring_slots_for_window(
                    capacity.max(df.config.sliding_window),
                )
                .unwrap_or(df.config.ring_slots)
            } else {
                df.config.ring_slots
            };
            df.config
                .layer_sliding_window
                .iter()
                .map(|w| {
                    let slots =
                        if w.is_some() { df.config.ring_slots } else { full_slots };
                    2u64 * slots as u64
                        * df.config.num_key_value_heads as u64
                        * df.config.head_dim as u64
                        * 2
                })
                .sum()
        });
        kv + 2 * gdn_live
            + pending
            + df_ring
            + checkpoints as u64 * (gdn_snap + pending + df_ring)
    }

    /// Under `--memory-limit-gb`: the longest context whose session (with
    /// `checkpoints` snapshots, growth to its full capacity and the
    /// speculative lookahead) fits what the limit leaves after `allocated`
    /// bytes (the weights and the scratch); `context_cap` becomes it, so the
    /// server caps `--max-seq` there and refuses longer requests.
    pub fn fit_context(
        &mut self,
        limit: u64,
        allocated: u64,
        checkpoints: usize,
    ) -> Result<usize> {
        let room = limit.saturating_sub(allocated);
        let max_ctx = self.cfg.context_length.min(attn::MAX_SEQ) / 4 * 4;
        // Binary search directly against `session_bytes(capacity_cap(ctx), checkpoints)`
        // so non-linear capacity steps (e.g. DFlash full-attention rings doubling
        // at 8,161+ rows across the live state and checkpoints) are accounted for
        // exactly.
        let mut lo = 0usize;
        let mut hi = max_ctx / 4;
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            let ctx_cand = mid * 4;
            if self.session_bytes(capacity_cap(ctx_cand), checkpoints) <= room {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let context = lo * 4;
        ensure!(
            context >= 4096,
            "--memory-limit-gb {:.1} leaves {:.2} GB after {:.1} GB of weights and scratch: a context \
             of {context} tokens (lily wants at least 4096)",
            limit as f64 / (1u64 << 30) as f64,
            room as f64 / 1e9,
            allocated as f64 / 1e9
        );
        self.context_cap = context;
        Ok(context)
    }

    /// Whether either the built-in MTP head or an external DFlash/DFlash2
    /// drafter is loaded.
    pub fn has_drafter(&self) -> bool {
        self.mtp.is_some() || self.dflash2.is_some()
    }

    /// Maximum total drafts a single `verify` pass accepts (widens to
    /// [`WIDE_MAX_DRAFTS`] on full-resident `>= 48 GiB` devices with a drafter).
    pub fn verify_max_drafts(&self) -> usize {
        if self.has_drafter() { self.verify_max_drafts } else { 0 }
    }

    /// Verify-scratch row capacity (`pending` + drafts) allocated by
    /// [`Self::new_scratch`].
    pub fn verify_max_rows(&self) -> usize {
        verify_scratch_rows(self.has_drafter(), self.verify_max_drafts)
    }

    /// Kernel-side ANE resident memory held outside Vulkan's
    /// `current_allocated()` (compiled programs, non-imported regions, and
    /// replay snapshots).
    pub fn ane_non_vulkan_bytes(&self) -> usize {
        #[cfg(target_os = "linux")]
        {
            self.ane_ffn.as_ref().map_or(0, |a| a.non_vulkan_resident_bytes())
        }
        #[cfg(not(target_os = "linux"))]
        {
            0
        }
    }

    pub fn new_scratch(&self, ctx: &MetalContext) -> Result<Scratch> {
        Scratch::new_with_dflash2(
            ctx,
            &self.cfg,
            self.prefill_rows,
            self.fused_experts(),
            self.verify_max_rows(),
            self.has_drafter() && self.verify_max_drafts > 1,
            self.dflash2.as_deref().map(|d| &d.config),
        )
    }

    /// Whether every routed expert stack (the MTP block's too) is Q4_K or
    /// Q8_0, whose gate, up and SwiGLU take one grouped GEMM
    /// ([`g::moe_grouped_fused`]): the scratch then holds no separate gate
    /// and up outputs.
    fn fused_experts(&self) -> bool {
        let fusable = |l: &LayerW| match &l.ffn {
            FfnW::Moe(f) => matches!(f.gate.ty, GgmlType::Q4K | GgmlType::Q8_0),
            FfnW::Dense { .. } => false,
        };
        self.layers.iter().all(fusable)
            && self.mtp.as_ref().is_none_or(|m| fusable(&m.layer))
    }
}

/// One layer's recurrent state or caches.
pub enum LayerState {
    /// `conv_alt`/`s_alt` receive the state after a verify pass's first row,
    /// which becomes current when its draft is rejected.
    Gdn {
        conv: Tensor,
        s: Tensor,
        conv_alt: Tensor,
        s_alt: Tensor,
    },
    Attn {
        k: KvCache,
        v: KvCache,
    },
}

/// The MTP head's per-session state: its K/V caches (row `p` holds the pair
/// of the trunk's hidden state at `p - 1` and the token at `p`, llama.cpp's
/// layout), the trunk's normed hidden row the next pair takes
/// (`pending_h`, the row at `pos - 1`), and the next row to write.
pub struct MtpState {
    pub k: KvCache,
    pub v: KvCache,
    pub pending_h: Tensor,
    pub pos: usize,
}

pub(super) struct VerifiedRows {
    pub pos: usize,
    pub pending: u32,
    pub rows: usize,
    pub draws: Vec<u32>,
    pub folded: bool,
    pub next_drafts: usize,
    pub params: SamplingParams,
    pub step0: usize,
    pub verified_dflash2: bool,
}

/// A session: caches and recurrent state at position `pos`.
pub struct Qwen36State {
    pub pos: usize,
    pub capacity: usize,
    /// The most rows the caches grow to (the model's context cap plus the
    /// lookahead, at most the attention kernel's limit).
    pub max_capacity: usize,
    pub layers: Vec<LayerState>,
    pub mtp: Option<MtpState>,
    /// Per-session DFlash / DFlash2 sliding (and optional full-attention) KV state.
    pub dflash2: Option<crate::dflash2::DFlash2State>,
    /// Reactive hybrid switcher between DFlash and built-in MTP when both are loaded.
    pub hybrid: Option<crate::spec::control::HybridDrafter>,
    pub(super) last_draft_dflash2: bool,
    pub(super) last_verified_dflash2: bool,
    /// Tracks whether recent tokens fall outside the narrow 98.6k draft head.
    pub(super) draft_vocab: DraftVocab,
    /// Last MTP/DFlash proposals whose kept distributions live in `Scratch::sampling`
    /// (verified against incoming `drafts` so synthetic verify calls never read
    /// stale distributions).
    pub(super) last_mtp_drafts: Vec<u32>,
    /// A verify pass that fed rows from this position and the draws of its
    /// rows, and whether it also ran the MTP head over its rows' pairs (the
    /// next drafts in `mtp_io`), until `finish_speculation` decides what
    /// stays.
    pub(super) spec: Option<VerifiedRows>,
    /// Storage format for cached GDN recurrent-state checkpoints.
    pub cached_states: crate::kernels::state_codec::CachedStates,
}

impl Qwen36State {
    pub fn new(
        ctx: &MetalContext,
        cfg: &Config,
        format: KvFormat,
        capacity: usize,
        max_capacity: usize,
        mtp: bool,
    ) -> Result<Self> {
        ensure!(
            max_capacity.is_multiple_of(4) && max_capacity <= attn::MAX_SEQ,
            "a cache of at most {max_capacity} rows"
        );
        ensure!(
            capacity <= max_capacity,
            "a session of {capacity} tokens exceeds the {max_capacity} rows this model serves"
        );
        let capacity = capacity.next_multiple_of(4).max(4);
        let ch = cfg.gdn_qkv();
        let layers = (0..cfg.n_layer)
            .map(|il| -> Result<LayerState> {
                Ok(if cfg.recurrent[il] {
                    let conv = || Tensor::zeros(ctx, &[3 * ch], DType::F32);
                    let s = || {
                        Tensor::zeros(
                            ctx,
                            &[cfg.gdn_v_heads * cfg.gdn_dim * cfg.gdn_dim],
                            DType::F32,
                        )
                    };
                    LayerState::Gdn {
                        conv: conv()?,
                        s: s()?,
                        conv_alt: conv()?,
                        s_alt: s()?,
                    }
                } else {
                    let c = || {
                        KvCache::zeros(
                            ctx,
                            format,
                            cfg.n_head_kv,
                            capacity,
                            cfg.head_dim,
                        )
                    };
                    LayerState::Attn { k: c()?, v: c()? }
                })
            })
            .collect::<Result<_>>()?;
        let mtp = if mtp {
            let c =
                || KvCache::zeros(ctx, format, cfg.n_head_kv, capacity, cfg.head_dim);
            Some(MtpState {
                k: c()?,
                v: c()?,
                pending_h: Tensor::zeros(ctx, &[cfg.hidden], DType::F32)?,
                pos: 0,
            })
        } else {
            None
        };
        Ok(Self {
            pos: 0,
            capacity,
            max_capacity,
            layers,
            mtp,
            dflash2: None,
            hybrid: None,
            last_draft_dflash2: false,
            last_verified_dflash2: false,
            draft_vocab: DraftVocab::default(),
            last_mtp_drafts: Vec::new(),
            spec: None,
            cached_states: crate::kernels::state_codec::CachedStates::default(),
        })
    }

    /// Whether the next speculative draft step uses DFlash/DFlash2 (`true`) or
    /// the built-in MTP head (`false`).
    pub(super) fn use_dflash2(&self) -> bool {
        if self.dflash2.is_none() {
            return false;
        }
        match &self.hybrid {
            Some(h) => h.active() == crate::spec::control::DrafterKind::DFlash2,
            None => true,
        }
    }

    /// Zeroes the recurrent state and rewinds (GPU idle).
    pub fn reset(&mut self) {
        for l in &self.layers {
            if let LayerState::Gdn { conv, s, .. } = l {
                conv.zero_fill();
                s.zero_fill();
            }
        }
        if let Some(m) = &mut self.mtp {
            m.pending_h.zero_fill();
            m.pos = 0;
        }
        if let Some(d) = &self.dflash2 {
            d.reset();
        }
        if let Some(h) = &mut self.hybrid {
            h.reset();
        }
        self.pos = 0;
        self.last_draft_dflash2 = self.dflash2.is_some();
        self.last_verified_dflash2 = self.dflash2.is_some();
        self.draft_vocab = DraftVocab::default();
        self.last_mtp_drafts.clear();
        self.spec = None;
    }

    /// Makes the GDN states saved after a verify pass's first row current.
    pub(crate) fn take_gdn_snapshots(&mut self) {
        for l in &mut self.layers {
            if let LayerState::Gdn { conv, s, conv_alt, s_alt } = l {
                std::mem::swap(conv, conv_alt);
                std::mem::swap(s, s_alt);
            }
        }
    }
}

/// GDN projections consumed by the recurrent update. During a wide verify
/// each recurrent layer retains its own rows until the accepted prefix is known.
struct GdnInputs {
    qkv: Tensor,
    z: Tensor,
    ga: Tensor,
    gb: Tensor,
}

impl GdnInputs {
    fn new(ctx: &MetalContext, cfg: &Config, rows: usize) -> Result<Self> {
        let f = |width| Tensor::zeros(ctx, &[rows * width], DType::F32);
        Ok(Self {
            qkv: f(cfg.gdn_qkv())?,
            z: f(cfg.gdn_inner())?,
            ga: f(cfg.gdn_v_heads)?,
            gb: f(cfg.gdn_v_heads)?,
        })
    }
}

/// The penalty counts and the probability mass behind pending proposals
/// must follow the same session across a turn. Swap buffer owners together.
pub(super) struct SessionSampler {
    pub(super) sampler: SamplerScratch,
    pub(super) draft_dists: DraftDists,
}

impl SessionSampler {
    pub(super) fn new(
        ctx: &MetalContext,
        vocab: usize,
        verify_rows: usize,
    ) -> Result<Self> {
        Ok(Self {
            sampler: SamplerScratch::new(ctx, vocab)?,
            draft_dists: DraftDists::new(ctx, verify_rows.saturating_sub(1).max(1))?,
        })
    }
}

/// Per-step intermediates, for up to [`Qwen36Model::prefill_rows`] rows.
pub struct Scratch {
    pub tokens: Tensor,
    /// The residual stream.
    pub x: Tensor,
    pub xn: Tensor,
    xbf: Tensor,
    /// The mixer's (GDN or attention) output projection.
    mix: Tensor,
    // GDN
    gdn_input: GdnInputs,
    replay: Vec<Option<GdnInputs>>,
    #[cfg(target_os = "linux")]
    replay_ptrs: Tensor,
    #[cfg(target_os = "linux")]
    replay_ptrs_cache: std::sync::Mutex<Vec<u64>>,
    c: Tensor,
    o: Tensor,
    y: Tensor,
    // Attention
    qg: Tensor,
    ak: Tensor,
    av: Tensor,
    qb: Tensor,
    kb: Tensor,
    vb: Tensor,
    attn: Tensor,
    split_partials: Tensor,
    split_stats: Tensor,
    // FFN
    rlogits: Tensor,
    shg: Tensor,
    pub rsel: Tensor,
    rw: Tensor,
    moe_mid: Tensor,
    moe_out: Tensor,
    /// The grouped expert GEMMs' scratch (MoE models only).
    moe_group: Option<g::MoeGroupScratch>,
    /// The shared expert's (MoE) or the MLP's (dense) gate, up and
    /// SwiGLU rows, and the down projection's output.
    sfg: Tensor,
    sfu: Tensor,
    sfm: Tensor,
    sout: Tensor,
    // Head
    pub hidden_norm: Tensor,
    // MTP
    /// `[rows + 1][hidden]`: a prompt run's MTP inputs, row 0 the
    /// session's pending row, row `i + 1` the run's row `i` normed.
    hbuf: Tensor,
    /// `[rows][2 hidden]`: normed embedding | normed hidden.
    cat: Tensor,
    /// Maximum rows per step this scratch holds (`rows.max(verify_rows)`).
    pub(super) max_rows: usize,
    /// Single-session verify limit. This also decides when a prompt switches
    /// from the decode kernels to prefill, regardless of batch capacity.
    pub(super) verify_rows: usize,
    /// Packed verification must use the same K-split reductions as the
    /// individual requests, even if their combined row count exceeds four.
    pub(super) packed_verify: bool,
    /// External `ContextCopy` drafts whose point-mass distributions were
    /// written into `draft_dists` via `set_copy_draft_dists`, consumed by the
    /// next `verify` call.
    pub(super) copy_drafts: Vec<u32>,
    /// The MTP head's normed last rows (`[verify_rows][hidden]`).
    pub(super) mtp_hn: Tensor,
    /// Single-row scratch for chained MTP draft hidden states so `mtp_hn` is
    /// never clobbered mid-chain.
    pub(super) mtp_hn_step: Tensor,
    /// U32[1 + verify_rows]: the MTP step's input token (0) and its proposals
    /// (1..), one per drafted row.
    pub mtp_io: Tensor,
    /// F32[verify_rows]: the drafts' probabilities under the MTP head.
    pub mtp_prob: Tensor,
    /// Scratch for `argmax_prob_f32` during greedy MTP drafting.
    pub(super) draft_argmax_sums: Tensor,
    /// F32[vocab] initialized once to `-inf` for the narrow 98.6k draft head.
    pub(super) narrow_logits: Tensor,
    pub logits: Tensor,
    /// The last (or only) row's logits: `logits[0..vocab]`.
    pub logits_last: Tensor,
    pub(super) sampling: SessionSampler,
    /// One sampler per persistent slot, independent of GPU row order.
    pub(super) session_samplers: Vec<SessionSampler>,
    /// U32[2]: the ping-pong slots the in-graph sampler draws into.
    pub next_token: Tensor,
    /// One draw per activation. Its length tracks the packed verify capacity.
    pub draws: Tensor,
    /// U32[verify_rows]: tokens a verify pass feeds.
    pub spec_tokens: Tensor,
    /// The chunked GDN's staging (`qkv`, `w`, `u`, `p`, `g`) for a prompt
    /// step's rows, when they reach [`k::GDN_CHUNK_MIN_ROWS`].
    gchunk: Option<[Tensor; 5]>,
    /// Optional DFlash / DFlash2 scratch buffers (allocated only when loaded).
    pub(super) dflash2: Option<crate::dflash2::DFlash2Scratch>,
    pub(super) dflash2_dequant: Tensor,
    pub(super) dflash2_embed_f32: Tensor,
    pub(super) dflash2_pred_f32: Tensor,
}

impl Scratch {
    #[allow(dead_code)]
    pub(crate) fn new(
        ctx: &MetalContext,
        cfg: &Config,
        rows: usize,
        fused_experts: bool,
        verify_rows: usize,
        wide_verify: bool,
    ) -> Result<Self> {
        Self::new_with_dflash2(
            ctx,
            cfg,
            rows,
            fused_experts,
            verify_rows,
            wide_verify,
            None,
        )
    }

    pub(crate) fn new_with_dflash2(
        ctx: &MetalContext,
        cfg: &Config,
        rows: usize,
        fused_experts: bool,
        verify_rows: usize,
        wide_verify: bool,
        dflash2_cfg: Option<&crate::dflash2::DFlash2Config>,
    ) -> Result<Self> {
        let verify_rows = verify_rows.max(MAX_ROWS);
        let r = rows.max(verify_rows);
        let f = |n: usize| Tensor::zeros(ctx, &[n], DType::F32);
        let b = |n: usize| Tensor::zeros(ctx, &[n], DType::BF16);
        let u = |n: usize| Tensor::zeros(ctx, &[n], DType::U32);
        let h = cfg.hidden;
        let ch = cfg.gdn_qkv();
        let inner = cfg.gdn_inner();
        let hq = cfg.n_head * cfg.head_dim;
        let kv = cfg.kv_width();
        // A dense model's MoE buffers are a placeholder element each.
        let used = cfg.n_expert_used.max(1);
        let experts = cfg.n_expert.max(1);
        let ff_mlp = if cfg.is_moe() { cfg.ff_shared } else { cfg.ff_dense };
        // The split decode's partials, for any context the kernels take
        // (`attn::sdpa_decode_scratch_splits`: 2 MB for Qwen3.6, 24 MiB for
        // Agnes 3.0 Flash with matrix units and 96 MiB without).
        let splits = attn::sdpa_decode_scratch_splits(
            ctx,
            cfg.n_head,
            cfg.n_head_kv,
            cfg.head_dim,
        );
        // A prompt run's bfloat inputs feed the matrix-unit GEMMs only;
        // without matrix units the projections read f32 (two values keep
        // the buffer valid).
        let widest = [2 * h, inner, hq, ff_mlp].into_iter().max().unwrap_or(h);
        let xbf = if ctx.matrix_units() { r * widest } else { 2 };
        let logits = f(verify_rows * cfg.vocab)?;
        let narrow_logits =
            Tensor::from_f32(ctx, &vec![f32::NEG_INFINITY; cfg.vocab], &[cfg.vocab])?;
        let draft_argmax_sums = f(crate::kernels::elementwise::ARGMAX_GROUPS)?;
        // The chunked GDN runs on the matrix units only (`k::gdn`).
        let gchunk = if r >= k::GDN_CHUNK_MIN_ROWS && ctx.matrix_units() {
            let shapes = k::gdn_chunk_shapes(r, cfg.gdn_k_heads, cfg.gdn_v_heads);
            let t = |i: usize| Tensor::zeros(ctx, &[shapes[i].0], shapes[i].1);
            Some([t(0)?, t(1)?, t(2)?, t(3)?, t(4)?])
        } else {
            None
        };
        Ok(Self {
            gchunk,
            logits_last: logits.view(0, &[cfg.vocab])?,
            tokens: u(r)?,
            x: f(r * h)?,
            xn: f(r * h)?,
            xbf: b(xbf)?,
            mix: f(r * h)?,
            gdn_input: GdnInputs::new(ctx, cfg, r)?,
            replay: cfg
                .recurrent
                .iter()
                .map(|&recurrent| {
                    (wide_verify && recurrent)
                        .then(|| GdnInputs::new(ctx, cfg, verify_rows))
                        .transpose()
                })
                .collect::<Result<_>>()?,
            #[cfg(target_os = "linux")]
            replay_ptrs: {
                let gdn_layers = cfg.recurrent.iter().filter(|&&r| r).count();
                let words = if wide_verify && gdn_layers > 0 {
                    gdn_layers * k::GDN_REPLAY_PTRS_PER_LAYER * 2
                } else {
                    1
                };
                u(words)?
            },
            #[cfg(target_os = "linux")]
            replay_ptrs_cache: std::sync::Mutex::new(Vec::new()),
            c: f(r * ch)?,
            o: f(r * inner)?,
            y: f(r * inner)?,
            qg: f(r * 2 * hq)?,
            ak: f(r * kv)?,
            av: f(r * kv)?,
            qb: Tensor::zeros(ctx, &[r, cfg.n_head, cfg.head_dim], DType::BF16)?,
            kb: b(r * kv)?,
            vb: b(r * kv)?,
            attn: Tensor::zeros(ctx, &[r, cfg.n_head, cfg.head_dim], DType::BF16)?,
            split_partials: f(cfg.n_head * splits * cfg.head_dim)?,
            split_stats: f(cfg.n_head * splits * 2)?,
            rlogits: f(r * experts)?,
            shg: f(r)?,
            rsel: u(r * used)?,
            rw: f(r * used)?,
            moe_mid: f(if cfg.is_moe() { r * used * cfg.ff_expert } else { 1 })?,
            moe_out: f(if cfg.is_moe() { r * h } else { 1 })?,
            moe_group: match (cfg.is_moe(), fused_experts) {
                (false, _) => None,
                (true, true) => Some(g::MoeGroupScratch::fused(
                    ctx,
                    r,
                    used,
                    cfg.n_expert,
                    cfg.ff_expert,
                    h,
                )?),
                (true, false) => Some(g::MoeGroupScratch::new(
                    ctx,
                    r * used,
                    cfg.n_expert,
                    cfg.ff_expert,
                    h,
                )?),
            },
            sfg: f(r * ff_mlp)?,
            sfu: f(r * ff_mlp)?,
            sfm: f(r * ff_mlp)?,
            sout: f(r * h)?,
            hidden_norm: f(verify_rows * h)?,
            hbuf: f((r + 1) * h)?,
            cat: f(r * 2 * h)?,
            max_rows: r,
            verify_rows,
            packed_verify: false,
            copy_drafts: Vec::new(),
            mtp_hn: f(verify_rows * h)?,
            mtp_hn_step: f(h)?,
            mtp_io: u(1 + verify_rows)?,
            mtp_prob: f(verify_rows)?,
            draft_argmax_sums,
            narrow_logits,
            logits,
            sampling: SessionSampler::new(ctx, cfg.vocab, verify_rows)?,
            session_samplers: Vec::new(),
            next_token: u(2)?,
            draws: u(verify_rows)?,
            spec_tokens: u(verify_rows)?,
            dflash2: dflash2_cfg
                .map(|dc| {
                    crate::dflash2::DFlash2Scratch::new_with_prefill_cap(
                        ctx,
                        dc,
                        r,
                        verify_rows,
                        None,
                    )
                })
                .transpose()?,
            dflash2_dequant: b(dflash2_cfg.map_or(2, |dc| dc.dequant_scratch_elems(r)))?,
            dflash2_embed_f32: f(dflash2_cfg.map_or(1, |dc| dc.block_size * h))?,
            dflash2_pred_f32: f(dflash2_cfg.map_or(1, |dc| dc.block_size * h))?,
        })
    }

    /// Reserve one prediction per active request before the server measures
    /// resident scratch. Reuse the prompt activations, growing just the head
    /// outputs and any per-layer GDN replay inputs. The solo draft chain,
    /// sampler distributions and prefill crossover keep their original sizes.
    pub(super) fn reserve_batch_verify(
        &mut self,
        ctx: &MetalContext,
        cfg: &Config,
        slots: usize,
    ) -> Result<()> {
        let rows = (2 * slots.min(crate::engine::scheduling::DEFAULT_MAX_BATCH))
            .min(self.max_rows);
        if rows <= self.draws.numel() {
            return Ok(());
        }
        // A single prediction per run can roll back by swapping the saved
        // state. Longer runs also need the GDN inputs for every packed offset.
        for input in self.replay.iter_mut().flatten() {
            *input = GdnInputs::new(ctx, cfg, rows)?;
        }
        let logits = Tensor::zeros(ctx, &[rows * cfg.vocab], DType::F32)?;
        self.logits_last = logits.view(0, &[cfg.vocab])?;
        self.logits = logits;
        self.hidden_norm = Tensor::zeros(ctx, &[rows * cfg.hidden], DType::F32)?;
        self.draws = Tensor::zeros(ctx, &[rows], DType::U32)?;
        Ok(())
    }

    /// Packed runs must use the decode reductions even when they have more
    /// rows together than a single-session verification pass.
    pub(super) fn gemv_limit(&self) -> usize {
        if self.packed_verify { self.draws.numel() } else { self.verify_rows }
    }

    /// Stages a run's token ids (at most the scratch's rows; checked against the
    /// vocabulary by the callers, [`check_tokens`]).
    pub(crate) fn stage_tokens(&self, tokens: &[u32]) -> Result<()> {
        crate::glm53::model::write_words(&self.tokens, tokens)
    }

    /// The sampler's buffers.
    pub fn sampler(&self) -> &SamplerScratch {
        &self.sampling.sampler
    }
}

/// Refuses token ids outside the vocabulary before they reach the GPU (the
/// embedding kernel adds `id * row_bytes` to the table's address).
pub fn check_tokens(tokens: &[u32], vocab: usize) -> Result<()> {
    if let Some(&t) = tokens.iter().find(|&&t| t as usize >= vocab) {
        anyhow::bail!("token id {t} is outside the vocabulary of {vocab}");
    }
    Ok(())
}

/// Which rows' logits a forward step computes into `Scratch::logits`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Logits {
    None,
    /// The last row's, at `logits[0..vocab]`.
    Last,
    /// Every row's, row `i` at `logits[i * vocab..]` (at most `Scratch::verify_rows` rows).
    All,
}

impl Qwen36Model {
    /// The pass a step is encoded into: concurrent, its dependency levels
    /// separated by barriers; `LILY_QWEN36_SERIAL=1` makes every dispatch
    /// its own level (A/B and debugging).
    pub fn begin<'c>(&self, ctx: &'c MetalContext) -> Result<ComputePass<'c>> {
        static SERIAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *SERIAL.get_or_init(|| std::env::var_os("LILY_QWEN36_SERIAL").is_some()) {
            ctx.begin()
        } else {
            ctx.begin_concurrent()
        }
    }

    /// Feeds `tokens` (at most [`Self::prefill_rows`]) at the state's position,
    /// leaving logits as `logits` says, and advances the state.
    pub fn forward(
        &self,
        ctx: &MetalContext,
        st: &mut Qwen36State,
        sc: &mut Scratch,
        tokens: &[u32],
        logits: Logits,
    ) -> Result<()> {
        let m = tokens.len();
        ensure!((1..=sc.max_rows).contains(&m), "forward of {m} rows");
        ensure!(st.pos + m <= st.capacity, "state capacity {}", st.capacity);
        check_tokens(tokens, self.cfg.vocab)?;
        sc.stage_tokens(tokens)?;
        self.run_rows(ctx, st, sc, m, logits, None, |_| Ok(()))?;
        st.pos += m;
        Ok(())
    }

    /// Feeds a whole prompt in runs of [`Self::prefill_rows`] rows, the last
    /// row's logits at the end.
    pub fn prefill(
        &self,
        ctx: &MetalContext,
        st: &mut Qwen36State,
        sc: &mut Scratch,
        tokens: &[u32],
    ) -> Result<()> {
        let n = tokens.len();
        for (i, chunk) in tokens.chunks(self.prefill_rows).enumerate() {
            let last = (i + 1) * self.prefill_rows >= n;
            let l = if last { Logits::Last } else { Logits::None };
            self.forward(ctx, st, sc, chunk, l)?;
        }
        Ok(())
    }

    /// Runs a step of the `m` rows staged in `sc.tokens` at the state's
    /// position (without advancing it), `tail` encoded at its end, and
    /// waits. Prompt runs take a pass per few layers (a command buffer's
    /// time is limited by the kernel driver); decode steps one pass.
    #[allow(clippy::too_many_arguments)]
    pub fn run_rows(
        &self,
        ctx: &MetalContext,
        st: &Qwen36State,
        sc: &Scratch,
        m: usize,
        logits: Logits,
        snap: Option<usize>,
        tail: impl FnOnce(&ComputePass<'_>) -> Result<()>,
    ) -> Result<()> {
        self.run_rows_with_aux(ctx, st, sc, m, logits, snap, None, tail)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_rows_with_aux(
        &self,
        ctx: &MetalContext,
        st: &Qwen36State,
        sc: &Scratch,
        m: usize,
        logits: Logits,
        snap: Option<usize>,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
        tail: impl FnOnce(&ComputePass<'_>) -> Result<()>,
    ) -> Result<()> {
        let n = self.cfg.n_layer;
        ensure!((1..=sc.max_rows).contains(&m), "step of {m} rows");
        ensure!(logits != Logits::All || m <= sc.verify_rows, "logits of {m} rows");
        ensure!(st.pos + m <= st.capacity, "state capacity {}", st.capacity);
        #[cfg(target_os = "linux")]
        if let Some(ane) = &self.ane_ffn
            && logits != Logits::All
            && snap.is_none()
            && m >= ane.min_rows
            && m <= ane.chunk_m
        {
            return self.run_rows_ane_ffn(
                ctx,
                st,
                sc,
                ane,
                m,
                logits,
                snap,
                dflash2_aux,
                tail,
            );
        }
        let per_pass = if m <= sc.verify_rows { n } else { 4 };
        let mut pending: std::collections::VecDeque<crate::metal::PendingPass<'_>> =
            std::collections::VecDeque::new();
        let mut start = 0;
        let mut tail = Some(tail);
        while start < n {
            let end = (start + per_pass).min(n);
            let pass = self.begin(ctx)?;
            self.encode_layers_with_aux(
                ctx,
                &pass,
                st,
                sc,
                &sc.tokens,
                m,
                logits,
                snap,
                start..end,
                dflash2_aux,
            )?;
            while pending.len() >= 2 {
                pending.pop_front().expect("in flight").wait()?;
            }
            if end == n {
                (tail.take().expect("tail runs once"))(&pass)?;
                pass.commit_wait()?;
            } else {
                pending.push_back(pass.commit()?);
            }
            start = end;
        }
        for p in pending {
            p.wait()?;
        }
        Ok(())
    }

    /// Prefill path offloading dense SwiGLU FFN layers and optional mixer dense
    /// projections onto Linux `accel/ane` while Borealis runs embeddings, norms,
    /// GDN/attention cores, residuals, and the LM head.
    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn run_rows_ane_ffn(
        &self,
        ctx: &MetalContext,
        st: &Qwen36State,
        sc: &Scratch,
        ane: &crate::ane_ffn::AneDenseFfn,
        m: usize,
        logits: Logits,
        snap: Option<usize>,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
        tail: impl FnOnce(&ComputePass<'_>) -> Result<()>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let n = cfg.n_layer;
        let fuse = self.fuse_norm();
        ensure!((1..=sc.max_rows).contains(&m), "step of {m} rows");
        ensure!(st.pos + m <= st.capacity, "state capacity {}", st.capacity);

        let mut ring =
            crate::ane_ffn::PendingRing::new(crate::ane_ffn::DEFAULT_PENDING_RING);
        let mut pass = self.begin(ctx)?;
        k::embed(ctx, &pass, &self.embed, &sc.tokens, &sc.x, m)?;
        pass.memory_barrier()?;

        let mut normed_for_next = false;
        for il in 0..n {
            let l = &self.layers[il];
            if !normed_for_next {
                self.rmsnorm(ctx, &pass, &sc.x, &l.attn_norm, &sc.xn, m)?;
                pass.memory_barrier()?;
            }
            let replay =
                if snap.is_some() && m > 2 { sc.replay[il].as_ref() } else { None };
            match (&l.mixer, &st.layers[il]) {
                (Mixer::Gdn(w), LayerState::Gdn { conv, s, conv_alt, s_alt }) => {
                    let snap =
                        snap.map(|row| GdnSnapshot { row, conv: conv_alt, s: s_alt });
                    pass = self.gdn_ane(
                        ctx,
                        pass,
                        &mut ring,
                        sc,
                        ane,
                        il,
                        replay.unwrap_or(&sc.gdn_input),
                        w,
                        &GdnState { conv, s },
                        snap.as_ref(),
                        m,
                    )?;
                }
                (Mixer::Attn(w), LayerState::Attn { k: kc, v: vc }) => {
                    pass = self.attention_ane(
                        ctx, pass, &mut ring, sc, ane, il, w, kc, vc, st.pos, m,
                    )?;
                }
                _ => anyhow::bail!("a block's state does not match its kind"),
            }
            if fuse {
                k::residual_norm(
                    ctx,
                    &pass,
                    &sc.x,
                    &sc.mix,
                    None,
                    &l.post_norm,
                    &sc.xn,
                    m,
                    cfg.hidden,
                    cfg.rms_eps,
                )?;
            } else {
                g::add(ctx, &pass, &sc.x, &sc.mix, &sc.x, m * cfg.hidden)?;
                pass.memory_barrier()?;
                self.rmsnorm(ctx, &pass, &sc.x, &l.post_norm, &sc.xn, m)?;
            }
            pass.memory_barrier()?;

            let next_norm =
                (fuse && il + 1 < n).then(|| &self.layers[il + 1].attn_norm);
            if ane.has_layer(il) {
                if let Some(gs) = self.ane_gpu_ffn.get(il).and_then(|o| o.as_ref()) {
                    pass = ane.run_ffn_layer_split(
                        ctx,
                        pass,
                        &mut ring,
                        |c| self.begin(c),
                        il,
                        &sc.xn,
                        &sc.sout,
                        m,
                        |p| self.dense_ffn_gpu_slice(ctx, p, sc, gs, m),
                    )?;
                } else {
                    pass = ane.run_ffn_layer(
                        ctx,
                        pass,
                        &mut ring,
                        |c| self.begin(c),
                        il,
                        &sc.xn,
                        &sc.sout,
                        m,
                    )?;
                }
                match next_norm {
                    Some(w) => {
                        k::residual_norm(
                            ctx,
                            &pass,
                            &sc.x,
                            &sc.sout,
                            None,
                            w,
                            &sc.xn,
                            m,
                            cfg.hidden,
                            cfg.rms_eps,
                        )?;
                        normed_for_next = true;
                    }
                    None => {
                        g::add(ctx, &pass, &sc.x, &sc.sout, &sc.x, m * cfg.hidden)?;
                        normed_for_next = false;
                    }
                }
                pass.memory_barrier()?;
            } else {
                self.ffn(ctx, &pass, sc, &l.ffn, m, next_norm)?;
                normed_for_next = next_norm.is_some();
            }
            if let (Some(df), Some((dst_aux, skip, count))) =
                (&self.dflash2, dflash2_aux)
                && let Some(tap) =
                    df.config.target_layer_ids.iter().position(|&t| t == il)
            {
                crate::kernels::dflash2::pack_aux_hc_mean_f32_bf16(
                    ctx,
                    &pass,
                    &sc.x,
                    dst_aux,
                    cfg.hidden,
                    1,
                    df.config.target_layer_ids.len(),
                    tap,
                    skip,
                    count,
                )?;
                pass.level_barrier(&[dst_aux])?;
            }
        }

        self.encode_head(ctx, &pass, sc, m, logits)?;
        tail(&pass)?;
        ring.push(pass.commit()?)?;
        ring.wait_all()
    }

    /// GDN mixer with optional ANE offload of `[qkv; gate]` and `ssm_out` dense
    /// projections (`LILY_ANE_PREFILL_MIXER=1` or `LILY_ANE_PREFILL=all`).
    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn gdn_ane<'a>(
        &self,
        ctx: &'a MetalContext,
        mut pass: ComputePass<'a>,
        ring: &mut crate::ane_ffn::PendingRing<'a>,
        sc: &Scratch,
        ane: &crate::ane_ffn::AneDenseFfn,
        il: usize,
        input: &GdnInputs,
        w: &GdnW,
        st: &GdnState<'_>,
        snap: Option<&GdnSnapshot<'_>>,
        m: usize,
    ) -> Result<ComputePass<'a>> {
        if !ane.has_mixer_layer(il) {
            self.gdn(ctx, &pass, sc, input, w, st, snap, m)?;
            return Ok(pass);
        }
        let cfg = &self.cfg;
        if ane.has_mixer_in(il) {
            let qkv_w = cfg.gdn_qkv();
            let inner = cfg.gdn_inner();
            pass = ane.run_mixer_in(
                ctx,
                pass,
                ring,
                |c| self.begin(c),
                il,
                &sc.xn,
                m,
                &[(&input.qkv, 0, qkv_w), (&input.z, qkv_w, inner)],
                |p| {
                    self.proj(
                        ctx,
                        p,
                        &[(&w.alpha, &input.ga), (&w.beta, &input.gb)],
                        &sc.xn,
                        None,
                        m,
                        sc,
                    )
                },
            )?;
        } else {
            let xb = self.bf16_input(ctx, &pass, sc, &sc.xn, cfg.hidden, m)?;
            self.proj(
                ctx,
                &pass,
                &[
                    (&w.qkv, &input.qkv),
                    (&w.gate, &input.z),
                    (&w.alpha, &input.ga),
                    (&w.beta, &input.gb),
                ],
                &sc.xn,
                xb,
                m,
                sc,
            )?;
            pass.memory_barrier()?;
        }

        let p = GdnParams {
            conv_w: &w.conv,
            ssm_a: &w.ssm_a,
            dt_bias: &w.dt_bias,
            norm: &w.norm,
        };
        if m <= MAX_ROWS {
            k::gdn_step(
                ctx,
                &pass,
                &p,
                st,
                snap,
                &input.qkv,
                &input.ga,
                &input.gb,
                &input.z,
                &sc.y,
                m,
                cfg.gdn_k_heads,
                cfg.rms_eps,
            )?;
        } else {
            let chunk = sc.gchunk.as_ref().map(|[qkv, w, u, p, g]| k::GdnChunk {
                qkv,
                w,
                u,
                p,
                g,
            });
            k::gdn(
                ctx,
                &pass,
                &p,
                st,
                snap,
                chunk.as_ref(),
                &input.qkv,
                &input.ga,
                &input.gb,
                &input.z,
                &sc.c,
                &sc.o,
                &sc.y,
                m,
                cfg.gdn_k_heads,
                cfg.rms_eps,
            )?;
        }
        pass.memory_barrier()?;
        if m <= MAX_ROWS {
            k::gdn_conv_window(ctx, &pass, &p, st, snap, &input.qkv, m)?;
        }

        if ane.has_mixer_out(il) {
            pass = ane.run_mixer_out(
                ctx,
                pass,
                ring,
                |c| self.begin(c),
                il,
                &sc.y,
                &sc.mix,
                m,
            )?;
        } else {
            let xb = self.bf16_input(ctx, &pass, sc, &sc.y, cfg.gdn_inner(), m)?;
            self.proj(ctx, &pass, &[(&w.out, &sc.mix)], &sc.y, xb, m, sc)?;
            pass.memory_barrier()?;
        }
        Ok(pass)
    }

    /// Full-attention mixer with optional ANE offload of `[q; k; v]` and `o`
    /// dense projections (`LILY_ANE_PREFILL_MIXER=1` or `LILY_ANE_PREFILL=all`).
    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn attention_ane<'a>(
        &self,
        ctx: &'a MetalContext,
        mut pass: ComputePass<'a>,
        ring: &mut crate::ane_ffn::PendingRing<'a>,
        sc: &Scratch,
        ane: &crate::ane_ffn::AneDenseFfn,
        il: usize,
        w: &AttnW,
        kc: &KvCache,
        vc: &KvCache,
        pos0: usize,
        m: usize,
    ) -> Result<ComputePass<'a>> {
        if !ane.has_mixer_layer(il) {
            self.attention(ctx, &pass, sc, w, kc, vc, pos0, m)?;
            return Ok(pass);
        }
        let cfg = &self.cfg;
        let (nq, nkv, d) = (cfg.n_head, cfg.n_head_kv, cfg.head_dim);
        if ane.has_mixer_in(il) {
            let qg_w = cfg.q_gate();
            let kv_w = cfg.kv_width();
            pass = ane.run_mixer_in(
                ctx,
                pass,
                ring,
                |c| self.begin(c),
                il,
                &sc.xn,
                m,
                &[(&sc.qg, 0, qg_w), (&sc.ak, qg_w, kv_w), (&sc.av, qg_w + kv_w, kv_w)],
                |_| Ok(()),
            )?;
        } else {
            let xb = self.bf16_input(ctx, &pass, sc, &sc.xn, cfg.hidden, m)?;
            self.proj(ctx, &pass, &[(&w.q, &sc.qg)], &sc.xn, xb, m, sc)?;
            self.proj(
                ctx,
                &pass,
                &[(&w.k, &sc.ak), (&w.v, &sc.av)],
                &sc.xn,
                xb,
                m,
                sc,
            )?;
            pass.memory_barrier()?;
        }

        k::attn_prep(
            ctx,
            &pass,
            &sc.qg,
            &sc.ak,
            &sc.av,
            &w.q_norm,
            &w.k_norm,
            &sc.qb,
            &sc.kb,
            &sc.vb,
            m,
            nq,
            nkv,
            pos0,
            cfg.rope_dim,
            cfg.rope_theta,
            cfg.rms_eps,
        )?;
        pass.memory_barrier()?;
        let kb = sc.kb.view(0, &[m, nkv, d])?;
        let vb = sc.vb.view(0, &[m, nkv, d])?;
        attn::scatter_kv(ctx, &pass, kc, &kb, pos0)?;
        attn::scatter_kv(ctx, &pass, vc, &vb, pos0)?;
        pass.memory_barrier()?;
        let scale = 1.0 / (d as f32).sqrt();
        let q = sc.qb.view(0, &[m, nq, d])?;
        let out = sc.attn.view(0, &[m, nq, d])?;
        if m <= sc.verify_rows {
            for r in 0..m {
                if r > 0 {
                    pass.memory_barrier()?;
                }
                let qr = sc.qb.view(r * nq * d, &[nq, d])?;
                let qgr = sc.qg.view(r * nq * 2 * d, &[nq * 2 * d])?;
                let yr = sc.y.view(r * nq * d, &[nq * d])?;
                let or = sc.attn.view(r * nq * d, &[nq, d])?;
                attn::sdpa_decode_split64_gated(
                    ctx,
                    &pass,
                    &qr,
                    kc,
                    vc,
                    &qgr,
                    &yr,
                    &or,
                    pos0 + r + 1,
                    scale,
                    (&sc.split_partials, &sc.split_stats),
                )?;
            }
        } else {
            ensure!(
                self.kv_format == KvFormat::Bf16,
                "prompt attention reads bf16 caches"
            );
            attn::sdpa_prefill(
                ctx, &pass, &q, &kc.values, &vc.values, &out, pos0, scale,
            )?;
            pass.memory_barrier()?;
            k::attn_gate(ctx, &pass, &sc.attn, &sc.qg, &sc.y, m, nq)?;
        }
        pass.memory_barrier()?;

        if ane.has_mixer_out(il) {
            pass = ane.run_mixer_out(
                ctx,
                pass,
                ring,
                |c| self.begin(c),
                il,
                &sc.y,
                &sc.mix,
                m,
            )?;
        } else {
            let xb = self.bf16_input(ctx, &pass, sc, &sc.y, nq * d, m)?;
            self.proj(ctx, &pass, &[(&w.o, &sc.mix)], &sc.y, xb, m, sc)?;
            pass.memory_barrier()?;
        }
        Ok(pass)
    }

    /// Encodes layers `layers` of a step of `m` rows at the state's
    /// position into `pass` (tokens read from `tokens` on the GPU): the
    /// embedding when they start at layer 0, the head when they end at the
    /// last layer.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_layers(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        st: &Qwen36State,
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
    pub(super) fn encode_layers_with_aux(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        st: &Qwen36State,
        sc: &Scratch,
        tokens: &Tensor,
        m: usize,
        logits: Logits,
        snap: Option<usize>,
        layers: std::ops::Range<usize>,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
    ) -> Result<()> {
        ensure!(st.pos + m <= st.capacity, "state capacity {}", st.capacity);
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

    /// The same packed graph serves prompt, verify and independent sessions.
    /// Only the mixer consults session ownership.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_rows(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layout: &Layout<'_, Qwen36State>,
        sc: &Scratch,
        tokens: &Tensor,
        logits: Logits,
        snap: Option<usize>,
        layers: std::ops::Range<usize>,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
    ) -> Result<()> {
        let m = layout.len();
        let cfg = &self.cfg;
        ensure!((1..=sc.max_rows).contains(&m), "step of {m} rows");
        ensure!(logits != Logits::All || m <= sc.gemv_limit(), "logits of {m} rows");
        ensure!(layers.end <= cfg.n_layer, "layers {layers:?}");
        if layers.start == 0 {
            k::embed(ctx, pass, &self.embed, tokens, &sc.x, m)?;
            pass.memory_barrier()?;
        }
        for il in layers.clone() {
            // A block's FFN residual also norms the next block's input.
            let fuse = self.fuse_norm();
            let next =
                (fuse && il + 1 < layers.end).then(|| &self.layers[il + 1].attn_norm);
            self.encode_block(
                ctx,
                pass,
                sc,
                &self.layers[il],
                match layout {
                    Layout::Sessions(_) | Layout::Blocks(_) => {
                        BlockState::Sessions { rows: layout, il }
                    }
                    Layout::Sequence { state, .. } => BlockState::Sequence {
                        layer: &state.layers[il],
                        pos: state.pos,
                        snap,
                        replay: if snap.is_some() && m > 2 {
                            sc.replay[il].as_ref()
                        } else {
                            None
                        },
                    },
                },
                m,
                fuse && il > layers.start,
                next,
            )?;
            if let (Some(df), Some((dst_aux, skip, count))) =
                (&self.dflash2, dflash2_aux)
                && let Some(tap) =
                    df.config.target_layer_ids.iter().position(|&t| t == il)
            {
                crate::kernels::dflash2::pack_aux_hc_mean_f32_bf16(
                    ctx,
                    pass,
                    &sc.x,
                    dst_aux,
                    cfg.hidden,
                    1,
                    df.config.target_layer_ids.len(),
                    tap,
                    skip,
                    count,
                )?;
                pass.level_barrier(&[dst_aux])?;
            }
        }
        if layers.end < cfg.n_layer {
            return Ok(());
        }
        self.encode_head(ctx, pass, sc, m, logits)
    }

    /// Runs the DFlash / DFlash2 parallel block-diffusion drafter for `limit`
    /// proposals (`1..=df.config.max_drafts()`), writing token ids into
    /// `sc.mtp_io[1..=limit]`, top-1 probabilities into `sc.mtp_prob[0..limit]`,
    /// and exact sparse distributions into `sc.sampling.draft_dists[0..limit]`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_dflash2_draft(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        dst: &crate::dflash2::DFlash2State,
        dsc: &crate::dflash2::DFlash2Scratch,
        sc: &Scratch,
        base_pos: usize,
        limit: usize,
        wide: bool,
        params: &SamplingParams,
        rng_step: usize,
    ) -> Result<()> {
        let df = self
            .dflash2
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("encode_dflash2_draft without dflash2"))?;
        let h = self.cfg.hidden;
        let vocab = self.cfg.vocab;
        let attn_len = df.config.attn_block_len(limit);
        let blk_ids = dsc.block_ids.view(0, &[attn_len])?;
        let emb_f32 = sc.dflash2_embed_f32.view(0, &[attn_len * h])?;
        k::embed(ctx, pass, &self.embed, &blk_ids, &emb_f32, attn_len)?;
        pass.memory_barrier()?;
        let x_bf16 = dsc.x.view(0, &[attn_len, h])?;
        crate::kernels::dflash2::extract_stream0_f32_bf16(
            ctx, pass, &emb_f32, &x_bf16, attn_len, 1, h,
        )?;
        pass.level_barrier(&[&x_bf16])?;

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
        let head = self.draft_head.as_ref().unwrap_or(&self.output);
        let narrow = !wide && self.draft_narrow && vocab == QWEN38_VOCAB;
        // Prefer single-pass INT8 G16 Q8_0 GEMV directly from BF16 `pred_hs`
        // over `self.output` (500 GB/s in one pass for up to 8 draft rows)
        // instead of casting to F32 and splitting `Q4_0` across two slower
        // m<=4 passes (~4× faster draft LM head on Qwen3.5-4B/9B).
        let use_q8_fast = self.output.ty == GgmlType::Q8_0
            && self.output.rows == vocab
            && h.is_multiple_of(32);
        let (pred_logits, topk_layout) = if use_q8_fast && narrow {
            let low_rows = DRAFT_LOW_ROWS;
            let spec_from = DRAFT_SPECIAL_FROM;
            let spec_rows = vocab - spec_from;
            let low_w = QWeight {
                t: self.output.t.view(0, &[low_rows * self.output.row_bytes])?,
                ty: self.output.ty,
                cols: self.output.cols,
                rows: low_rows,
                row_bytes: self.output.row_bytes,
                layout: self.output.layout,
                mlx: None,
            };
            let spec_w = QWeight {
                t: self.output.t.view(
                    spec_from * self.output.row_bytes,
                    &[spec_rows * self.output.row_bytes],
                )?,
                ty: self.output.ty,
                cols: self.output.cols,
                rows: spec_rows,
                row_bytes: self.output.row_bytes,
                layout: self.output.layout,
                mlx: None,
            };
            let max_wide = crate::kernels::qwen_gguf::GEMV_MAX_ROWS_WIDE;
            let max_base = crate::kernels::qwen_gguf::GEMV_MAX_ROWS;
            let probe_m = limit.min(max_wide);
            let step = if probe_m > max_base
                && crate::kernels::qwen_gguf::gemv_supports_wide(
                    ctx,
                    GgmlType::Q8_0,
                    h,
                    low_rows + spec_rows,
                    probe_m,
                ) {
                max_wide
            } else {
                max_base
            };
            let total_elems = limit * vocab;
            for r in (0..limit).step_by(step) {
                let rows = (limit - r).min(step);
                let a_r = pred_hs.view(r * h, &[rows, h])?;
                let base = r * vocab;
                let y_low = dsc.pred_logits.view(base, &[total_elems - base])?;
                let y_spec = dsc
                    .pred_logits
                    .view(base + spec_from, &[total_elems - base - spec_from])?;
                crate::kernels::qwen_gguf::gemv_sets(
                    ctx,
                    pass,
                    &a_r,
                    &[(&low_w, &y_low), (&spec_w, &y_spec)],
                    rows,
                    h,
                    Some(vocab),
                )?;
            }
            (
                dsc.pred_logits.view(0, &[total_elems])?,
                crate::kernels::dflash2::TopkLayout::StridedNarrow {
                    low_end: low_rows,
                    high_start: spec_from,
                },
            )
        } else if use_q8_fast {
            let max_wide = crate::kernels::qwen_gguf::GEMV_MAX_ROWS_WIDE;
            let max_base = crate::kernels::qwen_gguf::GEMV_MAX_ROWS;
            let probe_m = limit.min(max_wide);
            let step = if probe_m > max_base
                && crate::kernels::qwen_gguf::gemv_supports_wide(
                    ctx,
                    GgmlType::Q8_0,
                    h,
                    vocab,
                    probe_m,
                ) {
                max_wide
            } else {
                max_base
            };
            for r in (0..limit).step_by(step) {
                let rows = (limit - r).min(step);
                let a_r = pred_hs.view(r * h, &[rows, h])?;
                let y_r = dsc.pred_logits.view(r * vocab, &[rows * vocab])?;
                crate::kernels::qwen_gguf::gemv_sets(
                    ctx,
                    pass,
                    &a_r,
                    &[(&self.output, &y_r)],
                    rows,
                    h,
                    None,
                )?;
            }
            (
                dsc.pred_logits.view(0, &[limit * vocab])?,
                crate::kernels::dflash2::TopkLayout::Full,
            )
        } else {
            let pred_f32 = sc.dflash2_pred_f32.view(0, &[limit * h])?;
            crate::kernels::dflash2::cast_bf16_to_f32(
                ctx,
                pass,
                &pred_hs,
                &pred_f32,
                limit * h,
            )?;
            pass.memory_barrier()?;
            if narrow && head.rows == vocab && head.mlx.is_none() {
                let low_rows = DRAFT_LOW_ROWS;
                let spec_from = DRAFT_SPECIAL_FROM;
                let spec_rows = vocab - spec_from;
                let low_w = QWeight {
                    t: head.t.view(0, &[low_rows * head.row_bytes])?,
                    ty: head.ty,
                    cols: head.cols,
                    rows: low_rows,
                    row_bytes: head.row_bytes,
                    layout: head.layout,
                    mlx: None,
                };
                let spec_w = QWeight {
                    t: head.t.view(
                        spec_from * head.row_bytes,
                        &[spec_rows * head.row_bytes],
                    )?,
                    ty: head.ty,
                    cols: head.cols,
                    rows: spec_rows,
                    row_bytes: head.row_bytes,
                    layout: head.layout,
                    mlx: None,
                };
                let low_out = dsc.pred_logits.view(0, &[limit * low_rows])?;
                let spec_out =
                    dsc.pred_logits.view(limit * low_rows, &[limit * spec_rows])?;
                gemv_sets_chunked(ctx, pass, &[(&low_w, &low_out)], &pred_f32, limit)?;
                gemv_sets_chunked(
                    ctx,
                    pass,
                    &[(&spec_w, &spec_out)],
                    &pred_f32,
                    limit,
                )?;
                (
                    dsc.pred_logits.view(0, &[limit * (low_rows + spec_rows)])?,
                    crate::kernels::dflash2::TopkLayout::CompactNarrow {
                        low_end: low_rows,
                        high_start: spec_from,
                    },
                )
            } else {
                let full = dsc.pred_logits.view(0, &[limit * vocab])?;
                gemv_sets_chunked(ctx, pass, &[(head, &full)], &pred_f32, limit)?;
                (full, crate::kernels::dflash2::TopkLayout::Full)
            }
        };

        let out_tokens = sc.mtp_io.view(1, &[limit])?;
        let out_probs = sc.mtp_prob.view(0, &[limit])?;
        df.encode_draft_block_tail(
            ctx,
            pass,
            dsc,
            &pred_hs,
            &pred_logits,
            topk_layout,
            &dsc.block_ids,
            limit,
            params,
            rng_step,
            &out_tokens,
            &out_probs,
            &sc.sampling.draft_dists,
            &sc.dflash2_dequant,
        )
    }

    /// One block on `sc.x`'s `m` rows at positions `pos0..`: norm (unless
    /// `normed`: `sc.xn` holds it), mixer, residual, norm, FFN with its
    /// residual, which with `next_norm` also writes `sc.xn` = the new rows
    /// normed by it (the next block's input norm).
    #[allow(clippy::too_many_arguments)]
    fn encode_block(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        l: &LayerW,
        state: BlockState<'_, '_>,
        m: usize,
        normed: bool,
        next_norm: Option<&Tensor>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        if !normed {
            self.rmsnorm(ctx, pass, &sc.x, &l.attn_norm, &sc.xn, m)?;
            pass.memory_barrier()?;
        }
        match (&l.mixer, state) {
            (Mixer::Gdn(w), BlockState::Sessions { rows, il }) => {
                self.gdn_sessions(ctx, pass, sc, w, rows, il)?;
            }
            (Mixer::Attn(w), BlockState::Sessions { rows, il }) => {
                self.attention_sessions(ctx, pass, sc, w, rows, il)?;
            }
            (
                Mixer::Gdn(w),
                BlockState::Sequence {
                    layer: LayerState::Gdn { conv, s, conv_alt, s_alt },
                    snap,
                    replay,
                    ..
                },
            ) => {
                let snap =
                    snap.map(|row| GdnSnapshot { row, conv: conv_alt, s: s_alt });
                self.gdn(
                    ctx,
                    pass,
                    sc,
                    replay.unwrap_or(&sc.gdn_input),
                    w,
                    &GdnState { conv, s },
                    snap.as_ref(),
                    m,
                )?;
            }
            (
                Mixer::Attn(w),
                BlockState::Sequence { layer: LayerState::Attn { k, v }, pos, .. },
            ) => {
                self.attention(ctx, pass, sc, w, k, v, pos, m)?;
            }
            _ => anyhow::bail!("a block's state does not match its kind"),
        }
        if self.fuse_norm() {
            k::residual_norm(
                ctx,
                pass,
                &sc.x,
                &sc.mix,
                None,
                &l.post_norm,
                &sc.xn,
                m,
                cfg.hidden,
                cfg.rms_eps,
            )?;
        } else {
            g::add(ctx, pass, &sc.x, &sc.mix, &sc.x, m * cfg.hidden)?;
            pass.memory_barrier()?;
            self.rmsnorm(ctx, pass, &sc.x, &l.post_norm, &sc.xn, m)?;
        }
        pass.memory_barrier()?;
        self.ffn(ctx, pass, sc, &l.ffn, m, next_norm)
    }

    /// Whether residual adds and the RMSNorm after them are one kernel
    /// (`k::residual_norm`).
    fn fuse_norm(&self) -> bool {
        self.cfg.hidden == 2048
            || (matches!(self.cfg.hidden, 2560 | 5120) && !self.cfg.is_moe())
    }

    /// `out = rmsnorm(x) * w` over `m` rows of the hidden width.
    fn rmsnorm(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        x: &Tensor,
        w: &Tensor,
        out: &Tensor,
        m: usize,
    ) -> Result<()> {
        k::rmsnorm(ctx, pass, x, w, out, m, self.cfg.hidden, self.cfg.rms_eps)
    }

    /// Projects one normed MTP hidden row (`[hidden]`) through the draft LM
    /// head, taking the narrow 98.6k-row view when `!wide && self.draft_narrow`
    /// (2.52x less DRAM bandwidth with zero extra weight memory) and falling
    /// back to the full vocabulary otherwise.
    fn draft_head_logits(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        hn: &Tensor,
        wide: bool,
    ) -> Result<Tensor> {
        let head = self.draft_head.as_ref().unwrap_or(&self.output);
        if !wide && self.draft_narrow && head.rows == QWEN38_VOCAB && head.mlx.is_none()
        {
            let low_bytes = DRAFT_LOW_ROWS * head.row_bytes;
            let spec_rows = QWEN38_VOCAB - DRAFT_SPECIAL_FROM;
            let spec_off = DRAFT_SPECIAL_FROM * head.row_bytes;
            let low = QWeight {
                t: head.t.view(0, &[low_bytes])?,
                ty: head.ty,
                cols: head.cols,
                rows: DRAFT_LOW_ROWS,
                row_bytes: head.row_bytes,
                layout: head.layout,
                mlx: None,
            };
            let special = QWeight {
                t: head.t.view(spec_off, &[spec_rows * head.row_bytes])?,
                ty: head.ty,
                cols: head.cols,
                rows: spec_rows,
                row_bytes: head.row_bytes,
                layout: head.layout,
                mlx: None,
            };
            let low_out = sc.narrow_logits.view(0, &[DRAFT_LOW_ROWS])?;
            let spec_out = sc.narrow_logits.view(DRAFT_SPECIAL_FROM, &[spec_rows])?;
            if k::gemv_q8_0_k4096_takes(head) {
                k::gemv_q8_0_k4096(ctx, pass, &low, hn, &low_out, 1)?;
                k::gemv_q8_0_k4096(ctx, pass, &special, hn, &spec_out, 1)?;
            } else {
                self.proj(
                    ctx,
                    pass,
                    &[(&low, &low_out), (&special, &spec_out)],
                    hn,
                    None,
                    1,
                    sc,
                )?;
            }
            pass.memory_barrier()?;
            return Ok(sc.narrow_logits.clone());
        }
        let out = sc.logits.view(0, &[self.cfg.vocab])?;
        self.proj(ctx, pass, &[(head, &out)], hn, None, 1, sc)?;
        pass.memory_barrier()?;
        Ok(out)
    }

    /// Embed each token and combine it with its preceding trunk hidden.
    #[allow(clippy::too_many_arguments)]
    fn mtp_input(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        w: &MtpW,
        tokens: &Tensor,
        hin: &Tensor,
        m: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        k::embed(ctx, pass, &self.embed, tokens, &sc.xn, m)?;
        pass.memory_barrier()?;
        k::mtp_cat(
            ctx,
            pass,
            &sc.xn,
            hin,
            &w.enorm,
            &w.hnorm,
            &sc.cat,
            m,
            cfg.hidden,
            cfg.rms_eps,
        )?;
        pass.memory_barrier()?;
        let xb = self.bf16_input(ctx, pass, sc, &sc.cat, 2 * cfg.hidden, m)?;
        self.proj(ctx, pass, &[(&w.eh_proj, &sc.x)], &sc.cat, xb, m, sc)?;
        pass.memory_barrier()
    }

    /// The MTP prefix needs just the K/V projections. Each run starts with
    /// the session's pending hidden and pairs its draft tokens with the
    /// preceding verifier rows. The accepted length later selects the next
    /// pending hidden for runs that can roll back.
    pub(super) fn encode_mtp_sessions(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        rows: &Layout<'_, Qwen36State>,
        sc: &Scratch,
        ids: &Tensor,
        w: &MtpW,
    ) -> Result<()> {
        use crate::kernels::elementwise::copy_words;

        let Mixer::Attn(attn) = &w.layer.mixer else {
            anyhow::bail!("MTP requires an attention block")
        };
        let m = rows.len();
        let cfg = &self.cfg;
        let h = cfg.hidden;
        let kv = cfg.kv_width();
        // The embedding barrier in mtp_input also orders these copies.
        for run in rows.runs() {
            let mtp = run.state.mtp.as_ref().context("missing MTP state")?;
            let start = run.offset * h;
            copy_words(ctx, pass, &mtp.pending_h, &sc.hbuf.view(start, &[h])?)?;
            if run.len > 1 {
                let width = (run.len - 1) * h;
                copy_words(
                    ctx,
                    pass,
                    &sc.hidden_norm.view(start, &[width])?,
                    &sc.hbuf.view(start + h, &[width])?,
                )?;
            }
        }
        self.mtp_input(ctx, pass, sc, w, ids, &sc.hbuf, m)?;
        self.rmsnorm(ctx, pass, &sc.x, &w.layer.attn_norm, &sc.xn, m)?;
        pass.memory_barrier()?;
        self.attention_prepare_sessions(ctx, pass, sc, attn, rows, false)?;
        for run in rows.runs() {
            let pos = run.state.pos;
            let mtp = run.state.mtp.as_ref().context("missing MTP state")?;
            // A speculative turn can already have written the pending
            // token's pair while proposing. Its older pending_h cannot
            // reconstruct that pair, so leave the valid row intact.
            let skip = usize::from(mtp.pos > pos);
            if skip < run.len {
                let shape = [run.len - skip, cfg.n_head_kv, cfg.head_dim];
                let view = |t: &Tensor| t.view((run.offset + skip) * kv, &shape);
                attn::scatter_kv(ctx, pass, mtp.k.kv(), &view(&sc.kb)?, pos + skip)?;
                attn::scatter_kv(ctx, pass, mtp.v.kv(), &view(&sc.vb)?, pos + skip)?;
            }
            if run.len == 1 {
                // A queued decode successor consumes this before host readback.
                let hidden = sc.hidden_norm.view(run.offset * h, &[h])?;
                copy_words(ctx, pass, &hidden, &mtp.pending_h)?;
            }
        }
        Ok(())
    }

    /// Runs the MTP block over `m` pairs without running the LM head: writes
    /// K/V cache rows `pos0..pos0 + m` and, when `keep > 0`, norms the trailing
    /// `keep` hidden rows into `hn_out[0..keep * hidden]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_mtp_hidden_into(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        st: &Qwen36State,
        sc: &Scratch,
        tokens: &Tensor,
        hin: &Tensor,
        pos0: usize,
        m: usize,
        keep: usize,
        hn_out: &Tensor,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let w =
            self.mtp.as_ref().ok_or_else(|| anyhow::anyhow!("no MTP head loaded"))?;
        ensure!(keep <= m.min(sc.verify_rows), "{keep} hiddens of {m} MTP pairs");
        let ms = st.mtp.as_ref().ok_or_else(|| anyhow::anyhow!("no MTP state"))?;
        ensure!((1..=sc.max_rows).contains(&m), "MTP over {m} pairs");
        ensure!(pos0 + m <= st.capacity, "MTP rows past the state's capacity");
        self.mtp_input(ctx, pass, sc, w, tokens, hin, m)?;
        let ls = LayerState::Attn { k: ms.k.clone(), v: ms.v.clone() };
        self.encode_block(
            ctx,
            pass,
            sc,
            &w.layer,
            BlockState::Sequence { layer: &ls, pos: pos0, snap: None, replay: None },
            m,
            false,
            None,
        )?;
        if keep == 0 {
            return Ok(());
        }
        let h = cfg.hidden;
        let x = sc.x.view((m - keep) * h, &[keep * h])?;
        let dst = hn_out.view(0, &[keep * h])?;
        self.rmsnorm(ctx, pass, &x, &w.head_norm, &dst, keep)?;
        pass.memory_barrier()
    }

    /// Chains `limit` MTP proposals inside a single command buffer, starting
    /// from the already-computed normed MTP hidden row `sc.mtp_hn[row0]`.
    /// Writes token IDs to `sc.mtp_io[1..=limit]`, raw top probabilities to
    /// `sc.mtp_prob[0..limit]`, and kept draft distributions to
    /// `sc.sampling.draft_dists[0..limit]` for exact Leviathan-Chen verification.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_mtp_chain(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        st: &Qwen36State,
        sc: &Scratch,
        row0: usize,
        next_pos: usize,
        limit: usize,
        wide: bool,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<()> {
        if limit == 0 {
            return Ok(());
        }
        let max_chain = MTP_MAX_DRAFTS.min(sc.verify_rows.saturating_sub(1));
        ensure!(limit <= max_chain, "MTP chain of {limit} exceeds {max_chain}");
        let h = self.cfg.hidden;
        let head_params = draft_params(params);
        for i in 0..limit {
            let hn = if i == 0 {
                sc.mtp_hn.view(row0 * h, &[h])?
            } else {
                sc.mtp_hn_step.clone()
            };
            let logits = self.draft_head_logits(ctx, pass, sc, &hn, wide)?;
            let out = sc.mtp_io.view(1 + i, &[1])?;
            let prob = sc.mtp_prob.view(i, &[1])?;
            let dist = sc.sampling.draft_dists.slot(i)?;
            sample_draft_prob_f32(
                ctx,
                pass,
                &logits,
                sc.sampler(),
                &head_params,
                draft_step(step0 + i),
                &out,
                &dist,
                &prob,
                &sc.draft_argmax_sums,
            )?;
            pass.memory_barrier()?;
            if i + 1 < limit {
                self.encode_mtp_hidden_into(
                    ctx,
                    pass,
                    st,
                    sc,
                    &out,
                    &hn,
                    next_pos + i,
                    1,
                    1,
                    &sc.mtp_hn_step,
                )?;
            }
        }
        Ok(())
    }

    /// The MTP head over `m` pairs (llama.cpp's `graph_mtp`): pair `r` is
    /// token `tokens[r]` with the trunk's normed hidden row `hin[r]` (the row
    /// before the token's position), written to the head's cache row
    /// `pos0 + r`. The last `drafts` pairs' greedy next tokens go to
    /// `sc.mtp_io[1..=drafts]` and their probabilities to `sc.mtp_prob`.
    /// Uses `sc.x` as its residual stream (after the trunk's head has read
    /// it).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_mtp(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        st: &Qwen36State,
        sc: &Scratch,
        tokens: &Tensor,
        hin: &Tensor,
        pos0: usize,
        m: usize,
        drafts: usize,
    ) -> Result<()> {
        self.encode_mtp_hidden_into(
            ctx, pass, st, sc, tokens, hin, pos0, m, drafts, &sc.mtp_hn,
        )?;
        if drafts == 0 {
            return Ok(());
        }
        let cfg = &self.cfg;
        let head = self.draft_head.as_ref().unwrap_or(&self.output);
        let hn = sc.mtp_hn.view(0, &[drafts * cfg.hidden])?;
        self.proj(ctx, pass, &[(head, &sc.logits)], &hn, None, drafts, sc)?;
        pass.memory_barrier()?;
        for j in 0..drafts {
            let logits = sc.logits.view(j * cfg.vocab, &[cfg.vocab])?;
            let out = sc.mtp_io.view(1 + j, &[1])?;
            let prob = sc.mtp_prob.view(j, &[1])?;
            g::top_prob(ctx, pass, &logits, &prob, cfg.vocab)?;
            crate::kernels::sample::sample_f32(
                ctx,
                pass,
                &logits,
                sc.sampler(),
                &SamplingParams::greedy(),
                0,
                &out,
            )?;
            pass.memory_barrier()?;
        }
        Ok(())
    }

    /// For a prompt run with the MTP head: the run's rows normed into
    /// `sc.hbuf` rows `1..=m` (row 0, the session's pending row, staged by
    /// the caller), then the head over the run's pairs at `pos0..`.
    pub(crate) fn encode_mtp_prompt(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        st: &Qwen36State,
        sc: &Scratch,
        pos0: usize,
        m: usize,
    ) -> Result<()> {
        let h = self.cfg.hidden;
        let rows = sc.hbuf.view(h, &[m * h])?;
        self.rmsnorm(ctx, pass, &sc.x, &self.output_norm, &rows, m)?;
        pass.memory_barrier()?;
        let hin = sc.hbuf.view(0, &[m * h])?;
        self.encode_mtp(ctx, pass, st, sc, &sc.tokens, &hin, pos0, m, 0)
    }

    /// Copies hidden row `row` of `src` (`[rows][hidden]`) into `dst`
    /// through host memory (GPU idle on both).
    pub(crate) fn copy_row(
        &self,
        src: &Tensor,
        row: usize,
        dst: &Tensor,
    ) -> Result<()> {
        let h = self.cfg.hidden;
        let v = src.view(row * h, &[h])?;
        dst.write_bytes(v.contents())
    }

    pub(crate) fn hbuf(sc: &Scratch) -> &Tensor {
        &sc.hbuf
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
        if logits == Logits::None {
            return Ok(());
        }
        let (first, rows) = if logits == Logits::All { (0, m) } else { (m - 1, 1) };
        let x = sc.x.view(first * cfg.hidden, &[rows * cfg.hidden])?;
        self.rmsnorm(ctx, pass, &x, &self.output_norm, &sc.hidden_norm, rows)?;
        pass.memory_barrier()?;
        self.proj(
            ctx,
            pass,
            &[(&self.output, &sc.logits)],
            &sc.hidden_norm,
            None,
            rows,
            sc,
        )?;
        pass.memory_barrier()
    }

    /// Projections of `x`'s `m` rows: bit-exact GEMVs (chunked into disjoint
    /// slices up to each kernel's row ceiling) for decode and verify runs
    /// (`m <= verify_rows`), a GEMM each for a prompt run (over `xb`, `x` as
    /// bfloat, where the GEMM takes it).
    #[allow(clippy::too_many_arguments)]
    fn proj(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        xb: Option<&Tensor>,
        m: usize,
        sc: &Scratch,
    ) -> Result<()> {
        ensure!(!sets.is_empty(), "projection of 0 sets");
        let verify_rows = sc.gemv_limit();
        if m <= verify_rows {
            // The K-split Q8_0/F32 GEMVs only cover 1..=4 rows; for m > 4 over
            // weight types with 8-row single-read GEMV kernels, fall through to
            // `gemv_sets_chunked` so m = 5..8 reads weights once and m = 9..16
            // reads them twice instead of four times.
            if sets.len() == 1
                && k::gemv_q8_0_k4096_takes(sets[0].0)
                && (sc.packed_verify || use_narrow_gemv(m, sets[0].0.ty))
            {
                return gemv_chunks(sets, x, m, MAX_ROWS, |group, xv, _, rows| {
                    let (w, y) = group[0];
                    k::gemv_q8_0_k4096(ctx, pass, w, xv, y, rows)
                });
            }
            if sets.iter().all(|(w, _)| k::gemv_k2048_takes(w))
                && (sc.packed_verify
                    || sets.iter().any(|(w, _)| use_narrow_gemv(m, w.ty)))
            {
                return gemv_chunks(sets, x, m, MAX_ROWS, |group, xv, _, rows| {
                    k::gemv_k2048(ctx, pass, group, xv, rows)
                });
            }
        }
        ProjectionRows { len: m, gemv_limit: verify_rows }.project(
            ctx,
            pass,
            sets,
            x,
            xb,
            g::GemvMode::Standard,
        )
    }

    /// For a prompt run on matrix units: `x`'s `m` rows of `width` rounded
    /// to bfloat into `sc.xbf` (the GEMMs round their input to bfloat
    /// anyway). Without matrix units the f32 GEMM reads `x` itself.
    fn bf16_input<'s>(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &'s Scratch,
        x: &Tensor,
        width: usize,
        m: usize,
    ) -> Result<Option<&'s Tensor>> {
        ProjectionRows { len: m, gemv_limit: sc.gemv_limit() }
            .prepare(ctx, pass, x, width, &sc.xbf)
    }

    fn gdn_project<'w>(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        input: &GdnInputs,
        w: &'w GdnW,
        m: usize,
    ) -> Result<GdnParams<'w>> {
        let cfg = &self.cfg;
        let xb = self.bf16_input(ctx, pass, sc, &sc.xn, cfg.hidden, m)?;
        self.proj(
            ctx,
            pass,
            &[
                (&w.qkv, &input.qkv),
                (&w.gate, &input.z),
                (&w.alpha, &input.ga),
                (&w.beta, &input.gb),
            ],
            &sc.xn,
            xb,
            m,
            sc,
        )?;
        pass.memory_barrier()?;
        Ok(GdnParams {
            conv_w: &w.conv,
            ssm_a: &w.ssm_a,
            dt_bias: &w.dt_bias,
            norm: &w.norm,
        })
    }

    /// Project the whole batch together. All reads of the old conv windows
    /// finish in one level, then the independent updates overlap the output
    /// projection, just as for a single decoding session.
    fn gdn_sessions(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        w: &GdnW,
        rows: &Layout<'_, Qwen36State>,
        il: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let m = rows.len();
        // A partial acceptance beyond the pending row needs the accepted
        // draft inputs again. Single drafts can always just swap the snapshot.
        let input = match rows {
            Layout::Blocks(b) if b.iter().any(|block| block.drafts.len() > 1) => {
                sc.replay[il].as_ref().context("missing GDN verify inputs")?
            }
            _ => &sc.gdn_input,
        };
        let p = self.gdn_project(ctx, pass, sc, input, w, m)?;
        fn state(
            st: &Qwen36State,
            il: usize,
            len: usize,
        ) -> Result<(GdnState<'_>, Option<GdnSnapshot<'_>>)> {
            let LayerState::Gdn { conv, s, conv_alt, s_alt } = &st.layers[il] else {
                anyhow::bail!("GDN layer {il} has attention state")
            };
            let snap =
                (len > 1).then_some(GdnSnapshot { row: 0, conv: conv_alt, s: s_alt });
            Ok((GdnState { conv, s }, snap))
        }
        for run in rows.runs() {
            let (st, snap) = state(run.state, il, run.len)?;
            k::gdn_step(
                ctx,
                pass,
                &p,
                &st,
                snap.as_ref(),
                &*run.packed(&input.qkv, cfg.gdn_qkv())?,
                &*run.packed(&input.ga, cfg.gdn_v_heads)?,
                &*run.packed(&input.gb, cfg.gdn_v_heads)?,
                &*run.packed(&input.z, cfg.gdn_inner())?,
                &*run.packed(&sc.y, cfg.gdn_inner())?,
                run.len,
                cfg.gdn_k_heads,
                cfg.rms_eps,
            )?;
        }
        pass.memory_barrier()?;
        for run in rows.runs() {
            let (st, snap) = state(run.state, il, run.len)?;
            k::gdn_conv_window(
                ctx,
                pass,
                &p,
                &st,
                snap.as_ref(),
                &*run.packed(&input.qkv, cfg.gdn_qkv())?,
                run.len,
            )?;
        }
        self.proj(ctx, pass, &[(&w.out, &sc.mix)], &sc.y, None, m, sc)?;
        pass.memory_barrier()
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        input: &GdnInputs,
        w: &GdnW,
        st: &GdnState<'_>,
        snap: Option<&GdnSnapshot<'_>>,
        m: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let p = self.gdn_project(ctx, pass, sc, input, w, m)?;
        // Decode and verify rows: the conv, the delta rule and the gated
        // norm in one level (a threadgroup a value head).
        if m <= MAX_ROWS {
            k::gdn_step(
                ctx,
                pass,
                &p,
                st,
                snap,
                &input.qkv,
                &input.ga,
                &input.gb,
                &input.z,
                &sc.y,
                m,
                cfg.gdn_k_heads,
                cfg.rms_eps,
            )?;
        } else {
            let chunk = sc.gchunk.as_ref().map(|[qkv, w, u, p, g]| k::GdnChunk {
                qkv,
                w,
                u,
                p,
                g,
            });
            k::gdn(
                ctx,
                pass,
                &p,
                st,
                snap,
                chunk.as_ref(),
                &input.qkv,
                &input.ga,
                &input.gb,
                &input.z,
                &sc.c,
                &sc.o,
                &sc.y,
                m,
                cfg.gdn_k_heads,
                cfg.rms_eps,
            )?;
        }
        pass.memory_barrier()?;
        if m <= MAX_ROWS {
            // The step only read the conv window; it moves beside the output
            // projection, which does not read it.
            k::gdn_conv_window(ctx, pass, &p, st, snap, &input.qkv, m)?;
        }
        let xb = self.bf16_input(ctx, pass, sc, &sc.y, cfg.gdn_inner(), m)?;
        self.proj(ctx, pass, &[(&w.out, &sc.mix)], &sc.y, xb, m, sc)?;
        pass.memory_barrier()
    }

    /// Replay the accepted drafts after restoring this run's pending row.
    /// Its projected inputs start at `offset` in each layer's packed scratch.
    /// Replays `rows` verified tokens (`offset + 1 .. offset + 1 + rows`) into
    /// each GDN layer's state and conv window.
    ///
    /// On Linux Vulkan, `sc.replay_ptrs` is a single shared scratch table
    /// written on the host at encode time, so callers must let each replay pass
    /// complete before encoding another replay for a different session state
    /// (both callers in `engine.rs` commit and wait on their replay pass).
    pub(super) fn encode_replay_gdn(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        st: &Qwen36State,
        sc: &Scratch,
        offset: usize,
        rows: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        if rows == 0 {
            return Ok(());
        }
        #[cfg(target_os = "linux")]
        if rows <= k::gdn_replay_batched_max_rows(ctx) {
            let row_offset = offset + 1;
            let qkv_w = cfg.gdn_qkv();
            let v_heads = cfg.gdn_v_heads;
            let s_len = v_heads * k::GDN_DIM * k::GDN_DIM;
            let need_rows = row_offset + rows;
            let mut addrs =
                Vec::with_capacity(self.layers.len() * k::GDN_REPLAY_PTRS_PER_LAYER);
            let mut gdn_layers = 0usize;
            for ((layer, state), input) in
                self.layers.iter().zip(&st.layers).zip(&sc.replay)
            {
                let (Mixer::Gdn(w), LayerState::Gdn { conv, s, .. }) =
                    (&layer.mixer, state)
                else {
                    continue;
                };
                let input = input
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("missing GDN verify inputs"))?;
                ensure!(
                    input.qkv.numel() >= need_rows * qkv_w
                        && input.ga.numel() >= need_rows * v_heads
                        && input.gb.numel() >= need_rows * v_heads,
                    "GDN replay inputs too small for offset {offset} + {rows} rows"
                );
                ensure!(
                    conv.numel() == 3 * qkv_w
                        && s.numel() == s_len
                        && w.conv.numel() == 4 * qkv_w,
                    "GDN replay state/weight shape mismatch"
                );
                let addr = |t: &Tensor| {
                    let (b, o) = t.binding();
                    b.address() + o as u64
                };
                addrs.extend_from_slice(&[
                    addr(&input.qkv),
                    addr(&w.conv),
                    addr(conv),
                    addr(&input.ga),
                    addr(&input.gb),
                    addr(&w.ssm_a),
                    addr(&w.dt_bias),
                    addr(s),
                ]);
                gdn_layers += 1;
            }
            let ptr_words = gdn_layers * k::GDN_REPLAY_PTRS_PER_LAYER * 2;
            if gdn_layers > 0 && sc.replay_ptrs.numel() >= ptr_words {
                let ptrs_view = sc.replay_ptrs.view(0, &[ptr_words])?;
                {
                    let mut cache =
                        sc.replay_ptrs_cache.lock().unwrap_or_else(|e| e.into_inner());
                    if *cache != addrs {
                        ptrs_view.write_bytes(bytemuck::cast_slice(&addrs))?;
                        cache.clear();
                        cache.extend_from_slice(&addrs);
                    }
                }
                k::gdn_replay_batched(
                    ctx,
                    pass,
                    &ptrs_view,
                    gdn_layers,
                    cfg.gdn_k_heads,
                    v_heads,
                    rows,
                    row_offset,
                    cfg.rms_eps,
                )?;
                pass.memory_barrier()?;
                k::gdn_conv_window_batched(
                    ctx,
                    pass,
                    &ptrs_view,
                    gdn_layers,
                    cfg.gdn_k_heads,
                    v_heads,
                    rows,
                    row_offset,
                )?;
                return Ok(());
            }
        }
        for ((layer, state), input) in
            self.layers.iter().zip(&st.layers).zip(&sc.replay)
        {
            let (Mixer::Gdn(w), LayerState::Gdn { conv, s, .. }) =
                (&layer.mixer, state)
            else {
                continue;
            };
            let input = input
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing GDN verify inputs"))?;
            let after_first =
                |t: &Tensor, width| t.view((offset + 1) * width, &[rows * width]);
            let qkv = after_first(&input.qkv, cfg.gdn_qkv())?;
            let ga = after_first(&input.ga, cfg.gdn_v_heads)?;
            let gb = after_first(&input.gb, cfg.gdn_v_heads)?;
            let z = after_first(&input.z, cfg.gdn_inner())?;
            let p = GdnParams {
                conv_w: &w.conv,
                ssm_a: &w.ssm_a,
                dt_bias: &w.dt_bias,
                norm: &w.norm,
            };
            let state = GdnState { conv, s };
            if rows <= MAX_ROWS {
                k::gdn_step(
                    ctx,
                    pass,
                    &p,
                    &state,
                    None,
                    &qkv,
                    &ga,
                    &gb,
                    &z,
                    &sc.y,
                    rows,
                    cfg.gdn_k_heads,
                    cfg.rms_eps,
                )?;
                pass.memory_barrier()?;
                k::gdn_conv_window(ctx, pass, &p, &state, None, &qkv, rows)?;
            } else {
                // Wide replay (`rows > 4`): `k::gdn` without `chunk` runs the
                // bit-identical token-serial conv + scan + output path and
                // updates the conv window in place.
                k::gdn(
                    ctx,
                    pass,
                    &p,
                    &state,
                    None,
                    None,
                    &qkv,
                    &ga,
                    &gb,
                    &z,
                    &sc.c,
                    &sc.o,
                    &sc.y,
                    rows,
                    cfg.gdn_k_heads,
                    cfg.rms_eps,
                )?;
                pass.memory_barrier()?;
            }
        }
        Ok(())
    }

    fn attention_project(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        w: &AttnW,
        m: usize,
        queries: bool,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let xb = self.bf16_input(ctx, pass, sc, &sc.xn, cfg.hidden, m)?;
        if queries {
            self.proj(ctx, pass, &[(&w.q, &sc.qg)], &sc.xn, xb, m, sc)?;
        }
        self.proj(ctx, pass, &[(&w.k, &sc.ak), (&w.v, &sc.av)], &sc.xn, xb, m, sc)?;
        pass.memory_barrier()
    }

    /// The MTP cache update uses the same packed projections and per-row
    /// rotary positions as trunk attention. Zero query heads makes the
    /// preparation kernel process only keys and values.
    fn attention_prepare_sessions(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        w: &AttnW,
        rows: &Layout<'_, Qwen36State>,
        queries: bool,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let m = rows.len();
        let (nq, nkv, d) = (cfg.n_head, cfg.n_head_kv, cfg.head_dim);
        let (q, kv) = (nq * d, nkv * d);
        self.attention_project(ctx, pass, sc, w, m, queries)?;
        for run in rows.runs() {
            k::attn_prep(
                ctx,
                pass,
                &*run.packed(&sc.qg, 2 * q)?,
                &*run.packed(&sc.ak, kv)?,
                &*run.packed(&sc.av, kv)?,
                &w.q_norm,
                &w.k_norm,
                &*run.packed(&sc.qb, q)?,
                &*run.packed(&sc.kb, kv)?,
                &*run.packed(&sc.vb, kv)?,
                run.len,
                if queries { nq } else { 0 },
                nkv,
                run.state.pos,
                cfg.rope_dim,
                cfg.rope_theta,
                cfg.rms_eps,
            )?;
        }
        pass.memory_barrier()
    }

    fn attention_sessions(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        w: &AttnW,
        rows: &Layout<'_, Qwen36State>,
        il: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let m = rows.len();
        let (nq, nkv, d) = (cfg.n_head, cfg.n_head_kv, cfg.head_dim);
        let kv = nkv * d;
        self.attention_prepare_sessions(ctx, pass, sc, w, rows, true)?;
        let cache = |r: usize| -> Result<_> {
            let (state, within) = rows.state_and_offset_at(r);
            let LayerState::Attn { k, v } = &state.layers[il] else {
                anyhow::bail!("attention row {r} has GDN state")
            };
            Ok((k.kv(), v.kv(), state.pos + within + 1))
        };
        for run in rows.runs() {
            let (k, v, _) = cache(run.offset)?;
            let view = |t: &Tensor| t.view(run.offset * kv, &[run.len, nkv, d]);
            attn::scatter_kv(ctx, pass, k, &view(&sc.kb)?, run.state.pos)?;
            attn::scatter_kv(ctx, pass, v, &view(&sc.vb)?, run.state.pos)?;
        }
        pass.memory_barrier()?;
        attn::sdpa_decode_split64_gated_rows(
            ctx,
            pass,
            &sc.qb.view(0, &[m, nq, d])?,
            cache,
            &sc.qg,
            &sc.y,
            &sc.attn,
            m,
            1.0 / (d as f32).sqrt(),
            (&sc.split_partials, &sc.split_stats),
        )?;
        pass.memory_barrier()?;
        self.proj(ctx, pass, &[(&w.o, &sc.mix)], &sc.y, None, m, sc)?;
        pass.memory_barrier()
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        w: &AttnW,
        kc: &KvCache,
        vc: &KvCache,
        pos0: usize,
        m: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let (nq, nkv, d) = (cfg.n_head, cfg.n_head_kv, cfg.head_dim);
        self.attention_project(ctx, pass, sc, w, m, true)?;
        k::attn_prep(
            ctx,
            pass,
            &sc.qg,
            &sc.ak,
            &sc.av,
            &w.q_norm,
            &w.k_norm,
            &sc.qb,
            &sc.kb,
            &sc.vb,
            m,
            nq,
            nkv,
            pos0,
            cfg.rope_dim,
            cfg.rope_theta,
            cfg.rms_eps,
        )?;
        pass.memory_barrier()?;
        let kb = sc.kb.view(0, &[m, nkv, d])?;
        let vb = sc.vb.view(0, &[m, nkv, d])?;
        attn::scatter_kv(ctx, pass, kc, &kb, pos0)?;
        attn::scatter_kv(ctx, pass, vc, &vb, pos0)?;
        pass.memory_barrier()?;
        let scale = 1.0 / (d as f32).sqrt();
        let q = sc.qb.view(0, &[m, nq, d])?;
        let out = sc.attn.view(0, &[m, nq, d])?;
        if m <= sc.verify_rows {
            // Decode and verify rows through the decode kernel (batched
            // concurrently behind one barrier when scratch permits; bit-exact
            // with per-row decode so speculation matches plain greedy).
            attn::sdpa_decode_split64_gated_batch(
                ctx,
                pass,
                &q,
                kc,
                vc,
                &sc.qg,
                &sc.y,
                &out,
                pos0,
                m,
                scale,
                (&sc.split_partials, &sc.split_stats),
            )?;
        } else {
            ensure!(
                self.kv_format == KvFormat::Bf16,
                "prompt attention reads bf16 caches"
            );
            attn::sdpa_prefill(
                ctx, pass, &q, &kc.values, &vc.values, &out, pos0, scale,
            )?;
            pass.memory_barrier()?;
            k::attn_gate(ctx, pass, &sc.attn, &sc.qg, &sc.y, m, nq)?;
        }
        pass.memory_barrier()?;
        let xb = self.bf16_input(ctx, pass, sc, &sc.y, nq * d, m)?;
        self.proj(ctx, pass, &[(&w.o, &sc.mix)], &sc.y, xb, m, sc)?;
        pass.memory_barrier()
    }

    fn ffn(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        f: &FfnW,
        m: usize,
        next_norm: Option<&Tensor>,
    ) -> Result<()> {
        match f {
            FfnW::Moe(f) => self.moe(ctx, pass, sc, f, m, next_norm),
            FfnW::Dense { gate, up, down } => {
                self.dense_ffn(ctx, pass, sc, [gate, up, down], m, next_norm)
            }
        }
    }

    /// The dense MLP (`qwen35`): gate and up (fused when compatible), SwiGLU, down,
    /// the residual (with `next_norm`, also the next block's input norm).
    /// The shared expert's path of [`Self::moe`] without its gate.
    #[allow(clippy::too_many_arguments)]
    fn dense_ffn(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        [gate, up, down]: [&QWeight; 3],
        m: usize,
        next_norm: Option<&Tensor>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let ff = cfg.ff_dense;
        let xb = self.bf16_input(ctx, pass, sc, &sc.xn, cfg.hidden, m)?;
        self.proj(ctx, pass, &[(gate, &sc.sfg), (up, &sc.sfu)], &sc.xn, xb, m, sc)?;
        pass.memory_barrier()?;
        g::swiglu(ctx, pass, &sc.sfg, &sc.sfu, &sc.sfm, m * ff, 0.0)?;
        pass.memory_barrier()?;
        let xb = self.bf16_input(ctx, pass, sc, &sc.sfm, ff, m)?;
        self.proj(ctx, pass, &[(down, &sc.sout)], &sc.sfm, xb, m, sc)?;
        pass.memory_barrier()?;
        match next_norm {
            Some(w) => k::residual_norm(
                ctx,
                pass,
                &sc.x,
                &sc.sout,
                None,
                w,
                &sc.xn,
                m,
                cfg.hidden,
                cfg.rms_eps,
            )?,
            None => g::add(ctx, pass, &sc.x, &sc.sout, &sc.x, m * cfg.hidden)?,
        }
        pass.memory_barrier()
    }

    /// Runs the GPU slice (`i_ane..ff`) of a channel-split dense SwiGLU FFN,
    /// writing `y_gpu` into `sc.sout` concurrently with the ANE's `0..i_ane`
    /// evaluation. `ane_unpack_add_f16_to_f32` then accumulates `y_ane` in
    /// place.
    #[cfg(target_os = "linux")]
    fn dense_ffn_gpu_slice(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        gs: &GpuFfnSlice,
        m: usize,
    ) -> Result<()> {
        let i_gpu = gs.i_gpu;
        let sfg = sc.sfg.view(0, &[m * i_gpu])?;
        let sfu = sc.sfu.view(0, &[m * i_gpu])?;
        let sfm = sc.sfm.view(0, &[m * i_gpu])?;
        let xb = self.bf16_input(ctx, pass, sc, &sc.xn, self.cfg.hidden, m)?;
        self.proj(ctx, pass, &[(&gs.gate, &sfg), (&gs.up, &sfu)], &sc.xn, xb, m, sc)?;
        pass.memory_barrier()?;
        g::swiglu(ctx, pass, &sfg, &sfu, &sfm, m * i_gpu, 0.0)?;
        pass.memory_barrier()?;
        let xb = self.bf16_input(ctx, pass, sc, &sfm, i_gpu, m)?;
        self.proj(ctx, pass, &[(&gs.down, &sc.sout)], &sfm, xb, m, sc)?;
        pass.memory_barrier()
    }

    /// The MoE (`qwen35moe`): router, routed experts and the gated shared
    /// expert, the residual.
    fn moe(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        f: &MoeW,
        m: usize,
        next_norm: Option<&Tensor>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let used = cfg.n_expert_used;
        let moe_group = sc
            .moe_group
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("a MoE step without the MoE scratch"))?;
        let xb = self.bf16_input(ctx, pass, sc, &sc.xn, cfg.hidden, m)?;
        if m <= sc.gemv_limit() && f.router.mlx.is_none() && f.sh_gate_inp.mlx.is_none()
        {
            let sets = [(&f.router, &sc.rlogits), (&f.sh_gate_inp, &sc.shg)];
            gemv_sets_chunked(ctx, pass, &sets, &sc.xn, m)?;
        } else if f.router.mlx.is_some() || f.sh_gate_inp.mlx.is_some() {
            let sets = [(&f.router, &sc.rlogits), (&f.sh_gate_inp, &sc.shg)];
            ProjectionRows { len: m, gemv_limit: m }.project(
                ctx,
                pass,
                &sets,
                &sc.xn,
                None,
                g::GemvMode::Standard,
            )?;
        } else {
            k::router_logits(
                ctx,
                pass,
                &f.router,
                &f.sh_gate_inp,
                &sc.xn,
                &sc.rlogits,
                &sc.shg,
                m,
            )?;
        }
        self.proj(
            ctx,
            pass,
            &[(&f.sh_gate, &sc.sfg), (&f.sh_up, &sc.sfu)],
            &sc.xn,
            xb,
            m,
            sc,
        )?;
        pass.memory_barrier()?;
        if cfg.n_expert == 256 && used == 8 {
            k::router_sg(ctx, pass, &sc.rlogits, &sc.rsel, &sc.rw, m)?;
        } else {
            k::router(ctx, pass, &sc.rlogits, &sc.rsel, &sc.rw, m, cfg.n_expert, used)?;
        }
        g::swiglu(ctx, pass, &sc.sfg, &sc.sfu, &sc.sfm, m * cfg.ff_shared, 0.0)?;
        pass.memory_barrier()?;
        if m > sc.gemv_limit() && self.fused_experts() {
            // A prompt run: the gated shared expert, then the routed experts
            // grouped by expert on the matrix units add their sum to it.
            let xb = self.bf16_input(ctx, pass, sc, &sc.sfm, cfg.ff_shared, m)?;
            self.proj(ctx, pass, &[(&f.sh_down, &sc.sout)], &sc.sfm, xb, m, sc)?;
            pass.memory_barrier()?;
            k::shared_gate(ctx, pass, &sc.sout, &sc.shg, &sc.moe_out, m, cfg.hidden)?;
            pass.memory_barrier()?;
            // Q4_K and Q8_0 experts' gate, up and SwiGLU in one GEMM.
            g::moe_grouped_fused(
                ctx,
                pass,
                &f.gate,
                &f.up,
                &f.down,
                cfg.ff_expert,
                cfg.hidden,
                &sc.xn,
                &sc.rsel,
                &sc.rw,
                &sc.moe_out,
                moe_group,
                m,
                used,
                cfg.n_expert,
                0.0,
            )?;
            pass.memory_barrier()?;
            match next_norm {
                Some(w) => k::residual_norm(
                    ctx,
                    pass,
                    &sc.x,
                    &sc.moe_out,
                    None,
                    w,
                    &sc.xn,
                    m,
                    cfg.hidden,
                    cfg.rms_eps,
                )?,
                None => g::add(ctx, pass, &sc.x, &sc.moe_out, &sc.x, m * cfg.hidden)?,
            }
            return pass.memory_barrier();
        }
        k::moe_gate_up(
            ctx,
            pass,
            &f.gate,
            &f.up,
            cfg.ff_expert,
            &sc.xn,
            &sc.rsel,
            &sc.rw,
            &sc.moe_mid,
            m,
            used,
        )?;
        let xb = self.bf16_input(ctx, pass, sc, &sc.sfm, cfg.ff_shared, m)?;
        self.proj(ctx, pass, &[(&f.sh_down, &sc.sout)], &sc.sfm, xb, m, sc)?;
        pass.memory_barrier()?;
        k::moe_down(
            ctx,
            pass,
            &f.down,
            cfg.hidden,
            &sc.moe_mid,
            &sc.rsel,
            &sc.moe_out,
            m,
            used,
        )?;
        pass.memory_barrier()?;
        match next_norm {
            Some(w) => k::residual_norm(
                ctx,
                pass,
                &sc.x,
                &sc.moe_out,
                Some((&sc.sout, &sc.shg)),
                w,
                &sc.xn,
                m,
                cfg.hidden,
                cfg.rms_eps,
            )?,
            None => k::ffn_residual(
                ctx,
                pass,
                &sc.x,
                &sc.moe_out,
                &sc.sout,
                &sc.shg,
                m,
                cfg.hidden,
            )?,
        }
        pass.memory_barrier()
    }
}
