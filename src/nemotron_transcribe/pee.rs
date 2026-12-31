//! The Parallel Expert Encoder (PEE) of Nemotron 3.5 Transcribe and its CTC
//! timestamp head network, on the GPU, as NeMo-Speech.cpp runs them
//! (`src/speechlm/pee/pee_model.cpp`, `pee_rope_transformer.cpp`,
//! `ctc_timestamp.cpp`; docs/nemotron-transcribe.md).
//!
//! ```text
//! raw log-mel (T_mel x 128) and its per-utterance statistics
//!  -> windows of 4000 mel frames (40 s) with 400 frames (4 s) of context
//!  ASR expert : (mel - mean) inv_std -> stack 8 -> Linear 1024->1280 -> LN
//!               -> 32 pre-LN RoPE blocks (qk LayerNorm, exact GELU) -> LN
//!  speaker    : raw mel -> stack 8 -> Linear 1024->512 -> LN -> 31 blocks -> LN
//!               -> Linear 512->192 -> Conv1d k3 192->1536 -> 8 x 192 per frame
//!               -> ReLU, Linear, ReLU, Linear 192->8, sigmoid (10 ms) -> 80 ms
//!               (more than one window: the streaming Sortformer speaker cache
//!               and FIFO, compressed as `compress_cache`)
//!  fusion     : LN(asr) + sinusoid_kernel^T LN_8(step(p80 - 0.5))
//!  projection : Linear 1280->2688, one LLM embedding per 80 ms frame
//! CTC head    : ConvTranspose x2 (a Linear) -> LN -> 2 RoPE blocks (d_k 80,
//!               40 rotated) -> LN, h = x + 0.1 y, classifier over 23 863
//!               classes: per frame h, max and log-sum-exp
//! ```
//!
//! One [`RopeTransformer`] serves the three networks. NeMo-Speech.cpp's
//! CPU ggml uses F32 activations even for F16 weights (`ggml_vec_dot_f16_f32`).
//! ASR keeps these activations in F32; only attention keys and values are
//! explicitly cast to F16. The speaker and CTC paths round GEMM inputs to
//! F16. All three accumulate in F32. The CTC head's weights
//! are F32 in the file and converted to F16 at load (its emissions are then
//! rounded to bfloat16 anyway, as the reference does).
//!
//! Windows run one at a time at their exact length (the reference pads them
//! to 128-frame buckets and masks the padding, which is the same function).

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use half::f16;

use super::mel::{Mel, MelFrontend, NormStats, norm_stats};
use crate::gguf::{GgmlType, Gguf, Mapped, Value};
use crate::kernels::pee::{self as k, Act, Epilogue, GemmShape, LnOut};
use crate::metal::{ComputePass, MetalContext};
use crate::tensor::{DType, Tensor};

/// LayerNorm epsilon of every norm in the encoder (`nn.cpp`).
const LN_EPS: f32 = 1e-5;
/// RoPE base.
const ROPE_THETA: f32 = 10_000.0;

// Streaming Sortformer constants (`pee_model.cpp`: NeMo's PEE online-inference
// defaults and the checkpoint's sortformer_modules config).
const FIFO_LEN: usize = 40;
const CACHE_LEN: usize = 188;
const UPDATE_PERIOD: usize = 300;
const SIL_FRAMES_PER_SPK: usize = 1;
const PRED_SCORE_THRESHOLD: f32 = 0.25;
const SCORES_BOOST_LATEST: f32 = 0.05;
const STRONG_BOOST_RATE: f32 = 0.75;
const WEAK_BOOST_RATE: f32 = 1.5;
const MIN_POS_SCORES_RATE: f32 = 0.5;

// ---- configuration ----------------------------------------------------------

fn meta_u(g: &Gguf, key: &str, default: Option<usize>) -> Result<usize> {
    match (g.get(key).and_then(Value::as_u64), default) {
        (Some(v), _) => Ok(v as usize),
        (None, Some(d)) => Ok(d),
        (None, None) => bail!("encoder GGUF misses {key}"),
    }
}

fn meta_bool(g: &Gguf, key: &str, default: bool) -> bool {
    match g.get(key) {
        Some(Value::Bool(b)) => *b,
        Some(v) => v.as_u64().is_some_and(|v| v != 0),
        None => default,
    }
}

fn meta_f32(g: &Gguf, key: &str, default: f32) -> f32 {
    g.get(key).and_then(Value::as_f32).unwrap_or(default)
}

/// Whether the file declares a component (`general.architecture` or
/// `nemo_speech.components`, as `gguf_holds`).
fn holds(g: &Gguf, component: &str) -> bool {
    if g.get("general.architecture").and_then(Value::as_str) == Some(component) {
        return true;
    }
    matches!(g.get("nemo_speech.components"), Some(Value::Array(a))
        if a.iter().any(|v| v.as_str() == Some(component)))
}

/// One RoPE transformer's dimensions (`RopeTransformerConfig`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub ff_hidden: usize,
    pub rotary_dims: usize,
    pub qk_norm: bool,
}

impl Dims {
    pub fn d_k(&self) -> usize {
        self.d_model / self.n_heads
    }

    fn check(&self, what: &str) -> Result<()> {
        ensure!(
            self.n_heads > 0 && self.d_model.is_multiple_of(self.n_heads),
            "{what}: d_model {} not divisible by {} heads",
            self.d_model,
            self.n_heads
        );
        let dk = self.d_k();
        ensure!(
            self.rotary_dims >= 2
                && self.rotary_dims.is_multiple_of(2)
                && self.rotary_dims <= dk,
            "{what}: bad rotary_dims {}",
            self.rotary_dims
        );
        ensure!(
            dk.is_multiple_of(16) && dk <= 256 && self.d_model.is_multiple_of(16),
            "{what}: heads of {dk} (the GEMM walks K 16 at a time)"
        );
        ensure!(
            self.ff_hidden.is_multiple_of(16),
            "{what}: ff_hidden {}",
            self.ff_hidden
        );
        Ok(())
    }
}

/// An expert branch (`pee.asr`, `pee.diar`).
#[derive(Clone, Copy, Debug)]
pub struct BranchConfig {
    pub dims: Dims,
    pub feat_in: usize,
    pub subsampling: usize,
}

impl BranchConfig {
    fn from_gguf(g: &Gguf, p: &str) -> Result<Self> {
        let d_model = meta_u(g, &format!("{p}.d_model"), Some(512))?;
        let n_heads = meta_u(g, &format!("{p}.n_heads"), Some(8))?;
        let dims = Dims {
            d_model,
            n_heads,
            n_layers: meta_u(g, &format!("{p}.n_layers"), Some(17))?,
            ff_hidden: meta_u(g, &format!("{p}.ff_hidden"), Some(4 * d_model))?,
            rotary_dims: meta_u(
                g,
                &format!("{p}.rotary_dims"),
                Some(d_model / n_heads.max(1)),
            )?,
            qk_norm: meta_bool(g, &format!("{p}.qk_norm"), false),
        };
        dims.check(p)?;
        ensure!(
            !meta_bool(g, &format!("{p}.qkv_bias"), false),
            "{p}: QKV bias is not supported"
        );
        ensure!(
            meta_bool(g, &format!("{p}.pre_block_norm"), true),
            "{p}: needs pre_block_norm"
        );
        Ok(Self {
            dims,
            feat_in: meta_u(g, &format!("{p}.feat_in"), Some(128))?,
            subsampling: meta_u(g, &format!("{p}.subsampling_factor"), Some(8))?,
        })
    }

    /// FeatureStacking output frames of `t_mel` mel frames.
    pub fn out_frames(&self, t_mel: usize) -> usize {
        t_mel.div_ceil(self.subsampling)
    }
}

/// The encoder file's configuration (`PeeConfig`).
#[derive(Clone, Debug)]
pub struct PeeConfig {
    pub asr: BranchConfig,
    pub diar: BranchConfig,
    pub num_speakers: usize,
    pub tf_d_model: usize,
    pub upsample_factor: usize,
    pub speaker_activity_threshold: f32,
    pub asr_per_feature: bool,
    pub online_inference_length: usize,
    pub chunk_left_context: usize,
    pub chunk_right_context: usize,
    pub n_mels: usize,
    pub proj_dim: usize,
}

impl PeeConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        ensure!(holds(g, "pee"), "{} is not a pee GGUF", g.path.display());
        let asr = BranchConfig::from_gguf(g, "pee.asr")?;
        let diar = BranchConfig::from_gguf(g, "pee.diar")?;
        let cfg = Self {
            asr,
            diar,
            num_speakers: meta_u(g, "pee.diar.num_speakers", Some(8))?,
            tf_d_model: meta_u(g, "pee.diar.tf_d_model", Some(192))?,
            upsample_factor: meta_u(
                g,
                "pee.diar.upsample_factor",
                Some(diar.subsampling),
            )?,
            speaker_activity_threshold: meta_f32(
                g,
                "pee.fusion.speaker_activity_threshold",
                0.5,
            ),
            asr_per_feature: g
                .get("pee.asr.normalize_type")
                .and_then(Value::as_str)
                .is_none_or(|s| s == "per_feature"),
            online_inference_length: meta_u(
                g,
                "pee.online.inference_length",
                Some(500),
            )?,
            chunk_left_context: meta_u(g, "pee.online.chunk_left_context", Some(50))?,
            chunk_right_context: meta_u(g, "pee.online.chunk_right_context", Some(50))?,
            n_mels: meta_u(g, "pee.preprocessor.features", Some(128))?,
            proj_dim: meta_u(g, "pee.fusion.proj_dim", Some(0))?,
        };
        ensure!(
            cfg.proj_dim > 0,
            "encoder GGUF has no fusion.proj (pee.fusion.proj_dim)"
        );
        ensure!(
            asr.subsampling == diar.subsampling,
            "pee: asr/diar subsampling factors differ"
        );
        ensure!(
            cfg.upsample_factor == diar.subsampling,
            "pee: upsample_factor must equal the diar subsampling factor"
        );
        ensure!(
            asr.feat_in == cfg.n_mels && diar.feat_in == cfg.n_mels,
            "pee: experts read {} / {} bins of {}",
            asr.feat_in,
            diar.feat_in,
            cfg.n_mels
        );
        ensure!(
            cfg.tf_d_model.is_multiple_of(16),
            "pee: head width {}",
            cfg.tf_d_model
        );
        Ok(cfg)
    }

    /// The windows of `t_mel` mel frames (`plan_windows`).
    pub fn plan_windows(&self, t_mel: usize) -> Vec<Window> {
        plan_windows(
            t_mel,
            self.asr.subsampling,
            self.online_inference_length,
            self.chunk_left_context,
            self.chunk_right_context,
        )
    }
}

// ---- window planning --------------------------------------------------------

/// One encoder window (`PeeModel::Window`), in mel frames except `left_drop`
/// and `core` (output frames).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub enc_stt: usize,
    pub enc_end: usize,
    /// Output rows of context before the core.
    pub left_drop: usize,
    /// Output rows kept.
    pub core: usize,
    /// Mel frames of right context.
    pub right: usize,
}

impl Window {
    pub fn len(&self) -> usize {
        self.enc_end - self.enc_stt
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// `ParallelExpertEncoder._forward_online`'s geometry: one window up to
/// `online * sub` mel frames, else cores of that many with `lc * sub` /
/// `rc * sub` frames of context, each window keeping its output rows
/// `[left_drop, left_drop + core)`; the cores add up to `ceil(t_mel / sub)`.
pub fn plan_windows(
    t_mel: usize,
    sub: usize,
    online: usize,
    lc: usize,
    rc: usize,
) -> Vec<Window> {
    let out_frames = |n: usize| n.div_ceil(sub);
    let chunk = online * sub;
    let (lc, rc) = (lc * sub, rc * sub);
    if t_mel <= chunk {
        return vec![Window {
            enc_stt: 0,
            enc_end: t_mel,
            left_drop: 0,
            core: out_frames(t_mel),
            right: 0,
        }];
    }
    let n = t_mel.div_ceil(chunk);
    (0..n)
        .map(|ci| {
            let stt = ci * chunk;
            let end = (stt + chunk).min(t_mel);
            let enc_stt = stt.saturating_sub(lc);
            let enc_end = (end + rc).min(t_mel);
            let left_drop = (stt - enc_stt) / sub;
            let core = (end.div_ceil(sub) - stt.div_ceil(sub))
                .min(out_frames(enc_end - enc_stt).saturating_sub(left_drop));
            Window { enc_stt, enc_end, left_drop, core, right: enc_end - end }
        })
        .collect()
}

/// The CTC head's windows over `frames` encoder frames (`head_windows`):
/// `(start, end, context_start, context_end)`.
pub fn head_windows(
    frames: usize,
    core: usize,
    left: usize,
    right: usize,
) -> Vec<[usize; 4]> {
    if frames == 0 {
        return Vec::new();
    }
    if core == 0 || frames <= core {
        return vec![[0, frames, 0, frames]];
    }
    (0..frames)
        .step_by(core)
        .map(|start| {
            let end = (start + core).min(frames);
            [start, end, start.saturating_sub(left), (end + right).min(frames)]
        })
        .collect()
}

/// `(cos, sin)` of each position's `rot / 2` NeoX angles, `rot` floats per
/// position, as ggml's rope cache computes them in f32: the angle of pair
/// `i` is `pos * s^i` by repeated multiplication with `s = theta^(-2 / rot)`.
pub fn rope_table(positions: usize, rot: usize) -> Vec<f32> {
    let scale = ROPE_THETA.powf(-2.0 / rot as f32);
    let mut out = Vec::with_capacity(positions * rot);
    for p in 0..positions {
        let mut theta = p as f32;
        for _ in 0..rot / 2 {
            out.push(theta.cos());
            out.push(theta.sin());
            theta *= scale;
        }
    }
    out
}

// ---- weights ----------------------------------------------------------------

/// The tensors of the encoder file: F16 and F32 views of the mapping, and
/// the F32 weights converted to F16 copies.
struct Weights<'a> {
    ctx: &'a MetalContext,
    g: &'a Gguf,
    mapped: &'a Mapped,
}

impl Weights<'_> {
    /// A 2-D weight as F16 rows of `cols` values (`rows x cols`): the file's
    /// F16 data in place, or an F32 tensor converted.
    fn f16(&self, name: &str, rows: usize, cols: usize) -> Result<Tensor> {
        let (buf, at, info) = self.mapped.get(name)?;
        ensure!(
            info.row_len() * info.rows() == rows * cols,
            "{name} holds {} values, expected {rows} x {cols}",
            info.row_len() * info.rows()
        );
        match info.ty {
            GgmlType::F16 => {
                ensure!(at.is_multiple_of(4), "{name} is not 4-byte aligned");
                let whole =
                    Tensor::from_buffer(buf.clone(), &[buf.length() / 2], DType::F16)?;
                whole.view(at / 2, &[rows * cols])
            }
            GgmlType::F32 => {
                let t = self.g.require(name)?;
                let v = self.g.read_rows_f32(t, 0..t.rows())?;
                let h: Vec<f16> = v.iter().map(|&x| f16::from_f32(x)).collect();
                Tensor::from_bytes(
                    self.ctx,
                    bytemuck::cast_slice(&h),
                    &[rows * cols],
                    DType::F16,
                )
            }
            other => bail!("{name} is {other:?}, expected F16 or F32"),
        }
    }

    fn f32(&self, name: &str, n: usize) -> Result<Tensor> {
        let t = self.mapped.f32(name)?;
        ensure!(t.numel() == n, "{name} holds {} values, expected {n}", t.numel());
        Ok(t)
    }

    fn host(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        let t = self.g.require(name)?;
        let v = self.g.read_rows_f32(t, 0..t.rows())?;
        ensure!(v.len() == n, "{name} holds {} values, expected {n}", v.len());
        Ok(v)
    }

    fn linear(&self, name: &str, inp: usize, out: usize, bias: bool) -> Result<Linear> {
        Ok(Linear {
            w: self.f16(&format!("{name}.weight"), out, inp)?,
            b: if bias { Some(self.f32(&format!("{name}.bias"), out)?) } else { None },
            inp,
            out,
        })
    }

    fn norm(&self, name: &str, n: usize) -> Result<Norm> {
        Ok(Norm {
            w: self.f32(&format!("{name}.weight"), n)?,
            b: self.f32(&format!("{name}.bias"), n)?,
            n,
        })
    }
}

/// A Linear layer: F16 weight rows (`out x inp`) and an optional F32 bias.
struct Linear {
    w: Tensor,
    b: Option<Tensor>,
    inp: usize,
    out: usize,
}

impl Linear {
    /// `y = act(x W^T + b)` over `m` rows of `x` (F16 or F32), into `y` (F32 or
    /// F16), or added to `y` when `accumulate`.
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        x: &Tensor,
        y: &Tensor,
        m: usize,
        act: Act,
        accumulate: bool,
    ) -> Result<()> {
        let e = Epilogue { alpha: 1.0, bias: self.b.as_ref(), act, accumulate };
        k::gemm_f16(
            ctx,
            pass,
            x,
            &self.w,
            y,
            GemmShape::linear(m, self.out, self.inp),
            e,
        )
    }
}

struct Norm {
    w: Tensor,
    b: Tensor,
    n: usize,
}

impl Norm {
    fn run(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        x: &Tensor,
        rows: usize,
        out: LnOut<'_>,
    ) -> Result<()> {
        k::layernorm(ctx, pass, x, &self.w, &self.b, rows, self.n, self.n, LN_EPS, out)
    }
}

// ---- the RoPE transformer ---------------------------------------------------

struct Block {
    norm1: Norm,
    qkv: Linear,
    qk_norm: Option<[Tensor; 4]>,
    out_proj: Linear,
    norm2: Norm,
    ff_in: Linear,
    ff_out: Linear,
}

/// NeMo's pre-LN RoPE `TransformerEncoder` blocks with their embed and final
/// norms, for any width, head count, head size, rotated dims, qk norm and
/// FFN size (the ASR expert, the speaker expert and the CTC head).
pub struct RopeTransformer {
    pub dims: Dims,
    embed_norm: Norm,
    layers: Vec<Block>,
    final_norm: Norm,
    /// [`rope_table`] for up to `max_positions` positions.
    cs: Tensor,
    max_positions: usize,
}

/// The activations of one transformer pass over up to `rows` rows.
pub struct Workspace {
    rows: usize,
    ldv: usize,
    /// The pass's input rows (before embed_norm), f32.
    pub raw: Tensor,
    /// The residual stream, f32.
    pub x: Tensor,
    normalized: Tensor,
    qkv: Tensor,
    q: Tensor,
    k16: Tensor,
    vt16: Tensor,
    s: Tensor,
    prob: Tensor,
    attn: Tensor,
    ff_hidden: Tensor,
}

impl Workspace {
    pub fn new(ctx: &MetalContext, dims: &Dims, rows: usize) -> Result<Self> {
        Self::with_activations(ctx, dims, rows, DType::F16)
    }

    fn with_activations(
        ctx: &MetalContext,
        dims: &Dims,
        rows: usize,
        dtype: DType,
    ) -> Result<Self> {
        let rows = rows.max(1);
        let act = |n: usize| Tensor::uninit(ctx, &[n], dtype);
        let (d, h, dk) = (dims.d_model, dims.n_heads, dims.d_k());
        let ldv = rows.div_ceil(64) * 64;
        let f32t = |n: usize| Tensor::uninit(ctx, &[n], DType::F32);
        let f16t = |n: usize| Tensor::uninit(ctx, &[n], DType::F16);
        Ok(Self {
            rows,
            ldv,
            raw: f32t(rows * d)?,
            x: f32t(rows * d)?,
            normalized: act(rows * d)?,
            qkv: f32t(rows * 3 * d)?,
            q: act(h * rows * dk)?,
            k16: f16t(h * rows * dk)?,
            vt16: f16t(h * dk * ldv)?,
            s: f32t(h * rows * ldv)?,
            prob: act(h * rows * ldv)?,
            attn: act(rows * d)?,
            ff_hidden: act(rows * dims.ff_hidden)?,
        })
    }
}

impl RopeTransformer {
    fn load(
        w: &Weights<'_>,
        prefix: &str,
        dims: Dims,
        max_positions: usize,
    ) -> Result<Self> {
        let d = dims.d_model;
        let dk = dims.d_k();
        let layers = (0..dims.n_layers)
            .map(|i| {
                let p = format!("{prefix}.layers.{i}");
                Ok(Block {
                    norm1: w.norm(&format!("{p}.norm1"), d)?,
                    qkv: w.linear(&format!("{p}.attn.w_qkv"), d, 3 * d, false)?,
                    qk_norm: if dims.qk_norm {
                        Some([
                            w.f32(&format!("{p}.attn.q_norm.weight"), dk)?,
                            w.f32(&format!("{p}.attn.q_norm.bias"), dk)?,
                            w.f32(&format!("{p}.attn.k_norm.weight"), dk)?,
                            w.f32(&format!("{p}.attn.k_norm.bias"), dk)?,
                        ])
                    } else {
                        None
                    },
                    out_proj: w.linear(&format!("{p}.attn.out_proj"), d, d, true)?,
                    norm2: w.norm(&format!("{p}.norm2"), d)?,
                    ff_in: w.linear(
                        &format!("{p}.ffn.net.0"),
                        d,
                        dims.ff_hidden,
                        true,
                    )?,
                    ff_out: w.linear(
                        &format!("{p}.ffn.net.3"),
                        dims.ff_hidden,
                        d,
                        true,
                    )?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let table = rope_table(max_positions, dims.rotary_dims);
        Ok(Self {
            dims,
            embed_norm: w.norm(&format!("{prefix}.embed_norm"), d)?,
            layers,
            final_norm: w.norm(&format!("{prefix}.final_norm"), d)?,
            cs: Tensor::from_f32(w.ctx, &table, &[table.len()])?,
            max_positions,
        })
    }

    /// `ws.x = embed_norm(ws.raw)` then every block over `l` rows at
    /// positions `0..l`. The caller applies the final norm
    /// ([`Self::final_norm`]) to the rows it keeps.
    fn encode(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        ws: &Workspace,
        l: usize,
    ) -> Result<()> {
        ensure!(
            l >= 1 && l <= ws.rows,
            "transformer pass of {l} rows in a workspace of {}",
            ws.rows
        );
        ensure!(
            l <= self.max_positions,
            "transformer pass of {l} rows past {} positions",
            self.max_positions
        );
        let Dims { d_model: d, n_heads: h, ff_hidden: ff, rotary_dims: rot, .. } =
            self.dims;
        let dk = self.dims.d_k();
        let ldv = l.div_ceil(64) * 64;
        ensure!(ldv <= ws.ldv, "workspace key padding");
        let out32 = LnOut { f32: Some(&ws.x), f16: None, residual: None, ld: d };
        self.embed_norm.run(ctx, pass, &ws.raw, l, out32)?;
        let wide = ws.normalized.dtype() == DType::F32;
        let norm_out = LnOut {
            f32: wide.then_some(&ws.normalized),
            f16: (!wide).then_some(&ws.normalized),
            residual: None,
            ld: d,
        };
        for b in &self.layers {
            // Attention sub-layer.
            b.norm1.run(ctx, pass, &ws.x, l, norm_out)?;
            b.qkv.run(ctx, pass, &ws.normalized, &ws.qkv, l, Act::None, false)?;
            let qk = b.qk_norm.as_ref().map(|n| (&n[0], &n[1], &n[2], &n[3]));
            k::qkv_rope(
                ctx, pass, &ws.qkv, qk, &self.cs, &ws.q, &ws.k16, &ws.vt16, l, h, dk,
                rot, ldv, LN_EPS,
            )?;
            let scores = GemmShape {
                m: l,
                n: l,
                k: dk,
                lda: dk,
                ldb: dk,
                ldc: ldv,
                batches: h,
                a_batch: l * dk,
                b_batch: l * dk,
                c_batch: l * ldv,
            };
            let alpha = 1.0 / (dk as f32).sqrt();
            k::gemm_f16(
                ctx,
                pass,
                &ws.q,
                &ws.k16,
                &ws.s,
                scores,
                Epilogue { alpha, ..Epilogue::default() },
            )?;
            k::softmax(ctx, pass, &ws.s, &ws.prob, h * l, l, ldv)?;
            let pv = GemmShape {
                m: l,
                n: dk,
                k: ldv,
                lda: ldv,
                ldb: ldv,
                ldc: d,
                batches: h,
                a_batch: l * ldv,
                b_batch: dk * ldv,
                c_batch: dk,
            };
            k::gemm_f16(
                ctx,
                pass,
                &ws.prob,
                &ws.vt16,
                &ws.attn,
                pv,
                Epilogue::default(),
            )?;
            b.out_proj.run(ctx, pass, &ws.attn, &ws.x, l, Act::None, true)?;
            // Feed-forward sub-layer, exact GELU.
            b.norm2.run(ctx, pass, &ws.x, l, norm_out)?;
            b.ff_in.run(
                ctx,
                pass,
                &ws.normalized,
                &ws.ff_hidden,
                l,
                Act::Gelu,
                false,
            )?;
            debug_assert_eq!(b.ff_in.out, ff);
            b.ff_out.run(ctx, pass, &ws.ff_hidden, &ws.x, l, Act::None, true)?;
        }
        Ok(())
    }

    /// The final norm of rows `[first, first + rows)` of `ws.x`.
    fn final_norm(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        ws: &Workspace,
        first: usize,
        rows: usize,
        out: LnOut<'_>,
    ) -> Result<()> {
        let d = self.dims.d_model;
        let x = ws.x.view(first * d, &[rows * d])?;
        self.final_norm.run(ctx, pass, &x, rows, out)
    }
}

// ---- the encoder ------------------------------------------------------------

/// An expert: FeatureStacking's projection (no bias) and its transformer.
struct Expert {
    cfg: BranchConfig,
    pre: Linear,
    tf: RopeTransformer,
}

impl Expert {
    fn load(
        w: &Weights<'_>,
        prefix: &str,
        cfg: BranchConfig,
        max_positions: usize,
    ) -> Result<Self> {
        let inp = cfg.feat_in * cfg.subsampling;
        ensure!(inp.is_multiple_of(16), "{prefix}: stacked width {inp}");
        Ok(Self {
            cfg,
            pre: w.linear(
                &format!("{prefix}.pre_encode.proj"),
                inp,
                cfg.dims.d_model,
                false,
            )?,
            tf: RopeTransformer::load(w, prefix, cfg.dims, max_positions)?,
        })
    }

    /// pre_encode of mel frames `[frame, frame + len)` into `ws.raw` rows
    /// from `row` on, normalized with `stats` for the ASR expert.
    #[allow(clippy::too_many_arguments)]
    fn pre_encode(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        mel: &Tensor,
        stats: Option<(&Tensor, &Tensor)>,
        frame: usize,
        len: usize,
        stack: &Tensor,
        ws: &Workspace,
        row: usize,
    ) -> Result<usize> {
        let f = self.cfg.feat_in;
        let t = self.cfg.out_frames(len);
        let window = mel.view(frame * f, &[len * f])?;
        k::stack_mel(ctx, pass, &window, stats, stack, len, f, self.cfg.subsampling)?;
        let d = self.cfg.dims.d_model;
        let out = ws.raw.view(row * d, &[t * d])?;
        self.pre.run(ctx, pass, stack, &out, t, Act::None, false)?;
        Ok(t)
    }
}

/// The Sortformer head (`speaker_probs`).
struct SpeakerHead {
    encoder_proj: Linear,
    upsample: Linear,
    hidden: Linear,
    spks: Linear,
}

/// Buffers of the speaker head over up to `rows` 80 ms rows.
struct HeadBuffers {
    enc16: Tensor,
    proj16: Tensor,
    cols16: Tensor,
    up16: Tensor,
    hid16: Tensor,
    p10: Tensor,
}

impl HeadBuffers {
    fn new(
        ctx: &MetalContext,
        rows: usize,
        d: usize,
        tf: usize,
        up: usize,
        spk: usize,
    ) -> Result<Self> {
        let f16t = |n: usize| Tensor::uninit(ctx, &[n], DType::F16);
        Ok(Self {
            enc16: f16t(rows * d)?,
            proj16: f16t(rows * tf)?,
            cols16: f16t(rows * 3 * tf)?,
            up16: f16t(rows * tf * up)?,
            hid16: f16t(rows * tf * up)?,
            p10: Tensor::uninit(ctx, &[rows * up * spk], DType::F32)?,
        })
    }
}

impl SpeakerHead {
    /// The 10 ms probabilities (`8 l x 8`, f32 in `hb.p10`) of `l` rows of
    /// final-normed speaker states (`hb.enc16`).
    fn run(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hb: &HeadBuffers,
        l: usize,
        up: usize,
    ) -> Result<()> {
        let tf = self.encoder_proj.out;
        self.encoder_proj.run(ctx, pass, &hb.enc16, &hb.proj16, l, Act::None, false)?;
        k::im2col3(ctx, pass, &hb.proj16, &hb.cols16, l, tf)?;
        // Conv1d(192 -> 192 x 8, k 3, p 1): each output row's 1536 values are
        // 8 consecutive 192-wide 10 ms rows, ReLU before the next Linear.
        self.upsample.run(ctx, pass, &hb.cols16, &hb.up16, l, Act::Relu, false)?;
        self.hidden.run(ctx, pass, &hb.up16, &hb.hid16, up * l, Act::Relu, false)?;
        self.spks.run(ctx, pass, &hb.hid16, &hb.p10, up * l, Act::Sigmoid, false)
    }
}

/// The speaker fusion and the projection to the LLM.
struct Fusion {
    asr_norm: Norm,
    diar_norm: (Vec<f32>, Vec<f32>),
    kernel: Tensor,
    proj: Linear,
}

/// The encoder's output for one utterance.
pub struct EncoderOutput {
    /// Encoder frames (80 ms each): `ceil(t_mel / 8)`.
    pub frames: usize,
    /// Mel frames of the utterance.
    pub t_mel: usize,
    /// The LLM's audio embeddings, F32 `[frames, proj_dim]` on the GPU.
    pub llm_rows: Tensor,
    /// The ASR expert's states (after `asr.final_norm`), F32 and F16
    /// `[frames, d_model]`: the CTC head's input.
    pub asr_states: Tensor,
    pub asr_states16: Tensor,
    /// 80 ms speaker probabilities, `frames x num_speakers`.
    pub p80: Vec<f32>,
    /// 10 ms speaker probabilities of the valid mel frames,
    /// `min(8 frames, t_mel) x num_speakers` (the engine's `probs10`).
    pub p10: Vec<f32>,
    /// Whether any 80 ms frame has a speaker above the activity threshold:
    /// without one the decoder is not run (the no-voice gate).
    pub speech: bool,
    /// The fused states before the projection, F32 `[frames, d_model]`,
    /// when asked for ([`EncodeOptions::fused`]).
    pub fused: Option<Tensor>,
}

impl EncoderOutput {
    /// The LLM rows on the host, `frames x proj_dim`.
    pub fn llm_rows_host(&self) -> Result<Vec<f32>> {
        self.llm_rows.to_f32()
    }
}

/// What [`PeeEncoder::encode`] keeps besides its outputs.
#[derive(Clone, Copy, Debug, Default)]
pub struct EncodeOptions {
    /// Keep the fused states (verification).
    pub fused: bool,
}

/// Wall time of an encode's stages.
#[derive(Clone, Copy, Debug, Default)]
pub struct EncodeTimings {
    pub mel_s: f64,
    pub speaker_s: f64,
    pub asr_s: f64,
    pub fusion_s: f64,
}

/// The Parallel Expert Encoder and, when the file carries it, the CTC
/// timestamp head.
pub struct PeeEncoder {
    pub cfg: PeeConfig,
    front: MelFrontend,
    asr: Expert,
    diar: Expert,
    head: SpeakerHead,
    fusion: Fusion,
    sil_emb: Vec<f32>,
    pub ctc: Option<CtcHead>,
    /// Keeps the file's mapping alive (the F16 weights are views of it).
    _mapped: Mapped,
}

/// Longest encoder window in output frames: a core of `online` plus both
/// contexts.
fn window_rows(cfg: &PeeConfig) -> usize {
    cfg.online_inference_length + cfg.chunk_left_context + cfg.chunk_right_context
}

fn checkpoint(cancelled: &dyn Fn() -> bool) -> Result<()> {
    ensure!(!cancelled(), "SALM: request cancelled");
    Ok(())
}

/// Each window owns a complete synchronous pass. Only poll outside it:
/// cancellation must not release scratch buffers still in use by the GPU.
fn run_windows<T>(
    windows: impl IntoIterator<Item = T>,
    cancelled: &dyn Fn() -> bool,
    mut run: impl FnMut(T) -> Result<()>,
) -> Result<()> {
    checkpoint(cancelled)?;
    for window in windows {
        run(window)?;
        checkpoint(cancelled)?;
    }
    Ok(())
}

impl PeeEncoder {
    /// Loads the encoder GGUF (`...-Encoder-F16.gguf`).
    pub fn load(ctx: &MetalContext, path: &Path) -> Result<Self> {
        let g =
            Gguf::open(path).with_context(|| format!("opening {}", path.display()))?;
        let cfg = PeeConfig::from_gguf(&g)?;
        let mapped = Mapped::map(ctx, &g)?;
        let w = Weights { ctx, g: &g, mapped: &mapped };
        let rows = window_rows(&cfg);
        let speaker_rows = rows + CACHE_LEN + FIFO_LEN;
        let asr = Expert::load(&w, "asr", cfg.asr, rows)?;
        let diar = Expert::load(&w, "diar", cfg.diar, speaker_rows)?;
        let (dd, tf, up, spk) = (
            cfg.diar.dims.d_model,
            cfg.tf_d_model,
            cfg.upsample_factor,
            cfg.num_speakers,
        );
        let head = SpeakerHead {
            encoder_proj: w.linear("diar.head.encoder_proj", dd, tf, true)?,
            upsample: Linear {
                // (out, in, k) = the im2col's (in, k) column order.
                w: w.f16("diar.head.subpixel_upsample.weight", tf * up, tf * 3)?,
                b: Some(w.f32("diar.head.subpixel_upsample.bias", tf * up)?),
                inp: tf * 3,
                out: tf * up,
            },
            hidden: w.linear("diar.head.first_hidden_to_hidden", tf, tf, true)?,
            spks: w.linear("diar.head.single_hidden_to_spks", tf, spk, true)?,
        };
        let da = cfg.asr.dims.d_model;
        let fusion = Fusion {
            asr_norm: w.norm("fusion.asr_norm", da)?,
            diar_norm: (
                w.host("fusion.diar_norm.weight", spk)?,
                w.host("fusion.diar_norm.bias", spk)?,
            ),
            kernel: w.f32("fusion.diar_kernel", spk * da)?,
            proj: w.linear("fusion.proj", da, cfg.proj_dim, true)?,
        };
        let sil_emb = w
            .host("diar.head.learnable_sil_emb", dd)
            .context("the streaming speaker cache needs diar.head.learnable_sil_emb")?;
        let ctc = if holds(&g, "ctc_timestamp")
            && g.tensor("ctc.classifier.weight").is_some()
        {
            Some(CtcHead::load(&w)?)
        } else {
            None
        };
        let front = MelFrontend::from_gguf(&g)?;
        ensure!(
            front.n_mels() == cfg.n_mels,
            "preprocessor.fb has {} bins",
            front.n_mels()
        );
        Ok(Self { cfg, front, asr, diar, head, fusion, sil_emb, ctc, _mapped: mapped })
    }

    pub fn frontend(&self) -> &MelFrontend {
        &self.front
    }

    /// Encodes 16 kHz mono samples (at least 320).
    pub fn encode(&self, ctx: &MetalContext, samples: &[f32]) -> Result<EncoderOutput> {
        Ok(self.encode_timed(ctx, samples, EncodeOptions::default())?.0)
    }

    /// [`Self::encode`] with options, and the stages' wall time.
    pub fn encode_timed(
        &self,
        ctx: &MetalContext,
        samples: &[f32],
        opts: EncodeOptions,
    ) -> Result<(EncoderOutput, EncodeTimings)> {
        self.encode_timed_cancellable(ctx, samples, opts, &|| false)
    }

    pub(super) fn encode_timed_cancellable(
        &self,
        ctx: &MetalContext,
        samples: &[f32],
        opts: EncodeOptions,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(EncoderOutput, EncodeTimings)> {
        checkpoint(cancelled)?;
        // The unbiased per-feature std needs two mel frames.
        ensure!(samples.len() >= 2 * super::mel::HOP, "audio too short");
        let t0 = std::time::Instant::now();
        let mel = self.front.compute_cancellable(samples, cancelled)?;
        checkpoint(cancelled)?;
        let stats = norm_stats(&mel);
        let mel_s = t0.elapsed().as_secs_f64();
        let (out, mut t) =
            self.encode_mel_cancellable(ctx, &mel, &stats, opts, cancelled)?;
        t.mel_s = mel_s;
        Ok((out, t))
    }

    /// Encodes a raw log-mel with its statistics.
    pub fn encode_mel(
        &self,
        ctx: &MetalContext,
        mel: &Mel,
        stats: &NormStats,
        opts: EncodeOptions,
    ) -> Result<(EncoderOutput, EncodeTimings)> {
        self.encode_mel_cancellable(ctx, mel, stats, opts, &|| false)
    }

    fn encode_mel_cancellable(
        &self,
        ctx: &MetalContext,
        mel: &Mel,
        stats: &NormStats,
        opts: EncodeOptions,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(EncoderOutput, EncodeTimings)> {
        let cfg = &self.cfg;
        checkpoint(cancelled)?;
        let nm = cfg.n_mels;
        ensure!(mel.n_mels == nm && mel.frames >= 1, "mel of {} bins", mel.n_mels);
        let t_mel = mel.frames;
        let plan = cfg.plan_windows(t_mel);
        let frames: usize = plan.iter().map(|w| w.core).sum();
        let mut timings = EncodeTimings::default();
        let mel_t = Tensor::from_f32(ctx, &mel.data[..t_mel * nm], &[t_mel * nm])?;
        let (mean, inv_std) = if cfg.asr_per_feature {
            (stats.mean.clone(), stats.inv_std.clone())
        } else {
            (vec![0.0; nm], vec![1.0; nm])
        };
        let mean_t = Tensor::from_f32(ctx, &mean, &[nm])?;
        let inv_t = Tensor::from_f32(ctx, &inv_std, &[nm])?;

        // Speaker probabilities first: a multi-window utterance runs the
        // speaker branch window by window with its streaming state.
        let t0 = std::time::Instant::now();
        checkpoint(cancelled)?;
        let (p80, p10) = if plan.len() == 1 {
            self.speakers_offline(ctx, &mel_t, plan[0])?
        } else {
            self.speakers_streaming(ctx, &mel_t, &plan, cancelled)?
        };
        checkpoint(cancelled)?;
        timings.speaker_s = t0.elapsed().as_secs_f64();
        ensure!(
            p80.len() == frames * cfg.num_speakers,
            "speaker rows {} for {frames} frames",
            p80.len()
        );

        // ASR expert, window by window, its core rows' final norm written
        // into the joined states.
        let t0 = std::time::Instant::now();
        let da = cfg.asr.dims.d_model;
        let asr_states = Tensor::uninit(ctx, &[frames * da], DType::F32)?;
        let asr_states16 = Tensor::uninit(ctx, &[frames * da], DType::F16)?;
        let rows = window_rows(cfg);
        // ASR is sensitive to rounding at both the stacking projection and
        // inside the blocks. Keep both in the CPU reference's precision.
        let ws = Workspace::with_activations(ctx, &cfg.asr.dims, rows, DType::F32)?;
        let stack = Tensor::uninit(
            ctx,
            &[rows * cfg.asr.feat_in * cfg.asr.subsampling],
            DType::F32,
        )?;
        let mut t_out = 0;
        run_windows(&plan, cancelled, |w| {
            let pass = ctx.begin()?;
            let l = self.asr.pre_encode(
                ctx,
                &pass,
                &mel_t,
                Some((&mean_t, &inv_t)),
                w.enc_stt,
                w.len(),
                &stack,
                &ws,
                0,
            )?;
            ensure!(w.left_drop + w.core <= l, "window shorter than its core");
            self.asr.tf.encode(ctx, &pass, &ws, l)?;
            let o32 = asr_states.view(t_out * da, &[w.core * da])?;
            let o16 = asr_states16.view(t_out * da, &[w.core * da])?;
            let out =
                LnOut { f32: Some(&o32), f16: Some(&o16), residual: None, ld: da };
            self.asr.tf.final_norm(ctx, &pass, &ws, w.left_drop, w.core, out)?;
            pass.commit_wait()?;
            t_out += w.core;
            Ok(())
        })?;
        timings.asr_s = t0.elapsed().as_secs_f64();

        // Fusion and projection over the joined frames.
        let t0 = std::time::Instant::now();
        let (llm_rows, fused) =
            self.fuse(ctx, &asr_states, &p80, frames, opts.fused, cancelled)?;
        timings.fusion_s = t0.elapsed().as_secs_f64();
        let thr = cfg.speaker_activity_threshold;
        let speech = p80.iter().any(|&p| p > thr);
        Ok((
            EncoderOutput {
                frames,
                t_mel,
                llm_rows,
                asr_states,
                asr_states16,
                p80,
                p10,
                speech,
                fused,
            },
            timings,
        ))
    }

    /// The fused states and their projection for `frames` joined rows, in
    /// chunks of rows (the projection's input stays small).
    fn fuse(
        &self,
        ctx: &MetalContext,
        asr: &Tensor,
        p80: &[f32],
        frames: usize,
        keep_fused: bool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let cfg = &self.cfg;
        let (d, s, dp) = (cfg.asr.dims.d_model, cfg.num_speakers, cfg.proj_dim);
        // z = LayerNorm_8(step(p80 - thr)) on the host: ggml_step gives 0 at
        // the threshold itself; the statistics in f64 as ggml_norm's sums.
        let (dw, db) = &self.fusion.diar_norm;
        let mut z = vec![0f32; frames * s];
        for (row, out) in p80.chunks_exact(s).zip(z.chunks_exact_mut(s)) {
            let bin: Vec<f32> =
                row.iter()
                    .map(|&p| {
                        if p - cfg.speaker_activity_threshold > 0.0 { 1.0 } else { 0.0 }
                    })
                    .collect();
            let mean = bin.iter().map(|&v| f64::from(v)).sum::<f64>() / s as f64;
            let var = bin.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>()
                / s as f64;
            let rstd = 1.0 / ((var as f32) + LN_EPS).sqrt();
            for j in 0..s {
                out[j] = (bin[j] - mean as f32) * rstd * dw[j] + db[j];
            }
        }
        let z_t = Tensor::from_f32(ctx, &z, &[z.len()])?;
        let llm = Tensor::uninit(ctx, &[frames * dp], DType::F32)?;
        let fused = if keep_fused {
            Some(Tensor::uninit(ctx, &[frames * d], DType::F32)?)
        } else {
            None
        };
        const CHUNK: usize = 4096;
        let rows = frames.min(CHUNK);
        let ln = Tensor::uninit(ctx, &[rows * d], DType::F32)?;
        let f16t = Tensor::uninit(ctx, &[rows * d], DType::F16)?;
        run_windows((0..frames).step_by(CHUNK), cancelled, |first| {
            let n = (frames - first).min(CHUNK);
            let pass = ctx.begin()?;
            let x = asr.view(first * d, &[n * d])?;
            let out = LnOut { f32: Some(&ln), f16: None, residual: None, ld: d };
            self.fusion.asr_norm.run(ctx, &pass, &x, n, out)?;
            let zc = z_t.view(first * s, &[n * s])?;
            let f32o =
                fused.as_ref().map(|f| f.view(first * d, &[n * d])).transpose()?;
            k::fuse(
                ctx,
                &pass,
                &ln,
                &self.fusion.kernel,
                &zc,
                &f16t,
                f32o.as_ref(),
                n,
                d,
                s,
            )?;
            let y = llm.view(first * dp, &[n * dp])?;
            self.fusion.proj.run(ctx, &pass, &f16t, &y, n, Act::None, false)?;
            pass.commit_wait()
        })?;
        Ok((llm, fused))
    }

    /// One speaker pass over `[prev | pre_encode(window)]`: the pre-encoded
    /// window rows (`t x d`, before embed_norm) and the 10 ms probabilities
    /// (`8 (p + t) x spk`) of all rows. `prev` holds `p` rows.
    fn speaker_pass(
        &self,
        ctx: &MetalContext,
        bufs: &SpeakerBuffers,
        mel: &Tensor,
        prev: &[f32],
        w: Window,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let cfg = &self.cfg;
        let d = cfg.diar.dims.d_model;
        ensure!(prev.len().is_multiple_of(d), "speaker prefix");
        let p = prev.len() / d;
        let t = cfg.diar.out_frames(w.len());
        let l = p + t;
        ensure!(l <= bufs.ws.rows, "speaker pass of {l} rows");
        if p > 0 {
            bufs.ws.raw.view(0, &[p * d])?.write_bytes(bytemuck::cast_slice(prev))?;
        }
        let pass = ctx.begin()?;
        self.diar.pre_encode(
            ctx,
            &pass,
            mel,
            None,
            w.enc_stt,
            w.len(),
            &bufs.stack,
            &bufs.ws,
            p,
        )?;
        self.diar.tf.encode(ctx, &pass, &bufs.ws, l)?;
        let out =
            LnOut { f32: None, f16: Some(&bufs.head.enc16), residual: None, ld: d };
        self.diar.tf.final_norm(ctx, &pass, &bufs.ws, 0, l, out)?;
        self.head.run(ctx, &pass, &bufs.head, l, cfg.upsample_factor)?;
        pass.commit_wait()?;
        let chunk = bufs.ws.raw.view(p * d, &[t * d])?.to_f32()?;
        let up = cfg.upsample_factor * cfg.num_speakers;
        let p10 = bufs.head.p10.view(0, &[l * up])?.to_f32()?;
        Ok((chunk, p10))
    }

    fn speaker_buffers(
        &self,
        ctx: &MetalContext,
        rows: usize,
    ) -> Result<SpeakerBuffers> {
        let cfg = &self.cfg;
        Ok(SpeakerBuffers {
            ws: Workspace::new(ctx, &cfg.diar.dims, rows)?,
            stack: Tensor::uninit(
                ctx,
                &[rows * cfg.diar.feat_in * cfg.diar.subsampling],
                DType::F16,
            )?,
            head: HeadBuffers::new(
                ctx,
                rows,
                cfg.diar.dims.d_model,
                cfg.tf_d_model,
                cfg.upsample_factor,
                cfg.num_speakers,
            )?,
        })
    }

    /// One window, no streaming state (`build_graph`): the 80 ms
    /// probabilities are the mean over the valid 10 ms frames, as the
    /// reference's masked pooling computes it.
    fn speakers_offline(
        &self,
        ctx: &MetalContext,
        mel: &Tensor,
        w: Window,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let cfg = &self.cfg;
        let (up, spk) = (cfg.upsample_factor, cfg.num_speakers);
        let t = cfg.diar.out_frames(w.len());
        let bufs = self.speaker_buffers(ctx, t)?;
        let (_, p10) = self.speaker_pass(ctx, &bufs, mel, &[], w)?;
        let mut p80 = vec![0f32; t * spk];
        for r in 0..t {
            // ggml_pool_2d averages over the 8 sub-frames (sum / 8) for both
            // the masked numerator and the validity; their ratio is the mean.
            let valid = (0..up).filter(|j| r * up + j < w.len()).count() as f32;
            let den = (valid / up as f32).clamp(1e-6, 1.0);
            for s in 0..spk {
                let mut num = 0f32;
                for j in 0..up {
                    if r * up + j < w.len() {
                        num += p10[(r * up + j) * spk + s];
                    }
                }
                p80[r * spk + s] = (num / up as f32) / den;
            }
        }
        let keep = (t * up).min(w.len()) * spk;
        Ok((p80, p10[..keep].to_vec()))
    }

    /// Multi-window utterances: the streaming Sortformer
    /// (`speaker_steps_host`). Each window runs over `[cache | FIFO | window]`
    /// (positions over the whole concatenation); its core probabilities come
    /// from the window rows, and the state then takes the core's
    /// pre-encoded rows through the FIFO into the cache, compressed past 188
    /// rows.
    fn speakers_streaming(
        &self,
        ctx: &MetalContext,
        mel: &Tensor,
        plan: &[Window],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let cfg = &self.cfg;
        let (d, up, spk) =
            (cfg.diar.dims.d_model, cfg.upsample_factor, cfg.num_speakers);
        let sub = cfg.diar.subsampling;
        let max_t =
            plan.iter().map(|w| cfg.diar.out_frames(w.len())).max().unwrap_or(1);
        let bufs = self.speaker_buffers(ctx, max_t + CACHE_LEN + FIFO_LEN)?;
        let mut st = SpeakerState::default();
        let (mut p80, mut p10) = (Vec::new(), Vec::new());
        run_windows(plan.iter().enumerate(), cancelled, |(wi, w)| {
            let s_rows = st.cache.len() / d;
            let f_rows = st.fifo.len() / d;
            let mut prev = st.cache.clone();
            prev.extend_from_slice(&st.fifo);
            let (chunk, probs10) = self.speaker_pass(ctx, &bufs, mel, &prev, *w)?;
            let l = s_rows + f_rows + cfg.diar.out_frames(w.len());
            // 80 ms: the plain mean of each 8 sub-frames (downsample_preds).
            let mut pr80 = vec![0f32; l * spk];
            for r in 0..l {
                for s in 0..spk {
                    let mut sum = 0f32;
                    for j in 0..up {
                        sum += probs10[(r * up + j) * spk + s];
                    }
                    pr80[r * spk + s] = sum / up as f32;
                }
            }
            let tb = cfg.diar.out_frames(w.len());
            let (lc, rc) = (w.left_drop, w.right.div_ceil(sub));
            let c = tb.saturating_sub(lc + rc);
            // The window's core, aligned to the ASR core (the last speaker
            // row repeated past the speaker core).
            for t in 0..w.core {
                if c == 0 {
                    p80.extend(std::iter::repeat_n(0.0, spk));
                    p10.extend(std::iter::repeat_n(0.0, up * spk));
                    continue;
                }
                let src = s_rows + f_rows + lc + t.min(c - 1);
                p80.extend_from_slice(&pr80[src * spk..(src + 1) * spk]);
                p10.extend_from_slice(&probs10[src * up * spk..(src + 1) * up * spk]);
            }
            if wi + 1 == plan.len() {
                return Ok(()); // the state after the last window is not used
            }
            st.update(&chunk, &pr80, s_rows, f_rows, lc, c, d, spk, &self.sil_emb);
            Ok(())
        })?;
        let t_mel = plan.last().map_or(0, |w| w.enc_end);
        p10.truncate(p10.len().min(t_mel * spk));
        Ok((p80, p10))
    }
}

struct SpeakerBuffers {
    ws: Workspace,
    stack: Tensor,
    head: HeadBuffers,
}

/// One utterance's streaming speaker state: pre-encoded rows of the cache
/// and FIFO with their 80 ms probabilities (`HostSpeakerState`).
#[derive(Default)]
struct SpeakerState {
    cache: Vec<f32>,
    cache_preds: Vec<f32>,
    fifo: Vec<f32>,
    fifo_preds: Vec<f32>,
    compressed: bool,
}

impl SpeakerState {
    /// `SortformerModules.streaming_update` (sync) after a pass whose rows
    /// were `[cache (s_rows) | FIFO (f_rows) | window]` with probabilities
    /// `p80`, the window's speaker core `[lc, lc + c)` of `chunk`.
    #[allow(clippy::too_many_arguments)]
    fn update(
        &mut self,
        chunk: &[f32],
        p80: &[f32],
        s_rows: usize,
        f_rows: usize,
        lc: usize,
        c: usize,
        d: usize,
        spk: usize,
        sil: &[f32],
    ) {
        self.fifo_preds = p80[s_rows * spk..(s_rows + f_rows) * spk].to_vec();
        self.fifo.extend_from_slice(&chunk[lc * d..(lc + c) * d]);
        let base = s_rows + f_rows + lc;
        self.fifo_preds.extend_from_slice(&p80[base * spk..(base + c) * spk]);
        if f_rows + c > FIFO_LEN {
            let pop = UPDATE_PERIOD
                .max((c + f_rows).saturating_sub(FIFO_LEN))
                .min(f_rows + c);
            if !self.compressed {
                self.cache_preds = p80[..s_rows * spk].to_vec();
            }
            self.cache.extend(self.fifo.drain(..pop * d));
            self.cache_preds.extend(self.fifo_preds.drain(..pop * spk));
            let n = self.cache.len() / d;
            if n > CACHE_LEN {
                compress_cache(&mut self.cache, &mut self.cache_preds, n, d, spk, sil);
                self.compressed = true;
            }
        }
    }
}

/// Indices of the `k` largest values (ties to the lower index).
fn topk(v: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| {
        v[b].partial_cmp(&v[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b))
    });
    idx.truncate(k.min(v.len()));
    idx
}

/// `SortformerModules._compress_spkcache` at inference, in the product
/// domain (`compress_cache`): keep [`CACHE_LEN`] of the `n` cache rows,
/// grouped by speaker in time order, each speaker block ending with its
/// silence row.
pub(crate) fn compress_cache(
    emb: &mut Vec<f32>,
    preds: &mut Vec<f32>,
    n: usize,
    d: usize,
    spk: usize,
    sil: &[f32],
) {
    let per_spk = CACHE_LEN / spk - SIL_FRAMES_PER_SPK;
    let strong = (per_spk as f32 * STRONG_BOOST_RATE).floor() as usize;
    let weak = (per_spk as f32 * WEAK_BOOST_RATE).floor() as usize;
    let min_pos = (per_spk as f32 * MIN_POS_SCORES_RATE).floor() as usize;
    let disabled = 0f32;
    let latest = SCORES_BOOST_LATEST.exp();
    let nt = n + SIL_FRAMES_PER_SPK;
    let mut scores = vec![vec![f32::INFINITY; nt]; spk];
    for t in 0..n {
        let p = &preds[t * spk..(t + 1) * spk];
        for s in 0..spk {
            let mut prod = 1f32;
            for (j, &pj) in p.iter().enumerate() {
                prod *= if j == s { 1.0 } else { (1.0 - pj).max(PRED_SCORE_THRESHOLD) };
            }
            prod *= p[s].max(PRED_SCORE_THRESHOLD);
            scores[s][t] = prod * 2.0;
        }
    }
    for s in 0..spk {
        let mut n_pos = 0;
        for t in 0..n {
            let p = preds[t * spk + s];
            if p <= 0.5 || p.is_nan() {
                scores[s][t] = disabled;
            }
            n_pos += usize::from(scores[s][t] > 1.0);
        }
        if n_pos >= min_pos {
            for score in &mut scores[s][..n] {
                if *score <= 1.0 || score.is_nan() {
                    *score = disabled;
                }
            }
        }
        let active = &mut scores[s][..n];
        for score in active.iter_mut().skip(CACHE_LEN) {
            *score *= latest;
        }
        for t in topk(active, strong) {
            active[t] *= 4.0;
        }
        for t in topk(active, weak) {
            active[t] *= 2.0;
        }
    }
    let flat: Vec<f32> = scores.iter().flatten().copied().collect();
    let placeholder = flat.len();
    let mut pick: Vec<usize> = topk(&flat, CACHE_LEN)
        .into_iter()
        .map(|i| if flat[i] == disabled { placeholder } else { i })
        .collect();
    pick.sort_unstable();
    let mut out_emb = vec![0f32; CACHE_LEN * d];
    let mut out_preds = vec![0f32; CACHE_LEN * spk];
    for (i, &p) in pick.iter().enumerate() {
        let t = if p == placeholder { usize::MAX } else { p % nt };
        let e = &mut out_emb[i * d..(i + 1) * d];
        if t >= n {
            e.copy_from_slice(sil);
        } else {
            e.copy_from_slice(&emb[t * d..(t + 1) * d]);
            out_preds[i * spk..(i + 1) * spk]
                .copy_from_slice(&preds[t * spk..(t + 1) * spk]);
        }
    }
    *emb = out_emb;
    *preds = out_preds;
}

// ---- the CTC timestamp head -------------------------------------------------

/// The CTC head's configuration (`ctc.*`).
#[derive(Clone, Debug)]
pub struct CtcConfig {
    pub dims: Dims,
    pub vocab: usize,
    pub upsampling: usize,
    pub residual_scale: f32,
    pub model_name: String,
    /// Head windows in encoder frames: core and left / right context.
    pub window: usize,
    pub left_context: usize,
    pub right_context: usize,
}

/// The CTC timestamp head network (`CtcGraph`): its per-frame evidence and the
/// emissions of chosen classes. The alignment itself lives in `super::align`.
pub struct CtcHead {
    pub cfg: CtcConfig,
    upsample: Option<Linear>,
    tf: RopeTransformer,
    classifier: Linear,
}

/// One utterance's transcript-independent head output (`CtcEvidence`): per
/// CTC frame the adapter output `h` (on the GPU) and the maximum and
/// log-sum-exp of the logits of every class.
pub struct CtcEvidence {
    /// `h`, F32 and F16 `[frames, d_model]`.
    pub h: Tensor,
    pub h16: Tensor,
    pub lse: Vec<f32>,
    pub max: Vec<f32>,
    /// CTC frames: `upsampling x encoder_frames`.
    pub frames: usize,
    pub encoder_frames: usize,
    pub upsampling: usize,
    /// Seconds per CTC frame (0.04 for the released head).
    pub ctc_step: f64,
}

impl CtcHead {
    fn load(w: &Weights<'_>) -> Result<Self> {
        let g = w.g;
        let d_model = meta_u(g, "ctc.d_model", None)?;
        let dims = Dims {
            d_model,
            n_heads: meta_u(g, "ctc.n_heads", None)?,
            n_layers: meta_u(g, "ctc.n_layers", None)?,
            ff_hidden: meta_u(g, "ctc.ff_hidden", None)?,
            rotary_dims: meta_u(g, "ctc.rotary_dims", None)?,
            qk_norm: meta_bool(g, "ctc.qk_norm", false),
        };
        dims.check("ctc")?;
        ensure!(!meta_bool(g, "ctc.qkv_bias", false), "ctc: QKV bias is not supported");
        let vocab = meta_u(g, "ctc.vocab_size", None)?;
        let upsampling = meta_u(g, "ctc.upsampling_factor", Some(1))?;
        ensure!(vocab >= 2 && upsampling >= 1, "invalid CTC adapter dimensions");
        let cfg = CtcConfig {
            dims,
            vocab,
            upsampling,
            residual_scale: meta_f32(g, "ctc.residual_scale", 1.0),
            model_name: g
                .get("ctc.model_name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            window: 500,
            left_context: 50,
            right_context: 50,
        };
        let max_rows = upsampling * (cfg.window + cfg.left_context + cfg.right_context);
        Ok(Self {
            upsample: if upsampling > 1 {
                Some(w.linear("ctc.upsample", d_model, upsampling * d_model, true)?)
            } else {
                None
            },
            tf: RopeTransformer::load(w, "ctc.transformer", dims, max_rows)?,
            classifier: w.linear("ctc.classifier", d_model, vocab, true)?,
            cfg,
        })
    }

    /// The blank class (the last).
    pub fn blank_id(&self) -> usize {
        self.cfg.vocab - 1
    }

    /// The head over an utterance's joined ASR states (F16
    /// `[encoder_frames, d_model]`, `EncoderOutput::asr_states16`), window by
    /// window (500 encoder frames with 50 of context each side).
    pub fn run(
        &self,
        ctx: &MetalContext,
        asr16: &Tensor,
        encoder_frames: usize,
    ) -> Result<CtcEvidence> {
        self.run_cancellable(ctx, asr16, encoder_frames, &|| false)
    }

    pub(super) fn run_cancellable(
        &self,
        ctx: &MetalContext,
        asr16: &Tensor,
        encoder_frames: usize,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<CtcEvidence> {
        let cfg = &self.cfg;
        checkpoint(cancelled)?;
        let (d, u, v) = (cfg.dims.d_model, cfg.upsampling, cfg.vocab);
        ensure!(encoder_frames >= 1, "CTC evidence needs at least one frame");
        ensure!(
            asr16.dtype() == DType::F16 && asr16.numel() >= encoder_frames * d,
            "CTC input states"
        );
        let frames = u * encoder_frames;
        let windows = head_windows(
            encoder_frames,
            cfg.window,
            cfg.left_context,
            cfg.right_context,
        );
        let max_ctx = windows.iter().map(|w| w[3] - w[2]).max().unwrap_or(1);
        let max_core = windows.iter().map(|w| w[1] - w[0]).max().unwrap_or(1);
        let ws = Workspace::new(ctx, &cfg.dims, u * max_ctx)?;
        let h = Tensor::uninit(ctx, &[frames * d], DType::F32)?;
        let h16 = Tensor::uninit(ctx, &[frames * d], DType::F16)?;
        let logits = Tensor::uninit(ctx, &[u * max_core * v], DType::F32)?;
        let max_t = Tensor::uninit(ctx, &[frames], DType::F32)?;
        let lse_t = Tensor::uninit(ctx, &[frames], DType::F32)?;
        run_windows(windows, cancelled, |[start, end, cs, ce]| {
            let len = ce - cs;
            let l = u * len;
            let pass = ctx.begin()?;
            let input = asr16.view(cs * d, &[len * d])?;
            match &self.upsample {
                // ConvTranspose1d with kernel = stride = U as one product:
                // each encoder frame's U CTC frames are consecutive rows.
                Some(up) => {
                    up.run(ctx, &pass, &input, &ws.raw, len, Act::None, false)?
                }
                None => bail!(
                    "a CTC head without upsampling reads F32 states; not supported"
                ),
            }
            self.tf.encode(ctx, &pass, &ws, l)?;
            let (r0, n) = (u * (start - cs), u * (end - start));
            let raw = ws.raw.view(r0 * d, &[n * d])?;
            let o32 = h.view(u * start * d, &[n * d])?;
            let o16 = h16.view(u * start * d, &[n * d])?;
            let out = LnOut {
                f32: Some(&o32),
                f16: Some(&o16),
                residual: Some((&raw, cfg.residual_scale)),
                ld: d,
            };
            self.tf.final_norm(ctx, &pass, &ws, r0, n, out)?;
            self.classifier.run(ctx, &pass, &o16, &logits, n, Act::None, false)?;
            let mx = max_t.view(u * start, &[n])?;
            let ls = lse_t.view(u * start, &[n])?;
            k::row_lse(ctx, &pass, &logits, &mx, &ls, n, v, v)?;
            pass.commit_wait()
        })?;
        Ok(CtcEvidence {
            h,
            h16,
            lse: lse_t.to_f32()?,
            max: max_t.to_f32()?,
            frames,
            encoder_frames,
            upsampling: u,
            ctc_step: 0.08 / u as f64,
        })
    }

    /// Log-probabilities of the classes `cols` for every CTC frame of `ev`
    /// (`frames x cols.len()`, frame-major): `W[c] h[t] + b[c] - lse[t]`,
    /// rounded to bfloat16 when `bf16` (the reference's default, as a bf16
    /// head would produce them).
    pub fn emissions(
        &self,
        ctx: &MetalContext,
        ev: &CtcEvidence,
        cols: &[u32],
        bf16: bool,
    ) -> Result<Vec<f32>> {
        self.emissions_cancellable(ctx, ev, cols, bf16, &|| false)
    }

    pub(super) fn emissions_cancellable(
        &self,
        ctx: &MetalContext,
        ev: &CtcEvidence,
        cols: &[u32],
        bf16: bool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>> {
        let d = self.cfg.dims.d_model;
        checkpoint(cancelled)?;
        ensure!(!cols.is_empty(), "no CTC classes");
        ensure!(
            cols.iter().all(|&c| (c as usize) < self.cfg.vocab),
            "invalid CTC class ID"
        );
        ensure!(d.is_multiple_of(2), "classifier rows");
        let kc = cols.len();
        let idx =
            Tensor::from_bytes(ctx, bytemuck::cast_slice(cols), &[kc], DType::U32)?;
        let wsel = Tensor::uninit(ctx, &[kc * d], DType::F16)?;
        let bias_all =
            self.classifier.b.as_ref().context("classifier bias")?.to_f32()?;
        let bias: Vec<f32> = cols.iter().map(|&c| bias_all[c as usize]).collect();
        let bias_t = Tensor::from_f32(ctx, &bias, &[kc])?;
        const CHUNK: usize = 8192;
        let rows = ev.frames.min(CHUNK);
        let logits = Tensor::uninit(ctx, &[rows * kc], DType::F32)?;
        let mut out = Vec::with_capacity(ev.frames * kc);
        run_windows((0..ev.frames).step_by(CHUNK), cancelled, |first| {
            let n = (ev.frames - first).min(CHUNK);
            let pass = ctx.begin()?;
            if first == 0 {
                k::gather_rows(
                    ctx,
                    &pass,
                    &self.classifier.w,
                    self.cfg.vocab,
                    &idx,
                    &wsel,
                    kc,
                    d / 2,
                )?;
            }
            let x = ev.h16.view(first * d, &[n * d])?;
            let e = Epilogue::bias(&bias_t);
            k::gemm_f16(
                ctx,
                &pass,
                &x,
                &wsel,
                &logits,
                GemmShape::linear(n, kc, d),
                e,
            )?;
            pass.commit_wait()?;
            checkpoint(cancelled)?;
            let l = logits.view(0, &[n * kc])?.to_f32()?;
            append_emissions(
                &mut out,
                &l,
                &ev.lse[first..first + n],
                kc,
                bf16,
                cancelled,
            )
        })?;
        Ok(out)
    }
}

/// The readback can span millions of class scores even for a single pass.
fn append_emissions(
    out: &mut Vec<f32>,
    logits: &[f32],
    lse: &[f32],
    columns: usize,
    bf16: bool,
    cancelled: &dyn Fn() -> bool,
) -> Result<()> {
    for (f, row) in logits.chunks_exact(columns).enumerate() {
        if f.is_multiple_of(128) {
            checkpoint(cancelled)?;
        }
        let norm = lse[f];
        out.extend(
            row.iter().map(|&x| if bf16 { bf16_round(x - norm) } else { x - norm }),
        );
    }
    Ok(())
}

/// Rounds to bfloat16, nearest even; infinities and NaN unchanged
/// (`bf16_round`).
pub fn bf16_round(v: f32) -> f32 {
    let bits = v.to_bits();
    if bits & 0x7f80_0000 == 0x7f80_0000 {
        return v;
    }
    f32::from_bits((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) & 0xffff_0000)
}

#[cfg(test)]
#[path = "../../tests/unit/nemotron_transcribe/pee.rs"]
mod tests;
