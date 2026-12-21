//! Standalone Graph IR execution engine for GLM 5.3 Flash (`glm5-next` GGUF
//! and `glm5_next` oMLX / MLX safetensors), driven directly by a validated
//! [`ModelGraphSpec`].
//!
//! This module drives Lily's native GLM 5.3 Vulkan kernels directly from
//! [`ModelGraphSpec`] and [`crate::glm53::config::Config`] metadata with zero
//! dependency on `crate::glm53::Glm53Model` or `crate::glm53::engine::*`.
//!
//! All fast paths from the dedicated GLM 5.3 backend are preserved verbatim:
//! - Zero-copy `gguf::Mapped::map` weight loading for GGUF checkpoints and
//!   direct `QWeight::from_mlx` loading via [`crate::glm53::mlx::MlxReader`]
//!   for oMLX / MLX safetensors directories (zero GGUF repacking).
//! - F32 activations, 4-stream mHC (`glm53::hc_post_mix`, `hc_pre2`, `hc_mean`),
//!   `glm53::kda` (which takes `kda_wy` at `m > 32` without a snapshot),
//!   absorbed GLM DSA (`gemv_with_chunked` / `gemm_with` for `k_b` / `v_b`,
//!   `DsaScratch::sessions` for multi-session decode batches, and
//!   `glm53::dsa_attend` with `5..=8` row chunking onto SIMT `m <= 4` so verify
//!   rows stay bit-exact against 1-row decode).
//! - MoE FFN (`glm53::router_topk`, `deepseek4::x_f16_iq2` +
//!   `glm53::moe_gate_up_xh` for `IQ2_XXS` at `m <= MAX_ROWS`,
//!   `glm53::moe_grouped_dot` for GGUF prefill, and `glm53::moe_down` fused
//!   with the shared expert output).
//! - Projection dispatch via `gemv_sets_chunked` (`GemvMode::Standard`) for
//!   `m <= MAX_ROWS`, shared `glm53::to_bf16` + `glm53::gemm_bx` when
//!   `m > MAX_ROWS` and `ctx.matrix_units()` holds, and `glm53::gemm_bf16_m8` /
//!   `glm53::gemm` (`sgemm_m8` on M4).
//! - [`PREFILL_CHUNK`] = 2048 with 1-layer-per-pass prefill pipelining (max 2
//!   passes in flight) and the 4-cut decode/verify pass schedule
//!   (`[0, 2, n/3, 2n/3]`).
//! - Continuous batching via [`crate::engine::rows::{BatchScratch, Layout}`],
//!   recurrent-state persistence with single-allocation `blit_tensors`
//!   snapshots/restores, Linux `-mu{}-m8{}` checkpoint-id gating, and memory
//!   accounting matching `Glm53Model`.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::io::Read;
use std::path::Path;
use std::rc::Rc;

use anyhow::{Context as _, Result, bail, ensure};
use half::bf16;

use crate::engine::cache::{blit_tensors, host_copy};
use crate::engine::{
    CountsSlot, PrefixVisitor, Segment, checkpoint, expect_layout_end, rows, scheduling,
};
use crate::gguf::{GgmlType, Gguf, Mapped};
use crate::glm53::config::{ARCH as GLM53_ARCH, Config, LayerKind};
use crate::glm53::mlx::{MlxReader, dir_checkpoint_id};
use crate::glm53::{schema, tokenizer};
use crate::graph_ir::spec::{ModelGraphSpec, strip_weight_suffix};
use crate::kernels::glm53::{
    self as k, GemvLayout, KdaInputs, KdaParams, PoolParams, QWeight, Rows,
};
use crate::kernels::projection::{gemv_sets_chunked, gemv_with_chunked, row_chunks};
use crate::kernels::sample::SamplerScratch;
use crate::metal::{Buffer, ComputePass, GpuBuffer, MetalContext, PendingPass};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};

/// Accepted `arch_family` name for HuggingFace / oMLX GLM 5.3 Flash specs.
const GLM53_ARCH_MLX: &str = "glm5_next";

/// Prompt prefill chunk size (projections on the matrix units).
pub(crate) const PREFILL_CHUNK: usize = 2048;

/// Maximum verify / exact-GEMV rows one decode or verify step takes without
/// switching to the prefill GEMM/MoE path (`8` rows).
pub(crate) const MAX_ROWS: usize = k::GEMV_MAX_ROWS_WIDE;

/// Fails if any token id is outside the model vocabulary.
fn check_tokens(tokens: &[u32], vocab: usize) -> Result<()> {
    if let Some(&t) = tokens.iter().find(|&&t| t as usize >= vocab) {
        bail!("token id {t} is outside the vocabulary of {vocab}");
    }
    Ok(())
}

/// Writes `words` to the start of a U32 GPU tensor and zeroes the tail.
fn write_words(t: &Tensor, words: &[u32]) -> Result<()> {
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

/// Validates a `ModelGraphSpec` against a parsed GLM 5.3 Flash [`Config`].
fn validate_spec_against_config(spec: &ModelGraphSpec, cfg: &Config) -> Result<()> {
    ensure!(
        spec.arch_family == GLM53_ARCH || spec.arch_family == GLM53_ARCH_MLX,
        "Glm53GraphExec expected arch_family {GLM53_ARCH:?} or {GLM53_ARCH_MLX:?}, got {:?}",
        spec.arch_family
    );
    ensure!(
        spec.dims.num_layers == cfg.n_trunk || spec.dims.num_layers == cfg.n_layer,
        "spec num_layers {} does not match GLM 5.3 trunk {} or total {}",
        spec.dims.num_layers,
        cfg.n_trunk,
        cfg.n_layer
    );
    ensure!(
        spec.layer_schedule.len() == spec.dims.num_layers,
        "spec layer_schedule len {} does not match num_layers {}",
        spec.layer_schedule.len(),
        spec.dims.num_layers
    );
    ensure!(
        spec.dims.hidden_size == cfg.hidden && spec.dims.vocab_size == cfg.vocab,
        "spec dims (hidden={}, vocab={}) do not match GLM 5.3 (hidden={}, vocab={})",
        spec.dims.hidden_size,
        spec.dims.vocab_size,
        cfg.hidden,
        cfg.vocab
    );
    ensure!(
        spec.dims.num_attention_heads == cfg.n_head,
        "spec num_attention_heads {} does not match GLM 5.3 {}",
        spec.dims.num_attention_heads,
        cfg.n_head
    );
    Ok(())
}

/// Element counts of every recurrent state tensor, in fixed snapshot order.
fn recurrent_shapes(cfg: &Config) -> impl Iterator<Item = usize> + '_ {
    cfg.kinds.iter().flat_map(|kind| match kind {
        LayerKind::Kda => [
            3 * (cfg.kda_conv - 1) * cfg.kda_projection(),
            cfg.kda_heads * cfg.kda_dim * cfg.kda_dim,
        ],
        LayerKind::Dsa => [4 * cfg.indexer_dim; 2],
    })
}

/// GPU bytes of one session's caches, recurrent state, and `checkpoints`
/// snapshots of the recurrent state (matching `crate::glm53::engine`).
fn session_size(cfg: &Config, capacity: usize, checkpoints: usize) -> Option<u64> {
    let c = (capacity.max(4) as u128).next_multiple_of(4);
    let recurrent = 4 * recurrent_shapes(cfg).sum::<usize>() as u128;
    let dsa = cfg.kinds.iter().filter(|&&k| k == LayerKind::Dsa).count() as u128;
    let prefix = 2 * dsa * (c * cfg.kv_lora as u128 + c / 4 * cfg.indexer_dim as u128);
    let scores = 4 * PREFILL_CHUNK as u128 * (c / 4 + 1);
    u64::try_from(
        recurrent.checked_mul(checkpoints as u128 + 1)?.checked_add(prefix + scores)?,
    )
    .ok()
}

/// Single-weight chunked exact GEMV helper.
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

/// Loads a 3D per-head MLX projection (`embed_q` = `[H, kv_lora, key_dim]` or
/// `unembed_out` = `[H, value_dim, kv_lora]`), transposing the last two dims
/// per head if an unquantized checkpoint stores them swapped.
fn mlx_head_3d(
    r: &mut MlxReader<'_>,
    base: &str,
    heads: usize,
    rows_per_head: usize,
    cols: usize,
) -> Result<QWeight> {
    let w_name = format!("{base}.weight");
    if r.has(&format!("{base}.scales")) {
        return r.qweight(base, cols, heads * rows_per_head);
    }
    let wm = r.meta(&w_name)?;
    if wm.shape == [heads, rows_per_head, cols]
        || wm.shape == [heads * rows_per_head, cols]
    {
        return r.qweight(base, cols, heads * rows_per_head);
    }
    if wm.shape == [heads, cols, rows_per_head] {
        let (_s, vals) = r.read_as_f32_vec(&w_name)?;
        let mut out = vec![0u16; heads * rows_per_head * cols];
        for h in 0..heads {
            let src_base = h * cols * rows_per_head;
            let dst_base = h * rows_per_head * cols;
            for row in 0..rows_per_head {
                for col in 0..cols {
                    out[dst_base + row * cols + col] =
                        bf16::from_f32(vals[src_base + col * rows_per_head + row])
                            .to_bits();
                }
            }
        }
        let t = r.alloc_bytes(
            bytemuck::cast_slice(&out),
            &[heads * rows_per_head * cols],
            DType::BF16,
        )?;
        return QWeight::new(t, GgmlType::Bf16, cols, heads * rows_per_head);
    }
    bail!(
        "{w_name}: unexpected shape {:?} (expected [{heads}, {rows_per_head}, {cols}] or transposed)",
        wm.shape
    );
}

/// Reads GLM 5.3 `self_attn.conv1d.weight` (`[3 * proj, conv]`) and splits it
/// into `(q_conv, k_conv, v_conv)` F32 tensors on the GPU.
fn mlx_kda_conv(
    r: &mut MlxReader<'_>,
    name: &str,
    proj: usize,
    conv: usize,
) -> Result<(Tensor, Tensor, Tensor)> {
    let (_shape, vals) = r.read_as_f32_vec(name)?;
    let per = proj * conv;
    ensure!(
        vals.len() == 3 * per,
        "{name}: {} elements, expected 3 * {proj} * {conv} = {}",
        vals.len(),
        3 * per
    );
    let q = r.alloc_f32(&vals[0..per], &[per])?;
    let k = r.alloc_f32(&vals[per..2 * per], &[per])?;
    let v = r.alloc_f32(&vals[2 * per..3 * per], &[per])?;
    Ok((q, k, v))
}

struct HcW {
    fn_w: QWeight,
    scale: Tensor,
    base: Tensor,
}

struct KdaW {
    q: QWeight,
    k: QWeight,
    v: QWeight,
    f_a: QWeight,
    f_b: QWeight,
    beta: QWeight,
    g_a: QWeight,
    g_b: QWeight,
    out: QWeight,
    q_conv: Tensor,
    k_conv: Tensor,
    v_conv: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    o_norm: Tensor,
}

struct IndexerW {
    q_b: QWeight,
    k: QWeight,
    proj: QWeight,
    gate: QWeight,
    norm_w: Tensor,
    norm_b: Tensor,
    ape: Tensor,
}

struct DsaW {
    q_a: QWeight,
    q_a_norm: Tensor,
    q_b: QWeight,
    kv_a: QWeight,
    kv_a_norm: Tensor,
    k_b: QWeight,
    v_b: QWeight,
    out: QWeight,
    indexer: Option<IndexerW>,
}

enum AttnW {
    Kda(KdaW),
    Dsa(DsaW),
}

enum FfnW {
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

struct LayerW {
    attn_norm: Tensor,
    ffn_norm: Tensor,
    hc: Option<[HcW; 2]>,
    attn: AttnW,
    ffn: FfnW,
}

/// Which rows' logits a forward step computes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Logits {
    None,
    Last,
    All,
}

/// One contiguous run of rows belonging to a single session inside a packed
/// activation tensor.
#[derive(Clone, Copy)]
struct ExecRun<'a> {
    state: &'a Glm53GraphState,
    offset: usize,
    len: usize,
}

impl ExecRun<'_> {
    /// Returns the original buffer when `offset == 0`, otherwise a view at
    /// `offset * width` of length `len * width`.
    fn packed<'a>(&self, t: &'a Tensor, width: usize) -> Result<Cow<'a, Tensor>> {
        if self.offset == 0 {
            Ok(Cow::Borrowed(t))
        } else {
            Ok(Cow::Owned(t.view(self.offset * width, &[self.len * width])?))
        }
    }
}

/// Packed run layout decoupled from `crate::engine::rows::Layout` so both
/// `rows::DeviceGraph` and direct `encode_batch` callers share one encoder.
struct ExecLayout<'a> {
    runs: Vec<ExecRun<'a>>,
    total_len: usize,
    sessions: bool,
}

impl<'a> ExecLayout<'a> {
    fn sequence(state: &'a Glm53GraphState, len: usize) -> Self {
        Self {
            runs: vec![ExecRun { state, offset: 0, len }],
            total_len: len,
            sessions: false,
        }
    }

    fn from_rows_layout(layout: &rows::Layout<'a, Glm53GraphState>) -> Self {
        let sessions = matches!(layout, rows::Layout::Sessions(_));
        let runs: Vec<ExecRun<'a>> = layout
            .runs()
            .map(|r| ExecRun { state: r.state, offset: r.offset, len: r.len })
            .collect();
        let total_len = layout.len();
        Self { runs, total_len, sessions }
    }
}

/// Standalone GLM 5.3 Flash execution engine driven by a validated
/// [`ModelGraphSpec`].
pub(crate) struct Glm53GraphExec {
    cfg: Config,
    checkpoint_id: String,
    mapped: Option<Mapped>,
    extra_buffers: Vec<Buffer>,
    stop_ids: Vec<u32>,
    layers: Vec<LayerW>,
    embed: QWeight,
    output: QWeight,
    output_norm: Tensor,
    prefill_rows: usize,
    verify_max_rows: usize,
    context_cap: usize,
}

impl Glm53GraphExec {
    /// Opens and zero-copy maps a GLM 5.3 Flash GGUF checkpoint using the
    /// validated [`ModelGraphSpec`].
    pub(crate) fn load_gguf(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
    ) -> Result<Self> {
        let cfg = Config::from_gguf(gguf)?;
        validate_spec_against_config(spec, &cfg)?;
        schema::validate(gguf, &cfg)?;
        let generation = checkpoint::file_generation(&gguf.path)?;
        let mapped = Mapped::map(ctx, gguf)?;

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

        let embed_name =
            resolve_tensor_name(gguf, &spec.embeddings.embed_tokens, "embed_tokens")?;
        let embed = mapped.q(&embed_name)?;
        let output_name = match &spec.embeddings.lm_head {
            Some(raw) => resolve_tensor_name(gguf, raw, "lm_head")?,
            None => "output.weight".to_string(),
        };
        let output = mapped.q(&output_name)?;
        let output_norm_name =
            resolve_tensor_name(gguf, &spec.embeddings.final_norm, "final_norm")?;
        let output_norm = mapped.f32(&output_norm_name)?;

        let context_cap = max_seq.max(1).min(cfg.context_length);
        let checkpoint_id = checkpoint::checkpoint_identity(gguf, &generation)?;
        #[cfg(target_os = "linux")]
        let checkpoint_id =
            format!("{checkpoint_id}-mu{}-m8{}", ctx.matrix_units(), ctx.matrix8_f16());
        let stop_ids = tokenizer::stop_ids(gguf).unwrap_or_else(|_| {
            if spec.dims.eos_token_ids.is_empty() {
                vec![cfg.eos, cfg.eot, cfg.eom]
            } else {
                spec.dims.eos_token_ids.clone()
            }
        });

        Ok(Self {
            cfg,
            checkpoint_id,
            mapped: Some(mapped),
            extra_buffers: Vec::new(),
            stop_ids,
            layers,
            embed,
            output,
            output_norm,
            prefill_rows: PREFILL_CHUNK,
            verify_max_rows: MAX_ROWS,
            context_cap,
        })
    }

    /// Opens a GLM 5.3 Flash oMLX / MLX safetensors checkpoint directory
    /// directly via [`MlxReader`] and `QWeight::from_mlx` with zero GGUF
    /// repacking.
    #[allow(dead_code)]
    pub(crate) fn load_mlx(
        ctx: &MetalContext,
        dir: &Path,
        spec: &ModelGraphSpec,
        max_seq: usize,
    ) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let cfg_bytes = std::fs::read(&cfg_path)
            .with_context(|| format!("reading {}", cfg_path.display()))?;
        let cfg_val: serde_json::Value = serde_json::from_slice(&cfg_bytes)
            .with_context(|| format!("parsing {}", cfg_path.display()))?;
        let cfg = Config::from_config_json(&cfg_val)?;
        validate_spec_against_config(spec, &cfg)?;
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
            embed.mlx.is_some() || embed.ty == GgmlType::Q8_0,
            "GLM-5.3 MLX checkpoint {model_prefix}embed_tokens must be MLX-quantized \
             (got unquantized {:?})",
            embed.ty
        );
        let output = r.qweight(lm_head_base, h, cfg.vocab)?;
        let output_norm =
            r.tensor_f32(&format!("{model_prefix}norm.weight"), Some(h))?;

        let kda_proj = cfg.kda_projection();
        let hq = cfg.n_head * cfg.key_dim;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let p = format!("{model_prefix}layers.{il}.");
            let attn_norm =
                r.tensor_f32(&format!("{p}input_layernorm.weight"), Some(h))?;
            let ffn_norm =
                r.tensor_f32(&format!("{p}post_attention_layernorm.weight"), Some(h))?;
            let hc = if il < cfg.n_trunk {
                let side = |r: &mut MlxReader<'_>, kind: &str| -> Result<HcW> {
                    let hp = format!("{p}{kind}_hc");
                    Ok(HcW {
                        fn_w: r.hc_fn(
                            &format!("{hp}.fn"),
                            cfg.hc_dim(),
                            cfg.hc_mix(),
                        )?,
                        scale: r.hc_vec(&format!("{hp}.scale"), 3)?,
                        base: r.hc_vec(&format!("{hp}.base"), cfg.hc_mix())?,
                    })
                };
                Some([side(&mut r, "attn")?, side(&mut r, "ffn")?])
            } else {
                None
            };
            let attn = match cfg.kinds[il] {
                LayerKind::Kda => {
                    let sa = format!("{p}self_attn");
                    let (q_conv, k_conv, v_conv) = mlx_kda_conv(
                        &mut r,
                        &format!("{sa}.conv1d.weight"),
                        kda_proj,
                        cfg.kda_conv,
                    )?;
                    AttnW::Kda(KdaW {
                        q: r.qweight(&format!("{sa}.q_proj"), h, kda_proj)?,
                        k: r.qweight(&format!("{sa}.k_proj"), h, kda_proj)?,
                        v: r.qweight(&format!("{sa}.v_proj"), h, kda_proj)?,
                        f_a: r.qweight(
                            &format!("{sa}.forget_gate.f_a_proj"),
                            h,
                            cfg.kda_dim,
                        )?,
                        f_b: r.qweight(
                            &format!("{sa}.forget_gate.f_b_proj"),
                            cfg.kda_dim,
                            kda_proj,
                        )?,
                        beta: r.qweight(&format!("{sa}.b_proj"), h, cfg.kda_heads)?,
                        g_a: r.qweight(&format!("{sa}.g_a_proj"), h, cfg.kda_dim)?,
                        g_b: r.qweight(
                            &format!("{sa}.g_b_proj"),
                            cfg.kda_dim,
                            kda_proj,
                        )?,
                        out: r.qweight(&format!("{sa}.o_proj"), kda_proj, h)?,
                        q_conv,
                        k_conv,
                        v_conv,
                        a_log: r.tensor_f32(
                            &format!("{sa}.forget_gate.A_log"),
                            Some(cfg.kda_heads),
                        )?,
                        dt_bias: r.tensor_f32(
                            &format!("{sa}.forget_gate.dt_bias"),
                            Some(kda_proj),
                        )?,
                        o_norm: r.tensor_f32(
                            &format!("{sa}.o_norm.weight"),
                            Some(cfg.kda_dim),
                        )?,
                    })
                }
                LayerKind::Dsa => {
                    let sa = format!("{p}self_attn");
                    let indexer = if il < cfg.n_trunk {
                        let ix = format!("{sa}.indexer");
                        let ape_base = format!("{ix}.index_kpool_compress_ape");
                        let ape_name = if r.has(&format!("{ape_base}.weight")) {
                            format!("{ape_base}.weight")
                        } else {
                            ape_base
                        };
                        Some(IndexerW {
                            q_b: r.qweight(
                                &format!("{ix}.wq_b"),
                                cfg.q_lora,
                                cfg.indexer_heads * cfg.indexer_dim,
                            )?,
                            k: r.qweight(&format!("{ix}.wk"), h, cfg.indexer_dim)?,
                            proj: r.qweight(
                                &format!("{ix}.weights_proj"),
                                h,
                                cfg.indexer_heads,
                            )?,
                            gate: r.qweight(
                                &format!("{ix}.index_kpool_compress_gate"),
                                h,
                                cfg.indexer_dim,
                            )?,
                            norm_w: r.tensor_f32(
                                &format!("{ix}.k_norm.weight"),
                                Some(cfg.indexer_dim),
                            )?,
                            norm_b: r.tensor_f32(
                                &format!("{ix}.k_norm.bias"),
                                Some(cfg.indexer_dim),
                            )?,
                            ape: r.tensor_bf16(
                                &ape_name,
                                cfg.indexer_pool * cfg.indexer_dim,
                            )?,
                        })
                    } else {
                        None
                    };
                    AttnW::Dsa(DsaW {
                        q_a: r.qweight(&format!("{sa}.q_a_proj"), h, cfg.q_lora)?,
                        q_a_norm: r.tensor_f32(
                            &format!("{sa}.q_a_layernorm.weight"),
                            Some(cfg.q_lora),
                        )?,
                        q_b: r.qweight(&format!("{sa}.q_b_proj"), cfg.q_lora, hq)?,
                        kv_a: r.qweight(
                            &format!("{sa}.kv_a_proj_with_mqa"),
                            h,
                            cfg.kv_lora,
                        )?,
                        kv_a_norm: r.tensor_f32(
                            &format!("{sa}.kv_a_layernorm.weight"),
                            Some(cfg.kv_lora),
                        )?,
                        k_b: mlx_head_3d(
                            &mut r,
                            &format!("{sa}.embed_q"),
                            cfg.n_head,
                            cfg.kv_lora,
                            cfg.key_dim,
                        )?,
                        v_b: mlx_head_3d(
                            &mut r,
                            &format!("{sa}.unembed_out"),
                            cfg.n_head,
                            cfg.value_dim,
                            cfg.kv_lora,
                        )?,
                        out: r.qweight(
                            &format!("{sa}.o_proj"),
                            cfg.n_head * cfg.value_dim,
                            h,
                        )?,
                        indexer,
                    })
                }
            };
            let ffn = if cfg.is_moe(il) {
                let mp = format!("{p}mlp");
                FfnW::Moe {
                    router: r.qweight(&format!("{mp}.gate"), h, cfg.n_expert)?,
                    bias: r.tensor_f32(
                        &format!("{mp}.gate.e_score_correction_bias"),
                        Some(cfg.n_expert),
                    )?,
                    gate: r.qweight(
                        &format!("{mp}.switch_mlp.gate_proj"),
                        h,
                        cfg.n_expert * cfg.ff_expert,
                    )?,
                    up: r.qweight(
                        &format!("{mp}.switch_mlp.up_proj"),
                        h,
                        cfg.n_expert * cfg.ff_expert,
                    )?,
                    down: r.qweight(
                        &format!("{mp}.switch_mlp.down_proj"),
                        cfg.ff_expert,
                        cfg.n_expert * h,
                    )?,
                    sh_gate: r.qweight(
                        &format!("{mp}.shared_experts.gate_proj"),
                        h,
                        cfg.ff_expert,
                    )?,
                    sh_up: r.qweight(
                        &format!("{mp}.shared_experts.up_proj"),
                        h,
                        cfg.ff_expert,
                    )?,
                    sh_down: r.qweight(
                        &format!("{mp}.shared_experts.down_proj"),
                        cfg.ff_expert,
                        h,
                    )?,
                }
            } else {
                let mp = format!("{p}mlp");
                FfnW::Dense {
                    gate: r.qweight(&format!("{mp}.gate_proj"), h, cfg.ff_dense)?,
                    up: r.qweight(&format!("{mp}.up_proj"), h, cfg.ff_dense)?,
                    down: r.qweight(&format!("{mp}.down_proj"), cfg.ff_dense, h)?,
                }
            };
            layers.push(LayerW { attn_norm, ffn_norm, hc, attn, ffn });
        }

        let context_cap = max_seq.max(1).min(cfg.context_length);
        let checkpoint_id = dir_checkpoint_id(dir, &cfg_bytes)?;
        #[cfg(target_os = "linux")]
        let checkpoint_id =
            format!("{checkpoint_id}-mu{}-m8{}", ctx.matrix_units(), ctx.matrix8_f16());
        let stop_ids = if spec.dims.eos_token_ids.is_empty() {
            vec![cfg.eos, cfg.eot, cfg.eom]
        } else {
            spec.dims.eos_token_ids.clone()
        };

        Ok(Self {
            cfg,
            checkpoint_id,
            mapped: None,
            extra_buffers: r.buffers,
            stop_ids,
            layers,
            embed,
            output,
            output_norm,
            prefill_rows: PREFILL_CHUNK,
            verify_max_rows: MAX_ROWS,
            context_cap,
        })
    }

    /// Model configuration parsed from the GGUF or `config.json`.
    #[allow(dead_code)]
    pub(crate) fn config(&self) -> &Config {
        &self.cfg
    }

    /// Maximum sequence length served by this executor.
    #[allow(dead_code)]
    pub(crate) fn max_seq(&self) -> usize {
        self.context_cap
    }

    /// Maximum sequence length served by this executor (alias matching
    /// `Gemma4GraphExec::context_cap`).
    pub(crate) fn context_cap(&self) -> usize {
        self.context_cap
    }

    /// Vocabulary size.
    pub(crate) fn vocab_size(&self) -> usize {
        self.cfg.vocab
    }

    /// Stop / EOS token IDs.
    pub(crate) fn eos_token_ids(&self) -> Vec<u32> {
        self.stop_ids.clone()
    }

    /// Prompt prefill chunk size.
    pub(crate) fn prefill_rows(&self) -> usize {
        self.prefill_rows
    }

    /// Maximum exact-GEMV / verify row width.
    #[allow(dead_code)]
    pub(crate) fn verify_max_rows(&self) -> usize {
        self.verify_max_rows
    }

    /// Allocates a new session state sized for `capacity` tokens.
    pub(crate) fn new_state(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Glm53GraphState> {
        let max_capacity =
            (self.context_cap + self.verify_max_rows).min(self.cfg.context_length);
        let cap = capacity.max(4).min(max_capacity);
        Glm53GraphState::new(ctx, &self.cfg, cap, max_capacity)
    }

    /// Allocates reusable scratch buffers sized for `exec` (independent of
    /// `capacity`, since `pool_scores` lives on each session state).
    pub(crate) fn new_scratch(
        &self,
        ctx: &MetalContext,
        _capacity: usize,
    ) -> Result<Glm53GraphScratch> {
        Glm53GraphScratch::new(ctx, &self.cfg)
    }

    /// Allocates a continuous-batching scratch wrapper for `rows::DeviceGraph`.
    pub(crate) fn new_batch_scratch(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Glm53GraphBatchScratch> {
        Glm53GraphBatchScratch::new(ctx, self, capacity)
    }

    fn buffer_slice(&self) -> &[Buffer] {
        match &self.mapped {
            Some(m) => m.buffers.as_slice(),
            None => self.extra_buffers.as_slice(),
        }
    }

    /// Borrowed references to every mapped or uploaded GPU weight buffer.
    #[allow(dead_code)]
    pub(crate) fn weight_buffers(&self) -> Vec<&GpuBuffer> {
        self.buffer_slice().iter().map(Rc::as_ref).collect()
    }

    /// Owned `Rc` handles to every mapped or uploaded GPU weight buffer (for
    /// `MemoryPolicy::weight_buffers`).
    pub(crate) fn weight_buffer_handles(&self) -> Vec<Buffer> {
        self.buffer_slice().to_vec()
    }

    /// F16 latent rows plus the trunk's F16 pooled keys per four tokens.
    pub(crate) fn bytes_per_token(&self) -> usize {
        let dsa = self.cfg.kinds.iter().filter(|k| **k == LayerKind::Dsa).count();
        dsa * self.cfg.kv_lora * 2
            + dsa.saturating_sub(1) * self.cfg.indexer_dim * 2 / 4
    }

    /// Total GPU bytes for one session of `capacity` tokens with `checkpoints`
    /// recurrent-state snapshots.
    pub(crate) fn session_bytes(&self, capacity: usize, checkpoints: usize) -> usize {
        session_size(&self.cfg, capacity, checkpoints)
            .and_then(|b| usize::try_from(b).ok())
            .unwrap_or(usize::MAX)
    }

    /// Peak memory reserve required when rotating sessions up to `max_seq`
    /// (matching `crate::engine::memory::compressed_peak`).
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
        let Some(capacity) =
            max_seq.max(64).checked_next_multiple_of(4).and_then(|c| c.checked_mul(2))
        else {
            return usize::MAX;
        };
        let Some(live) = session_size(&self.cfg, capacity, checkpoints) else {
            return usize::MAX;
        };
        let Some(scores) =
            (capacity as u64 / 4 + 1).checked_mul(4 * self.prefill_rows as u64)
        else {
            return usize::MAX;
        };
        live.checked_add(scores)
            .and_then(|b| usize::try_from(b).ok())
            .unwrap_or(usize::MAX)
    }

    /// Maximum rows allowed in a continuous-batching pass.
    pub(crate) fn max_batch_rows(&self) -> usize {
        self.verify_max_rows.min(scheduling::DEFAULT_MAX_BATCH)
    }

    /// Persistence format tag binding disk snapshots to this checkpoint and
    /// prefill geometry (matching `crate::glm53::engine`).
    pub(crate) fn persistence_format(&self) -> String {
        checkpoint::tag("glm53", &self.checkpoint_id, (self.prefill_rows, false))
    }

    /// Reads a serialized [`Glm53GraphSnapshot`] from `r`, validating position
    /// bounds and trailing EOF against this model's geometry.
    pub(crate) fn read_snapshot(
        &self,
        ctx: &MetalContext,
        r: &mut dyn Read,
    ) -> Result<Glm53GraphSnapshot> {
        let pos = checkpoint::read_position(r, self.cfg.context_length)?;
        let tensors = recurrent_shapes(&self.cfg)
            .map(|n| checkpoint::read_tensor(ctx, r, n, DType::F32))
            .collect::<Result<_>>()?;
        expect_layout_end(r, "GLM53 graph snapshot")?;
        Ok(Glm53GraphSnapshot { pos, tensors })
    }

    /// Begins a concurrent compute pass (or serial pass when
    /// `LILY_GLM53_SERIAL` is set).
    fn begin<'c>(&self, ctx: &'c MetalContext) -> Result<ComputePass<'c>> {
        static SERIAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *SERIAL.get_or_init(|| std::env::var_os("LILY_GLM53_SERIAL").is_some()) {
            ctx.begin()
        } else {
            ctx.begin_concurrent()
        }
    }

    /// Feeds prompt `tokens` in chunks of [`PREFILL_CHUNK`] (using 1-layer
    /// prefill pass pipelining with max 2 passes in flight). Returns the last
    /// row's logits when `logits` is true.
    pub(crate) fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut Glm53GraphState,
        scratch: &mut Glm53GraphScratch,
        tokens: &[u32],
        logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        ensure!(!tokens.is_empty(), "empty GLM 5.3 graph prefill");
        check_tokens(tokens, self.cfg.vocab)?;
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        let n_chunks = tokens.len().div_ceil(self.prefill_rows);
        for (i, chunk) in tokens.chunks(self.prefill_rows).enumerate() {
            scratch.stage_tokens(chunk)?;
            let want =
                if logits && i + 1 == n_chunks { Logits::Last } else { Logits::None };
            self.run_rows(ctx, state, scratch, chunk.len(), want, None, |_| Ok(()))?;
            state.pos += chunk.len();
        }
        if logits { Ok(Some(scratch.logits_last.to_f32()?)) } else { Ok(None) }
    }

    /// Runs a single synchronous decode step for `token`, advances `state.pos`,
    /// and returns the resulting vocab-sized F32 logits vector.
    #[allow(dead_code)]
    pub(crate) fn decode_step(
        &self,
        ctx: &MetalContext,
        state: &mut Glm53GraphState,
        scratch: &mut Glm53GraphScratch,
        token: u32,
    ) -> Result<Vec<f32>> {
        check_tokens(&[token], self.cfg.vocab)?;
        state.ensure_capacity(ctx, state.pos + 1)?;
        scratch.stage_tokens(&[token])?;
        self.run_rows(ctx, state, scratch, 1, Logits::Last, None, |_| Ok(()))?;
        state.pos += 1;
        scratch.logits_last.to_f32()
    }

    /// Encodes a single-token decode step reading the input token ID from GPU
    /// buffer `token_buf` and writing vocab-sized F32 logits into `out_logits`,
    /// returning the open [`ComputePass`] so callers can append GPU sampling
    /// before ending/committing.
    pub(crate) fn encode_decode_pass<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Glm53GraphState,
        scratch: &Glm53GraphScratch,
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
        let pass = self.begin(ctx)?;
        let layout = ExecLayout::sequence(state, 1);
        self.encode_rows(
            ctx,
            &pass,
            &layout,
            scratch,
            token_buf,
            Logits::Last,
            Some(out_logits),
            0..self.cfg.n_trunk,
        )?;
        Ok(pass)
    }

    /// Encodes and commits a pipelined single-token GPU decode step reading
    /// from `token_buf` and writing logits into `out_logits`.
    #[allow(dead_code)]
    pub(crate) fn encode_decode_step<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Glm53GraphState,
        scratch: &Glm53GraphScratch,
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
        batch_scratch: &Glm53GraphBatchScratch,
        layout: rows::Layout<'_, Glm53GraphState>,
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
        batch_scratch: &Glm53GraphBatchScratch,
        runs: Vec<(&Glm53GraphState, usize, usize)>,
        total_len: usize,
        sessions: bool,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let exec_layout = ExecLayout {
            runs: runs
                .into_iter()
                .map(|(state, offset, len)| ExecRun { state, offset, len })
                .collect(),
            total_len,
            sessions,
        };
        self.encode_exec_layout(ctx, batch_scratch, &exec_layout, ids)
    }

    fn encode_exec_layout<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Glm53GraphBatchScratch,
        exec_layout: &ExecLayout<'_>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let sc = &batch_scratch.scratch;
        ensure!(
            exec_layout.total_len <= self.verify_max_rows,
            "batched GLM 5.3 step of {} rows exceeds max {}",
            exec_layout.total_len,
            self.verify_max_rows
        );
        for run in &exec_layout.runs {
            ensure!(
                run.state.pos + run.len <= run.state.capacity,
                "batched GLM 5.3 step exceeds session cache capacity"
            );
        }
        let pass = self.begin(ctx)?;
        pass.set_label("glm53 graph batch");
        self.encode_rows(
            ctx,
            &pass,
            exec_layout,
            sc,
            ids,
            Logits::All,
            None,
            0..self.cfg.n_trunk,
        )?;
        Ok(pass)
    }

    /// Encodes and commits a continuous batch of 1-token decode rows across
    /// `states` with the corresponding host `tokens`, returning the in-flight
    /// [`PendingPass`]. Logits are written to `batch_scratch.buffers().logits`.
    #[allow(dead_code)]
    pub(crate) fn encode_batch<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Glm53GraphBatchScratch,
        states: &mut [&mut Glm53GraphState],
        tokens: &[u32],
    ) -> Result<PendingPass<'c>> {
        let n = states.len();
        ensure!(n == tokens.len(), "batch states ({n}) != tokens ({})", tokens.len());
        ensure!(
            (1..=self.max_batch_rows()).contains(&n),
            "batch of {n} rows exceeds max_batch_rows {}",
            self.max_batch_rows()
        );
        check_tokens(tokens, self.cfg.vocab)?;
        for st in states.iter_mut() {
            st.ensure_capacity(ctx, st.pos + 1)?;
        }
        let sc = &batch_scratch.scratch;
        sc.stage_tokens(tokens)?;
        let runs: Vec<ExecRun<'_>> = states
            .iter()
            .enumerate()
            .map(|(i, st)| ExecRun { state: &**st, offset: i, len: 1 })
            .collect();
        let exec_layout = ExecLayout { runs, total_len: n, sessions: true };
        let pass = self.begin(ctx)?;
        pass.set_label("glm53 graph batch");
        self.encode_rows(
            ctx,
            &pass,
            &exec_layout,
            sc,
            &sc.tokens,
            Logits::All,
            None,
            0..self.cfg.n_trunk,
        )?;
        pass.commit()
    }

    /// Runs `m` rows staged in `sc.tokens` without advancing `st.pos`.
    /// Small steps (`m <= MAX_ROWS`) use the 4-cut pass schedule
    /// (`[0, 2, n/3, 2n/3]`) so the GPU works while the host encodes the rest;
    /// prompt runs pipeline 1 layer per pass with max 2 passes in flight.
    #[allow(clippy::too_many_arguments)]
    fn run_rows(
        &self,
        ctx: &MetalContext,
        st: &Glm53GraphState,
        sc: &Glm53GraphScratch,
        m: usize,
        logits: Logits,
        out_logits: Option<&Tensor>,
        tail: impl FnOnce(&ComputePass<'_>) -> Result<()>,
    ) -> Result<()> {
        ensure!(st.pos + m <= st.capacity, "GLM 5.3 step exceeds cache capacity");
        ensure!((1..=self.prefill_rows).contains(&m), "forward of {m} rows");
        let n = self.cfg.n_trunk;
        let layout = ExecLayout::sequence(st, m);
        if m <= self.verify_max_rows {
            return self
                .run_step_4cut(ctx, &layout, sc, &sc.tokens, logits, out_logits, tail);
        }
        let mut pending: VecDeque<PendingPass<'_>> = VecDeque::new();
        let mut tail = Some(tail);
        for il in 0..n {
            let pass = self.begin(ctx)?;
            self.encode_rows(
                ctx,
                &pass,
                &layout,
                sc,
                &sc.tokens,
                logits,
                out_logits,
                il..il + 1,
            )?;
            // At most two passes in flight: wait for the oldest before
            // submitting a third.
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

    /// 4-cut synchronous step schedule (`[0, 2, n/3, 2n/3]`) matching
    /// `Glm53Model::run_step`.
    #[allow(clippy::too_many_arguments)]
    fn run_step_4cut(
        &self,
        ctx: &MetalContext,
        layout: &ExecLayout<'_>,
        sc: &Glm53GraphScratch,
        tokens: &Tensor,
        logits: Logits,
        out_logits: Option<&Tensor>,
        tail: impl FnOnce(&ComputePass<'_>) -> Result<()>,
    ) -> Result<()> {
        let n = self.cfg.n_trunk;
        let cuts = [0, 2.min(n), n / 3, 2 * n / 3];
        let mut pending = Vec::with_capacity(cuts.len());
        for w in cuts.windows(2) {
            if w[1] > w[0] {
                let pass = self.begin(ctx)?;
                self.encode_rows(
                    ctx,
                    &pass,
                    layout,
                    sc,
                    tokens,
                    logits,
                    out_logits,
                    w[0]..w[1],
                )?;
                pending.push(pass.commit()?);
            }
        }
        let pass = self.begin(ctx)?;
        let last = cuts[cuts.len() - 1].max(cuts[1]);
        self.encode_rows(ctx, &pass, layout, sc, tokens, logits, out_logits, last..n)?;
        tail(&pass)?;
        let r = pass.commit_wait();
        for p in pending {
            p.wait()?;
        }
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rows(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layout: &ExecLayout<'_>,
        sc: &Glm53GraphScratch,
        tokens: &Tensor,
        logits: Logits,
        out_logits: Option<&Tensor>,
        layers: std::ops::Range<usize>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let m = layout.total_len;
        ensure!(layers.end <= cfg.n_trunk, "layers {layers:?}");
        ensure!(
            logits != Logits::All || m <= self.verify_max_rows,
            "logits of {m} rows"
        );
        if layers.start == 0 {
            k::embed(ctx, pass, &self.embed, tokens, &sc.h, m)?;
            pass.memory_barrier()?;
        }
        for il in layers.clone() {
            let l = &self.layers[il];
            let [hc_a, hc_f] = l.hc.as_ref().expect("trunk layer has HC");
            let prev = (il > 0).then_some(&sc.ffn_out);
            self.hc_pre(ctx, pass, sc, hc_a, &l.attn_norm, m, prev)?;
            self.attention(ctx, pass, layout, sc, &l.attn, il)?;
            self.hc_pre(ctx, pass, sc, hc_f, &l.ffn_norm, m, Some(&sc.attn_out))?;
            self.ffn(ctx, pass, sc, &l.ffn, m)?;
        }
        if layers.end < cfg.n_trunk {
            return Ok(());
        }
        k::hc_post(ctx, pass, &sc.h, &sc.ffn_out, &sc.split, &sc.h, m, cfg.hidden)?;
        pass.memory_barrier()?;
        self.encode_head(ctx, pass, sc, m, logits, out_logits)
    }

    /// Projections sharing an input: exact GEMV (`gemv_sets_chunked` /
    /// `GemvMode::Standard`) up to [`MAX_ROWS`], shared `to_bf16` +
    /// `k::gemm_bx` on matrix-unit GPUs, and `k::gemm_bf16_m8` / `k::gemm`
    /// (`sgemm_m8` on M4) beyond.
    fn proj(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        xb: Option<&Tensor>,
        m: usize,
    ) -> Result<()> {
        if m <= self.verify_max_rows {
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
                Some(xb) if k::gemm_bx_takes(w) && ctx.matrix_units() => {
                    k::gemm_bx(ctx, pass, w, xb, y, m)?
                }
                _ if !ctx.matrix_units()
                    && ctx.matrix8_bf16()
                    && w.ty == GgmlType::Bf16 =>
                {
                    k::gemm_bf16_m8(ctx, pass, w, x, y, m)?
                }
                _ => k::gemm(ctx, pass, w, x, y, m)?,
            }
        }
        Ok(())
    }

    /// Rounds `x` (`m` rows of `width`) once to BF16 in `sc.xbf` for prompt
    /// GEMMs on matrix-unit GPUs. Skipped on GPUs without 16x16 matrix units
    /// (M4 consumes F32 directly via `sgemm_m8`).
    fn bf16_input<'s>(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &'s Glm53GraphScratch,
        x: &Tensor,
        width: usize,
        m: usize,
    ) -> Result<Option<&'s Tensor>> {
        if m <= self.verify_max_rows || !ctx.matrix_units() {
            return Ok(None);
        }
        k::to_bf16(ctx, pass, x, &sc.xbf, m * width)?;
        pass.memory_barrier()?;
        Ok(Some(&sc.xbf))
    }

    /// 4-stream mHC pre fused with the previous sublayer's mHC post.
    #[allow(clippy::too_many_arguments)]
    fn hc_pre(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Glm53GraphScratch,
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

    /// Attention sublayer (`sc.xn` -> `sc.attn_out`) for both KDA and DSA.
    fn attention(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layout: &ExecLayout<'_>,
        sc: &Glm53GraphScratch,
        a: &AttnW,
        il: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let m = layout.total_len;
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
                self.proj(ctx, pass, &[(&w.f_b, &sc.kgate)], &sc.klow, None, m)?;
                self.proj(ctx, pass, &[(&w.g_b, &sc.kog)], &sc.klow2, None, m)?;
                pass.memory_barrier()?;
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
                for run in &layout.runs {
                    let LayerState::Kda { conv, s } = &run.state.layers[il] else {
                        bail!("layer {il}: expected KDA state");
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
                    // `k::kda` dispatches `kda_wy` automatically at `run.len > 32`.
                    k::kda(
                        ctx,
                        pass,
                        &p,
                        &x,
                        conv,
                        s,
                        run.packed(&sc.kout, pw)?.as_ref(),
                        run.len,
                        None,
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
                let selected = |run: &ExecRun<'_>| {
                    w.indexer.is_some() && run.state.pos + run.len > limit
                };
                let sparse = layout.runs.iter().any(selected);

                // Level 1: projections reading `xn`.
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

                // Level 2: norms, latent store, pooled keys.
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
                for run in &layout.runs {
                    let pos0 = run.state.pos;
                    let LayerState::Dsa { latent, pooled, tail_k, tail_g } =
                        &run.state.layers[il]
                    else {
                        bail!("layer {il}: expected DSA state");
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

                // Level 3: queries.
                let xb = self.bf16_input(ctx, pass, sc, &sc.qr, cfg.q_lora, m)?;
                self.proj(ctx, pass, &[(&w.q_b, &sc.q)], &sc.qr, xb, m)?;
                if let (true, Some(ix)) = (sparse, &w.indexer) {
                    self.proj(ctx, pass, &[(&ix.q_b, &sc.dsa.iq)], &sc.qr, xb, m)?;
                }
                pass.memory_barrier()?;

                // Level 4: absorbed queries (`k_b`).
                if m <= self.verify_max_rows {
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

                // Level 5: indexer scoring/selection and DSA attention core.
                let attn_scale = 1.0 / (cfg.key_dim as f32).sqrt();
                if layout.sessions && layout.runs.iter().all(|r| r.len == 1) {
                    DsaScratch::sessions(
                        ctx,
                        pass,
                        cfg,
                        il,
                        &sc.dsa_rows,
                        layout.runs.iter().map(|r| r.state),
                    )?;
                } else if layout.runs.len() == 1 {
                    let st = layout.runs[0].state;
                    let pos0 = st.pos;
                    let LayerState::Dsa { latent, pooled, .. } = &st.layers[il] else {
                        bail!("layer {il}: expected DSA state");
                    };
                    let rows = if sparse {
                        sc.dsa.score_pools(ctx, pass, cfg, st, pooled, m)?;
                        pass.memory_barrier()?;
                        sc.dsa.select(ctx, pass, cfg, st, m)?
                    } else {
                        Rows::Causal { pos0 }
                    };
                    pass.memory_barrier()?;
                    let s = match rows {
                        Rows::Causal { .. } => (pos0 + m).next_multiple_of(8),
                        Rows::Selected { count, .. } => count,
                    };
                    dsa_attend_chunked(
                        ctx,
                        pass,
                        cfg,
                        &sc.dsa,
                        latent,
                        rows,
                        m,
                        s,
                        attn_scale,
                        self.verify_max_rows,
                    )?;
                    pass.memory_barrier()?;
                } else {
                    // Multi-session verify blocks: score pools per sparse run,
                    // select indices, then run absorbed DSA per run.
                    let mut run_slices = Vec::with_capacity(layout.runs.len());
                    for run in &layout.runs {
                        run_slices.push(sc.dsa.slice(cfg, run.offset, run.len)?);
                    }
                    let mut any_sparse = false;
                    for (run, dsa_sc) in layout.runs.iter().zip(&run_slices) {
                        if selected(run) {
                            let LayerState::Dsa { pooled, .. } = &run.state.layers[il]
                            else {
                                bail!("layer {il}: expected DSA state");
                            };
                            dsa_sc.score_pools(
                                ctx, pass, cfg, run.state, pooled, run.len,
                            )?;
                            any_sparse = true;
                        }
                    }
                    if any_sparse {
                        pass.memory_barrier()?;
                    }
                    let mut run_rows = Vec::with_capacity(layout.runs.len());
                    for (run, dsa_sc) in layout.runs.iter().zip(&run_slices) {
                        let r = if selected(run) {
                            dsa_sc.select(ctx, pass, cfg, run.state, run.len)?
                        } else {
                            Rows::Causal { pos0: run.state.pos }
                        };
                        run_rows.push(r);
                    }
                    pass.memory_barrier()?;
                    for ((run, dsa_sc), rows) in
                        layout.runs.iter().zip(&run_slices).zip(run_rows)
                    {
                        let LayerState::Dsa { latent, .. } = &run.state.layers[il]
                        else {
                            bail!("layer {il}: expected DSA state");
                        };
                        let s = match rows {
                            Rows::Causal { .. } => {
                                (run.state.pos + run.len).next_multiple_of(8)
                            }
                            Rows::Selected { count, .. } => count,
                        };
                        dsa_attend_chunked(
                            ctx,
                            pass,
                            cfg,
                            dsa_sc,
                            latent,
                            rows,
                            run.len,
                            s,
                            attn_scale,
                            self.verify_max_rows,
                        )?;
                    }
                    pass.memory_barrier()?;
                }

                // Level 6: unembed (`v_b`) and output projection.
                if m <= self.verify_max_rows {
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

    /// FFN sublayer (`sc.xn` -> `sc.ffn_out`) for dense and MoE layers.
    fn ffn(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Glm53GraphScratch,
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
                let xh = m <= self.verify_max_rows && gate.ty == GgmlType::Iq2Xxs;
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
                if m > self.verify_max_rows {
                    let xb =
                        self.bf16_input(ctx, pass, sc, &sc.fmid, cfg.ff_expert, m)?;
                    self.proj(ctx, pass, &[(sh_down, &sc.ffn_out)], &sc.fmid, xb, m)?;
                    pass.memory_barrier()?;
                    if gate.mlx.is_some() || up.mlx.is_some() || down.mlx.is_some() {
                        // Native MLX routed experts execute through F32
                        // `mlx_f32` kernels rather than GGUF `moe_grouped_dot`.
                        for (off, chunk) in row_chunks(m, self.verify_max_rows) {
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

    fn encode_head(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Glm53GraphScratch,
        m: usize,
        logits: Logits,
        out_logits: Option<&Tensor>,
    ) -> Result<()> {
        let cfg = &self.cfg;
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
        let target = out_logits.unwrap_or(&sc.logits);
        gemv_chunked(ctx, pass, &self.output, &sc.hidden_norm, target, rows)?;
        pass.memory_barrier()
    }
}

/// Calls `k::dsa_attend`, chunking `5..=verify_max_rows` onto SIMT
/// `m <= GEMV_MAX_ROWS` (4 rows) so verify / multi-row steps stay bit-exact
/// against 1-row decode instead of switching to the f16 matrix-unit prefill
/// attention kernels.
#[allow(clippy::too_many_arguments)]
fn dsa_attend_chunked(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cfg: &Config,
    dsa: &DsaScratch,
    latent: &Tensor,
    rows: Rows<'_>,
    m: usize,
    s: usize,
    scale: f32,
    verify_max_rows: usize,
) -> Result<()> {
    if m <= verify_max_rows && m > k::GEMV_MAX_ROWS {
        let kv = cfg.kv_lora;
        let qk_row = cfg.n_head * kv;
        let score_row = cfg.n_head * s;
        let partial_row = k::DSA_LORA_CHUNKS * cfg.n_head * kv;
        for off in (0..m).step_by(k::GEMV_MAX_ROWS) {
            let chunk = (m - off).min(k::GEMV_MAX_ROWS);
            let qk_v = dsa.qk_low.view(off * qk_row, &[chunk * qk_row])?;
            let sc_v = dsa.scores.view(off * score_row, &[chunk * score_row])?;
            let dn_v = dsa.denom.view(off * cfg.n_head, &[chunk * cfg.n_head])?;
            let lt_v = dsa.lat.view(off * qk_row, &[chunk * qk_row])?;
            let pt_v = dsa.partial.view(off * partial_row, &[chunk * partial_row])?;
            let sel_v;
            let chunk_rows = match rows {
                Rows::Causal { pos0 } => Rows::Causal { pos0: pos0 + off },
                Rows::Selected { sel, count } => {
                    sel_v = sel.view(off * s, &[chunk * s])?;
                    Rows::Selected { sel: &sel_v, count }
                }
            };
            k::dsa_attend(
                ctx, pass, &qk_v, latent, chunk_rows, &sc_v, &dn_v, &lt_v, &pt_v,
                chunk, s, scale,
            )?;
        }
        Ok(())
    } else {
        k::dsa_attend(
            ctx,
            pass,
            &dsa.qk_low,
            latent,
            rows,
            &dsa.scores,
            &dsa.denom,
            &dsa.lat,
            &dsa.partial,
            m,
            s,
            scale,
        )
    }
}

/// One layer's recurrent KDA state or DSA latent / indexer caches.
enum LayerState {
    Kda { conv: Tensor, s: Tensor },
    Dsa { latent: Tensor, pooled: Tensor, tail_k: Tensor, tail_g: Tensor },
}

/// GPU-resident snapshot of all KDA conv windows/states and DSA incomplete-pool
/// tails, allocated as views over one contiguous F32 buffer for single-submission
/// `blit_tensors` snapshot/restore.
#[derive(Clone)]
pub(crate) struct Glm53GraphSnapshot {
    pos: usize,
    tensors: Vec<Tensor>,
}

impl Glm53GraphSnapshot {
    /// Sequence position recorded by this snapshot.
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    /// Total snapshot payload size in bytes.
    pub(crate) fn bytes(&self) -> usize {
        self.tensors.iter().map(Tensor::byte_len).sum()
    }

    /// Disk serialization segment layout matching [`Glm53GraphState::live_layout`].
    pub(crate) fn layout(&self) -> Result<Vec<Segment>> {
        Ok(checkpoint::layout(self.pos, &self.tensors))
    }
}

/// Per-session KDA recurrent states, DSA latent/pooled caches, and sequence
/// position for [`Glm53GraphExec`].
pub(crate) struct Glm53GraphState {
    pub(crate) pos: usize,
    pub(crate) capacity: usize,
    max_capacity: usize,
    layers: Vec<LayerState>,
    /// Indexer pool scores, `[PREFILL_CHUNK][pool_cap]`.
    pool_scores: Tensor,
    pool_cap: usize,
}

impl Glm53GraphState {
    fn new(
        ctx: &MetalContext,
        cfg: &Config,
        capacity: usize,
        max_capacity: usize,
    ) -> Result<Self> {
        let capacity = capacity.next_multiple_of(4);
        let p = cfg.kda_projection();
        // Pack all KDA conv windows and states into one allocation zeroed on
        // the GPU (avoids ~70 separate allocations and ~20 ms host memset).
        let conv_len = 3 * (cfg.kda_conv - 1) * p;
        let s_len = cfg.kda_heads * cfg.kda_dim * cfg.kda_dim;
        let n_kda = cfg.kinds.iter().filter(|k| **k == LayerKind::Kda).count();
        let kda_all = Tensor::uninit(ctx, &[n_kda * (conv_len + s_len)], DType::F32)?;
        let mut kda_at = 0usize;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            layers.push(match cfg.kinds[il] {
                LayerKind::Kda => {
                    let conv = kda_all.view(kda_at, &[conv_len])?;
                    let s = kda_all.view(kda_at + conv_len, &[s_len])?;
                    kda_at += conv_len + s_len;
                    LayerState::Kda { conv, s }
                }
                LayerKind::Dsa => LayerState::Dsa {
                    latent: Tensor::zeros(ctx, &[capacity * cfg.kv_lora], DType::F16)?,
                    pooled: Tensor::zeros(
                        ctx,
                        &[capacity / 4 * cfg.indexer_dim],
                        DType::F16,
                    )?,
                    tail_k: Tensor::zeros(ctx, &[4 * cfg.indexer_dim], DType::F32)?,
                    tail_g: Tensor::zeros(ctx, &[4 * cfg.indexer_dim], DType::F32)?,
                },
            });
        }
        let pass = ctx.begin()?;
        k::zero(ctx, &pass, &kda_all)?;
        pass.commit_wait()?;
        let pool_cap = capacity / 4 + 1;
        let pool_scores = Tensor::zeros(ctx, &[PREFILL_CHUNK * pool_cap], DType::F32)?;
        Ok(Self { pos: 0, capacity, max_capacity, layers, pool_scores, pool_cap })
    }

    fn recurrent(&self) -> Vec<&Tensor> {
        self.layers
            .iter()
            .flat_map(|l| match l {
                LayerState::Kda { conv, s } => [conv, s],
                LayerState::Dsa { tail_k, tail_g, .. } => [tail_k, tail_g],
            })
            .collect()
    }

    /// Current sequence position.
    pub(crate) fn position(&self) -> usize {
        self.pos
    }

    /// Advances the position cursor after a committed GPU pass.
    pub(crate) fn advance(&mut self, n: usize) {
        self.pos += n;
    }

    /// Zeroes all recurrent states and resets `pos` to 0 (GPU idle).
    pub(crate) fn reset(&mut self) -> Result<()> {
        for l in &self.layers {
            match l {
                LayerState::Kda { conv, s } => {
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
        Ok(())
    }

    /// Grows DSA latent/pooled caches and `pool_scores` (doubling up to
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
        let capacity = tokens
            .max(self.capacity.saturating_mul(2))
            .min(self.max_capacity)
            .next_multiple_of(4);
        for l in &mut self.layers {
            if let LayerState::Dsa { latent, pooled, .. } = l {
                let per_tok = latent.numel() / self.capacity;
                let per_pool = pooled.numel() / (self.capacity / 4);
                let nl = Tensor::zeros(ctx, &[capacity * per_tok], DType::F16)?;
                let np = Tensor::zeros(ctx, &[capacity / 4 * per_pool], DType::F16)?;
                host_copy(latent, &nl, self.pos * per_tok * 2);
                host_copy(pooled, &np, self.pos / 4 * per_pool * 2);
                *latent = nl;
                *pooled = np;
            }
        }
        self.pool_cap = capacity / 4 + 1;
        self.pool_scores =
            Tensor::zeros(ctx, &[PREFILL_CHUNK * self.pool_cap], DType::F32)?;
        self.capacity = capacity;
        Ok(())
    }

    /// Total live GPU bytes owned by this state.
    pub(crate) fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match l {
                LayerState::Kda { conv, s } => conv.byte_len() + s.byte_len(),
                LayerState::Dsa { latent, pooled, tail_k, tail_g } => {
                    latent.byte_len()
                        + pooled.byte_len()
                        + tail_k.byte_len()
                        + tail_g.byte_len()
                }
            })
            .sum::<usize>()
            + self.pool_scores.byte_len()
    }

    /// Captures all recurrent states into a single F32 allocation via one
    /// `blit_tensors` submission.
    pub(crate) fn snapshot(&self, ctx: &MetalContext) -> Result<Glm53GraphSnapshot> {
        let live = self.recurrent();
        ensure!(
            live.iter().all(|t| t.dtype() == DType::F32 && t.byte_len() % 16 == 0),
            "recurrent state of unexpected tensors"
        );
        let total: usize = live.iter().map(|t| t.numel()).sum();
        let all = Tensor::uninit(ctx, &[total], DType::F32)?;
        let mut at = 0usize;
        let tensors = live
            .iter()
            .map(|t| {
                let v = all.view(at, t.shape());
                at += t.numel();
                v
            })
            .collect::<Result<Vec<_>>>()?;
        blit_tensors(ctx, live.into_iter().zip(&tensors))?;
        Ok(Glm53GraphSnapshot { pos: self.pos, tensors })
    }

    /// Historical snapshots are unsupported because KDA layers are recurrent.
    pub(crate) fn snapshot_at(
        &self,
        _ctx: &MetalContext,
        _pos: usize,
        _fed_from: usize,
    ) -> Result<Option<Glm53GraphSnapshot>> {
        Ok(None)
    }

    /// Returns `false` because KDA layers cannot rewind without a snapshot.
    pub(crate) fn can_snapshot_at(&self) -> bool {
        false
    }

    /// Restores all recurrent states from `snapshot` via a single
    /// `blit_tensors` submission.
    pub(crate) fn restore(
        &mut self,
        ctx: &MetalContext,
        snapshot: &Glm53GraphSnapshot,
    ) -> Result<()> {
        ensure!(snapshot.pos <= self.capacity, "snapshot past the state's capacity");
        let live = self.recurrent();
        ensure!(live.len() == snapshot.tensors.len(), "snapshot of another layout");
        for (dst, src) in live.iter().zip(&snapshot.tensors) {
            ensure!(dst.byte_len() == src.byte_len(), "snapshot tensor sizes differ");
        }
        blit_tensors(ctx, snapshot.tensors.iter().zip(live))?;
        self.pos = snapshot.pos;
        Ok(())
    }

    /// Disk serialization layout of the live recurrent tensors.
    pub(crate) fn live_layout(&self) -> Result<Vec<Segment>> {
        Ok(checkpoint::layout(self.pos, self.recurrent()))
    }

    /// Visits trunk DSA latent and pooled prefix rows for disk session tier
    /// persistence (skipping the final MTP layer).
    pub(crate) fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        ensure!(tokens <= written, "prefix tokens {tokens} exceeds written {written}");
        if self.layers.is_empty() {
            return Ok(());
        }
        for layer in &self.layers[..self.layers.len() - 1] {
            if let LayerState::Dsa { latent, pooled, .. } = layer {
                visitor.rows(
                    latent,
                    0,
                    tokens,
                    written - tokens,
                    latent.numel() / self.capacity,
                )?;
                visitor.rows(
                    pooled,
                    0,
                    tokens / 4,
                    written / 4 - tokens / 4,
                    pooled.numel() / (self.capacity / 4),
                )?;
            }
        }
        Ok(())
    }

    /// Copies the first `tokens` DSA latent and pooled rows from `from` into
    /// `self` (a fork always restores a recurrent snapshot afterwards).
    pub(crate) fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        ensure!(tokens <= from.pos, "prefix of {tokens} from a state at {}", from.pos);
        self.ensure_capacity(ctx, tokens)?;
        for (dst, src) in self.layers.iter().zip(&from.layers) {
            if let (
                LayerState::Dsa { latent: dl, pooled: dp, .. },
                LayerState::Dsa { latent: sl, pooled: sp, .. },
            ) = (dst, src)
            {
                let per_tok = sl.numel() / from.capacity;
                let per_pool = sp.numel() / (from.capacity / 4);
                host_copy(sl, dl, tokens * per_tok * 2);
                host_copy(sp, dp, tokens / 4 * per_pool * 2);
            }
        }
        Ok(())
    }
}

/// Packed DSA attention intermediates with precomputed per-row views for
/// multi-session decode batching (`DsaScratch::sessions`).
struct DsaScratch {
    qk_low: Tensor,
    scores: Tensor,
    denom: Tensor,
    lat: Tensor,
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

    fn slice(&self, cfg: &Config, off: usize, len: usize) -> Result<Self> {
        let view = |t: &Tensor, width| t.view(off * width, &[len * width]);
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

    fn row(&self, cfg: &Config, i: usize) -> Result<Self> {
        self.slice(cfg, i, 1)
    }

    fn score_pools(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        cfg: &Config,
        st: &Glm53GraphState,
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
        st: &Glm53GraphState,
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

    /// Runs pooled indexer scoring, top-k selection, and absorbed DSA across
    /// up to `DEFAULT_MAX_BATCH` independent 1-row decode sessions in parallel.
    fn sessions<'a>(
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        cfg: &Config,
        il: usize,
        scratch: &[Self],
        states: impl ExactSizeIterator<Item = &'a Glm53GraphState> + Clone,
    ) -> Result<()> {
        let n = states.len();
        ensure!(
            n <= scheduling::DEFAULT_MAX_BATCH && n <= scratch.len(),
            "DSA batch of {n}"
        );
        let limit = cfg.indexer_selected_limit();
        let mut sparse = false;
        for (st, sc) in states.clone().zip(scratch) {
            if st.pos + 1 > limit {
                let LayerState::Dsa { pooled, .. } = &st.layers[il] else {
                    bail!("layer {il}: expected DSA state");
                };
                sc.score_pools(ctx, pass, cfg, st, pooled, 1)?;
                sparse = true;
            }
        }
        if sparse {
            pass.memory_barrier()?;
        }
        let mut runs = [None; scheduling::DEFAULT_MAX_BATCH];
        for ((st, sc), dst) in states.zip(scratch).zip(&mut runs) {
            let LayerState::Dsa { latent, .. } = &st.layers[il] else {
                bail!("layer {il}: expected DSA state");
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

/// Reusable per-step intermediates for up to [`PREFILL_CHUNK`] prefill rows
/// and [`MAX_ROWS`] exact-GEMV / verify rows.
pub(crate) struct Glm53GraphScratch {
    pub(crate) tokens: Tensor,
    pub(crate) h: Tensor,
    hc_partial: Tensor,
    split: Tensor,
    pub(crate) xn: Tensor,
    pub(crate) attn_out: Tensor,
    pub(crate) ffn_out: Tensor,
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
    xbf: Tensor,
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
    xh: Tensor,
    moe_group: k::MoeGroupScratch,
    // Head
    pub(crate) hidden: Tensor,
    hidden_norm: Tensor,
    pub(crate) logits: Tensor,
    pub(crate) logits_last: Tensor,
    pub(crate) sampler: SamplerScratch,
    pub(crate) session_samplers: Vec<SamplerScratch>,
    pub(crate) next_token: Tensor,
    pub(crate) draws: Tensor,
    vocab: usize,
}

impl Glm53GraphScratch {
    /// Allocates reusable scratch sized for GLM 5.3 Flash [`Config`].
    pub(crate) fn new(ctx: &MetalContext, cfg: &Config) -> Result<Self> {
        let m = PREFILL_CHUNK;
        let f = |n: usize| Tensor::zeros(ctx, &[n], DType::F32);
        let u = |n: usize| Tensor::zeros(ctx, &[n], DType::U32);
        let p = cfg.kda_projection();
        let hq = cfg.n_head * cfg.key_dim;
        let dsa = DsaScratch::new(ctx, cfg, m)?;
        let dsa_rows = (0..scheduling::DEFAULT_MAX_BATCH)
            .map(|i| dsa.row(cfg, i))
            .collect::<Result<_>>()?;
        let logits = f(MAX_ROWS * cfg.vocab)?;
        let max_bf_width = [
            cfg.hidden,
            p,
            cfg.ff_dense,
            cfg.ff_expert,
            cfg.n_head * cfg.value_dim,
            cfg.q_lora,
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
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
                &[if ctx.matrix_units() { m * max_bf_width } else { 2 }],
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
            draws: u(MAX_ROWS)?,
            vocab: cfg.vocab,
        })
    }

    /// Stages a prefill or decode run's token IDs (at most [`PREFILL_CHUNK`]).
    pub(crate) fn stage_tokens(&self, tokens: &[u32]) -> Result<()> {
        check_tokens(tokens, self.vocab)?;
        write_words(&self.tokens, tokens)
    }

    /// Active sampler scratch.
    #[allow(dead_code)]
    pub(crate) fn sampler(&self) -> &SamplerScratch {
        &self.sampler
    }

    /// Resets penalty counts on the active sampler.
    pub(crate) fn begin_request(&self) {
        self.sampler.reset_counts();
    }
}

/// Scratch wrapper implementing [`rows::BatchScratch`] for continuous batching
/// through [`rows::DeviceGraph`].
pub(crate) struct Glm53GraphBatchScratch {
    pub(crate) scratch: Glm53GraphScratch,
}

impl Glm53GraphBatchScratch {
    /// Allocates batching scratch sized for `exec` and `capacity` tokens.
    pub(crate) fn new(
        ctx: &MetalContext,
        exec: &Glm53GraphExec,
        capacity: usize,
    ) -> Result<Self> {
        Ok(Self { scratch: exec.new_scratch(ctx, capacity)? })
    }

    /// Shared I/O buffers used by [`rows::DeviceGraph`].
    pub(crate) fn buffers(&self) -> rows::Buffers<'_> {
        rows::Buffers {
            tokens: &self.scratch.tokens,
            logits: &self.scratch.logits,
            draws: &self.scratch.draws,
        }
    }

    /// Returns the persistent sampler for batch slot `slot`, if allocated.
    pub(crate) fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        self.scratch.session_samplers.get(slot)
    }

    /// Ensures `slots` persistent session samplers exist.
    pub(crate) fn resize_session_slots(
        &mut self,
        ctx: &MetalContext,
        exec: &Glm53GraphExec,
        slots: usize,
    ) -> Result<()> {
        scheduling::resize_slots(&mut self.scratch.session_samplers, slots, || {
            SamplerScratch::new(ctx, exec.cfg.vocab)
        })
    }

    /// Moves sampler penalty counts between the engine slot and a batch slot.
    pub(crate) fn move_sampler_counts(
        &mut self,
        ctx: &MetalContext,
        exec: &Glm53GraphExec,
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

impl rows::BatchScratch for Glm53GraphBatchScratch {
    fn buffers(&self) -> rows::Buffers<'_> {
        Glm53GraphBatchScratch::buffers(self)
    }

    fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        Glm53GraphBatchScratch::sampler_at(self, slot)
    }
}
