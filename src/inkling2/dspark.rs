//! DSpark speculative drafter for Inkling 2 Mini (`dspark-Inkling-2-Mini-Q8_0.gguf`
//! or `dspark-Inkling-2-Mini-BF16.gguf`, `general.architecture = "dflash"`).
//!
//! Follows `ggml-org/llama.cpp` PR #32218 (`llama_model_dflash::graph_inkling2`):
//! - Zero-copy read-only `Mapped` weights (frees ~225 MB of anonymous CPU RAM).
//! - Persistent GPU scratch (`DsparkScratch`) — zero per-step Vulkan allocations.
//! - Fused GPU DFlare FFN (`wo + residual + ffn_norm + gate/up + silu_mul + down + residual`
//!   in 1 GPU pass per layer).
//! - Entire recurrent Markov head (`1..block` slots: `markov_w1` embed -> `joint_proj` ->
//!   `dspark_gru` -> `hidden_out` -> `add3` -> `target_output` (r2 Q4_K) -> greedy GPU argmax)
//!   runs in **one single GPU command buffer** with zero CPU round-trips between draft slots!
//!
//! Two GGUF layouts of the same drafter load (`GgufLayout`). The lily layout
//! (`dspark_hidden_out`, `dspark_fuse`, padded `markov_w1`) is what
//! `unsloth/Inkling-2-Mini-GGUF` published first and keeps as the root's
//! `dspark-Inkling-2-Mini-Q8_0_Old.gguf` and in `Old_Support/`. Since
//! 2026-11-23 the repository's root `dspark-Inkling-2-Mini-Q8_0.gguf` and
//! `Mainline_Support/` hold the llama.cpp mainline layout written by
//! `conversion/inkling2.py`: the same draft layers byte for byte, `dspark_fuse` stored
//! already softmaxed per row (`blk.N.ctx_mix`, `markov_ctx_mix`), the norms renamed
//! (`ctx_norm`, `markov_ctx_norm`), `mask_embd` repeated once per draft slot, the
//! sliding window written as `window + 1` (llama.cpp's mask convention), and
//! `hidden_out` folded into the target unembedding (`markov_w2 = unembed @ hidden_out`,
//! `markov_w2.bias = unembed @ hidden_out.bias`). The fold moves where the Markov
//! correction is added: `unembed(h + hidden_out(z) + b) = unembed(h) + markov_w2(z) +
//! markov_w2.bias` (`MarkovOut`), exactly for an unquantized unembedding. With lily's
//! quantized heads the correction no longer passes through the head's quantization,
//! which can move a near-tie draft token; verification is unaffected. Since
//! `unembed(h)` then no longer depends on the Markov chain, every slot's row is
//! unembedded before the slot loop (`unembed_slots`): in one GEMV, reading the head
//! once a step instead of once per slot, as far as this GPU gives each row the bits
//! of a one-row GEMV of the draft head (measured at load, `measure_batched_unembed`).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};

use super::config::Config;
use crate::gguf::Gguf;
use crate::gguf::Mapped;
use crate::kernels::glm53::{self as k, QWeight};
use crate::kernels::inkling2 as ik;
use crate::kernels::sample::{SamplerScratch, SamplingParams, sample_f32};
use crate::metal::{MetalContext, Param};
use crate::tensor::{DType, Tensor};

/// Maximum drafts per block (`block_size - 1` = 7).
pub const MAX_DRAFTS: usize = 7;

#[derive(Clone, Debug)]
pub struct DsparkConfig {
    pub n_layer: usize,
    pub hidden: usize,
    pub ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub block_size: usize,
    pub markov_rank: usize,
    pub window: usize,
    pub swa: Vec<bool>,
    pub target_layers: Vec<usize>,
    pub final_logit_softcapping: f32,
}

/// Which GGUF tensor layout a DSpark file uses (see the module header).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufLayout {
    /// `dspark_hidden_out`, `dspark_fuse`, `dspark_norm`, `blk.N.dflare_norm`.
    Lily,
    /// llama.cpp mainline: `markov_w2` (+ bias), `blk.N.ctx_mix`, `markov_ctx_mix`,
    /// `markov_ctx_norm`, `blk.N.ctx_norm`, `mask_embd` with one row per draft slot.
    Mainline,
}

impl GgufLayout {
    /// Picks the layout from the tensors present; a file with neither Markov output
    /// tensor is not an Inkling 2 DSpark drafter.
    pub fn detect(g: &Gguf) -> Result<Self> {
        let has = |name: &str| g.tensor(name).is_some();
        if has("dspark_hidden_out.weight") {
            Ok(Self::Lily)
        } else if has("markov_w2.weight") {
            // lily's Markov head always conditions on the fused target context
            // (`f_rnn`, `joint_in = [state; w1; h; f_rnn]`); mainline files can turn it off.
            let ctx = match g.get("dflash.has_markov_context") {
                Some(crate::gguf::Value::Bool(b)) => *b,
                None => true,
                Some(other) => {
                    anyhow::bail!("invalid dflash.has_markov_context {other:?}")
                }
            };
            ensure!(
                ctx,
                "DSpark GGUF without Markov context (has_markov_context = false)"
            );
            Ok(Self::Mainline)
        } else {
            anyhow::bail!(
                "DSpark GGUF has neither dspark_hidden_out.weight (lily layout) nor \
                 markov_w2.weight (llama.cpp mainline layout); not an Inkling 2 DSpark file"
            )
        }
    }

    /// The draft attention window in lily's convention (the number of positions before
    /// the anchor a block sees). The mainline converter writes `window + 1` because
    /// llama.cpp's sliding-window mask admits `n_swa - 1` earlier positions.
    pub fn window(self, stored: u64) -> usize {
        match self {
            Self::Lily => stored as usize,
            Self::Mainline => stored.saturating_sub(1) as usize,
        }
    }

    fn ctx_norm_name(self) -> &'static str {
        match self {
            Self::Lily => "dflare_norm.weight",
            Self::Mainline => "ctx_norm.weight",
        }
    }

    fn markov_ctx_norm_name(self) -> &'static str {
        match self {
            Self::Lily => "dspark_norm.weight",
            Self::Mainline => "markov_ctx_norm.weight",
        }
    }
}

/// Softmax over each `nt`-wide row of the lily layout's raw `dspark_fuse` logits.
pub(super) fn softmax_rows(raw: &[f32], nt: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(raw.len());
    for slice in raw.chunks(nt) {
        let mx = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut w: Vec<f32> = slice.iter().map(|&v| (v - mx).exp()).collect();
        let s: f32 = w.iter().sum();
        for v in &mut w {
            *v /= s;
        }
        out.extend_from_slice(&w);
    }
    out
}

/// Checks one already-softmaxed mainline fusion row (`ctx_mix`): `nt` finite,
/// non-negative weights summing to 1.
pub(super) fn check_mix_row(name: &str, row: &[f32], nt: usize) -> Result<()> {
    ensure!(row.len() == nt, "DSpark {name} has {} weights, expected {nt}", row.len());
    ensure!(
        row.iter().all(|v| v.is_finite() && *v >= 0.0),
        "DSpark {name} has a negative or non-finite weight"
    );
    let sum: f32 = row.iter().sum();
    ensure!(
        (sum - 1.0).abs() < 1e-3,
        "DSpark {name} sums to {sum}, expected 1 (softmaxed)"
    );
    Ok(())
}

/// lily's draft block uses one mask embedding for every draft slot. The mainline
/// layout stores it once per slot (`[block - 1, hidden]`); accept that only when every
/// row is the same vector and return it.
pub(super) fn single_mask_row(mask: Vec<f32>, hidden: usize) -> Result<Vec<f32>> {
    ensure!(
        hidden > 0 && !mask.is_empty() && mask.len().is_multiple_of(hidden),
        "DSpark mask_embd has {} values, not a multiple of hidden {hidden}",
        mask.len()
    );
    let (first, rest) = mask.split_at(hidden);
    ensure!(
        rest.chunks(hidden).all(|row| row == first),
        "DSpark mask_embd has different rows per draft slot (not supported)"
    );
    Ok(first.to_vec())
}

impl DsparkConfig {
    pub fn from_gguf(g: &Gguf, target: &Config) -> Result<Self> {
        ensure!(
            g.str("general.architecture")? == "dflash",
            "DSpark GGUF general.architecture must be \"dflash\""
        );
        let layout = GgufLayout::detect(g)?;
        let n_layer_u64 = g.u64("dflash.block_count")?;
        ensure!(
            n_layer_u64 > 0 && n_layer_u64 <= super::config::MAX_LAYERS as u64,
            "DSpark n_layer {n_layer_u64} out of range"
        );
        let n_layer = n_layer_u64 as usize;
        let hidden = g.u64("dflash.embedding_length")? as usize;
        let ff = g.u64("dflash.feed_forward_length")? as usize;
        let n_head = g.u64("dflash.attention.head_count")? as usize;
        let n_head_kv = g.u64("dflash.attention.head_count_kv")? as usize;
        let head_dim = g.u64("dflash.attention.key_length")? as usize;
        let rope_theta = g.f32("dflash.rope.freq_base").unwrap_or(1_000_000.0);
        let rms_eps = g.f32("dflash.attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let block_size = g.u64("dflash.block_size").unwrap_or(8) as usize;
        // The default is lily's window; only a stored value is in the layout's convention.
        let window = g
            .u64("dflash.attention.sliding_window")
            .map(|w| layout.window(w))
            .unwrap_or(1024);
        let final_logit_softcapping = g
            .f32("dflash.final_logit_softcapping")
            .unwrap_or(target.final_logit_softcapping);

        ensure!(
            hidden == target.hidden,
            "DSpark hidden {hidden} != target {}",
            target.hidden
        );
        ensure!((2..=16).contains(&block_size), "DSpark block_size={block_size}");

        let markov_rank = g
            .tensor("markov_w1.weight")
            .context("DSpark missing markov_w1.weight")?
            .dims[0] as usize;

        let swa = match g.get("dflash.attention.sliding_window_pattern") {
            Some(crate::gguf::Value::Array(a)) => a
                .iter()
                .map(|v| match v {
                    crate::gguf::Value::Bool(b) => Ok(*b),
                    other => anyhow::bail!("invalid swa entry {other:?}"),
                })
                .collect::<Result<Vec<_>>>()?,
            _ => vec![false; n_layer],
        };
        ensure!(swa.len() == n_layer, "DSpark swa pattern length mismatch");

        let target_layers = match g.get("dflash.target_layers") {
            Some(crate::gguf::Value::Array(a)) => a
                .iter()
                .map(|v| {
                    v.as_u64().map(|x| x as usize).context("non-integer target_layers")
                })
                .collect::<Result<Vec<_>>>()?,
            _ => anyhow::bail!("DSpark missing dflash.target_layers"),
        };
        ensure!(
            !target_layers.is_empty()
                && target_layers.iter().all(|&l| l <= target.n_visits),
            "DSpark target_layers {target_layers:?} out of range for {} visits",
            target.n_visits
        );

        let cfg = Self {
            n_layer,
            hidden,
            ff,
            n_head,
            n_head_kv,
            head_dim,
            rope_theta,
            rms_eps,
            block_size,
            markov_rank,
            window,
            swa,
            target_layers,
            final_logit_softcapping,
        };
        cfg.validate(target)?;
        check_tensors(g, layout, &cfg, target)?;
        Ok(cfg)
    }

    /// Parses and validates `mtp_config` from a native HF `config.json`.
    pub fn from_mtp_json(mc: &serde_json::Value, target: &Config) -> Result<Self> {
        let u = |k: &str, max: usize, default: usize| -> Result<usize> {
            match mc.get(k).and_then(|v| v.as_u64()) {
                Some(v) => {
                    ensure!(v <= max as u64, "mtp_config.{k} is {v}, max {max}");
                    Ok(v as usize)
                }
                None => Ok(default),
            }
        };
        let f = |k: &str, default: f32| -> f32 {
            mc.get(k).and_then(|v| v.as_f64()).map_or(default, |v| v as f32)
        };

        let n_layer = u("num_hidden_layers", super::config::MAX_LAYERS, 3)?;
        ensure!(n_layer > 0, "DSpark n_layer must be positive");
        let hidden = u("hidden_size", super::config::MAX_HIDDEN, target.hidden)?;
        let ff = u("intermediate_size", 1 << 18, 9216)?;
        let n_head = u("num_attention_heads", 256, 24)?;
        let n_head_kv = u("num_key_value_heads", 256, 8)?;
        let head_dim = u("head_dim", 512, 128)?;
        let rope_theta = f("rope_theta", 1_000_000.0);
        let rms_eps = f("rms_norm_eps", 1e-6);
        let block_size = u("block_size", 16, 8)?;
        let markov_rank = u("markov_rank", 4096, 256)?;
        let window = u("sliding_window_size", 1 << 20, 1024)?;

        let mut swa = vec![false; n_layer];
        if let Some(arr) = mc.get("local_layer_ids").and_then(|v| v.as_array()) {
            for id in arr {
                let idx =
                    id.as_u64().context("mtp_config.local_layer_ids entry not u64")?
                        as usize;
                ensure!(idx < n_layer, "mtp local_layer_ids {idx} >= {n_layer}");
                swa[idx] = true;
            }
        }
        let target_layers: Vec<usize> = match mc
            .get("target_layer_ids")
            .and_then(|v| v.as_array())
        {
            Some(arr) => arr
                .iter()
                .map(|v| {
                    v.as_u64().map(|x| x as usize).context("target_layer_ids not u64")
                })
                .collect::<Result<Vec<_>>>()?,
            None => vec![5, 23, 41, 48],
        };

        let cfg = Self {
            n_layer,
            hidden,
            ff,
            n_head,
            n_head_kv,
            head_dim,
            rope_theta,
            rms_eps,
            block_size,
            markov_rank,
            window,
            swa,
            target_layers,
            final_logit_softcapping: target.final_logit_softcapping,
        };
        cfg.validate(target)?;
        Ok(cfg)
    }

    /// Validates all DSpark invariants shared between GGUF and native loaders.
    pub fn validate(&self, target: &Config) -> Result<()> {
        ensure!(
            self.n_layer > 0 && self.n_layer <= super::config::MAX_LAYERS,
            "DSpark n_layer {} out of range",
            self.n_layer
        );
        ensure!(
            self.hidden == target.hidden,
            "DSpark hidden {} != target {}",
            self.hidden,
            target.hidden
        );
        ensure!(
            self.ff > 0 && self.ff <= (1 << 18),
            "DSpark ff {} out of range",
            self.ff
        );
        ensure!(
            self.n_head > 0
                && self.n_head <= 256
                && self.n_head_kv > 0
                && self.n_head_kv <= 256
                && self.n_head.is_multiple_of(self.n_head_kv),
            "DSpark invalid head counts {}/{}",
            self.n_head,
            self.n_head_kv
        );
        // `DsparkScratch::attn_partial` (width 130) and `dspark_attn_split_dyn`
        // hardcode `head_dim == 128`.
        ensure!(
            self.head_dim == 128,
            "DSpark unsupported head_dim {} (only 128 is implemented)",
            self.head_dim
        );
        ensure!(
            (2..=16).contains(&self.block_size),
            "DSpark block_size={} must be in 2..=16",
            self.block_size
        );
        ensure!(
            self.markov_rank > 0 && self.markov_rank <= 4096,
            "DSpark markov_rank {} out of range",
            self.markov_rank
        );
        ensure!(
            self.window > 0 && self.window <= (1 << 20),
            "DSpark window {} out of range",
            self.window
        );
        ensure!(
            self.rope_theta.is_finite()
                && self.rope_theta > 0.0
                && self.rms_eps.is_finite()
                && self.rms_eps > 0.0
                && self.final_logit_softcapping.is_finite()
                && self.final_logit_softcapping >= 0.0,
            "invalid DSpark float parameters"
        );
        ensure!(self.swa.len() == self.n_layer, "DSpark swa pattern length mismatch");
        ensure!(
            !self.target_layers.is_empty()
                && self.target_layers.iter().all(|&l| l <= target.n_visits),
            "DSpark target_layers {:?} out of range for {} visits",
            self.target_layers,
            target.n_visits
        );
        Ok(())
    }
}

/// The mainline layout's fusion row `row`: one per draft layer, then the Markov head's
/// (the lily layout's last `dspark_fuse` row).
fn mix_name(row: usize, n_layer: usize) -> String {
    if row == n_layer {
        "markov_ctx_mix.weight".to_string()
    } else {
        format!("blk.{row}.ctx_mix.weight")
    }
}

/// Checks every tensor `Inkling2Dspark::load` reads, with its shape, while
/// `find_beside` chooses a file. A file that `load` would refuse then gets a
/// "skipping" line and the next candidate is used: a smaller incomplete file (one
/// without `output_norm` or a layer weight, say) must not displace a working drafter
/// and stop the model load. Shapes are GGUF dims (input first). Reads only the small
/// mask and fusion tensors for their values.
fn check_tensors(
    g: &Gguf,
    layout: GgufLayout,
    cfg: &DsparkConfig,
    target: &Config,
) -> Result<()> {
    let dims = |name: &str| -> Result<Vec<u64>> {
        Ok(g.tensor(name)
            .with_context(|| format!("DSpark missing {name}"))?
            .dims
            .clone())
    };
    let numel = |name: &str| -> Result<u64> { Ok(dims(name)?.iter().product()) };
    let want = |name: &str, expected: [u64; 2]| -> Result<()> {
        let got = dims(name)?;
        ensure!(got == expected, "DSpark {name} is {got:?}, expected {expected:?}");
        Ok(())
    };
    let (r, h) = (cfg.markov_rank as u64, cfg.hidden as u64);
    let (nt, vocab) = (cfg.target_layers.len(), target.vocab_unpadded as u64);
    let hd = cfg.head_dim as u64;
    let (q, kv) = (cfg.n_head as u64 * hd, cfg.n_head_kv as u64 * hd);
    let ff = cfg.ff as u64;

    // The draft layers and the final norm, the same in both layouts but for the name
    // of the context norm.
    ensure!(
        numel("output_norm.weight")? == h,
        "DSpark output_norm.weight is not [{h}]"
    );
    for il in 0..cfg.n_layer {
        let n = |s: &str| format!("blk.{il}.{s}");
        for (s, len) in [
            ("attn_norm.weight", h),
            ("ffn_norm.weight", h),
            (layout.ctx_norm_name(), h),
            ("attn_q_norm.weight", hd),
            ("attn_k_norm.weight", hd),
            ("attn_k_ctx_norm.weight", hd),
        ] {
            let name = n(s);
            ensure!(numel(&name)? == len, "DSpark {name} is not [{len}]");
        }
        want(&n("attn_q.weight"), [h, q])?;
        for s in
            ["attn_k.weight", "attn_v.weight", "attn_k_ctx.weight", "attn_v_ctx.weight"]
        {
            want(&n(s), [h, kv])?;
        }
        want(&n("attn_output.weight"), [q, h])?;
        want(&n("ffn_gate.weight"), [h, ff])?;
        want(&n("ffn_up.weight"), [h, ff])?;
        want(&n("ffn_down.weight"), [ff, h])?;
    }

    // The Markov head embeds the previous draft token with `markov_w1`; the embed
    // kernel clamps the token id, so a short table would silently read a wrong row.
    let w1 = dims("markov_w1.weight")?;
    ensure!(
        w1.len() == 2 && w1[1] >= vocab,
        "DSpark markov_w1 is {w1:?}, expected [{r}, >= {vocab}]"
    );
    let jp = dims("joint_proj.weight")?;
    ensure!(
        jp == [2 * r + 2 * h, 3 * r],
        "DSpark joint_proj is {jp:?}, expected [{}, {}] (state, w1, hidden, context)",
        2 * r + 2 * h,
        3 * r
    );
    ensure!(
        numel("joint_proj.bias")? == 3 * r,
        "DSpark joint_proj.bias is not [{}]",
        3 * r
    );
    single_mask_row(read_f32_tensor(g, "mask_embd.weight")?, cfg.hidden)?;
    let norm = layout.markov_ctx_norm_name();
    ensure!(numel(norm)? == h, "DSpark {norm} is not [{h}]");
    match layout {
        GgufLayout::Lily => {
            let ho = dims("dspark_hidden_out.weight")?;
            ensure!(
                ho == [r, h],
                "DSpark dspark_hidden_out is {ho:?}, expected [{r}, {h}]"
            );
            ensure!(
                numel("dspark_hidden_out.bias")? == h,
                "DSpark dspark_hidden_out.bias is not [{h}]"
            );
            let fuse = numel("dspark_fuse.weight")?;
            let want = ((cfg.n_layer + 1) * nt) as u64;
            ensure!(
                fuse == want,
                "DSpark dspark_fuse has {fuse} values, expected {want}"
            );
        }
        GgufLayout::Mainline => {
            // A reduced draft vocabulary (`d2t`) would need a scatter into the target
            // rows; only the full unpadded vocabulary is implemented.
            let w2 = dims("markov_w2.weight")?;
            ensure!(
                w2 == [r, vocab],
                "DSpark markov_w2 is {w2:?}, expected [{r}, {vocab}] (a reduced draft \
                 vocabulary is not supported)"
            );
            if g.tensor("markov_w2.bias").is_some() {
                ensure!(
                    numel("markov_w2.bias")? == vocab,
                    "DSpark markov_w2.bias is not [{vocab}]"
                );
            }
            for row in 0..=cfg.n_layer {
                let name = mix_name(row, cfg.n_layer);
                check_mix_row(&name, &read_f32_tensor(g, &name)?, nt)?;
            }
        }
    }
    Ok(())
}

/// Finds a DSpark drafter next to `model_path`:
/// - For a native HF safetensors directory, looks for `mtp.safetensors` inside it.
/// - For a GGUF file, takes the smallest `dflash` GGUF in its folder or the `dspark/`
///   subfolder that passes `DsparkConfig::from_gguf`, in either layout (`GgufLayout`):
///   a Q8_0 drafter before a BF16 one, and the old-layout Q8_0 (0.40 GB) before the
///   mainline Q8_0 (0.50 GB).
pub fn find_beside(model_path: &Path, target: &Config) -> Result<Option<PathBuf>> {
    if model_path.is_dir() {
        let mtp = model_path.join("mtp.safetensors");
        if mtp.exists() {
            return Ok(Some(mtp));
        }
        return Ok(None);
    }
    let Some(dirs) = beside_dirs(model_path) else {
        return Ok(None);
    };
    let mut candidates = Vec::new();
    for search_dir in dirs {
        let Ok(entries) = std::fs::read_dir(&search_dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p == model_path || p.extension().and_then(|e| e.to_str()) != Some("gguf")
            {
                continue;
            }
            let Ok(g) = Gguf::open(&p) else {
                continue;
            };
            match DsparkConfig::from_gguf(&g, target) {
                Ok(_) => candidates.push((p, g.file_len)),
                // A drafter-architecture file that does not fit is worth a line: without
                // it `--mtp-drafts` silently decodes without drafting.
                Err(e)
                    if g.str("general.architecture").is_ok_and(|a| a == "dflash") =>
                {
                    eprintln!("inkling2 dspark: skipping {}: {e:#}", p.display());
                }
                Err(_) => {}
            }
        }
    }
    candidates.sort_by_key(|(_, sz)| *sz);
    Ok(candidates.into_iter().next().map(|(p, _)| p))
}

/// The folders `find_beside` searches: the model's folder and its `dspark/` subfolder.
/// A bare file name has an empty `parent()`, which `read_dir` refuses: use `.`.
fn beside_dirs(model_path: &Path) -> Option<[PathBuf; 2]> {
    let dir = model_path.parent()?;
    let dir = if dir.as_os_str().is_empty() { Path::new(".") } else { dir };
    Some([dir.to_path_buf(), dir.join("dspark")])
}

/// One DFlare draft layer's weights (100% GPU weights + GPU norms).
pub struct DsparkLayerW {
    pub attn_norm: Tensor,
    pub ffn_norm: Tensor,
    pub dflare_norm: Tensor,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub k_ctx_norm: Tensor,
    pub wq: QWeight,
    pub wk: QWeight,
    pub wv: QWeight,
    pub wo: QWeight,
    pub wk_ctx: QWeight,
    pub wv_ctx: QWeight,
    pub ffn_gate: QWeight,
    pub ffn_up: QWeight,
    pub ffn_down: QWeight,
}

/// Pre-allocated GPU scratch for DSpark (zero per-step Vulkan allocations).
pub(super) struct DsparkScratch {
    pub(super) max_block: usize,
    pub(super) cur: Tensor,            // F32 [max_block, hidden]
    pub(super) x_h: Tensor,            // F32 [max_block, hidden]
    pub(super) post_attn: Tensor,      // F32 [max_block, hidden]
    pub(super) q: Tensor,              // F32 [max_block, q_w]
    pub(super) k: Tensor,              // F32 [max_block, kv_w]
    pub(super) v: Tensor,              // F32 [max_block, kv_w]
    pub(super) attn_partial: Tensor, // F32 [max_block, n_head, DSPARK_SPLIT_MAX_CHUNKS + 1, 130]
    pub(super) attn_out: Tensor,     // F32 [max_block, q_w]
    pub(super) wo_out: Tensor,       // F32 [max_block, hidden]
    pub(super) gate: Tensor,         // F32 [max_block, ff]
    pub(super) up: Tensor,           // F32 [max_block, ff]
    pub(super) mid: Tensor,          // F32 [max_block, ff]
    pub(super) down: Tensor,         // F32 [max_block, hidden]
    pub(super) hidden_norm: Tensor,  // F32 [max_block, hidden]
    pub(super) rnn_state: Tensor,    // F32 [rank]
    pub(super) joint_in: Tensor,     // F32 [1, 2*rank + 2*hidden]
    pub(super) joint_out: Tensor,    // F32 [1, 3*rank]
    pub(super) latent: Tensor,       // F32 [1, rank]
    pub(super) corr: Tensor,         // F32 [1, hidden]
    pub(super) combined: Tensor,     // F32 [1, hidden]
    pub(super) logits_raw: Tensor, // F32 [vocab_padded] ([max_block - 1, vocab_padded] for `Vocab`)
    pub(super) draft_part_val: Tensor, // F32 [160]
    pub(super) draft_part_idx: Tensor, // U32 [160]
    pub(super) best_toks: Tensor, // U32 [max_block] (slot 0 = anchor, 1..block = drafts)
    pub(super) sampler: SamplerScratch,
}

/// Loaded Inkling 2 Mini DSpark drafter (100% GPU).
pub struct Inkling2Dspark {
    pub cfg: DsparkConfig,
    pub bytes: usize,
    pub(super) _mapped: Mapped,
    pub(super) output_norm: Tensor,
    pub mask_embd: Tensor,
    /// Softmax-normalized fusion weights on GPU: `[n_layer + 1, n_target]` F32.
    pub fuse_weights: Tensor,
    pub dspark_norm: Tensor,
    pub(super) markov_w1: QWeight,
    pub(super) joint_proj: QWeight,
    pub(super) joint_proj_b: Tensor,
    pub(super) markov_out: MarkovOut,
    pub layers: Vec<DsparkLayerW>,
    pub(super) scratch: DsparkScratch,
    /// The draft head `unembed_slots` may unembed several slots of in one GEMV
    /// (`measure_batched_unembed`); `None` unembeds them one at a time.
    pub(super) batched_unembed: Option<BatchedUnembed>,
}

/// A draft head measured by `Inkling2Dspark::measure_batched_unembed`: its type and
/// shape, and the most rows one GEMV of it gives the bits of one-row GEMVs for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BatchedUnembed {
    pub(super) ty: crate::gguf::GgmlType,
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) max_rows: usize,
}

impl BatchedUnembed {
    /// How many rows of `head` one GEMV may take: the measured count for the
    /// measured head, 1 for any other.
    pub(super) fn rows_per_gemv(&self, head: &QWeight) -> usize {
        if (self.ty, self.rows, self.cols) == (head.ty, head.rows, head.cols) {
            self.max_rows
        } else {
            1
        }
    }
}

/// How the Markov head's latent `z` reaches a draft slot's logits.
pub(super) enum MarkovOut {
    /// Lily layout and `mtp.safetensors`: `combined = h + hidden_out(z) + b`, then the
    /// target unembedding (fused with the argmax for Q4_0 and Q2_K heads).
    Hidden { w: QWeight, b: Tensor },
    /// Mainline layout: `logits = unembed(h) + markov_w2(z) + b` over the unpadded
    /// vocabulary. `logits` is the `[vocab_unpadded]` scratch for `markov_w2(z)`.
    /// Costs one `[vocab, rank]` GEMV per draft slot (102 MB of BF16 at rank 256),
    /// and the unembedding cannot use the fused `draft_head_*_argmax` kernels of
    /// Q4_0 and Q2_K heads. It saves the other way: `unembed(h)` does not depend on
    /// `z`, so one GEMV can unembed every slot's row (`unembed_slots`), where `Hidden`
    /// reads the head once per slot. With a Q4_K head on a base M5 a draft step then
    /// costs about the same with either layout (`docs/inkling2.md`).
    Vocab { w: QWeight, b: Tensor, logits: Tensor },
}

/// Per-session DSpark GPU KV cache (stores context KV from target features in F16).
pub struct DsparkState {
    pub k_ctx: Vec<Tensor>, // per layer: F16 [capacity, n_head_kv * head_dim]
    pub v_ctx: Vec<Tensor>,
    pub f_rnn_last: Tensor, // F32 [hidden]
    pub pos: usize,
    pub capacity: usize,
    pub max_capacity: usize,
    pub kv_w: usize,
}

impl DsparkState {
    pub fn new(
        ctx: &MetalContext,
        cfg: &DsparkConfig,
        capacity: usize,
        max_capacity: usize,
    ) -> Result<Self> {
        let max_cap = max_capacity.max(64);
        let cap = capacity.clamp(64, max_cap);
        let kv_w = cfg.n_head_kv * cfg.head_dim;
        let mut k_ctx = Vec::with_capacity(cfg.n_layer);
        let mut v_ctx = Vec::with_capacity(cfg.n_layer);
        for _ in 0..cfg.n_layer {
            k_ctx.push(Tensor::zeros(ctx, &[cap, kv_w], DType::F16)?);
            v_ctx.push(Tensor::zeros(ctx, &[cap, kv_w], DType::F16)?);
        }
        Ok(Self {
            k_ctx,
            v_ctx,
            f_rnn_last: Tensor::zeros(ctx, &[cfg.hidden], DType::F32)?,
            pos: 0,
            capacity: cap,
            max_capacity: max_cap,
            kv_w,
        })
    }

    pub fn reset(&mut self) {
        self.f_rnn_last.zero_fill();
        self.pos = 0;
    }

    pub fn ensure_capacity(&mut self, ctx: &MetalContext, tokens: usize) -> Result<()> {
        if tokens <= self.capacity {
            return Ok(());
        }
        ensure!(
            tokens <= self.max_capacity,
            "dspark context {tokens} exceeds {}",
            self.max_capacity
        );
        let mut new_cap = self.capacity.max(64);
        while new_cap < tokens {
            new_cap = (new_cap * 2).min(self.max_capacity);
        }
        let copy_bytes = self.pos * self.kv_w * 2;
        for l in 0..self.k_ctx.len() {
            let nk = Tensor::zeros(ctx, &[new_cap, self.kv_w], DType::F16)?;
            let nv = Tensor::zeros(ctx, &[new_cap, self.kv_w], DType::F16)?;
            if copy_bytes > 0 {
                crate::engine::cache::host_copy(&self.k_ctx[l], &nk, copy_bytes);
                crate::engine::cache::host_copy(&self.v_ctx[l], &nv, copy_bytes);
            }
            self.k_ctx[l] = nk;
            self.v_ctx[l] = nv;
        }
        self.capacity = new_cap;
        Ok(())
    }
}

fn read_f32_tensor(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let info =
        g.tensor(name).with_context(|| format!("DSpark missing tensor {name}"))?;
    let mut file = std::fs::File::open(&g.path)?;
    use std::io::{Read, Seek, SeekFrom};
    file.seek(SeekFrom::Start(info.offset))?;
    let mut raw = vec![0u8; info.bytes as usize];
    file.read_exact(&mut raw)?;
    let n = info.row_len() * info.rows();
    let mut out = vec![0.0f32; n];
    crate::gguf::dequantize(info.ty, &raw, &mut out)?;
    Ok(out)
}

fn load_f32_gpu(ctx: &MetalContext, g: &Gguf, name: &str) -> Result<Tensor> {
    let v = read_f32_tensor(g, name)?;
    let len = v.len();
    Tensor::from_f32(ctx, &v, &[len])
}

impl Inkling2Dspark {
    pub fn load(ctx: &MetalContext, path: &Path, target: &Config) -> Result<Self> {
        if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            return super::native::load_dspark(ctx, path, target);
        }
        let g = Gguf::open(path)?;
        let cfg = DsparkConfig::from_gguf(&g, target)?;
        let layout = GgufLayout::detect(&g)?;
        let mapped = Mapped::map(ctx, &g)?;
        let h = cfg.hidden;
        let rank = cfg.markov_rank;

        // `from_gguf` (`check_tensors`) checked that every tensor read here exists with
        // its shape, and the mask and the mainline fusion values, before `find_beside`
        // chose this file.
        let output_norm = load_f32_gpu(ctx, &g, "output_norm.weight")?;
        let mask_row = single_mask_row(read_f32_tensor(&g, "mask_embd.weight")?, h)?;
        let mask_embd = Tensor::from_f32(ctx, &mask_row, &[h])?;
        let dspark_norm = load_f32_gpu(ctx, &g, layout.markov_ctx_norm_name())?;
        let markov_w1 = mapped.q("markov_w1.weight")?;
        let joint_proj = mapped.q("joint_proj.weight")?;
        let joint_proj_b = load_f32_gpu(ctx, &g, "joint_proj.bias")?;
        let markov_out = match layout {
            GgufLayout::Lily => MarkovOut::Hidden {
                w: mapped.q("dspark_hidden_out.weight")?,
                b: load_f32_gpu(ctx, &g, "dspark_hidden_out.bias")?,
            },
            GgufLayout::Mainline => {
                let w = mapped.q("markov_w2.weight")?;
                let b = if g.tensor("markov_w2.bias").is_some() {
                    read_f32_tensor(&g, "markov_w2.bias")?
                } else {
                    vec![0.0; w.rows]
                };
                let b = Tensor::from_f32(ctx, &b, &[w.rows])?;
                let logits = Tensor::zeros(ctx, &[w.rows], DType::F32)?;
                MarkovOut::Vocab { w, b, logits }
            }
        };

        let nt = cfg.target_layers.len();
        let fuse_flat = match layout {
            GgufLayout::Lily => {
                softmax_rows(&read_f32_tensor(&g, "dspark_fuse.weight")?, nt)
            }
            GgufLayout::Mainline => {
                // Already softmaxed by the converter (`mix_name`).
                let mut flat = Vec::with_capacity((cfg.n_layer + 1) * nt);
                for row in 0..=cfg.n_layer {
                    flat.extend(read_f32_tensor(&g, &mix_name(row, cfg.n_layer))?);
                }
                flat
            }
        };
        let fuse_weights = Tensor::from_f32(ctx, &fuse_flat, &[cfg.n_layer + 1, nt])?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let n = |s: &str| format!("blk.{i}.{s}");
            layers.push(DsparkLayerW {
                attn_norm: load_f32_gpu(ctx, &g, &n("attn_norm.weight"))?,
                ffn_norm: load_f32_gpu(ctx, &g, &n("ffn_norm.weight"))?,
                dflare_norm: load_f32_gpu(ctx, &g, &n(layout.ctx_norm_name()))?,
                q_norm: load_f32_gpu(ctx, &g, &n("attn_q_norm.weight"))?,
                k_norm: load_f32_gpu(ctx, &g, &n("attn_k_norm.weight"))?,
                k_ctx_norm: load_f32_gpu(ctx, &g, &n("attn_k_ctx_norm.weight"))?,
                wq: mapped.q(&n("attn_q.weight"))?,
                wk: mapped.q(&n("attn_k.weight"))?,
                wv: mapped.q(&n("attn_v.weight"))?,
                wo: mapped.q(&n("attn_output.weight"))?,
                wk_ctx: mapped.q(&n("attn_k_ctx.weight"))?,
                wv_ctx: mapped.q(&n("attn_v_ctx.weight"))?,
                ffn_gate: mapped.q(&n("ffn_gate.weight"))?,
                ffn_up: mapped.q(&n("ffn_up.weight"))?,
                ffn_down: mapped.q(&n("ffn_down.weight"))?,
            });
        }

        let max_block = cfg.block_size.max(8);
        // The mainline layout unembeds every draft slot's row at once (`draft`).
        let logit_rows = match markov_out {
            MarkovOut::Vocab { .. } => max_block - 1,
            MarkovOut::Hidden { .. } => 1,
        };
        let qw = cfg.n_head * cfg.head_dim;
        let kw = cfg.n_head_kv * cfg.head_dim;
        let nl = cfg.n_layer.max(1);
        let scratch = DsparkScratch {
            max_block,
            cur: Tensor::zeros(ctx, &[max_block, h], DType::F32)?,
            x_h: Tensor::zeros(ctx, &[nl * max_block, h], DType::F32)?,
            post_attn: Tensor::zeros(ctx, &[max_block, h], DType::F32)?,
            q: Tensor::zeros(ctx, &[max_block, qw], DType::F32)?,
            k: Tensor::zeros(ctx, &[nl * max_block, kw], DType::F32)?,
            v: Tensor::zeros(ctx, &[nl * max_block, kw], DType::F32)?,
            attn_partial: Tensor::zeros(
                ctx,
                &[max_block, cfg.n_head, ik::DSPARK_SPLIT_MAX_CHUNKS + 1, 130],
                DType::F32,
            )?,
            attn_out: Tensor::zeros(ctx, &[max_block, qw], DType::F32)?,
            wo_out: Tensor::zeros(ctx, &[max_block, h], DType::F32)?,
            gate: Tensor::zeros(ctx, &[max_block, cfg.ff], DType::F32)?,
            up: Tensor::zeros(ctx, &[max_block, cfg.ff], DType::F32)?,
            mid: Tensor::zeros(ctx, &[max_block, cfg.ff], DType::F32)?,
            down: Tensor::zeros(ctx, &[max_block, h], DType::F32)?,
            hidden_norm: Tensor::zeros(ctx, &[max_block, h], DType::F32)?,
            rnn_state: Tensor::zeros(ctx, &[rank], DType::F32)?,
            joint_in: Tensor::zeros(ctx, &[1, 2 * rank + 2 * h], DType::F32)?,
            joint_out: Tensor::zeros(ctx, &[1, 3 * rank], DType::F32)?,
            latent: Tensor::zeros(ctx, &[1, rank], DType::F32)?,
            corr: Tensor::zeros(ctx, &[1, h], DType::F32)?,
            combined: Tensor::zeros(ctx, &[1, h], DType::F32)?,
            logits_raw: Tensor::zeros(
                ctx,
                &[logit_rows * target.vocab_padded],
                DType::F32,
            )?,
            draft_part_val: Tensor::zeros(
                ctx,
                &[target.vocab_unpadded.div_ceil(32).max(1)],
                DType::F32,
            )?,
            draft_part_idx: Tensor::zeros(
                ctx,
                &[target.vocab_unpadded.div_ceil(32).max(1)],
                DType::U32,
            )?,
            best_toks: Tensor::zeros(ctx, &[max_block], DType::U32)?,
            sampler: SamplerScratch::new(ctx, target.vocab_unpadded)?,
        };

        Ok(Self {
            cfg,
            bytes: g.file_len as usize,
            _mapped: mapped,
            output_norm,
            mask_embd,
            fuse_weights,
            dspark_norm,
            markov_w1,
            joint_proj,
            joint_proj_b,
            markov_out,
            layers,
            scratch,
            batched_unembed: None,
        })
    }

    /// For a mainline-layout drafter, measures how many draft slots one GEMV of the
    /// draft `head` may unembed, and keeps it for `draft`. Each row of a GEMV over
    /// several rows must carry the bits of a one-row GEMV, or the drafts would change
    /// with the batching. Whether it does depends on the kernel `dispatch_linear`
    /// takes, and that on the GPU (matrix units, the G16 kernels), the head's type
    /// and size and the row count; so it is measured on the head itself, once at
    /// load: at most 13 GEMVs of the head at 7 slots. `None` for the lily layout,
    /// else the most rows one GEMV takes (0: one at a time).
    pub fn measure_batched_unembed(
        &mut self,
        ctx: &MetalContext,
        head: &QWeight,
    ) -> Result<Option<usize>> {
        self.batched_unembed = None;
        if !matches!(self.markov_out, MarkovOut::Vocab { .. }) {
            return Ok(None);
        }
        let slots = (self.scratch.max_block - 1).min(MAX_DRAFTS);
        // The measurement only decides the batching: if it cannot run, the drafts
        // take one-row GEMVs as before, and their own errors surface there.
        let max_rows = Self::batched_rows_exact(ctx, head, slots).unwrap_or(1);
        if max_rows >= 2 {
            self.batched_unembed = Some(BatchedUnembed {
                ty: head.ty,
                rows: head.rows,
                cols: head.cols,
                max_rows,
            });
        }
        Ok(Some(if max_rows >= 2 { max_rows } else { 0 }))
    }

    /// The most rows `m <= slots` for which `dispatch_linear` over `2..=m` rows of
    /// `head` gives every row the bits of the one-row call, on fixed inputs in
    /// [-1, 1); 1 when two rows already differ or a GEMV of two rows cannot run.
    fn batched_rows_exact(
        ctx: &MetalContext,
        head: &QWeight,
        slots: usize,
    ) -> Result<usize> {
        if slots < 2 {
            return Ok(1);
        }
        let (n, h) = (head.rows, head.cols);
        let x: Vec<f32> = (0..slots * h)
            .map(|i| ((i as f64 * 0.618_033_988_749_895).fract() * 2.0 - 1.0) as f32)
            .collect();
        let x = Tensor::from_f32(ctx, &x, &[slots, h])?;
        let one = Tensor::zeros(ctx, &[slots * n], DType::F32)?;
        let many = Tensor::zeros(ctx, &[slots * n], DType::F32)?;
        let pass = ctx.begin()?;
        for r in 0..slots {
            let (xr, yr) = (x.view(r * h, &[h])?, one.view(r * n, &[n])?);
            Self::dispatch_linear(ctx, &pass, head, &xr, &yr, 1)?;
        }
        pass.commit_wait()?;
        let want = one.to_f32()?;
        // A GEMV of several rows that cannot run here (a kernel this build lacks, a
        // width the GEMM refuses) ends the measurement like one that rounds
        // differently: the drafts then take one-row GEMVs, which ran above.
        let rows_match = |m: usize| -> Result<bool> {
            let pass = ctx.begin()?;
            let (xm, ym) = (x.view(0, &[m, h])?, many.view(0, &[m, n])?);
            Self::dispatch_linear(ctx, &pass, head, &xm, &ym, m)?;
            pass.commit_wait()?;
            let got = ym.to_f32()?;
            Ok(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()))
        };
        let mut exact = 1;
        for m in 2..=slots {
            if !rows_match(m).unwrap_or(false) {
                break;
            }
            exact = m;
        }
        Ok(exact)
    }

    fn use_cmat_q4_0(ctx: &MetalContext, ws: &[&QWeight], rows: usize) -> bool {
        let Some(&w0) = ws.first() else {
            return false;
        };
        let total_rows: usize = ws.iter().map(|w| w.rows).sum();
        let max_rows = ws.iter().map(|w| w.rows).max().unwrap_or(0);
        ctx.matrix_units()
            && 256 <= ctx.max_workgroup_invocations()
            && (2..=16).contains(&rows)
            && w0.ty == crate::gguf::GgmlType::Q4_0
            && w0.cols.is_multiple_of(32)
            && total_rows >= 512
            && max_rows.saturating_mul(w0.row_bytes / 2) < (1usize << 31)
            && ws
                .iter()
                .all(|w| w.ty == crate::gguf::GgmlType::Q4_0 && w.cols == w0.cols)
    }

    fn dispatch_linear(
        ctx: &MetalContext,
        pass: &crate::metal::ComputePass<'_>,
        w: &QWeight,
        x: &Tensor,
        y: &Tensor,
        rows: usize,
    ) -> Result<()> {
        if ctx.matrix_units()
            && w.ty == crate::gguf::GgmlType::Bf16
            && w.cols.is_multiple_of(64)
            && rows <= 16
        {
            return k::gemv_cmat_bf16_sets(ctx, pass, &[(w, y)], x, rows);
        }
        if Self::use_cmat_q4_0(ctx, &[w], rows) {
            return k::gemv_cmat_q4_0_sets(ctx, pass, &[(w, y)], x, rows);
        }
        if rows <= k::GemvMode::Standard.max_rows_for(ctx, w) {
            k::GemvMode::Standard.sets_chunked(ctx, pass, &[(w, y)], x, rows)
        } else {
            k::gemm(ctx, pass, w, x, y, rows)
        }
    }

    /// The mainline layout's `unembed(h)` for every draft slot: `hidden` holds the
    /// `rows` slots' rows, `logits_raw` gets `rows` rows of `unembed.rows` logits
    /// (`vocab_head` adds the rest). The rows do not depend on the Markov chain, so
    /// GEMVs of up to `per_gemv` rows read the head once per GEMV instead of once
    /// per slot; `draft` takes the count `measure_batched_unembed` found to give the
    /// bits of one-row GEMVs (1 elsewhere), so the drafts are the same either way.
    fn unembed_slots(
        ctx: &MetalContext,
        pass: &crate::metal::ComputePass<'_>,
        unembed: &QWeight,
        hidden: &Tensor,
        logits_raw: &Tensor,
        rows: usize,
        per_gemv: usize,
    ) -> Result<()> {
        ensure!(
            rows * unembed.rows <= logits_raw.numel(),
            "DSpark logits scratch holds {} values, {rows} slots need {}",
            logits_raw.numel(),
            rows * unembed.rows
        );
        let (n, h) = (unembed.rows, unembed.cols);
        let per_gemv = per_gemv.max(1);
        for off in (0..rows).step_by(per_gemv) {
            let m = per_gemv.min(rows - off);
            let x = hidden.view(off * h, &[m, h])?;
            let y = logits_raw.view(off * n, &[m, n])?;
            Self::dispatch_linear(ctx, pass, unembed, &x, &y, m)?;
        }
        Ok(())
    }

    /// One mainline draft slot's head after `unembed_slots`: `markov_w2(z)` into
    /// `markov`, its sum with `unembed(h)` and the bias in place over the slot's `vocab`
    /// logits, then the greedy argmax into `out_tok`.
    #[allow(clippy::too_many_arguments)]
    fn vocab_head(
        ctx: &MetalContext,
        pass: &crate::metal::ComputePass<'_>,
        w2: &QWeight,
        b: &Tensor,
        z: &Tensor,
        markov: &Tensor,
        logits: &Tensor,
        vocab: usize,
        sampler: &SamplerScratch,
        out_tok: &Tensor,
    ) -> Result<()> {
        Self::dispatch_linear(ctx, pass, w2, z, markov, 1)?;
        // Also orders `unembed_slots`, dispatched before the slot loop.
        pass.memory_barrier()?;
        ik::add3(ctx, pass, logits, markov, b, logits, vocab)?;
        pass.memory_barrier()?;
        sample_f32(ctx, pass, logits, sampler, &SamplingParams::greedy(), 0, out_tok)
    }

    /// Keep each projection paired with its destination when dispatching KV,
    /// QKV or gate/up together. The fallback preserves the same projection order.
    fn dispatch_projections<const N: usize>(
        ctx: &MetalContext,
        pass: &crate::metal::ComputePass<'_>,
        sets: [(&QWeight, &Tensor); N],
        x: &Tensor,
        rows: usize,
    ) -> Result<()> {
        let weights = sets.map(|(w, _)| w);
        let first = weights[0];
        if ctx.matrix_units()
            && weights.iter().all(|w| w.ty == crate::gguf::GgmlType::Bf16)
            && weights.iter().all(|w| w.cols == first.cols)
            && first.cols.is_multiple_of(64)
            && rows <= 16
        {
            return k::gemv_cmat_bf16_sets(ctx, pass, &sets, x, rows);
        }
        if Self::use_cmat_q4_0(ctx, &weights, rows) {
            return k::gemv_cmat_q4_0_sets(ctx, pass, &sets, x, rows);
        }
        if weights.iter().all(|w| w.ty == first.ty)
            && weights
                .iter()
                .all(|w| rows <= k::GemvMode::Standard.max_rows_for(ctx, w))
        {
            return k::GemvMode::Standard.sets_chunked(ctx, pass, &sets, x, rows);
        }
        for (w, y) in sets {
            Self::dispatch_linear(ctx, pass, w, x, y, rows)?;
        }
        Ok(())
    }

    /// Encodes 100% GPU feature fusion + K_ctx/V_ctx projection + K_ctx norm/RoPE + F16 KV store
    /// + `f_rnn_last` update into `pass` for `rows <= scratch.max_block` (zero CPU round-trips!).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_inject(
        &self,
        ctx: &MetalContext,
        pass: &crate::metal::ComputePass<'_>,
        state: &mut DsparkState,
        cap: &Tensor,
        cap_stride: usize,
        rows: usize,
        pos0: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let sc = &self.scratch;
        ensure!(rows <= sc.max_block, "encode_inject rows {rows} > {}", sc.max_block);
        let h = self.cfg.hidden;
        let hd = self.cfg.head_dim;
        let nkv = self.cfg.n_head_kv;
        let kv_w = nkv * hd;
        let nt = self.cfg.target_layers.len();
        let nl = self.cfg.n_layer;
        let mut xvs = Vec::with_capacity(nl);
        let mut kvs = Vec::with_capacity(nl);
        let mut vvs = Vec::with_capacity(nl);
        for il in 0..nl {
            xvs.push(sc.x_h.view(il * sc.max_block * h, &[rows, h])?);
            kvs.push(sc.k.view(il * sc.max_block * kv_w, &[rows, kv_w])?);
            vvs.push(sc.v.view(il * sc.max_block * kv_w, &[rows, kv_w])?);
        }
        // Wave 1: all n_layer feature fusions + f_rnn_last in parallel!
        for (il, x) in xvs.iter().enumerate() {
            let l = &self.layers[il];
            let fw = self.fuse_weights.view(il * nt, &[nt])?;
            ik::dspark_fuse_norm(
                ctx,
                pass,
                cap,
                &fw,
                &l.dflare_norm,
                x,
                rows,
                h,
                cap_stride,
                nt,
                self.cfg.rms_eps,
                0,
            )?;
        }
        let fw_rnn = self.fuse_weights.view(nl * nt, &[nt])?;
        ik::dspark_fuse_norm(
            ctx,
            pass,
            cap,
            &fw_rnn,
            &self.dspark_norm,
            &state.f_rnn_last,
            1,
            h,
            cap_stride,
            nt,
            self.cfg.rms_eps,
            rows - 1,
        )?;
        pass.memory_barrier()?;
        // Wave 2: all n_layer wk_ctx/wv_ctx projections in parallel!
        for (il, x) in xvs.iter().enumerate() {
            let l = &self.layers[il];
            Self::dispatch_projections(
                ctx,
                pass,
                [(&l.wk_ctx, &kvs[il]), (&l.wv_ctx, &vvs[il])],
                x,
                rows,
            )?;
        }
        pass.memory_barrier()?;
        // Wave 3: all n_layer QK-norm/RoPE + F16 ctx KV store in parallel!
        for il in 0..nl {
            let l = &self.layers[il];
            ik::dspark_qk_rope(
                ctx,
                pass,
                &kvs[il],
                &l.k_ctx_norm,
                Some(&vvs[il]),
                Some(&state.k_ctx[il]),
                Some(&state.v_ctx[il]),
                rows,
                nkv,
                hd,
                pos0,
                self.cfg.rms_eps,
                self.cfg.rope_theta,
            )?;
        }
        state.pos = pos0 + rows;
        Ok(())
    }

    /// Injects arbitrary `rows` (including large prefill chunks `> max_block`) on GPU in 1 pass.
    pub fn inject_gpu(
        &self,
        ctx: &MetalContext,
        state: &mut DsparkState,
        cap: &Tensor,
        cap_stride: usize,
        rows: usize,
        pos0: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        state.ensure_capacity(ctx, pos0 + rows)?;
        if rows <= self.scratch.max_block {
            let pass = ctx.begin_concurrent()?;
            self.encode_inject(ctx, &pass, state, cap, cap_stride, rows, pos0)?;
            pass.commit_wait()?;
            return Ok(());
        }
        let h = self.cfg.hidden;
        let hd = self.cfg.head_dim;
        let nkv = self.cfg.n_head_kv;
        let kv_w = nkv * hd;
        let nt = self.cfg.target_layers.len();
        let tx = Tensor::zeros(ctx, &[rows, h], DType::F32)?;
        let tk = Tensor::zeros(ctx, &[rows, kv_w], DType::F32)?;
        let tv = Tensor::zeros(ctx, &[rows, kv_w], DType::F32)?;
        let pass = ctx.begin_concurrent()?;
        for il in 0..self.cfg.n_layer {
            let l = &self.layers[il];
            let fw = self.fuse_weights.view(il * nt, &[nt])?;
            ik::dspark_fuse_norm(
                ctx,
                &pass,
                cap,
                &fw,
                &l.dflare_norm,
                &tx,
                rows,
                h,
                cap_stride,
                nt,
                self.cfg.rms_eps,
                0,
            )?;
            pass.memory_barrier()?;
            k::gemm(ctx, &pass, &l.wk_ctx, &tx, &tk, rows)?;
            k::gemm(ctx, &pass, &l.wv_ctx, &tx, &tv, rows)?;
            pass.memory_barrier()?;
            ik::dspark_qk_rope(
                ctx,
                &pass,
                &tk,
                &l.k_ctx_norm,
                Some(&tv),
                Some(&state.k_ctx[il]),
                Some(&state.v_ctx[il]),
                rows,
                nkv,
                hd,
                pos0,
                self.cfg.rms_eps,
                self.cfg.rope_theta,
            )?;
            pass.memory_barrier()?;
        }
        let fw_rnn = self.fuse_weights.view(self.cfg.n_layer * nt, &[nt])?;
        ik::dspark_fuse_norm(
            ctx,
            &pass,
            cap,
            &fw_rnn,
            &self.dspark_norm,
            &state.f_rnn_last,
            1,
            h,
            cap_stride,
            nt,
            self.cfg.rms_eps,
            rows - 1,
        )?;
        pass.commit_wait()?;
        state.pos = pos0 + rows;
        Ok(())
    }

    pub(crate) fn best_toks_tensor(&self) -> &Tensor {
        &self.scratch.best_toks
    }

    pub(crate) fn rnn_state_tensor(&self) -> &Tensor {
        &self.scratch.rnn_state
    }

    /// Dynamic variant of [`encode_inject`] reading `kept = spec_meta[1]` and
    /// `row_off = spec_meta[4]` (`= kept - 1`) directly from GPU memory so
    /// target verify + DSpark inject + propose run in ONE command buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_inject_dynamic(
        &self,
        ctx: &MetalContext,
        pass: &crate::metal::ComputePass<'_>,
        state: &DsparkState,
        cap: &Tensor,
        cap_stride: usize,
        max_rows: usize,
        pos0: Param<'_>,
        spec_meta: &Tensor,
    ) -> Result<()> {
        let sc = &self.scratch;
        ensure!(
            max_rows <= sc.max_block,
            "encode_inject_dynamic rows {max_rows} > {}",
            sc.max_block
        );
        let h = self.cfg.hidden;
        let hd = self.cfg.head_dim;
        let nkv = self.cfg.n_head_kv;
        let kv_w = nkv * hd;
        let nt = self.cfg.target_layers.len();
        let nl = self.cfg.n_layer;
        let mut xvs = Vec::with_capacity(nl);
        let mut kvs = Vec::with_capacity(nl);
        let mut vvs = Vec::with_capacity(nl);
        for il in 0..nl {
            xvs.push(sc.x_h.view(il * sc.max_block * h, &[max_rows, h])?);
            kvs.push(sc.k.view(il * sc.max_block * kv_w, &[max_rows, kv_w])?);
            vvs.push(sc.v.view(il * sc.max_block * kv_w, &[max_rows, kv_w])?);
        }
        let (meta_buf, meta_off) = spec_meta.binding();
        let kept_param = Param::Gpu(meta_buf, meta_off + 4);
        let last_row_param = Param::Gpu(meta_buf, meta_off + 16);

        // Wave 1: all n_layer feature fusions + f_rnn_last in parallel!
        for (il, x) in xvs.iter().enumerate() {
            let l = &self.layers[il];
            let fw = self.fuse_weights.view(il * nt, &[nt])?;
            ik::dspark_fuse_norm(
                ctx,
                pass,
                cap,
                &fw,
                &l.dflare_norm,
                x,
                max_rows,
                h,
                cap_stride,
                nt,
                self.cfg.rms_eps,
                0,
            )?;
        }
        let fw_rnn = self.fuse_weights.view(nl * nt, &[nt])?;
        ik::dspark_fuse_norm_dyn(
            ctx,
            pass,
            cap,
            &fw_rnn,
            &self.dspark_norm,
            &state.f_rnn_last,
            1,
            h,
            cap_stride,
            nt,
            self.cfg.rms_eps,
            last_row_param,
        )?;
        pass.memory_barrier()?;
        // Wave 2: all n_layer wk_ctx/wv_ctx projections in parallel!
        for (il, x) in xvs.iter().enumerate() {
            let l = &self.layers[il];
            Self::dispatch_projections(
                ctx,
                pass,
                [(&l.wk_ctx, &kvs[il]), (&l.wv_ctx, &vvs[il])],
                x,
                max_rows,
            )?;
        }
        pass.memory_barrier()?;
        // Wave 3: all n_layer QK-norm/RoPE + F16 ctx KV store in parallel!
        for il in 0..nl {
            let l = &self.layers[il];
            ik::dspark_qk_rope_dyn(
                ctx,
                pass,
                &kvs[il],
                &l.k_ctx_norm,
                Some(&vvs[il]),
                Some(&state.k_ctx[il]),
                Some(&state.v_ctx[il]),
                max_rows,
                nkv,
                hd,
                pos0,
                kept_param,
                self.cfg.rms_eps,
                self.cfg.rope_theta,
            )?;
        }
        Ok(())
    }

    /// Split-K grids `((global_chunks, global_ck), (swa_chunks, swa_ck))` for `max_ctx_pos`.
    pub fn split_grids(&self, max_ctx_pos: usize) -> ((usize, usize), (usize, usize)) {
        (
            ik::dspark_split_grid(max_ctx_pos),
            ik::dspark_split_grid(max_ctx_pos.min(self.cfg.window)),
        )
    }

    /// Host-side staging before [`encode_propose`] (must be called while GPU is idle).
    pub fn prepare_propose(&self, anchor_token: u32) -> Result<()> {
        let sc = &self.scratch;
        sc.rnn_state.zero_fill();
        sc.best_toks.view(0, &[1])?.write_bytes(bytemuck::cast_slice(&[anchor_token]))
    }

    /// Reads drafted tokens `[1..block]` after the command buffer containing [`encode_propose`] completes.
    pub fn read_drafts(&self, n_drafts: usize) -> Result<Vec<u32>> {
        let block =
            (1 + n_drafts.min(self.cfg.block_size - 1)).min(self.scratch.max_block);
        let all_toks = self.scratch.best_toks.to_u32()?;
        Ok(all_toks[1..block].to_vec())
    }

    /// Encodes ALL 3 DFlare layers + `output_norm` + ALL `n_drafts` recurrent Markov head
    /// slots into a single `ComputePass` with ZERO CPU round-trips.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_propose(
        &self,
        ctx: &MetalContext,
        pass: &crate::metal::ComputePass<'_>,
        state: &DsparkState,
        anchor_embd_normed: &Tensor,
        target_output: &QWeight,
        vocab_unpadded: usize,
        pos: usize,
        n_drafts: usize,
    ) -> Result<()> {
        self.encode_propose_impl(
            ctx,
            pass,
            state,
            anchor_embd_normed,
            target_output,
            vocab_unpadded,
            Param::U32(pos as u32),
            None,
            state.pos,
            n_drafts,
        )
    }

    /// Dynamic variant of [`encode_propose`] reading `new_pos = spec_meta[3]` and
    /// `swa_ctx_start = spec_meta[5]` from GPU memory (`hd = 128`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_propose_dynamic(
        &self,
        ctx: &MetalContext,
        pass: &crate::metal::ComputePass<'_>,
        state: &DsparkState,
        anchor_embd_normed: &Tensor,
        target_output: &QWeight,
        vocab_unpadded: usize,
        max_ctx_pos: usize,
        spec_meta: &Tensor,
        n_drafts: usize,
    ) -> Result<()> {
        ensure!(self.cfg.head_dim == 128, "encode_propose_dynamic requires hd=128");
        let (meta_buf, meta_off) = spec_meta.binding();
        self.encode_propose_impl(
            ctx,
            pass,
            state,
            anchor_embd_normed,
            target_output,
            vocab_unpadded,
            Param::Gpu(meta_buf, meta_off + 12),
            Some((
                Param::Gpu(meta_buf, meta_off + 20),
                Param::Gpu(meta_buf, meta_off + 12),
            )),
            max_ctx_pos,
            n_drafts,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_propose_impl(
        &self,
        ctx: &MetalContext,
        pass: &crate::metal::ComputePass<'_>,
        state: &DsparkState,
        anchor_embd_normed: &Tensor,
        target_output: &QWeight,
        vocab_unpadded: usize,
        pos_param: Param<'_>,
        dyn_ctx: Option<(Param<'_>, Param<'_>)>,
        max_ctx_pos: usize,
        n_drafts: usize,
    ) -> Result<()> {
        let sc = &self.scratch;
        let block = (1 + n_drafts.min(self.cfg.block_size - 1)).min(sc.max_block);
        let h = self.cfg.hidden;
        let nh = self.cfg.n_head;
        let nkv = self.cfg.n_head_kv;
        let hd = self.cfg.head_dim;
        let qw = nh * hd;
        let kw = nkv * hd;
        let rank = self.cfg.markov_rank;

        let cur_v = sc.cur.view(0, &[block, h])?;
        let xh_v = sc.x_h.view(0, &[block, h])?;
        let post_v = sc.post_attn.view(0, &[block, h])?;
        let q_v = sc.q.view(0, &[block, qw])?;
        let k_v = sc.k.view(0, &[block, kw])?;
        let v_v = sc.v.view(0, &[block, kw])?;
        let ao_v = sc.attn_out.view(0, &[block, qw])?;
        let wo_v = sc.wo_out.view(0, &[block, h])?;
        let gate_v = sc.gate.view(0, &[block, self.cfg.ff])?;
        let up_v = sc.up.view(0, &[block, self.cfg.ff])?;
        let mid_v = sc.mid.view(0, &[block, self.cfg.ff])?;
        let down_v = sc.down.view(0, &[block, h])?;

        // The fused GRU kernel needs BF16 `markov_w1`/`joint_proj`; the lily layout's
        // fused `hidden_out` add also needs a BF16 `hidden_out`. The mainline layout has
        // no `hidden_out` and adds `markov_w2(z)` to the logits instead.
        let out_fusable = match &self.markov_out {
            MarkovOut::Hidden { w, .. } => w.ty == crate::gguf::GgmlType::Bf16,
            MarkovOut::Vocab { .. } => true,
        };
        let fused_markov = self.markov_w1.ty == crate::gguf::GgmlType::Bf16
            && self.joint_proj.ty == crate::gguf::GgmlType::Bf16
            && out_fusable
            && rank <= 512
            && rank.is_multiple_of(8)
            && h.is_multiple_of(8);

        ik::dspark_init_cur(
            ctx,
            pass,
            anchor_embd_normed,
            &self.mask_embd,
            &cur_v,
            block,
            h,
        )?;
        if !fused_markov {
            let ji_frnn = sc.joint_in.view(2 * rank + h, &[h])?;
            ik::copy_f32(ctx, pass, &state.f_rnn_last, &ji_frnn, h)?;
        }
        pass.memory_barrier()?;

        let hn_v = sc.hidden_norm.view(0, &[block, h])?;
        ik::rms_norm(
            ctx,
            pass,
            &cur_v,
            Some(&self.layers[0].attn_norm),
            &xh_v,
            block,
            h,
            self.cfg.rms_eps,
        )?;
        pass.memory_barrier()?;

        for il in 0..self.cfg.n_layer {
            let l = &self.layers[il];
            Self::dispatch_projections(
                ctx,
                pass,
                [(&l.wq, &q_v), (&l.wk, &k_v), (&l.wv, &v_v)],
                &xh_v,
                block,
            )?;
            pass.memory_barrier()?;
            ik::dspark_qk_rope_dyn(
                ctx,
                pass,
                &q_v,
                &l.q_norm,
                None,
                None,
                None,
                block,
                nh,
                hd,
                pos_param,
                Param::U32(block as u32),
                self.cfg.rms_eps,
                self.cfg.rope_theta,
            )?;
            ik::dspark_qk_rope_dyn(
                ctx,
                pass,
                &k_v,
                &l.k_norm,
                None,
                None,
                None,
                block,
                nkv,
                hd,
                pos_param,
                Param::U32(block as u32),
                self.cfg.rms_eps,
                self.cfg.rope_theta,
            )?;
            pass.memory_barrier()?;

            if let Some((swa_start_p, ctx_pos_p)) = dyn_ctx {
                let ctx_start_p =
                    if self.cfg.swa[il] { swa_start_p } else { Param::U32(0) };
                let max_ctx_len = if self.cfg.swa[il] {
                    max_ctx_pos.min(self.cfg.window)
                } else {
                    max_ctx_pos
                };
                ik::dspark_attn_split_dyn(
                    ctx,
                    pass,
                    &q_v,
                    &state.k_ctx[il],
                    &state.v_ctx[il],
                    &k_v,
                    &v_v,
                    &sc.attn_partial,
                    &ao_v,
                    nh,
                    nkv,
                    ctx_start_p,
                    ctx_pos_p,
                    max_ctx_len,
                    block,
                )?;
            } else {
                let ctx_start = if self.cfg.swa[il] && state.pos > self.cfg.window {
                    state.pos - self.cfg.window
                } else {
                    0
                };
                ik::dspark_attn_split(
                    ctx,
                    pass,
                    &q_v,
                    &state.k_ctx[il],
                    &state.v_ctx[il],
                    &k_v,
                    &v_v,
                    &sc.attn_partial,
                    &ao_v,
                    nh,
                    nkv,
                    hd,
                    ctx_start,
                    state.pos,
                    block,
                )?;
            }
            pass.memory_barrier()?;

            Self::dispatch_linear(ctx, pass, &l.wo, &ao_v, &wo_v, block)?;
            pass.memory_barrier()?;
            ik::add_rms_norm(
                ctx,
                pass,
                &cur_v,
                &wo_v,
                &l.ffn_norm,
                &post_v,
                &xh_v,
                block,
                h,
                self.cfg.rms_eps,
            )?;
            pass.memory_barrier()?;
            Self::dispatch_projections(
                ctx,
                pass,
                [(&l.ffn_gate, &gate_v), (&l.ffn_up, &up_v)],
                &xh_v,
                block,
            )?;
            pass.memory_barrier()?;
            ik::silu_mul(ctx, pass, &gate_v, &up_v, &mid_v, block * self.cfg.ff)?;
            pass.memory_barrier()?;
            Self::dispatch_linear(ctx, pass, &l.ffn_down, &mid_v, &down_v, block)?;
            pass.memory_barrier()?;
            if il + 1 < self.cfg.n_layer {
                ik::add_rms_norm(
                    ctx,
                    pass,
                    &post_v,
                    &down_v,
                    &self.layers[il + 1].attn_norm,
                    &cur_v,
                    &xh_v,
                    block,
                    h,
                    self.cfg.rms_eps,
                )?;
            } else {
                ik::add_rms_norm(
                    ctx,
                    pass,
                    &post_v,
                    &down_v,
                    &self.output_norm,
                    &cur_v,
                    &hn_v,
                    block,
                    h,
                    self.cfg.rms_eps,
                )?;
            }
            pass.memory_barrier()?;
        }

        let ji_rnn = sc.joint_in.view(0, &[rank])?;
        let ji_mk = sc.joint_in.view(rank, &[rank])?;
        let ji_h = sc.joint_in.view(2 * rank, &[h])?;
        let logits_unpadded = sc.logits_raw.view(0, &[vocab_unpadded])?;
        let greedy = SamplingParams::greedy();

        let rnn_alt = sc.joint_out.view(0, &[rank])?;
        if block > 1 && matches!(self.markov_out, MarkovOut::Vocab { .. }) {
            let drafts = sc.hidden_norm.view(h, &[block - 1, h])?;
            let per_gemv =
                self.batched_unembed.map_or(1, |b| b.rows_per_gemv(target_output));
            Self::unembed_slots(
                ctx,
                pass,
                target_output,
                &drafts,
                &sc.logits_raw,
                block - 1,
                per_gemv,
            )?;
        }
        for slot in 1..block {
            let prev_tok_v = sc.best_toks.view(slot - 1, &[1])?;
            let out_tok_v = sc.best_toks.view(slot, &[1])?;
            let h_slot = sc.hidden_norm.view(slot * h, &[h])?;

            if fused_markov {
                // Ping-pong rnn_in / rnn_out across slots to avoid cross-workgroup races.
                let (rnn_in, rnn_out) = if (slot & 1) == 1 {
                    (&sc.rnn_state, &rnn_alt)
                } else {
                    (&rnn_alt, &sc.rnn_state)
                };
                ik::dspark_markov_gru_bf16(
                    ctx,
                    pass,
                    &prev_tok_v,
                    rnn_in,
                    &self.markov_w1,
                    &h_slot,
                    &state.f_rnn_last,
                    &self.joint_proj,
                    &self.joint_proj_b,
                    rnn_out,
                    &sc.latent,
                    rank,
                    h,
                )?;
                pass.memory_barrier()?;

                if let MarkovOut::Hidden { w, b } = &self.markov_out {
                    ik::dspark_hidden_out_add_bf16(
                        ctx,
                        pass,
                        &sc.latent,
                        w,
                        &h_slot,
                        b,
                        &sc.combined,
                        h,
                        rank,
                    )?;
                    pass.memory_barrier()?;
                }
            } else {
                ik::copy_f32(ctx, pass, &sc.rnn_state, &ji_rnn, rank)?;
                ik::embed(ctx, pass, &prev_tok_v, &self.markov_w1, &ji_mk, 1)?;
                ik::copy_f32(ctx, pass, &h_slot, &ji_h, h)?;
                pass.memory_barrier()?;

                Self::dispatch_linear(
                    ctx,
                    pass,
                    &self.joint_proj,
                    &sc.joint_in,
                    &sc.joint_out,
                    1,
                )?;
                pass.memory_barrier()?;

                ik::dspark_gru(
                    ctx,
                    pass,
                    &sc.joint_out,
                    &self.joint_proj_b,
                    &sc.rnn_state,
                    &sc.latent,
                    rank,
                )?;
                pass.memory_barrier()?;

                if let MarkovOut::Hidden { w, b } = &self.markov_out {
                    Self::dispatch_linear(ctx, pass, w, &sc.latent, &sc.corr, 1)?;
                    pass.memory_barrier()?;

                    ik::add3(ctx, pass, &h_slot, &sc.corr, b, &sc.combined, h)?;
                    pass.memory_barrier()?;
                }
            }

            if let MarkovOut::Vocab { w, b, logits } = &self.markov_out {
                let slot_logits = sc
                    .logits_raw
                    .view((slot - 1) * target_output.rows, &[vocab_unpadded])?;
                Self::vocab_head(
                    ctx,
                    pass,
                    w,
                    b,
                    &sc.latent,
                    logits,
                    &slot_logits,
                    vocab_unpadded,
                    &sc.sampler,
                    &out_tok_v,
                )?;
            } else if target_output.ty == crate::gguf::GgmlType::Q4_0
                && target_output.cols == h
                && target_output.rows >= vocab_unpadded
                && h.is_multiple_of(32)
            {
                ik::draft_head_q4_0_argmax(
                    ctx,
                    pass,
                    &sc.combined,
                    target_output,
                    &sc.draft_part_val,
                    &sc.draft_part_idx,
                    &out_tok_v,
                    vocab_unpadded,
                )?;
            } else if target_output.ty == crate::gguf::GgmlType::Q2K
                && target_output.cols == h
                && target_output.rows >= vocab_unpadded
                && h.is_multiple_of(256)
            {
                ik::draft_head_q2_k_argmax(
                    ctx,
                    pass,
                    &sc.combined,
                    target_output,
                    &sc.draft_part_val,
                    &sc.draft_part_idx,
                    &out_tok_v,
                    vocab_unpadded,
                )?;
            } else {
                Self::dispatch_linear(
                    ctx,
                    pass,
                    target_output,
                    &sc.combined,
                    &sc.logits_raw,
                    1,
                )?;
                pass.memory_barrier()?;
                sample_f32(
                    ctx,
                    pass,
                    &logits_unpadded,
                    &sc.sampler,
                    &greedy,
                    0,
                    &out_tok_v,
                )?;
            }
            if slot + 1 < block {
                pass.memory_barrier()?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../tests/unit/inkling2/dspark.rs"]
mod tests;
