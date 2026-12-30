//! DFlash2 parallel block-diffusion speculative drafter shared across models
//! (`incoai/Qwen4-35B-A3B-DFlash2`, `RadixArk/Qwen4-35B-A3B-Dflash2`,
//! `incoai/Qwen3.8-Flash-Next-DFlash2`, `incoai/GLM-5.3-Flash-DFlash2`;
//! `architectures: ["DFlash2DraftModel"]`).
//!
//! Architecture summary (matching SGLang `srt/models/dflash.py` at commit
//! `c19e9c7d` and oMLX `v0.8.6rc1` PRs `#5941` / `#6059`):
//! - Taps `K = 5` target hidden states (`target_layer_ids`).
//!   - Causal checkpoints (`is_causal: true`, e.g. `incoai/Qwen4-35B-A3B-DFlash2`
//!     and `RadixArk/Qwen4-35B-A3B-Dflash2`)
//!     tap the already-computed `[m, H]` mixed attention input (`attn_hc`)
//!     entering layer `l + 1`.
//!   - Bidirectional checkpoints (`is_causal: false`, e.g.
//!     `incoai/Qwen3.8-Flash-Next-DFlash2` and `incoai/GLM-5.3-Flash-DFlash2`)
//!     tap the completed 0-based layer `l` output contracted across hyper-connection
//!     streams (`hidden_states.unflatten(-1, (hc_count, H)).mean(dim=-2)`).
//! - Context materialization projects concatenated `[N, K * H]` taps through
//!   `hidden_norm(fc(aux))` and writes `k_proj`/`v_proj` + `k_norm` + NeoX RoPE
//!   straight into a 5-layer power-of-two sliding KV ring (`RING_SLOTS = 4096`,
//!   `sliding_window = 2048`). Prompt prefill never runs the 5 draft layers; it
//!   only materializes the last `<= 2048` tokens of the prompt.
//! - Parallel block drafting feeds `[anchor, mask_id, ..., mask_id]` (`block_len`
//!   in `2..=block_size` for causal checkpoints, or always full `block_size` for
//!   bidirectional checkpoints since block attention is not prefix-invariant)
//!   through the target's `embed_tokens`, 5 GQA + SwiGLU layers wrapped with
//!   2-tap grouped causal dynamic convolutions, final `norm`, the target's
//!   `lm_head`, exact row-wise top-16, and the rank-256 bilinear Markov
//!   candidate selector — all in one GPU pass with zero CPU round-trips.

pub(crate) use crate::engine::proposals::{Proposals, VerifyCost};

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, ensure};
use half::bf16;
use serde::Deserialize;

use crate::engine::cache::Ring;
use crate::engine::{Segment, checkpoint};
use crate::gguf::GgmlType;
use crate::kernels::dflash2 as kd;
use crate::kernels::elementwise::{add_bf16, silu_mul_bf16};
use crate::kernels::norm::rmsnorm_bf16;
use crate::kernels::qwen_gguf::QWeight;
use crate::kernels::sample::{DraftDists, SamplingParams, draft_step};
use crate::kernels::{Arg, Pos};
use crate::metal::{BlitCopy, Buffer, ComputePass, MetalContext};
use crate::moe_ffn::{gguf_project_sets, prefix_rows, project_mat};
use crate::safetensors::{Checkpoint, SafetensorsDType};
use crate::tensor::{DType, Tensor};
use crate::weights::{GgufLinear, LinearWeights};

/// Target model geometry checked when validating a DFlash / DFlash2 checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DFlash2TargetInfo {
    pub hidden_size: usize,
    /// Storage row count of the target `lm_head` (and selector codebooks when
    /// padded, e.g. 201,024 on Inkling 2 Mini).
    pub vocab_size: usize,
    /// Real unpadded vocabulary size (`<= vocab_size`; e.g. 200,064 on Inkling 2
    /// Mini, equal to `vocab_size` on Qwen / GLM). Top-k selection never scores
    /// padded ids `>= valid_vocab_size`.
    pub valid_vocab_size: usize,
    pub num_hidden_layers: usize,
    /// Whether `target_layer_ids` may include `num_hidden_layers` to tap the
    /// post-final-norm state (true for Inkling 2 Mini's `[5, 23, 41, 48]`).
    pub allow_final_norm_tap: bool,
}

impl From<&crate::qwen4exp::config::Qwen4ExpConfig> for DFlash2TargetInfo {
    fn from(c: &crate::qwen4exp::config::Qwen4ExpConfig) -> Self {
        Self {
            hidden_size: c.hidden_size,
            vocab_size: c.vocab_size,
            valid_vocab_size: c.vocab_size,
            num_hidden_layers: c.num_hidden_layers,
            allow_final_norm_tap: false,
        }
    }
}

impl From<&crate::glm53::Config> for DFlash2TargetInfo {
    fn from(c: &crate::glm53::Config) -> Self {
        Self {
            hidden_size: c.hidden,
            vocab_size: c.vocab,
            valid_vocab_size: c.vocab,
            num_hidden_layers: c.n_trunk,
            allow_final_norm_tap: false,
        }
    }
}

impl From<&crate::qwen36::Config> for DFlash2TargetInfo {
    fn from(c: &crate::qwen36::Config) -> Self {
        Self {
            hidden_size: c.hidden,
            vocab_size: c.vocab,
            valid_vocab_size: c.vocab,
            num_hidden_layers: c.n_layer,
            allow_final_norm_tap: false,
        }
    }
}

impl From<&crate::inkling2::Config> for DFlash2TargetInfo {
    fn from(c: &crate::inkling2::Config) -> Self {
        Self {
            hidden_size: c.hidden,
            vocab_size: c.vocab_padded,
            valid_vocab_size: c.vocab_unpadded,
            num_hidden_layers: c.n_visits,
            allow_final_norm_tap: true,
        }
    }
}

/// Keep the reduction order identical for host- and GPU-selected anchors.
pub(crate) fn attention_chunks(pos: usize) -> usize {
    use crate::kernels::dflash2::ATTN_SPLIT_CHUNKS;
    if pos < 256 {
        1
    } else if pos < 1024 {
        8.min(ATTN_SPLIT_CHUNKS)
    } else {
        ATTN_SPLIT_CHUNKS
    }
}

/// Maximum DFlash2 block size supported (`anchor + up to 15 proposals`).
pub const MAX_BLOCK_SIZE: usize = 16;

/// Safety slack slots past `sliding_window` in the KV ring (`window + 32`
/// = `2080` for a 2048-token window), guaranteeing speculative writes up to 16
/// rows past the accepted prefix never alias live window entries at
/// `pos + 1 - window` while cutting ring memory nearly in half vs 4096 slots.
pub const RING_SLACK_SLOTS: usize = 32;

/// Maximum rows materialized per chunk inside `DFlash2Scratch` (`ctx_hidden`,
/// `ctx_k`, `ctx_v`, and `dequant` scratch). Longer prefill buffers loop in
/// chunks of `MAT_CHUNK_ROWS` with identical results.
pub const MAT_CHUNK_ROWS: usize = 256;

/// Sliding KV ring capacity (`sliding_window + RING_SLACK_SLOTS`).
/// Keeping `ring_slots >= window + 32` guarantees speculative writes up to 16
/// rows past the accepted prefix never alias live window entries at
/// `pos + 1 - window`.
pub fn ring_slots_for_window(window: usize) -> Result<usize> {
    window.checked_add(RING_SLACK_SLOTS).ok_or_else(|| {
        anyhow::anyhow!("DFlash2 sliding_window={window} overflows ring size")
    })
}

/// Geometric capacity for dynamically growing `full_attention` layers so
/// token-by-token decode growth stays amortized O(1).
pub fn full_ring_slots_for_tokens(tokens: usize) -> Result<usize> {
    tokens
        .checked_add(RING_SLACK_SLOTS)
        .and_then(usize::checked_next_power_of_two)
        .ok_or_else(|| anyhow::anyhow!("DFlash2 full capacity={tokens} overflows"))
}

/// When `final_logit_softcapping > 0`, controls whether softcapping applies
/// to unary logits before adding the bilinear Markov correction (default) or
/// to the combined edge score after adding the correction (`Inkling-2-Mini`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SoftcapMode {
    BeforeCorrection,
    AfterCorrection,
}

#[derive(Deserialize)]
struct DFlashSubConfigJson {
    #[serde(default)]
    block_size: Option<usize>,
    #[serde(default)]
    target_layer_ids: Option<Vec<usize>>,
    mask_token_id: u32,
    #[serde(default)]
    conv_kernel_size: Option<usize>,
    #[serde(default)]
    conv_group_size: Option<usize>,
    #[serde(default)]
    selector_rank: Option<usize>,
    #[serde(default = "default_top_k")]
    selector_top_k: usize,
    #[serde(default = "default_one")]
    output_multiplier: f32,
    #[serde(default)]
    final_logit_softcapping: Option<f32>,
    #[serde(default)]
    selector_softcap_mode: Option<String>,
}

fn default_top_k() -> usize {
    16
}
fn default_one() -> f32 {
    1.0
}

#[derive(Deserialize)]
struct RopeParametersJson {
    #[serde(default)]
    rope_theta: Option<f32>,
    #[serde(default)]
    partial_rotary_factor: Option<f32>,
}

#[derive(Deserialize)]
struct ConfigJson {
    #[serde(default)]
    architectures: Vec<String>,
    hidden_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default = "default_eps")]
    rms_norm_eps: f32,
    #[serde(default)]
    use_gemma_norm: bool,
    #[serde(default)]
    is_causal: Option<bool>,
    #[serde(default)]
    layer_types: Option<Vec<String>>,
    #[serde(default)]
    sliding_window: Option<usize>,
    #[serde(default)]
    rope_theta: Option<f32>,
    #[serde(default)]
    rope_parameters: Option<RopeParametersJson>,
    #[serde(default)]
    partial_rotary_factor: Option<f32>,
    #[serde(default)]
    block_size: Option<usize>,
    dflash_config: DFlashSubConfigJson,
}

fn default_eps() -> f32 {
    1e-6
}
fn default_window() -> usize {
    2048
}
fn default_theta() -> f32 {
    10_000_000.0
}

/// Validated DFlash / DFlash2 draft model configuration parsed from `config.json`.
#[derive(Clone, Debug)]
pub struct DFlash2Config {
    /// True for `DFlash2DraftModel` (dynamic convs + Markov selector), false
    /// for `DFlashDraftModel` (v1 block diffusion).
    pub is_v2: bool,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub valid_vocab_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    /// True when every draft layer is causal (e.g. `incoai/Qwen4-35B-A3B-DFlash2`
    /// or `RadixArk/Qwen4-35B-A3B-Dflash2`).
    pub is_causal: bool,
    /// Per-layer causality (`layer_types` + optional `is_causal` override,
    /// matching `z-lab/dflash/main/dflash/model.py`).
    pub layer_is_causal: Vec<bool>,
    /// Per-layer sliding window (`None` = full attention).
    pub layer_sliding_window: Vec<Option<usize>>,
    pub sliding_window: usize,
    pub ring_slots: usize,
    pub rope_theta: f32,
    pub block_size: usize,
    /// Target trunk layer outputs tapped (0-based).
    pub target_layer_ids: Vec<usize>,
    pub mask_token_id: u32,
    /// `0` for DFlash v1 (no dynamic convolutions); `>= 1` for DFlash2.
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    /// `0` for DFlash v1 (no bilinear Markov selector); `> 0` for DFlash2.
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub output_multiplier: f32,
    pub final_logit_softcapping: f32,
    pub softcap_mode: SoftcapMode,
    /// Digest of the checkpoint files and packing behind loaded weights,
    /// which a drafter section on disk has to match. Zero until they load.
    pub identity: [u8; 32],
}

impl DFlash2Config {
    pub fn from_dir(dir: &Path, target: impl Into<DFlash2TargetInfo>) -> Result<Self> {
        let path = dir.join("config.json");
        let bytes = std::fs::read(&path)
            .with_context(|| format!("reading DFlash2 {}", path.display()))?;
        Self::from_json(&bytes, target)
    }

    pub fn from_json(
        bytes: &[u8],
        target: impl Into<DFlash2TargetInfo>,
    ) -> Result<Self> {
        let target = target.into();
        let raw: ConfigJson =
            serde_json::from_slice(bytes).context("parsing DFlash2 config.json")?;
        let is_v2 = if raw.architectures.is_empty() {
            raw.dflash_config.selector_rank.is_some()
        } else if raw.architectures.iter().any(|a| a == "DFlash2DraftModel") {
            true
        } else if raw.architectures.iter().any(|a| a == "DFlashDraftModel") {
            false
        } else {
            anyhow::bail!(
                "unsupported DFlash architectures {:?} (expected DFlash2DraftModel or DFlashDraftModel)",
                raw.architectures
            );
        };
        ensure!(!raw.use_gemma_norm, "DFlash2 use_gemma_norm=true is not supported");
        let rope_theta = raw
            .rope_theta
            .or_else(|| raw.rope_parameters.as_ref().and_then(|rp| rp.rope_theta))
            .unwrap_or_else(default_theta);
        ensure!(
            rope_theta.is_finite() && rope_theta > 0.0,
            "invalid DFlash2 rope_theta={rope_theta}"
        );
        let partial_rotary_factor = raw
            .partial_rotary_factor
            .or_else(|| {
                raw.rope_parameters.as_ref().and_then(|rp| rp.partial_rotary_factor)
            })
            .unwrap_or(1.0);
        ensure!(
            (partial_rotary_factor - 1.0).abs() < 1e-6,
            "DFlash2 partial_rotary_factor={partial_rotary_factor} != 1.0"
        );
        ensure!(
            raw.hidden_size == target.hidden_size,
            "DFlash2 hidden_size {} != target {}",
            raw.hidden_size,
            target.hidden_size
        );
        ensure!(
            raw.vocab_size == target.vocab_size,
            "DFlash2 vocab_size {} != target {}",
            raw.vocab_size,
            target.vocab_size
        );
        ensure!(
            target.valid_vocab_size > 0 && target.valid_vocab_size <= target.vocab_size,
            "invalid valid_vocab_size {} for vocab_size {}",
            target.valid_vocab_size,
            target.vocab_size
        );
        ensure!(
            raw.num_hidden_layers > 0,
            "DFlash2 num_hidden_layers must be positive"
        );
        let head_dim =
            raw.head_dim.unwrap_or(raw.hidden_size / raw.num_attention_heads.max(1));
        ensure!(head_dim == 128, "DFlash2 requires head_dim=128, got {head_dim}");
        ensure!(
            raw.num_attention_heads > 0
                && raw.num_key_value_heads > 0
                && raw.num_attention_heads.is_multiple_of(raw.num_key_value_heads),
            "invalid DFlash2 head counts {}/{}",
            raw.num_attention_heads,
            raw.num_key_value_heads
        );
        let dc = raw.dflash_config;
        let block_size =
            dc.block_size.or(raw.block_size).unwrap_or(if is_v2 { 8 } else { 16 });
        ensure!(
            (2..=MAX_BLOCK_SIZE).contains(&block_size),
            "DFlash2 block_size={block_size} out of 2..={MAX_BLOCK_SIZE}"
        );
        let sliding_window = raw.sliding_window.unwrap_or_else(default_window);
        ensure!(
            sliding_window >= block_size,
            "DFlash2 sliding_window={sliding_window} must be >= block_size={block_size}"
        );
        let (layer_is_causal, layer_sliding_window) = if let Some(lt) = &raw.layer_types
        {
            ensure!(
                lt.len() == raw.num_hidden_layers,
                "DFlash layer_types length {} != num_hidden_layers {}",
                lt.len(),
                raw.num_hidden_layers
            );
            let mut lc = Vec::with_capacity(lt.len());
            let mut lw = Vec::with_capacity(lt.len());
            for t in lt {
                let is_sliding = match t.as_str() {
                    "sliding_attention" => true,
                    "full_attention" => false,
                    other => anyhow::bail!("unsupported DFlash layer_type {other:?}"),
                };
                lc.push(raw.is_causal.unwrap_or(is_sliding));
                lw.push(if is_sliding { Some(sliding_window) } else { None });
            }
            (lc, lw)
        } else {
            let causal = raw.is_causal.unwrap_or(is_v2);
            let win = if is_v2 || raw.sliding_window.is_some() {
                Some(sliding_window)
            } else {
                None
            };
            (vec![causal; raw.num_hidden_layers], vec![win; raw.num_hidden_layers])
        };
        let is_causal = layer_is_causal.iter().all(|&c| c);

        let target_layer_ids = dc.target_layer_ids.ok_or_else(|| {
            anyhow::anyhow!("DFlash2 config missing target_layer_ids")
        })?;
        let mut seen_taps = HashSet::with_capacity(target_layer_ids.len());
        let tap_upper = if target.allow_final_norm_tap {
            target.num_hidden_layers + 1
        } else if is_v2 && is_causal {
            target.num_hidden_layers.saturating_sub(1)
        } else {
            target.num_hidden_layers
        };
        ensure!(
            !target_layer_ids.is_empty()
                && target_layer_ids
                    .iter()
                    .all(|&l| seen_taps.insert(l) && l < tap_upper),
            "DFlash2 target_layer_ids {target_layer_ids:?} must be unique and < {tap_upper}"
        );
        ensure!(
            (dc.mask_token_id as usize) < raw.vocab_size,
            "DFlash2 mask_token_id {} >= vocab_size {}",
            dc.mask_token_id,
            raw.vocab_size
        );
        let conv_kernel_size = dc.conv_kernel_size.unwrap_or(if is_v2 { 2 } else { 0 });
        let conv_group_size =
            if conv_kernel_size > 0 { dc.conv_group_size.unwrap_or(16) } else { 0 };
        if conv_kernel_size > 0 {
            ensure!(
                conv_group_size > 0 && raw.hidden_size.is_multiple_of(conv_group_size),
                "invalid DFlash2 conv params kernel={conv_kernel_size} group={conv_group_size}"
            );
        }
        let selector_rank = if is_v2 {
            dc.selector_rank.ok_or_else(|| {
                anyhow::anyhow!("DFlash2DraftModel config missing selector_rank")
            })?
        } else {
            dc.selector_rank.unwrap_or(0)
        };
        if is_v2 {
            ensure!(
                selector_rank > 0 && selector_rank <= 512,
                "DFlash2 selector_rank={selector_rank} out of 1..=512"
            );
        } else {
            ensure!(
                selector_rank <= 512,
                "DFlash selector_rank={selector_rank} out of 0..=512"
            );
        }
        ensure!(
            (1..=16).contains(&dc.selector_top_k),
            "DFlash2 selector_top_k={} out of 1..=16",
            dc.selector_top_k
        );
        let softcap_mode = match dc.selector_softcap_mode.as_deref() {
            None | Some("before_correction") => SoftcapMode::BeforeCorrection,
            Some("after_correction") => SoftcapMode::AfterCorrection,
            Some(other) => {
                anyhow::bail!("unsupported selector_softcap_mode {other:?}")
            }
        };
        let ring_slots = ring_slots_for_window(sliding_window)?;
        Ok(Self {
            is_v2,
            hidden_size: raw.hidden_size,
            vocab_size: raw.vocab_size,
            valid_vocab_size: target.valid_vocab_size,
            num_hidden_layers: raw.num_hidden_layers,
            intermediate_size: raw.intermediate_size,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: raw.num_key_value_heads,
            head_dim,
            rms_norm_eps: raw.rms_norm_eps,
            is_causal,
            layer_is_causal,
            layer_sliding_window,
            sliding_window,
            ring_slots,
            rope_theta,
            block_size,
            target_layer_ids,
            mask_token_id: dc.mask_token_id,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            selector_top_k: dc.selector_top_k,
            output_multiplier: dc.output_multiplier,
            final_logit_softcapping: dc.final_logit_softcapping.unwrap_or(0.0),
            softcap_mode,
            identity: [0; 32],
        })
    }

    /// True if this checkpoint has a DFlash2 bilinear Markov candidate selector.
    pub fn has_selector(&self) -> bool {
        self.selector_rank > 0
    }

    /// True if this checkpoint has DFlash2 dynamic causal convolutions.
    pub fn has_conv(&self) -> bool {
        self.conv_kernel_size > 0
    }

    /// True if any draft layer uses full (unbounded) attention rather than a
    /// fixed sliding window (e.g. layer 5 of `z-lab/Qwen3.5-{4B,9B}-DFlash`).
    pub fn has_full_attention(&self) -> bool {
        self.layer_sliding_window.iter().any(Option::is_none)
    }

    /// Maximum draft proposals this checkpoint can emit per step (`block_size - 1`).
    pub fn max_drafts(&self) -> usize {
        self.block_size - 1
    }

    /// Number of block rows the draft transformer layers must process to
    /// predict `num_pred` tokens: full `block_size` for bidirectional DFlash2
    /// checkpoints trained at fixed block width (`incoai` checkpoints), or
    /// `num_pred + 1` for causal DFlash2 and variable-block DFlash v1
    /// (`z-lab/Qwen3.5-{4B,9B}-DFlash`).
    pub fn attn_block_len(&self, num_pred: usize) -> usize {
        if self.is_v2 && !self.is_causal {
            self.block_size
        } else {
            (num_pred + 1).min(self.block_size)
        }
    }

    /// Whether this checkpoint expects completed layer `l` outputs averaged
    /// across hyper-connection streams (`incoai` bidirectional DFlash2
    /// checkpoints) rather than `attn_hc`'s mixed input entering layer `l + 1`.
    pub fn uses_hc_mean_capture(&self) -> bool {
        self.is_v2 && !self.is_causal
    }

    /// Trunk layer index `layer_index` -> tap slice index `0..K` when this
    /// layer's mixed attention input (after optional PLE) feeds DFlash2's
    /// auxiliary features (`is_causal` checkpoints, matching oMLX's Qwen4 MoE
    /// capture).
    pub fn tap_index_at_layer_entry(&self, layer_index: usize) -> Option<usize> {
        if self.uses_hc_mean_capture() {
            return None;
        }
        layer_index
            .checked_sub(1)
            .and_then(|prev| self.target_layer_ids.iter().position(|&t| t == prev))
    }

    /// Trunk layer index `layer_index` -> tap slice index `0..K` when this
    /// completed layer's contracted HC stream mean feeds DFlash2's auxiliary
    /// features (`!is_causal` DFlash2 checkpoints, matching `incoai`'s Qwen3.8
    /// and GLM-5.3 capture patches).
    pub fn tap_index_at_layer_exit(&self, layer_index: usize) -> Option<usize> {
        if !self.uses_hc_mean_capture() {
            return None;
        }
        self.target_layer_ids.iter().position(|&t| t == layer_index)
    }

    /// Recommended `BF16` element count for a `dequant` / INT8 scratch tensor
    /// passed to `materialize_ctx` and `encode_draft_block_body`.
    pub fn dequant_scratch_elems(&self, max_prefill_rows: usize) -> usize {
        let k_fc = self.target_layer_ids.len() * self.hidden_size;
        let max_k = k_fc
            .max(self.intermediate_size)
            .max(self.num_attention_heads * self.head_dim);
        // `gemm_q8_0_i8_scratch_bytes(m, k)` needs ~m*k + overhead bytes
        // (~m*k/2 + m*16 BF16 elements); keep >= 16M BF16 (32 MiB) or exact fit.
        #[cfg(target_os = "linux")]
        let i8_bytes = crate::kernels::qwen_gguf::gemm_q8_0_i8_scratch_bytes(
            max_prefill_rows.min(MAT_CHUNK_ROWS).max(self.block_size),
            max_k,
        )
        .unwrap_or(0);
        #[cfg(not(target_os = "linux"))]
        let i8_bytes = 0usize;
        (i8_bytes.div_ceil(2)).max(64 * 1024)
    }

    pub fn conv_num_groups(&self) -> usize {
        self.hidden_size.checked_div(self.conv_group_size).unwrap_or(0)
    }

    pub fn conv_proj_out(&self) -> usize {
        2 * self.conv_kernel_size * self.conv_num_groups()
    }

    /// Checked total byte footprint of one session's DFlash2 sliding KV ring
    /// (all layers, K + V, BF16). Used consistently by state accounting,
    /// `fit_context`, GGUF memory planning, and `crate::engine::MemoryPolicy::session_bytes`.
    pub fn ring_bytes(&self) -> Result<u64> {
        (self.num_hidden_layers as u64)
            .checked_mul(2)
            .and_then(|v| v.checked_mul(self.ring_slots as u64))
            .and_then(|v| v.checked_mul(self.num_key_value_heads as u64))
            .and_then(|v| v.checked_mul(self.head_dim as u64))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("DFlash2 ring byte size overflow"))
    }
}

/// Quantization format used when packing DFlash2 dense projections on load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlash2Pack {
    Bf16,
    Q8_0,
    Q4K,
}

impl DFlash2Pack {
    pub fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::Q8_0 => "Q8_0",
            Self::Q4K => "Q4_K",
        }
    }

    fn linear_bytes(self, rows: u64, cols: u64) -> u64 {
        let row_bytes = match self {
            Self::Q4K if cols.is_multiple_of(256) => cols / 256 * 144,
            Self::Q4K | Self::Q8_0 if cols.is_multiple_of(32) => cols / 32 * 34,
            _ => cols * 2,
        };
        rows * row_bytes
    }
}

/// Resolves the DFlash2 weight packing format for a load.
///
/// Honors `LILY_DFLASH2_PACK` (`q4`/`q4_k`, `q8`/`q8_0`, `bf16`), then legacy
/// `LILY_DFLASH2_Q8` (`0` -> `BF16`, `1` -> `Q8_0`). Otherwise defaults to
/// `Q4_K` under memory-constrained loads on non-matrix-unit GPUs (returning
/// ~190–280 MiB to the expert slab and halving draft bandwidth; matrix-unit
/// GPUs stay on `Q8_0` so prefill keeps the fast INT8 GEMM path) and `Q8_0`
/// when unconstrained.
pub fn resolve_dflash2_pack(constrained_non_mu: bool) -> DFlash2Pack {
    resolve_dflash2_pack_from(
        std::env::var("LILY_DFLASH2_PACK").ok().as_deref(),
        std::env::var("LILY_DFLASH2_Q8").ok().as_deref(),
        constrained_non_mu,
    )
}

fn resolve_dflash2_pack_from(
    pack_env: Option<&str>,
    q8_env: Option<&str>,
    constrained_non_mu: bool,
) -> DFlash2Pack {
    if let Some(v) = pack_env {
        match v.trim().to_ascii_lowercase().as_str() {
            "q4" | "q4_k" | "q4k" => return DFlash2Pack::Q4K,
            "q8" | "q8_0" | "q80" => return DFlash2Pack::Q8_0,
            "bf16" | "off" | "none" => return DFlash2Pack::Bf16,
            other => {
                eprintln!(
                    "dflash2: ignoring unknown LILY_DFLASH2_PACK={other:?} (expected q4, q8, or bf16)"
                );
            }
        }
    }
    if let Some(v) = q8_env {
        return if v.trim() == "0" { DFlash2Pack::Bf16 } else { DFlash2Pack::Q8_0 };
    }
    if constrained_non_mu { DFlash2Pack::Q4K } else { DFlash2Pack::Q8_0 }
}

impl DFlash2Config {
    /// Whether selector codebooks pack to `Q8_0` (`-92 MiB` on Inkling 2 Mini)
    /// when a caller opts in (`q8_codebooks = true`) alongside `DFlash2Pack::Q4K`.
    pub fn uses_q8_codebooks(&self, pack: DFlash2Pack, q8_codebooks: bool) -> bool {
        q8_codebooks
            && pack == DFlash2Pack::Q4K
            && self.selector_rank > 0
            && self.selector_rank.is_multiple_of(32)
    }

    /// Approximate GPU weight footprint of this DFlash2 checkpoint under `pack`
    /// with default BF16 selector codebooks.
    pub fn approx_weight_bytes(&self, pack: DFlash2Pack) -> u64 {
        self.approx_weight_bytes_with_codebooks(pack, false)
    }

    /// Approximate GPU weight footprint of this DFlash2 checkpoint under `pack`
    /// and optional Q8_0 selector codebook packing.
    pub fn approx_weight_bytes_with_codebooks(
        &self,
        pack: DFlash2Pack,
        q8_codebooks: bool,
    ) -> u64 {
        let h = self.hidden_size as u64;
        let k_taps = self.target_layer_ids.len() as u64;
        let q_w = (self.num_attention_heads * self.head_dim) as u64;
        let kv_w = (self.num_key_value_heads * self.head_dim) as u64;
        let ff = self.intermediate_size as u64;
        let conv_out = self.conv_proj_out() as u64;
        let layers = self.num_hidden_layers as u64;
        let layer_linear_bytes = pack.linear_bytes(q_w, h)
            + 2 * pack.linear_bytes(kv_w, h)
            + pack.linear_bytes(h, q_w)
            + 2 * pack.linear_bytes(ff, h)
            + pack.linear_bytes(h, ff);
        let extra_linear_bytes = pack.linear_bytes(h, k_taps * h)
            + layers * 2 * pack.linear_bytes(conv_out, h)
            + pack.linear_bytes(self.selector_rank as u64, h);
        let codebook_bytes = if self.uses_q8_codebooks(pack, q8_codebooks) {
            2 * (self.vocab_size as u64) * ((self.selector_rank as u64) / 32 * 34)
        } else {
            2 * (self.vocab_size as u64) * (self.selector_rank as u64) * 2
        };
        let conv_base_bytes = layers * 2 * 2 * (self.conv_kernel_size as u64) * h * 2;
        layers * layer_linear_bytes
            + extra_linear_bytes
            + codebook_bytes
            + conv_base_bytes
    }

    /// Approximate GPU scratch footprint (`DFlash2Scratch` + `dequant`) for a
    /// caller using `max_prefill_rows` (with `narrow_range = None`).
    pub fn approx_scratch_bytes(&self, max_prefill_rows: usize) -> u64 {
        let h = self.hidden_size as u64;
        let k_taps = self.target_layer_ids.len() as u64;
        let kv_w = (self.num_key_value_heads * self.head_dim) as u64;
        let ctx_cap = max_prefill_rows.max(self.block_size) as u64;
        let mat_cap = max_prefill_rows.min(MAT_CHUNK_ROWS).max(self.block_size) as u64;
        let aux = (ctx_cap + self.block_size as u64) * k_taps * h * 2;
        let mat = mat_cap * (h + 2 * kv_w) * 2;
        let pred_logits = ((self.block_size - 1) as u64) * (self.vocab_size as u64) * 4;
        let dequant = (self.dequant_scratch_elems(max_prefill_rows) as u64) * 2;
        let block_misc = 4u64 << 20;
        aux + mat + pred_logits + dequant + block_misc
    }

    /// Approximate fixed GPU footprint (weights + per-engine scratch) used by
    /// the GGUF memory planner before weights are loaded.
    pub fn approx_fixed_bytes(&self, pack: DFlash2Pack) -> Result<u64> {
        let h = self.hidden_size as u64;
        let k_taps = self.target_layer_ids.len() as u64;
        let kv_w = (self.num_key_value_heads * self.head_dim) as u64;
        let weights = self.approx_weight_bytes(pack);
        let ctx_cap = (self.sliding_window.max(16)) as u64;
        let mat_cap = self.sliding_window.clamp(16, MAT_CHUNK_ROWS) as u64;
        let scratch = ctx_cap * k_taps * h * 2
            + mat_cap * (h + 2 * kv_w) * 2
            + 2 * ((self.block_size - 1) as u64) * (self.vocab_size as u64) * 4
            + (16 << 20);
        weights
            .checked_add(scratch)
            .ok_or_else(|| anyhow::anyhow!("DFlash2 fixed footprint overflow"))
    }
}

/// Whether DFlash2 packs layer dense projections (`q/k/v/o/gate/up/down`) to
/// `Q8_0` on load. Enabled by default; set `LILY_DFLASH2_Q8=0` to keep BF16.
pub fn dflash2_pack_q8_env() -> bool {
    std::env::var("LILY_DFLASH2_Q8").map_or(true, |v| v != "0")
}

/// Optional auto-discovery of a DFlash2 directory from `LILY_DFLASH2`.
pub fn dflash2_dir_from_env() -> Option<PathBuf> {
    std::env::var_os("LILY_DFLASH2").filter(|v| !v.is_empty()).map(PathBuf::from)
}

pub use crate::spec::control::{
    DrafterKind, HybridDrafter, allocate_batched_dflash2_budget, dflash2_hybrid_env,
    draft_gate_env, gate_dflash2_proposals, gate_dflash2_proposals_with_cost,
};

/// One grouped dynamic convolution's weights (`attention_conv` or `mlp_conv`).
pub struct DFlash2ConvWeights {
    /// BF16 `[2, taps, H]`: base depthwise tap weights (input side 0, output side 1).
    pub base_kernel: Tensor,
    /// `[2 * taps * num_groups, H]` linear projection producing per-group deltas.
    pub kernel_projection: LinearWeights,
}

/// One DFlash / DFlash2 decoder layer's weights.
pub struct DFlash2LayerWeights {
    pub input_layernorm: Tensor,
    pub post_attention_layernorm: Tensor,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub q_proj: LinearWeights,
    pub k_proj: LinearWeights,
    pub v_proj: LinearWeights,
    pub o_proj: LinearWeights,
    pub gate_proj: LinearWeights,
    pub up_proj: LinearWeights,
    pub down_proj: LinearWeights,
    pub attention_conv: Option<DFlash2ConvWeights>,
    pub mlp_conv: Option<DFlash2ConvWeights>,
}

/// Candidate path selector weights (`candidate_selector.*`).
pub struct DFlash2SelectorWeights {
    /// `[rank, H]` linear projection of draft hidden states.
    pub hidden_projection: LinearWeights,
    /// BF16 `[vocab, rank]` predecessor codebook.
    pub predecessor_codebook: Tensor,
    /// BF16 `[vocab, rank]` successor codebook.
    pub successor_codebook: Tensor,
}

/// Full DFlash / DFlash2 draft model weights resident on the GPU.
pub struct DFlash2Weights {
    /// Startup calibration belongs to this target and assistant pair.
    pub(crate) verify_cost: Option<VerifyCost>,
    /// A hybrid rollback also updates the selected fallback head.
    pub(crate) hybrid_path: Option<std::path::PathBuf>,
    pub config: DFlash2Config,
    /// `[H, K * H]` feature fusion projection.
    pub fc: LinearWeights,
    /// BF16 `[H]` RMSNorm after `fc`.
    pub hidden_norm: Tensor,
    pub layers: Vec<DFlash2LayerWeights>,
    /// BF16 `[H]` final RMSNorm.
    pub norm: Tensor,
    pub selector: Option<DFlash2SelectorWeights>,
    /// Resident GPU buffers allocated by this loader (for memory accounting / pinning).
    pub buffers: Vec<Buffer>,
    /// Total weight bytes resident on GPU.
    pub bytes: usize,
}

/// Target byte cap for the reusable host staging buffer during streaming
/// tensor-by-tensor DFlash2 quantization (`~4 MiB`, keeping peak transient
/// host RAM tiny compared to loading full BF16 weights into memory).
const STREAM_STAGE_BYTES: usize = 4 << 20;

/// Quantizes row-major BF16 `[rows, cols]` (`cols % 32 == 0`) directly into
/// `dst` (`rows * (cols / 32) * 34` bytes) as GGML `Q8_0` blocks.
pub(crate) fn quantize_bf16_to_q8_0_into(
    src_bytes: &[u8],
    rows: usize,
    cols: usize,
    dst: &mut [u8],
) {
    use rayon::prelude::*;
    assert!(cols.is_multiple_of(32));
    let n_blocks = cols / 32;
    let row_bytes = n_blocks * 34;
    assert_eq!(src_bytes.len(), rows * cols * 2);
    assert_eq!(dst.len(), rows * row_bytes);
    let src_u16: &[u16] = bytemuck::cast_slice(src_bytes);
    dst.par_chunks_mut(row_bytes).enumerate().for_each(|(r, dst_row)| {
        let row = &src_u16[r * cols..(r + 1) * cols];
        for b in 0..n_blocks {
            let block = &row[b * 32..(b + 1) * 32];
            let mut vals = [0.0f32; 32];
            let mut amax = 0.0f32;
            for i in 0..32 {
                let f = bf16::from_bits(block[i]).to_f32();
                vals[i] = f;
                amax = amax.max(f.abs());
            }
            let d = amax / 127.0;
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            let off = b * 34;
            dst_row[off..off + 2]
                .copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
            for i in 0..32 {
                let q = (vals[i] * inv_d).round().clamp(-127.0, 127.0) as i8;
                dst_row[off + 2 + i] = q as u8;
            }
        }
    });
}

/// Quantizes row-major BF16 `[rows, cols]` (`cols % 32 == 0`) into GGML `Q8_0`
/// blocks (34 bytes per 32 elements: f16 scale + 32 i8 values).
pub(crate) fn quantize_bf16_to_q8_0(
    src_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Vec<u8> {
    assert!(cols.is_multiple_of(32));
    let row_bytes = (cols / 32) * 34;
    let mut out = vec![0u8; rows * row_bytes];
    quantize_bf16_to_q8_0_into(src_bytes, rows, cols, &mut out);
    out
}

/// Quantizes row-major BF16 `[rows, cols]` (`cols % 256 == 0`) directly into
/// `dst` (`rows * (cols / 256) * 144` bytes) as GGML `Q4_K` super-blocks.
pub(crate) fn quantize_bf16_to_q4_k_into(
    src_bytes: &[u8],
    rows: usize,
    cols: usize,
    dst: &mut [u8],
) {
    use rayon::prelude::*;
    assert!(cols.is_multiple_of(256));
    let n_blocks = cols / 256;
    let row_bytes = n_blocks * 144;
    assert_eq!(src_bytes.len(), rows * cols * 2);
    assert_eq!(dst.len(), rows * row_bytes);
    let src_u16: &[u16] = bytemuck::cast_slice(src_bytes);
    dst.par_chunks_mut(row_bytes).enumerate().for_each(|(r, dst_row)| {
        let row = &src_u16[r * cols..(r + 1) * cols];
        for b in 0..n_blocks {
            let block = &row[b * 256..(b + 1) * 256];
            let mut vals = [[0.0f32; 32]; 8];
            let mut scales_f = [0.0f32; 8];
            let mut mins_f = [0.0f32; 8];
            let mut max_scale = 0.0f32;
            let mut max_min = 0.0f32;
            for j in 0..8 {
                let mut min_v = 0.0f32;
                let mut max_v = 0.0f32;
                for l in 0..32 {
                    let f = bf16::from_bits(block[j * 32 + l]).to_f32();
                    vals[j][l] = f;
                    if f < min_v {
                        min_v = f;
                    }
                    if f > max_v {
                        max_v = f;
                    }
                }
                let sf = (max_v - min_v) / 15.0;
                let mf = -min_v;
                scales_f[j] = sf;
                mins_f[j] = mf;
                max_scale = max_scale.max(sf);
                max_min = max_min.max(mf);
            }
            let d_h = half::f16::from_f32(max_scale / 63.0);
            let dmin_h = half::f16::from_f32(max_min / 63.0);
            let d = d_h.to_f32();
            let dmin = dmin_h.to_f32();
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            let inv_dmin = if dmin > 0.0 { 1.0 / dmin } else { 0.0 };

            let off = b * 144;
            dst_row[off..off + 2].copy_from_slice(&d_h.to_bits().to_le_bytes());
            dst_row[off + 2..off + 4].copy_from_slice(&dmin_h.to_bits().to_le_bytes());

            let mut sc = [0u8; 8];
            let mut mn = [0u8; 8];
            for j in 0..8 {
                sc[j] = (scales_f[j] * inv_d).round().clamp(0.0, 63.0) as u8;
                mn[j] = (mins_f[j] * inv_dmin).round().clamp(0.0, 63.0) as u8;
            }
            let sb = &mut dst_row[off + 4..off + 16];
            for j in 0..4 {
                sb[j] = sc[j] & 63;
                sb[j + 4] = mn[j] & 63;
            }
            for j in 4..8 {
                sb[j + 4] = (sc[j] & 0xf) | ((mn[j] & 0xf) << 4);
                sb[j - 4] |= (sc[j] >> 4) << 6;
                sb[j] |= (mn[j] >> 4) << 6;
            }

            let qs = &mut dst_row[off + 16..off + 144];
            for j in 0..8 {
                let scale = d * f32::from(sc[j]);
                let minv = dmin * f32::from(mn[j]);
                let inv_s = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                let q_off = (j >> 1) * 32;
                let shift = (j & 1) * 4;
                for l in 0..32 {
                    let q =
                        ((vals[j][l] + minv) * inv_s).round().clamp(0.0, 15.0) as u8;
                    if shift == 0 {
                        qs[q_off + l] = q;
                    } else {
                        qs[q_off + l] |= q << 4;
                    }
                }
            }
        }
    });
}

/// Quantizes row-major BF16 `[rows, cols]` (`cols % 256 == 0`) into GGML
/// `Q4_K` super-blocks (144 bytes per 256 elements: f16 d, f16 dmin, 12 bytes
/// of 6-bit sub-block scales/mins, 128 bytes of 4-bit nibbles).
#[cfg(test)]
pub(crate) fn quantize_bf16_to_q4_k(
    src_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Vec<u8> {
    assert!(cols.is_multiple_of(256));
    let row_bytes = (cols / 256) * 144;
    let mut out = vec![0u8; rows * row_bytes];
    quantize_bf16_to_q4_k_into(src_bytes, rows, cols, &mut out);
    out
}

/// Directly quantizes a chunk of BF16 rows (`[chunk_rows, cols]`, `cols % 32 == 0`)
/// into `Q8_0NaxTile16x32` 544-byte tiles inside `dst`, without allocating any
/// intermediate `Q8_0` or repacked buffer. Bit-identical to
/// `repack_q8_0_nax_tile_par(&quantize_bf16_to_q8_0(src, chunk_rows, cols), cols, chunk_rows)`.
pub(crate) fn quantize_bf16_to_q8_0_nax_tile_into(
    src_bytes: &[u8],
    cols: usize,
    chunk_rows: usize,
    dst: &mut [u8],
) {
    use rayon::prelude::*;
    assert!(cols.is_multiple_of(32));
    let n_blocks = cols / 32;
    let tile_strip_bytes = n_blocks * 544;
    let n_tiles = chunk_rows.div_ceil(16);
    assert_eq!(src_bytes.len(), chunk_rows * cols * 2);
    assert_eq!(dst.len(), n_tiles * tile_strip_bytes);
    let src_u16: &[u16] = bytemuck::cast_slice(src_bytes);

    dst.par_chunks_mut(tile_strip_bytes).enumerate().for_each(|(nt, dst_strip)| {
        let r0 = nt * 16;
        let strip_rows = (chunk_rows - r0).min(16);
        for blk in 0..n_blocks {
            let mut q_rows = [[0u8; 32]; 16];
            let mut d_rows = [[0u8; 2]; 16];
            for r_in in 0..strip_rows {
                let row = &src_u16[(r0 + r_in) * cols + blk * 32..][..32];
                let mut vals = [0.0f32; 32];
                let mut amax = 0.0f32;
                for i in 0..32 {
                    let f = bf16::from_bits(row[i]).to_f32();
                    vals[i] = f;
                    amax = amax.max(f.abs());
                }
                let d = amax / 127.0;
                let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
                d_rows[r_in] = half::f16::from_f32(d).to_bits().to_le_bytes();
                for i in 0..32 {
                    let q = (vals[i] * inv_d).round().clamp(-127.0, 127.0) as i8;
                    q_rows[r_in][i] = q as u8;
                }
            }
            let tile_base = blk * 544;
            for lane in 0..32usize {
                let lane_row = (lane & 6) | ((lane >> 1) & 8);
                let lane_col = ((lane & 1) << 2) | (lane & 8);
                let q_dst = tile_base + lane * 16;
                for c in 0..4usize {
                    let r_in = lane_col + c;
                    if r_in < strip_rows {
                        dst_strip[q_dst + c] = q_rows[r_in][lane_row];
                        dst_strip[q_dst + 4 + c] = q_rows[r_in][lane_row + 1];
                        dst_strip[q_dst + 8 + c] = q_rows[r_in][16 + lane_row];
                        dst_strip[q_dst + 12 + c] = q_rows[r_in][16 + lane_row + 1];
                    } else {
                        dst_strip[q_dst + c] = 0;
                        dst_strip[q_dst + 4 + c] = 0;
                        dst_strip[q_dst + 8 + c] = 0;
                        dst_strip[q_dst + 12 + c] = 0;
                    }
                }
            }
            let d_dst = tile_base + 512;
            for r_in in 0..16usize {
                if r_in < strip_rows {
                    dst_strip[d_dst + 2 * r_in] = d_rows[r_in][0];
                    dst_strip[d_dst + 2 * r_in + 1] = d_rows[r_in][1];
                } else {
                    dst_strip[d_dst + 2 * r_in] = 0;
                    dst_strip[d_dst + 2 * r_in + 1] = 0;
                }
            }
        }
    });
}

/// Computes a 16-row-aligned streaming strip count whose BF16 bytes fit within
/// [`STREAM_STAGE_BYTES`] (at least 16 rows).
fn stream_chunk_rows(cols: usize) -> usize {
    let row_bytes = cols.saturating_mul(2).max(2);
    let raw = (STREAM_STAGE_BYTES / row_bytes).max(16);
    (raw & !15).max(16)
}

/// Streams a BF16 tensor from `file` at `base_offset` in bounded 16-row-aligned
/// chunks into `stage` (dropping OS page-cache pages immediately after each
/// chunk), invoking `process(r0, chunk_rows, chunk_bytes)` per chunk.
fn stream_bf16_chunks(
    file: &std::fs::File,
    base_offset: u64,
    rows: usize,
    cols: usize,
    stage: &mut Vec<u8>,
    mut process: impl FnMut(usize, usize, &[u8]) -> Result<()>,
) -> Result<()> {
    use std::os::unix::fs::FileExt as _;
    let chunk_rows_cap = stream_chunk_rows(cols);
    let row_bytes = cols * 2;
    let max_bytes = chunk_rows_cap.min(rows.max(1)) * row_bytes;
    if stage.len() < max_bytes {
        stage.resize(max_bytes, 0);
    }
    let mut r0 = 0usize;
    while r0 < rows {
        let chunk_rows = (rows - r0).min(chunk_rows_cap);
        let nbytes = chunk_rows * row_bytes;
        let off = base_offset + (r0 * row_bytes) as u64;
        file.read_exact_at(&mut stage[..nbytes], off)?;
        crate::safetensors::drop_cached(file, off, nbytes);
        process(r0, chunk_rows, &stage[..nbytes])?;
        r0 += chunk_rows;
    }
    Ok(())
}

/// Parallel CPU repacker from raw GGUF `Q8_0` (`[rows, cols]`) into
/// `Q8_0NaxTile16x32` 544-byte tiles, delegating each 16-row strip to
/// [`crate::kernels::glm53::repack_q8_0_nax_tile_cpu`] so layout matches
/// bit-for-bit while keeping DFlash2 load time under ~30 ms.
#[cfg(all(target_os = "linux", test))]
pub(crate) fn repack_q8_0_nax_tile_par(
    raw: &[u8],
    cols: usize,
    rows: usize,
) -> Result<Vec<u8>> {
    use rayon::prelude::*;
    let row_bytes = GgmlType::Q8_0.row_bytes(cols)?;
    let out_bytes = crate::kernels::glm53::repack_q8_0_nax_tile_bytes(cols, rows)?;
    let tile_strip_bytes = (cols / 32) * 544;
    let mut out = vec![0u8; out_bytes];
    out.par_chunks_mut(tile_strip_bytes).enumerate().try_for_each(
        |(nt, dst_strip)| -> Result<()> {
            let r0 = nt * 16;
            let strip_rows = (rows - r0).min(16);
            let src_strip = &raw[r0 * row_bytes..(r0 + strip_rows) * row_bytes];
            let rep = crate::kernels::glm53::repack_q8_0_nax_tile_cpu(
                src_strip, cols, strip_rows,
            )?;
            dst_strip.copy_from_slice(&rep);
            Ok(())
        },
    )?;
    Ok(out)
}

#[cfg(target_os = "linux")]
fn dflash2_repack_q8_env() -> bool {
    std::env::var("LILY_DFLASH2_REPACK").map_or(true, |v| v != "0")
}

/// Dispatches one or more DFlash2 `LinearWeights` projections sharing input `a`.
pub(crate) fn dflash2_project_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    sets: &[(&LinearWeights, &Tensor)],
    dequant: &Tensor,
) -> Result<()> {
    let m = a.shape()[0];
    let single = sets
        .iter()
        .map(|&(w, y)| match w.gguf()?.parts.as_slice() {
            [part] => Some((part, y)),
            _ => None,
        })
        .collect::<Option<Vec<_>>>();
    if let Some(single) = single {
        if kd::draft_cmat_q8_0_repacked_sets(ctx, pass, a, &single, m)? {
            return Ok(());
        }
        if kd::draft_gemm_sets(ctx, pass, a, &single, m)? {
            return Ok(());
        }
    }
    if !gguf_project_sets(ctx, pass, a, sets)? {
        for &(w, out) in sets {
            project_mat(ctx, pass, a, w, out, dequant)?;
        }
    }
    Ok(())
}

impl DFlash2Weights {
    /// Loads a `DFlash2DraftModel` checkpoint directory (`config.json` +
    /// `model.safetensors`) with the default unconstrained packing format.
    pub fn load(
        ctx: &MetalContext,
        dir: &Path,
        target: impl Into<DFlash2TargetInfo>,
    ) -> Result<Self> {
        Self::load_with_pack(ctx, dir, target, resolve_dflash2_pack(false))
    }

    /// Loads a `DFlash2DraftModel` checkpoint directory (`config.json` +
    /// `model.safetensors`), packing dense linear projections to `pack`
    /// (`Q4_K` for memory-constrained loads, `Q8_0` by default, or `BF16`)
    /// while keeping selector codebooks in BF16.
    pub fn load_with_pack(
        ctx: &MetalContext,
        dir: &Path,
        target: impl Into<DFlash2TargetInfo>,
        pack: DFlash2Pack,
    ) -> Result<Self> {
        Self::load_with_codebooks(ctx, dir, target, pack, false)
    }

    /// Loads a `DFlash2DraftModel` checkpoint directory (`config.json` +
    /// `model.safetensors`), packing dense linear projections to `pack` and
    /// optionally quantizing selector codebooks to `Q8_0` when `q8_codebooks`
    /// is set alongside `DFlash2Pack::Q4K`.
    pub fn load_with_codebooks(
        ctx: &MetalContext,
        dir: &Path,
        target: impl Into<DFlash2TargetInfo>,
        pack: DFlash2Pack,
        q8_codebooks: bool,
    ) -> Result<Self> {
        let mut cfg = DFlash2Config::from_dir(dir, target)?;
        // Before the weights open, so a later replacement never passes for them.
        let generation = checkpoint::dir_generation(dir)?;
        cfg.identity = crate::sha256::sha256(
            format!("{generation}-{}-{q8_codebooks}", pack.label()).as_bytes(),
        );
        #[cfg(target_os = "linux")]
        crate::engine::calibration::note_m5_ultra(ctx.is_m5_ultra());
        let ckpt = Checkpoint::open(dir).with_context(|| {
            format!("opening DFlash2 safetensors in {}", dir.display())
        })?;

        let recording = ctx.record_buffers()?;
        let consumed = std::cell::RefCell::new(HashSet::<String>::new());
        let bytes = std::cell::Cell::new(0usize);
        // Reusable shard handles and small (~4 MiB) BF16 staging buffer so we
        // stream-quantize/repack tensor-by-tensor straight into GPU buffers
        // with zero full-tensor BF16/Q8/repack host copies (oMLX #6853).
        let shard_files = std::cell::RefCell::new(std::collections::HashMap::<
            PathBuf,
            std::fs::File,
        >::new());
        let stage = std::cell::RefCell::new(Vec::<u8>::new());

        let resolve_name = |base: &str| -> Result<String> {
            if ckpt.meta(base).is_some() {
                return Ok(base.to_string());
            }
            let prefixed = format!("model.{base}");
            if ckpt.meta(&prefixed).is_some() {
                return Ok(prefixed);
            }
            anyhow::bail!("DFlash2 checkpoint missing tensor {base}");
        };

        let with_shard = |shard_path: &Path,
                          f: &mut dyn FnMut(&std::fs::File) -> Result<()>|
         -> Result<()> {
            let mut files = shard_files.borrow_mut();
            if !files.contains_key(shard_path) {
                let opened = std::fs::File::open(shard_path).with_context(|| {
                    format!("opening DFlash2 shard {}", shard_path.display())
                })?;
                files.insert(shard_path.to_path_buf(), opened);
            }
            let file = files.get(shard_path).with_context(|| {
                format!("missing cached shard {}", shard_path.display())
            })?;
            f(file)
        };

        let load_bf16_tensor =
            |base: &str, expected_shape: &[usize]| -> Result<Tensor> {
                let name = resolve_name(base)?;
                let meta = ckpt
                    .meta(&name)
                    .with_context(|| format!("missing DFlash2 tensor {name}"))?;
                ensure!(
                    meta.dtype == SafetensorsDType::BF16,
                    "DFlash2 tensor {name} has dtype {:?}, expected BF16",
                    meta.dtype
                );
                ensure!(
                    meta.shape == expected_shape,
                    "DFlash2 tensor {name} shape {:?} != expected {expected_shape:?}",
                    meta.shape
                );
                let t = Tensor::uninit(ctx, expected_shape, DType::BF16)?;
                // SAFETY: `t` is freshly allocated, uniquely owned here, and idle.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(t.contents_ptr(), t.byte_len())
                };
                ckpt.read_with(&name, |_| Ok(dst))?;
                bytes.set(bytes.get() + t.byte_len());
                consumed.borrow_mut().insert(name);
                Ok(t)
            };

        let load_linear = |base: &str,
                           rows: usize,
                           cols: usize,
                           allow_q8: bool|
         -> Result<LinearWeights> {
            let name = resolve_name(base)?;
            let meta = ckpt
                .meta(&name)
                .with_context(|| format!("missing DFlash2 linear {name}"))?;
            ensure!(
                meta.dtype == SafetensorsDType::BF16,
                "DFlash2 linear {name} has dtype {:?}, expected BF16",
                meta.dtype
            );
            ensure!(
                meta.shape == [rows, cols],
                "DFlash2 linear {name} shape {:?} != [{rows}, {cols}]",
                meta.shape
            );
            let qw = if allow_q8 {
                match pack {
                    DFlash2Pack::Q4K if cols.is_multiple_of(256) => {
                        let row_bytes = (cols / 256) * 144;
                        let t = Tensor::uninit(ctx, &[rows * row_bytes], DType::I8)?;
                        // SAFETY: `t` is freshly allocated, uniquely owned, and idle.
                        let dst = unsafe {
                            core::slice::from_raw_parts_mut(
                                t.contents_ptr(),
                                t.byte_len(),
                            )
                        };
                        let mut stage_buf = stage.borrow_mut();
                        with_shard(meta.shard(), &mut |file| {
                            stream_bf16_chunks(
                                file,
                                meta.start(),
                                rows,
                                cols,
                                &mut stage_buf,
                                |r0, chunk_rows, chunk| {
                                    quantize_bf16_to_q4_k_into(
                                        chunk,
                                        chunk_rows,
                                        cols,
                                        &mut dst[r0 * row_bytes
                                            ..(r0 + chunk_rows) * row_bytes],
                                    );
                                    Ok(())
                                },
                            )
                        })?;
                        QWeight::new(t, GgmlType::Q4K, cols, rows)?
                    }
                    DFlash2Pack::Q4K | DFlash2Pack::Q8_0 if cols.is_multiple_of(32) => {
                        #[cfg(target_os = "linux")]
                        let repack_ok = ctx.matrix_units()
                            && dflash2_repack_q8_env()
                            && rows
                                .div_ceil(16)
                                .checked_mul(cols / 32)
                                .and_then(|v| v.checked_mul(68))
                                .is_some_and(|v| v <= i32::MAX as usize);
                        #[cfg(not(target_os = "linux"))]
                        let repack_ok = false;
                        #[cfg(target_os = "linux")]
                        if repack_ok {
                            let out_bytes =
                                crate::kernels::glm53::repack_q8_0_nax_tile_bytes(
                                    cols, rows,
                                )?;
                            let tile_strip_bytes = (cols / 32) * 544;
                            let t = Tensor::uninit(ctx, &[out_bytes], DType::I8)?;
                            // SAFETY: `t` is freshly allocated, uniquely owned, and idle.
                            let dst = unsafe {
                                core::slice::from_raw_parts_mut(
                                    t.contents_ptr(),
                                    t.byte_len(),
                                )
                            };
                            let mut stage_buf = stage.borrow_mut();
                            with_shard(meta.shard(), &mut |file| {
                                stream_bf16_chunks(
                                    file,
                                    meta.start(),
                                    rows,
                                    cols,
                                    &mut stage_buf,
                                    |r0, chunk_rows, chunk| {
                                        let nt0 = r0 / 16;
                                        let n_tiles = chunk_rows.div_ceil(16);
                                        quantize_bf16_to_q8_0_nax_tile_into(
                                            chunk,
                                            cols,
                                            chunk_rows,
                                            &mut dst[nt0 * tile_strip_bytes
                                                ..(nt0 + n_tiles) * tile_strip_bytes],
                                        );
                                        Ok(())
                                    },
                                )
                            })?;
                            QWeight::new_repacked_q8_0(t, cols, rows)?
                        } else {
                            let row_bytes = (cols / 32) * 34;
                            let t =
                                Tensor::uninit(ctx, &[rows * row_bytes], DType::I8)?;
                            // SAFETY: `t` is freshly allocated, uniquely owned, and idle.
                            let dst = unsafe {
                                core::slice::from_raw_parts_mut(
                                    t.contents_ptr(),
                                    t.byte_len(),
                                )
                            };
                            let mut stage_buf = stage.borrow_mut();
                            with_shard(meta.shard(), &mut |file| {
                                stream_bf16_chunks(
                                    file,
                                    meta.start(),
                                    rows,
                                    cols,
                                    &mut stage_buf,
                                    |r0, chunk_rows, chunk| {
                                        quantize_bf16_to_q8_0_into(
                                            chunk,
                                            chunk_rows,
                                            cols,
                                            &mut dst[r0 * row_bytes
                                                ..(r0 + chunk_rows) * row_bytes],
                                        );
                                        Ok(())
                                    },
                                )
                            })?;
                            QWeight::new(t, GgmlType::Q8_0, cols, rows)?
                        }
                        #[cfg(not(target_os = "linux"))]
                        {
                            let _ = repack_ok;
                            let row_bytes = (cols / 32) * 34;
                            let t =
                                Tensor::uninit(ctx, &[rows * row_bytes], DType::I8)?;
                            // SAFETY: `t` is freshly allocated, uniquely owned, and idle.
                            let dst = unsafe {
                                core::slice::from_raw_parts_mut(
                                    t.contents_ptr(),
                                    t.byte_len(),
                                )
                            };
                            let mut stage_buf = stage.borrow_mut();
                            with_shard(meta.shard(), &mut |file| {
                                stream_bf16_chunks(
                                    file,
                                    meta.start(),
                                    rows,
                                    cols,
                                    &mut stage_buf,
                                    |r0, chunk_rows, chunk| {
                                        quantize_bf16_to_q8_0_into(
                                            chunk,
                                            chunk_rows,
                                            cols,
                                            &mut dst[r0 * row_bytes
                                                ..(r0 + chunk_rows) * row_bytes],
                                        );
                                        Ok(())
                                    },
                                )
                            })?;
                            QWeight::new(t, GgmlType::Q8_0, cols, rows)?
                        }
                    }
                    _ => {
                        let t = Tensor::uninit(ctx, &[rows * cols * 2], DType::I8)?;
                        // SAFETY: `t` is freshly allocated, uniquely owned, and idle.
                        let dst = unsafe {
                            core::slice::from_raw_parts_mut(
                                t.contents_ptr(),
                                t.byte_len(),
                            )
                        };
                        ckpt.read_with(&name, |_| Ok(dst))?;
                        QWeight::new(t, GgmlType::Bf16, cols, rows)?
                    }
                }
            } else {
                let t = Tensor::uninit(ctx, &[rows * cols * 2], DType::I8)?;
                // SAFETY: `t` is freshly allocated, uniquely owned, and idle.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(t.contents_ptr(), t.byte_len())
                };
                ckpt.read_with(&name, |_| Ok(dst))?;
                QWeight::new(t, GgmlType::Bf16, cols, rows)?
            };
            bytes.set(bytes.get() + qw.t.byte_len());
            consumed.borrow_mut().insert(name);
            Ok(LinearWeights::Gguf(GgufLinear { parts: vec![qw] }))
        };

        let h = cfg.hidden_size;
        let k_taps = cfg.target_layer_ids.len();
        let q_w = cfg.num_attention_heads * cfg.head_dim;
        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let ff = cfg.intermediate_size;
        let conv_out = cfg.conv_proj_out();

        let fc = load_linear("fc.weight", h, k_taps * h, true)?;
        let hidden_norm = load_bf16_tensor("hidden_norm.weight", &[h])?;
        let norm = load_bf16_tensor("norm.weight", &[h])?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("layers.{i}");
            let input_layernorm =
                load_bf16_tensor(&format!("{p}.input_layernorm.weight"), &[h])?;
            let post_attention_layernorm = load_bf16_tensor(
                &format!("{p}.post_attention_layernorm.weight"),
                &[h],
            )?;
            let q_norm = load_bf16_tensor(
                &format!("{p}.self_attn.q_norm.weight"),
                &[cfg.head_dim],
            )?;
            let k_norm = load_bf16_tensor(
                &format!("{p}.self_attn.k_norm.weight"),
                &[cfg.head_dim],
            )?;
            let q_proj =
                load_linear(&format!("{p}.self_attn.q_proj.weight"), q_w, h, true)?;
            // Keep k_proj/v_proj in BF16 when pack == Bf16; when quantized,
            // prefill chunks <= 2048 fit easily in `dequant` (256 * 2048 = 0.5M).
            let k_proj =
                load_linear(&format!("{p}.self_attn.k_proj.weight"), kv_w, h, true)?;
            let v_proj =
                load_linear(&format!("{p}.self_attn.v_proj.weight"), kv_w, h, true)?;
            let o_proj =
                load_linear(&format!("{p}.self_attn.o_proj.weight"), h, q_w, true)?;
            let gate_proj =
                load_linear(&format!("{p}.mlp.gate_proj.weight"), ff, h, true)?;
            let up_proj = load_linear(&format!("{p}.mlp.up_proj.weight"), ff, h, true)?;
            let down_proj =
                load_linear(&format!("{p}.mlp.down_proj.weight"), h, ff, true)?;

            let (attention_conv, mlp_conv) = if cfg.has_conv() {
                (
                    Some(DFlash2ConvWeights {
                        base_kernel: load_bf16_tensor(
                            &format!("{p}.attention_conv.base_kernel"),
                            &[2, cfg.conv_kernel_size, h],
                        )?,
                        kernel_projection: load_linear(
                            &format!("{p}.attention_conv.kernel_projection.weight"),
                            conv_out,
                            h,
                            true,
                        )?,
                    }),
                    Some(DFlash2ConvWeights {
                        base_kernel: load_bf16_tensor(
                            &format!("{p}.mlp_conv.base_kernel"),
                            &[2, cfg.conv_kernel_size, h],
                        )?,
                        kernel_projection: load_linear(
                            &format!("{p}.mlp_conv.kernel_projection.weight"),
                            conv_out,
                            h,
                            true,
                        )?,
                    }),
                )
            } else {
                (None, None)
            };
            layers.push(DFlash2LayerWeights {
                input_layernorm,
                post_attention_layernorm,
                q_norm,
                k_norm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                gate_proj,
                up_proj,
                down_proj,
                attention_conv,
                mlp_conv,
            });
        }

        let selector = if cfg.has_selector() {
            let load_codebook = |base: &str| -> Result<Tensor> {
                let name = resolve_name(base)?;
                let meta = ckpt
                    .meta(&name)
                    .with_context(|| format!("missing DFlash2 codebook {name}"))?;
                ensure!(
                    meta.dtype == SafetensorsDType::BF16,
                    "DFlash2 tensor {name} has dtype {:?}, expected BF16",
                    meta.dtype
                );
                ensure!(
                    meta.shape == [cfg.vocab_size, cfg.selector_rank],
                    "DFlash2 tensor {name} shape {:?} != expected [{}, {}]",
                    meta.shape,
                    cfg.vocab_size,
                    cfg.selector_rank
                );
                let t = if cfg.uses_q8_codebooks(pack, q8_codebooks) {
                    let row_bytes = (cfg.selector_rank / 32) * 34;
                    let t =
                        Tensor::uninit(ctx, &[cfg.vocab_size, row_bytes], DType::I8)?;
                    // SAFETY: `t` is freshly allocated, uniquely owned, and idle.
                    let dst = unsafe {
                        core::slice::from_raw_parts_mut(t.contents_ptr(), t.byte_len())
                    };
                    let mut stage_buf = stage.borrow_mut();
                    with_shard(meta.shard(), &mut |file| {
                        stream_bf16_chunks(
                            file,
                            meta.start(),
                            cfg.vocab_size,
                            cfg.selector_rank,
                            &mut stage_buf,
                            |r0, chunk_rows, chunk| {
                                quantize_bf16_to_q8_0_into(
                                    chunk,
                                    chunk_rows,
                                    cfg.selector_rank,
                                    &mut dst
                                        [r0 * row_bytes..(r0 + chunk_rows) * row_bytes],
                                );
                                Ok(())
                            },
                        )
                    })?;
                    t
                } else {
                    let t = Tensor::uninit(
                        ctx,
                        &[cfg.vocab_size, cfg.selector_rank],
                        DType::BF16,
                    )?;
                    // SAFETY: `t` is freshly allocated, uniquely owned, and idle.
                    let dst = unsafe {
                        core::slice::from_raw_parts_mut(t.contents_ptr(), t.byte_len())
                    };
                    ckpt.read_with(&name, |_| Ok(dst))?;
                    t
                };
                bytes.set(bytes.get() + t.byte_len());
                consumed.borrow_mut().insert(name);
                Ok(t)
            };
            Some(DFlash2SelectorWeights {
                hidden_projection: load_linear(
                    "candidate_selector.hidden_projection.weight",
                    cfg.selector_rank,
                    h,
                    true,
                )?,
                predecessor_codebook: load_codebook(
                    "candidate_selector.predecessor_codebook",
                )?,
                successor_codebook: load_codebook(
                    "candidate_selector.successor_codebook",
                )?,
            })
        } else {
            None
        };

        let consumed = consumed.into_inner();
        let unconsumed: Vec<&str> =
            ckpt.names().filter(|n| !consumed.contains(*n)).collect();
        ensure!(
            unconsumed.is_empty(),
            "DFlash2 checkpoint has unconsumed tensors: {unconsumed:?}"
        );
        let buffers = recording.finish();

        // Pre-warm the split-K combine and batched ring-attention pipelines
        // alongside load so the first long-context (`pos >= 256`) or concurrent
        // request pays zero cold compile latency even though server `warm_up`
        // runs single-session at `pos < 256`.
        #[cfg(target_os = "linux")]
        for (name, local) in [
            ("dflash2_attn_combine_bf16", [32, 1, 1]),
            ("dflash2_qk_norm_rope_batched_bf16", [64, 1, 1]),
            ("dflash2_attn_split_batched_bf16", [256, 1, 1]),
            ("dflash2_attn_combine_batched_bf16", [32, 1, 1]),
        ] {
            ctx.prewarm_pipeline(name, local)?;
        }

        Ok(Self {
            config: cfg,
            verify_cost: None,
            hybrid_path: None,
            fc,
            hidden_norm,
            layers,
            norm,
            selector,
            buffers,
            bytes: bytes.get(),
        })
    }

    /// Whether these weights can run `dflash2_tree_selector_bf16` (requires
    /// BF16 selector codebooks when a selector is present).
    pub fn supports_tree_selector(&self) -> bool {
        self.selector.as_ref().is_none_or(|sel| {
            sel.predecessor_codebook.dtype() == DType::BF16
                && sel.successor_codebook.dtype() == DType::BF16
        })
    }

    /// Materializes `max_rows` rows of auxiliary features `aux`
    /// (`BF16 [max_rows, K * H]`) into the 5-layer sliding KV ring at
    /// positions `pos0 .. pos0 + valid_rows`.
    #[allow(clippy::too_many_arguments)]
    pub fn materialize_ctx<'t>(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &DFlash2State,
        sc: &DFlash2Scratch,
        aux: &Tensor,
        max_rows: usize,
        valid_rows: impl Into<Arg<'t>>,
        pos0: usize,
        rope_delta: i64,
        dequant: &Tensor,
    ) -> Result<()> {
        self.materialize_runs(
            ctx,
            pass,
            sc,
            aux,
            max_rows,
            max_rows,
            valid_rows.into(),
            |_| Ok((state, pos0, rope_delta)),
            dequant,
        )
    }

    /// The target already packed the taps in scratch row order. Share all
    /// linear projections across sessions. Only the final scatter depends
    /// on the particular ring, position and rotary offset of each request.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn materialize_ctx_rows<'s>(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &DFlash2Scratch,
        aux: &Tensor,
        rows: usize,
        at: impl Fn(usize) -> Result<(&'s DFlash2State, usize, i64)>,
        dequant: &Tensor,
    ) -> Result<()> {
        self.materialize_runs(ctx, pass, sc, aux, rows, 1, Arg::Const(1), at, dequant)
    }

    /// A sequence scatters one contiguous range with a possibly dynamic
    /// accepted length. An independent batch scatters one row per session.
    /// Sequences wider than `sc.mat_cap` (256 rows) loop in chunks so
    /// `ctx_hidden`/`ctx_k`/`ctx_v`/`dequant` stay compact.
    #[allow(clippy::too_many_arguments)]
    fn materialize_runs<'s>(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &DFlash2Scratch,
        aux: &Tensor,
        max_rows: usize,
        run_len: usize,
        valid_rows: Arg<'_>,
        at: impl Fn(usize) -> Result<(&'s DFlash2State, usize, i64)>,
        dequant: &Tensor,
    ) -> Result<()> {
        let cfg = &self.config;
        let row_elems = cfg.target_layer_ids.len() * cfg.hidden_size;
        ensure!(
            max_rows >= 1 && run_len >= 1 && max_rows.is_multiple_of(run_len),
            "materialize_ctx invalid max_rows={max_rows} run_len={run_len}"
        );
        if max_rows > sc.mat_cap {
            ensure!(
                run_len == max_rows,
                "materialize_ctx batched max_rows={max_rows} exceeds mat_cap={}",
                sc.mat_cap
            );
            let Arg::Const(total_valid) = valid_rows else {
                anyhow::bail!(
                    "materialize_ctx dynamic valid_rows with max_rows={max_rows} \
                     > mat_cap={}",
                    sc.mat_cap
                );
            };
            let (state, base_pos, delta) = at(0)?;
            for chunk_off in (0..max_rows).step_by(sc.mat_cap) {
                let chunk_rows = (max_rows - chunk_off).min(sc.mat_cap);
                let chunk_valid = total_valid.saturating_sub(chunk_off).min(chunk_rows);
                if chunk_valid == 0 {
                    break;
                }
                let aux_chunk =
                    aux.view(chunk_off * row_elems, &[chunk_rows, row_elems])?;
                self.materialize_chunk(
                    ctx,
                    pass,
                    sc,
                    &aux_chunk,
                    chunk_rows,
                    chunk_rows,
                    Arg::Const(chunk_valid),
                    |_| Ok((state, base_pos + chunk_off, delta)),
                    dequant,
                )?;
            }
            return Ok(());
        }
        self.materialize_chunk(
            ctx, pass, sc, aux, max_rows, run_len, valid_rows, at, dequant,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn materialize_chunk<'s>(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &DFlash2Scratch,
        aux: &Tensor,
        max_rows: usize,
        run_len: usize,
        valid_rows: Arg<'_>,
        at: impl Fn(usize) -> Result<(&'s DFlash2State, usize, i64)>,
        dequant: &Tensor,
    ) -> Result<()> {
        let cfg = &self.config;
        let kv_w = cfg.num_key_value_heads * cfg.head_dim;

        ensure!(
            (1..=sc.mat_cap).contains(&max_rows),
            "materialize_ctx invalid max_rows={max_rows} for scratch mat_cap={}",
            sc.mat_cap
        );
        let aux_rows = prefix_rows(aux, max_rows)?;
        let ctx_h = prefix_rows(&sc.ctx_hidden, max_rows)?;
        let k_tmp = prefix_rows(&sc.ctx_k, max_rows)?;
        let v_tmp = prefix_rows(&sc.ctx_v, max_rows)?;

        dflash2_project_sets(ctx, pass, &aux_rows, &[(&self.fc, &ctx_h)], dequant)?;
        pass.level_barrier(&[&ctx_h])?;
        rmsnorm_bf16(
            ctx,
            pass,
            &ctx_h,
            &self.hidden_norm,
            &ctx_h,
            cfg.rms_norm_eps,
            0.0,
        )?;
        pass.level_barrier(&[&ctx_h])?;

        let scatter = |l: usize, k: &Tensor, v: &Tensor| -> Result<()> {
            let shape = [run_len, cfg.num_key_value_heads, cfg.head_dim];
            for offset in (0..max_rows).step_by(run_len) {
                let (state, pos, delta) = at(offset)?;
                kd::kv_scatter_ring_bf16(
                    ctx,
                    pass,
                    &k.view(offset * kv_w, &shape)?,
                    &v.view(offset * kv_w, &shape)?,
                    &self.layers[l].k_norm,
                    &state.k_rings[l],
                    &state.v_rings[l],
                    run_len,
                    valid_rows,
                    pos,
                    delta,
                    cfg.num_key_value_heads,
                    state.layer_ring_slots[l],
                    cfg.rms_norm_eps,
                    cfg.rope_theta,
                )?;
            }
            Ok(())
        };
        let n_layers = self.layers.len();
        if max_rows <= crate::kernels::qwen_gguf::GEMV_MAX_ROWS_CMAT
            && max_rows * n_layers <= sc.mat_cap
        {
            let mut k_slices = Vec::with_capacity(n_layers);
            let mut v_slices = Vec::with_capacity(n_layers);
            let layer_elems = max_rows * kv_w;
            for l in 0..n_layers {
                k_slices.push(sc.ctx_k.view(l * layer_elems, &[max_rows, kv_w])?);
                v_slices.push(sc.ctx_v.view(l * layer_elems, &[max_rows, kv_w])?);
            }
            // Pair layers into 4-set GEMMs/GEMVs (reading `ctx_h` once per pair and
            // saturating all GPU cores) with zero barriers between projections.
            let mut l = 0;
            while l < n_layers {
                if l + 1 < n_layers {
                    let sets = [
                        (&self.layers[l].k_proj, &k_slices[l]),
                        (&self.layers[l].v_proj, &v_slices[l]),
                        (&self.layers[l + 1].k_proj, &k_slices[l + 1]),
                        (&self.layers[l + 1].v_proj, &v_slices[l + 1]),
                    ];
                    dflash2_project_sets(ctx, pass, &ctx_h, &sets, dequant)?;
                    l += 2;
                } else {
                    let s2 = [
                        (&self.layers[l].k_proj, &k_slices[l]),
                        (&self.layers[l].v_proj, &v_slices[l]),
                    ];
                    dflash2_project_sets(ctx, pass, &ctx_h, &s2, dequant)?;
                    l += 1;
                }
            }
            pass.level_barrier(&[&sc.ctx_k, &sc.ctx_v])?;
            if run_len == max_rows && n_layers > 1 {
                let (state, pos, delta) = at(0)?;
                let mut l0 = 0;
                while l0 < n_layers {
                    let ring_slots = state.layer_ring_slots[l0];
                    let mut l1 = l0 + 1;
                    while l1 < n_layers
                        && l1 - l0 < 5
                        && state.layer_ring_slots[l1] == ring_slots
                    {
                        l1 += 1;
                    }
                    let count = l1 - l0;
                    if count > 1
                        && sc.ctx_k.binding().1.is_multiple_of(4)
                        && sc.ctx_v.binding().1.is_multiple_of(4)
                        && (l0..l1).all(|idx| {
                            state.k_rings[idx].binding().1.is_multiple_of(4)
                                && state.v_rings[idx].binding().1.is_multiple_of(4)
                        })
                    {
                        let layer_refs: Vec<(&Tensor, &Tensor, &Tensor)> = (l0..l1)
                            .map(|idx| {
                                (
                                    &self.layers[idx].k_norm,
                                    &state.k_rings[idx],
                                    &state.v_rings[idx],
                                )
                            })
                            .collect();
                        let k_grp =
                            sc.ctx_k.view(l0 * layer_elems, &[count * layer_elems])?;
                        let v_grp =
                            sc.ctx_v.view(l0 * layer_elems, &[count * layer_elems])?;
                        kd::kv_scatter_ring_multi_bf16(
                            ctx,
                            pass,
                            &k_grp,
                            &v_grp,
                            &layer_refs,
                            max_rows,
                            valid_rows,
                            pos,
                            delta,
                            cfg.num_key_value_heads,
                            ring_slots,
                            cfg.rms_norm_eps,
                            cfg.rope_theta,
                        )?;
                    } else {
                        for idx in l0..l1 {
                            scatter(idx, &k_slices[idx], &v_slices[idx])?;
                        }
                    }
                    l0 = l1;
                }
            } else {
                for l in 0..n_layers {
                    scatter(l, &k_slices[l], &v_slices[l])?;
                }
            }
            pass.level_barrier(&[])?;
        } else {
            for (l, layer) in self.layers.iter().enumerate() {
                let sets = [(&layer.k_proj, &k_tmp), (&layer.v_proj, &v_tmp)];
                dflash2_project_sets(ctx, pass, &ctx_h, &sets, dequant)?;
                pass.level_barrier(&[&k_tmp, &v_tmp])?;
                scatter(l, &k_tmp, &v_tmp)?;
                pass.level_barrier(&[])?;
            }
        }
        Ok(())
    }

    /// Runs the 5-layer DFlash2 transformer body over `attn_len = cfg.attn_block_len(num_pred)`
    /// rows (expects `sc.x[0..attn_len]` to already hold the target embeddings
    /// of `[anchor, mask_id, ..., mask_id]`) and returns the `num_pred`
    /// prediction hidden states (`BF16 [num_pred, H]`, slots `1..=num_pred`)
    /// after final RMSNorm.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_draft_block_body<'t>(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &DFlash2State,
        sc: &DFlash2Scratch,
        base_pos: Pos<'t>,
        rope_delta: i64,
        num_pred: usize,
        dequant: &Tensor,
    ) -> Result<Tensor> {
        let cfg = &self.config;
        ensure!(
            (1..=cfg.max_drafts()).contains(&num_pred),
            "DFlash2 num_pred={num_pred} outside 1..={}",
            cfg.max_drafts()
        );
        let block_len = cfg.attn_block_len(num_pred);
        let h = cfg.hidden_size;
        let nq = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;

        let x = prefix_rows(&sc.x, block_len)?;
        let x_norm = prefix_rows(&sc.x_norm, block_len)?;
        let x_conv = prefix_rows(&sc.x_conv, block_len)?;
        let conv_delta = prefix_rows(&sc.conv_delta, block_len)?;
        let q = prefix_rows(&sc.q, block_len)?;
        let k = prefix_rows(&sc.k, block_len)?;
        let v = prefix_rows(&sc.v, block_len)?;
        let attn_out = prefix_rows(&sc.attn_out, block_len)?;
        let o_out = prefix_rows(&sc.o_out, block_len)?;
        let mlp_gate = prefix_rows(&sc.mlp_gate, block_len)?;
        let mlp_up = prefix_rows(&sc.mlp_up, block_len)?;
        let mlp_act = prefix_rows(&sc.mlp_act, block_len)?;
        let mlp_out = prefix_rows(&sc.mlp_out, block_len)?;

        // Initial input_layernorm for layer 0.
        rmsnorm_bf16(
            ctx,
            pass,
            &x,
            &self.layers[0].input_layernorm,
            &x_norm,
            cfg.rms_norm_eps,
            0.0,
        )?;
        pass.level_barrier(&[&x_norm])?;

        for (l, layer) in self.layers.iter().enumerate() {
            // 1. Optional attention dynamic conv prepare (DFlash2 only).
            let qkv_in = if let Some(aconv) = &layer.attention_conv {
                dflash2_project_sets(
                    ctx,
                    pass,
                    &x_norm,
                    &[(&aconv.kernel_projection, &conv_delta)],
                    dequant,
                )?;
                pass.level_barrier(&[&conv_delta])?;
                kd::grouped_conv_bf16(
                    ctx,
                    pass,
                    &x_norm,
                    &conv_delta,
                    &aconv.base_kernel,
                    &x_conv,
                    block_len,
                    h,
                    cfg.conv_group_size,
                    cfg.conv_kernel_size,
                    0,
                    block_len,
                )?;
                pass.level_barrier(&[&x_conv])?;
                &x_conv
            } else {
                &x_norm
            };

            // 2. Q/K/V projections + QK-norm + NeoX RoPE
            let qkv_sets =
                [(&layer.q_proj, &q), (&layer.k_proj, &k), (&layer.v_proj, &v)];
            dflash2_project_sets(ctx, pass, qkv_in, &qkv_sets, dequant)?;
            pass.level_barrier(&[&q, &k, &v])?;
            kd::qk_norm_rope_bf16(
                ctx,
                pass,
                &q.view(0, &[block_len, nq, hd])?,
                &k.view(0, &[block_len, nkv, hd])?,
                &layer.q_norm,
                &layer.k_norm,
                block_len,
                base_pos,
                rope_delta,
                nq,
                nkv,
                cfg.rms_norm_eps,
                cfg.rope_theta,
            )?;
            pass.level_barrier(&[&q, &k])?;

            // 3. Per-layer sliding-window or full-attention GQA (causal or bidirectional).
            let layer_ring = state.layer_ring_slots[l];
            let layer_window = cfg.layer_sliding_window[l]
                .unwrap_or_else(|| layer_ring.saturating_sub(cfg.block_size));
            let chunks = attention_chunks(base_pos.max);
            kd::attn_bf16(
                ctx,
                pass,
                &q.view(0, &[block_len, nq, hd])?,
                &state.k_rings[l],
                &state.v_rings[l],
                &k.view(0, &[block_len, nkv, hd])?,
                &v.view(0, &[block_len, nkv, hd])?,
                &sc.attn_partial,
                &attn_out.view(0, &[block_len, nq, hd])?,
                block_len,
                base_pos,
                nq,
                nkv,
                layer_ring,
                layer_window,
                chunks,
                cfg.layer_is_causal[l],
            )?;

            // 4. o_proj + optional attention_conv finish + residual add + post_attention_layernorm
            dflash2_project_sets(
                ctx,
                pass,
                &attn_out,
                &[(&layer.o_proj, &o_out)],
                dequant,
            )?;
            pass.level_barrier(&[&o_out])?;
            if let Some(aconv) = &layer.attention_conv {
                if h <= kd::CONV_ADD_RMSNORM_MAX_H {
                    kd::conv_add_rmsnorm_bf16(
                        ctx,
                        pass,
                        &o_out,
                        &conv_delta,
                        &aconv.base_kernel,
                        &x,
                        &layer.post_attention_layernorm,
                        &x_norm,
                        block_len,
                        h,
                        cfg.conv_group_size,
                        cfg.conv_kernel_size,
                        1,
                        block_len,
                        cfg.rms_norm_eps,
                    )?;
                    pass.level_barrier(&[&x, &x_norm])?;
                } else {
                    kd::grouped_conv_bf16(
                        ctx,
                        pass,
                        &o_out,
                        &conv_delta,
                        &aconv.base_kernel,
                        &x_conv,
                        block_len,
                        h,
                        cfg.conv_group_size,
                        cfg.conv_kernel_size,
                        1,
                        block_len,
                    )?;
                    pass.level_barrier(&[&x_conv])?;
                    add_bf16(ctx, pass, &x, &x_conv, &x)?;
                    pass.level_barrier(&[&x])?;
                    rmsnorm_bf16(
                        ctx,
                        pass,
                        &x,
                        &layer.post_attention_layernorm,
                        &x_norm,
                        cfg.rms_norm_eps,
                        0.0,
                    )?;
                    pass.level_barrier(&[&x_norm])?;
                }
            } else {
                add_bf16(ctx, pass, &x, &o_out, &x)?;
                pass.level_barrier(&[&x])?;
                rmsnorm_bf16(
                    ctx,
                    pass,
                    &x,
                    &layer.post_attention_layernorm,
                    &x_norm,
                    cfg.rms_norm_eps,
                    0.0,
                )?;
                pass.level_barrier(&[&x_norm])?;
            }

            // 5. Optional MLP dynamic conv prepare + SwiGLU MLP + residual add + next norm
            let mlp_in = if let Some(mconv) = &layer.mlp_conv {
                dflash2_project_sets(
                    ctx,
                    pass,
                    &x_norm,
                    &[(&mconv.kernel_projection, &conv_delta)],
                    dequant,
                )?;
                pass.level_barrier(&[&conv_delta])?;
                kd::grouped_conv_bf16(
                    ctx,
                    pass,
                    &x_norm,
                    &conv_delta,
                    &mconv.base_kernel,
                    &x_conv,
                    block_len,
                    h,
                    cfg.conv_group_size,
                    cfg.conv_kernel_size,
                    0,
                    block_len,
                )?;
                pass.level_barrier(&[&x_conv])?;
                &x_conv
            } else {
                &x_norm
            };

            let gu_sets = [(&layer.gate_proj, &mlp_gate), (&layer.up_proj, &mlp_up)];
            dflash2_project_sets(ctx, pass, mlp_in, &gu_sets, dequant)?;
            pass.level_barrier(&[&mlp_gate, &mlp_up])?;
            silu_mul_bf16(ctx, pass, &mlp_gate, &mlp_up, &mlp_act)?;
            pass.level_barrier(&[&mlp_act])?;
            dflash2_project_sets(
                ctx,
                pass,
                &mlp_act,
                &[(&layer.down_proj, &mlp_out)],
                dequant,
            )?;
            pass.level_barrier(&[&mlp_out])?;

            let next_norm = if l + 1 < self.layers.len() {
                &self.layers[l + 1].input_layernorm
            } else {
                &self.norm
            };
            if let Some(mconv) = &layer.mlp_conv {
                if h <= kd::CONV_ADD_RMSNORM_MAX_H {
                    kd::conv_add_rmsnorm_bf16(
                        ctx,
                        pass,
                        &mlp_out,
                        &conv_delta,
                        &mconv.base_kernel,
                        &x,
                        next_norm,
                        &x_norm,
                        block_len,
                        h,
                        cfg.conv_group_size,
                        cfg.conv_kernel_size,
                        1,
                        block_len,
                        cfg.rms_norm_eps,
                    )?;
                    pass.level_barrier(&[&x, &x_norm])?;
                } else {
                    kd::grouped_conv_bf16(
                        ctx,
                        pass,
                        &mlp_out,
                        &conv_delta,
                        &mconv.base_kernel,
                        &x_conv,
                        block_len,
                        h,
                        cfg.conv_group_size,
                        cfg.conv_kernel_size,
                        1,
                        block_len,
                    )?;
                    pass.level_barrier(&[&x_conv])?;
                    add_bf16(ctx, pass, &x, &x_conv, &x)?;
                    pass.level_barrier(&[&x])?;
                    rmsnorm_bf16(
                        ctx,
                        pass,
                        &x,
                        next_norm,
                        &x_norm,
                        cfg.rms_norm_eps,
                        0.0,
                    )?;
                    pass.level_barrier(&[&x_norm])?;
                }
            } else {
                add_bf16(ctx, pass, &x, &mlp_out, &x)?;
                pass.level_barrier(&[&x])?;
                rmsnorm_bf16(ctx, pass, &x, next_norm, &x_norm, cfg.rms_norm_eps, 0.0)?;
                pass.level_barrier(&[&x_norm])?;
            }
        }

        // Prediction rows are slots 1..=num_pred (slot 0 is the anchor token).
        x_norm.view(h, &[num_pred, h])
    }

    /// Batched variant of [`Self::encode_draft_block_body`] for `states.len()`
    /// concurrent sessions sharing one GPU pass over the DFlash2 layers.
    ///
    /// Expects `sc.x[0..batch * block_size]` to already hold the stacked
    /// `[anchor, mask, ..., mask]` embeddings for each session (one `block_size`
    /// block per session). Linear projections and grouped convolutions execute
    /// once across all `batch * block_size` rows, sharing assistant weights
    /// across all sessions. For `batch > 1`, QK-norm/RoPE, split-K ring-KV
    /// attention, and split-K combine execute as one grouped dispatch per stage
    /// across all active lanes via `sc.attn_lane_descs` and disjoint
    /// `sc.attn_partial` slices (zero inter-session barriers); single-session
    /// calls (`batch == 1`) stay on the solo fast path.
    ///
    /// Because `sc.attn_lane_descs` is updated via host `write_bytes`, this
    /// function must be called at most once per uncommitted `ComputePass` (and
    /// only while no prior pass referencing `sc` is still in flight on the GPU).
    ///
    /// Returns the `[batch * block_size, hidden_size]` BF16 post-final-norm view;
    /// session `bi`'s prediction rows live at rows `bi * block_size + 1 ..`.
    pub fn encode_draft_block_body_batch(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        states: &[(&DFlash2State, usize)],
        sc: &DFlash2Scratch,
        rope_delta: i64,
        dequant: &Tensor,
    ) -> Result<Tensor> {
        let batch = states.len();
        ensure!(
            batch >= 1 && batch <= sc.max_batch,
            "DFlash2 batch={batch} outside 1..={}",
            sc.max_batch
        );
        let cfg = &self.config;
        let block_len = cfg.block_size;
        let total_rows = batch * block_len;
        let h = cfg.hidden_size;
        let nq = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;

        let x = prefix_rows(&sc.x, total_rows)?;
        let x_norm = prefix_rows(&sc.x_norm, total_rows)?;
        let x_conv = prefix_rows(&sc.x_conv, total_rows)?;
        let conv_delta = prefix_rows(&sc.conv_delta, total_rows)?;
        let q = prefix_rows(&sc.q, total_rows)?;
        let k = prefix_rows(&sc.k, total_rows)?;
        let v = prefix_rows(&sc.v, total_rows)?;
        let attn_out = prefix_rows(&sc.attn_out, total_rows)?;
        let o_out = prefix_rows(&sc.o_out, total_rows)?;
        let mlp_gate = prefix_rows(&sc.mlp_gate, total_rows)?;
        let mlp_up = prefix_rows(&sc.mlp_up, total_rows)?;
        let mlp_act = prefix_rows(&sc.mlp_act, total_rows)?;
        let mlp_out = prefix_rows(&sc.mlp_out, total_rows)?;

        let batch_plan = if batch > 1 {
            if batch <= 64 {
                let mut stack_lanes = [(states[0].0, 0usize, 0i64, 0usize, 0usize); 64];
                for (bi, &(state, pos)) in states.iter().enumerate() {
                    stack_lanes[bi] =
                        (state, pos, rope_delta, bi * block_len, block_len);
                }
                Some(write_batched_attn_descs(cfg, sc, &stack_lanes[..batch])?)
            } else {
                let mut lanes = Vec::with_capacity(batch);
                for (bi, &(state, pos)) in states.iter().enumerate() {
                    lanes.push((state, pos, rope_delta, bi * block_len, block_len));
                }
                Some(write_batched_attn_descs(cfg, sc, &lanes)?)
            }
        } else {
            None
        };

        rmsnorm_bf16(
            ctx,
            pass,
            &x,
            &self.layers[0].input_layernorm,
            &x_norm,
            cfg.rms_norm_eps,
            0.0,
        )?;
        pass.level_barrier(&[&x_norm])?;

        for (l, layer) in self.layers.iter().enumerate() {
            let qkv_in = if let Some(aconv) = &layer.attention_conv {
                dflash2_project_sets(
                    ctx,
                    pass,
                    &x_norm,
                    &[(&aconv.kernel_projection, &conv_delta)],
                    dequant,
                )?;
                pass.level_barrier(&[&conv_delta])?;
                kd::grouped_conv_bf16(
                    ctx,
                    pass,
                    &x_norm,
                    &conv_delta,
                    &aconv.base_kernel,
                    &x_conv,
                    total_rows,
                    h,
                    cfg.conv_group_size,
                    cfg.conv_kernel_size,
                    0,
                    block_len,
                )?;
                pass.level_barrier(&[&x_conv])?;
                &x_conv
            } else {
                &x_norm
            };

            let qkv_sets =
                [(&layer.q_proj, &q), (&layer.k_proj, &k), (&layer.v_proj, &v)];
            dflash2_project_sets(ctx, pass, qkv_in, &qkv_sets, dequant)?;
            pass.level_barrier(&[&q, &k, &v])?;

            if let Some((max_rows_per_lane, max_chunks)) = batch_plan {
                let layer_descs = sc.attn_lane_descs.view(
                    l * batch * kd::ATTN_LANE_DESC_U32S,
                    &[batch * kd::ATTN_LANE_DESC_U32S],
                )?;
                kd::qk_norm_rope_batched_bf16(
                    ctx,
                    pass,
                    &q,
                    &k,
                    &layer.q_norm,
                    &layer.k_norm,
                    &layer_descs,
                    batch,
                    max_rows_per_lane,
                    nq,
                    nkv,
                    cfg.rms_norm_eps,
                    cfg.rope_theta,
                )?;
                pass.level_barrier(&[&q, &k])?;

                kd::attn_batched_bf16(
                    ctx,
                    pass,
                    &q,
                    &k,
                    &v,
                    &sc.attn_partial,
                    &attn_out,
                    &layer_descs,
                    batch,
                    max_rows_per_lane,
                    max_chunks,
                    nq,
                    nkv,
                    cfg.layer_is_causal[l],
                )?;
            } else {
                let (state, pos) = states[0];
                let qb = q.view(0, &[block_len, nq, hd])?;
                let kb = k.view(0, &[block_len, nkv, hd])?;
                let vb = v.view(0, &[block_len, nkv, hd])?;
                let ob = attn_out.view(0, &[block_len, nq, hd])?;
                kd::qk_norm_rope_bf16(
                    ctx,
                    pass,
                    &qb,
                    &kb,
                    &layer.q_norm,
                    &layer.k_norm,
                    block_len,
                    Pos::host(pos),
                    rope_delta,
                    nq,
                    nkv,
                    cfg.rms_norm_eps,
                    cfg.rope_theta,
                )?;
                pass.level_barrier(&[&q, &k])?;

                let layer_ring = state.layer_ring_slots[l];
                let layer_window = cfg.layer_sliding_window[l]
                    .unwrap_or_else(|| layer_ring.saturating_sub(cfg.block_size));
                let chunks = attention_chunks(pos);
                kd::attn_bf16(
                    ctx,
                    pass,
                    &qb,
                    &state.k_rings[l],
                    &state.v_rings[l],
                    &kb,
                    &vb,
                    &sc.attn_partial,
                    &ob,
                    block_len,
                    Pos::host(pos),
                    nq,
                    nkv,
                    layer_ring,
                    layer_window,
                    chunks,
                    cfg.layer_is_causal[l],
                )?;
            }

            dflash2_project_sets(
                ctx,
                pass,
                &attn_out,
                &[(&layer.o_proj, &o_out)],
                dequant,
            )?;
            pass.level_barrier(&[&o_out])?;
            if let Some(aconv) = &layer.attention_conv {
                if h <= kd::CONV_ADD_RMSNORM_MAX_H {
                    kd::conv_add_rmsnorm_bf16(
                        ctx,
                        pass,
                        &o_out,
                        &conv_delta,
                        &aconv.base_kernel,
                        &x,
                        &layer.post_attention_layernorm,
                        &x_norm,
                        total_rows,
                        h,
                        cfg.conv_group_size,
                        cfg.conv_kernel_size,
                        1,
                        block_len,
                        cfg.rms_norm_eps,
                    )?;
                    pass.level_barrier(&[&x, &x_norm])?;
                } else {
                    kd::grouped_conv_bf16(
                        ctx,
                        pass,
                        &o_out,
                        &conv_delta,
                        &aconv.base_kernel,
                        &x_conv,
                        total_rows,
                        h,
                        cfg.conv_group_size,
                        cfg.conv_kernel_size,
                        1,
                        block_len,
                    )?;
                    pass.level_barrier(&[&x_conv])?;
                    add_bf16(ctx, pass, &x, &x_conv, &x)?;
                    pass.level_barrier(&[&x])?;
                    rmsnorm_bf16(
                        ctx,
                        pass,
                        &x,
                        &layer.post_attention_layernorm,
                        &x_norm,
                        cfg.rms_norm_eps,
                        0.0,
                    )?;
                    pass.level_barrier(&[&x_norm])?;
                }
            } else {
                add_bf16(ctx, pass, &x, &o_out, &x)?;
                pass.level_barrier(&[&x])?;
                rmsnorm_bf16(
                    ctx,
                    pass,
                    &x,
                    &layer.post_attention_layernorm,
                    &x_norm,
                    cfg.rms_norm_eps,
                    0.0,
                )?;
                pass.level_barrier(&[&x_norm])?;
            }

            let mlp_in = if let Some(mconv) = &layer.mlp_conv {
                dflash2_project_sets(
                    ctx,
                    pass,
                    &x_norm,
                    &[(&mconv.kernel_projection, &conv_delta)],
                    dequant,
                )?;
                pass.level_barrier(&[&conv_delta])?;
                kd::grouped_conv_bf16(
                    ctx,
                    pass,
                    &x_norm,
                    &conv_delta,
                    &mconv.base_kernel,
                    &x_conv,
                    total_rows,
                    h,
                    cfg.conv_group_size,
                    cfg.conv_kernel_size,
                    0,
                    block_len,
                )?;
                pass.level_barrier(&[&x_conv])?;
                &x_conv
            } else {
                &x_norm
            };

            let gu_sets = [(&layer.gate_proj, &mlp_gate), (&layer.up_proj, &mlp_up)];
            dflash2_project_sets(ctx, pass, mlp_in, &gu_sets, dequant)?;
            pass.level_barrier(&[&mlp_gate, &mlp_up])?;
            silu_mul_bf16(ctx, pass, &mlp_gate, &mlp_up, &mlp_act)?;
            pass.level_barrier(&[&mlp_act])?;
            dflash2_project_sets(
                ctx,
                pass,
                &mlp_act,
                &[(&layer.down_proj, &mlp_out)],
                dequant,
            )?;
            pass.level_barrier(&[&mlp_out])?;

            let next_norm = if l + 1 < self.layers.len() {
                &self.layers[l + 1].input_layernorm
            } else {
                &self.norm
            };
            if let Some(mconv) = &layer.mlp_conv {
                if h <= kd::CONV_ADD_RMSNORM_MAX_H {
                    kd::conv_add_rmsnorm_bf16(
                        ctx,
                        pass,
                        &mlp_out,
                        &conv_delta,
                        &mconv.base_kernel,
                        &x,
                        next_norm,
                        &x_norm,
                        total_rows,
                        h,
                        cfg.conv_group_size,
                        cfg.conv_kernel_size,
                        1,
                        block_len,
                        cfg.rms_norm_eps,
                    )?;
                    pass.level_barrier(&[&x, &x_norm])?;
                } else {
                    kd::grouped_conv_bf16(
                        ctx,
                        pass,
                        &mlp_out,
                        &conv_delta,
                        &mconv.base_kernel,
                        &x_conv,
                        total_rows,
                        h,
                        cfg.conv_group_size,
                        cfg.conv_kernel_size,
                        1,
                        block_len,
                    )?;
                    pass.level_barrier(&[&x_conv])?;
                    add_bf16(ctx, pass, &x, &x_conv, &x)?;
                    pass.level_barrier(&[&x])?;
                    rmsnorm_bf16(
                        ctx,
                        pass,
                        &x,
                        next_norm,
                        &x_norm,
                        cfg.rms_norm_eps,
                        0.0,
                    )?;
                    pass.level_barrier(&[&x_norm])?;
                }
            } else {
                add_bf16(ctx, pass, &x, &mlp_out, &x)?;
                pass.level_barrier(&[&x])?;
                rmsnorm_bf16(ctx, pass, &x, next_norm, &x_norm, cfg.rms_norm_eps, 0.0)?;
                pass.level_barrier(&[&x_norm])?;
            }
        }

        Ok(x_norm)
    }

    /// Runs `candidate_selector.hidden_projection`, exact row-wise `topk16_f32`
    /// over already-projected `pred_logits`, and the bilinear Markov selector
    /// into `out_tokens`, `out_probs`, and `dists`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_draft_block_tail(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &DFlash2Scratch,
        pred_hs: &Tensor,
        pred_logits: &Tensor,
        topk_layout: kd::TopkLayout,
        block_ids: &Tensor,
        num_pred: usize,
        params: &SamplingParams,
        step0: usize,
        out_tokens: &Tensor,
        out_probs: &Tensor,
        dists: &DraftDists,
        dequant: &Tensor,
    ) -> Result<()> {
        let cfg = &self.config;
        let h_proj_opt = if let Some(sel) = &self.selector {
            let h_proj = prefix_rows(&sc.h_proj, num_pred)?;
            dflash2_project_sets(
                ctx,
                pass,
                pred_hs,
                &[(&sel.hidden_projection, &h_proj)],
                dequant,
            )?;
            pass.level_barrier(&[pred_logits, &h_proj])?;
            Some(h_proj)
        } else {
            pass.level_barrier(&[pred_logits])?;
            None
        };

        kd::topk16_f32(
            ctx,
            pass,
            pred_logits,
            &sc.topk_part_vals,
            &sc.topk_part_ids,
            &sc.cand_vals,
            &sc.cand_ids,
            num_pred,
            cfg.valid_vocab_size,
            cfg.selector_top_k,
            topk_layout,
        )?;

        // Use bit 31 (`0x8000_0000`) on top of `draft_step` (`0x4000_0000`) so
        // DFlash2's proposal RNG namespace (`0xC000_0000..=0xFFFF_FFFF`) is
        // strictly disjoint from both target draws (`0x0000_0000..=0x3FFF_FFFF`)
        // and built-in MTP draws (`0x4000_0000..=0x7FFF_FFFF`) in hybrid mode.
        let dflash2_rng_step = draft_step(step0) | 0x8000_0000;
        let temp = if params.is_greedy() { 0.0 } else { params.temperature };
        let codebooks = match (&self.selector, &h_proj_opt) {
            (Some(sel), Some(hp)) => {
                Some((hp, &sel.predecessor_codebook, &sel.successor_codebook))
            }
            _ => None,
        };
        kd::selector_bf16(
            ctx,
            pass,
            &sc.cand_ids,
            &sc.cand_vals,
            codebooks,
            block_ids,
            out_tokens,
            out_probs,
            dists,
            num_pred,
            cfg.valid_vocab_size,
            cfg.selector_rank,
            cfg.selector_top_k,
            temp,
            params.top_k,
            params.top_p,
            params.min_p,
            cfg.output_multiplier,
            cfg.final_logit_softcapping,
            cfg.softcap_mode == SoftcapMode::AfterCorrection,
            params.seed,
            dflash2_rng_step,
        )?;
        pass.level_barrier(&[out_tokens, out_probs])
    }

    /// Runs `hidden_projection`, row-wise top-16 over already-projected
    /// `pred_logits`, and the optimal <=16-node Markov tree selector.
    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    pub fn encode_draft_tree_tail(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &DFlash2Scratch,
        pred_hs: &Tensor,
        pred_logits: &Tensor,
        topk_layout: kd::TopkLayout,
        anchor_buf: &Tensor,
        num_pred: usize,
        tree_budget: usize,
        min_logp: f32,
        tree_tokens: &Tensor,
        tree_parents: &Tensor,
        tree_depths: &Tensor,
        tree_masks: &Tensor,
        tree_meta: &Tensor,
        tree_logps: Option<&Tensor>,
        dequant: &Tensor,
    ) -> Result<()> {
        let cfg = &self.config;
        let h_proj_opt = if let Some(sel) = &self.selector {
            let h_proj = prefix_rows(&sc.h_proj, num_pred)?;
            dflash2_project_sets(
                ctx,
                pass,
                pred_hs,
                &[(&sel.hidden_projection, &h_proj)],
                dequant,
            )?;
            pass.level_barrier(&[pred_logits, &h_proj])?;
            Some(h_proj)
        } else {
            pass.level_barrier(&[pred_logits])?;
            None
        };

        kd::topk16_f32(
            ctx,
            pass,
            pred_logits,
            &sc.topk_part_vals,
            &sc.topk_part_ids,
            &sc.cand_vals,
            &sc.cand_ids,
            num_pred,
            cfg.valid_vocab_size,
            cfg.selector_top_k,
            topk_layout,
        )?;

        let codebooks = match (&self.selector, &h_proj_opt) {
            (Some(sel), Some(hp)) => {
                ensure!(
                    sel.predecessor_codebook.dtype() == DType::BF16
                        && sel.successor_codebook.dtype() == DType::BF16,
                    "dflash2_tree_selector_bf16 requires BF16 selector codebooks"
                );
                Some((hp, &sel.predecessor_codebook, &sel.successor_codebook))
            }
            _ => None,
        };
        kd::tree_selector_bf16(
            ctx,
            pass,
            &sc.cand_ids,
            &sc.cand_vals,
            codebooks,
            anchor_buf,
            tree_tokens,
            tree_parents,
            tree_depths,
            tree_masks,
            tree_meta,
            tree_logps,
            num_pred,
            tree_budget,
            cfg.valid_vocab_size,
            cfg.selector_rank,
            cfg.selector_top_k,
            cfg.output_multiplier,
            cfg.final_logit_softcapping,
            cfg.softcap_mode == SoftcapMode::AfterCorrection,
            min_logp,
        )?;
        if let Some(lp) = tree_logps {
            pass.level_barrier(&[
                tree_tokens,
                tree_parents,
                tree_depths,
                tree_masks,
                tree_meta,
                lp,
            ])
        } else {
            pass.level_barrier(&[
                tree_tokens,
                tree_parents,
                tree_depths,
                tree_masks,
                tree_meta,
            ])
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_draft_lm_head(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &DFlash2Scratch,
        pred_hs: &Tensor,
        target_lm_head: &LinearWeights,
        wide_head: bool,
        num_pred: usize,
        dequant: &Tensor,
    ) -> Result<(Tensor, kd::TopkLayout)> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        if !wide_head && let Some((low_rows, spec_from)) = sc.narrow_range {
            let spec_rows = vocab - spec_from;
            if let (Some(narrow_buf), Some(gguf)) =
                (&sc.pred_logits_narrow, target_lm_head.gguf())
                && gguf.parts.len() == 1
            {
                let p = &gguf.parts[0];
                let mut low_w = p.clone();
                low_w.t = p.t.view(0, &[low_rows * p.row_bytes])?;
                low_w.rows = low_rows;
                let mut spec_w = p.clone();
                spec_w.t =
                    p.t.view(spec_from * p.row_bytes, &[spec_rows * p.row_bytes])?;
                spec_w.rows = spec_rows;
                let wide_ok = num_pred <= crate::kernels::qwen_gguf::GEMV_MAX_ROWS
                    || (num_pred <= crate::kernels::qwen_gguf::GEMV_MAX_ROWS_WIDE
                        && crate::kernels::qwen_gguf::gemv_supports_wide(
                            ctx, p.ty, p.cols, low_w.rows, num_pred,
                        )
                        && crate::kernels::qwen_gguf::gemv_supports_wide(
                            ctx,
                            p.ty,
                            p.cols,
                            spec_w.rows,
                            num_pred,
                        ));
                if wide_ok {
                    let y_low = narrow_buf.view(0, &[narrow_buf.numel()])?;
                    let y_spec = narrow_buf
                        .view(spec_from, &[narrow_buf.numel() - spec_from])?;
                    crate::kernels::qwen_gguf::gemv_sets(
                        ctx,
                        pass,
                        pred_hs,
                        &[(&low_w, &y_low), (&spec_w, &y_spec)],
                        num_pred,
                        h,
                        Some(vocab),
                    )?;
                } else {
                    for r in
                        (0..num_pred).step_by(crate::kernels::qwen_gguf::GEMV_MAX_ROWS)
                    {
                        let rows = (num_pred - r)
                            .min(crate::kernels::qwen_gguf::GEMV_MAX_ROWS);
                        let a_r = pred_hs.view(r * h, &[rows, h])?;
                        let base = r * vocab;
                        let y_low =
                            narrow_buf.view(base, &[narrow_buf.numel() - base])?;
                        let y_spec = narrow_buf.view(
                            base + spec_from,
                            &[narrow_buf.numel() - base - spec_from],
                        )?;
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
                }
                return Ok((
                    prefix_rows(narrow_buf, num_pred)?,
                    kd::TopkLayout::StridedNarrow {
                        low_end: low_rows,
                        high_start: spec_from,
                    },
                ));
            } else if let LinearWeights::Affine(q) = target_lm_head {
                let low_w = LinearWeights::Affine(q.view_rows(0, low_rows)?);
                let spec_w = LinearWeights::Affine(q.view_rows(spec_from, spec_rows)?);
                let low_out = sc.pred_logits.view(0, &[num_pred, low_rows])?;
                let spec_out =
                    sc.pred_logits.view(num_pred * low_rows, &[num_pred, spec_rows])?;
                project_mat(ctx, pass, pred_hs, &low_w, &low_out, dequant)?;
                project_mat(ctx, pass, pred_hs, &spec_w, &spec_out, dequant)?;
                return Ok((
                    sc.pred_logits.view(0, &[num_pred * (low_rows + spec_rows)])?,
                    kd::TopkLayout::CompactNarrow {
                        low_end: low_rows,
                        high_start: spec_from,
                    },
                ));
            }
        }
        let full = prefix_rows(&sc.pred_logits, num_pred)?;
        project_mat(ctx, pass, pred_hs, target_lm_head, &full, dequant)?;
        Ok((full, kd::TopkLayout::Full))
    }

    /// Runs the 5-layer DFlash2 block for `num_pred` proposals (`1..=max_drafts()`),
    /// projects `pred_hs` through `target_lm_head` (narrow when allowed) and
    /// `candidate_selector.hidden_projection`, selects top-K candidates, and
    /// builds a <=16-node Markov draft tree (writing optional cumulative
    /// `tree_logps`).
    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    pub fn encode_draft_tree_block<'t>(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &DFlash2State,
        sc: &DFlash2Scratch,
        target_lm_head: &LinearWeights,
        wide_head: bool,
        anchor_buf: &Tensor,
        base_pos: Pos<'t>,
        rope_delta: i64,
        num_pred: usize,
        tree_budget: usize,
        min_logp: f32,
        tree_tokens: &Tensor,
        tree_parents: &Tensor,
        tree_depths: &Tensor,
        tree_masks: &Tensor,
        tree_meta: &Tensor,
        tree_logps: Option<&Tensor>,
        dequant: &Tensor,
    ) -> Result<()> {
        let pred_hs = self.encode_draft_block_body(
            ctx, pass, state, sc, base_pos, rope_delta, num_pred, dequant,
        )?;
        let (pred_logits, topk_layout) = self.encode_draft_lm_head(
            ctx,
            pass,
            sc,
            &pred_hs,
            target_lm_head,
            wide_head,
            num_pred,
            dequant,
        )?;
        self.encode_draft_tree_tail(
            ctx,
            pass,
            sc,
            &pred_hs,
            &pred_logits,
            topk_layout,
            anchor_buf,
            num_pred,
            tree_budget,
            min_logp,
            tree_tokens,
            tree_parents,
            tree_depths,
            tree_masks,
            tree_meta,
            tree_logps,
            dequant,
        )
    }

    /// Runs the 5-layer DFlash2 block for `num_pred` proposals (`1..=max_drafts()`),
    /// projects `pred_hs` through `target_lm_head` (narrow when allowed) and
    /// `candidate_selector.hidden_projection`, selects top-K candidates, and
    /// walks the bilinear Markov selector into `out_tokens` + `dists`.
    ///
    /// Expects `sc.x[0..cfg.attn_block_len(num_pred)]` to already hold the
    /// target embeddings of `[anchor, mask_id, ..., mask_id]`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_draft_block<'t>(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &DFlash2State,
        sc: &DFlash2Scratch,
        target_lm_head: &LinearWeights,
        wide_head: bool,
        block_ids: &Tensor,
        base_pos: Pos<'t>,
        rope_delta: i64,
        num_pred: usize,
        params: &SamplingParams,
        step0: usize,
        out_tokens: &Tensor,
        out_probs: &Tensor,
        dists: &DraftDists,
        dequant: &Tensor,
    ) -> Result<()> {
        let pred_hs = self.encode_draft_block_body(
            ctx, pass, state, sc, base_pos, rope_delta, num_pred, dequant,
        )?;
        let (pred_logits, topk_layout) = self.encode_draft_lm_head(
            ctx,
            pass,
            sc,
            &pred_hs,
            target_lm_head,
            wide_head,
            num_pred,
            dequant,
        )?;
        self.encode_draft_block_tail(
            ctx,
            pass,
            sc,
            &pred_hs,
            &pred_logits,
            topk_layout,
            block_ids,
            num_pred,
            params,
            step0,
            out_tokens,
            out_probs,
            dists,
            dequant,
        )
    }
}

/// Per-session DFlash / DFlash2 sliding (and optional full-attention) KV state.
pub struct DFlash2State {
    pub k_rings: Vec<Tensor>,
    pub v_rings: Vec<Tensor>,
    /// Power-of-two slot capacity per layer (`cfg.ring_slots` for sliding
    /// layers; grows dynamically for `full_attention` layers).
    pub layer_ring_slots: Vec<usize>,
    /// True for each layer whose KV ring is full-attention (no sliding window).
    layer_is_full: Vec<bool>,
    num_key_value_heads: usize,
    head_dim: usize,
    pub ring_slots: usize,
    pub window: usize,
    /// [`DFlash2Config::identity`] of the weights that fill the rings.
    identity: [u8; 32],
    /// Monotonic per-session draft RNG counter so rejected proposals,
    /// checkpoint restores, and adaptive depth changes never reuse a uniform.
    rng_counter: std::cell::Cell<u32>,
}

/// Snapshot of a DFlash / DFlash2 KV state for session checkpoints / rollbacks.
#[derive(Clone)]
pub struct DFlash2Snapshot {
    k_rings: Vec<Tensor>,
    v_rings: Vec<Tensor>,
    rings: Vec<Ring>,
    identity: [u8; 32],
}

/// The rows a drafter resumed at `pos` can attend to, layer by layer, keys
/// first: the disk order of its state.
fn ring_layout(
    k_rings: &[Tensor],
    v_rings: &[Tensor],
    rings: &[Ring],
    pos: usize,
) -> Vec<Segment> {
    let mut out = Vec::new();
    for ((k, v), &ring) in k_rings.iter().zip(v_rings).zip(rings) {
        checkpoint::push_ring(&mut out, k, pos, ring);
        checkpoint::push_ring(&mut out, v, pos, ring);
    }
    out
}

/// Opens the drafter section that follows a target's state in a checkpoint
/// file. No target layout ends in it, so a load without a drafter can tell a
/// section it does not need from a damaged file.
const SECTION_MAGIC: [u8; 8] = *b"LILYDF2\0";
/// Raise it when the header or the order of the rows changes.
const SECTION_VERSION: u64 = 1;
/// Magic, version, then the caller's flag.
const SECTION_FLAG_AT: usize = 16;

/// Everything a reader knows beforehand from its own drafter and the position,
/// so it compares the header instead of trusting a length in the file. Only
/// `flag` is news to it.
fn section_header(
    identity: &[u8; 32],
    shape: [usize; 2],
    rings: &[Ring],
    pos: usize,
    flag: bool,
) -> Vec<u8> {
    let mut out = SECTION_MAGIC.to_vec();
    let mut put = |n: usize| out.extend_from_slice(&(n as u64).to_le_bytes());
    put(SECTION_VERSION as usize);
    put(usize::from(flag));
    for n in [pos, shape[0], shape[1], rings.len()] {
        put(n);
    }
    for ring in rings {
        put(pos.min(ring.window));
    }
    out.extend_from_slice(identity);
    out
}

/// Continues the checksum `h` over `row`, in four lanes because it reads tens
/// of megabytes. It finds damage, not forgery. The rings of a reader may wrap
/// elsewhere than the writer's, so the unit is a row, never a run of them.
fn section_checksum(h: u64, row: &[u8]) -> u64 {
    const K: u64 = 0x9e37_79b9_7f4a_7c15;
    let mix = |h: u64, w: u64| (h ^ w).wrapping_mul(K).rotate_left(29);
    let word = |b: &[u8]| {
        let mut w = [0; 8];
        w[..b.len()].copy_from_slice(b);
        u64::from_le_bytes(w)
    };
    let mut lanes = [h, h ^ 1, h ^ 2, h ^ 3];
    let mut blocks = row.chunks_exact(32);
    for block in &mut blocks {
        for (lane, w) in lanes.iter_mut().zip(block.chunks_exact(8)) {
            *lane = mix(*lane, word(w));
        }
    }
    for (lane, w) in lanes.iter_mut().zip(blocks.remainder().chunks(8)) {
        *lane = mix(*lane, word(w));
    }
    lanes.into_iter().fold(row.len() as u64, mix)
}

/// [`section_header`], then the checksum of it and of the `rows` that follow.
fn section_head<'a>(
    mut header: Vec<u8>,
    rows: impl Iterator<Item = &'a [u8]>,
) -> Vec<u8> {
    let sum = rows.fold(section_checksum(0, &header), section_checksum);
    header.extend_from_slice(&sum.to_le_bytes());
    header
}

/// The drafter section of a checkpoint file at `pos`: its head, then the rows of
/// [`ring_layout`]. The checksum reads the rows now, so the rings must be idle
/// as for writing the layout.
fn section_layout(
    k_rings: &[Tensor],
    v_rings: &[Tensor],
    rings: &[Ring],
    identity: &[u8; 32],
    pos: usize,
    flag: bool,
) -> Vec<Segment> {
    let shape = k_rings.first().map_or([0, 0], |k| [k.shape()[1], k.shape()[2]]);
    let rows = k_rings.iter().zip(v_rings).zip(rings).flat_map(|((k, v), &ring)| {
        [k, v].into_iter().flat_map(move |t| {
            let stride = t.byte_len() / ring.slots;
            ring.runs(pos).flat_map(move |(start, n)| {
                t.contents()[start * stride..(start + n) * stride].chunks_exact(stride)
            })
        })
    });
    let head = section_head(section_header(identity, shape, rings, pos, flag), rows);
    let mut out = vec![Segment::Bytes(head)];
    out.extend(ring_layout(k_rings, v_rings, rings, pos));
    out
}

/// Ends a checkpoint file for a load without a drafter: a drafter section is
/// left unread, anything else past the target's state is an error.
pub(crate) fn skip_section(r: &mut dyn std::io::Read, kind: &str) -> Result<()> {
    use std::io::Read as _;
    let mut magic = Vec::new();
    (&mut *r).take(SECTION_MAGIC.len() as u64).read_to_end(&mut magic)?;
    ensure!(
        magic.is_empty() || magic == SECTION_MAGIC,
        "{kind} layout holds bytes past its end"
    );
    Ok(())
}

impl DFlash2Snapshot {
    /// Disk layout of a snapshot taken at `pos` ([`DFlash2State::layout`]).
    pub(crate) fn layout(&self, pos: usize) -> Vec<Segment> {
        ring_layout(&self.k_rings, &self.v_rings, &self.rings, pos)
    }

    /// The drafter section of a snapshot taken at `pos`
    /// ([`DFlash2State::section`]).
    pub(crate) fn section(&self, pos: usize, flag: bool) -> Vec<Segment> {
        section_layout(
            &self.k_rings,
            &self.v_rings,
            &self.rings,
            &self.identity,
            pos,
            flag,
        )
    }

    /// Reads the drafter section [`Self::section`] wrote at `pos`, and its flag,
    /// to the end of the file, into rings of `slots` rows. A section that is
    /// missing, damaged or another drafter's gives `None`: the target's state
    /// before it is good, and the drafter only proposes.
    pub(crate) fn read_section(
        ctx: &MetalContext,
        cfg: &DFlash2Config,
        slots: usize,
        pos: usize,
        r: &mut dyn std::io::Read,
    ) -> Result<Option<(Self, bool)>> {
        match Self::section_rows(cfg, slots, pos, r) {
            Ok((rows, flag)) => {
                let snapshot = Self::read(ctx, cfg, slots, pos, &mut &rows[..])?;
                Ok(Some((snapshot, flag)))
            }
            Err(why) => {
                eprintln!(
                    "dflash2: a session from disk resumes at {pos} without its draft context: {why:#}"
                );
                Ok(None)
            }
        }
    }

    /// The checked rows of a drafter section, and its flag.
    fn section_rows(
        cfg: &DFlash2Config,
        slots: usize,
        pos: usize,
        r: &mut dyn std::io::Read,
    ) -> Result<(Vec<u8>, bool)> {
        use std::io::Read as _;
        let rings = Self::rings_at(cfg, slots, pos)?;
        let shape = [cfg.num_key_value_heads, cfg.head_dim];
        let header = |flag| section_header(&cfg.identity, shape, &rings, pos, flag);
        let stride = shape[0] * shape[1] * DType::BF16.size();
        let rows: usize = rings.iter().map(|ring| 2 * pos.min(ring.window)).sum();
        let head_len = header(false).len();
        let len = head_len + 8 + rows * stride;
        let mut bytes = Vec::new();
        // One byte more, to see a section that is too long.
        (&mut *r).take(len as u64 + 1).read_to_end(&mut bytes)?;
        ensure!(!bytes.is_empty(), "the file has none");
        ensure!(bytes.len() >= head_len + 8, "it ends in its header");
        let flag = bytes[SECTION_FLAG_AT] != 0;
        ensure!(
            bytes[..head_len] == header(flag),
            "it is of another drafter, version or shape"
        );
        ensure!(bytes.len() == len, "it does not hold {len} bytes");
        let rows = bytes.split_off(head_len + 8);
        ensure!(
            bytes == section_head(header(flag), rows.chunks_exact(stride)),
            "its checksum is wrong"
        );
        Ok((rows, flag))
    }

    /// The rings of a drafter read back at `pos`, with `slots` rows for each
    /// sliding layer.
    fn rings_at(cfg: &DFlash2Config, slots: usize, pos: usize) -> Result<Vec<Ring>> {
        let full = full_ring_slots_for_tokens(pos)?.max(slots);
        Ok(cfg
            .layer_sliding_window
            .iter()
            .map(|window| match window {
                Some(_) => Ring { window: cfg.sliding_window, slots },
                None => Ring { window: full, slots: full },
            })
            .collect())
    }

    /// Reads what [`Self::layout`] wrote at `pos` into rings of `slots` rows.
    /// Every size comes from `cfg`.
    pub(crate) fn read(
        ctx: &MetalContext,
        cfg: &DFlash2Config,
        slots: usize,
        pos: usize,
        r: &mut dyn std::io::Read,
    ) -> Result<Self> {
        let rings = Self::rings_at(cfg, slots, pos)?;
        let shape = [cfg.num_key_value_heads, cfg.head_dim];
        let (mut k_rings, mut v_rings) = (Vec::new(), Vec::new());
        for &ring in &rings {
            for out in [&mut k_rings, &mut v_rings] {
                let width = shape[0] * shape[1];
                let t = checkpoint::read_ring(ctx, r, pos, ring, width, DType::BF16)?;
                out.push(t.view(0, &[ring.slots, shape[0], shape[1]])?);
            }
        }
        Ok(Self { k_rings, v_rings, rings, identity: cfg.identity })
    }

    pub fn bytes(&self) -> usize {
        self.k_rings.iter().chain(&self.v_rings).map(Tensor::byte_len).sum()
    }
}

impl DFlash2State {
    /// Full-attention layers cannot wrap. A queued step must stop before
    /// any such ring needs growth, even if the target still has capacity.
    #[cfg(test)]
    pub(crate) fn full_capacity(&self) -> usize {
        self.layer_ring_slots
            .iter()
            .zip(&self.layer_is_full)
            .find_map(|(&slots, &full)| full.then_some(slots))
            .unwrap_or(usize::MAX)
    }

    pub fn new(ctx: &MetalContext, cfg: &DFlash2Config) -> Result<Self> {
        Self::new_with_slots(ctx, cfg, cfg.ring_slots, cfg.ring_slots)
    }

    /// Allocates per-layer KV rings, sizing any `full_attention` layers to
    /// `full_ring_slots` (`>= cfg.ring_slots`).
    pub fn new_with_full_slots(
        ctx: &MetalContext,
        cfg: &DFlash2Config,
        full_ring_slots: usize,
    ) -> Result<Self> {
        Self::new_with_slots(ctx, cfg, cfg.ring_slots, full_ring_slots)
    }

    /// Allocates per-layer KV rings with custom sliding (`>= cfg.ring_slots`)
    /// and full-attention (`>= sliding_slots`) capacities so callers with
    /// larger prefill rollback windows (such as Glimmer `snapshot_at`) keep
    /// their exact ring slack.
    pub fn new_with_slots(
        ctx: &MetalContext,
        cfg: &DFlash2Config,
        sliding_slots: usize,
        full_ring_slots: usize,
    ) -> Result<Self> {
        let sliding = sliding_slots.max(cfg.ring_slots);
        let full_slots = full_ring_slots.max(sliding);
        let mut k_rings = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v_rings = Vec::with_capacity(cfg.num_hidden_layers);
        let mut layer_ring_slots = Vec::with_capacity(cfg.num_hidden_layers);
        let mut layer_is_full = Vec::with_capacity(cfg.num_hidden_layers);
        for &win in &cfg.layer_sliding_window {
            let slots = if win.is_some() { sliding } else { full_slots };
            k_rings.push(Tensor::zeros(
                ctx,
                &[slots, cfg.num_key_value_heads, cfg.head_dim],
                DType::BF16,
            )?);
            v_rings.push(Tensor::zeros(
                ctx,
                &[slots, cfg.num_key_value_heads, cfg.head_dim],
                DType::BF16,
            )?);
            layer_ring_slots.push(slots);
            layer_is_full.push(win.is_none());
        }
        Ok(Self {
            k_rings,
            v_rings,
            layer_ring_slots,
            layer_is_full,
            num_key_value_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            ring_slots: sliding,
            window: cfg.sliding_window,
            identity: cfg.identity,
            rng_counter: std::cell::Cell::new(0),
        })
    }

    /// Grows any `full_attention` layer KV buffer so `tokens` context positions
    /// fit without wrapping, preserving existing entries `0..pos`.
    pub fn ensure_full_capacity_for_pos(
        &mut self,
        ctx: &MetalContext,
        tokens: usize,
        pos: usize,
    ) -> Result<()> {
        if !self.layer_is_full.iter().any(|&f| f) {
            return Ok(());
        }
        let need = full_ring_slots_for_tokens(tokens)?;
        let row_bytes = self.num_key_value_heads * self.head_dim * 2;
        let copy_len = pos * row_bytes;
        for (l, &is_full) in self.layer_is_full.iter().enumerate() {
            if !is_full || self.layer_ring_slots[l] >= need {
                continue;
            }
            let nk = Tensor::zeros(
                ctx,
                &[need, self.num_key_value_heads, self.head_dim],
                DType::BF16,
            )?;
            let nv = Tensor::zeros(
                ctx,
                &[need, self.num_key_value_heads, self.head_dim],
                DType::BF16,
            )?;
            if copy_len > 0 {
                let len = copy_len.min(self.k_rings[l].byte_len());
                ctx.blit_copy(&[
                    BlitCopy {
                        src: &self.k_rings[l],
                        src_offset: 0,
                        dst: &nk,
                        dst_offset: 0,
                        len,
                    },
                    BlitCopy {
                        src: &self.v_rings[l],
                        src_offset: 0,
                        dst: &nv,
                        dst_offset: 0,
                        len,
                    },
                ])?;
            }
            self.k_rings[l] = nk;
            self.v_rings[l] = nv;
            self.layer_ring_slots[l] = need;
        }
        Ok(())
    }

    /// Grows any `full_attention` layer KV buffer so `tokens` context positions
    /// fit without wrapping, preserving existing entries `0..pos`.
    pub fn ensure_full_capacity(
        &mut self,
        ctx: &MetalContext,
        _cfg: &DFlash2Config,
        tokens: usize,
        pos: usize,
    ) -> Result<()> {
        self.ensure_full_capacity_for_pos(ctx, tokens, pos)
    }

    /// Resets the per-generation draft RNG counter at the start of a new
    /// request (including prefix-cached / checkpoint-restored sessions) so
    /// seeded replay matches a fresh session without rewinding mid-generation.
    pub fn reset_rng(&self) {
        self.rng_counter.set(0);
    }

    /// Allocates `count` fresh draft RNG step slots monotonically within a
    /// generation without reusing any prior index across rejections,
    /// mid-generation checkpoints, or adaptive depth changes.
    pub fn next_rng_step(&self, count: usize) -> usize {
        let cur = self.rng_counter.get();
        let next = cur.wrapping_add(count as u32) & 0x3FFF_FFFF;
        self.rng_counter.set(next);
        cur as usize
    }

    pub fn bytes(&self) -> usize {
        self.k_rings.iter().chain(&self.v_rings).map(Tensor::byte_len).sum()
    }

    pub fn reset(&self) {
        for t in self.k_rings.iter().chain(&self.v_rings) {
            t.zero_fill();
        }
        self.rng_counter.set(0);
    }

    /// The live context window and capacity of each layer's ring.
    fn rings(&self) -> Vec<Ring> {
        self.layer_ring_slots
            .iter()
            .zip(&self.layer_is_full)
            .map(|(&slots, &full)| Ring {
                window: if full { slots } else { self.window },
                slots,
            })
            .collect()
    }

    /// Disk layout of the live state at `pos`, the bytes a snapshot taken now
    /// would write.
    pub(crate) fn layout(&self, pos: usize) -> Vec<Segment> {
        ring_layout(&self.k_rings, &self.v_rings, &self.rings(), pos)
    }

    /// Drafter section of a checkpoint file for the live state at `pos`, the
    /// bytes a snapshot taken now would write. `flag` is the caller's to use.
    pub(crate) fn section(&self, pos: usize, flag: bool) -> Vec<Segment> {
        section_layout(
            &self.k_rings,
            &self.v_rings,
            &self.rings(),
            &self.identity,
            pos,
            flag,
        )
    }

    pub fn snapshot(&self, ctx: &MetalContext) -> Result<DFlash2Snapshot> {
        let mut k_rings = Vec::with_capacity(self.k_rings.len());
        let mut v_rings = Vec::with_capacity(self.v_rings.len());
        for (k, v) in self.k_rings.iter().zip(&self.v_rings) {
            k_rings.push(Tensor::zeros(ctx, k.shape(), DType::BF16)?);
            v_rings.push(Tensor::zeros(ctx, v.shape(), DType::BF16)?);
        }
        crate::engine::cache::blit_tensors(
            ctx,
            self.k_rings.iter().zip(&k_rings).chain(self.v_rings.iter().zip(&v_rings)),
        )?;
        Ok(DFlash2Snapshot {
            k_rings,
            v_rings,
            rings: self.rings(),
            identity: self.identity,
        })
    }

    pub fn restore(
        &mut self,
        ctx: &MetalContext,
        snap: &DFlash2Snapshot,
    ) -> Result<()> {
        for (l, src) in snap.k_rings.iter().enumerate() {
            if self.k_rings[l].byte_len() != src.byte_len() {
                self.k_rings[l] = Tensor::zeros(ctx, src.shape(), DType::BF16)?;
                self.v_rings[l] = Tensor::zeros(ctx, src.shape(), DType::BF16)?;
                self.layer_ring_slots[l] = src.shape()[0];
            }
        }
        self.rng_counter.set(0);
        crate::engine::cache::blit_tensors(
            ctx,
            snap.k_rings
                .iter()
                .zip(&self.k_rings)
                .chain(snap.v_rings.iter().zip(&self.v_rings)),
        )
    }

    pub fn copy_from(&mut self, ctx: &MetalContext, from: &Self) -> Result<()> {
        for (l, src) in from.k_rings.iter().enumerate() {
            if self.k_rings[l].byte_len() < src.byte_len() {
                self.k_rings[l] = Tensor::zeros(ctx, src.shape(), DType::BF16)?;
                self.v_rings[l] = Tensor::zeros(ctx, src.shape(), DType::BF16)?;
                self.layer_ring_slots[l] = src.shape()[0];
            }
        }
        self.rng_counter.set(0);
        crate::engine::cache::blit_tensors(
            ctx,
            from.k_rings
                .iter()
                .zip(&self.k_rings)
                .chain(from.v_rings.iter().zip(&self.v_rings)),
        )
    }
}

/// Pre-allocated per-engine GPU scratch for DFlash2 (zero per-step allocations).
pub struct DFlash2Scratch {
    pub ctx_cap: usize,
    pub mat_cap: usize,
    pub max_verify_rows: usize,
    pub max_batch: usize,
    pub aux_prefill: Tensor,
    pub aux_verify: Tensor,
    pub ctx_hidden: Tensor,
    pub ctx_k: Tensor,
    pub ctx_v: Tensor,
    pub block_ids: Tensor,
    pub x: Tensor,
    pub x_norm: Tensor,
    pub x_conv: Tensor,
    pub conv_delta: Tensor,
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub attn_partial: Tensor,
    pub attn_lane_descs: Tensor,
    pub attn_out: Tensor,
    pub o_out: Tensor,
    pub mlp_gate: Tensor,
    pub mlp_up: Tensor,
    pub mlp_act: Tensor,
    pub mlp_out: Tensor,
    pub h_proj: Tensor,
    pub pred_logits: Tensor,
    /// Optional `(low_rows, special_from)` narrow vocabulary split for models
    /// whose target LM head skips an unused middle vocabulary range.
    pub narrow_range: Option<(usize, usize)>,
    /// F32 `[max_pred, vocab]` initialized to `-inf` for strided GGUF narrow
    /// LM-head projections, leaving excluded ids at `-inf` permanently so
    /// `topk16_f32` returns true full-vocab ids.
    pub pred_logits_narrow: Option<Tensor>,
    pub topk_part_vals: Tensor,
    pub topk_part_ids: Tensor,
    pub cand_vals: Tensor,
    pub cand_ids: Tensor,
}

impl DFlash2Scratch {
    pub fn new(
        ctx: &MetalContext,
        cfg: &DFlash2Config,
        max_verify_rows: usize,
        narrow_range: Option<(usize, usize)>,
    ) -> Result<Self> {
        Self::new_with_prefill_cap(
            ctx,
            cfg,
            cfg.sliding_window,
            max_verify_rows,
            narrow_range,
        )
    }

    pub fn new_with_prefill_cap(
        ctx: &MetalContext,
        cfg: &DFlash2Config,
        max_prefill_rows: usize,
        max_verify_rows: usize,
        narrow_range: Option<(usize, usize)>,
    ) -> Result<Self> {
        Self::new_with_batch(
            ctx,
            cfg,
            max_prefill_rows,
            max_verify_rows,
            1,
            narrow_range,
        )
    }

    pub fn new_with_batch(
        ctx: &MetalContext,
        cfg: &DFlash2Config,
        max_prefill_rows: usize,
        max_verify_rows: usize,
        max_batch: usize,
        narrow_range: Option<(usize, usize)>,
    ) -> Result<Self> {
        let max_batch = max_batch.max(1);
        let h = cfg.hidden_size;
        let k_taps = cfg.target_layer_ids.len();
        let ctx_cap = max_prefill_rows.max(max_verify_rows);
        let mat_cap = ctx_cap.min(MAT_CHUNK_ROWS).max(max_verify_rows);
        let b = cfg.block_size;
        let batch_b = b * max_batch;
        let max_pred = b - 1;
        let q_w = cfg.num_attention_heads * cfg.head_dim;
        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let part_wgs = kd::topk_part_wgs(cfg.valid_vocab_size);
        let top_k = cfg.selector_top_k;
        let bf = DType::BF16;

        Ok(Self {
            ctx_cap,
            mat_cap,
            max_verify_rows,
            max_batch,
            aux_prefill: Tensor::zeros(ctx, &[ctx_cap, k_taps * h], bf)?,
            aux_verify: Tensor::zeros(ctx, &[max_verify_rows, k_taps * h], bf)?,
            ctx_hidden: Tensor::zeros(ctx, &[mat_cap, h], bf)?,
            ctx_k: Tensor::zeros(ctx, &[mat_cap, kv_w], bf)?,
            ctx_v: Tensor::zeros(ctx, &[mat_cap, kv_w], bf)?,
            block_ids: Tensor::zeros(ctx, &[batch_b], DType::U32)?,
            x: Tensor::zeros(ctx, &[batch_b, h], bf)?,
            x_norm: Tensor::zeros(ctx, &[batch_b, h], bf)?,
            x_conv: Tensor::zeros(ctx, &[batch_b, h], bf)?,
            conv_delta: Tensor::zeros(ctx, &[batch_b, cfg.conv_proj_out().max(1)], bf)?,
            q: Tensor::zeros(ctx, &[batch_b, q_w], bf)?,
            k: Tensor::zeros(ctx, &[batch_b, kv_w], bf)?,
            v: Tensor::zeros(ctx, &[batch_b, kv_w], bf)?,
            attn_partial: Tensor::zeros(
                ctx,
                &[
                    batch_b,
                    cfg.num_attention_heads,
                    kd::ATTN_SPLIT_CHUNKS,
                    kd::ATTN_PARTIAL_STRIDE,
                ],
                DType::F32,
            )?,
            attn_lane_descs: Tensor::zeros(
                ctx,
                &[cfg.num_hidden_layers, max_batch, kd::ATTN_LANE_DESC_U32S],
                DType::U32,
            )?,
            attn_out: Tensor::zeros(ctx, &[batch_b, q_w], bf)?,
            o_out: Tensor::zeros(ctx, &[batch_b, h], bf)?,
            mlp_gate: Tensor::zeros(ctx, &[batch_b, cfg.intermediate_size], bf)?,
            mlp_up: Tensor::zeros(ctx, &[batch_b, cfg.intermediate_size], bf)?,
            mlp_act: Tensor::zeros(ctx, &[batch_b, cfg.intermediate_size], bf)?,
            mlp_out: Tensor::zeros(ctx, &[batch_b, h], bf)?,
            h_proj: Tensor::zeros(ctx, &[max_pred, cfg.selector_rank.max(1)], bf)?,
            pred_logits: Tensor::zeros(ctx, &[max_pred, cfg.vocab_size], DType::F32)?,
            narrow_range,
            pred_logits_narrow: narrow_range
                .map(|_| {
                    Tensor::from_f32(
                        ctx,
                        &vec![f32::NEG_INFINITY; max_pred * cfg.vocab_size],
                        &[max_pred, cfg.vocab_size],
                    )
                })
                .transpose()?,
            topk_part_vals: Tensor::zeros(
                ctx,
                &[max_pred, part_wgs * top_k],
                DType::F32,
            )?,
            topk_part_ids: Tensor::zeros(
                ctx,
                &[max_pred, part_wgs * top_k],
                DType::U32,
            )?,
            cand_vals: Tensor::zeros(ctx, &[max_pred, top_k], DType::F32)?,
            cand_ids: Tensor::zeros(ctx, &[max_pred, top_k], DType::U32)?,
        })
    }
}

/// Populates `sc.attn_lane_descs` for all layers of a batched DFlash2 pass in
/// one contiguous write, assigning each active lane a strictly disjoint slice
/// of `sc.attn_partial`.
///
/// Each entry in `lanes` is `(state, pos, rope_delta, row_offset, row_count)`.
/// Returns `(max_rows_per_lane, max_chunks)` across all lanes.
pub(crate) fn write_batched_attn_descs(
    cfg: &DFlash2Config,
    sc: &DFlash2Scratch,
    lanes: &[(&DFlash2State, usize, i64, usize, usize)],
) -> Result<(usize, usize)> {
    let num_lanes = lanes.len();
    let num_layers = cfg.num_hidden_layers;
    ensure!(
        num_lanes <= sc.max_batch,
        "DFlash2 batched attn lanes={num_lanes} exceeds scratch max_batch={}",
        sc.max_batch
    );
    let max_total_rows = sc.max_batch * cfg.block_size;
    let partial_per_row =
        cfg.num_attention_heads * kd::ATTN_SPLIT_CHUNKS * kd::ATTN_PARTIAL_STRIDE;
    let total_descs = num_layers * num_lanes;

    let mut max_rows_per_lane = 0usize;
    let mut max_chunks = 0usize;
    let mut fill = |dst: &mut [kd::DFlash2AttnLaneDesc]| -> Result<()> {
        for l in 0..num_layers {
            for (bi, &(state, pos, rope_delta, row_offset, row_count)) in
                lanes.iter().enumerate()
            {
                let idx = l * num_lanes + bi;
                if row_count == 0 {
                    dst[idx] = kd::DFlash2AttnLaneDesc::inactive();
                    continue;
                }
                ensure!(
                    row_offset + row_count <= max_total_rows,
                    "DFlash2 lane {bi} rows {row_offset}..{} exceed scratch {max_total_rows}",
                    row_offset + row_count
                );
                let chunks = attention_chunks(pos);
                let partial_offset = row_offset * partial_per_row;
                let partial_end = partial_offset
                    + row_count
                        * cfg.num_attention_heads
                        * chunks
                        * kd::ATTN_PARTIAL_STRIDE;
                ensure!(
                    partial_end <= sc.attn_partial.numel(),
                    "DFlash2 lane {bi} partial_end={partial_end} exceeds attn_partial={}",
                    sc.attn_partial.numel()
                );
                let layer_ring = state.layer_ring_slots[l];
                let layer_window = cfg.layer_sliding_window[l]
                    .unwrap_or_else(|| layer_ring.saturating_sub(cfg.block_size));
                dst[idx] = kd::DFlash2AttnLaneDesc::new(
                    &state.k_rings[l],
                    &state.v_rings[l],
                    pos,
                    rope_delta,
                    layer_ring,
                    layer_window,
                    row_offset,
                    row_count,
                    chunks,
                    partial_offset,
                    cfg.num_key_value_heads,
                )?;
                if l == 0 {
                    max_rows_per_lane = max_rows_per_lane.max(row_count);
                    max_chunks = max_chunks.max(chunks);
                }
            }
        }
        Ok(())
    };

    let dst_view =
        sc.attn_lane_descs.view(0, &[total_descs * kd::ATTN_LANE_DESC_U32S])?;
    if total_descs <= 64 {
        let mut stack_buf = [kd::DFlash2AttnLaneDesc::inactive(); 64];
        fill(&mut stack_buf[..total_descs])?;
        dst_view.write_bytes(bytemuck::cast_slice(&stack_buf[..total_descs]))?;
    } else {
        let mut heap_buf = vec![kd::DFlash2AttnLaneDesc::inactive(); total_descs];
        fill(&mut heap_buf)?;
        dst_view.write_bytes(bytemuck::cast_slice(&heap_buf))?;
    }
    Ok((max_rows_per_lane, max_chunks))
}

#[cfg(test)]
#[path = "../tests/unit/dflash2.rs"]
mod tests;
