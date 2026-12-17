//! Adaptive-Looped-Qwen4-35B-A3B sidecar weights, scratch buffers, and
//! `commit_p1` core loop helpers.
//!
//! Shares all frozen base weights across loop passes `p = 0..T` over the core
//! block `[core_start, core_end)` (`L12..L28`) while injecting two tiny
//! pre-folded BF16/F32 modules from `loop_sidecar.safetensors` (~24.9 MiB):
//! - `WorkspaceEntry` at core entry (`L12`) on passes `p >= 1`
//! - `CrossPassMixer` immediately before `L15, L19, L23, L27` on passes `p >= 1`
//!
//! KV and recurrent GDN caches follow `commit_p1`: pass 0 writes the permanent
//! cache/state (snapshotted after pass 0), extra passes run against the
//! pre-core GDN state, and the pass-0 caches/state are restored before the
//! coda (`L28..L39`).
//!
//! In adaptive mode (`adaptive && T == 3`), the 4-stream Hyper-Connection
//! unit-residual syndrome at `L27` decides per token whether to stop after
//! pass 1 (`syn1 <= tau_p1`), pass 2 (`syn2 <= tau_p2`), or run pass 3.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context as _, Result, bail, ensure};
use half::bf16;
use serde::Deserialize;

use super::config::{LayerType, Qwen4ExpConfig};
use super::model::LayerState;
use crate::kernels::attention::{KV_Q8_GROUP, KvFormat};
use crate::kernels::elementwise::copy_words;
use crate::kernels::gdn::{GDN_HEAD_DIM, GDN_STATE_DTYPE};
use crate::kernels::gemm::{gemm_bf16_nt, gemm_bf16_nt_prefill};
use crate::kernels::loop_sidecar::{
    loop_entry_combine, loop_entry_prep, loop_mixer_combine, loop_mixer_norm,
};
use crate::kernels::qsa::INDEXER_D;
use crate::metal::{Buffer, ComputePass, MetalContext};
use crate::safetensors::{Checkpoint, SafetensorsDType};
use crate::tensor::{DType, Tensor};

/// Default adaptive syndrome thresholds calibrated for
/// `rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`.
pub const DEFAULT_TAU_P1: f32 = 2.536153;
pub const DEFAULT_TAU_P2: f32 = 2.607781;

/// RMSNorm epsilon used by `WorkspaceEntry` and `CrossPassMixer`.
pub const LOOP_RMS_EPS: f32 = 1e-6;

/// Maximum rows processed per strip inside `apply_entry` / `apply_mixer` so
/// prefill scratch stays bounded (~20 MiB) even at 1024-token chunks.
pub const LOOP_STRIP_ROWS: usize = 256;

/// Load-time configuration for the looped-core sidecar.
#[derive(Clone, Debug, PartialEq)]
pub struct LoopSidecarOptions {
    /// Path to `loop_sidecar.safetensors` or a directory containing it.
    pub path: PathBuf,
    /// Override total loop passes `T` (`1..=4`, default from JSON or `3`).
    pub num_passes: Option<usize>,
    /// Enable 4-stream HC syndrome adaptive early-exit when `T == 3`
    /// (default: `true`).
    pub adaptive: Option<bool>,
    /// Override pass-1 early-exit threshold `tau_p1`.
    pub tau_p1: Option<f32>,
    /// Override pass-2 early-exit threshold `tau_p2`.
    pub tau_p2: Option<f32>,
}

impl LoopSidecarOptions {
    /// Merges explicit CLI options with `LILY_LOOP_*` environment variables
    /// (CLI flags override env vars even when the sidecar path comes from
    /// `LILY_LOOP_SIDECAR`).
    pub fn from_cli_and_env(
        path: Option<PathBuf>,
        num_passes: Option<usize>,
        adaptive: Option<bool>,
        tau_p1: Option<f32>,
        tau_p2: Option<f32>,
    ) -> Result<Option<Self>> {
        let env = Self::from_env()?;
        let Some(path) = path.or_else(|| env.as_ref().map(|e| e.path.clone())) else {
            return Ok(None);
        };
        Ok(Some(Self {
            path,
            num_passes: num_passes.or_else(|| env.as_ref().and_then(|e| e.num_passes)),
            adaptive: adaptive.or_else(|| env.as_ref().and_then(|e| e.adaptive)),
            tau_p1: tau_p1.or_else(|| env.as_ref().and_then(|e| e.tau_p1)),
            tau_p2: tau_p2.or_else(|| env.as_ref().and_then(|e| e.tau_p2)),
        }))
    }

    /// Reads sidecar options from environment variables when no explicit CLI
    /// path was supplied (`LILY_LOOP_SIDECAR`, `LILY_LOOP_PASSES`,
    /// `LILY_LOOP_ADAPTIVE`, `LILY_LOOP_TAU_P1`, `LILY_LOOP_TAU_P2`).
    pub fn from_env() -> Result<Option<Self>> {
        let Some(raw) = std::env::var_os("LILY_LOOP_SIDECAR") else {
            return Ok(None);
        };
        let s = raw.to_string_lossy();
        let trimmed = s.trim();
        if trimmed.is_empty()
            || matches!(
                trimmed.to_ascii_lowercase().as_str(),
                "0" | "false" | "off" | "none"
            )
        {
            return Ok(None);
        }
        let num_passes = std::env::var("LILY_LOOP_PASSES")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(|v| v.trim().parse::<usize>())
            .transpose()
            .context("parsing LILY_LOOP_PASSES")?;
        let adaptive = std::env::var("LILY_LOOP_ADAPTIVE")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(|v| parse_bool_env(&v))
            .transpose()
            .context("parsing LILY_LOOP_ADAPTIVE")?;
        let tau_p1 = std::env::var("LILY_LOOP_TAU_P1")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(|v| v.trim().parse::<f32>())
            .transpose()
            .context("parsing LILY_LOOP_TAU_P1")?;
        let tau_p2 = std::env::var("LILY_LOOP_TAU_P2")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(|v| v.trim().parse::<f32>())
            .transpose()
            .context("parsing LILY_LOOP_TAU_P2")?;
        Ok(Some(Self {
            path: PathBuf::from(trimmed),
            num_passes,
            adaptive,
            tau_p1,
            tau_p2,
        }))
    }

    /// Peeks the looped core layer range `[core_start, core_end)` from the
    /// sidecar JSON metadata before loading base GGUF weights, returning `None`
    /// when `num_passes <= 1`.
    pub fn peek_core_range(
        &self,
        num_hidden_layers: usize,
    ) -> Result<Option<(usize, usize)>> {
        let (_st_path, json_path) = resolve_sidecar_paths(&self.path)?;
        let cfg = match &json_path {
            Some(jp) => LoopConfig::from_json_path(jp)?,
            None => LoopConfig::default(),
        };
        let num_passes = self.num_passes.unwrap_or(cfg.num_passes);
        if num_passes <= 1 {
            return Ok(None);
        }
        if cfg.core_start >= 2
            && cfg.core_start < cfg.core_end
            && cfg.core_end <= num_hidden_layers
        {
            Ok(Some((cfg.core_start, cfg.core_end)))
        } else {
            Ok(None)
        }
    }
}

fn parse_bool_env(v: &str) -> Result<bool> {
    match v.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        other => bail!("invalid boolean {other:?}"),
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct LoopConfig {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub max_trained_passes: usize,
    pub hc_count: usize,
    pub hidden_size: usize,
    pub entry_rank: usize,
    pub mixer_rank: usize,
    pub lora_rank: usize,
    pub coda_lora_rank: usize,
    pub per_pass_conditioning: bool,
    pub delta_rms_match: bool,
    pub mixer_layers: Vec<usize>,
    pub mixer_source: String,
    pub s_hat_mode: String,
}

impl Default for LoopConfig {
    fn default() -> Self {
        Self {
            core_start: 12,
            core_end: 28,
            num_passes: 3,
            max_trained_passes: 3,
            hc_count: 4,
            hidden_size: 2048,
            entry_rank: 128,
            mixer_rank: 128,
            lora_rank: 0,
            coda_lora_rank: 0,
            per_pass_conditioning: true,
            delta_rms_match: true,
            mixer_layers: vec![15, 19, 23, 27],
            mixer_source: "core_exit".to_owned(),
            s_hat_mode: "rms_match".to_owned(),
        }
    }
}

#[derive(Deserialize)]
struct LoopJsonEnvelope {
    #[serde(rename = "T_max")]
    t_max: Option<usize>,
    loop_config: Option<LoopConfig>,
}

impl LoopConfig {
    fn max_trained_slot(&self) -> usize {
        self.max_trained_passes.saturating_sub(2)
    }

    pub fn s_hat_mul_ref_rms(&self) -> bool {
        self.s_hat_mode == "mul_ref_rms"
    }

    fn from_json_path(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("reading loop config {}", path.display()))?;
        let env: LoopJsonEnvelope = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing loop config {}", path.display()))?;
        if let Some(mut cfg) = env.loop_config {
            if let Some(t_max) = env.t_max
                && cfg.num_passes == 0
            {
                cfg.num_passes = t_max;
            }
            return Ok(cfg);
        }
        serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing flat loop config {}", path.display()))
    }
}

/// Pre-folded per-pass gate vectors for `WorkspaceEntry`.
pub struct EntryPassWeights {
    /// `F32 [hc * h]`: `tanh(g_state_base + g_state_pass[pi] + g_state_rem[ri])`.
    pub gs_tanh: Tensor,
    /// `F32 [hc * h]`: `tanh(gm)` when `delta_rms_match`, else `gm`.
    pub gm_eff: Tensor,
}

/// GPU-resident `WorkspaceEntry` weights.
pub struct WorkspaceEntryWeights {
    /// `F32 [hc * h]`: `1.0 + norm_s.weight`.
    pub norm_s_w: Tensor,
    /// `F32 [hc * h]`: `1.0 + norm_a.weight`.
    pub norm_a_w: Tensor,
    /// `BF16 [entry_rank, 2 * hc * h]`.
    pub entry_a: Tensor,
    /// `BF16 [hc * h, entry_rank]`.
    pub entry_b: Tensor,
    /// One entry per extra pass `0..num_passes - 1`.
    pub passes: Vec<EntryPassWeights>,
}

/// Pre-folded per-pass gate vectors for one `CrossPassMixer`.
pub struct MixerPassWeights {
    /// `F32 [hc * h]`: `tanh(gamma)` when `delta_rms_match`, else `gamma`.
    pub g_eff: Tensor,
    /// `F32 [hc * h]`: `tanh(delta_kappa)` when `delta_rms_match`, else `delta_kappa`.
    pub dk_eff: Tensor,
}

/// GPU-resident `CrossPassMixer` weights for one decoder layer.
pub struct CrossPassMixerWeights {
    /// `F32 [hc * h]`: `1.0 + norm.weight`.
    pub norm_w: Tensor,
    /// `BF16 [mixer_rank, hc * h]`.
    pub mix_a: Tensor,
    /// `BF16 [hc * h, mixer_rank]`.
    pub mix_b: Tensor,
    /// One entry per extra pass `0..num_passes - 1`.
    pub passes: Vec<MixerPassWeights>,
}

/// Atomic counters tracking adaptive decode pass distribution.
#[derive(Default)]
pub struct LoopAdaptiveStats {
    p1: AtomicU64,
    p2: AtomicU64,
    p3: AtomicU64,
}

impl LoopAdaptiveStats {
    pub fn record(&self, passes_used: usize) {
        match passes_used {
            1 => {
                self.p1.fetch_add(1, Ordering::Relaxed);
            }
            2 => {
                self.p2.fetch_add(1, Ordering::Relaxed);
            }
            _ => {
                self.p3.fetch_add(1, Ordering::Relaxed);
            }
        }
        let p1 = self.p1.load(Ordering::Relaxed);
        let p2 = self.p2.load(Ordering::Relaxed);
        let p3 = self.p3.load(Ordering::Relaxed);
        let total = p1 + p2 + p3;
        if total > 0 && total.is_multiple_of(256) {
            let avg = (p1 + 2 * p2 + 3 * p3) as f64 / total as f64;
            eprintln!(
                "qwen4 loop adaptive: {total} decode tokens (p1={:.1}%, p2={:.1}%, p3={:.1}%, avg_T={avg:.2})",
                100.0 * p1 as f64 / total as f64,
                100.0 * p2 as f64 / total as f64,
                100.0 * p3 as f64 / total as f64,
            );
        }
    }

    pub fn counts(&self) -> (u64, u64, u64) {
        (
            self.p1.load(Ordering::Relaxed),
            self.p2.load(Ordering::Relaxed),
            self.p3.load(Ordering::Relaxed),
        )
    }
}

/// All GPU weights and runtime parameters for the looped-core sidecar.
pub struct LoopSidecarWeights {
    pub config: LoopConfig,
    /// Total loop passes `T` (`>= 1`).
    pub num_passes: usize,
    /// Whether 4-stream HC syndrome adaptive early-exit is active (`T == 3`).
    pub adaptive: bool,
    pub tau_p1: f32,
    pub tau_p2: f32,
    pub entry: WorkspaceEntryWeights,
    /// Indexed by trunk `layer_index` (`0..num_hidden_layers`).
    pub mixers: Vec<Option<CrossPassMixerWeights>>,
    /// Core GDN layer indices inside `core_start..core_end`.
    pub core_gdn_layers: Vec<usize>,
    /// Core QSA attention layer indices inside `core_start..core_end`.
    pub core_attn_layers: Vec<usize>,
    /// GPU buffers allocated for these weights (appended to `ModelWeights::buffers`).
    pub buffers: Vec<Buffer>,
    /// Total GPU bytes held by the sidecar weights.
    pub bytes: usize,
    /// Short deterministic identity tag for disk-tier persistence isolation.
    pub identity: String,
    /// Resolved safetensors path (for logging).
    pub path: PathBuf,
    /// Decode pass distribution counters (adaptive mode).
    pub stats: LoopAdaptiveStats,
}

/// Shared strip-chunked scratch views for `apply_entry` / `apply_mixer`.
pub(super) struct LoopWorkBufs<'a> {
    pub cat_buf: &'a Tensor,
    pub base_buf: &'a Tensor,
    pub ref_rms: &'a Tensor,
    pub hidden_buf: &'a Tensor,
    pub delta_buf: &'a Tensor,
}

/// Per-QSA-layer snapshot buffers for `commit_p1` (holds `m_cap` token rows).
pub(super) struct QsaLayerSnap {
    k_vals: Tensor,
    k_scales: Option<Tensor>,
    v_vals: Tensor,
    v_scales: Option<Tensor>,
    idx_keys: Tensor,
    blk_keys: Tensor,
}

impl QsaLayerSnap {
    fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        kv_format: KvFormat,
        m_cap: usize,
    ) -> Result<Self> {
        let kvh = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let ratio = cfg.indexer.compress_ratio;
        let max_blks = m_cap.div_ceil(ratio) + 1;
        let (k_vals, k_scales, v_vals, v_scales) = match kv_format {
            KvFormat::Bf16 => (
                Tensor::zeros(ctx, &[kvh, m_cap, hd], DType::BF16)?,
                None,
                Tensor::zeros(ctx, &[kvh, m_cap, hd], DType::BF16)?,
                None,
            ),
            KvFormat::Q8 => {
                let groups = hd / KV_Q8_GROUP;
                (
                    Tensor::zeros(ctx, &[kvh, m_cap, hd], DType::I8)?,
                    Some(Tensor::zeros(ctx, &[kvh, m_cap, groups], DType::F16)?),
                    Tensor::zeros(ctx, &[kvh, m_cap, hd], DType::I8)?,
                    Some(Tensor::zeros(ctx, &[kvh, m_cap, groups], DType::F16)?),
                )
            }
        };
        Ok(Self {
            k_vals,
            k_scales,
            v_vals,
            v_scales,
            idx_keys: Tensor::zeros(ctx, &[m_cap, INDEXER_D], DType::BF16)?,
            blk_keys: Tensor::zeros(ctx, &[max_blks, INDEXER_D], DType::BF16)?,
        })
    }

    fn view_full(&self) -> Result<Self> {
        Ok(Self {
            k_vals: self.k_vals.view(0, self.k_vals.shape())?,
            k_scales: self
                .k_scales
                .as_ref()
                .map(|t| t.view(0, t.shape()))
                .transpose()?,
            v_vals: self.v_vals.view(0, self.v_vals.shape())?,
            v_scales: self
                .v_scales
                .as_ref()
                .map(|t| t.view(0, t.shape()))
                .transpose()?,
            idx_keys: self.idx_keys.view(0, self.idx_keys.shape())?,
            blk_keys: self.blk_keys.view(0, self.blk_keys.shape())?,
        })
    }
}

/// Decode-side (`m = 1`) scratch for the looped core.
pub(super) struct LoopDecodeScratch {
    pub anchor_h: Tensor,
    pub s_prev: Tensor,
    pub out_h: Tensor,
    pub cat_buf: Tensor,
    pub base_buf: Tensor,
    pub ref_rms: Tensor,
    pub hidden_buf: Tensor,
    pub delta_buf: Tensor,
    pub syn1: Tensor,
    pub syn2: Tensor,
    /// Pre-core `(gdn_state, conv_window)` for each layer in `core_gdn_layers`.
    pub pre_gdn: Vec<(Tensor, Tensor)>,
    /// Pass-0 `(gdn_state, conv_window)` for each layer in `core_gdn_layers`.
    pub p1_gdn: Vec<(Tensor, Tensor)>,
    /// Pass-0 QSA cache row snapshots for each layer in `core_attn_layers`.
    pub p1_qsa: Vec<QsaLayerSnap>,
}

impl LoopDecodeScratch {
    pub fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        sidecar: &LoopSidecarWeights,
        kv_format: KvFormat,
    ) -> Result<Self> {
        let g = cfg.hc_count;
        let w = cfg.hc_width();
        let rank = sidecar.config.entry_rank.max(sidecar.config.mixer_rank);
        let heads = cfg.linear_num_value_heads;
        let conv_c = cfg.gdn_conv_channels();
        let kd = cfg.linear_conv_kernel_dim;
        let alloc_gdn = || -> Result<Vec<(Tensor, Tensor)>> {
            sidecar
                .core_gdn_layers
                .iter()
                .map(|_| {
                    Ok((
                        Tensor::zeros(
                            ctx,
                            &[heads, GDN_HEAD_DIM, GDN_HEAD_DIM],
                            GDN_STATE_DTYPE,
                        )?,
                        Tensor::zeros(ctx, &[conv_c, kd - 1], DType::BF16)?,
                    ))
                })
                .collect()
        };
        let p1_qsa = sidecar
            .core_attn_layers
            .iter()
            .map(|_| QsaLayerSnap::new(ctx, cfg, kv_format, 1))
            .collect::<Result<_>>()?;
        Ok(Self {
            anchor_h: Tensor::zeros(ctx, &[1, w], DType::BF16)?,
            s_prev: Tensor::zeros(ctx, &[1, w], DType::BF16)?,
            out_h: Tensor::zeros(ctx, &[1, w], DType::BF16)?,
            cat_buf: Tensor::zeros(ctx, &[1, 2 * w], DType::BF16)?,
            base_buf: Tensor::zeros(ctx, &[1, w], DType::F32)?,
            ref_rms: Tensor::zeros(ctx, &[1, g], DType::F32)?,
            hidden_buf: Tensor::zeros(ctx, &[1, rank], DType::BF16)?,
            delta_buf: Tensor::zeros(ctx, &[1, w], DType::BF16)?,
            syn1: Tensor::zeros(ctx, &[1], DType::F32)?,
            syn2: Tensor::zeros(ctx, &[1], DType::F32)?,
            pre_gdn: alloc_gdn()?,
            p1_gdn: alloc_gdn()?,
            p1_qsa,
        })
    }

    pub fn work_bufs(&self) -> LoopWorkBufs<'_> {
        LoopWorkBufs {
            cat_buf: &self.cat_buf,
            base_buf: &self.base_buf,
            ref_rms: &self.ref_rms,
            hidden_buf: &self.hidden_buf,
            delta_buf: &self.delta_buf,
        }
    }
}

/// Prefill/verify-side (`m <= prefill_chunk`) scratch for the looped core.
pub(super) struct LoopPrefillScratch {
    pub anchor_h: Tensor,
    pub s_prev: Tensor,
    pub out_h: Tensor,
    pub cat_buf: Tensor,
    pub base_buf: Tensor,
    pub ref_rms: Tensor,
    pub hidden_buf: Tensor,
    pub delta_buf: Tensor,
    pub syn1: Tensor,
    pub syn2: Tensor,
    /// Pre-core `gdn_state` for each layer in `core_gdn_layers` (`conv_windows[conv_slot]`
    /// is read-only during `encode_batch`).
    pub pre_gdn_state: Vec<Tensor>,
    /// Pass-0 `(gdn_state, conv_window_out)` for each layer in `core_gdn_layers`.
    pub p1_gdn: Vec<(Tensor, Tensor)>,
    /// Pass-0 QSA cache chunk snapshots for each layer in `core_attn_layers`.
    pub p1_qsa: Vec<QsaLayerSnap>,
}

impl LoopPrefillScratch {
    pub fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        sidecar: &LoopSidecarWeights,
        kv_format: KvFormat,
        m: usize,
    ) -> Result<Self> {
        let g = cfg.hc_count;
        let w = cfg.hc_width();
        let strip = m.min(LOOP_STRIP_ROWS);
        let rank = sidecar.config.entry_rank.max(sidecar.config.mixer_rank);
        let heads = cfg.linear_num_value_heads;
        let conv_c = cfg.gdn_conv_channels();
        let kd = cfg.linear_conv_kernel_dim;
        let pre_gdn_state = sidecar
            .core_gdn_layers
            .iter()
            .map(|_| {
                Tensor::zeros(
                    ctx,
                    &[heads, GDN_HEAD_DIM, GDN_HEAD_DIM],
                    GDN_STATE_DTYPE,
                )
            })
            .collect::<Result<_>>()?;
        let p1_gdn = sidecar
            .core_gdn_layers
            .iter()
            .map(|_| {
                Ok((
                    Tensor::zeros(
                        ctx,
                        &[heads, GDN_HEAD_DIM, GDN_HEAD_DIM],
                        GDN_STATE_DTYPE,
                    )?,
                    Tensor::zeros(ctx, &[conv_c, kd - 1], DType::BF16)?,
                ))
            })
            .collect::<Result<_>>()?;
        let p1_qsa = sidecar
            .core_attn_layers
            .iter()
            .map(|_| QsaLayerSnap::new(ctx, cfg, kv_format, m))
            .collect::<Result<_>>()?;
        Ok(Self {
            anchor_h: Tensor::zeros(ctx, &[m, w], DType::BF16)?,
            s_prev: Tensor::zeros(ctx, &[m, w], DType::BF16)?,
            out_h: Tensor::zeros(ctx, &[m, w], DType::BF16)?,
            cat_buf: Tensor::zeros(ctx, &[strip, 2 * w], DType::BF16)?,
            base_buf: Tensor::zeros(ctx, &[strip, w], DType::F32)?,
            ref_rms: Tensor::zeros(ctx, &[strip, g], DType::F32)?,
            hidden_buf: Tensor::zeros(ctx, &[strip, rank], DType::BF16)?,
            delta_buf: Tensor::zeros(ctx, &[strip, w], DType::BF16)?,
            syn1: Tensor::zeros(ctx, &[m], DType::F32)?,
            syn2: Tensor::zeros(ctx, &[m], DType::F32)?,
            pre_gdn_state,
            p1_gdn,
            p1_qsa,
        })
    }

    pub fn rows(&self, m: usize) -> Result<Self> {
        let w = self.anchor_h.shape()[1];
        Ok(Self {
            anchor_h: self.anchor_h.view(0, &[m, w])?,
            s_prev: self.s_prev.view(0, &[m, w])?,
            out_h: self.out_h.view(0, &[m, w])?,
            cat_buf: self.cat_buf.view(0, self.cat_buf.shape())?,
            base_buf: self.base_buf.view(0, self.base_buf.shape())?,
            ref_rms: self.ref_rms.view(0, self.ref_rms.shape())?,
            hidden_buf: self.hidden_buf.view(0, self.hidden_buf.shape())?,
            delta_buf: self.delta_buf.view(0, self.delta_buf.shape())?,
            syn1: self.syn1.view(0, &[m])?,
            syn2: self.syn2.view(0, &[m])?,
            pre_gdn_state: self
                .pre_gdn_state
                .iter()
                .map(|t| t.view(0, t.shape()))
                .collect::<Result<_>>()?,
            p1_gdn: self
                .p1_gdn
                .iter()
                .map(|(a, b)| Ok((a.view(0, a.shape())?, b.view(0, b.shape())?)))
                .collect::<Result<_>>()?,
            p1_qsa: self
                .p1_qsa
                .iter()
                .map(QsaLayerSnap::view_full)
                .collect::<Result<_>>()?,
        })
    }

    pub fn work_bufs(&self) -> LoopWorkBufs<'_> {
        LoopWorkBufs {
            cat_buf: &self.cat_buf,
            base_buf: &self.base_buf,
            ref_rms: &self.ref_rms,
            hidden_buf: &self.hidden_buf,
            delta_buf: &self.delta_buf,
        }
    }
}

fn qsa_layer_snap_bytes(
    cfg: &Qwen4ExpConfig,
    kv_format: KvFormat,
    m_cap: usize,
) -> u64 {
    let kvh = cfg.num_key_value_heads as u64;
    let hd = cfg.head_dim as u64;
    let m = m_cap as u64;
    let ratio = cfg.indexer.compress_ratio.max(1);
    let max_blks = (m_cap.div_ceil(ratio) + 1) as u64;
    let kv = match kv_format {
        KvFormat::Bf16 => kvh
            .saturating_mul(m)
            .saturating_mul(hd)
            .saturating_mul(DType::BF16.size() as u64)
            .saturating_mul(2),
        KvFormat::Q8 => {
            let groups = (cfg.head_dim / KV_Q8_GROUP) as u64;
            let vals = kvh
                .saturating_mul(m)
                .saturating_mul(hd)
                .saturating_mul(DType::I8.size() as u64);
            let scales = kvh
                .saturating_mul(m)
                .saturating_mul(groups)
                .saturating_mul(DType::F16.size() as u64);
            vals.saturating_add(scales).saturating_mul(2)
        }
    };
    let idx_keys =
        m.saturating_mul(INDEXER_D as u64).saturating_mul(DType::BF16.size() as u64);
    let blk_keys = max_blks
        .saturating_mul(INDEXER_D as u64)
        .saturating_mul(DType::BF16.size() as u64);
    kv.saturating_add(idx_keys).saturating_add(blk_keys)
}

/// Estimates the GPU memory footprint of [`LoopSidecarWeights`],
/// [`LoopDecodeScratch`], and [`LoopPrefillScratch`] for a looped core
/// `[core_start, core_end)` at `prefill_chunk` tokens and `kv_format`.
///
/// Mirrors the tensor allocations in [`LoopSidecarWeights::load`],
/// [`LoopDecodeScratch::new`], and [`LoopPrefillScratch::new`] so GGUF budget
/// planning reserves sidecar weights and scratch before sizing ANE programs
/// and the expert cache slab.
pub(super) fn loop_sidecar_budget_bytes(
    cfg: &Qwen4ExpConfig,
    loop_core: Option<(usize, usize)>,
    prefill_chunk: usize,
    kv_format: KvFormat,
) -> u64 {
    let Some((core_start, core_end)) = loop_core else {
        return 0;
    };
    if core_start >= core_end || core_end > cfg.num_hidden_layers {
        return 0;
    }

    let loop_cfg = LoopConfig::default();
    let g = cfg.hc_count as u64;
    let w = cfg.hc_width() as u64;
    let entry_rank = loop_cfg.entry_rank as u64;
    let mixer_rank = loop_cfg.mixer_rank as u64;
    let rank = entry_rank.max(mixer_rank);
    let extra_passes = loop_cfg.num_passes.saturating_sub(1) as u64;

    let mut core_gdn = 0u64;
    let mut core_attn = 0u64;
    for &lt in &cfg.layer_types[core_start..core_end] {
        match lt {
            LayerType::LinearAttention => core_gdn += 1,
            LayerType::FullAttention => core_attn += 1,
        }
    }
    let n_mixers = (loop_cfg.mixer_layers.len() as u64).max(core_attn);

    let f32_b = DType::F32.size() as u64;
    let bf16_b = DType::BF16.size() as u64;

    // 1. LoopSidecarWeights: WorkspaceEntry + CrossPassMixers.
    let entry_weights = w
        .saturating_mul(2)
        .saturating_mul(f32_b)
        .saturating_add(
            entry_rank.saturating_mul(w).saturating_mul(3).saturating_mul(bf16_b),
        )
        .saturating_add(
            extra_passes.saturating_mul(2).saturating_mul(w).saturating_mul(f32_b),
        );
    let one_mixer_weights = w
        .saturating_mul(f32_b)
        .saturating_add(
            mixer_rank.saturating_mul(w).saturating_mul(2).saturating_mul(bf16_b),
        )
        .saturating_add(
            extra_passes.saturating_mul(2).saturating_mul(w).saturating_mul(f32_b),
        );
    let weights_bytes =
        entry_weights.saturating_add(one_mixer_weights.saturating_mul(n_mixers));

    // Shared per-layer GDN recurrent state + conv window footprint.
    let gdn_state = (cfg.linear_num_value_heads as u64)
        .saturating_mul(GDN_HEAD_DIM as u64)
        .saturating_mul(GDN_HEAD_DIM as u64)
        .saturating_mul(GDN_STATE_DTYPE.size() as u64);
    let gdn_conv = (cfg.gdn_conv_channels() as u64)
        .saturating_mul(cfg.linear_conv_kernel_dim.saturating_sub(1) as u64)
        .saturating_mul(bf16_b);

    // 2. LoopDecodeScratch (m = 1): work tensors + pre_gdn + p1_gdn + p1_qsa.
    let decode_work = w
        .saturating_mul(6)
        .saturating_mul(bf16_b)
        .saturating_add(w.saturating_mul(f32_b))
        .saturating_add(g.saturating_mul(f32_b))
        .saturating_add(rank.saturating_mul(bf16_b))
        .saturating_add(2 * f32_b);
    let decode_gdn =
        core_gdn.saturating_mul(gdn_state.saturating_add(gdn_conv)).saturating_mul(2);
    let decode_qsa = core_attn.saturating_mul(qsa_layer_snap_bytes(cfg, kv_format, 1));
    let decode_bytes =
        decode_work.saturating_add(decode_gdn).saturating_add(decode_qsa);

    // 3. LoopPrefillScratch (m = prefill_chunk): chunk/strip tensors +
    //    pre_gdn_state + p1_gdn + p1_qsa.
    let m = prefill_chunk as u64;
    let strip = prefill_chunk.min(LOOP_STRIP_ROWS) as u64;
    let prefill_work = m
        .saturating_mul(w)
        .saturating_mul(3)
        .saturating_mul(bf16_b)
        .saturating_add(
            strip.saturating_mul(w).saturating_mul(3).saturating_mul(bf16_b),
        )
        .saturating_add(strip.saturating_mul(w).saturating_mul(f32_b))
        .saturating_add(strip.saturating_mul(g).saturating_mul(f32_b))
        .saturating_add(strip.saturating_mul(rank).saturating_mul(bf16_b))
        .saturating_add(m.saturating_mul(2).saturating_mul(f32_b));
    let prefill_gdn =
        core_gdn.saturating_mul(gdn_state.saturating_mul(2).saturating_add(gdn_conv));
    let prefill_qsa =
        core_attn.saturating_mul(qsa_layer_snap_bytes(cfg, kv_format, prefill_chunk));
    let prefill_bytes =
        prefill_work.saturating_add(prefill_gdn).saturating_add(prefill_qsa);

    weights_bytes.saturating_add(decode_bytes).saturating_add(prefill_bytes)
}

/// Estimates the extra GPU memory footprint of [`LoopPipeScratch`] for
/// 2-microbatch ANE prefill pipelining at `prefill_chunk` tokens and
/// `kv_format`.
#[cfg(target_os = "linux")]
pub(super) fn loop_pipe_budget_bytes(
    cfg: &Qwen4ExpConfig,
    loop_core: Option<(usize, usize)>,
    prefill_chunk: usize,
    kv_format: KvFormat,
) -> u64 {
    let Some((core_start, core_end)) = loop_core else {
        return 0;
    };
    if core_start >= core_end || core_end > cfg.num_hidden_layers {
        return 0;
    }
    let core_attn = cfg.layer_types[core_start..core_end]
        .iter()
        .filter(|&&lt| lt == LayerType::FullAttention)
        .count() as u64;
    let m = prefill_chunk as u64;
    let w = cfg.hc_width() as u64;
    let bf16_b = DType::BF16.size() as u64;
    let f32_b = DType::F32.size() as u64;
    // Conservative: includes adaptive `out_h`, `syn1`, `syn2` alongside
    // `anchor_h`, `s_prev`, and `p1_qsa` snapshots for microbatch B.
    let work = m
        .saturating_mul(w)
        .saturating_mul(3)
        .saturating_mul(bf16_b)
        .saturating_add(m.saturating_mul(2).saturating_mul(f32_b));
    let qsa = core_attn.saturating_mul(qsa_layer_snap_bytes(cfg, kv_format, prefill_chunk));
    work.saturating_add(qsa)
}

/// Minimal microbatch-`B` looped-core prefill scratch for 2-microbatch ANE
/// pipelining: holds only the per-token loop tensors (`anchor_h`, `s_prev`,
/// optional adaptive `out_h`/`syn1`/`syn2`, and `p1_qsa` snapshots for `B`'s
/// `[pos + m_a .. pos + m_a + m_b)` cache range) while sharing strip work
/// buffers and GDN state snapshots with microbatch `A`'s [`LoopPrefillScratch`].
#[cfg(target_os = "linux")]
pub(super) struct LoopPipeScratch {
    pub anchor_h: Tensor,
    pub s_prev: Tensor,
    pub out_h: Option<Tensor>,
    pub syn1: Option<Tensor>,
    pub syn2: Option<Tensor>,
    pub p1_qsa: Vec<QsaLayerSnap>,
}

#[cfg(target_os = "linux")]
impl LoopPipeScratch {
    pub fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        sidecar: &LoopSidecarWeights,
        kv_format: KvFormat,
        m: usize,
    ) -> Result<Self> {
        let w = cfg.hc_width();
        let p1_qsa = sidecar
            .core_attn_layers
            .iter()
            .map(|_| QsaLayerSnap::new(ctx, cfg, kv_format, m))
            .collect::<Result<_>>()?;
        let (out_h, syn1, syn2) = if sidecar.adaptive {
            (
                Some(Tensor::zeros(ctx, &[m, w], DType::BF16)?),
                Some(Tensor::zeros(ctx, &[m], DType::F32)?),
                Some(Tensor::zeros(ctx, &[m], DType::F32)?),
            )
        } else {
            (None, None, None)
        };
        Ok(Self {
            anchor_h: Tensor::zeros(ctx, &[m, w], DType::BF16)?,
            s_prev: Tensor::zeros(ctx, &[m, w], DType::BF16)?,
            out_h,
            syn1,
            syn2,
            p1_qsa,
        })
    }

    pub fn rows(&self, m: usize) -> Result<Self> {
        let w = self.anchor_h.shape()[1];
        Ok(Self {
            anchor_h: self.anchor_h.view(0, &[m, w])?,
            s_prev: self.s_prev.view(0, &[m, w])?,
            out_h: self.out_h.as_ref().map(|t| t.view(0, &[m, w])).transpose()?,
            syn1: self.syn1.as_ref().map(|t| t.view(0, &[m])).transpose()?,
            syn2: self.syn2.as_ref().map(|t| t.view(0, &[m])).transpose()?,
            p1_qsa: self
                .p1_qsa
                .iter()
                .map(QsaLayerSnap::view_full)
                .collect::<Result<_>>()?,
        })
    }
}

fn resolve_sidecar_paths(path: &Path) -> Result<(PathBuf, Option<PathBuf>)> {
    if path.is_file() {
        ensure!(
            path.extension().and_then(|s| s.to_str()) == Some("safetensors"),
            "loop sidecar file must have a .safetensors extension: {}",
            path.display()
        );
        let json = path.with_extension("json");
        return Ok((path.to_path_buf(), json.is_file().then_some(json)));
    }
    if path.is_dir() {
        for cand in ["loop_sidecar.safetensors", "ckpt_final.safetensors"] {
            let p = path.join(cand);
            if p.is_file() {
                let json = p.with_extension("json");
                return Ok((p, json.is_file().then_some(json)));
            }
        }
        let mut sfs: Vec<PathBuf> = std::fs::read_dir(path)
            .with_context(|| format!("reading loop sidecar dir {}", path.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension().and_then(|s| s.to_str()) == Some("safetensors")
            })
            .collect();
        sfs.sort();
        ensure!(
            sfs.len() == 1,
            "expected a single .safetensors file under {}, found {}",
            path.display(),
            sfs.len()
        );
        let p = sfs.pop().context("missing .safetensors file in loop sidecar dir")?;
        let json = p.with_extension("json");
        return Ok((p, json.is_file().then_some(json)));
    }
    bail!("loop sidecar path does not exist: {}", path.display())
}

fn clamp_slot(idx: usize, n_slots: usize, max_trained_slot: usize) -> usize {
    if n_slots == 0 {
        return 0;
    }
    idx.min(n_slots - 1).min(max_trained_slot)
}

fn read_f32_vec(ckpt: &Checkpoint, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let meta = ckpt
        .meta(name)
        .ok_or_else(|| anyhow::anyhow!("missing loop sidecar tensor {name}"))?;
    let shape = meta.shape.clone();
    let raw = ckpt.read(name)?;
    let vals = match meta.dtype {
        SafetensorsDType::F32 => bytemuck::cast_slice::<u8, f32>(&raw).to_vec(),
        SafetensorsDType::BF16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16::from_bits(u16::from_le_bytes(*c)).to_f32())
            .collect(),
        ref other => {
            bail!("loop sidecar tensor {name} has unsupported dtype {other:?}")
        }
    };
    Ok((shape, vals))
}

fn read_bf16_tensor(
    ctx: &MetalContext,
    ckpt: &Checkpoint,
    name: &str,
    expected_shape: &[usize],
) -> Result<Tensor> {
    let meta = ckpt
        .meta(name)
        .ok_or_else(|| anyhow::anyhow!("missing loop sidecar tensor {name}"))?;
    ensure!(
        meta.shape == expected_shape,
        "loop sidecar tensor {name} shape {:?} != expected {expected_shape:?}",
        meta.shape
    );
    let raw = ckpt.read(name)?;
    match meta.dtype {
        SafetensorsDType::BF16 => {
            Tensor::from_bytes(ctx, &raw, expected_shape, DType::BF16)
        }
        SafetensorsDType::F32 => {
            let f32s = bytemuck::cast_slice::<u8, f32>(&raw);
            let mut bf = Vec::with_capacity(f32s.len() * 2);
            for &v in f32s {
                bf.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            }
            Tensor::from_bytes(ctx, &bf, expected_shape, DType::BF16)
        }
        ref other => {
            bail!("loop sidecar tensor {name} has unsupported dtype {other:?}")
        }
    }
}

fn prefold_gate(
    base: &[f32],
    pass_tbl: Option<&(usize, Vec<f32>)>,
    rem_tbl: Option<&(usize, Vec<f32>)>,
    p_idx: usize,
    rem_idx: usize,
    max_trained_slot: usize,
    apply_tanh: bool,
) -> Vec<f32> {
    let w = base.len();
    let mut out = base.to_vec();
    if let (Some((ns, pt)), Some((nr, rt))) = (pass_tbl, rem_tbl) {
        let pi = clamp_slot(p_idx, *ns, max_trained_slot);
        let ri = clamp_slot(rem_idx, *nr, max_trained_slot);
        let p_slice = &pt[pi * w..(pi + 1) * w];
        let r_slice = &rt[ri * w..(ri + 1) * w];
        for i in 0..w {
            out[i] += p_slice[i] + r_slice[i];
        }
    }
    if apply_tanh {
        for v in &mut out {
            *v = v.tanh();
        }
    }
    out
}

fn fnv1a_identity(
    ckpt_path: &Path,
    json_path: Option<&Path>,
    num_passes: usize,
    adaptive: bool,
    tau_p1: f32,
    tau_p2: f32,
) -> Result<String> {
    use std::io::Read as _;
    let mut h = 0xcbf29ce484222325u64;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    let mut file = std::fs::File::open(ckpt_path)
        .with_context(|| format!("opening {}", ckpt_path.display()))?;
    let file_len = file.metadata()?.len();
    mix(&file_len.to_le_bytes());
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .with_context(|| format!("reading {}", ckpt_path.display()))?;
        if n == 0 {
            break;
        }
        mix(&buf[..n]);
    }
    match json_path {
        Some(jp) => {
            mix(&[1u8]);
            let bytes = std::fs::read(jp)
                .with_context(|| format!("reading {}", jp.display()))?;
            mix(&(bytes.len() as u64).to_le_bytes());
            mix(&bytes);
        }
        None => mix(&[0u8]),
    }
    mix(&(num_passes as u64).to_le_bytes());
    mix(&[u8::from(adaptive)]);
    if adaptive {
        let canon = |v: f32| if v == 0.0 { 0.0f32 } else { v };
        mix(&canon(tau_p1).to_bits().to_le_bytes());
        mix(&canon(tau_p2).to_bits().to_le_bytes());
    }
    Ok(format!("{h:016x}-t{num_passes}-{}", if adaptive { "adp" } else { "fix" }))
}

impl LoopSidecarWeights {
    pub fn load(
        ctx: &MetalContext,
        model_cfg: &Qwen4ExpConfig,
        opts: &LoopSidecarOptions,
    ) -> Result<Self> {
        let (st_path, json_path) = resolve_sidecar_paths(&opts.path)?;
        let cfg = match &json_path {
            Some(jp) => LoopConfig::from_json_path(jp)?,
            None => LoopConfig::default(),
        };
        let num_passes = opts.num_passes.unwrap_or(cfg.num_passes);
        ensure!(
            (1..=4).contains(&num_passes),
            "unsupported loop num_passes {num_passes} (expected 1..=4)"
        );
        if opts.adaptive == Some(true) {
            ensure!(
                num_passes == 3,
                "adaptive early-exit requires num_passes == 3 (got {num_passes})"
            );
        }
        let adaptive = opts.adaptive.unwrap_or(num_passes == 3);
        let tau_p1 = opts.tau_p1.unwrap_or(DEFAULT_TAU_P1);
        let tau_p2 = opts.tau_p2.unwrap_or(DEFAULT_TAU_P2);
        ensure!(
            tau_p1.is_finite() && tau_p2.is_finite(),
            "loop adaptive thresholds must be finite (tau_p1={tau_p1}, tau_p2={tau_p2})"
        );
        ensure!(
            (1..=8).contains(&cfg.hc_count) && cfg.hidden_size > 0,
            "loop sidecar dims out of shader bounds (hc={}, h={})",
            cfg.hc_count,
            cfg.hidden_size
        );
        ensure!(
            cfg.hc_count == model_cfg.hc_count
                && cfg.hidden_size == model_cfg.hidden_size,
            "loop sidecar dims (hc={}, h={}) do not match model (hc={}, h={})",
            cfg.hc_count,
            cfg.hidden_size,
            model_cfg.hc_count,
            model_cfg.hidden_size
        );
        ensure!(
            cfg.core_start >= 2
                && cfg.core_start < cfg.core_end
                && cfg.core_end <= model_cfg.num_hidden_layers,
            "loop core [{}..{}) out of range for {} layers (core_start must be >= 2)",
            cfg.core_start,
            cfg.core_end,
            model_cfg.num_hidden_layers
        );
        ensure!(
            cfg.lora_rank == 0 && cfg.coda_lora_rank == 0,
            "loop sidecar LoRA adapters (lora_rank={}, coda_lora_rank={}) are not supported",
            cfg.lora_rank,
            cfg.coda_lora_rank
        );
        ensure!(
            cfg.mixer_source == "core_exit",
            "unsupported loop mixer_source {:?} (only \"core_exit\" is supported)",
            cfg.mixer_source
        );
        ensure!(
            cfg.s_hat_mode == "rms_match" || cfg.s_hat_mode == "mul_ref_rms",
            "unsupported loop s_hat_mode {:?}",
            cfg.s_hat_mode
        );

        let ckpt = Checkpoint::open_file(&st_path)
            .with_context(|| format!("opening loop sidecar {}", st_path.display()))?;
        let has_raw_prefix = ckpt
            .names()
            .any(|k| k.starts_with("core_steps.") || k.starts_with("coda."));

        let w = model_cfg.hc_width();
        let extra_passes = num_passes.saturating_sub(1);
        let max_slot = cfg.max_trained_slot();
        let recording = ctx.record_buffers()?;

        // Norm weight normalization matches upstream `_normalize_vllm_ckpt_tensors`:
        // raw `core_steps.*` checkpoints store 1-centered norm weights (subtract 1, then
        // `one_plus_w = 1 + w = raw`); already-normalized sidecars (`loop_sidecar.safetensors`)
        // pass directly into `GroupedOnePlusRMSNorm::load_weight_` (`one_plus_w = 1 + raw`).
        let load_norm_one_plus = |key: &str| -> Result<Tensor> {
            let (_, mut v) = read_f32_vec(&ckpt, key)?;
            ensure!(v.len() == w, "{key} numel {} != {w}", v.len());
            if !has_raw_prefix {
                for x in &mut v {
                    *x += 1.0;
                }
            }
            Tensor::from_f32(ctx, &v, &[w])
        };

        let load_table = |key: &str| -> Result<Option<(usize, Vec<f32>)>> {
            if !cfg.per_pass_conditioning || ckpt.meta(key).is_none() {
                return Ok(None);
            }
            let (shape, v) = read_f32_vec(&ckpt, key)?;
            ensure!(!shape.is_empty(), "scalar table {key}");
            let slots = shape[0];
            ensure!(
                slots > 0 && v.len() == slots * w,
                "{key} shape {shape:?} does not match [{slots}, {w}]"
            );
            Ok(Some((slots, v)))
        };

        // WorkspaceEntry
        let norm_s_w = load_norm_one_plus("workspace_entry.norm_s.weight")?;
        let norm_a_w = load_norm_one_plus("workspace_entry.norm_a.weight")?;
        let entry_a = read_bf16_tensor(
            ctx,
            &ckpt,
            "workspace_entry.entry_a",
            &[cfg.entry_rank, 2 * w],
        )?;
        let entry_b = read_bf16_tensor(
            ctx,
            &ckpt,
            "workspace_entry.entry_b",
            &[w, cfg.entry_rank],
        )?;
        let (_, gs_base) = read_f32_vec(&ckpt, "workspace_entry.g_state_base")?;
        let (_, gm_base) = read_f32_vec(&ckpt, "workspace_entry.g_mix_base")?;
        ensure!(gs_base.len() == w && gm_base.len() == w, "entry gate shape mismatch");
        let gs_pass = load_table("workspace_entry.g_state_pass")?;
        let gs_rem = load_table("workspace_entry.g_state_rem")?;
        let gm_pass = load_table("workspace_entry.g_mix_pass")?;
        let gm_rem = load_table("workspace_entry.g_mix_rem")?;

        let mut entry_passes = Vec::with_capacity(extra_passes);
        for pass_idx in 0..extra_passes {
            let rem_idx = extra_passes - 1 - pass_idx;
            let gs_vec = prefold_gate(
                &gs_base,
                gs_pass.as_ref(),
                gs_rem.as_ref(),
                pass_idx,
                rem_idx,
                max_slot,
                true,
            );
            let gm_vec = prefold_gate(
                &gm_base,
                gm_pass.as_ref(),
                gm_rem.as_ref(),
                pass_idx,
                rem_idx,
                max_slot,
                cfg.delta_rms_match,
            );
            entry_passes.push(EntryPassWeights {
                gs_tanh: Tensor::from_f32(ctx, &gs_vec, &[w])?,
                gm_eff: Tensor::from_f32(ctx, &gm_vec, &[w])?,
            });
        }
        let entry = WorkspaceEntryWeights {
            norm_s_w,
            norm_a_w,
            entry_a,
            entry_b,
            passes: entry_passes,
        };

        // CrossPassMixers
        let mut mixers: Vec<Option<CrossPassMixerWeights>> =
            (0..model_cfg.num_hidden_layers).map(|_| None).collect();
        let mixer_set: HashSet<usize> = cfg.mixer_layers.iter().copied().collect();
        for &lid in &cfg.mixer_layers {
            ensure!(
                lid >= cfg.core_start && lid < cfg.core_end,
                "mixer layer {lid} outside core [{}..{})",
                cfg.core_start,
                cfg.core_end
            );
            let pfx = if has_raw_prefix {
                format!("core_steps.{}.mixer.", lid - cfg.core_start)
            } else {
                format!("cross_pass_mixers.{lid}.")
            };
            let norm_w = load_norm_one_plus(&format!("{pfx}norm.weight"))?;
            let mix_a = read_bf16_tensor(
                ctx,
                &ckpt,
                &format!("{pfx}mix_a"),
                &[cfg.mixer_rank, w],
            )?;
            let mix_b = read_bf16_tensor(
                ctx,
                &ckpt,
                &format!("{pfx}mix_b"),
                &[w, cfg.mixer_rank],
            )?;
            let (_, g_base) = read_f32_vec(&ckpt, &format!("{pfx}gamma"))?;
            let (_, dk_base) = read_f32_vec(&ckpt, &format!("{pfx}delta_kappa"))?;
            ensure!(
                g_base.len() == w && dk_base.len() == w,
                "mixer {lid} gate mismatch"
            );
            let g_pass = load_table(&format!("{pfx}gamma_pass"))?;
            let g_rem = load_table(&format!("{pfx}gamma_rem"))?;
            let dk_pass = load_table(&format!("{pfx}dkappa_pass"))?;
            let dk_rem = load_table(&format!("{pfx}dkappa_rem"))?;
            let mut passes = Vec::with_capacity(extra_passes);
            for pass_idx in 0..extra_passes {
                let rem_idx = extra_passes - 1 - pass_idx;
                let g_vec = prefold_gate(
                    &g_base,
                    g_pass.as_ref(),
                    g_rem.as_ref(),
                    pass_idx,
                    rem_idx,
                    max_slot,
                    cfg.delta_rms_match,
                );
                let dk_vec = prefold_gate(
                    &dk_base,
                    dk_pass.as_ref(),
                    dk_rem.as_ref(),
                    pass_idx,
                    rem_idx,
                    max_slot,
                    cfg.delta_rms_match,
                );
                passes.push(MixerPassWeights {
                    g_eff: Tensor::from_f32(ctx, &g_vec, &[w])?,
                    dk_eff: Tensor::from_f32(ctx, &dk_vec, &[w])?,
                });
            }
            mixers[lid] = Some(CrossPassMixerWeights { norm_w, mix_a, mix_b, passes });
        }
        ensure!(
            mixer_set.len() == cfg.mixer_layers.len(),
            "duplicate entries in mixer_layers {:?}",
            cfg.mixer_layers
        );

        let mut core_gdn_layers = Vec::new();
        let mut core_attn_layers = Vec::new();
        for lid in cfg.core_start..cfg.core_end {
            match model_cfg.layer_types[lid] {
                LayerType::LinearAttention => core_gdn_layers.push(lid),
                LayerType::FullAttention => core_attn_layers.push(lid),
            }
        }

        let buffers = recording.finish();
        let bytes = buffers.iter().map(|b| b.length()).sum();
        let identity = fnv1a_identity(
            &st_path,
            json_path.as_deref(),
            num_passes,
            adaptive,
            tau_p1,
            tau_p2,
        )?;

        Ok(Self {
            config: cfg,
            num_passes,
            adaptive,
            tau_p1,
            tau_p2,
            entry,
            mixers,
            core_gdn_layers,
            core_attn_layers,
            buffers,
            bytes,
            identity,
            path: st_path,
            stats: LoopAdaptiveStats::default(),
        })
    }

    pub fn has_mixer(&self, layer_index: usize) -> bool {
        self.mixers.get(layer_index).and_then(Option::as_ref).is_some()
    }

    pub fn uses_adaptive_decode(&self) -> bool {
        self.adaptive && self.num_passes == 3
    }

    /// Runs `WorkspaceEntry` for extra pass `pass_idx` (`0..num_passes-1`),
    /// writing the updated 4-stream residual into `dst` (which must not alias
    /// `anchor` or `s_prev`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_entry(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        pass_idx: usize,
        anchor: &Tensor,
        s_prev: &Tensor,
        dst: &Tensor,
        work: &LoopWorkBufs<'_>,
        rows: usize,
        prefill: bool,
    ) -> Result<()> {
        let g = self.config.hc_count;
        let h = self.config.hidden_size;
        let w = g * h;
        let rank = self.config.entry_rank;
        let ep = &self.entry.passes[pass_idx];
        let strip_cap = work.cat_buf.shape()[0];
        let mut r0 = 0usize;
        while r0 < rows {
            let chunk = (rows - r0).min(strip_cap);
            let a_strip = anchor.view(r0 * w, &[chunk, w])?;
            let s_strip = s_prev.view(r0 * w, &[chunk, w])?;
            let dst_strip = dst.view(r0 * w, &[chunk, w])?;
            let cat_strip = work.cat_buf.view(0, &[chunk, 2 * w])?;
            let base_strip = work.base_buf.view(0, &[chunk, w])?;
            let ref_rms_strip = work.ref_rms.view(0, &[chunk, g])?;
            let hid_strip = work.hidden_buf.view(0, &[chunk, rank])?;
            let delta_strip = work.delta_buf.view(0, &[chunk, w])?;

            loop_entry_prep(
                ctx,
                pass,
                &a_strip,
                &s_strip,
                &self.entry.norm_s_w,
                &self.entry.norm_a_w,
                &ep.gs_tanh,
                &cat_strip,
                &base_strip,
                &ref_rms_strip,
                chunk,
                h,
                g,
                LOOP_RMS_EPS,
                self.config.s_hat_mul_ref_rms(),
            )?;
            pass.level_barrier(&[&cat_strip, &base_strip, &ref_rms_strip])?;
            if prefill {
                gemm_bf16_nt_prefill(
                    ctx,
                    pass,
                    &cat_strip,
                    &self.entry.entry_a,
                    &hid_strip,
                )?;
            } else {
                gemm_bf16_nt(ctx, pass, &cat_strip, &self.entry.entry_a, &hid_strip)?;
            }
            pass.level_barrier(&[&hid_strip])?;
            if prefill {
                gemm_bf16_nt_prefill(
                    ctx,
                    pass,
                    &hid_strip,
                    &self.entry.entry_b,
                    &delta_strip,
                )?;
            } else {
                gemm_bf16_nt(ctx, pass, &hid_strip, &self.entry.entry_b, &delta_strip)?;
            }
            pass.level_barrier(&[&delta_strip])?;
            loop_entry_combine(
                ctx,
                pass,
                &base_strip,
                &delta_strip,
                &ref_rms_strip,
                &ep.gm_eff,
                &dst_strip,
                chunk,
                h,
                g,
                LOOP_RMS_EPS,
                self.config.delta_rms_match,
            )?;
            pass.level_barrier(&[
                &dst_strip,
                &cat_strip,
                &base_strip,
                &ref_rms_strip,
                &hid_strip,
                &delta_strip,
            ])?;
            r0 += chunk;
        }
        Ok(())
    }

    /// Runs `CrossPassMixer` in-place on `x` if `layer_index` has a mixer.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_mixer(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        pass_idx: usize,
        layer_index: usize,
        x: &Tensor,
        m_prev: &Tensor,
        work: &LoopWorkBufs<'_>,
        rows: usize,
        prefill: bool,
    ) -> Result<()> {
        let Some(mixer) = self.mixers.get(layer_index).and_then(Option::as_ref) else {
            return Ok(());
        };
        let g = self.config.hc_count;
        let h = self.config.hidden_size;
        let w = g * h;
        let rank = self.config.mixer_rank;
        let mp = &mixer.passes[pass_idx];
        let strip_cap = work.cat_buf.shape()[0];
        let mut r0 = 0usize;
        while r0 < rows {
            let chunk = (rows - r0).min(strip_cap);
            let x_strip = x.view(r0 * w, &[chunk, w])?;
            let m_strip = m_prev.view(r0 * w, &[chunk, w])?;
            let u_strip = work.cat_buf.view(0, &[chunk, w])?;
            let hid_strip = work.hidden_buf.view(0, &[chunk, rank])?;
            let delta_strip = work.delta_buf.view(0, &[chunk, w])?;

            loop_mixer_norm(
                ctx,
                pass,
                &m_strip,
                &mixer.norm_w,
                &u_strip,
                chunk,
                h,
                g,
                LOOP_RMS_EPS,
            )?;
            pass.level_barrier(&[&u_strip])?;
            if prefill {
                gemm_bf16_nt_prefill(ctx, pass, &u_strip, &mixer.mix_a, &hid_strip)?;
            } else {
                gemm_bf16_nt(ctx, pass, &u_strip, &mixer.mix_a, &hid_strip)?;
            }
            pass.level_barrier(&[&hid_strip])?;
            if prefill {
                gemm_bf16_nt_prefill(
                    ctx,
                    pass,
                    &hid_strip,
                    &mixer.mix_b,
                    &delta_strip,
                )?;
            } else {
                gemm_bf16_nt(ctx, pass, &hid_strip, &mixer.mix_b, &delta_strip)?;
            }
            pass.level_barrier(&[&delta_strip])?;
            loop_mixer_combine(
                ctx,
                pass,
                &x_strip,
                &delta_strip,
                &mp.dk_eff,
                &mp.g_eff,
                chunk,
                h,
                g,
                LOOP_RMS_EPS,
                self.config.delta_rms_match,
            )?;
            pass.level_barrier(&[&x_strip, &u_strip, &hid_strip, &delta_strip])?;
            r0 += chunk;
        }
        Ok(())
    }

    // --- commit_p1 state snapshot / restore ---------------------------------

    /// Barriers all core GDN (and optionally QSA attention) cache/state buffers
    /// before snapshot or restore copies so concurrent encoders never race on
    /// per-layer state written during the preceding core pass.
    pub(super) fn barrier_core_state(
        &self,
        pass: &ComputePass<'_>,
        layers: &[LayerState],
        conv_slot: usize,
        include_qsa: bool,
    ) -> Result<()> {
        let cap = self.core_gdn_layers.len() * 2
            + if include_qsa { self.core_attn_layers.len() * 6 } else { 0 };
        let mut barriers: Vec<&Tensor> = Vec::with_capacity(cap);
        for &lid in &self.core_gdn_layers {
            let LayerState::Gdn { state, conv_windows } = &layers[lid] else {
                bail!("expected GDN state at core layer {lid}");
            };
            barriers.push(state);
            barriers.push(&conv_windows[conv_slot]);
        }
        if include_qsa {
            for &lid in &self.core_attn_layers {
                push_qsa_layer_barriers(&mut barriers, &layers[lid])?;
            }
        }
        pass.level_barrier(&barriers)
    }

    pub(super) fn snapshot_pre_decode(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layers: &[LayerState],
        conv_slot: usize,
        ds: &LoopDecodeScratch,
    ) -> Result<()> {
        let mut barriers: Vec<&Tensor> = Vec::with_capacity(ds.pre_gdn.len() * 4);
        for (&lid, (snap_s, snap_c)) in self.core_gdn_layers.iter().zip(&ds.pre_gdn) {
            let LayerState::Gdn { state, conv_windows } = &layers[lid] else {
                bail!("expected GDN state at core layer {lid}");
            };
            copy_words(ctx, pass, state, snap_s)?;
            copy_words(ctx, pass, &conv_windows[conv_slot], snap_c)?;
            barriers.push(snap_s);
            barriers.push(snap_c);
            barriers.push(state);
            barriers.push(&conv_windows[conv_slot]);
        }
        pass.level_barrier(&barriers)
    }

    pub(super) fn restore_pre_decode(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layers: &[LayerState],
        conv_slot: usize,
        ds: &LoopDecodeScratch,
    ) -> Result<()> {
        let mut barriers: Vec<&Tensor> = Vec::with_capacity(ds.pre_gdn.len() * 4);
        for (&lid, (snap_s, snap_c)) in self.core_gdn_layers.iter().zip(&ds.pre_gdn) {
            let LayerState::Gdn { state, conv_windows } = &layers[lid] else {
                bail!("expected GDN state at core layer {lid}");
            };
            copy_words(ctx, pass, snap_s, state)?;
            copy_words(ctx, pass, snap_c, &conv_windows[conv_slot])?;
            barriers.push(state);
            barriers.push(&conv_windows[conv_slot]);
            barriers.push(snap_s);
            barriers.push(snap_c);
        }
        pass.level_barrier(&barriers)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn snapshot_p1_decode(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layers: &[LayerState],
        conv_slot: usize,
        pos: usize,
        ratio: usize,
        ds: &LoopDecodeScratch,
    ) -> Result<()> {
        let mut barriers: Vec<&Tensor> =
            Vec::with_capacity(ds.p1_gdn.len() * 4 + ds.p1_qsa.len() * 12);
        for (&lid, (snap_s, snap_c)) in self.core_gdn_layers.iter().zip(&ds.p1_gdn) {
            let LayerState::Gdn { state, conv_windows } = &layers[lid] else {
                bail!("expected GDN state at core layer {lid}");
            };
            copy_words(ctx, pass, state, snap_s)?;
            copy_words(ctx, pass, &conv_windows[conv_slot], snap_c)?;
            barriers.push(snap_s);
            barriers.push(snap_c);
            barriers.push(state);
            barriers.push(&conv_windows[conv_slot]);
        }
        for (&lid, snap) in self.core_attn_layers.iter().zip(&ds.p1_qsa) {
            copy_qsa_layer(ctx, pass, &layers[lid], snap, pos, 1, ratio, true)?;
            push_qsa_snap_barriers(&mut barriers, snap);
            push_qsa_layer_barriers(&mut barriers, &layers[lid])?;
        }
        pass.level_barrier(&barriers)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn restore_p1_decode(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layers: &[LayerState],
        conv_slot: usize,
        pos: usize,
        ratio: usize,
        ds: &LoopDecodeScratch,
    ) -> Result<()> {
        let mut barriers: Vec<&Tensor> =
            Vec::with_capacity(ds.p1_gdn.len() * 4 + ds.p1_qsa.len() * 12);
        for (&lid, (snap_s, snap_c)) in self.core_gdn_layers.iter().zip(&ds.p1_gdn) {
            let LayerState::Gdn { state, conv_windows } = &layers[lid] else {
                bail!("expected GDN state at core layer {lid}");
            };
            copy_words(ctx, pass, snap_s, state)?;
            copy_words(ctx, pass, snap_c, &conv_windows[conv_slot])?;
            barriers.push(state);
            barriers.push(&conv_windows[conv_slot]);
            barriers.push(snap_s);
            barriers.push(snap_c);
        }
        for (&lid, snap) in self.core_attn_layers.iter().zip(&ds.p1_qsa) {
            copy_qsa_layer(ctx, pass, &layers[lid], snap, pos, 1, ratio, false)?;
            push_qsa_layer_barriers(&mut barriers, &layers[lid])?;
            push_qsa_snap_barriers(&mut barriers, snap);
        }
        pass.level_barrier(&barriers)
    }

    pub(super) fn snapshot_pre_prefill(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layers: &[LayerState],
        ps: &LoopPrefillScratch,
    ) -> Result<()> {
        let mut barriers: Vec<&Tensor> = Vec::with_capacity(ps.pre_gdn_state.len() * 2);
        for (&lid, snap_s) in self.core_gdn_layers.iter().zip(&ps.pre_gdn_state) {
            let LayerState::Gdn { state, .. } = &layers[lid] else {
                bail!("expected GDN state at core layer {lid}");
            };
            copy_words(ctx, pass, state, snap_s)?;
            barriers.push(snap_s);
            barriers.push(state);
        }
        pass.level_barrier(&barriers)
    }

    pub(super) fn restore_pre_prefill(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layers: &[LayerState],
        ps: &LoopPrefillScratch,
    ) -> Result<()> {
        let mut barriers: Vec<&Tensor> = Vec::with_capacity(ps.pre_gdn_state.len() * 2);
        for (&lid, snap_s) in self.core_gdn_layers.iter().zip(&ps.pre_gdn_state) {
            let LayerState::Gdn { state, .. } = &layers[lid] else {
                bail!("expected GDN state at core layer {lid}");
            };
            copy_words(ctx, pass, snap_s, state)?;
            barriers.push(state);
            barriers.push(snap_s);
        }
        pass.level_barrier(&barriers)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn snapshot_p1_prefill(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layers: &[LayerState],
        conv_slot: usize,
        pos: usize,
        m: usize,
        ratio: usize,
        ps: &LoopPrefillScratch,
    ) -> Result<()> {
        // In `encode_batch`, `gdn_batched_core` writes the updated conv window
        // to `conv_windows[1 - conv_slot]` (and `prefill_chunks` flips `conv_slot`
        // after the pass completes).
        let out_slot = 1 - conv_slot;
        let mut barriers: Vec<&Tensor> =
            Vec::with_capacity(ps.p1_gdn.len() * 4 + ps.p1_qsa.len() * 12);
        for (&lid, (snap_s, snap_c)) in self.core_gdn_layers.iter().zip(&ps.p1_gdn) {
            let LayerState::Gdn { state, conv_windows } = &layers[lid] else {
                bail!("expected GDN state at core layer {lid}");
            };
            copy_words(ctx, pass, state, snap_s)?;
            copy_words(ctx, pass, &conv_windows[out_slot], snap_c)?;
            barriers.push(snap_s);
            barriers.push(snap_c);
            barriers.push(state);
            barriers.push(&conv_windows[out_slot]);
        }
        for (&lid, snap) in self.core_attn_layers.iter().zip(&ps.p1_qsa) {
            copy_qsa_layer(ctx, pass, &layers[lid], snap, pos, m, ratio, true)?;
            push_qsa_snap_barriers(&mut barriers, snap);
            push_qsa_layer_barriers(&mut barriers, &layers[lid])?;
        }
        pass.level_barrier(&barriers)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn restore_p1_prefill(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layers: &[LayerState],
        conv_slot: usize,
        pos: usize,
        m: usize,
        ratio: usize,
        ps: &LoopPrefillScratch,
    ) -> Result<()> {
        let out_slot = 1 - conv_slot;
        let mut barriers: Vec<&Tensor> =
            Vec::with_capacity(ps.p1_gdn.len() * 4 + ps.p1_qsa.len() * 12);
        for (&lid, (snap_s, snap_c)) in self.core_gdn_layers.iter().zip(&ps.p1_gdn) {
            let LayerState::Gdn { state, conv_windows } = &layers[lid] else {
                bail!("expected GDN state at core layer {lid}");
            };
            copy_words(ctx, pass, snap_s, state)?;
            copy_words(ctx, pass, snap_c, &conv_windows[out_slot])?;
            barriers.push(state);
            barriers.push(&conv_windows[out_slot]);
            barriers.push(snap_s);
            barriers.push(snap_c);
        }
        for (&lid, snap) in self.core_attn_layers.iter().zip(&ps.p1_qsa) {
            copy_qsa_layer(ctx, pass, &layers[lid], snap, pos, m, ratio, false)?;
            push_qsa_layer_barriers(&mut barriers, &layers[lid])?;
            push_qsa_snap_barriers(&mut barriers, snap);
        }
        pass.level_barrier(&barriers)
    }

    /// Snapshots only the core QSA attention caches for `[pos .. pos + m)` into
    /// microbatch `B`'s [`LoopPipeScratch`] after pass 0 (GDN state and
    /// `conv_windows[1 - conv_slot]` are already snapshotted once by
    /// [`Self::snapshot_p1_prefill`]).
    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn snapshot_p1_qsa_prefill(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layers: &[LayerState],
        pos: usize,
        m: usize,
        ratio: usize,
        pipe: &LoopPipeScratch,
    ) -> Result<()> {
        let mut barriers: Vec<&Tensor> = Vec::with_capacity(pipe.p1_qsa.len() * 12);
        for (&lid, snap) in self.core_attn_layers.iter().zip(&pipe.p1_qsa) {
            copy_qsa_layer(ctx, pass, &layers[lid], snap, pos, m, ratio, true)?;
            push_qsa_snap_barriers(&mut barriers, snap);
            push_qsa_layer_barriers(&mut barriers, &layers[lid])?;
        }
        if !barriers.is_empty() {
            pass.level_barrier(&barriers)?;
        }
        Ok(())
    }

    /// Restores only the core QSA attention caches for `[pos .. pos + m)` from
    /// microbatch `B`'s [`LoopPipeScratch`] after the extra core passes.
    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn restore_p1_qsa_prefill(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layers: &[LayerState],
        pos: usize,
        m: usize,
        ratio: usize,
        pipe: &LoopPipeScratch,
    ) -> Result<()> {
        let mut barriers: Vec<&Tensor> = Vec::with_capacity(pipe.p1_qsa.len() * 12);
        for (&lid, snap) in self.core_attn_layers.iter().zip(&pipe.p1_qsa) {
            copy_qsa_layer(ctx, pass, &layers[lid], snap, pos, m, ratio, false)?;
            push_qsa_layer_barriers(&mut barriers, &layers[lid])?;
            push_qsa_snap_barriers(&mut barriers, snap);
        }
        if !barriers.is_empty() {
            pass.level_barrier(&barriers)?;
        }
        Ok(())
    }
}

fn push_qsa_snap_barriers<'a>(barriers: &mut Vec<&'a Tensor>, snap: &'a QsaLayerSnap) {
    barriers.push(&snap.k_vals);
    if let Some(s) = &snap.k_scales {
        barriers.push(s);
    }
    barriers.push(&snap.v_vals);
    if let Some(s) = &snap.v_scales {
        barriers.push(s);
    }
    barriers.push(&snap.idx_keys);
    barriers.push(&snap.blk_keys);
}

fn push_qsa_layer_barriers<'a>(
    barriers: &mut Vec<&'a Tensor>,
    lstate: &'a LayerState,
) -> Result<()> {
    let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } = lstate else {
        bail!("expected Attn state at core layer");
    };
    barriers.push(&k_cache.values);
    if let Some(s) = &k_cache.scales {
        barriers.push(s);
    }
    barriers.push(&v_cache.values);
    if let Some(s) = &v_cache.scales {
        barriers.push(s);
    }
    barriers.push(idx_keys);
    barriers.push(blk_keys);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn copy_qsa_layer(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    lstate: &LayerState,
    snap: &QsaLayerSnap,
    pos: usize,
    m: usize,
    ratio: usize,
    to_snap: bool,
) -> Result<()> {
    let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } = lstate else {
        bail!("expected Attn state for QSA loop snapshot");
    };
    let (kvh, cap, hd) = (
        k_cache.values.shape()[0],
        k_cache.values.shape()[1],
        k_cache.values.shape()[2],
    );
    let m_cap = snap.k_vals.shape()[1];
    ensure!(m <= m_cap, "QSA snap rows {m} exceed capacity {m_cap}");
    ensure!(
        pos + m <= cap,
        "QSA snap range [{pos}..{}) exceeds cache cap {cap}",
        pos + m
    );
    let copy_dir = |cache_v: &Tensor, snap_v: &Tensor| -> Result<()> {
        if to_snap {
            copy_words(ctx, pass, cache_v, snap_v)
        } else {
            copy_words(ctx, pass, snap_v, cache_v)
        }
    };
    for kh in 0..kvh {
        let c_off = (kh * cap + pos) * hd;
        let s_off = (kh * m_cap) * hd;
        copy_dir(
            &k_cache.values.view(c_off, &[m, hd])?,
            &snap.k_vals.view(s_off, &[m, hd])?,
        )?;
        copy_dir(
            &v_cache.values.view(c_off, &[m, hd])?,
            &snap.v_vals.view(s_off, &[m, hd])?,
        )?;
        if let (Some(ks), Some(sks)) = (&k_cache.scales, &snap.k_scales) {
            let g = hd / KV_Q8_GROUP;
            let cs_off = (kh * cap + pos) * g;
            let ss_off = (kh * m_cap) * g;
            copy_dir(&ks.view(cs_off, &[m, g])?, &sks.view(ss_off, &[m, g])?)?;
        }
        if let (Some(vs), Some(svs)) = (&v_cache.scales, &snap.v_scales) {
            let g = hd / KV_Q8_GROUP;
            let cs_off = (kh * cap + pos) * g;
            let ss_off = (kh * m_cap) * g;
            copy_dir(&vs.view(cs_off, &[m, g])?, &svs.view(ss_off, &[m, g])?)?;
        }
    }
    copy_dir(
        &idx_keys.view(pos * INDEXER_D, &[m, INDEXER_D])?,
        &snap.idx_keys.view(0, &[m, INDEXER_D])?,
    )?;
    let first_blk = pos / ratio;
    let complete = (pos + m) / ratio;
    let n_blk = complete.saturating_sub(first_blk);
    if n_blk > 0 {
        ensure!(
            n_blk <= snap.blk_keys.shape()[0],
            "QSA snap blocks {n_blk} exceed capacity {}",
            snap.blk_keys.shape()[0]
        );
        copy_dir(
            &blk_keys.view(first_blk * INDEXER_D, &[n_blk, INDEXER_D])?,
            &snap.blk_keys.view(0, &[n_blk, INDEXER_D])?,
        )?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../tests/unit/qwen4exp/loop_sidecar.rs"]
mod tests;
