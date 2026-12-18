//! Load options for optional looped-core weights. Interpretation of layer
//! ranges and the actual execution stay with the graph that consumes them.

use anyhow::{Context as _, Result, bail};
use std::path::PathBuf;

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
}

fn parse_bool_env(v: &str) -> Result<bool> {
    match v.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        other => bail!("invalid boolean {other:?}"),
    }
}
