//! Gemma 4's draft model (`gemma4-assistant` GGUF, "MTP" in the published
//! files) metadata, limits, and discovery helpers. Execution runs through
//! [`crate::graph_ir`].

use std::path::Path;

use anyhow::{Context as _, Result, ensure};

use super::config::Config as TargetConfig;
use crate::gguf::Gguf;

/// The GGUF architecture name.
pub const ARCH: &str = "gemma4-assistant";

/// Drafts a pass proposes at most on narrow-RAM / memory-limited devices (a
/// narrow verify pass takes `GEMV_MAX_ROWS` = 4 rows).
pub const MAX_DRAFTS: usize = crate::kernels::glm53::GEMV_MAX_ROWS - 1;

/// Maximum chained external drafts on full-resident `>= 48 GiB` devices (8
/// rows including the pending token).
pub const MTP_MAX_DRAFTS: usize = 7;

/// Maximum total draft distributions kept for wide verify passes (up to 15
/// `ContextCopy` drafts / 16 rows on full-resident `>= 48 GiB` devices).
pub const WIDE_MAX_DRAFTS: usize = crate::kernels::glm53::GEMV_MAX_ROWS_VERIFY - 1;

/// The draft model beside `target_path`: a `gemma4-assistant` GGUF in the
/// same directory whose output width is the target's hidden size.
pub fn find_beside(
    target_path: &Path,
    hidden: usize,
) -> Result<Option<std::path::PathBuf>> {
    let dir = target_path.parent().unwrap_or(Path::new("."));
    let mut found = Vec::new();
    for entry in
        std::fs::read_dir(dir).with_context(|| format!("listing {}", dir.display()))?
    {
        let path = entry?.path();
        if path == target_path
            || path.extension().and_then(|e| e.to_str()) != Some("gguf")
        {
            continue;
        }
        let Ok(g) = Gguf::open(&path) else { continue };
        if g.architecture().ok() == Some(ARCH)
            && g.u64(&format!("{ARCH}.embedding_length_out")).ok()
                == Some(hidden as u64)
        {
            found.push(path);
        }
    }
    found.sort();
    Ok(found.into_iter().next())
}

/// The draft model's shape from its metadata (`gemma4-assistant.*`),
/// checked against its target's and against what lily's graph runs: the
/// target's head widths and window, whole-head RoPE, values as wide as the
/// keys, no RoPE or attention scaling, a target layer of each attention
/// kind it reads, and query heads the attention kernels group over that
/// layer's K/V heads.
#[derive(Clone, Debug)]
pub struct DraftConfig {
    pub n_layer: usize,
    pub hidden: usize,
    pub ff: usize,
    pub heads: usize,
    /// Per layer: sliding-window attention (else global).
    pub swa: Vec<bool>,
    pub head_dim: usize,
    pub head_dim_swa: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub rope_base_swa: f32,
}

impl DraftConfig {
    pub fn from_metadata(
        meta: &std::collections::BTreeMap<String, crate::gguf::Value>,
        target: &TargetConfig,
    ) -> Result<Self> {
        let arch =
            meta.get("general.architecture").and_then(crate::gguf::Value::as_str);
        ensure!(arch == Some(ARCH), "GGUF architecture {arch:?}, expected {ARCH:?}");
        let m = super::config::Meta { meta, arch: ARCH };
        let n_layer = m.u("block_count", 64)?;
        let hidden = m.u("embedding_length", super::config::MAX_HIDDEN)?;
        let ff = m.u("feed_forward_length", 1 << 16)?;
        let heads = m.u("attention.head_count", 1024)?;
        ensure!(n_layer > 0, "a draft model of no layers");
        ensure!(
            hidden >= 256 && hidden.is_multiple_of(256),
            "draft embedding_length {hidden} (lily takes multiples of 256)"
        );
        // Its down projection's input in 64-value steps, as the target's.
        ensure!(
            ff > 0 && ff.is_multiple_of(64),
            "draft feed_forward_length {ff} (lily takes multiples of 64)"
        );
        ensure!(
            m.u("embedding_length_out", super::config::MAX_HIDDEN)? == target.hidden,
            "draft model for another target"
        );
        ensure!(
            m.u("attention.shared_kv_layers", 64)? == n_layer,
            "the draft model keeps K/V of its own (lily reads the target's)"
        );
        // The draft's heads need not match the target's (E4B's draft model
        // has 4, the target 8); what the kernels need is the group check
        // below, once the layer kinds are known. The draft borrows the
        // target's attention partials (sized for its heads and verify rows,
        // re-checked at dispatch), so at most the target's heads is a
        // conservative bound that keeps one draft row inside them.
        ensure!(
            heads > 0 && heads <= target.n_head,
            "draft heads {heads}, target {}",
            target.n_head
        );
        let swa = m.bools("attention.sliding_window_pattern", n_layer)?;
        let w = |k: &str| m.u(k, 1 << 12);
        let (dh, dh_swa) = (w("attention.key_length")?, w("attention.key_length_swa")?);
        ensure!(
            dh == target.head_dim && dh_swa == target.head_dim_swa,
            "draft head widths {dh}/{dh_swa} differ from the target's"
        );
        ensure!(
            w("attention.value_length")? == dh
                && w("attention.value_length_swa")? == dh_swa,
            "draft key and value widths differ (it reads the target's values)"
        );
        ensure!(
            w("rope.dimension_count")? == dh
                && m.u_or("rope.dimension_count_swa", 1 << 12, dh_swa)? == dh_swa,
            "draft partial RoPE dimension counts (lily rotates whole heads)"
        );
        ensure!(
            m.u("attention.sliding_window", 1 << 20)? == target.window,
            "draft window"
        );
        if let Some(v) = m.get("rope.scaling.type") {
            ensure!(v.as_str() == Some("none"), "{ARCH}.rope.scaling.type {v:?}");
        }
        m.refuse_float("rope.scaling.factor", &[0.0, 1.0])?;
        m.refuse_float("attention.scale", &[0.0, 1.0])?;
        for kind in [true, false] {
            if !swa.contains(&kind) {
                continue;
            }
            let name = if kind { "sliding-window" } else { "global" };
            // A validated target's shared layers read a KV-owning layer of
            // their own kind, so a kind it has has such a layer.
            let tl = target.last_kv_layer(kind).with_context(|| {
                format!("the draft model reads a {name} layer the target lacks")
            })?;
            // The attention kernels take two query heads of a K/V head at a
            // time (`AttnShape::name`).
            let kv = target.n_head_kv[tl];
            ensure!(
                kv > 0 && heads.is_multiple_of(kv) && (heads / kv).is_multiple_of(2),
                "draft heads {heads} over the target's {kv} {name} K/V heads \
                 (lily takes an even number a K/V head)"
            );
        }
        let eps = m.f("attention.layer_norm_rms_epsilon")?;
        let (rope_base, rope_base_swa) =
            (m.f("rope.freq_base")?, m.f("rope.freq_base_swa")?);
        ensure!(eps > 0.0 && eps < 1.0, "draft rms epsilon {eps}");
        ensure!(rope_base > 1.0 && rope_base_swa > 1.0, "draft RoPE bases");
        Ok(Self {
            n_layer,
            hidden,
            ff,
            heads,
            swa,
            head_dim: dh,
            head_dim_swa: dh_swa,
            eps,
            rope_base,
            rope_base_swa,
        })
    }
}

#[cfg(test)]
#[path = "../../tests/unit/gemma4/draft.rs"]
mod tests;
