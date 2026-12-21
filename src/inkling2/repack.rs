//! Lossless F32 to BF16 repack of Inkling 2's loop controllers at load time.
//!
//! Unsloth's GGUFs store the rank-64 cross-pass loop controllers
//! (`loop_*_ctrl_{down,gain,forget}` or `loop_{attn,k,v,mlp}_*`) as F32,
//! although every value in them is a BF16 value widened to F32: the low 16
//! bits of each word are zero. That is 12 tensors totaling 9 MiB per looped
//! layer (four 1.125 MiB `down` and eight 0.5625 MiB `gain`/`forget`),
//! 108 MiB pinned for the 12 looped layers, and each token reads them on the
//! second and third pass. Repacking them to BF16 halves both, and halves the
//! RAM the mapping pins on a 16 GB machine.
//!
//! The repack keeps every value. The results stay bit for bit those of the F32
//! checkpoint because the BF16 weights only replace the F32 ones where a
//! kernel sums in the same order:
//!
//! - runs of up to 8 rows use the BF16 controller kernels with
//!   [`CtrlOrder::F32`](crate::kernels::inkling2::CtrlOrder), which sum
//!   four weights per lane and step like the F32 kernels;
//! - longer runs widen the BF16 weights back to F32 in scratch first, so
//!   prompt processing keeps its F32 GEMMs and their rounding. The BF16
//!   GEMMs would round the activations as well, which is not lossless.
//!
//! A layer is repacked whole or not at all, so the controller kernels that
//! require one weight type per layer still take the fused route. Other F32
//! tensors stay as they are:
//!
//! - the MoE router (`ffn_gate_inp`) goes through the shared GEMV, whose BF16
//!   kernel sums in another order; a last-bit change there can flip one of
//!   the eight experts chosen;
//! - `attn_rel_bias` is 64 KiB per layer, and its fused relative-bias kernels
//!   take F32 only.
//!
//! GPUs with matrix units are left out: their F32 controller routes
//! (`ctrl_full3_norm`, `gemm_bx`) have no BF16 twin that sums in the same
//! order. `LILY_INKLING2_REPACK_BF16=0` keeps the F32 tensors, for an A/B on
//! one binary.

use std::collections::{HashMap, HashSet};

use anyhow::{Result, ensure};

use super::config::{Config, LoopLayout};
use crate::gguf::{GgmlType, Gguf, TensorInfo};
use crate::kernels::glm53::QWeight;
use crate::metal::{Buffer, MetalContext};
use crate::tensor::{DType, Tensor};

/// Environment variable that turns the repack off (`0`, `off`, `false`, `no`).
pub(crate) const ENV: &str = "LILY_INKLING2_REPACK_BF16";

/// Whether a value of [`ENV`] leaves the repack on. Unset means on.
pub(crate) fn enabled_by(value: Option<&str>) -> bool {
    !value.map(str::trim).is_some_and(|v| {
        ["0", "off", "false", "no"].iter().any(|off| v.eq_ignore_ascii_case(off))
    })
}

/// Whether the environment leaves the repack on.
pub(crate) fn env_enabled() -> bool {
    enabled_by(std::env::var(ENV).ok().as_deref())
}

/// The tensor names of the four controllers (`q`, `k`, `v`, `ffn`) of a
/// looped layer as `(down, gain, forget)`, or `None` without a loop.
pub(super) fn ctrl_names(
    layout: LoopLayout,
) -> Option<[(&'static str, &'static str, &'static str); 4]> {
    match layout {
        LoopLayout::Mainline => Some([
            (
                "loop_q_ctrl_down.weight",
                "loop_q_ctrl_gain.weight",
                "loop_q_ctrl_forget.weight",
            ),
            (
                "loop_k_ctrl_down.weight",
                "loop_k_ctrl_gain.weight",
                "loop_k_ctrl_forget.weight",
            ),
            (
                "loop_v_ctrl_down.weight",
                "loop_v_ctrl_gain.weight",
                "loop_v_ctrl_forget.weight",
            ),
            (
                "loop_ffn_ctrl_down.weight",
                "loop_ffn_ctrl_gain.weight",
                "loop_ffn_ctrl_forget.weight",
            ),
        ]),
        LoopLayout::Unsloth => Some([
            (
                "loop_attn_down.weight",
                "loop_attn_gain.weight",
                "loop_attn_forget.weight",
            ),
            ("loop_k_down.weight", "loop_k_gain.weight", "loop_k_forget.weight"),
            ("loop_v_down.weight", "loop_v_gain.weight", "loop_v_forget.weight"),
            ("loop_mlp_down.weight", "loop_mlp_gain.weight", "loop_mlp_forget.weight"),
        ]),
        LoopLayout::None => None,
    }
}

/// The BF16 words of little-endian F32 words if every value survives the
/// conversion, that is if the low 16 bits of every word are zero. Any other
/// word, including a NaN payload in the low bits, keeps the tensor in F32.
pub(crate) fn f32_to_bf16_lossless(raw: &[u8]) -> Option<Vec<u8>> {
    if !raw.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Vec::with_capacity(raw.len() / 2);
    for word in raw.chunks_exact(4) {
        if word[0] != 0 || word[1] != 0 {
            return None;
        }
        out.extend_from_slice(&word[2..]);
    }
    Some(out)
}

/// BF16 copies of the loop controllers that passed the lossless check, by
/// tensor name, uploaded before the GGUF is mapped so that their F32 ranges
/// stay out of the mapping.
#[derive(Default)]
pub(super) struct CtrlRepack {
    weights: HashMap<String, QWeight>,
    /// One per repacked layer, for the weight buffers the server pins.
    buffers: Vec<Buffer>,
    names: HashSet<String>,
    layers: HashSet<usize>,
    /// Looped layers left in F32 because a value is not exactly BF16.
    kept_layers: usize,
    saved_bytes: u64,
}

impl CtrlRepack {
    /// Read the controllers of every looped layer from `g` and upload the
    /// layers whose twelve tensors are F32 and exactly BF16, one buffer per
    /// layer.
    pub(super) fn build(ctx: &MetalContext, g: &Gguf, cfg: &Config) -> Result<Self> {
        let mut out = Self::default();
        let Some(names) = ctrl_names(cfg.loop_layout) else {
            return Ok(out);
        };
        if cfg.loop_count <= 1 {
            return Ok(out);
        }
        for i in cfg.loop_start..cfg.loop_end {
            let infos = names
                .iter()
                .flat_map(|&(d, gn, fg)| [d, gn, fg])
                .map(|s| g.require(&format!("blk.{i}.{s}")))
                .collect::<Result<Vec<&TensorInfo>>>()?;
            // BF16 checkpoints need nothing. Rows of a multiple of eight
            // values keep every BF16 view 16-byte aligned in the shared buffer.
            if !infos
                .iter()
                .all(|t| t.ty == GgmlType::F32 && t.row_len().is_multiple_of(8))
            {
                continue;
            }
            let mut packed = Vec::new();
            let mut spans = Vec::with_capacity(infos.len());
            for t in &infos {
                let raw = g.read_bytes(t.offset, usize::try_from(t.bytes)?)?;
                let Some(words) = f32_to_bf16_lossless(&raw) else {
                    break;
                };
                spans.push((packed.len() / 2, *t));
                packed.extend_from_slice(&words);
            }
            if spans.len() < infos.len() {
                out.kept_layers += 1;
                continue;
            }
            let all =
                Tensor::from_bytes(ctx, &packed, &[packed.len() / 2], DType::BF16)?;
            for (at, t) in spans {
                let view = all.view(at, &[t.rows(), t.row_len()])?;
                let w = QWeight::new(view, GgmlType::Bf16, t.row_len(), t.rows())?;
                ensure!(
                    w.t.binding().1.is_multiple_of(16),
                    "repacked {} is not 16-byte aligned",
                    t.name
                );
                out.saved_bytes += t.bytes / 2;
                out.names.insert(t.name.clone());
                out.weights.insert(t.name.clone(), w);
            }
            out.buffers.push(all.shared_buffer());
            out.layers.insert(i);
        }
        Ok(out)
    }

    /// Whether `name` was repacked, so its F32 range need not be mapped.
    pub(super) fn contains(&self, name: &str) -> bool {
        self.names.contains(name)
    }

    /// Whether every controller of physical layer `i` was repacked.
    pub(super) fn layer(&self, i: usize) -> bool {
        self.layers.contains(&i)
    }

    /// The buffers of the repacked layers.
    pub(super) fn take_buffers(&mut self) -> Vec<Buffer> {
        std::mem::take(&mut self.buffers)
    }

    /// The repacked weight `name`, if any.
    pub(super) fn take(&mut self, name: &str) -> Option<QWeight> {
        self.weights.remove(name)
    }

    /// One line for the load log, or `None` when there was nothing to repack.
    pub(super) fn summary(&self) -> Option<String> {
        if self.names.is_empty() && self.kept_layers == 0 {
            return None;
        }
        let mut line = format!(
            "inkling2: repacked {} lossless F32 tensors to BF16 (-{:.1} MiB)",
            self.names.len(),
            self.saved_bytes as f64 / (1u64 << 20) as f64
        );
        if self.kept_layers > 0 {
            let noun =
                if self.kept_layers == 1 { "layer stays" } else { "layers stay" };
            line.push_str(&format!(
                "; {} looped {noun} F32 (not exactly BF16)",
                self.kept_layers
            ));
        }
        Some(line)
    }
}

/// Estimated GPU bytes saved when lossless F32 loop controllers are repacked
/// to BF16 (`CtrlRepack::build`). Used by the pre-load resident fit estimator
/// without changing any runtime repack logic.
pub(crate) fn estimate_saved_bytes(g: &Gguf, cfg: &Config) -> u64 {
    let Some(names) = ctrl_names(cfg.loop_layout) else {
        return 0;
    };
    let mut saved = 0u64;
    for i in cfg.loop_start..cfg.loop_end {
        let mut layer_saved = 0u64;
        let mut all_f32 = true;
        for (down, gain, forget) in names {
            for suffix in [down, gain, forget] {
                let name = format!("blk.{i}.{suffix}");
                match g.tensor(&name) {
                    Some(t) if t.ty == GgmlType::F32 => layer_saved += t.bytes / 2,
                    _ => {
                        all_f32 = false;
                        break;
                    }
                }
            }
            if !all_f32 {
                break;
            }
        }
        if all_f32 {
            saved += layer_saved;
        }
    }
    saved
}

#[cfg(test)]
#[path = "../../tests/unit/inkling2/repack.rs"]
mod tests;
