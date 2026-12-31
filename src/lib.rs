//! Lily: Lightweight Local Inference.
//!
//! A Vulkan (Borealis / Aurora Linux on Apple Silicon) LLM inference engine.
//! Compute shaders (`src/kernels/vulkan/*.comp`) are compiled from GLSL to
//! SPIR-V at build time by `build.rs` using `glslc`.

pub mod registry;

pub mod activity;
/// Apple Neural Engine (`accel/ane`) client for zero-copy Borealis interop.
pub mod ane;
/// ANE-accelerated dense prefill and vision projections on non-matrix-unit GPUs.
pub use ane::ffn as ane_ffn;
/// Pure-Rust H16/H17 dense linear (`conv1x1`) HWX compiler.
pub use ane::hwx as ane_hwx;
pub mod base64;
pub mod chat;
pub mod config;
pub mod engine;
pub mod env_tuning;
pub mod experts;
pub mod generate;
pub mod instance;
pub mod kernels;
/// The Vulkan (Borealis) backend, mounted under the legacy `crate::metal`
/// module name and API so model/kernel callers stay uniform.
#[path = "vulkan.rs"]
pub mod metal;

/// Process-entry Vulkan environment setup: default
/// `hk_host_memory_read_only=true` when unset so `new_buffer_mapped` imports
/// read-only GGUF file mappings zero-copy (`VK_EXT_external_memory_host`)
/// instead of copying every chunk into anonymous GPU memory. Must be called
/// before spawning threads or creating a Vulkan instance.
pub fn init_vulkan_env() {
    if std::env::var_os("hk_host_memory_read_only").is_none() {
        // SAFETY: called at process entry before any threads are spawned.
        unsafe { std::env::set_var("hk_host_memory_read_only", "true") };
    }
}

/// Diagnostic ablation of decode kernel groups: `LILY_ABLATE=a,b,c` skips the
/// named groups' dispatches (and the levels only they occupy) so a production
/// step's time without them measures their marginal cost in the level chain,
/// which the per-kernel profile mode cannot see (docs/performance.md, "Where
/// the decode step's time goes"). Results are garbage. Groups: `hc`,
/// `inject`, `gdn_proj`, `gdn_step`, `attn`, `head`, `ple`, `moe`, `router`,
/// `shared`, `topk`, `gather`, `down`, or `all`.
pub mod ablate {
    /// A kernel group of the decode step.
    #[derive(Clone, Copy)]
    pub enum Group {
        Hc,
        Inject,
        GdnProj,
        GdnStep,
        Attn,
        Head,
        Ple,
        Moe,
        Router,
        Shared,
        Topk,
        Gather,
        Down,
    }

    const NAMES: [(&str, Group); 13] = [
        ("hc", Group::Hc),
        ("inject", Group::Inject),
        ("gdn_proj", Group::GdnProj),
        ("gdn_step", Group::GdnStep),
        ("attn", Group::Attn),
        ("head", Group::Head),
        ("ple", Group::Ple),
        ("moe", Group::Moe),
        ("router", Group::Router),
        ("shared", Group::Shared),
        ("topk", Group::Topk),
        ("gather", Group::Gather),
        ("down", Group::Down),
    ];

    /// Parses a comma-separated `LILY_ABLATE` group list into a bitmask.
    pub(crate) fn parse_mask(raw: Option<&str>, warn: bool) -> u32 {
        let Some(list) = crate::env_tuning::parse_nonempty_str(raw) else {
            return 0;
        };
        let mut mask = 0u32;
        for name in list.split(',').map(str::trim) {
            if name.is_empty() {
                continue;
            }
            if name.eq_ignore_ascii_case("all") {
                return u32::MAX;
            }
            match NAMES.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)) {
                Some((_, g)) => mask |= 1 << *g as u32,
                None if warn => {
                    eprintln!("LILY_ABLATE: unknown group {name:?}, ignored")
                }
                None => {}
            }
        }
        mask
    }

    /// Formats a non-zero ablation bitmask back into canonical group names.
    pub(crate) fn format_mask(mask: u32) -> String {
        if mask == u32::MAX {
            return "all".to_owned();
        }
        NAMES
            .iter()
            .filter(|(_, g)| mask & (1 << *g as u32) != 0)
            .map(|(name, _)| *name)
            .collect::<Vec<_>>()
            .join(",")
    }

    /// Whether `group` is ablated (one bit test from the cached tuning table).
    #[inline]
    pub fn on(group: Group) -> bool {
        crate::env_tuning::knobs().ablate_mask & (1 << group as u32) != 0
    }
}
pub mod deepseek4;
pub mod dflash2;
pub mod dflash2_batch;
pub mod embeddinggemma2;
pub mod gemma4;
pub mod gguf;
pub use lily_gguf_tables as gguf_tables;
pub mod glimmer;
pub mod glm53;
pub mod graph_ir;
pub mod inkling2;
pub mod lora;
pub mod mistral5;
pub mod mistral_embed;
pub mod moe_ffn;
pub mod nemotron_h;
pub mod nemotron_transcribe;
pub mod npy;
/// Thread CPU and I/O priority lowering via `setpriority` and `ioprio_set`.
pub mod priority;
pub mod qwen36;
pub mod qwen4exp;
pub mod refops;
pub mod safetensors;
pub mod sha256;
pub mod spec;
pub mod spec_control;
pub mod stats;
pub mod tensor;
pub mod thinking;
pub mod tokenizer;
pub mod weights;

#[cfg(test)]
#[path = "../tests/support/cpu_ref.rs"]
pub mod cpu_ref;

#[cfg(test)]
#[path = "../tests/support/fixtures.rs"]
mod fixtures;
