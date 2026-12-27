//! Checkpoint loading, preset spec lookup, and served-model identification for
//! [`GraphModel`].

use std::path::Path;

use anyhow::{Context as _, Result, ensure};

use crate::engine::LoadOptions;
use crate::gguf::Gguf;
use crate::graph_ir::deepseek4_exec::Ds4GraphExec;
use crate::graph_ir::gemma4_exec::Gemma4GraphExec;
use crate::graph_ir::glimmer_exec::GlimmerGraphExec;
use crate::graph_ir::glm53_exec::Glm53GraphExec;
use crate::graph_ir::inkling2_exec::Inkling2GraphExec;
#[cfg(target_os = "linux")]
use crate::graph_ir::mistral5_exec::Mistral5GraphExec;
use crate::graph_ir::presets;
use crate::graph_ir::qwen4exp_exec::Qwen4ExpGraphExec;
use crate::graph_ir::runner::{GraphLoadOptions, LoadedGraph, MAX_BATCH_ROWS};
use crate::graph_ir::spec::ModelGraphSpec;
use crate::graph_ir::validate::{validate_spec, validate_spec_gguf};
use crate::metal::MetalContext;
use crate::safetensors::Checkpoint;

use super::{GraphBackend, GraphModel, STD_KERNEL_CONTEXT};

/// Computes the served model id for a Gemma 4 checkpoint from its
/// `general.name`, per-layer embedding width, and layer count, matching
/// `origin/main:src/gemma4/engine.rs`.
pub(crate) fn gemma4_served_id_of(
    name: &str,
    ple_dim: u64,
    block_count: u64,
) -> &'static str {
    let is_med = name.to_ascii_lowercase().contains("medgemma");
    if ple_dim > 0 {
        if is_med {
            "medgemma-2-e4b-it"
        } else if block_count == 35 {
            "gemma-4-e2b"
        } else {
            "gemma-4-e4b"
        }
    } else if is_med {
        "medgemma-2-26b-a4b-it"
    } else {
        "gemma-4-26b-a4b"
    }
}

// The same Qwen4 architecture tag covers both checkpoints. Use the text
// width for directory and GGUF weights, retaining the legacy fallback.
fn qwen4_served_id(width: Option<u64>) -> &'static str {
    if width == Some(2048) { "qwen4-35b-a3b" } else { "Qwen3.8-Flash-Next" }
}

fn qwen35_served_id(name: &str) -> &'static str {
    let mut id = String::new();
    for c in name.chars().flat_map(char::to_lowercase) {
        if c.is_ascii_alphanumeric() || c == '.' {
            id.push(c);
        } else if !id.is_empty() && !id.ends_with('-') {
            id.push('-');
        }
    }
    let id = id.trim_end_matches('-');
    if id.is_empty() { "qwen3.5" } else { Box::leak(id.to_string().into_boxed_str()) }
}

impl GraphModel {
    /// Loads a GGUF checkpoint directly with an explicit [`ModelGraphSpec`],
    /// taking the machine-wide instance lock before mapping weights.
    pub fn load_with_spec(
        ctx: &MetalContext,
        gguf_path: &Path,
        spec: ModelGraphSpec,
    ) -> Result<Self> {
        crate::instance::acquire()?;
        Self::from_gguf_with_spec(ctx, gguf_path, spec, &LoadOptions::default())
    }

    /// Loads a GGUF checkpoint using the built-in preset for its
    /// `general.architecture` (`qwen35`, `qwen35moe`, `gemma4`,
    /// `muse-glimmer`, `glm5-next`, `deepseek4`, `qwen4exp`,
    /// `inkling2_loop`, or `inkling2`), taking the machine-wide instance lock.
    pub fn load_gguf_preset(ctx: &MetalContext, gguf_path: &Path) -> Result<Self> {
        crate::instance::acquire()?;
        Self::load_gguf_preset_unlocked(ctx, gguf_path, &LoadOptions::default())
    }

    /// Builds the built-in [`ModelGraphSpec`] preset for a supported GGUF
    /// architecture, or `Ok(None)` when the architecture has no preset.
    pub fn gguf_preset_spec(g: &Gguf) -> Result<Option<ModelGraphSpec>> {
        let Some(arch) =
            g.metadata.get("general.architecture").and_then(|v| v.as_str())
        else {
            return Ok(None);
        };
        let spec = match arch {
            crate::qwen36::config::ARCH | crate::qwen36::config::ARCH_DENSE => {
                let cfg = crate::qwen36::config::Config::from_gguf(g)?;
                presets::qwen36_spec_from_gguf(g, &cfg)
            }
            crate::gemma4::config::ARCH => {
                let cfg = crate::gemma4::config::Config::from_gguf(g)?;
                presets::gemma4_spec_from_gguf(g, &cfg)
            }
            crate::glimmer::ARCH => presets::glimmer_spec(),
            crate::glm53::config::ARCH => {
                let cfg = crate::glm53::config::Config::from_gguf(g)?;
                let mut spec = presets::glm53_spec_from_config(&cfg);
                if let Ok(stops) = crate::glm53::tokenizer::stop_ids(g)
                    && !stops.is_empty()
                {
                    spec.dims.eos_token_ids = stops;
                }
                spec
            }
            crate::deepseek4::config::ARCH => {
                let cfg = crate::deepseek4::config::Config::from_gguf(g)?;
                presets::deepseek4_spec_from_config(&cfg)
            }
            crate::qwen4exp::gguf::ARCH => {
                let cfg = crate::qwen4exp::gguf::config_from_gguf(g)?;
                presets::qwen4exp_spec_from_config(&cfg)
            }
            crate::inkling2::config::ARCH_LOOP
            | crate::inkling2::config::ARCH_PLAIN => {
                let cfg = crate::inkling2::config::Config::from_gguf(g)?;
                presets::inkling2_spec_from_config(&cfg)
            }
            _ => return Ok(None),
        };
        Ok(Some(spec))
    }

    fn from_graph(ctx: &MetalContext, graph: LoadedGraph, max_seq: usize) -> Self {
        let max_seq = graph.context_cap().min(max_seq).clamp(1, STD_KERNEL_CONTEXT);
        let gpu_decode = graph.is_fully_gpu_for_rows(ctx, 1);
        let default_batch = crate::engine::scheduling::DEFAULT_MAX_BATCH;
        let gpu_batch = gpu_decode
            && graph.max_batch_rows() > 0
            && graph.is_fully_gpu_for_rows(ctx, default_batch);
        let verify_batch_rows = if gpu_batch {
            (default_batch..=MAX_BATCH_ROWS)
                .rev()
                .find(|&r| graph.is_fully_gpu_for_rows(ctx, r))
                .unwrap_or(default_batch)
        } else {
            0
        };
        let prefill_chunk = graph.prefill_chunk_rows();
        let spec = graph.spec.clone();
        Self {
            backend: GraphBackend::Generic(Box::new(graph)),
            spec,
            max_seq,
            prefill_chunk,
            gpu_decode,
            gpu_batch,
            verify_batch_rows,
        }
    }

    fn from_gemma4(exec: Gemma4GraphExec, spec: ModelGraphSpec) -> Self {
        let max_seq = exec.context_cap();
        let prefill_chunk = exec.prefill_rows();
        let gpu_batch = exec.max_batch_rows() > 0;
        Self {
            backend: GraphBackend::Gemma4(Box::new(exec)),
            spec,
            max_seq,
            prefill_chunk,
            gpu_decode: true,
            gpu_batch,
            verify_batch_rows: 0,
        }
    }

    fn from_glimmer(exec: GlimmerGraphExec, spec: ModelGraphSpec) -> Self {
        let max_seq = exec.max_seq();
        let prefill_chunk = exec.prefill_chunk_tokens();
        let gpu_decode = exec.is_canonical();
        let gpu_batch = exec.max_batch_rows() > 0;
        Self {
            backend: GraphBackend::Glimmer(Box::new(exec)),
            spec,
            max_seq,
            prefill_chunk,
            gpu_decode,
            gpu_batch,
            verify_batch_rows: 0,
        }
    }

    fn from_glm53(exec: Glm53GraphExec, spec: ModelGraphSpec) -> Self {
        let max_seq = exec.context_cap();
        let prefill_chunk = exec.prefill_rows();
        let gpu_batch = exec.max_batch_rows() > 0;
        Self {
            backend: GraphBackend::Glm53(Box::new(exec)),
            spec,
            max_seq,
            prefill_chunk,
            gpu_decode: true,
            gpu_batch,
            verify_batch_rows: 0,
        }
    }

    fn from_deepseek4(exec: Ds4GraphExec, spec: ModelGraphSpec) -> Self {
        let max_seq = exec.max_seq();
        let prefill_chunk = exec.prefill_rows();
        let gpu_batch = exec.max_batch_rows() > 0;
        Self {
            backend: GraphBackend::Ds4(Box::new(exec)),
            spec,
            max_seq,
            prefill_chunk,
            gpu_decode: true,
            gpu_batch,
            verify_batch_rows: 0,
        }
    }

    fn from_qwen4exp(exec: Qwen4ExpGraphExec, spec: ModelGraphSpec) -> Self {
        let max_seq = exec.context_cap();
        let prefill_chunk = exec.prefill_chunk();
        let gpu_decode = !exec.uses_adaptive_decode();
        let gpu_batch = exec.max_batch_rows() > 0;
        Self {
            backend: GraphBackend::Qwen4Exp(Box::new(exec)),
            spec,
            max_seq,
            prefill_chunk,
            gpu_decode,
            gpu_batch,
            verify_batch_rows: 0,
        }
    }

    fn from_inkling2(exec: Inkling2GraphExec, spec: ModelGraphSpec) -> Self {
        let max_seq = exec.context_cap();
        let prefill_chunk = exec.prefill_rows();
        let gpu_batch = exec.max_batch_rows() > 0;
        Self {
            backend: GraphBackend::Inkling2(Box::new(exec)),
            spec,
            max_seq,
            prefill_chunk,
            gpu_decode: true,
            gpu_batch,
            verify_batch_rows: 0,
        }
    }

    #[cfg(target_os = "linux")]
    fn from_mistral5(exec: Mistral5GraphExec, spec: ModelGraphSpec) -> Self {
        let max_seq = exec.max_seq();
        let prefill_chunk = exec.prefill_rows();
        let gpu_decode = !exec.uses_adaptive_decode();
        let gpu_batch = exec.max_batch_rows() > 0;
        Self {
            backend: GraphBackend::Mistral5(Box::new(exec)),
            spec,
            max_seq,
            prefill_chunk,
            gpu_decode,
            gpu_batch,
            verify_batch_rows: 0,
        }
    }

    fn from_gguf_with_spec(
        ctx: &MetalContext,
        gguf_path: &Path,
        spec: ModelGraphSpec,
        options: &LoadOptions,
    ) -> Result<Self> {
        let is_qwen4 = matches!(
            spec.arch_family.as_str(),
            crate::qwen4exp::gguf::ARCH | "qwen4_exp" | "qwen4_moe"
        );
        if !is_qwen4 {
            ensure!(
                options.loop_sidecar.is_none(),
                "--loop-sidecar is only supported for Qwen4 checkpoints"
            );
        }
        let max_seq = if spec.arch_family == crate::glimmer::ARCH {
            spec.dims
                .max_position_embeddings
                .clamp(1, crate::graph_ir::glimmer_exec::CONTEXT)
        } else {
            spec.dims.max_position_embeddings.clamp(1, STD_KERNEL_CONTEXT)
        };
        match spec.arch_family.as_str() {
            crate::gemma4::config::ARCH => {
                let gguf = Gguf::open(gguf_path)?;
                let exec = Gemma4GraphExec::load_gguf_with_options(
                    ctx, &gguf, &spec, max_seq, options,
                )?;
                Ok(Self::from_gemma4(exec, spec))
            }
            crate::glimmer::ARCH => {
                let gguf = Gguf::open(gguf_path)?;
                let exec = GlimmerGraphExec::load_gguf_with_options(
                    ctx, &gguf, &spec, max_seq, options,
                )?;
                Ok(Self::from_glimmer(exec, spec))
            }
            crate::glm53::config::ARCH | "glm5_next" => {
                let gguf = Gguf::open(gguf_path)?;
                let exec = Glm53GraphExec::load_gguf_with_options(
                    ctx, &gguf, &spec, max_seq, options,
                )?;
                Ok(Self::from_glm53(exec, spec))
            }
            crate::deepseek4::config::ARCH | "deepseek_v4" => {
                let gguf = Gguf::open(gguf_path)?;
                let exec = Ds4GraphExec::load_gguf_with_options(
                    ctx, &gguf, &spec, max_seq, options,
                )?;
                Ok(Self::from_deepseek4(exec, spec))
            }
            crate::qwen4exp::gguf::ARCH | "qwen4_exp" | "qwen4_moe" => {
                let gguf = Gguf::open(gguf_path)?;
                let exec = Qwen4ExpGraphExec::load_gguf_for_options(
                    ctx, &gguf, &spec, max_seq, options,
                )?;
                Ok(Self::from_qwen4exp(exec, spec))
            }
            crate::inkling2::config::ARCH_LOOP
            | crate::inkling2::config::ARCH_PLAIN => {
                let gguf = Gguf::open(gguf_path)?;
                let exec = Inkling2GraphExec::load_gguf_with_options(
                    ctx, &gguf, &spec, max_seq, options,
                )?;
                Ok(Self::from_inkling2(exec, spec))
            }
            _ => {
                let graph = LoadedGraph::load_gguf_with_options(
                    ctx,
                    gguf_path,
                    spec,
                    &graph_load_options(Some(gguf_path), options),
                )?;
                let max_seq = graph.context_cap().clamp(1, STD_KERNEL_CONTEXT);
                Ok(Self::from_graph(ctx, graph, max_seq))
            }
        }
    }

    fn load_gguf_preset_unlocked(
        ctx: &MetalContext,
        gguf_path: &Path,
        options: &LoadOptions,
    ) -> Result<Self> {
        let g = Gguf::open(gguf_path)?;
        let arch = g.metadata.get("general.architecture").and_then(|v| v.as_str());
        let spec = Self::gguf_preset_spec(&g)?.with_context(|| {
            format!(
                "no built-in graph_ir preset for GGUF {} (architecture {arch:?})",
                gguf_path.display()
            )
        })?;
        drop(g);
        Self::from_gguf_with_spec(ctx, gguf_path, spec, options)
    }

    /// Loads a direct GGUF checkpoint (via its built-in preset), a supported
    /// directory checkpoint (`mistral5_nano`, oMLX `glm5_next` /
    /// `deepseek_v4`, Lily affine / oMLX `qwen4_exp` / `qwen4_moe`), or a
    /// `lily-graph.json` checkpoint directory using a
    /// caller-supplied instance lock hook. Production callers use
    /// [`LanguageModel::load`] (which takes the machine-wide
    /// [`crate::instance::acquire`] lock); unit tests pass a no-op hook so
    /// they can run alongside a live server.
    pub(crate) fn load_locked(
        ctx: &MetalContext,
        dir: &Path,
        options: &LoadOptions,
        acquire: impl FnOnce() -> Result<()>,
    ) -> Result<Self> {
        acquire()?;
        if crate::gguf::is_gguf(dir) {
            return Self::load_gguf_preset_unlocked(ctx, dir, options);
        }
        let graph_path = dir.join("lily-graph.json");
        if !graph_path.is_file() {
            #[cfg(target_os = "linux")]
            if crate::mistral5::candidate(dir) {
                ensure!(
                    options.loop_sidecar.is_none(),
                    "--loop-sidecar is only supported for Qwen4 checkpoints"
                );
                let spec = presets::mistral5_nano_spec();
                let max_seq =
                    spec.dims.max_position_embeddings.clamp(1, STD_KERNEL_CONTEXT);
                let exec = Mistral5GraphExec::load_dir_with_options(
                    ctx, dir, &spec, max_seq, options,
                )?;
                return Ok(Self::from_mistral5(exec, spec));
            }
            let cfg_path = dir.join("config.json");
            if cfg_path.is_file()
                && let Ok(bytes) = std::fs::read(&cfg_path)
                && let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes)
            {
                let model_type = val
                    .get("model_type")
                    .or_else(|| {
                        val.get("text_config").and_then(|t| t.get("model_type"))
                    })
                    .and_then(serde_json::Value::as_str);
                match model_type {
                    Some("glm5_next") => {
                        ensure!(
                            options.loop_sidecar.is_none(),
                            "--loop-sidecar is only supported for Qwen4 checkpoints"
                        );
                        let cfg = crate::glm53::config::Config::from_config_json(&val)?;
                        let spec = presets::glm53_spec_from_config(&cfg);
                        let max_seq = spec
                            .dims
                            .max_position_embeddings
                            .clamp(1, STD_KERNEL_CONTEXT);
                        let exec = Glm53GraphExec::load_mlx_with_options(
                            ctx, dir, &spec, max_seq, options,
                        )?;
                        return Ok(Self::from_glm53(exec, spec));
                    }
                    Some("deepseek_v4") => {
                        ensure!(
                            options.loop_sidecar.is_none(),
                            "--loop-sidecar is only supported for Qwen4 checkpoints"
                        );
                        let cfg =
                            crate::deepseek4::config::Config::from_config_json(&val)?;
                        let spec = presets::deepseek4_spec_from_config(&cfg);
                        let max_seq = spec
                            .dims
                            .max_position_embeddings
                            .clamp(1, STD_KERNEL_CONTEXT);
                        let exec = Ds4GraphExec::load_mlx_with_options(
                            ctx, dir, &spec, max_seq, options,
                        )?;
                        return Ok(Self::from_deepseek4(exec, spec));
                    }
                    Some("qwen4_exp" | "qwen4_moe") => {
                        let cfg =
                            crate::qwen4exp::config::Qwen4ExpConfig::from_model_dir(
                                dir,
                            )?;
                        let spec = presets::qwen4exp_spec_from_config(&cfg);
                        let max_seq = spec
                            .dims
                            .max_position_embeddings
                            .clamp(1, STD_KERNEL_CONTEXT);
                        let exec = Qwen4ExpGraphExec::load_dir_for_options(
                            ctx, dir, &spec, max_seq, options,
                        )?;
                        return Ok(Self::from_qwen4exp(exec, spec));
                    }
                    Some(
                        crate::qwen36::config::ARCH
                        | crate::qwen36::config::ARCH_DENSE
                        | "qwen3_5"
                        | "qwen3_5_text"
                        | "qwen3_5_moe",
                    ) if crate::qwen36::mlx::is_mlx_dir(dir) => {
                        ensure!(
                            options.loop_sidecar.is_none(),
                            "--loop-sidecar is only supported for Qwen4 checkpoints"
                        );
                        let spec = presets::qwen36_mlx_spec_from_dir(dir)?;
                        let max_seq = spec
                            .dims
                            .max_position_embeddings
                            .clamp(1, STD_KERNEL_CONTEXT);
                        let graph = LoadedGraph::load_mlx_with_options(
                            ctx,
                            dir,
                            spec,
                            &graph_load_options(Some(dir), options),
                        )?;
                        return Ok(Self::from_graph(ctx, graph, max_seq));
                    }
                    Some(crate::gemma4::config::ARCH | "gemma4_text")
                        if crate::gemma4::mlx::is_mlx_dir(dir) =>
                    {
                        ensure!(
                            options.loop_sidecar.is_none(),
                            "--loop-sidecar is only supported for Qwen4 checkpoints"
                        );
                        let cfg = crate::gemma4::config::Config::from_hf_dir(dir)?;
                        let spec = presets::gemma4_spec_from_config(&cfg);
                        let max_seq = spec
                            .dims
                            .max_position_embeddings
                            .clamp(1, STD_KERNEL_CONTEXT);
                        let exec = Gemma4GraphExec::load_mlx_with_options(
                            ctx, dir, &spec, max_seq, options,
                        )?;
                        return Ok(Self::from_gemma4(exec, spec));
                    }
                    Some(
                        crate::inkling2::config::ARCH_LOOP
                        | crate::inkling2::config::ARCH_PLAIN,
                    ) => {
                        ensure!(
                            options.loop_sidecar.is_none(),
                            "--loop-sidecar is only supported for Qwen4 checkpoints"
                        );
                        let cfg = crate::inkling2::config::Config::from_hf_dir(dir)?;
                        let spec = presets::inkling2_spec_from_config(&cfg);
                        let max_seq = spec
                            .dims
                            .max_position_embeddings
                            .clamp(1, STD_KERNEL_CONTEXT);
                        let exec = Inkling2GraphExec::load_dir_with_options(
                            ctx, dir, &spec, max_seq, options,
                        )?;
                        return Ok(Self::from_inkling2(exec, spec));
                    }
                    _ => {}
                }
            }
        }
        let bytes = std::fs::read(&graph_path)
            .with_context(|| format!("reading {}", graph_path.display()))?;
        let spec: ModelGraphSpec = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing {}", graph_path.display()))?;
        if let Some(gguf_path) = find_single_gguf(dir) {
            let gguf = Gguf::open(&gguf_path)?;
            let validated = validate_spec_gguf(&spec, &gguf).map_err(|report| {
                anyhow::anyhow!(
                    "invalid {} for {}: {}",
                    graph_path.display(),
                    gguf_path.display(),
                    report.to_repair_prompt()
                )
            })?;
            let is_qwen4 = matches!(
                validated.spec.arch_family.as_str(),
                crate::qwen4exp::gguf::ARCH | "qwen4_exp" | "qwen4_moe"
            );
            if !is_qwen4 {
                ensure!(
                    options.loop_sidecar.is_none(),
                    "--loop-sidecar is only supported for Qwen4 checkpoints"
                );
            }
            let max_seq = if validated.spec.arch_family == crate::glimmer::ARCH {
                validated
                    .spec
                    .dims
                    .max_position_embeddings
                    .clamp(1, crate::graph_ir::glimmer_exec::CONTEXT)
            } else {
                validated.spec.dims.max_position_embeddings.clamp(1, STD_KERNEL_CONTEXT)
            };
            return match validated.spec.arch_family.as_str() {
                crate::gemma4::config::ARCH => {
                    let exec = Gemma4GraphExec::load_gguf_with_options(
                        ctx,
                        &gguf,
                        &validated.spec,
                        max_seq,
                        options,
                    )?;
                    Ok(Self::from_gemma4(exec, validated.spec))
                }
                crate::glimmer::ARCH => {
                    let exec = GlimmerGraphExec::load_gguf_with_options(
                        ctx,
                        &gguf,
                        &validated.spec,
                        max_seq,
                        options,
                    )?;
                    Ok(Self::from_glimmer(exec, validated.spec))
                }
                crate::glm53::config::ARCH | "glm5_next" => {
                    let exec = Glm53GraphExec::load_gguf_with_options(
                        ctx,
                        &gguf,
                        &validated.spec,
                        max_seq,
                        options,
                    )?;
                    Ok(Self::from_glm53(exec, validated.spec))
                }
                crate::deepseek4::config::ARCH | "deepseek_v4" => {
                    let exec = Ds4GraphExec::load_gguf_with_options(
                        ctx,
                        &gguf,
                        &validated.spec,
                        max_seq,
                        options,
                    )?;
                    Ok(Self::from_deepseek4(exec, validated.spec))
                }
                crate::qwen4exp::gguf::ARCH | "qwen4_exp" | "qwen4_moe" => {
                    let exec = Qwen4ExpGraphExec::load_gguf_for_options(
                        ctx,
                        &gguf,
                        &validated.spec,
                        max_seq,
                        options,
                    )?;
                    Ok(Self::from_qwen4exp(exec, validated.spec))
                }
                crate::inkling2::config::ARCH_LOOP
                | crate::inkling2::config::ARCH_PLAIN => {
                    let exec = Inkling2GraphExec::load_gguf_with_options(
                        ctx,
                        &gguf,
                        &validated.spec,
                        max_seq,
                        options,
                    )?;
                    Ok(Self::from_inkling2(exec, validated.spec))
                }
                _ => {
                    ensure!(
                        options.mmproj.is_none(),
                        "--mmproj is not supported for lily-graph.json checkpoints ({})",
                        dir.display()
                    );
                    let graph = LoadedGraph::load_gguf_with_options(
                        ctx,
                        &gguf_path,
                        validated.spec,
                        &graph_load_options(Some(&gguf_path), options),
                    )?;
                    Ok(Self::from_graph(ctx, graph, max_seq))
                }
            };
        }
        ensure!(
            options.mmproj.is_none(),
            "--mmproj is not supported for lily-graph.json checkpoints ({})",
            dir.display()
        );
        ensure!(
            options.loop_sidecar.is_none(),
            "--loop-sidecar is only supported for Qwen4 checkpoints"
        );
        let ckpt = Checkpoint::open(dir)?;
        let validated = validate_spec(&spec, &ckpt).map_err(|report| {
            anyhow::anyhow!(
                "invalid {}: {}",
                graph_path.display(),
                report.to_repair_prompt()
            )
        })?;
        let max_seq =
            validated.spec.dims.max_position_embeddings.clamp(1, STD_KERNEL_CONTEXT);
        let graph = LoadedGraph::load_with_options(
            ctx,
            ckpt,
            &validated.spec,
            &graph_load_options(Some(dir), options),
        )?;
        Ok(Self::from_graph(ctx, graph, max_seq))
    }
}

fn graph_load_options(path: Option<&Path>, options: &LoadOptions) -> GraphLoadOptions {
    GraphLoadOptions {
        dflash2: options.dflash2.clone(),
        draft_depth: options.mtp_drafts,
        memory_limit: options.memory_limit,
        session_checkpoints: options.session_checkpoints,
        #[cfg(target_os = "linux")]
        session_max_seq: options.session_context.map(|s| s.max_seq),
        cached_states: options.cached_states,
        mtp_drafts: options.mtp_drafts,
        source_path: path.map(Path::to_path_buf),
        enable_ane: options.lora.is_none(),
        kv_format: options.kv_format,
        lora: options.lora.clone(),
    }
}

fn find_single_gguf(dir: &Path) -> Option<std::path::PathBuf> {
    let entries = std::fs::read_dir(dir).ok()?;
    let mut ggufs: Vec<std::path::PathBuf> = entries
        .filter_map(std::result::Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    if ggufs.len() == 1 { ggufs.pop() } else { None }
}

pub(super) fn served_id(path: &Path) -> &'static str {
    if path.is_dir() {
        if path.join("lily-graph.json").is_file() {
            return super::ARCH;
        }
        if crate::mistral5::candidate(path) {
            return "mistral-5-nano";
        }
        if crate::gemma4::mlx::is_mlx_dir(path) {
            return match crate::gemma4::mlx::parse_hf_dir(path) {
                Ok(hf) => gemma4_served_id_of(
                    "",
                    hf.cfg.ple_dim as u64,
                    hf.cfg.n_layer as u64,
                ),
                Err(_) => "gemma-4-26b-a4b",
            };
        }
        if crate::qwen36::mlx::is_mlx_dir(path) {
            return crate::qwen36::mlx::served_id(path);
        }
        if crate::glm53::mlx::is_mlx_dir(path) {
            return "glm-5.3-flash";
        }
        if crate::deepseek4::mlx::is_mlx_dir(path) {
            return "deepseek-v4-flash";
        }
        let cfg_path = path.join("config.json");
        if cfg_path.is_file()
            && let Ok(bytes) = std::fs::read(&cfg_path)
            && let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes)
        {
            let model_type = val
                .get("model_type")
                .or_else(|| val.get("text_config").and_then(|t| t.get("model_type")))
                .and_then(serde_json::Value::as_str);
            match model_type {
                Some(
                    crate::inkling2::config::ARCH_LOOP
                    | crate::inkling2::config::ARCH_PLAIN,
                ) => return "inkling-2-mini",
                Some("qwen4_exp" | "qwen4_moe") => {
                    let text = val.get("text_config").unwrap_or(&val);
                    return qwen4_served_id(
                        text.get("hidden_size").and_then(serde_json::Value::as_u64),
                    );
                }
                _ => {}
            }
        }
        return super::ARCH;
    }
    let Ok(g) = Gguf::open(path) else {
        return super::ARCH;
    };
    match g.architecture().ok() {
        Some(crate::qwen36::config::ARCH_DENSE) => {
            qwen35_served_id(g.str("general.name").unwrap_or("qwen3.5"))
        }
        Some(crate::qwen36::config::ARCH) => "qwen3.6-35b-a3b",
        Some(crate::gemma4::config::ARCH) => gemma4_served_id_of(
            g.str("general.name").unwrap_or(""),
            g.u64("gemma4.embedding_length_per_layer_input").unwrap_or(0),
            g.u64("gemma4.block_count").unwrap_or(0),
        ),
        Some(crate::glimmer::ARCH) => "muse-glimmer-1.5-30b",
        Some(crate::glm53::config::ARCH) => "glm-5.3-flash",
        Some(crate::deepseek4::config::ARCH) => "deepseek-v4-flash",
        Some(crate::qwen4exp::gguf::ARCH) => qwen4_served_id(
            g.get("qwen4exp.embedding_length").and_then(crate::gguf::Value::as_u64),
        ),
        Some(
            crate::inkling2::config::ARCH_LOOP | crate::inkling2::config::ARCH_PLAIN,
        ) => "inkling-2-mini",
        _ => super::ARCH,
    }
}

pub(super) fn gguf_stop_ids(g: &crate::gguf::Gguf) -> Result<Option<Vec<u32>>> {
    match g.architecture()? {
        crate::qwen36::config::ARCH | crate::qwen36::config::ARCH_DENSE => {
            crate::qwen36::tokenizer::stop_ids(g).map(Some)
        }
        crate::gemma4::config::ARCH => crate::gemma4::tokenizer::stop_ids(g).map(Some),
        crate::glimmer::ARCH => Ok(Some(crate::glimmer::STOPS.to_vec())),
        crate::glm53::config::ARCH => crate::glm53::tokenizer::stop_ids(g).map(Some),
        crate::deepseek4::config::ARCH => {
            crate::deepseek4::tokenizer::stop_ids(g).map(Some)
        }
        crate::qwen4exp::gguf::ARCH => {
            crate::qwen4exp::tokenizer::stop_ids(g).map(Some)
        }
        crate::inkling2::config::ARCH_LOOP | crate::inkling2::config::ARCH_PLAIN => {
            crate::inkling2::tokenizer::stop_ids(g).map(Some)
        }
        _ => Ok(None),
    }
}
