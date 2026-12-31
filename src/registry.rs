//! One table drives static dispatch, checkpoint conformance and the bench matrix.
//! Embedding models have a different API.

/// Embedding engines have separate preprocessing, worker and shutdown
/// requirements. Keep their startup dispatch disjoint from generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbeddingBackend {
    Gemma2,
    Mistral,
}

impl EmbeddingBackend {
    pub fn identify(arch: &str) -> Option<Self> {
        match arch {
            crate::embeddinggemma2::config::ARCH => Some(Self::Gemma2),
            crate::mistral_embed::MODEL_TYPE => Some(Self::Mistral),
            _ => None,
        }
    }
}

/// Pass the generation backends compiled for this target to a macro. Each row
/// names the test module, concrete model, checkpoint variable, required disk
/// support for base loads and the checkpoint architecture pattern.
#[macro_export]
macro_rules! generation_backends {
    ([$($callback:tt)+] $($args:tt)*) => {
        $($callback)+! {
            @rows [$($args)*]
            qwen4exp, $crate::graph_ir::GraphModel, "LILY_MODEL_DIR_FLASH", true,
                "qwen4_exp" | "qwen4_moe",
            qwen36, $crate::graph_ir::GraphModel, "LILY_QWEN36_GGUF", true,
                $crate::qwen36::config::ARCH
                    | $crate::qwen36::config::ARCH_DENSE
                    | "qwen3_5"
                    | "qwen3_5_text"
                    | "qwen3_5_moe",
            gemma4, $crate::graph_ir::GraphModel, "LILY_GEMMA4_GGUF", true,
                $crate::gemma4::config::ARCH | "gemma4_text",
            glm53, $crate::graph_ir::GraphModel, "LILY_GLM53_GGUF", true,
                $crate::glm53::config::ARCH | "glm5_next",
            deepseek4, $crate::graph_ir::GraphModel, "LILY_DS4_GGUF", true,
                $crate::deepseek4::config::ARCH
                    | $crate::deepseek4::config::ARCH_V41
                    | "deepseek_v4"
                    | "deepseek_v41",
            inkling2, $crate::graph_ir::GraphModel, "LILY_INKLING2_GGUF", true,
                $crate::inkling2::config::ARCH_LOOP | $crate::inkling2::config::ARCH_PLAIN,
            mistral5, $crate::graph_ir::GraphModel, "LILY_MISTRAL5_DIR", true,
                $crate::mistral5::ARCH,
            glimmer, $crate::graph_ir::GraphModel, "LILY_GLIMMER_GGUF", true,
                $crate::glimmer::ARCH,
            nemotron_h, $crate::graph_ir::GraphModel, "LILY_NEMOTRON_GGUF", false,
                $crate::nemotron_h::ARCH,
            graph_ir, $crate::graph_ir::GraphModel, "LILY_GRAPH_IR_DIR", true,
                $crate::graph_ir::ARCH,
        }
    };
}

/// Evaluate `body` with a local type alias for the selected language model.
/// The final arm handles embeddings and unknown checkpoint types at the caller.
/// Dispatch happens only at startup, keeping the token loop statically typed.
#[macro_export]
macro_rules! dispatch_generation_model {
    ($arch:expr, |$model:ident| $body:expr, |$other:ident| $fallback:expr $(,)?) => {
        $crate::generation_backends! {
            [$crate::dispatch_generation_model] $arch, $model, $body, $other, $fallback
        }
    };
    (@rows [$arch:expr, $model:ident, $body:expr, $other:ident, $fallback:expr]
     $($(#[$attr:meta])* $name:ident, $ty:ty, $var:literal, $disk:literal, $pat:pat,)*) => {
        match $arch {
            $($(#[$attr])*
            $pat => {
                type $model = $ty;
                $body
            })*
            $other => $fallback,
        }
    };
}

/// Sampling defaults from the command line; unset fields fall back to the
/// checkpoint's `generation_config.json`, then to OpenAI's defaults.
#[derive(Debug, Clone, Default)]
pub struct SamplingOverrides {
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
}

/// Whether `model_dir` is a checkpoint directory that
/// [`crate::graph_ir::GraphModel`] loads directly without a `lily-graph.json`.
fn has_builtin_graph_dir(model_dir: &std::path::Path, model_type: &str) -> bool {
    if !model_dir.is_dir() {
        return false;
    }
    #[cfg(target_os = "linux")]
    if crate::mistral5::candidate(model_dir) || model_type == crate::mistral5::ARCH {
        return true;
    }
    if matches!(
        model_type,
        "glm5_next"
            | "deepseek_v4"
            | "qwen4_exp"
            | "qwen4_moe"
            | crate::inkling2::config::ARCH_LOOP
            | crate::inkling2::config::ARCH_PLAIN
    ) {
        return true;
    }
    if matches!(
        model_type,
        crate::qwen36::config::ARCH
            | crate::qwen36::config::ARCH_DENSE
            | "qwen3_5"
            | "qwen3_5_text"
            | "qwen3_5_moe"
    ) {
        return crate::qwen36::mlx::is_mlx_dir(model_dir);
    }
    if matches!(model_type, crate::gemma4::config::ARCH | "gemma4_text") {
        return crate::gemma4::mlx::is_mlx_dir(model_dir);
    }
    false
}

/// Whether `model_dir` is a directory without `lily-graph.json` that is not
/// already handled by an embedding backend or built-in
/// [`crate::graph_ir::GraphModel`] support.
pub fn needs_auto_wire(model_dir: &std::path::Path) -> bool {
    if !model_dir.is_dir()
        || model_dir.join("lily-graph.json").symlink_metadata().is_ok()
    {
        return false;
    }
    if let Ok(arch) = checkpoint_model_type(model_dir)
        && (EmbeddingBackend::identify(&arch).is_some()
            || arch == crate::graph_ir::ARCH)
    {
        return false;
    }
    true
}

pub fn read_graph_dims(
    model_dir: &std::path::Path,
) -> Option<crate::graph_ir::ModelDims> {
    let bytes = std::fs::read(model_dir.join("lily-graph.json")).ok()?;
    let spec: crate::graph_ir::ModelGraphSpec = serde_json::from_slice(&bytes).ok()?;
    Some(spec.dims)
}

/// The architecture before built-in generation models are folded into
/// GraphModel. An explicit graph overrides any source config for both
/// dispatch and checkpoint conformance.
pub fn checkpoint_architecture(model_dir: &std::path::Path) -> anyhow::Result<String> {
    use anyhow::Context as _;
    if model_dir.is_dir() && model_dir.join("lily-graph.json").is_file() {
        return Ok(crate::graph_ir::ARCH.to_string());
    }
    let config = read_config(model_dir)?;
    config
        .get("model_type")
        .or_else(|| config.get("text_config").and_then(|t| t.get("model_type")))
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .with_context(|| {
            format!("{} has no model_type", model_dir.join("config.json").display())
        })
}

/// The engine to dispatch at startup. Keep embedding and unknown types intact.
pub fn checkpoint_model_type(model_dir: &std::path::Path) -> anyhow::Result<String> {
    let model_type = checkpoint_architecture(model_dir)?;
    if EmbeddingBackend::identify(&model_type).is_some() {
        return Ok(model_type);
    }
    if crate::gguf::is_gguf(model_dir) {
        if matches!(
            model_type.as_str(),
            "qwen35"
                | "qwen35moe"
                | "gemma4"
                | "muse-glimmer"
                | "glm5-next"
                | "deepseek4"
                | "deepseek41"
                | "qwen4_exp"
                | "qwen4exp"
                | "inkling2_loop"
                | "inkling2"
                | "nemotron_h_moe"
        ) {
            return Ok(crate::graph_ir::ARCH.to_string());
        }
    } else if has_builtin_graph_dir(model_dir, model_type.as_str()) {
        return Ok(crate::graph_ir::ARCH.to_string());
    }
    Ok(model_type)
}

pub fn read_config(model_dir: &std::path::Path) -> anyhow::Result<serde_json::Value> {
    use anyhow::Context as _;
    if crate::gguf::is_gguf(model_dir) {
        return gguf_config(model_dir);
    }
    if crate::mistral5::candidate(model_dir) {
        return crate::mistral5::config(model_dir);
    }
    let path = model_dir.join("config.json");
    if !path.exists()
        && let Some(dims) = read_graph_dims(model_dir)
    {
        return Ok(serde_json::json!({
            "model_type": crate::graph_ir::ARCH,
            "eos_token_id": dims.eos_token_ids,
            "max_position_embeddings": dims.max_position_embeddings,
        }));
    }
    let bytes =
        std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_slice(&bytes).context("parsing config.json")
}

/// What `config.json` would say of a GGUF checkpoint (GLM 5.3 Flash,
/// Gemma 4), from
/// its metadata: the model type is the architecture, the stop ids its eos,
/// eot and eom tokens.
fn gguf_config(path: &std::path::Path) -> anyhow::Result<serde_json::Value> {
    use crate::engine::LanguageModel;
    let g = crate::gguf::Gguf::open(path)?;
    let arch = g.architecture()?.to_string();
    if arch == crate::qwen4exp::gguf::ARCH {
        // Qwen3.8-Flash-Next in llama.cpp's schema: lily's model type.
        let cfg = crate::qwen4exp::gguf::config_from_gguf(&g)?;
        return Ok(serde_json::json!({
            "model_type": "qwen4_exp",
            "eos_token_id": cfg.eos_token_id.as_vec(),
            "max_position_embeddings": cfg.max_position_embeddings,
        }));
    }
    let mut config = serde_json::json!({ "model_type": arch });
    let stops = crate::dispatch_generation_model!(
        arch.as_str(),
        |M| M::gguf_stop_ids(&g)?,
        |other| match EmbeddingBackend::identify(other) {
            Some(EmbeddingBackend::Gemma2) => Some(Vec::new()),
            _ => None,
        },
    );
    if let Some(stops) = stops {
        config["eos_token_id"] = serde_json::json!(stops);
        config["max_position_embeddings"] =
            serde_json::json!(g.u64(&format!("{arch}.context_length"))?);
    }
    Ok(config)
}

/// Sampling defaults: `generation_config.json` over OpenAI's defaults, then
/// the command-line overrides, validated.
pub fn sampling_defaults(
    model_dir: &std::path::Path,
    overrides: &SamplingOverrides,
) -> anyhow::Result<crate::kernels::sample::SamplingParams> {
    let params = sampling_unvalidated(model_dir, overrides)?;
    params.validate()?;
    Ok(params)
}

/// [`sampling_defaults`] as read, without the validation.
pub fn sampling_unvalidated(
    model_dir: &std::path::Path,
    overrides: &SamplingOverrides,
) -> anyhow::Result<crate::kernels::sample::SamplingParams> {
    use anyhow::Context as _;
    use serde_json::Value;
    let mut params = crate::kernels::sample::SamplingParams {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: if crate::mistral5::candidate(model_dir) { 0.005 } else { 0.0 },
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        repetition_penalty: 1.0,
        seed: 0,
    };
    #[cfg(target_os = "linux")]
    if crate::gguf::is_gguf(model_dir) {
        let g = crate::gguf::Gguf::open(model_dir)?;
        if g.architecture()? == crate::glimmer::ARCH {
            // Requantized files often lack the keys. These are the values of
            // the model's generation_config.json, which the official file has.
            let has = |key: &str| g.get(key).is_some();
            params.temperature = 1.0;
            params.top_p = 0.95;
            params.top_k = 64;
            if has("general.sampling.temp") {
                params.temperature = g.f32("general.sampling.temp")?;
            }
            if has("general.sampling.top_p") {
                params.top_p = g.f32("general.sampling.top_p")?;
            }
            if has("general.sampling.top_k") {
                params.top_k = usize::try_from(g.u64("general.sampling.top_k")?)?;
            }
        }
    }
    let path = model_dir.join("generation_config.json");
    if let Ok(bytes) = std::fs::read(&path) {
        let cfg: Value =
            serde_json::from_slice(&bytes).context("parsing generation_config.json")?;
        let f = |key: &str| cfg.get(key).and_then(Value::as_f64).map(|v| v as f32);
        if cfg.get("do_sample").and_then(Value::as_bool) == Some(false) {
            params.temperature = 0.0;
        }
        if let Some(t) = f("temperature") {
            params.temperature = t;
        }
        if let Some(p) = f("top_p") {
            params.top_p = p;
        }
        if let Some(k) = cfg.get("top_k").and_then(Value::as_u64) {
            params.top_k = k as usize;
        }
        if let Some(m) = f("min_p") {
            params.min_p = m;
        }
        if let Some(r) = f("repetition_penalty") {
            params.repetition_penalty = r;
        }
        if let Some(p) = f("presence_penalty") {
            params.presence_penalty = p;
        }
    }
    if let Some(v) = overrides.temperature {
        params.temperature = v;
    }
    if let Some(v) = overrides.top_k {
        params.top_k = v;
    }
    if let Some(v) = overrides.top_p {
        params.top_p = v;
    }
    if let Some(v) = overrides.min_p {
        params.min_p = v;
    }
    if let Some(v) = overrides.presence_penalty {
        params.presence_penalty = v;
    }
    if let Some(v) = overrides.frequency_penalty {
        params.frequency_penalty = v;
    }
    if let Some(v) = overrides.repetition_penalty {
        params.repetition_penalty = v;
    }
    Ok(params)
}

#[cfg(test)]
#[path = "../tests/unit/registry.rs"]
mod tests;
