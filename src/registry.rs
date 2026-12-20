//! One table drives static dispatch, checkpoint conformance and the bench matrix.
//! Embedding models have a different API.

/// Embedding engines have separate preprocessing, worker and shutdown
/// requirements. Keep their startup dispatch disjoint from generation.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EmbeddingBackend {
    Gemma2,
    Mistral,
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
impl EmbeddingBackend {
    pub(crate) fn identify(arch: &str) -> Option<Self> {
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
            qwen4exp, $crate::qwen4exp::Qwen4ExpModel, "LILY_MODEL_DIR_FLASH", true,
                "qwen4_exp" | "qwen4_moe",
            qwen36, $crate::qwen36::Qwen36Model, "LILY_QWEN36_GGUF", true,
                $crate::qwen36::config::ARCH | $crate::qwen36::config::ARCH_DENSE,
            gemma4, $crate::gemma4::Gemma4Model, "LILY_GEMMA4_GGUF", true,
                $crate::gemma4::config::ARCH,
            glm53, $crate::glm53::Glm53Model, "LILY_GLM53_GGUF", true,
                $crate::glm53::config::ARCH,
            deepseek4, $crate::deepseek4::Ds4Model, "LILY_DS4_GGUF", true,
                $crate::deepseek4::config::ARCH,
            inkling2, $crate::inkling2::Inkling2Model, "LILY_INKLING2_GGUF", true,
                $crate::inkling2::config::ARCH_LOOP | $crate::inkling2::config::ARCH_PLAIN,
            #[cfg(target_os = "linux")]
            mistral5, $crate::mistral5::Nano, "LILY_MISTRAL5_DIR", true,
                $crate::mistral5::ARCH,
            #[cfg(target_os = "linux")]
            glimmer, $crate::glimmer::Glimmer, "LILY_GLIMMER_GGUF", true,
                $crate::glimmer::ARCH,
            graph_ir, $crate::graph_ir::GraphModel, "LILY_GRAPH_IR_DIR", false,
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

#[cfg(test)]
#[path = "../tests/unit/registry.rs"]
mod tests;
