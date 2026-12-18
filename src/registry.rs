//! Generation checkpoints have one dispatch table so the server and tools
//! instantiate the same concrete models. Embedding models have a different API.

/// Evaluate `body` with a local type alias for the selected language model.
/// The final arm handles embeddings and unknown checkpoint types at the caller.
/// Dispatch happens only at startup, keeping the token loop statically typed.
#[macro_export]
macro_rules! dispatch_generation_model {
    ($arch:expr, |$model:ident| $body:expr, |$other:ident| $fallback:expr $(,)?) => {{
        match $arch {
            #[cfg(target_os = "linux")]
            $crate::glimmer::ARCH => {
                type $model = $crate::glimmer::Glimmer;
                $body
            }
            #[cfg(target_os = "linux")]
            $crate::mistral5::ARCH => {
                type $model = $crate::mistral5::Nano;
                $body
            }
            "qwen4_exp" => {
                type $model = $crate::qwen4exp::Qwen4ExpModel;
                $body
            }
            $crate::glm53::config::ARCH => {
                type $model = $crate::glm53::Glm53Model;
                $body
            }
            $crate::deepseek4::config::ARCH => {
                type $model = $crate::deepseek4::Ds4Model;
                $body
            }
            $crate::qwen36::config::ARCH | $crate::qwen36::config::ARCH_DENSE => {
                type $model = $crate::qwen36::Qwen36Model;
                $body
            }
            $crate::gemma4::config::ARCH => {
                type $model = $crate::gemma4::Gemma4Model;
                $body
            }
            $crate::inkling2::config::ARCH_LOOP
            | $crate::inkling2::config::ARCH_PLAIN => {
                type $model = $crate::inkling2::Inkling2Model;
                $body
            }
            $other => $fallback,
        }
    }};
}

#[cfg(test)]
#[path = "../tests/unit/registry.rs"]
mod tests;
