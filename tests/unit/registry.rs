use crate::engine::LanguageModel;

#[test]
fn aliases_dispatch_to_their_generation_engine() {
    fn id(arch: &str) -> Option<&'static str> {
        crate::dispatch_generation_model!(arch, |M| Some(M::MODEL_ID), |_other| None)
    }
    assert_eq!(id("qwen35"), Some(crate::qwen36::Qwen36Model::MODEL_ID));
    assert_eq!(id("qwen35moe"), id("qwen35"));
    assert_eq!(id("inkling2"), Some(crate::inkling2::Inkling2Model::MODEL_ID));
    assert_eq!(id("inkling2_loop"), id("inkling2"));
    for arch in ["deepseek4", "glm5-next", "qwen4_exp", "qwen4_moe", "gemma4"] {
        assert!(id(arch).is_some(), "{arch}");
    }
    assert_eq!(id("qwen4_moe"), id("qwen4_exp"));
    assert_eq!(id("muse-glimmer").is_some(), cfg!(target_os = "linux"));
    assert_eq!(id(crate::mistral5::ARCH).is_some(), cfg!(target_os = "linux"));
    assert_eq!(id(crate::embeddinggemma2::config::ARCH), None);
    assert_eq!(id(crate::mistral_embed::MODEL_TYPE), None);
    assert_eq!(id("unknown"), None);
}

#[test]
fn embedding_dispatch_is_separate_from_generation() {
    use crate::registry::EmbeddingBackend as Backend;
    assert_eq!(
        Backend::identify(crate::mistral_embed::MODEL_TYPE),
        Some(Backend::Mistral)
    );
    assert_eq!(
        Backend::identify(crate::embeddinggemma2::config::ARCH),
        Some(Backend::Gemma2)
    );
    assert_eq!(Backend::identify(crate::gemma4::config::ARCH), None);
    assert_eq!(Backend::identify("unknown"), None);
}
