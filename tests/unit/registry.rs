use crate::engine::LanguageModel;

#[test]
fn aliases_dispatch_to_their_generation_engine() {
    fn id(arch: &str) -> Option<&'static str> {
        crate::dispatch_generation_model!(arch, |M| Some(M::MODEL_ID), |_other| None)
    }
    let graph_id = Some(crate::graph_ir::GraphModel::MODEL_ID);
    for arch in [
        "qwen35",
        "qwen35moe",
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "inkling2",
        "inkling2_loop",
        "deepseek4",
        "deepseek_v4",
        "glm5-next",
        "glm5_next",
        "qwen4_exp",
        "qwen4_moe",
        "gemma4",
        "gemma4_text",
        "muse-glimmer",
        crate::mistral5::ARCH,
        crate::graph_ir::ARCH,
    ] {
        assert_eq!(id(arch), graph_id, "{arch}");
    }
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
