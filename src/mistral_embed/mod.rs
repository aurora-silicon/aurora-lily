//! Mistral Multimodal Embed (`mistralai/Mistral-Multimodal-Embed-1B`, codename
//! Clipstral): unified 1 024-dimensional embeddings for multilingual text,
//! native-resolution images, and video clips.

#[cfg(target_os = "linux")]
pub mod ane;
pub mod config;
pub mod model;
pub mod preprocess;
pub mod reference;
pub mod tokenizer;

pub use config::{Config, MODEL_TYPE, PreprocessDefaults, TransformKind};
pub use model::MistralEmbedModel;
pub use preprocess::{
    ImagePreprocessOptions, PreprocessedImage, PreprocessedVideo, decode_video_bytes,
    decode_video_file, preprocess_image_batch, preprocess_image_bytes, preprocess_rgb,
    preprocess_video_frames,
};
pub use tokenizer::EmbedTokenizer;

#[cfg(test)]
#[path = "../../tests/unit/mistral_embed.rs"]
mod tests;
