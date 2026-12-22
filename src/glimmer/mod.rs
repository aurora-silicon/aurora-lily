//! Muse Glimmer 1.5 30B shared geometry constants and vision tower.
//! Execution runs through [`crate::graph_ir`].

pub(crate) mod vision;
#[cfg(target_os = "linux")]
mod vision_ane;

pub const ARCH: &str = "muse-glimmer";
pub(crate) const VOCAB: usize = 202048;
pub(crate) const STOPS: [u32; 2] = [200001, 200008];
pub(crate) const H: usize = 6656;
