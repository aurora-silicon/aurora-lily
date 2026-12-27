//! Multimodal projector (`mmproj`) configuration, tensor schema validation,
//! clamp scalars, and auto-discovery beside an EmbeddingGemma 2 text GGUF.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};

use super::schema::{DENSE_TYPES, F32};
use crate::gguf::{GgmlType, Gguf, Value};

/// Optional per-projection input/output activation clamp bounds attached to
/// `Gemma4ClippableLinear` weights in `gemma4a` GGUFs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipClamp {
    pub inp_min: f32,
    pub inp_max: f32,
    pub out_min: f32,
    pub out_max: f32,
}

impl Default for ClipClamp {
    fn default() -> Self {
        Self {
            inp_min: -f32::MAX,
            inp_max: f32::MAX,
            out_min: -f32::MAX,
            out_max: f32::MAX,
        }
    }
}

impl ClipClamp {
    /// Reads optional `*.input_{min,max}` / `*.output_{min,max}` F32 scalar
    /// tensors for `weight_name`, falling back to `[-f32::MAX, f32::MAX]`.
    pub fn from_gguf(g: &Gguf, weight_name: &str) -> Result<Self> {
        let base = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
        let read_scalar = |suffix: &str, default: f32| -> Result<f32> {
            let name = format!("{base}.{suffix}");
            let Some(info) = g.tensor(&name) else {
                return Ok(default);
            };
            ensure!(
                info.rows() == 1 && info.row_len() == 1,
                "{name} has shape {:?}, expected scalar [1]",
                info.dims
            );
            let vals = g.read_rows_f32(info, 0..1)?;
            ensure!(vals.len() == 1 && !vals[0].is_nan(), "{name} scalar is NaN");
            // Unclamped Gemma4ClippableLinear bounds are stored as +/-inf in
            // some mmproj GGUFs (e.g. MedGemma 2 E4B audio layers); map them
            // to +/-f32::MAX so `inp_active()` / `out_active()` treat them as
            // no-ops.
            Ok(vals[0].clamp(-f32::MAX, f32::MAX))
        };
        let c = Self {
            inp_min: read_scalar("input_min", -f32::MAX)?,
            inp_max: read_scalar("input_max", f32::MAX)?,
            out_min: read_scalar("output_min", -f32::MAX)?,
            out_max: read_scalar("output_max", f32::MAX)?,
        };
        ensure!(
            c.inp_min <= c.inp_max && c.out_min <= c.out_max,
            "{base} has inverted clamp bounds: {c:?}"
        );
        Ok(c)
    }

    pub fn same_inp(&self, other: &Self) -> bool {
        self.inp_min == other.inp_min && self.inp_max == other.inp_max
    }

    pub fn inp_active(&self) -> bool {
        self.inp_min > -f32::MAX || self.inp_max < f32::MAX
    }

    pub fn out_active(&self) -> bool {
        self.out_min > -f32::MAX || self.out_max < f32::MAX
    }

    pub fn is_active(&self) -> bool {
        self.inp_active() || self.out_active()
    }
}

/// Vision tower (`gemma4v`) hyperparameters read from an `mmproj` GGUF.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    pub n_layer: usize,
    pub hidden: usize,
    pub ff: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub merge_size: usize,
    pub image_size: usize,
    pub proj_dim: usize,
    pub pos_size: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    /// Whether the projector applies post-pool standardization
    /// `(pooled - v.std_bias) * v.std_scale` before pre-projection RMSNorm
    /// (MedGemma 2 / Gemma 4 26B-A4B vision tower).
    pub has_std: bool,
}

impl VisionConfig {
    pub fn from_gguf(g: &Gguf, text_hidden: usize) -> Result<Self> {
        let arch = g.architecture()?;
        ensure!(arch == "clip", "mmproj architecture {arch:?}, expected \"clip\"");
        let ptype = g.str("clip.vision.projector_type")?;
        ensure!(
            ptype == "gemma4v",
            "vision projector_type {ptype:?}, expected \"gemma4v\""
        );
        let n_layer = g.u64("clip.vision.block_count")? as usize;
        let hidden = g.u64("clip.vision.embedding_length")? as usize;
        let ff = g.u64("clip.vision.feed_forward_length")? as usize;
        let n_head = g.u64("clip.vision.attention.head_count")? as usize;
        let patch_size = g.u64("clip.vision.patch_size")? as usize;
        let merge_size =
            g.u64("clip.vision.projector.scale_factor").unwrap_or(3) as usize;
        let image_size = g.u64("clip.vision.image_size").unwrap_or(224) as usize;
        let proj_dim = g.u64("clip.vision.projection_dim")? as usize;
        let rms_eps = g.f32("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-6);
        let rope_theta = g.f32("clip.vision.rope_theta").unwrap_or(100.0);

        let image_mean = f32_triple(g, "clip.vision.image_mean", [0.0, 0.0, 0.0])?;
        let image_std = f32_triple(g, "clip.vision.image_std", [1.0, 1.0, 1.0])?;

        ensure!(n_head > 0 && hidden.is_multiple_of(n_head));
        let head_dim = hidden / n_head;
        ensure!(
            head_dim == 64 || head_dim == 72,
            "gemma4v head_dim {head_dim}, expected 64 or 72"
        );
        ensure!(
            proj_dim == text_hidden,
            "vision projection_dim {proj_dim} != text hidden {text_hidden}"
        );

        let pos = g.require("v.position_embd.weight")?;
        ensure!(
            pos.dims.len() == 3 && pos.dims[0] == hidden as u64 && pos.dims[2] == 2,
            "v.position_embd.weight has dims {:?}, expected [{hidden}, pos_size, 2]",
            pos.dims
        );
        let pos_size = pos.dims[1] as usize;
        let has_std =
            g.tensor("v.std_bias").is_some() || g.tensor("v.std_scale").is_some();

        let c = Self {
            n_layer,
            hidden,
            ff,
            n_head,
            head_dim,
            patch_size,
            merge_size,
            image_size,
            proj_dim,
            pos_size,
            rms_eps,
            rope_theta,
            image_mean,
            image_std,
            has_std,
        };
        c.validate()?;
        Ok(c)
    }

    pub fn embeddinggemma_2() -> Self {
        Self {
            n_layer: 16,
            hidden: 768,
            ff: 3072,
            n_head: 12,
            head_dim: 64,
            patch_size: 16,
            merge_size: 3,
            image_size: 224,
            proj_dim: 512,
            pos_size: 10240,
            rms_eps: 1e-6,
            rope_theta: 100.0,
            image_mean: [0.0, 0.0, 0.0],
            image_std: [1.0, 1.0, 1.0],
            has_std: false,
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.n_layer > 0 && self.n_layer <= 128,
            "vision layers {}",
            self.n_layer
        );
        ensure!(
            self.hidden > 0 && self.hidden <= 4096 && self.hidden.is_multiple_of(64),
            "vision hidden {} must be positive multiple of 64",
            self.hidden
        );
        ensure!(
            self.ff > 0 && self.ff.is_multiple_of(16),
            "vision ff {} must be positive multiple of 16",
            self.ff
        );
        ensure!(
            (self.head_dim == 64 || self.head_dim == 72)
                && self.n_head * self.head_dim == self.hidden,
            "gemma4v head_dim {} / n_head {} / hidden {}",
            self.head_dim,
            self.n_head,
            self.hidden
        );
        ensure!(self.patch_size == 16, "gemma4v patch_size {} != 16", self.patch_size);
        ensure!(self.merge_size > 0 && self.merge_size <= 8);
        ensure!(self.proj_dim > 0 && self.proj_dim.is_multiple_of(64));
        ensure!(self.pos_size > 0);
        ensure!(self.rms_eps.is_finite() && self.rms_eps > 0.0);
        ensure!(self.rope_theta.is_finite() && self.rope_theta > 1.0);
        for c in 0..3 {
            ensure!(
                self.image_mean[c].is_finite()
                    && self.image_std[c].is_finite()
                    && self.image_std[c] > 0.0
            );
        }
        Ok(())
    }

    pub fn validate_gguf(&self, g: &Gguf) -> Result<()> {
        check_tensor(
            g,
            "v.patch_embd.weight",
            &[self.patch_size, self.patch_size, 3, self.hidden],
            &[GgmlType::F32, GgmlType::Bf16, GgmlType::F16],
        )?;
        check_tensor(
            g,
            "v.position_embd.weight",
            &[self.hidden, self.pos_size, 2],
            F32,
        )?;
        if self.has_std {
            check_tensor(g, "v.std_bias", &[self.hidden], F32)?;
            check_tensor(g, "v.std_scale", &[self.hidden], F32)?;
        }
        check_tensor(
            g,
            "mm.input_projection.weight",
            &[self.hidden, self.proj_dim],
            DENSE_TYPES,
        )?;
        for il in 0..self.n_layer {
            let p = |s: &str| format!("v.blk.{il}.{s}");
            let h = self.hidden;
            check_tensor(g, &p("ln1.weight"), &[h], F32)?;
            check_tensor(g, &p("attn_q.weight"), &[h, h], DENSE_TYPES)?;
            check_tensor(g, &p("attn_k.weight"), &[h, h], DENSE_TYPES)?;
            check_tensor(g, &p("attn_v.weight"), &[h, h], DENSE_TYPES)?;
            check_tensor(g, &p("attn_out.weight"), &[h, h], DENSE_TYPES)?;
            check_tensor(g, &p("attn_q_norm.weight"), &[self.head_dim], F32)?;
            check_tensor(g, &p("attn_k_norm.weight"), &[self.head_dim], F32)?;
            check_tensor(g, &p("attn_post_norm.weight"), &[h], F32)?;
            check_tensor(g, &p("ln2.weight"), &[h], F32)?;
            check_tensor(g, &p("ffn_gate.weight"), &[h, self.ff], DENSE_TYPES)?;
            check_tensor(g, &p("ffn_up.weight"), &[h, self.ff], DENSE_TYPES)?;
            check_tensor(g, &p("ffn_down.weight"), &[self.ff, h], DENSE_TYPES)?;
            check_tensor(g, &p("ffn_post_norm.weight"), &[h], F32)?;
        }
        Ok(())
    }
}

/// Audio Conformer tower (`gemma4a`) hyperparameters read from an `mmproj` GGUF.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioConfig {
    pub n_layer: usize,
    pub hidden: usize,
    pub ff: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub n_mel: usize,
    pub conv0_ch: usize,
    pub conv1_ch: usize,
    pub out_proj_dim: usize,
    pub proj_dim: usize,
    pub rms_eps: f32,
    pub conv_kernel: usize,
    pub chunk_size: usize,
    pub max_past: usize,
    pub softcap: f32,
    pub sample_rate: usize,
    pub n_fft: usize,
    pub window_len: usize,
    pub hop_len: usize,
    pub mel_floor: f32,
    pub audio_seq_length: usize,
    pub audio_ms_per_token: usize,
}

impl AudioConfig {
    pub fn from_gguf(g: &Gguf, text_hidden: usize) -> Result<Self> {
        let arch = g.architecture()?;
        ensure!(arch == "clip", "mmproj architecture {arch:?}, expected \"clip\"");
        let ptype = g.str("clip.audio.projector_type")?;
        ensure!(
            ptype == "gemma4a",
            "audio projector_type {ptype:?}, expected \"gemma4a\""
        );
        let n_layer = g.u64("clip.audio.block_count")? as usize;
        let hidden = g.u64("clip.audio.embedding_length")? as usize;
        let ff = g.u64("clip.audio.feed_forward_length")? as usize;
        let n_head = g.u64("clip.audio.attention.head_count")? as usize;
        let n_mel = g.u64("clip.audio.num_mel_bins")? as usize;
        let proj_dim = g.u64("clip.audio.projection_dim")? as usize;
        // Upstream Gemma 4 audio GGUFs sometimes carry misconverted norm epsilon;
        // match llama.cpp (`mtmd-model.cpp`) and use 1e-6.
        let rms_eps = 1e-6f32;

        ensure!(n_head > 0 && hidden.is_multiple_of(n_head));
        let head_dim = hidden / n_head;
        ensure!(head_dim == 128, "gemma4a head_dim {head_dim}, expected 128");
        ensure!(
            proj_dim == text_hidden,
            "audio projection_dim {proj_dim} != text hidden {text_hidden}"
        );

        let c0 = g.require("a.conv1d.0.weight")?;
        ensure!(
            c0.dims.len() == 4 && c0.dims[0] == 3 && c0.dims[1] == 3 && c0.dims[2] == 1,
            "a.conv1d.0.weight dims {:?}, expected [3, 3, 1, C0]",
            c0.dims
        );
        let conv0_ch = c0.dims[3] as usize;

        let c1 = g.require("a.conv1d.1.weight")?;
        ensure!(
            c1.dims.len() == 4
                && c1.dims[0] == 3
                && c1.dims[1] == 3
                && c1.dims[2] == conv0_ch as u64,
            "a.conv1d.1.weight dims {:?}, expected [3, 3, {conv0_ch}, C1]",
            c1.dims
        );
        let conv1_ch = c1.dims[3] as usize;

        let out_proj_dim = if let Some(t) = g.tensor("a.pre_encode.out.weight") {
            ensure!(t.dims.len() == 2 && t.dims[0] == hidden as u64);
            t.dims[1] as usize
        } else {
            hidden
        };

        let conv_dw0 = g.require("a.blk.0.conv_dw.weight")?;
        ensure!(conv_dw0.dims.len() == 2 && conv_dw0.dims[1] == hidden as u64);
        let conv_kernel = conv_dw0.dims[0] as usize;

        let c = Self {
            n_layer,
            hidden,
            ff,
            n_head,
            head_dim,
            n_mel,
            conv0_ch,
            conv1_ch,
            out_proj_dim,
            proj_dim,
            rms_eps,
            conv_kernel,
            chunk_size: 12,
            max_past: 12,
            softcap: 50.0,
            sample_rate: 16_000,
            n_fft: 512,
            window_len: 320,
            hop_len: 160,
            mel_floor: 0.001,
            audio_seq_length: 750,
            audio_ms_per_token: 40,
        };
        c.validate()?;
        Ok(c)
    }

    pub fn embeddinggemma_2() -> Self {
        Self {
            n_layer: 12,
            hidden: 1024,
            ff: 4096,
            n_head: 8,
            head_dim: 128,
            n_mel: 128,
            conv0_ch: 128,
            conv1_ch: 32,
            out_proj_dim: 1536,
            proj_dim: 512,
            rms_eps: 1e-6,
            conv_kernel: 5,
            chunk_size: 12,
            max_past: 12,
            softcap: 50.0,
            sample_rate: 16_000,
            n_fft: 512,
            window_len: 320,
            hop_len: 160,
            mel_floor: 0.001,
            audio_seq_length: 750,
            audio_ms_per_token: 40,
        }
    }

    /// Frequency bins output after the two stride-2 SSCP convolutions.
    pub fn sscp_flat_dim(&self) -> usize {
        let f0 = (self.n_mel - 1) / 2 + 1;
        let f1 = (f0 - 1) / 2 + 1;
        f1 * self.conv1_ch
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.n_layer > 0 && self.n_layer <= 128,
            "audio layers {}",
            self.n_layer
        );
        ensure!(
            self.hidden > 0 && self.hidden <= 4096 && self.hidden.is_multiple_of(64),
            "audio hidden {} must be positive multiple of 64",
            self.hidden
        );
        ensure!(
            self.ff > 0 && self.ff.is_multiple_of(64),
            "audio ff {} must be positive multiple of 64",
            self.ff
        );
        ensure!(self.head_dim == 128 && self.n_head * 128 == self.hidden);
        ensure!(self.n_mel == 128, "gemma4a n_mel {} != 128", self.n_mel);
        ensure!(self.conv_kernel == 5, "gemma4a conv_kernel {} != 5", self.conv_kernel);
        ensure!(
            self.sscp_flat_dim() == self.hidden,
            "SSCP flat dim {} != hidden {}",
            self.sscp_flat_dim(),
            self.hidden
        );
        ensure!(self.out_proj_dim > 0 && self.out_proj_dim.is_multiple_of(64));
        ensure!(self.proj_dim > 0 && self.proj_dim.is_multiple_of(64));
        ensure!(self.rms_eps.is_finite() && self.rms_eps > 0.0);
        Ok(())
    }

    pub fn validate_gguf(&self, g: &Gguf) -> Result<()> {
        check_tensor(g, "a.conv1d.0.weight", &[3, 3, 1, self.conv0_ch], F32)?;
        check_tensor(g, "a.conv1d.0.norm.weight", &[self.conv0_ch], F32)?;
        check_tensor(
            g,
            "a.conv1d.1.weight",
            &[3, 3, self.conv0_ch, self.conv1_ch],
            F32,
        )?;
        check_tensor(g, "a.conv1d.1.norm.weight", &[self.conv1_ch], F32)?;
        check_tensor(
            g,
            "a.input_projection.weight",
            &[self.hidden, self.hidden],
            &[GgmlType::F32, GgmlType::Bf16, GgmlType::F16],
        )?;
        check_tensor(
            g,
            "a.pre_encode.out.weight",
            &[self.hidden, self.out_proj_dim],
            DENSE_TYPES,
        )?;
        check_tensor(g, "a.pre_encode.out.bias", &[self.out_proj_dim], F32)?;
        check_tensor(
            g,
            "mm.a.input_projection.weight",
            &[self.out_proj_dim, self.proj_dim],
            DENSE_TYPES,
        )?;
        for il in 0..self.n_layer {
            let p = |s: &str| format!("a.blk.{il}.{s}");
            let h = self.hidden;
            check_tensor(g, &p("ffn_norm.weight"), &[h], F32)?;
            check_tensor(g, &p("ffn_up.weight"), &[h, self.ff], DENSE_TYPES)?;
            check_tensor(g, &p("ffn_down.weight"), &[self.ff, h], DENSE_TYPES)?;
            check_tensor(g, &p("ffn_post_norm.weight"), &[h], F32)?;

            check_tensor(g, &p("attn_pre_norm.weight"), &[h], F32)?;
            check_tensor(g, &p("attn_q.weight"), &[h, h], DENSE_TYPES)?;
            check_tensor(g, &p("attn_k.weight"), &[h, h], DENSE_TYPES)?;
            check_tensor(g, &p("attn_v.weight"), &[h, h], DENSE_TYPES)?;
            check_tensor(g, &p("attn_k_rel.weight"), &[h, h], DENSE_TYPES)?;
            check_tensor(g, &p("attn_out.weight"), &[h, h], DENSE_TYPES)?;
            check_tensor(g, &p("attn_post_norm.weight"), &[h], F32)?;
            check_tensor(g, &p("per_dim_scale.weight"), &[self.head_dim], F32)?;

            // Note: GGUF swaps conv_norm and norm_conv relative to upstream HF names.
            check_tensor(g, &p("conv_norm.weight"), &[h], F32)?;
            check_tensor(g, &p("conv_pw1.weight"), &[h, 2 * h], DENSE_TYPES)?;
            check_tensor(g, &p("conv_dw.weight"), &[self.conv_kernel, h], F32)?;
            check_tensor(g, &p("norm_conv.weight"), &[h], F32)?;
            check_tensor(g, &p("conv_pw2.weight"), &[h, h], DENSE_TYPES)?;

            check_tensor(g, &p("ffn_norm_1.weight"), &[h], F32)?;
            check_tensor(g, &p("ffn_up_1.weight"), &[h, self.ff], DENSE_TYPES)?;
            check_tensor(g, &p("ffn_down_1.weight"), &[self.ff, h], DENSE_TYPES)?;
            check_tensor(g, &p("ffn_post_norm_1.weight"), &[h], F32)?;
            check_tensor(g, &p("ln2.weight"), &[h], F32)?;
        }
        Ok(())
    }
}

/// Combined multimodal projector metadata from one `mmproj` GGUF.
#[derive(Clone, Debug, PartialEq)]
pub struct MmProjConfig {
    pub vision: Option<VisionConfig>,
    pub audio: Option<AudioConfig>,
}

impl MmProjConfig {
    pub fn from_gguf(g: &Gguf, text_hidden: usize) -> Result<Self> {
        let arch = g.architecture()?;
        ensure!(arch == "clip", "mmproj architecture {arch:?}, expected \"clip\"");
        let has_v = match g.get("clip.has_vision_encoder") {
            Some(Value::Bool(b)) => *b,
            None => g.get("clip.vision.projector_type").is_some(),
            Some(other) => {
                anyhow::bail!("clip.has_vision_encoder is {other:?}, expected bool")
            }
        };
        let has_a = match g.get("clip.has_audio_encoder") {
            Some(Value::Bool(b)) => *b,
            None => g.get("clip.audio.projector_type").is_some(),
            Some(other) => {
                anyhow::bail!("clip.has_audio_encoder is {other:?}, expected bool")
            }
        };
        ensure!(has_v || has_a, "mmproj declares neither vision nor audio encoder");
        let vision =
            if has_v { Some(VisionConfig::from_gguf(g, text_hidden)?) } else { None };
        let audio =
            if has_a { Some(AudioConfig::from_gguf(g, text_hidden)?) } else { None };
        Ok(Self { vision, audio })
    }

    pub fn validate_gguf(&self, g: &Gguf) -> Result<()> {
        if let Some(v) = &self.vision {
            v.validate_gguf(g)?;
        }
        if let Some(a) = &self.audio {
            a.validate_gguf(g)?;
        }
        Ok(())
    }
}

/// Searches `model_path`'s parent directory for a matching `mmproj` GGUF
/// (`gemma4v` / `gemma4a`, projection_dim == `text_hidden`), preferring the same
/// quantization suffix as `model_path` (for instance `Q8_0` or `BF16`).
pub fn find_mmproj_beside(
    model_path: &Path,
    text_hidden: usize,
) -> Result<Option<PathBuf>> {
    let Some(dir) = model_path.parent() else {
        return Ok(None);
    };
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Ok(None);
    };
    let model_stem = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let quant_hint = if model_stem.contains("bf16") {
        Some("bf16")
    } else if model_stem.contains("q8_0") {
        Some("q8_0")
    } else if model_stem.contains("f16") {
        Some("f16")
    } else {
        None
    };

    let mut candidates: Vec<(u8, u64, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p == model_path || p.extension().and_then(|e| e.to_str()) != Some("gguf") {
            continue;
        }
        let Ok(g) = Gguf::open(&p) else {
            continue;
        };
        let Ok(cfg) = MmProjConfig::from_gguf(&g, text_hidden) else {
            continue;
        };
        if cfg.validate_gguf(&g).is_err() {
            continue;
        }
        let fname =
            p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        let rank = if quant_hint.is_some_and(|h| fname.contains(h)) {
            0
        } else if fname.contains("q8_0") {
            1
        } else {
            2
        };
        candidates.push((rank, g.file_len, p));
    }
    candidates.sort_by_key(|(rank, sz, _)| (*rank, *sz));
    Ok(candidates.into_iter().next().map(|(_, _, p)| p))
}

fn check_tensor(
    g: &Gguf,
    name: &str,
    dims: &[usize],
    types: &[GgmlType],
) -> Result<()> {
    let info = g.require(name)?;
    let expected_dims: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
    ensure!(
        info.dims == expected_dims,
        "{name} has dims {:?}, expected {expected_dims:?}",
        info.dims
    );
    ensure!(
        types.contains(&info.ty),
        "{name} is {:?}; expected one of {types:?}",
        info.ty
    );
    Ok(())
}

fn f32_triple(g: &Gguf, key: &str, default: [f32; 3]) -> Result<[f32; 3]> {
    let Some(val) = g.get(key) else {
        return Ok(default);
    };
    let Value::Array(arr) = val else {
        anyhow::bail!("GGUF metadata {key} is not an array");
    };
    ensure!(arr.len() >= 3, "GGUF metadata {key} has length {} < 3", arr.len());
    let mut out = [0.0f32; 3];
    for (slot, v) in out.iter_mut().zip(&arr[..3]) {
        let f = v
            .as_f32()
            .with_context(|| format!("GGUF metadata {key} entry is not a float"))?;
        ensure!(f.is_finite(), "GGUF metadata {key} contains non-finite float");
        *slot = f;
    }
    Ok(out)
}
