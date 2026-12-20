//! Gemma 4's shape, read from the GGUF metadata (`gemma4.*`) and checked
//! against what the kernels are written for (llama.cpp's
//! `llama_model_gemma4::load_arch_hparams` reads the same keys).

use std::collections::BTreeMap;

use anyhow::{Context, Result, ensure};

use crate::gguf::{Gguf, Value};

/// The GGUF architecture name.
pub const ARCH: &str = "gemma4";

/// Layers lily takes at most (Gemma 4 26B-A4B has 30): the layer tables
/// are sized from `block_count` before any tensor is read.
pub const MAX_LAYERS: usize = 256;
/// The largest vocabulary taken (the embedding's row count).
pub const MAX_VOCAB: usize = 1 << 21;
/// The widest hidden state the row kernels take.
pub const MAX_HIDDEN: usize = 4096;

#[derive(Clone, Debug)]
pub struct Config {
    pub n_layer: usize,
    pub hidden: usize,
    pub vocab: usize,
    /// Per layer: the dense (shared) MLP's width. E2B declares one a layer
    /// (`feed_forward_length` an array: 6144 for layers 0-14, 12288 for the
    /// shared-KV layers 15-34); the others one for every layer.
    pub ff: Vec<usize>,
    /// Routed experts' FFN width (0 for dense variants such as E4B).
    pub ff_expert: usize,
    /// Number of routed experts (0 for dense variants such as E4B).
    pub n_expert: usize,
    /// Routed experts active per token (0 for dense variants).
    pub n_expert_used: usize,
    /// Per-layer embedding width (`embedding_length_per_layer_input`, 0 when absent).
    pub ple_dim: usize,
    /// Trailing layers that reuse an earlier layer's KV cache (`attention.shared_kv_layers`).
    pub shared_kv_layers: usize,
    /// Per layer: index of the layer whose KV cache this layer reads (`il` when
    /// `il < n_kv_layers()`, else the last KV-owning layer with the same SWA kind).
    pub kv_source: Vec<usize>,
    pub n_head: usize,
    /// Per layer: sliding-window attention (else global).
    pub swa: Vec<bool>,
    /// Per layer: KV heads.
    pub n_head_kv: Vec<usize>,
    /// Head width of the global layers and of the sliding-window ones.
    pub head_dim: usize,
    pub head_dim_swa: usize,
    pub window: usize,
    pub rope_base: f32,
    pub rope_base_swa: f32,
    pub rms_eps: f32,
    pub softcap: f32,
    pub context_length: usize,
    pub bos: u32,
    pub eos: u32,
    /// Per layer: the RoPE pairs whose keys the K cache keeps (all of a
    /// head's, d / 2, but in a global layer whose V is its K projection
    /// and whose higher pairs do not turn: there K's other values are V's
    /// times k_norm, which attention takes from the V cache).
    pub k_rot: Vec<usize>,
}

/// A metadata reader over `meta` for the keys of architecture `arch`:
/// every number is bounded before anything is sized from it, and a key of
/// the wrong type is an error (not absent).
pub(crate) struct Meta<'a> {
    pub meta: &'a BTreeMap<String, Value>,
    pub arch: &'a str,
}

impl Meta<'_> {
    pub fn get(&self, k: &str) -> Option<&Value> {
        self.meta.get(&format!("{}.{k}", self.arch))
    }

    fn int_at(&self, k: &str, v: Option<&Value>) -> Result<u64> {
        v.with_context(|| format!("GGUF metadata {k} missing"))?
            .as_u64()
            .with_context(|| format!("GGUF metadata {k} is not a non-negative integer"))
    }

    /// `arch.k`, at most `max`.
    pub fn u(&self, k: &str, max: usize) -> Result<usize> {
        let name = format!("{}.{k}", self.arch);
        let v = self.int_at(&name, self.get(k))?;
        ensure!(v <= max as u64, "{name} is {v}, lily takes at most {max}");
        Ok(v as usize)
    }

    /// `arch.k` when present (at most `max`), else `default`.
    pub fn u_or(&self, k: &str, max: usize, default: usize) -> Result<usize> {
        if self.get(k).is_some() { self.u(k, max) } else { Ok(default) }
    }

    /// `arch.k`, a finite float.
    pub fn f(&self, k: &str) -> Result<f32> {
        let name = format!("{}.{k}", self.arch);
        let v = self
            .get(k)
            .with_context(|| format!("GGUF metadata {name} missing"))?
            .as_f32()
            .with_context(|| format!("GGUF metadata {name} is not a float"))?;
        ensure!(v.is_finite(), "{name} is {v}");
        Ok(v)
    }

    /// `arch.k`: `n` booleans.
    pub fn bools(&self, k: &str, n: usize) -> Result<Vec<bool>> {
        let name = format!("{}.{k}", self.arch);
        match self.get(k) {
            Some(Value::Array(v)) => {
                ensure!(v.len() == n, "{name} has {} entries for {n} layers", v.len());
                v.iter()
                    .map(|b| match b {
                        Value::Bool(b) => Ok(*b),
                        other => anyhow::bail!("{name} holds {other:?}"),
                    })
                    .collect()
            }
            Some(other) => anyhow::bail!("{name} is {other:?}, not an array"),
            None => anyhow::bail!("GGUF metadata {name} missing"),
        }
    }

    /// `arch.k`: one integer (at most `max`) a layer, as an array of `n` or
    /// one value for every layer.
    pub fn per_layer(&self, k: &str, n: usize, max: usize) -> Result<Vec<usize>> {
        let name = format!("{}.{k}", self.arch);
        let bounded = |x: &Value| -> Result<usize> {
            let v = self.int_at(&name, Some(x))?;
            ensure!(v <= max as u64, "{name} holds {v}, lily takes at most {max}");
            Ok(v as usize)
        };
        match self.get(k) {
            Some(Value::Array(v)) => {
                ensure!(v.len() == n, "{name} has {} entries for {n} layers", v.len());
                v.iter().map(bounded).collect()
            }
            Some(x) => Ok(vec![bounded(x)?; n]),
            None => anyhow::bail!("GGUF metadata {name} missing"),
        }
    }

    /// Refuses `arch.k` unless absent or `neutral` (semantics lily's graph
    /// does not implement).
    pub fn refuse_float(&self, k: &str, neutral: &[f32]) -> Result<()> {
        if self.get(k).is_some() {
            let v = self.f(k)?;
            ensure!(neutral.contains(&v), "{}.{k} {v} is not supported", self.arch);
        }
        Ok(())
    }

    /// Refuses `arch.k` unless absent or `neutral`.
    pub fn refuse_int(&self, k: &str, neutral: u64) -> Result<()> {
        if let Some(v) = self.get(k) {
            let name = format!("{}.{k}", self.arch);
            let v = self.int_at(&name, Some(v))?;
            ensure!(v == neutral, "{name} {v} is not supported");
        }
        Ok(())
    }
}

/// A token id from `tokenizer.ggml.{k}`.
pub(crate) fn token_id(meta: &BTreeMap<String, Value>, k: &str) -> Result<u32> {
    let k = format!("tokenizer.ggml.{k}");
    let v = meta
        .get(&k)
        .with_context(|| format!("GGUF metadata {k} missing"))?
        .as_u64()
        .with_context(|| format!("GGUF metadata {k} is not a non-negative integer"))?;
    u32::try_from(v).with_context(|| format!("{k} {v} is not a token id"))
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let embd = g.require("token_embd.weight")?;
        ensure!(embd.dims.len() == 2, "token_embd.weight is not a matrix");
        let mut c = Self::from_metadata(&g.metadata, embd.dims[1])?;
        c.k_rot = k_rot_pairs(g, &c)?;
        c.validate()?;
        Ok(c)
    }

    /// The shape from a GGUF's metadata and the embedding's row count (the
    /// vocabulary; the tokenizer's list must have as many entries).
    /// Metadata lily's graph does not implement (RoPE scaling, attention
    /// scaling) is refused rather than ignored.
    pub fn from_metadata(meta: &BTreeMap<String, Value>, vocab: u64) -> Result<Self> {
        let arch = meta.get("general.architecture").and_then(Value::as_str);
        ensure!(arch == Some(ARCH), "GGUF architecture {arch:?}, expected {ARCH:?}");
        let m = Meta { meta, arch: ARCH };
        ensure!(vocab <= MAX_VOCAB as u64, "a vocabulary of {vocab} tokens");
        if let Some(t) = meta.get("tokenizer.ggml.tokens") {
            let Value::Array(t) = t else {
                anyhow::bail!("tokenizer.ggml.tokens is not an array")
            };
            ensure!(
                t.len() as u64 == vocab,
                "{} tokenizer tokens for an embedding of {vocab} rows",
                t.len()
            );
        }
        let n_layer = m.u("block_count", MAX_LAYERS)?;
        ensure!(n_layer > 0, "{ARCH}.block_count is 0");
        let swa = m.bools("attention.sliding_window_pattern", n_layer)?;
        let n_head_kv = m.per_layer("attention.head_count_kv", n_layer, 1024)?;
        // Semantics the graph does not implement.
        if let Some(v) = m.get("rope.scaling.type") {
            ensure!(
                v.as_str() == Some("none"),
                "{ARCH}.rope.scaling.type {v:?} is not supported"
            );
        }
        m.refuse_float("rope.scaling.factor", &[0.0, 1.0])?;
        m.refuse_float("attention.scale", &[0.0, 1.0])?;
        m.refuse_float("expert_weights_scale", &[0.0, 1.0])?;
        // LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX.
        m.refuse_int("expert_gating_func", 1)?;
        let ple_dim = m.u_or("embedding_length_per_layer_input", 1024, 0)?;
        let shared_kv_layers = m.u_or("attention.shared_kv_layers", n_layer, 0)?;
        let kv_source = resolve_kv_source(n_layer, shared_kv_layers, &swa)?;
        let n_expert = m.u_or("expert_count", 1 << 12, 0)?;
        let n_expert_used = m.u_or("expert_used_count", 1 << 12, 0)?;
        let ff_expert = m.u_or("expert_feed_forward_length", 1 << 16, 0)?;
        let mut c = Self {
            n_layer,
            hidden: m.u("embedding_length", MAX_HIDDEN)?,
            vocab: vocab as usize,
            ff: m.per_layer("feed_forward_length", n_layer, 1 << 16)?,
            ff_expert,
            n_expert,
            n_expert_used,
            ple_dim,
            shared_kv_layers,
            kv_source,
            n_head: m.u("attention.head_count", 1024)?,
            swa,
            n_head_kv,
            head_dim: m.u("attention.key_length", 1 << 12)?,
            head_dim_swa: m.u("attention.key_length_swa", 1 << 12)?,
            window: m.u("attention.sliding_window", 1 << 20)?,
            rope_base: m.f("rope.freq_base")?,
            rope_base_swa: m.f("rope.freq_base_swa")?,
            rms_eps: m.f("attention.layer_norm_rms_epsilon")?,
            softcap: if m.get("final_logit_softcapping").is_some() {
                m.f("final_logit_softcapping")?
            } else {
                0.0
            },
            context_length: m.u("context_length", 1 << 30)?,
            bos: token_id(meta, "bos_token_id")?,
            eos: token_id(meta, "eos_token_id")?,
            k_rot: Vec::new(),
        };
        c.k_rot = (0..n_layer).map(|il| c.head_dim_of(il) / 2).collect();
        ensure!(
            m.u("attention.value_length", 1 << 12)? == c.head_dim
                && m.u("attention.value_length_swa", 1 << 12)? == c.head_dim_swa,
            "key and value widths differ"
        );
        ensure!(
            m.u("rope.dimension_count", 1 << 12)? == c.head_dim
                && m.u_or("rope.dimension_count_swa", 1 << 12, c.head_dim_swa)?
                    == c.head_dim_swa,
            "partial RoPE dimension counts (lily rotates whole heads, the \
             global layers' partial rotation through rope_freqs)"
        );
        c.validate()?;
        Ok(c)
    }

    /// Gemma 4 26B-A4B's shape as its GGUFs declare it (tests build
    /// variants from it).
    pub fn gemma4_26b_a4b() -> Self {
        let swa: Vec<bool> = (0..30).map(|il| il % 6 != 5).collect();
        Self {
            n_layer: 30,
            hidden: 2816,
            vocab: 262144,
            ff: vec![2112; 30],
            ff_expert: 704,
            n_expert: 128,
            n_expert_used: 8,
            ple_dim: 0,
            shared_kv_layers: 0,
            kv_source: (0..30).collect(),
            n_head: 16,
            n_head_kv: swa.iter().map(|&s| if s { 8 } else { 2 }).collect(),
            swa,
            head_dim: 512,
            head_dim_swa: 256,
            window: 1024,
            rope_base: 1e6,
            rope_base_swa: 1e4,
            rms_eps: 1e-6,
            softcap: 30.0,
            context_length: 262144,
            bos: 2,
            eos: 106,
            // Whole heads: from_gguf narrows it from the tensors.
            k_rot: (0..30).map(|il| if il % 6 != 5 { 128 } else { 256 }).collect(),
        }
    }

    /// Gemma 4 / MedGemma 2 E4B's shape (dense + PLE + 18 shared KV layers).
    pub fn gemma4_e4b() -> Self {
        let n_layer = 42;
        let shared_kv_layers = 18;
        let n_kv = n_layer - shared_kv_layers;
        let swa: Vec<bool> = (0..n_layer).map(|il| il % 6 != 5).collect();
        let kv_source = (0..n_layer)
            .map(|il| {
                if il < n_kv {
                    il
                } else if swa[il] {
                    22
                } else {
                    23
                }
            })
            .collect();
        Self {
            n_layer,
            hidden: 2560,
            vocab: 262144,
            ff: vec![10240; n_layer],
            ff_expert: 0,
            n_expert: 0,
            n_expert_used: 0,
            ple_dim: 256,
            shared_kv_layers,
            kv_source,
            n_head: 8,
            n_head_kv: vec![2; n_layer],
            swa,
            head_dim: 512,
            head_dim_swa: 256,
            window: 512,
            rope_base: 1e6,
            rope_base_swa: 1e4,
            rms_eps: 1e-6,
            softcap: 30.0,
            context_length: 131072,
            bos: 2,
            eos: 1,
            k_rot: (0..n_layer).map(|il| if il % 6 != 5 { 128 } else { 256 }).collect(),
        }
    }

    /// Parses Gemma 4's shape from a HuggingFace / MLX `config.json` directory.
    pub fn from_hf_dir(dir: &std::path::Path) -> Result<Self> {
        Ok(super::mlx::parse_hf_dir(dir)?.cfg)
    }

    /// The shapes the kernels take, checked before anything is mapped.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (1..=MAX_LAYERS).contains(&self.n_layer)
                && self.swa.len() == self.n_layer
                && self.n_head_kv.len() == self.n_layer
                && self.k_rot.len() == self.n_layer
                && self.kv_source.len() == self.n_layer
                && self.ff.len() == self.n_layer,
            "{} layers, {} sliding-window flags, {} KV head counts, {} kv_source entries, \
             {} feed_forward_length entries",
            self.n_layer,
            self.swa.len(),
            self.n_head_kv.len(),
            self.kv_source.len(),
            self.ff.len()
        );
        ensure!(
            self.shared_kv_layers < self.n_layer,
            "attention.shared_kv_layers {} >= block_count {}",
            self.shared_kv_layers,
            self.n_layer
        );
        let n_kv = self.n_kv_layers();
        for il in 0..self.n_layer {
            let half = self.head_dim_of(il) / 2;
            let r = self.k_rot[il];
            ensure!(
                r == half || (r > 0 && r < half && r.is_multiple_of(64)),
                "layer {il}: a K cache of {r} RoPE pairs of {half}"
            );
            let src = self.kv_source[il];
            if il < n_kv {
                ensure!(src == il, "layer {il}: kv_source {src} != {il}");
            } else {
                ensure!(
                    src < n_kv
                        && self.swa[src] == self.swa[il]
                        && self.n_head_kv[src] == self.n_head_kv[il]
                        && self.k_rot[src] == self.k_rot[il],
                    "layer {il}: invalid shared KV source {src}"
                );
            }
        }
        ensure!(
            (1..=MAX_VOCAB).contains(&self.vocab),
            "a vocabulary of {}",
            self.vocab
        );
        // Row kernels: a thread per 4 values, at most 4096; the GEMVs and
        // GEMMs take whole 256-value blocks; the grouped experts 64-row
        // tiles.
        ensure!(
            (256..=MAX_HIDDEN).contains(&self.hidden)
                && self.hidden.is_multiple_of(256),
            "embedding_length {} (lily takes multiples of 256 up to {MAX_HIDDEN})",
            self.hidden
        );
        ensure!(
            self.ple_dim == 0
                || ((256..=1024).contains(&self.ple_dim)
                    && self.ple_dim.is_multiple_of(256)),
            "embedding_length_per_layer_input {} (lily takes 0 or multiples of 256 up to 1024)",
            self.ple_dim
        );
        for (il, &ff) in self.ff.iter().enumerate() {
            ensure!(
                ff > 0 && ff.is_multiple_of(64),
                "layer {il}: feed_forward_length {ff} (the prompt GEMM's down projection takes multiples of 64)"
            );
        }
        if self.n_expert == 0 {
            ensure!(
                self.n_expert_used == 0 && self.ff_expert == 0,
                "dense model (expert_count=0) with expert_used_count={} / expert_feed_forward_length={}",
                self.n_expert_used,
                self.ff_expert
            );
        } else {
            // The decode down kernel reads IQ4_NL in pairs of 32-value blocks,
            // the grouped GEMMs 64-row tiles.
            ensure!(
                self.ff_expert > 0 && self.ff_expert.is_multiple_of(64),
                "expert_feed_forward_length {} (lily takes multiples of 64)",
                self.ff_expert
            );
            // The router: 8 experts a lane of one subgroup, at most 32 picks;
            // the grouped experts take a power of two used.
            ensure!(
                (1..=256).contains(&self.n_expert)
                    && self.n_expert_used.is_power_of_two()
                    && self.n_expert_used <= 32
                    && self.n_expert_used <= self.n_expert,
                "{} experts, {} used (lily takes a power of two up to 32 of at most 256)",
                self.n_expert,
                self.n_expert_used
            );
        }
        ensure!(
            [256, 512].contains(&self.head_dim)
                && [256, 512].contains(&self.head_dim_swa),
            "head widths {} / {} (the kernels take 256 and 512)",
            self.head_dim,
            self.head_dim_swa
        );
        // Attention: two query heads a subgroup, of one KV head.
        ensure!(self.n_head > 0 && self.n_head <= 128, "{} query heads", self.n_head);
        for il in 0..self.n_layer {
            let kv = self.n_head_kv[il];
            ensure!(
                kv > 0
                    && self.n_head.is_multiple_of(kv)
                    && (self.n_head / kv).is_multiple_of(2),
                "layer {il}: {} heads over {kv} KV heads (lily takes an even group)",
                self.n_head
            );
        }
        ensure!(
            self.swa[..n_kv].iter().any(|&s| !s),
            "no global layer (the draft model and the head read the last one)"
        );
        ensure!(
            (1..=1 << 16).contains(&self.window),
            "sliding window of {}",
            self.window
        );
        for (name, base) in [
            ("rope.freq_base", self.rope_base),
            ("rope.freq_base_swa", self.rope_base_swa),
        ] {
            ensure!(base.is_finite() && base > 1.0, "{name} {base}");
        }
        ensure!(
            self.rms_eps.is_finite() && self.rms_eps > 0.0 && self.rms_eps < 1.0,
            "rms epsilon {}",
            self.rms_eps
        );
        ensure!(
            self.softcap.is_finite() && self.softcap >= 0.0,
            "final_logit_softcapping {}",
            self.softcap
        );
        ensure!(self.context_length > 0, "context_length 0");
        for (name, id) in [("bos", self.bos), ("eos", self.eos)] {
            ensure!(
                (id as usize) < self.vocab,
                "{name} token {id} is outside the vocabulary of {}",
                self.vocab
            );
        }
        Ok(())
    }

    /// True when the model has routed MoE layers (26B-A4B); false for dense variants (E4B).
    pub fn is_moe(&self) -> bool {
        self.n_expert > 0
    }

    /// True when the model has Per-Layer Embeddings (E4B / E2B).
    pub fn has_ple(&self) -> bool {
        self.ple_dim > 0
    }

    /// Number of leading layers that own a KV cache (`n_layer - shared_kv_layers`).
    pub fn n_kv_layers(&self) -> usize {
        self.n_layer - self.shared_kv_layers
    }

    /// True when layer `il` computes and stores its own K/V cache.
    pub fn has_kv(&self, il: usize) -> bool {
        il < self.n_kv_layers()
    }

    /// The layer whose caches a draft model's sliding-window (or global)
    /// layers read: the last KV-owning layer of that kind, if any.
    pub fn last_kv_layer(&self, swa: bool) -> Option<usize> {
        (0..self.n_kv_layers()).rev().find(|&il| self.swa[il] == swa)
    }

    /// True when vision image spans use non-causal attention on SWA layers
    /// (`use_bidirectional_attention == "vision"` in Gemma 4 26B-A4B / 31B;
    /// E2B/E4B are always causal).
    pub fn vision_non_causal(&self) -> bool {
        !self.has_ple() && self.hidden != 1536 && self.hidden != 2560
    }

    /// Head width of layer `il`.
    pub fn head_dim_of(&self, il: usize) -> usize {
        if self.swa[il] { self.head_dim_swa } else { self.head_dim }
    }

    /// The RoPE base of layer `il`.
    pub fn rope_base_of(&self, il: usize) -> f32 {
        if self.swa[il] { self.rope_base_swa } else { self.rope_base }
    }

    /// Query width (all heads) of layer `il`.
    pub fn q_width(&self, il: usize) -> usize {
        self.n_head * self.head_dim_of(il)
    }

    /// K (or V) width of layer `il`.
    pub fn kv_width(&self, il: usize) -> usize {
        self.n_head_kv[il] * self.head_dim_of(il)
    }

    /// The K cache's values a position of layer `il` (its turning pairs'
    /// keys, [`Config::k_rot`]).
    pub fn k_cache_width(&self, il: usize) -> usize {
        self.n_head_kv[il] * 2 * self.k_rot[il]
    }

    /// The dense MLP's width in layer `il`.
    pub fn ff_of(&self, il: usize) -> usize {
        self.ff[il]
    }

    /// The widest dense MLP (the scratch's gate, up, int8 and bfloat16
    /// input rows hold a row of it).
    pub fn max_ff(&self) -> usize {
        self.ff.iter().copied().max().unwrap_or(0)
    }

    /// The widest query projection.
    pub fn max_q_width(&self) -> usize {
        (0..self.n_layer).map(|il| self.q_width(il)).max().unwrap_or(0)
    }

    /// The widest K projection.
    pub fn max_kv_width(&self) -> usize {
        (0..self.n_layer).map(|il| self.kv_width(il)).max().unwrap_or(0)
    }
}

/// Resolves each layer's KV cache owner (`il` for KV-owning layers, or the
/// last earlier KV-owning layer of the same attention kind for shared-KV layers).
pub(crate) fn resolve_kv_source(
    n_layer: usize,
    shared_kv_layers: usize,
    swa: &[bool],
) -> Result<Vec<usize>> {
    ensure!(
        shared_kv_layers < n_layer,
        "{ARCH}.attention.shared_kv_layers {shared_kv_layers} >= block_count {n_layer}"
    );
    let n_kv = n_layer - shared_kv_layers;
    let mut kv_source = Vec::with_capacity(n_layer);
    for il in 0..n_layer {
        if il < n_kv {
            kv_source.push(il);
        } else {
            let src =
                (0..n_kv).rev().find(|&j| swa[j] == swa[il]).with_context(|| {
                    format!("layer {il}: no earlier KV layer with swa={}", swa[il])
                })?;
            kv_source.push(src);
        }
    }
    Ok(kv_source)
}

/// [`Config::k_rot`] of each layer of the model in `g` ([`k_rot_of`] with
/// the file's rope_freqs and whether the layer has its own V projection).
fn k_rot_pairs(g: &Gguf, c: &Config) -> Result<Vec<usize>> {
    let ff = match g.tensor("rope_freqs.weight") {
        Some(t)
            if t.ty == crate::gguf::GgmlType::F32
                && t.row_len() == c.head_dim / 2
                && t.rows() == 1 =>
        {
            Some(g.read_rows_f32(t, 0..1)?)
        }
        _ => None,
    };
    let mut out = Vec::with_capacity(c.n_layer);
    for il in 0..c.n_layer {
        if c.has_kv(il) {
            let own_v = g.tensor(&format!("blk.{il}.attn_v.weight")).is_some();
            let ff = ff.as_deref().filter(|_| !c.swa[il] && !own_v);
            out.push(k_rot_of(c.head_dim_of(il), ff));
        } else {
            out.push(out[c.kv_source[il]]);
        }
    }
    Ok(out)
}

/// The RoPE pairs a K cache keeps for a head of `d` values: with `ff`, the
/// frequency factors of a layer whose V is its K projection, the pairs
/// before a suffix that does not turn (a factor of 1e20 or more, as the
/// qkv kernel takes it), when there is at least one and the count is a
/// multiple of 64 (the prompt attention's 64-value steps); else all
/// `d / 2`.
pub(crate) fn k_rot_of(d: usize, ff: Option<&[f32]>) -> usize {
    let half = d / 2;
    let Some(ff) = ff.filter(|f| f.len() == half) else { return half };
    let still = |f: f32| f >= 1e20 || f.is_nan();
    let r = ff.iter().position(|&f| still(f)).unwrap_or(half);
    let rest_still = ff[r..].iter().all(|&f| still(f));
    if r > 0 && r < half && r.is_multiple_of(64) && rest_still { r } else { half }
}

#[cfg(test)]
#[path = "../../tests/unit/gemma4/config.rs"]
mod tests;
