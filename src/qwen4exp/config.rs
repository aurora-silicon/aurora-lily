//! HF `config.json` parsing for Qwen3.8-Flash-Next, Qwen's `qwen4_exp` preview
//! architecture, as written by `tools/convert/convert_qwen38_flash_next.py`
//! (see `docs/qwen38-flash-next-checkpoint-format.md`). The file is a
//! multimodal wrapper; lily reads `text_config`, the converter's `lily`
//! block, and `vision_config` plus the vision token ids when the converter
//! kept the tower (`lily.vision` says so; a conversion without it strips them).

use std::path::Path;

use anyhow::{Context as _, Result, ensure};
use serde::Deserialize;

pub use crate::config::{EosTokenIds, LayerType, QuantizationConfig};

/// Activation applied to the Gated DeltaNet output gate.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GateAct {
    Silu,
    Sigmoid,
}

/// Safetensors checkpoint layout for [`Qwen4ExpConfig`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum CheckpointLayout {
    /// Lily's converted `qwen4_exp-affine-v1` schema (`model.language_model.*`,
    /// `mlp.experts.*`, `ngram_embedding.shard_*`, `lily` config block).
    #[default]
    Lily,
    /// oMLX / mlx-community `qwen4_moe` or `qwen4_exp` affine schema
    /// (`language_model.model.*`, `mlp.switch_mlp.*`, `ngram_embedding.shards.*`,
    /// no `lily` config block).
    Omlx,
}

#[derive(Deserialize, Debug)]
pub struct RopeParameters {
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
    /// Multimodal RoPE: rotary pairs per (temporal, height, width) axis. For
    /// text-only prompts all three axes carry the same position, so the
    /// engine's scalar RoPE is exact; an image makes the axes differ.
    #[serde(default)]
    pub mrope_section: Option<Vec<usize>>,
    /// Interleaved assignment of pairs to axes (pair `i` takes axis `i % 3`
    /// within each section's budget), as opposed to contiguous sections.
    #[serde(default)]
    pub mrope_interleaved: Option<bool>,
}

/// The vision tower the converter keeps in bf16 (`docs/architecture.md`,
/// "The vision tower"; `tools/reference/VISION.md` for what each field means for the
/// compute). Present only when the checkpoint carries the tensors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionConfig {
    /// Transformer blocks.
    pub depth: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    /// Pixels per patch side.
    pub patch_size: usize,
    /// Frames folded into one patch row (a still image is copied twice).
    pub temporal_patch_size: usize,
    /// Patches folded per side into one language token by the merger.
    pub spatial_merge_size: usize,
    pub in_channels: usize,
    /// Rows of the learned position table (a square grid).
    pub num_position_embeddings: usize,
    /// Merger output width: the language model's hidden size.
    pub out_hidden_size: usize,
    pub hidden_act: String,
    /// Blocks whose states are injected into later text layers (empty here).
    pub deepstack_visual_indexes: Vec<usize>,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    /// Tensors under `model.visual.` the converter copied.
    pub tensors: usize,
}

impl VisionConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// Input width of the patch embedding: one patch row of pixels.
    pub fn patch_dim(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    /// Input width of the merger: one merge block of hidden states.
    pub fn merge_dim(&self) -> usize {
        self.hidden_size * self.spatial_merge_size * self.spatial_merge_size
    }

    /// Tensor count the tower's structure implies: patch embedding weight and
    /// bias, the position table, twelve per block, six in the merger.
    pub fn expected_tensors(&self) -> usize {
        3 + 12 * self.depth + 6
    }

    /// Checks that the tower's own hyperparameters match what lily's vision
    /// path implements, against a language model of width `text_hidden`.
    pub(crate) fn validate(&self, text_hidden: usize) -> Result<()> {
        ensure!(
            self.hidden_act == "gelu_pytorch_tanh",
            "vision_config.hidden_act {:?} is not supported (lily implements gelu_pytorch_tanh)",
            self.hidden_act
        );
        ensure!(
            self.deepstack_visual_indexes.is_empty(),
            "vision_config.deepstack_visual_indexes {:?} is not supported (lily injects \
             vision features only at the placeholder rows)",
            self.deepstack_visual_indexes
        );
        ensure!(
            self.out_hidden_size == text_hidden,
            "vision_config.out_hidden_size {} != text hidden_size {text_hidden}",
            self.out_hidden_size
        );
        ensure!(
            self.spatial_merge_size == 2,
            "vision_config.spatial_merge_size {} is not supported (lily merges 2 x 2)",
            self.spatial_merge_size
        );
        ensure!(
            self.temporal_patch_size == 2,
            "vision_config.temporal_patch_size {} is not supported (lily folds 2 frames)",
            self.temporal_patch_size
        );
        ensure!(
            self.patch_size > 0,
            "vision_config.patch_size {} must be positive",
            self.patch_size
        );
        ensure!(
            self.depth > 0
                && self.num_heads > 0
                && self.hidden_size.is_multiple_of(self.num_heads)
                && self.head_dim().is_multiple_of(2),
            "vision_config.hidden_size {} / num_heads {} is not an even head dim",
            self.hidden_size,
            self.num_heads
        );
        ensure!(
            self.hidden_size <= self.intermediate_size,
            "vision_config.hidden_size {} > intermediate_size {} (merger does not fit MLP scratch)",
            self.hidden_size,
            self.intermediate_size
        );
        let side = (self.num_position_embeddings as f64).sqrt() as usize;
        ensure!(
            side > 0 && side * side == self.num_position_embeddings,
            "vision_config.num_position_embeddings {} is not a square grid",
            self.num_position_embeddings
        );
        ensure!(
            self.tensors == self.expected_tensors(),
            "lily.vision.tensors {} != {} implied by vision_config.depth {}",
            self.tensors,
            self.expected_tensors(),
            self.depth
        );
        Ok(())
    }
}

/// The multi-token-prediction draft head the converter appends with
/// `--mtp-only`: `layers` trunk-style blocks (Qwen3.8 ships one, a full
/// attention block) fed by the trunk's wide residual and the next token's
/// embedding, ending in its own stream mixer before the shared LM head.
#[derive(Clone, Copy, Debug)]
pub struct MtpConfig {
    pub layers: usize,
    pub rope_theta: f32,
}

/// Qwen Sparse Attention indexer: `n_heads` query heads score one shared key
/// head per compressed block; the `budget / compress_ratio` best blocks plus
/// the incomplete tail block are attended.
#[derive(Clone, Copy, Debug)]
pub struct IndexerConfig {
    pub n_heads: usize,
    pub head_dim: usize,
    pub budget: usize,
    pub compress_ratio: usize,
}

impl IndexerConfig {
    /// Blocks kept per query.
    pub fn block_topk(&self) -> usize {
        self.budget / self.compress_ratio
    }

    /// Longest context whose attention is provably dense: every complete block
    /// fits the budget, so the selection is the whole causal window.
    pub fn dense_limit(&self) -> usize {
        self.budget + self.compress_ratio - 1
    }
}

/// Per-Layer (n-gram) Embedding hyper-parameters and the hashing constants the
/// converter copied out of the checkpoint.
#[derive(Clone, Debug)]
pub struct PleConfig {
    /// Zero-based decoder layer carrying the PLE module.
    pub layer: usize,
    pub embed_dim: usize,
    pub conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    /// Segment separator for the n-gram context (the text config's eos id).
    pub eos_token_id: u32,
    /// Odd 63-bit multipliers, one per n-gram position.
    pub layer_multipliers: Vec<u64>,
    /// Prime table size per hashed head.
    pub head_vocab_sizes: Vec<u64>,
    /// Row offset of each head's slice of the shared table.
    pub head_offsets: Vec<u64>,
    /// Row count of the concatenated table (padded).
    pub padded_vocab_size: usize,
    /// Checkpoint shards the table is split into along its rows.
    pub table_shards: usize,
    pub quantization: QuantizationConfig,
}

impl PleConfig {
    pub fn ngram_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    pub fn head_dim(&self) -> usize {
        self.embed_dim / self.ngram_heads()
    }

    /// Tokens of context the dilated conv keeps: `(K - 1) * dilation`.
    pub fn conv_state_len(&self) -> usize {
        (self.conv_kernel_size - 1) * self.ngram_size
    }
}

#[derive(Deserialize, Debug)]
struct RopeParametersJson {
    rope_theta: f32,
    #[serde(default)]
    partial_rotary_factor: Option<f32>,
    #[serde(default)]
    mrope_section: Option<Vec<usize>>,
    #[serde(default)]
    mrope_interleaved: Option<bool>,
}

#[derive(Deserialize, Debug)]
struct TextMtpJson {
    num_hidden_layers: usize,
    #[serde(default)]
    layer_types: Vec<LayerType>,
    rope_theta: f32,
}

#[derive(Deserialize, Debug)]
struct TextConfigJson {
    hidden_size: usize,
    num_hidden_layers: usize,
    layer_types: Vec<LayerType>,
    vocab_size: usize,
    rms_norm_eps: f32,
    #[serde(default)]
    max_position_embeddings: usize,
    #[serde(default)]
    tie_word_embeddings: Option<bool>,
    #[serde(default)]
    eos_token_id: Option<EosTokenIds>,
    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,
    #[serde(default = "default_true")]
    norm_topk_prob: bool,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    #[serde(default)]
    partial_rotary_factor: Option<f32>,
    rope_parameters: RopeParametersJson,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_conv_kernel_dim: usize,
    #[serde(default)]
    output_gate_type: Option<String>,
    #[serde(default)]
    hidden_act: Option<String>,
    hc_count: usize,
    hc_lowrank: usize,
    #[serde(default)]
    ple_layer_ids: Vec<usize>,
    #[serde(default)]
    ple_embed_dim: Option<usize>,
    #[serde(default = "default_ple_conv")]
    ple_conv_kernel_size: usize,
    #[serde(default = "default_ngram_size")]
    ngram_size: usize,
    #[serde(default = "default_heads_per_ngram")]
    heads_per_ngram: usize,
    #[serde(default = "default_split_ngram_parts")]
    split_ngram_parts: usize,
    indexer_n_heads: usize,
    #[serde(default = "default_one")]
    indexer_kv_heads: usize,
    indexer_head_dim: usize,
    indexer_budget: usize,
    indexer_compress_ratio: usize,
    #[serde(default)]
    mtp: Option<TextMtpJson>,
}

fn default_one() -> usize {
    1
}

fn default_true() -> bool {
    true
}
fn default_ple_conv() -> usize {
    4
}
fn default_ngram_size() -> usize {
    3
}
fn default_heads_per_ngram() -> usize {
    8
}
fn default_split_ngram_parts() -> usize {
    512
}

#[derive(Deserialize)]
struct QuantJson {
    bits: usize,
    group_size: usize,
}

#[derive(Deserialize)]
struct QuantBlockJson {
    default: QuantJson,
    ngram_embedding: QuantJson,
    /// The converter's `--q8-dense`: the `attn`, `gdn`, `shared` and `head`
    /// groups are 8-bit. Absent in every checkpoint written without it.
    #[serde(default)]
    q8_dense: bool,
    /// The converter's `--q8-embed`: the `embed` group is 8-bit.
    #[serde(default)]
    q8_embed: bool,
    /// The converter's `--q8 GROUPS` for a set the two flags above cannot
    /// spell; a config carries either this list or the flags, never both.
    #[serde(default)]
    q8_groups: Option<Vec<String>>,
    /// The converter's `--draft-q4`: the draft head's own projections stay
    /// 4-bit whatever the trunk's groups, and an 8-bit `lm_head` gets a 4-bit
    /// copy for the head's logits (`mtp.lm_head`). Absent in every
    /// checkpoint written without it.
    #[serde(default)]
    draft_q4: bool,
}

/// A set of projections a conversion may store at Q8 group 64 instead of
/// Q4 (`lily.quantization`, the converter's `--q8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q8Group {
    /// Attention `q/k/v/o_proj`, in the trunk and in the draft head
    /// (unless `draft_q4` keeps the head's 4-bit).
    Attn,
    /// The Gated DeltaNet `in_proj_qkv/z/a/b` and `out_proj`.
    Gdn,
    /// The shared expert's `gate/up/down_proj`, trunk and draft head
    /// (unless `draft_q4` keeps the head's 4-bit).
    Shared,
    /// `lm_head` (which the draft head shares, unless `draft_q4` gives it a
    /// 4-bit copy).
    Head,
    /// `embed_tokens` (which the draft head shares).
    Embed,
}

impl Q8Group {
    /// Every group, in the order the converter records them.
    pub const ALL: [Self; 5] =
        [Self::Attn, Self::Gdn, Self::Shared, Self::Head, Self::Embed];
    /// The groups `q8_dense` stands for.
    pub const DENSE: [Self; 4] = [Self::Attn, Self::Gdn, Self::Shared, Self::Head];

    /// The group's name in `config.json` and on the converter's command line.
    pub fn name(self) -> &'static str {
        match self {
            Self::Attn => "attn",
            Self::Gdn => "gdn",
            Self::Shared => "shared",
            Self::Head => "head",
            Self::Embed => "embed",
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|g| g.name() == name)
    }

    const fn bit(self) -> u8 {
        1 << self as u8
    }
}

/// The storage widths a conversion may choose: which `Q8Group`s are 8-bit
/// (`lily.quantization.q8_dense` / `q8_embed`, or `q8_groups`), and whether
/// the draft head's path stays 4-bit regardless (`draft_q4`); every other
/// tensor's width is fixed by the format (`weights::expected_bits`). Empty
/// for a checkpoint that predates the choice, which then loads exactly as
/// before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoragePolicy {
    q8: u8,
    draft_q4: bool,
}

impl StoragePolicy {
    /// The policy of every checkpoint written before the choice existed.
    pub const Q4: Self = Self { q8: 0, draft_q4: false };

    /// The groups whose 8-bit width the draft head would read: its own
    /// attention and shared expert, and the LM head it shares with the
    /// trunk. `draft_q4` needs one of them.
    pub const DRAFT_PATH: [Q8Group; 3] =
        [Q8Group::Attn, Q8Group::Shared, Q8Group::Head];

    /// The policy with exactly `groups` at 8 bits.
    pub fn q8(groups: &[Q8Group]) -> Self {
        Self { q8: groups.iter().fold(0, |m, g| m | g.bit()), draft_q4: false }
    }

    /// The same trunk widths with the draft head's path kept 4-bit.
    pub fn with_draft_q4(self) -> Self {
        Self { draft_q4: true, ..self }
    }

    /// The width `group` is stored at in the trunk: 8 or 4.
    pub fn bits(self, group: Q8Group) -> usize {
        if self.q8 & group.bit() != 0 { 8 } else { 4 }
    }

    /// Whether the draft head's path stays 4-bit (`--draft-q4`).
    pub fn draft_q4(self) -> bool {
        self.draft_q4
    }

    /// The width the draft head reads `group` at: its own projections
    /// (`Attn`, `Shared`) and its logits (`Head`) are 4-bit under
    /// `draft_q4`; the embedding is the trunk's table either way (one row
    /// per token, nothing to save).
    pub fn draft_bits(self, group: Q8Group) -> usize {
        if self.draft_q4 && group != Q8Group::Embed { 4 } else { self.bits(group) }
    }

    /// Whether the draft head has its own 4-bit LM head (`mtp.lm_head`):
    /// under `draft_q4` with an 8-bit trunk head. A 4-bit trunk head is
    /// already what the head would read.
    pub fn draft_head_copy(self) -> bool {
        self.draft_q4 && self.bits(Q8Group::Head) == 8
    }

    /// The 8-bit groups, in the converter's order.
    pub fn q8_groups(self) -> Vec<Q8Group> {
        Q8Group::ALL.into_iter().filter(|&g| self.bits(g) == 8).collect()
    }

    fn from_json(q: &QuantBlockJson) -> Result<Self> {
        let policy = Self::q8_from_json(q)?;
        if !q.draft_q4 {
            return Ok(policy);
        }
        ensure!(
            Self::DRAFT_PATH.iter().any(|&g| policy.bits(g) == 8),
            "lily.quantization.draft_q4 is set but none of attn, shared or head is 8-bit"
        );
        Ok(policy.with_draft_q4())
    }

    fn q8_from_json(q: &QuantBlockJson) -> Result<Self> {
        let Some(names) = &q.q8_groups else {
            let mut groups = Vec::new();
            if q.q8_dense {
                groups.extend(Q8Group::DENSE);
            }
            if q.q8_embed {
                groups.push(Q8Group::Embed);
            }
            return Ok(Self::q8(&groups));
        };
        ensure!(
            !q.q8_dense && !q.q8_embed,
            "lily.quantization carries both q8_groups and q8_dense/q8_embed"
        );
        let mut groups = Vec::with_capacity(names.len());
        for name in names {
            let Some(g) = Q8Group::from_name(name) else {
                anyhow::bail!(
                    "lily.quantization.q8_groups: unknown group {name:?} (known: attn, gdn, shared, head, embed)"
                );
            };
            ensure!(
                !groups.contains(&g),
                "lily.quantization.q8_groups lists {name:?} twice"
            );
            groups.push(g);
        }
        Ok(Self::q8(&groups))
    }
}

#[derive(Deserialize, Default)]
struct PleJson {
    #[serde(default)]
    layer_multipliers: Vec<u64>,
    #[serde(default)]
    ngram_heads_vocab_sizes: Vec<u64>,
    #[serde(default)]
    ngram_heads_offsets: Vec<u64>,
    #[serde(default)]
    padded_vocab_size: usize,
}

#[derive(Deserialize)]
struct MtpJson {
    layers: usize,
    #[serde(default)]
    layer_types: Vec<LayerType>,
    rope_theta: f32,
}

#[derive(Deserialize)]
struct LilyVisionJson {
    dtype: String,
    tensors: usize,
}

#[derive(Deserialize)]
struct LilyJson {
    format: String,
    quantization: QuantBlockJson,
    #[serde(default)]
    ple: PleJson,
    /// Present (non-null) when the checkpoint carries the `mtp.*` tensors.
    #[serde(default)]
    mtp: Option<MtpJson>,
    /// Present (non-null) when the checkpoint carries the `model.visual.*`
    /// tensors.
    #[serde(default)]
    vision: Option<LilyVisionJson>,
    /// Tensor name prefixes the converter dropped.
    #[serde(default)]
    dropped: Vec<String>,
}

#[derive(Deserialize)]
struct VisionConfigJson {
    depth: usize,
    hidden_size: usize,
    num_heads: usize,
    intermediate_size: usize,
    patch_size: usize,
    temporal_patch_size: usize,
    spatial_merge_size: usize,
    in_channels: usize,
    num_position_embeddings: usize,
    out_hidden_size: usize,
    hidden_act: String,
    #[serde(default)]
    deepstack_visual_indexes: Vec<usize>,
}

fn default_quant_mode() -> String {
    "affine".to_string()
}

#[derive(Deserialize)]
struct OmlxQuantJson {
    bits: usize,
    group_size: usize,
    #[serde(default = "default_quant_mode")]
    mode: String,
}

#[derive(Deserialize)]
struct WrapperJson {
    model_type: String,
    text_config: TextConfigJson,
    #[serde(default)]
    lily: Option<LilyJson>,
    #[serde(default)]
    quantization: Option<OmlxQuantJson>,
    #[serde(default)]
    tie_word_embeddings: Option<bool>,
    #[serde(default)]
    eos_token_id: Option<EosTokenIds>,
    #[serde(default)]
    vision_config: Option<VisionConfigJson>,
    #[serde(default)]
    image_token_id: Option<u32>,
    #[serde(default)]
    video_token_id: Option<u32>,
    #[serde(default)]
    vision_start_token_id: Option<u32>,
    #[serde(default)]
    vision_end_token_id: Option<u32>,
}

/// The tensor name prefix of the vision tower in lily checkpoints.
pub const VISION_PREFIX: &str = "model.visual.";
/// The tensor name prefix of the vision tower in oMLX checkpoints.
pub const OMLX_VISION_PREFIX: &str = "vision_tower.";

pub const FORMAT: &str = "qwen4_exp-affine-v1";

/// Hex digits of [`checkpoint_identity`] kept in the disk tier's key.
pub(crate) const CHECKPOINT_ID_HEX: usize = 12;

/// An identity of the checkpoint in `dir`, for the disk tier's key: two
/// conversions of the same architecture (q4 and q4-xl, a re-conversion, a
/// checkpoint with the draft head or the vision tower appended) must never
/// resume each other's persisted sessions, which hold one model's caches
/// and recurrent state. The SHA-256 of `config.json` (its storage policy
/// among the rest) and `model.safetensors.index.json` (every tensor's
/// shard), or of the shard names and sizes when there is no index; a few
/// hundred KB read once per load.
pub fn checkpoint_identity(dir: &Path) -> Result<String> {
    let read = |name: &str| {
        std::fs::read(dir.join(name))
            .with_context(|| format!("reading {}", dir.join(name).display()))
    };
    let mut hash = crate::sha256::Sha256::new();
    hash.update(&read("config.json")?);
    match read("model.safetensors.index.json") {
        Ok(index) => hash.update(&index),
        Err(_) => {
            let mut shards = std::fs::read_dir(dir)
                .with_context(|| format!("listing {}", dir.display()))?
                .filter_map(|e| e.ok())
                .filter(|e| e.file_name().to_string_lossy().ends_with(".safetensors"))
                .map(|e| {
                    Ok((
                        e.file_name().to_string_lossy().into_owned(),
                        e.metadata()?.len(),
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            ensure!(!shards.is_empty(), "{} holds no safetensors shard", dir.display());
            shards.sort();
            for (name, len) in shards {
                hash.update(name.as_bytes());
                hash.update(&len.to_le_bytes());
            }
        }
    }
    let mut id = crate::sha256::hex(&hash.finish());
    id.truncate(CHECKPOINT_ID_HEX);
    Ok(id)
}

/// Rotary pairs per (temporal, height, width) axis of the text model's
/// M-RoPE, the only layout the vision path is written for (VISION.md).
pub const MROPE_SECTION: &[usize] = &[11, 11, 10];

/// The parsed, validated Qwen3.8-Flash-Next text model configuration.
#[derive(Debug)]
pub struct Qwen4ExpConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<LayerType>,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub eos_token_id: EosTokenIds,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub norm_topk_prob: bool,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rope_parameters: RopeParameters,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub gdn_gate: GateAct,
    /// Residual streams of the hyper-connections (gated residual).
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub ple: Option<PleConfig>,
    pub indexer: IndexerConfig,
    /// Default affine quantization of the linear projections.
    pub quantization: QuantizationConfig,
    /// Which projections the conversion stored at 8 bits beyond the fixed
    /// ones.
    pub storage: StoragePolicy,
    /// The draft head, when the checkpoint includes it.
    pub mtp: Option<MtpConfig>,
    /// The vision tower, when the checkpoint includes it.
    pub vision: Option<VisionConfig>,
    /// A GGUF checkpoint's routed down rows' stored width (ds4 pads 640 to
    /// 768 values); `None` for lily's checkpoints.
    pub gguf_down_cols: Option<usize>,
    /// Safetensors naming and metadata layout.
    pub checkpoint_layout: CheckpointLayout,
}

impl Qwen4ExpConfig {
    pub fn from_model_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let path = dir.as_ref().join("config.json");
        let bytes = std::fs::read(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        Self::from_json(&bytes)
    }

    /// Parses and validates the contents of a converted `config.json` (lily's
    /// `qwen4_exp-affine-v1` or oMLX/MLX `qwen4_moe`).
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let wrapper: WrapperJson =
            serde_json::from_slice(bytes).context("parsing config.json")?;
        let checkpoint_layout = match wrapper.model_type.as_str() {
            "qwen4_exp" | "qwen4_moe" if wrapper.lily.is_none() => {
                CheckpointLayout::Omlx
            }
            "qwen4_exp" => CheckpointLayout::Lily,
            "qwen4_moe" => CheckpointLayout::Omlx,
            other => anyhow::bail!(
                "unsupported model_type {other:?}; this loader is for Qwen3.8-Flash-Next (qwen4_exp) and Qwen4-35B-A3B (qwen4_moe)"
            ),
        };
        let t = wrapper.text_config;
        ensure!(
            t.layer_types.len() == t.num_hidden_layers,
            "layer_types has {} entries for {} layers",
            t.layer_types.len(),
            t.num_hidden_layers
        );
        let tie_word_embeddings =
            t.tie_word_embeddings.or(wrapper.tie_word_embeddings).unwrap_or(false);
        ensure!(!tie_word_embeddings, "tied embeddings are not supported");
        let eos_token_id = t
            .eos_token_id
            .or(wrapper.eos_token_id)
            .context("config.json is missing eos_token_id")?;
        ensure!(
            t.indexer_kv_heads == 1,
            "QSA requires one indexer key head, got {}",
            t.indexer_kv_heads
        );
        // oMLX `config.json` files omit `output_gate_type` when using the
        // architecture default (SiLU on Qwen3.8-Flash-Next `qwen4_exp`,
        // Sigmoid on Qwen4-35B-A3B `qwen4_moe`).
        let gate_name = t.output_gate_type.as_deref().or(t.hidden_act.as_deref());
        let gdn_gate = match gate_name {
            Some("silu") => GateAct::Silu,
            Some("sigmoid") => GateAct::Sigmoid,
            None if wrapper.model_type == "qwen4_exp" => GateAct::Silu,
            None if wrapper.model_type == "qwen4_moe" => GateAct::Sigmoid,
            Some(other) => {
                anyhow::bail!("unsupported GDN output gate activation {other:?}")
            }
            None => {
                anyhow::bail!("config.json is missing output_gate_type and hidden_act")
            }
        };
        let partial_rotary_factor = t
            .rope_parameters
            .partial_rotary_factor
            .or(t.partial_rotary_factor)
            .context("config.json is missing partial_rotary_factor")?;
        let rope_parameters = RopeParameters {
            rope_theta: t.rope_parameters.rope_theta,
            partial_rotary_factor,
            mrope_section: t.rope_parameters.mrope_section,
            mrope_interleaved: t.rope_parameters.mrope_interleaved,
        };

        let (quantization, storage, ple, mtp, vision) = match checkpoint_layout {
            CheckpointLayout::Lily => {
                let lily = wrapper
                    .lily
                    .context("qwen4_exp config.json is missing the lily block")?;
                ensure!(
                    lily.format == FORMAT,
                    "checkpoint format {:?} != {FORMAT}; re-run tools/convert",
                    lily.format
                );
                let q = &lily.quantization;
                let quantization = QuantizationConfig {
                    group_size: q.default.group_size,
                    bits: q.default.bits,
                };
                ensure!(
                    quantization.bits == 4 && quantization.group_size == 64,
                    "unsupported default quantization: {} bits, group {}",
                    quantization.bits,
                    quantization.group_size
                );
                let storage = StoragePolicy::from_json(q)?;
                let ple = match t.ple_layer_ids.as_slice() {
                    [] => None,
                    [one_indexed] => {
                        let layer = one_indexed
                            .checked_sub(1)
                            .context("ple_layer_ids must be one-indexed")?;
                        if layer >= t.num_hidden_layers {
                            // Truncated checkpoints may drop the PLE layer entirely.
                            None
                        } else {
                            let p = lily.ple;
                            let heads = (t.ngram_size - 1) * t.heads_per_ngram;
                            ensure!(
                                p.layer_multipliers.len() == t.ngram_size
                                    && p.ngram_heads_vocab_sizes.len() == heads
                                    && p.ngram_heads_offsets.len() == heads
                                    && p.padded_vocab_size > 0,
                                "config.json lily.ple block is incomplete"
                            );
                            let embed_dim = t.ple_embed_dim.unwrap_or(t.hidden_size);
                            ensure!(
                                embed_dim.is_multiple_of(heads),
                                "ple_embed_dim {embed_dim} not divisible by {heads} heads"
                            );
                            Some(PleConfig {
                                layer,
                                embed_dim,
                                conv_kernel_size: t.ple_conv_kernel_size,
                                ngram_size: t.ngram_size,
                                heads_per_ngram: t.heads_per_ngram,
                                eos_token_id: eos_token_id.as_vec()[0],
                                layer_multipliers: p.layer_multipliers,
                                head_vocab_sizes: p.ngram_heads_vocab_sizes,
                                head_offsets: p.ngram_heads_offsets,
                                padded_vocab_size: p.padded_vocab_size,
                                table_shards: t.split_ngram_parts,
                                quantization: QuantizationConfig {
                                    group_size: q.ngram_embedding.group_size,
                                    bits: q.ngram_embedding.bits,
                                },
                            })
                        }
                    }
                    more => {
                        anyhow::bail!("only one PLE layer is supported, got {more:?}")
                    }
                };
                let mtp = match lily.mtp {
                    None => None,
                    Some(m) => {
                        ensure!(
                            m.layers == 1
                                && m.layer_types.as_slice()
                                    == [LayerType::FullAttention],
                            "unsupported MTP head: {} layers of {:?} (lily runs one full-attention block)",
                            m.layers,
                            m.layer_types
                        );
                        ensure!(
                            m.rope_theta.is_finite() && m.rope_theta > 0.0,
                            "invalid MTP rope_theta"
                        );
                        Some(MtpConfig { layers: m.layers, rope_theta: m.rope_theta })
                    }
                };
                let vision = match lily.vision {
                    None => None,
                    Some(v) => {
                        ensure!(
                            !lily.dropped.iter().any(|p| p == VISION_PREFIX),
                            "config.json declares lily.vision but lists {VISION_PREFIX} in lily.dropped"
                        );
                        ensure!(
                            v.dtype == "bf16",
                            "unsupported vision tower storage dtype {:?} (lily loads bf16)",
                            v.dtype
                        );
                        let vc = wrapper.vision_config.context(
                            "config.json declares lily.vision but has no vision_config",
                        )?;
                        let token = |id: Option<u32>, name: &str| {
                            id.with_context(|| {
                                format!(
                                    "config.json declares lily.vision but has no {name}"
                                )
                            })
                        };
                        Some(VisionConfig {
                            depth: vc.depth,
                            hidden_size: vc.hidden_size,
                            num_heads: vc.num_heads,
                            intermediate_size: vc.intermediate_size,
                            patch_size: vc.patch_size,
                            temporal_patch_size: vc.temporal_patch_size,
                            spatial_merge_size: vc.spatial_merge_size,
                            in_channels: vc.in_channels,
                            num_position_embeddings: vc.num_position_embeddings,
                            out_hidden_size: vc.out_hidden_size,
                            hidden_act: vc.hidden_act,
                            deepstack_visual_indexes: vc.deepstack_visual_indexes,
                            image_token_id: token(
                                wrapper.image_token_id,
                                "image_token_id",
                            )?,
                            video_token_id: token(
                                wrapper.video_token_id,
                                "video_token_id",
                            )?,
                            vision_start_token_id: token(
                                wrapper.vision_start_token_id,
                                "vision_start_token_id",
                            )?,
                            vision_end_token_id: token(
                                wrapper.vision_end_token_id,
                                "vision_end_token_id",
                            )?,
                            tensors: v.tensors,
                        })
                    }
                };
                (quantization, storage, ple, mtp, vision)
            }
            CheckpointLayout::Omlx => {
                let q = wrapper.quantization.with_context(|| {
                    format!(
                        "{} config.json without lily block is missing quantization",
                        wrapper.model_type
                    )
                })?;
                ensure!(
                    q.mode == "affine",
                    "unsupported {} quantization mode {:?}; expected \"affine\"",
                    wrapper.model_type,
                    q.mode
                );
                #[cfg(target_os = "linux")]
                let bits_ok = matches!(q.bits, 2 | 3 | 4 | 5 | 6 | 8);
                #[cfg(not(target_os = "linux"))]
                let bits_ok = matches!(q.bits, 4 | 6 | 8);
                ensure!(
                    bits_ok && q.group_size.is_power_of_two() && q.group_size >= 8,
                    "unsupported {} quantization: {} bits, group {}",
                    wrapper.model_type,
                    q.bits,
                    q.group_size
                );
                let quantization =
                    QuantizationConfig { group_size: q.group_size, bits: q.bits };
                let ple = match t.ple_layer_ids.as_slice() {
                    [] => None,
                    [one_indexed] => {
                        let layer = one_indexed
                            .checked_sub(1)
                            .context("ple_layer_ids must be one-indexed")?;
                        if layer >= t.num_hidden_layers {
                            None
                        } else {
                            let heads = (t.ngram_size - 1) * t.heads_per_ngram;
                            let embed_dim = t.ple_embed_dim.unwrap_or(t.hidden_size);
                            ensure!(
                                embed_dim.is_multiple_of(heads),
                                "ple_embed_dim {embed_dim} not divisible by {heads} heads"
                            );
                            // oMLX checkpoints store the PLE hashing constants,
                            // weight_scale, and shard row counts in safetensors;
                            // `weights::load` fills these fields in from the file.
                            Some(PleConfig {
                                layer,
                                embed_dim,
                                conv_kernel_size: t.ple_conv_kernel_size,
                                ngram_size: t.ngram_size,
                                heads_per_ngram: t.heads_per_ngram,
                                eos_token_id: eos_token_id.as_vec()[0],
                                layer_multipliers: Vec::new(),
                                head_vocab_sizes: Vec::new(),
                                head_offsets: Vec::new(),
                                padded_vocab_size: 0,
                                table_shards: t.split_ngram_parts,
                                quantization,
                            })
                        }
                    }
                    more => {
                        anyhow::bail!("only one PLE layer is supported, got {more:?}")
                    }
                };
                let mtp = match t.mtp {
                    None => None,
                    Some(m) => {
                        ensure!(
                            m.num_hidden_layers == 1
                                && m.layer_types.as_slice()
                                    == [LayerType::FullAttention],
                            "unsupported MTP head: {} layers of {:?} (lily runs one full-attention block)",
                            m.num_hidden_layers,
                            m.layer_types
                        );
                        ensure!(
                            m.rope_theta.is_finite() && m.rope_theta > 0.0,
                            "invalid MTP rope_theta"
                        );
                        Some(MtpConfig {
                            layers: m.num_hidden_layers,
                            rope_theta: m.rope_theta,
                        })
                    }
                };
                // oMLX vision towers live under `vision_tower.*` and are skipped
                // cleanly in this loader until vision mapping is added.
                (quantization, StoragePolicy::Q4, ple, mtp, None)
            }
        };

        let config = Self {
            hidden_size: t.hidden_size,
            num_hidden_layers: t.num_hidden_layers,
            layer_types: t.layer_types,
            vocab_size: t.vocab_size,
            rms_norm_eps: t.rms_norm_eps,
            max_position_embeddings: t.max_position_embeddings,
            eos_token_id,
            num_experts: t.num_experts,
            num_experts_per_tok: t.num_experts_per_tok,
            moe_intermediate_size: t.moe_intermediate_size,
            shared_expert_intermediate_size: t.shared_expert_intermediate_size,
            norm_topk_prob: t.norm_topk_prob,
            num_attention_heads: t.num_attention_heads,
            num_key_value_heads: t.num_key_value_heads,
            head_dim: t.head_dim,
            rope_parameters,
            linear_num_key_heads: t.linear_num_key_heads,
            linear_num_value_heads: t.linear_num_value_heads,
            linear_key_head_dim: t.linear_key_head_dim,
            linear_value_head_dim: t.linear_value_head_dim,
            linear_conv_kernel_dim: t.linear_conv_kernel_dim,
            gdn_gate,
            hc_count: t.hc_count,
            hc_lowrank: t.hc_lowrank,
            ple,
            indexer: IndexerConfig {
                n_heads: t.indexer_n_heads,
                head_dim: t.indexer_head_dim,
                budget: t.indexer_budget,
                compress_ratio: t.indexer_compress_ratio,
            },
            quantization,
            storage,
            mtp,
            vision,
            gguf_down_cols: None,
            checkpoint_layout,
        };
        config.validate_flash_next()?;
        config.validate_vision()?;
        Ok(config)
    }

    /// What lily's vision path (plan items 3 to 5) is written for: tanh-GELU
    /// blocks, no deepstack injection into the trunk, a merger that lands in
    /// the text hidden size, 2 x 2 merge over 2-frame patches, and the
    /// interleaved 3-axis RoPE VISION.md describes. Names the field that is
    /// off so a new checkpoint fails clearly.
    pub(crate) fn validate_vision(&self) -> Result<()> {
        let Some(v) = &self.vision else {
            return Ok(());
        };
        v.validate(self.hidden_size)?;
        let rope = &self.rope_parameters;
        let section = rope.mrope_section.as_deref().context(
            "text_config.rope_parameters.mrope_section is missing (required with a vision tower)",
        )?;
        ensure!(
            section == MROPE_SECTION,
            "text_config.rope_parameters.mrope_section {section:?} is not supported \
             (lily's interleaved M-RoPE is written for {MROPE_SECTION:?})"
        );
        ensure!(
            section.iter().sum::<usize>() * 2 == self.rotary_dim(),
            "text_config.rope_parameters.mrope_section {section:?} does not sum to rotary_dim / 2 = {}",
            self.rotary_dim() / 2
        );
        ensure!(
            rope.mrope_interleaved == Some(true),
            "text_config.rope_parameters.mrope_interleaved {:?} is not supported (lily implements \
             the interleaved layout)",
            rope.mrope_interleaved
        );
        Ok(())
    }

    /// The kernels are written for Qwen3.8-Flash-Next, Qwen4-35B-A3B, and
    /// 48-layer hidden_size=2048 checkpoints (e.g. Agnes-3.1-Flash); refuse
    /// anything else loudly rather than run subtly wrong.
    ///
    /// The expert count of the hidden_size=2048 shape is the one dimension
    /// that may shrink: REAP removes whole experts and keeps every other
    /// shape, and the router, grouping and expert-cache kernels take the count
    /// as a parameter. It may be anything from the experts one token uses to
    /// the published 256.
    pub(super) fn validate_flash_next(&self) -> Result<()> {
        let layer_pattern = self.layer_types.iter().enumerate().all(|(i, ty)| {
            *ty == if i % 4 == 3 {
                LayerType::FullAttention
            } else {
                LayerType::LinearAttention
            }
        });
        let is_qwen38 = self.hidden_size == 2560
            && (1..=48).contains(&self.num_hidden_layers)
            && self.num_experts == 512
            && self.num_experts_per_tok == 10
            && self.moe_intermediate_size == 640
            && self.shared_expert_intermediate_size == 640
            && self.num_attention_heads == 24
            && self.linear_num_value_heads == 48
            && self.hc_lowrank == 320;
        let is_qwen4_35b = self.hidden_size == 2048
            && (1..=48).contains(&self.num_hidden_layers)
            && self.num_experts_per_tok == 8
            && (self.num_experts_per_tok..=256).contains(&self.num_experts)
            && self.moe_intermediate_size == 512
            && self.shared_expert_intermediate_size == 512
            && self.num_attention_heads == 16
            && self.linear_num_value_heads == 32
            && self.hc_lowrank == 256;
        let shared = self.vocab_size == 248_320
            && self.num_key_value_heads == 2
            && self.head_dim == 256
            && self.linear_num_key_heads == 16
            && self.linear_key_head_dim == 128
            && self.linear_value_head_dim == 128
            && self.linear_conv_kernel_dim == 4
            && self.hc_count == 4
            && self.indexer.n_heads == 4
            && self.indexer.head_dim == 128
            && self.indexer.budget == 2048
            && self.indexer.compress_ratio == 4
            && self.rotary_dim() == 64
            && layer_pattern;
        ensure!(
            shared && (is_qwen38 || is_qwen4_35b),
            "checkpoint is not a supported Qwen3.8-Flash-Next or Qwen4-35B-A3B shape"
        );
        if let Some(ple) = &self.ple {
            let expected_head_dim = self.hidden_size / 16;
            // oMLX checkpoints do not record the PLE table's own group size or
            // bit width in config.json (`Jundot/Qwen3.8-Flash-Next-oQ4e-mtp` has
            // top-level gs=64 while PLE head_dim=160 uses gs=32); `load_ple`
            // infers and strictly validates them from the safetensors shards.
            let affine_ok = ple.table_shards == 0
                || (self.checkpoint_layout == CheckpointLayout::Omlx
                    && ple.padded_vocab_size == 0)
                || (matches!(ple.quantization.bits, 2 | 3 | 4 | 5 | 6 | 8)
                    && ple.quantization.group_size.is_power_of_two()
                    && ple.quantization.group_size >= 8
                    && expected_head_dim.is_multiple_of(ple.quantization.group_size));
            ensure!(
                ple.layer == 1
                    && ple.embed_dim == self.hidden_size
                    && ple.ngram_heads() == 16
                    && ple.head_dim() == expected_head_dim
                    && ple.conv_kernel_size == 4
                    && affine_ok,
                "unsupported PLE configuration {ple:?}"
            );
        }
        Ok(())
    }

    /// Rotary dims of each attention head (the rest pass through unrotated).
    pub fn rotary_dim(&self) -> usize {
        (self.head_dim as f32 * self.rope_parameters.partial_rotary_factor) as usize
    }

    /// GDN qkv channel count: the conv1d operates over `[q | k | v]`.
    pub fn gdn_conv_channels(&self) -> usize {
        2 * self.linear_num_key_heads * self.linear_key_head_dim
            + self.linear_num_value_heads * self.linear_value_head_dim
    }

    /// Width of the hyper-connection residual stream.
    pub fn hc_width(&self) -> usize {
        self.hc_count * self.hidden_size
    }
}

#[cfg(test)]
#[path = "../../tests/unit/qwen4exp/config.rs"]
mod tests;
