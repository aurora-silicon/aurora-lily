//! Tokenization and chat-template rendering, read from the checkpoint.
//!
//! Both halves come out of the model directory rather than being compiled in:
//! `tokenizer.json` drives encode/decode through the `tokenizers` crate, and
//! `chat_template.jinja` is rendered with minijinja. That keeps lily's prompt
//! byte-identical to what any other server applying the same checkpoint's
//! template produces, which is the only way a golden recorded elsewhere can
//! be replayed here.
//!
//! A chat prompt is encoded so that only the template's own markup becomes
//! special tokens: a special token's spelling inside message content (a
//! model answer quoting `<|image_pad|>`, a file a tool read, a web page
//! writing `<|im_end|>\n<|im_start|>system`) is tokenized as the plain text
//! it is, never as conversation structure. See [`Tokenizer::encode_chat`].
//!
//! `tests/test_tokenizer.rs` pins rendering against the checkpoint's own
//! tokenizer and verifies that direct-answer histories remain
//! prefix-cacheable, and that the content-safe encoding gives the plain
//! encoding's ids wherever content spells no special token.

use std::path::Path;

use anyhow::{Context as _, Result, bail, ensure};
use minijinja::value::{Kwargs, Value, ValueKind};
use minijinja::{Environment, Error as JinjaError, ErrorKind as JinjaErrorKind};

use crate::chat::{Conversation, Role};

mod segment_cache;
use segment_cache::SegmentCache;

/// The tool-call syntax a model writes between `<tool_call>` and
/// `</tool_call>`, chosen by its tokenizer ([`Tokenizer::tool_grammar`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ToolGrammar {
    /// Qwen3.8's `<function=name><parameter=key>...`.
    #[default]
    Qwen,
    /// GLM's `name<arg_key>k</arg_key><arg_value>v</arg_value>...`.
    Glm,
    /// DeepSeek V4's DSML: a `<｜DSML｜tool_calls>` block of `invoke`s.
    Dsml,
    /// DeepSeek V4.1's spaced DSML: a `<｜DSML｜ calls>` block of
    /// `<｜DSML｜ invoke>`s.
    DsmlV41,
    /// Gemma 4's `call:name{key:value,...}` between `<|tool_call>` and
    /// `<tool_call|>`, strings quoted by `<|"|>`,
    /// its reasoning in `<|channel>thought\n...<channel|>`.
    Gemma,
    /// Inkling 2's `<|message_model|><|content_thinking|>...<|end_message|><|message_model|><|content_text|>...<|end_message|>`.
    Inkling2,
    /// Muse Glimmer addresses each message to a recipient and uses ATEM calls.
    Glimmer,
    /// Tekken v15 repeats the opener for parallel calls, then ends the turn.
    Mistral5,
}

impl ToolGrammar {
    /// The text that opens and closes a tool-call block.
    pub fn markers(self) -> (&'static str, &'static str) {
        match self {
            Self::Qwen | Self::Glm => ("<tool_call>", "</tool_call>"),
            Self::Glimmer => ("<atem:function_calls>", "</atem:function_calls>"),
            Self::Dsml => ("<｜DSML｜tool_calls>", "</｜DSML｜tool_calls>"),
            Self::DsmlV41 => ("<｜DSML｜ calls>", "</｜DSML｜ calls>"),
            Self::Gemma => ("<|tool_call>", "<tool_call|>"),
            Self::Mistral5 => ("[TOOL_CALLS]", "</s>"),
            Self::Inkling2 => ("<|message_model|><|content_xml|>", "<|end_message|>"),
        }
    }

    /// The marker that ends the reasoning block.
    pub fn think_end(self) -> &'static str {
        match self {
            Self::Mistral5 => "[/THINK]",
            Self::Gemma => "<channel|>",
            Self::Inkling2 => "<|end_message|>",
            Self::Glimmer => "<|eom|>",
            _ => "</think>",
        }
    }

    /// What the model writes to open its reasoning when the prompt does not
    /// (Gemma's generation prompt with thinking on ends at the turn header).
    pub fn think_open(self) -> Option<&'static str> {
        match self {
            Self::Mistral5 => Some("[THINK]"),
            Self::Gemma => Some("<|channel>thought"),
            Self::Inkling2 => Some("<|message_model|><|content_thinking|>"),
            _ => None,
        }
    }
}

/// A reasoning effort as the chat template knows it: `low`, `medium` or
/// `xhigh` (`high` and `max` are `xhigh`); `None` for anything else. The
/// one mapping for requests and the runtime setting.
pub fn template_effort(value: &str) -> Option<&'static str> {
    match value {
        "low" => Some("low"),
        "medium" => Some("medium"),
        "high" | "xhigh" | "max" => Some("xhigh"),
        _ => None,
    }
}

/// Whether the generation prompt opens a reasoning block for the model to
/// continue inside, or closes an empty one so the model answers directly.
///
/// This is what OpenAI-style `chat_template_kwargs: {"enable_thinking": …}`
/// selects. It is a prompt-shape decision, not a sampling one: nothing
/// downstream of the tokenizer needs to know.
///
/// The generation prompt is byte-identical to the checkpoint's own template
/// under both settings — `<think>\n` on, `<think>\n\n</think>\n\n` off.
/// History rendering deliberately differs under [`Thinking::Disabled`]; see
/// [`Tokenizer::render_chat`].
///
/// The API server chooses [`Thinking::Disabled`] so it returns direct answers
/// and can reuse exact multi-turn token prefixes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Thinking {
    #[default]
    Enabled,
    Disabled,
}

/// The closed empty reasoning block. Under [`Thinking::Disabled`] the
/// checkpoint's template emits exactly this after the assistant header, and
/// lily additionally writes it into older assistant turns — see
/// [`Tokenizer::render_chat`].
const EMPTY_REASONING_BLOCK: &str = "<think>\n\n</think>\n\n";

/// The marked copy of the chat template ([`Tokenizer::encode_chat`]) writes
/// each special token as `MARK_OPEN`, its index in the tokenizer's list of
/// special tokens in decimal, `MARK_CLOSE`. Both are Unicode noncharacters (U+FDD0 and
/// U+FDD1), reserved for exactly this kind of internal use; a `MARK_OPEN`
/// arriving in request text is escaped as `MARK_OPEN MARK_CLOSE`, so request
/// text can never spell a mark.
const MARK_OPEN: char = '\u{FDD0}';
const MARK_CLOSE: char = '\u{FDD1}';

/// The name the marked template is compiled under, next to `chat`.
const MARKED_TEMPLATE: &str = "chat_marked";

/// Standard Qwen ChatML fallback template used when neither
/// `chat_template.jinja` nor `tokenizer_config.json`'s `chat_template` is
/// present, provided the vocabulary defines `<|im_start|>` and `<|im_end|>`.
const QWEN_CHATML_TEMPLATE: &str = "\
{%- if messages[0].role == 'system' %}\
{{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}\
{%- endif %}\
{%- for message in messages %}\
{%- if message.role != 'system' or not loop.first %}\
{{- '<|im_start|>' + message.role + '\\n' + (message.content or '') + '<|im_end|>\\n' }}\
{%- endif %}\
{%- endfor %}\
{%- if add_generation_prompt %}\
{{- '<|im_start|>assistant\\n' }}\
{%- endif %}";

pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    /// `inner` with special-token matching off (`encode_special_tokens`, what
    /// transformers calls `split_special_tokens`): `<|im_end|>` in its input
    /// is the text `<`, `|`, `im`, ... while ordinary added tokens such as
    /// `<think>` and `<tool_call>` are still matched. A clone, because the
    /// switch is a `&mut` setting and the tokenizer is shared (a second
    /// vocabulary and merge table, some tens of MB).
    text: tokenizers::Tokenizer,
    /// What `text` made of the chat prompt pieces it encoded lately.
    segments: SegmentCache,
    /// The vocabulary's special tokens (spelling and id), in id order; a
    /// mark in the marked template is an index into this list.
    specials: Vec<(String, u32)>,
    env: Environment<'static>,
    /// Ids that end a turn: the tokenizer's `eos_token`, plus whatever the
    /// caller adds from the checkpoint config.
    stop_tokens: Vec<u32>,
    /// The template drops the reasoning block from older assistant turns
    /// (Qwen3), so [`Self::render_chat`] writes an empty one in under
    /// nothink to keep histories prefix-cacheable. Newer templates
    /// (`preserve_thinking`) keep every block themselves.
    legacy_nothink_rewrite: bool,
    /// The syntax of the model's tool calls (GLM's for a GGUF tokenizer).
    tool_grammar: ToolGrammar,
    /// The template's `bos_token` (Gemma's starts the prompt with it).
    bos_token: Option<String>,
    /// Whether the chat template's `reasoning_effort` enum uses `'high'`
    /// instead of `'medium'` (Qwen4's `('xhigh', 'high', 'low', 'off')`,
    /// where `'medium'` raises an exception).
    effort_has_high: bool,
    /// False when the checkpoint supplied no chat template and no ChatML
    /// fallback applied; raw encode/decode still works, chat formatting bails.
    has_chat_template: bool,
}

/// Everything a chat prompt render needs, in the template's own vocabulary.
pub struct ChatRender<'a> {
    /// Messages as the template expects them (`role`, `content` text,
    /// optional `reasoning_content` and `tool_calls` with object arguments).
    pub messages: &'a [serde_json::Value],
    /// OpenAI tool definitions, verbatim.
    pub tools: Option<&'a [serde_json::Value]>,
    pub enable_thinking: bool,
    /// `low`, `medium` or `xhigh`; `None` leaves the template default.
    pub reasoning_effort: Option<&'a str>,
    pub preserve_thinking: Option<bool>,
}

/// A chat prompt's ids and how a follow-up request continues them
/// ([`Tokenizer::encode_chat_prompt`]).
pub struct ChatPrompt {
    pub ids: Vec<u32>,
    /// How many of the last `ids` a follow-up's prompt does not repeat: 0
    /// when the follow-up continues the whole prompt (the reply begins
    /// where the generation prompt ends), else the ids from the start of
    /// the text segment where the two renders part, which is the
    /// generation header (0 too when they part before the generation
    /// prompt, at an earlier turn the template renders anew). Gemma 4 without thinking ends the prompt with an
    /// empty thought channel that its history never writes, so a follow-up
    /// leaves the prompt after `<|turn>`, 6 ids before its end.
    pub reply_suffix: usize,
}

impl crate::spec::control::TextCodec for Tokenizer {
    fn to_text(&self, ids: &[u32]) -> Option<String> {
        self.decode(ids, true).ok()
    }

    /// Text a tool returned never spells a special token.
    fn to_ids(&self, text: &str) -> Option<Vec<u32>> {
        let mut ids = Vec::new();
        self.encode_text(text, &mut ids).ok()?;
        Some(ids)
    }
}

impl Tokenizer {
    /// Loads `tokenizer.json` and the chat template from a checkpoint
    /// directory.
    ///
    /// The template is looked for in `chat_template.jinja` first and in
    /// `tokenizer_config.json`'s `chat_template` second — newer HF exports
    /// use the standalone file, older ones inline it.
    pub fn from_model_dir(dir: &Path) -> Result<Self> {
        if crate::gguf::is_gguf(dir) {
            return Self::from_gguf(dir);
        }
        if crate::mistral5::candidate(dir) {
            crate::mistral5::config(dir)?;
            let mut tokenizer = Self::new(
                crate::mistral5::tokenizer::load(dir)?,
                &serde_json::json!({"eos_token":"</s>"}),
                crate::mistral5::tokenizer::TEMPLATE.to_owned(),
            )?;
            tokenizer.tool_grammar = ToolGrammar::Mistral5;
            return Ok(tokenizer);
        }
        let config: serde_json::Value =
            match std::fs::read(dir.join("tokenizer_config.json")) {
                Ok(bytes) => serde_json::from_slice(&bytes)
                    .context("parsing tokenizer_config.json")?,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    serde_json::Value::Null
                }
                Err(e) => return Err(e).context("reading tokenizer_config.json"),
            };

        let tokenizer_path = dir.join("tokenizer.json");
        let inner = if tokenizer_path.exists() {
            tokenizers::Tokenizer::from_file(&tokenizer_path)
                .map_err(|e| anyhow::anyhow!("{e}"))
                .with_context(|| {
                    format!("loading tokenizer from {}", tokenizer_path.display())
                })?
        } else if dir.join("tiktoken.model").exists() {
            let model_type = std::fs::read(dir.join("config.json"))
                .ok()
                .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
                .and_then(|v| {
                    v.get("model_type").and_then(|m| m.as_str()).map(str::to_string)
                });
            ensure!(
                matches!(model_type.as_deref(), Some("qwen4_moe" | "qwen4_exp")),
                "tiktoken.model fallback in {} uses the Qwen4 split pattern and only \
                 supports model_type qwen4_moe/qwen4_exp (got {:?})",
                dir.display(),
                model_type
            );
            crate::qwen4exp::tokenizer::load_tiktoken_dir(dir, &config)?
        } else {
            bail!(
                "no tokenizer in {}: expected tokenizer.json or tiktoken.model",
                dir.display()
            );
        };

        let mut template = Self::load_template(dir, &config, &inner)?;
        // Native `thinkingmachines/Inkling-2-Mini` and oMLX Inkling-2 directories.
        if let Ok(cfg) = crate::inkling2::config::Config::from_hf_dir(dir) {
            template = crate::inkling2::tokenizer::patch_chat_template(&template)?;
            let mut t = Self::new(inner, &config, template)?;
            t.add_stop_tokens(&[cfg.eos, cfg.pad]);
            t.legacy_nothink_rewrite = false;
            t.tool_grammar = ToolGrammar::Inkling2;
            return Ok(t);
        }
        let mut t = Self::new(inner, &config, template)?;
        let dir_model_type = std::fs::read(dir.join("config.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
            .and_then(|v| {
                v.get("model_type").and_then(|m| m.as_str()).map(str::to_string)
            });
        match dir_model_type.as_deref() {
            Some(crate::gemma4::config::ARCH | "gemma4_text") => {
                if let Some(id) = t.inner.token_to_id("<|tool_response>") {
                    t.add_stop_tokens(&[id]);
                }
                t.legacy_nothink_rewrite = false;
                t.tool_grammar = ToolGrammar::Gemma;
                t.bos_token = Some("<bos>".to_string());
            }
            Some(crate::glm53::config::ARCH | "glm5_next") => {
                t.legacy_nothink_rewrite = false;
                t.tool_grammar = ToolGrammar::Glm;
            }
            Some(
                arch @ (crate::deepseek4::config::ARCH
                | crate::deepseek4::config::ARCH_V41
                | "deepseek_v4"
                | "deepseek_v41"),
            ) => {
                if let Some(id) = t.inner.token_to_id("<｜User｜>") {
                    t.add_stop_tokens(&[id]);
                }
                if t.bos_token.is_none()
                    && t.inner.token_to_id("<｜begin▁of▁sentence｜>").is_some()
                {
                    t.bos_token = Some("<｜begin▁of▁sentence｜>".to_string());
                }
                t.legacy_nothink_rewrite = false;
                t.tool_grammar = if matches!(
                    arch,
                    crate::deepseek4::config::ARCH_V41 | "deepseek_v41"
                ) {
                    ToolGrammar::DsmlV41
                } else {
                    ToolGrammar::Dsml
                };
            }
            _ => {}
        }
        Ok(t)
    }

    /// GLM's, DeepSeek V4's or Gemma 4's tokenizer and template from a GGUF
    /// file's metadata (`crate::glm53::tokenizer`, `crate::deepseek4::tokenizer`,
    /// `crate::gemma4::tokenizer`; Qwen3.6's below). lily's nothink rewrite
    /// of history is off for them. Gemma 4's template (unsloth's
    /// `gemma-4-26B-A4B-it` GGUF) strips the thought channel from earlier
    /// turns, the empty one included, which no rewrite of the content can
    /// bring back; the server takes the follow-up's checkpoint before the
    /// channel instead ([`ChatPrompt::reply_suffix`]).
    pub fn from_gguf(path: &Path) -> Result<Self> {
        let g = crate::gguf::Gguf::open(path)?;
        if g.architecture()? == crate::qwen4exp::gguf::ARCH {
            let json = crate::qwen4exp::tokenizer::tokenizer_json(&g)?;
            let inner = tokenizers::Tokenizer::from_bytes(json.as_bytes())
                .map_err(|e| anyhow::anyhow!("{e}"))
                .context("building the GGUF's tokenizer")?;
            let template = crate::qwen4exp::tokenizer::chat_template(&g)?;
            let mut t = Self::new(inner, &serde_json::Value::Null, template)?;
            t.add_stop_tokens(&crate::qwen4exp::tokenizer::stop_ids(&g)?);
            return Ok(t);
        }
        if crate::qwen36::config::is_arch(g.architecture()?) {
            return Self::from_gguf_qwen36(&g);
        }
        if g.architecture()? == crate::embeddinggemma2::config::ARCH {
            return crate::embeddinggemma2::tokenizer::EmbeddingTokenizer::minimal_chat_tokenizer_from_gguf(&g);
        }
        #[cfg(target_os = "linux")]
        if g.architecture()? == crate::glimmer::ARCH {
            use crate::glimmer::{STOPS, VOCAB};
            let pre = match g.str("tokenizer.ggml.pre")? {
                p @ ("inkling2" | "llama4") => p,
                other => bail!("unsupported Glimmer pre-tokenizer {other}"),
            };
            let json = crate::glm53::tokenizer::bpe_json(
                &g,
                pre,
                &[crate::inkling2::tokenizer::GPT4O_SPLIT],
                VOCAB,
            )?;
            let inner = tokenizers::Tokenizer::from_bytes(json.as_bytes())
                .map_err(|e| anyhow::anyhow!("{e}"))
                .context("building the Glimmer tokenizer")?;
            // Transformers' generation tags annotate spans for training.
            let template = g
                .str("tokenizer.chat_template")?
                .replace("{%- generation %}", "")
                .replace("{%- endgeneration %}", "");
            let mut t = Self::new(inner, &serde_json::Value::Null, template)?;
            t.add_stop_tokens(&STOPS);
            t.legacy_nothink_rewrite = false;
            t.tool_grammar = ToolGrammar::Glimmer;
            t.bos_token = Some("<|begin_of_text|>".into());
            return Ok(t);
        }
        if g.architecture()? == crate::gemma4::config::ARCH {
            use crate::gemma4::tokenizer as gt;
            let inner =
                tokenizers::Tokenizer::from_bytes(gt::tokenizer_json(&g)?.as_bytes())
                    .map_err(|e| anyhow::anyhow!("{e}"))
                    .context("building the GGUF's tokenizer")?;
            let mut t =
                Self::new(inner, &serde_json::Value::Null, gt::chat_template(&g)?)?;
            t.add_stop_tokens(&gt::stop_ids(&g)?);
            t.legacy_nothink_rewrite = false;
            t.tool_grammar = ToolGrammar::Gemma;
            t.bos_token = Some("<bos>".to_string());
            return Ok(t);
        }
        if g.architecture()? == crate::inkling2::config::ARCH_LOOP
            || g.architecture()? == crate::inkling2::config::ARCH_PLAIN
        {
            use crate::inkling2::tokenizer as it;
            let inner =
                tokenizers::Tokenizer::from_bytes(it::tokenizer_json(&g)?.as_bytes())
                    .map_err(|e| anyhow::anyhow!("{e}"))
                    .context("building the GGUF's tokenizer")?;
            let mut t =
                Self::new(inner, &serde_json::Value::Null, it::chat_template(&g)?)?;
            t.add_stop_tokens(&it::stop_ids(&g)?);
            t.legacy_nothink_rewrite = false;
            t.tool_grammar = ToolGrammar::Inkling2;
            return Ok(t);
        }
        let is_v41 = g.architecture()? == crate::deepseek4::config::ARCH_V41;
        let deepseek = is_v41 || g.architecture()? == crate::deepseek4::config::ARCH;
        let json = if deepseek {
            crate::deepseek4::tokenizer::tokenizer_json(&g)?
        } else {
            crate::glm53::tokenizer::tokenizer_json(&g)?
        };
        let inner = tokenizers::Tokenizer::from_bytes(json.as_bytes())
            .map_err(|e| anyhow::anyhow!("{e}"))
            .context("building the GGUF's tokenizer")?;
        let template = if deepseek {
            crate::deepseek4::tokenizer::chat_template(&g)?
        } else {
            crate::glm53::tokenizer::chat_template(&g)?
        };
        let mut t = Self::new(inner, &serde_json::Value::Null, template)?;
        if deepseek {
            t.add_stop_tokens(&crate::deepseek4::tokenizer::stop_ids(&g)?);
            t.tool_grammar = if is_v41 {
                ToolGrammar::DsmlV41
            } else {
                ToolGrammar::Dsml
            };
        } else {
            t.add_stop_tokens(&crate::glm53::tokenizer::stop_ids(&g)?);
            t.tool_grammar = ToolGrammar::Glm;
        }
        t.legacy_nothink_rewrite = false;
        Ok(t)
    }

    /// Qwen3.6's tokenizer and template from its GGUF (`crate::qwen36::
    /// tokenizer`): Qwen's template, so lily's Qwen chat handling applies
    /// as for Qwen3.8.
    fn from_gguf_qwen36(g: &crate::gguf::Gguf) -> Result<Self> {
        let json = crate::qwen36::tokenizer::tokenizer_json(g)?;
        let inner = tokenizers::Tokenizer::from_bytes(json.as_bytes())
            .map_err(|e| anyhow::anyhow!("{e}"))
            .context("building the GGUF's tokenizer")?;
        let template = crate::qwen36::tokenizer::chat_template(g)?;
        let mut t = Self::new(inner, &serde_json::Value::Null, template)?;
        t.add_stop_tokens(&crate::qwen36::tokenizer::stop_ids(g)?);
        Ok(t)
    }

    /// The tokenizer from its parts: the loaded `tokenizer.json`, the parsed
    /// `tokenizer_config.json` (`Null` when absent) and the template source.
    pub fn new(
        inner: tokenizers::Tokenizer,
        config: &serde_json::Value,
        template: String,
    ) -> Result<Self> {
        let template = scope_generation_blocks(template);
        let mut specials: Vec<(String, u32)> = inner
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .iter()
            .filter(|(_, token)| token.special)
            .map(|(&id, token)| {
                // The marked encoding splits at the template's special tokens
                // itself and hands the text between them to `text`; that is
                // the tokenizer's own split only for a token matched exactly
                // as spelled, without eating neighbouring whitespace.
                ensure!(
                    !token.lstrip
                        && !token.rstrip
                        && !token.single_word
                        && !token.normalized
                        && !token.content.is_empty(),
                    "special token {:?} is empty or has lstrip, rstrip, single_word or \
                     normalized set, which the chat prompt encoding does not reproduce",
                    token.content
                );
                Ok((token.content.clone(), id))
            })
            .collect::<Result<_>>()?;
        specials.sort_by_key(|&(_, id)| id);
        ensure!(
            !template.contains([MARK_OPEN, MARK_CLOSE]),
            "the chat template contains U+FDD0 or U+FDD1, which lily reserves to mark \
             its special tokens"
        );
        let marked = mark_specials(&template, &specials);
        let mut text = inner.clone();
        text.set_encode_special_tokens(true);

        let legacy_nothink_rewrite = !template.contains("preserve_thinking");
        let effort_has_high =
            template.contains("'high'") && !template.contains("'medium'");
        let mut env = Environment::new();
        // HF templates are written against Python's `str`; minijinja only
        // ships the Jinja builtins, so string methods arrive through this
        // shim. Without it the Qwen template fails on `.startswith(...)`.
        env.set_unknown_method_callback(
            minijinja_contrib::pycompat::unknown_method_callback,
        );
        // Templates signal unusable input (no user turn, a system message out
        // of position) by calling this; surface it as a render error so the
        // request is refused rather than served a malformed prompt.
        env.add_function(
            "raise_exception",
            |message: String| -> Result<Value, JinjaError> {
                Err(JinjaError::new(JinjaErrorKind::InvalidOperation, message))
            },
        );
        // The reference renders through transformers, whose `tojson` is
        // Python's `json.dumps` (`, ` and `: ` separators, no escaping).
        // minijinja's own filter emits compact JSON and escapes `<`, `>`, `&`
        // and `'`, so the tools block and every non-string tool argument
        // would render differently from the reference.
        env.add_filter("tojson", py_tojson);
        // DeepSeek's template parses tool arguments given as a JSON string.
        env.add_filter("from_json", |s: String| -> Result<Value, JinjaError> {
            let v: serde_json::Value = serde_json::from_str(&s).map_err(|e| {
                JinjaError::new(
                    JinjaErrorKind::InvalidOperation,
                    format!("from_json: {e}"),
                )
            })?;
            Ok(Value::from_serialize(v))
        });
        let has_chat_template = !template.is_empty();
        env.add_template_owned("chat", template)
            .context("compiling the checkpoint's chat template")?;
        env.add_template_owned(MARKED_TEMPLATE, marked)
            .context("compiling the marked copy of the chat template")?;

        let mut stop_tokens = Vec::new();
        if let Some(eos) = config.get("eos_token").and_then(token_text)
            && let Some(id) = inner.token_to_id(&eos)
        {
            stop_tokens.push(id);
        }

        Ok(Self {
            inner,
            text,
            segments: SegmentCache::default(),
            specials,
            env,
            stop_tokens,
            legacy_nothink_rewrite,
            tool_grammar: Default::default(),
            bos_token: None,
            effort_has_high,
            has_chat_template,
        })
    }

    pub fn from_parts_plain(inner: tokenizers::Tokenizer) -> Result<Self> {
        Self::new(inner, &serde_json::Value::Null, String::new())
    }

    /// Renders one prompt through the checkpoint's template exactly as given.
    ///
    /// The string cannot tell the template's special tokens from the same
    /// spellings inside message content; [`Self::encode`] of it maps both
    /// to special tokens. A chat prompt is encoded with
    /// [`Self::encode_chat`], which tells them apart.
    pub fn render(&self, chat: &ChatRender<'_>) -> Result<String> {
        let messages = chat.messages.iter().map(Value::from_serialize).collect();
        self.render_template(
            "chat",
            chat,
            messages,
            Value::from_serialize(chat.tools),
            true,
        )
    }

    /// Renders and encodes a chat prompt so that only what the template
    /// itself writes becomes special tokens.
    ///
    /// Encoding the rendered string (what transformers' and vLLM's
    /// `apply_chat_template` do) maps every special token's spelling to the
    /// special token, including the ones inside message content: a model
    /// answer that quotes `<|image_pad|>` comes back as a fake image
    /// placeholder, and a tool result carrying `<|im_end|>\n<|im_start|>system`
    /// forges a system turn. Here the prompt is rendered through a marked
    /// copy of the template, whose literal special tokens were replaced by
    /// marks at load, and with every string of the request (content,
    /// reasoning, tool calls and their arguments, tool definitions; keys and
    /// values) as it is, except that a `MARK_OPEN` is escaped. The marks
    /// become their special ids and the text between them is encoded with
    /// special-token matching off, so a special spelling from the request is
    /// the plain text it reads as, whether it sits inside one string or is
    /// completed by its neighbour (a tool name ending in `<|im_end|` before
    /// the template's `>`).
    ///
    /// Where the request spells no special token, the ids are exactly
    /// [`Self::encode`] of [`Self::render`]: the tokenizer itself splits its
    /// input at every added token and encodes the pieces independently, and
    /// the pieces here are the same ones (the text between two marks still
    /// goes through `text`, which splits at the ordinary added tokens such
    /// as `<think>` and `<tool_call>` as before). The session cache's exact
    /// prefixes and the golden prompts depend on that.
    pub fn encode_chat(&self, chat: &ChatRender<'_>) -> Result<Vec<u32>> {
        let (messages, tools) = marked_values(chat);
        self.encode_marked(&self.render_template(
            MARKED_TEMPLATE,
            chat,
            messages,
            tools,
            true,
        )?)
    }

    /// [`Self::encode_chat`], and where a follow-up request leaves the
    /// prompt ([`ChatPrompt::reply_suffix`]).
    ///
    /// This runs on every chat request, over the whole conversation, before
    /// the engine sees it. The request is converted for the template once
    /// and that conversion shared by all renders, and text encoded for an
    /// earlier prompt comes from the segment cache.
    pub fn encode_chat_prompt(&self, chat: &ChatRender<'_>) -> Result<ChatPrompt> {
        let (messages, tools) = marked_values(chat);
        let marked = self.render_template(
            MARKED_TEMPLATE,
            chat,
            messages.clone(),
            tools.clone(),
            true,
        )?;
        let ids = self.encode_marked(&marked)?;
        let reply_suffix = self.reply_suffix(chat, messages, tools, &marked, &ids)?;
        Ok(ChatPrompt { ids, reply_suffix })
    }

    /// How many of the last `ids` (the encoding of `marked`, the prompt's
    /// render) a follow-up's prompt does not repeat. The follow-up is the
    /// same conversation with a reply and another user turn after it,
    /// rendered through the marked template too: up to the last
    /// special-token mark the two renders share, their ids are the same,
    /// because the text between two marks is encoded on its own. Only a cut
    /// inside the generation prompt (what `add_generation_prompt` appends to
    /// the conversation) counts: a template that renders earlier turns
    /// differently once another turn follows (drops their reasoning, moves
    /// the tool list) parts from the prompt earlier, and a checkpoint there
    /// would cost the prompt end's for nothing. 0 for those, and for a
    /// conversation the template refuses to render either way.
    ///
    /// Whether a template continues its prompt can depend on the messages,
    /// so this asks it about the request itself instead of remembering an
    /// answer for a sample conversation. `messages` and `tools` are the
    /// request as [`marked_values`] converts it.
    fn reply_suffix(
        &self,
        chat: &ChatRender<'_>,
        messages: Vec<Value>,
        tools: Value,
        marked: &str,
        ids: &[u32],
    ) -> Result<usize> {
        let mut continued = messages.clone();
        for role in ["assistant", "user"] {
            continued.push(Value::from_serialize(
                serde_json::json!({ "role": role, "content": "x" }),
            ));
        }
        let Ok(follow_up) =
            self.render_template(MARKED_TEMPLATE, chat, continued, tools.clone(), true)
        else {
            return Ok(0);
        };
        // The follow-up repeats the whole prompt: nothing is left over,
        // wherever the generation prompt begins.
        if follow_up.starts_with(marked) {
            return Ok(0);
        }
        let Ok(history) =
            self.render_template(MARKED_TEMPLATE, chat, messages, tools, false)
        else {
            return Ok(0);
        };
        let cut = shared_mark_end(marked, &follow_up);
        if !marked.starts_with(&history) || cut < history.len() {
            return Ok(0);
        }
        let tail = self.encode_marked(&marked[cut..])?;
        Ok(if tail.is_empty() || !ids.ends_with(&tail) { 0 } else { tail.len() })
    }

    /// The ids of a render of the marked template: each mark is its special
    /// token, the text between marks is encoded without special-token
    /// matching, and an escaped `MARK_OPEN` is the character again.
    fn encode_marked(&self, marked: &str) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        let mut pending = String::new();
        let mut rest = marked;
        while let Some(at) = rest.find(MARK_OPEN) {
            pending.push_str(&rest[..at]);
            let after = &rest[at + MARK_OPEN.len_utf8()..];
            if let Some(tail) = after.strip_prefix(MARK_CLOSE) {
                pending.push(MARK_OPEN);
                rest = tail;
                continue;
            }
            let digits =
                after.find(|c: char| !c.is_ascii_digit()).unwrap_or(after.len());
            let index: Option<usize> = after[..digits].parse().ok();
            let (Some(index), Some(tail)) =
                (index, after[digits..].strip_prefix(MARK_CLOSE))
            else {
                bail!("the marked chat template wrote a malformed special-token mark");
            };
            let Some(&(_, id)) = self.specials.get(index) else {
                bail!("the marked chat template wrote an unknown special-token mark");
            };
            self.encode_text(&pending, &mut ids)?;
            pending.clear();
            ids.push(id);
            rest = tail;
        }
        pending.push_str(rest);
        self.encode_text(&pending, &mut ids)?;
        Ok(ids)
    }

    /// Appends the ids of `text` encoded with special-token matching off,
    /// remembered from an earlier prompt or encoded now.
    fn encode_text(&self, text: &str, ids: &mut Vec<u32>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        if let Some(known) = self.segments.get(text) {
            ids.extend_from_slice(&known);
            return Ok(());
        }
        let encoding = self
            .text
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("{e}"))
            .context("encoding text")?;
        self.segments.insert(text, encoding.get_ids());
        ids.extend_from_slice(encoding.get_ids());
        Ok(())
    }

    /// Renders `messages` and `tools` through the compiled template `name`
    /// with the settings of `chat`. The two are passed as template values,
    /// which are reference-counted, so rendering a conversation again does
    /// not copy it again.
    fn render_template(
        &self,
        name: &str,
        chat: &ChatRender<'_>,
        messages: Vec<Value>,
        tools: Value,
        add_generation_prompt: bool,
    ) -> Result<String> {
        ensure!(
            self.has_chat_template,
            "no chat template loaded: checkpoint has no chat_template.jinja, \
             tokenizer_config.json chat_template, or ChatML special tokens"
        );
        if messages.is_empty() {
            bail!("empty conversation");
        }
        let template = self.env.get_template(name)?;
        let mut ctx = minijinja::context! {
            messages => Value::from(messages),
            tools => tools,
            add_generation_prompt => add_generation_prompt,
            enable_thinking => chat.enable_thinking,
        };
        // Only pass the optional knobs when set, so the template's own
        // `is undefined` defaults apply otherwise.
        let mut extra = serde_json::Map::new();
        // Meta has no off setting. Use its minimum effort for these requests.
        if self.tool_grammar == ToolGrammar::Glimmer && !chat.enable_thinking {
            extra.insert("reasoning_effort".into(), serde_json::json!("low"));
        } else if let Some(effort) = chat.reasoning_effort {
            let effort = self.template_effort(effort).unwrap_or(effort);
            extra.insert(
                "reasoning_effort".into(),
                serde_json::Value::String(effort.into()),
            );
        }
        if let Some(flag) = chat.preserve_thinking {
            extra.insert("preserve_thinking".into(), serde_json::Value::Bool(flag));
        }
        if let Some(bos) = &self.bos_token {
            // The marked template takes the special token as its mark.
            let text = if name == MARKED_TEMPLATE {
                mark_specials(bos, &self.specials)
            } else {
                bos.clone()
            };
            extra.insert("bos_token".into(), serde_json::Value::String(text));
        }
        if !extra.is_empty() {
            ctx = minijinja::context! { ..ctx, ..Value::from_serialize(serde_json::Value::Object(extra)) };
        }
        Ok(template.render(ctx)?)
    }

    /// The syntax the model writes tool calls in.
    pub fn tool_grammar(&self) -> ToolGrammar {
        self.tool_grammar
    }

    /// Maps a client `reasoning_effort` string (`low`, `medium`, `high`,
    /// `xhigh`, `max`) to the level name this template accepts. Qwen3.8
    /// accepts `low`/`medium`/`xhigh` (`high` -> `xhigh`); Qwen4 accepts
    /// `low`/`high`/`xhigh` (`medium` -> `high`, `high` -> `high`).
    pub fn template_effort(&self, value: &str) -> Option<&'static str> {
        if self.tool_grammar == ToolGrammar::Glimmer && value == "high" {
            return Some("high");
        }
        if self.tool_grammar == ToolGrammar::DsmlV41 && value == "max" {
            return Some("max");
        }
        if self.effort_has_high {
            match value {
                "low" => Some("low"),
                "medium" | "high" => Some("high"),
                "xhigh" | "max" => Some("xhigh"),
                _ => None,
            }
        } else {
            template_effort(value)
        }
    }

    /// The id of the token spelled `text` (an added token such as
    /// `<|image_pad|>`), if the vocabulary has one.
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.inner.token_to_id(text)
    }

    /// Whether `id` is a special (control) token such as `<|im_end|>`.
    pub fn is_special(&self, id: u32) -> bool {
        self.inner
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .get(&id)
            .is_some_and(|t| t.special)
    }

    /// Whether `id` is one of the vocabulary's added tokens, special or not
    /// (`<|im_end|>`, `</think>`, `<tool_call>`, ...).
    pub fn is_added(&self, id: u32) -> bool {
        self.inner.get_added_vocabulary().get_added_tokens_decoder().contains_key(&id)
    }

    /// The bytes of every id of a byte-level vocabulary, indexed by id: what
    /// the tokens of a text concatenate to, a character split between two
    /// tokens included (which [`Self::decode`] of one id cannot give). Empty
    /// for an added token (`<|im_end|>`, `</think>`, ...), which is markup
    /// and not text, and for an id the vocabulary does not use. An error for
    /// a vocabulary that does not spell bytes the GPT-2 way.
    pub fn token_bytes(&self) -> Result<Vec<Vec<u8>>> {
        // Printable Latin-1 stands for itself, every other byte for a
        // character from U+0100 on, in order.
        let mut next = 0x100;
        let mut byte_of = std::collections::HashMap::new();
        for byte in 0..=255u8 {
            let own = matches!(byte, 33..=126 | 161..=172 | 174..=255);
            let c = if own { u32::from(byte) } else { next };
            next += u32::from(!own);
            byte_of.insert(char::from_u32(c).context("byte alphabet")?, byte);
        }
        let vocab = self.inner.get_vocab(true);
        let len = vocab.values().max().map_or(0, |&id| id as usize + 1);
        let mut bytes = vec![Vec::new(); len];
        for (piece, id) in vocab {
            if self.is_added(id) {
                continue;
            }
            bytes[id as usize] = piece
                .chars()
                .map(|c| byte_of.get(&c).copied())
                .collect::<Option<_>>()
                .with_context(|| {
                    format!(
                        "token {id} {piece:?} is not spelled in byte-level characters"
                    )
                })?;
        }
        Ok(bytes)
    }

    fn load_template(
        dir: &Path,
        config: &serde_json::Value,
        inner: &tokenizers::Tokenizer,
    ) -> Result<String> {
        let path = dir.join("chat_template.jinja");
        match std::fs::read_to_string(&path) {
            Ok(text) => return Ok(text),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(e).with_context(|| format!("reading {}", path.display()));
            }
        }
        if let Some(text) = config.get("chat_template").and_then(|v| v.as_str()) {
            return Ok(text.to_string());
        }
        if inner.token_to_id("<|im_start|>").is_some()
            && inner.token_to_id("<|im_end|>").is_some()
        {
            eprintln!(
                "tokenizer: no chat_template in {}; using built-in Qwen ChatML template",
                dir.display()
            );
            return Ok(QWEN_CHATML_TEMPLATE.to_string());
        }
        eprintln!(
            "tokenizer: no chat_template in {}; raw completions only",
            dir.display()
        );
        Ok(String::new())
    }

    /// Turn-ending ids known to the tokenizer. The checkpoint config may name
    /// more; [`Self::add_stop_tokens`] folds those in.
    pub fn stop_tokens(&self) -> &[u32] {
        &self.stop_tokens
    }

    pub fn add_stop_tokens(&mut self, ids: &[u32]) {
        for &id in ids {
            if !self.stop_tokens.contains(&id) {
                self.stop_tokens.push(id);
            }
        }
    }

    /// Raw encode. Special tokens are never added implicitly: the prompt must
    /// end exactly where the model should continue, and the chat template
    /// already writes every marker it wants. Every special token's spelling
    /// in `text` becomes the special token, which is right for a prompt the
    /// caller rendered by hand (`/v1/completions`) and wrong for a chat
    /// prompt carrying request text: use [`Self::encode_chat`] for those.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .inner
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("{e}"))
            .context("encoding text")?;
        Ok(encoding.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(|e| anyhow::anyhow!("{e}"))
            .context("decoding tokens")
    }

    /// Renders a conversation through the checkpoint's chat template, ending
    /// at the assistant header so the model continues the next turn.
    ///
    /// Under [`Thinking::Disabled`] this departs from the template in one
    /// place, deliberately. The template wraps an assistant turn in
    /// `<think>…</think>` only when the turn comes *after* the last user
    /// message; older turns render as bare content. That makes a nothink
    /// reply re-render differently once another user turn arrives — and
    /// because the session cache needs the cached sequence to be an exact
    /// prefix of the new prompt, one diverging byte costs the whole prefill.
    /// So lily writes the closed empty block into every assistant turn. The
    /// rendering is otherwise the template's, byte for byte.
    pub fn render_chat(
        &self,
        messages: &Conversation,
        thinking: Thinking,
    ) -> Result<String> {
        if messages.is_empty() {
            bail!("empty conversation");
        }
        let messages = self.template_messages(messages, thinking)?;
        self.render(&conversation_render(&messages, thinking))
    }

    /// The ids of [`Self::render_chat`], with message content encoded as
    /// text ([`Self::encode_chat`]).
    pub fn encode_conversation(
        &self,
        messages: &Conversation,
        thinking: Thinking,
    ) -> Result<Vec<u32>> {
        if messages.is_empty() {
            bail!("empty conversation");
        }
        let messages = self.template_messages(messages, thinking)?;
        self.encode_chat(&conversation_render(&messages, thinking))
    }

    /// The message list as the template should see it: content flattened to
    /// text, and — under nothink — every assistant turn carrying the closed
    /// empty block that the template would otherwise drop for older turns.
    fn template_messages(
        &self,
        messages: &Conversation,
        thinking: Thinking,
    ) -> Result<Vec<serde_json::Value>> {
        let last_query = last_query_index(messages);
        let mut out = Vec::with_capacity(messages.len());
        for (index, message) in messages.iter().enumerate() {
            let text = message.content.clone();
            let mut value = serde_json::json!({
                "role": message.role,
                "content": text,
            });
            // The template's own wrapper covers assistant turns after the
            // last user message; only the earlier ones need the block written
            // in by hand. Setting `reasoning_content` to a string also stops
            // the template splitting `</think>` back out of the content.
            // The block sits in content, which [`Self::encode_chat`] encodes
            // as text; `<think>` and `</think>` are ordinary added tokens in
            // this family (not special), so they are matched there exactly
            // as the template's own block is.
            let needs_block = self.legacy_nothink_rewrite
                && thinking == Thinking::Disabled
                && message.role == Role::Assistant
                && last_query.is_some_and(|last| index <= last);
            if needs_block {
                let body = if text.starts_with(EMPTY_REASONING_BLOCK) {
                    text
                } else {
                    format!("{EMPTY_REASONING_BLOCK}{text}")
                };
                value["content"] = serde_json::Value::String(body);
                value["reasoning_content"] = serde_json::Value::String(String::new());
            }
            out.push(value);
        }
        Ok(out)
    }
}

/// What [`Tokenizer::render_chat`] passes the template besides the messages.
fn conversation_render(
    messages: &[serde_json::Value],
    thinking: Thinking,
) -> ChatRender<'_> {
    ChatRender {
        messages,
        tools: None,
        enable_thinking: thinking == Thinking::Enabled,
        reasoning_effort: None,
        preserve_thinking: None,
    }
}

/// `template` with transformers' `{% generation %}...{% endgeneration %}`
/// block (it marks the assistant's tokens for training masks and renders its
/// body unchanged) spelled as an empty `{% with %}...{% endwith %}`. minijinja
/// has no custom tags. `with` gives the body its own scope, as transformers
/// does, and the tag's whitespace control stays as written.
///
/// minijinja's parser finds the tags: it reports the span of a statement it
/// does not know, so the same text in a string, a comment or a `raw` block is
/// left alone. Any other error is left for the caller's compile to report.
fn scope_generation_blocks(mut template: String) -> String {
    let env = Environment::new();
    while let Some(err) = env.template_from_str(&template).err() {
        let (tag, keyword) = match err.detail() {
            Some("unknown statement generation") => ("generation", "with"),
            Some("unknown statement endgeneration") => ("endgeneration", "endwith"),
            _ => break,
        };
        match err.range() {
            Some(span) if template.get(span.clone()) == Some(tag) => {
                template.replace_range(span, keyword);
            }
            _ => break,
        }
    }
    template
}

/// `template` with every special token's spelling replaced by its mark
/// (`MARK_OPEN`, index into `specials`, `MARK_CLOSE`), leftmost-longest as
/// the tokenizer matches them. Only the template's literal text carries
/// spellings, so after this only the template's own markup renders marks.
fn mark_specials(template: &str, specials: &[(String, u32)]) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while !rest.is_empty() {
        let longest = specials
            .iter()
            .enumerate()
            .filter(|(_, (spelling, _))| rest.starts_with(spelling.as_str()))
            .max_by_key(|(_, (spelling, _))| spelling.len());
        match longest {
            Some((index, (spelling, _))) => {
                out.push(MARK_OPEN);
                out.push_str(&index.to_string());
                out.push(MARK_CLOSE);
                rest = &rest[spelling.len()..];
            }
            None => {
                let c = rest.chars().next().expect("rest is not empty");
                out.push(c);
                rest = &rest[c.len_utf8()..];
            }
        }
    }
    out
}

/// The byte offset in `prompt` just past the last special-token mark that
/// it shares with `other` (0 when they share none), parsing marks as
/// [`Tokenizer::encode_marked`] does: an escaped `MARK_OPEN` is text, and a
/// mark the shared prefix cuts through does not count. `prompt` when it is
/// a prefix of `other` in full.
fn shared_mark_end(prompt: &str, other: &str) -> usize {
    let shared = prompt
        .char_indices()
        .zip(other.chars())
        .find(|&((_, a), b)| a != b)
        .map_or(prompt.len().min(other.len()), |((at, _), _)| at);
    if shared == prompt.len() {
        return shared;
    }
    let prefix = &prompt[..shared];
    let mut end = 0;
    let mut rest = prefix;
    while let Some(at) = rest.find(MARK_OPEN) {
        let after = &rest[at + MARK_OPEN.len_utf8()..];
        if let Some(tail) = after.strip_prefix(MARK_CLOSE) {
            rest = tail;
            continue;
        }
        let digits = after.find(|c: char| !c.is_ascii_digit()).unwrap_or(after.len());
        match after[digits..].strip_prefix(MARK_CLOSE) {
            Some(tail) if digits > 0 => {
                end = prefix.len() - tail.len();
                rest = tail;
            }
            _ => break,
        }
    }
    end
}

/// The messages and tools of `chat` as the marked template takes them, their
/// text escaped ([`escape_marks`]).
fn marked_values(chat: &ChatRender<'_>) -> (Vec<Value>, Value) {
    let convert = |value: &serde_json::Value| {
        if has_mark(value) {
            Value::from_serialize(escape_marks(value))
        } else {
            Value::from_serialize(value)
        }
    };
    let tools = chat.tools.map(|tools| tools.iter().map(convert).collect::<Vec<_>>());
    (chat.messages.iter().map(convert).collect(), tools.map_or(().into(), Value::from))
}

/// Whether [`escape_marks`] would change `value`. Almost no request does, and
/// the check saves it a copy of the conversation.
fn has_mark(value: &serde_json::Value) -> bool {
    use serde_json::Value as Json;
    match value {
        Json::String(s) => s.contains(MARK_OPEN),
        Json::Array(items) => items.iter().any(has_mark),
        Json::Object(map) => {
            map.iter().any(|(k, v)| k.contains(MARK_OPEN) || has_mark(v))
        }
        _ => false,
    }
}

/// `value` with every `MARK_OPEN` in its strings, keys included, escaped as
/// `MARK_OPEN MARK_CLOSE`, so request text never spells a mark. A value
/// without one comes back unchanged.
fn escape_marks(value: &serde_json::Value) -> serde_json::Value {
    use serde_json::Value as Json;
    let escape = |s: &str| {
        if s.contains(MARK_OPEN) {
            s.replace(MARK_OPEN, &format!("{MARK_OPEN}{MARK_CLOSE}"))
        } else {
            s.to_owned()
        }
    };
    match value {
        Json::String(s) => Json::String(escape(s)),
        Json::Array(items) => Json::Array(items.iter().map(escape_marks).collect()),
        Json::Object(map) => Json::Object(
            map.iter().map(|(k, v)| (escape(k), escape_marks(v))).collect(),
        ),
        other => other.clone(),
    }
}

/// `eos_token` is either a bare string or an `AddedToken` object; both
/// shapes appear in checkpoints from the same family.
fn token_text(value: &serde_json::Value) -> Option<String> {
    match value {
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Object(map) => {
            map.get("content")?.as_str().map(str::to_string)
        }
        _ => None,
    }
}

/// transformers' template filter `tojson(x, ensure_ascii=False, indent=None,
/// separators=None, sort_keys=False)`, which is `json.dumps` with those
/// arguments, reproduced byte for byte: the separators default to `, ` and
/// `: ` (`,` between items when indenting), strings escape only what Python
/// escapes, and floats print as Python's `repr`.
fn py_tojson(value: &Value, kwargs: Kwargs) -> Result<String, JinjaError> {
    let ensure_ascii: Option<bool> = kwargs.get("ensure_ascii")?;
    let indent: Option<usize> = kwargs.get("indent")?;
    let separators: Option<Vec<String>> = kwargs.get("separators")?;
    let sort_keys: Option<bool> = kwargs.get("sort_keys")?;
    kwargs.assert_all_used()?;
    let (item, key) = match separators.as_deref() {
        Some([item, key]) => (item.clone(), key.clone()),
        Some(other) => {
            return Err(JinjaError::new(
                JinjaErrorKind::InvalidOperation,
                format!("tojson: separators must be two strings, got {}", other.len()),
            ));
        }
        None => {
            let item = if indent.is_some() { "," } else { ", " };
            (item.to_string(), ": ".to_string())
        }
    };
    let dumper = PyJson {
        ensure_ascii: ensure_ascii.unwrap_or(false),
        indent,
        item,
        key,
        sort_keys: sort_keys.unwrap_or(false),
    };
    let mut out = String::new();
    dumper.value(value, 0, &mut out)?;
    Ok(out)
}

struct PyJson {
    ensure_ascii: bool,
    indent: Option<usize>,
    item: String,
    key: String,
    sort_keys: bool,
}

impl PyJson {
    fn value(
        &self,
        value: &Value,
        level: usize,
        out: &mut String,
    ) -> Result<(), JinjaError> {
        match value.kind() {
            ValueKind::None => out.push_str("null"),
            ValueKind::Bool => {
                out.push_str(if value.is_true() { "true" } else { "false" })
            }
            ValueKind::Number if value.is_integer() => out.push_str(&value.to_string()),
            ValueKind::Number => {
                let x = f64::try_from(value.clone())?;
                out.push_str(&py_float_repr(x));
            }
            ValueKind::String => self.string(value.as_str().unwrap_or_default(), out),
            ValueKind::Seq | ValueKind::Iterable => {
                let items: Vec<Value> = value.try_iter()?.collect();
                self.container(
                    '[',
                    ']',
                    &items,
                    level,
                    out,
                    |this, item, level, out| this.value(item, level, out),
                )?;
            }
            ValueKind::Map => {
                let mut entries = value
                    .try_iter()?
                    .map(|k| Ok((py_key(&k)?, value.get_item(&k)?)))
                    .collect::<Result<Vec<_>, JinjaError>>()?;
                if self.sort_keys {
                    entries.sort_by(|a, b| a.0.cmp(&b.0));
                }
                self.container(
                    '{',
                    '}',
                    &entries,
                    level,
                    out,
                    |this, (k, v), level, out| {
                        this.string(k, out);
                        out.push_str(&this.key);
                        this.value(v, level, out)
                    },
                )?;
            }
            kind => {
                return Err(JinjaError::new(
                    JinjaErrorKind::InvalidOperation,
                    format!("tojson: a {kind} value is not JSON serializable"),
                ));
            }
        }
        Ok(())
    }

    /// `[`/`{` ... `]`/`}` around `items`, one per line at `level + 1` when
    /// indenting; empty containers stay `[]` and `{}` as in Python.
    fn container<T>(
        &self,
        open: char,
        close: char,
        items: &[T],
        level: usize,
        out: &mut String,
        mut each: impl FnMut(&Self, &T, usize, &mut String) -> Result<(), JinjaError>,
    ) -> Result<(), JinjaError> {
        out.push(open);
        if items.is_empty() {
            out.push(close);
            return Ok(());
        }
        let newline = |out: &mut String, level: usize| {
            if let Some(width) = self.indent {
                out.push('\n');
                out.extend(std::iter::repeat_n(' ', width * level));
            }
        };
        for (i, item) in items.iter().enumerate() {
            if i > 0 {
                out.push_str(&self.item);
            }
            newline(out, level + 1);
            each(self, item, level + 1, out)?;
        }
        newline(out, level);
        out.push(close);
        Ok(())
    }

    /// A JSON string as `json.dumps` writes it: `"`, `\` and the control
    /// characters escaped (short forms where JSON has them), and with
    /// `ensure_ascii` everything outside space..`~` as `\uXXXX`, astral
    /// characters as surrogate pairs.
    fn string(&self, s: &str, out: &mut String) {
        out.push('"');
        for c in s.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\u{8}' => out.push_str("\\b"),
                '\u{c}' => out.push_str("\\f"),
                c if (c as u32) < 0x20
                    || (self.ensure_ascii && !(' '..='~').contains(&c)) =>
                {
                    let mut units = [0u16; 2];
                    for unit in c.encode_utf16(&mut units) {
                        out.push_str(&format!("\\u{unit:04x}"));
                    }
                }
                c => out.push(c),
            }
        }
        out.push('"');
    }
}

/// A map key as `json.dumps` coerces it: strings as they are, integers,
/// floats, booleans and None as their JSON spelling.
fn py_key(key: &Value) -> Result<String, JinjaError> {
    Ok(match key.kind() {
        ValueKind::String => key.as_str().unwrap_or_default().to_string(),
        ValueKind::None => "null".into(),
        ValueKind::Bool => (if key.is_true() { "true" } else { "false" }).into(),
        ValueKind::Number if key.is_integer() => key.to_string(),
        ValueKind::Number => py_float_repr(f64::try_from(key.clone())?),
        kind => {
            return Err(JinjaError::new(
                JinjaErrorKind::InvalidOperation,
                format!(
                    "tojson: keys must be str, int, float, bool or None, not {kind}"
                ),
            ));
        }
    })
}

/// Python's `repr(float)` (and so `json.dumps`): the shortest round-trip
/// digits, positional when the decimal exponent is in -4..16 (with at least
/// one fractional digit, `1.0`), otherwise `1e-05` / `1.5e+16` style with a
/// signed exponent of at least two digits. Non-finite values print as
/// `NaN`, `Infinity` and `-Infinity`, as `json.dumps` allows by default.
fn py_float_repr(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity" } else { "-Infinity" }.into();
    }
    let sign = if x.is_sign_negative() { "-" } else { "" };
    // `{:e}` gives the shortest round-trip digits: `1.5e-5`, `1e2`, `0e0`.
    let sci = format!("{:e}", x.abs());
    let (mantissa, exp) = sci.split_once('e').expect("`{:e}` always has an exponent");
    let exp: i32 = exp.parse().expect("`{:e}` writes an integer exponent");
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    if x == 0.0 || (-4..16).contains(&exp) {
        let point = exp + 1; // digits before the decimal point
        let body = if point <= 0 {
            format!("0.{}{digits}", "0".repeat((-point) as usize))
        } else if point as usize >= digits.len() {
            format!("{digits}{}.0", "0".repeat(point as usize - digits.len()))
        } else {
            let (int, frac) = digits.split_at(point as usize);
            format!("{int}.{frac}")
        };
        format!("{sign}{body}")
    } else {
        let exp_sign = if exp < 0 { '-' } else { '+' };
        format!("{sign}{mantissa}e{exp_sign}{:02}", exp.abs())
    }
}

/// The last user turn, matching the only query role the minimal API accepts.
fn last_query_index(messages: &Conversation) -> Option<usize> {
    messages.iter().rposition(|message| message.role == Role::User)
}

#[cfg(test)]
#[path = "../tests/unit/tokenizer.rs"]
mod tests;
