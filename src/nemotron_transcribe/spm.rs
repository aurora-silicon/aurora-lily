//! The SentencePiece tokenizer of the CTC timestamp head: the model is the
//! serialized `ModelProto` stored base64 in the encoder GGUF under
//! `ctc.tokenizer.spm_model`, and the aligner (`super::align`) needs exactly
//! what NeMo-Speech.cpp gets from libsentencepiece (pinned there at commit
//! 31646a46, v0.2.1): `Encode`, `PieceToId`, `IdToPiece`, `Decode` and
//! `Normalize`. A transcript whose per-word and per-stream encodings disagree
//! is rejected, and the CTC targets are these ids, so an approximation would
//! change which requests align and where.
//!
//! The released head's model is BPE (`trainer_spec.model_type = 2`, 23862
//! pieces, 48 user-defined tags such as `<ev:breath>` and `<spk:0>`, no byte
//! fallback) with the `nmt_nfkc` normalizer as a precompiled charsmap
//! (`add_dummy_prefix`, `remove_extra_whitespaces = false`). This module ports
//! the pieces of libsentencepiece that path runs, line for line where the
//! result depends on it:
//!
//! - the protobuf wire format of `ModelProto` (hand-written: four messages and
//!   a dozen fields do not earn a protobuf code generator);
//! - `normalizer::Normalizer` with its Darts-clone double-array lookup of the
//!   precompiled charsmap and the user-defined-symbol prefix matcher;
//! - `bpe::Model::SampleEncode` without dropout (the agenda's tie order: higher
//!   score, then the leftmost pair) including the resegmentation of unused
//!   pieces;
//! - `SentencePieceProcessor`'s merge of adjacent unknown pieces on encode and
//!   its whitespace and unknown-surface rules on decode.
//!
//! Unigram, word and char models and byte fallback are refused at load: the
//! head does not use them, and a silent fallback would produce ids the
//! classifier was not trained on.

use std::collections::{BinaryHeap, HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};

/// The whitespace marker of SentencePiece pieces (U+2581).
pub const SPACE_SYMBOL: &str = "\u{2581}";

/// libsentencepiece's `kDefaultUnknownSymbol`, the surface of `<unk>` on
/// decode unless the trainer spec sets `unk_surface`.
const DEFAULT_UNKNOWN_SURFACE: &str = " \u{2047} ";

/// `ModelProto.SentencePiece.Type`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PieceType {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

impl PieceType {
    fn from_proto(value: u64) -> Result<Self> {
        Ok(match value {
            1 => Self::Normal,
            2 => Self::Unknown,
            3 => Self::Control,
            4 => Self::UserDefined,
            5 => Self::Unused,
            6 => Self::Byte,
            other => bail!("SentencePiece: unknown piece type {other}"),
        })
    }
}

#[derive(Clone, Debug)]
struct Piece {
    piece: String,
    score: f32,
    kind: PieceType,
}

// ---- protobuf wire format ----

/// One field of a protobuf message: its number and its value (varint,
/// fixed-width or length-delimited bytes).
enum Field<'a> {
    Varint(u64),
    Fixed32(u32),
    Fixed64,
    Bytes(&'a [u8]),
}

struct Reader<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0 }
    }

    fn varint(&mut self) -> Result<u64> {
        let mut value = 0u64;
        for shift in (0..64).step_by(7) {
            let byte = *self
                .data
                .get(self.at)
                .context("SentencePiece model: truncated varint")?;
            self.at += 1;
            value |= u64::from(byte & 0x7f) << shift;
            if byte < 0x80 {
                return Ok(value);
            }
        }
        bail!("SentencePiece model: varint longer than 64 bits")
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .at
            .checked_add(n)
            .filter(|&end| end <= self.data.len())
            .context("SentencePiece model: truncated field")?;
        let out = &self.data[self.at..end];
        self.at = end;
        Ok(out)
    }

    fn next(&mut self) -> Result<Option<(u64, Field<'a>)>> {
        if self.at >= self.data.len() {
            return Ok(None);
        }
        let key = self.varint()?;
        let field = match key & 7 {
            0 => Field::Varint(self.varint()?),
            1 => {
                self.take(8)?;
                Field::Fixed64
            }
            2 => {
                let n = usize::try_from(self.varint()?)?;
                Field::Bytes(self.take(n)?)
            }
            5 => {
                let b = self.take(4)?;
                Field::Fixed32(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            }
            wire => bail!("SentencePiece model: unsupported wire type {wire}"),
        };
        Ok(Some((key >> 3, field)))
    }
}

fn proto_string(bytes: &[u8], what: &str) -> Result<String> {
    String::from_utf8(bytes.to_vec())
        .with_context(|| format!("SentencePiece {what}: invalid UTF-8"))
}

/// `NormalizerSpec` with the proto2 defaults.
#[derive(Clone, Debug)]
struct NormalizerSpec {
    name: String,
    precompiled_charsmap: Vec<u8>,
    add_dummy_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
}

impl NormalizerSpec {
    fn parse(data: &[u8]) -> Result<Self> {
        let mut spec = Self {
            name: String::new(),
            precompiled_charsmap: Vec::new(),
            add_dummy_prefix: true,
            remove_extra_whitespaces: true,
            escape_whitespaces: true,
        };
        let mut reader = Reader::new(data);
        while let Some((number, field)) = reader.next()? {
            match (number, field) {
                (1, Field::Bytes(b)) => spec.name = proto_string(b, "normalizer name")?,
                (2, Field::Bytes(b)) => spec.precompiled_charsmap = b.to_vec(),
                (3, Field::Varint(v)) => spec.add_dummy_prefix = v != 0,
                (4, Field::Varint(v)) => spec.remove_extra_whitespaces = v != 0,
                (5, Field::Varint(v)) => spec.escape_whitespaces = v != 0,
                _ => {}
            }
        }
        Ok(spec)
    }
}

/// The `TrainerSpec` fields encoding and decoding read.
struct TrainerSpec {
    model_type: u64,
    treat_whitespace_as_suffix: bool,
    byte_fallback: bool,
    unk_surface: Option<String>,
}

impl TrainerSpec {
    fn parse(data: &[u8]) -> Result<Self> {
        let mut spec = Self {
            model_type: 1,
            treat_whitespace_as_suffix: false,
            byte_fallback: false,
            unk_surface: None,
        };
        let mut reader = Reader::new(data);
        while let Some((number, field)) = reader.next()? {
            match (number, field) {
                (3, Field::Varint(v)) => spec.model_type = v,
                (24, Field::Varint(v)) => spec.treat_whitespace_as_suffix = v != 0,
                (35, Field::Varint(v)) => spec.byte_fallback = v != 0,
                (44, Field::Bytes(b)) => {
                    spec.unk_surface = Some(proto_string(b, "unk_surface")?)
                }
                _ => {}
            }
        }
        Ok(spec)
    }
}

// ---- normalizer ----

/// libsentencepiece's `string_util::OneCharLen`: the UTF-8 sequence length the
/// lead byte announces, without validation.
fn one_char_len(byte: u8) -> usize {
    const TABLE: [u8; 16] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4];
    usize::from(TABLE[usize::from(byte >> 4)])
}

/// libsentencepiece's `string_util::DecodeUTF8`: the code point at the start
/// of `s` and its length; U+FFFD with length 1 for an invalid sequence.
fn decode_utf8(s: &[u8]) -> (u32, usize) {
    let trail = |b: u8| (b & 0xc0) == 0x80;
    let valid = |c: u32| c < 0xd800 || (0xe000..=0x10ffff).contains(&c);
    let b0 = s[0];
    let len = s.len();
    if b0 < 0x80 {
        return (u32::from(b0), 1);
    } else if len >= 2 && (b0 & 0xe0) == 0xc0 {
        let cp = (u32::from(b0 & 0x1f) << 6) | u32::from(s[1] & 0x3f);
        if trail(s[1]) && cp >= 0x80 && valid(cp) {
            return (cp, 2);
        }
    } else if len >= 3 && (b0 & 0xf0) == 0xe0 {
        let cp = (u32::from(b0 & 0x0f) << 12)
            | (u32::from(s[1] & 0x3f) << 6)
            | u32::from(s[2] & 0x3f);
        if trail(s[1]) && trail(s[2]) && cp >= 0x800 && valid(cp) {
            return (cp, 3);
        }
    } else if len >= 4 && (b0 & 0xf8) == 0xf0 {
        let cp = (u32::from(b0 & 0x07) << 18)
            | (u32::from(s[1] & 0x3f) << 12)
            | (u32::from(s[2] & 0x3f) << 6)
            | u32::from(s[3] & 0x3f);
        if trail(s[1]) && trail(s[2]) && trail(s[3]) && cp >= 0x10000 && valid(cp) {
            return (cp, 4);
        }
    }
    (0xfffd, 1)
}

/// `string_util::IsValidDecodeUTF8`: a literal U+FFFD is valid.
fn valid_decode_utf8(s: &[u8]) -> (bool, usize) {
    let (cp, len) = decode_utf8(s);
    (cp != 0xfffd || len == 3, len)
}

/// Longest-prefix matcher over the user-defined symbols
/// (`normalizer::PrefixMatcher`). A byte-string set probed at every length up
/// to the longest symbol gives the same longest match as the Darts trie.
#[derive(Clone, Debug, Default)]
struct PrefixMatcher {
    symbols: HashSet<Vec<u8>>,
    longest: usize,
}

impl PrefixMatcher {
    /// The match length at the start of `w` (non-empty) and whether a symbol
    /// matched; without a symbol, one character (by its lead byte).
    fn prefix_match(&self, w: &[u8]) -> (usize, bool) {
        for n in (1..=self.longest.min(w.len())).rev() {
            if self.symbols.contains(&w[..n]) {
                return (n, true);
            }
        }
        (w.len().min(one_char_len(w[0])), false)
    }
}

/// Darts-clone's `DoubleArray`, read only: `commonPrefixSearch`.
#[derive(Clone, Debug)]
struct DoubleArray {
    units: Vec<u32>,
}

impl DoubleArray {
    fn unit(&self, pos: usize) -> Option<u32> {
        self.units.get(pos).copied()
    }

    /// Every key that is a prefix of `key`: (value, length), shortest first. An
    /// index outside the array (only a corrupt blob reaches one; the C++ reads
    /// out of bounds) ends the search.
    fn common_prefix_search(&self, key: &[u8]) -> Vec<(u32, usize)> {
        let has_leaf = |u: u32| (u >> 8) & 1 == 1;
        let value = |u: u32| u & ((1u32 << 31) - 1);
        let label = |u: u32| u & ((1u32 << 31) | 0xff);
        let offset = |u: u32| ((u >> 10) << ((u & (1u32 << 9)) >> 6)) as usize;
        let mut results = Vec::new();
        let Some(root) = self.unit(0) else {
            return results;
        };
        let mut node = offset(root);
        for (i, &byte) in key.iter().enumerate() {
            node ^= usize::from(byte);
            let Some(unit) = self.unit(node) else {
                return results;
            };
            if label(unit) != u32::from(byte) {
                return results;
            }
            node ^= offset(unit);
            if has_leaf(unit) {
                let Some(leaf) = self.unit(node) else {
                    return results;
                };
                results.push((value(leaf), i + 1));
            }
        }
        results
    }
}

/// `normalizer::Normalizer` (without the `norm_to_orig` offsets, which no
/// caller here reads).
#[derive(Clone, Debug)]
struct Normalizer {
    spec: NormalizerSpec,
    treat_whitespace_as_suffix: bool,
    charsmap: Option<(DoubleArray, Vec<u8>)>,
}

impl Normalizer {
    fn new(spec: NormalizerSpec, treat_whitespace_as_suffix: bool) -> Result<Self> {
        let charsmap = if spec.precompiled_charsmap.is_empty() {
            None
        } else {
            // <trie size (u32 LE)><double array><NUL-separated normalized strings>
            let blob = &spec.precompiled_charsmap;
            ensure!(
                blob.len() > 4,
                "SentencePiece: blob for normalization rule is broken"
            );
            let trie_size =
                u32::from_le_bytes([blob[0], blob[1], blob[2], blob[3]]) as usize;
            ensure!(
                trie_size < blob.len(),
                "SentencePiece: trie data size exceeds the input blob size"
            );
            ensure!(
                trie_size >= 1024 && trie_size & 0x3ff == 0,
                "SentencePiece: trie data size is not divisible by 1024"
            );
            let body = &blob[4..];
            ensure!(trie_size <= body.len(), "SentencePiece: truncated charsmap trie");
            let units = body[..trie_size]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect();
            let normalized = body[trie_size..].to_vec();
            ensure!(
                normalized.last() == Some(&0),
                "SentencePiece: normalized block must be null terminated"
            );
            Some((DoubleArray { units }, normalized))
        };
        Ok(Self { spec, treat_whitespace_as_suffix, charsmap })
    }

    /// `NormalizePrefix`: the normalized text of the longest rule at the start
    /// of `input` (non-empty) and the bytes it consumes.
    fn normalize_prefix<'a>(
        &'a self,
        input: &'a [u8],
        matcher: Option<&PrefixMatcher>,
    ) -> (&'a [u8], usize) {
        if let Some(matcher) = matcher {
            let (n, found) = matcher.prefix_match(input);
            if found {
                return (&input[..n], n);
            }
        }
        let mut longest_length = 0usize;
        let mut longest_value = 0usize;
        if let Some((trie, _)) = &self.charsmap {
            for (value, length) in trie.common_prefix_search(input) {
                if longest_length == 0 || length > longest_length {
                    longest_length = length;
                    longest_value = value as usize;
                }
            }
        }
        let normalized: &[u8] =
            self.charsmap.as_ref().map_or(&[], |(_, n)| n.as_slice());
        if longest_length == 0
            || longest_length > input.len()
            || longest_value >= normalized.len()
        {
            let (valid, length) = valid_decode_utf8(input);
            if valid {
                (&input[..length], length)
            } else {
                // A malformed byte becomes U+FFFD and consumes one byte.
                ("\u{fffd}".as_bytes(), 1)
            }
        } else {
            let rest = &normalized[longest_value..];
            let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
            (&rest[..end], longest_length)
        }
    }

    fn normalize(&self, mut input: &[u8], matcher: Option<&PrefixMatcher>) -> Vec<u8> {
        let mut out = Vec::new();
        if input.is_empty() {
            return out;
        }
        let spec = &self.spec;
        if spec.remove_extra_whitespaces {
            while !input.is_empty() {
                let (piece, consumed) = self.normalize_prefix(input, matcher);
                if piece != b" " {
                    break;
                }
                input = &input[consumed..];
            }
        }
        if input.is_empty() {
            return out;
        }
        let space: &[u8] =
            if spec.escape_whitespaces { SPACE_SYMBOL.as_bytes() } else { b" " };
        if !self.treat_whitespace_as_suffix && spec.add_dummy_prefix {
            out.extend_from_slice(space);
        }
        let mut is_prev_space = spec.remove_extra_whitespaces;
        while !input.is_empty() {
            let (mut piece, consumed) = self.normalize_prefix(input, matcher);
            while is_prev_space && piece.first() == Some(&b' ') {
                piece = &piece[1..];
            }
            if !piece.is_empty() {
                for &byte in piece {
                    if spec.escape_whitespaces && byte == b' ' {
                        out.extend_from_slice(SPACE_SYMBOL.as_bytes());
                    } else {
                        out.push(byte);
                    }
                }
                is_prev_space = piece.last() == Some(&b' ');
            }
            input = &input[consumed..];
            if !spec.remove_extra_whitespaces {
                is_prev_space = false;
            }
        }
        if spec.remove_extra_whitespaces {
            while out.ends_with(space) {
                out.truncate(out.len() - space.len());
            }
        }
        if self.treat_whitespace_as_suffix && spec.add_dummy_prefix {
            out.extend_from_slice(space);
        }
        out
    }
}

// ---- the processor ----

/// A loaded SentencePiece BPE model.
#[derive(Clone, Debug)]
pub struct SentencePiece {
    pieces: Vec<Piece>,
    /// NORMAL, USER_DEFINED and UNUSED pieces (`ModelInterface::pieces_`).
    normal: HashMap<Vec<u8>, u32>,
    /// CONTROL, UNKNOWN and BYTE pieces (`reserved_id_map_`).
    reserved: HashMap<Vec<u8>, u32>,
    unk_id: u32,
    matcher: PrefixMatcher,
    normalizer: Normalizer,
    denormalizer: Option<Normalizer>,
    unk_surface: String,
}

/// Strict RFC 4648 base64 as NeMo-Speech.cpp's `decode_base64`: standard
/// alphabet, no whitespace, padding required, non-zero trailing bits refused.
pub fn decode_base64(input: &str) -> Result<Vec<u8>> {
    fn sextet(c: u8) -> Option<u32> {
        Some(u32::from(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        }))
    }
    let bytes = input.as_bytes();
    ensure!(bytes.len().is_multiple_of(4), "base64: length is not a multiple of 4");
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for (q, quad) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let last = (q + 1) * 4 == bytes.len();
        let mut bits = 0u32;
        let mut padding = 0;
        for (k, &c) in quad.iter().enumerate() {
            let v = if c == b'=' && last && k >= 2 {
                padding += 1;
                0
            } else {
                ensure!(padding == 0, "base64: data after padding");
                sextet(c).context("base64: invalid character")?
            };
            bits = (bits << 6) | v;
        }
        ensure!(
            !((padding == 2 && bits & 0xffff != 0)
                || (padding == 1 && bits & 0xff != 0)),
            "base64: non-zero trailing bits"
        );
        out.push((bits >> 16) as u8);
        if padding < 2 {
            out.push((bits >> 8) as u8);
        }
        if padding < 1 {
            out.push(bits as u8);
        }
    }
    Ok(out)
}

/// A byte range (start, length) of the normalized text.
type Span = (usize, usize);

/// Merged piece text -> the two spans it was merged from (unused pieces).
type RevMerge = HashMap<Vec<u8>, (Span, Span)>;

/// One BPE symbol: a byte range of the normalized text and its neighbours.
#[derive(Clone, Copy)]
struct Symbol {
    prev: isize,
    next: isize,
    freeze: bool,
    start: usize,
    len: usize,
}

/// A candidate merge on the agenda.
struct SymbolPair {
    left: usize,
    right: usize,
    score: f32,
    size: usize,
}

impl PartialEq for SymbolPair {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}
impl Eq for SymbolPair {}
impl PartialOrd for SymbolPair {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for SymbolPair {
    /// libsentencepiece's `SymbolPairComparator` as a max-heap order: the
    /// higher score first, on a tie the leftmost pair.
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        if self.score < other.score {
            Ordering::Less
        } else if self.score > other.score {
            Ordering::Greater
        } else {
            other.left.cmp(&self.left)
        }
    }
}

impl SentencePiece {
    /// The tokenizer of a CTC timestamp head GGUF (`ctc.tokenizer.spm_model`).
    pub fn from_gguf(path: &Path) -> Result<Self> {
        let gguf = crate::gguf::Gguf::open(path)?;
        let encoded = gguf.str("ctc.tokenizer.spm_model")?;
        let proto = decode_base64(encoded).context("invalid CTC tokenizer base64")?;
        Self::from_proto(&proto)
    }

    /// A serialized `ModelProto` (the bytes of a `.model` file).
    pub fn from_proto(data: &[u8]) -> Result<Self> {
        let mut pieces = Vec::new();
        let mut trainer = None;
        let mut normalizer = None;
        let mut denormalizer = None;
        let mut reader = Reader::new(data);
        while let Some((number, field)) = reader.next()? {
            let Field::Bytes(bytes) = field else {
                continue;
            };
            match number {
                1 => {
                    let mut piece = Piece {
                        piece: String::new(),
                        score: 0.0,
                        kind: PieceType::Normal,
                    };
                    let mut r = Reader::new(bytes);
                    while let Some((n, f)) = r.next()? {
                        match (n, f) {
                            (1, Field::Bytes(b)) => {
                                piece.piece = proto_string(b, "piece")?
                            }
                            (2, Field::Fixed32(bits)) => {
                                piece.score = f32::from_bits(bits)
                            }
                            (3, Field::Varint(v)) => {
                                piece.kind = PieceType::from_proto(v)?
                            }
                            _ => {}
                        }
                    }
                    pieces.push(piece);
                }
                2 => trainer = Some(TrainerSpec::parse(bytes)?),
                3 => normalizer = Some(NormalizerSpec::parse(bytes)?),
                5 => denormalizer = Some(NormalizerSpec::parse(bytes)?),
                _ => {}
            }
        }
        let trainer = trainer.unwrap_or(TrainerSpec {
            model_type: 1,
            treat_whitespace_as_suffix: false,
            byte_fallback: false,
            unk_surface: None,
        });
        ensure!(
            trainer.model_type == 2,
            "SentencePiece: model type {} is not supported (only BPE, the CTC head's)",
            trainer.model_type
        );
        ensure!(
            !trainer.byte_fallback,
            "SentencePiece: byte fallback is not supported (the CTC head does not use it)"
        );
        let mut normal = HashMap::new();
        let mut reserved = HashMap::new();
        let mut matcher = PrefixMatcher::default();
        let mut unk_id = None;
        for (i, piece) in pieces.iter().enumerate() {
            let id = u32::try_from(i)?;
            ensure!(!piece.piece.is_empty(), "SentencePiece: piece must not be empty");
            let is_normal = matches!(
                piece.kind,
                PieceType::Normal | PieceType::UserDefined | PieceType::Unused
            );
            let map = if is_normal { &mut normal } else { &mut reserved };
            ensure!(
                map.insert(piece.piece.as_bytes().to_vec(), id).is_none(),
                "SentencePiece: {} is already defined",
                piece.piece
            );
            match piece.kind {
                PieceType::UserDefined => {
                    matcher.longest = matcher.longest.max(piece.piece.len());
                    matcher.symbols.insert(piece.piece.as_bytes().to_vec());
                }
                PieceType::Unknown => {
                    ensure!(unk_id.is_none(), "SentencePiece: unk is already defined");
                    unk_id = Some(id);
                }
                PieceType::Byte => {
                    bail!(
                        "SentencePiece: byte piece {} without byte fallback",
                        piece.piece
                    )
                }
                _ => {}
            }
        }
        let unk_id = unk_id.context("SentencePiece: unk is not defined")?;
        let normalizer = Normalizer::new(
            normalizer.context("SentencePiece: the model has no normalizer spec")?,
            trainer.treat_whitespace_as_suffix,
        )?;
        let denormalizer = match denormalizer {
            Some(spec) if !spec.precompiled_charsmap.is_empty() => {
                Some(Normalizer::new(spec, false)?)
            }
            _ => None,
        };
        Ok(Self {
            pieces,
            normal,
            reserved,
            unk_id,
            matcher,
            normalizer,
            denormalizer,
            unk_surface: trainer
                .unk_surface
                .unwrap_or_else(|| DEFAULT_UNKNOWN_SURFACE.to_string()),
        })
    }

    /// Number of pieces (the CTC blank is this id).
    pub fn piece_size(&self) -> usize {
        self.pieces.len()
    }

    pub fn unk_id(&self) -> u32 {
        self.unk_id
    }

    /// The normalizer's name in the proto (`nmt_nfkc` for the head).
    pub fn normalizer_name(&self) -> &str {
        &self.normalizer.spec.name
    }

    fn piece_to_id_bytes(&self, piece: &[u8]) -> u32 {
        self.reserved
            .get(piece)
            .or_else(|| self.normal.get(piece))
            .copied()
            .unwrap_or(self.unk_id)
    }

    /// `PieceToId`: the id of a piece, `unk_id()` when there is none.
    pub fn piece_to_id(&self, piece: &str) -> u32 {
        self.piece_to_id_bytes(piece.as_bytes())
    }

    /// `IdToPiece`; `None` outside the vocabulary.
    pub fn id_to_piece(&self, id: u32) -> Option<&str> {
        self.pieces.get(id as usize).map(|p| p.piece.as_str())
    }

    pub fn piece_type(&self, id: u32) -> Option<PieceType> {
        self.pieces.get(id as usize).map(|p| p.kind)
    }

    pub fn score(&self, id: u32) -> Option<f32> {
        self.pieces.get(id as usize).map(|p| p.score)
    }

    fn kind(&self, id: u32) -> PieceType {
        self.pieces[id as usize].kind
    }

    /// `Normalize`: the text the model segments (U+2581 for spaces, the dummy
    /// prefix, NFKC through the charsmap; user-defined symbols untouched).
    pub fn normalize(&self, text: &str) -> String {
        bytes_to_string(self.normalizer.normalize(text.as_bytes(), Some(&self.matcher)))
    }

    /// `Encode` to ids.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let normalized =
            self.normalizer.normalize(text.as_bytes(), Some(&self.matcher));
        let mut ids: Vec<u32> = Vec::new();
        let mut prev_unk = false;
        for (_, id) in self.bpe_encode(&normalized) {
            // Adjacent unknown pieces merge into one (PopulateSentencePieceText).
            let unk = self.kind(id) == PieceType::Unknown;
            if !(unk && prev_unk) {
                ids.push(id);
            }
            prev_unk = unk;
        }
        ids
    }

    /// `Encode` to pieces (after the unknown merge), for diagnostics.
    pub fn encode_pieces(&self, text: &str) -> Vec<String> {
        let normalized =
            self.normalizer.normalize(text.as_bytes(), Some(&self.matcher));
        let mut out: Vec<String> = Vec::new();
        let mut prev_unk = false;
        for (range, id) in self.bpe_encode(&normalized) {
            let piece =
                String::from_utf8_lossy(&normalized[range.0..range.0 + range.1]);
            let unk = self.kind(id) == PieceType::Unknown;
            match out.last_mut() {
                Some(last) if unk && prev_unk => last.push_str(&piece),
                _ => out.push(piece.into_owned()),
            }
            prev_unk = unk;
        }
        out
    }

    /// `bpe::Model::SampleEncode(normalized, 0)`: (byte range, id) per piece.
    fn bpe_encode(&self, normalized: &[u8]) -> Vec<((usize, usize), u32)> {
        if normalized.is_empty() {
            return Vec::new();
        }
        let mut symbols: Vec<Symbol> = Vec::with_capacity(normalized.len());
        let mut at = 0usize;
        while at < normalized.len() {
            let (len, freeze) = self.matcher.prefix_match(&normalized[at..]);
            let index = symbols.len() as isize;
            symbols.push(Symbol {
                prev: index - 1,
                next: if at + len >= normalized.len() { -1 } else { index + 1 },
                freeze,
                start: at,
                len,
            });
            at += len;
        }
        // Reverse merges of unused pieces, for the resegmentation below.
        // Keyed by the piece's text, as the C++ string_view map: a later merge
        // of the same text overwrites an earlier one.
        let mut rev_merge_by_text: RevMerge = HashMap::new();
        let mut agenda = BinaryHeap::new();
        let mut maybe_add = |symbols: &[Symbol],
                             agenda: &mut BinaryHeap<SymbolPair>,
                             left: isize,
                             right: isize| {
            if left < 0 || right < 0 {
                return;
            }
            let (l, r) = (symbols[left as usize], symbols[right as usize]);
            if l.freeze || r.freeze {
                return;
            }
            let piece = &normalized[l.start..l.start + l.len + r.len];
            let Some(&id) = self.normal.get(piece) else {
                return;
            };
            agenda.push(SymbolPair {
                left: left as usize,
                right: right as usize,
                score: self.pieces[id as usize].score,
                size: piece.len(),
            });
            if self.kind(id) == PieceType::Unused {
                let value = ((l.start, l.len), (r.start, r.len));
                rev_merge_by_text.insert(piece.to_vec(), value);
            }
        };
        for i in 1..symbols.len() {
            maybe_add(&symbols, &mut agenda, i as isize - 1, i as isize);
        }
        while let Some(top) = agenda.pop() {
            let (l, r) = (symbols[top.left], symbols[top.right]);
            if l.len == 0 || r.len == 0 || l.len + r.len != top.size {
                continue;
            }
            symbols[top.left].len = l.len + r.len;
            symbols[top.left].next = r.next;
            if r.next >= 0 {
                symbols[r.next as usize].prev = top.left as isize;
            }
            symbols[top.right].len = 0;
            let left = symbols[top.left];
            maybe_add(&symbols, &mut agenda, left.prev, top.left as isize);
            maybe_add(&symbols, &mut agenda, top.left as isize, left.next);
        }
        let mut output = Vec::new();
        let mut index = 0isize;
        while index >= 0 {
            let s = symbols[index as usize];
            self.resegment(
                normalized,
                (s.start, s.len),
                &rev_merge_by_text,
                &mut output,
            );
            index = s.next;
        }
        output
    }

    fn resegment(
        &self,
        normalized: &[u8],
        range: (usize, usize),
        rev_merge: &RevMerge,
        output: &mut Vec<((usize, usize), u32)>,
    ) {
        let text = &normalized[range.0..range.0 + range.1];
        let id = self.piece_to_id_bytes(text);
        if self.kind(id) != PieceType::Unused {
            output.push((range, id));
            return;
        }
        match rev_merge.get(text) {
            Some(&(left, right)) => {
                self.resegment(normalized, left, rev_merge, output);
                self.resegment(normalized, right, rev_merge, output);
            }
            None => output.push((range, id)),
        }
    }

    /// `Decode` of ids; errors on an id outside the vocabulary.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut pieces = Vec::with_capacity(ids.len());
        for &id in ids {
            pieces.push(
                self.id_to_piece(id).with_context(|| format!("Invalid id: {id}"))?,
            );
        }
        Ok(self.decode_pieces(&pieces))
    }

    /// `Decode` of pieces: each piece's id is looked up again, as the C++ does.
    pub fn decode_pieces(&self, pieces: &[&str]) -> String {
        let spec = &self.normalizer.spec;
        let mut text = String::new();
        let mut is_bos_ws = true;
        let mut bos_ws_seen = false;
        for piece in pieces {
            let id = self.piece_to_id(piece);
            if bos_ws_seen || !text.is_empty() {
                is_bos_ws = false;
            }
            let kind = self.kind(id);
            let (surface, seen) = if kind == PieceType::Control {
                (String::new(), false)
            } else if kind == PieceType::Unknown {
                if self.pieces[id as usize].piece == *piece {
                    (self.unk_surface.clone(), false)
                } else {
                    (piece.to_string(), false)
                }
            } else {
                let mut rest: &str = piece;
                let mut has_bos_ws = false;
                if is_bos_ws && (spec.add_dummy_prefix || spec.remove_extra_whitespaces)
                {
                    if let Some(stripped) = rest.strip_prefix(SPACE_SYMBOL) {
                        rest = stripped;
                        has_bos_ws = true;
                    }
                    if spec.remove_extra_whitespaces {
                        has_bos_ws = false;
                    }
                }
                (rest.replace(SPACE_SYMBOL, " "), has_bos_ws)
            };
            bos_ws_seen = seen;
            text.push_str(&surface);
        }
        match &self.denormalizer {
            Some(denormalizer) => {
                bytes_to_string(denormalizer.normalize(text.as_bytes(), None))
            }
            None => text,
        }
    }
}

/// The normalizer emits valid UTF-8 for valid input (U+FFFD replaces bad
/// bytes, charsmap entries are UTF-8); lossy conversion only guards a corrupt
/// charsmap.
fn bytes_to_string(bytes: Vec<u8>) -> String {
    String::from_utf8(bytes)
        .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
}

#[cfg(test)]
#[path = "../../tests/unit/nemotron_transcribe/spm.rs"]
mod tests;
