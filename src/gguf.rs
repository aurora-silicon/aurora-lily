//! GGUF files: the header (metadata and tensor table) and a CPU decoder for
//! the block formats GLM 5.3 Flash's and DeepSeek V4 Flash's published Q2
//! files use (F32, F16, BF16, Q8_0, Q4_K, Q2_K, IQ2_XXS, and I32 tables) and
//! those Gemma 4's files add (Q4_0, Q5_K, Q6_K, IQ4_NL, IQ2_S).
//!
//! The block layouts and the value formulas follow ggml as antirez's ds4
//! (MIT) implements them (`ds4.c`: `q2_k_value_f32`, `ds4_vec_dot_q4_K_f32`,
//! `ds4_vec_dot_iq2_xxs_f32`, the IQ2 grid and sign tables), and ggml's
//! (llama.cpp, MIT) `dequantize_row_*` and tables (`ggml-quants.c`,
//! `ggml-common.h`) for Gemma's types. Every decoded value is a product of
//! small factors in ggml's order, so the GPU kernels must reproduce it bit
//! for bit (`tests/unit/gguf.rs` pins it to values ds4's and ggml's code
//! computed).

pub mod embed;
mod mapped;
pub(crate) use mapped::Mapped;

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, bail, ensure};
use half::{bf16, f16};

/// The ggml block types lily decodes. The discriminants are the GGUF ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2K = 10,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Iq2Xxs = 16,
    Iq2Xs = 17,
    Iq3Xxs = 18,
    Iq1S = 19,
    Iq4Nl = 20,
    Iq3S = 21,
    Iq2S = 22,
    Iq4Xs = 23,
    /// Integer tables (DeepSeek V4's hash routing); decoded as exact f32.
    I32 = 26,
    Iq1M = 29,
    Bf16 = 30,
    Mxfp4 = 39,
    Nvfp4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
}

impl GgmlType {
    pub fn from_id(id: u32) -> Option<Self> {
        Some(match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            10 => Self::Q2K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            16 => Self::Iq2Xxs,
            17 => Self::Iq2Xs,
            18 => Self::Iq3Xxs,
            19 => Self::Iq1S,
            20 => Self::Iq4Nl,
            21 => Self::Iq3S,
            22 => Self::Iq2S,
            23 => Self::Iq4Xs,
            26 => Self::I32,
            29 => Self::Iq1M,
            30 => Self::Bf16,
            39 => Self::Mxfp4,
            40 => Self::Nvfp4,
            41 => Self::Q1_0,
            42 => Self::Q2_0,
            _ => return None,
        })
    }

    /// Values per block.
    pub fn block_values(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 | Self::I32 => 1,
            Self::Q4_0
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Iq4Nl
            | Self::Mxfp4 => 32,
            Self::Nvfp4 | Self::Q2_0 => 64,
            Self::Q1_0 => 128,
            Self::Q2K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Iq2Xxs
            | Self::Iq2Xs
            | Self::Iq3Xxs
            | Self::Iq3S
            | Self::Iq1S
            | Self::Iq1M
            | Self::Iq2S
            | Self::Iq4Xs => QK_K,
        }
    }

    /// Bytes per block.
    pub fn block_bytes(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Q4_0 | Self::Iq4Nl | Self::Q1_0 | Self::Q2_0 => 18,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q2K => 84,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Iq2Xxs => 66,
            Self::Iq2Xs => 74,
            Self::Iq3Xxs => 98,
            Self::Iq3S => 110,
            Self::Iq1S => 50,
            Self::Iq1M => 56,
            Self::Mxfp4 => 17,
            Self::Nvfp4 => 36,
            Self::Iq2S => 82,
            Self::Iq4Xs => 136,
        }
    }

    /// Bytes of a row of `n` values (`n` a multiple of the block).
    pub fn row_bytes(self, n: usize) -> Result<usize> {
        ensure!(
            n.is_multiple_of(self.block_values()),
            "{self:?} row of {n} values is not whole blocks of {}",
            self.block_values()
        );
        (n / self.block_values())
            .checked_mul(self.block_bytes())
            .with_context(|| format!("{self:?} row of {n} values overflows"))
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q2K => "Q2_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Iq2Xs => "IQ2_XS",
            Self::Iq3Xxs => "IQ3_XXS",
            Self::Iq3S => "IQ3_S",
            Self::Iq1S => "IQ1_S",
            Self::Iq1M => "IQ1_M",
            Self::I32 => "I32",
            Self::Iq4Nl => "IQ4_NL",
            Self::Iq2S => "IQ2_S",
            Self::Iq4Xs => "IQ4_XS",
            Self::Bf16 => "BF16",
            Self::Mxfp4 => "MXFP4",
            Self::Nvfp4 => "NVFP4",
            Self::Q1_0 => "Q1_0",
            Self::Q2_0 => "Q2_0",
        }
    }
}

/// Values per K-quant super-block.
pub const QK_K: usize = 256;

/// A metadata value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
}

impl Value {
    /// An unsigned integer of any width.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v.into()),
            Self::U16(v) => Some(v.into()),
            Self::U32(v) => Some(v.into()),
            Self::U64(v) => Some(v),
            Self::I8(v) => u64::try_from(v).ok(),
            Self::I16(v) => u64::try_from(v).ok(),
            Self::I32(v) => u64::try_from(v).ok(),
            Self::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    /// A signed integer of any width.
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::U8(v) => Some(v.into()),
            Self::U16(v) => Some(v.into()),
            Self::U32(v) => Some(v.into()),
            Self::U64(v) => i64::try_from(v).ok(),
            Self::I8(v) => Some(v.into()),
            Self::I16(v) => Some(v.into()),
            Self::I32(v) => Some(v.into()),
            Self::I64(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
}

/// One tensor of the table.
#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: `dims[0]` is the row length (contiguous). Every
    /// dimension is at least 1, and the last one is above 1 unless it is
    /// the only one ([`trim_dims`]).
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Absolute byte offset in `shard`, a multiple of the file's alignment.
    pub offset: u64,
    pub bytes: u64,
    /// Index into [`Gguf::shard_paths`] (0 for single-file GGUFs).
    pub shard: usize,
    row_len: usize,
    rows: usize,
    row_bytes: usize,
}

impl TensorInfo {
    /// Values per row (`dims[0]`).
    pub fn row_len(&self) -> usize {
        self.row_len
    }

    /// Rows: the product of the other dimensions.
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }
}

/// Whether `path` names a GGUF file (lily takes one as `--model`).
pub fn is_gguf(path: &Path) -> bool {
    path.is_file() && path.extension().is_some_and(|e| e == "gguf")
}

/// A parsed GGUF header (single-file or multi-shard split). The tensor data
/// stays in the shard file(s).
pub struct Gguf {
    pub path: PathBuf,
    pub file_len: u64,
    /// Shard file paths (`shard_paths[0] == path`).
    pub shard_paths: Vec<PathBuf>,
    /// File length of each shard in [`Self::shard_paths`].
    pub shard_lens: Vec<u64>,
    pub metadata: BTreeMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    index: BTreeMap<String, usize>,
}

/// Memory the parsed header may take: strings, arrays, the metadata map,
/// the tensor table and its index. Each is charged before it is reserved,
/// with a conservative estimate of the map nodes and other overhead
/// ([`ENTRY_OVERHEAD`]); a header that would need more is refused. It is an
/// estimate of the parsed header's size, not a bound on allocator use.
const HEADER_BUDGET: u64 = 2 << 30;

/// Charged per string, map entry and table row beyond its own bytes (the
/// allocation and B-tree node share; generous, so the budget errs low).
const ENTRY_OVERHEAD: u64 = 64;

/// Largest `general.alignment` accepted.
const MAX_ALIGNMENT: u64 = 1 << 16;

/// The header being read: every count and length is checked against the
/// bytes left in the file and charged against [`HEADER_BUDGET`] before
/// memory is reserved for it, and the large reservations are fallible, so a
/// corrupt or truncated file is an error rather than an unbounded
/// allocation.
struct HeaderReader {
    r: BufReader<File>,
    pos: u64,
    len: u64,
    budget: u64,
}

impl HeaderReader {
    fn remaining(&self) -> u64 {
        self.len - self.pos
    }

    fn charge(&mut self, bytes: u64) -> Result<()> {
        self.budget = self
            .budget
            .checked_sub(bytes)
            .context("the GGUF header needs more memory than lily allows (2 GiB)")?;
        Ok(())
    }

    fn fixed<const N: usize>(&mut self) -> Result<[u8; N]> {
        ensure!(N as u64 <= self.remaining(), "the GGUF header ends early");
        let mut b = [0u8; N];
        self.r.read_exact(&mut b)?;
        self.pos += N as u64;
        Ok(b)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.fixed()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.fixed()?))
    }

    /// `n` items of at least `min_bytes` each still fit in the file.
    fn count(&self, n: u64, min_bytes: u64, what: &str) -> Result<usize> {
        let need = n.checked_mul(min_bytes);
        ensure!(
            need.is_some_and(|b| b <= self.remaining()),
            "GGUF {what} count {n} does not fit the {} bytes left",
            self.remaining()
        );
        Ok(usize::try_from(n)?)
    }

    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        ensure!(
            n <= self.remaining(),
            "GGUF string of {n} bytes past the end of the file"
        );
        self.charge(n.saturating_add(ENTRY_OVERHEAD))?;
        let n = usize::try_from(n)?;
        let mut b = Vec::new();
        b.try_reserve_exact(n)?;
        b.resize(n, 0);
        self.r.read_exact(&mut b)?;
        self.pos += n as u64;
        String::from_utf8(b).context("GGUF string is not UTF-8")
    }

    /// One metadata value of type `ty`; `nested` is set inside an array,
    /// where an array is refused (GGUF files lily reads have none).
    fn value(&mut self, ty: u32, nested: bool) -> Result<Value> {
        Ok(match ty {
            0 => Value::U8(self.fixed::<1>()?[0]),
            1 => Value::I8(self.fixed::<1>()?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(self.fixed()?)),
            3 => Value::I16(i16::from_le_bytes(self.fixed()?)),
            4 => Value::U32(u32::from_le_bytes(self.fixed()?)),
            5 => Value::I32(i32::from_le_bytes(self.fixed()?)),
            6 => Value::F32(f32::from_le_bytes(self.fixed()?)),
            7 => Value::Bool(self.fixed::<1>()?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                ensure!(!nested, "nested GGUF arrays are not supported");
                let elem = self.u32()?;
                let min = match elem {
                    0 | 1 | 7 => 1,
                    2 | 3 => 2,
                    4..=6 => 4,
                    8 | 10..=12 => 8,
                    9 => bail!("nested GGUF arrays are not supported"),
                    other => bail!("unknown GGUF array element type {other}"),
                };
                let n = self.u64()?;
                let n = self.count(n, min, "array")?;
                self.charge((n as u64).saturating_mul(size_of::<Value>() as u64))?;
                let mut v = Vec::new();
                v.try_reserve_exact(n)?;
                for _ in 0..n {
                    v.push(self.value(elem, true)?);
                }
                Value::Array(v)
            }
            10 => Value::U64(u64::from_le_bytes(self.fixed()?)),
            11 => Value::I64(i64::from_le_bytes(self.fixed()?)),
            12 => Value::F64(f64::from_le_bytes(self.fixed()?)),
            other => bail!("unknown GGUF metadata type {other}"),
        })
    }
}

struct SingleShard {
    file_len: u64,
    metadata: BTreeMap<String, Value>,
    tensors: Vec<TensorInfo>,
}

fn open_single_shard(path: &Path, shard: usize) -> Result<SingleShard> {
    let file =
        File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let file_len = file.metadata()?.len();
    let mut h = HeaderReader {
        r: BufReader::with_capacity(1 << 20, file),
        pos: 0,
        len: file_len,
        budget: HEADER_BUDGET,
    };
    let magic =
        h.fixed::<4>().with_context(|| format!("{} is too short", path.display()))?;
    ensure!(&magic == b"GGUF", "{} is not a GGUF file", path.display());
    let version = h.u32()?;
    ensure!(version == 3, "GGUF version {version}; lily reads version 3");
    let n_tensors = h.u64()?;
    let n_kv = h.u64()?;
    // A key/value pair takes at least 13 bytes (key length, type, one
    // byte of value), a tensor entry 32 (name length, rank, one
    // dimension, type, offset).
    let n_kv = h.count(n_kv, 13, "metadata")?;
    let n_tensors = h.count(n_tensors, 32, "tensor")?;
    let mut metadata = BTreeMap::new();
    for _ in 0..n_kv {
        h.charge(size_of::<(String, Value)>() as u64 + ENTRY_OVERHEAD)?;
        let key = h.string()?;
        let ty = h.u32()?;
        let value =
            h.value(ty, false).with_context(|| format!("reading metadata {key}"))?;
        ensure!(!metadata.contains_key(&key), "GGUF metadata key {key} appears twice");
        metadata.insert(key, value);
    }
    // The raw table, then the parsed one and its index (a second copy
    // of each name) beside it.
    let row = size_of::<(String, Vec<u64>, u32, u64)>()
        + size_of::<TensorInfo>()
        + size_of::<(String, usize)>();
    h.charge((n_tensors as u64).saturating_mul(row as u64 + 3 * ENTRY_OVERHEAD))?;
    let mut raw = Vec::new();
    raw.try_reserve_exact(n_tensors)?;
    for _ in 0..n_tensors {
        let name = h.string()?;
        let nd = h.u32()?;
        ensure!((1..=4).contains(&nd), "tensor {name} has {nd} dimensions");
        // The dimensions, twice, and the index's copy of the name.
        h.charge(16 * u64::from(nd) + name.len() as u64)?;
        let mut dims = Vec::with_capacity(nd as usize);
        for _ in 0..nd {
            let d = h.u64()?;
            ensure!(d >= 1, "tensor {name} has a zero dimension");
            dims.push(d);
        }
        trim_dims(&mut dims);
        let ty = h.u32()?;
        let offset = h.u64()?;
        raw.push((name, dims, ty, offset));
    }
    let alignment = match metadata.get("general.alignment") {
        None => 32,
        Some(v) => v.as_u64().context("general.alignment is not an integer")?,
    };
    ensure!(
        alignment.is_power_of_two() && alignment <= MAX_ALIGNMENT,
        "GGUF alignment {alignment}"
    );
    let data = h
        .pos
        .checked_next_multiple_of(alignment)
        .context("GGUF data offset overflows")?;
    let mut tensors = Vec::new();
    tensors.try_reserve_exact(raw.len())?;
    for (name, dims, ty_id, offset) in raw {
        let info =
            tensor_info(&name, &dims, ty_id, offset, data, alignment, file_len, shard)
                .with_context(|| format!("tensor {name}"))?;
        tensors.push(info);
    }
    Ok(SingleShard { file_len, metadata, tensors })
}

/// Derives the sibling shard filename for `shard_idx` (`0`-based) from a
/// llama.cpp-style split filename `*-00001-of-{count:05}.gguf`.
fn split_shard_path(
    first_path: &Path,
    shard_idx: usize,
    count: usize,
) -> Result<PathBuf> {
    let name = first_path
        .file_name()
        .and_then(|s| s.to_str())
        .with_context(|| format!("non-UTF-8 GGUF filename {}", first_path.display()))?;
    let suffix = format!("-00001-of-{count:05}.gguf");
    let stem = name.strip_suffix(&suffix).with_context(|| {
        format!(
            "GGUF split shard {} (split.count={count}) does not end with {suffix}",
            first_path.display()
        )
    })?;
    Ok(first_path
        .with_file_name(format!("{stem}-{:05}-of-{count:05}.gguf", shard_idx + 1)))
}

impl Gguf {
    /// Reads the header of `path` (and any sibling split shards when
    /// `split.count > 1` and `split.no == 0`). Every size is computed with
    /// checked arithmetic; dimensions must be nonzero, tensor names unique,
    /// offsets multiples of the alignment, and every tensor inside its shard.
    pub fn open(path: &Path) -> Result<Self> {
        let first = open_single_shard(path, 0)?;
        let file_len = first.file_len;
        let metadata = first.metadata;
        let mut shard_paths = vec![path.to_path_buf()];
        let mut shard_lens = vec![file_len];
        let mut tensors = Vec::new();
        tensors.try_reserve_exact(first.tensors.len())?;
        let mut index = BTreeMap::new();
        for info in first.tensors {
            ensure!(
                index.insert(info.name.clone(), tensors.len()).is_none(),
                "tensor {} appears twice",
                info.name
            );
            tensors.push(info);
        }

        let split_count =
            metadata.get("split.count").and_then(Value::as_u64).unwrap_or(1);
        let split_no = metadata.get("split.no").and_then(Value::as_u64).unwrap_or(0);
        if split_count > 1 && split_no == 0 {
            let count = usize::try_from(split_count)
                .context("GGUF split.count overflows usize")?;
            let is_qwen4_engram_pair = count == 2
                && metadata.get("general.architecture").and_then(Value::as_str)
                    == Some("qwen4exp");
            for idx in 1..count {
                let sibling = split_shard_path(path, idx, count)?;
                if !sibling.is_file() {
                    if is_qwen4_engram_pair {
                        // Qwen4 2-file GGUFs keep only the swappable engram table
                        // in shard 2; callers may omit shard 2 and pass
                        // `--ngram-checkpoint` instead.
                        break;
                    }
                    bail!(
                        "missing GGUF split shard {} ({} of {count})",
                        sibling.display(),
                        idx + 1
                    );
                }
                let next = open_single_shard(&sibling, idx)?;
                if let Some(no) = next.metadata.get("split.no").and_then(Value::as_u64)
                {
                    ensure!(
                        no == idx as u64,
                        "{} declares split.no={no}, expected {idx}",
                        sibling.display()
                    );
                }
                if let Some(cnt) =
                    next.metadata.get("split.count").and_then(Value::as_u64)
                {
                    ensure!(
                        cnt == split_count,
                        "{} declares split.count={cnt}, expected {split_count}",
                        sibling.display()
                    );
                }
                shard_paths.push(sibling);
                shard_lens.push(next.file_len);
                tensors.try_reserve(next.tensors.len())?;
                for info in next.tensors {
                    ensure!(
                        index.insert(info.name.clone(), tensors.len()).is_none(),
                        "tensor {} appears in multiple shards",
                        info.name
                    );
                    tensors.push(info);
                }
            }
        }

        Ok(Self {
            path: path.to_path_buf(),
            file_len,
            shard_paths,
            shard_lens,
            metadata,
            tensors,
            index,
        })
    }

    pub fn shard_path(&self, shard: usize) -> &Path {
        &self.shard_paths[shard]
    }

    pub fn shard_len(&self, shard: usize) -> u64 {
        self.shard_lens[shard]
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    pub fn require(&self, name: &str) -> Result<&TensorInfo> {
        self.tensor(name)
            .with_context(|| format!("{} has no tensor {name}", self.path.display()))
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }

    pub fn u64(&self, key: &str) -> Result<u64> {
        self.get(key)
            .and_then(Value::as_u64)
            .with_context(|| format!("GGUF metadata {key} missing or not an integer"))
    }

    pub fn f32(&self, key: &str) -> Result<f32> {
        self.get(key)
            .and_then(Value::as_f32)
            .with_context(|| format!("GGUF metadata {key} missing or not a float"))
    }

    pub fn str(&self, key: &str) -> Result<&str> {
        self.get(key)
            .and_then(Value::as_str)
            .with_context(|| format!("GGUF metadata {key} missing or not a string"))
    }

    /// The architecture name (`general.architecture`).
    pub fn architecture(&self) -> Result<&str> {
        self.str("general.architecture")
    }

    /// Reads `len` bytes at absolute offset `offset` inside shard `shard`.
    pub fn read_bytes_from(
        &self,
        shard: usize,
        offset: u64,
        len: usize,
    ) -> Result<Vec<u8>> {
        use std::os::unix::fs::FileExt;
        ensure!(
            shard < self.shard_paths.len(),
            "GGUF shard {shard} out of range ({})",
            self.shard_paths.len()
        );
        let path = &self.shard_paths[shard];
        let file_len = self.shard_lens[shard];
        let end = offset.checked_add(len as u64);
        ensure!(
            end.is_some_and(|e| e <= file_len),
            "{len} bytes at {offset} past the end of {}",
            path.display()
        );
        let file = File::open(path)?;
        let mut b = vec![0u8; len];
        file.read_exact_at(&mut b, offset)?;
        crate::safetensors::drop_cached(&file, offset, len);
        Ok(b)
    }

    /// Reads `len` bytes at absolute offset `offset` (inside shard 0).
    pub fn read_bytes(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        self.read_bytes_from(0, offset, len)
    }

    /// Decodes rows `rows` of tensor `t` to f32 (`rows.len() * row_len`).
    pub fn read_rows_f32(
        &self,
        t: &TensorInfo,
        rows: std::ops::Range<usize>,
    ) -> Result<Vec<f32>> {
        ensure!(
            rows.start <= rows.end && rows.end <= t.rows(),
            "rows {rows:?} of {} ({} rows)",
            t.name,
            t.rows()
        );
        let rb = t.row_bytes();
        // In range: rows.end * rb <= t.bytes, checked at open.
        let raw = self.read_bytes_from(
            t.shard,
            t.offset + (rows.start * rb) as u64,
            rows.len() * rb,
        )?;
        let mut out = vec![0f32; rows.len() * t.row_len()];
        dequantize(t.ty, &raw, &mut out)?;
        Ok(out)
    }
}

impl Gguf {
    /// Rows `rows` of the I32 tensor `t` (`rows.len() * row_len` values).
    pub fn read_rows_i32(
        &self,
        t: &TensorInfo,
        rows: std::ops::Range<usize>,
    ) -> Result<Vec<i32>> {
        ensure!(t.ty == GgmlType::I32, "{} is {:?}, not I32", t.name, t.ty);
        ensure!(
            rows.start <= rows.end && rows.end <= t.rows(),
            "rows {rows:?} of {} ({} rows)",
            t.name,
            t.rows()
        );
        let rb = t.row_bytes();
        let raw = self.read_bytes_from(
            t.shard,
            t.offset + (rows.start * rb) as u64,
            rows.len() * rb,
        )?;
        Ok(raw
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect())
    }
}

/// Drops trailing dimensions of 1, as `ggml_n_dims` counts them. llama.cpp's
/// writer did this itself until its #31845 (merged 2026-12-15) and has written
/// all four dimensions since, so a vector now arrives as `[n, 1, 1, 1]`. The
/// loaders compare shapes exactly; they see one form for both.
fn trim_dims(dims: &mut Vec<u64>) {
    while dims.len() > 1 && dims.last() == Some(&1) {
        dims.pop();
    }
}

/// A tensor entry checked: sizes without overflow, the offset a multiple
/// of the alignment, the data inside the file.
#[allow(clippy::too_many_arguments)]
fn tensor_info(
    name: &str,
    dims: &[u64],
    ty_id: u32,
    offset: u64,
    data: u64,
    alignment: u64,
    file_len: u64,
    shard: usize,
) -> Result<TensorInfo> {
    let ty = GgmlType::from_id(ty_id)
        .with_context(|| format!("unsupported ggml type {ty_id}"))?;
    let row_len = usize::try_from(dims[0])?;
    let rows = dims[1..]
        .iter()
        .try_fold(1u64, |a, &d| a.checked_mul(d))
        .context("dimensions overflow")?;
    let rows = usize::try_from(rows)?;
    row_len.checked_mul(rows).context("element count overflows")?;
    let row_bytes = ty.row_bytes(row_len)?;
    let bytes = row_bytes.checked_mul(rows).context("size overflows")?;
    let bytes = u64::try_from(bytes)?;
    ensure!(
        offset.is_multiple_of(alignment),
        "offset {offset} is not a multiple of {alignment}"
    );
    let start = data.checked_add(offset).context("offset overflows")?;
    let end = start.checked_add(bytes).context("end overflows")?;
    ensure!(end <= file_len, "ends at {end} past the file's {file_len} bytes");
    Ok(TensorInfo {
        name: name.to_string(),
        dims: dims.to_vec(),
        ty,
        offset: start,
        bytes,
        shard,
        row_len,
        rows,
        row_bytes,
    })
}

fn le_u16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn f16_at(b: &[u8], at: usize) -> f32 {
    f16::from_bits(le_u16(b, at)).to_f32()
}

/// Decodes whole blocks of `ty` from `raw` into `out` (one value per
/// element; `out.len()` must be the blocks' value count).
pub fn dequantize(ty: GgmlType, raw: &[u8], out: &mut [f32]) -> Result<()> {
    let bv = ty.block_values();
    let bb = ty.block_bytes();
    ensure!(
        out.len().is_multiple_of(bv) && raw.len() == out.len() / bv * bb,
        "{} bytes of {ty:?} do not decode to {} values",
        raw.len(),
        out.len()
    );
    for (blk, dst) in raw.chunks_exact(bb).zip(out.chunks_exact_mut(bv)) {
        match ty {
            GgmlType::F32 => dst[0] = f32::from_le_bytes(blk.try_into().unwrap()),
            // Exact for |v| <= 2^24 (expert and token ids); read_rows_i32
            // gives the integers themselves.
            GgmlType::I32 => {
                dst[0] = i32::from_le_bytes(blk.try_into().unwrap()) as f32
            }
            GgmlType::F16 => dst[0] = f16_at(blk, 0),
            GgmlType::Bf16 => dst[0] = bf16::from_bits(le_u16(blk, 0)).to_f32(),
            GgmlType::Q5_0 => dequant_q5_0(blk, dst),
            GgmlType::Q5_1 => dequant_q5_1(blk, dst),
            GgmlType::Q8_0 => dequant_q8_0(blk, dst),
            GgmlType::Q4K => dequant_q4_k(blk, dst),
            GgmlType::Q2K => dequant_q2_k(blk, dst),
            GgmlType::Iq2Xxs => dequant_iq2_xxs(blk, dst),
            GgmlType::Iq2Xs => dequant_iq2_xs(blk, dst),
            GgmlType::Iq3Xxs => dequant_iq3_xxs(blk, dst),
            GgmlType::Iq3S => dequant_iq3_s(blk, dst),
            GgmlType::Iq1S => dequant_iq1_s(blk, dst),
            GgmlType::Iq1M => dequant_iq1_m(blk, dst),
            GgmlType::Mxfp4 => dequant_mxfp4(blk, dst),
            GgmlType::Nvfp4 => dequant_nvfp4(blk, dst),
            GgmlType::Q1_0 => dequant_q1_0(blk, dst),
            GgmlType::Q2_0 => dequant_q2_0(blk, dst),
            GgmlType::Q4_0 => dequant_q4_0(blk, dst),
            GgmlType::Q5K => dequant_q5_k(blk, dst),
            GgmlType::Q6K => dequant_q6_k(blk, dst),
            GgmlType::Iq4Nl => dequant_iq4_nl(blk, dst),
            GgmlType::Iq2S => dequant_iq2_s(blk, dst),
            GgmlType::Iq4Xs => dequant_iq4_xs(blk, dst),
        }
    }
    Ok(())
}

/// Doubled E2M1 table shared by MXFP4 and NVFP4 (ggml's `kvalues_fp4`).
pub const KVALUES_FP4: [i8; 16] =
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Unsigned E4M3 scale divided by 2 (matches ggml's `ggml_ue4m3_to_fp32`,
/// because [`KVALUES_FP4`] stores doubled E2M1 values).
pub fn ue4m3_to_f32(x: u8) -> f32 {
    if x == 0 || x == 0x7f {
        return 0.0;
    }
    let exp = i32::from((x >> 3) & 0xf);
    let man = f32::from(x & 0x7);
    let raw = if exp == 0 {
        man * f32::from_bits((127 - 9) << 23)
    } else {
        (1.0 + man / 8.0) * f32::from_bits(((127 + exp - 7) as u32) << 23)
    };
    raw * 0.5
}

/// NVFP4 (ggml's `block_nvfp4`): 4 UE4M3 scales (one per 16 values) and 32
/// bytes of packed E2M1 nibbles (64 values total).
fn dequant_nvfp4(b: &[u8], out: &mut [f32]) {
    let qs = &b[4..36];
    for s in 0..4 {
        let d = ue4m3_to_f32(b[s]);
        let yb = &mut out[s * 16..(s + 1) * 16];
        for j in 0..8 {
            let byte = qs[s * 8 + j];
            yb[j] = f32::from(KVALUES_FP4[usize::from(byte & 0xf)]) * d;
            yb[j + 8] = f32::from(KVALUES_FP4[usize::from(byte >> 4)]) * d;
        }
    }
}

/// Q1_0 (ggml's `block_q1_0`): f16 d, 16 bytes of 1-bit codes (128 values):
/// bit 1 -> `+d`, bit 0 -> `-d`.
fn dequant_q1_0(b: &[u8], out: &mut [f32]) {
    let d = f16_at(b, 0);
    let qs = &b[2..18];
    for (j, dst) in out.iter_mut().enumerate() {
        let bit = (qs[j / 8] >> (j % 8)) & 1;
        *dst = if bit != 0 { d } else { -d };
    }
}

/// Q2_0 (ggml's `block_q2_0`): f16 d, 16 bytes of 2-bit codes (64 values):
/// `((q) - 1) * d` where 00=-1, 01=0, 10=+1, 11=+2.
fn dequant_q2_0(b: &[u8], out: &mut [f32]) {
    let d = f16_at(b, 0);
    let qs = &b[2..18];
    for j in 0..64 {
        let q = (qs[j / 4] >> ((j % 4) * 2)) & 0x3;
        out[j] = f32::from(i16::from(q) - 1) * d;
    }
}

/// IQ2_XS: f16 d, 32 u16 grid+sign words, 8 scale bytes (nibble per 16 values).
fn dequant_iq2_xs(b: &[u8], out: &mut [f32]) {
    let d = f16_at(b, 0);
    let scales = &b[66..74];
    for ib32 in 0..8 {
        let db = [
            d * (0.5 + f32::from(scales[ib32] & 0xf)) * 0.25,
            d * (0.5 + f32::from(scales[ib32] >> 4)) * 0.25,
        ];
        for l in 0..4 {
            let w = le_u16(b, 2 + 2 * (4 * ib32 + l));
            let grid =
                crate::gguf_tables::IQ2XS_GRID[usize::from(w & 511)].to_le_bytes();
            let signs = KSIGNS_IQ2XS[usize::from(w >> 9)];
            let dl = db[l / 2];
            for j in 0..8 {
                let sign = if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                out[ib32 * 32 + l * 8 + j] = dl * f32::from(grid[j]) * sign;
            }
        }
    }
}

/// IQ3_XXS: f16 d, 64 bytes of 4-element grid indices, 32 bytes of scales+signs.
fn dequant_iq3_xxs(b: &[u8], out: &mut [f32]) {
    let d = f16_at(b, 0);
    let qs = &b[2..66];
    let sas = &b[66..98];
    for ib32 in 0..8 {
        let aux = u32::from_le_bytes(sas[4 * ib32..4 * ib32 + 4].try_into().unwrap());
        let db = d * (0.5 + ((aux >> 28) as f32)) * 0.5;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
            let g1 = crate::gguf_tables::IQ3XXS_GRID[usize::from(qs[8 * ib32 + 2 * l])]
                .to_le_bytes();
            let g2 = crate::gguf_tables::IQ3XXS_GRID
                [usize::from(qs[8 * ib32 + 2 * l + 1])]
            .to_le_bytes();
            let base = ib32 * 32 + l * 8;
            for j in 0..4 {
                let s1 = if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                let s2 = if signs & (1 << (j + 4)) != 0 { -1.0 } else { 1.0 };
                out[base + j] = db * f32::from(g1[j]) * s1;
                out[base + j + 4] = db * f32::from(g2[j]) * s2;
            }
        }
    }
}

/// IQ3_S: f16 d, 64 bytes of 4-element grid index lows, 8 bytes of their
/// ninth bits, 32 sign bytes, 4 scale bytes (a nibble per 32 values).
fn dequant_iq3_s(b: &[u8], out: &mut [f32]) {
    let d = f16_at(b, 0);
    let (qs, qh, signs, scales) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
    for (i, group) in out.chunks_exact_mut(4).enumerate() {
        let scale = (scales[i / 16] >> (4 * (i / 8 % 2))) & 0xf;
        let dl = d * f32::from(1 + 2 * scale);
        let index = usize::from(qs[i]) | (usize::from(qh[i / 8] >> (i % 8)) & 1) << 8;
        let grid = crate::gguf_tables::IQ3S_GRID[index].to_le_bytes();
        for (j, o) in group.iter_mut().enumerate() {
            let sign =
                if signs[i / 2] >> (4 * (i % 2) + j) & 1 != 0 { -1.0 } else { 1.0 };
            *o = dl * f32::from(grid[j]) * sign;
        }
    }
}

/// IQ1_S: f16 d, 32 bytes of low grid indices, 8 u16 high+scale+delta words.
fn dequant_iq1_s(b: &[u8], out: &mut [f32]) {
    const DELTA: f32 = 0.125;
    let d = f16_at(b, 0);
    let qs = &b[2..34];
    for ib in 0..8 {
        let qh = le_u16(b, 34 + 2 * ib);
        let dl = d * f32::from(2 * ((qh >> 12) & 7) + 1);
        let delta = if qh & 0x8000 != 0 { -DELTA } else { DELTA };
        for l in 0..4 {
            let idx =
                usize::from(qs[4 * ib + l]) | ((usize::from(qh >> (3 * l)) & 7) << 8);
            let grid = crate::gguf_tables::IQ1S_GRID[idx].to_le_bytes();
            let base = ib * 32 + l * 8;
            for j in 0..8 {
                out[base + j] = dl * (f32::from(grid[j] as i8) + delta);
            }
        }
    }
}

/// IQ1_M: 32 bytes of low grid indices, 16 bytes of high bits + delta sign
/// (one nibble per 8 values), 8 bytes of 3-bit scales whose top nibbles pack
/// the shared f16 super-scale `d`.
fn dequant_iq1_m(b: &[u8], out: &mut [f32]) {
    const DELTA: f32 = 0.125;
    let qs = &b[0..32];
    let qh = &b[32..48];
    let sc = [le_u16(b, 48), le_u16(b, 50), le_u16(b, 52), le_u16(b, 54)];
    let scale_bits = (sc[0] >> 12)
        | ((sc[1] >> 8) & 0x00f0)
        | ((sc[2] >> 4) & 0x0f00)
        | (sc[3] & 0xf000);
    let d = f16::from_bits(scale_bits).to_f32();
    for ib in 0..8 {
        let s = sc[ib / 2];
        let sh = 6 * (ib & 1);
        let dl1 = d * f32::from(2 * ((s >> sh) & 7) + 1);
        let dl2 = d * f32::from(2 * ((s >> (sh + 3)) & 7) + 1);
        let qh_word = u16::from_le_bytes([qh[2 * ib], qh[2 * ib + 1]]);
        for l in 0..4 {
            let nibble = (qh_word >> (4 * l)) & 0xf;
            let idx = usize::from(qs[4 * ib + l]) | ((usize::from(nibble) & 7) << 8);
            let delta = if nibble & 8 != 0 { -DELTA } else { DELTA };
            let dl = if l < 2 { dl1 } else { dl2 };
            let grid = crate::gguf_tables::IQ1S_GRID[idx].to_le_bytes();
            let base = ib * 32 + l * 8;
            for j in 0..8 {
                out[base + j] = dl * (f32::from(grid[j] as i8) + delta);
            }
        }
    }
}

/// Q5_0: f16 d, 4 bytes of 5th bits (`qh`), 16 bytes of low nibbles (22 bytes).
/// Value `j` (`0..16`) takes `(low_nibble | (bit j of qh << 4)) - 16`;
/// value `j + 16` takes `(high_nibble | (bit j+16 of qh << 4)) - 16`.
fn dequant_q5_0(b: &[u8], out: &mut [f32]) {
    let d = f16_at(b, 0);
    let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
    let qs = &b[6..22];
    for j in 0..16 {
        let xh0 = (((qh >> j) & 1) << 4) as i32;
        let xh1 = (((qh >> (j + 16)) & 1) << 4) as i32;
        let x0 = (i32::from(qs[j] & 0xf) | xh0) - 16;
        let x1 = (i32::from(qs[j] >> 4) | xh1) - 16;
        out[j] = (x0 as f32) * d;
        out[j + 16] = (x1 as f32) * d;
    }
}

/// Q5_1: f16 d, f16 m, 4 bytes of 5th bits (`qh`), 16 bytes of low nibbles.
/// Value `j` (`0..16`) takes the low nibble and bit `j` of `qh`; value
/// `j + 16` takes the high nibble and bit `j + 16` of `qh`.
fn dequant_q5_1(b: &[u8], out: &mut [f32]) {
    let d = f16_at(b, 0);
    let m = f16_at(b, 2);
    let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
    let qs = &b[8..24];
    for j in 0..16 {
        let xh0 = (((qh >> j) & 1) << 4) as u8;
        let xh1 = (((qh >> (j + 16)) & 1) << 4) as u8;
        let x0 = (qs[j] & 0xf) | xh0;
        let x1 = (qs[j] >> 4) | xh1;
        out[j] = f32::from(x0) * d + m;
        out[j + 16] = f32::from(x1) * d + m;
    }
}

/// IQ4_XS: f16 d, u16 scales_h, 4 bytes scales_l, 128 bytes of nibbles.
fn dequant_iq4_xs(b: &[u8], out: &mut [f32]) {
    let d = f16_at(b, 0);
    let scales_h = le_u16(b, 2);
    let scales_l = &b[4..8];
    let qs = &b[8..136];
    for ib in 0..8 {
        let ls = i32::from((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf)
            | (i32::from((scales_h >> (2 * ib)) & 3) << 4);
        let dl = d * ((ls - 32) as f32);
        let base = ib * 32;
        let q = &qs[ib * 16..ib * 16 + 16];
        for j in 0..16 {
            out[base + j] = dl * f32::from(KVALUES_IQ4NL[usize::from(q[j] & 0xf)]);
            out[base + j + 16] = dl * f32::from(KVALUES_IQ4NL[usize::from(q[j] >> 4)]);
        }
    }
}

/// MXFP4 (ggml's `block_mxfp4`): an E8M0 exponent byte `e`, then 16 bytes of
/// E2M1 codes, value `j` in the low nibble of byte `j` and value `j + 16` in
/// the high one. Value = `KVALUES_MXFP4[code] * 2^(e - 128)` (ggml's
/// `ggml_e8m0_to_fp32_half`: the table holds twice the E2M1 values).
fn dequant_mxfp4(b: &[u8], out: &mut [f32]) {
    const KVALUES_MXFP4: [i8; 16] =
        [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    let e = u32::from(b[0]);
    let d = if e < 2 {
        f32::from_bits(0x0020_0000 << e)
    } else {
        f32::from_bits((e - 1) << 23)
    };
    for j in 0..16 {
        out[j] = f32::from(KVALUES_MXFP4[usize::from(b[1 + j] & 0xf)]) * d;
        out[j + 16] = f32::from(KVALUES_MXFP4[usize::from(b[1 + j] >> 4)]) * d;
    }
}

/// Q8_0: f16 scale, 32 signed bytes.
fn dequant_q8_0(b: &[u8], out: &mut [f32]) {
    let d = f16_at(b, 0);
    for (i, o) in out.iter_mut().enumerate() {
        *o = d * f32::from(b[2 + i] as i8);
    }
}

/// The 6-bit scale and min of sub-block `j` of a Q4_K block's 12 scale bytes.
pub fn q4_k_scale_min(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Q4_K: f16 d, f16 dmin, 12 bytes of 6-bit scales/mins, 128 bytes of
/// nibbles; sub-block j of 32 takes the low (even j) or high nibbles of
/// bytes `32 * (j / 2)..`.
fn dequant_q4_k(b: &[u8], out: &mut [f32]) {
    let d = f16_at(b, 0);
    let dmin = f16_at(b, 2);
    let scales = &b[4..16];
    let qs = &b[16..144];
    for j in 0..8 {
        let (sc, m) = q4_k_scale_min(j, scales);
        let scale = d * f32::from(sc);
        let minv = dmin * f32::from(m);
        let off = (j >> 1) * 32;
        let shift = (j & 1) * 4;
        for l in 0..32 {
            let q = (qs[off + l] >> shift) & 0xf;
            out[j * 32 + l] = scale * f32::from(q) - minv;
        }
    }
}

/// Q2_K: 16 scale bytes (low nibble scale, high nibble min), 64 bytes of
/// 2-bit codes, f16 d, f16 dmin. Group g of 16 values reads bytes
/// `32 * (g / 8) + 16 * (g & 1)..` at bit `2 * ((g / 2) & 3)`.
fn dequant_q2_k(b: &[u8], out: &mut [f32]) {
    let scales = &b[0..16];
    let qs = &b[16..80];
    let d = f16_at(b, 80);
    let dmin = f16_at(b, 82);
    for g in 0..16 {
        let base = 32 * (g / 8) + 16 * (g & 1);
        let shift = ((g / 2) & 3) * 2;
        let sc = scales[g];
        let scale = d * f32::from(sc & 0xf);
        let minv = dmin * f32::from(sc >> 4);
        for l in 0..16 {
            let q = (qs[base + l] >> shift) & 3;
            out[g * 16 + l] = scale * f32::from(q) - minv;
        }
    }
}

/// IQ2_XXS: f16 d, then per 32 values two u32 words: four grid indices
/// (bytes of the first), four 7-bit sign-pattern indices and a 4-bit scale
/// (the second). Value = `0.125 * d * (2 * s + 1) * (+/-)grid`.
fn dequant_iq2_xxs(b: &[u8], out: &mut [f32]) {
    let d = f16_at(b, 0);
    for ib in 0..8 {
        let w = &b[2 + 8 * ib..2 + 8 * ib + 8];
        let aux0 = u32::from_le_bytes(w[0..4].try_into().unwrap());
        let aux1 = u32::from_le_bytes(w[4..8].try_into().unwrap());
        let scale = 0.125 * d * ((2 * (aux1 >> 28) + 1) as f32);
        for l in 0..4 {
            let grid = IQ2XXS_GRID[((aux0 >> (8 * l)) & 0xff) as usize].to_le_bytes();
            let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
            for j in 0..8 {
                let v = i32::from(grid[j]);
                let v = if signs & (1 << j) != 0 { -v } else { v };
                out[ib * 32 + l * 8 + j] = scale * v as f32;
            }
        }
    }
}

/// Q4_0: f16 d, 16 bytes of nibbles; value j is the low nibble of byte j,
/// value j + 16 its high nibble, minus 8, times d.
fn dequant_q4_0(b: &[u8], out: &mut [f32]) {
    let d = f16_at(b, 0);
    for j in 0..16 {
        out[j] = f32::from(i16::from(b[2 + j] & 0xf) - 8) * d;
        out[j + 16] = f32::from(i16::from(b[2 + j] >> 4) - 8) * d;
    }
}

/// Q5_K: f16 d, f16 dmin, 12 scale bytes (Q4_K's), 32 bytes of high bits,
/// 128 bytes of nibbles. Sub-block j of 32: nibbles as Q4_K's, high bit
/// `j` of byte l of the high bits.
fn dequant_q5_k(b: &[u8], out: &mut [f32]) {
    let d = f16_at(b, 0);
    let dmin = f16_at(b, 2);
    let scales = &b[4..16];
    let qh = &b[16..48];
    let qs = &b[48..176];
    for j in 0..8 {
        let (sc, m) = q4_k_scale_min(j, scales);
        let scale = d * f32::from(sc);
        let minv = dmin * f32::from(m);
        let off = (j >> 1) * 32;
        let shift = (j & 1) * 4;
        for l in 0..32 {
            let q = ((qs[off + l] >> shift) & 0xf) | (((qh[l] >> j) & 1) << 4);
            out[j * 32 + l] = scale * f32::from(q) - minv;
        }
    }
}

/// Q6_K: 128 bytes of low nibbles, 64 bytes of 2-bit highs, 16 signed
/// 8-bit scales, f16 d. Half n (128 values) value 32 q + l takes nibble
/// `q / 2` of byte `64 n + 32 (q & 1) + l`, bits `2 q` of byte
/// `32 n + l` of the highs, scale `8 n + 2 q + l / 16`; value =
/// `(d * scale) * (code - 32)`.
fn dequant_q6_k(b: &[u8], out: &mut [f32]) {
    let ql = &b[0..128];
    let qh = &b[128..192];
    let sc = &b[192..208];
    let d = f16_at(b, 208);
    for n in 0..2 {
        for l in 0..32 {
            let is = l / 16;
            for q in 0..4 {
                let lo = (ql[64 * n + 32 * (q & 1) + l] >> (4 * (q / 2))) & 0xf;
                let hi = (qh[32 * n + l] >> (2 * q)) & 3;
                let v = i32::from(lo | (hi << 4)) - 32;
                let s = f32::from(sc[8 * n + is + 2 * q] as i8);
                out[128 * n + 32 * q + l] = d * s * v as f32;
            }
        }
    }
}

/// ggml's IQ4_NL code values.
pub const KVALUES_IQ4NL: [i8; 16] =
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// IQ4_NL: f16 d, 16 bytes of nibbles indexing [`KVALUES_IQ4NL`] (Q4_0's
/// order).
fn dequant_iq4_nl(b: &[u8], out: &mut [f32]) {
    let d = f16_at(b, 0);
    for j in 0..16 {
        out[j] = d * f32::from(KVALUES_IQ4NL[usize::from(b[2 + j] & 0xf)]);
        out[j + 16] = d * f32::from(KVALUES_IQ4NL[usize::from(b[2 + j] >> 4)]);
    }
}

/// IQ2_S: f16 d, 32 bytes of grid index lows, 32 sign bytes, 8 bytes of
/// grid index highs (2 bits per 8 values), 8 scale bytes (a nibble per 16
/// values). Value = `d * (0.5 + s) * 0.25 * (+/-)grid`.
fn dequant_iq2_s(b: &[u8], out: &mut [f32]) {
    let d = f16_at(b, 0);
    let qs = &b[2..34];
    let signs = &b[34..66];
    let qh = &b[66..74];
    let scales = &b[74..82];
    for ib in 0..8 {
        let db = [
            d * (0.5 + f32::from(scales[ib] & 0xf)) * 0.25,
            d * (0.5 + f32::from(scales[ib] >> 4)) * 0.25,
        ];
        for l in 0..4 {
            let dl = db[l / 2];
            let idx = usize::from(qs[4 * ib + l])
                | ((usize::from(qh[ib]) << (8 - 2 * l)) & 0x300);
            let grid = IQ2S_GRID[idx].to_le_bytes();
            let s = signs[4 * ib + l];
            for j in 0..8 {
                let sign = if s & (1 << j) != 0 { -1.0 } else { 1.0 };
                out[ib * 32 + l * 8 + j] = dl * f32::from(grid[j]) * sign;
            }
        }
    }
}

/// ggml's IQ2 sign patterns: entry s is the 7 bits of s with an eighth
/// parity bit that makes the count of set bits even.
pub const KSIGNS_IQ2XS: [u8; 128] = {
    let mut t = [0u8; 128];
    let mut s = 0;
    while s < 128 {
        let parity = (s as u8).count_ones() & 1;
        t[s] = s as u8 | ((parity as u8) << 7);
        s += 1;
    }
    t
};

/// ggml's IQ2_XXS grid: 256 vectors of eight magnitudes from {8, 25, 43},
/// one byte each, little-endian in the u64.
pub const IQ2XXS_GRID: [u64; 256] = [
    0x0808080808080808,
    0x080808080808082b,
    0x0808080808081919,
    0x0808080808082b08,
    0x0808080808082b2b,
    0x0808080808190819,
    0x0808080808191908,
    0x08080808082b0808,
    0x08080808082b082b,
    0x08080808082b2b08,
    0x08080808082b2b2b,
    0x0808080819080819,
    0x0808080819081908,
    0x0808080819190808,
    0x0808080819192b08,
    0x08080808192b0819,
    0x08080808192b1908,
    0x080808082b080808,
    0x080808082b08082b,
    0x080808082b082b2b,
    0x080808082b2b082b,
    0x0808081908080819,
    0x0808081908081908,
    0x0808081908190808,
    0x0808081908191919,
    0x0808081919080808,
    0x080808192b081908,
    0x080808192b192b08,
    0x0808082b08080808,
    0x0808082b0808082b,
    0x0808082b082b082b,
    0x0808082b2b08082b,
    0x0808190808080819,
    0x0808190808081908,
    0x0808190808190808,
    0x08081908082b0819,
    0x08081908082b1908,
    0x0808190819080808,
    0x080819081908082b,
    0x0808190819082b08,
    0x08081908192b0808,
    0x080819082b080819,
    0x080819082b081908,
    0x080819082b190808,
    0x080819082b2b1908,
    0x0808191908080808,
    0x080819190808082b,
    0x0808191908082b08,
    0x08081919082b0808,
    0x080819191908192b,
    0x08081919192b2b19,
    0x080819192b080808,
    0x080819192b190819,
    0x0808192b08082b19,
    0x0808192b08190808,
    0x0808192b19080808,
    0x0808192b2b081908,
    0x0808192b2b2b1908,
    0x08082b0808080808,
    0x08082b0808081919,
    0x08082b0808082b08,
    0x08082b0808191908,
    0x08082b08082b2b08,
    0x08082b0819080819,
    0x08082b0819081908,
    0x08082b0819190808,
    0x08082b081919082b,
    0x08082b082b082b08,
    0x08082b1908081908,
    0x08082b1919080808,
    0x08082b2b0808082b,
    0x08082b2b08191908,
    0x0819080808080819,
    0x0819080808081908,
    0x0819080808190808,
    0x08190808082b0819,
    0x0819080819080808,
    0x08190808192b0808,
    0x081908082b081908,
    0x081908082b190808,
    0x081908082b191919,
    0x0819081908080808,
    0x0819081908082b08,
    0x08190819082b0808,
    0x0819081919190808,
    0x0819081919192b2b,
    0x081908192b080808,
    0x0819082b082b1908,
    0x0819082b19081919,
    0x0819190808080808,
    0x0819190808082b08,
    0x08191908082b0808,
    0x08191908082b1919,
    0x0819190819082b19,
    0x081919082b080808,
    0x0819191908192b08,
    0x08191919192b082b,
    0x0819192b08080808,
    0x0819192b0819192b,
    0x08192b0808080819,
    0x08192b0808081908,
    0x08192b0808190808,
    0x08192b0819080808,
    0x08192b082b080819,
    0x08192b1908080808,
    0x08192b1908081919,
    0x08192b192b2b0808,
    0x08192b2b19190819,
    0x082b080808080808,
    0x082b08080808082b,
    0x082b080808082b2b,
    0x082b080819081908,
    0x082b0808192b0819,
    0x082b08082b080808,
    0x082b08082b08082b,
    0x082b0819082b2b19,
    0x082b081919082b08,
    0x082b082b08080808,
    0x082b082b0808082b,
    0x082b190808080819,
    0x082b190808081908,
    0x082b190808190808,
    0x082b190819080808,
    0x082b19081919192b,
    0x082b191908080808,
    0x082b191919080819,
    0x082b1919192b1908,
    0x082b192b2b190808,
    0x082b2b0808082b08,
    0x082b2b08082b0808,
    0x082b2b082b191908,
    0x082b2b2b19081908,
    0x1908080808080819,
    0x1908080808081908,
    0x1908080808190808,
    0x1908080808192b08,
    0x19080808082b0819,
    0x19080808082b1908,
    0x1908080819080808,
    0x1908080819082b08,
    0x190808081919192b,
    0x19080808192b0808,
    0x190808082b080819,
    0x190808082b081908,
    0x190808082b190808,
    0x1908081908080808,
    0x19080819082b0808,
    0x19080819192b0819,
    0x190808192b080808,
    0x190808192b081919,
    0x1908082b08080819,
    0x1908082b08190808,
    0x1908082b19082b08,
    0x1908082b1919192b,
    0x1908082b192b2b08,
    0x1908190808080808,
    0x1908190808082b08,
    0x19081908082b0808,
    0x190819082b080808,
    0x190819082b192b19,
    0x190819190819082b,
    0x19081919082b1908,
    0x1908192b08080808,
    0x19082b0808080819,
    0x19082b0808081908,
    0x19082b0808190808,
    0x19082b0819080808,
    0x19082b0819081919,
    0x19082b1908080808,
    0x19082b1919192b08,
    0x19082b19192b0819,
    0x19082b192b08082b,
    0x19082b2b19081919,
    0x19082b2b2b190808,
    0x1919080808080808,
    0x1919080808082b08,
    0x1919080808190819,
    0x1919080808192b19,
    0x19190808082b0808,
    0x191908082b080808,
    0x191908082b082b08,
    0x1919081908081908,
    0x191908191908082b,
    0x191908192b2b1908,
    0x1919082b2b190819,
    0x191919082b190808,
    0x191919082b19082b,
    0x1919191908082b2b,
    0x1919192b08080819,
    0x1919192b19191908,
    0x19192b0808080808,
    0x19192b0808190819,
    0x19192b0808192b19,
    0x19192b08192b1908,
    0x19192b1919080808,
    0x19192b2b08082b08,
    0x192b080808081908,
    0x192b080808190808,
    0x192b080819080808,
    0x192b0808192b2b08,
    0x192b081908080808,
    0x192b081919191919,
    0x192b082b08192b08,
    0x192b082b192b0808,
    0x192b190808080808,
    0x192b190808081919,
    0x192b191908190808,
    0x192b19190819082b,
    0x192b19192b081908,
    0x192b2b081908082b,
    0x2b08080808080808,
    0x2b0808080808082b,
    0x2b08080808082b2b,
    0x2b08080819080819,
    0x2b0808082b08082b,
    0x2b08081908081908,
    0x2b08081908192b08,
    0x2b08081919080808,
    0x2b08082b08190819,
    0x2b08190808080819,
    0x2b08190808081908,
    0x2b08190808190808,
    0x2b08190808191919,
    0x2b08190819080808,
    0x2b081908192b0808,
    0x2b08191908080808,
    0x2b0819191908192b,
    0x2b0819192b191908,
    0x2b08192b08082b19,
    0x2b08192b19080808,
    0x2b08192b192b0808,
    0x2b082b080808082b,
    0x2b082b1908081908,
    0x2b082b2b08190819,
    0x2b19080808081908,
    0x2b19080808190808,
    0x2b190808082b1908,
    0x2b19080819080808,
    0x2b1908082b2b0819,
    0x2b1908190819192b,
    0x2b1908192b080808,
    0x2b19082b19081919,
    0x2b19190808080808,
    0x2b191908082b082b,
    0x2b19190819081908,
    0x2b19191919190819,
    0x2b192b082b080819,
    0x2b192b19082b0808,
    0x2b2b08080808082b,
    0x2b2b080819190808,
    0x2b2b08082b081919,
    0x2b2b081908082b19,
    0x2b2b082b08080808,
    0x2b2b190808192b08,
    0x2b2b2b0819190808,
    0x2b2b2b1908081908,
];

/// ggml's IQ2_S grid (`iq2s_grid`, ggml-common.h): 1024 vectors of eight
/// magnitudes, one byte each, little-endian in the u64.
pub const IQ2S_GRID: [u64; 1024] = [
    0x0808080808080808,
    0x080808080808082b,
    0x0808080808081919,
    0x0808080808082b08,
    0x0808080808082b2b,
    0x0808080808190819,
    0x0808080808191908,
    0x080808080819192b,
    0x0808080808192b19,
    0x08080808082b0808,
    0x08080808082b082b,
    0x08080808082b1919,
    0x08080808082b2b08,
    0x0808080819080819,
    0x0808080819081908,
    0x080808081908192b,
    0x0808080819082b19,
    0x0808080819190808,
    0x080808081919082b,
    0x0808080819191919,
    0x0808080819192b08,
    0x08080808192b0819,
    0x08080808192b1908,
    0x08080808192b192b,
    0x08080808192b2b19,
    0x080808082b080808,
    0x080808082b08082b,
    0x080808082b081919,
    0x080808082b082b08,
    0x080808082b190819,
    0x080808082b191908,
    0x080808082b2b0808,
    0x080808082b2b1919,
    0x080808082b2b2b2b,
    0x0808081908080819,
    0x0808081908081908,
    0x080808190808192b,
    0x0808081908082b19,
    0x0808081908190808,
    0x080808190819082b,
    0x0808081908191919,
    0x0808081908192b08,
    0x08080819082b0819,
    0x08080819082b1908,
    0x0808081919080808,
    0x080808191908082b,
    0x0808081919081919,
    0x0808081919082b08,
    0x0808081919190819,
    0x0808081919191908,
    0x080808191919192b,
    0x0808081919192b19,
    0x08080819192b0808,
    0x08080819192b1919,
    0x08080819192b2b08,
    0x080808192b080819,
    0x080808192b081908,
    0x080808192b190808,
    0x080808192b19082b,
    0x080808192b191919,
    0x080808192b2b0819,
    0x080808192b2b1908,
    0x0808082b08080808,
    0x0808082b0808082b,
    0x0808082b08081919,
    0x0808082b08082b08,
    0x0808082b08190819,
    0x0808082b08191908,
    0x0808082b082b0808,
    0x0808082b082b2b2b,
    0x0808082b19080819,
    0x0808082b19081908,
    0x0808082b1908192b,
    0x0808082b19082b19,
    0x0808082b19190808,
    0x0808082b19191919,
    0x0808082b2b080808,
    0x0808082b2b081919,
    0x0808082b2b082b2b,
    0x0808082b2b191908,
    0x0808082b2b2b082b,
    0x0808190808080819,
    0x0808190808081908,
    0x080819080808192b,
    0x0808190808082b19,
    0x0808190808190808,
    0x080819080819082b,
    0x0808190808191919,
    0x0808190808192b08,
    0x08081908082b0819,
    0x08081908082b1908,
    0x08081908082b192b,
    0x08081908082b2b19,
    0x0808190819080808,
    0x080819081908082b,
    0x0808190819081919,
    0x0808190819082b08,
    0x0808190819082b2b,
    0x0808190819190819,
    0x0808190819191908,
    0x080819081919192b,
    0x0808190819192b19,
    0x08081908192b0808,
    0x08081908192b082b,
    0x08081908192b1919,
    0x080819082b080819,
    0x080819082b081908,
    0x080819082b08192b,
    0x080819082b082b19,
    0x080819082b190808,
    0x080819082b191919,
    0x080819082b192b08,
    0x080819082b2b0819,
    0x080819082b2b1908,
    0x0808191908080808,
    0x080819190808082b,
    0x0808191908081919,
    0x0808191908082b08,
    0x0808191908082b2b,
    0x0808191908190819,
    0x0808191908191908,
    0x080819190819192b,
    0x0808191908192b19,
    0x08081919082b0808,
    0x08081919082b1919,
    0x08081919082b2b08,
    0x0808191919080819,
    0x0808191919081908,
    0x080819191908192b,
    0x0808191919082b19,
    0x0808191919190808,
    0x080819191919082b,
    0x0808191919191919,
    0x0808191919192b08,
    0x08081919192b0819,
    0x08081919192b1908,
    0x080819192b080808,
    0x080819192b08082b,
    0x080819192b081919,
    0x080819192b082b08,
    0x080819192b190819,
    0x080819192b191908,
    0x080819192b2b0808,
    0x0808192b08080819,
    0x0808192b08081908,
    0x0808192b0808192b,
    0x0808192b08082b19,
    0x0808192b08190808,
    0x0808192b08191919,
    0x0808192b19080808,
    0x0808192b19081919,
    0x0808192b19082b08,
    0x0808192b19190819,
    0x0808192b19191908,
    0x0808192b192b0808,
    0x0808192b2b080819,
    0x0808192b2b081908,
    0x0808192b2b190808,
    0x08082b0808080808,
    0x08082b080808082b,
    0x08082b0808081919,
    0x08082b0808082b08,
    0x08082b0808190819,
    0x08082b0808191908,
    0x08082b080819192b,
    0x08082b0808192b19,
    0x08082b08082b0808,
    0x08082b08082b1919,
    0x08082b08082b2b2b,
    0x08082b0819080819,
    0x08082b0819081908,
    0x08082b081908192b,
    0x08082b0819082b19,
    0x08082b0819190808,
    0x08082b081919082b,
    0x08082b0819191919,
    0x08082b0819192b08,
    0x08082b08192b0819,
    0x08082b08192b1908,
    0x08082b082b080808,
    0x08082b082b081919,
    0x08082b082b191908,
    0x08082b082b2b2b2b,
    0x08082b1908080819,
    0x08082b1908081908,
    0x08082b1908190808,
    0x08082b190819082b,
    0x08082b1908191919,
    0x08082b1908192b08,
    0x08082b19082b0819,
    0x08082b1919080808,
    0x08082b1919081919,
    0x08082b1919082b08,
    0x08082b1919190819,
    0x08082b1919191908,
    0x08082b19192b0808,
    0x08082b192b080819,
    0x08082b192b190808,
    0x08082b2b08080808,
    0x08082b2b08190819,
    0x08082b2b08191908,
    0x08082b2b082b082b,
    0x08082b2b082b2b08,
    0x08082b2b082b2b2b,
    0x08082b2b19190808,
    0x08082b2b2b192b19,
    0x0819080808080819,
    0x0819080808081908,
    0x081908080808192b,
    0x0819080808082b19,
    0x0819080808190808,
    0x081908080819082b,
    0x0819080808191919,
    0x0819080808192b08,
    0x08190808082b0819,
    0x08190808082b1908,
    0x08190808082b192b,
    0x0819080819080808,
    0x081908081908082b,
    0x0819080819081919,
    0x0819080819082b08,
    0x0819080819190819,
    0x0819080819191908,
    0x081908081919192b,
    0x0819080819192b19,
    0x08190808192b0808,
    0x08190808192b082b,
    0x08190808192b1919,
    0x08190808192b2b08,
    0x081908082b080819,
    0x081908082b081908,
    0x081908082b08192b,
    0x081908082b190808,
    0x081908082b191919,
    0x081908082b192b08,
    0x081908082b2b0819,
    0x081908082b2b1908,
    0x0819081908080808,
    0x081908190808082b,
    0x0819081908081919,
    0x0819081908082b08,
    0x0819081908082b2b,
    0x0819081908190819,
    0x0819081908191908,
    0x081908190819192b,
    0x0819081908192b19,
    0x08190819082b0808,
    0x08190819082b082b,
    0x08190819082b1919,
    0x08190819082b2b08,
    0x0819081919080819,
    0x0819081919081908,
    0x081908191908192b,
    0x0819081919082b19,
    0x0819081919190808,
    0x081908191919082b,
    0x0819081919191919,
    0x0819081919192b08,
    0x08190819192b0819,
    0x08190819192b1908,
    0x081908192b080808,
    0x081908192b08082b,
    0x081908192b081919,
    0x081908192b082b08,
    0x081908192b190819,
    0x081908192b191908,
    0x0819082b08080819,
    0x0819082b08081908,
    0x0819082b08082b19,
    0x0819082b08190808,
    0x0819082b08191919,
    0x0819082b082b0819,
    0x0819082b082b1908,
    0x0819082b19080808,
    0x0819082b19081919,
    0x0819082b19190819,
    0x0819082b19191908,
    0x0819082b2b080819,
    0x0819082b2b081908,
    0x0819082b2b190808,
    0x0819190808080808,
    0x081919080808082b,
    0x0819190808081919,
    0x0819190808082b08,
    0x0819190808190819,
    0x0819190808191908,
    0x081919080819192b,
    0x0819190808192b19,
    0x08191908082b0808,
    0x08191908082b1919,
    0x08191908082b2b08,
    0x0819190819080819,
    0x0819190819081908,
    0x081919081908192b,
    0x0819190819082b19,
    0x0819190819190808,
    0x081919081919082b,
    0x0819190819191919,
    0x0819190819192b08,
    0x08191908192b0819,
    0x08191908192b1908,
    0x081919082b080808,
    0x081919082b08082b,
    0x081919082b081919,
    0x081919082b082b08,
    0x081919082b190819,
    0x081919082b191908,
    0x081919082b2b0808,
    0x0819191908080819,
    0x0819191908081908,
    0x081919190808192b,
    0x0819191908082b19,
    0x0819191908190808,
    0x081919190819082b,
    0x0819191908191919,
    0x0819191908192b08,
    0x08191919082b0819,
    0x08191919082b1908,
    0x0819191919080808,
    0x081919191908082b,
    0x0819191919081919,
    0x0819191919082b08,
    0x0819191919190819,
    0x0819191919191908,
    0x08191919192b0808,
    0x081919192b080819,
    0x081919192b081908,
    0x081919192b190808,
    0x0819192b08080808,
    0x0819192b08081919,
    0x0819192b08082b08,
    0x0819192b08190819,
    0x0819192b08191908,
    0x0819192b082b0808,
    0x0819192b19080819,
    0x0819192b19081908,
    0x0819192b19190808,
    0x0819192b2b080808,
    0x0819192b2b2b2b2b,
    0x08192b0808080819,
    0x08192b0808081908,
    0x08192b080808192b,
    0x08192b0808082b19,
    0x08192b0808190808,
    0x08192b0808191919,
    0x08192b0808192b08,
    0x08192b08082b0819,
    0x08192b0819080808,
    0x08192b081908082b,
    0x08192b0819081919,
    0x08192b0819082b08,
    0x08192b0819190819,
    0x08192b0819191908,
    0x08192b08192b0808,
    0x08192b082b080819,
    0x08192b082b081908,
    0x08192b1908080808,
    0x08192b190808082b,
    0x08192b1908081919,
    0x08192b1908082b08,
    0x08192b1908190819,
    0x08192b1908191908,
    0x08192b19082b0808,
    0x08192b1919080819,
    0x08192b1919081908,
    0x08192b1919190808,
    0x08192b19192b2b19,
    0x08192b192b2b082b,
    0x08192b2b08081908,
    0x08192b2b08190808,
    0x08192b2b19080808,
    0x08192b2b1919192b,
    0x082b080808080808,
    0x082b08080808082b,
    0x082b080808081919,
    0x082b080808082b08,
    0x082b080808190819,
    0x082b080808191908,
    0x082b08080819192b,
    0x082b080808192b19,
    0x082b0808082b0808,
    0x082b0808082b1919,
    0x082b0808082b2b2b,
    0x082b080819080819,
    0x082b080819081908,
    0x082b080819190808,
    0x082b08081919082b,
    0x082b080819191919,
    0x082b0808192b1908,
    0x082b08082b080808,
    0x082b08082b082b2b,
    0x082b08082b191908,
    0x082b08082b2b2b2b,
    0x082b081908080819,
    0x082b081908081908,
    0x082b081908190808,
    0x082b08190819082b,
    0x082b081908191919,
    0x082b0819082b0819,
    0x082b081919080808,
    0x082b08191908082b,
    0x082b081919081919,
    0x082b081919190819,
    0x082b081919191908,
    0x082b0819192b0808,
    0x082b08192b080819,
    0x082b08192b081908,
    0x082b08192b190808,
    0x082b082b08080808,
    0x082b082b08082b2b,
    0x082b082b082b082b,
    0x082b082b082b2b08,
    0x082b082b082b2b2b,
    0x082b082b19081908,
    0x082b082b19190808,
    0x082b082b2b082b08,
    0x082b082b2b082b2b,
    0x082b082b2b2b2b08,
    0x082b190808080819,
    0x082b190808081908,
    0x082b19080808192b,
    0x082b190808082b19,
    0x082b190808190808,
    0x082b190808191919,
    0x082b190808192b08,
    0x082b1908082b0819,
    0x082b1908082b1908,
    0x082b190819080808,
    0x082b19081908082b,
    0x082b190819081919,
    0x082b190819082b08,
    0x082b190819190819,
    0x082b190819191908,
    0x082b1908192b0808,
    0x082b19082b080819,
    0x082b19082b081908,
    0x082b19082b190808,
    0x082b191908080808,
    0x082b191908081919,
    0x082b191908082b08,
    0x082b191908190819,
    0x082b191908191908,
    0x082b1919082b0808,
    0x082b191919080819,
    0x082b191919081908,
    0x082b191919190808,
    0x082b1919192b192b,
    0x082b19192b080808,
    0x082b192b08080819,
    0x082b192b08081908,
    0x082b192b08190808,
    0x082b192b19080808,
    0x082b192b19192b19,
    0x082b2b0808080808,
    0x082b2b0808081919,
    0x082b2b0808190819,
    0x082b2b0808191908,
    0x082b2b0819080819,
    0x082b2b0819081908,
    0x082b2b0819190808,
    0x082b2b082b082b2b,
    0x082b2b082b2b2b2b,
    0x082b2b1908080819,
    0x082b2b1908081908,
    0x082b2b1908190808,
    0x082b2b192b191919,
    0x082b2b2b08082b2b,
    0x082b2b2b082b082b,
    0x082b2b2b192b1908,
    0x082b2b2b2b082b08,
    0x082b2b2b2b082b2b,
    0x1908080808080819,
    0x1908080808081908,
    0x190808080808192b,
    0x1908080808082b19,
    0x1908080808190808,
    0x190808080819082b,
    0x1908080808191919,
    0x1908080808192b08,
    0x1908080808192b2b,
    0x19080808082b0819,
    0x19080808082b1908,
    0x19080808082b192b,
    0x1908080819080808,
    0x190808081908082b,
    0x1908080819081919,
    0x1908080819082b08,
    0x1908080819082b2b,
    0x1908080819190819,
    0x1908080819191908,
    0x190808081919192b,
    0x1908080819192b19,
    0x19080808192b0808,
    0x19080808192b082b,
    0x19080808192b1919,
    0x190808082b080819,
    0x190808082b081908,
    0x190808082b190808,
    0x190808082b191919,
    0x190808082b192b08,
    0x190808082b2b0819,
    0x190808082b2b1908,
    0x1908081908080808,
    0x190808190808082b,
    0x1908081908081919,
    0x1908081908082b08,
    0x1908081908190819,
    0x1908081908191908,
    0x190808190819192b,
    0x1908081908192b19,
    0x19080819082b0808,
    0x19080819082b082b,
    0x19080819082b1919,
    0x1908081919080819,
    0x1908081919081908,
    0x190808191908192b,
    0x1908081919082b19,
    0x1908081919190808,
    0x190808191919082b,
    0x1908081919191919,
    0x1908081919192b08,
    0x19080819192b0819,
    0x19080819192b1908,
    0x190808192b080808,
    0x190808192b08082b,
    0x190808192b081919,
    0x190808192b082b08,
    0x190808192b190819,
    0x190808192b191908,
    0x190808192b2b0808,
    0x1908082b08080819,
    0x1908082b08081908,
    0x1908082b08190808,
    0x1908082b0819082b,
    0x1908082b08191919,
    0x1908082b08192b08,
    0x1908082b082b1908,
    0x1908082b19080808,
    0x1908082b19081919,
    0x1908082b19082b08,
    0x1908082b19190819,
    0x1908082b19191908,
    0x1908082b192b0808,
    0x1908082b2b080819,
    0x1908082b2b081908,
    0x1908190808080808,
    0x190819080808082b,
    0x1908190808081919,
    0x1908190808082b08,
    0x1908190808082b2b,
    0x1908190808190819,
    0x1908190808191908,
    0x190819080819192b,
    0x1908190808192b19,
    0x19081908082b0808,
    0x19081908082b082b,
    0x19081908082b1919,
    0x19081908082b2b08,
    0x1908190819080819,
    0x1908190819081908,
    0x190819081908192b,
    0x1908190819082b19,
    0x1908190819190808,
    0x190819081919082b,
    0x1908190819191919,
    0x1908190819192b08,
    0x19081908192b0819,
    0x19081908192b1908,
    0x190819082b080808,
    0x190819082b08082b,
    0x190819082b081919,
    0x190819082b082b08,
    0x190819082b190819,
    0x190819082b191908,
    0x190819082b2b0808,
    0x1908191908080819,
    0x1908191908081908,
    0x190819190808192b,
    0x1908191908082b19,
    0x1908191908190808,
    0x190819190819082b,
    0x1908191908191919,
    0x1908191908192b08,
    0x19081919082b0819,
    0x19081919082b1908,
    0x1908191919080808,
    0x190819191908082b,
    0x1908191919081919,
    0x1908191919082b08,
    0x1908191919190819,
    0x1908191919191908,
    0x19081919192b0808,
    0x19081919192b2b2b,
    0x190819192b080819,
    0x190819192b081908,
    0x190819192b190808,
    0x1908192b08080808,
    0x1908192b0808082b,
    0x1908192b08081919,
    0x1908192b08082b08,
    0x1908192b08190819,
    0x1908192b08191908,
    0x1908192b082b0808,
    0x1908192b19080819,
    0x1908192b19081908,
    0x1908192b19190808,
    0x1908192b2b080808,
    0x1908192b2b2b1919,
    0x19082b0808080819,
    0x19082b0808081908,
    0x19082b0808082b19,
    0x19082b0808190808,
    0x19082b080819082b,
    0x19082b0808191919,
    0x19082b0808192b08,
    0x19082b08082b0819,
    0x19082b08082b1908,
    0x19082b0819080808,
    0x19082b081908082b,
    0x19082b0819081919,
    0x19082b0819082b08,
    0x19082b0819190819,
    0x19082b0819191908,
    0x19082b08192b0808,
    0x19082b082b081908,
    0x19082b082b190808,
    0x19082b1908080808,
    0x19082b190808082b,
    0x19082b1908081919,
    0x19082b1908082b08,
    0x19082b1908190819,
    0x19082b1908191908,
    0x19082b19082b0808,
    0x19082b1919080819,
    0x19082b1919081908,
    0x19082b1919190808,
    0x19082b192b080808,
    0x19082b192b19192b,
    0x19082b2b08080819,
    0x19082b2b08081908,
    0x19082b2b08190808,
    0x19082b2b19080808,
    0x1919080808080808,
    0x191908080808082b,
    0x1919080808081919,
    0x1919080808082b08,
    0x1919080808190819,
    0x1919080808191908,
    0x191908080819192b,
    0x1919080808192b19,
    0x19190808082b0808,
    0x19190808082b082b,
    0x19190808082b1919,
    0x19190808082b2b08,
    0x1919080819080819,
    0x1919080819081908,
    0x191908081908192b,
    0x1919080819082b19,
    0x1919080819190808,
    0x191908081919082b,
    0x1919080819191919,
    0x1919080819192b08,
    0x19190808192b0819,
    0x19190808192b1908,
    0x191908082b080808,
    0x191908082b08082b,
    0x191908082b081919,
    0x191908082b082b08,
    0x191908082b190819,
    0x191908082b191908,
    0x1919081908080819,
    0x1919081908081908,
    0x191908190808192b,
    0x1919081908082b19,
    0x1919081908190808,
    0x191908190819082b,
    0x1919081908191919,
    0x1919081908192b08,
    0x19190819082b0819,
    0x19190819082b1908,
    0x1919081919080808,
    0x191908191908082b,
    0x1919081919081919,
    0x1919081919082b08,
    0x1919081919190819,
    0x1919081919191908,
    0x19190819192b0808,
    0x191908192b080819,
    0x191908192b081908,
    0x191908192b190808,
    0x1919082b08080808,
    0x1919082b08081919,
    0x1919082b08082b08,
    0x1919082b08190819,
    0x1919082b08191908,
    0x1919082b082b0808,
    0x1919082b19080819,
    0x1919082b19081908,
    0x1919082b19190808,
    0x1919082b192b2b19,
    0x1919082b2b080808,
    0x1919190808080819,
    0x1919190808081908,
    0x191919080808192b,
    0x1919190808082b19,
    0x1919190808190808,
    0x191919080819082b,
    0x1919190808191919,
    0x1919190808192b08,
    0x19191908082b0819,
    0x19191908082b1908,
    0x1919190819080808,
    0x191919081908082b,
    0x1919190819081919,
    0x1919190819082b08,
    0x1919190819190819,
    0x1919190819191908,
    0x19191908192b0808,
    0x191919082b080819,
    0x191919082b081908,
    0x191919082b190808,
    0x1919191908080808,
    0x191919190808082b,
    0x1919191908081919,
    0x1919191908082b08,
    0x1919191908190819,
    0x1919191908191908,
    0x19191919082b0808,
    0x1919191919080819,
    0x1919191919081908,
    0x1919191919190808,
    0x191919192b080808,
    0x1919192b08080819,
    0x1919192b08081908,
    0x1919192b08190808,
    0x1919192b082b192b,
    0x1919192b19080808,
    0x19192b0808080808,
    0x19192b080808082b,
    0x19192b0808081919,
    0x19192b0808082b08,
    0x19192b0808190819,
    0x19192b0808191908,
    0x19192b08082b0808,
    0x19192b0819080819,
    0x19192b0819081908,
    0x19192b0819190808,
    0x19192b0819192b2b,
    0x19192b082b080808,
    0x19192b1908080819,
    0x19192b1908081908,
    0x19192b1908190808,
    0x19192b1919080808,
    0x19192b2b08080808,
    0x19192b2b08192b19,
    0x19192b2b2b081919,
    0x19192b2b2b2b2b08,
    0x192b080808080819,
    0x192b080808081908,
    0x192b08080808192b,
    0x192b080808190808,
    0x192b08080819082b,
    0x192b080808191919,
    0x192b080808192b08,
    0x192b0808082b0819,
    0x192b0808082b1908,
    0x192b080819080808,
    0x192b080819081919,
    0x192b080819082b08,
    0x192b080819190819,
    0x192b080819191908,
    0x192b0808192b0808,
    0x192b08082b081908,
    0x192b08082b190808,
    0x192b081908080808,
    0x192b08190808082b,
    0x192b081908081919,
    0x192b081908082b08,
    0x192b081908190819,
    0x192b081908191908,
    0x192b0819082b0808,
    0x192b081919080819,
    0x192b081919081908,
    0x192b081919190808,
    0x192b08192b080808,
    0x192b08192b192b19,
    0x192b082b08081908,
    0x192b082b08190808,
    0x192b082b19080808,
    0x192b082b1919192b,
    0x192b082b2b2b0819,
    0x192b190808080808,
    0x192b190808081919,
    0x192b190808082b08,
    0x192b190808190819,
    0x192b190808191908,
    0x192b1908082b0808,
    0x192b190819080819,
    0x192b190819081908,
    0x192b190819190808,
    0x192b19082b080808,
    0x192b191908080819,
    0x192b191908081908,
    0x192b191908190808,
    0x192b191919080808,
    0x192b191919082b2b,
    0x192b1919192b2b08,
    0x192b19192b19082b,
    0x192b192b08080808,
    0x192b192b2b191908,
    0x192b2b0808080819,
    0x192b2b0808081908,
    0x192b2b0808190808,
    0x192b2b08192b1919,
    0x192b2b082b192b08,
    0x192b2b1908080808,
    0x192b2b19082b2b2b,
    0x192b2b2b1908082b,
    0x192b2b2b2b2b0819,
    0x2b08080808080808,
    0x2b0808080808082b,
    0x2b08080808081919,
    0x2b08080808082b08,
    0x2b08080808190819,
    0x2b08080808191908,
    0x2b08080808192b19,
    0x2b080808082b0808,
    0x2b080808082b1919,
    0x2b08080819080819,
    0x2b08080819081908,
    0x2b08080819190808,
    0x2b0808081919082b,
    0x2b08080819191919,
    0x2b08080819192b08,
    0x2b080808192b0819,
    0x2b0808082b080808,
    0x2b0808082b081919,
    0x2b0808082b190819,
    0x2b0808082b191908,
    0x2b08081908080819,
    0x2b08081908081908,
    0x2b08081908082b19,
    0x2b08081908190808,
    0x2b0808190819082b,
    0x2b08081908191919,
    0x2b08081908192b08,
    0x2b080819082b0819,
    0x2b080819082b1908,
    0x2b08081919080808,
    0x2b0808191908082b,
    0x2b08081919081919,
    0x2b08081919082b08,
    0x2b08081919190819,
    0x2b08081919191908,
    0x2b0808192b080819,
    0x2b0808192b081908,
    0x2b0808192b190808,
    0x2b0808192b2b2b19,
    0x2b08082b08080808,
    0x2b08082b08081919,
    0x2b08082b08082b2b,
    0x2b08082b08190819,
    0x2b08082b08191908,
    0x2b08082b19080819,
    0x2b08082b19081908,
    0x2b08082b19190808,
    0x2b08190808080819,
    0x2b08190808081908,
    0x2b0819080808192b,
    0x2b08190808082b19,
    0x2b08190808190808,
    0x2b0819080819082b,
    0x2b08190808191919,
    0x2b08190808192b08,
    0x2b081908082b0819,
    0x2b08190819080808,
    0x2b0819081908082b,
    0x2b08190819081919,
    0x2b08190819082b08,
    0x2b08190819190819,
    0x2b08190819191908,
    0x2b081908192b0808,
    0x2b0819082b080819,
    0x2b0819082b081908,
    0x2b0819082b190808,
    0x2b08191908080808,
    0x2b0819190808082b,
    0x2b08191908081919,
    0x2b08191908082b08,
    0x2b08191908190819,
    0x2b08191908191908,
    0x2b081919082b0808,
    0x2b08191919080819,
    0x2b08191919081908,
    0x2b08191919190808,
    0x2b0819192b080808,
    0x2b0819192b082b2b,
    0x2b08192b08080819,
    0x2b08192b08081908,
    0x2b08192b08190808,
    0x2b08192b082b2b19,
    0x2b08192b19080808,
    0x2b082b0808080808,
    0x2b082b0808081919,
    0x2b082b0808190819,
    0x2b082b0808191908,
    0x2b082b0819080819,
    0x2b082b0819081908,
    0x2b082b0819190808,
    0x2b082b082b2b082b,
    0x2b082b1908080819,
    0x2b082b1908081908,
    0x2b082b1919080808,
    0x2b082b19192b1919,
    0x2b082b2b082b082b,
    0x2b082b2b19192b08,
    0x2b082b2b19192b2b,
    0x2b082b2b2b08082b,
    0x2b082b2b2b2b082b,
    0x2b19080808080819,
    0x2b19080808081908,
    0x2b19080808082b19,
    0x2b19080808190808,
    0x2b1908080819082b,
    0x2b19080808191919,
    0x2b19080808192b08,
    0x2b190808082b1908,
    0x2b19080819080808,
    0x2b1908081908082b,
    0x2b19080819081919,
    0x2b19080819082b08,
    0x2b19080819190819,
    0x2b19080819191908,
    0x2b190808192b0808,
    0x2b1908082b080819,
    0x2b1908082b081908,
    0x2b1908082b190808,
    0x2b19081908080808,
    0x2b19081908081919,
    0x2b19081908190819,
    0x2b19081908191908,
    0x2b19081919080819,
    0x2b19081919081908,
    0x2b19081919190808,
    0x2b19081919192b2b,
    0x2b19082b08080819,
    0x2b19082b08081908,
    0x2b19082b08190808,
    0x2b19082b19080808,
    0x2b19082b2b2b192b,
    0x2b19190808080808,
    0x2b1919080808082b,
    0x2b19190808081919,
    0x2b19190808082b08,
    0x2b19190808190819,
    0x2b19190808191908,
    0x2b191908082b0808,
    0x2b19190819080819,
    0x2b19190819081908,
    0x2b19190819190808,
    0x2b1919082b080808,
    0x2b1919082b19192b,
    0x2b19191908080819,
    0x2b19191908081908,
    0x2b19191908190808,
    0x2b19191919080808,
    0x2b1919192b192b08,
    0x2b1919192b2b0819,
    0x2b19192b08080808,
    0x2b19192b1908192b,
    0x2b19192b192b1908,
    0x2b192b0808080819,
    0x2b192b0808081908,
    0x2b192b0808190808,
    0x2b192b08082b192b,
    0x2b192b0819080808,
    0x2b192b082b2b2b19,
    0x2b192b1908080808,
    0x2b192b1919082b19,
    0x2b192b191919082b,
    0x2b192b2b2b190808,
    0x2b2b080808080808,
    0x2b2b080808081919,
    0x2b2b080808082b2b,
    0x2b2b080808191908,
    0x2b2b0808082b082b,
    0x2b2b0808082b2b2b,
    0x2b2b080819080819,
    0x2b2b080819081908,
    0x2b2b080819190808,
    0x2b2b08082b2b082b,
    0x2b2b08082b2b2b2b,
    0x2b2b081919080808,
    0x2b2b0819192b1919,
    0x2b2b082b0808082b,
    0x2b2b082b08082b2b,
    0x2b2b082b082b082b,
    0x2b2b082b082b2b08,
    0x2b2b082b082b2b2b,
    0x2b2b082b2b08082b,
    0x2b2b082b2b082b08,
    0x2b2b082b2b082b2b,
    0x2b2b082b2b2b2b08,
    0x2b2b190808080819,
    0x2b2b190808081908,
    0x2b2b190808190808,
    0x2b2b190819080808,
    0x2b2b19082b082b19,
    0x2b2b19082b2b1908,
    0x2b2b191908080808,
    0x2b2b191908192b19,
    0x2b2b192b19190819,
    0x2b2b2b0808082b2b,
    0x2b2b2b08082b2b08,
    0x2b2b2b082b2b082b,
    0x2b2b2b1919191908,
    0x2b2b2b192b08192b,
    0x2b2b2b2b08082b08,
    0x2b2b2b2b08082b2b,
    0x2b2b2b2b082b0808,
    0x2b2b2b2b082b082b,
    0x2b2b2b2b082b2b08,
    0x2b2b2b2b2b082b08,
    0x2b2b2b2b2b2b2b2b,
];

#[cfg(test)]
#[path = "../tests/unit/gguf.rs"]
mod tests;
