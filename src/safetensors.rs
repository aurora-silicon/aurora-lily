//! Local safetensors checkpoint reading: index and shard headers plus byte-range reads.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, bail, ensure};
use serde::Deserialize;

/// The index file name a checkpoint directory is expected to contain.
const INDEX_NAME: &str = "model.safetensors.index.json";
/// The single-file checkpoint name used when no index is present.
const SINGLE_FILE_NAME: &str = "model.safetensors";

/// Safetensors dtypes lily can load. Anything else stays `Other` so unrelated
/// tensors (e.g. vision tower) never fail `open`; reading one is an error.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum SafetensorsDType {
    BF16,
    /// IEEE 754 binary16 (converted to BF16/F32 on load where kernels expect BF16/F32).
    F16,
    F32,
    /// Packed quantized weight codes in mlx checkpoints.
    U32,
    /// Raw unsigned bytes (packed NVFP4 nibbles, UE8M0 scales).
    U8,
    /// OCP FP8 E4M3FN bytes (NVFP4 block scales, MXFP8 weights).
    F8E4M3,
    /// 64-bit signed integer metadata (e.g. oMLX PLE hashing constants).
    I64,
    Other(String),
}

impl SafetensorsDType {
    fn from_str(s: &str) -> Self {
        match s {
            "BF16" => Self::BF16,
            "F16" => Self::F16,
            "F32" => Self::F32,
            "U32" => Self::U32,
            "U8" => Self::U8,
            "F8_E4M3" => Self::F8E4M3,
            "I64" => Self::I64,
            other => Self::Other(other.to_string()),
        }
    }

    pub fn size(&self) -> Option<usize> {
        match self {
            Self::U8 | Self::F8E4M3 => Some(1),
            Self::BF16 | Self::F16 => Some(2),
            Self::F32 | Self::U32 => Some(4),
            Self::I64 => Some(8),
            Self::Other(_) => None,
        }
    }
}

/// Where one tensor lives: its shard file plus absolute byte offsets.
#[derive(Clone)]
pub struct TensorMeta {
    pub dtype: SafetensorsDType,
    pub shape: Vec<usize>,
    shard: PathBuf,
    start: u64,
    end: u64,
}

impl TensorMeta {
    pub fn byte_len(&self) -> usize {
        (self.end - self.start) as usize
    }

    /// The shard file holding this tensor.
    pub fn shard(&self) -> &Path {
        &self.shard
    }

    /// Absolute byte offset of the tensor data within its shard file.
    pub fn start(&self) -> u64 {
        self.start
    }
}

/// A single tensor's entry in a safetensors JSON header.
#[derive(Deserialize)]
struct HeaderEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

#[derive(Deserialize)]
struct IndexFile {
    #[serde(default)]
    weight_map: BTreeMap<String, String>,
}

/// A parsed checkpoint directory: every tensor name mapped to its location.
pub struct Checkpoint {
    tensors: HashMap<String, TensorMeta>,
}

impl Checkpoint {
    /// Opens the checkpoint under `dir`, via `model.safetensors.index.json`
    /// when present or a single `model.safetensors` otherwise.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        Self::open_index(dir, INDEX_NAME)
    }

    /// Mistral publishes the same index schema under a consolidated name.
    pub(crate) fn open_index(dir: &Path, index_name: &str) -> Result<Self> {
        let index_path = dir.join(index_name);
        let shards: Vec<PathBuf> = if index_path.exists() {
            let bytes = std::fs::read(&index_path)
                .with_context(|| format!("reading {}", index_path.display()))?;
            let index: IndexFile =
                serde_json::from_slice(&bytes).context("parsing safetensors index")?;
            let mut names: Vec<&String> = index.weight_map.values().collect();
            names.sort();
            names.dedup();
            let mut out = Vec::with_capacity(names.len());
            for n in names {
                let rel = Path::new(n);
                ensure!(
                    !rel.is_absolute()
                        && rel
                            .components()
                            .all(|c| matches!(c, std::path::Component::Normal(_)))
                        && !n.is_empty(),
                    "invalid safetensors shard path {n:?} in {}",
                    index_path.display()
                );
                out.push(dir.join(rel));
            }
            out
        } else {
            let single = dir.join(SINGLE_FILE_NAME);
            ensure!(
                single.exists(),
                "no {index_name} or {SINGLE_FILE_NAME} under {}",
                dir.display()
            );
            vec![single]
        };

        let mut tensors = HashMap::new();
        for shard in shards {
            for (name, meta) in parse_shard_header(&shard)? {
                if tensors.insert(name.clone(), meta).is_some() {
                    bail!("tensor {name} appears in multiple shards");
                }
            }
        }
        Ok(Self { tensors })
    }

    /// Opens a single `.safetensors` file directly (e.g. `mtp.safetensors`).
    pub fn open_file(path: impl AsRef<Path>) -> Result<Self> {
        let tensors = parse_shard_header(path.as_ref())?;
        Ok(Self { tensors })
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn meta(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.get(name)
    }

    /// Reads one tensor's raw bytes (its native dtype layout).
    pub fn read(&self, name: &str) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        self.read_with(name, |meta| {
            bytes = vec![0u8; meta.byte_len()];
            Ok(&mut bytes)
        })?;
        Ok(bytes)
    }

    /// Reads one tensor's raw bytes into a caller-provided buffer, letting the
    /// caller size/place the destination (e.g. directly in an MTLBuffer).
    pub fn read_with<'a>(
        &self,
        name: &str,
        dest: impl FnOnce(&TensorMeta) -> Result<&'a mut [u8]>,
    ) -> Result<()> {
        let meta = self
            .tensors
            .get(name)
            .with_context(|| format!("tensor {name} not in checkpoint"))?;
        ensure!(
            meta.dtype.size().is_some(),
            "tensor {name} has unsupported dtype {:?}",
            meta.dtype
        );
        let buf = dest(meta)?;
        ensure!(
            buf.len() == meta.byte_len(),
            "destination for {name} is {} bytes, tensor is {}",
            buf.len(),
            meta.byte_len()
        );
        let mut file = File::open(&meta.shard)
            .with_context(|| format!("opening {}", meta.shard.display()))?;
        // Weights read once into GPU buffers must not evict the page cache:
        // the paged n-gram table lives there and would go cold on every load.
        set_nocache(&file);
        file.seek(SeekFrom::Start(meta.start))
            .with_context(|| format!("seeking to {name}"))?;
        file.read_exact(buf).with_context(|| format!("reading {name}"))?;
        drop_cached(&file, meta.start, buf.len());
        Ok(())
    }
}

fn set_nocache(_file: &File) {}

/// Drop the pages of the read range from the page cache right after reading
/// (`POSIX_FADV_DONTNEED`). The cache then holds at most one tensor of the
/// weights at a time instead of all of them, leaving the paged n-gram
/// table's pages alone. Pages that a live mapping uses (the n-gram table's
/// or a `new_buffer_mapped` `FileMapping`, where a tensor's first or last
/// page is shared with it) are kept by the kernel. Best effort.
#[cfg(target_os = "linux")]
pub(crate) fn drop_cached(file: &File, start: u64, len: usize) {
    use std::os::unix::io::AsRawFd as _;
    if len == 0 {
        return;
    }
    let (Ok(off), Ok(n)) = (libc::off_t::try_from(start), libc::off_t::try_from(len))
    else {
        return;
    };
    // SAFETY: advice on a valid descriptor; the return value is ignored.
    unsafe {
        libc::posix_fadvise(file.as_raw_fd(), off, n, libc::POSIX_FADV_DONTNEED);
    }
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn drop_cached(_file: &File, _start: u64, _len: usize) {}

/// Maximum JSON header size accepted before allocating (matches upstream
/// HuggingFace `safetensors` 100 MiB cap).
const MAX_HEADER_BYTES: u64 = 100 * 1024 * 1024;

/// Parses one shard's header: 8-byte little-endian header length, then the
/// JSON header; `data_offsets` are relative to the data section that follows.
fn parse_shard_header(path: &Path) -> Result<HashMap<String, TensorMeta>> {
    let mut file =
        File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let file_len =
        file.metadata().with_context(|| format!("stat {}", path.display()))?.len();
    let mut len_bytes = [0u8; 8];
    file.read_exact(&mut len_bytes)
        .with_context(|| format!("reading header length of {}", path.display()))?;
    let header_len = u64::from_le_bytes(len_bytes);
    ensure!(
        header_len <= MAX_HEADER_BYTES,
        "safetensors header length {header_len} exceeds {MAX_HEADER_BYTES} bytes in {}",
        path.display()
    );
    let data_section = 8u64.checked_add(header_len).with_context(|| {
        format!("safetensors header length overflow in {}", path.display())
    })?;
    ensure!(
        data_section <= file_len,
        "safetensors header ({data_section} bytes) exceeds file size {file_len} in {}",
        path.display()
    );
    let header_len_usize = usize::try_from(header_len)
        .context("safetensors header length exceeds usize")?;
    let mut header = vec![0u8; header_len_usize];
    file.read_exact(&mut header)
        .with_context(|| format!("reading header of {}", path.display()))?;

    // `__metadata__` is an optional free-form object, not a tensor entry.
    let raw: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(&header).context("parsing safetensors header")?;
    let mut out = HashMap::with_capacity(raw.len());
    for (name, value) in raw {
        if name == "__metadata__" {
            continue;
        }
        let entry: HeaderEntry = serde_json::from_value(value)
            .with_context(|| format!("parsing header entry for {name}"))?;
        let [rel_start, rel_end] = entry.data_offsets;
        ensure!(rel_end >= rel_start, "tensor {name} has reversed data offsets");
        let start = data_section
            .checked_add(rel_start)
            .with_context(|| format!("tensor {name} start offset overflows"))?;
        let end = data_section
            .checked_add(rel_end)
            .with_context(|| format!("tensor {name} end offset overflows"))?;
        ensure!(
            end <= file_len,
            "tensor {name} ends at {end}, past file size {file_len}"
        );
        let byte_len = rel_end - rel_start;
        usize::try_from(byte_len).with_context(|| {
            format!("tensor {name} byte length {byte_len} exceeds usize")
        })?;
        let dtype = SafetensorsDType::from_str(&entry.dtype);
        if let Some(elem_size) = dtype.size() {
            let numel = entry
                .shape
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
                .with_context(|| {
                    format!("tensor {name} shape {:?} overflows", entry.shape)
                })?;
            let expected = numel
                .checked_mul(elem_size as u64)
                .with_context(|| format!("tensor {name} byte size overflows"))?;
            ensure!(
                expected == byte_len,
                "tensor {name} byte length {byte_len} != shape {:?} * {:?} ({expected})",
                entry.shape,
                dtype
            );
        }
        out.insert(
            name,
            TensorMeta {
                dtype,
                shape: entry.shape,
                shard: path.to_path_buf(),
                start,
                end,
            },
        );
    }
    Ok(out)
}

#[cfg(test)]
#[path = "../tests/unit/safetensors.rs"]
mod tests;
