//! Bind reusable state to the mapped weights and execution policy. Snapshot
//! sizes come from the validated model, never from lengths in a cache file.

use super::Segment;
use crate::{
    metal::MetalContext,
    tensor::{DType, Tensor},
};
use anyhow::{Context, Result, ensure};
use std::{io::Read, path::Path};

/// Record the generation before opening the GGUF. A replacement or an
/// edit between sampled weight blocks invalidates the disk cache too.
pub(crate) fn file_generation(path: &Path) -> Result<String> {
    use std::os::unix::fs::MetadataExt;
    let m = std::fs::metadata(path)
        .with_context(|| format!("reading {}", path.display()))?;
    Ok(format!("{}-{}-{}-{}", m.dev(), m.ino(), m.ctime(), m.ctime_nsec()))
}

/// [`file_generation`] of every file under `dir` that defines a safetensors
/// model: its configs and index, and its weights in one file or in shards.
pub(crate) fn dir_generation(dir: &Path) -> Result<String> {
    let mut files = std::fs::read_dir(dir)
        .and_then(|entries| {
            entries.map(|e| e.map(|e| e.path())).collect::<std::io::Result<Vec<_>>>()
        })
        .with_context(|| format!("listing {}", dir.display()))?;
    files.retain(|f| f.extension().is_some_and(|e| e == "json" || e == "safetensors"));
    files.sort();
    let mut id = String::new();
    for file in &files {
        let name = file.file_name().unwrap_or_default().to_string_lossy();
        id += &format!("{name}:{};", file_generation(file)?);
    }
    Ok(id)
}

/// The mapping, ANE load and GGUF sampling open the file independently.
/// Never tag the old mapping with the identity of a later replacement.
pub(crate) fn checkpoint_identity(
    g: &crate::gguf::Gguf,
    generation: &str,
) -> Result<String> {
    let id = crate::qwen4exp::gguf::gguf_identity(g, None, None)?;
    ensure!(
        file_generation(&g.path)? == generation,
        "checkpoint {} changed during load",
        g.path.display()
    );
    Ok(format!("{id}-{generation}"))
}

pub(crate) fn tag(family: &str, id: &str, policy: impl std::fmt::Debug) -> String {
    let key = format!("{id};{};{policy:?}", std::env::consts::OS);
    let hash = crate::sha256::hex(&crate::sha256::sha256(key.as_bytes()));
    format!("{family}-v1-{hash}")
}

pub(crate) fn layout<'a>(
    pos: usize,
    tensors: impl IntoIterator<Item = &'a Tensor>,
) -> Vec<Segment> {
    std::iter::once(Segment::Bytes((pos as u64).to_le_bytes().to_vec()))
        .chain(tensors.into_iter().map(Segment::tensor))
        .collect()
}

pub(crate) fn read_position(r: &mut dyn Read, max: usize) -> Result<usize> {
    let mut bytes = [0; 8];
    r.read_exact(&mut bytes)?;
    let pos = usize::try_from(u64::from_le_bytes(bytes))?;
    ensure!(pos <= max, "snapshot position {pos} exceeds context {max}");
    Ok(pos)
}

pub(crate) fn read_tensor(
    ctx: &MetalContext,
    r: &mut dyn Read,
    n: usize,
    dtype: DType,
) -> Result<Tensor> {
    let t = Tensor::uninit(ctx, &[n], dtype)?;
    t.fill_from(r)?;
    Ok(t)
}

/// Persist only the valid rows in chronological order. In particular a reset
/// need not clear a large ring just to keep another session's tail off disk.
pub(crate) fn push_ring(
    out: &mut Vec<Segment>,
    t: &Tensor,
    pos: usize,
    ring: super::cache::Ring,
) {
    let stride = t.byte_len() / ring.slots;
    for (start, n) in ring.runs(pos) {
        out.push(Segment::host(&t.contents()[start * stride..(start + n) * stride]));
    }
}

pub(crate) fn read_ring(
    ctx: &MetalContext,
    r: &mut dyn Read,
    pos: usize,
    ring: super::cache::Ring,
    width: usize,
    dtype: DType,
) -> Result<Tensor> {
    let t = Tensor::zeros(ctx, &[ring.slots, width], dtype)?;
    for (start, n) in ring.runs(pos) {
        t.view(start * width, &[n, width])?.fill_from(r)?;
    }
    Ok(t)
}

#[cfg(test)]
#[path = "../../tests/unit/engine/checkpoint.rs"]
pub(crate) mod tests;
