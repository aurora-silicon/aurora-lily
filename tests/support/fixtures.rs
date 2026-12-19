//! A cross-built test binary travels with a sibling lily-test-data directory.
//! Cargo runs in the source tree continue to use the checkout's live fixtures.

use std::path::PathBuf;

pub(crate) fn root() -> PathBuf {
    let exe = std::env::current_exe().expect("locate test executable");
    let bundled = exe.with_file_name("lily-test-data");
    if bundled.is_dir() { bundled } else { PathBuf::from(env!("CARGO_MANIFEST_DIR")) }
}

/// Parse a GGUF tensor table with aligned offsets for schema checks.
/// The weight data is a sparse hole. Remove the file after parsing.
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(crate) fn gguf_table(
    name: &str,
    tensors: &[(String, Vec<u64>, crate::gguf::GgmlType)],
) -> anyhow::Result<crate::gguf::Gguf> {
    with_gguf_table(name, tensors, |g, _| Ok(g))
}

/// Keep a private scratch directory and its GGUF alive while a test
/// populates selected weights and exercises readers that reopen the file.
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(crate) fn with_gguf_table<T>(
    name: &str,
    tensors: &[(String, Vec<u64>, crate::gguf::GgmlType)],
    inspect: impl FnOnce(crate::gguf::Gguf, &std::fs::File) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    use std::io::Write;

    let mut f = Vec::from(&b"GGUF"[..]);
    f.extend(3u32.to_le_bytes());
    f.extend((tensors.len() as u64).to_le_bytes());
    f.extend(0u64.to_le_bytes());
    let mut offset = 0u64;
    for (n, dims, ty) in tensors {
        f.extend((n.len() as u64).to_le_bytes());
        f.extend(n.as_bytes());
        f.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            f.extend(d.to_le_bytes());
        }
        f.extend((*ty as u32).to_le_bytes());
        f.extend(offset.to_le_bytes());
        let rows: u64 = dims[1..].iter().product();
        let bytes = ty.row_bytes(dims[0] as usize)? as u64 * rows;
        offset = (offset + bytes).next_multiple_of(32);
    }
    let data = (f.len() as u64).next_multiple_of(32);
    let dir =
        std::env::temp_dir().join(format!("lily-schema-{}-{name}", std::process::id()));
    std::fs::create_dir(&dir)?;
    let table = (|| {
        let path = dir.join("test.gguf");
        let mut file = std::fs::File::create_new(&path)?;
        file.write_all(&f)?;
        file.set_len(data + offset)?;
        inspect(crate::gguf::Gguf::open(&path)?, &file)
    })();
    std::fs::remove_dir_all(dir)?;
    table
}
