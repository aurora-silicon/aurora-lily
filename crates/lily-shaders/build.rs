//! Compiles the Vulkan kernels (`src/kernels/vulkan/*.comp` and
//! `tests/vulkan/*.comp`, GLSL) to SPIR-V with `glslc` and writes
//! `$OUT_DIR/vulkan_kernels.rs`, exporting `pub static KERNELS`.
//!
//! Each kernel's SPIR-V is cached by a SHA-256 of the `glslc` version, flags,
//! kernel define, `.comp` bytes and its transitive `#include` graph. When
//! `LILY_SHADER_CACHE_DIR` is set and writable (for example `/cache/glslc-spv`
//! on the build farm), worktrees share the cache via atomic temp-file renames;
//! otherwise it lives under `$OUT_DIR/vulkan-cache`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Shader extensions lily runs without: a kernel file that requires one is
/// built only where `glslc` has it.
const OPTIONAL_EXTENSIONS: &[&str] = &["GL_NV_cooperative_matrix2"];

const GLSLC_FLAGS: &[&str] =
    &["--target-env=vulkan1.3", "-O", "-fshader-stage=compute"];

fn main() {
    let manifest_dir =
        PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("manifest dir"));
    let root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("crates/lily-shaders sits two levels below repo root")
        .to_path_buf();
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("out dir"));
    vulkan_kernels(&root, &out);
}

fn vulkan_kernels(root: &Path, out: &Path) {
    println!("cargo:rerun-if-env-changed=GLSLC");
    let dir = root.join("src").join("kernels").join("vulkan");
    println!("cargo:rerun-if-changed={}", dir.display());
    // The tests' own kernels live in `tests/vulkan/*.comp`, built the same way
    // and with the same includes.
    let tests = root.join("tests").join("vulkan");
    let mut sources: Vec<PathBuf> = Vec::new();
    for from in [&dir, &tests] {
        if !from.is_dir() {
            continue;
        }
        println!("cargo:rerun-if-changed={}", from.display());
        sources.extend(
            std::fs::read_dir(from)
                .unwrap_or_else(|e| panic!("listing {}: {e}", from.display()))
                .map(|entry| entry.expect("directory entry").path())
                .filter(|path| path.is_file()),
        );
    }
    sources.sort();

    // Read every shader and header once so hashing and include resolution stay
    // in memory across all kernels.
    let mut files: BTreeMap<PathBuf, Vec<u8>> = BTreeMap::new();
    let mut all_headers: Vec<PathBuf> = Vec::new();
    for path in &sources {
        let ext = path.extension().and_then(|e| e.to_str());
        if matches!(ext, Some("comp" | "glsl")) {
            println!("cargo:rerun-if-changed={}", path.display());
            let bytes = std::fs::read(path)
                .unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
            if ext == Some("glsl") {
                all_headers.push(path.clone());
            }
            files.insert(path.clone(), bytes);
        }
    }

    let mut kernels: Vec<(String, PathBuf, [u8; 32])> = Vec::new();
    let mut seen_names: BTreeMap<String, PathBuf> = BTreeMap::new();
    let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".into());
    let glslc_version = glslc_version_bytes(&glslc);
    let mut file_digests: BTreeMap<PathBuf, [u8; 32]> = BTreeMap::new();

    for path in &sources {
        if path.extension().and_then(|e| e.to_str()) != Some("comp") {
            continue;
        }
        let bytes = &files[path];
        let text = std::str::from_utf8(bytes)
            .unwrap_or_else(|e| panic!("{} is not UTF-8: {e}", path.display()));
        let mut names: Vec<&str> = text
            .match_indices("KERNEL_")
            .map(|(at, prefix)| {
                let rest = &text[at + prefix.len()..];
                let end = rest
                    .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                    .unwrap_or(rest.len());
                &rest[..end]
            })
            .filter(|name| !name.is_empty())
            .collect();
        names.sort();
        names.dedup();
        if names.is_empty() {
            continue;
        }
        let file_digest = *file_digests
            .entry(path.clone())
            .or_insert_with(|| hash_source_tree(path, &dir, &files, &all_headers));
        for name in names {
            if let Some(other) = seen_names.insert(name.to_owned(), path.clone()) {
                panic!(
                    "kernel {name} is in {} and {}",
                    other.display(),
                    path.display()
                );
            }
            let key = kernel_cache_key(&glslc_version, &file_digest, name);
            kernels.push((name.to_owned(), path.clone(), key));
        }
    }

    let spirv = out.join("vulkan");
    std::fs::create_dir_all(&spirv).expect("creating the SPIR-V directory");
    let cache_dir = resolve_cache_dir(out);
    let workers = std::thread::available_parallelism().map_or(4, |n| n.get());
    let next = AtomicUsize::new(0);
    let failures = Mutex::new(Vec::new());
    // Kernels of a file that requires an extension lily can run without
    // (OPTIONAL_EXTENSIONS) are left out when glslc cannot compile them;
    // their callers dispatch them only where the device has the extension
    // and the kernel was built.
    let skipped = Mutex::new(Vec::new());
    let pid = std::process::id();

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some((name, path, key)) = kernels.get(i) else { break };
                    let hex = to_hex(key);
                    let out_spv = spirv.join(format!("{name}.spv"));
                    let out_key = spirv.join(format!("{name}.key"));

                    // Already materialized in OUT_DIR with the exact same hash.
                    if out_spv.is_file()
                        && std::fs::read_to_string(&out_key).ok().as_deref()
                            == Some(hex.as_str())
                    {
                        continue;
                    }

                    let cached = cache_dir.join(&hex[..2]).join(format!("{hex}.spv"));
                    if let Ok(bytes) = std::fs::read(&cached) {
                        write_out_spv(&out_spv, &out_key, &bytes, &hex);
                        continue;
                    }

                    let tmp_spv = spirv.join(format!(".tmp-{pid}-{i}.spv"));
                    let result = std::process::Command::new(&glslc)
                        .args(GLSLC_FLAGS)
                        .arg(format!("-DKERNEL_{name}"))
                        .arg("-I")
                        .arg(&dir)
                        .arg(path)
                        .arg("-o")
                        .arg(&tmp_spv)
                        .output();
                    let failure = match result {
                        Ok(output) if output.status.success() => {
                            let bytes = std::fs::read(&tmp_spv).unwrap_or_else(|e| {
                                panic!("reading compiled {}: {e}", tmp_spv.display())
                            });
                            let _ = std::fs::remove_file(&tmp_spv);
                            store_cache_entry(&cache_dir, &cached, &bytes, pid, i);
                            write_out_spv(&out_spv, &out_key, &bytes, &hex);
                            continue;
                        }
                        Ok(output) => {
                            let _ = std::fs::remove_file(&tmp_spv);
                            String::from_utf8_lossy(&output.stderr).into_owned()
                        }
                        Err(e) => {
                            let _ = std::fs::remove_file(&tmp_spv);
                            format!("running {glslc}: {e}")
                        }
                    };
                    if requires_optional_extension(&files[path]) {
                        skipped.lock().expect("skipped").push((name.clone(), failure));
                        continue;
                    }
                    failures.lock().expect("failures").push(format!(
                        "kernel {name} ({}):\n{failure}",
                        path.display()
                    ));
                }
            });
        }
    });

    let failures = failures.into_inner().expect("failures");
    if !failures.is_empty() {
        panic!(
            "{} Vulkan kernels failed to compile:\n{}",
            failures.len(),
            failures.join("\n")
        );
    }
    let skipped = skipped.into_inner().expect("skipped");
    for (name, failure) in &skipped {
        let first = failure.lines().next().unwrap_or("");
        println!(
            "cargo:warning=Vulkan kernel {name} left out (needs an extension glslc lacks): {first}"
        );
    }
    kernels.retain(|(name, _, _)| !skipped.iter().any(|(s, _)| s == name));

    let mut table = String::from(
        "/// Every Vulkan kernel: its name (the Metal kernel function's) and SPIR-V.\n\
         pub static KERNELS: &[(&str, &[u8])] = &[\n",
    );
    for (name, _, _) in &kernels {
        writeln!(
            table,
            "    ({name:?}, include_bytes!({:?})),",
            spirv.join(format!("{name}.spv")).display().to_string()
        )
        .expect("write to a string");
    }
    table.push_str("];\n");
    write_if_changed(&out.join("vulkan_kernels.rs"), table.as_bytes());
}

fn glslc_version_bytes(glslc: &str) -> Vec<u8> {
    let output = std::process::Command::new(glslc)
        .arg("--version")
        .output()
        .unwrap_or_else(|e| panic!("running {glslc} --version: {e}"));
    let mut v = output.stdout;
    v.extend_from_slice(&output.stderr);
    v
}

fn resolve_cache_dir(out: &Path) -> PathBuf {
    if let Some(dir) = std::env::var_os("LILY_SHADER_CACHE_DIR")
        && !dir.is_empty()
    {
        let path = PathBuf::from(dir);
        if std::fs::create_dir_all(&path).is_ok() {
            return path;
        }
    }
    let fallback = out.join("vulkan-cache");
    let _ = std::fs::create_dir_all(&fallback);
    fallback
}

fn store_cache_entry(
    cache_dir: &Path,
    target: &Path,
    bytes: &[u8],
    pid: u32,
    idx: usize,
) {
    let Some(shard) = target.parent() else { return };
    if std::fs::create_dir_all(shard).is_err() {
        return;
    }
    let tmp = shard.join(format!(".tmp-{pid}-{idx}.spv"));
    if std::fs::write(&tmp, bytes).is_ok() {
        if std::fs::rename(&tmp, target).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    } else {
        let _ = std::fs::remove_file(&tmp);
    }
    let _ = cache_dir;
}

fn write_out_spv(out_spv: &Path, out_key: &Path, bytes: &[u8], hex: &str) {
    std::fs::write(out_spv, bytes)
        .unwrap_or_else(|e| panic!("writing {}: {e}", out_spv.display()));
    std::fs::write(out_key, hex)
        .unwrap_or_else(|e| panic!("writing {}: {e}", out_key.display()));
}

fn write_if_changed(path: &Path, bytes: &[u8]) {
    if std::fs::read(path).ok().as_deref() == Some(bytes) {
        return;
    }
    std::fs::write(path, bytes)
        .unwrap_or_else(|e| panic!("writing {}: {e}", path.display()));
}

/// Hashes `entry` and every `#include`d shader header it transitively reaches.
/// Falls back to hashing every `.glsl` header if an include cannot be resolved
/// statically, so a cache hit can never be stale.
fn hash_source_tree(
    entry: &Path,
    include_dir: &Path,
    files: &BTreeMap<PathBuf, Vec<u8>>,
    all_headers: &[PathBuf],
) -> [u8; 32] {
    let mut visited = BTreeSet::new();
    let mut stack = vec![entry.to_path_buf()];
    let mut unresolved = false;

    while let Some(cur) = stack.pop() {
        if !visited.insert(cur.clone()) {
            continue;
        }
        let Some(bytes) = files.get(&cur) else {
            unresolved = true;
            continue;
        };
        let Ok(text) = std::str::from_utf8(bytes) else {
            unresolved = true;
            continue;
        };
        for line in text.lines() {
            let trimmed = line.trim_start();
            let Some(rest) = trimmed.strip_prefix("#include") else {
                continue;
            };
            let rest = rest.trim_start();
            let Some(after_quote) = rest.strip_prefix('"') else {
                unresolved = true;
                continue;
            };
            let Some(end_quote) = after_quote.find('"') else {
                unresolved = true;
                continue;
            };
            let rel = &after_quote[..end_quote];
            let local = cur.parent().map(|p| p.join(rel));
            let global = include_dir.join(rel);
            if let Some(p) = local.filter(|p| files.contains_key(p)) {
                stack.push(p);
            } else if files.contains_key(&global) {
                stack.push(global);
            } else {
                unresolved = true;
            }
        }
    }

    if unresolved {
        for h in all_headers {
            visited.insert(h.clone());
        }
    }

    let mut hasher = Sha256::new();
    for path in visited {
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            hasher.update(name.as_bytes());
        }
        hasher.update(b"\0");
        if let Some(bytes) = files.get(&path) {
            hasher.update(&(bytes.len() as u64).to_le_bytes());
            hasher.update(bytes);
        }
    }
    hasher.finalize()
}

fn kernel_cache_key(
    glslc_version: &[u8],
    file_digest: &[u8; 32],
    name: &str,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"lily-spv-v1\0");
    hasher.update(&(glslc_version.len() as u64).to_le_bytes());
    hasher.update(glslc_version);
    for flag in GLSLC_FLAGS {
        hasher.update(flag.as_bytes());
        hasher.update(b"\0");
    }
    hasher.update(file_digest);
    hasher.update(name.as_bytes());
    hasher.finalize()
}

/// Whether the kernel file requires one of [`OPTIONAL_EXTENSIONS`].
fn requires_optional_extension(bytes: &[u8]) -> bool {
    let text = std::str::from_utf8(bytes).unwrap_or("");
    text.lines().any(|line| {
        let line = line.trim_start();
        line.starts_with("#extension")
            && line.contains(": require")
            && OPTIONAL_EXTENSIONS.iter().any(|ext| line.contains(ext))
    })
}

fn to_hex(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// Minimal FIPS 180-4 SHA-256 so `build.rs` needs no external build dependencies.
struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    const INIT: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c,
        0x1f83d9ab, 0x5be0cd19,
    ];

    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
        0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
        0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
        0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    fn new() -> Self {
        Self { state: Self::INIT, buf: [0; 64], buf_len: 0, total_len: 0 }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len += data.len() as u64;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: [u8; 64] = data[..64].try_into().expect("64-byte block");
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len * 8;
        self.update(&[0x80]);
        if self.buf_len > 56 {
            let pad = [0u8; 64];
            self.update(&pad[..64 - self.buf_len]);
        }
        let pad = [0u8; 56];
        self.update(&pad[..56 - self.buf_len]);
        self.update(&bit_len.to_be_bytes());
        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, chunk) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes(chunk.try_into().expect("4 bytes"));
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7)
                ^ w[i - 15].rotate_right(18)
                ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17)
                ^ w[i - 2].rotate_right(19)
                ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for (&k, &wi) in Self::K.iter().zip(&w) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 =
                h.wrapping_add(s1).wrapping_add(ch).wrapping_add(k).wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        let add = [a, b, c, d, e, f, g, h];
        for (s, v) in self.state.iter_mut().zip(add) {
            *s = s.wrapping_add(v);
        }
    }
}
