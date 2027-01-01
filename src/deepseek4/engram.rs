//! DeepSeek-V4.1 Engram (PLE hashed n-gram embedding table):
//! host-side 4-gram rolling XOR hashing (`engram_hash`, matching llama.cpp
//! `src/models/deepseek41.cpp`) and NVMe-paged GGUF table loading/auto-discovery
//! (`per_layer_token_embd.weight`).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use anyhow::{Context as _, Result, bail, ensure};

use crate::deepseek4::config::EngramConfig;
use crate::engine::ngram::{BackgroundPreload, NgramTable, PagedTable, Preloaded};
use crate::gguf::Gguf;

/// Tensor name of the paged Engram table in companion `--ple` / `*Engram*.gguf` files.
pub const ENGRAM_TABLE: &str = "per_layer_token_embd.weight";

/// Sentinel token-map value for dead/unmapped tokens (blocks all longer n-grams).
const ENGRAM_DEAD: i32 = -1;

/// Resolves the Engram table GGUF path for a DeepSeek-V4.1 model:
/// 1. Explicit `--ngram-checkpoint` / `--ple` or `LILY_NGRAM_TABLE`,
/// 2. The model GGUF itself if it contains `per_layer_token_embd.weight`,
/// 3. A unique sibling `*Engram*.gguf` (case-insensitive) in the model's directory.
pub fn resolve_engram_source(
    model_path: &Path,
    g: &Gguf,
    given: Option<&Path>,
) -> Result<PathBuf> {
    if let Some(p) = given
        .map(Path::to_path_buf)
        .or_else(|| std::env::var_os("LILY_NGRAM_TABLE").map(PathBuf::from))
    {
        return Ok(p);
    }
    if let Some(t) = g.tensor(ENGRAM_TABLE) {
        return Ok(g.shard_path(t.shard).to_path_buf());
    }
    let dir = model_path.parent().unwrap_or(Path::new("."));
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("scanning {} for Engram GGUF", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.extension().is_some_and(|e| e == "gguf")
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.to_ascii_lowercase().contains("engram"))
        })
        .collect();
    found.sort();
    if found.len() == 1 {
        return Ok(found.remove(0));
    }
    bail!(
        "no Engram table found beside {} (found {} *Engram*.gguf files); \
         pass --ple / --ngram-checkpoint or set LILY_NGRAM_TABLE",
        model_path.display(),
        found.len()
    )
}

/// Computes the `tokens.len() * cfg.n_cols()` row IDs for Engram module `e`
/// (`0..cfg.layers.len()`) starting at sequence position `pos0`, given the
/// `n_prev = cfg.ngram_size - 1` tokens immediately preceding `tokens[0]`
/// (`hist`, oldest first; entries at `pos0 < s` are ignored).
///
/// Exact match to llama.cpp `llama_model_deepseek41::engram_hash`:
/// - Each token is mapped via `cfg.token_map` (out-of-range or `-1` -> DEAD).
/// - Once shift `s` is blocked (DEAD or `pos < s`), every longer shift is
///   also replaced by `pad = token_map[pad_token_id]`.
/// - `rolling = toks[0] * mult[0]`; for `o in 1..ngram_size`,
///   `rolling ^= toks[o] * mult[o]` and for `h in 0..heads_per_ngram`,
///   `id = (rolling % primes[col]) + offsets[col]`.
pub fn engram_hash(
    cfg: &EngramConfig,
    module_idx: usize,
    tokens: &[u32],
    pos0: usize,
    hist: &[u32],
    out: &mut Vec<u32>,
) {
    let n_gram = cfg.ngram_size;
    let n_prev = n_gram - 1;
    let n_head = cfg.heads_per_ngram;
    let n_cols = cfg.n_cols();
    debug_assert_eq!(hist.len(), n_prev);

    let mult = &cfg.multipliers[module_idx * n_gram..(module_idx + 1) * n_gram];
    let primes = &cfg.head_vocab_sizes[module_idx * n_cols..(module_idx + 1) * n_cols];
    let offs = &cfg.head_offsets[module_idx * n_cols..(module_idx + 1) * n_cols];
    let pad = cfg.token_map[cfg.pad_token_id as usize] as u64;

    let cid = |tok: u32| -> i32 {
        cfg.token_map.get(tok as usize).copied().unwrap_or(ENGRAM_DEAD)
    };

    out.reserve(tokens.len() * n_cols);
    let mut toks = [0u64; 8];
    debug_assert!(n_gram <= toks.len());

    for (i, &t0) in tokens.iter().enumerate() {
        let pos = pos0 + i;
        let c0 = cid(t0);
        let mut blocked = c0 == ENGRAM_DEAD;
        toks[0] = if blocked { pad } else { c0 as u64 };
        for s in 1..n_gram {
            let c = if pos < s {
                ENGRAM_DEAD
            } else {
                let prev_tok = if i >= s {
                    tokens[i - s]
                } else {
                    // hist[n_prev - 1] is pos0 - 1, hist[n_prev - 2] is pos0 - 2, ...
                    hist[n_prev - (s - i)]
                };
                cid(prev_tok)
            };
            blocked = blocked || c == ENGRAM_DEAD;
            toks[s] = if blocked { pad } else { c as u64 };
        }
        let mut rolling = toks[0].wrapping_mul(mult[0]);
        for o in 1..n_gram {
            rolling ^= toks[o].wrapping_mul(mult[o]);
            for h in 0..n_head {
                let col = (o - 1) * n_head + h;
                let id = (rolling % u64::from(primes[col])) as u32 + offs[col];
                out.push(id);
            }
        }
    }
}

/// Advances the `n_prev`-token rolling history after feeding `tokens`.
pub fn advance_hist(hist: &mut [u32], tokens: &[u32]) {
    let n_prev = hist.len();
    if tokens.is_empty() || n_prev == 0 {
        return;
    }
    if tokens.len() >= n_prev {
        hist.copy_from_slice(&tokens[tokens.len() - n_prev..]);
    } else {
        let k = tokens.len();
        hist.copy_within(k.., 0);
        hist[n_prev - k..].copy_from_slice(tokens);
    }
}

/// NVMe-paged Engram table backed by [`PagedTable::open_gguf`].
pub struct EngramTable {
    table: Arc<PagedTable>,
    ngram: NgramTable,
    head_dim: usize,
    row_bytes: usize,
}

impl EngramTable {
    pub fn open(path: &Path, cfg: &EngramConfig) -> Result<Self> {
        let table = Arc::new(PagedTable::open_gguf(path, ENGRAM_TABLE)?);
        let ty = table.gguf_type().context("Engram table must be GGUF-backed")?;
        crate::kernels::deepseek4::check_engram_type(ty)?;
        ensure!(
            table.width() == cfg.head_dim,
            "{ENGRAM_TABLE} width {} != configured engram head_dim {}",
            table.width(),
            cfg.head_dim
        );
        let needed_rows = cfg.total_table_rows();
        ensure!(
            table.rows() >= needed_rows,
            "{ENGRAM_TABLE} has {} rows, Engram config addresses up to {needed_rows}",
            table.rows()
        );
        let row_bytes = ty.row_bytes(cfg.head_dim)?;
        let ngram = NgramTable::Paged(table.clone());
        Ok(Self { table, ngram, head_dim: cfg.head_dim, row_bytes })
    }

    pub fn ngram_table(&self) -> &NgramTable {
        &self.ngram
    }

    pub fn gguf_type(&self) -> crate::gguf::GgmlType {
        self.table.gguf_type().expect("GGUF-backed EngramTable")
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub fn bytes(&self) -> u64 {
        self.table.bytes()
    }

    pub fn gather_raw(&self, ids: &[u32], out: &mut [u8]) -> Result<()> {
        self.table.gather_raw(ids, out)
    }

    pub fn preload(&self, lock: bool, stop: &AtomicBool) -> Result<Preloaded> {
        self.table.preload(lock, stop)
    }

    pub fn preload_in_background(
        &self,
        lock: bool,
        done: impl FnOnce(Result<Preloaded>, f64) + Send + 'static,
    ) -> Result<BackgroundPreload> {
        self.table.preload_in_background(lock, done)
    }
}
