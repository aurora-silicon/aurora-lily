//! Optional, bounded start-up probes for Vulkan. Only raw timings are cached.
//! Apply the same decision checks to a cache hit as to a fresh measurement.
//! No request, prompt or token is ever used to populate these files.

use super::{
    DecodeStateApi, LanguageModel, LoadOptions, ScratchApi, calibration::VerifyCost,
    checkpoint,
};
use crate::{
    kernels::{sample::SamplingParams, tuning::Profile},
    metal::MetalContext,
};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::{
    env, fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    time::Instant,
};

pub(super) struct Cache {
    dir: PathBuf,
    key: String,
}

impl Cache {
    pub fn open(ctx: &MetalContext, path: &Path, opts: &LoadOptions) -> Option<Self> {
        let dir = env::var_os("LILY_CALIBRATION_DIR").filter(|p| !p.is_empty())?;
        if ctx.profiling()
            || opts.memory_limit.is_some()
            || ["LILY_VK_SHADER_DIR", "LILY_VK_TRACE", "LILY_ABLATE", "LILY_PROFILE"]
                .iter()
                .any(|k| env::var_os(k).is_some())
        {
            return None;
        }
        let mut flags: Vec<_> = env::vars_os()
            .filter(|(k, _)| {
                k.as_encoded_bytes().starts_with(b"LILY_")
                    && k != "LILY_CALIBRATION_DIR"
            })
            .collect();
        flags.sort_unstable();
        let mut files = Vec::new();
        let assistant = opts
            .dflash2
            .clone()
            .or_else(|| env::var_os("LILY_DFLASH2").map(PathBuf::from));
        for root in [Some(path), assistant.as_deref()].into_iter().flatten() {
            files.push(checkpoint::file_generation(root).ok()?);
            if root.is_dir() {
                let mut weights = Vec::new();
                for entry in fs::read_dir(root).ok()? {
                    let p = entry.ok()?.path();
                    if matches!(
                        p.extension().and_then(|e| e.to_str()),
                        Some("json" | "safetensors" | "gguf")
                    ) {
                        weights
                            .push((p.clone(), checkpoint::file_generation(&p).ok()?));
                    }
                }
                weights.sort_unstable();
                files.push(format!("{weights:?}"));
            }
        }
        let key = checkpoint::tag(
            "startup",
            &ctx.calibration_fingerprint(),
            (files, opts, flags),
        );
        Some(Self { dir: dir.into(), key })
    }

    fn read(&self, key: &str) -> Option<Vec<u8>> {
        let mut bytes = Vec::new();
        let file = fs::File::open(self.dir.join(key)).ok()?;
        if !file.metadata().ok()?.is_file() {
            return None;
        }
        file.take(1 << 20).read_to_end(&mut bytes).ok()?;
        Some(bytes)
    }

    fn save(&self, key: &str, data: &impl Serialize) {
        let write = || -> Result<()> {
            fs::create_dir_all(&self.dir)?;
            let tmp = self.dir.join(format!(".{key}.{}", std::process::id()));
            let mut f = fs::File::create_new(&tmp)?;
            let result = (|| -> Result<()> {
                f.write_all(&serde_json::to_vec(data)?)?;
                fs::rename(&tmp, self.dir.join(key))?;
                Ok(())
            })();
            if result.is_err() {
                let _ = fs::remove_file(tmp);
            }
            result
        };
        if let Err(e) = write() {
            eprintln!("calibration: could not save {key}: {e:#}");
        }
    }

    pub fn kernels(&self, ctx: &mut MetalContext, path: &Path) -> Result<()> {
        if ctx.g16()
            || !crate::gguf::is_gguf(path)
            || env::var_os("LILY_GEMV_PROFILE").is_some()
        {
            return Ok(());
        }
        let key = format!("{}-gemv.json", self.key);
        let fingerprint = ctx.gemv_fingerprint();
        let p = if let Some(p) =
            self.read(&key).and_then(|b| Profile::parse(&b, &fingerprint).ok())
        {
            eprintln!("calibration: loaded {key}");
            p
        } else {
            let p = Profile::measure_gguf(ctx, path)?;
            eprintln!("calibration: {} matching GEMV shapes", p.samples.len());
            self.save(&key, &p);
            p
        };
        if !p.samples.is_empty() {
            ctx.gemv_profile = Some(p.choices());
        }
        Ok(())
    }

    fn paired(
        &self,
        name: &str,
        measure: impl FnOnce() -> Result<Pairs>,
    ) -> Result<Pairs> {
        let key = format!("{}-{name}.json", self.key);
        if let Some(p) =
            self.read(&key).and_then(|b| serde_json::from_slice::<Pairs>(&b).ok())
            && p.valid()
        {
            eprintln!("calibration: loaded {key}");
            return Ok(p);
        }
        let p = measure()?;
        eprintln!("calibration: {name} in ns {p:?}");
        if p.valid() {
            self.save(&key, &p);
        }
        Ok(p)
    }

    pub fn model<M: LanguageModel>(&self, ctx: &MetalContext, m: &mut M) -> Result<()> {
        // Streamed expert usage can persist on drop. Synthetic requests
        // must never contribute to real-world placement decisions.
        if m.uses_single_session_expert_plan() || m.expert_cache_slots().is_some() {
            return Ok(());
        }
        let width = m.max_drafts().min(5);
        if width >= 2
            && crate::dflash2::draft_gate_env()
            && m.max_position_embeddings() >= 32
            && let Some(head) = m.calibration_head()
        {
            let hybrid = head
                .hybrid_path
                .as_deref()
                .map(checkpoint::file_generation)
                .transpose()?;
            let key = checkpoint::tag("verify", &self.key, (width, hybrid));
            let pairs = self.paired(&key, || verify(ctx, m, width))?;
            if let Some(cost) = pairs.cost(width)
                && let Some(head) = m.calibration_head()
            {
                eprintln!(
                    "calibration: DFlash2 marginal cost {:.3} relative to one draft",
                    cost.marginal
                );
                head.verify_cost = Some(cost);
            }
        }
        if let Some((min, rows, driver)) = m.ane_window()
            && env::var_os("LILY_ANE_PREFILL_MIN_ROWS").is_none()
            && rows <= m.max_position_embeddings()
        {
            let tag =
                checkpoint::tag("ane", &self.key, (driver, m.persistence_format()));
            let selected = ane_cutoff(min, rows, |n| {
                Ok(self.paired(&format!("{tag}-{n}"), || prefill(ctx, m, n))?.faster())
            })?;
            m.set_ane_min_rows(min);
            m.finish_ane_calibration(selected);
            eprintln!("calibration: ANE minimum {selected} rows (default {min})");
        }
        Ok(())
    }
}

/// Probe the existing boundary first. Move down only to a measured win,
/// up only after a measured loss. Ties at the current boundary keep it.
fn ane_cutoff(
    min: usize,
    rows: usize,
    mut winner: impl FnMut(usize) -> Result<Option<usize>>,
) -> Result<usize> {
    Ok(match winner(min)? {
        Some(1) if min / 2 >= 32 && winner(min / 2)? == Some(1) => min / 2,
        Some(0) if min == rows || winner(rows)? == Some(0) => rows + 1,
        Some(0) => rows,
        _ => min,
    })
}

#[derive(Debug, Serialize, Deserialize)]
struct Pairs([[u64; 6]; 2]);

impl Pairs {
    /// Warm each graph, then balance ordering to reduce clock bias.
    fn measure(mut run: impl FnMut(usize) -> Result<u64>) -> Result<Self> {
        let mut ns = [[0; 6]; 2];
        for i in 0..=6 {
            for side in [i % 2, 1 - i % 2] {
                let t = run(side)?;
                if i != 0 {
                    ns[side][i - 1] = t;
                }
            }
        }
        Ok(Self(ns))
    }

    fn valid(&self) -> bool {
        self.0.iter().flatten().all(|&t| (1..60_000_000_000).contains(&t))
    }

    fn ratios(&self) -> Option<[f64; 6]> {
        if !self.valid() {
            return None;
        }
        let mut ratios =
            std::array::from_fn(|i| self.0[1][i] as f64 / self.0[0][i] as f64);
        ratios.sort_unstable_by(f64::total_cmp);
        Some(ratios)
    }

    fn faster(&self) -> Option<usize> {
        let r = self.ratios()?;
        let mid = (r[2] + r[3]) / 2.;
        if r[4] < 1. && mid < 0.95 {
            Some(1)
        } else if r[1] > 1. && mid > 1.05 {
            Some(0)
        } else {
            None
        }
    }

    /// The confidence gate always keeps at least one draft. Normalizing
    /// by that step cancels the unknown fixed cost in every candidate score.
    fn cost(&self, width: usize) -> Option<VerifyCost> {
        let r = self.ratios()?;
        let mid = (r[2] + r[3]) / 2.;
        if width < 2 || r[4] > r[1] * 1.15 || !(0.95..=width as f64).contains(&mid) {
            return None;
        }
        Some(VerifyCost {
            first: 1.,
            marginal: ((mid - 1.).max(0.) / (width - 1) as f64) as f32,
        })
    }
}

fn verify<M: LanguageModel>(ctx: &MetalContext, m: &M, width: usize) -> Result<Pairs> {
    let mut state = m.new_state(ctx, 32)?;
    let mut s = m.new_scratch_with_capacity(ctx, 32)?;
    let params = SamplingParams::greedy();
    Pairs::measure(|side| {
        state.reset()?;
        s.begin_request();
        m.prefill(ctx, &mut state, &mut s, &[1, 2, 3, 4], None)?;
        let drafts = &[6, 7, 8, 9, 10][..if side == 0 { 1 } else { width }];
        let start = Instant::now();
        let (_, pending) =
            m.verify(ctx, &mut state, &mut s, 5, drafts, &params, 1, 0)?;
        m.finish_speculation(ctx, &mut state, &mut s, 0, false, pending)?;
        Ok(start.elapsed().as_nanos() as u64)
    })
}

fn prefill<M: LanguageModel>(
    ctx: &MetalContext,
    m: &mut M,
    rows: usize,
) -> Result<Pairs> {
    let mut state = m.new_state(ctx, rows)?;
    let mut s = m.new_scratch_with_capacity(ctx, rows)?;
    let tokens: Vec<_> = (0..rows).map(|i| 1 + (i % 251) as u32).collect();
    Pairs::measure(|side| {
        state.reset()?;
        s.begin_request();
        m.set_ane_min_rows(if side == 0 { rows + 1 } else { rows });
        let start = Instant::now();
        m.prefill(ctx, &mut state, &mut s, &tokens, None)?;
        Ok(start.elapsed().as_nanos() as u64)
    })
}

#[cfg(test)]
#[path = "../../tests/unit/engine/tune.rs"]
mod tests;
