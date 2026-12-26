//! Optional, bounded start-up probes for Vulkan. Only raw timings are cached.
//! Apply the same decision checks to a cache hit as to a fresh measurement.
//! No request, prompt or token is ever used to populate these files.

use super::{
    DecodeStateApi, LanguageModel, LoadOptions, ScratchApi, calibration::VerifyCost,
    checkpoint,
};
use crate::{
    ane_ffn::calibration::{
        AneChannelCacheKey, ChannelCalibrationSamples, SplitPolicy, fit_measured,
        gpu_split_policy_from_env, policy_allows_calibration,
    },
    kernels::{sample::SamplingParams, tuning::Profile},
    metal::MetalContext,
};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::{
    env, fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

static SUPPRESS_ANE_CHANNEL_CALIBRATION: AtomicBool = AtomicBool::new(false);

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
        SUPPRESS_ANE_CHANNEL_CALIBRATION.store(opts.lora.is_some(), Ordering::Release);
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
        if !crate::gguf::is_gguf(path) {
            return Ok(());
        }
        if !ctx.g16() && env::var_os("LILY_GEMV_PROFILE").is_none() {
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
        }
        self.ane_ffn_channel_split(ctx, path);
        Ok(())
    }

    /// Loads or measures raw two-point ANE channel-split timings for eligible
    /// dense Qwen3.5 GGUF checkpoints BEFORE `M::load` compiles every layer's
    /// ANE programs. Never fails model loading on probe glitches.
    fn ane_ffn_channel_split(&self, ctx: &MetalContext, path: &Path) {
        crate::ane_ffn::calibration::clear_staged_channel_calibration();
        if ctx.matrix_units()
            || SUPPRESS_ANE_CHANNEL_CALIBRATION.load(Ordering::Acquire)
        {
            return;
        }
        let policy = match gpu_split_policy_from_env() {
            Ok(p) => p,
            Err(_) => return,
        };
        if !policy_allows_calibration(policy) {
            return;
        }
        let Ok(gguf) = crate::gguf::Gguf::open(path) else {
            return;
        };
        let Ok(qcfg) = crate::qwen36::config::Config::from_gguf(&gguf) else {
            return;
        };
        if qcfg.is_moe() || qcfg.ff_dense == 0 {
            return;
        }
        let plan = match crate::ane_ffn::plan_dense_ffn(ctx, &gguf, &qcfg) {
            Ok(Some(p)) => p,
            Ok(None) | Err(_) => return,
        };
        if !plan.can_calibrate_channel_split(qcfg.ff_dense) {
            return;
        }
        let Some((samples, from_cache)) =
            self.ane_channel_samples(&plan.cache_key, || {
                crate::ane_ffn::probe_dense_ffn_channel_calibration(
                    ctx, &gguf, &qcfg, &plan,
                )
            })
        else {
            crate::ane_ffn::calibration::mark_channel_calibration_attempted(
                plan.cache_key,
            );
            return;
        };
        if !from_cache && let Ok(fit) = fit_measured(&samples) {
            let (i_ane, _) = crate::ane_ffn::calibration::choose_measured_channels(
                qcfg.ff_dense,
                SplitPolicy::Auto,
                plan.split_unit,
                plan.default_ane_share,
                Some(&fit),
            );
            let refine_summary: Vec<String> = samples
                .refine
                .iter()
                .filter_map(|pt| {
                    let g = crate::ane_ffn::calibration::sample_median_ms(&pt.gpu_ns)
                        .ok()?;
                    let a = crate::ane_ffn::calibration::sample_median_ms(&pt.ane_ns)
                        .ok()?;
                    let s = crate::ane_ffn::calibration::sample_median_ms(&pt.split_ns)
                        .ok()?;
                    Some(format!(
                        "{}/{}[gpu={g:.2}ms ane={a:.2}ms split={s:.2}ms]",
                        pt.ane_units, samples.units
                    ))
                })
                .collect();
            eprintln!(
                "calibration: ANE channel split layer {} ({}x{}, chunk_m={}): \
                 gpu_alone={:.2}ms, low({:.2})=[gpu={:.2}ms ane={:.2}ms split={:.2}ms], \
                 high({:.2})=[gpu={:.2}ms ane={:.2}ms split={:.2}ms], refine=[{}], u={:.3} -> \
                 ANE={i_ane}/{} ({:.1}%, default {:.1}%)",
                plan.rep_layer,
                qcfg.hidden,
                qcfg.ff_dense,
                plan.chunk_m,
                fit.gpu_alone_ms,
                fit.low_share,
                fit.low_gpu_ms,
                fit.low_ane_ms,
                fit.low_split_ms,
                fit.high_share,
                fit.high_gpu_ms,
                fit.high_ane_ms,
                fit.high_split_ms,
                refine_summary.join(", "),
                fit.model.u,
                qcfg.ff_dense,
                100.0 * (i_ane as f64) / (qcfg.ff_dense as f64),
                100.0 * plan.default_ane_share,
            );
        }
        crate::ane_ffn::calibration::stage_channel_calibration(samples);
    }

    fn ane_channel_samples(
        &self,
        key: &AneChannelCacheKey,
        measure: impl FnOnce() -> Result<ChannelCalibrationSamples>,
    ) -> Option<(ChannelCalibrationSamples, bool)> {
        let file = format!("{}.json", key.cache_filename_stem());
        if let Some(bytes) = self.read(&file)
            && let Ok(cached) =
                serde_json::from_slice::<ChannelCalibrationSamples>(&bytes)
            && cached.key == *key
            && fit_measured(&cached).is_ok()
        {
            eprintln!("calibration: loaded {file}");
            return Some((cached, true));
        }
        let samples = match measure() {
            Ok(s) => s,
            Err(e) => {
                eprintln!(
                    "calibration: ANE channel probe failed ({e:#}); using default split"
                );
                return None;
            }
        };
        if samples.key != *key {
            eprintln!(
                "calibration: ANE channel probe key mismatch; using default split"
            );
            return None;
        }
        if let Err(e) = fit_measured(&samples) {
            eprintln!(
                "calibration: ANE channel probe inconclusive ({e:#}); using default split"
            );
            return None;
        }
        self.save(&file, &samples);
        Some((samples, false))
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
        let width = m.max_drafts().min(7);
        if width >= 2
            && crate::dflash2::draft_gate_env()
            && m.max_position_embeddings() >= 128
            && let Some(head) = m.calibration_head()
        {
            let hybrid = head
                .hybrid_path
                .as_deref()
                .map(checkpoint::file_generation)
                .transpose()?;
            let key = checkpoint::tag("verify", &self.key, (width, hybrid));
            let pairs = self.paired(&key, || verify(ctx, m, width))?;
            if let Some(cost) = pairs.cost(width) {
                // The verifier slope cannot predict lost acceptances or the
                // fixed cost of running the assistant. Compare complete turns.
                let replay = format!("replay-{}-{:08x}", key, cost.marginal.to_bits());
                let measured =
                    self.paired(&replay, || replay_gate(ctx, m, width, cost))?;
                let winner = measured.faster() == Some(1);
                if let Some(head) = m.calibration_head() {
                    head.verify_cost = winner.then_some(cost);
                }
                eprintln!(
                    "calibration: DFlash2 marginal cost {:.3}, using {} gate",
                    cost.marginal,
                    if winner { "measured" } else { "default" }
                );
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

impl Drop for Cache {
    fn drop(&mut self) {
        SUPPRESS_ANE_CHANNEL_CALIBRATION.store(false, Ordering::Release);
        crate::ane_ffn::calibration::clear_staged_channel_calibration();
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
    let draft_pool = [6, 7, 8, 9, 10, 11, 12];
    let wide = width.min(draft_pool.len());
    // Pre-warm both verify shapes once before Pairs::measure so cold pipeline
    // builds and GPU clock ramp do not poison the first recorded sample.
    for w in [1usize, wide] {
        state.reset()?;
        s.begin_request();
        m.prefill(ctx, &mut state, &mut s, &[1, 2, 3, 4], None)?;
        let (_, pending) =
            m.verify(ctx, &mut state, &mut s, 5, &draft_pool[..w], &params, 1, 0)?;
        m.finish_speculation(ctx, &mut state, &mut s, 0, false, pending)?;
    }
    Pairs::measure(|side| {
        state.reset()?;
        s.begin_request();
        m.prefill(ctx, &mut state, &mut s, &[1, 2, 3, 4], None)?;
        let drafts = &draft_pool[..if side == 0 { 1 } else { wide }];
        let start = Instant::now();
        let (_, pending) =
            m.verify(ctx, &mut state, &mut s, 5, drafts, &params, 1, 0)?;
        m.finish_speculation(ctx, &mut state, &mut s, 0, false, pending)?;
        Ok(start.elapsed().as_nanos() as u64)
    })
}

/// Match the benchmark's synthetic prompt, then alternate two contexts.
/// The prefix starts from a fresh state on both sides, outside the timer.
/// Compare every emitted ID, including warmup, without persisting any of them.
fn replay_gate<M: LanguageModel>(
    ctx: &MetalContext,
    m: &mut M,
    width: usize,
    cost: VerifyCost,
) -> Result<Pairs> {
    let params = SamplingParams::greedy();
    let vocab = u32::try_from(m.vocab_size())?;
    let mut s = m.new_scratch_with_capacity(ctx, 128)?;
    let mut draws = vec![];
    let mut identical = true;
    let mut run = 0usize;
    let times = Pairs::measure(|side| {
        let head = m
            .calibration_head()
            .ok_or_else(|| anyhow::anyhow!("missing calibration head"))?;
        head.verify_cost = (side == 1).then_some(cost);
        let mut state = m.new_state(ctx, 128)?;
        s.begin_request();
        let offset = ((run / 2) % 2) as u32 * 64;
        let prompt: Vec<u32> = (offset..offset + 64)
            .map(|i| i.wrapping_mul(2_654_435_761) % vocab)
            .collect();
        m.prefill(
            ctx,
            &mut state,
            &mut s,
            &prompt,
            Some(super::Draw { params: &params, step: 0 }),
        )?;
        let mut tokens = s.next_token().view(0, &[1])?.to_u32()?;
        let start = Instant::now();
        crate::generate::speculate_with_prompt(
            ctx,
            m,
            &mut state,
            &mut s,
            &params,
            width,
            21,
            &mut tokens,
            &prompt,
            &|_| false,
            &mut |_| Ok(true),
        )?;
        let elapsed = start.elapsed().as_nanos() as u64;
        if run.is_multiple_of(2) {
            draws = tokens;
        } else {
            identical &= tokens == draws;
        }
        run += 1;
        Ok(elapsed)
    })?;
    if !identical {
        eprintln!("calibration: different greedy draws, discarding DFlash2 timings");
        return Ok(Pairs([[0; 6]; 2]));
    }
    Ok(times)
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
