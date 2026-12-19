//! Offline and startup Vulkan calibration for single-activation Q5_K GEMV.
//! Profiles are performance hints. Kernel eligibility is always checked at
//! dispatch, and no file is read or kernel timed on the decode path.

use crate::gguf::GgmlType;
use crate::metal::MetalContext;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub(crate) struct Profile {
    pub fingerprint: String,
    pub samples: Vec<Sample>,
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub(crate) struct Sample {
    pub dtype: String,
    pub rows: usize,
    pub cols: usize,
    pub single_ns: [u64; 8],
    pub paired_ns: [u64; 8],
}

impl Sample {
    /// Time both existing routes with identical rows. Drop a shape on
    /// the first non-finite or bitwise-different output, even during warmup.
    pub(crate) fn measure(
        ctx: &mut MetalContext,
        w: &super::glm53::QWeight,
        mut input: impl FnMut() -> Vec<f32>,
    ) -> Result<Option<Self>> {
        use crate::tensor::{DType, Tensor};
        let (rows, cols, ty) = (w.rows, w.cols, w.ty);
        let saved = ctx.gemv_profile.take();
        let result = (|| {
            let out = [
                Tensor::zeros(ctx, &[rows], DType::F32)?,
                Tensor::zeros(ctx, &[rows], DType::F32)?,
            ];
            let mut times = [[0; 8]; 2];
            let mut equal = true;
            for pair in 0..=8 {
                let x = Tensor::from_f32(ctx, &input(), &[cols])?;
                for i in [pair % 2, 1 - pair % 2] {
                    ctx.gemv_profile = Some(Choices::forced(ty, rows, cols, i + 1));
                    let pass = ctx.begin()?;
                    for _ in 0..16 {
                        super::glm53::gemv(ctx, &pass, w, &x, &out[i], 1)?;
                    }
                    let t = std::time::Instant::now();
                    pass.commit_wait()?;
                    if pair > 0 {
                        times[i][pair - 1] = t.elapsed().as_nanos() as u64 / 16;
                    }
                }
                equal = out[0]
                    .to_f32()?
                    .iter()
                    .zip(out[1].to_f32()?)
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits());
                if !equal {
                    eprintln!("skipping {ty:?} {rows} x {cols}, outputs differ");
                    break;
                }
            }

            Ok(equal.then(|| Self {
                dtype: ty.name().into(),
                rows,
                cols,
                single_ns: times[0],
                paired_ns: times[1],
            }))
        })();
        ctx.gemv_profile = saved;
        result
    }

    /// Demand a repeatable advantage above the normal noise band. Retain
    /// the existing heuristic on a tie, even on the calibration machine.
    fn winner(&self) -> Option<usize> {
        let mut a = self.single_ns;
        let mut b = self.paired_ns;
        let wins = a.iter().zip(&b).filter(|(x, y)| x < y).count();
        let losses = a.iter().zip(&b).filter(|(x, y)| x > y).count();
        a.sort_unstable();
        b.sort_unstable();
        let median = |x: [u64; 8]| u128::from(x[3]) + u128::from(x[4]);
        if wins >= 6 && median(a) * 105 < median(b) * 100 {
            Some(1)
        } else if losses >= 6 && median(b) * 105 < median(a) * 100 {
            Some(2)
        } else {
            None
        }
    }
}

#[derive(Default)]
pub(crate) struct Choices(std::collections::HashMap<(u32, usize, usize), usize>);

impl Choices {
    pub(crate) fn choice(
        &self,
        ty: GgmlType,
        rows: usize,
        cols: usize,
    ) -> Option<usize> {
        self.0.get(&(ty as u32, rows, cols)).copied()
    }

    pub(crate) fn forced(
        ty: GgmlType,
        rows: usize,
        cols: usize,
        choice: usize,
    ) -> Self {
        Self([((ty as u32, rows, cols), choice)].into())
    }
}

impl Profile {
    /// Try one real weight per eligible shape. Keep the startup budget
    /// bounded even when a checkpoint has many layers or a huge LM head.
    pub(crate) fn measure_gguf(
        ctx: &mut MetalContext,
        path: &std::path::Path,
    ) -> Result<Self> {
        let g = crate::gguf::Gguf::open(path)?;
        let mut seen = std::collections::HashSet::new();
        let mut samples = vec![];
        for t in &g.tensors {
            let (rows, cols) = (t.rows(), t.row_len());
            if t.ty != GgmlType::Q5K
                || t.dims.len() != 2
                || t.bytes > 64 << 20
                || !rows.is_multiple_of(2)
                || cols < 1024
                || !cols.is_multiple_of(256)
                || !seen.insert((rows, cols))
            {
                continue;
            }
            let raw = g.read_bytes(t.offset, t.bytes as usize)?;
            let w = super::glm53::QWeight::from_bytes(ctx, &raw, t.ty, cols, rows)?;
            drop(raw);
            let mut seed = 197u32;
            if let Some(sample) = Sample::measure(ctx, &w, || {
                (0..cols)
                    .map(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        seed as f32 / (1u32 << 31) as f32 - 1.
                    })
                    .collect()
            })? {
                samples.push(sample);
            }
            if seen.len() >= 8 {
                break;
            }
        }
        Ok(Self { fingerprint: ctx.gemv_fingerprint(), samples })
    }

    pub(crate) fn parse(bytes: &[u8], fingerprint: &str) -> Result<Self> {
        let profile: Self = serde_json::from_slice(bytes)?;
        ensure!(profile.fingerprint == fingerprint, "different GPU, driver or kernels");
        let mut seen = std::collections::HashSet::new();
        for s in &profile.samples {
            ensure!(
                s.dtype == "Q5_K"
                    && s.rows > 0
                    && s.rows.is_multiple_of(2)
                    && s.cols >= 1024
                    && s.cols.is_multiple_of(256)
                    && !s.single_ns.contains(&0)
                    && !s.paired_ns.contains(&0)
                    && seen.insert((&s.dtype, s.rows, s.cols)),
                "invalid or duplicate GEMV sample"
            );
        }
        Ok(profile)
    }

    pub(crate) fn load(ctx: &MetalContext) -> Option<Choices> {
        let path = std::env::var_os("LILY_GEMV_PROFILE")?;
        // The fingerprint covers only the built-in shaders.
        if std::env::var_os("LILY_VK_SHADER_DIR").is_some() {
            eprintln!("ignoring GEMV profile {path:?} with external Vulkan shaders");
            return None;
        }
        let read = || -> Result<Self> {
            let bytes = std::fs::read(&path)?;
            Self::parse(&bytes, &ctx.gemv_fingerprint())
        };
        match read() {
            Ok(p) => Some(p.choices()),
            Err(e) => {
                eprintln!("ignoring GEMV profile {path:?}: {e:#}");
                None
            }
        }
    }

    pub(crate) fn choices(&self) -> Choices {
        Choices(
            self.samples
                .iter()
                .filter_map(|s| {
                    Some(((GgmlType::Q5K as u32, s.rows, s.cols), s.winner()?))
                })
                .collect(),
        )
    }
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/tuning.rs"]
mod tests;
