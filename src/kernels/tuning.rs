//! Offline Vulkan calibration for single-activation Q5_K GEMV.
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

    #[cfg(test)]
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
    fn parse(bytes: &[u8], fingerprint: &str) -> Result<Self> {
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

    fn choices(&self) -> Choices {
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
