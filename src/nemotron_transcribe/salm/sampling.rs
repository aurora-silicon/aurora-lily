//! NeMo's greedy pick and llama.cpp's full-vocabulary temperature draw.
//! The graph supplies the greedy winner for speech GGUFs. We only need
//! this fallback for a banned winner, a checkpoint without the BF16 flag,
//! or a temperature draw (the in-graph sampler truncates to a top-k).

use std::{fs::File, io::Read};

use anyhow::{Result, ensure};

use super::{SpeechOptions, policy};

pub(super) struct Sampler {
    temperature: f32,
    rng: Option<Mt19937>,
}

impl Sampler {
    pub(super) fn new(options: &SpeechOptions) -> Result<Self> {
        let temperature = options.temperature;
        let rng = if policy::is_greedy(temperature) {
            None
        } else {
            let seed = if let Some(seed) = options.seed {
                policy::fold_seed(seed)
            } else {
                let mut bytes = [0; 4];
                File::open("/dev/urandom")?.read_exact(&mut bytes)?;
                u32::from_ne_bytes(bytes)
            };
            Some(Mt19937::new(seed))
        };
        Ok(Self { temperature, rng })
    }

    pub(super) fn pick(
        &mut self,
        logits: &mut [f32],
        banned: &[usize],
    ) -> Result<usize> {
        for &i in banned {
            logits[i] = f32::NEG_INFINITY;
        }
        let Some(rng) = &mut self.rng else {
            let id = policy::greedy_pick(logits);
            ensure!(
                logits.get(id).is_some_and(|x| x.is_finite()),
                "no valid SALM logits"
            );
            return Ok(id);
        };

        // llama_sampler_dist_apply accumulates expf weights in double
        // precision, in vocabulary order (no top-k, top-p or sorting).
        let mut max = f32::NEG_INFINITY;
        for x in logits.iter_mut() {
            *x /= self.temperature;
            max = max.max(*x);
        }
        ensure!(max.is_finite(), "no valid SALM logits");
        let mut sum = 0.0;
        for x in logits.iter_mut() {
            *x = (*x - max).exp();
            sum += f64::from(*x);
        }
        ensure!(sum.is_finite(), "invalid SALM distribution");
        let target = rng.uniform() * sum;
        let mut cumulative = 0.0;
        for (i, &weight) in logits.iter().enumerate() {
            cumulative += f64::from(weight);
            if cumulative >= target && weight > 0.0 {
                return Ok(i);
            }
        }
        anyhow::bail!("invalid SALM draw")
    }
}

// std::mt19937 and libstdc++ uniform_real_distribution<double>. Preserve
// the order of the two words: the first draw supplies the low bits.
struct Mt19937 {
    state: [u32; 624],
    index: usize,
}

impl Mt19937 {
    fn new(seed: u32) -> Self {
        let mut state = [seed; 624];
        for i in 1..624 {
            let x = state[i - 1];
            state[i] = (x ^ (x >> 30)).wrapping_mul(1812433253).wrapping_add(i as u32);
        }
        Self { state, index: 624 }
    }

    fn next(&mut self) -> u32 {
        if self.index == 624 {
            for i in 0..624 {
                let x = (self.state[i] & 0x80000000)
                    | (self.state[(i + 1) % 624] & 0x7fffffff);
                self.state[i] = self.state[(i + 397) % 624]
                    ^ (x >> 1)
                    ^ if x & 1 == 0 { 0 } else { 0x9908b0df };
            }
            self.index = 0;
        }
        let mut x = self.state[self.index];
        self.index += 1;
        x ^= x >> 11;
        x ^= (x << 7) & 0x9d2c5680;
        x ^= (x << 15) & 0xefc60000;
        x ^ (x >> 18)
    }

    fn uniform(&mut self) -> f64 {
        let lo = u64::from(self.next());
        let hi = u64::from(self.next());
        (((hi << 32) | lo) as f64 / 18446744073709551616.0).min(1.0_f64.next_down())
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/nemotron_transcribe/salm_sampling.rs"]
mod tests;
