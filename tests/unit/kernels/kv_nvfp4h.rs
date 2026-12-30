use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::cpu_ref;
use crate::kernels::attention::{
    KvCache, nvfp4_dequantize_block_f32, nvfp4_quantize_block_bf16, scatter_kv,
};

const D: usize = KVH_D;
const THETA: f32 = 1e7;

// --- The CPU reference -----------------------------------------------------------

/// The orthonormal 256-point Walsh-Hadamard transform.
fn fwht(x: &mut [f32]) {
    assert_eq!(x.len(), D);
    let mut step = 1;
    while step < D {
        for i in (0..D).filter(|i| i & step == 0) {
            let (a, b) = (x[i], x[i + step]);
            x[i] = a + b;
            x[i + step] = a - b;
        }
        step *= 2;
    }
    for v in x {
        *v /= 16.0;
    }
}

/// RoPE of one row at `t`, or its inverse.
fn rotated(row: &[f32], t: usize, inverse: bool) -> Vec<f32> {
    let half = KVH_ROT / 2;
    let mut out = row.to_vec();
    for j in 0..half {
        let angle = t as f32 * THETA.powf(-2.0 * j as f32 / KVH_ROT as f32);
        let (sin, cos) = if inverse { -angle } else { angle }.sin_cos();
        out[j] = row[j] * cos - row[half + j] * sin;
        out[half + j] = row[half + j] * cos + row[j] * sin;
    }
    out
}

/// An nvfp4h cache on the CPU, in the bytes of the GPU one.
#[derive(Clone, PartialEq)]
struct Reference {
    heads: usize,
    cap: usize,
    values: Vec<u8>,
    scales: Vec<u8>,
    side: Vec<u32>,
}

impl Reference {
    fn new(heads: usize, cap: usize, keys: bool) -> Self {
        let mut side = vec![0u32; side_words(heads)];
        side[HEADER_HEADS] = heads as u32;
        if keys {
            side[HEADER_ROT] = KVH_ROT as u32;
            side[HEADER_THETA] = THETA.to_bits();
        }
        Self {
            heads,
            cap,
            values: vec![0; heads * cap * D / 2],
            scales: vec![0; heads * cap * D / 16],
            side,
        }
    }

    /// What the GPU cache holds now.
    fn of(cache: &KvCache) -> Self {
        let (heads, cap) = (cache.values.shape()[0], cache.values.shape()[1]);
        Self {
            heads,
            cap,
            values: cache.values.raw_bytes().to_vec(),
            scales: cache.scales.as_ref().expect("scales").raw_bytes().to_vec(),
            side: cache
                .side
                .as_ref()
                .expect("side")
                .raw_bytes()
                .chunks_exact(4)
                .map(|b| u32::from_ne_bytes(b.try_into().expect("word")))
                .collect(),
        }
    }

    fn raw_start(&self) -> usize {
        self.side[0] as usize
    }

    fn is_raw(&self, t: usize) -> bool {
        t < KVH_SINK || t >= self.raw_start()
    }

    fn mean(&self, head: usize) -> Option<Vec<f32>> {
        let at = HEADER_WORDS + head * D;
        (self.side[HEADER_ROT] != 0)
            .then(|| self.side[at..at + D].iter().map(|&w| f32::from_bits(w)).collect())
    }

    fn raw_word(&self, head: usize, t: usize) -> usize {
        let slot = if t < KVH_SINK { t } else { KVH_SINK + t % KVH_RECENT };
        HEADER_WORDS + self.heads * D + (head * KVH_FREEZE + slot) * D / 2
    }

    fn raw_row(&self, head: usize, t: usize) -> Vec<f32> {
        let at = self.raw_word(head, t);
        self.side[at..at + D / 2]
            .iter()
            .flat_map(|w| [w << 16, w & 0xFFFF_0000].map(f32::from_bits))
            .collect()
    }

    fn quantize(&mut self, head: usize, t: usize, row: &[f32]) {
        let mut x = row.to_vec();
        if let Some(mean) = self.mean(head) {
            for (v, m) in x.iter_mut().zip(rotated(&mean, t, false)) {
                *v -= m;
            }
        }
        fwht(&mut x);
        let slot = head * self.cap + t;
        for (b, block) in x.chunks_exact(16).enumerate() {
            let bits =
                std::array::from_fn(|i| half::bf16::from_f32(block[i]).to_bits());
            let (codes, scale) = nvfp4_quantize_block_bf16(&bits);
            let at = slot * D / 2 + b * 8;
            self.values[at..at + 8].copy_from_slice(&codes);
            self.scales[slot * D / 16 + b] = scale;
        }
    }

    /// One writer dispatch: `rows` are `[M, heads, D]`.
    fn dispatch(&mut self, rows: &[f32], pos: usize) {
        let end = pos + rows.len() / (self.heads * D);
        for (i, row) in rows.chunks_exact(D).enumerate() {
            let (t, head) = (pos + i / self.heads, i % self.heads);
            if t < KVH_SINK || t + KVH_RECENT >= end {
                let at = self.raw_word(head, t);
                for (w, v) in self.side[at..].iter_mut().zip(row.chunks_exact(2)) {
                    *w = (v[0].to_bits() >> 16) | (v[1].to_bits() & 0xFFFF_0000);
                }
            }
            self.quantize(head, t, row);
        }
        let start = self.raw_start().min(pos).max(end.saturating_sub(KVH_RECENT));
        self.side[0] = start as u32;
    }

    fn freeze(&mut self) {
        if self.raw_start() > KVH_SINK {
            return;
        }
        for head in 0..self.heads {
            if self.mean(head).is_some() {
                let mut mean = vec![0.0f32; D];
                for t in KVH_SINK..KVH_FREEZE {
                    let row = rotated(&self.raw_row(head, t), t, true);
                    for (m, v) in mean.iter_mut().zip(row) {
                        *m += v / KVH_RECENT as f32;
                    }
                }
                let at = HEADER_WORDS + head * D;
                for (w, m) in self.side[at..].iter_mut().zip(mean) {
                    *w = m.to_bits();
                }
            }
            for t in KVH_SINK..KVH_FREEZE {
                let row = self.raw_row(head, t);
                self.quantize(head, t, &row);
            }
        }
    }

    fn write(&mut self, rows: &[f32], pos: usize) {
        let row = self.heads * D;
        let m = rows.len() / row;
        let (before, freeze) = write_plan(pos, pos, m);
        self.dispatch(&rows[..before * row], pos);
        if freeze {
            self.freeze();
        }
        if before < m {
            self.dispatch(&rows[before * row..], pos + before);
        }
    }

    /// The stored row in Hadamard space, without the mean.
    fn stored(&self, head: usize, t: usize) -> Vec<f32> {
        let slot = head * self.cap + t;
        let codes = &self.values[slot * D / 2..(slot + 1) * D / 2];
        let scales = &self.scales[slot * D / 16..(slot + 1) * D / 16];
        codes
            .chunks_exact(8)
            .zip(scales)
            .flat_map(|(c, &s)| nvfp4_dequantize_block_f32(c.try_into().expect("8"), s))
            .collect()
    }

    /// The row as the readers see it.
    fn row(&self, head: usize, t: usize) -> Vec<f32> {
        if self.is_raw(t) {
            return self.raw_row(head, t);
        }
        let mut x = self.stored(head, t);
        fwht(&mut x);
        if let Some(mean) = self.mean(head) {
            for (v, m) in x.iter_mut().zip(rotated(&mean, t, false)) {
                *v += m;
            }
        }
        x
    }

    /// A query's product with key `t` as the kernels take it: in Hadamard
    /// space, plus the mean's part from one angle a rotary pair.
    fn score(&self, head: usize, q: &[f32], t: usize) -> f32 {
        if self.is_raw(t) {
            return dot(q, &self.raw_row(head, t));
        }
        let mut hq = q.to_vec();
        fwht(&mut hq);
        let mut s = dot(&hq, &self.stored(head, t));
        if let Some(mean) = self.mean(head) {
            let half = KVH_ROT / 2;
            for j in 0..half {
                let angle = t as f32 * THETA.powf(-2.0 * j as f32 / KVH_ROT as f32);
                let a = q[j] * mean[j] + q[half + j] * mean[half + j];
                let b = q[half + j] * mean[j] - q[j] * mean[half + j];
                s += a * angle.cos() + b * angle.sin();
            }
            s += dot(&q[KVH_ROT..], &mean[KVH_ROT..]);
        }
        s
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Attention of one query over `tokens` of a K/V pair.
fn attend(
    k: &Reference,
    v: &Reference,
    head: usize,
    q: &[f32],
    tokens: &[usize],
    scale: f32,
) -> Vec<f32> {
    let logits: Vec<f32> =
        tokens.iter().map(|&t| k.score(head, q, t) * scale).collect();
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let total: f32 = logits.iter().map(|l| (l - max).exp()).sum();
    let mut out = vec![0.0f32; D];
    for (l, &t) in logits.iter().zip(tokens) {
        let w = (l - max).exp() / total;
        for (o, x) in out.iter_mut().zip(v.row(head, t)) {
            *o += w * x;
        }
    }
    out
}

/// Keys `[n, heads, D]` after RoPE at `t + delta`: a common part with a few
/// large channels, and noise.
fn keys(
    rng: &mut StdRng,
    n: usize,
    heads: usize,
    first: usize,
    delta: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(n * heads * D);
    for t in first..first + n {
        for h in 0..heads {
            let row: Vec<f32> = (0..D)
                .map(|i| {
                    let common = match i % 61 {
                        7 => 12.0,
                        9 => -6.0,
                        _ => ((i * 7 + h * 3) % 11) as f32 / 11.0 - 0.5,
                    };
                    common + rng.gen_range(-0.5f32..0.5)
                })
                .collect();
            out.extend(rotated(&row, t + delta, false));
        }
    }
    cpu_ref::round_bf16(&out)
}

/// Rows of noise with one large channel.
fn values(rng: &mut StdRng, n: usize, heads: usize) -> Vec<f32> {
    let x: Vec<f32> = (0..n * heads * D)
        .map(|i| rng.gen_range(-1.0f32..1.0) * if i % D == 77 { 20.0 } else { 1.0 })
        .collect();
    cpu_ref::round_bf16(&x)
}

fn row_of(rows: &[f32], heads: usize, t: usize, head: usize) -> &[f32] {
    &rows[(t * heads + head) * D..(t * heads + head + 1) * D]
}

fn error(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum()
}

// --- CPU tests ---------------------------------------------------------------------

#[test]
fn the_format_is_nvfp4_rows_and_a_fixed_side_store() {
    assert_eq!("nvfp4h".parse::<KvFormat>().expect("name"), KvFormat::Nvfp4H);
    assert_eq!(KvFormat::Nvfp4H.name(), "nvfp4h");
    assert_eq!(KvFormat::Nvfp4H.row_bytes(D), KvFormat::Nvfp4.row_bytes(D));
    // Header, mean, and 272 bf16 rows for each of Qwen4's two K/V heads.
    assert_eq!(KvFormat::Nvfp4H.fixed_bytes(2), 64 + 2 * 1024 + 2 * 272 * 512);
    for other in [KvFormat::Bf16, KvFormat::Q8, KvFormat::Q4, KvFormat::Nvfp4] {
        assert_eq!(other.fixed_bytes(2), 0);
    }
}

#[test]
fn a_write_is_split_where_the_mean_is_fixed() {
    assert_eq!(write_plan(0, 0, 1), (1, false));
    assert_eq!(write_plan(0, 0, 271), (271, false));
    assert_eq!(write_plan(0, 0, 272), (272, true));
    assert_eq!(write_plan(0, 0, 2048), (272, true));
    assert_eq!(write_plan(271, 271, 1), (1, true));
    assert_eq!(write_plan(272, 272, 64), (64, false));
    // A position only the GPU knows: the kernel itself sees if it is due.
    assert_eq!(write_plan(260, 280, 1), (1, true));
    assert_eq!(write_plan(100, 110, 1), (1, false));
}

#[test]
fn fwht_is_orthonormal_and_its_own_inverse() {
    let mut rng = StdRng::seed_from_u64(1);
    let x: Vec<f32> = (0..D).map(|_| rng.gen_range(-3.0f32..3.0)).collect();
    let y: Vec<f32> = (0..D).map(|_| rng.gen_range(-3.0f32..3.0)).collect();
    let (mut hx, mut hy) = (x.clone(), y.clone());
    fwht(&mut hx);
    fwht(&mut hy);
    assert!((dot(&hx, &hy) - dot(&x, &y)).abs() < 1e-3);
    fwht(&mut hx);
    cpu_ref::assert_close(&hx, &x, 1e-5, 1e-5);
    // An outlier channel lands on every channel with the same size.
    let mut one = vec![0.0f32; D];
    one[77] = 16.0;
    fwht(&mut one);
    assert!(one.iter().all(|v| v.abs() == 1.0));
}

/// The score the kernels take in Hadamard space is the plain product with
/// the row that the cache stands for, for keys whose RoPE position is not
/// their row (the text after an image) too.
#[test]
fn centered_hadamard_scores_are_products_with_the_row() {
    let mut rng = StdRng::seed_from_u64(2);
    let mut k = Reference::new(2, 700, true);
    k.write(&keys(&mut rng, 400, 2, 0, 0), 0);
    k.write(&keys(&mut rng, 300, 2, 400, 131), 400);
    assert_eq!(k.raw_start(), 444);
    for t in [0, 15, 16, 271, 272, 399, 400, 443, 444, 699] {
        for head in 0..2 {
            let q: Vec<f32> = (0..D).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let (got, want) = (k.score(head, &q, t), dot(&q, &k.row(head, t)));
            assert!((got - want).abs() < 2e-3, "row {t}: {got} vs {want}");
        }
    }
}

/// Outlier channels cost less than in the plain format. Common ones in keys
/// go with the mean. One in a value no longer sets the step of the 15 values
/// it shares a scale with, though the row as a whole gains little.
#[test]
fn outlier_rows_come_back_closer_than_in_nvfp4() {
    let mut rng = StdRng::seed_from_u64(3);
    let n = 800;
    for is_key in [true, false] {
        let rows =
            if is_key { keys(&mut rng, n, 1, 0, 0) } else { values(&mut rng, n, 1) };
        let mut cache = Reference::new(1, n, is_key);
        cache.write(&rows, 0);
        let (mut hardened, mut plain) = (0.0f32, 0.0f32);
        // The same over the 15 values next to channel 77.
        let (mut hardened_near, mut plain_near) = (0.0f32, 0.0f32);
        let near = |a: &[f32], b: &[f32]| {
            error(&a[64..77], &b[64..77]) + error(&a[78..80], &b[78..80])
        };
        for t in KVH_FREEZE..cache.raw_start() {
            let x = row_of(&rows, 1, t, 0);
            let row = cache.row(0, t);
            hardened += error(&row, x);
            hardened_near += near(&row, x);
            let back: Vec<f32> = x
                .chunks_exact(16)
                .flat_map(|b| {
                    let bits =
                        std::array::from_fn(|i| half::bf16::from_f32(b[i]).to_bits());
                    let (codes, scale) = nvfp4_quantize_block_bf16(&bits);
                    nvfp4_dequantize_block_f32(&codes, scale)
                })
                .collect();
            plain += error(&back, x);
            plain_near += near(&back, x);
        }
        println!("keys {is_key}: squared error {hardened} vs nvfp4 {plain}");
        if is_key {
            assert!(hardened < 0.1 * plain);
        } else {
            println!("next to the outlier: {hardened_near} vs {plain_near}");
            assert!(hardened < plain);
            assert!(hardened_near < 0.25 * plain_near);
        }
    }
}

/// The sinks and the newest rows read back exactly, the others from 4 bits,
/// after any mix of appends and cuts.
#[test]
fn sinks_and_recent_rows_stay_exact() {
    let mut rng = StdRng::seed_from_u64(4);
    let cap = 2600;
    // Writes (position, rows), then the first row the ring must hold.
    let cases: [(&[(usize, usize)], usize); 8] = [
        (&[(0, 1)], 0),
        (&[(0, 16), (16, 200)], 0),
        (&[(0, 272)], 16),
        (&[(0, 2500)], 2244),
        (&[(0, 300), (300, 1), (301, 7)], 52),
        // Rows 10 .. 743 left the ring, and rows 744 .. 999 were cut.
        (&[(0, 1000), (900, 4)], 744),
        // Cut to before the ring: only what is written again is raw.
        (&[(0, 1000), (500, 4)], 500),
        // A session that starts over.
        (&[(0, 1000), (0, 40)], 0),
    ];
    for (writes, start) in cases {
        let mut cache = Reference::new(1, cap, true);
        let mut now = Vec::new();
        for &(pos, n) in writes {
            let rows = keys(&mut rng, n, 1, pos, 0);
            now.truncate(pos * D);
            now.extend_from_slice(&rows);
            cache.write(&rows, pos);
        }
        let len = now.len() / D;
        assert_eq!(cache.raw_start(), start, "{writes:?}");
        for t in 0..len {
            let (got, want) = (cache.row(0, t), row_of(&now, 1, t, 0));
            if t < KVH_SINK || t >= start {
                assert_eq!(got, want, "{writes:?}: row {t}");
            } else {
                assert_ne!(got, want, "{writes:?}: row {t}");
                assert!(error(&got, want) < 0.03 * dot(want, want), "row {t}");
            }
        }
    }
}

/// The cache does not depend on how a prompt was cut into chunks.
#[test]
fn chunks_do_not_change_the_cache() {
    let mut rng = StdRng::seed_from_u64(5);
    let rows = keys(&mut rng, 600, 2, 0, 0);
    let mut whole = Reference::new(2, 600, true);
    whole.write(&rows, 0);
    for chunk in [1, 64, 271, 272, 273] {
        let mut parts = Reference::new(2, 600, true);
        for (i, part) in rows.chunks(chunk * 2 * D).enumerate() {
            parts.write(part, i * chunk);
        }
        assert!(parts == whole, "chunks of {chunk}");
    }
}

/// A session cut back into the first rows after the ring lost some keeps the
/// mean its stored rows need. One that starts over takes a new mean.
#[test]
fn the_mean_is_replaced_only_with_all_its_rows() {
    let mut rng = StdRng::seed_from_u64(6);
    let mut cache = Reference::new(1, 1000, true);
    cache.write(&keys(&mut rng, 1000, 1, 0, 0), 0);
    let first = cache.mean(0);
    cache.write(&keys(&mut rng, 300, 1, 100, 0), 100);
    assert!(cache.mean(0) == first);
    cache.write(&keys(&mut rng, 300, 1, 0, 0), 0);
    assert!(cache.mean(0) != first);
}

// --- GPU tests against the reference -------------------------------------------------

fn gpu_cache(ctx: &MetalContext, heads: usize, cap: usize, keys: bool) -> KvCache {
    let cache = KvCache::zeros(ctx, KvFormat::Nvfp4H, heads, cap, D).expect("cache");
    if keys { cache.for_keys(KVH_ROT, THETA).expect("keys") } else { cache }
}

fn gpu_write(ctx: &MetalContext, cache: &KvCache, rows: &[f32], pos: usize) {
    let heads = cache.values.shape()[0];
    let m = rows.len() / (heads * D);
    let rows = Tensor::from_f32_as_bf16(ctx, rows, &[m, heads, D]).expect("rows");
    let pass = ctx.begin().expect("pass");
    scatter_kv(ctx, &pass, cache, &rows, pos).expect("scatter");
    pass.commit_wait().expect("commit");
}

/// The GPU cache holds the reference's bytes. The angles of the two differ
/// in their last bits, which may move a value over a rounding edge: few
/// bytes, and the rows stay the same up to that.
fn assert_same(got: &Reference, want: &Reference, len: usize, at: &str) {
    assert_eq!(got.side[..HEADER_WORDS], want.side[..HEADER_WORDS], "{at}: header");
    let differ = |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(a, b)| a != b).count();
    let codes = differ(&got.values, &want.values);
    let scales = differ(&got.scales, &want.scales);
    let rows = got.heads * len;
    assert!(codes <= rows * 128 / 50, "{at}: {codes} code bytes of {rows} rows");
    assert!(scales <= rows * 16 / 50, "{at}: {scales} scale bytes of {rows} rows");
    for head in 0..got.heads {
        if let (Some(g), Some(w)) = (got.mean(head), want.mean(head)) {
            cpu_ref::assert_close(&g, &w, 5e-3, 5e-3);
        }
        for t in 0..len {
            let (g, w) = (got.row(head, t), want.row(head, t));
            if got.is_raw(t) {
                assert_eq!(g, w, "{at}: bf16 row {t}");
            } else {
                assert!(error(&g, &w) <= 0.01 * dot(&w, &w), "{at}: row {t}");
            }
        }
    }
}

fn staged(ctx: &MetalContext, cache: &KvCache, len: usize) -> Vec<f32> {
    let heads = cache.values.shape()[0];
    let out = Tensor::zeros(ctx, &[heads, len, D], DType::BF16).expect("staging");
    let pass = ctx.begin().expect("pass");
    kv_dequant_nvfp4h(ctx, &pass, cache, &out, len).expect("dequant");
    pass.commit_wait().expect("commit");
    out.to_f32().expect("staging")
}

#[test]
fn gpu_scatter_and_dequant_match_the_reference() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(11);
    let (heads, cap) = (2, 1200);
    for is_key in [true, false] {
        let gpu = gpu_cache(&ctx, heads, cap, is_key);
        let mut cpu = Reference::new(heads, cap, is_key);
        // Through the freeze, over the ring, a cut, a cut below the ring.
        for (pos, n) in
            [(0, 7), (7, 200), (207, 300), (507, 1), (508, 600), (1100, 5), (600, 3)]
        {
            let rows = if is_key {
                keys(&mut rng, n, heads, pos, 0)
            } else {
                values(&mut rng, n, heads)
            };
            gpu_write(&ctx, &gpu, &rows, pos);
            cpu.write(&rows, pos);
            let len = pos + n;
            let got = Reference::of(&gpu);
            assert_same(&got, &cpu, len, &format!("keys {is_key}, {n} rows at {pos}"));
            let out = staged(&ctx, &gpu, len);
            for head in 0..heads {
                for t in 0..len {
                    let row = &out[(head * len + t) * D..(head * len + t + 1) * D];
                    cpu_ref::assert_close(row, &got.row(head, t), 5e-3, 1e-2);
                }
            }
        }
    }
}

/// The fused writer (norm, RoPE, store) against the norm and RoPE on the
/// CPU, one row a step and in chunks, with a RoPE offset.
#[test]
fn gpu_fused_key_writer_normalizes_and_rotates() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(12);
    let (heads, cap, eps, delta) = (2usize, 700usize, 1e-6f32, 5i32);
    let x = values(&mut rng, cap, heads);
    let w: Vec<f32> = cpu_ref::round_bf16(
        &(0..D).map(|_| rng.gen_range(-0.5f32..0.5)).collect::<Vec<_>>(),
    );
    let t_x = Tensor::from_f32_as_bf16(&ctx, &x, &[cap, heads, D]).expect("k");
    let t_w = Tensor::from_f32_as_bf16(&ctx, &w, &[D]).expect("w");
    let gpu = gpu_cache(&ctx, heads, cap, true);
    let mut pos = 0;
    for n in [260, 1, 1, 20, 300, 1, 117] {
        let rows = t_x.view(pos * heads * D, &[n, heads, D]).expect("rows");
        let pass = ctx.begin().expect("pass");
        k_norm_rope_scatter(
            &ctx,
            &pass,
            &rows,
            &t_w,
            gpu.kv(),
            KVH_ROT,
            pos.into(),
            THETA,
            eps,
            delta,
        )
        .expect("k writer");
        pass.commit_wait().expect("commit");
        pos += n;
    }
    assert_eq!(pos, cap);
    let weight: Vec<f32> = w.iter().map(|w| 1.0 + w).collect();
    let got = Reference::of(&gpu);
    assert_eq!(got.raw_start(), cap - KVH_RECENT);
    let normed = cpu_ref::round_bf16(&cpu_ref::rmsnorm(&x, &weight, D, eps));
    for head in 0..heads {
        for t in 0..cap {
            let row = row_of(&normed, heads, t, head);
            let want = rotated(row, t + delta as usize, false);
            let (off, all) = (error(&got.row(head, t), &want), dot(&want, &want));
            let most = if got.is_raw(t) { 1e-4 } else { 0.03 };
            assert!(off <= most * all, "head {head} row {t}: {off} of {all}");
        }
    }
    // A key cache made for another RoPE is refused.
    let pass = ctx.begin().expect("pass");
    let row = t_x.view(0, &[1, heads, D]).expect("row");
    let other = k_norm_rope_scatter(
        &ctx,
        &pass,
        &row,
        &t_w,
        gpu.kv(),
        KVH_ROT,
        0.into(),
        THETA * 2.0,
        eps,
        delta,
    );
    assert!(other.is_err());
    pass.commit_wait().expect("commit");
}

/// A row at a position that only the GPU knows, over the freeze.
#[test]
fn gpu_position_writes_fix_the_mean() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(13);
    let (heads, cap) = (2, 400);
    let gpu = gpu_cache(&ctx, heads, cap, true);
    let mut cpu = Reference::new(heads, cap, true);
    let rows = keys(&mut rng, 280, heads, 0, 0);
    let row = heads * D;
    gpu_write(&ctx, &gpu, &rows[..268 * row], 0);
    cpu.write(&rows[..268 * row], 0);
    for pos in 268..280 {
        let rows = &rows[pos * row..(pos + 1) * row];
        let word =
            Tensor::from_bytes(&ctx, &(pos as u32).to_ne_bytes(), &[1], DType::U32)
                .expect("position");
        let t_rows = Tensor::from_f32_as_bf16(&ctx, rows, &[1, heads, D]).expect("row");
        let pass = ctx.begin().expect("pass");
        scatter(&ctx, &pass, gpu.kv(), &t_rows, Pos::gpu(&word, 268, 280))
            .expect("row");
        pass.commit_wait().expect("commit");
        cpu.write(rows, pos);
    }
    assert_same(&Reference::of(&gpu), &cpu, 280, "GPU positions");
}

#[cfg(target_os = "linux")]
mod readers {
    use super::*;
    use crate::kernels::attention::{
        SDPA_SPLIT, SDPA_SPLIT64, sdpa_decode, sdpa_decode_split64_bf16_gated,
        sdpa_rows_split_nvfp4h, sdpa_rows_split_q8_scratch_numel, sdpa_verify_q8_gated,
    };
    use crate::kernels::qsa::{
        SparseSplitScratch, qsa_attention, split_scratch_slots, visible_blocks,
    };

    const HEADS: usize = 2;
    const NQ: usize = 16;
    const SCALE: f32 = 1.0 / 16.0;

    struct Caches {
        k: KvCache,
        v: KvCache,
        k_ref: Reference,
        v_ref: Reference,
    }

    /// A K/V pair of `len` rows, the last few appended as a decode does.
    fn caches(ctx: &MetalContext, rng: &mut StdRng, cap: usize, len: usize) -> Caches {
        let k = gpu_cache(ctx, HEADS, cap, true);
        let v = gpu_cache(ctx, HEADS, cap, false);
        let first = len - (len / 2).min(3);
        for (pos, n) in [(0, first), (first, len - first)] {
            if n > 0 {
                gpu_write(ctx, &k, &keys(rng, n, HEADS, pos, 0), pos);
                gpu_write(ctx, &v, &values(rng, n, HEADS), pos);
            }
        }
        let (k_ref, v_ref) = (Reference::of(&k), Reference::of(&v));
        Caches { k, v, k_ref, v_ref }
    }

    fn uniform(rng: &mut StdRng, n: usize) -> Vec<f32> {
        cpu_ref::round_bf16(
            &(0..n).map(|_| rng.gen_range(-1.0f32..1.0)).collect::<Vec<_>>(),
        )
    }

    fn gated(x: &[f32], gate: &[f32]) -> Vec<f32> {
        x.iter().zip(gate).map(|(x, g)| x / (1.0 + (-g).exp())).collect()
    }

    /// `m` rows of all heads, row `r` over the tokens `tokens(r)`.
    fn expected(
        c: &Caches,
        q: &[f32],
        m: usize,
        tokens: impl Fn(usize) -> Vec<usize>,
    ) -> Vec<f32> {
        (0..m * NQ)
            .flat_map(|i| {
                let head = i % NQ / (NQ / HEADS);
                let q = &q[i * D..(i + 1) * D];
                attend(&c.k_ref, &c.v_ref, head, q, &tokens(i / NQ), SCALE)
            })
            .collect()
    }

    fn bf16(ctx: &MetalContext, x: &[f32], shape: &[usize]) -> Tensor {
        Tensor::from_f32_as_bf16(ctx, x, shape).expect("tensor")
    }

    /// Dense decode, plain and with the gate, on both sides of every split
    /// and routing edge.
    #[test]
    fn gpu_decode_matches_the_reference() {
        let ctx = MetalContext::new().expect("metal context");
        let mut rng = StdRng::seed_from_u64(21);
        let cap = 1100usize;
        let splits = cap.div_ceil(SDPA_SPLIT64.min(SDPA_SPLIT));
        let zeros =
            |shape: &[usize], dtype| Tensor::zeros(&ctx, shape, dtype).expect("t");
        let partials = zeros(&[NQ, splits, D], DType::F32);
        let stats = zeros(&[NQ, splits, 2], DType::F32);
        let (out, tmp) = (zeros(&[NQ, D], DType::BF16), zeros(&[NQ, D], DType::BF16));
        for len in [1, 16, 17, 64, 65, 256, 272, 273, 300, 700, 1100] {
            let c = caches(&ctx, &mut rng, cap, len);
            let (q, g) = (uniform(&mut rng, NQ * D), uniform(&mut rng, NQ * D));
            let (t_q, t_g) = (bf16(&ctx, &q, &[NQ, D]), bf16(&ctx, &g, &[NQ, D]));
            let want = expected(&c, &q, 1, |_| (0..len).collect());

            let pass = ctx.begin().expect("pass");
            let scratch = Some((&partials, &stats));
            sdpa_decode(&ctx, &pass, &t_q, &c.k, &c.v, &out, len, SCALE, scratch)
                .expect("decode");
            pass.commit_wait().expect("commit");
            cpu_ref::assert_close(&out.to_f32().expect("out"), &want, 2e-2, 2e-2);

            let pass = ctx.begin().expect("pass");
            sdpa_decode_split64_bf16_gated(
                &ctx,
                &pass,
                &t_q,
                &c.k,
                &c.v,
                &t_g,
                &out,
                &tmp,
                len,
                SCALE,
                (&partials, &stats),
            )
            .expect("gated decode");
            pass.commit_wait().expect("commit");
            let got = out.to_f32().expect("out");
            cpu_ref::assert_close(&got, &gated(&want, &g), 2e-2, 2e-2);
        }
    }

    /// Rows verified together, through the gated kernels and the rows kernel.
    #[test]
    fn gpu_verify_and_rows_match_the_reference() {
        let ctx = MetalContext::new().expect("metal context");
        let mut rng = StdRng::seed_from_u64(22);
        let cap = 800;
        for (pos, m) in [(0, 5), (13, 6), (60, 8), (250, 16), (270, 4), (700, 7)] {
            let c = caches(&ctx, &mut rng, cap, pos + m);
            let n = m * NQ * D;
            let (q, g) = (uniform(&mut rng, n), uniform(&mut rng, n));
            let shape = [m, NQ, D];
            let (t_q, t_g) = (bf16(&ctx, &q, &shape), bf16(&ctx, &g, &shape));
            let out = Tensor::zeros(&ctx, &shape, DType::BF16).expect("out");
            let scratch = Tensor::zeros(
                &ctx,
                &[sdpa_rows_split_q8_scratch_numel(m, NQ, D, cap)],
                DType::F32,
            )
            .expect("scratch");
            let want = expected(&c, &q, m, |r| (0..=pos + r).collect());
            let want_gated = gated(&want, &g);
            for gate in [None, Some(&t_g)] {
                let pass = ctx.begin().expect("pass");
                sdpa_rows_split_nvfp4h(
                    &ctx, &pass, &t_q, &c.k, &c.v, gate, &out, pos, SCALE, &scratch,
                )
                .expect("rows");
                pass.commit_wait().expect("commit");
                let want = if gate.is_some() { &want_gated } else { &want };
                cpu_ref::assert_close(&out.to_f32().expect("out"), want, 2e-2, 2e-2);
            }
            if m <= 8 {
                let pass = ctx.begin().expect("pass");
                sdpa_verify_q8_gated(
                    &ctx, &pass, &t_q, &c.k, &c.v, &t_g, &out, pos, SCALE, &scratch,
                )
                .expect("verify");
                pass.commit_wait().expect("commit");
                let got = out.to_f32().expect("out");
                cpu_ref::assert_close(&got, &want_gated, 2e-2, 2e-2);
            }
        }
    }

    /// Sparse attention over blocks from the sinks, the quantized rows and
    /// the ring.
    #[test]
    fn gpu_sparse_attention_matches_the_reference() {
        let ctx = MetalContext::new().expect("metal context");
        let mut rng = StdRng::seed_from_u64(23);
        let (cap, ratio, k_max) = (1100usize, 4usize, 64usize);
        for (pos, qb) in [(303, 1), (301, 4), (1003, 1), (1040, 8)] {
            let c = caches(&ctx, &mut rng, cap, pos + qb);
            let (mut sel, mut n_sel) = (Vec::new(), Vec::new());
            for r in 0..qb {
                let blocks = visible_blocks(pos + r, ratio);
                let mut row: Vec<u32> = vec![0, 3, 4, blocks as u32 - 1];
                while row.len() < k_max - r {
                    let b = rng.gen_range(0..blocks) as u32;
                    if !row.contains(&b) {
                        row.push(b);
                    }
                }
                row.sort_unstable();
                n_sel.push(row.len() as u32);
                row.resize(k_max, 0);
                sel.extend(row);
            }
            let u32s = |x: &[u32], shape: &[usize]| {
                let bytes = bytemuck::cast_slice(x);
                Tensor::from_bytes(&ctx, bytes, shape, DType::U32).expect("u32")
            };
            let (t_sel, t_n) = (u32s(&sel, &[qb, k_max]), u32s(&n_sel, &[qb]));
            let q = uniform(&mut rng, qb * NQ * D);
            let t_q = bf16(&ctx, &q, &[qb, NQ, D]);
            let slots = split_scratch_slots(qb, k_max, ratio);
            let partials =
                Tensor::zeros(&ctx, &[slots * NQ, D], DType::F32).expect("partials");
            let stats =
                Tensor::zeros(&ctx, &[slots * NQ, 2], DType::F32).expect("stats");
            let out = Tensor::zeros(&ctx, &[qb, NQ, D], DType::BF16).expect("out");
            let pass = ctx.begin().expect("pass");
            qsa_attention(
                &ctx,
                &pass,
                &t_q,
                &c.k,
                &c.v,
                &t_sel,
                &t_n,
                &out,
                &SparseSplitScratch { partials: &partials, stats: &stats },
                qb,
                k_max,
                ratio,
                pos,
                SCALE,
            )
            .expect("sparse attention");
            pass.commit_wait().expect("commit");
            let want = expected(&c, &q, qb, |r| {
                let tail = visible_blocks(pos + r, ratio) * ratio;
                sel[r * k_max..r * k_max + n_sel[r] as usize]
                    .iter()
                    .flat_map(|&b| (0..ratio).map(move |i| b as usize * ratio + i))
                    .chain(tail..=pos + r)
                    .collect()
            });
            cpu_ref::assert_close(&out.to_f32().expect("out"), &want, 2e-2, 2e-2);
        }
    }
}
