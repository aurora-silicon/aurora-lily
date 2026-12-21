//! The lossless F32 to BF16 repack of the loop controllers: which words
//! convert, which layers a GGUF repacks, and that the repacked weights give
//! the F32 kernels' results bit for bit on both of their routes.
use std::path::Path;

use anyhow::Context as _;
use half::bf16;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::gguf::Value;
use crate::inkling2::config::{ARCH_LOOP, tests::base_meta};
use crate::inkling2::model::{LoopCoreW, LoopCtrlW};
use crate::kernels::inkling2::{self as ik, CtrlOrder};
use crate::metal::ComputePass;

fn words(raw: &[u32]) -> Vec<u8> {
    raw.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn exact_bf16_values_convert() {
    let raw = [
        0.0f32.to_bits(),
        (-0.0f32).to_bits(),
        1.0f32.to_bits(),
        (-2.5f32).to_bits(),
        f32::INFINITY.to_bits(),
        f32::NEG_INFINITY.to_bits(),
        0x0001_0000, // the smallest BF16 subnormal
        0x7f7f_0000, // the largest finite BF16
        0x7fc0_0000, // the canonical quiet NaN
    ];
    let out = f32_to_bf16_lossless(&words(&raw)).expect("every word is BF16");
    let halves: Vec<u16> =
        out.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
    for (&w, &b) in raw.iter().zip(&halves) {
        assert_eq!(u32::from(b) << 16, w, "{w:#010x} must widen back to itself");
        assert_eq!(bf16::from_bits(b).to_f32().to_bits(), w);
    }
    assert_eq!(f32_to_bf16_lossless(&[]), Some(Vec::new()));
}

#[test]
fn any_low_bit_keeps_the_tensor_f32() {
    let ok = 1.0f32.to_bits();
    for bad in [
        1.0f32.to_bits() | 1, // one ulp above 1.0
        0x3f80_8000,          // exactly halfway: rounding would pick a side
        0x7fc0_0001,          // a NaN whose payload sits in the low bits
        0x0000_0001,          // the smallest F32 subnormal
        std::f32::consts::PI.to_bits(),
    ] {
        assert_eq!(f32_to_bf16_lossless(&words(&[bad])), None, "{bad:#010x}");
        // One bad word anywhere spoils the whole tensor.
        assert_eq!(f32_to_bf16_lossless(&words(&[ok, ok, ok, bad])), None);
        assert_eq!(f32_to_bf16_lossless(&words(&[bad, ok, ok, ok])), None);
    }
    // A length that is no whole number of F32 words is not an F32 tensor.
    assert_eq!(f32_to_bf16_lossless(&[0, 0, 0x80, 0x3f, 0, 0]), None);
}

#[test]
fn the_environment_turns_the_repack_off_only_when_asked() {
    for on in [None, Some("1"), Some("on"), Some("true"), Some("")] {
        assert!(enabled_by(on), "{on:?}");
    }
    for off in [Some("0"), Some("off"), Some("OFF"), Some("False"), Some(" no ")] {
        assert!(!enabled_by(off), "{off:?}");
    }
}

/// A GGUF v3 file of F32 tensors `(name, ggml dims, values)`, no metadata.
fn write_gguf(path: &Path, tensors: &[(String, [u64; 2], Vec<f32>)]) -> Result<()> {
    const ALIGN: usize = 32;
    let mut f = Vec::from(&b"GGUF"[..]);
    f.extend(3u32.to_le_bytes());
    f.extend((tensors.len() as u64).to_le_bytes());
    f.extend(0u64.to_le_bytes());
    let mut offset = 0u64;
    for (name, dims, data) in tensors {
        f.extend((name.len() as u64).to_le_bytes());
        f.extend(name.as_bytes());
        f.extend(2u32.to_le_bytes());
        f.extend(dims[0].to_le_bytes());
        f.extend(dims[1].to_le_bytes());
        f.extend(0u32.to_le_bytes());
        f.extend(offset.to_le_bytes());
        offset += (data.len() * 4).next_multiple_of(ALIGN) as u64;
    }
    f.resize(f.len().next_multiple_of(ALIGN), 0);
    for (_, _, data) in tensors {
        f.extend(data.iter().flat_map(|v| v.to_le_bytes()));
        f.resize(f.len().next_multiple_of(ALIGN), 0);
    }
    std::fs::write(path, f)?;
    Ok(())
}

/// Values that are exactly BF16, in a small range like trained controllers.
fn bf16_values(rng: &mut StdRng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| bf16::from_f32(rng.gen_range(-scale..scale)).to_f32()).collect()
}

/// Layer 0 is exactly BF16, layer 1 carries one stray low bit in its last
/// tensor: layer 0 is repacked whole, layer 1 stays F32 whole, and only
/// layer 0's names leave the mapping.
#[test]
fn a_layer_is_repacked_whole_or_not_at_all() -> Result<()> {
    let ctx = MetalContext::new()?;
    let mut m = base_meta(ARCH_LOOP, 24);
    for (name, v) in [("start", 6), ("end", 18), ("count", 3), ("gate_rank", 64)] {
        m.insert(format!("{ARCH_LOOP}.loop.{name}"), Value::U32(v));
    }
    m.insert(format!("{ARCH_LOOP}.loop.varying"), Value::Bool(false));
    let mut cfg = Config::from_metadata(&m)?;
    (cfg.loop_start, cfg.loop_end) = (0, 2);
    let names = ctrl_names(cfg.loop_layout).context("a looped layout")?;
    let (h, rank) = (16u64, 8u64);
    let mut rng = StdRng::seed_from_u64(11);
    let mut tensors = Vec::new();
    for i in 0..2 {
        for &(d, gn, fg) in &names {
            for (s, dims) in [(d, [2 * h, rank]), (gn, [rank, h]), (fg, [rank, h])] {
                let n = (dims[0] * dims[1]) as usize;
                tensors.push((
                    format!("blk.{i}.{s}"),
                    dims,
                    bf16_values(&mut rng, n, 0.1),
                ));
            }
        }
    }
    let stray = tensors.last_mut().context("tensors")?;
    let last = stray.2.len() - 1;
    stray.2[last] = f32::from_bits(stray.2[last].to_bits() | 1);

    let dir = std::env::temp_dir()
        .join(format!("lily-inkling-repack-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("ctrl.gguf");
    write_gguf(&path, &tensors)?;
    let g = Gguf::open(&path)?;
    let mut repacked = CtrlRepack::build(&ctx, &g, &cfg)?;
    std::fs::remove_dir_all(&dir)?;

    assert!(repacked.layer(0) && !repacked.layer(1));
    for (name, dims, data) in &tensors {
        let layer0 = name.starts_with("blk.0.");
        assert_eq!(repacked.contains(name), layer0, "{name}");
        let Some(w) = repacked.take(name) else {
            assert!(!layer0, "{name} was not repacked");
            continue;
        };
        assert_eq!(
            (w.ty, w.cols, w.rows),
            (GgmlType::Bf16, dims[0] as usize, dims[1] as usize)
        );
        let want: Vec<u16> = data.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        assert!(w.t.contents() == bytemuck::cast_slice::<u16, u8>(&want), "{name}");
    }
    // Four controllers of 4 * h * rank values, half of their F32 bytes.
    let saved = 4 * (4 * h * rank) * 4 / 2;
    let summary = repacked.summary().context("a summary")?;
    assert_eq!(
        summary,
        format!(
            "inkling2: repacked 12 lossless F32 tensors to BF16 (-{:.1} MiB); \
             1 looped layer stays F32 (not exactly BF16)",
            saved as f64 / (1u64 << 20) as f64
        )
    );
    assert_eq!(CtrlRepack::default().summary(), None);
    Ok(())
}

/// The F32 weights and their repack, `[rows, cols]` row-major.
fn weight_pair(
    ctx: &MetalContext,
    data: &[f32],
    rows: usize,
    cols: usize,
) -> (QWeight, QWeight) {
    let f = Tensor::from_f32(ctx, data, &[rows, cols]).expect("upload");
    let packed =
        f32_to_bf16_lossless(bytemuck::cast_slice(data)).expect("exactly BF16 values");
    let b =
        Tensor::from_bytes(ctx, &packed, &[rows, cols], DType::BF16).expect("upload");
    (
        QWeight::new(f, GgmlType::F32, cols, rows).expect("F32 weight"),
        QWeight::new(b, GgmlType::Bf16, cols, rows).expect("BF16 weight"),
    )
}

fn run(
    ctx: &MetalContext,
    f: impl FnOnce(&ComputePass<'_>) -> Result<()>,
) -> Result<()> {
    let pass = ctx.begin()?;
    f(&pass)?;
    pass.commit_wait()
}

fn bits(t: &Tensor) -> Result<Vec<u32>> {
    Ok(t.to_f32()?.iter().map(|v| v.to_bits()).collect())
}

fn f32_of(w: &(QWeight, QWeight)) -> &QWeight {
    &w.0
}

fn bf16_of(w: &(QWeight, QWeight)) -> &QWeight {
    &w.1
}

/// Runs of up to 8 rows: the BF16 kernels in [`CtrlOrder::F32`] match the
/// F32 kernels bit for bit, at the checkpoint's shape and at one whose width
/// is no multiple of 8, while their native order does not.
#[test]
fn ordered_bf16_controller_kernels_match_f32_bit_for_bit() -> Result<()> {
    let ctx = MetalContext::new()?;
    let mut rng = StdRng::seed_from_u64(5);
    let mut native_differs = false;
    for (h, rank) in [(2304usize, 64usize), (100, 12)] {
        let down: [_; 3] = std::array::from_fn(|_| {
            weight_pair(&ctx, &bf16_values(&mut rng, rank * 2 * h, 0.05), rank, 2 * h)
        });
        let gain: [_; 3] = std::array::from_fn(|_| {
            weight_pair(&ctx, &bf16_values(&mut rng, h * rank, 0.1), h, rank)
        });
        let forget: [_; 3] = std::array::from_fn(|_| {
            weight_pair(&ctx, &bf16_values(&mut rng, h * rank, 0.1), h, rank)
        });
        for rows in 1..=8 {
            let act = |rng: &mut StdRng| -> Result<Tensor> {
                let v: Vec<f32> =
                    (0..rows * h).map(|_| rng.gen_range(-1.0..1.0)).collect();
                Tensor::from_f32(&ctx, &v, &[rows, h])
            };
            let cur = [act(&mut rng)?, act(&mut rng)?, act(&mut rng)?];
            let msg: Vec<f32> =
                (0..3 * rows * h).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let msg = Tensor::from_f32(&ctx, &msg, &[3, rows, h])?;
            let cur3 = [&cur[0], &cur[1], &cur[2]];
            // One pass of each kernel pair per weight set: the 3-way mid and
            // outputs, then the single mid and output, as bits.
            let pass = |pick: fn(&(QWeight, QWeight)) -> &QWeight,
                        order: CtrlOrder|
             -> Result<Vec<Vec<u32>>> {
                let mid3 = Tensor::zeros(&ctx, &[3, rows, rank], DType::F32)?;
                let out3: [Tensor; 3] = [
                    Tensor::zeros(&ctx, &[rows, h], DType::F32)?,
                    Tensor::zeros(&ctx, &[rows, h], DType::F32)?,
                    Tensor::zeros(&ctx, &[rows, h], DType::F32)?,
                ];
                let mid = Tensor::zeros(&ctx, &[rows, rank], DType::F32)?;
                let out = Tensor::zeros(&ctx, &[rows, h], DType::F32)?;
                let msg0 = msg.view(0, &[rows, h])?;
                run(&ctx, |p| {
                    let d = down.each_ref().map(pick);
                    let g = gain.each_ref().map(pick);
                    let f = forget.each_ref().map(pick);
                    ik::ctrl_down3_f32(
                        &ctx, p, cur3, &msg, d, &mid3, rows, h, rank, 1e-6, order,
                    )?;
                    p.memory_barrier()?;
                    ik::ctrl_blend3_f32(
                        &ctx,
                        p,
                        cur3,
                        &msg,
                        &mid3,
                        g,
                        f,
                        [&out3[0], &out3[1], &out3[2]],
                        rows,
                        h,
                        rank,
                        order,
                    )?;
                    ik::ctrl_down_f32(
                        &ctx, p, &cur[0], &msg0, d[0], &mid, rows, h, rank, 1e-6, order,
                    )?;
                    p.memory_barrier()?;
                    ik::ctrl_blend_f32(
                        &ctx, p, &cur[0], &msg0, &mid, g[0], f[0], &out, rows, h, rank,
                        order,
                    )
                })?;
                let mut out3_bits = Vec::new();
                for t in &out3 {
                    out3_bits.extend(bits(t)?);
                }
                Ok(vec![bits(&mid3)?, out3_bits, bits(&mid)?, bits(&out)?])
            };
            let f32_results = pass(f32_of, CtrlOrder::Native)?;
            let ordered = pass(bf16_of, CtrlOrder::F32)?;
            assert!(ordered == f32_results, "h={h} rank={rank} rows={rows}");
            native_differs |= pass(bf16_of, CtrlOrder::Native)? != f32_results;
        }
    }
    // Without the flag the BF16 kernels sum in another order, so the check
    // above is not vacuous.
    assert!(native_differs);
    Ok(())
}

/// Runs the rows <= 8 kernels do not take widen the repacked weights back
/// to exactly the F32 checkpoint's, so the F32 route runs on equal inputs.
/// Layers that were not repacked hand back their own weights.
#[test]
fn unfused_runs_widen_repacked_controllers_to_the_f32_weights() -> Result<()> {
    let ctx = MetalContext::new()?;
    let mut rng = StdRng::seed_from_u64(9);
    let (h, rank) = (2304usize, 64usize);
    let mut f32_ctrl = Vec::new();
    let mut bf16_ctrl = Vec::new();
    let mut data = Vec::new();
    for _ in 0..4 {
        let d = bf16_values(&mut rng, rank * 2 * h, 0.05);
        let g = bf16_values(&mut rng, h * rank, 0.1);
        let f = bf16_values(&mut rng, h * rank, 0.1);
        let (df, db) = weight_pair(&ctx, &d, rank, 2 * h);
        let (gf, gb) = weight_pair(&ctx, &g, h, rank);
        let (ff, fb) = weight_pair(&ctx, &f, h, rank);
        f32_ctrl.push(LoopCtrlW { down: df, gain: gf, forget: ff });
        bf16_ctrl.push(LoopCtrlW { down: db, gain: gb, forget: fb });
        data.push([d, g, f]);
    }
    let core = |ctrl: Vec<LoopCtrlW>, bf16_from_f32| -> Result<LoopCoreW> {
        let ctrl: [LoopCtrlW; 4] =
            ctrl.try_into().map_err(|_| anyhow::anyhow!("four controllers"))?;
        Ok(LoopCoreW {
            msg_query: Tensor::zeros(&ctx, &[4, h], DType::F32)?,
            ctrl,
            bf16_from_f32,
        })
    };
    let repacked = core(bf16_ctrl, true)?;
    let plain = core(f32_ctrl, false)?;
    let widen = Tensor::zeros(&ctx, &[4 * h * rank], DType::F32)?;
    for (j, want) in data.iter().enumerate() {
        let pass = ctx.begin()?;
        let w = repacked.unfused(&ctx, &pass, j, Some(&widen))?;
        pass.commit_wait()?;
        for (got, want) in [&w.down, &w.gain, &w.forget].into_iter().zip(want) {
            assert_eq!(got.ty, GgmlType::F32);
            let got: Vec<u32> = got.t.to_f32()?.iter().map(|v| v.to_bits()).collect();
            let want: Vec<u32> = want.iter().map(|v| v.to_bits()).collect();
            assert!(got == want, "controller {j}");
        }
        let pass = ctx.begin()?;
        let same = plain.unfused(&ctx, &pass, j, None)?;
        pass.commit_wait()?;
        let (got, want) = (same.down.t.binding(), plain.ctrl[j].down.t.binding());
        assert_eq!((got.0.address(), got.1), (want.0.address(), want.1));
    }
    let pass = ctx.begin()?;
    let missing = repacked.unfused(&ctx, &pass, 0, None);
    pass.commit_wait()?;
    assert!(missing.is_err(), "a repacked layer needs its widening scratch");
    Ok(())
}

/// The whole model with and without the repack: a prompt longer than 8 rows
/// (the widening route) and a decode step (the ordered BF16 kernels) give the
/// same logits bit for bit. Run with `--ignored --test-threads=1`.
#[test]
#[ignore = "requires LILY_INKLING2_GGUF with F32 loop controllers"]
fn inkling2_repacked_controllers_replay_f32_logits() -> Result<()> {
    use crate::engine::{Draw, LanguageModel, LoadOptions, Prefill, ScratchApi};
    use crate::kernels::sample::SamplingParams;

    let path = std::env::var("LILY_INKLING2_GGUF")?;
    crate::instance::acquire()?;
    let logits = |repack: bool| -> Result<Vec<Vec<u8>>> {
        // SAFETY: single-threaded here; the loader reads it once a load.
        unsafe { std::env::set_var(ENV, if repack { "1" } else { "0" }) };
        let ctx = MetalContext::new()?;
        let model = <crate::inkling2::Inkling2Model as LanguageModel>::load(
            &ctx,
            path.as_ref(),
            &LoadOptions::default(),
        )?;
        let repacked = model
            .layers
            .iter()
            .any(|l| l.loop_core.as_ref().is_some_and(|lc| lc.bf16_from_f32));
        ensure!(repacked == repack, "repack {repack} but layers say {repacked}");
        let mut state = model.new_state(&ctx, 64)?;
        let mut sc = model.new_scratch_with_capacity(&ctx, 64)?;
        let params = SamplingParams::greedy();
        let vocab = model.vocab_size();
        let ids: Vec<u32> =
            (0..40).map(|i| ((i * 7919 + 1000) % vocab) as u32).collect();
        let mut out = Vec::new();
        for chunk in [&ids[..37], &ids[37..38], &ids[38..39], &ids[39..]] {
            sc.begin_request();
            model.prefill(
                &ctx,
                &mut state,
                &mut sc,
                chunk,
                Some(Draw { params: &params, step: 0 }),
            )?;
            out.push(sc.logits().contents()[..vocab * 4].to_vec());
        }
        Ok(out)
    };
    let f32_logits = logits(false)?;
    let bf16_logits = logits(true)?;
    for (i, (a, b)) in f32_logits.iter().zip(&bf16_logits).enumerate() {
        assert!(a == b, "logits of step {i} differ");
    }
    Ok(())
}
