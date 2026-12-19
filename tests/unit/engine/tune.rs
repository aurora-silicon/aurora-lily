use super::*;

#[test]
fn stable_ratios_win_and_only_valid_measurements_can_override_defaults() {
    let mut p = Pairs([[100; 6], [120; 6]]);
    let c = p.cost(5).unwrap();
    assert_eq!(c.first, 1.);
    assert_eq!(c.marginal, 0.05);
    assert!(p.cost(1).is_none());
    assert_eq!(p.faster(), Some(0));
    p.0[1] = [95, 99, 96, 99, 90, 96];
    assert_eq!(p.faster(), None);
    p.0[1] = [91, 92, 90, 92, 94, 150];
    assert_eq!(p.faster(), Some(1));
    p.0[1] = [99, 101, 165, 166, 168, 170];
    assert!(p.cost(5).is_none());
    p.0[1][0] = 0;
    assert!(p.faster().is_none());
    assert!(p.cost(5).is_none());
}

#[test]
fn probe_warms_both_then_alternates_without_retaining_the_warmup() {
    let mut order = vec![];
    let p = Pairs::measure(|i| {
        order.push(i);
        Ok(order.len() as u64)
    })
    .unwrap();
    assert_eq!(order, [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]);
    assert_eq!(p.0[0], [4, 5, 8, 9, 12, 13]);
}

#[test]
fn cache_hit_skips_probe_and_invalid_samples_are_replaced() {
    let dir = std::env::temp_dir().join(format!("lily-probe-{}", std::process::id()));
    let c = Cache { dir: dir.clone(), key: "test".into() };
    fs::create_dir(&dir).unwrap();
    c.paired("shape", || Ok(Pairs([[100; 6]; 2]))).unwrap();
    let hit = c.paired("shape", || panic!("reran probe")).unwrap();
    assert_eq!(hit.0[0], [100; 6]);
    c.save("test-shape.json", &Pairs([[0; 6]; 2]));
    let replaced = c.paired("shape", || Ok(Pairs([[120; 6]; 2]))).unwrap();
    assert_eq!(replaced.0[0], [120; 6]);
    fs::remove_dir_all(dir).unwrap();
}

/// Use the real Q5_K dispatches and GGUF reader. Only finite, bit-identical
/// single and paired outputs survive all nine probe pairs. Either kernel
/// can win, or they can tie. A second load must reuse those exact samples.
#[test]
#[ignore = "requires Vulkan with LILY_G16_KERNELS=0 and built-in shaders"]
fn gguf_kernel_probe_reuses_measured_shapes() -> Result<()> {
    use crate::{fixtures::with_gguf_table, gguf::GgmlType};
    use GgmlType::{Q4K, Q5K};
    use anyhow::ensure;
    use rand::{RngCore, SeedableRng, rngs::StdRng};
    use std::os::unix::fs::{FileExt, MetadataExt};

    ensure!(
        env::var("LILY_G16_KERNELS").as_deref() == Ok("0")
            && env::var_os("LILY_GEMV_PROFILE").is_none()
            && env::var_os("LILY_VK_SHADER_DIR").is_none(),
        "set LILY_G16_KERNELS=0 and unset LILY_GEMV_PROFILE and LILY_VK_SHADER_DIR"
    );
    let mut ctx = MetalContext::new_with_profile(false)?;
    ensure!(!ctx.g16(), "G16 bypasses the Q5_K candidates");
    let table = [
        ("a".into(), vec![4096, 2816], Q5K),
        ("b".into(), vec![4096, 4096], Q5K),
        ("duplicate".into(), vec![4096, 2816], Q5K),
        ("other".into(), vec![2048, 64], Q4K),
        ("short".into(), vec![768, 128], Q5K),
        ("odd".into(), vec![1024, 63], Q5K),
        ("experts".into(), vec![1024, 256, 4], Q5K),
        ("oversize".into(), vec![2816, 262144], Q5K),
    ];
    with_gguf_table("probe", &table, |g, file| {
        let mut rng = StdRng::seed_from_u64(197);
        for t in &g.tensors[..2] {
            let mut raw = vec![0; t.bytes as usize];
            rng.fill_bytes(&mut raw);
            for b in raw.chunks_exact_mut(Q5K.block_bytes()) {
                b[..2].copy_from_slice(&half::f16::from_f32(1. / 256.).to_le_bytes());
                b[2..4].copy_from_slice(&half::f16::from_f32(1. / 128.).to_le_bytes());
            }
            file.write_all_at(&raw, t.offset)?;
        }
        let cache = Cache { dir: g.path.with_extension("cache"), key: "test".into() };
        cache.kernels(&mut ctx, &g.path)?;
        let path = cache.dir.join("test-gemv.json");
        let inode = fs::metadata(&path)?.ino();
        let samples = fs::read(&path)?;
        let profile = Profile::parse(&samples, &ctx.gemv_fingerprint())?;
        let shapes: Vec<_> = profile.samples.iter().map(|s| (s.rows, s.cols)).collect();
        ensure!(shapes == [(2816, 4096), (4096, 4096)], "measured {shapes:?}");
        let choices = profile.choices();
        for load in 0..2 {
            if load == 1 {
                cache.kernels(&mut ctx, &g.path)?;
                ensure!(fs::metadata(&path)?.ino() == inode, "reran GEMV probe");
                ensure!(fs::read(&path)? == samples, "changed GEMV samples");
            }
            let applied = ctx
                .gemv_profile
                .take()
                .ok_or_else(|| anyhow::anyhow!("missing GEMV profile"))?;
            for &(rows, cols) in &shapes {
                ensure!(
                    applied.choice(Q5K, rows, cols) == choices.choice(Q5K, rows, cols),
                    "incorrect kernel for {rows} x {cols}"
                );
            }
        }
        Ok(())
    })
}

#[test]
fn ane_changes_only_for_clear_wins_or_losses() -> Result<()> {
    assert_eq!(ane_cutoff(512, 1024, |_| Ok(None))?, 512);
    assert_eq!(ane_cutoff(512, 1024, |_| Ok(Some(1)))?, 256);
    assert_eq!(ane_cutoff(512, 1024, |_| Ok(Some(0)))?, 1025);
    assert_eq!(ane_cutoff(32, 128, |rows| Ok(Some(usize::from(rows > 32))))?, 128);
    assert_eq!(ane_cutoff(32, 128, |_| Ok(Some(1)))?, 32);
    Ok(())
}
