use super::*;
use crate::ane::{DRM_ANE_CHIP_H16, build_sections_from_hwx};
use crate::cpu_ref;

#[test]
fn dense_ane_budget_includes_staging_split_and_replay_peak() {
    // Qwen3.5-9B at the M4 shared-surface width. This layer can use Q4_K
    // for the GPU slice, but a Q8_0 layer needs a larger reservation.
    let (m, h, gpu) = (512, 4096, 2048);
    let scratch = dense_ffn_scratch(m, h, gpu);
    assert_eq!(scratch, 26 << 20);
    assert_eq!(dense_ffn_scratch(m, h, 0), 16 << 20);
    let peak = load::ProgramShape::gated(m, h, 10240).peak(AneQuant::Int4, false);
    let slice = 4096 * 8 * 144;
    let mut budget = load::LoadBudget::new(Some(scratch + slice + peak));
    assert!(budget.reserve(scratch));
    assert!(!admit_dense_ffn(&mut budget, peak, GgmlType::Q8_0, h, gpu).unwrap());
    assert!(!admit_dense_ffn(&mut budget, peak + 1, GgmlType::Q4K, h, gpu).unwrap());
    assert_eq!(budget.resident_bytes, scratch);
    assert!(admit_dense_ffn(&mut budget, peak, GgmlType::Q4K, h, gpu).unwrap());
    assert!(budget.reserve(peak));
    assert!(!budget.fits(1));
}

#[test]
fn dense_ane_stops_only_for_allocation_errors() {
    let ioctl = |code| {
        anyhow::Error::from(std::io::Error::from_raw_os_error(code))
            .context("DRM_IOCTL_ANE_H16_LOAD")
    };
    assert!(dense_out_of_memory(&ioctl(libc::ENOMEM)));
    assert!(!dense_out_of_memory(&ioctl(libc::EINVAL)));
}

#[test]
fn pack_swiglu_unpack_roundtrip_matches_f32_reference() {
    let m = 19;
    let hidden = 8;
    let ff = 12;
    let stride = surface_row_stride(32);

    let x: Vec<f32> =
        (0..m * hidden).map(|i| ((i as f32) * 0.13 - 2.0).sin()).collect();
    let mut in_surf = vec![0u8; hidden * stride];
    pack_f32_to_fp16_surface(&x, m, hidden, stride, &mut in_surf).unwrap();

    let mut x_rt = vec![0.0f32; m * hidden];
    unpack_fp16_surface_to_f32(&in_surf, stride, m, hidden, &mut x_rt).unwrap();
    for (a, b) in x.iter().zip(&x_rt) {
        assert!((a - b).abs() < 2e-3, "pack/unpack mismatch: {a} vs {b}");
    }

    // Fused [gate; up] surface (2*ff channels) -> SwiGLU -> down_in (ff channels)
    let gu_vals: Vec<f32> =
        (0..m * 2 * ff).map(|i| ((i as f32) * 0.07 - 1.0).cos() * 1.5).collect();
    let mut gu_surf = vec![0u8; 2 * ff * stride];
    pack_f32_to_fp16_surface(&gu_vals, m, 2 * ff, stride, &mut gu_surf).unwrap();

    let mut down_in = vec![0u8; ff * stride];
    fused_swiglu_fp16_surfaces(
        &gu_surf,
        stride,
        &gu_surf,
        stride,
        ff,
        m,
        ff,
        stride,
        &mut down_in,
    )
    .unwrap();

    let mut got = vec![0.0f32; m * ff];
    unpack_fp16_surface_to_f32(&down_in, stride, m, ff, &mut got).unwrap();
    for r in 0..m {
        for c in 0..ff {
            let g = f16::from_f32(gu_vals[r * 2 * ff + c]).to_f32();
            let u = f16::from_f32(gu_vals[r * 2 * ff + ff + c]).to_f32();
            let want = (g / (1.0 + (-g).exp())) * u;
            let actual = got[r * ff + c];
            assert!(
                (want - actual).abs() < 3e-3,
                "swiglu[{r},{c}]: want {want}, got {actual}"
            );
        }
    }
}

#[test]
fn unpack_slice_matches_cpu_ref() {
    let m = 23;
    let c0 = 13;
    let c1 = 7;
    let c2 = 11;
    let total = c0 + c1 + c2;
    let stride = surface_row_stride(32);
    let stride_u16 = stride / 2;

    let src: Vec<f32> =
        (0..m * total).map(|i| ((i as f32) * 0.19 - 0.5).sin() * 2.0).collect();
    let mut surf = vec![0u8; total * stride];
    pack_f32_to_fp16_surface(&src, m, total, stride, &mut surf).unwrap();

    let ref_u16 = cpu_ref::ane_pack_f32_to_f16(&src, m, total, stride_u16);
    for (off, width) in [(0, c0), (c0, c1), (c0 + c1, c2)] {
        let mut got = vec![0.0f32; m * width];
        unpack_fp16_surface_slice_to_f32(&surf, stride, off, m, width, &mut got)
            .unwrap();
        let want = cpu_ref::ane_unpack_f16_to_f32(&ref_u16, stride_u16, off, m, width);
        assert_eq!(got, want, "slice [{off}..{}) mismatch", off + width);
    }
}

#[test]
fn prefill_env_parsing() {
    assert_eq!(parse_prefill_env(None, None), None);
    assert_eq!(parse_prefill_env(Some("0"), None), None);
    assert_eq!(parse_prefill_env(Some("off"), Some("1")), None);
    assert_eq!(
        parse_prefill_env(Some("1"), None),
        Some(AnePrefillConfig { quant: AneQuant::Int4, enable_mixer: false })
    );
    assert_eq!(
        parse_prefill_env(Some("int8"), Some("1")),
        Some(AnePrefillConfig { quant: AneQuant::Int8, enable_mixer: true })
    );
    assert_eq!(
        parse_prefill_env(Some("all"), None),
        Some(AnePrefillConfig { quant: AneQuant::Int4, enable_mixer: true })
    );
    assert_eq!(
        parse_prefill_env(Some("all:int8"), None),
        Some(AnePrefillConfig { quant: AneQuant::Int8, enable_mixer: true })
    );
    assert_eq!(
        parse_prefill_env(Some("all:fp16"), None),
        Some(AnePrefillConfig { quant: AneQuant::Fp16, enable_mixer: true })
    );
    assert_eq!(
        parse_prefill_env(Some("all"), Some("0")),
        Some(AnePrefillConfig { quant: AneQuant::Int4, enable_mixer: false })
    );
}

#[test]
fn qwen35_4b_fused_gate_up_int4_compiles_for_h16() {
    // Verify Qwen3.5-4B's exact fused [gate; up] shape (256 x 2560 -> 18432)
    // compiles cleanly in native INT4 for H16 and builds valid LOAD sections.
    let (m, k, n) = (256, 2560, 18432);
    let codes = vec![1i8; n * k];
    let scales = vec![0.01f32; n];
    let compiled =
        compile_linear_int4(DRM_ANE_CHIP_H16, m, k, n, &codes, &scales, None).unwrap();
    assert!(compiled.hwx.len() < 32 * 1024 * 1024, "unexpectedly large int4 HWX");
    let sections = build_sections_from_hwx(&compiled.hwx).unwrap();
    assert!(sections.operation.len() == 0x410);
}

#[test]
fn qwen35_4b_mixer_projections_int4_compile_for_h16() {
    // Qwen3.5-4B mixer shapes at chunk_m=256:
    // - GDN fused [qkv; gate]: 256 x 2560 -> 8192 + 4096 = 12288
    // - GDN ssm_out & Attn o:  256 x 4096 -> 2560
    // - Attn fused [q; k; v]:  256 x 2560 -> 8192 + 1024 + 1024 = 10240
    for &(label, m, k, n) in &[
        ("gdn_qkv_gate", 256usize, 2560usize, 12288usize),
        ("mixer_out", 256, 4096, 2560),
        ("attn_qkv", 256, 2560, 10240),
    ] {
        let codes = vec![1i8; n * k];
        let scales = vec![0.01f32; n];
        let compiled =
            compile_linear_int4(DRM_ANE_CHIP_H16, m, k, n, &codes, &scales, None)
                .unwrap_or_else(|e| panic!("compile {label} failed: {e:#}"));
        let sections = build_sections_from_hwx(&compiled.hwx)
            .unwrap_or_else(|e| panic!("sections {label} failed: {e:#}"));
        assert_eq!(sections.operation.len(), 0x410, "{label} operation section size");
    }
}

#[test]
fn gelu_erf_fp16_surface_matches_cpu_ref() {
    let m = 21;
    let c = 17;
    let stride = surface_row_stride(32);
    let stride_u16 = stride / 2;
    let x: Vec<f32> =
        (0..m * c).map(|i| ((i as f32) * 0.17 - 1.1).sin() * 3.0).collect();
    let mut in_surf = vec![0u8; c * stride];
    pack_f32_to_fp16_surface(&x, m, c, stride, &mut in_surf).unwrap();
    let mut out_surf = vec![0u8; c * stride];
    gelu_erf_fp16_surfaces(&in_surf, stride, m, c, stride, &mut out_surf).unwrap();

    let mut got = vec![0.0f32; m * c];
    unpack_fp16_surface_to_f32(&out_surf, stride, m, c, &mut got).unwrap();
    let ref_in = cpu_ref::ane_pack_f32_to_f16(&x, m, c, stride_u16);
    let ref_mid = cpu_ref::ane_gelu_erf_f16(&ref_in, stride_u16, m, c, stride_u16);
    let want = cpu_ref::ane_unpack_f16_to_f32(&ref_mid, stride_u16, 0, m, c);
    cpu_ref::assert_close(&got, &want, 1e-4, 1e-4);
}

#[test]
fn inkling2_vision_shapes_compile_fp16_with_bias_for_h16() {
    // Inkling 2 Mini ViT shapes (hidden=1024, ff=4096, merged=4096, proj=2304):
    for &(label, m, k, n, with_bias) in &[
        ("vit_qkv", 256usize, 1024usize, 3072usize, true),
        ("vit_wo", 256, 1024, 1024, true),
        ("vit_ff_up", 256, 1024, 4096, true),
        ("vit_ff_down", 256, 4096, 1024, true),
        ("proj_mm1", 256, 4096, 4096, false),
        ("proj_mm2", 256, 4096, 2304, false),
    ] {
        let w = vec![0.01f32; n * k];
        let b = with_bias.then(|| vec![0.02f32; n]);
        let hwx = compile_weights_with_bias(
            DRM_ANE_CHIP_H16,
            AneQuant::Fp16,
            m,
            k,
            n,
            &w,
            b.as_deref(),
        )
        .unwrap_or_else(|e| panic!("compile {label} failed: {e:#}"));
        let sections = build_sections_from_hwx(&hwx)
            .unwrap_or_else(|e| panic!("sections {label} failed: {e:#}"));
        assert_eq!(sections.operation.len(), 0x410, "{label} operation section size");
    }
}

#[test]
fn resolve_prefill_config_auto_enables_and_respects_overrides() {
    // Unset env auto-enables `all:int4` when hardware supports zero-copy ANE.
    assert_eq!(
        resolve_prefill_config(None, None, true),
        Some(AnePrefillConfig { quant: AneQuant::Int4, enable_mixer: true })
    );
    assert_eq!(
        resolve_prefill_config(None, Some("0"), true),
        Some(AnePrefillConfig { quant: AneQuant::Int4, enable_mixer: false })
    );
    assert_eq!(resolve_prefill_config(None, None, false), None);

    // Explicit env disables even when hardware supports auto-enable.
    assert_eq!(resolve_prefill_config(Some("0"), None, true), None);
    assert_eq!(resolve_prefill_config(Some("off"), None, true), None);

    // Explicit env selects quant/mode regardless of `auto_supported`.
    assert_eq!(
        resolve_prefill_config(Some("int8"), None, false),
        Some(AnePrefillConfig { quant: AneQuant::Int8, enable_mixer: false })
    );
    assert_eq!(
        resolve_prefill_config(Some("all:int8"), None, true),
        Some(AnePrefillConfig { quant: AneQuant::Int8, enable_mixer: true })
    );

    // Caller-chosen default quant applies to auto-enable and unquantized tokens,
    // while explicit `f16`/`fp16`/`int4`/`int8` aliases are preserved verbatim.
    assert_eq!(
        resolve_prefill_config_with_default(None, None, true, AneQuant::Int8),
        Some(AnePrefillConfig { quant: AneQuant::Int8, enable_mixer: true })
    );
    assert_eq!(
        resolve_prefill_config_with_default(Some("all"), None, true, AneQuant::Int8),
        Some(AnePrefillConfig { quant: AneQuant::Int8, enable_mixer: true })
    );
    assert_eq!(
        resolve_prefill_config_with_default(
            Some("all:f16"),
            None,
            true,
            AneQuant::Int8
        ),
        Some(AnePrefillConfig { quant: AneQuant::Fp16, enable_mixer: true })
    );
    assert_eq!(
        resolve_prefill_config_with_default(Some("f16"), None, true, AneQuant::Int8),
        Some(AnePrefillConfig { quant: AneQuant::Fp16, enable_mixer: false })
    );
    assert_eq!(
        resolve_prefill_config_with_default(
            Some("all:int4"),
            None,
            true,
            AneQuant::Int8
        ),
        Some(AnePrefillConfig { quant: AneQuant::Int4, enable_mixer: true })
    );
}

#[test]
fn resident_byte_estimates_track_compiled_hwx_kernel_footprint() {
    use crate::ane::{
        build_sections_from_hwx, hwx_kernel_resident_bytes,
        hwx_kernel_resident_bytes_for, hwx_kernel_resident_bytes_with_options,
    };

    // Single linear projection across Int4 / Int8 / Fp16 (representative Inkling2/Qwen4 shape).
    let (m, k, n) = (512usize, 1024usize, 2048usize);
    let lin_io_bytes = (surface_alloc_bytes(k, m) + surface_alloc_bytes(n, m)) as u64;
    let w = vec![0.01f32; n * k];
    for quant in [AneQuant::Int4, AneQuant::Int8, AneQuant::Fp16] {
        let hwx = compile_weights_with_bias(DRM_ANE_CHIP_H16, quant, m, k, n, &w, None)
            .expect("compile linear");
        let sections = build_sections_from_hwx(&hwx).expect("sections");
        assert_eq!(h16_load_transient_hwx_bytes(hwx.len(), true), 0);
        assert_eq!(
            h16_load_transient_hwx_bytes(hwx.len(), false),
            (hwx.len() as u64).next_multiple_of(16384)
        );
        for retain_snapshot in [true, false] {
            let actual = hwx_kernel_resident_bytes_for(&hwx, &sections, retain_snapshot)
                .expect("resident") as u64;
            if retain_snapshot {
                assert_eq!(
                    actual,
                    hwx_kernel_resident_bytes(&hwx, &sections).expect("resident")
                        as u64
                );
            }
            let est = estimate_linear_resident_bytes_with_snapshot(
                quant,
                k,
                n,
                m,
                retain_snapshot,
            );
            let diff = est.abs_diff(actual);
            assert!(
                diff * 10 <= actual,
                "linear {quant:?} (retain_snapshot={retain_snapshot}) estimate {est} drifted >10% from actual {actual}"
            );

            // External-surface mode excludes both __FVMLIB surfaces from per-program
            // kernel resident bytes and pre-compile estimates.
            let actual_ext = hwx_kernel_resident_bytes_with_options(
                &hwx,
                &sections,
                retain_snapshot,
                Some(&[10, 11]),
            )
            .expect("resident ext") as u64;
            assert_eq!(actual - actual_ext, lin_io_bytes);
            let est_ext = estimate_linear_resident_bytes_for(
                quant,
                k,
                n,
                m,
                retain_snapshot,
                false,
            );
            assert_eq!(est - est_ext, lin_io_bytes);
            let diff_ext = est_ext.abs_diff(actual_ext);
            assert!(
                diff_ext * 10 <= actual_ext,
                "linear ext {quant:?} (retain_snapshot={retain_snapshot}) estimate {est_ext} drifted >10% from actual {actual_ext}"
            );
        }
    }

    // Fused SwiGLU FFN subgraph across Int4 / Int8 (Qwen4 shared-expert shape).
    let (m, h, ff) = (512usize, 1024usize, 512usize);
    let ffn_io_bytes = (surface_alloc_bytes(h, m) * 2) as u64;
    let g = vec![0.01f32; ff * h];
    let u = vec![0.02f32; ff * h];
    let d = vec![0.01f32; h * ff];
    for quant in [AneQuant::Int4, AneQuant::Int8] {
        let hwx =
            compile_swiglu_ffn_weights(DRM_ANE_CHIP_H16, quant, m, h, ff, &g, &u, &d)
                .expect("compile swiglu");
        let sections = build_sections_from_hwx(&hwx).expect("sections");
        for retain_snapshot in [true, false] {
            let actual = hwx_kernel_resident_bytes_for(&hwx, &sections, retain_snapshot)
                .expect("resident") as u64;
            let est = estimate_gated_ffn_resident_bytes_with_snapshot(
                quant,
                h,
                ff,
                m,
                retain_snapshot,
            );
            let diff = est.abs_diff(actual);
            assert!(
                diff * 10 <= actual,
                "swiglu {quant:?} (retain_snapshot={retain_snapshot}) estimate {est} drifted >10% from actual {actual}"
            );

            // External-surface mode excludes only the 2 I/O surfaces while keeping
            // the per-program __DATA,__bss intermediate scratch.
            let actual_ext = hwx_kernel_resident_bytes_with_options(
                &hwx,
                &sections,
                retain_snapshot,
                Some(&[10, 11]),
            )
            .expect("resident ext") as u64;
            assert_eq!(actual - actual_ext, ffn_io_bytes);
            let est_ext = estimate_gated_ffn_resident_bytes_for(
                quant,
                h,
                ff,
                m,
                retain_snapshot,
                false,
            );
            assert_eq!(est - est_ext, ffn_io_bytes);
            let diff_ext = est_ext.abs_diff(actual_ext);
            assert!(
                diff_ext * 10 <= actual_ext,
                "swiglu ext {quant:?} (retain_snapshot={retain_snapshot}) estimate {est_ext} drifted >10% from actual {actual_ext}"
            );
        }
    }

    // Fused GeGLU FFN subgraph (Gemma 4 dense shared MLP shape) compiles cleanly
    // across Int4 / Int8 and matches the same resident-byte estimator.
    for quant in [AneQuant::Int4, AneQuant::Int8] {
        let hwx =
            compile_geglu_ffn_weights(DRM_ANE_CHIP_H16, quant, m, h, ff, &g, &u, &d)
                .expect("compile geglu");
        let sections = build_sections_from_hwx(&hwx).expect("sections");
        for retain_snapshot in [true, false] {
            let actual = hwx_kernel_resident_bytes_for(&hwx, &sections, retain_snapshot)
                .expect("resident") as u64;
            let est = estimate_gated_ffn_resident_bytes_with_snapshot(
                quant,
                h,
                ff,
                m,
                retain_snapshot,
            );
            let diff = est.abs_diff(actual);
            assert!(
                diff * 10 <= actual,
                "geglu {quant:?} (retain_snapshot={retain_snapshot}) estimate {est} drifted >10% from actual {actual}"
            );
            let actual_ext = hwx_kernel_resident_bytes_with_options(
                &hwx,
                &sections,
                retain_snapshot,
                Some(&[10, 11]),
            )
            .expect("resident ext") as u64;
            assert_eq!(actual - actual_ext, ffn_io_bytes);
            let est_ext = estimate_gated_ffn_resident_bytes_for(
                quant,
                h,
                ff,
                m,
                retain_snapshot,
                false,
            );
            assert_eq!(est - est_ext, ffn_io_bytes);
            let diff_ext = est_ext.abs_diff(actual_ext);
            assert!(
                diff_ext * 10 <= actual_ext,
                "geglu ext {quant:?} (retain_snapshot={retain_snapshot}) estimate {est_ext} drifted >10% from actual {actual_ext}"
            );
        }
    }
}

#[test]
fn ane_kick_handle_drop_quarantines_only_when_unconsumed() {
    let flag_unconsumed = Arc::new(AtomicBool::new(false));
    {
        let _handle = AneKickHandle {
            m: 64,
            sem_slot: 0,
            quarantine: Some(flag_unconsumed.clone()),
        };
    }
    assert!(
        flag_unconsumed.load(Ordering::Acquire),
        "dropping an unconsumed AneKickHandle must quarantine its program/pool"
    );

    let flag_disarmed = Arc::new(AtomicBool::new(false));
    {
        let mut handle = AneKickHandle {
            m: 64,
            sem_slot: 1,
            quarantine: Some(flag_disarmed.clone()),
        };
        handle.disarm();
    }
    assert!(
        !flag_disarmed.load(Ordering::Acquire),
        "dropping a disarmed AneKickHandle must not quarantine its program/pool"
    );
}

#[test]
fn ane_kick_handle_transfer_to_pass_quarantines_only_on_abandon() {
    let Ok(ctx) = MetalContext::new() else {
        return;
    };

    // Case 1: handle transferred onto a ComputePass that is dropped unsubmitted
    // must quarantine its program/pool via ComputePass::on_abandon.
    let flag_abandoned = Arc::new(AtomicBool::new(false));
    {
        let pass = ctx.begin().expect("begin abandoned pass");
        let mut handle = AneKickHandle {
            m: 64,
            sem_slot: 0,
            quarantine: Some(flag_abandoned.clone()),
        };
        handle.transfer_to_pass(&pass);
        drop(handle);
        assert!(
            !flag_abandoned.load(Ordering::Acquire),
            "dropping a transferred AneKickHandle must not quarantine while pass is live"
        );
        // Drop `pass` without committing.
    }
    assert!(
        flag_abandoned.load(Ordering::Acquire),
        "dropping an unsubmitted ComputePass with a transferred handle must quarantine"
    );

    // Case 2: handle transferred onto a ComputePass that commits cleanly must
    // disarm on submission and never quarantine.
    let flag_committed = Arc::new(AtomicBool::new(false));
    {
        let pass = ctx.begin().expect("begin committed pass");
        let mut handle = AneKickHandle {
            m: 64,
            sem_slot: 1,
            quarantine: Some(flag_committed.clone()),
        };
        handle.transfer_to_pass(&pass);
        drop(handle);
        pass.commit_wait().expect("commit pass");
    }
    assert!(
        !flag_committed.load(Ordering::Acquire),
        "committing a ComputePass with a transferred handle must not quarantine"
    );
}

#[test]
fn drain_ane_fence_and_pending_ring_drop_quarantine_only_failed_fences() {
    use std::os::fd::FromRawFd;

    let make_readable_pipe_fd = || -> OwnedFd {
        let mut fds = [0i32; 2];
        // SAFETY: valid 2-int array for `pipe2`.
        assert_eq!(unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) }, 0);
        let byte = [1u8];
        // SAFETY: valid write end fd.
        assert_eq!(unsafe { libc::write(fds[1], byte.as_ptr().cast(), byte.len()) }, 1);
        // SAFETY: valid write end fd.
        unsafe { libc::close(fds[1]) };
        // SAFETY: `fds[0]` is a newly created owned fd.
        unsafe { OwnedFd::from_raw_fd(fds[0]) }
    };

    // Pure `drain_ane_fence_with` checks: Ok leaves flag clear; Err quarantines.
    let flag_ok = Arc::new(AtomicBool::new(false));
    drain_ane_fence_with(
        TrackedAneFence { fd: make_readable_pipe_fd(), quarantine: flag_ok.clone() },
        |_| Ok(()),
    )
    .expect("healthy fence drain");
    assert!(
        !flag_ok.load(Ordering::Acquire),
        "healthy fence drain must not quarantine"
    );

    let flag_err = Arc::new(AtomicBool::new(false));
    assert!(
        drain_ane_fence_with(
            TrackedAneFence {
                fd: make_readable_pipe_fd(),
                quarantine: flag_err.clone(),
            },
            |_| Err(anyhow!("ANE sync_file signaled error")),
        )
        .is_err()
    );
    assert!(
        flag_err.load(Ordering::Acquire),
        "failed fence drain must quarantine even when fence signaled with an error"
    );

    // `PendingRing::drop()` quarantines a fence whose `sync_file_wait_and_check`
    // fails (pipe fd returns POLLIN immediately and fails SYNC_IOC_FILE_INFO).
    let flag_drop_err = Arc::new(AtomicBool::new(false));
    {
        let mut ring = PendingRing::new(DEFAULT_PENDING_RING);
        ring.ane_fences.push_back(TrackedAneFence {
            fd: make_readable_pipe_fd(),
            quarantine: flag_drop_err.clone(),
        });
    }
    assert!(
        flag_drop_err.load(Ordering::Acquire),
        "PendingRing::drop must quarantine a fence that fails to drain"
    );

    // When Vulkan supports `sync_file_export`, verify `PendingRing::drop()` does
    // NOT quarantine a healthy signaled `sync_file` fence left in the ring.
    if let Ok(ctx) = MetalContext::new()
        && ctx.external_interop_caps().sync_file_export
    {
        let sem = ctx
            .new_external_semaphore_sync_file()
            .expect("external sync_file semaphore");
        let pass = ctx.begin().expect("begin signal pass");
        pass.signal_external_semaphore(&sem).expect("signal external semaphore");
        let pending = pass.commit().expect("commit signal pass");
        pending.wait_submitted().expect("wait submitted");
        let sync_fd = sem.export_sync_file().expect("export sync_file");
        pending.wait().expect("wait signal pass");
        if let Some(fd) = sync_fd {
            let flag_drop_ok = Arc::new(AtomicBool::new(false));
            {
                let mut ring = PendingRing::new(DEFAULT_PENDING_RING);
                ring.ane_fences.push_back(TrackedAneFence {
                    fd,
                    quarantine: flag_drop_ok.clone(),
                });
            }
            assert!(
                !flag_drop_ok.load(Ordering::Acquire),
                "PendingRing::drop must not quarantine a healthy signaled fence"
            );
        }
    }
}

fn h17_device() -> Result<crate::ane::AneDeviceInfo> {
    use crate::ane::DRM_ANE_CHIP_H17;

    crate::instance::acquire()?;
    probe_devices()?
        .into_iter()
        .find(|d| {
            d.chip_family == DRM_ANE_CHIP_H17
                && d.drm_minor >= 3
                && d.supports_h16_dmabuf_sync()
                && d.wedged != Some(true)
        })
        .context("H17 with extended LOAD unavailable")
}

#[test]
#[ignore = "requires H17 ANE with extended LOAD and Vulkan DMA-BUF sync"]
fn h17_projection_group_matches_packed() -> Result<()> {
    use crate::ane_hwx::Fp16Projection;
    use group::ProjectionGroup;

    let dev = h17_device()?;
    let ctx = MetalContext::new()?;
    let (m, k) = (64, 64);
    let widths = [64, 128, 96, 32];
    let n = widths.iter().sum::<usize>();
    // Shift channels so that a surface swap, stale chunk or offset error
    // cannot accidentally reproduce the expected result.
    let mut weights = vec![0u16; k * n];
    for c in 0..n {
        weights[c * k + (3 * c + c / k) % k] = f16::ONE.to_bits();
    }
    let packed = compile_linear_fp16(dev.chip_family, m, k, n, &weights, None)?;
    let mut baseline =
        AneLinear::load_hwx(&ctx, &dev.path, &packed.hwx, m, k, n, true)?;
    let compile = |inputs: &[usize]| {
        let mut offset = 0;
        let projections: Vec<_> = widths
            .iter()
            .enumerate()
            .map(|(i, &channels)| {
                let start = offset;
                offset += channels * k;
                Fp16Projection {
                    input: i % inputs.len(),
                    channels,
                    weights: &weights[start..offset],
                    bias: None,
                }
            })
            .collect();
        ProjectionGroup::compile(&ctx, &dev, m, inputs, &projections)
    };
    let mut shared = compile(&[k])?;
    let mut distinct = compile(&[k, k])?;
    let mut ring = PendingRing::new(DEFAULT_PENDING_RING);
    for rep in 0..SEM_RING_SLOTS + 1 {
        let rows = if rep % 2 == 0 { m } else { 19 };
        let values = |i: usize, input: usize| {
            ((i * 17 + rep * 71 + input * 251) % 1019 + 1) as f32 / 1024.
        };
        let tensor = |input| {
            let v: Vec<_> = (0..rows * k).map(|i| values(i, input)).collect();
            Tensor::from_f32(&ctx, &v, &[rows, k])
        };
        let a = tensor(0)?;
        let b = tensor(1)?;
        let outputs: Vec<_> = widths
            .iter()
            .map(|&width| Tensor::zeros(&ctx, &[rows, width], DType::F32))
            .collect::<Result<_>>()?;
        let dest: Vec<_> = outputs.iter().zip(widths).collect();
        let reference = Tensor::zeros(&ctx, &[rows, n], DType::F32)?;
        let (pass, handle) = baseline.kick_f32(
            &ctx,
            ctx.begin()?,
            &mut ring,
            MetalContext::begin,
            &a,
            rows,
        )?;
        baseline.finish_f32(&ctx, &pass, &reference, handle)?;
        pass.commit_wait()?;
        ring.drain()?;
        let reference = reference.to_f32()?;
        for (group, inputs) in
            [(&mut shared, &[&a][..]), (&mut distinct, &[&a, &b][..])]
        {
            let (pass, handle) =
                group.kick_f32(&ctx, ctx.begin()?, &mut ring, inputs, rows)?;
            group.finish_f32(&ctx, &pass, &dest, handle)?;
            pass.commit_wait()?;
            ring.drain()?;
            let mut offset = 0;
            for (i, (dst, width)) in dest.iter().copied().enumerate() {
                for (j, value) in dst.to_f32()?.into_iter().enumerate() {
                    let c = offset + j % width;
                    let r = j / width;
                    let want = values(r * k + (3 * c + c / k) % k, i % inputs.len());
                    assert_eq!(value, want, "rep {rep}, output {i}, element {j}");
                    if inputs.len() == 1 {
                        assert_eq!(value, reference[r * n + c]);
                    }
                }
                offset += width;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "timing only, requires H17 ANE with extended LOAD and Vulkan DMA-BUF sync"]
fn h17_nano_gdp_timing() -> Result<()> {
    use crate::ane_hwx::Fp16Projection;
    use group::ProjectionGroup;

    let dev = h17_device()?;
    let ctx = MetalContext::new()?;
    let (m, k) = (1024, 3072);
    let widths = [3072, 9216, 4608, 1536];
    let n = widths.iter().sum::<usize>();
    // Exercise complete GDP task streams at production widths, including
    // pack, fences and unpack. This deliberately excludes overlapping MoE.
    let weights: Vec<_> = (0..n * k)
        .map(|i| {
            let x = ((i as u32).wrapping_mul(2654435769) >> 24) as f32;
            f16::from_f32((x - 128.) / 4096.).to_bits()
        })
        .collect();
    let input: Vec<_> =
        (0..m * k).map(|i| ((i * 71 % 1019) as f32 - 509.) / 512.).collect();
    let x = Tensor::from_f32(&ctx, &input, &[m, k])?;
    let mut linear = {
        let packed = compile_linear_fp16(dev.chip_family, m, k, n, &weights, None)?;
        AneLinear::load_hwx(&ctx, &dev.path, &packed.hwx, m, k, n, true)?
    };
    let compile = |widths: &[usize]| {
        let mut offset = 0;
        let projections: Vec<_> = widths
            .iter()
            .map(|&channels| {
                let start = offset;
                offset += channels * k;
                Fp16Projection {
                    input: 0,
                    channels,
                    weights: &weights[start..offset],
                    bias: None,
                }
            })
            .collect();
        ProjectionGroup::compile(&ctx, &dev, m, &[k], &projections)
    };
    let mut groups = [compile(&[n])?, compile(&widths)?];
    let dest: Vec<Vec<_>> = (0..3)
        .map(|_| {
            widths
                .iter()
                .map(|&width| Tensor::zeros(&ctx, &[m, width], DType::F32))
                .collect::<Result<_>>()
        })
        .collect::<Result<_>>()?;
    let mut ring = PendingRing::new(DEFAULT_PENDING_RING);
    let mut run = |mode: usize| -> Result<()> {
        let [q, k, v, g] = dest[mode].as_slice() else { unreachable!() };
        let pass = if mode == 0 {
            let (pass, h) = linear.kick_f32(
                &ctx,
                ctx.begin()?,
                &mut ring,
                MetalContext::begin,
                &x,
                m,
            )?;
            linear.finish_f32_slices(
                &ctx,
                &pass,
                &[(q, 0, 3072), (k, 3072, 9216), (v, 12288, 4608), (g, 16896, 1536)],
                h,
            )?;
            pass
        } else {
            let group = &mut groups[mode - 1];
            let (pass, h) = group.kick_f32(&ctx, ctx.begin()?, &mut ring, &[&x], m)?;
            group.finish_f32(
                &ctx,
                &pass,
                &[(q, 3072), (k, 9216), (v, 4608), (g, 1536)],
                h,
            )?;
            pass
        };
        pass.commit_wait()?;
        ring.drain()
    };
    for mode in 0..3 {
        run(mode)?;
    }
    for (i, reference) in dest[0].iter().enumerate() {
        for candidate in &dest[1..] {
            assert!(
                reference.contents() == candidate[i].contents(),
                "GDP tensor {i} differs"
            );
        }
    }
    eprintln!("Nano GDP {m} rows, {n} channels, packed and multi-output match exactly");
    for order in [[0, 1, 2], [2, 1, 0], [1, 2, 0], [0, 2, 1], [2, 0, 1], [1, 0, 2]] {
        for mode in order {
            let start = Instant::now();
            for _ in 0..4 {
                run(mode)?;
            }
            let us = start.elapsed().as_secs_f64() * 1e6 / 4.;
            eprintln!(
                "Nano GDP {} {us:.1} us/step",
                ["linear", "packed", "multi"][mode]
            );
        }
    }
    Ok(())
}

#[test]
#[ignore]
fn fused_quant_gelu_mlp_silicon_parity_and_bench() -> Result<()> {
    let devs = probe_devices()?;
    let Some(dev) = devs
        .into_iter()
        .find(|d| d.abi_version == DRM_ANE_ABI_V3 && d.wedged != Some(true))
    else {
        eprintln!("no ABI v3 ANE device");
        return Ok(());
    };
    let ctx = MetalContext::new()?;

    // 1. Accuracy parity vs CPU FP32 reference on small shape (Int8 & Int4 with biases)
    {
        let (m, in_c, mid_c, out_c) = (32usize, 64usize, 128usize, 64usize);
        let x: Vec<f32> = (0..m * in_c)
            .map(|i| (((i.wrapping_mul(17) ^ (i >> 3)) % 200) as f32 - 100.0) * 0.015)
            .collect();
        let w_up: Vec<f32> = (0..mid_c * in_c)
            .map(|i| (((i.wrapping_mul(31) ^ (i >> 5)) % 200) as f32 - 100.0) * 0.008)
            .collect();
        let b_up: Vec<f32> =
            (0..mid_c).map(|i| ((i % 19) as f32 - 9.0) * 0.03).collect();
        let w_dn: Vec<f32> = (0..out_c * mid_c)
            .map(|i| (((i.wrapping_mul(13) ^ (i >> 4)) % 200) as f32 - 100.0) * 0.008)
            .collect();
        let b_dn: Vec<f32> =
            (0..out_c).map(|i| ((i % 17) as f32 - 8.0) * 0.02).collect();

        let mut cpu = vec![0.0f32; m * out_c];
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        for row in 0..m {
            let mut mid = vec![0.0f64; mid_c];
            for o in 0..mid_c {
                let mut acc = f64::from(b_up[o]);
                for ci in 0..in_c {
                    acc +=
                        f64::from(x[row * in_c + ci]) * f64::from(w_up[o * in_c + ci]);
                }
                // Abramowitz-Stegun erf matching gelu_erf
                let a = (acc * inv_sqrt2).abs();
                let t = 1.0 / (1.0 + 0.3275911 * a);
                let poly = t
                    * (0.254829592
                        + t * (-0.284496736
                            + t * (1.421413741
                                + t * (-1.453152027 + t * 1.061405429))));
                let erf = (1.0 - poly * (-a * a).exp()).copysign(acc);
                mid[o] = 0.5 * acc * (1.0 + erf);
            }
            for o in 0..out_c {
                let mut acc = f64::from(b_dn[o]);
                for ci in 0..mid_c {
                    acc += mid[ci] * f64::from(w_dn[o * mid_c + ci]);
                }
                cpu[row * out_c + o] = acc as f32;
            }
        }

        let x_t = Tensor::from_f32(&ctx, &x, &[m * in_c])?;
        let y_t = Tensor::zeros(&ctx, &[m * out_c], DType::F32)?;
        for quant in [AneQuant::Fp16, AneQuant::Int8, AneQuant::Int4] {
            let hwx = compile_gelu_mlp_weights(
                dev.chip_family,
                quant,
                m,
                in_c,
                mid_c,
                out_c,
                &w_up,
                Some(&b_up),
                &w_dn,
                Some(&b_dn),
            )?;
            let mut lin = AneLinear::load_hwx(
                &ctx,
                &dev.path,
                &hwx,
                m,
                in_c,
                out_c,
                dev.supports_h16_dmabuf_sync(),
            )?;
            let mut ring = PendingRing::new(DEFAULT_PENDING_RING);
            let p = ctx.begin()?;
            let (p, h) = lin.kick_f32(&ctx, p, &mut ring, |c| c.begin(), &x_t, m)?;
            lin.finish_f32(&ctx, &p, &y_t, h)?;
            p.commit_wait()?;
            ring.wait_all()?;
            let got = y_t.to_f32()?;
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            let mut max_abs = 0.0f32;
            for (&a, &b) in got.iter().zip(&cpu) {
                assert!(a.is_finite(), "{:?}: non-finite", quant);
                max_abs = max_abs.max((a - b).abs());
                dot += f64::from(a) * f64::from(b);
                na += f64::from(a) * f64::from(a);
                nb += f64::from(b) * f64::from(b);
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            eprintln!(
                "fused GELU MLP parity {:?}: cos={cos:.6} max_abs={max_abs:.5} hwx_kb={:.1}",
                quant,
                hwx.len() as f64 / 1024.0
            );
            let min_cos = if quant == AneQuant::Int4 { 0.99 } else { 0.9995 };
            assert!(cos > min_cos, "{:?}: cos={cos:.6} < {min_cos}", quant);
        }
    }

    // 2. Glimmer Vision FFN benchmark: 1536 -> 8960 -> 1536, M = 256, 512, 1024 (Int8)
    let (in_c, mid_c, out_c) = (1536usize, 8960usize, 1536usize);
    let w_up = vec![0.01f32; mid_c * in_c];
    let b_up = vec![0.005f32; mid_c];
    let w_dn = vec![0.01f32; out_c * mid_c];
    let b_dn = vec![0.005f32; out_c];
    for &m in &[256usize, 512, 1024] {
        let hwx = compile_gelu_mlp_weights(
            dev.chip_family,
            AneQuant::Int8,
            m,
            in_c,
            mid_c,
            out_c,
            &w_up,
            Some(&b_up),
            &w_dn,
            Some(&b_dn),
        )?;
        let mut lin = AneLinear::load_hwx(
            &ctx,
            &dev.path,
            &hwx,
            m,
            in_c,
            out_c,
            dev.supports_h16_dmabuf_sync(),
        )?;
        let x_t = Tensor::zeros(&ctx, &[m * in_c], DType::F32)?;
        let y_t = Tensor::zeros(&ctx, &[m * out_c], DType::F32)?;
        for _ in 0..2 {
            let mut ring = PendingRing::new(DEFAULT_PENDING_RING);
            let p = ctx.begin()?;
            let (p, h) = lin.kick_f32(&ctx, p, &mut ring, |c| c.begin(), &x_t, m)?;
            lin.finish_f32(&ctx, &p, &y_t, h)?;
            p.commit_wait()?;
            ring.wait_all()?;
        }
        let iters = 10usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            let mut ring = PendingRing::new(DEFAULT_PENDING_RING);
            let p = ctx.begin()?;
            let (p, h) = lin.kick_f32(&ctx, p, &mut ring, |c| c.begin(), &x_t, m)?;
            lin.finish_f32(&ctx, &p, &y_t, h)?;
            p.commit_wait()?;
            ring.wait_all()?;
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let flops = 4.0 * m as f64 * in_c as f64 * mid_c as f64;
        let tflops = flops / (ms * 1e-3) / 1e12;
        eprintln!(
            "Glimmer ViT FFN INT8 fused-LUT M={m}: {ms:.2} ms fenced ({tflops:.2} TFLOP/s, hwx={:.1} MiB)",
            hwx.len() as f64 / (1024.0 * 1024.0)
        );
    }
    Ok(())
}
