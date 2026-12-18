use super::*;
use crate::ane::{DRM_ANE_CHIP_H16, build_sections_from_hwx};
use crate::cpu_ref;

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
