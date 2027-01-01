use std::ffi::CStr;
use std::ptr;

use half::f16;
use lily_ane::*;

fn last_error_str() -> String {
    unsafe { CStr::from_ptr(lily_ane_last_error()) }.to_string_lossy().into_owned()
}

fn fp16_weights(len: usize, seed: f32) -> Vec<u16> {
    (0..len)
        .map(|i| {
            let v = (((i * 13 + 7) % 29) as f32 - 14.0) * seed;
            f16::from_f32(v).to_bits()
        })
        .collect()
}

fn f32_weights(len: usize, seed: f32) -> Vec<f32> {
    (0..len).map(|i| (((i * 17 + 5) % 31) as f32 - 15.0) * seed).collect()
}

fn verify_compiled_common(
    handle: *mut LilyAneCompiled,
    expected_in_surfaces: usize,
    expected_out_surfaces: usize,
    expected_m: usize,
) {
    assert!(!handle.is_null());
    let mut hwx_len = 0usize;
    let hwx_ptr = unsafe { lily_ane_compiled_hwx_data(handle, &mut hwx_len) };
    assert!(!hwx_ptr.is_null());
    assert!(hwx_len >= 32);
    let hwx = unsafe { std::slice::from_raw_parts(hwx_ptr, hwx_len) };
    let magic = u32::from_le_bytes([hwx[0], hwx[1], hwx[2], hwx[3]]);
    assert_eq!(magic, 0xbeefface);

    assert!(unsafe { lily_ane_compiled_task_count(handle) } >= 1);
    let expected_stride = lily_ane_surface_row_stride(expected_m);
    assert_eq!(
        unsafe { lily_ane_compiled_input_stride_bytes(handle) },
        expected_stride
    );
    assert_eq!(
        unsafe { lily_ane_compiled_output_stride_bytes(handle) },
        expected_stride
    );
    assert!(unsafe { lily_ane_compiled_input_alloc_bytes(handle) } > 0);
    assert!(unsafe { lily_ane_compiled_output_alloc_bytes(handle) } > 0);

    let total_surfaces = expected_in_surfaces + expected_out_surfaces;
    let mut count = 0usize;
    assert_eq!(
        unsafe {
            lily_ane_compiled_surface_descs(handle, ptr::null_mut(), 0, &mut count)
        },
        LilyAneStatus::Ok
    );
    assert_eq!(count, total_surfaces);

    let mut small = vec![LilyAneSurfaceDesc::default(); total_surfaces - 1];
    assert_eq!(
        unsafe {
            lily_ane_compiled_surface_descs(
                handle,
                small.as_mut_ptr(),
                small.len(),
                &mut count,
            )
        },
        LilyAneStatus::ErrBufferTooSmall
    );
    assert_eq!(count, total_surfaces);

    let mut descs = vec![LilyAneSurfaceDesc::default(); total_surfaces];
    assert_eq!(
        unsafe {
            lily_ane_compiled_surface_descs(
                handle,
                descs.as_mut_ptr(),
                descs.len(),
                &mut count,
            )
        },
        LilyAneStatus::Ok
    );
    assert_eq!(count, total_surfaces);
    for (i, d) in descs.iter().enumerate() {
        assert_eq!(d.index as usize, i);
        let expected_dir = if i < expected_in_surfaces {
            LILY_ANE_SURFACE_DIR_INPUT
        } else {
            LILY_ANE_SURFACE_DIR_OUTPUT
        };
        assert_eq!(d.direction, expected_dir);
        assert!(d.size_bytes > 0);
        assert_eq!(d.row_stride_bytes as usize, expected_stride);
        assert_eq!(d.spatial_width as usize, expected_m);
        assert!(d.channels > 0);
    }

    let mut res_with_snap = 0usize;
    let mut res_no_snap = 0usize;
    assert_eq!(
        unsafe {
            lily_ane_compiled_kernel_resident_bytes(
                handle,
                ptr::null(),
                0,
                0,
                &mut res_with_snap,
            )
        },
        LilyAneStatus::Ok
    );
    assert_eq!(
        unsafe {
            lily_ane_compiled_kernel_resident_bytes(
                handle,
                ptr::null(),
                0,
                1,
                &mut res_no_snap,
            )
        },
        LilyAneStatus::Ok
    );
    assert!(res_with_snap >= res_no_snap);
    assert!(res_no_snap >= (2 << 20)); // includes 2 MiB EXPP pool

    let mut ext_fds = vec![-1i32; total_surfaces];
    ext_fds[0] = 3; // pretend surface 0 is external
    let mut res_ext = 0usize;
    assert_eq!(
        unsafe {
            lily_ane_compiled_kernel_resident_bytes(
                handle,
                ext_fds.as_ptr(),
                ext_fds.len(),
                1,
                &mut res_ext,
            )
        },
        LilyAneStatus::Ok
    );
    assert!(res_ext < res_no_snap);

    // Mismatched external_surface_count must fail.
    let bad_ext = [-1i32; 1];
    assert_eq!(
        unsafe {
            lily_ane_compiled_kernel_resident_bytes(
                handle,
                bad_ext.as_ptr(),
                bad_ext.len(),
                1,
                &mut res_ext,
            )
        },
        LilyAneStatus::ErrInvalidArg
    );
}

#[test]
fn abi_version_and_error_state() {
    assert_eq!(lily_ane_abi_version(), LILY_ANE_FFI_ABI_VERSION);
    let _ = unsafe {
        lily_ane_compile_linear_fp16(
            LILY_ANE_CHIP_H16,
            0,
            0,
            0,
            ptr::null(),
            ptr::null(),
            ptr::null_mut(),
        )
    };
    assert!(!last_error_str().is_empty());
    // Successful fallible call clears LAST_ERROR.
    let mut out = vec![0u8; lily_ane_surface_alloc_bytes(4, 16)];
    let src = [0u16; 4 * 16];
    assert_eq!(
        unsafe {
            lily_ane_pack_fp16_surface(src.as_ptr(), 16, 4, out.as_mut_ptr(), out.len())
        },
        LilyAneStatus::Ok
    );
    assert_eq!(last_error_str(), "");
}

#[test]
fn surface_layout_and_pack_unpack_roundtrip() {
    assert_eq!(lily_ane_surface_row_stride(0), 0);
    assert_eq!(lily_ane_surface_row_stride(1), 64);
    assert_eq!(lily_ane_surface_row_stride(32), 64);
    assert_eq!(lily_ane_surface_row_stride(33), 128);
    assert_eq!(lily_ane_surface_span_bytes(4, 16), 4 * 64);
    assert_eq!(lily_ane_surface_alloc_bytes(4, 16), 16384);
    // Overflow returns 0 rather than panicking.
    assert_eq!(lily_ane_surface_row_stride(usize::MAX), 0);
    assert_eq!(lily_ane_surface_span_bytes(usize::MAX, 16), 0);
    assert_eq!(lily_ane_surface_alloc_bytes(usize::MAX, 16), 0);

    let m = 19usize;
    let c = 11usize;
    let src: Vec<u16> =
        (0..m * c).map(|i| f16::from_f32(i as f32 * 0.25).to_bits()).collect();
    let span = lily_ane_surface_span_bytes(c, m);
    let alloc = lily_ane_surface_alloc_bytes(c, m);
    let mut packed = vec![0xAAu8; alloc];
    let mut unpacked = vec![0u16; m * c];

    // Buffer too small
    assert_eq!(
        unsafe {
            lily_ane_pack_fp16_surface(
                src.as_ptr(),
                m,
                c,
                packed.as_mut_ptr(),
                span - 1,
            )
        },
        LilyAneStatus::ErrBufferTooSmall
    );
    assert_eq!(
        unsafe {
            lily_ane_pack_fp16_surface(src.as_ptr(), m, c, packed.as_mut_ptr(), alloc)
        },
        LilyAneStatus::Ok
    );
    // Trailing padding must be zeroed.
    assert!(packed[span..].iter().all(|&b| b == 0));

    assert_eq!(
        unsafe {
            lily_ane_unpack_fp16_surface(
                packed.as_ptr(),
                span - 1,
                m,
                c,
                unpacked.as_mut_ptr(),
            )
        },
        LilyAneStatus::ErrBufferTooSmall
    );
    assert_eq!(
        unsafe {
            lily_ane_unpack_fp16_surface(
                packed.as_ptr(),
                alloc,
                m,
                c,
                unpacked.as_mut_ptr(),
            )
        },
        LilyAneStatus::Ok
    );
    assert_eq!(unpacked, src);

    // Zero dims / null pointers
    assert_eq!(
        unsafe {
            lily_ane_pack_fp16_surface(src.as_ptr(), 0, c, packed.as_mut_ptr(), alloc)
        },
        LilyAneStatus::ErrInvalidArg
    );
    assert_eq!(
        unsafe {
            lily_ane_unpack_fp16_surface(
                ptr::null(),
                alloc,
                m,
                c,
                unpacked.as_mut_ptr(),
            )
        },
        LilyAneStatus::ErrInvalidArg
    );
}

#[test]
fn quantizers_int8_and_int4() {
    let n = 4usize;
    let k = 8usize;
    let w = f32_weights(n * k, 0.1);
    let mut q8 = vec![0i8; n * k];
    let mut s8 = vec![0.0f32; n];
    assert_eq!(
        unsafe {
            lily_ane_quantize_per_channel_int8(
                w.as_ptr(),
                n,
                k,
                q8.as_mut_ptr(),
                s8.as_mut_ptr(),
            )
        },
        LilyAneStatus::Ok
    );
    assert!(s8.iter().all(|&s| s > 0.0 && s.is_finite()));

    let mut q4 = vec![0i8; n * k];
    let mut s4 = vec![0.0f32; n];
    assert_eq!(
        unsafe {
            lily_ane_quantize_per_channel_int4(
                w.as_ptr(),
                n,
                k,
                q4.as_mut_ptr(),
                s4.as_mut_ptr(),
            )
        },
        LilyAneStatus::Ok
    );
    assert!(q4.iter().all(|&q| (-7..=7).contains(&q)));
    assert!(s4.iter().all(|&s| s > 0.0 && s.is_finite()));

    // Non-finite rejected
    let mut bad = w;
    bad[0] = f32::NAN;
    assert_eq!(
        unsafe {
            lily_ane_quantize_per_channel_int8(
                bad.as_ptr(),
                n,
                k,
                q8.as_mut_ptr(),
                s8.as_mut_ptr(),
            )
        },
        LilyAneStatus::ErrInvalidArg
    );
}

#[test]
fn compile_linear_fp16_int8_int4_h16_and_h17() {
    let m = 32usize;
    let k = 64usize;
    let n = 64usize;
    let w_f16 = fp16_weights(n * k, 0.05);
    let bias_f16 = fp16_weights(n, 0.01);
    let w_f32 = f32_weights(n * k, 0.05);

    let mut q8 = vec![0i8; n * k];
    let mut s8 = vec![0.0f32; n];
    assert_eq!(
        unsafe {
            lily_ane_quantize_per_channel_int8(
                w_f32.as_ptr(),
                n,
                k,
                q8.as_mut_ptr(),
                s8.as_mut_ptr(),
            )
        },
        LilyAneStatus::Ok
    );
    let mut q4 = vec![0i8; n * k];
    let mut s4 = vec![0.0f32; n];
    assert_eq!(
        unsafe {
            lily_ane_quantize_per_channel_int4(
                w_f32.as_ptr(),
                n,
                k,
                q4.as_mut_ptr(),
                s4.as_mut_ptr(),
            )
        },
        LilyAneStatus::Ok
    );

    for chip in [LILY_ANE_CHIP_H16, LILY_ANE_CHIP_H17] {
        let mut h: *mut LilyAneCompiled = ptr::null_mut();
        assert_eq!(
            unsafe {
                lily_ane_compile_linear_fp16(
                    chip,
                    m,
                    k,
                    n,
                    w_f16.as_ptr(),
                    bias_f16.as_ptr(),
                    &mut h,
                )
            },
            LilyAneStatus::Ok,
            "chip H{chip}: {}",
            last_error_str()
        );
        verify_compiled_common(h, 1, 1, m);
        unsafe { lily_ane_compiled_destroy(h) };

        let mut h8: *mut LilyAneCompiled = ptr::null_mut();
        assert_eq!(
            unsafe {
                lily_ane_compile_linear_int8(
                    chip,
                    m,
                    k,
                    n,
                    q8.as_ptr(),
                    s8.as_ptr(),
                    s8.len(),
                    bias_f16.as_ptr(),
                    &mut h8,
                )
            },
            LilyAneStatus::Ok,
            "int8 chip H{chip}: {}",
            last_error_str()
        );
        verify_compiled_common(h8, 1, 1, m);
        unsafe { lily_ane_compiled_destroy(h8) };

        let mut h4: *mut LilyAneCompiled = ptr::null_mut();
        assert_eq!(
            unsafe {
                lily_ane_compile_linear_int4(
                    chip,
                    m,
                    k,
                    n,
                    q4.as_ptr(),
                    s4.as_ptr(),
                    1, // per-tensor scale
                    ptr::null(),
                    &mut h4,
                )
            },
            LilyAneStatus::Ok,
            "int4 chip H{chip}: {}",
            last_error_str()
        );
        verify_compiled_common(h4, 1, 1, m);
        unsafe { lily_ane_compiled_destroy(h4) };
    }

    // Unsupported chip returns ErrUnsupported
    let mut h_bad: *mut LilyAneCompiled = ptr::null_mut();
    assert_eq!(
        unsafe {
            lily_ane_compile_linear_fp16(
                LILY_ANE_CHIP_H13,
                m,
                k,
                n,
                w_f16.as_ptr(),
                ptr::null(),
                &mut h_bad,
            )
        },
        LilyAneStatus::ErrUnsupported
    );
    assert!(h_bad.is_null());
}

#[test]
fn compile_multi_output_fp16_projections() {
    let m = 32usize;
    let in_ch = [64usize];
    let n0 = 32usize;
    let n1 = 64usize;
    let w0 = fp16_weights(n0 * in_ch[0], 0.05);
    let w1 = fp16_weights(n1 * in_ch[0], 0.04);
    let b1 = fp16_weights(n1, 0.01);
    let outs = [
        LilyAneFp16Projection {
            input_index: 0,
            channels: n0,
            weights_f16: w0.as_ptr(),
            bias_f16: ptr::null(),
        },
        LilyAneFp16Projection {
            input_index: 0,
            channels: n1,
            weights_f16: w1.as_ptr(),
            bias_f16: b1.as_ptr(),
        },
    ];
    let mut h: *mut LilyAneCompiled = ptr::null_mut();
    assert_eq!(
        unsafe {
            lily_ane_compile_fp16_projections(
                LILY_ANE_CHIP_H16,
                m,
                in_ch.as_ptr(),
                in_ch.len(),
                outs.as_ptr(),
                outs.len(),
                &mut h,
            )
        },
        LilyAneStatus::Ok,
        "{}",
        last_error_str()
    );
    verify_compiled_common(h, 1, 2, m);
    unsafe { lily_ane_compiled_destroy(h) };
}

#[test]
fn compile_swiglu_geglu_and_gelu_mlp() {
    let m = 32usize;
    let hidden = 64usize;
    let ff = 128usize;

    let gate_f16 = fp16_weights(ff * hidden, 0.03);
    let up_f16 = fp16_weights(ff * hidden, 0.03);
    let down_f16 = fp16_weights(hidden * ff, 0.03);
    let bias_ff = fp16_weights(ff, 0.01);
    let bias_h = fp16_weights(hidden, 0.01);

    let gate_wm = LilyAneWeightMatrix {
        quant: LilyAneQuant::Fp16 as u32,
        rows: ff,
        cols: hidden,
        weights_f16: gate_f16.as_ptr(),
        weights_i8: ptr::null(),
        scales_f32: ptr::null(),
        scale_count: 0,
        bias_f16: ptr::null(),
    };
    let up_wm = LilyAneWeightMatrix {
        quant: LilyAneQuant::Fp16 as u32,
        rows: ff,
        cols: hidden,
        weights_f16: up_f16.as_ptr(),
        weights_i8: ptr::null(),
        scales_f32: ptr::null(),
        scale_count: 0,
        bias_f16: bias_ff.as_ptr(),
    };
    let down_wm = LilyAneWeightMatrix {
        quant: LilyAneQuant::Fp16 as u32,
        rows: hidden,
        cols: ff,
        weights_f16: down_f16.as_ptr(),
        weights_i8: ptr::null(),
        scales_f32: ptr::null(),
        scale_count: 0,
        bias_f16: bias_h.as_ptr(),
    };

    let mut h_swiglu: *mut LilyAneCompiled = ptr::null_mut();
    assert_eq!(
        unsafe {
            lily_ane_compile_swiglu_ffn(
                LILY_ANE_CHIP_H17,
                m,
                hidden,
                ff,
                &gate_wm,
                &up_wm,
                &down_wm,
                &mut h_swiglu,
            )
        },
        LilyAneStatus::Ok,
        "swiglu: {}",
        last_error_str()
    );
    verify_compiled_common(h_swiglu, 1, 1, m);
    unsafe { lily_ane_compiled_destroy(h_swiglu) };

    let mut h_geglu: *mut LilyAneCompiled = ptr::null_mut();
    assert_eq!(
        unsafe {
            lily_ane_compile_geglu_ffn(
                LILY_ANE_CHIP_H16,
                m,
                hidden,
                ff,
                &gate_wm,
                &up_wm,
                &down_wm,
                &mut h_geglu,
            )
        },
        LilyAneStatus::Ok,
        "geglu: {}",
        last_error_str()
    );
    verify_compiled_common(h_geglu, 1, 1, m);
    unsafe { lily_ane_compiled_destroy(h_geglu) };

    let mut h_gelu: *mut LilyAneCompiled = ptr::null_mut();
    assert_eq!(
        unsafe {
            lily_ane_compile_gelu_mlp(
                LILY_ANE_CHIP_H16,
                m,
                hidden,
                ff,
                &up_wm,
                &down_wm,
                &mut h_gelu,
            )
        },
        LilyAneStatus::Ok,
        "gelu_mlp: {}",
        last_error_str()
    );
    verify_compiled_common(h_gelu, 1, 1, m);
    unsafe { lily_ane_compiled_destroy(h_gelu) };

    // Invalid quant discriminant is rejected without UB.
    let mut bad_wm = up_wm;
    bad_wm.quant = 99;
    let mut h_bad: *mut LilyAneCompiled = ptr::null_mut();
    assert_eq!(
        unsafe {
            lily_ane_compile_gelu_mlp(
                LILY_ANE_CHIP_H16,
                m,
                hidden,
                ff,
                &bad_wm,
                &down_wm,
                &mut h_bad,
            )
        },
        LilyAneStatus::ErrInvalidArg
    );
    assert!(h_bad.is_null());

    // INT8 and INT4 subgraph compilation (with per-channel scales and optional bias)
    let g_f32 = f32_weights(ff * hidden, 0.03);
    let u_f32 = f32_weights(ff * hidden, 0.03);
    let d_f32 = f32_weights(hidden * ff, 0.03);

    for (quant, is_int4) in [(LilyAneQuant::Int8, false), (LilyAneQuant::Int4, true)] {
        let mut gq = vec![0i8; ff * hidden];
        let mut gs = vec![0.0f32; ff];
        let mut uq = vec![0i8; ff * hidden];
        let mut us = vec![0.0f32; ff];
        let mut dq = vec![0i8; hidden * ff];
        let mut ds = vec![0.0f32; hidden];
        if is_int4 {
            assert_eq!(
                unsafe {
                    lily_ane_quantize_per_channel_int4(
                        g_f32.as_ptr(),
                        ff,
                        hidden,
                        gq.as_mut_ptr(),
                        gs.as_mut_ptr(),
                    )
                },
                LilyAneStatus::Ok
            );
            assert_eq!(
                unsafe {
                    lily_ane_quantize_per_channel_int4(
                        u_f32.as_ptr(),
                        ff,
                        hidden,
                        uq.as_mut_ptr(),
                        us.as_mut_ptr(),
                    )
                },
                LilyAneStatus::Ok
            );
            assert_eq!(
                unsafe {
                    lily_ane_quantize_per_channel_int4(
                        d_f32.as_ptr(),
                        hidden,
                        ff,
                        dq.as_mut_ptr(),
                        ds.as_mut_ptr(),
                    )
                },
                LilyAneStatus::Ok
            );
        } else {
            assert_eq!(
                unsafe {
                    lily_ane_quantize_per_channel_int8(
                        g_f32.as_ptr(),
                        ff,
                        hidden,
                        gq.as_mut_ptr(),
                        gs.as_mut_ptr(),
                    )
                },
                LilyAneStatus::Ok
            );
            assert_eq!(
                unsafe {
                    lily_ane_quantize_per_channel_int8(
                        u_f32.as_ptr(),
                        ff,
                        hidden,
                        uq.as_mut_ptr(),
                        us.as_mut_ptr(),
                    )
                },
                LilyAneStatus::Ok
            );
            assert_eq!(
                unsafe {
                    lily_ane_quantize_per_channel_int8(
                        d_f32.as_ptr(),
                        hidden,
                        ff,
                        dq.as_mut_ptr(),
                        ds.as_mut_ptr(),
                    )
                },
                LilyAneStatus::Ok
            );
        }

        let g_wm = LilyAneWeightMatrix {
            quant: quant as u32,
            rows: ff,
            cols: hidden,
            weights_f16: ptr::null(),
            weights_i8: gq.as_ptr(),
            scales_f32: gs.as_ptr(),
            scale_count: gs.len(),
            bias_f16: ptr::null(),
        };
        let u_wm = LilyAneWeightMatrix {
            quant: quant as u32,
            rows: ff,
            cols: hidden,
            weights_f16: ptr::null(),
            weights_i8: uq.as_ptr(),
            scales_f32: us.as_ptr(),
            scale_count: us.len(),
            bias_f16: bias_ff.as_ptr(),
        };
        let d_wm = LilyAneWeightMatrix {
            quant: quant as u32,
            rows: hidden,
            cols: ff,
            weights_f16: ptr::null(),
            weights_i8: dq.as_ptr(),
            scales_f32: ds.as_ptr(),
            scale_count: ds.len(),
            bias_f16: bias_h.as_ptr(),
        };

        let mut h_sw: *mut LilyAneCompiled = ptr::null_mut();
        assert_eq!(
            unsafe {
                lily_ane_compile_swiglu_ffn(
                    LILY_ANE_CHIP_H16,
                    m,
                    hidden,
                    ff,
                    &g_wm,
                    &u_wm,
                    &d_wm,
                    &mut h_sw,
                )
            },
            LilyAneStatus::Ok,
            "swiglu {quant:?}: {}",
            last_error_str()
        );
        verify_compiled_common(h_sw, 1, 1, m);
        unsafe { lily_ane_compiled_destroy(h_sw) };

        let mut h_ge: *mut LilyAneCompiled = ptr::null_mut();
        assert_eq!(
            unsafe {
                lily_ane_compile_geglu_ffn(
                    LILY_ANE_CHIP_H17,
                    m,
                    hidden,
                    ff,
                    &g_wm,
                    &u_wm,
                    &d_wm,
                    &mut h_ge,
                )
            },
            LilyAneStatus::Ok,
            "geglu {quant:?}: {}",
            last_error_str()
        );
        verify_compiled_common(h_ge, 1, 1, m);
        unsafe { lily_ane_compiled_destroy(h_ge) };

        let mut h_ml: *mut LilyAneCompiled = ptr::null_mut();
        assert_eq!(
            unsafe {
                lily_ane_compile_gelu_mlp(
                    LILY_ANE_CHIP_H17,
                    m,
                    hidden,
                    ff,
                    &u_wm,
                    &d_wm,
                    &mut h_ml,
                )
            },
            LilyAneStatus::Ok,
            "gelu_mlp {quant:?}: {}",
            last_error_str()
        );
        verify_compiled_common(h_ml, 1, 1, m);
        unsafe { lily_ane_compiled_destroy(h_ml) };
    }
}

#[test]
fn probe_and_null_handle_safety() {
    let mut count = 999usize;
    assert_eq!(
        unsafe { lily_ane_probe_devices(ptr::null_mut(), 0, &mut count) },
        LilyAneStatus::Ok
    );
    // On non-Apple Linux, count is 0. Just confirm no crash.
    assert_eq!(
        unsafe { lily_ane_probe_devices(ptr::null_mut(), 0, ptr::null_mut()) },
        LilyAneStatus::ErrInvalidArg
    );

    assert!(
        unsafe { lily_ane_compiled_hwx_data(ptr::null(), ptr::null_mut()) }.is_null()
    );
    assert_eq!(unsafe { lily_ane_compiled_task_count(ptr::null()) }, 0);
    assert_eq!(unsafe { lily_ane_compiled_input_stride_bytes(ptr::null()) }, 0);
    assert_eq!(unsafe { lily_ane_compiled_output_stride_bytes(ptr::null()) }, 0);
    assert_eq!(unsafe { lily_ane_compiled_input_alloc_bytes(ptr::null()) }, 0);
    assert_eq!(unsafe { lily_ane_compiled_output_alloc_bytes(ptr::null()) }, 0);
    unsafe { lily_ane_compiled_destroy(ptr::null_mut()) };

    assert_eq!(unsafe { lily_ane_shared_surface_raw_fd(ptr::null()) }, -1);
    assert_eq!(unsafe { lily_ane_shared_surface_byte_len(ptr::null()) }, 0);
    assert_eq!(
        unsafe { lily_ane_shared_surface_dup_fd(ptr::null(), ptr::null_mut()) },
        LilyAneStatus::ErrInvalidArg
    );
    assert_eq!(
        unsafe { lily_ane_shared_surface_create(ptr::null(), 0, ptr::null_mut()) },
        LilyAneStatus::ErrInvalidArg
    );
    unsafe { lily_ane_shared_surface_destroy(ptr::null_mut()) };

    assert_eq!(unsafe { lily_ane_program_surface_count(ptr::null()) }, 0);
    assert_eq!(unsafe { lily_ane_program_kernel_resident_bytes(ptr::null()) }, 0);
    assert_eq!(
        unsafe {
            lily_ane_program_load(
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                0,
                ptr::null_mut(),
            )
        },
        LilyAneStatus::ErrInvalidArg
    );
    assert_eq!(
        unsafe { lily_ane_program_surface_desc(ptr::null(), 0, ptr::null_mut()) },
        LilyAneStatus::ErrInvalidArg
    );
    assert_eq!(
        unsafe { lily_ane_program_export_dmabuf(ptr::null(), 0, 0, ptr::null_mut()) },
        LilyAneStatus::ErrInvalidArg
    );
    assert_eq!(
        unsafe {
            lily_ane_program_mmap_surface(
                ptr::null_mut(),
                0,
                ptr::null_mut(),
                ptr::null_mut(),
            )
        },
        LilyAneStatus::ErrInvalidArg
    );
    assert_eq!(
        unsafe { lily_ane_program_exec_in_place(ptr::null()) },
        LilyAneStatus::ErrInvalidArg
    );
    assert_eq!(
        unsafe { lily_ane_program_exec_sync(ptr::null(), -1, 1, ptr::null_mut()) },
        LilyAneStatus::ErrInvalidArg
    );
    unsafe { lily_ane_program_destroy(ptr::null_mut()) };

    assert_eq!(lily_ane_sync_file_wait(-1, 10), LilyAneStatus::ErrInvalidArg);
    assert_eq!(lily_ane_sync_file_is_signaled(-1), 0);
}

#[test]
fn sync_file_closed_fd_and_last_error_purity() {
    // Open and immediately close a pipe end to obtain a guaranteed-closed fd.
    let mut fds = [-1i32; 2];
    assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
    let closed_fd = fds[0];
    assert_eq!(unsafe { libc::close(fds[0]) }, 0);
    assert_eq!(unsafe { libc::close(fds[1]) }, 0);

    // Wait on closed fd must return ErrIo via F_DUPFD_CLOEXEC failure (no UB).
    assert_eq!(lily_ane_sync_file_wait(closed_fd, 0), LilyAneStatus::ErrIo);
    let wait_err = last_error_str();
    assert!(wait_err.contains("fcntl(F_DUPFD_CLOEXEC)"), "unexpected: {wait_err}");

    // is_signaled on closed/negative fd returns 0 and preserves LAST_ERROR.
    assert_eq!(lily_ane_sync_file_is_signaled(closed_fd), 0);
    assert_eq!(last_error_str(), wait_err);
    assert_eq!(lily_ane_sync_file_is_signaled(-1), 0);
    assert_eq!(last_error_str(), wait_err);
}

#[test]
fn misaligned_pointers_rejected() {
    let m = 16usize;
    let c = 4usize;
    let buf_u16 = [0u16; 65];
    let misaligned_u16 =
        unsafe { (buf_u16.as_ptr() as *const u8).add(1) as *const u16 };
    let mut surface = vec![0u8; lily_ane_surface_alloc_bytes(c, m)];
    assert_eq!(
        unsafe {
            lily_ane_pack_fp16_surface(
                misaligned_u16,
                m,
                c,
                surface.as_mut_ptr(),
                surface.len(),
            )
        },
        LilyAneStatus::ErrInvalidArg
    );
    assert!(last_error_str().contains("misaligned"));

    let mut dst_u16 = [0u16; 65];
    let misaligned_dst_u16 =
        unsafe { (dst_u16.as_mut_ptr() as *mut u8).add(1) as *mut u16 };
    assert_eq!(
        unsafe {
            lily_ane_unpack_fp16_surface(
                surface.as_ptr(),
                surface.len(),
                m,
                c,
                misaligned_dst_u16,
            )
        },
        LilyAneStatus::ErrInvalidArg
    );
    assert!(last_error_str().contains("misaligned"));

    let f32_buf = [0.0f32; 33];
    let misaligned_f32 =
        unsafe { (f32_buf.as_ptr() as *const u8).add(1) as *const f32 };
    let mut q = [0i8; 32];
    let mut s = [0.0f32; 4];
    assert_eq!(
        unsafe {
            lily_ane_quantize_per_channel_int8(
                misaligned_f32,
                4,
                8,
                q.as_mut_ptr(),
                s.as_mut_ptr(),
            )
        },
        LilyAneStatus::ErrInvalidArg
    );

    let mut out_h: *mut LilyAneCompiled = ptr::null_mut();
    let wm_buf = [0u8; std::mem::size_of::<LilyAneWeightMatrix>() + 16];
    let misaligned_wm = unsafe { wm_buf.as_ptr().add(1) as *const LilyAneWeightMatrix };
    assert_eq!(
        unsafe {
            lily_ane_compile_gelu_mlp(
                LILY_ANE_CHIP_H16,
                m,
                64,
                64,
                misaligned_wm,
                misaligned_wm,
                &mut out_h,
            )
        },
        LilyAneStatus::ErrInvalidArg
    );
    assert!(out_h.is_null());

    // Misaligned output pointer rejected.
    let mut out_h_buf = [0u8; std::mem::size_of::<*mut LilyAneCompiled>() + 16];
    let misaligned_out_h =
        unsafe { out_h_buf.as_mut_ptr().add(1) as *mut *mut LilyAneCompiled };
    assert_eq!(
        unsafe {
            lily_ane_compile_linear_fp16(
                LILY_ANE_CHIP_H16,
                m,
                64,
                64,
                ptr::null(),
                ptr::null(),
                misaligned_out_h,
            )
        },
        LilyAneStatus::ErrInvalidArg
    );
}

#[test]
fn overlapping_buffers_rejected() {
    let m = 16usize;
    let c = 4usize;
    let span = lily_ane_surface_span_bytes(c, m);
    let mut shared = vec![0u8; span + 1024];
    let src_u16 = shared.as_ptr() as *const u16;
    let dst_u8 = unsafe { shared.as_mut_ptr().add(16) };
    assert_eq!(
        unsafe { lily_ane_pack_fp16_surface(src_u16, m, c, dst_u8, span) },
        LilyAneStatus::ErrInvalidArg
    );
    assert!(last_error_str().contains("overlap"));

    let src_u8 = shared.as_ptr();
    let dst_u16 = unsafe { shared.as_mut_ptr().add(16) as *mut u16 };
    assert_eq!(
        unsafe { lily_ane_unpack_fp16_surface(src_u8, span, m, c, dst_u16) },
        LilyAneStatus::ErrInvalidArg
    );
    assert!(last_error_str().contains("overlap"));

    let n = 4usize;
    let k = 8usize;
    let mut qbuf = vec![0f32; n * k + n];
    let w_ptr = qbuf.as_ptr();
    let q_ptr = qbuf.as_mut_ptr() as *mut i8;
    let mut scales = vec![0.0f32; n];
    assert_eq!(
        unsafe {
            lily_ane_quantize_per_channel_int8(w_ptr, n, k, q_ptr, scales.as_mut_ptr())
        },
        LilyAneStatus::ErrInvalidArg
    );
    assert!(last_error_str().contains("overlap"));
    assert_eq!(
        unsafe {
            lily_ane_quantize_per_channel_int4(w_ptr, n, k, q_ptr, scales.as_mut_ptr())
        },
        LilyAneStatus::ErrInvalidArg
    );
    assert!(last_error_str().contains("overlap"));

    // out_q overlapping out_scales must also be rejected.
    let w = vec![0.0f32; n * k];
    let s_overlap = qbuf.as_mut_ptr();
    let q_overlap = unsafe { (qbuf.as_mut_ptr() as *mut i8).add(4) };
    assert_eq!(
        unsafe {
            lily_ane_quantize_per_channel_int8(w.as_ptr(), n, k, q_overlap, s_overlap)
        },
        LilyAneStatus::ErrInvalidArg
    );
    assert!(last_error_str().contains("overlap"));
}

#[test]
fn compile_fp16_projections_rejects_excessive_surface_count() {
    let mut h: *mut LilyAneCompiled = ptr::null_mut();
    // 9 + 8 = 17 > DRM_ANE_H16_SURFACES_MAX (16), rejected before slicing.
    assert_eq!(
        unsafe {
            lily_ane_compile_fp16_projections(
                LILY_ANE_CHIP_H16,
                32,
                ptr::null(),
                9,
                ptr::null(),
                8,
                &mut h,
            )
        },
        LilyAneStatus::ErrInvalidArg
    );
    assert!(h.is_null());
    assert!(last_error_str().contains("<= 16"));

    // Overflowing input_count + output_count must also be rejected before alloc.
    assert_eq!(
        unsafe {
            lily_ane_compile_fp16_projections(
                LILY_ANE_CHIP_H16,
                32,
                ptr::null(),
                usize::MAX,
                ptr::null(),
                1,
                &mut h,
            )
        },
        LilyAneStatus::ErrInvalidArg
    );
    assert!(h.is_null());
}
