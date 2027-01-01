use super::*;
use crate::kernels::elementwise::copy_words;
use crate::tensor::DType;

fn words(ctx: &MetalContext, n: usize, value: u32) -> Tensor {
    let t = Tensor::zeros(ctx, &[n], DType::U32).expect("tensor");
    t.write_bytes(bytemuck::cast_slice(&vec![value; n])).expect("write");
    t
}

/// A pass put aside runs nothing until it is attached and committed, and
/// only on the context it was encoded on.
#[test]
fn detached_pass_runs_when_attached_and_committed() {
    let ctx = MetalContext::new().expect("context");
    let (src, dst) = (words(&ctx, 64, 7), words(&ctx, 64, 0));
    let pass = ctx.begin_concurrent().expect("pass");
    copy_words(&ctx, &pass, &src, &dst).expect("copy");
    let detached = pass.end().expect("end").detach();
    let begun = ctx.passes_begun();

    // Another pass runs and completes in between; the one put aside did not.
    let other = words(&ctx, 64, 0);
    let between = ctx.begin().expect("pass");
    copy_words(&ctx, &between, &src, &other).expect("copy");
    between.commit_wait().expect("wait");
    assert_eq!(other.to_u32().expect("read"), vec![7; 64]);
    assert_eq!(dst.to_u32().expect("read"), vec![0; 64]);
    assert_eq!(ctx.passes_begun(), begun + 1);

    detached
        .attach(&ctx)
        .expect("attach")
        .commit()
        .expect("commit")
        .wait()
        .expect("wait");
    assert_eq!(dst.to_u32().expect("read"), vec![7; 64]);

    let elsewhere = MetalContext::new().expect("second context");
    let pass = ctx.begin().expect("pass");
    copy_words(&ctx, &pass, &src, &dst).expect("copy");
    let detached = pass.end().expect("end").detach();
    assert!(detached.attach(&elsewhere).is_err());
}

/// A short pass is one command buffer per part between its waits and
/// signals; any other goes in batches.
#[test]
fn short_pass_is_one_command_buffer_per_part() {
    let ctx = MetalContext::new().expect("context");
    let (src, dst) = (words(&ctx, 16, 3), words(&ctx, 16, 0));
    let event = ctx.new_shared_event().expect("event");
    let dispatches = 2 * CONCURRENT_BATCH + 44;
    let encode = |short: bool| {
        let pass = ctx.begin_concurrent().expect("pass");
        if short {
            pass.set_short();
        }
        for _ in 0..dispatches {
            copy_words(&ctx, &pass, &src, &dst).expect("copy");
            pass.memory_barrier().expect("barrier");
        }
        pass.signal_done(&event, if short { 2 } else { 1 }).expect("done");
        pass.end().expect("end")
    };
    let cmds = |pass: &EncodedPass<'_>| {
        pass.program.iter().filter(|item| matches!(item, Item::Cmd(..))).count()
    };
    let batched = encode(false);
    assert_eq!(cmds(&batched), 3);
    batched.commit().expect("commit").wait_polled().expect("wait");
    assert_eq!(event.signaled_value(), 1);
    let short = encode(true);
    assert_eq!(cmds(&short), 1);
    short.commit().expect("commit").wait_polled().expect("wait");
    assert_eq!(event.signaled_value(), 2);
    assert_eq!(dst.to_u32().expect("read"), vec![3; 16]);
}

/// Command pools given back are reset and reused, whether their pass ran,
/// was dropped encoded, or was put aside and dropped.
#[test]
fn command_pools_are_reused() {
    let ctx = MetalContext::new().expect("context");
    let (src, dst) = (words(&ctx, 16, 5), words(&ctx, 16, 0));
    for round in 0..24 {
        let pass = ctx.begin().expect("pass");
        copy_words(&ctx, &pass, &src, &dst).expect("copy");
        match round % 3 {
            0 => pass.commit_wait().expect("wait"),
            1 => drop(pass.end().expect("end")),
            _ => drop(pass.end().expect("end").detach()),
        }
    }
    let pools = ctx.pool.free.borrow().len() + ctx.pool.used.borrow().len();
    assert!(pools <= 2, "{pools} command pools for one pass at a time");
    assert_eq!(dst.to_u32().expect("read"), vec![5; 16]);
}

/// The capability scan reads the `OpCapability` run after the header and
/// stops at the first other instruction or a truncated one.
#[test]
fn spirv_capabilities_reads_the_leading_capabilities() {
    let header = [0x0723_0203, 0x0001_0600, 0, 100, 0];
    let cap = |c: u32| [(2 << 16) | 17, c];
    // OpExtension "ab" (10, 2 words), then a capability past it.
    let module: Vec<u32> = header
        .iter()
        .copied()
        .chain(cap(1))
        .chain(cap(5116))
        .chain([(2 << 16) | 10, 0x6261])
        .chain(cap(6022))
        .collect();
    assert_eq!(spirv_capabilities(&module).collect::<Vec<_>>(), vec![1, 5116]);
    assert_eq!(spirv_capabilities(&module[..8]).collect::<Vec<_>>(), vec![1]);
    assert_eq!(spirv_capabilities(&header).count(), 0);
}

/// Kernels whose required SPIR-V capabilities or cooperative-matrix dimensions
/// exceed what the device enabled are refused with an error, and every other
/// kernel still builds.
#[test]
fn matrix_unit_kernels_are_refused_without_matrix_units() {
    let ctx = MetalContext::new().expect("context");
    for &(name, bytes) in KERNELS {
        let words = ash::util::read_spv(&mut std::io::Cursor::new(bytes)).expect("spv");
        let needs_bf16 =
            spirv_capabilities(&words).any(|c| NEEDS_BFLOAT16.contains(&c));
        let needs_cmat =
            spirv_capabilities(&words).any(|c| c == CAP_COOPERATIVE_MATRIX);
        let unsupported = (needs_bf16 && !ctx.dev.matrix_units && !ctx.matrix8_bf16())
            || (needs_cmat
                && !ctx.dev.matrix_units
                && !ctx.matrix8_bf16()
                && !ctx.matrix8_f16()
                && !ctx.dev.matrix8_f32_hw)
            || (!ctx.matrix8_f32()
                && (name.starts_with("qg_cm8_gemv_")
                    || (name == "cm8_f32_layout_probe" && !ctx.dev.matrix8_f32_hw)))
            || (!ctx.matrix16_int8()
                && !(ctx.dev.matrix16_int8_hw && name == "cmat_i8_layout_probe")
                && spirv_needs_matrix16_int8(&words))
            || (!ctx.matrix_units()
                && !(ctx.dev.matrix_units && name == "cmat_bf16_layout_probe")
                && spirv_needs_matrix16(&words));
        let module = ctx.dev.module(name);
        if unsupported {
            let err = module.expect_err(name).to_string();
            assert!(err.contains("which this GPU lacks"), "{name}: {err}");
        } else {
            module.unwrap_or_else(|e| panic!("{name}: {e:#}"));
        }
    }
}

/// Matrix units need the 16 x 16 x 16 f16 and bfloat products summed in
/// f32 and the bfloat one summed in bfloat. Shapes alone do not tell us
/// whether the register layout matches.
#[test]
fn matrix16_needs_every_16x16_product() {
    use vk::ComponentTypeKHR as T;
    let shape = |size: u32, input: T, sum: T| {
        vk::CooperativeMatrixPropertiesKHR::default()
            .m_size(size)
            .n_size(size)
            .k_size(size)
            .a_type(input)
            .b_type(input)
            .c_type(sum)
            .result_type(sum)
            .scope(vk::ScopeKHR::SUBGROUP)
    };
    let bf = BFLOAT16_COMPONENT;
    let m4 = [
        shape(8, T::FLOAT32, T::FLOAT32),
        shape(8, T::FLOAT16, T::FLOAT32),
        shape(8, bf, T::FLOAT32),
        shape(8, bf, bf),
    ];
    let m5 = [
        shape(16, T::FLOAT16, T::FLOAT32),
        shape(16, bf, T::FLOAT32),
        shape(16, bf, bf),
        m4[0],
        m4[1],
    ];
    assert!(!matrix16(&m4));
    assert!(matrix16(&m5));
    // Each of the three products is needed.
    for i in 0..3 {
        let without: Vec<_> =
            (0..m5.len()).filter(|&j| j != i).map(|j| m5[j]).collect();
        assert!(!matrix16(&without), "without product {i}");
    }
    assert!(!matrix16(&[m5[0], m5[1], m5[2].scope(vk::ScopeKHR::WORKGROUP)]));
    assert!(!matrix16(&[m5[0], m5[1], m5[2].c_type(T::FLOAT32)]));
}

/// The F32 GEMVs need the 8 x 8 x 8 product with every operand in f32 and
/// subgroup scope.
#[test]
fn cm8_f32_needs_the_all_f32_subgroup_product() {
    use vk::ComponentTypeKHR as T;
    let f32_8 = vk::CooperativeMatrixPropertiesKHR::default()
        .m_size(8)
        .n_size(8)
        .k_size(8)
        .a_type(T::FLOAT32)
        .b_type(T::FLOAT32)
        .c_type(T::FLOAT32)
        .result_type(T::FLOAT32)
        .scope(vk::ScopeKHR::SUBGROUP);
    assert!(!matrix8_f32(&[]));
    for (what, shape) in [
        ("f16 A", f32_8.a_type(T::FLOAT16)),
        ("f16 B", f32_8.b_type(T::FLOAT16)),
        ("f16 C", f32_8.c_type(T::FLOAT16)),
        ("f16 result", f32_8.result_type(T::FLOAT16)),
        ("workgroup scope", f32_8.scope(vk::ScopeKHR::WORKGROUP)),
        ("16 rows", f32_8.m_size(16)),
        ("16 columns", f32_8.n_size(16)),
        ("16 inner", f32_8.k_size(16)),
    ] {
        assert!(!matrix8_f32(&[shape]), "{what}");
        assert!(matrix8_f32(&[shape, f32_8]), "{what}, then the f32 shape");
    }
}

/// Every Apple G13..G16 has the shape and the layout, unless a switch kept the
/// probe from running. It never runs on GPUs with matrix units. Without a
/// confirmed layout the GEMVs are refused and nothing selects them.
#[test]
fn cm8_f32_gemvs_run_only_with_a_confirmed_layout() {
    let ctx = MetalContext::new().expect("context");
    // `g16` is false under `LILY_G16_KERNELS=0`.
    let probed =
        ctx.g16() && !ctx.matrix_units() && crate::kernels::linear::qg_cm8_enabled();
    assert_eq!(
        ctx.matrix8_f32(),
        probed,
        "8x8 F32 shape {}: the layout is confirmed on an Apple G13..G16 and \
         nowhere else",
        ctx.dev.matrix8_f32_hw
    );
    if ctx.matrix8_f32() {
        ctx.dev.module("qg_cm8_gemv_q5_k_m6").expect("module of a confirmed layout");
    }
    // Each context has a device of its own, so no other test sees this.
    ctx.dev.matrix8_f32.store(false, Ordering::Relaxed);
    for name in ["qg_cm8_gemv_q5_k_m4", "qg_cm8_gemv_q6_k_m8"] {
        let err = ctx.dev.module(name).expect_err(name).to_string();
        assert!(err.contains("which this GPU lacks"), "{name}: {err}");
    }
    assert_eq!(
        crate::kernels::qwen_gguf::trunk_gemv_reduction(&ctx, true),
        crate::kernels::qwen_gguf::GemvReduction::Standard
    );
}

/// Static IQ lookup tables are packed at the exact byte offsets declared in
/// `glm53_quant.glsl` and match `crate::gguf` / `crate::gguf_tables`.
#[test]
fn iq_lut_buffer_matches_gguf_tables() {
    let glsl = include_str!("../../src/kernels/vulkan/glm53_quant.glsl");
    let lut_offset = |macro_name: &str| -> usize {
        for line in glsl.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("#define ") {
                let mut parts = rest.split_whitespace();
                if parts.next() == Some(macro_name) {
                    let raw = parts.next().expect("macro value");
                    return raw
                        .trim_end_matches('u')
                        .parse::<usize>()
                        .expect("u32 offset");
                }
            }
        }
        panic!("missing {macro_name} in glm53_quant.glsl");
    };

    let bytes = build_iq_luts();
    assert_eq!(bytes.len(), IQ_LUTS_BYTES);
    let u32_at = |byte_off: usize, idx: usize| -> u32 {
        let start = byte_off + idx * 4;
        u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap())
    };
    let u64_at = |byte_off: usize, idx: usize| -> u64 {
        u64::from(u32_at(byte_off, 2 * idx))
            | (u64::from(u32_at(byte_off, 2 * idx + 1)) << 32)
    };

    // IQ2_XXS raw grid and f16 grid.
    let off_iq2xxs = lut_offset("GLM53_LUT_IQ2XXS_GRID");
    let off_iq2xxs_h = lut_offset("GLM53_LUT_IQ2XXS_GRID_H");
    for (g, &entry) in crate::gguf::IQ2XXS_GRID.iter().enumerate() {
        assert_eq!(u64_at(off_iq2xxs, g), entry);
        let raw = entry.to_le_bytes();
        for p in 0..4 {
            let word = u32_at(off_iq2xxs_h, 4 * g + p);
            let a = half::f16::from_bits((word & 0xffff) as u16).to_f32();
            let b = half::f16::from_bits((word >> 16) as u16).to_f32();
            assert_eq!(a, f32::from(raw[p]));
            assert_eq!(b, f32::from(raw[p + 4]));
        }
    }
    // IQ2_XXS sign masks.
    let off_signs = lut_offset("GLM53_LUT_IQ2XXS_SIGNS_H");
    for (s, &signs) in crate::gguf::KSIGNS_IQ2XS.iter().enumerate() {
        for p in 0..4 {
            let word = u32_at(off_signs, 4 * s + p);
            let lo = if (signs >> p) & 1 != 0 { 0x8000 } else { 0 };
            let hi = if (signs >> (p + 4)) & 1 != 0 { 0x8000 } else { 0 };
            assert_eq!(word, lo | (hi << 16));
        }
    }
    // Raw IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, and IQ1_S grids.
    let off_iq2xs = lut_offset("GLM53_LUT_IQ2XS_GRID");
    for (g, &entry) in crate::gguf_tables::IQ2XS_GRID.iter().enumerate() {
        assert_eq!(u64_at(off_iq2xs, g), entry);
    }
    let off_iq2s = lut_offset("GLM53_LUT_IQ2S_GRID");
    for (g, &entry) in crate::gguf::IQ2S_GRID.iter().enumerate() {
        assert_eq!(u64_at(off_iq2s, g), entry);
    }
    let off_iq3xxs = lut_offset("GLM53_LUT_IQ3XXS_GRID");
    for (g, &entry) in crate::gguf_tables::IQ3XXS_GRID.iter().enumerate() {
        assert_eq!(u32_at(off_iq3xxs, g), entry);
    }
    let off_iq3s = lut_offset("GLM53_LUT_IQ3S_GRID");
    for (g, &entry) in crate::gguf_tables::IQ3S_GRID.iter().enumerate() {
        assert_eq!(u32_at(off_iq3s, g), entry);
    }
    let off_iq1s = lut_offset("GLM53_LUT_IQ1S_GRID");
    for (g, &entry) in crate::gguf_tables::IQ1S_GRID.iter().enumerate() {
        assert_eq!(u64_at(off_iq1s, g), entry);
    }
    // IQ1_S packed 2-bit ternary grid.
    let off_iq1s_p = lut_offset("GLM53_LUT_IQ1S_GRID_P");
    for (idx, &entry) in crate::gguf_tables::IQ1S_GRID.iter().enumerate() {
        let word = u32_at(off_iq1s_p, idx >> 1);
        let p16 = (word >> (16 * (idx & 1))) & 0xffff;
        let expected = entry.to_le_bytes();
        for (k, &exp) in expected.iter().enumerate() {
            let signed = ((p16 >> (2 * k)) & 3) as i8;
            let val = if signed == 3 { -1i8 } else { signed };
            assert_eq!(val, exp as i8);
        }
    }
    // IQ2_S and IQ2_XS packed 2-bit grids.
    for (off, grid) in [
        (lut_offset("GLM53_LUT_IQ2S_GRID_P"), crate::gguf::IQ2S_GRID.as_slice()),
        (
            lut_offset("GLM53_LUT_IQ2XS_GRID_P"),
            crate::gguf_tables::IQ2XS_GRID.as_slice(),
        ),
    ] {
        for (idx, &entry) in grid.iter().enumerate() {
            let word = u32_at(off, idx >> 1);
            let p16 = (word >> (16 * (idx & 1))) & 0xffff;
            let expected = entry.to_le_bytes();
            for (k, &exp) in expected.iter().enumerate() {
                let decoded = match (p16 >> (2 * k)) & 3 {
                    0 => 8u8,
                    1 => 25u8,
                    2 => 43u8,
                    other => panic!("unexpected packed IQ2 code {other}"),
                };
                assert_eq!(decoded, exp);
            }
        }
    }
}

/// Regression check: IQ quantization SPIR-V kernels must not declare large
/// Function-scope array variables (which `glslc -O` emits for global array
/// initializers and Mesa AGX1 lowers to multi-KB per-thread scratch spills).
#[test]
fn iq_kernels_have_no_large_function_scope_lut_arrays() {
    use std::collections::HashMap;
    // SPIR-V opcodes & constants.
    const OP_TYPE_ARRAY: u16 = 28;
    const OP_TYPE_POINTER: u16 = 32;
    const OP_CONSTANT: u16 = 43;
    const OP_VARIABLE: u16 = 59;
    const STORAGE_FUNCTION: u32 = 7;

    for &(name, spirv) in KERNELS {
        if !(name.contains("iq1") || name.contains("iq2") || name.contains("iq3")) {
            continue;
        }
        assert!(spirv.len() >= 20 && spirv.len().is_multiple_of(4));
        let words: Vec<u32> = spirv
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let mut const_u32: HashMap<u32, u32> = HashMap::new();
        let mut array_len: HashMap<u32, u32> = HashMap::new();
        let mut fn_ptr_len: HashMap<u32, u32> = HashMap::new();
        let mut i = 5;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = (words[i] & 0xffff) as u16;
            assert!(wc >= 1 && i + wc <= words.len(), "malformed SPIR-V in {name}");
            match op {
                OP_CONSTANT if wc == 4 => {
                    const_u32.insert(words[i + 2], words[i + 3]);
                }
                OP_TYPE_ARRAY if wc == 4 => {
                    if let Some(&len) = const_u32.get(&words[i + 3]) {
                        array_len.insert(words[i + 1], len);
                    }
                }
                OP_TYPE_POINTER if wc == 4 && words[i + 2] == STORAGE_FUNCTION => {
                    if let Some(&len) = array_len.get(&words[i + 3]) {
                        fn_ptr_len.insert(words[i + 1], len);
                    }
                }
                OP_VARIABLE if wc >= 4 && words[i + 3] == STORAGE_FUNCTION => {
                    if let Some(&len) = fn_ptr_len.get(&words[i + 1]) {
                        assert!(
                            len < 128,
                            "kernel {name} has Function-scope array of {len} elements"
                        );
                    }
                }
                _ => {}
            }
            i += wc;
        }
    }
}

#[test]
fn parse_aurora_gpu_memory_limit_picks_smallest_nonzero_client_cap() {
    let sample = "\
user_committed 8100000000
user_resident 8100000000
limit 0
client_limit 0
unreclaimable_limit 10865344512
client_unreclaimable_limit 8107589632
";
    assert_eq!(parse_aurora_gpu_memory_limit(sample, true), Some(8_107_589_632));

    let both = "client_limit 12000000000\nclient_unreclaimable_limit 8107589632\n";
    assert_eq!(parse_aurora_gpu_memory_limit(both, true), Some(8_107_589_632));
    // Where the unreclaimable limit does not bound device memory (idle
    // reclaim), only `client_limit` counts.
    assert_eq!(parse_aurora_gpu_memory_limit(both, false), Some(12_000_000_000));
    assert_eq!(parse_aurora_gpu_memory_limit(sample, false), None);

    let unlimited = "client_limit 0\nclient_unreclaimable_limit 0\n";
    assert_eq!(parse_aurora_gpu_memory_limit(unlimited, true), None);
}

/// Host-memory imports stop at the kernel's per-client limit less the
/// headroom, so a large GGUF load reads the rest instead of importing until
/// the kernel refuses.
#[test]
fn import_fits_stops_imports_at_the_limit() {
    use crate::engine::memory::AURORA_HEADROOM;
    const GIB: u64 = 1 << 30;
    // `aurora_import_limit` on a 32 GB M5: the 15 947 677 696-byte share less
    // the headroom.
    let limit = Some(15_947_677_696 - AURORA_HEADROOM);
    assert!(import_fits(0, GIB, limit));
    assert!(import_fits(13 * GIB, GIB, limit));
    assert!(!import_fits(14 * GIB, GIB, limit));
    assert!(import_fits(0, 15_947_677_696 - AURORA_HEADROOM, limit));
    assert!(!import_fits(1, 15_947_677_696 - AURORA_HEADROOM, limit));
    // No limit known: every import is tried.
    assert!(import_fits(u64::MAX, GIB, None));
}

#[test]
fn spirv_needs_matrix16_distinguishes_8x8_and_16x16_kernels() {
    let words = |name: &str| {
        let bytes = kernel_spirv(name).unwrap_or_else(|| {
            panic!("kernel {name} missing from Vulkan SPIR-V table")
        });
        ash::util::read_spv(&mut std::io::Cursor::new(bytes)).unwrap()
    };
    assert!(!spirv_needs_matrix16(&words("gemm_bf16_nt_m8")));
    assert!(!spirv_needs_matrix16(&words("gemm_bf16_nt_bias_m8")));
    assert!(!spirv_needs_matrix16(&words("gemm_bf16_nt_scalar")));
    assert!(spirv_needs_matrix16(&words("gemm_bf16_nt_nax")));
}

/// A large buffer allocated while zeroing is put off is handed over for
/// another thread to zero, unless the host used it already: what was
/// written into it then (a table of the model's) must stay.
#[test]
fn deferred_zeroing_hands_over_only_untouched_large_buffers() {
    let ctx = MetalContext::new().expect("context");
    let len = DEFER_ZEROING_BYTES;
    let zeroing = ctx.defer_zeroing().expect("defer");
    assert!(ctx.defer_zeroing().is_err(), "one at a time");
    let untouched = ctx.new_buffer(len).expect("buffer");
    let small = ctx.new_buffer(len - 1).expect("buffer");
    let table = ctx.new_buffer_with_bytes(&vec![7u8; len]).expect("buffer");
    drop(ctx.new_buffer(len).expect("dropped before the end"));
    let owed = zeroing.finish();
    assert_eq!(owed, [(untouched.contents_unzeroed(), len)]);
    // SAFETY: mapped buffers of these lengths, used by nothing else.
    let bytes = |buf: &Buffer| unsafe {
        std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(), buf.length())
    };
    assert!(bytes(&small).iter().all(|&b| b == 0));
    assert!(bytes(&table).iter().all(|&b| b == 7));

    // Given up on: nothing is owed.
    let zeroing = ctx.defer_zeroing().expect("defer again");
    let kept = ctx.new_buffer(len).expect("buffer");
    drop(zeroing);
    assert!(!kept.unzeroed.get());
    assert!(bytes(&kept).iter().all(|&b| b == 0));
    // Outside a deferral every buffer is zeroed at once.
    assert!(!ctx.new_buffer(len).expect("buffer").unzeroed.get());
}
