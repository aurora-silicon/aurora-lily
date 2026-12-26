// Shared reusable 8x8x8 FP16 -> FP32 cooperative-matrix FlashAttention core
// for non-NAX GPUs exposing `VK_KHR_cooperative_matrix` + `shaderFloat16`
// (`ctx.matrix8_f16()` without `ctx.matrix_units()`).
//
// Zero `BFloat16`, `Int8`, or `GroupNonUniformArithmetic` SPIR-V capabilities:
// all BF16 I/O uses 16-bit integer RNE (`LILY_BF16_BITS`) and all subgroup
// reductions use `subgroupShuffleXor` butterfly trees so the same SPIR-V runs
// on both M1 (G13G) and M4 (G16G).
//
// Every instantiation stays strictly <= 16 KiB of shared memory (2 threadgroups
// per GPU core on AGX) with 128 threads (4 subgroups):
//   - Row-split core (D in {64, 72}): BQ = 32, BK = 32, Q resident in registers,
//     separate K/V tiles (2 workgroup barriers per 32-key tile), 14.25–15.25 KiB.
//   - Col-split core (D in {128, 256, 512}):
//       D = 128: BQ = 16, BK = 32, single-shot 32x128 K/V staging overlapped
//                with softmax (4 workgroup barriers per 32-key tile), 15.3 KiB.
//       D = 256: BQ = 16, BK = 32, 4x64 K slices + 4x8 V slices, 15.3 KiB.
//       D = 512: BQ = 8,  BK = 32, 8x64 K slices + 2x4x8 V slices, 14.65 KiB.
//
// All masking regimes (bidirectional packed multi-sequence, causal packed
// multi-sequence, and bidirectional sliding-window attention) unify cleanly as
// per-row half-open key intervals `[row_lo[r], row_hi[r])`, with an automatic
// branch-free interior K-tile fast path whenever `[k0, k0 + BK)` lies inside
// every active row's interval.

#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_vote : require
#pragma use_vulkan_memory_model

#define EM8_A coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA>
#define EM8_B coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB>
#define EM8_C coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>

#define EM8_NEG_INF (-1.0 / 0.0)
#define EM8_LOG2E 1.4426950408889634

void em8_sg_barrier() {
    controlBarrier(
        gl_ScopeSubgroup,
        gl_ScopeSubgroup,
        gl_StorageSemanticsShared,
        gl_SemanticsAcquireRelease
    );
}

// 32-lane subgroup reductions using only `subgroupShuffleXor` (no
// `GroupNonUniformArithmetic` capability required).
float em8_sg_max32(float v) {
    v = max(v, subgroupShuffleXor(v, 16u));
    v = max(v, subgroupShuffleXor(v, 8u));
    v = max(v, subgroupShuffleXor(v, 4u));
    v = max(v, subgroupShuffleXor(v, 2u));
    v = max(v, subgroupShuffleXor(v, 1u));
    return v;
}

float em8_sg_sum32(float v) {
    v += subgroupShuffleXor(v, 16u);
    v += subgroupShuffleXor(v, 8u);
    v += subgroupShuffleXor(v, 4u);
    v += subgroupShuffleXor(v, 2u);
    v += subgroupShuffleXor(v, 1u);
    return v;
}

float em8_sg_max16(float v) {
    v = max(v, subgroupShuffleXor(v, 1u));
    v = max(v, subgroupShuffleXor(v, 2u));
    v = max(v, subgroupShuffleXor(v, 4u));
    v = max(v, subgroupShuffleXor(v, 8u));
    return v;
}

float em8_sg_sum16(float v) {
    v += subgroupShuffleXor(v, 1u);
    v += subgroupShuffleXor(v, 2u);
    v += subgroupShuffleXor(v, 4u);
    v += subgroupShuffleXor(v, 8u);
    return v;
}

float em8_sg_max8(float v) {
    v = max(v, subgroupShuffleXor(v, 1u));
    v = max(v, subgroupShuffleXor(v, 2u));
    v = max(v, subgroupShuffleXor(v, 4u));
    return v;
}

float em8_sg_sum8(float v) {
    v += subgroupShuffleXor(v, 1u);
    v += subgroupShuffleXor(v, 2u);
    v += subgroupShuffleXor(v, 4u);
    return v;
}

float16_t em8_f16_lo(uint w) {
    return uint16BitsToFloat16(uint16_t(w));
}

float16_t em8_f16_hi(uint w) {
    return uint16BitsToFloat16(uint16_t(w >> 16u));
}

f16vec2 em8_bf16_pair_to_f16(uint w) {
    const float v0 = clamp(uintBitsToFloat(w << 16u), -65504.0, 65504.0);
    const float v1 = clamp(uintBitsToFloat(w & 0xffff0000u), -65504.0, 65504.0);
    return f16vec2(float16_t(v0), float16_t(v1));
}

void em8_store_bf16_pair(uint64_t row_addr, uint col_even, float v0, float v1) {
    const uint16_t b0 = bf16_bits(v0);
    const uint16_t b1 = bf16_bits(v1);
    if ((row_addr & 3ul) == 0ul) {
        U32(row_addr).v[col_even >> 1u] = uint(b0) | (uint(b1) << 16u);
    } else {
        U16 dst = U16(row_addr);
        dst.v[col_even] = b0;
        dst.v[col_even + 1u] = b1;
    }
}

void em8_store_f32_pair(uint64_t row_addr, uint col_even, float v0, float v1) {
    F32 dst = F32(row_addr);
    dst.v[col_even] = v0;
    dst.v[col_even + 1u] = v1;
}

// Store 8 packed FP16 values from a 16-byte `uvec4` into a shared `float16_t` array.
#define EM8_STORE_F16_X8(ARR, DST, RAW)                     \
    do {                                                    \
        const uvec4 _r = (RAW);                             \
        const uint _d = (DST);                              \
        (ARR)[_d + 0u] = em8_f16_lo(_r.x);                  \
        (ARR)[_d + 1u] = em8_f16_hi(_r.x);                  \
        (ARR)[_d + 2u] = em8_f16_lo(_r.y);                  \
        (ARR)[_d + 3u] = em8_f16_hi(_r.y);                  \
        (ARR)[_d + 4u] = em8_f16_lo(_r.z);                  \
        (ARR)[_d + 5u] = em8_f16_hi(_r.z);                  \
        (ARR)[_d + 6u] = em8_f16_lo(_r.w);                  \
        (ARR)[_d + 7u] = em8_f16_hi(_r.w);                  \
    } while (false)

// Zero 8 `float16_t` entries in a shared array.
#define EM8_ZERO_F16_X8(ARR, DST)                           \
    do {                                                    \
        const uint _d = (DST);                              \
        [[unroll]] for (uint _z = 0u; _z < 8u; ++_z) {      \
            (ARR)[_d + _z] = float16_t(0.0);                \
        }                                                   \
    } while (false)

// Convert 8 packed BF16 values from a 16-byte `uvec4` into a shared `float16_t` array.
#define EM8_STORE_BF16_AS_F16_X8(ARR, DST, RAW)             \
    do {                                                    \
        const uvec4 _r = (RAW);                             \
        const uint _d = (DST);                              \
        const f16vec2 _h0 = em8_bf16_pair_to_f16(_r.x);     \
        const f16vec2 _h1 = em8_bf16_pair_to_f16(_r.y);     \
        const f16vec2 _h2 = em8_bf16_pair_to_f16(_r.z);     \
        const f16vec2 _h3 = em8_bf16_pair_to_f16(_r.w);     \
        (ARR)[_d + 0u] = _h0.x; (ARR)[_d + 1u] = _h0.y;     \
        (ARR)[_d + 2u] = _h1.x; (ARR)[_d + 3u] = _h1.y;     \
        (ARR)[_d + 4u] = _h2.x; (ARR)[_d + 5u] = _h2.y;     \
        (ARR)[_d + 6u] = _h3.x; (ARR)[_d + 7u] = _h3.y;     \
    } while (false)

// Rescale `COUNT` (1..4) `EM8_C` fragments through a per-subgroup scratch slice
// `SCRATCH[BASE .. BASE + 64 * COUNT - 1]` with exact RAW and WAR subgroup barriers.
#define EM8_RESCALE_BATCH(FRAG_ARR, START, COUNT, SCRATCH, BASE, E0, E1, ALPHA)  \
    do {                                                                         \
        [[unroll]] for (uint _b = 0u; _b < (COUNT); ++_b) {                      \
            coopMatStore(                                                        \
                (FRAG_ARR)[(START) + _b],                                        \
                (SCRATCH),                                                       \
                (BASE) + 64u * _b,                                               \
                8u,                                                              \
                gl_CooperativeMatrixLayoutRowMajor                               \
            );                                                                   \
        }                                                                        \
        em8_sg_barrier();                                                        \
        [[unroll]] for (uint _b = 0u; _b < (COUNT); ++_b) {                      \
            (SCRATCH)[(BASE) + 64u * _b + (E0)] *= (ALPHA);                      \
            (SCRATCH)[(BASE) + 64u * _b + (E1)] *= (ALPHA);                      \
        }                                                                        \
        em8_sg_barrier();                                                        \
        [[unroll]] for (uint _b = 0u; _b < (COUNT); ++_b) {                      \
            coopMatLoad(                                                         \
                (FRAG_ARR)[(START) + _b],                                        \
                (SCRATCH),                                                       \
                (BASE) + 64u * _b,                                               \
                8u,                                                              \
                gl_CooperativeMatrixLayoutRowMajor                               \
            );                                                                   \
        }                                                                        \
        em8_sg_barrier();                                                        \
    } while (false)
