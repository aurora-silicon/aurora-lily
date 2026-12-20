// INT8/UINT8 16x16x16 cooperative-matrix (iGeMM16x16x16) grouped Q4 MoE
// kernels and per-32-element activation quantizers for M5 (matrix16_int8).
//
// Each 32-element activation group along K is symmetrically quantized to int8
// in [-127, 127] with float scale `sx = amax / 127` and exact integer code
// sum `qsum = float(sum(q))`, packed directly in MAT_I8_G32 lane order so the
// GEMM loads two uvec2s per 32-deep K group with zero byte shuffling. Q4 affine
// weights (q in 0..15, GS >= 64) are unpacked as raw uint8 nibbles into a 4 KB
// double-buffered shared tile (half of BF16) with zero floating-point weight
// dequantization, multiplied via SINT8 x UINT8 -> SINT32 at 2x BF16 MMA
// throughput, and rescaled once per 32 K elements into fp32 accumulators:
//
//   acc += sx * (sw * float(iacc) + bw * qsum) = dot(x_hat, sw * q_w + bw)
//
// Factoring `sx` outside the affine sum makes zero decoded weights cancel to
// exact 0.0 without F32 rounding drift. Max |iacc| per 32-element group is
// 32 * 127 * 15 = 60,960 << 2^31.

#ifdef KERNEL_cmat_i8_layout_probe
#extension GL_KHR_shader_subgroup_vote : require
#include "matmul.glsl"

#define MatA_i8  coopmat<int8_t,  gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MatB_u8  coopmat<uint8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MatB_i8  coopmat<int8_t,  gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MatC_i32 coopmat<int,     gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

shared int8_t  probe_a[256];
shared uint8_t probe_b[256];
shared int8_t  probe_bs[256];
shared int     probe_c[256];

// Verifies at device init that 16x16x16 SINT8 x {UINT8,SINT8} -> SINT32
// cooperative matrix register layouts match `mat_lane_row/col/a_half/a_odd`
// and produce exact integer dot products (rejecting drivers with a different
// lane layout).
// Buffers: 0 ok_out (U32 [1]). Grid: 1 workgroup of 32 threads.
void main() {
    uint lane = gl_SubgroupInvocationID;
    for (uint e = 0u; e < 8u; ++e) {
        uint idx = lane * 8u + e;
        // Every one of the 256 positions gets a unique byte so no lane
        // permutation (such as (k^8, n^8)) can alias and pass falsely.
        probe_a[idx] = int8_t(int(idx) - 128);
        probe_b[idx] = uint8_t(idx);
        probe_bs[idx] = int8_t(int(idx ^ 0x55u) - 128);
    }
    barrier();

    uint lr = mat_lane_row();
    uint lc = mat_lane_col();
    uint ah = mat_a_half();
    uint ao = mat_a_odd();

    MatA_i8 ma_ref, ma;
    coopMatLoad(ma_ref, probe_a, 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
    bool ok = (ma_ref.length() == 8);
    if (ok) {
        [[unroll]] for (uint e = 0u; e < 8u; ++e) {
            uint r = lr + (e >> 2u);
            uint k = 8u * ah + ao + 2u * (e & 3u);
            ma[e] = probe_a[r * 16u + k];
            ok = ok && (ma[e] == ma_ref[e]);
        }
    }

    MatB_u8 mb_ref, mb;
    coopMatLoad(mb_ref, probe_b, 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
    ok = ok && (mb_ref.length() == 8);
    if (ok) {
        [[unroll]] for (uint e = 0u; e < 8u; ++e) {
            uint k = lr + (e >> 2u);
            uint c = lc + (e & 3u);
            mb[e] = probe_b[k * 16u + c];
            ok = ok && (mb[e] == mb_ref[e]);
        }
    }

    MatB_i8 mbs_ref, mbs;
    coopMatLoad(mbs_ref, probe_bs, 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
    ok = ok && (mbs_ref.length() == 8);
    if (ok) {
        [[unroll]] for (uint e = 0u; e < 8u; ++e) {
            uint k = lr + (e >> 2u);
            uint c = lc + (e & 3u);
            mbs[e] = probe_bs[k * 16u + c];
            ok = ok && (mbs[e] == mbs_ref[e]);
        }
    }

    // Uniform exit on layout mismatch so coopMatMulAdd never consumes a
    // partially initialized matrix.
    if (!subgroupAll(ok)) {
        if (lane == 0u) {
            U32(arg(0)).v[0] = 0u;
        }
        return;
    }

    MatC_i32 mc = coopMatMulAdd(ma, mb, MatC_i32(0));
    ok = ok && (mc.length() == 8);
    coopMatStore(mc, probe_c, 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
    barrier();
    if (ok) {
        [[unroll]] for (uint e = 0u; e < 8u; ++e) {
            uint r = lr + (e >> 2u);
            uint c = lc + (e & 3u);
            int ref = 0;
            for (uint k = 0u; k < 16u; ++k) {
                ref += int(probe_a[r * 16u + k]) * int(probe_b[k * 16u + c]);
            }
            ok = ok && (mc[e] == ref) && (probe_c[r * 16u + c] == ref);
        }
    }
    barrier();

    MatC_i32 mcs = coopMatMulAdd(ma, mbs, MatC_i32(0));
    ok = ok && (mcs.length() == 8);
    coopMatStore(mcs, probe_c, 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
    barrier();
    if (ok) {
        [[unroll]] for (uint e = 0u; e < 8u; ++e) {
            uint r = lr + (e >> 2u);
            uint c = lc + (e & 3u);
            int ref = 0;
            for (uint k = 0u; k < 16u; ++k) {
                ref += int(probe_a[r * 16u + k]) * int(probe_bs[k * 16u + c]);
            }
            ok = ok && (mcs[e] == ref) && (probe_c[r * 16u + c] == ref);
        }
    }

    bool all_ok = subgroupAll(ok);
    if (lane == 0u) {
        U32(arg(0)).v[0] = all_ok ? 1u : 0u;
    }
}
#endif

#if defined(KERNEL_quant_bf16_to_i8_g32) || defined(KERNEL_gather_quant_i8_g32) || \
    defined(KERNEL_silu_mul_quant_i8_g32)

#include "int8_act.glsl"

// Loads 4 consecutive BF16 values as vec4 with explicit exponent-bit Inf/NaN
// detection (`fault`), using a single 8-byte U32x2 load when 4-byte aligned.
vec4 qgi_load_bf4(uint64_t row_ptr, uint idx4, bool aligned4, out bool fault) {
    if (aligned4) return i8a_bf4_bits(U32x2(row_ptr).v[idx4], fault);
    U16 u = U16(row_ptr);
    uint at = idx4 * 4u;
    uint w0 = uint(u.v[at]) | (uint(u.v[at + 1u]) << 16u);
    uint w1 = uint(u.v[at + 2u]) | (uint(u.v[at + 3u]) << 16u);
    return i8a_bf4_bits(uvec2(w0, w1), fault);
}

#ifdef KERNEL_quant_bf16_to_i8_g32
// Buffers: 0 x (BF16 [S, K]), 1 aq (U32 [S, K/4]), 2 meta (F32 [S, K/16]).
// Params: 3 S, 4 K. Grid: Threadgroups (ceil(K/32 / 16), min(S, 32768), ceil(S/32768)),
// threadgroup (128, 1, 1) — 4 subgroups x 4 groups = 16 groups (512 elems) per TG.
void main() {
    uint S = arg_u32(3), K = arg_u32(4);
    uint g = gl_WorkGroupID.x * 16u + gl_SubgroupID * 4u + (gl_SubgroupInvocationID >> 3u);
    uint row = gl_WorkGroupID.y + gl_WorkGroupID.z * 32768u;
    uint groups = K >> 5u;
    bool live = (row < S && g < groups);
    vec4 v = vec4(0.0);
    bool fault = false;
    uint64_t aq_row = 0ul;
    uint64_t meta_row = 0ul;
    if (live) {
        uint sub = gl_SubgroupInvocationID & 7u;
        uint64_t x_base = arg(0);
        bool aligned4 = (x_base & 3u) == 0u;
        uint64_t x_row = x_base + uint64_t(row) * (2u * K);
        aq_row = arg(1) + uint64_t(row) * K;
        meta_row = arg(2) + uint64_t(row) * (8u * groups);
        v = qgi_load_bf4(x_row, g * 8u + sub, aligned4, fault);
    }
    i8a_quant_group_g32_x4(v, fault, live, aq_row, meta_row, g);
}
#endif

#ifdef KERNEL_gather_quant_i8_g32
// Fuses gather_rows_bf16 + quant_bf16_to_i8_g32:
// Buffers: 0 x (BF16 [M, K]), 1 ids (U32 [S]), 2 aq (U32 [S, K/4]),
//          3 meta (F32 [S, K/16]).
// Params: 4 S, 5 K.
void main() {
    uint S = arg_u32(4), K = arg_u32(5);
    uint g = gl_WorkGroupID.x * 16u + gl_SubgroupID * 4u + (gl_SubgroupInvocationID >> 3u);
    uint row = gl_WorkGroupID.y + gl_WorkGroupID.z * 32768u;
    uint groups = K >> 5u;
    bool live = (row < S && g < groups);
    vec4 v = vec4(0.0);
    bool fault = false;
    uint64_t aq_row = 0ul;
    uint64_t meta_row = 0ul;
    if (live) {
        uint sub = gl_SubgroupInvocationID & 7u;
        uint src_row = U32(arg(1)).v[row];
        uint64_t x_base = arg(0);
        bool aligned4 = (x_base & 3u) == 0u;
        uint64_t x_row = x_base + uint64_t(src_row) * (2u * K);
        aq_row = arg(2) + uint64_t(row) * K;
        meta_row = arg(3) + uint64_t(row) * (8u * groups);
        v = qgi_load_bf4(x_row, g * 8u + sub, aligned4, fault);
    }
    i8a_quant_group_g32_x4(v, fault, live, aq_row, meta_row, g);
}
#endif

#ifdef KERNEL_silu_mul_quant_i8_g32
// Fuses silu_mul_bf16(gate, up) + quant_bf16_to_i8_g32:
// Buffers: 0 gate (BF16 [S, K]), 1 up (BF16 [S, K]), 2 aq (U32 [S, K/4]),
//          3 meta (F32 [S, K/16]).
// Params: 4 S, 5 K.
void main() {
    uint S = arg_u32(4), K = arg_u32(5);
    uint g = gl_WorkGroupID.x * 16u + gl_SubgroupID * 4u + (gl_SubgroupInvocationID >> 3u);
    uint row = gl_WorkGroupID.y + gl_WorkGroupID.z * 32768u;
    uint groups = K >> 5u;
    bool live = (row < S && g < groups);
    vec4 v = vec4(0.0);
    bool fault = false;
    uint64_t aq_row = 0ul;
    uint64_t meta_row = 0ul;
    if (live) {
        uint sub = gl_SubgroupInvocationID & 7u;
        uint64_t off = uint64_t(row) * (2u * K);
        uint64_t g_base = arg(0), u_base = arg(1);
        bool g_fault = false, u_fault = false;
        vec4 gv = qgi_load_bf4(g_base + off, g * 8u + sub, (g_base & 3u) == 0u, g_fault);
        vec4 uv = qgi_load_bf4(u_base + off, g * 8u + sub, (u_base & 3u) == 0u, u_fault);
        v = (gv / (1.0 + exp(-gv))) * uv;
        fault = g_fault || u_fault || i8a_f32x4_not_finite(v);
        aq_row = arg(2) + uint64_t(row) * K;
        meta_row = arg(3) + uint64_t(row) * (8u * groups);
    }
    i8a_quant_group_g32_x4(v, fault, live, aq_row, meta_row, g);
}
#endif

#endif

#if defined(KERNEL_gemm_q4_nt_nax_i8_grouped_t32x4) || defined(KERNEL_gemm_q4_nt_nax_i8_grouped_t64x4) || \
    defined(KERNEL_gemm_q8_nt_nax_i8_grouped_t32x4) || defined(KERNEL_gemm_q8_nt_nax_i8_grouped_t64x4)
#if defined(KERNEL_gemm_q4_nt_nax_i8_grouped_t32x4) || defined(KERNEL_gemm_q8_nt_nax_i8_grouped_t32x4)
#define QGI_BM 32u
#else
#define QGI_BM 64u
#endif
#if defined(KERNEL_gemm_q8_nt_nax_i8_grouped_t32x4) || defined(KERNEL_gemm_q8_nt_nax_i8_grouped_t64x4)
#define QGI_BITS 8
#else
#define QGI_BITS 4
#endif

#include "matmul.glsl"

#define MatA_i8  coopmat<int8_t,  gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MatB_u8  coopmat<uint8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MatC_i32 coopmat<int,     gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

#define MAT_I8_OF_WORDS(m, w0, w1)                                                            \
    {                                                                                         \
        i8vec4 a0 = i8vec4(unpack8(w0));                                                      \
        i8vec4 a1 = i8vec4(unpack8(w1));                                                      \
        m[0] = a0.x; m[1] = a0.y; m[2] = a0.z; m[3] = a0.w;                                   \
        m[4] = a1.x; m[5] = a1.y; m[6] = a1.z; m[7] = a1.w;                                   \
    }

#define MAT_U8_OF_VEC2(m, v)                                                                  \
    {                                                                                         \
        uvec2 bv = v;                                                                         \
        u8vec4 b0 = unpack8(bv.x);                                                            \
        u8vec4 b1 = unpack8(bv.y);                                                            \
        m[0] = b0.x; m[1] = b0.y; m[2] = b0.z; m[3] = b0.w;                                   \
        m[4] = b1.x; m[5] = b1.y; m[6] = b1.z; m[7] = b1.w;                                   \
    }

#define QGI_STEP 64u
// Two 4 KB tiles (8 KB total): vector (k - k0) / 2 * 16 + n / 4 holds raw Q4
// nibbles (as uint8) at k and k + 1 of weight rows n .. n + 3.
shared uvec2 qgi_tile[2u * QGI_STEP * 8u];
// Two 512 B scale/bias tables for the 64 weight rows of the active K step.
shared vec2 qgi_sb[2u * 64u];

void qgi_unpack_u8(uint64_t codes, BF16 scales, BF16 biases, uint words, uint groups,
                   uint g_shift, uint b_row0, uint k0, uint tid, uint tile_at, uint sb_at) {
    uint quad = tid & 15u, k_off = 8u * (tid >> 4u);
    if (tid < 16u) {
        uint p = (b_row0 + 4u * quad) * groups + (k0 >> g_shift);
        [[unroll]] for (uint r = 0u; r < 4u; ++r) {
            qgi_sb[sb_at + 4u * quad + r] =
                vec2(float(scales.v[p + r * groups]), float(biases.v[p + r * groups]));
        }
    }
#if QGI_BITS == 4
    U32 code = U32(codes);
    uint c = 4u * quad * words + (k0 + k_off) / 8u;
    uvec4 word = uvec4(code.v[c], code.v[c + words], code.v[c + 2u * words], code.v[c + 3u * words]);
    uint at = tile_at + k_off * 8u + quad;
    [[unroll]] for (uint i = 0u; i < 4u; ++i) {
        uvec4 q0 = (word >> (8u * i)) & 0xFu;
        uvec4 q1 = (word >> (8u * i + 4u)) & 0xFu;
        uint p0 = q0.x | (q0.y << 8u) | (q0.z << 16u) | (q0.w << 24u);
        uint p1 = q1.x | (q1.y << 8u) | (q1.z << 16u) | (q1.w << 24u);
        qgi_tile[at + 16u * i] = uvec2(p0, p1);
    }
#else
    // Raw unsigned 8-bit MLX affine codes (4 bytes per uint32 word), unpacked
    // directly as uint8 into the same double-buffered 4 KB tile (zero FP
    // dequant, zero XOR flip: SINT8 x UINT8 -> SINT32 handles 0..255 natively;
    // max |iacc| per 32-group is 32 * 127 * 255 = 1,036,320 << 2^31).
    U32x2 code2 = U32x2(codes);
    uint w2 = words >> 1u;
    uint c = 4u * quad * w2 + (k0 + k_off) / 8u;
    uvec2 r0 = code2.v[c];
    uvec2 r1 = code2.v[c + w2];
    uvec2 r2 = code2.v[c + 2u * w2];
    uvec2 r3 = code2.v[c + 3u * w2];
    uint at = tile_at + k_off * 8u + quad;
    [[unroll]] for (uint i = 0u; i < 2u; ++i) {
        uint sh0 = 16u * i;
        uint sh1 = sh0 + 8u;
        uint p0 = ((r0.x >> sh0) & 0xffu) | (((r1.x >> sh0) & 0xffu) << 8u)
                | (((r2.x >> sh0) & 0xffu) << 16u) | (((r3.x >> sh0) & 0xffu) << 24u);
        uint p1 = ((r0.x >> sh1) & 0xffu) | (((r1.x >> sh1) & 0xffu) << 8u)
                | (((r2.x >> sh1) & 0xffu) << 16u) | (((r3.x >> sh1) & 0xffu) << 24u);
        qgi_tile[at + 16u * i] = uvec2(p0, p1);
    }
    [[unroll]] for (uint i = 0u; i < 2u; ++i) {
        uint sh0 = 16u * i;
        uint sh1 = sh0 + 8u;
        uint p0 = ((r0.y >> sh0) & 0xffu) | (((r1.y >> sh0) & 0xffu) << 8u)
                | (((r2.y >> sh0) & 0xffu) << 16u) | (((r3.y >> sh0) & 0xffu) << 24u);
        uint p1 = ((r0.y >> sh1) & 0xffu) | (((r1.y >> sh1) & 0xffu) << 8u)
                | (((r2.y >> sh1) & 0xffu) << 16u) | (((r3.y >> sh1) & 0xffu) << 24u);
        qgi_tile[at + 16u * (i + 2u)] = uvec2(p0, p1);
    }
#endif
}

// Buffers: 0 codes, 1 scales, 2 biases, 3 aq (U32 [S, K/4]), 4 meta (F32 [S, K/16]),
//          5 C (BF16 [S, N]), 6 blocks (U32 [n_blocks, 4]).
// Params: 7 K, 8 N, 9 GS.
void main() {
    uint64_t codes = arg(0), aq_ptr = arg(3), meta_ptr = arg(4), c = arg(5);
    BF16 scales = BF16(arg(1)), biases = BF16(arg(2));
    uvec4 blk = U32x4(arg(6)).v[threadgroup_position_in_grid.x];
    if (blk.x >= blk.w) return;
    uint K = arg_u32(7), N = arg_u32(8), GS = arg_u32(9);
    uint m0 = blk.x, b_row0 = blk.y, n0 = blk.z, m_end = blk.w;
    uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
    uint words = (QGI_BITS == 4) ? (K / 8u) : (K / 4u);
    uint groups = K / GS, g_shift = uint(findMSB(GS));

    uint rows = min(m_end - m0, QGI_BM);
    codes += uint64_t(b_row0) * (4u * words);
    uint K8 = K >> 3u;
    uint K32 = K >> 5u;
    U32x2 aq = U32x2(aq_ptr + uint64_t(m0) * K);
    F32 am = F32(meta_ptr + uint64_t(m0) * (8u * K32));

    uint lane_row = mat_lane_row(), lane_col = mat_lane_col();
    uint pair_idx = 2u * mat_a_odd() + mat_a_half();
    uint lane_at = (lane_row >> 1u) * 16u + (lane_col >> 2u);

    uint row0 = 16u * sg;
    bool working = row0 < rows;
    uint a_row0 = min(row0 + lane_row, rows - 1u);
    uint a_row1 = min(row0 + lane_row + 1u, rows - 1u);
    uint aq_base0 = a_row0 * K8 + pair_idx;
    uint aq_base1 = a_row1 * K8 + pair_idx;
    uint am_base0 = a_row0 * (2u * K32);
    uint am_base1 = a_row1 * (2u * K32);

    float acc0[8], acc1[8], acc2[8], acc3[8];
    [[unroll]] for (uint e = 0u; e < 8u; ++e) {
        acc0[e] = 0.0; acc1[e] = 0.0; acc2[e] = 0.0; acc3[e] = 0.0;
    }

    for (uint k0 = 0u; k0 < K; k0 += QGI_STEP) {
        uint parity = (k0 / QGI_STEP) & 1u;
        uint tile_at = parity * (QGI_STEP * 8u);
        uint sb_at = parity * 64u;
        qgi_unpack_u8(codes, scales, biases, words, groups, g_shift, b_row0, k0, tid, tile_at, sb_at);
        barrier();
        if (working) {
            vec4 sw0, bw0, sw1, bw1, sw2, bw2, sw3, bw3;
            [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                vec2 p0 = qgi_sb[sb_at + lane_col + j];
                vec2 p1 = qgi_sb[sb_at + 16u + lane_col + j];
                vec2 p2 = qgi_sb[sb_at + 32u + lane_col + j];
                vec2 p3 = qgi_sb[sb_at + 48u + lane_col + j];
                sw0[j] = p0.x; bw0[j] = p0.y;
                sw1[j] = p1.x; bw1[j] = p1.y;
                sw2[j] = p2.x; bw2[j] = p2.y;
                sw3[j] = p3.x; bw3[j] = p3.y;
            }
            [[unroll]] for (uint h32 = 0u; h32 < 2u; ++h32) {
                uint g32 = (k0 >> 5u) + h32;
                uvec2 va0 = aq.v[aq_base0 + g32 * 4u];
                uvec2 va1 = aq.v[aq_base1 + g32 * 4u];
                float sx0 = am.v[am_base0 + 2u * g32];
                float xs0 = am.v[am_base0 + 2u * g32 + 1u];
                float sx1 = am.v[am_base1 + 2u * g32];
                float xs1 = am.v[am_base1 + 2u * g32 + 1u];

                uint b_at0 = tile_at + lane_at + (32u * h32) * 8u;
                uint b_at1 = b_at0 + 16u * 8u;

                MatA_i8 ma0, ma1;
                MAT_I8_OF_WORDS(ma0, va0.x, va1.x)
                MAT_I8_OF_WORDS(ma1, va0.y, va1.y)

                // Blocks 0 and 1
                {
                    uvec2 b00 = qgi_tile[b_at0], b01 = qgi_tile[b_at0 + 4u];
                    uvec2 b10 = qgi_tile[b_at1], b11 = qgi_tile[b_at1 + 4u];
                    MatC_i32 ia0 = MatC_i32(0), ia1 = MatC_i32(0);
                    MatB_u8 mb;
                    MAT_U8_OF_VEC2(mb, b00) ia0 = coopMatMulAdd(ma0, mb, ia0);
                    MAT_U8_OF_VEC2(mb, b01) ia1 = coopMatMulAdd(ma0, mb, ia1);
                    MAT_U8_OF_VEC2(mb, b10) ia0 = coopMatMulAdd(ma1, mb, ia0);
                    MAT_U8_OF_VEC2(mb, b11) ia1 = coopMatMulAdd(ma1, mb, ia1);
                    [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                        acc0[j]      = fma(sx0, fma(sw0[j], float(ia0[j]),      bw0[j] * xs0), acc0[j]);
                        acc0[4u + j] = fma(sx1, fma(sw0[j], float(ia0[4u + j]), bw0[j] * xs1), acc0[4u + j]);
                        acc1[j]      = fma(sx0, fma(sw1[j], float(ia1[j]),      bw1[j] * xs0), acc1[j]);
                        acc1[4u + j] = fma(sx1, fma(sw1[j], float(ia1[4u + j]), bw1[j] * xs1), acc1[4u + j]);
                    }
                }
                // Blocks 2 and 3
                {
                    uvec2 b02 = qgi_tile[b_at0 + 8u], b03 = qgi_tile[b_at0 + 12u];
                    uvec2 b12 = qgi_tile[b_at1 + 8u], b13 = qgi_tile[b_at1 + 12u];
                    MatC_i32 ia2 = MatC_i32(0), ia3 = MatC_i32(0);
                    MatB_u8 mb;
                    MAT_U8_OF_VEC2(mb, b02) ia2 = coopMatMulAdd(ma0, mb, ia2);
                    MAT_U8_OF_VEC2(mb, b03) ia3 = coopMatMulAdd(ma0, mb, ia3);
                    MAT_U8_OF_VEC2(mb, b12) ia2 = coopMatMulAdd(ma1, mb, ia2);
                    MAT_U8_OF_VEC2(mb, b13) ia3 = coopMatMulAdd(ma1, mb, ia3);
                    [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                        acc2[j]      = fma(sx0, fma(sw2[j], float(ia2[j]),      bw2[j] * xs0), acc2[j]);
                        acc2[4u + j] = fma(sx1, fma(sw2[j], float(ia2[4u + j]), bw2[j] * xs1), acc2[4u + j]);
                        acc3[j]      = fma(sx0, fma(sw3[j], float(ia3[j]),      bw3[j] * xs0), acc3[j]);
                        acc3[4u + j] = fma(sx1, fma(sw3[j], float(ia3[4u + j]), bw3[j] * xs1), acc3[4u + j]);
                    }
                }
            }
        }
    }

    if (!working) return;
    uint64_t c_rows = c + uint64_t(m0) * (2u * N);
    bool c_wide = (c_rows & 3u) == 0u;
    uint col = n0 + lane_col;
#define QGI_STORE(acc, i)                                                                     \
    [[unroll]] for (uint h = 0u; h < 2u; ++h) {                                               \
        uint row = row0 + lane_row + h;                                                       \
        if (row < rows) {                                                                     \
            vec4 v = vec4(acc[4u * h], acc[4u * h + 1u], acc[4u * h + 2u], acc[4u * h + 3u]); \
            if (c_wide) {                                                                     \
                MAT_STORE_HALF(c_rows, row * N + col + 16u * i, v);                           \
            } else {                                                                          \
                MAT_STORE_HALF_UNALIGNED(c_rows, row * N + col + 16u * i, v);                 \
            }                                                                                 \
        }                                                                                     \
    }
    QGI_STORE(acc0, 0u)
    QGI_STORE(acc1, 1u)
    QGI_STORE(acc2, 2u)
    QGI_STORE(acc3, 3u)
#undef QGI_STORE
}
#endif
