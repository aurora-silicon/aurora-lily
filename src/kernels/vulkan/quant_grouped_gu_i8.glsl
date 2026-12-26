// Paired Gate+Up INT8/UINT8 16x16x16 cooperative-matrix grouped Q4/Q8 affine
// MoE kernel with fused BF16-rounded SiLU(gate) * up and direct MAT_I8_G32
// quantization into the Down projection's activation buffer.
//
// Both tile variants use the exact 9,216-byte double-buffered XOR-swizzled
// shared tile of quant_grouped_i8.glsl (3 WGs/core = 384 threads/core on AGX3),
// 1 barrier per 64-K step, workgroup-uniform base pointers (`sg < 2` stages
// 32 rows of W_gate into quads 0..7, `sg >= 2` stages 32 rows of W_up into
// quads 8..15), 0:0 spills:fills, and 0 loop CF drains:
//
// - t32x4 (32 M x 32 N, 128 threads = 4 SGs, grid = n_blocks * 2): 2 M x 2 kind
//   subgroup split (`sg_m = sg & 1`, `sg_kind = sg >> 1`), 2 accumulators/SG
//   (16 float GPRs, low register pressure, 0:0 spills). In the epilogue, gate
//   subgroups park odd rows (h = 1) and up subgroups park even rows (h = 0)
//   into the inactive ping-pong half of `qgu_tile` (zero WAR hazard, zero extra
//   SMEM, 1 barrier); all 4 subgroups then quantize 1 row/lane in registers.
// - t64x4 (64 M x 32 N, 128 threads = 4 SGs, grid = n_blocks * 2): 4 M x 1 N
//   subgroup split (`row0 = 16 * sg`), 4 accumulators/SG (gate acc0/acc1 + up
//   acc2/acc3, 2x activation reuse, 0:0 spills, 0 loop CF drains), zero
//   epilogue barrier.

#if defined(KERNEL_gemm_q4_nt_nax_i8_grouped_gu_t32x4) || \
    defined(KERNEL_gemm_q8_nt_nax_i8_grouped_gu_t32x4)
#define QGU_BM 32u
#define QGU_T32
#else
#define QGU_BM 64u
#endif

#if defined(KERNEL_gemm_q8_nt_nax_i8_grouped_gu_t32x4) || \
    defined(KERNEL_gemm_q8_nt_nax_i8_grouped_gu_t64x4)
#define QGU_BITS 8
#else
#define QGU_BITS 4
#endif

#define MatA_i8  coopmat<int8_t,  gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MatB_u8  coopmat<uint8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MatC_i32 coopmat<int,     gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

#define QGU_MAT_I8_OF_WORDS(m, w0, w1)                                                        \
    {                                                                                         \
        i8vec4 a0 = i8vec4(unpack8(w0));                                                      \
        i8vec4 a1 = i8vec4(unpack8(w1));                                                      \
        m[0] = a0.x; m[1] = a0.y; m[2] = a0.z; m[3] = a0.w;                                   \
        m[4] = a1.x; m[5] = a1.y; m[6] = a1.z; m[7] = a1.w;                                   \
    }

#define QGU_MAT_U8_OF_VEC2(m, v)                                                              \
    {                                                                                         \
        uvec2 bv = v;                                                                         \
        u8vec4 b0 = unpack8(bv.x);                                                            \
        u8vec4 b1 = unpack8(bv.y);                                                            \
        m[0] = b0.x; m[1] = b0.y; m[2] = b0.z; m[3] = b0.w;                                   \
        m[4] = b1.x; m[5] = b1.y; m[6] = b1.z; m[7] = b1.w;                                   \
    }

#define QGU_STEP 64u
// Two 4 KB ping-pong tiles (8,192 B total): quads 0..7 hold 32 rows of W_gate,
// quads 8..15 hold 32 rows of W_up, XOR-swizzled for conflict-free MatB_u8 loads.
// In t32x4's epilogue, the inactive half (`cur * 512u`, since `cur` flipped at
// loop end) is reused for the even/odd row BF16 handoff (zero WAR hazard).
shared uvec2 qgu_tile[2u * QGU_STEP * 8u];
// Two 512 B scale/bias tables (1,024 B total): 0..31 = gate, 32..63 = up.
// Total SMEM = 9,216 B (3 WGs/core = 384 threads/core on AGX3).
shared vec2 qgu_sb[2u * 64u];

void qgu_store_sb(uint sb_dst, bfloat16_t ns, bfloat16_t nb) {
    qgu_sb[sb_dst] = vec2(float(ns), float(nb));
}

#if QGU_BITS == 4
void qgu_store_w(uvec4 w, uint r_in_q, uint quad, uint k_base, uint tile_at) {
    bool b0 = (r_in_q & 1u) != 0u;
    uvec2 keep1 = b0 ? w.zw : w.xy;
    uvec2 send1 = b0 ? w.xy : w.zw;
    uvec2 recv1 = subgroupShuffleXor(send1, 2u);
    uvec2 pair_lo = b0 ? recv1 : keep1;
    uvec2 pair_hi = b0 ? keep1 : recv1;

    bool b1 = (r_in_q & 2u) != 0u;
    uvec2 keep2 = b1 ? uvec2(pair_lo.y, pair_hi.y) : uvec2(pair_lo.x, pair_hi.x);
    uvec2 send2 = b1 ? uvec2(pair_lo.x, pair_hi.x) : uvec2(pair_lo.y, pair_hi.y);
    uvec2 recv2 = subgroupShuffleXor(send2, 4u);
    uvec2 q_lo = b1 ? recv2 : keep2;
    uvec2 q_hi = b1 ? keep2 : recv2;

    uvec4 word = uvec4(q_lo.x, q_lo.y, q_hi.x, q_hi.y);
    [[unroll]] for (uint i = 0u; i < 4u; ++i) {
        uvec4 q0 = (word >> (8u * i)) & 0xFu;
        uvec4 q1 = (word >> (8u * i + 4u)) & 0xFu;
        uint p0 = pack32(u8vec4(q0));
        uint p1 = pack32(u8vec4(q1));
        uint k_pair = k_base + i;
        uint swz = quad ^ ((k_pair << 1u) & 15u);
        qgu_tile[tile_at + (k_pair << 4u) + swz] = uvec2(p0, p1);
    }
}
#else
void qgu_store_w(uvec4 w0, uvec4 w1, uint r_in_q, uint quad, uint k_base, uint tile_at) {
    bool b0 = (r_in_q & 1u) != 0u;
    uvec4 keep1 = b0 ? w1 : w0;
    uvec4 send1 = b0 ? w0 : w1;
    uvec4 recv1 = subgroupShuffleXor(send1, 2u);
    uvec4 pair_lo = b0 ? recv1 : keep1;
    uvec4 pair_hi = b0 ? keep1 : recv1;

    bool b1 = (r_in_q & 2u) != 0u;
    uvec4 keep2 = b1 ? uvec4(pair_lo.zw, pair_hi.zw) : uvec4(pair_lo.xy, pair_hi.xy);
    uvec4 send2 = b1 ? uvec4(pair_lo.xy, pair_hi.xy) : uvec4(pair_lo.zw, pair_hi.zw);
    uvec4 recv2 = subgroupShuffleXor(send2, 4u);
    uvec4 q_lo = b1 ? recv2 : keep2;
    uvec4 q_hi = b1 ? keep2 : recv2;

    u8vec4 r0a = unpack8(q_lo.x), r1a = unpack8(q_lo.z), r2a = unpack8(q_hi.x), r3a = unpack8(q_hi.z);
    u8vec4 r0b = unpack8(q_lo.y), r1b = unpack8(q_lo.w), r2b = unpack8(q_hi.y), r3b = unpack8(q_hi.w);
    uint swz0 = quad ^ ((k_base << 1u) & 15u);
    uint swz1 = quad ^ (((k_base + 1u) << 1u) & 15u);
    uint swz2 = quad ^ (((k_base + 2u) << 1u) & 15u);
    uint swz3 = quad ^ (((k_base + 3u) << 1u) & 15u);
    qgu_tile[tile_at + (k_base << 4u) + swz0] = uvec2(
        pack32(u8vec4(r0a.x, r1a.x, r2a.x, r3a.x)),
        pack32(u8vec4(r0a.y, r1a.y, r2a.y, r3a.y)));
    qgu_tile[tile_at + ((k_base + 1u) << 4u) + swz1] = uvec2(
        pack32(u8vec4(r0a.z, r1a.z, r2a.z, r3a.z)),
        pack32(u8vec4(r0a.w, r1a.w, r2a.w, r3a.w)));
    qgu_tile[tile_at + ((k_base + 2u) << 4u) + swz2] = uvec2(
        pack32(u8vec4(r0b.x, r1b.x, r2b.x, r3b.x)),
        pack32(u8vec4(r0b.y, r1b.y, r2b.y, r3b.y)));
    qgu_tile[tile_at + ((k_base + 3u) << 4u) + swz3] = uvec2(
        pack32(u8vec4(r0b.z, r1b.z, r2b.z, r3b.z)),
        pack32(u8vec4(r0b.w, r1b.w, r2b.w, r3b.w)));
}
#endif

// Exact RNE F32 -> BF16 round-trip with explicit exponent-bit Inf/NaN
// detection, bit-identical to unfused MAT_STORE_HALF + i8a_bf4_bits.
vec4 qgu_round_bf16_check(vec4 f, out bool fault) {
    return i8a_bf4_bits(mat_bf16_words(f), fault);
}

// Quantizes one 32-element row group held across the 4 lanes sharing
// `mat_lane_row()` (bits 0 and 3 select `lane_col` = 0, 4, 8, 12; `v0` holds
// cols 0..15 and `v1` holds cols 16..31) directly into MAT_I8_G32 codes and
// `(sx, qsum)` metadata, matching `i8a_quant_group_g32_x4` bit for bit.
void qgu_quant_store_g32(vec4 v0, bool f0, vec4 v1, bool f1, bool live,
                         uint lane, uint64_t aq_row, uint64_t meta_row, uint g32) {
    uint fu = (f0 || f1) ? 1u : 0u;
    fu |= subgroupShuffleXor(fu, 1u);
    fu |= subgroupShuffleXor(fu, 8u);
    const bool fault = fu != 0u;
    const vec4 vf0 = f0 ? vec4(0.0) : v0;
    const vec4 vf1 = f1 ? vec4(0.0) : v1;
    const vec4 av0 = abs(vf0);
    const vec4 av1 = abs(vf1);
    float amax = max(max(max(av0.x, av0.y), max(av0.z, av0.w)),
                     max(max(av1.x, av1.y), max(av1.z, av1.w)));
    amax = max(amax, subgroupShuffleXor(amax, 1u));
    amax = max(amax, subgroupShuffleXor(amax, 8u));

    float sx = 0.0;
    float inv = 0.0;
    i8a_block(amax, sx, inv);
    const ivec4 q0 = i8a_code4(vf0, inv);
    const ivec4 q1 = i8a_code4(vf1, inv);
    int qsum = (q0.x + q0.y + q0.z + q0.w) + (q1.x + q1.y + q1.z + q1.w);
    qsum += subgroupShuffleXor(qsum, 1u);
    qsum += subgroupShuffleXor(qsum, 8u);

    const uvec4 qb0 = uvec4(q0) & 0xffu;
    const uint e0 = qb0.x | (qb0.z << 8u);
    const uint o0 = qb0.y | (qb0.w << 8u);
    const uint pe0 = subgroupShuffleXor(e0, 1u);
    const uint po0 = subgroupShuffleXor(o0, 1u);
    const uint w_lo = ((lane & 1u) == 0u) ? (e0 | (pe0 << 16u)) : (po0 | (o0 << 16u));

    const uvec4 qb1 = uvec4(q1) & 0xffu;
    const uint e1 = qb1.x | (qb1.z << 8u);
    const uint o1 = qb1.y | (qb1.w << 8u);
    const uint pe1 = subgroupShuffleXor(e1, 1u);
    const uint po1 = subgroupShuffleXor(o1, 1u);
    const uint w_hi = ((lane & 1u) == 0u) ? (e1 | (pe1 << 16u)) : (po1 | (o1 << 16u));

    const uint out_pair = ((lane & 1u) << 1u) | ((lane >> 3u) & 1u);
    if (live) {
        U32x2(aq_row).v[g32 * 4u + out_pair] = uvec2(w_lo, w_hi);
        if ((lane & 9u) == 0u) {
            U32x2(meta_row).v[g32] = uvec2(
                i8a_bits_if_finite(sx, fault),
                i8a_bits_if_finite(float(qsum), fault)
            );
        }
    }
}

// Buffers:
//   0 gate_codes, 1 gate_scales, 2 gate_biases,
//   3 up_codes,   4 up_scales,   5 up_biases,
//   6 in_aq (U32x2 [S, K/8]),    7 in_meta (U32x2 [S, K/32]),
//   8 out_aq (U32x2 [S, N/8]),   9 out_meta (U32x2 [S, N/32]),
//   10 blocks (U32x4 [n_blocks]).
// Params: 11 K, 12 N (inter_dim, multiple of 32), 13 GS.
// Grid: (n_blocks * 2, 1, 1), threadgroup (128, 1, 1).
void main() {
    uint wg = threadgroup_position_in_grid.x;
    uint blk_idx = wg >> 1u;
    uint half32 = wg & 1u;
    uvec4 blk = U32x4RO(arg(10)).v[blk_idx];
    uint K = arg_u32_ro(11), N = arg_u32_ro(12), GS = arg_u32_ro(13);
    if (blk.x >= blk.w || K == 0u) return;
    uint m0 = blk.x;
    uint b_row0 = blk.y + 32u * half32;
    uint n0 = blk.z + 32u * half32;
    uint m_end = blk.w;
    if (n0 >= N) return;

    uint tid = thread_index_in_threadgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = gl_SubgroupInvocationID;
    uint words = (QGU_BITS == 4) ? (K / 8u) : (K / 4u);
    uint groups = K / GS, g_shift = uint(findMSB(GS));

    uint rows = min(m_end - m0, QGU_BM);
    uint K8 = K >> 3u;
    uint K32 = K >> 5u;
    U32x2RO aq = U32x2RO(arg(6) + uint64_t(m0) * uint64_t(K));
    U32x2RO am = U32x2RO(arg(7) + uint64_t(m0) * uint64_t(8u * K32));

    uint lane_row = mat_lane_row(), lane_col = mat_lane_col();
    uint lr2 = lane_row >> 1u, lc4 = lane_col >> 2u;
    uint k_swz = (lr2 << 1u) & 15u;
    uint lane_k = lr2 << 4u;
    uint pair_idx = 2u * mat_a_odd() + mat_a_half();

#ifdef QGU_T32
    uint sg_m = sg & 1u;
    uint sg_kind = sg >> 1u; // 0 = gate (quads 0..7), 1 = up (quads 8..15)
    uint row0 = 16u * sg_m;
    uint n_sub = 32u * sg_kind;
    uint q_base = 8u * sg_kind;
    uint b_c0 = (q_base + lc4) ^ k_swz;
    uint b_c1 = (q_base + 4u + lc4) ^ k_swz;
#else
    uint row0 = 16u * sg;
#endif
    bool working = (row0 < rows);
    uint a_row0 = min(row0 + lane_row, rows - 1u);
    uint a_row1 = min(row0 + lane_row + 1u, rows - 1u);
    uint aq_base0 = a_row0 * K8 + pair_idx;
    uint aq_base1 = a_row1 * K8 + pair_idx;
    uint am_base0 = a_row0 * K32;
    uint am_base1 = a_row1 * K32;

    uint st_row = tid >> 1u;
    uint st_kh = tid & 1u;
    uint st_local_row = st_row & 31u;
    uint st_r_in_q = st_row & 3u;
    uint st_quad = st_row >> 2u;
    uint st_k_local = 32u * st_kh + 8u * (((st_r_in_q & 1u) << 1u) | (st_r_in_q >> 1u));
    uint st_k_base = st_k_local >> 1u;
    uint64_t w_row_off = uint64_t(b_row0) * uint64_t(4u * words);
    U32x4RO g_code4 = U32x4RO(arg(0) + w_row_off);
    BF16RO g_scales = BF16RO(arg(1));
    BF16RO g_biases = BF16RO(arg(2));
    U32x4RO u_code4 = U32x4RO(arg(3) + w_row_off);
    BF16RO u_scales = BF16RO(arg(4));
    BF16RO u_biases = BF16RO(arg(5));
    uint st_sb_p_base = (b_row0 + st_local_row) * groups;
#if QGU_BITS == 4
    uint st_c_vecs = K >> 5u;
    uint st_c_base = st_local_row * st_c_vecs + st_kh;
#else
    uint st_c_vecs = K >> 4u;
    uint st_c_base = st_local_row * st_c_vecs + 2u * st_kh;
#endif

    float acc0[8], acc1[8];
#ifndef QGU_T32
    float acc2[8], acc3[8];
#endif
    [[unroll]] for (uint e = 0u; e < 8u; ++e) {
        acc0[e] = 0.0; acc1[e] = 0.0;
#ifndef QGU_T32
        acc2[e] = 0.0; acc3[e] = 0.0;
#endif
    }

    // Double-buffered single-barrier K-loop without live prefetch registers
    // across the MMA body (0:0 spills:fills and 0 loop CF drains on both tiles).
    uint cur = 0u;
    [[dont_unroll]] for (uint k0 = 0u; k0 < K; k0 += QGU_STEP) {
        uint tile_at = cur * (QGU_STEP * 8u);
        if (sg < 2u) {
            if (st_kh == 0u) {
                uint sb_p = st_sb_p_base + (k0 >> g_shift);
                qgu_store_sb(cur * 64u + st_row, g_scales.v[sb_p], g_biases.v[sb_p]);
            }
#if QGU_BITS == 4
            qgu_store_w(g_code4.v[st_c_base + (k0 >> 5u)], st_r_in_q, st_quad, st_k_base, tile_at);
#else
            uint c_at = st_c_base + (k0 >> 4u);
            qgu_store_w(g_code4.v[c_at], g_code4.v[c_at + 1u], st_r_in_q, st_quad, st_k_base, tile_at);
#endif
        } else {
            if (st_kh == 0u) {
                uint sb_p = st_sb_p_base + (k0 >> g_shift);
                qgu_store_sb(cur * 64u + st_row, u_scales.v[sb_p], u_biases.v[sb_p]);
            }
#if QGU_BITS == 4
            qgu_store_w(u_code4.v[st_c_base + (k0 >> 5u)], st_r_in_q, st_quad, st_k_base, tile_at);
#else
            uint c_at = st_c_base + (k0 >> 4u);
            qgu_store_w(u_code4.v[c_at], u_code4.v[c_at + 1u], st_r_in_q, st_quad, st_k_base, tile_at);
#endif
        }
        barrier();

        if (working) {
#ifdef QGU_T32
            uint sb_at = cur * 64u + n_sub + lane_col;
#else
            uint sb_at = cur * 64u + lane_col;
#endif
            [[unroll]] for (uint h32 = 0u; h32 < 2u; ++h32) {
                uint g32 = (k0 >> 5u) + h32;
                uvec2 va0 = aq.v[aq_base0 + g32 * 4u];
                uvec2 va1 = aq.v[aq_base1 + g32 * 4u];
                uvec2 m0_meta = am.v[am_base0 + g32];
                uvec2 m1_meta = am.v[am_base1 + g32];

                uint bk0 = tile_at + lane_k + (256u * h32);
                uint bk1 = bk0 + 128u;
                float sx0 = uintBitsToFloat(m0_meta.x), xs0 = uintBitsToFloat(m0_meta.y);
                float sx1 = uintBitsToFloat(m1_meta.x), xs1 = uintBitsToFloat(m1_meta.y);
                MatA_i8 ma0, ma1;
                QGU_MAT_I8_OF_WORDS(ma0, va0.x, va1.x)
                QGU_MAT_I8_OF_WORDS(ma1, va0.y, va1.y)

                // Blocks 0 and 1 (gate in t64x4; gate or up in t32x4).
                {
#ifdef QGU_T32
                    uint bc0 = b_c0;
                    uint bc1 = b_c1;
                    uvec2 b00 = qgu_tile[bk0 + bc0], b01 = qgu_tile[bk0 + bc1];
                    uvec2 b10 = qgu_tile[bk1 + bc0], b11 = qgu_tile[bk1 + bc1];
                    MatC_i32 ia0 = MatC_i32(0), ia1 = MatC_i32(0);
                    MatB_u8 mb;
                    QGU_MAT_U8_OF_VEC2(mb, b00) ia0 = coopMatMulAdd(ma0, mb, ia0);
                    QGU_MAT_U8_OF_VEC2(mb, b01) ia1 = coopMatMulAdd(ma0, mb, ia1);
                    QGU_MAT_U8_OF_VEC2(mb, b10) ia0 = coopMatMulAdd(ma1, mb, ia0);
                    QGU_MAT_U8_OF_VEC2(mb, b11) ia1 = coopMatMulAdd(ma1, mb, ia1);
#else
                    uint bc0 = lc4 ^ k_swz;
                    uint bc1 = (4u + lc4) ^ k_swz;
                    MatC_i32 ia0 = MatC_i32(0), ia1 = MatC_i32(0);
                    MatB_u8 mb;
                    uvec2 b00 = qgu_tile[bk0 + bc0], b01 = qgu_tile[bk0 + bc1];
                    QGU_MAT_U8_OF_VEC2(mb, b00) ia0 = coopMatMulAdd(ma0, mb, ia0);
                    QGU_MAT_U8_OF_VEC2(mb, b01) ia1 = coopMatMulAdd(ma0, mb, ia1);
                    uvec2 b10 = qgu_tile[bk1 + bc0], b11 = qgu_tile[bk1 + bc1];
                    QGU_MAT_U8_OF_VEC2(mb, b10) ia0 = coopMatMulAdd(ma1, mb, ia0);
                    QGU_MAT_U8_OF_VEC2(mb, b11) ia1 = coopMatMulAdd(ma1, mb, ia1);
#endif
                    [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                        vec2 p0 = qgu_sb[sb_at + j];
                        vec2 p1 = qgu_sb[sb_at + 16u + j];
                        acc0[j]      = fma(sx0, fma(p0.x, float(ia0[j]),      p0.y * xs0), acc0[j]);
                        acc0[4u + j] = fma(sx1, fma(p0.x, float(ia0[4u + j]), p0.y * xs1), acc0[4u + j]);
                        acc1[j]      = fma(sx0, fma(p1.x, float(ia1[j]),      p1.y * xs0), acc1[j]);
                        acc1[4u + j] = fma(sx1, fma(p1.x, float(ia1[4u + j]), p1.y * xs1), acc1[4u + j]);
                    }
                }
#ifndef QGU_T32
                // Blocks 2 and 3 (up in t64x4, reusing ma0, ma1, sx, xs).
                {
                    uint bc2 = (8u + lc4) ^ k_swz;
                    uint bc3 = (12u + lc4) ^ k_swz;
                    MatC_i32 ia2 = MatC_i32(0), ia3 = MatC_i32(0);
                    MatB_u8 mb;
                    uvec2 b02 = qgu_tile[bk0 + bc2], b03 = qgu_tile[bk0 + bc3];
                    QGU_MAT_U8_OF_VEC2(mb, b02) ia2 = coopMatMulAdd(ma0, mb, ia2);
                    QGU_MAT_U8_OF_VEC2(mb, b03) ia3 = coopMatMulAdd(ma0, mb, ia3);
                    uvec2 b12 = qgu_tile[bk1 + bc2], b13 = qgu_tile[bk1 + bc3];
                    QGU_MAT_U8_OF_VEC2(mb, b12) ia2 = coopMatMulAdd(ma1, mb, ia2);
                    QGU_MAT_U8_OF_VEC2(mb, b13) ia3 = coopMatMulAdd(ma1, mb, ia3);
                    [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                        vec2 p2 = qgu_sb[sb_at + 32u + j];
                        vec2 p3 = qgu_sb[sb_at + 48u + j];
                        acc2[j]      = fma(sx0, fma(p2.x, float(ia2[j]),      p2.y * xs0), acc2[j]);
                        acc2[4u + j] = fma(sx1, fma(p2.x, float(ia2[4u + j]), p2.y * xs1), acc2[4u + j]);
                        acc3[j]      = fma(sx0, fma(p3.x, float(ia3[j]),      p3.y * xs0), acc3[j]);
                        acc3[4u + j] = fma(sx1, fma(p3.x, float(ia3[4u + j]), p3.y * xs1), acc3[4u + j]);
                    }
                }
#endif
            }
        }
        cur ^= 1u;
    }

    uint g32_out = n0 >> 5u;
    uint out_groups = N >> 5u;
    uint64_t out_aq_base = arg(8);
    uint64_t out_meta_base = arg(9);

#ifdef QGU_T32
    // Balanced even/odd row handoff through the inactive ping-pong half (`cur`,
    // already flipped past the final iteration's buffer -> zero WAR hazard).
    uint epi_base = cur * (QGU_STEP * 8u);
    uint even_idx = (row0 + lane_row) >> 1u;
    if (working) {
        if (sg_kind == 0u) {
            uint st = epi_base + even_idx * 9u + lc4;
            qgu_tile[st]      = mat_bf16_words(vec4(acc0[4], acc0[5], acc0[6], acc0[7]));
            qgu_tile[st + 4u] = mat_bf16_words(vec4(acc1[4], acc1[5], acc1[6], acc1[7]));
        } else {
            uint st = epi_base + 256u + even_idx * 9u + lc4;
            qgu_tile[st]      = mat_bf16_words(vec4(acc0[0], acc0[1], acc0[2], acc0[3]));
            qgu_tile[st + 4u] = mat_bf16_words(vec4(acc1[0], acc1[1], acc1[2], acc1[3]));
        }
    }
    barrier();
    if (!working) return;

    uint r = row0 + lane_row + sg_kind;
    bool live = (r < rows);
    vec4 gv0, gv1, uv0, uv1;
    bool gf0 = false, gf1 = false, uf0 = false, uf1 = false;
    if (sg_kind == 0u) {
        gv0 = qgu_round_bf16_check(vec4(acc0[0], acc0[1], acc0[2], acc0[3]), gf0);
        gv1 = qgu_round_bf16_check(vec4(acc1[0], acc1[1], acc1[2], acc1[3]), gf1);
        uint ld = epi_base + 256u + even_idx * 9u + lc4;
        uv0 = i8a_bf4_bits(qgu_tile[ld], uf0);
        uv1 = i8a_bf4_bits(qgu_tile[ld + 4u], uf1);
    } else {
        uint ld = epi_base + even_idx * 9u + lc4;
        gv0 = i8a_bf4_bits(qgu_tile[ld], gf0);
        gv1 = i8a_bf4_bits(qgu_tile[ld + 4u], gf1);
        uv0 = qgu_round_bf16_check(vec4(acc0[4], acc0[5], acc0[6], acc0[7]), uf0);
        uv1 = qgu_round_bf16_check(vec4(acc1[4], acc1[5], acc1[6], acc1[7]), uf1);
    }
    // Match silu_mul_quant_i8_g32's exact AGX lowering: (g * u) * frcp(1 + exp(-g)).
    vec4 v0 = (gv0 * uv0) / (1.0 + exp(-gv0));
    vec4 v1 = (gv1 * uv1) / (1.0 + exp(-gv1));
    bool f0 = gf0 || uf0 || i8a_f32x4_not_finite(v0);
    bool f1 = gf1 || uf1 || i8a_f32x4_not_finite(v1);
    uint64_t aq_row = out_aq_base + uint64_t(m0 + r) * uint64_t(N);
    uint64_t meta_row = out_meta_base + uint64_t(m0 + r) * uint64_t(8u * out_groups);
    qgu_quant_store_g32(v0, f0, v1, f1, live, lane, aq_row, meta_row, g32_out);
#else
    if (!working) return;
    [[unroll]] for (uint h = 0u; h < 2u; ++h) {
        uint r = row0 + lane_row + h;
        bool live = (r < rows);
        uint h4 = 4u * h;
        bool gf0 = false, gf1 = false, uf0 = false, uf1 = false;
        vec4 gv0 = qgu_round_bf16_check(vec4(acc0[h4], acc0[h4 + 1u], acc0[h4 + 2u], acc0[h4 + 3u]), gf0);
        vec4 gv1 = qgu_round_bf16_check(vec4(acc1[h4], acc1[h4 + 1u], acc1[h4 + 2u], acc1[h4 + 3u]), gf1);
        vec4 uv0 = qgu_round_bf16_check(vec4(acc2[h4], acc2[h4 + 1u], acc2[h4 + 2u], acc2[h4 + 3u]), uf0);
        vec4 uv1 = qgu_round_bf16_check(vec4(acc3[h4], acc3[h4 + 1u], acc3[h4 + 2u], acc3[h4 + 3u]), uf1);
        // Match silu_mul_quant_i8_g32's exact AGX lowering: (g * u) * frcp(1 + exp(-g)).
        vec4 v0 = (gv0 * uv0) / (1.0 + exp(-gv0));
        vec4 v1 = (gv1 * uv1) / (1.0 + exp(-gv1));
        bool f0 = gf0 || uf0 || i8a_f32x4_not_finite(v0);
        bool f1 = gf1 || uf1 || i8a_f32x4_not_finite(v1);
        uint64_t aq_row = out_aq_base + uint64_t(m0 + r) * uint64_t(N);
        uint64_t meta_row = out_meta_base + uint64_t(m0 + r) * uint64_t(8u * out_groups);
        qgu_quant_store_g32(v0, f0, v1, f1, live, lane, aq_row, meta_row, g32_out);
    }
#endif
}
