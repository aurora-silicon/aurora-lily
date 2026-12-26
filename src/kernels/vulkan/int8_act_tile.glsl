// Reusable 4-lane cooperative-matrix tile -> MAT_I8_G32 quantization helper.
//
// Include after `common.glsl` and `int8_act.glsl` (with `LILY_PRECISE_ISOLATED`
// defined so `i8a_div` keeps parameter-only precision while callers keep FMAs).
//
// In AGX's 16x16 cooperative-matrix accumulator layout (`matmul.glsl`), the
// 4 lanes sharing `mat_lane_row()` differ in bits 0 and 3 (`lane ^ 1`,
// `lane ^ 8`, `lane ^ 9`), selecting `lane_col` = 0, 4, 8, 12. Given two
// consecutive 16-column blocks (`v0` = cols 0..15, `v1` = cols 16..31) for
// one row, `i8a_quant_store_g32_tile4` reduces non-finite faults, `amax`, and
// `qsum` across those 4 lanes, packs the 32 int8 codes into `MAT_I8_G32`
// A-operand lane order, and stores `(aq, (sx, qsum))` bit-identically to
// `i8a_quant_group_g32_x4` (Splash rules: amax <= 2^-100 -> 0, qNaN metadata
// on any non-finite element).

#ifndef LILY_INT8_ACT_TILE_GLSL
#define LILY_INT8_ACT_TILE_GLSL

void i8a_quant_store_g32_tile4(vec4 v0, bool f0, vec4 v1, bool f1, bool live,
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

#endif // LILY_INT8_ACT_TILE_GLSL
