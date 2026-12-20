// Shared dynamic INT8 activation quantization rules (matching Splash's
// common/int8_activations.h). Include after common.glsl with
// LILY_PRECISE_ISOLATED defined so parameter-only `precise` helpers keep FMAs
// enabled in callers.
//
// - Non-finite BF16 inputs are detected directly from their exponent bits
//   ((bits & 0x7f80u) == 0x7f80u) so fast-math cannot fold isnan/isinf to false.
// - Non-finite F32 inputs (e.g. post-SiLU intermediates) are detected via
//   ((floatBitsToUint(x) & 0x7f800000u) == 0x7f800000u).
// - Any 32-element group holding an Inf or NaN writes quiet NaN bits
//   (0x7fc00000u) into its scale and code-sum metadata so NaN rows propagate as
//   NaN, matching BF16 execution.
// - A group whose amax <= 2^-100 (0x0d800000u, exact binary power) codes as
//   all zeros with scale 0.0 and inv 0.0, keeping 127.0 / amax strictly finite
//   (it overflows F32 below 2^-121).
// - Scale and inverse quotients use parameter-only `precise float` division so
//   a host f32 reference computes identical codes and scales bit for bit.

#ifndef LILY_INT8_ACT_GLSL
#define LILY_INT8_ACT_GLSL

#define I8A_MIN_AMAX  uintBitsToFloat(0x0d800000u) // 2^-100 (exact binary power)
#define I8A_QNAN_BITS 0x7fc00000u

bool i8a_bf16_not_finite(uint b) {
    return (b & 0x7f80u) == 0x7f80u;
}

bool i8a_f32_not_finite(float x) {
    return (floatBitsToUint(x) & 0x7f800000u) == 0x7f800000u;
}

bool i8a_f32x4_not_finite(vec4 v) {
    return i8a_f32_not_finite(v.x) || i8a_f32_not_finite(v.y)
        || i8a_f32_not_finite(v.z) || i8a_f32_not_finite(v.w);
}

// Unpacks 4 BF16 values from two packed u32 words (low half = even, high half =
// odd) and reports `fault = true` if any lane holds Inf or NaN via exponent bits.
vec4 i8a_bf4_bits(uvec2 p, out bool fault) {
    const uint b0 = p.x & 0xffffu;
    const uint b1 = p.x >> 16u;
    const uint b2 = p.y & 0xffffu;
    const uint b3 = p.y >> 16u;
    fault = i8a_bf16_not_finite(b0) || i8a_bf16_not_finite(b1)
         || i8a_bf16_not_finite(b2) || i8a_bf16_not_finite(b3);
    return vec4(
        uintBitsToFloat(b0 << 16u),
        uintBitsToFloat(b1 << 16u),
        uintBitsToFloat(b2 << 16u),
        uintBitsToFloat(b3 << 16u)
    );
}

// Parameter-only precise F32 divide (safe under LILY_PRECISE_ISOLATED).
float i8a_div(float a, float b) {
    precise float r = a / b;
    return r;
}

// Splash int8_activation_block rule:
//   coded = (amax > 2^-100) && finite(amax)
//   scale = coded ? precise_div(amax, 127.0) : 0.0
//   inv   = coded ? precise_div(127.0, amax) : 0.0
void i8a_block(float amax, out float scale, out float inv) {
    const bool coded = (amax > I8A_MIN_AMAX) && !i8a_f32_not_finite(amax);
    scale = coded ? i8a_div(amax, 127.0) : 0.0;
    inv = coded ? i8a_div(127.0, amax) : 0.0;
}

ivec4 i8a_code4(vec4 x, float inv) {
    return ivec4(roundEven(clamp(x * inv, -127.0, 127.0)));
}

// Returns qNaN bits directly when `fault` is true so fast-math cannot fold them.
uint i8a_bits_if_finite(float v, bool fault) {
    return fault ? I8A_QNAN_BITS : floatBitsToUint(v);
}

// Reduces a boolean fault flag across 8 consecutive lanes (sub = lane & 7).
bool i8a_or8(bool f) {
    uint u = f ? 1u : 0u;
    u |= subgroupShuffleXor(u, 1u);
    u |= subgroupShuffleXor(u, 2u);
    u |= subgroupShuffleXor(u, 4u);
    return u != 0u;
}

// Quantizes one 32-element group across 8 consecutive lanes (`sub = lane & 7`,
// 4 groups per subgroup) from `v` (4 elements per lane) and its pre-checked
// `lane_fault` flag into MAT_I8_G32 lane order at `aq_row` (4 uvec2s per group)
// and `meta_row` (uvec2(bits(sx), bits(qsum)) per group, with qNaN on fault).
// `live` gates only the global stores so subgroupShuffleXor always runs across
// all 8 lanes in the group.
void i8a_quant_group_g32_x4(vec4 v, bool lane_fault, bool live,
                            uint64_t aq_row, uint64_t meta_row, uint g) {
    const uint sub = gl_SubgroupInvocationID & 7u;
    const bool fault = i8a_or8(lane_fault);
    const vec4 vf = lane_fault ? vec4(0.0) : v;
    const vec4 av = abs(vf);
    float amax = max(max(av.x, av.y), max(av.z, av.w));
    amax = max(amax, subgroupShuffleXor(amax, 1u));
    amax = max(amax, subgroupShuffleXor(amax, 2u));
    amax = max(amax, subgroupShuffleXor(amax, 4u));

    float sx = 0.0;
    float inv = 0.0;
    i8a_block(amax, sx, inv);
    const ivec4 q = i8a_code4(vf, inv);
    int qsum = q.x + q.y + q.z + q.w;
    qsum += subgroupShuffleXor(qsum, 1u);
    qsum += subgroupShuffleXor(qsum, 2u);
    qsum += subgroupShuffleXor(qsum, 4u);

    const uvec4 qb = uvec4(q) & 0xffu;
    const uint even16 = qb.x | (qb.z << 8u);
    const uint odd16 = qb.y | (qb.w << 8u);
    const uint peer_even = subgroupShuffleXor(even16, 1u);
    const uint peer_odd = subgroupShuffleXor(odd16, 1u);
    const uint w = ((sub & 1u) == 0u) ? (even16 | (peer_even << 16u)) : (peer_odd | (odd16 << 16u));
    const uint w_hi = subgroupShuffleXor(w, 4u);

    if (live && sub < 4u) {
        const uint pair_idx = ((sub & 1u) << 1u) | (sub >> 1u);
        U32x2(aq_row).v[g * 4u + pair_idx] = uvec2(w, w_hi);
    }
    if (live && sub == 0u) {
        U32x2(meta_row).v[g] = uvec2(
            i8a_bits_if_finite(sx, fault),
            i8a_bits_if_finite(float(qsum), fault)
        );
    }
}

#endif // LILY_INT8_ACT_GLSL
