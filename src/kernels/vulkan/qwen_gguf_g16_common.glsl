// Shared preamble and precise/BF16/FP16 helpers for qwen_gguf_g16_*.comp.
// Each .comp sets GLM53_EXT_TYPES / GLM53_INKLING_TYPES before including this header.

#define LILY_PRECISE_ISOLATED
#define LILY_BF16_BITS
#define GLM53_NO_IQ2_XXS_DOT

#include "common.glsl"
#include "glm53_quant.glsl"

layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer QgU16RO { uint16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer QgU16x2 { u16vec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer QgU16x4 { u16vec4 v[]; };

void qg16_load_q8_32(uint64_t addr, out uvec4 wa, out uvec4 wb) {
    const u16vec4 p0 = QgU16x4(addr).v[0];
    const u16vec4 p1 = QgU16x4(addr).v[1];
    const u16vec4 p2 = QgU16x4(addr).v[2];
    const u16vec4 p3 = QgU16x4(addr).v[3];
    wa = uvec4(pack32(p0.xy), pack32(p0.zw), pack32(p1.xy), pack32(p1.zw));
    wb = uvec4(pack32(p2.xy), pack32(p2.zw), pack32(p3.xy), pack32(p3.zw));
}

// Parameter-only precise helpers (contained under LILY_PRECISE_ISOLATED) so
// every row count m=1..4 evaluates each row's dot in one exact order.
float qg16_padd(float a, float b) {
    precise float r = a + b;
    return r;
}
float qg16_pmul(float a, float b) {
    precise float r = a * b;
    return r;
}
float qg16_pfma(float a, float b, float c) {
    precise float r = fma(a, b, c);
    return r;
}
vec4 qg16_padd4(vec4 a, vec4 b) {
    precise vec4 r = a + b;
    return r;
}
vec4 qg16_pmul4(vec4 a, vec4 b) {
    precise vec4 r = a * b;
    return r;
}
vec2 qg16_pfma2(vec2 a, vec2 b, vec2 c) {
    precise vec2 r = fma(a, b, c);
    return r;
}
vec4 qg16_pfma4(vec4 a, vec4 b, vec4 c) {
    precise vec4 r = fma(a, b, c);
    return r;
}
float qg16_sum4(vec4 v) {
    precise float r = (v.x + v.y) + (v.z + v.w);
    return r;
}
float qg16_reduce4(float v) {
    v = qg16_padd(v, subgroupShuffleXor(v, 2u));
    v = qg16_padd(v, subgroupShuffleXor(v, 1u));
    return v;
}
float qg16_reduce8(float v) {
    v = qg16_padd(v, subgroupShuffleXor(v, 4u));
    v = qg16_padd(v, subgroupShuffleXor(v, 2u));
    v = qg16_padd(v, subgroupShuffleXor(v, 1u));
    return v;
}
float qg16_reduce16(float v) {
    v = qg16_padd(v, subgroupShuffleXor(v, 8u));
    return qg16_reduce8(v);
}
float qg16_reduce32(float v) {
    v = qg16_padd(v, subgroupShuffleXor(v, 16u));
    return qg16_reduce16(v);
}
float qg16_round_bf16(float f) { return bf16_value(bf16_bits(f)); }
float qg16_swiglu(float g, float u) {
    precise float d = 1.0 + exp(-g);
    precise float sv = g / d;
    precise float act = sv * u;
    return act;
}

vec4 qg16_bf16_vec4(uvec2 p) {
    return vec4(
        uintBitsToFloat(p.x << 16u),
        uintBitsToFloat(p.x & 0xffff0000u),
        uintBitsToFloat(p.y << 16u),
        uintBitsToFloat(p.y & 0xffff0000u)
    );
}

uvec2 qg16_pack_bf16x4(vec4 f) {
    const uint b0 = uint(bf16_bits(f.x));
    const uint b1 = uint(bf16_bits(f.y));
    const uint b2 = uint(bf16_bits(f.z));
    const uint b3 = uint(bf16_bits(f.w));
    return uvec2(b0 | (b1 << 16u), b2 | (b3 << 16u));
}

// Integer-bit FP16 range checks (no reliance on SignedZeroInfNanPreserve):
// returns true if `v` exceeds max finite FP16 (65504.0, including Inf/NaN) or
// is a nonzero value below the smallest FP16 subnormal (2^-24).
bool qg16_f32_oob_range(float v, uint max_bits, uint min_bits) {
    const uint ab = floatBitsToUint(v) & 0x7fffffffu;
    return ab > max_bits || (ab != 0u && ab < min_bits);
}
bool qg16_f32_oob(float v) {
    if (qg16_f32_oob_range(v, 0x477fe000u, 0x33800000u)) return true;
    const uint magnitude = floatBitsToUint(v) & 0x7fffffffu;
    if (magnitude == 0u || magnitude >= 0x38800000u) return false;

    // FP16 subnormals are multiples of 2^-24. Retain FP32 if lowering to
    // this spacing would discard any nonzero significand bits.
    const uint discarded_bits = 126u - (magnitude >> 23u);
    return (magnitude & ((1u << discarded_bits) - 1u)) != 0u;
}
bool qg16_vec4_oob(vec4 v) {
    return qg16_f32_oob(v.x) || qg16_f32_oob(v.y) || qg16_f32_oob(v.z) || qg16_f32_oob(v.w);
}
bool qg16_f16_acc_ovf(float16_t v) {
    return (float16BitsToUint16(v) & uint16_t(0x7fffu)) >= uint16_t(0x7bffu);
}
bool qg16_f16vec4_acc_ovf(f16vec4 v) {
    return any(greaterThanEqual(
        float16BitsToUint16(v) & u16vec4(uint16_t(0x7fffu)),
        u16vec4(uint16_t(0x7bffu))
    ));
}
