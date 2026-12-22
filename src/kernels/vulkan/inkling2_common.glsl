// Shared preamble and quantization helpers for the split inkling2_*.comp shaders.
// Each .comp sets the relevant feature macros before including this header.

#include "common.glsl"
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer I2ROU32 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer I2ROU32x4 { uvec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer I2ROF32x4 { vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer I2ROU64 { uint64_t v[]; };
// Round-to-nearest-even F32x4 -> packed BF16x4 (matches glm53_bf16_bits bit-for-bit).
uvec2 i2_bf16_words(vec4 f) {
    const uvec4 u = floatBitsToUint(f);
    const uvec4 r = u + 0x7fffu + ((u >> 16u) & 1u);
    return uvec2((r.x >> 16u) | (r.y & 0xffff0000u), (r.z >> 16u) | (r.w & 0xffff0000u));
}

#ifdef INKLING2_NEEDS_QUANT
#include "glm53_quant.glsl"
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer I2U16x2 { u16vec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer I2U16x4 { u16vec4 v[]; };

#define i2_iq1s_grid_p glm53_iq1s_grid_p
#define i2_iq2s_grid_p glm53_iq2s_grid_p
#define i2_iq2xs_grid_p glm53_iq2xs_grid_p
#ifdef INKLING2_HAS_IQ2_4LUT
uvec2 i2_iq2_4lut_entry(uint li) {
    // 0.125 * {8, 25, 43} = {1.0, 3.125, 5.375} = exact FP16 {0x3c00, 0x4240, 0x4560}.
    const uint mag[4] = uint[4](0x3c00u, 0x4240u, 0x4560u, 0x0000u);
    return uvec2(
        mag[li & 3u] | (mag[(li >> 2u) & 3u] << 16u),
        mag[(li >> 4u) & 3u] | (mag[li >> 6u] << 16u)
    );
}
#endif
#ifdef INKLING2_HAS_IQ1_4LUT
uvec2 i2_iq1_4lut_entry(uint li) {
    // 2-bit signed values {-1, 0, +1} packed as exact FP16 in uvec2 (2 KB shared table).
    return uvec2(
        packHalf2x16(vec2(float(bitfieldExtract(int(li), 0, 2)), float(bitfieldExtract(int(li), 2, 2)))),
        packHalf2x16(vec2(float(bitfieldExtract(int(li), 4, 2)), float(bitfieldExtract(int(li), 6, 2))))
    );
}
#endif
#ifdef INKLING2_HAS_Q2_4LUT
uvec2 i2_q2_4lut_entry(uint c) {
    // 2-bit codes {0,1,2,3} - 1 = {-1, 0, +1, +2} packed as exact FP16 in uvec2 (2 KB shared table).
    return uvec2(
        packHalf2x16(vec2(float(int((c >> 0u) & 3u) - 1), float(int((c >> 2u) & 3u) - 1))),
        packHalf2x16(vec2(float(int((c >> 4u) & 3u) - 1), float(int((c >> 6u) & 3u) - 1)))
    );
}
#endif
#ifdef INKLING2_HAS_NVFP4
// Pure-ALU branchless SWAR E2M1 pair + UE4M3FN decoder for AoS block_nvfp4:
// zero shared-memory LUT, zero bank conflicts, zero init barrier, bit-exact 2^-14 * 2^+14!
vec2 i2_aos_e2m1_pair(uint p) {
    const uint h2 = ((p & 0x00070007u) << 9u) | ((p & 0x00080008u) << 12u);
    return unpackHalf2x16(h2);
}

float i2_aos_ue4m3_x16k(uint b) {
    b &= 0x7fu;
    const float norm = uintBitsToFloat((b + (134u << 3u)) << 20u);
    const float sub = float(b) * 32.0;
    return (b == 0x7fu) ? 0.0 : ((b < 8u) ? sub : norm);
}

void i2_nvfp4_decode_u1(uint word, out vec4 w_lo, out vec4 w_hi) {
    const vec2 l02 = i2_aos_e2m1_pair(word);
    const vec2 l13 = i2_aos_e2m1_pair(word >> 8u);
    const vec2 h02 = i2_aos_e2m1_pair(word >> 4u);
    const vec2 h13 = i2_aos_e2m1_pair(word >> 12u);
    w_lo = vec4(l02.x, l13.x, l02.y, l13.y);
    w_hi = vec4(h02.x, h13.x, h02.y, h13.y);
}

void i2_nvfp4_decode_u2(uvec2 words, out vec4 w0, out vec4 w1, out vec4 w2, out vec4 w3) {
    i2_nvfp4_decode_u1(words.x, w0, w2);
    i2_nvfp4_decode_u1(words.y, w1, w3);
}

void i2_nvfp4_dot64_single(uint64_t w_blk, uint64_t x_blk, inout float acc) {
    const uint sw = I2ROU32(w_blk).v[0];
    vec4 wa, wb;
    {
        const uvec4 q0 = I2ROU32x4(w_blk + 4u).v[0];
        {
            const float d = i2_aos_ue4m3_x16k(sw);
            i2_nvfp4_decode_u1(q0.x, wa, wb);
            float s = dot(wa, I2ROF32x4(x_blk).v[0]) + dot(wb, I2ROF32x4(x_blk + 32u).v[0]);
            i2_nvfp4_decode_u1(q0.y, wa, wb);
            s += dot(wa, I2ROF32x4(x_blk + 16u).v[0]) + dot(wb, I2ROF32x4(x_blk + 48u).v[0]);
            acc = fma(d, s, acc);
        }
        {
            const float d = i2_aos_ue4m3_x16k(sw >> 8u);
            i2_nvfp4_decode_u1(q0.z, wa, wb);
            float s = dot(wa, I2ROF32x4(x_blk + 64u).v[0]) + dot(wb, I2ROF32x4(x_blk + 96u).v[0]);
            i2_nvfp4_decode_u1(q0.w, wa, wb);
            s += dot(wa, I2ROF32x4(x_blk + 80u).v[0]) + dot(wb, I2ROF32x4(x_blk + 112u).v[0]);
            acc = fma(d, s, acc);
        }
    }
    {
        const uvec4 q1 = I2ROU32x4(w_blk + 20u).v[0];
        {
            const float d = i2_aos_ue4m3_x16k(sw >> 16u);
            i2_nvfp4_decode_u1(q1.x, wa, wb);
            float s = dot(wa, I2ROF32x4(x_blk + 128u).v[0]) + dot(wb, I2ROF32x4(x_blk + 160u).v[0]);
            i2_nvfp4_decode_u1(q1.y, wa, wb);
            s += dot(wa, I2ROF32x4(x_blk + 144u).v[0]) + dot(wb, I2ROF32x4(x_blk + 176u).v[0]);
            acc = fma(d, s, acc);
        }
        {
            const float d = i2_aos_ue4m3_x16k(sw >> 24u);
            i2_nvfp4_decode_u1(q1.z, wa, wb);
            float s = dot(wa, I2ROF32x4(x_blk + 192u).v[0]) + dot(wb, I2ROF32x4(x_blk + 224u).v[0]);
            i2_nvfp4_decode_u1(q1.w, wa, wb);
            s += dot(wa, I2ROF32x4(x_blk + 208u).v[0]) + dot(wb, I2ROF32x4(x_blk + 240u).v[0]);
            acc = fma(d, s, acc);
        }
    }
}

void i2_nvfp4_dot64_pair(uint64_t w0, uint64_t w1, uint64_t x_blk, inout float acc0, inout float acc1) {
    const uint sw0 = I2ROU32(w0).v[0];
    const uint sw1 = I2ROU32(w1).v[0];
    vec4 wa, wb;
    // Process sub-blocks (0, 1) then (2, 3) so only two uvec4 weight words per row stay live.
    [[unroll]] for (uint half_i = 0u; half_i < 2u; half_i++) {
        const uvec4 q0 = I2ROU32x4(w0 + 4u + 16u * half_i).v[0];
        const uvec4 q1 = I2ROU32x4(w1 + 4u + 16u * half_i).v[0];
        [[unroll]] for (uint sub = 0u; sub < 2u; sub++) {
            const uint sb = 2u * half_i + sub;
            const uint a0 = sub == 0u ? q0.x : q0.z;
            const uint b0 = sub == 0u ? q0.y : q0.w;
            const uint a1 = sub == 0u ? q1.x : q1.z;
            const uint b1 = sub == 0u ? q1.y : q1.w;
            const float d0 = i2_aos_ue4m3_x16k(sw0 >> (8u * sb));
            const float d1 = i2_aos_ue4m3_x16k(sw1 >> (8u * sb));
            const uint64_t xb = x_blk + uint64_t(sb) * 64u;
            const vec4 x0 = I2ROF32x4(xb).v[0];
            const vec4 x1 = I2ROF32x4(xb + 16u).v[0];
            const vec4 x2 = I2ROF32x4(xb + 32u).v[0];
            const vec4 x3 = I2ROF32x4(xb + 48u).v[0];
            i2_nvfp4_decode_u1(a0, wa, wb);
            vec4 s0 = fma(wb, x2, wa * x0);
            i2_nvfp4_decode_u1(b0, wa, wb);
            s0 = fma(wa, x1, s0);
            s0 = fma(wb, x3, s0);
            i2_nvfp4_decode_u1(a1, wa, wb);
            vec4 s1 = fma(wb, x2, wa * x0);
            i2_nvfp4_decode_u1(b1, wa, wb);
            s1 = fma(wa, x1, s1);
            s1 = fma(wb, x3, s1);
            acc0 = fma(d0, (s0.x + s0.y) + (s0.z + s0.w), acc0);
            acc1 = fma(d1, (s1.x + s1.y) + (s1.z + s1.w), acc1);
        }
    }
}

void i2_nvfp4_dot_pair_ptr(uint64_t w0, uint64_t w1, bool has1, uint t, uint64_t xt, inout float k0, inout float k1) {
    const uint64_t off = uint64_t(t >> 1u) * 36u;
    const uint half_idx = t & 1u;
    const uint s0 = 2u * half_idx;
    const uint sw0 = U32(w0 + off).v[0];
    const uvec4 q0 = U32x4(w0 + off + 4u + 16u * half_idx).v[0];
    const float d0a = i2_aos_ue4m3_x16k(sw0 >> (8u * s0));
    const float d0b = i2_aos_ue4m3_x16k(sw0 >> (8u * (s0 + 1u)));
    uint sw1 = 0u; uvec4 q1 = uvec4(0u);
    float d1a = 0.0, d1b = 0.0;
    if (has1) {
        sw1 = U32(w1 + off).v[0];
        q1 = U32x4(w1 + off + 4u + 16u * half_idx).v[0];
        d1a = i2_aos_ue4m3_x16k(sw1 >> (8u * s0));
        d1b = i2_aos_ue4m3_x16k(sw1 >> (8u * (s0 + 1u)));
    }
    vec4 wa, wb, xa, xb;
    float s0a = 0.0, s1a = 0.0;
    xa = F32x4(xt).v[0]; xb = F32x4(xt + 32u).v[0];
    i2_nvfp4_decode_u1(q0.x, wa, wb); s0a += dot(wa, xa) + dot(wb, xb);
    if (has1) { i2_nvfp4_decode_u1(q1.x, wa, wb); s1a += dot(wa, xa) + dot(wb, xb); }
    xa = F32x4(xt + 16u).v[0]; xb = F32x4(xt + 48u).v[0];
    i2_nvfp4_decode_u1(q0.y, wa, wb); s0a += dot(wa, xa) + dot(wb, xb);
    if (has1) { i2_nvfp4_decode_u1(q1.y, wa, wb); s1a += dot(wa, xa) + dot(wb, xb); }
    k0 += d0a * s0a;
    if (has1) k1 += d1a * s1a;

    float s0b = 0.0, s1b = 0.0;
    xa = F32x4(xt + 64u).v[0]; xb = F32x4(xt + 96u).v[0];
    i2_nvfp4_decode_u1(q0.z, wa, wb); s0b += dot(wa, xa) + dot(wb, xb);
    if (has1) { i2_nvfp4_decode_u1(q1.z, wa, wb); s1b += dot(wa, xa) + dot(wb, xb); }
    xa = F32x4(xt + 80u).v[0]; xb = F32x4(xt + 112u).v[0];
    i2_nvfp4_decode_u1(q0.w, wa, wb); s0b += dot(wa, xa) + dot(wb, xb);
    if (has1) { i2_nvfp4_decode_u1(q1.w, wa, wb); s1b += dot(wa, xa) + dot(wb, xb); }
    k0 += d0b * s0b;
    if (has1) k1 += d1b * s1b;
}

float i2_nvfp4_dot_xv(uint64_t row, uint t, in vec4 xv[8]) {
    const uint64_t b = row + uint64_t(t >> 1u) * 36u;
    const uint half_idx = t & 1u;
    const uint sw = U32(b).v[0];
    const uvec4 q = U32x4(b + 4u + 16u * half_idx).v[0];
    const uint s0 = 2u * half_idx;
    const float d0 = i2_aos_ue4m3_x16k(sw >> (8u * s0));
    const float d1 = i2_aos_ue4m3_x16k(sw >> (8u * (s0 + 1u)));
    vec4 w0, w1, w2, w3;
    i2_nvfp4_decode_u2(q.xy, w0, w1, w2, w3);
    float acc = d0 * (dot(w0, xv[0]) + dot(w1, xv[1]) + dot(w2, xv[2]) + dot(w3, xv[3]));
    i2_nvfp4_decode_u2(q.zw, w0, w1, w2, w3);
    acc += d1 * (dot(w0, xv[4]) + dot(w1, xv[5]) + dot(w2, xv[6]) + dot(w3, xv[7]));
    return acc;
}
#endif
#else
#define GLM53_Q8_0 8u
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer Q8Pairs { u16vec4 v[]; };
// A later draft may route to an expert already used by a confirmed token.
// Keep the same eight vector FMAs and pairwise reduction whether a tile
// decodes the weights for one row or shares them across several rows.
float i2_q8_sum(vec4 s) {
    return (s.x + s.y) + (s.z + s.w);
}
// Branchless biased-FP16 SWAR int8 -> f32 decode (exact for all [-128, 127],
// works on all GPUs without OpCapability Int8):
// (b ^ 0x80) | 0x6400 is FP16 1024 + (b + 128) = b + 1152.
void i2_q8_unpack8(u16vec4 pairs, out vec4 w0, out vec4 w1) {
    const uvec2 xw = uvec2(pack32(pairs.xy), pack32(pairs.zw)) ^ uvec2(0x80808080u);
    const vec2 l0 = unpackHalf2x16((xw.x & 0x00ff00ffu) | 0x64006400u);
    const vec2 h0 = unpackHalf2x16(((xw.x >> 8u) & 0x00ff00ffu) | 0x64006400u);
    const vec2 l1 = unpackHalf2x16((xw.y & 0x00ff00ffu) | 0x64006400u);
    const vec2 h1 = unpackHalf2x16(((xw.y >> 8u) & 0x00ff00ffu) | 0x64006400u);
    w0 = vec4(l0.x, h0.x, l0.y, h0.y) - 1152.0;
    w1 = vec4(l1.x, h1.x, l1.y, h1.y) - 1152.0;
}
float i2_q8_dot_xv(uint64_t row, uint t, in vec4 xv[8]) {
    const uint64_t b = row + uint64_t(t) * 34u;
    const float d = unpackHalf2x16(uint(U16(b).v[0])).x;
    vec4 s = vec4(0.0);
    [[unroll]] for (uint h = 0u; h < 4u; h++) {
        vec4 w0, w1;
        i2_q8_unpack8(Q8Pairs(b + 2u).v[h], w0, w1);
        s = fma(w0, xv[2u * h], s);
        s = fma(w1, xv[2u * h + 1u], s);
    }
    return d * i2_q8_sum(s);
}
float i2_q8_dot_ptr(uint64_t row, uint t, uint64_t x) {
    const uint64_t b = row + uint64_t(t) * 34u;
    const float d = unpackHalf2x16(uint(U16(b).v[0])).x;
    vec4 s = vec4(0.0);
    [[unroll]] for (uint h = 0u; h < 4u; h++) {
        vec4 w0, w1;
        i2_q8_unpack8(Q8Pairs(b + 2u).v[h], w0, w1);
        s = fma(w0, F32x4(x + 32u * h).v[0], s);
        s = fma(w1, F32x4(x + 32u * h + 16u).v[0], s);
    }
    return d * i2_q8_sum(s);
}
void i2_q8_decode_raw(uint64_t row, uint t, out float d, out vec4 w[8]) {
    const uint64_t b = row + uint64_t(t) * 34u;
    d = unpackHalf2x16(uint(U16(b).v[0])).x;
    [[unroll]] for (uint h = 0u; h < 4u; h++) {
        i2_q8_unpack8(Q8Pairs(b + 2u).v[h], w[2u * h], w[2u * h + 1u]);
    }
}
// Streamed 2-row Q8_0 dot product: loads one (x0, x1) slice per h instead of
// holding vec4 xv[8] (32 GPRs) live across the task. Keeps exact pairwise order.
void i2_q8_dot_pair_stream(uint64_t w0, uint64_t w1, bool has1, uint t, uint64_t xt, inout float k0, inout float k1) {
    const uint64_t b0 = w0 + uint64_t(t) * 34u;
    const uint64_t b1 = w1 + uint64_t(t) * 34u;
    const float d0 = unpackHalf2x16(uint(U16(b0).v[0])).x;
    const float d1 = has1 ? unpackHalf2x16(uint(U16(b1).v[0])).x : 0.0;
    vec4 s0 = vec4(0.0);
    vec4 s1 = vec4(0.0);
    [[unroll]] for (uint h = 0u; h < 4u; h++) {
        const vec4 x0 = F32x4(xt + 32u * h).v[0];
        const vec4 x1 = F32x4(xt + 32u * h + 16u).v[0];
        vec4 wa, wb;
        i2_q8_unpack8(Q8Pairs(b0 + 2u).v[h], wa, wb);
        s0 = fma(wa, x0, s0);
        s0 = fma(wb, x1, s0);
        if (has1) {
            i2_q8_unpack8(Q8Pairs(b1 + 2u).v[h], wa, wb);
            s1 = fma(wa, x0, s1);
            s1 = fma(wb, x1, s1);
        }
    }
    k0 = fma(d0, i2_q8_sum(s0), k0);
    if (has1) k1 = fma(d1, i2_q8_sum(s1), k1);
}
#endif
