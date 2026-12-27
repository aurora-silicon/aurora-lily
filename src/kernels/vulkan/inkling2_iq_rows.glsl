// Gate and up rows of the IQ1 and IQ2 formats against F32 activations, shared
// by the per-assignment kernels (inkling2_moe_gu_situ_*) and the grouped ones
// (inkling2_moe_gu_m4_*): a row's result does not depend on which one ran.
// The including kernel defines one of IQR_IQ2_XXS, IQR_IQ2_XS, IQR_IQ2_S,
// IQR_IQ1_S and IQR_IQ1_M, IQR_ROWS (weight rows a lane holds) and IQR_TOKENS
// (activation rows a pass can take).
//
// On G16 an integer add, AND, XOR, FMA or left shift by up to four costs one
// unit, a bit insert two, a right shift, bit-field extract or bit count three,
// a multiply-add four, and one shared-memory read about ten whether it
// returns one word or four. So a pattern is one table read, several signs or
// table indexes move by one multiplication, and only 32-bit offsets change in
// the loop.
#if defined(IQR_IQ2_XXS)
#define IQR_CODES 256u
#define IQR_BLOCK 33u
#elif defined(IQR_IQ2_XS)
#define IQR_CODES 512u
#define IQR_BLOCK 37u
#elif defined(IQR_IQ2_S)
#define IQR_CODES 1024u
#define IQR_BLOCK 41u
#elif defined(IQR_IQ1_S)
#define IQR_CODES 2048u
#define IQR_BLOCK 25u
#elif defined(IQR_IQ1_M)
#define IQR_CODES 2048u
#define IQR_BLOCK 28u
#endif
#if defined(IQR_IQ1_S) || defined(IQR_IQ1_M)
#define IQR_IQ1
#endif

#ifdef IQR_IQ1
// One word per pattern: weights 2k and 2k + 1 have their 2-bit codes at bits
// 14 - 2k and 30 - 2k. A code {0, 1, 3} at the top of an FP16 is exactly
// {0, 2, -2}, twice the ternary weight; the scales and the group deltas
// below carry the factor.
shared uint iqr_tab[IQR_CODES];
#else
// Four words per pattern: word k holds the FP16 magnitudes {8, 25, 43} / 8 of
// weights k and k + 4.
shared uvec4 iqr_tab[IQR_CODES];

uint iqr_mag(uint c) {
    return 0x3c00u + (c == 0u ? 0u : (c == 1u ? 0x640u : 0x960u));
}
#endif

// Pattern p, eight 2-bit codes, as its table entry.
void iqr_set(uint k, uint p) {
#ifdef IQR_IQ1
    uint w = 0u;
    [[unroll]] for (uint v = 0u; v < 8u; v++) {
        w |= ((p >> (2u * v)) & 3u) << (14u - 2u * (v >> 1u) + 16u * (v & 1u));
    }
#else
    uvec4 w;
    [[unroll]] for (uint v = 0u; v < 4u; v++) {
        w[v] = iqr_mag((p >> (2u * v)) & 3u) | (iqr_mag((p >> (2u * v + 8u)) & 3u) << 16u);
    }
#endif
    iqr_tab[k] = w;
}

// Fills the table with the whole workgroup; a barrier has to follow.
void iqr_init() {
#if defined(IQR_IQ2_XXS)
    for (uint k = gl_LocalInvocationIndex; k < IQR_CODES; k += gl_WorkGroupSize.x) {
        // Each FP16 magnitude of the grid (8, 25 or 43) back to its code.
        const uvec4 h = glm53_iq2xxs_grid_h[k];
        uint p = 0u;
        [[unroll]] for (uint c = 0u; c < 4u; c++) {
            const uint lo = h[c] & 0xffffu, hi = h[c] >> 16u;
            p |= (uint(lo > 0x4800u) + uint(lo > 0x4e40u)) << (2u * c);
            p |= (uint(hi > 0x4800u) + uint(hi > 0x4e40u)) << (8u + 2u * c);
        }
        iqr_set(k, p);
    }
#else
    for (uint k = gl_LocalInvocationIndex; k < IQR_CODES / 2u; k += gl_WorkGroupSize.x) {
#if defined(IQR_IQ2_XS)
        const uint pp = i2_iq2xs_grid_p[k];
#elif defined(IQR_IQ2_S)
        const uint pp = i2_iq2s_grid_p[k];
#else
        const uint pp = i2_iq1s_grid_p[k];
#endif
        iqr_set(2u * k, pp & 0xffffu);
        iqr_set(2u * k + 1u, pp >> 16u);
    }
#endif
}

// One row's codes and scales over a task of 32 values.
struct IqrTask {
#ifdef IQR_IQ2_XS
    u16vec4 qv;
#else
    // Table indexes of the task's four patterns, two a word: 0 and 2, 1 and 3.
    uvec2 ix;
#endif
    uint bits;     // the signs (IQ2) or the high code bits and deltas (IQ1)
    float d0, d1;  // scales of the first and the last 16 values
#if defined(IQR_IQ2_XS) || defined(IQR_IQ2_S)
    float d;
#endif
};

#ifndef IQR_IQ2_XS
// `lo` has the patterns' low eight bits a byte each, `hi` their upper bits.
uvec2 iqr_indexes(uint lo, uint hi) {
    uvec2 ix = uvec2(lo, lo >> 8u) & 0x00ff00ffu;
#if defined(IQR_IQ2_S)
    ix |= ((hi & 0xffu) * uvec2(0x100100u, 0x40040u)) & 0x03000300u;
#elif defined(IQR_IQ1_S)
    ix |= ((uvec2(hi) & uvec2(0x1c7u, 0xe38u)) * uvec2(0x40100u, 0x8020u)) & 0x07000700u;
#elif defined(IQR_IQ1_M)
    ix |= ((uvec2(hi) & uvec2(0x0707u, 0x7070u)) * uvec2(0x10100u, 0x1010u)) & 0x07000700u;
#endif
    return ix;
}
#endif

// Task ib of the block at `bo` (in 16-bit words from the row's start).
IqrTask iqr_load(uint64_t row, uint bo, uint ib) {
    IqrTask k;
    U16 b = U16(row);
#if defined(IQR_IQ2_XXS)
    const u16vec4 qv = I2U16x4(row + (uint64_t(bo + 1u + 4u * ib) << 1)).v[0];
    k.ix = iqr_indexes(pack32(qv.xy), 0u);
    k.bits = pack32(qv.zw);
    k.d0 = glm53_h2f(uint(b.v[bo])) * float(2u * (k.bits >> 28u) + 1u);
#elif defined(IQR_IQ2_XS) || defined(IQR_IQ2_S)
#if defined(IQR_IQ2_XS)
    k.qv = I2U16x4(row + (uint64_t(bo + 1u + 4u * ib) << 1)).v[0];
    const uint sc = uint(b.v[bo + 33u + (ib >> 1u)]) >> (8u * (ib & 1u));
#else
    const uint o = bo + 1u + 2u * ib;
    k.ix = iqr_indexes(pack32(I2U16x2(row + (uint64_t(o) << 1)).v[0]),
                       uint(b.v[bo + 33u + (ib >> 1u)]) >> (8u * (ib & 1u)));
    k.bits = pack32(I2U16x2(row + (uint64_t(o + 16u) << 1)).v[0]);
    const uint sc = uint(b.v[bo + 37u + (ib >> 1u)]) >> (8u * (ib & 1u));
#endif
    k.d = glm53_h2f(uint(b.v[bo]));
    k.d0 = float(2u * (sc & 0xfu) + 1u);
    k.d1 = float(2u * ((sc >> 4u) & 0xfu) + 1u);
#elif defined(IQR_IQ1_S)
    k.bits = uint(b.v[bo + 17u + ib]);
    k.ix = iqr_indexes(pack32(I2U16x2(row + (uint64_t(bo + 1u + 2u * ib) << 1)).v[0]), k.bits);
    k.d0 = glm53_h2f(uint(b.v[bo])) * (float((k.bits >> 12u) & 7u) + 0.5);
#else
    k.bits = uint(b.v[bo + 16u + ib]);
    k.ix = iqr_indexes(pack32(I2U16x2(row + (uint64_t(bo + 2u * ib) << 1)).v[0]), k.bits);
    const uvec4 sv = uvec4(b.v[bo + 24u], b.v[bo + 25u], b.v[bo + 26u], b.v[bo + 27u]);
    const float d = glm53_h2f((sv.x >> 12u) | ((sv.y >> 8u) & 0x00f0u) | ((sv.z >> 4u) & 0x0f00u) | (sv.w & 0xf000u));
    const uint c = sv[ib >> 1u] >> (6u * (ib & 1u));
    k.d0 = d * (float(c & 7u) + 0.5);
    k.d1 = d * (float((c >> 3u) & 7u) + 0.5);
#endif
    return k;
}

#ifdef IQR_IQ1
#define IqrGroup uint
#else
#define IqrGroup uvec4
// Signs i at bits 12 + i and 24 + i, so a shift by 3 - k lines both signs of
// word k up. `s` holds them in place from bit b, `mul` is 2^(12 - b) +
// 2^(24 - b).
uint iqr_signs(uint s, uint mul) {
#if defined(IQR_IQ2_S)
    return s * mul;
#else
    // Seven stored signs; the eighth makes their parity even.
    return bitfieldInsert(s * mul, uint(bitCount(s)), 31, 1);
#endif
}
#endif

// The task's eight weights l: IQ2's four words with their signs, IQ1's word.
IqrGroup iqr_group(IqrTask k, uint l) {
#if defined(IQR_IQ2_XS)
    const uint q = uint(k.qv[l]);
    const uvec4 w = iqr_tab[q & 511u];
    const uint s = iqr_signs(q & 0xfe00u, 0x8008u);
#else
    const uint ix = l < 2u ? k.ix[l & 1u] & 0xffffu : k.ix[l & 1u] >> 16u;
#ifdef IQR_IQ1
    return iqr_tab[ix];
#elif defined(IQR_IQ2_XXS)
    const uvec4 w = iqr_tab[ix];
    const uint sh = 7u * (l & 1u);
    const uint s = iqr_signs((l < 2u ? k.bits : k.bits >> 14u) & (0x7fu << sh), 0x1001000u >> sh);
#else
    const uvec4 w = iqr_tab[ix];
    const uint sh = 8u * (l & 1u);
    const uint s = iqr_signs((l < 2u ? k.bits : k.bits >> 16u) & (0xffu << sh), 0x1001000u >> sh);
#endif
#endif
#ifndef IQR_IQ1
    // Masked first, so that each word is one shift-add: the entries have no
    // sign bits, and a shift by up to four is free in an add.
    return w + ((uvec4(s) & uvec4(0x10001000u, 0x20002000u, 0x40004000u, 0x80008000u))
                << uvec4(3u, 2u, 1u, 0u));
#endif
}

float iqr_sum8(vec4 a, vec4 b) {
    return ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
}

// Adds weights l times their activations to the task's two partial sums.
void iqr_dot(IqrTask k, IqrGroup w, uint l, vec4 xa, vec4 xb, float xsum, inout float s0, inout float s1) {
#ifdef IQR_IQ1
    const vec2 w01 = unpackHalf2x16(w & 0xc000c000u), w23 = unpackHalf2x16((w << 2u) & 0xc000c000u);
    const vec2 w45 = unpackHalf2x16((w << 4u) & 0xc000c000u), w67 = unpackHalf2x16((w << 6u) & 0xc000c000u);
#else
    const vec2 w04 = unpackHalf2x16(w.x), w15 = unpackHalf2x16(w.y);
    const vec2 w26 = unpackHalf2x16(w.z), w37 = unpackHalf2x16(w.w);
    const vec2 w01 = vec2(w04.x, w15.x), w23 = vec2(w26.x, w37.x);
    const vec2 w45 = vec2(w04.y, w15.y), w67 = vec2(w26.y, w37.y);
#endif
#if defined(IQR_IQ2_XXS)
    s0 = fma(w01.x, xa.x, s0); s0 = fma(w45.x, xb.x, s0);
    s0 = fma(w01.y, xa.y, s0); s0 = fma(w45.y, xb.y, s0);
    s0 = fma(w23.x, xa.z, s0); s0 = fma(w67.x, xb.z, s0);
    s0 = fma(w23.y, xa.w, s0); s0 = fma(w67.y, xb.w, s0);
#elif defined(IQR_IQ1_S)
    s0 = fma(w01.x, xa.x, s0); s0 = fma(w01.y, xa.y, s0);
    s0 = fma(w23.x, xa.z, s0); s0 = fma(w23.y, xa.w, s0);
    s0 = fma(w45.x, xb.x, s0); s0 = fma(w45.y, xb.y, s0);
    s0 = fma(w67.x, xb.z, s0); s0 = fma(w67.y, xb.w, s0);
#else
    float e = fma(w01.x, xa.x, fma(w01.y, xa.y, fma(w23.x, xa.z, w23.y * xa.w)))
            + fma(w45.x, xb.x, fma(w45.y, xb.y, fma(w67.x, xb.z, w67.y * xb.w)));
#if defined(IQR_IQ1_M)
    e = fma((k.bits & (8u << (4u * l))) != 0u ? -0.25 : 0.25, xsum, e);
#endif
    if (l < 2u) s0 += e; else s1 += e;
#endif
}

// Adds a task's partial sums to its row. IQ2_XXS and IQ1 keep it a separate
// add: fused with the scale product it would round differently from one
// caller to the next. Parameter-only, so `precise` stays contained
// (common.glsl).
float iqr_add(float a, float b) {
    precise float r = a + b;
    return r;
}

#ifdef IQR_IQ1_M
// Fix which of the two scale products is rounded before the FMA.
float iqr_scaled_pair(float d0, float s0, float d1, float s1) {
    precise float value = fma(d0, s0, d1 * s1);
    return value;
}
#endif

float iqr_finish(IqrTask k, float acc, float xsum, float s0, float s1) {
#if defined(IQR_IQ2_XXS)
    return iqr_add(acc, k.d0 * s0);
#elif defined(IQR_IQ1_S)
    return iqr_add(acc, k.d0 * fma((k.bits & 0x8000u) != 0u ? -0.25 : 0.25, xsum, s0));
#elif defined(IQR_IQ1_M)
    return iqr_add(acc, iqr_scaled_pair(k.d0, s0, k.d1, s1));
#else
    return acc + k.d * (k.d0 * s0 + k.d1 * s1);
#endif
}

float iqr_reduce(float v) {
    v += subgroupShuffleXor(v, 4u);
    v += subgroupShuffleXor(v, 2u);
    v += subgroupShuffleXor(v, 1u);
    return v;
}

// Whole rows (`blocks` blocks of 256 values) against the first n of the
// activation rows at `x`, by eight lanes that take every eighth task each. A
// task's weights are decoded once for all n.
void iqr_rows(uint64_t rows[IQR_ROWS], uint64_t x[IQR_TOKENS], const uint n, uint blocks, uint lane,
              out float acc[IQR_TOKENS][IQR_ROWS]) {
    [[unroll]] for (uint m = 0u; m < IQR_TOKENS; m++) {
        [[unroll]] for (uint r = 0u; r < IQR_ROWS; r++) acc[m][r] = 0.0;
    }
    for (uint blk = 0u; blk < blocks; blk++) {
        IqrTask k[IQR_ROWS];
        float s0[IQR_TOKENS][IQR_ROWS], s1[IQR_TOKENS][IQR_ROWS], xsum[IQR_TOKENS];
        [[unroll]] for (uint r = 0u; r < IQR_ROWS; r++) k[r] = iqr_load(rows[r], blk * IQR_BLOCK, lane);
        [[unroll]] for (uint m = 0u; m < IQR_TOKENS; m++) {
            xsum[m] = 0.0;
            [[unroll]] for (uint r = 0u; r < IQR_ROWS; r++) { s0[m][r] = 0.0; s1[m][r] = 0.0; }
        }
        const uint xi = (blk * 8u + lane) * 8u;
        [[unroll]] for (uint l = 0u; l < 4u; l++) {
            vec4 xa[IQR_TOKENS], xb[IQR_TOKENS];
            [[unroll]] for (uint m = 0u; m < IQR_TOKENS; m++) {
                if (m < n) {
                    F32x4 xp = F32x4(x[m]);
                    xa[m] = xp.v[xi + 2u * l];
                    xb[m] = xp.v[xi + 2u * l + 1u];
#if defined(IQR_IQ1_S)
                    xsum[m] += iqr_sum8(xa[m], xb[m]);
#elif defined(IQR_IQ1_M)
                    xsum[m] = iqr_sum8(xa[m], xb[m]);
#endif
                }
            }
            [[unroll]] for (uint r = 0u; r < IQR_ROWS; r++) {
                const IqrGroup w = iqr_group(k[r], l);
                [[unroll]] for (uint m = 0u; m < IQR_TOKENS; m++) {
                    if (m < n) iqr_dot(k[r], w, l, xa[m], xb[m], xsum[m], s0[m][r], s1[m][r]);
                }
            }
        }
        [[unroll]] for (uint m = 0u; m < IQR_TOKENS; m++) {
            if (m < n) {
                [[unroll]] for (uint r = 0u; r < IQR_ROWS; r++) {
                    acc[m][r] = iqr_finish(k[r], acc[m][r], xsum[m], s0[m][r], s1[m][r]);
                }
            }
        }
    }
    [[unroll]] for (uint m = 0u; m < IQR_TOKENS; m++) {
        if (m < n) {
            [[unroll]] for (uint r = 0u; r < IQR_ROWS; r++) acc[m][r] = iqr_reduce(acc[m][r]);
        }
    }
}
