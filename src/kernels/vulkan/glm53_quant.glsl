// GGUF block decoders for GLM 5.3 Flash and Gemma 4 (src/gguf.rs is the CPU
// version; layouts and value formulas are ggml's as antirez's ds4, MIT, has
// them, and ggml's own, llama.cpp MIT, for Q4_0, Q5_K, Q6_K, IQ4_NL, IQ2_S).
// Every decoder turns one "task" of 32 consecutive values of a row into
// floats: one Q8_0, Q4_0 or IQ4_NL block, one 32-value sub-block of Q4_K,
// Q5_K or Q6_K, two 16-value groups of Q2_K, one 32-value group of IQ2_XXS
// or IQ2_S, or 32 BF16/F32 values. Each value is a product of small factors
// in ggml's order; where it is not exact in f32 (Q6_K) the order is pinned
// with `precise`.

#define GLM53_TASK 32u

// A product pinned as written (`precise`), declared as `name`; see
// common.glsl for the two forms.
#if defined(GLM53_EXACT_GEMV_WEIGHTS) || !defined(LILY_PRECISE_LEGACY)
float glm53_precise_mul(float a, float b) {
    precise float r = a * b;
    return r;
}
#endif
#ifdef LILY_PRECISE_LEGACY
#define GLM53_PRECISE_MUL(name, a, b) precise float name = (a) * (b)
#else
#define GLM53_PRECISE_MUL(name, a, b) const float name = glm53_precise_mul(a, b)
#endif

// Even an exact weight can be reassociated with the activation multiply
// on Borealis. Pin the GEMV product through parameters, so glslang leaves
// the dot's FMAs alone (see common.glsl). Keep other schedules unchanged.
#ifdef GLM53_EXACT_GEMV_WEIGHTS
#define GLM53_WEIGHT(scale, value) glm53_precise_mul(scale, value)
#else
#define GLM53_WEIGHT(scale, value) ((scale) * (value))
#endif

// Type ids (GGUF): the kernels take the type as a compile-time constant.
#define GLM53_F32 0u
#define GLM53_F16 1u
#define GLM53_Q4_0 2u
#define GLM53_Q5_0 6u
#define GLM53_Q5_1 7u
#define GLM53_Q8_0 8u
#define GLM53_Q2_K 10u
#define GLM53_Q4_K 12u
#define GLM53_Q5_K 13u
#define GLM53_Q6_K 14u
#define GLM53_IQ2_XXS 16u
#define GLM53_IQ2_XS 17u
#define GLM53_IQ3_XXS 18u
#define GLM53_IQ1_S 19u
#define GLM53_IQ4_NL 20u
#define GLM53_IQ3_S 21u
#define GLM53_IQ2_S 22u
#define GLM53_IQ4_XS 23u
#define GLM53_IQ1_M 29u
#define GLM53_BF16 30u
#define GLM53_MXFP4 39u
#define GLM53_NVFP4 40u
#define GLM53_Q1_0 41u
#define GLM53_Q2_0 42u

float glm53_h2f(uint bits) { return unpackHalf2x16(bits).x; }

// Bytes of a 32-value task inside a row: the tasks of one block are laid out
// at the block's offset; this gives the block's byte offset for task t.
// Q8_0 34-byte blocks of 32; K-quants 256-value blocks.

// --- Q8_0: f16 d, 32 int8. Block base is 2-byte aligned. ---
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer GlmU16x4 { u16vec4 v[]; };

void glm53_decode_q8_0(uint64_t row, uint t, out float w[32]) {
    const uint64_t b = row + uint64_t(t) * 34u;
    const float d = glm53_h2f(uint(U16(b).v[0]));
    [[unroll]] for (uint g = 0u; g < 4u; g++) {
        const u16vec4 qv = GlmU16x4(b + 2u + 8u * g).v[0];
        [[unroll]] for (uint k = 0u; k < 4u; k++) {
            const uint pair = uint(qv[k]);
            w[8u * g + 2u * k] = d * float(int(pair << 24) >> 24);
            w[8u * g + 2u * k + 1u] = d * float(int(pair << 16) >> 24);
        }
    }
}

// --- Q4_K: f16 d, f16 dmin, 12 scale bytes, 128 nibble bytes (144-byte
// blocks, 16-byte aligned in these rows). Task t: block t / 8, sub-block
// j = t % 8: 6-bit scale and min, the low (even j) or high nibbles of bytes
// 32 * (j / 2).. ---
vec2 glm53_q4k_factors(uint64_t b, uint j) {
    const uvec4 header = U32x4(b).v[0];
    const uint shift = 8u * (j & 3u);
    const uint scale_byte = header.y >> shift, min_byte = header.z >> shift;
    const uint extra = header.w >> shift;
    const uint sc = j < 4u ? scale_byte & 63u : (extra & 15u) | ((scale_byte >> 2u) & 48u);
    const uint mn = j < 4u ? min_byte & 63u : ((extra >> 4u) & 15u) | ((min_byte >> 2u) & 48u);
    return vec2(glm53_h2f(header.x & 0xffffu) * float(sc), glm53_h2f(header.x >> 16u) * float(mn));
}

void glm53_decode_q4_k(uint64_t row, uint t, out float w[32]) {
    const uint64_t b = row + uint64_t(t >> 3u) * 144u;
    const uint j = t & 7u;
    const vec2 factors = glm53_q4k_factors(b, j);
    const uint shift = (j & 1u) * 4u;
    const uint64_t qs = b + 16u + (j >> 1u) * 32u;
    [[unroll]] for (uint q = 0u; q < 2u; q++) {
        const uvec4 v = U32x4(qs + 16u * q).v[0];
        [[unroll]] for (uint c = 0u; c < 4u; c++) {
            const uint word = (v[c] >> shift) & 0x0f0f0f0fu;
            const u16vec2 even = unpack16(word & 0x00ff00ffu);
            const u16vec2 odd = unpack16((word >> 8u) & 0x00ff00ffu);
            const vec4 codes = vec4(even.x, odd.x, even.y, odd.y);
            [[unroll]] for (uint k = 0u; k < 4u; k++)
                w[16u * q + 4u * c + k] = factors.x * codes[k] - factors.y;
        }
    }
}

// --- Q2_K: 16 scale bytes (low nibble scale, high nibble min), 64 bytes of
// 2-bit codes, f16 d, f16 dmin (84-byte blocks, 4-byte aligned). Task t:
// block t / 8, groups g = 2 (t % 8) and g + 1, which read the 32 bytes at
// 32 * ((t % 8) / 4) at bit 2 * (t % 4). ---
void glm53_decode_q2_k(uint64_t row, uint t, out float w[32]) {
    const uint64_t b = row + uint64_t(t >> 3u) * 84u;
    const uint j = t & 7u;
    const uint dd = U32(b + 80u).v[0];
    const float d = glm53_h2f(dd & 0xffffu);
    const float dmin = glm53_h2f(dd >> 16u);
    const uint sc2 = uint(U16(b + 2u * j).v[0]);
    const uint shift = (j & 3u) * 2u;
    const uint64_t qs = b + 16u + (j >> 2u) * 32u;
    [[unroll]] for (uint h = 0u; h < 2u; h++) {
        const uint sc = (sc2 >> (8u * h)) & 0xffu;
        const float scale = d * float(sc & 0xfu);
        const float minv = dmin * float(sc >> 4u);
        [[unroll]] for (uint c = 0u; c < 4u; c++) {
            const uint word = U32(qs + 16u * h + 4u * c).v[0] >> shift;
            [[unroll]] for (uint k = 0u; k < 4u; k++) {
                w[16u * h + 4u * c + k] = scale * float((word >> (8u * k)) & 3u) - minv;
            }
        }
    }
}

// Byte offsets into the device's static read-only IQ lookup-table buffer
// (`lily_iq_luts()`, uploaded once in src/vulkan.rs, 16-byte aligned). Storing
// these tables in GPU memory rather than GLSL global array initializers
// prevents `glslc -O` (`private-to-local`) from lowering each table into a
// Function-scope copy (`OpVariable ... Function` + `OpStore`), which causes
// 2-8 KB/thread of scratch-memory spills on Mesa AGX1 (M1).
#define GLM53_LUT_IQ2XXS_GRID    0u      // 512 x u32   (2048 B)
#define GLM53_LUT_IQ2XXS_GRID_H  2048u   // 256 x uvec4 (4096 B)
#define GLM53_LUT_IQ2XXS_SIGNS_H 6144u   // 128 x uvec4 (2048 B)
#define GLM53_LUT_IQ2XS_GRID     8192u   // 1024 x u32  (4096 B)
#define GLM53_LUT_IQ2S_GRID      12288u  // 2048 x u32  (8192 B)
#define GLM53_LUT_IQ3XXS_GRID    20480u  // 256 x u32   (1024 B)
#define GLM53_LUT_IQ1S_GRID      21504u  // 4096 x u32  (16384 B)
#define GLM53_LUT_IQ1S_GRID_P    37888u  // 1024 x u32  (4096 B)
#define GLM53_LUT_IQ2S_GRID_P    41984u  // 512 x u32   (2048 B)
#define GLM53_LUT_IQ2XS_GRID_P   44032u  // 256 x u32   (1024 B)
#define GLM53_LUT_IQ3S_GRID      45056u  // 512 x u32   (2048 B)

#define glm53_iq2xxs_grid    (RO_U32(lily_iq_luts() + GLM53_LUT_IQ2XXS_GRID).v)
#define glm53_iq2xxs_grid_h  (RO_U32x4(lily_iq_luts() + GLM53_LUT_IQ2XXS_GRID_H).v)
#define glm53_iq2xxs_signs_h (RO_U32x4(lily_iq_luts() + GLM53_LUT_IQ2XXS_SIGNS_H).v)
#define glm53_iq2xs_grid     (RO_U32(lily_iq_luts() + GLM53_LUT_IQ2XS_GRID).v)
#define glm53_iq2s_grid      (RO_U32(lily_iq_luts() + GLM53_LUT_IQ2S_GRID).v)
#define glm53_iq3xxs_grid    (RO_U32(lily_iq_luts() + GLM53_LUT_IQ3XXS_GRID).v)
#define glm53_iq1s_grid      (RO_U32(lily_iq_luts() + GLM53_LUT_IQ1S_GRID).v)
#define glm53_iq1s_grid_p    (RO_U32(lily_iq_luts() + GLM53_LUT_IQ1S_GRID_P).v)
#define glm53_iq2s_grid_p    (RO_U32(lily_iq_luts() + GLM53_LUT_IQ2S_GRID_P).v)
#define glm53_iq2xs_grid_p   (RO_U32(lily_iq_luts() + GLM53_LUT_IQ2XS_GRID_P).v)
#define glm53_iq3s_grid      (RO_U32(lily_iq_luts() + GLM53_LUT_IQ3S_GRID).v)

// --- IQ2_XXS: f16 d, then per 32 values two words: four grid indices and
// four 7-bit sign indices plus a 4-bit scale (66-byte blocks, 2-byte
// aligned). The sign byte of index s is s with an even-parity eighth bit. ---

void glm53_decode_iq2_xxs(uint64_t row, uint t, out float w[32]) {
    const uint64_t b = row + uint64_t(t >> 3u) * 66u;
    const uint ib = t & 7u;
    const float d = glm53_h2f(uint(U16(b).v[0]));
    const uint64_t q = b + 2u + 8u * ib;
#ifdef GLM53_EXACT_GEMV_WEIGHTS
    // Reuse the dot kernel's packed grid. A word holds values k and k+4.
    const u16vec4 packed = GlmU16x4(q).v[0];
    const uint indices = pack32(packed.xy), aux = pack32(packed.zw);
    const float scale = 0.125 * d * float(2u * (aux >> 28u) + 1u);
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        const uint g = (indices >> (8u * l)) & 0xffu;
        const uint s7 = (aux >> (7u * l)) & 127u;
        // A second sign lookup cost 13% on the M1 Air (2026-12-27) at
        // one row (2048 x 2304). Put signs 0..3 in bits 12..15 and 4..6
        // in 28..30, then supply sign 7 from parity. Shift each pair into
        // the two vacant sign bits of the positive half magnitudes.
        const uint signs = bitfieldInsert(s7 * 0x01001000u, uint(bitCount(s7)), 31, 1);
        const uvec4 mask = uvec4(0x10001000u, 0x20002000u, 0x40004000u, 0x80008000u);
        const uvec4 code = glm53_iq2xxs_grid_h[g] + ((uvec4(signs) & mask) << uvec4(3u, 2u, 1u, 0u));
        [[unroll]] for (uint k = 0u; k < 4u; k++) {
            const vec2 pair = unpackHalf2x16(code[k]);
            w[8u * l + k] = GLM53_WEIGHT(scale, pair.x);
            w[8u * l + k + 4u] = GLM53_WEIGHT(scale, pair.y);
        }
    }
#else
    const uint aux0 = uint(U16(q).v[0]) | (uint(U16(q).v[1]) << 16u);
    const uint aux1 = uint(U16(q).v[2]) | (uint(U16(q).v[3]) << 16u);
    const float scale = 0.125 * d * float(2u * (aux1 >> 28u) + 1u);
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        const uint g = (aux0 >> (8u * l)) & 0xffu;
        const uint s7 = (aux1 >> (7u * l)) & 127u;
        const uint signs = s7 | ((bitCount(s7) & 1u) << 7u);
        const uint lo = glm53_iq2xxs_grid[2u * g];
        const uint hi = glm53_iq2xxs_grid[2u * g + 1u];
        [[unroll]] for (uint k = 0u; k < 8u; k++) {
            const float v = float(((k < 4u ? lo : hi) >> (8u * (k & 3u))) & 0xffu);
            w[8u * l + k] = scale * ((signs >> k & 1u) != 0u ? -v : v);
        }
    }
#endif
}

// Gemma 4's types, compiled only into the kernels that take them (a file
// defines GLM53_EXT_TYPES for those): GLM's kernels stay as they were.
#ifdef GLM53_EXT_TYPES
// --- Q4_0 and IQ4_NL: f16 d, 16 nibble bytes (18-byte blocks, 2-byte
// aligned); value j is the low nibble of byte j, value j + 16 its high
// nibble: Q4_0 (code - 8) * d, IQ4_NL d * kvalues_iq4nl[code]. ---
void glm53_decode_q4_0(uint64_t row, uint t, out float w[32]) {
    const uint64_t b = row + uint64_t(t) * 18u;
    const float d = glm53_h2f(uint(U16(b).v[0]));
    [[unroll]] for (uint i = 0u; i < 8u; i++) {
        const uint pair = uint(U16(b + 2u).v[i]);
        [[unroll]] for (uint k = 0u; k < 2u; k++) {
            const uint byte = (pair >> (8u * k)) & 0xffu;
#ifdef GLM53_EXACT_GEMV_WEIGHTS
            // Subtract the bias in F32. Both nibbles convert exactly.
            w[2u * i + k] = GLM53_WEIGHT(d, float(byte & 0xfu) - 8.0);
            w[2u * i + k + 16u] = GLM53_WEIGHT(d, float(byte >> 4u) - 8.0);
#else
            w[2u * i + k] = float(int(byte & 0xfu) - 8) * d;
            w[2u * i + k + 16u] = float(int(byte >> 4u) - 8) * d;
#endif
        }
    }
}

// (dot, sum) of 32 values with 32 f32 activations at `x` (16-byte aligned).
vec2 glm53_task_dot_sum(in float w[32], uint64_t x) {
    float acc = 0.0, sx = 0.0;
    [[unroll]] for (uint q = 0u; q < 8u; q++) {
        const vec4 v = F32x4(x + 16u * q).v[0];
        acc += w[4u * q] * v.x + w[4u * q + 1u] * v.y + w[4u * q + 2u] * v.z + w[4u * q + 3u] * v.w;
        sx += (v.x + v.y) + (v.z + v.w);
    }
    return vec2(acc, sx);
}

// The IQ4_NL code value (ggml's kvalues_iq4nl): a select tree, not a dynamically indexed array
// (which the compiler copies to per-thread scratch).
float glm53_iq4nl_value(uint c) {
    // The sixteen codes as signed bytes, four to a word (little-endian).
    const uint w = c < 8u ? (c < 4u ? 0xBFAD9881u : 0xF6EADDCFu)
                          : (c < 12u ? 0x26190D01u : 0x71594535u);
    return float(bitfieldExtract(int(w), int(8u * (c & 3u)), 8));
}

void glm53_decode_iq4_nl(uint64_t row, uint t, out float w[32]) {
    const uint64_t b = row + uint64_t(t) * 18u;
    const float d = glm53_h2f(uint(U16(b).v[0]));
    [[unroll]] for (uint i = 0u; i < 8u; i++) {
        const uint pair = uint(U16(b + 2u).v[i]);
        [[unroll]] for (uint k = 0u; k < 2u; k++) {
            const uint byte = (pair >> (8u * k)) & 0xffu;
            w[2u * i + k] = GLM53_WEIGHT(d, glm53_iq4nl_value(byte & 0xfu));
            w[2u * i + k + 16u] = GLM53_WEIGHT(d, glm53_iq4nl_value(byte >> 4u));
        }
    }
}

// The 6-bit scale and min of sub-block j of a Q4_K/Q5_K block at b (scale
// bytes at b + 4..16).
void glm53_k4_scale_min(uint64_t b, uint j, out uint sc, out uint m) {
    const uvec4 header = U32x4(b).v[0];
    const uint shift = 8u * (j & 3u);
    const uint scale_byte = header.y >> shift, min_byte = header.z >> shift;
    const uint extra = header.w >> shift;
    sc = j < 4u ? scale_byte & 63u : (extra & 15u) | ((scale_byte >> 2u) & 48u);
    m = j < 4u ? min_byte & 63u : ((extra >> 4u) & 15u) | ((min_byte >> 2u) & 48u);
}

// --- Q5_K: f16 d, f16 dmin, 12 scale bytes (Q4_K's), 32 bytes of high
// bits, 128 nibble bytes (176-byte blocks, 16-byte aligned in 2816-wide
// rows; read as 32-bit words). Task t: block t / 8, sub-block j = t % 8:
// Q4_K's nibbles plus bit j of high byte l as 16. ---
void glm53_decode_q5_k(uint64_t row, uint t, out float w[32]) {
    const uint64_t b = row + uint64_t(t >> 3u) * 176u;
    const uint j = t & 7u;
    const vec2 factors = glm53_q4k_factors(b, j);
    const uint shift = (j & 1u) * 4u;
    const uint64_t qs = b + 48u + (j >> 1u) * 32u;
    [[unroll]] for (uint q = 0u; q < 2u; q++) {
        const uvec4 v = U32x4(qs + 16u * q).v[0];
        const uvec4 h = U32x4(b + 16u + 16u * q).v[0] >> j;
        [[unroll]] for (uint c = 0u; c < 4u; c++) {
            const uint word = ((v[c] >> shift) & 0x0f0f0f0fu) | ((h[c] << 4u) & 0x10101010u);
            const u16vec2 even = unpack16(word & 0x00ff00ffu);
            const u16vec2 odd = unpack16((word >> 8u) & 0x00ff00ffu);
            const vec4 codes = vec4(even.x, odd.x, even.y, odd.y);
            [[unroll]] for (uint k = 0u; k < 4u; k++)
                w[16u * q + 4u * c + k] = factors.x * codes[k] - factors.y;
        }
    }
}

// --- Q6_K: 128 bytes of low nibbles, 64 of 2-bit highs, 16 int8 scales,
// f16 d (210-byte blocks, 2-byte aligned: read as 16-bit words). Task t:
// block t / 8, half n = (t % 8) / 4, quarter q = t % 4: value l takes nibble
// q / 2 of byte 64 n + 32 (q & 1) + l, bits 2 q of high byte 32 n + l,
// scale 8 n + 2 q + l / 16; value = (d * scale) * (code - 32). ---
void glm53_decode_q6_k(uint64_t row, uint t, out float w[32]) {
    const uint64_t b = row + uint64_t(t >> 3u) * 210u;
    const uint n = (t >> 2u) & 1u, q = t & 3u;
    const float d = glm53_h2f(uint(U16(b).v[104]));
    const uint sw = uint(U16(b + 192u).v[4u * n + q]);
    GLM53_PRECISE_MUL(s0, d, float(int(sw << 24) >> 24));
    GLM53_PRECISE_MUL(s1, d, float(int(sw << 16) >> 24));
    const uint64_t ql = b + 64u * n + 32u * (q & 1u);
    const uint64_t qh = b + 128u + 32u * n;
    const uint lshift = 4u * (q >> 1u), hshift = 2u * q;
    [[unroll]] for (uint g = 0u; g < 4u; g++) {
        const u16vec4 lv = GlmU16x4(ql + 8u * g).v[0];
        const u16vec4 hv = GlmU16x4(qh + 8u * g).v[0];
        const float sc = g < 2u ? s0 : s1;
        [[unroll]] for (uint j = 0u; j < 4u; j++) {
            const uint lo = uint(lv[j]) >> lshift;
            const uint hi = uint(hv[j]) >> hshift;
            [[unroll]] for (uint k = 0u; k < 2u; k++) {
                const uint c = ((lo >> (8u * k)) & 0xfu) | (((hi >> (8u * k)) & 3u) << 4u);
                GLM53_PRECISE_MUL(v, sc, float(int(c) - 32));
                w[8u * g + 2u * j + k] = v;
            }
        }
    }
}

// --- IQ2_S: f16 d, 32 grid-index low bytes, 32 sign bytes, 8 high-bit
// bytes, 8 scale bytes (82-byte blocks, 2-byte aligned). Task t: block
// t / 8, group ib = t % 8: values 8 l + j (l < 4) are grid vector qs[4 ib +
// l] | ((qh[ib] << (8 - 2 l)) & 0x300) times d (0.5 + scale nibble l / 2)
// / 4, negated by bit j of sign byte 4 ib + l. ---

void glm53_decode_iq2_s(uint64_t row, uint t, out float w[32]) {
    const uint64_t b = row + uint64_t(t >> 3u) * 82u;
    const uint ib = t & 7u;
    const float d = glm53_h2f(uint(U16(b).v[0]));
    const uint qs = uint(U16(b + 2u).v[2u * ib]) | (uint(U16(b + 2u).v[2u * ib + 1u]) << 16u);
    const uint sg = uint(U16(b + 34u).v[2u * ib]) | (uint(U16(b + 34u).v[2u * ib + 1u]) << 16u);
    const uint hs = uint(U16(b + 66u).v[ib >> 1u]) >> (8u * (ib & 1u));
    const uint scb = uint(U16(b + 74u).v[ib >> 1u]) >> (8u * (ib & 1u));
    const float db0 = d * (0.5 + float(scb & 0xfu)) * 0.25;
    const float db1 = d * (0.5 + float((scb >> 4u) & 0xfu)) * 0.25;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        const uint g = ((qs >> (8u * l)) & 0xffu) | (((hs & 0xffu) << (8u - 2u * l)) & 0x300u);
        const uint lo = glm53_iq2s_grid[2u * g];
        const uint hi = glm53_iq2s_grid[2u * g + 1u];
        const uint signs = (sg >> (8u * l)) & 0xffu;
        const float dl = l < 2u ? db0 : db1;
        [[unroll]] for (uint k = 0u; k < 8u; k++) {
            const float v = GLM53_WEIGHT(dl, float(((k < 4u ? lo : hi) >> (8u * (k & 3u))) & 0xffu));
            w[8u * l + k] = (signs >> k & 1u) != 0u ? -v : v;
        }
    }
}

#endif

#ifdef GLM53_INKLING_TYPES
// Doubled E2M1 table shared by MXFP4 and NVFP4 (ggml kvalues_fp4).
float glm53_fp4_value(uint c) {
    const uint mag = c & 7u;
    const float v = mag < 4u ? float(mag) : (mag == 4u ? 4.0 : (mag == 5u ? 6.0 : (mag == 6u ? 8.0 : 12.0)));
    return (c & 8u) != 0u ? -v : v;
}

// Unsigned E4M3 scale divided by 2 (ggml ggml_ue4m3_to_fp32).
float glm53_ue4m3_to_f32(uint x) {
    if (x == 0u || x == 0x7fu) return 0.0;
    const uint exp = (x >> 3u) & 0xfu;
    const float man = float(x & 7u);
    const float raw = exp == 0u
        ? man * uintBitsToFloat((127u - 9u) << 23u)
        : (1.0 + man * 0.125) * uintBitsToFloat((127u + exp - 7u) << 23u);
    return raw * 0.5;
}

// --- MXFP4: 1 byte E8M0 exponent, 16 nibble bytes (17-byte blocks, 32 values). ---
void glm53_decode_mxfp4(uint64_t row, uint t, out float w[32]) {
    const uint64_t b = row + uint64_t(t) * 17u;
    const uint e = uint(U8(b).v[0]);
    const float d = e < 2u ? uintBitsToFloat(0x00200000u << e) : uintBitsToFloat((e - 1u) << 23u);
    [[unroll]] for (uint j = 0u; j < 16u; j++) {
        const uint byte = uint(U8(b + 1u).v[j]);
        w[j] = glm53_fp4_value(byte & 0xfu) * d;
        w[j + 16u] = glm53_fp4_value(byte >> 4u) * d;
    }
}

// --- NVFP4: 4 UE4M3 scales, 32 nibble bytes (36-byte blocks, 64 values = 2 tasks). ---
void glm53_decode_nvfp4(uint64_t row, uint t, out float w[32]) {
    const uint64_t b = row + uint64_t(t >> 1u) * 36u;
    const uint half_idx = t & 1u;
    const uint sw = U32(b).v[0];
    [[unroll]] for (uint sb = 0u; sb < 2u; sb++) {
        const uint s = 2u * half_idx + sb;
        const float d = glm53_ue4m3_to_f32((sw >> (8u * s)) & 0xffu);
        const uint64_t qs = b + 4u + 8u * s;
        [[unroll]] for (uint q = 0u; q < 2u; q++) {
            const uint word = U32(qs).v[q];
            [[unroll]] for (uint k = 0u; k < 4u; k++) {
                const uint byte = (word >> (8u * k)) & 0xffu;
                w[16u * sb + 4u * q + k] = glm53_fp4_value(byte & 0xfu) * d;
                w[16u * sb + 4u * q + k + 8u] = glm53_fp4_value(byte >> 4u) * d;
            }
        }
    }
}

// --- Q1_0: f16 d, 16 bytes of 1-bit codes (18-byte blocks, 128 values = 4 tasks). ---
void glm53_decode_q1_0(uint64_t row, uint t, out float w[32]) {
    const uint64_t b = row + uint64_t(t >> 2u) * 18u;
    const uint q = t & 3u;
    const float d = glm53_h2f(uint(U16(b).v[0]));
    const uint bits = uint(U16(b + 2u + 4u * q).v[0]) | (uint(U16(b + 2u + 4u * q).v[1]) << 16u);
    [[unroll]] for (uint i = 0u; i < 32u; i++) {
        w[i] = ((bits >> i) & 1u) != 0u ? d : -d;
    }
}

// --- Q2_0: f16 d, 16 bytes of 2-bit codes (18-byte blocks, 64 values = 2 tasks). ---
void glm53_decode_q2_0(uint64_t row, uint t, out float w[32]) {
    const uint64_t b = row + uint64_t(t >> 1u) * 18u;
    const uint half_idx = t & 1u;
    const float d = glm53_h2f(uint(U16(b).v[0]));
    const uint64_t qs = b + 2u + 8u * half_idx;
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        const uint pair = uint(U16(qs).v[i]);
        [[unroll]] for (uint k = 0u; k < 8u; k++) {
            const uint q = (pair >> (2u * k)) & 3u;
            w[8u * i + k] = float(int(q) - 1) * d;
        }
    }
}

// --- IQ4_XS: f16 d, u16 scales_h, 4 bytes scales_l, 128 nibble bytes (136-byte blocks). ---
float glm53_iq4xs_value(uint c) {
    const uint w = c < 8u ? (c < 4u ? 0xBFAD9881u : 0xF6EADDCFu)
                          : (c < 12u ? 0x26190D01u : 0x71594535u);
    return float(bitfieldExtract(int(w), int(8u * (c & 3u)), 8));
}

void glm53_decode_iq4_xs(uint64_t row, uint t, out float w[32]) {
    const uint64_t b = row + uint64_t(t >> 3u) * 136u;
    const uint ib = t & 7u;
    const float d = glm53_h2f(uint(U16(b).v[0]));
    const uint sh = uint(U16(b + 2u).v[0]);
    const uint sl = U32(b + 4u).v[0];
    const uint ls = ((sl >> (4u * ib)) & 0xfu) | (((sh >> (2u * ib)) & 3u) << 4u);
    const float dl = d * float(int(ls) - 32);
    const uint64_t qs = b + 8u + 16u * ib;
    [[unroll]] for (uint i = 0u; i < 8u; i++) {
        const uint pair = uint(U16(qs).v[i]);
        [[unroll]] for (uint k = 0u; k < 2u; k++) {
            const uint byte = (pair >> (8u * k)) & 0xffu;
            w[2u * i + k] = GLM53_WEIGHT(dl, glm53_iq4xs_value(byte & 0xfu));
            w[2u * i + k + 16u] = GLM53_WEIGHT(dl, glm53_iq4xs_value(byte >> 4u));
        }
    }
}

// --- IQ2_XS: f16 d, 32 u16 grid+sign words, 8 scale bytes (74-byte blocks). ---

void glm53_decode_iq2_xs(uint64_t row, uint t, out float w[32]) {
    const uint64_t b = row + uint64_t(t >> 3u) * 74u;
    const uint ib = t & 7u;
    const float d = glm53_h2f(uint(U16(b).v[0]));
    const uint scb = (uint(U16(b + 66u).v[ib >> 1u]) >> (8u * (ib & 1u))) & 0xffu;
    const float db0 = d * (0.5 + float(scb & 0xfu)) * 0.25;
    const float db1 = d * (0.5 + float(scb >> 4u)) * 0.25;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        const uint q = uint(U16(b + 2u).v[4u * ib + l]);
        const uint g = q & 511u;
        const uint s7 = q >> 9u;
        const uint signs = s7 | ((bitCount(s7) & 1u) << 7u);
        const uint lo = glm53_iq2xs_grid[2u * g];
        const uint hi = glm53_iq2xs_grid[2u * g + 1u];
        const float dl = l < 2u ? db0 : db1;
        [[unroll]] for (uint k = 0u; k < 8u; k++) {
            const float v = GLM53_WEIGHT(dl, float(((k < 4u ? lo : hi) >> (8u * (k & 3u))) & 0xffu));
            w[8u * l + k] = ((signs >> k) & 1u) != 0u ? -v : v;
        }
    }
}

// --- IQ3_XXS: f16 d, 64 grid bytes, 32 scale+sign bytes (98-byte blocks). ---

void glm53_decode_iq3_xxs(uint64_t row, uint t, out float w[32]) {
    const uint64_t b = row + uint64_t(t >> 3u) * 98u;
    const uint ib = t & 7u;
    const float d = glm53_h2f(uint(U16(b).v[0]));
    const uint aux = uint(U16(b + 66u).v[2u * ib]) | (uint(U16(b + 66u).v[2u * ib + 1u]) << 16u);
    const float db = d * (0.5 + float(aux >> 28u)) * 0.5;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        const uint s7 = (aux >> (7u * l)) & 127u;
        const uint signs = s7 | ((bitCount(s7) & 1u) << 7u);
        const uint pair = uint(U16(b + 2u).v[4u * ib + l]);
        const uint g1 = glm53_iq3xxs_grid[pair & 0xffu];
        const uint g2 = glm53_iq3xxs_grid[pair >> 8u];
        [[unroll]] for (uint k = 0u; k < 4u; k++) {
            const float v1 = GLM53_WEIGHT(db, float((g1 >> (8u * k)) & 0xffu));
            const float v2 = GLM53_WEIGHT(db, float((g2 >> (8u * k)) & 0xffu));
            w[8u * l + k] = ((signs >> k) & 1u) != 0u ? -v1 : v1;
            w[8u * l + k + 4u] = ((signs >> (k + 4u)) & 1u) != 0u ? -v2 : v2;
        }
    }
}

// --- IQ3_S: f16 d, 64 bytes of 4-element grid index lows, 8 bytes of their
// ninth bits, 32 sign bytes, 4 scale bytes (110-byte blocks, 2-byte aligned). ---
void glm53_decode_iq3_s(uint64_t row, uint t, out float w[32]) {
    const uint64_t b = row + uint64_t(t >> 3u) * 110u;
    const uint ib = t & 7u;
    const float d = glm53_h2f(uint(U16(b).v[0]));
    const uint scw = uint(U16(b + 106u).v[ib >> 2u]);
    const uint scale = (scw >> (4u * (ib & 3u))) & 0xfu;
    const float dl = d * float(1u + 2u * scale);
    const uint qhb = (uint(U16(b + 66u).v[ib >> 1u]) >> (8u * (ib & 1u))) & 0xffu;
    const uint sg = uint(U16(b + 74u).v[2u * ib]) | (uint(U16(b + 74u).v[2u * ib + 1u]) << 16u);
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        const uint signs = (sg >> (8u * l)) & 0xffu;
        const uint pair = uint(U16(b + 2u).v[4u * ib + l]);
        const uint i1 = (pair & 0xffu) | (((qhb >> (2u * l)) & 1u) << 8u);
        const uint i2 = (pair >> 8u) | (((qhb >> (2u * l + 1u)) & 1u) << 8u);
        const uint g1 = glm53_iq3s_grid[i1];
        const uint g2 = glm53_iq3s_grid[i2];
        [[unroll]] for (uint k = 0u; k < 4u; k++) {
            const float v1 = GLM53_WEIGHT(dl, float((g1 >> (8u * k)) & 0xffu));
            const float v2 = GLM53_WEIGHT(dl, float((g2 >> (8u * k)) & 0xffu));
            w[8u * l + k] = ((signs >> k) & 1u) != 0u ? -v1 : v1;
            w[8u * l + k + 4u] = ((signs >> (k + 4u)) & 1u) != 0u ? -v2 : v2;
        }
    }
}

// --- IQ1_S: f16 d, 32 low grid bytes, 8 u16 high+scale+delta words (50-byte blocks). ---
void glm53_decode_iq1_s(uint64_t row, uint t, out float w[32]) {
    const uint64_t b = row + uint64_t(t >> 3u) * 50u;
    const uint ib = t & 7u;
    const float d = glm53_h2f(uint(U16(b).v[0]));
    const uint qh = uint(U16(b + 34u).v[ib]);
    const float dl = d * float(2u * ((qh >> 12u) & 7u) + 1u);
    const float delta = (qh & 0x8000u) != 0u ? -0.125 : 0.125;
    const uint qs = uint(U16(b + 2u).v[2u * ib]) | (uint(U16(b + 2u).v[2u * ib + 1u]) << 16u);
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        const uint idx = ((qs >> (8u * l)) & 0xffu) | (((qh >> (3u * l)) & 7u) << 8u);
        const uint p16 = (glm53_iq1s_grid_p[idx >> 1u] >> (16u * (idx & 1u))) & 0xffffu;
        [[unroll]] for (uint k = 0u; k < 8u; k++) {
            const int g = bitfieldExtract(int(p16), int(2u * k), 2);
            w[8u * l + k] = dl * (float(g) + delta);
        }
    }
}

// --- IQ1_M: 32 low grid bytes, 16 high+delta bytes, 8 scale bytes whose top
// nibbles pack the f16 super-scale d (56-byte blocks, 8-byte aligned). ---
void glm53_decode_iq1_m(uint64_t row, uint t, out float w[32]) {
    const uint64_t b = row + uint64_t(t >> 3u) * 56u;
    const uint ib = t & 7u;
    const uint s0 = uint(U16(b + 48u).v[0]);
    const uint s1 = uint(U16(b + 48u).v[1]);
    const uint s2 = uint(U16(b + 48u).v[2]);
    const uint s3 = uint(U16(b + 48u).v[3]);
    const uint dbits = (s0 >> 12u) | ((s1 >> 8u) & 0x00f0u) | ((s2 >> 4u) & 0x0f00u) | (s3 & 0xf000u);
    const float d = glm53_h2f(dbits);
    const uint sc = uint(U16(b + 48u).v[ib >> 1u]);
    const uint sh = 6u * (ib & 1u);
    const float dl1 = d * float(2u * ((sc >> sh) & 7u) + 1u);
    const float dl2 = d * float(2u * ((sc >> (sh + 3u)) & 7u) + 1u);
    const uint qs = U32(b).v[ib];
    const uint qh = uint(U16(b + 32u).v[ib]);
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        const uint nib = (qh >> (4u * l)) & 0xfu;
        const uint idx = ((qs >> (8u * l)) & 0xffu) | ((nib & 7u) << 8u);
        const float delta = (nib & 8u) != 0u ? -0.125 : 0.125;
        const float dl = l < 2u ? dl1 : dl2;
        const uint p16 = (glm53_iq1s_grid_p[idx >> 1u] >> (16u * (idx & 1u))) & 0xffffu;
        [[unroll]] for (uint k = 0u; k < 8u; k++) {
            const int g = bitfieldExtract(int(p16), int(2u * k), 2);
            w[8u * l + k] = GLM53_WEIGHT(dl, float(g) + delta);
        }
    }
}

#endif

#if defined(GLM53_EXT_TYPES) || defined(GLM53_INKLING_TYPES)
// --- Q5_0: f16 d, 4 bytes of 5th bits (qh), 16 nibble bytes (22-byte
// blocks, 2-byte aligned). ---
void glm53_decode_q5_0(uint64_t row, uint t, out float w[32]) {
    const uint64_t b = row + uint64_t(t) * 22u;
    const float d = glm53_h2f(uint(U16(b).v[0]));
    const uint qh = uint(U16(b + 2u).v[0]) | (uint(U16(b + 2u).v[1]) << 16u);
    [[unroll]] for (uint h = 0u; h < 8u; h++) {
        const uint pair = uint(U16(b + 6u).v[h]);
        [[unroll]] for (uint k = 0u; k < 2u; k++) {
            const uint j = 2u * h + k;
            const uint byte = (pair >> (8u * k)) & 0xffu;
            const int x0 = int((byte & 0xfu) | (((qh >> j) & 1u) << 4u)) - 16;
            const int x1 = int((byte >> 4u) | (((qh >> (j + 16u)) & 1u) << 4u)) - 16;
            GLM53_PRECISE_MUL(p0, float(x0), d);
            GLM53_PRECISE_MUL(p1, float(x1), d);
            w[j] = p0;
            w[j + 16u] = p1;
        }
    }
}

// --- Q5_1: f16 d, f16 m, 4 bytes of 5th bits (qh), 16 nibble bytes (24-byte
// blocks, 8-byte aligned). ---
void glm53_decode_q5_1(uint64_t row, uint t, out float w[32]) {
    const uint64_t b = row + uint64_t(t) * 24u;
    const uint dm = U32(b).v[0];
    const float d = glm53_h2f(dm & 0xffffu);
    const float m = glm53_h2f(dm >> 16u);
    const uint qh = U32(b + 4u).v[0];
    [[unroll]] for (uint c = 0u; c < 4u; c++) {
        const uint word = U32(b + 8u).v[c];
        [[unroll]] for (uint k = 0u; k < 4u; k++) {
            const uint j = 4u * c + k;
            const uint byte = (word >> (8u * k)) & 0xffu;
            const uint x0 = (byte & 0xfu) | (((qh >> j) & 1u) << 4u);
            const uint x1 = (byte >> 4u) | (((qh >> (j + 16u)) & 1u) << 4u);
            GLM53_PRECISE_MUL(p0, float(x0), d);
            GLM53_PRECISE_MUL(p1, float(x1), d);
            w[j] = p0 + m;
            w[j + 16u] = p1 + m;
        }
    }
}
#endif

// --- BF16, F16 and F32 rows (16-byte aligned here). ---
void glm53_decode_bf16(uint64_t row, uint t, out float w[32]) {
    const uint64_t b = row + uint64_t(t) * 64u;
    [[unroll]] for (uint q = 0u; q < 4u; q++) {
        const uvec4 v = U32x4(b + 16u * q).v[0];
        [[unroll]] for (uint c = 0u; c < 4u; c++) {
            w[8u * q + 2u * c] = uintBitsToFloat(v[c] << 16u);
            w[8u * q + 2u * c + 1u] = uintBitsToFloat(v[c] & 0xffff0000u);
        }
    }
}

void glm53_decode_f16(uint64_t row, uint t, out float w[32]) {
    const uint64_t b = row + uint64_t(t) * 64u;
    [[unroll]] for (uint q = 0u; q < 4u; q++) {
        const uvec4 v = U32x4(b + 16u * q).v[0];
        [[unroll]] for (uint c = 0u; c < 4u; c++) {
            const vec2 h = unpackHalf2x16(v[c]);
            w[8u * q + 2u * c] = h.x;
            w[8u * q + 2u * c + 1u] = h.y;
        }
    }
}

void glm53_decode_f32(uint64_t row, uint t, out float w[32]) {
    const uint64_t b = row + uint64_t(t) * 128u;
    [[unroll]] for (uint q = 0u; q < 8u; q++) {
        const vec4 v = F32x4(b + 16u * q).v[0];
        [[unroll]] for (uint c = 0u; c < 4u; c++) w[4u * q + c] = v[c];
    }
}

// The decoder of a compile-time type id.
void glm53_decode(uint ty, uint64_t row, uint t, out float w[32]) {
    if (ty == GLM53_Q8_0) glm53_decode_q8_0(row, t, w);
    else if (ty == GLM53_Q4_K) glm53_decode_q4_k(row, t, w);
#ifdef GLM53_EXT_TYPES
    else if (ty == GLM53_Q4_0) glm53_decode_q4_0(row, t, w);
    else if (ty == GLM53_Q5_K) glm53_decode_q5_k(row, t, w);
    else if (ty == GLM53_Q6_K) glm53_decode_q6_k(row, t, w);
    else if (ty == GLM53_IQ4_NL) glm53_decode_iq4_nl(row, t, w);
    else if (ty == GLM53_IQ2_S) glm53_decode_iq2_s(row, t, w);
#endif
#if defined(GLM53_EXT_TYPES) || defined(GLM53_INKLING_TYPES)
    else if (ty == GLM53_Q5_0) glm53_decode_q5_0(row, t, w);
    else if (ty == GLM53_Q5_1) glm53_decode_q5_1(row, t, w);
#endif
#ifdef GLM53_INKLING_TYPES
    else if (ty == GLM53_MXFP4) glm53_decode_mxfp4(row, t, w);
    else if (ty == GLM53_NVFP4) glm53_decode_nvfp4(row, t, w);
    else if (ty == GLM53_Q1_0) glm53_decode_q1_0(row, t, w);
    else if (ty == GLM53_Q2_0) glm53_decode_q2_0(row, t, w);
    else if (ty == GLM53_IQ2_XS) glm53_decode_iq2_xs(row, t, w);
    else if (ty == GLM53_IQ3_XXS) glm53_decode_iq3_xxs(row, t, w);
    else if (ty == GLM53_IQ3_S) glm53_decode_iq3_s(row, t, w);
    else if (ty == GLM53_IQ1_S) glm53_decode_iq1_s(row, t, w);
    else if (ty == GLM53_IQ1_M) glm53_decode_iq1_m(row, t, w);
    else if (ty == GLM53_IQ4_XS) glm53_decode_iq4_xs(row, t, w);
#endif
    else if (ty == GLM53_Q2_K) glm53_decode_q2_k(row, t, w);
    else if (ty == GLM53_IQ2_XXS) glm53_decode_iq2_xxs(row, t, w);
    else if (ty == GLM53_BF16) glm53_decode_bf16(row, t, w);
    else if (ty == GLM53_F16) glm53_decode_f16(row, t, w);
    else glm53_decode_f32(row, t, w);
}

// The dot of a decoded task with 32 f32 activations at `x` (16-byte aligned).
float glm53_task_dot(in float w[32], uint64_t x) {
    float acc = 0.0;
    [[unroll]] for (uint q = 0u; q < 8u; q++) {
        const vec4 v = F32x4(x + 16u * q).v[0];
        acc += w[4u * q] * v.x + w[4u * q + 1u] * v.y + w[4u * q + 2u] * v.z + w[4u * q + 3u] * v.w;
    }
    return acc;
}

// ---------------------------------------------------------------------------
// Dot products straight from the blocks, for the decode GEMVs of the routed
// experts, which are bound by instructions and loads per weight: the codes
// become exact f16 values through a table, signs are an XOR of the f16 sign
// bits, and a group's scale multiplies its sum once instead of every
// weight. On G17C an f32 fmul widens an f16 source for free but an ffma
// takes two moves for it, so the products are fmuls and the sums separate
// adds (`precise`). The products round in another order than
// glm53_decode + glm53_task_dot; the decoded values are the same.
// ---------------------------------------------------------------------------
// IQ2_XXS f16 grid and sign tables live in `lily_iq_luts()` (see
// GLM53_LUT_IQ2XXS_GRID_H / GLM53_LUT_IQ2XXS_SIGNS_H above).

#ifndef GLM53_NO_IQ2_XXS_DOT
// The block scale of an IQ2_XXS task, 0.125 d (2 s + 1), pinned.
#ifdef LILY_PRECISE_LEGACY
#define GLM53_IQ2_XXS_SCALE(name, d, aux1) \
    precise float name = 0.125 * (d) * float(2u * ((aux1) >> 28u) + 1u)
#else
float glm53_iq2_xxs_scale(float d, uint aux1) {
    precise float k = 0.125 * d * float(2u * (aux1 >> 28u) + 1u);
    return k;
}
#define GLM53_IQ2_XXS_SCALE(name, d, aux1) const float name = glm53_iq2_xxs_scale(d, aux1)
#endif

// IQ2_XXS task t of `row` against the 32 activations xv (as decoded by
// glm53_decode_iq2_xxs, then dotted). Loads index the row as 16-bit words
// (66-byte blocks are 33 words).
float glm53_dot_iq2_xxs(uint64_t row, uint t, in vec4 xv[8]) {
    const uint bw = (t >> 3u) * 33u;
    const uint qw = bw + 1u + 4u * (t & 7u);
    const float d = glm53_h2f(uint(U16(row).v[bw]));
    const uint aux0 = uint(U16(row).v[qw]) | (uint(U16(row).v[qw + 1u]) << 16u);
    const uint aux1 = uint(U16(row).v[qw + 2u]) | (uint(U16(row).v[qw + 3u]) << 16u);
    precise float s = 0.0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        const uint gi = (aux0 >> (8u * l)) & 0xffu;
        const uint si = (aux1 >> (7u * l)) & 127u;
#if defined(GLM53_SIGN_ALU)
        // Signs of values p and p + 4 to bits 15 and 31 of word p: q holds
        // sign k at bits k and 12 + k (the parity bit, sign 7, at 19).
        const uint q = si + (si << 12u) + ((bitCount(si) & 1u) << 19u);
        const uvec4 sg = (uvec4(q) << uvec4(15u, 14u, 13u, 12u)) & 0x80008000u;
#else
        const uvec4 sg = glm53_iq2xxs_signs_h[si];
#endif
        const uvec4 g = glm53_iq2xxs_grid_h[gi] ^ sg;
        const vec4 a = xv[2u * l], b = xv[2u * l + 1u];
        const vec2 p0 = unpackHalf2x16(g.x), p1 = unpackHalf2x16(g.y);
        const vec2 p2 = unpackHalf2x16(g.z), p3 = unpackHalf2x16(g.w);
        precise float e = ((p0.x * a.x + p0.y * b.x) + (p1.x * a.y + p1.y * b.y))
                        + ((p2.x * a.z + p2.y * b.z) + (p3.x * a.w + p3.y * b.w));
        s += e;
    }
    // Scale and product pinned: glm53_dot2_iq2_xxs gives the same.
    GLM53_IQ2_XXS_SCALE(k, d, aux1);
    GLM53_PRECISE_MUL(v, k, s);
    return v;
}

// glm53_dot_iq2_xxs for two activation rows from one decode: each row's sum
// is computed exactly as glm53_dot_iq2_xxs computes it.
vec2 glm53_dot2_iq2_xxs(uint64_t row, uint t, in vec4 xa[8], in vec4 xb[8]) {
    const uint bw = (t >> 3u) * 33u;
    const uint qw = bw + 1u + 4u * (t & 7u);
    const float d = glm53_h2f(uint(U16(row).v[bw]));
    const uint aux0 = uint(U16(row).v[qw]) | (uint(U16(row).v[qw + 1u]) << 16u);
    const uint aux1 = uint(U16(row).v[qw + 2u]) | (uint(U16(row).v[qw + 3u]) << 16u);
    precise float s0 = 0.0, s1 = 0.0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        const uint gi = (aux0 >> (8u * l)) & 0xffu;
        const uint si = (aux1 >> (7u * l)) & 127u;
        const uvec4 g = glm53_iq2xxs_grid_h[gi] ^ glm53_iq2xxs_signs_h[si];
        const vec2 p0 = unpackHalf2x16(g.x), p1 = unpackHalf2x16(g.y);
        const vec2 p2 = unpackHalf2x16(g.z), p3 = unpackHalf2x16(g.w);
        {
            const vec4 a = xa[2u * l], b = xa[2u * l + 1u];
            precise float e = ((p0.x * a.x + p0.y * b.x) + (p1.x * a.y + p1.y * b.y))
                            + ((p2.x * a.z + p2.y * b.z) + (p3.x * a.w + p3.y * b.w));
            s0 += e;
        }
        {
            const vec4 a = xb[2u * l], b = xb[2u * l + 1u];
            precise float e = ((p0.x * a.x + p0.y * b.x) + (p1.x * a.y + p1.y * b.y))
                            + ((p2.x * a.z + p2.y * b.z) + (p3.x * a.w + p3.y * b.w));
            s1 += e;
        }
    }
    GLM53_IQ2_XXS_SCALE(k, d, aux1);
    GLM53_PRECISE_MUL(v0, k, s0);
    GLM53_PRECISE_MUL(v1, k, s1);
    return vec2(v0, v1);
}
#endif
