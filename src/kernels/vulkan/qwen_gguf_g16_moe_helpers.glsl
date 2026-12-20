// Shared IQ4_XS / Q4_K / Q5_K / Q8_0_i8 MoE dot helpers for
// qwen_gguf_g16_moe_iq.comp and qwen_gguf_g16_moe_q8.comp.

#ifdef QG16_HELPER_IQ4_XS
shared uint qg16_iq4_lut[256];
float qg16_iq4_val(uint c) {
    const uint lo = c < 4u ? 0xBFAD9881u : 0xF6EADDCFu;
    const uint hi = c < 12u ? 0x26190D01u : 0x71594535u;
    return float(bitfieldExtract(int(c < 8u ? lo : hi), int(8u * (c & 3u)), 8));
}
void qg16_init_iq4_lut() {
    const uint li = gl_LocalInvocationIndex;
    qg16_iq4_lut[li] = packHalf2x16(vec2(qg16_iq4_val(li & 15u), qg16_iq4_val(li >> 4u)));
    barrier();
}
void qg16_init_iq4_lut128() {
    const uint li = gl_LocalInvocationIndex;
    qg16_iq4_lut[li] = packHalf2x16(vec2(qg16_iq4_val(li & 15u), qg16_iq4_val(li >> 4u)));
    const uint li1 = li + 128u;
    qg16_iq4_lut[li1] = packHalf2x16(vec2(qg16_iq4_val(li1 & 15u), qg16_iq4_val(li1 >> 4u)));
    barrier();
}
float qg16_dot_iq4_xs_one(uint64_t row, uint t, uint64_t x_base) {
    const uint64_t b = row + uint64_t(t >> 3u) * 136u;
    const uint ib = t & 7u;
    const uvec2 hdr = U32x2(b).v[0];
    const float d = glm53_h2f(hdr.x & 0xffffu);
    const uint sh = hdr.x >> 16u;
    const uint ls = ((hdr.y >> (4u * ib)) & 0xfu) | (((sh >> (2u * ib)) & 3u) << 4u);
    const float dl = qg16_pmul(d, float(int(ls) - 32));
    const uvec4 qv = U32x4(b + 8u + 16u * ib).v[0];
    const uint64_t xb = x_base + uint64_t(t) * 64u;
    float s = 0.0;
    [[unroll]] for (uint g = 0u; g < 4u; g++) {
        const uint word = qv[g];
        const vec2 a0 = unpackHalf2x16(qg16_iq4_lut[word & 255u]);
        const vec2 a1 = unpackHalf2x16(qg16_iq4_lut[(word >> 8u) & 255u]);
        const vec2 a2 = unpackHalf2x16(qg16_iq4_lut[(word >> 16u) & 255u]);
        const vec2 a3 = unpackHalf2x16(qg16_iq4_lut[word >> 24u]);
        const vec4 w0 = qg16_pmul4(vec4(dl), vec4(a0.x, a1.x, a2.x, a3.x));
        const vec4 w1 = qg16_pmul4(vec4(dl), vec4(a0.y, a1.y, a2.y, a3.y));
        const vec4 x0 = qg16_bf16_vec4(U32x2(xb + 8u * g).v[0]);
        const vec4 x1 = qg16_bf16_vec4(U32x2(xb + 32u + 8u * g).v[0]);
        s = qg16_padd(s, qg16_sum4(qg16_pfma4(w1, x1, qg16_pmul4(w0, x0))));
    }
    return s;
}
void qg16_dot_iq4_xs_multi(
    uint64_t row, uint t, uint cnt,
    uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3,
    inout vec4 acc
) {
    const uint64_t b = row + uint64_t(t >> 3u) * 136u;
    const uint ib = t & 7u;
    const uvec2 hdr = U32x2(b).v[0];
    const float d = glm53_h2f(hdr.x & 0xffffu);
    const uint sh = hdr.x >> 16u;
    const uint ls = ((hdr.y >> (4u * ib)) & 0xfu) | (((sh >> (2u * ib)) & 3u) << 4u);
    const float dl = qg16_pmul(d, float(int(ls) - 32));
    const uvec4 qv = U32x4(b + 8u + 16u * ib).v[0];
    const uint64_t t_off = uint64_t(t) * 64u;
    vec4 s = vec4(0.0);
    [[unroll]] for (uint g = 0u; g < 4u; g++) {
        const uint word = qv[g];
        const vec2 a0 = unpackHalf2x16(qg16_iq4_lut[word & 255u]);
        const vec2 a1 = unpackHalf2x16(qg16_iq4_lut[(word >> 8u) & 255u]);
        const vec2 a2 = unpackHalf2x16(qg16_iq4_lut[(word >> 16u) & 255u]);
        const vec2 a3 = unpackHalf2x16(qg16_iq4_lut[word >> 24u]);
        const vec4 w0 = qg16_pmul4(vec4(dl), vec4(a0.x, a1.x, a2.x, a3.x));
        const vec4 w1 = qg16_pmul4(vec4(dl), vec4(a0.y, a1.y, a2.y, a3.y));
        const uint64_t g_lo = t_off + 8u * g;
        const uint64_t g_hi = t_off + 32u + 8u * g;
        s.x = qg16_padd(s.x, qg16_sum4(qg16_pfma4(w1, qg16_bf16_vec4(U32x2(x0 + g_hi).v[0]), qg16_pmul4(w0, qg16_bf16_vec4(U32x2(x0 + g_lo).v[0])))));
        s.y = qg16_padd(s.y, qg16_sum4(qg16_pfma4(w1, qg16_bf16_vec4(U32x2(x1 + g_hi).v[0]), qg16_pmul4(w0, qg16_bf16_vec4(U32x2(x1 + g_lo).v[0])))));
        if (cnt > 2u) {
            s.z = qg16_padd(s.z, qg16_sum4(qg16_pfma4(w1, qg16_bf16_vec4(U32x2(x2 + g_hi).v[0]), qg16_pmul4(w0, qg16_bf16_vec4(U32x2(x2 + g_lo).v[0])))));
        }
        if (cnt > 3u) {
            s.w = qg16_padd(s.w, qg16_sum4(qg16_pfma4(w1, qg16_bf16_vec4(U32x2(x3 + g_hi).v[0]), qg16_pmul4(w0, qg16_bf16_vec4(U32x2(x3 + g_lo).v[0])))));
        }
    }
    acc.x = qg16_padd(acc.x, s.x);
    acc.y = qg16_padd(acc.y, s.y);
    if (cnt > 2u) acc.z = qg16_padd(acc.z, s.z);
    if (cnt > 3u) acc.w = qg16_padd(acc.w, s.w);
}
#endif

#ifdef QG16_HELPER_Q4_K
float qg16_dot_q4k_one(uint64_t b, uint pg, uint h, uint64_t xi) {
    const uvec4 hd = U32x4(b).v[0];
    const uvec4 qs = U32x4(b + 16u + 32u * pg + 16u * h).v[0];
    const uint ssh = 16u * (pg & 1u);
    const bool hi_sc = pg >= 2u;
    const uint a = hd.y >> ssh, bb = hd.z >> ssh, cc = hd.w >> ssh;
    const uint scales = hi_sc ? (cc & 0x0f0fu) | ((a >> 2u) & 0x3030u) : a & 0x3f3fu;
    const uint mins = hi_sc ? ((cc >> 4u) & 0x0f0fu) | ((bb >> 2u) & 0x3030u) : bb & 0x3f3fu;
    const float d = glm53_h2f(hd.x & 0xffffu), dm = glm53_h2f(hd.x >> 16u);
    const float d_sc0 = qg16_pmul(d, float(scales & 63u)), dm_mn0 = -qg16_pmul(dm, float(mins & 63u));
    const float d_sc1 = qg16_pmul(d, float(scales >> 8u)), dm_mn1 = -qg16_pmul(dm, float(mins >> 8u));
    float acc_v = 0.0;
    [[unroll]] for (uint k = 0u; k < 4u; k++) {
        const uint w = qs[k];
        const uint w8 = w >> 8u;
        const f16vec2 l02 = uint16BitsToFloat16(unpack16(0x64006400u | (w & 0x000f000fu))) - f16vec2(1024.0);
        const f16vec2 l13 = uint16BitsToFloat16(unpack16(0x64006400u | (w8 & 0x000f000fu))) - f16vec2(1024.0);
        const f16vec2 h02 = uint16BitsToFloat16(unpack16(0x54005400u | (w & 0x00f000f0u))) - f16vec2(64.0);
        const f16vec2 h13 = uint16BitsToFloat16(unpack16(0x54005400u | (w8 & 0x00f000f0u))) - f16vec2(64.0);
        const vec4 wl = qg16_pfma4(vec4(d_sc0), vec4(float(l02.x), float(l13.x), float(l02.y), float(l13.y)), vec4(dm_mn0));
        const vec4 wh = qg16_pfma4(vec4(d_sc1), vec4(float(h02.x), float(h13.x), float(h02.y), float(h13.y)), vec4(dm_mn1));
        acc_v = qg16_padd(acc_v, qg16_sum4(qg16_pfma4(wh, qg16_bf16_vec4(U32x2(xi).v[8u + k]), qg16_pmul4(wl, qg16_bf16_vec4(U32x2(xi).v[k])))));
    }
    return acc_v;
}
void qg16_dot_q4k_multi(
    uint64_t b, uint pg, uint h, uint cnt,
    uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3,
    inout vec4 acc
) {
    const uvec4 hd = U32x4(b).v[0];
    const uvec4 qs = U32x4(b + 16u + 32u * pg + 16u * h).v[0];
    const uint ssh = 16u * (pg & 1u);
    const bool hi_sc = pg >= 2u;
    const uint a = hd.y >> ssh, bb = hd.z >> ssh, cc = hd.w >> ssh;
    const uint scales = hi_sc ? (cc & 0x0f0fu) | ((a >> 2u) & 0x3030u) : a & 0x3f3fu;
    const uint mins = hi_sc ? ((cc >> 4u) & 0x0f0fu) | ((bb >> 2u) & 0x3030u) : bb & 0x3f3fu;
    const float d = glm53_h2f(hd.x & 0xffffu), dm = glm53_h2f(hd.x >> 16u);
    const float d_sc0 = qg16_pmul(d, float(scales & 63u)), dm_mn0 = -qg16_pmul(dm, float(mins & 63u));
    const float d_sc1 = qg16_pmul(d, float(scales >> 8u)), dm_mn1 = -qg16_pmul(dm, float(mins >> 8u));
    vec4 s = vec4(0.0);
    [[unroll]] for (uint k = 0u; k < 4u; k++) {
        const uint w = qs[k];
        const uint w8 = w >> 8u;
        const f16vec2 l02 = uint16BitsToFloat16(unpack16(0x64006400u | (w & 0x000f000fu))) - f16vec2(1024.0);
        const f16vec2 l13 = uint16BitsToFloat16(unpack16(0x64006400u | (w8 & 0x000f000fu))) - f16vec2(1024.0);
        const f16vec2 h02 = uint16BitsToFloat16(unpack16(0x54005400u | (w & 0x00f000f0u))) - f16vec2(64.0);
        const f16vec2 h13 = uint16BitsToFloat16(unpack16(0x54005400u | (w8 & 0x00f000f0u))) - f16vec2(64.0);
        const vec4 wl = qg16_pfma4(vec4(d_sc0), vec4(float(l02.x), float(l13.x), float(l02.y), float(l13.y)), vec4(dm_mn0));
        const vec4 wh = qg16_pfma4(vec4(d_sc1), vec4(float(h02.x), float(h13.x), float(h02.y), float(h13.y)), vec4(dm_mn1));
        s.x = qg16_padd(s.x, qg16_sum4(qg16_pfma4(wh, qg16_bf16_vec4(U32x2(x0).v[8u + k]), qg16_pmul4(wl, qg16_bf16_vec4(U32x2(x0).v[k])))));
        s.y = qg16_padd(s.y, qg16_sum4(qg16_pfma4(wh, qg16_bf16_vec4(U32x2(x1).v[8u + k]), qg16_pmul4(wl, qg16_bf16_vec4(U32x2(x1).v[k])))));
        if (cnt > 2u) {
            s.z = qg16_padd(s.z, qg16_sum4(qg16_pfma4(wh, qg16_bf16_vec4(U32x2(x2).v[8u + k]), qg16_pmul4(wl, qg16_bf16_vec4(U32x2(x2).v[k])))));
        }
        if (cnt > 3u) {
            s.w = qg16_padd(s.w, qg16_sum4(qg16_pfma4(wh, qg16_bf16_vec4(U32x2(x3).v[8u + k]), qg16_pmul4(wl, qg16_bf16_vec4(U32x2(x3).v[k])))));
        }
    }
    acc.x = qg16_padd(acc.x, s.x);
    acc.y = qg16_padd(acc.y, s.y);
    if (cnt > 2u) acc.z = qg16_padd(acc.z, s.z);
    if (cnt > 3u) acc.w = qg16_padd(acc.w, s.w);
}
#endif

#ifdef QG16_HELPER_Q5_K
float qg16_dot_q5k_one(uint64_t b, uint pg, uint h, uint64_t xi) {
    const uvec4 hd = U32x4(b).v[0];
    const uvec4 hb = U32x4(b + 16u + 16u * h).v[0] >> (2u * pg);
    const uvec4 qs = U32x4(b + 48u + 32u * pg + 16u * h).v[0];
    const uint ssh = 16u * (pg & 1u);
    const bool hi_sc = pg >= 2u;
    const uint a = hd.y >> ssh, bb = hd.z >> ssh, cc = hd.w >> ssh;
    const uint scales = hi_sc ? (cc & 0x0f0fu) | ((a >> 2u) & 0x3030u) : a & 0x3f3fu;
    const uint mins = hi_sc ? ((cc >> 4u) & 0x0f0fu) | ((bb >> 2u) & 0x3030u) : bb & 0x3f3fu;
    const float d = glm53_h2f(hd.x & 0xffffu), dm = glm53_h2f(hd.x >> 16u);
    const float d_sc0 = qg16_pmul(d, float(scales & 63u)), dm_mn0 = -qg16_pmul(dm, float(mins & 63u));
    const float d_sc1 = qg16_pmul(d, float(scales >> 8u)), dm_mn1 = -qg16_pmul(dm, float(mins >> 8u));
    float acc_v = 0.0;
    [[unroll]] for (uint k = 0u; k < 4u; k++) {
        const uint qk = qs[k], hbk = hb[k];
        const uint lw = (qk & 0x0f0f0f0fu) | ((hbk << 4u) & 0x10101010u);
        const uint hw = ((qk >> 4u) & 0x0f0f0f0fu) | ((hbk << 3u) & 0x10101010u);
        const f16vec2 l02 = uint16BitsToFloat16(unpack16(0x64006400u | (lw & 0x001f001fu))) - f16vec2(1024.0);
        const f16vec2 l13 = uint16BitsToFloat16(unpack16(0x64006400u | ((lw >> 8u) & 0x001f001fu))) - f16vec2(1024.0);
        const f16vec2 h02 = uint16BitsToFloat16(unpack16(0x64006400u | (hw & 0x001f001fu))) - f16vec2(1024.0);
        const f16vec2 h13 = uint16BitsToFloat16(unpack16(0x64006400u | ((hw >> 8u) & 0x001f001fu))) - f16vec2(1024.0);
        const vec4 wl = qg16_pfma4(vec4(d_sc0), vec4(float(l02.x), float(l13.x), float(l02.y), float(l13.y)), vec4(dm_mn0));
        const vec4 wh = qg16_pfma4(vec4(d_sc1), vec4(float(h02.x), float(h13.x), float(h02.y), float(h13.y)), vec4(dm_mn1));
        acc_v = qg16_padd(acc_v, qg16_sum4(qg16_pfma4(wh, qg16_bf16_vec4(U32x2(xi).v[8u + k]), qg16_pmul4(wl, qg16_bf16_vec4(U32x2(xi).v[k])))));
    }
    return acc_v;
}
void qg16_dot_q5k_multi(
    uint64_t b, uint pg, uint h, uint cnt,
    uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3,
    inout vec4 acc
) {
    const uvec4 hd = U32x4(b).v[0];
    const uvec4 hb = U32x4(b + 16u + 16u * h).v[0] >> (2u * pg);
    const uvec4 qs = U32x4(b + 48u + 32u * pg + 16u * h).v[0];
    const uint ssh = 16u * (pg & 1u);
    const bool hi_sc = pg >= 2u;
    const uint a = hd.y >> ssh, bb = hd.z >> ssh, cc = hd.w >> ssh;
    const uint scales = hi_sc ? (cc & 0x0f0fu) | ((a >> 2u) & 0x3030u) : a & 0x3f3fu;
    const uint mins = hi_sc ? ((cc >> 4u) & 0x0f0fu) | ((bb >> 2u) & 0x3030u) : bb & 0x3f3fu;
    const float d = glm53_h2f(hd.x & 0xffffu), dm = glm53_h2f(hd.x >> 16u);
    const float d_sc0 = qg16_pmul(d, float(scales & 63u)), dm_mn0 = -qg16_pmul(dm, float(mins & 63u));
    const float d_sc1 = qg16_pmul(d, float(scales >> 8u)), dm_mn1 = -qg16_pmul(dm, float(mins >> 8u));
    vec4 s = vec4(0.0);
    [[unroll]] for (uint k = 0u; k < 4u; k++) {
        const uint qk = qs[k], hbk = hb[k];
        const uint lw = (qk & 0x0f0f0f0fu) | ((hbk << 4u) & 0x10101010u);
        const uint hw = ((qk >> 4u) & 0x0f0f0f0fu) | ((hbk << 3u) & 0x10101010u);
        const f16vec2 l02 = uint16BitsToFloat16(unpack16(0x64006400u | (lw & 0x001f001fu))) - f16vec2(1024.0);
        const f16vec2 l13 = uint16BitsToFloat16(unpack16(0x64006400u | ((lw >> 8u) & 0x001f001fu))) - f16vec2(1024.0);
        const f16vec2 h02 = uint16BitsToFloat16(unpack16(0x64006400u | (hw & 0x001f001fu))) - f16vec2(1024.0);
        const f16vec2 h13 = uint16BitsToFloat16(unpack16(0x64006400u | ((hw >> 8u) & 0x001f001fu))) - f16vec2(1024.0);
        const vec4 wl = qg16_pfma4(vec4(d_sc0), vec4(float(l02.x), float(l13.x), float(l02.y), float(l13.y)), vec4(dm_mn0));
        const vec4 wh = qg16_pfma4(vec4(d_sc1), vec4(float(h02.x), float(h13.x), float(h02.y), float(h13.y)), vec4(dm_mn1));
        s.x = qg16_padd(s.x, qg16_sum4(qg16_pfma4(wh, qg16_bf16_vec4(U32x2(x0).v[8u + k]), qg16_pmul4(wl, qg16_bf16_vec4(U32x2(x0).v[k])))));
        s.y = qg16_padd(s.y, qg16_sum4(qg16_pfma4(wh, qg16_bf16_vec4(U32x2(x1).v[8u + k]), qg16_pmul4(wl, qg16_bf16_vec4(U32x2(x1).v[k])))));
        if (cnt > 2u) {
            s.z = qg16_padd(s.z, qg16_sum4(qg16_pfma4(wh, qg16_bf16_vec4(U32x2(x2).v[8u + k]), qg16_pmul4(wl, qg16_bf16_vec4(U32x2(x2).v[k])))));
        }
        if (cnt > 3u) {
            s.w = qg16_padd(s.w, qg16_sum4(qg16_pfma4(wh, qg16_bf16_vec4(U32x2(x3).v[8u + k]), qg16_pmul4(wl, qg16_bf16_vec4(U32x2(x3).v[k])))));
        }
    }
    acc.x = qg16_padd(acc.x, s.x);
    acc.y = qg16_padd(acc.y, s.y);
    if (cnt > 2u) acc.z = qg16_padd(acc.z, s.z);
    if (cnt > 3u) acc.w = qg16_padd(acc.w, s.w);
}
#endif

#ifdef QG16_HELPER_Q8_0_I8
void qg16_dot_q8_i8_one(uint64_t row, uint t, uint64_t x_row, inout float acc) {
    const uint64_t blk = row + uint64_t(t) * 34u;
    const uint64_t xt = x_row + uint64_t(t) * 64u;
    const float d = glm53_h2f(uint(U16(blk).v[0]));
    vec4 s = vec4(0.0);
    [[unroll]] for (uint k = 0u; k < 4u; k++) {
        const uvec4 xv = U32x4(xt + 16u * k).v[0];
        const u16vec4 p = QgU16x4(blk + 2u).v[k];
        const vec4 wl = vec4(unpack8(int(pack32(p.xy))));
        const vec4 wh = vec4(unpack8(int(pack32(p.zw))));
        s = qg16_pfma4(wl, qg16_bf16_vec4(xv.xy), s);
        s = qg16_pfma4(wh, qg16_bf16_vec4(xv.zw), s);
    }
    acc = qg16_pfma(d, qg16_sum4(s), acc);
}
void qg16_dot_q8_i8_multi(
    uint64_t row, uint t, uint cnt,
    uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3,
    inout vec4 acc
) {
    const uint64_t blk = row + uint64_t(t) * 34u;
    const uint64_t off = uint64_t(t) * 64u;
    const float d = glm53_h2f(uint(U16(blk).v[0]));
    vec4 s0 = vec4(0.0), s1 = vec4(0.0), s2 = vec4(0.0), s3 = vec4(0.0);
    [[unroll]] for (uint k = 0u; k < 4u; k++) {
        const u16vec4 p = QgU16x4(blk + 2u).v[k];
        const vec4 wl = vec4(unpack8(int(pack32(p.xy))));
        const vec4 wh = vec4(unpack8(int(pack32(p.zw))));
        const uint64_t k_off = off + 16u * k;
        {
            const uvec4 xv = U32x4(x0 + k_off).v[0];
            s0 = qg16_pfma4(wl, qg16_bf16_vec4(xv.xy), s0);
            s0 = qg16_pfma4(wh, qg16_bf16_vec4(xv.zw), s0);
        }
        {
            const uvec4 xv = U32x4(x1 + k_off).v[0];
            s1 = qg16_pfma4(wl, qg16_bf16_vec4(xv.xy), s1);
            s1 = qg16_pfma4(wh, qg16_bf16_vec4(xv.zw), s1);
        }
        if (cnt > 2u) {
            const uvec4 xv = U32x4(x2 + k_off).v[0];
            s2 = qg16_pfma4(wl, qg16_bf16_vec4(xv.xy), s2);
            s2 = qg16_pfma4(wh, qg16_bf16_vec4(xv.zw), s2);
        }
        if (cnt > 3u) {
            const uvec4 xv = U32x4(x3 + k_off).v[0];
            s3 = qg16_pfma4(wl, qg16_bf16_vec4(xv.xy), s3);
            s3 = qg16_pfma4(wh, qg16_bf16_vec4(xv.zw), s3);
        }
    }
    acc.x = qg16_pfma(d, qg16_sum4(s0), acc.x);
    acc.y = qg16_pfma(d, qg16_sum4(s1), acc.y);
    if (cnt > 2u) acc.z = qg16_pfma(d, qg16_sum4(s2), acc.z);
    if (cnt > 3u) acc.w = qg16_pfma(d, qg16_sum4(s3), acc.w);
}
#endif
