// The hardened NVFP4 K/V cache (`--kv-cache nvfp4h`): what its writers and
// readers share. Include after common.glsl and nvfp4_common.glsl. The format
// and its invariants are described in src/kernels/kv_nvfp4h.rs.
//
// Every kernel here holds one row of D = 256 in one 32-lane subgroup: lane l
// has dims 8 l .. 8 l + 7 as two vec4s, so rotations, the Hadamard transform
// and the block scales are register shuffles and take no threadgroup memory.
#define KVH_D 256u
#define KVH_SINK 16u     // rows 0 .. KVH_SINK - 1 stay bf16
#define KVH_RECENT 256u  // the ring of the newest rows in bf16
#define KVH_FREEZE (KVH_SINK + KVH_RECENT)
#define KVH_PAIRS 32u    // rotary pairs (rot = 64)

// The side store, one per cache: a header of 16 words, the F32 key mean
// [KVH, D], and the bf16 rows [KVH, KVH_SINK + KVH_RECENT, D].
#define KVH_RAW_START 0u  // rows KVH_SINK .. raw_start - 1 are read quantized
#define KVH_ROT 1u        // rotary dims of the mean, 0 for a V cache
#define KVH_THETA 2u
#define KVH_HEADS 3u
#define KVH_HEADER_BYTES 64u

uint64_t kvh_mean(uint64_t side, uint head) {
    return side + KVH_HEADER_BYTES + 4u * uint64_t(head) * KVH_D;
}
uint64_t kvh_raw(uint64_t side, uint heads, uint head) {
    return side + KVH_HEADER_BYTES + 4u * uint64_t(heads) * KVH_D +
        2u * uint64_t(head) * KVH_FREEZE * KVH_D;
}
// The row of a head's bf16 store that holds token t.
uint kvh_slot(uint t) {
    return t < KVH_SINK ? t : KVH_SINK + (t & (KVH_RECENT - 1u));
}
bool kvh_is_raw(uint t, uint raw_start) {
    return t < KVH_SINK || t >= raw_start;
}

vec4 kvh_bf4(uvec2 u) {
    return uintBitsToFloat(uvec4(u.x << 16, u.x & 0xFFFF0000u, u.y << 16, u.y & 0xFFFF0000u));
}
uvec2 kvh_bf4_bits(vec4 f) {
    return uvec2(uint(bf16_bits(f.x)) | (uint(bf16_bits(f.y)) << 16),
                 uint(bf16_bits(f.z)) | (uint(bf16_bits(f.w)) << 16));
}

// The orthonormal 256-point Walsh-Hadamard transform, its own inverse.
void kvh_fwht(inout vec4 a, inout vec4 b) {
    vec4 s = a + b, d = a - b;
    s = vec4(s.xy + s.zw, s.xy - s.zw);
    d = vec4(d.xy + d.zw, d.xy - d.zw);
    a = vec4(s.x + s.y, s.x - s.y, s.z + s.w, s.z - s.w);
    b = vec4(d.x + d.y, d.x - d.y, d.z + d.w, d.z - d.w);
    [[unroll]] for (uint mask = 1u; mask < 32u; mask <<= 1u) {
        vec4 pa = subgroupShuffleXor(a, mask), pb = subgroupShuffleXor(b, mask);
        bool low = (gl_SubgroupInvocationID & mask) == 0u;
        a = low ? a + pa : pa - a;
        b = low ? b + pb : pb - b;
    }
    a *= 0.0625;
    b *= 0.0625;
}

// The rotary frequencies of a lane's eight dims, for kvh_rotate.
void kvh_freqs(float theta, out vec4 fa, out vec4 fb) {
    vec4 j = float((gl_SubgroupInvocationID & 3u) * 8u) + vec4(0.0, 1.0, 2.0, 3.0);
    fa = pow(vec4(theta), -2.0 * j / float(2u * KVH_PAIRS));
    fb = pow(vec4(theta), -2.0 * (j + 4.0) / float(2u * KVH_PAIRS));
}

// NeoX RoPE of a row at `position` (sign 1), or its inverse (sign -1): pair
// j is dims (j, 32 + j), held by lanes four apart. Dims from 64 on pass.
void kvh_rotate(float position, float sign, vec4 fa, vec4 fb, inout vec4 a, inout vec4 b) {
    vec4 pa = subgroupShuffleXor(a, 4u), pb = subgroupShuffleXor(b, 4u);
    uint lane = gl_SubgroupInvocationID;
    if (lane < 8u) {
        float s = lane < 4u ? -sign : sign;
        a = a * cos(position * fa) + pa * (s * sin(position * fa));
        b = b * cos(position * fb) + pb * (s * sin(position * fb));
    }
}

// Quantizes a lane's eight values: its four code bytes, and the scale byte
// of its 16-value block (two adjacent lanes). The values round to bf16
// first, so the codes are those of nvfp4_quantize_lane over a bf16 row.
void kvh_quantize(vec4 a, vec4 b, out uint codes, out uint scale_byte) {
    uvec2 wa = kvh_bf4_bits(a), wb = kvh_bf4_bits(b);
    a = kvh_bf4(wa);
    b = kvh_bf4(wb);
    vec4 m = max(abs(a), abs(b));
    float amax = max(max(m.x, m.y), max(m.z, m.w));
    amax = max(amax, subgroupShuffleXor(amax, 1u));
    uvec4 w = uvec4(wa, wb);
    uvec4 lo = uvec4(equal(w & 0x7F80u, uvec4(0x7F80u)));
    uvec4 hi = uvec4(equal(w & 0x7F800000u, uvec4(0x7F800000u)));
    uvec4 bad = lo | hi;
    uint nonfinite = bad.x | bad.y | bad.z | bad.w;
    nonfinite |= subgroupShuffleXor(nonfinite, 1u);
    float scale = nvfp4_scale(amax);
    codes = 0u;
    [[unroll]] for (uint i = 0u; i < 4u; ++i) {
        codes |= nvfp4_code(uint16_t(w[i] & 0xFFFFu), scale) << (8u * i);
        codes |= nvfp4_code(uint16_t(w[i] >> 16), scale) << (8u * i + 4u);
    }
    scale_byte = nonfinite != 0u ? NVFP4_NAN_SCALE : nvfp4_scale_byte(scale);
}

// Centers, transforms and quantizes one row into the cache.
void kvh_store(uint64_t values, uint64_t scales, uint64_t row, vec4 a, vec4 b) {
    uint codes, scale_byte;
    kvh_fwht(a, b);
    kvh_quantize(a, b, codes, scale_byte);
    uint lane = gl_SubgroupInvocationID;
    U32(values + row * (KVH_D / 2u)).v[lane] = codes;
    if ((lane & 1u) == 0u) {
        U8(scales + row * (KVH_D / KV_NVFP4_GROUP)).v[lane >> 1u] = uint8_t(scale_byte);
    }
}

// What the centering took from a key's product with a query, per lane: the
// sum over the lanes of kvh_center(...) is dot(q, R_t(mean)). Lane l has
// rotary pair l, one angle a key, and the constant part of its own dims.
struct KvhQuery {
    float a;
    float b;
    float c;
};
KvhQuery kvh_query(uint64_t q_row, uint64_t mean, bool centered, vec4 qa, vec4 qb) {
    uint lane = gl_SubgroupInvocationID;
    KvhQuery r = KvhQuery(0.0, 0.0, 0.0);
    if (centered) {
        U16 q = U16(q_row);
        F32 mu = F32(mean);
        float ql = bf16_value(q.v[lane]), qh = bf16_value(q.v[KVH_PAIRS + lane]);
        float ml = mu.v[lane], mh = mu.v[KVH_PAIRS + lane];
        r.a = ql * ml + qh * mh;
        r.b = qh * ml - ql * mh;
        if (lane >= 8u) {
            r.c = dot(qa, F32x4(mean).v[2u * lane]) + dot(qb, F32x4(mean).v[2u * lane + 1u]);
        }
    }
    return r;
}
float kvh_pair_freq(float theta) {
    return pow(theta, -2.0 * float(gl_SubgroupInvocationID) / float(2u * KVH_PAIRS));
}
float kvh_center(KvhQuery r, float c, float s) {
    return fma(r.a, c, fma(r.b, s, r.c));
}
