// Affine Q4 block-32 K/V cache arithmetic (`q4_gs32`):
// Each block of 32 consecutive head dimensions holds:
// - 16 packed code bytes (32 unsigned 4-bit codes in [0..15], dim 2j in low
//   nibble [3:0], dim 2j+1 in high nibble [7:4])
// - 2 F16 parameters packed as one U32 (`scale` in low 16 bits, `min` in high
//   16 bits) = 20 bytes per 32 values (0.625 B/elem, 1.7x smaller than q8,
//   3.2x smaller than bf16).
//
// Include after common.glsl and attention_common.glsl.
#define KV_Q4_GROUP 32u
#define Q4_SCALE_MAX 65504.0
#define Q4_NAN_F16 0x7E00u

// Signed binary16 RNE bits for finite |f| <= Q4_SCALE_MAX, canonicalizing
// -0.0 to +0.0. Avoids the driver's truncating packHalf2x16 and unrounded
// float(float16_t(f)) folding (PORTING.md).
uint q4_f16_rne_bits_signed(float f) {
    uint mag = f16_rne_bits(abs(f));
    if (mag == 0u) return 0u;
    return ((floatBitsToUint(f) >> 16u) & 0x8000u) | mag;
}

// Finite signed binary16 bits widened to FP32.
float q4_f16_bits_value_signed(uint bits) {
    float mag = f16_bits_value(bits & 0x7FFFu);
    return (bits & 0x8000u) != 0u ? -mag : mag;
}

// Quantizes one lane of a 32-lane group (one full subgroup) of BF16 values.
// All 32 lanes of the subgroup must be active. Returns this lane's 4-bit
// unsigned code in [0..15] and the group's packed (scale_f16 | min_f16 << 16).
// If any lane holds Inf or NaN (BF16 exponent 0xFF), stores F16 NaN in both
// scale and min so non-finite values propagate visibly.
void q4_quantize_lane(uint16_t bits, out uint code, out uint sm_packed) {
    uint nonfinite = subgroupOr(uint((uint(bits) & 0x7F80u) == 0x7F80u));
    if (nonfinite != 0u) {
        code = 0u;
        sm_packed = Q4_NAN_F16 | (Q4_NAN_F16 << 16u);
        return;
    }
    float x = bf16_value(bits);
    float lo = subgroupMin(x);
    float hi = subgroupMax(x);
    uint min_bits = q4_f16_rne_bits_signed(clamp(lo, -Q4_SCALE_MAX, Q4_SCALE_MAX));
    float min_h = q4_f16_bits_value_signed(min_bits);
    precise float span = max(hi - min_h, 0.0);
    precise float step = min(span / 15.0, Q4_SCALE_MAX);
    uint scale_bits = f16_rne_bits(step);
    float scale_h = f16_bits_value(scale_bits);
    float inv = scale_h != 0.0 ? 1.0 / scale_h : 0.0;
    precise float q = (x - min_h) * inv;
    code = uint(int(clamp(roundEven(q), 0.0, 15.0)));
    sm_packed = scale_bits | (min_bits << 16u);
}

// Unpacks 4 packed code bytes (8 consecutive dims, dim 2j low nibble,
// dim 2j+1 high nibble) into two float4 vectors of codes in [0..15].
void q4_unpack_u32_codes(uint packed4, out vec4 lo, out vec4 hi) {
    lo = vec4(
        float(packed4 & 0xFu),
        float((packed4 >> 4u) & 0xFu),
        float((packed4 >> 8u) & 0xFu),
        float((packed4 >> 12u) & 0xFu)
    );
    hi = vec4(
        float((packed4 >> 16u) & 0xFu),
        float((packed4 >> 20u) & 0xFu),
        float((packed4 >> 24u) & 0xFu),
        float((packed4 >> 28u) & 0xFu)
    );
}

// Decodes one Q4 code with packed (scale_f16 | min_f16 << 16) to FP32.
float q4_decode_code(uint code, uint sm_packed) {
    if ((sm_packed & 0x7FFFu) > 0x7C00u) {
        return uintBitsToFloat(0x7FC00000u);
    }
    vec2 sm = unpackHalf2x16(sm_packed);
    return fma(float(code), sm.x, sm.y);
}
