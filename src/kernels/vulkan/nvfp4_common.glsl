// NVFP4 block-16 K/V cache arithmetic matching Qwen4's native QAT KV format
// (and Splash's runtime/metal/kernels/common/kv_nvfp4.h / vLLM _store_qat_row).
// Include after common.glsl.
//
// Each block of 16 consecutive head dimensions holds:
// - 8 packed code bytes (16 E2M1 codes, dim 2j in low nibble, 2j+1 in high nibble)
// - 1 E4M3 scale byte (`clamp(amax / 6, 2^-9, 448)` RNE, or 0x7F NaN marker if
//   any input in the block has BF16 exponent bits 0x7F80).
#define KV_NVFP4_GROUP 16u
#define NVFP4_NAN_SCALE 0x7Fu

float nvfp4_scale(float amax) {
    float y = clamp(amax * (1.0 / 6.0), 0.001953125, 448.0); // [2^-9, 448]
    uint exponent = max(floatBitsToUint(y) >> 23u, 121u) - 3u;
    float quantum = uintBitsToFloat(exponent << 23u);
    float inverse = uintBitsToFloat((254u - exponent) << 23u);
    return roundEven(y * inverse) * quantum;
}

// Integer conversion from a rounded E4M3 scale float in [2^-9, 448] to its
// unsigned E4M3 byte (avoids float16_t rounding quirks noted in PORTING.md).
uint nvfp4_scale_byte(float scale) {
    uint u = floatBitsToUint(scale);
    if (u < (121u << 23u)) {
        return uint(roundEven(scale * 512.0));
    }
    uint e = (u >> 23u) - 120u;
    uint m = (u >> 20u) & 7u;
    return (e << 3u) | m;
}

// 4-bit E2M1 code of a BF16 input at `scale`, round-to-nearest-even at the
// midpoints {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0}.
uint nvfp4_code(uint16_t bits, float scale) {
    float mag = abs(bf16_value(bits));
    uint code = 0u;
    code += uint(mag >  0.25 * scale);
    code += uint(mag >= 0.75 * scale);
    code += uint(mag >  1.25 * scale);
    code += uint(mag >= 1.75 * scale);
    code += uint(mag >  2.50 * scale);
    code += uint(mag >= 3.50 * scale);
    code += uint(mag >  5.00 * scale);
    return (code != 0u && (uint(bits) & 0x8000u) != 0u) ? (code | 8u) : code;
}

// Quantizes one lane of a 16-lane block (two halves of a 32-lane subgroup).
// All 16 lanes of the block must participate.
void nvfp4_quantize_lane(uint16_t bits, out uint code, out uint scale_byte) {
    float amax = abs(bf16_value(bits));
    uint nonfinite = ((uint(bits) & 0x7F80u) == 0x7F80u) ? 1u : 0u;
    for (uint mask = 8u; mask > 0u; mask >>= 1u) {
        amax = max(amax, subgroupShuffleXor(amax, mask));
        nonfinite |= subgroupShuffleXor(nonfinite, mask);
    }
    float scale = nvfp4_scale(amax);
    code = nvfp4_code(bits, scale);
    scale_byte = (nonfinite != 0u) ? NVFP4_NAN_SCALE : nvfp4_scale_byte(scale);
}

// Decodes an unsigned E4M3 scale byte to FP32; 0x7F maps to quiet NaN.
float nvfp4_e4m3_to_f32(uint byte) {
    uint b = byte & 0x7Fu;
    if (b == NVFP4_NAN_SCALE) return uintBitsToFloat(0x7FC00000u);
    uint e = b >> 3u;
    uint m = b & 7u;
    if (e == 0u) return float(m) * 0.001953125; // 2^-9
    return uintBitsToFloat(((e + 120u) << 23u) | (m << 20u));
}

// Branchless exact E2M1 code * scale.
float nvfp4_decode_code(uint c, float scale) {
    uint m = c & 7u;
    uint bits = (m == 0u) ? 0u
        : (m == 1u) ? 0x3F000000u
        : ((((m >> 1u) + 126u) << 23u) | ((m & 1u) << 22u));
    bits |= (c & 8u) << 28u;
    return uintBitsToFloat(bits) * scale;
}

// Decodes 4 packed bytes (8 consecutive dims, low nibble first) at `scale_byte`.
void nvfp4_decode_u32_vec(uint packed4, uint scale_byte, out vec4 lo, out vec4 hi) {
    if ((scale_byte & 0x7Fu) == NVFP4_NAN_SCALE) {
        float nanv = uintBitsToFloat(0x7FC00000u);
        lo = vec4(nanv);
        hi = vec4(nanv);
        return;
    }
    float scale = nvfp4_e4m3_to_f32(scale_byte);
    lo = vec4(
        nvfp4_decode_code(packed4 & 0xFu, scale),
        nvfp4_decode_code((packed4 >> 4u) & 0xFu, scale),
        nvfp4_decode_code((packed4 >> 8u) & 0xFu, scale),
        nvfp4_decode_code((packed4 >> 12u) & 0xFu, scale)
    );
    hi = vec4(
        nvfp4_decode_code((packed4 >> 16u) & 0xFu, scale),
        nvfp4_decode_code((packed4 >> 20u) & 0xFu, scale),
        nvfp4_decode_code((packed4 >> 24u) & 0xFu, scale),
        nvfp4_decode_code((packed4 >> 28u) & 0xFu, scale)
    );
}
