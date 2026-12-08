// What every Vulkan kernel shares (src/vulkan.rs, "How the Metal 4 model maps
// to Vulkan"; the porting rules are in src/kernels/vulkan/PORTING.md).
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_bfloat16 : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle : require

// The threadgroup size of the dispatch (Metal's threadsPerThreadgroup).
layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

// Static device address of the context's read-only IQ lookup-table buffer
// (uploaded once in src/vulkan.rs, 16-byte aligned). Passed as specialization
// constants so IQ quant decoders read tables from GPU memory without consuming
// a push-constant slot or lowering global array initializers to Function-scope
// stack copies under `glslc -O`.
layout(constant_id = 3) const uint LILY_IQ_LUTS_LO = 0u;
layout(constant_id = 4) const uint LILY_IQ_LUTS_HI = 0u;
uint64_t lily_iq_luts() {
    return uint64_t(LILY_IQ_LUTS_LO) | (uint64_t(LILY_IQ_LUTS_HI) << 32u);
}

// `precise` and glslang: glslang follows a precise value back through every
// object it depends on, and it takes all buffer_reference accesses
// (`F32(a).v[i]`, `U16(b).v[j]`, ...) for one object. So a precise value
// computed from a buffer load, in any function of the kernel's source (one
// the kernel never calls too), makes everything the kernel stores through
// any buffer reference precise: no fused multiply-adds in the whole kernel.
// A precise value whose operands are its function's parameters (loaded by
// the caller) stays contained. The shared decoders that pinned products of
// values they load themselves keep that form under LILY_PRECISE_LEGACY,
// which every kernel has unless its file defines LILY_PRECISE_ISOLATED
// before including this file; then they pin the same products through
// parameter-only functions. A kernel's results can change when it moves.
#ifndef LILY_PRECISE_ISOLATED
#define LILY_PRECISE_LEGACY
#endif

// Memory by GPU address: `F32(address).v[i]` is element i of the floats at
// `address`. bfloat16_t is Metal's bfloat: float(x) widens it exactly and
// bfloat16_t(f) rounds to nearest even.
layout(buffer_reference, scalar, buffer_reference_align = 1) buffer U8 { uint8_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 1) buffer I8 { int8_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer U16 { uint16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer I16 { int16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer BF16 { bfloat16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer BF16x2 { bf16vec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer BF16x4 { bf16vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer F16 { float16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer U32 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer RO_U32 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer U32x2 { uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer U32x4 { uvec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer RO_U32x4 { uvec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer I32 { int v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer F32x4 { vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer BF16RO { bfloat16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer U32RO { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer U32x2RO { uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer U32x4RO { uvec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer F32RO { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer U64 { uint64_t v[]; };

// Native hardware f32 -> bf16 conversion (OpFConvert, no rounding decoration).
// Borealis lowers it to RNE (a single instruction on AGX3C, fusing with
// add/mul/fma), flushing FP32 subnormals to zero. Use only in Borealis-layout
// cooperative-matrix hot loops where inputs are finite normals; portable
// shaders keep software RNE via bf16() below (RADV lowers untagged OpFConvert
// to truncation).
bfloat16_t bf16_native(float f) { return bfloat16_t(f); }
bf16vec4 bf16_native(vec4 f) { return bf16vec4(f); }

// float to bfloat, rounded to nearest even as Metal's bfloat(f) is. Vulkan
// leaves untagged OpFConvert rounding implementation-defined (RADV truncates,
// and hardware f2bf flushes FP32 subnormals), so portable shaders route
// `bfloat16_t(f)` through this integer RNE helper. A vector is `bf16(v)`.
bfloat16_t bf16(float f) {
    uint u = floatBitsToUint(f);
    uint r = u + 0x7FFFu + ((u >> 16) & 1u);
    // A NaN keeps its high bits: rounding up could carry it into infinity.
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) r = u;
    return uintBitsToBFloat16EXT(uint16_t(r >> 16));
}
bf16vec4 bf16(vec4 f) {
    uvec4 u = floatBitsToUint(f);
    uvec4 r = u + 0x7FFFu + ((u >> 16) & 1u);
    r = mix(r, u, greaterThan(u & 0x7FFFFFFFu, uvec4(0x7F800000u)));
    return uintBitsToBFloat16EXT(u16vec4(r >> 16));
}
bfloat16_t bf16(bfloat16_t f) { return f; }
#define bfloat16_t(f) bf16(f)

// bfloat as its 16 bits, for the `_bits` variants of bfloat kernels, which
// run where the bfloat type is not enabled (a GPU without matrix units: an
// M4's; RADV). bf16_bits rounds as bf16() does and bf16_value widens as
// float(bfloat16_t) does, exactly, so a variant computes bit for bit what
// its bfloat kernel does and reads and writes the same buffers. A kernel
// file defines LILY_BF16_BITS before including this file for its variants;
// BF16_LOAD and BF16_STORE are then the bits' and otherwise the type's.
uint16_t bf16_bits(float f) {
    uint u = floatBitsToUint(f);
    uint r = u + 0x7FFFu + ((u >> 16) & 1u);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) r = u;
    return uint16_t(r >> 16);
}
float bf16_value(uint16_t b) { return uintBitsToFloat(uint(b) << 16); }
#ifdef LILY_BF16_BITS
#define BF16_LOAD(address, i) bf16_value(U16(address).v[i])
#define BF16_STORE(address, i, f) U16(address).v[i] = bf16_bits(f)
#else
#define BF16_LOAD(address, i) float(BF16(address).v[i])
#define BF16_STORE(address, i, f) BF16(address).v[i] = bfloat16_t(f)
#endif

// A dispatch's arguments: `grid` is its thread grid and `args[i]` the address
// Metal binds at [[buffer(i)]]: a buffer at its offset, or a `constant T&`
// param's value. The compiler reads push constants once per dispatch, so
// arg(i) costs a thread nothing; what it points at is a load.
layout(push_constant, scalar) uniform LilyDispatch {
    uvec3 grid;
    // Unused (zero): params always travel by address. Testing a per-param
    // by-value bit here cost every kernel's constant program a few
    // instructions per param and every thread a select per param read; a
    // dependent level of the Q8_0 GEMV ran 5.6% faster without it (M5 Max,
    // 2026-11-15).
    uint by_value;
    uint64_t args[30];
} lily_dispatch;

uint64_t arg(uint index) { return lily_dispatch.args[index]; }
// A `constant uint&`, `constant int&` or `constant float&` param at binding
// `index`: a load from the address the dispatch passes.
uint arg_u32(uint index) { return U32(lily_dispatch.args[index]).v[0]; }
int arg_i32(uint index) { return int(arg_u32(index)); }
float arg_f32(uint index) { return uintBitsToFloat(arg_u32(index)); }
// Read-only variants for kernels whose Rust wrapper always supplies host
// constants (never Arg::Gpu / Param::Gpu): SPIR-V NonWritable lets the
// driver hoist the parameters and derived uniform math into the preamble.
uint arg_u32_ro(uint index) { return U32RO(lily_dispatch.args[index]).v[0]; }
float arg_f32_ro(uint index) { return uintBitsToFloat(arg_u32_ro(index)); }

// Metal's dispatchThreads runs exactly the grid's threads; Vulkan runs whole
// threadgroups. False for a thread past the grid of a Grid::Threads dispatch,
// which must do nothing. (Of a Grid::Threadgroups dispatch every thread is
// inside.)
#define LILY_THREAD_IN_GRID all(lessThan(gl_GlobalInvocationID, lily_dispatch.grid))

// Metal's kernel inputs.
#define thread_position_in_grid gl_GlobalInvocationID
#define threadgroup_position_in_grid gl_WorkGroupID
#define thread_position_in_threadgroup gl_LocalInvocationID
#define thread_index_in_threadgroup gl_LocalInvocationIndex
#define simdgroup_index_in_threadgroup gl_SubgroupID
#define thread_index_in_simdgroup gl_SubgroupInvocationID
#define threads_per_threadgroup gl_WorkGroupSize
