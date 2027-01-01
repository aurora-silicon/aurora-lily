/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LILY_ANE_H
#define LILY_ANE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LILY_ANE_FFI_ABI_VERSION 1u

#define LILY_ANE_CHIP_H13 13u
#define LILY_ANE_CHIP_H14 14u
#define LILY_ANE_CHIP_H15 15u
#define LILY_ANE_CHIP_H16 16u
#define LILY_ANE_CHIP_H17 17u

#define LILY_ANE_SURFACE_DIR_INPUT 1u
#define LILY_ANE_SURFACE_DIR_OUTPUT 2u

#define LILY_ANE_DMABUF_RDONLY 0u
#define LILY_ANE_DMABUF_RDWR \
    2u /* matches Linux O_RDWR / DRM_RDWR (input surfaces only) */
#define LILY_ANE_DMABUF_CLOEXEC \
    0x80000u /* matches Linux O_CLOEXEC / DRM_CLOEXEC (always applied) */

typedef enum lily_ane_status {
    LILY_ANE_OK = 0,
    LILY_ANE_ERR_INVALID_ARG = 1,
    LILY_ANE_ERR_UNSUPPORTED = 2,
    LILY_ANE_ERR_IO = 3,
    LILY_ANE_ERR_RUNTIME = 4,
    LILY_ANE_ERR_OUT_OF_MEMORY = 5,
    LILY_ANE_ERR_BUFFER_TOO_SMALL = 6,
} lily_ane_status_t;

typedef enum lily_ane_quant {
    LILY_ANE_QUANT_FP16 = 0,
    LILY_ANE_QUANT_INT8 = 1,
    LILY_ANE_QUANT_INT4 = 2,
} lily_ane_quant_t;

typedef struct lily_ane_device_info {
    char path[256];
    char driver_name[64];
    int32_t drm_major;
    int32_t drm_minor;
    int32_t drm_patch; /* 0 sentinel: not exposed by runtime probe */
    uint32_t abi_version;
    uint32_t chip_family;
    uint32_t tile_count; /* 0 sentinel: not exposed by runtime probe */
    uint64_t cap_flags;
    uint8_t supports_h16_in_place;
    uint8_t supports_h16_dmabuf_sync;
    uint8_t drops_h16_replay_snapshot;
    uint8_t supports_h16_external_surfaces;
    uint8_t _pad[4];
} lily_ane_device_info_t;

typedef struct lily_ane_surface_desc {
    uint32_t index;
    uint32_t direction;
    uint64_t size_bytes;
    /* For lily_ane_program_surface_desc(), row_stride_bytes, channels, and
     * spatial_width are all 0 when HWX tensor metadata does not match the
     * loaded __FVMLIB surface count or direction order. */
    uint32_t row_stride_bytes;
    uint32_t channels;
    uint32_t spatial_width;
} lily_ane_surface_desc_t;

typedef struct lily_ane_fp16_projection {
    size_t input_index;
    size_t channels;
    const uint16_t* weights_f16; /* [channels, input_k] row-major IEEE FP16 */
    const uint16_t* bias_f16;    /* optional [channels] IEEE FP16, or NULL */
} lily_ane_fp16_projection_t;

typedef struct lily_ane_weight_matrix {
    lily_ane_quant_t quant;
    size_t rows; /* N (output channels) */
    size_t cols; /* K (input channels) */
    /* For FP16: weights_f16[rows * cols].
     * For INT8: weights_i8[rows * cols], scales_f32[rows] (or 1 for per-tensor scaling when scale_count == 1).
     * For INT4: weights_i8[rows * cols] with values in [-8, 7], scales_f32[rows] (or 1). */
    const uint16_t* weights_f16;
    const int8_t* weights_i8;
    const float* scales_f32;
    size_t scale_count;
    const uint16_t* bias_f16; /* optional [rows] IEEE FP16, or NULL */
} lily_ane_weight_matrix_t;

/* Thread-safety:
 * - lily_ane_compiled_t and lily_ane_shared_surface_t accessors are safe for
 *   concurrent reads across threads.
 * - lily_ane_program_mmap_surface() synchronizes its internal mapping cache
 *   with a mutex.
 * - lily_ane_program_exec_in_place() and lily_ane_program_exec_sync() must not
 *   race with CPU accesses to mapped surfaces or with another execution on the
 *   same program handle.
 * - All *_destroy() functions require exclusive ownership with no concurrent
 *   calls on the handle and invalidate any previously returned pointers or
 *   borrowed raw fds. */
typedef struct lily_ane_compiled lily_ane_compiled_t;
typedef struct lily_ane_shared_surface lily_ane_shared_surface_t;
typedef struct lily_ane_program lily_ane_program_t;

uint32_t lily_ane_abi_version(void);

/* Returns the thread-local diagnostic message for the last failed call on this
 * thread (empty string if none). Valid until the next FFI call on this thread. */
const char* lily_ane_last_error(void);

/* -------------------------------------------------------------------------
 * Device discovery
 * ------------------------------------------------------------------------- */
lily_ane_status_t lily_ane_probe_devices(lily_ane_device_info_t* out_devices,
                                         size_t capacity,
                                         size_t* out_count);

/* -------------------------------------------------------------------------
 * Surface layout & quantization helpers (pure CPU, no ANE hardware required)
 * ------------------------------------------------------------------------- */
size_t lily_ane_surface_row_stride(size_t m);
size_t lily_ane_surface_span_bytes(size_t channels, size_t m);
size_t lily_ane_surface_alloc_bytes(size_t channels, size_t m);

lily_ane_status_t lily_ane_pack_fp16_surface(const uint16_t* src_row_major,
                                             size_t m,
                                             size_t channels,
                                             uint8_t* dst_surface,
                                             size_t dst_bytes);

lily_ane_status_t lily_ane_unpack_fp16_surface(const uint8_t* src_surface,
                                               size_t src_bytes,
                                               size_t m,
                                               size_t channels,
                                               uint16_t* dst_row_major);

lily_ane_status_t lily_ane_quantize_per_channel_int8(const float* weights_f32,
                                                     size_t n,
                                                     size_t k,
                                                     int8_t* out_q,
                                                     float* out_scales);

lily_ane_status_t lily_ane_quantize_per_channel_int4(const float* weights_f32,
                                                     size_t n,
                                                     size_t k,
                                                     int8_t* out_q,
                                                     float* out_scales);

/* -------------------------------------------------------------------------
 * Pure-Rust H16/H17 HWX compiler (no ANE hardware required)
 * ------------------------------------------------------------------------- */
lily_ane_status_t lily_ane_compile_linear_fp16(uint32_t target_chip,
                                               size_t m,
                                               size_t k,
                                               size_t n,
                                               const uint16_t* weights_f16,
                                               const uint16_t* bias_f16,
                                               lily_ane_compiled_t** out_compiled);

lily_ane_status_t lily_ane_compile_fp16_projections(uint32_t target_chip,
                                                    size_t m,
                                                    const size_t* input_channels,
                                                    size_t input_count,
                                                    const lily_ane_fp16_projection_t* outputs,
                                                    size_t output_count,
                                                    lily_ane_compiled_t** out_compiled);

lily_ane_status_t lily_ane_compile_linear_int8(uint32_t target_chip,
                                               size_t m,
                                               size_t k,
                                               size_t n,
                                               const int8_t* weights_i8,
                                               const float* scales_f32,
                                               size_t scale_count,
                                               const uint16_t* bias_f16,
                                               lily_ane_compiled_t** out_compiled);

lily_ane_status_t lily_ane_compile_linear_int4(uint32_t target_chip,
                                               size_t m,
                                               size_t k,
                                               size_t n,
                                               const int8_t* weights_i4,
                                               const float* scales_f32,
                                               size_t scale_count,
                                               const uint16_t* bias_f16,
                                               lily_ane_compiled_t** out_compiled);

lily_ane_status_t lily_ane_compile_swiglu_ffn(uint32_t target_chip,
                                              size_t m,
                                              size_t hidden,
                                              size_t ff,
                                              const lily_ane_weight_matrix_t* gate,
                                              const lily_ane_weight_matrix_t* up,
                                              const lily_ane_weight_matrix_t* down,
                                              lily_ane_compiled_t** out_compiled);

lily_ane_status_t lily_ane_compile_geglu_ffn(uint32_t target_chip,
                                             size_t m,
                                             size_t hidden,
                                             size_t ff,
                                             const lily_ane_weight_matrix_t* gate,
                                             const lily_ane_weight_matrix_t* up,
                                             const lily_ane_weight_matrix_t* down,
                                             lily_ane_compiled_t** out_compiled);

lily_ane_status_t lily_ane_compile_gelu_mlp(uint32_t target_chip,
                                            size_t m,
                                            size_t hidden,
                                            size_t ff,
                                            const lily_ane_weight_matrix_t* up,
                                            const lily_ane_weight_matrix_t* down,
                                            lily_ane_compiled_t** out_compiled);

const uint8_t* lily_ane_compiled_hwx_data(const lily_ane_compiled_t* compiled, size_t* out_len);
size_t lily_ane_compiled_task_count(const lily_ane_compiled_t* compiled);
size_t lily_ane_compiled_input_stride_bytes(const lily_ane_compiled_t* compiled);
size_t lily_ane_compiled_output_stride_bytes(const lily_ane_compiled_t* compiled);
size_t lily_ane_compiled_input_alloc_bytes(const lily_ane_compiled_t* compiled);
size_t lily_ane_compiled_output_alloc_bytes(const lily_ane_compiled_t* compiled);

lily_ane_status_t lily_ane_compiled_surface_descs(const lily_ane_compiled_t* compiled,
                                                  lily_ane_surface_desc_t* out_descs,
                                                  size_t capacity,
                                                  size_t* out_count);

/* Returns an estimate of kernel-resident bytes for the compiled HWX.
 * If external_surface_count > 0, external_surface_count must match the HWX
 * surface count; each entry is either -1 (kernel-allocated slot) or >= 0
 * (externally supplied dma-buf slot, borrowed without taking ownership). */
lily_ane_status_t lily_ane_compiled_kernel_resident_bytes(const lily_ane_compiled_t* compiled,
                                                          const int32_t* external_surface_fds,
                                                          size_t external_surface_count,
                                                          uint8_t drops_replay_snapshot,
                                                          size_t* out_bytes);

void lily_ane_compiled_destroy(lily_ane_compiled_t* compiled);

/* -------------------------------------------------------------------------
 * ABI v3 Runtime: shared external surfaces, program loading & execution
 * ------------------------------------------------------------------------- */
lily_ane_status_t lily_ane_shared_surface_create(const char* device_path,
                                                 size_t size_bytes,
                                                 lily_ane_shared_surface_t** out_surface);
/* Returns a borrowed fd owned by the shared surface handle. Do NOT close() it;
 * it stays valid until lily_ane_shared_surface_destroy(). Returns -1 if null. */
int32_t lily_ane_shared_surface_raw_fd(const lily_ane_shared_surface_t* surface);
/* Duplicates the shared surface dma-buf fd into *out_fd. On success, the caller
 * owns *out_fd and must close() it. */
lily_ane_status_t lily_ane_shared_surface_dup_fd(const lily_ane_shared_surface_t* surface,
                                                 int32_t* out_fd);
size_t lily_ane_shared_surface_byte_len(const lily_ane_shared_surface_t* surface);
void lily_ane_shared_surface_destroy(lily_ane_shared_surface_t* surface);

/* Loads an HWX program onto device_path.
 * If external_surface_count > 0, external_surface_count must match the HWX
 * surface count; each entry in external_surface_fds is either -1 (allocate a
 * kernel-owned slot) or >= 0 (a borrowed dma-buf fd whose ownership stays with
 * the caller). */
lily_ane_status_t lily_ane_program_load(const char* device_path,
                                        const uint8_t* hwx_data,
                                        size_t hwx_len,
                                        const int32_t* external_surface_fds,
                                        size_t external_surface_count,
                                        lily_ane_program_t** out_program);

size_t lily_ane_program_surface_count(const lily_ane_program_t* program);
size_t lily_ane_program_kernel_resident_bytes(const lily_ane_program_t* program);

/* Populates *out_desc for surface_index. row_stride_bytes, channels, and
 * spatial_width are all 0 when HWX metadata does not match __FVMLIB order. */
lily_ane_status_t lily_ane_program_surface_desc(const lily_ane_program_t* program,
                                                size_t surface_index,
                                                lily_ane_surface_desc_t* out_desc);

/* Exports surface_index as a dma-buf fd into *out_fd. flags is a bitmask of
 * LILY_ANE_DMABUF_RDONLY, LILY_ANE_DMABUF_RDWR (input surfaces only), and
 * LILY_ANE_DMABUF_CLOEXEC (always applied). On success, the caller owns
 * *out_fd and must close() it. */
lily_ane_status_t lily_ane_program_export_dmabuf(const lily_ane_program_t* program,
                                                 size_t surface_index,
                                                 uint32_t flags,
                                                 int32_t* out_fd);

/* Maps an ANE surface for in-place host access. Input surfaces are mapped
 * PROT_READ | PROT_WRITE; output surfaces are mapped PROT_READ only (writing
 * to an output surface causes SIGSEGV). Access to the internal mapping cache
 * is mutex-serialized. Pointer stays valid until the program is destroyed. */
lily_ane_status_t lily_ane_program_mmap_surface(lily_ane_program_t* program,
                                                size_t surface_index,
                                                void** out_ptr,
                                                size_t* out_len);

lily_ane_status_t lily_ane_program_exec_in_place(const lily_ane_program_t* program);

/* Executes asynchronously via DRM_IOCTL_ANE_H16_EXEC_SYNC.
 * in_fence_fd < 0 means no input fence wait. The runtime duplicates/borrows
 * in_fence_fd (caller retains ownership and must still close it if >= 0).
 * When want_out_fence != 0, *out_fence_fd receives a newly caller-owned
 * sync_file fd (must be closed by the caller) or -1 if already signaled. */
lily_ane_status_t lily_ane_program_exec_sync(const lily_ane_program_t* program,
                                             int32_t in_fence_fd,
                                             uint8_t want_out_fence,
                                             int32_t* out_fence_fd);

void lily_ane_program_destroy(lily_ane_program_t* program);

/* -------------------------------------------------------------------------
 * Linux sync_file helpers
 * ------------------------------------------------------------------------- */
/* Duplicates fd without taking ownership (caller must still close() fd) and
 * waits up to timeout_ms for completion and fence status. */
lily_ane_status_t lily_ane_sync_file_wait(int32_t fd, int32_t timeout_ms);
/* Non-blocking check for whether fd is signaled without error (POLLIN without
 * POLLERR/POLLNVAL). Does not take ownership of fd and does not modify
 * lily_ane_last_error(). Returns 1 if signaled cleanly, else 0. */
int lily_ane_sync_file_is_signaled(int32_t fd);

#ifdef __cplusplus
}
#endif

#endif /* LILY_ANE_H */
