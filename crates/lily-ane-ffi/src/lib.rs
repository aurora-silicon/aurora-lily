//! C99/C++17 ABI wrapper over [`lily_ane_core`].
//!
//! Exposes the surface layout helpers, per-channel INT8/INT4 quantizers,
//! pure-Rust H16/H17 HWX compilers, ABI v3 `accel/ane` runtime, and Linux
//! `sync_file` helpers declared in `include/lily_ane.h`.
//!
//! Every `extern "C"` entry point catches panics via [`std::panic::catch_unwind`]
//! so a Rust panic never unwinds across the FFI boundary. Fallible calls record
//! diagnostics in a thread-local NUL-terminated buffer readable via
//! [`lily_ane_last_error`].

use std::cell::RefCell;
use std::ffi::{CStr, CString, OsStr, c_char, c_int, c_void};
use std::os::fd::{FromRawFd, IntoRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::ptr;
use std::slice;
use std::sync::Mutex;

use lily_ane_core::hwx::{
    CompiledLinear, CompiledSubgraph, DMA_LINE_BYTES, Fp16Projection, PAGE_SIZE,
    WeightMatrix, compile_fp16_projections, compile_geglu_ffn, compile_gelu_mlp,
    compile_linear_fp16, compile_linear_int4, compile_linear_int8, compile_swiglu_ffn,
    pack_fp16_surface, quantize_weights_per_channel_int4,
    quantize_weights_per_channel_int8, surface_row_stride, unpack_fp16_surface,
};
use lily_ane_core::{
    AneDeviceInfo, AneH16Program, AneH16SharedSurface, AneSurfaceMapping,
    DRM_ANE_H16_SURFACES_MAX, DRM_CLOEXEC, DRM_RDWR, build_sections_from_hwx,
    hwx_kernel_resident_bytes_with_options, hwx_surface_descs, probe_devices,
    sync_file_wait_and_check,
};

// ---------------------------------------------------------------------------
// ABI constants & repr(C) types matching include/lily_ane.h
// ---------------------------------------------------------------------------

pub const LILY_ANE_FFI_ABI_VERSION: u32 = 1;

pub const LILY_ANE_CHIP_H13: u32 = lily_ane_core::DRM_ANE_CHIP_H13;
pub const LILY_ANE_CHIP_H14: u32 = lily_ane_core::DRM_ANE_CHIP_H14;
pub const LILY_ANE_CHIP_H15: u32 = lily_ane_core::DRM_ANE_CHIP_H15;
pub const LILY_ANE_CHIP_H16: u32 = lily_ane_core::DRM_ANE_CHIP_H16;
pub const LILY_ANE_CHIP_H17: u32 = lily_ane_core::DRM_ANE_CHIP_H17;

pub const LILY_ANE_SURFACE_DIR_INPUT: u32 = lily_ane_core::SURFACE_DIR_INPUT;
pub const LILY_ANE_SURFACE_DIR_OUTPUT: u32 = lily_ane_core::SURFACE_DIR_OUTPUT;

pub const LILY_ANE_DMABUF_RDONLY: u32 = 0;
pub const LILY_ANE_DMABUF_RDWR: u32 = 2;
pub const LILY_ANE_DMABUF_CLOEXEC: u32 = 0x80000;

const _: () = {
    assert!(LILY_ANE_DMABUF_RDWR == DRM_RDWR);
    assert!(LILY_ANE_DMABUF_CLOEXEC == DRM_CLOEXEC);
    assert!(LILY_ANE_DMABUF_RDWR == libc::O_RDWR as u32);
    assert!(LILY_ANE_DMABUF_CLOEXEC == libc::O_CLOEXEC as u32);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LilyAneStatus {
    Ok = 0,
    ErrInvalidArg = 1,
    ErrUnsupported = 2,
    ErrIo = 3,
    ErrRuntime = 4,
    ErrOutOfMemory = 5,
    ErrBufferTooSmall = 6,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LilyAneQuant {
    Fp16 = 0,
    Int8 = 1,
    Int4 = 2,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LilyAneDeviceInfo {
    pub path: [c_char; 256],
    pub driver_name: [c_char; 64],
    pub drm_major: i32,
    pub drm_minor: i32,
    pub drm_patch: i32,
    pub abi_version: u32,
    pub chip_family: u32,
    pub tile_count: u32,
    pub cap_flags: u64,
    pub supports_h16_in_place: u8,
    pub supports_h16_dmabuf_sync: u8,
    pub drops_h16_replay_snapshot: u8,
    pub supports_h16_external_surfaces: u8,
    pub _pad: [u8; 4],
}

impl Default for LilyAneDeviceInfo {
    fn default() -> Self {
        Self {
            path: [0; 256],
            driver_name: [0; 64],
            drm_major: 0,
            drm_minor: 0,
            drm_patch: 0,
            abi_version: 0,
            chip_family: 0,
            tile_count: 0,
            cap_flags: 0,
            supports_h16_in_place: 0,
            supports_h16_dmabuf_sync: 0,
            drops_h16_replay_snapshot: 0,
            supports_h16_external_surfaces: 0,
            _pad: [0; 4],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LilyAneSurfaceDesc {
    pub index: u32,
    pub direction: u32,
    pub size_bytes: u64,
    pub row_stride_bytes: u32,
    pub channels: u32,
    pub spatial_width: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LilyAneFp16Projection {
    pub input_index: usize,
    pub channels: usize,
    pub weights_f16: *const u16,
    pub bias_f16: *const u16,
}

/// C-compatible layout for `lily_ane_weight_matrix_t`.
///
/// `quant` is stored as `u32` (matching the C enum width on Linux) so invalid
/// discriminants passed from C can be rejected with `LILY_ANE_ERR_INVALID_ARG`
/// instead of causing undefined behavior when read as a Rust enum.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LilyAneWeightMatrix {
    pub quant: u32,
    pub rows: usize,
    pub cols: usize,
    pub weights_f16: *const u16,
    pub weights_i8: *const i8,
    pub scales_f32: *const f32,
    pub scale_count: usize,
    pub bias_f16: *const u16,
}

const _: () = {
    assert!(size_of::<LilyAneStatus>() == size_of::<c_int>());
    assert!(size_of::<LilyAneQuant>() == size_of::<u32>());
    assert!(size_of::<LilyAneDeviceInfo>() == 360);
    assert!(std::mem::offset_of!(LilyAneDeviceInfo, cap_flags) == 344);
    assert!(size_of::<LilyAneSurfaceDesc>() == 32);
    assert!(size_of::<LilyAneFp16Projection>() == 32);
    assert!(size_of::<LilyAneWeightMatrix>() == 64);
};

// ---------------------------------------------------------------------------
// Opaque handle types
// ---------------------------------------------------------------------------

pub struct LilyAneCompiled {
    hwx: Vec<u8>,
    task_count: usize,
    input_stride_bytes: usize,
    output_stride_bytes: usize,
    input_alloc_bytes: usize,
    output_alloc_bytes: usize,
    surfaces: Vec<LilyAneSurfaceDesc>,
}

pub struct LilyAneSharedSurface {
    inner: AneH16SharedSurface,
}

pub struct LilyAneProgram {
    /// Declared before `inner` so Rust drops (`munmap`s) all cached surface
    /// mappings before closing the underlying `accel/ane` device fd.
    mappings: Mutex<Vec<Option<AneSurfaceMapping>>>,
    inner: AneH16Program,
    /// Best-effort `(row_stride_bytes, channels, spatial_width)` parsed from
    /// HWX `DESC_SUBTYPE_TENSOR` load commands when their count and directions
    /// match the loaded program surfaces.
    tensor_descs: Vec<Option<(u32, u32, u32)>>,
}

// ---------------------------------------------------------------------------
// Thread-local error reporting & panic boundary
// ---------------------------------------------------------------------------

struct FfiError {
    status: LilyAneStatus,
    message: String,
}

impl FfiError {
    fn new(status: LilyAneStatus, message: impl Into<String>) -> Self {
        Self { status, message: message.into() }
    }

    fn invalid(message: impl Into<String>) -> Self {
        Self::new(LilyAneStatus::ErrInvalidArg, message)
    }

    fn unsupported(message: impl Into<String>) -> Self {
        Self::new(LilyAneStatus::ErrUnsupported, message)
    }

    fn buffer_too_small(message: impl Into<String>) -> Self {
        Self::new(LilyAneStatus::ErrBufferTooSmall, message)
    }

    fn io(message: impl Into<String>) -> Self {
        Self::new(LilyAneStatus::ErrIo, message)
    }
}

type FfiResult<T> = Result<T, FfiError>;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn clear_last_error() {
    LAST_ERROR.with(|slot| {
        if !slot.borrow().is_empty() {
            *slot.borrow_mut() = CString::default();
        }
    });
}

fn set_last_error(message: &str) {
    let sanitized = match CString::new(message) {
        Ok(s) => s,
        Err(_) => {
            let clean: Vec<u8> =
                message.bytes().map(|b| if b == 0 { b'?' } else { b }).collect();
            CString::new(clean).unwrap_or_default()
        }
    };
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = sanitized;
    });
}

fn run_status<F>(f: F) -> LilyAneStatus
where
    F: FnOnce() -> FfiResult<()>,
{
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => LilyAneStatus::Ok,
        Ok(Err(err)) => {
            set_last_error(&err.message);
            err.status
        }
        Err(_) => {
            set_last_error("unexpected Rust panic across lily_ane FFI boundary");
            LilyAneStatus::ErrRuntime
        }
    }
}

fn run_value<T, F>(default: T, f: F) -> T
where
    F: FnOnce() -> T,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(_) => {
            set_last_error("unexpected Rust panic across lily_ane FFI boundary");
            default
        }
    }
}

fn map_compile_err(err: impl std::fmt::Display) -> FfiError {
    let msg = format!("{err:#}");
    let lower = msg.to_ascii_lowercase();
    if lower.contains("unsupported") {
        FfiError::unsupported(msg)
    } else {
        FfiError::invalid(msg)
    }
}

fn map_runtime_err(err: anyhow::Error) -> FfiError {
    let msg = format!("{err:#}");
    for cause in err.chain() {
        if let Some(io_err) = cause.downcast_ref::<std::io::Error>() {
            if io_err.kind() == std::io::ErrorKind::OutOfMemory
                || io_err.raw_os_error() == Some(libc::ENOMEM)
            {
                return FfiError::new(LilyAneStatus::ErrOutOfMemory, msg);
            }
            return FfiError::io(msg);
        }
    }
    let lower = msg.to_ascii_lowercase();
    if lower.contains("does not advertise")
        || lower.contains("unavailable")
        || lower.contains("does not support")
        || lower.contains("unsupported")
    {
        FfiError::unsupported(msg)
    } else {
        FfiError::new(LilyAneStatus::ErrRuntime, msg)
    }
}

// ---------------------------------------------------------------------------
// Pointer / slice / string validation helpers
// ---------------------------------------------------------------------------

fn check_slice_bytes<T>(len: usize, label: &str) -> FfiResult<()> {
    let bytes = len
        .checked_mul(size_of::<T>())
        .ok_or_else(|| FfiError::invalid(format!("{label}: byte size overflow")))?;
    if bytes > isize::MAX as usize {
        return Err(FfiError::invalid(format!(
            "{label}: byte size exceeds isize::MAX"
        )));
    }
    Ok(())
}

fn check_mut_ptr<T>(ptr: *mut T, label: &str) -> FfiResult<()> {
    if ptr.is_null() {
        return Err(FfiError::invalid(format!("{label}: null pointer")));
    }
    if !ptr.is_aligned() {
        return Err(FfiError::invalid(format!("{label}: misaligned pointer")));
    }
    Ok(())
}

fn check_non_overlapping<T, U>(
    a: *const T,
    a_len: usize,
    a_label: &str,
    b: *const U,
    b_len: usize,
    b_label: &str,
) -> FfiResult<()> {
    let a_bytes = a_len
        .checked_mul(size_of::<T>())
        .ok_or_else(|| FfiError::invalid(format!("{a_label}: byte size overflow")))?;
    let b_bytes = b_len
        .checked_mul(size_of::<U>())
        .ok_or_else(|| FfiError::invalid(format!("{b_label}: byte size overflow")))?;
    let a_start = a.addr();
    let b_start = b.addr();
    let a_end = a_start.checked_add(a_bytes).ok_or_else(|| {
        FfiError::invalid(format!("{a_label}: address range overflow"))
    })?;
    let b_end = b_start.checked_add(b_bytes).ok_or_else(|| {
        FfiError::invalid(format!("{b_label}: address range overflow"))
    })?;
    if a_bytes > 0 && b_bytes > 0 && a_start < b_end && b_start < a_end {
        return Err(FfiError::invalid(format!(
            "{a_label} and {b_label} buffers must not overlap"
        )));
    }
    Ok(())
}

unsafe fn slice_from_raw<'a, T>(
    ptr: *const T,
    len: usize,
    label: &str,
) -> FfiResult<&'a [T]> {
    if ptr.is_null() {
        return Err(FfiError::invalid(format!("{label}: null pointer")));
    }
    if !ptr.is_aligned() {
        return Err(FfiError::invalid(format!("{label}: misaligned pointer")));
    }
    check_slice_bytes::<T>(len, label)?;
    // SAFETY: caller ensures `ptr` is valid for `len` initialized `T` elements.
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
}

unsafe fn opt_slice_from_raw<'a, T>(
    ptr: *const T,
    len: usize,
    label: &str,
) -> FfiResult<Option<&'a [T]>> {
    if ptr.is_null() {
        return Ok(None);
    }
    if !ptr.is_aligned() {
        return Err(FfiError::invalid(format!("{label}: misaligned pointer")));
    }
    check_slice_bytes::<T>(len, label)?;
    // SAFETY: caller ensures `ptr` is valid for `len` initialized `T` elements.
    Ok(Some(unsafe { slice::from_raw_parts(ptr, len) }))
}

unsafe fn slice_from_raw_mut<'a, T>(
    ptr: *mut T,
    len: usize,
    label: &str,
) -> FfiResult<&'a mut [T]> {
    if ptr.is_null() {
        return Err(FfiError::invalid(format!("{label}: null pointer")));
    }
    if !ptr.is_aligned() {
        return Err(FfiError::invalid(format!("{label}: misaligned pointer")));
    }
    check_slice_bytes::<T>(len, label)?;
    // SAFETY: caller ensures `ptr` is valid and exclusively writable for `len` elements.
    Ok(unsafe { slice::from_raw_parts_mut(ptr, len) })
}

unsafe fn c_path_from_raw<'a>(ptr: *const c_char, label: &str) -> FfiResult<&'a Path> {
    if ptr.is_null() {
        return Err(FfiError::invalid(format!("{label}: null device path")));
    }
    // SAFETY: caller guarantees a NUL-terminated C string.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    let bytes = cstr.to_bytes();
    if bytes.is_empty() {
        return Err(FfiError::invalid(format!("{label}: empty device path")));
    }
    Ok(Path::new(OsStr::from_bytes(bytes)))
}

fn copy_bytes_to_c_buf<const N: usize>(dst: &mut [c_char; N], src: &[u8]) {
    dst.fill(0);
    let max_len = N.saturating_sub(1);
    let copy_len = src.len().min(max_len);
    for (i, &b) in src[..copy_len].iter().enumerate() {
        dst[i] = if b == 0 { b'?' as c_char } else { b as c_char };
    }
}

fn device_info_to_c(info: &AneDeviceInfo) -> LilyAneDeviceInfo {
    let mut out = LilyAneDeviceInfo {
        drm_major: info.drm_major,
        drm_minor: info.drm_minor,
        // `AneDeviceInfo` does not expose `drm_patch` or a runtime tile count.
        drm_patch: 0,
        abi_version: info.abi_version,
        chip_family: info.chip_family,
        tile_count: 0,
        cap_flags: info.cap_flags,
        supports_h16_in_place: u8::from(info.supports_h16_in_place()),
        supports_h16_dmabuf_sync: u8::from(info.supports_h16_dmabuf_sync()),
        drops_h16_replay_snapshot: u8::from(info.drops_h16_replay_snapshot()),
        supports_h16_external_surfaces: u8::from(info.supports_h16_external_surfaces()),
        ..LilyAneDeviceInfo::default()
    };
    copy_bytes_to_c_buf(&mut out.path, info.path.as_os_str().as_bytes());
    copy_bytes_to_c_buf(&mut out.driver_name, info.driver_name.as_bytes());
    out
}

unsafe fn convert_weight_matrix<'a>(
    ptr: *const LilyAneWeightMatrix,
    expected_rows: usize,
    expected_cols: usize,
    label: &str,
) -> FfiResult<WeightMatrix<'a>> {
    if ptr.is_null() {
        return Err(FfiError::invalid(format!("{label}: null weight matrix pointer")));
    }
    if !ptr.is_aligned() {
        return Err(FfiError::invalid(format!(
            "{label}: misaligned weight matrix pointer"
        )));
    }
    // SAFETY: pointer checked non-null and aligned; caller guarantees valid struct.
    let wm = unsafe { &*ptr };
    if wm.rows != expected_rows || wm.cols != expected_cols {
        return Err(FfiError::invalid(format!(
            "{label}: shape [{}x{}] != expected [{}x{}]",
            wm.rows, wm.cols, expected_rows, expected_cols
        )));
    }
    if wm.rows == 0 || wm.cols == 0 {
        return Err(FfiError::invalid(format!("{label}: zero dimension")));
    }
    let elem_count = wm
        .rows
        .checked_mul(wm.cols)
        .ok_or_else(|| FfiError::invalid(format!("{label}: rows * cols overflow")))?;
    // SAFETY: pointer/length bounds checked before creating slices.
    let bias = unsafe {
        opt_slice_from_raw(wm.bias_f16, wm.rows, &format!("{label}.bias_f16"))
    }?;

    match wm.quant {
        q if q == LilyAneQuant::Fp16 as u32 => {
            // SAFETY: caller guarantees `weights_f16` holds `elem_count` elements.
            let weights = unsafe {
                slice_from_raw(
                    wm.weights_f16,
                    elem_count,
                    &format!("{label}.weights_f16"),
                )
            }?;
            Ok(WeightMatrix::Fp16 { weights, bias })
        }
        q if q == LilyAneQuant::Int8 as u32 || q == LilyAneQuant::Int4 as u32 => {
            if wm.scale_count != 1 && wm.scale_count != wm.rows {
                return Err(FfiError::invalid(format!(
                    "{label}: scale_count {} must be 1 or {}",
                    wm.scale_count, wm.rows
                )));
            }
            // SAFETY: caller guarantees `weights_i8` holds `elem_count` and
            // `scales_f32` holds `scale_count` elements.
            let codes = unsafe {
                slice_from_raw(
                    wm.weights_i8,
                    elem_count,
                    &format!("{label}.weights_i8"),
                )
            }?;
            let scales = unsafe {
                slice_from_raw(
                    wm.scales_f32,
                    wm.scale_count,
                    &format!("{label}.scales_f32"),
                )
            }?;
            if q == LilyAneQuant::Int8 as u32 {
                Ok(WeightMatrix::Int8 { codes, scales, bias })
            } else {
                Ok(WeightMatrix::Int4 { codes, scales, bias })
            }
        }
        other => Err(FfiError::invalid(format!("{label}: invalid quant kind {other}"))),
    }
}

fn checked_row_stride(m: usize) -> usize {
    m.checked_mul(2)
        .and_then(|bytes| bytes.checked_next_multiple_of(DMA_LINE_BYTES))
        .unwrap_or(0)
}

fn checked_span_bytes(channels: usize, m: usize) -> usize {
    if channels == 0 || m == 0 {
        return 0;
    }
    let stride = checked_row_stride(m);
    if stride == 0 {
        return 0;
    }
    channels.checked_mul(stride).unwrap_or(0)
}

fn checked_alloc_bytes(channels: usize, m: usize) -> usize {
    let span = checked_span_bytes(channels, m);
    if span == 0 {
        return 0;
    }
    span.checked_next_multiple_of(PAGE_SIZE).unwrap_or(0)
}

fn read_u32_le(buf: &[u8], off: usize) -> Option<u32> {
    let s = buf.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64_le(buf: &[u8], off: usize) -> Option<u64> {
    let s = buf.get(off..off.checked_add(8)?)?;
    Some(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

/// Parses `(direction, row_stride_bytes, channels, spatial_width)` from
/// `LC_DESCRIPTOR` tensor commands (`subtype == 3`) in an HWX container.
fn parse_hwx_tensor_descs(hwx: &[u8]) -> Option<Vec<(u32, u32, u32, u32)>> {
    const LC_DESCRIPTOR: u32 = 4;
    const DESC_SUBTYPE_TENSOR: u32 = 3;

    if hwx.len() < 32 {
        return None;
    }
    let ncmds = read_u32_le(hwx, 0x10)?;
    let sizeofcmds = read_u32_le(hwx, 0x14)? as usize;
    let cmd_end = 32usize.checked_add(sizeofcmds)?;
    if cmd_end > hwx.len() {
        return None;
    }

    let mut out = Vec::new();
    let mut cursor = 32usize;
    for _ in 0..ncmds {
        if cursor.checked_add(8)? > cmd_end {
            return None;
        }
        let cmd = read_u32_le(hwx, cursor)?;
        let cmdsize = read_u32_le(hwx, cursor + 4)? as usize;
        if cmdsize < 8 || cursor.checked_add(cmdsize)? > cmd_end {
            return None;
        }
        if cmd == LC_DESCRIPTOR && cmdsize >= 0x68 {
            let subtype = read_u32_le(hwx, cursor + 0x08)?;
            if subtype == DESC_SUBTYPE_TENSOR {
                let direction = read_u32_le(hwx, cursor + 0x14)?;
                let channels = read_u32_le(hwx, cursor + 0x2c)?;
                let width = read_u32_le(hwx, cursor + 0x34)?;
                let row_stride =
                    u32::try_from(read_u64_le(hwx, cursor + 0x60)?).ok()?;
                out.push((direction, row_stride, channels, width));
            }
        }
        cursor += cmdsize;
    }
    Some(out)
}

fn build_compiled_surfaces(
    hwx: &[u8],
    expected: &[(u32, usize, usize)], // (direction, channels, m)
) -> FfiResult<Vec<LilyAneSurfaceDesc>> {
    let descs = hwx_surface_descs(hwx).map_err(map_compile_err)?;
    if descs.len() != expected.len() {
        return Err(FfiError::new(
            LilyAneStatus::ErrRuntime,
            format!("HWX surface count {} != expected {}", descs.len(), expected.len()),
        ));
    }
    let mut out = Vec::with_capacity(descs.len());
    for (desc, &(exp_dir, channels, m)) in descs.iter().zip(expected.iter()) {
        if desc.direction != exp_dir {
            return Err(FfiError::new(
                LilyAneStatus::ErrRuntime,
                format!(
                    "HWX surface {} direction {} != expected {}",
                    desc.index, desc.direction, exp_dir
                ),
            ));
        }
        let index = u32::try_from(desc.index)
            .map_err(|_| FfiError::invalid("surface index overflows u32"))?;
        let row_stride_bytes = u32::try_from(surface_row_stride(m))
            .map_err(|_| FfiError::invalid("surface row_stride overflows u32"))?;
        let channels_u32 = u32::try_from(channels)
            .map_err(|_| FfiError::invalid("surface channels overflows u32"))?;
        let width_u32 = u32::try_from(m)
            .map_err(|_| FfiError::invalid("surface spatial_width overflows u32"))?;
        out.push(LilyAneSurfaceDesc {
            index,
            direction: desc.direction,
            size_bytes: desc.size as u64,
            row_stride_bytes,
            channels: channels_u32,
            spatial_width: width_u32,
        });
    }
    Ok(out)
}

fn compiled_from_linear(
    compiled: CompiledLinear,
    expected_surfaces: &[(u32, usize, usize)],
) -> FfiResult<Box<LilyAneCompiled>> {
    let surfaces = build_compiled_surfaces(&compiled.hwx, expected_surfaces)?;
    let stride = surface_row_stride(compiled.m);
    Ok(Box::new(LilyAneCompiled {
        task_count: compiled.slices.len(),
        input_stride_bytes: stride,
        output_stride_bytes: stride,
        input_alloc_bytes: compiled.in_surface_bytes,
        output_alloc_bytes: compiled.out_surface_bytes,
        hwx: compiled.hwx,
        surfaces,
    }))
}

fn compiled_from_subgraph(
    compiled: CompiledSubgraph,
) -> FfiResult<Box<LilyAneCompiled>> {
    let expected = [
        (LILY_ANE_SURFACE_DIR_INPUT, compiled.in_channels, compiled.m),
        (LILY_ANE_SURFACE_DIR_OUTPUT, compiled.out_channels, compiled.m),
    ];
    let surfaces = build_compiled_surfaces(&compiled.hwx, &expected)?;
    let stride = surface_row_stride(compiled.m);
    Ok(Box::new(LilyAneCompiled {
        task_count: compiled.task_count,
        input_stride_bytes: stride,
        output_stride_bytes: stride,
        input_alloc_bytes: compiled.in_surface_bytes,
        output_alloc_bytes: compiled.out_surface_bytes,
        hwx: compiled.hwx,
        surfaces,
    }))
}

unsafe fn write_out_compiled(
    out_compiled: *mut *mut LilyAneCompiled,
    compiled: Box<LilyAneCompiled>,
) {
    // SAFETY: caller validated `out_compiled` is non-null and writable.
    unsafe {
        *out_compiled = Box::into_raw(compiled);
    }
}

unsafe fn init_out_ptr<T>(out: *mut *mut T) -> FfiResult<()> {
    check_mut_ptr(out, "output handle pointer")?;
    // SAFETY: validated non-null and aligned.
    unsafe {
        *out = ptr::null_mut();
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// ABI metadata & diagnostics
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn lily_ane_abi_version() -> u32 {
    LILY_ANE_FFI_ABI_VERSION
}

#[unsafe(no_mangle)]
pub extern "C" fn lily_ane_last_error() -> *const c_char {
    run_value(c"".as_ptr(), || LAST_ERROR.with(|slot| slot.borrow().as_ptr()))
}

// ---------------------------------------------------------------------------
// Device discovery
// ---------------------------------------------------------------------------

/// # Safety
///
/// If non-null, `out_devices` must be writable for `capacity` elements and
/// `out_count` must be valid for writing a `usize`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_probe_devices(
    out_devices: *mut LilyAneDeviceInfo,
    capacity: usize,
    out_count: *mut usize,
) -> LilyAneStatus {
    run_status(|| {
        if out_devices.is_null() && out_count.is_null() {
            return Err(FfiError::invalid("both out_devices and out_count are null"));
        }
        if !out_count.is_null() {
            check_mut_ptr(out_count, "out_count")?;
        }
        let devices = probe_devices().map_err(map_runtime_err)?;
        if !out_count.is_null() {
            // SAFETY: checked non-null and aligned.
            unsafe {
                *out_count = devices.len();
            }
        }
        if out_devices.is_null() || devices.is_empty() {
            return Ok(());
        }
        if capacity < devices.len() {
            return Err(FfiError::buffer_too_small(format!(
                "device buffer capacity {capacity} < found device count {}",
                devices.len()
            )));
        }
        // SAFETY: `out_devices` is non-null with space for at least `devices.len()`.
        let dst =
            unsafe { slice_from_raw_mut(out_devices, devices.len(), "out_devices") }?;
        for (slot, dev) in dst.iter_mut().zip(devices.iter()) {
            *slot = device_info_to_c(dev);
        }
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Surface layout & quantization helpers (pure CPU)
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn lily_ane_surface_row_stride(m: usize) -> usize {
    run_value(0, || checked_row_stride(m))
}

#[unsafe(no_mangle)]
pub extern "C" fn lily_ane_surface_span_bytes(channels: usize, m: usize) -> usize {
    run_value(0, || checked_span_bytes(channels, m))
}

#[unsafe(no_mangle)]
pub extern "C" fn lily_ane_surface_alloc_bytes(channels: usize, m: usize) -> usize {
    run_value(0, || checked_alloc_bytes(channels, m))
}

/// # Safety
///
/// `src_row_major` must point to `m * channels` initialized FP16 elements and
/// `dst_surface` must be writable for `dst_bytes` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_pack_fp16_surface(
    src_row_major: *const u16,
    m: usize,
    channels: usize,
    dst_surface: *mut u8,
    dst_bytes: usize,
) -> LilyAneStatus {
    run_status(|| {
        if m == 0 || channels == 0 {
            return Err(FfiError::invalid("m and channels must be non-zero"));
        }
        let elems = m
            .checked_mul(channels)
            .ok_or_else(|| FfiError::invalid("surface element count overflow"))?;
        let span = checked_span_bytes(channels, m);
        if span == 0 {
            return Err(FfiError::invalid("surface span byte count overflow"));
        }
        if dst_bytes < span {
            return Err(FfiError::buffer_too_small(format!(
                "dst_bytes {dst_bytes} < required surface span {span}"
            )));
        }
        check_non_overlapping(
            src_row_major,
            elems,
            "src_row_major",
            dst_surface,
            dst_bytes,
            "dst_surface",
        )?;
        // SAFETY: pointers, alignment, lengths, and disjointness validated above.
        let src = unsafe { slice_from_raw(src_row_major, elems, "src_row_major") }?;
        let dst = unsafe { slice_from_raw_mut(dst_surface, dst_bytes, "dst_surface") }?;
        pack_fp16_surface(src, m, channels, dst).map_err(map_compile_err)
    })
}

/// # Safety
///
/// `src_surface` must point to `src_bytes` readable bytes and `dst_row_major`
/// must be writable for `m * channels` FP16 elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_unpack_fp16_surface(
    src_surface: *const u8,
    src_bytes: usize,
    m: usize,
    channels: usize,
    dst_row_major: *mut u16,
) -> LilyAneStatus {
    run_status(|| {
        if m == 0 || channels == 0 {
            return Err(FfiError::invalid("m and channels must be non-zero"));
        }
        let elems = m
            .checked_mul(channels)
            .ok_or_else(|| FfiError::invalid("surface element count overflow"))?;
        let span = checked_span_bytes(channels, m);
        if span == 0 {
            return Err(FfiError::invalid("surface span byte count overflow"));
        }
        if src_bytes < span {
            return Err(FfiError::buffer_too_small(format!(
                "src_bytes {src_bytes} < required surface span {span}"
            )));
        }
        check_non_overlapping(
            src_surface,
            src_bytes,
            "src_surface",
            dst_row_major,
            elems,
            "dst_row_major",
        )?;
        // SAFETY: pointers, alignment, lengths, and disjointness validated above.
        let src = unsafe { slice_from_raw(src_surface, src_bytes, "src_surface") }?;
        let dst = unsafe { slice_from_raw_mut(dst_row_major, elems, "dst_row_major") }?;
        unpack_fp16_surface(src, m, channels, dst).map_err(map_compile_err)
    })
}

/// # Safety
///
/// `weights_f32` must point to `n * k` readable floats, `out_q` must be
/// writable for `n * k` bytes, and `out_scales` must be writable for `n` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_quantize_per_channel_int8(
    weights_f32: *const f32,
    n: usize,
    k: usize,
    out_q: *mut i8,
    out_scales: *mut f32,
) -> LilyAneStatus {
    run_status(|| {
        if n == 0 || k == 0 {
            return Err(FfiError::invalid("n and k must be non-zero"));
        }
        let total = n
            .checked_mul(k)
            .ok_or_else(|| FfiError::invalid("weight element count overflow"))?;
        check_non_overlapping(
            weights_f32,
            total,
            "weights_f32",
            out_q,
            total,
            "out_q",
        )?;
        check_non_overlapping(
            weights_f32,
            total,
            "weights_f32",
            out_scales,
            n,
            "out_scales",
        )?;
        check_non_overlapping(out_q, total, "out_q", out_scales, n, "out_scales")?;
        // SAFETY: pointers, alignment, lengths, and disjointness validated above.
        let w = unsafe { slice_from_raw(weights_f32, total, "weights_f32") }?;
        let q_dst = unsafe { slice_from_raw_mut(out_q, total, "out_q") }?;
        let s_dst = unsafe { slice_from_raw_mut(out_scales, n, "out_scales") }?;
        let (codes, scales) =
            quantize_weights_per_channel_int8(w, n, k).map_err(map_compile_err)?;
        q_dst.copy_from_slice(&codes);
        s_dst.copy_from_slice(&scales);
        Ok(())
    })
}

/// # Safety
///
/// `weights_f32` must point to `n * k` readable floats, `out_q` must be
/// writable for `n * k` bytes, and `out_scales` must be writable for `n` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_quantize_per_channel_int4(
    weights_f32: *const f32,
    n: usize,
    k: usize,
    out_q: *mut i8,
    out_scales: *mut f32,
) -> LilyAneStatus {
    run_status(|| {
        if n == 0 || k == 0 {
            return Err(FfiError::invalid("n and k must be non-zero"));
        }
        let total = n
            .checked_mul(k)
            .ok_or_else(|| FfiError::invalid("weight element count overflow"))?;
        check_non_overlapping(
            weights_f32,
            total,
            "weights_f32",
            out_q,
            total,
            "out_q",
        )?;
        check_non_overlapping(
            weights_f32,
            total,
            "weights_f32",
            out_scales,
            n,
            "out_scales",
        )?;
        check_non_overlapping(out_q, total, "out_q", out_scales, n, "out_scales")?;
        // SAFETY: pointers, alignment, lengths, and disjointness validated above.
        let w = unsafe { slice_from_raw(weights_f32, total, "weights_f32") }?;
        let q_dst = unsafe { slice_from_raw_mut(out_q, total, "out_q") }?;
        let s_dst = unsafe { slice_from_raw_mut(out_scales, n, "out_scales") }?;
        let (codes, scales) =
            quantize_weights_per_channel_int4(w, n, k).map_err(map_compile_err)?;
        q_dst.copy_from_slice(&codes);
        s_dst.copy_from_slice(&scales);
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Pure-Rust H16/H17 HWX compiler
// ---------------------------------------------------------------------------

/// # Safety
///
/// `weights_f16` must point to `n * k` FP16 elements, `bias_f16` (if non-null)
/// must point to `n` FP16 elements, and `out_compiled` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_compile_linear_fp16(
    target_chip: u32,
    m: usize,
    k: usize,
    n: usize,
    weights_f16: *const u16,
    bias_f16: *const u16,
    out_compiled: *mut *mut LilyAneCompiled,
) -> LilyAneStatus {
    run_status(|| {
        // SAFETY: initialize output slot before any validation errors.
        unsafe { init_out_ptr(out_compiled) }?;
        if m == 0 || k == 0 || n == 0 {
            return Err(FfiError::invalid("m, k, and n must be non-zero"));
        }
        let w_len =
            n.checked_mul(k).ok_or_else(|| FfiError::invalid("n * k overflow"))?;
        // SAFETY: pointers and lengths validated above.
        let w = unsafe { slice_from_raw(weights_f16, w_len, "weights_f16") }?;
        let b = unsafe { opt_slice_from_raw(bias_f16, n, "bias_f16") }?;
        let compiled =
            compile_linear_fp16(target_chip, m, k, n, w, b).map_err(map_compile_err)?;
        let boxed = compiled_from_linear(
            compiled,
            &[(LILY_ANE_SURFACE_DIR_INPUT, k, m), (LILY_ANE_SURFACE_DIR_OUTPUT, n, m)],
        )?;
        // SAFETY: `out_compiled` validated non-null.
        unsafe { write_out_compiled(out_compiled, boxed) };
        Ok(())
    })
}

/// # Safety
///
/// `input_channels` must point to `input_count` entries, `outputs` must point
/// to `output_count` valid descriptors with valid weight/bias pointers, and
/// `out_compiled` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_compile_fp16_projections(
    target_chip: u32,
    m: usize,
    input_channels: *const usize,
    input_count: usize,
    outputs: *const LilyAneFp16Projection,
    output_count: usize,
    out_compiled: *mut *mut LilyAneCompiled,
) -> LilyAneStatus {
    run_status(|| {
        // SAFETY: initialize output slot before any validation errors.
        unsafe { init_out_ptr(out_compiled) }?;
        if m == 0 || input_count == 0 || output_count == 0 {
            return Err(FfiError::invalid(
                "m, input_count, and output_count must be non-zero",
            ));
        }
        let total_surfaces = input_count
            .checked_add(output_count)
            .filter(|&n| n <= DRM_ANE_H16_SURFACES_MAX)
            .ok_or_else(|| {
                FfiError::invalid(format!(
                    "input_count + output_count must be <= {DRM_ANE_H16_SURFACES_MAX}"
                ))
            })?;
        // SAFETY: pointers and lengths validated above.
        let inputs =
            unsafe { slice_from_raw(input_channels, input_count, "input_channels") }?;
        let raw_outputs = unsafe { slice_from_raw(outputs, output_count, "outputs") }?;

        let mut projections = Vec::with_capacity(output_count);
        let mut expected_surfaces = Vec::with_capacity(total_surfaces);
        for &k in inputs {
            if k == 0 {
                return Err(FfiError::invalid("input channel count must be non-zero"));
            }
            expected_surfaces.push((LILY_ANE_SURFACE_DIR_INPUT, k, m));
        }
        for (i, p) in raw_outputs.iter().enumerate() {
            let k = *inputs.get(p.input_index).ok_or_else(|| {
                FfiError::invalid(format!(
                    "outputs[{i}].input_index {} >= input_count {input_count}",
                    p.input_index
                ))
            })?;
            if p.channels == 0 {
                return Err(FfiError::invalid(format!(
                    "outputs[{i}].channels must be non-zero"
                )));
            }
            let w_len = p.channels.checked_mul(k).ok_or_else(|| {
                FfiError::invalid(format!("outputs[{i}]: channels * input_k overflow"))
            })?;
            // SAFETY: caller guarantees valid weight/bias slices per projection.
            let weights = unsafe {
                slice_from_raw(
                    p.weights_f16,
                    w_len,
                    &format!("outputs[{i}].weights_f16"),
                )
            }?;
            let bias = unsafe {
                opt_slice_from_raw(
                    p.bias_f16,
                    p.channels,
                    &format!("outputs[{i}].bias_f16"),
                )
            }?;
            projections.push(Fp16Projection {
                input: p.input_index,
                channels: p.channels,
                weights,
                bias,
            });
            expected_surfaces.push((LILY_ANE_SURFACE_DIR_OUTPUT, p.channels, m));
        }

        let compiled = compile_fp16_projections(target_chip, m, inputs, &projections)
            .map_err(map_compile_err)?;
        let boxed = compiled_from_linear(compiled, &expected_surfaces)?;
        // SAFETY: `out_compiled` validated non-null.
        unsafe { write_out_compiled(out_compiled, boxed) };
        Ok(())
    })
}

/// # Safety
///
/// `weights_i8` must point to `n * k` bytes, `scales_f32` to `scale_count`
/// floats, `bias_f16` (if non-null) to `n` FP16 elements, and `out_compiled`
/// must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_compile_linear_int8(
    target_chip: u32,
    m: usize,
    k: usize,
    n: usize,
    weights_i8: *const i8,
    scales_f32: *const f32,
    scale_count: usize,
    bias_f16: *const u16,
    out_compiled: *mut *mut LilyAneCompiled,
) -> LilyAneStatus {
    run_status(|| {
        // SAFETY: initialize output slot before any validation errors.
        unsafe { init_out_ptr(out_compiled) }?;
        if m == 0 || k == 0 || n == 0 {
            return Err(FfiError::invalid("m, k, and n must be non-zero"));
        }
        if scale_count != 1 && scale_count != n {
            return Err(FfiError::invalid(format!(
                "scale_count {scale_count} must be 1 or n ({n})"
            )));
        }
        let w_len =
            n.checked_mul(k).ok_or_else(|| FfiError::invalid("n * k overflow"))?;
        // SAFETY: pointers and lengths validated above.
        let codes = unsafe { slice_from_raw(weights_i8, w_len, "weights_i8") }?;
        let scales = unsafe { slice_from_raw(scales_f32, scale_count, "scales_f32") }?;
        let bias = unsafe { opt_slice_from_raw(bias_f16, n, "bias_f16") }?;
        let compiled = compile_linear_int8(target_chip, m, k, n, codes, scales, bias)
            .map_err(map_compile_err)?;
        let boxed = compiled_from_linear(
            compiled,
            &[(LILY_ANE_SURFACE_DIR_INPUT, k, m), (LILY_ANE_SURFACE_DIR_OUTPUT, n, m)],
        )?;
        // SAFETY: `out_compiled` validated non-null.
        unsafe { write_out_compiled(out_compiled, boxed) };
        Ok(())
    })
}

/// # Safety
///
/// `weights_i4` must point to `n * k` bytes with values in `[-8, 7]`,
/// `scales_f32` to `scale_count` floats, `bias_f16` (if non-null) to `n` FP16
/// elements, and `out_compiled` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_compile_linear_int4(
    target_chip: u32,
    m: usize,
    k: usize,
    n: usize,
    weights_i4: *const i8,
    scales_f32: *const f32,
    scale_count: usize,
    bias_f16: *const u16,
    out_compiled: *mut *mut LilyAneCompiled,
) -> LilyAneStatus {
    run_status(|| {
        // SAFETY: initialize output slot before any validation errors.
        unsafe { init_out_ptr(out_compiled) }?;
        if m == 0 || k == 0 || n == 0 {
            return Err(FfiError::invalid("m, k, and n must be non-zero"));
        }
        if scale_count != 1 && scale_count != n {
            return Err(FfiError::invalid(format!(
                "scale_count {scale_count} must be 1 or n ({n})"
            )));
        }
        let w_len =
            n.checked_mul(k).ok_or_else(|| FfiError::invalid("n * k overflow"))?;
        // SAFETY: pointers and lengths validated above.
        let codes = unsafe { slice_from_raw(weights_i4, w_len, "weights_i4") }?;
        let scales = unsafe { slice_from_raw(scales_f32, scale_count, "scales_f32") }?;
        let bias = unsafe { opt_slice_from_raw(bias_f16, n, "bias_f16") }?;
        let compiled = compile_linear_int4(target_chip, m, k, n, codes, scales, bias)
            .map_err(map_compile_err)?;
        let boxed = compiled_from_linear(
            compiled,
            &[(LILY_ANE_SURFACE_DIR_INPUT, k, m), (LILY_ANE_SURFACE_DIR_OUTPUT, n, m)],
        )?;
        // SAFETY: `out_compiled` validated non-null.
        unsafe { write_out_compiled(out_compiled, boxed) };
        Ok(())
    })
}

/// # Safety
///
/// `gate`, `up`, and `down` must point to valid weight matrix descriptors with
/// live backing buffers, and `out_compiled` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_compile_swiglu_ffn(
    target_chip: u32,
    m: usize,
    hidden: usize,
    ff: usize,
    gate: *const LilyAneWeightMatrix,
    up: *const LilyAneWeightMatrix,
    down: *const LilyAneWeightMatrix,
    out_compiled: *mut *mut LilyAneCompiled,
) -> LilyAneStatus {
    run_status(|| {
        // SAFETY: initialize output slot before any validation errors.
        unsafe { init_out_ptr(out_compiled) }?;
        if m == 0 || hidden == 0 || ff == 0 {
            return Err(FfiError::invalid("m, hidden, and ff must be non-zero"));
        }
        // SAFETY: caller guarantees valid weight matrix descriptors and buffers.
        let gate_w = unsafe { convert_weight_matrix(gate, ff, hidden, "gate") }?;
        let up_w = unsafe { convert_weight_matrix(up, ff, hidden, "up") }?;
        let down_w = unsafe { convert_weight_matrix(down, hidden, ff, "down") }?;
        let compiled =
            compile_swiglu_ffn(target_chip, m, hidden, ff, gate_w, up_w, down_w)
                .map_err(map_compile_err)?;
        let boxed = compiled_from_subgraph(compiled)?;
        // SAFETY: `out_compiled` validated non-null.
        unsafe { write_out_compiled(out_compiled, boxed) };
        Ok(())
    })
}

/// # Safety
///
/// `gate`, `up`, and `down` must point to valid weight matrix descriptors with
/// live backing buffers, and `out_compiled` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_compile_geglu_ffn(
    target_chip: u32,
    m: usize,
    hidden: usize,
    ff: usize,
    gate: *const LilyAneWeightMatrix,
    up: *const LilyAneWeightMatrix,
    down: *const LilyAneWeightMatrix,
    out_compiled: *mut *mut LilyAneCompiled,
) -> LilyAneStatus {
    run_status(|| {
        // SAFETY: initialize output slot before any validation errors.
        unsafe { init_out_ptr(out_compiled) }?;
        if m == 0 || hidden == 0 || ff == 0 {
            return Err(FfiError::invalid("m, hidden, and ff must be non-zero"));
        }
        // SAFETY: caller guarantees valid weight matrix descriptors and buffers.
        let gate_w = unsafe { convert_weight_matrix(gate, ff, hidden, "gate") }?;
        let up_w = unsafe { convert_weight_matrix(up, ff, hidden, "up") }?;
        let down_w = unsafe { convert_weight_matrix(down, hidden, ff, "down") }?;
        let compiled =
            compile_geglu_ffn(target_chip, m, hidden, ff, gate_w, up_w, down_w)
                .map_err(map_compile_err)?;
        let boxed = compiled_from_subgraph(compiled)?;
        // SAFETY: `out_compiled` validated non-null.
        unsafe { write_out_compiled(out_compiled, boxed) };
        Ok(())
    })
}

/// # Safety
///
/// `up` and `down` must point to valid weight matrix descriptors with live
/// backing buffers, and `out_compiled` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_compile_gelu_mlp(
    target_chip: u32,
    m: usize,
    hidden: usize,
    ff: usize,
    up: *const LilyAneWeightMatrix,
    down: *const LilyAneWeightMatrix,
    out_compiled: *mut *mut LilyAneCompiled,
) -> LilyAneStatus {
    run_status(|| {
        // SAFETY: initialize output slot before any validation errors.
        unsafe { init_out_ptr(out_compiled) }?;
        if m == 0 || hidden == 0 || ff == 0 {
            return Err(FfiError::invalid("m, hidden, and ff must be non-zero"));
        }
        // SAFETY: caller guarantees valid weight matrix descriptors and buffers.
        let up_w = unsafe { convert_weight_matrix(up, ff, hidden, "up") }?;
        let down_w = unsafe { convert_weight_matrix(down, hidden, ff, "down") }?;
        let compiled =
            compile_gelu_mlp(target_chip, m, hidden, ff, hidden, up_w, down_w)
                .map_err(map_compile_err)?;
        let boxed = compiled_from_subgraph(compiled)?;
        // SAFETY: `out_compiled` validated non-null.
        unsafe { write_out_compiled(out_compiled, boxed) };
        Ok(())
    })
}

/// # Safety
///
/// If non-null, `compiled` must be a live handle returned by this crate and
/// `out_len` must be writable. The returned pointer stays valid until
/// [`lily_ane_compiled_destroy`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_compiled_hwx_data(
    compiled: *const LilyAneCompiled,
    out_len: *mut usize,
) -> *const u8 {
    run_value(ptr::null(), || {
        if compiled.is_null() {
            if !out_len.is_null() && out_len.is_aligned() {
                // SAFETY: checked non-null and aligned.
                unsafe {
                    *out_len = 0;
                }
            }
            return ptr::null();
        }
        // SAFETY: checked non-null; handle valid until `lily_ane_compiled_destroy`.
        let c = unsafe { &*compiled };
        if !out_len.is_null() && out_len.is_aligned() {
            // SAFETY: checked non-null and aligned.
            unsafe {
                *out_len = c.hwx.len();
            }
        }
        c.hwx.as_ptr()
    })
}

/// # Safety
///
/// If non-null, `compiled` must be a live handle returned by this crate.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_compiled_task_count(
    compiled: *const LilyAneCompiled,
) -> usize {
    run_value(0, || {
        if compiled.is_null() {
            return 0;
        }
        // SAFETY: checked non-null.
        unsafe { (*compiled).task_count }
    })
}

/// # Safety
///
/// If non-null, `compiled` must be a live handle returned by this crate.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_compiled_input_stride_bytes(
    compiled: *const LilyAneCompiled,
) -> usize {
    run_value(0, || {
        if compiled.is_null() {
            return 0;
        }
        // SAFETY: checked non-null.
        unsafe { (*compiled).input_stride_bytes }
    })
}

/// # Safety
///
/// If non-null, `compiled` must be a live handle returned by this crate.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_compiled_output_stride_bytes(
    compiled: *const LilyAneCompiled,
) -> usize {
    run_value(0, || {
        if compiled.is_null() {
            return 0;
        }
        // SAFETY: checked non-null.
        unsafe { (*compiled).output_stride_bytes }
    })
}

/// # Safety
///
/// If non-null, `compiled` must be a live handle returned by this crate.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_compiled_input_alloc_bytes(
    compiled: *const LilyAneCompiled,
) -> usize {
    run_value(0, || {
        if compiled.is_null() {
            return 0;
        }
        // SAFETY: checked non-null.
        unsafe { (*compiled).input_alloc_bytes }
    })
}

/// # Safety
///
/// If non-null, `compiled` must be a live handle returned by this crate.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_compiled_output_alloc_bytes(
    compiled: *const LilyAneCompiled,
) -> usize {
    run_value(0, || {
        if compiled.is_null() {
            return 0;
        }
        // SAFETY: checked non-null.
        unsafe { (*compiled).output_alloc_bytes }
    })
}

/// # Safety
///
/// `compiled` must be a live handle returned by this crate. If non-null,
/// `out_descs` must be writable for `capacity` entries and `out_count` must be
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_compiled_surface_descs(
    compiled: *const LilyAneCompiled,
    out_descs: *mut LilyAneSurfaceDesc,
    capacity: usize,
    out_count: *mut usize,
) -> LilyAneStatus {
    run_status(|| {
        if compiled.is_null() {
            return Err(FfiError::invalid("compiled handle is null"));
        }
        if out_descs.is_null() && out_count.is_null() {
            return Err(FfiError::invalid("both out_descs and out_count are null"));
        }
        if !out_count.is_null() {
            check_mut_ptr(out_count, "out_count")?;
        }
        // SAFETY: checked non-null.
        let c = unsafe { &*compiled };
        if !out_count.is_null() {
            // SAFETY: checked non-null and aligned.
            unsafe {
                *out_count = c.surfaces.len();
            }
        }
        if out_descs.is_null() {
            return Ok(());
        }
        if capacity < c.surfaces.len() {
            return Err(FfiError::buffer_too_small(format!(
                "surface desc capacity {capacity} < count {}",
                c.surfaces.len()
            )));
        }
        // SAFETY: validated non-null and capacity >= len.
        let dst =
            unsafe { slice_from_raw_mut(out_descs, c.surfaces.len(), "out_descs") }?;
        dst.copy_from_slice(&c.surfaces);
        Ok(())
    })
}

/// # Safety
///
/// `compiled` must be a live handle, `out_bytes` must be writable, and if
/// `external_surface_count > 0`, `external_surface_fds` must point to
/// `external_surface_count` readable `i32` entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_compiled_kernel_resident_bytes(
    compiled: *const LilyAneCompiled,
    external_surface_fds: *const i32,
    external_surface_count: usize,
    drops_replay_snapshot: u8,
    out_bytes: *mut usize,
) -> LilyAneStatus {
    run_status(|| {
        if compiled.is_null() {
            return Err(FfiError::invalid("compiled handle is null"));
        }
        check_mut_ptr(out_bytes, "out_bytes")?;
        // SAFETY: checked non-null and aligned.
        unsafe {
            *out_bytes = 0;
        }
        // SAFETY: checked non-null.
        let c = unsafe { &*compiled };
        let ext_fds = if external_surface_count > 0 {
            // SAFETY: caller guarantees `external_surface_count` readable fds.
            Some(unsafe {
                slice_from_raw(
                    external_surface_fds,
                    external_surface_count,
                    "external_surface_fds",
                )
            }?)
        } else {
            None
        };
        let sections = build_sections_from_hwx(&c.hwx).map_err(map_compile_err)?;
        let bytes = hwx_kernel_resident_bytes_with_options(
            &c.hwx,
            &sections,
            drops_replay_snapshot == 0,
            ext_fds,
        )
        .map_err(map_compile_err)?;
        // SAFETY: checked non-null.
        unsafe {
            *out_bytes = bytes;
        }
        Ok(())
    })
}

/// # Safety
///
/// If non-null, `compiled` must be a live handle returned by this crate and
/// must not be used or destroyed again after this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_compiled_destroy(compiled: *mut LilyAneCompiled) {
    if compiled.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer was produced by `Box::into_raw` in this crate.
        unsafe {
            drop(Box::from_raw(compiled));
        }
    }));
}

// ---------------------------------------------------------------------------
// ABI v3 Runtime: shared external surfaces, program loading & execution
// ---------------------------------------------------------------------------

/// # Safety
///
/// `device_path` must be a NUL-terminated C string and `out_surface` must be
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_shared_surface_create(
    device_path: *const c_char,
    size_bytes: usize,
    out_surface: *mut *mut LilyAneSharedSurface,
) -> LilyAneStatus {
    run_status(|| {
        // SAFETY: initialize output slot before any validation errors.
        unsafe { init_out_ptr(out_surface) }?;
        if size_bytes == 0 {
            return Err(FfiError::invalid("size_bytes must be non-zero"));
        }
        // SAFETY: validated non-null and NUL-terminated by caller.
        let path = unsafe { c_path_from_raw(device_path, "device_path") }?;
        let inner =
            AneH16SharedSurface::create(path, size_bytes).map_err(map_runtime_err)?;
        // SAFETY: `out_surface` validated non-null.
        unsafe {
            *out_surface = Box::into_raw(Box::new(LilyAneSharedSurface { inner }));
        }
        Ok(())
    })
}

/// # Safety
///
/// If non-null, `surface` must be a live handle returned by this crate.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_shared_surface_raw_fd(
    surface: *const LilyAneSharedSurface,
) -> i32 {
    run_value(-1, || {
        if surface.is_null() {
            return -1;
        }
        // SAFETY: checked non-null.
        unsafe { (*surface).inner.as_raw_fd() }
    })
}

/// # Safety
///
/// `surface` must be a live handle returned by this crate and `out_fd` must be
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_shared_surface_dup_fd(
    surface: *const LilyAneSharedSurface,
    out_fd: *mut i32,
) -> LilyAneStatus {
    run_status(|| {
        check_mut_ptr(out_fd, "out_fd")?;
        // SAFETY: checked non-null and aligned.
        unsafe {
            *out_fd = -1;
        }
        if surface.is_null() {
            return Err(FfiError::invalid("surface handle is null"));
        }
        // SAFETY: checked non-null.
        let fd =
            unsafe { (*surface).inner.dup_dmabuf_fd() }.map_err(map_runtime_err)?;
        // SAFETY: checked non-null.
        unsafe {
            *out_fd = fd.into_raw_fd();
        }
        Ok(())
    })
}

/// # Safety
///
/// If non-null, `surface` must be a live handle returned by this crate.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_shared_surface_byte_len(
    surface: *const LilyAneSharedSurface,
) -> usize {
    run_value(0, || {
        if surface.is_null() {
            return 0;
        }
        // SAFETY: checked non-null.
        unsafe { (*surface).inner.byte_len() }
    })
}

/// # Safety
///
/// If non-null, `surface` must be a live handle returned by this crate and must
/// not be used or destroyed again after this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_shared_surface_destroy(
    surface: *mut LilyAneSharedSurface,
) {
    if surface.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer was produced by `Box::into_raw` in this crate.
        unsafe {
            drop(Box::from_raw(surface));
        }
    }));
}

/// # Safety
///
/// `device_path` must be a NUL-terminated C string, `hwx_data` must point to
/// `hwx_len` readable bytes, `external_surface_fds` (when
/// `external_surface_count > 0`) must point to `external_surface_count` fds,
/// and `out_program` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_program_load(
    device_path: *const c_char,
    hwx_data: *const u8,
    hwx_len: usize,
    external_surface_fds: *const i32,
    external_surface_count: usize,
    out_program: *mut *mut LilyAneProgram,
) -> LilyAneStatus {
    run_status(|| {
        // SAFETY: initialize output slot before any validation errors.
        unsafe { init_out_ptr(out_program) }?;
        if hwx_len == 0 {
            return Err(FfiError::invalid("hwx_len must be non-zero"));
        }
        // SAFETY: pointers and lengths validated above.
        let path = unsafe { c_path_from_raw(device_path, "device_path") }?;
        let hwx = unsafe { slice_from_raw(hwx_data, hwx_len, "hwx_data") }?;
        let ext_fds = if external_surface_count > 0 {
            // SAFETY: caller guarantees `external_surface_count` readable fds.
            Some(unsafe {
                slice_from_raw(
                    external_surface_fds,
                    external_surface_count,
                    "external_surface_fds",
                )
            }?)
        } else {
            None
        };
        let inner =
            AneH16Program::load_with_external_surfaces(path, hwx, None, ext_fds)
                .map_err(map_runtime_err)?;
        let surf_count = inner.surfaces().len();
        let mappings = Mutex::new((0..surf_count).map(|_| None).collect());
        let tensor_descs = match parse_hwx_tensor_descs(hwx) {
            Some(parsed)
                if parsed.len() == surf_count
                    && parsed
                        .iter()
                        .zip(inner.surfaces())
                        .all(|(&(dir, _, _, _), s)| dir == s.direction) =>
            {
                parsed
                    .into_iter()
                    .map(|(_, stride, ch, w)| Some((stride, ch, w)))
                    .collect()
            }
            _ => vec![None; surf_count],
        };
        // SAFETY: `out_program` validated non-null.
        unsafe {
            *out_program = Box::into_raw(Box::new(LilyAneProgram {
                mappings,
                inner,
                tensor_descs,
            }));
        }
        Ok(())
    })
}

/// # Safety
///
/// If non-null, `program` must be a live handle returned by this crate.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_program_surface_count(
    program: *const LilyAneProgram,
) -> usize {
    run_value(0, || {
        if program.is_null() {
            return 0;
        }
        // SAFETY: checked non-null.
        unsafe { (*program).inner.surfaces().len() }
    })
}

/// # Safety
///
/// If non-null, `program` must be a live handle returned by this crate.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_program_kernel_resident_bytes(
    program: *const LilyAneProgram,
) -> usize {
    run_value(0, || {
        if program.is_null() {
            return 0;
        }
        // SAFETY: checked non-null.
        unsafe { (*program).inner.kernel_resident_bytes() }
    })
}

/// # Safety
///
/// `program` must be a live handle returned by this crate and `out_desc` must
/// be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_program_surface_desc(
    program: *const LilyAneProgram,
    surface_index: usize,
    out_desc: *mut LilyAneSurfaceDesc,
) -> LilyAneStatus {
    run_status(|| {
        if program.is_null() {
            return Err(FfiError::invalid("program handle is null"));
        }
        check_mut_ptr(out_desc, "out_desc")?;
        // SAFETY: checked non-null.
        let p = unsafe { &*program };
        let desc = *p.inner.surfaces().get(surface_index).ok_or_else(|| {
            FfiError::invalid(format!(
                "surface_index {surface_index} out of range ({})",
                p.inner.surfaces().len()
            ))
        })?;
        let (row_stride_bytes, channels, spatial_width) =
            p.tensor_descs.get(surface_index).copied().flatten().unwrap_or((0, 0, 0));
        let index = u32::try_from(desc.index)
            .map_err(|_| FfiError::invalid("surface index overflows u32"))?;
        // SAFETY: checked non-null.
        unsafe {
            *out_desc = LilyAneSurfaceDesc {
                index,
                direction: desc.direction,
                size_bytes: desc.size as u64,
                row_stride_bytes,
                channels,
                spatial_width,
            };
        }
        Ok(())
    })
}

/// # Safety
///
/// `program` must be a live handle returned by this crate and `out_fd` must be
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_program_export_dmabuf(
    program: *const LilyAneProgram,
    surface_index: usize,
    flags: u32,
    out_fd: *mut i32,
) -> LilyAneStatus {
    run_status(|| {
        check_mut_ptr(out_fd, "out_fd")?;
        // SAFETY: checked non-null and aligned.
        unsafe {
            *out_fd = -1;
        }
        if program.is_null() {
            return Err(FfiError::invalid("program handle is null"));
        }
        let allowed = DRM_CLOEXEC | DRM_RDWR;
        if (flags & !allowed) != 0 {
            return Err(FfiError::invalid(format!(
                "unsupported dma-buf export flags {flags:#x} (allowed: LILY_ANE_DMABUF_CLOEXEC | LILY_ANE_DMABUF_RDWR)"
            )));
        }
        let rdwr = (flags & DRM_RDWR) != 0;
        // SAFETY: checked non-null.
        let fd = unsafe { (*program).inner.export_surface_dmabuf(surface_index, rdwr) }
            .map_err(map_runtime_err)?;
        // SAFETY: checked non-null.
        unsafe {
            *out_fd = fd.into_raw_fd();
        }
        Ok(())
    })
}

/// # Safety
///
/// `program` must be a live handle returned by this crate (must not race with
/// [`lily_ane_program_destroy`]); `out_ptr` and `out_len` must be writable and
/// properly aligned. Access to the cached mapping vector is serialized via a
/// mutex. The returned pointer stays valid until [`lily_ane_program_destroy`].
/// Output surfaces are mapped `PROT_READ` only.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_program_mmap_surface(
    program: *mut LilyAneProgram,
    surface_index: usize,
    out_ptr: *mut *mut c_void,
    out_len: *mut usize,
) -> LilyAneStatus {
    run_status(|| {
        check_mut_ptr(out_ptr, "out_ptr")?;
        check_mut_ptr(out_len, "out_len")?;
        // SAFETY: checked non-null and aligned.
        unsafe {
            *out_ptr = ptr::null_mut();
            *out_len = 0;
        }
        if program.is_null() {
            return Err(FfiError::invalid("program handle is null"));
        }
        // SAFETY: shared reference only; mutation of `mappings` is synchronized
        // by its `Mutex`, preventing Rust aliasing UB on concurrent calls.
        let p = unsafe { &*program };
        let mut mappings = p.mappings.lock().unwrap_or_else(|e| e.into_inner());
        let mapping_count = mappings.len();
        let slot = mappings.get_mut(surface_index).ok_or_else(|| {
            FfiError::invalid(format!(
                "surface_index {surface_index} out of range ({mapping_count})"
            ))
        })?;
        if slot.is_none() {
            let mapping =
                p.inner.map_surface(surface_index).map_err(map_runtime_err)?;
            *slot = Some(mapping);
        }
        let Some(mapping) = slot.as_ref() else {
            return Err(FfiError::new(
                LilyAneStatus::ErrRuntime,
                "cached surface mapping unexpectedly absent",
            ));
        };
        // SAFETY: validated non-null and aligned. The mapping stays cached
        // inside `program` until `lily_ane_program_destroy`.
        unsafe {
            *out_ptr = mapping.as_non_null().as_ptr();
            *out_len = mapping.byte_len();
        }
        Ok(())
    })
}

/// # Safety
///
/// `program` must be a live handle returned by this crate with no conflicting
/// CPU writes/reads racing against hardware execution.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_program_exec_in_place(
    program: *const LilyAneProgram,
) -> LilyAneStatus {
    run_status(|| {
        if program.is_null() {
            return Err(FfiError::invalid("program handle is null"));
        }
        // SAFETY: checked non-null.
        unsafe { (*program).inner.exec_in_place() }.map_err(map_runtime_err)
    })
}

/// # Safety
///
/// `program` must be a live handle returned by this crate. If
/// `want_out_fence != 0`, `out_fence_fd` must be writable. If
/// `in_fence_fd >= 0`, it must be an open `sync_file` descriptor whose
/// ownership remains with the caller.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_program_exec_sync(
    program: *const LilyAneProgram,
    in_fence_fd: i32,
    want_out_fence: u8,
    out_fence_fd: *mut i32,
) -> LilyAneStatus {
    run_status(|| {
        if !out_fence_fd.is_null() {
            check_mut_ptr(out_fence_fd, "out_fence_fd")?;
            // SAFETY: checked non-null and aligned.
            unsafe {
                *out_fence_fd = -1;
            }
        }
        if program.is_null() {
            return Err(FfiError::invalid("program handle is null"));
        }
        if want_out_fence != 0 && out_fence_fd.is_null() {
            return Err(FfiError::invalid(
                "out_fence_fd must be non-null when want_out_fence != 0",
            ));
        }
        let borrowed_in = if in_fence_fd >= 0 {
            // SAFETY: caller retains ownership of `in_fence_fd`; duplicating via
            // `F_DUPFD_CLOEXEC` ensures our `OwnedFd` closes only our copy.
            let dup = unsafe { libc::fcntl(in_fence_fd, libc::F_DUPFD_CLOEXEC, 0) };
            if dup < 0 {
                return Err(FfiError::io(format!(
                    "fcntl(F_DUPFD_CLOEXEC) on in_fence_fd {in_fence_fd}: {}",
                    std::io::Error::last_os_error()
                )));
            }
            // SAFETY: `dup >= 0` is a fresh fd owned exclusively by this call.
            Some(unsafe { OwnedFd::from_raw_fd(dup) })
        } else {
            None
        };
        // SAFETY: checked non-null.
        let out = unsafe {
            (*program).inner.exec_sync(borrowed_in.as_ref(), want_out_fence != 0)
        }
        .map_err(map_runtime_err)?;
        if want_out_fence != 0 {
            // SAFETY: validated non-null and aligned when `want_out_fence != 0`.
            unsafe {
                *out_fence_fd = out.map_or(-1, IntoRawFd::into_raw_fd);
            }
        }
        Ok(())
    })
}

/// # Safety
///
/// If non-null, `program` must be a live handle returned by this crate and must
/// not be used or destroyed again after this call. Any surface pointers returned
/// by [`lily_ane_program_mmap_surface`] become invalid after this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lily_ane_program_destroy(program: *mut LilyAneProgram) {
    if program.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer was produced by `Box::into_raw` in this crate.
        unsafe {
            drop(Box::from_raw(program));
        }
    }));
}

// ---------------------------------------------------------------------------
// Linux sync_file helpers
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn lily_ane_sync_file_wait(fd: i32, timeout_ms: i32) -> LilyAneStatus {
    run_status(|| {
        if fd < 0 {
            return Err(FfiError::invalid(format!("invalid sync_file fd {fd}")));
        }
        // SAFETY: caller retains ownership of `fd`; duplicating via
        // `F_DUPFD_CLOEXEC` ensures our `OwnedFd` owns a real duplicate rather
        // than aliasing the caller's raw descriptor.
        let dup = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
        if dup < 0 {
            return Err(FfiError::io(format!(
                "fcntl(F_DUPFD_CLOEXEC) on sync_file fd {fd}: {}",
                std::io::Error::last_os_error()
            )));
        }
        // SAFETY: `dup >= 0` is a fresh fd owned exclusively by this call.
        let dup_fd = unsafe { OwnedFd::from_raw_fd(dup) };
        sync_file_wait_and_check(&dup_fd, timeout_ms).map_err(map_runtime_err)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn lily_ane_sync_file_is_signaled(fd: i32) -> c_int {
    run_value(0, || {
        if fd < 0 {
            return 0;
        }
        let mut pfd = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
        loop {
            // SAFETY: valid `pollfd` passed to `poll(2)` with zero timeout;
            // `poll` does not take ownership of `fd`.
            let rc = unsafe { libc::poll(&mut pfd, 1, 0) };
            if rc < 0 {
                if std::io::Error::last_os_error().kind()
                    == std::io::ErrorKind::Interrupted
                {
                    continue;
                }
                return 0;
            }
            return c_int::from(
                rc > 0
                    && (pfd.revents & libc::POLLIN) != 0
                    && (pfd.revents & (libc::POLLERR | libc::POLLNVAL)) == 0,
            );
        }
    })
}

#[cfg(test)]
#[path = "../tests/unit/lib.rs"]
mod tests;
