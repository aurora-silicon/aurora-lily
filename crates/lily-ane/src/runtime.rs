//! Linux Apple Neural Engine (`accel/ane`) userspace client.
//!
//! Talks directly to `/dev/accel/accel*` via the in-tree `include/uapi/drm/ane_accel.h`
//! ioctls without any external runtime dependency:
//!
//! - **Device discovery** ([`probe_devices`]): scans `/dev/accel/accel*`, checks
//!   `DRM_IOCTL_VERSION` for the `"ane"` driver, and reads `DRM_IOCTL_ANE_GET_CAPS`
//!   so all chip capabilities come from the kernel rather than model gates.
//! - **ABI v3 (H15 / H16 / H17: M3, M4, M5)** ([`AneH16Program`]): derives the four
//!   host-built LOAD sections from a compiled `.hwx` container ([`build_sections_from_hwx`]),
//!   loads the program (`DRM_IOCTL_ANE_H16_LOAD`), maps its input/output surfaces into
//!   the process (`DRM_ANE_H16_MMAP_OFFSET`), and executes either in-place
//!   (`DRM_ANE_H16_EXEC_IN_PLACE`) or via copy buffers. Because `ane_h16_mmap` inserts
//!   normal kernel pages (`vm_insert_pages` without `VM_IO`/`VM_PFNMAP`), mapped
//!   surfaces can also be tested for zero-copy Borealis import via
//!   `VK_EXT_external_memory_host` alongside future `dma-buf` / `drm_syncobj` paths.
//! - **ABI v1 (H13: M1 family)** ([`AneV1Device`]): allocates and maps `ANE_BO_INIT`
//!   buffers so probes can test buffer sharing behaviour directly on M1 hardware.

use std::collections::BTreeSet;
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io::ErrorKind;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};

// ---------------------------------------------------------------------------
// Linux DRM / accel/ane UAPI definitions (include/uapi/drm/ane_accel.h)
// ---------------------------------------------------------------------------

pub const DRM_ANE_ABI_V1: u32 = 1;
pub const DRM_ANE_ABI_V2: u32 = 2;
pub const DRM_ANE_ABI_V3: u32 = 3;

pub const DRM_ANE_CHIP_H13: u32 = 13;
pub const DRM_ANE_CHIP_H14: u32 = 14;
pub const DRM_ANE_CHIP_H15: u32 = 15;
pub const DRM_ANE_CHIP_H16: u32 = 16;
pub const DRM_ANE_CHIP_H17: u32 = 17;

pub const DRM_ANE_TILE_COUNT: usize = 0x20;
pub const DRM_ANE_H16_SURFACES: usize = 4;
pub const DRM_ANE_H16_SURFACES_MAX: usize = 16;
pub const DRM_ANE_H16_SURFACES_EXT: usize =
    DRM_ANE_H16_SURFACES_MAX - DRM_ANE_H16_SURFACES;

pub const DRM_ANE_H16_SECTION_GENERIC: u32 = 1;
pub const DRM_ANE_H16_SECTION_OPERATION: u32 = 2;
pub const DRM_ANE_H16_SECTION_PROCEDURE: u32 = 3;
pub const DRM_ANE_H16_SECTION_TEXT_PROPERTIES: u32 = 4;
pub const DRM_ANE_H16_SECTIONS: u32 = 4;

pub const DRM_ANE_H16_SECTION_MIN: usize = 0x28;
pub const DRM_ANE_H16_SECTION_MAX: usize = 0x10000;

pub const DRM_ANE_H16_RESOURCE_KERNEL: u32 = 1007;

/// Surface direction reported by `DRM_IOCTL_ANE_H16_LOAD`.
pub const SURFACE_DIR_INPUT: u32 = 1;
pub const SURFACE_DIR_OUTPUT: u32 = 2;

/// `DrmAneH16Load::flags` bit: allow engine-reported surface/output counts (> 4).
pub const DRM_ANE_H16_LOAD_SURFACES: u32 = 1 << 0;
/// `DrmAneH16Load::flags` bit: bind caller-supplied session-scoped `dma-buf`
/// surfaces (`DRM_ANE_CAP_H16_EXTERNAL_SURFACES`).
pub const DRM_ANE_H16_LOAD_EXTERNAL_SURFACES: u32 = 1 << 1;

/// Run `H16_EXEC` in place on the program's mapped surfaces with no host copy.
pub const DRM_ANE_H16_EXEC_IN_PLACE: u32 = 1 << 0;
/// Return an output `sync_file` fd from `DRM_IOCTL_ANE_H16_EXEC_SYNC`.
pub const DRM_ANE_H16_EXEC_SYNC_OUT_FENCE: u32 = 1 << 1;
/// Return an output `sync_file` fd from `DRM_IOCTL_ANE_SUBMIT_SYNC`.
pub const DRM_ANE_SUBMIT_SYNC_OUT_FENCE: u32 = 1 << 0;

/// `DrmAneGetCaps::cap_flags` bit: ABI v3 kernel frees the imported HWX
/// replay snapshot before `DRM_IOCTL_ANE_H16_LOAD` returns.
pub const DRM_ANE_CAP_H16_NO_REPLAY_SNAPSHOT: u64 = 1 << 0;
/// `DrmAneGetCaps::cap_flags` bit: ABI v3 kernel supports
/// `DRM_IOCTL_ANE_H16_SURFACE_CREATE` and binding external session-scoped
/// `dma-buf` surfaces in `DRM_IOCTL_ANE_H16_LOAD`.
pub const DRM_ANE_CAP_H16_EXTERNAL_SURFACES: u64 = 1 << 1;

/// Alignment granularity of H16/H17 DART-mapped surfaces (16 KiB).
pub const H16_SURFACE_ALIGN: usize = 16384;

/// Per-program 2 MiB `EXPP` process pool reserved by H16/H17 firmware at
/// `CREATE` and freed at `TERMINATE` (`drivers/accel/ane/ane_h16_program.c`).
pub const H16_EXPP_POOL_BYTES: usize = 2 << 20;

/// DRM PRIME / dma-buf export flags (`include/uapi/drm/drm.h`).
pub const DRM_CLOEXEC: u32 = libc::O_CLOEXEC as u32;
pub const DRM_RDWR: u32 = libc::O_RDWR as u32;

const DRM_IOCTL_BASE: u64 = b'd' as u64;
const DRM_COMMAND_BASE: u64 = 0x40;
const IOC_WRITE: u64 = 1;
const IOC_READ: u64 = 2;
const IOC_RW: u64 = IOC_READ | IOC_WRITE;

const DRM_PRIME_HANDLE_TO_FD: u64 = 0x2d;
const DRM_PRIME_FD_TO_HANDLE: u64 = 0x2e;

const CMD_GET_CAPS: u64 = 0x00;
const CMD_BO_INIT: u64 = 0x01;
const CMD_BO_FREE: u64 = 0x02;
const CMD_SUBMIT: u64 = 0x03;
const CMD_H16_LOAD: u64 = 0x07;
const CMD_H16_EXEC: u64 = 0x08;
const CMD_H16_EXPORT_DMABUF: u64 = 0x09;
const CMD_H16_EXEC_SYNC: u64 = 0x0a;
const CMD_SUBMIT_SYNC: u64 = 0x0b;
const CMD_H16_SURFACE_CREATE: u64 = 0x0c;

const fn ioc(dir: u64, ty: u64, nr: u64, size: usize) -> u64 {
    (dir << 30) | ((size as u64) << 16) | (ty << 8) | nr
}

const fn drm_ioc(dir: u64, cmd: u64, size: usize) -> u64 {
    ioc(dir, DRM_IOCTL_BASE, DRM_COMMAND_BASE + cmd, size)
}

/// `mmap()` offset of surface `index` of a loaded ABI v3 program.
pub const fn h16_mmap_offset(index: usize) -> u64 {
    ((index as u64) + 1) << 32
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct DrmVersion {
    version_major: i32,
    version_minor: i32,
    version_patchlevel: i32,
    name_len: usize,
    name: *mut u8,
    date_len: usize,
    date: *mut u8,
    desc_len: usize,
    desc: *mut u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmAneGetCaps {
    pub flags: u32,
    pub size: u32,
    pub abi_version: u32,
    pub chip_family: u32,
    pub section_size: u32,
    pub bind_size: u32,
    pub exec_io_size: u32,
    pub pad: u32,
    pub h16_max_surfaces: u32,
    pub h16_max_outputs: u32,
    pub cap_flags: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmAneBoInit {
    pub handle: u32,
    pub pad: u32,
    pub size: u64,
    pub offset: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmAneBoFree {
    pub handle: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmAneH16Section {
    pub kind: u32,
    pub size: u32,
    pub data_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmAneH16Load {
    pub hwx_ptr: u64,
    pub hwx_size: u64,
    pub sections_ptr: u64,
    pub section_count: u32,
    pub flags: u32,
    pub surface_count: u32,
    pub bank_count: u8,
    pub reserved: [u8; 3],
    pub surface_size: [u64; DRM_ANE_H16_SURFACES],
    pub surface_direction: [u32; DRM_ANE_H16_SURFACES],
    pub ext_surface_size: [u64; DRM_ANE_H16_SURFACES_EXT],
    pub ext_surface_direction: [u32; DRM_ANE_H16_SURFACES_EXT],
    pub external_surfaces_ptr: u64,
    pub external_surface_count: u32,
    pub external_pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmAneH16SurfaceCreate {
    pub size: u64,
    pub flags: u32,
    pub fd: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmAneH16Buffer {
    pub ptr: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmAneH16Exec {
    pub buffers_ptr: u64,
    pub count: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmAneH16ExportDmabuf {
    pub index: u32,
    pub flags: u32,
    pub fd: i32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmAneH16ExecSync {
    pub buffers_ptr: u64,
    pub count: u32,
    pub flags: u32,
    pub in_fence_fd: i32,
    pub out_fence_fd: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmPrimeHandle {
    pub handle: u32,
    pub flags: u32,
    pub fd: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmAneSubmit {
    pub tsk_size: u64,
    pub td_count: u32,
    pub td_size: u32,
    pub handles: [u32; DRM_ANE_TILE_COUNT],
    pub btsp_handle: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmAneSubmitSync {
    pub submit: DrmAneSubmit,
    pub flags: u32,
    pub in_fence_fd: i32,
    pub out_fence_fd: i32,
    pub pad: u32,
}

// Verify UAPI struct sizes match include/uapi/drm/ane_accel.h and drm.h on 64-bit Linux.
const _: () = {
    assert!(size_of::<DrmAneGetCaps>() == 48);
    assert!(std::mem::offset_of!(DrmAneGetCaps, h16_max_surfaces) == 32);
    assert!(std::mem::offset_of!(DrmAneGetCaps, cap_flags) == 40);
    assert!(size_of::<DrmAneBoInit>() == 24);
    assert!(size_of::<DrmAneBoFree>() == 8);
    assert!(size_of::<DrmAneH16Section>() == 16);
    assert!(size_of::<DrmAneH16Load>() == 248);
    assert!(std::mem::offset_of!(DrmAneH16Load, ext_surface_size) == 88);
    assert!(std::mem::offset_of!(DrmAneH16Load, external_surfaces_ptr) == 232);
    assert!(std::mem::offset_of!(DrmAneH16Load, external_surface_count) == 240);
    assert!(std::mem::offset_of!(DrmAneH16Load, external_pad) == 244);
    assert!(size_of::<DrmAneH16SurfaceCreate>() == 16);
    assert!(size_of::<DrmAneH16Buffer>() == 16);
    assert!(size_of::<DrmAneH16Exec>() == 16);
    assert!(size_of::<DrmAneH16ExportDmabuf>() == 16);
    assert!(size_of::<DrmAneH16ExecSync>() == 24);
    assert!(size_of::<DrmPrimeHandle>() == 12);
    assert!(size_of::<DrmAneSubmit>() == 152);
    assert!(size_of::<DrmAneSubmitSync>() == 168);
};

const IOCTL_DRM_VERSION: u64 =
    ioc(IOC_RW, DRM_IOCTL_BASE, 0x00, size_of::<DrmVersion>());
const IOCTL_DRM_PRIME_HANDLE_TO_FD: u64 =
    ioc(IOC_RW, DRM_IOCTL_BASE, DRM_PRIME_HANDLE_TO_FD, size_of::<DrmPrimeHandle>());
const IOCTL_DRM_PRIME_FD_TO_HANDLE: u64 =
    ioc(IOC_RW, DRM_IOCTL_BASE, DRM_PRIME_FD_TO_HANDLE, size_of::<DrmPrimeHandle>());
const IOCTL_ANE_GET_CAPS: u64 =
    drm_ioc(IOC_RW, CMD_GET_CAPS, size_of::<DrmAneGetCaps>());
const IOCTL_ANE_GET_CAPS_V3_M3: u64 =
    drm_ioc(IOC_RW, CMD_GET_CAPS, std::mem::offset_of!(DrmAneGetCaps, cap_flags));
const IOCTL_ANE_GET_CAPS_V1: u64 = drm_ioc(
    IOC_RW,
    CMD_GET_CAPS,
    std::mem::offset_of!(DrmAneGetCaps, h16_max_surfaces),
);
const IOCTL_ANE_BO_INIT: u64 = drm_ioc(IOC_RW, CMD_BO_INIT, size_of::<DrmAneBoInit>());
const IOCTL_ANE_BO_FREE: u64 = drm_ioc(IOC_RW, CMD_BO_FREE, size_of::<DrmAneBoFree>());
const IOCTL_ANE_SUBMIT: u64 = drm_ioc(IOC_RW, CMD_SUBMIT, size_of::<DrmAneSubmit>());
const IOCTL_ANE_H16_LOAD: u64 =
    drm_ioc(IOC_RW, CMD_H16_LOAD, size_of::<DrmAneH16Load>());
const IOCTL_ANE_H16_LOAD_LEGACY: u64 = drm_ioc(
    IOC_RW,
    CMD_H16_LOAD,
    std::mem::offset_of!(DrmAneH16Load, external_surfaces_ptr),
);
const IOCTL_ANE_H16_LOAD_V1: u64 = drm_ioc(
    IOC_RW,
    CMD_H16_LOAD,
    std::mem::offset_of!(DrmAneH16Load, ext_surface_size),
);
const IOCTL_ANE_H16_EXEC: u64 =
    drm_ioc(IOC_WRITE, CMD_H16_EXEC, size_of::<DrmAneH16Exec>());
const IOCTL_ANE_H16_EXPORT_DMABUF: u64 =
    drm_ioc(IOC_RW, CMD_H16_EXPORT_DMABUF, size_of::<DrmAneH16ExportDmabuf>());
const IOCTL_ANE_H16_EXEC_SYNC: u64 =
    drm_ioc(IOC_RW, CMD_H16_EXEC_SYNC, size_of::<DrmAneH16ExecSync>());
const IOCTL_ANE_SUBMIT_SYNC: u64 =
    drm_ioc(IOC_RW, CMD_SUBMIT_SYNC, size_of::<DrmAneSubmitSync>());
const IOCTL_ANE_H16_SURFACE_CREATE: u64 =
    drm_ioc(IOC_RW, CMD_H16_SURFACE_CREATE, size_of::<DrmAneH16SurfaceCreate>());

fn ioctl_ptr<T>(fd: i32, req: u64, arg: &mut T) -> Result<()> {
    // SAFETY: `fd` is an open accel node and `arg` matches the kernel UAPI struct for `req`.
    let rc = unsafe {
        libc::ioctl(fd, req as libc::Ioctl, (arg as *mut T).cast::<c_void>())
    };
    if rc < 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(())
}

/// Total wait budget when retrying `mmap()` after `-EAGAIN` (async engine wake,
/// system sleep transition, or transient lock contention in `ane_h16_mmap`).
const H16_MMAP_EAGAIN_TIMEOUT: Duration = Duration::from_secs(5);
const H16_MMAP_EAGAIN_INITIAL_BACKOFF: Duration = Duration::from_millis(1);
const H16_MMAP_EAGAIN_MAX_BACKOFF: Duration = Duration::from_millis(10);

fn retry_mmap_on_eagain<T, F>(
    timeout: Duration,
    initial_backoff: Duration,
    max_backoff: Duration,
    mut attempt: F,
) -> std::io::Result<T>
where
    F: FnMut() -> std::io::Result<T>,
{
    let deadline = Instant::now() + timeout;
    let mut backoff = initial_backoff.max(Duration::from_micros(1));
    let cap = max_backoff.max(backoff);

    loop {
        match attempt() {
            Ok(val) => return Ok(val),
            Err(err) if err.kind() == ErrorKind::Interrupted => {
                if Instant::now() >= deadline {
                    return Err(err);
                }
            }
            Err(err) if err.kind() == ErrorKind::WouldBlock => {
                let now = Instant::now();
                if now >= deadline {
                    return Err(err);
                }
                let remaining = deadline.saturating_duration_since(now);
                std::thread::sleep(backoff.min(remaining));
                backoff = backoff.saturating_mul(2).min(cap);
            }
            Err(err) => return Err(err),
        }
    }
}

fn page_size() -> Result<usize> {
    // SAFETY: sysconf has no preconditions.
    let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    ensure!(ps > 0, "invalid system page size {ps}");
    Ok(ps as usize)
}

// ---------------------------------------------------------------------------
// Device discovery
// ---------------------------------------------------------------------------

/// Metadata reported by an open `/dev/accel/accel*` node running the `"ane"` driver.
#[derive(Clone, Debug)]
pub struct AneDeviceInfo {
    pub path: PathBuf,
    pub driver_name: String,
    pub driver_desc: String,
    pub drm_major: i32,
    pub drm_minor: i32,
    pub abi_version: u32,
    pub chip_family: u32,
    pub cap_flags: u64,
    pub wedged: Option<bool>,
}

impl AneDeviceInfo {
    /// Human-readable chip family label derived from `GET_CAPS.chip_family`.
    pub fn chip_name(&self) -> String {
        format!("H{}", self.chip_family)
    }

    /// Whether this node supports ABI v3 in-place surface mappings (`DRM_ANE_H16_MMAP_OFFSET`).
    pub fn supports_h16_in_place(&self) -> bool {
        self.abi_version == DRM_ANE_ABI_V3 && self.drm_minor >= 1
    }

    /// Whether this node supports ABI v3 dma-buf surface export and fenced execution
    /// (`DRM_IOCTL_ANE_H16_EXPORT_DMABUF`, `DRM_IOCTL_ANE_H16_EXEC_SYNC`).
    pub fn supports_h16_dmabuf_sync(&self) -> bool {
        self.abi_version == DRM_ANE_ABI_V3 && self.drm_minor >= 2
    }

    /// Whether this ABI v3 node advertises `DRM_ANE_CAP_H16_NO_REPLAY_SNAPSHOT`,
    /// releasing the imported HWX snapshot copy before `DRM_IOCTL_ANE_H16_LOAD`
    /// returns while keeping only the DART-mapped segments, aux buffers, and
    /// EXPP pool resident.
    pub fn drops_h16_replay_snapshot(&self) -> bool {
        self.abi_version == DRM_ANE_ABI_V3
            && (self.cap_flags & DRM_ANE_CAP_H16_NO_REPLAY_SNAPSHOT) != 0
    }

    /// Whether this ABI v3 node advertises `DRM_ANE_CAP_H16_EXTERNAL_SURFACES`,
    /// supporting `DRM_IOCTL_ANE_H16_SURFACE_CREATE` and binding external
    /// session-scoped `dma-buf` surfaces in `DRM_IOCTL_ANE_H16_LOAD`.
    pub fn supports_h16_external_surfaces(&self) -> bool {
        self.abi_version == DRM_ANE_ABI_V3
            && (self.cap_flags & DRM_ANE_CAP_H16_EXTERNAL_SURFACES) != 0
    }

    /// Whether this node supports ABI v1 GEM PRIME dma-buf sharing and fenced submission
    /// (`DRM_IOCTL_PRIME_*`, `DRM_IOCTL_ANE_SUBMIT_SYNC`).
    pub fn supports_v1_dmabuf_sync(&self) -> bool {
        self.abi_version == DRM_ANE_ABI_V1 && self.drm_minor >= 1
    }
}

/// Blocks up to `timeout_ms` milliseconds for a Linux `sync_file` fence fd to signal.
pub fn wait_sync_file(fd: &OwnedFd, timeout_ms: i32) -> Result<()> {
    let mut pfd = libc::pollfd { fd: fd.as_raw_fd(), events: libc::POLLIN, revents: 0 };
    loop {
        // SAFETY: `pfd` points to a single valid `pollfd` describing an open `sync_file`.
        let rc = unsafe { libc::poll(&raw mut pfd, 1, timeout_ms) };
        if rc > 0 {
            ensure!(
                (pfd.revents & (libc::POLLERR | libc::POLLNVAL)) == 0,
                "sync_file poll reported error revents {:#x}",
                pfd.revents
            );
            return Ok(());
        }
        if rc == 0 {
            bail!("timed out after {timeout_ms} ms waiting for sync_file fence");
        }
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        return Err(err).context("poll(sync_file)");
    }
}

fn query_drm_version(fd: i32) -> Result<(String, String, i32, i32)> {
    let mut probe = DrmVersion::default();
    ioctl_ptr(fd, IOCTL_DRM_VERSION, &mut probe)
        .context("DRM_IOCTL_VERSION (size probe)")?;
    let mut name = vec![0u8; probe.name_len];
    let mut date = vec![0u8; probe.date_len];
    let mut desc = vec![0u8; probe.desc_len];
    let mut v = DrmVersion {
        name_len: name.len(),
        name: name.as_mut_ptr(),
        date_len: date.len(),
        date: date.as_mut_ptr(),
        desc_len: desc.len(),
        desc: desc.as_mut_ptr(),
        ..DrmVersion::default()
    };
    ioctl_ptr(fd, IOCTL_DRM_VERSION, &mut v).context("DRM_IOCTL_VERSION")?;
    let to_str = |buf: &[u8], len: usize| {
        let slice = &buf[..len.min(buf.len())];
        let nul = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
        String::from_utf8_lossy(&slice[..nul]).into_owned()
    };
    Ok((
        to_str(&name, v.name_len),
        to_str(&desc, v.desc_len),
        v.version_major,
        v.version_minor,
    ))
}

fn read_wedged(path: &Path) -> Option<bool> {
    let node = path.file_name()?.to_str()?;
    let sysfs = PathBuf::from("/sys/class/accel").join(node).join("device/wedged");
    let text = std::fs::read_to_string(sysfs).ok()?;
    match text.trim() {
        "0" => Some(false),
        "1" => Some(true),
        _ => None,
    }
}

fn effective_cap_flags(caps: &DrmAneGetCaps) -> u64 {
    let end = std::mem::offset_of!(DrmAneGetCaps, cap_flags) + size_of::<u64>();
    if (caps.size as usize) >= end { caps.cap_flags } else { 0 }
}

/// Calls `DRM_IOCTL_ANE_GET_CAPS` with backwards-compatible size fallback.
///
/// Linux `drm_ioctl()` dispatches on `_IOC_NR(cmd)` alone and copies
/// `in_size`/`out_size` while leaving driver-unwritten tail bytes zeroed, so
/// the 48-byte ioctl works directly against older 40-byte and 32-byte kernels.
/// If a driver or wrapper enforces `_IOC_SIZE` strictly (`ENOTTY`/`EINVAL`),
/// retry with the legacy 40-byte and 32-byte ioctl encodings so older kernels
/// keep working seamlessly.
fn query_ane_caps(fd: i32) -> Result<DrmAneGetCaps> {
    let reqs = [IOCTL_ANE_GET_CAPS, IOCTL_ANE_GET_CAPS_V3_M3, IOCTL_ANE_GET_CAPS_V1];
    let mut last_err = None;
    for (idx, &req) in reqs.iter().enumerate() {
        let mut caps = DrmAneGetCaps::default();
        match ioctl_ptr(fd, req, &mut caps) {
            Ok(()) => return Ok(caps),
            Err(err) => {
                let raw = err
                    .downcast_ref::<std::io::Error>()
                    .and_then(std::io::Error::raw_os_error);
                if idx + 1 < reqs.len()
                    && matches!(raw, Some(libc::ENOTTY) | Some(libc::EINVAL))
                {
                    last_err = Some(err);
                    continue;
                }
                return Err(err);
            }
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow!("DRM_IOCTL_ANE_GET_CAPS failed")))
}

/// Queries a single `/dev/accel/accel*` device node. Returns `Ok(None)` if it is
/// a non-ANE accel device.
pub fn probe_device(path: &Path) -> Result<Option<AneDeviceInfo>> {
    Ok(probe_device_with_caps(path)?.map(|(info, _)| info))
}

fn probe_device_with_caps(
    path: &Path,
) -> Result<Option<(AneDeviceInfo, DrmAneGetCaps)>> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .with_context(|| format!("opening {}", path.display()))?;
    let fd = file.as_raw_fd();
    let (driver_name, driver_desc, drm_major, drm_minor) = query_drm_version(fd)?;
    if driver_name != "ane" {
        return Ok(None);
    }
    let caps = query_ane_caps(fd)
        .with_context(|| format!("DRM_IOCTL_ANE_GET_CAPS on {}", path.display()))?;
    let info = AneDeviceInfo {
        path: path.to_path_buf(),
        driver_name,
        driver_desc,
        drm_major,
        drm_minor,
        abi_version: caps.abi_version,
        chip_family: caps.chip_family,
        cap_flags: effective_cap_flags(&caps),
        wedged: read_wedged(path),
    };
    Ok(Some((info, caps)))
}

/// Scans `/dev/accel/accel*` and returns every node driven by the `"ane"` DRM driver.
pub fn probe_devices() -> Result<Vec<AneDeviceInfo>> {
    let dir = Path::new("/dev/accel");
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .context("reading /dev/accel")?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("accel"))
        })
        .collect();
    paths.sort();

    let mut out = Vec::new();
    for path in paths {
        if let Ok(Some(info)) = probe_device(&path) {
            out.push(info);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// HWX parser & host-built LOAD section builder (ABI v3)
// ---------------------------------------------------------------------------

const HWX_MAGIC: u32 = 0xbeefface;
const HWX_CPU_TYPE: u32 = 0x80;
const HWX_FILE_TYPE: u32 = 2;
const HWX_FLAGS: u32 = 0x200000;
const HWX_LC_SEGMENT_64: u32 = 0x19;
const HWX_LC_DESCRIPTOR: u32 = 4;
const HWX_PROLOGUE_BYTES: usize = 16;
const HWX_TASK_ALIGN: usize = 16;

/// The four host-built LOAD sections required by `DRM_IOCTL_ANE_H16_LOAD`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HwxSections {
    pub generic: Vec<u8>,
    pub operation: Vec<u8>,
    pub procedure: Vec<u8>,
    pub text_properties: Vec<u8>,
}

impl HwxSections {
    /// Loads the four canonical section binaries (`generic.bin`, `operation.bin`,
    /// `procedure.bin`, `text-properties.bin`) from `dir`.
    pub fn load_dir(dir: &Path) -> Result<Self> {
        let read = |name: &str| -> Result<Vec<u8>> {
            let p = dir.join(name);
            let bytes = std::fs::read(&p)
                .with_context(|| format!("reading {}", p.display()))?;
            ensure!(
                (DRM_ANE_H16_SECTION_MIN..=DRM_ANE_H16_SECTION_MAX)
                    .contains(&bytes.len())
                    && bytes.len().is_multiple_of(4),
                "{} size {} outside valid ABI v3 section bounds",
                p.display(),
                bytes.len()
            );
            Ok(bytes)
        };
        Ok(Self {
            generic: read("generic.bin")?,
            operation: read("operation.bin")?,
            procedure: read("procedure.bin")?,
            text_properties: read("text-properties.bin")?,
        })
    }
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32> {
    let slice = buf
        .get(off..off + 4)
        .ok_or_else(|| anyhow!("HWX truncated reading u32 at {off:#x}"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(buf: &[u8], off: usize) -> Result<u64> {
    let slice = buf
        .get(off..off + 8)
        .ok_or_else(|| anyhow!("HWX truncated reading u64 at {off:#x}"))?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn put_u32_le(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_u64_le(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

fn read_fixed_ascii(buf: &[u8], off: usize, width: usize) -> Result<&str> {
    let raw = buf
        .get(off..off + width)
        .ok_or_else(|| anyhow!("fixed ASCII string at {off:#x} exceeds HWX size"))?;
    let nul = raw
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| anyhow!("missing NUL terminator in fixed string at {off:#x}"))?;
    std::str::from_utf8(&raw[..nul]).context("non-UTF-8 segment/section name in HWX")
}

/// Returns the expected `chip_family` (`DRM_ANE_CHIP_H15` / `H16` / `H17`)
/// declared by an HWX header's CPU subtype field.
pub fn hwx_chip_family(hwx: &[u8]) -> Result<u32> {
    ensure!(hwx.len() >= 32, "HWX file truncated ({} < 32 bytes)", hwx.len());
    match read_u32_le(hwx, 8)? {
        6 => Ok(DRM_ANE_CHIP_H15),
        7 => Ok(DRM_ANE_CHIP_H16),
        9 => Ok(DRM_ANE_CHIP_H17),
        other => bail!("unsupported HWX CPU subtype {other}"),
    }
}

/// Derives the four host-built LOAD sections (`GENERIC`, `OPERATION`, `PROCEDURE`,
/// `TEXT_PROPERTIES`) deterministically from an `.hwx` container.
///
/// Mirrors `vane`'s `BuildSectionsFromHWX` so `lily` can load compiled `.hwx`
/// programs directly without external helper files.
pub fn build_sections_from_hwx(hwx: &[u8]) -> Result<HwxSections> {
    ensure!(hwx.len() >= 32, "HWX too small ({} < 32 bytes)", hwx.len());
    let magic = read_u32_le(hwx, 0x00)?;
    let cpu_type = read_u32_le(hwx, 0x04)?;
    let _chip = hwx_chip_family(hwx)?;
    let file_type = read_u32_le(hwx, 0x0c)?;
    let ncmds = read_u32_le(hwx, 0x10)?;
    let sizeofcmds = read_u32_le(hwx, 0x14)? as usize;
    let flags = read_u32_le(hwx, 0x18)?;
    let reserved = read_u32_le(hwx, 0x1c)?;

    ensure!(
        magic == HWX_MAGIC
            && cpu_type == HWX_CPU_TYPE
            && file_type == HWX_FILE_TYPE
            && flags == HWX_FLAGS
            && reserved == 0,
        "invalid HWX header (magic={magic:#x} cpu_type={cpu_type:#x} file_type={file_type} flags={flags:#x} reserved={reserved})"
    );
    let cmd_end = 32usize
        .checked_add(sizeofcmds)
        .ok_or_else(|| anyhow!("HWX sizeofcmds overflow"))?;
    ensure!(cmd_end <= hwx.len(), "HWX load commands exceed file length");

    struct TextSec {
        size: u64,
        offset: u32,
    }
    struct ScratchSec {
        addr: u64,
        size: u64,
    }
    struct SurfaceSec {
        direction: u32,
        addr: u64,
        vmsize: u64,
    }

    let mut text_sec: Option<TextSec> = None;
    let mut kernel_addr: Option<u64> = None;
    let mut scratch: Option<ScratchSec> = None;
    let mut surfaces: Vec<SurfaceSec> = Vec::new();
    let mut prog_desc: Option<&[u8]> = None;

    let mut cursor = 32usize;
    for ci in 0..ncmds {
        ensure!(cursor + 8 <= cmd_end, "truncated HWX load command {ci}");
        let cmd = read_u32_le(hwx, cursor)?;
        let cmdsize = read_u32_le(hwx, cursor + 4)? as usize;
        ensure!(
            cmdsize >= 8 && cursor.checked_add(cmdsize).is_some_and(|e| e <= cmd_end),
            "invalid cmdsize {cmdsize} at {cursor:#x}"
        );
        match cmd {
            HWX_LC_SEGMENT_64 => {
                ensure!(cmdsize >= 72, "LC_SEGMENT_64 cmdsize {cmdsize} < 72");
                let segname = read_fixed_ascii(hwx, cursor + 8, 16)?;
                let vmsize = read_u64_le(hwx, cursor + 0x20)?;
                let initprot = read_u32_le(hwx, cursor + 0x3c)?;
                let nsects = read_u32_le(hwx, cursor + 0x40)? as usize;
                let expected = 72usize
                    .checked_add(
                        nsects
                            .checked_mul(80)
                            .ok_or_else(|| anyhow!("section count overflow"))?,
                    )
                    .ok_or_else(|| anyhow!("segment size overflow"))?;
                ensure!(cmdsize == expected, "segment {segname:?} cmdsize mismatch");
                for si in 0..nsects {
                    let soff = cursor + 72 + si * 80;
                    let sectname = read_fixed_ascii(hwx, soff, 16)?;
                    let saddr = read_u64_le(hwx, soff + 0x20)?;
                    let ssize = read_u64_le(hwx, soff + 0x28)?;
                    let sfileoff = read_u32_le(hwx, soff + 0x30)?;
                    match (segname, sectname) {
                        ("__TEXT", "__text") => {
                            text_sec = Some(TextSec { size: ssize, offset: sfileoff });
                        }
                        ("__KERN_0", "__kern_0") => {
                            kernel_addr = Some(saddr);
                        }
                        ("__DATA", "__bss") => {
                            scratch = Some(ScratchSec { addr: saddr, size: ssize });
                        }
                        ("__FVMLIB", _) => {
                            surfaces.push(SurfaceSec {
                                direction: initprot,
                                addr: saddr,
                                vmsize,
                            });
                        }
                        _ => {}
                    }
                }
            }
            HWX_LC_DESCRIPTOR => {
                ensure!(cmdsize >= 12, "HWX descriptor command too small");
                if read_u32_le(hwx, cursor + 8)? == 4 {
                    prog_desc = Some(&hwx[cursor..cursor + cmdsize]);
                }
            }
            _ => {}
        }
        cursor += cmdsize;
    }

    let text_sec = text_sec.ok_or_else(|| anyhow!("HWX missing __TEXT,__text"))?;
    let prog_desc =
        prog_desc.ok_or_else(|| anyhow!("HWX missing program descriptor"))?;
    ensure!(
        (2..=DRM_ANE_H16_SURFACES_MAX).contains(&surfaces.len()),
        "HWX surface count {} outside 2..={DRM_ANE_H16_SURFACES_MAX}",
        surfaces.len()
    );
    let text_start = text_sec.offset as usize;
    let text_len =
        usize::try_from(text_sec.size).context("__text size exceeds usize")?;
    let text_end = text_start
        .checked_add(text_len)
        .ok_or_else(|| anyhow!("__text end overflow"))?;
    ensure!(text_end <= hwx.len(), "__TEXT,__text extends past end of HWX");
    let text_bytes = &hwx[text_start..text_end];

    // Walk task stream to count tasks and collect distinct BAR slots (bit 29 set).
    let mut stream_off = HWX_PROLOGUE_BYTES;
    let mut task_count = 0u32;
    let mut bar_slots = BTreeSet::<u32>::new();
    while stream_off < text_bytes.len() {
        ensure!(
            stream_off + HWX_TASK_ALIGN <= text_bytes.len(),
            "truncated task stream at {stream_off:#x}"
        );
        let w0 = read_u32_le(text_bytes, stream_off)?;
        let words = ((w0 >> 16) & 0x7ff) as usize;
        if words == 0 {
            stream_off += HWX_TASK_ALIGN;
            continue;
        }
        let task_end = stream_off + 4 * words;
        ensure!(
            task_end <= text_bytes.len() && words >= 9,
            "task at {stream_off:#x} ({words} words) extends past __text"
        );
        let w8 = read_u32_le(text_bytes, stream_off + 32)?;
        let hdr_words = if (w8 & 3) == 3 { 10 } else { 9 };
        let mut rec = stream_off + 4 * hdr_words;
        ensure!(rec <= task_end, "task header at {stream_off:#x} exceeds task size");
        while rec < task_end {
            let h = read_u32_le(text_bytes, rec)?;
            rec += 4;
            let count = if ((h >> 31) & 1) == 1 {
                let mask = ((h >> 15) & 0xffff) as u16;
                1 + mask.count_ones() as usize
            } else {
                if ((h >> 29) & 1) == 1 {
                    bar_slots.insert((h >> 23) & 0x3f);
                }
                (((h >> 15) & 0x3f) as usize) + 1
            };
            rec = rec.checked_add(4 * count).filter(|&r| r <= task_end).ok_or_else(
                || anyhow!("task register record overruns task at {stream_off:#x}"),
            )?;
        }
        task_count += 1;
        stream_off = if task_end < text_bytes.len() {
            task_end.next_multiple_of(HWX_TASK_ALIGN)
        } else {
            task_end
        };
    }

    // Reserve consecutive output IDs from 4 so single-output programs keep
    // input IDs 5, 6, ... regardless of segment order. Scratch follows inputs.
    let outputs = surfaces.iter().filter(|s| s.direction == SURFACE_DIR_OUTPUT).count();
    ensure!(
        outputs > 0 && outputs < surfaces.len(),
        "HWX requires at least one input and one output"
    );
    let mut next_out = 4u32;
    let mut next_in = next_out + outputs as u32;
    let mut surf_ids = Vec::with_capacity(surfaces.len());
    for s in &surfaces {
        if s.direction == SURFACE_DIR_OUTPUT {
            surf_ids.push(next_out);
            next_out += 1;
        } else {
            ensure!(
                s.direction == SURFACE_DIR_INPUT,
                "invalid HWX surface direction {}",
                s.direction
            );
            surf_ids.push(next_in);
            next_in += 1;
        }
    }
    let scratch_id = scratch.as_ref().map(|_| next_in);

    // 1. GENERIC section
    let entries = surfaces.len() + usize::from(scratch.is_some());
    let mut generic = vec![0u8; 0x208 + entries * 0x30];
    put_u32_le(&mut generic, 0x000, 1);
    put_u32_le(&mut generic, 0x004, 0x10);
    put_u32_le(&mut generic, 0x204, entries as u32);
    for (i, s) in surfaces.iter().enumerate() {
        let base = 0x208 + i * 0x30;
        put_u32_le(&mut generic, base, 1);
        put_u32_le(&mut generic, base + 0x04, surf_ids[i]);
        put_u32_le(&mut generic, base + 0x08, s.direction - 1);
        put_u32_le(&mut generic, base + 0x10, s.direction);
        put_u64_le(&mut generic, base + 0x20, s.vmsize);
        put_u32_le(&mut generic, base + 0x28, 0xffff);
    }
    if let (Some(sc), Some(sc_id)) = (&scratch, scratch_id) {
        let base = 0x208 + surfaces.len() * 0x30;
        put_u32_le(&mut generic, base, 1);
        put_u32_le(&mut generic, base + 0x04, sc_id);
        put_u32_le(&mut generic, base + 0x08, 0);
        put_u32_le(&mut generic, base + 0x10, 1);
        put_u64_le(&mut generic, base + 0x20, sc.size);
        put_u32_le(&mut generic, base + 0x28, 0xffff);
    }

    // 2. OPERATION section (BAR slot -> resource/buffer tag, sorted ascending by slot)
    let mut bindings: Vec<(u32, u32)> = Vec::new();
    let mut has_kernel_binding = false;
    for slot in bar_slots {
        let off = 0x10 * (slot as usize + 1);
        ensure!(
            off + 8 <= prog_desc.len(),
            "BAR slot {slot} offset {off:#x} out of program descriptor range"
        );
        let vm_base = read_u64_le(prog_desc, off)?;
        if vm_base == 0 {
            continue;
        }
        let mut tag = None;
        for (i, s) in surfaces.iter().enumerate() {
            if s.addr == vm_base {
                tag = Some(surf_ids[i]);
                break;
            }
        }
        if tag.is_none()
            && let (Some(sc), Some(sc_id)) = (&scratch, scratch_id)
            && sc.addr == vm_base
        {
            tag = Some(sc_id);
        }
        if tag.is_none()
            && let Some(ka) = kernel_addr
            && ka == vm_base
        {
            tag = Some(DRM_ANE_H16_RESOURCE_KERNEL);
            has_kernel_binding = true;
        }
        let tag = tag.ok_or_else(|| {
            anyhow!(
                "BAR slot {slot} VM base {vm_base:#x} does not match any HWX resource"
            )
        })?;
        bindings.push((slot, tag));
    }
    ensure!(!bindings.is_empty(), "HWX task stream references no non-zero BAR slots");
    ensure!(
        kernel_addr.is_none() || has_kernel_binding,
        "HWX has __KERN_0 but no kernel BAR binding"
    );
    ensure!(bindings.len() <= 128, "OPERATION section holds at most 128 BAR bindings");

    let mut operation = vec![0u8; 0x410];
    put_u32_le(&mut operation, 0x00, 1);
    put_u32_le(&mut operation, 0x0c, bindings.len() as u32);
    for (j, (slot, tag)) in bindings.iter().enumerate() {
        put_u32_le(&mut operation, 0x10 + 8 * j, *slot);
        put_u32_le(&mut operation, 0x14 + 8 * j, *tag);
    }

    // 3. PROCEDURE section
    let mut procedure = vec![0u8; 0x38];
    put_u32_le(&mut procedure, 0x00, 1);
    put_u32_le(&mut procedure, 0x04, 0);
    put_u64_le(&mut procedure, 0x08, 0x18);
    put_u64_le(&mut procedure, 0x10, 0x20);
    let proc_words = [1u32, 3, 0, 0, 1, 0, 0xffffffff, 4];
    for (i, w) in proc_words.iter().enumerate() {
        put_u32_le(&mut procedure, 0x18 + 4 * i, *w);
    }

    // 4. TEXT_PROPERTIES section
    let mut text_properties = vec![0u8; 0x28];
    put_u32_le(&mut text_properties, 0x00, 1);
    put_u32_le(&mut text_properties, 0x0c, task_count);
    put_u64_le(&mut text_properties, 0x20, text_sec.size);

    Ok(HwxSections { generic, operation, procedure, text_properties })
}

// ---------------------------------------------------------------------------
// ABI v3 program & surface mappings (H15 / H16 / H17)
// ---------------------------------------------------------------------------

/// Metadata of one surface owned by a loaded ABI v3 program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AneSurfaceDesc {
    pub index: usize,
    pub size: usize,
    pub direction: u32,
}

impl AneSurfaceDesc {
    pub fn is_input(self) -> bool {
        self.direction == SURFACE_DIR_INPUT
    }

    pub fn is_output(self) -> bool {
        self.direction == SURFACE_DIR_OUTPUT
    }
}

/// An `mmap()`ed view of one ABI v3 ANE input or output surface.
///
/// Dropping this handle unmaps the surface; any GPU buffer imported over its
/// pointer (`MetalContext::new_buffer_no_copy`) must be dropped first.
pub struct AneSurfaceMapping {
    ptr: NonNull<c_void>,
    byte_len: usize,
    mapped_len: usize,
    direction: u32,
    index: usize,
    mapped_mask: std::sync::Weak<std::sync::atomic::AtomicU64>,
}

impl AneSurfaceMapping {
    /// Page-aligned base pointer suitable for `VK_EXT_external_memory_host`.
    pub fn as_non_null(&self) -> NonNull<c_void> {
        self.ptr
    }

    /// Logical surface payload size reported by `H16_LOAD`.
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Page-rounded mapping length passed to `mmap()` / `munmap()`.
    pub fn mapped_len(&self) -> usize {
        self.mapped_len
    }

    pub fn is_input(&self) -> bool {
        self.direction == SURFACE_DIR_INPUT
    }

    pub fn is_output(&self) -> bool {
        self.direction == SURFACE_DIR_OUTPUT
    }

    /// Read-only byte view of the surface payload.
    ///
    /// # Safety
    ///
    /// Caller must ensure no concurrent ANE execution (`exec_in_place` /
    /// `exec_sync`) or other writable mapping is mutating this surface while
    /// the returned slice is alive.
    pub unsafe fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is mapped readable for at least `self.byte_len`
        // bytes, and caller guarantees no concurrent device/CPU writes.
        unsafe {
            core::slice::from_raw_parts(self.ptr.as_ptr().cast::<u8>(), self.byte_len)
        }
    }

    /// Writable byte view of an input surface payload. Returns an error for
    /// output surfaces (which `ane_h16_mmap` maps read-only).
    ///
    /// # Safety
    ///
    /// Caller must ensure exclusive access (no concurrent ANE execution or
    /// other mapping referencing this surface) while the slice is alive.
    pub unsafe fn as_mut_slice(&mut self) -> Result<&mut [u8]> {
        ensure!(self.is_input(), "ANE output surface is mapped read-only");
        // SAFETY: input surfaces are mapped `PROT_READ | PROT_WRITE` for
        // `self.mapped_len` >= `self.byte_len` and caller guarantees exclusivity.
        Ok(unsafe {
            core::slice::from_raw_parts_mut(
                self.ptr.as_ptr().cast::<u8>(),
                self.byte_len,
            )
        })
    }
}

impl Drop for AneSurfaceMapping {
    fn drop(&mut self) {
        // SAFETY: unmaps the mapping created by `AneH16Program::map_surface`.
        unsafe {
            libc::munmap(self.ptr.as_ptr(), self.mapped_len);
        }
        if let Some(mask) = self.mapped_mask.upgrade() {
            mask.fetch_and(!(1u64 << self.index), std::sync::atomic::Ordering::AcqRel);
        }
    }
}

/// Extracts the declared `__FVMLIB` surface descriptors from an `.hwx`
/// container in segment order (matching `DRM_IOCTL_ANE_H16_LOAD` surface
/// indices).
pub fn hwx_surface_descs(hwx: &[u8]) -> Result<Vec<AneSurfaceDesc>> {
    ensure!(hwx.len() >= 32, "HWX too small ({} < 32 bytes)", hwx.len());
    let ncmds = read_u32_le(hwx, 0x10)?;
    let sizeofcmds = read_u32_le(hwx, 0x14)? as usize;
    let cmd_end = 32usize
        .checked_add(sizeofcmds)
        .ok_or_else(|| anyhow!("HWX sizeofcmds overflow"))?;
    ensure!(cmd_end <= hwx.len(), "HWX load commands exceed file length");

    let mut surfaces = Vec::new();
    let mut cursor = 32usize;
    for ci in 0..ncmds {
        ensure!(cursor + 8 <= cmd_end, "truncated HWX load command {ci}");
        let cmd = read_u32_le(hwx, cursor)?;
        let cmdsize = read_u32_le(hwx, cursor + 4)? as usize;
        ensure!(
            cmdsize >= 8 && cursor.checked_add(cmdsize).is_some_and(|e| e <= cmd_end),
            "invalid cmdsize {cmdsize} at {cursor:#x}"
        );
        if cmd == HWX_LC_SEGMENT_64 {
            ensure!(cmdsize >= 72, "LC_SEGMENT_64 cmdsize {cmdsize} < 72");
            let segname = read_fixed_ascii(hwx, cursor + 8, 16)?;
            if segname == "__FVMLIB" {
                let vmsize = usize::try_from(read_u64_le(hwx, cursor + 0x20)?)
                    .context("HWX surface vmsize exceeds usize")?;
                let direction = read_u32_le(hwx, cursor + 0x3c)?;
                let nsects = read_u32_le(hwx, cursor + 0x40)? as usize;
                let expected = 72usize
                    .checked_add(
                        nsects
                            .checked_mul(80)
                            .ok_or_else(|| anyhow!("section count overflow"))?,
                    )
                    .ok_or_else(|| anyhow!("segment size overflow"))?;
                ensure!(cmdsize == expected, "segment {segname:?} cmdsize mismatch");
                ensure!(
                    nsects == 1,
                    "HWX __FVMLIB segment has {nsects} sections, expected 1"
                );
                let index = surfaces.len();
                surfaces.push(AneSurfaceDesc { index, size: vmsize, direction });
            }
        }
        cursor += cmdsize;
    }
    ensure!(
        !surfaces.is_empty() && surfaces.len() <= DRM_ANE_H16_SURFACES_MAX,
        "HWX surface count {} outside 1..={DRM_ANE_H16_SURFACES_MAX}",
        surfaces.len()
    );
    Ok(surfaces)
}

/// A standalone session-scoped, DART-mapped H16/H17 ANE `dma-buf` surface
/// allocated via `DRM_IOCTL_ANE_H16_SURFACE_CREATE` and shareable across
/// multiple [`AneH16Program`] instances via `DRM_ANE_H16_LOAD_EXTERNAL_SURFACES`.
pub struct AneH16SharedSurface {
    fd: OwnedFd,
    byte_len: usize,
}

impl AneH16SharedSurface {
    /// Allocates a standalone 16 KiB-aligned H16/H17 ANE `dma-buf` surface on
    /// `dev_path` with `DRM_CLOEXEC | DRM_RDWR` (permitting both Borealis
    /// device-memory import and binding as an ANE program input or output).
    pub fn create(dev_path: &Path, size: usize) -> Result<Self> {
        ensure!(size > 0, "ANE shared surface size must be non-zero");
        let info = probe_device(dev_path)?.ok_or_else(|| {
            anyhow!("{} is not an ANE accel node", dev_path.display())
        })?;
        ensure!(
            info.supports_h16_external_surfaces(),
            "{} does not advertise DRM_ANE_CAP_H16_EXTERNAL_SURFACES",
            dev_path.display()
        );
        let byte_len = size
            .checked_next_multiple_of(H16_SURFACE_ALIGN)
            .ok_or_else(|| anyhow!("ANE shared surface size {size} overflow"))?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(dev_path)
            .with_context(|| format!("opening {}", dev_path.display()))?;
        let mut args = DrmAneH16SurfaceCreate {
            size: u64::try_from(byte_len)?,
            flags: DRM_CLOEXEC | DRM_RDWR,
            fd: -1,
        };
        ioctl_ptr(file.as_raw_fd(), IOCTL_ANE_H16_SURFACE_CREATE, &mut args)
            .with_context(|| {
                format!(
                    "DRM_IOCTL_ANE_H16_SURFACE_CREATE ({byte_len} bytes) on {}",
                    dev_path.display()
                )
            })?;
        ensure!(args.fd >= 0, "H16_SURFACE_CREATE returned invalid fd {}", args.fd);
        // SAFETY: the kernel created a new open dma-buf fd owned by this process;
        // wrap it before size validation so early returns still close the fd.
        let fd = unsafe { OwnedFd::from_raw_fd(args.fd) };
        let actual_len = usize::try_from(args.size)?;
        ensure!(
            actual_len >= byte_len && actual_len.is_multiple_of(H16_SURFACE_ALIGN),
            "H16_SURFACE_CREATE returned invalid size {actual_len} (requested {byte_len})"
        );
        Ok(Self { fd, byte_len: actual_len })
    }

    /// 16 KiB-aligned byte length of this shared surface.
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Raw file descriptor for passing in `DrmAneH16Load::external_surfaces_ptr`.
    pub fn as_raw_fd(&self) -> std::os::fd::RawFd {
        self.fd.as_raw_fd()
    }

    /// Duplicates the `dma-buf` fd with `O_CLOEXEC` so Borealis Vulkan import
    /// can take ownership of its own fd without consuming the pool's handle.
    pub fn dup_dmabuf_fd(&self) -> Result<OwnedFd> {
        dup_fd_cloexec(&self.fd)
    }
}

impl AsRawFd for AneH16SharedSurface {
    fn as_raw_fd(&self) -> std::os::fd::RawFd {
        self.fd.as_raw_fd()
    }
}

/// Kernel-side resident memory held by a loaded H16/H17 `.hwx` program in bytes.
///
/// Mirrors `ane_h16_load_plan_create` + `h16_program_map` + firmware `EXPP`
/// pool reservation in `drivers/accel/ane/`: maps every non-empty
/// `LC_SEGMENT_64` region rounded up to 16 KiB (`SZ_16K`), allocates four
/// 16 KiB-aligned aux buffers (`GENERIC`, `OPERATION`, `PROCEDURE`,
/// `TEXT_PROPERTIES`), reserves one 2 MiB `EXPP` process pool
/// ([`H16_EXPP_POOL_BYTES`]), and retains the authenticated HWX replay
/// snapshot (`p->snapshot`) when `retain_snapshot` is true (drivers without
/// [`DRM_ANE_CAP_H16_NO_REPLAY_SNAPSHOT`]).
///
/// When `external_surface_fds` is `Some(fds)`, any `__FVMLIB` surface slot `i`
/// with `fds[i] >= 0` is excluded because its pages are owned by the external
/// `dma-buf` surface rather than allocated by `H16_LOAD`. Callers that export
/// program-owned surfaces as `dma-buf`s and import them into Vulkan subtract
/// the imported surface `reserved_bytes` to avoid double counting with
/// `ctx.current_allocated()`.
pub fn hwx_kernel_resident_bytes_with_options(
    hwx: &[u8],
    sections: &HwxSections,
    retain_snapshot: bool,
    external_surface_fds: Option<&[i32]>,
) -> Result<usize> {
    const ANE_PAGE: usize = H16_SURFACE_ALIGN;
    ensure!(hwx.len() >= 32, "HWX too small ({} < 32 bytes)", hwx.len());
    let ncmds = read_u32_le(hwx, 0x10)?;
    let sizeofcmds = read_u32_le(hwx, 0x14)? as usize;
    let cmd_end = 32usize
        .checked_add(sizeofcmds)
        .ok_or_else(|| anyhow!("HWX sizeofcmds overflow"))?;
    ensure!(cmd_end <= hwx.len(), "HWX load commands exceed file length");

    let mut total = if retain_snapshot {
        hwx.len()
            .checked_next_multiple_of(ANE_PAGE)
            .ok_or_else(|| anyhow!("HWX snapshot size overflow"))?
    } else {
        0
    };
    let mut fvmlib_idx = 0usize;
    let mut cursor = 32usize;
    for ci in 0..ncmds {
        ensure!(cursor + 8 <= cmd_end, "truncated HWX load command {ci}");
        let cmd = read_u32_le(hwx, cursor)?;
        let cmdsize = read_u32_le(hwx, cursor + 4)? as usize;
        ensure!(
            cmdsize >= 8 && cursor.checked_add(cmdsize).is_some_and(|e| e <= cmd_end),
            "invalid cmdsize {cmdsize} at {cursor:#x}"
        );
        if cmd == HWX_LC_SEGMENT_64 {
            ensure!(cmdsize >= 72, "LC_SEGMENT_64 cmdsize {cmdsize} < 72");
            let segname = read_fixed_ascii(hwx, cursor + 8, 16)?;
            let vmsize = usize::try_from(read_u64_le(hwx, cursor + 0x20)?)
                .context("HWX segment vmsize exceeds usize")?;
            let is_external_surface = if segname == "__FVMLIB" {
                let idx = fvmlib_idx;
                fvmlib_idx += 1;
                external_surface_fds
                    .and_then(|fds| fds.get(idx))
                    .copied()
                    .is_some_and(|fd| fd >= 0)
            } else {
                false
            };
            // The kernel HWX parser skips the unmapped `__PAGEZERO` guard, and
            // externally bound surfaces are owned by their standalone `dma-buf`.
            if vmsize > 0 && segname != "__PAGEZERO" && !is_external_surface {
                let alloc = vmsize
                    .checked_next_multiple_of(ANE_PAGE)
                    .ok_or_else(|| anyhow!("HWX segment allocation overflow"))?;
                total = total
                    .checked_add(alloc)
                    .ok_or_else(|| anyhow!("HWX resident size overflow"))?;
            }
        }
        cursor += cmdsize;
    }
    if let Some(fds) = external_surface_fds {
        ensure!(
            fds.len() == fvmlib_idx,
            "external_surface_fds length {} != HWX surface count {fvmlib_idx}",
            fds.len()
        );
    }
    for aux in [
        sections.generic.len(),
        sections.operation.len(),
        sections.procedure.len(),
        sections.text_properties.len(),
    ] {
        let alloc = aux
            .max(1)
            .checked_next_multiple_of(ANE_PAGE)
            .ok_or_else(|| anyhow!("HWX aux allocation overflow"))?;
        total = total
            .checked_add(alloc)
            .ok_or_else(|| anyhow!("HWX resident size overflow"))?;
    }
    total = total
        .checked_add(H16_EXPP_POOL_BYTES)
        .ok_or_else(|| anyhow!("HWX EXPP pool size overflow"))?;
    Ok(total)
}

/// Kernel-side resident memory held by a loaded H16/H17 `.hwx` program in bytes
/// when all surfaces are kernel-allocated by `H16_LOAD`.
pub fn hwx_kernel_resident_bytes_for(
    hwx: &[u8],
    sections: &HwxSections,
    retain_snapshot: bool,
) -> Result<usize> {
    hwx_kernel_resident_bytes_with_options(hwx, sections, retain_snapshot, None)
}

/// Conservative kernel-side resident memory for drivers without
/// [`DRM_ANE_CAP_H16_NO_REPLAY_SNAPSHOT`] that retain the HWX replay snapshot
/// alongside mapped segments, aux sections, and the 2 MiB `EXPP` pool.
pub fn hwx_kernel_resident_bytes(hwx: &[u8], sections: &HwxSections) -> Result<usize> {
    hwx_kernel_resident_bytes_for(hwx, sections, true)
}

/// Returns whether a program's surface set requires `DRM_ANE_H16_LOAD_SURFACES`
/// (more than 4 surfaces or more than 1 output surface).
fn needs_extended_load_surfaces(surfaces: &[AneSurfaceDesc]) -> bool {
    let outputs = surfaces.iter().filter(|s| s.is_output()).count();
    surfaces.len() > DRM_ANE_H16_SURFACES || outputs > 1
}

/// Extended LOAD needs both limit fields, added together in DRM minor 3.
fn check_extended_load_limits(
    minor: i32,
    caps: &DrmAneGetCaps,
    surfaces: &[AneSurfaceDesc],
) -> Result<()> {
    let end = std::mem::offset_of!(DrmAneGetCaps, h16_max_outputs) + size_of::<u32>();
    ensure!(
        minor >= 3 && caps.size as usize >= end,
        "ANE driver does not advertise extended H16_LOAD limits"
    );
    let outputs = surfaces.iter().filter(|s| s.is_output()).count();
    ensure!(
        surfaces.len() <= caps.h16_max_surfaces as usize
            && outputs <= caps.h16_max_outputs as usize,
        "HWX needs {} surfaces and {outputs} outputs, driver supports {} surfaces and {} outputs",
        surfaces.len(),
        caps.h16_max_surfaces,
        caps.h16_max_outputs
    );
    Ok(())
}

/// Decodes kernel-reported surface descriptors from `DrmAneH16Load`, reading
/// `ext_surface_size` / `ext_surface_direction` for slots 4..16 when
/// `DRM_ANE_H16_LOAD_SURFACES` (`extended`) is set.
fn decode_h16_load_surfaces(
    args: &DrmAneH16Load,
    extended: bool,
) -> Result<Vec<AneSurfaceDesc>> {
    let max_surfaces =
        if extended { DRM_ANE_H16_SURFACES_MAX } else { DRM_ANE_H16_SURFACES };
    let count = args.surface_count as usize;
    ensure!(
        count > 0 && count <= max_surfaces,
        "H16_LOAD returned invalid surface_count {count} (max {max_surfaces})"
    );
    let mut surfaces = Vec::with_capacity(count);
    for i in 0..count {
        let (size, direction) = if i < DRM_ANE_H16_SURFACES {
            (args.surface_size[i], args.surface_direction[i])
        } else {
            let ext_idx = i - DRM_ANE_H16_SURFACES;
            (args.ext_surface_size[ext_idx], args.ext_surface_direction[ext_idx])
        };
        surfaces.push(AneSurfaceDesc {
            index: i,
            size: usize::try_from(size)?,
            direction,
        });
    }
    Ok(surfaces)
}

/// A loaded ABI v3 ANE program bound to one open `/dev/accel/accel*` file descriptor.
///
/// Closing/dropping the handle terminates and unloads the program on the engine.
pub struct AneH16Program {
    file: File,
    info: AneDeviceInfo,
    surfaces: Vec<AneSurfaceDesc>,
    external_surfaces_bound: bool,
    kernel_resident_bytes: usize,
    mapped_mask: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

impl AneH16Program {
    /// Opens `dev_path`, validates ABI v3, and loads `hwx` (deriving the four
    /// host-built sections from `hwx` when `sections` is `None`).
    pub fn load(
        dev_path: &Path,
        hwx: &[u8],
        sections: Option<&HwxSections>,
    ) -> Result<Self> {
        Self::load_with_external_surfaces(dev_path, hwx, sections, None)
    }

    /// Opens `dev_path`, validates ABI v3, and loads `hwx`, optionally binding
    /// caller-supplied session-scoped ANE `dma-buf` surfaces (`-1` selects a
    /// kernel-allocated slot).
    ///
    /// When `external_surface_fds` is `None`, encodes the pre-external-surface
    /// ioctl size (88 bytes on DRM minor < 3, 232 bytes on minor >= 3) so older
    /// kernels without `DRM_ANE_CAP_H16_EXTERNAL_SURFACES` never hit a struct
    /// size mismatch. When `Some(fds)` is passed, requires
    /// `DRM_ANE_CAP_H16_EXTERNAL_SURFACES` and uses the full 248-byte
    /// `DRM_IOCTL_ANE_H16_LOAD` encoding with `DRM_ANE_H16_LOAD_EXTERNAL_SURFACES`.
    pub fn load_with_external_surfaces(
        dev_path: &Path,
        hwx: &[u8],
        sections: Option<&HwxSections>,
        external_surface_fds: Option<&[i32]>,
    ) -> Result<Self> {
        let (info, caps) = probe_device_with_caps(dev_path)?.ok_or_else(|| {
            anyhow!("{} is not an ANE accel node", dev_path.display())
        })?;
        ensure!(
            info.abi_version == DRM_ANE_ABI_V3,
            "{} uses ANE ABI v{}, expected v{} (H15/H16/H17)",
            dev_path.display(),
            info.abi_version,
            DRM_ANE_ABI_V3
        );
        let expected_chip = hwx_chip_family(hwx)?;
        ensure!(
            expected_chip == info.chip_family,
            "HWX targets H{expected_chip}, but {} reports H{}",
            dev_path.display(),
            info.chip_family
        );
        if let Some(fds) = external_surface_fds {
            ensure!(
                info.supports_h16_external_surfaces(),
                "{} does not advertise DRM_ANE_CAP_H16_EXTERNAL_SURFACES",
                dev_path.display()
            );
            ensure!(
                !fds.is_empty(),
                "external_surface_fds must be non-empty when binding external surfaces"
            );
        }
        let derived;
        let sec = match sections {
            Some(s) => s,
            None => {
                derived = build_sections_from_hwx(hwx)?;
                &derived
            }
        };

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(dev_path)
            .with_context(|| format!("opening {}", dev_path.display()))?;

        let section_descs = [
            DrmAneH16Section {
                kind: DRM_ANE_H16_SECTION_GENERIC,
                size: u32::try_from(sec.generic.len())?,
                data_ptr: sec.generic.as_ptr() as u64,
            },
            DrmAneH16Section {
                kind: DRM_ANE_H16_SECTION_OPERATION,
                size: u32::try_from(sec.operation.len())?,
                data_ptr: sec.operation.as_ptr() as u64,
            },
            DrmAneH16Section {
                kind: DRM_ANE_H16_SECTION_PROCEDURE,
                size: u32::try_from(sec.procedure.len())?,
                data_ptr: sec.procedure.as_ptr() as u64,
            },
            DrmAneH16Section {
                kind: DRM_ANE_H16_SECTION_TEXT_PROPERTIES,
                size: u32::try_from(sec.text_properties.len())?,
                data_ptr: sec.text_properties.as_ptr() as u64,
            },
        ];

        let hwx_surfaces = hwx_surface_descs(hwx)?;
        let extended = needs_extended_load_surfaces(&hwx_surfaces);
        if sections.is_none() && extended {
            check_extended_load_limits(info.drm_minor, &caps, &hwx_surfaces)?;
        }
        let use_extended_surfaces = info.drm_minor >= 3 && extended;

        let mut args = DrmAneH16Load {
            hwx_ptr: hwx.as_ptr() as u64,
            hwx_size: hwx.len() as u64,
            sections_ptr: section_descs.as_ptr() as u64,
            section_count: DRM_ANE_H16_SECTIONS,
            flags: if use_extended_surfaces { DRM_ANE_H16_LOAD_SURFACES } else { 0 },
            ..DrmAneH16Load::default()
        };
        let ioctl_req = if let Some(fds) = external_surface_fds {
            args.flags |= DRM_ANE_H16_LOAD_EXTERNAL_SURFACES;
            args.external_surfaces_ptr = fds.as_ptr() as u64;
            args.external_surface_count = u32::try_from(fds.len())?;
            IOCTL_ANE_H16_LOAD
        } else if info.drm_minor < 3 {
            IOCTL_ANE_H16_LOAD_V1
        } else {
            IOCTL_ANE_H16_LOAD_LEGACY
        };
        ioctl_ptr(file.as_raw_fd(), ioctl_req, &mut args).with_context(|| {
            format!("DRM_IOCTL_ANE_H16_LOAD on {}", dev_path.display())
        })?;

        let surfaces = decode_h16_load_surfaces(&args, use_extended_surfaces)?;

        let external_surfaces_bound =
            external_surface_fds.is_some_and(|fds| fds.iter().any(|&fd| fd >= 0));
        let kernel_resident_bytes = hwx_kernel_resident_bytes_with_options(
            hwx,
            sec,
            !info.drops_h16_replay_snapshot(),
            external_surface_fds,
        )?;

        Ok(Self {
            file,
            info,
            surfaces,
            external_surfaces_bound,
            kernel_resident_bytes,
            mapped_mask: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
        })
    }

    pub fn info(&self) -> &AneDeviceInfo {
        &self.info
    }

    pub fn surfaces(&self) -> &[AneSurfaceDesc] {
        &self.surfaces
    }

    /// Whether one or more surfaces of this program are bound to external
    /// session-scoped `dma-buf` surfaces rather than allocated by `H16_LOAD`.
    pub fn has_external_surfaces(&self) -> bool {
        self.external_surfaces_bound
    }

    /// Total kernel-side resident bytes held by this loaded program (16 KiB-aligned
    /// program-owned segments + aux sections + 2 MiB `EXPP` pool, plus the HWX
    /// replay snapshot when `DRM_ANE_CAP_H16_NO_REPLAY_SNAPSHOT` is not
    /// advertised; excludes externally bound surfaces owned by a shared pool).
    pub fn kernel_resident_bytes(&self) -> usize {
        self.kernel_resident_bytes
    }

    /// Maps surface `index` into this process's address space (`DRM_ANE_H16_MMAP_OFFSET`).
    /// Input surfaces are mapped `PROT_READ | PROT_WRITE`; output surfaces `PROT_READ`.
    pub fn map_surface(&self, index: usize) -> Result<AneSurfaceMapping> {
        ensure!(
            self.info.supports_h16_in_place(),
            "{} reports DRM minor {} (< 1); in-place surface mappings unavailable",
            self.info.path.display(),
            self.info.drm_minor
        );
        let desc = *self.surfaces.get(index).ok_or_else(|| {
            anyhow!("surface index {index} out of range ({})", self.surfaces.len())
        })?;
        ensure!(index < 64, "surface index {index} exceeds bitmask width");
        let bit = 1u64 << index;
        ensure!(
            self.mapped_mask.fetch_or(bit, std::sync::atomic::Ordering::AcqRel) & bit
                == 0,
            "ANE surface {index} is already mapped"
        );
        if desc.size == 0 {
            self.mapped_mask.fetch_and(!bit, std::sync::atomic::Ordering::AcqRel);
            bail!("surface {index} has zero size");
        }
        let ps = match page_size() {
            Ok(p) => p,
            Err(e) => {
                self.mapped_mask.fetch_and(!bit, std::sync::atomic::Ordering::AcqRel);
                return Err(e);
            }
        };
        let mapped_len = desc.size.next_multiple_of(ps);
        let prot = if desc.is_input() {
            libc::PROT_READ | libc::PROT_WRITE
        } else {
            libc::PROT_READ
        };
        let offset = match libc::off_t::try_from(h16_mmap_offset(index)) {
            Ok(o) => o,
            Err(e) => {
                self.mapped_mask.fetch_and(!bit, std::sync::atomic::Ordering::AcqRel);
                return Err(e.into());
            }
        };
        // `ane_h16_mmap` never blocks under the process `mmap_lock`; when the
        // engine is parked it queues an asynchronous wake and returns `EAGAIN`,
        // and during system sleep or lock contention it returns `EAGAIN`
        // immediately. Retry `EAGAIN`/`EINTR` with bounded backoff outside
        // `mmap_lock` so callers do not see spurious wake failures.
        let ptr = match retry_mmap_on_eagain(
            H16_MMAP_EAGAIN_TIMEOUT,
            H16_MMAP_EAGAIN_INITIAL_BACKOFF,
            H16_MMAP_EAGAIN_MAX_BACKOFF,
            || {
                // SAFETY: `self.file` is an open ABI v3 accel fd with a loaded program;
                // offset matches `DRM_ANE_H16_MMAP_OFFSET(index)` and length is a
                // whole-page multiple covering the surface.
                let p = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        mapped_len,
                        prot,
                        libc::MAP_SHARED,
                        self.file.as_raw_fd(),
                        offset,
                    )
                };
                if p == libc::MAP_FAILED {
                    Err(std::io::Error::last_os_error())
                } else {
                    Ok(p)
                }
            },
        ) {
            Ok(p) => p,
            Err(err) => {
                self.mapped_mask.fetch_and(!bit, std::sync::atomic::Ordering::AcqRel);
                bail!(
                    "mmap of ANE surface {index} ({mapped_len} bytes, offset {offset:#x}): {err}"
                );
            }
        };
        let Some(ptr) = NonNull::new(ptr) else {
            // SAFETY: null ptr check; no unmap needed.
            self.mapped_mask.fetch_and(!bit, std::sync::atomic::Ordering::AcqRel);
            bail!("ANE surface mmap returned null");
        };
        Ok(AneSurfaceMapping {
            ptr,
            byte_len: desc.size,
            mapped_len,
            direction: desc.direction,
            index,
            mapped_mask: std::sync::Arc::downgrade(&self.mapped_mask),
        })
    }

    /// Executes the loaded program in place on its mapped surfaces with zero host copies.
    pub fn exec_in_place(&self) -> Result<()> {
        ensure!(
            self.info.supports_h16_in_place(),
            "{} does not support DRM_ANE_H16_EXEC_IN_PLACE",
            self.info.path.display()
        );
        let mut args = DrmAneH16Exec {
            buffers_ptr: 0,
            count: self.surfaces.len() as u32,
            flags: DRM_ANE_H16_EXEC_IN_PLACE,
        };
        ioctl_ptr(self.file.as_raw_fd(), IOCTL_ANE_H16_EXEC, &mut args)
            .context("DRM_IOCTL_ANE_H16_EXEC (in-place)")
    }

    /// Executes the loaded program in copy mode using caller-provided raw
    /// input/output buffer descriptors.
    ///
    /// # Safety
    ///
    /// Each `DrmAneH16Buffer` must carry a valid pointer (`addr`) readable (for
    /// inputs) or writable (for outputs) for `size` bytes, with no aliasing
    /// Rust references for the duration of the ioctl.
    pub unsafe fn exec_copy(&self, buffers: &[DrmAneH16Buffer]) -> Result<()> {
        ensure!(
            buffers.len() == self.surfaces.len(),
            "expected {} buffers for H16_EXEC, got {}",
            self.surfaces.len(),
            buffers.len()
        );
        let mut args = DrmAneH16Exec {
            buffers_ptr: buffers.as_ptr() as u64,
            count: buffers.len() as u32,
            flags: 0,
        };
        ioctl_ptr(self.file.as_raw_fd(), IOCTL_ANE_H16_EXEC, &mut args)
            .context("DRM_IOCTL_ANE_H16_EXEC (copy)")
    }

    /// Exports surface `index` of the loaded program as a Linux `dma-buf` fd
    /// (`DRM_IOCTL_ANE_H16_EXPORT_DMABUF`).
    ///
    /// Input surfaces may be exported read-write (`rdwr = true`); output surfaces
    /// are read-only and reject `rdwr = true`.
    pub fn export_surface_dmabuf(&self, index: usize, rdwr: bool) -> Result<OwnedFd> {
        ensure!(
            self.info.supports_h16_dmabuf_sync(),
            "{} reports DRM minor {} (< 2); H16 dma-buf surface export unavailable",
            self.info.path.display(),
            self.info.drm_minor
        );
        let desc = *self.surfaces.get(index).ok_or_else(|| {
            anyhow!("surface index {index} out of range ({})", self.surfaces.len())
        })?;
        ensure!(
            !rdwr || desc.is_input(),
            "ANE output surface {index} is read-only and cannot be exported with DRM_RDWR"
        );
        let mut args = DrmAneH16ExportDmabuf {
            index: u32::try_from(index)?,
            flags: DRM_CLOEXEC | if rdwr { DRM_RDWR } else { 0 },
            fd: -1,
            pad: 0,
        };
        ioctl_ptr(self.file.as_raw_fd(), IOCTL_ANE_H16_EXPORT_DMABUF, &mut args)
            .with_context(|| {
                format!("DRM_IOCTL_ANE_H16_EXPORT_DMABUF (surface {index})")
            })?;
        ensure!(args.fd >= 0, "H16_EXPORT_DMABUF returned invalid fd {}", args.fd);
        // SAFETY: the kernel created a new open dma-buf fd owned by this process.
        Ok(unsafe { OwnedFd::from_raw_fd(args.fd) })
    }

    /// Executes the loaded program in place with optional in-kernel `sync_file`
    /// input wait and/or output completion fence (`DRM_IOCTL_ANE_H16_EXEC_SYNC`).
    pub fn exec_sync(
        &self,
        in_fence: Option<&OwnedFd>,
        want_out_fence: bool,
    ) -> Result<Option<OwnedFd>> {
        ensure!(
            self.info.supports_h16_dmabuf_sync(),
            "{} reports DRM minor {} (< 2); H16_EXEC_SYNC unavailable",
            self.info.path.display(),
            self.info.drm_minor
        );
        let mut args = DrmAneH16ExecSync {
            buffers_ptr: 0,
            count: u32::try_from(self.surfaces.len())?,
            flags: DRM_ANE_H16_EXEC_IN_PLACE
                | if want_out_fence { DRM_ANE_H16_EXEC_SYNC_OUT_FENCE } else { 0 },
            in_fence_fd: in_fence.map_or(-1, AsRawFd::as_raw_fd),
            out_fence_fd: -1,
        };
        ioctl_ptr(self.file.as_raw_fd(), IOCTL_ANE_H16_EXEC_SYNC, &mut args)
            .context("DRM_IOCTL_ANE_H16_EXEC_SYNC")?;
        if want_out_fence {
            ensure!(
                args.out_fence_fd >= 0,
                "H16_EXEC_SYNC returned invalid out_fence_fd {}",
                args.out_fence_fd
            );
            // SAFETY: the kernel created a new open sync_file fd owned by this process.
            Ok(Some(unsafe { OwnedFd::from_raw_fd(args.out_fence_fd) }))
        } else {
            Ok(None)
        }
    }
}

// ---------------------------------------------------------------------------
// ABI v1 device & BO helper (H13: M1 family)
// ---------------------------------------------------------------------------

/// An open ABI v1 (`ane.ko`, H13/M1) accel node.
pub struct AneV1Device {
    file: File,
    info: AneDeviceInfo,
}

/// A GEM buffer object allocated via `DRM_IOCTL_ANE_BO_INIT` and `mmap()`ed into userspace.
pub struct AneV1Bo<'a> {
    dev: &'a AneV1Device,
    handle: u32,
    ptr: NonNull<c_void>,
    mapped_len: usize,
}

impl AneV1Device {
    pub fn open(dev_path: &Path) -> Result<Self> {
        let info = probe_device(dev_path)?.ok_or_else(|| {
            anyhow!("{} is not an ANE accel node", dev_path.display())
        })?;
        ensure!(
            info.abi_version == DRM_ANE_ABI_V1,
            "{} uses ANE ABI v{}, expected v{}",
            dev_path.display(),
            info.abi_version,
            DRM_ANE_ABI_V1
        );
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(dev_path)
            .with_context(|| format!("opening {}", dev_path.display()))?;
        Ok(Self { file, info })
    }

    pub fn info(&self) -> &AneDeviceInfo {
        &self.info
    }

    /// Allocates and maps a page-aligned ABI v1 BO.
    pub fn alloc_bo(&self, size: usize) -> Result<AneV1Bo<'_>> {
        ensure!(size > 0, "ANE BO size must be non-zero");
        let ps = page_size()?;
        let mapped_len = size.next_multiple_of(ps);
        let mut init =
            DrmAneBoInit { size: mapped_len as u64, ..DrmAneBoInit::default() };
        ioctl_ptr(self.file.as_raw_fd(), IOCTL_ANE_BO_INIT, &mut init)
            .context("DRM_IOCTL_ANE_BO_INIT")?;
        let offset = libc::off_t::try_from(init.offset)?;
        // SAFETY: `init.offset` is the fake mmap offset returned by `ANE_BO_INIT`.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                mapped_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                self.file.as_raw_fd(),
                offset,
            )
        };
        if ptr == libc::MAP_FAILED {
            let err = std::io::Error::last_os_error();
            let mut free = DrmAneBoFree { handle: init.handle, pad: 0 };
            let _ = ioctl_ptr(self.file.as_raw_fd(), IOCTL_ANE_BO_FREE, &mut free);
            bail!("mmap of ABI v1 ANE BO ({mapped_len} bytes): {err}");
        }
        let ptr =
            NonNull::new(ptr).ok_or_else(|| anyhow!("ANE BO mmap returned null"))?;
        Ok(AneV1Bo { dev: self, handle: init.handle, ptr, mapped_len })
    }

    /// Exports an ABI v1 GEM handle as a `dma-buf` fd (`DRM_IOCTL_PRIME_HANDLE_TO_FD`).
    pub fn export_bo_dmabuf(&self, handle: u32, rdwr: bool) -> Result<OwnedFd> {
        ensure!(
            self.info.supports_v1_dmabuf_sync(),
            "{} reports DRM minor {} (< 1); GEM PRIME export unavailable",
            self.info.path.display(),
            self.info.drm_minor
        );
        let mut args = DrmPrimeHandle {
            handle,
            flags: DRM_CLOEXEC | if rdwr { DRM_RDWR } else { 0 },
            fd: -1,
        };
        ioctl_ptr(self.file.as_raw_fd(), IOCTL_DRM_PRIME_HANDLE_TO_FD, &mut args)
            .context("DRM_IOCTL_PRIME_HANDLE_TO_FD")?;
        ensure!(
            args.fd >= 0,
            "DRM_IOCTL_PRIME_HANDLE_TO_FD returned invalid fd {}",
            args.fd
        );
        // SAFETY: the kernel returned a new open dma-buf fd owned by this process.
        Ok(unsafe { OwnedFd::from_raw_fd(args.fd) })
    }

    /// Imports an external `dma-buf` fd as an ABI v1 GEM handle (`DRM_IOCTL_PRIME_FD_TO_HANDLE`).
    pub fn import_dmabuf_handle(&self, fd: &OwnedFd) -> Result<u32> {
        ensure!(
            self.info.supports_v1_dmabuf_sync(),
            "{} reports DRM minor {} (< 1); GEM PRIME import unavailable",
            self.info.path.display(),
            self.info.drm_minor
        );
        let mut args = DrmPrimeHandle { handle: 0, flags: 0, fd: fd.as_raw_fd() };
        ioctl_ptr(self.file.as_raw_fd(), IOCTL_DRM_PRIME_FD_TO_HANDLE, &mut args)
            .context("DRM_IOCTL_PRIME_FD_TO_HANDLE")?;
        ensure!(args.handle != 0, "DRM_IOCTL_PRIME_FD_TO_HANDLE returned handle 0");
        Ok(args.handle)
    }

    /// Releases a GEM handle obtained from `import_dmabuf_handle` or `BO_INIT`.
    pub fn free_bo_handle(&self, handle: u32) -> Result<()> {
        let mut args = DrmAneBoFree { handle, pad: 0 };
        ioctl_ptr(self.file.as_raw_fd(), IOCTL_ANE_BO_FREE, &mut args)
            .context("DRM_IOCTL_ANE_BO_FREE")
    }

    /// Submits an ABI v1 job synchronously (`DRM_IOCTL_ANE_SUBMIT`).
    pub fn submit(&self, mut submit: DrmAneSubmit) -> Result<()> {
        ioctl_ptr(self.file.as_raw_fd(), IOCTL_ANE_SUBMIT, &mut submit)
            .context("DRM_IOCTL_ANE_SUBMIT")
    }

    /// Submits an ABI v1 job asynchronously with optional in-kernel `sync_file`
    /// wait/signal fences (`DRM_IOCTL_ANE_SUBMIT_SYNC`).
    pub fn submit_sync(
        &self,
        submit: DrmAneSubmit,
        in_fence: Option<&OwnedFd>,
        want_out_fence: bool,
    ) -> Result<Option<OwnedFd>> {
        ensure!(
            self.info.supports_v1_dmabuf_sync(),
            "{} reports DRM minor {} (< 1); ANE_SUBMIT_SYNC unavailable",
            self.info.path.display(),
            self.info.drm_minor
        );
        let mut args = DrmAneSubmitSync {
            submit,
            flags: if want_out_fence { DRM_ANE_SUBMIT_SYNC_OUT_FENCE } else { 0 },
            in_fence_fd: in_fence.map_or(-1, AsRawFd::as_raw_fd),
            out_fence_fd: -1,
            pad: 0,
        };
        ioctl_ptr(self.file.as_raw_fd(), IOCTL_ANE_SUBMIT_SYNC, &mut args)
            .context("DRM_IOCTL_ANE_SUBMIT_SYNC")?;
        if want_out_fence {
            ensure!(
                args.out_fence_fd >= 0,
                "ANE_SUBMIT_SYNC returned invalid out_fence_fd {}",
                args.out_fence_fd
            );
            // SAFETY: the kernel returned a new open sync_file fd owned by this process.
            Ok(Some(unsafe { OwnedFd::from_raw_fd(args.out_fence_fd) }))
        } else {
            Ok(None)
        }
    }
}

impl AneV1Bo<'_> {
    pub fn handle(&self) -> u32 {
        self.handle
    }

    pub fn export_dmabuf(&self, rdwr: bool) -> Result<OwnedFd> {
        self.dev.export_bo_dmabuf(self.handle, rdwr)
    }

    pub fn as_non_null(&self) -> NonNull<c_void> {
        self.ptr
    }

    pub fn mapped_len(&self) -> usize {
        self.mapped_len
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: mapped `PROT_READ | PROT_WRITE` for `self.mapped_len` bytes.
        unsafe {
            core::slice::from_raw_parts_mut(
                self.ptr.as_ptr().cast::<u8>(),
                self.mapped_len,
            )
        }
    }
}

impl Drop for AneV1Bo<'_> {
    fn drop(&mut self) {
        // SAFETY: unmap before freeing the GEM handle.
        unsafe {
            libc::munmap(self.ptr.as_ptr(), self.mapped_len);
        }
        let mut free = DrmAneBoFree { handle: self.handle, pad: 0 };
        let _ = ioctl_ptr(self.dev.file.as_raw_fd(), IOCTL_ANE_BO_FREE, &mut free);
    }
}

const SYNC_IOC_MAGIC: u64 = b'>' as u64;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SyncFileInfo {
    name: [u8; 32],
    status: i32,
    flags: u32,
    num_fences: u32,
    pad: u32,
    sync_fence_info: u64,
}

const IOCTL_SYNC_FILE_INFO: u64 =
    ioc(IOC_RW, SYNC_IOC_MAGIC, 4, std::mem::size_of::<SyncFileInfo>());

/// Duplicates an `OwnedFd` with `O_CLOEXEC` (used to retain a completion
/// monitoring handle on an ANE `sync_file` whose primary fd is transferred to
/// Vulkan).
pub fn dup_fd_cloexec(fd: &OwnedFd) -> Result<OwnedFd> {
    // SAFETY: `fd` is a valid open file descriptor; `F_DUPFD_CLOEXEC` returns a new owned fd.
    let raw = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 0) };
    if raw < 0 {
        bail!("fcntl(F_DUPFD_CLOEXEC) failed: {}", std::io::Error::last_os_error());
    }
    // SAFETY: `raw >= 0` is a newly created fd owned by this process.
    Ok(unsafe { OwnedFd::from_raw_fd(raw) })
}

/// Waits for a Linux `sync_file` fence to signal and checks its completion
/// status via `SYNC_IOC_FILE_INFO`, returning an error if the underlying
/// kernel `dma_fence` signaled a negative error code.
pub fn sync_file_wait_and_check(fd: &OwnedFd, timeout_ms: i32) -> Result<()> {
    let mut pfd = libc::pollfd { fd: fd.as_raw_fd(), events: libc::POLLIN, revents: 0 };
    loop {
        // SAFETY: valid `pollfd` pointing to open sync_file fd.
        let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            bail!("poll(sync_file) failed: {err}");
        }
        ensure!(rc > 0, "timed out waiting for ANE sync_file completion");
        break;
    }
    let mut info = SyncFileInfo::default();
    ioctl_ptr(fd.as_raw_fd(), IOCTL_SYNC_FILE_INFO, &mut info)
        .context("SYNC_IOC_FILE_INFO")?;
    if info.status < 0 {
        bail!(
            "ANE sync_file signaled error: {}",
            std::io::Error::from_raw_os_error(-info.status)
        );
    }
    ensure!(
        info.status > 0,
        "ANE sync_file still active after POLLIN (status={})",
        info.status
    );
    Ok(())
}

/// Non-blocking check for whether a Linux `sync_file` fd has signaled (with
/// success or error). Used on timeout/error cleanup paths to distinguish an
/// errored-but-finished fence from a still-pending job whose surfaces must be
/// quarantined.
pub fn sync_file_is_signaled(fd: &OwnedFd) -> bool {
    let mut pfd = libc::pollfd { fd: fd.as_raw_fd(), events: libc::POLLIN, revents: 0 };
    loop {
        // SAFETY: valid `pollfd` pointing to open sync_file fd.
        let rc = unsafe { libc::poll(&mut pfd, 1, 0) };
        if rc < 0 {
            if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted
            {
                continue;
            }
            return false;
        }
        return rc > 0 && (pfd.revents & libc::POLLIN) != 0;
    }
}

#[cfg(test)]
#[path = "../tests/unit/ane.rs"]
mod tests;
