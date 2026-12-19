use super::*;

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_fixed_str(out: &mut Vec<u8>, s: &str, width: usize) {
    let bytes = s.as_bytes();
    assert!(bytes.len() < width);
    out.extend_from_slice(bytes);
    out.resize(out.len() + width - bytes.len(), 0);
}

fn build_synthetic_hwx(
    subtype: u32,
    bar_slots: &[u32],
    with_kernel: bool,
    with_scratch: bool,
) -> Vec<u8> {
    synthetic_io(subtype, bar_slots, with_kernel, with_scratch, 1, 1)
}

fn synthetic_io(
    subtype: u32,
    bar_slots: &[u32],
    with_kernel: bool,
    with_scratch: bool,
    inputs: usize,
    outputs: usize,
) -> Vec<u8> {
    // Build a minimal valid __TEXT,__text task stream with one task
    // referencing every BAR slot in `bar_slots` via non-masked register headers.
    let mut text = vec![0u8; HWX_PROLOGUE_BYTES];
    let hdr_words = 9u32;
    let rec_words = (bar_slots.len() as u32) * 2; // 1 header + 1 value per BAR slot
    let total_words = hdr_words + rec_words;
    push_u32(&mut text, total_words << 16);
    for _ in 1..hdr_words {
        push_u32(&mut text, 0);
    }
    for &slot in bar_slots {
        // Non-masked record (bit 31 = 0), BAR bit 29 = 1, slot in bits 28..23, count-1 = 0
        let h = (1u32 << 29) | ((slot & 0x3f) << 23);
        push_u32(&mut text, h);
        push_u32(&mut text, 0);
    }

    // Build LC_SEGMENT_64 commands + descriptor (cmd=4, subtype=4).
    let input_addr = 0x1000_0000u64;
    let output_addr = 0x2000_0000u64;
    let kernel_addr = 0x3000_0000u64;
    let scratch_addr = 0x4000_0000u64;

    let mut cmds = Vec::new();
    let mut ncmds = 0u32;

    let add_seg = |cmds: &mut Vec<u8>,
                   ncmds: &mut u32,
                   segname: &str,
                   sectname: &str,
                   vmaddr: u64,
                   vmsize: u64,
                   initprot: u32,
                   fileoff: u32| {
        let cmdsize = 72u32 + 80;
        push_u32(cmds, HWX_LC_SEGMENT_64);
        push_u32(cmds, cmdsize);
        push_fixed_str(cmds, segname, 16);
        push_u64(cmds, vmaddr);
        push_u64(cmds, vmsize);
        push_u64(cmds, u64::from(fileoff));
        push_u64(cmds, vmsize);
        push_u32(cmds, initprot); // maxprot
        push_u32(cmds, initprot); // initprot
        push_u32(cmds, 1); // nsects
        push_u32(cmds, 0); // flags
        // 80-byte section_64
        push_fixed_str(cmds, sectname, 16);
        push_fixed_str(cmds, segname, 16);
        push_u64(cmds, vmaddr);
        push_u64(cmds, vmsize);
        push_u32(cmds, fileoff);
        push_u32(cmds, 0); // align
        push_u32(cmds, 0); // reloff
        push_u32(cmds, 0); // nreloc
        push_u32(cmds, 0); // flags
        push_u32(cmds, 0);
        push_u32(cmds, 0);
        push_u32(cmds, 0);
        *ncmds += 1;
    };

    // Place __text payload right after header + load commands (we patch fileoff after).
    let text_seg_pos = cmds.len();
    add_seg(&mut cmds, &mut ncmds, "__TEXT", "__text", 0x0, text.len() as u64, 5, 0);
    let mut surface_addrs = Vec::new();
    for (count, direction, base, size, name) in [
        (inputs, SURFACE_DIR_INPUT, input_addr, 0x4000, "in"),
        (outputs, SURFACE_DIR_OUTPUT, output_addr, 0x8000, "out"),
    ] {
        for i in 0..count {
            let addr = base + i as u64 * size;
            surface_addrs.push(addr);
            add_seg(
                &mut cmds,
                &mut ncmds,
                "__FVMLIB",
                &format!("__{name}{i}"),
                addr,
                size,
                direction,
                0,
            );
        }
    }
    if with_kernel {
        add_seg(
            &mut cmds,
            &mut ncmds,
            "__KERN_0",
            "__kern_0",
            kernel_addr,
            0x4000,
            1,
            0,
        );
    }
    if with_scratch {
        add_seg(&mut cmds, &mut ncmds, "__DATA", "__bss", scratch_addr, 0x10000, 3, 0);
    }

    // Program descriptor: cmd=4, subtype=4, 16-byte entries indexed by (slot + 1).
    let max_slot = bar_slots.iter().copied().max().unwrap_or(0) as usize;
    let desc_size = 0x10 * (max_slot + 2);
    let mut desc = vec![0u8; desc_size];
    put_u32_le(&mut desc, 0, HWX_LC_DESCRIPTOR);
    put_u32_le(&mut desc, 4, desc_size as u32);
    put_u32_le(&mut desc, 8, 4);
    // Bind surfaces in reverse segment order, then kernel and scratch.
    let resources = surface_addrs
        .into_iter()
        .rev()
        .chain(with_kernel.then_some(kernel_addr))
        .chain(with_scratch.then_some(scratch_addr));
    for (&slot, vm) in bar_slots.iter().zip(resources) {
        put_u64_le(&mut desc, 0x10 * (slot as usize + 1), vm);
    }
    cmds.extend_from_slice(&desc);
    ncmds += 1;

    let text_fileoff = (32 + cmds.len()) as u32;
    // Patch __TEXT segment fileoff (at +0x28) and section fileoff (at +72+0x30).
    put_u64_le(&mut cmds, text_seg_pos + 0x28, u64::from(text_fileoff));
    put_u32_le(&mut cmds, text_seg_pos + 72 + 0x30, text_fileoff);

    let mut hwx = Vec::with_capacity(32 + cmds.len() + text.len());
    push_u32(&mut hwx, HWX_MAGIC);
    push_u32(&mut hwx, HWX_CPU_TYPE);
    push_u32(&mut hwx, subtype);
    push_u32(&mut hwx, HWX_FILE_TYPE);
    push_u32(&mut hwx, ncmds);
    push_u32(&mut hwx, cmds.len() as u32);
    push_u32(&mut hwx, HWX_FLAGS);
    push_u32(&mut hwx, 0);
    hwx.extend_from_slice(&cmds);
    hwx.extend_from_slice(&text);
    hwx
}

#[test]
fn uapi_ioctl_numbers_and_offsets() {
    // Matches include/uapi/drm/ane_accel.h and include/uapi/drm/drm.h on 64-bit Linux:
    // DRM_IOWR(0x40 + 0x00, 48) = (3 << 30) | (48 << 16) | ('d' << 8) | 0x40
    assert_eq!(IOCTL_ANE_GET_CAPS, 0xc030_6440);
    assert_eq!(IOCTL_ANE_GET_CAPS_V3_M3, 0xc028_6440);
    assert_eq!(IOCTL_ANE_GET_CAPS_V1, 0xc020_6440);
    assert_eq!(IOCTL_ANE_BO_INIT, 0xc018_6441);
    assert_eq!(IOCTL_ANE_BO_FREE, 0xc008_6442);
    assert_eq!(IOCTL_ANE_SUBMIT, 0xc098_6443);
    assert_eq!(IOCTL_ANE_H16_LOAD_V1, 0xc058_6447);
    assert_eq!(IOCTL_ANE_H16_LOAD_LEGACY, 0xc0e8_6447);
    assert_eq!(IOCTL_ANE_H16_LOAD, 0xc0f8_6447);
    assert_eq!(IOCTL_ANE_H16_EXEC, 0x4010_6448);
    assert_eq!(IOCTL_ANE_H16_EXPORT_DMABUF, 0xc010_6449);
    assert_eq!(IOCTL_ANE_H16_EXEC_SYNC, 0xc018_644a);
    assert_eq!(IOCTL_ANE_SUBMIT_SYNC, 0xc0a8_644b);
    assert_eq!(IOCTL_ANE_H16_SURFACE_CREATE, 0xc010_644c);
    assert_eq!(IOCTL_DRM_PRIME_HANDLE_TO_FD, 0xc00c_642d);
    assert_eq!(IOCTL_DRM_PRIME_FD_TO_HANDLE, 0xc00c_642e);
    assert_eq!(h16_mmap_offset(0), 1u64 << 32);
    assert_eq!(h16_mmap_offset(3), 4u64 << 32);
    assert_eq!(size_of::<DrmAneH16SurfaceCreate>(), 16);
    assert_eq!(size_of::<DrmAneH16Load>(), 248);
    assert_eq!(std::mem::offset_of!(DrmAneH16Load, external_surfaces_ptr), 232);
    assert_eq!(std::mem::offset_of!(DrmAneH16Load, external_surface_count), 240);
    assert_eq!(std::mem::offset_of!(DrmAneH16Load, external_pad), 244);

    // effective_cap_flags only reads cap_flags when the kernel reports size >= 48.
    let mut caps = DrmAneGetCaps {
        size: 32,
        cap_flags: DRM_ANE_CAP_H16_NO_REPLAY_SNAPSHOT
            | DRM_ANE_CAP_H16_EXTERNAL_SURFACES,
        ..DrmAneGetCaps::default()
    };
    assert_eq!(effective_cap_flags(&caps), 0);
    caps.size = 40;
    assert_eq!(effective_cap_flags(&caps), 0);
    caps.size = 48;
    assert_eq!(
        effective_cap_flags(&caps),
        DRM_ANE_CAP_H16_NO_REPLAY_SNAPSHOT | DRM_ANE_CAP_H16_EXTERNAL_SURFACES
    );
    caps.cap_flags = DRM_ANE_CAP_H16_NO_REPLAY_SNAPSHOT;
    assert_eq!(effective_cap_flags(&caps), DRM_ANE_CAP_H16_NO_REPLAY_SNAPSHOT);

    let v3_m1 = AneDeviceInfo {
        path: PathBuf::from("/dev/accel/accel0"),
        driver_name: "ane".to_owned(),
        driver_desc: String::new(),
        drm_major: 3,
        drm_minor: 1,
        abi_version: DRM_ANE_ABI_V3,
        chip_family: DRM_ANE_CHIP_H16,
        cap_flags: 0,
        wedged: Some(false),
    };
    assert!(v3_m1.supports_h16_in_place());
    assert!(!v3_m1.supports_h16_dmabuf_sync());
    assert!(!v3_m1.drops_h16_replay_snapshot());
    assert!(!v3_m1.supports_h16_external_surfaces());
    assert!(!v3_m1.supports_v1_dmabuf_sync());

    // drm_minor alone must not enable snapshot drop or external surfaces without
    // the corresponding capability bit.
    let mut v3_m5_no_cap = v3_m1.clone();
    v3_m5_no_cap.drm_minor = 5;
    assert!(v3_m5_no_cap.supports_h16_in_place());
    assert!(v3_m5_no_cap.supports_h16_dmabuf_sync());
    assert!(!v3_m5_no_cap.drops_h16_replay_snapshot());
    assert!(!v3_m5_no_cap.supports_h16_external_surfaces());

    let mut v3_snap_only = v3_m1.clone();
    v3_snap_only.drm_minor = 4;
    v3_snap_only.cap_flags = DRM_ANE_CAP_H16_NO_REPLAY_SNAPSHOT;
    assert!(v3_snap_only.drops_h16_replay_snapshot());
    assert!(!v3_snap_only.supports_h16_external_surfaces());

    let mut v3_both_caps = v3_snap_only.clone();
    v3_both_caps.cap_flags =
        DRM_ANE_CAP_H16_NO_REPLAY_SNAPSHOT | DRM_ANE_CAP_H16_EXTERNAL_SURFACES;
    assert!(v3_both_caps.drops_h16_replay_snapshot());
    assert!(v3_both_caps.supports_h16_external_surfaces());

    let v1_m1 = AneDeviceInfo {
        drm_major: 1,
        drm_minor: 1,
        abi_version: DRM_ANE_ABI_V1,
        chip_family: DRM_ANE_CHIP_H13,
        cap_flags: DRM_ANE_CAP_H16_NO_REPLAY_SNAPSHOT
            | DRM_ANE_CAP_H16_EXTERNAL_SURFACES,
        ..v3_m1
    };
    assert!(v1_m1.supports_v1_dmabuf_sync());
    assert!(!v1_m1.supports_h16_dmabuf_sync());
    assert!(!v1_m1.drops_h16_replay_snapshot());
    assert!(!v1_m1.supports_h16_external_surfaces());
}

#[test]
fn build_sections_sorts_bar_slots_and_maps_kernel_and_scratch() {
    // Pass BAR slots in descending order to verify canonical ascending sort in OPERATION.
    let hwx = build_synthetic_hwx(7, &[9, 5, 2, 1], true, true);
    assert_eq!(hwx_chip_family(&hwx).unwrap(), DRM_ANE_CHIP_H16);

    let sec = build_sections_from_hwx(&hwx).unwrap();
    // GENERIC: 2 surfaces + 1 scratch = 3 entries -> 0x208 + 3 * 0x30
    assert_eq!(sec.generic.len(), 0x208 + 3 * 0x30);
    assert_eq!(read_u32_le(&sec.generic, 0x204).unwrap(), 3);
    // Input surface gets ID 5 (direction 1), output gets ID 4 (direction 2), scratch gets ID 6.
    assert_eq!(read_u32_le(&sec.generic, 0x208 + 0x04).unwrap(), 5);
    assert_eq!(read_u32_le(&sec.generic, 0x208 + 0x30 + 0x04).unwrap(), 4);
    assert_eq!(read_u32_le(&sec.generic, 0x208 + 2 * 0x30 + 0x04).unwrap(), 6);

    // OPERATION: 4 bindings sorted ascending by slot (1, 2, 5, 9).
    assert_eq!(sec.operation.len(), 0x410);
    assert_eq!(read_u32_le(&sec.operation, 0x0c).unwrap(), 4);
    let pairs: Vec<(u32, u32)> = (0..4)
        .map(|j| {
            (
                read_u32_le(&sec.operation, 0x10 + 8 * j).unwrap(),
                read_u32_le(&sec.operation, 0x14 + 8 * j).unwrap(),
            )
        })
        .collect();
    assert_eq!(pairs, vec![(1, 6), (2, DRM_ANE_H16_RESOURCE_KERNEL), (5, 5), (9, 4)]);

    // PROCEDURE & TEXT_PROPERTIES sizes and task count.
    assert_eq!(sec.procedure.len(), 0x38);
    assert_eq!(sec.text_properties.len(), 0x28);
    assert_eq!(read_u32_le(&sec.text_properties, 0x0c).unwrap(), 1);
}

#[test]
fn build_sections_rejects_bad_magic_and_missing_kernel_binding() {
    let mut bad = build_synthetic_hwx(7, &[4, 5], false, false);
    bad[0] = 0;
    assert!(build_sections_from_hwx(&bad).is_err());

    // __KERN_0 present, but only 2 BAR slots (output & input), so kernel is unbound.
    let unbound = build_synthetic_hwx(9, &[4, 5], true, false);
    assert_eq!(hwx_chip_family(&unbound).unwrap(), DRM_ANE_CHIP_H17);
    let err = build_sections_from_hwx(&unbound).unwrap_err();
    assert!(format!("{err:#}").contains("__KERN_0"));
}

#[test]
fn mmap_retry_recovers_after_eagain_and_eintr() {
    let mut attempts = 0usize;
    let res = retry_mmap_on_eagain(
        Duration::from_millis(200),
        Duration::from_millis(1),
        Duration::from_millis(4),
        || {
            attempts += 1;
            match attempts {
                1 | 2 => Err(std::io::Error::from_raw_os_error(libc::EAGAIN)),
                3 => Err(std::io::Error::from_raw_os_error(libc::EINTR)),
                _ => Ok(0x1234usize),
            }
        },
    );
    assert_eq!(res.unwrap(), 0x1234);
    assert_eq!(attempts, 4);
}

#[test]
fn mmap_retry_propagates_non_retryable_error_immediately() {
    let mut attempts = 0usize;
    let err = retry_mmap_on_eagain::<usize, _>(
        Duration::from_secs(1),
        Duration::from_millis(1),
        Duration::from_millis(4),
        || {
            attempts += 1;
            Err(std::io::Error::from_raw_os_error(libc::EINVAL))
        },
    )
    .unwrap_err();
    assert_eq!(err.raw_os_error(), Some(libc::EINVAL));
    assert_eq!(attempts, 1);
}

#[test]
fn mmap_retry_times_out_on_persistent_eagain() {
    let mut attempts = 0usize;
    let err = retry_mmap_on_eagain::<usize, _>(
        Duration::from_millis(15),
        Duration::from_millis(1),
        Duration::from_millis(4),
        || {
            attempts += 1;
            Err(std::io::Error::from_raw_os_error(libc::EAGAIN))
        },
    )
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::WouldBlock);
    assert!(attempts >= 2);
}

#[test]
fn hwx_kernel_resident_bytes_counts_snapshot_segments_and_aux() {
    let hwx = build_synthetic_hwx(7, &[9, 5, 2, 1], true, true);
    let sec = build_sections_from_hwx(&hwx).unwrap();
    // Snapshot (<16 KiB -> 0x4000)
    // + segments: __TEXT (0x4000), __in0 (0x4000), __out0 (0x8000),
    //   __KERN_0 (0x4000), __DATA (0x10000) = 0x24000
    // + 4 aux sections (4 * 0x4000 = 0x10000)
    // + 2 MiB EXPP process pool (H16_EXPP_POOL_BYTES)
    // = 0x38000 + H16_EXPP_POOL_BYTES total; subtracting imported dma-buf
    // surfaces (0x4000 + 0x8000) leaves 0x2c000 + H16_EXPP_POOL_BYTES outside Vulkan.
    let total = hwx_kernel_resident_bytes(&hwx, &sec).unwrap();
    assert_eq!(total, 0x38000 + H16_EXPP_POOL_BYTES);
    assert_eq!(total.saturating_sub(0x4000 + 0x8000), 0x2c000 + H16_EXPP_POOL_BYTES);

    // Dropping the HWX replay snapshot saves exactly round_up_16k(hwx.len())
    // while retaining mapped segments, aux sections, and the 2 MiB EXPP pool.
    let with_snap = hwx_kernel_resident_bytes_for(&hwx, &sec, true).unwrap();
    let without_snap = hwx_kernel_resident_bytes_for(&hwx, &sec, false).unwrap();
    let snap_bytes = hwx.len().next_multiple_of(16384);
    assert_eq!(with_snap, total);
    assert_eq!(with_snap - without_snap, snap_bytes);
    assert_eq!(without_snap, 0x34000 + H16_EXPP_POOL_BYTES);

    // An unmapped __PAGEZERO guard segment must not add to the estimate.
    let mut with_pz = Vec::new();
    let ncmds = read_u32_le(&hwx, 0x10).unwrap();
    let sizeofcmds = read_u32_le(&hwx, 0x14).unwrap() as usize;
    with_pz.extend_from_slice(&hwx[..32]);
    put_u32_le(&mut with_pz, 0x10, ncmds + 1);
    put_u32_le(&mut with_pz, 0x14, (sizeofcmds + 72) as u32);
    // Insert a 72-byte __PAGEZERO LC_SEGMENT_64 (nsects=0, vmsize=0x4000).
    push_u32(&mut with_pz, HWX_LC_SEGMENT_64);
    push_u32(&mut with_pz, 72);
    push_fixed_str(&mut with_pz, "__PAGEZERO", 16);
    push_u64(&mut with_pz, 0);
    push_u64(&mut with_pz, 0x4000);
    push_u64(&mut with_pz, 0);
    push_u64(&mut with_pz, 0);
    push_u32(&mut with_pz, 0);
    push_u32(&mut with_pz, 0);
    push_u32(&mut with_pz, 0);
    push_u32(&mut with_pz, 0);
    with_pz.extend_from_slice(&hwx[32..]);
    assert_eq!(hwx_kernel_resident_bytes(&with_pz, &sec).unwrap(), total);

    // Surface descriptor extraction preserves HWX __FVMLIB order, sizes, and directions.
    let descs = hwx_surface_descs(&hwx).unwrap();
    assert_eq!(
        descs,
        vec![
            AneSurfaceDesc { index: 0, size: 0x4000, direction: SURFACE_DIR_INPUT },
            AneSurfaceDesc { index: 1, size: 0x8000, direction: SURFACE_DIR_OUTPUT },
        ]
    );

    // Binding external surfaces excludes those __FVMLIB segments from per-program
    // kernel resident bytes while keeping __TEXT, __KERN_0, __DATA, aux, and EXPP.
    let ext_both_no_snap =
        hwx_kernel_resident_bytes_with_options(&hwx, &sec, false, Some(&[10, 11]))
            .unwrap();
    assert_eq!(ext_both_no_snap, without_snap - (0x4000 + 0x8000));
    let ext_both_with_snap =
        hwx_kernel_resident_bytes_with_options(&hwx, &sec, true, Some(&[10, 11]))
            .unwrap();
    assert_eq!(ext_both_with_snap, with_snap - (0x4000 + 0x8000));
    let ext_in_only =
        hwx_kernel_resident_bytes_with_options(&hwx, &sec, false, Some(&[10, -1]))
            .unwrap();
    assert_eq!(ext_in_only, without_snap - 0x4000);
    let ext_out_only =
        hwx_kernel_resident_bytes_with_options(&hwx, &sec, false, Some(&[-1, 11]))
            .unwrap();
    assert_eq!(ext_out_only, without_snap - 0x8000);
    let ext_none =
        hwx_kernel_resident_bytes_with_options(&hwx, &sec, false, Some(&[-1, -1]))
            .unwrap();
    assert_eq!(ext_none, without_snap);
    // Mismatched external_surface_fds count is rejected.
    assert!(
        hwx_kernel_resident_bytes_with_options(&hwx, &sec, false, Some(&[10])).is_err()
    );
    // N programs sharing one pool account for pool_bytes + N * per_program_non_surface_bytes.
    let pool_bytes = 0x4000 + 0x8000;
    let n_progs = 4usize;
    assert_eq!(
        pool_bytes + n_progs * ext_both_no_snap,
        n_progs * without_snap - (n_progs - 1) * pool_bytes
    );
}

#[test]
fn h16_load_extended_surfaces_flag_and_decoding() {
    let mk = |index, size, direction| AneSurfaceDesc { index, size, direction };
    // Up to 4 surfaces with 1 output stays on legacy H16_LOAD without DRM_ANE_H16_LOAD_SURFACES.
    assert!(!needs_extended_load_surfaces(&[
        mk(0, 0x4000, SURFACE_DIR_INPUT),
        mk(1, 0x4000, SURFACE_DIR_OUTPUT),
    ]));
    assert!(!needs_extended_load_surfaces(&[
        mk(0, 0x4000, SURFACE_DIR_INPUT),
        mk(1, 0x4000, SURFACE_DIR_INPUT),
        mk(2, 0x4000, SURFACE_DIR_INPUT),
        mk(3, 0x8000, SURFACE_DIR_OUTPUT),
    ]));
    // > 4 surfaces or > 1 output requires DRM_ANE_H16_LOAD_SURFACES.
    assert!(needs_extended_load_surfaces(&[
        mk(0, 0x4000, SURFACE_DIR_INPUT),
        mk(1, 0x4000, SURFACE_DIR_INPUT),
        mk(2, 0x4000, SURFACE_DIR_INPUT),
        mk(3, 0x4000, SURFACE_DIR_INPUT),
        mk(4, 0x8000, SURFACE_DIR_OUTPUT),
    ]));
    assert!(needs_extended_load_surfaces(&[
        mk(0, 0x4000, SURFACE_DIR_INPUT),
        mk(1, 0x4000, SURFACE_DIR_OUTPUT),
        mk(2, 0x8000, SURFACE_DIR_OUTPUT),
    ]));

    let mut args = DrmAneH16Load {
        surface_count: 6,
        surface_size: [0x4000, 0x8000, 0xc000, 0x10000],
        surface_direction: [
            SURFACE_DIR_INPUT,
            SURFACE_DIR_INPUT,
            SURFACE_DIR_INPUT,
            SURFACE_DIR_INPUT,
        ],
        ..DrmAneH16Load::default()
    };
    args.ext_surface_size[0] = 0x14000;
    args.ext_surface_direction[0] = SURFACE_DIR_OUTPUT;
    args.ext_surface_size[1] = 0x18000;
    args.ext_surface_direction[1] = SURFACE_DIR_OUTPUT;

    // Without extended flag, surface_count > 4 is rejected.
    assert!(decode_h16_load_surfaces(&args, false).is_err());

    // With extended flag, slots 0..4 come from surface_* and slots 4..6 from ext_surface_*.
    let decoded = decode_h16_load_surfaces(&args, true).unwrap();
    assert_eq!(
        decoded,
        vec![
            mk(0, 0x4000, SURFACE_DIR_INPUT),
            mk(1, 0x8000, SURFACE_DIR_INPUT),
            mk(2, 0xc000, SURFACE_DIR_INPUT),
            mk(3, 0x10000, SURFACE_DIR_INPUT),
            mk(4, 0x14000, SURFACE_DIR_OUTPUT),
            mk(5, 0x18000, SURFACE_DIR_OUTPUT),
        ]
    );

    // Zero or > DRM_ANE_H16_SURFACES_MAX is rejected even when extended.
    args.surface_count = 0;
    assert!(decode_h16_load_surfaces(&args, true).is_err());
    args.surface_count = (DRM_ANE_H16_SURFACES_MAX + 1) as u32;
    assert!(decode_h16_load_surfaces(&args, true).is_err());
}

#[test]
fn legacy_section_bytes() {
    // All unspecified bytes, including padding, must stay zero.
    let section = |len, words: &[(usize, u32)]| {
        let mut bytes = vec![0; len];
        for &(offset, value) in words {
            put_u32_le(&mut bytes, offset, value);
        }
        bytes
    };
    for inputs in 1..=3 {
        let slots: Vec<_> = (6..6 + inputs as u32 + 1).collect();
        let hwx = synthetic_io(9, &slots, false, false, inputs, 1);
        let sec = build_sections_from_hwx(&hwx).unwrap();
        let count = inputs + 1;
        let mut generic =
            section(0x208 + count * 0x30, &[(0, 1), (4, 16), (0x204, count as u32)]);
        let mut operation = section(0x410, &[(0, 1), (12, count as u32)]);
        for i in 0..count {
            let output = i == inputs;
            let id = if output { 4 } else { 5 + i as u32 };
            let entry = section(
                0x30,
                &[
                    (0, 1),
                    (4, id),
                    (8, u32::from(output)),
                    (16, if output { 2 } else { 1 }),
                    (32, if output { 0x8000 } else { 0x4000 }),
                    (40, 0xffff),
                ],
            );
            let off = 0x208 + i * 0x30;
            generic[off..off + 0x30].copy_from_slice(&entry);
            let j = inputs - i;
            put_u32_le(&mut operation, 16 + 8 * j, slots[j]);
            put_u32_le(&mut operation, 20 + 8 * j, id);
        }
        assert_eq!(sec.generic, generic);
        assert_eq!(sec.operation, operation);
        assert_eq!(
            sec.procedure,
            section(
                0x38,
                &[
                    (0, 1),
                    (8, 24),
                    (16, 32),
                    (24, 1),
                    (28, 3),
                    (40, 1),
                    (48, u32::MAX),
                    (52, 4)
                ]
            )
        );
        assert_eq!(
            sec.text_properties,
            section(40, &[(0, 1), (12, 1), (32, 52 + 8 * count as u32)])
        );
    }
}

#[test]
fn extended_section_ids_match_bar_bindings() {
    for (inputs, outputs, scratch) in
        [(4, 1, false), (1, 2, true), (1, 15, true), (15, 1, false)]
    {
        let count = inputs + outputs;
        let entries = count + usize::from(scratch);
        let slots: Vec<_> = (6..6 + entries as u32).collect();
        let hwx = synthetic_io(9, &slots, false, scratch, inputs, outputs);
        let sec = build_sections_from_hwx(&hwx).unwrap();
        assert_eq!(read_u32_le(&sec.generic, 0x204).unwrap(), entries as u32);
        assert_eq!(read_u32_le(&sec.operation, 12).unwrap(), entries as u32);
        let mut ids = BTreeSet::new();
        for i in 0..entries {
            let id = read_u32_le(&sec.generic, 0x20c + i * 0x30).unwrap();
            assert!(ids.insert(id));
            let j = if i == count { i } else { count - 1 - i };
            assert_eq!(read_u32_le(&sec.operation, 16 + 8 * j).unwrap(), slots[j]);
            assert_eq!(read_u32_le(&sec.operation, 20 + 8 * j).unwrap(), id);
        }
        assert_eq!(ids, (4..4 + entries as u32).collect());
    }
}

#[test]
fn sections_reject_invalid_surface_sets() {
    for (inputs, outputs) in [(16, 1), (1, 16), (2, 0), (0, 2)] {
        let hwx = synthetic_io(9, &[6, 7], false, true, inputs, outputs);
        let err = build_sections_from_hwx(&hwx).unwrap_err();
        assert!(err.to_string().contains(if inputs + outputs > 16 {
            "surface count"
        } else {
            "one input and one output"
        }));
    }
}

#[test]
fn extended_load_requires_reported_limits() {
    let caps = DrmAneGetCaps {
        size: 40,
        h16_max_surfaces: 16,
        h16_max_outputs: 15,
        ..Default::default()
    };
    for (inputs, outputs) in [(4, 1), (1, 2), (1, 15)] {
        let hwx = synthetic_io(9, &[6, 7], false, false, inputs, outputs);
        let surfaces = hwx_surface_descs(&hwx).unwrap();
        let check = |minor, caps| check_extended_load_limits(minor, &caps, &surfaces);
        check(3, caps).unwrap();
        assert!(check(2, caps).is_err());
        for limited in [
            DrmAneGetCaps { size: 36, ..caps },
            DrmAneGetCaps { h16_max_surfaces: 4, h16_max_outputs: 1, ..caps },
            DrmAneGetCaps { h16_max_surfaces: surfaces.len() as u32 - 1, ..caps },
            DrmAneGetCaps { h16_max_outputs: outputs as u32 - 1, ..caps },
        ] {
            assert!(check(3, limited).is_err());
        }
    }
}
