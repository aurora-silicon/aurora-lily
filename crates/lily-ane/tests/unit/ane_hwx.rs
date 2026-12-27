use super::*;
use crate::{
    DRM_ANE_CHIP_H16, DRM_ANE_CHIP_H17, build_sections_from_hwx, hwx_chip_family,
};

// ---------------------------------------------------------------------------
// Independent Rust port of drivers/accel/ane/ane_h16_hwx.c + ane_h16_tasks.h
// structural, container, relocation, and DMA-bounds validation.
// ---------------------------------------------------------------------------

fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

fn rd_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

fn fixed_name(b: &[u8], off: usize, width: usize) -> &str {
    let raw = &b[off..off + width];
    let nul = raw.iter().position(|&x| x == 0).expect("missing NUL");
    assert!(raw[nul..].iter().all(|&x| x == 0), "non-zero padding after NUL");
    std::str::from_utf8(&raw[..nul]).unwrap()
}

fn check_disjoint(ranges: &[(u64, u64)], min_start: u64, max_end: Option<u64>) {
    for &(s, sz) in ranges {
        assert!(sz > 0, "empty range at {s:#x}");
        assert!(s >= min_start, "range {s:#x} < min {min_start:#x}");
        let end = s.checked_add(sz).expect("range overflow");
        if let Some(cap) = max_end {
            assert!(end <= cap, "range [{s:#x}, {end:#x}) exceeds {cap:#x}");
        }
    }
    for i in 0..ranges.len() {
        let (s0, z0) = ranges[i];
        let e0 = s0 + z0;
        for &(s1, z1) in &ranges[i + 1..] {
            let e1 = s1 + z1;
            assert!(
                e0 <= s1 || e1 <= s0,
                "overlapping ranges [{s0:#x}, {e0:#x}) and [{s1:#x}, {e1:#x})"
            );
        }
    }
}

fn dma_index(addr: u32) -> Option<usize> {
    if addr < 0x5c {
        Some((addr / 4) as usize)
    } else if (0x4d00..0x4e44).contains(&addr) {
        Some(23 + ((addr - 0x4d00) / 4) as usize)
    } else if (0x5100..0x5154).contains(&addr) {
        Some(104 + ((addr - 0x5100) / 4) as usize)
    } else if (0x5500..0x5620).contains(&addr) {
        Some(125 + ((addr - 0x5500) / 4) as usize)
    } else {
        None
    }
}

fn dma_base_idx(addr: u32) -> Option<usize> {
    match addr {
        0x4d10 => Some(0),
        0x4d28 => Some(1),
        0x5108 => Some(2),
        0x5510 => Some(3),
        0x5618 => Some(4),
        _ => None,
    }
}

fn dma_is_base_word(addr: u32) -> bool {
    matches!(addr & !4, 0x4d10 | 0x4d28 | 0x5108 | 0x5510 | 0x5618)
}

fn dma_modelled(addr: u32) -> bool {
    (0x4d00..=0x4d3c).contains(&addr)
        || addr == 0x4d68
        || addr == 0x4d6c
        || addr == 0x5100
        || addr == 0x5104
        || (0x5108..=0x511c).contains(&addr)
        || addr == 0x5138
        || addr == 0x5500
        || addr == 0x5504
        || (0x5510..=0x55dc).contains(&addr)
        || (0x5610..=0x561c).contains(&addr)
}

fn dma_config(addr: u32) -> bool {
    addr == 0x4d00
        || addr == 0x4d04
        || addr == 0x5100
        || (0x5520..=0x555c).contains(&addr)
}

fn dma_config_on(addr: u32, w: u32) -> bool {
    w != 0 && !((0x5520..=0x555c).contains(&addr) && (w & 0xffff) == 0x20)
}

fn record_count(h: u32) -> usize {
    if (h & (1 << 31)) != 0 {
        1 + ((h >> 15) & 0xffff).count_ones() as usize
    } else {
        (((h >> 15) & 0x3f) as usize) + 1
    }
}

fn record_addr(h: u32, i: usize) -> u32 {
    let base = h & 0x7fff;
    if (h & (1 << 31)) == 0 || i == 0 {
        return (base + i as u32) * 4;
    }
    let mask = (h >> 15) & 0xffff;
    let mut rem = i;
    for bit in 0..16u32 {
        if (mask & (1 << bit)) != 0 {
            rem -= 1;
            if rem == 0 {
                return (base + bit + 1) * 4;
            }
        }
    }
    unreachable!("record_addr index out of bounds")
}

/// Validates an emitted `.hwx` against every structural rule in
/// `drivers/accel/ane/ane_h16_hwx.c` and `ane_h16_tasks.h`.
fn validate_hwx_like_kernel(hwx: &[u8], expected_target: AneTarget) {
    assert!(hwx.len() >= 32 && hwx.len() <= MAX_HWX_BYTES);
    assert_eq!(rd_u32(hwx, 0x00), 0xbeefface);
    assert_eq!(rd_u32(hwx, 0x04), 0x80);
    assert_eq!(rd_u32(hwx, 0x08), expected_target.cpu_subtype());
    assert_eq!(rd_u32(hwx, 0x0c), 2);
    let ncmds = rd_u32(hwx, 0x10) as usize;
    let sizeofcmds = rd_u32(hwx, 0x14) as usize;
    assert_eq!(rd_u32(hwx, 0x18), 0x200000);
    assert_eq!(rd_u32(hwx, 0x1c), 0);
    assert!((1..=64).contains(&ncmds));
    let cmd_end = 32 + sizeofcmds;
    assert!(cmd_end <= hwx.len());

    #[derive(Clone, Copy, Default)]
    struct Sect {
        vm: u64,
        size: u64,
        offset: u32,
        reloff: u32,
        nreloc: u32,
        ordinal: u32,
    }
    #[derive(Clone, Copy, Default)]
    struct Surf {
        sect: Sect,
        alloc: u64,
        dir: u32,
    }

    let mut vm_ranges = Vec::new();
    let mut sect_vm_ranges = Vec::new();
    let mut file_ranges = Vec::new();
    let mut all_sects = Vec::new();
    let mut guard = false;
    let mut scratch: Option<(Sect, u64)> = None;
    let mut text = Sect::default();
    let mut constants = Sect::default();
    let mut kernel = Sect::default();
    let mut surfaces: Vec<Surf> = Vec::new();
    let mut symtab = None;
    let mut refs = Vec::new();
    let mut tensors = Vec::new();
    let mut prog_off = None;

    let mut pos = 32usize;
    for _ in 0..ncmds {
        let cmd = rd_u32(hwx, pos);
        let len = rd_u32(hwx, pos + 4) as usize;
        assert!(len >= 8 && len.is_multiple_of(8) && pos + len <= cmd_end);
        match cmd {
            0x19 => {
                let seg = fixed_name(hwx, pos + 8, 16);
                let vm = rd_u64(hwx, pos + 24);
                let size = rd_u64(hwx, pos + 32);
                let file = rd_u64(hwx, pos + 40);
                let filesz = rd_u64(hwx, pos + 48);
                let maxprot = rd_u32(hwx, pos + 56);
                let prot = rd_u32(hwx, pos + 60);
                let nsects = rd_u32(hwx, pos + 64) as usize;
                let flags = rd_u32(hwx, pos + 68);
                assert_eq!(len, 72 + nsects * 80);
                assert_eq!(maxprot, prot);
                vm_ranges.push((vm, size));

                if seg == "__PAGEZERO" {
                    assert!(
                        !guard && vm == 0 && size == 0x4000 && file == 0 && filesz == 0
                    );
                    assert_eq!(prot, 0);
                    assert_eq!(nsects, 0);
                    assert_eq!(flags, 4);
                    guard = true;
                } else {
                    if seg == "__DATA" {
                        assert_eq!(file, 0);
                        assert_eq!(filesz, 0);
                        assert_eq!(vm % 0x4000, 0);
                        assert_eq!(size % 0x4000, 0);
                        assert_eq!(prot, 3);
                        assert_eq!(nsects, 1);
                        assert!(size <= MAX_SEGMENT_VM_BYTES as u64);
                        assert_eq!(flags, 4);
                    } else if seg == "__FVMLIB" {
                        assert_eq!(file, 0);
                        assert_eq!(filesz, 0);
                        assert_eq!(vm % 0x4000, 0);
                        assert_eq!(size % 0x4000, 0);
                        assert_eq!(nsects, 1);
                        assert!(size <= MAX_SEGMENT_VM_BYTES as u64);
                        assert_eq!(flags, 6);
                        assert!(prot == 1 || prot == 2);
                    } else {
                        assert!(filesz > 0 && filesz <= size);
                        assert!(size <= MAX_SEGMENT_VM_BYTES as u64);
                        assert_eq!(vm % 0x4000, 0);
                        assert_eq!(file % 0x4000, 0);
                        file_ranges.push((file, filesz));
                        if seg == "__TEXT" {
                            assert_eq!(prot, 5);
                            assert_eq!(nsects, 2);
                            assert_eq!(flags, if scratch.is_some() { 4 } else { 0 });
                        } else if seg == "__KERN_0" {
                            assert_eq!(prot, 1);
                            assert_eq!(nsects, 1);
                            assert_eq!(flags, 4);
                        } else {
                            panic!("unexpected segment {seg}");
                        }
                    }

                    for si in 0..nsects {
                        let s = pos + 72 + si * 80;
                        let sname = fixed_name(hwx, s, 16);
                        assert_eq!(&hwx[s + 16..s + 32], &hwx[pos + 8..pos + 24]);
                        let sect = Sect {
                            vm: rd_u64(hwx, s + 32),
                            size: rd_u64(hwx, s + 40),
                            offset: rd_u32(hwx, s + 48),
                            reloff: rd_u32(hwx, s + 56),
                            nreloc: rd_u32(hwx, s + 60),
                            ordinal: (all_sects.len() + 1) as u32,
                        };
                        let align = rd_u32(hwx, s + 52);
                        let sflags = rd_u32(hwx, s + 64);
                        assert!(hwx[s + 68..s + 80].iter().all(|&x| x == 0));
                        assert!(align <= 31);
                        assert_eq!(sect.vm % (1u64 << align), 0);
                        assert!(sect.vm >= vm && sect.vm - vm + sect.size <= size);
                        sect_vm_ranges.push((sect.vm, sect.size));

                        if seg == "__DATA" {
                            assert_eq!(sname, "__bss");
                            assert_eq!(sect.offset, 0);
                            assert_eq!(sect.reloff, 0);
                            assert_eq!(sect.nreloc, 0);
                            assert_eq!(sect.vm, vm);
                            assert_eq!(sflags, 0x25);
                            scratch = Some((sect, size));
                        } else if seg == "__FVMLIB" {
                            assert_eq!(sect.offset, 0);
                            assert_eq!(sect.reloff, 0);
                            assert_eq!(sect.nreloc, 0);
                            assert_eq!(sect.vm, vm);
                            if prot == 1 {
                                assert_eq!(sname, "__const");
                                assert_eq!(sflags, 0x21);
                            } else {
                                assert_eq!(sname, "__data");
                                assert_eq!(sflags, 0x23);
                            }
                            surfaces.push(Surf { sect, alloc: size, dir: prot });
                        } else {
                            assert!(u64::from(sect.offset) >= file);
                            assert_eq!(u64::from(sect.offset) % (1u64 << align), 0);
                            assert_eq!(u64::from(sect.offset) - file, sect.vm - vm);
                            assert!(
                                u64::from(sect.offset) - file + sect.size <= filesz
                            );
                            if seg == "__TEXT" && sname == "__text" {
                                assert_eq!(
                                    sflags,
                                    if sect.nreloc > 0 { 0x128 } else { 0x28 }
                                );
                                if sect.nreloc > 0 {
                                    file_ranges.push((
                                        u64::from(sect.reloff),
                                        u64::from(sect.nreloc) * 8,
                                    ));
                                }
                                text = sect;
                            } else if seg == "__TEXT" && sname == "__const" {
                                assert_eq!(sflags, 0x26);
                                constants = sect;
                            } else if seg == "__KERN_0" && sname == "__kern_0" {
                                assert_eq!(sflags, 0x26);
                                assert_eq!(sect.vm % 64, 0);
                                kernel = sect;
                            } else {
                                panic!("unexpected section {seg},{sname}");
                            }
                        }
                        all_sects.push(sect);
                    }
                }
            }
            2 => {
                assert_eq!(len, 24);
                symtab = Some((
                    rd_u32(hwx, pos + 8),
                    rd_u32(hwx, pos + 12),
                    rd_u32(hwx, pos + 16),
                    rd_u32(hwx, pos + 20),
                ));
            }
            4 => match rd_u32(hwx, pos + 8) {
                3 => tensors.push(pos),
                4 => prog_off = Some(pos),
                other => panic!("unexpected descriptor subtype {other}"),
            },
            0x40 => {
                assert_eq!(len, 32);
                refs.push(pos);
            }
            8 => {
                let nul = hwx[pos + 8..pos + len].iter().position(|&b| b == 0).unwrap();
                assert!(hwx[pos + 8 + nul..pos + len].iter().all(|&b| b == 0));
            }
            other => panic!("unexpected load command {other:#x}"),
        }
        pos += len;
    }
    assert_eq!(pos, cmd_end);
    assert!(guard && text.size > 0 && constants.size > 0 && kernel.size > 0);
    assert!((2..=DRM_ANE_H16_SURFACES_MAX).contains(&surfaces.len()));
    assert_eq!(refs.len(), surfaces.len());
    assert_eq!(tensors.len(), surfaces.len());

    // Symtab, buffer-ref, and tensor descriptor checks (hwx_tensor + hwx_symbols)
    let (symoff, nsyms, stroff, strsize) = symtab.expect("missing LC_SYMTAB");
    assert_eq!(nsyms as usize, surfaces.len());
    assert_eq!(hwx[stroff as usize], 0);
    file_ranges.push((u64::from(symoff), u64::from(nsyms) * 16));
    file_ranges.push((u64::from(stroff), u64::from(strsize)));

    for (i, surf) in surfaces.iter().enumerate() {
        let rpos = refs[i];
        assert_eq!(rd_u64(hwx, rpos + 8), 0x18);
        assert_eq!(rd_u64(hwx, rpos + 0x10), surf.sect.vm);
        let rname = fixed_name(hwx, rpos + 0x18, 8);

        let tpos = tensors[i];
        let tlen = rd_u32(hwx, tpos + 4) as usize;
        assert!((0xd48..=0x4000).contains(&tlen));
        assert_eq!(rd_u32(hwx, tpos + 0x0c), 0x34a);
        assert_eq!(rd_u32(hwx, tpos + 0x10), 3);
        assert_eq!(rd_u32(hwx, tpos + 0x14), surf.dir);
        assert_eq!(rd_u32(hwx, tpos + 0x18), 0xd38);
        assert_eq!(rd_u32(hwx, tpos + 0x20), 0xd3d);
        assert_eq!(rd_u32(hwx, tpos + 0x24), 5);
        assert_eq!(rd_u32(hwx, tpos + 0x38), 1);
        assert_eq!(rd_u64(hwx, tpos + 0x68), 2);
        assert_eq!(rd_u32(hwx, tpos + 0x78), 1);
        let batch = rd_u64(hwx, tpos + 0x50);
        let plane = rd_u64(hwx, tpos + 0x58);
        let row = rd_u64(hwx, tpos + 0x60);
        assert_eq!(rd_u64(hwx, tpos + 0x70), batch);
        assert_eq!(rd_u64(hwx, tpos + 0x80), batch);
        assert!(row >= u64::from(rd_u32(hwx, tpos + 0x34)) * 2);
        assert!(plane >= u64::from(rd_u32(hwx, tpos + 0x30)) * row);
        assert!(batch >= u64::from(rd_u32(hwx, tpos + 0x2c)) * plane);
        assert!(u64::from(rd_u32(hwx, tpos + 0x28)) * batch <= surf.sect.size);
        assert_eq!(&hwx[tpos + 0xd38..tpos + 0xd3d], b"main\0");
        let shortoff = rd_u32(hwx, tpos + 0x7c) as usize;
        let sym_end = hwx[tpos + 0xd3d..tpos + tlen]
            .iter()
            .position(|&b| b == 0)
            .expect("unterminated tensor symbol");
        assert_eq!(shortoff, 0xd3d + sym_end + 1);
        let short_end = hwx[tpos + shortoff..tpos + tlen]
            .iter()
            .position(|&b| b == 0)
            .expect("unterminated tensor short name");
        let tname =
            std::str::from_utf8(&hwx[tpos + shortoff..tpos + shortoff + short_end])
                .unwrap();
        assert_eq!(tname, rname);
        assert!(
            hwx[tpos + shortoff + short_end + 1..tpos + tlen].iter().all(|&b| b == 0)
        );

        // Corresponding symbol entry in LC_SYMTAB
        let spos = symoff as usize + i * 16;
        let strx = rd_u32(hwx, spos) as usize;
        assert_eq!(hwx[spos + 4] & !1, 0x0e);
        assert_eq!(u32::from(hwx[spos + 5]), surf.sect.ordinal);
        assert_eq!(rd_u64(hwx, spos + 8), surf.sect.vm);
        let sname_end = hwx[stroff as usize + strx..stroff as usize + strsize as usize]
            .iter()
            .position(|&b| b == 0)
            .unwrap();
        let sname = std::str::from_utf8(
            &hwx[stroff as usize + strx..stroff as usize + strx + sname_end],
        )
        .unwrap();
        assert_eq!(sname, rname);
    }

    check_disjoint(&vm_ranges, 0, None);
    check_disjoint(&sect_vm_ranges, 0, None);
    check_disjoint(&file_ranges, cmd_end as u64, Some(hwx.len() as u64));

    // Program descriptor exact check
    let poff = prog_off.expect("missing program descriptor");
    if let Some((sc, _)) = scratch {
        assert_eq!(rd_u32(hwx, poff + 4), 0x8c0);
        assert_eq!(rd_u32(hwx, poff + 0x0c), 0x22a);
        assert_eq!(rd_u64(hwx, poff + 0x40), sc.vm);
        assert_eq!(rd_u32(hwx, poff + 0x858), sc.size as u32);
        assert_eq!(rd_u32(hwx, poff + 0x870), 4);
        assert_eq!(rd_u32(hwx, poff + 0x8a0), 0x461c_4000);
        assert_eq!(&hwx[poff + 0x8b8..poff + 0x8bd], b"main\0");
    } else {
        assert_eq!(rd_u32(hwx, poff + 4), 0x8a0);
        assert_eq!(rd_u32(hwx, poff + 0x0c), 0x222);
        assert_eq!(rd_u32(hwx, poff + 0x870), 2);
        assert_eq!(rd_u32(hwx, poff + 0x880), 0x461c_4000);
        assert_eq!(&hwx[poff + 0x898..poff + 0x89d], b"main\0");
    }
    assert_eq!(rd_u64(hwx, poff + 0x10), text.vm);
    assert_eq!(rd_u64(hwx, poff + 0x20), constants.vm);
    for (i, surface) in surfaces.iter().enumerate() {
        assert_eq!(rd_u64(hwx, poff + 0x70 + 16 * i), surface.sect.vm);
    }
    assert_eq!(rd_u64(hwx, poff + 0x70 + 16 * surfaces.len()), kernel.vm);
    assert_eq!(rd_u64(hwx, poff + 0x810), text.vm);
    assert_eq!(rd_u32(hwx, poff + 0x820), 4);
    assert_eq!(u64::from(rd_u32(hwx, poff + 0x824)) * 4, text.size);
    let expected_tasks = rd_u32(hwx, poff + 0x830);
    let expected_records = rd_u32(hwx, poff + 0x860);
    assert_eq!(rd_u32(hwx, poff + 0x868), 4);

    // Task stream + relocation + DMA bounds validation (ane_h16_tasks.h)
    let text_bytes =
        &hwx[text.offset as usize..text.offset as usize + text.size as usize];
    let prologue = rd_u32(text_bytes, 0);
    assert_eq!(prologue, expected_target.profile().default_prologue);
    assert!(text_bytes[4..16].iter().all(|&b| b == 0));

    let mut bound = [0u64; 64];
    if let Some((sc, sc_vm)) = scratch {
        bound[3] = sc.size.min(sc_vm);
    }
    for (i, surface) in surfaces.iter().enumerate() {
        bound[6 + i] = surface.alloc;
    }
    bound[6 + surfaces.len()] = kernel.size;

    let mut payload_sites = vec![false; text_bytes.len() / 4];
    let mut tpos = 16usize;
    let mut task_count = 0u32;
    let mut expected_relocs = 0u32;
    let mut record_limit = 0u32;
    let mut final_end = 0usize;

    while tpos < text_bytes.len() {
        let w0 = rd_u32(text_bytes, tpos);
        let words = ((w0 >> 16) & 0x7ff) as usize;
        assert!(words >= 9, "task words {words} < 9");
        let end = tpos + words * 4;
        assert!(end <= text_bytes.len());
        let w8 = rd_u32(text_bytes, tpos + 32);
        let hdr_words = if (w8 & 3) == 3 { 10 } else { 9 };
        let rec_start = tpos + hdr_words * 4;
        record_limit += ((end - rec_start) / 8) as u32;

        // Per-task DMA state (reset defaults from ane_hx_dma_defaults)
        let mut img = [0u32; 197];
        img[dma_index(0x0c).unwrap()] = 16;
        img[dma_index(0x1c).unwrap()] = 16;
        img[dma_index(0x40).unwrap()] = 3;
        for s in 0..16 {
            img[dma_index(0x55a0 + 4 * s).unwrap()] = 64;
        }
        let mut set = [false; 197];
        let mut offsets = [0u64; 5];
        let mut slots = [0u8; 5];
        let mut written = 0u8;

        let mut rec = rec_start;
        while rec < end {
            let h = rd_u32(text_bytes, rec);
            let cnt = record_count(h);
            let reloc = (h & (1 << 31)) == 0 && (h & (1 << 29)) != 0;
            let slot = ((h >> 23) & 0x3f) as u8;
            let first = (h & 0x7fff) * 4;
            rec += 4;
            assert!(cnt <= (end - rec) / 4);
            if (h & (1 << 31)) == 0 {
                assert_eq!(h & ((1 << 21) | (1 << 22) | (1 << 30)), 0);
                if !reloc {
                    assert_eq!(slot, 0);
                }
            }
            if reloc && cnt == 2 && dma_is_base_word(first) && (first & 4) == 0 {
                let b = dma_base_idx(first).unwrap();
                let off = u64::from(rd_u32(text_bytes, rec))
                    | (u64::from(rd_u32(text_bytes, rec + 4)) << 32);
                offsets[b] = off;
                slots[b] = slot;
                written |= 1 << b;
            } else if reloc {
                assert_eq!(slot, 4);
                for i in 0..cnt {
                    let a = first + 4 * i as u32;
                    let w = rd_u32(text_bytes, rec + 4 * i);
                    assert!(dma_config(a) && dma_config_on(a, w));
                }
            }
            for i in 0..cnt {
                let a = record_addr(h, i);
                assert!(is_allowed_reg_word((a / 4) as usize));
                payload_sites[(rec + 4 * i) / 4] = true;
                let w = rd_u32(text_bytes, rec + 4 * i);
                if !reloc {
                    assert!(!dma_is_base_word(a));
                }
                if let Some(idx) = dma_index(a) {
                    if set[idx] {
                        assert_eq!(img[idx], w);
                    }
                    set[idx] = true;
                    img[idx] = w;
                }
            }
            rec += cnt * 4;
        }
        assert_eq!(rec, end);

        // DMA image & bounds checks (ane_hx_dma_image_check / enabled_check / fits)
        for (i, &word) in img.iter().enumerate().skip(23) {
            let addr = if i < 104 {
                0x4d00 + (i - 23) as u32 * 4
            } else if i < 125 {
                0x5100 + (i - 104) as u32 * 4
            } else {
                0x5500 + (i - 125) as u32 * 4
            };
            if word != 0 {
                assert!(dma_modelled(addr), "unmodelled DMA reg {addr:#x} non-zero");
            }
        }
        assert_eq!(img[dma_index(0x4d08).unwrap()] & !0xff, 0);
        assert_eq!(img[dma_index(0x4d68).unwrap()] & !0x0f00_3031, 0);
        assert_eq!(img[dma_index(0x5138).unwrap()] & !0x0f30_3031, 0);
        assert!((img[dma_index(0x40).unwrap()] & 7) <= 5);

        // Input tile extent (base 0 = 0x4d10) when DMA-backed
        if (written & (1 << 0)) != 0 {
            if slots[0] != 3 {
                assert_eq!(surfaces[slots[0] as usize - 6].dir, 1);
            }
            let in_w = img[dma_index(0x04).unwrap()] as u64;
            let in_h = img[dma_index(0x08).unwrap()] as u64;
            let in_c = img[dma_index(0x0c).unwrap()] as u64;
            let in_rs = img[dma_index(0x4d18).unwrap()] as u64;
            let in_ps = img[dma_index(0x4d1c).unwrap()] as u64;
            let in_ext = in_w * 2 + (in_h - 1) * in_rs + (in_c - 1) * in_ps;
            let in_last = (offsets[0] + in_ext + 63) & !63;
            assert!(in_last <= bound[slots[0] as usize], "input DMA out of bounds");
        }

        // Output tile extent (base 2 = 0x5108) when DMA-backed
        if (written & (1 << 2)) != 0 {
            if slots[2] != 3 {
                assert_eq!(surfaces[slots[2] as usize - 6].dir, 2);
            }
            let out_w = img[dma_index(0x14).unwrap()] as u64;
            let out_h = img[dma_index(0x18).unwrap()] as u64;
            let out_c = img[dma_index(0x1c).unwrap()] as u64;
            let out_rs = img[dma_index(0x5110).unwrap()] as u64;
            let out_ps = img[dma_index(0x5114).unwrap()] as u64;
            let out_ext = out_w * 2 + (out_h - 1) * out_rs + (out_c - 1) * out_ps;
            let out_last = (offsets[2] + out_ext + 63) & !63;
            assert!(out_last <= bound[slots[2] as usize], "output DMA out of bounds");
        }

        // Kernel DMA extent (base 3 = 0x5510)
        if (written & (1 << 3)) != 0 {
            expected_relocs += 1;
            assert_eq!(slots[3] as usize, 6 + surfaces.len());
            let mut lanes = 0u64;
            for s in 0..16 {
                let sz = u64::from(img[dma_index(0x55a0 + 4 * s).unwrap()]);
                assert!(sz > 0);
                lanes =
                    lanes.max(u64::from(img[dma_index(0x5560 + 4 * s).unwrap()]) + sz);
            }
            let kern_last = (offsets[3] + lanes + 63) & !63;
            assert!(
                kern_last <= bound[slots[3] as usize],
                "kernel DMA out of bounds: {kern_last} > {}",
                bound[slots[3] as usize]
            );
        }

        // Standalone LUT DMA extent (base 4 = 0x5618)
        if (written & (1 << 4)) != 0 {
            expected_relocs += 1;
            let lut_sz = u64::from(img[dma_index(0x5614).unwrap()]);
            assert_eq!(lut_sz, 128);
            let lut_last = (offsets[4] + lut_sz + 63) & !63;
            assert!(
                lut_last <= bound[slots[4] as usize],
                "LUT DMA out of bounds: {lut_last} > {}",
                bound[slots[4] as usize]
            );
        }

        task_count += 1;
        final_end = end;
        let next = if end == text_bytes.len() { end } else { align_up(end, 16) };
        assert!(text_bytes[end..next].iter().all(|&b| b == 0));
        tpos = next;
    }

    assert_eq!(task_count, expected_tasks);
    assert!(expected_records >= 1 && expected_records <= record_limit);
    if expected_target.profile().require_tight_end {
        assert_eq!(final_end, text_bytes.len(), "H16 requires tight task stream end");
    }

    // Relocations check
    assert_eq!(text.nreloc, expected_relocs);
    let mut seen_reloc = vec![false; text_bytes.len() / 4];
    for i in 0..text.nreloc as usize {
        let roff = text.reloff as usize + i * 8;
        let patch = rd_u32(hwx, roff) as usize;
        let info = rd_u32(hwx, roff + 4);
        assert!(patch.is_multiple_of(4) && patch + 4 <= text_bytes.len());
        assert_eq!(info >> 24, 7);
        assert_eq!(info & 0x00ff_ffff, kernel.ordinal);
        assert!(!seen_reloc[patch / 4]);
        seen_reloc[patch / 4] = true;
        assert!(payload_sites[patch / 4], "relocation outside record payload");
        let addend = u64::from(rd_u32(text_bytes, patch));
        assert!(addend < kernel.size, "relocation addend {addend} >= kernel size");
    }

    // Also verify build_sections_from_hwx() accepts the container cleanly.
    assert_eq!(hwx_chip_family(hwx).unwrap(), expected_target.chip_family());
    let secs = build_sections_from_hwx(hwx).expect("build_sections_from_hwx failed");
    assert_eq!(rd_u32(&secs.text_properties, 0x0c), expected_tasks);
    assert_eq!(rd_u64(&secs.text_properties, 0x20), text.size);
}

#[test]
fn surface_pack_unpack_roundtrip() {
    let (m, c) = (37, 19);
    let src: Vec<u16> = (0..m * c).map(|i| ((i * 257 + 13) & 0x7bff) as u16).collect();
    let mut buf = vec![0xaau8; surface_alloc_bytes(c, m)];
    pack_fp16_surface(&src, m, c, &mut buf).unwrap();
    // Row stride padding bytes must be zeroed.
    let rs = surface_row_stride(m);
    assert_eq!(rs, 128);
    assert!(buf[2 * m..rs].iter().all(|&b| b == 0));
    let mut dst = vec![0u16; m * c];
    unpack_fp16_surface(&buf, m, c, &mut dst).unwrap();
    assert_eq!(dst, src);
}

#[test]
fn compile_linear_fp16_small_vit_and_qwen_shapes() {
    let shapes = [
        (32, 64, 64, false),
        (32, 64, 64, true),
        (32, 64, 1, true), // scalar bias edge case
        (256, 1024, 4096, true),
        (256, 4096, 1024, false),
        (256, 2560, 9216, false),
        (256, 9216, 2560, false),
    ];
    for &(chip, target) in
        &[(DRM_ANE_CHIP_H16, AneTarget::H16), (DRM_ANE_CHIP_H17, AneTarget::H17)]
    {
        for &(m, k, n, with_bias) in &shapes {
            let weights = vec![0x3800u16; n * k];
            let bias = with_bias.then(|| vec![0x3400u16; n]);
            let compiled =
                compile_linear_fp16(chip, m, k, n, &weights, bias.as_deref()).unwrap();
            assert_eq!(compiled.target, target);
            assert_eq!(compiled.quant, LinearQuant::Fp16);
            assert_eq!(compiled.slices.iter().sum::<usize>(), n);
            assert!(compiled.hwx.len() <= MAX_HWX_BYTES);
            validate_hwx_like_kernel(&compiled.hwx, target);
        }
    }
}

#[test]
fn compile_linear_int8_and_int4_small_vit_and_qwen_shapes() {
    let shapes = [
        (32, 64, 64, true),
        (256, 1024, 4096, true),
        (256, 4096, 1024, false),
        (256, 2560, 9216, false),
        (256, 9216, 2560, false),
    ];
    for &(chip, target) in
        &[(DRM_ANE_CHIP_H16, AneTarget::H16), (DRM_ANE_CHIP_H17, AneTarget::H17)]
    {
        for &(m, k, n, with_bias) in &shapes {
            let scales = vec![0.025f32; n];
            let bias = with_bias.then(|| vec![0x3400u16; n]);

            let codes_i8 = vec![3i8; n * k];
            let c8 =
                compile_linear_int8(chip, m, k, n, &codes_i8, &scales, bias.as_deref())
                    .unwrap();
            assert_eq!(c8.slices.iter().sum::<usize>(), n);
            validate_hwx_like_kernel(&c8.hwx, target);

            let codes_i4 = vec![-3i8; n * k];
            let c4 =
                compile_linear_int4(chip, m, k, n, &codes_i4, &scales, bias.as_deref())
                    .unwrap();
            assert_eq!(c4.slices.iter().sum::<usize>(), n);
            validate_hwx_like_kernel(&c4.hwx, target);

            // INT4 kernel should be dramatically smaller than INT8 for large shapes.
            if n * k >= 1024 * 4096 {
                assert!(c4.kernel_bytes * 3 < c8.kernel_bytes * 2);
            }
        }
    }
}

#[test]
fn quantize_per_channel_bounds_and_accuracy() {
    let (n, k) = (8, 64);
    let weights: Vec<f32> =
        (0..n * k).map(|i| (((i % 29) as f32) - 14.0) * 0.05).collect();
    let (c8, s8) = quantize_weights_per_channel_int8(&weights, n, k).unwrap();
    let (c4, s4) = quantize_weights_per_channel_int4(&weights, n, k).unwrap();
    assert_eq!(c8.len(), n * k);
    assert_eq!(s8.len(), n);
    assert_eq!(c4.len(), n * k);
    assert_eq!(s4.len(), n);
    for &q in &c4 {
        assert!((-7..=7).contains(&q));
    }
    let mut max_err_i8 = 0.0f32;
    let mut max_err_i4 = 0.0f32;
    for o in 0..n {
        for i in 0..k {
            let w = weights[o * k + i];
            max_err_i8 = max_err_i8.max((w - f32::from(c8[o * k + i]) * s8[o]).abs());
            max_err_i4 = max_err_i4.max((w - f32::from(c4[o * k + i]) * s4[o]).abs());
        }
    }
    assert!(max_err_i8 < 0.01);
    assert!(max_err_i4 < 0.08);
}

#[test]
fn compile_swiglu_ffn_small_and_qwen35_shapes() {
    let shapes = [
        (32, 64, 128),
        (256, 2560, 9216), // Qwen3.5-4B full dense FFN
    ];
    for &(chip, target) in
        &[(DRM_ANE_CHIP_H16, AneTarget::H16), (DRM_ANE_CHIP_H17, AneTarget::H17)]
    {
        for &(m, hidden, ff) in &shapes {
            // INT4
            let codes_g = vec![3i8; ff * hidden];
            let codes_u = vec![-2i8; ff * hidden];
            let codes_d = vec![2i8; hidden * ff];
            let scales_ff = vec![0.02f32; ff];
            let scales_h = vec![0.02f32; hidden];
            let c4 = compile_swiglu_ffn(
                chip,
                m,
                hidden,
                ff,
                WeightMatrix::Int4 { codes: &codes_g, scales: &scales_ff, bias: None },
                WeightMatrix::Int4 { codes: &codes_u, scales: &scales_ff, bias: None },
                WeightMatrix::Int4 { codes: &codes_d, scales: &scales_h, bias: None },
            )
            .unwrap();
            assert_eq!(c4.target, target);
            assert_eq!(c4.quant, LinearQuant::Int4);
            assert!(c4.task_count <= MAX_SPLIT_TASKS);
            assert!(c4.l2_peak_bytes <= L2_CAPACITY_BYTES);
            assert!(c4.scratch_bytes >= ff * surface_row_stride(m));
            validate_hwx_like_kernel(&c4.hwx, target);

            // INT8
            let c8 = compile_swiglu_ffn(
                chip,
                m,
                hidden,
                ff,
                WeightMatrix::Int8 { codes: &codes_g, scales: &scales_ff, bias: None },
                WeightMatrix::Int8 { codes: &codes_u, scales: &scales_ff, bias: None },
                WeightMatrix::Int8 { codes: &codes_d, scales: &scales_h, bias: None },
            )
            .unwrap();
            assert_eq!(c8.quant, LinearQuant::Int8);
            assert!(c8.task_count <= MAX_SPLIT_TASKS);
            validate_hwx_like_kernel(&c8.hwx, target);

            // FP16 (fused SiLU LUT in gate conv1x1)
            let w_g = vec![0x3400u16; ff * hidden];
            let w_u = vec![0x3400u16; ff * hidden];
            let w_d = vec![0x3400u16; hidden * ff];
            let c16 = compile_swiglu_ffn(
                chip,
                m,
                hidden,
                ff,
                WeightMatrix::Fp16 { weights: &w_g, bias: None },
                WeightMatrix::Fp16 { weights: &w_u, bias: None },
                WeightMatrix::Fp16 { weights: &w_d, bias: None },
            )
            .unwrap();
            assert_eq!(c16.quant, LinearQuant::Fp16);
            assert!(c16.task_count <= MAX_SPLIT_TASKS);
            validate_hwx_like_kernel(&c16.hwx, target);
        }
    }
}

#[test]
fn compile_gelu_mlp_vit_and_projector_shapes() {
    let shapes = [
        (32, 64, 128, 64, true),
        (256, 1024, 4096, 1024, true), // Inkling2Vision ViT block MLP
        (256, 4096, 4096, 2304, false), // Inkling2Vision 2-layer projector
    ];
    for &(chip, target) in
        &[(DRM_ANE_CHIP_H16, AneTarget::H16), (DRM_ANE_CHIP_H17, AneTarget::H17)]
    {
        for &(m, in_c, mid_c, out_c, with_bias) in &shapes {
            let w_up = vec![0x3400u16; mid_c * in_c];
            let w_dn = vec![0x3400u16; out_c * mid_c];
            let b_up = with_bias.then(|| vec![0x3000u16; mid_c]);
            let b_dn = with_bias.then(|| vec![0x3000u16; out_c]);
            let c16 = compile_gelu_mlp(
                chip,
                m,
                in_c,
                mid_c,
                out_c,
                WeightMatrix::Fp16 { weights: &w_up, bias: b_up.as_deref() },
                WeightMatrix::Fp16 { weights: &w_dn, bias: b_dn.as_deref() },
            )
            .unwrap();
            assert_eq!(c16.target, target);
            assert_eq!(c16.quant, LinearQuant::Fp16);
            assert!(c16.task_count <= MAX_SPLIT_TASKS);
            validate_hwx_like_kernel(&c16.hwx, target);

            // Also test quantized INT4 GELU MLP (fused NE GELU LUT epilogue).
            let codes_up = vec![3i8; mid_c * in_c];
            let codes_dn = vec![-2i8; out_c * mid_c];
            let s_mid = vec![0.02f32; mid_c];
            let s_out = vec![0.02f32; out_c];
            let c4 = compile_gelu_mlp(
                chip,
                m,
                in_c,
                mid_c,
                out_c,
                WeightMatrix::Int4 {
                    codes: &codes_up,
                    scales: &s_mid,
                    bias: b_up.as_deref(),
                },
                WeightMatrix::Int4 {
                    codes: &codes_dn,
                    scales: &s_out,
                    bias: b_dn.as_deref(),
                },
            )
            .unwrap();
            assert_eq!(c4.quant, LinearQuant::Int4);
            assert!(c4.task_count <= MAX_SPLIT_TASKS);
            validate_hwx_like_kernel(&c4.hwx, target);
        }
    }
}

#[test]
fn gelu_tanh_lut_matches_f32_reference_and_geglu_compiles() {
    let lut = build_lut_table(LutKind::GeluTanh);
    assert_eq!(lut.len(), 128);
    let read_f16 = |idx: usize| -> f32 {
        let bits = u16::from_le_bytes([lut[2 * idx], lut[2 * idx + 1]]);
        half::f16::from_bits(bits).to_f32()
    };
    assert_eq!(read_f16(0), -4.0);
    assert!(read_f16(1).is_infinite() && read_f16(1).is_sign_positive());
    assert_eq!(read_f16(2), 0.0);
    // 33 knots at u = -4.0, -3.75, ..., +4.0.
    let sqrt_2_over_pi = (2.0f64 / std::f64::consts::PI).sqrt();
    for i in 0..33 {
        let u = (i as f64 - 16.0) / 4.0;
        let want =
            (0.5 * u * (1.0 + (sqrt_2_over_pi * (u + 0.044715 * u * u * u)).tanh()))
                as f32;
        let got = read_f16(4 + i);
        let tol = 1e-3f32.max(want.abs() * 2e-3);
        assert!(
            (got - want).abs() <= tol,
            "GeluTanh LUT knot {i} (u={u}): got {got}, want {want}"
        );
    }

    // Smoke-test fused GeGLU subgraph compilation on H16 (M4).
    let (m, h, ff) = (64usize, 128usize, 256usize);
    let gate_codes = vec![1i8; ff * h];
    let up_codes = vec![-1i8; ff * h];
    let down_codes = vec![2i8; h * ff];
    let s_ff = vec![0.02f32; ff];
    let s_h = vec![0.02f32; h];
    let compiled = compile_geglu_ffn(
        16,
        m,
        h,
        ff,
        WeightMatrix::Int4 { codes: &gate_codes, scales: &s_ff, bias: None },
        WeightMatrix::Int4 { codes: &up_codes, scales: &s_ff, bias: None },
        WeightMatrix::Int4 { codes: &down_codes, scales: &s_h, bias: None },
    )
    .unwrap();
    assert_eq!(compiled.target, AneTarget::H16);
    assert_eq!(compiled.quant, LinearQuant::Int4);
    assert!(compiled.task_count <= MAX_SPLIT_TASKS);
    validate_hwx_like_kernel(&compiled.hwx, AneTarget::H16);
}

#[test]
fn direct_mode_res_l2_bytes_1x1_includes_wu_factor() {
    // Small Cout (< 16) forces f < log_ne so wu = log_ne - f - fat > 0.
    // Direct-mode output staging must include the 2^wu factor across all
    // 2^log_ne neural engines: (1 << (f + ocg + fat + wu)) * 512 = (1 << (log_ne + ocg)) * 512.
    let sh = Conv1x1Shape { h: 64, w: 32, cin: 64, cout: 4 };
    for target in [AneTarget::H16, AneTarget::H17] {
        for (log_ne, f, fat, ocg) in [(4, 2, 0, 0), (4, 1, 1, 1), (3, 1, 0, 2)] {
            let t = Tiling {
                log_ne,
                f,
                fat,
                ocg,
                sh_pref: 0,
                sh_max: 0,
                tile_height: sh.h,
            };
            assert!(t.wu() > 0);
            assert!(is_direct_1x1(target, sh, t));
            let got = res_l2_bytes_1x1(target, sh, t);
            let want = (1usize << (log_ne + ocg)) * 512;
            let without_wu = (1usize << (f + ocg + fat)) * 512;
            assert_eq!(got, want);
            assert_eq!(got, without_wu << t.wu());

            // Verify max_tile_height_1x1 uses the same wu-inclusive staging size.
            let th = max_tile_height_1x1(target, sh, t);
            assert!(th >= 1);
            let cand = Tiling { tile_height: th, ..t };
            assert!(l2_use_bytes_1x1(target, sh, cand) <= L2_CAPACITY_BYTES);
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct DecodedTaskSync {
    is_pe: bool,
    src1_is_l2: bool,
    res_is_l2: bool,
    src1_wait_ne5: bool,
    src1_wait_pe22: bool,
    src1_handoff_ne: bool,
    src1_handoff_pe: bool,
    src2_wait_ne5: bool,
    src2_wait_pe22: bool,
    src1_dep_kind: u32,
    src1_dep_dist: u32,
    src1_base: u32,
    res_base: u32,
}

fn decode_hwx_task_syncs(hwx: &[u8]) -> Vec<DecodedTaskSync> {
    let ncmds = rd_u32(hwx, 0x10) as usize;
    let mut text_off = 0usize;
    let mut text_sz = 0usize;
    let mut pos = 32usize;
    for _ in 0..ncmds {
        let cmd = rd_u32(hwx, pos);
        let len = rd_u32(hwx, pos + 4) as usize;
        if cmd == 0x19 {
            let seg = fixed_name(hwx, pos + 8, 16);
            if seg == "__TEXT" {
                let nsects = rd_u32(hwx, pos + 64) as usize;
                for si in 0..nsects {
                    let s = pos + 72 + si * 80;
                    if fixed_name(hwx, s, 16) == "__text" {
                        text_sz = rd_u64(hwx, s + 40) as usize;
                        text_off = rd_u32(hwx, s + 48) as usize;
                    }
                }
            }
        }
        pos += len;
    }
    let text = &hwx[text_off..text_off + text_sz];
    let mut out = Vec::new();
    let mut tpos = 16usize;
    let mut idx = 0usize;
    while tpos < text.len() {
        let w0 = rd_u32(text, tpos);
        let words = ((w0 >> 16) & 0x7ff) as usize;
        let end = tpos + words * 4;
        let w8 = rd_u32(text, tpos + 32);
        let hdr_words = if (w8 & 3) == 3 { 10 } else { 9 };
        let mut rec = tpos + hdr_words * 4;
        let mut d = DecodedTaskSync::default();
        while rec < end {
            let h = rd_u32(text, rec);
            let cnt = record_count(h);
            rec += 4;
            for i in 0..cnt {
                let a = record_addr(h, i) as usize;
                let v = rd_u32(text, rec + 4 * i);
                match a {
                    REG_PE_OP => d.is_pe = true,
                    REG_SRC1_CFG => {
                        d.src1_is_l2 = (v & 3) == PORT_MODE_L2;
                        if idx > 0 {
                            d.src1_wait_ne5 = (v & CFG_WAIT_NE5) != 0;
                            d.src1_wait_pe22 = (v & CFG_WAIT_PE22) != 0;
                            d.src1_handoff_ne = (v & CFG_HANDOFF_NE) != 0;
                            d.src1_handoff_pe = (v & CFG_HANDOFF_PE) != 0;
                        }
                    }
                    REG_SRC2_CFG => {
                        if idx > 0 {
                            d.src2_wait_ne5 = (v & CFG_WAIT_NE5) != 0;
                            d.src2_wait_pe22 = (v & CFG_WAIT_PE22) != 0;
                        }
                    }
                    REG_RES_CFG => {
                        d.res_is_l2 = (v & 3) == PORT_MODE_L2;
                    }
                    REG_SRC1_BASE => d.src1_base = v,
                    REG_RES_BASE => d.res_base = v,
                    REG_SRC1_DEP => {
                        d.src1_dep_kind = (v >> 28) & 0x3;
                        d.src1_dep_dist = (v >> 24) & 0xf;
                    }
                    _ => {}
                }
            }
            rec += cnt * 4;
        }
        out.push(d);
        idx += 1;
        tpos = if end == text.len() { end } else { align_up(end, 16) };
    }
    out
}

#[test]
fn linear_task_haz_emits_depkind1_dist0() {
    let sh = Conv1x1Shape { h: 1, w: 64, cin: 64, cout: 64 };
    for target in [AneTarget::H16, AneTarget::H17] {
        let sizing_f16 =
            ChunkSizing::Fp16 { bias_in_kernel: false, extra_lut_bytes: 0 };
        let t_f16 = choose_tiling_1x1(target, sh, sizing_f16).unwrap();
        let w = vec![0x3800u16; sh.cout * sh.cin];
        let packed_f16 = pack_fp16_kernel(target, sh, t_f16, &w, None, None).unwrap();

        let bars = [BAR_SLOT_INPUT, BAR_SLOT_OUTPUT, BAR_SLOT_KERNEL];
        let td_no_haz = lower_linear_task_fp16(
            target,
            sh,
            t_f16,
            &packed_f16,
            1,
            2,
            0,
            0,
            false,
            bars,
        )
        .unwrap();
        let dep_no_haz = td_no_haz
            .bar_writes
            .iter()
            .find(|bw| bw.base_byte_addr == REG_SRC1_DEP)
            .unwrap()
            .values[0];
        assert_eq!((dep_no_haz >> 28) & 0x3, 0);
        assert_eq!((dep_no_haz >> 24) & 0xf, 0);

        let td_first_haz = lower_linear_task_fp16(
            target,
            sh,
            t_f16,
            &packed_f16,
            0,
            2,
            0,
            0,
            true,
            bars,
        )
        .unwrap();
        let dep_first_haz = td_first_haz
            .bar_writes
            .iter()
            .find(|bw| bw.base_byte_addr == REG_SRC1_DEP)
            .unwrap()
            .values[0];
        assert_eq!((dep_first_haz >> 28) & 0x3, 0);
        assert_eq!((dep_first_haz >> 24) & 0xf, 0);

        let td_haz = lower_linear_task_fp16(
            target,
            sh,
            t_f16,
            &packed_f16,
            1,
            2,
            0,
            0,
            true,
            bars,
        )
        .unwrap();
        let dep_haz = td_haz
            .bar_writes
            .iter()
            .find(|bw| bw.base_byte_addr == REG_SRC1_DEP)
            .unwrap()
            .values[0];
        assert_eq!((dep_haz >> 28) & 0x3, 1);
        assert_eq!((dep_haz >> 24) & 0xf, 0);
        assert_eq!(dep_haz, encode_src_dep_multi(1, 1, 0));

        let fmt = QuantFormatSpec::INT8;
        let sizing_q = ChunkSizing::Quant {
            w_kind: fmt.w_kind,
            w_width: fmt.w_width,
            per_lane_scale: true,
            bias_in_kernel: false,
            extra_lut_bytes: 0,
        };
        let t_q = choose_tiling_1x1(target, sh, sizing_q).unwrap();
        let codes = vec![1i8; sh.cout * sh.cin];
        let scales = vec![0.02f32; sh.cout];
        let packed_q =
            pack_quant_kernel(target, sh, t_q, fmt, &codes, &scales, None, None)
                .unwrap();
        let td_q_first_haz =
            lower_linear_task_quant(target, sh, t_q, &packed_q, 0, 2, 0, 0, true)
                .unwrap();
        let dep_q_first_haz = td_q_first_haz
            .bar_writes
            .iter()
            .find(|bw| bw.base_byte_addr == REG_SRC1_DEP)
            .unwrap()
            .values[0];
        assert_eq!((dep_q_first_haz >> 28) & 0x3, 0);
        assert_eq!((dep_q_first_haz >> 24) & 0xf, 0);

        let td_q_haz =
            lower_linear_task_quant(target, sh, t_q, &packed_q, 1, 2, 0, 0, true)
                .unwrap();
        let dep_q_haz = td_q_haz
            .bar_writes
            .iter()
            .find(|bw| bw.base_byte_addr == REG_SRC1_DEP)
            .unwrap()
            .values[0];
        assert_eq!(dep_q_haz, encode_src_dep_multi(1, 1, 0));

        // End-to-end multi-slice compile_linear_fp16 and compile_linear_int8
        // must emit `wait_ne5` + `depKind=1, depDist=0` on every slice `i > 0`
        // and neither on slice `0`.
        let chip = target.chip_family();
        let (m, k, n) = (128usize, 1024usize, 1024usize);
        let w_big = vec![0x3400u16; n * k];
        let c_f16 = compile_linear_fp16(chip, m, k, n, &w_big, None).unwrap();
        assert!(
            c_f16.slices.len() >= 2,
            "{target:?}: expected multi-slice FP16 linear"
        );
        validate_hwx_like_kernel(&c_f16.hwx, target);
        let f16_tasks = decode_hwx_task_syncs(&c_f16.hwx);
        assert_eq!(f16_tasks.len(), c_f16.slices.len());
        assert!(!f16_tasks[0].src1_wait_ne5);
        assert_eq!(f16_tasks[0].src1_dep_kind, 0);
        assert_eq!(f16_tasks[0].src1_dep_dist, 0);
        for (i, t) in f16_tasks.iter().enumerate().skip(1) {
            assert!(
                t.src1_wait_ne5,
                "{target:?} FP16 linear slice {i} missing wait_ne5"
            );
            assert_eq!(
                t.src1_dep_kind, 1,
                "{target:?} FP16 linear slice {i} depKind != 1"
            );
            assert_eq!(
                t.src1_dep_dist, 0,
                "{target:?} FP16 linear slice {i} depDist != 0"
            );
        }

        let codes_big = vec![1i8; n * k];
        let scales_big = vec![0.02f32; n];
        let c_i8 =
            compile_linear_int8(chip, m, k, n, &codes_big, &scales_big, None).unwrap();
        assert!(c_i8.slices.len() >= 2, "{target:?}: expected multi-slice INT8 linear");
        validate_hwx_like_kernel(&c_i8.hwx, target);
        let i8_tasks = decode_hwx_task_syncs(&c_i8.hwx);
        assert_eq!(i8_tasks.len(), c_i8.slices.len());
        assert!(!i8_tasks[0].src1_wait_ne5);
        assert_eq!(i8_tasks[0].src1_dep_kind, 0);
        assert_eq!(i8_tasks[0].src1_dep_dist, 0);
        for (i, t) in i8_tasks.iter().enumerate().skip(1) {
            assert!(
                t.src1_wait_ne5,
                "{target:?} INT8 linear slice {i} missing wait_ne5"
            );
            assert_eq!(
                t.src1_dep_kind, 1,
                "{target:?} INT8 linear slice {i} depKind != 1"
            );
            assert_eq!(
                t.src1_dep_dist, 0,
                "{target:?} INT8 linear slice {i} depDist != 0"
            );
        }
    }
}

fn dummy_pe_op() -> PreTaskOp {
    PreTaskOp::PeMul {
        c: 16,
        h: 1,
        w: 64,
        plan: Pe2L2Plan {
            k: 6,
            tile_height: 1,
            direct: true,
            src1_stage_base: 0,
            src2_stage_base: 0,
            res_stage_base: 0,
            l2_peak: 0,
        },
    }
}

fn dummy_ne_lut_op() -> PreTaskOp {
    PreTaskOp::NeLut {
        c: 16,
        h: 1,
        w: 64,
        plan: NeActL2Plan {
            sh_pref: 0,
            sh_max: 0,
            tile_height: 1,
            direct: true,
            src_stage_base: 0,
            res_stage_base: 0,
            l2_peak: 0,
        },
        lut_kern_off: 0,
    }
}

#[test]
fn sync_and_verify_ne_to_ne_l2_rejects_handoff_ne() {
    // Compiled INT8 SwiGLU (gate -> silu) and INT8 GELU (up -> gelu) must never
    // rely on `src1_handoff_ne` (bit 2); NE->NE L2 producers must emit `w5`.
    let (m, h, ff) = (64usize, 128usize, 128usize);
    let cg = vec![1i8; ff * h];
    let cu = vec![1i8; ff * h];
    let cd = vec![1i8; h * ff];
    let sff = vec![0.02f32; ff];
    let sh = vec![0.02f32; h];
    for chip in [DRM_ANE_CHIP_H16, DRM_ANE_CHIP_H17] {
        let swiglu = compile_swiglu_ffn(
            chip,
            m,
            h,
            ff,
            WeightMatrix::Int8 { codes: &cg, scales: &sff, bias: None },
            WeightMatrix::Int8 { codes: &cu, scales: &sff, bias: None },
            WeightMatrix::Int8 { codes: &cd, scales: &sh, bias: None },
        )
        .unwrap();
        let sw_tasks = decode_hwx_task_syncs(&swiglu.hwx);
        // Task 0 = gate (NE -> L2), Task 1 = silu (NE, L2 -> L2).
        assert!(!sw_tasks[1].is_pe && sw_tasks[1].src1_is_l2);
        assert!(!sw_tasks[1].src1_handoff_ne);
        assert!(sw_tasks[1].src1_wait_ne5);
        assert!(sw_tasks.iter().all(|t| !t.src1_handoff_ne));

        let gelu = compile_gelu_mlp(
            chip,
            m,
            h,
            ff,
            h,
            WeightMatrix::Int8 { codes: &cg, scales: &sff, bias: None },
            WeightMatrix::Int8 { codes: &cd, scales: &sh, bias: None },
        )
        .unwrap();
        let ge_tasks = decode_hwx_task_syncs(&gelu.hwx);
        // Quantized GELU MLP fuses `.gelu` into W_up's NE LUT epilogue:
        // Task 0 = fused up+gelu (NE -> Scratch), Task 1 = down (NE Scratch -> SurfaceOut).
        assert_eq!(ge_tasks.len(), 2);
        assert!(!ge_tasks[0].is_pe && !ge_tasks[1].is_pe);
        assert!(ge_tasks.iter().all(|t| !t.src1_handoff_ne));
    }

    // Negative tamper test: NE -> NE L2 pair with `src1_wait_ne5 = false` and
    // `src1_handoff_ne = true` must be rejected by `verify_program_hazards`.
    let l2_slot = PortLoc::L2 { base: 0, bytes: 0x10000 };
    let tasks = vec![
        PreTask {
            task_id: 0,
            engine: Engine::Ne,
            src1_loc: PortLoc::SurfaceIn,
            src1_producer: None,
            src2_loc: None,
            res_loc: l2_slot,
            live_l2_mask: l2_block_mask(0, 0x10000),
            l2_accesses: vec![
                L2Access {
                    lo: 0x10000,
                    hi: 0x20000,
                    is_write: true,
                    role: L2AccessRole::Src1Stage,
                },
                L2Access {
                    lo: 0,
                    hi: 0x10000,
                    is_write: true,
                    role: L2AccessRole::ResL2,
                },
            ],
            dram_accesses: vec![DramAccess {
                resource: DramResource::SurfaceIn,
                lo: 0,
                hi: 0x1000,
                is_write: false,
                port: DramPort::Src1Dma,
            }],
            op: dummy_ne_lut_op(),
        },
        PreTask {
            task_id: 1,
            engine: Engine::Ne,
            src1_loc: l2_slot,
            src1_producer: Some(0),
            src2_loc: None,
            res_loc: PortLoc::SurfaceOut { byte_off: 0 },
            live_l2_mask: 0,
            l2_accesses: vec![
                L2Access {
                    lo: 0,
                    hi: 0x10000,
                    is_write: false,
                    role: L2AccessRole::Src1L2,
                },
                L2Access {
                    lo: 0x20000,
                    hi: 0x20200,
                    is_write: true,
                    role: L2AccessRole::ResStage,
                },
            ],
            dram_accesses: vec![DramAccess {
                resource: DramResource::SurfaceOut,
                lo: 0,
                hi: 0x1000,
                is_write: true,
                port: DramPort::ResDma,
            }],
            op: dummy_ne_lut_op(),
        },
    ];
    let syncs = compute_synchronization(&tasks);
    assert!(!syncs[1].src1_handoff_ne);
    assert!(syncs[1].src1_wait_ne5);
    verify_program_hazards(&tasks, &syncs).unwrap();

    let mut tampered = syncs;
    tampered[1].src1_wait_ne5 = false;
    tampered[1].src1_handoff_ne = true;
    let err = verify_program_hazards(&tasks, &tampered).unwrap_err().to_string();
    assert!(err.contains("S5 L2 hazard"), "unexpected error: {err}");
}

#[test]
fn sync_and_verify_ne_src1_dma_raw_and_l2_stage_overlap_tamper() {
    // 1. NE src1Dma DRAM RAW (PE writes Scratch -> NE reads Scratch with disjoint L2):
    //    must emit `depKind = 1, depDist = 0` and reject tampering to `depKind = 2`.
    let raw_tasks = vec![
        PreTask {
            task_id: 0,
            engine: Engine::Pe,
            src1_loc: PortLoc::SurfaceIn,
            src1_producer: None,
            src2_loc: None,
            res_loc: PortLoc::Scratch { byte_off: 0 },
            live_l2_mask: 0,
            l2_accesses: vec![
                L2Access {
                    lo: 0,
                    hi: 0x1000,
                    is_write: true,
                    role: L2AccessRole::Src1Stage,
                },
                L2Access {
                    lo: 0x1000,
                    hi: 0x2000,
                    is_write: true,
                    role: L2AccessRole::ResStage,
                },
            ],
            dram_accesses: vec![
                DramAccess {
                    resource: DramResource::SurfaceIn,
                    lo: 0,
                    hi: 0x1000,
                    is_write: false,
                    port: DramPort::Src1Dma,
                },
                DramAccess {
                    resource: DramResource::Scratch,
                    lo: 0,
                    hi: 0x1000,
                    is_write: true,
                    port: DramPort::ResDma,
                },
            ],
            op: dummy_pe_op(),
        },
        PreTask {
            task_id: 1,
            engine: Engine::Ne,
            src1_loc: PortLoc::Scratch { byte_off: 0 },
            src1_producer: None,
            src2_loc: None,
            res_loc: PortLoc::SurfaceOut { byte_off: 0 },
            live_l2_mask: 0,
            l2_accesses: vec![
                L2Access {
                    lo: 0x10000,
                    hi: 0x11000,
                    is_write: true,
                    role: L2AccessRole::Src1Stage,
                },
                L2Access {
                    lo: 0x11000,
                    hi: 0x12000,
                    is_write: true,
                    role: L2AccessRole::ResStage,
                },
            ],
            dram_accesses: vec![
                DramAccess {
                    resource: DramResource::Scratch,
                    lo: 0,
                    hi: 0x1000,
                    is_write: false,
                    port: DramPort::Src1Dma,
                },
                DramAccess {
                    resource: DramResource::SurfaceOut,
                    lo: 0,
                    hi: 0x1000,
                    is_write: true,
                    port: DramPort::ResDma,
                },
            ],
            op: dummy_ne_lut_op(),
        },
    ];
    let raw_syncs = compute_synchronization(&raw_tasks);
    assert_eq!(raw_syncs[1].src1_dep_kind, 1);
    assert_eq!(raw_syncs[1].src1_dep_dist, 0);
    verify_program_hazards(&raw_tasks, &raw_syncs).unwrap();

    let mut tampered_dk2 = raw_syncs;
    tampered_dk2[1].src1_dep_kind = 2;
    let err =
        verify_program_hazards(&raw_tasks, &tampered_dk2).unwrap_err().to_string();
    assert!(err.contains("S5 DRAM hazard"), "unexpected error: {err}");

    // 2. NE Src1Stage vs prior ResStage L2 overlap (no DRAM conflict):
    //    must emit `depKind = 1, depDist = 0` + `w5`, and reject tampering to
    //    `depKind = 0` with only `src1_wait_ne5 = true`.
    let stage_tasks = vec![
        PreTask {
            task_id: 0,
            engine: Engine::Ne,
            src1_loc: PortLoc::SurfaceIn,
            src1_producer: None,
            src2_loc: None,
            res_loc: PortLoc::SurfaceOut { byte_off: 0 },
            live_l2_mask: 0,
            l2_accesses: vec![
                L2Access {
                    lo: 0,
                    hi: 0x1000,
                    is_write: true,
                    role: L2AccessRole::Src1Stage,
                },
                L2Access {
                    lo: 0x1000,
                    hi: 0x2000,
                    is_write: true,
                    role: L2AccessRole::ResStage,
                },
            ],
            dram_accesses: vec![
                DramAccess {
                    resource: DramResource::SurfaceIn,
                    lo: 0,
                    hi: 0x1000,
                    is_write: false,
                    port: DramPort::Src1Dma,
                },
                DramAccess {
                    resource: DramResource::SurfaceOut,
                    lo: 0,
                    hi: 0x1000,
                    is_write: true,
                    port: DramPort::ResDma,
                },
            ],
            op: dummy_ne_lut_op(),
        },
        PreTask {
            task_id: 1,
            engine: Engine::Ne,
            src1_loc: PortLoc::SurfaceIn,
            src1_producer: None,
            src2_loc: None,
            res_loc: PortLoc::SurfaceOut { byte_off: 0x1000 },
            live_l2_mask: 0,
            l2_accesses: vec![
                L2Access {
                    lo: 0x1000,
                    hi: 0x2000,
                    is_write: true,
                    role: L2AccessRole::Src1Stage,
                },
                L2Access {
                    lo: 0x2000,
                    hi: 0x3000,
                    is_write: true,
                    role: L2AccessRole::ResStage,
                },
            ],
            dram_accesses: vec![
                DramAccess {
                    resource: DramResource::SurfaceIn,
                    lo: 0,
                    hi: 0x1000,
                    is_write: false,
                    port: DramPort::Src1Dma,
                },
                DramAccess {
                    resource: DramResource::SurfaceOut,
                    lo: 0x1000,
                    hi: 0x2000,
                    is_write: true,
                    port: DramPort::ResDma,
                },
            ],
            op: dummy_ne_lut_op(),
        },
    ];
    let stage_syncs = compute_synchronization(&stage_tasks);
    assert_eq!(stage_syncs[1].src1_dep_kind, 1);
    assert_eq!(stage_syncs[1].src1_dep_dist, 0);
    assert!(stage_syncs[1].src1_wait_ne5);
    verify_program_hazards(&stage_tasks, &stage_syncs).unwrap();

    let mut tampered_stage = stage_syncs;
    tampered_stage[1].src1_dep_kind = 0;
    let err =
        verify_program_hazards(&stage_tasks, &tampered_stage).unwrap_err().to_string();
    assert!(err.contains("S5 L2 hazard"), "unexpected error: {err}");
}

#[test]
fn verify_rejects_stale_pe_scratch_dep_dist() {
    // Task 0 (NE) writes Scratch[0, 0x1000).
    // Task 1 (NE) writes Scratch[0x1000, 0x2000).
    // Task 2 (PE) reads Scratch[0, 0x1000) via Src1Dma AND Scratch[0x1000, 0x2000)
    // via Src2Dma, ordered behind both via w5 / s2w5.
    // Valid depDist bounds:
    //   - Src1Dma (writer p=0, i=2): d <= i - 1 - p = 1 (so d=0 or d=1 is fresh; d=2 is stale).
    //   - Src2Dma (writer p=1, i=2): d <= i - 1 - p = 0 (so d=0 is fresh; d=1 is stale).
    let tasks = vec![
        PreTask {
            task_id: 0,
            engine: Engine::Ne,
            src1_loc: PortLoc::SurfaceIn,
            src1_producer: None,
            src2_loc: None,
            res_loc: PortLoc::Scratch { byte_off: 0 },
            live_l2_mask: 0,
            l2_accesses: vec![
                L2Access {
                    lo: 0,
                    hi: 0x1000,
                    is_write: true,
                    role: L2AccessRole::Src1Stage,
                },
                L2Access {
                    lo: 0x1000,
                    hi: 0x2000,
                    is_write: true,
                    role: L2AccessRole::ResStage,
                },
            ],
            dram_accesses: vec![
                DramAccess {
                    resource: DramResource::SurfaceIn,
                    lo: 0,
                    hi: 0x1000,
                    is_write: false,
                    port: DramPort::Src1Dma,
                },
                DramAccess {
                    resource: DramResource::Scratch,
                    lo: 0,
                    hi: 0x1000,
                    is_write: true,
                    port: DramPort::ResDma,
                },
            ],
            op: dummy_ne_lut_op(),
        },
        PreTask {
            task_id: 1,
            engine: Engine::Ne,
            src1_loc: PortLoc::SurfaceIn,
            src1_producer: None,
            src2_loc: None,
            res_loc: PortLoc::Scratch { byte_off: 0x1000 },
            live_l2_mask: 0,
            l2_accesses: vec![
                L2Access {
                    lo: 0x10000,
                    hi: 0x11000,
                    is_write: true,
                    role: L2AccessRole::Src1Stage,
                },
                L2Access {
                    lo: 0x11000,
                    hi: 0x12000,
                    is_write: true,
                    role: L2AccessRole::ResStage,
                },
            ],
            dram_accesses: vec![
                DramAccess {
                    resource: DramResource::SurfaceIn,
                    lo: 0,
                    hi: 0x1000,
                    is_write: false,
                    port: DramPort::Src1Dma,
                },
                DramAccess {
                    resource: DramResource::Scratch,
                    lo: 0x1000,
                    hi: 0x2000,
                    is_write: true,
                    port: DramPort::ResDma,
                },
            ],
            op: dummy_ne_lut_op(),
        },
        PreTask {
            task_id: 2,
            engine: Engine::Pe,
            src1_loc: PortLoc::Scratch { byte_off: 0 },
            src1_producer: None,
            src2_loc: Some(PortLoc::Scratch { byte_off: 0x1000 }),
            res_loc: PortLoc::SurfaceOut { byte_off: 0 },
            live_l2_mask: 0,
            l2_accesses: vec![
                L2Access {
                    lo: 0x20000,
                    hi: 0x21000,
                    is_write: true,
                    role: L2AccessRole::Src1Stage,
                },
                L2Access {
                    lo: 0x21000,
                    hi: 0x22000,
                    is_write: true,
                    role: L2AccessRole::Src2Stage,
                },
                L2Access {
                    lo: 0x22000,
                    hi: 0x23000,
                    is_write: true,
                    role: L2AccessRole::ResStage,
                },
            ],
            dram_accesses: vec![
                DramAccess {
                    resource: DramResource::Scratch,
                    lo: 0,
                    hi: 0x1000,
                    is_write: false,
                    port: DramPort::Src1Dma,
                },
                DramAccess {
                    resource: DramResource::Scratch,
                    lo: 0x1000,
                    hi: 0x2000,
                    is_write: false,
                    port: DramPort::Src2Dma,
                },
                DramAccess {
                    resource: DramResource::SurfaceOut,
                    lo: 0,
                    hi: 0x1000,
                    is_write: true,
                    port: DramPort::ResDma,
                },
            ],
            op: dummy_pe_op(),
        },
    ];

    let syncs = compute_synchronization(&tasks);
    assert_eq!(syncs[2].src1_dep_kind, 2);
    assert_eq!(syncs[2].src1_dep_dist, 1);
    assert_eq!(syncs[2].src2_dep_kind, 2);
    assert_eq!(syncs[2].src2_dep_dist, 0);
    assert!(syncs[2].src1_wait_ne5);
    assert!(syncs[2].src2_wait_ne5);
    verify_program_hazards(&tasks, &syncs).unwrap();

    // Tamper 1: stale src1_dep_dist = 2 (d >= i) must be rejected.
    let mut bad_s1_dist = syncs.clone();
    bad_s1_dist[2].src1_dep_dist = 2;
    let err = verify_program_hazards(&tasks, &bad_s1_dist).unwrap_err().to_string();
    assert!(err.contains("stale src1_dep_dist"), "unexpected error: {err}");

    // Tamper 2: stale src2_dep_dist = 1 (p = 1 > i - 1 - d = 0) must be rejected.
    let mut bad_s2_dist = syncs.clone();
    bad_s2_dist[2].src2_dep_dist = 1;
    let err = verify_program_hazards(&tasks, &bad_s2_dist).unwrap_err().to_string();
    assert!(err.contains("stale src2_dep_dist"), "unexpected error: {err}");

    // Tamper 3: missing src2_dep_kind = 0 must be rejected.
    let mut bad_s2_kind = syncs.clone();
    bad_s2_kind[2].src2_dep_kind = 0;
    let err = verify_program_hazards(&tasks, &bad_s2_kind).unwrap_err().to_string();
    assert!(err.contains("src2 depKind"), "unexpected error: {err}");
}

#[test]
fn sync_transitive_pe_wait_avoids_spurious_wait_ne5() {
    // NE (task 0) -> PE (task 1, reads L2 from task 0) -> NE (task 2, reads L2 from task 1).
    // Task 0 writes [0x0, 0x10000) ResL2 and stages at [0x20000, 0x21000).
    // Task 1 reads [0x0, 0x10000) Src1L2 and writes [0x10000, 0x20000) ResL2.
    // Task 2 reads [0x10000, 0x20000) Src1L2 and stages ResStage at [0x0, 0x1000),
    // which overlaps task 0's dead ResL2 AND task 1's Src1L2.
    // With descending-k in-place HB refresh:
    // - task 1 gets `src1_wait_ne5` (NE -> PE L2);
    // - task 2 visits k = 1 first, acquires `src1_wait_pe22`, refreshes HB in-place
    //   so HB(0, 2) holds transitively (0 -w5-> 1 -w22-> 2), and when visiting k = 0
    //   avoids stamping a spurious `src1_wait_ne5` on task 2!
    let l2_a = PortLoc::L2 { base: 0, bytes: 0x10000 };
    let l2_b = PortLoc::L2 { base: 0x10000, bytes: 0x10000 };
    let tasks = vec![
        PreTask {
            task_id: 0,
            engine: Engine::Ne,
            src1_loc: PortLoc::SurfaceIn,
            src1_producer: None,
            src2_loc: None,
            res_loc: l2_a,
            live_l2_mask: l2_block_mask(0, 0x10000),
            l2_accesses: vec![
                L2Access {
                    lo: 0x20000,
                    hi: 0x21000,
                    is_write: true,
                    role: L2AccessRole::Src1Stage,
                },
                L2Access {
                    lo: 0,
                    hi: 0x10000,
                    is_write: true,
                    role: L2AccessRole::ResL2,
                },
            ],
            dram_accesses: vec![DramAccess {
                resource: DramResource::SurfaceIn,
                lo: 0,
                hi: 0x1000,
                is_write: false,
                port: DramPort::Src1Dma,
            }],
            op: dummy_ne_lut_op(),
        },
        PreTask {
            task_id: 1,
            engine: Engine::Pe,
            src1_loc: l2_a,
            src1_producer: Some(0),
            src2_loc: None,
            res_loc: l2_b,
            live_l2_mask: l2_block_mask(0, 0x20000),
            l2_accesses: vec![
                L2Access {
                    lo: 0,
                    hi: 0x10000,
                    is_write: false,
                    role: L2AccessRole::Src1L2,
                },
                L2Access {
                    lo: 0x10000,
                    hi: 0x20000,
                    is_write: true,
                    role: L2AccessRole::ResL2,
                },
            ],
            dram_accesses: vec![],
            op: dummy_pe_op(),
        },
        PreTask {
            task_id: 2,
            engine: Engine::Ne,
            src1_loc: l2_b,
            src1_producer: Some(1),
            src2_loc: None,
            res_loc: PortLoc::SurfaceOut { byte_off: 0 },
            live_l2_mask: 0,
            l2_accesses: vec![
                L2Access {
                    lo: 0x10000,
                    hi: 0x20000,
                    is_write: false,
                    role: L2AccessRole::Src1L2,
                },
                L2Access {
                    lo: 0,
                    hi: 0x1000,
                    is_write: true,
                    role: L2AccessRole::ResStage,
                },
            ],
            dram_accesses: vec![DramAccess {
                resource: DramResource::SurfaceOut,
                lo: 0,
                hi: 0x1000,
                is_write: true,
                port: DramPort::ResDma,
            }],
            op: dummy_ne_lut_op(),
        },
    ];
    let syncs = compute_synchronization(&tasks);
    assert!(syncs[1].src1_wait_ne5);
    assert!(syncs[2].src1_wait_pe22);
    assert!(
        !syncs[2].src1_wait_ne5,
        "task 2 should be transitively ordered behind task 0 via PE task 1 without spurious w5"
    );
    verify_program_hazards(&tasks, &syncs).unwrap();
}

#[test]
fn balanced_1x1_tile_height_evens_row_splits() {
    // Choose a shape where a single row fits comfortably but H rows exceed 2 MiB L2:
    // cin=2048, cout=64, w=128 -> src_row = 2048 * 2 * 128 = 512 KiB, direct res = 128 KiB
    // => max_th = floor((2048 - 128) / 512) = 3!
    // Check H = 4 (max_th=3 -> 2 tiles -> bal_th=2, [2,2]),
    //       H = 5 (max_th=3 -> 2 tiles -> bal_th=3, [3,2]),
    //       H = 7 (max_th=3 -> 3 tiles -> bal_th=3, [3,3,1]),
    //       H = 8 (max_th=3 -> 3 tiles -> bal_th=3, [3,3,2]),
    //       H = 1 (unchanged -> 1).
    // And with cin=1024, cout=64, w=128 -> src_row = 256 KiB, direct res = 128 KiB
    // => max_th = floor((2048 - 128) / 256) = 7:
    //       H = 8 -> ceil(8/7) = 2 tiles -> bal_th = ceil(8/2) = 4 ([4,4] vs [7,1])!
    //       H = 10 -> ceil(10/7) = 2 tiles -> bal_th = ceil(10/2) = 5 ([5,5] vs [7,3])!
    let sizing = ChunkSizing::Fp16 { bias_in_kernel: false, extra_lut_bytes: 0 };
    for target in [AneTarget::H16, AneTarget::H17] {
        for &(cin, h, expected_th, expected_tiles) in &[
            (2048usize, 4usize, 2usize, 2usize),
            (2048, 5, 3, 2),
            (2048, 1, 1, 1),
            (1024, 8, 4, 2),
            (1024, 10, 5, 2),
            (1024, 7, 7, 1),
        ] {
            let sh = Conv1x1Shape { h, w: 128, cin, cout: 64 };
            let t = choose_tiling_1x1(target, sh, sizing).unwrap();
            assert_eq!(
                t.tile_height, expected_th,
                "{target:?} choose_tiling_1x1 cin={cin} h={h}"
            );
            assert_eq!(h.div_ceil(t.tile_height), expected_tiles);
            validate_tiling_1x1(target, sh, t, sizing).unwrap();

            let plan =
                choose_conv_tiling_with_l2(target, sh, sizing, false, false, &[])
                    .unwrap();
            assert_eq!(
                plan.tiling.tile_height, expected_th,
                "{target:?} choose_conv_tiling_with_l2 cin={cin} h={h}"
            );
            assert!(plan.l2_peak <= L2_CAPACITY_BYTES);
        }
    }
}

#[test]
fn shared_ffn_fp16_down_bank_rotation_eliminates_w5() {
    let (h, ff) = (2048usize, 512usize);
    let wg = vec![0x3400u16; ff * h];
    let wu = vec![0x3400u16; ff * h];
    let wd = vec![0x3400u16; h * ff];

    for &(chip, target, exp_down_slices) in &[
        (DRM_ANE_CHIP_H16, AneTarget::H16, 8usize),
        (DRM_ANE_CHIP_H17, AneTarget::H17, 4usize),
    ] {
        for &m in &[512usize, 1024] {
            let c = compile_swiglu_ffn(
                chip,
                m,
                h,
                ff,
                WeightMatrix::Fp16 { weights: &wg, bias: None },
                WeightMatrix::Fp16 { weights: &wu, bias: None },
                WeightMatrix::Fp16 { weights: &wd, bias: None },
            )
            .unwrap();
            assert!(c.l2_peak_bytes <= L2_CAPACITY_BYTES);
            validate_hwx_like_kernel(&c.hwx, target);

            let tasks = decode_hwx_task_syncs(&c.hwx);
            let last_pe = tasks.iter().rposition(|t| t.is_pe).unwrap();
            let down = &tasks[last_pe + 1..];
            assert_eq!(down.len(), exp_down_slices);

            // All `down` slices must occupy strictly disjoint L2 temp-staging banks
            // and carry zero `src1_wait_ne5` barriers.
            let mut bases = Vec::with_capacity(down.len() * 2);
            for (di, dt) in down.iter().enumerate() {
                assert!(!dt.is_pe);
                assert!(
                    !dt.src1_wait_ne5,
                    "{target:?} m={m} down[{di}] must not set src1_wait_ne5"
                );
                assert_eq!(
                    dt.src1_dep_kind, 1,
                    "BAR 3 scratch read requires depKind=1"
                );
                assert_eq!(dt.src1_dep_dist, 0);
                assert_ne!(dt.src1_base, dt.res_base);
                bases.push(dt.src1_base);
                bases.push(dt.res_base);
            }
            assert!(down[0].src1_wait_pe22, "{target:?} m={m} down[0] must wait on PE");
            bases.sort_unstable();
            bases.dedup();
            assert_eq!(
                bases.len(),
                down.len() * 2,
                "{target:?} m={m}: down src1/res L2 bases must all be distinct"
            );

            // Total `src1_wait_ne5` count across the entire program must be only the
            // PE mul tasks (zero `w5` on every `down` slice).
            let pe_count = tasks.iter().filter(|t| t.is_pe).count();
            let total_w5 = tasks.iter().filter(|t| t.src1_wait_ne5).count();
            assert_eq!(
                total_w5, pe_count,
                "{target:?} m={m}: only PE mul tasks should carry src1_wait_ne5"
            );
        }
    }

    // Also test a PE -> L2 -> 4x NE down wave (no DRAM scratch read on down):
    // bank rotation must place all 4 down slices at disjoint resStage bases with
    // zero `src1_wait_ne5` AND zero `src1_dep_kind` across all 4 down slices!
    for target in [AneTarget::H16, AneTarget::H17] {
        let sh_down = Conv1x1Shape { h: 1, w: 64, cin: 64, cout: 16 };
        let sizing = ChunkSizing::Fp16 { bias_in_kernel: false, extra_lut_bytes: 0 };
        let l2_mid_bytes = l2_resident_bytes(64, 1, 64);
        let l2_mid = PortLoc::L2 { base: 0, bytes: l2_mid_bytes };
        let occ_mid = [L2Range { base: 0, bytes: l2_mid_bytes }];
        let plan_d0 =
            choose_conv_tiling_with_l2(target, sh_down, sizing, true, false, &occ_mid)
                .unwrap();
        let w = vec![0x3400u16; sh_down.cout * sh_down.cin];
        let packed =
            pack_fp16_kernel(target, sh_down, plan_d0.tiling, &w, None, None).unwrap();
        let res_sz = res_l2_bytes_1x1(target, sh_down, plan_d0.tiling);

        let mut tasks = vec![PreTask {
            task_id: 0,
            engine: Engine::Pe,
            src1_loc: PortLoc::SurfaceIn,
            src1_producer: None,
            src2_loc: None,
            res_loc: l2_mid,
            live_l2_mask: l2_block_mask(0, l2_mid_bytes),
            l2_accesses: vec![
                L2Access {
                    lo: l2_mid_bytes,
                    hi: l2_mid_bytes + 0x2000,
                    is_write: true,
                    role: L2AccessRole::Src1Stage,
                },
                L2Access {
                    lo: 0,
                    hi: l2_mid_bytes,
                    is_write: true,
                    role: L2AccessRole::ResL2,
                },
            ],
            dram_accesses: vec![DramAccess {
                resource: DramResource::SurfaceIn,
                lo: 0,
                hi: 0x2000,
                is_write: false,
                port: DramPort::Src1Dma,
            }],
            op: dummy_pe_op(),
        }];
        for k in 0..4usize {
            let tid = k + 1;
            let res_loc = PortLoc::SurfaceOut { byte_off: k * 0x1000 };
            tasks.push(PreTask {
                task_id: tid,
                engine: Engine::Ne,
                src1_loc: l2_mid,
                src1_producer: Some(0),
                src2_loc: None,
                res_loc,
                live_l2_mask: if k < 3 { l2_block_mask(0, l2_mid_bytes) } else { 0 },
                l2_accesses: vec![
                    L2Access {
                        lo: 0,
                        hi: l2_mid_bytes,
                        is_write: false,
                        role: L2AccessRole::Src1L2,
                    },
                    L2Access {
                        lo: plan_d0.res_stage_base,
                        hi: plan_d0.res_stage_base + res_sz,
                        is_write: true,
                        role: L2AccessRole::ResStage,
                    },
                ],
                dram_accesses: vec![DramAccess {
                    resource: DramResource::SurfaceOut,
                    lo: k * 0x1000,
                    hi: (k + 1) * 0x1000,
                    is_write: true,
                    port: DramPort::ResDma,
                }],
                op: PreTaskOp::ConvFp16 {
                    sh: sh_down,
                    plan: plan_d0,
                    packed: PackedFp16Kernel {
                        bytes: packed.bytes.clone(),
                        slots: packed.slots.clone(),
                        bias_in_kernel: packed.bias_in_kernel,
                        has_lut: packed.has_lut,
                        scalar_bias_bits: packed.scalar_bias_bits,
                    },
                    kern_base_off: 0,
                },
            });
        }
        let spans = vec![(0, 0, l2_mid_bytes, Some(4))];
        let mut peak = plan_d0.l2_peak;
        rotate_disjoint_ne_conv_runs(target, &mut tasks, &spans, &mut peak);
        assert!(peak <= L2_CAPACITY_BYTES);

        let mut res_bases: Vec<usize> = tasks[1..]
            .iter()
            .map(|t| conv_plan_of_task(t).unwrap().1.res_stage_base)
            .collect();
        res_bases.sort_unstable();
        res_bases.dedup();
        assert_eq!(res_bases.len(), 4);

        let syncs = compute_synchronization(&tasks);
        verify_program_hazards(&tasks, &syncs).unwrap();
        for sync in &syncs[1..5] {
            assert!(!sync.src1_wait_ne5);
            assert_eq!(sync.src1_dep_kind, 0);
        }
    }
}

#[test]
fn non_wrapping_bank_rotation_guard_skips_overflowing_wave() {
    // 4 independent NE convs with cin=2048, cout=16, h=1, w=128:
    // src_sz = 512 KiB, res_sz = 128 KiB -> 4 * 640 KiB = 2560 KiB > 2048 KiB L2.
    // The non-wrapping guard must leave every task unrotated at base 0 with zero L2 inflation.
    let sh = Conv1x1Shape { h: 1, w: 128, cin: 2048, cout: 16 };
    let sizing = ChunkSizing::Fp16 { bias_in_kernel: false, extra_lut_bytes: 0 };
    let w = vec![0x3400u16; sh.cout * sh.cin];

    for target in [AneTarget::H16, AneTarget::H17] {
        let plan =
            choose_conv_tiling_with_l2(target, sh, sizing, false, false, &[]).unwrap();
        let packed = pack_fp16_kernel(target, sh, plan.tiling, &w, None, None).unwrap();
        let src_sz = src_l2_bytes_1x1(sh, plan.tiling);
        let res_sz = res_l2_bytes_1x1(target, sh, plan.tiling);
        assert!(
            4 * (align_up(src_sz, DMA_LINE_BYTES) + align_up(res_sz, DMA_LINE_BYTES))
                > L2_CAPACITY_BYTES
        );

        let mut tasks = Vec::with_capacity(4);
        for k in 0..4usize {
            tasks.push(PreTask {
                task_id: k,
                engine: Engine::Ne,
                src1_loc: PortLoc::SurfaceIn,
                src1_producer: None,
                src2_loc: None,
                res_loc: PortLoc::SurfaceOut { byte_off: k * 0x1000 },
                live_l2_mask: 0,
                l2_accesses: vec![
                    L2Access {
                        lo: plan.src_stage_base,
                        hi: plan.src_stage_base + src_sz,
                        is_write: true,
                        role: L2AccessRole::Src1Stage,
                    },
                    L2Access {
                        lo: plan.res_stage_base,
                        hi: plan.res_stage_base + res_sz,
                        is_write: true,
                        role: L2AccessRole::ResStage,
                    },
                ],
                dram_accesses: vec![
                    DramAccess {
                        resource: DramResource::SurfaceIn,
                        lo: 0,
                        hi: sh.cin * surface_row_stride(sh.w),
                        is_write: false,
                        port: DramPort::Src1Dma,
                    },
                    DramAccess {
                        resource: DramResource::SurfaceOut,
                        lo: k * 0x1000,
                        hi: (k + 1) * 0x1000,
                        is_write: true,
                        port: DramPort::ResDma,
                    },
                ],
                op: PreTaskOp::ConvFp16 {
                    sh,
                    plan,
                    packed: PackedFp16Kernel {
                        bytes: packed.bytes.clone(),
                        slots: packed.slots.clone(),
                        bias_in_kernel: packed.bias_in_kernel,
                        has_lut: packed.has_lut,
                        scalar_bias_bits: packed.scalar_bias_bits,
                    },
                    kern_base_off: 0,
                },
            });
        }
        let orig_peak = plan.l2_peak;
        let mut peak = orig_peak;
        rotate_disjoint_ne_conv_runs(target, &mut tasks, &[], &mut peak);
        assert_eq!(
            peak, orig_peak,
            "{target:?}: overflowing wave must not inflate L2 peak"
        );
        for t in &tasks {
            let (_, p) = conv_plan_of_task(t).unwrap();
            assert_eq!(p.src_stage_base, plan.src_stage_base);
            assert_eq!(p.res_stage_base, plan.res_stage_base);
        }
        let syncs = compute_synchronization(&tasks);
        verify_program_hazards(&tasks, &syncs).unwrap();
    }

    // Compact FP16 GELU MLP (`up` slices read SurfaceIn and write disjoint Scratch):
    // when the entire `up` wave fits in disjoint L2 temp-staging banks without
    // wrap-around, `up[1..]` must have strictly disjoint L2 staging, zero `w5`,
    // and zero `depKind=1`!
    let (m, ic, mc, oc) = (256usize, 256usize, 1024usize, 512usize);
    let wu = vec![0x3400u16; mc * ic];
    let wd = vec![0x3400u16; oc * mc];
    for &(chip, target) in
        &[(DRM_ANE_CHIP_H16, AneTarget::H16), (DRM_ANE_CHIP_H17, AneTarget::H17)]
    {
        let c = compile_gelu_mlp(
            chip,
            m,
            ic,
            mc,
            oc,
            WeightMatrix::Fp16 { weights: &wu, bias: None },
            WeightMatrix::Fp16 { weights: &wd, bias: None },
        )
        .unwrap();
        assert!(c.l2_peak_bytes <= L2_CAPACITY_BYTES);
        validate_hwx_like_kernel(&c.hwx, target);
        let tasks = decode_hwx_task_syncs(&c.hwx);
        // First task with `depKind == 1` is `down[0]` (reading Scratch written by `up`).
        let first_down = tasks.iter().position(|t| t.src1_dep_kind == 1).unwrap();
        assert!(first_down >= 2, "{target:?}: expected >= 2 FP16 GELU up slices");
        let up_tasks = &tasks[..first_down];
        let mut up_bases = Vec::with_capacity(up_tasks.len() * 2);
        for (ui, ut) in up_tasks.iter().enumerate() {
            assert_eq!(
                ut.src1_dep_kind, 0,
                "{target:?} up[{ui}] must not set depKind=1"
            );
            if ui + 1 < up_tasks.len() {
                assert!(
                    !ut.src1_wait_ne5,
                    "{target:?} up[{ui}] must not set w5 before final up slice"
                );
            } else {
                // Final `up` slice drains prior `up` writers so `down[0]`'s
                // `depKind=1, depDist=0` barrier transitively orders all of them.
                assert!(
                    ut.src1_wait_ne5,
                    "{target:?} final up slice drains prior up writers"
                );
            }
            up_bases.push(ut.src1_base);
            up_bases.push(ut.res_base);
        }
        up_bases.sort_unstable();
        up_bases.dedup();
        assert_eq!(up_bases.len(), up_tasks.len() * 2);
    }
}

#[test]
fn fp16_projection_group_checks_bar_order_and_limits() {
    let w = vec![0x3800; 64 * 128];
    for count in [2, 4, 14, 15] {
        let inputs = if count == 15 { vec![64] } else { vec![64, 128] };
        let mut outputs = Vec::new();
        for i in 0..count {
            let input = i % inputs.len();
            outputs.push(Fp16Projection {
                input,
                channels: 64,
                weights: &w[..64 * inputs[input]],
                bias: None,
            });
        }
        let compiled =
            compile_fp16_projections(DRM_ANE_CHIP_H17, 64, &inputs, &outputs).unwrap();
        validate_hwx_like_kernel(&compiled.hwx, AneTarget::H17);
        assert_eq!(compiled.k, inputs.iter().sum::<usize>());
        assert_eq!(compiled.n, 64 * count);
        let surfaces = crate::hwx_surface_descs(&compiled.hwx).unwrap();
        assert_eq!(surfaces.len(), inputs.len() + count);
        assert!(surfaces[..inputs.len()].iter().all(|s| s.is_input()));
        assert!(surfaces[inputs.len()..].iter().all(|s| s.is_output()));
        if surfaces.len() == DRM_ANE_H16_SURFACES_MAX {
            outputs.push(Fp16Projection {
                input: 0,
                channels: 64,
                weights: &w[..4096],
                bias: None,
            });
            assert!(
                compile_fp16_projections(DRM_ANE_CHIP_H17, 64, &inputs, &outputs)
                    .is_err()
            );
        }
    }
    let invalid = |input, channels| {
        let p = Fp16Projection { input, channels, weights: &w, bias: None };
        assert!(compile_fp16_projections(DRM_ANE_CHIP_H17, 64, &[64], &[p]).is_err());
    };
    invalid(1, 128);
    invalid(0, 127);
}

#[test]
fn fp16_projection_group_nano_split_tasks() {
    // The four GDP projections must fit the combined task and VM limits
    // even at full width. Check every slice's DMA bounds independently.
    let weights = vec![0x3800; 9216 * 3072];
    let outputs = [3072, 9216, 4608, 1536].map(|channels| Fp16Projection {
        input: 0,
        channels,
        weights: &weights[..channels * 3072],
        bias: None,
    });
    let compiled =
        compile_fp16_projections(DRM_ANE_CHIP_H17, 1024, &[3072], &outputs).unwrap();
    assert!(compiled.slices.len() > outputs.len());
    assert_eq!(compiled.slices.iter().sum::<usize>(), 18432);
    validate_hwx_like_kernel(&compiled.hwx, AneTarget::H17);
}
